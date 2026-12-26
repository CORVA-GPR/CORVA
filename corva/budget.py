"""Deterministic revision-matched assessment and single-shot selection.

This module never spends a probe or recovery ticket. A durable Writer must reserve
selected dispatches before execution; failed dispatches remain in the ledger.
"""
from __future__ import annotations
import copy
import math
from .contracts import (ValidationError, candidate_identity, canonical_json, cost_pair,
                        resolve_reference, typed_equal, validate_json)
from .retrieval import COMPATIBILITY_KEYS, bank_records, compatible


def execution_identity(episode, attempt, candidate):
    """Bind the outcome to the execution and the cohort it can inform."""
    return {**{k: episode[k] for k in (*COMPATIBILITY_KEYS, "episode_id")},
            "attempt_id": attempt, "key": candidate["_key"], "revision": candidate["_revision"]}


def _check_bound_outcome(row):
    # Check before grouping by key. Relabelling a row can otherwise both
    # transfer a gain to another Profile and restore the original's probe.
    execution = row["execution"]
    if "candidates" in row and execution.get("status") != "interrupted":
        if type(row.get("decision")) is not dict or type(row["candidates"]) is not list:
            raise ValidationError("execution lacks a valid decision or candidate array")
        selected = row["decision"].get("selected_id")
        matches = [c for c in row["candidates"] if type(c) is dict and c.get("action_id") == selected]
        if not selected or len(matches) != 1 or any(
                matches[0].get("_" + k) != row.get(k) for k in ("key", "revision")):
            raise ValidationError("execution identity differs from the selected candidate")
    if "sources" not in row:
        return  # Compact records identify separately held receipts by ID.
    if type(row["sources"]) is not dict or type(execution.get("source_refs", [])) is not list:
        raise ValidationError("invalid outcome sources")
    for ref in execution.get("source_refs", []):
        payload = resolve_reference(ref, row["sources"])
        if type(payload) is not dict:
            raise ValidationError("execution source is not an outcome")
        # Older launches have only the selected candidate or dispatch.
        if "identity" in payload:
            fields = (*COMPATIBILITY_KEYS, "episode_id", "attempt_id", "key", "revision")
            if not typed_equal(payload["identity"], {k: row.get(k) for k in fields}):
                raise ValidationError("execution identity differs from immutable outcome")
        if execution.get("status") == "interrupted":
            dispatch = payload.get("dispatch")
            if type(dispatch) is not dict or any(
                    dispatch.get(k) != row.get(k) for k in ("attempt_id", "key", "revision")):
                raise ValidationError("interrupted execution identity differs from dispatch")
            if (payload.get("attempt_id") != row["attempt_id"]
                    or not typed_equal(payload.get("known_cost"), execution.get("cost"))
                    or execution.get("outcome_ok") or execution.get("delivery_gain")
                    or execution.get("measured_quality_delta") is not None):
                raise ValidationError("interrupted execution differs from settlement")
        elif not typed_equal(payload.get("execution"), {k: v for k, v in execution.items() if k != "source_refs"}):
            raise ValidationError("execution differs from immutable outcome")


def _records(bank, ledger):
    launch = ledger.get("executions", [])
    if any(type(row) is not dict or row.get("execution") is None for row in launch):
        raise ValidationError("launch execution ledger contains an incomplete attempt")
    rows = bank_records(bank) + launch
    unique, episodes = {}, {}
    for row in rows:
        if type(row) is not dict:
            raise ValidationError("invalid episode record")
        if row.get("execution") is None:
            continue
        attempt = row.get("attempt_id"); episode = row.get("episode_id")
        if type(row["execution"]) is not dict or any(
                type(row.get(k)) is not str or not row[k] for k in ("attempt_id", "episode_id", "key", "revision")):
            raise ValidationError("executed record lacks attempt/episode identity")
        if episode in episodes and episodes[episode] != attempt:
            raise ValidationError("episode ID refers to different attempts")
        episodes[episode] = attempt
        if attempt in unique:
            if canonical_json(unique[attempt]) != canonical_json(row):
                raise ValidationError("conflicting records for one immutable attempt")
        else:
            _check_bound_outcome(row)
            unique[attempt] = row
    # A reservation may still be pending, but it cannot change the identity
    # of the key/revision or restore a ticket after an interrupted launch.
    reserved, routes = {}, {}
    probes, tickets = {}, {}
    for dispatch in ledger.get("dispatches", []):
        if type(dispatch) is not dict or any(type(dispatch.get(k)) is not str or not dispatch[k]
                                              for k in ("attempt_id", "key", "revision")):
            raise ValidationError("dispatch lacks immutable attempt identity")
        attempt = dispatch["attempt_id"]
        identity = (dispatch["key"], dispatch["revision"])
        if reserved.setdefault(attempt, identity) != identity:
            raise ValidationError("conflicting dispatch identities")
        route = dispatch.get("eligibility")
        if route not in (None, "empirical", "probe", "retry", "correction") or routes.setdefault(attempt, route) != route:
            raise ValidationError("invalid or conflicting dispatch eligibility")
        if attempt in unique and identity != (unique[attempt].get("key"), unique[attempt].get("revision")):
            raise ValidationError("dispatch and execution identity differ")
        if route == "probe" and probes.setdefault(dispatch["key"], attempt) != attempt:
            raise ValidationError("duplicate cold probe for one key")
        if route in ("retry", "correction"):
            if dispatch["key"] not in ledger.get("spent_recovery", []):
                raise ValidationError("recovery dispatch missing its spent ticket")
            if tickets.setdefault(dispatch["key"], attempt) != attempt:
                raise ValidationError("duplicate use of shared recovery ticket")
    return sorted(unique.values(), key=lambda r: r["episode_id"])


def _complete_execution(row):
    for name in (*COMPATIBILITY_KEYS, "episode_id", "attempt_id", "key", "revision", "execution"):
        if name not in row:
            raise ValidationError("execution record has incomplete provenance")
    e = row["execution"]
    required = ("status", "outcome_ok", "delivery_gain", "measured_quality_delta", "cost",
                "permission_violation", "contract_violation", "reason", "source_refs")
    if type(e) is not dict or any(k not in e for k in required):
        raise ValidationError("execution measurement/receipt incomplete")
    if e["status"] not in ("success", "tool_error", "exhausted", "timeout", "interrupted",
                            "permission_violation", "contract_violation") or type(e["outcome_ok"]) is not bool:
        raise ValidationError("invalid execution outcome")
    if type(e["delivery_gain"]) is not int or e["delivery_gain"] not in (0, 1):
        raise ValidationError("delivery gain must be measured binary result")
    q = e["measured_quality_delta"]
    if q is not None:
        try:
            if type(q) not in (int, float) or not math.isfinite(q):
                raise ValidationError("invalid measured quality delta")
        except OverflowError:
            raise ValidationError("measured quality delta overflows estimator") from None
    if any(type(e[k]) is not bool for k in ("permission_violation", "contract_violation")):
        raise ValidationError("invalid violation flags")
    if e["status"] in ("permission_violation", "contract_violation") and not e[e["status"]]:
        raise ValidationError("execution status contradicts permission/contract flags")
    if e["status"] == "success" and (e["permission_violation"] or e["contract_violation"]):
        raise ValidationError("successful execution contradicts permission/contract flags")
    if type(e["source_refs"]) is not list or not e["source_refs"]:
        raise ValidationError("executed outcome lacks immutable source references")
    cost_pair(e["cost"])
    # Bound snapshots were checked once, before matching or deduplication.
    # Compact external records may instead identify separately held receipts.
    if "sources" not in row:
        for ref in e["source_refs"]:
            if (type(ref) is not dict or set(ref) != {"receipt_id"}
                    or type(ref["receipt_id"]) is not str or not ref["receipt_id"]):
                raise ValidationError("missing external receipt ID")
    return e


def _recovery(candidate, records, ledger, manifest):
    recovery = candidate.get("recovery")
    if recovery is None:
        return None
    matches = [r for r in records if r["episode_id"] == recovery["failed_episode_id"]]
    if len(matches) != 1:
        raise ValidationError("recovery cites missing/ambiguous executed episode")
    failed = matches[0]; outcome = _complete_execution(failed)
    if not compatible(failed, manifest) or failed["key"] != candidate["_key"]:
        raise ValidationError("recovery changes contract/key or incompatible history")
    if outcome["status"] == "success" and outcome["outcome_ok"]:
        raise ValidationError("recovery cites a successful stage")
    if outcome["permission_violation"]:
        raise ValidationError("permission violations cannot authorize recovery")
    if recovery["kind"] == "retry":
        launch = [r for r in ledger.get("executions", []) if r.get("execution") is not None]
        if not launch or launch[-1].get("attempt_id") != failed["attempt_id"]:
            return None
        if failed["revision"] != candidate["_revision"] or outcome["status"] != "tool_error" or outcome["contract_violation"]:
            return None
        if not candidate.get("_replay_safe") or recovery["repair_note"] is not None:
            return None
        return "retry"
    if recovery["kind"] == "correction":
        if failed["revision"] == candidate["_revision"] or not recovery["repair_note"].strip():
            raise ValidationError("correction requires a different revision and a repair note")
        if any(r["key"] == candidate["_key"] and r["revision"] == candidate["_revision"] for r in records):
            raise ValidationError("correction cites a previously executed revision")
        # A reserved but interrupted/new correction also cannot be dispatched twice.
        if any(r.get("key") == candidate["_key"] and r.get("revision") == candidate["_revision"] for r in ledger.get("dispatches", [])):
            return None
        return "correction"
    raise ValidationError("invalid recovery metadata")


def ranking_key(item):
    """The same lexicographic ordering applies after recovery ablations."""
    candidate, assessment = item
    return (candidate["_tier"], -assessment["scheduling_utility"],
            *assessment["cost"], assessment["uncertainty"], candidate["action_id"])


def budget_agent(evidence, candidates, balance, bank, ledger, previous_action, manifest):
    """Return a Decision dict at post-Evidence/Action balance, without side effects.

    ``ledger`` contains complete ``dispatches``, chronological launch
    ``executions``, and ``spent_recovery`` keys. ``previous_action`` may be the
    prior validated candidate, its canonical key string, or None.
    """
    validate_json(ledger); validate_json(candidates)
    balance = cost_pair(balance)
    if type(candidates) is not list:
        raise ValidationError("Budget requires a validated candidate array")
    if type(ledger) is not dict or ledger.get("complete", True) is not True:
        raise ValidationError("incomplete attempt ledger")
    for key in ("dispatches", "executions", "spent_recovery"):
        if type(ledger.get(key)) is not list:
            raise ValidationError("invalid attempt ledger")
    records = _records(bank, ledger)
    assessments, eligible = [], []
    seen_groups, seen_signatures = set(), set()
    for candidate in candidates:
        required = ("profile", "target_group", "_key", "_revision", "_tier", "_stage_cap", "_checker_reserve")
        if (type(candidate) is not dict or not all(k in candidate for k in required)
                or type(candidate["_tier"]) is not int or candidate["_tier"] not in (0, 1)):
            raise ValidationError("Budget received an unvalidated candidate")
        identity = candidate_identity(candidate["profile"], manifest)
        group = candidate["profile"]["applicability"]["gap_ids"]
        if (candidate["target_group"] != group or
                any(candidate.get(k) != v for k, v in identity.items())):
            raise ValidationError("candidate identity changed after Action validation")
        if tuple(group) in seen_groups or identity["_signature"] in seen_signatures:
            raise ValidationError("duplicate target group or functional signature")
        seen_groups.add(tuple(group))
        seen_signatures.add(identity["_signature"])
        key, revision = candidate["_key"], candidate["_revision"]
        related = [r for r in records if r.get("key") == key]
        # Missing compatibility metadata for this key is a provenance error, not
        # an excuse to omit a failed record and reset its attempt count.
        for row in related:
            _complete_execution(row)
        matched = [r for r in related if r["revision"] == revision and compatible(r, manifest)]
        n = len(matched)
        if n:
            outcomes = [r["execution"] for r in matched]
            d_gain = sum(e["delivery_gain"] for e in outcomes) / n
            try:
                q_gain = math.fsum(e["measured_quality_delta"] for e in outcomes
                                   if e["measured_quality_delta"] is not None) / n
            except OverflowError:
                raise ValidationError("quality assessment overflow") from None
            measured = sum(e["measured_quality_delta"] is not None for e in outcomes)
            risk = sum(e["status"] != "success" or not e["outcome_ok"] for e in outcomes) / n
            cost = [(sum(e["cost"][i] for e in outcomes) + n - 1) // n for i in (0, 1)]
        else:
            d_gain, q_gain, risk, measured = None, None, None, 0
            cost = cost_pair(candidate["_stage_cap"])
        attempts = {r["attempt_id"] for r in related}
        for dispatch in ledger.get("dispatches", []):
            if dispatch.get("key") == key:
                if type(dispatch.get("attempt_id")) is not str:
                    raise ValidationError("dispatch lacks immutable attempt ID")
                attempts.add(dispatch["attempt_id"])
        reserve = candidate["_checker_reserve"]
        cap = cost_pair(candidate["_stage_cap"])
        reason = "all_matched_executions_failed" if risk == 1 else "no_positive_empirical_gain"
        eligibility = "none"
        base = reserve is not None
        if reserve is None:
            reason = "unknown_checker_bound"
        else:
            reserve = cost_pair(reserve)
            if any(reserve[i] > min(cap[i], balance[i]) for i in (0, 1)):
                base, reason = False, "checker_reserve_exceeds_allowance"
            elif any(cost[i] > balance[i] for i in (0, 1)):
                base, reason = False, "estimated_cost_exceeds_balance"
        utility = (d_gain if candidate["_tier"] == 0 else q_gain) if n else 0
        # Validate any claimed failure citation even if the candidate is otherwise
        # unaffordable/empirically eligible; malformed claims never become trusted.
        recovery_kind = _recovery(candidate, records, ledger, manifest)
        if base:
            if n and utility > 0 and risk < 1:
                eligibility, reason = "empirical", "positive_revision_matched_utility"
            elif not attempts:
                eligibility, reason = "probe", "untried_functional_key"
            elif candidate["_tier"] == 0 and key not in ledger.get("spent_recovery", []):
                if recovery_kind:
                    eligibility, reason = recovery_kind, "bounded_" + recovery_kind
                else:
                    reason = "no_valid_recovery"
            elif candidate["_tier"] == 0:
                reason = "recovery_ticket_spent"
        scheduling = 0 if eligibility in ("probe", "correction") else utility
        assessment = dict(action_id=candidate["action_id"], episode_ids=[r["episode_id"] for r in matched],
                          delivery_gain=d_gain, quality_gain=q_gain, cost=cost, risk=risk,
                          coverage=n, uncertainty=1 / (n + 1), measured_quality_count=measured,
                          eligibility=eligibility,
                          source_refs=[copy.deepcopy(ref) for r in matched for ref in r["execution"]["source_refs"]],
                          reason=reason, scheduling_utility=scheduling, attempted_key_count=len(attempts))
        assessments.append(assessment)
        if eligibility != "none":
            eligible.append((candidate, assessment))
    eligible.sort(key=ranking_key)
    previous_key = previous_action.get("_key") if type(previous_action) is dict else previous_action
    selected = eligible[0][0] if eligible else None
    return {"round": evidence["round"], "balance": balance, "assessments": assessments,
            "selected_id": selected["action_id"] if selected else None,
            "selected_eligibility": eligible[0][1]["eligibility"] if selected else "none",
            "decision": ("Keep" if selected["_key"] == previous_key else "Reroll") if selected else "Stop",
            "reason": "lexicographic_eligible_minimum" if selected else "no_eligible_candidate"}
