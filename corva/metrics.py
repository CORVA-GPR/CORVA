"""Read delivery/event metrics from sealed run records without imputing missing data."""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import json
import math
from pathlib import Path
import sqlite3
import statistics

from .files import file_digest
from .submission import verified_selected_package, _verify_offline_receipt
from .tasks import load_manifest
from .tasks.protocol import CORE_METRICS, CORE_THRESHOLDS, qualifies
from .usage import AuditIncomplete, sha256

_TIME_METRICS = ("online_wall_seconds", "gpu_allocation_seconds")
_RESOURCE_METRICS = ("input_tokens", "cached_input_tokens", "uncached_input_tokens",
                     "controller_output_tokens", "worker_output_tokens", "generated_tokens",
                     "tool_calls", "simulated_cost_usd", *_TIME_METRICS,
                     "online_wall_hours", "gpu_allocation_hours")


def _read(path):
    return json.loads(Path(path).read_text())


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _input_totals(receipts):
    """Keep prompt totals even when a provider omits its cache breakdown."""
    total = cached = 0
    prompt_known = cache_known = True
    for receipt in receipts:
        usage = receipt.get("usage") or {}
        prompts = receipt.get("input_tokens", usage.get("prompt_tokens"))
        if prompts is None:
            # Non-generation tools have no provider prompt. Missing usage on
            # a generation does not establish a zero-token prompt.
            if receipt.get("cost", [0, 0])[1] > 0:
                prompt_known = cache_known = False
            continue
        details = usage.get("prompt_tokens_details") or {}
        hit = receipt.get("cached_input_tokens", details.get("cached_tokens"))
        if type(prompts) is not int or prompts < 0:
            raise AuditIncomplete("Invalid input token count")
        if hit is None:
            if prompts:
                cache_known = False
        elif type(hit) is not int or not 0 <= hit <= prompts:
            raise AuditIncomplete("Cached token count outside the input total")
        else:
            cached += hit
        total += prompts
    return dict(input_tokens=total if prompt_known else None,
                cached_input_tokens=cached if cache_known else None,
                uncached_input_tokens=total - cached if cache_known else None)


def _receipt_outcome(receipt, artifact_id, task, threshold):
    if receipt.get("selected_artifact") != artifact_id:
        raise ValueError("Offline artifact mismatch")
    if receipt.get("task", task) != task or receipt.get("partition", "test") != "test":
        raise ValueError("Offline receipt must identify the expected task and test partition")
    status = receipt.get("status")
    if status == "scored":
        if receipt.get("task") != task or receipt.get("partition") != "test":
            raise ValueError("Offline score must identify the expected task and test partition")
        if receipt.get("internal_checks", {}).get("passed") is not True:
            raise ValueError("Scored receipt lacks passed delivery checks")
        evaluator = receipt.get("evaluator", {})
        if (evaluator.get("metric", CORE_METRICS[task]) != CORE_METRICS[task]
                or evaluator.get("scale", "percent") != "percent"):
            raise ValueError("Offline score uses the wrong native metric or scale")
        checked_count = receipt["internal_checks"].get("count")
        if checked_count is not None and evaluator.get("count") != checked_count:
            raise ValueError("Offline score does not cover the checked population")
        value = evaluator.get("unrounded_value", evaluator.get("value"))
        if not _number(value) or not 0 <= value <= 100:
            raise ValueError("Offline score must be finite and on the 0-100 scale")
        if threshold != CORE_THRESHOLDS[task]:
            raise ValueError("Launch threshold differs from the study protocol")
        return True, qualifies(task, value), value
    if status in ("rejected", "inference_failed"):
        return False, False, None
    if status == "evaluation_error":
        # Scorer/dependency failure is not evidence of a failed delivery check.
        passed = receipt.get("internal_checks", {}).get("passed")
        return (passed if type(passed) is bool else None), (False if passed is False else None), None
    return None, None, None


def _check_source_binding(binding, run_id, config_hash, chain_hash):
    if (not isinstance(binding, dict) or binding.get("run_id") != run_id
            or binding.get("run_manifest_sha256") != config_hash
            or binding.get("episode_chain_hash") != chain_hash):
        raise AuditIncomplete("Offline sources belong to another sealed launch")


def _population_hash(binding):
    """Compare the held-out cohort independently of controller and run ID."""
    return sha256({k: binding.get(k) for k in (
        "task", "partition", "task_manifest_sha256", "dataset_snapshot_sha256",
        "annotation_files", "annotation_sha256", "questions_sha256")})


def _incumbent_scores(path, *, run_id, config_hash, chain_hash, accepted, task, threshold, expected_binding=None):
    """Load hash-bound original receipts; this index is not a score entry form."""
    if not path.exists():
        return {}, None, None
    index = _read(path)
    if (index.get("schema_version") != 1 or index.get("run_id") != run_id
            or index.get("episode_chain_hash") != chain_hash):
        raise ValueError("Incumbent score index belongs to another sealed trajectory")
    binding = index.get("source_binding")
    if binding is None and expected_binding is not None:
        raise AuditIncomplete("A bound final cannot use unbound incumbent evaluations")
    if binding is not None:
        _check_source_binding(binding, run_id, config_hash, chain_hash)
        if binding.get("task", task) != task or binding.get("partition", "test") != "test":
            raise AuditIncomplete("Incumbent binding does not identify the test population")
        if expected_binding is not None and binding != expected_binding:
            raise AuditIncomplete("Final and incumbent scores use different test-source bindings")
    outcomes = {}
    for item in index["evaluations"]:
        artifact_id = item["artifact_id"]
        if artifact_id not in accepted or artifact_id in outcomes:
            raise ValueError("Unknown or duplicate incumbent artifact")
        receipt_path = (path.parent / item["receipt_path"]).resolve()
        if not receipt_path.is_relative_to(path.parent.resolve()):
            raise ValueError("Incumbent receipt escapes the offline directory")
        if file_digest(receipt_path) != item["receipt_sha256"]:
            raise ValueError("Incumbent receipt hash changed")
        receipt = _read(receipt_path)
        if binding is not None:
            _verify_offline_receipt(receipt, artifact_id, binding)
        elif receipt.get("source_binding") is not None:
            raise AuditIncomplete("Bound incumbent receipt requires a matching bound index")
        outcomes[artifact_id] = _receipt_outcome(receipt, artifact_id, task, threshold)
    if binding is None:
        return outcomes, "legacy_artifact_only", None
    return outcomes, "bound_sources", _population_hash(binding)


def read_run_metrics(config):
    """Return nullable launch outcomes, first-event shares and actual usage.

    FVB uses all metered operations through the first admission. FQB requires
    offline receipts for successive validation-selected incumbents. Scores of
    the final selection are deliberately never substituted for those receipts.

    input_tokens includes cached_input_tokens and uncached_input_tokens.
    generated_tokens includes both controller_output_tokens and
    worker_output_tokens. tool_calls counts all charged operations on tools.
    simulated_cost_usd applies the study tariff to Exact retrieval runs with
    a complete cache breakdown. The sealed online clock excludes offline
    testing. GPU allocation measures reserved time, not kernel utilization.
    Older records with no final timing receipt have null durations.
    """
    root = Path(config["run_directory"]).resolve()
    row = dict(status="not_run", delivery_valid=None, valid=None, qualified=None,
               ever_valid=None, validation_quality=None, offline_quality=None,
               tool_calls=None, input_tokens=None, generated_tokens=None,
               controller_output_tokens=None, worker_output_tokens=None, test_population_hash=None,
               cached_input_tokens=None, uncached_input_tokens=None, simulated_cost_usd=None,
               online_wall_seconds=None, gpu_allocation_seconds=None,
               online_wall_hours=None, gpu_allocation_hours=None,
               fvb=None, fqb=None, fvb_status="not_run", fqb_status="not_evaluated",
               usage_complete=None, accounting_known=None, budget_overrun=None,
               offline_evidence_binding=None, fqb_evidence_binding=None)
    if not (root / "ledger.sqlite3").exists():
        if (root / "result.json").exists():
            raise AuditIncomplete("Result has no durable ledger")
        return row
    run_id = config["run_id"]
    task_manifest = load_manifest(config["task_manifest"])
    task = task_manifest["task"]
    if (config.get("task_manifest_sha256") is not None
            and file_digest(config["task_manifest"]) != config["task_manifest_sha256"]):
        raise AuditIncomplete("Task manifest bytes differ from frozen configuration")
    contract_version = config["manifest"].get("task_contract_version")
    if contract_version is not None and contract_version != task + ":" + sha256(task_manifest):
        raise AuditIncomplete("Task manifest differs from frozen task contract")
    db = sqlite3.connect((root / "ledger.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        run = db.execute("SELECT initial,spent,manifest_hash FROM runs WHERE id=?", (run_id,)).fetchone()
        if run is None:
            raise AuditIncomplete("Run identity is missing from ledger")
        if run[2] != sha256(config):
            raise AuditIncomplete("Configuration differs from the durable launch manifest")
        initial, spent = map(json.loads, run[:2])
        if initial != config["budget"]:
            raise AuditIncomplete("Ledger budget differs from configuration")
        operations = {op_id: (json.loads(raw) if raw else None, state)
                      for op_id, raw, state in db.execute(
                          "SELECT id,receipt,state FROM operations WHERE run_id=? ORDER BY rowid", (run_id,))}
        roles = dict(db.execute("SELECT id,role FROM operations WHERE run_id=?", (run_id,)))
        records = []
        for raw, digest in db.execute("SELECT payload,hash FROM episodes WHERE run_id=? ORDER BY round", (run_id,)):
            episode = json.loads(raw)
            if sha256(episode) != digest:
                raise AuditIncomplete("Episode hash changed")
            records.append(episode)
        accepted = {identifier: json.loads(raw) for identifier, raw in db.execute(
            "SELECT id,payload FROM accepted WHERE run_id=?", (run_id,))}
        final = db.execute("SELECT payload FROM finalizations WHERE run_id=?", (run_id,)).fetchone()
        final = json.loads(final[0]) if final else None
    finally:
        db.close()
    if (root / "result.json").exists() and _read(root / "result.json") != final:
        raise AuditIncomplete("Exported result differs from durable finalization")
    chain_hash = sha256(records)
    if final and (final.get("run_id") != run_id or final.get("episode_chain_hash") != chain_hash):
        raise AuditIncomplete("Finalized episode chain changed")
    row["status"] = final["status"] if final else "in_progress"
    known = lambda receipt, state: state in ("complete", "overrun") and isinstance(receipt, dict) and (
        isinstance(receipt.get("cost"), list) and len(receipt["cost"]) == 2
        and all(type(c) is int and c >= 0 for c in receipt["cost"]))
    row["usage_complete"] = all(state == "complete" for _, state in operations.values())
    row["accounting_known"] = all(known(r, s) for r, s in operations.values())
    row["budget_overrun"] = any(s == "overrun" or bool(r and r.get("protocol_error"))
                                 for r, s in operations.values())
    if row["accounting_known"]:
        costs = [sum(r["cost"][i] for r, _ in operations.values()) for i in (0, 1)]
        if costs != spent:
            raise AuditIncomplete("Durable debits differ from operation receipts")
        # The token cap includes every branch and retry. The controller-output
        # comparison excludes Worker generations, including calls in failed stages.
        worker = sum(receipt["cost"][1] for key, (receipt, _) in operations.items()
                     if roles[key] == "worker")
        row.update(tool_calls=costs[0], generated_tokens=costs[1],
                   worker_output_tokens=worker, controller_output_tokens=costs[1] - worker,
                   **_input_totals(r for r, _ in operations.values()))
    complete = (final is not None and final["status"] != "audit_incomplete"
                and row["usage_complete"] and row["accounting_known"])
    if complete:
        for field in _TIME_METRICS:
            duration = final.get("resources", {}).get(field)
            if duration is None:
                continue
            if not _number(duration) or duration < 0:
                raise AuditIncomplete(f"Invalid sealed duration for {field}")
            row[field] = duration
            row[field.removesuffix("_seconds") + "_hours"] = duration / 3600
    if (complete and config.get("retrieval", {}).get("mode", "exact") == "exact"
            and row["uncached_input_tokens"] is not None):
        # Integer units of 1/100000 USD: $0.01 and $0.03 per thousand.
        row["simulated_cost_usd"] = (row["uncached_input_tokens"] + 3 * row["generated_tokens"]) / 100000
    row["ever_valid"] = True if accepted else (False if complete else None)
    row["fvb_status"] = "not_evaluated"

    # Identity and admission round are bound into each immutable package ID.
    rounds = {e["round"]: e for e in records}
    admissions = {}
    for identifier, package in accepted.items():
        metadata = package.get("metadata", {})
        episode = rounds.get(metadata.get("round"), {})
        if (package.get("artifact_id") != identifier
                or sha256({k: v for k, v in package.items() if k != "artifact_id"}) != identifier
                or metadata.get("run_id") != run_id
                or episode.get("checks", {}).get("CurrentExecution", True) is not True
                or episode.get("checks", {}).get("PathOK") is not True
                or episode.get("checks", {}).get("SubmitOK") is not True
                or episode.get("execution") is None):
            raise AuditIncomplete("Accepted package does not match its admission record")
        admissions.setdefault(metadata["round"], []).append(package)

    seen = set()
    tokens = 0
    prefix_known = True
    incumbents = []
    eligible = []
    incumbent = None
    for episode in records:
        ids = episode.get("usage_receipts", [])
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise AuditIncomplete("Duplicate operation in episode receipts")
        # Omitting a charged operation cannot make an event look earlier.
        expected = {identifier for identifier in operations if identifier.startswith(f"{run_id}:{episode['round']}:")}
        if set(ids) != expected:
            raise AuditIncomplete("Episode receipt list omits or misassigns metered operations")
        for identifier in ids:
            if identifier not in operations:
                raise AuditIncomplete("Episode points to missing operation")
            receipt, state = operations[identifier]
            if known(receipt, state):
                tokens += receipt["cost"][1]
            else:
                prefix_known = False
        seen.update(ids)
        if episode["round"] not in admissions:
            continue
        share = 100 * tokens / initial[1] if prefix_known and initial[1] > 0 else None
        eligible.extend(admissions[episode["round"]])
        incumbent = min(eligible, key=lambda p: (p["validation_score"] is None,
            -p["validation_score"] if p["validation_score"] is not None else 0, p["artifact_id"]))
        if row["fvb_status"] == "not_evaluated":
            row.update(fvb=share, fvb_status="observed" if share is not None else "usage_unknown")
        if not incumbents or incumbents[-1]["artifact_id"] != incumbent["artifact_id"]:
            incumbents.append(dict(round=episode["round"], artifact_id=incumbent["artifact_id"],
                                   generated_token_share=share))
    if complete and set(operations) != seen:
        raise AuditIncomplete("Finalized trajectory omits operation settlements")
    if not accepted and complete:
        row.update(fvb=100.0, fqb=100.0, fvb_status="confirmed_no_event", fqb_status="confirmed_no_event")
    row["incumbents"] = incumbents
    final_binding = None
    if complete and final.get("result") != incumbent:
        raise AuditIncomplete("Final selection differs from validation-best admission")
    if final and final.get("result"):
        _, package = verified_selected_package(root)
        row.update(delivery_valid=True, validation_quality=package["validation_score"],
                   selected_artifact=package["artifact_id"])
        offline = root.parent / "offline" / "offline_result.json"
        if offline.exists():
            receipt = _read(offline)
            binding = receipt.get("source_binding")
            final_binding = binding
            if binding is not None:
                _check_source_binding(binding, run_id, sha256(config), chain_hash)
                if binding.get("task") != task or binding.get("partition") != "test":
                    raise AuditIncomplete("Final binding does not identify the test population")
                _verify_offline_receipt(receipt, package["artifact_id"], binding)
                row["test_population_hash"] = _population_hash(binding)
            row["offline_evidence_binding"] = "bound_sources" if binding is not None else "legacy_artifact_only"
            row["valid"], row["qualified"], row["offline_quality"] = _receipt_outcome(
                receipt, package["artifact_id"], task,
                config["manifest"]["quality_threshold"])
    elif complete:
        row.update(delivery_valid=False, valid=False, qualified=False)
    if accepted and complete:
        outcomes, row["fqb_evidence_binding"], cohort = _incumbent_scores(
            root.parent / "offline" / "incumbent_scores.json",
            run_id=run_id, config_hash=sha256(config), chain_hash=chain_hash, accepted=accepted,
            task=task, threshold=config["manifest"]["quality_threshold"], expected_binding=final_binding)
        if cohort is not None:
            row["test_population_hash"] = cohort
        if (row["offline_evidence_binding"] == "legacy_artifact_only"
                and row["fqb_evidence_binding"] == "bound_sources"):
            raise AuditIncomplete("An unbound final cannot use bound incumbent evaluations")
        selected = row.get("selected_artifact")
        if (selected in outcomes and row["offline_evidence_binding"] is not None
                and outcomes[selected] != (row["valid"], row["qualified"], row["offline_quality"])):
            raise AuditIncomplete("Offline final and incumbent evaluations disagree")
        for incumbent in incumbents:
            outcome = outcomes.get(incumbent["artifact_id"])
            if outcome is None or outcome[1] is None:
                row["fqb_status"] = "missing_incumbent_evaluation"
                break
            if outcome[1]:
                share = incumbent["generated_token_share"]
                row.update(fqb=share, fqb_status="observed" if share is not None else "usage_unknown")
                break
        else:
            row.update(fqb=100.0, fqb_status="confirmed_no_event")
    return row


def aggregate_rows(rows):
    """Pool raw counts; average tasks within each seed, then compute sample SD.

    A partial block is not a complete seed. The full aggregate stays null until
    all declared task outcomes for that metric are known; available-block
    statistics and explicit denominators remain inspectable.
    """
    output = {}
    for variant in sorted({r["variant"] for r in rows}):
        selected = [r for r in rows if r["variant"] == variant]
        identities = [(_instance(r), r["seed"]) for r in selected]
        if len(identities) != len(set(identities)):
            raise ValueError("Duplicate task/seed within an aggregation arm")
        seeds = sorted({r["seed"] for r in selected})
        tasks = {_instance(r) for r in selected}
        by_seed = {}
        metrics = ("qualified", "valid", "ever_valid", "fvb", "fqb", *_RESOURCE_METRICS)
        for seed in seeds:
            block = [r for r in selected if r["seed"] == seed]
            values = {}
            for metric in metrics:
                known = [r[metric] for r in block if r.get(metric) is not None]
                value = statistics.mean(known) if len(known) == len(tasks) == len(block) else None
                if metric in ("qualified", "valid", "ever_valid") and value is not None:
                    value *= 100
                values[metric] = {"value": value, "known": len(known), "expected_tasks": len(tasks)}
            by_seed[str(seed)] = values
        summaries = {}
        for metric in metrics:
            values = [by_seed[str(seed)][metric]["value"] for seed in seeds]
            available = [v for v in values if v is not None]
            all_known = len(available) == len(seeds)
            summaries[metric] = {
                "mean": statistics.mean(available) if all_known and available else None,
                "sample_sd": statistics.stdev(available) if all_known and len(available) > 1 else None,
                "complete_seed_blocks": len(available), "expected_seed_blocks": len(seeds),
                "available_block_mean": statistics.mean(available) if available else None,
                "available_block_sample_sd": statistics.stdev(available) if len(available) > 1 else None}
        pooled = {}
        for name, metric in (("Q", "qualified"), ("V", "valid"), ("E", "ever_valid")):
            count = sum(r.get(metric) is True for r in selected)
            known = sum(type(r.get(metric)) is bool for r in selected)
            pooled[name] = {"count": count if known == len(selected) else None,
                            "observed_count": count, "known": known, "denominator": len(selected),
                            "rate_percent": 100 * count / len(selected) if known == len(selected) else None}
        native, validation = {}, {}
        for task in sorted({r["task"] for r in selected}):
            values, validation_values = defaultdict(list), defaultdict(list)
            for r in selected:
                if r["task"] != task:
                    continue
                if _scoreable(r):
                    values[r["seed"]].append(r["offline_quality"])
                # Keep validation artifacts separate from held-out scores.
                # Its selection and denominator never depend on test scores.
                if r.get("delivery_valid") is True and _number(r.get("validation_quality")):
                    validation_values[r["seed"]].append(r["validation_quality"])
            native[task] = _native_summary(values)
            if any(r["task"] == task and "validation_quality" in r for r in selected):
                validation[task] = _native_summary(validation_values)
        output[variant] = dict(pooled=pooled, seed_blocks=by_seed, summaries=summaries,
                               native_by_task=native, validation_by_task=validation)
    return output


def _instance(row):
    return row["task"], row.get("workflow")


def _scoreable(row):
    return row.get("valid") is True and _number(row.get("offline_quality"))


def _native_summary(values):
    """Each available seed has equal weight, even when task coverage differs."""
    means = {str(seed): statistics.mean(values[seed]) for seed in sorted(values)}
    return {"n": sum(map(len, values.values())), "seed_blocks": means,
            "mean": statistics.mean(means.values()) if means else None,
            "sample_sd": statistics.stdev(means.values()) if len(means) > 1 else None}


def _bootstrap(values, reference=None):
    """Resample whole seed blocks, retaining the pairing for normalized use."""
    if len(values) < 2:
        return None
    import numpy as np
    rng = np.random.Generator(np.random.PCG64(20261001))
    indices = rng.integers(len(values), size=(10000, len(values)))
    estimates = np.asarray(values)[indices].mean(axis=1)
    if reference is not None:
        denominator = np.asarray(reference)[indices].mean(axis=1)
        if (denominator == 0).any():
            return None
        estimates = 100 * estimates / denominator
    return np.percentile(estimates, [2.5, 97.5], method="linear").tolist()


def _paired_resource(pairs, metric, seeds, instances):
    blocks = defaultdict(list)
    for a, b in pairs:
        left, right = a.get(metric), b.get(metric)
        if left is None or right is None:
            continue
        if not all(_number(v) and v >= 0 for v in (left, right)):
            raise ValueError(f"Invalid {metric} measurement")
        blocks[a["seed"]].append((left, right))
    result = dict(known_pairs=sum(map(len, blocks.values())), expected_pairs=len(pairs),
                  mean_difference=None, sample_sd_difference=None, ci95_difference=None,
                  normalized_percent=None, ci95_normalized_percent=None)
    if any(len(blocks[seed]) != len(instances) for seed in seeds):
        return result
    arm = [statistics.mean(x for x, _ in blocks[seed]) for seed in seeds]
    base = [statistics.mean(y for _, y in blocks[seed]) for seed in seeds]
    differences = [x - y for x, y in zip(arm, base)]
    result.update(mean_difference=statistics.mean(differences),
                  sample_sd_difference=statistics.stdev(differences) if len(seeds) > 1 else None,
                  ci95_difference=_bootstrap(differences))
    if statistics.mean(base) > 0:
        result.update(normalized_percent=100 * statistics.mean(arm) / statistics.mean(base),
                      ci95_normalized_percent=_bootstrap(arm, base))
    return result


def _signed_rank_p(differences):
    """Exact two-sided Wilcoxon sign flips, omitting zeros and midranking ties."""
    if not differences:
        return None
    nonzero = sorted((abs(d), d > 0) for d in differences if d)
    # Twice each rank is integral. Count attainable signed-rank sums without
    # enumerating sign vectors, so tied observations have their full weight.
    i, positive, ways = 0, 0, [1]
    while i < len(nonzero):
        j = i + 1
        while j < len(nonzero) and nonzero[j][0] == nonzero[i][0]:
            j += 1
        rank = i + 1 + j
        for _, above_zero in nonzero[i:j]:
            if above_zero:
                positive += rank
            ways.extend([0] * rank)
            for k in range(len(ways) - 1, rank - 1, -1):
                ways[k] += ways[k - rank]
        i = j
    tail = min(positive, len(ways) - 1 - positive)
    return min(1.0, 2 * sum(ways[:tail + 1]) / 2 ** len(nonzero))


def paired_statistics(rows, reference="mono2"):
    """Paired effects for each controller minus the reference (Two-pass).

    Pair by task, workflow and seed. Binary tests use individual matched
    launches, while uncertainty intervals resample the paired seed blocks.
    Native effects use only pairs in which both final outputs were scoreable.

    Each resources entry reports mean_difference, sample_sd_difference and
    ci95_difference in the original units (tokens, calls, simulated USD,
    seconds or hours).
    normalized_percent is 100 times the ratio of method and reference means.
    ci95_normalized_percent recomputes that ratio on paired bootstrap draws.
    Missing measurements and undefined ratios are reported as null.
    """
    arms = defaultdict(dict)
    for row in rows:
        key = (_instance(row), row["seed"])
        arm = arms[row["variant"]]
        if key in arm:
            raise ValueError("Duplicate paired launch")
        arm[key] = row
    if reference not in arms:
        return {}
    base = arms[reference]
    output = {}
    instances = {k[0] for k in base}
    seeds = sorted({k[1] for k in base})
    binary = ("qualified", "valid", "ever_valid")
    for name, arm in arms.items():
        if name == reference:
            continue
        if arm.keys() != base.keys():
            raise ValueError("Unmatched task, workflow or seed across arms")
        pairs = [(arm[key], base[key]) for key in base]
        native = {task: defaultdict(list) for task, _ in instances}
        for a, b in pairs:
            if a.get("paired_inputs_hash") != b.get("paired_inputs_hash"):
                raise ValueError("Paired initial inputs differ")
            if (a.get("test_population_hash") and b.get("test_population_hash")
                    and a["test_population_hash"] != b["test_population_hash"]):
                raise ValueError("Paired held-out populations differ")
            if _scoreable(a) and _scoreable(b):
                # Decimal subtraction preserves ties in reported decimal scores.
                diff = Decimal(str(a["offline_quality"])) - Decimal(str(b["offline_quality"]))
                native[a["task"]][a["seed"]].append(float(diff))
        native_stats = {}
        for task, deltas in native.items():
            stats = _native_summary(deltas)
            values = list(stats["seed_blocks"].values())
            stats.update(wilcoxon_p=_signed_rank_p(values), ci95=_bootstrap(values))
            native_stats[task] = stats
        effects = {}
        for metric in (*binary, "fvb", "fqb"):
            blocks = defaultdict(list)
            wins = losses = 0
            for a, b in pairs:
                left, right = a.get(metric), b.get(metric)
                if left is None or right is None:
                    continue
                delta = left - right
                if metric in binary:
                    wins += int(delta > 0)
                    losses += int(delta < 0)
                    delta *= 100
                blocks[a["seed"]].append(delta)
            known = sum(map(len, blocks.values()))
            values = [statistics.mean(blocks[seed]) for seed in seeds
                      if len(blocks[seed]) == len(instances)]
            full = len(values) == len(seeds)
            result = {"known_pairs": known, "expected_pairs": len(pairs),
                      "mean_pp": statistics.mean(values) if full else None,
                      "sample_sd_pp": statistics.stdev(values) if full and len(values) > 1 else None,
                      "ci95_pp": _bootstrap(values) if full else None}
            if metric in binary:
                n = wins + losses
                tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
                result.update(wins=wins, losses=losses, ties=known - n,
                              mcnemar_p=min(1.0, 2 * tail / 2**n) if full else None)
            effects[metric] = result
        resources = {metric: _paired_resource(pairs, metric, seeds, instances)
                     for metric in _RESOURCE_METRICS}
        output[name] = {"reference": reference, "effects": effects, "native_by_task": native_stats,
                        "resources": resources}
    return output
