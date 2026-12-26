"""Evidence and Action validators. One invalid item rejects the entire object."""
from __future__ import annotations

import copy
from .contracts import (ValidationError, candidate_identity, canonical_json, cost_pair,
    evaluate_predicate, functional_signature, identifier, object_keys,
    predicate_fields, resolve_reference, string_set, typed_equal,
    validate_json, validate_type)


def _refs(refs, sources):
    if type(refs) is not list:
        raise ValidationError("source_refs must be an array")
    values = [resolve_reference(r, sources) for r in refs]
    if len({canonical_json(r) for r in refs}) != len(refs):
        raise ValidationError("duplicate source reference")
    return values


def _derive(op, values):
    if any(v is None for v in values):
        raise ValidationError("derivation input unavailable")
    try:
        if op == "identity" and len(values) == 1:
            return values[0]
        if op == "length" and len(values) == 1 and type(values[0]) in (str, list, dict):
            return len(values[0])
        if op in ("all", "any") and values and all(type(v) is bool for v in values):
            return all(values) if op == "all" else any(values)
        if not values or any(type(v) not in (int, float) for v in values):
            raise ValidationError("nonnumeric derivation inputs")
        if op == "add":
            return sum(values)
        if op == "multiply":
            result = 1
            for v in values:
                result *= v
            return result
        if op == "subtract" and len(values) == 2:
            return values[0] - values[1]
        if op == "divide" and len(values) == 2:
            return values[0] / values[1]
    except (ZeroDivisionError, OverflowError):
        raise ValidationError("undefined derivation") from None
    raise ValidationError("unsupported registered derivation")


def _supports_failure(predicate, fields, cited, manifest):
    """A failing AND needs one witnessed failure, a failing OR needs all.

    A reference to a passing sibling or an unknown field cannot diagnose the
    failure. predicate_fields has already checked the entire registry tree.
    """
    spec = manifest["predicates"][predicate]
    if spec["op"] in ("all", "any"):
        failed = (_supports_failure(child, fields, cited, manifest) for child in spec["predicates"])
        return any(failed) if spec["op"] == "all" else all(failed)
    refs = {canonical_json(r) for r in fields[spec["field"]]["source_refs"]}
    return bool(refs) and refs <= cited and not evaluate_predicate(predicate, fields, manifest)


def validate_evidence(obj, manifest, sources):
    validate_json(obj)
    object_keys(obj, ("round", "workspace_hash", "fields", "gaps"))
    if type(obj["round"]) is not int or obj["round"] < 0:
        raise ValidationError("round must be a nonnegative integer")
    if "round" in manifest and obj["round"] != manifest["round"]:
        raise ValidationError("Evidence round does not match current launch round")
    if obj["workspace_hash"] != manifest.get("workspace_hash") or type(obj["workspace_hash"]) is not str:
        raise ValidationError("workspace version mismatch")
    if type(obj["fields"]) is not list or type(obj["gaps"]) is not list:
        raise ValidationError("fields/gaps must be arrays")
    # The host (never the model) names this round's immutable observation.
    # Older records can inform diagnosis but cannot witness current inputs.
    current_id = manifest.get("observation_source_id")
    current = {}
    if current_id is not None:
        identifier(current_id)
        source = sources.get(current_id)
        if type(source) is not dict:
            raise ValidationError("current observation source missing")
        current = resolve_reference({"source_id": current_id, "sha256": source.get("sha256"),
                                     "pointer": "/fields"}, sources)
        if type(current) is not dict:
            raise ValidationError("invalid current observation fields")
    fields = {}
    for f in obj["fields"]:
        object_keys(f, ("name", "value", "status", "source_refs", "derivation"))
        if type(f["name"]) is not str or f["name"] not in manifest.get("fields", {}) or f["name"] in fields:
            raise ValidationError("unknown/duplicate field")
        if f["status"] not in ("observed", "derived", "unavailable"):
            raise ValidationError("invalid field status")
        _refs(f["source_refs"], sources)
        if current_id is not None:
            pointer = "/fields/" + f["name"].replace("~", "~0").replace("/", "~1")
            if f["status"] == "observed":
                if any(r["source_id"] != current_id or r["pointer"] != pointer for r in f["source_refs"]):
                    raise ValidationError("observed field must cite its current workspace value")
            elif current.get(f["name"]) is not None:
                raise ValidationError("cannot replace a current observed value")
        if f["status"] == "unavailable":
            if f["value"] is not None or f["source_refs"] or f["derivation"] is not None:
                raise ValidationError("unavailable field must be null and unsupported")
        else:
            validate_type(f["value"], manifest["fields"][f["name"]])
            if f["value"] is None:
                raise ValidationError("null measurement must be unavailable")
            if not f["source_refs"]:
                raise ValidationError("supported field needs references")
        fields[f["name"]] = f
    if set(fields) != set(manifest.get("fields", {})):
        raise ValidationError("incomplete Evidence: missing registered fields")
    checked = set()
    def check(name, visiting):
        if name in checked:
            return
        if name in visiting or name not in fields:
            raise ValidationError("missing/cyclic derivation input")
        f = fields[name]
        if f["status"] == "observed":
            if f["derivation"] is not None:
                raise ValidationError("observed field cannot declare derivation")
            if not all(typed_equal(f["value"], v) for v in _refs(f["source_refs"], sources)):
                raise ValidationError("observed value differs from typed source")
        elif f["status"] == "derived":
            identifier(f["derivation"])
            rule = manifest.get("derivations", {}).get(f["derivation"])
            if type(rule) is not dict or type(rule.get("inputs")) is not list:
                raise ValidationError("unregistered derivation")
            if rule.get("output", name) != name:
                raise ValidationError("derivation not registered for this output field")
            for inp in rule["inputs"]:
                if type(inp) is not str:
                    raise ValidationError("invalid derivation input field")
                check(inp, visiting | {name})
            inputs = [fields[inp] for inp in rule["inputs"]]
            if any(x["status"] == "unavailable" for x in inputs):
                raise ValidationError("derivation uses unavailable field")
            expected_refs = {canonical_json(ref) for x in inputs for ref in x["source_refs"]}
            if {canonical_json(ref) for ref in f["source_refs"]} != expected_refs:
                raise ValidationError("derivation references differ from registered inputs")
            value = _derive(rule.get("op"), [x["value"] for x in inputs])
            if not typed_equal(value, f["value"]):
                raise ValidationError("derived value differs from registered computation")
        checked.add(name)
    for name in fields:
        check(name, set())
    gaps = set()
    registry = manifest.get("gap_registry", {})
    for gap in obj["gaps"]:
        object_keys(gap, ("id", "kind", "target_predicate", "source_refs"))
        identifier(gap["id"])
        registered = registry.get(gap["id"])
        if gap["id"] in gaps or type(registered) is not dict:
            raise ValidationError("unknown/duplicate gap")
        if gap["kind"] not in ("delivery", "quality") or any(gap[k] != registered.get(k) for k in ("kind", "target_predicate")):
            raise ValidationError("gap differs from registry")
        if evaluate_predicate(gap["target_predicate"], obj, manifest):
            raise ValidationError("gap cites satisfied predicate")
        if not gap["source_refs"]:
            raise ValidationError("gap requires an observed source")
        _refs(gap["source_refs"], sources)
        available = {canonical_json(ref) for name in predicate_fields(gap["target_predicate"], manifest)
                     for ref in fields.get(name, {}).get("source_refs", [])}
        cited = {canonical_json(ref) for ref in gap["source_refs"]}
        if not cited <= available or not _supports_failure(gap["target_predicate"], fields, cited, manifest):
            raise ValidationError("gap does not cite predicate evidence")
        gaps.add(gap["id"])
    return copy.deepcopy(obj)


def _entry(entry, operation, manifest):
    if type(entry) is not dict:
        raise ValidationError("executable_entry must be an object")
    kind = entry.get("kind")
    if kind == "react":
        object_keys(entry, ("kind", "instruction"), ("supplied_code", "patch"))
        if type(entry["instruction"]) is not str or not entry["instruction"].strip():
            raise ValidationError("empty worker instruction")
        if any(type(entry[k]) is not str for k in ("supplied_code", "patch") if k in entry):
            raise ValidationError("code/patch must be exact strings")
    elif kind == "command":
        object_keys(entry, ("kind", "argv"))
        if type(entry["argv"]) is not list or not entry["argv"] or any(type(x) is not str or not x for x in entry["argv"]):
            raise ValidationError("invalid command argv")
        allowed = operation.get("allowed_commands", manifest.get("allowed_commands", []))
        if not allowed or entry["argv"] not in allowed:
            raise ValidationError("command is not registered for execution")
    else:
        raise ValidationError("unregistered executable kind")
    if kind not in operation.get("entry_kinds", ["react"]):
        raise ValidationError("entry kind not permitted by operation")


def _delivery_targets(gaps, evidence, manifest):
    """Include indirect blockers, descending only into unmet prerequisites."""
    def blockers(predicate):
        if evaluate_predicate(predicate, evidence, manifest):
            return
        yield predicate
        node = manifest["predicates"][predicate]
        if node["op"] in ("all", "any"):
            for child in node["predicates"]:
                yield from blockers(child)

    priority = {key for key, gap in gaps.items() if gap["kind"] == "delivery"}
    pending = list(priority)
    while pending:
        gap_id = pending.pop()
        required = manifest["gap_registry"][gap_id].get("prerequisites", [])
        prerequisites = {child for pred in required for child in blockers(pred)}
        for key, gap in gaps.items():
            if key not in priority and gap["target_predicate"] in prerequisites:
                pending.append(key)
                priority.add(key)
    return priority


def validate_candidates(objects, evidence, manifest, profiles=None):
    validate_json(objects)
    if type(objects) is not list:
        raise ValidationError("Action must return an array")
    profiles = [] if profiles is None else profiles
    gaps = {g["id"]: g for g in evidence["gaps"]}
    delivery = _delivery_targets(gaps, evidence, manifest)
    by_group = {}
    signatures = set()
    for original in objects:
        object_keys(original, ("action_id", "target_group", "profile", "provisional", "recovery"))
        identifier(original["action_id"])
        if type(original["provisional"]) is not bool:
            raise ValidationError("provisional must be boolean")
        group = string_set(original["target_group"])
        if not group or not set(group) <= set(gaps):
            raise ValidationError("candidate must target current nonempty gap group")
        p = copy.deepcopy(original["profile"])
        object_keys(p, ("profile_id", "applicability", "input_contract", "executable_entry", "tool_permissions", "output_contract"))
        identifier(p["profile_id"])
        object_keys(p["applicability"], ("operation", "gap_ids"))
        p["applicability"]["gap_ids"] = string_set(p["applicability"]["gap_ids"])
        if p["applicability"]["gap_ids"] != group:
            raise ValidationError("Profile applicability must match target group")
        identifier(p["applicability"]["operation"])
        operation = manifest.get("operations", {}).get(p["applicability"]["operation"])
        if type(operation) is not dict:
            raise ValidationError("unregistered operation")
        if type(operation.get("replay_safe", False)) is not bool:
            raise ValidationError("replay_safe must be a Boolean")
        for name in ("input_contract", "output_contract", "tool_permissions"):
            p[name] = string_set(p[name])
            if p[name] != sorted(operation.get(name, [])):
                raise ValidationError("Profile expands or changes registered operation contract")
        if not p["output_contract"] or not set(p["tool_permissions"]) <= set(manifest.get("allowed_tools", [])):
            raise ValidationError("missing output contract or expanded tool permissions")
        if operation.get("diagnostic", False) and not set(p["tool_permissions"]) <= set(manifest.get("read_only_tools", [])):
            raise ValidationError("diagnostic operation requests state-changing tools")
        for pred in p["input_contract"]:
            if not evaluate_predicate(pred, evidence, manifest):
                raise ValidationError("required input unavailable or predicate fails")
        for pred in p["output_contract"]:
            predicate_fields(pred, manifest)
        for gap in group:
            spec = manifest["gap_registry"][gap]
            for pred in spec.get("prerequisites", []):
                if pred not in p["input_contract"] or not evaluate_predicate(pred, evidence, manifest):
                    raise ValidationError("gap prerequisite not satisfied/declared")
            if spec["target_predicate"] not in operation.get("target_predicates", p["output_contract"]):
                raise ValidationError("operation does not target the declared outcome")
        _entry(p["executable_entry"], operation, manifest)
        recovery = original["recovery"]
        if recovery is not None:
            object_keys(recovery, ("kind", "failed_episode_id", "repair_note"))
            identifier(recovery["failed_episode_id"])
            if recovery["kind"] == "retry":
                if recovery["repair_note"] is not None:
                    raise ValidationError("unchanged retry must have null repair note")
            elif recovery["kind"] == "correction":
                if type(recovery["repair_note"]) is not str or not recovery["repair_note"].strip():
                    raise ValidationError("correction requires repair note")
            else:
                raise ValidationError("invalid recovery kind")
        identity = candidate_identity(p, manifest)
        signature = identity["_signature"]
        reusable = [q for q in profiles
                    if string_set(q["applicability"]["gap_ids"]) == group
                    and functional_signature(q, manifest) == signature]
        if reusable and not (recovery and recovery["kind"] == "correction"):
            if not any(typed_equal(p["executable_entry"], q["executable_entry"]) for q in reusable):
                raise ValidationError("compatible Profile must reuse its exact executable entry")
            if original["provisional"]:
                raise ValidationError("reused Profile cannot be marked provisional")
        elif not original["provisional"]:
            raise ValidationError("new/corrected Profile must be provisional")
        result = copy.deepcopy(original)
        result.update(profile=p, target_group=group, **identity,
                      _tier=0 if delivery.intersection(group) else 1,
                      _stage_cap=cost_pair(operation["stage_cap"]),
                      _checker_reserve=None if operation.get("checker_reserve") is None else cost_pair(operation["checker_reserve"]),
                      _replay_safe=bool(operation.get("replay_safe", False)))
        # Action supplies one complete array. Reject aliases as duplicates,
        # rather than silently changing that array before Budget sees it.
        if tuple(group) in by_group:
            raise ValidationError("duplicate candidates for one outcome group")
        if signature in signatures:
            raise ValidationError("duplicate functional signature in candidate array")
        signatures.add(signature)
        by_group[tuple(group)] = result
    return sorted(by_group.values(), key=lambda x: x["action_id"])
