"""Validate JSON structure and trace field values to their declared sources."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re


class ValidationError(ValueError):
    """A typed controller/provenance failure; callers must settle incurred usage."""


def parse_response(text):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result: raise ValidationError("Duplicate JSON key")
            result[key]=value
        return result
    result=json.loads(text,object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValidationError("Nonfinite JSON")))
    # json.loads also accepts an overflowing exponent such as 1e400.
    validate_json(result)
    return result


def canonical_json(value):
    validate_json(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


source_digest = digest


def validate_json(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValidationError("nonfinite JSON number")
        return
    if type(value) is list:
        for item in value:
            validate_json(item)
        return
    if type(value) is dict:
        if any(type(k) is not str for k in value):
            raise ValidationError("JSON object keys must be strings")
        for item in value.values():
            validate_json(item)
        return
    raise ValidationError("non-JSON value")


def object_keys(obj, required, optional=()):
    if type(obj) is not dict:
        raise ValidationError("expected object")
    if set(obj) - set(required) - set(optional) or set(required) - set(obj):
        raise ValidationError("unknown or missing object keys")


def identifier(value):
    if type(value) is not str or not re.fullmatch(r"[A-Za-z0-9_.:/-]+", value):
        raise ValidationError("invalid identifier")
    return value


def string_set(value):
    if type(value) is not list or any(type(x) is not str or not x for x in value):
        raise ValidationError("expected string array")
    if len(set(value)) != len(value):
        raise ValidationError("duplicate array entry")
    return sorted(value)


def cost_pair(value):
    if type(value) is not list or len(value) != 2 or any(type(x) is not int or x < 0 for x in value):
        raise ValidationError("cost must be two nonnegative integer units")
    return value[:]


def typed_equal(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(typed_equal(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(typed_equal(a, b) for a, b in zip(left, right))
    return left == right


def validate_type(value, specification):
    specification = {"type": specification} if type(specification) is str else specification
    if type(specification) is not dict or type(specification.get("type")) is not str:
        raise ValidationError("invalid registered field type")
    typ = specification.get("type")
    valid = {"string": type(value) is str, "integer": type(value) is int,
             "number": type(value) in (int, float), "boolean": type(value) is bool,
             "array": type(value) is list, "object": type(value) is dict,
             "null": value is None}.get(typ, False)
    if not valid:
        raise ValidationError("value has wrong registered type")
    validate_json(value)
    if "enum" in specification and not any(typed_equal(value, x) for x in specification["enum"]):
        raise ValidationError("value outside registered enum")
    if typ == "array" and "items" in specification:
        for item in value:
            validate_type(item, specification["items"])
    if typ == "object" and "properties" in specification:
        props = specification["properties"]
        object_keys(value, specification.get("required", []), props)
        for name, item in value.items():
            validate_type(item, props[name])


def resolve_reference(ref, sources):
    object_keys(ref, ("source_id", "sha256", "pointer"))
    identifier(ref["source_id"])
    if type(ref["sha256"]) is not str or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]):
        raise ValidationError("invalid source hash")
    if (type(ref["pointer"]) is not str
            or (ref["pointer"] and not ref["pointer"].startswith("/"))
            or re.search(r"~(?![01])", ref["pointer"])):
        raise ValidationError("invalid JSON pointer")
    source = sources.get(ref["source_id"])
    if type(source) is not dict or "payload" not in source:
        raise ValidationError("unresolved source")
    if source.get("partition") in ("test", "hidden_test", "held_out_test") or source.get("hidden_test"):
        raise ValidationError("hidden test source excluded")
    actual = source_digest(source["payload"])
    if ref["sha256"] != actual or source.get("sha256") != actual:
        raise ValidationError("source content/hash mismatch")
    value = source["payload"]
    for part in ref["pointer"].split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        try:
            if type(value) is list:
                if not re.fullmatch(r"0|[1-9][0-9]*", part):
                    raise KeyError(part)
                value = value[int(part)]
            elif type(value) is dict:
                value = value[part]
            else:
                raise KeyError(part)
        except (KeyError, IndexError, ValueError):
            raise ValidationError("unresolved source pointer") from None
    return copy.deepcopy(value)


def field_map(evidence_or_fields):
    if type(evidence_or_fields) is not dict:
        raise ValidationError("expected Evidence or field mapping")
    if "fields" in evidence_or_fields and type(evidence_or_fields["fields"]) is list:
        return {f["name"]: f for f in evidence_or_fields["fields"]}
    return evidence_or_fields


def predicate_fields(predicate_id, manifest, seen=None):
    """Resolve and validate the entire tree, even for deferred output checks."""
    identifier(predicate_id)
    seen = set() if seen is None else set(seen)
    if predicate_id in seen:
        raise ValidationError("cyclic predicate registry")
    seen.add(predicate_id)
    pred = manifest.get("predicates", {}).get(predicate_id)
    if type(pred) is not dict:
        raise ValidationError("unregistered predicate")
    op = pred.get("op")
    if op in ("all", "any"):
        children = string_set(pred.get("predicates"))
        if not children:
            raise ValidationError("empty compound predicate")
        return set().union(*(predicate_fields(p, manifest, seen) for p in children))
    if op not in ("exists", "truthy", "eq", "ne", "in", "gt", "ge", "lt", "le"):
        raise ValidationError("unknown registered predicate operation")
    if type(pred.get("field")) is not str or pred["field"] not in manifest.get("fields", {}):
        raise ValidationError("predicate references an unregistered field")
    field = manifest["fields"][pred["field"]]
    kind = field.get("type") if type(field) is dict else field
    if op == "truthy" and kind != "boolean":
        raise ValidationError("truthy predicate requires a Boolean field")
    if op not in ("exists", "truthy"):
        if "value" not in pred or (op == "in" and type(pred["value"]) is not list):
            raise ValidationError("invalid registered predicate value")
        if op in ("gt", "ge", "lt", "le"):
            if kind not in ("number", "integer") or type(pred["value"]) not in (int, float):
                raise ValidationError("numeric predicate requires a numeric field and bound")
        else:
            for expected in (pred["value"] if op == "in" else [pred["value"]]):
                validate_type(expected, field)
        validate_json(pred["value"])
    return {pred["field"]}


def evaluate_predicate(predicate_id, evidence_or_fields, manifest, _seen=None):
    """Evaluate a registered predicate; missing/unavailable fields never pass.

    Input may be an Evidence object or a mapping of field names to typed values
    or records containing ``value`` and ``status``. Comparisons never eval code.
    """
    if _seen is None:
        predicate_fields(predicate_id, manifest)
    seen = set() if _seen is None else set(_seen)
    if predicate_id in seen:
        raise ValidationError("cyclic predicate registry")
    seen.add(predicate_id)
    pred = manifest.get("predicates", {}).get(predicate_id)
    if type(pred) is not dict:
        raise ValidationError("unregistered predicate")
    fields = field_map(evidence_or_fields)
    op = pred.get("op")
    if op in ("all", "any"):
        children = pred.get("predicates")
        if type(children) is not list or not children:
            raise ValidationError("empty compound predicate")
        # No short-circuit: invalid registry references must not disappear.
        values = [evaluate_predicate(x, fields, manifest, seen) for x in children]
        return all(values) if op == "all" else any(values)
    name = pred.get("field")
    if name not in fields:
        return False
    record = fields[name]
    field = manifest["fields"][name]
    kind = field.get("type") if type(field) is dict else field
    # A raw object-valued observation can itself have a status property.
    if type(record) is dict and "status" in record and (kind != "object" or "source_refs" in record):
        if record["status"] not in ("observed", "derived"):
            return False
        value = record.get("value")
    else:
        value = record
    if value is None:
        return False
    # The post-execution checker can supply raw state without going through
    # Evidence. A malformed value must not pass even an exists/ne predicate.
    try:
        validate_type(value, field)
    except ValidationError:
        return False
    if op == "exists":
        return True
    if op == "truthy":
        return value is True
    expected = pred.get("value")
    if op == "eq":
        return typed_equal(value, expected)
    if op == "ne":
        return not typed_equal(value, expected)
    if op == "in":
        if type(expected) is not list:
            raise ValidationError("in predicate needs list")
        return any(typed_equal(value, item) for item in expected)
    if op in ("gt", "ge", "lt", "le"):
        if type(value) not in (int, float) or type(expected) not in (int, float):
            return False
        return {"gt": value > expected, "ge": value >= expected,
                "lt": value < expected, "le": value <= expected}[op]
    raise ValidationError("unknown registered predicate operation")


def functional_signature(profile, manifest):
    return digest({"task_contract_version": manifest["task_contract_version"],
                   "operation": profile["applicability"]["operation"],
                   "input_contract": sorted(profile["input_contract"]),
                   "output_contract": sorted(profile["output_contract"]),
                   "tool_permissions": sorted(profile["tool_permissions"])})


def revision_hash(profile, manifest=None):
    manifest = {} if manifest is None else manifest
    operation = manifest.get("operations", {}).get(profile["applicability"]["operation"], {})
    return digest({"executable_entry": profile["executable_entry"],
                   "worker_prompt": manifest.get("worker_prompt", ""),
                   "program_hashes": operation.get("program_hashes", {})})


def candidate_identity(profile, manifest):
    """Canonical identity shared by Action validation and Budget admission."""
    signature = functional_signature(profile, manifest)
    group = string_set(profile["applicability"]["gap_ids"])
    key = digest({"target_group": group, "signature": signature})
    return {"_signature": signature, "_key": key, "_revision": revision_hash(profile, manifest),
            "action_id": "a-" + key[:24]}
