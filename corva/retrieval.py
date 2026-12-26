"""Compatible role retrieval with complete exact Budget statistics.

Semantic controls use a frozen, receipt-backed embedding index. They do not
call an encoder during a controller run or substitute vectors on cache misses.
Build an index for each bank snapshot with corva.retrieval_index before replay.
"""
from __future__ import annotations
import copy
import math
import time
from .contracts import (ValidationError, canonical_json, digest, identifier,
                        object_keys, string_set, typed_equal, validate_json)

COMPATIBILITY_KEYS = ("task_contract_version", "schema_version", "permission_version",
                      "executor_version", "metric_version", "validation_partition")


def _online_only(value):
    """Reject explicitly tagged offline evidence before retrieval or encoding.

    This is a structural check. The bank owner still has to audit free text,
    images and source membership for leakage.
    """
    if type(value) is dict:
        for key, item in value.items():
            field = key.lower().replace("-", "_")
            if ((field in {"partition", "split", "source_partition", "validation_partition"}
                    and type(item) is str and item.lower().replace("-", "_") in
                    {"test", "hidden_test", "held_out_test", "heldout_test", "offline_test"})
                    or (field == "hidden_test" and item)
                    or (field in {"test_score", "test_label", "test_labels", "test_predictions", "offline_quality",
                                  "held_out_score", "heldout_score"} and item is not None)):
                raise ValidationError("Hidden test information cannot enter the online bank")
            _online_only(item)
    elif type(value) is list:
        for item in value:
            _online_only(item)


def bank_records(bank):
    if type(bank) is dict:
        if bank.get("complete") is not True:
            raise ValidationError("incomplete bank cannot support exact retrieval")
        metadata = {k: v for k, v in bank.items() if k != "episodes"}
        validate_json(metadata)
        _online_only(metadata)
        bank = bank.get("episodes")
    if type(bank) is not list:
        raise ValidationError("bank must contain complete episode list")
    validate_json(bank)
    _online_only(bank)
    # IDs are global to a bank. Checking uniqueness only *after* compatibility
    # filtering would let an incompatible Profile join a selected ID later.
    seen = {}
    for row in bank:
        if type(row) is not dict or type(row.get("episode_id")) is not str or not row["episode_id"]:
            raise ValidationError("bank episode lacks immutable ID")
        episode_id = row["episode_id"]
        if episode_id in seen and not typed_equal(seen[episode_id], row):
            raise ValidationError("conflicting immutable episode ID")
        seen[episode_id] = row
    return list(seen.values())


def compatible(record, manifest):
    return all(k in record and k in manifest and record[k] is not None
               and typed_equal(record[k], manifest[k]) for k in COMPATIBILITY_KEYS)


def _matches(value, expected):
    if type(value) is list and type(expected) is list:
        return any(typed_equal(a, b) for a in value for b in expected)
    return typed_equal(value, expected)


def exact_retrieve(role, bank, manifest, keys=None, max_bytes=None):
    """Return all compatible exact matches in episode-ID order.

    ``keys`` addresses ``record['retrieval_keys'][role]``. Array-valued field/gap
    keys match on overlap; scalar operation/signature keys match exactly. Missing
    keys never act as wildcards. Role projection must be stored under ``views``;
    Budget reads the complete episode because it never consumes model context.
    ``max_bytes`` rejects the whole Evidence/Action input if it cannot fit.
    """
    if role not in ("evidence", "action", "budget"):
        raise ValidationError("unknown retrieval role")
    matches = []
    for record in bank_records(bank):
        if not compatible(record, manifest):
            continue
        episode_id = record["episode_id"]
        available = record.get("retrieval_keys", {}).get(role, {})
        if any(k not in available or not _matches(available[k], v) for k, v in (keys or {}).items()):
            continue
        if role == "budget":
            view = record
        else:
            if role not in record.get("views", {}):
                raise ValidationError("matching episode lacks read-only role projection")
            view = {"episode_id": episode_id, "view": record["views"][role]}
        matches.append(copy.deepcopy(view))
    matches.sort(key=lambda row: row["episode_id"])
    if role != "budget" and max_bytes is not None and len(canonical_json(matches).encode("utf-8")) > max_bytes:
        raise ValidationError("role context overflow; exact retrieval is never truncated")
    return matches


retrieve = exact_retrieve

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-large"
DEFAULT_EMBEDDING_DIMENSIONS = 3072
INDEX_FORMAT = "corva.retrieval-index.v1"


def query_document(role, keys=None):
    """Serialize the role and retrieval keys into a canonical query."""
    if role not in ("evidence", "action"):
        raise ValidationError("only Evidence/Action have semantic queries")
    if keys is not None and type(keys) is not dict:
        raise ValidationError("retrieval keys must be an object")
    return canonical_json({"role": role, "keys": keys or {}})


def embedding_document(role, record):
    """Embed only the stored role projection and its retrieval keys."""
    if role not in ("evidence", "action") or role not in record.get("views", {}):
        raise ValidationError("matching episode lacks read-only role projection")
    return canonical_json({"role": role, "keys": record.get("retrieval_keys", {}).get(role, {}),
                           "view": record["views"][role]})


def validate_retrieval_config(config):
    """Normalize retrieval parameters before selecting episodes."""
    config = {} if config is None else config
    if type(config) is not dict:
        raise ValidationError("retrieval configuration must be an object")
    allowed = {"mode", "index_path", "top_k", "min_cosine", "model", "dimensions", "max_bytes"}
    if set(config) - allowed:
        raise ValidationError("unknown retrieval configuration field")
    result = {"mode": "exact", "top_k": 8, "min_cosine": .75,
              "model": DEFAULT_EMBEDDING_MODEL, "dimensions": DEFAULT_EMBEDDING_DIMENSIONS,
              **config}
    if result["mode"] not in ("exact", "semantic", "hybrid"):
        raise ValidationError("unknown retrieval mode")
    for key in ("top_k", "dimensions"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValidationError(f"{key} must be a positive integer")
    threshold = result["min_cosine"]
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValidationError("min_cosine must be finite and between -1 and 1")
    if type(result["model"]) is not str or not result["model"]:
        raise ValidationError("embedding model must be nonempty")
    if result.get("max_bytes") is not None and (type(result["max_bytes"]) is not int or result["max_bytes"] < 0):
        raise ValidationError("max_bytes must be a nonnegative integer")
    if "index_path" in result and (type(result["index_path"]) is not str or not result["index_path"]):
        raise ValidationError("index_path must be a nonempty path")
    return result


def _vector(vector, dimensions):
    if type(vector) is not list or len(vector) != dimensions:
        raise ValidationError("embedding dimensions do not match frozen configuration")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):
        raise ValidationError("embedding must contain finite numbers")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValidationError("embedding must have a finite nonzero norm")
    return [x / norm for x in vector]


def validate_index(index, model=DEFAULT_EMBEDDING_MODEL, dimensions=DEFAULT_EMBEDDING_DIMENSIONS):
    """Check hashes and bind every vector to a saved response and input text.

    This verifies internal provenance consistency, not provider authenticity.
    Test fixtures are identified by their receipt origin and are not real runs.
    """
    import hashlib
    import json
    validate_json(index)
    if type(index) is not dict or index.get("format") != INDEX_FORMAT:
        raise ValidationError("unsupported frozen embedding index")
    if index.get("model") != model or index.get("dimensions") != dimensions:
        raise ValidationError("embedding index model/dimensions mismatch")
    if type(index.get("entries")) is not list or type(index.get("queries")) is not list:
        raise ValidationError("embedding index entries/queries must be lists")
    receipts = index.get("receipts")
    if type(receipts) is not list:
        raise ValidationError("embedding index requires preparation receipts")
    by_request = {}
    for receipt in receipts:
        if type(receipt) is not dict or type(receipt.get("request_id")) is not str or not receipt["request_id"]:
            raise ValidationError("embedding receipt lacks request ID")
        request_id = receipt["request_id"]
        if request_id in by_request:
            raise ValidationError("duplicate embedding receipt ID")
        body = receipt.get("request_body")
        if type(body) is not dict or body.get("model") != model or body.get("dimensions") != dimensions:
            raise ValidationError("embedding request model/dimensions mismatch")
        if (body.get("encoding_format") != "float" or type(body.get("input")) is not list
                or not body["input"] or any(type(x) is not str or not x for x in body["input"])):
            raise ValidationError("invalid embedding request encoding/input")
        if digest(body) != receipt.get("request_hash"):
            raise ValidationError("embedding request hash mismatch")
        raw = receipt.get("raw_response_utf8")
        if type(raw) is not str or hashlib.sha256(raw.encode("utf-8")).hexdigest() != receipt.get("response_hash"):
            raise ValidationError("embedding response hash mismatch")
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ValidationError("invalid saved embedding response") from exc
        validate_json(payload)
        if type(payload) is not dict or payload.get("model") != model:
            raise ValidationError("embedding response model mismatch")
        usage = payload.get("usage")
        if (type(usage) is not dict or any(type(usage.get(k)) is not int or usage[k] < 0
                                         for k in ("prompt_tokens", "total_tokens"))
                or usage["total_tokens"] != usage["prompt_tokens"] or not typed_equal(receipt.get("usage"), usage)):
            raise ValidationError("embedding receipt usage mismatch")
        data = payload.get("data")
        if type(data) is not list or len(data) != len(body["input"]):
            raise ValidationError("embedding response cardinality mismatch")
        by_position = {}
        for row in data:
            if type(row) is not dict or type(row.get("index")) is not int or row["index"] in by_position:
                raise ValidationError("invalid embedding response indices")
            _vector(row.get("embedding"), dimensions)
            by_position[row["index"]] = row["embedding"]
        if set(by_position) != set(range(len(data))):
            raise ValidationError("embedding response indices are incomplete")
        by_request[request_id] = (body, by_position)
    if "preparation" in index:
        preparation = index["preparation"]
        observed = sum(r["usage"]["prompt_tokens"] for r in receipts)
        if type(preparation) is not dict or not typed_equal(preparation.get("input_tokens"), observed):
            raise ValidationError("embedding preparation usage differs from saved receipts")
    seen_entries, seen_queries = set(), set()
    for kind, rows in (("entry", index["entries"]), ("query", index["queries"])):
        for row in rows:
            if type(row) is not dict or type(row.get("text")) is not str or not row["text"]:
                raise ValidationError("embedding index has invalid input text")
            text_hash = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
            if row.get("text_sha256") != text_hash:
                raise ValidationError("embedding text hash mismatch")
            if kind == "entry":
                key = (row.get("role"), row.get("episode_id"))
                if key[0] not in ("evidence", "action") or type(key[1]) is not str or not key[1] or key in seen_entries:
                    raise ValidationError("invalid/duplicate embedding episode identity")
                seen_entries.add(key)
                if type(row.get("record_sha256")) is not str or len(row["record_sha256"]) != 64:
                    raise ValidationError("embedding entry lacks record hash")
            else:
                if text_hash in seen_queries:
                    raise ValidationError("duplicate frozen query")
                seen_queries.add(text_hash)
            try:
                body, vectors = by_request[row["request_id"]]
                position = row["response_index"]
                if type(position) is not int or position < 0 or body["input"][position] != row["text"]:
                    raise KeyError("input does not match response position")
                if vectors[position] != row.get("embedding"):
                    raise KeyError("vector does not match saved response")
            except (KeyError, IndexError, TypeError) as exc:
                raise ValidationError("embedding vector is not bound to its saved request/response") from exc
            _vector(row["embedding"], dimensions)
    return index


def _bound_entries(index, pool, roles):
    """Bind both roles at preflight, or the requested projection during lookup."""
    entries = {(row["role"], row["episode_id"]): row for row in index["entries"]}
    for record in pool:
        record_hash = digest(record)
        for role in roles:
            key = (role, record["episode_id"])
            if key not in entries:
                raise ValidationError("compatible episode missing from frozen embedding index")
            row = entries[key]
            if row["record_sha256"] != record_hash or row["text"] != embedding_document(role, record):
                raise ValidationError("frozen embedding record/text hash mismatch")
    return entries


def retrieve_context(role, bank, manifest, keys=None, *, mode="exact", index=None,
                     query_text=None, top_k=8, min_cosine=.75,
                     model=DEFAULT_EMBEDDING_MODEL, dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
                     max_bytes=None):
    """Retrieve read-only context plus a receipt; Budget always remains exact.

    Semantic ranking searches the complete compatible pool before cosine and
    top-K filtering. Ties use episode ID. Hybrid retains every exact match and
    fills remaining top-K slots with semantic matches; it never truncates exact
    matches. An unindexed compatible record or uncached query is an error.
    All embedding preparation usage is in the index, separately from lookup.
    """
    start = time.monotonic()
    validate_retrieval_config({"mode": mode, "top_k": top_k, "min_cosine": min_cosine,
                              "model": model, "dimensions": dimensions, "max_bytes": max_bytes})
    if role not in ("evidence", "action", "budget"):
        raise ValidationError("unknown retrieval role")
    receipt = {"role": role, "requested_mode": mode, "mode": "exact" if role == "budget" else mode,
               "embedding_input_tokens": 0, "embedding_output_tokens": 0}
    if mode == "exact" or role == "budget":
        records = exact_retrieve(role, bank, manifest, keys, max_bytes)
        receipt.update(returned_ids=[r["episode_id"] for r in records],
                       lookup_seconds=time.monotonic() - start)
        return {"records": records, "receipt": receipt}
    validate_index(index, model, dimensions)
    pool = exact_retrieve("budget", bank, manifest)
    entries = _bound_entries(index, pool, [role])
    vectors = {r["episode_id"]: _vector(entries[role, r["episode_id"]]["embedding"], dimensions)
               for r in pool}
    text = query_document(role, keys) if query_text is None else query_text
    if type(text) is not str or not text:
        raise ValidationError("semantic query must be nonempty text")
    cached = next((r for r in index["queries"] if r["text"] == text), None)
    if cached is None:
        raise ValidationError("query missing from frozen embedding cache; prepare it before the run")
    query = _vector(cached["embedding"], dimensions)
    scores = {record["episode_id"]: max(-1., min(1., math.fsum(a*b for a, b in
              zip(query, vectors[record["episode_id"]])))) for record in pool}
    ranked = sorted((r for r in pool if scores[r["episode_id"]] >= min_cosine),
                    key=lambda r: (-scores[r["episode_id"]], r["episode_id"]))
    exact = exact_retrieve(role, bank, manifest, keys) if mode == "hybrid" else []
    exact_ids = {r["episode_id"] for r in exact}
    additional = [r for r in ranked if r["episode_id"] not in exact_ids][:max(0, top_k-len(exact))]
    records = exact + [{"episode_id": r["episode_id"], "view": copy.deepcopy(r["views"][role])}
                       for r in additional]
    if max_bytes is not None and len(canonical_json(records).encode("utf-8")) > max_bytes:
        raise ValidationError("role context overflow; retrieval is never silently truncated")
    receipt.update(model=model, dimensions=dimensions, min_cosine=min_cosine, top_k=top_k,
                   index_sha256=digest(index), query_sha256=cached["text_sha256"],
                   compatible_ids=[r["episode_id"] for r in pool],
                   exact_ids=[r["episode_id"] for r in exact],
                   returned_ids=[r["episode_id"] for r in records],
                   scores={r["episode_id"]: scores[r["episode_id"]] for r in records},
                   preparation_input_tokens=sum(r["usage"]["prompt_tokens"] for r in index["receipts"]),
                   lookup_seconds=time.monotonic()-start)
    return {"records": records, "receipt": receipt}


def _promoted(row):
    """Apply the same promotion gate to imported and replayed Profiles."""
    profile = row.get("promoted_profile")
    if profile is None:
        return None
    execution, checks = row.get("execution"), row.get("checks")
    if (type(profile) is not dict or not profile.get("profile_id")
            or type(execution) is not dict or execution.get("status") != "success"
            or execution.get("outcome_ok", True) is not True or type(checks) is not dict
            or checks.get("CurrentExecution", True) is not True
            or not all(checks.get(k) is True for k in ("PathOK", "SubmitOK", "OutOK"))):
        raise ValidationError("Initial Profile lacks checked development execution")
    object_keys(profile, ("profile_id", "applicability", "input_contract", "output_contract",
                          "tool_permissions", "executable_entry"))
    identifier(profile["profile_id"])
    object_keys(profile["applicability"], ("operation", "gap_ids"))
    identifier(profile["applicability"]["operation"])
    if (not string_set(profile["applicability"]["gap_ids"]) or not string_set(profile["output_contract"])
            or type(profile["executable_entry"]) is not dict or not profile["executable_entry"]):
        raise ValidationError("Missing promoted Profile target, output contract or executable entry")
    string_set(profile["input_contract"])
    string_set(profile["tool_permissions"])
    if "promoted_profile_ids" in row and row["promoted_profile_ids"] != [profile["profile_id"]]:
        raise ValidationError("Promoted Profile identity differs from the execution record")
    if "candidates" in row and "decision" in row:
        decision = row["decision"]
        selected = decision.get("selected_id") if type(decision) is dict else None
        candidates = row["candidates"]
        if (not selected or type(candidates) is not list
                or not any(type(c) is dict and c.get("action_id") == selected
                           and typed_equal(c.get("profile"), profile) for c in candidates)):
            raise ValidationError("Promoted Profile differs from the selected candidate")
    return profile


def _profile_union(records, live=()):
    profiles = {}
    for row in records:
        profile = _promoted(row)
        if profile is not None:
            profiles.setdefault(digest(profile), profile)
    for profile in live:
        profiles.setdefault(digest(profile), profile)
    return copy.deepcopy(list(profiles.values()))


def initial_profiles(bank, manifest, live=()):
    """Restore the verified, compatible library independently of context depth."""
    return _profile_union((row for row in bank_records(bank) if compatible(row, manifest)), live)


def attach_profiles(result, bank, live=()):
    """Expose only checked development Profiles, in retrieval priority order."""
    by_id = {row["episode_id"]: row for row in bank_records(bank)}
    selected = (by_id[item["episode_id"]] for item in result["records"] if item["episode_id"] in by_id)
    result["profiles"] = _profile_union(selected, live)


def limit_role_context(result, *, token_limit=4000):
    """Apply the token limit to a role while keeping every record intact."""
    if type(token_limit) is not int or not 0 < token_limit <= 4000:
        raise ValidationError("role_token_limit must be an integer from 1 to 4000")
    import tiktoken
    encoder = tiktoken.get_encoding("o200k_base")
    payload = result["records"]
    if result.get("profiles"):
        payload = {"memory": payload, "profiles": result["profiles"]}
    count = len(encoder.encode_ordinary(canonical_json(payload))) if payload else 0
    if count > token_limit:
        raise ValidationError(f"role context overflow: {count} retrieved tokens exceed {token_limit}")
    result["receipt"].update(retrieved_tokens=count, role_token_limit=token_limit,
                             retrieval_encoding=encoder.name)
    return result


def control_queries(manifest):
    """Enumerate possible role queries for a finite, small gap registry."""
    from itertools import combinations
    gaps = sorted(manifest["gap_registry"])
    if len(gaps) > 12:
        raise ValidationError("Supply explicit queries for more than 12 gap types")
    return [{"role": "evidence", "keys": {"fields": sorted(manifest["fields"]), "gaps": gaps}}] + [
        {"role": "action", "keys": {"gaps": list(group)}}
        for n in range(len(gaps)+1) for group in combinations(gaps, n)
    ]


def online_settings(config):
    """Load a content-bound development index. No API calls during lookup."""
    import hashlib
    import json
    from pathlib import Path
    from .retrieval_index import load_index
    raw = dict(config.get("retrieval", {}))
    sha = raw.pop("index_sha256", None)
    limit = raw.pop("role_token_limit", None)
    depth = raw.pop("context_k", None)
    settings = validate_retrieval_config(raw)
    if depth is not None:
        if type(depth) is not int or depth not in (0, 4, 8) or settings["mode"] != "exact":
            raise ValidationError("The context-only control requires Exact and k in {0,4,8}")
        settings["context_k"] = depth
        limit = 4000 if limit is None else limit
    if limit is not None and (type(limit) is not int or not 0 < limit <= 4000):
        raise ValidationError("Invalid per-role retrieval limit")
    bank = []
    if config.get("bank_path"):
        raw_bank = Path(config["bank_path"]).read_bytes()
        if hashlib.sha256(raw_bank).hexdigest() != config.get("bank_sha256"):
            raise ValidationError("Initial memory snapshot hash mismatch")
        bank = bank_records(json.loads(raw_bank))
        initial_profiles(bank, config["manifest"])
    if settings["mode"] == "exact":
        if sha is not None or "index_path" in settings:
            raise ValidationError("Exact lookup does not use an embedding index")
        return settings, None, limit
    if not sha or not settings.get("index_path") or not config.get("bank_sha256") or not config.get("bank_path"):
        raise ValidationError("Semantic controls require a frozen-bank snapshot and pinned index")
    index = load_index(settings["index_path"], expected_sha256=sha,
                       model=settings["model"], dimensions=settings["dimensions"])
    pool = (row for row in bank if compatible(row, config["manifest"]))
    _bound_entries(index, pool, ["evidence", "action"])
    return settings, index, limit if limit is not None else 4000


def online_context(role, initial, current, manifest, keys, settings, index, token_limit, *, live_profiles=()):
    """Vary lookup over the same development bank, retain live feedback.

    Every mode sees the same exact projection of the current launch. This avoids
    pretending that an index prepared before a run covers future executions.
    The controller passes the whole bank and ledger to Budget separately.
    """
    keys = {k: sorted(v) if isinstance(v, list) else v for k, v in keys.items()}
    mode = settings["mode"]
    existing = {r["episode_id"] for r in initial}
    if any(r["episode_id"] in existing for r in current):
        raise ValidationError("Launch episode ID collides with initial bank")
    result = retrieve_context(role, initial + current if mode == "exact" else initial,
                              manifest, keys, mode=mode, index=index,
                              top_k=settings["top_k"], min_cosine=settings["min_cosine"],
                              model=settings["model"], dimensions=settings["dimensions"])
    if mode != "exact":
        recent = exact_retrieve(role, current, manifest, keys)
        result["records"].extend(recent)
        result["receipt"]["launch_exact_ids"] = [r["episode_id"] for r in recent]
        result["receipt"]["returned_ids"] = [r["episode_id"] for r in result["records"]]
    if "context_k" in settings:
        # Separate context-size experiment. Keep the Profile library and Budget
        # fixed, varying only the number of role-specific memory projections.
        depth = settings["context_k"]
        result["records"] = result["records"][:depth]
        result["receipt"].update(context_k=depth, returned_ids=[r["episode_id"] for r in result["records"]])
    elif token_limit is not None and role == "action":
        attach_profiles(result, initial, live_profiles)
    cap = settings.get("max_bytes")
    if cap is not None and len(canonical_json(result["records"]).encode()) > cap:
        raise ValidationError("role context overflow: byte limit")
    if token_limit is not None:
        limit_role_context(result, token_limit=token_limit)
    return result
