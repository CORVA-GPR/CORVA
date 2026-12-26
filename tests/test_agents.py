import copy
import pytest
from corva.agents import validate_candidates, validate_evidence
from corva.contracts import ValidationError, digest, evaluate_predicate
from corva.retrieval import exact_retrieve, COMPATIBILITY_KEYS


def fixture():
    manifest = dict(task_contract_version="task-v1", schema_version="schema-v1",
        executor_version="worker-v1", permission_version="perm-v1", metric_version="metric-v1",
        validation_partition="val-v1", workspace_hash="workspace-1", allowed_tools=["read", "write"], read_only_tools=["read"],
        fields={"ready": {"type": "boolean"}, "exported": {"type": "boolean"}, "score": {"type": "number"}},
        predicates={"ready": {"field": "ready", "op": "truthy"}, "exported": {"field": "exported", "op": "truthy"},
                    "quality": {"field": "score", "op": "ge", "value": 80}},
        derivations={}, gap_registry={"export": {"kind": "delivery", "target_predicate": "exported", "prerequisites": ["ready"]},
                                     "quality": {"kind": "quality", "target_predicate": "quality", "prerequisites": ["ready"]}},
        operations={"repair": {"input_contract": ["ready"], "output_contract": ["exported"],
                    "tool_permissions": ["read", "write"], "stage_cap": [5, 100], "checker_reserve": [1, 10], "replay_safe": True},
                    "improve": {"input_contract": ["ready"], "output_contract": ["quality"],
                    "tool_permissions": ["read", "write"], "stage_cap": [5, 100], "checker_reserve": [1, 10]}})
    payload = {"ready": True, "exported": False, "score": 70.0}
    sources = {"s1": {"payload": payload, "sha256": digest(payload), "partition": "validation"}}
    refs = {k: {"source_id": "s1", "sha256": digest(payload), "pointer": "/" + k} for k in payload}
    evidence = {"round": 0, "workspace_hash": "workspace-1",
        "fields": [{"name": k, "value": v, "status": "observed", "source_refs": [refs[k]], "derivation": None} for k, v in payload.items()],
        "gaps": [{"id": "export", "kind": "delivery", "target_predicate": "exported", "source_refs": [refs["exported"]]},
                 {"id": "quality", "kind": "quality", "target_predicate": "quality", "source_refs": [refs["score"]]}]}
    def candidate(op="repair"):
        gap = "export" if op == "repair" else "quality"
        return {"action_id": "model-name", "target_group": [gap], "provisional": True, "recovery": None,
            "profile": {"profile_id": "profile", "applicability": {"operation": op, "gap_ids": [gap]},
                "input_contract": ["ready"], "output_contract": manifest["operations"][op]["output_contract"],
                "tool_permissions": ["write", "read"], "executable_entry": {"kind": "react", "instruction": "Perform the registered operation."}}}
    return manifest, sources, evidence, candidate


def test_observed_values_are_typed_hash_bound_and_immutable():
    m, s, e, _ = fixture()
    assert validate_evidence(e, m, s) == e
    result = validate_evidence(e, m, s); result["fields"][0]["value"] = False
    assert e["fields"][0]["value"] is True
    e["fields"][0]["value"] = 1
    with pytest.raises(ValidationError): validate_evidence(e, m, s)
    m, s, e, _ = fixture(); s["s1"]["payload"]["score"] = 71.0
    with pytest.raises(ValidationError, match="hash"): validate_evidence(e, m, s)


@pytest.mark.parametrize("mutate", [
    lambda e: e.update(extra=True), lambda e: e.update(round=True),
    lambda e: e["fields"][0].update(value=float("nan")),
    lambda e: e["fields"][0].update(status="invented"),
    lambda e: e["gaps"][0].update(target_predicate="ready"),
    lambda e: e["fields"][0].update(source_refs=[]),
])
def test_bad_evidence_rejected(mutate):
    m, s, e, _ = fixture(); mutate(e)
    with pytest.raises(ValidationError): validate_evidence(e, m, s)


def test_test_partition_excluded():
    m, s, e, _ = fixture(); s["s1"]["partition"] = "test"
    with pytest.raises(ValidationError, match="test"): validate_evidence(e, m, s)


def test_derived_registered_values_and_references():
    m, s, e, _ = fixture()
    m["fields"]["score_copy"] = {"type": "number"}
    m["derivations"]["copy_score"] = {"op": "identity", "inputs": ["score"]}
    e["fields"].insert(0, {"name": "score_copy", "value": 70.0, "status": "derived",
        "source_refs": copy.deepcopy(e["fields"][-1]["source_refs"]), "derivation": "copy_score"})
    assert validate_evidence(e, m, s)
    e["fields"][0]["value"] = 71.0
    with pytest.raises(ValidationError, match="derived"): validate_evidence(e, m, s)


def test_unavailable_never_satisfies_input_and_invalid_array_is_not_filtered():
    m, s, e, build = fixture()
    e["fields"][0].update(value=None, status="unavailable", source_refs=[])
    assert not evaluate_predicate("ready", e, m)
    with pytest.raises(ValidationError, match="input"): validate_candidates([build()], e, m)
    m, s, e, build = fixture(); bad = build("improve"); bad["profile"]["tool_permissions"].append("shell")
    with pytest.raises(ValidationError): validate_candidates([build(), bad], e, m)


def test_canonical_identity_ignores_names_and_revisions_bind_exact_entry():
    m, _, e, build = fixture(); one = build(); two = copy.deepcopy(one)
    two["action_id"] = "renamed"; two["profile"]["profile_id"] = "new-name"
    a = validate_candidates([one], e, m)[0]; b = validate_candidates([two], e, m)[0]
    assert (a["_key"], a["_revision"], a["action_id"]) == (b["_key"], b["_revision"], b["action_id"])
    two["profile"]["executable_entry"]["instruction"] += " Exact revision change."
    c = validate_candidates([two], e, m)[0]
    assert c["_key"] == a["_key"] and c["_revision"] != a["_revision"]
    with pytest.raises(ValidationError): validate_candidates([one, two], e, m)


def test_registered_profile_reuses_exact_entry_unless_correction():
    m, _, e, build = fixture(); candidate = build(); known = copy.deepcopy(candidate["profile"])
    candidate["provisional"] = False
    assert validate_candidates([candidate], e, m, [known])
    candidate["profile"]["executable_entry"]["instruction"] += " changed"
    with pytest.raises(ValidationError, match="exact"): validate_candidates([candidate], e, m, [known])
    candidate["provisional"] = True
    candidate["recovery"] = {"kind": "correction", "failed_episode_id": "ep-1", "repair_note": "Fix observed output issue."}
    assert validate_candidates([candidate], e, m, [known])


def test_exact_retrieval_all_matches_sorted_and_overflow_fails():
    m, _, _, _ = fixture(); bank = []
    for ident in ["e2", "e1"]:
        bank.append({**{k: m[k] for k in COMPATIBILITY_KEYS}, "episode_id": ident,
            "retrieval_keys": {"evidence": {"fields": ["score"]}}, "views": {"evidence": {"x": ident}}})
    assert [r["episode_id"] for r in exact_retrieve("evidence", bank, m, {"fields": ["score"]})] == ["e1", "e2"]
    assert exact_retrieve("evidence", bank, m, {"fields": ["absent"]}) == []
    with pytest.raises(ValidationError, match="overflow"): exact_retrieve("evidence", bank, m, {}, max_bytes=1)
    with pytest.raises(ValidationError, match="incomplete"): exact_retrieve("budget", {"complete": False, "episodes": bank}, m)


def test_round_and_worker_prompt_revision_are_runtime_bound():
    m, sources, evidence, build = fixture()
    m["round"] = 1
    with pytest.raises(ValidationError, match="round"):
        validate_evidence(evidence, m, sources)
    m["round"] = 0
    assert validate_evidence(evidence, m, sources)
    before = validate_candidates([build()], evidence, m)[0]
    m["worker_prompt"] = "Updated system instructions, not source text."
    after = validate_candidates([build()], evidence, m)[0]
    assert before["_key"] == after["_key"]
    assert before["_revision"] != after["_revision"]
    assert evaluate_predicate("ready", {"ready": True}, m)
    assert evaluate_predicate("quality", {"score": 85.0}, m)


def test_semantic_aliases_reject_the_whole_array():
    m, _, e, build = fixture()
    original = build()
    alias = copy.deepcopy(original)
    alias["action_id"] = "other-model-name"
    alias["profile"]["profile_id"] = "aaa-profile-name"
    alias["profile"]["tool_permissions"].reverse()
    for objects in ([original, alias], [alias, original]):
        with pytest.raises(ValidationError, match="duplicate"):
            validate_candidates(objects, e, m)
    # A malformed alias is not filtered merely because a valid twin exists.
    alias["profile"]["tool_permissions"].append("unregistered-tool")
    with pytest.raises(ValidationError):
        validate_candidates([original, alias], e, m)


def test_same_outcome_group_conflicting_recovery_is_not_merged():
    m, _, e, build = fixture()
    original = build()
    alias = copy.deepcopy(original)
    alias["recovery"] = {"kind": "retry", "failed_episode_id": "e1", "repair_note": None}
    with pytest.raises(ValidationError, match="duplicate"):
        validate_candidates([original, alias], e, m)


def test_same_signature_with_distinct_target_groups_rejects_the_array():
    m, _, e, build = fixture()
    # Different outcome groups retain target-specific keys across rounds,
    # but Action cannot duplicate a functional signature in the same array.
    m["gap_registry"]["export_second"] = copy.deepcopy(m["gap_registry"]["export"])
    extra_gap = copy.deepcopy(e["gaps"][0]); extra_gap["id"] = "export_second"
    e["gaps"].append(extra_gap)
    first = build(); second = build()
    second["target_group"] = ["export_second"]
    second["profile"]["applicability"]["gap_ids"] = ["export_second"]
    a = validate_candidates([first], e, m)[0]
    b = validate_candidates([second], e, m)[0]
    assert a["_signature"] == b["_signature"]
    assert a["_key"] != b["_key"]
    assert a["action_id"] != b["action_id"]
    with pytest.raises(ValidationError, match="duplicate functional signature"):
        validate_candidates([first, second], e, m)


def test_unique_candidate_array_and_empty_array_are_preserved():
    m, _, e, build = fixture()
    objects = [build("repair"), build("improve")]
    assert len(validate_candidates(objects, e, m)) == len(objects)
    assert validate_candidates([], e, m) == []
