"""Validate controller variants with synthetic inputs."""
import copy
import pytest

from corva.cli import make_manifest
from corva.contracts import ValidationError, source_digest
from corva.prompts import ACTION_PROMPT
from corva.variants import (UnavailableVariant, make_joint_request,
    make_selection_request, raw_evidence, role_prompt, select_variant,
    validate_joint_response, variant_spec, apply_recovery_ablation, RECOVERY_ABLATIONS)


def raw_fixture():
    task = {"task": "cifar", "partition": "validation", "schema_version": 1,
            "records": [{"split": "train", "index": 0}]}
    manifest = make_manifest(task, 3)
    manifest.update(round=0, workspace_hash="actual-observed-workspace-hash")
    state = {"data_ready": True, "artifact_exists": False, "prediction_valid": False,
             "model_bundle_ready": False, "artifact_valid": False, "validation_score": None}
    payload = {"fields": state, "checker_result_hash": "checker-hash", "validation_result_hash": "validation-hash"}
    sources = {"actual-observation": {"payload": payload, "sha256": source_digest(payload), "partition": "validation"}}
    return {"state": state}, manifest, sources


def decisions():
    candidates = [{"action_id": "a", "_key": "ka", "_tier": 0, "target_group": ["shape"]},
                  {"action_id": "b", "_key": "kb", "_tier": 0, "target_group": ["frame"]},
                  {"action_id": "excluded", "_key": "kx", "_tier": 0, "target_group": ["identity"]}]
    decision = {"round": 0, "balance": [10, 1000], "selected_id": "a", "decision": "Reroll",
                "reason": "lexicographic_eligible_minimum", "assessments": [
                    {"action_id": "a", "eligibility": "empirical"},
                    {"action_id": "b", "eligibility": "probe"},
                    {"action_id": "excluded", "eligibility": "none"}]}
    return decision, candidates


@pytest.mark.parametrize("name,passes", [("mono1", 1), ("mono2", 2), ("mono3", 3)])
def test_joint_requests_preserve_raw_refinement_and_pass_count(name, passes):
    envelope = {"sources": {"immutable": "reference"}, "balance": [100, 5000]}
    prior = None
    for index in range(passes):
        prompt, current = make_joint_request(name, envelope, index, prior)
        assert current["pass_index"] == index and current["total_passes"] == passes
        assert current["sources"] == envelope["sources"]
        if index:
            assert current["previous_unvalidated_draft"] == prior
            assert "REFINE" in prompt
        prior = '{malformed earlier drafts may be corrected' + str(index)
    assert "previous_unvalidated_draft" not in envelope
    assert variant_spec(name)["planned_model_calls"] == passes
    with pytest.raises(ValueError):
        make_joint_request(name, envelope, passes, prior)


def test_raw_forward_copies_only_supported_values_and_preserves_missing():
    observation, manifest, sources = raw_fixture()
    evidence = raw_evidence(observation, manifest, sources, "actual-observation")
    by_name = {f["name"]: f for f in evidence["fields"]}
    assert by_name["validation_score"]["status"] == "unavailable"
    assert by_name["validation_score"]["value"] is None
    assert [g["id"] for g in evidence["gaps"]] == ["delivery"]
    assert all(f["derivation"] is None for f in evidence["fields"])
    assert variant_spec("NoObservation")["planned_model_calls"] == 1
    with pytest.raises(ValueError):
        role_prompt("no_observation", "evidence")
    changed = copy.deepcopy(observation)
    changed["state"]["data_ready"] = False
    with pytest.raises(ValidationError):
        raw_evidence(changed, manifest, sources, "actual-observation")


def test_joint_final_response_uses_common_validators_and_never_selects():
    observation, manifest, sources = raw_fixture()
    evidence = raw_evidence(observation, manifest, sources)
    op = manifest["operations"]["deliver"]
    candidate = {"action_id": "model-name", "target_group": ["delivery"], "provisional": True,
                 "recovery": None, "profile": {"profile_id": "p", "applicability": {"operation": "deliver", "gap_ids": ["delivery"]},
                    "input_contract": copy.deepcopy(op["input_contract"]), "output_contract": copy.deepcopy(op["output_contract"]),
                    "tool_permissions": copy.deepcopy(op["tool_permissions"]),
                    "executable_entry": {"kind": "react", "instruction": "Perform the declared stage"}}}
    obj = {"evidence": evidence, "candidates": [candidate], "selected_id": "model-name"}
    result = validate_joint_response(obj, manifest, sources)
    assert result["candidates"][0]["action_id"] != "model-name"
    assert result["selection_authority"] == "deterministic_budget"
    obj["candidates"][0]["profile"]["tool_permissions"].append("unpermitted_tool")
    with pytest.raises(ValidationError):
        validate_joint_response(obj, manifest, sources)


def test_no_construct_changes_prompt_not_schema_or_validation():
    assert role_prompt("no_construct", "action") != ACTION_PROMPT
    assert "single-gap" in role_prompt("no_construct", "action")
    assert role_prompt("corva", "action") == ACTION_PROMPT
    assert variant_spec("NoConstruct")["planned_model_calls"] == 2


def test_model_selection_is_bound_to_eligible_ids_and_request_receipt():
    base, candidates = decisions()
    prompt, envelope = make_selection_request(base, candidates, {"gaps": []})
    assert envelope["allowed_selected_ids"] == ["a", "b"]
    assert "charged" in prompt
    selected = select_variant("no_select", base, candidates, "kb",
                              response={"selected_id": "b", "reason": "Choose the admissible repair"},
                              request_id="run:0:selection")
    assert selected["decision"] == "Keep" and selected["selected_id"] == "b"
    assert selected["selection_request_id"] == "run:0:selection"
    assert selected["assessments"] == base["assessments"] and base["selected_id"] == "a"
    with pytest.raises(ValidationError):
        select_variant("no_select", base, candidates, response={"selected_id": "excluded", "reason": "bad"}, request_id="paid")
    with pytest.raises(ValidationError):
        select_variant("no_select", base, candidates, response={"selected_id": "b", "reason": "unmetered"})


def test_empty_eligible_pool_stops_without_extra_choice_request():
    base, candidates = decisions()
    for assessment in base["assessments"]:
        assessment["eligibility"] = "none"
    assert make_selection_request(base, candidates, {}) is None
    result = select_variant("no_select", base, candidates)
    assert result["decision"] == "Stop" and result["selected_id"] is None


def test_repair_first_freezes_blocker_order_without_waiving_gates():
    base, candidates = decisions()
    result = select_variant("repair-first", base, candidates, blocker_order=["identity", "frame", "shape"])
    assert result["selected_id"] == "b"  # excluded identity repair cannot be chosen
    assert result["assessments"] == base["assessments"]
    with pytest.raises(ValidationError):
        select_variant("repair-first", base, candidates, blocker_order=["frame"])
    with pytest.raises(ValidationError):
        select_variant("repair-first", base, candidates)


@pytest.mark.parametrize("name", ["unregistered_planner", "unregistered_search"])
def test_missing_planner_search_baselines_are_explicit(name):
    with pytest.raises(UnavailableVariant, match="unavailable controller variant"):
        variant_spec(name)


@pytest.mark.parametrize("variant", list(RECOVERY_ABLATIONS))
@pytest.mark.parametrize("path", ["probe", "retry", "correction", "empirical", "excluded"])
def test_recovery_filters_use_actual_budget_admission_without_waiving_gates(variant, path):
    from corva.agents import validate_candidates
    from corva.budget import budget_agent
    from test_budget import setup, retry_case, episode
    manifest, evidence, build, repair, _, ledger = setup()
    history = []
    if path in ("retry", "correction"):
        manifest, evidence, build, repair, _, ledger, failure = retry_case()
        if path == "correction":
            proposed = build()
            proposed["profile"]["executable_entry"]["instruction"] += " Correct the observed mapping."
            proposed["recovery"] = {"kind": "correction", "failed_episode_id": failure["episode_id"],
                                    "repair_note": "Correct the mapping in the original failure."}
            repair = validate_candidates([proposed], evidence, manifest)[0]
    elif path == "empirical":
        history = [episode(manifest, repair, gain=1)]
        ledger["spent_recovery"] = [repair["_key"]]  # Ticket exhaustion cannot erase empirical eligibility.
    elif path == "excluded":
        repair["_checker_reserve"] = None  # A disabled filter cannot waive a common checker gate.
    original_ledger = copy.deepcopy(ledger)
    base = budget_agent(evidence, [repair], [10, 200], history, ledger, repair, manifest)
    initial = "none" if path == "excluded" else path
    assert base["assessments"][0]["eligibility"] == initial
    result = select_variant(variant, base, [repair], repair)
    disabled = initial in RECOVERY_ABLATIONS[variant]
    assert result["assessments"][0]["eligibility"] == ("none" if disabled else initial)
    assert result["decision"] == ("Stop" if disabled or initial == "none" else "Keep")
    for field in ("cost", "risk", "coverage", "scheduling_utility", "uncertainty", "attempted_key_count", "source_refs"):
        assert result["assessments"][0][field] == base["assessments"][0][field]
    assert base["assessments"][0]["eligibility"] == initial and ledger == original_ledger
    assert variant_spec(variant)["planned_model_calls"] == 2


def test_recovery_filter_reranks_with_all_budget_tiebreakers_and_preserves_inputs():
    # Deliberately reverse candidates and point the pre-filter selection at a
    # removed probe. Each survivor loses at a distinct successive ranking key.
    specs = [
        ("a", 0, 1, [1, 10], .25),
        ("b", 0, 1, [1, 10], .25),
        ("c", 0, 1, [1, 10], .5),
        ("d", 0, 1, [1, 11], .1),
        ("e", 0, 1, [2, 1], .1),
        ("f", 0, .5, [0, 0], .1),
        ("g", 1, 10, [0, 0], .1),
    ]
    candidates = [{"action_id": name, "_key": "k"+name, "_tier": tier} for name, tier, *_ in specs]
    assessments = [{"action_id": name, "eligibility": "empirical", "reason": "positive_revision_matched_utility",
                    "scheduling_utility": utility, "cost": cost, "uncertainty": uncertainty}
                   for name, _, utility, cost, uncertainty in specs]
    probe = {"action_id": "probe", "_key": "probe-key", "_tier": 0}
    probe_row = {"action_id": "probe", "eligibility": "probe", "reason": "untried_functional_key",
                 "scheduling_utility": 0, "cost": [0, 0], "uncertainty": 1}
    while candidates:
        base = {"round": 0, "balance": [100, 1000], "selected_id": "probe", "decision": "Reroll",
                "reason": "fixture", "assessments": [probe_row, *reversed(assessments)]}
        before = copy.deepcopy(base)
        expected = candidates[0]
        result = apply_recovery_ablation("no_probe", base, [probe, *reversed(candidates)], expected["_key"])
        assert result["selected_id"] == expected["action_id"] and result["decision"] == "Keep"
        assert base == before
        candidates.pop(0)
        assessments.pop(0)


def test_tickets_off_preserves_probe_and_combined_filter_preserves_correction():
    assert variant_spec("no_recovery")["disabled_eligibilities"] == ["correction", "retry"]
    assert variant_spec("NoProbeRetry")["disabled_eligibilities"] == ["probe", "retry"]
    base, candidates = decisions()
    assert apply_recovery_ablation("no_construct", base, candidates) == base
    assert select_variant("no_construct", base, candidates) == base


def test_filter_reranking_matches_budget_on_the_surviving_validated_candidates():
    from corva.budget import budget_agent
    from test_budget import retry_case
    manifest, evidence, _, retry, quality_probe, ledger, _ = retry_case()
    base = budget_agent(evidence, [quality_probe, retry], [10, 200], [], ledger, quality_probe, manifest)
    assert base["selected_id"] == retry["action_id"]
    expected = budget_agent(evidence, [quality_probe], [10, 200], [], ledger, quality_probe, manifest)
    filtered = apply_recovery_ablation("no_retry", base, [quality_probe, retry], quality_probe)
    assert filtered["selected_id"] == expected["selected_id"]
    assert filtered["decision"] == expected["decision"] == "Keep"
    assert filtered["assessments"][0] == expected["assessments"][0]
