"""Protocol regressions with local, deterministic embedding and worker fixtures."""
import json
from pathlib import Path

import pytest

from corva.cli import hash_file
from corva.contracts import ValidationError
from corva.experiments import load_suite, prepare_suite, summarize_suite
from corva.retrieval import (attach_profiles, exact_retrieve, initial_profiles,
                             online_settings, validate_index)
from corva.retrieval_index import prepare_index
from corva.runtime import Controller
from corva.variants import make_joint_request, select_variant, validate_joint_response
from test_experiments import specification
from test_protocol_integration import make_bank
from test_retrieval import AnalyticalFixtureEncoder, MANIFEST, MODEL, QUERIES, index_for, record
from test_runtime import LocalTestTools, config
from test_variant_runtime import VariantProvider
from test_variants import decisions, raw_fixture


@pytest.mark.parametrize("marker", [
    {"partition": "test"}, {"split": "held-out-test"}, {"test_score": 0}, {"hidden_test": True}
])
def test_marked_test_information_rejected_before_role_lookup_or_embedding(marker):
    bank = [record("dev", [1, 0])]
    bank[0]["views"]["action"]["source"] = marker
    encoder = AnalyticalFixtureEncoder()
    with pytest.raises(ValidationError, match="Hidden test"):
        prepare_index(bank, QUERIES, encoder, model=MODEL, dimensions=2)
    assert encoder.calls == 0
    for role in ("action", "evidence", "budget"):
        with pytest.raises(ValidationError, match="Hidden test"):
            exact_retrieve(role, bank, MANIFEST)


def test_incompatible_row_cannot_join_selected_episode_and_contribute_a_profile(tmp_path):
    cfg, _ = config(tmp_path)
    bank = make_bank(tmp_path, cfg, "exact")
    conflict = dict(bank[1], episode_id=bank[0]["episode_id"], executor_version="different")
    with pytest.raises(ValidationError, match="conflicting immutable"):
        initial_profiles(bank + [conflict], cfg["manifest"])
    result = {"records": [{"episode_id": "similar"}, {"episode_id": "exact"}]}
    attach_profiles(result, bank + [bank[0]], [bank[1]["promoted_profile"]])
    assert [p["profile_id"] for p in result["profiles"]] == ["similar", "exact"]
    result["profiles"][0]["profile_id"] = "changed"
    assert bank[1]["promoted_profile"]["profile_id"] == "similar"


def test_replay_rejects_failed_profile_and_substituted_execution(tmp_path):
    cfg, _ = config(tmp_path)
    row = make_bank(tmp_path, cfg, "exact")[0]
    row["checks"]["OutOK"] = False
    with pytest.raises(ValidationError, match="checked development"):
        attach_profiles({"records": [{"episode_id": "exact"}]}, [row])
    row["checks"]["OutOK"] = True
    row.update(decision={"selected_id": "a"}, candidates=[{"action_id": "a", "profile": {}}])
    with pytest.raises(ValidationError, match="selected candidate"):
        initial_profiles([row], cfg["manifest"])


def test_online_preflight_rejects_mismatched_frozen_index_even_when_bank_rehashed(tmp_path):
    cfg, _ = config(tmp_path)
    bank = make_bank(tmp_path, cfg, "hybrid")
    bank[0]["views"]["action"]["metadata"] = "updated"
    path = Path(cfg["bank_path"])
    path.write_text(json.dumps(bank))
    cfg["bank_sha256"] = hash_file(path)
    with pytest.raises(ValidationError, match="record/text hash"):
        online_settings(cfg)


def test_embedding_charge_and_request_identity_are_verified():
    index = index_for([record("dev", [1, 0])])
    index["preparation"]["input_tokens"] = 0
    with pytest.raises(ValidationError, match="usage"):
        validate_index(index, MODEL, 2)

    class MismatchedEncoder(AnalyticalFixtureEncoder):
        def embed(self, body, request_id):
            return super().embed(body, "another-request")

    with pytest.raises(ValidationError, match="dispatched request"):
        prepare_index([], QUERIES, MismatchedEncoder(), model=MODEL, dimensions=2)


def test_live_joint_requests_have_only_the_joint_schema_and_no_dispatch_authority():
    _, user = make_joint_request("mono2", {"schema": {"type": "evidence"}})
    assert "schema" not in user
    assert user["response_schema"]["required"] == ["evidence", "candidates"]
    _, manifest, sources = raw_fixture()
    with pytest.raises(ValidationError, match="unknown"):
        validate_joint_response({"evidence": {}, "candidates": [], "selected_id": None},
                                manifest, sources, strict=True)


def test_no_select_receipt_survives_loss_of_all_affordable_candidates(tmp_path):
    cfg, truth = config(tmp_path)
    cfg.update(variant="no_select", max_rounds=1, budget=[500, 32015])
    ctl = Controller(cfg, VariantProvider(truth, selection_cost=10), LocalTestTools(cfg["workspace"]))
    try:
        ctl.run()
        decision = ctl.writer.records()[0]["decision"]
        assert decision["decision"] == "Stop" and not ctl.writer.ledger()["dispatches"]
        assert decision["proposed_selected_id"] and decision["selected_id"] is None
        assert ctl.writer.operation(decision["selection_request_id"])["receipt"]["cost"] == [0, 10]
    finally:
        ctl.writer.close()


def test_no_select_never_substitutes_a_cheaper_candidate_after_payment():
    base, candidates = decisions()
    base["assessments"][0]["eligibility"] = "none"
    chosen = select_variant("no_select", base, candidates, request_id="request", offered_ids=["a", "b"],
                            response={"selected_id": "a", "reason": "Originally affordable"})
    assert chosen["selected_id"] is None and chosen["proposed_selected_id"] == "a"
    assert chosen["reason"] == "selected_candidate_no_longer_affordable"
    with pytest.raises(ValidationError, match="excluded"):
        select_variant("no_select", base, candidates, request_id="request", offered_ids=["a", "b"],
                       response={"selected_id": "excluded", "reason": "Unknown choice"})


@pytest.mark.parametrize("field,value", [
    ("sandbox", {"image": "other-image"}), ("validation_annotation_files", {"mask": "different"}),
    ("validation_questions_sha256", "different"), ("worker_max_output", 1),
])
def test_rehashing_one_arm_does_not_hide_a_changed_evaluator_or_worker(tmp_path, field, value):
    root = tmp_path/"suite"
    suite = prepare_suite(specification(tmp_path), root)
    row = suite["runs"][0]
    file = root/row["config"]
    cfg = json.loads(file.read_text())
    cfg[field] = value
    file.write_text(json.dumps(cfg))
    row["config_sha256"] = hash_file(file)
    (root/"suite.json").write_text(json.dumps(suite))
    with pytest.raises(ValueError, match="paired input"):
        load_suite(root/"suite.json")


def test_suite_checks_seed_matrix_even_when_launch_count_is_rewritten(tmp_path):
    root = tmp_path/"suite"
    suite = prepare_suite(specification(tmp_path), root)
    summary = summarize_suite(root/"suite.json")
    assert summary["paired_vs_corva"]["no_select"]["reference"] == "corva"
    suite["runs"] = [r for r in suite["runs"] if r["seed"] != 3]
    suite["expected_launches"] = len(suite["runs"])
    (root/"suite.json").write_text(json.dumps(suite))
    with pytest.raises(ValueError, match="missing trial"):
        load_suite(root/"suite.json")


def test_colliding_workspaces_cannot_mix_feedback_across_controllers(tmp_path):
    root = tmp_path/"suite"
    suite = prepare_suite(specification(tmp_path), root)
    first, second = suite["runs"][:2]
    file = root/second["config"]
    cfg = json.loads(file.read_text())
    cfg["workspace"] = json.loads((root/first["config"]).read_text())["workspace"]
    file.write_text(json.dumps(cfg))
    second["config_sha256"] = hash_file(file)
    (root/"suite.json").write_text(json.dumps(suite))
    with pytest.raises(ValueError, match="share a workspace"):
        load_suite(root/"suite.json")


def test_i1_and_i2_keep_model_decoding_fixed(tmp_path):
    path = specification(tmp_path)
    spec = json.loads(path.read_text())
    first = Path(spec["tasks"]["cifar"])
    second = tmp_path/"second.json"
    cfg = json.loads(first.read_text())
    cfg["provider"]["temperature"] = 0.95
    cfg["dataset_description"] = {"workflow": "alternative initialization"}
    second.write_text(json.dumps(cfg))
    spec["tasks"]["cifar"] = {"I1": first.name, "I2": second.name}
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="protocol"):
        prepare_suite(path, tmp_path/"suite")
