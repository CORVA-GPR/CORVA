"""Boundary cases for the Evidence, Action and Budget handoffs."""
from copy import deepcopy

import pytest

from corva.agents import validate_candidates, validate_evidence
from corva.budget import execution_identity
from corva.contracts import ValidationError, digest, evaluate_predicate
from test_agents import fixture
from test_budget import episode, retry_case, select, setup


def _compound(manifest, evidence, op, siblings):
    manifest["predicates"]["compound"] = {"op": op, "predicates": siblings}
    manifest["gap_registry"]["export"]["target_predicate"] = "compound"
    evidence["gaps"][0]["target_predicate"] = "compound"


def test_failed_conjunction_must_cite_a_failing_input():
    manifest, sources, evidence, _ = fixture()
    _compound(manifest, evidence, "all", ["ready", "exported"])
    assert validate_evidence(evidence, manifest, sources)
    evidence["gaps"][0]["source_refs"] = evidence["fields"][0]["source_refs"]  # ready=True
    with pytest.raises(ValidationError, match="predicate evidence"):
        validate_evidence(evidence, manifest, sources)


def test_failed_disjunction_needs_both_failed_inputs_and_no_unknowns():
    manifest, sources, evidence, _ = fixture()
    _compound(manifest, evidence, "any", ["quality", "exported"])
    with pytest.raises(ValidationError, match="predicate evidence"):
        validate_evidence(evidence, manifest, sources)
    evidence["gaps"][0]["source_refs"] += evidence["fields"][2]["source_refs"]
    assert validate_evidence(evidence, manifest, sources)
    evidence["fields"][2].update(status="unavailable", value=None, source_refs=[])
    evidence["gaps"][0]["source_refs"].pop()
    with pytest.raises(ValidationError, match="predicate evidence"):
        validate_evidence(evidence, manifest, sources)


def test_derivation_cannot_certify_an_unrelated_output():
    m, s, e, _ = fixture()
    e["gaps"] = []
    m["derivations"]["copy"] = {"op": "identity", "inputs": ["ready"], "output": "other"}
    e["fields"][1].update(status="derived", value=True, derivation="copy",
                          source_refs=e["fields"][0]["source_refs"])
    with pytest.raises(ValidationError, match="output field"):
        validate_evidence(e, m, s)


def test_checker_rejects_untyped_values_even_for_exists_and_ne():
    m, _, _, _ = fixture()
    for op in ("exists", "ne"):
        m["predicates"]["seen"] = {"op": op, "field": "score", "value": 70}
        assert evaluate_predicate("seen", {"score": 80.0}, m)
        for score in (True, "unknown", float("inf"), {"status": "unavailable", "value": 80.0}):
            assert not evaluate_predicate("seen", {"score": score}, m)


@pytest.mark.parametrize("op, tier", [("all", 0), ("any", 1)])
def test_only_unresolved_compound_prerequisites_get_delivery_priority(op, tier):
    m, e, build, _, _, ledger = setup()
    m["predicates"]["pre"] = {"op": op, "predicates": ["quality", "ready"]}
    m["gap_registry"]["export"]["prerequisites"] = ["pre"]
    action = validate_candidates([build("improve")], e, m)[0]
    assert action["_tier"] == tier
    history = [episode(m, action, gain=1, quality=-1)]
    assert select(m, e, [action], history, ledger)["selected_eligibility"] == (
        "empirical" if tier == 0 else "none")


@pytest.mark.parametrize("mutation", ["entry", "target", "id", "revision", "key"])
def test_budget_rejects_candidate_changes_between_roles(mutation):
    m, e, _, a, _, ledger = setup()
    if mutation == "entry":
        a["profile"]["executable_entry"]["instruction"] += " silently modified"
    elif mutation == "target":
        a["target_group"] = ["quality"]
    elif mutation == "id":
        a["action_id"] = "model-chosen"
    else:
        a["_" + mutation] = "different"
    with pytest.raises(ValidationError, match="candidate identity"):
        select(m, e, [a], [], ledger)


def _bound_row(m, a):
    row = episode(m, a, gain=1)
    execution = deepcopy(row["execution"])
    execution.pop("source_refs")
    payload = {"identity": execution_identity(row, row["attempt_id"], a), "execution": execution}
    row["sources"] = {"checked": {"payload": payload, "sha256": digest(payload)}}
    row["execution"]["source_refs"] = [{"source_id": "checked", "sha256": digest(payload), "pointer": ""}]
    return row


@pytest.mark.parametrize("field", ["attempt_id", "episode_id", "key", "revision", "metric_version",
                                   "validation_partition", "executor_version", "permission_version"])
def test_an_authentic_measurement_cannot_be_relabelled(field):
    m, e, _, a, _, ledger = setup()
    row = _bound_row(m, a)
    assert select(m, e, [a], [row], ledger)["selected_eligibility"] == "empirical"
    row[field] = "another"
    with pytest.raises(ValidationError, match="identity"):
        select(m, e, [a], [row], ledger)


def test_legacy_selection_witness_and_interrupted_dispatch_are_checked():
    m, e, _, a, _, ledger = setup()
    row = episode(m, a, gain=1)
    row.update(candidates=[a], decision={"selected_id": a["action_id"]})
    assert select(m, e, [a], [row], ledger)["decision"] == "Reroll"
    row["revision"] = "other"
    with pytest.raises(ValidationError, match="selected candidate"):
        select(m, e, [a], [row], ledger)
    row = episode(m, a, status="interrupted", outcome=False)
    dispatch = {k: row[k] for k in ("attempt_id", "key", "revision")}
    payload = {"attempt_id": row["attempt_id"], "dispatch": dispatch, "known_cost": [2, 20]}
    row["sources"] = {"settlement": {"payload": payload, "sha256": digest(payload)}}
    row["execution"]["source_refs"] = [{"source_id": "settlement", "sha256": digest(payload), "pointer": ""}]
    assert select(m, e, [a], [row], ledger)["decision"] == "Stop"
    row["key"] = "different"
    with pytest.raises(ValidationError, match="dispatch"):
        select(m, e, [a], [row], ledger)


@pytest.mark.parametrize("routes", [("probe", "probe"), ("retry", "correction"), ("correction", "retry")])
def test_one_cold_probe_and_one_shared_ticket_per_key(routes):
    m, e, _, a, _, ledger = setup()
    ledger["spent_recovery"] = [a["_key"]]
    ledger["dispatches"] = [{"key": a["_key"], "revision": "rev-" + str(i),
                             "attempt_id": "attempt-" + str(i), "eligibility": route}
                            for i, route in enumerate(routes)]
    with pytest.raises(ValidationError, match="duplicate"):
        select(m, e, [a], [], ledger)
    ledger["dispatches"][1] = deepcopy(ledger["dispatches"][0])
    assert select(m, e, [a], [], ledger)["assessments"][0]["attempted_key_count"] == 1


def test_status_and_permission_flag_must_agree_before_correction():
    m, e, build, _, _, ledger, failed = retry_case()
    failed["execution"]["status"] = "permission_violation"
    raw = build()
    raw["profile"]["executable_entry"]["instruction"] += " modified"
    raw["recovery"] = {"kind": "correction", "failed_episode_id": failed["episode_id"],
                       "repair_note": "Change executable entry."}
    actions = validate_candidates([raw], e, m)
    with pytest.raises(ValidationError, match="permission"):
        select(m, e, actions, [], ledger)


@pytest.mark.parametrize("omitted", ["executions", "dispatches", "spent_recovery"])
def test_incomplete_ledger_cannot_be_treated_as_cold_start(omitted):
    m, e, _, a, _, ledger = setup()
    ledger.pop(omitted)
    with pytest.raises(ValidationError, match="ledger"):
        select(m, e, [a], [], ledger)


def test_correction_cannot_relabel_a_positive_known_revision_as_new():
    m, e, build, _, _, ledger, failed = retry_case()
    raw = build()
    raw["profile"]["executable_entry"]["instruction"] += " second entry"
    raw["recovery"] = {"kind": "correction", "failed_episode_id": failed["episode_id"],
                       "repair_note": "Reapply the second entry."}
    action = validate_candidates([raw], e, m)[0]
    history = [episode(m, action, "2", gain=1)]
    with pytest.raises(ValidationError, match="previously executed"):
        select(m, e, [action], history, ledger)
    raw["recovery"] = None
    ordinary = validate_candidates([raw], e, m)
    assert select(m, e, ordinary, history, ledger)["selected_eligibility"] == "empirical"


def test_runtime_binds_outcome_to_selected_revision_and_all_compatibility_fields(tmp_path):
    from corva.runtime import Controller
    from test_runtime import config, LocalTestTools, ScriptedProvider

    cfg, truth = config(tmp_path)
    control = Controller(cfg, ScriptedProvider(truth), LocalTestTools(cfg["workspace"]))
    try:
        assert control.run()["result"]
        row = control.writer.records()[0]
        ref, = row["execution"]["source_refs"]
        payload = row["sources"][ref["source_id"]]["payload"]
        expected = execution_identity(row, row["attempt_id"], row["candidates"][0])
        assert payload["identity"] == expected
        assert ref["sha256"] == digest(payload)
        row["metric_version"] = "other"
        with pytest.raises(ValidationError, match="identity"):
            select(cfg["manifest"], row["evidence"], row["candidates"], [row],
                   dict(executions=[], dispatches=[], spent_recovery=[]), balance=cfg["budget"])
    finally:
        control.writer.close()
