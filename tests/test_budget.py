import copy
import pytest
from corva.agents import validate_candidates
from corva.budget import budget_agent
from corva.contracts import ValidationError
from corva.retrieval import COMPATIBILITY_KEYS
from test_agents import fixture


def setup():
    m, _, e, build = fixture()
    candidates = validate_candidates([build(), build("improve")], e, m)
    repair = next(a for a in candidates if a["_tier"] == 0)
    quality = next(a for a in candidates if a["_tier"] == 1)
    ledger = {"complete": True, "dispatches": [], "executions": [], "spent_recovery": []}
    return m, e, build, repair, quality, ledger


def episode(m, a, ident="1", *, gain=0, quality=None, status="success", outcome=True, cost=None):
    return {**{k: m[k] for k in COMPATIBILITY_KEYS}, "episode_id": "e" + ident, "attempt_id": "t" + ident,
            "key": a["_key"], "revision": a["_revision"], "execution": {
                "status": status, "outcome_ok": outcome, "delivery_gain": gain,
                "measured_quality_delta": quality, "cost": cost or [2, 20],
                "permission_violation": False, "contract_violation": False, "reason": None,
                "source_refs": [{"receipt_id": "r" + ident}]}}


def select(m, e, candidates, bank, ledger, balance=None, previous=None):
    return budget_agent(e, candidates, balance or [10, 200], bank, ledger, previous, m)


def test_zero_measured_probe_delivery_priority_and_no_mutation():
    m, e, _, a, q, ledger = setup(); original = copy.deepcopy(ledger)
    result = select(m, e, [q, a], [], ledger)
    assert result["selected_id"] == a["action_id"] and result["decision"] == "Reroll"
    row = result["assessments"][0]
    assert row["coverage"] == 0 and row["risk"] is None and row["quality_gain"] is None
    assert row["scheduling_utility"] == 0 and row["eligibility"] == "probe"
    assert ledger == original


def test_consumed_probe_does_not_reset_with_name_revision_or_missing_bank():
    m, e, build, a, _, ledger = setup()
    ledger["dispatches"].append({"attempt_id": "reserved1", "key": a["_key"], "revision": a["_revision"]})
    raw = build(); raw["action_id"] = "new-name"; raw["profile"]["executable_entry"]["instruction"] += " edited"
    new = validate_candidates([raw], e, m)[0]
    assert new["_key"] == a["_key"] and new["_revision"] != a["_revision"]
    result = select(m, e, [new], [], ledger)
    assert result["decision"] == "Stop" and result["assessments"][0]["attempted_key_count"] == 1


def test_all_failures_and_null_quality_count_denominator_ceil_cost():
    m, e, _, _, a, ledger = setup()
    bank = [episode(m, a, "1", quality=4.0, cost=[1, 11]),
            episode(m, a, "2", quality=None, status="timeout", outcome=False, cost=[2, 12]),
            episode(m, a, "3", quality=-1.0, cost=[1, 10])]
    result = select(m, e, [a], bank, ledger)
    row = result["assessments"][0]
    assert row["coverage"] == 3 and row["measured_quality_count"] == 2
    assert row["quality_gain"] == 1 and row["risk"] == pytest.approx(1 / 3)
    assert row["cost"] == [2, 11] and row["eligibility"] == "empirical"
    assert row["episode_ids"] == ["e1", "e2", "e3"]
    assert select(m, e, [a], bank + [copy.deepcopy(bank[0])], ledger)["assessments"][0]["coverage"] == 3


def test_conflicting_duplicate_attempt_and_incomplete_record_fail_closed():
    m, e, _, a, _, ledger = setup(); first = episode(m, a, gain=1)
    second = copy.deepcopy(first); second["execution"]["cost"] = [8, 18]
    with pytest.raises(ValidationError, match="conflicting"): select(m, e, [a], [first, second], ledger)
    del first["execution"]["cost"]
    with pytest.raises(ValidationError, match="incomplete"): select(m, e, [a], [first], ledger)


def test_revision_mismatch_does_not_inherit_gain_or_reset_key_attempt():
    m, e, build, a, _, ledger = setup(); old = episode(m, a, gain=1)
    raw = build(); raw["profile"]["executable_entry"]["instruction"] += " v2"
    new = validate_candidates([raw], e, m)[0]
    result = select(m, e, [new], [old], ledger)
    assert result["decision"] == "Stop" and result["assessments"][0]["coverage"] == 0


def test_validation_partition_and_executor_mismatch_excluded_not_used_as_gain():
    m, e, _, a, _, ledger = setup(); one = episode(m, a, gain=1)
    one["validation_partition"] = "other"
    result = select(m, e, [a], [one], ledger)
    assert result["decision"] == "Stop" and result["assessments"][0]["coverage"] == 0


def retry_case():
    m, e, build, a, q, ledger = setup()
    failure = episode(m, a, status="tool_error", outcome=False)
    ledger["executions"] = [failure]
    raw = build(); raw["recovery"] = {"kind": "retry", "failed_episode_id": failure["episode_id"], "repair_note": None}
    return m, e, build, validate_candidates([raw], e, m)[0], q, ledger, failure


def test_retry_requires_immediate_generic_failure_replay_safe_and_shared_ticket():
    m, e, _, a, q, ledger, failure = retry_case()
    result = select(m, e, [a], [], ledger, previous=a)
    assert result["decision"] == "Keep" and result["assessments"][0]["eligibility"] == "retry"
    ledger["spent_recovery"] = [a["_key"]]
    assert select(m, e, [a], [], ledger)["decision"] == "Stop"
    ledger["spent_recovery"] = []; ledger["executions"].append(episode(m, q, "2", quality=1.0))
    assert select(m, e, [a], [], ledger)["decision"] == "Stop"


@pytest.mark.parametrize("field,value", [("status", "timeout"), ("contract_violation", True)])
def test_retry_rejects_timeout_or_contract_violation(field, value):
    m, e, _, a, _, ledger, _ = retry_case(); ledger["executions"][0]["execution"][field] = value
    assert select(m, e, [a], [], ledger)["decision"] == "Stop"


def test_permission_failure_cannot_authorize_retry_or_correction():
    m, e, _, a, _, ledger, _ = retry_case(); ledger["executions"][0]["execution"]["permission_violation"] = True
    with pytest.raises(ValidationError, match="permission"): select(m, e, [a], [], ledger)


def test_new_revision_correction_zero_utility_one_shared_ticket():
    m, e, build, a, _, ledger, failure = retry_case()
    raw = build(); raw["profile"]["executable_entry"]["instruction"] += " Correct faulty mapping."
    raw["recovery"] = {"kind": "correction", "failed_episode_id": failure["episode_id"], "repair_note": "Correct observed mapping."}
    new = validate_candidates([raw], e, m)[0]
    result = select(m, e, [new], [], ledger)
    assert result["assessments"][0]["eligibility"] == "correction"
    assert result["assessments"][0]["scheduling_utility"] == 0
    assert result["assessments"][0]["coverage"] == 0
    ledger["spent_recovery"] = [a["_key"]]
    assert select(m, e, [new], [], ledger)["decision"] == "Stop"


def test_empirical_eligibility_after_spent_recovery_ticket():
    m, e, _, a, _, ledger = setup(); ledger["spent_recovery"] = [a["_key"]]
    result = select(m, e, [a], [episode(m, a, gain=1)], ledger)
    assert result["assessments"][0]["eligibility"] == "empirical"


def test_checker_reserve_not_added_again_to_predicted_total_cost():
    m, e, _, a, _, ledger = setup()
    a["_checker_reserve"] = [2, 10]
    result = select(m, e, [a], [episode(m, a, gain=1, cost=[2, 20])], ledger, balance=[2, 20])
    assert result["decision"] == "Reroll"
    assert result["assessments"][0]["cost"] == [2, 20]
    a["_checker_reserve"] = [3, 10]
    result = select(m, e, [a], [episode(m, a, gain=1)], ledger, balance=[2, 20])
    assert result["decision"] == "Stop"
    assert result["assessments"][0]["reason"] == "checker_reserve_exceeds_allowance"
    a["_checker_reserve"] = None
    assert select(m, e, [a], [], ledger)["assessments"][0]["reason"] == "unknown_checker_bound"


def test_quality_negative_gain_and_all_failed_history_do_not_execute():
    m, e, _, _, q, ledger = setup()
    assert select(m, e, [q], [episode(m, q, quality=-1.0)], ledger)["decision"] == "Stop"
    assert select(m, e, [q], [episode(m, q, quality=10.0, status="timeout", outcome=False)], ledger)["decision"] == "Stop"


def test_empty_candidate_set_stops():
    m, e, _, _, _, ledger = setup()
    result = select(m, e, [], [], ledger)
    assert result["decision"] == "Stop" and result["selected_id"] is None and result["assessments"] == []
