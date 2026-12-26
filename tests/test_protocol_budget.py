"""Controller invariants on synthetic candidate and observation records."""
import copy

import pytest

from corva.agents import validate_candidates, validate_evidence
from corva.contracts import ValidationError, digest
from corva.variants import raw_evidence, select_variant
from test_agents import fixture
from test_budget import episode, retry_case, select, setup


def current_observation():
    manifest, source, _, _ = fixture()
    manifest.update(round=1, observation_source_id="now")
    state = dict(source["s1"]["payload"], other=True)
    manifest["fields"]["other"] = {"type": "boolean"}
    payload = {"fields": state}
    source = {"payload": payload, "sha256": digest(payload), "partition": "validation"}
    sources = {"now": source, "yesterday": copy.deepcopy(source)}
    obj = raw_evidence({"state": state}, manifest, sources, "now")
    return obj, manifest, sources


@pytest.mark.parametrize("edit", [
    lambda f: f["source_refs"][0].update(source_id="yesterday"),
    lambda f: f["source_refs"][0].update(pointer="/fields/other"),
    lambda f: f.update(status="unavailable", value=None, source_refs=[]),
])
def test_observation_binds_field_and_round_even_when_values_match(edit):
    obj, manifest, sources = current_observation()
    edit(next(f for f in obj["fields"] if f["name"] == "ready"))
    with pytest.raises(ValidationError, match="current"):
        validate_evidence(obj, manifest, sources)


def test_missing_registered_field_rejects_whole_card():
    obj, manifest, sources = current_observation()
    obj["fields"].pop()
    with pytest.raises(ValidationError, match="incomplete Evidence"):
        validate_evidence(obj, manifest, sources)


def test_current_boolean_false_and_unavailable_are_distinct():
    obj, manifest, sources = current_observation()
    exported = next(f for f in obj["fields"] if f["name"] == "exported")
    assert exported["status"] == "observed" and exported["value"] is False
    assert validate_evidence(obj, manifest, sources) == obj


@pytest.mark.parametrize("invalid", [
    {"op": "unknown", "field": "score"},
    {"op": "truthy", "field": "absent"},
    {"op": "all", "predicates": []},
    {"op": "all", "predicates": ["exported", "unregistered"]},
    {"op": "ge", "field": "score"},
])
def test_invalid_output_predicate_never_reaches_dispatch(invalid):
    manifest, _, evidence, build = fixture()
    manifest["predicates"]["quality"] = invalid
    with pytest.raises(ValidationError):
        validate_candidates([build(), build("improve")], evidence, manifest)


def test_active_delivery_prerequisite_has_delivery_tier_and_utility():
    m, e, build, _, _, ledger = setup()
    m["gap_registry"]["export"]["prerequisites"].append("quality")
    blocker = validate_candidates([build("improve")], e, m)[0]
    assert blocker["_tier"] == 0
    history = [episode(m, blocker, gain=1, quality=-2.0)]
    decision = select(m, e, [blocker], history, ledger)
    assert decision["selected_eligibility"] == "empirical"
    assert decision["assessments"][0]["scheduling_utility"] == 1
    e["gaps"] = [gap for gap in e["gaps"] if gap["kind"] == "quality"]
    independent = validate_candidates([build("improve")], e, m)[0]
    assert independent["_tier"] == 1
    assert select(m, e, [independent], history, ledger)["selected_eligibility"] == "none"


def test_profile_reuse_requires_compatible_gap_applicability():
    m, _, e, build = fixture()
    other = build()["profile"]
    other["applicability"]["gap_ids"] = ["different-gap"]
    result = validate_candidates([build()], e, m, profiles=[other])
    assert result[0]["provisional"]


def test_current_execution_matches_digest_bound_receipt():
    m, e, _, a, _, ledger = setup()
    row = episode(m, a, gain=1)
    outcome = copy.deepcopy(row["execution"])
    outcome.pop("source_refs")
    payload = {"execution": outcome}
    source = {"payload": payload, "sha256": digest(payload), "partition": "validation"}
    row["sources"] = {"outcome": source}
    row["execution"]["source_refs"] = [{"source_id": "outcome", "sha256": source["sha256"], "pointer": ""}]
    assert select(m, e, [a], [row], ledger)["selected_eligibility"] == "empirical"
    row["execution"]["cost"][1] -= 1
    with pytest.raises(ValidationError, match="immutable outcome"):
        select(m, e, [a], [row], ledger)


def test_retained_retry_estimate_and_spent_ticket_are_independent_of_name():
    m, e, _, a, _, ledger, failure = retry_case()
    failure["execution"]["delivery_gain"] = 1
    result = select(m, e, [a], [], ledger, previous=a)
    assert result["selected_eligibility"] == "retry"
    assert result["assessments"][0]["scheduling_utility"] == 1
    ledger["dispatches"] = [{"attempt_id": "retry-1", "key": a["_key"],
                             "revision": a["_revision"], "eligibility": "retry"}]
    with pytest.raises(ValidationError, match="spent ticket"):
        select(m, e, [a], [], ledger)
    ledger["spent_recovery"] = [a["_key"]]
    assert select(m, e, [a], [], ledger)["selected_eligibility"] == "none"


def test_conflicting_dispatch_must_not_create_a_cold_probe():
    m, e, _, a, _, ledger = setup()
    row = episode(m, a, gain=1)
    ledger["dispatches"] = [{"attempt_id": row["attempt_id"], "key": "other", "revision": a["_revision"]}]
    with pytest.raises(ValidationError, match="identity"):
        select(m, e, [a], [row], ledger)


def test_ceiling_cost_is_integer_exact_and_includes_checker_once():
    m, e, _, a, _, ledger = setup()
    limit = 2 ** 53
    records = [episode(m, a, "1", gain=1, cost=[2, limit]),
               episode(m, a, "2", gain=1, cost=[1, limit + 1])]
    decision = select(m, e, [a], records, ledger, [2, limit])
    assert decision["assessments"][0]["cost"] == [2, limit + 1]
    assert decision["selected_eligibility"] == "none"
    assert select(m, e, [a], records, ledger, [2, limit + 1])["selected_eligibility"] == "empirical"


def test_final_route_tracks_filtered_and_model_selected_candidate():
    m, e, _, a, quality, ledger, _ = retry_case()
    choices = [a, quality]
    base = select(m, e, choices, [], ledger)
    assert base["selected_eligibility"] == "retry"
    filtered = select_variant("no_retry", base, choices)
    assert (filtered["selected_id"], filtered["selected_eligibility"]) == (quality["action_id"], "probe")
    for choice, route in [(quality["action_id"], "probe"), (None, "none")]:
        paid = select_variant("no_select", base, choices, request_id="r",
                              response={"selected_id": choice, "reason": "fixture"})
        assert paid["selected_eligibility"] == route
    assert base["selected_eligibility"] == "retry"


def test_repair_first_route_tracks_the_frozen_blocker_order():
    m, e, _, a, quality, ledger, _ = retry_case()
    quality["_tier"] = 0
    choices = [a, quality]
    base = select(m, e, choices, [], ledger)
    assert base["selected_eligibility"] == "retry"
    decision = select_variant("repair_first", base, choices, blocker_order=["quality", "export"])
    assert decision["selected_id"] == quality["action_id"]
    assert decision["selected_eligibility"] == "probe"
