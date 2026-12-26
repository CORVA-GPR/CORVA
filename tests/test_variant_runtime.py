"""Metered runtime integration with scripted transport, never benchmark results."""
import copy
import json
import pytest

from test_runtime import LocalTestTools, ScriptedProvider, config
from corva.contracts import digest, functional_signature
from corva.runtime import Controller
from corva.usage import Generation
from corva.variants import raw_evidence


def candidate(manifest, group="delivery", operation="deliver"):
    op = manifest["operations"][operation]
    return {"action_id": "model-" + group, "target_group": [group], "provisional": True,
            "recovery": None, "profile": {"profile_id": "p-" + group,
                "applicability": {"operation": operation, "gap_ids": [group]},
                "input_contract": copy.deepcopy(op["input_contract"]),
                "output_contract": copy.deepcopy(op["output_contract"]),
                "tool_permissions": copy.deepcopy(op["tool_permissions"]),
                "executable_entry": {"kind": "react", "instruction": "Write the fixture predictions"}}}


class VariantProvider(ScriptedProvider):
    def __init__(self, predictions, *, broken_drafts=False, selection_cost=5, two_gaps=False):
        super().__init__(predictions)
        self.broken_drafts = broken_drafts
        self.selection_cost = selection_cost
        self.two_gaps = two_gaps
        self.envelopes = []
        self.prompts = []

    def generate(self, messages, limit, request_id, role):
        envelope = json.loads(messages[1]["content"])
        self.envelopes.append((role, copy.deepcopy(envelope)))
        self.prompts.append((role, messages[0]["content"]))
        if role.startswith("joint:"):
            self.calls.append(role)
            if self.broken_drafts and envelope["pass_index"] < envelope["total_passes"] - 1:
                text = "{this paid draft is malformed"
            else:
                source_id = envelope["observation_source_id"]
                state = envelope["sources"][source_id]["payload"]["fields"]
                evidence = raw_evidence({"state": state}, envelope["manifest"], envelope["sources"], source_id)
                text = json.dumps({"evidence": evidence, "candidates": [candidate(envelope["manifest"])]})
            cost = 5
        elif role == "selection":
            self.calls.append(role)
            text = json.dumps({"selected_id": envelope["allowed_selected_ids"][0], "reason": "Fixture chooses admissible ID"})
            cost = self.selection_cost
        elif self.two_gaps and role in ("evidence", "action"):
            self.calls.append(role)
            if role == "evidence":
                source_id = envelope["observation_source_id"]
                state = envelope["sources"][source_id]["payload"]["fields"]
                text = json.dumps(raw_evidence({"state": state}, envelope["manifest"], envelope["sources"], source_id))
            else:
                text = json.dumps([candidate(envelope["manifest"]), candidate(envelope["manifest"], "aux", "deliver_aux")])
            cost = 5
        else:
            return super().generate(messages, limit, request_id, role)
        return Generation(text, {"cost": [0, cost], "request_id": request_id,
                                "role": role, "input_tokens": 20, "output_tokens": cost})


@pytest.mark.parametrize("passes", [1, 2, 3])
def test_joint_passes_are_actual_metered_calls_and_only_final_is_validated(tmp_path, passes):
    conf, predictions = config(tmp_path)
    conf.update(variant=f"mono{passes}", max_rounds=1)
    provider = VariantProvider(predictions, broken_drafts=True)
    control = Controller(conf, provider, LocalTestTools(conf["workspace"]))
    try:
        result = control.run()
        assert result["result"]["validation_score"] == 100
        assert provider.calls == [f"joint:{i+1}" for i in range(passes)] + ["worker", "worker"]
        assert control.writer.spent[1] == 5 * (passes + 2)
        record = control.writer.records()[0]
        assert record["decision"]["selected_id"] is not None
        for index in range(passes):
            receipt = control.writer.operation(f"{conf['run_id']}:0:joint:{index+1}")
            assert receipt["state"] == "complete" and receipt["receipt"]["cost"] == [0, 5]
        if passes > 1:
            draft_envelopes = [env for role, env in provider.envelopes if role.startswith("joint:")]
            assert draft_envelopes[-1]["previous_unvalidated_draft"] == "{this paid draft is malformed"
    finally:
        control.writer.close()


def test_no_observation_skips_evidence_and_forwards_raw_checker_logs(tmp_path):
    conf, predictions = config(tmp_path)
    conf.update(variant="no_observation", max_rounds=1)
    provider = VariantProvider(predictions)
    control = Controller(conf, provider, LocalTestTools(conf["workspace"]))
    try:
        assert control.run()["result"]["validation_score"] == 100
        assert provider.calls == ["action", "worker", "worker"]
        action = next(env for role, env in provider.envelopes if role == "action")
        assert "raw_observation" in action and "checks" in action["raw_observation"]
        assert action["raw_observation"]["checks"]["passed"] is False
        assert control.writer.spent[1] == 15
    finally:
        control.writer.close()


def test_no_construct_uses_changed_prompt_but_common_validators(tmp_path):
    conf, predictions = config(tmp_path)
    conf.update(variant="no_construct", max_rounds=1)
    provider = VariantProvider(predictions)
    control = Controller(conf, provider, LocalTestTools(conf["workspace"]))
    try:
        assert control.run()["result"] is not None
        assert provider.calls == ["evidence", "action", "worker", "worker"]
        assert "NOCONSTRUCT" in next(prompt for role, prompt in provider.prompts if role == "action")
        assert control.writer.records()[0]["candidates"][0]["action_id"].startswith("a-")
    finally:
        control.writer.close()


def test_no_select_choice_is_paid_and_linked_to_decision(tmp_path):
    conf, predictions = config(tmp_path)
    conf.update(variant="no_select", max_rounds=1)
    provider = VariantProvider(predictions, selection_cost=7)
    control = Controller(conf, provider, LocalTestTools(conf["workspace"]))
    try:
        assert control.run()["result"] is not None
        assert provider.calls == ["evidence", "action", "selection", "worker", "worker"]
        assert control.writer.spent[1] == 27
        record = control.writer.records()[0]
        request_id = record["decision"]["selection_request_id"]
        assert control.writer.operation(request_id)["receipt"]["cost"] == [0, 7]
        assert record["budget_timing"]["generated_tokens"] == 7
    finally:
        control.writer.close()


def test_no_select_rechecks_affordability_after_paying_choice(tmp_path):
    conf, predictions = config(tmp_path)
    conf.update(variant="no_select", max_rounds=1, budget=[500, 32015])
    provider = VariantProvider(predictions, selection_cost=10)
    control = Controller(conf, provider, LocalTestTools(conf["workspace"]))
    try:
        result = control.run()
        assert result["result"] is None
        assert provider.calls == ["evidence", "action", "selection"]
        assert control.writer.spent == [1, 20]
        assert control.writer.ledger()["dispatches"] == []
        assert control.writer.records()[0]["decision"]["decision"] == "Stop"
    finally:
        control.writer.close()


def test_repair_first_uses_a_different_frozen_blocker_order(tmp_path):
    results = {}
    frozen_order = None
    for mode in ("corva", "repair_first"):
        directory = tmp_path / mode
        directory.mkdir()
        conf, predictions = config(directory)
        manifest = conf["manifest"]
        manifest["fields"]["aux_ready"] = {"type": "boolean"}
        manifest["predicates"]["aux_ready"] = {"field": "aux_ready", "op": "eq", "value": True}
        manifest["gap_registry"]["aux"] = {"kind": "delivery", "target_predicate": "aux_ready", "prerequisites": ["data_ready"]}
        manifest["operations"]["deliver_aux"] = copy.deepcopy(manifest["operations"]["deliver"])
        manifest["operations"]["deliver_aux"]["output_contract"] = ["aux_ready"]
        if frozen_order is None:
            choices = [candidate(manifest), candidate(manifest, "aux", "deliver_aux")]
            ordered = sorted(choices, key=lambda a: digest({"target_group": a["target_group"],
                "signature": functional_signature(a["profile"], manifest)}))
            frozen_order = [ordered[-1]["target_group"][0], ordered[0]["target_group"][0]]
        conf.update(variant=mode, max_rounds=1, blocker_order=frozen_order,
                    extra_observations={"aux_ready": {"path": "aux.json"}})
        tools = LocalTestTools(conf["workspace"])
        (tools.workspace / "aux.json").write_text("false")
        control = Controller(conf, VariantProvider(predictions, two_gaps=True), tools)
        try:
            control.run()
            record = control.writer.records()[0]
            selected = next(a for a in record["candidates"] if a["action_id"] == record["decision"]["selected_id"])
            results[mode] = selected["target_group"][0]
            assert record["execution"] is not None
        finally:
            control.writer.close()
    assert results["corva"] != results["repair_first"]
    assert results["repair_first"] == frozen_order[0]


@pytest.mark.parametrize("mode,executes", [("no_probe", False), ("no_probe_retry", False),
    ("no_retry", True), ("no_correction", True), ("no_recovery", True)])
def test_recovery_variants_filter_actual_dispatch_without_unmetered_calls(tmp_path, mode, executes):
    conf, predictions = config(tmp_path)
    conf.update(variant=mode, max_rounds=1)
    provider = VariantProvider(predictions)
    control = Controller(conf, provider, LocalTestTools(conf["workspace"]))
    try:
        result = control.run()
        assert provider.calls == ["evidence", "action"] + (["worker", "worker"] if executes else [])
        assert (result["result"] is not None) is executes
        assert len(control.writer.ledger()["dispatches"]) == int(executes)
        assert control.writer.spent[1] == (20 if executes else 10)
        decision = control.writer.records()[0]["decision"]
        assert decision["recovery_ablation"]["name"] == mode
        assert decision["assessments"][0]["eligibility"] == ("probe" if executes else "none")
    finally:
        control.writer.close()
