"""Test controller behavior with deterministic model responses."""
import json
import os
from pathlib import Path

import pytest

from corva.cli import main, validate_config
from corva.executor import Meter
from corva.runtime import Controller, VisualObserver
from corva.usage import Generation, context_estimate
from corva.writer import Writer
from test_runtime import LocalTestTools, ScriptedProvider, config
from test_variant_runtime import VariantProvider, candidate
from corva.variants import raw_evidence


def launch(tmp_path, provider=ScriptedProvider, **options):
    cfg, truth = config(tmp_path)
    cfg.update(max_rounds=1, **options)
    return Controller(cfg, provider(truth), LocalTestTools(cfg["workspace"]))


def test_reserved_check_survives_known_worker_context_exhaustion(tmp_path):
    class Exhaust(ScriptedProvider):
        def generate(self, *args):
            reply = super().generate(*args)
            if self.worker_turn == 1:
                self.config["context_window"] = 1
            return reply
    ctl = launch(tmp_path, Exhaust)
    try:
        output = ctl.run()
        episode, = ctl.writer.records()
        assert output["result"]["validation_score"] == 100
        assert episode["execution"]["status"] == "exhausted"
        assert episode["checks"] == dict(CurrentExecution=True, PathOK=True, SubmitOK=True, OutOK=False)
        assert not ctl.writer.profiles()
        assert ctl.writer.spent == [3,15]  # initial observation, write, reserved check
        assert episode["execution"]["cost"] == [2,5]
        assert ctl.writer.get_checkpoint(0,"worker:start")["allowance"] == [92,30000]
    finally:
        ctl.writer.close()


def test_unchecked_timeout_has_no_quality_measurement(tmp_path, monkeypatch):
    ctl = launch(tmp_path, require_model_bundle=True)
    workspace = Path(ctl.config["workspace"])
    (workspace/"predictions.json").write_text(json.dumps(ctl.meter.provider.predictions))
    real = ctl.deadlines.remaining_seconds
    monkeypatch.setattr(ctl.deadlines, "remaining_seconds", lambda stage_id=None: 0 if stage_id else real())
    try:
        assert ctl.run()["result"] is None
        episode, = ctl.writer.records()
        before = {f["name"]:f["value"] for f in episode["evidence"]["fields"]}
        assert before["validation_score"] == 100
        execution = episode["execution"]
        assert execution["status"] == "timeout"
        assert execution["measured_quality_delta"] is None
        assert execution["delivery_gain"] == execution["selection_utility"] == 0
        assert not any(episode["checks"].values())
    finally:
        ctl.writer.close()


@pytest.mark.parametrize("error", [ValueError(""), KeyError("argument"), TypeError("invalid tool")])
def test_replayed_contract_error_cannot_open_retry(tmp_path, error):
    writer = Writer(tmp_path/"ledger", "x", {}, [10,100])
    meter = Meter(writer, ScriptedProvider([]))
    try:
        def reject():
            raise error
        with pytest.raises(type(error)):
            meter.tool("worker","write",{},reject)
        with pytest.raises(ValueError):
            meter.tool("worker","write",{},lambda:pytest.fail("tool reissued"))
        assert writer.spent == [1,0]
    finally:
        writer.close()


def test_sealed_reentry_recovers_missing_export_but_preserves_conflict(tmp_path):
    ctl = launch(tmp_path,resource_limits={"gpu_count":1})
    try:
        first = ctl.run()
        path = ctl.writer.root/"result.json"
        sealed = json.loads(path.read_text())
        calls = list(ctl.meter.provider.calls)
        resources = first["resources"]
        assert resources["gpu_allocation_seconds"] == resources["online_wall_seconds"] > 0
        path.unlink()
        assert ctl.run() == sealed == json.loads(path.read_text())
        path.write_text("{}")
        assert ctl.run()["status"] == "audit_incomplete"
        assert path.read_text() == "{}"
        assert calls == ctl.meter.provider.calls
    finally:
        ctl.writer.close()


def test_cannot_reuse_old_prediction_by_touching_timestamp(tmp_path):
    class Touch(ScriptedProvider):
        def generate(self, *args):
            reply = super().generate(*args)
            if self.worker_turn == 1:
                os.utime(file, (1,1))
            return reply
    cfg, truth = config(tmp_path)
    tools = LocalTestTools(cfg["workspace"])
    file = tools.workspace/"predictions.json"
    file.write_text(json.dumps(truth))
    class Old(VisualObserver):
        def observe(self):
            o = super().observe()
            # A separate initial prerequisite is missing. The stage writes
            # no new artifact, even though the old export still passes.
            if file.stat().st_mtime != 1:
                o["state"]["artifact_valid"] = False
            return o
    cfg["max_rounds"] = 1
    ctl = Controller(cfg, Touch(truth,old_only=True),tools,observer=Old(cfg,cfg["workspace"]))
    try:
        assert ctl.run()["result"] is None
        row, = ctl.writer.records()
        assert row["checks"]["PathOK"] and row["checks"]["SubmitOK"]
        assert not row["checks"]["CurrentExecution"] and not ctl.writer.profiles()
    finally:
        ctl.writer.close()


def test_no_observation_does_not_retrieve_discarded_evidence(tmp_path, monkeypatch):
    ctl = launch(tmp_path, VariantProvider, variant="no_observation")
    original = ctl._memory
    def only_action(index, role, *args):
        assert role == "action"
        return original(index,role,*args)
    monkeypatch.setattr(ctl, "_memory", only_action)
    try:
        assert ctl.run()["result"]
        assert ctl.writer.get_checkpoint(0,"retrieval:evidence") is None
    finally:
        ctl.writer.close()


def test_checker_detail_and_export_format_reach_the_right_roles(tmp_path):
    ctl = launch(tmp_path, VariantProvider)
    (ctl.workspace/"predictions.json").write_text("[]")
    try:
        assert ctl.run()["result"]
        seen = dict(ctl.meter.provider.envelopes)
        evidence = seen["evidence"]
        source = evidence["sources"][evidence["observation_source_id"]]["payload"]
        assert source["checker_events"][0]["passed"] is False
        fields = {f["name"]:f["value"] for f in seen["action"]["evidence"]["fields"]}
        assert fields["delivery_diagnostic"] == [source["checker_events"][0]["reason"]]
        task = seen["worker"]["context"]["task_manifest"]
        assert "0..99" in task["export_format"]
    finally:
        ctl.writer.close()


def test_two_feasible_targets_rank_delivery_before_quality(tmp_path):
    class Both(ScriptedProvider):
        def generate(self, messages, limit, request_id, role):
            payload = json.loads(messages[1]["content"])
            if role == "evidence":
                sid = payload["observation_source_id"]
                reply = raw_evidence({"state":payload["current_source"]["observed_fields"]},
                                      payload["manifest"],payload["sources"],sid)
            elif role == "action":
                reply = [candidate(payload["manifest"],"quality","improve"), candidate(payload["manifest"])]
            else:
                return super().generate(messages,limit,request_id,role)
            return Generation(json.dumps(reply),dict(cost=[0,5],role=role,request_id=request_id))
    ctl = launch(tmp_path,Both,require_model_bundle=True)
    old = [dict(r,label=0) for r in ctl.meter.provider.predictions]
    (ctl.workspace/"predictions.json").write_text(json.dumps(old))
    try:
        ctl.run()
        row, = ctl.writer.records()
        assert [a["eligibility"] for a in row["decision"]["assessments"]] == ["probe","probe"]
        dispatched, = ctl.writer.ledger()["dispatches"]
        assert dispatched["candidate"]["target_group"] == ["delivery"]
        assert row["decision"]["balance"] == [499,127990]
    finally:
        ctl.writer.close()


def test_context_window_uses_tokens_for_reference_model():
    messages = [{"role":"user","content":" quality"*20000}]
    estimate, method = context_estimate(messages,"gpt-4o-2024-11-20")
    assert method == "o200k_base_with_framing"
    assert estimate+4096 < 128000 < len(messages[0]["content"].encode())


@pytest.mark.parametrize("bad",['{"tool":"finish","tool":"read_file","arguments":{},"thought":"x"}',
                                '{"tool":"read_file","thought":"x","arguments":{"path":1e400}}',
                                '{"tool":"finish","thought":"x","arguments":{"artifact":"task_manifest.json","reason":"ok"}}'])
def test_malformed_worker_cannot_promote_a_profile(tmp_path,bad):
    class Invalid(ScriptedProvider):
        def generate(self,*args):
            result = super().generate(*args)
            return Generation(bad,result.receipt) if self.worker_turn==2 else result
    ctl=launch(tmp_path,Invalid)
    try:
        assert ctl.run()["result"]  # the earlier write was independently checked
        record,=ctl.writer.records()
        assert record["execution"]["status"] == "contract_violation"
        assert not ctl.writer.profiles()
    finally:
        ctl.writer.close()


def test_cold_probe_is_enforced_at_dispatch_and_ids_are_idempotent(tmp_path):
    w=Writer(tmp_path/"run","x",{},[20,100])
    try:
        proposal={"_key":"k","_revision":"h"}
        assert w.reserve_dispatch(0,proposal,"probe",[5,10]) == w.reserve_dispatch(0,proposal,"probe",[5,10])
        with pytest.raises(ValueError,match="probe"):
            w.reserve_dispatch(1,dict(proposal,_revision="different"),"probe",[5,10])
        assert len(w.ledger()["dispatches"]) == 1
    finally:
        w.close()


def init_args(tmp_path,task,record):
    file=tmp_path/"task.json"
    file.write_text(json.dumps(dict(task=task, schema_version=1, partition="validation",records=[record])))
    data=tmp_path/"data"
    data.mkdir()
    (data/"public").write_text("public fixture")
    return ["init","--task-manifest",str(file),"--dataset-root",str(data),
            "--annotations",str(tmp_path/"labels.json"),"--workspace",str(tmp_path/"workspace"),
            "--run-directory",str(tmp_path/"run"),"--run-id","fixture","--image","sha256:"+"1"*64,
            "--seed","1","--output",str(tmp_path/"config.json")]


def test_evaluator_sidecar_bytes_are_frozen_by_init(tmp_path):
    args=init_args(tmp_path,"ade",{"id":"a","height":1,"width":1})
    from PIL import Image
    Image.new("L",(1,1),color=1).save(tmp_path/"mask.png")
    (tmp_path/"labels.json").write_text('[{"id":"a","mask":"mask.png"}]')
    main(args)
    cfg=json.loads((tmp_path/"config.json").read_text())
    validate_config(cfg)
    Image.new("L",(1,1),color=2).save(tmp_path/"mask.png")
    with pytest.raises(ValueError,match="masks changed"):
        validate_config(cfg)


def test_vqa_requires_questions_in_public_mount(tmp_path):
    args=init_args(tmp_path,"vqa",{"question_id":1,"image_id":1})
    (tmp_path/"labels.json").write_text("{}")
    with pytest.raises(ValueError,match="questions"):
        main(args)
    with pytest.raises(ValueError,match="online data root"):
        main(args+["--questions",str(tmp_path/"labels.json")])
