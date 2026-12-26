"""Exercise the controller, task checkers and writer with a scripted provider."""
import copy
import json
from pathlib import Path
import pytest

from corva.cli import make_manifest
from corva.executor import DockerTools, Meter, WORKER_PROMPT
from corva.runtime import Controller, _json_response
from corva.usage import Generation, AuditIncomplete, BudgetExhausted
from corva.writer import Writer


class LocalTestTools(DockerTools):
    """Only the file-writing tool is used by these deterministic tests."""
    def __init__(self,workspace):
        self.workspace=Path(workspace); self.workspace.mkdir()
    def run_python(self,*args):
        raise AssertionError("Tests must not execute generated programs on the host")


class ScriptedProvider:
    def __init__(self, predictions, malformed=False, missing_usage=False, old_only=False):
        self.predictions=predictions; self.calls=[]; self.malformed=malformed
        self.missing_usage=missing_usage; self.old_only=old_only; self.worker_turn=0
        self.config={"context_window":128000}

    def generate(self,messages,limit,request_id,role):
        self.calls.append(role)
        if self.missing_usage: raise AuditIncomplete("fixture missing receipt")
        envelope=json.loads(messages[1]["content"])
        if self.malformed:
            text="{broken"
        elif role=="evidence":
            source_id=envelope["observation_source_id"]
            source=envelope["sources"][source_id]
            state=source["payload"]["fields"]
            fields=[]; refs={}
            for name,value in state.items():
                ref={"source_id":source_id,"sha256":source["sha256"],"pointer":"/fields/"+name}
                refs[name]=ref
                fields.append({"name":name,"value":value,"status":"unavailable" if value is None else "observed",
                               "source_refs":[] if value is None else [ref],"derivation":None})
            gaps=[] if state["artifact_valid"] else [{"id":"delivery","kind":"delivery","target_predicate":"artifact_valid","source_refs":[refs["artifact_valid"]]}]
            text=json.dumps({"round":envelope["round"],"workspace_hash":envelope["manifest"]["workspace_hash"],"fields":fields,"gaps":gaps})
        elif role=="action":
            if not envelope["evidence"]["gaps"]: text="[]"
            else:
                op=envelope["manifest"]["operations"]["deliver"]
                text=json.dumps([{"action_id":"arbitrary-model-name","target_group":["delivery"],"provisional":True,"recovery":None,
                    "profile":{"profile_id":"p","applicability":{"operation":"deliver","gap_ids":["delivery"]},
                    "input_contract":op["input_contract"],"output_contract":op["output_contract"],"tool_permissions":op["tool_permissions"],
                    "executable_entry":{"kind":"react","instruction":"Write the fixture predictions"}}}])
        else:
            self.worker_turn+=1
            if self.worker_turn==1 and not self.old_only:
                text=json.dumps({"thought":"fixture transport","tool":"write_file","arguments":{"path":"predictions.json","content":json.dumps(self.predictions)}})
            else:
                text=json.dumps({"thought":"fixture transport","tool":"finish","arguments":{"artifact":"predictions.json","reason":"fixture complete"}})
        return Generation(text,{"cost":[0,5],"request_id":request_id,"role":role,"input_tokens":20,"output_tokens":5})


def config(tmp_path):
    data=tmp_path/"data"; data.mkdir()
    rows=[{"split":"train","index":0},{"split":"train","index":1}]
    manifest={"schema_version":1,"task":"cifar","partition":"validation","records":rows}
    truth=[dict(rows[0],label=5),dict(rows[1],label=6)]
    labels=tmp_path/"labels.json"; labels.write_text(json.dumps(truth))
    (data/"images-note.txt").write_text("Controlled fixture: no model training")
    m=tmp_path/"task.json"; m.write_text(json.dumps(manifest))
    return {"run_id":"controlled-fixture","manifest":make_manifest(manifest,123),
            "workspace":str(tmp_path/"workspace"),"run_directory":str(tmp_path/"run"),
            "task_manifest":str(m),"dataset_root":str(data),"validation_annotations":str(labels),
            "budget":[500,128000],"artifact":"predictions.json","max_rounds":3},truth


def test_real_file_round_admission_and_following_stop(tmp_path):
    c,predictions=config(tmp_path); provider=ScriptedProvider(predictions)
    control=Controller(c,provider,LocalTestTools(c["workspace"]))
    output=control.run()
    assert output["result"]["validation_score"]==100
    assert output["run_origin"] == "controller_execution"
    records=control.writer.records()
    assert len(records)==2 and records[0]["execution"]["delivery_gain"]==1
    assert records[0]["execution"]["measured_quality_delta"] is None
    assert records[1]["decision"]["decision"]=="Stop" and records[1]["execution"] is None
    assert len(control.writer.profiles())==1
    assert provider.calls==["evidence","action","worker","worker","evidence","action"]
    assert control.writer.spent==[4,30]  # before, write, checker, next-before; 6 generations
    assert records[0]["execution"]["cost"]==[2,10]
    assert records[0]["execution"]["source_refs"]
    from corva.contracts import resolve_reference
    for ref in records[0]["execution"]["source_refs"]:
        assert resolve_reference(ref,records[0]["sources"])["execution"]["cost"]==[2,10]
    assert (control.writer.root/"operations.jsonl").is_file()
    control.writer.close()


def test_malformed_evidence_is_charged_and_no_action_or_worker_runs(tmp_path):
    c,truth=config(tmp_path); provider=ScriptedProvider(truth,malformed=True)
    control=Controller(c,provider,LocalTestTools(c["workspace"]))
    output=control.run()
    assert output["result"] is None
    assert provider.calls==["evidence"] and control.writer.spent==[1,5]
    assert control.writer.records()[0]["execution"] is None
    control.writer.close()


def test_missing_usage_terminates_audit_incomplete(tmp_path):
    c,truth=config(tmp_path); provider=ScriptedProvider(truth,missing_usage=True)
    control=Controller(c,provider,LocalTestTools(c["workspace"]))
    output=control.run()
    assert output["status"]=="audit_incomplete" and output["result"] is None
    with pytest.raises(AuditIncomplete): control.writer.assert_reconciled()
    control.writer.close()


def test_zero_rounds_does_not_admit_preexisting_predictions(tmp_path):
    c,truth=config(tmp_path); c["max_rounds"]=0
    tools=LocalTestTools(c["workspace"])
    (tools.workspace/"predictions.json").write_text(json.dumps(truth))
    provider=ScriptedProvider(truth)
    control=Controller(c,provider,tools)
    assert control.run()["result"] is None and not provider.calls
    control.writer.close()


def test_context_overflow_makes_no_model_request(tmp_path):
    c,truth=config(tmp_path); provider=ScriptedProvider(truth)
    provider.config["context_window"]=10
    control=Controller(c,provider,LocalTestTools(c["workspace"]))
    output=control.run()
    assert output["termination_reason"]=="controller_failure" and provider.calls==[]
    assert control.writer.spent==[1,0]
    control.writer.assert_reconciled()
    control.writer.close()


def test_duplicate_and_nonfinite_json_rejected():
    with pytest.raises(ValueError): _json_response('{"a":1,"a":2}')
    with pytest.raises(ValueError): _json_response('{"a":NaN}')


def test_completed_but_unsettled_controller_request_is_not_reissued(tmp_path):
    c,truth=config(tmp_path); provider=ScriptedProvider(truth)
    control=Controller(c,provider,LocalTestTools(c["workspace"]))
    control.writer.begin_operation("controlled-fixture:0:evidence","evidence",{})
    control.writer.finish_operation("controlled-fixture:0:evidence",{"cost":[0,7]})
    result=control.run()
    assert result["status"]=="audit_incomplete" and provider.calls==[]
    control.writer.close()


def test_sealed_run_does_not_invoke_more_models(tmp_path):
    c,truth=config(tmp_path); provider=ScriptedProvider(truth)
    control=Controller(c,provider,LocalTestTools(c["workspace"]))
    result=control.run(); calls=list(provider.calls)
    again=control.run()
    assert again["result"]==result["result"] and provider.calls==calls
    control.writer.close()


def test_production_bundle_requirement_prevents_prediction_only_admission(tmp_path):
    c,truth=config(tmp_path); c["require_model_bundle"]=True
    control=Controller(c,ScriptedProvider(truth),LocalTestTools(c["workspace"]))
    result=control.run()
    assert result["result"] is None
    e=control.writer.records()[0]
    assert e["checks"]["SubmitOK"] and not e["checks"]["PathOK"]
    assert e["promoted_profile_ids"]==[]
    control.writer.close()


def test_bundle_only_repair_is_a_current_execution_witness(tmp_path):
    c,truth=config(tmp_path); c["require_model_bundle"]=True
    tools=LocalTestTools(c["workspace"])
    (tools.workspace/"predictions.json").write_text(json.dumps(truth))
    class BundleProvider(ScriptedProvider):
        def generate(self,messages,limit,request_id,role):
            if role!="worker": return super().generate(messages,limit,request_id,role)
            self.calls.append(role); self.worker_turn+=1
            bundle={"predictions":"predictions.json","model_files":["weights.bin"],
                    "inference_entry":{"path":"infer.py","args":[]}}
            writes=[("weights.bin","fixture weight"),("infer.py","# controlled fixture"),
                    ("model_bundle.json",json.dumps(bundle))]
            if self.worker_turn<=len(writes):
                path,content=writes[self.worker_turn-1]
                action={"thought":"fixture","tool":"write_file","arguments":{"path":path,"content":content}}
            else:
                action={"thought":"fixture","tool":"finish","arguments":{"artifact":"predictions.json","reason":"complete"}}
            return Generation(json.dumps(action),{"cost":[0,5],"request_id":request_id,"role":role})
    control=Controller(c,BundleProvider(truth),tools)
    result=control.run()
    assert result["result"] and result["result"]["validation_score"]==100
    execution=control.writer.records()[0]["execution"]
    assert "predictions.json" not in execution["produced_files"]
    assert "model_bundle.json" in execution["produced_files"]
    assert "weights.bin" in result["result"]["files"]
    control.writer.close()


def test_sealed_return_checks_bytes_again(tmp_path):
    c,truth=config(tmp_path); provider=ScriptedProvider(truth)
    control=Controller(c,provider,LocalTestTools(c["workspace"]))
    result=control.run(); calls=list(provider.calls)
    file=control.writer.root/"artifacts"/result["result"]["artifact_id"]/"predictions.json"
    file.chmod(0o644); file.write_text("corrupted")
    assert control.run()["status"]=="audit_incomplete" and provider.calls==calls
    control.writer.close()
