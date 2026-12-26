"""Fixed evaluation projection with full real ledger records and replay parity.

Evaluation values and provider messages here are explicit test fixtures, not
experimental model measurements. The Writer and worker transcript are real.
"""
import copy
import json
from pathlib import Path

import pytest

from corva.executor import (Meter,ReActExecutor,WORKER_EVALUATION_PROJECTION,
                            project_worker_evaluation)
from corva.usage import AuditIncomplete,Generation,json_bytes,sha256
from corva.writer import Writer


def evaluation(size=150,payload_count=1000):
    return {"status":"scored","task":"ade","partition":"validation",
        "internal_checks":{"passed":True,"task":"ade","partition":"validation","count":2,
            "manifest_sha256":"m"*64,"quality_evaluated":False,
            "checks":[{"name":"identity_coverage_schema_geometry","passed":True}],
            "payload_files":[{"path":"masks/"+str(i)+".png","sha256":"a"*64} for i in range(payload_count)]},
        "evaluator":{"implementation":"native-fixture","metric":"miou","scale":"percent",
            "value":37.25,"count":2,"positive_support_classes":150,"nonvoid_pixels":120000,
            "annotation_sha256":"b"*64,"confusion_matrix":[[i+j for j in range(size)] for i in range(size)],
            "per_class_iou":{str(i):0.25 for i in range(size)},"per_question":{str(i):100 for i in range(size)},
            "native_stdout":"fixture output\n"*1000},
        "checker_process_receipt":{"status":"completed","executed":True,"returncode":0,
            "operation_id":"r:0:execute:tool:1","elapsed_seconds":1.0,"stdout":"large log"*1000}}


def test_projection_preserves_native_scalars_checks_and_full_source_hashes():
    full=evaluation();before=copy.deepcopy(full)
    projected=project_worker_evaluation(full,"r:0:execute:tool:1")
    assert full==before
    assert projected["projection"]==WORKER_EVALUATION_PROJECTION
    assert projected["projection_sha256"]==sha256(WORKER_EVALUATION_PROJECTION)
    assert projected["source"]["result_sha256"]==sha256(full)
    assert projected["evaluator"]["value"]==37.25
    assert projected["evaluator"]["metric"]=="miou" and projected["evaluator"]["count"]==2
    checks=projected["internal_checks"]
    assert checks["passed"] is True and checks["passed_checks"]==1 and checks["failed_checks"]==0
    assert checks["check_statuses"]==full["internal_checks"]["checks"]
    assert checks["payload_file_count"]==1000
    assert checks["payload_files_sha256"]==sha256(full["internal_checks"]["payload_files"])
    assert "confusion_matrix" not in projected["evaluator"]
    assert "per_class_iou" not in projected["evaluator"] and "per_question" not in projected["evaluator"]
    assert "native_stdout" not in projected["evaluator"]
    assert len(json_bytes(projected))<4000<len(json_bytes(full))


def test_projection_is_bounded_independent_of_payload_matrix_and_diagnostics():
    full=evaluation(300,10000)
    full["internal_checks"]["checks"]=[{"name":"per-record fixture","passed":i%2==0,"reason":"x"*10000} for i in range(10000)]
    full["evaluator"]["error"]="unbounded native diagnostic"*10000
    full["evaluator"]["unregistered_payload"]=[0]*100000
    projected=project_worker_evaluation(full,"r:0:execute:tool:1")
    assert len(json_bytes(projected))<4000
    checks=projected["internal_checks"]
    assert checks["passed_checks"]==5000 and checks["failed_checks"]==5000 and checks["unknown_checks"]==0
    assert "check_statuses" not in checks  # all-or-hash, never a selected prefix
    assert projected["evaluator"]["error"]["value_sha256"]==sha256(full["evaluator"]["error"])
    assert "unregistered_payload" not in projected["evaluator"]


class Provider:
    def __init__(self):self.calls=[];self.config={"context_window":32768}
    def generate(self,messages,limit,request_id,role):
        self.calls.append((request_id,copy.deepcopy(messages)))
        turn=int(request_id.rsplit(":",1)[1])
        action=({"thought":"read native fixture metric","tool":"evaluate","arguments":{}} if turn==1 else
                {"thought":"fixture complete","tool":"finish","arguments":{"artifact":"predictions.json","reason":"done"}})
        return Generation(json.dumps(action),{"request_id":request_id,"role":role,"cost":[0,5],"output_tokens":5})


class Tools:
    def __init__(self,path):
        self.workspace=Path(path);self.workspace.mkdir(exist_ok=True)
        (self.workspace/"predictions.json").write_text("[]")
        self.calls=0
    def invoke(self,tool,args,timeout,evaluate):
        assert tool=="evaluate" and args=={}
        self.calls+=1
        return evaluate()


class SimulatedProcessLoss(BaseException):pass


def worker_run(root,crash=False):
    root.mkdir()
    tools=Tools(root/"workspace");provider=Provider()
    writer=Writer(root/"ledger","r",{"fixture":"projection"},[10,2000])
    candidate={"profile":{"executable_entry":{"kind":"react","instruction":"Evaluate then finish"},
                           "tool_permissions":["evaluate"]}}
    config={"stage_timeout_seconds":60,"worker_max_output":64}
    worker=ReActExecutor(tools,Meter(writer,provider),config)
    full=evaluation()
    if crash:
        finish=writer.finish_operation
        def kill_after_complete_tool(operation_id,receipt):
            finish(operation_id,receipt)
            if operation_id.endswith(":tool:1"):raise SimulatedProcessLoss()
        writer.finish_operation=kill_after_complete_tool
        with pytest.raises(SimulatedProcessLoss):
            worker.execute(candidate,"r:0:execute",[5,1000],{},lambda:copy.deepcopy(full))
        assert writer.spent==[1,5]
        writer.close()
        writer=Writer(root/"ledger","r",{"fixture":"projection"},[10,2000])
        worker=ReActExecutor(tools,Meter(writer,provider),config)
    result=worker.execute(candidate,"r:0:execute",[5,1000],{},lambda:copy.deepcopy(full))
    assert result["status"]=="success"
    assert tools.calls==1 and [call[0] for call in provider.calls]==["r:0:execute:generation:1","r:0:execute:generation:2"]
    assert writer.spent==[1,10]
    stored=writer.operation("r:0:execute:tool:1")["receipt"]["result"]
    assert stored==full and len(stored["evaluator"]["confusion_matrix"])==150
    prompt=writer.get_checkpoint(0,"worker:request:2")["messages"]
    observation=json.loads(prompt[-1]["content"])["tool_observation"]
    assert observation==project_worker_evaluation(full,"r:0:execute:tool:1")
    assert len(json_bytes(prompt))+64*(len(prompt)+1)+64<32768
    assert writer.get_checkpoint(0,"worker:start")["observation_projection_hash"]==sha256(WORKER_EVALUATION_PROJECTION)
    writer.close()
    return prompt


def test_full_ade_receipt_is_kept_and_fresh_and_resumed_transcripts_are_identical(tmp_path):
    fresh=worker_run(tmp_path/"fresh")
    resumed=worker_run(tmp_path/"resumed",crash=True)
    assert fresh==resumed


@pytest.mark.parametrize("completed",[False,True])
def test_changed_projection_cannot_resume_original_worker_stage(tmp_path,completed):
    root=tmp_path/"run";root.mkdir()
    tools=Tools(root/"workspace");provider=Provider()
    writer=Writer(root/"ledger","r",{"fixture":"projection"},[10,2000])
    candidate={"profile":{"executable_entry":{"kind":"react","instruction":"Evaluate"},"tool_permissions":["evaluate"]}}
    writer.checkpoint(0,"worker:start",{"candidate_hash":sha256(candidate),"allowance":[5,1000],
        "observation_projection_hash":"different-fixed-projection"})
    if completed:writer.checkpoint(0,"worker:complete",{"status":"success"})
    worker=ReActExecutor(tools,Meter(writer,provider),{})
    with pytest.raises(AuditIncomplete,match="projection differs"):
        worker.execute(candidate,"r:0:execute",[5,1000],{},lambda:evaluation())
    assert not provider.calls and writer.spent==[0,0]
    writer.close()
