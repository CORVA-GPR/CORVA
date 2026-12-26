"""Exercise crash recovery using actual processes and synthetic receipts."""
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

import pytest

from corva.recovery import (cleanup_interrupted_tool, reconcile_operation, recover_supervised_operations,
                            resume_plan, settle_interrupted_dispatch,
                            settle_local_interruption)
from corva.usage import AuditIncomplete, json_bytes, sha256
from corva.writer import Writer

REPO = Path(__file__).resolve().parents[1]


def writer(tmp_path, manifest=None):
    return Writer(tmp_path/"run", "r", manifest or {"contract":"v1"}, [10,100])


def killed_local_process(tmp_path, phase):
    """Perform one actual subprocess file append, then SIGKILL the Writer."""
    child = r'''
import json,os,signal,subprocess,sys
from pathlib import Path
from corva.writer import Writer
from corva.usage import sha256
root=Path(sys.argv[1]); phase=sys.argv[2]
w=Writer(root/'run','r',{'contract':'v1'},[10,100])
request={'operation':'append','path':str(root/'effects.txt')}
if phase=='interrupted':
    candidate={'_key':'key','_revision':'rev','profile':{'profile_id':'p'}}
    w.reserve_dispatch(0,candidate,'retry',[5,50])
    w.checkpoint(0,'dispatch',{'stage_start':w.spent,'candidate':candidate})
op='r:0:execute:tool:1'
w.begin_operation(op,'worker',request)
command=[sys.executable,'-c',"from pathlib import Path; import sys; p=Path(sys.argv[1]); p.open('a').write('one\\n')",str(root/'effects.txt')]
process=subprocess.Popen(command)
process.wait(timeout=10)
assert process.returncode==0
(root/'child_pid.txt').write_text(str(process.pid))
receipt={'request_id':op,'role':'worker','request_hash':sha256(request),'cost':[1,0],'result':{'written':True}}
if phase=='complete':
    w.finish_operation(op,receipt)
    w.checkpoint(0,'worker:1',{'turn':1,'messages':[{'role':'user','content':'keep exact history'}],'stage_start':[0,0]})
elif phase=='spool':
    w.spool_receipt(op,receipt)
(root/'controller_pid.txt').write_text(str(os.getpid()))
os.kill(os.getpid(),signal.SIGKILL)
'''
    process=subprocess.run([sys.executable,"-c",child,str(tmp_path),phase],cwd=REPO,
                           capture_output=True,text=True,timeout=20)
    assert process.returncode == -signal.SIGKILL, process.stderr
    return process


def test_completed_tool_receipt_replays_after_real_sigkill_without_side_effect(tmp_path):
    killed_local_process(tmp_path,"complete")
    w=writer(tmp_path)
    request={"operation":"append","path":str(tmp_path/"effects.txt")}
    replay=w.begin_operation("r:0:execute:tool:1","worker",request)
    if replay is None:  # A replay bug would cause the physical effect twice.
        subprocess.run([sys.executable,"-c","from pathlib import Path; import sys; Path(sys.argv[1]).open('a').write('two')",str(tmp_path/"effects.txt")],check=True)
    assert replay["result"]=={"written":True}
    assert (tmp_path/"effects.txt").read_text()=="one\n"
    assert w.spent==[1,0]
    assert w.get_checkpoint(0,"worker:1")["turn"]==1
    assert resume_plan(w)["unsettled_rounds"]==[0]
    w.close()


def test_durable_response_spool_recovers_crash_before_sqlite_debit(tmp_path):
    killed_local_process(tmp_path,"spool")
    # Confirm the child died before finish_operation's SQLite debit.
    db=sqlite3.connect(tmp_path/"run/ledger.sqlite3")
    assert db.execute("SELECT spent FROM runs WHERE id='r'").fetchone()[0]=="[0,0]"
    db.close()
    w=writer(tmp_path)
    assert w.spent==[1,0] and w.operation("r:0:execute:tool:1")["state"]=="complete"
    w.close()
    w=writer(tmp_path)
    assert w.spent==[1,0] and (tmp_path/"effects.txt").read_text()=="one\n"
    w.close()


def test_crash_after_reconciliation_debit_before_status_reopen_is_recoverable(tmp_path):
    child=r'''
import os,signal,sys
from pathlib import Path
from corva.writer import Writer
root=Path(sys.argv[1]);w=Writer(root/'run','r',{'contract':'v1'},[10,100])
w.begin_operation('call','evidence',{'request':1})
w.mark_unknown('call','original response later recovered')
w.finalize({'status':'audit_incomplete','result':None})
def crash():os.kill(os.getpid(),signal.SIGKILL)
w._clear_reconciled_status=crash
w.finish_operation('call',{'request_id':'call','role':'evidence','cost':[0,7],'output_text':'original'})
'''
    result=subprocess.run([sys.executable,"-c",child,str(tmp_path)],cwd=REPO,
                          capture_output=True,text=True,timeout=20)
    assert result.returncode==-signal.SIGKILL,result.stderr
    w=writer(tmp_path)
    assert w.spent==[0,7] and w.finalized() is None
    w.assert_reconciled()
    assert w.begin_operation('call','evidence',{'request':1})['output_text']=='original'
    w.close()


def test_pending_local_effect_settles_interrupted_attempt_and_never_refunds_ticket(tmp_path):
    killed_local_process(tmp_path,"interrupted")
    w=writer(tmp_path)
    with pytest.raises(AuditIncomplete): w.assert_reconciled()
    pids=[int((tmp_path/name).read_text()) for name in ("controller_pid.txt","child_pid.txt")]
    receipt=settle_local_interruption(w,"r:0:execute:tool:1",process_ids=pids,reason="Both owned processes terminated")
    assert receipt["result"]["effects"]=="unknown" and w.spent==[1,0]
    e={"run_id":"r","round":0,"episode_id":"r:0","evidence":None,"candidates":[],"decision":None,
       "views":{"action":{"candidates":[],"execution":None,"checks":{"OutOK":None}}}}
    settled=settle_interrupted_dispatch(w,0,e,stage_start=[0,0],reason="Interrupted after a real file write")
    assert settled["execution"]["status"]=="interrupted"
    assert settled["execution"]["cost"]==[1,0]
    assert settled["checks"]["PathOK"] is None and w.best_accepted() is None
    assert settled["views"]["action"]["execution"]["status"]=="interrupted"
    assert settled["views"]["action"]["checks"]==settled["checks"]
    assert w.ledger()["spent_recovery"]==["key"]
    assert settle_interrupted_dispatch(w,0,e,stage_start=[0,0],reason="same attempt")==settled
    assert len(w.records())==1 and w.spent==[1,0]
    w.close()


def test_live_process_cannot_be_declared_interrupted(tmp_path):
    w=writer(tmp_path); w.begin_operation("tool","worker",{"operation":"read"})
    child=subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"])
    try:
        with pytest.raises(AuditIncomplete,match="alive"):
            settle_local_interruption(w,"tool",process_ids=[child.pid],reason="not actually stopped")
        assert w.spent==[0,0]
    finally:
        child.kill(); child.wait(); w.close()


def test_unrelated_dead_pid_does_not_attest_original_operation(tmp_path):
    killed_local_process(tmp_path,"interrupted")
    w=writer(tmp_path)
    unrelated=subprocess.Popen([sys.executable,"-c","pass"])
    unrelated.wait(timeout=10)
    with pytest.raises(AuditIncomplete,match="omit the bound"):
        settle_local_interruption(w,"r:0:execute:tool:1",process_ids=[unrelated.pid],reason="Unrelated process")
    assert w.spent==[0,0] and w.ledger()["spent_recovery"]==["key"]
    w.close()


def dead_docker_owner(tmp_path):
    """Create a real dead owner; Docker responses below are explicit fixtures."""
    manifest={"sandbox":{"image":"sha256:"+"a"*64}}
    child=r'''
import json,os,signal,sys
from pathlib import Path
from corva.writer import Writer
from corva.usage import sha256
root=Path(sys.argv[1]);manifest=json.loads(sys.argv[2])
w=Writer(root/'run','r',manifest,[10,100])
operation='r:0:execute:tool:1'
w.begin_operation(operation,'worker',{'tool':'run_python','arguments':{'path':'a.py','args':[]}})
name='corva-'+sha256(operation)[:20]
directory=w.root/'tool-processes';directory.mkdir()
launch={'operation_id':operation,'container_name':name,'controller_pid':os.getpid(),
        'runtime_image':manifest['sandbox']['image'],'code_hash':'b'*64,'started_at':1}
(directory/(name+'.launch.json')).write_text(json.dumps(launch))
(root/'controller_pid.txt').write_text(str(os.getpid()))
os.kill(os.getpid(),signal.SIGKILL)
'''
    result=subprocess.run([sys.executable,"-c",child,str(tmp_path),json.dumps(manifest)],cwd=REPO,
                          capture_output=True,text=True,timeout=20)
    assert result.returncode==-signal.SIGKILL,result.stderr
    return writer(tmp_path,manifest)


def docker_inspection_fixture(tmp_path,monkeypatch,state):
    # This executable simulates daemon responses to test request-bound recovery.
    # It does not constitute evidence of a real Docker workload.
    directory=tmp_path/"fixture-bin";directory.mkdir()
    (tmp_path/"docker-state").write_text(state)
    script=directory/"docker"
    script.write_text("#!"+sys.executable+"\n"+f'''import json,sys
from pathlib import Path
root=Path({str(tmp_path)!r})
with (root/'docker-calls.jsonl').open('a') as f:f.write(json.dumps(sys.argv[1:])+'\\n')
state=(root/'docker-state').read_text()
if sys.argv[1:3]==['rm','-f']:
    (root/'docker-state').write_text('absent');sys.exit(0)
if state=='unreachable':
    sys.stderr.write('Cannot connect to the Docker daemon');sys.exit(1)
if state=='absent':
    sys.stderr.write('Error: No such object: '+sys.argv[-1]);sys.exit(1)
print(json.dumps([{{'Id':'fixture-container','State':{{'Running':state=='running','Restarting':False,'ExitCode':137}}}}]))
''')
    script.chmod(0o755)
    monkeypatch.setenv("PATH",str(directory)+os.pathsep+os.environ["PATH"])


def test_docker_interruption_checks_live_state_then_cleans_only_bound_container(tmp_path,monkeypatch):
    w=dead_docker_owner(tmp_path)
    docker_inspection_fixture(tmp_path,monkeypatch,"running")
    operation="r:0:execute:tool:1"
    owner=int((tmp_path/"controller_pid.txt").read_text())
    with pytest.raises(AuditIncomplete,match="still active"):
        settle_local_interruption(w,operation,process_ids=[owner],reason="Owner killed")
    assert w.spent==[0,0]
    receipt=cleanup_interrupted_tool(w,operation,reason="Stop bound workload after SIGKILL")
    assert receipt["interruption_evidence"]["docker"]["inspection"]["state"]=="absent"
    assert w.spent==[1,0]
    calls=[json.loads(line) for line in (tmp_path/"docker-calls.jsonl").read_text().splitlines()]
    name="corva-"+sha256(operation)[:20]
    assert ["rm","-f",name] in calls and all(call[-1]==name for call in calls)
    assert cleanup_interrupted_tool(w,operation,reason="idempotent")==receipt
    assert w.spent==[1,0]
    w.close()


@pytest.mark.parametrize("field",["operation_id","container_name","controller_pid","runtime_image"])
def test_docker_launch_must_bind_original_operation_owner_and_frozen_image(tmp_path,monkeypatch,field):
    w=dead_docker_owner(tmp_path)
    docker_inspection_fixture(tmp_path,monkeypatch,"absent")
    path=next((w.root/"tool-processes").glob("*.launch.json"))
    launch=json.loads(path.read_text());launch[field]="unrelated"
    path.write_text(json.dumps(launch))
    with pytest.raises(AuditIncomplete):
        cleanup_interrupted_tool(w,"r:0:execute:tool:1",reason="Invalid launch receipt")
    assert w.spent==[0,0] and not (tmp_path/"docker-calls.jsonl").exists()
    w.close()


def test_docker_daemon_failure_is_not_proof_container_stopped(tmp_path,monkeypatch):
    w=dead_docker_owner(tmp_path)
    docker_inspection_fixture(tmp_path,monkeypatch,"unreachable")
    owner=int((tmp_path/"controller_pid.txt").read_text())
    with pytest.raises(AuditIncomplete,match="termination is unknown"):
        settle_local_interruption(w,"r:0:execute:tool:1",process_ids=[owner],reason="Daemon unavailable")
    assert w.spent==[0,0]
    w.close()


def test_absent_container_cannot_settle_while_detached_dispatcher_is_alive(tmp_path,monkeypatch):
    """Real detached process race; Docker absence is an explicit fixture only."""
    from corva.supervisor import durable_paths,read_durable_result
    operation="r:0:execute:tool:1"
    manifest={"sandbox":{"image":"sha256:"+"a"*64}}
    child=r'''
import json,os,sys,time
from pathlib import Path
from corva.writer import Writer
from corva.resources import ResourceLimits,atomic_json
from corva.supervisor import run_durable_limited
from corva.usage import sha256
root=Path(sys.argv[1]);manifest=json.loads(sys.argv[2])
w=Writer(root/'run','r',manifest,[10,100])
operation='r:0:execute:tool:1'
request={'tool':'run_python','arguments':{'path':'delayed.py','args':[]}}
w.begin_operation(operation,'worker',request)
name='corva-'+sha256(operation)[:20]
directory=w.root/'tool-processes';directory.mkdir()
atomic_json(directory/(name+'.launch.json'),{'operation_id':operation,'container_name':name,
 'controller_pid':os.getpid(),'runtime_image':manifest['sandbox']['image'],'code_hash':'b'*64})
program="from pathlib import Path;import sys,time;root=Path(sys.argv[1]);(root/'child-ready').write_text('ready')\nwhile not (root/'release-child').exists(): time.sleep(.01)\n(root/'actual-effect').write_text('one')"
run_durable_limited([sys.executable,'-c',program,str(root)],limits=ResourceLimits(10),
 receipt_directory=directory,operation_id=operation,request_hash=sha256(request),
 recovery={'kind':'tool_result','result_metadata':{'backend':'explicit-test-fixed-program'}},trusted_fixed_program=True)
'''
    controller=subprocess.Popen([sys.executable,"-c",child,str(tmp_path),json.dumps(manifest)],
        cwd=REPO,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    w=None
    try:
        deadline=time.monotonic()+10
        while not (tmp_path/"child-ready").exists() and time.monotonic()<deadline:
            if controller.poll() is not None: raise AssertionError(controller.stderr.read().decode())
            time.sleep(.01)
        assert (tmp_path/"child-ready").exists()
        controller.kill();controller.wait(timeout=3)
        w=writer(tmp_path,manifest)
        docker_inspection_fixture(tmp_path,monkeypatch,"absent")
        with pytest.raises(AuditIncomplete,match="supervisor.*still alive"):
            cleanup_interrupted_tool(w,operation,reason="Container is not created yet")
        with pytest.raises(AuditIncomplete,match="supervisor.*still alive"):
            settle_local_interruption(w,operation,process_ids=[controller.pid],reason="Owner is dead")
        assert w.spent==[0,0] and w.operation(operation)["state"]=="pending"
        assert not (tmp_path/"docker-calls.jsonl").exists() and not (tmp_path/"actual-effect").exists()
        # The still-running dispatcher really can perform a later effect. Only
        # its original completion receipt may resolve this pending operation.
        (tmp_path/"release-child").write_text("release")
        paths=durable_paths(w.root/"tool-processes",operation)
        deadline=time.monotonic()+10
        while not paths["result"].exists() and time.monotonic()<deadline: time.sleep(.02)
        receipt=read_durable_result(w.root/"tool-processes",operation)
        assert receipt["status"]=="completed" and (tmp_path/"actual-effect").read_text()=="one"
        assert recover_supervised_operations(w)["recovered"]==[operation]
        assert w.spent==[1,0]
    finally:
        (tmp_path/"release-child").write_text("release")
        if controller.poll() is None:
            controller.kill();controller.wait(timeout=3)
        controller.stderr.close()
        if w is not None: w.close()


def original_response():
    request={"messages":[{"role":"user","content":"receipt fixture"}],"limit":16}
    body={"messages":request["messages"],"max_completion_tokens":16,"model":"test-model", "temperature":0.2,"top_p":0.95}
    payload={"id":"fixture-provider-response","usage":{"prompt_tokens":10,"completion_tokens":7},
             "choices":[{"message":{"content":"original output"}}]}
    raw=json.dumps(payload)
    receipt={"request_id":"r:0:evidence","role":"evidence","request_body":body,"request_hash":sha256(body),
             "raw_response_utf8":raw,"response_hash":hashlib.sha256(raw.encode()).hexdigest(),
             "provider_response_id":payload["id"],"usage":payload["usage"],"input_tokens":10,
             "output_tokens":7,"cost":[0,7],"output_text":"original output"}
    envelope={"run_id":"r","operation_id":"r:0:evidence","ledger_request_hash":sha256(request),
              "receipt":receipt,"receipt_hash":sha256(receipt),"evidence":{"kind":"unit-test original-response fixture"}}
    return request,receipt,envelope


def test_unknown_remote_receipt_requires_identity_bound_reconciliation(tmp_path):
    request,receipt,envelope=original_response()
    manifest={"provider":{"model":"test-model","temperature":0.2,"top_p":0.95}}
    w=writer(tmp_path,manifest); w.begin_operation("r:0:evidence","evidence",request)
    w.mark_unknown("r:0:evidence","transport interrupted")
    w.finalize({"status":"audit_incomplete","result":None})
    w.close(); w=writer(tmp_path,manifest)
    with pytest.raises(AuditIncomplete): w.begin_operation("r:0:evidence","evidence",request)
    with pytest.raises(AuditIncomplete,match="Remote"):
        settle_local_interruption(w,"r:0:evidence",process_ids=[12345],reason="cannot infer remote zero cost")
    assert w.spent==[0,0]
    reconcile_operation(w,envelope)
    assert w.spent==[0,7] and w.finalized() is None
    assert w.begin_operation("r:0:evidence","evidence",request)["output_text"]=="original output"
    reconcile_operation(w,envelope)
    assert w.spent==[0,7]
    assert w.db.execute("SELECT COUNT(*) FROM recovery_events WHERE kind='receipt_reconciliation'").fetchone()[0]==1
    w.close()


def local_original_response():
    request,receipt,envelope=original_response()
    body=receipt["request_body"]
    body.update(temperature=0.0,top_p=1.0,seed=0)
    files=[{"file":"model.safetensors","bytes":8,"sha256":hashlib.sha256(b"fixture!").hexdigest()}]
    payload={"text":"local fixture","usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5},
             "generated_token_ids":[3,4,5],"finish_reason":"stop"}
    raw=json_bytes(payload).decode()
    receipt.pop("provider_response_id")
    receipt.update(provider="local-mlx",execution_backend="mlx",run_origin="local_generation",
                   request_hash=sha256(body),raw_response_utf8=raw,response_hash=hashlib.sha256(raw.encode()).hexdigest(),
                   prompt_token_ids=[1,2],generated_token_ids=[3,4,5],usage=payload["usage"],input_tokens=2,
                   output_tokens=3,cost=[0,3],output_text=payload["text"],finish_reason="stop",model_files=files,
                   decoding={k:body[k] for k in ("temperature","top_p","seed","max_completion_tokens")})
    envelope["receipt_hash"]=sha256(receipt)
    manifest={"provider":{"kind":"mlx_local","model":"test-model","temperature":0.0,"top_p":1.0,"seed":0,"model_files":copy.deepcopy(files)}}
    return request,receipt,envelope,manifest


def test_original_local_receipt_keeps_exact_tokens_model_hashes_and_cost(tmp_path):
    request,receipt,envelope,manifest=local_original_response()
    w=writer(tmp_path,manifest);w.begin_operation("r:0:evidence","evidence",request)
    w.mark_unknown("r:0:evidence","controller killed")
    reconcile_operation(w,envelope)
    assert w.spent==[0,3]
    assert w.begin_operation("r:0:evidence","evidence",request)["generated_token_ids"]==[3,4,5]
    w.close()


def test_local_receipt_accepts_frozen_snapshot_digest_instead_of_repeated_files(tmp_path):
    request,receipt,envelope,manifest=local_original_response()
    files=manifest["provider"].pop("model_files")
    manifest["provider"]["model_snapshot_hash"]=sha256(files)
    receipt["model_snapshot_hash"]=sha256(files)
    envelope["receipt_hash"]=sha256(receipt)
    w=writer(tmp_path,manifest);w.begin_operation("r:0:evidence","evidence",request)
    reconcile_operation(w,envelope)
    assert w.spent==[0,3]
    w.close()


def local_structured_response(text="  {\"ok\": true}\n"):
    request,receipt,envelope,manifest=local_original_response()
    body=receipt["request_body"]
    body.update(stop_after_json=True,stopping_rule="whole_emitted_text_is_single_json_object_or_array")
    manifest["provider"]["stop_after_json"]=True
    payload=json.loads(receipt["raw_response_utf8"])
    payload.update(text=text,finish_reason="structured_json")
    raw=json_bytes(payload).decode()
    receipt.update(request_hash=sha256(body),raw_response_utf8=raw,response_hash=hashlib.sha256(raw.encode()).hexdigest(),
                   output_text=text,finish_reason="structured_json",output_postprocessing="none",
                   decoding={k:body[k] for k in ("temperature","top_p","seed","max_completion_tokens","stop_after_json","stopping_rule")})
    envelope["receipt_hash"]=sha256(receipt)
    return request,receipt,envelope,manifest


def test_structured_local_stopping_preserves_original_text_tokens_and_usage(tmp_path):
    request,receipt,envelope,manifest=local_structured_response()
    w=writer(tmp_path,manifest);w.begin_operation("r:0:evidence","evidence",request)
    reconcile_operation(w,envelope)
    original=w.operation("r:0:evidence")["receipt"]
    assert original["output_text"]=='  {"ok": true}\n'
    assert original["generated_token_ids"]==[3,4,5] and w.spent==[0,3]
    w.close()


@pytest.mark.parametrize("mutation",["frozen_flag","missing_flag","numeric_flag","rule","decoding","processed"])
def test_local_stopping_receipt_must_match_frozen_boundary(tmp_path,mutation):
    request,receipt,envelope,manifest=local_structured_response()
    body=receipt["request_body"]
    if mutation=="frozen_flag":manifest["provider"]["stop_after_json"]=False
    elif mutation=="missing_flag":body.pop("stop_after_json")
    elif mutation=="numeric_flag":body["stop_after_json"]=1
    elif mutation=="rule":body["stopping_rule"]="trim_at_first_object"
    elif mutation=="decoding":receipt["decoding"]["stop_after_json"]=False
    elif mutation=="processed":receipt["output_postprocessing"]="trimmed"
    receipt["request_hash"]=sha256(body);envelope["receipt_hash"]=sha256(receipt)
    w=writer(tmp_path,manifest);w.begin_operation("r:0:evidence","evidence",request)
    with pytest.raises(ValueError):reconcile_operation(w,envelope)
    assert w.spent==[0,0]
    w.close()


@pytest.mark.parametrize("text",['{} {}','```json\n{}\n```','{"n":NaN}','true'])
def test_structured_stop_cannot_hide_extra_text_fences_or_invalid_json(tmp_path,text):
    request,receipt,envelope,manifest=local_structured_response(text)
    w=writer(tmp_path,manifest);w.begin_operation("r:0:evidence","evidence",request)
    with pytest.raises(ValueError,match="Structured stopping"):reconcile_operation(w,envelope)
    assert w.spent==[0,0]
    w.close()


@pytest.mark.parametrize("mutation",["generated_ids","prompt_ids","model_hash","provider_kind","decoding","backend","origin"])
def test_local_reconciliation_rejects_inconsistent_original_evidence(tmp_path,mutation):
    request,receipt,envelope,manifest=local_original_response()
    if mutation=="generated_ids":receipt["generated_token_ids"]=[3,4,6]
    elif mutation=="prompt_ids":receipt["prompt_token_ids"]=[1]
    elif mutation=="model_hash":receipt["model_files"][0]["sha256"]="f"*64
    elif mutation=="provider_kind":manifest["provider"]["kind"]="remote"
    elif mutation=="backend":receipt["execution_backend"]="remote"
    elif mutation=="origin":receipt["run_origin"]="imported"
    elif mutation=="decoding":receipt["decoding"]["seed"]=4
    envelope["receipt_hash"]=sha256(receipt)
    w=writer(tmp_path,manifest);w.begin_operation("r:0:evidence","evidence",request)
    with pytest.raises(ValueError):reconcile_operation(w,envelope)
    assert w.spent==[0,0]
    w.close()


@pytest.mark.parametrize("mutation", ["request_hash","raw_response","usage","role","output_text","body"])
def test_reconciliation_rejects_mismatched_or_fabricated_receipt_fields(tmp_path,mutation):
    request,receipt,envelope=original_response()
    w=writer(tmp_path); w.begin_operation("r:0:evidence","evidence",request)
    if mutation=="request_hash": envelope["ledger_request_hash"]="bad"
    elif mutation=="raw_response": receipt["raw_response_utf8"]="{}"
    elif mutation=="usage": receipt["cost"]=[0,0]
    elif mutation=="role": receipt["role"]="worker"
    elif mutation=="output_text": receipt["output_text"]="different output"
    elif mutation=="body": receipt["request_body"]["max_completion_tokens"]=100
    envelope["receipt_hash"]=sha256(receipt)
    with pytest.raises(ValueError): reconcile_operation(w,envelope)
    assert w.spent==[0,0] and w.operation("r:0:evidence")["state"]=="pending"
    w.close()


def test_checkpoint_conflict_and_operation_request_drift_fail_closed(tmp_path):
    w=writer(tmp_path)
    state={"messages":[{"role":"system","content":"fixed"}],"allowance":[2,30]}
    w.checkpoint(0,"worker:0",state)
    assert w.checkpoint(0,"worker:0",state)==state
    with pytest.raises(ValueError,match="Conflicting"): w.checkpoint(0,"worker:0",{**state,"allowance":[2,31]})
    w.begin_operation("call","worker",{"same":1}); w.finish_operation("call",{"cost":[0,7]})
    with pytest.raises(ValueError,match="Conflicting"): w.begin_operation("call","worker",{"same":2})
    assert w.spent==[0,7]
    w.close()


def test_dispatch_replay_keeps_original_allowance_after_partial_spend(tmp_path):
    w=writer(tmp_path); c={"_key":"k","_revision":"h"}
    attempt=w.reserve_dispatch(0,c,"correction",[10,100])
    w.begin_operation(attempt+":generation:1","worker",{"messages":[],"limit":80})
    w.finish_operation(attempt+":generation:1",{"cost":[0,80]})
    assert w.reserve_dispatch(0,c,"correction",[10,100])==attempt
    assert w.spent==[0,80] and w.ledger()["spent_recovery"]==["k"]
    w.close()


def test_existing_ledger_migrates_additively_without_changing_spent(tmp_path):
    w=writer(tmp_path); w.begin_operation("call","evidence",{})
    w.finish_operation("call",{"cost":[0,9]}); w.close()
    db=sqlite3.connect(tmp_path/"run/ledger.sqlite3")
    db.executescript("DROP TABLE checkpoints; DROP TABLE recovery_events; DROP TABLE recovery_metadata;")
    db.close()
    w=writer(tmp_path)
    assert w.spent==[0,9] and w.operation("call")["receipt"]=={"cost":[0,9]}
    w.checkpoint(0,"migrated",{"ok":True})
    assert w.get_checkpoint(0,"migrated")=={"ok":True}
    w.close()


def test_legacy_uncharged_overrun_migrates_actual_debit_exactly_once(tmp_path):
    w=writer(tmp_path);w.begin_operation("ordinary","evidence",{})
    w.finish_operation("ordinary",{"cost":[0,9]})
    w.begin_operation("overrun","worker",{})
    with pytest.raises(AuditIncomplete):w.finish_operation("overrun",{"cost":[0,101]})
    w.close()
    # Construct the exact previous schema semantics: the ordinary call was
    # debited, the overrun receipt was retained but not added to runs.spent.
    db=sqlite3.connect(tmp_path/"run/ledger.sqlite3")
    db.execute("DROP TABLE operation_debits")
    db.execute("UPDATE runs SET spent='[0,9]' WHERE id='r'")
    db.execute("UPDATE recovery_metadata SET value='2' WHERE key='schema_version'")
    db.commit();db.close()
    for _ in range(2):
        w=writer(tmp_path)
        assert w.spent==[0,110] and w.balance==[10,-10]
        assert w.db.execute("SELECT COUNT(*) FROM operation_debits").fetchone()[0]==2
        assert w.db.execute("SELECT COUNT(*) FROM recovery_events WHERE kind='legacy_overrun_debit'").fetchone()[0]==1
        with pytest.raises(AuditIncomplete):w.assert_reconciled()
        w.close()


def test_overrun_spool_crash_records_known_debit_once_after_restart(tmp_path):
    child=r'''
import os,signal,sys
from pathlib import Path
from corva.writer import Writer
w=Writer(Path(sys.argv[1])/'run','r',{'contract':'v1'},[10,100])
w.begin_operation('oversize','worker',{})
w.spool_receipt('oversize',{'cost':[0,107]})
os.kill(os.getpid(),signal.SIGKILL)
'''
    process=subprocess.run([sys.executable,"-c",child,str(tmp_path)],cwd=REPO,
                           capture_output=True,text=True,timeout=20)
    assert process.returncode==-signal.SIGKILL,process.stderr
    for _ in range(2):
        w=writer(tmp_path)
        assert w.spent==[0,107] and w.balance==[10,-7]
        assert w.operation("oversize")["state"]=="overrun"
        with pytest.raises(AuditIncomplete):w.begin_operation("another","worker",{})
        w.close()


def supervised_killed_controller(tmp_path,kind="tool_result"):
    child=r'''
import json,sys
from pathlib import Path
from corva.writer import Writer
from corva.usage import sha256
from corva.resources import ResourceLimits
from corva.supervisor import run_durable_limited
root=Path(sys.argv[1]);kind=sys.argv[2]
manifest=json.loads((root/'cli-config.json').read_text()) if (root/'cli-config.json').exists() else {'contract':'v1'}
w=Writer(root/'run','r',manifest,[10,100])
op='r:0:execute:tool:1'
request={'tool':'run_python','arguments':{'path':'fixed.py','args':[]}} if kind=='tool_result' else {'operation':'observe','phase':'after'}
w.begin_operation(op,'worker' if kind=='tool_result' else 'checker',request)
output=w.root/'checker-processes'/'original-output.json';output.parent.mkdir(exist_ok=True)
code="import json,time,sys;from pathlib import Path;time.sleep(.3);Path(sys.argv[1]).open('a').write('once\\n');Path(sys.argv[2]).write_text(json.dumps({'state':{'artifact_valid':True}}))"
metadata={'kind':kind,'result_metadata':{'backend':'trusted_fixed_program','realized_code_hash':'a'*64}}
if kind=='checker':metadata={'kind':'checker','output_file':str(output)}
directory=w.root/('tool-processes' if kind=='tool_result' else 'checker-processes')
run_durable_limited([sys.executable,'-c',code,str(root/'effects.txt'),str(output)],
  limits=ResourceLimits(wall_seconds=5),receipt_directory=directory,operation_id=op,
  request_hash=sha256(request),recovery=metadata,trusted_fixed_program=True)
raise AssertionError('Parent test should kill this controller before completion')
'''
    process=subprocess.Popen([sys.executable,"-c",child,str(tmp_path),kind],cwd=REPO,
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    directory=tmp_path/"run"/("tool-processes" if kind=="tool_result" else "checker-processes")
    stem=sha256("r:0:execute:tool:1")
    launch=directory/(stem+".launch.json")
    end=time.monotonic()+10
    while time.monotonic()<end:
        if launch.exists() and json.loads(launch.read_text()).get("state")=="child_gated":break
        if process.poll() is not None:pytest.fail(process.communicate()[1])
        time.sleep(.01)
    else:
        process.kill();process.wait();pytest.fail("Durable child did not launch")
    process.kill();process.wait(timeout=10)
    result=directory/(stem+".result.json")
    while time.monotonic()<end and not result.exists():time.sleep(.02)
    assert result.exists(),"Detached supervisor failed to save original result"
    assert process.returncode==-signal.SIGKILL
    return result


@pytest.mark.parametrize("kind",["tool_result","checker"])
def test_original_supervised_result_recovers_pending_tool_after_controller_sigkill(tmp_path,kind):
    supervised_killed_controller(tmp_path,kind)
    w=writer(tmp_path)
    result=recover_supervised_operations(w)
    assert result=={"recovered":["r:0:execute:tool:1"],"pending":[]},result
    assert w.spent==[1,0] and (tmp_path/"effects.txt").read_text()=="once\n"
    receipt=w.operation("r:0:execute:tool:1")["receipt"]
    if kind=="checker":assert receipt["result"]["state"]["artifact_valid"] is True
    else:assert receipt["result"]["backend"]=="trusted_fixed_program"
    assert recover_supervised_operations(w)=={"recovered":[],"pending":[]}
    assert w.spent==[1,0]
    w.close()


def test_supervised_checker_changed_output_cannot_be_reconciled(tmp_path):
    supervised_killed_controller(tmp_path,"checker")
    (tmp_path/"run/checker-processes/original-output.json").write_text('{"state":{"artifact_valid":false}}')
    w=writer(tmp_path);result=recover_supervised_operations(w)
    assert result["recovered"]==[] and "changed" in result["pending"][0]["reason"]
    assert w.spent==[0,0]
    w.close()


def test_cli_status_reconciles_completed_original_supervised_result(tmp_path,capsys):
    from corva.cli import main
    config={"contract":"v1","run_id":"r","run_directory":str(tmp_path/"run"),"budget":[10,100]}
    path=tmp_path/"cli-config.json";path.write_text(json.dumps(config))
    supervised_killed_controller(tmp_path)
    main(["recover","--config",str(path)])
    result=json.loads(capsys.readouterr().out)
    assert result["spent"]==[1,0] and result["can_resume_without_reconciliation"] is True
    assert result["supervised_recovery"]["recovered"]==["r:0:execute:tool:1"]


def test_cli_interruption_requires_reason_before_opening_writer(tmp_path):
    from corva.cli import main
    path=tmp_path/"config.json"
    path.write_text(json.dumps({"run_id":"r","run_directory":str(tmp_path/"run"),"budget":[10,100]}))
    with pytest.raises(SystemExit) as error:
        main(["recover","--config",str(path),"--interrupt-tool","r:0:execute:tool:1"])
    assert error.value.code==2 and not (tmp_path/"run/ledger.sqlite3").exists()


def test_recovered_checker_timeout_replays_as_budget_exhausted(tmp_path):
    from corva.executor import Meter
    from corva.usage import BudgetExhausted
    path=supervised_killed_controller(tmp_path,"checker")
    result=json.loads(path.read_text());result.update(status="wall_timeout",returncode=-9)
    path.write_text(json.dumps(result))
    w=writer(tmp_path)
    recovered=recover_supervised_operations(w)
    assert recovered["recovered"]==["r:0:execute:tool:1"],recovered
    class Provider:pass
    meter=Meter(w,Provider())
    def no_retry():raise AssertionError("A completed timeout cannot be retried")
    with pytest.raises(BudgetExhausted,match="Checker terminated"):
        meter.tool("checker","r:0:execute:tool:1",{"operation":"observe","phase":"after"},no_retry)
    assert w.spent==[1,0]
    w.close()


@pytest.mark.parametrize("flag",["execution_outcome_unknown","supervision_incomplete"])
def test_unknown_supervised_outcome_never_infers_tool_usage(tmp_path,flag):
    path=supervised_killed_controller(tmp_path)
    record=json.loads(path.read_text());record[flag]=True;path.write_text(json.dumps(record))
    w=writer(tmp_path);result=recover_supervised_operations(w)
    assert result["recovered"]==[] and "unknown" in result["pending"][0]["reason"]
    assert w.spent==[0,0]
    w.close()


def test_supervised_original_model_output_reconciles_exact_fixture_tokens(tmp_path):
    # The subprocess and crash are real; these model tokens are explicit test
    # fixtures.
    request,receipt,envelope,manifest=local_original_response()
    (tmp_path/"fixture.json").write_text(json.dumps({"manifest":manifest,"request":request,"receipt":receipt}))
    child=r'''
import json,sys
from pathlib import Path
from corva.writer import Writer
from corva.usage import sha256
from corva.resources import ResourceLimits
from corva.supervisor import run_durable_limited
root=Path(sys.argv[1]);fixture=json.loads((root/'fixture.json').read_text())
w=Writer(root/'run','r',fixture['manifest'],[10,100]);op='r:0:evidence'
w.begin_operation(op,'evidence',fixture['request'])
directory=w.root/'model-processes';directory.mkdir()
input_path=directory/'provider-request.json';output_path=directory/'provider-output.json'
original={'config':fixture['manifest']['provider'],'messages':fixture['request']['messages'],
          'max_output_tokens':fixture['request']['limit'],'request_id':op,'role':'evidence'}
input_path.write_text(json.dumps(original))
payload={'text':fixture['receipt']['output_text'],'receipt':fixture['receipt'],'request_sha256':sha256(original)}
payload_path=directory/'explicit-unit-fixture.json';payload_path.write_text(json.dumps(payload))
code="import time,sys;from pathlib import Path;time.sleep(.3);Path(sys.argv[4]).write_bytes(Path(sys.argv[6]).read_bytes())"
run_durable_limited([sys.executable,'-c',code,'--request',str(input_path),'--output',str(output_path),'--fixture',str(payload_path)],
  limits=ResourceLimits(wall_seconds=5),receipt_directory=directory,operation_id=op,
  request_hash=sha256(fixture['request']),recovery={'kind':'local_generation','output_file':str(output_path)},trusted_fixed_program=True)
'''
    process=subprocess.Popen([sys.executable,"-c",child,str(tmp_path)],cwd=REPO,
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stem=sha256("r:0:evidence");directory=tmp_path/"run/model-processes"
    launch=directory/(stem+".launch.json");end=time.monotonic()+10
    while time.monotonic()<end:
        if launch.exists() and json.loads(launch.read_text()).get("state")=="child_gated":break
        if process.poll() is not None:pytest.fail(process.communicate()[1])
        time.sleep(.01)
    else:
        process.kill();process.wait();pytest.fail("Model fixture did not launch")
    process.kill();process.wait(timeout=10)
    result=directory/(stem+".result.json")
    while time.monotonic()<end and not result.exists():time.sleep(.02)
    assert result.exists()
    w=writer(tmp_path,manifest);recovery=recover_supervised_operations(w)
    assert recovery=={"recovered":["r:0:evidence"],"pending":[]},recovery
    assert w.spent==[0,3] and w.operation("r:0:evidence")["receipt"]["generated_token_ids"]==[3,4,5]
    w.close()
