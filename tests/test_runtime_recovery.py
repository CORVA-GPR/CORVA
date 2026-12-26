"""Cross-process SIGKILL integration tests, with persistent call counters.

Transport responses are deterministic fixtures, not live-model evidence. The
worker executes real subprocess file writes; checks, scoring, budget accounting,
SQLite settlement and receipt replay are the production implementations.
"""
import json
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from test_runtime import config

REPO = Path(__file__).resolve().parents[1]
CHILD = r'''
import json,os,signal,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'tests'))
from test_runtime import ScriptedProvider
from corva.runtime import Controller
from corva.usage import json_bytes
from corva.executor import contained
root=Path(sys.argv[1]); kill_at=sys.argv[2]
configuration=json.loads((root/'config.json').read_text())
truth=json.loads((root/'truth.json').read_text())
def append(path,item):
    with path.open('a') as stream:
        stream.write(json.dumps(item)+'\n');stream.flush();os.fsync(stream.fileno())
class Provider(ScriptedProvider):
    def generate(self,messages,limit,request_id,role):
        append(root/'provider-calls.jsonl',{'request_id':request_id,'role':role})
        if role=='worker':
            # The fixture is stateless with respect to process restarts. A
            # production replay must still avoid invoking it for a completed ID.
            self.worker_turn=int(request_id.rsplit(':',1)[1])-1
        return super().generate(messages,limit,request_id,role)
class Tools:
    def __init__(self,workspace):
        self.workspace=Path(workspace);self.workspace.mkdir(exist_ok=True)
    def invoke(self,tool,args,timeout,evaluate):
        if tool=='write_file':
            path=contained(self.workspace,args['path'])
            append(root/'physical-tool-calls.jsonl',{'path':args['path']})
            program='from pathlib import Path; import sys; p=Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(sys.stdin.read())'
            subprocess.run([sys.executable,'-c',program,str(path)],input=args['content'],text=True,check=True,timeout=timeout)
            return {'path':args['path'],'bytes':len(args['content'].encode())}
        if tool=='evaluate': return evaluate()
        raise AssertionError('Fixture supports no other worker tool')
control=Controller(configuration,Provider(truth),Tools(configuration['workspace']))
def crash():
    (root/'killed-at.txt').write_text(kill_at)
    os.kill(os.getpid(),signal.SIGKILL)
original_finish=control.writer.finish_operation
kill_ids={
 'evidence':'controlled-fixture:0:evidence',
 'action':'controlled-fixture:0:action',
 'worker_generation':'controlled-fixture:0:execute:generation:1',
 'worker_tool':'controlled-fixture:0:execute:tool:1',
 'checker':'controlled-fixture:0:observe:after',
}
def finish(operation_id,receipt):
    original_finish(operation_id,receipt)
    if operation_id==kill_ids.get(kill_at): crash()
control.writer.finish_operation=finish
original_settle=control.writer.settle
def settle(episode,*args,**kwargs):
    original_settle(episode,*args,**kwargs)
    if kill_at=='settled_round' and episode['round']==1: crash()
control.writer.settle=settle
try:
    result=control.run()
    output={'result':result,'spent':control.writer.spent,'balance':control.writer.balance,
            'records':control.writer.records(),'ledger':control.writer.ledger(),
            'profiles':control.writer.profiles()}
    (root/'restarted-output.json').write_text(json.dumps(output))
finally:control.writer.close()
'''


@pytest.mark.parametrize("kill_at", ["evidence", "action", "worker_generation", "worker_tool", "checker", "settled_round"])
def test_cross_process_completed_phase_resumes_without_reissuing_calls(tmp_path,kill_at):
    cfg,truth=config(tmp_path)
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    (tmp_path/"truth.json").write_text(json.dumps(truth))
    first=subprocess.run([sys.executable,"-c",CHILD,str(tmp_path),kill_at],cwd=REPO,
                         capture_output=True,text=True,timeout=20)
    assert first.returncode==-signal.SIGKILL,first.stderr
    assert (tmp_path/"killed-at.txt").read_text()==kill_at
    second=subprocess.run([sys.executable,"-c",CHILD,str(tmp_path),"resume"],cwd=REPO,
                          capture_output=True,text=True,timeout=20)
    assert second.returncode==0,second.stderr
    result=json.loads((tmp_path/"restarted-output.json").read_text())
    assert result["result"]["result"]["validation_score"]==100,result["result"]
    assert result["spent"]==[4,30]
    assert len(result["records"])==2
    assert result["records"][0]["execution"]["status"]=="success"
    assert result["records"][0]["execution"]["cost"]==[2,10]
    assert result["records"][1]["decision"]["decision"]=="Stop"
    assert len(result["profiles"])==1 and len(result["ledger"]["dispatches"])==1
    assert result["ledger"]["spent_recovery"]==[]
    calls=[json.loads(line) for line in (tmp_path/"provider-calls.jsonl").read_text().splitlines()]
    ids=[row["request_id"] for row in calls]
    assert len(ids)==6 and len(set(ids))==6
    physical=[json.loads(line) for line in (tmp_path/"physical-tool-calls.jsonl").read_text().splitlines()]
    assert physical==[{"path":"predictions.json"}]
    # Reopening a fully sealed run also performs no new calls or debit.
    third=subprocess.run([sys.executable,"-c",CHILD,str(tmp_path),"resume"],cwd=REPO,
                         capture_output=True,text=True,timeout=20)
    assert third.returncode==0,third.stderr
    assert len((tmp_path/"provider-calls.jsonl").read_text().splitlines())==6
