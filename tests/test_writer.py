import copy
import os
from pathlib import Path
import signal
import subprocess
import sys
import pytest

from corva.writer import Writer
from corva.usage import AuditIncomplete
from corva.files import file_digest


def writer(tmp_path):
    return Writer(tmp_path/"run","r",{"contract":"v1"},[10,100])


def candidate():
    return {"_key":"key","_revision":"rev","profile":{"profile_id":"p"}}


def test_receipt_debit_once_and_conflicting_replay_rejected(tmp_path):
    w=writer(tmp_path)
    w.begin_operation("r:0:evidence","evidence",{"request":1})
    receipt={"cost":[0,7],"request_id":"r:0:evidence"}
    w.finish_operation("r:0:evidence",receipt)
    w.finish_operation("r:0:evidence",receipt)
    assert w.balance==[10,93]
    with pytest.raises(ValueError,match="Conflicting"):
        w.finish_operation("r:0:evidence",{"cost":[0,8]})
    w.close()


def test_pending_request_blocks_resume_and_unknown_is_not_zero(tmp_path):
    w=writer(tmp_path)
    w.begin_operation("call","worker",{})
    w.close()
    w=writer(tmp_path)
    with pytest.raises(AuditIncomplete): w.assert_reconciled()
    w.mark_unknown("call","transport lost")
    with pytest.raises(AuditIncomplete): w.begin_operation("call2","worker",{})
    w.close()


def test_reserve_not_debit_and_shared_ticket_survives_restart(tmp_path):
    w=writer(tmp_path)
    w.reserve_dispatch(0,candidate(),"retry",[5,50])
    assert w.balance==[10,100]
    assert w.ledger()["spent_recovery"]==["key"]
    w.close()
    w=writer(tmp_path)
    assert w.ledger()["spent_recovery"]==["key"]
    with pytest.raises(Exception): w.reserve_dispatch(1,candidate(),"correction",[5,50])
    assert len(w.ledger()["dispatches"])==1
    w.close()


def test_skipped_execution_cannot_admit_existing_artifact(tmp_path):
    w=writer(tmp_path)
    space=tmp_path/"space"; space.mkdir(); (space/"a.json").write_text("[]")
    package=w.package(space,["a.json"],None,{})
    episode={"round":0,"execution":None,"checks":{"PathOK":True,"SubmitOK":True,"OutOK":True}}
    with pytest.raises(ValueError,match="execution"):
        w.settle(episode,package)
    assert w.best_accepted() is None
    w.close()


def test_partial_artifact_admitted_without_profile_and_immutable_copy(tmp_path):
    w=writer(tmp_path)
    space=tmp_path/"space"; space.mkdir(); (space/"a.json").write_text("[]")
    package=w.package(space,["a.json"],42.0,{"round":0})
    w.reserve_dispatch(0,candidate(),"probe",[5,50])
    e={"round":0,"execution":{"status":"tool_error"},"checks":{"PathOK":True,"SubmitOK":True,"OutOK":False}}
    with pytest.raises(ValueError,match="Promotion"):
        w.settle(e,package,{"profile_id":"p"})
    w.settle(e,package)
    w.settle(e,package)
    (space/"a.json").write_text("[1]")
    assert w.best_accepted()["validation_score"]==42
    assert w.profiles()==[] and len(w.records())==1
    target=w.root/"artifacts"/package["artifact_id"]/"a.json"
    target.chmod(0o644); target.write_text("tampered")
    with pytest.raises(AuditIncomplete,match="corrupt"): w.best_accepted()
    w.close()


def test_best_return_uses_validation_not_latest_and_scored_precedes_unscored(tmp_path):
    w=writer(tmp_path); space=tmp_path/"space"; space.mkdir()
    for i,score in enumerate([75,None,20]):
        (space/"a.json").write_text(str(i))
        p=w.package(space,["a.json"],score,{"round":i})
        w.reserve_dispatch(i,{**candidate(),"_key":str(i)},"probe",[1,10])
        w.settle({"round":i,"execution":{"status":"success"},"checks":{"PathOK":True,"SubmitOK":True,"OutOK":True}},p)
    assert w.best_accepted()["validation_score"]==75
    w.close()


@pytest.mark.parametrize("cost",[[0,101],[11,0],[11,101]])
def test_known_overrun_debits_actual_usage_once_and_blocks_more_work(tmp_path,cost):
    w=writer(tmp_path); w.begin_operation("huge","worker",{})
    with pytest.raises(AuditIncomplete): w.finish_operation("huge",{"cost":cost})
    balance=[10-cost[0],100-cost[1]]
    assert w.spent==cost and w.balance==balance
    with pytest.raises(AuditIncomplete): w.assert_reconciled()
    assert w.db.execute("SELECT state FROM operations WHERE id='huge'").fetchone()[0]=="overrun"
    with pytest.raises(AuditIncomplete): w.finish_operation("huge",{"cost":cost})
    with pytest.raises(AuditIncomplete): w.begin_operation("new-call","worker",{})
    with pytest.raises(ValueError,match="known actual"): w.mark_unknown("huge","must not erase actual usage")
    assert w.spent==cost
    w.close()
    w=writer(tmp_path)
    assert w.spent==cost and w.balance==balance
    with pytest.raises(AuditIncomplete): w.assert_reconciled()
    assert w.db.execute("SELECT COUNT(*) FROM operation_debits WHERE operation_id='huge'").fetchone()[0]==1
    w.close()


def test_one_writer_owns_the_store(tmp_path):
    w=writer(tmp_path)
    with pytest.raises(RuntimeError,match="Another Writer"): writer(tmp_path)
    w.close()


def test_changed_checked_bytes_cannot_enter_package(tmp_path):
    import hashlib
    w=writer(tmp_path); space=tmp_path/"space"; space.mkdir()
    (space/"a").write_text("checked")
    expected=hashlib.sha256(b"checked").hexdigest()
    (space/"a").write_text("changed after check")
    with pytest.raises(AuditIncomplete,match="changed"):
        w.package(space,["a"],1,{},expected_hashes={"a":expected})
    w.close()


def test_known_provider_overrun_keeps_actual_receipt(tmp_path):
    w=writer(tmp_path); w.begin_operation("call","worker",{})
    with pytest.raises(AuditIncomplete):
        w.finish_operation("call",{"cost":[0,30],"output_tokens":30,"protocol_error":"exceeded requested 20"})
    assert w.spent==[0,30]
    assert '"output_tokens":30' in w.db.execute("SELECT receipt FROM operations WHERE id='call'").fetchone()[0]
    w.close()


@pytest.mark.skipif(os.name != "posix", reason="requires process SIGKILL")
def test_package_resumes_after_process_is_killed_during_copy(tmp_path):
    space = tmp_path / "space"
    space.mkdir()
    payload = b"checked artifact bytes\n" * 1000
    (space / "a.bin").write_bytes(payload)
    # Kill a real Writer after it has charged the execution and copied only a
    # prefix. Resume must not redispatch, debit again or publish that prefix.
    script = r'''
import os, signal, sys
from pathlib import Path
from corva.writer import Writer
import corva.writer as module
root = Path(sys.argv[1])
w = Writer(root / "run", "r", {"contract": "v1"}, [10, 100])
w.reserve_dispatch(0, {"_key": "key", "_revision": "rev", "profile": {"profile_id": "p"}}, "probe", [5, 50])
w.begin_operation("execute", "worker", {})
w.finish_operation("execute", {"cost": [1, 5]})
def partial_copy(source, target):
    with open(source, "rb") as src, open(target, "wb") as dst:
        dst.write(src.read(7)); dst.flush(); os.fsync(dst.fileno())
    os.kill(os.getpid(), signal.SIGKILL)
module.shutil.copyfile = partial_copy
w.package(root / "space", ["a.bin"], 42.0, {"round": 0})
'''
    process = subprocess.run([sys.executable, "-c", script, str(tmp_path)],
                             cwd=Path(__file__).resolve().parents[1],
                             capture_output=True, timeout=15)
    assert process.returncode == -signal.SIGKILL, process.stderr.decode()
    w = writer(tmp_path)
    try:
        assert w.spent == [1, 5] and len(w.ledger()["dispatches"]) == 1
        assert w.best_accepted() is None
        package = w.package(space, ["a.bin"], 42.0, {"round": 0})
        target = w.root / "artifacts" / package["artifact_id"] / "a.bin"
        assert target.read_bytes() == payload
        assert file_digest(target) == package["files"]["a.bin"]
        episode = {"round": 0, "execution": {"status": "success"},
                   "checks": {"PathOK": True, "SubmitOK": True, "OutOK": True}}
        w.settle(episode, package)
        w.settle(episode, package)
        assert len(w.records()) == 1 and w.best_accepted() == package
        assert w.spent == [1, 5]
    finally:
        w.close()


def test_failed_copy_does_not_publish_a_corrupt_immutable_file(tmp_path, monkeypatch):
    import corva.writer as module
    w = writer(tmp_path)
    space = tmp_path / "space"
    space.mkdir()
    (space / "a").write_bytes(b"checked")
    copyfile = module.shutil.copyfile
    def altered_copy(source, target):
        Path(target).write_bytes(b"changed during copy")
    monkeypatch.setattr(module.shutil, "copyfile", altered_copy)
    try:
        with pytest.raises(AuditIncomplete, match="integrity"):
            w.package(space, ["a"], 42, {})
        assert not list((w.root / "artifacts").glob("*/a"))
        monkeypatch.setattr(module.shutil, "copyfile", copyfile)
        package = w.package(space, ["a"], 42, {})
        assert (w.root / "artifacts" / package["artifact_id"] / "a").read_bytes() == b"checked"
    finally:
        w.close()
