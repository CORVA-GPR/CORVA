"""Exercise resource limits on fixed programs in local processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from corva.resources import (DeadlineLedger, ResourceBudget, ResourceLimitError,
                             ResourceLimits, UnsupportedLimit)
from corva.supervisor import hard_memory_available, run_limited


def assert_terminated(pid):
    # Verify the specific child, including on hosts with no ps executable.
    import psutil
    try:
        assert psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        pass


def run_code(code, limits, **kwargs):
    return run_limited([sys.executable, "-c", code], limits=limits,
                       trusted_fixed_program=True, **kwargs)


def test_real_success_and_receipt(tmp_path):
    path = tmp_path / "receipt.json"
    result = run_code("print('real child output')", ResourceLimits(5), receipt_path=path)
    assert result["executed"] and result["status"] == "completed"
    assert result["stdout"].strip() == "real child output"
    assert json.loads(path.read_text()) == result
    assert result["security_sandbox"] is False and not result["gpu_utilization_measured"]


def test_durable_supervisor_binds_before_exec_and_reuses_exact_result(tmp_path):
    from corva.supervisor import durable_paths, run_durable_limited
    from corva.usage import sha256
    operation = "test:0:tool:1"
    paths = durable_paths(tmp_path, operation)
    counter = tmp_path / "calls"
    code = ("import json,os;from pathlib import Path;"
            f"launch=json.loads(Path({str(paths['launch'])!r}).read_text());"
            "assert launch['child_identity']['pid']==os.getpid();"
            "assert launch['process_group']==os.getpgrp();"
            f"p=Path({str(counter)!r});p.write_text(p.read_text()+'x' if p.exists() else 'x');"
            "print('gated success')")
    argv = [sys.executable, "-c", code]
    args = dict(limits=ResourceLimits(5), receipt_directory=tmp_path, operation_id=operation,
                request_hash="ledger-hash", recovery={"kind": "tool_result"}, trusted_fixed_program=True)
    first = run_durable_limited(argv, **args)
    second = run_durable_limited(argv, **args)
    assert first == second and counter.read_text() == "x"
    assert first["status"] == "completed" and first["stdout"].strip() == "gated success"
    launch = json.loads(paths["launch"].read_text())
    assert first["launch_hash"] == sha256(launch)
    assert launch["controller_identity"]["pid"] == os.getpid()
    assert launch["supervisor_identity"]["pid"] not in (os.getpid(), first["pid"])
    assert launch["state"] == "child_gated"
    assert paths["request"].stat().st_mode & 0o777 == 0o600


def test_durable_supervisor_survives_controller_sigkill_and_keeps_deadline(tmp_path):
    import signal
    from corva.supervisor import durable_paths, read_durable_result
    operation = "killed-controller:0:tool"
    paths = durable_paths(tmp_path, operation)
    late = tmp_path / "late"
    child = ("import subprocess,sys,time;"
             "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']);"
             "print(p.pid,flush=True);time.sleep(3);"
             f"open({str(late)!r},'w').write('escaped')")
    controller = ("import sys;from corva.resources import ResourceLimits;"
                  "from corva.supervisor import run_durable_limited;"
                  f"run_durable_limited([sys.executable,'-c',{child!r}],limits=ResourceLimits(1.2),"
                  f"receipt_directory={str(tmp_path)!r},operation_id={operation!r},"
                  "request_hash='original-ledger',trusted_fixed_program=True)")
    parent = subprocess.Popen([sys.executable, "-c", controller], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        wait_until = time.monotonic() + 5
        launch = None
        while time.monotonic() < wait_until:
            if paths["launch"].exists():
                launch = json.loads(paths["launch"].read_text())
                if launch.get("child_identity"):
                    break
            if parent.poll() is not None:
                raise AssertionError(parent.stderr.read().decode())
            time.sleep(.01)
        assert launch and launch["child_identity"]
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=2)
        wait_until = time.monotonic() + 5
        while not paths["result"].exists() and time.monotonic() < wait_until:
            time.sleep(.02)
        result = read_durable_result(tmp_path, operation, request_hash="original-ledger")
        assert result["status"] == "wall_timeout" and result["group_kill_sent"]
        assert result["ended_epoch"] <= launch["deadline_epoch"] + 2
        assert not late.exists()
        for pid in result["observed_group_pids"]:
            assert_terminated(pid)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=2)
        parent.stderr.close()


def test_durable_existing_request_is_never_reissued_without_original_result(tmp_path):
    from corva.supervisor import DurableExecutionIncomplete, durable_paths, run_durable_limited
    paths = durable_paths(tmp_path, "done")
    kwargs = dict(limits=ResourceLimits(5), receipt_directory=tmp_path, operation_id="done", trusted_fixed_program=True)
    run_durable_limited([sys.executable, "-c", "print('once')"], **kwargs)
    paths["result"].unlink()
    with pytest.raises(DurableExecutionIncomplete, match="exited without a complete receipt"):
        run_durable_limited([sys.executable, "-c", "print('once')"], **kwargs)
    with pytest.raises(DurableExecutionIncomplete, match="differs"):
        run_durable_limited([sys.executable, "-c", "print('another')"], **kwargs)


def test_durable_expired_deadline_never_runs_program(tmp_path):
    from corva.supervisor import durable_paths, run_durable_limited
    target = tmp_path / "should_not_exist"
    result = run_durable_limited([sys.executable, "-c", f"open({str(target)!r},'w').write('bad')"],
        limits=ResourceLimits(1), deadline_epoch=time.time()-1, receipt_directory=tmp_path,
        operation_id="expired", trusted_fixed_program=True)
    assert result["status"] == "deadline_exhausted" and result["executed"] is False
    assert not target.exists()
    launch = json.loads(durable_paths(tmp_path, "expired")["launch"].read_text())
    assert launch["child_identity"] is None and launch["process_group"] is None


def test_durable_output_file_bytes_are_bound_for_recovery(tmp_path):
    import hashlib
    from corva.supervisor import run_durable_limited
    output = tmp_path / "provider-output.json"
    result = run_durable_limited([sys.executable, "-c", f"open({str(output)!r},'w').write('original bytes')"],
        limits=ResourceLimits(3), receipt_directory=tmp_path, operation_id="model-request",
        request_hash="meter-request-hash", recovery={"kind": "local_generation", "output_file": str(output)},
        trusted_fixed_program=True)
    assert result["output_file_exists"] and result["output_file_bytes"] == len(b"original bytes")
    assert result["output_file_sha256"] == hashlib.sha256(b"original bytes").hexdigest()
    output.write_text("changed bytes")
    # The original receipt never silently follows later mutations; the recovery
    # adapter must compare the current output to this immutable observed hash.
    assert result["output_file_sha256"] != hashlib.sha256(output.read_bytes()).hexdigest()


def test_durable_cleanup_rejects_unbound_or_arbitrary_commands(tmp_path):
    from corva.supervisor import run_durable_limited
    for command in (["sh", "-c", "echo anything"], ["docker", "rm", "-f", "corva-"+"0"*20],
                    ["docker", "rm", "-f", "unrelated-user-container"]):
        with pytest.raises(ValueError, match="operation-bound"):
            run_durable_limited([sys.executable, "-c", "pass"], limits=ResourceLimits(1),
                receipt_directory=tmp_path, operation_id="bound", recovery={"cleanup_argv": command},
                trusted_fixed_program=True)


def test_docker_cleanup_inspection_does_not_confuse_daemon_failure_with_absence():
    # Receipt-parser test only: no Docker daemon was executed on this host.
    from corva.supervisor import _container_is_stopped
    assert _container_is_stopped({"status": "program_failed", "returncode": 1,
                                  "stderr": "Error: No such object: corva-bound"})
    assert not _container_is_stopped({"status": "program_failed", "returncode": 1,
                                     "stderr": "Cannot connect to the Docker daemon"})
    assert not _container_is_stopped({"status": "wall_timeout", "returncode": -9})
    assert not _container_is_stopped({"status": "completed", "returncode": 0,
                                     "stdout": '[{"State":{"Running":true,"Restarting":false}}]'})
    assert _container_is_stopped({"status": "completed", "returncode": 0,
                                 "stdout": '[{"State":{"Running":false,"Restarting":false}}]'})


def test_durable_changed_request_record_rejected_without_execution(tmp_path):
    from corva.supervisor import DurableExecutionIncomplete, durable_paths, read_durable_result, run_durable_limited
    operation = "immutable-request"
    run_durable_limited([sys.executable, "-c", "pass"], limits=ResourceLimits(2),
        receipt_directory=tmp_path, operation_id=operation, trusted_fixed_program=True)
    paths = durable_paths(tmp_path, operation)
    request = json.loads(paths["request"].read_text())
    request["deadline_epoch"] += 100
    paths["request"].write_text(json.dumps(request))
    with pytest.raises(DurableExecutionIncomplete, match="request record differs"):
        read_durable_result(tmp_path, operation)


def test_trust_is_explicit_and_hard_memory_fails_closed_when_unsupported():
    with pytest.raises(ValueError):
        run_limited([sys.executable, "-c", "pass"], limits=ResourceLimits(1))
    if not hard_memory_available():
        with pytest.raises(UnsupportedLimit):
            run_code("pass", ResourceLimits(1, memory_bytes=64_000_000))


def test_real_wall_timeout_kills_nested_child_group():
    code = "import subprocess,sys,time\np=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)'])\nprint(p.pid,flush=True)\ntime.sleep(20)"
    result = run_code(code, ResourceLimits(0.5))
    assert result["status"] == "wall_timeout"
    assert result["elapsed_seconds"] < 2
    child = int(result["stdout"].strip())
    assert_terminated(child)


def test_watchdog_kills_while_monitor_is_delayed(tmp_path, monkeypatch):
    from corva import supervisor
    original = supervisor._group_usage
    def delayed_monitor(group):
        time.sleep(0.5)
        return original(group)
    monkeypatch.setattr(supervisor, "_group_usage", delayed_monitor)
    target = tmp_path / "late_write"
    code = f"import time;time.sleep(.35);open({str(target)!r},'w').write('too late');time.sleep(5)"
    result = run_code(code, ResourceLimits(0.15))
    assert result["status"] == "wall_timeout"
    assert result["watchdog_kill_seconds"] < 0.3
    assert not target.exists()


def test_watchdog_keeps_group_deadline_after_leader_exits_during_monitor_delay(tmp_path, monkeypatch):
    from corva import supervisor
    original = supervisor._group_usage
    def delayed_monitor(group):
        time.sleep(.75)
        return original(group)
    monkeypatch.setattr(supervisor, "_group_usage", delayed_monitor)
    target = tmp_path / "late_orphan_write"
    child = f"import time;time.sleep(.4);open({str(target)!r},'w').write('too late');time.sleep(5)"
    parent = f"import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',{child!r}]);time.sleep(.08)"
    receipt = run_code(parent, ResourceLimits(.2))
    assert receipt["status"] == "wall_timeout"
    assert receipt["watchdog_kill_seconds"] < .35
    assert receipt["group_kill_sent"] and not target.exists()


def test_completed_group_is_not_timed_out_only_because_collection_is_delayed(monkeypatch):
    from corva import supervisor
    original = supervisor._group_usage
    def delayed_monitor(group):
        time.sleep(.5)
        return original(group)
    monkeypatch.setattr(supervisor, "_group_usage", delayed_monitor)
    receipt = run_code("print('done before deadline')", ResourceLimits(.2))
    assert receipt["status"] == "completed" and receipt["returncode"] == 0
    assert receipt["watchdog_kill_seconds"] is None


def test_real_busy_cpu_is_terminated():
    result = run_code("while True: pass", ResourceLimits(5, cpu_seconds=0.15))
    assert result["status"] == "cpu_limit"
    assert result["returncode"] != 0 and result["elapsed_seconds"] < 3


def test_real_memory_child_rss_watchdog():
    code = "import time\nx=[]\nfor i in range(32):\n x.append(bytearray(8*1024*1024)); time.sleep(.02)\ntime.sleep(10)"
    result = run_code(code, ResourceLimits(5, memory_bytes=80*1024*1024, strict_memory=False))
    if hard_memory_available():
        # Linux may stop allocation in the kernel before the RSS watchdog fires.
        assert result["status"] in ("memory_limit", "program_failed")
    else:
        assert result["status"] == "memory_limit"
        assert result["memory_enforcement"] == "sampled_rss_watchdog"
    assert result["returncode"] != 0


def test_real_output_is_bounded_and_process_stopped():
    result = run_code("import os\nwhile True: os.write(1,b'x'*65536)", ResourceLimits(5, output_bytes=1024))
    assert result["status"] == "output_limit"
    assert result["captured_bytes"] == 1024 and result["output_truncated"]
    assert result["output_bytes_seen"] > 1024


def test_real_file_size_limit(tmp_path):
    target = tmp_path / "large.bin"
    result = run_limited(
        [sys.executable, "-c", "import sys\nwith open(sys.argv[1],'wb') as f: f.write(b'x'*100000)", str(target)],
        limits=ResourceLimits(5, file_bytes=4096), trusted_fixed_program=True)
    assert target.stat().st_size <= 4096
    assert result["returncode"] != 0


def test_expired_absolute_deadline_invokes_nothing(tmp_path):
    target = tmp_path / "must_not_exist"
    result = run_code(f"open({str(target)!r},'w').write('bad')", ResourceLimits(10), deadline_epoch=time.time()-1)
    assert not result["executed"] and not target.exists()


def test_gpu_allocation_deadline_is_conservative_not_a_gpu_measurement():
    result = run_code("import time;time.sleep(20)", ResourceLimits(5, gpu_count=2, gpu_allocation_seconds=0.8))
    assert result["status"] == "gpu_allocation_limit"
    assert result["gpu_allocation_seconds"] == pytest.approx(2*result["elapsed_seconds"])
    assert not result["gpu_utilization_measured"]


def test_persisted_launch_and_stage_deadlines_do_not_reset(tmp_path):
    path = tmp_path / "deadline.json"
    first = DeadlineLedger(path, "run", 5)
    original = first.snapshot()["deadline_epoch"]
    stage = first.stage_deadline("s0", 0.1)
    time.sleep(0.15)
    resumed = DeadlineLedger(path, "run", 5)
    assert resumed.snapshot()["deadline_epoch"] == original
    assert resumed.stage_deadline("s0", 0.1) == stage
    assert resumed.remaining_seconds("s0") == 0
    assert resumed.remaining_seconds() > 0
    with pytest.raises(ResourceLimitError):
        resumed.stage_deadline("s0", 10)
    with pytest.raises(ResourceLimitError):
        DeadlineLedger(path, "run", 100)


def test_failed_usage_is_charged_idempotently_and_unknown_blocks(tmp_path):
    ledger = ResourceBudget(tmp_path / "usage.json", {"tool_calls": 5, "input_tokens": 100, "output_tokens": 100})
    request = {"tool_calls": 1, "input_tokens": 40, "output_tokens": 30}
    actual = {"tool_calls": 1, "input_tokens": 35, "output_tokens": 10}
    ledger.admit("failed", request)
    ledger.settle("failed", actual, outcome="tool_error")
    ledger.settle("failed", actual, outcome="tool_error")
    assert ledger.snapshot()["spent"] == actual
    with pytest.raises(ResourceLimitError):
        ledger.admit("failed", request)
    ledger.admit("timeout", request)
    ledger.mark_unknown("timeout", "provider usage not reconciled")
    with pytest.raises(ResourceLimitError):
        ledger.admit("next", request)


def test_real_overrun_retained_without_clamping(tmp_path):
    ledger = ResourceBudget(tmp_path / "usage.json", dict(tool_calls=1, input_tokens=10, output_tokens=10))
    ledger.admit("request", dict(tool_calls=0, input_tokens=5, output_tokens=5))
    with pytest.raises(ResourceLimitError):
        ledger.settle("request", dict(tool_calls=0, input_tokens=5, output_tokens=11), outcome="protocol_error")
    assert ledger.snapshot()["spent"]["output_tokens"] == 11
    assert ledger.snapshot()["status"] == "overrun"
