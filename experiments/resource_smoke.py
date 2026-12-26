"""Exercise process limits using trusted programs that deliberately consume resources."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

REPOSITORY = Path(__file__).resolve().parent.parent
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from corva.recovery import process_identity
from corva.resources import ResourceLimits, atomic_json
from corva.supervisor import (durable_paths, hard_memory_available,
                              read_durable_result, run_durable_limited, run_limited)
from corva.usage import sha256


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_environment():
    # Fixed programs need no model/service credentials; none are inherited.
    return {"PATH": os.defpath, "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def pid_checks(pids):
    rows = []
    for pid in sorted(set(pids)):
        if sys.platform == "darwin":
            # Use the same per-process API as the macOS supervisor.
            import psutil
            try:
                status = psutil.Process(pid).status()
            except psutil.ZombieProcess:
                status = psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                status = None
            rows.append({"pid": pid, "status": status,
                         "terminated_or_zombie": status in (None, psutil.STATUS_ZOMBIE),
                         "checked_epoch": time.time()})
            continue
        check = subprocess.run(["ps", "-p", str(pid), "-o", "stat="],
                               capture_output=True, text=True, timeout=5, check=False)
        state = check.stdout.strip()
        rows.append({"pid": pid, "ps_returncode": check.returncode,
                     "ps_stdout": check.stdout, "ps_stderr": check.stderr,
                     "terminated_or_zombie": not state or state.startswith("Z"),
                     "checked_epoch": time.time()})
    return rows


def preserve_streams(directory, receipt):
    for stream in ("stdout", "stderr"):
        # Programs here emit ASCII; the raw supervised byte hash is also kept
        # in receipt.json. Arbitrary invalid UTF-8 is not re-encoded as evidence.
        value = receipt.get(stream, "")
        (directory / (stream + ".log")).write_text(value, encoding="utf8")


def ordinary_case(root, name, program, limits, expected, monitor_delay=0):
    directory = root / name
    directory.mkdir()
    path = directory / "program.py"
    path.write_text(program)
    request = {"case": name, "purpose": "deliberate resource enforcement test",
               "argv": [sys.executable, "program.py"], "cwd": str(directory),
               "limits": limits.to_dict(), "program_sha256": file_hash(path),
               "deliberate_monitor_delay_seconds": monitor_delay,
               "trusted_fixed_program": True, "run_origin": "resource_smoke",
               "scientific_benchmark": False}
    atomic_json(directory / "request.json", request)
    from corva import supervisor
    original_monitor = supervisor._group_usage
    if monitor_delay:
        def delayed_monitor(group):
            time.sleep(monitor_delay)
            return original_monitor(group)
        supervisor._group_usage = delayed_monitor
    try:
        receipt = run_limited(request["argv"], cwd=directory, env=clean_environment(),
                              limits=limits, receipt_path=directory / "receipt.json",
                              trusted_fixed_program=True)
    finally:
        supervisor._group_usage = original_monitor
    preserve_streams(directory, receipt)
    process_checks = pid_checks(receipt.get("observed_group_pids", [receipt["pid"]]))
    observations = {"status_matches_expected": receipt["status"] in expected,
                    "all_observed_processes_terminated": all(r["terminated_or_zombie"] for r in process_checks),
                    "process_checks": process_checks}
    if name == "success":
        observations["actual_streams_preserved"] = receipt["stdout"].endswith("resource smoke success\n") and receipt["stderr"] == "deliberate stderr\n"
    elif name in ("nested_wall_timeout", "orphan_wall_timeout_delayed_monitor"):
        nested = json.loads(receipt["stdout"].splitlines()[0])
        explicit = pid_checks([nested["parent_pid"], nested["child_pid"]])
        observations.update(nested_process_checks=explicit,
                            nested_child_terminated=all(r["terminated_or_zombie"] for r in explicit),
                            wall_watchdog_fired=receipt["watchdog_kill_seconds"] is not None)
        if name == "orphan_wall_timeout_delayed_monitor":
            observations.update(late_write_absent=not (directory / "late_orphan_write").exists(),
                                kill_before_delayed_collection=receipt["watchdog_kill_seconds"] < .35)
    elif name == "busy_cpu":
        observations["nonzero_exit"] = receipt["returncode"] != 0
    elif name == "memory_rss_watchdog":
        observations.update(strict_memory_requested=False, hard_memory_available=hard_memory_available(),
                            measured_peak_rss_bytes=receipt["peak_group_rss_bytes"],
                            nonzero_exit=receipt["returncode"] != 0)
    elif name == "output_cap":
        observations.update(retained_bytes_within_cap=receipt["captured_bytes"] <= limits.output_bytes,
                            output_limit_observed=receipt["output_truncated"] and receipt["output_bytes_seen"] > limits.output_bytes)
    elif name == "file_size_cap":
        file = directory / "bounded.bin"
        observations.update(output_file_bytes=file.stat().st_size, output_file_sha256=file_hash(file),
                            output_file_within_limit=file.stat().st_size <= limits.file_bytes,
                            nonzero_exit=receipt["returncode"] != 0)
    truth_fields = [k for k, value in observations.items() if type(value) is bool and k not in ("strict_memory_requested", "hard_memory_available")]
    passed = all(observations[k] for k in truth_fields)
    observations["passed"] = passed
    atomic_json(directory / "verification.json", observations)
    return {"case": name, "passed": passed, "status": receipt["status"],
            "receipt": str((directory / "receipt.json").relative_to(root)),
            "receipt_sha256": file_hash(directory / "receipt.json"),
            "elapsed_seconds": receipt["elapsed_seconds"], "limits": limits.to_dict()}


def controller_kill_case(root):
    directory = root / "controller_sigkill"
    directory.mkdir()
    program = directory / "program.py"
    program.write_text("""import json, os, subprocess, sys, time
from pathlib import Path
with Path('execution_count.log').open('a') as handle:
    handle.write('one actual execution\\n'); handle.flush(); os.fsync(handle.fileno())
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
print(json.dumps({'parent_pid': os.getpid(), 'child_pid': child.pid}), flush=True)
time.sleep(4)
Path('late_write_should_not_exist').write_text('deadline escaped')
""")
    operation = "new-resource-smoke:controller-kill:fixed-program"
    limits = ResourceLimits(wall_seconds=1.5, output_bytes=8192)
    args = {"argv": [sys.executable, "program.py"], "cwd": str(directory),
            "limits": limits.to_dict(), "receipt_directory": str(directory / "supervised"),
            "operation_id": operation, "request_hash": sha256({"program": file_hash(program), "limits": limits.to_dict()}),
            "env": clean_environment(), "recovery": {"kind": "resource_smoke", "output_file": str(directory / "execution_count.log")},
            "trusted_fixed_program": True}
    atomic_json(directory / "request.json", args)
    controller = directory / "controller.py"
    controller.write_text("""import json
from pathlib import Path
from corva.supervisor import run_durable_limited
arguments = json.loads(Path('request.json').read_text())
result = run_durable_limited(**arguments)
Path('controller_completed.json').write_text(json.dumps(result))
""")
    outer_env = dict(clean_environment(), PYTHONPATH=str(REPOSITORY))
    stdout = (directory / "controller.stdout.log").open("wb")
    stderr = (directory / "controller.stderr.log").open("wb")
    process = subprocess.Popen([sys.executable, "controller.py"], cwd=directory,
                               env=outer_env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
    events = {"controller_identity": process_identity(process.pid), "driver_identity": process_identity(os.getpid()),
              "controller_argv": [sys.executable, "controller.py"], "controller_program_sha256": file_hash(controller),
              "spawned_epoch": time.time(), "intended_signal": "SIGKILL", "run_origin": "resource_smoke"}
    atomic_json(directory / "controller_events.json", events)
    paths = durable_paths(args["receipt_directory"], operation)
    try:
        wait_until = time.monotonic() + 10
        while time.monotonic() < wait_until:
            if paths["launch"].exists() and (directory / "execution_count.log").exists():
                launch = json.loads(paths["launch"].read_text())
                if launch.get("child_identity"):
                    break
            if process.poll() is not None:
                raise RuntimeError("Controller exited before deliberate SIGKILL; inspect retained stderr")
            time.sleep(.01)
        else:
            raise RuntimeError("No gated original execution observed before controller interruption")
        events.update(sigkill_sent_epoch=time.time(), original_launch_hash=sha256(launch))
        os.kill(process.pid, signal.SIGKILL)
        events["controller_returncode"] = process.wait(timeout=3)
        atomic_json(directory / "controller_events.json", events)
        wait_until = time.monotonic() + 10
        while not paths["result"].exists() and time.monotonic() < wait_until:
            time.sleep(.02)
        receipt = read_durable_result(args["receipt_directory"], operation, request_hash=args["request_hash"])
        # Re-enter with the exact original invocation. The original controller
        # is dead; this must return its receipt without executing the program.
        replay = run_durable_limited(**args)
        original_bytes = paths["result"].read_bytes()
        (directory / "receipt.json").write_bytes(original_bytes)
        preserve_streams(directory, receipt)
        nested = json.loads(receipt["stdout"].splitlines()[0])
        checks = pid_checks([process.pid, nested["parent_pid"], nested["child_pid"]])
        count = (directory / "execution_count.log").read_text().splitlines()
        verification = {"controller_was_sigkilled": events["controller_returncode"] == -signal.SIGKILL,
                        "supervisor_completed_after_controller_kill": receipt["ended_epoch"] >= events["sigkill_sent_epoch"],
                        "original_deadline_enforced": receipt["status"] == "wall_timeout" and receipt["ended_epoch"] <= launch["deadline_epoch"] + 2,
                        "all_explicit_processes_terminated": all(r["terminated_or_zombie"] for r in checks),
                        "late_write_absent": not (directory / "late_write_should_not_exist").exists(),
                        "exact_original_receipt_returned": replay == receipt,
                        "execution_count": len(count), "one_execution_only": len(count) == 1,
                        "process_checks": checks, "launch": str(paths["launch"].relative_to(root)),
                        "original_result": str(paths["result"].relative_to(root))}
        verification["passed"] = all(v for v in verification.values() if type(v) is bool)
        atomic_json(directory / "verification.json", verification)
        return {"case": "controller_sigkill", "passed": verification["passed"], "status": receipt["status"],
                "receipt": str((directory / "receipt.json").relative_to(root)),
                "receipt_sha256": file_hash(directory / "receipt.json"),
                "elapsed_seconds": receipt["elapsed_seconds"], "limits": limits.to_dict()}
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)
        stdout.close()
        stderr.close()


def run(output):
    root = Path(output).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a new empty evidence directory; do not overwrite prior runs")
    root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cases = [
        ("success", "import os,sys\nprint('pid='+str(os.getpid()))\nprint('resource smoke success')\nprint('deliberate stderr',file=sys.stderr)\n", ResourceLimits(5), {"completed"}),
        ("nested_wall_timeout", "import json,os,subprocess,sys,time\np=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])\nprint(json.dumps({'parent_pid':os.getpid(),'child_pid':p.pid}),flush=True)\ntime.sleep(30)\n", ResourceLimits(.75), {"wall_timeout"}),
        ("busy_cpu", "import os\nprint('pid='+str(os.getpid()),flush=True)\nwhile True: pass\n", ResourceLimits(5, cpu_seconds=.25), {"cpu_limit"}),
        ("memory_rss_watchdog", "import os,time\nprint('pid='+str(os.getpid()),flush=True)\nx=[]\nfor i in range(32):\n x.append(bytearray(8*1024*1024));time.sleep(.02)\ntime.sleep(10)\n", ResourceLimits(5, memory_bytes=80*1024*1024, strict_memory=False), {"memory_limit", "program_failed"} if hard_memory_available() else {"memory_limit"}),
        ("output_cap", "import os\nwhile True: os.write(1,b'x'*65536)\n", ResourceLimits(5, output_bytes=4096), {"output_limit"}),
        ("file_size_cap", "import os\nprint('pid='+str(os.getpid()),flush=True)\nwith open('bounded.bin','wb') as f:f.write(b'x'*100000)\n", ResourceLimits(5, file_bytes=4096), {"program_failed", "file_size_limit"}),
    ]
    observations = []
    for name, program, limits, expected in cases:
        observations.append(ordinary_case(root, name, program, limits, expected))
        atomic_json(root / "progress.json", {"observations": observations, "complete": False})
    orphan = "import json,os,subprocess,sys,time\np=subprocess.Popen([sys.executable,'-c',\"import time;time.sleep(.4);open('late_orphan_write','w').write('escaped');time.sleep(5)\"])\nprint(json.dumps({'parent_pid':os.getpid(),'child_pid':p.pid}),flush=True)\ntime.sleep(.08)\n"
    observations.append(ordinary_case(root, "orphan_wall_timeout_delayed_monitor", orphan,
                        ResourceLimits(.2), {"wall_timeout"}, monitor_delay=.75))
    observations.append(controller_kill_case(root))
    files = {str(path.relative_to(root)): file_hash(path) for path in sorted(root.rglob("*"))
             if path.is_file() and path.name != "progress.json"}
    summary = {"kind": "new_deliberate_resource_limit_smoke", "started_epoch": started,
               "ended_epoch": time.time(), "platform": platform.system(), "machine": platform.machine(),
               "python": sys.version.split()[0], "driver_sha256": file_hash(__file__),
               "run_origin": "resource_smoke", "scientific_benchmark": False,
               "generated_code_sandbox_test": False, "actual_docker_execution": False,
               "actual_gpu_workload": False, "hard_memory_available": hard_memory_available(),
               "memory_boundary": "rlimit_as+rss_watchdog" if hard_memory_available() else "sampled_rss_watchdog",
               "observations": observations, "all_checks_passed": all(r["passed"] for r in observations),
               "file_sha256": files}
    atomic_json(root / "summary.json", summary)
    atomic_json(root / "progress.json", {"observations": observations, "complete": True})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=REPOSITORY / "runs" / "resource_smoke",
                        help="Empty output directory (default: runs/resource_smoke)")
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({"summary": str(args.output.resolve() / "summary.json"),
                      "all_checks_passed": result["all_checks_passed"],
                      "cases": [{"case": r["case"], "status": r["status"], "passed": r["passed"]}
                                for r in result["observations"]]}, indent=2))
    raise SystemExit(0 if result["all_checks_passed"] else 1)


if __name__ == "__main__":
    main()
