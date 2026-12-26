"""Real POSIX process-group watchdog for explicitly trusted fixed programs.

This is NOT a security sandbox for generated/untrusted code. Such code still
requires the separately configured Docker/OS sandbox. No shell interpolation.
"""
from __future__ import annotations

if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import selectors
import signal
import stat
import subprocess
import sys
import threading
import time

from corva.resources import ResourceLimits, UnsupportedLimit, atomic_json, _locked
from corva.usage import sha256


def hard_memory_available():
    # Darwin aliases RLIMIT_AS to RSS and does not provide Linux-style address
    # space enforcement. Do not advertise a sampled watchdog as an OS hard cap.
    return platform.system() == "Linux" and hasattr(resource, "RLIMIT_AS")


def _cpu_time(value):
    days, value = (value.split("-", 1) if "-" in value else ("0", value))
    parts = [float(x) for x in value.split(":")]
    result = 0.0
    for part in parts:
        result = result * 60 + part
    return int(days) * 86400 + result


def _group_usage(pgid):
    """Measure live group members without collecting command lines."""
    if sys.platform == "darwin":
        from corva.darwin_process import group_usage
        return group_usage(pgid)
    result = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,rss=,time="],
                            capture_output=True, text=True, timeout=2, check=True)
    rows = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        try:
            pid, ppid, group, rss = map(int, fields[:4])
            if group == pgid:
                rows.append({"pid": pid, "ppid": ppid, "rss_bytes": rss * 1024,
                             "cpu_seconds": _cpu_time(fields[4])})
        except ValueError:
            continue
    return rows


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Darwin may return EPERM during concurrent watchdog and descendant
        # cleanup while the last signalled children are being reaped. Only a
        # fresh, successful group measurement can establish that work ended.
        if sys.platform != "darwin" or _group_usage(pid):
            raise
        return False


def _kill_group(pid):
    return _signal_group(pid, signal.SIGKILL)


def _child(limits, argv):
    """Apply kernel per-process limits before exec of the fixed program."""
    if limits.cpu_seconds is not None:
        seconds = max(1, math.ceil(limits.cpu_seconds))
        resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 1))
    if limits.memory_bytes is not None and hard_memory_available():
        resource.setrlimit(resource.RLIMIT_AS, (limits.memory_bytes, limits.memory_bytes))
    if limits.file_bytes is not None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits.file_bytes, limits.file_bytes))
    if limits.max_processes is not None:
        resource.setrlimit(resource.RLIMIT_NPROC, (limits.max_processes, limits.max_processes))
    os.execvpe(argv[0], argv, os.environ)


def run_limited(argv, *, limits, cwd=None, env=None, receipt_path=None,
                deadline_epoch=None, trusted_fixed_program=False, _on_spawn=None,
                _deadline_monotonic=None):
    """Run one process session and kill every member on a resource limit.

    Each ordinary child inherits the session's process group. Deliberate
    daemonization/session escape is outside this trusted-program boundary.
    Captured output is bounded in bytes. Memory/aggregate-live-CPU watchdogs
    have polling overshoot; Linux RLIMIT_AS and per-process CPU/FSIZE remain
    kernel enforced. Cgroups/Docker are required for hostile processes.
    """
    if not trusted_fixed_program:
        raise ValueError("Local execution requires explicit trusted_fixed_program=True")
    if not isinstance(limits, ResourceLimits):
        limits = ResourceLimits(**limits)
    if not isinstance(argv, (list, tuple)) or not argv or any(not isinstance(a, str) or not a or "\x00" in a for a in argv):
        raise ValueError("argv must be a nonempty string array")
    if os.name != "posix":
        raise UnsupportedLimit("This supervisor requires POSIX process groups")
    if limits.memory_bytes and limits.strict_memory and not hard_memory_available():
        raise UnsupportedLimit("OS hard memory cap unavailable; use Docker/cgroups or explicitly request a trusted RSS watchdog")
    start_epoch, start = time.time(), time.monotonic()
    allowance = limits.effective_wall_seconds
    if deadline_epoch is not None:
        if not isinstance(deadline_epoch, (int, float)) or not math.isfinite(deadline_epoch):
            raise ValueError("deadline_epoch must be finite")
        allowance = min(allowance, deadline_epoch - start_epoch)
    if _deadline_monotonic is not None:
        allowance = min(allowance, _deadline_monotonic - start)
    receipt = {"argv": list(argv), "cwd": str(Path(cwd).resolve()) if cwd else None,
               "started_epoch": start_epoch, "limits": limits.to_dict(),
               "trusted_fixed_program": True, "security_sandbox": False,
               "run_origin": "supervised_process",
               "memory_enforcement": "rlimit_as+rss_watchdog" if hard_memory_available() else "sampled_rss_watchdog",
               "cpu_enforcement": "per_process_rlimit_cpu+sampled_live_group_watchdog",
               "gpu_metric": "allocated_device_count_times_elapsed_wall_seconds",
               "gpu_utilization_measured": False}
    if allowance <= 0:
        receipt.update(status="deadline_exhausted", executed=False, returncode=None,
                       elapsed_seconds=0.0, stdout="", stderr="", captured_bytes=0,
                       gpu_allocation_seconds=0.0)
        if receipt_path:
            atomic_json(receipt_path, receipt)
        return receipt
    deadline = start + allowance
    gate_read, gate_write = os.pipe()
    command = [sys.executable, "-I", str(Path(__file__).resolve()), "--child-gated", str(gate_read),
               json.dumps(limits.to_dict()), "--", *argv]
    # The caller opts into a fixed program; no shell and no inherited credential
    # filtering is claimed. Pass an explicit environment for private launches.
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, close_fds=True, pass_fds=(gate_read,))
    except BaseException:
        os.close(gate_read)
        os.close(gate_write)
        raise
    os.close(gate_read)
    watchdog_done = threading.Event()
    watchdog = {"fired": False, "kill_seconds": None, "kill_sent": False}
    def wall_watchdog():
        if not watchdog_done.wait(max(0.0, deadline - time.monotonic())):
            # An independent parent thread can kill while the monitoring loop
            # waits for ps or pipe activity. An exited group leader may still
            # have live ordinary descendants; its return code cannot cancel the
            # group's deadline. A completely absent group needs no kill.
            process.poll()  # reap an exited leader; its zombie alone is not live work
            try:
                if not _signal_group(process.pid, 0):
                    return
                watchdog["fired"] = True
                watchdog["kill_seconds"] = time.monotonic() - start
                watchdog["kill_sent"] = _kill_group(process.pid)
            except OSError as exc:
                # The monitor must see an enforcement failure even if the
                # background thread failed to signal the job.
                watchdog["error"] = exc
    watcher = threading.Thread(target=wall_watchdog, name="corva-wall-watchdog", daemon=True)
    watcher.start()
    try:
        # The fixed program cannot execute until its durable owner/group record
        # has been fsynced. EOF (including a killed supervisor) never opens gate.
        if _on_spawn is not None:
            _on_spawn(process.pid)
        if time.monotonic() < deadline and process.poll() is None:
            os.write(gate_write, b"G")
    except BaseException:
        _kill_group(process.pid)
        process.wait(timeout=2)
        watchdog_done.set()
        watcher.join(timeout=1)
        process.stdout.close()
        process.stderr.close()
        raise
    finally:
        os.close(gate_write)
    selector = selectors.DefaultSelector()
    streams = {"stdout": bytearray(), "stderr": bytearray()}
    for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
        os.set_blocking(stream.fileno(), False)
        selector.register(stream, selectors.EVENT_READ, name)
    reason, killed, seen, peak_rss, peak_cpu = None, False, 0, 0, 0.0
    group_pids = {process.pid}
    next_sample, finished_at = start, None
    try:
        while selector.get_map() or process.poll() is None:
            now = time.monotonic()
            if "error" in watchdog:
                raise watchdog["error"]
            if reason is None and watchdog["fired"]:
                reason = "wall_timeout"
                if limits.gpu_allocation_seconds is not None and limits.gpu_allocation_seconds / limits.gpu_count <= limits.wall_seconds and allowance == limits.effective_wall_seconds:
                    reason = "gpu_allocation_limit"
            if reason is None and now >= next_sample and process.poll() is None:
                try:
                    rows = _group_usage(process.pid)
                    rss = sum(r["rss_bytes"] for r in rows)
                    cpu = sum(r["cpu_seconds"] for r in rows)
                    group_pids.update(r["pid"] for r in rows)
                    peak_rss, peak_cpu = max(peak_rss, rss), max(peak_cpu, cpu)
                    if limits.memory_bytes is not None and rss > limits.memory_bytes:
                        reason = "memory_limit"
                    elif limits.cpu_seconds is not None and cpu >= limits.cpu_seconds:
                        reason = "cpu_limit"
                except (OSError, subprocess.SubprocessError) as exc:
                    # Missing measurement cannot silently disable a requested cap.
                    reason = "resource_monitor_failed"
                    receipt["monitor_error"] = type(exc).__name__ + ": " + str(exc)
                next_sample = now + max(limits.poll_seconds, 0.02)
            if reason is not None and not killed:
                killed = watchdog["kill_sent"] or _kill_group(process.pid)
            if process.poll() is not None and finished_at is None:
                finished_at = time.monotonic()
                # Never leave a successful parent's background child running.
                receipt["descendant_cleanup_sent"] = _kill_group(process.pid)
            for key, _ in selector.select(limits.poll_seconds):
                try:
                    data = os.read(key.fileobj.fileno(), 65536)
                except BlockingIOError:
                    continue
                if not data:
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                    continue
                seen += len(data)
                captured = sum(len(b) for b in streams.values())
                streams[key.data].extend(data[:max(0, limits.output_bytes - captured)])
                if seen > limits.output_bytes and reason is None:
                    reason = "output_limit"
                    killed = _kill_group(process.pid)
            if finished_at is not None and time.monotonic() - finished_at > 0.5:
                break
        returncode = process.wait(timeout=2)
    except BaseException:
        _kill_group(process.pid)
        process.wait(timeout=2)
        raise
    finally:
        watchdog_done.set()
        watcher.join(timeout=1)
        selector.close()
        for stream in (process.stdout, process.stderr):
            if not stream.closed:
                stream.close()
    if "error" in watchdog:
        raise watchdog["error"]
    elapsed = time.monotonic() - start
    if reason is None and watchdog["fired"]:
        reason = "wall_timeout"
        if limits.gpu_allocation_seconds is not None and limits.gpu_allocation_seconds / limits.gpu_count <= limits.wall_seconds and allowance == limits.effective_wall_seconds:
            reason = "gpu_allocation_limit"
    if reason is None and returncode == -signal.SIGXCPU:
        reason = "cpu_limit"
    if reason is None and returncode == -signal.SIGXFSZ:
        reason = "file_size_limit"
    receipt.update(status=reason or ("completed" if returncode == 0 else "program_failed"),
                   executed=True, pid=process.pid, process_group=process.pid,
                   returncode=returncode, elapsed_seconds=elapsed,
                   ended_epoch=time.time(), group_kill_sent=killed or watchdog["kill_sent"],
                   watchdog_kill_seconds=watchdog["kill_seconds"],
                   observed_group_pids=sorted(group_pids), peak_group_rss_bytes=peak_rss,
                   peak_live_group_cpu_seconds=peak_cpu,
                   stdout=streams["stdout"].decode("utf8", errors="replace"),
                   stderr=streams["stderr"].decode("utf8", errors="replace"),
                   stdout_bytes=len(streams["stdout"]), stderr_bytes=len(streams["stderr"]),
                   captured_bytes=sum(len(b) for b in streams.values()),
                   output_bytes_seen=seen, output_truncated=seen > limits.output_bytes,
                   gpu_allocation_seconds=limits.gpu_count * elapsed)
    receipt["stdout_sha256"] = hashlib.sha256(streams["stdout"]).hexdigest()
    receipt["stderr_sha256"] = hashlib.sha256(streams["stderr"]).hexdigest()
    if receipt_path:
        atomic_json(receipt_path, receipt)
    return receipt


class DurableExecutionIncomplete(RuntimeError):
    """An existing invocation lacks a recoverable original result; do not retry."""


def _validate_cleanup(recovery, operation_id):
    command = (recovery or {}).get("cleanup_argv")
    if command is not None:
        expected = ["docker", "rm", "-f", "corva-" + sha256(operation_id)[:20]]
        if command != expected or not re.fullmatch(r"corva-[0-9a-f]{20}", command[-1]):
            raise ValueError("cleanup_argv may only remove the operation-bound CORVA Docker container")
    return command


def _validate_durable_request(request):
    fields = ("argv", "argv_hash", "cwd", "environment_sha256", "limits", "requested_deadline_epoch", "recovery")
    if request.get("format") != "corva.supervised-request.v1":
        raise DurableExecutionIncomplete("Unsupported durable request format")
    if sha256({k: request[k] for k in fields}) != request.get("invocation_hash"):
        raise DurableExecutionIncomplete("Original supervised invocation content differs")
    if sha256(request["argv"]) != request.get("argv_hash"):
        raise DurableExecutionIncomplete("Original supervised argv content differs")
    _validate_cleanup(request.get("recovery"), request["operation_id"])


def _container_is_stopped(inspection):
    """Interpret only an actual inspect receipt; daemon errors prove nothing."""
    if inspection.get("status") == "program_failed" and inspection.get("returncode"):
        error = inspection.get("stderr", "").lower()
        return "no such object" in error or "no such container" in error
    if inspection.get("status") != "completed" or inspection.get("returncode") != 0:
        return False
    try:
        payload = json.loads(inspection["stdout"])
        state = payload[0]["State"]
        return state.get("Running") is False and state.get("Restarting", False) is False
    except (ValueError, KeyError, IndexError, TypeError):
        return False


def durable_paths(receipt_directory, operation_id):
    if not isinstance(operation_id, str) or not operation_id.strip():
        raise ValueError("A nonempty durable operation_id is required")
    root = Path(receipt_directory).resolve()
    stem = sha256(operation_id)
    return {kind: root / (stem + "." + kind + ".json")
            for kind in ("request", "launch", "result")}


def _durable_result(paths, request):
    _validate_durable_request(request)
    if not paths["result"].exists():
        return None
    try:
        result = json.loads(paths["result"].read_text())
        launch = json.loads(paths["launch"].read_text())
    except (OSError, ValueError) as exc:
        raise DurableExecutionIncomplete("Original supervised receipt is corrupt") from exc
    for key in ("operation_id", "request_hash", "invocation_hash"):
        if result.get(key) != request[key] or launch.get(key) != request[key]:
            raise DurableExecutionIncomplete("Original supervised receipt identity differs")
    if result.get("launch_hash") != sha256(launch):
        raise DurableExecutionIncomplete("Original supervised launch hash differs")
    if launch.get("request_record_hash") != sha256(request):
        raise DurableExecutionIncomplete("Original supervised request record differs")
    if launch.get("controller_identity") != request["controller_identity"]:
        raise DurableExecutionIncomplete("Original supervised owner differs")
    if result.get("recovery") != request.get("recovery"):
        raise DurableExecutionIncomplete("Original supervised recovery metadata differs")
    return result


def read_durable_result(receipt_directory, operation_id, *, request_hash=None):
    """Read the original result without launching anything or assigning usage."""
    paths = durable_paths(receipt_directory, operation_id)
    try:
        request = json.loads(paths["request"].read_text())
    except (OSError, ValueError) as exc:
        raise DurableExecutionIncomplete("No valid original supervised request") from exc
    if request.get("operation_id") != operation_id:
        raise DurableExecutionIncomplete("Original supervised operation differs")
    if request_hash is not None and request.get("request_hash") != request_hash:
        raise DurableExecutionIncomplete("Original supervised ledger request differs")
    result = _durable_result(paths, request)
    if result is None:
        raise DurableExecutionIncomplete("Original supervised result is still unavailable")
    return result


def run_durable_limited(argv, *, limits, receipt_directory, operation_id,
                        request_hash=None, cwd=None, env=None, deadline_epoch=None,
                        recovery=None, trusted_fixed_program=False):
    """Run once in an independent supervisor, surviving controller termination.

    The supervisor is its own session and persists the child identity before
    releasing an exec gate. Reopening an existing operation reuses its original
    deadline/result; it NEVER launches the operation again. Losing the supervisor
    itself or losing/corrupting its original records remains audit-incomplete.
    This is a trusted fixed-program backend, not a code-security sandbox.
    """
    from corva.recovery import process_identity
    if not trusted_fixed_program:
        raise ValueError("Local execution requires explicit trusted_fixed_program=True")
    if not isinstance(limits, ResourceLimits):
        limits = ResourceLimits(**limits)
    if not isinstance(argv, (tuple, list)) or not argv or any(not isinstance(a, str) or not a or "\x00" in a for a in argv):
        raise ValueError("argv must be a nonempty string array")
    if os.name != "posix":
        raise UnsupportedLimit("This supervisor requires POSIX process groups")
    if limits.memory_bytes and limits.strict_memory and not hard_memory_available():
        raise UnsupportedLimit("OS hard memory cap unavailable; use Docker/cgroups or explicitly request a trusted RSS watchdog")
    if deadline_epoch is not None and (not isinstance(deadline_epoch, (int, float)) or not math.isfinite(deadline_epoch)):
        raise ValueError("deadline_epoch must be finite")
    if request_hash is not None and (not isinstance(request_hash, str) or not request_hash):
        raise ValueError("request_hash must be a nonempty string when supplied")
    if recovery is not None and not isinstance(recovery, dict):
        raise ValueError("recovery metadata must be an object")
    if recovery and "output_file" in recovery:
        if not isinstance(recovery["output_file"], str) or not Path(recovery["output_file"]).is_absolute():
            raise ValueError("recovery.output_file must be an explicit absolute path")
    _validate_cleanup(recovery, operation_id)
    effective_env = dict(os.environ if env is None else env)
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in effective_env.items()):
        raise ValueError("Environment names and values must be strings")
    invocation = {"argv": list(argv), "argv_hash": sha256(list(argv)),
                  "cwd": str(Path(cwd).resolve()) if cwd else None,
                  "environment_sha256": sha256(effective_env), "limits": limits.to_dict(),
                  "requested_deadline_epoch": deadline_epoch, "recovery": recovery}
    # JSON-roundtrip validates metadata and freezes aliases held by the caller.
    invocation = json.loads(json.dumps(invocation, allow_nan=False))
    invocation_hash = sha256(invocation)
    paths = durable_paths(receipt_directory, operation_id)
    paths["request"].parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    launched = None
    with _locked(paths["request"]):
        if paths["request"].exists():
            request = json.loads(paths["request"].read_text())
            _validate_durable_request(request)
            if (request.get("operation_id") != operation_id or request.get("request_hash") != request_hash
                    or request.get("invocation_hash") != invocation_hash):
                raise DurableExecutionIncomplete("Existing durable invocation differs; it cannot be reissued")
        else:
            now = time.time()
            request = {"format": "corva.supervised-request.v1", "operation_id": operation_id,
                       "request_hash": request_hash, "invocation_hash": invocation_hash,
                       "controller_identity": process_identity(os.getpid()), "created_epoch": now,
                       "deadline_epoch": min(now + limits.effective_wall_seconds,
                                             deadline_epoch if deadline_epoch is not None else math.inf),
                       **invocation}
            request["deadline_monotonic"] = time.monotonic() + (request["deadline_epoch"] - now)
            if not request["controller_identity"]["start_identity"]:
                raise DurableExecutionIncomplete("Controller birth identity is unavailable")
            atomic_json(paths["request"], request)
            # Private, detached supervisor has no pipes back to a controller that
            # may disappear. Child stdout/stderr belongs to its durable receipt.
            launched = subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).resolve()), "--supervise", str(paths["request"])],
                env=effective_env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
    wait_started = time.monotonic()
    dead_since = None
    while True:
        result = _durable_result(paths, request)
        if result is not None:
            if launched is not None:
                try:
                    launched.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            return result
        if paths["launch"].exists():
            try:
                launch = json.loads(paths["launch"].read_text())
                identity = launch["supervisor_identity"]
                current = process_identity(identity["pid"])
            except (OSError, ValueError, KeyError) as exc:
                raise DurableExecutionIncomplete("Cannot verify original supervisor identity") from exc
            if current != identity:
                dead_since = dead_since or time.monotonic()
                if time.monotonic() - dead_since > .2:
                    raise DurableExecutionIncomplete("Original supervisor exited without a complete receipt; operation is not reissued")
            else:
                dead_since = None
        elif time.monotonic() - wait_started > 10:
            raise DurableExecutionIncomplete("No durable supervisor launch record; operation is not reissued")
        if time.time() > request["deadline_epoch"] + 35:
            raise DurableExecutionIncomplete("Original supervisor has not completed its expired invocation")
        time.sleep(.02)


def _supervise(request_path):
    """Detached owner: write launch before gated exec, then original result."""
    from corva.recovery import process_identity
    request = json.loads(Path(request_path).read_text())
    _validate_durable_request(request)
    paths = durable_paths(Path(request_path).parent, request["operation_id"])
    if paths["request"] != Path(request_path).resolve():
        raise ValueError("Supervised request path differs from operation identity")
    # Holding this independent lock prevents a duplicate CLI invocation from
    # releasing another child even if someone repeats the internal command.
    with _locked(paths["launch"]):
        if paths["launch"].exists() or paths["result"].exists():
            raise DurableExecutionIncomplete("A supervisor already owns this invocation")
        identity = process_identity(os.getpid())
        if not identity["start_identity"]:
            raise DurableExecutionIncomplete("Supervisor birth identity is unavailable")
        launch = {"format": "corva.supervised-launch.v1", "operation_id": request["operation_id"],
                  "request_hash": request["request_hash"], "invocation_hash": request["invocation_hash"],
                  "request_record_hash": sha256(request),
                  "controller_identity": request["controller_identity"], "supervisor_identity": identity,
                  "child_identity": None, "process_group": None, "argv_hash": request["argv_hash"],
                  "limits": request["limits"], "deadline_epoch": request["deadline_epoch"],
                  "deadline_monotonic": request["deadline_monotonic"],
                  "created_epoch": time.time(), "state": "supervisor_ready", "recovery": request.get("recovery")}
        atomic_json(paths["launch"], launch)
        def persist_child(pid):
            child_identity = process_identity(pid)
            if not child_identity["start_identity"]:
                raise DurableExecutionIncomplete("Child birth identity is unavailable")
            launch.update(child_identity=child_identity, process_group=pid, state="child_gated")
            atomic_json(paths["launch"], launch)
        try:
            result = run_limited(request["argv"], limits=ResourceLimits(**request["limits"]),
                                 cwd=request["cwd"], deadline_epoch=request["deadline_epoch"],
                                 trusted_fixed_program=True, _on_spawn=persist_child,
                                 _deadline_monotonic=request["deadline_monotonic"])
        except BaseException as exc:
            result = {"status": "supervisor_failed", "executed": launch["child_identity"] is not None,
                      "execution_outcome_unknown": True, "error": type(exc).__name__ + ": " + str(exc),
                      "ended_epoch": time.time(), "run_origin": "supervised_process",
                      "security_sandbox": False}
        result.update(operation_id=request["operation_id"], request_hash=request["request_hash"],
                      invocation_hash=request["invocation_hash"], launch_hash=sha256(launch),
                      recovery=request.get("recovery"), durable_supervisor=True)
        cleanup = _validate_cleanup(request.get("recovery"), request["operation_id"])
        if cleanup is not None:
            # docker run is a client of a persistent daemon. Killing the client
            # process group alone does not stop its container. Only this exact,
            # operation-bound cleanup is admitted; metadata never invokes shell.
            try:
                result["cleanup"] = run_limited(cleanup, limits=ResourceLimits(15, output_bytes=8192),
                                                trusted_fixed_program=True)
                result["cleanup_inspection"] = run_limited(["docker", "inspect", cleanup[-1]],
                    limits=ResourceLimits(10, output_bytes=65536), trusted_fixed_program=True)
                result["cleanup_verified"] = _container_is_stopped(result["cleanup_inspection"])
            except BaseException as exc:
                result["cleanup"] = {"status": "cleanup_failed", "error": type(exc).__name__ + ": " + str(exc)}
                result["cleanup_verified"] = False
            if not result["cleanup_verified"]:
                result["supervision_incomplete"] = True
        output = (request.get("recovery") or {}).get("output_file")
        if output:
            result.update(output_file=output, output_file_exists=False,
                          output_file_sha256=None, output_file_bytes=None)
            try:
                fd = os.open(output, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                with os.fdopen(fd, "rb") as handle:
                    before = os.fstat(handle.fileno())
                    if not stat.S_ISREG(before.st_mode):
                        raise ValueError("Declared output is not a regular file")
                    digest = hashlib.sha256()
                    while chunk := handle.read(1024 * 1024):
                        digest.update(chunk)
                    after = os.fstat(handle.fileno())
                    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
                    if any(getattr(before, f) != getattr(after, f) for f in fields):
                        raise ValueError("Declared output changed while hashing")
                    result.update(output_file_exists=True, output_file_sha256=digest.hexdigest(),
                                  output_file_bytes=after.st_size)
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as exc:
                result["output_file_binding_error"] = type(exc).__name__ + ": " + str(exc)
        atomic_json(paths["result"], result)
        return result


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "--supervise":
            _supervise(sys.argv[2])
        elif len(sys.argv) >= 6 and sys.argv[1] == "--child-gated" and sys.argv[4] == "--":
            gate = int(sys.argv[2])
            authorized = os.read(gate, 1) == b"G"
            os.close(gate)
            if not authorized:
                raise RuntimeError("Program execution gate was not authorized")
            _child(ResourceLimits(**json.loads(sys.argv[3])), sys.argv[5:])
        else:
            raise SystemExit("Internal limit wrapper; use run_limited() or run_durable_limited()")
    except BaseException as exc:
        print("CORVA_LIMIT_SETUP_FAILURE: " + type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        raise SystemExit(125)
