"""Persisted deadlines and explicit resource accounting for new executions.

GPU allocation-seconds are a conservative reservation, never a measurement of
active GPU utilization. Unknown receipts block subsequent admission.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
import time


class ResourceLimitError(RuntimeError):
    pass


class UnsupportedLimit(ResourceLimitError):
    pass


def _positive(value, name, *, optional=False):
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class ResourceLimits:
    wall_seconds: float
    cpu_seconds: float | None = None
    memory_bytes: int | None = None
    output_bytes: int = 2_000_000
    file_bytes: int | None = None
    max_processes: int | None = None
    gpu_count: int = 0
    gpu_allocation_seconds: float | None = None
    strict_memory: bool = True
    poll_seconds: float = 0.02

    def __post_init__(self):
        for name in ("wall_seconds", "poll_seconds"):
            _positive(getattr(self, name), name)
        for name in ("cpu_seconds", "gpu_allocation_seconds"):
            _positive(getattr(self, name), name, optional=True)
        for name in ("memory_bytes", "file_bytes", "max_processes", "output_bytes"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if type(self.gpu_count) is not int or self.gpu_count < 0:
            raise ValueError("gpu_count must be a nonnegative integer")
        if self.gpu_allocation_seconds is not None and not self.gpu_count:
            raise ValueError("GPU quota requires a positive allocated GPU count")
        if type(self.strict_memory) is not bool or self.poll_seconds > 1:
            raise ValueError("Invalid strict_memory/poll interval")

    @property
    def effective_wall_seconds(self):
        if self.gpu_allocation_seconds is None:
            return self.wall_seconds
        return min(self.wall_seconds, self.gpu_allocation_seconds / self.gpu_count)

    def to_dict(self):
        return asdict(self)


def atomic_json(path, value):
    """Durably replace a private receipt without exposing partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a+") as lock:
        os.chmod(lock_path, 0o600)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield json.loads(path.read_text()) if path.exists() else None
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class DeadlineLedger:
    """Launch/stage absolute deadlines survive process restart unchanged.

    Both wall-clock and monotonic bounds are kept. A detected monotonic reset
    or backward wall clock fails closed instead of granting a fresh allowance.
    """
    def __init__(self, path, run_id, wall_seconds, *, gpu_count=0,
                 gpu_allocation_seconds=None):
        self.path = Path(path)
        limits = ResourceLimits(wall_seconds, gpu_count=gpu_count,
                                gpu_allocation_seconds=gpu_allocation_seconds)
        definition = {"run_id": run_id, "wall_seconds": wall_seconds,
                      "gpu_count": gpu_count, "gpu_allocation_seconds": gpu_allocation_seconds}
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id is required")
        with _locked(self.path) as state:
            if state is None:
                epoch, monotonic = time.time(), time.monotonic()
                state = {"schema_version": 1, "definition": definition,
                         "created_epoch": epoch, "created_monotonic": monotonic,
                         "deadline_epoch": epoch + limits.effective_wall_seconds,
                         "deadline_monotonic": monotonic + limits.effective_wall_seconds,
                         "stages": {}}
                atomic_json(self.path, state)
            elif state.get("definition") != definition:
                raise ResourceLimitError("Cannot change an existing launch's resource definition")

    def snapshot(self):
        with _locked(self.path) as state:
            return state

    def stage_deadline(self, stage_id, wall_seconds):
        _positive(wall_seconds, "stage wall_seconds")
        if not isinstance(stage_id, str) or not stage_id:
            raise ValueError("stage_id is required")
        with _locked(self.path) as state:
            if time.time() < state["created_epoch"] or time.monotonic() < state["created_monotonic"]:
                raise ResourceLimitError("Clock reset/rollback cannot grant a new stage allowance")
            stage = state["stages"].get(stage_id)
            if stage:
                if stage["wall_seconds"] != wall_seconds:
                    raise ResourceLimitError("Cannot reset a stage deadline on resume")
            else:
                epoch, monotonic = time.time(), time.monotonic()
                stage = {"wall_seconds": wall_seconds, "created_epoch": epoch,
                         "created_monotonic": monotonic,
                         "deadline_epoch": min(state["deadline_epoch"], epoch + wall_seconds),
                         "deadline_monotonic": min(state["deadline_monotonic"], monotonic + wall_seconds)}
                state["stages"][stage_id] = stage
                atomic_json(self.path, state)
            return stage["deadline_epoch"]

    def remaining_seconds(self, stage_id=None):
        state = self.snapshot()
        epoch, monotonic = time.time(), time.monotonic()
        if epoch < state["created_epoch"] or monotonic < state["created_monotonic"]:
            return 0.0
        target = state if stage_id is None else state["stages"][stage_id]
        return max(0.0, min(state["deadline_epoch"] - epoch,
                            state["deadline_monotonic"] - monotonic,
                            target["deadline_epoch"] - epoch,
                            target["deadline_monotonic"] - monotonic))

    def usage(self):
        """Account once from the original launch, including recovery downtime."""
        state = self.snapshot()
        elapsed = max(0.0, time.time() - state["created_epoch"],
                      time.monotonic() - state["created_monotonic"])
        count = state["definition"]["gpu_count"]
        return {"online_wall_seconds": elapsed, "gpu_allocation_seconds": count * elapsed,
                "gpu_count": count, "gpu_accounting": "allocation_times_elapsed_wall"}

    def gpu_allocation_seconds(self):
        return self.usage()["gpu_allocation_seconds"]


class ResourceBudget:
    """Optional persistent admission/settlement for tools and input/output tokens.

    Receipts settle actual use even on failure. Reservations are not debits.
    This helper does not replace a provider receipt with an estimate.
    """
    UNITS = ("tool_calls", "input_tokens", "output_tokens")

    def __init__(self, path, limits):
        self.path = Path(path)
        self._cost(limits)
        with _locked(self.path) as state:
            if state is None:
                atomic_json(self.path, {"limits": limits, "spent": dict.fromkeys(self.UNITS, 0),
                                       "operations": {}, "status": "active"})
            elif state["limits"] != limits:
                raise ResourceLimitError("Existing resource limits cannot be replaced")

    @classmethod
    def _cost(cls, value):
        if not isinstance(value, dict) or set(value) != set(cls.UNITS) or any(type(v) is not int or v < 0 for v in value.values()):
            raise ValueError("Resource cost must contain nonnegative integer tool/input/output units")

    def snapshot(self):
        with _locked(self.path) as state:
            return state

    def admit(self, operation_id, requested):
        self._cost(requested)
        with _locked(self.path) as state:
            if state["status"] != "active":
                raise ResourceLimitError("Unreconciled resource state blocks further work")
            if operation_id in state["operations"]:
                raise ResourceLimitError("An existing operation cannot be invoked again")
            reserved = {u: sum(o["requested"][u] for o in state["operations"].values() if o["state"] == "reserved") for u in self.UNITS}
            if any(state["spent"][u] + reserved[u] + requested[u] > state["limits"][u] for u in self.UNITS):
                raise ResourceLimitError("Requested resource reservation exceeds remaining allowance")
            state["operations"][operation_id] = {"requested": requested, "state": "reserved"}
            atomic_json(self.path, state)

    def settle(self, operation_id, actual, *, outcome):
        self._cost(actual)
        exceeded = False
        with _locked(self.path) as state:
            op = state["operations"].get(operation_id)
            if op is None:
                raise ResourceLimitError("Operation has no reservation")
            if op["state"] == "complete":
                if op["actual"] != actual or op["outcome"] != outcome:
                    raise ResourceLimitError("Conflicting idempotent receipt")
                return
            if op["state"] != "reserved":
                raise ResourceLimitError("Unknown operation requires explicit reconciliation")
            op.update(actual=actual, outcome=outcome, state="complete")
            for unit in self.UNITS:
                state["spent"][unit] += actual[unit]
            exceeded = any(actual[u] > op["requested"][u] or state["spent"][u] > state["limits"][u] for u in self.UNITS)
            if exceeded:
                state["status"] = "overrun"
            atomic_json(self.path, state)
        if exceeded:
            raise ResourceLimitError("Actual receipt exceeded reservation; real use retained, further work blocked")

    def mark_unknown(self, operation_id, reason):
        with _locked(self.path) as state:
            op = state["operations"][operation_id]
            if op["state"] != "reserved":
                raise ResourceLimitError("Only a reserved operation may become unknown")
            op.update(state="unknown", reason=str(reason), actual=None)
            state["status"] = "audit_incomplete"
            atomic_json(self.path, state)
