# Resource accounting

CORVA reserves the cost of a proposed step and its checks before dispatch. After execution the Writer settles the actual model and tool receipts once. It releases unused capacity for the next step.

## Budget and deadline APIs

[ResourceBudget](../corva/resources.py) accepts limits named `tool_calls`, `input_tokens` and `output_tokens`. Call `admit(operation_id, requested)` to reserve capacity, then `settle(operation_id, actual, outcome=...)` to record actual use. If a provider call lacks its original receipt, pause dispatch and follow the [recovery procedure](recovery.md#reconcile-an-original-model-receipt). The ledger preserves the full cost of a call that exceeds its reservation.

A `DeadlineLedger` binds each run and stage to an absolute deadline. The following example uses a temporary directory and starts no worker.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from corva.resources import DeadlineLedger

with TemporaryDirectory() as directory:
    path = Path(directory) / "deadline.json"
    clock = DeadlineLedger(path, "example", 600)
    deadline = clock.stage_deadline("stage-0", 120)
    assert clock.stage_deadline("stage-0", 120) == deadline
    print(clock.remaining_seconds("stage-0"))
```

Check remaining time before invoking a process. A stage ends at the earlier of its own deadline and the launch deadline. Reopening the ledger preserves the original deadlines, including time spent paused.

## Process limits

Use the [Docker worker](../runtime/README.md) for generated code. It has a read-only root filesystem, a read-only data mount, a writable workspace, no network and explicit resource limits.

The [local supervisor](../corva/supervisor.py) is for **trusted, fixed programs only**. Local children can inherit host filesystem, network and credential access. Never pass arbitrary generated code to the local backend.

| Resource | Enforcement |
|---|---|
| Wall time | A watchdog terminates the process group at its deadline, including ordinary descendants after the leader exits. |
| CPU | Per-process `RLIMIT_CPU` and sampled group CPU usage. |
| Memory on Linux | Per-process `RLIMIT_AS` limits address space. The watchdog also samples group resident memory. |
| Memory on macOS | Sampled resident memory can exceed the configured bound between checks. Strict memory mode rejects this backend. Use Docker or OS isolation for hard limits. |
| Output | The supervisor bounds the combined stdout and stderr it keeps. `RLIMIT_FSIZE` limits individual files. |
| Process count | Optional `RLIMIT_NPROC` applies at the operating system's user scope. |
| GPU allocation | Allocated device count multiplied by elapsed wall time. Use separate telemetry to measure GPU utilization. |

## Durable execution

`run_durable_limited` starts a detached supervisor. The supervisor owns the child process group, watchdog and output capture. Before permitting execution it records the operation ID, request hash, program arguments, environment hash, owner and child identities, limits and deadline.

For each operation, the process directory holds `.request.json`, `.launch.json` and `.result.json` records under the hash of the operation ID. When a tool declares an output file, the receipt also binds its size and SHA-256 digest. Use `read_durable_result(directory, operation_id, request_hash=...)` to verify an existing receipt without dispatch.

The Docker backend binds cleanup to the original container name and verifies that the container has stopped. Set `RUN` to the run directory and inspect cleanup with `python -m corva recover --config "$RUN/config.json"`. See [Inspect and resume](recovery.md#inspect-and-resume) for the full sequence. An interrupted controller can import its supervisor's completed receipt without reissuing the command.

## Tests

```sh
python -m pytest -q tests/test_resources.py
```

These tests launch local subprocesses to exercise deadlines, bounded output, child cleanup, restart behavior and accounting.
