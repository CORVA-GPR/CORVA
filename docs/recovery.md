# Resuming an interrupted run

Keep the original configuration, workspace, ledger, model settings, source revision and task inputs together. The Writer uses one process lock per ledger. Stop the previous controller before resuming the same run.

## Inspect and resume

```sh
RUN=runs/cifar-19
python -m corva recover --config "$RUN/config.json"
```

`recover` inspects pending operations, reservations, unsettled rounds and the remaining balance. It imports completed receipts from the local spool without making new model or worker calls. Once the pending operations have been settled, continue from the first unfinished phase.

```sh
python -m corva resume --config "$RUN/config.json"
```

Resuming can make new paid requests. Run and stage deadlines continue from the original launch. The Writer preserves completed debits, dispatches, spent recovery tickets, accepted packages and promoted Profiles.

| Last recorded state | Recovery action |
|---|---|
| Completed generation or worker tool | Replay the original output into the controller or worker history. |
| Completed checker | Reuse the check bound to the current package. |
| Response saved before its ledger debit | Import the original receipt and apply its debit once. |
| Settled stop decision | Finalize without opening another round. |
| Pending remote request | Supply its original usage receipt before continuing. |
| Completed local process | Verify the owner, launch, request and output digests, then import the receipt. |

## Reconcile an original model receipt

If the controller stopped after sending a request, obtain its complete request and raw response from a trusted provider export or transport log. Preserve the original UTF-8 bytes, response ID, model settings and usage. Keep provider logs and reconciliation files private.

Use this envelope layout. Replace the empty `receipt` with the complete original record.

```json
{
  "run_id": "the-original-run-id",
  "operation_id": "the-original-operation-id",
  "ledger_request_hash": "digest-from-the-pending-operation",
  "receipt": {},
  "receipt_hash": "canonical-digest-of-the-complete-receipt",
  "evidence": {
    "kind": "provider export",
    "export_sha256": "digest-of-the-original-export"
  }
}
```

The receipt requires `request_id`, `role`, `request_body`, `request_hash`, `raw_response_utf8`, `response_hash`, `provider_response_id`, `usage`, `input_tokens`, `output_tokens`, `cost` and `output_text`. Use `corva.usage.sha256` for the canonical receipt digest and SHA-256 over the raw UTF-8 response for `response_hash`. A generation's cost vector is `[0, completion_tokens]`. Input usage is recorded separately. Never substitute token estimates.

```sh
python -m corva recover --config "$RUN/config.json" \
  --receipt /private/original-reconciliation-envelope.json
```

The [reconciliation code](../corva/recovery.py) checks the request against the frozen launch, verifies the recorded usage and output, and retains the import in `recovery_events`. A repeated import leaves the balance unchanged. An operation that exceeded its allowance keeps its full cost and blocks further dispatch.

## Recover a local interruption

A [detached supervisor](resources.md#durable-execution) continues enforcing the original deadline after a controller exits. Allow it to finish first. The Writer imports the result only after checking the operation identity and output hashes.

For an interrupted Docker tool, use the operation ID shown by `recover`. The following example requests cleanup of that specific workload. It requires the original controller to have exited and any bound supervisor and process group to have stopped. It cannot be combined with a receipt import.

```sh
python -m corva recover --config "$RUN/config.json" \
  --interrupt-tool the-original-run-id:0:execute:tool:1 \
  --reason "Controller exited during this Docker operation"
```

The runtime verifies the recorded owner and container identity and checks container status through Docker. It charges the attempted tool call and keeps the dispatch and ticket history. Check workspace files before resuming, since an interrupted tool can leave partial changes. This procedure applies only to the recorded Docker operation. For remote model calls, use the original provider receipt.

## Tests

```sh
python -m pytest -q tests/test_writer.py tests/test_recovery.py tests/test_runtime_recovery.py
```

The tests interrupt subprocess controllers at different checkpoints and verify that the Writer preserves each request, debit and admission across restarts.
