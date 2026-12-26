"""Verify model receipts and sealed offline predictions for a local controller run."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corva.cli import validate_config
from corva.local_provider import model_snapshot
from corva.recovery import _generation_receipt, _supervised_output, verified_supervised_receipt
from corva.resources import atomic_json
from corva.submission import model_files, verified_selected_package
from corva.supervisor import read_durable_result
from corva.tasks import artifact_files, load_manifest, score_artifact
from corva.tasks.common import record_id
from corva.usage import sha256
from backend import digest

TASKS = ("cifar", "coco", "ade", "vqa")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def score_identity(evaluator):
    # COCO's console transcript contains elapsed timing (e.g. 0.00 vs 0.01 s).
    # Compare every structured metric/statistic/input hash, retaining the full
    # original and fresh stdout separately rather than requiring equal timing.
    return {key: value for key, value in evaluator.items() if key != "native_stdout"}


class ReadOnlyLedger:
    """Only the read methods needed by the existing receipt validators."""
    def __init__(self, root, config):
        self.root = Path(root).resolve()
        self.run_id = config["run_id"]
        self.manifest = config
        self.db = sqlite3.connect((self.root / "ledger.sqlite3").as_uri() + "?mode=ro", uri=True)
        self.db.execute("BEGIN")

    def operation(self, identifier):
        row = self.db.execute("SELECT role,request,receipt,state FROM operations WHERE id=? AND run_id=?",
                              (identifier, self.run_id)).fetchone()
        if row is None:
            return None
        request = json.loads(row[1])
        return {"operation_id": identifier, "run_id": self.run_id, "role": row[0],
                "request": request, "request_hash": sha256(request),
                "receipt": json.loads(row[2]) if row[2] else None, "state": row[3]}


def inventory(root):
    rows = []
    for config_file in sorted((root / "controller").glob("*/*/config.json")):
        launch = config_file.parent
        config = read(config_file)
        result_file = launch / "ledger/result.json"
        result = read(result_file) if result_file.exists() else {}
        states = {}
        failure_details = []
        last_generation_role = None
        if (launch / "ledger/ledger.sqlite3").exists():
            connection = sqlite3.connect((launch / "ledger/ledger.sqlite3").as_uri() + "?mode=ro", uri=True)
            try:
                states = dict(connection.execute("SELECT state,COUNT(*) FROM operations GROUP BY state"))
                finalized = connection.execute("SELECT COUNT(*) FROM finalizations").fetchone()[0] == 1
                for role, request in connection.execute("SELECT role,request FROM operations ORDER BY rowid"):
                    if "messages" in json.loads(request):
                        last_generation_role = role
                for (payload,) in connection.execute("SELECT payload FROM episodes ORDER BY round"):
                    decision = json.loads(payload).get("decision", {})
                    if decision.get("detail"):
                        failure_details.append({"reason": decision.get("reason"), "detail": decision["detail"]})
            finally:
                connection.close()
        else:
            finalized = False
        rows.append({"attempt": launch.parent.name, "task": launch.name, "run_id": config["run_id"],
                     "status": result.get("status", "not_finalized"), "selected_artifact": bool(result.get("result")),
                     "termination_reason": result.get("termination_reason"), "operation_states": states,
                     "last_generation_role": last_generation_role, "failure_details": failure_details,
                     "finalized": finalized, "config_sha256": digest(config_file),
                     "offline_result_exists": (launch / "offline/offline_result.json").exists()})
    return rows


def verify_inference(receipt_path, data, output, model_root, direct_receipt):
    receipt = read(receipt_path)
    require(receipt["kind"] == "actual_model_inference" and receipt["evaluation_labels_read"] is False,
            "Backend receipt must describe actual label-free model inference")
    require(receipt["program_sha256"] == digest(Path(__file__).parent / "backend.py"), "Backend program changed")
    require(receipt["input_spec_sha256"] == digest(data / "inputs.json"), "Inference inputs changed")
    for row in receipt["images"]:
        require(digest(data / row["file"]) == row["sha256"], "Inference image changed")
    for row in receipt["payload"]:
        require(digest(output / row["file"]) == row["sha256"], "Inference payload changed")
    for row in receipt["model_files"]:
        require(digest(model_root / row["file"]) == row["sha256"], "Inference model changed")
    for key in ("task", "count", "input_spec_sha256", "images", "model_files", "program_sha256", "payload"):
        require(receipt[key] == direct_receipt[key], "Controller/direct inference mismatch: " + key)
    return receipt


def verify_delivery(episode, package):
    """Bind a successful dispatch to the artifact produced in this round."""
    required = {"CurrentExecution", "PathOK", "SubmitOK", "OutOK"}
    for checks in (episode["checks"], package["metadata"]["checks"]):
        require(set(checks) == required and all(checks[k] is True for k in required),
                "Delivery checks failed")


def verify_task(root, task, attempt, snapshots):
    launch = root / "controller" / attempt / task
    config = read(launch / "config.json")
    # Use the precise source snapshot recorded for this attempt.
    repo = Path(__file__).resolve().parents[2]
    source_candidates = [repo] + sorted((root / "source_snapshots").glob("*"))
    frozen_source = None
    for candidate in source_candidates:
        names = {str(p.relative_to(candidate)) for p in (candidate / "corva").rglob("*.py")}
        if names == set(config["source_files_sha256"]) and all(
                digest(candidate / name) == expected for name, expected in config["source_files_sha256"].items()):
            frozen_source = candidate
            break
    require(frozen_source is not None, "Full original frozen implementation is unavailable or changed")
    if frozen_source == repo:
        validate_config(config)
    else:
        # Run the matching source's read-only config validator as well: a later
        # executor/prompt version must not invalidate an earlier retained run.
        code = ("import json,sys;sys.path.insert(0,sys.argv[1]);"
                "from corva.cli import validate_config;"
                "validate_config(json.load(open(sys.argv[2])))")
        subprocess.run([sys.executable, "-c", code, str(frozen_source), str(launch / "config.json")],
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), check=True, capture_output=True, text=True)
    model_path = str(Path(config["provider"]["model_path"]).resolve())
    if model_path not in snapshots:
        snapshots[model_path] = model_snapshot(model_path)
    require(snapshots[model_path]["sha256"] == config["provider"]["model_snapshot_hash"], "Controller checkpoint changed")
    selected, package = verified_selected_package(launch / "ledger")
    spec, dependencies = model_files(selected, "predictions.json")
    require(spec == package["metadata"]["model_bundle"], "Selected model bundle differs from metadata")
    for name, expected in config["sandbox"]["programs"][0]["dependencies"].items():
        require(digest(selected / name) == expected, "Selected dependency differs from fixed allowlist")
    ledger = ReadOnlyLedger(launch / "ledger", config)
    calls = []
    try:
        run = ledger.db.execute("SELECT manifest_hash,initial,spent,status FROM runs WHERE id=?", (config["run_id"],)).fetchone()
        require(run and run[0] == sha256(config) and json.loads(run[1]) == config["budget"], "Frozen config/budget differs from ledger")
        operation_ids = [r[0] for r in ledger.db.execute("SELECT id FROM operations WHERE run_id=? ORDER BY rowid", (config["run_id"],))]
        debits = {r[0]: json.loads(r[1]) for r in ledger.db.execute("SELECT operation_id,cost FROM operation_debits WHERE run_id=?", (config["run_id"],))}
        require(len(operation_ids) == len(set(operation_ids)) and set(operation_ids) == set(debits), "Operation/debit identity mismatch")
        costs = [0, 0]
        tool_count = 0
        for identifier in operation_ids:
            operation = ledger.operation(identifier)
            receipt = operation["receipt"]
            require(operation["state"] == "complete" and receipt is not None, "Incomplete original operation")
            require(receipt["request_id"] == identifier and receipt["role"] == operation["role"], "Operation receipt identity mismatch")
            require(debits[identifier] == receipt["cost"], "Debit differs from original usage")
            costs = [a + b for a, b in zip(costs, receipt["cost"])]
            if "messages" in operation["request"]:
                _generation_receipt(operation, receipt, config)
                require(receipt["program_sha256"] == config["source_files_sha256"]["corva/local_provider.py"], "Local provider program changed")
                require(receipt["model_files"] == snapshots[model_path]["files"], "Actual controller model snapshot mismatch")
                _, request, process = verified_supervised_receipt(ledger, identifier, ledger.root / "model-processes")
                require(process == receipt["process_receipt"], "Stored generation process differs from supervisor")
                output = _supervised_output(ledger, request["recovery"], process)
                original = read(request["argv"][request["argv"].index("--request") + 1])
                require(output["request_sha256"] == sha256(original), "Original model invocation changed")
                require(original["messages"] == operation["request"]["messages"] and
                        original["request_id"] == identifier and original["role"] == operation["role"] and
                        original["max_output_tokens"] == operation["request"]["limit"], "Original model input differs from ledger")
                require(output["text"] == receipt["output_text"], "Original generated text differs from receipt")
                require(process["executed"] and process["returncode"] == 0 and process["status"] == "completed", "Model process did not complete")
                calls.append({"operation_id": identifier, "role": operation["role"], "input_tokens": receipt["input_tokens"],
                              "output_tokens": receipt["output_tokens"], "finish_reason": receipt["finish_reason"],
                              "request_sha256": receipt["request_hash"], "response_sha256": receipt["response_hash"],
                              "elapsed_seconds": receipt["elapsed_seconds"]})
            else:
                require(receipt["request_hash"] == operation["request_hash"], "Tool/check request changed")
                result = receipt["result"]
                if operation["request"].get("tool") == "run_python":
                    _, _, process = verified_supervised_receipt(ledger, identifier, ledger.root / "tool-processes")
                    require(all(result.get(k) == v for k, v in process.items()), "Tool result differs from supervised process")
                    require(result["executed"] and result["returncode"] == 0 and
                            result["backend"] == "trusted_fixed_program" and result["security_sandbox"] is False,
                            "Real trusted visual inference did not complete")
                    require(result["realized_code_hash"] == digest(selected / "infer.py"), "Executed program differs from sealed program")
                    tool_count += 1
        require(costs == json.loads(run[2]), "Total spent differs from exactly-once debits")
        require({"evidence", "action", "worker"} <= {r["role"] for r in calls}, "Missing actual controller/worker generation")
        require(tool_count == 1, "This smoke should have exactly one actual visual inference dispatch")
        episodes = []
        for payload, expected in ledger.db.execute("SELECT payload,hash FROM episodes WHERE run_id=? ORDER BY round", (config["run_id"],)):
            episode = json.loads(payload)
            require(sha256(episode) == expected, "Episode digest changed")
            episodes.append(episode)
        require(len(episodes) == 1, "One-round smoke has an unexpected episode count")
        episode = episodes[0]
        verify_delivery(episode, package)
        dispatches = [json.loads(r[0]) for r in ledger.db.execute("SELECT payload FROM dispatches WHERE run_id=?", (config["run_id"],))]
        require(len(dispatches) == 1 and dispatches[0]["candidate"]["action_id"] == episode["decision"]["selected_id"], "Budget selection/dispatch mismatch")
        require(episode["budget_timing"]["model_calls"] == 0 and episode["budget_timing"]["generated_tokens"] == 0, "Budget must be deterministic in this implementation")
        final = read(ledger.root / "result.json")
        require(final["episode_chain_hash"] == sha256(episodes), "Final episode chain mismatch")
        require(final["balance"] == [a - b for a, b in zip(config["budget"], costs)], "Final balance mismatch")
    finally:
        ledger.db.close()
    scores = []
    partitions = {}
    image_hashes = {}
    for partition in ("validation", "test"):
        data = root / "samples/data" / task / partition
        manifest = load_manifest(data / "manifest.json")
        output = launch / ("workspace" if partition == "validation" else "offline")
        prediction = selected / "predictions.json" if partition == "validation" else output / "predictions.json"
        direct = root / "direct" / task / partition
        direct_receipt = read(direct / "predictions.json.inference.json")
        receipt = verify_inference(output / "predictions.json.inference.json", data, output,
                                   selected / "model", direct_receipt)
        actual_files = {p.relative_to(prediction.parent).as_posix(): digest(p) for p in artifact_files(manifest, prediction)}
        direct_files = {p.relative_to(direct).as_posix(): digest(p) for p in artifact_files(manifest, direct / "predictions.json")}
        require(actual_files == direct_files, "Controller/direct prediction bytes differ")
        score = score_artifact(manifest, prediction, root / "samples/private" / task / partition / "annotations.json",
                               questions_path=data / "questions.json" if task == "vqa" else None, offline_test=partition == "test")
        require(score["status"] == "scored" and score_identity(score["evaluator"]) ==
                score_identity(read(direct / "evaluation.json")["evaluator"]), "Fresh native/direct score mismatch")
        if partition == "test":
            offline = read(output / "offline_result.json")
            require(offline["selected_artifact"] == package["artifact_id"] and
                    score_identity(offline["evaluator"]) == score_identity(score["evaluator"]), "Offline score is not bound to selected artifact")
            inference = offline["inference"]
            process = read_durable_result(output / "processes", inference["operation_id"], request_hash=inference["request_hash"])
            require(all(inference.get(k) == v for k, v in process.items()), "Offline receipt differs from durable process")
            require(inference["executed"] and inference["returncode"] == 0 and inference["status"] == "completed", "Offline inference failed")
            argv = inference["argv"]
            require(Path(argv[argv.index("--model-root") + 1]).resolve() == selected.resolve(), "Offline inference used an unselected model")
            require(inference["realized_code_hash"] == digest(selected / "infer.py"), "Offline inference code differs from selection")
        partitions[partition] = {record_id(task, row) for row in manifest["records"]}
        image_hashes[partition] = {row["sha256"] for row in receipt["images"]}
        scores.append({"partition": partition, "count": receipt["count"], "evaluator": score["evaluator"],
                       "payload_sha256": actual_files, "direct_predictions_identical": True,
                       "fresh_score_matches_direct": True, "inference_receipt_sha256": digest(output / "predictions.json.inference.json")})
    require(not partitions["validation"] & partitions["test"] and not image_hashes["validation"] & image_hashes["test"], "Validation/test overlap")
    return {"task": task, "attempt": attempt, "run_id": config["run_id"], "status": "actual_controller_and_offline_inference_verified",
            "selected_artifact": package["artifact_id"], "checks": episode["checks"], "operation_count": len(operation_ids),
            "usage": {"tool_calls": costs[0], "generated_tokens": costs[1]}, "generation_calls": calls,
            "budget_decision": episode["decision"], "budget_timing": episode["budget_timing"],
            "model_snapshot_sha256": config["provider"]["model_snapshot_hash"], "controller_model": config["provider"]["model"],
            "frozen_core_files_sha256": sha256(config["source_files_sha256"]), "config_sha256": digest(launch / "config.json"),
            "frozen_source_location": "current_repository" if frozen_source == repo else frozen_source.relative_to(root).as_posix(),
            "current_repository_matches_frozen_source": frozen_source == repo,
            "source_files_sha256_verified": True, "operations_complete_and_debited_once": True,
            "score_comparison": "all structured evaluator fields; COCO native_stdout timing excluded from equality only",
            "scores": scores, "validation_test_ids_and_images_disjoint": True,
            "execution_backend": "trusted_fixed_program", "security_sandbox": False,
            "execution_backend": "mlx", "run_origin": "local_controller_smoke"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--task-attempt", action="append", required=True, metavar="TASK=ATTEMPT")
    parser.add_argument("--output", required=True)
    parser.add_argument("--require-current-source", action="store_true",
                        help="require every explicitly inspected successful launch to match the current core")
    args = parser.parse_args()
    mapping = dict(item.split("=", 1) for item in args.task_attempt)
    require(set(mapping) == set(TASKS) and len(args.task_attempt) == 4, "Specify exactly one attempt for each of the four tasks")
    root = Path(args.root).resolve()
    attempts = inventory(root)
    require(all(r["finalized"] and set(r["operation_states"]) <= {"complete"} for r in attempts), "Wait until all retained attempts are finalized before export")
    snapshots = {}
    observations = [verify_task(root, task, mapping[task], snapshots) for task in TASKS]
    if args.require_current_source:
        require(all(row["current_repository_matches_frozen_source"] for row in observations),
                "Selected launches do not all match the final current implementation")
    summary = {"kind": "actual_local_controller_execution_verification", "created_utc": datetime.now(timezone.utc).isoformat(),
               "all_four_tasks_verified": True, "explicit_inspected_attempts": mapping, "observations": observations,
               "all_attempt_inventory": attempts, "all_attempt_status_counts": dict(Counter(r["status"] for r in attempts)),
               "all_attempts_retained": True, "first_attempt_success_claim": False,
               "scientific_performance_estimate": False, "run_origin": "local_controller_smoke",
               "selection_scope": "Verify the specified attempt for each task and inventory all attempts.",
               "verification_scope": "Local receipt hashes, process bindings, neural inference and native task scoring.",
               "verifier_sha256": digest(__file__)}
    atomic_json(args.output, summary)
    print(json.dumps({"all_four_tasks_verified": True, "attempts": mapping, "all_attempt_status_counts": summary["all_attempt_status_counts"]}))


if __name__ == "__main__":
    main()
