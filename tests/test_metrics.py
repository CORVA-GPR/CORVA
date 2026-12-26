"""Test event timing and missingness using actual durable Writer transitions."""
import json
from pathlib import Path
import statistics

import pytest

from corva.files import file_digest
from corva.metrics import aggregate_rows, read_run_metrics
from corva.usage import AuditIncomplete, sha256
from corva.writer import Writer


def config(tmp_path):
    manifest = tmp_path / "task.json"
    manifest.write_text(json.dumps({"schema_version": 1, "task": "cifar", "partition": "validation",
                                    "records": [{"split": "train", "index": 0}]}))
    return {"run_id": "metrics-test", "run_directory": str(tmp_path / "ledger"),
            "task_manifest": str(manifest), "manifest": {"quality_threshold": 78.0},
            "budget": [100, 1000]}


def add_round(writer, tmp_path, index, tokens, validation_score=None, failed=False):
    op = f"{writer.run_id}:{index}:worker"
    writer.begin_operation(op, "worker", {"round": index})
    writer.finish_operation(op, {"cost": [1, tokens], "input_tokens": 3})
    candidate = {"_key": "task-target", "_revision": f"revision{index}"}
    attempt = writer.reserve_dispatch(index, candidate, "empirical", [0, 0])
    checks = {"PathOK": validation_score is not None, "SubmitOK": validation_score is not None, "OutOK": not failed}
    episode = {"run_id": writer.run_id, "round": index, "execution": {"status": "tool_error" if failed else "success"},
               "checks": checks, "usage_receipts": [op]}
    package = None
    if validation_score is not None:
        workspace = tmp_path / "workspace"; workspace.mkdir(exist_ok=True)
        (workspace / "predictions.json").write_text(json.dumps({"round": index}))
        package = writer.package(workspace, ["predictions.json"], validation_score,
                                 {"run_id": writer.run_id, "round": index, "attempt_id": attempt, "checks": checks})
    writer.settle(episode, package)
    return package


def finish(writer):
    writer.finalize({"status": "round_limit" if writer.best_accepted() else "stopped_no_submission",
                     "result": writer.best_accepted()})
    writer.close()


def receipt(package, value, *, unrounded=None, status="scored"):
    return {"selected_artifact": package["artifact_id"], "status": status,
            "task": "cifar", "partition": "test", "internal_checks": {"passed": True},
            "evaluator": {"value": value, **({"unrounded_value": unrounded} if unrounded is not None else {})}}


def write_final_score(config, payload):
    directory = Path(config["run_directory"]).parent / "offline"
    directory.mkdir(exist_ok=True)
    (directory / "offline_result.json").write_text(json.dumps(payload))


def write_incumbent_scores(config, pairs):
    root = Path(config["run_directory"])
    directory = root.parent / "offline"; directory.mkdir(exist_ok=True)
    rows = []
    for index, (package, value) in enumerate(pairs):
        path = directory / f"incumbent-{index}.json"
        path.write_text(json.dumps(receipt(package, value)))
        rows.append({"artifact_id": package["artifact_id"], "receipt_path": path.name,
                     "receipt_sha256": file_digest(path)})
    final = json.loads((root / "result.json").read_text())
    index = {"schema_version": 1, "run_id": config["run_id"],
             "episode_chain_hash": final["episode_chain_hash"], "evaluations": rows}
    (directory / "incumbent_scores.json").write_text(json.dumps(index))


def test_first_acceptance_includes_failed_work_and_is_distinct_from_promotion(tmp_path):
    c = config(tmp_path); writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    add_round(writer, tmp_path, 0, 100)
    package = add_round(writer, tmp_path, 1, 200, 81.0, failed=True)
    add_round(writer, tmp_path, 2, 300, 82.0)
    finish(writer)
    row = read_run_metrics(c)
    assert row["ever_valid"] is True and row["fvb"] == 30.0
    assert row["generated_tokens"] == 600 and row["fvb_status"] == "observed"
    assert row["qualified"] is None and row["valid"] is None
    assert row["delivery_valid"] is True
    assert row["incumbents"][0]["artifact_id"] == package["artifact_id"]


def test_final_score_cannot_fill_retrospective_fqb_or_round_qualification(tmp_path):
    c = config(tmp_path); writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    first = add_round(writer, tmp_path, 0, 100, 80.0)
    second = add_round(writer, tmp_path, 1, 200, 81.0)
    finish(writer)
    write_final_score(c, receipt(second, 78.0, unrounded=77.999))
    row = read_run_metrics(c)
    assert row["qualified"] is False and row["offline_quality"] == 77.999
    assert row["fqb"] is None and row["fqb_status"] == "missing_incumbent_evaluation"
    write_incumbent_scores(c, [(first, 79.0), (second, 77.999)])
    row = read_run_metrics(c)
    assert row["fqb"] == 10.0  # An earlier incumbent qualified; the final one did not.


def test_fqb_does_not_use_validation_loser_or_skip_earlier_unknown_incumbent(tmp_path):
    c = config(tmp_path); writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    first = add_round(writer, tmp_path, 0, 100, 80.0)
    loser = add_round(writer, tmp_path, 1, 100, 79.0)
    last = add_round(writer, tmp_path, 2, 100, 81.0)
    finish(writer)
    write_incumbent_scores(c, [(loser, 100.0), (last, 85.0)])
    row = read_run_metrics(c)
    assert row["fqb"] is None
    assert [r["artifact_id"] for r in row["incumbents"]] == [first["artifact_id"], last["artifact_id"]]
    write_incumbent_scores(c, [(first, 70.0), (loser, 100.0), (last, 85.0)])
    assert read_run_metrics(c)["fqb"] == 30.0


def test_no_event_penalty_requires_complete_launch(tmp_path):
    c = config(tmp_path)
    assert read_run_metrics(c)["fvb"] is None
    writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    add_round(writer, tmp_path, 0, 50)
    assert read_run_metrics(c)["ever_valid"] is None
    finish(writer)
    row = read_run_metrics(c)
    assert row["qualified"] is False and row["ever_valid"] is False
    assert row["fvb"] == row["fqb"] == 100.0
    assert row["fqb_status"] == "confirmed_no_event"


def test_unreconciled_call_is_unknown_not_no_event(tmp_path):
    c = config(tmp_path); writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    writer.begin_operation(f"{writer.run_id}:0:evidence", "evidence", {})
    writer.finalize({"status": "audit_incomplete", "result": None}); writer.close()
    row = read_run_metrics(c)
    assert all(row[k] is None for k in ("qualified", "ever_valid", "fvb", "fqb", "generated_tokens"))
    assert row["usage_complete"] is False


def test_evaluator_failure_preserves_passed_validity_but_not_qualification(tmp_path):
    c = config(tmp_path); writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    package = add_round(writer, tmp_path, 0, 100, 80.0); finish(writer)
    write_final_score(c, receipt(package, None, status="evaluation_error"))
    row = read_run_metrics(c)
    assert row["valid"] is True and row["qualified"] is None


def test_modified_incumbent_receipt_or_wrong_population_is_rejected(tmp_path):
    c = config(tmp_path); writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    package = add_round(writer, tmp_path, 0, 100, 80.0); finish(writer)
    write_incumbent_scores(c, [(package, 81.0)])
    path = tmp_path / "offline" / "incumbent-0.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="hash changed"):
        read_run_metrics(c)
    bad = receipt(package, 85.0); bad["partition"] = "validation"
    write_final_score(c, bad)
    with pytest.raises(ValueError, match="test partition"):
        read_run_metrics(c)


def test_pooled_counts_and_sd_use_complete_task_averaged_seed_blocks():
    rows = []
    values = [[True, True, True, False], [True, False, False, False]]
    for seed, block in enumerate(values):
        for task, qualified in zip(("cifar", "coco", "ade", "vqa"), block):
            rows.append({"variant": "corva", "seed": seed, "task": task,
                         "qualified": qualified, "valid": True, "ever_valid": True,
                         "fvb": 10.0 if seed == 0 else 30.0, "fqb": 50.0})
    summary = aggregate_rows(rows)["corva"]
    assert summary["pooled"]["Q"]["count"] == 4
    assert summary["pooled"]["Q"]["denominator"] == 8
    assert summary["summaries"]["qualified"]["mean"] == 50.0
    assert summary["summaries"]["qualified"]["sample_sd"] == statistics.stdev([75, 25])
    rows[-1]["qualified"] = None
    partial = aggregate_rows(rows)["corva"]
    assert partial["pooled"]["Q"]["count"] is None
    assert partial["pooled"]["Q"]["observed_count"] == 4
    assert partial["summaries"]["qualified"]["mean"] is None
    assert partial["summaries"]["qualified"]["available_block_mean"] == 75


def test_metrics_read_actual_controller_ledger_and_native_offline_receipt(tmp_path):
    from corva.runtime import Controller
    from corva.tasks import score_artifact
    from test_runtime import config as runtime_config, ScriptedProvider, LocalTestTools
    c, predictions = runtime_config(tmp_path)
    control = Controller(c, ScriptedProvider(predictions), LocalTestTools(c["workspace"]))
    output = control.run()
    control.writer.close()
    selected = output["result"]["artifact_id"]
    test_manifest = json.loads(Path(c["task_manifest"]).read_text())
    test_manifest["partition"] = "test"
    test_manifest["records"] = [dict(r, split="test") for r in test_manifest["records"]]
    test_predictions = tmp_path / "test-predictions.json"
    test_labels = tmp_path / "test-labels.json"
    test_predictions.write_text(json.dumps([dict(r, split="test") for r in predictions]))
    test_labels.write_text(test_predictions.read_text())
    scored = score_artifact(test_manifest, test_predictions, test_labels, offline_test=True)
    scored["selected_artifact"] = selected
    write_final_score(c, scored)
    row = read_run_metrics(c)
    assert row["qualified"] is True and row["valid"] is True and row["ever_valid"] is True
    assert row["fvb"] == pytest.approx(100 * 20 / 128000)
    assert row["generated_tokens"] == 30
    assert row["fqb"] is None  # The separate incumbent evidence is still required.


def test_metric_threshold_and_task_identity_are_bound_to_original_configuration(tmp_path):
    from copy import deepcopy
    c = config(tmp_path); writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    package = add_round(writer, tmp_path, 0, 100, 80.0); finish(writer)
    write_final_score(c, receipt(package, 77.0))
    changed = deepcopy(c); changed["manifest"]["quality_threshold"] = 70.0
    with pytest.raises(AuditIncomplete, match="durable launch manifest"):
        read_run_metrics(changed)


def test_incumbent_index_rejects_mixed_source_bindings_and_marks_legacy(tmp_path):
    c = config(tmp_path); writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    package = add_round(writer, tmp_path, 0, 100, 80.0); finish(writer)
    write_incumbent_scores(c, [(package, 81.0)])
    assert read_run_metrics(c)["fqb_evidence_binding"] == "legacy_artifact_only"
    path = tmp_path / "offline" / "incumbent_scores.json"
    index = json.loads(path.read_text())
    binding = {"run_id": c["run_id"], "run_manifest_sha256": sha256(c),
               "episode_chain_hash": index["episode_chain_hash"], "annotation_sha256": "population-A"}
    index["source_binding"] = binding
    original = tmp_path / "offline" / "incumbent-0.json"
    scored = json.loads(original.read_text())
    scored["source_binding"] = dict(binding, annotation_sha256="population-B")
    original.write_text(json.dumps(scored))
    index["evaluations"][0]["receipt_sha256"] = file_digest(original)
    path.write_text(json.dumps(index))
    with pytest.raises(AuditIncomplete, match="artifact/source bindings"):
        read_run_metrics(c)
    index["source_binding"]["run_manifest_sha256"] = "another-launch"
    path.write_text(json.dumps(index))
    with pytest.raises(AuditIncomplete, match="another sealed launch"):
        read_run_metrics(c)
