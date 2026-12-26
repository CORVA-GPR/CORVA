"""Boundary cases for delivery checks, offline scoring and seed summaries."""
import json
from pathlib import Path

import pytest
from PIL import Image

from corva.cli import verify_validation_inputs
from corva.metrics import aggregate_rows, paired_statistics, read_run_metrics
from corva.runtime import Controller
from corva.submission import offline_score_incumbents
from corva.tasks import ContractError, check_artifact, load_manifest, score_artifact
from corva.tasks.protocol import annotation_snapshot, qualifies
from corva.usage import AuditIncomplete
from corva.writer import Writer
from test_incumbent_scoring import fixture, IMAGE
from test_metrics import config as metrics_config
from test_runtime import config as runtime_config, LocalTestTools, ScriptedProvider


def _write(path, content):
    path.write_text(json.dumps(content))
    return path


@pytest.mark.parametrize("extra", [{"answers": [3]}, {"provenance": {"labels": [3]}}])
def test_no_private_fields_in_worker_or_inference_manifest(extra):
    with pytest.raises(ContractError, match="public"):
        load_manifest(dict(task="cifar", partition="test", schema_version=1,
                           records=[dict(split="test", index=0)], **extra))


@pytest.mark.parametrize("native_index", [True, False])
def test_ade_sidecar_masks_are_private_and_frozen(tmp_path, native_index):
    manifest = dict(task="ade", partition="validation", schema_version=1,
                    records=[dict(id="sample", height=2, width=2)])
    private = tmp_path / "private"
    private.mkdir()
    mask = private / "sample.png"
    Image.new("L", (2, 2), 7).save(mask)
    records = [dict(id="sample", mask="sample.png" if native_index else "private/sample.png")]
    labels = _write(tmp_path / "labels.json",
                    dict(schema_version=1, task="ade", mask_root="private", records=records)
                    if native_index else records)
    with pytest.raises(ContractError, match="outside"):
        annotation_snapshot(manifest, labels, excluded_roots=[private])
    snapshot = annotation_snapshot(manifest, labels)
    assert set(snapshot) == {"annotations", "mask:sample"}
    cfg = dict(validation_annotations=labels, validation_annotation_files=snapshot,
               dataset_root=tmp_path / "images", workspace=tmp_path / "workspace",
               run_directory=tmp_path / "ledger")
    verify_validation_inputs(cfg, manifest)
    Image.new("L", (2, 2), 8).save(mask)
    with pytest.raises(ValueError, match="masks changed"):
        verify_validation_inputs(cfg, manifest)


def test_coco_numeric_overflow_fails_delivery_instead_of_crashing(tmp_path):
    row = dict(image_id=5, width=100, height=100)
    m = dict(task="coco", partition="validation", schema_version=1, records=[row], category_ids=[7])
    det = dict(image_id=5, category_id=7, bbox=[0, 0, 1, 10**500], score=.5)
    output = _write(tmp_path / "detection.json",
                    dict(images=[row], detections=[det], frame="original_xywh"))
    assert check_artifact(m, output)["passed"] is False


def test_vqa_inclusive_threshold_has_exact_tenths(tmp_path):
    counts = [2] * 18 + [4, 0]  # 11.8 total credit over 20 questions
    records = [dict(question_id=i, image_id=i // 2) for i in range(len(counts))]
    manifest = dict(task="vqa", schema_version=1, partition="test", records=records)
    predictions = _write(tmp_path / "predictions.json", [dict(r, answer="yes") for r in records])
    questions = _write(tmp_path / "questions.json",
                       {"questions": [dict(r, question="Visible?") for r in records]})
    annotations = _write(tmp_path / "annotations.json", {"annotations": [
        dict(row, answers=[dict(answer_id=j + 1, answer="yes" if j < n else "no")
                           for j in range(10)]) for row, n in zip(records, counts)]})
    for order in (records, list(reversed(records))):
        result = score_artifact(dict(manifest, records=order), predictions, annotations,
                                questions_path=questions, offline_test=True)
        assert result["evaluator"]["unrounded_value"] == 59.0
        assert qualifies("vqa", result["evaluator"]["unrounded_value"])


def test_only_hashed_model_files_reach_inference(tmp_path, monkeypatch):
    cfg, manifest, data, labels, packages, calls = fixture(tmp_path, monkeypatch)
    root = Path(cfg["run_directory"])
    (root / "artifacts" / packages[-1]["artifact_id"] / "unexpected.py").write_text("# new import")
    with pytest.raises(AuditIncomplete, match="Unsealed"):
        offline_score_incumbents(root, manifest, data, labels, sandbox={"image": IMAGE})
    assert not calls


def test_resuming_cannot_replace_original_incumbent_score_by_an_edited_final(tmp_path, monkeypatch):
    cfg, manifest, data, labels, _, calls = fixture(tmp_path, monkeypatch)
    args = (cfg["run_directory"], manifest, data, labels)
    kwargs = {"sandbox": {"image": IMAGE}}
    first = offline_score_incumbents(*args, **kwargs)
    index = tmp_path / "offline" / "incumbent_scores.json"
    original = index.read_bytes()
    assert first == offline_score_incumbents(*args, **kwargs)
    assert index.read_bytes() == original
    final = index.with_name("offline_result.json")
    changed = json.loads(final.read_text())
    changed["evaluator"]["value"] = 100
    _write(final, changed)
    with pytest.raises(AuditIncomplete, match="indexed incumbent"):
        offline_score_incumbents(*args, **kwargs)
    assert index.read_bytes() == original and len(calls) == 2


@pytest.mark.parametrize("field,value", [("count", True), ("metric", "miou"), ("scale", None)])
def test_bound_score_requires_the_checked_metric_and_full_count(tmp_path, monkeypatch, field, value):
    cfg, manifest, data, labels, _, _ = fixture(tmp_path, monkeypatch)
    offline_score_incumbents(cfg["run_directory"], manifest, data, labels, sandbox={"image": IMAGE})
    final = tmp_path / "offline" / "offline_result.json"
    changed = json.loads(final.read_text())
    changed["evaluator"][field] = value
    _write(final, changed)
    with pytest.raises(AuditIncomplete, match="metric or population"):
        read_run_metrics(cfg)


def test_separate_internal_validation_and_test_native_cohorts():
    rows = [
        dict(variant="corva", seed=1, task="cifar", delivery_valid=True,
             validation_quality=95., valid=False, offline_quality=None),
        dict(variant="corva", seed=2, task="cifar", delivery_valid=True,
             validation_quality=87., valid=True, offline_quality=79.),
        dict(variant="corva", seed=3, task="cifar", delivery_valid=False,
             validation_quality=None, valid=False, offline_quality=None),
    ]
    report = aggregate_rows(rows)["corva"]
    assert report["validation_by_task"]["cifar"]["n"] == 2
    assert report["validation_by_task"]["cifar"]["mean"] == 91
    assert report["native_by_task"]["cifar"]["n"] == 1
    assert report["native_by_task"]["cifar"]["mean"] == 79


def test_sealed_wall_and_allocation_time_exclude_later_scoring(tmp_path):
    cfg, truth = runtime_config(tmp_path)
    control = Controller(cfg, ScriptedProvider(truth), LocalTestTools(cfg["workspace"]))
    try:
        result = control.run()
    finally:
        control.writer.close()
    row = read_run_metrics(cfg)
    assert row["online_wall_seconds"] == result["resources"]["online_wall_seconds"] > 0
    assert row["online_wall_hours"] == row["online_wall_seconds"] / 3600
    assert row["gpu_allocation_hours"] == row["gpu_allocation_seconds"] == 0
    assert read_run_metrics(cfg)["online_wall_seconds"] == row["online_wall_seconds"]


def test_paired_elapsed_resource_summary_uses_seed_means(tmp_path):
    rows = []
    for seed, a, b in [(1, 1, 4), (2, 3, 6)]:
        for arm, hours in (("corva", a), ("mono2", b)):
            root = tmp_path / f"{arm}-{seed}"
            root.mkdir()
            cfg = metrics_config(root)
            writer = Writer(cfg["run_directory"], cfg["run_id"], cfg, cfg["budget"])
            writer.finalize(dict(status="stopped_no_submission", result=None,
                                 resources=dict(online_wall_seconds=hours * 3600,
                                                gpu_allocation_seconds=hours * 3600)))
            writer.close()
            rows.append(dict(read_run_metrics(cfg), variant=arm, seed=seed, task="cifar"))
    paired = paired_statistics(rows)["corva"]["resources"]
    aggregate = aggregate_rows(rows)["corva"]["summaries"]
    for metric in ("gpu_allocation_hours", "online_wall_hours"):
        assert paired[metric]["mean_difference"] == -3
        assert paired[metric]["normalized_percent"] == 40
        assert aggregate[metric]["mean"] == 2


def test_coco_relabel_and_inverse_mapping(tmp_path):
    """Synthetic half-scale trace with fractional box dimensions."""
    from corva.tasks.geometry import check_resize
    from corva.tasks.checks import validate

    row = dict(image_id=42, width=640, height=480)
    manifest = dict(schema_version=1, task="coco", partition="validation",
                    category_ids=[1], records=[row])
    trace = dict(input_size_wh=[640, 480], output_size_wh=[320, 240],
                 scale_xy=["0.5", "0.5"], encoded_box_xywh=["10.25", "12.0", "48.125", "30.5"])
    resized = [float(v) for v in trace["encoded_box_xywh"]]
    original = [20.5, 24, 96.25, 61]
    check = check_resize(resized, trace)
    assert check["inverse_xywh"] == pytest.approx(original)
    assert check["max_transform_residual_px"] == pytest.approx(48.125)
    assert check["transform_consistency"] is False
    assert check_resize(original, trace)["max_transform_residual_px"] == 0
    detection = dict(image_id=row["image_id"], category_id=1, score=.8, bbox=resized)
    output = tmp_path / "predictions.json"
    artifact = dict(frame="original_xywh", images=[row], detections=[detection])
    # Both original and half-scale boxes fit in the exported image dimensions.
    # Only a retained transform supplies enough information to distinguish them.
    assert check_artifact(manifest, _write(output, artifact))["passed"]
    detection["resize_trace"] = trace
    rejected = check_artifact(manifest, _write(output, artifact))
    assert not rejected["passed"] and "48.125" in rejected["checks"][0]["reason"]
    detection["bbox"] = original
    assert check_artifact(manifest, _write(output, artifact))["passed"]
    payload, _ = validate(manifest, output)
    assert "resize_trace" not in payload[0]
    assert payload[0]["bbox"] == original


@pytest.mark.parametrize("edit", [
    {"scale_xy": [0, .25]}, {"scale_xy": [.5, .5]}, {"scale_xy": ["nan", .25]},
    {"crop_xywh": [0, 0, 4, 4]}, {"padding_ltrb": [1, 0, 0, 0]},
    {"operation": "letterbox"}, {"input_size_wh": [100, 100]},
    {"encoded_box_xywh": [0, 0, 100, 1000]},
])
def test_coco_trace_cannot_hide_frame_or_transform_mismatches(edit):
    from corva.tasks.geometry import check_resize

    trace = dict(input_size_wh=[100, 200], output_size_wh=[50, 50], scale_xy=[.5, .25],
                 encoded_box_xywh=[3, 5, 10, 20])
    check = check_resize([6, 20, 20, 80], trace, image_size_wh=(100, 200))
    assert check["transform_consistency"]
    with pytest.raises(ContractError):
        check_resize([6, 20, 20, 80], dict(trace, **edit), image_size_wh=(100, 200))


def test_fqb_keeps_the_test_population_when_final_export_is_missing(tmp_path, monkeypatch):
    cfg, manifest, data, labels, _, calls = fixture(tmp_path, monkeypatch)
    args = (cfg["run_directory"], manifest, data, labels)
    offline_score_incumbents(*args, sandbox={"image": IMAGE})
    cohort = read_run_metrics(cfg)["test_population_hash"]
    (tmp_path / "offline" / "offline_result.json").unlink()
    row = read_run_metrics(cfg)
    assert row["fqb"] == 1 and row["test_population_hash"] == cohort and cohort
    assert row["qualified"] is None
    left = dict(row, seed=5, task="cifar", variant="corva")
    right = dict(left, variant="mono2", test_population_hash="other")
    with pytest.raises(ValueError, match="populations differ"):
        paired_statistics([left, right])
    offline_score_incumbents(*args, sandbox={"image": IMAGE})
    assert read_run_metrics(cfg)["qualified"] is False and len(calls) == 2
