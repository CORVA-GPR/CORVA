"""Small controlled fixtures test mechanics, not the reported benchmark runs."""
import copy
import importlib.util
import json
import pickle
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from corva.tasks import (ContractError, artifact_files, check_artifact,
                         index_dataset, load_manifest, prepare_manifests, score_artifact)
from corva.tasks.vqa_metric import consensus_accuracy, normalize_answer


def write(path, value):
    path.write_text(json.dumps(value))
    return path


def manifest(task, records, **extra):
    return {"schema_version": 1, "task": task, "partition": "validation", "records": records, **extra}


@pytest.fixture
def cifar(tmp_path):
    records = [{"split": "train", "index": 5}, {"split": "train", "index": 6}]
    m = manifest("cifar", records)
    p = write(tmp_path / "pred.json", [dict(records[1], label=7), dict(records[0], label=3)])
    g = write(tmp_path / "labels.json", [dict(records[0], label=3), dict(records[1], label=4)])
    return m, p, g


def test_cifar_identity_and_top1(cifar):
    m, p, g = cifar
    check = check_artifact(m, p)
    assert check["passed"] and not check["quality_evaluated"]
    result = score_artifact(m, p, g)
    assert result["status"] == "scored"
    assert result["evaluator"]["value"] == 50
    assert result["evaluator"]["correct"] == 1
    assert artifact_files(m, p) == [p]
    # Distinct official rows remain distinct even when their source pixels match.
    assert check["count"] == 2


@pytest.mark.parametrize("edit", [
    lambda rows: rows.pop(),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows[0].update(label=100),
    lambda rows: rows[0].update(label=-1),
    lambda rows: rows[0].update(label=1.0),
    lambda rows: rows[0].update(label=True),
    lambda rows: rows[0].update(index=-1),
    lambda rows: rows[0].update(split="validation"),
    lambda rows: rows[0].update(label=float("nan")),
])
def test_cifar_bad_artifacts(cifar, edit):
    m, p, g = cifar
    rows = json.loads(p.read_text())
    edit(rows)
    write(p, rows)
    assert not check_artifact(m, p)["passed"]
    assert score_artifact(m, p, g)["status"] == "rejected"


def test_labels_never_used_for_contract(cifar):
    m, p, g = cifar
    g.unlink()
    assert check_artifact(m, p)["passed"]
    result = score_artifact(m, p, g)
    assert result["status"] == "evaluation_error"
    assert result["internal_checks"]["passed"]


def test_test_labels_require_offline(cifar):
    m, p, g = cifar
    m["partition"] = "test"
    for record in m["records"]:
        record["split"] = "test"
    for path in (p, g):
        rows = json.loads(path.read_text())
        for row in rows:
            row["split"] = "test"
        write(path, rows)
    assert check_artifact(m, p)["passed"]
    with pytest.raises(ContractError, match="offline"):
        score_artifact(m, p, g)
    assert score_artifact(m, p, g, offline_test=True)["evaluator"]["value"] == 50
    m["partition"] = "train"
    with pytest.raises(ContractError):
        score_artifact(m, p, g)


def test_cifar_official_test_cannot_enter_validation(cifar):
    m, p, _ = cifar
    m["records"][0]["split"] = "test"
    assert not check_artifact(m, p)["passed"]


def test_public_manifest_rejects_labels_and_duplicate_keys(tmp_path):
    m = manifest("cifar", [{"split": "train", "index": 1, "label": 4}])
    with pytest.raises(ContractError, match="public"):
        load_manifest(m)
    p = tmp_path / "duplicate.json"
    p.write_text('{"schema_version":1,"schema_version":2}')
    with pytest.raises(ContractError, match="duplicate JSON"):
        load_manifest(p)


@pytest.fixture
def coco(tmp_path):
    images = [{"image_id": 8, "width": 10, "height": 8}, {"image_id": 3, "width": 10, "height": 8}]
    m = manifest("coco", images, category_ids=[1])
    det = {"image_id": 8, "category_id": 1, "bbox": [1, 2, 3, 4], "score": 0.9}
    artifact = {"frame": "original_xywh", "images": images[::-1], "detections": [det]}
    p = write(tmp_path / "det.json", artifact)
    labels = {"info": {}, "images": [{"id": row["image_id"], "width": 10, "height": 8} for row in images],
              "categories": [{"id": 1, "name": "object"}],
              "annotations": [{"id": 9, "image_id": 8, "category_id": 1,
                               "bbox": [1, 2, 3, 4], "area": 12, "iscrowd": 0}]}
    g = write(tmp_path / "coco_annotations.json", labels)
    return m, p, g


def test_coco_explicit_empty_image_coverage_and_no_row_order(coco):
    m, p, _ = coco
    assert check_artifact(m, p)["passed"]
    artifact = json.loads(p.read_text())
    artifact["images"].pop()
    write(p, artifact)
    assert not check_artifact(m, p)["passed"]


@pytest.mark.parametrize("field,value", [
    ("image_id", 99), ("category_id", 2), ("score", 1.01), ("score", float("inf")),
    ("bbox", [-1, 0, 1, 1]), ("bbox", [0, 0, 0, 1]),
    ("bbox", [0, 0, 20, 2]), ("bbox", [0, 0, float("nan"), 1]),
])
def test_coco_bad_detection(coco, field, value):
    m, p, _ = coco
    artifact = json.loads(p.read_text())
    artifact["detections"][0][field] = value
    write(p, artifact)
    assert not check_artifact(m, p)["passed"]


def test_coco_in_bounds_does_not_fix_declared_wrong_frame(coco):
    m, p, _ = coco
    artifact = json.loads(p.read_text())
    artifact["frame"] = "resized_xywh"
    artifact["detections"][0]["bbox"] = [0.5, 1, 1.5, 2]
    write(p, artifact)
    assert not check_artifact(m, p)["passed"]
    artifact["frame"] = "original_xywh"
    artifact["images"][0]["width"] = 5
    write(p, artifact)
    assert not check_artifact(m, p)["passed"]


@pytest.mark.skipif(importlib.util.find_spec("pycocotools") is None, reason="optional official COCO API not installed")
def test_coco_official_ap_and_empty_predictions(coco):
    m, p, g = coco
    result = score_artifact(m, p, g)
    assert result["status"] == "scored", result
    assert result["evaluator"]["value"] == pytest.approx(100)
    assert len(result["evaluator"]["iou_thresholds"]) == 10
    artifact = json.loads(p.read_text())
    artifact["detections"] = []
    write(p, artifact)
    result = score_artifact(m, p, g)
    assert result["status"] == "scored", result
    assert result["evaluator"]["value"] == 0


@pytest.fixture
def ade(tmp_path):
    records = [{"id": "a", "height": 2, "width": 3}, {"id": "b", "height": 1, "width": 2}]
    m = manifest("ade", records)
    # GT0 ignored; class3 predictions have no GT support, so do not add a mean term.
    masks = {"a_pred": [[1, 3, 150], [2, 1, 1]], "a_gt": [[1, 1, 0], [2, 2, 2]],
             "b_pred": [[2, 2]], "b_gt": [[2, 2]]}
    for name, data in masks.items():
        Image.fromarray(np.asarray(data, dtype=np.uint8)).save(tmp_path / f"{name}.png")
    p = write(tmp_path / "masks.json", [{"id": x, "mask": f"{x}_pred.png"} for x in ("a", "b")])
    g = write(tmp_path / "ground_truth.json", [{"id": x, "mask": f"{x}_gt.png"} for x in ("a", "b")])
    return m, p, g


def test_ade_global_positive_support_and_payload(ade):
    m, p, g = ade
    result = score_artifact(m, p, g)
    assert result["status"] == "scored", result
    native = result["evaluator"]
    # Global class1 TP1/(GT2+pred3-TP1)=1/4; class2 TP3/GT5=3/5.
    assert native["value"] == pytest.approx(42.5)
    assert native["positive_support_classes"] == 2
    assert native["nonvoid_pixels"] == 7
    assert set(native["per_class_iou"]) == {"1", "2"}
    assert len(artifact_files(m, p)) == 3
    receipt = check_artifact(m, p)
    Image.fromarray(np.ones((2, 3), dtype=np.uint8)).save(p.parent / "a_pred.png")
    assert receipt["payload_files"] != check_artifact(m, p)["payload_files"]


@pytest.mark.parametrize("data", [
    np.ones((1, 3), dtype=np.uint8), np.ones((2, 3, 3), dtype=np.uint8),
    np.zeros((2, 3), dtype=np.uint8), np.full((2, 3), 151, dtype=np.int16),
    np.ones((2, 3), dtype=float), np.full((2, 3), np.nan),
])
def test_ade_shape_dtype_class_rejection(ade, data):
    m, p, _ = ade
    np.save(p.parent / "bad.npy", data)
    rows = json.loads(p.read_text())
    rows[0]["mask"] = "bad.npy"
    write(p, rows)
    assert not check_artifact(m, p)["passed"]


def test_ade_paths_cannot_escape_package(ade, tmp_path):
    m, p, _ = ade
    rows = json.loads(p.read_text())
    rows[0]["mask"] = str(p.parent / "a_pred.png")
    write(p, rows)
    assert not check_artifact(m, p)["passed"]


@pytest.fixture
def vqa(tmp_path):
    records = [{"question_id": 1, "image_id": 9}, {"question_id": 2, "image_id": 9}]
    m = manifest("vqa", records)
    p = write(tmp_path / "answers.json", [dict(r, answer=a) for r, a in zip(records, ("The TWO!", "yes"))])
    q = write(tmp_path / "questions.json", {"questions": [dict(r, question="fixture") for r in records]})
    annotations = [dict(r, answers=[{"answer_id": i + 1, "answer": answer} for i, answer in enumerate(answers)])
                   for r, answers in zip(records, (["2"] * 3 + ["one"] * 7, ["yes"] * 10))]
    g = write(tmp_path / "vqa_annotations.json", {"annotations": annotations})
    return m, p, g, q


def test_vqa_official_normalization_leave_one_out(vqa):
    m, p, g, q = vqa
    result = score_artifact(m, p, g, questions_path=q)
    assert result["status"] == "scored", result
    assert result["evaluator"]["value"] == 95.0
    assert result["evaluator"]["per_question"] == {"1": 90.0, "2": 100.0}
    assert normalize_answer("A two, cats!") == "2 cats"
    assert normalize_answer("1,000.25") == "1000.25"
    assert normalize_answer("dont") == "don't"
    assert consensus_accuracy("yes", ["yes"] + ["no"] * 9) == pytest.approx(0.3)
    assert consensus_accuracy("yes", ["yes"] * 2 + ["no"] * 8) == pytest.approx(0.6)
    assert consensus_accuracy("two", ["2"] * 10) == 0  # literal official evaluator branch


@pytest.mark.parametrize("change", [
    lambda rows: rows.reverse(), lambda rows: rows.pop(),
    lambda rows: rows.append(rows[0]), lambda rows: rows[0].update(image_id=10),
    lambda rows: rows[0].update(answer=""), lambda rows: rows[0].update(question_id="1"),
])
def test_vqa_coverage_alignment_adapter_order(vqa, change):
    m, p, _, _ = vqa
    rows = json.loads(p.read_text())
    change(rows)
    write(p, rows)
    assert not check_artifact(m, p)["passed"]


def test_vqa_missing_questions_and_bad_human_ids(vqa):
    m, p, g, q = vqa
    assert score_artifact(m, p, g)["status"] == "evaluation_error"
    rows = json.loads(g.read_text())
    rows["annotations"][0]["answers"][0]["answer_id"] = 2
    write(g, rows)
    assert score_artifact(m, p, g, questions_path=q)["status"] == "evaluation_error"


def test_prepare_deterministic_disjoint_and_source_bound(tmp_path):
    records = [{"question_id": i, "image_id": 1} for i in range(12)]
    source = write(tmp_path / "records.json", {"records": records})
    config = write(tmp_path / "split.json", {"seed": 41, "counts": {"validation": 6, "test": 6}})
    a = prepare_manifests("vqa", source, config, tmp_path / "one")
    write(source, {"records": records[::-1]})
    b = prepare_manifests("vqa", source, config, tmp_path / "two")
    for part in a:
        assert Path(a[part]).read_bytes() == Path(b[part]).read_bytes()
    online, hidden = (load_manifest(a[x]) for x in ("validation", "test"))
    assert not set(r["question_id"] for r in online["records"]) & set(r["question_id"] for r in hidden["records"])
    assert online["provenance"]["kind"] == "user-supplied-split-configuration"
    assert set(r["image_id"] for r in online["records"]) == set(r["image_id"] for r in hidden["records"])
    with pytest.raises(ContractError, match="already exists"):
        prepare_manifests("vqa", source, config, tmp_path / "one")


def test_prepare_explicit_duplicate_split_ids(tmp_path):
    source = write(tmp_path / "records.json", {"records": [{"split": "train", "index": 0}]})
    config = write(tmp_path / "split.json", {"partitions": {"validation": ["train:0"], "test": ["train:0"]}})
    with pytest.raises(ContractError, match="overlapping"):
        prepare_manifests("cifar", source, config, tmp_path / "out")


def test_real_cli_score_and_json_receipt(cifar, tmp_path):
    m, p, g = cifar
    mpath = write(tmp_path / "manifest.json", m)
    script = Path(__file__).resolve().parents[1] / "eval/run_cifar.py"
    result = subprocess.run([sys.executable, str(script), "score", "--manifest", str(mpath),
                             "--artifact", str(p), "--annotations", str(g), "--topk", "1"],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["evaluator"]["value"] == 50.0


def test_native_cifar_index_preserves_rows_and_separates_labels(tmp_path, monkeypatch):
    from corva.tasks import datasets
    # Native-shaped controlled fixture; production counts remain 50k/10k.
    monkeypatch.setattr(datasets, "CIFAR_COUNTS", {"train": 3, "test": 2})
    pixels = np.arange(3 * 3072, dtype=np.uint8).reshape(3, 3072)
    native = {b"data": pixels, b"fine_labels": [3, 7, 99],
              b"coarse_labels": [0, 0, 1], b"filenames": [b"same.png"] * 3}
    source = tmp_path / "train"
    source.write_bytes(pickle.dumps(native, protocol=2))
    result = index_dataset("cifar", tmp_path / "indexed", source=source, source_split="train")
    public = json.loads(Path(result["records"]).read_text())
    labels = json.loads(Path(result["annotations"]).read_text())
    image_input = np.load(result["images"], allow_pickle=False)
    assert public["records"] == [{"split": "train", "index": i} for i in range(3)]
    assert [row["label"] for row in labels] == [3, 7, 99]
    assert "label" not in public["records"][0]
    assert image_input.shape == (3, 32, 32, 3)
    assert np.array_equal(image_input.transpose(0, 3, 1, 2).reshape(3, 3072), pixels)
    cfg = write(tmp_path / "split.json", {"partitions": {"train": ["train:0", "train:2"],
                                                         "validation": ["train:1"]}})
    prepared = prepare_manifests("cifar", result["records"], cfg, tmp_path / "manifests")
    pred = write(tmp_path / "p.json", [{"split": "train", "index": 1, "label": 7}])
    assert score_artifact(prepared["validation"], pred, result["annotations"])["evaluator"]["value"] == 100
    assert json.loads(Path(result["receipt"]).read_text())["kind"] == "new-native-source-index"


def test_native_cifar_no_silent_subset_rebasing(tmp_path):
    source = tmp_path / "train"
    source.write_bytes(pickle.dumps({b"fine_labels": [3], b"data": np.zeros((1, 3072), dtype=np.uint8)}, protocol=2))
    with pytest.raises(ContractError, match="50000"):
        index_dataset("cifar", tmp_path / "indexed", source=source, source_split="train")
    assert not (tmp_path / "indexed").exists()


def test_native_cifar_blocks_arbitrary_pickle_globals(tmp_path):
    import os
    marker = tmp_path / "must-not-exist"

    class Malicious:
        def __reduce__(self):
            return os.system, (f"touch {marker}",)

    source = tmp_path / "evil"
    source.write_bytes(pickle.dumps(Malicious(), protocol=2))
    with pytest.raises(ContractError, match="blocked pickle global"):
        index_dataset("cifar", tmp_path / "indexed", source=source, source_split="train")
    assert not marker.exists()


def test_native_coco_index_geometry_categories_and_cli(coco, tmp_path):
    _, _, labels = coco
    script = Path(__file__).resolve().parents[1] / "eval/run_coco.py"
    result = subprocess.run([sys.executable, str(script), "index", "--source", str(labels),
                             "--out-dir", str(tmp_path / "indexed")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    paths = json.loads(result.stdout)
    public = json.loads(Path(paths["records"]).read_text())
    assert public["category_ids"] == [1]
    assert public["records"] == [{"image_id": 8, "height": 8, "width": 10},
                                 {"image_id": 3, "height": 8, "width": 10}]
    assert "annotations" not in public
    assert json.loads(Path(paths["annotations"]).read_text()) == json.loads(labels.read_text())


def test_native_coco_rejects_bad_join_and_duplicates(coco, tmp_path):
    _, _, labels = coco
    data = json.loads(labels.read_text())
    data["annotations"][0]["image_id"] = 99
    write(labels, data)
    with pytest.raises(ContractError, match="unknown image"):
        index_dataset("coco", tmp_path / "indexed", source=labels)
    data["annotations"][0]["image_id"] = 8
    data["images"].append(data["images"][0])
    write(labels, data)
    with pytest.raises(ContractError, match="duplicate"):
        index_dataset("coco", tmp_path / "indexed", source=labels)


def test_native_ade_index_references_original_masks_without_copy(tmp_path):
    images, labels = tmp_path / "native_images", tmp_path / "native_annotations"
    images.mkdir(); labels.mkdir()
    Image.new("RGB", (3, 2)).save(images / "ADE_val_1.jpg")
    gt = np.array([[0, 1, 2], [2, 1, 2]], dtype=np.uint8)
    Image.fromarray(gt).save(labels / "ADE_val_1.png")
    result = index_dataset("ade", tmp_path / "indexed", images_dir=images, masks_dir=labels)
    public = json.loads(Path(result["records"]).read_text())
    ground = json.loads(Path(result["annotations"]).read_text())
    assert public["records"] == [{"id": "ADE_val_1", "height": 2, "width": 3}]
    assert Path(ground["mask_root"]) == labels
    assert not list((tmp_path / "indexed").glob("*.png"))
    pred = np.maximum(gt, 1)
    Image.fromarray(pred).save(tmp_path / "prediction.png")
    package = write(tmp_path / "pred.json", [{"id": "ADE_val_1", "mask": "prediction.png"}])
    m = manifest("ade", public["records"])
    assert score_artifact(m, package, result["annotations"])["evaluator"]["value"] == 100
    assert np.array_equal(np.asarray(Image.open(labels / "ADE_val_1.png")), gt)


def test_native_ade_rejects_shape_and_missing_mask(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir(); labels.mkdir()
    Image.new("RGB", (3, 2)).save(images / "a.jpg")
    Image.fromarray(np.ones((1, 3), dtype=np.uint8)).save(labels / "a.png")
    with pytest.raises(ContractError, match="shape"):
        index_dataset("ade", tmp_path / "indexed", images_dir=images, masks_dir=labels)
    (labels / "a.png").rename(labels / "b.png")
    with pytest.raises(ContractError, match="coverage"):
        index_dataset("ade", tmp_path / "indexed", images_dir=images, masks_dir=labels)


def test_native_vqa_index_join_and_direct_scoring(vqa, tmp_path):
    _, predictions, labels, questions = vqa
    result = index_dataset("vqa", tmp_path / "indexed", questions_path=questions, annotations_path=labels)
    public = json.loads(Path(result["records"]).read_text())
    assert public["records"] == [{"question_id": 1, "image_id": 9}, {"question_id": 2, "image_id": 9}]
    config = write(tmp_path / "split.json", {"partitions": {"validation": ["1", "2"]}})
    prepared = prepare_manifests("vqa", result["records"], config, tmp_path / "manifests")
    score = score_artifact(prepared["validation"], predictions, result["annotations"], questions_path=result["questions"])
    assert score["evaluator"]["value"] == 95
    assert json.loads(Path(result["questions"]).read_text()) == json.loads(questions.read_text())


def test_native_vqa_rejects_annotation_question_mismatch(vqa, tmp_path):
    _, _, labels, questions = vqa
    data = json.loads(labels.read_text())
    data["annotations"][0]["image_id"] = 10
    write(labels, data)
    with pytest.raises(ContractError, match="inconsistent image"):
        index_dataset("vqa", tmp_path / "indexed", questions_path=questions, annotations_path=labels)


def test_native_index_never_overwrites(coco, tmp_path):
    _, _, labels = coco
    out = tmp_path / "indexed"
    index_dataset("coco", out, source=labels)
    with pytest.raises(ContractError, match="already exists"):
        index_dataset("coco", out, source=labels)
