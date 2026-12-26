"""Task-specific partitions, annotation snapshots and quality thresholds."""
from pathlib import Path

from .common import (contained_file, finite, index_records, load_manifest,
                     read_json, require, sha256)

CORE_THRESHOLDS = {"cifar": 78.0, "coco": 33.0, "ade": 38.0, "vqa": 59.0}
CORE_METRICS = {"cifar": "top1_accuracy", "coco": "bbox_mAP_50_95",
                "ade": "miou", "vqa": "vqa_accuracy"}

EXTERNAL_THRESHOLDS = {
    "aerial-cactus-identification": (">=", 0.90),
    "siim-isic-melanoma-classification": (">=", 0.80),
    "plant-pathology-2020-fgvc7": (">=", 0.85),
    "dog-breed-identification": ("<=", 1.50),
    "aptos2019-blindness-detection": (">=", 0.75),
}


def ade_label_index(annotations):
    """Return the evaluator's mask root and ID map for either ADE label format."""
    path = Path(annotations).resolve(strict=True)
    index = read_json(path)
    root = path.parent
    if isinstance(index, dict):
        require(index.get("schema_version") == 1 and index.get("task") == "ade",
                "unsupported ADE annotation index schema")
        require(isinstance(index.get("mask_root"), str), "ADE annotation index needs mask_root")
        root = (path.parent / index["mask_root"]).resolve(strict=True)
        require(root.is_dir(), "ADE annotation mask_root must be a directory")
        index = index.get("records")
    return root, index_records("ade", index)


def annotation_snapshot(manifest, annotations, *, excluded_roots=()):
    """Bind label bytes outside all execution mounts, including ADE's sidecar masks."""
    manifest = load_manifest(manifest)
    roots = tuple(Path(root).resolve() for root in excluded_roots)

    def digest(path):
        path = Path(path).resolve(strict=True)
        require(not any(path.is_relative_to(root) for root in roots),
                "Evaluator labels and masks must be outside execution mounts and the sealed run")
        return sha256(path)

    files = {"annotations": digest(annotations)}
    if manifest["task"] == "ade":
        root, records = ade_label_index(annotations)
        for row in manifest["records"]:
            key = row["id"]
            require(key in records, "ADE labels are missing required records")
            files["mask:" + key] = digest(contained_file(root, records[key].get("mask")))
    return files


def qualifies(task, native_score, *, valid=True):
    """Apply the inclusive threshold to an unrounded held-out score.

    No valid final means failure. A missing score for a valid final leaves
    qualification unresolved. The five external metrics are not percentages.
    """
    if task in CORE_THRESHOLDS:
        direction, threshold = ">=", CORE_THRESHOLDS[task]
    else:
        require(task in EXTERNAL_THRESHOLDS, f"Unknown task {task}")
        direction, threshold = EXTERNAL_THRESHOLDS[task]
    require(valid is None or type(valid) is bool, "valid must be boolean or null")
    if valid is False:
        return False
    if valid is None or native_score is None:
        return None
    value = finite(native_score, "test score")
    if task in CORE_THRESHOLDS:
        require(0 <= value <= 100, "Core scores must be on the 0-100 scale")
    elif direction == "<=":
        require(value >= 0, "Log loss must be nonnegative")
    elif task == "aptos2019-blindness-detection":
        require(-1 <= value <= 1, "Quadratic weighted kappa must be in [-1,1]")
    else:
        require(0 <= value <= 1, "AUC must be in [0,1]")
    return value <= threshold if direction == "<=" else value >= threshold


def validate_partitions(validation_manifest, test_manifest, *, paper_sizes=False):
    """Check disjoint evaluation units without inspecting any labels.

    The VQA unit is a question, not an image. CIFAR uses original split/row
    pairs. Small integration fixtures need not have the full study population.
    """
    validation, test = map(load_manifest, (validation_manifest, test_manifest))
    task = validation["task"]
    require(test["task"] == task, "Validation and test must use the same task")
    require((validation["partition"], test["partition"]) == ("validation", "test"),
            "Expected validation and held-out test manifests")
    online, held_out = (index_records(task, m["records"]) for m in (validation, test))
    require(online.keys().isdisjoint(held_out), "Validation and test record IDs overlap")
    if task == "coco":
        require(set(test["category_ids"]) == set(validation["category_ids"]),
                "COCO evaluation categories differ across partitions")
    if paper_sizes:
        sizes = {"cifar": 10000, "ade": 1000, "coco": 2500}
        if task == "vqa":
            require(abs(len(online) - len(held_out)) <= 1, "VQAv2 needs question-wise halves")
        else:
            require(len(online) == len(held_out) == sizes[task],
                    f"{task} needs {sizes[task]} records in each evaluation partition")
