"""Shared strict I/O. Nothing in the internal checker reads labels."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

TASKS = ("cifar", "coco", "ade", "vqa")
PARTITIONS = ("train", "validation", "test")


class ContractError(ValueError):
    """An artifact or public manifest violates its declared contract."""


class EvaluationError(RuntimeError):
    """Labels, an evaluator dependency, or native scoring failed."""


def require(condition, message):
    if not condition:
        raise ContractError(message)


def integer(value, name, low=0, high=None):
    require(type(value) is int, f"{name} must be an integer")
    require(value >= low and (high is None or value <= high), f"{name} out of range")
    return value


def finite(value, name):
    require(type(value) in (int, float), f"{name} must be finite")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ContractError(f"{name} must be finite") from exc
    require(math.isfinite(number), f"{name} must be finite")
    return number


def _pairs(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _constant(value):
    raise ContractError(f"non-finite JSON constant: {value}")


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"),
                          object_pairs_hook=_pairs, parse_constant=_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSON {path}: {exc}") from exc


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_receipt(path, *, relative_to=None):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "relative_path": str(path.relative_to(relative_to))
            if relative_to else path.name, "sha256": sha256(path),
            "bytes": path.stat().st_size}


def record_id(task, record):
    require(isinstance(record, dict), "each record must be an object")
    if task == "cifar":
        require(record.get("split") in ("train", "test"), "CIFAR split must be train or test")
        integer(record.get("index"), "CIFAR row index", 0,
                49999 if record["split"] == "train" else 9999)
        return f"{record['split']}:{record['index']}"
    if task == "coco":
        return str(integer(record.get("image_id"), "image_id"))
    if task == "vqa":
        return str(integer(record.get("question_id"), "question_id"))
    value = record.get("id")
    require(isinstance(value, str) and value.strip() == value and bool(value), "invalid ADE id")
    return value


def index_records(task, records):
    require(isinstance(records, list) and bool(records), "records must be a nonempty list")
    result = {}
    for record in records:
        key = record_id(task, record)
        require(key not in result, f"duplicate record ID: {key}")
        result[key] = record
    return result


def coverage(expected, actual):
    # COCO category IDs can arrive as single-use iterators.
    expected, actual = set(expected), set(actual)
    missing, extra = expected - actual, actual - expected
    require(not missing and not extra,
            f"coverage mismatch: missing={sorted(missing)[:8]}, extra={sorted(extra)[:8]}")


def load_manifest(source):
    """Validate a public manifest; records cannot contain labels or label paths."""
    manifest = read_json(source) if isinstance(source, (str, Path)) else source
    require(isinstance(manifest, dict), "manifest must be an object")
    require(type(manifest.get("schema_version")) is int and manifest["schema_version"] == 1,
            "unsupported manifest schema")
    task = manifest.get("task")
    require(task in TASKS, "unknown visual task")
    # Both the online worker and sealed inference receive the whole manifest.
    # Record-only validation would still allow top-level labels or answer keys.
    public = {"schema_version", "task", "partition", "records", "provenance"}
    if task == "coco":
        public.add("category_ids")
    require(set(manifest) <= public, "unexpected public manifest fields")
    if "provenance" in manifest:
        provenance = manifest["provenance"]
        allowed = {"kind", "algorithm", "record_ids_sha256",
                   "split_config_sha256", "record_count", "task"}
        require(isinstance(provenance, dict) and set(provenance) <= allowed
                and all(type(v) in (str, int, bool) for v in provenance.values()),
                "unexpected public provenance fields")
    require(manifest.get("partition") in PARTITIONS, "partition must be train, validation, or test")
    records = index_records(task, manifest.get("records"))
    allowed = {"cifar": {"split", "index"}, "coco": {"image_id", "height", "width"},
               "ade": {"id", "height", "width"}, "vqa": {"question_id", "image_id"}}[task]
    for record in records.values():
        require(set(record) == allowed, f"public {task} record fields must be {sorted(allowed)}")
        if task == "cifar":
            source_split = "test" if manifest["partition"] == "test" else "train"
            require(record["split"] == source_split,
                    f"CIFAR {manifest['partition']} must use official {source_split} records")
        if task in ("coco", "ade"):
            integer(record["height"], "height", 1)
            integer(record["width"], "width", 1)
        if task == "vqa":
            integer(record["image_id"], "image_id")
    if task == "coco":
        categories = manifest.get("category_ids")
        require(isinstance(categories, list) and bool(categories), "COCO category_ids required")
        for category in categories:
            integer(category, "category_id", 1)
        require(len(set(categories)) == len(categories), "duplicate category ID")
    return manifest


def contained_file(root, relative):
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute(),
            "mask path must be relative to its artifact/annotation JSON")
    root = Path(root).resolve()
    try:
        path = (root / relative).resolve(strict=True)
        require(path.is_relative_to(root) and path.is_file(), "mask path escapes its package")
    except OSError as exc:
        raise ContractError(f"missing mask: {relative}") from exc
    return path


def load_mask(path, height, width, *, ground_truth=False):
    import numpy as np
    from PIL import Image
    try:
        if Path(path).suffix.lower() == ".npy":
            mask = np.load(path, allow_pickle=False)
        else:
            with Image.open(path) as image:
                mask = np.array(image)
    except (OSError, ValueError) as exc:
        raise ContractError(f"cannot load integer mask: {exc}") from exc
    require(mask.ndim == 2 and mask.shape == (height, width),
            f"mask shape {mask.shape} != required {(height, width)}")
    require(mask.dtype.kind in "iu", "mask must contain integer class IDs, not RGB/floating values")
    low = 0 if ground_truth else 1
    require(bool(((mask >= low) & (mask <= 150)).all()), f"ADE class IDs must be {low}..150")
    return mask
