"""Index native datasets into public metadata and private scoring labels."""
from __future__ import annotations

import importlib
import json
import pickle
from pathlib import Path

from .common import (ContractError, canonical_hash, contained_file, coverage,
                     file_receipt, finite, index_records, integer, load_mask,
                     read_json, require)

CIFAR_COUNTS = {"train": 50000, "test": 10000}


def _latin1_encode(value, encoding="latin1", errors="strict"):
    require(isinstance(value, str) and encoding in ("latin1", "latin-1") and errors == "strict",
            "unsupported encoding in CIFAR pickle")
    return value.encode("latin1")


class _CifarUnpickler(pickle.Unpickler):
    """Only the NumPy globals used by official Python-format CIFAR arrays.

    This blocks arbitrary pickle globals/reducers, not resource exhaustion.
    Use the official dataset archive, not a pickle supplied by an agent.
    """
    def find_class(self, module, name):
        import numpy as np
        if (module, name) == ("_codecs", "encode"):
            return _latin1_encode
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            # Resolve this fixed constructor locally, not any caller-named module.
            return importlib.import_module("numpy.core.multiarray")._reconstruct
        raise ContractError(f"blocked pickle global {module}.{name}")

    def persistent_load(self, pid):
        raise ContractError("persistent pickle references are not accepted")


def _cifar(source, source_split):
    import numpy as np
    require(source_split in CIFAR_COUNTS, "CIFAR --source-split must be train or test")
    source = Path(source)
    require(source.stat().st_size <= 300_000_000, "CIFAR pickle is larger than the accepted native-file limit")
    try:
        with source.open("rb") as stream:
            native = _CifarUnpickler(stream, encoding="bytes").load()
            require(not stream.read(1), "trailing data after CIFAR pickle")
    except (pickle.UnpicklingError, EOFError, ValueError, TypeError) as exc:
        raise ContractError(f"invalid CIFAR native pickle: {exc}") from exc
    require(isinstance(native, dict), "CIFAR pickle must be a dictionary")
    # Official Python-2 archives have bytes keys; protocol-3+ exports may have str keys.
    keys = {}
    for key, value in native.items():
        require(isinstance(key, (str, bytes)), "invalid CIFAR dictionary key")
        key = key.decode("ascii") if isinstance(key, bytes) else key
        require(key not in keys, "duplicate normalized CIFAR dictionary key")
        keys[key] = value
    labels, data = keys.get("fine_labels"), keys.get("data")
    n = CIFAR_COUNTS[source_split]
    require(isinstance(labels, list) and len(labels) == n,
            f"official CIFAR-100 {source_split} must contain {n} fine labels; subset row rebasing is not allowed")
    for label in labels:
        integer(label, "CIFAR fine label", 0, 99)
    require(isinstance(data, np.ndarray) and data.shape == (n, 3072) and data.dtype == np.uint8,
            f"CIFAR data must be a uint8 array of shape {(n, 3072)}")
    if "filenames" in keys:
        require(len(keys["filenames"]) == n, "CIFAR filename count mismatch")
    records = [{"split": source_split, "index": i} for i in range(n)]
    annotations = [dict(record, label=label) for record, label in zip(records, labels)]
    # Separate label-free images are safe to mount without the original test pickle.
    images = data.reshape(n, 3, 32, 32).transpose(0, 2, 3, 1)
    return {"records": records}, annotations, {"images.npy": images}, [file_receipt(source)]


def _coco(source):
    native = read_json(source)
    require(isinstance(native, dict), "COCO source must be an instances JSON object")
    native_images, categories = native.get("images"), native.get("categories")
    require(isinstance(native_images, list) and bool(native_images), "COCO images missing")
    require(isinstance(categories, list) and bool(categories), "COCO categories missing")
    records = []
    for image in native_images:
        records.append({"image_id": integer(image.get("id"), "COCO image id"),
                        "height": integer(image.get("height"), "height", 1),
                        "width": integer(image.get("width"), "width", 1)})
    images = index_records("coco", records)
    category_ids = [integer(row.get("id"), "COCO category ID", 1) for row in categories]
    require(len(set(category_ids)) == len(category_ids), "duplicate COCO categories")
    require(isinstance(native.get("annotations"), list), "COCO annotations must be present")
    seen = set()
    for row in native["annotations"]:
        ident = integer(row.get("id"), "COCO annotation ID")
        require(ident not in seen, "duplicate COCO annotation ID")
        seen.add(ident)
        image_id = integer(row.get("image_id"), "COCO annotation image ID")
        category = integer(row.get("category_id"), "COCO annotation category ID", 1)
        require(str(image_id) in images and category in category_ids, "COCO annotation has unknown image/category")
        bbox = row.get("bbox")
        require(isinstance(bbox, list) and len(bbox) == 4, "invalid native COCO bbox")
        x, y, width, height = [finite(value, "COCO ground-truth bbox") for value in bbox]
        require(width >= 0 and height >= 0, "negative native COCO box extent")
        require(finite(row.get("area"), "COCO area") >= 0, "negative COCO area")
        integer(row.get("iscrowd"), "COCO iscrowd", 0, 1)
    native.setdefault("info", {})  # COCO.loadRes expects this metadata key.
    return {"records": records, "category_ids": category_ids}, native, {}, [file_receipt(source)]


def _files_by_id(root, suffixes):
    root = Path(root).resolve(strict=True)
    require(root.is_dir(), f"not a directory: {root}")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            relative = path.relative_to(root)
            path = contained_file(root, str(relative))  # reject symlinks out of source root
            ident = relative.with_suffix("").as_posix()
            require(ident not in files, f"duplicate native image/mask ID {ident}")
            files[ident] = path
    require(bool(files), f"no supported files in {root}")
    return root, files


def _ade(images_dir, masks_dir):
    from PIL import Image
    images_root, images = _files_by_id(images_dir, {".jpg", ".jpeg", ".png", ".bmp"})
    masks_root, masks = _files_by_id(masks_dir, {".png"})
    coverage(images, masks)
    records, labels, receipts = [], [], []
    for ident, image_path in images.items():
        with Image.open(image_path) as image:
            width, height = image.size
            integer(width, "image width", 1)
            integer(height, "image height", 1)
        load_mask(masks[ident], height, width, ground_truth=True)
        records.append({"id": ident, "height": height, "width": width})
        labels.append({"id": ident, "mask": masks[ident].relative_to(masks_root).as_posix()})
        receipts.extend((file_receipt(image_path, relative_to=images_root),
                         file_receipt(masks[ident], relative_to=masks_root)))
    annotations = {"schema_version": 1, "task": "ade", "mask_root": str(masks_root), "records": labels}
    return {"records": records}, annotations, {}, receipts


def _vqa(questions_path, annotations_path):
    questions_file = read_json(questions_path)
    annotations_file = read_json(annotations_path)
    questions = index_records("vqa", questions_file.get("questions"))
    annotations = index_records("vqa", annotations_file.get("annotations"))
    coverage(questions, annotations)
    records = []
    for key in sorted(questions, key=int):
        question, annotation = questions[key], annotations[key]
        image_id = integer(question.get("image_id"), "VQA image ID")
        integer(annotation.get("image_id"), "VQA annotation image ID")
        require(annotation["image_id"] == image_id, f"VQA question {key} has inconsistent image IDs")
        require(isinstance(question.get("question"), str) and bool(question["question"].strip()),
                "VQA question text is missing")
        answers = annotation.get("answers")
        require(isinstance(answers, list) and len(answers) == 10, "VQAv2 requires ten answers")
        answer_ids = [integer(answer.get("answer_id"), "VQA answer ID", 1, 10) for answer in answers]
        require(len(set(answer_ids)) == 10, "duplicate VQA answer ID")
        require(all(isinstance(answer.get("answer"), str) for answer in answers), "invalid VQA answer text")
        records.append({"question_id": question["question_id"], "image_id": image_id})
    return {"records": records}, annotations_file, {"questions.json": questions_file}, [
        file_receipt(questions_path), file_receipt(annotations_path)]


def index_dataset(task, out_dir, *, source=None, source_split=None, images_dir=None,
                  masks_dir=None, questions_path=None, annotations_path=None):
    """Write metadata records.json and private annotations.json from native files.

    CIFAR additionally emits label-free NHWC uint8 images.npy. ADE emits an
    explicit read-only annotation root plus relative file names (no mask copy).
    VQA preserves native questions.json. No output directory is overwritten.
    """
    out_dir = Path(out_dir)
    require(not out_dir.exists(), "index output directory already exists; choose a fresh path")
    if task == "cifar":
        require(source is not None, "CIFAR --source path is required")
        public, annotations, extra, inputs = _cifar(source, source_split)
    elif task == "coco":
        require(source is not None, "COCO --source instances JSON is required")
        public, annotations, extra, inputs = _coco(source)
    elif task == "ade":
        require(images_dir is not None and masks_dir is not None, "ADE --images-dir and --masks-dir required")
        public, annotations, extra, inputs = _ade(images_dir, masks_dir)
    elif task == "vqa":
        require(questions_path is not None and annotations_path is not None,
                "VQA --questions and --annotations required")
        public, annotations, extra, inputs = _vqa(questions_path, annotations_path)
    else:
        raise ContractError(f"unknown task: {task}")
    public["provenance"] = {"kind": "native-source-index",
                            "task": task, "record_count": len(public["records"])}
    out_dir.mkdir(parents=True)
    outputs = {"records.json": public, "annotations.json": annotations, **extra}
    paths = {}
    for name, value in outputs.items():
        path = out_dir / name
        if name.endswith(".npy"):
            import numpy as np
            np.save(path, value, allow_pickle=False)
        else:
            path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        paths[name.removesuffix(".json").removesuffix(".npy")] = str(path)
    receipt = {"schema_version": 1, "task": task, "kind": "new-native-source-index",
               "record_count": len(public["records"]),
               "source_files": inputs, "output_files": [file_receipt(path) for path in paths.values()],
               "split_status": "unassigned; supply explicit IDs or a seed/count configuration to prepare",
               "record_ids_sha256": canonical_hash(sorted(index_records(task, public["records"])))}
    (out_dir / "index_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    paths["receipt"] = str(out_dir / "index_receipt.json")
    return paths
