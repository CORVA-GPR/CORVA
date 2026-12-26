"""Quality evaluation; these functions are never called by internal checks."""
from __future__ import annotations

import contextlib
import importlib.metadata
import io
from pathlib import Path

from .common import (EvaluationError, contained_file, coverage, index_records,
                     integer, load_mask, read_json, require)
from .protocol import ade_label_index


def cifar(manifest, predictions, annotations_path, **kwargs):
    labels = read_json(annotations_path)
    labels = index_records("cifar", labels)
    # Full original split annotation files may contain records outside this partition.
    require(set(predictions) <= set(labels), "CIFAR ground truth is missing required records")
    correct = 0
    for key, prediction in predictions.items():
        truth = integer(labels[key].get("label"), "ground-truth class", 0, 99)
        correct += prediction["label"] == truth
    return {"implementation": "corva-top1-v1", "metric": "top1_accuracy", "scale": "percent",
            "value": 100.0 * correct / len(predictions), "count": len(predictions), "correct": correct}


def ade(manifest, predictions, annotations_path, **kwargs):
    import numpy as np
    label_root, labels = ade_label_index(annotations_path)
    require(set(predictions) <= set(labels), "ADE labels are missing required records")
    confusion = np.zeros((150, 150), dtype=np.int64)
    for record in manifest["records"]:
        key = record["id"]
        predicted_path = contained_file(Path(kwargs["artifact_path"]).parent, predictions[key]["mask"])
        truth_path = contained_file(label_root, labels[key].get("mask"))
        predicted = load_mask(predicted_path, record["height"], record["width"])
        truth = load_mask(truth_path, record["height"], record["width"], ground_truth=True)
        keep = truth != 0
        indices = (truth[keep].astype(np.int64) - 1) * 150 + predicted[keep].astype(np.int64) - 1
        confusion += np.bincount(indices, minlength=150 * 150).reshape(150, 150)
    support = confusion.sum(axis=1)
    positive = support > 0
    require(bool(positive.any()), "ADE partition has no non-void ground-truth pixels")
    true_positive = confusion.diagonal()
    union = support + confusion.sum(axis=0) - true_positive
    per_class = {str(i + 1): float(true_positive[i] / union[i])
                 for i in range(150) if positive[i]}
    return {"implementation": "corva-ade-global-confusion-positive-gt-support-v1",
            "metric": "miou", "scale": "percent", "value": 100.0 * sum(per_class.values()) / len(per_class),
            "count": len(predictions), "positive_support_classes": len(per_class),
            "nonvoid_pixels": int(support.sum()), "per_class_iou": per_class,
            "confusion_matrix": confusion.tolist()}


def coco(manifest, predictions, annotations_path, **kwargs):
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise EvaluationError("COCO scoring requires pycocotools; no approximate fallback is used") from exc
    annotations = read_json(annotations_path)
    images = index_records("coco", [dict(image, image_id=image["id"]) for image in annotations["images"]])
    ids = [record["image_id"] for record in manifest["records"]]
    categories = annotations.get("categories", [])
    cat_ids = [integer(category.get("id"), "annotation category_id", 1) for category in categories]
    require(len(set(cat_ids)) == len(cat_ids), "duplicate ground-truth category")
    coverage(map(str, manifest["category_ids"]), map(str, cat_ids))
    annotation_ids = set()
    for annotation in annotations.get("annotations", []):
        ident = integer(annotation.get("id"), "annotation ID")
        require(ident not in annotation_ids, "duplicate ground-truth annotation ID")
        annotation_ids.add(ident)
        require(str(annotation.get("image_id")) in images, "annotation refers to unknown image")
        require(annotation.get("category_id") in cat_ids, "annotation refers to unknown category")
    for record in manifest["records"]:
        key = str(record["image_id"])
        require(key in images, "COCO annotations missing an evaluation image")
        require(all(images[key][d] == record[d] for d in ("height", "width")), "COCO annotation geometry mismatch")
    native_log = io.StringIO()
    with contextlib.redirect_stdout(native_log):
        gt = COCO()
        gt.dataset = annotations
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            # loadRes([]) indexes its first item; construct an empty native result.
            dt = COCO()
            dt.dataset = {"images": annotations["images"], "categories": categories, "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = ids
        evaluator.params.catIds = manifest["category_ids"]
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    ap = float(evaluator.stats[0])
    require(ap >= 0, "COCO has no evaluable non-ignored ground-truth objects")
    return {"implementation": "pycocotools.COCOeval", "version": importlib.metadata.version("pycocotools"),
            "metric": "bbox_mAP_50_95", "scale": "percent", "value": 100 * ap, "native_value": ap,
            "count": len(ids), "iou_thresholds": evaluator.params.iouThrs.tolist(),
            "area": "all", "max_detections": 100, "native_stats": evaluator.stats.tolist(),
            "native_stdout": native_log.getvalue()}


def vqa(manifest, predictions, annotations_path, **kwargs):
    from .vqa_metric import consensus_accuracy
    questions_path = kwargs.get("questions_path")
    require(questions_path is not None, "VQAv2 scoring requires official questions JSON")
    questions = index_records("vqa", read_json(questions_path)["questions"])
    annotations = index_records("vqa", read_json(annotations_path)["annotations"])
    expected = index_records("vqa", manifest["records"])
    require(set(expected) <= set(questions) and set(expected) <= set(annotations),
            "official questions/annotations missing required question IDs")
    scores = {}
    for key, record in expected.items():
        require(questions[key].get("image_id") == record["image_id"] == annotations[key].get("image_id"),
                f"question {key}: official image alignment differs")
        answers = annotations[key].get("answers")
        require(isinstance(answers, list) and len(answers) == 10, "VQAv2 requires 10 human answers per question")
        answer_ids = [integer(a.get("answer_id"), "answer_id", 1, 10) for a in answers]
        require(len(set(answer_ids)) == 10, "duplicate human answer ID")
        for answer in answers:
            require(isinstance(answer.get("answer"), str), "invalid human answer")
        scores[key] = consensus_accuracy(predictions[key]["answer"], [a["answer"] for a in answers])
    # With exactly ten annotators, leave-one-out consensus always awards
    # 0, 3, 6, 9 or 10 tenths. Add the exact integer units before division so
    # summation order cannot turn a threshold tie into a loss.
    native = 10 * sum(round(10 * score) for score in scores.values()) / len(scores)
    return {"implementation": "corva-python3-port-of-official-VQAEval", "metric": "vqa_accuracy",
            "scale": "percent", "value": round(native, 2), "unrounded_value": native,
            "count": len(scores), "per_question": {key: round(100 * value, 2) for key, value in scores.items()},
            "reference": "https://github.com/GT-Vision-Lab/VQA/blob/master/PythonEvaluationTools/vqaEvaluation/vqaEval.py"}
