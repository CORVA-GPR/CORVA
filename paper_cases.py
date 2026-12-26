"""Offline delivery diagnostics on local records indexed by the README commands."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from corva.tasks import check_artifact
from corva.tasks.common import contained_file, load_mask, read_json, require
from corva.tasks.geometry import check_resize
from corva.tasks.protocol import ade_label_index


def check(work, task, rows, data, error=None):
    """Reject a negative control only for the intended reason."""
    manifest = dict(schema_version=1, task=task, partition="test", records=rows)
    if task == "coco":
        manifest["category_ids"] = [data["detections"][0]["category_id"]]
    if task == "ade":
        np.save(work / "mask.npy", data, allow_pickle=False)
        data = [{"id": rows[0]["id"], "mask": "mask.npy"}]
    out = work / "predictions.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    receipt = check_artifact(manifest, out)
    reason = receipt["checks"][0].get("reason", "")
    require(receipt["passed"] if error is None else not receipt["passed"] and error in reason,
            f"{task}: expected {error or 'acceptance'}, got {reason or 'acceptance'}")
    return reason or "accepted"


def cifar(src, work, report):
    images = np.load(src / "images.npy", mmap_mode="r", allow_pickle=False)
    labels = {r["index"]: r["label"] for r in read_json(src / "annotations.json")
              if r["split"] == "test"}
    rows = {r["index"]: r for r in read_json(src / "records.json")["records"]}
    a, b = 4654, 6709
    same = np.array_equal(images[a], images[b])
    different = labels[a] != labels[b]
    require(same and different, "Expected the official CIFAR-100 test ordering")
    report["1A"] = dict(test_rows=[a, b], same_pixels=same, distinct_labels=different)
    for panel, i in [("5B", 2), ("S4G", 0), ("S4H", 1)]:
        expected = [rows[0], rows[1]] if i == 1 else [rows[i]]
        valid = [dict(r, label=0) for r in expected]
        if i == 2:
            bad, error = valid * 2, "duplicate record ID"
        elif i == 0:
            bad, error = [dict(valid[0], index=1)], "coverage mismatch"
        else:
            bad, error = valid[:1], "coverage mismatch"
        report[panel] = dict(row=i, control=check(work, "cifar", expected, valid),
                             fault=check(work, "cifar", expected, bad, error))


def iou(a, b):
    overlap = [max(0, min(a[i] + a[i+2], b[i] + b[i+2]) - max(a[i], b[i])) for i in (0, 1)]
    area = overlap[0] * overlap[1]
    return area / (a[2] * a[3] + b[2] * b[3] - area)


def coco(src, work, report, annotation_id):
    rows = {r["image_id"]: r for r in read_json(src / "records.json")["records"]}
    annotations = read_json(src / "annotations.json")["annotations"]
    box = next((a for a in annotations if a["id"] == annotation_id), None)
    require(box is not None, f"Missing COCO annotation {annotation_id}")
    if annotation_id == 3172:
        require(box["image_id"] == 139872, "Check the COCO val2017 annotation version")
    for panel, image, category in [("1B", 166642, 22), ("5E", 76416, 6),
                                   ("S4A", 58111, 17), ("S4B", 127476, 59),
                                   ("2", box["image_id"], box["category_id"])]:
        if panel == "2":
            ann = box
        else:
            matches = [a for a in annotations if a["image_id"] == image
                       and a["category_id"] == category and not a.get("iscrowd")]
            require(matches, f"Missing COCO category {category} for image {image}")
            ann = max(matches, key=lambda a: a["bbox"][2] * a["bbox"][3])
        row, ref = rows[image], ann["bbox"]
        half = [x / 2 for x in ref]
        det = dict(image_id=image, category_id=category, bbox=ref, score=1.0)
        export = dict(frame="original_xywh", images=[row], detections=[det])
        result = report[panel] = dict(image_id=image, annotation_id=ann["id"])
        result["control"] = check(work, "coco", [row], export)
        det["bbox"] = half
        result["bounds_only"] = check(work, "coco", [row], export)
        resized = dict(export, frame="resized_xywh")
        result["fault"] = check(work, "coco", [row], resized, "COCO frame")
        if panel != "2":
            continue
        wh = [row["width"], row["height"]]
        require(all(n % 2 == 0 for n in wh), "Exact half-scale requires even image dimensions")
        trace = dict(input_size_wh=wh, output_size_wh=[n // 2 for n in wh],
                     scale_xy=[.5, .5], encoded_box_xywh=half)
        det["resize_trace"] = trace
        inverse = check_resize(half, trace)["inverse_xywh"]
        for name, artifact, coords, error in [("keep", resized, half, "COCO frame"),
                                              ("relabel", export, half, "resize_trace residual"),
                                              ("inverse", export, inverse, None)]:
            det["bbox"] = coords
            result[name] = dict(check=check(work, "coco", [row], artifact, error),
                                iou=iou(coords, ref), **check_resize(coords, trace))


def ade(src, work, report):
    rows = {r["id"]: r for r in read_json(src / "records.json")["records"]}
    root, labels = ade_label_index(src / "annotations.json")
    sample = next((r for r in rows.values() if (r["height"], r["width"]) == (300, 400)), None)
    require(sample is not None, "No 300 x 400 ADE20K record for the Figure 1C shape check")
    for panel, key in [("1C", sample["id"]), ("5D", "ADE_val_00000001"),
                       ("S4C", "ADE_val_00000002"), ("S4D", "ADE_val_00000003")]:
        row = rows[key]
        h, w = row["height"], row["width"]
        mask = load_mask(contained_file(root, labels[key]["mask"]), h, w, ground_truth=True)
        # Convert ignored ground-truth pixels to an allowed export class before injecting a fault.
        valid = np.maximum(mask, 1).astype(np.uint8)
        error = "mask shape"
        if panel == "S4C":
            bad, error = valid.copy(), "ADE class IDs"
            bad[:8, :8] = 151
        elif panel == "S4D":
            bad = np.empty((0, 0), dtype=np.uint8)
        else:
            bad = valid[:h//2*2:2, :w//2*2:2]
        report[panel] = dict(record=key, control=check(work, "ade", [row], valid),
                             fault=check(work, "ade", [row], bad, error))


def vqa(src, work, report):
    questions = read_json(src / "questions.json")["questions"]
    images = {q["question_id"]: q["image_id"] for q in questions}
    require(len(images) == len(questions), "Duplicate source question IDs")
    for panel, missing in [("5C", 2473000), ("S4E", 885016), ("S4F", 6818001)]:
        image = images[missing]
        rows = [dict(question_id=q, image_id=image) for q in sorted(k for k, v in images.items() if v == image)]
        answers = [dict(r, answer="placeholder") for r in rows]
        partial = [r for r in answers if r["question_id"] != missing]
        report[panel] = dict(omitted=missing, count=len(rows),
                             control=check(work, "vqa", rows, answers),
                             fault=check(work, "vqa", rows, partial, "coverage mismatch"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("prepared"))
    parser.add_argument("--annotation-id", type=int, default=3172,
                        help="COCO annotation for Figure 2. Other IDs test alternative boxes.")
    args = parser.parse_args()
    report = {}
    with TemporaryDirectory() as directory:
        work = Path(directory)
        cifar(args.prepared / "cifar_test", work, report)
        coco(args.prepared / "coco", work, report, args.annotation_id)
        ade(args.prepared / "ade", work, report)
        vqa(args.prepared / "vqa", work, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
