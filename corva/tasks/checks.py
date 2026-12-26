"""Study-owned input checks, separate from any quality evaluator."""
from pathlib import Path

from .common import (coverage, file_receipt, finite, index_records, integer,
                     load_mask, contained_file, read_json, require)
from .geometry import check_resize


def validate(manifest, artifact_path):
    artifact_path = Path(artifact_path).resolve(strict=True)
    artifact = read_json(artifact_path)
    task = manifest["task"]
    expected = index_records(task, manifest["records"])
    payload_files = [file_receipt(artifact_path, relative_to=artifact_path.parent)]
    if task == "coco":
        require(isinstance(artifact, dict), "COCO artifact must have frame, images, detections")
        require(artifact.get("frame") == "original_xywh", "COCO frame must be original_xywh")
        images = index_records(task, artifact.get("images"))
        coverage(expected, images)
        for key, image in images.items():
            for dim in ("height", "width"):
                integer(image.get(dim), f"declared {dim}", 1)
                require(image[dim] == expected[key][dim], f"image {key}: wrong declared frame size")
        detections = artifact.get("detections")
        require(isinstance(detections, list), "detections must be a list (possibly empty)")
        seen = set()
        payload = []
        for detection in detections:
            key = str(integer(detection.get("image_id"), "image_id"))
            require(key in expected, f"unknown detection image {key}")
            cat = integer(detection.get("category_id"), "category_id", 1)
            require(cat in manifest["category_ids"], "unknown detection category")
            box = detection.get("bbox")
            require(isinstance(box, list) and len(box) == 4, "bbox must be [x,y,width,height]")
            x, y, w, h = [finite(v, "bbox coordinate") for v in box]
            require(x >= 0 and y >= 0 and w > 0 and h > 0, "invalid bbox extent")
            require(x + w <= expected[key]["width"] and y + h <= expected[key]["height"],
                    "bbox outside declared original image")
            if "resize_trace" in detection:
                geometry = check_resize(box, detection["resize_trace"],
                                        image_size_wh=(expected[key]["width"], expected[key]["height"]))
                require(geometry["transform_consistency"],
                        f"image {key}: resize_trace residual "
                        f"{geometry['max_transform_residual_px']:.9g} px exceeds tolerance")
            score = finite(detection.get("score"), "confidence")
            require(0 <= score <= 1, "confidence must be in [0,1]")
            signature = (key, cat, x, y, w, h, score)
            require(signature not in seen, "duplicate detection record")
            seen.add(signature)
            # Preserve any trace in the hashed artifact, and forward only
            # native detection fields to COCOeval's bbox adapter.
            payload.append({name: detection[name] for name in ("image_id", "category_id", "bbox", "score")})
    else:
        require(isinstance(artifact, list), "artifact must be a list of identified predictions")
        indexed = index_records(task, artifact)
        coverage(expected, indexed)
        if task == "vqa":
            ids = [row["question_id"] for row in artifact]
            require(ids == sorted(ids), "VQA SubmitOK requires ascending question IDs (adapter rule)")
        seen_files = set()
        for key, prediction in indexed.items():
            if task == "cifar":
                integer(prediction.get("label"), "predicted class", 0, 99)
            elif task == "vqa":
                integer(prediction.get("image_id"), "image_id")
                require(prediction["image_id"] == expected[key]["image_id"],
                        f"question {key}: image ID mismatch")
                require(isinstance(prediction.get("answer"), str) and bool(prediction["answer"].strip()),
                        "answer must be a nonempty string")
            else:
                path = contained_file(artifact_path.parent, prediction.get("mask"))
                # Each ID owns its own file; identical bytes are permitted.
                require(path not in seen_files, "multiple ADE records reference one mask file")
                seen_files.add(path)
                receipt = file_receipt(path, relative_to=artifact_path.parent)
                load_mask(path, expected[key]["height"], expected[key]["width"])
                require(receipt == file_receipt(path, relative_to=artifact_path.parent),
                        "mask changed during check")
                payload_files.append(receipt)
        payload = indexed
    return payload, payload_files
