"""Recompute scores and verify all direct model-run artifacts; emit portable facts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corva.tasks import score_artifact
from corva.tasks.common import record_id
from backend import digest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    observations = []
    for task in ("cifar", "coco", "ade", "vqa"):
        ids, image_hashes = {}, {}
        for role in ("validation", "test"):
            data = root / "samples" / "data" / task / role
            output = root / "direct" / task / role
            receipt = json.loads((output / "predictions.json.inference.json").read_text())
            assert receipt["kind"] == "actual_model_inference"
            assert receipt["program_sha256"] == digest(Path(__file__).parent / "backend.py")
            assert receipt["input_spec_sha256"] == digest(data / "inputs.json")
            for row in receipt["images"]:
                assert row["sha256"] == digest(data / row["file"])
            for row in receipt["payload"]:
                assert row["sha256"] == digest(output / row["file"])
            checkpoint_root = root / "cache" / task
            for row in receipt["model_files"]:
                assert row["sha256"] == digest(checkpoint_root / row["file"])
            manifest = json.loads((data / "manifest.json").read_text())
            ids[role] = {record_id(task, row) for row in manifest["records"]}
            image_hashes[role] = {row["sha256"] for row in receipt["images"]}
            scored = score_artifact(manifest, output / "predictions.json",
                                   root / "samples" / "private" / task / role / "annotations.json",
                                   questions_path=data / "questions.json" if task == "vqa" else None,
                                   offline_test=role == "test")
            assert scored["status"] == "scored", scored
            write_json(output / "evaluation.json", scored)
            metric = scored["evaluator"]
            observations.append({"task": task, "partition": role, "count": receipt["count"],
                                 "metric": metric["metric"], "value": metric["value"], "scale": metric["scale"],
                                 "elapsed_seconds": receipt["elapsed_seconds"], "device": receipt["device"],
                                 "model_files": receipt["model_files"], "payload": receipt["payload"],
                                 "input_ids": sorted(ids[role]), "input_image_hashes": sorted(image_hashes[role]),
                                 "program_sha256": receipt["program_sha256"],
                                 "status": "actual_inference_and_scoring_verified"})
        assert not ids["validation"] & ids["test"], f"{task} ID overlap"
        assert not image_hashes["validation"] & image_hashes["test"], f"{task} image overlap"
    training = json.loads((root / "cache" / "cifar" / "tiny_cnn.pt.training.json").read_text())
    assert training["parameter_l2_change"] > 0
    assert len(training["epoch_training_cross_entropy"]) == training["epochs"] > 0
    assert training["checkpoint_sha256"] == digest(root / "cache" / "cifar" / "tiny_cnn.pt")
    assert training["training_file_sha256"] == digest(root / "samples" / "private" / "cifar" / "training.npz")
    validation = json.loads((root / "samples" / "data" / "cifar" / "validation" / "manifest.json").read_text())
    assert not set(training["train_indices"]) & {row["index"] for row in validation["records"]}
    summary = {"kind": "new_real_visual_execution_smoke", "observations": observations,
               "all_eight_scored": len(observations) == 8, "validation_test_ids_and_images_disjoint": True,
               "cifar_training": {k: v for k, v in training.items() if k != "train_indices"},
               "sample_plan_sha256": digest(root / "samples" / "sample_plan.json"),
               "run_origin": "visual_smoke", "scientific_performance_estimate": False,
               "scope": "Direct visual model inference and native scoring.",
               "pretrained_training_membership": "outside the scope of this execution check"}
    write_json(args.output, summary)
    print(json.dumps({"all_eight_scored": True, "observations": [
        {k: row[k] for k in ("task", "partition", "count", "metric", "value")} for row in observations]}))


if __name__ == "__main__":
    main()
