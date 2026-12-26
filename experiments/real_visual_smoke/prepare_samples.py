"""Prepare fixed real sample IDs before inference; labels stay under private/."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corva.tasks.datasets import _CifarUnpickler
from backend import digest, write_json


def main():
    import numpy as np
    from PIL import Image
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure-bundle", help="sample image directory for COCO, ADE or VQA")
    parser.add_argument("--coco-annotations", help="complete COCO instances JSON for the COCO task")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", nargs="+", choices=["cifar", "coco", "ade", "vqa"],
                        default=["cifar", "coco", "ade", "vqa"])
    args = parser.parse_args()
    if any(task != "cifar" for task in args.tasks) and not args.figure_bundle:
        parser.error("--figure-bundle is required for COCO, ADE and VQA")
    if "coco" in args.tasks and not args.coco_annotations:
        parser.error("--coco-annotations is required for COCO")
    source = Path(args.figure_bundle) if args.figure_bundle else None
    cache, out = Path(args.cache), Path(args.out)
    plan = {"kind": "new_real_model_execution_smoke", "selection": "fixed IDs selected before inference",
            "run_origin": "fixed_sample_preparation",
            "cifar": {"train": "train:0..2047", "validation": "train:2048..2079", "test": "test:0..31"},
            "coco": {"validation": [58111], "test": [127476]},
            "ade": {"validation": ["ADE_val_00000002"], "test": ["ADE_val_00000003"]},
            "vqa": {"validation": [885016], "test": [6818001]},
            "pretrained_checkpoint_training_membership": "outside the scope of this execution check"}
    for task in ("cifar", "coco", "ade", "vqa"):
        if task not in args.tasks:
            del plan[task]
    write_json(out / "sample_plan.json", plan)
    receipts = []

    def copy(source_path, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        receipts.append({"source_file": source_path.name, "sha256": digest(source_path),
                         "destination": destination.relative_to(out).as_posix()})

    def manifest(task, role, records, categories=None):
        value = {"schema_version": 1, "task": task, "partition": role, "records": records}
        if categories is not None:
            value["category_ids"] = categories
        write_json(out / "data" / task / role / "manifest.json", value)

    if "cifar" in args.tasks:
        archive = cache / "cifar-100-python.tar.gz"
        with tarfile.open(archive, "r:gz") as tar:
            native = {}
            for split in ("train", "test"):
                member = tar.getmember("cifar-100-python/" + split)
                if not member.isfile() or member.size > 170_000_000:
                    raise ValueError("invalid native CIFAR archive member")
                with tar.extractfile(member) as stream:
                    loaded = _CifarUnpickler(stream, encoding="bytes").load()
                images = loaded[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                labels = np.array(loaded[b"fine_labels"], dtype=np.int64)
                assert len(labels) == (50000 if split == "train" else 10000)
                native[split] = images, labels
        training = out / "private" / "cifar" / "training.npz"
        training.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(training, images=native["train"][0][:2048], labels=native["train"][1][:2048],
                            indices=np.arange(2048), source_split=np.array("train"))
        for role, split, indices in [("validation", "train", range(2048, 2080)), ("test", "test", range(32))]:
            public, labels, inputs = [], [], []
            for index in indices:
                ident = {"split": split, "index": index}
                public.append(ident)
                name = f"images/{split}_{index}.png"
                path = out / "data" / "cifar" / role / name
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(native[split][0][index]).save(path)
                inputs.append(dict(ident, image=name))
                labels.append(dict(ident, label=int(native[split][1][index])))
            manifest("cifar", role, public)
            write_json(out / "data" / "cifar" / role / "inputs.json", {"task": "cifar", "records": inputs})
            write_json(out / "private" / "cifar" / role / "annotations.json", labels)
        receipts.append({"source_file": archive.name, "sha256": digest(archive), "kind": "official_archive"})

    if "coco" in args.tasks:
        annotations = json.loads(Path(args.coco_annotations).read_text())
        categories = annotations["categories"]
        category_ids = [c["id"] for c in categories]
        for role, prefix, image_id in [("validation", "coco_01_58111", 58111), ("test", "coco_03_127476", 127476)]:
            metadata = next(i for i in annotations["images"] if i["id"] == image_id)
            name = f"images/{image_id}.jpg"
            copy(source / (prefix + "_reference_image.jpg"), out / "data" / "coco" / role / name)
            record = {"image_id": image_id, "height": metadata["height"], "width": metadata["width"]}
            manifest("coco", role, [record], category_ids)
            write_json(out / "data" / "coco" / role / "inputs.json",
                       {"task": "coco", "records": [dict(record, image=name)], "category_ids": category_ids})
            subset = {"info": annotations.get("info", {}), "images": [metadata], "categories": categories,
                      "annotations": [row for row in annotations["annotations"] if row["image_id"] == image_id]}
            write_json(out / "private" / "coco" / role / "annotations.json", subset)
        receipts.append({"source_file": Path(args.coco_annotations).name, "sha256": digest(args.coco_annotations),
                         "kind": "complete_native_instances_file; all annotations for selected images retained"})

    if "ade" in args.tasks:
        for role, prefix, ident in [("validation", "ade_02", "ADE_val_00000002"), ("test", "ade_03", "ADE_val_00000003")]:
            image_path = source / (prefix + "_reference_image.jpg")
            with Image.open(image_path) as image:
                width, height = image.size
            name = "images/" + ident + ".jpg"
            copy(image_path, out / "data" / "ade" / role / name)
            copy(source / (prefix + "_reference_class_ids.png"),
                 out / "private" / "ade" / role / "masks" / (ident + ".png"))
            record = {"id": ident, "height": height, "width": width}
            manifest("ade", role, [record])
            write_json(out / "data" / "ade" / role / "inputs.json", {"task": "ade", "records": [dict(record, image=name)]})
            write_json(out / "private" / "ade" / role / "annotations.json", [{"id": ident, "mask": "masks/" + ident + ".png"}])

    if "vqa" in args.tasks:
        for role, prefix in [("validation", "vqa_01_885016"), ("test", "vqa_03_6818001")]:
            native = json.loads((source / (prefix + "_official_record.json")).read_text())
            question = native["question"]
            name = "images/" + str(question["image_id"]) + ".jpg"
            copy(source / (prefix + "_reference_image.jpg"), out / "data" / "vqa" / role / name)
            record = {"question_id": question["question_id"], "image_id": question["image_id"]}
            manifest("vqa", role, [record])
            write_json(out / "data" / "vqa" / role / "inputs.json",
                       {"task": "vqa", "records": [dict(record, question=question["question"], image=name)]})
            write_json(out / "data" / "vqa" / role / "questions.json", {"questions": [question]})
            write_json(out / "private" / "vqa" / role / "annotations.json", {"annotations": [native["reference_annotation"]]})
            receipts.append({"source_file": prefix + "_official_record.json",
                             "sha256": digest(source / (prefix + "_official_record.json")),
                             "question_source_url": native["question_source_url"],
                             "annotation_source_url": native["annotation_source_url"]})
    write_json(out / "preparation_receipt.json", {"tasks": args.tasks, "sources": receipts,
                "plan_sha256": digest(out / "sample_plan.json"), "program_sha256": digest(__file__),
                "evaluation_labels_directory": "private", "public_inputs_directory": "data"})
    print(json.dumps({"prepared": args.tasks, "plan_sha256": digest(out / "sample_plan.json")}))


if __name__ == "__main__":
    main()
