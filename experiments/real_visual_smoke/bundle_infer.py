"""Fixed inference entry copied into every sealed smoke model bundle."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from backend import infer


def main():
    parser=argparse.ArgumentParser()
    for name in ("manifest","data-root","output","model-root"):
        parser.add_argument("--"+name,required=True)
    args=parser.parse_args()
    manifest=json.loads(Path(args.manifest).read_text())
    inputs=Path(args.data_root)/"inputs.json"
    spec=json.loads(inputs.read_text())
    if manifest["task"]!=spec["task"]: raise ValueError("Manifest/input task mismatch")
    fields={"cifar":["split","index"],"coco":["image_id","height","width"],
            "ade":["id","height","width"],"vqa":["question_id","image_id"]}[spec["task"]]
    actual=[{key:row[key] for key in fields} for row in spec["records"]]
    expected=[{key:row[key] for key in fields} for row in manifest["records"]]
    if actual!=expected: raise ValueError("Inference population differs from frozen public manifest")
    if spec["task"]=="coco" and spec.get("category_ids")!=manifest.get("category_ids"):
        raise ValueError("Inference category IDs differ from frozen public manifest")
    if spec["task"]=="vqa":
        questions=json.loads((Path(args.data_root)/"questions.json").read_text())["questions"]
        by_id={row["question_id"]:row for row in questions}
        if len(by_id)!=len(questions): raise ValueError("Duplicate official question ID")
        for row in spec["records"]:
            official=by_id.get(row["question_id"],{})
            if official.get("image_id")!=row["image_id"] or official.get("question")!=row["question"]:
                raise ValueError("Inference question text/image differs from official public question")
    root=Path(args.model_root).resolve()
    config=json.loads((root/"model_config.json").read_text())
    if config.get("task")!=manifest["task"]: raise ValueError("Selected model task differs from manifest")
    checkpoint=(root/config["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(root): raise ValueError("Checkpoint escapes selected package")
    infer(SimpleNamespace(inputs=str(inputs),checkpoint=str(checkpoint),output=args.output,device="cpu",threads=2))


if __name__=="__main__": main()
