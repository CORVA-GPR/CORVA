"""CLI deliberately separates public checks from label-reading score calls."""
import argparse
import json
from pathlib import Path

from .api import check_artifact, score_artifact
from .common import ContractError, TASKS, load_manifest, require
from .prepare import prepare_manifests
from .datasets import index_dataset
from .protocol import CORE_THRESHOLDS, qualifies, validate_partitions


def main(task=None, argv=None):
    parser = argparse.ArgumentParser(description="CORVA visual task adapters")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="index local native dataset files (no download)")
    if task is None:
        index.add_argument("--task", choices=TASKS, required=True)
    index.add_argument("--source", help="CIFAR Python train/test file, or COCO instances JSON")
    index.add_argument("--source-split", choices=("train", "test"), help="official CIFAR source split")
    index.add_argument("--images-dir", help="ADE images directory")
    index.add_argument("--masks-dir", help="ADE class-ID annotations directory")
    index.add_argument("--questions", help="official VQA questions JSON")
    index.add_argument("--annotations", help="official VQA annotations JSON")
    index.add_argument("--out-dir", required=True)
    prepare = sub.add_parser("prepare", help="construct public manifests from supplied IDs/config")
    if task is None:
        prepare.add_argument("--task", choices=TASKS, required=True)
    prepare.add_argument("--records", required=True)
    prepare.add_argument("--split-config", required=True)
    prepare.add_argument("--out-dir", required=True)
    partitions = sub.add_parser("check-partitions", help="check disjoint validation/test units")
    partitions.add_argument("--validation", required=True)
    partitions.add_argument("--test", required=True)
    partitions.add_argument("--paper-sizes", action="store_true",
                            help="require the paper's evaluation counts or question-wise halves")
    for name in ("check", "score"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--artifact", "--predictions", dest="artifact", required=True)
        command.add_argument("--output", help="write JSON receipt (otherwise stdout)")
        if name == "score":
            command.add_argument("--annotations", required=True)
            command.add_argument("--questions", help="official VQAv2 questions JSON")
            command.add_argument("--offline-test", action="store_true")
            command.add_argument("--topk", type=int, choices=[1], default=1)
            command.add_argument("--num-classes", "--num_classes", type=int, choices=[150], default=150)
    args = parser.parse_args(argv)
    try:
        if args.command == "check-partitions":
            validation, test = load_manifest(args.validation), load_manifest(args.test)
            require(task is None or task == validation["task"], "script task differs from manifest")
            validate_partitions(validation, test, paper_sizes=args.paper_sizes)
            result = {"task": validation["task"], "disjoint": True, "paper_sizes_checked": args.paper_sizes,
                      "validation_count": len(validation["records"]), "test_count": len(test["records"])}
            code = 0
        elif args.command == "index":
            result = index_dataset(task or args.task, args.out_dir, source=args.source,
                                   source_split=args.source_split, images_dir=args.images_dir,
                                   masks_dir=args.masks_dir, questions_path=args.questions,
                                   annotations_path=args.annotations)
            code = 0
        elif args.command == "prepare":
            result = prepare_manifests(task or args.task, args.records, args.split_config, args.out_dir)
            code = 0
        else:
            manifest = load_manifest(args.manifest)
            require(task is None or task == manifest["task"], "script task differs from manifest")
            if args.command == "check":
                result = check_artifact(manifest, args.artifact)
                code = 0 if result["passed"] else 2
            else:
                result = score_artifact(manifest, args.artifact, args.annotations,
                                        questions_path=args.questions, offline_test=args.offline_test)
                if manifest["partition"] == "test":
                    native = result.get("evaluator") or {}
                    value = native.get("unrounded_value", native.get("value"))
                    valid = result["internal_checks"]["passed"]
                    result.update(valid=valid, quality_threshold=CORE_THRESHOLDS[manifest["task"]],
                                  qualified=qualifies(manifest["task"], value, valid=valid))
                code = 0 if result["status"] == "scored" else 2
    except (ContractError, OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        result, code = {"status": "error", "error": str(exc)}, 2
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if getattr(args, "output", None):
        Path(args.output).write_text(output)
    else:
        print(output, end="")
    return code
