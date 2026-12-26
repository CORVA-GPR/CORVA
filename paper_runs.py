"""Prepare, launch and score new paired CORVA suites from the repository root."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

from corva.experiments import SUPPORTED, launch_suite, load_suite, prepare_suite, summarize_suite
from corva.files import file_digest
from corva.resources import atomic_json
from corva.retrieval import bank_records, compatible, initial_profiles
from corva.submission import offline_score_incumbents
from corva.tasks.protocol import CORE_THRESHOLDS, validate_partitions

ROOT = Path("runs/paper")
SEEDS = (19, 23, 31, 43, 59)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args, out):
    if out.exists():
        raise ValueError(f"Choose a new name. {out} already exists")
    templates = args.templates.resolve()
    tasks = {}
    for task in CORE_THRESHOLDS:
        folder = templates / task
        if args.workflows:
            tasks[task] = {wf: str(folder / wf / "config.json") for wf in ("I1", "I2")}
        else:
            tasks[task] = str(folder / "config.json")
        configs = tasks[task].values() if args.workflows else (tasks[task],)
        for file in configs:
            config = read(Path(file))
            manifest = config["manifest"]
            if config.get("bank_path"):
                bank = bank_records(read(Path(config["bank_path"])))
                matches = sum(compatible(record, manifest) for record in bank)
                profiles = initial_profiles(bank, manifest)
                print(f"{file}: {matches}/{len(bank)} compatible episodes, {len(profiles)} reusable Profiles")
                if not matches:
                    print(f"WARNING: {file} has no compatible bank records", file=sys.stderr)
            if {"no_retry", "no_probe_retry"}.intersection(args.variants):
                if not any(op.get("replay_safe") for op in manifest["operations"].values()):
                    print(f"WARNING: {file} permits no same-entry retries", file=sys.stderr)
    spec = {"tasks": tasks, "seeds": list(args.seeds), "variants": args.variants}
    if args.sweep:
        axis, limit = args.sweep
        spec["sweep"] = {"axis": axis, "limit": int(limit)}
    ROOT.mkdir(parents=True, exist_ok=True)
    source = ROOT / (args.name + ".spec.json")
    with source.open("x", encoding="utf-8") as stream:
        json.dump(spec, stream, indent=2)
    try:
        suite = prepare_suite(source, out)
    except Exception:
        if not out.exists():
            source.unlink(missing_ok=True)
        raise
    print(f"{out}/suite.json  {suite['expected_launches']} planned launches, no model calls")


def check_or_launch(path, preflight):
    path, suite = load_suite(path)
    check = path.parent / "passed-preflight.json"
    if preflight:
        check.unlink(missing_ok=True)
    else:
        if not check.exists() or read(check)["suite"] != file_digest(path):
            raise ValueError("Run preflight for this suite first")
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY on the host")
        for trial in suite["runs"]:
            folder = (path.parent / trial["config"]).parent
            if (folder / "launch.json").exists() or (folder / "ledger/ledger.sqlite3").exists():
                raise ValueError(f"Already started: {folder}. Follow docs/recovery.md")
    receipts = launch_suite(path, preflight=preflight)
    for row in receipts:
        if row["returncode"] != 0:
            raise RuntimeError(f"Stopped at {row['run_id']}. Inspect {path.parent / row['run_id']}")
    if [r["run_id"] for r in receipts] != [r["run_id"] for r in suite["runs"]]:
        raise RuntimeError("Incomplete run list. Inspect the individual receipts")
    if preflight:
        atomic_json(check, {"suite": file_digest(path), "count": len(receipts)})
    print(f"{len(receipts)} successful {'preflights' if preflight else 'launch commands'}")


def score(path):
    path, suite = load_suite(path)
    pending = []
    checked = set()
    for row in suite["runs"]:
        config = read(path.parent / row["config"])
        task = row["task"]
        ledger = Path(config["run_directory"])
        if not (ledger / "result.json").is_file():
            raise ValueError(f"Missing final result in {ledger}. Finish the online suite first")
        key = "cifar_test" if task == "cifar" else task
        manifest = Path("manifests") / key / "test.json"
        if config["task_manifest"] not in checked:
            validate_partitions(config["task_manifest"], manifest, paper_sizes=True)
            checked.add(config["task_manifest"])
        data = Path("runs/data") / task / "test"
        labels = Path("prepared") / key / "annotations.json"
        questions = data / "questions.json" if task == "vqa" else None
        sandbox = {k: config["sandbox"][k] for k in ("image", "gpus")}
        pending.append((ledger, manifest, data, labels, sandbox, questions))
    for ledger, manifest, data, labels, sandbox, questions in pending:
        print(f"Scoring {ledger.parent.name}", flush=True)
        offline_score_incumbents(str(ledger), str(manifest), str(data), str(labels),
                                 sandbox=sandbox, questions=str(questions) if questions else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("prepare", help="freeze a new set of configurations")
    plan.add_argument("name")
    plan.add_argument("--variants", nargs="+", choices=SUPPORTED, required=True)
    plan.add_argument("--templates", type=Path, default=Path("runs/templates"))
    plan.add_argument("--workflows", action="store_true")
    plan.add_argument("--sweep", nargs=2, metavar=("AXIS", "LIMIT"))
    plan.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    for command in ("preflight", "run", "score", "summarize"):
        commands.add_parser(command, help="paid model calls" if command == "run" else command).add_argument("name")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        parser.error("Use a simple suite name with letters, digits, dash or underscore")
    out = ROOT / args.name
    path = out / "suite.json"
    if args.action == "prepare":
        prepare(args, out)
    elif args.action in ("preflight", "run"):
        check_or_launch(path, args.action == "preflight")
    elif args.action == "score":
        score(path)
    else:
        result = summarize_suite(path)
        atomic_json(out / "summary.json", result)
        print(out / "summary.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))
