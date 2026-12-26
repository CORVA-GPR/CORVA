"""Prepare paired controller runs and summarize their local ledgers."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

from .cli import set_sweep, validate_config
from .files import file_digest
from .resources import ResourceLimits, atomic_json
from .runtime import workspace_snapshot
from .supervisor import run_limited
from .usage import sha256
from .variants import variant_spec

DEFAULT_VARIANTS=("corva","mono1","mono2","mono3","repair_first","no_observation","no_construct","no_select",
           "no_probe","no_retry","no_correction","no_recovery","no_probe_retry")
SUPPORTED=DEFAULT_VARIANTS+("mono2_no_recovery","mono2_feedback")


def _read(path): return json.loads(Path(path).read_text())


def _paired_inputs(config):
    """Bind the inputs shared across controllers, independent of trial paths."""
    keys = ("manifest", "provider", "budget", "max_rounds", "task_manifest_sha256",
            "validation_annotations_sha256", "validation_annotation_files",
            "validation_questions_sha256", "dataset_snapshot_hash", "initial_workspace_hashes",
            "bank_sha256", "resource_limits", "stage_timeout_seconds", "run_timeout_seconds",
            "require_model_bundle", "controller_max_output", "worker_max_output", "retrieval",
            "source_files_sha256", "workflow", "dataset_description", "sweep", "blocker_order",
            "sandbox", "artifact", "extra_observations", "supervise_checker")
    inputs = {k: copy.deepcopy(config.get(k)) for k in keys}
    # The same fixed program may have a different absolute workspace prefix
    # in each arm. Preserve every other argv component, digest and image ID.
    root = Path(config["workspace"])
    for program in (inputs["sandbox"] or {}).get("programs", []):
        program["args"] = [
            {"workspace_relative": str(Path(a).relative_to(root))}
            if Path(a).is_absolute() and Path(a).is_relative_to(root) else a
            for a in program["args"]
        ]
    return inputs


def _workflow_protocol(config):
    """Two initializations of one task must use the same evaluation protocol."""
    shared = _paired_inputs(config)
    for field in ("initial_workspace_hashes", "dataset_snapshot_hash", "dataset_description", "workflow"):
        shared.pop(field)
    # Suite seed IDs replace both template seeds before any launch.
    for section in ("manifest", "provider"):
        shared[section].pop("seed", None)
    if shared["retrieval"]:
        shared["retrieval"].pop("index_path", None)  # compare the index digest
    return sha256(shared)


def prepare_suite(spec_path,output):
    spec_path=Path(spec_path).resolve(); spec=_read(spec_path)
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError("Use a new suite directory")
    tasks=spec["tasks"]; seeds=spec["seeds"]
    if spec.get("require_four_tasks",True) and set(tasks)!={"cifar","coco","ade","vqa"}:
        raise ValueError("A four-task suite needs cifar/coco/ade/vqa configurations")
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError("Provide distinct explicit new-run seeds")
    variants=[variant_spec(v)["name"] for v in spec.get("variants",DEFAULT_VARIANTS)]
    if len(set(variants))!=len(variants): raise ValueError("Duplicate controller variant")
    if not tasks or not variants:
        raise ValueError("Declare tasks and at least one controller")
    # An extension cohort has two independent starting configurations per task.
    extension = any(isinstance(item, dict) for item in tasks.values())
    if extension and any(not isinstance(v, dict) or set(v) != {"I1","I2"} for v in tasks.values()):
        raise ValueError("Each workflow task needs I1 and I2 configurations")
    bases={}
    units = [(task, workflow, path) for task, item in tasks.items()
             for workflow, path in (item.items() if extension else [("", item)])]
    for task,workflow,path in units:
        if task not in {"cifar","coco","ade","vqa"}:
            raise ValueError("Unknown visual task")
        config_path=Path(path)
        if not config_path.is_absolute(): config_path=spec_path.parent/config_path
        base=_read(config_path)
        if "sweep" in spec:
            set_sweep(base, spec["sweep"])
        validate_config(base)
        if not extension and base.get("workflow"):
            raise ValueError("Use the I1/I2 matrix for workflow configurations")
        if extension and base.get("workflow") and base["workflow"] != workflow:
            raise ValueError("Workflow template identity disagrees with I1/I2")
        if _read(base["task_manifest"])["task"]!=task: raise ValueError("Task/config mismatch")
        if Path(base["run_directory"],"ledger.sqlite3").exists():
            raise ValueError("Suite template must precede any launch; do not copy a progressed run")
        source=Path(base["workspace"])
        initial={name:info["sha256"] for name,info in workspace_snapshot(source).items()}
        if any(p.is_symlink() for p in source.rglob("*")): raise ValueError("Initial workspace contains symlinks")
        if output.is_relative_to(source.resolve()):
            raise ValueError("Keep the suite output outside the initial workspace")
        if extension:
            workflow_hash = sha256([initial,base["dataset_snapshot_hash"],base.get("dataset_description")])
            for (other_task, _), (earlier, _, _) in bases.items():
                if task == other_task and _workflow_protocol(base) != _workflow_protocol(earlier):
                    raise ValueError("Workflow comparison changes the cohort, bank, worker or protocol")
            if any(t==task and rec[2]==workflow_hash for (t,_),rec in bases.items()):
                raise ValueError("I1 and I2 must differ in actual workflow inputs")
        bases[(task,workflow)]=(base,initial,workflow_hash if extension else None)
    conditions = {sha256(b.get("sweep")) for b,_,_ in bases.values()}
    if len(conditions) != 1:
        raise ValueError("Use a separate suite per sweep condition")
    output.mkdir(parents=True,exist_ok=True)
    runs=[]
    for (task,workflow),(base,initial,_) in sorted(bases.items()):
        for seed in seeds:
            for variant in variants:
                unit = f"{task}-{workflow}" if workflow else task
                name=f"{unit}-seed{seed}-{variant}"
                root=output/name; workspace=root/"workspace"
                source=Path(base["workspace"])
                if source.exists(): shutil.copytree(source,workspace)
                else: workspace.mkdir(parents=True)
                copied={name:info["sha256"] for name,info in workspace_snapshot(workspace).items()}
                if any(p.is_symlink() for p in workspace.rglob("*")) or copied!=initial:
                    raise ValueError("Initial workspace changed during paired-suite copying")
                config=copy.deepcopy(base)
                config.update(run_id=name,variant=variant,workspace=str(workspace),
                    run_directory=str(root/"ledger"),initial_workspace_hashes=initial,
                    blocker_order=spec.get("blocker_order",base.get("blocker_order",list(base["manifest"]["gap_registry"]))),
                    experiment_origin="new_paired_suite")
                if workflow:
                    config["workflow"]=workflow
                config["manifest"]["seed"]=seed; config["provider"]["seed"]=seed
                # Absolute argv under the initial workspace may be relocated;
                # program bytes and all public data remain identical.
                for program in config.get("sandbox",{}).get("programs",[]):
                    program["args"]=[str(workspace/Path(a).relative_to(source))
                        if Path(a).is_absolute() and Path(a).is_relative_to(source) else a for a in program["args"]]
                config["paired_inputs_hash"]=sha256(_paired_inputs(config))
                file=root/"config.json"; atomic_json(file,config)
                runs.append({"task":task,"workflow":workflow or None,"seed":seed,"variant":variant,"run_id":name,
                    "config":str(file.relative_to(output)),"config_sha256":file_digest(file),
                    "paired_inputs_hash":config["paired_inputs_hash"]})
    result={"schema_version":3, "expected_launches":len(units)*len(variants)*len(seeds),
        "design":{"units":[[task, workflow or None] for task,workflow,_ in units],
                  "seeds":seeds, "variants":variants},
        "sweep":next(iter(bases.values()))[0].get("sweep"),"run_origin":"new_paired_suite","runs":runs,
        "source_suite_sha256":file_digest(spec_path)}
    atomic_json(output/"suite.json",result)
    return result


def load_suite(path):
    path=Path(path).resolve(); suite=_read(path)
    if (not suite["runs"] or len({row["run_id"] for row in suite["runs"]}) != len(suite["runs"])
            or len(suite["runs"]) != suite.get("expected_launches",len(suite["runs"]))):
        raise ValueError("Duplicate or missing declared launch")
    schema = suite.get("schema_version", 2)
    if schema not in (2, 3):
        raise ValueError("Unsupported suite schema")
    if schema == 3:
        design = suite.get("design", {})
        planned = {(task, workflow, seed, variant)
                   for task, workflow in design.get("units", [])
                   for seed in design.get("seeds", []) for variant in design.get("variants", [])}
        actual = {(r["task"], r.get("workflow"), r["seed"], r["variant"]) for r in suite["runs"]}
        if len(actual) != len(suite["runs"]) or actual != planned:
            raise ValueError("Duplicate or missing trial identity in the declared design")
    shared = {}
    trial_paths = set()
    for row in suite["runs"]:
        file=path.parent/row["config"]
        if not file.resolve().is_relative_to(path.parent) or file_digest(file)!=row["config_sha256"]:
            raise ValueError("Frozen suite config changed or escaped its root")
        config=_read(file)
        if (config.get("sweep") != suite.get("sweep") or row.get("workflow") != config.get("workflow") or row["seed"] != config["manifest"]["seed"]
                or row["seed"] != config["provider"]["seed"]
                or row["variant"] != config["variant"] or row["run_id"] != config["run_id"]
                or row["task"] != _read(config["task_manifest"])["task"]):
            raise ValueError("Frozen trial identity changed")
        if config["paired_inputs_hash"]!=row["paired_inputs_hash"]: raise ValueError("Pairing identity changed")
        for field in ("workspace", "run_directory"):
            directory = Path(config[field]).resolve()
            if directory in trial_paths:
                raise ValueError("Paired launches must not share a workspace or ledger")
            trial_paths.add(directory)
        measured = sha256(_paired_inputs(config))
        if schema == 3 and measured != row["paired_inputs_hash"]:
            raise ValueError("Frozen paired input contents changed")
        key=(row["task"],row.get("workflow"),row["seed"])
        # Check actual shared inputs even when reading a legacy v2 suite.
        identity = (row["paired_inputs_hash"], measured)
        if shared.setdefault(key, identity) != identity:
            raise ValueError("Unmatched paired inputs")
    return path,suite


def launch_suite(path,*,preflight=False,max_launches=None,variants=None):
    path,suite=load_suite(path); receipts=[]
    if max_launches is not None and max_launches<=0: raise ValueError("max_launches must be positive")
    for row in suite["runs"]:
        if variants and row["variant"] not in variants: continue
        if max_launches is not None and len(receipts)>=max_launches: break
        file=path.parent/row["config"]; config=_read(file)
        directory=file.parent
        command=[sys.executable,"-m","corva","preflight" if preflight else "run","--config",str(file)]
        receipt=run_limited(command,cwd=Path(__file__).resolve().parent.parent,
            limits=ResourceLimits(wall_seconds=300 if preflight else config.get("run_timeout_seconds",172800)+60,
                                  output_bytes=16_000_000),trusted_fixed_program=True,
            receipt_path=directory/("preflight.json" if preflight else "launch.json"))
        receipts.append({"run_id":row["run_id"],"status":receipt["status"],"returncode":receipt["returncode"]})
        # No automatic retry on an unknown provider charge or any failed launch.
        if receipt["returncode"]!=0: break
    return receipts


def summarize_suite(path):
    from .metrics import aggregate_rows, read_run_metrics, paired_statistics
    path, suite = load_suite(path)
    rows = []
    for item in suite["runs"]:
        config = _read(path.parent / item["config"])
        row = {k: item[k] for k in ("run_id", "task", "seed", "variant", "paired_inputs_hash")}
        row["workflow"]=item.get("workflow")
        row.update(read_run_metrics(config))
        rows.append(row)
    matched = {}
    for arm,ref in [("no_recovery","mono2_no_recovery"), ("corva","mono2_feedback")]:
        subset = [row for row in rows if row["variant"] in {arm,ref}]
        if len({r["variant"] for r in subset}) == 2:
            matched[arm+"_vs_"+ref] = paired_statistics(subset, reference=ref)[arm]
    return {"run_origin": "new_paired_suite", "sweep": suite.get("sweep"), "rows": rows,
            "matched_controls": matched,
            "by_variant": aggregate_rows(rows),
            "paired_vs_two_pass": paired_statistics(rows),
            "paired_vs_corva": paired_statistics(rows, reference="corva"),
            "note": "Pooled counts use all declared launches. Seed means average tasks before sample SD. "
                    "Missing outcomes stay null; FQB requires original offline incumbent scores. "
                    "100% event penalties apply only to confirmed no-event launches."}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare"); p.add_argument("--spec",required=True); p.add_argument("--output",required=True)
    for name in ("preflight","run","summarize"):
        p=sub.add_parser(name); p.add_argument("--suite",required=True)
        if name!="summarize":
            p.add_argument("--max-launches",type=int); p.add_argument("--variants",nargs="+",choices=SUPPORTED)
    sub.add_parser("list")
    args=parser.parse_args(argv)
    if args.command=="prepare": result=prepare_suite(args.spec,args.output)
    elif args.command=="list": result={"implemented":list(SUPPORTED)}
    elif args.command=="summarize":
        result=summarize_suite(args.suite); atomic_json(Path(args.suite).parent/"summary.json",result)
    else: result=launch_suite(args.suite,preflight=args.command=="preflight",max_launches=args.max_launches,variants=args.variants)
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
