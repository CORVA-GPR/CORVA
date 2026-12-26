"""Prepare a frozen new-run configuration and launch the current controller."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from . import IMPLEMENTATION
from .executor import DockerTools, ReActExecutor, WORKER_PROMPT
from .tasks import load_manifest
from .tasks.protocol import CORE_THRESHOLDS, annotation_snapshot
from .retrieval import online_settings
from .usage import ChatProvider, json_bytes, sha256


def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def dataset_snapshot(root):
    root=Path(root).resolve()
    if not root.is_dir(): raise ValueError("Online dataset root must exist")
    result={}
    for path in sorted(root.rglob("*")):
        if path.is_symlink(): raise ValueError("Dataset root cannot include symlinks to undeclared data")
        if path.is_file(): result[str(path.relative_to(root))]=hash_file(path)
    if not result: raise ValueError("Dataset root is empty")
    return result


def implementation_snapshot():
    """Bind newly initialized runs to the actual installed controller sources."""
    root=Path(__file__).resolve().parent.parent
    return {str(path.relative_to(root)):hash_file(path)
            for path in sorted((root/"corva").rglob("*.py"))}


def single_gpu_count(selection):
    """Use one GPU by device ID or an empty selector for CPU."""
    if selection=="": return 0
    if not isinstance(selection,str) or not selection.startswith("device="):
        raise ValueError("Select one GPU with --gpus device=<index-or-UUID>, or use an empty value for CPU")
    device=selection[7:]
    if not device or device=="all" or any(c in device for c in ',\"\' \t\n'):
        raise ValueError("The frozen allocation must select exactly one GPU")
    return 1


def make_manifest(task_manifest, seed):
    task=task_manifest["task"]
    threshold=CORE_THRESHOLDS[task]
    permissions=["read_file","write_file","run_python","evaluate"]
    predicates={"data_ready":{"field":"data_ready","op":"eq","value":True},
                "artifact_valid":{"field":"artifact_valid","op":"eq","value":True},
                "has_validation":{"field":"validation_score","op":"exists"},
                "quality_target":{"field":"validation_score","op":"ge","value":threshold}}
    operation={"input_contract":["data_ready"],"output_contract":["artifact_valid"],
               "tool_permissions":permissions,"stage_cap":[100,32000],"checker_reserve":[8,2000],
               "entry_kinds":["react"],"replay_safe":False}
    # A scoreable prediction with missing delivery dependencies can have
    # both an active repair and an improvement opportunity.
    improve={**operation,"input_contract":["data_ready","has_validation"],
             "output_contract":["artifact_valid","quality_target"]}
    return {"task_contract_version":task+":"+sha256(task_manifest),"schema_version":"corva-1",
            "executor_version":ReActExecutor.version,"permission_version":sha256(permissions),
            "metric_version":task+"-native-v1","validation_partition":sha256(task_manifest["records"]),
            "workspace_hash":"computed-per-round","allowed_tools":permissions,
            "read_only_tools":["read_file","evaluate"],"worker_prompt":WORKER_PROMPT,
            "fields":{"data_ready":{"type":"boolean"},"artifact_exists":{"type":"boolean"},
                      "prediction_valid":{"type":"boolean"},"model_bundle_ready":{"type":"boolean"},
                      "delivery_diagnostic":{"type":"array","items":{"type":"string"}},
                      "artifact_valid":{"type":"boolean"},"validation_score":{"type":"number"}},
            "predicates":predicates,"derivations":{},"operations":{"deliver":operation,"improve":improve},
            "gap_registry":{"delivery":{"kind":"delivery","target_predicate":"artifact_valid","prerequisites":["data_ready"]},
                            "quality":{"kind":"quality","target_predicate":"quality_target",
                                       "prerequisites":["data_ready","has_validation"]}},
            "seed":seed,"quality_threshold":threshold}


def run_sweep(config):
    from .sweeps import validate_sweep
    sweep = validate_sweep(config.get("sweep"), config.get("budget", [500,128000]),
                           config.get("run_timeout_seconds", 172800))
    if sweep and sweep["axis"] in {"input","cost"}:
        provider = config.get("provider", {})
        if provider.get("model") != "gpt-4o-2024-11-20" or provider.get("kind") == "mlx_local":
            raise ValueError("Input and cost reservations require the reference GPT-4o model")
        if sweep["axis"] == "cost" and config.get("retrieval", {}).get("mode", "exact") != "exact":
            raise ValueError("Use Exact for cost sweeps so no embedding charges are omitted")
    return sweep


def set_sweep(config, sweep):
    """Specify one resource limit before freezing the configuration."""
    if "sweep" in config and config["sweep"] != sweep:
        raise ValueError("Mismatched sweep in the supplied template")
    config["sweep"] = sweep
    if isinstance(sweep, dict) and sweep.get("axis") == "generated":
        config["budget"] = [config["budget"][0], sweep.get("limit")]
    run_sweep(config)


def validation_inputs(task, annotations, questions, dataset, workspace, ledger):
    """Bind private labels and public questions to the evaluator's actual inputs."""
    data, space, store = map(lambda p: Path(p).resolve(), (dataset, workspace, ledger))
    for a, b in ((data, space), (data, store), (space, store)):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("Data/workspace/Writer stores overlap")
    files = annotation_snapshot(task, annotations, excluded_roots=(data, space, store))
    if task["task"] == "vqa" and not questions:
        raise ValueError("VQAv2 requires --questions inside the online data root")
    if questions:
        path = Path(questions).resolve()
        if not path.is_file() or not path.is_relative_to(data):
            raise ValueError("Questions must be an existing file inside the online data root")
        return files, hash_file(path)
    return files, None


def verify_validation_inputs(config, task):
    files, questions = validation_inputs(task, config["validation_annotations"],
        config.get("validation_questions"), config["dataset_root"], config["workspace"], config["run_directory"])
    if (files != config.get("validation_annotation_files", files)
            or files["annotations"] != config.get("validation_annotations_sha256", files["annotations"])):
        raise ValueError("Validation annotations or ADE masks changed")
    if config.get("validation_questions_sha256", questions) != questions:
        raise ValueError("Validation questions changed")
    if config.get("implementation") == IMPLEMENTATION and (
            "validation_annotation_files" not in config or "validation_questions_sha256" not in config):
        raise ValueError("Missing frozen evaluator inputs. Initialize a new run")


def init_command(args):
    gpu_count=single_gpu_count(args.gpus)
    task_manifest=load_manifest(args.task_manifest)
    if task_manifest["partition"]!="validation": raise ValueError("Online manifest must be validation")
    dataset=Path(args.dataset_root).resolve()
    annotation=Path(args.annotations).resolve()
    if annotation.is_relative_to(dataset): raise ValueError("Evaluator annotations must be outside worker dataset mount")
    snapshot=dataset_snapshot(dataset)
    workspace=Path(args.workspace).resolve()
    run_directory=Path(args.run_directory).resolve()
    if workspace.is_relative_to(dataset) or dataset.is_relative_to(workspace):
        raise ValueError("Workspace and dataset trees must be disjoint")
    if run_directory.is_relative_to(workspace) or workspace.is_relative_to(run_directory):
        raise ValueError("Durable Writer store must be outside the worker workspace")
    label_files, questions_hash = validation_inputs(task_manifest, annotation, args.questions,
                                                      dataset, workspace, run_directory)
    if any(Path(args.output).resolve().is_relative_to(root) for root in (dataset,workspace)):
        raise ValueError("Keep the evaluator configuration outside the worker mounts")
    config={"schema_version":1,"implementation":IMPLEMENTATION,
            "source_files_sha256":implementation_snapshot(),
            "run_id":args.run_id,"manifest":make_manifest(task_manifest,args.seed),
            "task_manifest":str(Path(args.task_manifest).resolve()),"task_manifest_sha256":hash_file(args.task_manifest),
            "dataset_root":str(dataset),"dataset_files":snapshot,"dataset_snapshot_hash":sha256(snapshot),
            "validation_annotations":str(annotation),"validation_annotations_sha256":label_files["annotations"],
            "validation_annotation_files":label_files,"validation_questions_sha256":questions_hash,
            "validation_questions":str(Path(args.questions).resolve()) if args.questions else None,
            "workspace":str(workspace),"run_directory":str(run_directory),"artifact":"predictions.json",
            "require_model_bundle":True,
            "supervise_checker":True,
            "budget":[500,128000],"max_rounds":20,"controller_max_output":4096,"worker_max_output":4096,
            "stage_timeout_seconds":7200,"run_timeout_seconds":172800,
            "resource_limits":{"gpu_count":gpu_count,
                "gpu_allocation_seconds":172800 if gpu_count else None,
                "checker_memory_bytes":8*1024**3,"strict_host_memory":True},
            "provider":{"model":"gpt-4o-2024-11-20","temperature":0.2,"top_p":0.95,
                        "seed":args.seed,"context_window":128000,"api_key_env":"OPENAI_API_KEY"},
            "sandbox":{"image":args.image,"gpus":args.gpus,"memory":"32g","cpus":8},
            "dataset_description":{"online_data_only":"caller must audit image/training-label membership",
                 "validation_feedback":"Use the evaluate tool; evaluator labels are not mounted",
                 "note":"This run uses the supplied manifest, workspace and development bank."},
            "initialization":"empty experience bank and empty accepted set"}
    config["retrieval"]={"mode":args.retrieval_mode}
    if args.sweep:
        axis, cap = args.sweep
        set_sweep(config, {"axis":axis, "limit":int(cap)})
    if args.context_k is not None:
        config["retrieval"]["context_k"] = args.context_k
    if args.retrieval_control or args.retrieval_mode != "exact":
        config["retrieval"]["role_token_limit"] = 4000
    if args.bank:
        config.update(bank_path=str(Path(args.bank).resolve()),bank_sha256=hash_file(args.bank),
                      initialization="frozen development bank and empty accepted set")
    if args.retrieval_index:
        from .retrieval_index import load_index
        from .contracts import digest
        config["retrieval"].update(index_path=str(Path(args.retrieval_index).resolve()),
                                   index_sha256=digest(load_index(args.retrieval_index)))
    for op in args.replay_safe_operation:
        config["manifest"]["operations"][op]["replay_safe"] = True
    online_settings(config)
    target=Path(args.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists(): raise ValueError("Config already exists; use another path instead of overwriting a frozen run")
    target.write_text(json_bytes(config).decode()+"\n",encoding="utf8")
    print(json.dumps({"config":str(target),"manifest_hash":sha256(config),"task":task_manifest["task"],
                      "run_origin":"new_configuration"},indent=2))


def validate_config(config):
    run_sweep(config)
    if config.get("schema_version")!=1: raise ValueError("Unknown runtime config schema")
    source_root=Path(__file__).resolve().parent.parent
    for name,expected in config.get("source_files_sha256",{}).items():
        path=(source_root/name).resolve()
        if not path.is_relative_to(source_root) or hash_file(path)!=expected:
            raise ValueError("Frozen implementation changed: "+name)
    if config.get("implementation") == IMPLEMENTATION and config.get("source_files_sha256")!=implementation_snapshot():
        raise ValueError("Frozen implementation file inventory changed")
    if config.get("implementation") == IMPLEMENTATION:
        if single_gpu_count(config["sandbox"].get("gpus",""))!=config["resource_limits"]["gpu_count"]:
            raise ValueError("GPU device selection and allocation count differ")
    if hash_file(config["task_manifest"])!=config["task_manifest_sha256"]: raise ValueError("Task manifest changed")
    if hash_file(config["validation_annotations"])!=config["validation_annotations_sha256"]: raise ValueError("Validation annotations changed")
    snapshot=dataset_snapshot(config["dataset_root"])
    if snapshot!=config["dataset_files"] or sha256(snapshot)!=config["dataset_snapshot_hash"]:
        raise ValueError("Online dataset snapshot changed")
    if config["manifest"]["executor_version"]!=ReActExecutor.version or config["manifest"]["worker_prompt"]!=WORKER_PROMPT:
        raise ValueError("Worker revision changed: freeze a new run manifest")
    workspace=Path(config["workspace"]).resolve()
    output=Path(config["run_directory"]).resolve()
    task = load_manifest(config["task_manifest"])
    if task["partition"] != "validation":
        raise ValueError("Hidden evaluation cannot enter online run")
    verify_validation_inputs(config, task)
    if "initial_workspace_hashes" in config and not (output/"ledger.sqlite3").exists():
        expected=config["initial_workspace_hashes"]
        if not isinstance(expected,dict): raise ValueError("Initial workspace snapshot must be a hash map")
        initial={}
        for path in sorted(workspace.rglob("*")):
            if path.is_symlink(): raise ValueError("Initial workspace contains symlinks")
            if path.is_file(): initial[str(path.relative_to(workspace))]=hash_file(path)
        if initial!=expected:
            raise ValueError("Initial workspace changed since paired-suite preparation")
    from .variants import variant_spec
    variant_spec(config.get("variant","corva"))
    if config.get("bank_path") and hash_file(config["bank_path"]) != config.get("bank_sha256"):
        raise ValueError("Initial memory snapshot hash mismatch")
    if config["manifest"]["task_contract_version"] != task["task"] + ":" + sha256(task):
        raise ValueError("Manifest does not match the frozen validation task")
    if config["manifest"]["quality_threshold"] != CORE_THRESHOLDS[task["task"]]:
        raise ValueError("Fixed native threshold differs from the task protocol")
    online_settings(config)


def build_tools(config):
    if config.get("sandbox",{}).get("backend")=="trusted_fixed_program":
        from .trusted_tools import TrustedProgramTools
        return TrustedProgramTools(config["workspace"],config["dataset_root"],config["sandbox"])
    return DockerTools(config["workspace"],config["dataset_root"],config["sandbox"])


def build_provider(config):
    settings=config["provider"]
    if settings.get("kind")=="mlx_local":
        from .local_process import ProcessLocalProvider
        return ProcessLocalProvider(settings)
    key=settings.get("api_key_env","OPENAI_API_KEY")
    if not os.environ.get(key) and not (settings.get("local_endpoint") and settings.get("requires_api_key") is False):
        raise ValueError(f"Set {key} before a paid model launch")
    return ChatProvider(settings)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("init",help="Freeze a NEW experiment from actual local data")
    for name in ("task-manifest","dataset-root","annotations","workspace","run-directory","run-id","image","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--questions")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--bank",help="Verified development episode JSON")
    p.add_argument("--retrieval-mode",choices=("exact","semantic","hybrid"),default="exact")
    p.add_argument("--sweep", nargs=2, metavar=("AXIS","LIMIT"),
                   help="One resource limit, e.g. --sweep input 80000 or --sweep cost 10")
    p.add_argument("--context-k",type=int,choices=(0,4,8),help="Context-only control with fixed Profiles and Budget")
    p.add_argument("--retrieval-control",action="store_true",help="Apply the 4,000-token cap to Exact as well")
    p.add_argument("--retrieval-index",help="Frozen, receipt-backed index for Semantic/Hybrid")
    p.add_argument("--replay-safe-operation",action="append",choices=("deliver","improve"),default=[],
                   help="Explicitly attest this operation tolerates replay on current state")
    p.add_argument("--gpus",default="device=0")
    p=sub.add_parser("preflight",help="Check immutable inputs without a model call")
    p.add_argument("--config",required=True)
    p=sub.add_parser("run",help="Run CORVA with actual model calls and isolated tools")
    p.add_argument("--config",required=True)
    p=sub.add_parser("resume",help="Resume original durable requests without reissue")
    p.add_argument("--config",required=True)
    p=sub.add_parser("recover",help="Inspect or reconcile original receipts; never reissue a call")
    p.add_argument("--config",required=True)
    recovery_action=p.add_mutually_exclusive_group()
    recovery_action.add_argument("--receipt",help="Original reconciliation envelope JSON; omit for status only")
    recovery_action.add_argument("--interrupt-tool",metavar="OPERATION_ID",
        help="Clean up a bound Docker tool after its original controller died")
    p.add_argument("--reason",help="Required audit reason for --interrupt-tool")
    p=sub.add_parser("offline-score",help="Run the sealed selected model on held-out images, then score offline")
    for name in ("run-directory","task-manifest","dataset-root","annotations","output-directory","image"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--questions")
    p.add_argument("--gpus",default="device=0")
    p=sub.add_parser("offline-incumbents",help="Score every validation-selected incumbent offline for FQB")
    for name in ("run-directory","task-manifest","dataset-root","annotations","image"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--output-directory",help="Defaults to the run's sibling offline directory")
    p.add_argument("--questions")
    p.add_argument("--gpus",default="device=0")
    args=parser.parse_args(argv)
    if args.command=="init": return init_command(args)
    if args.command=="offline-score":
        from .submission import offline_score
        result=offline_score(args.run_directory,args.task_manifest,args.dataset_root,args.annotations,
            args.output_directory,{"image":args.image,"gpus":args.gpus},questions=args.questions)
        print(json.dumps(result,indent=2)); return
    if args.command=="offline-incumbents":
        from .submission import offline_score_incumbents
        result=offline_score_incumbents(args.run_directory,args.task_manifest,args.dataset_root,args.annotations,
            args.output_directory,{"image":args.image,"gpus":args.gpus},questions=args.questions)
        print(json.dumps(result,indent=2)); return
    config=json.loads(Path(args.config).read_text())
    if args.command=="recover":
        from .writer import Writer
        from .recovery import resume_plan,reconcile_operation,recover_supervised_operations,cleanup_interrupted_tool
        if args.interrupt_tool and (not args.reason or not args.reason.strip()):
            parser.error("recover --interrupt-tool requires a nonempty --reason")
        if args.reason and not args.interrupt_tool:
            parser.error("recover --reason is only used with --interrupt-tool")
        writer=Writer(config["run_directory"],config["run_id"],config,config.get("budget",[500,128000]))
        try:
            recovery=recover_supervised_operations(writer)
            if args.receipt: reconcile_operation(writer,json.loads(Path(args.receipt).read_text()))
            if args.interrupt_tool:
                cleanup_interrupted_tool(writer,args.interrupt_tool,reason=args.reason)
            print(json.dumps(dict(resume_plan(writer),supervised_recovery=recovery),indent=2)); writer.export()
        finally: writer.close()
        return
    validate_config(config)
    tools=build_tools(config)
    if args.command=="preflight":
        print(json.dumps({"status":"inputs_valid","model_called":False,"manifest_hash":sha256(config)},indent=2)); return
    from .runtime import Controller
    controller=Controller(config,build_provider(config),tools)
    try:
        result=controller.run()
        print(json.dumps(result,indent=2))
    finally:
        controller.writer.close()
    if result["status"]=="audit_incomplete": raise SystemExit(2)


if __name__=="__main__":
    main()
