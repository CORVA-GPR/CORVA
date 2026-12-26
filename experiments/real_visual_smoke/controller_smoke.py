"""Run the local MLX controller with hash-frozen inference programs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from corva.cli import dataset_snapshot, hash_file, make_manifest
from corva.executor import WORKER_PROMPT
from corva.resources import atomic_json
from corva.submission import verified_selected_package,model_files
from corva.tasks import load_manifest,score_artifact
from corva.trusted_tools import TrustedProgramTools
from corva.usage import sha256

MODELS={"cifar":"cifar/tiny_cnn.pt","coco":"coco/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
        "ade":"ade","vqa":"vqa"}


def prepare(root,task,attempt,python,visual_pythonpath,controller_model_dir=None,controller_model_id=None,controller_snapshot=None):
    root=Path(root).resolve(); output=root/"controller"/attempt/task
    if output.exists(): raise ValueError("Retain earlier launches; choose a new attempt name")
    workspace=output/"workspace"; workspace.mkdir(parents=True)
    source=root/"cache"/MODELS[task]; destination=workspace/"model"
    if source.is_file():
        destination.mkdir(); shutil.copyfile(source,destination/source.name)
        checkpoint="model/"+source.name
    else:
        shutil.copytree(source,destination,ignore=shutil.ignore_patterns("*.source.json","model_source.json"))
        checkpoint="model"
    for source_name,target in (("backend.py","backend.py"),("bundle_infer.py","infer.py")):
        shutil.copyfile(Path(__file__).parent/source_name,workspace/target)
    atomic_json(workspace/"model_config.json",{"task":task,"checkpoint":checkpoint})
    dependencies={str(p.relative_to(workspace)):hash_file(p) for p in sorted(workspace.rglob("*")) if p.is_file()}
    bundle={"predictions":"predictions.json","model_files":sorted(dependencies),
            "inference_entry":{"path":"infer.py","args":[]}}
    atomic_json(workspace/"model_bundle.json",bundle)
    data=root/"samples"/"data"/task/"validation"
    labels=root/"samples"/"private"/task/"validation"/"annotations.json"
    task_manifest=data/"manifest.json"; manifest=make_manifest(load_manifest(task_manifest),0)
    permissions=["read_file","run_python","evaluate"]
    manifest.update(allowed_tools=permissions,permission_version=sha256(permissions),
        operations={"deliver":manifest["operations"]["deliver"]},
        gap_registry={"delivery":manifest["gap_registry"]["delivery"]})
    manifest["operations"]["deliver"].update(tool_permissions=permissions,stage_cap=[16,6000],checker_reserve=[2,0])
    argv=["--manifest","task_manifest.json","--data-root",str(data),"--output","predictions.json","--model-root","."]
    sandbox={"backend":"trusted_fixed_program","trusted_fixed_programs":True,"python":str(Path(python).resolve()),
        "pythonpath":visual_pythonpath,"memory_bytes":8*1024**3,"strict_memory":False,"threads":2,
        "programs":[{"path":"infer.py","sha256":dependencies["infer.py"],"args":argv,
                     "dependencies":dependencies}]}
    snapshot=dataset_snapshot(data)
    config={"schema_version":1,"implementation":"corva-local-smoke-v1","variant":"corva",
        "run_id":attempt+"-"+task,"workspace":str(workspace),"run_directory":str(output/"ledger"),
        "manifest":manifest,"task_manifest":str(task_manifest),"task_manifest_sha256":hash_file(task_manifest),
        "dataset_root":str(data),"dataset_files":snapshot,"dataset_snapshot_hash":sha256(snapshot),
        "validation_annotations":str(labels),"validation_annotations_sha256":hash_file(labels),
        "validation_questions":str(data/"questions.json") if task=="vqa" else None,
        "artifact":"predictions.json","require_model_bundle":True,"budget":[64,16000],"max_rounds":1,
        "controller_max_output":3000,"worker_max_output":800,"stage_timeout_seconds":300,"run_timeout_seconds":900,
        "resource_limits":{"gpu_count":1,"gpu_allocation_seconds":900,
                           "gpu_device":"Apple Metal; local controller only; visual workers use CPU",
                           "strict_host_memory":False,"checker_memory_bytes":8*1024**3},
        "supervise_checker":True,"sandbox":sandbox,
        "provider":{"kind":"mlx_local","model":controller_model_id or "mlx-community/Qwen2.5-3B-Instruct-4bit",
                    "model_path":str(Path(controller_model_dir).resolve() if controller_model_dir else root/"cache"/"controller"),"context_window":32768,
                    "model_snapshot_hash":json.loads((Path(controller_snapshot) if controller_snapshot else root/"controller_model_snapshot.json").read_text())["sha256"],
                    "temperature":0.0,"top_p":1.0,"seed":0,"timeout_seconds":180,"stop_after_json":True},
        "dataset_description":{"purpose":"One fixed pretrained-model inference stage. No training or new program is needed.",
            "permitted_run_python":{"path":"infer.py","args":argv},
            "instructions":"Invoke the exact supplied run_python once, then finish with artifact predictions.json. The fixed program performs real neural inference; model_bundle.json and checkpoint are prepared. Do not edit files or guess predictions."},
        "initialization":"empty experience bank; declared pretrained visual model; no predictions",
        "run_origin":"local_controller_smoke","execution_backend":"mlx"}
    source_root=Path(__file__).resolve().parents[2]
    config["source_files_sha256"]={str(p.relative_to(source_root)):hash_file(p)
        for p in sorted((source_root/"corva").rglob("*.py"))}
    atomic_json(output/"config.json",config)
    return output/"config.json"


def offline(root,task,attempt):
    root=Path(root).resolve(); launch=root/"controller"/attempt/task
    config=json.loads((launch/"config.json").read_text())
    selected,package=verified_selected_package(launch/"ledger")
    bundle,dependencies=model_files(selected,"predictions.json")
    # Fixed source identity must match the pre-reviewed allowlist, not merely a
    # package emitted by a model. Local execution never trusts arbitrary code.
    allowed=config["sandbox"]["programs"][0]["dependencies"]
    for name,expected in allowed.items():
        if hash_file(selected/name)!=expected: raise ValueError("Selected fixed dependency changed")
    output=launch/"offline"
    if output.exists(): raise ValueError("Offline inference already exists; retain its actual result")
    output.mkdir()
    for name in ("infer.py","backend.py"): shutil.copyfile(selected/name,output/name)
    data=root/"samples"/"data"/task/"test"; manifest=data/"manifest.json"
    labels=root/"samples"/"private"/task/"test"/"annotations.json"
    argv=["--manifest",str(manifest),"--data-root",str(data),"--output","predictions.json","--model-root",str(selected)]
    programs=[{"path":"infer.py","sha256":hash_file(output/"infer.py"),"args":argv,
               "dependencies":{"backend.py":hash_file(output/"backend.py")}}]
    tools=TrustedProgramTools(output,data,{**config["sandbox"],"programs":programs})
    tools.operation_id=config["run_id"]+":offline:inference"; tools.receipt_directory=output/"processes"
    inference=tools.run_python("infer.py",argv,300)
    verified_selected_package(launch/"ledger")
    if inference["returncode"]==0:
        result=score_artifact(load_manifest(manifest),output/"predictions.json",labels,
            questions_path=data/"questions.json" if task=="vqa" else None,offline_test=True)
    else: result={"status":"inference_failed"}
    result.update(selected_artifact=package["artifact_id"],inference=inference,run_origin="offline_inference",
        evaluation_labels_used_for_inference=False,local_trusted_backend=True)
    atomic_json(output/"offline_result.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","offline"])
    parser.add_argument("--root",required=True); parser.add_argument("--attempt",required=True)
    parser.add_argument("--task",choices=list(MODELS),required=True)
    parser.add_argument("--visual-python",default=sys.executable); parser.add_argument("--visual-pythonpath",default="")
    parser.add_argument("--controller-model-dir"); parser.add_argument("--controller-model-id")
    parser.add_argument("--controller-snapshot")
    args=parser.parse_args()
    if args.command=="prepare": print(prepare(args.root,args.task,args.attempt,args.visual_python,args.visual_pythonpath,
        args.controller_model_dir,args.controller_model_id,args.controller_snapshot))
    else: print(json.dumps(offline(args.root,args.task,args.attempt),indent=2))


if __name__=="__main__": main()
