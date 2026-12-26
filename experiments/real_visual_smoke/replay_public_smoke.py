"""Replay direct inference and scoring using exported samples and local checkpoints."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from corva.tasks import score_artifact
from backend import digest, write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--public-records",required=True)
    parser.add_argument("--out",required=True,help="new replay run directory")
    parser.add_argument("--cache",help="optional separate pretrained checkpoint cache")
    parser.add_argument("--no-download",action="store_true",help="require all pretrained checkpoint files already present")
    parser.add_argument("--device",choices=["cpu","mps","cuda"],default="cpu")
    args=parser.parse_args()
    public=Path(args.public_records).resolve(strict=True);out=Path(args.out).resolve()
    if out.exists(): raise ValueError("Replay destination must be new; previous results are retained")
    manifest=json.loads((public/"export_manifest.json").read_text())
    if manifest.get("public_evaluation_labels_included") is not True:
        raise ValueError("This evidence bundle does not include verified public evaluation labels")
    index={row["path"]:row for row in manifest["files"]}

    def verified(relative):
        path=(public/relative).resolve(strict=True)
        if not path.is_relative_to(public) or relative not in index or digest(path)!=index[relative]["export_sha256"]:
            raise ValueError("Exported file differs from its public manifest: "+relative)
        return path

    label_manifest=json.loads(verified("public_evaluation_labels_manifest.json").read_text())
    if label_manifest.get("public_dataset_labels_verified") is not True:
        raise ValueError("Missing native-source label verification")
    for row in label_manifest["files"]+label_manifest.get("public_question_files",[]):
        if row["path"] not in index or index[row["path"]]["original_sha256"]!=row["sha256"]:
            raise ValueError("Public label source hash is not bound to its exported file")
    # Verify all inputs before creating a replay result directory.
    to_copy=[name for name in index if name.startswith("samples/data/")]
    to_copy.extend(row["path"] for row in label_manifest["files"])
    to_copy.extend(["cache/cifar/tiny_cnn.pt","cache/cifar/tiny_cnn.pt.training.json","samples/sample_plan.json"])
    for name in to_copy: verified(name)
    out.mkdir(parents=True)
    for name in to_copy:
        destination=out/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(verified(name),destination)
    cache=Path(args.cache).resolve() if args.cache else out/"cache"
    script=Path(__file__).parent
    if not args.no_download:
        subprocess.run([sys.executable,str(script/"fetch_assets.py"),"--cache",str(cache),
                        "--tasks","coco","ade","vqa"],check=True)
    checkpoints={"cifar":out/"cache/cifar/tiny_cnn.pt",
                 "coco":cache/"coco/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
                 "ade":cache/"ade","vqa":cache/"vqa"}
    source_summary=json.loads(verified("real_smoke_summary.json").read_text())
    source_models={row["task"]:row["model_files"] for row in source_summary["observations"]}
    source_observations={(row["task"],row["partition"]):row for row in source_summary["observations"]}
    for task,checkpoint in checkpoints.items():
        for record in source_models[task]:
            source=checkpoint if checkpoint.is_file() else checkpoint/record["file"]
            if not source.is_file() or digest(source)!=record["sha256"]:
                raise ValueError("Replay checkpoint differs from the actual original run: "+task)
    observations=[]
    for task in ("cifar","coco","ade","vqa"):
        for role in ("validation","test"):
            data=out/"samples/data"/task/role;target=out/"direct"/task/role
            target.mkdir(parents=True)
            command=[sys.executable,str(script/"backend.py"),"infer","--inputs",str(data/"inputs.json"),
                     "--checkpoint",str(checkpoints[task]),"--output",str(target/"predictions.json"),
                     "--device",args.device,"--threads","2"]
            with (target/"process.log").open("w") as log:
                process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if process.returncode:
                write_json(target/"failure.json",{"status":"inference_failed","returncode":process.returncode})
                raise RuntimeError("Actual inference failed; retained log: "+str(target/"process.log"))
            result=score_artifact(data/"manifest.json",target/"predictions.json",
                out/"samples/private"/task/role/"annotations.json",
                questions_path=data/"questions.json" if task=="vqa" else None,offline_test=role=="test")
            write_json(target/"evaluation.json",result)
            if result["status"]!="scored": raise RuntimeError("Native scoring failed: "+str(target))
            inference=json.loads((target/"predictions.json.inference.json").read_text())
            metric=result["evaluator"]
            original=source_observations[(task,role)]
            matches_payload=inference["payload"]==original["payload"]
            matches_score=(metric["metric"]==original["metric"] and metric["scale"]==original["scale"]
                           and abs(metric["value"]-original["value"])<1e-10)
            observations.append({"task":task,"partition":role,"count":inference["count"],
                "metric":metric["metric"],"value":metric["value"],"scale":metric["scale"],
                "prediction_sha256":digest(target/"predictions.json"),
                "matches_recorded_payload_hashes":matches_payload,"matches_recorded_native_score":matches_score})
            print(json.dumps(observations[-1]),flush=True)
    write_json(out/"replay_summary.json",{"kind":"actual_public_bundle_visual_inference_replay",
        "all_eight_scored":len(observations)==8,"observations":observations,
        "all_payloads_and_scores_match_original":all(r["matches_recorded_payload_hashes"] and
                                                     r["matches_recorded_native_score"] for r in observations),
        "public_export_manifest_sha256":digest(public/"export_manifest.json"),
        "cifar_checkpoint_reused_without_retraining":True,"controller_replayed":False,
        "run_origin":"export_replay","program_sha256":digest(__file__)})


if __name__=="__main__":main()
