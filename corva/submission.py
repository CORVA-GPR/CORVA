"""Bind prediction payloads to model dependencies and run sealed offline inference."""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

from .executor import DockerTools, contained
from .tasks import load_manifest, score_artifact
from .tasks.common import canonical_hash, read_json
from .usage import AuditIncomplete, json_bytes, sha256
from .files import file_digest
from .resources import atomic_json
from .contracts import resolve_reference
from .tasks.protocol import CORE_METRICS, annotation_snapshot


def model_files(workspace, artifact):
    root=Path(workspace).resolve()
    spec_path=contained(root,"model_bundle.json",True)
    spec=read_json(spec_path)
    if not isinstance(spec,dict) or set(spec)!={"predictions","model_files","inference_entry"} or spec["predictions"]!=artifact:
        raise ValueError("Model bundle must bind the declared prediction artifact")
    files=spec["model_files"]
    entry=spec["inference_entry"]
    if not isinstance(files,list) or not files or any(not isinstance(f,str) for f in files) or len(set(files))!=len(files):
        raise ValueError("List every model/checkpoint/configuration dependency exactly once")
    if not isinstance(entry,dict) or set(entry)!={"path","args"} or not isinstance(entry["args"],list) or any(not isinstance(x,str) for x in entry["args"]):
        raise ValueError("Invalid sealed inference entry")
    if not isinstance(entry["path"],str) or not entry["path"].endswith(".py"):
        raise ValueError("Sealed inference entry must be a Python file")
    # These fixed arguments are supplied by the offline harness, never selected
    # by the model or a test annotation file.
    reserved=("--manifest","--data-root","--output","--model-root")
    if any(a.split("=",1)[0] in reserved for a in entry["args"]):
        raise ValueError("Inference arguments may not override the evaluator boundary")
    paths=[contained(root,name,True) for name in sorted(set(files+[entry["path"],"model_bundle.json"]))]
    return spec,paths


def _verify_package_files(directory, package):
    """The complete directory is mounted for inference, including imports."""
    if directory.is_symlink() or not directory.is_dir():
        raise AuditIncomplete("Sealed package directory is missing or redirected")
    found = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise AuditIncomplete("Sealed package contains a redirected dependency")
        if path.is_dir():
            continue
        name = str(path.relative_to(directory))
        if not path.is_file() or name not in package["files"]:
            raise AuditIncomplete("Unsealed file in the model package")
        if file_digest(path) != package["files"][name]:
            raise AuditIncomplete("Accepted model/prediction bytes changed")
        found.add(name)
    if found != set(package["files"]):
        raise AuditIncomplete("Sealed package files are missing")


def verified_selected_package(run_directory):
    root=Path(run_directory).resolve()
    result=json.loads((root/"result.json").read_text())
    connection=sqlite3.connect((root/"ledger.sqlite3").as_uri()+"?mode=ro",uri=True)
    try:
        row=connection.execute("SELECT payload FROM finalizations WHERE run_id=?",(result.get("run_id"),)).fetchone()
    finally:
        connection.close()
    if not row or json.loads(row[0])!=result:
        raise AuditIncomplete("Exported selection differs from durable finalization")
    if result.get("status")=="audit_incomplete" or not result.get("result"):
        raise ValueError("Run has no sealed accepted selection")
    package=result["result"]
    identifier=package["artifact_id"]
    payload={k:v for k,v in package.items() if k!="artifact_id"}
    if sha256(payload)!=identifier: raise AuditIncomplete("Selected package metadata changed")
    directory=root/"artifacts"/identifier
    _verify_package_files(directory, package)
    return directory,package


def offline_score(run_directory, task_manifest, dataset_root, annotations, output_directory,
                  sandbox, *, questions=None, timeout_seconds=7200):
    """Inference and labels are separate: only this host evaluator opens labels.

    Test images/questions must be in dataset_root; labels must be outside it and
    are never mounted into the inference container. No online state is changed.
    """
    model_root,package=verified_selected_package(run_directory)
    manifest, data, labels, binding = _offline_sources(run_directory, task_manifest, dataset_root,
                                                     annotations, sandbox, questions)
    return _score_package(run_directory, model_root, package, manifest, data, labels,
                          output_directory, sandbox, binding, questions, timeout_seconds)


def _offline_sources(run_directory, task_manifest, dataset_root, annotations, sandbox, questions):
    manifest = load_manifest(task_manifest)
    if manifest["partition"] != "test":
        raise ValueError("Offline command requires a test manifest")
    root, data, labels = map(lambda p: Path(p).resolve(), (run_directory, dataset_root, annotations))
    if not data.is_dir():
        raise ValueError("Test data directory is missing")
    if data.is_relative_to(root) or root.is_relative_to(data):
        raise ValueError("Test data and sealed run directories overlap")
    if labels.is_relative_to(data) or labels.is_relative_to(root):
        raise ValueError("Test labels must be outside the inference data mount and sealed run")
    snapshot = {}
    for path in sorted(data.rglob("*")):
        if path.is_symlink():
            raise ValueError("Test data snapshot cannot contain symlinks")
        if path.is_file():
            snapshot[str(path.relative_to(data))] = file_digest(path)
    label_files = annotation_snapshot(manifest, labels, excluded_roots=(data, root))
    final = read_json(root / "result.json")
    db = sqlite3.connect((root / "ledger.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        run = db.execute("SELECT manifest_hash FROM runs WHERE id=?", (final.get("run_id"),)).fetchone()
        if "validation_cohort_hash" in final:
            from .tasks.protocol import validate_partitions
            frozen = db.execute("SELECT value FROM recovery_metadata WHERE key=?",
                                ("validation_cohort:"+final["run_id"],)).fetchone()
            if not frozen or sha256(json.loads(frozen[0])) != final["validation_cohort_hash"]:
                raise AuditIncomplete("Original validation identities are unavailable or changed")
            validate_partitions(json.loads(frozen[0]),manifest)
        sealed = db.execute("SELECT payload FROM finalizations WHERE run_id=?", (final.get("run_id"),)).fetchone()
    finally:
        db.close()
    if not run or not sealed or json.loads(sealed[0]) != final:
        raise AuditIncomplete("Offline source run is not sealed consistently")
    binding = {"run_id": final["run_id"], "run_manifest_sha256": run[0],
               "episode_chain_hash": final["episode_chain_hash"],
               "task": manifest["task"], "partition": "test",
               "task_manifest_sha256": canonical_hash(manifest),
               "dataset_snapshot_sha256": sha256(snapshot), "dataset_files": snapshot,
               "annotation_sha256": label_files["annotations"], "annotation_files": label_files,
               "questions_sha256": file_digest(questions) if questions is not None else None,
               "runtime_image": sandbox.get("image")}
    return manifest, data, labels, binding


def _verify_offline_receipt(receipt, artifact_id, binding):
    if receipt.get("selected_artifact") != artifact_id or receipt.get("source_binding") != binding:
        raise AuditIncomplete("Existing offline receipt has different artifact/source bindings")
    checks = receipt.get("internal_checks", {})
    status = receipt.get("status")
    if status not in {"scored", "rejected", "inference_failed", "evaluation_error"}:
        raise AuditIncomplete("Unknown offline evaluation status")
    if status in {"scored", "evaluation_error"}:
        if (checks.get("passed") is not True or not checks.get("payload_files")
                or type(checks.get("count")) is not int or checks["count"] <= 0
                or checks.get("task") != binding.get("task") or checks.get("partition") != "test"):
            raise AuditIncomplete("Offline receipt lacks complete test delivery checks")
        if checks.get("manifest_sha256") != binding["task_manifest_sha256"]:
            raise AuditIncomplete("Offline checker manifest binding differs")
        for item in checks.get("payload_files", []):
            if file_digest(item["path"]) != item["sha256"]:
                raise AuditIncomplete("Offline scored prediction bytes changed")
    elif status == "rejected" and checks.get("passed") is not False:
        raise AuditIncomplete("Rejected offline receipt lacks a failed delivery check")
    if status == "scored":
        native = receipt.get("evaluator") or {}
        if (receipt.get("task") != binding["task"] or receipt.get("partition") != "test"
                or native.get("metric") != CORE_METRICS[binding["task"]]
                or native.get("scale") != "percent"
                or type(native.get("count")) is not int or native["count"] != checks["count"]):
            raise AuditIncomplete("Offline receipt differs from checked task, metric or population")
        if native.get("annotation_sha256") != binding["annotation_sha256"]:
            raise AuditIncomplete("Offline scorer annotation binding differs")
        if native.get("questions_sha256") != binding["questions_sha256"]:
            raise AuditIncomplete("Offline scorer question binding differs")


def _score_package(run_directory, model_root, package, manifest, data, labels, output_directory,
                   sandbox, binding, questions, timeout_seconds):
    spec,_=model_files(model_root,"predictions.json")
    if manifest["task"] == "vqa" and (questions is None or not Path(questions).resolve().is_relative_to(data)):
        raise ValueError("VQAv2 requires public questions inside the offline data mount")
    if sandbox.get("image")!=package["metadata"].get("runtime_image"):
        raise ValueError("Offline inference must use the selected model's frozen runtime image")
    output=Path(output_directory).resolve()
    if labels.is_relative_to(output) or (questions is not None and Path(questions).resolve().is_relative_to(output)):
        raise ValueError("Offline output must not contain evaluator inputs")
    if output.exists() and any(output.iterdir()): raise ValueError("Use an empty offline output directory")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (data,model_root,Path(run_directory).resolve())):
        raise ValueError("Offline output must be separate from data and sealed run")
    output.mkdir(parents=True,exist_ok=True)
    (output/"task_manifest.json").write_text(json_bytes(manifest).decode()+"\n")
    # A fixed harness invokes the exact sealed inference entry with immutable
    # weights at /model. The selected entry's hash is verified above.
    program="import runpy, sys\n"+"sys.path.insert(0, '/model')\n"+"sys.argv = "+repr([
        "/model/"+spec["inference_entry"]["path"],*spec["inference_entry"]["args"],
        "--manifest","/workspace/task_manifest.json","--data-root","/data",
        "--output","/workspace/predictions.json","--model-root","/model"])+"\nrunpy.run_path(sys.argv[0], run_name='__main__')\n"
    (output/"run_selected_model.py").write_text(program)
    tools=DockerTools(output,data,{**sandbox,"model_root":str(model_root)})
    inference=tools.run_python("run_selected_model.py",[],timeout_seconds)
    if inference.get("returncode")!=0 or inference.get("status", "completed") != "completed":
        result={"status":"inference_failed","inference":inference,"selected_artifact":package["artifact_id"]}
    else:
        result=score_artifact(manifest,output/"predictions.json",labels,questions_path=questions,offline_test=True)
        result.update(inference=inference,selected_artifact=package["artifact_id"])
    result["run_origin"]="offline_inference"
    # Inputs are rehashed after inference/scoring, before publishing a receipt.
    _verify_package_files(model_root, package)
    after = _offline_sources(run_directory, manifest, data, labels, sandbox, questions)[3]
    if after != binding:
        raise AuditIncomplete("Offline inputs changed during inference/scoring")
    result["source_binding"] = binding
    _verify_offline_receipt(result, package["artifact_id"], binding)
    atomic_json(output/"offline_result.json",result)
    return result


def _validation_incumbents(run_directory):
    """Verify the sealed admission history; choose using validation only."""
    root = Path(run_directory).resolve()
    final = read_json(root / "result.json")
    run_id = final.get("run_id")
    db = sqlite3.connect((root / "ledger.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        sealed = db.execute("SELECT payload FROM finalizations WHERE run_id=?", (run_id,)).fetchone()
        rows = list(db.execute("SELECT round,payload,hash FROM episodes WHERE run_id=? ORDER BY round", (run_id,)))
        packages = [json.loads(raw) for raw, in db.execute("SELECT payload FROM accepted WHERE run_id=?", (run_id,))]
        dispatches = dict(db.execute("SELECT round,id FROM dispatches WHERE run_id=?", (run_id,)))
    finally:
        db.close()
    if not sealed or json.loads(sealed[0]) != final or final.get("status") == "audit_incomplete":
        raise AuditIncomplete("Incumbent scoring requires a sealed, reconciled trajectory")
    episodes = []
    for index, raw, digest in rows:
        episode = json.loads(raw)
        if index != len(episodes) or episode.get("round") != index or sha256(episode) != digest:
            raise AuditIncomplete("Sealed admission episode changed or is missing")
        episodes.append(episode)
    if sha256(episodes) != final.get("episode_chain_hash"):
        raise AuditIncomplete("Sealed episode chain changed")
    admitted = {}
    for package in packages:
        identifier = package.get("artifact_id")
        if sha256({k: v for k, v in package.items() if k != "artifact_id"}) != identifier:
            raise AuditIncomplete("Accepted package metadata changed")
        metadata = package.get("metadata", {})
        index = metadata.get("round")
        if type(index) is not int or not 0 <= index < len(episodes):
            raise AuditIncomplete("Accepted package lacks its admission round")
        episode = episodes[index]
        if (index not in dispatches or metadata.get("run_id") != run_id or metadata.get("attempt_id") != dispatches.get(index)
                or episode.get("attempt_id") != dispatches.get(index)
                or episode.get("execution") is None
                or episode.get("checks", {}).get("CurrentExecution", True) is not True
                or any(episode.get("checks", {}).get(k) is not True for k in ("PathOK", "SubmitOK"))
                or metadata.get("checks") != episode["checks"]
                or sorted(package["files"].values()) != sorted(episode.get("artifact_hashes", []))):
            raise AuditIncomplete("Accepted package does not match its dispatched admission")
        references = episode["execution"].get("source_refs", [])
        if not references:
            raise AuditIncomplete("Admission lacks checked execution sources")
        execution = {k: v for k, v in episode["execution"].items() if k != "source_refs"}
        witnessed = False
        for reference in references:
            observed = resolve_reference(reference, episode.get("sources", {}))
            if (isinstance(observed, dict) and observed.get("execution") == execution
                    and observed.get("checks") == metadata.get("payload_checks")
                    and observed.get("checks", {}).get("passed") is True):
                witnessed = True
                if "evaluation" in observed:
                    evaluation = observed["evaluation"] or {}
                    native = evaluation.get("evaluator") or {}
                    value = (native.get("unrounded_value", native.get("value"))
                             if evaluation.get("status") == "scored" else None)
                    if package["validation_score"] != value:
                        raise AuditIncomplete("Validation score differs from its execution source")
        if not witnessed:
            raise AuditIncomplete("Admission sources do not bind this execution and its delivery checks")
        score = package["validation_score"]
        if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
            raise AuditIncomplete("Accepted validation score is not finite or null")
        directory = root / "artifacts" / identifier
        _verify_package_files(directory, package)
        _, dependencies = model_files(directory, "predictions.json")
        if any(str(path.relative_to(directory)) not in package["files"] for path in dependencies):
            raise AuditIncomplete("Model dependency is absent from the sealed package")
        admitted.setdefault(index, []).append(package)
    candidates, incumbents = [], []
    for index in sorted(admitted):
        candidates.extend(admitted[index])
        best = min(candidates, key=lambda p: (p["validation_score"] is None,
            -p["validation_score"] if p["validation_score"] is not None else 0, p["artifact_id"]))
        if not incumbents or incumbents[-1]["artifact_id"] != best["artifact_id"]:
            incumbents.append(best)
    if final.get("result") != (incumbents[-1] if incumbents else None):
        raise AuditIncomplete("Final selection differs from validation-best incumbent")
    return final, incumbents


def offline_score_incumbents(run_directory, task_manifest, dataset_root, annotations,
                             output_directory=None, sandbox=None, *, questions=None,
                             timeout_seconds=7200):
    """Score validation-selected incumbents; never update online selection.

    Existing bound receipts are reused. An unfinished directory without a
    receipt requires reconciliation and is never automatically re-executed.
    """
    if not isinstance(sandbox, dict):
        raise ValueError("Provide the frozen inference sandbox")
    root = Path(run_directory).resolve()
    final, incumbents = _validation_incumbents(root)
    manifest, data, labels, binding = _offline_sources(root, task_manifest, dataset_root,
                                                     annotations, sandbox, questions)
    output = Path(output_directory).resolve() if output_directory is not None else root.parent / "offline"
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (root, data)) or labels.is_relative_to(output):
        raise ValueError("Offline output must be separate from data, labels and sealed run")
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / "incumbent_scores.json"
    index = {"schema_version": 1, "run_id": final["run_id"],
             "episode_chain_hash": final["episode_chain_hash"], "source_binding": binding,
             "evaluations": []}
    indexed = {}
    if index_path.exists():
        previous = read_json(index_path)
        if {k: v for k, v in previous.items() if k != "evaluations"} != {k: v for k, v in index.items() if k != "evaluations"}:
            raise AuditIncomplete("Existing incumbent index has different source bindings")
        for item in previous["evaluations"]:
            receipt_path = contained(output, item["receipt_path"], True)
            if file_digest(receipt_path) != item["receipt_sha256"]:
                raise AuditIncomplete("Existing incumbent receipt hash changed")
            _verify_offline_receipt(read_json(receipt_path), item["artifact_id"], binding)
            indexed[item["artifact_id"]] = receipt_path
        if [row["artifact_id"] for row in previous["evaluations"]] != [p["artifact_id"] for p in incumbents[:len(previous["evaluations"])]]:
            raise AuditIncomplete("Existing incumbent index has a different validation-selected sequence")
    final_path = output / "offline_result.json"
    if final_path.exists():
        if not incumbents:
            raise AuditIncomplete("Offline final receipt exists for a no-submission run")
        selected = incumbents[-1]["artifact_id"]
        final_receipt = read_json(final_path)
        _verify_offline_receipt(final_receipt, selected, binding)
        if selected in indexed and final_receipt != read_json(indexed[selected]):
            raise AuditIncomplete("Offline final differs from its indexed incumbent receipt")
    # A completed prefix keeps the original receipt paths and hashes. Never
    # shorten the index on resume or promote a modified final copy over it.
    if indexed:
        index["evaluations"] = list(previous["evaluations"])
    for package in incumbents:
        identifier = package["artifact_id"]
        if identifier in indexed:
            if package == incumbents[-1] and not final_path.exists():
                atomic_json(final_path, read_json(indexed[identifier]))
            continue
        directory = output / "incumbents" / identifier
        if not directory.resolve().is_relative_to(output):
            raise AuditIncomplete("Incumbent directory escapes the offline output")
        receipt_path = directory / "offline_result.json"
        if package == incumbents[-1] and final_path.exists():
            receipt_path = final_path
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            _verify_offline_receipt(receipt, identifier, binding)
        else:
            if directory.exists() and any(directory.iterdir()):
                raise AuditIncomplete("Unfinished incumbent inference has no reconciled receipt; inspect it before another execution")
            receipt = _score_package(root, root / "artifacts" / identifier, package, manifest,
                data, labels, directory, sandbox, binding, questions, timeout_seconds)
        index["evaluations"].append({"artifact_id": identifier,
            "receipt_path": str(receipt_path.relative_to(output)), "receipt_sha256": file_digest(receipt_path)})
        atomic_json(index_path, index)
        if package == incumbents[-1] and not final_path.exists():
            atomic_json(final_path, receipt)
    if not incumbents:
        atomic_json(index_path, index)
    return index
