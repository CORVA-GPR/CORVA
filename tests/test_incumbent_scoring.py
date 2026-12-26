"""Fixed inference programs exercise offline scoring on synthetic task inputs."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from corva.cli import make_manifest
from corva.contracts import source_digest
from corva.files import file_digest
from corva.metrics import read_run_metrics
from corva.submission import offline_score, offline_score_incumbents
from corva.usage import AuditIncomplete
from corva.writer import Writer

IMAGE = "sha256:" + "a" * 64
INFERENCE = '''import argparse, json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ("manifest", "data-root", "output", "model-root"):
    p.add_argument("--"+name, required=True)
a=p.parse_args()
label=json.loads(Path(a.model_root,"weights.json").read_text())["fixture_label"]
rows=json.loads(Path(a.manifest).read_text())["records"]
Path(a.output).write_text(json.dumps([dict(row,label=label) for row in rows]))
'''


def fixture(tmp_path, monkeypatch):
    work = tmp_path / "workspace"; work.mkdir()
    data = tmp_path / "test-images"; data.mkdir()
    (data / "input.bin").write_bytes(b"fixed input fixture")
    labels = tmp_path / "labels.json"
    labels.write_text('[{"split":"test","index":0,"label":2}]')
    test = {"schema_version": 1, "task": "cifar", "partition": "test",
            "records": [{"split": "test", "index": 0}]}
    validation = dict(test, partition="validation", records=[{"split": "train", "index": 0}])
    validation_path = tmp_path / "validation.json"; validation_path.write_text(json.dumps(validation))
    run = tmp_path / "run"
    config = {"run_id": "fixture", "run_directory": str(run), "budget": [100, 1000],
              "task_manifest": str(validation_path), "manifest": make_manifest(validation, 1)}
    writer = Writer(run, "fixture", config, config["budget"])
    (work / "model_bundle.json").write_text(json.dumps({"predictions": "predictions.json",
        "model_files": ["weights.json"], "inference_entry": {"path": "infer.py", "args": []}}))
    (work / "infer.py").write_text(INFERENCE)
    packages = []
    # The middle admission is validation-worse and must not become an incumbent.
    # The first incumbent passes the test; the final validation-best one fails.
    for index, (validation_score, label) in enumerate([(50, 2), (40, 2), (60, 3)]):
        (work / "weights.json").write_text(json.dumps({"fixture_label": label}))
        (work / "predictions.json").write_text(json.dumps([{"split": "train", "index": 0, "label": label}]))
        candidate = {"_key": "key" + str(index), "_revision": "revision"}
        attempt = writer.reserve_dispatch(index, candidate, "probe", [5, 100])
        operation_id = f"fixture:{index}:worker"
        writer.begin_operation(operation_id, "worker", {})
        writer.finish_operation(operation_id, {"cost": [1, 10], "input_tokens": 20})
        checks = {"PathOK": True, "SubmitOK": True, "OutOK": True}
        payload_checks = {"passed": True, "quality_evaluated": False}
        package = writer.package(work, ["model_bundle.json", "infer.py", "weights.json", "predictions.json"],
            validation_score, {"run_id": "fixture", "round": index, "attempt_id": attempt,
                               "checks": checks, "payload_checks": payload_checks, "runtime_image": IMAGE})
        payload = {"execution": {"status": "success"}, "checks": payload_checks}
        source = {"payload": payload, "sha256": source_digest(payload), "partition": "validation"}
        episode = {"round": index, "attempt_id": attempt, "checks": checks,
            "execution": {"status": "success", "source_refs": [{"source_id": "outcome", "pointer": "", "sha256": source["sha256"]}]},
            "sources": {"outcome": source}, "artifact_hashes": list(package["files"].values()),
            "usage_receipts": [operation_id]}
        writer.settle(episode, package); packages.append(package)
    writer.finalize({"status": "stopped", "result": writer.best_accepted()}); writer.close()
    calls = []
    class FixedPythonInference:
        def __init__(self, workspace, dataset_root, sandbox):
            self.workspace = Path(workspace)
            self.data = Path(dataset_root)
            self.model = Path(sandbox["model_root"])
        def run_python(self, path, args, timeout):
            calls.append(self.model.name)
            harness = (self.workspace / path).read_text()
            assert str(labels) not in harness
            # The test adapter maps Docker mount paths to local fixture paths;
            # it executes the saved inference entry in a real child process.
            harness = harness.replace("/model", str(self.model)).replace("/workspace", str(self.workspace)).replace("/data", str(self.data))
            process = subprocess.run([sys.executable, "-c", harness], capture_output=True, timeout=min(timeout, 10))
            return {"returncode": process.returncode, "stdout": process.stdout.decode(),
                    "stderr": process.stderr.decode(), "backend": "fixed_python_test_fixture"}
    monkeypatch.setattr("corva.submission.DockerTools", FixedPythonInference)
    return config, test, data, labels, packages, calls


def test_incumbents_use_validation_order_and_real_scores_without_changing_run(tmp_path, monkeypatch):
    config, manifest, data, labels, packages, calls = fixture(tmp_path, monkeypatch)
    root = Path(config["run_directory"])
    # SQLite may create WAL reader bookkeeping on a mode=ro connection; its
    # sealed database, exports and artifact bytes must remain unchanged.
    before = {str(p.relative_to(root)): file_digest(p) for p in root.rglob("*")
              if p.is_file() and p.name not in ("ledger.sqlite3-shm", "ledger.sqlite3-wal")}
    index = offline_score_incumbents(root, manifest, data, labels, sandbox={"image": IMAGE})
    assert calls == [packages[0]["artifact_id"], packages[2]["artifact_id"]]
    assert [r["artifact_id"] for r in index["evaluations"]] == calls
    final = json.loads((tmp_path / "offline" / "offline_result.json").read_text())
    assert final["selected_artifact"] == packages[2]["artifact_id"]
    assert final["evaluator"]["value"] == 0
    assert final["source_binding"] == index["source_binding"]
    metrics = read_run_metrics(config)
    assert metrics["valid"] is True and metrics["qualified"] is False
    assert metrics["fvb"] == 1 and metrics["fqb"] == 1
    after = {str(p.relative_to(root)): file_digest(p) for p in root.rglob("*")
             if p.is_file() and p.name not in ("ledger.sqlite3-shm", "ledger.sqlite3-wal")}
    assert after == before
    offline_score_incumbents(root, manifest, data, labels, sandbox={"image": IMAGE})
    assert len(calls) == 2


def test_existing_bound_final_is_reused_and_other_incumbents_are_scored(tmp_path, monkeypatch):
    config, manifest, data, labels, packages, calls = fixture(tmp_path, monkeypatch)
    root = Path(config["run_directory"])
    offline_score(root, manifest, data, labels, tmp_path / "offline", {"image": IMAGE})
    path = tmp_path / "offline" / "offline_result.json"; before = path.read_bytes()
    index = offline_score_incumbents(root, manifest, data, labels, sandbox={"image": IMAGE})
    assert calls == [packages[2]["artifact_id"], packages[0]["artifact_id"]]
    assert path.read_bytes() == before and index["evaluations"][-1]["receipt_path"] == "offline_result.json"


@pytest.mark.parametrize("change", ["labels", "data", "unbound_receipt"])
def test_changed_offline_sources_or_legacy_receipt_are_not_overwritten(tmp_path, monkeypatch, change):
    config, manifest, data, labels, _, calls = fixture(tmp_path, monkeypatch)
    root = Path(config["run_directory"])
    offline_score(root, manifest, data, labels, tmp_path / "offline", {"image": IMAGE})
    path = tmp_path / "offline" / "offline_result.json"
    if change == "labels": labels.write_text('[{"split":"test","index":0,"label":4}]')
    elif change == "data": (data / "input.bin").write_bytes(b"changed dataset")
    else:
        value = json.loads(path.read_text()); del value["source_binding"]; path.write_text(json.dumps(value))
    before = path.read_bytes()
    with pytest.raises(AuditIncomplete, match="source bindings"):
        offline_score_incumbents(root, manifest, data, labels, sandbox={"image": IMAGE})
    assert path.read_bytes() == before and len(calls) == 1


def test_corrupt_early_package_fails_before_any_inference(tmp_path, monkeypatch):
    config, manifest, data, labels, packages, calls = fixture(tmp_path, monkeypatch)
    root = Path(config["run_directory"])
    weights = root / "artifacts" / packages[0]["artifact_id"] / "weights.json"
    weights.chmod(0o644); weights.write_text("{}")
    with pytest.raises(AuditIncomplete, match="bytes changed"):
        offline_score_incumbents(root, manifest, data, labels, sandbox={"image": IMAGE})
    assert not calls


def test_unfinished_incumbent_inference_is_not_automatically_reexecuted(tmp_path, monkeypatch):
    config, manifest, data, labels, packages, calls = fixture(tmp_path, monkeypatch)
    root = Path(config["run_directory"])
    partial = tmp_path / "offline" / "incumbents" / packages[0]["artifact_id"]
    partial.mkdir(parents=True)
    (partial / "predictions.json").write_text("partial result")
    with pytest.raises(AuditIncomplete, match="no reconciled receipt"):
        offline_score_incumbents(root, manifest, data, labels, sandbox={"image": IMAGE})
    assert not calls
