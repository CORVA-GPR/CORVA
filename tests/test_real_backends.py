"""Export integrity/privacy tests on declared controlled filesystem fixtures.

Actual neural inference is verified by experiments/real_visual_smoke/verify_smoke.py.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def test_public_export_preserves_failure_and_declares_transformations(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    root=tmp_path/"local";target=tmp_path/"public"
    failed=root/"controller"/"attempt-a"/"cifar"/"failure.json"
    failed.parent.mkdir(parents=True)
    original={"status":"failed","error":"/Users/private-name/private/input.json unavailable",
              "api_key":"sk-"+"x"*32,"artifact":str(root/"direct"/"artifact.json"),
              "prompt_token_ids":[12345,67890],
              "raw_response_utf8":json.dumps({"text":"/Users/private-name/input.txt","generated_token_ids":[54321,9876]})}
    failed.write_text(json.dumps(original))
    original_bytes=failed.read_bytes()
    (failed.parent/"operations.jsonl").write_text(json.dumps(original)+"\n")
    (failed.parent/"process.out").write_text("logged "+json.dumps(original))
    (failed.parent/"junit.xml").write_text('<testsuite hostname="PrivateLaptop"><testcase file="/Users/private-name/test.py"/></testsuite>')
    private=root/"samples"/"private"/"labels.json";private.parent.mkdir(parents=True)
    private.write_text('[{"label":1}]')
    weights=root/"cache"/"controller"/"model.safetensors";weights.parent.mkdir(parents=True)
    weights.write_bytes(b"controlled fixture; not real model weights")
    database=failed.parent/"writer.sqlite3";database.write_bytes(b"controlled state-file fixture")
    checkpoint=root/"cache"/"cifar"/"tiny_cnn.pt";checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"controlled CIFAR checkpoint inclusion fixture")
    bounded=root/"resource_smoke_v2/file_size_cap/bounded.bin";bounded.parent.mkdir(parents=True)
    bounded.write_bytes(b"x"*4096)
    subprocess.run([sys.executable,str(repo/"experiments/real_visual_smoke/export_records.py"),
                    "--root",str(root),"--output",str(target)],check=True,capture_output=True,text=True)
    saved=json.loads((target/failed.relative_to(root)).read_text())
    assert saved["status"]=="failed"
    assert "/Users/private-name" not in json.dumps(saved)
    assert "sk-"+"x"*32 not in json.dumps(saved)
    assert saved["artifact"].startswith("${RUN_ROOT}")
    assert saved["prompt_token_ids"]["redacted_for_anonymity"] is True
    assert saved["prompt_token_ids"]["count"]==2
    assert json.loads(saved["raw_response_utf8"])["generated_token_ids"]["redacted_for_anonymity"] is True
    jsonl=json.loads((target/failed.parent.relative_to(root)/"operations.jsonl").read_text())
    assert isinstance(jsonl["prompt_token_ids"],dict)
    assert "12345, 67890" not in (target/failed.parent.relative_to(root)/"process.out").read_text()
    assert "PrivateLaptop" not in (target/failed.parent.relative_to(root)/"junit.xml").read_text()
    assert failed.read_bytes()==original_bytes
    manifest=json.loads((target/"export_manifest.json").read_text())
    entry=next(row for row in manifest["files"] if row["path"].endswith("failure.json"))
    assert entry["original_sha256"]==hashlib.sha256(original_bytes).hexdigest()
    assert entry["export_sha256"]==hashlib.sha256((target/entry["path"]).read_bytes()).hexdigest()
    assert entry["credential_redactions"]==1
    assert len(manifest["controller_attempt_inventory"])==1
    assert (target/checkpoint.relative_to(root)).read_bytes()==checkpoint.read_bytes()
    assert (target/bounded.relative_to(root)).read_bytes()==bounded.read_bytes()
    assert not (target/private.relative_to(root)).exists()
    assert not (target/weights.relative_to(root)).exists()
    assert not (target/database.relative_to(root)).exists()


def test_public_label_export_requires_verification_and_excludes_training(tmp_path):
    repo=Path(__file__).resolve().parents[1];root=tmp_path/"local";root.mkdir()
    label=root/"samples/private/cifar/validation/annotations.json"
    label.parent.mkdir(parents=True);label.write_text('[{"split":"train","index":2048,"label":1}]')
    training=root/"samples/private/cifar/training.npz";training.write_bytes(b"controlled fixture")
    command=[sys.executable,str(repo/"experiments/real_visual_smoke/export_records.py"),"--root",str(root),
             "--output",str(tmp_path/"public"),"--include-public-evaluation-labels"]
    failed=subprocess.run(command,capture_output=True,text=True)
    assert failed.returncode!=0 and not (tmp_path/"public").exists()
    receipt={"public_dataset_labels_verified":True,"files":[{"path":label.relative_to(root).as_posix(),
        "sha256":hashlib.sha256(label.read_bytes()).hexdigest(),"source":{"kind":"controlled software-test source"},
        "verified_against_native_source":True}]}
    (root/"public_evaluation_labels_manifest.json").write_text(json.dumps(receipt))
    subprocess.run(command,check=True,capture_output=True,text=True)
    assert (tmp_path/"public"/label.relative_to(root)).exists()
    assert not (tmp_path/"public"/training.relative_to(root)).exists()


def test_training_preparation_refuses_unverified_archive_and_overwrite(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    archive=tmp_path/"unverified.tar.gz";archive.write_bytes(b"not the official dataset")
    output=tmp_path/"training.npz"
    command=[sys.executable,str(repo/"experiments/real_visual_smoke/prepare_cifar_training.py"),
             "--archive",str(archive),"--output",str(output)]
    failed=subprocess.run(command,capture_output=True,text=True)
    assert failed.returncode!=0 and "official CIFAR-100 Python MD5" in failed.stderr
    assert not output.exists()
    output.write_bytes(b"retain original training data")
    failed=subprocess.run(command,capture_output=True,text=True)
    assert failed.returncode!=0 and "already exist" in failed.stderr
    assert output.read_bytes()==b"retain original training data"


def test_visual_smoke_requires_current_execution_in_both_records(monkeypatch):
    import pytest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/real_visual_smoke"))
    from verify_controller_smoke import verify_delivery

    checks = dict(CurrentExecution=True, PathOK=True, SubmitOK=True, OutOK=True)
    episode = {"checks": checks.copy()}
    package = {"metadata": {"checks": checks.copy()}}
    verify_delivery(episode, package)
    for record in (episode, package["metadata"]):
        for field in checks:
            record["checks"][field] = False
            with pytest.raises(ValueError, match="Delivery checks"):
                verify_delivery(episode, package)
            record["checks"][field] = True


def test_visual_smoke_uses_task_specific_inputs(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(repo / "experiments/real_visual_smoke/prepare_samples.py"),
               "--out", str(tmp_path / "samples"), "--cache", str(tmp_path)]
    for options, field in [(["--tasks", "ade"], "--figure-bundle"),
                           (["--tasks", "coco", "--figure-bundle", str(tmp_path)], "--coco-annotations")]:
        failure = subprocess.run(command + options, capture_output=True, text=True)
        assert failure.returncode == 2 and field in failure.stderr
    assert not (tmp_path / "samples").exists()
    failure = subprocess.run(command + ["--tasks", "cifar"], capture_output=True, text=True)
    assert failure.returncode != 0 and "cifar-100-python.tar.gz" in failure.stderr
    plan = json.loads((tmp_path / "samples/sample_plan.json").read_text())
    assert "cifar" in plan and not ({"coco", "ade", "vqa"} & set(plan))
