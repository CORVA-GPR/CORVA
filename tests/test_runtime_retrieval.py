"""Runtime integration tests; the embedding vectors in these tests are fixtures."""
import json
from pathlib import Path

import pytest

from corva.cli import implementation_snapshot, validate_config, single_gpu_count
from corva.contracts import ValidationError
from corva.runtime import Controller
from test_runtime import config, LocalTestTools, ScriptedProvider
from test_experiments import specification


def test_exact_lookup_receipt_survives_resume_without_another_lookup(tmp_path, monkeypatch):
    settings, predictions=config(tmp_path)
    tools=LocalTestTools(settings["workspace"])
    first=Controller(settings,ScriptedProvider(predictions),tools)
    assert first._memory(0,"evidence",[],settings["manifest"],{"gaps":["delivery"]})==[]
    saved=first.writer.get_checkpoint(0,"retrieval:evidence")
    assert saved["records"]==[] and saved["receipt"]
    first.writer.close()
    second=Controller(settings,ScriptedProvider(predictions),tools)
    monkeypatch.setattr("corva.runtime.online_context",lambda *a,**k: pytest.fail("repeated lookup"))
    try:
        assert second._memory(0,"evidence",[],settings["manifest"],{"gaps":["delivery"]})==[]
        with pytest.raises(ValidationError,match="changed"):
            second._memory(0,"evidence",[],settings["manifest"],{"gaps":["quality"]})
    finally:
        second.writer.close()


def test_frozen_bank_control_cannot_silently_enter_online_execution(tmp_path):
    spec_path=specification(tmp_path)
    spec=json.loads(spec_path.read_text())
    settings=json.loads(Path(spec["tasks"]["cifar"]).read_text())
    index=tmp_path/"index.json"; index.write_text("{}")
    settings["retrieval"]={"mode":"semantic","index_path":str(index),"index_sha256":"not-the-file-hash"}
    with pytest.raises(ValueError,match="frozen-bank"):
        validate_config(settings)


def test_frozen_implementation_detects_changed_source_identity(tmp_path):
    spec_path=specification(tmp_path)
    settings=json.loads(Path(json.loads(spec_path.read_text())["tasks"]["cifar"]).read_text())
    settings["source_files_sha256"]=implementation_snapshot()
    validate_config(settings)
    settings["source_files_sha256"]["corva/runtime.py"]="changed"
    with pytest.raises(ValueError,match="Frozen implementation changed"):
        validate_config(settings)


@pytest.mark.parametrize("selection",["all","device=0,1","device=all","device=",1])
def test_single_gpu_allocation_cannot_silently_mount_multiple_devices(selection):
    with pytest.raises(ValueError,match="GPU"):
        single_gpu_count(selection)


def test_explicit_cpu_and_one_gpu_allocation():
    assert single_gpu_count("")==0
    assert single_gpu_count("device=0")==1
    assert single_gpu_count("device=GPU-opaque-id")==1
