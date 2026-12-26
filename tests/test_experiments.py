import json
from pathlib import Path
import pytest

from corva.cli import dataset_snapshot,hash_file,validate_config
from corva.experiments import prepare_suite,load_suite,summarize_suite
from corva.usage import sha256
from test_runtime import config as fixture_config


def specification(tmp_path):
    base,_=fixture_config(tmp_path)
    Path(base["workspace"]).mkdir()
    Path(base["workspace"],"initial.txt").write_text("same initial state")
    snapshot=dataset_snapshot(base["dataset_root"])
    base.update(schema_version=1,task_manifest_sha256=hash_file(base["task_manifest"]),
        validation_annotations_sha256=hash_file(base["validation_annotations"]),
        dataset_files=snapshot,dataset_snapshot_hash=sha256(snapshot),provider={"model":"fixture-only"})
    path=tmp_path/"base.json"; path.write_text(json.dumps(base))
    spec={"tasks":{"cifar":str(path)},"seeds":[3,7],"variants":["corva","mono2","no_select"],"require_four_tasks":False}
    spec_path=tmp_path/"spec.json"; spec_path.write_text(json.dumps(spec))
    return spec_path


def test_matrix_freezes_paired_initial_inputs_and_missing_results_are_null(tmp_path):
    path=specification(tmp_path); output=tmp_path/"suite"
    result=prepare_suite(path,output)
    assert len(result["runs"])==6
    for seed in (3,7):
        assert len({r["paired_inputs_hash"] for r in result["runs"] if r["seed"]==seed})==1
    rows=summarize_suite(output/"suite.json")["rows"]
    assert all(row["status"]=="not_run" and row["qualified"] is None for row in rows)
    load_suite(output/"suite.json")
    target=output/result["runs"][0]["config"]
    changed=json.loads(target.read_text()); changed["budget"]=[1000,999999]
    target.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="changed"): load_suite(output/"suite.json")


def test_unavailable_planner_is_not_silently_replaced(tmp_path):
    path=specification(tmp_path); spec=json.loads(path.read_text()); spec["variants"]=["unregistered_planner"]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match="unavailable|supplied"): prepare_suite(path,tmp_path/"suite")


def test_paired_initial_workspace_is_verified_before_first_launch(tmp_path):
    output=tmp_path/"suite"
    suite=prepare_suite(specification(tmp_path),output)
    path=output/suite["runs"][0]["config"]
    config=json.loads(path.read_text());validate_config(config)
    Path(config["workspace"],"initial.txt").write_text("unpaired changed initialization")
    with pytest.raises(ValueError,match="Initial workspace changed"):
        validate_config(config)


def test_workspace_changes_from_an_existing_run_do_not_block_resume(tmp_path):
    from corva.writer import Writer
    output=tmp_path/"suite";suite=prepare_suite(specification(tmp_path),output)
    config=json.loads((output/suite["runs"][0]["config"]).read_text())
    validate_config(config)
    writer=Writer(config["run_directory"],config["run_id"],config,config["budget"])
    writer.begin_operation(config["run_id"]+":0:observe:before","evidence",{"phase":"before"})
    writer.finish_operation(config["run_id"]+":0:observe:before",{"cost":[1,0]})
    writer.close()
    Path(config["workspace"],"predictions.json").write_text("[]")
    validate_config(config)


def test_changed_bytes_during_suite_copy_are_rejected(tmp_path,monkeypatch):
    import corva.experiments as module
    original=module.shutil.copytree
    def changed_copy(source,target,*args,**kwargs):
        result=original(source,target,*args,**kwargs)
        Path(target,"initial.txt").write_text("copy changed during preparation")
        return result
    monkeypatch.setattr(module.shutil,"copytree",changed_copy)
    with pytest.raises(ValueError,match="changed during"):
        prepare_suite(specification(tmp_path),tmp_path/"suite")


def test_recovery_ablation_matrix_preserves_paired_inputs(tmp_path):
    from corva.experiments import SUPPORTED
    names=["no_probe","no_retry","no_correction","no_recovery","no_probe_retry"]
    assert all(name in SUPPORTED for name in names)
    path=specification(tmp_path)
    spec=json.loads(path.read_text()); spec["variants"]=names; spec["seeds"]=[3]
    path.write_text(json.dumps(spec))
    suite=prepare_suite(path,tmp_path/"ablations")
    assert {row["variant"] for row in suite["runs"]}==set(names)
    assert len({row["paired_inputs_hash"] for row in suite["runs"]})==1
