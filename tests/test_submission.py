"""Sealed package and offline-boundary fixtures; Docker inference is mocked."""
import json
from pathlib import Path
import pytest

from corva.submission import model_files, verified_selected_package, offline_score
from corva.writer import Writer
from corva.usage import AuditIncomplete


IMAGE="sha256:"+"a"*64


def sealed(tmp_path):
    work=tmp_path/"work"; work.mkdir()
    spec={"predictions":"predictions.json","model_files":["weights.bin"],
          "inference_entry":{"path":"infer.py","args":[]}}
    (work/"model_bundle.json").write_text(json.dumps(spec))
    (work/"predictions.json").write_text("[]")
    (work/"weights.bin").write_bytes(b"controlled fixture weights")
    (work/"infer.py").write_text("# fixture; not a trained benchmark model\n")
    w=Writer(tmp_path/"run","fixture",{},[10,100])
    c={"_key":"key","_revision":"revision"}
    w.reserve_dispatch(0,c,"probe",[5,50])
    _,files=model_files(work,"predictions.json")
    package=w.package(work,["predictions.json",*[str(f.relative_to(work)) for f in files]],50,
                      {"runtime_image":IMAGE})
    w.settle({"round":0,"execution":{"status":"success"},"checks":{"PathOK":True,"SubmitOK":True,"OutOK":True}},package)
    w.finalize({"status":"stopped","result":package})
    w.close()
    return tmp_path/"run",work


def test_package_binds_model_code_and_validation_selection(tmp_path):
    run,work=sealed(tmp_path)
    model,package=verified_selected_package(run)
    assert {"weights.bin","infer.py","model_bundle.json","predictions.json"}==set(package["files"])
    (work/"weights.bin").write_bytes(b"later mutable workspace change")
    assert (model/"weights.bin").read_bytes()==b"controlled fixture weights"


def test_bad_or_escaping_model_dependencies_rejected(tmp_path):
    run,work=sealed(tmp_path)
    path=work/"model_bundle.json"; spec=json.loads(path.read_text())
    spec["inference_entry"]["path"]=None; path.write_text(json.dumps(spec))
    with pytest.raises(ValueError): model_files(work,"predictions.json")
    spec["inference_entry"]["path"]="infer.py"; spec["model_files"]=["../outside.bin"]
    path.write_text(json.dumps(spec)); (tmp_path/"outside.bin").write_bytes(b"x")
    with pytest.raises(ValueError): model_files(work,"predictions.json")


def test_modified_selection_export_rejected(tmp_path):
    run,_=sealed(tmp_path)
    path=run/"result.json"; data=json.loads(path.read_text()); data["result"]["validation_score"]=99
    path.write_text(json.dumps(data))
    with pytest.raises(AuditIncomplete,match="finalization"): verified_selected_package(run)


def test_offline_labels_cannot_be_mounted_with_images(tmp_path):
    run,_=sealed(tmp_path); data=tmp_path/"test_images"; data.mkdir()
    labels=data/"test_labels.json"; labels.write_text("[]")
    manifest={"schema_version":1,"task":"cifar","partition":"test","records":[{"split":"test","index":0}]}
    with pytest.raises(ValueError,match="outside"):
        offline_score(run,manifest,data,labels,tmp_path/"offline",{"image":IMAGE})


def test_offline_fixture_uses_sealed_entry_and_actual_scorer(tmp_path,monkeypatch):
    run,_=sealed(tmp_path); data=tmp_path/"images"; data.mkdir()
    labels=tmp_path/"test_labels.json"; labels.write_text('[{"split":"test","index":0,"label":3}]')
    manifest={"schema_version":1,"task":"cifar","partition":"test","records":[{"split":"test","index":0}]}
    seen={}
    class InferenceFixture:
        def __init__(self,workspace,dataset_root,config):
            self.workspace=Path(workspace); seen.update(config=config,data=dataset_root)
        def run_python(self,path,args,timeout):
            harness=(self.workspace/path).read_text()
            assert "/model/infer.py" in harness and str(labels) not in harness
            (self.workspace/"predictions.json").write_text(labels.read_text())
            return {"returncode":0,"fixture":True}
    monkeypatch.setattr("corva.submission.DockerTools",InferenceFixture)
    result=offline_score(run,manifest,data,labels,tmp_path/"offline",{"image":IMAGE})
    assert result["status"]=="scored" and result["evaluator"]["value"]==100
    assert result["run_origin"] == "offline_inference"
    assert Path(seen["config"]["model_root"]).parent.name=="artifacts"


def test_offline_cannot_change_runtime_image(tmp_path):
    run,_=sealed(tmp_path); data=tmp_path/"images"; data.mkdir()
    labels=tmp_path/"labels.json"; labels.write_text("[]")
    m={"schema_version":1,"task":"cifar","partition":"test","records":[{"split":"test","index":0}]}
    with pytest.raises(ValueError,match="frozen runtime"):
        offline_score(run,m,data,labels,tmp_path/"offline",{"image":"sha256:"+"b"*64})
