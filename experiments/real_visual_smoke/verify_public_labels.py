"""Verify exportable public evaluation labels against retained native sources."""
import argparse
import json
from pathlib import Path
import sys
import tarfile
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from corva.tasks.datasets import _CifarUnpickler
from backend import digest, write_json


def read_native_json(path):
    path=Path(path)
    if path.suffix==".zip":
        with zipfile.ZipFile(path) as archive:
            members=[name for name in archive.namelist() if name.endswith(".json")]
            if len(members)!=1: raise ValueError("Expected one native JSON in the official archive")
            with archive.open(members[0]) as stream: return json.load(stream)
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser()
    for arg in ("root","figure-bundle","coco-annotations","vqa-annotations","vqa-questions"):
        parser.add_argument("--"+arg,required=True)
    args=parser.parse_args();root=Path(args.root).resolve();bundle=Path(args.figure_bundle)
    files=[];questions=[]

    def add(path,source,target=files):
        target.append({"path":path.relative_to(root).as_posix(),"sha256":digest(path),
                       "source":source,"verified_against_native_source":True})

    archive=root/"cache"/"cifar-100-python.tar.gz"
    archive_hash=digest(archive)
    with tarfile.open(archive,"r:gz") as tar:
        labels={}
        for split in ("train","test"):
            with tar.extractfile("cifar-100-python/"+split) as stream:
                labels[split]=_CifarUnpickler(stream,encoding="bytes").load()[b"fine_labels"]
    for role in ("validation","test"):
        records=json.loads((root/"samples/data/cifar"/role/"manifest.json").read_text())["records"]
        path=root/"samples/private/cifar"/role/"annotations.json"
        expected=[dict(row,label=labels[row["split"]][row["index"]]) for row in records]
        if json.loads(path.read_text())!=expected: raise ValueError("CIFAR labels differ from native source")
        add(path,{"url":"https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz","archive_sha256":archive_hash,
                  "original_split":records[0]["split"],"identity":"original split plus zero-based row"})

    native=read_native_json(args.coco_annotations);native_hash=digest(args.coco_annotations)
    for role in ("validation","test"):
        records=json.loads((root/"samples/data/coco"/role/"manifest.json").read_text())["records"]
        ids={row["image_id"] for row in records};path=root/"samples/private/coco"/role/"annotations.json"
        expected={"info":native.get("info",{}),"images":[row for row in native["images"] if row["id"] in ids],
                  "categories":native["categories"],"annotations":[row for row in native["annotations"] if row["image_id"] in ids]}
        if json.loads(path.read_text())!=expected: raise ValueError("COCO subset omits or changes native annotations")
        add(path,{"url":"http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                  "native_file":"instances_val2017.json","native_file_sha256":native_hash,
                  "all_annotations_for_selected_images":True})

    for role in ("validation","test"):
        records=json.loads((root/"samples/data/ade"/role/"manifest.json").read_text())["records"]
        path=root/"samples/private/ade"/role/"annotations.json"
        expected=[{"id":row["id"],"mask":"masks/"+row["id"]+".png"} for row in records]
        if json.loads(path.read_text())!=expected: raise ValueError("ADE annotation index mismatch")
        mask_sources=[]
        for row in records:
            source_file=bundle/("ade_"+str(int(row["id"].rsplit("_",1)[1])).zfill(2)+"_asset_manifest.json")
            source=json.loads(source_file.read_text());mask=path.parent/"masks"/(row["id"]+".png")
            original=bundle/source["reference_annotation_path"]
            if digest(mask)!=digest(original) or digest(mask)!=source["reference_annotation_sha256"]:
                raise ValueError("ADE ground-truth mask differs from retained original class IDs")
            item={"url":source["annotation_source_url"],"original_mask_sha256":digest(original),
                  "retained_source_manifest_sha256":digest(source_file)}
            add(mask,item);mask_sources.append(item)
        add(path,{"kind":"ID index for byte-identical official masks","masks":mask_sources})

    native=read_native_json(args.vqa_annotations);vq_hash=digest(args.vqa_annotations)
    annotations={row["question_id"]:row for row in native["annotations"]}
    native_questions=read_native_json(args.vqa_questions);question_hash=digest(args.vqa_questions)
    qindex={row["question_id"]:row for row in native_questions["questions"]}
    for role in ("validation","test"):
        records=json.loads((root/"samples/data/vqa"/role/"manifest.json").read_text())["records"]
        path=root/"samples/private/vqa"/role/"annotations.json"
        expected={"annotations":[annotations[row["question_id"]] for row in records]}
        if json.loads(path.read_text())!=expected: raise ValueError("VQA human answers differ from official archive")
        add(path,{"url":"https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip",
                  "native_archive_sha256":vq_hash,"ten_unmodified_human_answers_per_question":True})
        qpath=root/"samples/data/vqa"/role/"questions.json"
        if json.loads(qpath.read_text())!={"questions":[qindex[row["question_id"]] for row in records]}:
            raise ValueError("VQA question differs from official archive")
        add(qpath,{"url":"https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip",
                   "native_archive_sha256":question_hash},questions)
    result={"public_dataset_labels_verified":True,"scope":"Official public dataset labels; private denotes the worker access boundary.",
            "training_data_included":False,"files":files,"public_question_files":questions,
            "verification_program_sha256":digest(__file__)}
    write_json(root/"public_evaluation_labels_manifest.json",result)
    print(json.dumps({"verified_label_files":len(files),"verified_question_files":len(questions)}))


if __name__=="__main__":main()
