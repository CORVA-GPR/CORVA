"""Prepare the smoke CNN's fixed training rows from the official CIFAR archive.

Read rows 0 through 2047 from the official training member only.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from corva.tasks.datasets import _CifarUnpickler
from backend import digest, write_json

OFFICIAL_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
SOURCE_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"


def prepare(archive, output):
    import numpy as np
    archive, output = Path(archive), Path(output)
    receipt_path = Path(str(output) + ".source.json")
    if output.exists() or receipt_path.exists():
        raise ValueError("Training outputs already exist; retain them and choose a new path")
    md5 = hashlib.md5()
    with archive.open("rb") as stream:
        while block := stream.read(1 << 20):
            md5.update(block)
    if md5.hexdigest() != OFFICIAL_MD5:
        raise ValueError("Archive does not match the official CIFAR-100 Python MD5")
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.getmember("cifar-100-python/train")
        if not member.isfile() or member.size > 170_000_000:
            raise ValueError("Invalid official train member")
        with tar.extractfile(member) as stream:
            loaded = _CifarUnpickler(stream, encoding="bytes").load()
    raw = loaded[b"data"]
    labels = np.array(loaded[b"fine_labels"])
    if raw.dtype != np.uint8 or raw.shape != (50000, 3072):
        raise ValueError("Unexpected native CIFAR train pixels")
    if labels.shape != (50000,) or labels.dtype.kind not in "iu" or not ((labels >= 0) & (labels < 100)).all():
        raise ValueError("Unexpected native CIFAR train labels")
    images = raw[:2048].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = labels[:2048].astype(np.int64)
    indices = np.arange(2048)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, images=images, labels=labels, indices=indices, source_split=np.array("train"))
    receipt = {"kind": "official_cifar_fixed_training_rows", "source_url": SOURCE_URL,
               "archive_file": archive.name, "archive_sha256": digest(archive), "archive_md5": md5.hexdigest(),
               "archive_member": member.name, "source_split": "train", "row_start_inclusive": 0,
               "row_end_exclusive": 2048, "count": 2048, "training_file_sha256": digest(output),
               "images_uint8_nhwc_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
               "labels_int64_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
               "evaluation_labels_read": False, "run_origin": "local_training_data",
               "program_sha256": digest(__file__)}
    write_json(receipt_path, receipt)
    return receipt


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", required=True, help="new training.npz path; refuses overwrite")
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output)))


if __name__ == "__main__":
    main()
