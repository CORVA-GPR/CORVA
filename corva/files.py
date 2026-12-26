"""Streaming digests for model checkpoints and data files."""
import hashlib
from pathlib import Path


def file_digest(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""):
            result.update(block)
    return result.hexdigest()
