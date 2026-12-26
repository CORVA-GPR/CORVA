"""Fetch pinned public smoke backends and CIFAR data; never run downloaded code."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

MODELS = {
    "ade": ("nvidia/segformer-b0-finetuned-ade-512-512",
            "489d5cd81a0b59fab9b7ea758d3548ebe99677da",
            ["config.json", "preprocessor_config.json", "model.safetensors"]),
    "vqa": ("dandelin/vilt-b32-finetuned-vqa",
            "d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08",
            ["config.json", "preprocessor_config.json", "pytorch_model.bin",
             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"]),
}


def _cifar_ranges(url, path):
    """Resume the official archive using bounded HTTP ranges; verify MD5 later."""
    temporary = path.with_suffix(path.suffix + ".partial")
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=90) as response:
        if response.status != 206:
            raise ValueError("official CIFAR host did not honor the byte-range request")
        total = int(response.headers["Content-Range"].split("/")[-1])
    if total != 169001437:
        raise ValueError("unexpected official CIFAR-100 Python archive size")
    start = temporary.stat().st_size if temporary.exists() else 0
    ranges = [(offset, min(offset + 8_000_000, total)) for offset in range(start, total, 8_000_000)]

    def part(bounds):
        low, high = bounds
        target = path.with_suffix(path.suffix + f".part-{low}")
        if target.exists() and target.stat().st_size == high-low:
            return target
        request = urllib.request.Request(url, headers={"Range": f"bytes={low}-{high-1}", "Accept-Encoding": "identity"})
        with urllib.request.urlopen(request, timeout=90) as response, target.open("wb") as stream:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {low}-{high-1}/{total}":
                raise ValueError("CIFAR range response does not match its requested byte interval")
            shutil.copyfileobj(response, stream, 1 << 20)
        if target.stat().st_size != high-low:
            raise ValueError("incomplete CIFAR byte range")
        return target

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(part, ranges))
    with temporary.open("ab") as stream:
        for target in parts:
            with target.open("rb") as source:
                shutil.copyfileobj(source, stream, 1 << 20)
            target.unlink()
    if temporary.stat().st_size != total:
        raise ValueError("assembled CIFAR archive size mismatch")
    temporary.replace(path)


def fetch(url, path, expected_md5=None, max_bytes=600_000_000):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and expected_md5:
        _cifar_ranges(url, path)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=90) as response, temporary.open("wb") as out:
            total = 0
            while block := response.read(1 << 20):
                total += len(block)
                if total > max_bytes:
                    raise ValueError("asset exceeded its declared per-file download limit")
                out.write(block)
        temporary.replace(path)
    digest, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
            md5.update(block)
    if expected_md5 and md5.hexdigest() != expected_md5:
        raise ValueError(f"native CIFAR archive MD5 differs from official value: {path.name}")
    receipt = {"url": url, "file": path.name, "bytes": path.stat().st_size,
               "sha256": digest.hexdigest(), "md5": md5.hexdigest()}
    path.with_suffix(path.suffix + ".source.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--tasks", nargs="+", choices=["cifar", "coco", "ade", "vqa"],
                        default=["cifar", "coco", "ade", "vqa"])
    args = parser.parse_args()
    root = Path(args.cache)
    jobs = []
    if "cifar" in args.tasks:
        jobs.append(("https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
                     root / "cifar-100-python.tar.gz", "eb9058c3a382ffc7106e4002c42a8d85"))
    if "coco" in args.tasks:
        jobs.append(("https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
                     root / "coco" / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth", None))
    for task, (repo, revision, files) in MODELS.items():
        if task in args.tasks:
            for name in files:
                jobs.append((f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
                             root / task / name, None))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, *job): job for job in jobs}
        failed = []
        for future in concurrent.futures.as_completed(futures):
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as exc:
                failed.append({"url": futures[future][0], "error": repr(exc)})
                print(json.dumps(failed[-1]), flush=True)
    if failed:
        (root / "download_errors.json").write_text(json.dumps(failed, indent=2) + "\n")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
