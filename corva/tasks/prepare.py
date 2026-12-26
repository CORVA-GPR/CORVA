"""Build reproducible public partitions from supplied record IDs."""
from pathlib import Path
import hashlib
import json

from .common import (PARTITIONS, TASKS, canonical_hash, coverage, index_records,
                     integer, load_manifest, read_json, require)


def prepare_manifests(task, records_path, split_config_path, out_dir):
    """records JSON: {records: [...], category_ids: [...] (COCO only)}.

    split_config is either {partitions: {train/validation/test: [record IDs]}}
    or {seed: integer, counts: {train/validation/test: integer}}. Exact IDs are
    strings: CIFAR "train:0", COCO/VQA "123", ADE the supplied image ID. All
    records must be assigned exactly once. Seeded splitting uses SHA-256 rank,
    independent of Python/NumPy RNG versions and input order.
    """
    require(task in TASKS, "unknown task")
    public = read_json(records_path)
    config = read_json(split_config_path)
    require(isinstance(public, dict), "records file must be an object")
    indexed = index_records(task, public.get("records"))
    require(("partitions" in config) != ("counts" in config), "supply explicit partitions OR seed/counts")
    if "partitions" in config:
        selected = config["partitions"]
        require(isinstance(selected, dict) and bool(selected), "partitions must be a nonempty object")
        for ids in selected.values():
            require(isinstance(ids, list) and all(isinstance(i, str) for i in ids), "partition IDs must be strings")
        algorithm = "explicit-supplied-IDs"
    else:
        seed = integer(config.get("seed"), "split seed")
        counts = config["counts"]
        require(isinstance(counts, dict) and bool(counts), "counts must be a nonempty object")
        for count in counts.values():
            integer(count, "partition count", 1)
        require(sum(counts.values()) == len(indexed), "counts must assign all supplied records")
        ordered = sorted(indexed, key=lambda k: (hashlib.sha256(f"{seed}\0{k}".encode()).digest(), k))
        selected, start = {}, 0
        for partition in PARTITIONS:
            if partition in counts:
                selected[partition] = ordered[start:start + counts[partition]]
                start += counts[partition]
        require(set(counts) <= set(PARTITIONS), "unknown partition name")
        algorithm = "sha256(seed + NUL + record_id)-rank-v1"
    require(set(selected) <= set(PARTITIONS), "unknown partition name")
    assigned = [ident for ids in selected.values() for ident in ids]
    require(len(set(assigned)) == len(assigned), "duplicate or overlapping partition IDs")
    coverage(indexed, assigned)
    manifests = {}
    for partition, ids in selected.items():
        require(bool(ids), "empty partitions must be omitted")
        manifest = {"schema_version": 1, "task": task, "partition": partition,
                    "records": [indexed[key] for key in sorted(ids)],
                    "provenance": {"kind": "user-supplied-split-configuration",
                                   "algorithm": algorithm,
                                   "record_ids_sha256": canonical_hash(sorted(indexed)),
                                   "split_config_sha256": canonical_hash(config)}}
        if task == "coco":
            manifest["category_ids"] = public.get("category_ids")
        manifests[partition] = load_manifest(manifest)
    # Validate everything before creating output files; never replace a manifest.
    out_dir = Path(out_dir)
    require(not any((out_dir / f"{name}.json").exists() for name in manifests),
            "output manifest already exists; choose a fresh output directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, manifest in manifests.items():
        (out_dir / f"{name}.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return {name: str(out_dir / f"{name}.json") for name in manifests}
