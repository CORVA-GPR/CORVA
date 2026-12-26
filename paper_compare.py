"""Summarize independent controller exports or graded MLE-bench trials.

These are user-supplied observations. They are never added to runtime ledgers.
"""
import argparse
import json
import math
from pathlib import Path

from corva.metrics import aggregate_rows, paired_statistics
from corva.tasks.protocol import CORE_THRESHOLDS, EXTERNAL_THRESHOLDS, qualifies


def check_number(value, key, maximum=None):
    if value is not None and (
        type(value) not in (float, int) or not math.isfinite(value) or value < 0
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"Invalid {key}: {value}")


def load_rows(source, external, reference):
    tasks = EXTERNAL_THRESHOLDS if external else CORE_THRESHOLDS
    rows, keys, arms, seeds = [], set(), set(), set()
    for line, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        record = json.loads(raw)
        task, arm, seed = (record[k] for k in ("task", "variant", "seed"))
        key = (task, arm, seed)
        if (task not in tasks or not isinstance(arm, str) or not arm.strip()
                or type(seed) is not int or key in keys):
            raise ValueError(f"Unexpected or duplicate trial on line {line}")
        keys.add(key)
        arms.add(arm)
        seeds.add(seed)
        valid, score = record["valid"], record["offline_quality"]
        if type(valid) is not bool or (not valid and score is not None):
            raise ValueError(f"Inconsistent delivery or held-out score on line {line}")
        row = dict(task=task, variant=arm, seed=seed, valid=valid, offline_quality=score,
                   qualified=qualifies(task, score, valid=valid))
        if reference:
            for name in ("paired_inputs_hash", "test_population_hash"):
                if not isinstance(record.get(name), str) or not record[name].strip():
                    raise ValueError(f"Missing pairing identity {name} on line {line}")
                row[name] = record[name]
        if not external:
            if record.get("ever_valid") is not None and type(record["ever_valid"]) is not bool:
                raise ValueError(f"Invalid ever_valid on line {line}")
            row["ever_valid"] = record.get("ever_valid")
            for name in ("fvb", "fqb", "validation_quality", "input_tokens",
                         "controller_output_tokens", "gpu_allocation_hours", "online_wall_hours"):
                value = record.get(name)
                check_number(value, name, 100 if name in ("fvb", "fqb", "validation_quality") else None)
                row[name] = value
            if row["validation_quality"] is not None and type(record.get("delivery_valid")) is not bool:
                raise ValueError("Supply delivery_valid for validation results")
            row["delivery_valid"] = record.get("delivery_valid")
        rows.append(row)
    if len(seeds) != 5 or len(keys) != 5 * len(tasks) * len(arms):
        raise ValueError("Expected five matched seeds and every task for each method, including failures")
    if reference and (reference not in arms or len(arms) < 2):
        raise ValueError("Provide the named reference and at least one comparison method")
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path, help="one JSON object per trial")
    cli.add_argument("--external", action="store_true", help="five external competitions")
    cli.add_argument("--reference", help="compute paired effects against this method")
    args = cli.parse_args()
    rows = load_rows(args.records, args.external, args.reference)
    report = {"origin": "supplied_records", "by_variant": aggregate_rows(rows)}
    if args.reference:
        report["paired"] = paired_statistics(rows, reference=args.reference)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
