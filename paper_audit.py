"""Summarize independent CORVA audits from labeled JSON Lines. No model calls."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

FIELDS = {
    "validity": "original_valid rechecked_valid acceptance_logged",
    "diagnosis": "reference diagnosis false_attribution",
    "repair": "resolved",
    "first_blocker": "resolved",
    "selection": "valid tool_calls",
    "gates": "persists violates basic_checks",
    "admission": "expected actual",
    "acceptance": "expected actual",
    "promotion": "expected actual",
    "replay": "condition returned selected cap first_qualified_tokens final_qualified",
}
CONDITIONS = {"unchanged", "renamed", "stale"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def label(x):
    return type(x) is str and bool(x) and x == x.strip()


def unique_object(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def load_banks(path):
    if path is None:
        return {}
    banks = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique_object)
    require(type(banks) is dict and banks and set(banks) <= CONDITIONS, "invalid bank conditions")
    for bank in banks.values():
        require(type(bank) is dict and bank and all(label(k) and type(v) is bool
                for k, v in bank.items()), "each bank must map Profile IDs to boolean stale flags")
    return banks


def validate(r, banks):
    require(type(r) is dict and all(label(r.get(k)) for k in ("study", "arm", "id")),
            "study, arm and id must be nonempty strings")
    study = r["study"]
    require(study in FIELDS, "unknown study")
    fields = set(FIELDS[study].split())
    require(set(r) == fields | {"study", "arm", "seed", "id"}, f"expected fields for {study}: {FIELDS[study]}")
    require(type(r["seed"]) is int, "seed must be an integer")
    for k in fields - {"reference", "diagnosis", "tool_calls", "condition", "returned",
                       "selected", "cap", "first_qualified_tokens"}:
        require(type(r[k]) is bool, f"{k} must be boolean")
    if study == "diagnosis":
        for k in ("reference", "diagnosis"):
            v = r[k]
            require(type(v) is list and len(v) == 3 and all(map(label, v)), f"{k} needs three labels")
    elif study == "selection":
        require(type(r["tool_calls"]) is int and r["tool_calls"] >= 0, "invalid tool count")
    elif study == "gates":
        require(r["basic_checks"], "both gate conditions require basic checks")
    elif study == "replay":
        require(r["arm"] in {"exact", "semantic", "hybrid"}, "unknown replay mode")
        require(label(r["condition"]) and r["condition"] in banks, "supply --banks for this condition")
        bank = banks[r["condition"]]
        for k in ("returned", "selected"):
            require(type(r[k]) is list and all(label(x) and x in bank for x in r[k]), f"invalid {k} IDs")
        require(set(r["selected"]) <= set(r["returned"]), "selection outside returned Profiles")
        cap, event = r["cap"], r["first_qualified_tokens"]
        require(type(cap) is int and cap > 0, "cap must be a positive integer")
        require(event == "absent" or (type(event) is int and 0 <= event <= cap),
                "expected first qualifying token count within cap or 'absent'")
        require(event != "absent" or not r["final_qualified"], "qualified final requires an event")


def block(study, rows, bank):
    n = len(rows)
    def rate(test):
        return 100 * sum(test(r) for r in rows) / n

    if study == "validity":
        return dict(original_pct=rate(lambda r: r["original_valid"]),
                    rechecked_pct=rate(lambda r: r["rechecked_valid"]),
                    added=sum(r["rechecked_valid"] and not r["original_valid"] for r in rows),
                    removed=sum(r["original_valid"] and not r["rechecked_valid"] for r in rows),
                    valid_without_event=sum(r["rechecked_valid"] and not r["acceptance_logged"] for r in rows))
    if study == "diagnosis":
        return dict(correct_pct=rate(lambda r: r["reference"] == r["diagnosis"] and not r["false_attribution"]))
    if study in {"repair", "first_blocker"}:
        return dict(resolved=sum(r["resolved"] for r in rows), resolved_pct=rate(lambda r: r["resolved"]))
    if study == "selection":
        return dict(valid_pct=rate(lambda r: r["valid"]), tool_calls=statistics.mean(r["tool_calls"] for r in rows))
    if study == "gates":
        return dict(propagated_pct=rate(lambda r: r["persists"] and r["violates"]))
    if study == "replay":
        returned = {p for r in rows for p in r["returned"]}
        selected = [p for r in rows for p in r["selected"]]
        return dict(coverage_pct=100 * len(returned) / len(bank),
                    stale_pct=100 * sum(bank[p] for p in selected) / len(selected) if selected else None,
                    qualified_pct=rate(lambda r: r["final_qualified"]),
                    fqb_pct=statistics.mean(100 if r["first_qualified_tokens"] == "absent" else
                                            100 * r["first_qualified_tokens"] / r["cap"] for r in rows))
    return dict(error_pct=rate(lambda r: r["expected"] != r["actual"]))


def summarize(rows, banks):
    groups, seen = defaultdict(lambda: defaultdict(list)), set()
    for i, line in enumerate(rows, 1):
        try:
            r = json.loads(line, object_pairs_hook=unique_object)
            validate(r, banks)
            key = (r["study"], r.get("condition", ""), r["arm"])
            item = (*key, r["seed"], r["id"])
            require(item not in seen, "duplicate case in arm and seed")
            seen.add(item)
            groups[key][r["seed"]].append(r)
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from exc
    require(groups, "empty audit")
    reports, designs = [], {}
    for (study, condition, arm), seeds in sorted(groups.items()):
        all_rows = [r for batch in seeds.values() for r in batch]
        if study in {"selection", "validity", "replay"}:
            design = {(r["seed"], r["id"], r.get("cap")) for r in all_rows}
            require(designs.setdefault(study, design) == design, f"unmatched cases in {study}")
        if study == "replay":
            require(len({r["cap"] for r in all_rows}) == 1, "mixed replay caps")
        blocks = {s: dict(n=len(batch), **block(study, batch, banks.get(condition)))
                  for s, batch in sorted(seeds.items())}
        stats = {}
        for k in next(iter(blocks.values())):
            if k.endswith("_pct") or k == "tool_calls":
                values = [b[k] for b in blocks.values()]
                complete = None not in values
                stats[k] = dict(mean=statistics.mean(values) if complete else None,
                                sample_sd=statistics.stdev(values) if complete and len(values) > 1 else None)
        report = dict(study=study, arm=arm, n=len(all_rows), seed_blocks=blocks, summary=stats)
        if condition:
            report.update(condition=condition, bank_size=len(banks[condition]), cap=all_rows[0]["cap"])
        else:
            report["pooled"] = block(study, all_rows, None)
        reports.append(report)
    # The validity audit compares the same launch IDs before and after rechecking.
    def validity(arm):
        return {(s, r["id"]): r for s, batch in groups.get(("validity", "", arm), {}).items() for r in batch}

    a, b = validity("corva"), validity("mono2")
    output = {"reports": reports}
    if a and b:
        paired = {}
        for field in ("original_valid", "rechecked_valid"):
            wins = sum(a[k][field] and not b[k][field] for k in a)
            losses = sum(b[k][field] and not a[k][field] for k in a)
            n = wins + losses
            tail = sum(math.comb(n, j) for j in range(min(wins, losses) + 1))
            paired[field] = dict(corva_only=wins, mono2_only=losses, mcnemar_p=min(1.0, 2 * tail / (1 << n)))
        output["paired_validity"] = paired
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path, help="one complete labeled case per JSON line")
    p.add_argument("--origin", required=True, choices=["historical", "new"])
    p.add_argument("--banks", type=Path, help="JSON mapping replay conditions to Profile ID / stale flag maps")
    args = p.parse_args()
    try:
        with args.records.open(encoding="utf8") as stream:
            output = summarize(stream, load_banks(args.banks))
        print(json.dumps(dict(origin=args.origin, **output), indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
