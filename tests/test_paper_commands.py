"""Offline checks for the paper utilities. All records below are synthetic."""
import json

import pytest

import paper_audit
import paper_cases
import paper_compare
import paper_runs
from corva import experiments


def test_audit_keeps_rechecks_separate_from_events():
    original = dict(study="validity", seed=7, id="case", arm="corva",
                    original_valid=False, rechecked_valid=True, acceptance_logged=False)
    other = dict(original, arm="mono2", rechecked_valid=False)
    lines = list(map(json.dumps, (original, other)))
    report = paper_audit.summarize(lines, {})
    assert report["paired_validity"]["original_valid"]["corva_only"] == 0
    assert report["paired_validity"]["rechecked_valid"]["corva_only"] == 1
    assert report["reports"][0]["pooled"]["valid_without_event"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        paper_audit.summarize(lines + lines, {})


def test_replay_counts_distinct_returns_and_repeated_selections():
    bank = {"stale": {"a": True, "b": False, "c": False}}
    row = dict(study="replay", condition="stale", arm="exact", seed=7, id="first",
               returned=["a", "b"], selected=["a", "b", "a"], cap=80,
               first_qualified_tokens=20, final_qualified=True)
    second = dict(row, id="second", returned=["b"], selected=["b"],
                  first_qualified_tokens="absent", final_qualified=False)
    report = paper_audit.summarize(map(json.dumps, [row, second]), bank)
    block = report["reports"][0]["seed_blocks"][7]
    assert block["coverage_pct"] == pytest.approx(200 / 3)
    assert block["stale_pct"] == 50
    assert block["fqb_pct"] == 62.5
    with pytest.raises(ValueError):
        paper_audit.summarize([json.dumps(dict(second, first_qualified_tokens=None))], bank)


def test_external_score_direction_and_complete_grid(tmp_path):
    path = tmp_path / "trials.jsonl"
    rows = [dict(task=task, seed=seed, variant="example", valid=True, offline_quality=threshold)
            for task, (_, threshold) in paper_compare.EXTERNAL_THRESHOLDS.items()
            for seed in range(5)]

    def load(records):
        path.write_text("\n".join(map(json.dumps, records)), encoding="utf8")
        return paper_compare.load_rows(path, external=True, reference=None)

    assert all(r["qualified"] for r in load(rows))
    for row in rows:
        row["offline_quality"] += 0.01 if row["task"] == "dog-breed-identification" else -0.01
    assert not any(r["qualified"] for r in load(rows))
    with pytest.raises(ValueError, match="duplicate"):
        load(rows[:-1] + [rows[0]])
    with pytest.raises(ValueError, match="every task"):
        load(rows[:-1])


def test_xywh_overlap_and_edge_contact():
    box = [2, 2, 4, 4]
    assert paper_cases.iou(box, box) == 1
    assert paper_cases.iou(box, [6, 2, 4, 4]) == 0
    assert paper_cases.iou(box, [4, 2, 4, 4]) == pytest.approx(1 / 3)


def test_failed_preflight_stops_and_revokes_previous_pass(tmp_path, monkeypatch):
    path = tmp_path / "suite.json"
    runs = [dict(run_id=name, config=f"{name}.json") for name in ("a", "b")]
    path.write_text(json.dumps({"runs": runs}), encoding="utf8")
    for run in runs:
        (tmp_path / run["config"]).write_text("{}", encoding="utf8")
    marker = tmp_path / "passed-preflight.json"
    marker.write_text(json.dumps({"suite": paper_runs.file_digest(path)}), encoding="utf8")
    calls = []

    def invoke(command, **kwargs):
        calls.append(command)
        return {"status": "failed", "returncode": 1}

    for module in (experiments, paper_runs):
        monkeypatch.setattr(module, "load_suite", lambda p: (p, {"runs": runs}))
    monkeypatch.setattr(experiments, "run_limited", invoke)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    with pytest.raises(RuntimeError, match="Stopped at a"):
        paper_runs.check_or_launch(path, preflight=True)
    assert not marker.exists()
    with pytest.raises(ValueError, match="preflight"):
        paper_runs.check_or_launch(path, preflight=False)
    assert len(calls) == 1 and "preflight" in calls[0]
