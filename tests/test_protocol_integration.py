"""Small protocol fixtures run the controller and journal without an external model."""
from pathlib import Path
import json

import pytest

from corva.cli import hash_file, make_manifest
from corva.contracts import ValidationError, digest
from corva.experiments import prepare_suite, load_suite, summarize_suite
from corva.retrieval import (COMPATIBILITY_KEYS, control_queries, online_context,
                             online_settings, limit_role_context)
from corva.runtime import Controller
from corva.submission import offline_score_incumbents, _offline_sources
from corva.writer import Writer
from test_experiments import specification
from test_incumbent_scoring import fixture, IMAGE
from test_retrieval import MODEL, index_for, record
from test_runtime import config, LocalTestTools, ScriptedProvider


def make_bank(tmp_path, cfg, mode):
    manifest = cfg["manifest"]
    bank = [record("exact", [0, 1], "delivery"), record("similar", [1, 0]),
            record("neither", [0, 1])]
    for row in bank:
        row.update({key: manifest[key] for key in COMPATIBILITY_KEYS})
        row["retrieval_keys"]["evidence"]["fields"] = ["data_ready"]
        op = manifest["operations"]["improve"]
        row.update(attempt_id="attempt-"+row["episode_id"], key="quality", revision="dev")
        row["promoted_profile"] = {
            "profile_id": row["episode_id"],
            "applicability": {"operation": "improve", "gap_ids": ["quality"]},
            "executable_entry": {"kind": "react", "instruction": "Improve validation score"},
            **{k: op[k] for k in ("input_contract", "output_contract", "tool_permissions")}}
        row["checks"] = dict(PathOK=True, SubmitOK=True, OutOK=True)
        row["execution"] = {"status": "success"}
        row["sources"] = {"old:workspace-observation": {"payload": "past"}}
    path = tmp_path/"bank.json"
    path.write_text(json.dumps(bank))
    cfg.update(bank_path=str(path), bank_sha256=hash_file(path),
               retrieval={"mode": mode, "role_token_limit": 4000})
    if mode != "exact":
        cache = index_for(bank, control_queries(manifest))
        path = tmp_path/"index.json"
        path.write_text(json.dumps(cache))
        cfg["retrieval"].update(index_path=str(path), index_sha256=digest(cache),
                                dimensions=2, model=MODEL)
    return bank


@pytest.mark.parametrize("mode,ids", [("exact", ["exact"]), ("semantic", ["similar"]),
                                     ("hybrid", ["exact", "similar"])])
def test_controller_calls_use_only_selected_development_records(tmp_path, mode, ids):
    cfg, truth = config(tmp_path)
    make_bank(tmp_path, cfg, mode)
    class Seen(ScriptedProvider):
        def generate(self, messages, limit, request_id, role):
            payload = json.loads(messages[1]["content"])
            if role == "evidence":
                assert list(payload["sources"]) == [payload["observation_source_id"]]
            if role == "action" and role not in self.calls:
                assert [r["episode_id"] for r in payload["memory"]] == ids
                assert sorted(p["profile_id"] for p in payload["profiles"]) == sorted(ids)
            return super().generate(messages, limit, request_id, role)
    provider = Seen(truth)
    ctl = Controller(cfg, provider, LocalTestTools(cfg["workspace"]))
    try:
        output = ctl.run()
        assert output["result"] and output["result"]["validation_score"] == 100
        assert provider.calls == ["evidence", "action", "worker", "worker", "evidence", "action"]
        for role in ("evidence", "action"):
            receipt = ctl.writer.get_checkpoint(0, "retrieval:"+role)["receipt"]
            assert receipt["returned_ids"] == ids
            assert receipt["role_token_limit"] == 4000
            assert 0 < receipt["retrieved_tokens"] <= 4000
        second = ctl.writer.get_checkpoint(1, "retrieval:evidence")["receipt"]
        assert cfg["run_id"]+":0" in second["returned_ids"]
        assert len(ctl.bank) == 3
        assert ctl.run()["result"] == output["result"] and len(provider.calls) == 6
    finally:
        ctl.writer.close()


def test_no_fallback_for_missing_query_or_changed_index(tmp_path):
    cfg, _ = config(tmp_path)
    bank = make_bank(tmp_path, cfg, "hybrid")
    args = online_settings(cfg)
    with pytest.raises(ValidationError, match="missing"):
        online_context("action", bank, [], cfg["manifest"], {"gaps": ["uncached"]}, *args)
    Path(cfg["retrieval"]["index_path"]).write_text("{}")
    with pytest.raises(ValidationError, match="hash changed"):
        online_settings(cfg)


def test_context_counts_promoted_profiles_and_never_clips_a_record():
    bounded = {"records": [{"item": "short"}], "profiles": [{"entry": " data"*4001}], "receipt": {}}
    with pytest.raises(ValidationError, match="exceed 4000"):
        limit_role_context(bounded)
    assert len(bounded["profiles"][0]["entry"]) == 5*4001


@pytest.mark.parametrize("k", [0, 4, 8])
def test_context_depth_leaves_bank_and_library_fixed(tmp_path, k):
    cfg, _ = config(tmp_path)
    rows = make_bank(tmp_path, cfg, "exact")
    rows = [dict(rows[0], episode_id=str(i)) for i in range(9)]
    cfg["retrieval"]["context_k"] = k
    result = online_context("action", rows, [], cfg["manifest"], {"gaps": ["delivery"]}, *online_settings(cfg))
    assert len(rows) == 9 and len(result["records"]) == k
    assert "profiles" not in result and result["receipt"]["context_k"] == k


def test_distinct_workflows_form_separate_paired_blocks(tmp_path):
    spec_path = specification(tmp_path)
    spec = json.loads(spec_path.read_text())
    first = Path(spec["tasks"]["cifar"])
    second = tmp_path/"second.json"
    second.write_bytes(first.read_bytes())
    spec["tasks"]["cifar"] = {"I1": first.name, "I2": second.name}
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="workflow inputs"):
        prepare_suite(spec_path, tmp_path/"same")
    cfg = json.loads(second.read_text())
    cfg["workspace"] = str(tmp_path/"workspace-2")
    Path(cfg["workspace"]).mkdir()
    Path(cfg["workspace"], "initial.txt").write_text("different workflow")
    second.write_text(json.dumps(cfg))
    suite = prepare_suite(spec_path, tmp_path/"paired")
    assert len(suite["runs"]) == 12
    path = tmp_path/"paired"/"suite.json"
    summary = summarize_suite(path)
    assert {r["workflow"] for r in summary["rows"]} == {"I1", "I2"}
    assert all(r["qualified"] is None for r in summary["rows"])
    assert len({r["paired_inputs_hash"] for r in summary["rows"]}) == 4
    suite["runs"][0]["workflow"] = "I2"
    path.write_text(json.dumps(suite))
    with pytest.raises(ValueError, match="identity"):
        load_suite(path)


def test_cifar_wrong_split_rejected_before_inference(tmp_path, monkeypatch):
    cfg, manifest, data, labels, _, calls = fixture(tmp_path, monkeypatch)
    manifest["records"][0]["split"] = "train"
    Path(cfg["task_manifest"]).unlink()
    with pytest.raises(ValueError, match="official test"):
        offline_score_incumbents(cfg["run_directory"], manifest, data, labels, sandbox={"image": IMAGE})
    assert not calls

def test_frozen_validation_identity_prevents_hidden_overlap_after_manifest_removal(tmp_path):
    data = tmp_path/"test"
    data.mkdir()
    labels = tmp_path/"labels.json"
    labels.write_text("[]")
    validation = {"task": "vqa", "schema_version": 1, "partition": "validation",
                  "records": [{"image_id": 11, "question_id": 2}]}
    path = tmp_path/"validation.json"
    path.write_text(json.dumps(validation))
    cfg = {"task_manifest": str(path), "manifest": make_manifest(validation, 4)}
    root = tmp_path/"run"
    writer = Writer(root, "cohort", cfg, [500,128000])
    writer.finalize({"status": "stopped_no_submission", "result": None})
    writer.close()
    path.unlink()
    test = dict(validation, partition="test")
    with pytest.raises(ValueError, match="overlap"):
        _offline_sources(root, test, data, labels, {"image": IMAGE}, None)
    # VQA is paired on question ID. Distinct questions on a common image are legal.
    test["records"] = [{"image_id": 11, "question_id": 3}]
    assert _offline_sources(root, test, data, labels, {"image": IMAGE}, None)[0] == test

@pytest.mark.parametrize("axis,cap", [(axis, cap) for axis, caps in
    (("generated", (64000,128000,256000)), ("input", (80000,160000,320000)), ("cost", (5,10,20)))
    for cap in caps])
def test_independent_sweeps_pin_identical_limits_in_paired_runs(tmp_path, axis, cap):
    path = specification(tmp_path)
    spec = json.loads(path.read_text())
    template = Path(spec["tasks"]["cifar"])
    base = json.loads(template.read_text())
    base["provider"]["model"] = "gpt-4o-2024-11-20"
    template.write_text(json.dumps(base))
    spec.update(sweep={"axis":axis,"limit":cap}, variants=["corva","mono2"])
    path.write_text(json.dumps(spec))
    root = tmp_path/"suite"
    suite = prepare_suite(path, root)
    assert len(suite["runs"]) == 4
    for row in suite["runs"]:
        cfg = json.loads((root/row["config"]).read_text())
        assert cfg["sweep"] == spec["sweep"]
        assert cfg["budget"] == [500, cap if axis == "generated" else 128000]
    assert summarize_suite(root/"suite.json")["sweep"] == spec["sweep"]
    suite["runs"].pop()
    (root/"suite.json").write_text(json.dumps(suite))
    with pytest.raises(ValueError, match="missing"):
        load_suite(root/"suite.json")


def test_cost_sweep_needs_known_model_and_no_unaccounted_embeddings(tmp_path):
    from corva.cli import run_sweep
    cfg = {"provider": {"model": "unknown"}, "sweep": {"axis": "cost", "limit": 5}}
    with pytest.raises(ValueError, match="GPT-4o"):
        run_sweep(cfg)
    cfg.update(provider={"model":"gpt-4o-2024-11-20"}, retrieval={"mode":"hybrid"})
    with pytest.raises(ValueError, match="Exact"):
        run_sweep(cfg)


def test_live_cost_sweep_charges_once_and_seals_totals(tmp_path):
    class WithReceipts(ScriptedProvider):
        def generate(self, *args):
            g = super().generate(*args)
            g.receipt["usage"] = dict(prompt_tokens=20, completion_tokens=5,
                                      prompt_tokens_details={"cached_tokens": 4})
            return g
    cfg, truth = config(tmp_path)
    cfg.update(sweep={"axis":"cost","limit":5}, provider={"model":"gpt-4o-2024-11-20"})
    ctl = Controller(cfg, WithReceipts(truth), LocalTestTools(cfg["workspace"]))
    try:
        output = ctl.run()
        assert output["result"]["validation_score"] == 100
        totals = output["sweep"]
        assert totals["input_tokens"] == 120 and totals["cached_input_tokens"] == 24
        assert totals["spent"] == pytest.approx(6 * (16+5*3) / 100000)
        assert ctl.run()["sweep"] == totals
    finally:
        ctl.writer.close()


@pytest.mark.parametrize("variant", ["mono2","mono2_no_recovery","mono2_feedback"])
def test_matched_controls_keep_two_charged_passes_and_bind_predicates(tmp_path, variant):
    from test_variant_runtime import VariantProvider
    cfg, truth = config(tmp_path)
    cfg.update(variant=variant, max_rounds=1)
    provider = VariantProvider(truth)
    ctl = Controller(cfg, provider, LocalTestTools(cfg["workspace"]))
    try:
        assert ctl.run()["result"]["validation_score"] == 100
        assert provider.calls == ["joint:1", "joint:2", "worker", "worker"]
        assert ctl.variant["disabled_eligibilities"] == (["correction","retry"] if variant=="mono2_no_recovery" else [])
        for _, payload in provider.envelopes[:2]:
            if variant == "mono2_feedback":
                feedback = payload["predicate_feedback"]
                assert feedback["artifact_valid"]["value"] is False
                assert feedback["quality_target"]["value"] is None
                ref = feedback["data_ready"]["source_refs"][0]
                assert ref["sha256"] == payload["sources"][payload["observation_source_id"]]["sha256"]
            else:
                assert "predicate_feedback" not in payload
    finally:
        ctl.writer.close()


def test_matched_intervention_summaries_pair_correct_arms(tmp_path):
    path = specification(tmp_path)
    spec = json.loads(path.read_text())
    spec.update(variants=["corva","mono2_feedback","no_recovery","mono2_no_recovery"])
    path.write_text(json.dumps(spec))
    prepare_suite(path, tmp_path/"suite")
    result = summarize_suite(tmp_path/"suite"/"suite.json")
    assert set(result["matched_controls"]) == {"no_recovery_vs_mono2_no_recovery", "corva_vs_mono2_feedback"}
    assert not result["paired_vs_two_pass"]


def test_paired_suite_freezes_every_launch_before_execution(tmp_path):
    import contextlib
    import io
    from corva.cli import main
    spec = {
        "tasks": {task: {f"I{i}": f"{task}-{i}.json" for i in (1, 2)}
                  for task in ("cifar", "coco", "ade", "vqa")},
        "seeds": [19, 23, 31, 43, 59],
        "variants": ["corva", "mono2", "mono3"],
    }
    data = tmp_path/"data"
    data.mkdir()
    (data/"input.txt").write_text("fixture")
    labels = tmp_path/"private.json"
    labels.write_text("[]")
    # A launchable ADE configuration binds the actual external mask, and
    # the VQA evaluator needs a public questions file inside the data mount.
    from PIL import Image
    Image.new("L", (4,3), color=1).save(tmp_path/"sample.png")
    ade_labels = tmp_path/"ade-labels.json"
    ade_labels.write_text('[{"id":"sample","mask":"sample.png"}]')
    questions = data/"questions.json"
    questions.write_text('{"questions":[{"question_id":11,"image_id":1,"question":"What?"}]}')
    samples = {"cifar":{"split":"train","index":0}, "vqa":{"image_id":1,"question_id":11},
               "coco":{"image_id":1,"height":3,"width":4}, "ade":{"id":"sample","height":3,"width":4}}
    for task, workflows in spec["tasks"].items():
        manifest = {"task":task, "schema_version":1, "records":[samples[task]], "partition":"validation"}
        if task=="coco":
            manifest["category_ids"] = [1]
        validation = tmp_path/(task+".validation.json")
        validation.write_text(json.dumps(manifest))
        for name, path in workflows.items():
            base = tmp_path/(task+"-"+name)
            workspace = base/"workspace"
            workspace.mkdir(parents=True)
            (workspace/"initial.txt").write_text(task+"-"+name)
            with contextlib.redirect_stdout(io.StringIO()):
                main(["init", "--task-manifest",str(validation), "--workspace",str(workspace),
                      "--dataset-root",str(data), "--annotations",str(ade_labels if task=="ade" else labels),
                      *(["--questions",str(questions)] if task=="vqa" else []), "--run-id",base.name,
                      "--run-directory",str(base/"ledger"), "--image","sha256:"+"a"*64,"--seed","19",
                      "--output",str(tmp_path/path)])
    spec_path = tmp_path/"workflow-spec.json"
    spec_path.write_text(json.dumps(spec))
    rows = prepare_suite(spec_path, tmp_path/"suite")["runs"]
    assert len(rows) == 120 and len({r["paired_inputs_hash"] for r in rows}) == 40
    summary = summarize_suite(tmp_path/"suite"/"suite.json")
    assert all(row["status"] == "not_run" and row["qualified"] is None for row in summary["rows"])
    assert {v:sum(r["variant"]==v for r in rows) for v in spec["variants"]} == dict(corva=40,mono2=40,mono3=40)


def test_darwin_post_exit_cleanup_requires_confirmed_empty_group(monkeypatch):
    from corva import supervisor
    def denied(*args):
        raise PermissionError("fixture permission error")
    monkeypatch.setattr(supervisor.sys, "platform", "darwin")
    monkeypatch.setattr(supervisor.os, "killpg", denied)
    monkeypatch.setattr(supervisor, "_group_usage", lambda pid: [])
    assert supervisor._kill_group(901) is False
    monkeypatch.setattr(supervisor, "_group_usage", lambda pid: [{"pid":901}])
    with pytest.raises(PermissionError):
        supervisor._kill_group(901)
    monkeypatch.setattr(supervisor, "_group_usage", denied)
    with pytest.raises(PermissionError):
        supervisor._kill_group(901)
