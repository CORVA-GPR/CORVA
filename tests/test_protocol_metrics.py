"""Synthetic fixtures for task thresholds, paired statistics and budget accounting."""
import json

import pytest

from corva.metrics import (_input_totals, _receipt_outcome, aggregate_rows,
                           paired_statistics, read_run_metrics)
from corva.tasks import ContractError
from corva.tasks.common import coverage
from corva.tasks.protocol import (CORE_THRESHOLDS, EXTERNAL_THRESHOLDS, qualifies,
                                  validate_partitions)
from corva.usage import AuditIncomplete
from corva.writer import Writer


def test_core_and_external_thresholds_are_inclusive_in_their_native_units():
    assert CORE_THRESHOLDS == {"cifar": 78, "coco": 33, "ade": 38, "vqa": 59}
    for task, threshold in CORE_THRESHOLDS.items():
        assert qualifies(task, threshold)
        assert not qualifies(task, threshold - 0.001)
        assert qualifies(task, None) is None
        assert qualifies(task, None, valid=False) is False
    for task, (direction, threshold) in EXTERNAL_THRESHOLDS.items():
        assert qualifies(task, threshold)
        assert qualifies(task, threshold + .001) is (direction == ">=")
        assert qualifies(task, threshold - .001) is (direction == "<=")
    with pytest.raises(ContractError):
        qualifies("aerial-cactus-identification", 95)
    with pytest.raises(ContractError):
        qualifies("vqa", float("nan"))


def test_partition_identity_depends_on_the_task():
    v = dict(task="vqa", schema_version=1, partition="validation",
             records=[dict(question_id=1, image_id=27)])
    t = dict(v, partition="test", records=[dict(question_id=2, image_id=27)])
    validate_partitions(v, t)
    with pytest.raises(ContractError, match="overlap"):
        validate_partitions(v, dict(t, records=v["records"]))
    cifar = dict(v, task="cifar", records=[dict(split="train", index=0)])
    test = dict(cifar, partition="test", records=[dict(split="test", index=0)])
    validate_partitions(cifar, test)
    with pytest.raises(ContractError, match="10000"):
        validate_partitions(cifar, test, paper_sizes=True)
    with pytest.raises(ContractError, match="same task"):
        validate_partitions(cifar, t)


def test_coco_rejects_superset_categories_from_single_use_iterators():
    with pytest.raises(ContractError, match="extra"):
        coverage(map(str, [1]), map(str, [1, 2]))


def test_dont_round_before_qualification_or_mix_metric_units_or_coverage():
    receipt = dict(selected_artifact="id", status="scored", partition="test", task="vqa",
                   internal_checks=dict(passed=True, count=100),
                   evaluator=dict(metric="vqa_accuracy", scale="percent", count=100,
                                  value=59.0, unrounded_value=58.999))
    assert _receipt_outcome(receipt, "id", "vqa", 59) == (True, False, 58.999)
    for changed in ({"metric": "miou"}, {"scale": "fraction"}, {"count": 99}):
        modified = dict(receipt, evaluator=dict(receipt["evaluator"], **changed))
        with pytest.raises(ValueError):
            _receipt_outcome(modified, "id", "vqa", 59)


def test_no_cache_report_is_not_a_measured_zero():
    assert _input_totals([dict(input_tokens=9)]) == {
        "input_tokens": 9, "cached_input_tokens": None, "uncached_input_tokens": None}
    assert _input_totals([dict(cost=[0, 4])])["input_tokens"] is None
    with pytest.raises(AuditIncomplete):
        _input_totals([dict(input_tokens=4, cached_input_tokens=7)])


def test_ledger_separates_controller_and_worker_outputs_and_caching(tmp_path):
    from test_metrics import config, finish
    c = config(tmp_path)
    writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    ids = []
    for role, n, hit in (("joint:1", 10, 6), ("joint:2", 15, 4), ("worker", 24, 0)):
        key = f"{writer.run_id}:0:{role}"
        ids.append(key)
        writer.begin_operation(key, role, {})
        writer.finish_operation(key, dict(cost=[0, n], input_tokens=12,
                                         usage={"prompt_tokens_details": {"cached_tokens": hit}}))
    writer.settle(dict(round=0, run_id=c["run_id"], usage_receipts=ids))
    finish(writer)
    row = read_run_metrics(c)
    assert row["controller_output_tokens"] == 25
    assert row["worker_output_tokens"] == 24
    assert row["generated_tokens"] == 49
    assert row["input_tokens"] == 36
    assert row["cached_input_tokens"] == 10
    assert row["uncached_input_tokens"] == 26
    assert row["simulated_cost_usd"] == pytest.approx(.00173)
    assert row["valid"] is False and row["fvb"] == row["fqb"] == 100


def test_native_effects_use_only_shared_scoreable_pairs_then_equal_seed_weights():
    # The first seed contributes two native pairs, the second one pair.
    rows = []
    for seed, workflow, a, b in [(1, "x", 86, 80), (1, "y", 82, 80),
                                (2, "x", 81, 80), (2, "y", 95, None)]:
        for name, score in (("corva", a), ("mono2", b)):
            rows.append(dict(task="cifar", workflow=workflow, seed=seed, variant=name,
                             valid=score is not None, qualified=score is not None,
                             offline_quality=score))
    stats = aggregate_rows(rows)
    assert stats["corva"]["pooled"]["Q"]["denominator"] == 4
    assert stats["mono2"]["summaries"]["valid"]["mean"] == 75
    paired = paired_statistics(rows)["corva"]
    native = paired["native_by_task"]["cifar"]
    assert native["n"] == 3 and native["seed_blocks"] == {"1": 4, "2": 1}
    assert native["mean"] == 2.5
    rows[-1]["valid"] = None
    assert paired_statistics(rows)["corva"]["effects"]["valid"]["mcnemar_p"] is None
    rows[-1]["paired_inputs_hash"] = "different"
    with pytest.raises(ValueError, match="inputs differ"):
        paired_statistics(rows)


def test_paired_binary_and_native_effects_on_synthetic_seeds():
    rows = []
    for seed in range(1, 4):
        for variant, qualified in (("left", True), ("right", False)):
            rows.append(dict(task="cifar", variant=variant, seed=seed,
                             qualified=qualified, valid=True, ever_valid=True,
                             offline_quality=80 + seed if qualified else 75 - seed))
    paired = paired_statistics(rows, "right")["left"]
    effects = paired["effects"]
    assert effects["qualified"]["mean_pp"] == 100
    assert effects["qualified"]["ci95_pp"] == [100, 100]
    assert effects["qualified"]["mcnemar_p"] == pytest.approx(2 / 2**3)
    assert effects["valid"]["mcnemar_p"] == 1.0
    native = paired["native_by_task"]["cifar"]
    assert native["n"] == 3
    assert native["mean"] == 9
    assert native["wilcoxon_p"] == pytest.approx(2 / 2**3)


def test_cli_held_out_indicators_are_separate_from_validation(tmp_path, capsys):
    from corva.tasks.cli import main
    v = dict(task="cifar", schema_version=1, partition="validation",
             records=[dict(split="train", index=0)])
    t = dict(v, partition="test", records=[dict(split="test", index=0)])
    for name, data in (("v", v), ("t", t), ("scores", [dict(split="test", index=0, label=5)])):
        (tmp_path / name).write_text(json.dumps(data))
    assert main("cifar", ["check-partitions", "--validation", str(tmp_path / "v"),
                          "--test", str(tmp_path / "t")]) == 0
    assert json.loads(capsys.readouterr().out)["disjoint"] is True
    score_path = str(tmp_path / "scores")
    args = ["score", "--manifest", str(tmp_path / "t"), "--artifact", score_path,
            "--annotations", score_path, "--offline-test"]
    assert main("cifar", args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] is True and result["qualified"] is True
    assert result["quality_threshold"] == 78.0
    args[-2] = str(tmp_path / "missing-labels")
    assert main("cifar", args) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] is True and result["qualified"] is None


@pytest.mark.parametrize("mode,cache", [("exact", None), ("semantic", 2), ("hybrid", 0)])
def test_simulated_cost_requires_cache_and_exact_retrieval(tmp_path, mode, cache):
    from test_metrics import config, finish
    c = config(tmp_path)
    c["retrieval"] = {"mode": mode}
    writer = Writer(c["run_directory"], c["run_id"], c, c["budget"])
    key = f"{writer.run_id}:0:worker"
    writer.begin_operation(key, "worker", {})
    writer.finish_operation(key, dict(cost=[0, 10], input_tokens=5, cached_input_tokens=cache))
    writer.settle(dict(round=0, run_id=c["run_id"], usage_receipts=[key]))
    finish(writer)
    assert read_run_metrics(c)["simulated_cost_usd"] is None


def test_resource_bootstrap_uses_matched_seeds_and_ratio_of_means():
    rows = []
    for seed, left, right in [(1, 20, 10), (2, 60, 120)]:
        for name, value in (("corva", left), ("mono2", right)):
            rows.append(dict(variant=name, seed=seed, task="ade", input_tokens=value,
                             generated_tokens=value, controller_output_tokens=0,
                             simulated_cost_usd=value / 1000))
    resources = paired_statistics(rows)["corva"]["resources"]
    for name in ("input_tokens", "generated_tokens", "simulated_cost_usd"):
        assert resources[name]["normalized_percent"] == pytest.approx(100 * 80 / 130)
        assert resources[name]["ci95_normalized_percent"] == pytest.approx([50, 200])
    assert resources["input_tokens"]["ci95_difference"] == [-60, 10]
    assert resources["controller_output_tokens"]["normalized_percent"] is None
    assert resources["worker_output_tokens"]["known_pairs"] == 0
    rows[-1]["input_tokens"] = None
    partial = paired_statistics(rows)["corva"]["resources"]["input_tokens"]
    assert partial["known_pairs"] == 1 and partial["expected_pairs"] == 2
    assert partial["mean_difference"] is partial["normalized_percent"] is None
