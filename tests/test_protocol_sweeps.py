"""No network or model downloads. The provider and tokenizer are fixtures."""
from contextlib import contextmanager
import sys
from types import SimpleNamespace

import pytest

from corva.executor import Meter
from corva.sweeps import prompt_tokens, sweep_totals, validate_sweep
from corva.usage import AuditIncomplete, BudgetExhausted, Generation
from corva.writer import Writer


INPUT = {"axis": "input", "limit": 80_000}
COST = {"axis": "cost", "limit": 5}
GENERATED = {"axis": "generated", "limit": 64_000}
MESSAGES = [{"role": "user", "content": "context"}]


@contextmanager
def ledger(directory, sweep):
    budget = [500, sweep["limit"] if sweep["axis"] == "generated" else 128_000]
    writer = Writer(directory, "test", {"sweep": sweep, "run_timeout_seconds": 172_800}, budget)
    try:
        yield writer
    finally:
        writer.close()


class Provider:
    config = {"context_window": 256_000}

    def __init__(self, writer, *responses):
        self.writer = writer
        self.responses = iter(responses)
        self.calls = []

    def generate(self, messages, limit, request_id, role):
        operation = self.writer.operation(request_id)
        assert operation["state"] == "pending"
        assert operation["request"]["limit"] == limit
        if self.writer.manifest["sweep"]["axis"] != "generated":
            assert operation["request"]["sweep_reservation"]["sweep"] == self.writer.manifest["sweep"]
        self.calls.append(request_id)
        prompt, output, cached = next(self.responses)
        usage = {"prompt_tokens": prompt, "completion_tokens": output}
        if cached is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        return Generation("reply", {
            "request_id": request_id, "role": role, "cost": [0, output],
            "input_tokens": prompt, "output_tokens": output, "usage": usage,
        })


def test_independent_matched_sweeps():
    assert validate_sweep(None, [1, 9], 1) is None
    for axis, caps in (("generated", (64_000, 128_000, 256_000)),
                       ("input", (80_000, 160_000, 320_000)), ("cost", (5, 10, 20))):
        for limit in caps:
            sweep = {"axis": axis, "limit": limit}
            budget = [500, limit if axis == "generated" else 128_000]
            assert validate_sweep(sweep, budget, 172_800) == sweep
            for invalid, seconds in (([499, budget[1]], 172_800), ([500, 1], 172_800), (budget, 172_799)):
                with pytest.raises(ValueError):
                    validate_sweep(sweep, invalid, seconds)
    for invalid in ({}, {"axis": "cost", "limit": 5.0}, {"axis": "input", "limit": 80},
                    {"axis": "other", "limit": 5}, dict(COST, extra=True)):
        with pytest.raises(ValueError):
            validate_sweep(invalid, [500, 128_000], 172_800)


def test_plain_text_framing_includes_tool_results(monkeypatch):
    def encoding(name):
        assert name == "o200k_base"
        return SimpleNamespace(encode_ordinary=list)

    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=encoding))
    messages = MESSAGES + [{"role": "assistant", "content": "proposal"},
                           {"role": "user", "content": "tool_observation: <|endoftext|>"}]
    assert prompt_tokens(messages) == 16 + sum(8 + len(m["role"]) + len(m["content"]) for m in messages)
    with pytest.raises(ValueError):
        prompt_tokens([{"role": "user", "content": [{"image": "unknown"}]}])


def test_tokenizer_unavailable_stops_before_dispatch(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    with ledger(tmp_path, INPUT) as writer:
        provider = Provider(writer)
        with pytest.raises(RuntimeError, match="o200k_base"):
            Meter(writer, provider, INPUT).generate("worker", "first", MESSAGES, 12)
        assert not provider.calls and writer.operation("first") is None


def test_input_counts_cache_releases_surplus_and_replays_once(monkeypatch, tmp_path):
    estimates = iter((60_000, 30_011, 30_010))
    monkeypatch.setattr("corva.sweeps.prompt_tokens", lambda messages: next(estimates))
    with ledger(tmp_path, INPUT) as writer:
        provider = Provider(writer, (49_990, 30, 49_990), (30_010, 50, 0))
        meter = Meter(writer, provider, INPUT)
        meter.generate("action", "first", MESSAGES, 100)
        meter.tool("worker", "tool", {"op": "fixture"}, lambda: {"result": "ok"})
        with pytest.raises(BudgetExhausted, match="input"):
            meter.generate("worker", "too-large", MESSAGES, 100)
        assert writer.operation("too-large") is None
        meter.generate("worker", "retry", MESSAGES, 100)
        assert provider.calls == ["first", "retry"]
        assert writer.spent == [1, 80]
        assert sweep_totals(writer, INPUT) == {
            **INPUT, "input_tokens": 80_000, "cached_input_tokens": 49_990,
            "generated_tokens": 80, "simulated_cost_usd": 0.3025, "spent": 80_000, "remaining": 0,
        }
    with ledger(tmp_path, INPUT) as writer:
        provider = Provider(writer)
        meter = Meter(writer, provider, INPUT)
        assert meter.generate("action", "first", MESSAGES, 100) == "reply"
        assert provider.calls == [] and sweep_totals(writer, INPUT)["remaining"] == 0
        with pytest.raises(ValueError, match="identity"):
            meter.generate("action", "first", MESSAGES, 99)
        with pytest.raises(ValueError, match="immutable"):
            Meter(writer, provider)


def test_cost_reserves_uncached_and_max_output_then_charges_actual(monkeypatch, tmp_path):
    estimates = iter((116_001, 116_000, 100_001, 100_000))
    monkeypatch.setattr("corva.sweeps.prompt_tokens", lambda messages: next(estimates))
    with ledger(tmp_path, COST) as writer:
        provider = Provider(writer, (116_000, 20_000, 100_000), (100_000, 108_000, 0))
        meter = Meter(writer, provider, COST)
        with pytest.raises(BudgetExhausted, match="cost"):
            meter.generate("action", "large", MESSAGES, 128_000)
        meter.generate("action", "first", MESSAGES, 128_000)
        assert sweep_totals(writer, COST)["remaining"] == 4.24
        with pytest.raises(BudgetExhausted, match="cost"):
            meter.generate("worker", "large-retry", MESSAGES, 108_000)
        meter.generate("worker", "retry", MESSAGES, 108_000)
        assert provider.calls == ["first", "retry"]
        assert sweep_totals(writer, COST)["spent"] == 5
        assert sweep_totals(writer, COST)["remaining"] == 0


def test_native_generation_limit_does_not_invent_cache_hits(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    with ledger(tmp_path, GENERATED) as writer:
        provider = Provider(writer, (30, 64_000, None))
        meter = Meter(writer, provider, GENERATED)
        meter.generate("worker", "first", MESSAGES, 64_000)
        with pytest.raises(BudgetExhausted):
            meter.generate("action", "retry", MESSAGES, 1)
        totals = sweep_totals(writer, GENERATED)
        assert totals["spent"] == 64_000 and totals["remaining"] == 0
        assert totals["cached_input_tokens"] is None and totals["simulated_cost_usd"] is None
        assert provider.calls == ["first"]


@pytest.mark.parametrize("usage", [(10, 2, None), (10, 2, 11), (10, 2, True), (21, 2, 0), (10, 6, 0)])
def test_unusable_or_excess_usage_persisted_then_blocked(monkeypatch, tmp_path, usage):
    monkeypatch.setattr("corva.sweeps.prompt_tokens", lambda messages: 20)
    with ledger(tmp_path, COST) as writer:
        provider = Provider(writer, usage)
        meter = Meter(writer, provider, COST)
        with pytest.raises(AuditIncomplete):
            meter.generate("action", "first", MESSAGES, 5)
        assert writer.spent == [0, usage[1]]
        assert writer.operation("first")["receipt"]["protocol_error"]
        with pytest.raises(AuditIncomplete):
            sweep_totals(writer, COST)
        with pytest.raises(AuditIncomplete):
            meter.generate("action", "retry", MESSAGES, 5)
        assert provider.calls == ["first"]


def test_unknown_operation_prevents_paid_retry(tmp_path):
    with ledger(tmp_path, COST) as writer:
        writer.begin_operation("interrupted", "worker", {"messages": MESSAGES, "limit": 2})
        writer.mark_unknown("interrupted", "transport failure")
        provider = Provider(writer)
        with pytest.raises(AuditIncomplete):
            Meter(writer, provider, COST).generate("worker", "retry", MESSAGES, 2)
        assert provider.calls == []


def test_recovered_receipt_rechecked_before_any_new_request(tmp_path):
    # A recovered provider response can carry valid counts for Writer's
    # generation ledger but still violate the original input reservation.
    with ledger(tmp_path, INPUT) as writer:
        writer.begin_operation("interrupted", "worker", {
            "messages": MESSAGES, "limit": 2,
            "sweep_reservation": {"sweep": INPUT, "prompt_tokens": 30},
        })
        writer.spool_receipt("interrupted", {
            "cost": [0, 2], "input_tokens": 31, "output_tokens": 2,
            "usage": {"prompt_tokens": 31, "completion_tokens": 2}, "output_text": "reply",
        })
    with ledger(tmp_path, INPUT) as writer:
        assert writer.spent == [0, 2]
        provider = Provider(writer)
        meter = Meter(writer, provider, INPUT)
        with pytest.raises(AuditIncomplete, match="prompt allowance"):
            meter.generate("worker", "interrupted", MESSAGES, 2)
        with pytest.raises(AuditIncomplete, match="prompt allowance"):
            meter.generate("worker", "retry", MESSAGES, 2)
        assert provider.calls == []
