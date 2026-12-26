"""Reserve input tokens, generated tokens or cost for budgeted runs.

Input and cost reservations use o200k_base with a framing allowance. The
provider receipt determines the final charge. A reservation overrun blocks
further dispatch. Cost sweeps use exact retrieval and reserve the full input
amount before accounting for cache hits.
"""
from __future__ import annotations

import json

from .usage import AuditIncomplete, BudgetExhausted


CAPS = {
    "generated": (64_000, 128_000, 256_000),
    "input": (80_000, 160_000, 320_000),
    "cost": (5, 10, 20),
}
# Integer microdollars keep comparisons exact at the boundary.
USD = 1_000_000
INPUT_RATE = 10
OUTPUT_RATE = 30


def validate_sweep(sweep, budget, run_timeout_seconds):
    """Return a copy of a matched sweep setting, or None for ordinary runs."""
    if sweep is None:
        return None
    if not isinstance(sweep, dict) or set(sweep) != {"axis", "limit"}:
        raise ValueError("A sweep requires exactly axis and limit")
    axis, limit = sweep["axis"], sweep["limit"]
    if not isinstance(axis, str) or axis not in CAPS or type(limit) is not int or limit not in CAPS[axis]:
        raise ValueError(f"Unsupported sweep axis or limit. Allowed caps are {CAPS}")
    expected = [500, limit if axis == "generated" else 128_000]
    if (not isinstance(budget, (list, tuple)) or list(budget) != expected
            or any(type(x) is not int for x in budget) or run_timeout_seconds != 172_800):
        raise ValueError(f"A {axis} sweep requires budget {expected} and a 172800-second run limit")
    return dict(sweep)


def prompt_tokens(messages):
    """Count all text, including retrieved context and tool results, plus framing."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("A sweep requires a nonempty list of chat messages")
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or not isinstance(message["content"], str)):
            raise ValueError("Only plain role/content chat messages have a sweep reservation rule")
    try:
        import tiktoken
        encoding = tiktoken.get_encoding("o200k_base")
    except Exception as exc:
        raise RuntimeError("Input and cost sweeps require tiktoken with o200k_base available") from exc
    # Treat literal special-token strings in model-generated text as ordinary text.
    return 16 + sum(8 + len(encoding.encode_ordinary(m["role"]))
                    + len(encoding.encode_ordinary(m["content"])) for m in messages)


def _tokens(value, name):
    if type(value) is not int or value < 0:
        raise AuditIncomplete(f"Missing or invalid sweep usage for {name}")
    return value


def recorded_usage(request, receipt, sweep):
    """Verify provider counters against the original request and the Writer debit."""
    usage = receipt.get("usage")
    if not isinstance(usage, dict):
        raise AuditIncomplete("Missing sweep usage receipt")
    prompt = _tokens(usage.get("prompt_tokens"), "prompt_tokens")
    output = _tokens(usage.get("completion_tokens"), "completion_tokens")
    if (_tokens(receipt.get("input_tokens"), "input_tokens") != prompt
            or _tokens(receipt.get("output_tokens"), "output_tokens") != output
            or receipt.get("cost") != [0, output]):
        raise AuditIncomplete("Sweep usage differs from the recorded generation debit")
    if "total_tokens" in usage and _tokens(usage["total_tokens"], "total_tokens") != prompt + output:
        raise AuditIncomplete("Inconsistent provider total_tokens")
    if output > _tokens(request.get("limit"), "output allocation"):
        raise AuditIncomplete("Provider exceeded the reserved generation allocation")
    if sweep["axis"] != "generated":
        reservation = request.get("sweep_reservation")
        if not isinstance(reservation, dict) or reservation.get("sweep") != sweep:
            raise AuditIncomplete("Missing or incompatible sweep reservation")
        if prompt > _tokens(reservation.get("prompt_tokens"), "prompt reservation"):
            raise AuditIncomplete("Provider exceeded the reserved prompt allowance")
    details = usage.get("prompt_tokens_details")
    cached = None
    if details is not None:
        if not isinstance(details, dict):
            raise AuditIncomplete("Invalid prompt_tokens_details")
        if "cached_tokens" in details:
            cached = _tokens(details["cached_tokens"], "cached_tokens")
            if cached > prompt:
                raise AuditIncomplete("Cached input exceeds total prompt tokens")
    if sweep["axis"] == "cost" and cached is None:
        raise AuditIncomplete("Cost sweeps require explicit cached_tokens, including zero")
    return prompt, cached, output


def _usage_totals(writer, sweep):
    """Count completed operations exactly once, including retries under new IDs."""
    writer.assert_reconciled()
    inputs = outputs = cached = 0
    operations = writer.db.execute(
        "SELECT request, receipt FROM operations WHERE run_id=? ORDER BY rowid",
        (writer.run_id,),
    )
    for raw_request, raw_receipt in operations:
        request, receipt = json.loads(raw_request), json.loads(raw_receipt)
        if not isinstance(receipt, dict) or receipt.get("protocol_error"):
            raise AuditIncomplete("Invalid or unreconciled sweep receipt")
        if "messages" not in request:
            if receipt.get("cost") != [1, 0]:
                raise AuditIncomplete("Unknown non-generation debit in sweep")
            continue
        prompt, cache_hits, output = recorded_usage(request, receipt, sweep)
        inputs += prompt
        outputs += output
        cached = None if cached is None or cache_hits is None else cached + cache_hits
    if outputs != writer.spent[1]:
        raise AuditIncomplete("Sweep generated tokens differ from the Writer ledger")
    cost = None if cached is None else (inputs - cached) * INPUT_RATE + outputs * OUTPUT_RATE
    spent = {"generated": outputs, "input": inputs, "cost": cost}[sweep["axis"]]
    cap = sweep["limit"] * (USD if sweep["axis"] == "cost" else 1)
    if spent > cap:
        raise AuditIncomplete("Recorded usage exceeds the sweep cap")
    return inputs, cached, outputs, cost, spent, cap - spent


def sweep_totals(writer, sweep):
    """Report measured spend. Unknown cache usage leaves simulated cost unknown."""
    if sweep is None:
        return None
    inputs, cached, outputs, cost, spent, remaining = _usage_totals(writer, sweep)
    if sweep["axis"] == "cost":
        spent, remaining = spent / USD, remaining / USD
    return {
        **sweep, "input_tokens": inputs, "cached_input_tokens": cached,
        "generated_tokens": outputs, "simulated_cost_usd": None if cost is None else cost / USD,
        "spent": spent, "remaining": remaining,
    }


def reserve_sweep(writer, sweep, request):
    """Add a preflight reservation to the request before Writer persists it.

    A single Writer permits only one pending operation. The request limit
    already reserves generated tokens, including on generated-only sweeps.
    Actual usage replaces the reservation once the receipt is reconciled.
    """
    remaining = _usage_totals(writer, sweep)[-1]
    output = request["limit"]
    if sweep["axis"] == "generated":
        required = output
    else:
        prompt = prompt_tokens(request["messages"])
        request["sweep_reservation"] = {"sweep": dict(sweep), "prompt_tokens": prompt}
        required = prompt if sweep["axis"] == "input" else prompt * INPUT_RATE + output * OUTPUT_RATE
    if required > remaining:
        raise BudgetExhausted(f"Insufficient {sweep['axis']} sweep budget for the full request")
