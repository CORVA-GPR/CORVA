"""Transport boundary fixtures: no paid requests are made."""
import hashlib
import json
from unittest.mock import patch
import pytest

from corva.usage import ChatProvider, AuditIncomplete, BudgetExhausted, sha256


class Response:
    def __init__(self,payload): self.raw=json.dumps(payload).encode()
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def read(self): return self.raw


def response(tokens=12):
    return {"id":"fixture-response","model":"fixture-model","system_fingerprint":"fixture",
            "choices":[{"message":{"content":"{}"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":25,"completion_tokens":tokens,"total_tokens":25+tokens,
                     "completion_tokens_details":{"reasoning_tokens":2}}}


def test_raw_request_and_usage_hashes_are_recomputable(monkeypatch):
    monkeypatch.setenv("CORVA_TEST_KEY","fixture-secret-not-a-real-key")
    provider=ChatProvider({"api_key_env":"CORVA_TEST_KEY"})
    result=response()
    with patch("urllib.request.urlopen",return_value=Response(result)) as transport:
        generated=provider.generate([{"role":"system","content":"fixture"}],20,"request","evidence")
    receipt=generated.receipt
    assert receipt["output_tokens"]==12 and receipt["cost"]==[0,12]
    assert receipt["request_hash"]==sha256(receipt["request_body"])
    assert receipt["response_hash"]==hashlib.sha256(receipt["raw_response_utf8"].encode()).hexdigest()
    assert "fixture-secret-not-a-real-key" not in json.dumps(receipt)
    assert transport.call_count==1


def test_missing_provider_usage_is_never_zero(monkeypatch):
    monkeypatch.setenv("CORVA_TEST_KEY","fixture")
    provider=ChatProvider({"api_key_env":"CORVA_TEST_KEY"})
    data=response(); del data["usage"]["completion_tokens"]
    with patch("urllib.request.urlopen",return_value=Response(data)):
        with pytest.raises(AuditIncomplete): provider.generate([{"role":"system","content":"fixture"}],20,"r","action")


def test_known_overrun_returns_receipt_for_writer(monkeypatch):
    monkeypatch.setenv("CORVA_TEST_KEY","fixture")
    provider=ChatProvider({"api_key_env":"CORVA_TEST_KEY"})
    with patch("urllib.request.urlopen",return_value=Response(response(25))):
        generated=provider.generate([{"role":"system","content":"fixture"}],20,"r","worker")
    assert generated.receipt["cost"]==[0,25]
    assert generated.receipt["protocol_error"]


def test_context_failure_never_sends_request():
    provider=ChatProvider({"context_window":10})
    with patch("urllib.request.urlopen") as transport:
        with pytest.raises(BudgetExhausted): provider.generate([{"role":"system","content":"fixture"}],20,"r","evidence")
    transport.assert_not_called()
