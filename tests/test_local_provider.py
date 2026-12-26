"""Request guards plus opt-in REAL local-model generation tests."""
import json
import os
import pytest
from corva.local_provider import LocalProvider, _validate_request, model_snapshot, _complete_json
from corva.usage import BudgetExhausted


@pytest.mark.parametrize("messages", [[], None, [{"role":"user","content":17}],
    [{"role":"tool","content":"x"}], [{"role":"user","content":"x","labels":[1]}]])
def test_local_request_schema(messages):
    with pytest.raises(ValueError):
        _validate_request(messages, 10)


@pytest.mark.parametrize("limit", [0, -1, True, 1.2])
def test_local_request_limit(limit):
    with pytest.raises(BudgetExhausted):
        _validate_request([{"role":"user","content":"hello"}], limit)


def test_local_does_not_download_missing_model(tmp_path):
    with pytest.raises(ValueError, match="existing local"):
        LocalProvider({"model_path": str(tmp_path / "absent")})


def test_model_snapshot_binds_payload(tmp_path):
    (tmp_path/"config.json").write_text('{"model_type":"qwen2"}')
    (tmp_path/"model.safetensors").write_bytes(b"controlled hash-test bytes, not model weights")
    first=model_snapshot(tmp_path)
    (tmp_path/"model.safetensors").write_bytes(b"changed controlled hash-test bytes")
    second=model_snapshot(tmp_path)
    assert first["sha256"]!=second["sha256"]
    assert len(first["files"])==2


@pytest.mark.parametrize("text",['{}','  [1,{"a":false}]\n'])
def test_json_boundary_accepts_entire_object_or_array(text):
    assert _complete_json(text)


@pytest.mark.parametrize("text",['```json\n{}\n```','{} {}','{"x":NaN}','{"x":Infinity}','{"x":','true','1','{} trailing'])
def test_json_boundary_never_repairs_or_accepts_trailing_text(text):
    assert not _complete_json(text)


@pytest.fixture(scope="module")
def actual_provider():
    path = os.environ.get("CORVA_LOCAL_MODEL_DIR")
    if not path:
        pytest.skip("set CORVA_LOCAL_MODEL_DIR to run a real MLX checkpoint")
    return LocalProvider({"model_path": path, "temperature": 0.0, "seed": 0,
                          "model":os.environ.get("CORVA_LOCAL_MODEL_NAME","mlx-community/Qwen2.5-3B-Instruct-4bit")})


def test_actual_local_generation_receipt(actual_provider):
    messages = [{"role":"system","content":"Return only a JSON object. No explanation or markdown."},
                {"role":"user","content":"Return a JSON object with one key, ready, and boolean value true."}]
    result = actual_provider.generate(messages, 64, "real-provider-json", "evidence")
    assert result.text
    receipt = result.receipt
    assert receipt["request_body"]["messages"] == messages
    assert receipt["output_tokens"] == len(receipt["generated_token_ids"]) <= 64
    assert receipt["input_tokens"] == len(receipt["prompt_token_ids"])
    assert receipt["cost"] == [0, receipt["output_tokens"]]
    assert json.loads(receipt["raw_response_utf8"])["text"] == result.text
    assert receipt["model_files"] and receipt["execution_backend"] == "mlx"
    assert receipt["run_origin"] == "local_generation"
    assert receipt["model_snapshot_hash"]==actual_provider.config["model_snapshot_hash"]
    assert receipt["output_postprocessing"] == "none"


def test_actual_local_generation_strict_one_token(actual_provider):
    result = actual_provider.generate([{"role":"user","content":"List ten fruit names."}],
                                      1, "real-provider-one-token", "worker")
    assert result.receipt["output_tokens"] == 1
    assert result.receipt["finish_reason"] in {"length", "stop"}


def test_actual_local_context_no_truncation(actual_provider):
    old = actual_provider.config["context_window"]
    actual_provider.config["context_window"] = 2
    try:
        with pytest.raises(BudgetExhausted):
            actual_provider.generate([{"role":"user","content":"A real full prompt."}], 1, "too-big", "action")
    finally:
        actual_provider.config["context_window"] = old


def test_actual_local_rejects_changed_frozen_model(actual_provider):
    config=dict(actual_provider.config,model_snapshot_hash="0"*64)
    with pytest.raises(ValueError,match="frozen model_snapshot_hash"):
        LocalProvider(config)


def test_actual_local_json_stop_preserves_exact_generated_prefix(actual_provider):
    messages=[{"role":"system","content":"Output the requested JSON objects on separate lines. No markdown or explanations."},
              {"role":"user","content":"Print two separate JSON objects: first {\"tool\":\"run_python\"}, then {\"tool\":\"finish\"}."}]
    old=actual_provider.config["stop_after_json"]
    try:
        actual_provider.config["stop_after_json"]=False
        full=actual_provider.generate(messages,128,"actual-two-objects-full","worker")
        actual_provider.config["stop_after_json"]=True
        stopped=actual_provider.generate(messages,128,"actual-first-object-boundary","worker")
    finally:
        actual_provider.config["stop_after_json"]=old
    assert isinstance(json.loads(stopped.text),dict)
    assert full.text.startswith(stopped.text)
    n=stopped.receipt["output_tokens"]
    assert stopped.receipt["generated_token_ids"]==full.receipt["generated_token_ids"][:n]
    assert n<full.receipt["output_tokens"]
    assert stopped.receipt["finish_reason"]=="structured_json"
    assert stopped.receipt["output_postprocessing"]=="none"
    assert stopped.receipt["request_body"]["stop_after_json"] is True
    assert stopped.receipt["decoding"]["stopping_rule"]=="whole_emitted_text_is_single_json_object_or_array"
