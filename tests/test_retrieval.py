"""Analytical vector/HTTP fixtures, not actual embedding or visual-task runs."""
import copy
import hashlib
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from corva.contracts import ValidationError, canonical_json, digest
from corva.retrieval import (COMPATIBILITY_KEYS, exact_retrieve, retrieve_context,
                            validate_index, validate_retrieval_config)
from corva.retrieval_index import (EmbeddingProvider, load_index, main, prepare_index)
from corva.usage import AuditIncomplete

MODEL = "explicit-unit-test-fixture"
MANIFEST = {key: key + "-v1" for key in COMPATIBILITY_KEYS}
QUERIES = [{"role": role, "keys": {"gaps": ["target"]}} for role in ("evidence", "action")]


def record(ident, vector, gap="other"):
    return {**MANIFEST, "episode_id": ident,
            "retrieval_keys": {role: {"gaps": [gap]} for role in ("evidence", "action")},
            "views": {role: {"test_vector": vector} for role in ("evidence", "action")}}


class AnalyticalFixtureEncoder:
    """Use deterministic vectors to test ranking and ties."""
    def __init__(self):
        self.calls = 0

    def embed(self, body, request_id):
        self.calls += 1
        data = []
        for i, text in enumerate(body["input"]):
            document = json.loads(text)
            vector = document.get("view", {}).get("test_vector", [1., 0.])
            data.append({"index": i, "object": "embedding", "embedding": vector})
        payload = {"model": body["model"], "data": data, "usage": {"prompt_tokens": 17, "total_tokens": 17}}
        raw = canonical_json(payload)
        return {"request_id": request_id, "origin": "analytical_test_fixture", "request_body": body,
                "request_hash": digest(body), "raw_response_utf8": raw,
                "response_hash": hashlib.sha256(raw.encode()).hexdigest(), "usage": payload["usage"],
                "elapsed_seconds": 0.01}


def index_for(bank, queries=QUERIES):
    return prepare_index(bank, queries, AnalyticalFixtureEncoder(), model=MODEL, dimensions=2)


def retrieve(bank, index, **kwargs):
    return retrieve_context("evidence", bank, MANIFEST, {"gaps": ["target"]}, index=index,
                            mode=kwargs.pop("mode", "semantic"), model=MODEL, dimensions=2, **kwargs)


def test_compatible_pool_cosine_cutoff_topk_and_id_ties():
    bank = [record("z", [1, 0]), record("a", [1, 0]), record("threshold", [3, math.sqrt(7)]),
            record("below", [0, 1]), record("wrong-version", [1, 0])]
    bank[-1]["executor_version"] = "incompatible"
    idx = index_for(bank[:-1])  # incompatible records need no embeddings
    result = retrieve(bank, idx, top_k=3)
    assert result["receipt"]["returned_ids"] == ["a", "z", "threshold"]
    assert result["receipt"]["scores"]["threshold"] == pytest.approx(.75)
    assert result["receipt"]["embedding_input_tokens"] == 0
    assert result["receipt"]["preparation_input_tokens"] == 17
    assert retrieve(bank, idx, top_k=1)["receipt"]["returned_ids"] == ["a"]


def test_exact_and_hybrid_preserve_all_exact_matches_and_budget_full_pool():
    bank = [record(f"e{i:02}", [0, 1], "target") for i in range(10)] + [record("semantic", [1, 0])]
    idx = index_for(bank)
    assert len(exact_retrieve("evidence", bank, MANIFEST, {"gaps": ["target"]})) == 10
    result = retrieve(bank, idx, mode="hybrid", top_k=8)
    assert len(result["records"]) == 10  # all exact survive even above top-K and below cosine cutoff
    assert result["receipt"]["returned_ids"] == [f"e{i:02}" for i in range(10)]
    budget = retrieve_context("budget", bank, MANIFEST, mode="semantic", index=None, max_bytes=0)
    assert budget["receipt"]["mode"] == "exact"
    assert len(budget["records"]) == 11
    result["records"][0]["view"]["test_vector"][0] = 999
    assert bank[0]["views"]["evidence"]["test_vector"] == [0, 1]


def test_hybrid_orders_exact_first_then_semantic_without_duplicates():
    bank = [record("exact", [0, 1], "target"), record("strong", [1, 0]), record("weak", [.8, .6])]
    result = retrieve(bank, index_for(bank), mode="hybrid", top_k=2)
    assert result["receipt"]["returned_ids"] == ["exact", "strong"]
    assert result["receipt"]["exact_ids"] == ["exact"]


def test_full_context_overflow_is_failure_never_truncation():
    bank = [record("a", [1, 0], "target")]
    for mode in ("exact", "semantic", "hybrid"):
        with pytest.raises(ValidationError, match="overflow"):
            retrieve(bank, index_for(bank), mode=mode, max_bytes=1)


def test_changed_record_missing_query_or_new_episode_fail_closed():
    bank = [record("a", [1, 0])]
    idx = index_for(bank)
    changed = copy.deepcopy(bank)
    changed[0]["not_embedded_metadata"] = "record changed"
    with pytest.raises(ValidationError, match="hash mismatch"):
        retrieve(changed, idx)
    with pytest.raises(ValidationError, match="episode missing"):
        retrieve(bank + [record("new", [1, 0])], idx)
    with pytest.raises(ValidationError, match="query missing"):
        retrieve(bank, idx, query_text="uncached query")
    with pytest.raises(ValidationError, match="conflicting"):
        retrieve(bank + [record("a", [0, 1])], idx)


@pytest.mark.parametrize("change, message", [
    (lambda x: x.update(model="wrong"), "model/dimensions"),
    (lambda x: x.update(dimensions=3), "model/dimensions"),
    (lambda x: x["entries"][0].update(text="changed"), "text hash"),
    (lambda x: x["entries"][0].update(embedding=[0, 1]), "saved request/response"),
    (lambda x: x["receipts"][0].update(response_hash="wrong"), "response hash"),
    (lambda x: x["receipts"][0]["usage"].update(prompt_tokens=999), "usage mismatch"),
    (lambda x: x["queries"].append(copy.deepcopy(x["queries"][0])), "duplicate frozen query"),
])
def test_frozen_index_binding(change, message):
    idx = index_for([record("a", [1, 0])])
    change(idx)
    with pytest.raises(ValidationError, match=message):
        validate_index(idx, MODEL, 2)


@pytest.mark.parametrize("vector", [[0, 0], [1], [True, 0], [math.inf, 0], [math.nan, 1]])
def test_bad_vectors_rejected(vector):
    with pytest.raises(ValidationError):
        index_for([record("a", vector)])


def test_resume_reuses_completed_receipts_without_encoder_calls(tmp_path):
    path = tmp_path / "embeddings.jsonl"
    provider = AnalyticalFixtureEncoder()
    bank = [record("a", [1, 0])]
    idx = prepare_index(bank, QUERIES, provider, model=MODEL, dimensions=2, journal_path=path)
    calls = provider.calls
    again = prepare_index(bank, QUERIES, provider, model=MODEL, dimensions=2, journal_path=path, resume=True)
    assert again == idx and provider.calls == calls
    with pytest.raises(ValidationError, match="changed"):
        prepare_index(bank, QUERIES[:1], provider, model=MODEL, dimensions=2, journal_path=path, resume=True)


def test_unsettled_embedding_request_cannot_be_retried(tmp_path):
    class Interrupted(AnalyticalFixtureEncoder):
        def embed(self, body, request_id):
            self.calls += 1
            raise AuditIncomplete("fixture network interruption")
    provider = Interrupted()
    kwargs = dict(model=MODEL, dimensions=2, journal_path=tmp_path / "pending.jsonl")
    with pytest.raises(AuditIncomplete, match="interruption"):
        prepare_index([], QUERIES, provider, **kwargs)
    with pytest.raises(AuditIncomplete, match="unsettled"):
        prepare_index([], QUERIES, provider, resume=True, **kwargs)
    assert provider.calls == 1


def test_concurrent_preparation_is_rejected_before_encoder_call(tmp_path):
    import fcntl
    journal = tmp_path / "index.jsonl"
    provider = AnalyticalFixtureEncoder()
    with (tmp_path / "index.jsonl.lock").open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(ValidationError, match="already in use"):
                prepare_index([], QUERIES, provider, model=MODEL, dimensions=2, journal_path=journal)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    assert provider.calls == 0


def test_index_load_hash_and_replay_cli(tmp_path):
    bank = [record("a", [1, 0], "target"), record("b", [.8, .6])]
    idx = index_for(bank)
    for name, value in (("bank", bank), ("manifest", MANIFEST), ("queries", QUERIES), ("index", idx)):
        (tmp_path / f"{name}.json").write_text(canonical_json(value))
    assert load_index(tmp_path / "index.json", expected_sha256=digest(idx), model=MODEL, dimensions=2) == idx
    with pytest.raises(ValidationError, match="hash changed"):
        load_index(tmp_path / "index.json", expected_sha256="bad", model=MODEL, dimensions=2)
    args = ["replay", "--model", MODEL, "--dimensions", "2"]
    for name in ("bank", "manifest", "queries", "index"):
        args += [f"--{name}", str(tmp_path / f"{name}.json")]
    out = tmp_path / "replay.json"
    main(args + ["--output", str(out)])
    payload = json.loads(out.read_text())
    assert len(payload["runs"]) == 6
    assert payload["kind"] == "frozen_bank_context_retrieval_replay"
    assert all(row["receipt"]["embedding_input_tokens"] == 0 for row in payload["runs"])


def test_actual_http_transport_records_payload_usage_request_id(tmp_path, monkeypatch):
    # A real local HTTP exchange with analytical test vectors, not a paid model.
    observed = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            observed.append((self.path, body, self.headers.get("X-Client-Request-Id")))
            receipt = AnalyticalFixtureEncoder().embed(body, "fixture-only")
            payload = receipt["raw_response_utf8"].encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("x-request-id", "local-fixture-request")
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.delenv("CORVA_EMBEDDING_TEST_KEY", raising=False)
    try:
        provider = EmbeddingProvider(base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                     local_endpoint=True, api_key_env="CORVA_EMBEDDING_TEST_KEY")
        idx = prepare_index([], QUERIES, provider, model=MODEL, dimensions=2, journal_path=tmp_path / "http.jsonl")
        assert observed[0][0] == "/v1/embeddings"
        assert observed[0][1]["encoding_format"] == "float"
        assert observed[0][2] == idx["receipts"][0]["request_id"]
        assert idx["receipts"][0]["provider_request_id"] == "local-fixture-request"
        assert idx["receipts"][0]["origin"] == "local_http"
        assert idx["preparation"]["input_tokens"] == 17
        assert "Authorization" not in canonical_json(idx)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_configuration_and_admission_fail_before_embedding():
    for bad in ({"top_k": True}, {"min_cosine": 2}, {"dimensions": 0}, {"mode": "unknown"}, {"max_tokens": 4000}):
        with pytest.raises(ValidationError):
            validate_retrieval_config(bad)
    provider = AnalyticalFixtureEncoder()
    with pytest.raises(ValidationError, match="byte admission"):
        prepare_index([], [{"text": "x"*8193}], provider, model=MODEL, dimensions=2)
    assert provider.calls == 0
    with pytest.raises(ValidationError, match="HTTPS"):
        EmbeddingProvider(base_url="http://example.com")
