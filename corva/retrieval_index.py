"""Prepare frozen semantic-control embeddings with actual HTTP receipts.

Example (makes paid API requests only when explicitly run with credentials)::

    python -m corva.retrieval_index --bank bank.json --queries queries.json \
        --out retrieval-index.json

``queries.json`` is a list of {"role": "evidence"|"action", "keys": {...}}
or {"text": "explicit query text"}. Default queries use canonical JSON.
Runtime lookup uses only the frozen index.

A journal is fsynced before and after each one-attempt request. ``--resume``
reuses recorded responses and refuses an unsettled request (unknown usage).
Preparation tokens/time are separate from controller-generation accounting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
from urllib.parse import urlparse
import uuid

from .contracts import ValidationError, canonical_json, digest
from .retrieval import (DEFAULT_EMBEDDING_DIMENSIONS, DEFAULT_EMBEDDING_MODEL,
                        INDEX_FORMAT, bank_records, embedding_document,
                        query_document, retrieve_context, validate_index, validate_retrieval_config)
from .usage import AuditIncomplete


def _text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingProvider:
    """OpenAI-compatible /embeddings, no retries and no credentials in receipts.

    Official request fields and usage schema:
    https://developers.openai.com/api/reference/resources/embeddings/methods/create
    The default encoder produces 3,072 dimensions. A local endpoint requires an
    explicit option and its origin remains visible in the saved receipt.
    """

    def __init__(self, *, base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY",
                 timeout_seconds=180, local_endpoint=False, response_bytes_limit=50_000_000):
        self.base_url = base_url.rstrip("/")
        parsed = urlparse(self.base_url)
        self.local = (local_endpoint is True and parsed.scheme == "http"
                      and parsed.hostname in ("localhost", "127.0.0.1", "::1"))
        if (parsed.scheme != "https" and not self.local) or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValidationError("embedding endpoint must use HTTPS without credentials/query")
        if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 3600:
            raise ValidationError("embedding timeout must be in (0, 3600]")
        self.api_key_env, self.timeout_seconds = api_key_env, timeout_seconds
        self.response_bytes_limit = response_bytes_limit

    def embed(self, body, request_id):
        key = os.environ.get(self.api_key_env)
        if not key and not self.local:
            raise ValidationError("missing embedding API key environment variable")
        headers = {"Content-Type": "application/json", "X-Client-Request-Id": request_id}
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(self.base_url + "/embeddings",
                  data=canonical_json(body).encode("utf-8"), headers=headers, method="POST")
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                provider_id = response.headers.get("x-request-id")
                deadline = start + self.timeout_seconds
                blocks, length = [], 0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("embedding total response deadline exceeded")
                    sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
                    if sock is not None:
                        sock.settimeout(remaining)
                    block = response.read1(65536)
                    if not block:
                        break
                    length += len(block)
                    if length > self.response_bytes_limit:
                        raise ValueError("embedding response exceeds byte cap")
                    blocks.append(block)
                raw = b"".join(blocks)
        except (OSError, ValueError) as exc:
            raise AuditIncomplete(f"embedding receipt unavailable ({type(exc).__name__}); do not retry without reconciliation") from exc
        try:
            text = raw.decode("utf-8")
            payload = json.loads(text)
            usage = payload.get("usage") if type(payload) is dict else None
        except (ValueError, UnicodeError):
            # Preserve malformed response bytes rather than call them zero cost.
            text, usage = raw.decode("utf-8", errors="replace"), None
        return {"request_id": request_id, "provider_request_id": provider_id,
                "origin": "local_http" if self.local else "remote_http",
                "endpoint": self.base_url + "/embeddings", "request_body": body,
                "request_hash": digest(body), "response_hash": _text_hash(text),
                "raw_response_utf8": text, "usage": usage,
                "elapsed_seconds": time.monotonic()-start}


def _append_journal(path, row):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _journal(path, identity, resume):
    completed = {}
    if path.exists():
        if not resume:
            raise ValidationError("preparation journal already exists; use --resume only for the same inputs")
        try:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        except (ValueError, OSError) as exc:
            raise AuditIncomplete("embedding journal is incomplete; reconcile it before further requests") from exc
        if not rows or rows[0] != {"kind": "header", "identity": identity}:
            raise ValidationError("embedding journal inputs/model/configuration changed")
        pending = {}
        for row in rows[1:]:
            request_id = row.get("request_id")
            if row.get("kind") == "intent" and request_id not in pending:
                pending[request_id] = row["request_hash"]
            elif row.get("kind") == "response" and request_id in pending:
                receipt = row["receipt"]
                request_hash = pending.pop(request_id)
                if receipt.get("request_id") != request_id or receipt.get("request_hash") != request_hash:
                    raise ValidationError("embedding journal request identity mismatch")
                completed[request_hash] = receipt
            else:
                raise ValidationError("invalid embedding journal order")
        if pending:
            raise AuditIncomplete("unsettled embedding request; usage is unknown, automatic retry is disabled")
    else:
        if resume:
            raise ValidationError("cannot resume a missing embedding journal")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Create exclusively: two preparations must not charge the same journal.
        with path.open("x", encoding="utf-8") as handle:
            handle.write(canonical_json({"kind": "header", "identity": identity}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    return completed


def prepare_index(bank, queries, provider, *, model=DEFAULT_EMBEDDING_MODEL,
                  dimensions=DEFAULT_EMBEDDING_DIMENSIONS, batch_size=32,
                  input_byte_limit=8192, journal_path=None, resume=False):
    """Prepare under an exclusive journal lock; concurrent callers cannot charge twice."""
    import fcntl
    options = dict(model=model, dimensions=dimensions, batch_size=batch_size,
                   input_byte_limit=input_byte_limit, journal_path=journal_path, resume=resume)
    if journal_path is None:
        return _prepare_index(bank, queries, provider, **options)
    lock = Path(str(journal_path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValidationError("embedding preparation journal is already in use") from exc
        try:
            return _prepare_index(bank, queries, provider, **options)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _prepare_index(bank, queries, provider, *, model=DEFAULT_EMBEDDING_MODEL,
                   dimensions=DEFAULT_EMBEDDING_DIMENSIONS, batch_size=32,
                   input_byte_limit=8192, journal_path=None, resume=False):
    """Build a new index; every vector comes from a saved provider response.

    The input size limit applies to bytes before tokenization.
    No document truncation is performed. All input text and observed usage are
    retained. Provide journal_path for paid requests and safe interrupted reuse.
    """
    validate_retrieval_config({"model": model, "dimensions": dimensions})
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValidationError("embedding batch_size must be between 1 and 32")
    if type(input_byte_limit) is not int or not 1 <= input_byte_limit <= 8192:
        raise ValidationError("conservative embedding input byte limit must be between 1 and 8192")
    if type(queries) is not list:
        raise ValidationError("queries must be a list")
    records = bank_records(bank)
    entries, query_rows = [], []
    for record in sorted(records, key=lambda r: r["episode_id"]):
        episode_id = record["episode_id"]
        for role in ("evidence", "action"):
            text = embedding_document(role, record)
            entries.append({"role": role, "episode_id": episode_id,
                            "record_sha256": digest(record), "text": text, "text_sha256": _text_hash(text)})
    query_texts = set()
    for query in queries:
        if type(query) is not dict:
            raise ValidationError("query specification must be an object")
        if "text" in query and set(query) <= {"text", "role", "keys"}:
            if "role" in query and query["role"] not in ("evidence", "action"):
                raise ValidationError("semantic query role must be Evidence/Action")
            text = query["text"]
        elif set(query) <= {"role", "keys"} and "role" in query:
            text = query_document(query["role"], query.get("keys"))
        else:
            raise ValidationError("query specification requires role/keys or explicit text")
        if type(text) is not str or not text:
            raise ValidationError("embedding query must be nonempty text")
        if text not in query_texts:
            query_rows.append({"text": text, "text_sha256": _text_hash(text)})
            query_texts.add(text)
    items = entries + sorted(query_rows, key=lambda r: r["text_sha256"])
    # Deduplicate identical documents within this preparation, preserving links.
    texts = list(dict.fromkeys(row["text"] for row in items))
    if any(len(text.encode("utf-8")) > input_byte_limit for text in texts):
        raise ValidationError("embedding document exceeds declared byte admission; no text was truncated")
    identity = {"model": model, "dimensions": dimensions, "texts_sha256": digest(texts),
                "entries_sha256": digest(entries), "batch_size": batch_size, "input_byte_limit": input_byte_limit}
    path = Path(journal_path) if journal_path is not None else None
    if path is None and isinstance(provider, EmbeddingProvider):
        raise ValidationError("HTTP embedding preparation requires a durable journal")
    if isinstance(provider, EmbeddingProvider) and not provider.local and not os.environ.get(provider.api_key_env):
        raise ValidationError("missing embedding API key environment variable")
    completed = _journal(path, identity, resume) if path else {}
    receipts, embeddings = [], {}
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset:offset+batch_size]
        body = {"model": model, "input": batch, "dimensions": dimensions, "encoding_format": "float"}
        body_hash = digest(body)
        if body_hash in completed:
            receipt = completed[body_hash]
            request_id = receipt["request_id"]
        else:
            request_id = "corva-embedding-" + str(uuid.uuid4())
            if path:
                _append_journal(path, {"kind": "intent", "request_id": request_id, "request_hash": body_hash})
            receipt = provider.embed(body, request_id)
            if path:
                _append_journal(path, {"kind": "response", "request_id": request_id, "receipt": receipt})
        # Validate only after saving reconciled or malformed raw responses.
        if (type(receipt) is not dict or receipt.get("request_id") != request_id
                or receipt.get("request_hash") != body_hash):
            raise ValidationError("embedding receipt differs from dispatched request")
        validate_index({"format": INDEX_FORMAT, "model": model, "dimensions": dimensions,
                        "entries": [], "queries": [], "receipts": [receipt]}, model, dimensions)
        response = json.loads(receipt["raw_response_utf8"])
        vectors = {row["index"]: row["embedding"] for row in response["data"]}
        for position, text in enumerate(batch):
            embeddings[text] = {"embedding": vectors[position], "request_id": receipt["request_id"], "response_index": position}
        receipts.append(receipt)
    for row in items:
        row.update(embeddings[row["text"]])
    index = {"format": INDEX_FORMAT, "model": model, "dimensions": dimensions,
             "provenance": "provider_response_journal",
             "query_serialization": "canonical_role_keys_v1_or_explicit_text",
             "entries": entries, "queries": sorted(query_rows, key=lambda r: r["text_sha256"]),
             "receipts": receipts, "preparation": {
                 "input_tokens": sum(r["usage"]["prompt_tokens"] for r in receipts),
                 "elapsed_seconds": sum(r["elapsed_seconds"] for r in receipts),
                 "input_byte_limit": input_byte_limit, "batch_size": batch_size}}
    return validate_index(index, model, dimensions)


def load_index(path, *, expected_sha256=None, model=DEFAULT_EMBEDDING_MODEL,
               dimensions=DEFAULT_EMBEDDING_DIMENSIONS):
    index = json.loads(Path(path).read_text())
    if expected_sha256 is not None and digest(index) != expected_sha256:
        raise ValidationError("frozen embedding index hash changed")
    return validate_index(index, model, dimensions)


def replay_main(argv=None):
    """Frozen-bank retrieval replay; does not execute or score a visual task."""
    parser = argparse.ArgumentParser(description=replay_main.__doc__)
    parser.add_argument("--bank", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", "--output", dest="out", required=True)
    parser.add_argument("--mode", choices=("exact", "semantic", "hybrid", "all"), default="all")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--dimensions", type=int, default=DEFAULT_EMBEDDING_DIMENSIONS)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--min-cosine", type=float, default=.75)
    parser.add_argument("--max-bytes", type=int)
    parser.add_argument("--role-token-limit", type=int, default=4000)
    args = parser.parse_args(argv)
    output = Path(args.out)
    if output.exists():
        parser.error("replay output already exists")
    bank = json.loads(Path(args.bank).read_text())
    manifest = json.loads(Path(args.manifest).read_text())
    manifest = manifest.get("manifest", manifest)
    queries = json.loads(Path(args.queries).read_text())
    index = load_index(args.index, model=args.model, dimensions=args.dimensions)
    if type(queries) is not list:
        raise ValidationError("replay queries must be a list")
    modes = ("exact", "semantic", "hybrid") if args.mode == "all" else (args.mode,)
    runs = []
    for position, query in enumerate(queries):
        if (type(query) is not dict or query.get("role") not in ("evidence", "action")
                or set(query) - {"role", "keys", "text"}):
            raise ValidationError("replay query requires Evidence/Action role, optional keys and text")
        for mode in modes:
            result = retrieve_context(query["role"], bank, manifest, query.get("keys"), mode=mode,
                     index=index, query_text=query.get("text"), model=args.model, dimensions=args.dimensions,
                     top_k=args.top_k, min_cosine=args.min_cosine, max_bytes=args.max_bytes)
            from .retrieval import attach_profiles, limit_role_context
            if query["role"] == "action":
                attach_profiles(result, bank)
            limit_role_context(result, token_limit=args.role_token_limit)
            runs.append({"query_index": position, "query": query, **result})
    payload = {"kind": "frozen_bank_context_retrieval_replay", "bank_sha256": digest(bank),
               "manifest_sha256": digest(manifest), "index_sha256": digest(index),
               "scope": "Replay of context selection on a frozen episode bank",
               "budget_policy": "complete exact compatible execution records, unchanged by context mode",
               "preparation": index.get("preparation"), "runs": runs}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(canonical_json(payload) + "\n")
    print(canonical_json({"output": str(output), "queries": len(queries), "modes": list(modes), "sha256": digest(payload)}))


def main(argv=None):
    from .retrieval import control_queries
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["queries"]:
        parser = argparse.ArgumentParser(description="Save role queries without model calls")
        parser.add_argument("--config", required=True)
        parser.add_argument("--out", required=True)
        args = parser.parse_args(argv[1:])
        queries = control_queries(json.loads(Path(args.config).read_text())["manifest"])
        with Path(args.out).open("x") as out:
            json.dump(queries, out, indent=2)
        return
    if argv and argv[0] == "replay":
        return replay_main(argv[1:])
    if argv and argv[0] == "prepare":
        argv = argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--journal")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--dimensions", type=int, default=DEFAULT_EMBEDDING_DIMENSIONS)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--local-endpoint", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    output = Path(args.out)
    if output.exists():
        parser.error("output already exists; frozen indices are not overwritten")
    provider = EmbeddingProvider(base_url=args.base_url, api_key_env=args.api_key_env, local_endpoint=args.local_endpoint)
    index = prepare_index(json.loads(Path(args.bank).read_text()), json.loads(Path(args.queries).read_text()),
                          provider, model=args.model, dimensions=args.dimensions, batch_size=args.batch_size,
                          journal_path=args.journal or str(output) + ".journal.jsonl", resume=args.resume)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(canonical_json(index) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(canonical_json({"index": str(output), "sha256": digest(index), **index["preparation"]}))


if __name__ == "__main__":
    main()
