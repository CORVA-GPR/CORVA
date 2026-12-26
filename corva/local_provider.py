"""Run an MLX instruction model locally, retaining original text and usage receipts."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import threading
import time

from .usage import AuditIncomplete, BudgetExhausted, Generation, json_bytes, sha256


def _file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            value.update(block)
    return value.hexdigest()


def model_snapshot(path):
    """Portable immutable model-file list and digest, without importing MLX."""
    path = Path(path)
    files = sorted(file for file in path.iterdir()
                   if file.is_file() and file.suffix in {".json", ".safetensors", ".txt"}
                   and not file.name.endswith(".source.json") and file.name != "model_source.json")
    before = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    records = [{"file": p.name, "bytes": p.stat().st_size, "sha256": _file_hash(p)} for p in files]
    if before != [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]:
        raise ValueError("Local model files changed during snapshot")
    return {"files": records, "sha256": sha256(records)}


def _validate_request(messages, max_output_tokens):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Generation requires a nonempty message sequence")
    if any(not isinstance(row, dict) or set(row) != {"role", "content"}
           or row["role"] not in {"system", "user", "assistant"}
           or not isinstance(row["content"], str) for row in messages):
        raise ValueError("Local messages require role and string content only")
    if type(max_output_tokens) is not int or max_output_tokens <= 0:
        raise BudgetExhausted("No generation allocation remains")


def _complete_json(text):
    """Recognize a whole emitted object/array; never trim or repair the output."""
    def reject_constant(value):
        raise ValueError("Non-finite JSON constant")
    try:
        return isinstance(json.loads(text,parse_constant=reject_constant),(dict,list))
    except (json.JSONDecodeError,ValueError):
        return False


class LocalProvider:
    """Generation-compatible MLX backend using exact sampled-token receipts.

    A full prompt is admitted by its actual tokenizer length; it is never
    truncated. The output limit includes EOS if emitted. Deadlines are checked
    between native MLX steps, not a hard operating-system cancellation boundary.
    """
    def __init__(self, config):
        self.config = dict(config)
        path = Path(config.get("model_path", ""))
        if not config.get("model_path") or not path.is_dir() or not (path / "config.json").is_file():
            raise ValueError("LocalProvider requires an existing local model directory")
        self.model = config.get("model", "mlx-community/Qwen2.5-3B-Instruct-4bit")
        self.config.setdefault("context_window", 32768)
        self.config.setdefault("temperature", 0.0)
        self.config.setdefault("top_p", 1.0)
        self.config.setdefault("seed", 0)
        self.config.setdefault("timeout_seconds", 180)
        self.config.setdefault("stop_after_json", False)
        if type(self.config["stop_after_json"]) is not bool:
            raise ValueError("stop_after_json must be Boolean")
        import mlx.core as mx
        from mlx_lm import load
        self.mx = mx
        snapshot = model_snapshot(path)
        self.model_files = snapshot["files"]
        self.model_snapshot_hash = snapshot["sha256"]
        if config.get("model_snapshot_hash") not in (None, self.model_snapshot_hash):
            raise ValueError("Local model differs from the frozen model_snapshot_hash")
        self.config["model_snapshot_hash"] = self.model_snapshot_hash
        if not any(row["file"].endswith(".safetensors") for row in self.model_files):
            raise ValueError("Local model checkpoint is absent")
        before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in path.iterdir() if p.is_file()}
        started = time.monotonic()
        self._model, self.tokenizer = load(str(path.resolve()),
            tokenizer_config={"trust_remote_code": False, "local_files_only": True})
        if before != {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in path.iterdir() if p.is_file()}:
            raise ValueError("Local model files changed while loading")
        self.load_seconds = time.monotonic() - started
        self.device = str(mx.default_device())
        self.versions = {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "transformers")}
        self._lock = threading.Lock()

    def generate(self, messages, max_output_tokens, request_id, role):
        _validate_request(messages, max_output_tokens)
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        with self._lock:
            started = time.monotonic()
            prompt_tokens = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if len(prompt_tokens) + max_output_tokens > self.config["context_window"]:
                raise BudgetExhausted("Full tokenized local context does not fit; no truncation")
            if self.config["timeout_seconds"] <= 0:
                raise BudgetExhausted("No local generation wall-time allowance remains")
            deadline = started + self.config["timeout_seconds"]
            self.mx.random.seed(self.config["seed"])
            sampler = make_sampler(temp=self.config["temperature"], top_p=self.config["top_p"])
            parts, token_ids, last = [], [], None
            finish_reason = None

            def progress(done, total):
                if time.monotonic() > deadline:
                    raise AuditIncomplete(f"{role}: local prefill deadline; no complete generation receipt")

            iterator = stream_generate(self._model, self.tokenizer, prompt=prompt_tokens,
                                       max_tokens=max_output_tokens, sampler=sampler,
                                       prompt_progress_callback=progress)
            try:
                for response in iterator:
                    token_ids.append(int(response.token))
                    parts.append(response.text)
                    last = response
                    if response.generation_tokens != len(token_ids) or len(token_ids) > max_output_tokens:
                        raise AuditIncomplete("MLX emitted an inconsistent generation token count")
                    if response.finish_reason is not None:
                        finish_reason = response.finish_reason
                    if self.config["stop_after_json"] and _complete_json("".join(parts)):
                        finish_reason = "structured_json"
                        break
                    if time.monotonic() > deadline and finish_reason is None:
                        finish_reason = "timeout"
                        break
            finally:
                iterator.close()
            if last is None or int(last.prompt_tokens) != len(prompt_tokens):
                raise AuditIncomplete("MLX did not produce a consistent prompt-token receipt")
            text = "".join(parts)
            body = {"model": self.model, "messages": messages,
                    "temperature": self.config["temperature"], "top_p": self.config["top_p"],
                    "seed": self.config["seed"], "max_completion_tokens": max_output_tokens,
                    "stop_after_json":self.config["stop_after_json"],
                    "stopping_rule":"whole_emitted_text_is_single_json_object_or_array" if self.config["stop_after_json"] else "native_eos_or_length"}
            usage = {"prompt_tokens": len(prompt_tokens), "completion_tokens": len(token_ids),
                     "total_tokens": len(prompt_tokens) + len(token_ids)}
            payload = {"text": text, "usage": usage, "finish_reason": finish_reason,
                       "generated_token_ids": token_ids}
            raw = json_bytes(payload)
            receipt = {"request_id": request_id, "role": role, "model": self.model,
                       "provider": "local-mlx", "execution_backend": "mlx", "run_origin": "local_generation",
                       "request_body": body, "request_hash": sha256(body),
                       "instruction_hash": sha256(messages[0]), "response_hash": hashlib.sha256(raw).hexdigest(),
                       "raw_response_utf8": raw.decode("utf8"), "prompt_token_ids": prompt_tokens,
                       "generated_token_ids": token_ids, "input_tokens": len(prompt_tokens),
                       "output_tokens": len(token_ids), "usage": usage, "finish_reason": finish_reason,
                       "decoding": {k: body[k] for k in ("temperature", "top_p", "seed", "max_completion_tokens",
                                                        "stop_after_json","stopping_rule")},
                       "cost": [0, len(token_ids)], "elapsed_seconds": time.monotonic()-started,
                       "model_files": self.model_files, "model_load_seconds": self.load_seconds,
                       "model_snapshot_hash": self.model_snapshot_hash,
                       "device": self.device, "library_versions": self.versions,
                       "program_sha256": _file_hash(__file__), "output_postprocessing": "none",
                       "token_count_semantics": "emitted MLX tokens, including EOS; native lookahead is not output",
                       "deadline_semantics": "checked between native MLX steps"}
            return Generation(text, receipt)


def main():
    """One durable real generation, suitable for an external process supervisor."""
    import argparse
    from .resources import atomic_json
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError("Refusing to overwrite an existing generation receipt")
    request = json.loads(Path(args.request).read_text())
    required = {"config", "messages", "max_output_tokens", "request_id", "role"}
    if not isinstance(request, dict) or set(request) != required:
        raise ValueError("Local request fields do not match the generation schema")
    for name in ("request_id", "role"):
        if not isinstance(request[name], str) or not request[name]:
            raise ValueError(f"Invalid local request {name}")
    if not isinstance(request["config"], dict) or not request["config"].get("model_snapshot_hash"):
        raise ValueError("Durable local generation requires a frozen model_snapshot_hash")
    _validate_request(request["messages"], request["max_output_tokens"])
    provider = LocalProvider(request["config"])
    result = provider.generate(request["messages"], request["max_output_tokens"], request["request_id"], request["role"])
    atomic_json(output, {"text": result.text, "receipt": result.receipt, "request_sha256": sha256(request)})
    print(json.dumps({"request_id": request["request_id"], "role": request["role"],
                      "request_sha256": sha256(request), "output_tokens": result.receipt["output_tokens"]}))


if __name__ == "__main__":
    main()
