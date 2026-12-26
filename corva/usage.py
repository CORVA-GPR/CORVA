"""One-attempt HTTP generation, complete usage receipts, no automatic retries."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse
from dataclasses import dataclass


class AuditIncomplete(RuntimeError):
    """The operation may have incurred cost, but its usage is not reconciled."""


class BudgetExhausted(RuntimeError):
    pass


def json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf8")


def sha256(obj):
    return hashlib.sha256(json_bytes(obj)).hexdigest()


@dataclass(frozen=True)
class Generation:
    text: str
    receipt: dict


def context_estimate(messages, model):
    """Match the reference model's tokenizer, with explicit chat framing.

    Unrecognized transports use a conservative byte bound. Provider usage
    remains authoritative for all actual costs.
    """
    if model == "gpt-4o-2024-11-20":
        from .sweeps import prompt_tokens
        return prompt_tokens(messages), "o200k_base_with_framing"
    return len(json_bytes(messages)) + 64 * (len(messages) + 1), "utf8_upper_bound"


class ChatProvider:
    """OpenAI-compatible Chat Completions transport, with usage preserved.

    There is no hidden SDK retry. Timeout/HTTP errors without a usage receipt
    terminate audit-incomplete instead of manufacturing zero cost.
    """

    def __init__(self, config):
        self.config = dict(config)
        self.model = config.get("model", "gpt-4o-2024-11-20")
        self.base_url = config.get("base_url", "https://api.openai.com/v1").rstrip("/")
        parsed=urlparse(self.base_url)
        self.local_endpoint=(config.get("local_endpoint") is True and parsed.scheme=="http"
            and parsed.hostname in ("127.0.0.1","::1","localhost"))
        if parsed.scheme!="https" and not self.local_endpoint:
            raise ValueError("The model endpoint must use HTTPS")

    def generate(self, messages, max_output_tokens, request_id, role):
        if not isinstance(messages,list) or not messages:
            raise ValueError("Generation requires a nonempty message sequence")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise BudgetExhausted("No generation allocation remains")
        estimate, method = context_estimate(messages, self.model)
        if estimate + max_output_tokens > self.config.get("context_window", 128000):
            raise BudgetExhausted("Full context does not fit; retrieval is not truncated")
        key = os.environ.get(self.config.get("api_key_env", "OPENAI_API_KEY"))
        if not key and not (self.local_endpoint and self.config.get("requires_api_key") is False):
            raise ValueError("Missing API key environment variable")
        body = {"model": self.model, "messages": messages,
                "temperature": self.config.get("temperature", 0.2),
                "top_p": self.config.get("top_p", 0.95),
                "max_completion_tokens": max_output_tokens, "stream": False}
        if self.config.get("seed") is not None:
            body["seed"] = self.config["seed"]
        headers={"Content-Type":"application/json","X-Client-Request-Id":request_id}
        if key: headers["Authorization"]="Bearer "+key
        request = urllib.request.Request(self.base_url + "/chat/completions",
                  data=json_bytes(body), headers=headers, method="POST")
        start = time.monotonic()
        try:
            timeout=self.config.get("timeout_seconds",180)
            deadline=start+timeout
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if hasattr(response,"read1"):
                    blocks=[]; count=0
                    while True:
                        remaining=deadline-time.monotonic()
                        if remaining<=0: raise TimeoutError("Total model response deadline")
                        # Socket timeout alone is per read. Tighten it on every
                        # chunk so a slow streaming peer cannot reset the cap.
                        sock=getattr(getattr(getattr(response,"fp",None),"raw",None),"_sock",None)
                        if sock is not None: sock.settimeout(remaining)
                        block=response.read1(65536)
                        if not block: break
                        count+=len(block)
                        if count>self.config.get("response_bytes_limit",20_000_000):
                            raise ValueError("Model response exceeds fixed byte cap")
                        blocks.append(block)
                    raw=b"".join(blocks)
                else:
                    raw=response.read()  # small in-memory transport fixtures
            payload = json.loads(raw)
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            raise AuditIncomplete(f"{role}: model receipt unavailable ({type(exc).__name__})") from exc
        usage = payload.get("usage") or {}
        for name in ("prompt_tokens", "completion_tokens"):
            if type(usage.get(name)) is not int or usage[name] < 0:
                raise AuditIncomplete(f"{role}: missing/invalid {name}")
        try:
            choice = payload["choices"][0]
            content = choice["message"].get("content")
        except (KeyError, IndexError, TypeError) as exc:
            # A reconciled malformed response is still charged and validated
            # as malformed by the controller.
            choice, content = {}, None
        receipt = {"request_id": request_id, "role": role, "model": self.model,
                   "provider_response_id": payload.get("id"),
                   "request_hash": sha256(body), "response_hash": hashlib.sha256(raw).hexdigest(),
                   "request_body":body,"raw_response_utf8":raw.decode("utf8"),
                   "instruction_hash": sha256(messages[0]), "decoding": {
                       "temperature": body["temperature"], "top_p": body["top_p"],
                       "seed": body.get("seed"), "max_completion_tokens": max_output_tokens},
                   "input_tokens": usage["prompt_tokens"],
                   "output_tokens": usage["completion_tokens"],
                   "usage": usage, "finish_reason": choice.get("finish_reason"),
                   "elapsed_seconds": time.monotonic() - start,
                   "input_admission_estimate": estimate, "input_admission_method": method,
                   "cost": [0, usage["completion_tokens"]]}
        if usage["prompt_tokens"] + max_output_tokens > self.config.get("context_window", 128000):
            receipt["protocol_error"]="Provider input exceeded the reserved context window"
        if usage["completion_tokens"] > max_output_tokens:
            receipt["protocol_error"]="Provider exceeded declared generation allocation"
        return Generation(content if isinstance(content, str) else "", receipt)
