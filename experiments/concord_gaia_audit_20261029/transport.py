"""Accounted Qwen wire adapter for ARE's native text ReAct and graph judge.

No SDK retries, provider fallback, prompt compression, or additional model calls.
The native agent may retry malformed actions; those are separate ledger entries.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from are.simulation.agents.llm.llm_engine import LLMEngine
from are.simulation.agents.llm.types import MessageRole
from are.simulation.exceptions import FatalError

from agentip.model import NoRedirect
from experiments.concord_migration.transport import _strict_json, strict_usage


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def dump(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def append(path, value):
    with Path(path).open("ab") as handle:
        handle.write(canonical(value) + b"\n")


def convert_messages(messages):
    """Official LiteLLM role/image conversion, with explicit unsupported errors."""
    result = []
    for message in messages:
        role = MessageRole(message["role"]).value
        role = {"tool-response": "user", "tool-call": "assistant"}.get(role, role)
        content = message.get("content", "")
        attachments = message.get("attachments")
        if attachments:
            parts = [{"type": "text", "text": content}] if content else []
            for attachment in attachments:
                if not attachment.mime.startswith("image/"):
                    raise ValueError("Unsupported attachment MIME: " + attachment.mime)
                parts.append(attachment.to_openai_json())
            content = parts
        result.append({"role": role, "content": content})
    return result


class Ledger:
    """One thread-safe ledger for task agent and official judge, failures included."""

    def __init__(self, directory, config, *, max_tokens=12_000_000, max_requests=2400):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if (self.directory / "usage.json").exists():
            raise FileExistsError("Refusing to overwrite an existing live ledger")
        self.config = config
        self.max_tokens, self.max_requests = max_tokens, max_requests
        self.lock = threading.RLock()
        self.attempts = self.responses = self.accounted = self.reserved = 0
        self.totals = {}
        self.failure = None
        self.on_failure = None
        self.persist()

    def persist(self):
        with self.lock:
            dump(self.directory / "usage.json", {
                "attempts": self.attempts, "responses": self.responses,
                "accounted_responses": self.accounted, "roles": self.totals,
                "total_tokens": sum(v["total_tokens"] for v in self.totals.values()),
                "accounting_complete": self.attempts == self.accounted,
                "failure": self.failure, "max_tokens": self.max_tokens,
                "max_requests": self.max_requests,
            })

    def fail(self, reason, **details):
        reason = self.config.redact(reason)
        with self.lock:
            append(self.directory / "errors.jsonl", {
                "error": reason, "time_ns": time.time_ns(), **details,
            })
            if self.failure is None:
                self.failure = reason
            self.persist()
        if self.on_failure is not None:
            self.on_failure(reason)
        raise FatalError(reason)

    def begin(self, role, payload, context, max_output):
        data = canonical(payload)
        with self.lock:
            if self.failure is not None:
                raise FatalError("Earlier audit failure is latched; no further API request")
            used = sum(v["total_tokens"] for v in self.totals.values())
            reservation = len(data) + max_output
            if (self.attempts >= self.max_requests
                    or used + self.reserved + reservation > self.max_tokens):
                self.fail("Run safety budget reached before request dispatch")
            self.attempts += 1
            self.reserved += reservation
            number = self.attempts
            append(self.directory / "requests.jsonl", {
                "request_number": number, "role": role, "context": context,
                "payload": payload, "payload_sha256": hashlib.sha256(data).hexdigest(),
                "time_ns": time.time_ns(), "serialized_bytes": len(data),
            })
            self.persist()
        return number, reservation, data

    def received(self, number, role, raw, elapsed, reservation):
        decoded = raw.decode("utf-8", errors="replace")
        safe_text = self.config.redact(decoded)
        with self.lock:
            self.responses += 1
            append(self.directory / "responses.jsonl", {
                "request_number": number, "role": role, "raw_response": safe_text,
                "raw_response_sha256": hashlib.sha256(raw).hexdigest(),
                "redacted": safe_text != decoded, "elapsed_seconds": elapsed,
                "time_ns": time.time_ns(),
            })
            self.persist()
        raw.decode("utf-8")
        body = _strict_json(decoded)
        cached = strict_usage(body.get("usage"))
        usage = body["usage"]
        with self.lock:
            self.reserved -= reservation
            self.accounted += 1
            totals = self.totals.setdefault(role, {
                "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "total_tokens": 0, "cached_tokens": 0, "api_seconds": 0.0,
            })
            totals["requests"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                totals[key] += usage[key]
            totals["cached_tokens"] += cached
            totals["api_seconds"] += elapsed
            self.persist()
        return body, usage, cached


class LedgerEngine(LLMEngine):
    def __init__(self, config, ledger, role, *, max_output=16384):
        config.require_model()
        super().__init__(config.model)
        self.config, self.ledger, self.role = config, ledger, role
        self.max_output = max_output
        self.context = {}
        self.before_request = None
        self.opener = build_opener(NoRedirect())

    def chat_completion(self, messages, stop_sequences=None, **kwargs):
        number = None
        try:
            if self.ledger.failure is not None:
                raise FatalError("Earlier audit failure is latched; no further API request")
            if self.before_request is not None:
                self.before_request(messages)
            payload = {
                "model": self.model_name, "messages": convert_messages(messages),
                "temperature": 0, "enable_thinking": False, "stream": False,
                "max_tokens": self.max_output,
            }
            # Like the original LiteLLM engine, stop markers are stripped locally.
            # Sending server-side stop would be an additional behavioral change.
            if self.config.api_key.encode() in canonical(payload):
                raise ValueError("Credential appeared in model content; dispatch blocked")
            number, reservation, data = self.ledger.begin(
                self.role, payload,
                {**self.context, "stop_sequences": list(stop_sequences or []),
                 "trace_tags": kwargs.get("additional_trace_tags", []),
                 "schema_supplied": kwargs.get("schema") is not None},
                self.max_output,
            )
            request = Request(
                self.config.base_url.rstrip("/") + "/chat/completions",
                data=data, method="POST", headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + self.config.api_key,
                },
            )
            started = time.perf_counter()
            with self.opener.open(request, timeout=self.config.timeout_seconds) as response:
                raw = response.read()
            elapsed = time.perf_counter() - started
            body, usage, cached = self.ledger.received(
                number, self.role, raw, elapsed, reservation
            )
            choices = body.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("Expected exactly one completion choice")
            choice = choices[0]
            if choice.get("finish_reason") != "stop":
                raise ValueError("Completion did not finish normally: "
                                 + str(choice.get("finish_reason")))
            message = choice.get("message", {})
            if message.get("tool_calls") or not isinstance(message.get("content"), str):
                raise ValueError("Expected native text completion, not structured tools")
            content = message["content"]
            if not content.strip():
                raise ValueError("Provider returned an empty completion")
            # The native ReAct JSON parser expects lower-case booleans. The
            # original graph judge instead requires literal [[True]]/[[False]].
            # Applying the agent conversion to the judge corrupts its verdict.
            if self.role == "agent":
                content = content.replace("False", "false").replace("True", "true")
            for token in stop_sequences or []:
                content = content.split(token)[0]
            metadata = {**usage, "cached_tokens": cached,
                        "completion_duration": elapsed, "ledger_request_number": number}
            return content, metadata
        except FatalError:
            raise
        except HTTPError as error:
            detail = self.config.redact(error.read().decode("utf-8", errors="replace"))
            self.ledger.fail("Model API HTTP " + str(error.code), request_number=number,
                             role=self.role, provider_error=detail)
        except Exception as error:
            self.ledger.fail(type(error).__name__ + ": " + str(error),
                             request_number=number, role=self.role)

    def simple_call(self, prompt):
        return self.chat_completion([{"role": "user", "content": prompt}])[0]
