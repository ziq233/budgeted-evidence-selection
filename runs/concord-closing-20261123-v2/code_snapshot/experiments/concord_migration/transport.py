"""Strict, auditable HTTP transport for the unmodified Concord agent loop.

Only the wire adapter is replaced.  Official response classes are imported when
chat is called; this module never loads configuration or creates an API client
from environment variables.  Every failure latches the shared run budget.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from agentip.model import NoRedirect


MAX_RESPONSE_TOKENS = 1200
MAX_TRIAL_REQUESTS = 40


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _append(path, value):
    with Path(path).open("ab") as handle:
        handle.write(canonical(value) + b"\n")


def _dump(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def _strict_json(text):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate JSON object key")
            value[key] = item
        return value

    def constant(_):
        raise ValueError("Non-finite JSON number")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def strict_usage(usage):
    if not isinstance(usage, dict):
        raise ValueError("Missing or invalid provider usage")
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise ValueError("Missing or invalid provider token accounting")
    if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
        raise ValueError("Provider token accounting does not reconcile")
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict) or "cached_tokens" not in details:
        raise ValueError("Missing provider cached_tokens accounting")
    cached = details["cached_tokens"]
    if type(cached) is not int or not 0 <= cached <= usage["prompt_tokens"]:
        raise ValueError("Invalid provider cached_tokens accounting")
    return cached


class Budget:
    """Shared accounting and stop latch across all trials in one serial run."""

    def __init__(self, output_dir, max_tokens, max_requests):
        if any(type(x) is not int or x <= 0 for x in (max_tokens, max_requests)):
            raise ValueError("Budget limits must be positive integers")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_tokens, self.max_requests = max_tokens, max_requests
        self.used = self.attempts = self.responses = 0
        self.prompt_tokens = self.completion_tokens = self.cached_tokens = 0
        self.failed = False
        self.failure = None
        if (self.output_dir / "usage.json").exists():
            raise FileExistsError("Budget refuses to replace an existing run ledger")
        self.persist()

    def persist(self):
        _dump(self.output_dir / "usage.json", {
            "attempted_requests": self.attempts, "responses": self.responses,
            "reported_prompt_tokens": self.prompt_tokens,
            "reported_completion_tokens": self.completion_tokens,
            "reported_total_tokens": self.used,
            "reported_cached_tokens": self.cached_tokens,
            "reported_uncached_prompt_tokens": self.prompt_tokens - self.cached_tokens,
            "budget_guard": self.max_tokens, "max_requests": self.max_requests,
            "failed": self.failed, "failure": self.failure,
            "accounting_complete": self.attempts == self.responses and not self.failed,
        })

    def stop(self, reason):
        self.failed = True
        self.failure = reason
        self.persist()


class StrictProvider:
    def __init__(self, config, protocol, trial_dir, budget, before_request=None):
        config.require_model()
        required = {
            "model": config.model, "base_url": config.base_url,
            "budget_guard": budget.max_tokens, "max_requests": budget.max_requests,
            "max_requests_per_trial": MAX_TRIAL_REQUESTS,
            "max_response_tokens": MAX_RESPONSE_TOKENS,
        }
        for key, value in required.items():
            if key not in protocol or protocol[key] != value:
                raise ValueError("Configuration differs from frozen protocol: " + key)
        self.config, self.protocol, self.budget = config, dict(protocol), budget
        self.trial_dir = Path(trial_dir)
        self.trial_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("requests.jsonl", "responses.jsonl", "api_errors.jsonl"):
            if (self.trial_dir / filename).exists():
                raise FileExistsError("Transport refuses to replace an existing trial ledger")
        self.model = config.model
        self.before_request = before_request
        self.opener = build_opener(NoRedirect())
        self.attempts = self.responses = self.cached_tokens = 0
        self.prompt_tokens = self.completion_tokens = self.total_tokens = 0

    @property
    def usage(self):
        from qa_agent.llm import TokenUsage
        return TokenUsage(self.prompt_tokens, self.completion_tokens, self.total_tokens)

    def _error(self, reason, **extra):
        reason = self.config.redact(reason)
        _append(self.trial_dir / "api_errors.jsonl", {
            "request_number": self.budget.attempts,
            "trial_request_number": self.attempts,
            "error": reason, **extra,
        })
        self.budget.stop(reason)

    def chat(self, messages, tools=None):
        from qa_agent.llm import LLMResponse, TokenUsage, ToolCall

        if self.budget.failed:
            raise RuntimeError("Run was stopped by an earlier error; no retry is allowed")
        try:
            if self.before_request is not None:
                self.before_request()
            if self.config.model != self.protocol["model"] or self.model != self.protocol["model"]:
                raise ValueError("Model changed after protocol freeze")
            if self.config.base_url != self.protocol["base_url"]:
                raise ValueError("Endpoint changed after protocol freeze")
            if not isinstance(messages, list) or not isinstance(tools, list):
                raise ValueError("Messages and tools must be explicit lists")
            payload = {
                "model": self.model, "messages": messages, "tools": tools,
                "temperature": 0, "enable_thinking": False,
                "parallel_tool_calls": False, "stream": False,
                "max_tokens": MAX_RESPONSE_TOKENS,
            }
            data = canonical(payload)
            if self.config.api_key.encode("utf-8") in data:
                raise ValueError("Credential appeared in request content; request was not sent")
            if self.budget.used + len(data) + 4096 > self.budget.max_tokens:
                raise RuntimeError("Token budget guard reached; no further request sent")
            if (self.budget.attempts >= self.budget.max_requests
                    or self.attempts >= MAX_TRIAL_REQUESTS):
                raise RuntimeError("Request limit reached; no further request sent")
        except Exception as error:
            self._error(type(error).__name__ + ": " + str(error))
            raise RuntimeError(self.config.redact(str(error))) from None

        self.budget.attempts += 1
        self.attempts += 1
        self.budget.persist()
        request_number = self.budget.attempts
        _append(self.trial_dir / "requests.jsonl", {
            "request_number": request_number, "trial_request_number": self.attempts,
            "payload": payload, "payload_sha256": hashlib.sha256(data).hexdigest(),
            "serialized_bytes": len(data),
        })
        request = Request(self.config.base_url.rstrip("/") + "/chat/completions",
                          data=data, headers={"Content-Type": "application/json",
                          "Authorization": "Bearer " + self.config.api_key}, method="POST")
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=self.config.timeout_seconds) as response:
                raw = response.read()
        except HTTPError as error:
            detail_error = None
            try:
                detail = self.config.redact(error.read().decode("utf-8", errors="replace"))
            except Exception as read_error:
                detail = None
                detail_error = self.config.redact(type(read_error).__name__ + ": " + str(read_error))
            self._error("Model API returned HTTP " + str(error.code),
                        http_status=error.code, body=detail, body_read_error=detail_error)
            raise RuntimeError("Model API returned HTTP " + str(error.code)
                               + "; stopped without retry") from None
        except Exception as error:
            self._error("Transport failure: " + type(error).__name__ + ": " + str(error))
            raise RuntimeError("Transport failed; stopped without retry ("
                               + type(error).__name__ + ")") from None

        self.budget.responses += 1
        self.responses += 1
        self.budget.persist()
        text = self.config.redact(raw.decode("utf-8", errors="replace"))
        record = {
            "request_number": request_number, "trial_request_number": self.attempts,
            "raw_response": text, "raw_response_sha256": hashlib.sha256(raw).hexdigest(),
            "raw_response_bytes": len(raw), "elapsed_seconds": time.perf_counter() - started,
        }
        try:
            raw.decode("utf-8")
            body = _strict_json(text)
        except (UnicodeDecodeError, ValueError) as error:
            _append(self.trial_dir / "responses.jsonl", record)
            self._error("Invalid response JSON: " + type(error).__name__)
            raise RuntimeError("Invalid response JSON; stopped without retry") from None
        record["response"] = body
        _append(self.trial_dir / "responses.jsonl", record)

        try:
            if not isinstance(body, dict):
                raise ValueError("Model response must be an object")
            usage = body.get("usage")
            cached = strict_usage(usage)
            for target in (self, self.budget):
                target.prompt_tokens += usage["prompt_tokens"]
                target.completion_tokens += usage["completion_tokens"]
                target.cached_tokens += cached
            self.total_tokens += usage["total_tokens"]
            self.budget.used += usage["total_tokens"]
            self.budget.persist()
            if self.budget.used > self.budget.max_tokens:
                raise RuntimeError("Reported usage exceeded the frozen token budget")
            # Valid billing is committed before checking assistant syntax.
            calls, content, finish = _parse_message(body, tools)
            result = LLMResponse(content=content,
                tool_calls=[ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"])
                            for c in calls], finish_reason=finish,
                usage=TokenUsage(usage["prompt_tokens"], usage["completion_tokens"],
                                 usage["total_tokens"]))
        except Exception as error:
            self._error("Invalid model response: " + type(error).__name__ + ": " + str(error))
            raise RuntimeError(self.config.redact(str(error)) + "; stopped without retry") from None
        return result


def _parse_message(body, tools):
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Model response must have exactly one choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("Model response must contain an assistant message")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("Assistant content must be text or null")
    if isinstance(content, str) and any(marker in content for marker in
            ("<tool_call>", "</tool_call>", "<function=", "<parameter=")):
        raise ValueError("Tool-call markup appeared in ordinary assistant content")
    raw_calls = message.get("tool_calls", [])
    if raw_calls is None:
        raw_calls = []
    if not isinstance(raw_calls, list):
        raise ValueError("tool_calls must be an array")
    finish = choice.get("finish_reason")
    if finish != ("tool_calls" if raw_calls else "stop"):
        raise ValueError("Incomplete or inconsistent finish_reason")
    known = {tool["function"]["name"] for tool in tools}
    ids, calls = set(), []
    for call in raw_calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError("Invalid tool call type")
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id or call_id in ids:
            raise ValueError("Invalid or duplicate tool call ID")
        ids.add(call_id)
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") not in known:
            raise ValueError("Unknown tool requested")
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            raise ValueError("Tool arguments must be JSON text")
        arguments = _strict_json(arguments)
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must decode to an object")
        calls.append({"id": call_id, "name": function["name"], "arguments": arguments})
    if not calls and (not isinstance(content, str) or not content.strip()):
        raise ValueError("Empty final response")
    return calls, content if content is not None else "", finish
