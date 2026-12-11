"""Isolated named-tool transport for the synthetic continuation rerun.

The request path deliberately preserves the strict frozen transport's auditing
and billing order, while adding an explicit API tool_choice contract. Existing
transport and v1 experiment sources remain unchanged. Shared budget, parser,
and error handling are reused; no request is altered after it is logged.
"""
from __future__ import annotations

import hashlib
import time
from urllib.error import HTTPError
from urllib.request import Request

from experiments.concord_migration.transport import (
    Budget, StrictProvider, MAX_RESPONSE_TOKENS, MAX_TRIAL_REQUESTS,
    canonical, strict_usage, _append, _strict_json, _parse_message,
)


TOOL_CHOICE = {"type": "function", "function": {"name": "next_action"}}


class RequiredProvider(StrictProvider):
    def __init__(self, config, protocol, trial_dir, budget, before_request=None):
        if protocol.get("tool_choice") != TOOL_CHOICE:
            raise ValueError("Frozen protocol must force the named next_action tool")
        super().__init__(config, protocol, trial_dir, budget, before_request)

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
            if not isinstance(messages, list) or not isinstance(tools, list) or not tools:
                raise ValueError("Messages and nonempty tools must be explicit lists")
            if self.protocol.get("tool_choice") != TOOL_CHOICE:
                raise ValueError("Frozen tool_choice must remain the named next_action tool")
            if len(tools) != 1 or tools[0].get("function", {}).get("name") != "next_action":
                raise ValueError("Named-tool contract requires exactly the next_action schema")
            payload = {
                "model": self.model, "messages": messages, "tools": tools,
                "temperature": 0, "enable_thinking": False,
                "parallel_tool_calls": False, "tool_choice": {"type": "function", "function": {"name": "next_action"}}, "stream": False,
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
            if len(calls) != 1 or calls[0]["name"] != "next_action":
                raise ValueError("Named-tool contract needs exactly one structured next_action call")
            result = LLMResponse(content=content,
                tool_calls=[ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"])
                            for c in calls], finish_reason=finish,
                usage=TokenUsage(usage["prompt_tokens"], usage["completion_tokens"],
                                 usage["total_tokens"]))
        except Exception as error:
            self._error("Invalid model response: " + type(error).__name__ + ": " + str(error))
            raise RuntimeError(self.config.redact(str(error)) + "; stopped without retry") from None
        return result
