import json
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import Config


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"模型接口返回 HTTP {code} 重定向，请检查 base_url")


class ModelClient:
    def __init__(self, config: Config):
        config.require_model()
        self.config = config
        self.opener = build_opener(NoRedirect())

    def complete(self, messages, tools):
        payload = {
            "model": self.config.model, "messages": messages, "tools": tools,
            "stream": False, "parallel_tool_calls": False,
            "enable_thinking": self.config.enable_thinking,
        }
        request = Request(
            self.config.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.config.api_key},
            method="POST",
        )
        try:
            with self.opener.open(request, timeout=self.config.timeout_seconds) as response:
                body = json.load(response)
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(self.config.redact(f"模型接口 HTTP {error.code}: {detail}")) from None
        return body


def assistant_message(body):
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("模型响应必须包含一条 choice")
    choice = choices[0]
    message = choice["message"]
    if message.get("role") != "assistant":
        raise ValueError("模型响应的 role 不是 assistant")
    content = message.get("content")
    if isinstance(content, str) and any(marker in content for marker in
                                        ("<tool_call>", "</tool_call>", "<function=", "<parameter=")):
        raise ValueError("模型把工具调用标记写入正文，未转换为工具调用；请检查模型输出协议")
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        raise ValueError("tool_calls 必须是数组")
    if choice.get("finish_reason") != ("tool_calls" if calls else "stop"):
        raise ValueError("模型未正常完成响应，finish_reason=" + str(choice.get("finish_reason")))
    ids = set()
    for call in calls:
        if (call.get("type") != "function" or not isinstance(call.get("id"), str)
                or not call["id"] or call["id"] in ids):
            raise ValueError("工具调用类型或 ID 无效")
        ids.add(call["id"])
        if not isinstance(call["function"]["arguments"], str):
            raise ValueError("工具参数必须是 JSON 字符串")
    if not calls and not (isinstance(message.get("content"), str) and message["content"].strip()):
        raise ValueError("模型返回了空的最终答复")
    # 保留提供商返回的 reasoning_content 等消息字段，便于后续继续工具调用。
    return message
