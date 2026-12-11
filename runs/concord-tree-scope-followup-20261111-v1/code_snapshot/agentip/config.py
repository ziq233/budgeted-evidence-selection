from dataclasses import dataclass, field
from pathlib import Path
import tomllib
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    enable_thinking: bool
    timeout_seconds: int
    max_rounds: int
    command_timeout_seconds: int
    packages: list[str]

    def require_model(self):
        missing = [label for label, value in (
            ("model.api_key", self.api_key),
            ("model.base_url", self.base_url),
            ("model.name", self.model),
        ) if not value.strip()]
        if missing:
            raise ValueError("请先填写 config.local.toml: " + ", ".join(missing))
        url = urlsplit(self.base_url)
        if (url.scheme != "https" or not url.hostname or url.username
                or url.password or url.query or url.fragment):
            raise ValueError("model.base_url 必须是无认证信息、查询参数的 HTTPS 地址")
        if self.base_url.rstrip("/").endswith("/chat/completions"):
            raise ValueError("model.base_url 请填写到 /v1，不含 /chat/completions")

    def redact(self, text: str) -> str:
        return text.replace(self.api_key, "[REDACTED]") if self.api_key else text

    def public_model(self):
        return {"base_url": self.base_url, "model": self.model,
                "enable_thinking": self.enable_thinking}


def load_config(path: Path = ROOT / "config.local.toml") -> Config:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    model, agent = data["model"], data["agent"]
    config = Config(
        api_key=model["api_key"], base_url=model["base_url"], model=model["name"],
        enable_thinking=model["enable_thinking"], timeout_seconds=model["timeout_seconds"],
        max_rounds=agent["max_rounds"], command_timeout_seconds=agent["command_timeout_seconds"],
        packages=data["environment"]["packages"],
    )
    if any(not isinstance(value, str) for value in (config.api_key, config.base_url, config.model)):
        raise ValueError("model.api_key、base_url、name 必须是字符串")
    for name in ("timeout_seconds", "max_rounds", "command_timeout_seconds"):
        if type(getattr(config, name)) is not int or getattr(config, name) <= 0:
            raise ValueError(name + " 必须是正整数")
    if type(config.enable_thinking) is not bool:
        raise ValueError("enable_thinking 必须是布尔值")
    if not isinstance(config.packages, list) or any(
        not isinstance(name, str) or not name.strip() for name in config.packages
    ):
        raise ValueError("environment.packages 必须是包名数组")
    return config
