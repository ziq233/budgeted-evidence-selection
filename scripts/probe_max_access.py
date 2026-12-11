"""One explicit Max access probe, separate from research trials; no retries."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentip.config import load_config
from agentip.model import NoRedirect, assistant_message
from agentip.runtime import timestamp


def main():
    config = replace(load_config(), model="qwen3.8-max", enable_thinking=True)
    config.require_model()
    folder = ROOT / "runs/model-access-20260926"
    folder.mkdir(exist_ok=False)
    payload = {"model": config.model, "messages": [{"role": "user", "content": "连通性检查，请只回复 OK。"}],
               "stream": False, "enable_thinking": True, "temperature": 0, "max_tokens": 256}
    record = {"at": timestamp(), "scope": "Single access probe, excluded from experiment comparisons",
              "model": config.public_model(), "request": payload, "success": False}
    request = Request(config.base_url.rstrip("/") + "/chat/completions",
                      data=json.dumps(payload, ensure_ascii=False).encode(),
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + config.api_key},
                      method="POST")
    started = time.perf_counter()
    try:
        with build_opener(NoRedirect()).open(request, timeout=config.timeout_seconds) as response:
            record["response"] = json.load(response)
        assistant_message(record["response"])
        record["success"] = True
    except HTTPError as error:
        record["error"] = config.redact(f"HTTP {error.code}: " + error.read().decode(errors="replace"))
    except Exception as error:
        record["error"] = config.redact(type(error).__name__ + ": " + str(error))
    finally:
        record["seconds"] = time.perf_counter() - started
        with (folder / "probe.json").open("x") as output:
            output.write(config.redact(json.dumps(record, ensure_ascii=False, indent=2)) + "\n")
    print(json.dumps({"success": record["success"], "usage": record.get("response", {}).get("usage"),
                      "error": record.get("error"), "seconds": record["seconds"]}, ensure_ascii=False))
    return 0 if record["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
