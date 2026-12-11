import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from agentip.config import Config, ROOT, load_config
from agentip.environment import interpreter, snapshot
from agentip.model import ModelClient, assistant_message
from agentip.runtime import Experiment, fork_run
from agentip.tools import ToolExecutor


def config():
    return Config(api_key="TEST-ONLY-NOT-A-REAL-KEY", base_url="https://example.invalid/v1",
                  model="test-model", enable_thinking=False, timeout_seconds=10,
                  max_rounds=5, command_timeout_seconds=10, packages=["matplotlib"])


def tool(name, arguments, call_id="call-1"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments)}}


def response(calls=None, content=None):
    return {"choices": [{"finish_reason": "tool_calls" if calls else "stop", "message": {
        "role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


class ScriptedClient:
    """Only a test fixture: production has no offline/mock model mode."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append(copy.deepcopy(messages))
        if not self.replies:
            raise AssertionError("Unexpected extra model call")
        return self.replies.pop(0)


class AgentIPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="agentip-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.config = config()

    def executor(self, environment):
        return ToolExecutor(interpreter(environment), self.workspace, 10)

    def experiment(self, client):
        return Experiment(self.config, self.root / "runs", client)

    def test_missing_configuration_fails_without_request(self):
        sample = load_config(ROOT / "config.example.toml")
        with patch("agentip.model.build_opener") as opener:
            with self.assertRaisesRegex(ValueError, "model.api_key"):
                ModelClient(sample)
            opener.assert_not_called()

    def test_textual_tool_markers_error_instead_of_becoming_a_final_answer(self):
        text = '<function=read_file><parameter=path>x.py</parameter></function></tool_call>'
        for body in (response(content=text), response([tool("read_file", {"path": "x.py"})], content=text)):
            with self.assertRaisesRegex(ValueError, "工具调用标记写入正文"):
                assistant_message(body)

    def test_target_interpreter_and_dependency_difference(self):
        facts = {}
        for name in ("a", "b"):
            result = self.executor(name).execute(tool("run_command", {"argv": [
                "python", "-c", "import sys; print(sys.prefix)"
            ]}))
            self.assertTrue(result["ok"])
            self.assertEqual(result["stdout"].strip(), str(ROOT / f".venv-{name}"))
            facts[name] = snapshot(interpreter(name), self.workspace, ["matplotlib"], [])["facts"]
        self.assertTrue(facts["a"]["packages"]["matplotlib"]["installed"])
        self.assertFalse(facts["b"]["packages"]["matplotlib"]["installed"])

    def test_command_errors_keep_real_stderr(self):
        result = self.executor("b").execute(tool("run_command", {"argv": ["python", "-c", "import matplotlib"]}))
        self.assertFalse(result["ok"])
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("ModuleNotFoundError", result["stderr"])

    def test_package_install_commands_are_rejected_before_spawning(self):
        commands = (["python", "-m", "pip", "install", "matplotlib"],
                    ["pip3", "install", "--dry-run", "matplotlib"],
                    ["python3", "-m", "pip", "uninstall", "matplotlib"],
                    ["uv", "pip", "install", "matplotlib"])
        with patch("agentip.tools.subprocess.run") as process:
            for argv in commands:
                result = self.executor("b").execute(tool("run_command", {"argv": argv}))
                self.assertFalse(result["ok"])
                self.assertEqual(result["error_type"], "ValueError")
            process.assert_not_called()

    def test_read_only_package_inspection_remains_available(self):
        result = self.executor("b").execute(tool("run_command", {"argv": ["python", "-m", "pip", "list", "--format=json"]}))
        self.assertTrue(result["ok"], result)
        self.assertIsInstance(json.loads(result["stdout"]), list)

    def test_file_tools_reject_escape_and_symlink(self):
        (self.workspace / "outside").symlink_to(self.root)
        for path in ("../private.txt", "/tmp/private.txt", "outside/private.txt"):
            result = self.executor("a").execute(tool("write_file", {"path": path, "content": "bad"}))
            self.assertFalse(result["ok"])
        self.assertFalse((self.root / "private.txt").exists())

    def test_child_does_not_inherit_key_or_pythonpath(self):
        code = "import os; print(os.getenv('DASHSCOPE_API_KEY')); print(os.getenv('PYTHONPATH'))"
        with patch.dict("os.environ", {"DASHSCOPE_API_KEY": "private-value", "PYTHONPATH": "/not-a-real-path"}):
            result = self.executor("a").execute(tool("run_command", {"argv": ["python", "-c", code]}))
        self.assertTrue(result["ok"])
        self.assertEqual(result["stdout"].splitlines(), ["None", "None"])

    def test_checkpoint_resume_and_same_origin_comparison(self):
        seed_client = ScriptedClient([response([tool("write_file", {"path": "cleaned.csv", "content": "amount\n25\n"})])])
        experiment = self.experiment(seed_client)
        with contextlib.redirect_stdout(io.StringIO()):
            start = experiment.start("seed", interpreter("a"), "test task", [], pause_after_file="cleaned.csv")
        self.assertEqual(start["status"], "paused")
        for name in ("baseline", "checked"):
            fork_run(self.root / "runs", "seed", name)
        for mode in ("baseline", "checked"):
            client = ScriptedClient([
                response([tool("run_command", {"argv": ["python", "-c", "import sys; print(sys.prefix)"]}, "call-2")]),
                response(content="Offline fixture completed."),
            ])
            runner = self.experiment(client)
            with contextlib.redirect_stdout(io.StringIO()):
                result = runner.resume(mode, interpreter("b"), mode)
            self.assertEqual(result["status"], "finished")
            self.assertEqual(result["segment"]["tool_calls"], 1)
            messages = client.requests[0]
            self.assertEqual(messages[-2]["tool_call_id"], "call-1")
            notice = messages[-1]["content"]
            self.assertEqual('"installed": false' in notice, mode == "checked")
            folder = self.root / "runs" / mode
            state = json.loads((folder / "checkpoint.json").read_text())
            executed = json.loads(state["messages"][-2]["content"])
            self.assertEqual(executed["stdout"].strip(), str(ROOT / ".venv-b"))
            self.assertEqual((folder / "workspace" / "cleaned.csv").read_text(), "amount\n25\n")
            events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
            self.assertEqual(sum(e["kind"] == "environment_check" for e in events), mode == "checked")
            self.assertEqual(events[-1]["kind"], "segment_ended")
            self.assertGreater(result["segment"]["elapsed_seconds"], result["segment"]["checker_seconds"])

    def test_pause_waits_for_all_tool_results(self):
        calls = [tool("write_file", {"path": "cleaned.csv", "content": "a"}, "first"),
                 tool("write_file", {"path": "second.txt", "content": "b"}, "second")]
        with contextlib.redirect_stdout(io.StringIO()):
            self.experiment(ScriptedClient([response(calls)])).start(
                "batch", interpreter("a"), "test", [], pause_after_file="cleaned.csv")
        folder = self.root / "runs" / "batch"
        state = json.loads((folder / "checkpoint.json").read_text())
        self.assertEqual([m["tool_call_id"] for m in state["messages"] if m["role"] == "tool"], ["first", "second"])
        self.assertTrue((folder / "workspace" / "second.txt").exists())

    def test_failed_runs_cannot_replay_writes(self):
        client = ScriptedClient([response([tool("write_file", {"path": "once.txt", "content": "written"})])])
        runner = self.experiment(client)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
            runner.start("failed", interpreter("a"), "test", [])
        state = json.loads((self.root / "runs" / "failed" / "checkpoint.json").read_text())
        self.assertEqual(state["status"], "failed")
        with self.assertRaisesRegex(ValueError, "只允许继续"):
            runner.resume("failed", interpreter("b"), "checked")

    def test_provider_payload_and_no_key_in_errors(self):
        client = ModelClient(self.config)
        body = response(content="ok")
        reply = io.BytesIO(json.dumps(body).encode())
        with patch.object(client.opener, "open", return_value=reply) as request:
            self.assertEqual(client.complete([], []), body)
            sent = request.call_args.args[0]
            payload = json.loads(sent.data)
            self.assertFalse(payload["stream"])
            self.assertFalse(payload["enable_thinking"])
            self.assertEqual(sent.full_url, "https://example.invalid/v1/chat/completions")
        error = HTTPError("https://example.invalid", 401, "unauthorized", {}, io.BytesIO(self.config.api_key.encode()))
        with patch.object(client.opener, "open", side_effect=error), self.assertRaises(RuntimeError) as raised:
            client.complete([], [])
        self.assertIn("HTTP 401", str(raised.exception))
        self.assertNotIn(self.config.api_key, str(raised.exception))

    def test_secrets_redacted_from_persisted_messages(self):
        client = ScriptedClient([response(content="echo " + self.config.api_key)])
        self.experiment(client).start("redaction", interpreter("a"), "test", [])
        for path in (self.root / "runs" / "redaction").glob("*.*"):
            self.assertNotIn(self.config.api_key, path.read_text())

    def test_bad_protocol_is_not_a_success(self):
        body = response(content="incomplete")
        body["choices"][0]["finish_reason"] = "length"
        with self.assertRaisesRegex(ValueError, "finish_reason"):
            assistant_message(body)
        calls = [tool("read_file", {"path": "a"}), tool("read_file", {"path": "b"})]
        with self.assertRaisesRegex(ValueError, "ID"):
            assistant_message(response(calls))

    def test_fork_refuses_existing_destination(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.experiment(ScriptedClient([response([tool("write_file", {"path": "x", "content": "x"})])])).start(
                "seed", interpreter("a"), "test", [], pause_after_file="x")
        fork_run(self.root / "runs", "seed", "copy")
        with self.assertRaises(FileExistsError):
            fork_run(self.root / "runs", "seed", "copy")


if __name__ == "__main__":
    unittest.main()
