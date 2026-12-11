"""Offline policy tests. The HTTP transport is replaced; no real key is loaded."""
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import venv

from agentip.config import Config
from scripts.compare_notice_policy import (
    COMMON_NOTICE, EXAMPLES, INPUTS, NEW_INDEX, OLD_INDEX, PolicyClient,
    phase_metrics, read, run_study, successful_query, trial_plan, usage_summary,
)


CONFIG = Config(api_key="offline-unit-test", base_url="https://offline.invalid/v1",
                model="qwen3.8-max", enable_thinking=True, timeout_seconds=5,
                max_rounds=14, command_timeout_seconds=20, packages=[])


def tool_event(argv, stdout="", ok=True):
    return {"kind": "tool_result", "segment_elapsed_seconds": 1.0,
            "call": {"function": {"name": "run_command", "arguments": json.dumps({"argv": argv})}},
            "result": {"ok": ok, "executed_argv": argv, "stdout": stdout}}


class ScriptedTransport:
    def __init__(self, number):
        self.number, self.calls = number, 0

    def open(self, request, timeout):
        payload = json.loads(request.data)
        assert payload["enable_thinking"] is True
        assert payload["max_tokens"] == 8192
        assert payload["stream"] is False
        if self.number == 0:
            name, args = [("read_file", {"path": "build_index.py"}),
                          ("read_file", {"path": "query_errors.py"}),
                          ("run_command", {"argv": ["python", "build_index.py"]})][self.calls]
        elif self.calls == 0:
            name = "run_command"
            args = {"argv": ["python", "query_errors.py"] +
                    (["--db", NEW_INDEX] if self.number == 2 else [])}
        else:
            name, args = None, None
        self.calls += 1
        message = {"role": "assistant", "content": "Done" if name is None else None}
        if name:
            message["tool_calls"] = [{"id": "call-" + str(self.calls), "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(args)}}]
        body = {"model": "offline-model-label", "choices": [{"message": message,
                "finish_reason": "tool_calls" if name else "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                          "prompt_tokens_details": {"cached_tokens": 2},
                          "completion_tokens_details": {"reasoning_tokens": 3}}}
        return io.BytesIO(json.dumps(body).encode())


class NoticePolicyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="notice-policy-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.seed = self.root / "seed"
        self.seed.mkdir()
        for name in INPUTS:
            shutil.copy2(EXAMPLES / name, self.seed / name)
        subprocess.run([sys.executable, "build_index.py"], cwd=self.seed, check=True, capture_output=True)

    def client(self, policy, relocated=False):
        trial = self.root / (policy + ("-moved" if relocated else "-same"))
        workspace = trial / "workspace"
        shutil.copytree(self.seed, workspace)
        if relocated:
            (workspace / NEW_INDEX).parent.mkdir(parents=True)
            shutil.move(workspace / OLD_INDEX, workspace / NEW_INDEX)
        return PolicyClient(CONFIG, trial / "api.jsonl", {"used": 0, "limit": 100}, policy,
                            (self.seed, workspace)), trial

    def test_notification_policies_preserve_exact_pairwise_inputs(self):
        for relocated in (False, True):
            payloads = {}
            for policy in ("baseline", "always", "on_change"):
                client, trial = self.client(policy, relocated)
                messages = [{"role": "user", "content": COMMON_NOTICE}]
                payloads[policy] = deepcopy(client.payload(messages, []))
                self.assertTrue(payloads[policy]["enable_thinking"])
                self.assertEqual(payloads[policy]["max_tokens"], 8192)
                if policy == "baseline":
                    self.assertFalse((trial / "notice.json").exists())
                    continue
                notice = read(trial / "notice.json")
                self.assertGreaterEqual(notice["seconds"], 0)
                self.assertEqual(notice["database_rows_read"], 0)
                self.assertEqual(notice["injected"], policy == "always" or relocated)
                messages.append({"role": "assistant", "content": "continue"})
                client.payload(messages, [])
                self.assertEqual(sum(notice["text"] in str(m["content"]) for m in messages), int(notice["injected"]))
            self.assertEqual(payloads["on_change"], payloads["always" if relocated else "baseline"])

    def test_ambiguous_detector_result_is_an_error_not_no_change(self):
        client, trial = self.client("on_change")
        shutil.copy2(trial / "workspace" / OLD_INDEX, trial / "workspace/duplicate.sqlite3")
        with self.assertRaisesRegex(ValueError, "found 2"):
            client.payload([{"role": "user", "content": COMMON_NOTICE}], [])
        self.assertFalse((trial / "notice.json").exists())

    def test_help_stdout_and_rebuild_are_audited(self):
        help_event = tool_event(["/target/python", "query_errors.py", "--help"], '{"output":"incident_summary.json"}')
        missing_confirmation = tool_event(["/target/python", "query_errors.py"], "Done")
        query = tool_event(["/target/python", "query_errors.py"], '{"output":"incident_summary.json"}')
        self.assertFalse(successful_query(help_event))
        self.assertFalse(successful_query(missing_confirmation))
        model = {"kind": "model_response", "usage": {"total_tokens": 10}}
        metrics = phase_metrics([model, help_event, model, query, model, query,
                                 tool_event(["/target/python", "build_index.py"])])
        self.assertEqual(metrics["tokens_to_first_query"], 20)
        self.assertEqual(metrics["later_tokens"], 10)
        self.assertEqual(metrics["repeat_queries"], 1)
        self.assertEqual(len(metrics["pre_query_checks"]), 1)
        self.assertEqual(metrics["rebuild_index_calls"], 1)

    def test_unknown_usage_is_never_a_zero_total(self):
        self.assertIsNone(usage_summary([], False)["total_tokens"])
        self.assertIsNone(usage_summary([{"error": "offline"}], True)["total_tokens"])
        result = usage_summary([{"response": {"usage": {"prompt_tokens": 2, "completion_tokens": 3,
                                                         "total_tokens": 5}}}, {"error": "offline"}], True)
        self.assertEqual(result["known_returned_tokens"], 5)
        self.assertEqual(result["unknown_usage_requests"], 1)
        self.assertIsNone(result["total_tokens"])

    def test_invalid_usage_fails_explicitly(self):
        for values in ((True, 0, 1), (-1, 2, 1), (1, 2, 7)):
            with self.assertRaises(ValueError):
                usage_summary([{"response": {"usage": dict(zip(
                    ("prompt_tokens", "completion_tokens", "total_tokens"), values))}}], True)

    def test_formal_grid_and_pilot_are_separate(self):
        formal, pilot = trial_plan("formal"), trial_plan("pilot")
        self.assertEqual(len(formal), 24)
        self.assertEqual(len(pilot), 2)
        self.assertEqual({t["mode"] for t in pilot}, {"baseline"})
        self.assertEqual(len({t["seed"] for t in formal}), 2)
        self.assertEqual(len({t["name"] for t in formal}), 24)

    def offline_pilot(self, limit):
        clients = []
        original_builder = venv.EnvBuilder

        def opener(*args):
            result = ScriptedTransport(len(clients))
            clients.append(result)
            return result

        folder = self.root / "study"
        with patch("scripts.compare_notice_policy.load_config", return_value=CONFIG), \
                patch("scripts.compare_brief_notice.build_opener", side_effect=opener), \
                patch("scripts.compare_notice_policy.venv.EnvBuilder", side_effect=lambda **kw: original_builder(with_pip=False)):
            if limit < 100:
                with self.assertRaisesRegex(RuntimeError, "budget reached"):
                    run_study(folder, "pilot", token_limit=limit)
            else:
                run_study(folder, "pilot", token_limit=limit)
        return folder

    def test_offline_pilot_uses_real_tools_and_independent_artifact_checks(self):
        folder = self.offline_pilot(1000)
        summary = read(folder / "summary.json")
        self.assertEqual(summary["overall"]["successful"], 2)
        self.assertEqual(summary["known_returned_tokens"], 105)
        self.assertEqual(summary["overall"]["total_tokens"], 60)
        self.assertEqual(summary["overall"]["failed"], 0)
        rows = read(folder / "results.json")
        self.assertTrue(all(all(row["validation"].values()) for row in rows))
        self.assertTrue(all(row["usage"]["reasoning_tokens"] == 6 for row in rows))
        self.assertTrue(all(row["phase"]["tokens_to_first_query"] == 15 for row in rows))

    def test_soft_budget_stop_keeps_failed_and_unstarted_trials(self):
        folder = self.offline_pilot(45)
        summary = read(folder / "summary.json")
        self.assertEqual(summary["overall"]["planned"], 2)
        self.assertEqual(summary["overall"]["failed"], 1)
        self.assertEqual(summary["overall"]["unstarted"], 1)
        self.assertIsNone(summary["overall"]["total_tokens"])
        self.assertEqual(summary["known_returned_tokens"], 45)
        self.assertTrue((folder / "interrupted.json").exists())
        self.assertEqual(len(read(folder / "phase_audit.json")["trials"]), 2)


if __name__ == "__main__":
    unittest.main()
