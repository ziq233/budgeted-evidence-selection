"""Offline content-study checks; all HTTP responses use an in-memory transport."""
from contextlib import redirect_stdout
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
from urllib.error import HTTPError
import venv

from agentip.config import Config
from scripts.compare_notice_content import (
    COMMON_NOTICE, EVIDENCE_KEYS, EXAMPLES, HASH_SENTENCE, INPUTS, MODEL, MODES,
    NEW_INDEX, OLD_INDEX, ContentClient, audit_content, measured_notice, read,
    run_study, trial_plan,
)

CONFIG = Config(api_key="offline-content-test", base_url="https://offline.invalid/v1",
                model="unused-config-model", enable_thinking=False, timeout_seconds=5,
                max_rounds=14, command_timeout_seconds=20, packages=[])


class OfflineTransport:
    def __init__(self, number, fail=False, http_failure=False):
        self.number, self.calls, self.fail, self.http_failure = number, 0, fail, http_failure

    def open(self, request, timeout):
        payload = json.loads(request.data)
        assert payload["model"] == MODEL
        assert payload["enable_thinking"] is True
        assert payload["temperature"] == 0
        assert payload["max_tokens"] == 8192
        assert payload["stream"] is False
        if self.fail:
            if self.http_failure:
                raise HTTPError(request.full_url, 503, "Offline HTTP failure", {},
                                io.BytesIO(b'Intended offline HTTP failure'))
            raise OSError("Intended offline transport failure")
        if self.number < 2:
            name, arguments = [("read_file", {"path": "build_index.py"}),
                               ("read_file", {"path": "query_errors.py"}),
                               ("run_command", {"argv": ["python", "build_index.py"]})][self.calls]
        elif self.calls == 0:
            name, arguments = "run_command", {"argv": ["python", "query_errors.py", "--db", NEW_INDEX]}
        else:
            name, arguments = None, None
        self.calls += 1
        message = {"role": "assistant", "content": "Done" if name is None else None}
        if name:
            message["tool_calls"] = [{"id": f"offline-{self.number}-{self.calls}", "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(arguments)}}]
        body = {"model": MODEL, "choices": [{"message": message,
                "finish_reason": "tool_calls" if name else "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        return io.BytesIO(json.dumps(body).encode())


class NoticeContentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="notice-content-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.seed = self.root / "seed"
        self.seed.mkdir()
        for name in INPUTS:
            shutil.copy2(EXAMPLES / name, self.seed / name)
        subprocess.run([sys.executable, "build_index.py"], cwd=self.seed, check=True, capture_output=True)

    def client(self, variant):
        target = self.root / variant
        workspace = target / "workspace"
        shutil.copytree(self.seed, workspace)
        (workspace / NEW_INDEX).parent.mkdir(parents=True)
        shutil.move(workspace / OLD_INDEX, workspace / NEW_INDEX)
        return ContentClient(CONFIG, target / "api.jsonl", {"used": 0, "limit": 1000},
                             variant, (self.seed, workspace)), target

    def test_single_sentence_contrast_same_detector_and_single_injection(self):
        notices = {}
        with patch("scripts.compare_notice_content.measured_notice", wraps=measured_notice) as detector:
            for variant in MODES:
                client, target = self.client(variant)
                messages = [{"role": "user", "content": COMMON_NOTICE}]
                first = deepcopy(client.payload(messages, []))
                if variant == "baseline":
                    self.assertFalse((target / "notice.json").exists())
                    self.assertEqual(first["messages"][-1]["content"], COMMON_NOTICE)
                else:
                    notice = read(target / "notice.json")
                    notices[variant] = notice
                    self.assertEqual(notice["database_rows_read"], 0)
                    self.assertEqual(first["messages"][-1]["content"], COMMON_NOTICE + "\n" + notice["text"])
                messages.append({"role": "assistant", "content": "Continue"})
                client.payload(messages, [])
                if variant != "baseline":
                    self.assertEqual(sum(str(m["content"]).count(notice["text"]) for m in messages), 1)
            self.assertEqual(detector.call_count, 3)
        only, hashed, legacy = (notices[mode] for mode in MODES[1:])
        self.assertEqual(hashed["text"], only["text"] + HASH_SENTENCE)
        self.assertNotIn("SHA-256", only["text"])
        self.assertEqual(legacy["text"], legacy["legacy_text"])
        self.assertEqual({key: only[key] for key in EVIDENCE_KEYS}, {key: hashed[key] for key in EVIDENCE_KEYS})
        self.assertEqual({key: only[key] for key in EVIDENCE_KEYS}, {key: legacy[key] for key in EVIDENCE_KEYS})

    def test_detector_needs_only_file_identity_not_sqlite_records(self):
        # Not a valid database: a detector that opened SQL tables would fail here.
        (self.seed / OLD_INDEX).write_bytes(b"identical opaque artifact, not SQLite records")
        client, target = self.client("path_only")
        client.payload([{"role": "user", "content": COMMON_NOTICE}], [])
        evidence = read(target / "notice.json")
        self.assertEqual(evidence["database_rows_read"], 0)
        self.assertEqual(evidence["current_index"], NEW_INDEX)

    def test_ambiguous_index_is_an_explicit_error(self):
        client, target = self.client("path_only")
        shutil.copy2(target / "workspace" / NEW_INDEX, target / "workspace/duplicate.sqlite3")
        with self.assertRaisesRegex(ValueError, "found 2"):
            client.payload([{"role": "user", "content": COMMON_NOTICE}], [])
        self.assertFalse((target / "notice.json").exists())

    def test_four_block_rotation_balances_every_position(self):
        plan = trial_plan()
        self.assertEqual(len(plan), 16)
        self.assertEqual(len({row["name"] for row in plan}), 16)
        self.assertEqual({row["scenario"] for row in plan}, {"relocated"})
        for mode in MODES:
            self.assertEqual(sorted(row["position_in_block"] for row in plan if row["mode"] == mode), [0, 1, 2, 3])
        for block in range(4):
            self.assertEqual([row["mode"] for row in plan if row["block"] == block], list(MODES[block:] + MODES[:block]))

    def offline_study(self, limit=1000, fail=False, fail_client=2, http_failure=False):
        clients, original_builder = [], venv.EnvBuilder

        def opener(*args):
            transport = OfflineTransport(len(clients), fail=fail and len(clients) == fail_client,
                                         http_failure=http_failure)
            clients.append(transport)
            return transport

        folder = self.root / "study"
        with patch("scripts.compare_notice_content.load_config", return_value=CONFIG), \
                patch("scripts.compare_brief_notice.build_opener", side_effect=opener), \
                patch("scripts.compare_notice_content.venv.EnvBuilder", side_effect=lambda **kw: original_builder(with_pip=False)), \
                redirect_stdout(io.StringIO()):
            if fail:
                error_type = RuntimeError if http_failure else OSError
                error_text = "HTTP 503" if http_failure else "Intended offline transport failure"
                with self.assertRaisesRegex(error_type, error_text):
                    run_study(folder, token_limit=limit)
            elif limit < 570:
                with self.assertRaisesRegex(RuntimeError, "budget reached"):
                    run_study(folder, token_limit=limit)
            else:
                run_study(folder, token_limit=limit)
        return folder

    def test_complete_offline_study_uses_real_tools_and_existing_collector(self):
        folder = self.offline_study()
        summary = read(folder / "summary.json")
        self.assertEqual(summary["overall"]["successful"], 16)
        self.assertEqual(summary["known_returned_tokens"], 570)
        self.assertEqual(summary["overall"]["total_tokens"], 480)
        self.assertEqual(summary["audit_errors"], [])
        self.assertTrue(all(group["planned"] == 0 for group in summary["groups"]["same"].values()))
        self.assertEqual(set(summary["groups"]["relocated"]), set(MODES))
        audit = read(folder / "content_audit.json")
        self.assertEqual(audit["errors"], [])
        self.assertEqual(len(audit["trials"]), 16)
        self.assertTrue(all(row["audit_status"] == "verified" for row in audit["trials"]))
        rows = read(folder / "results.json")
        self.assertTrue(all(all(row["validation"].values()) for row in rows))
        # The content audit catches a changed template even when files/results remain valid.
        trial = next(row for row in rows if row["mode"] == "path_only")
        notice_path = folder / trial["name"] / "notice.json"
        notice = read(notice_path)
        notice["text"] += HASH_SENTENCE
        notice_path.write_text(json.dumps(notice))
        self.assertTrue(audit_content(folder)["errors"])

    def test_soft_stop_preserves_failed_and_all_unstarted_trials(self):
        folder = self.offline_study(limit=90)
        summary = read(folder / "summary.json")
        self.assertEqual(summary["overall"]["failed"], 1)
        self.assertEqual(summary["overall"]["unstarted"], 15)
        self.assertEqual(summary["known_returned_tokens"], 90)
        self.assertIsNone(summary["overall"]["total_tokens"])
        self.assertEqual(len(read(folder / "results.json")), 16)
        self.assertEqual(len(read(folder / "content_audit.json")["trials"]), 16)
        self.assertTrue((folder / "interrupted.json").exists())

    def test_api_failure_preserves_unknown_usage_without_retry(self):
        folder = self.offline_study(fail=True)
        summary = read(folder / "summary.json")
        self.assertEqual(summary["overall"]["failed"], 1)
        self.assertEqual(summary["overall"]["unstarted"], 15)
        self.assertEqual(summary["overall"]["unknown_usage_requests"], 1)
        self.assertIsNone(summary["overall"]["total_tokens"])
        failed = next(row for row in read(folder / "results.json") if row["status"] == "failed")
        self.assertEqual(failed["usage"]["api_attempts"], 1)
        self.assertEqual(summary["known_returned_tokens"], 90)

    def test_http_failure_after_notice_retains_notice_error_and_unknown_usage(self):
        folder = self.offline_study(fail=True, fail_client=3, http_failure=True)
        summary = read(folder / "summary.json")
        self.assertEqual(summary["overall"]["successful"], 1)
        self.assertEqual(summary["overall"]["failed"], 1)
        self.assertEqual(summary["overall"]["unstarted"], 14)
        self.assertIsNone(summary["overall"]["total_tokens"])
        failed = next(row for row in read(folder / "results.json") if row["status"] == "failed")
        self.assertEqual(failed["mode"], "path_only")
        self.assertEqual(failed["usage"]["api_attempts"], 1)
        self.assertEqual(failed["usage"]["unknown_usage_requests"], 1)
        self.assertTrue((folder / failed["name"] / "notice.json").exists())
        api = json.loads((folder / failed["name"] / "resume_api.jsonl").read_text())
        self.assertIn("HTTP 503", api["error"])
        self.assertEqual(read(folder / "content_audit.json")["errors"], [])

    def test_seed_failure_keeps_all_sixteen_trials_unstarted(self):
        folder = self.offline_study(fail=True, fail_client=0)
        summary = read(folder / "summary.json")
        self.assertEqual(summary["overall"]["started"], 0)
        self.assertEqual(summary["overall"]["unstarted"], 16)
        self.assertIsNone(summary["seeds"]["seed-1"]["usage"]["total_tokens"])
        self.assertEqual(summary["seeds"]["seed-1"]["usage"]["unknown_usage_requests"], 1)
        self.assertEqual(len(read(folder / "results.json")), 16)
        self.assertEqual(len(read(folder / "content_audit.json")["trials"]), 16)
        self.assertTrue((folder / "interrupted.json").exists())


if __name__ == "__main__":
    unittest.main()
