from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from agentip.config import ROOT, load_config
from agentip.environment import interpreter
from scripts.compare_brief_notice import COMMON_NOTICE, StudyClient, measured_notice


class BriefNoticeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="brief-notice-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.seed, self.workspace = self.root / "seed", self.root / "workspace"
        self.seed.mkdir()
        for name in ("series.csv", "build_plot.py", "write_report.py"):
            shutil.copy2(ROOT / "examples/environment_resume" / name, self.seed / name)
        (self.seed / "plot.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
        shutil.copytree(self.seed, self.workspace)

    def test_real_target_probe_and_single_notice_across_requests(self):
        config = replace(load_config(), api_key="unit-test-not-a-key", model="test", enable_thinking=False)
        client = StudyClient(config, self.root / "unused.jsonl", {"used": 0, "limit": 10},
                             (self.seed, self.workspace, interpreter("b")))
        messages = [{"role": "user", "content": COMMON_NOTICE}]
        client.payload(messages, [])
        notice = json.loads((self.root / "notice.json").read_text())
        self.assertFalse(notice["facts"]["matplotlib_discoverable"])
        self.assertEqual(notice["facts"]["imports_ok"], ["csv", "decimal", "json"])
        messages.append({"role": "assistant", "content": "继续"})
        client.payload(messages, [])
        self.assertEqual(sum(notice["text"] in m["content"] for m in messages), 1)
        self.assertNotIn("158.50", notice["text"])

    def test_changed_input_cannot_be_reported_as_unchanged(self):
        with (self.workspace / "series.csv").open("a") as handle:
            handle.write("2026-04,100.00\n")
        with self.assertRaisesRegex(ValueError, "files changed"):
            measured_notice(self.seed, self.workspace, interpreter("b"))

    def test_nonstandard_report_dependency_rejected(self):
        for directory in (self.seed, self.workspace):
            with (directory / "write_report.py").open("a") as handle:
                handle.write("\nimport matplotlib\n")
        with self.assertRaisesRegex(ValueError, "dependencies changed"):
            measured_notice(self.seed, self.workspace, interpreter("b"))


if __name__ == "__main__":
    unittest.main()
