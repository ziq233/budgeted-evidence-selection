import contextlib
import io
from pathlib import Path
import shutil
import tempfile
import unittest

from agentip.config import ROOT
from agentip.environment import interpreter
from agentip.tools import ToolExecutor
from scripts.compare_environment_resume import digest, validate_outputs
from test_agentip import tool


class EnvironmentStudyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="agentip-study-test-")
        self.addCleanup(folder.cleanup)
        self.workspace = Path(folder.name)
        for path in (ROOT / "examples/environment_resume").iterdir():
            shutil.copy2(path, self.workspace / path.name)
        self.source = ROOT / "examples/environment_resume/series.csv"
        self.initial = {p.name: digest(p) for p in self.workspace.iterdir()}

    def execute(self, environment, script):
        return ToolExecutor(interpreter(environment), self.workspace, 30).execute(
            tool("run_command", {"argv": ["python", script]}))

    def test_real_plot_in_a_then_report_in_b_passes_independent_verifier(self):
        plot = self.execute("a", "build_plot.py")
        self.assertTrue(plot["ok"], plot)
        self.initial["plot.svg"] = digest(self.workspace / "plot.svg")
        report = self.execute("b", "write_report.py")
        self.assertTrue(report["ok"], report)
        checks, errors = validate_outputs(self.workspace, self.initial, self.source)
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(errors, [])
        (self.workspace / "summary.json").write_text("invalid json")
        checks, errors = validate_outputs(self.workspace, self.initial, self.source)
        self.assertFalse(checks["summary_correct"])
        self.assertTrue(errors[0].startswith("invalid_summary_json:"))

    def test_missing_next_dependency_remains_real_failure(self):
        result = self.execute("b", "build_plot.py")
        self.assertFalse(result["ok"])
        self.assertIn("ModuleNotFoundError", result["stderr"])
        self.assertFalse((self.workspace / "plot.svg").exists())
        checks, _ = validate_outputs(self.workspace, self.initial, self.source)
        self.assertFalse(checks["plot_valid"])
        self.assertFalse(checks["summary_correct"])
        self.assertFalse(checks["html_correct"])


if __name__ == "__main__":
    unittest.main()
