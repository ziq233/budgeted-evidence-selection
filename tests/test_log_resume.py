from pathlib import Path
import shutil
import tempfile
import unittest

from agentip.environment import interpreter
from agentip.tools import ToolExecutor
from scripts.compare_log_resume import EXAMPLES, INPUTS, OLD_INDEX, NEW_INDEX, measured_notice, validate


class LogResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="log-resume-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.seed = self.root / "seed"
        self.seed.mkdir()
        for name in INPUTS:
            shutil.copy2(EXAMPLES / name, self.seed / name)
        result = ToolExecutor(interpreter("b"), self.seed, 30).run_command(["python", "build_index.py"])
        self.assertEqual(result["exit_code"], 0, result)
        self.workspace = self.root / "workspace"
        shutil.copytree(self.seed, self.workspace)
        self.executor = ToolExecutor(interpreter("b"), self.workspace, 30)

    def move_index(self):
        (self.workspace / NEW_INDEX).parent.mkdir(parents=True)
        shutil.move(self.workspace / OLD_INDEX, self.workspace / NEW_INDEX)

    def test_same_path_query_and_independent_validation(self):
        text, evidence = measured_notice(self.seed, self.workspace)
        self.assertEqual(evidence["current_index"], OLD_INDEX)
        result = self.executor.run_command(["python", "query_errors.py"])
        self.assertEqual(result["exit_code"], 0)
        checks, errors = validate(self.workspace, self.seed, OLD_INDEX)
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(errors, [])
        (self.workspace / "incident_summary.json").write_text('{"total_errors": 99}')
        self.assertFalse(validate(self.workspace, self.seed, OLD_INDEX)[0]["result_correct"])

    def test_old_path_fails_new_path_succeeds_without_rebuilding(self):
        self.move_index()
        old = self.executor.run_command(["python", "query_errors.py"])
        self.assertNotEqual(old["exit_code"], 0)
        self.assertIn("FileNotFoundError", old["stderr"])
        self.assertFalse((self.workspace / "incident_summary.json").exists())
        text, evidence = measured_notice(self.seed, self.workspace)
        self.assertIn(NEW_INDEX, text)
        self.assertEqual(evidence["database_rows_read"], 0)
        result = self.executor.run_command(["python", "query_errors.py", "--db", NEW_INDEX])
        self.assertEqual(result["exit_code"], 0)
        self.assertTrue(all(validate(self.workspace, self.seed, NEW_INDEX)[0].values()))

    def test_ambiguous_match_is_rejected(self):
        self.move_index()
        shutil.copy2(self.workspace / NEW_INDEX, self.workspace / "duplicate.sqlite3")
        with self.assertRaisesRegex(ValueError, "found 2"):
            measured_notice(self.seed, self.workspace)


if __name__ == "__main__":
    unittest.main()
