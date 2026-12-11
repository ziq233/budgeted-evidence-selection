import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentip.config import ROOT
from agentip.environment import interpreter
from agentip.eee.detector import requirements, detect, parse_script
from agentip.eee.analysis import analyze, compare_facts, scope
from agentip.eee.protocol import encode, encode_facts
from agentip.runtime import Experiment, fork_run
from test_agentip import config, response, tool, ScriptedClient


def history(calls):
    messages = []
    for call in calls:
        messages.extend([{"role": "assistant", "content": None, "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": call["id"], "content": '{"ok":true}'}])
    return messages


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="agentip-eee-test-")
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name)
        (self.workspace / "clean.py").write_text('import csv\nwith open("raw.csv") as f:\n    rows = f.read()\nwith open("cleaned.csv", "w") as f:\n    f.write(rows)\n')
        (self.workspace / "summary.py").write_text('import json\nwith open("cleaned.csv") as f:\n    rows = f.read()\nwith open("summary.json", "w") as f:\n    f.write(json.dumps(rows))\n')
        (self.workspace / "raw.csv").write_text("amount\n10\n")
        (self.workspace / "cleaned.csv").write_text("amount\n10\n")
        (self.workspace / "summary.json").write_text('"amount\\n10\\n"')
        self.messages = history([
            tool("read_file", {"path": "summary.py"}, "read-summary"),
            tool("run_command", {"argv": ["python", "clean.py"]}, "run-clean"),
        ])

    def facts(self, plan, environment="a"):
        return detect(plan, interpreter(environment), self.workspace)["facts"]

    def test_scope_uses_recent_calls_not_all_installed_packages(self):
        messages = history([tool("run_command", {"argv": ["python", "-c", "import matplotlib"]}, "old")]) + self.messages
        plan = requirements(messages, self.workspace, limit=2)
        self.assertEqual(plan["modules"], ["csv", "json"])
        self.assertEqual(plan["call_ids"], ["read-summary", "run-clean"])
        self.assertEqual(plan["history_total"], 3)
        self.assertNotIn("matplotlib", self.facts(plan, "b")["modules"])

    def test_input_change_invalidates_unchanged_output_and_downstream(self):
        plan = requirements(self.messages, self.workspace)
        old = self.facts(plan)
        (self.workspace / "raw.csv").write_text("amount\n20\n")
        current = self.facts(plan, "b")
        impact = analyze(plan, plan, old, current)
        self.assertIn("cleaned.csv", impact["files_unchanged"])
        self.assertIn("cleaned.csv", impact["stale_outputs"])
        self.assertEqual(impact["affected_steps"]["clean.py"]["action"], "recompute")
        self.assertEqual(impact["affected_steps"]["summary.py"]["action"], "recompute")
        self.assertIn("summary.json", impact["stale_outputs"])

    def test_missing_planned_output_is_affected_but_not_an_existing_stale_result(self):
        plan = requirements(self.messages, self.workspace)
        old = self.facts(plan)
        (self.workspace / "raw.csv").write_text("amount\n20\n")
        current = self.facts(plan, "b")
        current["files"]["summary.json"] = {"exists": False}
        impact = analyze(plan, plan, old, current)
        self.assertIn("summary.json", impact["affected_steps"]["summary.py"]["outputs"])
        self.assertNotIn("summary.json", impact["stale_outputs"])

    def test_changed_script_preserves_previous_output_dependencies(self):
        plan = requirements(self.messages, self.workspace)
        old = self.facts(plan)
        (self.workspace / "clean.py").write_text('open("different.csv", "w").write("new")\n')
        latest = requirements(self.messages, self.workspace)
        query = dict(latest)
        query["files"] = sorted(set(plan["files"]) | set(latest["files"]))
        impact = analyze(plan, latest, old, self.facts(query, "b"))
        self.assertIn("cleaned.csv", impact["stale_outputs"])
        self.assertIn("summary.py", impact["affected_steps"])

    def test_unrelated_changes_do_not_invalidate_relevant_results(self):
        plan = requirements(self.messages, self.workspace)
        old = self.facts(plan)
        (self.workspace / "unrelated.txt").write_text("changed")
        impact = analyze(plan, plan, old, self.facts(plan, "b"))
        self.assertEqual(impact["affected_steps"], {})
        self.assertEqual(impact["stale_outputs"], [])
        self.assertNotIn("unrelated.txt", plan["files"])
        self.assertFalse(impact["runtime_changed"])

    def test_missing_module_identifies_affected_script(self):
        (self.workspace / "plot.py").write_text("import matplotlib.pyplot as plt\n")
        messages = history([tool("read_file", {"path": "plot.py"}, "read-plot")])
        plan = requirements(messages, self.workspace)
        impact = analyze(plan, plan, self.facts(plan), self.facts(plan, "b"))
        self.assertEqual(impact["modules_missing"], ["matplotlib"])
        self.assertEqual(impact["execution_checks"]["plot.py"]["action"], "dependency_required")
        self.assertEqual(impact["affected_steps"], {})

    def test_version_change_requires_verification_not_incompatibility_claim(self):
        (self.workspace / "plot.py").write_text("import matplotlib\n")
        plan = requirements(history([tool("read_file", {"path": "plot.py"})]), self.workspace)
        old = self.facts(plan)
        current = copy.deepcopy(old)
        current["modules"]["matplotlib"]["version"] = "999.0"
        impact = analyze(plan, plan, old, current)
        self.assertEqual(impact["execution_checks"]["plot.py"]["action"], "revalidate")
        self.assertFalse(impact["scope"]["compatibility_proven"])

    def dependency_pipeline(self):
        # The optional package is used only by the producer. The consumer can
        # read the previously generated CSV without that package installed.
        path = self.workspace / "clean.py"
        path.write_text("import matplotlib\n" + path.read_text())
        plan = requirements(self.messages, self.workspace)
        return plan, self.facts(plan)

    def test_missing_producer_package_does_not_invalidate_existing_results(self):
        plan, old = self.dependency_pipeline()
        current = self.facts(plan, "b")
        impact = analyze(plan, plan, old, current)
        self.assertEqual(impact["affected_steps"], {})
        self.assertEqual(impact["stale_outputs"], [])
        self.assertEqual(set(impact["execution_checks"]), {"clean.py"})
        self.assertEqual(impact["execution_checks"]["clean.py"]["action"], "dependency_required")
        # Verify the unchanged consumer really can run in B; no substitution
        # for the missing producer dependency is involved.
        import subprocess
        from agentip.environment import child_environment
        result = subprocess.run([str(interpreter("b")), "summary.py"], cwd=self.workspace,
                                env=child_environment(interpreter("b"), self.workspace),
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.workspace / "summary.json").read_text()), "amount\n10\n")

    def test_changed_input_and_missing_package_report_both_independently(self):
        plan, old = self.dependency_pipeline()
        (self.workspace / "raw.csv").write_text("amount\n20\n")
        impact = analyze(plan, plan, old, self.facts(plan, "b"))
        self.assertEqual(impact["stale_outputs"], ["cleaned.csv", "summary.json"])
        self.assertEqual(impact["affected_steps"]["clean.py"]["action"], "recompute")
        self.assertEqual(impact["execution_checks"]["clean.py"]["action"], "dependency_required")
        self.assertNotIn("summary.py", impact["execution_checks"])

    def test_dependency_version_change_does_not_propagate_to_csv_consumer(self):
        plan, old = self.dependency_pipeline()
        current = copy.deepcopy(old)
        current["modules"]["matplotlib"]["version"] = "999.0"
        impact = analyze(plan, plan, old, current)
        self.assertEqual(impact["affected_steps"], {})
        self.assertEqual(impact["stale_outputs"], [])
        self.assertEqual(set(impact["execution_checks"]), {"clean.py"})
        self.assertEqual(impact["execution_checks"]["clean.py"]["action"], "revalidate")

    def test_runtime_change_requires_execution_review_not_blanket_recomputation(self):
        plan = requirements(self.messages, self.workspace)
        old = self.facts(plan)
        current = copy.deepcopy(old)
        current["python"]["version"] = "3.14.0"
        impact = analyze(plan, plan, old, current)
        self.assertTrue(impact["runtime_changed"])
        self.assertEqual(impact["affected_steps"], {})
        self.assertEqual(impact["stale_outputs"], [])
        self.assertEqual(set(impact["execution_checks"]), {"clean.py", "summary.py"})
        self.assertTrue(all(step["action"] == "revalidate" for step in impact["execution_checks"].values()))

    def test_removed_import_does_not_block_new_script_but_code_change_invalidates(self):
        plan, old = self.dependency_pipeline()
        path = self.workspace / "clean.py"
        path.write_text(path.read_text().removeprefix("import matplotlib\n"))
        latest = requirements(self.messages, self.workspace)
        query = dict(latest)
        query["modules"] = sorted(set(plan["modules"]) | set(latest["modules"]))
        impact = analyze(plan, latest, old, self.facts(query, "b"))
        self.assertEqual(impact["modules_missing"], ["matplotlib"])
        self.assertEqual(impact["execution_checks"], {})
        self.assertIn("cleaned.csv", impact["stale_outputs"])

    def test_changed_script_and_missing_input_invalidate(self):
        plan = requirements(self.messages, self.workspace)
        old = self.facts(plan)
        current = copy.deepcopy(old)
        current["files"]["clean.py"]["sha256"] = "changed"
        current["files"]["raw.csv"] = {"exists": False}
        impact = analyze(plan, plan, old, current)
        causes = impact["affected_steps"]["clean.py"]["causes"]
        self.assertIn("file:raw.csv", causes)
        self.assertIn("file:clean.py", causes)

    def test_dynamic_requirements_are_explicit_unknowns(self):
        result = parse_script('import importlib,sys\nx=importlib.import_module(sys.argv[1])\nopen(sys.argv[2])\n', "dynamic.py")
        self.assertTrue(any(item.startswith("dynamic_code_or_import") for item in result["unknown"]))
        self.assertTrue(any(item.startswith("dynamic_file_access") for item in result["unknown"]))
        self.assertTrue(any(item.startswith("argument_or_environment") for item in result["unknown"]))

    def test_pathlib_literals_and_keyword_open(self):
        result = parse_script('from pathlib import Path\nPath("in.txt").read_text()\nPath("out.txt").write_text("x")\nopen(file="more.txt",mode="w")\n', "paths.py")
        self.assertEqual(result["inputs"], ["in.txt"])
        self.assertEqual(result["outputs"], ["more.txt", "out.txt"])

    def test_local_import_is_tracked_but_not_claimed_fully_analyzed(self):
        (self.workspace / "helper.py").write_text("import matplotlib\n")
        (self.workspace / "main.py").write_text("import helper\n")
        plan = requirements(history([tool("read_file", {"path": "main.py"})]), self.workspace)
        self.assertIn("helper.py", plan["files"])
        self.assertIn("local_import_requires_review:helper.py", plan["steps"]["main.py"]["unknown"])

    def test_probe_failure_is_not_converted_to_unknown_or_success(self):
        plan = requirements(self.messages, self.workspace)
        with patch("agentip.eee.detector.subprocess.run", return_value=type("Result", (), {"returncode": 1, "stderr": "probe failed"})()):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                self.facts(plan)

    def test_protocol_is_compact_versioned_and_no_hash_dump(self):
        plan = requirements(self.messages, self.workspace)
        old, current = self.facts(plan), self.facts(plan, "b")
        protocol = encode(analyze(plan, plan, old, current), current)
        payload = json.loads(protocol.split("\n", 1)[1])
        self.assertEqual(payload["version"], "environment/2")
        self.assertNotIn("sha256", protocol)
        self.assertNotIn("matplotlib", protocol)
        self.assertLess(len(protocol), len(json.dumps({"before": old, "current": current})))

    def test_protocol_overflow_errors_instead_of_silent_truncation(self):
        plan = requirements(self.messages, self.workspace)
        facts = self.facts(plan)
        impact = analyze(plan, plan, facts, facts)
        impact["unknown"] = ["x" * 9000]
        with self.assertRaisesRegex(ValueError, "未自动截断"):
            encode(impact, facts)

    def test_facts_protocol_has_identical_measurements_without_step_advice(self):
        plan, old = self.dependency_pipeline()
        current = self.facts(plan, "b")
        facts = json.loads(encode_facts(compare_facts(old, current), current, scope(plan)).split("\n", 1)[1])
        full = json.loads(encode(analyze(plan, plan, old, current), current).split("\n", 1)[1])
        self.assertEqual(facts["level"], "facts")
        self.assertEqual(full["level"], "analysis")
        for key, value in facts.items():
            if key != "level":
                self.assertEqual(full[key], value)
        self.assertNotIn("execution_checks", facts)
        self.assertIn("execution_checks", full)

    def test_facts_resume_does_not_call_impact_analyzer(self):
        runs = self.workspace / "runs"
        calls = [tool("read_file", {"path": "summary.py"}, "view"),
                 tool("run_command", {"argv": ["python", "clean.py"]}, "clean")]
        runner = Experiment(config(), runs, ScriptedClient([response([call]) for call in calls]))
        with contextlib.redirect_stdout(io.StringIO()):
            runner.start("seed", interpreter("a"), "test", [self.workspace / name for name in ("raw.csv", "clean.py", "summary.py")],
                         pause_after_file="cleaned.csv", capture_requirements=True)
        fork_run(runs, "seed", "facts")
        client = ScriptedClient([response(content="Test fixture only.")])
        with patch("agentip.runtime.analyze", side_effect=AssertionError("facts must not analyze impacts")):
            result = Experiment(config(), runs, client).resume("facts", interpreter("b"), "facts")
        self.assertEqual(result["segment"]["model_calls"], 1)
        self.assertIn('"level":"facts"', client.requests[0][-1]["content"])
        self.assertNotIn("execution_checks", client.requests[0][-1]["content"])
        events = [json.loads(line) for line in (runs / "facts" / "events.jsonl").read_text().splitlines()]
        check = next(event for event in events if event["kind"] == "facts_check")
        self.assertIsNone(check["analysis"])
        self.assertFalse(any(event["kind"] == "eee_check" for event in events))

    def test_e3_resume_uses_no_additional_model_for_analysis(self):
        runs = self.workspace / "runs"
        calls = [tool("read_file", {"path": "summary.py"}, "view"),
                 tool("run_command", {"argv": ["python", "clean.py"]}, "clean")]
        seed_client = ScriptedClient([response([call]) for call in calls])
        runner = Experiment(config(), runs, seed_client)
        with contextlib.redirect_stdout(io.StringIO()):
            result = runner.start("seed", interpreter("a"), "test", [self.workspace / name for name in ("raw.csv", "clean.py", "summary.py")],
                                  pause_after_file="cleaned.csv", capture_requirements=True)
        self.assertEqual(result["status"], "paused")
        fork_run(runs, "seed", "resumed")
        (runs / "resumed" / "workspace" / "raw.csv").write_text("amount\n20\n")
        client = ScriptedClient([response(content="Test fixture: inspect injected protocol only.")])
        result = Experiment(config(), runs, client).resume("resumed", interpreter("b"), "eee")
        self.assertEqual(result["segment"]["model_calls"], 1)
        self.assertEqual(len(client.requests), 1)
        self.assertIn('"stale_outputs"', client.requests[0][-1]["content"])
        events = [json.loads(line) for line in (runs / "resumed" / "events.jsonl").read_text().splitlines()]
        check = next(event for event in events if event["kind"] == "eee_check")
        self.assertEqual(check["analyzer_model_calls"], 0)
        self.assertEqual(check["observation"]["probe_processes"], 1)


if __name__ == "__main__":
    unittest.main()
