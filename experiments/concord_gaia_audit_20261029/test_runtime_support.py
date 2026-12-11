"""Offline checks of the native-runtime injection and scoring boundary."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from are.simulation.agents.llm.llm_engine import LLMEngine
from are.simulation.agents.agent_log import LLMInputLog
from are.simulation.agents.multimodal import Attachment
from are.simulation.agents.are_simulation_agent_config import LLMEngineConfig
from are.simulation.apps import AgentUserInterface, SystemApp
from are.simulation.scenarios.scenario import Scenario
from are.simulation.scenarios.validation_result import ScenarioValidationResult
from are.simulation.environment import Environment
from are.simulation.exceptions import FatalError
from are.simulation.tool_utils import OperationType
from are.simulation.types import (
    Action, CapabilityTag, CompletedEvent, EnvironmentState, EventType, EventMetadata, Event,
)
from are.simulation.validation.configs import GraphPerEventJudgeConfig
from are.simulation.validation.judge import GraphPerEventJudge

from experiments.concord_gaia_audit_20261029 import runtime_support as runtime


class NeverCalledEngine(LLMEngine):
    def chat_completion(self, *args, **kwargs):
        raise AssertionError("Runtime support tests must not generate model output")


class RuntimeSupportTest(unittest.TestCase):
    def setUp(self):
        self.agent = NeverCalledEngine("audit-agent")
        self.judge = NeverCalledEngine("audit-judge")
        self.config = runtime.build_runner_config(
            model=self.agent.model_name,
            judge_model=self.judge.model_name,
            output_dir="/tmp/are-offline-unit-check",
        )

    def test_engine_injection_rejects_mock_and_model_mismatch(self):
        builder = runtime.InjectedEngineBuilder(self.agent)
        engine_config = LLMEngineConfig(model_name="audit-agent")
        self.assertIs(builder.create_engine(engine_config), self.agent)
        with self.assertRaises(ValueError):
            builder.create_engine(engine_config, mock_responses=[])
        with self.assertRaises(ValueError):
            builder.create_engine(LLMEngineConfig(model_name="other"))

    def test_config_keeps_native_clock_and_limits(self):
        self.assertEqual(self.config.simulated_generation_time_mode, "measured")
        self.assertIsNone(self.config.max_turns)
        self.assertEqual(self.config.max_scenario_duration, 1800)
        self.assertEqual(self.config.max_time_scenario_duration, 420)
        self.assertIsNone(self.config.env_events_config)
        self.assertIsNone(self.config.tool_augmentation_config)
        self.assertFalse(self.config.oracle)
        self.assertFalse(self.config.judge_only)

    def test_native_import_and_online_judge_are_preserved(self):
        for tags, expected_duration in (([], 1800), ([CapabilityTag.Time], 420)):
            scenario = SimpleNamespace(tags=tags, judge=object())
            with patch.object(runtime, "JsonScenarioImporter") as importer_cls, patch.object(
                runtime, "preprocess_scenario"
            ) as preprocess:
                importer = importer_cls.return_value
                importer.import_from_json_to_benchmark.return_value = (scenario, [], [])
                actual = runtime.load_original_scenario(
                    "unchanged dataset bytes", config=self.config, judge_engine=self.judge
                )
                importer.import_from_json_to_benchmark.assert_called_once_with(
                    "unchanged dataset bytes", load_completed_events=False
                )
                self.assertIs(actual, scenario)
                kwargs = preprocess.call_args.kwargs
                self.assertIs(kwargs["judge_config"].engine, self.judge)
                self.assertEqual(kwargs["max_scenario_duration"], expected_duration)
                self.assertFalse(kwargs["offline_validation"])

    def test_preprocess_failure_is_not_repaired(self):
        with patch.object(runtime, "JsonScenarioImporter") as importer_cls, patch.object(
            runtime, "preprocess_scenario", side_effect=FileNotFoundError("missing source")
        ):
            importer_cls.return_value.import_from_json_to_benchmark.return_value = (
                SimpleNamespace(tags=[]), [], []
            )
            with self.assertRaises(FileNotFoundError):
                runtime.load_original_scenario("raw", config=self.config, judge_engine=self.judge)

    def test_no_judge_cannot_be_reported_as_scored(self):
        with patch.object(runtime, "JsonScenarioImporter") as importer_cls, patch.object(
            runtime, "preprocess_scenario"
        ):
            importer_cls.return_value.import_from_json_to_benchmark.return_value = (
                SimpleNamespace(tags=[]), [], []
            )
            with self.assertRaisesRegex(ValueError, "official judge"):
                runtime.load_original_scenario("raw", config=self.config, judge_engine=self.judge)

    def test_failed_result_retains_exception_and_trace_is_required(self):
        result = ScenarioValidationResult(success=False, exception=ValueError("native error"))
        payload = runtime.result_payload(result)
        self.assertFalse(payload["success"])
        self.assertEqual(payload["exception_type"], "ValueError")
        with self.assertRaises(RuntimeError):
            runtime.require_exported_trace(result)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            result.export_path = str(path)
            with self.assertRaises(FileNotFoundError):
                runtime.require_exported_trace(result)
            path.write_text("{}", encoding="utf-8")
            self.assertEqual(runtime.require_exported_trace(result), path)

    def make_completed_event(self, value, *, event_type=EventType.AGENT):
        def read_item(item_id):
            return value

        return CompletedEvent(
            event_type=event_type,
            event_id="completed-one",
            event_time=123.0,
            action=Action(
                function=read_item,
                app=SimpleNamespace(name="PublicRecords"),
                args={"item_id": "record-1"},
                operation_type=OperationType.READ,
            ),
            metadata=EventMetadata(return_value=value),
        )

    def test_completed_record_copies_return_and_excludes_judging(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.jsonl"
            observer = runtime.CompletedCallObserver(path)
            observer.bind(Environment())
            original = {"values": ["before"]}
            observer.record(self.make_completed_event(original))
            original["values"].append("after")
            observer.record(self.make_completed_event("gold", event_type=EventType.VALIDATION))
            observer.finish()
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["return_value"], {"values": ["before"]})
            self.assertEqual(records[0]["arguments"], {"item_id": "record-1"})
            self.assertEqual(records[0]["initiator"], "AGENT")
            self.assertEqual(records[0]["sequence"], 1)
            self.assertFalse(records[0]["atomic_snapshot"])
            self.assertIsNone(records[0]["scope_version"])

    def test_external_failure_stops_native_environment_without_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = runtime.CompletedCallObserver(Path(directory) / "observations.jsonl")
            env = Environment()
            observer.bind(env)
            observer.stop_for_external_failure(ValueError("first transport failure"))
            observer.stop_for_external_failure(RuntimeError("later failure"))
            self.assertTrue(env.stop_event.is_set())
            self.assertEqual(env.state, EnvironmentState.FAILED)
            self.assertEqual(observer.failure["exception_type"], "ValueError")
            observer.finish()

    def test_unknown_return_type_is_explicit_instrumentation_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = runtime.CompletedCallObserver(Path(directory) / "observations.jsonl")
            env = Environment()
            observer.bind(env)
            with self.assertRaises(FatalError):
                observer.record(self.make_completed_event(object()))
            self.assertEqual(observer.failure["exception_type"], "TypeError")
            self.assertEqual(env.state, EnvironmentState.FAILED)
            observer.finish()

    def test_observed_runner_injects_before_run_and_restores_factory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.jsonl"
            observer = runtime.CompletedCallObserver(path)
            expected = ScenarioValidationResult(success=True)

            def native_run(instance, config, scenario):
                env = runtime.native_runner_module.Environment()
                # Do not run native notification processing in this offline unit test.
                with patch.object(Environment, "add_to_log") as native_log:
                    event = self.make_completed_event({"version": 2}, event_type=EventType.ENV)
                    env.add_to_log(event)
                    native_log.assert_called_once_with(event)
                return expected

            with patch.object(runtime.ScenarioRunner, "_run", new=native_run):
                runner = runtime.build_native_runner(self.agent, observer=observer)
                self.assertIs(runner._run(self.config, object()), expected)
            self.assertIs(runtime.native_runner_module.Environment, Environment)
            observer.finish()
            self.assertEqual(json.loads(path.read_text())["initiator"], "ENV")

    def test_observed_runner_restores_factory_on_native_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = runtime.CompletedCallObserver(Path(directory) / "observations.jsonl")
            with patch.object(runtime.ScenarioRunner, "_run", side_effect=ValueError("native")):
                runner = runtime.build_native_runner(self.agent, observer=observer)
                with self.assertRaisesRegex(ValueError, "native"):
                    runner._run(self.config, object())
            self.assertIs(runtime.native_runner_module.Environment, Environment)
            observer.finish()

    def test_paused_fatal_cleanup_exits_without_resuming_or_extra_tick(self):
        class NotifyingPauseEvent(threading.Event):
            def __init__(self):
                super().__init__()
                self.was_checked = threading.Event()

            def is_set(self):
                self.was_checked.set()
                return super().is_set()

        with tempfile.TemporaryDirectory() as directory:
            observer = runtime.CompletedCallObserver(Path(directory) / "observations.jsonl")
            captured = {}

            def native_run(instance, config, scenario):
                captured["env"] = runtime.native_runner_module.Environment()
                return ScenarioValidationResult(success=True)

            with patch.object(runtime.ScenarioRunner, "_run", new=native_run):
                runtime.build_native_runner(self.agent, observer=observer)._run(self.config, object())
            env = captured["env"]
            env.pause_event = NotifyingPauseEvent()
            env.pause_event.set()
            env.time_manager.pause()
            env.state = EnvironmentState.PAUSED
            env.thread = threading.Thread(target=env._time_based_loop, name="PausedNativeRegression")
            with patch.object(Environment, "tick") as native_tick:
                env.thread.start()
                self.assertTrue(env.pause_event.was_checked.wait(timeout=2))
                observer.stop_for_external_failure(ValueError("provider fatal"))
                observer.finish(join_timeout=3)
                native_tick.assert_not_called()
            self.assertFalse(env.thread.is_alive())
            self.assertTrue(env.time_manager.is_paused)
            self.assertEqual(env.state, EnvironmentState.FAILED)

    def test_cleanup_timeout_is_reported_with_diagnostics(self):
        release = threading.Event()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.jsonl"
            observer = runtime.CompletedCallObserver(path)
            env = Environment()
            observer.bind(env)
            env.thread = threading.Thread(target=release.wait, name="DeliberatelyBlocked")
            env.thread.start()
            try:
                with self.assertRaises(TimeoutError):
                    observer.finish(join_timeout=0.01)
                diagnostic = json.loads(path.with_suffix(".cleanup-error.json").read_text())
                self.assertEqual(diagnostic["exception_type"], "TimeoutError")
                self.assertEqual(diagnostic["thread_name"], "DeliberatelyBlocked")
            finally:
                release.set()
                env.thread.join(timeout=1)
                observer.finish()

    def test_entire_native_graph_judge_uses_injected_engine(self):
        judge = GraphPerEventJudge(GraphPerEventJudgeConfig(engine=self.judge))
        event_judge = judge.event_judges[EventType.AGENT]
        self.assertTrue(event_judge.tool_judges)
        self.assertIs(event_judge.config.engine, self.judge)
        for tool_judge in event_judge.tool_judges.values():
            soft = tool_judge.soft_judge
            self.assertIs(tool_judge.config.engine, self.judge)
            self.assertIs(soft.config.engine, self.judge)
            self.assertIs(soft.subtask_extractor.engine, self.judge)
            for checker in soft.llm_checkers.values():
                self.assertIs(checker.engine, self.judge)
                self.assertIs(checker.judge.engine, self.judge)

    def test_native_agent_log_preserves_attachment_and_message_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            observer = runtime.CompletedCallObserver(Path(directory) / "observations.jsonl")
            observer.bind(Environment())
            attachment = Attachment(base64_data="YWJj", mime="image/png", name="fixture")
            messages = [{"role": "user", "content": "Look", "attachments": [attachment]}]
            log = LLMInputLog(content=messages, timestamp=1, agent_id="offline")
            observer.record_agent_log(log)
            messages[0]["content"] = "Changed after callback"
            observer.finish()
            record = json.loads((Path(directory) / "agent_logs.jsonl").read_text())
            self.assertEqual(record["log"]["log_type"], "llm_input")
            self.assertEqual(record["log"]["content"][0]["content"], "Look")
            self.assertEqual(
                record["log"]["content"][0]["attachments"][0],
                attachment.model_dump(mode="json"),
            )

    def test_complete_offline_native_agent_records_actual_input_and_observation(self):
        class OfflineFixtureEngine(LLMEngine):
            def __init__(self):
                super().__init__("offline-fixture")
                self.inputs = []

            def chat_completion(self, messages, stop_sequences=None, **kwargs):
                self.inputs.append(runtime._copy_agent_log_value(messages))
                actions = [
                    {"action": "SystemApp__get_current_time", "action_input": {}},
                    {"action": "AgentUserInterface__send_message_to_user",
                     "action_input": {"content": "Offline fixture completed."}},
                ]
                if len(self.inputs) > len(actions):
                    raise FatalError("Unexpected extra offline fixture model call")
                return (
                    "Thought: Complete the offline fixture.\nAction:\n"
                    + json.dumps(actions[len(self.inputs) - 1]),
                    {"completion_duration": 0.0},
                )

        with tempfile.TemporaryDirectory() as directory:
            engine = OfflineFixtureEngine()
            observer = runtime.CompletedCallObserver(Path(directory) / "observations.jsonl")
            aui = AgentUserInterface()
            system = SystemApp()
            scenario = Scenario(
                scenario_id="offline-logging-fixture",
                start_time=1_700_000_000,
                duration=5,
                nb_turns=1,
                apps=[aui, system],
                events=[Event.from_function(
                    aui.send_message_to_agent,
                    event_type=EventType.USER,
                    content="Read the current time, then confirm completion.",
                ).at_absolute_time(1_700_000_000)],
            )
            scenario.initialize()
            config = runtime.build_runner_config(
                model=engine.model_name, judge_model="unused-offline-judge", output_dir=directory
            )
            try:
                result = runtime.build_native_runner(engine, observer=observer).run(config, scenario)
            finally:
                observer.finish(join_timeout=3)
            self.assertTrue(result.success, result.exception)
            self.assertIsNone(observer.failure)
            self.assertEqual(len(engine.inputs), 2)
            records = [json.loads(line) for line in observer.agent_log_path.read_text().splitlines()]
            inputs = [row["log"]["content"] for row in records if row["log"]["log_type"] == "llm_input"]
            self.assertEqual(inputs, engine.inputs)
            self.assertTrue(any(row["log"]["log_type"] == "observation" for row in records))
            self.assertEqual([row["sequence"] for row in records], list(range(1, len(records) + 1)))
            # Keep the official HF exporter unchanged; the sidecar supplies missing logs.
            trace = json.loads(runtime.require_exported_trace(result).read_text())
            self.assertEqual(trace["world_logs"], [])


if __name__ == "__main__":
    unittest.main()
