"""Small injection boundary around the pinned, unmodified ARE native runner.

Import with the pinned ARE Python environment. This module neither constructs a
network client nor changes tools, prompts, event scheduling, or the graph judge.
Agent and judge engines must be supplied by the caller and ledger every call.
"""

import base64
import dataclasses
import datetime
import json
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any

import are.simulation.scenario_runner as native_runner_module
from are.simulation.agents.agent_builder import AgentBuilder
from are.simulation.agents.agent_log import BaseAgentLog
from are.simulation.agents.are_simulation_agent_config import LLMEngineConfig
from are.simulation.agents.llm.llm_engine import LLMEngine
from are.simulation.agents.llm.llm_engine_builder import AbstractLLMEngineBuilder
from are.simulation.agents.multimodal import Attachment
from are.simulation.data_handler.importer import JsonScenarioImporter
from are.simulation.environment import Environment
from are.simulation.exceptions import FatalError
from are.simulation.scenario_runner import ScenarioRunner
from are.simulation.scenarios.config import ScenarioRunnerConfig
from are.simulation.scenarios.scenario_imported_from_json.benchmark_scenario import (
    BenchmarkScenarioImportedFromJson,
)
from are.simulation.scenarios.scenario_imported_from_json.utils import (
    get_scenario_duration,
    preprocess_scenario,
)
from are.simulation.scenarios.validation_result import ScenarioValidationResult
from are.simulation.validation.configs import GraphPerEventJudgeConfig
from are.simulation.types import Action, CompletedEvent, EnvironmentState, EventType


class InjectedEngineBuilder(AbstractLLMEngineBuilder):
    """Return only the explicitly supplied engine; never choose another provider."""

    def __init__(self, engine: LLMEngine):
        self.engine = engine

    def create_engine(
        self,
        engine_config: LLMEngineConfig,
        mock_responses: list[str] | None = None,
    ) -> LLMEngine:
        if mock_responses is not None:
            raise ValueError("Mock responses are not permitted in the live audit")
        if engine_config.model_name != self.engine.model_name:
            raise ValueError("Injected engine does not match the configured model")
        return self.engine


def build_runner_config(
    *, model: str, judge_model: str, output_dir: str | Path
) -> ScenarioRunnerConfig:
    """Preserve native limits, notifications, scoring, and measured time.

    ``max_turns=None`` avoids imposing the config class's single-turn default;
    ARESimulationAgent.run_scenario uses the scenario's original ``nb_turns``.
    The normal native limits remain 80 iterations per turn, 1,800 scenario
    seconds, or 420 seconds for Time-tagged scenarios. No duration is extended.
    """
    return ScenarioRunnerConfig(
        model=model,
        model_provider="injected-ledger",
        agent="default",
        max_turns=None,
        simulated_generation_time_mode="measured",
        export=True,
        trace_dump_format="hf",
        output_dir=str(output_dir),
        use_custom_logger=False,
        judge_engine_config=LLMEngineConfig(
            model_name=judge_model, provider="injected-ledger"
        ),
    )


def load_original_scenario(
    raw_json: str | bytes,
    *,
    config: ScenarioRunnerConfig,
    judge_engine: LLMEngine,
) -> BenchmarkScenarioImportedFromJson:
    """Perform the official import, oracle preprocessing, and online graph judge.

    This is ``preprocess_scenario_from_config`` with engine construction replaced
    by injection. Original oracle events remain solely in the official judge;
    no oracle trace or answer is added to the agent's messages. Preprocessing
    exceptions propagate. The caller must supply the original dataset JSON and
    a complete filesystem; this function does not repair or filter scenarios.
    """
    if config.oracle or config.judge_only:
        raise ValueError("This audit requires a live agent and online original judge")
    if config.a2a_app_prop != 0:
        raise ValueError("The audit does not add app-agent augmentation")
    if config.judge_engine_config is None:
        raise ValueError("An explicitly accounted original judge is required")
    if config.judge_engine_config.model_name != judge_engine.model_name:
        raise ValueError("Injected judge does not match the configured model")
    scenario, _, _ = JsonScenarioImporter().import_from_json_to_benchmark(
        raw_json, load_completed_events=False
    )
    preprocess_scenario(
        scenario=scenario,
        judge_config=GraphPerEventJudgeConfig(engine=judge_engine),
        offline_validation=False,
        max_scenario_duration=get_scenario_duration(
            scenario,
            config.max_time_scenario_duration,
            config.max_scenario_duration,
        ),
        tool_augmentation_config=config.tool_augmentation_config,
        env_events_config=config.env_events_config,
    )
    if getattr(scenario, "judge", None) is None:
        raise ValueError("Original scenario did not attach an official judge")
    return scenario


def build_native_runner(
    agent_engine: LLMEngine, *, observer: "CompletedCallObserver | None" = None
) -> ScenarioRunner:
    kwargs = {
        "agent_builder": AgentBuilder(
            llm_engine_builder=InjectedEngineBuilder(agent_engine)
        )
    }
    if observer is None:
        return ScenarioRunner(**kwargs)
    return ObservedNativeRunner(observer=observer, **kwargs)


def result_payload(result: ScenarioValidationResult) -> dict[str, Any]:
    """Keep native failure and exception distinctions despite its false coercion."""
    return {
        "success": result.success,
        "exception_type": type(result.exception).__name__ if result.exception else None,
        "exception_message": str(result.exception) if result.exception else None,
        "rationale": result.rationale,
        "duration_seconds": result.duration,
        "export_path": result.export_path,
    }


def require_exported_trace(result: ScenarioValidationResult) -> Path:
    """Surface the native exporter's otherwise log-only failure to the caller."""
    if not result.export_path:
        raise RuntimeError("ARE did not return an exported trace path")
    path = Path(result.export_path)
    if not path.is_file():
        raise FileNotFoundError(f"ARE trace was not written: {path}")
    return path


def _copy_public_value(value: Any) -> Any:
    """Copy tool data only, without traversing apps, environments, or oracle state.

    Unknown objects fail explicitly instead of being silently stringified. Tagged
    encodings preserve non-JSON types while keeping the ledger self-contained.
    """
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, Enum):
        return {
            "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": _copy_public_value(value.value),
        }
    if isinstance(value, Attachment):
        return {
            "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": value.model_dump(mode="json"),
        }
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            return {"__type__": "dict", "items": [
                [_copy_public_value(key), _copy_public_value(item)]
                for key, item in value.items()
            ]}
        return {key: _copy_public_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_public_value(item) for item in value]
    if isinstance(value, tuple):
        return {"__type__": "tuple", "items": [_copy_public_value(item) for item in value]}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                item.name: _copy_public_value(getattr(value, item.name))
                for item in dataclasses.fields(value)
            },
        }
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return {"__type__": type(value).__qualname__, "iso": value.isoformat()}
    if isinstance(value, Path):
        return {"__type__": "path", "value": str(value)}
    if isinstance(value, bytes):
        return {"__type__": "bytes", "base64": base64.b64encode(value).decode("ascii")}
    raise TypeError(
        "Unsupported completed-call value type: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _copy_agent_log_value(value: Any) -> Any:
    """Preserve native ``to_dict`` structure and Attachment's own JSON schema."""
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, Attachment):
        return value.model_dump(mode="json")
    if isinstance(value, Enum):
        return _copy_agent_log_value(value.value)
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Native agent log contains a non-string dictionary key")
        return {key: _copy_agent_log_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy_agent_log_value(item) for item in value]
    raise TypeError(
        "Unsupported native agent-log value type: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


class CompletedCallObserver:
    """Record completed public calls outside model inputs and outside the judge.

    This does not create source versions or an atomic app snapshot. Sequence is
    callback receipt order, not a proof of global mutation order. Native event
    timestamps can denote call start or scheduled time, not completion time.
    The callback copies return data before native notification/judge processing.
    """

    def __init__(self, output_path: str | Path):
        self.output_path = Path(output_path)
        self._lock = threading.RLock()
        self._env: Environment | None = None
        self.sequence = 0
        self.agent_log_sequence = 0
        self.failure: dict[str, str] | None = None
        self.cleanup_failure: dict[str, Any] | None = None
        self._stream = self.output_path.open("x", encoding="utf-8")
        self.agent_log_path = self.output_path.with_name("agent_logs.jsonl")
        try:
            self._agent_stream = self.agent_log_path.open("x", encoding="utf-8")
        except Exception:
            self._stream.close()
            raise

    def bind(self, env: Environment) -> None:
        if self._env is not None:
            raise RuntimeError("A completed-call observer belongs to one native run")
        if env.oracle_mode:
            raise ValueError("The observation ledger must never bind to oracle mode")
        self._env = env

    def stop_for_external_failure(self, exception: BaseException) -> None:
        """Stop the live environment; callers then raise ARE's FatalError.

        The engine must keep its own fatal latch before invoking this method.
        Ordinary Exception is retriable inside BaseAgent; BaseException would
        bypass native trace export. FatalError takes its existing FAILED path.
        """
        with self._lock:
            if self.failure is None:
                self.failure = {
                    "exception_type": type(exception).__name__,
                    "exception_message": str(exception),
                }
            env = self._env
        if env is not None:
            shutdown = getattr(env, "shutdown_after_audit", None)
            if shutdown is not None:
                shutdown(final_state=EnvironmentState.FAILED)
            else:
                env.stop(final_state=EnvironmentState.FAILED)

    def record(self, event: CompletedEvent) -> None:
        if event.event_type not in (EventType.AGENT, EventType.ENV, EventType.USER):
            return
        action = event.action
        if not isinstance(action, Action):
            return
        try:
            with self._lock:
                if self._env is None:
                    raise RuntimeError("Observer is not bound to a live environment")
                # These are actual arguments, not the scenario's future actions.
                arguments = action.resolved_args if action.resolved_args else action.args
                payload = {
                    "sequence": self.sequence + 1,
                    "event_id": event.event_id,
                    "initiator": event.event_type.value,
                    "thread": threading.current_thread().name,
                    "app_name": getattr(action.app, "name", None),
                    "app_class": type(action.app).__name__ if action.app is not None else None,
                    "function": action.function.__name__,
                    "operation_type": action.operation_type.value if action.operation_type else None,
                    "arguments": _copy_public_value({
                        key: value for key, value in arguments.items() if key != "self"
                    }),
                    "return_value": _copy_public_value(event.metadata.return_value),
                    "return_value_stage": "completed_action_before_app_tool_formatter",
                    "exception": event.metadata.exception,
                    "exception_stack_trace": event.metadata.exception_stack_trace,
                    "event_time_native": event.event_time,
                    "observed_at_simulation_time": self._env.time_manager.time(),
                    "observed_at_monotonic": time.monotonic(),
                    "atomic_snapshot": False,
                    "scope_version": None,
                }
                self._stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
                self._stream.flush()
                self.sequence += 1
        except Exception as exception:
            self.stop_for_external_failure(exception)
            raise FatalError("Completed-call sidecar failed; inspect observer.failure") from exception

    def record_agent_log(self, log: BaseAgentLog) -> None:
        """Copy actual native logs before they are persisted in env.world_logs.

        In the pinned ARE exporter, HF output omits env.world_logs entirely.
        This sidecar observes the existing BaseAgent.log_callback; it does not
        rebuild history, normalize messages, or feed any data back to the agent.
        """
        try:
            with self._lock:
                payload = {
                    "sequence": self.agent_log_sequence + 1,
                    "completed_call_sequence": self.sequence,
                    "source": "native_BaseAgent_log_callback",
                    "serialization": "BaseAgentLog.to_dict_and_Attachment.model_dump_json_mode",
                    "log": _copy_agent_log_value(log.to_dict()),
                }
                self._agent_stream.write(
                    json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
                )
                self._agent_stream.flush()
                self.agent_log_sequence += 1
        except Exception as exception:
            self.stop_for_external_failure(exception)
            raise FatalError("Native agent-log sidecar failed; inspect observer.failure") from exception

    def finish(self, *, join_timeout: float = 30.0) -> None:
        """After native run returns, stop/join its event thread before closing IO."""
        if join_timeout <= 0:
            raise ValueError("Cleanup join timeout must be positive")
        env = self._env
        if env is not None:
            final_state = (
                EnvironmentState.FAILED
                if self.failure or env.state == EnvironmentState.FAILED
                else EnvironmentState.STOPPED
            )
            shutdown = getattr(env, "shutdown_after_audit", None)
            if shutdown is not None:
                shutdown(final_state=final_state)
            else:
                env.stop(final_state=final_state)
            if env.thread is not None and env.thread is not threading.current_thread():
                env.thread.join(timeout=join_timeout)
                if env.thread.is_alive():
                    self.cleanup_failure = {
                        "exception_type": "TimeoutError",
                        "exception_message": "Native environment thread did not stop within cleanup timeout",
                        "join_timeout_seconds": join_timeout,
                        "thread_name": env.thread.name,
                        "environment_state": env.state.value,
                        "pause_event_set": env.pause_event.is_set(),
                        "stop_event_set": env.stop_event.is_set(),
                    }
                    diagnostic_path = self.output_path.with_suffix(".cleanup-error.json")
                    with diagnostic_path.open("x", encoding="utf-8") as diagnostic:
                        json.dump(self.cleanup_failure, diagnostic, ensure_ascii=False)
                        diagnostic.write("\n")
                    # Do not close a stream while its background writer may remain alive.
                    raise TimeoutError(self.cleanup_failure["exception_message"])
        with self._lock:
            self._stream.close()
            self._agent_stream.close()


_ENVIRONMENT_FACTORY_LOCK = threading.Lock()


class ObservedNativeRunner(ScenarioRunner):
    """Inject a passive Environment subclass without copying the official loop.

    ARE has no Environment factory parameter. Replacement is scoped to this
    process's single runner call and restored in finally. Parallel tasks should
    use separate processes; a foreign-thread factory call fails explicitly.
    """

    def __init__(self, *, observer: CompletedCallObserver, **kwargs):
        super().__init__(**kwargs)
        self.observer = observer

    def _run(self, config, scenario):
        observer = self.observer
        owner_thread = threading.get_ident()

        class ObservedEnvironment(Environment):
            def __init__(self, *args, **kwargs):
                if threading.get_ident() != owner_thread:
                    raise RuntimeError("Concurrent native runners require separate processes")
                super().__init__(*args, **kwargs)
                self._audit_shutdown_requested = False
                observer.bind(self)

            def shutdown_after_audit(self, final_state=EnvironmentState.STOPPED):
                # Native stop does not release a paused event loop. Only during
                # explicit shutdown, disallow further ticks before clearing pause.
                # Do not resume TimeManager or advance simulated time here.
                self._audit_shutdown_requested = True
                self.stop(final_state=final_state)
                self.pause_event.clear()

            def tick(self):
                if self._audit_shutdown_requested:
                    return None
                return super().tick()

            def add_to_log(self, events):
                items = events if isinstance(events, list) else [events]
                for event in items:
                    observer.record(event)
                return super().add_to_log(events)

            def append_to_world_logs(self, world_log):
                observer.record_agent_log(world_log)
                return super().append_to_world_logs(world_log)

        if not _ENVIRONMENT_FACTORY_LOCK.acquire(blocking=False):
            raise RuntimeError("An observed native runner is already active in this process")
        original_factory = native_runner_module.Environment
        try:
            if original_factory is not Environment:
                raise RuntimeError("Native Environment factory was already replaced")
            native_runner_module.Environment = ObservedEnvironment
            return super()._run(config, scenario)
        finally:
            native_runner_module.Environment = original_factory
            _ENVIRONMENT_FACTORY_LOCK.release()
