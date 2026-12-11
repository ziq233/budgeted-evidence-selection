"""Native judge contract tests: no service calls and no benchmark answers."""

import tempfile
import unittest

from are.simulation.validation.prompts import LLMFunctionTemplates
from are.simulation.validation.utils.llm_utils import LLMChecker

from agentip.config import Config
from experiments.concord_gaia_audit_20261029.test_transport import Opener
from experiments.concord_gaia_audit_20261029.transport import Ledger, LedgerEngine


TEMPLATES = LLMFunctionTemplates(
    system_prompt_template="A synthetic parser contract test.",
    user_prompt_template="{{value}}",
)


def native_checker(engine):
    return LLMChecker(
        engine=engine,
        prompt_templates=TEMPLATES,
        success_str="[[True]]",
        failure_str="[[False]]",
    )


class NativeJudgeTransportTest(unittest.TestCase):
    def test_native_checker_accepts_both_exact_markers_through_transport(self):
        for text, expected in (("Evaluation: [[True]]", True), ("Evaluation: [[False]]", False)):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as temporary:
                config = Config("unit-test-noncredential-abcdef", "https://example.invalid/v1",
                                "test-model", False, 10, 10, 10, [])
                ledger = Ledger(temporary, config)
                engine = LedgerEngine(config, ledger, "online_judge")
                engine.opener = Opener({
                    "choices": [{"finish_reason": "stop", "message": {"content": text}}],
                    "usage": {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9,
                              "prompt_tokens_details": {"cached_tokens": 0}},
                })
                self.assertIs(native_checker(engine)({"value": "synthetic input"}), expected)
                self.assertEqual(engine.opener.calls, 1)
                self.assertEqual(ledger.totals["online_judge"]["total_tokens"], 9)

    def test_v1_global_lowercasing_yields_no_native_vote_not_false_vote(self):
        for original in ("Evaluation: [[True]]", "Evaluation: [[False]]"):
            lowered = original.replace("False", "false").replace("True", "true")
            checker = native_checker(lambda *args, **kwargs: (lowered, {}))
            self.assertIsNone(checker({"value": "synthetic input"}))


if __name__ == "__main__":
    unittest.main()
