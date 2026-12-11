from pathlib import Path
import tempfile
import unittest

from experiments.script_resume import pilot, task, typed_pilot


class TypedProtocolTests(unittest.TestCase):
    def test_revision_changes_only_shared_final_instruction(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = Path(temporary) / 'original'
            typed = Path(temporary) / 'typed'
            first = task.prepare_case(original, 'valid_row_added')
            second = typed_pilot.prepare_typed_case(typed, 'valid_row_added')
            for arm in task.ARMS:
                before = pilot.load(original / (arm + '.json'))
                after = pilot.load(typed / (arm + '.json'))
                self.assertEqual(before[:-1], after[:-1])
                self.assertEqual(before[-1]['content'] + typed_pilot.TYPE_REQUIREMENT, after[-1]['content'])
            self.assertEqual(first['expected'], second['expected'])
            self.assertTrue(second['ordinary_equals_evidence'])

    def test_scorer_still_rejects_numeric_strings(self):
        text = '{"valid_rows":"6","monthly":{},"total":"0.00","report_exists":true}'
        with self.assertRaisesRegex(ValueError, 'schema'):
            pilot.score(text, {})


if __name__ == '__main__':
    unittest.main()
