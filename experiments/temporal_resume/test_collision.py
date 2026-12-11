from pathlib import Path
import tempfile
import unittest

from experiments.temporal_resume import collision, screen


class CollisionTests(unittest.TestCase):
    def test_real_histories_converge_but_old_answers_differ(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a = screen.capture(root / 'a', 'changed')
            b = collision.alternate_history(root / 'b', a)
            screen.prepare_case(root / 'case_a', a, 'sales_comparison')
            screen.prepare_case(root / 'case_b', b, 'sales_comparison')
            self.assertEqual(a['current'], b['current'])
            self.assertEqual(a['historical_reference']['departure']['summary.json']['total'], '158.50')
            self.assertEqual(b['historical_reference']['departure']['summary.json']['total'], '148.50')
            for arm in screen.ARMS:
                left = screen.load(root / 'case_a' / (arm + '.json'))
                right = screen.load(root / 'case_b' / (arm + '.json'))
                self.assertEqual(left == right, arm in {'ordinary_clear', 'evidence_clear'})


if __name__ == '__main__':
    unittest.main()
