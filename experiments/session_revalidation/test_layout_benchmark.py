import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from experiments.session_revalidation.branched_task import ARCHIVE_OUTPUTS, archive_hashes
from experiments.session_revalidation.budget_selection import plan, check_plan
from experiments.session_revalidation.layout_benchmark import (
    FILE_BUDGETS, IRRELEVANT_PATHS, LAYOUTS, POLICIES, RELEVANT_PATHS, action_order,
    build_layout, create_layout_workspace, hashes, independent_live_target, mutate_path, run,
)
from experiments.session_revalidation.live_pilot import hash_bytes


class LayoutBenchmarkTests(unittest.TestCase):
    def test_natural_preparation_fixture_prescribes_stages_not_tool_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / 'workspace'
            metadata = create_layout_workspace(workspace, 'archive_middle')
            self.assertEqual(metadata['layout'], 'archive_middle')
            readme = (workspace / 'README.md').read_text()
            self.assertIn('main a, historical reference QC, main b, main c, main draft', readme)
            self.assertNotIn('run_python:', readme)
            self.assertNotIn('read_file:', readme)
            self.assertNotIn('events', metadata)
            self.assertFalse((workspace / 'main_draft.json').exists())
            self.assertFalse(any(workspace.glob('*.sqlite3')))

    def test_four_scripted_orders_and_scope_counterexamples_are_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for layout in LAYOUTS:
                folder = root / layout
                folder.mkdir()
                workspace, index = folder / 'workspace', folder / 'index.sqlite3'
                metadata = build_layout(workspace, index, layout)
                self.assertEqual([(e['name'], e['path']) for e in metadata['events']], action_order(layout))
                self.assertEqual(metadata['event_count'], 25 if layout == 'anchor_gap' else 21)
                self.assertEqual(metadata['archive_sha256'], archive_hashes(workspace))
                before, index_before = hashes(workspace), hash_bytes(index.read_bytes())
                if layout == 'archive_middle':
                    closure = plan(index, 'closure', 37)
                    tail = plan(index, 'tail_budget', 37)
                    self.assertEqual(set(RELEVANT_PATHS) & set(closure['selected_paths']), set(RELEVANT_PATHS))
                    self.assertLess(len(set(RELEVANT_PATHS) & set(tail['selected_paths'])), len(RELEVANT_PATHS))
                    self.assertFalse(set(IRRELEVANT_PATHS) & set(closure['selected_paths']))
                    self.assertEqual(check_plan(workspace, index, closure)['changed_paths'], [])
                elif layout == 'archive_last':
                    with self.assertRaisesRegex(ValueError, 'File budget exceeded'):
                        plan(index, 'closure', 37)
                elif layout == 'anchor_gap':
                    self.assertEqual([e['path'] for e in metadata['events'][-4:]], list(ARCHIVE_OUTPUTS))
                    closure = plan(index, 'closure', 37)
                    self.assertFalse(set(RELEVANT_PATHS) & set(closure['selected_paths']))
                    self.assertEqual(set(IRRELEVANT_PATHS) & set(closure['selected_paths']), set(IRRELEVANT_PATHS))
                self.assertEqual(hashes(workspace), before)
                self.assertEqual(hash_bytes(index.read_bytes()), index_before)

    def test_preregistered_grid_checks_all_valid_mutations_and_retains_infeasible_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'benchmark'
            with contextlib.redirect_stdout(io.StringIO()):
                completion = run(root)
            protocol = json.loads((root / 'protocol.json').read_text())
            rows = json.loads((root / 'results.json').read_text())
            self.assertEqual(len(rows), len(LAYOUTS) * len(POLICIES) * len(FILE_BUDGETS))
            self.assertEqual(completion['scope_cells'], 112)
            self.assertEqual(completion['model_calls'], 0)
            self.assertGreater(completion['infeasible_cells'], 0)
            self.assertEqual(completion['single_path_mutation_checks'], completion['feasible_cells'] * 14)
            self.assertEqual(len(protocol['relevant_paths']), 11)
            self.assertEqual(len(protocol['irrelevant_paths']), 3)
            for row in rows:
                if not row['feasible']:
                    self.assertEqual(row['current_files_read'], 0)
                    self.assertEqual(row['error_type'], 'ValueError')
                    continue
                self.assertLessEqual(row['checked_files'], row['file_budget'])
                self.assertEqual(len(row['mutation_checks']), 14)
                self.assertEqual(row['relevant_detected'], sum(c['detected'] and c['relevant']
                                                              for c in row['mutation_checks']))
                self.assertEqual(row['irrelevant_notices'], sum(c['detected'] and not c['relevant']
                                                               for c in row['mutation_checks']))
                if row['policy'] == 'all':
                    self.assertEqual((row['relevant_detected'], row['irrelevant_notices']), (11, 3))
            for layout in LAYOUTS:
                folder = root / layout
                base = independent_live_target(folder / 'workspace')
                archive = archive_hashes(folder / 'workspace')
                for path in RELEVANT_PATHS + IRRELEVANT_PATHS:
                    changed = folder / 'mutations' / path.replace('.', '_')
                    self.assertEqual(independent_live_target(changed) != base, path in RELEVANT_PATHS)
                    self.assertEqual(archive_hashes(changed), archive)


if __name__ == '__main__':
    unittest.main()
