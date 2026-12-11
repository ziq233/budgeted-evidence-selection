import tempfile
import unittest
from pathlib import Path
from .shadow import play_nodes


def node(name, content, output):
    return {'node_id': name, 'kind': 'query_memory', 'dependency_input_text': content,
            'recorded_output': output}


class ShadowContractTests(unittest.TestCase):
    def test_same_input_reuse_matches_simple_cache_and_preserves_original_outputs(self):
        nodes = [node('a', 'first input', 'first output'), node('b', 'second input', 'second output'),
                 node('c', 'first input', 'first output')]
        with tempfile.TemporaryDirectory() as d:
            for mode, expected in [('official_concord',3),('exact_input_cache',2),('graph_flat',2),('graph_tree',2)]:
                result = play_nodes(nodes,Path(d)/mode,mode)
                self.assertEqual(result['counts']['recorded_result_supplier_calls'],expected)
                self.assertEqual(result['counts']['outputs_checked'],3)

    def test_reuse_with_different_recorded_output_fails(self):
        nodes = [node('a','input','one'),node('b','input','different')]
        with tempfile.TemporaryDirectory() as d:
            for mode in ('exact_input_cache','graph_flat','graph_tree'):
                with self.assertRaisesRegex(AssertionError,'changes the original'):
                    play_nodes(nodes,Path(d)/mode,mode)

    def test_no_memory_nodes_in_trace_remains_zero_work(self):
        with tempfile.TemporaryDirectory() as d:
            result=play_nodes([],Path(d)/'official','official_concord')
            self.assertEqual(result['nodes'],[])
            self.assertEqual(result['counts'],{})

    def test_existing_natural_dependencies_are_connected(self):
        nodes=[node('a','first input','first output'),node('b','archive of first output','second output')]
        nodes[1]['upstream_node_ids']=['a']
        with tempfile.TemporaryDirectory() as d:
            for mode in ('graph_flat','graph_tree'):
                result=play_nodes(nodes,Path(d)/mode,mode)
                self.assertEqual(result['counts']['natural_dependency_edges_registered'],1)
                self.assertEqual(result['counts']['recorded_result_supplier_calls'],2)


if __name__ == '__main__':
    unittest.main()
