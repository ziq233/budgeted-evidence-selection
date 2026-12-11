import random
import unittest
from .index import EvidenceIndex
from .fixtures import build


class IndexTests(unittest.TestCase):
    def test_tree_flat_exact_retrieval_including_ties(self):
        rng = random.Random(1023)
        tokens = ['alpha', 'beta', 'gamma', 'delta', 'epsilon']
        sources = {f'f{i}.txt': '\n'.join(' '.join(rng.sample(tokens, 2)) for _ in range(80)) for i in range(4)}
        for chunk in [4, 13, 24]:
            index = EvidenceIndex(sources, chunk)
            for _ in range(30):
                query = ' '.join(rng.sample(tokens + ['absent'], 3))
                for k in [1, 3, 6]:
                    self.assertEqual(index.search(query, 'flat', k)[0], index.search(query, 'tree', k)[0])

    def test_current_version_and_no_execution(self):
        index = EvidenceIndex({'a.txt': "raise RuntimeError('never execute')\nvalue=2\n"})
        result = index.search('value')[0][0]
        self.assertIn('value=2', result['text'])
        self.assertEqual(result['version'], index.versions['a.txt'])
        with self.assertRaises(KeyError):
            index.read(['old-version-id'])

    def test_invalid_inputs_are_errors(self):
        with self.assertRaises(ValueError): EvidenceIndex({})
        index = EvidenceIndex({'a.txt': 'hello\n'})
        for query in ['', ' ']:
            with self.assertRaises(ValueError): index.search(query)
        with self.assertRaises(ValueError): index.search('hello', 'guess')

    def test_public_fixtures_and_current_queries(self):
        for fixture in build():
            self.assertEqual(set(fixture['before']), set(fixture['after']))
            self.assertNotEqual(fixture['before'], fixture['after'])
            index = EvidenceIndex(fixture['after'])
            self.assertEqual(index.search(fixture['question'], 'flat')[0], index.search(fixture['question'], 'tree')[0])


if __name__ == '__main__': unittest.main()
