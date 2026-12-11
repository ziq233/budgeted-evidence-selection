import copy
import unittest
from .projection import MODES, project, split_spans


def fixture(texts, scopes=None):
    stock = [{'role': 'system', 'content': 'Tools only.'},
             {'role': 'user', 'content': 'Compare amber and cobalt.'}]
    parts = {}
    for k, text in enumerate(texts):
        i = len(stock)
        stock.append({'role': 'tool', 'tool_call_id': 'call-'+str(k), 'content': text})
        scope = {'transform': 'verbatim', 'sources': [['file', 'v1']]} if scopes is None else scopes[k]
        parts[i] = [{'text': text, 'scope': scope, 'block_id': str(k)}]
    return stock, parts


class ProjectionTests(unittest.TestCase):
    def test_unicode_spans_cover_original(self):
        text = '汉字 😀\n'*350+'tail'
        spans = split_spans(text)
        self.assertEqual(''.join(text[a:b] for a,b in spans), text)

    def test_newest_and_unmanaged_preserved(self):
        stock, parts = fixture(['amber '*600, 'immutable '*400, 'newest '*500])
        parts[3][0]['scope'] = None
        for mode in MODES:
            sent, _ = project(stock, parts, mode)
            self.assertEqual(sent[3], stock[3]); self.assertEqual(sent[4], stock[4])

    def test_all_fits_keeps_original(self):
        stock, parts = fixture(['short', 'latest'])
        for mode in MODES:
            self.assertEqual(project(stock, parts, mode)[0], stock)

    def test_duplicate_decodes_from_sent_payload(self):
        text = 'amber evidence with exact punctuation.\n'*40
        stock, parts = fixture([text, 'prefix\n'+text+'suffix'])
        sent, stats = project(stock, parts, 'dedup')
        self.assertTrue(stats['active'])
        r = stats['references'][0]; ti, _ = r['target']; a,b = r['sent_span']
        self.assertEqual(sent[ti]['content'][a:b], text)

    def test_versions_and_sources_do_not_share(self):
        text = 'amber '*300
        for field, value in [('sources', [['file','v2']]), ('sources', [['other','v1']]), ('transform','summary')]:
            stock, parts = fixture([text, text]); parts[3][0]['scope'][field] = value
            self.assertEqual(project(stock, parts, 'dedup')[0], stock)

    def test_only_explicit_query_controls_ranking(self):
        stock, parts = fixture(['amber '*50+'\n'+'cobalt '*50+'\n']*10)
        a = project(stock, parts, 'span_tree')[0]
        # Extraneous metadata never enters the policy.
        changed = copy.deepcopy(parts)
        for entries in changed.values():
            entries[0]['gold_answer'] = 'DO_NOT_USE_THIS_CANARY'
        self.assertEqual(a, project(stock, changed, 'span_tree')[0])

    def test_hierarchy_can_change_real_selected_units(self):
        stock, parts = fixture(['amber '*50+'\n'+'amber '*50+'\n']*6)
        for i, entries in parts.items():
            entries[0]['scope']['sources'] = [['file-'+str(i), 'v1']]
        flat, _ = project(stock, parts, 'span_flat')
        tree, _ = project(stock, parts, 'span_tree')
        self.assertNotEqual(flat, tree)

    def test_provenance_mismatch_errors(self):
        stock, parts = fixture(['abc', 'latest']); parts[2][0]['text'] = 'wrong'
        for mode in MODES:
            with self.assertRaises(ValueError): project(stock, parts, mode)

    def test_unknown_mode_errors(self):
        stock, parts = fixture(['abc'])
        with self.assertRaises(ValueError): project(stock, parts, 'unknown')


if __name__ == '__main__':
    unittest.main()
