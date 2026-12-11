"""Effect boundaries for inline inspections; no network or model fixture usage."""
from pathlib import Path
import tempfile
import unittest

from agentip.eee.v4.inline import analyze_inspection


WALK = '''import os
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in ('.git', '__pycache__')]
    for f in sorted(files):
        p = os.path.join(root, f)
        print(p, os.path.getsize(p))
'''


class InlineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name).resolve()
        (self.workspace / 'a.jsonl').write_text('{"value": 1}\n')

    def test_walk_and_literal_file_reads_are_separate_from_business_stages(self):
        metadata = analyze_inspection(WALK, self.workspace)
        self.assertTrue(metadata['supported'], metadata)
        self.assertEqual(metadata['metadata_roots'], ['.'])
        self.assertEqual(metadata['files'], [])
        files = analyze_inspection("path = 'a.jsonl'\nwith open(path, encoding='utf-8') as source:\n    print(source.read())", self.workspace)
        self.assertTrue(files['supported'], files)
        self.assertEqual(files['files'], ['a.jsonl'])
        alias = analyze_inspection(WALK.replace('import os', 'import os as fs').replace('os.', 'fs.'), self.workspace)
        self.assertTrue(alias['supported'], alias)

    def test_writes_dynamic_code_and_shadowing_stay_unknown(self):
        sources = ["open('a.jsonl', 'w').write('changed')", "open('a.jsonl', 'r+').read()",
            "print = open\nprint('a.jsonl', 'w')", "import os\nos.remove('a.jsonl')",
            "import os\nos.path.getsize = print", "exec(\"open('a.jsonl','w')\")",
            "import subprocess\nsubprocess.run(['ls'])", "print(open('../outside').read())",
            "import os\npath = os.getcwd() + '/a.jsonl'\nprint(open(path).read())", "import os\nfor x in os.walk('..'): print(x)",
            "import os\nfor root, dirs, files in os.walk('.'):\n    dirs[0] = 'elsewhere'",
            "with open('a.jsonl') as source:\n    source.write('x')"]
        for source in sources:
            with self.subTest(source=source):
                result = analyze_inspection(source, self.workspace)
                self.assertFalse(result['supported'], result)
                self.assertTrue(result['reason'])
        self.assertEqual((self.workspace / 'a.jsonl').read_text(), '{"value": 1}\n')

    def test_local_module_special_file_and_analysis_bounds_are_unknown(self):
        (self.workspace / 'os.py').write_text('raise RuntimeError("must not execute")\n')
        self.assertFalse(analyze_inspection(WALK, self.workspace)['supported'])
        (self.workspace / 'folder').mkdir()
        self.assertFalse(analyze_inspection("print(open('folder').read())", self.workspace)['supported'])
        self.assertFalse(analyze_inspection('x = 1\n' * 4000, self.workspace)['supported'])


if __name__ == '__main__':
    unittest.main()
