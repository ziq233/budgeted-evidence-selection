"""Fetch a frozen, outcome-independent sample of public original ACM rollouts.

No training labels, answers, success ratings or tool contents influence selection.
No model calls, authentication, retry, response substitution or large corpus fetch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen


REPOSITORY = 'lixiaochuan2020/acm-browsecompplus-train-rollouts-qwen3.5-9b'
REVISION = '8e204cdff19741a95d5267c99f3586f366d7535a'
SEED = 'concord-natural-longflow-20261026-v1'


def run(directory, count):
    listing_path = directory / 'listing.json'
    listing = json.loads(listing_path.read_text())
    candidates = [x for x in listing if x['type'] == 'file'
                  and re.fullmatch(r'memtool/run1/run_\d+\.json', x['path'])]
    selected = sorted(candidates, key=lambda x: hashlib.sha256(
        (SEED + ':' + x['path']).encode()).hexdigest())[:count]
    if len(selected) != count:
        raise ValueError('Not enough original rollout files')
    if sum(x['size'] for x in selected) > 120_000_000:
        raise ValueError('Frozen sample exceeds explicit 120MB download bound')
    protocol = {'repository': REPOSITORY, 'revision': REVISION, 'seed': SEED,
                'selection': 'Lowest SHA256(seed:path), raw memtool/run1/run_<id>.json only',
                'candidate_count': len(candidates), 'selected': selected,
                'listing_sha256': hashlib.sha256(listing_path.read_bytes()).hexdigest(),
                'selected_before_content_inspection': True,
                'excluded': ['gpt5_eval.json', 'teacher annotation', 'post-training rollouts'],
                'purpose': 'Natural rebuild opportunity audit; not a new task accuracy benchmark',
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (directory / 'sample-protocol.json').open('x') as handle:
        json.dump(protocol, handle, indent=2)
    target = directory / 'raw'
    target.mkdir(exist_ok=False)
    completed = []
    for item in selected:
        url = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{item["path"]}'
        with urlopen(url, timeout=45) as response:
            body = response.read(item['size'] + 1)
        if len(body) != item['size']:
            raise ValueError('Downloaded length does not equal frozen listing: ' + item['path'])
        # Validate JSON without consulting any field or outcome for selection.
        json.loads(body)
        path = target / Path(item['path']).name
        with path.open('xb') as handle:
            handle.write(body)
        record = {'path': str(path), 'remote_path': item['path'], 'url': url,
                  'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest()}
        with (directory / 'downloads.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        completed.append(record)
        print(json.dumps({'downloaded': len(completed), 'selected': len(selected),
                          'file': path.name, 'bytes': len(body)}), flush=True)
    with (directory / 'download-summary.json').open('x') as handle:
        json.dump({'status': 'completed', 'files': len(completed),
                   'bytes': sum(x['bytes'] for x in completed), 'model_calls': 0}, handle, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--count', default=24, type=int)
    args = parser.parse_args()
    run(args.directory, args.count)
