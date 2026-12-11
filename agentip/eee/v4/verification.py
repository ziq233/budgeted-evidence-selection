"""Explicit independent contracts. Only matched, current results carry a summary."""
from decimal import Decimal, ROUND_HALF_UP
import json
import math

from ..v3.checkpoint import safe_file


CONTRACTS = {
    'log-summary-v1': {'inputs': ['requests.jsonl'], 'output': 'incident_summary.json'},
    'sharded-errors-v1': {'inputs': ['part_a.jsonl', 'part_b.jsonl'], 'output': 'incident_summary.json'},
}


def verify(workspace, contract, locations):
    if contract not in CONTRACTS:
        raise ValueError('Unknown explicit verification contract: ' + str(contract))
    spec = CONTRACTS[contract]
    groups = {}
    for logical in spec['inputs']:
        with safe_file(workspace, locations[logical]).open(encoding='utf-8') as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line, parse_float=Decimal)
                if (not isinstance(row, dict) or type(row.get('status')) is not int
                        or not isinstance(row.get('service'), str) or not row['service']
                        or type(row.get('duration_ms')) not in (int, Decimal)):
                    raise ValueError(f'Input does not match log contract: {logical}:{number}')
                duration = Decimal(row['duration_ms'])
                if not duration.is_finite() or duration < 0:
                    raise ValueError(f'Invalid duration: {logical}:{number}')
                if row['status'] >= 500:
                    groups.setdefault(row['service'], []).append(duration)
    expected = {'total_errors': sum(map(len, groups.values())), 'services': [
        {'service': name, 'errors': len(values),
         'mean_duration_ms': (sum(values) / len(values)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}
        for name, values in sorted(groups.items())]}
    output = locations[spec['output']]
    actual = json.loads(safe_file(workspace, output).read_text(encoding='utf-8'), parse_float=Decimal)
    if (not isinstance(actual, dict) or set(actual) != {'total_errors', 'services'}
            or type(actual['total_errors']) is not int or not isinstance(actual['services'], list)):
        raise ValueError('Unexpected result schema')
    for row in actual['services']:
        if (not isinstance(row, dict) or set(row) != {'service', 'errors', 'mean_duration_ms'}
                or not isinstance(row['service'], str) or not row['service']
                or type(row['errors']) is not int or row['errors'] < 0
                or type(row['mean_duration_ms']) not in (int, Decimal)
                or not Decimal(row['mean_duration_ms']).is_finite()):
            raise ValueError('Unexpected service result schema')
    differences = []
    if actual['total_errors'] != expected['total_errors']:
        differences.append('total_errors differs from independent recomputation')
    if actual['services'] != expected['services']:
        differences.append('services differs from independent recomputation')
    summary = None
    if not differences:
        summary = {'total_errors': actual['total_errors'], 'services': [
            {**row, 'mean_duration_ms': float(row['mean_duration_ms'])} for row in actual['services']]}
        if any(not math.isfinite(row['mean_duration_ms']) for row in summary['services']):
            raise ValueError('Verified result exceeds the JSON summary numeric range')
    return {'contract': contract, 'passed': not differences, 'differences': differences,
        'checked': ['result_schema', 'error_count', 'service_counts', 'mean_duration_ms'],
        'output': output, 'summary': summary, 'business_rows_read': True}
