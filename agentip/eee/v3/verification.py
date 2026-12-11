"""Explicit business contract; not a universal verifier or an environment probe."""
from decimal import Decimal, ROUND_HALF_UP
import json

from .checkpoint import safe_file


def verify_log_summary(workspace, input_path, output_path):
    """Read business rows only after task execution, never while making a notice."""
    groups = {}
    with safe_file(workspace, input_path).open(encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line, parse_float=Decimal)
            if (not isinstance(row, dict) or type(row.get('status')) is not int
                    or not isinstance(row.get('service'), str) or not row['service']
                    or type(row.get('duration_ms')) not in (int, Decimal)):
                raise ValueError('Log contract does not match input row ' + str(number))
            duration = Decimal(row['duration_ms'])
            if not duration.is_finite() or duration < 0:
                raise ValueError('Invalid duration at input row ' + str(number))
            if row['status'] >= 500:
                groups.setdefault(row['service'], []).append(duration)
    expected = {'total_errors': sum(map(len, groups.values())), 'services': [
        {'service': name, 'errors': len(values),
         'mean_duration_ms': (sum(values) / len(values)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}
        for name, values in sorted(groups.items())]}
    actual = json.loads(safe_file(workspace, output_path).read_text(encoding='utf-8'), parse_float=Decimal)
    if not isinstance(actual, dict) or set(actual) != {'total_errors', 'services'}:
        raise ValueError('Unexpected summary schema')
    if type(actual['total_errors']) is not int or not isinstance(actual['services'], list):
        raise ValueError('Invalid summary types')
    for row in actual['services']:
        if (not isinstance(row, dict) or set(row) != {'service', 'errors', 'mean_duration_ms'}
                or not isinstance(row['service'], str) or type(row['errors']) is not int
                or type(row['mean_duration_ms']) not in (int, Decimal)
                or not Decimal(row['mean_duration_ms']).is_finite()):
            raise ValueError('Invalid service result schema')
    differences = []
    if actual['total_errors'] != expected['total_errors']:
        differences.append('total_errors differs from the independently recomputed count')
    if actual['services'] != expected['services']:
        differences.append('services differs from independently recomputed counts or means')
    # Report mismatches, never rewrite the artifact or conceal failure.
    return {'contract': 'log-summary-v1', 'passed': not differences, 'differences': differences,
            'checked': ['result_schema', 'error_count', 'service_counts', 'mean_duration_ms'],
            'output': output_path, 'business_rows_read': True,
            'total_errors': actual['total_errors'], 'service_count': len(actual['services'])}
