"""Finite direct command effects; observations never establish current evidence."""
from pathlib import Path
import re

from ..v3.checkpoint import safe_file
from ..detector import python_arguments
from .inline import analyze_inspection


def classify_command(argv, result, workspace, python=None):
    def reject(reason):
        return {'supported': False, 'reason': reason}

    def accept(kind, **details):
        return {'supported': True, 'observation': {'kind': kind, 'argv': list(argv), **details,
            'historical_result_ok': result['ok'], 'reusable_after_resume': False,
            'scope': 'Finite direct syntax and scoped inputs; no binary provenance or reusable current facts'}}

    if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or not arg for arg in argv):
        return reject('invalid_requested_argv')
    actual = result.get('executed_argv')
    if not isinstance(actual, list) or not actual:
        return reject('missing_executed_argv')
    args = python_arguments(argv)
    if args is not None:
        if python is None or actual[0] != str(python) or actual[1:] != argv[1:]:
            return reject('python_execution_binding_mismatch')
        if args in (['-V'], ['--version']):
            return accept('python_version')
        if len(args) == 2 and args[0] == '-c':
            analysis = analyze_inspection(args[1], workspace)
            return accept('inline_read_only', **analysis) if analysis['supported'] else reject(analysis['reason'])
        if args[:2] == ['-m', 'json.tool']:
            paths = [arg for arg in args[2:] if not arg.startswith('-')]
            if len(paths) != 1 or any(arg.startswith('-') and arg not in ('--sort-keys', '--no-ensure-ascii', '--compact', '--json-lines') for arg in args[2:]):
                return reject('json_tool_requires_one_input_and_no_output')
            analysis = analyze_inspection('import json\nprint(open(' + repr(paths[0]) + ').read())', workspace)
            return accept('json_read_only', **analysis) if analysis['supported'] else reject(analysis['reason'])
        if len(args) == 1 and args[0].endswith('.py'):
            try:
                path = safe_file(Path(workspace).resolve(), args[0])
                if path.stat().st_size > 20_000:
                    return reject('inspection_script_exceeds_20_KB')
                analysis = analyze_inspection(path.read_text(encoding='utf-8'), workspace)
            except (ValueError, OSError, UnicodeError) as error:
                return reject('inspection_script_source:' + str(error))
            if analysis['supported']:
                analysis['files'] = sorted(set(analysis['files']) | {str(path.relative_to(Path(workspace).resolve()))})
                return accept('script_read_only', script=args[0], **analysis)
            return reject(analysis['reason'])
        return reject('unsupported_python_invocation')
    if actual != argv:
        return reject('direct_execution_binding_mismatch')
    name = Path(argv[0]).name
    if argv[0] not in (name, '/bin/' + name, '/usr/bin/' + name):
        return reject('unsupported_command_location')
    if name == 'pwd' and argv[1:] in ([], ['-L'], ['-P']):
        return accept('working_directory')
    if name == 'which':
        names = argv[2:] if argv[1:2] == ['-a'] else argv[1:]
        if names and all(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.+-]*', item) for item in names):
            return accept('command_lookup', commands=names)
        return reject('unsupported_which_arguments')
    flags = {'ls': 'laARdh1F', 'cat': 'nbsuvETetA', 'wc': 'clwmL',
             'head': 'qv', 'tail': 'qv', 'sha256sum': 'bt', 'shasum': 'bt'}
    if name not in flags:
        return reject('unsupported_direct_command:' + name)
    paths, options, positional, index = [], [], False, 1
    while index < len(argv):
        item = argv[index]
        if item == '--' and not positional:
            positional = True
        elif item.startswith('-') and not positional:
            count = re.fullmatch(r'-(?:n|c)(\d+)', item) if name in ('head', 'tail') else None
            if name in ('head', 'tail') and item in ('-n', '-c'):
                index += 1
                if index >= len(argv) or not re.fullmatch(r'\d+', argv[index]):
                    return reject('unresolved_read_count')
                options.extend([item, argv[index]])
            elif count:
                options.append(item)
            elif name == 'shasum' and item == '-a':
                index += 1
                if index >= len(argv) or argv[index] not in ('1', '256', '512'):
                    return reject('unsupported_hash_algorithm')
                options.extend([item, argv[index]])
            elif item == '-' or item.startswith('--') or any(flag not in flags[name] for flag in item[1:]):
                return reject('unsupported_option:' + item)
            else:
                options.append(item)
        else:
            try:
                if item == '-':
                    return reject('stdin_is_outside_file_scope')
                path = safe_file(Path(workspace).resolve(), item)
                if '..' in Path(item).parts:
                    return reject('path_parent_traversal')
                if name != 'ls' and path.exists() and not path.is_file():
                    return reject('non_regular_content_input')
                paths.append(str(path.relative_to(Path(workspace).resolve())))
            except ValueError as error:
                return reject(str(error))
        index += 1
    if name == 'ls':
        return accept('directory_metadata', paths=paths or ['.'], options=options)
    if not paths:
        return reject('explicit_input_file_required')
    return accept('file_read_only', files=paths, options=options, full_content=name == 'cat')


def metadata_observation(argv, result, workspace, python=None):
    """Compatibility API; capture uses classify_command to retain exact diagnostics."""
    classification = classify_command(argv, result, workspace, python)
    return classification.get('observation')
