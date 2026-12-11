"""Bounded static candidates, without importing or executing the inspected code.

Supports single top-level bindings, literal paths, simple argparse string
options, pathlib and SQLite. Unknown calls remain explicit coverage limits.
"""
import ast
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..detector import parse_script as legacy_parse


@dataclass(frozen=True)
class Value:
    text: str
    parameter: str | None = None
    uri: bool = False


def analyze_script(source, label, argv=()):
    tree = ast.parse(source, filename=label)  # Invalid code is an error, not an empty analysis.
    legacy = legacy_parse(source, label)
    unknown = set(legacy['unknown'])
    imports, bindings, options, accesses = {}, {}, {}, []
    stores = Counter(node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    def main_guard(node):
        return (isinstance(node, ast.If) and not node.orelse and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__'
                and len(node.test.ops) == len(node.test.comparators) == 1 and isinstance(node.test.ops[0], ast.Eq)
                and isinstance(node.test.comparators[0], ast.Constant) and node.test.comparators[0].value == '__main__')

    top = [child for node in tree.body for child in (node.body if main_guard(node) else [node])]
    guards = {id(node) for node in tree.body if main_guard(node)}
    for node in top:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name.split('.')[0]] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                imports[alias.asname or alias.name] = node.module + '.' + alias.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if stores[node.targets[0].id] == 1:
                bindings[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and stores[node.target.id] == 1:
            bindings[node.target.id] = node.value

    def symbol(node):
        if isinstance(node, ast.Name):
            if stores[node.id]:
                return None  # A reassigned import cannot be trusted as that module.
            return imports.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            parent = symbol(node.value)
            return parent + '.' + node.attr if parent else None
        return None

    parsers = {name for name, node in bindings.items() if isinstance(node, ast.Call)
               and symbol(node.func) == 'argparse.ArgumentParser'}
    namespaces = {name: node.func.value.id for name, node in bindings.items()
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == 'parse_args' and isinstance(node.func.value, ast.Name)
                  and node.func.value.id in parsers and not node.args and not node.keywords}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument'):
            continue
        keywords = {item.arg: item.value for item in node.keywords}
        names = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
        supported = (isinstance(node.func.value, ast.Name) and node.func.value.id in parsers
                     and names and len(names) == len(node.args)
                     and all(name.startswith('-') and len(name) > 1 for name in names)
                     and any(name.startswith('--') for name in names)
                     and len(set(names)) == len(names)
                     and set(keywords) <= {'default', 'help', 'required', 'dest', 'type'}
                     and all(isinstance(value, ast.Constant) for key, value in keywords.items() if key != 'type')
                     and ('type' not in keywords or symbol(keywords['type']) in ('str', 'pathlib.Path')))
        if not supported:
            unknown.add(f'unsupported_argparse_declaration:{node.lineno}')
            continue
        flag = next(name for name in names if name.startswith('--'))
        destination = keywords['dest'].value if 'dest' in keywords else flag[2:].replace('-', '_')
        default = keywords['default'].value if 'default' in keywords else None
        required = keywords['required'].value if 'required' in keywords else False
        if (not isinstance(destination, str) or type(required) is not bool
                or default is not None and not isinstance(default, str)):
            unknown.add(f'unsupported_argparse_value:{node.lineno}')
            continue
        if any(set(names) & set(item['aliases']) or item['dest'] == destination for item in options.values()):
            raise ValueError('Ambiguous argparse option: ' + flag)
        options[flag] = {'dest': destination, 'default': default, 'required': required,
                         'parser': node.func.value.id, 'aliases': names}

    aliases = {alias: flag for flag, option in options.items() for alias in option['aliases']}
    overrides, index = {}, 0
    while index < len(argv):
        raw = argv[index]
        spelling, equal, attached = raw.partition('=')
        flag = aliases.get(spelling, spelling)
        if flag not in options:
            unknown.add('unresolved_command_argument:' + raw)
            index += 1
            continue
        if flag in overrides:
            raise ValueError('Repeated option is outside the supported subset: ' + flag)
        if equal:
            overrides[flag] = attached
        elif index + 1 < len(argv) and not argv[index + 1].startswith('-'):
            index += 1
            overrides[flag] = argv[index]
        else:
            raise ValueError('Option missing a supported string value: ' + flag)
        index += 1
    for flag, option in options.items():
        if option['required'] and flag not in overrides:
            unknown.add('required_command_argument_unbound:' + flag)

    def value(node, seen=frozenset()):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return Value(node.value)
        if isinstance(node, ast.Name) and node.id in bindings and node.id not in seen:
            return value(bindings[node.id], seen | {node.id})
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in namespaces:
                matches = [(flag, opt) for flag, opt in options.items()
                           if opt['parser'] == namespaces[node.value.id] and opt['dest'] == node.attr]
                if len(matches) == 1:
                    flag, opt = matches[0]
                    selected = overrides.get(flag, opt['default'])
                    if selected is not None:
                        return Value(selected, flag)
            if node.attr == 'parent':
                parent = value(node.value, seen)
                if parent and not parent.uri and parent.parameter is None:
                    return Value(str(PurePosixPath(parent.text).parent))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
            left, right = value(node.left, seen), value(node.right, seen)
            if left and right and not (left.parameter and right.parameter):
                text = left.text + right.text if isinstance(node.op, ast.Add) else str(PurePosixPath(left.text) / right.text)
                # Retain option provenance only for the exact file URI decoration.
                if left.parameter or right.parameter:
                    if not (isinstance(node.op, ast.Add) and left.uri and right.text == '?mode=ro'):
                        return None
                return Value(text, left.parameter or right.parameter, left.uri)
        if isinstance(node, ast.Call):
            name = symbol(node.func)
            if name in ('pathlib.Path', 'str') and len(node.args) == 1 and not node.keywords:
                return value(node.args[0], seen)
            if name == 'pathlib.Path' and node.args and not node.keywords:
                parts = [value(arg, seen) for arg in node.args]
                if all(part and not part.parameter and not part.uri for part in parts):
                    return Value(str(PurePosixPath(*(part.text for part in parts))))
            if isinstance(node.func, ast.Attribute) and node.func.attr == 'joinpath' and node.args and not node.keywords:
                parts = [value(node.func.value, seen)] + [value(arg, seen) for arg in node.args]
                if all(part and not part.parameter and not part.uri for part in parts):
                    return Value(str(PurePosixPath(*(part.text for part in parts))))
            if isinstance(node.func, ast.Attribute) and not node.args and not node.keywords:
                parent = value(node.func.value, seen)
                if parent and node.func.attr == 'resolve':
                    return parent  # Logical workspace-relative identity, never actual resolve here.
                if parent and node.func.attr == 'as_uri':
                    return Value('file:' + parent.text, parent.parameter, True)
        return None

    handled_lines = set()

    def add(node, expression, read, write, kind):
        resolved = value(expression)
        if resolved is None:
            unknown.add(f'unresolved_{kind}_path:{node.lineno}')
            return
        path = resolved.text
        if kind == 'sqlite':
            if path == ':memory:' or path.startswith('file::memory:'):
                return
            if resolved.uri:
                if not path.startswith('file:') or '?' in path and not path.endswith('?mode=ro'):
                    unknown.add(f'unsupported_sqlite_uri:{node.lineno}')
                    return
                path = path[5:].removesuffix('?mode=ro')
            elif path.startswith('file:'):
                unknown.add(f'unsupported_literal_sqlite_uri:{node.lineno}')
                return
        if not path or PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts:
            unknown.add(f'path_outside_workspace:{node.lineno}')
            return
        accesses.append({'path': str(PurePosixPath(path)), 'read': read, 'write': write,
                         'kind': kind, 'parameter': resolved.parameter, 'line': node.lineno})
        handled_lines.add(node.lineno)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            unknown.add(f'function_or_class_effects_not_resolved:{node.lineno}')
        if isinstance(node, (ast.If, ast.For, ast.While, ast.Try)) and id(node) not in guards:
            if any(isinstance(item, (ast.Assign, ast.AnnAssign, ast.AugAssign)) for child in
                   getattr(node, 'body', []) + getattr(node, 'orelse', []) for item in ast.walk(child)):
                unknown.add(f'conditional_or_repeated_bindings:{node.lineno}')
        if not isinstance(node, ast.Call):
            continue
        name = symbol(node.func)
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else ''
        keywords = {item.arg: item.value for item in node.keywords}
        if name == 'sqlite3.connect':
            expression = node.args[0] if node.args else keywords.get('database')
            resolved = value(expression)
            uri = keywords.get('uri')
            uri_true = isinstance(uri, ast.Constant) and uri.value is True
            if len(node.args) > 1 or set(keywords) - {'database', 'uri', 'timeout'}:
                unknown.add(f'unsupported_sqlite_options:{node.lineno}')
                continue
            if uri is not None and (not isinstance(uri, ast.Constant) or type(uri.value) is not bool):
                unknown.add(f'dynamic_sqlite_uri_flag:{node.lineno}')
                continue
            if resolved and resolved.uri != uri_true:
                unknown.add(f'unresolved_sqlite_uri_semantics:{node.lineno}')
                continue
            readonly = bool(uri_true and resolved and resolved.text.endswith('?mode=ro'))
            add(node, expression, True, not readonly, 'sqlite')
        elif name == 'open' or attr == 'open':
            if set(keywords) - {'file', 'mode', 'encoding', 'errors', 'newline'} or len(node.args) > (2 if name == 'open' else 1):
                unknown.add(f'unsupported_file_open_options:{node.lineno}')
                continue
            if name == 'open':
                expression = node.args[0] if node.args else keywords.get('file')
                position = 1
            else:
                expression, position = node.func.value, 0
            mode_node = keywords.get('mode', node.args[position] if len(node.args) > position else ast.Constant('r'))
            mode = value(mode_node)
            if mode is None:
                unknown.add(f'dynamic_file_mode:{node.lineno}')
            elif mode.text not in ('r', 'rt', 'rb', 'w', 'wt', 'wb', 'a', 'at', 'ab', 'x', 'xt', 'xb', 'r+', 'w+', 'a+', 'r+b', 'w+b', 'a+b'):
                unknown.add(f'unsupported_file_mode:{node.lineno}')
            else:
                add(node, expression, 'r' in mode.text or '+' in mode.text,
                    any(char in mode.text for char in 'wax+'), 'file')
        elif attr in ('read_text', 'read_bytes', 'write_text', 'write_bytes'):
            add(node, node.func.value, attr.startswith('read'), attr.startswith('write'), 'file')
        elif attr in ('getenv', 'getcwd', 'chdir', 'rename', 'replace', 'unlink', 'remove', 'rmdir', 'glob', 'rglob'):
            unknown.add(f'external_or_mutating_path_operation:{node.lineno}:{attr}')
        elif attr in ('execute', 'executemany', 'executescript'):
            sql = node.args[0] if node.args else None
            if not isinstance(sql, ast.Constant) or not isinstance(sql.value, str):
                unknown.add(f'dynamic_sql_effects:{node.lineno}')
            elif any(word in sql.value.upper() for word in ('ATTACH', 'DETACH', 'VACUUM', 'LOAD_EXTENSION', 'PRAGMA')):
                unknown.add(f'external_sql_effects:{node.lineno}')
        elif attr in ('connect', 'load', 'save', 'read_csv', 'to_csv', 'read_parquet', 'to_parquet'):
            unknown.add(f'unsupported_io_call:{node.lineno}:{attr}')

    # Recognize only direct JSON reads from a resolved with-open stream; hooks remain unknown.
    json_reads = set()
    for block in ast.walk(tree):
        if not isinstance(block, ast.With) or len(block.items) != 1:
            continue
        context = block.items[0]
        if not (isinstance(context.context_expr, ast.Call) and context.context_expr.lineno in handled_lines
                and any(access['line'] == context.context_expr.lineno and access['read'] for access in accesses)
                and isinstance(context.optional_vars, ast.Name)):
            continue
        stream = context.optional_vars.id
        for statement in block.body:
            if not isinstance(statement, (ast.Assign, ast.Expr)):
                continue
            node = statement.value
            if (isinstance(node, ast.Call) and symbol(node.func) == 'json.load' and len(node.args) == 1
                    and not node.keywords and isinstance(node.args[0], ast.Name) and node.args[0].id == stream):
                json_reads.add(f'unsupported_io_call:{node.lineno}:load')
            if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == stream for target in statement.targets):
                break
    unknown.difference_update(json_reads)
    for line in handled_lines:
        unknown.discard(f'dynamic_file_access:{line}')
    return {'script': label, 'modules': legacy['modules'],
            'inputs': sorted({entry['path'] for entry in accesses if entry['read']}),
            'outputs': sorted({entry['path'] for entry in accesses if entry['write']}),
            'accesses': accesses, 'options': options, 'unknown': sorted(unknown),
            'coverage': 'limited_static_candidates_v4_main_guard_pathlib_option_aliases', 'compatibility_proven': False}
