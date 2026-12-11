"""Static effect classification for a bounded inspection subset; never execute code."""
import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path

from ..v3.checkpoint import safe_file


class UnsupportedInspection(ValueError):
    pass


@dataclass(frozen=True)
class Value:
    kind: str
    data: object = None


class Inspection:
    def __init__(self, workspace):
        self.workspace = workspace
        self.files, self.roots = set(), set()
        self.names = {name: Value('builtin', name) for name in
                      ('open', 'print', 'sorted', 'len', 'str', 'int', 'float', 'bool', 'bytes',
                       'sum', 'min', 'max', 'all', 'any', 'enumerate', 'range')}
        self.reserved = set(self.names)
        self.names['__name__'] = Value('literal', '__main__')
        self.reserved.add('__name__')

    def reject(self, node, reason):
        raise UnsupportedInspection(f'{reason}:line_{getattr(node, "lineno", 0)}')

    def pure(self, value):
        return value.kind in ('literal', 'scalar', 'text', 'bytes', 'path', 'meta_path', 'meta_name',
                              'sequence', 'tuple', 'json_data', 'walk_dirs', 'walk_files', 'path_iter')

    def assign(self, target, value):
        if isinstance(target, ast.Name) and target.id not in self.reserved:
            self.names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and value.kind == 'tuple' and len(target.elts) == len(value.data):
            for child, item in zip(target.elts, value.data):
                self.assign(child, item)
        elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
              and self.names.get(target.value.id, Value('unknown')).kind == 'walk_dirs'
              and isinstance(target.slice, ast.Slice)
              and target.slice.lower is target.slice.upper is target.slice.step is None
              and value.kind == 'sequence'):
            # os.walk's local directory list may be filtered; filesystem writes remain unsupported.
            return
        else:
            self.reject(target, 'unsupported_assignment')

    def literal_path(self, node, value):
        if value.kind not in ('literal', 'path') or not isinstance(value.data, str):
            self.reject(node, 'unresolved_file_path')
        if '..' in Path(value.data).parts:
            self.reject(node, 'path_parent_traversal')
        path = safe_file(self.workspace, value.data)
        return str(path.relative_to(self.workspace))

    def read(self, node, value):
        path = self.literal_path(node, value)
        file = safe_file(self.workspace, path)
        if file.exists() and not file.is_file():
            self.reject(node, 'non_regular_content_input')
        self.files.add(path)
        return path

    def module(self, node, name):
        if name not in ('os', 'os.path', 'pathlib', 'json', 'hashlib', 'sys', 'platform'):
            self.reject(node, 'unsupported_import')
        top = name.split('.')[0]
        if any(safe_file(self.workspace, path).exists() for path in (top + '.py', top + '/__init__.py')):
            self.reject(node, 'local_import_effects')
        return Value('module', name)

    def attribute(self, node, base, name):
        functions = {'os': {'walk', 'getcwd', 'listdir'}, 'os.path': {'join', 'getsize', 'exists', 'isfile', 'isdir'},
            'pathlib': {'Path'}, 'json': {'load', 'loads', 'dumps'},
            'hashlib': {'sha256', 'sha512', 'sha1', 'md5'}, 'platform': {'python_version', 'system', 'machine'}}
        if base.kind == 'module' and base.data == 'os' and name == 'path':
            return Value('module', 'os.path')
        if base.kind == 'module' and name in functions.get(base.data, set()):
            return Value('function', base.data + '.' + name)
        if base == Value('module', 'sys') and name in ('executable', 'version', 'prefix', 'base_prefix', 'platform'):
            return Value('text')
        methods = {'read_handle': {'read', 'readlines', 'close'}, 'hash': {'update', 'hexdigest', 'digest'},
            'path': {'read_text', 'read_bytes', 'open', 'exists', 'is_file', 'is_dir', 'stat', 'iterdir', 'glob', 'rglob', 'joinpath'},
            'meta_path': {'exists', 'is_file', 'is_dir', 'stat'}, 'json_data': {'get', 'items', 'keys', 'values'},
            'text': {'strip', 'rstrip', 'lstrip', 'split', 'startswith', 'endswith', 'encode'},
            'bytes': {'strip', 'rstrip', 'lstrip', 'split', 'startswith', 'endswith', 'decode'}}
        if base.kind in ('path', 'meta_path') and name in ('name', 'suffix', 'stem'):
            return Value('text')
        if base.kind == 'path' and name == 'parent':
            return Value('path', str(Path(base.data).parent))
        if base.kind == 'stat' and name in ('st_size', 'st_mtime', 'st_mtime_ns', 'st_mode'):
            return Value('scalar')
        if name in methods.get(base.kind, set()):
            return Value('method', (base, name))
        self.reject(node, 'unsupported_attribute')

    def expr(self, node):
        if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, bool, bytes, type(None)):
            return Value('bytes') if isinstance(node.value, bytes) else Value('literal', node.value)
        if isinstance(node, ast.Name) and node.id in self.names:
            return self.names[node.id]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            values = [self.expr(item) for item in node.elts]
            if not all(self.pure(value) for value in values):
                self.reject(node, 'non_data_collection')
            if isinstance(node, ast.Tuple):
                return Value('tuple', tuple(values))
            return Value('sequence', values[0] if values and all(value == values[0] for value in values) else Value('scalar'))
        if isinstance(node, ast.Dict):
            values = [self.expr(item) for item in node.keys + node.values if item is not None]
            if any(key is None for key in node.keys) or not all(self.pure(value) for value in values):
                self.reject(node, 'unsupported_dictionary')
            return Value('json_data')
        if isinstance(node, ast.Attribute):
            return self.attribute(node, self.expr(node.value), node.attr)
        if isinstance(node, ast.Call):
            if any(isinstance(arg, ast.Starred) for arg in node.args) or any(k.arg is None for k in node.keywords):
                self.reject(node, 'expanded_call_arguments')
            function = self.expr(node.func)
            args = [self.expr(arg) for arg in node.args]
            keywords = {key.arg: self.expr(key.value) for key in node.keywords}
            if function == Value('builtin', 'open'):
                if not 1 <= len(args) <= 2 or set(keywords) - {'mode', 'encoding'}:
                    self.reject(node, 'unsupported_open_arguments')
                if len(args) == 2 and 'mode' in keywords:
                    self.reject(node, 'duplicate_open_mode')
                mode = args[1] if len(args) == 2 else keywords.get('mode', Value('literal', 'r'))
                if mode.kind != 'literal' or mode.data not in ('r', 'rt', 'rb'):
                    self.reject(node, 'non_read_only_open_mode')
                if 'encoding' in keywords and (keywords['encoding'].kind != 'literal'
                                               or not isinstance(keywords['encoding'].data, str)):
                    self.reject(node, 'unresolved_encoding')
                path = self.read(node, args[0])
                return Value('read_handle', (path, mode.data))
            if function.kind == 'builtin':
                if not all(self.pure(value) for value in args):
                    self.reject(node, 'unsupported_data_call')
                if function.data == 'print':
                    if set(keywords) - {'sep', 'end', 'flush'} or any(v.kind != 'literal' for v in keywords.values()):
                        self.reject(node, 'non_stdout_print_or_dynamic_options')
                    return Value('literal', None)
                if function.data == 'range' and 1 <= len(args) <= 3 and not keywords:
                    return Value('sequence', Value('scalar'))
                if function.data == 'enumerate' and 1 <= len(args) <= 2 and not keywords:
                    return Value('sequence', Value('tuple', (Value('scalar'), self.element(node, args[0]))))
                if set(keywords) - ({'reverse'} if function.data == 'sorted' else set()) or any(v.kind != 'literal' for v in keywords.values()):
                    self.reject(node, 'unsupported_data_call_options')
                if len(args) != 1:
                    self.reject(node, 'unsupported_data_call_arity')
                if function.data == 'sorted':
                    return Value('sequence', self.element(node, args[0]))
                if function.data == 'str' and args[0].kind == 'literal':
                    return Value('literal', str(args[0].data))
                return Value('text' if function.data == 'str' else 'bytes' if function.data == 'bytes' else 'scalar')
            if function == Value('function', 'pathlib.Path'):
                if keywords or not args or any(arg.kind not in ('literal', 'path') or not isinstance(arg.data, str) for arg in args):
                    self.reject(node, 'unresolved_path_constructor')
                return Value('path', self.literal_path(node, Value('literal', str(Path(*(arg.data for arg in args))))))
            if function == Value('function', 'os.walk'):
                if len(args) != 1 or keywords:
                    self.reject(node, 'unsupported_walk_arguments')
                root = self.literal_path(node, args[0])
                self.roots.add(root)
                return Value('walk', root)
            if function == Value('function', 'os.path.join'):
                if not keywords and args and all(arg.kind in ('literal', 'path') and isinstance(arg.data, str) for arg in args):
                    return Value('literal', self.literal_path(node, Value('literal', str(Path(*(arg.data for arg in args))))))
                if not keywords and len(args) >= 2 and args[0].kind in ('literal', 'path'):
                    root = self.literal_path(node, args[0])
                    if all(arg == Value('meta_name', root) for arg in args[1:]):
                        return Value('meta_path', root)
                if (keywords or len(args) < 2 or args[0].kind != 'meta_path'
                        or any(arg.kind != 'meta_name' or arg.data != args[0].data for arg in args[1:])):
                    self.reject(node, 'unresolved_metadata_join')
                return args[0]
            if function == Value('function', 'os.path.getsize'):
                if keywords or len(args) != 1:
                    self.reject(node, 'unresolved_metadata_stat')
                if args[0].kind != 'meta_path':
                    self.roots.add(self.literal_path(node, args[0]))
                return Value('scalar')
            if function.kind == 'function' and function.data in ('os.getcwd', 'platform.python_version', 'platform.system', 'platform.machine'):
                if args or keywords:
                    self.reject(node, 'unsupported_probe_arguments')
                return Value('text')
            if function.kind == 'function' and function.data in ('os.listdir', 'os.path.exists', 'os.path.isfile', 'os.path.isdir'):
                if keywords or len(args) != 1:
                    self.reject(node, 'unsupported_metadata_arguments')
                path = self.literal_path(node, args[0])
                self.roots.add(path)
                return Value('sequence', Value('meta_name', path)) if function.data == 'os.listdir' else Value('scalar')
            if function.kind == 'function' and function.data in ('json.load', 'json.loads', 'json.dumps'):
                if len(args) != 1:
                    self.reject(node, 'unsupported_json_arity')
                if function.data == 'json.dumps' and self.pure(args[0]):
                    if set(keywords) <= {'sort_keys', 'ensure_ascii', 'indent'} and all(v.kind == 'literal' for v in keywords.values()):
                        return Value('text')
                if not keywords and ((function.data == 'json.load' and args[0].kind == 'read_handle')
                        or (function.data == 'json.loads' and args[0].kind in ('text', 'bytes', 'literal'))):
                    return Value('json_data')
                self.reject(node, 'json_hooks_or_unresolved_source')
            if function.kind == 'function' and function.data.startswith('hashlib.'):
                if keywords or len(args) > 1 or args and args[0].kind != 'bytes':
                    self.reject(node, 'unsupported_hash_arguments')
                return Value('hash', function.data)
            if function.kind == 'method':
                return self.method(node, function.data[0], function.data[1], args, keywords)
            self.reject(node, 'unsupported_function')
        if isinstance(node, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
            children = ([node.left, *node.comparators] if isinstance(node, ast.Compare)
                        else node.values if isinstance(node, ast.BoolOp) else [node.operand])
            if not all(self.pure(self.expr(child)) for child in children):
                self.reject(node, 'non_data_condition')
            return Value('scalar')
        if isinstance(node, ast.BinOp):
            left, right = self.expr(node.left), self.expr(node.right)
            if isinstance(node.op, (ast.Div, ast.Add)) and left.kind == 'path' and right.kind == 'literal' and isinstance(right.data, str):
                if isinstance(node.op, ast.Add):
                    self.reject(node, 'path_addition')
                return Value('path', self.literal_path(node, Value('literal', str(Path(left.data) / right.data))))
            if isinstance(node.op, ast.Add) and left.kind == right.kind == 'literal' and isinstance(left.data, str) and isinstance(right.data, str):
                return Value('literal', left.data + right.data)
            if not self.pure(left) or not self.pure(right):
                self.reject(node, 'non_data_arithmetic')
            return Value('scalar')
        if isinstance(node, ast.Subscript):
            base = self.expr(node.value)
            index = self.expr(node.slice)
            if base.kind not in ('json_data', 'sequence', 'tuple', 'text', 'bytes') or not self.pure(index):
                self.reject(node, 'unsupported_data_subscript')
            if base.kind == 'tuple' and index.kind == 'literal' and type(index.data) is int:
                try:
                    return base.data[index.data]
                except IndexError:
                    self.reject(node, 'tuple_index_out_of_range')
            return Value('json_data') if base.kind == 'json_data' else self.element(node, base) if base.kind in ('sequence', 'tuple') else base
        if isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.Constant):
                    continue
                if not isinstance(part, ast.FormattedValue) or not self.pure(self.expr(part.value)):
                    self.reject(node, 'unsupported_formatted_value')
                if part.format_spec is not None and not self.pure(self.expr(part.format_spec)):
                    self.reject(node, 'unsupported_format_spec')
            return Value('text')
        if isinstance(node, ast.IfExp):
            values = [self.expr(child) for child in (node.test, node.body, node.orelse)]
            if not all(self.pure(value) for value in values):
                self.reject(node, 'non_data_conditional')
            return values[1] if values[1] == values[2] else Value('scalar')
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            before = dict(self.names)
            for generator in node.generators:
                if generator.is_async:
                    self.reject(node, 'async_comprehension')
                self.assign(generator.target, self.element(generator, self.expr(generator.iter)))
                if not all(self.pure(self.expr(condition)) for condition in generator.ifs):
                    self.reject(node, 'non_data_filter')
            result = self.expr(node.elt)
            if not self.pure(result):
                self.reject(node, 'non_data_comprehension')
            self.names = before
            return Value('sequence', result)
        self.reject(node, 'unsupported_expression')

    def method(self, node, base, name, args, keywords):
        if base.kind == 'path' and name == 'joinpath':
            if keywords or not args or any(v.kind != 'literal' or not isinstance(v.data, str) for v in args):
                self.reject(node, 'unresolved_joinpath')
            return Value('path', self.literal_path(node, Value('literal', str(Path(base.data).joinpath(*(v.data for v in args))))))
        if base.kind == 'path' and name in ('read_text', 'read_bytes', 'open'):
            if name == 'open':
                # Use the same read-only open validation for pathlib and builtin handles.
                call = ast.Call(func=ast.Name(id='open'), args=[ast.Constant(base.data), *node.args], keywords=node.keywords)
                return self.expr(ast.copy_location(call, node))
            if args or set(keywords) - ({'encoding', 'errors'} if name == 'read_text' else set()) or any(v.kind != 'literal' for v in keywords.values()):
                self.reject(node, 'unsupported_path_read_options')
            self.read(node, base)
            return Value('text' if name == 'read_text' else 'bytes')
        if base.kind in ('path', 'meta_path') and name in ('exists', 'is_file', 'is_dir', 'stat', 'iterdir', 'glob', 'rglob'):
            if keywords or (args and name not in ('glob', 'rglob')):
                self.reject(node, 'unsupported_path_metadata_options')
            if name in ('glob', 'rglob'):
                if len(args) != 1 or args[0].kind != 'literal' or not isinstance(args[0].data, str) or '..' in Path(args[0].data).parts or Path(args[0].data).is_absolute():
                    self.reject(node, 'unresolved_glob')
            self.roots.add(base.data)
            return Value('path_iter', base.data) if name in ('iterdir', 'glob', 'rglob') else Value('stat') if name == 'stat' else Value('scalar')
        if base.kind == 'read_handle':
            if keywords or len(args) > (1 if name in ('read', 'readlines') else 0) or args and (args[0].kind != 'literal' or type(args[0].data) is not int):
                self.reject(node, 'unsupported_read_arguments')
            data = Value('bytes' if 'b' in base.data[1] else 'text')
            return Value('sequence', data) if name == 'readlines' else Value('literal', None) if name == 'close' else data
        if base.kind == 'hash':
            if keywords or (name == 'update' and (len(args) != 1 or args[0].kind != 'bytes')) or name != 'update' and args:
                self.reject(node, 'unsupported_hash_method')
            return Value('literal', None) if name == 'update' else Value('bytes' if name == 'digest' else 'text')
        if base.kind in ('text', 'bytes', 'json_data') and not keywords and all(self.pure(v) for v in args):
            if base.kind == 'json_data':
                return Value('sequence', Value('tuple', (Value('json_data'), Value('json_data')))) if name == 'items' else Value('sequence', Value('json_data')) if name in ('keys', 'values') else Value('json_data')
            return Value('bytes') if name == 'encode' else Value('text') if name == 'decode' else Value('sequence', Value(base.kind)) if name == 'split' else Value('scalar') if name in ('startswith', 'endswith') else Value(base.kind)
        self.reject(node, 'unsupported_method')

    def element(self, node, value):
        if value.kind in ('walk_dirs', 'walk_files'):
            return Value('meta_name', value.data)
        if value.kind == 'sequence':
            return value.data
        if value.kind == 'tuple':
            return value.data[0] if value.data and all(v == value.data[0] for v in value.data) else Value('scalar')
        if value.kind == 'path_iter':
            return Value('meta_path', value.data)
        if value.kind in ('json_data', 'read_handle', 'text'):
            return Value('json_data' if value.kind == 'json_data' else 'bytes' if value.kind == 'read_handle' and 'b' in value.data[1] else 'text')
        self.reject(node, 'unsupported_iteration')

    def body(self, statements):
        for node in statements:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name.split('.')[0]
                    if name in self.names:
                        self.reject(node, 'unsupported_import_or_shadowing')
                    module = self.module(node, alias.name)
                    self.names[name] = module if alias.asname or '.' not in alias.name else self.module(node, alias.name.split('.')[0])
                    self.reserved.add(name)
            elif isinstance(node, ast.ImportFrom) and not node.level:
                module = self.module(node, node.module)
                for alias in node.names:
                    name = alias.asname or alias.name
                    if name in self.names:
                        self.reject(node, 'import_shadowing')
                    self.names[name] = self.attribute(node, module, alias.name)
                    self.reserved.add(name)
            elif isinstance(node, ast.Expr):
                self.expr(node.value)
            elif isinstance(node, ast.Assign):
                value = self.expr(node.value)
                for target in node.targets:
                    self.assign(target, value)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                self.expr(node.annotation)  # Unknown annotation callbacks remain outside this subset.
                self.assign(node.target, self.expr(node.value))
            elif isinstance(node, ast.If):
                if not self.pure(self.expr(node.test)):
                    self.reject(node, 'non_data_condition')
                before = dict(self.names)
                self.body(node.body)
                first = dict(self.names)
                self.names = dict(before)
                self.body(node.orelse)
                second = dict(self.names)
                self.names = {name: first[name] if first.get(name) == second.get(name) else
                              Value('scalar') if self.pure(first[name]) and self.pure(second[name]) else Value('unknown')
                              for name in first.keys() | second.keys() if name in first and name in second}
            elif isinstance(node, ast.Pass):
                continue
            elif isinstance(node, ast.For) and not node.orelse:
                iterator = self.expr(node.iter)
                if iterator.kind == 'walk' and isinstance(node.target, (ast.Tuple, ast.List)) and len(node.target.elts) == 3:
                    for target, kind in zip(node.target.elts, ('meta_path', 'walk_dirs', 'walk_files')):
                        self.assign(target, Value(kind, iterator.data))
                else:
                    self.assign(node.target, self.element(node, iterator))
                self.body(node.body)
            elif isinstance(node, ast.With) and len(node.items) == 1:
                item = node.items[0]
                handle = self.expr(item.context_expr)
                if handle.kind != 'read_handle' or item.optional_vars is None:
                    self.reject(node, 'unsupported_context_manager')
                self.assign(item.optional_vars, handle)
                self.body(node.body)
            else:
                self.reject(node, 'unsupported_statement')


def analyze_inspection(source, workspace):
    if len(source.encode('utf-8')) > 20_000:
        return {'supported': False, 'reason': 'Inline source exceeds 20 KB'}
    try:
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 512:
            raise UnsupportedInspection('Inline source exceeds 512 AST nodes')
        analysis = Inspection(Path(workspace).resolve())
        analysis.body(tree.body)
    except (SyntaxError, UnsupportedInspection, ValueError, RecursionError) as error:
        return {'supported': False, 'reason': str(error)}
    return {'supported': True, 'files': sorted(analysis.files), 'metadata_roots': sorted(analysis.roots),
            'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
            'scope': 'Bounded data, read-only file/JSON/hash operations, workspace metadata and runtime probes; syntax effects only, no binary provenance or reusable current facts'}
