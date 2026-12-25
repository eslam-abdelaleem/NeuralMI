"""A census of the package neural_mi, read with ast. It changes no file.

Run from the root of the repository:  python <this file> [section ...]
Sections: defs dupnames refs sigdefaults params consts magic dupstrings private longfuncs
"""
import ast
import collections
import io
import os
import re
import sys
import tokenize

ROOT = 'neural_mi'
SECTIONS = set(sys.argv[1:]) or {'defs', 'dupnames', 'refs', 'sigdefaults', 'params', 'consts', 'magic',
                                 'dupstrings', 'private', 'longfuncs'}


def py_files(root):
    out = []
    for d, _, fs in os.walk(root):
        if '__pycache__' in d:
            continue
        for f in sorted(fs):
            if f.endswith('.py'):
                out.append(os.path.join(d, f))
    return sorted(out)


FILES = py_files(ROOT)
SRC = {f: open(f, encoding='utf-8').read() for f in FILES}
TREE = {f: ast.parse(SRC[f]) for f in FILES}


def lit(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return ast.unparse(node)


# ---- every function and method -------------------------------------------------------------------------------------
class Defs(ast.NodeVisitor):
    def __init__(self, f):
        self.f, self.stack, self.out = f, [], []

    def visit_ClassDef(self, n):
        self.out.append(('class', '.'.join(self.stack + [n.name]), n, len(self.stack)))
        self.stack.append(n.name)
        self.generic_visit(n)
        self.stack.pop()

    def visit_FunctionDef(self, n):
        self.out.append(('def', '.'.join(self.stack + [n.name]), n, len(self.stack)))
        self.stack.append(n.name)
        self.generic_visit(n)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef


ALLDEFS = {}
for f in FILES:
    v = Defs(f)
    v.visit(TREE[f])
    ALLDEFS[f] = v.out

if 'defs' in SECTIONS:
    n_def = sum(1 for f in FILES for k, *_ in ALLDEFS[f] if k == 'def')
    n_cls = sum(1 for f in FILES for k, *_ in ALLDEFS[f] if k == 'class')
    print(f'## defs: {len(FILES)} files, {sum(s.count(chr(10)) + 1 for s in SRC.values())} lines, '
          f'{n_def} functions and methods, {n_cls} classes')

# ---- a name defined at module level in more than one module --------------------------------------------------------
if 'dupnames' in SECTIONS:
    where = collections.defaultdict(list)
    for f in FILES:
        for kind, q, n, depth in ALLDEFS[f]:
            if depth == 0:
                where[q].append(f'{f}:{n.lineno}')
        for n in TREE[f].body:
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        where[t.id].append(f'{f}:{n.lineno}')
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                where[n.target.id].append(f'{f}:{n.lineno}')
    print('\n## dupnames: a module-level name defined in more than one module')
    for name, ws in sorted(where.items()):
        mods = {w.split(':')[0] for w in ws}
        if len(mods) > 1 and name not in ('__all__', 'logger', '__version__'):
            print(f'  {name}: ' + ', '.join(ws))
    print('\n## dupnames: a method or nested function name with identical body in two places')
    bodies = collections.defaultdict(list)
    for f in FILES:
        for kind, q, n, depth in ALLDEFS[f]:
            if kind != 'def':
                continue
            body = n.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body = body[1:]
            if not body:
                continue
            dump = '\n'.join(ast.dump(b) for b in body)
            nlines = (n.end_lineno - n.lineno + 1)
            if len(dump) > 300:
                bodies[dump].append(f'{f}:{n.lineno} {q} ({nlines} lines)')
    for dump, ws in bodies.items():
        if len(ws) > 1:
            print('  ' + ' == '.join(ws))

# ---- how often each module-level name is used ----------------------------------------------------------------------
if 'refs' in SECTIONS:
    other = {}
    for root in ('tests', 'docs', 'reference', 'tutorials', 'plan'):
        for d, _, fs in os.walk(root):
            if '__pycache__' in d or '_build' in d or '.ipynb_checkpoints' in d:
                continue
            for fn in fs:
                if fn.endswith(('.py', '.md', '.rst', '.ipynb', '.txt')):
                    p = os.path.join(d, fn)
                    try:
                        other[p] = open(p, encoding='utf-8').read()
                    except Exception:
                        pass
    for p in ('README.md', 'CONTRIBUTING.md'):
        other[p] = open(p, encoding='utf-8').read()
    pkg_all = '\n'.join(SRC.values())
    tests_all = '\n'.join(v for k, v in other.items() if k.startswith('tests'))
    docs_all = '\n'.join(v for k, v in other.items() if k.startswith(('docs', 'reference', 'tutorials', 'README',
                                                                      'CONTRIBUTING')))
    print('\n## refs: module-level names by where else they appear (pkg = other places in the package)')
    rows = []
    for f in FILES:
        names = []
        for kind, q, n, depth in ALLDEFS[f]:
            if depth == 0:
                names.append((q, n.lineno, kind))
        for n in TREE[f].body:
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        names.append((t.id, n.lineno, 'const'))
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                names.append((n.target.id, n.lineno, 'const'))
        for name, line, kind in names:
            if name.startswith('__') and name.endswith('__'):
                continue
            pat = re.compile(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'(?![A-Za-z0-9_])')
            n_pkg = len(pat.findall(pkg_all))
            n_self = len(pat.findall(SRC[f]))
            n_tests = len(pat.findall(tests_all))
            n_docs = len(pat.findall(docs_all))
            rows.append((f, line, kind, name, n_self, n_pkg - n_self, n_tests, n_docs))
    print('  -- named once in the whole package (its definition only) --')
    for f, line, kind, name, n_self, n_other, n_tests, n_docs in rows:
        if n_self <= 1 and n_other == 0:
            print(f'  {f}:{line} {kind} {name}: tests={n_tests} docs={n_docs}')
    print('  -- named in its own module only, never elsewhere in the package, but more than once --')
    for f, line, kind, name, n_self, n_other, n_tests, n_docs in rows:
        if n_self > 1 and n_other == 0 and not name.startswith('_'):
            print(f'  {f}:{line} {kind} {name}: self={n_self} tests={n_tests} docs={n_docs}')

# ---- literal defaults in signatures --------------------------------------------------------------------------------
if 'sigdefaults' in SECTIONS:
    print('\n## sigdefaults: a parameter whose default is a literal other than None, True, False')
    by_name = collections.defaultdict(list)
    for f in FILES:
        for kind, q, n, depth in ALLDEFS[f]:
            if kind != 'def':
                continue
            a = n.args
            pos = a.posonlyargs + a.args
            pairs = list(zip(pos[len(pos) - len(a.defaults):], a.defaults))
            pairs += [(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
            for arg, d in pairs:
                if isinstance(d, ast.Constant) and (d.value is None or isinstance(d.value, bool)):
                    continue
                by_name[arg.arg].append((ast.unparse(d), f'{f}:{n.lineno} {q}'))
    for name in sorted(by_name):
        vals = by_name[name]
        distinct = sorted({v for v, _ in vals})
        print(f'  {name}: ' + ' | '.join(distinct))
        for v, w in vals:
            print(f'      {v:<28} {w}')

# ---- parameter names -----------------------------------------------------------------------------------------------
if 'params' in SECTIONS:
    cnt = collections.Counter()
    first = {}
    for f in FILES:
        for kind, q, n, depth in ALLDEFS[f]:
            if kind != 'def':
                continue
            a = n.args
            for arg in a.posonlyargs + a.args + a.kwonlyargs:
                if arg.arg in ('self', 'cls'):
                    continue
                cnt[arg.arg] += 1
                first.setdefault(arg.arg, f'{f}:{n.lineno}')
    print(f'\n## params: {len(cnt)} distinct parameter names (name x count, first place)')
    for name in sorted(cnt):
        print(f'  {name} x{cnt[name]}  {first[name]}')

# ---- module-level constants ----------------------------------------------------------------------------------------
if 'consts' in SECTIONS:
    print('\n## consts: module-level assignments of a literal number or string')
    by_val = collections.defaultdict(list)
    for f in FILES:
        for n in TREE[f].body:
            tgt = None
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                tgt, val = n.targets[0].id, n.value
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
                tgt, val = n.target.id, n.value
            if tgt is None:
                continue
            if isinstance(val, ast.Constant) and isinstance(val.value, (int, float)) \
                    and not isinstance(val.value, bool):
                print(f'  {f}:{n.lineno} {tgt} = {ast.unparse(val)}')
                by_val[val.value].append(f'{f}:{n.lineno} {tgt}')
            elif isinstance(val, (ast.BinOp, ast.UnaryOp)):
                try:
                    v = eval(compile(ast.Expression(val), '', 'eval'), {})
                    print(f'  {f}:{n.lineno} {tgt} = {ast.unparse(val)}')
                    by_val[v].append(f'{f}:{n.lineno} {tgt}')
                except Exception:
                    pass
    print('  -- one value under two constants --')
    for v, ws in by_val.items():
        if len(ws) > 1:
            print(f'  {v}: ' + ', '.join(ws))

# ---- numbers written in code ---------------------------------------------------------------------------------------
if 'magic' in SECTIONS:
    print('\n## magic: float literals in function bodies and how often each is written (value: places)')
    places = collections.defaultdict(list)

    class V(ast.NodeVisitor):
        def __init__(self, f):
            self.f = f
            self.depth = 0

        def visit_FunctionDef(self, n):
            # skip defaults: they are in sigdefaults
            self.depth += 1
            for b in n.body:
                self.visit(b)
            self.depth -= 1

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Constant(self, n):
            if self.depth and isinstance(n.value, float):
                places[n.value].append(f'{self.f}:{n.lineno}')
            elif self.depth and isinstance(n.value, int) and not isinstance(n.value, bool) and abs(n.value) > 2:
                places[n.value].append(f'{self.f}:{n.lineno}')

    for f in FILES:
        V(f).visit(TREE[f])
    for v in sorted(places, key=lambda x: (isinstance(x, int), x)):
        ws = places[v]
        mods = sorted({w.split(':')[0].replace('neural_mi/', '') for w in ws})
        if isinstance(v, int) and len(mods) < 2:
            continue
        print(f'  {v!r} x{len(ws)}: ' + ', '.join(ws[:14]) + (' ...' if len(ws) > 14 else ''))

# ---- one long string in two places ---------------------------------------------------------------------------------
if 'dupstrings' in SECTIONS:
    print('\n## dupstrings: a string of 30 characters or more that is written in two places (docstrings left out)')
    seen = collections.defaultdict(list)
    for f in FILES:
        doc_nodes = set()
        for n in ast.walk(TREE[f]):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module, ast.AsyncFunctionDef)):
                if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
                    doc_nodes.add(id(n.body[0].value))
        for n in ast.walk(TREE[f]):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_nodes:
                s = ' '.join(n.value.split())
                if len(s) >= 30:
                    seen[s].append(f'{f}:{n.lineno}')
    for s, ws in sorted(seen.items(), key=lambda kv: -len(kv[1])):
        if len(ws) > 1:
            print(f'  x{len(ws)} {s[:110]!r}: ' + ', '.join(ws[:8]))

# ---- private names used from another module ------------------------------------------------------------------------
if 'private' in SECTIONS:
    print('\n## private: a name with a leading underscore that another module imports or reads')
    for f in FILES:
        for n in ast.walk(TREE[f]):
            if isinstance(n, ast.ImportFrom):
                for al in n.names:
                    if al.name.startswith('_') and not al.name.startswith('__'):
                        print(f'  {f}:{n.lineno} from {n.module} import {al.name}')
            elif isinstance(n, ast.Attribute) and n.attr.startswith('_') and not n.attr.startswith('__'):
                if isinstance(n.value, ast.Name) and n.value.id not in ('self', 'cls'):
                    print(f'  {f}:{n.lineno} {ast.unparse(n)}')

# ---- the longest functions -----------------------------------------------------------------------------------------
if 'longfuncs' in SECTIONS:
    print('\n## longfuncs: functions of more than 120 lines, and functions with more than 12 parameters')
    for f in FILES:
        for kind, q, n, depth in ALLDEFS[f]:
            if kind != 'def':
                continue
            nl = n.end_lineno - n.lineno + 1
            npar = len(n.args.posonlyargs + n.args.args + n.args.kwonlyargs)
            if nl > 120 or npar > 12:
                print(f'  {f}:{n.lineno} {q}: {nl} lines, {npar} parameters')
