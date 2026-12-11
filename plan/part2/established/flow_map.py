"""The map of the library, measured.

Part 1 reads the imports of every module of the package and puts each module into its layer. The layers are the
ones of `tests/test_layers.py`. It counts the imports from each layer into each layer, the imports that point to a
higher layer, the imports inside a function and the groups of modules that import each other in a circle.

Part 2 runs nine public calls under a profiler. It records which module calls which, how often one call runs the
functions that a call should run once, the calls from a module into a module of a higher layer (a function that
was passed down as an argument), and the order in which the stages of a call are first entered.

Run it from the root of the repository with `python plan/part2/established/flow_map.py 2>/dev/null`. It takes
about 20 seconds.

Output on 10 Dec 2026 (commit f2a49a2, CPU):

    PART 1. THE IMPORTS
    modules: 71 | imports between modules: 334 | modules without a layer in the test: []
    imports that point to a higher layer: 0 []
    imports inside a function: 0 []
    groups of modules that import each other in a circle: 0 []
    imports from a layer (row) into a layer (column), without a package and its own modules:
                0    1    2    3    4    5    6    7
      0 found    7    0    0    0    0    0    0    0
      1 data    24   33    0    0    0    0    0    0
      2 learn   33   11   13    0    0    0    0    0
      3 estim   25   23   21   17    0    0    0    0
      4 analy   12    7    7   14    3    0    0    0
      5 engin   10    9   14    8    4    1    0    0
      6 front    3    0    1    1    0    1    0    0
      7 packa    0    0    0    0    0    0    0    0
    imports inside one layer: 74
      layer 0: config->defaults; config->places; parallel->messages; parallel->repeats; places->defaults; repeats->messages; units->defaults
      layer 1: data.check->data.processors; data.check->transforms; data.create->data.arrays; data.create->data.plan; data.dataset->data.grid; data.offsets->data.create; data.offsets->data.plan; data.offsets->data.rows; data.plan->data.arrays; data.plan->data.dataset; data.plan->data.grid; data.plan->data.processors; data.plan->data.processors.categorical; data.plan->data.processors.continuous; data.plan->data.rows; data.plan->data.shifters; data.processors.base->data.arrays; data.processors.binned->data.grid; data.processors.binned->data.processors.base; data.processors.binned->data.processors.spikes; data.processors.categorical->data.grid; data.processors.categorical->data.processors.base; data.processors.continuous->data.grid; data.processors.continuous->data.processors.base; data.processors.spikes->data.processors.base; data.rows->data.grid; data.shifters->data.grid; data.shifters->data.processors.
      layer 2: models.critics->models.embeddings; models.decoders->models.embeddings; models.factory->models.critics; models.factory->models.embeddings; models.io->models.factory; results->training.epochs; training.epochs->training.split; training.trainer->estimators; training.trainer->models.critics; training.trainer->training.augmentations; training.trainer->training.epochs; training.trainer->training.spectrum; training.trainer->training.split
      layer 3: analysis.assemble->analysis.grid; analysis.assemble->analysis.quantity; analysis.estimate->analysis.assemble; analysis.estimate->analysis.grid; analysis.estimate->analysis.ladder; analysis.estimate->analysis.quantity; analysis.estimate->analysis.runner; analysis.estimate->analysis.task; analysis.ladder->analysis.grid; analysis.ladder->analysis.quantity; analysis.ladder->analysis.runner; analysis.ladder->analysis.task; analysis.permutation->analysis.assemble; analysis.permutation->analysis.grid; analysis.permutation->analysis.runner; analysis.runner->analysis.task; analysis.task->analysis.grid
      layer 4: analysis.modes->analysis.dimensionality; analysis.modes->analysis.pairwise; analysis.modes->analysis.precision
      layer 5: engine->validation
    modules of each layer:
      0 foundations: config, defaults, devices, exceptions, messages, parallel, places, repeats, seeds, units
      1 data and figures: data, data.arrays, data.check, data.corruption, data.create, data.dataset, data.grid, data.offsets, data.plan, data.processors, data.processors.base, data.processors.binned, data.processors.categorical, data.processors.continuous, data.processors.spikes, data.rows, data.shifters, data.streams, transforms, visualize, visualize.animate, visualize.figures, visualize.plot
      2 learning core and results: estimators, estimators.bounds, estimators.gaussian, estimators.ksg, models, models.critics, models.decoders, models.embeddings, models.factory, models.io, results, training, training.augmentations, training.epochs, training.optim, training.spectrum, training.split, training.trainer
      3 estimation: analysis.assemble, analysis.estimate, analysis.grid, analysis.ladder, analysis.permutation, analysis.quantity, analysis.runner, analysis.task
      4 analyses: analysis, analysis.dimensionality, analysis.lag, analysis.modes, analysis.pairwise, analysis.precision
      5 engine: engine, validation
      6 front: generators, generators.oracle, quantities
      7 package: neural_mi

    PART 2. THE CALLS
    how often one public call runs a function (columns: the nine calls, in the order below)
      call 1: mi(x, y)
      call 2: mi(x, y, window_size=5)
      call 3: mi(x, y, lag=[0, 1])
      call 4: mi(x, pairwise=True)
      call 5: mi(x, y, rigorous=Rigorous(n_chunks=[1, 2]))
      call 6: mi(x, y, permutation=Permutation(n_permutations=2))
      call 7: transfer_entropy(source=x, target=y, history_window=2)
      call 8: dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2)
      call 9: coding_precision(x, y, corruption_levels=[0.0, 0.5])
      resolve_call                 1     1     1     1     1     1     1     1     1
      resolve_streams              1     1     1     1     1     1     1     1     1
      resolve_stream               2     4     2     2     2     2     2     2     2
      RowPlan.__init__             1     1     2     5     4     3     1     8     2
      pair_plan                    1     1     2     1     1     3     1     7     1
      _streams_of                  0     0     0     1     0     0     0     1     0
      _part                        1     1     2     0     1     3     1     0     0
      scaled_streams               1     1     2     1     1     1     1     1     1
      mode_defaults                0     0     0     0     0     0     0     2     0
      base_settings                1     1     2     1     1     1     1     1     1
      validate                     2     2     5     2     2     2     2     2     2
      apply_defaults               1     1     2     1     1     1     1     1     1
      samples_in                   0    16     0     0     0     0     0     0     0
      sample_clock                 0    12     0     0     0     0     0     0     0
      produce                      1     1     2     1     1     3     1     1     1
      estimates                    1     1     2     1     1     3     1     0     0
      run_tasks                    1     1     2     1     1     4     1     2     0
      make_task                    1     1     2     3     3     3     2     6     1
      run_training_task            2     1     2     3     3     3     2     7     2
      build_critic                 2     0     0     0     0     0     0     7     2
      train                        1     0     0     0     0     0     0     6     1
      build_results                1     1     2     1     1     1     1     1     1
      convert_record               1     1     2     3     4     3     2     6     2
      _estimate                    1     1     2     1     1     1     1     1     1
      _run_preparation_grid        0     0     1     0     0     0     0     0     0
      _lagged_streams              0     0     1     0     0     0     0     0     0
      view_of                      1     1     2     1     1     1     1     1     1

    calls at run time from a module into a module of a higher layer (a function that was passed down):
      data.plan (layer 1) -> engine (layer 5): 18
      analysis.permutation (layer 3) -> analysis.modes (layer 4): 2

    the stages of call 2 in the order in which they are first entered (engine, modes, estimate, runner, assemble):
      quantities._named.<locals>.checked > quantities.mi > engine.run > analysis.runner.one_call > engine.resolve_call > engine._pairs_of > validation._normalise_grid > engine._grid_with_lags > engine._grid_with_window > engine._call_quantity > validation._warn_ineffective_settings > validation._unread_settings > validation._check_estimator_options > validation._check_grid > validation._check_requests > engine._described_signals > engine._where_described > engine._argument_of > data.plan.resolve_streams > engine.resolve_call.<locals>.where > data.plan.resolve_stream > engine._signals_record > engine._run > engine.Call.data > validation._stream_processors > engine._preparation_grid > engine._n_pairs > engine.Call.x_stream > engine._n_channels > analysis.modes.networks_of > engine._announce_call > engine._estimate > validation.ParameterValidator.__init__ > validation.ParameterValidator.validate > validation.ParameterValidator._validate_base > validation._check_type > validation.ParameterValidator._validate_mode_settings > validation.ParameterValidator.apply_defaults > analysis.modes.mode_settings > engine._warn_depths_beside_a_list > validation.check_encoders > engine._announce_loss > validation.DataValidator.__init__ > validation.DataValidator.validate > validation.DataValidator._validate_stream > validation.DataValidator._validate_type > validation.DataValidator._validate_shape > validation.DataValidator._validate_values > validation.DataValidator._validate_compatibility > analysis.modes.named > data.plan.RowPlan.__init__ > analysis.estimate._warn_small_sample > analysis.estimate._report_rows > analysis.estimate._listed > analysis.estimate._warn_if_shift_windows_dead > engine._params_of > analysis.modes.produce > analysis.estimate.produce_estimates > analysis.estimate._part > analysis.estimate.pair_plan > analysis.estimate.estimates > analysis.estimate.term_tasks > analysis.estimate.grid_tasks > analysis.task.make_task > analysis.runner.run_tasks > analysis.runner.workers_for > analysis.runner._warn_memory > analysis.runner.with_device > analysis.runner.choose_device > analysis.task.run_training_task > analysis.task._seed_generators > analysis.task._seeds > analysis.task._dataset > analysis.task._input_sizes > analysis.task._reported > analysis.task._nonparametric > analysis.task._retention > analysis.estimate._plain_estimates > analysis.estimate.results_by_term > analysis.assemble.single_network_rows > analysis.assemble.network_values > analysis.assemble.convert_record > analysis.assemble.embedding_values > analysis.estimate._produced > analysis.modes.view_of > analysis.assemble.build_results > analysis.assemble.aggregate > analysis.assemble._warn_zero_repeats > analysis.assemble.shown_as
"""
import ast, collections, importlib.util, sys, warnings
from pathlib import Path
import numpy as np

REPO = Path('.').resolve()
PKG = REPO / 'neural_mi'
spec = importlib.util.spec_from_file_location('layers_test', REPO / 'tests' / 'test_layers.py')
layers_test = importlib.util.module_from_spec(spec); spec.loader.exec_module(layers_test)
LAYER_OF = layers_test.LAYER_OF

def module_name(path):
    rel = path.relative_to(PKG).with_suffix('')
    parts = [p for p in rel.parts if p != '__init__']
    return '.'.join(parts) if parts else 'neural_mi'

def layer(mod):
    while mod not in LAYER_OF and '.' in mod: mod = mod.rsplit('.', 1)[0]
    return LAYER_OF.get(mod)

# ---------------------------------------------------------------- Part 1: the imports
modules = {module_name(p): p for p in sorted(PKG.rglob('*.py'))}
edges, deferred = collections.defaultdict(set), []
def target_of(node, mod, is_pkg):
    out = []
    if isinstance(node, ast.Import):
        out = [a.name for a in node.names if a.name.startswith('neural_mi')]
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0:
            if node.module and node.module.startswith('neural_mi'):
                out = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        else:
            base = mod.split('.') if mod != 'neural_mi' else []
            if not is_pkg: base = base[:-1]
            base = base[:len(base) - (node.level - 1)] if node.level > 1 else base
            stem = '.'.join(['neural_mi'] + base + ([node.module] if node.module else []))
            out = [stem] + [f"{stem}.{a.name}" for a in node.names]
    found = set()
    for name in out:
        name = name[len('neural_mi.'):] if name.startswith('neural_mi.') else ('neural_mi' if name == 'neural_mi' else name)
        while name and name not in modules and '.' in name: name = name.rsplit('.', 1)[0]
        if name in modules and name != mod: found.add(name)
    return found
for mod, path in modules.items():
    tree = ast.parse(path.read_text())
    is_pkg = path.name == '__init__.py'
    top = set(id(n) for n in tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for t in target_of(node, mod, is_pkg):
                edges[mod].add(t)
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(fn):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for t in target_of(node, mod, is_pkg): deferred.append((mod, fn.name, t))
n_edges = sum(len(v) for v in edges.values())
by_layer = collections.Counter(); upward, same = [], []
for a, ts in edges.items():
    for b in ts:
        la, lb = layer(a), layer(b)
        if la is None or lb is None: continue
        if a == 'neural_mi' or (b != 'neural_mi' and a.startswith(b + '.')) or b.startswith(a + '.'): continue   # a package and its own modules
        by_layer[(la, lb)] += 1
        if lb > la: upward.append((a, b))
        if lb == la: same.append((a, b))
# cycles among modules (Tarjan)
index, low, stack, on, sccs, counter = {}, {}, [], set(), [], [0]
def strong(v):
    index[v] = low[v] = counter[0]; counter[0] += 1; stack.append(v); on.add(v)
    for w in edges.get(v, ()):
        if w.startswith(v + '.') or v.startswith(w + '.') or 'neural_mi' in (v, w): continue
        if w not in index: strong(w); low[v] = min(low[v], low[w])
        elif w in on: low[v] = min(low[v], index[w])
    if low[v] == index[v]:
        comp = []
        while True:
            w = stack.pop(); on.discard(w); comp.append(w)
            if w == v: break
        if len(comp) > 1: sccs.append(comp)
sys.setrecursionlimit(10000)
for v in modules:
    if v not in index: strong(v)
print("PART 1. THE IMPORTS")
print(f"modules: {len(modules)} | imports between modules: {n_edges} | modules without a layer in the test: {[m for m in modules if layer(m) is None]}")
print(f"imports that point to a higher layer: {len(upward)} {upward[:6]}")
print(f"imports inside a function: {len(deferred)} {deferred[:6]}")
print(f"groups of modules that import each other in a circle: {len(sccs)} {sccs[:4]}")
names = {0: 'foundations', 1: 'data and figures', 2: 'learning core and results', 3: 'estimation', 4: 'analyses', 5: 'engine', 6: 'front', 7: 'package'}
print("imports from a layer (row) into a layer (column), without a package and its own modules:")
print("        " + ''.join(f"{c:>5d}" for c in range(8)))
for r in range(8): print(f"  {r} {names[r][:5]:5s}" + ''.join(f"{by_layer.get((r, c), 0):>5d}" for c in range(8)))
print(f"imports inside one layer: {len(same)}")
for r in range(7):
    inside = sorted((a, b) for a, b in same if layer(a) == r)
    if inside: print(f"  layer {r}: " + '; '.join(f"{a}->{b}" for a, b in inside)[:900])
print("modules of each layer:")
for r in range(8): print(f"  {r} {names[r]}: " + ', '.join(sorted(m for m in modules if layer(m) == r)))

# ---------------------------------------------------------------- Part 2: the calls
import neural_mi as nmi
rng = np.random.default_rng(0)
x = rng.normal(size=(300, 3)); y = x + 0.5 * rng.normal(size=(300, 3))
KSG = nmi.Estimator('ksg'); Q = dict(verbose=False, show_progress=False, seed=0); T1 = nmi.Training(max_epochs=1)
CALLS = collections.OrderedDict([
    ("mi(x, y)", lambda: nmi.mi(x, y, training=T1, **Q)),
    ("mi(x, y, window_size=5)", lambda: nmi.mi(x, y, window_size=5, estimator=KSG, **Q)),
    ("mi(x, y, lag=[0, 1])", lambda: nmi.mi(x, y, lag=[0, 1], estimator=KSG, **Q)),
    ("mi(x, pairwise=True)", lambda: nmi.mi(x, pairwise=True, estimator=KSG, **Q)),
    ("mi(x, y, rigorous=Rigorous(n_chunks=[1, 2]))", lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2]), estimator=KSG, **Q)),
    ("mi(x, y, permutation=Permutation(n_permutations=2))", lambda: nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=2), estimator=KSG, **Q)),
    ("transfer_entropy(source=x, target=y, history_window=2)", lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, estimator=KSG, **Q)),
    ("dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2)", lambda: nmi.dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2, training=T1, **Q)),
    ("coding_precision(x, y, corruption_levels=[0.0, 0.5])", lambda: nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], training=T1, **Q)),
])
def mod_of(code):
    f = code.co_filename
    if '/neural_mi/' not in f: return None
    rel = f.split('/neural_mi/', 1)[1][:-3].replace('/', '.')
    return rel[:-9] if rel.endswith('.__init__') else ('neural_mi' if rel == '__init__' else rel)
WATCH = ['resolve_call', 'resolve_streams', 'resolve_stream', 'RowPlan.__init__', 'pair_plan', '_streams_of', '_part', 'scaled_streams', 'mode_defaults',
         'base_settings', 'validate', 'apply_defaults', 'samples_in', 'sample_clock', 'produce', 'estimates', 'run_tasks', 'make_task',
         'run_training_task', 'build_critic', 'train', 'build_results', 'convert_record', '_estimate', '_run_preparation_grid', '_lagged_streams', 'view_of']
all_edges = collections.Counter(); upcalls = collections.Counter(); stage_order = {}; counts = {}
for label, fn in CALLS.items():
    calls = collections.Counter(); order = []; seen = set(); edge = collections.Counter()
    def prof(frame, event, arg):
        if event != 'call': return
        callee = mod_of(frame.f_code)
        if callee is None: return
        name = frame.f_code.co_qualname if hasattr(frame.f_code, 'co_qualname') else frame.f_code.co_name
        calls[name] += 1; calls[name.split('.')[-1]] += 1 if '.' in name else 0
        back = frame.f_back; caller = mod_of(back.f_code) if back is not None else None
        if caller and caller != callee: edge[(caller, callee)] += 1
        key = (callee, name)
        if callee in ('engine', 'quantities', 'validation', 'analysis.modes', 'analysis.estimate', 'analysis.runner', 'analysis.task', 'analysis.assemble', 'analysis.ladder', 'analysis.permutation', 'analysis.pairwise', 'analysis.dimensionality', 'analysis.precision', 'analysis.lag', 'data.plan', 'training.trainer', 'models.factory', 'results') and key not in seen and not name.split('.')[-1].startswith('<'):
            seen.add(key); order.append(f"{callee}.{name}")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sys.setprofile(prof)
        try: fn()
        finally: sys.setprofile(None)
    counts[label] = {w: calls.get(w, 0) for w in WATCH}
    stage_order[label] = order
    for (a, b), n in edge.items():
        all_edges[(a, b)] += n
        la, lb = layer(a), layer(b)
        if la is not None and lb is not None and lb > la and a != 'neural_mi': upcalls[(a, b)] += n
print("\nPART 2. THE CALLS")
print("how often one public call runs a function (columns: the nine calls, in the order below)")
for i, label in enumerate(CALLS): print(f"  call {i + 1}: {label}")
for w in WATCH:
    row = [counts[label][w] for label in CALLS]
    if any(row): print(f"  {w:24s}" + ''.join(f"{v:>6d}" for v in row))
print("\ncalls at run time from a module into a module of a higher layer (a function that was passed down):")
for (a, b), n in sorted(upcalls.items(), key=lambda kv: -kv[1])[:20]: print(f"  {a} (layer {layer(a)}) -> {b} (layer {layer(b)}): {n}")
print("\nthe stages of call 2 in the order in which they are first entered (engine, modes, estimate, runner, assemble):")
main = [s for s in stage_order["mi(x, y, window_size=5)"] if s.split('.')[0] in ('engine', 'quantities', 'validation') or s.startswith(('analysis.modes', 'analysis.estimate', 'analysis.runner', 'analysis.assemble', 'analysis.task', 'data.plan.RowPlan.__init__', 'data.plan.resolve', 'results.Results.__init__'))]
print('  ' + ' > '.join(main)[:3600])
