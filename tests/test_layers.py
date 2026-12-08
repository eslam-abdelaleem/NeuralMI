"""A module of the package imports only from its own layer and from the layers below it.

The test reads every module of `neural_mi` with `ast`. It collects each import of another module of the package,
both at the top of a module and inside a function. Two rules hold.

1. No import points to a module of a higher layer.
2. No module of the package is imported inside a function. An import inside a function hides a cycle that the
   layers should remove.

Today the package breaks both rules in a known set of places. `UPWARD` and `INSIDE_FUNCTIONS` list each place
with the step of the refactoring that removes it. An entry that no import matches fails the test, so the two lists
can only shrink. An import of torchvision, scikit-learn or umap inside a function keeps an optional package
optional. These are no modules of the package, so they need no entry.
"""
import ast
import re
from pathlib import Path

import pytest

import neural_mi

PACKAGE = Path(neural_mi.__file__).resolve().parent

# LAYERS gives the layers from the bottom up, with today's names of the modules. A module whose code moves sits in
# the layer of the place that it moves to. `logger` becomes `messages` (L-10). `analysis.offsets` becomes
# `data/offsets.py` (L-05). `augmentations` moves to `training/` (L-06). `embeddings_io` becomes `models/io.py`
# (L-04). `device` moves into `analysis/` (L-12). `sweep`, `conditional`, `interaction`, `transfer` and `rigorous`
# become the modules of estimation of phase E. `run` becomes `engine.py` (E-14). The code of `utils` goes to
# layers 0 to 4 (L-01 to L-05), so `utils` sits in layer 0 until L-05 deletes it. The package itself holds the
# public names and sits above every layer.
LAYERS = {
    0: ('exceptions', 'logger', 'seeds', 'units', 'defaults', 'config', 'parallel', 'utils'),
    1: ('results', 'preprocessing', 'data', 'data.corruption', 'data.handler', 'data.plan', 'data.rows',
        'data.shift_windowing', 'data.static', 'data.temporal', 'analysis.offsets'),
    2: ('estimators', 'estimators.bounds', 'estimators.ksg', 'models', 'models.critics', 'models.decoders',
        'models.embeddings', 'training', 'training.epochs', 'training.trainer', 'augmentations', 'embeddings_io'),
    3: ('analysis.task', 'analysis.assemble', 'analysis.permutation', 'analysis.sweep', 'analysis.rigorous',
        'analysis.conditional', 'analysis.interaction', 'analysis.transfer', 'device'),
    4: ('analysis', 'analysis.modes', 'analysis.lag', 'analysis.pairwise', 'analysis.dimensionality',
        'analysis.precision'),
    5: ('validation', 'run'),
    6: ('quantities', 'visualize', 'visualize.plot', 'visualize.animate', 'generators', 'generators.oracle'),
    7: ('neural_mi',),
}
LAYER_OF = {module: layer for layer, modules in LAYERS.items() for module in modules}

# UPWARD lists each import that points to a higher layer as (module, function, imported module), with the step
# that removes it. The function is '' for an import at the top of a module. E-14 empties both lists, so it also
# takes the entries that no earlier step names.
UPWARD = {
    # L-03 moves the spectrum functions to `training/`.
    ('utils', '_whiten', 'preprocessing'): 'L-03',
    # L-04 moves the critic factory to `models/`.
    ('utils', '', 'models.critics'): 'L-04',
    ('utils', '', 'models.embeddings'): 'L-04',
    # L-07 moves the figures out of `results.py`.
    ('results', '_draw_axis_curve', 'analysis.modes'): 'L-07',
    ('results', '_draw_axis_curve', 'visualize.plot'): 'L-07',
    ('results', '_draw_components', 'analysis.modes'): 'L-07',
    ('results', '_draw_dimensionality', 'visualize.plot'): 'L-07',
    ('results', '_draw_directions', 'analysis.modes'): 'L-07',
    ('results', '_draw_extrapolation', 'visualize.plot'): 'L-07',
    ('results', '_overlay_curves', 'visualize.plot'): 'L-07',
    ('results', '_overlay_extrapolations', 'visualize.plot'): 'L-07',
    # L-08 moves the checks out of `run.py` and the check of each mode into the module of its procedure.
    ('analysis.modes', '', 'validation'): 'L-08',
    ('analysis.modes', '_prepare_transfer', 'run'): 'L-08',
    # E-11 lets a result describe itself, so that it needs no lookup in `MODES`.
    ('results', 'Results._spec', 'analysis.modes'): 'E-11',
    ('results', 'Results.best', 'analysis.modes'): 'E-11',
    # E-12 gives each analysis function its resolved settings.
    ('analysis.precision', '', 'validation'): 'E-12',
    # E-14 empties both lists. No earlier step names these imports.
    ('analysis.permutation', '_trial', 'analysis.modes'): 'E-14',
    ('results', 'Results.animate', 'visualize.animate'): 'E-14',
    ('results', 'Results.best', 'training.epochs'): 'E-14',
    ('results', 'Results.plot', 'visualize.plot'): 'E-14',
}

# INSIDE_FUNCTIONS lists each import of a module of the package inside a function, with the step that removes
# it. L-13 moves every import that avoids no cycle to the top of its module, once phase L has moved the code.
# W-09 does the same for `data/`.
INSIDE_FUNCTIONS = {
    # L-04 moves the critic factory to `models/`.
    ('models.critics', 'fit_input_scaling', 'models.embeddings'): 'L-04',
    ('models.critics', 'has_input_scaling', 'models.embeddings'): 'L-04',
    # L-08 moves the checks out of `run.py` and the check of each mode into the module of its procedure.
    ('analysis.modes', '_prepare_transfer', 'run'): 'L-08',
    ('validation', 'ParameterValidator._validate_mode_kwargs', 'analysis.modes'): 'L-08',
    # L-12 moves `device.py` next to the code that it times.
    ('device', '_time', 'analysis.task'): 'L-12',
    # L-13 moves these imports to the top of their modules. They avoid no cycle today.
    ('analysis.assemble', 'build_results', 'results'): 'L-13',
    ('analysis.assemble', 'merge_results', 'results'): 'L-13',
    ('analysis.assemble', 'split_preparation', 'defaults'): 'L-13',
    ('analysis.dimensionality', '_get_or_create_shared_split', 'data.rows'): 'L-13',
    ('analysis.dimensionality', '_get_or_create_shared_split', 'training.trainer'): 'L-13',
    ('analysis.dimensionality', '_get_or_create_shared_split', 'utils'): 'L-13',
    ('analysis.dimensionality', '_n_samples_for_shared_split', 'data.plan'): 'L-13',
    ('analysis.lag', 'run_lag_analysis', 'defaults'): 'L-13',
    ('analysis.modes', '_prepare_transfer', 'analysis.offsets'): 'L-13',
    ('analysis.modes', '_prepare_transfer', 'analysis.transfer'): 'L-13',
    ('analysis.modes', '_prepare_transfer', 'data.rows'): 'L-13',
    ('analysis.modes', '_prepare_transfer', 'preprocessing'): 'L-13',
    ('analysis.modes', '_prepare_transfer', 'utils'): 'L-13',
    ('analysis.modes', 'produce_difference_rigorous', 'analysis.rigorous'): 'L-13',
    ('analysis.modes', 'produce_dimensionality', 'analysis.dimensionality'): 'L-13',
    ('analysis.modes', 'produce_lag', 'analysis.lag'): 'L-13',
    ('analysis.modes', 'produce_pairwise', 'analysis.pairwise'): 'L-13',
    ('analysis.modes', 'produce_precision', 'analysis.precision'): 'L-13',
    ('analysis.modes', 'produce_rigorous', 'analysis.rigorous'): 'L-13',
    ('analysis.offsets', 'grid_rows', 'data.handler'): 'L-13',
    ('analysis.offsets', 'grid_rows', 'data.rows'): 'L-13',
    ('analysis.offsets', 'resolve_stream_processing', 'config'): 'L-13',
    ('analysis.offsets', 'resolve_stream_processing', 'defaults'): 'L-13',
    ('analysis.pairwise', '_run_pair_task', 'analysis.assemble'): 'L-13',
    ('analysis.permutation', 'shift_x', 'data.plan'): 'L-13',
    ('analysis.rigorous', '_warn_if_chunks_small', 'training.trainer'): 'L-13',
    ('analysis.sweep', 'ParameterSweep._prepare_tasks', 'data.plan'): 'L-13',
    ('analysis.task', 'run_training_task', 'data.plan'): 'L-13',
    ('analysis.task', 'run_training_task', 'data.shift_windowing'): 'L-13',
    ('analysis.task', 'run_training_task', 'models.critics'): 'L-13',
    ('analysis.task', 'run_training_task', 'models.decoders'): 'L-13',
    ('analysis.task', 'run_training_task', 'training.trainer'): 'L-13',
    ('estimators.ksg', 'prepare', 'preprocessing'): 'L-13',
    ('models.decoders', 'LRUDecoder.__init__', 'models.embeddings'): 'L-13',
    ('models.embeddings', 'ChannelScaling.fit', 'preprocessing'): 'L-13',
    ('quantities', '_by_offsets', 'config'): 'L-13',
    ('quantities', '_by_offsets', 'defaults'): 'L-13',
    ('quantities', '_by_offsets', 'preprocessing'): 'L-13',
    ('quantities', '_call', 'config'): 'L-13',
    ('quantities', '_prepared_series', 'config'): 'L-13',
    ('quantities', '_prepared_series', 'preprocessing'): 'L-13',
    ('quantities', '_processing_with_window', 'config'): 'L-13',
    ('quantities', '_refuse_custom_split', 'config'): 'L-13',
    ('quantities', '_rigorous_settings', 'config'): 'L-13',
    ('quantities', '_save_path', 'config'): 'L-13',
    ('quantities', '_shifts_windows', 'config'): 'L-13',
    ('quantities', '_shifts_windows', 'defaults'): 'L-13',
    ('quantities', '_with_save_path', 'config'): 'L-13',
    ('quantities', '_with_settings', 'config'): 'L-13',
    ('results', '_draw_axis_curve', 'visualize.plot'): 'L-13',
    ('results', '_draw_dimensionality', 'visualize.plot'): 'L-13',
    ('results', '_draw_extrapolation', 'visualize.plot'): 'L-13',
    ('results', '_overlay_curves', 'visualize.plot'): 'L-13',
    ('results', '_overlay_extrapolations', 'visualize.plot'): 'L-13',
    ('run', '_announce_call', 'analysis.assemble'): 'L-13',
    ('run', '_check_estimator_params', 'estimators'): 'L-13',
    ('run', '_check_requests', 'models.critics'): 'L-13',
    ('run', '_deferred_window_count', 'analysis.permutation'): 'L-13',
    ('run', '_deferred_window_count', 'data.shift_windowing'): 'L-13',
    ('run', '_encoders_scale', 'utils'): 'L-13',
    ('run', '_grid_settings', 'analysis.assemble'): 'L-13',
    ('run', '_held_out_count', 'training.trainer'): 'L-13',
    ('run', '_preparation_grid', 'analysis.assemble'): 'L-13',
    ('run', '_report_rows', 'estimators'): 'L-13',
    ('run', '_report_rows', 'training.trainer'): 'L-13',
    ('run', '_run_flat', 'analysis.modes'): 'L-13',
    ('run', '_run_flat', 'analysis.permutation'): 'L-13',
    ('run', '_run_flat', 'data.handler'): 'L-13',
    ('run', '_run_flat', 'data.plan'): 'L-13',
    ('run', '_run_flat', 'preprocessing'): 'L-13',
    ('run', '_run_preparation_grid', 'analysis.assemble'): 'L-13',
    ('run', '_unread_model_settings', 'models.critics'): 'L-13',
    ('run', '_unread_model_settings', 'models.embeddings'): 'L-13',
    ('run', '_unread_model_settings', 'utils'): 'L-13',
    ('run', '_unread_settings', 'estimators'): 'L-13',
    ('run', '_unread_settings', 'utils'): 'L-13',
    ('run', '_warn_depths_beside_a_list', 'models.critics'): 'L-13',
    ('run', '_warn_depths_beside_a_list', 'utils'): 'L-13',
    ('run', 'run', 'estimators'): 'L-13',
    ('run', 'run', 'preprocessing'): 'L-13',
    ('run', 'run', 'utils'): 'L-13',
    ('training.trainer', 'Trainer.train', 'estimators'): 'L-13',
    ('utils', '_whiten', 'preprocessing'): 'L-13',
    ('validation', 'DataValidator._validate_compatibility', 'data.plan'): 'L-13',
    ('visualize.plot', 'plot_embeddings', 'logger'): 'L-13',
    # E-11 lets a result describe itself, so that it needs no lookup in `MODES`.
    ('results', 'Results._spec', 'analysis.modes'): 'E-11',
    ('results', 'Results.best', 'analysis.modes'): 'E-11',
    ('results', '_draw_axis_curve', 'analysis.modes'): 'E-11',
    ('results', '_draw_components', 'analysis.modes'): 'E-11',
    ('results', '_draw_directions', 'analysis.modes'): 'E-11',
    ('visualize.plot', 'plot_bias_correction_fit', 'analysis.rigorous'): 'E-11',
    # E-14 empties both lists. No earlier step names these imports.
    ('analysis.permutation', '_trial', 'analysis.modes'): 'E-14',
    ('results', 'Results.animate', 'visualize.animate'): 'E-14',
    ('results', 'Results.best', 'training.epochs'): 'E-14',
    ('results', 'Results.plot', 'visualize.plot'): 'E-14',
    # W-09 puts the modules of `data/` in layers and moves every import in `data/` to the top.
    ('data.handler', 'AlignedStaticStreams._align_datasets', 'data.plan'): 'W-09',
    ('data.handler', '_stream_specs_from_pair', 'defaults'): 'W-09',
    ('data.handler', 'create_dataset', 'data.plan'): 'W-09',
    ('data.plan', 'RowPlan.__init__', 'data.handler'): 'W-09',
    ('data.plan', 'RowPlan.__init__', 'data.shift_windowing'): 'W-09',
    ('data.plan', 'RowPlan._period', 'data.shift_windowing'): 'W-09',
    ('data.plan', 'RowPlan._rows_given', 'utils'): 'W-09',
    ('data.plan', 'RowPlan._rows_grid', 'data.handler'): 'W-09',
    ('data.plan', 'RowPlan._rows_unfold', 'data.shift_windowing'): 'W-09',
    ('data.plan', 'RowPlan.build', 'data.handler'): 'W-09',
    ('data.plan', 'RowPlan.build', 'data.static'): 'W-09',
    ('data.plan', 'RowPlan.cut', 'data.shift_windowing'): 'W-09',
    ('data.plan', 'RowPlan.geometry', 'data.rows'): 'W-09',
    ('data.plan', 'RowPlan.of_pair', 'defaults'): 'W-09',
    ('data.plan', 'RowPlan.route', 'data.shift_windowing'): 'W-09',
    ('data.plan', 'rows_line_up', 'exceptions'): 'W-09',
    ('data.shift_windowing', '_prep_shift_side', 'data.temporal'): 'W-09',
    ('data.shift_windowing', 'seconds_to_samples', 'data.temporal'): 'W-09',
    ('data.shift_windowing', 'try_build_row_phase_dataset', 'data.handler'): 'W-09',
    ('data.shift_windowing', 'try_build_row_phase_dataset', 'data.static'): 'W-09',
}


def _modules():
    """Each module of the package by its name without the prefix `neural_mi.`, mapped to its file."""
    modules = {}
    for path in sorted(PACKAGE.rglob('*.py')):
        parts = path.relative_to(PACKAGE).with_suffix('').parts
        parts = parts[:-1] if parts[-1] == '__init__' else parts
        modules['.'.join(parts) or 'neural_mi'] = path
    return modules


MODULES = _modules()


def _full(name):
    return 'neural_mi' if name == 'neural_mi' else f'neural_mi.{name}'


def _short(dotted):
    """The name of the module of the package that an import of `dotted` loads."""
    name = dotted[len('neural_mi.'):] if dotted.startswith('neural_mi.') else 'neural_mi'
    while name not in MODULES:
        name = name.rsplit('.', 1)[0] if '.' in name else 'neural_mi'
    return name


def _targets(node, module, path):
    """The modules of the package that one import statement loads."""
    if isinstance(node, ast.Import):
        return {_short(alias.name) for alias in node.names if alias.name.split('.')[0] == 'neural_mi'}
    if node.level:
        package = _full(module).split('.')
        package = package if path.name == '__init__.py' else package[:-1]
        base = '.'.join(package[:len(package) - node.level + 1] + ([node.module] if node.module else []))
    elif (node.module or '').split('.')[0] == 'neural_mi':
        base = node.module
    else:
        return set()
    return {_short(f'{base}.{alias.name}') for alias in node.names}


def _imports():
    """Every import of a module of the package: (module, function, imported module, line). The function is the
    qualified name of the function that contains the import, or '' at the top of the module."""
    found = []

    def walk(node, module, path, scope, function):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                found.extend((module, function, target, child.lineno) for target in _targets(child, module, path)
                             if target != module)
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = scope + (child.name,)
                walk(child, module, path, inner, '.'.join(inner))
            elif isinstance(child, ast.ClassDef):
                walk(child, module, path, scope + (child.name,), function)
            else:
                walk(child, module, path, scope, function)

    for module, path in MODULES.items():
        walk(ast.parse(path.read_text()), module, path, (), '')
    return found


IMPORTS = _imports()


def _where(module, function, line):
    return f"{MODULES[module].relative_to(PACKAGE.parent)}:{line}" + (f" in {function}()" if function else '')


def test_every_module_has_a_layer():
    missing = sorted(set(MODULES) - set(LAYER_OF))
    assert not missing, f"modules without a layer in LAYERS: {missing}. Give each new module its layer."
    gone = sorted(set(LAYER_OF) - set(MODULES))
    assert not gone, f"LAYERS names modules that do not exist: {gone}"


def test_no_import_points_to_a_higher_layer():
    upward = {}
    for module, function, target, line in IMPORTS:
        if LAYER_OF.get(target, -1) > LAYER_OF.get(module, 99):
            upward.setdefault((module, function, target), line)
    new = [f"{_where(m, f, line)} imports {t} (layer {LAYER_OF[t]}) from layer {LAYER_OF[m]}"
           for (m, f, t), line in sorted(upward.items()) if (m, f, t) not in UPWARD]
    assert not new, "imports that point to a higher layer:\n" + "\n".join(new)
    stale = sorted(set(UPWARD) - set(upward))
    assert not stale, f"entries of UPWARD that no import matches any more. Delete them: {stale}"


def test_no_module_of_the_package_is_imported_inside_a_function():
    inside = {}
    for module, function, target, line in IMPORTS:
        if function:
            inside.setdefault((module, function, target), line)
    new = [f"{_where(m, f, line)} imports {t}" for (m, f, t), line in sorted(inside.items())
           if (m, f, t) not in INSIDE_FUNCTIONS]
    assert not new, ("imports inside a function. Import at the top of the module, and remove the cycle that the "
                     "import avoids:\n" + "\n".join(new))
    stale = sorted(set(INSIDE_FUNCTIONS) - set(inside))
    assert not stale, f"entries of INSIDE_FUNCTIONS that no import matches any more. Delete them: {stale}"


@pytest.mark.parametrize('allowlist', [UPWARD, INSIDE_FUNCTIONS], ids=['UPWARD', 'INSIDE_FUNCTIONS'])
def test_every_entry_names_the_step_that_removes_it(allowlist):
    wrong = {key: step for key, step in allowlist.items() if not re.fullmatch(r'[LEW]-\d\d', step)}
    assert not wrong, f"entries without a step of phase L, E or W: {wrong}"
