"""Defaults come from the schema alone, and a saved network carries every setting its build reads.

Every default below ``run()`` is the schema's (``defaults.default_of``), and
``build_critic`` reads only ``models.factory.ARCHITECTURE_KEYS``, the list
``save_network`` saves, so ``extract_embeddings`` rebuilds a network as it was
trained.
"""
import ast
import inspect
import pathlib
import re

import numpy as np
import pytest
import torch

import neural_mi
from neural_mi.analysis.modes import MODES
from neural_mi.defaults import BASE_PARAMS_SCHEMA, default_of
from neural_mi.models.io import extract_embeddings, save_network
from neural_mi.models import critics, decoders, embeddings
from neural_mi.training.trainer import Trainer
from neural_mi.models.factory import ARCHITECTURE_KEYS, build_critic

# Signature parameters that share a setting's name but hold something else. A critic left without an
# embedding_dim reads it from its encoders.
_OTHER_MEANING = {('Trainer.train', 'scheduler'), ('Trainer.__init__', 'estimator_params'),
                  ('SeparableCritic', 'embedding_dim'), ('HybridCritic', 'embedding_dim'),
                  ('ConcatCritic', 'embedding_dim')}

PACKAGE = pathlib.Path(neural_mi.__file__).resolve().parent
_SETTINGS = {name for name, schema in BASE_PARAMS_SCHEMA.items() if schema.get('default') is not None}


def _signatures():
    out = [('Trainer.train', Trainer.train), ('Trainer.__init__', Trainer.__init__)]
    for module in (embeddings, decoders, critics):
        out += [(name, cls.__init__) for name, cls in inspect.getmembers(module, inspect.isclass)
                if cls.__module__ == module.__name__]
    return out


def _public_signature(where, name):
    """A signature that writes its defaults for the person who calls it. These are run(), the named quantities
    and the functions of the generators. A parameter of a generator describes the data that it draws and only
    shares the name of a setting."""
    return ((where == 'run.py' and name == 'run') or (where == 'quantities.py' and not name.startswith('_'))
            or (where.startswith('generators/') and not name.startswith('_')))


def _literal(node):
    """A literal other than None, which means unset."""
    if isinstance(node, ast.Constant):
        return node.value is not None
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        return True
    return isinstance(node, (ast.Tuple, ast.List)) and all(_literal(e) for e in node.elts)


def _literal_copies():
    """Every ``.get(name, literal)`` fallback in the package that writes a setting's default as a literal."""
    found = []
    for path in sorted(PACKAGE.rglob('*.py')):
        where = path.relative_to(PACKAGE).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get'
                    and len(node.args) == 2 and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value in _SETTINGS and _literal(node.args[1])):
                found.append(f"{where}:{node.lineno} .get({node.args[0].value!r}, {ast.unparse(node.args[1])})")
    return found


def test_no_default_is_written_a_second_time():
    """A setting's default is written once, in the schema. Below the public signatures a function reads it
    with setting() or default_of(). A ``.get(name, literal)`` fallback would be a second copy, free to drift
    from the schema's. test_no_signature_repeats_a_default checks the defaults of the parameters."""
    copies = _literal_copies()
    assert not copies, "defaults written outside the schema:\n" + "\n".join(copies)


# The names of the settings of the modes, beside the keys of the schema.
_MODE_SETTINGS = {name for mode in MODES.values() for name in mode.settings}

# The signatures below the public ones that still give a setting a default, as {(file, function): (step,
# (parameter, ...))}. E-12 gives each analysis function its resolved settings and removes every default that this
# list holds, so each entry names E-12. A step before E-12 that deletes one of these functions deletes its entry.
_REPEATED_DEFAULTS = {
    ('analysis/conditional.py', 'run_conditional_mi'): ('E-12', ('n_workers',)),
    ('analysis/dimensionality.py', 'run_dimensionality_analysis'): ('E-12', (
        'n_restarts', 'saturation_ratio', 'split_method', 'ceiling_mi_fraction', 'grid_reach', 'refit_reach',
        'reference_fill', 'grid_small', 'grid_medium', 'grid_points', 'confirm_steps', 'restart_spread', 'held_out_gap',
        'n_workers')),
    ('analysis/interaction.py', 'run_interaction_information'): ('E-12', ('n_workers',)),
    ('analysis/lag.py', 'run_lag_analysis'): ('E-12', ('n_workers', 'equalize_n')),
    ('analysis/modes.py', 'produce'): ('E-12', ('n_workers',)),
    ('analysis/modes.py', 'produce_difference'): ('E-12', ('n_workers',)),
    ('analysis/modes.py', 'produce_difference_rigorous'): ('E-12', ('n_workers',)),
    ('analysis/modes.py', 'produce_dimensionality'): ('E-12', ('n_workers',)),
    ('analysis/modes.py', 'produce_lag'): ('E-12', ('n_workers', 'equalize_n')),
    ('analysis/modes.py', 'produce_pairwise'): ('E-12', ('n_workers',)),
    ('analysis/modes.py', 'produce_rigorous'): ('E-12', ('n_workers',)),
    ('analysis/modes.py', 'produce_single_network'): ('E-12', ('n_workers',)),
    ('analysis/pairwise.py', 'run_pairwise_mi'): ('E-12', ('n_workers',)),
    ('analysis/permutation.py', 'permutation_nulls'): ('E-12', ('n_workers',)),
    ('analysis/precision.py', 'run_precision_analysis'): ('E-12', (
        'corrupt_target', 'corruption_method', 'n_noise_samples', 'threshold_ratio')),
    ('analysis/rigorous.py', 'AnalysisWorkflow.run'): ('E-12', ('gamma_range',)),
    ('analysis/rigorous.py', '_compute_fit_diagnostics'): ('E-12', ('residual_threshold', 'leverage_threshold')),
    ('analysis/rigorous.py', '_drop_rungs'): ('E-12', ('left_out_share', 'min_gamma_points')),
    ('analysis/rigorous.py', '_post_process_and_correct'): ('E-12', (
        'residual_threshold', 'leverage_threshold', 'left_out_share')),
    ('analysis/rigorous.py', 'run_rigorous_analysis'): ('E-12', ('gamma_range',)),
    ('analysis/rigorous.py', 'run_rigorous_scalar_analysis'): ('E-12', (
        'gamma_range', 'curvature_t_threshold', 'min_gamma_points', 'confidence_level', 'residual_threshold',
        'leverage_threshold', 'left_out_share')),
    ('analysis/transfer.py', 'run_transfer_entropy'): ('E-12', ('n_workers',)),
    ('parallel.py', 'dispatch_tasks'): ('E-12', ('n_workers',)),
    ('run.py', '_run_flat'): ('E-12', (
        'output_units', 'show_progress', 'split_mode', 'train_fraction', 'n_test_blocks', 'split_gap_fraction',
        'curvature_t_threshold', 'min_gamma_points', 'confidence_level', 'max_eval_samples', 'track_spectral_history',
        'corrupt_target', 'corruption_method', 'n_noise_samples', 'threshold_ratio', 'return_embeddings',
        'use_spectral_norm', 'optimizer', 'eval_train', 'peak_fraction', 'epoch_rule', 'use_amp')),
}


def _sets_a_default(node):
    """Whether a parameter default is something other than None or a call of default_of()."""
    if isinstance(node, ast.Constant) and node.value is None:
        return False
    function = node.func if isinstance(node, ast.Call) else None
    return getattr(function, 'id', getattr(function, 'attr', None)) != 'default_of'


def _signature_defaults():
    """Every signature below the public ones that gives a setting of the schema or of a mode a default other than
    None or default_of(), as {(file, function): (parameter, ...)}."""
    settings = set(BASE_PARAMS_SCHEMA) | _MODE_SETTINGS
    found = {}

    def visit(node, where, scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = '.'.join(scope + (child.name,))
                a = child.args
                positional = a.posonlyargs + a.args
                pairs = list(zip(positional[len(positional) - len(a.defaults):], a.defaults))
                pairs += [(arg, d) for arg, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
                repeated = tuple(arg.arg for arg, d in pairs if arg.arg in settings and _sets_a_default(d))
                if repeated and not _public_signature(where, name):
                    found[(where, name)] = repeated
            visit(child, where, scope + (child.name,) if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                                            ast.ClassDef)) else scope)

    for path in sorted(PACKAGE.rglob('*.py')):
        visit(ast.parse(path.read_text()), path.relative_to(PACKAGE).as_posix(), ())
    return found


def test_no_signature_repeats_a_default():
    """Below the public signatures, a parameter named after a setting of the schema or of a mode defaults to None
    or to default_of(), so that the schema stays the one home of the default. _REPEATED_DEFAULTS lists the
    signatures that break this today, with the step that removes each. The test fails on a parameter that the
    list does not name. It also fails on a listed parameter that no signature repeats any more."""
    found = _signature_defaults()
    listed = {key: set(parameters) for key, (step, parameters) in _REPEATED_DEFAULTS.items()}
    new = [f"{where} {function}: {sorted(set(parameters) - listed.get((where, function), set()))}"
           for (where, function), parameters in sorted(found.items())
           if set(parameters) - listed.get((where, function), set())]
    assert not new, "signatures that repeat a default. Default to None or to default_of(name):\n" + "\n".join(new)
    stale = [f"{where} {function}: {sorted(parameters - set(found.get((where, function), ())))}"
             for (where, function), parameters in sorted(listed.items())
             if parameters - set(found.get((where, function), ()))]
    assert not stale, "entries of _REPEATED_DEFAULTS that no signature repeats any more:\n" + "\n".join(stale)
    assert all(re.fullmatch(r'[LEW]-\d\d', step) for step, _ in _REPEATED_DEFAULTS.values())


@pytest.mark.parametrize('label, fn', _signatures(), ids=[label for label, _ in _signatures()])
def test_every_default_of_a_setting_is_the_schemas(label, fn):
    for name, parameter in inspect.signature(fn).parameters.items():
        schema = BASE_PARAMS_SCHEMA.get(name, {})
        if parameter.default is inspect.Parameter.empty or 'default' not in schema:
            continue
        if (label, name) in _OTHER_MEANING or (name == 'norm_layer' and parameter.default is None):
            continue           # norm_layer arrives resolved: 'auto' is None outside mode='dimensionality'
        expected = default_of('decoder_lambda') if name.startswith('decoder_lambda_') else default_of(name)
        assert parameter.default == expected, f"{label}({name}={parameter.default!r}) is not the schema's {expected!r}"


def _params(**overrides):
    params = {k: v['default'] for k, v in BASE_PARAMS_SCHEMA.items() if 'default' in v}
    params.update(input_dim_x=6, input_dim_y=4, n_channels_x=2, n_channels_y=2, hidden_dim=8,
                  embedding_dim=4, n_layers=1)
    params.update(overrides)
    return params


class TestASavedNetworkRebuildsAsTrained:

    @pytest.mark.parametrize('overrides, x', [
        ({'bias': False, 'critic_type': 'hybrid', 'hidden_dim_head': 5}, torch.randn(7, 2, 3)),
        ({'embedding_model': 'cnn', 'cnn_pooling': 'mean'}, torch.randn(7, 2, 3)),
        ({'_difference_term': True, 'n_channels_x': (1, 1), 'input_dim_x': (3, 5)},
         (torch.randn(7, 1, 3), torch.randn(7, 1, 5))),
        ({'embedding_model_y': 'gru', 'critic_type': 'hybrid'}, torch.randn(7, 2, 3)),
    ], ids=['bias_and_head', 'cnn_pooling', 'difference_term', 'y_side'])
    def test_extract_embeddings_rebuilds_it(self, tmp_path, overrides, x):
        params = _params(save_best_model_path=str(tmp_path / 'net.pt'), **overrides)
        critic = build_critic(params['critic_type'], params).eval()
        path = save_network(critic, params, ARCHITECTURE_KEYS)
        y = torch.randn(7, 2, 2)
        zx, zy = extract_embeddings(path, x, y)
        with torch.no_grad():
            ex, ey = critic.get_embeddings(x, y)
        assert np.allclose(zx, ex.numpy(), atol=1e-6) and np.allclose(zy, ey.numpy(), atol=1e-6)

    def test_nothing_outside_the_list_reaches_the_build(self):
        torch.manual_seed(0)
        full = build_critic('separable', _params(learning_rate=0.5, some_other_key=1))
        torch.manual_seed(0)
        listed = build_critic('separable', {k: v for k, v in _params().items() if k in ARCHITECTURE_KEYS})
        assert all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), listed.state_dict().values()))

    def test_a_class_that_cannot_be_saved_is_named_on_rebuild(self, tmp_path):
        class Local(torch.nn.Module):
            def __init__(self, input_dim, hidden_dim, embedding_dim, n_layers):
                super().__init__()
                self.net = torch.nn.Linear(input_dim, embedding_dim)

            def forward(self, x):
                return self.net(x.reshape(x.shape[0], -1))

        params = _params(save_best_model_path=str(tmp_path / 'net.pt'), custom_embedding_cls=Local)
        path = save_network(build_critic('separable', params), params, ARCHITECTURE_KEYS)
        x, y = torch.randn(5, 2, 3), torch.randn(5, 2, 2)
        with pytest.raises(ValueError, match='custom_embedding_cls'):
            extract_embeddings(path, x, y)
        zx, _ = extract_embeddings(path, x, y, base_params={'custom_embedding_cls': Local})
        assert zx.shape == (5, 4)


@pytest.mark.parametrize('name', ['estimator_params', 'augmentation_params', 'optimizer_params', 'scheduler_params'])
def test_editing_a_result_does_not_change_a_later_default(name):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 1)).astype(np.float32)
    result = neural_mi.run(x, x + 0.1 * rng.normal(size=(200, 1)).astype(np.float32), mode='estimate',
                           model=neural_mi.Model(embedding_dim=4, hidden_dim=8),
                           training=neural_mi.Training(n_epochs=1, batch_size=64),
                           n_workers=1, show_progress=False)
    result.params['base_params'][name]['edited'] = 1
    assert BASE_PARAMS_SCHEMA[name]['default'] == {}
