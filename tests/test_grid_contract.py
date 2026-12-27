"""A sweep_grid runs every configuration as a separate call with its settings would: the same estimate, the
same epoch and the same verdict on the curve.

A call prepares its data once and runs the configurations of its grid on that preparation. A setting that
the preparation reads (a processor parameter, or one of ``defaults.PREPARATION_SETTINGS``) therefore gets one
preparation per value, and every other setting is read by the task of each configuration. Each test here runs
two values of a setting once as a sweep and once as two separate calls, on a problem small enough that the
whole schema runs in seconds. A new setting joins the first test by itself; one that needs a second value or
a context of its own gets an entry in ``ALTERNATIVES`` or ``CONTEXT``.
"""
import warnings
from dataclasses import fields

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.defaults import BASE_PARAMS_SCHEMA, CHECK_SETTINGS, PREPARATION_SETTINGS
from neural_mi.estimators import ESTIMATORS, options_of

_rng = np.random.default_rng(0)
X = _rng.normal(size=(200, 3))
Y = X + 0.7 * _rng.normal(size=(200, 3))
W = X + _rng.normal(size=(200, 3))
XS = _rng.normal(size=(1200, 2)).cumsum(0) * 0.1
YS = np.roll(XS, 1, axis=0) + 0.3 * _rng.normal(size=(1200, 2))
XL = _rng.normal(size=(3000, 2)).cumsum(0) * 0.1
YL = np.roll(XL, 1, axis=0) + 0.3 * _rng.normal(size=(3000, 2))
WINDOWED = {'window_size': 6, 'step_size': 3}

BASE = {'model': {'hidden_dim': 16, 'embedding_dim': 8},
        'training': {'max_epochs': 3, 'batch_size': 64, 'patience': 100},
        'split': {'split_method': 'random'}, 'estimator': {'name': 'infonce'}, 'output': {}, 'evaluation': {}}
# The setting that a grid knows by another name than its config field: the name of the estimator.
RENAMED = {'estimator': ('estimator', 'name')}
OPTIONS = {option for name in ESTIMATORS for option in options_of(name)}
OWNER = {**{f.name: slot for slot, cls in (('model', nmi.Model), ('training', nmi.Training), ('split', nmi.Split),
                                           ('output', nmi.Output), ('evaluation', nmi.Evaluation))
            for f in fields(cls)},
         **{option: 'estimator' for option in OPTIONS}}

# Two values for the settings whose schema default and type give no obvious second value.
ALTERNATIVES = {
    'split_method': ['random', 'blocked'], 'embedding_whitening_method': ['std', 'none'], 'use_input_scaling': [True, False],
    'activation': ['leaky_relu', 'relu'], 'estimator': ['infonce', 'smile'],
    'optimizer': ['adam', 'adamw'], 'scheduler': [None, 'cosine'], 'critic': ['separable', 'concat'],
    'encoder': ['mlp', 'gru'], 'norm_layer': ['auto', 'layer'], 'epoch_selection_method': ['plateau_start', 'peak'],
    'use_mixed_precision': ['auto', False], 'hidden_dim': [16, 32], 'embedding_dim': [8, 4], 'max_epochs': [3, 4],
    'batch_size': [64, 32], 'train_fraction': [0.9, 0.7], 'split_gap_fraction': [0.5, 0.25],
    'peak_fraction': [1.0, 0.8], 'track_train_mi': [False, True], 'optimizer_params': [{}, {'weight_decay': 0.01}],
    'clip': [5.0, 2.0], 'augmentation_params': [{}, {'gaussian_noise': {'std': 0.1}}],
    'augmentation_params_x': [None, {'gaussian_noise': {'std': 0.1}}],
    'augmentation_params_y': [None, {'gaussian_noise': {'std': 0.1}}],
    'encoder_y': [None, 'gru'], 'freeze_encoder_y': [None, True], 'embedding_dim_y': [None, 4], 'hidden_dim_y': [None, 32],
    'n_layers_y': [None, 1], 'n_layers_head': [None, 1], 'hidden_dim_head': [None, 32],
    'learning_rate_factor_head': [None, 2.0], 'reconstruction_weight_x': [None, 0.01], 'reconstruction_weight_y': [None, 0.01],
    'decoder_output_activation_x': ['linear', 'sigmoid'], 'decoder_output_activation_y': ['linear', 'sigmoid'],
    'max_gradient_norm': [None, 1.0], 'train_eval_rows': [None, 100], 'test_eval_rows': [None, 10],
    'max_eval_rows': [5000, 20], 'warn_first_layer_parameters_above': [500000, 10], 'max_rows_at_once': [512, 2],
    'pooling_method': ['flatten', 'mean'], 'kernel_size': [3, 5], 'n_heads': [4, 2], 'use_bias': [True, False],
    'dataset_device': ['cpu', None], 'scheduler_params': [{}, {'eta_min': 1e-5}],
}
# Settings that are read only in another context, and the rows a windowed processor builds.
CONTEXT = {
    'reconstruction_weight': {'model': {'use_decoder': True}}, 'reconstruction_weight_x': {'model': {'use_decoder': True}},
    'reconstruction_weight_y': {'model': {'use_decoder': True}},
    'decoder_output_activation_x': {'model': {'use_decoder': True}},
    'decoder_output_activation_y': {'model': {'use_decoder': True}},
    'mi_weight': {'model': {'use_variational': True}},
    'n_layers_head': {'model': {'critic': 'hybrid'}}, 'hidden_dim_head': {'model': {'critic': 'hybrid'}},
    'learning_rate_factor_head': {'model': {'critic': 'hybrid'}},
    'embedding_dim_y': {'model': {'critic': 'hybrid'}},
    'freeze_encoder_y': {'model': {'encoder_y': 'mlp'}},
    'use_bidirectional': {'model': {'encoder': 'gru'}, 'windowed': True},
    'kernel_size': {'model': {'encoder': 'cnn'}, 'windowed': True},
    'pooling_method': {'model': {'encoder': 'cnn'}, 'windowed': True},
    'n_heads': {'model': {'encoder': 'transformer'}, 'windowed': True},
    'encoder': {'windowed': True}, 'encoder_y': {'windowed': True},
    # Rows that shift from a base that does not shift: the case a decision made once per call got wrong.
    'use_random_window_offset': {'training': {'use_random_window_offset': False}, 'windowed': True},
    'clip': {'estimator': {'name': 'smile'}},
    'scheduler_params': {'training': {'scheduler': 'cosine'}},
    # The blocks of the held-out rows are read by the blocked split alone.
    'n_test_blocks': {'split': {'split_method': 'blocked'}}, 'split_gap_fraction': {'split': {'split_method': 'blocked'}},
    'return_rotated_embeddings': {'output': {'return_embeddings': True}},
    'rotate_each_epoch': {'output': {'track_embeddings': True, 'return_rotated_embeddings': True}},
    'return_rotation_matrices': {'output': {'return_embeddings': True, 'return_rotated_embeddings': True}},
}
# The options of the two estimators that train no network, with the estimator and two values. Their rows have no
# epoch, so test_every_option_of_an_estimator_that_trains_nothing compares the estimates alone.
OPTIONS_WITHOUT_A_NETWORK = {'n_neighbors': ('ksg', [4, 2]), 'gaussianize': ('ksg', [True, False]),
                             'exclusion_window': ('ksg', ['auto', 0]), 'warn_tied_fraction_above': ('ksg', [0.5, 0.25]),
                             'ridge_fraction': ('gaussian', [1e-6, 1e-3]),
                             'warn_rows_per_dimension_below': ('gaussian', [10.0, 5.0])}
# Settings that are not a configuration of one call: the data and its shapes, the processors (swept
# through their own parameters), objects, the split indices, the call's seed and output, the settings
# that the grid refuses because they change no estimate, and the threshold that only a quantity of several terms
# reads (tests/test_settings_not_read.py varies it).
NOT_SWEPT = {'input_dim_x', 'input_dim_y', 'n_channels_x', 'n_channels_y', 'custom_critic',
             'custom_encoder', 'custom_encoder_y', 'custom_smoothing_fn', 'train_indices', 'test_indices', 'lag',
             'verbose', 'show_progress', 'device', 'save_best_model_path', 'use_pretrained_weights',
             'use_pretrained_weights_y',
             'seed', 'units', 'warn_chunk_rows_below', 'warn_rows_below', 'warn_networks_above',
             'warn_retained_window_fraction_below', 'warn_error_amplification_above',
             *CHECK_SETTINGS, *OPTIONS_WITHOUT_A_NETWORK}


def _alternatives(key):
    if key in ALTERNATIVES:
        return ALTERNATIVES[key]
    spec = BASE_PARAMS_SCHEMA[key]
    default = spec.get('default')
    if isinstance(default, bool):
        return [default, not default]
    if isinstance(default, int):
        return [default, max(spec.get('min', 0), default // 2 if default > 2 else default + 1)]
    if isinstance(default, float):
        return [default, default / 2 if default > 0 else 0.1]
    raise AssertionError(f"'{key}' needs two values in ALTERNATIVES")


def _configs(key, value, context):
    out = {slot: {**settings, **context.get(slot, {})} for slot, settings in BASE.items()}
    if value is not ...:
        slot, name = RENAMED.get(key, (OWNER.get(key), key))
        out[slot][name] = value
    return out


# The class of each group of settings. A call takes a group as an object of its class.
GROUP_OF = {'model': nmi.Model, 'training': nmi.Training, 'split': nmi.Split, 'estimator': nmi.Estimator,
            'output': nmi.Output, 'evaluation': nmi.Evaluation}


def _objects(settings):
    """The arguments of a call with each group written as an object of its class."""
    return {k: GROUP_OF[k](**v) if k in GROUP_OF and isinstance(v, dict) else v for k, v in settings.items()}


def _run(key, value, context, grid=None):
    data = (XS, YS, WINDOWED) if context.get('windowed') else (X, Y, {})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return nmi.mi(data[0], data[1], sweep_grid=grid, n_workers=1, seed=0, show_progress=False,
                      **_objects(_configs(key, value, context)), **data[2])


@pytest.mark.parametrize('key', sorted(OPTIONS_WITHOUT_A_NETWORK))
def test_every_option_of_an_estimator_that_trains_nothing(key):
    name, values = OPTIONS_WITHOUT_A_NETWORK[key]
    run = lambda **kw: nmi.mi(XS, YS, window_size=3, seed=0, show_progress=False, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        swept = run(estimator=nmi.Estimator(name), sweep_grid={key: values}).dataframe
        for value in values:
            alone = run(estimator=nmi.Estimator(name, **{key: value})).dataframe['estimate_mean'].iloc[0]
            mine = swept[swept[key].apply(_is(value))]['estimate_mean'].iloc[0]
            assert np.isclose(alone, mine, rtol=1e-9, atol=0), (key, value, alone, mine)


def _reading(runs):
    row = runs.iloc[0]
    return float(row['estimate']), int(row['best_epoch']), row['curve_diagnosis']


def _is(value):
    """Whether a cell of the results holds ``value``: a None comes back as NaN in a numeric column."""
    def match(v):
        if value is None:
            return v is None or (isinstance(v, float) and np.isnan(v))
        return v == value
    return match


def _same(alone, swept):
    return (np.isclose(alone[0], swept[0], rtol=1e-6, atol=1e-9) and alone[1:] == swept[1:])


# Settings whose column in a result holds their resolved value: the number of rows that an evaluation scored. A
# configuration of the grid is then found by its config_id, which follows the order of the values.
RESOLVED = {'test_eval_rows', 'train_eval_rows'}


@pytest.mark.parametrize('key', [k for k in BASE_PARAMS_SCHEMA if k not in NOT_SWEPT])
def test_every_setting_a_grid_accepts(key):
    values, context = _alternatives(key), CONTEXT.get(key, {})
    swept = _run(key, ..., context, grid={key: values}).repeats
    for i, value in enumerate(values):
        alone = _reading(_run(key, value, context).repeats)
        mine = swept[swept['config_id'] == i] if key in RESOLVED else swept[swept[key].apply(_is(value))]
        assert _same(alone, _reading(mine)), (key, value, alone, _reading(mine))


SMALL = {'n_workers': 1, 'seed': 0, 'show_progress': False, 'model': {'hidden_dim': 16, 'embedding_dim': 8},
         'training': {'max_epochs': 6, 'batch_size': 32, 'patience': 100}}


def _with(base, **settings):
    """SMALL with ``settings`` added to its model or training settings."""
    out = {**base, 'model': dict(base['model']), 'training': dict(base['training'])}
    for name, value in settings.items():
        out['model' if name == 'use_input_scaling' else 'training'][name] = value
    return out


# The calls besides a plain estimate with a grid that a setting of the preparation reaches: a difference of two
# networks, the MI of windows that the call cuts, a storage and a transfer entropy.
PATHS = {
    'conditional': lambda kw, grid=None: nmi.conditional_mi(1000 * X, Y, given=W, sweep_grid=grid, **_objects(kw)),
    'mi_of_windows': lambda kw, grid=None: nmi.mi(1000 * XS, YS, window_size=3, sweep_grid=grid, **_objects(kw)),
    'active_information_storage': lambda kw, grid=None: nmi.active_information_storage(
        XS, history_window=3, stride=3, sweep_grid=grid, **_objects(kw)),
    # Shifting changes transfer entropy only once its networks train for longer than the others here.
    'transfer_entropy': lambda kw, grid=None: nmi.transfer_entropy(
        source=XL, target=YL, history_window=3, stride=3, sweep_grid=grid,
        **_objects({**kw, 'training': {**kw['training'], 'max_epochs': 20}})),
}
CASES = [('conditional', 'use_input_scaling', [True, False]), ('mi_of_windows', 'use_input_scaling', [True, False]),
         ('active_information_storage', 'use_random_window_offset', [True, False]),
         ('transfer_entropy', 'use_random_window_offset', [True, False])]


@pytest.mark.parametrize('path,key,values', CASES)
def test_preparation_settings_in_every_path(path, key, values):
    # The sweep starts from a base value that differs from the grid's first, so a value read once from the
    # base would show.
    base = _with(SMALL, **{key: values[-1]})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        swept = PATHS[path](base, grid={key: values}).repeats
        for value in values:
            alone = PATHS[path](_with(SMALL, **{key: value})).repeats
            assert np.isclose(float(alone['estimate'].iloc[0]),
                              float(swept[swept[key].apply(_is(value))]['estimate'].iloc[0]), rtol=1e-6), (path, key, value)


def test_preparation_settings_are_settings_of_one_config():
    for key in PREPARATION_SETTINGS:
        assert key in BASE_PARAMS_SCHEMA
        assert OWNER.get(key) in ('model', 'training')
