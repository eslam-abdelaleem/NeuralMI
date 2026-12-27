# tests/test_contract.py
"""Every analysis returns the same result shape, or refuses clearly.

Each analysis is run with no grid, with repeats, with a configuration grid, with
both, with a processor parameter in the grid, and (where the analysis has one)
with rigorous=True. The analyses are those of ``ANALYSES`` (neural_mi/analysis/analyses.py), a list of lags and the
functions of three quantities of several terms. A call either returns a Results with the tables, the columns and the
settings that ``_check`` names, or raises an error that says why.
Nothing is dropped or averaged silently.
"""
import itertools
import math
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi import Model, Training, Split
from neural_mi.analysis.analyses import ANALYSES as DECLARED, view_of

N = 360
_MODEL = Model(embedding_dim=4, hidden_dim=8, n_layers=1)
_TRAINING = Training(max_epochs=1, batch_size=64, patience=1, learning_rate=3e-2)   # every rung learns in one epoch
_COMMON = dict(model=_MODEL, training=_TRAINING, split=Split(split_method='random'), n_workers=1,
               show_progress=False, seed=0)
_RIGOROUS_FIT = dict(n_chunks=range(1, 3), min_fit_points=2)


def _data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((N, 2)).astype(np.float32)
    y = (0.8 * x + 0.5 * rng.standard_normal((N, 2))).astype(np.float32)
    w = rng.standard_normal((N, 2)).astype(np.float32)
    return x, y, w


def _analysis_kwargs(analysis, w, rigorous=False):
    correction = {'rigorous': nmi.Rigorous(**_RIGOROUS_FIT)} if rigorous else {}
    return correction | {
        'estimate': {},
        'lag': {},
        'coding_precision': {'corruption_levels': [0.0, 0.5]},
        'conditional': {},
        'interaction': {},
        'transfer': {},
        'pairwise': {},
        'dimensionality': {'n_restarts': 2, 'reference_dim': 4, 'embedding_dims': [1, 2]},
    }[analysis]


GRIDS = {
    'none': None,
    'repeats': {'repeat_id': [0, 1]},
    'configs': {'embedding_dim': [4, 8]},
    'both': {'embedding_dim': [4, 8], 'repeat_id': [0, 1]},
    'processor': {'window_size': [1, 2]},
}
# The quantities of several terms, each a function of its own, and a lag, an argument of a function. They stand
# beside the analyses of a call.
FUNCTIONS = {
    'lag': lambda x, y, w, **kw: nmi.mi(x, y, lag=[0, 1], **kw),
    'conditional': lambda x, y, w, **kw: nmi.conditional_mi(x, y, given=w, **kw),
    'interaction': lambda x, y, w, **kw: nmi.interaction_information(x, y, w, **kw),
    'transfer': lambda x, y, w, **kw: nmi.transfer_entropy(source=x, target=y, history_window=2, **kw),
}
ANALYSES = list(DECLARED) + list(FUNCTIONS)


def _call(analysis, x, y, w, **kwargs):
    """A call of ``analysis``: a function, the function of its procedure (``Analysis.function``), an
    estimate with the argument that asks for the procedure (``Analysis.argument``, as pairwise=True), or mi() for the
    estimate."""
    if analysis in FUNCTIONS:
        return FUNCTIONS[analysis](x, y, w, **kwargs)
    spec = DECLARED.get(analysis)
    if spec is not None and spec.function is not None:
        return getattr(nmi, spec.function)(x, y, **kwargs)
    if spec is not None and spec.argument is not None:
        return nmi.mi(x, y, **{spec.argument: True}, **kwargs)
    return nmi.mi(x, y, **kwargs)
# Combinations that must refuse, with the message that says why.
REFUSED = {
    ('dimensionality', 'repeats'): "n_restarts",
    ('dimensionality', 'configs'): "embedding_dims",
    ('dimensionality', 'both'): "n_restarts",
    ('transfer', 'processor'): r"sweep_grid of transfer_entropy\(\) takes no key `window_size`",
}
# precision trains one baseline network for each configuration, and its noise samples are its repeats.
REFUSED.update({('coding_precision', grid): "one baseline network for each configuration" for grid in ('repeats', 'both')})
# The axis of each analysis, as the view of its result names it: the producers must return the same.
AXIS = {name: view_of(name)['axis'] for name in DECLARED if view_of(name)['axis']}


def _expected_shape(analysis, grid_name):
    grid = dict(GRIDS[grid_name] or {})
    run_ids = grid.pop('repeat_id', [0])
    configs = list(itertools.product(*grid.values())) or [()]
    if analysis == 'lag':
        # The two lags are a key of the grid, before the keys of the call.
        return ['lag'] + list(grid), 2 * len(configs), 1, len(run_ids)
    # dimensionality: one split at embedding_dim 1, 2 and the reference 4.
    n_axis = {'coding_precision': 2, 'pairwise': 1, 'dimensionality': 3}.get(analysis, 1)
    repeats = 2 if analysis == 'dimensionality' else len(run_ids)
    return list(grid), len(configs), n_axis, repeats


def _run(analysis, grid_name, rigorous=False):
    x, y, w = _data()
    grid = dict(GRIDS[grid_name] or {})
    kwargs = dict(_COMMON, **_analysis_kwargs(analysis, w, rigorous))
    # The repeats of the description are the argument n_repeats of the call.
    repeats = grid.pop('repeat_id', None)
    if repeats is not None:
        kwargs['n_repeats'] = len(repeats)
    if grid:
        kwargs['sweep_grid'] = grid
    y_arg = y[:, :1] if analysis == 'pairwise' else y
    x_arg = x[:, :1] if analysis == 'pairwise' else x
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _call(analysis, x_arg, y_arg, w, **kwargs)


def _check(result, analysis, grid_name):
    config_keys, n_configs, n_axis, n_repeats = _expected_shape(analysis, grid_name)
    df, runs = result.dataframe, result.repeats
    assert df is not None and runs is not None
    for col in ('config_id', 'estimate_mean', 'estimate_std', 'n_repeats', 'n_zero_repeats', 'n_failed_repeats'):
        assert col in df.columns, col
    assert result.settings['config_keys'] == config_keys
    assert result.settings['axis_keys'] == AXIS.get(analysis, [])
    assert sorted(df['config_id'].unique()) == list(range(n_configs))
    assert len(df) == n_configs * n_axis
    assert (df['n_repeats'] == n_repeats).all(), df['n_repeats'].tolist()
    assert len(runs) == n_configs * n_axis * n_repeats
    for key in config_keys:
        assert key in df.columns and key in runs.columns
    # estimate_std is a spread of repeats: NaN with one repeat, never 0 by default.
    if n_repeats == 1:
        assert df['estimate_std'].isna().all()
    if len(df) == 1:
        mean = df['estimate_mean'].iloc[0]          # a value that could not be estimated is no headline
        assert result.estimate is None if np.isnan(mean) else result.estimate == pytest.approx(mean)
    else:
        assert result.estimate is None
    assert set(result.details) <= set(range(n_configs))
    # A repeat that carries a measured value (estimate_raw) counts whatever its sign:
    # the mean of every repeat's measured value, reported as 0 when negative.
    # Otherwise each configuration's mean is the mean of its own repeats that
    # produced a value, a repeat reported as 0 produced nothing and is counted
    # in n_zero_repeats, and a row whose repeats all produced nothing reports 0.
    for _, row in df.iterrows():
        mask = runs['config_id'] == row['config_id']
        for axis in AXIS.get(analysis, []):
            mask &= runs[axis] == row[axis]
        if 'estimate_raw' in runs.columns:
            measured = runs.loc[mask, 'estimate_raw'].astype(float).dropna()
            assert row['n_zero_repeats'] == 0
            assert row['n_failed_repeats'] == int(mask.sum()) - len(measured)
            if len(measured):
                assert row['estimate_raw_mean'] == pytest.approx(measured.mean())
                assert row['estimate_mean'] == pytest.approx(max(measured.mean(), 0.0))
            continue
        values = runs.loc[mask, 'estimate'].astype(float)
        produced = values[values.notna() & (values != 0)]
        assert row['n_zero_repeats'] == int((values == 0).sum())
        assert row['n_failed_repeats'] == int(values.isna().sum())
        if len(produced):
            assert row['estimate_mean'] == pytest.approx(produced.mean())
        elif (values == 0).any():
            assert row['estimate_mean'] == 0.0


@pytest.mark.parametrize('grid_name', list(GRIDS))
@pytest.mark.parametrize('analysis', ANALYSES)
def test_every_analysis_follows_the_contract(analysis, grid_name):
    refusal = REFUSED.get((analysis, grid_name))
    if refusal is not None:
        with pytest.raises((ValueError, TypeError), match=refusal):
            _run(analysis, grid_name)
        return
    _check(_run(analysis, grid_name), analysis, grid_name)


@pytest.mark.parametrize('grid_name', ['none', 'repeats', 'configs'])
@pytest.mark.parametrize('analysis', ['estimate', 'conditional', 'interaction', 'transfer'])
def test_rigorous_quantities_follow_the_contract(analysis, grid_name):
    result = _run(analysis, grid_name, rigorous=True)
    _check(result, analysis, grid_name)
    config_keys, n_configs, _, n_repeats = _expected_shape(analysis, grid_name)
    # One extrapolation per repeat; the interval is reported only for a single repeat.
    assert 'is_reliable' in result.repeats.columns
    if n_repeats == 1:
        # A ladder left with fewer than two values of gamma cannot be fitted and
        # reports no interval.
        fitted = result.repeats['n_chunks_used'].map(len) >= 2
        assert result.dataframe.loc[fitted.values, 'estimate_error'].notna().all()
    else:
        assert result.dataframe['estimate_error'].isna().all()
    for cid in range(n_configs):
        assert 'trainings' in result.details[cid]


def test_rigorous_repeats_are_separate_extrapolations():
    result = _run('estimate', 'repeats', rigorous=True)
    assert len(result.repeats) == 2
    ladder = result.details[0]['trainings']
    assert sorted(ladder['repeat_id'].unique()) == [0, 1]
    assert math.isnan(result.dataframe['estimate_error'].iloc[0])


@pytest.mark.parametrize('analysis, rigorous', [('estimate', True), ('conditional', False), ('estimate', False),
                                                ('lag', False), ('pairwise', False), ('dimensionality', False)])
def test_a_processor_grid_windows_each_setting(analysis, rigorous):
    """Each processor setting windows the data its own way: at window_size=2 the
    networks see half as many windows as at 1. An analysis that windowed once and
    only relabelled the rows would report the same sizes for both."""
    result = _run(analysis, 'processor', rigorous=rigorous)
    assert list(result.dataframe['window_size'].unique()) == [1, 2]
    if 'test_eval_rows' in result.repeats.columns:
        sizes = result.repeats.groupby('window_size')['test_eval_rows'].max()
    else:
        sizes = {w: result.details[cid]['trainings']['test_eval_rows'].max()
                 for cid, w in enumerate((1, 2))}
    assert sizes[2] < sizes[1]
    if analysis == 'lag':
        built = result.repeats.groupby('window_size')['n_windows_built'].max()
        assert built[2] < built[1]


def test_a_key_of_a_signal_that_no_signal_has_is_refused():
    x, y, _ = _data()
    with pytest.raises(ValueError, match=r"sweep_grid varies `bin_size`, a setting of nmi.Spikes\(\)\. No signal "
                                         r"of this call has this setting"):
        nmi.mi(x, y, sweep_grid={'bin_size': [0.01, 0.02]}, **_COMMON)


def test_a_window_key_of_the_grid_is_the_window_of_the_call():
    """sweep_grid={'window_size': [...]} cuts plain arrays as window_size=[...] does."""
    x, y, _ = _data()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        by_grid = nmi.mi(x, y, sweep_grid={'window_size': [1, 2]}, **_COMMON)
        by_argument = nmi.mi(x, y, window_size=[1, 2], **_COMMON)
    assert by_grid.dataframe['estimate_mean'].tolist() == by_argument.dataframe['estimate_mean'].tolist()
    assert list(by_grid.dataframe['window_size']) == [1, 2]


def test_rigorous_difference_quantities_refuse_embeddings():
    x, y, w = _data()
    for analysis, rigorous in (('conditional', False), ('estimate', True)):
        with pytest.raises(ValueError, match="not available"):
            _call(analysis, x, y, w, output=nmi.Output(return_embeddings=True),
                  **_COMMON, **_analysis_kwargs(analysis, w, rigorous))


@pytest.mark.parametrize('analysis, n_repeats', [('estimate', 1), ('estimate', 2), ('lag', 1), ('dimensionality', 1)])
def test_single_network_analyses_keep_embeddings_per_repeat(analysis, n_repeats):
    x, y, w = _data()
    kwargs = dict(_COMMON, **_analysis_kwargs(analysis, w))
    kwargs['n_repeats'] = n_repeats
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = _call(analysis, x, y, w, output=nmi.Output(return_embeddings=True), **kwargs)
    embeddings = result.details[0]['embeddings']
    assert embeddings
    for entry in embeddings.values():
        assert entry['embeddings_x'].shape[0] > 0
        assert not any(k.startswith('embedding_dim') or k == 'encoder' for k in entry)


def test_lag_keeps_embeddings_per_lag_and_repeat():
    """Each lag is a configuration of the result, and each configuration keeps the embeddings of its repeats."""
    x, y, _ = _data()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, y, lag=[0, 1], output=nmi.Output(return_embeddings=True),
                        n_repeats=2, **_COMMON)
    assert sorted(result.details) == [0, 1]
    assert all(len(result.details[c]['embeddings']) == 2 for c in (0, 1))


def test_n_workers_on_a_single_network_warns():
    x, y, _ = _data()
    with pytest.warns(UserWarning, match="n_workers=2 has no effect"):
        nmi.mi(x, y, **dict(_COMMON, n_workers=2))


@pytest.mark.parametrize('grid, analysis, extra, error, match', [
    ({'banana': [1, 2]}, 'estimate', {}, TypeError, "takes no key `banana`. No other part of the library has it"),
    ({'mode': ['random']}, 'estimate', {}, TypeError, "takes no key `mode`"),
    ({'history_window': [1, 3]}, 'transfer', {}, ValueError,
     "transfer_entropy\\(\\) takes 'history_window' as its own argument"),
    ({'n_channel_splits': [2, 3]}, 'dimensionality', {}, TypeError,
     r"sweep_grid of dimensionality\(\) takes no key `n_channel_splits`\. It is an argument of dimensionality\(\), as in "
     r"dimensionality\(\.\.\., n_channel_splits=\.\.\.\)\."),
    ({'units': ['nats']}, 'estimate', {}, ValueError, "units of the whole result"),
])
def test_a_grid_key_that_changes_nothing_is_refused(grid, analysis, extra, error, match):
    x, y, w = _data()
    with pytest.raises(error, match=match):
        _call(analysis, x, y, w, sweep_grid=grid, **_COMMON, **extra)


def test_renamed_config_fields_are_swept_under_their_schema_names():
    x, y, _ = _data()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, y, sweep_grid={'split_method': ['blocked', 'random']}, **{**_COMMON, 'split': None})
    assert result.dataframe['split_method'].tolist() == ['blocked', 'random']
