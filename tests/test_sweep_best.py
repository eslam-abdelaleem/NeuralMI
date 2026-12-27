"""result.best: the configurations of a sweep ranked by held-out MI.

The best configuration has the highest held-out MI, averaged over its repeats. The configurations whose
held-out MI lies within Evaluation(band_within_se=...) standard errors of it follow, highest first, as the band at the
top of one curve holds the epochs within band_within_se standard errors of its maximum.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

import neural_mi as nmi
from neural_mi.analysis.analyses import view_of
from neural_mi.results import Results


def _sweep(held, band_within_se=1.0, units='bits', test_eval_rows=100):
    """A sweep over hidden_dim whose configurations read the held-out values ``held``."""
    n = len(held)
    dataframe = pd.DataFrame({'config_id': range(n), 'hidden_dim': [8 * 2 ** i for i in range(n)],
                              'estimate_mean': [h + 0.1 for h in held], 'test_mi_mean': held})
    runs = pd.DataFrame({'config_id': range(n), 'test_eval_rows': [test_eval_rows] * n})
    # A call records Training(band_within_se=...) among its settings.
    params = {'config_keys': ['hidden_dim'], 'units': units, 'band_within_se': band_within_se}
    return Results(settings=params, dataframe=dataframe, repeats=runs, view=view_of('estimate'))


def test_the_best_comes_first_and_those_within_top_se_follow():
    # 1 bit on 100 held-out rows has a standard error of sqrt(2 ln 2 / 100) nats, 0.17 bits.
    best = _sweep([0.5, 1.0, 0.9, 0.85]).best
    assert best['config_id'].tolist() == [1, 2, 3]
    assert list(best.columns) == ['config_id', 'hidden_dim', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
    assert best['train_minus_held_out'].tolist() == pytest.approx([0.1, 0.1, 0.1])


def test_top_se_sets_how_close_a_configuration_must_be():
    assert _sweep([0.5, 1.0, 0.9, 0.85], band_within_se=0.0).best['config_id'].tolist() == [1]
    assert _sweep([0.5, 1.0, 0.9, 0.85], band_within_se=10.0).best['config_id'].tolist() == [1, 2, 3, 0]


def test_the_standard_error_is_that_of_the_value_in_nats():
    """1 nat on 100 rows has a standard error of 0.14 nats, so 0.85 nats lies outside it."""
    assert _sweep([0.5, 1.0, 0.9, 0.85], units='nats').best['config_id'].tolist() == [1, 2]


def test_the_summary_names_the_best_and_those_within_top_se(capsys):
    _sweep([0.5, 1.0, 0.9]).summary()
    out = capsys.readouterr().out
    assert 'Best by held-out MI : hidden_dim=16 (1.0000 bits held out)' in out
    assert 'Within Evaluation(band_within_se=1) standard errors of it:' in out
    assert 'hidden_dim=32 (0.9000 bits held out)' in out and 'hidden_dim=8 ' not in out


def test_any_analysis_with_held_out_values_has_a_best():
    """best ranks the configurations of every analysis whose rows record a held-out MI."""
    sweep = _sweep([0.5, 1.0, 0.9, 0.85])
    pairs = Results(settings=sweep.settings, dataframe=sweep.dataframe, repeats=sweep.repeats,
                    view=view_of('pairwise'))
    assert pairs.best['config_id'].tolist() == [1, 2, 3]


def test_a_sweep_through_run_ranks_its_configurations():
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=600, n_channels=3, mi=1.0, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, y, n_repeats=2, sweep_grid={'hidden_dim': [4, 32]},
                        split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=10), seed=0,
                        show_progress=False)
    best = result.best
    assert best['test_mi_mean'].iloc[0] == result.dataframe['test_mi_mean'].max()
    assert best['config_id'].iloc[0] in result.config_ids


def test_best_reads_the_top_se_of_the_call():
    """best reads Evaluation(band_within_se=...) of the call. The call records it among its settings. With band_within_se=0 only the
    best configuration is left."""
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=600, n_channels=3, mi=1.0, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, y, sweep_grid={'hidden_dim': [4, 8, 32]}, training=nmi.Training(max_epochs=3),
                        show_progress=False, seed=0, verbose=False, evaluation=nmi.Evaluation(band_within_se=0.0))
    assert len(result.best) == 1


def _with_an_axis(view, axis, values):
    """Two configurations of an analysis with an axis of two keys, each with two values of the axis."""
    dataframe = pd.DataFrame({'config_id': [0, 0, 1, 1], 'hidden_dim': [8, 8, 16, 16],
                              axis[0]: [v[0] for v in values], axis[1]: [v[1] for v in values],
                              'estimate_mean': [0.6, 1.1, 1.05, 0.3], 'test_mi_mean': [0.5, 1.0, 0.95, 0.2]})
    runs = pd.DataFrame({'config_id': [0, 0, 1, 1], 'test_eval_rows': [100] * 4})
    settings = {'config_keys': ['hidden_dim'], 'axis_keys': list(axis), 'units': 'bits', 'band_within_se': 1.0}
    return Results(settings=settings, dataframe=dataframe, repeats=runs, view=view_of(view))


@pytest.mark.parametrize('view, axis', [('pairwise', ('channel_x', 'channel_y')),
                                        ('dimensionality', ('channel_split_id', 'embedding_dim'))])
def test_a_row_of_an_analysis_with_an_axis_gives_its_value_of_the_axis(view, axis):
    """A row of dataframe is one configuration and one value of the axis. best gives the keys of the axis after the
    swept settings, in the order of dataframe, so each row says which row of dataframe it is."""
    best = _with_an_axis(view, axis, [(0, 1), (1, 0), (0, 1), (1, 0)]).best
    assert list(best.columns) == ['config_id', 'hidden_dim', *axis, 'test_mi_mean', 'estimate_mean',
                                  'train_minus_held_out']
    assert best[['config_id', *axis]].values.tolist() == [[0, 1, 0], [1, 0, 1]]
    assert best['test_mi_mean'].tolist() == [1.0, 0.95]


def test_a_result_without_an_axis_keeps_its_columns():
    best = Results(settings={'config_keys': ['hidden_dim'], 'axis_keys': [], 'units': 'bits', 'band_within_se': 1.0},
                   dataframe=_sweep([0.5, 1.0]).dataframe, repeats=_sweep([0.5, 1.0]).repeats, view=view_of('estimate')).best
    assert list(best.columns) == ['config_id', 'hidden_dim', 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']


@pytest.mark.parametrize('call, axis', [
    (lambda x, y: nmi.mi(x, y, pairwise=True, sweep_grid={'hidden_dim': [8, 16]},
                         model=nmi.Model(n_layers=1, embedding_dim=4), training=nmi.Training(max_epochs=3, batch_size=64),
                         seed=0, n_workers=1, show_progress=False), ['channel_x', 'channel_y']),
    (lambda x, y: nmi.dimensionality(np.hstack([x, y]), embedding_dims=[1, 2], reference_dim=3, n_restarts=1,
                                     n_channel_splits=1, training=nmi.Training(max_epochs=3, batch_size=64), seed=0,
                                     n_workers=1, show_progress=False), ['channel_split_id', 'embedding_dim']),
], ids=['pairs over a grid', 'dimensionality'])
def test_each_row_of_best_of_a_call_is_a_row_of_its_dataframe(call, axis):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = call(x, x + rng.normal(size=(300, 2)))
    best, keys = result.best, ['config_id', *result.settings['config_keys'], *axis]
    assert list(best.columns) == [*keys, 'test_mi_mean', 'estimate_mean', 'train_minus_held_out']
    table = result.dataframe.set_index(keys)
    assert not best.duplicated(keys).any()
    for _, row in best.iterrows():
        assert table.loc[tuple(row[k] for k in keys), 'test_mi_mean'] == row['test_mi_mean']
