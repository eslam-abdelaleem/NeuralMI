"""result.best: the configurations of a sweep ranked by held-out MI.

The best configuration has the highest held-out MI, averaged over its repeats. The configurations whose
held-out MI lies within Evaluation(band_within_se=...) standard errors of it follow, highest first, as the band at the
top of one curve holds the epochs within band_within_se standard errors of its maximum.
"""
import warnings

import pandas as pd
import pytest

import neural_mi as nmi
from neural_mi.analysis.modes import view_of
from neural_mi.results import Results


def _sweep(held, band_within_se=1.0, units='bits', test_eval_rows=100):
    """A sweep over hidden_dim whose configurations read the held-out values ``held``."""
    n = len(held)
    dataframe = pd.DataFrame({'config_id': range(n), 'hidden_dim': [8 * 2 ** i for i in range(n)],
                              'estimate_mean': [h + 0.1 for h in held], 'test_mi_mean': held})
    runs = pd.DataFrame({'config_id': range(n), 'test_eval_rows': [test_eval_rows] * n})
    # A call records Training(band_within_se=...) among its settings.
    params = {'config_keys': ['hidden_dim'], 'units': units, 'base_params': {'band_within_se': band_within_se}}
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
    """best ranks the configurations of every analysis whose rows record a held-out MI (A-07)."""
    sweep = _sweep([0.5, 1.0, 0.9, 0.85])
    pairs = Results(settings=sweep.settings, dataframe=sweep.dataframe, repeats=sweep.repeats,
                    view=view_of('pairwise'))
    assert pairs.best['config_id'].tolist() == [1, 2, 3]


def test_a_sweep_through_run_ranks_its_configurations():
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=600, dim=3, mi=1.0, seed=0)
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
    x, y, _ = nmi.generators.generate_correlated_gaussians(n_samples=600, dim=3, mi=1.0, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(x, y, sweep_grid={'hidden_dim': [4, 8, 32]}, training=nmi.Training(max_epochs=3),
                        show_progress=False, seed=0, verbose=False, evaluation=nmi.Evaluation(band_within_se=0.0))
    assert len(result.best) == 1
