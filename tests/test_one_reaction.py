# tests/test_one_reaction.py
"""One reaction to each kind of thing a call cannot do, whatever the mode or critic.

A setting the call does not read is ignored, with one warning before any work.
A request the call cannot serve, such as embeddings from a critic that gives
none, is refused before any network trains. A sweep_grid that would vary
nothing is refused before any work. Whether a critic gives an embedding of
each side is declared once, by the critic, and every check asks it.
"""
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.models.critics import CRITICS, embeds_each_side
from neural_mi.validation import _warn_ineffective_settings

RNG = np.random.default_rng(0)
X = RNG.standard_normal((400, 2)).astype(np.float32)
Y = (X + RNG.standard_normal((400, 2))).astype(np.float32)
QUICK = dict(training=nmi.Training(n_epochs=1), show_progress=False, seed=0, n_workers=1)
# Each analysis that takes a grid, and plain MI with the correction.
MODE_CONFIGS = {'estimate': {}, 'rigorous': {'rigorous': True}, 'lag': {'lag': [0, 1]},
                'pairwise': {}}


def _quietly(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return nmi.mi(*args, **kwargs)


def test_each_critic_declares_whether_it_embeds_each_side():
    assert {name: cls.embeds_each_side for name, cls in CRITICS.items()} == {
        'separable': True, 'hybrid': True, 'concat': False}
    assert not embeds_each_side('concat') and embeds_each_side('hybrid')


def test_settings_the_concat_critic_does_not_read_are_ignored_with_one_warning():
    """It builds no encoder, so X's and Y's encoder settings and shared_encoder have no effect."""
    model = nmi.Model(critic_type='concat', embedding_dim=8, embedding_model_y='mlp', shared_encoder=True)
    with pytest.warns(UserWarning, match=r"embedding_dim, embedding_model_y, shared_encoder \(critic_type='concat'"):
        result = nmi.mi(X, Y, model=model, **QUICK)
    assert result.runs is not None


@pytest.mark.parametrize('asked', [{'output': nmi.Output(return_embeddings=True)},
                                   {'output': nmi.Output(track_embeddings=8)},
                                   {'output': nmi.Output(track_spectral_history=True)},
                                   {'model': nmi.Model(critic_type='concat', use_decoder=True)}],
                         ids=['returned', 'tracked', 'spectrum', 'decoder'])
def test_a_request_for_embeddings_the_critic_cannot_give_is_refused(asked):
    kwargs = {'model': nmi.Model(critic_type='concat'), **asked}
    with pytest.raises(ValueError, match="needs the critic's embedding of each side"):
        nmi.mi(X, Y, **kwargs, **QUICK)


def test_the_concat_critic_reports_no_spectrum_of_embeddings_it_does_not_have():
    concat = _quietly(X, Y, model=nmi.Model(critic_type='concat'), **QUICK)
    separable = _quietly(X, Y, **QUICK)
    assert 'pr_eig' in separable.runs.columns and 'pr_eig' not in concat.runs.columns


@pytest.mark.parametrize('mode', list(MODE_CONFIGS))
def test_a_grid_over_a_setting_nothing_reads_is_refused_in_every_mode(mode):
    """beta applies only with use_variational=True. A fixed beta is warned of, and a grid over it,
    which would train the same networks in every configuration, is refused the same way in every mode."""
    analysis = 'estimate' if mode in ('rigorous', 'lag') else mode
    with pytest.warns(UserWarning, match=r"beta \(use_variational=True only\)"):
        _warn_ineffective_settings(analysis, nmi.Model(beta=0.5), None)
    with pytest.raises(ValueError, match="sweep_grid varies 'beta', which nothing in this call reads"):
        nmi.run(X, None if mode == 'pairwise' else Y, mode=analysis, sweep_grid={'beta': [0.5, 1.0]},
                **MODE_CONFIGS[mode], **QUICK)


def test_a_grid_runs_when_some_configuration_reads_the_setting():
    """The separable critic reads embedding_dim and the concat critic does not."""
    result = _quietly(X, Y, sweep_grid={'critic_type': ['separable', 'concat'],
                                                      'embedding_dim': [4, 8]}, **QUICK)
    assert len(result.dataframe) == 4


def test_precision_refuses_repeats_and_an_estimate_runs_them():
    """The table of what each analysis accepts (analysis/modes.py, ANALYSES) refuses with its reason."""
    with pytest.raises(ValueError, match="because it trains one baseline network for each configuration"):
        nmi.run(X, Y, mode='precision', precision=nmi.Precision(tau_grid=[0.0, 0.01]),
                sweep_grid={'run_id': [0, 1]}, **QUICK)
    assert len(_quietly(X, Y, sweep_grid={'run_id': [0, 1]}, **QUICK).runs) == 2


def test_dimensionality_takes_its_repeats_from_its_restarts():
    with pytest.raises(ValueError, match=r"its restarts are its repeats \(Dimensionality\(n_restarts=\.\.\.\)\)"):
        nmi.run(X, Y, mode='dimensionality', sweep_grid={'run_id': [1, 2]}, **QUICK)


def test_a_grid_over_a_key_the_mode_sets_itself_is_refused():
    with pytest.raises(ValueError, match="sets 'embedding_dim' itself"):
        nmi.run(X, Y, mode='dimensionality', sweep_grid={'embedding_dim': [1, 2]}, **QUICK)


def test_the_lags_are_given_once():
    """lag=[...] and sweep_grid={'lag': [...]} are one request, so a call gives one of the two."""
    with pytest.raises(ValueError, match=r"lag=\[\.\.\.\] and sweep_grid=\{'lag': \[\.\.\.\]\} ask for the same thing"):
        nmi.mi(X, Y, lag=[0, 1], sweep_grid={'lag': [1, 2]}, **QUICK)
