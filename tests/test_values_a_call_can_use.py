# tests/test_values_a_call_can_use.py
"""The one check of the values refuses only what a call cannot use.

A threshold or a limit that the code only compares with a measured value takes infinity, and NaN stays refused. A
count of the shared arguments given as None is a count that the call does not give. extract_embeddings checks the
settings of its model as a call does. A value of a signal that is infinite in the rows of 32 bits stops the call. A
setting of an augmentation takes the one check of its entry.
"""
import os
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.estimators import ESTIMATORS

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
FAST = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2), device='cpu',
            show_progress=False, seed=0)
_rng = np.random.default_rng(0)
X = _rng.standard_normal((300, 2))
Y = X + 0.5 * _rng.standard_normal((300, 2))

# The limits that the code only compares with a measured value, by the record or the group that holds each.
LIMITS = [('Evaluation', 'resolved_above_noise'), ('Evaluation', 'warn_ceiling_fraction_above'),
          ('Evaluation', 'warn_held_out_shortfall_above'), ('Evaluation', 'warn_error_amplification_above'),
          ('Evaluation', 'above_zero_se'), ('Evaluation', 'flat_top_change_fraction'),
          ('Evaluation', 'too_fast_fall_noise'), ('Evaluation', 'still_rising_noise'),
          ('Evaluation', 'saturated_above_ceiling_fraction'), ('Rigorous', 'warn_residual_above'),
          ('Rigorous', 'warn_leverage_above'), ('Rigorous', 'max_fit_curvature_t'),
          ('Preprocessing', 'warn_scale_factor_above'), ('Preprocessing', 'warn_scale_spread_above'),
          ('Preprocessing', 'warn_offset_above'), ('Preprocessing', 'warn_heavy_tail_above'),
          ('Training', 'min_improvement_fraction'), ('Continuous', 'warn_period_deviation_above'),
          ('Continuous', 'gap_factor'), ('Spikes', 'burst_factor')]


def _call(group, name, value):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if group == 'Continuous':
            t = np.arange(300) / 100.0
            return nmi.mi(nmi.Continuous(X, timestamps=t, **{name: value}), nmi.Continuous(Y, timestamps=t),
                          window_size=0.02, **GAUSSIAN)
        if group == 'Spikes':
            trains = [np.sort(np.random.default_rng(k).uniform(0, 30, 300)) for k in range(2)]
            return nmi.mi(nmi.Spikes(trains, bin_size=0.1, **{name: value}), nmi.Spikes(trains, bin_size=0.1),
                          window_size=0.5, **GAUSSIAN)
        key = 'rigorous' if group == 'Rigorous' else group.lower()
        return nmi.mi(X, Y, **{key: getattr(nmi, group)(**{name: value})}, **GAUSSIAN)


class TestALimitAtInfinity:

    @pytest.mark.parametrize('group, name', LIMITS)
    def test_it_runs_at_infinity_and_stops_at_nan(self, group, name):
        assert _call(group, name, float('inf')) is not None
        with pytest.raises(ValueError, match=rf"{name}=\.\.\.\).* must be a number .*It is nan\."):
            _call(group, name, float('nan'))

    def test_the_clip_of_smile_at_infinity_clips_nothing(self):
        estimates = [nmi.mi(X, Y, estimator=nmi.Estimator('smile', clip=clip), **FAST).estimate
                     for clip in (float('inf'), 'none')]
        assert estimates[0] == estimates[1]


class TestACountGivenAsNone:

    @pytest.mark.parametrize('name', ['n_workers', 'n_repeats', 'warn_networks_above'])
    def test_it_is_a_count_that_the_call_does_not_give(self, name):
        assert nmi.mi(X, Y, **{name: None}, **FAST).estimate == nmi.mi(X, Y, **FAST).estimate


class TestTheModelOfASavedNetwork:

    @pytest.mark.parametrize('model', [nmi.Model(critic='Separable'), nmi.Model(embedding_dim=-3),
                                       nmi.Model(n_layers=0.5)])
    def test_extract_embeddings_refuses_a_setting_as_a_call_does(self, tmp_path, model):
        path = os.path.join(tmp_path, 'network')
        nmi.mi(X, Y, output=nmi.Output(save_best_model_path=path), **FAST)
        with pytest.raises((TypeError, ValueError)) as by_extract:
            nmi.extract_embeddings(path + '.pt', X, Y, model=model)
        with pytest.raises((TypeError, ValueError)) as by_call:
            nmi.mi(X, Y, model=model, training=nmi.Training(max_epochs=1), device='cpu', show_progress=False)
        assert str(by_extract.value) == str(by_call.value)


@pytest.mark.parametrize('name', sorted(ESTIMATORS))
def test_a_value_beyond_the_range_of_32_bits_stops_the_call(name):
    big = X.copy()
    big[5, 0] = 1e300
    more = FAST if ESTIMATORS[name].trains_network else dict(show_progress=False)
    with pytest.raises(ValueError, match=r"`x` holds 1 value that is NaN, infinite or masked, in channel 0\."):
        nmi.mi(big, Y, estimator=nmi.Estimator(name), **more)


@pytest.mark.parametrize('augmentation, text', [
    ({'gaussian_noise': {'std': 'a'}}, r"augmentation_params=\{'gaussian_noise': \{'std': \.\.\.\}\}\) must be a number "
                                       r"of at least 0\.0\. It is 'a'\."),
    ({'channel_dropout': {'prob': 1.5}}, r"\{'channel_dropout': \{'prob': \.\.\.\}\}\) must be a number of at least "
                                         r"0\.0 and at most 1\.0\. It is 1\.5\."),
    ({'random_erase': {'scale': (0.5, 0.1)}}, r"must be a pair of shares from 0 to 1, the first no larger than the "
                                              r"second"),
    ({'intensity_scale': {'lo': 2.0}}, r"lo must be no larger than hi\. It has lo=2\.0 and hi=1\.2\."),
])
def test_a_wrong_setting_of_an_augmentation_stops_the_call_before_any_work(augmentation, text):
    with pytest.raises((TypeError, ValueError), match=text):
        nmi.mi(X, Y, training=nmi.Training(max_epochs=1, augmentation_params=augmentation),
               model=nmi.Model(hidden_dim=8, embedding_dim=2), device='cpu', show_progress=False)
