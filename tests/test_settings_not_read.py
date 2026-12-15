# tests/test_settings_not_read.py
"""A call warns about each setting that the caller wrote and that the call does not read.

A setting counts when the caller writes it, also at its default value. A group and a record hold only the settings that
the caller wrote, and the public function passes on which of its own settings the caller wrote. Each test below writes
one setting where the call does not read it, and the same setting where the call reads it.
"""
import warnings

import numpy as np
import pytest

import neural_mi as nmi

KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
FAST = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False,
            seed=0)
_rng = np.random.default_rng(0)
X, Y = _rng.normal(size=(2, 400, 2))
T = np.arange(400) / 10.0
T_JITTER = T + _rng.normal(0, 0.002, 400)


def _said(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fn()
    return [str(w.message) for w in caught]


def _unread(said):
    return [text for text in said if 'have no effect in this call' in text or 'given but not used' in text]


class TestTheRecordOfAContinuousSignal:

    def test_a_share_of_filled_values_without_an_interpolation(self):
        said = _said(lambda: nmi.mi(nmi.Continuous(X, sample_rate=10, warn_bridged_fraction_above=0.2),
                                    nmi.Continuous(Y, sample_rate=10), window_size=1.0, **KSG))
        assert ("Settings of nmi.Continuous() of the signal `x` given but not used: warn_bridged_fraction_above. "
                "warn_bridged_fraction_above counts the values that an interpolation fills. The signal has no "
                "interpolation_method. Remove it from the record.") in said

    @pytest.mark.parametrize('stamps, reason', [
        ({'sample_rate': 10}, "The signal has no time stamps."),
        ({'timestamps': T}, "The call cuts the windows by sample number, because the time stamps of every signal lie "
                            "on one regular clock."),
    ])
    def test_a_gap_factor_where_the_call_reads_no_pause(self, stamps, reason):
        said = _said(lambda: nmi.mi(nmi.Continuous(X, gap_factor=2.5, **stamps), nmi.Continuous(Y, **stamps),
                                    window_size=1.0, **KSG))
        assert (f"Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor. gap_factor sets which "
                f"pause between two time stamps is a hole. {reason} Remove it from the record.") in said

    @pytest.mark.parametrize('settings', [{'gap_factor': 2.5},
                                          {'interpolation_method': 'linear', 'warn_bridged_fraction_above': 0.2}])
    def test_the_settings_that_the_call_reads_warn_about_nothing(self, settings):
        said = _said(lambda: nmi.mi(nmi.Continuous(X, timestamps=T_JITTER, **settings),
                                    nmi.Continuous(Y, timestamps=T_JITTER), window_size=1.0, **KSG))
        assert _unread(said) == []


def test_a_setting_of_spikes_written_at_its_default_counts():
    spikes = [np.sort(_rng.uniform(0, 30, 300))]
    said = _said(lambda: nmi.mi(nmi.Spikes(spikes, bin_size=0.5, padding_value=0.0), nmi.Spikes(spikes, bin_size=0.5),
                                window_size=1.0, **KSG))
    assert any(text.startswith("Settings of nmi.Spikes() given but not used: padding_value.") for text in said)


class TestTheGroups:

    def test_a_setting_written_at_its_default_counts(self):
        said = _said(lambda: nmi.mi(X, Y, model=nmi.Model(kernel_size=3, hidden_dim=8, embedding_dim=2),
                                    training=nmi.Training(max_epochs=1), show_progress=False))
        assert any("Model(kernel_size=...)" in text for text in _unread(said))
        said = _said(lambda: nmi.mi(X, Y, **FAST))
        assert _unread(said) == []

    @pytest.mark.parametrize('name', ['n_test_blocks', 'split_gap_fraction'])
    def test_the_blocks_of_a_random_split(self, name):
        value = {'n_test_blocks': 3, 'split_gap_fraction': 1.0}[name]
        said = _said(lambda: nmi.mi(X, Y, split=nmi.Split(split_method='random', **{name: value}), **FAST))
        assert (f"These settings have no effect in this call and are ignored: Split({name}=...) "
                f"(Split(split_method='blocked') only).") in said
        assert _unread(_said(lambda: nmi.mi(X, Y, split=nmi.Split(**{name: value}), **FAST))) == []

    def test_the_settings_of_a_scheduler_without_one(self):
        model = nmi.Model(hidden_dim=8, embedding_dim=2)
        said = _said(lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=1, scheduler_params={'T_max': 5}),
                                    model=model, show_progress=False))
        assert ("These settings have no effect in this call and are ignored: Training(scheduler_params=...) "
                "(Training(scheduler=...) only).") in said
        said = _said(lambda: nmi.mi(X, Y, training=nmi.Training(max_epochs=1, scheduler='cosine',
                                                               scheduler_params={'T_max': 5}),
                                    model=model, show_progress=False))
        assert _unread(said) == []


class TestTheArgumentsOfAFunction:

    def test_the_split_of_the_channels_with_a_second_signal(self):
        options = dict(embedding_dims=[1, 2], n_restarts=1, **FAST)
        said = _said(lambda: nmi.dimensionality(X, Y, channel_split_method='spatial', **options))
        assert ("These settings have no effect in this call and are ignored: "
                "dimensionality(channel_split_method=...) (with `y` every fit compares `x` and `y` and splits no "
                "channels).") in said
        assert not any('channel_split_method' in text for text in _said(lambda: nmi.dimensionality(X, Y, **options)))
        assert not any('channel_split_method' in text
                       for text in _said(lambda: nmi.dimensionality(X, channel_split_method='spatial', **options)))

    def test_equalize_rows_without_a_list_of_lags_or_windows(self):
        said = _said(lambda: nmi.mi(X, Y, equalize_rows=True, **KSG))
        assert any(text.startswith("equalize_rows=True has no effect here.") for text in said)
        assert not any('equalize_rows=True has no effect' in text
                       for text in _said(lambda: nmi.mi(X, Y, lag=[0, 2], equalize_rows=True, **KSG)))

    def test_a_permutation_test_of_both_directions(self):
        test = nmi.Permutation(n_permutations=3, warn_permutations_below=1)
        said = _said(lambda: nmi.transfer_entropy(source=X[:, :1], target=Y[:, :1], history_window=2,
                                                  both_directions=True, permutation=test, **KSG))
        assert ("The permutation test moves `source` and tests the direction from `source` to `target` only. "
                "both_directions=True adds the reverse direction without a p_value.") in said
        said = _said(lambda: nmi.transfer_entropy(source=X[:, :1], target=Y[:, :1], history_window=2,
                                                  permutation=test, **KSG))
        assert not any('tests the direction' in text for text in said)


class TestAFixedSettingThatTheGridAlsoSets:
    """Every configuration reads the value of the grid, so a value that a group, the estimator or a record fixes goes
    unread. The warning names it with its fixed value."""

    @pytest.mark.parametrize('call, text', [
        (lambda: nmi.mi(X, Y, estimator=nmi.Estimator('ksg', n_neighbors=3), sweep_grid={'n_neighbors': [5, 7]},
                        show_progress=False),
         "Estimator('ksg', n_neighbors=3) (sweep_grid sets n_neighbors in every configuration)"),
        (lambda: nmi.mi(X, Y, model=nmi.Model(hidden_dim=8, embedding_dim=2), training=nmi.Training(max_epochs=1),
                        sweep_grid={'hidden_dim': [16, 32]}, device='cpu', show_progress=False),
         "Model(hidden_dim=8) (sweep_grid sets hidden_dim in every configuration)"),
        (lambda: nmi.mi(nmi.Continuous(X, sample_rate=10), Y, window_size=1.0, sweep_grid={'sample_rate': [10, 20]},
                        **KSG),
         "Continuous(sample_rate=10) of `x` (sweep_grid sets sample_rate in every configuration)"),
    ])
    def test_the_warning_names_the_fixed_value_once(self, call, text):
        assert sum(text in said for said in _unread(_said(call))) == 1

    @pytest.mark.parametrize('call', [
        lambda: nmi.mi(X, Y, estimator=nmi.Estimator('ksg'), sweep_grid={'n_neighbors': [5, 7]}, show_progress=False),
        lambda: nmi.mi(X, Y, model=nmi.Model(embedding_dim=2), training=nmi.Training(max_epochs=1),
                       sweep_grid={'hidden_dim': [16, 32]}, device='cpu', show_progress=False),
    ])
    def test_the_grid_alone_warns_about_nothing(self, call):
        assert not any('sweep_grid sets' in said for said in _said(call))
