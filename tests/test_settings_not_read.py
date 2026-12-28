# tests/test_settings_not_read.py
"""A call warns about each setting that the caller wrote and that the call does not read.

A setting counts when the caller writes it, also at its default value. A group and a record hold only the settings that
the caller wrote, and the public function passes on which of its own settings the caller wrote. Each test below writes
one setting where the call does not read it, and the same setting where the call reads it. A grid over a setting that no
configuration reads is refused, for a setting of a group and for a setting of a record.
"""
import random
import warnings
from dataclasses import fields

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import engine, validation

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
        ({'timestamps': T}, "The signal has time stamps on a regular clock, so the call cuts the windows by sample "
                            "number."),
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
    assert any(text.startswith("Settings of nmi.Spikes() of the signal `x` given but not used: padding_value.")
               for text in said)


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

    @pytest.mark.parametrize('method', [None, 'spatial'])
    def test_the_lag_of_the_lagged_split_with_another_split(self, method):
        """Only the lagged split reads ``temporal_lag``. The default split and a split that the caller names say
        so. A call with `y` names the setting with the reason of every setting of a split."""
        options = dict(embedding_dims=[1, 2], n_restarts=1, n_workers=1, training=nmi.Training(max_epochs=1),
                       model=nmi.Model(hidden_dim=8), show_progress=False, seed=0)
        split = {} if method is None else {'channel_split_method': method}
        said = _said(lambda: nmi.dimensionality(X, temporal_lag=5, **split, **options))
        assert ("These settings have no effect in this call and are ignored: dimensionality(temporal_lag=...) "
                "(dimensionality(channel_split_method='lagged') only).") in said
        said = _said(lambda: nmi.dimensionality(X, Y, temporal_lag=5, **options))
        assert ("These settings have no effect in this call and are ignored: dimensionality(temporal_lag=...) "
                "(with `y` every fit compares `x` and `y` and splits no channels).") in said
        assert not any('(dimensionality(channel_split_method=' in text for text in said)
        assert _unread(_said(lambda: nmi.dimensionality(X, channel_split_method='lagged', temporal_lag=5,
                                                        **options))) == []
        assert _unread(_said(lambda: nmi.dimensionality(X, **split, **options))) == []

    @pytest.mark.parametrize('method', [None, 'rounding'])
    def test_the_draws_of_noise_with_another_corruption(self, method):
        """Only the corruption by noise draws ``n_noise_draws`` times. The rounding of the default and a rounding
        that the caller names say so."""
        options = dict(corruption_levels=[0.0, 0.5], **FAST)
        named = {} if method is None else {'corruption_method': method}
        said = _said(lambda: nmi.coding_precision(X, Y, n_noise_draws=3, **named, **options))
        assert ("These settings have no effect in this call and are ignored: coding_precision(n_noise_draws=...) "
                "(coding_precision(corruption_method='noise') only).") in said
        assert _unread(_said(lambda: nmi.coding_precision(X, Y, corruption_method='noise', n_noise_draws=3,
                                                          **options))) == []
        assert _unread(_said(lambda: nmi.coding_precision(X, Y, **named, **options))) == []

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

    def test_a_permutation_test_of_both_directions_of_the_pairs_of_one_recording(self):
        """Both signals of such a call are `x`, so the warning names the two channels of a pair."""
        test = nmi.Permutation(n_permutations=3, warn_permutations_below=1)
        said = _said(lambda: nmi.transfer_entropy(X, history_window=2, pairwise=True, both_directions=True,
                                                  permutation=test, **KSG))
        assert ("The permutation test moves the first channel of each pair and tests the direction from the first "
                "channel of each pair to the second only. both_directions=True adds the reverse direction without a "
                "p_value.") in said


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


ROWS = _rng.normal(size=(300, 2, 8))
ONE_EPOCH = nmi.Training(max_epochs=1, batch_size=64)
QUIET = dict(show_progress=False, seed=0, verbose=False)


def _same(curve):
    """A function of a caller that smooths the held-out curve: it returns the curve as it is."""
    return list(curve)


def _halved(curve):
    """A second function of a caller that smooths the held-out curve."""
    return [value / 2 for value in curve]


_IN_THEIR_PLACE = "(Evaluation(custom_smoothing_fn=...) smooths the held-out curve in their place)"


class TestAFixedSettingBesideAGrid:
    """A fixed setting has no effect when no configuration of the grid reads it. The warning reads each
    configuration with the groups and the estimator of that configuration."""

    @pytest.mark.parametrize('call', [
        lambda: nmi.mi(ROWS, ROWS, model=nmi.Model(n_heads=2, embedding_dim=4, hidden_dim=8), training=ONE_EPOCH,
                       sweep_grid={'encoder': ['transformer']}, **QUIET),
        lambda: nmi.mi(ROWS, ROWS, model=nmi.Model(n_heads=2, embedding_dim=4, hidden_dim=8), training=ONE_EPOCH,
                       sweep_grid={'encoder': ['transformer', 'mlp']}, **QUIET),
        lambda: nmi.mi(X, Y, model=nmi.Model(hidden_dim_head=8), training=ONE_EPOCH,
                       sweep_grid={'critic': ['hybrid']}, **QUIET),
        lambda: nmi.mi(X, Y, model=nmi.Model(mi_weight=0.5), training=ONE_EPOCH,
                       sweep_grid={'use_variational': [True, False]}, **QUIET),
        lambda: nmi.mi(X, Y, model=nmi.Model(embedding_dim=8), training=ONE_EPOCH, estimator=nmi.Estimator('ksg'),
                       sweep_grid={'estimator': ['infonce']}, **QUIET),
        lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(curve_smoothing_sigma=2.0), training=ONE_EPOCH,
                       sweep_grid={'custom_smoothing_fn': [None, _same]}, **QUIET),
    ])
    def test_a_setting_that_a_configuration_reads_warns_about_nothing(self, call):
        assert not any('trains no network' in said or '=...)' in said for said in _unread(_said(call)))

    @pytest.mark.parametrize('call, text', [
        (lambda: nmi.mi(X, Y, model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': ['ksg']}, **QUIET),
         "Model(embedding_dim=...) (Estimator('ksg') trains no network and estimates on every row)"),
        (lambda: nmi.mi(X, Y, model=nmi.Model(embedding_dim=8), training=ONE_EPOCH,
                        sweep_grid={'critic': ['concat']}, **QUIET),
         "Model(embedding_dim=...) (Model(critic='concat') scores the raw pair with one MLP and builds no encoder)"),
        (lambda: nmi.mi(X, Y, split=nmi.Split(n_test_blocks=3), training=ONE_EPOCH,
                        sweep_grid={'split_method': ['random']}, **QUIET),
         "Split(n_test_blocks=...) (Split(split_method='blocked') only)"),
        (lambda: nmi.mi(ROWS, ROWS, model=nmi.Model(n_heads=2, embedding_dim=4, hidden_dim=8), training=ONE_EPOCH,
                        sweep_grid={'encoder': ['mlp']}, **QUIET),
         "Model(n_heads=...) (applies to the encoder 'transformer')"),
        # A filter of the held-out curve beside the function that replaces it, in a grid over another setting, over
        # the estimator and over the function itself.
        (lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(custom_smoothing_fn=_same, curve_smoothing_sigma=2.0),
                        training=ONE_EPOCH, sweep_grid={'hidden_dim': [8, 16]}, **QUIET),
         f"Evaluation(curve_smoothing_sigma=...) {_IN_THEIR_PLACE}"),
        (lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(custom_smoothing_fn=_same, curve_median_window=3),
                        training=ONE_EPOCH, sweep_grid={'estimator': ['infonce', 'smile']}, **QUIET),
         f"Evaluation(curve_median_window=...) {_IN_THEIR_PLACE}"),
        (lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(curve_smoothing_sigma=2.0), training=ONE_EPOCH,
                        sweep_grid={'custom_smoothing_fn': [_same, _halved]}, **QUIET),
         f"Evaluation(curve_smoothing_sigma=...) {_IN_THEIR_PLACE}"),
    ])
    def test_a_setting_that_no_configuration_reads_is_named(self, call, text):
        assert sum(text in said for said in _unread(_said(call))) == 1


class TestAKeyOfTheGridThatNoConfigurationReads:
    """The grid refuses a key that no configuration reads. A configuration reads with its own estimator and its own
    split."""

    @pytest.mark.parametrize('call, key, reason', [
        (lambda: nmi.mi(X, Y, split=nmi.Split(split_method='random'), training=ONE_EPOCH,
                        sweep_grid={'n_test_blocks': [3, 5]}, **QUIET),
         'n_test_blocks', r"Split\(n_test_blocks=...\) \(Split\(split_method='blocked'\) only\)"),
        (lambda: nmi.mi(X, Y, training=ONE_EPOCH, sweep_grid={'split_method': ['random'], 'n_test_blocks': [3, 5]},
                        **QUIET),
         'n_test_blocks', r"Split\(n_test_blocks=...\) \(Split\(split_method='blocked'\) only\)"),
        (lambda: nmi.mi(X, Y, estimator=nmi.Estimator('ksg'), sweep_grid={'train_fraction': [0.7, 0.9]}, **QUIET),
         'train_fraction', r"Split\(train_fraction=...\) \(Estimator\('ksg'\) trains no network"),
        (lambda: nmi.mi(X, Y, sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]}, **QUIET),
         'embedding_dim', r"Model\(embedding_dim=...\) \(Estimator\('ksg'\) trains no network"),
        (lambda: nmi.mi(X, Y, estimator=nmi.Estimator('infonce'),
                        sweep_grid={'estimator': ['ksg'], 'max_epochs': [1, 2]}, **QUIET),
         'max_epochs', r"Training\(max_epochs=...\) \(Estimator\('ksg'\) trains no network"),
        # A filter of the held-out curve where the function of the caller replaces it in every configuration.
        (lambda: nmi.mi(X, Y, evaluation=nmi.Evaluation(custom_smoothing_fn=_same), training=ONE_EPOCH,
                        sweep_grid={'curve_smoothing_sigma': [1.0, 2.0]}, **QUIET),
         'curve_smoothing_sigma', r"Evaluation\(curve_smoothing_sigma=...\) \(Evaluation\(custom_smoothing_fn=...\) "
                                  r"smooths the held-out curve in their place\)"),
        (lambda: nmi.mi(X, Y, training=ONE_EPOCH,
                        sweep_grid={'curve_median_window': [1, 3], 'custom_smoothing_fn': [_same, _halved]}, **QUIET),
         'curve_median_window', r"Evaluation\(curve_median_window=...\) \(Evaluation\(custom_smoothing_fn=...\) "
                                r"smooths the held-out curve in their place\)"),
    ])
    def test_the_key_is_refused_with_the_reason(self, call, key, reason):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(ValueError, match=rf"sweep_grid varies '{key}', but nothing in this call reads {reason}"):
                call()

    @pytest.mark.parametrize('call, rows', [
        (lambda: nmi.mi(X, Y, estimator=nmi.Estimator('ksg'), training=ONE_EPOCH,
                        sweep_grid={'estimator': ['infonce'], 'embedding_dim': [8, 16]}, **QUIET), 2),
        (lambda: nmi.mi(X, Y, training=ONE_EPOCH, sweep_grid={'estimator': ['ksg', 'infonce'],
                                                               'embedding_dim': [8, 16]}, **QUIET), 4),
        (lambda: nmi.mi(X, Y, training=ONE_EPOCH, sweep_grid={'split_method': ['blocked', 'random'],
                                                               'n_test_blocks': [3, 5]}, **QUIET), 4),
        (lambda: nmi.mi(X, Y, training=ONE_EPOCH, sweep_grid={'train_fraction': [0.7, 0.9]}, **QUIET), 2),
        (lambda: nmi.mi(X, Y, training=ONE_EPOCH, sweep_grid={'curve_smoothing_sigma': [0.5, 2.0],
                                                               'custom_smoothing_fn': [None, _same]}, **QUIET), 4),
    ])
    def test_a_key_that_a_configuration_reads_runs(self, call, rows):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert len(call().dataframe) == rows


SIGNS = (X[:, :1] > 0).astype(int)
TRAINS = [np.sort(np.random.default_rng(k).uniform(0, 40, 400)) for k in (1, 2)]
T_PAUSE = T + 0.3 * (np.arange(400) >= 200)          # one pause of 4 periods
PAUSES = {'gap_factor': [1.5, 5.5]}
HOLE = "gap_factor sets which pause between two time stamps is a hole."
FIRST = "warn_period_deviation_above compares the first interval between two time stamps with the median interval."
NO_STAMPS = "The signals `x` and `y` have no time stamps."
ON_A_CLOCK = ("The signals `x` and `y` have time stamps on a regular clock, so the call cuts the windows by sample "
              "number.")


def _of_two(**settings):
    return nmi.Continuous(X, **settings), nmi.Continuous(Y, **settings)


class TestASettingOfARecordInAGrid:
    """``reference/USING.md`` says that the grid refuses "a setting that nothing in the call reads". The refusal of a
    setting of a record gives the reason that the warning about the same setting gives."""

    @pytest.mark.parametrize('signals, window, grid, reason', [
        (_of_two(), 1, PAUSES, f"{HOLE} {NO_STAMPS}"),
        (_of_two(sample_rate=10), 0.5, PAUSES, f"{HOLE} {NO_STAMPS}"),
        (_of_two(timestamps=T), 0.5, PAUSES, f"{HOLE} {ON_A_CLOCK}"),
        (_of_two(timestamps=T, sample_rate=10), 0.5, PAUSES, f"{HOLE} {ON_A_CLOCK}"),
        ((nmi.Continuous(X, timestamps=T), nmi.Continuous(Y, sample_rate=10)), 0.5, PAUSES,
         f"{HOLE} The signal `x` has time stamps on a regular clock, so the call cuts the windows by sample number. "
         f"The signal `y` has no time stamps."),
        (_of_two(), 1, {'warn_period_deviation_above': [0.05, 0.5]}, f"{FIRST} {NO_STAMPS}"),
        (_of_two(timestamps=T), 0.5, {'warn_period_deviation_above': [0.05, 0.5]}, f"{FIRST} {ON_A_CLOCK}"),
        (_of_two(timestamps=T_PAUSE), 0.5, {'warn_bridged_fraction_above': [0.5, 0.9]},
         "warn_bridged_fraction_above counts the values that an interpolation fills. The signals `x` and `y` have no "
         "interpolation_method."),
        ((nmi.Categorical(SIGNS), nmi.Continuous(Y)), 4, {'min_coverage_fraction': [0.5, 1.0]},
         "min_coverage_fraction sets the share of the slots of a window that must hold a label. The call cuts the "
         "windows by sample number, so every slot holds a label."),
        ((nmi.Categorical(SIGNS), nmi.Continuous(Y)), 4, {'warn_encoding_width_above': [10, 100]},
         "warn_encoding_width_above counts the columns of a window under encoding_method='full_trajectory'. The signal "
         "`x` has another encoding_method."),
        ((nmi.Spikes(TRAINS), nmi.Continuous(Y, sample_rate=10)), 0.5, {'convert_counts_to_rates': [False, True]},
         "convert_counts_to_rates is read only with bin_size. Without bin_size a window holds the spike times and bins "
         "nothing."),
        *(((nmi.Spikes(TRAINS, bin_size=0.1), nmi.Continuous(Y, sample_rate=10)), 0.5, {key: values},
           f"{key} is read only without bin_size, where each window holds the spike times. With bin_size a window "
           f"holds the counts of its bins, so nmi.Spikes() does not read it.")
          for key, values in (('max_spikes_per_window', [5, 50]), ('padding_value', [0.0, -1.0]),
                              ('drop_bursty_neurons', [False, True]), ('burst_factor', [2.0, 9.0]),
                              ('warn_window_start_spike_fraction_above', [0.1, 0.9]),
                              ('start_pad_fraction', [0.0, 0.2]))),
    ], ids=['no time stamps', 'a rate', 'a regular clock', 'a regular clock with a rate', 'a clock and a rate',
            'the first interval without time stamps', 'the first interval of a regular clock', 'no interpolation',
            'the share of the labels', 'a narrow encoding', 'rates of spike times', 'the size of a window of counts',
            'the padding of counts', 'the bursts of counts', 'the burst factor of counts', 'the first spike of counts',
            'the start of a window of counts'])
    def test_the_key_is_refused_with_the_reason(self, signals, window, grid, reason):
        key, = grid
        with pytest.raises(ValueError) as error:
            nmi.mi(*signals, window_size=window, sweep_grid=grid, **KSG)
        assert str(error.value) == (f"sweep_grid varies `{key}`, but nothing in this call reads it. {reason} Every "
                                    f"configuration would give the same result. Remove `{key}` from the grid.")

    def test_the_silent_bins_of_a_function_over_time(self):
        source, target = nmi.Spikes(TRAINS, bin_size=0.1), nmi.Spikes(TRAINS[:1], bin_size=0.1)
        with pytest.raises(ValueError) as error:
            nmi.transfer_entropy(source=source, target=target, history_window=1,
                                 sweep_grid={'drop_empty_windows': [False, True]}, **KSG)
        assert str(error.value) == (
            "sweep_grid varies `drop_empty_windows`, but nothing in this call reads it. drop_empty_windows leaves out "
            "the windows without a spike. A function over time keeps every bin of a spike signal, because dropping a "
            "bin would put two distant bins next to each other and change what an offset means. Every configuration "
            "would give the same result. Remove `drop_empty_windows` from the grid.")

    @pytest.mark.parametrize('call', [
        lambda x, y, w, grid: nmi.mi(x, y, window_size=5, sweep_grid=grid, **FAST),
        lambda x, y, w, grid: nmi.mi(x, pairwise=True, window_size=5, sweep_grid=grid, **KSG),
        lambda x, y, w, grid: nmi.mi(x, y, window_size=5, rigorous=True, sweep_grid=grid, **KSG),
        lambda x, y, w, grid: nmi.mi(x, y, window_size=5, sweep_grid={**grid, 'lag': [0, 5]}, **KSG),
        lambda x, y, w, grid: nmi.mi(x, y, sweep_grid={**grid, 'window_size': [4, 5]}, **KSG),
        lambda x, y, w, grid: nmi.mi(x, y, window_size=5, sweep_grid={'learning_rate': [1e-4, 1e-3], **grid}, **FAST),
        lambda x, y, w, grid: nmi.conditional_mi(x, y, given=w, window_size=5, sweep_grid=grid, **KSG),
        lambda x, y, w, grid: nmi.interaction_information(x, y, w, window_size=5, sweep_grid=grid, **KSG),
        lambda x, y, w, grid: nmi.transfer_entropy(source=x, target=y, history_window=2, sweep_grid=grid, **KSG),
        lambda x, y, w, grid: nmi.active_information_storage(x, history_window=2, sweep_grid=grid, **KSG),
        lambda x, y, w, grid: nmi.mi_rate(x, y, half_window_x=1, history_window=2, sweep_grid=grid, **KSG),
        lambda x, y, w, grid: nmi.custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]},
                                                  sweep_grid=grid, **KSG),
        lambda x, y, w, grid: nmi.dimensionality(x, window_size=5, sweep_grid=grid, **FAST),
        lambda x, y, w, grid: nmi.coding_precision(x, y, corruption_levels=[0.1], window_size=5, sweep_grid=grid,
                                                   **FAST),
    ], ids=['a network', 'pairs', 'rigorous', 'a list of lags', 'a list of windows', 'a second key',
            'conditional_mi', 'interaction_information', 'transfer_entropy', 'active_information_storage', 'mi_rate',
            'custom_quantity', 'dimensionality', 'coding_precision'])
    def test_every_function_refuses_the_key_before_any_work(self, call, monkeypatch):
        monkeypatch.setattr(engine, '_prepare', lambda *_: pytest.fail("The call prepared its rows."))
        with pytest.raises(ValueError, match="sweep_grid varies `gap_factor`, but nothing in this call reads it"):
            call(nmi.Continuous(X), nmi.Continuous(Y), nmi.Continuous(X[:, :1]), PAUSES)

    @pytest.mark.parametrize('make, window, grid', [
        (lambda **s: _of_two(timestamps=T_PAUSE, **s), 0.5, PAUSES),
        (lambda **s: (nmi.Continuous(X, timestamps=T_PAUSE, **s), nmi.Continuous(Y, sample_rate=10, **s)), 0.5, PAUSES),
        (lambda **s: _of_two(timestamps=T_PAUSE, gap_factor=5.5, **s), 0.5,
         {'interpolation_method': [None, 'linear'], 'warn_bridged_fraction_above': [0.5, 0.9]}),
        (lambda **s: (nmi.Spikes(TRAINS, **s), nmi.Continuous(Y, sample_rate=10)), 0.5,
         {'max_spikes_per_window': [1, 50]}),
        (lambda **s: (nmi.Spikes(TRAINS, **s), nmi.Spikes(TRAINS[:1], **{**s, 'bin_size': 0.1})), 0.5,
         {'padding_value': [0.0, -1.0]}),
        (lambda **s: (nmi.Spikes(TRAINS, bin_size=0.1, **s), nmi.Continuous(Y, sample_rate=10)), 0.5,
         {'convert_counts_to_rates': [False, True]}),
        (lambda **s: (nmi.Spikes(TRAINS, **s), nmi.Continuous(Y, sample_rate=10)), 0.1,
         {'drop_empty_windows': [False, True]}),
        (lambda **s: (nmi.Categorical(SIGNS, timestamps=T_PAUSE, **s), nmi.Continuous(Y, sample_rate=10)), 0.5,
         {'min_coverage_fraction': [0.1, 1.0]}),
    ], ids=['a pause', 'a pause in one signal', 'an interpolation in one configuration', 'spike times',
            'spike times beside counts', 'counts', 'silent windows', 'labels with a pause'])
    def test_a_key_that_a_configuration_reads_runs(self, make, window, grid):
        """This test pins grids that run. Each configuration gives the estimate of a call with its settings."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(*make(), window_size=window, sweep_grid=grid, **KSG)
            keys = list(grid)
            alone = [nmi.mi(*make(**{key: row[key] for key in keys if row[key] is not None}), window_size=window,
                            **KSG).estimate for _, row in result.dataframe.iterrows()]
        assert len(result.dataframe) == np.prod([len(values) for values in grid.values()])
        assert list(result.dataframe['estimate_mean']) == alone


# 544 configurations of two settings that every network reads. Behind a first key of two values and a second key of
# two values, the first value of the first key holds the first 1088 configurations of the grid.
MANY = {'hidden_dim': [16 + k for k in range(32)], 'learning_rate': [1e-4 * (k + 1) for k in range(17)]}


class TestAGridOfManyConfigurations:
    """The check of a grid and the warning read every configuration of a grid, whatever their number. In a grid of
    two first values below, the first 1088 configurations do not read the setting and the 1088 after them read it.
    The tests call the two checks themselves, so they train nothing."""

    @pytest.mark.parametrize('grid', [
        {'critic': ['concat', 'separable'], 'embedding_dim': [8, 16]},
        {'split_method': ['random', 'blocked'], 'n_test_blocks': [3, 5]},
        {'estimator': ['ksg', 'infonce'], 'embedding_dim': [8, 16]},
    ])
    def test_a_key_that_a_late_configuration_reads_is_accepted(self, grid):
        validation.check_grid('estimate', {**grid, **MANY})

    def test_a_key_that_no_configuration_reads_is_refused(self):
        with pytest.raises(ValueError, match="sweep_grid varies 'embedding_dim', but nothing in this call reads"):
            validation.check_grid('estimate', {'critic': ['concat'], 'embedding_dim': [8, 16], **MANY})

    @pytest.mark.parametrize('encoders, named', [(['mlp', 'transformer'], 0), (['mlp'], 1)])
    def test_a_fixed_setting_is_named_when_no_configuration_reads_it(self, encoders, named):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            validation.warn_ineffective_settings('estimate', nmi.Model(n_heads=2), None,
                                                 grid={'encoder': encoders, 'embedding_dim': [8, 16], **MANY})
        assert sum('Model(n_heads=...)' in str(warning.message) for warning in caught) == named


class _OwnEncoder(torch.nn.Module):
    def __init__(self, input_dim=4, embedding_dim=8, hidden_dim=16):
        super().__init__()
        self.net = torch.nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


class _OwnCritic(torch.nn.Module):
    def __init__(self, embedding_dim=8):
        super().__init__()

    def forward(self, x, y):
        return x @ y.T


# The values among which a setting is drawn when the check reads its value to decide about another setting.
_DRAWN = {
    'encoder': sorted(validation.ENCODERS), 'encoder_y': sorted(validation.ENCODERS),
    'critic': sorted(validation.CRITICS), 'custom_encoder': [_OwnEncoder], 'custom_encoder_y': [_OwnEncoder],
    'custom_critic': [_OwnCritic],
    'custom_smoothing_fn': [_same], 'scheduler': ['step'], 'split_method': ['random', 'blocked'],
    'train_indices': [np.arange(80)], 'test_indices': [np.arange(80, 100)], 'track_embeddings': [True, False, 0.5],
    'track_train_mi': [True, False], 'units': ['bits', 'nats'], 'save_best_model_path': ['model.pt'],
    'scheduler_params': [{'step_size': 1}], 'hidden_dim_head': [8], 'n_layers_head': [1],
    'channel_transform': ['std', 'copula'], 'time_transform': ['ar'],
}
# A setting of this list is written in one call of twenty, so that the calls without it stay frequent.
_RARE = ('custom_encoder', 'custom_encoder_y', 'custom_critic', 'train_indices', 'test_indices')


def _a_value(name, rng):
    """A value of the setting ``name`` that is not None."""
    if name in _DRAWN:
        return rng.choice(_DRAWN[name])
    entry = validation.BASE_PARAMS_SCHEMA[name]
    kinds = entry['type'] if isinstance(entry['type'], tuple) else (entry['type'],)
    if bool in kinds:
        return rng.choice([True, False])
    if entry.get('default') is not None:
        return entry['default']
    return {int: 2, float: 0.5, str: 'mlp', dict: {}}[next(kind for kind in kinds if kind in (int, float, str, dict))]


class TestTheWarningWithAndWithoutAGrid:
    """A call without a grid asks once which of its settings it does not read. A call with a grid over a setting of
    a group asks at each configuration. A grid of one configuration that sets a setting to its default changes
    nothing, so the warning has the same text with the grid and without it. The test draws the fixed settings from
    every setting of the six groups. It calls the warning itself, so it trains nothing."""

    GROUPS = (nmi.Model, nmi.Training, nmi.Output, nmi.Evaluation, nmi.Split, nmi.Preprocessing)

    def test_a_grid_that_changes_nothing_keeps_the_text_of_the_warning(self):
        rng = random.Random(0)
        names = {f.name for cls in self.GROUPS for f in fields(cls)}
        written, with_a_warning = set(), 0
        for _ in range(4000):
            fixed = {}
            for cls in self.GROUPS:
                chosen = {f.name: _a_value(f.name, rng) for f in fields(cls) if f.name != 'max_epochs'
                          and rng.random() < (0.05 if f.name in _RARE else 0.25)}
                fixed[cls] = cls(**chosen) if chosen or rng.random() < 0.5 else None
                written |= set(chosen)
            estimator = rng.choice([None, nmi.Estimator('ksg'), nmi.Estimator('infonce'), nmi.Estimator('smile')])
            call = dict(output=fixed[nmi.Output], split=fixed[nmi.Split], estimator=estimator,
                        several_terms=rng.random() < 0.3, evaluation=fixed[nmi.Evaluation],
                        rows_move=rng.random() < 0.5, preprocessing=fixed[nmi.Preprocessing],
                        kinds=rng.choice([{'continuous'}, {'spike'}, {'categorical'}, {'continuous', 'spike'}]),
                        rate=rng.random() < 0.3)
            analysis = rng.choice(sorted(validation.ANALYSES))
            alone, beside_a_grid = (
                _said(lambda: validation.warn_ineffective_settings(analysis, fixed[nmi.Model], fixed[nmi.Training],
                                                                   grid=grid, **call))
                for grid in (None, {'max_epochs': [300]}))
            assert alone == beside_a_grid, (analysis, fixed, estimator)
            with_a_warning += bool(alone)
        # The draws cover each setting of the groups but the key of the grid, and most of them warn.
        assert written == names - {'max_epochs'}
        assert with_a_warning > 3000


class TestTheDeviceOfACallThatTrainsNothing:
    """A setting that is accepted is read. ``device`` is the device of the networks, so a call whose estimators train
    none warns that it has no effect."""

    TEXT = "These settings have no effect in this call and are ignored: "

    def _device(self, fn):
        return [text for text in _said(fn) if 'device=...' in text]

    @pytest.mark.parametrize('name, call', [
        ('ksg', lambda: nmi.mi(X, Y, device='cpu', **KSG)),
        ('gaussian', lambda: nmi.mi(X, Y, device='cpu', estimator=nmi.Estimator('gaussian'), show_progress=False)),
        ('ksg', lambda: nmi.mi(X, Y, device='cpu', rigorous=nmi.Rigorous(n_chunks=range(1, 4), min_fit_points=2),
                               **KSG)),
        ('ksg', lambda: nmi.mi(X, Y, device='cpu', permutation=nmi.Permutation(n_permutations=2), **KSG)),
        ('ksg', lambda: nmi.transfer_entropy(X, pairwise=True, history_window=2, device='cpu', **KSG)),
        ('ksg', lambda: nmi.conditional_mi(X, Y, given=X[::-1].copy(), device='cpu', **KSG)),
    ])
    def test_the_call_warns_once(self, name, call):
        assert self._device(call) == [self.TEXT + f"device=... (Estimator('{name}') trains no network)."]

    def test_a_grid_of_estimators_that_train_nothing_names_them(self):
        said = self._device(lambda: nmi.mi(X, Y, device='cpu', sweep_grid={'estimator': ['ksg', 'gaussian']},
                                           show_progress=False))
        assert said == [self.TEXT + "device=... (Estimator('ksg') and Estimator('gaussian') train no network)."]

    def test_no_device_gives_no_warning(self):
        """Pins what stays: the warning counts a device that the call writes."""
        assert self._device(lambda: nmi.mi(X, Y, device=None, **KSG)) == []
        assert self._device(lambda: nmi.mi(X, Y, **KSG)) == []

    def test_a_call_that_trains_reads_the_device(self):
        """Pins what stays: a network, alone or in one configuration of a grid, reads the device."""
        assert self._device(lambda: nmi.mi(X, Y, device='cpu', **FAST)) == []
        assert self._device(lambda: nmi.mi(X, Y, device='cpu', sweep_grid={'estimator': ['ksg', 'infonce']},
                                           **FAST)) == []


def _slow(n_channels, seed):
    """600 samples of channels with heavy tails, far from zero, each of which resembles its own past."""
    steps = np.random.default_rng(seed).normal(size=(600, n_channels))
    series = np.zeros_like(steps)
    for i in range(1, len(steps)):
        series[i] = 0.9 * series[i - 1] + steps[i]
    return 1000 + np.exp(series)


SLOW_X, SLOW_Y = _slow(2, 0), _slow(1, 1)
SPIKES = [nmi.Spikes([np.sort(_rng.uniform(0, 100, n))], bin_size=0.1) for n in (900, 700)]
LABELS = nmi.Categorical(np.arange(600) % 3), nmi.Categorical(np.arange(600) // 5 % 2)
UNSCALED = {**FAST, 'model': nmi.Model(hidden_dim=8, embedding_dim=2, use_input_scaling=False)}
PLAIN_KSG = {**KSG, 'estimator': nmi.Estimator('ksg', gaussianize=False)}
GAUSSIAN = {**KSG, 'estimator': nmi.Estimator('gaussian')}


def _of_samples(**settings):
    return nmi.mi(SLOW_X, SLOW_Y, **settings)


def _over_time(**settings):
    return nmi.transfer_entropy(source=SLOW_X, target=SLOW_Y, history_window=2, **settings)


def _of_spikes(**settings):
    return nmi.mi(*SPIKES, window_size=0.5, **settings)


class TestTheSettingsOfTheDataCheck:
    """A call names each setting of the data check that the check reads for none of its signals."""

    # A low and a high value of each threshold. A call that reads the threshold says something else at the two values.
    VALUES = {'warn_scale_factor_above': (1.0, 1e300), 'warn_predictable_fraction_above': (0.0, 1.0),
              'warn_scale_spread_above': (1.0, 1e300), 'warn_offset_above': (1.0, 1e300),
              'warn_heavy_tail_above': (1e-9, 1e300), 'warn_constant_fraction_above': (0.0, 1.0)}
    CASES = {
        'a network': (_of_samples, FAST), 'a network without scaling': (_of_samples, UNSCALED),
        'a network over time': (_over_time, FAST), 'a network on spikes': (_of_spikes, FAST),
        'a network without scaling on spikes': (_of_spikes, UNSCALED),
        'a network on labels': (lambda **settings: nmi.mi(*LABELS, window_size=5, **settings), UNSCALED),
        'a network on samples and spikes': (lambda **settings: nmi.mi(
            nmi.Continuous(SLOW_X, sample_rate=6), SPIKES[1], window_size=0.5, **settings), UNSCALED),
        'ksg': (_of_samples, KSG), 'ksg without gaussianize': (_of_samples, PLAIN_KSG),
        'gaussian': (_of_samples, GAUSSIAN), 'gaussian over time': (_over_time, GAUSSIAN),
        'a grid of ksg and gaussian': (_of_samples, dict(sweep_grid={'estimator': ['ksg', 'gaussian']}, **QUIET)),
        'a grid over the scaling': (_of_samples, dict(sweep_grid={'use_input_scaling': [True, False]}, **FAST)),
    }

    @pytest.mark.parametrize('case', CASES)
    @pytest.mark.parametrize('name, transforms', [
        (name, transforms) for name in VALUES
        for transforms in ({}, {'channel_transform': 'pca'}, {'time_transform': 'ar'})
        if name != 'warn_offset_above' or not transforms])      # each of the two transforms centres the channels
    def test_a_threshold_is_read_or_named(self, name, transforms, case, caplog):
        call, settings = self.CASES[case]
        said, named = [], []
        for value in self.VALUES[name]:
            caplog.clear()
            with caplog.at_level('INFO', logger='neural_mi'):
                warned = _said(lambda: call(preprocessing=nmi.Preprocessing(**{name: value}, **transforms), **settings))
            named.append(any(f'Preprocessing({name}=...)' in text for text in _unread(warned)))
            said.append(warned + [text for text in caplog.messages if text.startswith('Data check')])
        assert named[0] == named[1] != (said[0] != said[1])

    @pytest.mark.parametrize('call, settings, written, text', [
        (_of_samples, FAST, dict(warn_scale_factor_above=100),
         "Preprocessing(warn_scale_factor_above=...) (the encoders scale their inputs)"),
        (_of_samples, KSG, dict(warn_scale_factor_above=100),
         "Preprocessing(warn_scale_factor_above=...) (a call that trains a network only)"),
        (_of_samples, UNSCALED, dict(warn_scale_factor_above=100, channel_transform='std'),
         "Preprocessing(warn_scale_factor_above=...) (a call without Preprocessing(channel_transform=...) only)"),
        (_of_samples, KSG, dict(warn_heavy_tail_above=3, warn_constant_fraction_above=0.5),
         "Preprocessing(warn_heavy_tail_above=...) and Preprocessing(warn_constant_fraction_above=...) "
         "(Estimator('ksg') reads each column through its ranks)"),
        (_of_samples, GAUSSIAN, dict(warn_scale_spread_above=100),
         "Preprocessing(warn_scale_spread_above=...) (the value of Estimator('gaussian') does not depend on the scale "
         "of a channel)"),
        (_of_samples, GAUSSIAN, dict(warn_predictable_fraction_above=0.5),
         "Preprocessing(warn_predictable_fraction_above=...) (a rate quantity of a continuous signal only)"),
        (_over_time, GAUSSIAN, dict(warn_predictable_fraction_above=0.5, time_transform='ar'),
         "Preprocessing(warn_predictable_fraction_above=...) (a call without Preprocessing(time_transform=...) only)"),
        (_of_spikes, GAUSSIAN, dict(check_rows_at_once=100, check_first_rows=100),
         "Preprocessing(check_rows_at_once=...) (a continuous signal only)"),
    ])
    def test_the_warning_gives_the_reason(self, call, settings, written, text):
        said = _said(lambda: call(preprocessing=nmi.Preprocessing(**written), **settings))
        assert _unread(said) == [f"These settings have no effect in this call and are ignored: {text}."]


class TestTwoOtherThresholds:
    """The error amplification belongs to a quantity of several terms. The size of the first layer belongs to an
    encoder, and the concat critic builds none."""

    AMPLIFICATION = "Evaluation(warn_error_amplification_above=...) (a quantity of several terms only)"
    FIRST_LAYER = ("Model(warn_first_layer_parameters_above=...) (Model(critic='concat') scores the raw pair with one "
                   "MLP and builds no encoder)")

    @staticmethod
    def _model(critic):
        return {**FAST, 'model': nmi.Model(critic=critic, hidden_dim=8, warn_first_layer_parameters_above=10)}

    @pytest.mark.parametrize('call, named', [
        (lambda **k: nmi.mi(X, Y, **k), True),
        (lambda **k: nmi.mi(X, Y, sweep_grid={'hidden_dim': [8, 16]}, **{**k, 'model': None}), True),
        (lambda **k: nmi.conditional_mi(X, Y, given=X[::-1].copy(), **k), False),
        (lambda **k: nmi.transfer_entropy(source=X, target=Y, history_window=2, **k), False)])
    def test_the_error_amplification(self, call, named):
        said = _said(lambda: call(evaluation=nmi.Evaluation(warn_error_amplification_above=1e6), **FAST))
        assert [self.AMPLIFICATION in text for text in _unread(said)] == [True] * named

    def test_a_grid_over_the_error_amplification(self):
        """The quantity of one term refuses the grid. In the quantity of two terms each configuration has its own
        threshold and the estimate of the other configuration."""
        call = dict(sweep_grid={'warn_error_amplification_above': [1.0, 1e300]}, **{**FAST, 'training': None})
        with pytest.raises(ValueError, match="sweep_grid varies 'warn_error_amplification_above', but nothing in this "
                                             "call reads"):
            nmi.mi(X, Y, **call)
        call['training'] = nmi.Training(max_epochs=20)
        results = []
        said = _said(lambda: results.append(nmi.conditional_mi(X, X + 0.5 * Y, given=Y, **call)))
        assert sum('which reaches Evaluation(warn_error_amplification_above=1)' in text for text in said) == 1
        assert not any('warn_error_amplification_above=1e+300' in text for text in said)
        first, second = results[0].dataframe['estimate_mean']
        assert first == second > 0

    def test_the_size_of_the_first_layer(self):
        said = _said(lambda: nmi.mi(X, Y, **self._model('concat')))
        assert [self.FIRST_LAYER in text for text in _unread(said)] == [True]
        assert _unread(_said(lambda: nmi.mi(X, Y, **self._model('separable')))) == []
        grid = {'critic': ['concat', 'separable']}
        said = _said(lambda: nmi.mi(X, Y, sweep_grid=grid, **self._model(None)))
        assert not any('warn_first_layer_parameters_above' in text for text in _unread(said))
