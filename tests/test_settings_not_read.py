# tests/test_settings_not_read.py
"""A call warns about each setting that the caller wrote and that the call does not read.

A setting counts when the caller writes it, also at its default value. A group and a record hold only the settings that
the caller wrote, and the public function passes on which of its own settings the caller wrote. Each test below writes
one setting where the call does not read it, and the same setting where the call reads it.
"""
import random
import warnings
from dataclasses import fields

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi import validation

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
    every setting of the five groups. It calls the warning itself, so it trains nothing."""

    GROUPS = (nmi.Model, nmi.Training, nmi.Output, nmi.Evaluation, nmi.Split)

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
                        windowed=rng.random() < 0.5)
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
