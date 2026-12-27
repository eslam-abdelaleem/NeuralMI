# tests/test_permutation.py
"""Tests for permutation_test: one null per dataframe row, built the way the
observed value was built, with X moved in time and everything else left in place."""
import math
import warnings
from unittest.mock import patch

import numpy as np
import torch
import pytest

import neural_mi as nmi
from neural_mi.defaults import PERMUTATION_SETTINGS
from neural_mi import Model, Training, Rigorous
from tests.plan_factory import plan_of

_MODEL = Model(embedding_dim=4, hidden_dim=16, n_layers=1)
_TRAINING = Training(max_epochs=3, learning_rate=1e-3, batch_size=64, patience=2)

# The share of the recording within which a circular shift is too close to zero, at its default.
MIN_SHIFT = PERMUTATION_SETTINGS['min_shift_fraction']['default']

N = 500


def _quantity(name, x, y, w, **kwargs):
    """Conditional MI, interaction information or transfer entropy of x and y, with w where the quantity reads it."""
    if name == 'conditional':
        return nmi.conditional_mi(x, y, given=w, **kwargs)
    if name == 'interaction':
        return nmi.interaction_information(x, y, w, **kwargs)
    return nmi.transfer_entropy(source=x, target=y, history_window=2, **kwargs)


def _pair(mi=1.0):
    return nmi.generators.generate_correlated_gaussians(N, n_channels=2, mi=mi)[:2]


class TestPermutationTest:

    def test_permutation_adds_a_null_and_a_p_value(self):
        x, y = _pair()
        result = nmi.mi(x, y, model=_MODEL, training=_TRAINING, permutation=nmi.Permutation(n_permutations=3),
                        n_workers=1, show_progress=False)
        null = result.get('null_distribution')
        assert isinstance(null, list) and len(null) == 3
        assert all(isinstance(v, float) for v in null)
        p = result.get('p_value')
        assert 1 / 4 <= p <= 1.0

    def test_the_p_value_follows_its_definition(self):
        x, y = _pair()
        result = nmi.mi(x, y, model=_MODEL, training=_TRAINING, permutation=nmi.Permutation(n_permutations=3),
                        n_workers=1, show_progress=False)
        null = [v for v in result.get('null_distribution') if not math.isnan(v)]
        expected = (1 + sum(v >= result.estimate for v in null)) / (1 + len(null))
        assert result.get('p_value') == pytest.approx(expected)

    def test_permutation_false_leaves_details_clean(self):
        x, y = _pair()
        result = nmi.mi(x, y, model=_MODEL, training=_TRAINING, n_workers=1, show_progress=False)
        assert 'null_distribution' not in result.details[0]
        assert 'p_value' not in result.dataframe.columns

    def test_every_configuration_gets_its_own_null(self):
        x, y = _pair(0.5)
        with pytest.warns(UserWarning, match="with all 2 configurations of sweep_grid"):
            result = nmi.mi(x, y, model=_MODEL, training=_TRAINING, sweep_grid={'embedding_dim': [4, 8]},
                            permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False)
        for cid in (0, 1):
            assert len(result.details[cid]['null_distribution']) == 2
        assert result.dataframe['p_value'].notna().all()

    def test_every_lag_gets_its_own_null(self):
        x, y = _pair(0.5)
        result = nmi.mi(x, y, lag=range(-1, 2), model=_MODEL, training=_TRAINING,
                        permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False)
        # Each lag is a configuration with a null of its own.
        assert result.dataframe['lag'].tolist() == [-1, 0, 1]
        assert all(len(result.details[c]['null_distribution']) == 2 for c in range(3))
        assert len(result.dataframe['p_value']) == 3

    def test_the_null_is_in_the_units_of_the_call(self):
        """The null is compared with estimate_mean, so both carry the caller's units."""
        x, y = _pair()
        kw = dict(model=_MODEL, training=_TRAINING,
                  permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False, seed=0)
        bits = nmi.mi(x, y, output=nmi.Output(units='bits'), **kw)
        nats = nmi.mi(x, y, output=nmi.Output(units='nats'), **kw)
        assert bits.estimate == pytest.approx(nats.estimate / math.log(2))
        assert bits.get('null_distribution') == pytest.approx(
            [v / math.log(2) for v in nats.get('null_distribution')])

    def test_raw_null_is_kept_beside_the_reported_one(self):
        x, y = _pair(0.5)
        result = nmi.mi(x, y, model=_MODEL, training=_TRAINING, permutation=nmi.Permutation(n_permutations=2),
                        n_workers=1, show_progress=False)
        raw = result.get('null_distribution_raw')
        assert len(raw) == 2 and all(isinstance(v, float) for v in raw)

    def test_the_conditional_transfer_entropy_null_keeps_w(self):
        """Every trial of TE(X->Y|W) conditions on W, as the observed value does."""
        rng = np.random.default_rng(0)
        x, y, w = (rng.standard_normal((400, 1)).astype(np.float32) for _ in range(3))
        import neural_mi.engine as engine
        seen = []
        original = engine.produce

        def spy(analysis, values, *args, **kwargs):
            seen.extend('w' in plan.streams for plan, *_ in values)
            return original(analysis, values, *args, **kwargs)

        # The engine hands its producer to the trials, so the observed call and each trial reach it.
        with patch.object(engine, 'produce', side_effect=spy):
            nmi.conditional_transfer_entropy(source=x, target=y, given=w, history_window=2, model=_MODEL,
                                             training=_TRAINING, permutation=nmi.Permutation(n_permutations=2),
                                             n_workers=1, show_progress=False)
        # Each trial moves X in the plan of X, W and Y, which keeps W.
        assert len(seen) == 3 and all(seen)


class TestNPermutationsDefault:

    def test_the_minimum_shift_must_stay_below_half(self):
        x, y = _pair()
        with pytest.raises(ValueError, match=r'Permutation\(min_shift_fraction=...\) must be a number of at least 0.0 and '
                                             r'below 0.5. It is 0.5. A circular shift is drawn between that share of the '
                                             r'recording and one minus it.'):
            nmi.mi(x, y, model=_MODEL, training=_TRAINING, permutation=nmi.Permutation(min_shift_fraction=0.5),
                   show_progress=False)

    def test_the_defaults_are_25_permutations_and_a_warning_below_20(self):
        """From 20 permutations on, the smallest p-value that the test can
        report, 1/(n_permutations + 1), lies below 0.05."""
        assert PERMUTATION_SETTINGS['n_permutations']['default'] == 25
        assert PERMUTATION_SETTINGS['warn_permutations_below']['default'] == 20
        assert nmi.Permutation().settings() == {}

    def test_a_small_n_permutations_says_what_it_can_resolve_and_costs(self):
        x, y = _pair()
        with pytest.warns(UserWarning) as caught:
            nmi.mi(x, y, model=_MODEL, training=_TRAINING, permutation=nmi.Permutation(n_permutations=2),
                   n_workers=1, show_progress=False)
        text = ' '.join(str(w.message) for w in caught)
        assert "n_permutations=2" in text
        assert "1/3" in text
        assert "Permutation(warn_permutations_below=20)" in text
        assert "2 times the call itself" in text

    @pytest.mark.parametrize('n_permutations, settings, warned', [
        (25, {}, False),                           # the defaults
        (5, {'warn_permutations_below': 5}, False),
        (5, {'warn_permutations_below': 6}, True),
    ])
    def test_the_resolution_warning_follows_warn_permutations_below(self, n_permutations, settings, warned):
        """The message is given before any trial runs, so the trials are skipped here."""
        x, y = _pair()
        with patch('neural_mi.analysis.permutation.permutation_nulls', return_value=[]):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                nmi.mi(x, y, model=_MODEL, training=_TRAINING,
                       permutation=nmi.Permutation(n_permutations=n_permutations, **settings), n_workers=1,
                       show_progress=False)
        assert bool([w for w in caught if "warn_permutations_below=" in str(w.message)]) == warned

    @pytest.mark.parametrize('value, error', [(0, ValueError), (2.5, TypeError), (True, TypeError)])
    def test_warn_permutations_below_must_be_a_positive_integer(self, value, error):
        x, y = _pair()
        with pytest.raises(error, match=r'Permutation\(warn_permutations_below=...\) must be a whole number of at least 1'):
            nmi.mi(x, y, model=_MODEL, training=_TRAINING,
                   permutation=nmi.Permutation(warn_permutations_below=value), show_progress=False)

    @pytest.mark.parametrize('value, error', [(0, ValueError), (-1, ValueError), (2.5, TypeError)])
    def test_n_permutations_must_be_a_positive_integer(self, value, error):
        x, y = _pair()
        with pytest.raises(error, match=r'Permutation\(n_permutations=...\) must be a whole number of at least 1'):
            nmi.mi(x, y, model=_MODEL, training=_TRAINING, permutation=nmi.Permutation(n_permutations=value),
                   show_progress=False)

    def test_the_correction_runs_with_a_permutation_test(self):
        """A permutation test of a corrected estimate costs a ladder for every trial. The call runs it, and
        every trial extrapolates its own ladder."""
        x, y = _pair()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(x, y, model=_MODEL, training=_TRAINING, permutation=nmi.Permutation(n_permutations=2),
                            rigorous=Rigorous(n_chunks=range(1, 3), min_fit_points=2), n_workers=1,
                            show_progress=False)
        assert 'p_value' in result.dataframe.columns

    @pytest.mark.parametrize("quantity", ['conditional', 'interaction', 'transfer'])
    def test_rigorous_difference_quantities_run_a_permutation_test(self, quantity):
        rng = np.random.default_rng(0)
        x, y, w = (rng.standard_normal((300, 1)).astype(np.float32) for _ in range(3))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = _quantity(quantity, x, y, w, model=_MODEL, training=_TRAINING,
                               permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False,
                               rigorous=Rigorous(n_chunks=range(1, 3), min_fit_points=2))
        assert 'p_value' in result.dataframe.columns


class TestPermutationTestProgressBar:
    """show_progress covers the permutation trials' own progress bar."""

    @pytest.mark.parametrize("show", [False, True])
    def test_show_progress_reaches_the_permutation_bar(self, show):
        from neural_mi.analysis import runner
        x, y = _pair()
        with patch.object(runner, 'tqdm', wraps=runner.tqdm) as mock_tqdm:
            nmi.mi(x, y, model=_MODEL, training=_TRAINING, permutation=nmi.Permutation(n_permutations=2),
                   n_workers=1, show_progress=show)
        calls = [c for c in mock_tqdm.call_args_list if c.kwargs.get('desc') == 'Permutation test']
        assert calls
        assert all(c.kwargs.get('disable') is (not show) for c in calls)


class TestPairwisePermutation:

    _MODEL_P = Model(embedding_dim=4, hidden_dim=8, n_layers=1)
    _TRAINING_P = Training(max_epochs=2, learning_rate=1e-3, batch_size=64, patience=2)

    def test_cross_pairwise_gets_a_null_per_pair(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((N, 3)).astype('float32')
        y = rng.standard_normal((N, 2)).astype('float32')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = nmi.mi(x, y, pairwise=True, model=self._MODEL_P, training=self._TRAINING_P,
                         permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False)
        null = res.details[0]['null_distribution']
        assert sorted(null) == [(i, j) for i in range(3) for j in range(2)]
        assert all(len(v) == 2 and not all(np.isnan(v)) for v in null.values())
        assert res.dataframe['p_value'].notna().all()
        cost = [w for w in caught if "reruns the whole call" in str(w.message)]
        assert len(cost) == 1

    def test_self_pairwise_permutation_test_is_refused(self):
        """Without Y every pair is two channels of X, which a shift moves together: no null to compute,
        so the request is refused before any work, as every request that an analysis cannot serve."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((N, 3)).astype('float32')
        with pytest.raises(ValueError, match="permutation=True needs a second signal, because the null moves `x` against it"):
            nmi.mi(x, pairwise=True, model=self._MODEL_P, training=self._TRAINING_P,
                   permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False)


class TestConditionalInteractionRawDeferredPermutation:
    """The trials of a conditioning variable that is windowed together with X
    (mixed types under use_random_window_offset, or spike+spike) run the same deferred
    route as the observed call."""

    _MODEL_P = Model(embedding_dim=4, hidden_dim=8, n_layers=1)
    _TRAINING_P = Training(max_epochs=2, learning_rate=1e-3, batch_size=32, patience=2)

    @staticmethod
    def _mixed():
        rng = np.random.default_rng(0)
        T = 3000
        x = rng.standard_normal((T, 1)).astype('float32')
        w = rng.integers(0, 4, size=(T, 1)).astype('int64')
        y = rng.standard_normal((T, 1)).astype('float32')
        return nmi.Continuous(x), nmi.Continuous(y), nmi.Categorical(w)

    @pytest.mark.parametrize("quantity", ['conditional', 'interaction'])
    def test_mixed_kinds_with_a_random_window_offset_are_not_all_nan(self, quantity):
        x, y, w = self._mixed()
        res = _quantity(quantity, x, y, w, window_size=20, step_size=20, model=self._MODEL_P,
                        training=Training(max_epochs=2, patience=1, use_random_window_offset=True, batch_size=32),
                        permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False)
        null = res.get('null_distribution')
        assert len(null) == 2
        assert not all(np.isnan(v) for v in null)

    def test_conditional_spike_conditioning_not_all_nan(self):
        x_spikes, y_spikes, _ = nmi.generators.generate_spike_pair(
            n_channels=5, n_windows=800, window_size=0.05, seed=0)
        w_spikes, _, _ = nmi.generators.generate_spike_pair(
            n_channels=4, n_windows=800, window_size=0.05, seed=0)
        res = nmi.conditional_mi(nmi.Spikes(x_spikes), nmi.Spikes(y_spikes), given=nmi.Spikes(w_spikes), window_size=0.05, model=self._MODEL_P, training=self._TRAINING_P, permutation=nmi.Permutation(n_permutations=2), n_workers=1, show_progress=False)
        null = res.get('null_distribution')
        assert len(null) == 2
        assert not all(np.isnan(v) for v in null)


class TestSpikePermutationShuffle:
    """A spike population is moved in time. Reordering its list would only
    relabel neurons and leave every train, and so its alignment, intact."""

    def _make_population(self, n_neurons=4, duration=10.0, seed=0):
        rng = np.random.default_rng(seed)
        return [np.sort(rng.uniform(0, duration, size=rng.integers(5, 15)))
                for _ in range(n_neurons)]

    def test_circular_shift_preserves_spike_counts_and_bounds(self):
        from neural_mi.analysis.permutation import _circular_shift_spike_population
        from neural_mi.data.processors.spikes import spike_population_extent
        y_data = self._make_population()
        t_start, t_end = spike_population_extent(y_data)
        for seed in range(30):
            np.random.seed(seed)
            y_perm = _circular_shift_spike_population(y_data, t_start, t_end, MIN_SHIFT)
            for orig, new in zip(y_data, y_perm):
                assert len(orig) == len(new)
                assert np.all(new >= t_start - 1e-9) and np.all(new <= t_end + 1e-9)
                assert np.all(np.diff(new) >= 0), "spike times must stay sorted"

    def test_circular_shift_is_not_identity(self):
        from neural_mi.analysis.permutation import _circular_shift_spike_population
        from neural_mi.data.processors.spikes import spike_population_extent
        y_data = self._make_population()
        t_start, t_end = spike_population_extent(y_data)
        np.random.seed(1)
        y_perm = _circular_shift_spike_population(y_data, t_start, t_end, MIN_SHIFT)
        assert any(not np.allclose(orig, new) for orig, new in zip(y_data, y_perm))

    def test_block_shuffle_preserves_spike_counts_and_bounds(self):
        """A spike exactly at t_end is kept."""
        from neural_mi.analysis.permutation import _block_shuffle_spike_population
        from neural_mi.data.processors.spikes import spike_population_extent
        y_data = self._make_population()
        t_start, t_end = spike_population_extent(y_data)
        y_data = [np.append(st, t_end) for st in y_data]
        for seed in range(30):
            np.random.seed(seed)
            y_perm = _block_shuffle_spike_population(y_data, t_start, t_end, block_size=2.0)
            for orig, new in zip(y_data, y_perm):
                assert len(orig) == len(new), "a spike at t_end must not be dropped"
                assert np.all(new >= t_start - 1e-9) and np.all(new <= t_end + 1e-9)
                assert np.all(np.diff(new) >= 0)

    def test_spike_population_extent_uses_n_seconds_when_set(self):
        from neural_mi.data.processors.spikes import spike_population_extent
        y_data = [np.array([1.0, 2.0]), np.array([3.0])]
        t_start, t_end = spike_population_extent(y_data, 100.0)
        assert (t_start, t_end) == (1.0, 100.0)

    def test_spike_population_extent_infers_from_spikes_without_n_seconds(self):
        from neural_mi.data.processors.spikes import spike_population_extent
        y_data = [np.array([1.0, 2.0]), np.array([3.0, 4.5])]
        assert spike_population_extent(y_data) == (1.0, 4.5)

    def test_the_extent_of_trains_in_any_order_is_the_extent_of_the_sorted_trains(self):
        """The extent runs from the earliest spike to the latest one, whatever the order of the times of a train."""
        from neural_mi.data.processors.spikes import spike_population_extent
        trains = self._make_population()
        mixer = np.random.default_rng(1)
        for other in ([mixer.permutation(train) for train in trains], [train[::-1] for train in trains]):
            assert spike_population_extent(other) == spike_population_extent(trains)
            assert spike_population_extent(other, 100.0) == spike_population_extent(trains, 100.0)

    @pytest.mark.parametrize('method', ['circular', 'block'])
    @pytest.mark.parametrize('settings', [{}, {'bin_size': 0.25}], ids=['spike times', 'binned spikes'])
    def test_trains_in_any_order_get_the_null_of_the_sorted_trains(self, method, settings):
        """A trial moves the spikes of X inside the extent of the population. Trains whose times a caller gives in
        another order than time have the extent of the sorted trains, so they get the same null and the same p-value.
        A trial moves X, so the null is no copy of the estimate. The test asserts nothing on which of the two is
        larger, because the KSG estimate of these few rows differs between machines in the third decimal."""
        base = np.sort(np.random.default_rng(0).uniform(0, 100, 150))
        x, y = ([np.sort(base + np.random.default_rng(seed).normal(0, 0.05, 150)) for _ in range(4)]
                for seed in (1, 2))
        mixer = np.random.default_rng(5)

        def tested(x, y):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                result = nmi.mi(nmi.Spikes(x, **settings), nmi.Spikes(y, **settings), window_size=1.0,
                                permutation=nmi.Permutation(n_permutations=4, shuffle_method=method),
                                estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
            null = [float(value) for value in np.ravel(result.get('null_distribution'))]
            return result.estimate, null, float(result.dataframe['p_value'].iloc[0])

        estimate, null, p_value = tested(x, y)
        assert len(null) == 4 and null != [estimate] * len(null)
        assert tested([mixer.permutation(train) for train in x], [mixer.permutation(train) for train in y]) == (
            estimate, null, p_value)
        assert tested([train[::-1].copy() for train in x], [train[::-1].copy() for train in y]) == (
            estimate, null, p_value)

    def test_an_unknown_shuffle_method_raises(self):
        x, y = np.random.randn(200, 1).astype('float32'), np.random.randn(200, 1).astype('float32')
        with pytest.raises(ValueError, match="shuffle_method"):
            nmi.mi(x, y, model=_MODEL, training=_TRAINING,
                   permutation=nmi.Permutation(n_permutations=2, shuffle_method='jitter'), show_progress=False)

    @pytest.mark.slow
    def test_circular_null_sits_below_a_real_estimate(self):
        """For correlated spike populations, the circular-shift null sits below
        the real estimate, as a null for a broken dependency should."""
        x_spikes, y_spikes, _ = nmi.generators.generate_spike_pair(
            n_channels=5, n_windows=800, window_size=0.05, seed=0)
        # padding_value is pinned: the test needs a real estimate for the null
        # to sit below, and the signal that survives the spike representation
        # depends on the padding sentinel.
        r = nmi.mi(nmi.Spikes(x_spikes, padding_value=-1.0), nmi.Spikes(y_spikes, padding_value=-1.0), window_size=0.05, model=Model(embedding_dim=8, hidden_dim=16, n_layers=1), training=Training(max_epochs=15, patience=5, batch_size=32), permutation=nmi.Permutation(n_permutations=5, shuffle_method='circular'), n_workers=1, show_progress=False, seed=0)
        null_mean = np.nanmean(r.get('null_distribution'))
        assert null_mean < r.estimate - 0.02, (null_mean, r.estimate)

    def test_block_shuffle_end_to_end(self):
        x_spikes, y_spikes, _ = nmi.generators.generate_spike_pair(
            n_channels=5, n_windows=800, window_size=0.05, seed=0)
        r = nmi.mi(nmi.Spikes(x_spikes), nmi.Spikes(y_spikes), window_size=0.05, model=Model(embedding_dim=8, hidden_dim=16, n_layers=1), training=Training(max_epochs=2, patience=1), permutation=nmi.Permutation(n_permutations=2, shuffle_method='block'), n_workers=1, show_progress=False, seed=0)
        null = r.get('null_distribution')
        assert len(null) == 2
        assert not all(np.isnan(v) for v in null)


class TestAnalysesWithoutANullDistribution:
    """An analysis that cannot build a null refuses the request before any work."""

    @staticmethod
    def _x():
        return np.random.default_rng(0).standard_normal((300, 4)).astype(np.float32)

    @pytest.mark.parametrize("with_y", [False, True])
    def test_dimensionality_takes_no_permutation(self, with_y):
        """Its curve has no null distribution (analysis/analyses.py, ANALYSES), so the function does not list the
        argument. The rule on a misplaced name gives that reason and says where the argument belongs."""
        y = (self._x(),) if with_y else ()
        with pytest.raises(TypeError, match=r"dimensionality\(\) takes no `permutation`, because its curve has no null "
                                            r"distribution\. It is an argument of every function but dimensionality\(\) "
                                            r"and coding_precision\(\), as in mi\(\.\.\., permutation=\.\.\.\)\."):
            nmi.dimensionality(self._x(), *y, n_restarts=1, reference_dim=2, embedding_dims=[1],
                               permutation=nmi.Permutation(n_permutations=3), show_progress=False)

    def test_coding_precision_takes_no_permutation(self):
        with pytest.raises(TypeError) as exc:
            nmi.coding_precision(self._x(), self._x(), corruption_levels=[0.1],
                                 permutation=nmi.Permutation(n_permutations=3), show_progress=False)
        assert str(exc.value) == ("coding_precision() takes no `permutation`, because its curve has no null "
                                  "distribution. It is an argument of every function but dimensionality() and "
                                  "coding_precision(), as in mi(..., permutation=...).")


class TestTheNullMovesX:
    """A trial moves X, the source, and leaves Y and W as they are, so every
    relation that does not involve X survives into the null."""

    def test_a_trial_moves_x_and_keeps_y_and_w(self):
        from neural_mi.analysis import permutation
        rng = np.random.default_rng(0)
        x, y, w = (torch.as_tensor(rng.standard_normal((200, 2, 1)), dtype=torch.float32)
                   for _ in range(3))
        seen = {}

        def fake_produce(analysis, values, *args, **kwargs):
            [(plan, *_)] = values
            seen.update({name: stream.data for name, stream in plan.streams.items()})
            return [{'rows': [{'config_id': 0, 'repeat_id': 0, 'estimate': 0.0, 'train_mi_raw': 0.0}],
                     'details': {}, 'axis_keys': []}]

        permutation._trial((fake_produce, 'estimate', plan_of(x, y, w=w), {}, None, {}, True, 1, 'circular',
                            MIN_SHIFT))
        assert not torch.equal(seen['x'], x)
        assert torch.equal(seen['y'], y) and torch.equal(seen['w'], w)

    @pytest.mark.parametrize("n", [20, 100, 1001])
    def test_a_circular_shift_rolls_rows_by_an_offset_away_from_zero(self, n):
        from neural_mi.analysis.permutation import shift_x
        x = torch.arange(n, dtype=torch.float32)[:, None, None]
        for seed in range(40):
            np.random.seed(seed)
            shifted = shift_x(plan_of(x, x), {}, 'circular', min_shift_fraction=MIN_SHIFT).streams['x'].data
            offset = int(shifted[0, 0, 0].item())       # row 0 now holds row (n - k) % n
            k = (n - offset) % n
            assert MIN_SHIFT * n <= k <= (1 - MIN_SHIFT) * n, (n, k)
            assert torch.equal(torch.roll(x, k, 0), shifted)

    def test_the_minimum_shift_is_a_setting(self):
        from neural_mi.analysis.permutation import shift_x
        n = 100
        x = torch.arange(n, dtype=torch.float32)[:, None, None]
        for seed in range(40):
            np.random.seed(seed)
            shifted = shift_x(plan_of(x, x), {}, 'circular', min_shift_fraction=0.3).streams['x'].data
            offset = int(shifted[0, 0, 0].item())
            assert 0.3 * n <= (n - offset) % n <= 0.7 * n

    def test_a_raw_series_rolls_its_samples(self):
        from neural_mi.analysis.permutation import shift_x
        x = np.arange(50, dtype=float)[:, None]
        np.random.seed(0)
        shifted = shift_x(plan_of(x, x), {}, 'circular', min_shift_fraction=MIN_SHIFT).streams['x'].data
        assert sorted(shifted[:, 0]) == sorted(x[:, 0])
        assert np.all(np.diff(np.concatenate([shifted[:, 0], shifted[:1, 0]])) % 50 == 1)

    def test_a_spike_shift_stays_away_from_zero(self):
        from neural_mi.analysis.permutation import _circular_shift_spike_population
        from neural_mi.data.processors.spikes import spike_population_extent
        spikes = [np.array([0.0, 100.0]), np.array([50.0])]
        t_start, t_end = spike_population_extent(spikes)
        for seed in range(40):
            np.random.seed(seed)
            moved = _circular_shift_spike_population(spikes, t_start, t_end, MIN_SHIFT)[1][0]
            delta = (moved - 50.0) % 100.0
            assert 100.0 * MIN_SHIFT <= delta <= 100.0 * (1 - MIN_SHIFT)

    def test_a_block_shuffle_keeps_whole_windows_of_a_raw_series(self):
        from collections import OrderedDict
        from neural_mi.analysis.permutation import shift_x
        from neural_mi.data.plan import RowPlan, resolve_stream
        x = np.arange(40, dtype=float)[:, None]
        np.random.seed(3)
        # A raw series that its processor windows later is a stream of a plan, with its window in its record.
        record = resolve_stream(x, None, 'continuous', {'window_size': 5})
        plan = RowPlan(OrderedDict(x=record, y=record))
        shuffled = shift_x(plan, {}, 'block', min_shift_fraction=MIN_SHIFT).streams['x'].data[:, 0]
        blocks = shuffled.reshape(8, 5)
        assert all(np.all(np.diff(b) == 1) and b[0] % 5 == 0 for b in blocks)
        assert not np.array_equal(shuffled, x[:, 0])

    def test_a_block_shuffle_of_windowed_rows_reorders_the_windows(self):
        from neural_mi.analysis.permutation import shift_x
        x = torch.arange(30, dtype=torch.float32).reshape(10, 1, 3)
        np.random.seed(1)
        shuffled = shift_x(plan_of(x, x), {}, 'block', min_shift_fraction=MIN_SHIFT).streams['x'].data
        assert sorted(shuffled[:, 0, 0].tolist()) == sorted(x[:, 0, 0].tolist())
        assert torch.equal(shuffled[:, 0, 1] - shuffled[:, 0, 0], torch.ones(10))


def test_a_trial_raises_no_warnings_of_its_own():
    """A trial trains on data whose dependence was destroyed on purpose, so what
    its networks warn about (a value near or below zero, nothing learned) is the
    null working. None of it reaches the caller."""
    import warnings
    from neural_mi.analysis import permutation
    x = torch.as_tensor(np.random.default_rng(0).standard_normal((200, 2, 1)), dtype=torch.float32)

    def noisy_produce(*args, **kwargs):
        warnings.warn("TE(X→Y) estimate is negative (-0.0006 bits).", UserWarning)
        warnings.warn("Training completed all 8 epoch(s) without early stopping", UserWarning)
        return [{'rows': [{'config_id': 0, 'repeat_id': 0, 'estimate': 0.0, 'train_mi_raw': -0.01}],
                 'details': {}, 'axis_keys': []}]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        values = permutation._trial((noisy_produce, 'estimate', plan_of(x, x), {}, None, {}, True, 1, 'circular',
                                     MIN_SHIFT))
    assert caught == []
    assert values == {(0,): (0.0, -0.01)}


def test_a_trial_says_nothing_about_a_repeat_of_its_own_that_produced_nothing():
    """The summary of the repeats of a trial warns about a repeat that produced nothing and names columns of the
    result. Such a repeat of a trial is the null working, so the warning stays inside the trial. The value of the
    trial is the summary of its repeats."""
    import warnings
    from neural_mi.analysis import permutation
    x = torch.as_tensor(np.random.default_rng(0).standard_normal((200, 2, 1)), dtype=torch.float32)

    def two_repeats(*args, **kwargs):
        return [{'rows': [{'config_id': 0, 'repeat_id': 0, 'estimate': 0.0, 'train_mi_raw': -0.02},
                          {'config_id': 0, 'repeat_id': 1, 'estimate': 0.4, 'train_mi_raw': 0.38}],
                 'details': {}, 'axis_keys': []}]

    with pytest.warns(UserWarning, match='1 of 2 repeats produced nothing'):
        summary = permutation.row_values(two_repeats()[0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        values = permutation._trial((two_repeats, 'estimate', plan_of(x, x), {}, None, {}, True, 1, 'circular',
                                     MIN_SHIFT))
    assert caught == []
    assert values == summary


def test_a_trial_whose_network_fails_to_train_is_left_out_with_a_warning(monkeypatch):
    """A trial's networks train with their warnings off. A trial whose network fails to train gives NaN, the
    p_value leaves it out, and the call says how many trials gave no value."""
    from neural_mi.exceptions import TrainingError
    from neural_mi.training.trainer import Trainer
    real, calls = Trainer.train, []

    def train(self, dataset, settings):
        calls.append(1)
        if len(calls) == 2:
            # The first call trains the observed network, the second the network of the first trial.
            raise TrainingError("Training aborted: the test stops this network.")
        return real(self, dataset, settings)

    monkeypatch.setattr(Trainer, 'train', train)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.mi(x, x + 0.5 * rng.standard_normal((300, 2)), permutation=nmi.Permutation(n_permutations=3),
                        model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                        training=nmi.Training(max_epochs=1, batch_size=64), n_workers=1, show_progress=False, seed=0)
    assert any('Permutation test: 1 of the 3 trials gave no value' in str(w.message) for w in caught)
    assert sum(math.isnan(v) for v in result.details[0]['null_distribution']) == 1


def _refuses(*args, **kwargs):
    """A producer that stops. A worker process imports it from this file."""
    raise ValueError("the test stops this trial")


@pytest.mark.parametrize('n_workers', [1, 2])
def test_trials_that_all_fail_name_the_warning_that_gives_the_reason(n_workers):
    """No trial leaves a value, so the test is inconclusive. The message names the warning of a trial, and that
    warning gives the reason of the first failure, also when the trials run in worker processes."""
    from neural_mi.analysis import permutation
    x = torch.as_tensor(np.random.default_rng(0).standard_normal((200, 2, 1)), dtype=torch.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        [trials] = permutation.permutation_nulls(
            _refuses, 'estimate', [(plan_of(x, x), {'seed': 0, 'show_progress': False}, None, {})], to_bits=True,
            n_permutations=3, n_workers=n_workers, shuffle_method='circular', min_shift_fraction=MIN_SHIFT)
    messages = [str(w.message) for w in caught]
    assert trials == [None] * 3
    assert 'Permutation trial failed: the test stops this trial' in messages
    assert any("The warning 'Permutation trial failed' gives the reason of the first one." in m for m in messages)


class TestACircularShiftWithoutRoomStopsTheCall:
    """A circular shift is drawn between the share min_shift_fraction of the samples of X and one minus it. When no
    whole number of samples lies in that range, every trial would run the observed call again, so the call stops
    before any work and gives the reason."""

    @staticmethod
    def _data():
        rng = np.random.default_rng(8)
        x = rng.standard_normal((101, 1))
        return x, x + 0.5 * rng.standard_normal((101, 1))

    def test_a_share_that_leaves_no_whole_shift_stops_the_call_with_the_reason(self):
        x, y = self._data()
        with pytest.raises(ValueError, match=r"Permutation\(min_shift_fraction=0\.499\) leaves no circular shift of "
                                             r"the 101 samples of `x`.*from 51 to 50 samples"):
            nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=21, min_shift_fraction=0.499),
                   estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False, verbose=False)

    def test_a_share_with_room_runs(self):
        x, y = self._data()
        result = nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=21, min_shift_fraction=0.45),
                        estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False, verbose=False)
        assert result.get('p_value') == pytest.approx(1 / 22)


class TestThePairsOfOneRecording:
    """The pairs of the channels of one recording move together under a permutation, so they leave no null. Every
    function of pairs stops such a call, with a text that names what the null would move."""

    @staticmethod
    def _recording():
        z = np.random.default_rng(0).normal(size=(400, 3))
        z[1:, 1] += 0.9 * z[:-1, 0]
        return z

    def test_transfer_entropy_stops_as_mi_does(self):
        test = nmi.Permutation(n_permutations=3, warn_permutations_below=1)
        with pytest.raises(ValueError, match=r"permutation=True needs a second signal, because the null moves the "
                                             r"source against the target\. The pairs of the channels of one "
                                             r"recording move together and leave no null to compute\."):
            nmi.transfer_entropy(self._recording(), history_window=1, pairwise=[(0, 1)], permutation=test,
                                 estimator=nmi.Estimator('ksg'), show_progress=False)
        with pytest.raises(ValueError, match=r"because the null moves `x` against it"):
            nmi.mi(self._recording(), pairwise=[(0, 1)], permutation=test, estimator=nmi.Estimator('ksg'),
                   show_progress=False)

    def test_two_signals_and_one_series_keep_their_null(self):
        test = nmi.Permutation(n_permutations=3, warn_permutations_below=1)
        z = self._recording()
        two = nmi.transfer_entropy(source=z[:, :1], target=z[:, 1:2], history_window=1, permutation=test,
                                   estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
        one = nmi.active_information_storage(z[:, :1], history_window=1, permutation=test,
                                             estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
        assert 'p_value' in two.dataframe and 'p_value' in one.dataframe


class TestRowsGivenAsAList:
    """Rows that a caller gives as a list are rows, as the plan of the call reads them. The permutation test moves them
    along their first axis, as it moves the same rows given as an array, and never reads them as spike trains."""

    @pytest.mark.parametrize('method', ['circular', 'block'])
    def test_a_list_of_rows_gives_the_null_of_the_array(self, method):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((300, 2))
        y = x + 0.5 * rng.standard_normal((300, 2))
        nulls = []
        for data in (x, x.tolist()):
            result = nmi.mi(data, y, permutation=nmi.Permutation(n_permutations=19, shuffle_method=method),
                            estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
            nulls.append(np.asarray(result.details[0]['null_distribution'], dtype=float))
        np.testing.assert_allclose(nulls[1], nulls[0])


class TestThePairsOfAQuantityOverTime:
    """The pairs of two signals of a quantity over time build the rows of each pair from its two channels. A trial
    moves the rows of X that the pair built, as it moves them for the call of the two channels as two signals. The
    null of a pair is therefore the null of that call, and no trial reads a row of the grid without a sample."""

    CLOCKS = {'one clock': np.arange(600.0),
              'a pause': np.concatenate([np.arange(0.0, 300.0), np.arange(700.0, 1000.0)])}
    CASES = {'no lag': {}, 'a lag': {'lag': 2}, 'a stride': {'stride': 2}, 'a third signal': {'given': True},
             'ksg': {'estimator': nmi.Estimator('ksg', exclusion_window=0)}}

    @classmethod
    def _signals(cls, clock, seed=3):
        """Two recordings of two channels on one clock or with one pause of 401 sample periods. Channel 1 of the
        second follows channel 0 of the first by one sample. Returns the two recordings, the two channels of the
        pair (0, 1) as two signals and a third signal."""
        t = cls.CLOCKS[clock]
        rng = np.random.default_rng(seed)
        first, second = rng.normal(size=(len(t), 2)), rng.normal(size=(len(t), 2))
        for i in range(1, len(t)):
            first[i] += 0.5 * first[i - 1]
        second[1:, 1] += 0.8 * first[:-1, 0]
        third = np.random.default_rng(seed + 2).normal(size=(len(t), 1))

        def record(values):
            return nmi.Continuous(values, timestamps=t)
        return record(first), record(second), record(first[:, [0]]), record(second[:, [1]]), record(third)

    @staticmethod
    def _run(extra, **signals):
        """The call of ``signals`` with the settings of a case: ``transfer_entropy``, or
        ``conditional_transfer_entropy`` when the case has a third signal."""
        settings = {**dict(history_window=3, estimator=nmi.Estimator('gaussian'), seed=1, show_progress=False), **extra}
        function = nmi.conditional_transfer_entropy if 'given' in settings else nmi.transfer_entropy
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return function(**signals, **settings)

    @staticmethod
    def _null(result, pair=None):
        """The p-value, the values of the trials and their measured values, of one pair or of a call without pairs."""
        entry = result.details[0]
        trials, measured = entry['null_distribution'], entry['null_distribution_raw']
        if pair is not None:
            trials, measured = trials[pair], measured[pair]
        return float(result.dataframe['p_value'].iloc[0]), np.asarray(trials, float), np.asarray(measured, float)

    @pytest.mark.parametrize('case', list(CASES))
    @pytest.mark.parametrize('method', ['circular', 'block'])
    @pytest.mark.parametrize('clock', list(CLOCKS))
    def test_the_null_of_a_pair_is_the_null_of_its_two_channels(self, clock, method, case):
        """A pair returns the p-value and the value of every trial that the call of its two channels returns, on one
        clock and with a pause, for both shuffles. Every trial has a value."""
        x, y, a, b, w = self._signals(clock)
        extra = {**self.CASES[case], 'permutation': nmi.Permutation(n_permutations=4, shuffle_method=method)}
        if extra.get('given'):
            extra['given'] = w
        of_pair = self._null(self._run(extra, source=x, target=y, pairwise=[(0, 1)]), (0, 1))
        of_two = self._null(self._run(extra, source=a, target=b))
        assert np.isfinite(of_pair[1]).all() and len(of_pair[1]) == 4
        assert of_pair[0] == of_two[0]
        np.testing.assert_allclose(of_pair[1], of_two[1], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(of_pair[2], of_two[2], rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize('method', ['circular', 'block'])
    @pytest.mark.parametrize('clock', list(CLOCKS))
    def test_a_trial_of_a_pair_reads_the_rows_of_the_observed_value(self, monkeypatch, clock, method):
        """A trial moves the rows of X of a pair along their first axis. Its rows of X are the rows of X of the
        observed value in another order, its rows of the target are the rows of the observed value in their order,
        and none of its rows has a value that is no number."""
        from neural_mi.analysis import pairwise
        built = []
        original = pairwise._plan_of_a_pair

        def keep(series, pair, cross, kind, params, ctx):
            out = original(series, pair, cross, kind, params, ctx)
            built.append({name: np.asarray(rows) for name, rows in out[0].rows()['windows'].items()})
            return out

        monkeypatch.setattr(pairwise, '_plan_of_a_pair', keep)
        x, y, *_ = self._signals(clock)
        self._run({'permutation': nmi.Permutation(n_permutations=3, shuffle_method=method)},
                  source=x, target=y, pairwise=[(0, 1)])
        # The call builds the rows of the pair for its messages and for the observed value, then once in each trial.
        assert len(built) == 5
        observed, trials = built[1], built[2:]
        n_rows = {'one clock': 597, 'a pause': 594}[clock]
        assert len(observed['x']) == n_rows and np.array_equal(built[0]['x'], observed['x'])

        def in_order(rows):
            flat = rows.reshape(len(rows), -1)
            return flat[np.lexsort(flat.T[::-1])]

        for moved in trials:
            assert all(np.isfinite(rows).all() for rows in moved.values())
            assert all(np.array_equal(moved[name], observed[name]) for name in moved if name != 'x')
            assert not np.array_equal(moved['x'], observed['x'])
            np.testing.assert_array_equal(in_order(moved['x']), in_order(observed['x']))
            if method == 'circular':
                shift = int(np.flatnonzero((observed['x'] == moved['x'][0]).all(axis=(1, 2)))[0])
                np.testing.assert_array_equal(moved['x'], np.roll(observed['x'], -shift, axis=0))
                assert math.ceil(MIN_SHIFT * n_rows) <= n_rows - shift <= math.floor((1 - MIN_SHIFT) * n_rows)

    def test_the_null_of_a_pair_with_a_pause_tests_its_transfer(self):
        """A known answer on a recording with a pause. The target of the pair (0, 1) follows its source, so its
        value lies above each of 19 trials and its p-value is 1/20. Every trial of every pair has a value."""
        x, y, *_ = self._signals('a pause')
        result = self._run({'permutation': nmi.Permutation(n_permutations=19)}, source=x, target=y, pairwise=True)
        null = result.details[0]['null_distribution']
        assert sorted(null) == [(0, 0), (0, 1), (1, 0), (1, 1)]
        assert all(len(trials) == 19 and np.isfinite(trials).all() for trials in null.values())
        frame = result.dataframe.set_index(['channel_source', 'channel_target'])
        assert frame.loc[(0, 1), 'estimate_mean'] > 10 * max(null[(0, 1)])
        assert frame.loc[(0, 1), 'p_value'] == pytest.approx(1 / 20)
        assert frame['p_value'].notna().all()

    def test_every_pair_of_a_call_gets_the_null_of_the_pair_alone(self):
        """A pair has the trials of the call that lists it alone, so the pairs of one call share no draw."""
        x, y, *_ = self._signals('a pause')
        test = {'permutation': nmi.Permutation(n_permutations=4)}
        every = self._run(test, source=x, target=y, pairwise=True)
        for pair in [(0, 1), (1, 0)]:
            alone = self._run(test, source=x, target=y, pairwise=[pair])
            assert np.isfinite(every.details[0]['null_distribution'][pair]).all()
            np.testing.assert_allclose(every.details[0]['null_distribution'][pair],
                                       alone.details[0]['null_distribution'][pair], rtol=1e-9, atol=1e-12)
        assert not np.allclose(every.details[0]['null_distribution'][(0, 1)],
                               every.details[0]['null_distribution'][(1, 0)])

    def test_the_bounds_of_the_shift_count_the_rows_that_a_trial_moves(self):
        """The log gives the bounds of the circular shift of a pair as it gives them for its two channels. A pair
        whose rows leave no whole shift between the bounds stops with the reason, as its two channels do."""
        import io
        import logging

        def logged(**signals):
            stream = io.StringIO()
            handler = logging.StreamHandler(stream)
            nmi.logger.addHandler(handler)
            nmi.set_verbosity('info')
            try:
                self._run({'permutation': nmi.Permutation(n_permutations=3)}, **signals)
            finally:
                nmi.set_verbosity('warning')
                nmi.logger.removeHandler(handler)
            return [line for line in stream.getvalue().splitlines() if 'shifts the' in line]

        x, y, a, b, _ = self._signals('a pause')
        of_pair, of_two = logged(source=x, target=y, pairwise=[(0, 1)]), logged(source=a, target=b)
        assert len(of_pair) == 1 and of_pair == of_two
        assert 'shifts the 594 rows of `source` by 60 to 534 rows.' in of_pair[0]

        short = np.random.default_rng(12).normal(size=(12, 2))
        test = {'permutation': nmi.Permutation(n_permutations=4, min_shift_fraction=0.45)}
        for signals in (dict(source=short, target=short[::-1].copy(), pairwise=[(0, 1)]),
                        dict(source=short[:, [0]], target=short[::-1][:, [1]].copy())):
            with pytest.raises(ValueError, match=r"Permutation\(min_shift_fraction=0\.45\) leaves no circular shift "
                                                 r"of the 9 rows .*from 5 to 4 rows"):
                self._run(test, **signals)
