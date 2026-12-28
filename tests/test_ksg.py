# tests/test_ksg.py
"""The KSG estimator and its conditional form (neural_mi/estimators/ksg.py), alone and through the call."""
import inspect
import warnings

import numpy as np
import pytest
from scipy.signal import lfilter

import neural_mi as nmi
from neural_mi.estimators import ksg as K
from neural_mi.exceptions import DifferenceWarning
from neural_mi.estimators import ksg_cmi, ksg_mi
from neural_mi.generators import LatentGaussian
from neural_mi.seeds import network_seed

LN2 = np.log(2)
QUIET = dict(show_progress=False, verbose=False)


def _pair(n=2000, rho=0.6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    return x, rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)


def _slow(n, phi, rng):
    return lfilter([1], [1, -phi], rng.standard_normal(n + 1000))[1000:]


class TestEstimator:
    def test_matches_scikit_learn(self):
        """Same algorithm as mutual_info_regression when neither gaussianizes nor excludes rows."""
        sklearn = pytest.importorskip('sklearn.feature_selection')
        x, y = _pair()
        theirs = sklearn.mutual_info_regression(x[:, None], y, n_neighbors=4, random_state=0)[0]
        assert ksg_mi(x, y, gaussianize=False, exclusion_window=0) == pytest.approx(theirs, abs=1e-6)

    def test_recovers_gaussian_mi(self):
        x, y = _pair()
        assert ksg_mi(x, y) == pytest.approx(-0.5 * np.log(1 - 0.36), abs=0.03)
        assert abs(ksg_mi(x, _pair(seed=1)[1])) < 0.02

    def test_gaussianizing_ignores_monotone_transforms(self):
        """The noise sets only the order of equal values. In y ** 41 most values lie closer together than 1e-8 standard
        deviations, and so do all values but one beside a largest value of 1e10."""
        x, y = _pair()
        broken = np.where(y == y.max(), 1e10, y)
        estimates = {ksg_mi(x, a, exclusion_window=0, seed=seed) for a in (y, np.exp(3 * y), y ** 41, broken)
                     for seed in (0, 1)}
        assert len(estimates) == 1

    def test_the_noise_of_a_call_without_a_seed_is_no_copy_of_the_data(self):
        """The noise orders the values of a constant y. Data from numpy with the seed of the noise can be the same
        numbers, and the estimate is then far above 0."""
        for seed in range(5):
            draws = np.random.default_rng(seed).standard_normal((3, 1000, 1))
            assert max(ksg_mi(x, np.ones((1000, 1)), exclusion_window=0) for x in draws) < 0.1

    def test_conditional_recovers_gaussian_cmi(self):
        g = LatentGaussian.shared(n_channels={'x': 2, 'y': 2, 'z': 2}, latent_dim=2, phi=0.0, noise=0.6, seed=0)
        s = g.sample(5000, seed=0)
        exact = g.exact([('x', 0)], [('y', 0)], [('z', 0)])
        assert ksg_cmi(s['x'], s['y'], s['z']) / LN2 == pytest.approx(exact, abs=0.03)

    @pytest.mark.parametrize('exclude', [0, 7])
    def test_brute_force_agrees_with_the_tree(self, monkeypatch, exclude):
        rng = np.random.default_rng(0)
        x, y, z = (rng.standard_normal((800, 2)) for _ in range(3))
        y += x
        tree = ksg_mi(x, y, exclusion_window=exclude), ksg_cmi(x, y, z, exclusion_window=exclude)
        monkeypatch.setattr(K, '_trees_answer', lambda n_dims: False)
        assert (ksg_mi(x, y, exclusion_window=exclude), ksg_cmi(x, y, z, exclusion_window=exclude)) == pytest.approx(tree, abs=1e-12)

    def test_one_pass_agrees_with_the_tree_when_one_space_is_large(self, monkeypatch):
        """Where the trees do not answer, the joint search and every count come from one pass over the rows. The
        counts in the small spaces must match the trees that answer them otherwise."""
        rng = np.random.default_rng(1)
        x, z = rng.standard_normal((600, 1)), rng.standard_normal((600, 3))
        y = rng.standard_normal((600, 25)) + x
        monkeypatch.setattr(K, '_trees_answer', lambda n_dims: False)
        one_pass = ksg_mi(x, y, exclusion_window=3), ksg_cmi(x, y, z, exclusion_window=3)
        monkeypatch.setattr(K, '_trees_answer', lambda n_dims: True)
        assert one_pass == pytest.approx((ksg_mi(x, y, exclusion_window=3), ksg_cmi(x, y, z, exclusion_window=3)), abs=1e-12)

    def test_the_trees_answer_every_search_outside_a_worker(self, monkeypatch):
        """Outside a worker of the library the trees run on every core and answer every search. In a worker the
        search over all pairs answers above KD_TREE_MAX_DIM dimensions."""
        from neural_mi import messages
        assert K._trees_answer(10000)
        monkeypatch.setattr(messages, '_IN_WORKER', True)
        assert K._trees_answer(K.KD_TREE_MAX_DIM) and not K._trees_answer(K.KD_TREE_MAX_DIM + 1)

    def test_values_that_mostly_tie_warn(self):
        """Counts tie, and KSG breaks each variable's ties apart, so a copy stops looking like a copy. It
        warns there and stays silent on continuous values."""
        rng = np.random.default_rng(0)
        counts = rng.poisson(0.3, size=(2000, 3)).astype(float)
        with pytest.warns(UserWarning, match=r"KSG assumes continuous values, and .* of X's values in column"):
            ksg_mi(counts, rng.standard_normal(2000))
        assert K.tied_share(counts).min() > inspect.signature(K.ksg_mi).parameters['warn_tied_fraction_above'].default
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            ksg_mi(*_pair())

    def test_max_tied_share_sets_when_ties_warn(self):
        rng = np.random.default_rng(0)
        counts = rng.poisson(0.3, size=(2000, 3)).astype(float)
        with pytest.warns(UserWarning, match=r"That share is above nmi\.Estimator\('ksg', warn_tied_fraction_above=0\.5"):
            ksg_mi(counts, rng.standard_normal(2000))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            ksg_mi(counts, rng.standard_normal(2000), warn_tied_fraction_above=1.0)
            ksg_cmi(counts, rng.standard_normal(2000), rng.standard_normal(2000), warn_tied_fraction_above=1.0)
        # Through the call: Estimator(warn_tied_fraction_above=...) reaches the estimator.
        y = rng.standard_normal((2000, 1))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi(counts, y, estimator=nmi.Estimator('ksg', warn_tied_fraction_above=1.0),
                   show_progress=False)
        assert not any('warn_tied_fraction_above' in str(w.message) for w in caught)

    def test_autocorrelation_time(self):
        rng = np.random.default_rng(0)
        assert K.autocorrelation_time(rng.standard_normal((5000, 2))) == 0
        assert K.autocorrelation_time(_slow(20000, 0.9, rng)) in range(8, 11)   # 0.9^lag < 1/e from lag 10

    def test_a_constant_column_takes_no_part_in_the_autocorrelation_time(self):
        """A column of one value has no correlation with itself, whatever the value and in 64 bits as in 32 bits.
        In 64 bits the values of such a column minus their mean can leave the same small residue in every row.
        Read as a signal, that residue is equal at every lag. Independent rows then get an exclusion window of
        half the rows, and the estimate stops for too few neighbours."""
        rng = np.random.default_rng(66)
        noise, other, third = (rng.standard_normal((2000, 1)) for _ in range(3))
        for value in (0.1, 0.3, 0.7, 5.0, 1e6 + 0.1):
            for dtype in (np.float64, np.float32):
                constant = np.full((2000, 1), value, dtype=dtype)
                assert K.autocorrelation_time(np.hstack([noise, constant])) == 0
                assert K.autocorrelation_time(noise, constant) == 0
        slow = _slow(20000, 0.9, rng)
        assert K.autocorrelation_time(slow, np.full(20000, 0.1)) == K.autocorrelation_time(slow)
        x, y, z = (np.hstack([part, np.full((2000, 1), value)]) for part, value in ((noise, 0.1), (other, 0.3), (third, 0.7)))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')        # the warning about the tied values of the constant columns
            assert abs(ksg_mi(x, y)) < 0.05 and abs(ksg_cmi(x, y, z)) < 0.05
            assert ksg_mi(x, y) == pytest.approx(ksg_mi(x.astype(np.float32), y.astype(np.float32)), abs=1e-3)

    def test_the_estimate_does_not_depend_on_the_value_of_a_column_of_one_value(self):
        """A column of one value is centred to 0 whatever its value, so the search reads its tie-breaking noise alone.
        In 64 bits the arithmetic gives 2000 values of 0.3 a mean that is not 0.3 and a standard deviation above
        zero. Divided by that number the column lies at 1. The noise of 1e-8 is resolved more coarsely there than
        at 0, so two rows can tie. The estimate then depended on the value of the column."""
        rng = np.random.default_rng(1492)
        first, second = rng.standard_normal((2000, 1)), rng.standard_normal((2000, 1))
        y = first + second
        values = (0.0, 0.1, 0.3, 0.7, 5.0, 1e6 + 0.1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')        # the warning about the tied values of the constant columns
            noise = [K.prepare(np.full((2000, 1), value), False, np.random.default_rng(0)) for value in values]
            assert all(np.array_equal(noise[0], other) for other in noise[1:]) and np.abs(noise[0]).max() < 1e-7
            for gaussianize in (True, False):
                given = {ksg_cmi(np.hstack([first, np.full((2000, 1), 0.1)]), y, np.full((2000, 1), value),
                                 gaussianize=gaussianize, exclusion_window=0) for value in values}
                beside = {ksg_mi(np.hstack([first, np.full((2000, 1), value)]), y, gaussianize=gaussianize,
                                 exclusion_window=0) for value in values}
                assert len(given) == 1 and len(beside) == 1

    def test_the_autocorrelation_time_of_rows_in_which_no_column_varies_is_0(self):
        """The window of exclusion_window='auto' is the autocorrelation time of the rows. This time is 0 for rows that
        never vary. A direct call then returns what the call with the number 0 returns, a value near the true value of
        0. It warns about the tied values and about nothing else. A column whose variance is too small for a number of
        64 bits counts as one that never varies."""
        for dtype in (np.float32, np.float64):
            first, second, third = (np.full((300, 1), value, dtype=dtype) for value in (0.7, 0.3, 0.1))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                assert K.autocorrelation_time(first) == 0 and K.autocorrelation_time(first, second) == 0
                mi, cmi = ksg_mi(first, second), ksg_cmi(first, second, third)
                assert mi == ksg_mi(first, second, exclusion_window=0) and abs(mi) < 0.05
                assert cmi == ksg_cmi(first, second, third, exclusion_window=0) and abs(cmi) < 0.05
            assert caught and all("tie with another row's" in str(w.message) for w in caught)
        tiny = 1e-170 * np.random.default_rng(0).standard_normal((300, 2))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert K.autocorrelation_time(tiny) == 0

    def test_the_window_keeps_neighbours_in_time_from_reading_as_dependence(self):
        rng = np.random.default_rng(0)
        a, b = _slow(5000, 0.98, rng), _slow(5000, 0.98, rng)          # independent, slow
        assert ksg_mi(a, b, exclusion_window=0) > 0.05
        assert abs(ksg_mi(a, b)) < 0.03


class TestThroughRun:
    def test_estimate(self):
        x, y = _pair()
        r = nmi.mi(x[:, None], y[:, None], estimator=nmi.Estimator('ksg'), seed=0, **QUIET)
        assert r.estimate == pytest.approx(ksg_mi(x, y) / LN2, abs=1e-9)

    @pytest.mark.parametrize('call', [
        lambda **settings: nmi.mi(np.ones((300, 1)), np.ones((300, 1)), **settings),
        lambda **settings: nmi.active_information_storage(np.ones((300, 1)), history_window=2, **settings),
        lambda **settings: nmi.transfer_entropy(source=_pair(300)[0][:, None], target=np.ones((300, 1)),
                                                history_window=2, **settings)],
        ids=['mi', 'active_information_storage', 'transfer_entropy'])
    def test_a_call_on_rows_that_never_vary_reads_an_exclusion_window_of_0(self, call):
        """No column of the target of the transfer entropy varies, so its storage term reads rows that never vary. No
        warning of NumPy leaves the call."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            default = call(estimator=nmi.Estimator('ksg'), seed=0, **QUIET)
        zero = call(estimator=nmi.Estimator('ksg', exclusion_window=0), seed=0, **QUIET)
        assert default.repeats['estimate_raw'][0] == zero.repeats['estimate_raw'][0]
        assert default.estimate == zero.estimate and default.estimate < 0.05
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    def test_a_pair_of_channels_that_never_vary_reads_an_exclusion_window_of_0(self):
        """Each pair takes the window of its own two channels. The pair of two slow channels keeps its window, and the
        pair of two constant channels gives the estimate of the call on these channels."""
        rng, constant = np.random.default_rng(0), np.ones((600, 1))
        x, y = (np.hstack([_slow(600, 0.9, rng)[:, None], constant]) for _ in range(2))
        settings = dict(estimator=nmi.Estimator('ksg'), seed=0, **QUIET)
        pairs = nmi.mi(x, y, pairwise=True, **settings).repeats.set_index(['channel_x', 'channel_y'])['estimate_raw']
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            alone = nmi.mi(x[:, [i]], y[:, [j]], **settings)
            assert pairs[i, j] == pytest.approx(alone.repeats['estimate_raw'][0], abs=1e-12)
        zero = nmi.mi(x, y, pairwise=True, estimator=nmi.Estimator('ksg', exclusion_window=0), seed=0, **QUIET)
        zero = zero.repeats.set_index(['channel_x', 'channel_y'])['estimate_raw']
        assert pairs[1, 1] == zero[1, 1] and pairs[0, 0] != zero[0, 0]

    def test_the_options_reach_the_estimator(self):
        x, y = _pair()
        r = nmi.mi(x[:, None], y[:, None], estimator=nmi.Estimator('ksg', n_neighbors=8), seed=0, **QUIET)
        assert r.estimate == pytest.approx(ksg_mi(x, y, n_neighbors=8) / LN2, abs=1e-9)
        with pytest.raises(TypeError, match="The estimator 'ksg' has no option `clip`. It is an option of the "
                                            "estimator 'smile'"):
            nmi.mi(x[:, None], y[:, None], estimator=nmi.Estimator('ksg', clip=5), **QUIET)

    def test_transfer_is_the_conditional_estimate(self):
        """Joint minus storage equals Frenzel-Pompe on the rows the library builds."""
        g = LatentGaussian(np.array([[0.8, 0.0], [0.6, 0.3]]), {'x': np.array([[1.0, 0.0]]),
                                                                 'y': np.array([[0.0, 1.0]])}, noise=0.5)
        s, k = g.sample(3000, seed=1), 2
        r = nmi.transfer_entropy(source=s['x'], target=s['y'], history_window=k,
                                 estimator=nmi.Estimator('ksg'), seed=0, **QUIET)
        past = lambda v: np.stack([v[k - j - 1:len(v) - j - 1, 0] for j in range(k)], 1)
        # KSG breaks its ties from the network's seed (neural_mi/seeds.py).
        direct = ksg_cmi(past(s['x']), s['y'][k:], past(s['y']), seed=network_seed(r.settings['seed'])) / LN2
        assert r.estimate == pytest.approx(direct, abs=1e-12)
        exact = g.exact([('x', -j) for j in range(1, k + 1)], [('y', 0)], [('y', -j) for j in range(1, k + 1)])
        assert r.estimate == pytest.approx(exact, abs=0.03)

    def test_conditional_and_interaction(self):
        g = LatentGaussian.shared(n_channels={'x': 1, 'y': 1, 'w': 1}, latent_dim=1, phi=0.0, noise=0.6, seed=2)
        s = g.sample(3000, seed=0)
        x, y, w = s['x'], s['y'], s['w']
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            cmi = nmi.conditional_mi(x, y, given=w, estimator=nmi.Estimator('ksg'), seed=0, **QUIET)
            ii = nmi.interaction_information(x, y, w, estimator=nmi.Estimator('ksg'), seed=0, **QUIET)
        assert not [m for m in caught if issubclass(m.category, DifferenceWarning)]   # the terms err together
        # Every term breaks its ties from the same network seed (neural_mi/seeds.py), on the
        # float32 rows the run hands it. Rounding to float32 ties values the float64 sample did not.
        seed = network_seed(0)
        x, y, w = (np.asarray(v, dtype=np.float32) for v in (x, y, w))
        assert cmi.estimate == pytest.approx(ksg_cmi(x, y, w, seed=seed) / LN2, abs=1e-12)
        assert ii.estimate == pytest.approx((ksg_cmi(w, y, x, seed=seed) - ksg_mi(w, y, seed=seed)) / LN2,
                                               abs=1e-12)

    def test_a_pair_of_different_lengths(self):
        """The joint term reads the pair (X, C), each part with its own window: the conditional estimate given C."""
        rng = np.random.default_rng(0)
        a, c = rng.standard_normal((1500, 2, 3)), rng.standard_normal((1500, 1, 5))
        y = a[:, :1, :1] + c[:, :, :1] + rng.standard_normal((1500, 1, 1))
        r = nmi.conditional_mi(a, y, given=c, estimator=nmi.Estimator('ksg'), seed=0, **QUIET)
        assert r.estimate == pytest.approx(ksg_cmi(a, y, c, seed=0) / LN2, abs=1e-12)

    def test_rigorous_and_permutation(self):
        x, y = _pair(4000, rho=0.8)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = nmi.mi(x[:, None], y[:, None], estimator=nmi.Estimator('ksg'),
                       rigorous=nmi.Rigorous(n_chunks=range(1, 6)), seed=0, **QUIET)
        assert not [m for m in caught if "evaluation batch" in str(m.message)]         # KSG holds nothing out
        assert r.estimate == pytest.approx(-0.5 * np.log2(1 - 0.64), abs=0.05)
        p = nmi.mi(x[:, None], y[:, None], estimator=nmi.Estimator('ksg'),
                   permutation=nmi.Permutation(n_permutations=5), seed=0, **QUIET)
        assert p.get('p_value') == pytest.approx(1 / 6)

    @pytest.mark.parametrize('function, settings', [(nmi.dimensionality, {}),
                                                    (nmi.coding_precision, {'corruption_levels': [0.1]})])
    def test_the_measurements_that_read_embeddings_refuse_it(self, function, settings):
        x, y = _pair(500)
        with pytest.raises(ValueError, match='trains none'):
            function(x[:, None], y[:, None], estimator=nmi.Estimator('ksg'), **settings, **QUIET)

    def test_training_settings_warn_that_they_are_ignored(self):
        x, y = _pair(500)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi(x[:, None], y[:, None], estimator=nmi.Estimator('ksg'), training=nmi.Training(max_epochs=5),
                   **QUIET)
        assert any('max_epochs' in str(w.message) and 'trains no network' in str(w.message) for w in caught)


def test_too_few_rows_for_the_neighbours_are_refused_with_the_reason():
    """Each row needs k neighbours more than exclude rows away in time. Fewer rows stop the estimate with a
    message, where the search failed with an IndexError."""
    x = np.random.default_rng(0).standard_normal((4, 1))
    with pytest.raises(ValueError, match=r"KSG needs 4 neighbours for each row \(nmi.Estimator\('ksg', n_neighbors=4\)\) .* 4 rows leave as few as 3"):
        ksg_mi(x, x, n_neighbors=4, exclusion_window=0)
    with pytest.raises(ValueError, match=r"KSG needs 2 neighbours for each row \(nmi.Estimator\('ksg', n_neighbors=2\)\)"):
        ksg_cmi(x, x, x, n_neighbors=2, exclusion_window=1)


class TestAPlainEstimateBelowZeroIsReportedAs0:
    """A quantity that cannot be negative is never reported below zero. A plain estimate of an estimator that trains
    no network gets the floor of a fit: ``estimate`` is 0, ``estimate_raw`` keeps the measured value, and the call
    warns. A term of a difference keeps its measured value."""

    @staticmethod
    def _independent(seed=70):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((500, 1)), rng.standard_normal((500, 1)), rng.standard_normal((500, 1))

    def test_a_negative_plain_estimate_is_reported_as_0_with_its_measured_value_and_a_warning(self):
        x, y, _ = self._independent()
        with pytest.warns(UserWarning, match=r"MI estimate is negative \(-0\.0495 bits\)"):
            result = nmi.mi(x, y, estimator=nmi.Estimator('ksg'), seed=0, show_progress=False, verbose=False)
        assert result.estimate == 0.0
        assert result.repeats['estimate'].iloc[0] == 0.0
        assert result.repeats['estimate_raw'].iloc[0] == pytest.approx(-0.0495, abs=5e-5)
        assert result.repeats['train_mi'].iloc[0] == pytest.approx(-0.0495, abs=5e-5)
        assert result.dataframe['estimate_raw_mean'].iloc[0] == pytest.approx(-0.0495, abs=5e-5)

    def test_no_null_value_of_a_permutation_test_is_below_zero(self):
        x, y, _ = self._independent()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(x, y, estimator=nmi.Estimator('ksg'), permutation=nmi.Permutation(n_permutations=20),
                            seed=0, show_progress=False, verbose=False)
        null, measured = (np.asarray(result.details[0][key], dtype=float)
                          for key in ('null_distribution', 'null_distribution_raw'))
        assert (null >= 0).all() and (measured < 0).any()
        assert np.allclose(null, np.maximum(measured, 0.0))

    def test_a_term_of_a_difference_keeps_its_measured_value(self):
        x, y, w = self._independent(71)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.conditional_mi(x, y, given=w, estimator=nmi.Estimator('ksg'), seed=0, show_progress=False,
                                        verbose=False)
        terms = result.repeats.iloc[0]
        assert terms['estimate_raw'] == pytest.approx(terms['mi_xw_y'] - terms['mi_w_y'], abs=1e-9)

    def test_a_grid_of_a_network_and_ksg_keeps_the_numbers_of_the_network(self):
        x, y, _ = self._independent()
        fast = dict(model=nmi.Model(embedding_dim=4, hidden_dim=8), training=nmi.Training(max_epochs=2, batch_size=64),
                    seed=0, show_progress=False, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            grid = nmi.mi(x, y, sweep_grid={'estimator': ['infonce', 'ksg']}, **fast)
            alone = nmi.mi(x, y, estimator=nmi.Estimator('infonce'), **fast)
        network = grid.dataframe[grid.dataframe['estimator'] == 'infonce'].iloc[0]
        assert network['estimate_mean'] == pytest.approx(alone.dataframe['estimate_mean'].iloc[0], rel=1e-9)
        assert network['n_repeats'] == 1 and network['n_failed_repeats'] == 0
