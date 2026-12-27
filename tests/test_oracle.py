# tests/test_oracle.py
"""Tests for the exact-value oracle and the offset-spec array builder.

Two things are locked in here. First, that ``LatentGaussian`` reproduces
the identities the temporal taxonomy rests on, since a tutorial that claims
Massey's conservation law holds needs both sides to be exact. Second, that the
general :func:`build_offset_arrays` is how every named quantity defined by
time offsets builds its rows, from the spec printed beside it, so that spec
really is the computation the quantity performs.
"""
import re
import warnings

import numpy as np
import pytest
import torch

from neural_mi.generators import LatentGaussian, generate_shared_latent_gaussian
import neural_mi as nmi
from neural_mi.data.offsets import build_offset_arrays
from neural_mi.analysis.quantity import QUANTITIES

K = 25


def _past(name, k=K):
    return [(name, s) for s in range(-k, 0)]


@pytest.fixture(scope='module')
def oracle():
    return LatentGaussian.shared(n_channels={'x': 4, 'y': 4, 'w': 4}, latent_dim=2, phi=0.9, seed=0)


class TestOracleIdentities:
    """The exact values must satisfy the taxonomy's identities."""

    @pytest.mark.slow
    def test_block_mi_is_extensive(self, oracle):
        """I_w = rate*w + b, so the slope must match the spectral rate.

        This is the fact the tutorial series is rebuilt around: block MI has no
        plateau in w, it grows linearly forever.
        """
        rate = oracle.mi_rate()
        slope, intercept = oracle.affine_fit(30, 60)
        assert abs(slope / rate - 1) < 1e-9, f"slope {slope} should match rate {rate}"
        assert intercept > 0, "the subextensive intercept should be positive here"
        # And it really does outgrow any realistic estimator ceiling.
        assert oracle.block_mi(30) > 20.0

    def test_directed_information_splits(self, oracle):
        """DI rate = TE(x->y) + instantaneous exchange."""
        te = oracle.exact(_past('x'), [('y', 0)], _past('y'))
        inst = oracle.exact([('x', 0)], [('y', 0)], _past('x') + _past('y'))
        di = oracle.exact([('x', s) for s in range(-K, 1)], [('y', 0)], _past('y'))
        assert abs(di - (te + inst)) < 1e-9

    def test_massey_conservation(self, oracle):
        """MI rate = DI rate (x->y) + TE(y->x), with a two-sided x window."""
        two_sided = oracle.exact([('x', s) for s in range(-K, K + 1)], [('y', 0)], _past('y'))
        di = oracle.exact([('x', s) for s in range(-K, 1)], [('y', 0)], _past('y'))
        te_reverse = oracle.exact(_past('y'), [('x', 0)], _past('x'))
        assert abs(two_sided - (di + te_reverse)) < 1e-9

    def test_two_sided_window_recovers_the_rate(self, oracle):
        """Only an acausal x window reaches the symmetric rate.

        A shared latent violates Massey's no-feedback condition, so the causal
        estimand converges strictly below the rate.
        """
        rate = oracle.mi_rate()
        two_sided = oracle.exact([('x', s) for s in range(-K, K + 1)], [('y', 0)], _past('y'))
        causal = oracle.exact(_past('x'), [('y', 0)], _past('y'))
        assert abs(two_sided / rate - 1) < 1e-9
        assert causal < rate

    def test_storage_bounded_by_predictive_information(self, oracle):
        """AIS <= I_pred(k): one step of future cannot reveal more than k of them."""
        ais = oracle.exact(_past('x'), [('x', 0)])
        predictive = oracle.exact(_past('x'), [('x', s) for s in range(0, K)])
        assert ais <= predictive

    def test_interaction_information_identity(self, oracle):
        """I(X,W;Y) - I(X;Y) - I(W;Y) equals I(X;Y|W) - I(X;Y)."""
        i_xw_y = oracle.exact([('x', 0), ('w', 0)], [('y', 0)])
        i_x_y = oracle.exact([('x', 0)], [('y', 0)])
        i_w_y = oracle.exact([('w', 0)], [('y', 0)])
        i_x_y_given_w = oracle.exact([('x', 0)], [('y', 0)], [('w', 0)])
        assert abs((i_xw_y - i_x_y - i_w_y) - (i_x_y_given_w - i_x_y)) < 1e-9

    def test_conditioning_on_nothing_is_plain_mi(self, oracle):
        assert oracle.exact([('x', 0)], [('y', 0)], []) == pytest.approx(
            oracle.exact([('x', 0)], [('y', 0)]))

    def test_tau_matches_phi(self):
        o = LatentGaussian.shared(phi=0.9)
        assert o.tau == pytest.approx(-1.0 / np.log(0.9))


class TestOracleSampling:

    def test_sample_shapes_and_orientation(self, oracle):
        s = oracle.sample(n_samples=500, seed=1)
        assert set(s) == {'x', 'y', 'w'}
        for name, arr in s.items():
            assert arr.shape == (500, 4), "samples must be (n_samples, n_channels)"

    def test_sample_is_seeded(self, oracle):
        assert np.allclose(oracle.sample(n_samples=200, seed=3)['x'],
                           oracle.sample(n_samples=200, seed=3)['x'])
        assert not np.allclose(oracle.sample(n_samples=200, seed=3)['x'],
                               oracle.sample(n_samples=200, seed=4)['x'])

    def test_empirical_covariance_tracks_exact(self, oracle):
        """A long draw should reproduce the model's own lag-0 cross-covariance."""
        s = oracle.sample(n_samples=200_000, seed=0)
        empirical = (s['x'] - s['x'].mean(0)).T @ (s['y'] - s['y'].mean(0)) / len(s['x'])
        exact = oracle._cov_from_spec([('x', 0), ('y', 0)])[:4, 4:]
        assert np.abs(empirical - exact).max() < 0.05

    def test_convenience_returns_data_and_oracle(self):
        data, o = generate_shared_latent_gaussian(n_samples=300, n_channels={'x': 3, 'y': 3}, seed=2)
        assert data['x'].shape == (300, 3)
        assert isinstance(o, LatentGaussian)
        assert o.exact([('x', 0)], [('y', 0)]) > 0

    def test_return_latents_gives_the_driver_of_the_sample(self, oracle):
        plain = oracle.sample(n_samples=400, seed=5)
        data, latent = oracle.sample(n_samples=400, seed=5, return_latents=True)
        assert latent.shape == (400, oracle.d)
        for name, arr in data.items():
            assert np.allclose(arr, plain[name]), "the keyword must not disturb the draw"
        # Each process is its projection of that latent plus independent noise,
        # so the residual must carry none of the latent back.
        residual = data['x'] - latent @ oracle.proj['x'].T
        assert np.abs(np.corrcoef(residual[:, 0], latent[:, 0])[0, 1]) < 0.15

    def test_convenience_appends_latents_when_asked(self):
        data, o, latent = generate_shared_latent_gaussian(
            n_samples=300, n_channels={'x': 3, 'y': 3}, latent_dim=2, seed=2, return_latents=True)
        assert data['x'].shape == (300, 3)
        assert latent.shape == (300, 2)
        assert isinstance(o, LatentGaussian)


class TestOracleSNR:

    def test_snr_matches_the_covariance_it_summarises(self, oracle):
        snr = oracle.snr('x')
        assert snr.shape == (oracle.n_channels['x'],)
        signal = np.diag(oracle.proj['x'] @ oracle.Sigma_Z @ oracle.proj['x'].T)
        assert np.allclose(snr, signal / oracle.noise['x'] ** 2)

    def test_snr_predicts_the_empirical_variance_ratio(self, oracle):
        data, latent = oracle.sample(n_samples=100_000, seed=0, return_latents=True)
        signal = latent @ oracle.proj['x'].T
        empirical = signal.var(0) / (data['x'] - signal).var(0)
        assert np.allclose(empirical, oracle.snr('x'), rtol=0.1)

    def test_snr_is_infinite_without_observation_noise(self):
        o = LatentGaussian.shared(n_channels={'x': 3, 'y': 3}, noise=0.0)
        assert np.all(np.isinf(o.snr('x')))

    def test_snr_rejects_an_unknown_process(self, oracle):
        with pytest.raises(KeyError, match="Unknown process"):
            oracle.snr('q')


class TestOracleErrors:

    def test_unknown_process_names_the_available_ones(self, oracle):
        with pytest.raises(KeyError, match="Unknown process"):
            oracle.exact([('nope', 0)], [('y', 0)])

    def test_empty_group_rejected(self, oracle):
        with pytest.raises(ValueError, match="at least one"):
            oracle.exact([], [('y', 0)])

    def test_nonstationary_phi_rejected(self):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            LatentGaussian.shared(phi=1.0)

    def test_single_process_has_no_default_pair(self):
        o = LatentGaussian.shared(n_channels={'x': 4})
        with pytest.raises(ValueError, match="single process"):
            o.block_mi(5)

    def test_noise_dict_must_cover_every_process(self):
        with pytest.raises(ValueError, match="missing entries"):
            LatentGaussian.shared(n_channels={'x': 4, 'y': 4}, noise={'x': 1.0})


def _directed():
    """X's latent drives Y's at lag 1, Y's latent has memory of its own, and the innovations correlate."""
    rng = np.random.default_rng(0)
    proj = {'x': np.c_[rng.normal(size=(3, 1)), np.zeros((3, 1))],
            'y': np.c_[np.zeros((3, 1)), rng.normal(size=(3, 1))]}
    return LatentGaussian(np.array([[0.9, 0.0], [0.5, 0.6]]), proj, noise=0.7,
                          Q=np.array([[1.0, 0.3], [0.3, 1.0]]))


class TestGeneralDynamics:
    """Latent dynamics that couple components: what LatentGaussian.shared cannot build."""

    @pytest.mark.parametrize('a, b', [('x', 'y'), ('y', 'x')])
    def test_lagged_covariance_matches_a_long_sample(self, a, b):
        o = _directed()
        s = o.sample(200_000, seed=1)
        u, v = s[a] - s[a].mean(0), s[b] - s[b].mean(0)
        empirical = u[:-1].T @ v[1:] / (len(u) - 1)                 # E[a_t b_{t+1}^T]
        assert np.abs(empirical - o._cov_from_spec([(a, 0), (b, 1)])[:3, 3:]).max() < 0.05

    def test_the_rate_is_the_slope_of_block_mi(self):
        o = _directed()
        slope, _ = o.affine_fit(40, 50)
        assert o.mi_rate() == pytest.approx(slope, rel=1e-9)

    @pytest.mark.parametrize('n_omega', [1, 2, 4096])
    def test_the_rate_of_steps_without_memory_is_the_information_of_one_step(self, n_omega):
        """The steps are independent of one another, so the spectrum is flat and any number of frequencies gives the
        integral."""
        o = LatentGaussian.shared(phi=0.0)
        assert o.mi_rate(n_omega=n_omega) == pytest.approx(o.exact([('x', 0)], [('y', 0)]), rel=1e-12)

    def test_the_infinite_past_is_the_limit_of_long_histories(self):
        o = _directed()
        infinite = o.storage_transfer('y', 'x')
        assert o.storage_transfer('y', 'x', k=60) == pytest.approx(infinite, rel=1e-4)
        assert o.storage_transfer('y', 'x', k=1)[0] < infinite[0]

    def test_transfer_is_larger_along_the_influence(self):
        o = _directed()
        assert o.storage_transfer('y', 'x')[1] > o.storage_transfer('x', 'y')[1]

    def test_channel_indices_stand_for_a_process_or_one_channel(self):
        o = _directed()
        assert o.exact([(np.arange(3), -1)], [(np.arange(3, 6), 0)]) == o.exact([('x', -1)], [('y', 0)])
        assert 0 < o.exact([(0, -1)], [(3, 0)]) < o.exact([('x', -1)], [('y', 0)])

    def test_an_unstable_latent_is_rejected(self):
        with pytest.raises(ValueError, match='spectral radius'):
            LatentGaussian(np.array([[1.0, 0.5], [0.0, 0.5]]), {'x': np.eye(2)})


def _refused(call, message, error=(TypeError, ValueError)):
    with pytest.raises(error, match=re.escape(message)):
        call()


class TestAChannelThatACallReadsTwice:
    """The information between a channel and itself is infinite. The covariance of a channel and its copy is singular.
    The library refuses only what it cannot do. Such a call therefore stops with this reason and names the groups that
    it read. ``oracle`` stacks x on the channels 0 to 3, y on 4 to 7 and w on 8 to 11."""

    INFINITE = "The information between a channel and itself is infinite."
    SINGULAR = "The covariance of a channel and its copy is singular, so its log-determinant gives no value."

    @pytest.mark.parametrize('function, arguments', [('mi_rate', ()), ('block_mi', (2,)), ('affine_fit', (2, 4))])
    def test_a_process_with_itself_by_default(self, oracle, function, arguments):
        """The call leaves out one group. The default of this group is the process of the other one."""
        filled = "The first process stands for `a` and the second for `b` where a call leaves them out."
        for group, process, channel in (('a', 'y', 4), ('b', 'x', 0)):
            _refused(lambda: getattr(oracle, function)(*arguments, **{group: process}),
                     f"LatentGaussian.{function}() reads a={process!r} and b={process!r}. {filled} Channel {channel} "
                     f"of the stacked processes is in `a` and in `b`. {self.INFINITE}")

    @pytest.mark.parametrize('a, b, channel, where, reason', [
        ('w', 'w', 8, "in `a` and in `b`", INFINITE), ([1, 5], 'x', 1, "in `a` and in `b`", INFINITE),
        ('x', [-1, -12], 0, "in `a` and in `b`", INFINITE), ([0, 0], 'y', 0, "twice in `a`", SINGULAR),
        ('x', [4, 5, 4], 4, "twice in `b`", SINGULAR)])
    def test_two_groups_that_the_call_names(self, oracle, a, b, channel, where, reason):
        for function, arguments in (('mi_rate', ()), ('block_mi', (2,)), ('affine_fit', (2, 4))):
            _refused(lambda: getattr(oracle, function)(*arguments, a, b),
                     f"LatentGaussian.{function}() reads a={a!r} and b={b!r}. Channel {channel} of the stacked "
                     f"processes is {where}. {reason}")

    @pytest.mark.parametrize('A, B, C, channel, where, reason', [
        ([('x', 0)], [('y', 0), ('x', 0)], [], 0, "at offset 0 in `A` and in `B`", INFINITE),
        ([(5, 2)], [('y', 2)], [], 5, "at offset 2 in `A` and in `B`", INFINITE),
        ([('x', -1), ('x', -1)], [('y', 0)], [], 0, "at offset -1 twice in `A`", SINGULAR),
        ([('x', -1)], [('y', 0)], [('y', -1), (2, -1)], 2, "at offset -1 in `A` and in `C`", SINGULAR)])
    def test_the_groups_of_exact(self, oracle, A, B, C, channel, where, reason):
        _refused(lambda: oracle.exact(A, B, C), "LatentGaussian.exact() reads one channel twice at one offset. Channel "
                                                f"{channel} of the stacked processes is {where}. {reason}")

    @pytest.mark.parametrize('k', [None, 2])
    def test_the_target_among_the_sources(self, oracle, k):
        for sources in ('y', [0, 4], range(8)):
            _refused(lambda: oracle.storage_transfer('y', sources, k=k),
                     f"LatentGaussian.storage_transfer() reads target='y' and sources={sources!r}. Channel 4 of the "
                     f"stacked processes is in `target` and in `sources`. {self.SINGULAR}")

    def test_two_groups_without_a_common_channel_keep_their_values(self):
        """A channel at two offsets is no copy of itself. The numbers are the ones of the four calls for this model."""
        o = LatentGaussian.shared()
        for a, b in ((None, None), ('x', 'y'), (range(8), np.arange(8, 16)), (range(-16, -8), 'y')):
            assert o.mi_rate(a, b) == pytest.approx(1.1976580764119593, rel=1e-12)
            assert o.block_mi(2, a, b) == pytest.approx(3.8537228215877133, rel=1e-12)
        assert o.exact(_past('x', 3), [('x', 0)]) == pytest.approx(1.6851353716509583, rel=1e-12)
        assert o.storage_transfer('y', 'x') == pytest.approx((1.6369039592440893, 0.12197730272769645), rel=1e-9)


class TestTheInnovationsOfTheLatent:
    """``Q`` is a covariance, so it is symmetric and has no negative eigenvalue. A singular one is a covariance as well.
    The library refuses any other matrix, because it cannot draw innovations with it."""

    @staticmethod
    def _oracle(Q):
        return LatentGaussian([[0.9, 0.0], [0.2, 0.5]], {'x': np.eye(2), 'y': np.ones((1, 2))}, noise=0.3, Q=Q)

    @pytest.mark.parametrize('Q', [np.diag([1.0, 0.0]), np.ones((2, 2)), np.zeros((2, 2)), np.diag([2.0, 0.5])],
                             ids=['one is zero', 'one innovation', 'none', 'regular'])
    def test_the_innovations_of_a_sample_have_the_covariance(self, Q):
        o = self._oracle(Q)
        _, latent = o.sample(40_000, seed=0, return_latents=True)
        innovations = latent[1:] - latent[:-1] @ o.Phi.T
        assert np.cov(innovations.T) == pytest.approx(Q, abs=0.04)
        assert np.linalg.matrix_rank(innovations, tol=1e-6) == np.linalg.matrix_rank(Q)
        assert np.isfinite(o.exact([('x', -1)], [('y', 0)]))

    def test_a_regular_covariance_keeps_its_draws(self):
        """The start of the latent comes first, then the innovations through the Cholesky factor of ``Q``."""
        Q = np.array([[1.0, 0.3], [0.3, 1.0]])
        o = self._oracle(Q)
        _, latent = o.sample(3, seed=5, burn=0, return_latents=True)
        rng = np.random.default_rng(5)
        z = rng.multivariate_normal(np.zeros(2), o.Sigma_Z)
        for eta, drawn in zip(rng.normal(size=(3, 2)) @ np.linalg.cholesky(Q).T, latent):
            z = o.Phi @ z + eta
            assert z == pytest.approx(drawn, abs=1e-12)

    @pytest.mark.parametrize('Q', [[[1.0, 0.9], [0.0, 1.0]], [[-1.0, 0.0], [0.0, -1.0]], [[1.0, 2.0], [2.0, 1.0]],
                                   [[1.0, 0.0, 0.0]] * 3, [1.0, 1.0], 2.0, [[np.nan, 0.0], [0.0, 1.0]]])
    def test_a_matrix_that_is_no_covariance_is_refused(self, Q):
        _refused(lambda: self._oracle(Q), "LatentGaussian(Q=...) must be a symmetric matrix of finite numbers of shape "
                                          f"(2, 2) without a negative eigenvalue. It is {Q!r}.")

    def test_a_covariance_that_is_symmetric_up_to_rounding(self):
        rounded = self._oracle([[1.0, 0.3], [0.3 + 1e-12, 1.0]]).storage_transfer('x', 'y')
        assert rounded == pytest.approx(self._oracle([[1.0, 0.3], [0.3, 1.0]]).storage_transfer('x', 'y'), abs=1e-9)


class TestChannelsWithoutObservationNoise:
    """More channels than latents are combinations of one another when they have no noise. Their covariance is singular.
    Rounding decides which number its log-determinant gives. The library refuses what it cannot do."""

    @pytest.mark.parametrize('noise', [0.0, 1e-12])
    @pytest.mark.parametrize('n_channels', [3, 8])
    def test_combinations_of_one_another_are_refused(self, n_channels, noise):
        o = LatentGaussian.shared(n_channels={'x': n_channels, 'y': n_channels}, noise=noise)
        for call in (lambda: o.exact([('x', 0)], [('y', 0)]), lambda: o.exact(_past('x', 3), [('y', 0)]),
                     lambda: o.storage_transfer('y', 'x'), o.mi_rate, lambda: o.block_mi(2)):
            _refused(call, "channels without observation noise, or with noise far below their signal, are combinations "
                           "of one another", np.linalg.LinAlgError)

    def test_one_channel_of_each_process_has_the_value_of_its_correlation(self):
        o = LatentGaussian.shared(n_channels={'x': 1, 'y': 1}, latent_dim=2, noise=0.0)
        (p,), (q,) = o.proj['x'], o.proj['y']
        expected = -0.5 * np.log2(1 - (p @ q) ** 2 / (p @ p) / (q @ q))
        assert o.exact([('x', 0)], [('y', 0)]) == pytest.approx(expected)


class TestTheValuesOfTheArguments:
    """The library refuses a call only when it cannot give it a meaningful answer. The message names the argument and
    says what it must be. A value that gives the right number runs without a message."""

    @pytest.mark.parametrize('call, message', [
        (lambda o: o.exact([('x', 0.5)], [('y', 0)]),
         "An offset of LatentGaussian.exact(A=...) must be a whole number. It is 0.5."),
        (lambda o: o.exact([('x', 0)], [(12, 0)]),
         "A channel of LatentGaussian must be a whole number of at least -12 and at most 11. It is 12."),
        (lambda o: o.exact([(1.7, 0)], [('y', 0)]), "A channel of LatentGaussian must be a whole number"),
        (lambda o: o.snr(12), "A channel of LatentGaussian must be a whole number"),
        (lambda o: o.exact('x', [('y', 0)]),
         "LatentGaussian.exact(A=...) must be a list of (process, offset) pairs. It is 'x'."),
        (lambda o: o.exact([('x', 0)], [('y', 0)], [('w', 0, 1)]), "LatentGaussian.exact(C=...) must be a list of"),
        (lambda o: o.block_mi(0), "LatentGaussian.block_mi(w=...) must be a whole number of at least 1. It is 0."),
        (lambda o: o.affine_fit(1.5, 3.5), "LatentGaussian.affine_fit(w_lo=...) must be a whole number"),
        (lambda o: o.mi_rate(n_omega=0), "LatentGaussian.mi_rate(n_omega=...) must be a whole number of at least 1."),
        (lambda o: o.storage_transfer('y', 'x', k=0), "LatentGaussian.storage_transfer(k=...) must be a whole number"),
        (lambda o: o.sample(-1), "LatentGaussian.sample(n_samples=...) must be a whole number of at least 0."),
        (lambda o: o.sample(3, burn=-1), "LatentGaussian.sample(burn=...) must be a whole number of at least 0."),
        (lambda o: o.sample(3, seed=1.5), "LatentGaussian.sample(seed=...) must be a whole number of at least 0 or"),
    ])
    def test_a_value_without_a_meaning_is_refused_by_name(self, oracle, call, message):
        _refused(lambda: call(oracle), message)

    @pytest.mark.parametrize('arguments, message', [
        (dict(Phi=[[0.9], [0.5]]), "LatentGaussian(Phi=...) must be a square matrix of finite numbers."),
        (dict(proj={'x': np.ones((1, 3))}), "LatentGaussian(proj=...) for 'x' must be a matrix of finite numbers of "
                                            "shape (n_channels, 2)."),
        (dict(proj={'x': [[np.nan, 1.0]]}), "LatentGaussian(proj=...) for 'x' must be a matrix of finite numbers"),
        (dict(proj=[[1.0, 0.0]]), "LatentGaussian(proj=...) must be a dictionary of matrices."),
        (dict(proj={0: np.eye(2)}), "The name of a process must be a string. It is 0. A whole number names a channel."),
        (dict(noise=np.nan), "LatentGaussian(noise=...) for 'x' must be a number with a finite square or an array of "
                             "such numbers of shape (2,). It is nan."),
        (dict(noise={'x': [1.0, 2.0, 3.0]}), "LatentGaussian(noise=...) for 'x' must be a number with a finite square"),
        (dict(noise={'x': 1.0, 'speed': 1.0}), "LatentGaussian(noise=...) has no process `speed`."),
    ])
    def test_a_model_without_a_meaning_is_refused_by_name(self, arguments, message):
        _refused(lambda: LatentGaussian(**{'Phi': np.eye(2) / 2, 'proj': {'x': np.eye(2)}, **arguments}), message)

    @pytest.mark.parametrize('name, value', [('n_channels', {'x': 2.5}), ('n_channels', [2, 2]), ('latent_dim', 0),
                                             ('phi', np.nan), ('coupling', np.inf), ('seed', -1)])
    def test_an_argument_of_shared_without_a_meaning_is_refused_by_name(self, name, value):
        _refused(lambda: LatentGaussian.shared(**{name: value}), f"LatentGaussian.shared({name}=...)")

    def test_values_that_give_the_right_number_are_kept(self, oracle):
        """The sign of a noise has no meaning. A negative index counts from the end. A process can have no channel."""
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            value = LatentGaussian.shared().exact([('x', 0)], [('y', 0)])
            assert LatentGaussian.shared(noise=-1.0).exact([('x', 0)], [('y', 0)]) == value
            assert LatentGaussian.shared(phi=0.0, seed=None).tau == 0.0
            assert oracle.exact([(-1, 0)], [('x', 0)]) == oracle.exact([(11, 0)], [('x', 0)])
            assert LatentGaussian.shared(n_channels={'x': 0, 'y': 2}).exact([('x', 0)], [('y', 0)]) == 0.0
            assert [side.shape for side in oracle.sample(0).values()] == [(0, 4)] * 3

    def test_a_whole_float_is_a_whole_number(self, oracle):
        assert oracle.exact([('x', -1.0)], [(4.0, 0)]) == oracle.exact([('x', -1)], [(4, 0)])
        assert oracle.block_mi(2.0) == oracle.block_mi(2)

    def test_a_seed_of_none_draws_afresh(self, oracle):
        first, second = (LatentGaussian.shared(seed=None) for _ in range(2))
        assert not np.array_equal(first.proj['x'], second.proj['x'])
        assert not np.array_equal(oracle.sample(5, seed=None)['x'], oracle.sample(5, seed=None)['x'])


class TestNamedQuantitiesRunTheirSpecs:
    """The offset spec printed in the tutorials must be what the code does.

    Each named quantity defined by time offsets builds its rows from a spec
    through the one builder. Each case checks the spec against the one printed
    beside the quantity, and that the named function builds with it.
    """

    class _Built(Exception):
        pass

    def _spec_used(self, monkeypatch, call):
        """The spec a named function hands the builder, caught before anything trains."""
        import neural_mi.analysis.estimate as estimate_module

        def spy(series, spec, *args, **kwargs):
            raise self._Built(spec)
        monkeypatch.setattr(estimate_module, 'plan_by_offsets', spy)
        with pytest.raises(self._Built) as caught:
            call()
        return caught.value.args[0]

    @pytest.fixture
    def xy(self):
        rng = np.random.default_rng(0)
        return rng.normal(size=(200, 2)).astype('float32'), rng.normal(size=(200, 2)).astype('float32')

    def test_active_information_storage(self, monkeypatch, xy):
        printed = {'A': _past('x', 6), 'B': [('x', 0)]}
        assert QUANTITIES['active_information_storage'].offsets(6) == printed
        assert self._spec_used(monkeypatch, lambda: nmi.active_information_storage(xy[0], history_window=6)) == printed

    def test_predictive_information(self, monkeypatch, xy):
        printed = {'A': _past('x', 6), 'B': [('x', s) for s in range(0, 6)]}
        assert self._spec_used(monkeypatch, lambda: nmi.predictive_information(xy[0], history_window=6)) == printed

    def test_cross_predictive_information(self, monkeypatch, xy):
        printed = {'A': _past('x', 6), 'B': [('y', s) for s in range(0, 6)]}
        assert self._spec_used(monkeypatch, lambda: nmi.cross_predictive_information(source=xy[0], target=xy[1], history_window=6)) == printed

    def test_mi_rate(self, monkeypatch, xy):
        w, h = 5, 4
        printed = {'A': [('x', s) for s in range(-w, w + 1)], 'B': [('y', 0)],
                   'C': [('y', s) for s in range(-h, 0)]}
        assert self._spec_used(monkeypatch, lambda: nmi.mi_rate(*xy, history_window=h, half_window_x=w)) == printed

    def test_instantaneous_exchange(self, monkeypatch, xy):
        k = 6
        printed = {'A': [('x', 0)], 'B': [('y', 0)],
                   'C': [('x', s) for s in range(-k, 0)] + [('y', s) for s in range(-k, 0)]}
        assert self._spec_used(monkeypatch, lambda: nmi.instantaneous_exchange(*xy, history_window=k)) == printed

    def test_directed_information_rate(self, monkeypatch, xy):
        k = 6
        printed = {'A': [('x', s) for s in range(-k, 1)], 'B': [('y', 0)],
                   'C': [('y', s) for s in range(-k, 0)]}
        assert self._spec_used(monkeypatch, lambda: nmi.directed_information_rate(source=xy[0], target=xy[1], history_window=k)) == printed

    def test_transfer_entropy(self):
        from neural_mi.analysis.quantity import te_spec
        k = 6
        assert te_spec(k) == {'A': _past('x', k), 'B': [('y', 0)], 'C': _past('y', k)}
        assert te_spec(k, source='y', target='x', conditioned_on_w=True) == {
            'A': _past('y', k), 'B': [('x', 0)], 'C': _past('x', k) + _past('w', k)}


class TestBuilderBehaviour:

    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(1)
        return {'x': rng.normal(size=(100, 2)).astype('float32'),
                'y': rng.normal(size=(100, 3)).astype('float32')}

    def test_valid_count_is_the_offset_span(self, data):
        a, b, c = build_offset_arrays(
            data, {'A': [('x', s) for s in range(-10, 0)], 'B': [('x', 3)]})
        n = len(a)
        assert n == 100 - 10 - 3
        assert a.shape == (n, 2, 10) and b.shape == (n, 2, 1)

    def test_channels_concatenate_across_processes(self, data):
        a, _, _ = build_offset_arrays(
            data, {'A': [('x', -1), ('y', -1)], 'B': [('x', 0)]})
        assert a.shape[1] == 2 + 3

    def test_one_dimensional_input_is_promoted(self):
        a, b, _ = build_offset_arrays(
            {'x': np.arange(50, dtype='float32')},
            {'A': [('x', -1)], 'B': [('x', 0)]})
        assert a.shape == (49, 1, 1)

    def test_ragged_group_raises_with_counts(self, data):
        with pytest.raises(ValueError, match="different offset counts"):
            build_offset_arrays(
                data, {'A': [('x', 0)], 'B': [('y', 0)],
                       'C': [('x', -1), ('y', -3), ('y', -2), ('y', -1)]})

    def test_unknown_process_is_named(self, data):
        with pytest.raises(ValueError, match="data provides only"):
            build_offset_arrays(data, {'A': [('z', 0)], 'B': [('y', 0)]})

    def test_mismatched_lengths_rejected(self):
        with pytest.raises(ValueError, match="Every signal must have the same number of samples"):
            build_offset_arrays({'x': np.zeros((50, 1)), 'y': np.zeros((40, 1))},
                                {'A': [('x', 0)], 'B': [('y', 0)]})

    def test_offsets_wider_than_the_series_rejected(self, data):
        with pytest.raises(ValueError, match="leave no row in a series of"):
            build_offset_arrays(data, {'A': [('x', -200)], 'B': [('x', 0)]})

    def test_missing_group_keys_rejected(self, data):
        with pytest.raises(ValueError, match="both 'A' and 'B'"):
            build_offset_arrays(data, {'A': [('x', 0)]})


class TestBuilderEndToEnd:
    """The spec path must actually estimate, not merely produce arrays."""

    def test_spec_built_arrays_estimate_a_positive_quantity(self):
        import neural_mi as nmi
        o = LatentGaussian.shared(n_channels={'x': 3, 'y': 3}, latent_dim=2, phi=0.9, seed=0)
        data = o.sample(n_samples=4000, seed=0)
        k = 8
        spec = {'A': [('x', s) for s in range(-k, 0)], 'B': [('x', 0)]}
        a, b, c = build_offset_arrays(data, spec)
        exact = o.exact(spec['A'], spec['B'])

        result = nmi.mi(a, b, model=nmi.Model(embedding_dim=8, hidden_dim=32, n_layers=2),
                        training=nmi.Training(max_epochs=20, patience=10, batch_size=128), n_workers=1, seed=0,
                        show_progress=False)
        assert np.isfinite(result.estimate)
        # A lower-bound estimator on a short run should land below the exact
        # value while still finding a clearly positive dependence.
        assert 0.05 < result.estimate < exact * 1.5


class TestBuildOffsetArraysStride:
    """``stride`` thins the shared reference positions, never the offsets.

    Striding each offset independently instead would shift the groups relative
    to each other, which no shape check would notice.
    """

    @staticmethod
    def _data(T=60):
        # process 'x' carries its own time index, so a value names its source row
        return {'x': np.arange(T, dtype=np.float32).reshape(T, 1),
                'y': np.arange(T, dtype=np.float32).reshape(T, 1) + 1000.0}

    def test_stride_one_is_unchanged(self):
        data = self._data()
        spec = {'A': [('x', -2), ('x', -1)], 'B': [('y', 0)]}
        a1, b1, _ = build_offset_arrays(data, spec)
        a2, b2, _ = build_offset_arrays(data, spec, stride=1)
        assert len(a1) == len(a2)
        assert torch.equal(a1, a2) and torch.equal(b1, b2)

    @pytest.mark.parametrize("stride", [1, 2, 3, 4])
    def test_groups_stay_on_the_same_reference_positions(self, stride):
        data = self._data()
        spec = {'A': [('x', -2)], 'B': [('y', 0)], 'C': [('x', -1)]}
        a, b, c = build_offset_arrays(data, spec, stride=stride)
        n = len(a)
        assert a.shape[0] == b.shape[0] == c.shape[0] == n
        for i in range(n):
            ref = float(b[i, 0, 0]) - 1000.0          # B sits at offset 0
            assert float(a[i, 0, 0]) == ref - 2
            assert float(c[i, 0, 0]) == ref - 1
            assert ref == 2 + i * stride              # first valid ref is -lo = 2

    def test_row_count(self):
        data = self._data(T=60)
        spec = {'A': [('x', -2)], 'B': [('y', 0)]}
        # 58 reference positions (-lo = 2 consumed at the start)
        assert len(build_offset_arrays(data, spec, stride=1)[0]) == 58
        assert len(build_offset_arrays(data, spec, stride=2)[0]) == 29
        assert len(build_offset_arrays(data, spec, stride=5)[0]) == 12

    @pytest.mark.parametrize("bad", [0, -1, 0.5, 'two'])
    def test_rejects_a_bad_stride(self, bad):
        with pytest.raises((TypeError, ValueError), match=r"build_offset_arrays\(stride=\.\.\.\) must be a whole number"):
            build_offset_arrays(self._data(), {'A': [('x', -1)], 'B': [('y', 0)]},
                                stride=bad)
