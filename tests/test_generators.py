# tests/test_generators.py
"""The generators of ``nmi.generators``: data whose information is known exactly.

``tests/test_known_answers.py`` compares the estimators with these exact values.
"""
import numpy as np
import pytest

import neural_mi as nmi
from tests.helpers import GAUSSIAN, KSG, quietly

G = nmi.generators
PAST = [-2, -1]


def flat(data):
    """The numbers of a data set in one list. A data set is an array, a list of spike trains or a dictionary."""
    if isinstance(data, dict):
        data = list(data.values())
    return np.concatenate([flat(d) for d in data]) if isinstance(data, (list, tuple)) else np.asarray(data).ravel()


@pytest.mark.parametrize('draw', [
    lambda s: G.generate_correlated_gaussians(200, 2, 1.0, seed=s),
    lambda s: G.generate_nonlinear_from_latent(200, 4, 2, 1.0, seed=s),
    lambda s: G.generate_xor_pair(200, seed=s), lambda s: G.generate_lagged_pair(200, lag=3, seed=s),
    lambda s: G.generate_categorical_pair(200, seed=s), lambda s: G.generate_spike_pair(100, seed=s),
    lambda s: G.generate_windowed_oscillatory(50, seed=s), lambda s: G.generate_windowed_multichannel(50, seed=s),
    lambda s: G.generate_shared_latent_gaussian(200, seed=s)],
    ids=['gaussians', 'nonlinear', 'xor', 'lagged', 'labels', 'spikes', 'oscillations', 'channels', 'latents'])
def test_the_seed_sets_the_data(draw):
    first, same, other = (draw(s)[0] for s in (0, 0, 1))
    np.testing.assert_array_equal(flat(first), flat(same))
    assert len(flat(first)) != len(flat(other)) or not np.array_equal(flat(first), flat(other))


class TestTheInformationThatAGeneratorStates:
    def test_correlated_gaussians(self):
        x, y, mi = G.generate_correlated_gaussians(20000, 3, 2.0, seed=0)
        assert mi == 2.0 and nmi.mi(x, y, **GAUSSIAN).estimate == pytest.approx(2.0, rel=0.03)

    def test_latents_behind_a_network(self):
        """The channels are functions of the latents, so they have the information of the latents."""
        x, y, mi, latents_x, latents_y = G.generate_nonlinear_from_latent(20000, 8, 2, 1.5, return_latents=True, seed=0)
        assert x.shape == (20000, 8)
        assert nmi.mi(latents_x, latents_y, **GAUSSIAN).estimate == pytest.approx(mi, rel=0.03)

    def test_an_exclusive_or(self):
        x, y, mi = G.generate_xor_pair(3000, noise=0.1, seed=0)
        assert 0.7 < quietly(nmi.mi, x, y, **KSG).estimate < mi + 0.05
        assert quietly(nmi.mi, x[:, :1], y, **KSG).estimate < 0.05

    def test_a_pair_with_a_lag(self):
        x, y, mi = G.generate_lagged_pair(20000, lag=7, seed=0)[:3]
        assert nmi.mi(x, y, lag=7, **GAUSSIAN).estimate == pytest.approx(mi, rel=0.05)

    def test_labels(self):
        """The counts of the pairs of labels give the information of the sample."""
        x, y, mi = G.generate_categorical_pair(50000, n_categories=3, agreement=0.8, seed=0)
        table = np.zeros((3, 3))
        np.add.at(table, (np.asarray(x).ravel().astype(int), np.asarray(y).ravel().astype(int)), 1)
        assert G.pmf_mi_bits(table / table.sum()) == pytest.approx(mi, abs=0.02)

    @pytest.mark.parametrize('coding', ['count', 'timing'])
    def test_spikes(self, coding):
        """The number of spikes in a window has the information with one coding and none with the other."""
        x, y, mi = G.generate_spike_pair(3000, n_channels=2, coding=coding, seed=0)
        counts = [sum(np.histogram(train, np.arange(3001))[0] for train in trains) for trains in (x, y)]
        correlation = np.corrcoef(*counts)[0, 1]
        assert mi > 0.3 and (correlation > 0.5 if coding == 'count' else abs(correlation) < 0.1)


class TestTheModelOfSharedLatents:
    """``LatentGaussian.exact`` gives the information between any groups of channels and time steps."""
    MODEL = G.LatentGaussian.shared(n_channels={'x': 2, 'y': 2, 'w': 1}, latent_dim=2, phi=0.8, noise=0.7, seed=0)

    def exact(self, a, b, c=()):
        return self.MODEL.exact(list(a), list(b), list(c))

    def test_two_readouts_of_one_latent_have_the_information_of_their_correlation(self):
        model = G.LatentGaussian(Phi=[[0.0]], proj={'x': np.ones((1, 1)), 'y': np.ones((1, 1))}, noise=0.5)
        assert model.exact([('x', 0)], [('y', 0)]) == pytest.approx(-0.5 * np.log2(1 - 0.8 ** 2))

    def test_the_chain_rule(self):
        x, y, w = [('x', 0)], [('y', 0)], [('w', 0)]
        assert self.exact(x + w, y) == pytest.approx(self.exact(w, y) + self.exact(x, y, w))

    def test_directed_information_is_transfer_and_exchange(self):
        x_past, y_past = [('x', t) for t in PAST], [('y', t) for t in PAST]
        assert (self.exact(x_past + [('x', 0)], [('y', 0)], y_past) == pytest.approx(
            self.exact(x_past, [('y', 0)], y_past) + self.exact([('x', 0)], [('y', 0)], x_past + y_past)))

    def test_the_rate_is_the_growth_of_the_information_with_the_window(self):
        rate = self.MODEL.mi_rate()
        assert self.MODEL.block_mi(41) - self.MODEL.block_mi(40) == pytest.approx(rate, rel=1e-6)
        assert self.MODEL.affine_fit(20, 40)[0] == pytest.approx(rate, rel=1e-4)

    def test_storage_and_transfer_with_and_without_a_limit_of_the_history(self):
        few, many, all_ = (self.MODEL.storage_transfer('y', 'x', k=k) for k in (1, 30, None))
        assert few[0] < many[0] == pytest.approx(all_[0], rel=1e-4) and many[1] == pytest.approx(all_[1], rel=1e-3)
        assert few == pytest.approx((self.exact([('y', -1)], [('y', 0)]),
                                     self.exact([('x', -1)], [('y', 0)], [('y', -1)])))

    def test_a_sample_has_the_covariance_of_the_model(self):
        data = self.MODEL.sample(50000, seed=0)
        assert (nmi.mi(data['x'], data['y'], **GAUSSIAN).estimate
                == pytest.approx(self.exact([('x', 0)], [('y', 0)]), rel=0.05))

    def test_a_sample_is_independent_of_the_model_that_has_its_seed(self):
        """The first value of the latent has a mean of 0 over many models, in the direction of the readout."""
        first = []
        for seed in range(300):
            model = G.LatentGaussian.shared(n_channels={'x': 1}, latent_dim=1, seed=seed)
            latent = model.sample(1, burn=0, seed=seed, return_latents=True)[1]
            first.append(np.sign(model.proj['x'][0, 0]) * latent[0, 0])
        assert abs(np.mean(first)) < 0.2 * np.std(first)

    @pytest.mark.parametrize('call, words', [
        (lambda m: m.exact([('z', 0)], [('y', 0)]), "It is 'z'"),
        (lambda m: m.exact([], [('y', 0)]), 'at least one'),
        (lambda m: G.LatentGaussian.shared(phi=1.0), 'phi=')],
        ids=['an unknown signal', 'an empty group', 'no decay'])
    def test_what_it_refuses(self, call, words):
        with pytest.raises(ValueError, match=words):
            call(self.MODEL)


def test_a_value_without_a_meaning_is_refused():
    with pytest.raises(ValueError, match=r'\(mi=...\) must be a number of at least 0'):
        G.generate_correlated_gaussians(100, 2, -1.0)
    with pytest.raises(ValueError, match='agreement'):
        G.generate_categorical_pair(100, agreement=1.5)
