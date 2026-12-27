# tests/test_gaussian_estimator.py
"""The Gaussian estimator: the information between Gaussian variables that have the
covariance of the rows. It trains nothing, so it gives the cheap linear answer beside a trained estimate."""
import warnings

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.analysis.quantity import te_spec
from neural_mi.estimators.gaussian import gaussian_cmi, gaussian_mi
from neural_mi.generators.oracle import LatentGaussian

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False, verbose=False)
ORACLE = LatentGaussian.shared(n_channels={'x': 2, 'y': 2, 'w': 1}, latent_dim=1, phi=0.9, coupling=1.0, seed=0)
# At 100000 samples the estimate of the oracle spreads by about 0.001 bits over seeds (its spread was
# 0.0007 bits at 200000 samples and 0.0046 bits at 20000), so 0.005 bits is several times that spread.
TOLERANCE = 0.005


def _quietly(call):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call()


@pytest.fixture(scope='module')
def sample():
    return ORACLE.sample(100000, seed=0)


def test_one_channel_gives_minus_half_log_one_minus_r_squared():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50000, 1))
    y = 0.6 * x + 0.8 * rng.standard_normal((50000, 1))
    r = np.corrcoef(x[:, 0], y[:, 0])[0, 1]
    assert gaussian_mi(x, y) == pytest.approx(-0.5 * np.log(1 - r ** 2), rel=1e-4)


def test_the_conditional_form_follows_the_chain_rule():
    """I(X,Z; Y) = I(Z; Y) + I(X; Y | Z) holds exactly for the Gaussian values."""
    rng = np.random.default_rng(1)
    z = rng.standard_normal((4000, 1))
    x = z + rng.standard_normal((4000, 2))
    y = x[:, :1] + z + rng.standard_normal((4000, 1))
    joint = gaussian_mi(np.hstack([x, z]), y, ridge_fraction=0.0)
    assert joint == pytest.approx(gaussian_mi(z, y, ridge_fraction=0.0) + gaussian_cmi(x, y, z, ridge_fraction=0.0))


@pytest.mark.parametrize('quantity', ['mi', 'conditional_mi', 'transfer_entropy'])
def test_the_estimate_of_the_oracle_is_its_exact_value(sample, quantity):
    if quantity == 'mi':
        result = _quietly(lambda: nmi.mi(sample['x'], sample['y'], **GAUSSIAN))
        exact = ORACLE.exact([('x', 0)], [('y', 0)])
    elif quantity == 'conditional_mi':
        result = _quietly(lambda: nmi.conditional_mi(sample['x'], sample['y'], given=sample['w'], **GAUSSIAN))
        exact = ORACLE.exact([('x', 0)], [('y', 0)], [('w', 0)])
    else:
        result = _quietly(lambda: nmi.transfer_entropy(source=sample['x'], target=sample['y'], history_window=2,
                                                       **GAUSSIAN))
        spec = te_spec(2)
        exact = ORACLE.exact(spec['A'], spec['B'], spec['C'])
    assert result.estimate == pytest.approx(exact, abs=TOLERANCE)


def test_a_list_of_lags_gives_the_cross_correlation_function_in_bits(sample):
    result = _quietly(lambda: nmi.mi(sample['x'], sample['y'], lag=range(-3, 4), **GAUSSIAN))
    curve = result.dataframe['estimate_mean'].tolist()
    assert len(curve) == 7 and int(np.argmax(curve)) == 3


def test_a_grid_runs_a_trained_and_the_gaussian_estimator_on_the_same_rows(sample):
    x, y = sample['x'][:2000], sample['y'][:2000]
    result = _quietly(lambda: nmi.mi(x, y, sweep_grid={'estimator': ['smile', 'gaussian']},
                                     training=nmi.Training(max_epochs=2), seed=0, show_progress=False))
    assert result.dataframe['estimator'].tolist() == ['smile', 'gaussian']
    assert np.isfinite(result.dataframe['estimate_mean']).all()


def test_rows_not_more_numerous_than_their_dimensions_are_refused():
    x = np.random.default_rng(2).standard_normal((20, 3, 5))
    with pytest.raises(ValueError, match="needs more rows than the dimensions of a row"):
        _quietly(lambda: nmi.mi(x, x, **GAUSSIAN))


def test_few_rows_for_their_dimensions_warn():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((50, 4))
    with pytest.warns(UserWarning, match="Its value is then biased upward"):
        gaussian_mi(x, x + rng.standard_normal((50, 4)))


def test_padded_spike_times_warn():
    rng = np.random.default_rng(4)
    spikes = [np.sort(rng.uniform(0, 60, 300)) for _ in range(2)]
    with pytest.warns(UserWarning, match="padded to a common length"):
        nmi.mi(nmi.Spikes(spikes), nmi.Spikes([s[::-1].copy() for s in spikes]), window_size=1.0, **GAUSSIAN)


def test_behind_the_copula_transform_it_reads_a_heavy_tail():
    """The Gaussian-copula estimate: a monotone map with a heavy tail hides a Gaussian dependence of 0.750 bits,
    the value that the correlation of the samples gives."""
    rng = np.random.default_rng(1)
    z = rng.standard_normal(4000)
    x = z + 0.5 * rng.standard_normal(4000)
    y = z + 0.5 * rng.standard_normal(4000)
    exact = -0.5 * np.log2(1 - np.corrcoef(x, y)[0, 1] ** 2)
    heavy = np.exp(4 * x)[:, None].astype(np.float32)
    copula = _quietly(lambda: nmi.mi(heavy, y[:, None].astype(np.float32),
                                     preprocessing=nmi.Preprocessing(channel_transform='copula'), **GAUSSIAN))
    raw = _quietly(lambda: nmi.mi(heavy, y[:, None].astype(np.float32), **GAUSSIAN))
    assert copula.estimate == pytest.approx(exact, abs=0.03)
    assert raw.estimate < exact - 0.2


def test_a_copy_of_a_channel_leaves_the_value_unchanged_at_any_scale():
    """Every log-determinant reads a block of one ridged correlation matrix, so the ridge of the direction without
    variance cancels. A ridge sized by the variance of each block gave 0.20 nats for 0.35 and -4.06 nats with Y
    scaled by 100."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200000, 1))
    y = x + rng.standard_normal((200000, 1))
    alone = gaussian_mi(x, y)
    assert alone == pytest.approx(0.5 * np.log(2), abs=0.005)
    for copy, scale in ((x, 1.0), (x, 100.0), (x + 1e-12 * rng.standard_normal(x.shape), 1.0),
                        (np.ones_like(x), 1.0)):
        assert gaussian_mi(np.hstack([x, copy]), scale * y) == pytest.approx(alone, abs=1e-5)
    z = rng.standard_normal((200000, 1))
    a, b = z + rng.standard_normal(z.shape), z + rng.standard_normal(z.shape)
    assert gaussian_cmi(a, b, np.hstack([z, z])) == pytest.approx(gaussian_cmi(a, b, z), abs=1e-5)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_a_constant_channel_leaves_the_value_unchanged(dtype):
    """A channel of one value takes no part in the correlation, in 64 bits as in 32 bits. The mean of 2000 values
    of 0.1 in 64 bits is not 0.1, so such a channel has a standard deviation of 1.4e-17. An estimator that takes
    only a standard deviation of exactly zero as constant returns 6.56 nats for the independent rows below."""
    rng = np.random.default_rng(66)
    n = 2000
    a, b, c = (rng.standard_normal((n, 1)) for _ in range(3))
    constant = lambda value: np.full((n, 1), value)
    x, y, z = (np.hstack([part, constant(value)]).astype(dtype) for part, value in ((a, 0.1), (b, 0.3), (c, 0.7)))
    assert gaussian_mi(x, y) == pytest.approx(gaussian_mi(x[:, :1], y[:, :1]), abs=1e-9)
    assert gaussian_cmi(x, y, z) == pytest.approx(gaussian_cmi(x[:, :1], y[:, :1], z[:, :1]), abs=1e-9)
    dependent = np.hstack([a + b, constant(0.3)]).astype(dtype)
    assert gaussian_mi(x, dependent) == pytest.approx(gaussian_mi(x[:, :1], dependent[:, :1]), abs=1e-9)
    # Two signals that never vary share nothing.
    assert gaussian_mi(constant(0.7).astype(dtype), constant(0.3).astype(dtype)) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize('options, error, match', [
    ({'ridge_fraction': -1.0}, ValueError, r"nmi.Estimator\('gaussian', ridge_fraction=...\) must be a number of at least "
                                            r"0.0. It is -1.0."),
    ({'ridge_fraction': 'a'}, TypeError, r"nmi.Estimator\('gaussian', ridge_fraction=...\) must be a number of at least "
                                         r"0.0. It is 'a'."),
    ({'ridge_fraction': float('nan')}, ValueError, r"nmi.Estimator\('gaussian', ridge_fraction=...\) must be a finite "
                                                   r"number of at least 0.0. It is nan."),
    ({'warn_rows_per_dimension_below': 'a'}, TypeError, r"nmi.Estimator\('gaussian', warn_rows_per_dimension_below=...\) must be a number"),
])
def test_a_value_of_an_option_that_the_estimator_cannot_use_is_refused(options, error, match):
    """The one check of a value refuses a value of the wrong type, below its minimum or not finite before any
    work."""
    x = np.random.default_rng(0).standard_normal((500, 2))
    with pytest.raises(error, match=match):
        nmi.mi(x[:, :1], x[:, 1:], **dict(GAUSSIAN, estimator=nmi.Estimator('gaussian', **options)))


def test_the_estimator_refuses_a_value_of_an_option_when_it_is_called_directly():
    from neural_mi.estimators.gaussian import gaussian_mi
    x = np.random.default_rng(0).standard_normal((500, 2))
    with pytest.raises(ValueError, match=r"gaussian_mi\(ridge_fraction=...\) must be a number of at least 0.0. It is "
                                         r"-1.0."):
        gaussian_mi(x[:, :1], x[:, 1:], ridge_fraction=-1.0)


def test_a_singular_covariance_without_a_ridge_is_refused():
    x = np.random.default_rng(0).standard_normal((500, 1))
    with pytest.raises(ValueError, match="The covariance of the rows is singular"):
        gaussian_mi(np.hstack([x, x]), x + 1.0, ridge_fraction=0)
