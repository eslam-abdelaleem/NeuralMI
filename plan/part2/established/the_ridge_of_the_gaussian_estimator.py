"""The value of the Gaussian estimator at several values of `ridge_fraction`, in bits.

The estimator adds `ridge_fraction` to the diagonal of the correlation matrix of the rows. The part "The ridge of the
Gaussian estimator" of `plan/part2/7_audit_before_release.md` uses the numbers of this script. Each number is the mean
of three seeds. The reference of a transfer entropy is a regression by least squares on the same rows, and the exact
value follows from the covariance of the process. The reference of an MI is the estimate without a ridge after the
redundant channels are removed. Run the script from the root of the repository with
`python plan/part2/established/the_ridge_of_the_gaussian_estimator.py`. It takes about 10 seconds.

After the step F-138 it prints:

    Transfer entropy, 20,000 samples                                                        reference    1e-06    1e-08    1e-10    1e-12    1e-13        0
    oscillations of 16 Hz at 1000 samples per second, coupling 0.002, exact 0.0020             0.0020   0.0020   0.0020   0.0020   0.0020   0.0020   0.0020
    oscillations of 16 Hz at 1000 samples per second, coupling 0, exact 0.0000                 0.0001   0.0001   0.0001   0.0001   0.0001   0.0001   0.0001
    oscillations of 8 Hz at 1000 samples per second, coupling 0.002, exact 0.0253              0.0265   0.0452   0.0267   0.0265   0.0265   0.0265   0.0265
    oscillations of 8 Hz at 1000 samples per second, coupling 0, exact 0.0000                  0.0001   0.0016   0.0001   0.0001   0.0001   0.0001   0.0001
    oscillations of 3 Hz at 1000 samples per second, coupling 0.002, exact 0.2286              0.2479   0.0072   0.2059   0.2583   0.2480   0.2479   0.2479
    oscillations of 3 Hz at 1000 samples per second, coupling 0, exact 0.0000                  0.0001   0.0069   0.0002   0.0001   0.0001   0.0001   0.0001
    signals filtered to 4 to 8 Hz at 1000 samples per second, history of 10 samples            0.1791   0.0204   0.1001   0.1770   0.1791   0.1791   0.1791
    signals filtered to 4 to 8 Hz at 250 samples per second, history of 10 samples             0.4621   0.3600   0.4562   0.4620   0.4621   0.4621   0.4621
    MI of 8 and 4 channels, 5000 rows                                                       reference    1e-06    1e-08    1e-10    1e-12    1e-13        0
    one channel twice                                                                          1.8251   1.8251   1.8251   1.8251   1.8251   1.8251      nan
    common average removed on each side                                                        1.6953   1.6953   1.6953   1.6953   1.6953   1.6953      nan
    MI of two independent signals, 2000 windows of 50 samples, exact 0                      reference    1e-06    1e-08    1e-10    1e-12    1e-13        0
    signals filtered to 4 to 8 Hz at 1000 samples per second                                   0.0000   0.3332   0.6870   0.8796   0.9432   0.9462   0.9465
    white noise                                                                                0.0000   0.9211   0.9211   0.9211   0.9211   0.9211   0.9211
    MI of many channels                                                                     reference    1e-06    1e-08    1e-10    1e-12    1e-13        0
    64 and 64 channels, 2000 rows, common average removed on each side                         6.0573   6.0573   6.0573   6.0573   6.0573   6.0575      nan
    the same after 10,000 is added to every value                                              6.0573   6.0577   6.0804   6.1010   6.1014   6.1014   6.1014
    200 and 200 channels that are mixtures of 20 signals, 6000 rows                           10.1156  10.1156  10.1156  10.1157  10.1162  10.1214      nan
    Signals with a mean of 100 standard deviations                                          reference    1e-06    1e-08    1e-10    1e-12    1e-13        0
    two independent signals interpolated from 100 to 1000 per second, windows of 50, mean 0    0.0000   0.1470   0.1470   0.1470   0.1472   0.1488      nan
    the same with a mean of 100 standard deviations                                            0.0000   0.1470   0.1471   0.1631   1.2097   1.6076   1.6671
    the same with channel_transform='std'                                                      0.0000   0.1470   0.1470   0.1470   0.1472   0.1490      nan
    200 and 200 channels that are mixtures of 20 signals, mean of 100 standard deviations     10.0470  10.0470  10.0474  10.0955  13.4903  14.7750  14.9660
    the same with channel_transform='std'                                                     10.0470  10.0470  10.0470  10.0470  10.0475  10.0526      nan

The step F-138 made 1e-12 the default and computes the determinants from the rows. Before it they came from the
correlation matrix. The last part of the output was not there yet. Of the other values, four were different. The line
of 200 channels gave 10.1200 at 1e-12 and 10.4059 at 1e-13. At 1e-13 the common average of 8 and 4 channels gave
1.6951 and the one of 64 and 64 channels gave 6.0577.
"""
import warnings

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.signal import butter, sosfilt

import neural_mi as nmi

RIDGES = (1e-6, 1e-8, 1e-10, 1e-12, 1e-13, 0)
SEEDS = 3
N = 20000


def value(function, ridge, *signals, **settings):
    """The estimate of a call, or NaN where the call stops."""
    try:
        return function(*signals, estimator=nmi.Estimator('gaussian', ridge_fraction=ridge), seed=0,
                        show_progress=False, **settings).estimate
    except ValueError:
        return np.nan


def regression(x, y, history):
    """Half the logarithm of the ratio of the two residual variances that the Granger statistic compares."""
    x, y = x - x.mean(), y - y.mean()
    now = np.arange(history, len(x))
    own = np.stack([y[now - i] for i in range(1, history + 1)], axis=1)
    both = np.hstack([own, np.stack([x[now - i] for i in range(1, history + 1)], axis=1)])
    left = [np.var(y[now] - past @ np.linalg.lstsq(past, y[now], rcond=1e-15)[0]) for past in (own, both)]
    return 0.5 * np.log2(left[0] / left[1])


def oscillation(pole, angle, coupling):
    """The matrix of two oscillations as one step of a process of first order. X drives Y with the coupling, and the
    two share a part of their noise."""
    a, b = 2 * pole * np.cos(angle), -pole ** 2
    return np.array([[a, 0, b, 0], [coupling, a, 0, b], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)


NOISE = np.array([[1.0, 0.6], [0.6, 1.0]])


def exact_transfer(step, history):
    """The transfer entropy from X to Y of the process, from its covariance at every lag."""
    noise = np.zeros((4, 4))
    noise[:2, :2] = NOISE
    at_lag = [solve_discrete_lyapunov(step, noise)]
    for _ in range(history):
        at_lag.append(step @ at_lag[-1])

    def left(columns):
        """The variance of Y that the past of the given columns does not predict."""
        past = [(c, i) for c in columns for i in range(1, history + 1)]
        among = np.array([[at_lag[j - i][c, d] if j >= i else at_lag[i - j][d, c] for d, j in past] for c, i in past])
        with_now = np.array([at_lag[i][1, c] for c, i in past])
        return at_lag[0][1, 1] - with_now @ np.linalg.solve(among, with_now)

    return 0.5 * np.log2(left([1]) / left([1, 0]))


def draw(step, rng, n=N, before=5000):
    noise = rng.standard_normal((n + before, 2)) @ np.linalg.cholesky(NOISE).T
    state, out = np.zeros(4), np.zeros((n + before, 2))
    for i, e in enumerate(noise):
        state = step @ state
        state[:2] += e
        out[i] = state[:2]
    return out[before:].T


def filtered(rng, rate, n):
    """White noise behind a Butterworth filter of second order that passes 4 to 8 Hz."""
    return sosfilt(butter(2, (4, 8), 'bandpass', fs=rate, output='sos'), rng.standard_normal(n + 3000))[3000:]


def line(name, results):
    """Prints the mean over the seeds. A result is the reference and one value for each ridge."""
    print(name.ljust(88) + ''.join(f'{v:9.4f}' for v in np.mean(results, axis=0)))


def columns(first, ridges=RIDGES):
    print(first.ljust(88) + 'reference'.rjust(9) + ''.join(f'{r:9g}' for r in ridges))


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    columns('Transfer entropy, 20,000 samples')
    for hertz, pole, angle in ((16, 0.98, 0.1), (8, 0.995, 0.05), (3, 0.998, 0.02)):
        for coupling in (0.002, 0.0):
            step, results = oscillation(pole, angle, coupling), []
            for seed in range(SEEDS):
                x, y = draw(step, np.random.default_rng(seed))
                results.append([regression(x, y, 3)] + [value(nmi.transfer_entropy, r, source=x, target=y,
                                                              history_window=3) for r in RIDGES])
            line(f'oscillations of {hertz} Hz at 1000 samples per second, coupling {coupling:g}, exact '
                 f'{abs(exact_transfer(step, 3)):.4f}', results)
    for rate in (1000, 250):
        results = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            late = rate // 100
            band, own = filtered(rng, rate, N + late), filtered(rng, rate, N)
            x, y = band[late:], band[:N] + own
            results.append([regression(x, y, 10)] + [value(nmi.transfer_entropy, r, source=x, target=y,
                                                           history_window=10) for r in RIDGES])
        line(f'signals filtered to 4 to 8 Hz at {rate} samples per second, history of 10 samples', results)

    columns('MI of 8 and 4 channels, 5000 rows')
    twice, averaged = [], []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((5000, 2))
        x, y = (z @ rng.standard_normal((2, p)) + rng.standard_normal((5000, p)) for p in (8, 4))
        twice.append([value(nmi.mi, 0, x, y)] + [value(nmi.mi, r, np.hstack([x, x[:, :1]]), y) for r in RIDGES])
        x, y = (a - a.mean(1, keepdims=True) for a in (x, y))
        averaged.append([value(nmi.mi, 0, x[:, 1:], y[:, 1:])] + [value(nmi.mi, r, x, y) for r in RIDGES])
    line('one channel twice', twice)
    line('common average removed on each side', averaged)

    columns('MI of two independent signals, 2000 windows of 50 samples, exact 0')
    for name, signal in (('signals filtered to 4 to 8 Hz at 1000 samples per second',
                          lambda rng: filtered(rng, 1000, 100000)),
                         ('white noise', lambda rng: rng.standard_normal(100000))):
        results = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            x, y = signal(rng), signal(rng)
            results.append([0.0] + [value(nmi.mi, r, x, y, window_size=50) for r in RIDGES])
        line(name, results)

    columns('MI of many channels')
    plain, moved, wide = [], [], []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((2000, 3))
        x, y = (z @ rng.standard_normal((3, 64)) + 2 * rng.standard_normal((2000, 64)) for _ in range(2))
        x, y = (a - a.mean(1, keepdims=True) for a in (x, y))
        reference = value(nmi.mi, 0, x[:, 1:], y[:, 1:])
        plain.append([reference] + [value(nmi.mi, r, x, y) for r in RIDGES])
        moved.append([reference] + [value(nmi.mi, r, x + 1e4, y + 1e4) for r in RIDGES])
        z = rng.standard_normal((6000, 20))
        noisy = z + rng.standard_normal((6000, 20))
        x, y = z @ rng.standard_normal((20, 200)), noisy @ rng.standard_normal((20, 200))
        wide.append([value(nmi.mi, 0, z, noisy)] + [value(nmi.mi, r, x, y) for r in RIDGES])
    line('64 and 64 channels, 2000 rows, common average removed on each side', plain)
    line('the same after 10,000 is added to every value', moved)
    line('200 and 200 channels that are mixtures of 20 signals, 6000 rows', wide)

    columns('Signals with a mean of 100 standard deviations')
    std = nmi.Preprocessing(channel_transform='std')
    lines, mixtures = {'mean 0': [], 'mean 100': [], 'mean 100, std': []}, {'mean 100': [], 'mean 100, std': []}
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        coarse, fine = np.arange(6000) / 100, np.arange(59900) / 1000
        walks = (np.cumsum(rng.standard_normal(6000)) for _ in range(2))
        x, y = (np.interp(fine, coarse, (w - w.mean()) / w.std()) for w in walks)
        z = rng.standard_normal((6000, 20))
        noisy = z + rng.standard_normal((6000, 20))
        many = [a / a.std(axis=0) for a in (z @ rng.standard_normal((20, 200)), noisy @ rng.standard_normal((20, 200)))]
        reference = value(nmi.mi, 0, z, noisy)
        for name, mean, settings in (('mean 0', 0, {}), ('mean 100', 100, {}), ('mean 100, std', 100, dict(preprocessing=std))):
            lines[name].append([0.0] + [value(nmi.mi, r, x + mean, y + mean, window_size=50, **settings) for r in RIDGES])
            if name in mixtures:
                mixtures[name].append([reference] + [value(nmi.mi, r, *(a + mean for a in many), **settings) for r in RIDGES])
    line('two independent signals interpolated from 100 to 1000 per second, windows of 50, mean 0', lines['mean 0'])
    line('the same with a mean of 100 standard deviations', lines['mean 100'])
    line("the same with channel_transform='std'", lines['mean 100, std'])
    line('200 and 200 channels that are mixtures of 20 signals, mean of 100 standard deviations', mixtures['mean 100'])
    line("the same with channel_transform='std'", mixtures['mean 100, std'])
