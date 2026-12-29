"""How often the interval ``estimate`` plus or minus a half-width at 68 % contains the exact MI of a rigorous call.
Each line has 240 recordings.

Output on 28 Dec 2026, after the steps of the final check:

    gaussian, 1 channels, 800 rows: exact 0.180 bits, spread of the estimate 0.0261 | estimate_error 0.0153,
        contains it in 0.41 | estimate_prediction_error 0.0272, contains it in 0.68
    gaussian, 3 channels, 1300 rows: exact 0.540 bits, spread of the estimate 0.0317 | estimate_error 0.0208,
        contains it in 0.53 | estimate_prediction_error 0.0369, contains it in 0.73
    ksg, 1 channels, 800 rows: exact 0.180 bits, spread of the estimate 0.0390 | estimate_error 0.0235,
        contains it in 0.41 | estimate_prediction_error 0.0416, contains it in 0.70
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import neural_mi as nmi

RHO = 0.47


def one(job):
    kind, n_channels, n_rows, seed = job
    warnings.simplefilter('ignore')
    rng = np.random.default_rng(90000 + seed)
    x = rng.normal(size=(n_rows, n_channels))
    y = RHO * x + np.sqrt(1 - RHO ** 2) * rng.normal(size=(n_rows, n_channels))
    r = nmi.mi(x, y, estimator=nmi.Estimator(kind), rigorous=True, seed=seed, show_progress=False)
    exact = -0.5 * n_channels * np.log2(1 - RHO ** 2)
    return r.estimate - exact, r.get('estimate_error'), r.get('estimate_prediction_error')


if __name__ == '__main__':
    with ProcessPoolExecutor(8) as pool:
        for kind, n_channels, n_rows in (('gaussian', 1, 800), ('gaussian', 3, 1300), ('ksg', 1, 800)):
            jobs = [(kind, n_channels, n_rows, seed) for seed in range(240)]
            error, *widths = np.array(list(pool.map(one, jobs, chunksize=10))).T
            print(f'{kind}, {n_channels} channels, {n_rows} rows: exact '
                  f'{-0.5 * n_channels * np.log2(1 - RHO ** 2):.3f} bits, spread of the estimate {error.std():.4f} | '
                  + ' | '.join(f'{name} {width.mean():.4f}, contains it in {np.mean(abs(error) <= width):.2f}'
                               for name, width in zip(('estimate_error', 'estimate_prediction_error'), widths)))
