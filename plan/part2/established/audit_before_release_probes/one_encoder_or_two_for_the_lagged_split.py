"""``dimensionality(x, channel_split_method='lagged')`` with one encoder for both sides and with one for each. The 8
channels read 1, 2 or 3 factors with random weights, and each factor has a correlation of 0.9 between two samples. The
two sides are the same channels at two times, so they read the factors with the same weights. Each call has 2 restarts.
A tuple has the number of factors, the reported dimension and the plateau of the curve in bits. The dimension 8 is the
size of the reference.

Output on 29 Dec 2026, after the step F-178:

    1200 samples, one encoder [(1, 1, 1.18), (1, 2, 1.0), (1, 1, 0.96), (2, 3, 2.07), (2, 5, 2.08), (2, 3, 2.06),
        (3, 5, 2.5), (3, 5, 2.67), (3, 5, 2.68)]
    1200 samples, an encoder for each side [(1, 8, 1.11), (1, 8, 0.91), (1, 8, 0.94), (2, 3, 1.92), (2, 3, 1.99),
        (2, 3, 1.73), (3, 6, 2.52), (3, 5, 2.6), (3, 5, 2.17)]
    5000 samples, one encoder [(1, 1, 1.05), (1, 1, 1.13), (1, 1, 1.09)]
    5000 samples, an encoder for each side [(1, 2, 1.06), (1, 2, 1.17), (1, 1, 1.1)]
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import neural_mi as nmi

TRAINING = {1200: nmi.Training(max_epochs=150, patience=30, batch_size=128, learning_rate=.002),
            5000: nmi.Training(max_epochs=60, patience=20, batch_size=256, learning_rate=.002)}


def one(job):
    n, n_factors, seed, shared = job
    warnings.simplefilter('ignore')
    rng = np.random.default_rng(900 + seed)
    factors, steps = np.zeros((n, n_factors)), rng.normal(size=(n, n_factors))
    for t in range(1, n):
        factors[t] = .9 * factors[t - 1] + np.sqrt(1 - .81) * steps[t]
    weights = rng.normal(size=(n_factors, 8))
    x = 1.5 * factors @ (weights / np.linalg.norm(weights, axis=0)) + .5 * rng.normal(size=(n, 8))
    result = nmi.dimensionality(x, channel_split_method='lagged', temporal_lag=1, seed=seed, device='cpu',
                                show_progress=False, embedding_dims=range(1, n_factors + 4), reference_dim=8,
                                n_restarts=2, model=nmi.Model(hidden_dim=64, use_shared_encoder=shared),
                                training=TRAINING[n])
    return result.get('dimension_at_most'), round(result.details[0]['plateau_mi'][0], 2)


if __name__ == '__main__':
    jobs = [(n, n_factors, seed, shared) for n, factors in ((1200, (1, 2, 3)), (5000, (1,))) for n_factors in factors
            for seed in (1, 2, 3) for shared in (True, False)]
    with ProcessPoolExecutor(9) as pool:
        found = dict(zip(jobs, pool.map(one, jobs)))
    for n in (1200, 5000):
        for shared, words in ((True, 'one encoder'), (False, 'an encoder for each side')):
            print(f'{n} samples, {words}', [(job[1], *found[job]) for job in jobs if (job[0], job[3]) == (n, shared)])
