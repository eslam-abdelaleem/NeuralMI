"""``dimensionality(x)`` on images of 6 x 6 pixels, with one encoder for both halves of an image and with an encoder for
each half. Each of 1 or 2 factors has a smooth pattern of its own over the image. Each call has 1200 images and 2
restarts. A tuple has the number of factors, the reported dimension and the plateau of the curve in bits.

Output on 29 Dec 2026, after the step F-178:

    horizontal | one encoder | (factors, dimension, plateau in bits) [(1, 3, 2.0), (1, 1, 1.94), (1, 1, 2.14), (2, 4,
        2.86), (2, 8, 4.33), (2, 2, 4.32)]
    horizontal | an encoder for each half | (factors, dimension, plateau in bits) [(1, 1, 1.81), (1, 8, 2.03), (1, 3,
        2.14), (2, 4, 2.45), (2, 4, 4.02), (2, 2, 3.5)]
    row_interleaved | one encoder | (factors, dimension, plateau in bits) [(1, 4, 1.92), (1, 3, 1.87), (1, 3, 2.17),
        (2, 4, 2.95), (2, 4, 4.22), (2, 8, 4.49)]
    row_interleaved | an encoder for each half | (factors, dimension, plateau in bits) [(1, 1, 1.92), (1, 8, 1.91),
        (1, 2, 2.1), (2, 8, 2.93), (2, 5, 3.96), (2, 2, 3.72)]
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import neural_mi as nmi


def one(job):
    split, n_factors, seed, shared = job
    warnings.simplefilter('ignore')
    rng, n = np.random.default_rng(700 + seed), 1200
    u = np.linspace(0, 2 * np.pi, 6)
    patterns = [np.cos(rng.uniform(.5, 1.5) * u[:, None] + rng.uniform(.5, 1.5) * u[None, :] + rng.uniform(0, 6))
                for _ in range(n_factors)]
    x = sum(rng.normal(size=(n, 1, 1, 1)) * pattern for pattern in patterns) + .5 * rng.normal(size=(n, 1, 6, 6))
    result = nmi.dimensionality(x, channel_split_method=split, seed=seed, device='cpu', show_progress=False,
                                embedding_dims=range(1, n_factors + 4), reference_dim=8, n_restarts=2,
                                model=nmi.Model(hidden_dim=64, use_shared_encoder=shared),
                                training=nmi.Training(max_epochs=150, patience=30, batch_size=128, learning_rate=.002))
    return result.get('dimension_at_most'), round(result.details[0]['plateau_mi'][0], 2)


if __name__ == '__main__':
    jobs = [(split, n_factors, seed, shared) for split in ('horizontal', 'row_interleaved') for n_factors in (1, 2)
            for seed in (1, 2, 3) for shared in (True, False)]
    with ProcessPoolExecutor(9) as pool:
        found = dict(zip(jobs, pool.map(one, jobs)))
    for split in ('horizontal', 'row_interleaved'):
        for shared, words in ((True, 'one encoder'), (False, 'an encoder for each half')):
            print(split, '|', words, '| (factors, dimension, plateau in bits)',
                  [(job[1], *found[job]) for job in jobs if (job[0], job[3]) == (split, shared)])
