"""``dimensionality(x)`` on 8 channels that read 1, 2 or 3 factors with random weights, with one encoder for both halves
of the channels and with an encoder for each half. One encoder was the default before the step F-176, and an encoder
for each half is the default after it. Each call has 1200 rows, 3 splits and 2 restarts.

Output on 28 Dec 2026, after the steps of the final check:

    1 factors, recording 1, one encoder: dimension 2, for each split [2, 2, 2]
    1 factors, recording 1, an encoder for each half: dimension 1, for each split [2, 1, 1]
    1 factors, recording 2, one encoder: dimension 1, for each split [2, 1, 1]
    1 factors, recording 2, an encoder for each half: dimension 1, for each split [1, 1, 1]
    2 factors, recording 1, one encoder: dimension 2, for each split [2, 4, 2]
    2 factors, recording 1, an encoder for each half: dimension 2, for each split [2, 2, 8]
    2 factors, recording 2, one encoder: dimension 3, for each split [3, 3, 3]
    2 factors, recording 2, an encoder for each half: dimension 2, for each split [2, 2, 3]
    3 factors, recording 1, one encoder: dimension 3, for each split [5, 3, 3]
    3 factors, recording 1, an encoder for each half: dimension 3, for each split [3, 3, 4]
    3 factors, recording 2, one encoder: dimension 3, for each split [3, 3, 3]
    3 factors, recording 2, an encoder for each half: dimension 3, for each split [3, 3, 5]

The output on 29 Dec 2026, after the step F-178, is the same, because the script names the setting.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import neural_mi as nmi


def one(job):
    n_factors, seed, shared = job
    warnings.simplefilter('ignore')
    rng = np.random.default_rng(700 + seed)
    factors, weights = rng.normal(size=(1200, n_factors)), rng.normal(size=(n_factors, 8))
    x = 1.5 * factors @ (weights / np.linalg.norm(weights, axis=0)) + 0.5 * rng.normal(size=(1200, 8))
    model = nmi.Model(hidden_dim=64, use_shared_encoder=shared)
    r = nmi.dimensionality(x, seed=seed, device='cpu', show_progress=False, embedding_dims=range(1, n_factors + 4),
                           reference_dim=8, n_channel_splits=3, n_restarts=2, model=model,
                           training=nmi.Training(max_epochs=150, patience=30, batch_size=128, learning_rate=0.002))
    encoders, splits = 'one encoder' if shared else 'an encoder for each half', r.get('dimension_at_most_per_split')
    return (f"{n_factors} factors, recording {seed}, {encoders}: dimension {r.get('dimension_at_most'):g}, "
            f"for each split {list(splits.values())}")


if __name__ == '__main__':
    jobs = [(n_factors, seed, shared) for n_factors in (1, 2, 3) for seed in (1, 2) for shared in (True, False)]
    with ProcessPoolExecutor(6) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)
