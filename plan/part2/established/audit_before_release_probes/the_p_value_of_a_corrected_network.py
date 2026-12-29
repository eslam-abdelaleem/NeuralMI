"""How many trials of a permutation test have a value with ``rigorous=True``, for a network, KSG and the Gaussian
estimator. X and Y have 2000 rows. The strength 0 shares nothing, 0.3 shares 0.06 bits and 1.0 shares 0.5 bits.

Output on 28 Dec 2026, after the steps of the final check:

    network  strength 0.0 seed 1 | plain: estimate 0.002, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate nan, p-value nan, 0 of 6 trials have a value
    network  strength 0.0 seed 2 | plain: estimate 0.002, p-value 0.429, 6 of 6 trials have a value |
        rigorous: estimate nan, p-value nan, 0 of 6 trials have a value
    network  strength 0.3 seed 1 | plain: estimate 0.048, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate nan, p-value nan, 0 of 6 trials have a value
    network  strength 0.3 seed 2 | plain: estimate 0.053, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate nan, p-value nan, 0 of 6 trials have a value
    network  strength 1.0 seed 1 | plain: estimate 0.390, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.409, p-value nan, 0 of 6 trials have a value
    network  strength 1.0 seed 2 | plain: estimate 0.381, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.418, p-value nan, 0 of 6 trials have a value
    ksg      strength 0.0 seed 1 | plain: estimate 0.000, p-value 1.000, 6 of 6 trials have a value |
        rigorous: estimate 0.000, p-value 1.000, 6 of 6 trials have a value
    ksg      strength 0.0 seed 2 | plain: estimate 0.000, p-value 1.000, 6 of 6 trials have a value |
        rigorous: estimate 0.000, p-value 1.000, 6 of 6 trials have a value
    ksg      strength 0.3 seed 1 | plain: estimate 0.038, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.056, p-value 0.143, 6 of 6 trials have a value
    ksg      strength 0.3 seed 2 | plain: estimate 0.048, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.048, p-value 0.143, 6 of 6 trials have a value
    ksg      strength 1.0 seed 1 | plain: estimate 0.454, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.459, p-value 0.143, 6 of 6 trials have a value
    ksg      strength 1.0 seed 2 | plain: estimate 0.488, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.501, p-value 0.143, 6 of 6 trials have a value
    gaussian strength 0.0 seed 1 | plain: estimate 0.001, p-value 0.286, 6 of 6 trials have a value |
        rigorous: estimate 0.000, p-value 0.286, 6 of 6 trials have a value
    gaussian strength 0.0 seed 2 | plain: estimate 0.000, p-value 0.571, 6 of 6 trials have a value |
        rigorous: estimate 0.000, p-value 1.000, 6 of 6 trials have a value
    gaussian strength 0.3 seed 1 | plain: estimate 0.052, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.051, p-value 0.143, 6 of 6 trials have a value
    gaussian strength 0.3 seed 2 | plain: estimate 0.055, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.055, p-value 0.143, 6 of 6 trials have a value
    gaussian strength 1.0 seed 1 | plain: estimate 0.484, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.483, p-value 0.143, 6 of 6 trials have a value
    gaussian strength 1.0 seed 2 | plain: estimate 0.482, p-value 0.143, 6 of 6 trials have a value |
        rigorous: estimate 0.482, p-value 0.143, 6 of 6 trials have a value

Output on 29 Dec 2026, after the step F-171:

    network  strength 0.0 seed 1 | plain: estimate 0.002, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate nan, p-value nan, 6 of 6 trials have a value
    network  strength 0.0 seed 2 | plain: estimate 0.002, p-value 0.429, 6 of 6 trials have a value | rigorous:
        estimate nan, p-value nan, 6 of 6 trials have a value
    network  strength 0.3 seed 1 | plain: estimate 0.048, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate nan, p-value nan, 6 of 6 trials have a value
    network  strength 0.3 seed 2 | plain: estimate 0.053, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate nan, p-value nan, 6 of 6 trials have a value
    network  strength 1.0 seed 1 | plain: estimate 0.390, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.409, p-value 0.143, 6 of 6 trials have a value
    network  strength 1.0 seed 2 | plain: estimate 0.381, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.418, p-value 0.143, 6 of 6 trials have a value
    ksg      strength 0.0 seed 1 | plain: estimate 0.000, p-value 1.000, 6 of 6 trials have a value | rigorous:
        estimate 0.000, p-value 1.000, 6 of 6 trials have a value
    ksg      strength 0.0 seed 2 | plain: estimate 0.000, p-value 1.000, 6 of 6 trials have a value | rigorous:
        estimate 0.000, p-value 1.000, 6 of 6 trials have a value
    ksg      strength 0.3 seed 1 | plain: estimate 0.038, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.056, p-value 0.143, 6 of 6 trials have a value
    ksg      strength 0.3 seed 2 | plain: estimate 0.048, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.048, p-value 0.143, 6 of 6 trials have a value
    ksg      strength 1.0 seed 1 | plain: estimate 0.454, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.459, p-value 0.143, 6 of 6 trials have a value
    ksg      strength 1.0 seed 2 | plain: estimate 0.488, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.501, p-value 0.143, 6 of 6 trials have a value
    gaussian strength 0.0 seed 1 | plain: estimate 0.001, p-value 0.286, 6 of 6 trials have a value | rigorous:
        estimate 0.000, p-value 0.286, 6 of 6 trials have a value
    gaussian strength 0.0 seed 2 | plain: estimate 0.000, p-value 0.571, 6 of 6 trials have a value | rigorous:
        estimate 0.000, p-value 1.000, 6 of 6 trials have a value
    gaussian strength 0.3 seed 1 | plain: estimate 0.052, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.051, p-value 0.143, 6 of 6 trials have a value
    gaussian strength 0.3 seed 2 | plain: estimate 0.055, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.055, p-value 0.143, 6 of 6 trials have a value
    gaussian strength 1.0 seed 1 | plain: estimate 0.484, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.483, p-value 0.143, 6 of 6 trials have a value
    gaussian strength 1.0 seed 2 | plain: estimate 0.482, p-value 0.143, 6 of 6 trials have a value | rigorous:
        estimate 0.482, p-value 0.143, 6 of 6 trials have a value
"""
import math
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import neural_mi as nmi


def one(job):
    kind, strength, seed = job
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2000, 1))
    y = strength * x + rng.standard_normal((2000, 1))
    call = dict(seed=seed, show_progress=False, device='cpu',
                permutation=nmi.Permutation(n_permutations=6, warn_permutations_below=1))
    if kind == 'network':
        call.update(model=nmi.Model(hidden_dim=32, embedding_dim=4, n_layers=1),
                    training=nmi.Training(max_epochs=30, batch_size=128))
    else:
        call.update(estimator=nmi.Estimator(kind))
    said = []
    for rigorous in (False, nmi.Rigorous(n_chunks=range(1, 5))):
        warnings.simplefilter('ignore')
        r = nmi.mi(x, y, rigorous=rigorous, **call)
        null = r.details[0]['null_distribution']
        said.append(f"estimate {r.dataframe['estimate_mean'][0]:.3f}, p-value {r.dataframe['p_value'][0]:.3f}, "
                    f"{sum(not math.isnan(v) for v in null)} of 6 trials have a value")
    return f'{kind:8s} strength {strength} seed {seed} | plain: {said[0]} | rigorous: {said[1]}'


if __name__ == '__main__':
    jobs = [(kind, strength, seed) for kind in ('network', 'ksg', 'gaussian') for strength in (0.0, 0.3, 1.0)
            for seed in (1, 2)]
    with ProcessPoolExecutor(6) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)
