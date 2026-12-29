"""``Model(critic='hybrid', use_variational=True)`` from four starts, on Gaussian data of three strengths. Each line has
five seeds.

Output on 28 Dec 2026, after the steps of the final check:

    exact 0.4 bits | as it is: mean 0.00 | 0.00, 0.00, 0.00, 0.00, 0.00
    exact 0.4 bits | keeps its random start: mean 0.34 | 0.39, 0.37, 0.35, 0.18, 0.40
    exact 0.4 bits | zero start with a layer norm: mean 0.39 | 0.40, 0.31, 0.43, 0.49, 0.32
    exact 0.4 bits | random start with a layer norm: mean 0.38 | 0.37, 0.37, 0.40, 0.46, 0.30
    exact 1.5 bits | as it is: mean 0.00 | 0.00, 0.00, 0.00, 0.00, 0.00
    exact 1.5 bits | keeps its random start: mean 1.43 | 1.60, 1.51, 0.98, 1.47, 1.58
    exact 1.5 bits | zero start with a layer norm: mean 1.55 | 1.57, 1.48, 1.66, 1.53, 1.51
    exact 1.5 bits | random start with a layer norm: mean 1.55 | 1.57, 1.48, 1.58, 1.51, 1.57
    exact 4.0 bits | as it is: mean 0.00 | 0.00, 0.00, 0.00, 0.00, 0.00
    exact 4.0 bits | keeps its random start: mean 3.81 | 3.78, 3.84, 3.81, 3.77, 3.82
    exact 4.0 bits | zero start with a layer norm: mean 3.77 | 3.77, 3.84, 3.82, 3.75, 3.69
    exact 4.0 bits | random start with a layer norm: mean 3.78 | 3.81, 3.81, 3.68, 3.78, 3.81

Output on 29 Dec 2026, after the step F-175. The zero start has no effect on this critic after the step, so its line
with a layer norm repeats the one of the random start. The run used two threads for each network (OMP_NUM_THREADS=2):

    exact 0.4 bits | as it is: mean 0.34 | 0.39, 0.37, 0.35, 0.18, 0.40
    exact 0.4 bits | keeps its random start: mean 0.34 | 0.39, 0.37, 0.35, 0.18, 0.40
    exact 0.4 bits | zero start with a layer norm: mean 0.37 | 0.36, 0.36, 0.36, 0.44, 0.34
    exact 0.4 bits | random start with a layer norm: mean 0.37 | 0.36, 0.36, 0.36, 0.44, 0.34
    exact 1.5 bits | as it is: mean 1.43 | 1.60, 1.51, 0.98, 1.47, 1.58
    exact 1.5 bits | keeps its random start: mean 1.43 | 1.60, 1.51, 0.98, 1.47, 1.58
    exact 1.5 bits | zero start with a layer norm: mean 1.54 | 1.58, 1.49, 1.56, 1.51, 1.57
    exact 1.5 bits | random start with a layer norm: mean 1.54 | 1.58, 1.49, 1.56, 1.51, 1.57
    exact 4.0 bits | as it is: mean 3.81 | 3.78, 3.84, 3.81, 3.77, 3.82
    exact 4.0 bits | keeps its random start: mean 3.81 | 3.78, 3.84, 3.81, 3.77, 3.82
    exact 4.0 bits | zero start with a layer norm: mean 3.74 | 3.63, 3.78, 3.70, 3.83, 3.77
    exact 4.0 bits | random start with a layer norm: mean 3.74 | 3.63, 3.78, 3.70, 3.83, 3.77
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import neural_mi as nmi

STARTS = {'as it is': {}, 'keeps its random start': dict(use_zero_start=False),
          'zero start with a layer norm': dict(norm_layer='layer'),
          'random start with a layer norm': dict(norm_layer='layer', use_zero_start=False)}


def one(job):
    start, n_channels, bits, seed = job
    warnings.simplefilter('ignore')
    rng = np.random.default_rng(300 + seed)
    rho = np.sqrt(1 - 2 ** (-2 * bits / n_channels))
    x = rng.normal(size=(2000, n_channels))
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=(2000, n_channels))
    model = nmi.Model(critic='hybrid', use_variational=True, **STARTS[start])
    return nmi.mi(x, y, seed=seed, device='cpu', show_progress=False, model=model).estimate


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool:
        for n_channels, bits in ((2, 0.4), (3, 1.5), (1, 4.0)):
            for start in STARTS:
                values = list(pool.map(one, [(start, n_channels, bits, seed) for seed in range(5)]))
                print(f'exact {bits} bits | {start}: mean {np.mean(values):.2f} | '
                      + ', '.join(f'{value:.2f}' for value in values), flush=True)
