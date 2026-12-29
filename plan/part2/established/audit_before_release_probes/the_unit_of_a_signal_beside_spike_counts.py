"""A conditional transfer entropy when the unit of the target changes, with a continuous and with a spike signal as
``given``. The network reads the past of the target and the past of the given signal as one input. The exact value from
the source to the target is 0.5 * log2(5) = 1.161 bits.

Output on 28 Dec 2026, after the steps of the final check:

    seed 0 | given: continuous | target times      1 | network 1.119 bits, 0 warnings on a scale |
        gaussian 1.155 bits
    seed 0 | given: continuous | target times   1000 | network 1.118 bits, 0 warnings on a scale |
        gaussian 1.155 bits
    seed 0 | given: continuous | target times 100000 | network 1.120 bits, 0 warnings on a scale |
        gaussian 1.155 bits
    seed 0 | given: spikes     | target times      1 | network 1.123 bits, 0 warnings on a scale |
        gaussian 1.154 bits
    seed 0 | given: spikes     | target times   1000 | network 1.123 bits, 0 warnings on a scale |
        gaussian 1.154 bits
    seed 0 | given: spikes     | target times 100000 | network 1.123 bits, 0 warnings on a scale |
        gaussian 1.154 bits
    seed 1 | given: continuous | target times      1 | network 1.148 bits, 0 warnings on a scale |
        gaussian 1.185 bits
    seed 1 | given: continuous | target times   1000 | network 1.147 bits, 0 warnings on a scale |
        gaussian 1.185 bits
    seed 1 | given: continuous | target times 100000 | network 1.148 bits, 0 warnings on a scale |
        gaussian 1.185 bits
    seed 1 | given: spikes     | target times      1 | network 1.160 bits, 0 warnings on a scale |
        gaussian 1.186 bits
    seed 1 | given: spikes     | target times   1000 | network 1.161 bits, 0 warnings on a scale |
        gaussian 1.186 bits
    seed 1 | given: spikes     | target times 100000 | network 1.161 bits, 0 warnings on a scale |
        gaussian 1.186 bits
    seed 2 | given: continuous | target times      1 | network 1.151 bits, 0 warnings on a scale |
        gaussian 1.165 bits
    seed 2 | given: continuous | target times   1000 | network 1.151 bits, 0 warnings on a scale |
        gaussian 1.165 bits
    seed 2 | given: continuous | target times 100000 | network 1.152 bits, 0 warnings on a scale |
        gaussian 1.165 bits
    seed 2 | given: spikes     | target times      1 | network 1.154 bits, 0 warnings on a scale |
        gaussian 1.165 bits
    seed 2 | given: spikes     | target times   1000 | network 1.154 bits, 0 warnings on a scale |
        gaussian 1.165 bits
    seed 2 | given: spikes     | target times 100000 | network 1.153 bits, 0 warnings on a scale |
        gaussian 1.165 bits
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import neural_mi as nmi

T = 4000


def one(job):
    seed, kind, scale = job
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(T, 1))
    y = np.roll(x, 1, axis=0) + 0.5 * rng.normal(size=(T, 1))
    w = rng.normal(size=(T, 1))
    given = (nmi.Continuous(w, sample_rate=100) if kind == 'continuous' else
             nmi.Spikes([np.sort(rng.uniform(0, T / 100, size=6000))], bin_size=0.01))
    values = []
    for how in (dict(model=nmi.Model(hidden_dim=32, embedding_dim=8, n_layers=2), seed=seed,
                     training=nmi.Training(max_epochs=40, batch_size=128)), dict(estimator=nmi.Estimator('gaussian'))):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            values.append(nmi.conditional_transfer_entropy(
                source=nmi.Continuous(x, sample_rate=100), target=nmi.Continuous(scale * y, sample_rate=100),
                given=given, history_window=1, device='cpu', show_progress=False, **how).estimate)
        values.append(sum('scale' in str(warning.message) for warning in caught))
    return (f'seed {seed} | given: {kind:10s} | target times {scale:6g} | network {values[0]:.3f} bits, '
            f'{values[1]} warnings on a scale | gaussian {values[2]:.3f} bits')


if __name__ == '__main__':
    jobs = [(seed, kind, scale) for seed in range(3) for kind in ('continuous', 'spikes') for scale in (1, 1e3, 1e5)]
    with ProcessPoolExecutor(6) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)
