"""R83: what the places of the held-out blocks change in the estimates of calls with the default split.

    python the_estimates_of_the_default_split_over_many_seeds.py record FILE
    python the_estimates_of_the_default_split_over_many_seeds.py compare FILE FILE

``record`` runs four default calls with the seeds 0 to 39 on the package that Python imports (PYTHONPATH selects
another one) and writes their estimates to FILE. It prints the mean, the standard deviation between the seeds and the
standard error of the mean beside the exact value, in bits. ``compare`` reads the files of the code before and after a
change. It prints the difference of the means with its standard error, the number of the calls whose estimate changed
and two medians. The first is the change of a changed call. The second is the difference between two seeds of the code
before the change.

The output of ``record`` before the step F-100 (commit 9ec6374, 27 Dec 2026):

rows as given                   exact 2.000 | mean 2.001 | standard deviation 0.032 | standard error 0.005
windows of 5 samples            exact 0.386 | mean 0.388 | standard deviation 0.060 | standard error 0.009
spike trains in windows of 1 s  exact 1.152 | mean 1.133 | standard deviation 0.042 | standard error 0.007
labels and a signal             exact 0.892 | mean 0.873 | standard deviation 0.012 | standard error 0.002

The output of ``record`` after the step F-100:

rows as given                   exact 2.000 | mean 1.998 | standard deviation 0.029 | standard error 0.005
windows of 5 samples            exact 0.386 | mean 0.386 | standard deviation 0.064 | standard error 0.010
spike trains in windows of 1 s  exact 1.152 | mean 1.124 | standard deviation 0.054 | standard error 0.009
labels and a signal             exact 0.892 | mean 0.874 | standard deviation 0.011 | standard error 0.002

The output of ``compare`` on the two files:

rows as given                   difference of the means -0.003 (standard error 0.007) | 35 of 40 calls changed | median change 0.0177 | median difference between two seeds 0.0304
windows of 5 samples            difference of the means -0.002 (standard error 0.014) | 32 of 40 calls changed | median change 0.0353 | median difference between two seeds 0.0569
spike trains in windows of 1 s  difference of the means -0.008 (standard error 0.011) | 37 of 40 calls changed | median change 0.0339 | median difference between two seeds 0.0386
labels and a signal             difference of the means +0.001 (standard error 0.003) | 34 of 40 calls changed | median change 0.0090 | median difference between two seeds 0.0114
"""
import itertools
import json
import multiprocessing
import sys
import warnings

import numpy as np

SEEDS = 40
QUICK = dict(show_progress=False, n_workers=1)
KINDS = ('rows as given', 'windows of 5 samples', 'spike trains in windows of 1 s', 'labels and a signal')


def _exact_of_the_labels(labels, spread):
    """The mutual information in bits between labels and their value plus Gaussian noise of the given spread."""
    grid = np.linspace(-4, 6, 20001)
    density = np.stack([np.exp(-0.5 * ((grid - m) / spread) ** 2) / (spread * np.sqrt(2 * np.pi)) for m in range(3)])
    mixed = np.bincount(labels, minlength=3) / len(labels) @ density
    entropy = -np.sum(np.where(mixed > 0, mixed * np.log2(np.where(mixed > 0, mixed, 1)), 0)) * (grid[1] - grid[0])
    return entropy - 0.5 * np.log2(2 * np.pi * np.e * spread ** 2)


def _estimate(job):
    kind, seed = job
    import torch
    torch.set_num_threads(1)
    warnings.simplefilter('ignore')
    import neural_mi as nmi
    if kind == KINDS[0]:
        x, y, exact = nmi.generators.generate_correlated_gaussians(n_samples=2000, n_channels=3, mi=2.0, seed=0)
        result = nmi.mi(x, y, seed=seed, **QUICK)
    elif kind == KINDS[1]:
        model = nmi.generators.LatentGaussian.shared(n_channels={'x': 2, 'y': 2}, latent_dim=1, phi=0.9, coupling=1.0, seed=0)
        s, exact = model.sample(4000, seed=0), model.block_mi(5)
        result = nmi.mi(nmi.Continuous(s['x']), nmi.Continuous(s['y']), window_size=5, seed=seed, **QUICK)
    elif kind == KINDS[2]:
        x, y, exact = nmi.generators.generate_spike_pair(n_windows=600, window_size=1.0, coding='count', seed=0)
        result = nmi.mi(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0, seed=seed, **QUICK)
    else:
        rng = np.random.default_rng(1)
        labels = rng.integers(0, 3, 1500)
        signal = labels[:, None] + rng.normal(0.0, 0.5, (1500, 1))
        exact = _exact_of_the_labels(labels, 0.5)
        result = nmi.mi(nmi.Categorical(labels[:, None]), nmi.Continuous(signal), window_size=1, seed=seed, **QUICK)
    return kind, seed, float(result.estimate), float(exact)


def record(path):
    jobs = list(itertools.product(KINDS, range(SEEDS)))
    with multiprocessing.get_context('spawn').Pool(10) as pool:
        rows = pool.map(_estimate, jobs, chunksize=4)
    found = {}
    for kind in KINDS:
        values = np.array([estimate for name, _, estimate, _ in rows if name == kind])
        exact = next(exact for name, _, _, exact in rows if name == kind)
        found[kind] = values.tolist()
        spread = values.std(ddof=1)
        print(f'{kind:31s} exact {exact:.3f} | mean {values.mean():.3f} | standard deviation {spread:.3f} | '
              f'standard error {spread / np.sqrt(len(values)):.3f}')
    with open(path, 'w') as handle:
        json.dump(found, handle)


def compare(before, after):
    before, after = (json.load(open(path)) for path in (before, after))
    for kind in KINDS:
        a, b = np.array(before[kind]), np.array(after[kind])
        changed = np.abs(b - a)[a != b]
        seeds = np.abs(a[:, None] - a)[np.triu_indices(len(a), 1)]
        print(f'{kind:31s} difference of the means {b.mean() - a.mean():+.3f} (standard error '
              f'{np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)):.3f}) | {len(changed)} of {len(a)} calls '
              f'changed | median change {np.median(changed):.4f} | median difference between two seeds '
              f'{np.median(seeds):.4f}')


if __name__ == '__main__':
    record(sys.argv[2]) if sys.argv[1] == 'record' else compare(*sys.argv[2:4])
