"""The mean of the first value of X over many seeds, in units of its standard deviation, when ``LatentGaussian.sample``
starts from the seed of the matrices and when it starts from another seed. The expected mean is 0.

Output on 28 Dec 2026, after the steps of the final check:

    phi=0.9, burn=0: the same seed 0.712, another seed 0.008 (standard error 0.022)
    phi=0.9, burn=500: the same seed -0.060, another seed 0.074 (standard error 0.050)
    phi=0.99, burn=500: the same seed -0.042, another seed 0.057 (standard error 0.050)
    phi=0.999, burn=500: the same seed 0.408, another seed -0.033 (standard error 0.050)

Output on 29 Dec 2026, after the step F-173:

    phi=0.9, burn=0: the same seed -0.012, another seed 0.007 (standard error 0.022)
    phi=0.9, burn=500: the same seed -0.063, another seed 0.040 (standard error 0.050)
    phi=0.99, burn=500: the same seed -0.054, another seed 0.017 (standard error 0.050)
    phi=0.999, burn=500: the same seed 0.051, another seed 0.010 (standard error 0.050)
"""
import numpy as np

import neural_mi as nmi

LatentGaussian = nmi.generators.LatentGaussian
for phi, burn, n_seeds in ((0.9, 0, 2000), (0.9, 500, 400), (0.99, 500, 400), (0.999, 500, 400)):
    first = {'the same seed': [], 'another seed': []}
    for seed in range(n_seeds):
        model = LatentGaussian.shared(n_channels={'x': 1, 'y': 1}, latent_dim=1, phi=phi, noise=0.5, seed=seed)
        readout = model.proj['x'][0]
        spread = np.sqrt(readout @ model.Sigma_Z @ readout + 0.5 ** 2)
        for name, sample_seed in (('the same seed', seed), ('another seed', seed + 10 ** 6)):
            first[name].append(model.sample(1, seed=sample_seed, burn=burn)['x'][0, 0] / spread)
    print(f'phi={phi}, burn={burn}: ' + ', '.join(f'{name} {np.mean(values):.3f}' for name, values in first.items())
          + f' (standard error {1 / np.sqrt(n_seeds):.3f})')
