"""One dataset of the README's sample sweep (readme_figures.ipynb, section 2).

The notebook estimates its datasets in parallel in a pool of processes. A pool can only hand its workers a function
that they can import. A function defined in the notebook cannot be imported, so this one lives next to it.
"""
import os
import warnings

import numpy as np
import torch

import neural_mi as nmi


def share_the_threads(n_workers):
    """Give each of the ``n_workers`` workers of the pool an equal share of the cores, as the library gives its own
    workers. KSG reads the share from ``OMP_NUM_THREADS`` and the training from ``torch.set_num_threads``."""
    share = max(1, (os.cpu_count() or 1) // n_workers)
    os.environ['OMP_NUM_THREADS'] = str(share)
    torch.set_num_threads(share)


def one_dataset(task):
    """NeuralMI on its defaults and KSG averaged over k = 5 and 10, in bits, on one dataset. The network trains on
    the CPU, as every worker of a pool does."""
    n_samples, seed, latent_dim, observed_dim, mi = task
    warnings.filterwarnings('ignore')
    x, y, _ = nmi.generators.generate_nonlinear_from_latent(
        n_samples=n_samples, latent_dim=latent_dim, observed_dim=observed_dim, mi=mi, seed=seed)
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
    neural = nmi.mi(x, y, split=nmi.Split(split_method='random'), seed=seed, show_progress=False,
                    device='cpu').estimate
    ksg = float(np.mean([nmi.estimators.ksg_mi(x, y, n_neighbors=k) for k in (5, 10)]) / np.log(2))
    return float('nan') if neural is None else float(neural), ksg
