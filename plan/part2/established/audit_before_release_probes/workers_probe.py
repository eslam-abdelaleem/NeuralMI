"""Does a seeded call return the same numbers at any n_workers? (a scratch script of the audit, run from the root of
the repository). The data are those of the sample sweep of the README: 2000 samples of 5000 channels."""
import time
import warnings

import numpy as np
import torch

import neural_mi as nmi


def main():
    warnings.simplefilter('ignore')
    x, y, _ = nmi.generators.generate_nonlinear_from_latent(n_samples=2000, latent_dim=20, observed_dim=5000, mi=4.0, seed=7)
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
    print("threads of torch in this process:", torch.get_num_threads(), flush=True)
    for n_workers in (1, 2, 4):
        t = time.time()
        r = nmi.mi(x, y, split=nmi.Split(split_method='random'), seed=7, n_repeats=4, n_workers=n_workers, show_progress=False, device='cpu')
        print(f"n_workers={n_workers}: repeats {[round(float(v), 6) for v in r.repeats.sort_values('repeat_id')['estimate']]} | estimate {r.estimate:.6f} | {time.time() - t:.0f} s", flush=True)
    small = np.random.default_rng(0).normal(size=(2000, 4)).astype('float32'); small_y = small + np.random.default_rng(1).normal(size=(2000, 4)).astype('float32')
    for n_workers in (1, 4):
        r = nmi.mi(small, small_y, seed=7, n_repeats=4, n_workers=n_workers, show_progress=False, device='cpu')
        print(f"4 channels, n_workers={n_workers}: repeats {[round(float(v), 6) for v in r.repeats.sort_values('repeat_id')['estimate']]}", flush=True)


if __name__ == '__main__':
    main()
