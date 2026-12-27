"""The four bounds of the library on Gaussian data whose exact MI is known (step F-92).

The table of the estimators in reference/USING.md says how the TUBA and the NWJ bound compare with InfoNCE. This script
measures it. Each data set has 3000 rows of two signals with 4 channels. The channels of X are independent normal
variables. Each channel of Y is correlated with the same channel of X, so the exact MI is the sum over the channels.
The script takes the default settings and 12 repeats for each bound, and it prints the mean and the standard
deviation over the repeats.

Run it from the repository root. It takes about four minutes with ten workers:

    python plan/part2/established/audit_before_release_probes/the_four_bounds_on_gaussian_data.py

OUTPUT (commit 0496766, before the step F-92, which changes no estimate)

exact MI   bound     estimate       held out
    1      infonce    1.04 ± 0.03    0.95 ± 0.08
    1      smile      0.98 ± 0.02    0.92 ± 0.08
    1      tuba       1.03 ± 0.04    0.93 ± 0.08
    1      nwj        1.05 ± 0.03    0.94 ± 0.08
    4      infonce    4.01 ± 0.03    3.76 ± 0.09
    4      smile      3.81 ± 0.02    3.67 ± 0.12
    4      tuba       3.86 ± 0.06    3.71 ± 0.10
    4      nwj        3.79 ± 0.22    3.65 ± 0.23
    7      infonce    6.64 ± 0.06    6.04 ± 0.09
    7      smile      6.82 ± 0.29    6.73 ± 0.33
    7      tuba       6.11 ± 0.12    5.99 ± 0.16
    7      nwj        6.08 ± 0.09    5.95 ± 0.15
   10      infonce    8.89 ± 0.06    7.48 ± 0.07
   10      smile      8.98 ± 0.38    8.91 ± 0.46
   10      tuba       7.17 ± 0.26    7.11 ± 0.28
   10      nwj        7.09 ± 0.36    6.99 ± 0.36
"""
import warnings

import numpy as np

import neural_mi as nmi


def pair(bits, n=3000, channels=4, seed=0):
    """``n`` rows of two signals of ``channels`` channels whose exact MI is ``bits`` bits, the same in each channel."""
    rho = np.sqrt(1 - 2 ** (-2 * bits / channels))
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, channels))
    return x, rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=(n, channels))


if __name__ == '__main__':
    print('exact MI   bound     estimate       held out')
    for bits in (1, 4, 7, 10):
        x, y = pair(bits)
        for name in ('infonce', 'smile', 'tuba', 'nwj'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                result = nmi.mi(x, y, estimator=nmi.Estimator(name), n_repeats=12, n_workers=10, seed=1, device='cpu',
                                show_progress=False)
            row, held_out = result.dataframe.iloc[0], result.repeats['test_mi']
            print(f"{bits:5d}      {name:8s}  {row['estimate_mean']:5.2f} ± {row['estimate_std']:.2f}   "
                  f"{held_out.mean():5.2f} ± {held_out.std():.2f}", flush=True)
