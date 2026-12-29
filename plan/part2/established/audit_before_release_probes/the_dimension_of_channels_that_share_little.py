"""``dimensionality(x)`` on 4 channels that share one signal of a given strength. The true number of shared dimensions
is 1, and with the strength 0 it is 0. Each call has 5000 rows, one split, 2 restarts and the embedding sizes 1, 2 and
4 beside the reference of 64. A network resolved when its held-out curve rises clearly above its own noise. The last
number of a line counts the calls that warned about a network that did not.

Output on 28 Dec 2026, after the steps of the final check:

    strength 0.0, exact 0.0000 bits | dimensions [1, 64, 4, 64, 2, 64] | plateaus in bits [0.0, 0.0013, 0.0003,
        0.0066, 0.0078, 0.0094] | networks that resolved ['0 of 8', '0 of 8', '0 of 8', '0 of 8', '0 of 8',
        '0 of 8'], reference networks [0, 0, 0, 0, 0, 0] of 2 | calls that warned about it 6
    strength 0.25, exact 0.0090 bits | dimensions [2, 4, 64, 2, 4, 4] | plateaus in bits [0.0031, 0.0069, 0.0145,
        0.0148, 0.0138, 0.016] | networks that resolved ['0 of 8', '0 of 8', '0 of 8', '0 of 8', '0 of 8',
        '0 of 8'], reference networks [0, 0, 0, 0, 0, 0] of 2 | calls that warned about it 6
    strength 0.35, exact 0.0285 bits | dimensions [2, 2, 64, 4, 1, 2] | plateaus in bits [0.0243, 0.0224, 0.0298,
        0.0292, 0.022, 0.0325] | networks that resolved ['0 of 8', '0 of 8', '0 of 8', '0 of 8', '0 of 8',
        '0 of 8'], reference networks [0, 0, 0, 0, 0, 0] of 2 | calls that warned about it 6
    strength 0.5, exact 0.0850 bits | dimensions [4, 4, 2, 2] | plateaus in bits [0.0974, 0.0787, 0.0772, 0.1106] |
        networks that resolved ['1 of 8', '6 of 8', '8 of 8', '8 of 8'], reference networks [0, 2, 2, 2] of 2 |
        calls that warned about it 2
    strength 0.7, exact 0.2027 bits | dimensions [2, 4, 1, 1] | plateaus in bits [0.2145, 0.209, 0.2193, 0.2306] |
        networks that resolved ['8 of 8', '8 of 8', '8 of 8', '8 of 8'], reference networks [2, 2, 2, 2] of 2 |
        calls that warned about it 0

Output on 29 Dec 2026, after the step F-178. Each half of the channels has an encoder of its own:

    strength 0.0, exact 0.0000 bits | dimensions [None, None, None, None, None, None] | plateaus in bits [0.0008,
        0.0013, 0.0004, 0.0057, 0.0087, 0.0161] | networks that resolved ['0 of 8', '0 of 8', '0 of 8', '0 of 8', '0
        of 8', '0 of 8'], reference networks [0, 0, 0, 0, 0, 0] of 2 | calls that warned about it 6
    strength 0.25, exact 0.0090 bits | dimensions [None, None, None, None, None, None] | plateaus in bits [0.0026,
        0.0058, 0.0137, 0.0175, 0.0046, 0.0045] | networks that resolved ['0 of 8', '0 of 8', '0 of 8', '0 of 8', '0
        of 8', '0 of 8'], reference networks [0, 0, 0, 0, 0, 0] of 2 | calls that warned about it 6
    strength 0.35, exact 0.0285 bits | dimensions [None, None, None, None, None, None] | plateaus in bits [0.0337,
        0.0255, 0.0305, 0.032, 0.0169, 0.0187] | networks that resolved ['0 of 8', '0 of 8', '0 of 8', '0 of 8', '0 of
        8', '0 of 8'], reference networks [0, 0, 0, 0, 0, 0] of 2 | calls that warned about it 6
    strength 0.5, exact 0.0850 bits | dimensions [None, 2, 2, 2] | plateaus in bits [0.1001, 0.0817, 0.0786, 0.0908] |
        networks that resolved ['1 of 8', '6 of 8', '8 of 8', '7 of 8'], reference networks [0, 2, 2, 2] of 2 | calls
        that warned about it 3
    strength 0.7, exact 0.2027 bits | dimensions [2, 2, 1, 1] | plateaus in bits [0.2072, 0.1962, 0.2307, 0.2242] |
        networks that resolved ['8 of 8', '8 of 8', '8 of 8', '8 of 8'], reference networks [2, 2, 2, 2] of 2 | calls
        that warned about it 0
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import neural_mi as nmi
from neural_mi.analysis import dimensionality as steps


def one(job):
    strength, seed = job
    rng = np.random.default_rng(1000 + seed)
    x = rng.normal(size=(5000, 4)) + strength * rng.normal(size=(5000, 1))
    seen, warn = {}, steps._warn_about_fits

    def look(fits, reference_fits, readings, plateaus, *args):
        seen.update(fits=[f['curve_diagnosis'] != 'not_resolved' for f in fits], plateau=plateaus[0],
                    reference=[f['curve_diagnosis'] != 'not_resolved' for f in reference_fits])
        return warn(fits, reference_fits, readings, plateaus, *args)

    steps._warn_about_fits = look
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = nmi.dimensionality(x, n_channel_splits=1, embedding_dims=[1, 2, 4], n_restarts=2, seed=seed, device='cpu',
                               training=nmi.Training(max_epochs=60, patience=10), show_progress=False)
    steps._warn_about_fits = warn
    return (r.get('dimension_at_most'), seen['plateau'] / np.log(2), sum(seen['fits']), len(seen['fits']),
            sum(seen['reference']), any('does not rise clearly above its own noise' in str(w.message) for w in caught))


def exact(strength):
    """The MI in bits of the two halves, each with two of the four channels."""
    c = np.eye(4) + strength ** 2
    return 0.5 * np.log2(np.linalg.det(c[:2, :2]) * np.linalg.det(c[2:, 2:]) / np.linalg.det(c))


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as pool:
        for strength, n_seeds in ((0.0, 6), (0.25, 6), (0.35, 6), (0.5, 4), (0.7, 4)):
            rows = list(pool.map(one, [(strength, seed) for seed in range(n_seeds)]))
            print(f'strength {strength}, exact {exact(strength):.4f} bits | dimensions {[row[0] for row in rows]} | '
                  f'plateaus in bits {[round(float(row[1]), 4) for row in rows]} | networks that resolved '
                  f'{[f"{row[2]} of {row[3]}" for row in rows]}, reference networks {[row[4] for row in rows]} of 2 | '
                  f'calls that warned about it {sum(row[5] for row in rows)}', flush=True)
