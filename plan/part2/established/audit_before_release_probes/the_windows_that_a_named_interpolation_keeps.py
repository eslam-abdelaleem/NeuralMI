"""R545: the interpolation that the message about dropped windows names, run on the two recordings of tutorial 04.

Run it with `python plan/part2/established/audit_before_release_probes/the_windows_that_a_named_interpolation_keeps.py`
from the root of the repository. It takes a few seconds and trains nothing.

Each line builds the windows of the spikes and of the position with a step of a quarter of the window, as section 10 of
the tutorial does. It gives the number of the windows that the call keeps and the number that the message promises for
the interpolation that it names. The last number comes from a call with that interpolation.

The output of 29 Dec 2026 at e83ac88:

    session    window |   kept |  built | the message promises | a call with the interpolation keeps
    linear      0.5 s |   1622 |  15614 |                 1613 | 1613   (9 fewer than without it)
    linear      1.0 s |    591 |   7805 |                  597 | 597
    linear      2.0 s |    115 |   3900 |                  120 | 120
    circular    0.5 s |  10529 |  21165 |                10992 | 10992
    circular    1.0 s |   4539 |  10580 |                 4879 | 4879
    circular    2.0 s |   1751 |   5288 |                 1972 | 1972
"""
import re
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.data import create_dataset


def load_session(path):
    with np.load(path, allow_pickle=False) as f:
        d = {key: f[key].item() if f[key].ndim == 0 else f[key] for key in f.files}
    for kind in ('spikes_real', 'spikes_reindexed'):
        d[kind] = np.split(d.pop(f'{kind}_times'), np.cumsum(d.pop(f'{kind}_counts'))[:-1])
    return d


def windows(d, window, **reading):
    spikes = nmi.Spikes([np.asarray(s) for s in d['spikes_real']], bin_size=0.1)
    position = nmi.Continuous(np.asarray(d['pos_1d']), timestamps=np.asarray(d['pos_times_real']), **reading)
    return create_dataset(spikes, position, window_size=window, step_fraction=0.25)


if __name__ == '__main__':
    print('session    window |   kept |  built | the message promises | a call with the interpolation keeps')
    for name in ('linear', 'circular'):
        d = load_session(f'tutorials/data/hippocampus_{name}.npz')
        for window in (0.5, 1.0, 2.0):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                plain = windows(d, window)
                text = next(str(w.message) for w in caught if 'were dropped' in str(w.message))
                gap, promised = re.search(r"gap_factor=([\d.]+)\) keeps (\d+)", text).groups()
                filled = len(windows(d, window, interpolation_method='linear', gap_factor=float(gap)))
            fewer = f'   ({len(plain) - filled} fewer than without it)' if filled < len(plain) else ''
            print(f'{name:<8} {window:>6} s | {len(plain):>6} | {plain.n_windows_built:>6} | {promised:>20} | '
                  f'{filled}{fewer}')
