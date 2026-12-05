"""Four facts about the library of today for the thirteenth answer of the owner.

The owner answered the small points of the plan on 4 Dec 2026 (`README.md`, "The thirteenth
answer"). Two of the answers rest on what the library does today, and two findings of
`ROADMAP.md` were checked for the comparison of that file with the plan. This script runs the
library on each of the four.

1. Both directions of transfer entropy. A call with `bidirectional=True` estimates four terms,
   two for each direction. Two calls with the signals swapped give the same two values, so the
   switch saves no estimate. It gives one call in place of two and the directionality index.
2. The copula transform before an estimator that trains nothing. `ksg` without its own rank map
   reads 0.118 bits on a signal with a heavy tail and 0.754 bits with
   `Preprocessing(channel='copula')`. The exact value is 0.750 bits. The transform therefore
   reaches an estimator that trains nothing, and the Gaussian estimator of step A-10 needs no
   rank map of its own.
3. A spike at the start of a window. The time of such a spike inside its window is 0.0. That is
   the default of `no_spike_value`, so the slot of the spike reads as an empty slot. With spike
   times on a clock of 1 ms the library stores 25 of 4000 spikes this way for windows of 0.1 s
   and 281 of 4000 for windows of 0.01 s.
4. An MLP encoder without a hidden layer. With `n_layers=0` the encoder is one linear layer. It
   builds no dropout, no norm layer and no spectral normalisation when a call sets the three.
   At commit d4eea66 `MLP.reads` still answered that the encoder reads the three settings, so a
   call did not list them among the settings without an effect. Step B-22 of Part 1 corrected
   the answer on the same day (commit a0ba6f7), so the last line of the result below is the one
   of the library after that step.

Run `python plan/part2/established/thirteenth_answer_facts.py` (about 6 seconds).

Result on 4 Dec 2026. The parts 1 to 3 are unchanged since commit d4eea66. Part 4 is the output
at commit db5f299, after B-22. Before B-22 its last line was
`MLP.reads with n_layers=0: {'dropout': True, 'norm_layer': True, 'use_spectral_norm': True}`.
The first version of part 4 looked for spectral normalisation in a way that could not find it.
The script now looks for the attribute `weight_orig`, and the row with one hidden layer shows
that the check can report "on".

1. Both directions of transfer entropy, in one call and in two calls.
terms of the call with bidirectional=True: ['i_xypast_yfuture', 'i_ypast_yfuture', 'i_yxpast_xfuture', 'i_xpast_xfuture']
terms of the call from x to y: ['i_xypast_yfuture', 'i_ypast_yfuture'] | from y to x: ['i_xypast_yfuture', 'i_ypast_yfuture']
one call:  x to y 0.3371 bits, y to x 0.0123 bits, directionality index 0.930
two calls: x to y 0.3371 bits, y to x 0.0123 bits
2. The copula transform before an estimator that trains nothing.
exact Gaussian value 0.750 bits | ksg without its rank map 0.118 bits | the same with Preprocessing(channel='copula') 0.754 bits
3. A spike at the start of a window.
windows of 0.1 s, the grid starts at 0: 4000 spikes lie in the windows and 3975 slots differ from no_spike_value=0.0, so 25 spikes read as an empty slot
windows of 0.1 s, the grid starts at the first spike: 3998 spikes lie in the windows and 3975 slots differ from no_spike_value=0.0, so 23 spikes read as an empty slot
windows of 0.01 s, the grid starts at 0: 4000 spikes lie in the windows and 3719 slots differ from no_spike_value=0.0, so 281 spikes read as an empty slot
4. An MLP encoder without a hidden layer.
n_layers=0 with the defaults: the layers are ['Linear'], spectral normalisation is off
n_layers=0 with the three settings: the layers are ['Linear'], spectral normalisation is off
n_layers=1 with the three settings: the layers are ['Linear', 'LayerNorm', 'LeakyReLU', 'Dropout', 'Linear', 'Linear'], spectral normalisation is on
MLP.reads with n_layers=0: {'dropout': False, 'norm_layer': False, 'use_spectral_norm': False}
"""
import warnings

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.data.handler import WindowManager
from neural_mi.data.temporal import SpikeWindowDataset
from neural_mi.models.embeddings import MLP

KSG = dict(estimator='ksg', seed=0, verbose=False, show_progress=False)


def part_1():
    """1. Both directions of transfer entropy, in one call and in two calls."""
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + 0.8 * x[t - 1] + rng.standard_normal()
    x, y = x[:, None].astype(np.float32), y[:, None].astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        both = nmi.transfer_entropy(x, y, history_window=2, bidirectional=True, **KSG)
        forward = nmi.transfer_entropy(x, y, history_window=2, **KSG)
        backward = nmi.transfer_entropy(y, x, history_window=2, **KSG)

    def terms(result):
        return [c for c in result.runs.columns if c.startswith('i_')]

    row = both.runs.iloc[0]
    print('terms of the call with bidirectional=True:', terms(both))
    print('terms of the call from x to y:', terms(forward), '| from y to x:', terms(backward))
    print(f"one call:  x to y {row['mi']:.4f} bits, y to x {row['te_yx']:.4f} bits, "
          f"directionality index {row['directionality_index']:.3f}")
    print(f"two calls: x to y {forward.runs.iloc[0]['mi']:.4f} bits, y to x {backward.runs.iloc[0]['mi']:.4f} bits")


def part_2():
    """2. The copula transform before an estimator that trains nothing."""
    rng = np.random.default_rng(1)
    n = 4000
    z = rng.standard_normal(n)
    x = z + 0.5 * rng.standard_normal(n)
    y = z + 0.5 * rng.standard_normal(n)
    exact = -0.5 * np.log2(1 - np.corrcoef(x, y)[0, 1] ** 2)
    heavy = np.exp(4 * x)[:, None].astype(np.float32)        # a monotone map of x with a heavy tail
    y = y[:, None].astype(np.float32)
    plain = nmi.Estimator(name='ksg', params={'gaussianize': False})
    quiet = dict(seed=0, verbose=False, show_progress=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        raw = nmi.run(heavy, y, estimator=plain, **quiet)
        copula = nmi.run(heavy, y, estimator=plain, preprocessing=nmi.Preprocessing(channel='copula'), **quiet)
    print(f"exact Gaussian value {exact:.3f} bits | ksg without its rank map {raw.mi_estimate:.3f} bits | "
          f"the same with Preprocessing(channel='copula') {copula.mi_estimate:.3f} bits")


def part_3():
    """3. A spike at the start of a window."""
    rng = np.random.default_rng(2)
    clock = 1000                                             # the spike times lie on a clock of 1 ms
    spikes = [np.sort(rng.choice(100 * clock, size=2000, replace=False)) / clock for _ in range(2)]
    first = max(s[0] for s in spikes)
    for window, start, label in ((0.1, 0.0, 'the grid starts at 0'), (0.1, first, 'the grid starts at the first spike'),
                                 (0.01, 0.0, 'the grid starts at 0')):
        wm = WindowManager(window_size=window, t_start=start, t_end=100.0)
        ds = SpikeWindowDataset([s.copy() for s in spikes], window_manager=wm)
        ds.move_data_to_windows()
        wt = wm.window_times
        in_windows = sum(int(((s >= wt[0]) & (s < wt[-1] + window)).sum()) for s in spikes)
        stored = int((ds.data.numpy() != ds.no_spike_value).sum())
        print(f"windows of {window:g} s, {label}: {in_windows} spikes lie in the windows and {stored} slots "
              f"differ from no_spike_value={ds.no_spike_value}, so {in_windows - stored} spikes read as an empty slot")


def part_4():
    """4. An MLP encoder without a hidden layer."""
    sizes = dict(input_dim=4, hidden_dim=8, embedding_dim=2)
    settings = dict(dropout=0.5, norm_layer='layer', use_spectral_norm=True)
    for label, encoder in (('n_layers=0 with the defaults', MLP(**sizes, n_layers=0)),
                           ('n_layers=0 with the three settings', MLP(**sizes, n_layers=0, **settings)),
                           ('n_layers=1 with the three settings', MLP(**sizes, n_layers=1, **settings))):
        layers = [type(module).__name__ for module in encoder.modules()
                  if not isinstance(module, torch.nn.Sequential) and not list(module.children())]
        # The library applies `torch.nn.utils.spectral_norm`, and a layer with it has `weight_orig`.
        normalised = any(hasattr(module, 'weight_orig') for module in encoder.modules())
        print(f"{label}: the layers are {layers}, spectral normalisation is {'on' if normalised else 'off'}")
    print('MLP.reads with n_layers=0:', {name: MLP.reads(name, 0) for name in settings})


if __name__ == '__main__':
    for part in (part_1, part_2, part_3, part_4):
        print(part.__doc__)
        part()
