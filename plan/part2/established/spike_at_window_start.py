"""A spike at the start of a window: what the stored windows lose and seven other ways to store it.

Run it with `python plan/part2/established/spike_at_window_start.py`. It trains 395 networks. The
parts 1 to 8 train 330 of them and took about two hours on four cores. `--exact` prints part 1 alone
in a few seconds. `--part5` to `--part12` each print one part alone.

What the library does today. A window of spike times has one row of slots for each neuron. A slot
contains the time of a spike since the start of the window. A slot without a spike contains
`no_spike_value`. The default of this setting is 0.0. A spike exactly at the start of a window is
therefore stored as 0.0 and reads as a slot without a spike. Three parts of the library find the
slots without a spike by their value: the input scaling of spike times (models/embeddings.py,
`ChannelScaling`), the mask of the DeepSets encoder and the corruption of `mode='precision'`
(analysis/precision.py, `_empty_value`).

The eight ways that this script compares.

- `today`: a slot contains the time of its spike since the start of the window. A slot without a
  spike contains 0.0.
- `push`: as `today`, but a spike at the start is stored one millionth of the window after it.
- `to the end`: a slot contains the time from its spike to the end of the window. A slot without
  a spike contains 0.0. A window contains the spikes from its start up to its end without the
  end, so no stored time is 0.
- `-1`: as `today`, but a slot without a spike contains -1.0. This is `no_spike_value=-1.0` of
  today.
- `-window`: as `today`, but a slot without a spike contains minus the window size.
- `one window earlier`: a slot contains the time of its spike since one window before the start,
  so every stored time is at least one window size. A slot without a spike contains 0.0.
- `pad of half a tick`: a slot contains the time of its spike since the start plus half a tick. A
  slot without a spike contains 0.0. For spike times on a clock these are the windows of a grid
  that starts half a tick before the first spike.
- `pad of 5% of the window`: a slot contains the time of its spike since the start plus 5% of the
  window size. A slot without a spike contains 0.0. In a window of 10 ticks this is the pad of
  half a tick.

The script changes no file of the package. For `push`, `to the end`, `one window earlier` and the
two pads it replaces `SpikeWindowDataset.move_data_to_windows` while a call runs. It checks first
that the replacement with the encoding of today returns the tensor of the library. Part 11 uses no
replacement. Its pad is one spike of each side half a tick before the clock, so the grid of the
library starts there.

The three benchmarks.

- The clock benchmark has one neuron on each side and spike times on a clock of one tick. A
  window has no spike, one spike or two spikes, with the probabilities 0.3, 0.4 and 0.3. The two
  sides draw their counts independently. The second spike follows the first after 3 ticks.
  The first spikes of the two sides are coupled by a Gaussian copula with the correlation 0.9
  when both sides have a spike. The information between the two sides is exact, because the
  state of a side is one of a finite number of states. `drop_empty_windows=False` keeps every
  window, so a window with one spike at its start and a window without a spike are both data.
  The times are in ticks. Part 5 and one row of part 6 give them in seconds, with a tick of
  1/1024 s.
- The generator of the library, `generate_spike_pair`, draws spike times that are not on a clock.
  One spike of each side is at the start of a window. It is the spike at time 0 that the
  generator adds to fix the window grid. The generator shows what a way does to an estimate
  when the fault is almost absent.
- The stationary clock benchmark of part 11 has one neuron on each side and spike times on a
  clock of one tick. An event falls on a tick with the probability 0.05. X spikes at the tick of
  an event. Y spikes 0, 1 or 2 ticks after it. The statistics of these spikes do not depend on
  where a window starts, so a shifted window is a window of the same benchmark. Its exact
  information is not computed. Part 11 uses the default call, with `drop_empty_windows=True`. A
  row then contains a spike of each side, so a window of X that is stored as zeros can only be
  one spike at the start. The stored windows of today therefore lose nothing for an encoder that
  reads the slots in their order. Part 11 shows what a way costs where nothing is lost.

The shift of the windows. `Training(shift_windows=True)` is the default of the library. The parts 1
to 8, 10 and 12 use `Training(shift_windows=False)`, because a shifted window covers parts of two
windows of the clock benchmark. Part 9 counts what the default shift changes. The windows of an
epoch of training are moved. None of their spikes is stored as 0.0. The estimate is measured on the
windows without a shift (training/trainer.py, `_eval_x_source`). Of the 8037 spikes of X in these
windows, 859 are stored as 0.0. The two estimates of part 9 say nothing about the fault, because the
shifted windows are no windows of the clock benchmark. Part 11 uses the shift and a benchmark that
allows it.

An estimate is the mean over five seeds of the network, on one draw of the data, with the standard
deviation over the seeds in brackets. Part 7 uses 20 seeds. The parts 7 and 11 compare a way with
the windows of today seed by seed and give the mean of the differences with its standard error. The
column `windows` is the number of windows that a call built. Part 11 is the only part that drops
windows. Its calls keep 2972 of the 7996 windows with the shift and 2973 of the 7997 windows without
it, counted with `RowPlan.of_pair(...).rows()`.

The parts 1 to 8 were run one after another on 4 and 5 Dec 2026, at the commit after B-23
(db5f299). The parts 5, 6 and 7 took 16, 19 and 14 minutes. Part 4 printed at its run that no spike
of the generator is at the start of a window. Part 6 counted one among the spikes of X, so the
heading of part 4 was corrected. The parts 9 to 12 were run on 5 Dec 2026, while step B-24 was
written. A call without an empty list of widths gives the same estimate with and without B-24. One
call of spike times at one seed was compared to the last digit, with the shift and without it. The
output:

1. The clock benchmark: the exact information, and what the windows of today still contain.
  window of 10 ticks, first spike at one of 7 ticks: exact 0.477 bits. The share of first spikes at the start of a window is 0.143.
    slots read in their order: 0.375 bits. slots read as a set: 0.314 bits.
  window of 100 ticks, first spike at one of 97 ticks: exact 0.582 bits. The share of first spikes at the start of a window is 0.010.
    slots read in their order: 0.561 bits. slots read as a set: 0.558 bits.
2. The clock benchmark, window of 10 ticks. Exact 0.477 bits.
  the replacement with the encoding of today returns the tensor of the library: True
  spikes: 8039, of them stored as 0.0 today: 859
  mlp, today                                     0.369 (0.005)   windows 8000
  mlp, push                                      0.371 (0.005)   windows 8000
  mlp, to the end                                0.441 (0.045)   windows 8000
  mlp, -1                                        0.469 (0.011)   windows 8000
  deepsets, today                                0.299 (0.007)   windows 8000
  deepsets, push                                 0.471 (0.013)   windows 8000
  deepsets, to the end                           0.466 (0.014)   windows 8000
  deepsets, -1                                   0.471 (0.010)   windows 8000
3. The clock benchmark, window of 100 ticks, MLP encoder. Exact 0.582 bits.
  mlp, today                                     0.496 (0.012)   windows 8000
  mlp, to the end                                0.516 (0.013)   windows 8000
  mlp, -1                                        0.533 (0.012)   windows 8000
4. The generator of the library, window of 0.01 s, MLP encoder. One spike of each side is at the start of a window.
  coding='timing', exact 1.152 bits
  today, with the input scaling                  1.001 (0.021)   windows 4000
  -1, with the input scaling                     0.981 (0.021)   windows 4000
  to the end, with the input scaling             1.037 (0.050)   windows 4000
  today, without the input scaling               0.510 (0.009)   windows 4000
  -1, without the input scaling                  0.000 (0.000)   windows 4000
  -window, without the input scaling             0.517 (0.008)   windows 4000
  coding='count', exact 1.152 bits
  today, with the input scaling                  1.138 (0.010)   windows 4000
  -1, with the input scaling                     1.148 (0.013)   windows 4000
  to the end, with the input scaling             1.151 (0.012)   windows 4000
  today, without the input scaling               0.632 (0.021)   windows 4000
  -1, without the input scaling                  1.144 (0.012)   windows 4000
  -window, without the input scaling             1.043 (0.008)   windows 4000
5. Times in seconds, MLP encoder: the value of a slot without a spike against the scale of the times.
  the clock benchmark with a tick of 1/1024 s and a window of 10 ticks, exact 0.477 bits. Spikes stored as 0.0 today: 859
  -1, with the input scaling                     0.469 (0.011)   windows 8000
  -window, with the input scaling                0.374 (0.004)   windows 8000
  today, without the input scaling               0.091 (0.004)   windows 8000
  -1, without the input scaling                  0.000 (0.000)   windows 8000
  -window, without the input scaling             0.001 (0.001)   windows 8000
  to the end, without the input scaling          0.014 (0.001)   windows 8000
  the generator of the library, coding='timing', window of 0.01 s, exact 1.152 bits
  -window, with the input scaling                1.024 (0.030)   windows 4000
  to the end, without the input scaling          0.505 (0.006)   windows 4000
6. The time since one window before the start, and 0.0 in a slot without a spike. MLP encoder unless named.
  clock, window of 10 ticks, mlp                 0.386 (0.005)   windows 8000
  clock, window of 10 ticks, deepsets            0.469 (0.004)   windows 8000
  clock, window of 100 ticks                     0.431 (0.011)   windows 8000
  clock in seconds, without the input scaling    0.001 (0.001)   windows 8000
  the generator of the library, coding='timing': 80212 spikes of X, of them stored as 0.0 today: 1
  generator, coding='timing', with the input scaling 0.519 (0.014)   windows 4000
  generator, coding='timing', without the input scaling 0.515 (0.016)   windows 4000
  generator, coding='count', with the input scaling 1.144 (0.009)   windows 4000
  generator, coding='count', without the input scaling 1.048 (0.010)   windows 4000
  three rows that the tables of the parts 2, 4 and 5 lack
  generator, count, to the end, no scaling       0.535 (0.009)   windows 4000
  clock, 10 ticks, -window in ticks, scaling     0.440 (0.005)   windows 8000
  the five estimates of the row 'mlp, to the end' of part 2: 0.397, 0.477, 0.390, 0.462, 0.481
7. The generator of the library with the input scaling, MLP encoder, 20 seeds. One spike of each side is at the start of a window.
  coding='timing', exact 1.152 bits
  today                                          0.994 (0.043)   windows 4000
    the first five seeds, as in part 4: 1.001 (0.021)
  -1                                             0.985 (0.023)   windows 4000
    the first five seeds, as in part 4: 0.981 (0.021)
    minus today, seed by seed: mean -0.009, standard error 0.010
  to the end                                     1.038 (0.038)   windows 4000
    the first five seeds, as in part 4: 1.037 (0.050)
    minus today, seed by seed: mean +0.044, standard error 0.013
  coding='count', exact 1.152 bits
  today                                          1.142 (0.012)   windows 4000
    the first five seeds, as in part 4: 1.138 (0.010)
  -1                                             1.150 (0.009)   windows 4000
    the first five seeds, as in part 4: 1.148 (0.013)
    minus today, seed by seed: mean +0.008, standard error 0.002
  to the end                                     1.152 (0.011)   windows 4000
    the first five seeds, as in part 4: 1.151 (0.012)
    minus today, seed by seed: mean +0.010, standard error 0.003
8. An encoder without bias terms, `Model(bias=False)`: what a window without a spike embeds to.
  a slot without a spike contains 0.0: the largest absolute entry of the embedding is 0.0000
  a slot without a spike contains -1.0: the largest absolute entry of the embedding is 0.0801
9. The default of the library, `Training(shift_windows=True)`, on the clock benchmark with a window of 10 ticks. Exact 0.477 bits.
  the rows without a shift, on which the estimate is measured: 8037 spikes of X, of them stored as 0.0: 859
  the rows of one epoch of training, moved by 4.963 ticks: 8037 spikes of X, of them stored as 0.0: 0
  the rows of one epoch of training, moved by 7.682 ticks: 8038 spikes of X, of them stored as 0.0: 0
  the rows of one epoch of training, moved by 0.885 ticks: 8036 spikes of X, of them stored as 0.0: 0
  mlp, today, with the shift                     0.078 (0.029)   windows 7999
  mlp, -1, with the shift                        0.107 (0.098)   windows 7999
10. A pad of half a tick: the window grid starts half a tick before the first spike, so no spike is at the start of a window. MLP encoder, without the shift.
  window of 10 ticks, exact 0.477                0.458 (0.018)   windows 8000
  window of 100 ticks, exact 0.582               0.499 (0.009)   windows 8000
11. A clock benchmark whose statistics do not depend on where a window starts. Window of 10 ticks, MLP encoder, the default call apart from the label of a row. A row of this benchmark contains a spike of each side, so a window of X that is stored as zeros can only be one spike at the start. The stored windows therefore lose nothing, and the rows show what a way costs.
  spikes of X: 3992, of them at the start of a window: 378
  Training(shift_windows=True)
  today                                          1.998 (0.048)   windows 7996
  -1                                             1.867 (0.078)   windows 7996
    minus today, seed by seed: mean -0.132, standard error 0.034
  a pad of half a tick                           1.972 (0.031)   windows 7996
    minus today, seed by seed: mean -0.027, standard error 0.019
  Training(shift_windows=False)
  today                                          2.003 (0.054)   windows 7997
  -1                                             1.942 (0.053)   windows 7997
    minus today, seed by seed: mean -0.061, standard error 0.009
  a pad of half a tick                           1.992 (0.058)   windows 7997
    minus today, seed by seed: mean -0.011, standard error 0.006
12. A pad of 5% of the window: a slot contains the time of its spike since the start plus 5% of the window size, and a slot without a spike contains 0.0. No stored time is 0. MLP encoder, without the shift, as the parts 3 and 4.
  the clock benchmark, window of 100 ticks       0.533 (0.006)   windows 8000
  the generator, coding='timing'                 0.985 (0.034)   windows 4000
  the generator, coding='count'                  1.138 (0.010)   windows 4000
"""
import contextlib
import sys
import warnings

import numpy as np
import torch
from scipy.stats import multivariate_normal, norm

import neural_mi as nmi
from neural_mi.data.handler import WindowManager
from neural_mi.data.temporal import SpikeWindowDataset
from neural_mi.generators.oracle import generate_spike_pair

P_COUNT = np.array([0.3, 0.4, 0.3])   # the probability of 0, 1 and 2 spikes in a window, the same on both sides
RHO = 0.9                             # the correlation of the copula of the two first spikes
GAP = 3                               # the ticks from the first spike of a window to its second
SEEDS = range(5)
N_WINDOWS = 8000
FIXED = dict(training=nmi.Training(shift_windows=False), show_progress=False)


# ---------------------------------------------------------------------------
# The clock benchmark and its exact values
# ---------------------------------------------------------------------------

def copula_table(m):
    """P(tick_x = i, tick_y = j) for tick = floor(m * Phi(g)), with two Gaussians of correlation RHO."""
    edges = norm.ppf(np.linspace(0, 1, m + 1))
    edges[0], edges[-1] = -8.0, 8.0
    cov = [[1, RHO], [RHO, 1]]
    cdf = np.array([[multivariate_normal.cdf([a, b], mean=[0, 0], cov=cov) for b in edges] for a in edges])
    table = cdf[1:, 1:] - cdf[:-1, 1:] - cdf[1:, :-1] + cdf[:-1, :-1]
    return table / table.sum()


def joint_states(m):
    """The joint distribution of the state of X and the state of Y in one window.

    State 0 is a window without a spike. The states 1 to m are one spike at the tick 0 to m - 1. The
    states m + 1 to 2m are two spikes with the first one at the tick 0 to m - 1."""
    copula, uniform = copula_table(m), np.full(m, 1.0 / m)
    joint = np.zeros((1 + 2 * m, 1 + 2 * m))
    for nx in range(3):
        for ny in range(3):
            rows = [0] if nx == 0 else list(range(1 + (nx - 1) * m, 1 + nx * m))
            cols = [0] if ny == 0 else list(range(1 + (ny - 1) * m, 1 + ny * m))
            block = (np.ones((1, 1)) if nx == 0 and ny == 0 else uniform[None, :] if nx == 0
                     else uniform[:, None] if ny == 0 else copula)
            joint[np.ix_(rows, cols)] += P_COUNT[nx] * P_COUNT[ny] * block
    return joint


def stored_as_one(joint, groups):
    """The joint distribution when the states of each group are stored as the same window."""
    label = np.arange(joint.shape[0])
    for group in groups:
        label[list(group)] = min(group)
    out = np.zeros_like(joint)
    np.add.at(out, (label[:, None], label[None, :]), joint)
    return out


def bits(joint):
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nonzero = joint > 0
    return float((joint[nonzero] * np.log2(joint[nonzero] / (px @ py)[nonzero])).sum())


def clock_spikes(width, m, seed=100):
    """The spike times of the clock benchmark. Window k covers the ticks from k * width to (k + 1) * width - 1."""
    rng = np.random.default_rng(seed)
    g = rng.multivariate_normal([0, 0], [[1, RHO], [RHO, 1]], size=N_WINDOWS)
    ticks = np.minimum((norm.cdf(g) * m).astype(int), m - 1)
    counts = rng.choice(3, size=(N_WINDOWS, 2), p=P_COUNT)
    counts[0], ticks[0] = 1, 0        # the window grid starts at the first spike, so both sides spike at time 0
    sides = []
    for side in range(2):
        first = np.arange(N_WINDOWS) * width + ticks[:, side]
        times = np.concatenate([first[counts[:, side] >= 1], first[counts[:, side] == 2] + GAP])
        sides.append([np.sort(times).astype(np.float64)])
    return sides


# ---------------------------------------------------------------------------
# The ways to store a window
# ---------------------------------------------------------------------------

STORED_TIME = {
    'today': lambda since_start, window: since_start,
    'push': lambda since_start, window: np.maximum(since_start, 1e-6 * window),
    'to the end': lambda since_start, window: window - since_start,
    'one window earlier': lambda since_start, window: since_start + window,
    'pad of half a tick': lambda since_start, window: since_start + 0.5,
    'pad of 5% of the window': lambda since_start, window: since_start + 0.05 * window,
}
_library = SpikeWindowDataset.move_data_to_windows


@contextlib.contextmanager
def stored(way):
    """Store the time of a spike in another way while the block runs. A slot without a spike keeps the
    `no_spike_value` of the call."""
    def move(self):
        value, self.no_spike_value = self.no_spike_value, float('nan')
        _library(self)                 # NaN marks the slots without a spike, whatever a spike time is
        self.no_spike_value = value
        since_start = self.data.cpu().numpy()
        with np.errstate(invalid='ignore'):
            times = STORED_TIME[way](since_start, self.window_manager.window_size)
        out = np.where(np.isnan(since_start), value, times).astype(np.float32)
        self.data = torch.tensor(out, device=self.data_device)
    SpikeWindowDataset.move_data_to_windows = move
    try:
        yield
    finally:
        SpikeWindowDataset.move_data_to_windows = _library


# The rows of a table: a label, the way to store a time, and the value of a slot without a spike.
WAYS = {'today': ('today', 0.0), 'push': ('push', 0.0), 'to the end': ('to the end', 0.0), '-1': ('today', -1.0)}


def estimates(x, y, window, way, value, model=None, seeds=SEEDS, fixed=FIXED, **spike_params):
    """The estimate of each seed, in bits, and the number of windows that the first call built."""
    params = {'window_size': float(window), 'no_spike_value': float(value), **spike_params}
    out = []
    for seed in seeds:
        with stored(way), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.run(x, y, processing=nmi.Processing(x='spike', x_params=params), model=model, seed=seed,
                             **fixed)
        out.append(result.mi_estimate)
        if seed == 0:
            built = int(result.runs.iloc[0]['n_windows_built'])
    return np.array(out), built


def line(label, values, built):
    print(f"  {label:<46} {values.mean():.3f} ({values.std(ddof=1):.3f})   windows {built}", flush=True)


# ---------------------------------------------------------------------------
# The twelve parts
# ---------------------------------------------------------------------------

def part_1():
    print("1. The clock benchmark: the exact information, and what the windows of today still contain.")
    for width, m in ((10, 7), (100, 97)):
        joint = joint_states(m)
        in_order = stored_as_one(joint, [(0, 1)])
        as_a_set = stored_as_one(joint, [(0, 1), (m + 1, 1 + GAP)])
        share = 1.0 / m
        print(f"  window of {width} ticks, first spike at one of {m} ticks: exact {bits(joint):.3f} bits. "
              f"The share of first spikes at the start of a window is {share:.3f}.")
        print(f"    slots read in their order: {bits(in_order):.3f} bits. "
              f"slots read as a set: {bits(as_a_set):.3f} bits.")


def part_2():
    print("2. The clock benchmark, window of 10 ticks. Exact 0.477 bits.")
    x, y = clock_spikes(10, 7)
    wm = dict(window_size=10.0, t_start=0.0, t_end=float(N_WINDOWS * 10))
    plain = SpikeWindowDataset(x, window_manager=WindowManager(**wm)).data
    with stored('today'):
        same = SpikeWindowDataset(x, window_manager=WindowManager(**wm)).data
    print(f"  the replacement with the encoding of today returns the tensor of the library: "
          f"{bool(torch.equal(plain, same))}")
    print(f"  spikes: {len(x[0])}, of them stored as 0.0 today: "
          f"{int(len(x[0]) - (plain != 0).sum())}")
    for encoder in ('mlp', 'deepsets'):
        for label, (way, value) in WAYS.items():
            values, built = estimates(x, y, 10, way, value, model=nmi.Model(embedding_model=encoder),
                                      n_seconds=float(N_WINDOWS * 10), drop_empty_windows=False)
            line(f"{encoder}, {label}", values, built)


def part_3():
    print("3. The clock benchmark, window of 100 ticks, MLP encoder. Exact 0.582 bits.")
    x, y = clock_spikes(100, 97)
    for label in ('today', 'to the end', '-1'):
        way, value = WAYS[label]
        values, built = estimates(x, y, 100, way, value, n_seconds=float(N_WINDOWS * 100),
                                  drop_empty_windows=False)
        line(f"mlp, {label}", values, built)


def part_4():
    print("4. The generator of the library, window of 0.01 s, MLP encoder. One spike of each side is at the start of a "
          "window.")
    window = 0.01
    for coding in ('timing', 'count'):
        x, y, exact = generate_spike_pair(n_windows=4000, window_size=window, coding=coding, seed=7)
        print(f"  coding='{coding}', exact {exact:.3f} bits")
        rows = [('today, with the input scaling', 'today', 0.0, 'auto'),
                ('-1, with the input scaling', 'today', -1.0, 'auto'),
                ('to the end, with the input scaling', 'to the end', 0.0, 'auto'),
                ('today, without the input scaling', 'today', 0.0, 'none'),
                ('-1, without the input scaling', 'today', -1.0, 'none'),
                ('-window, without the input scaling', 'today', -window, 'none')]
        for label, way, value, scaling in rows:
            values, built = estimates(x, y, window, way, value, model=nmi.Model(input_scaling=scaling))
            line(label, values, built)


def part_5():
    print("5. Times in seconds, MLP encoder: the value of a slot without a spike against the scale of the times.")
    tick = 2.0 ** -10                 # a tick that a float stores exactly, so a spike at a start is stored as 0.0
    window = 10 * tick
    x, y = [[side[0] * tick] for side in clock_spikes(10, 7)]
    wm = dict(window_size=window, t_start=0.0, t_end=N_WINDOWS * window)
    plain = SpikeWindowDataset(x, window_manager=WindowManager(**wm)).data
    print(f"  the clock benchmark with a tick of 1/1024 s and a window of 10 ticks, exact 0.477 bits. "
          f"Spikes stored as 0.0 today: {int(len(x[0]) - (plain != 0).sum())}")
    rows = [('-1, with the input scaling', 'today', -1.0, 'auto'),
            ('-window, with the input scaling', 'today', -window, 'auto'),
            ('today, without the input scaling', 'today', 0.0, 'none'),
            ('-1, without the input scaling', 'today', -1.0, 'none'),
            ('-window, without the input scaling', 'today', -window, 'none'),
            ('to the end, without the input scaling', 'to the end', 0.0, 'none')]
    for label, way, value, scaling in rows:
        values, built = estimates(x, y, window, way, value, model=nmi.Model(input_scaling=scaling),
                                  n_seconds=N_WINDOWS * window, drop_empty_windows=False)
        line(label, values, built)
    window = 0.01
    x, y, exact = generate_spike_pair(n_windows=4000, window_size=window, coding='timing', seed=7)
    print(f"  the generator of the library, coding='timing', window of 0.01 s, exact {exact:.3f} bits")
    for label, way, value, scaling in [('-window, with the input scaling', 'today', -window, 'auto'),
                                       ('to the end, without the input scaling', 'to the end', 0.0, 'none')]:
        values, built = estimates(x, y, window, way, value, model=nmi.Model(input_scaling=scaling))
        line(label, values, built)


def part_6():
    print("6. The time since one window before the start, and 0.0 in a slot without a spike. MLP encoder unless named.")
    way = 'one window earlier'
    x, y = clock_spikes(10, 7)
    for encoder in ('mlp', 'deepsets'):
        values, built = estimates(x, y, 10, way, 0.0, model=nmi.Model(embedding_model=encoder),
                                  n_seconds=float(N_WINDOWS * 10), drop_empty_windows=False)
        line(f"clock, window of 10 ticks, {encoder}", values, built)
    x, y = clock_spikes(100, 97)
    values, built = estimates(x, y, 100, way, 0.0, n_seconds=float(N_WINDOWS * 100), drop_empty_windows=False)
    line("clock, window of 100 ticks", values, built)
    tick = 2.0 ** -10
    x, y = [[side[0] * tick] for side in clock_spikes(10, 7)]
    values, built = estimates(x, y, 10 * tick, way, 0.0, model=nmi.Model(input_scaling='none'),
                              n_seconds=N_WINDOWS * 10 * tick, drop_empty_windows=False)
    line("clock in seconds, without the input scaling", values, built)
    for coding in ('timing', 'count'):
        x, y, exact = generate_spike_pair(n_windows=4000, window_size=0.01, coding=coding, seed=7)
        if coding == 'timing':
            wm = dict(window_size=0.01, t_start=0.0, t_end=4000 * 0.01)
            plain = SpikeWindowDataset(x, window_manager=WindowManager(**wm)).data
            n_spikes = sum(len(train) for train in x)
            print(f"  the generator of the library, coding='timing': {n_spikes} spikes of X, of them stored as 0.0 "
                  f"today: {int(n_spikes - (plain != 0).sum())}", flush=True)
        for label, scaling in (('with the input scaling', 'auto'), ('without the input scaling', 'none')):
            values, built = estimates(x, y, 0.01, way, 0.0, model=nmi.Model(input_scaling=scaling))
            line(f"generator, coding='{coding}', {label}", values, built)
    print("  three rows that the tables of the parts 2, 4 and 5 lack", flush=True)
    values, built = estimates(x, y, 0.01, 'to the end', 0.0, model=nmi.Model(input_scaling='none'))
    line("generator, count, to the end, no scaling", values, built)
    x, y = clock_spikes(10, 7)
    values, built = estimates(x, y, 10, 'today', -10.0, n_seconds=float(N_WINDOWS * 10), drop_empty_windows=False)
    line("clock, 10 ticks, -window in ticks, scaling", values, built)
    # The row of part 2 with the largest spread, seed by seed.
    values, _ = estimates(x, y, 10, 'to the end', 0.0, model=nmi.Model(embedding_model='mlp'),
                          n_seconds=float(N_WINDOWS * 10), drop_empty_windows=False)
    print("  the five estimates of the row 'mlp, to the end' of part 2: " + ", ".join(f"{v:.3f}" for v in values))


def part_7():
    print("7. The generator of the library with the input scaling, MLP encoder, 20 seeds. One spike of each side is at "
          "the start of a window.")
    for coding in ('timing', 'count'):
        x, y, exact = generate_spike_pair(n_windows=4000, window_size=0.01, coding=coding, seed=7)
        print(f"  coding='{coding}', exact {exact:.3f} bits", flush=True)
        today = None
        for label in ('today', '-1', 'to the end'):
            way, value = WAYS[label]
            values, built = estimates(x, y, 0.01, way, value, model=nmi.Model(input_scaling='auto'), seeds=range(20))
            line(label, values, built)
            print(f"    the first five seeds, as in part 4: {values[:5].mean():.3f} ({values[:5].std(ddof=1):.3f})",
                  flush=True)
            if today is None:
                today = values
            else:
                gap = values - today
                print(f"    minus today, seed by seed: mean {gap.mean():+.3f}, standard error "
                      f"{gap.std(ddof=1) / np.sqrt(len(gap)):.3f}", flush=True)


def part_8():
    print("8. An encoder without bias terms, `Model(bias=False)`: what a window without a spike embeds to.")
    from neural_mi.utils import build_critic
    for value in (0.0, -1.0):
        torch.manual_seed(0)
        spike = {'no_spike_value': value}
        critic = build_critic('separable', dict(
            input_dim_x=2, input_dim_y=2, n_channels_x=1, n_channels_y=1, window_size_x=2, window_size_y=2,
            embedding_model='mlp', embedding_dim=4, hidden_dim=16, bias=False, processor_type_x='spike',
            processor_type_y='spike', processor_params_x=spike, processor_params_y=spike,
            input_scaling_x='times', input_scaling_y='times'))
        with torch.no_grad():
            embedding = critic.embedding_net_x(torch.full((1, 1, 2), value))
        print(f"  a slot without a spike contains {value}: the largest absolute entry of the embedding is "
              f"{float(embedding.abs().max()):.4f}")


def part_9():
    print("9. The default of the library, `Training(shift_windows=True)`, on the clock benchmark with a window of "
          "10 ticks. Exact 0.477 bits.")
    from neural_mi.data.plan import RowPlan
    x, y = clock_spikes(10, 7)
    spike = dict(window_size=10.0, n_seconds=float(N_WINDOWS * 10), drop_empty_windows=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rows = RowPlan.of_pair(x, y, {'processor_type_x': 'spike', 'processor_params_x': spike,
                                      'shift_windows': True}).rows()
    starts, shifter = rows['times'], rows['shifter']

    def count(windows, shift):
        inside = int(((x[0] >= starts[0] + shift) & (x[0] < starts[-1] + 10.0 + shift)).sum())
        return inside, inside - int((windows['x'] != 0).sum())

    inside, at_start = count(rows['windows'], 0.0)
    print(f"  the rows without a shift, on which the estimate is measured: {inside} spikes of X, of them stored "
          f"as 0.0: {at_start}")
    generator = torch.Generator().manual_seed(0)
    for _ in range(3):
        shift = shifter.random_shift(generator)
        inside, at_start = count(shifter.windows_at(shift), shift)
        print(f"  the rows of one epoch of training, moved by {shift:.3f} ticks: {inside} spikes of X, of them "
              f"stored as 0.0: {at_start}")
    for label in ('today', '-1'):
        way, value = WAYS[label]
        values, built = estimates(x, y, 10, way, value, fixed=dict(show_progress=False),
                                  n_seconds=float(N_WINDOWS * 10), drop_empty_windows=False)
        line(f"mlp, {label}, with the shift", values, built)


def part_10():
    print("10. A pad of half a tick: the window grid starts half a tick before the first spike, so no spike is at "
          "the start of a window. MLP encoder, without the shift.")
    for width, m, exact in ((10, 7, 0.477), (100, 97, 0.582)):
        x, y = clock_spikes(width, m)
        values, built = estimates(x, y, width, 'pad of half a tick', 0.0, n_seconds=float(N_WINDOWS * width),
                                  drop_empty_windows=False)
        line(f"window of {width} ticks, exact {exact}", values, built)


def stationary_clock_spikes(n_ticks=N_WINDOWS * 10, seed=200):
    """Spike times on a clock of one tick whose statistics do not depend on where a window starts. An event
    falls on a tick with the probability 0.05. X spikes at the tick of an event. Y spikes 0, 1 or 2 ticks
    after it."""
    rng = np.random.default_rng(seed)
    events = np.flatnonzero(rng.random(n_ticks) < 0.05)
    delayed = np.unique(events + rng.integers(0, 3, size=len(events)))
    return [events.astype(np.float64)], [delayed.astype(np.float64)]


def part_11():
    print("11. A clock benchmark whose statistics do not depend on where a window starts. Window of 10 ticks, MLP "
          "encoder, the default call apart from the label of a row. A row of this benchmark contains a spike "
          "of each side, so a window of X that is stored as zeros can only be one spike at the start. The stored "
          "windows therefore lose nothing, and the rows show what a way costs.")
    x, y = stationary_clock_spikes()
    # The library refuses a negative spike time, so every spike is 10 ticks later. One spike of each side at
    # `start` fixes where the window grid starts. A grid that starts at 10 is on the clock. A grid that starts
    # at 9.5 contains the same spikes in the same windows, and no spike of the clock is at the start of a window.
    starting_at = lambda side, start: [np.concatenate([[start], side[0] + 10.0])]
    manager = dict(window_size=10.0, t_start=10.0, t_end=float(N_WINDOWS * 10 + 10))
    stored_x = SpikeWindowDataset(starting_at(x, 10.0), window_manager=WindowManager(**manager)).data
    print(f"  spikes of X: {len(x[0]) + 1}, of them at the start of a window: "
          f"{int(len(x[0]) + 1 - (stored_x != 0).sum())}")
    for shift in (True, False):
        print(f"  Training(shift_windows={shift})")
        today = None
        for label, start, value in (('today', 10.0, 0.0), ('-1', 10.0, -1.0), ('a pad of half a tick', 9.5, 0.0)):
            values, built = estimates(starting_at(x, start), starting_at(y, start), 10, 'today', value,
                                      fixed=dict(training=nmi.Training(shift_windows=shift), show_progress=False))
            line(label, values, built)
            if today is None:
                today = values
            else:
                gap = values - today
                print(f"    minus today, seed by seed: mean {gap.mean():+.3f}, standard error "
                      f"{gap.std(ddof=1) / np.sqrt(len(gap)):.3f}", flush=True)


def part_12():
    print("12. A pad of 5% of the window: a slot contains the time of its spike since the start plus 5% of the "
          "window size, and a slot without a spike contains 0.0. No stored time is 0. MLP encoder, without the "
          "shift, as the parts 3 and 4.")
    way = 'pad of 5% of the window'
    x, y = clock_spikes(100, 97)
    values, built = estimates(x, y, 100, way, 0.0, n_seconds=float(N_WINDOWS * 100), drop_empty_windows=False)
    line("the clock benchmark, window of 100 ticks", values, built)
    for coding in ('timing', 'count'):
        x, y, exact = generate_spike_pair(n_windows=4000, window_size=0.01, coding=coding, seed=7)
        values, built = estimates(x, y, 0.01, way, 0.0)
        line(f"the generator, coding='{coding}'", values, built)


if __name__ == '__main__':
    for flag, part in (('--part5', part_5), ('--part6', part_6), ('--part7', part_7), ('--part8', part_8),
                       ('--part9', part_9), ('--part10', part_10), ('--part11', part_11), ('--part12', part_12)):
        if flag in sys.argv:
            part()
            sys.exit()
    part_1()
    if '--exact' not in sys.argv:
        part_2()
        part_3()
        part_4()
        part_5()
        part_6()
        part_7()
        part_8()
        part_9()
        part_10()
        part_11()
        part_12()
