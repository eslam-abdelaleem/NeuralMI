"""A spike at the start of a window: what the stored windows lose and five other ways to store them.

Run it with `python plan/part2/established/spike_at_window_start.py`. It takes about two hours on
four cores, because it trains 330 networks. `--exact` prints part 1 alone in a few seconds.
`--part5`, `--part6`, `--part7` and `--part8` each print one part alone.

What the library does today. A window of spike times has one row of slots for each neuron. A slot
contains the time of a spike since the start of the window. A slot without a spike contains
`no_spike_value`. The default of this setting is 0.0. A spike exactly at the start of a window is
therefore stored as 0.0 and reads as a slot without a spike. Three parts of the library find the
slots without a spike by their value: the input scaling of spike times (models/embeddings.py,
`ChannelScaling`), the mask of the DeepSets encoder and the corruption of `mode='precision'`
(analysis/precision.py, `_empty_value`).

The six ways that this script compares.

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

The script changes no file of the package. For `push`, `to the end` and `one window earlier` it
replaces `SpikeWindowDataset.move_data_to_windows` while a call runs. It checks first that the
replacement with the encoding of today returns the tensor of the library.

The two benchmarks.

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

Every call uses `Training(shift_windows=False)`, because a shifted window covers parts of two
windows of a benchmark. An estimate is the mean over five seeds of the network, on one draw of the
data, with the standard deviation over the seeds in brackets. Part 7 uses 20 seeds. It compares a
way with the windows of today seed by seed and gives the mean of the 20 differences with its
standard error.

The parts were run one after another on 4 and 5 Dec 2026, at the commit after B-23 (db5f299).
The parts 5, 6 and 7 took 16, 19 and 14 minutes. Part 4 printed at its run that no spike of the
generator is at the start of a window. Part 6 counted one among the spikes of X, so the heading
of part 4 was corrected. The output:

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


def estimates(x, y, window, way, value, model=None, seeds=SEEDS, **spike_params):
    """The estimate of each seed, in bits, and the number of windows that the first call built."""
    params = {'window_size': float(window), 'no_spike_value': float(value), **spike_params}
    out = []
    for seed in seeds:
        with stored(way), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.run(x, y, processing=nmi.Processing(x='spike', x_params=params), model=model, seed=seed,
                             **FIXED)
        out.append(result.mi_estimate)
        if seed == 0:
            built = int(result.runs.iloc[0]['n_windows_built'])
    return np.array(out), built


def line(label, values, built):
    print(f"  {label:<46} {values.mean():.3f} ({values.std(ddof=1):.3f})   windows {built}", flush=True)


# ---------------------------------------------------------------------------
# The eight parts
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


if __name__ == '__main__':
    for flag, part in (('--part5', part_5), ('--part6', part_6), ('--part7', part_7), ('--part8', part_8)):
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
