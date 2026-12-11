"""Whether the moved windows of the signals of a call still cover the same time, on every path.

The owner asked on 11 Dec 2026: with the offset of the windows on, are the windows of both signals still perfectly
paired, with a slightly different start? This script answers for each way in which two signals can lie in time.
It trains nothing.

Each sample of a continuous signal holds its own time in ms, and each label of a categorical signal holds its
sample number modulo 50. The first value of a row therefore gives the time at which that row starts. A categorical
row is read from its first slot that holds a label, and the rows whose first slot is empty are counted. A spike
signal has a known train with irregular gaps. Each of its rows is compared with the spikes of the window that
starts at the time of the row plus the offset, and the rows that differ are counted. For each offset the script
compares the distance between the starts of row i of two signals with the same distance in the unmoved rows. A
difference means that one signal moved against the other.

Each line gives two results. "today" takes the offsets that the plan draws: every whole sample of the first signal
inside one step for rows cut by sample number (the route 'unfold'), and 200 draws of a time inside one step for a
grid in time (the route 'grid'). "whole periods of every signal" takes only the offsets that are a whole number of
periods of every signal that is read by its samples (ruling G-32). Where the periods do not divide each other, a
third result takes the whole periods of the slowest signal alone. All three use the shifter of the library as it
is. A reader on a smaller model checked an earlier form of this script on 11 Dec 2026. It found that rows with an
empty first slot were left out of the result, that no line read the rows of a spike signal, and that no line had
a categorical signal beside a continuous one on the same clock on a grid in time. This form has the three.

Part 5 has two calls whose signals come without a clock. The owner said on 11 Dec 2026 that two signals of
different size have different rates, and that the rates should then be specified. The part shows which samples a
row pairs when they are not, and what the call says.

Run it with `python plan/part2/established/moved_rows_of_every_path.py 2>/dev/null`. It takes about a minute. The
lines below are its output of 11 Dec 2026 on commit f2a49a2.

Part 1 | one sample rate, continuous signals
plain arrays, window_size=10 | route 'unfold' | 199 rows | today: 0 of 10 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
100 Hz and 100 Hz with a sample_rate, window_size=0.1 | route 'unfold' | 199 rows | today: 0 of 10 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
the same time stamps | route 'unfold' | 199 rows | today: 0 of 10 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
Y is 0.3 periods late | route 'unfold' | 199 rows | today: 0 of 10 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
Y starts 3 periods later | route 'grid' | 198 rows | today: 0 of 200 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
Y starts 3.3 periods later | route 'grid' | 198 rows | today: 57 of 200 offsets move the signals apart, by up to 10.0 ms (1.00 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 10 offsets move the signals apart
Y starts 3.5 periods later | route 'grid' | 198 rows | today: 107 of 200 offsets move the signals apart, by up to 10.0 ms (1.00 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 10 offsets move the signals apart
Y starts 3.3 periods later, window of one sample | route 'grid' | 1995 rows | today: 60 of 200 offsets move the signals apart, by up to 10.0 ms (1.00 periods of the slowest signal read by its samples) | whole periods of every signal: the only such offset is 0, so the rows do not move
the same time stamps with a jitter of 5 % | route 'grid' | 199 rows | today: 0 of 200 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
time stamps with a jitter of 5 % of their own | route 'grid' | 199 rows | today: 0 of 200 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
X misses 50 samples | route 'grid' | 194 rows | today: 0 of 200 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
overlapping windows, window_size=0.1, step_size=0.02 | route 'unfold' | 995 rows | today: 0 of 2 offsets move the signals apart | whole periods of every signal: 0 of 2 offsets move the signals apart
Part 2 | two sample rates
100 Hz and 50 Hz, window_size=0.1 | route 'unfold' | 199 rows | today: 5 of 10 offsets move the signals apart, by up to 10.0 ms (0.50 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 5 offsets move the signals apart
100 Hz and 20 Hz, window_size=0.05 | route 'unfold' | 399 rows | today: 4 of 5 offsets move the signals apart, by up to 40.0 ms (0.80 periods of the slowest signal read by its samples) | whole periods of every signal: the only such offset is 0, so the rows do not move
100 Hz and 20 Hz, window_size=0.1 | route 'unfold' | 199 rows | today: 8 of 10 offsets move the signals apart, by up to 40.0 ms (0.80 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 2 offsets move the signals apart
100 Hz and 20 Hz, window_size=0.5 | route 'unfold' | 39 rows | today: 40 of 50 offsets move the signals apart, by up to 40.0 ms (0.80 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 10 offsets move the signals apart
20 Hz and 100 Hz, the other order, window_size=0.5 | route 'unfold' | 39 rows | today: 0 of 10 offsets move the signals apart | whole periods of every signal: 0 of 10 offsets move the signals apart
1 kHz and 100 Hz, window_size=0.1 | route 'unfold' | 199 rows | today: 90 of 100 offsets move the signals apart, by up to 9.0 ms (0.90 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 10 offsets move the signals apart
100 Hz and 30 Hz, window_size=0.1 | route 'unfold' | 199 rows | today: 9 of 10 offsets move the signals apart, by up to 23.3 ms (0.70 periods of the slowest signal read by its samples) | whole periods of every signal: the only such offset is 0, so the rows do not move | whole periods of the slowest signal alone: 2 of 3 offsets move the signals apart, by up to 3.3 ms (0.10 periods of the slowest signal read by its samples)
30 Hz and 1 kHz, the slower signal first, window_size=0.1 | route 'unfold' | 199 rows | today: 2 of 3 offsets move the signals apart, by up to 0.3 ms (0.01 periods of the slowest signal read by its samples) | whole periods of every signal: the only such offset is 0, so the rows do not move | whole periods of the slowest signal alone: 2 of 3 offsets move the signals apart, by up to 0.3 ms (0.01 periods of the slowest signal read by its samples)
100 Hz and 25 Hz, window_size=0.2, step_size=0.07 | route 'grid' | 282 rows | today: 170 of 200 offsets move the signals apart, by up to 40.0 ms (1.00 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 2 offsets move the signals apart
100 Hz and 50 Hz, window_size=0.1, step_size=0.02 | route 'unfold' | 995 rows | today: 1 of 2 offsets move the signals apart, by up to 10.0 ms (0.50 periods of the slowest signal read by its samples) | whole periods of every signal: the only such offset is 0, so the rows do not move
100 Hz, 50 Hz and 20 Hz (X, W and Y), window_size=0.5 | route 'unfold' | 39 rows | today: 45 of 50 offsets move the signals apart, by up to 40.0 ms (0.80 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 5 offsets move the signals apart | whole periods of the slowest signal alone: 5 of 10 offsets move the signals apart, by up to 10.0 ms (0.20 periods of the slowest signal read by its samples)
100 Hz and 20 Hz read with interpolation_method='linear', window_size=0.1 | route 'grid' | 199 rows | today: 199 of 200 offsets move the signals apart, by up to 5.5 ms (0.55 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 10 offsets move the signals apart
Part 3 | spike times
spike times and 20 Hz, window_size=0.05 | route 'grid' | 398 rows | today: 200 of 200 offsets move the signals apart, by up to 27.2 ms (0.54 periods of the slowest signal read by its samples) | whole periods of every signal: the only such offset is 0, so the rows do not move
spike times and 20 Hz, window_size=0.5 | route 'grid' | 38 rows | today: 200 of 200 offsets move the signals apart, by up to 27.3 ms (0.55 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 10 offsets move the signals apart
spike times and 100 Hz, window_size=0.05 | route 'grid' | 398 rows | today: 200 of 200 offsets move the signals apart, by up to 5.5 ms (0.55 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 5 offsets move the signals apart
spike times and 1 kHz, window_size=0.05 | route 'grid' | 398 rows | today: 192 of 200 offsets move the signals apart, by up to 0.5 ms (0.54 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 50 offsets move the signals apart
spike times and 100 Hz read with interpolation_method='linear', window_size=0.05 | route 'grid' | 398 rows | today: 0 of 200 offsets move the signals apart | whole periods of every signal: no signal is read by its samples, so every time is such an offset
spike times and spike times, window_size=0.05 | route 'grid' | 399 rows | today: 0 of 200 offsets move the signals apart | whole periods of every signal: no signal is read by its samples, so every time is such an offset
Part 4 | a categorical signal
100 Hz and labels at 100 Hz with a sample_rate, window_size=0.05 | route 'unfold' | 399 rows | today: 0 of 5 offsets move the signals apart | whole periods of every signal: 0 of 5 offsets move the signals apart
100 Hz and labels at 20 Hz, window_size=0.1 | route 'unfold' | 199 rows | today: 8 of 10 offsets move the signals apart, by up to 40.0 ms (0.80 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 2 offsets move the signals apart
the same time stamps, labels start 3 periods later | route 'grid' | 398 rows | today: 101 of 200 offsets move the signals apart, by up to 10.0 ms (1.00 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 5 offsets move the signals apart. The first slot is empty in 675 of 1990 rows
the same clock on a grid in time: X misses 50 samples, labels beside it | route 'grid' | 389 rows | today: 101 of 200 offsets move the signals apart, by up to 10.0 ms (1.00 periods of the slowest signal read by its samples). The first slot is empty in 178 of 77800 rows | whole periods of every signal: 0 of 5 offsets move the signals apart. The first slot is empty in 489 of 1945 rows
the same time stamps with a jitter of 5 %, labels beside a continuous signal | route 'grid' | 399 rows | today: 200 of 200 offsets move the signals apart, by up to 10.0 ms (1.00 periods of the slowest signal read by its samples). The first slot is empty in 2278 of 79800 rows | whole periods of every signal: 4 of 5 offsets move the signals apart, by up to 10.0 ms (1.00 periods of the slowest signal read by its samples). The first slot is empty in 452 of 1995 rows
the same time stamps with a jitter of 5 %, labels beside labels | route 'grid' | 399 rows | today: 0 of 200 offsets move the signals apart. The first slot is empty in 4556 of 79800 rows | whole periods of every signal: 0 of 5 offsets move the signals apart. The first slot is empty in 904 of 1995 rows
spike times and labels at 100 Hz, window_size=0.05 | route 'grid' | 398 rows | today: 200 of 200 offsets move the signals apart, by up to 9.9 ms (0.99 periods of the slowest signal read by its samples) | whole periods of every signal: 0 of 5 offsets move the signals apart. The first slot is empty in 527 of 1990 rows
Part 5 | signals without a clock. A sample holds its number
two plain arrays of 5000 and 1000 samples, window_size=10 | route 'unfold' | 99 rows, which read the samples 0 to 989 of X and 0 to 989 of Y | row 3 holds the samples 30 to 39 of X and 30 to 39 of Y, and at the offset 3 the samples 33 to 42 of X and 33 to 42 of Y | the call says: nothing
X with sample_rate=100 and 5000 samples, Y a plain array of 1000 samples, window_size=0.05 | route 'grid' | 999 rows, which read the samples 0 to 4994 of X and 0 to 50 of Y | row 3 holds the samples 15 to 19 of X and 0 to 0 of Y | the 999 rows hold 51 different samples of Y, and one sample of Y stands in up to 21 rows | the call says: The signal 'x' has a clock. The signal 'y' has none, so its window counts samples. The windows of the two signals may then cover different times, so their alignment can be meaningless. Give it timestamps or a sample_rate, as in nmi.Continuous(data, sample_rate=...).
"""
import warnings
from collections import OrderedDict

import numpy as np

import neural_mi as nmi
from neural_mi.data.plan import RowPlan, check_clocks, resolve_streams, signal_entry

K = 50            # the labels of a categorical signal are its sample numbers modulo K
TOL = 0.02        # ms


def moving_plan(signals, **window):
    """The row plan of a call that moves its windows, built as `nmi.data.create_dataset` builds its plan."""
    entries = OrderedDict((name, signal_entry(signal, window, where=name)) for name, signal in signals.items())
    check_clocks(entries, repr)
    return RowPlan(resolve_streams(entries, where=lambda name: name), shift=True)


class Sampled:
    """A signal on a clock whose samples say when they were recorded."""

    def __init__(self, rate, seconds=20.0, start=0.0, stamps=False, jitter=0.0, missing=None, seed=0, kind='continuous',
                 interpolation=None, jitter_of=None):
        self.period = 1.0 / rate
        n = int(round(seconds * rate))
        nominal = start + np.arange(n) / rate
        number = np.arange(n)
        t = nominal.copy()
        if jitter_of is not None:
            t = jitter_of.t.copy()
        elif jitter:
            t = t + np.random.default_rng(seed).normal(0, jitter / rate, n)
        if missing is not None:
            keep = np.ones(n, dtype=bool)
            keep[missing] = False
            nominal, number, t = nominal[keep], number[keep], t[keep]
        self.t, self.kind = t, kind
        self.by_samples = interpolation is None
        with_stamps = stamps or jitter or jitter_of is not None or missing is not None or start
        clock = dict(timestamps=t) if with_stamps else dict(sample_rate=rate)
        if kind == 'categorical':
            self.record = nmi.Categorical(number % K, encoding_method='full_trajectory', **clock)
            self.first = start * 1000.0
        else:
            extra = dict(interpolation_method=interpolation) if interpolation else {}
            self.record = nmi.Continuous((1000.0 * nominal)[:, None], **clock, **extra)

    def starts(self, windows, **_):
        """The time in ms at which each row starts, the span after which that time repeats (categorical), the
        number of rows whose first slot is empty and the number of rows that cannot be read."""
        w = np.asarray(windows, dtype=float)
        if self.kind == 'continuous':
            return w[:, 0, 0], None, 0, 0
        slots = w[:, 0, :].reshape(len(w), -1, K)
        filled = slots.sum(2) > 0
        slot = filled.argmax(1)                                              # the first slot that holds a label
        label = slots[np.arange(len(w)), slot].argmax(1)
        number = np.where(filled.any(1), (label - slot) % K, np.nan)         # the sample number of the first slot, modulo K
        return self.first + number * self.period * 1000.0, K * self.period * 1000.0, int((~filled[:, 0]).sum()), int((~filled.any(1)).sum())


class SpikeTimes:
    """Spike times with irregular gaps of 2 to 8 ms, so that the spikes of a window say where the window starts."""
    kind, by_samples, period = 'spikes', False, None

    def __init__(self, seconds=20.0, seed=7):
        gaps = np.random.default_rng(seed).uniform(0.002, 0.008, int(seconds / 0.002))
        train = 0.001 + np.cumsum(gaps)
        self.train = train[train < seconds]
        self.record = nmi.Spikes([self.train])

    def _holds(self, row, start, window):
        """Whether the row holds the spikes of the window that starts at `start`, as times since that start."""
        want = self.train[(self.train >= start) & (self.train < start + window)] - start
        got = np.sort(row[row > 1e-7])
        want = want[want > 1e-7]
        return len(got) == len(want) and (len(got) == 0 or np.max(np.abs(got - want)) < 2e-5)

    def starts(self, windows, times=None, shift=0.0, window=None):
        """The time in ms at which each row starts: the time of the row plus the offset where the row holds the
        spikes of that window, and the time of the row where it holds the spikes of its unmoved window."""
        w = np.asarray(windows, dtype=float)[:, 0, :]
        out = np.full(len(w), np.nan)
        for i, row in enumerate(w):
            if self._holds(row, times[i] + shift, window):
                out[i] = 1000.0 * (times[i] + shift)
            elif self._holds(row, times[i], window):
                out[i] = 1000.0 * times[i]
        return out, None, 0, int(np.isnan(out).sum())


class Plain:
    """A plain array that a window cuts: a continuous signal without a clock. A sample holds its number, so one
    sample counts as one ms in the output."""
    kind, by_samples, period = 'continuous', True, 1.0

    def __init__(self, n=2000):
        self.record = np.arange(n, dtype=float)[:, None]

    def starts(self, windows, **_):
        return np.asarray(windows, dtype=float)[:, 0, 0], None, 0, 0


def apart(signals, shifter, rows, offset, base, window):
    """The largest change, in ms, of the distance between the start of a row of the first signal and the start of
    the same row of each other signal, when the rows move by `offset`. Also the rows with an empty first slot and
    the rows that cannot be read."""
    moved = shifter.windows_at(offset)
    names = list(signals)
    times = np.asarray(rows['times'], dtype=float)
    shift_s = float(offset) * (shifter.periods[shifter.reference] if hasattr(shifter, 'periods') else 1.0)

    def start_of(name, windows, shift):
        return signals[name].starts(windows[name], times=times, shift=shift, window=window)

    x_moved, x_wrap, empty, unread = start_of(names[0], moved, shift_s)
    x_base = start_of(names[0], base, 0.0)[0]
    worst = 0.0
    for name in names[1:]:
        y_moved, y_wrap, y_empty, y_unread = start_of(name, moved, shift_s)
        y_base = start_of(name, base, 0.0)[0]
        change = (y_moved - x_moved) - (y_base - x_base)
        span = y_wrap or x_wrap
        if span:
            change = (change + span / 2) % span - span / 2
        empty, unread = empty + y_empty, unread + y_unread
        if np.isfinite(change).any():
            worst = max(worst, float(np.nanmax(np.abs(change))))
    return worst, empty, unread


def summary(signals, shifter, rows, offsets, base, slowest_ms, window):
    results = [apart(signals, shifter, rows, offset, base, window) for offset in offsets]
    bad = sum(1 for worst, _, _ in results if worst > TOL)
    largest = max((worst for worst, _, _ in results), default=0.0)
    empty, unread = sum(r[1] for r in results), sum(r[2] for r in results)
    read = len(offsets) * len(rows['times'])
    if len(offsets) == 1 and not offsets[0]:
        text = "the only such offset is 0, so the rows do not move"
    else:
        text = f"{bad} of {len(offsets)} offsets move the signals apart"
        if bad:
            text += f", by up to {largest:.1f} ms" + (f" ({largest / slowest_ms:.2f} periods of the slowest signal read by its samples)" if slowest_ms else "")
    if empty:
        text += f". The first slot is empty in {empty} of {read} rows"
    if unread:
        text += f". {unread} of {read} rows cannot be read"
    return text


def common_period(periods):
    """The shortest time that is a whole number of every period, or None when 1000 periods of the longest hold none."""
    longest = max(periods)
    for m in range(1, 1001):
        if all(abs(m * longest / p - round(m * longest / p)) < 1e-6 for p in periods):
            return m * longest
    return None


def multiples(unit, step):
    """The whole multiples of `unit` that lie inside one step."""
    return [k * unit for k in range(int(np.floor(step / unit + 1e-9)) + 1) if k * unit < step - 1e-9]


def check(label, signals, **window):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plan = moving_plan(OrderedDict((name, s.record) for name, s in signals.items()), **window)
        rows = plan.rows()
        shifter = rows['shifter']
        base = shifter.windows_at(0)
        periods = [s.period for s in signals.values() if s.by_samples and s.period]
        slowest, common = (max(periods), common_period(periods)) if periods else (None, None)
        if plan.route == 'unfold':
            reference = shifter.periods[shifter.reference]
            step = shifter.shifters[shifter.reference].step_size * reference
            today = list(range(max(1, shifter.shifters[shifter.reference].step_size)))
            in_reference = lambda times: [int(round(t / reference)) for t in times]
        else:
            step = float(plan.step)
            draws = np.random.default_rng(0).uniform(0.0, step, 200)
            today = [float(d) for d in draws]
            in_reference = lambda times: times
        width = float(plan.window)
        if not periods:
            cells = [f"today: {summary(signals, shifter, rows, today, base, None, width)}",
                     "whole periods of every signal: no signal is read by its samples, so every time is such an offset"]
        else:
            every = in_reference(multiples(common, step)) if common else [0]
            scale = slowest if isinstance(next(iter(signals.values())), Plain) else 1000.0 * slowest
            cells = [f"today: {summary(signals, shifter, rows, today, base, scale, width)}",
                     f"whole periods of every signal: {summary(signals, shifter, rows, every, base, scale, width)}"]
            if common is None or abs(common - slowest) > 1e-9:
                cells.append(f"whole periods of the slowest signal alone: {summary(signals, shifter, rows, in_reference(multiples(slowest, step)), base, scale, width)}")
    print(f"{label} | route '{plan.route}' | {len(rows['times'])} rows | " + ' | '.join(cells), flush=True)


def main():
    c = Sampled
    print("Part 1 | one sample rate, continuous signals")
    check("plain arrays, window_size=10", OrderedDict(x=Plain(), y=Plain()), window_size=10)
    check("100 Hz and 100 Hz with a sample_rate, window_size=0.1", OrderedDict(x=c(100), y=c(100)), window_size=0.1)
    check("the same time stamps", OrderedDict(x=c(100, stamps=True), y=c(100, stamps=True)), window_size=0.1)
    check("Y is 0.3 periods late", OrderedDict(x=c(100, stamps=True), y=c(100, start=0.003)), window_size=0.1)
    check("Y starts 3 periods later", OrderedDict(x=c(100, stamps=True), y=c(100, start=0.03)), window_size=0.1)
    check("Y starts 3.3 periods later", OrderedDict(x=c(100, stamps=True), y=c(100, start=0.033)), window_size=0.1)
    check("Y starts 3.5 periods later", OrderedDict(x=c(100, stamps=True), y=c(100, start=0.035)), window_size=0.1)
    check("Y starts 3.3 periods later, window of one sample", OrderedDict(x=c(100, stamps=True), y=c(100, start=0.033)), window_size=0.01)
    jittered = c(100, jitter=0.05, seed=1)
    check("the same time stamps with a jitter of 5 %", OrderedDict(x=jittered, y=c(100, jitter_of=jittered)), window_size=0.1)
    check("time stamps with a jitter of 5 % of their own", OrderedDict(x=c(100, jitter=0.05, seed=1), y=c(100, jitter=0.05, seed=2)), window_size=0.1)
    check("X misses 50 samples", OrderedDict(x=c(100, missing=np.arange(1000, 1050)), y=c(100, stamps=True)), window_size=0.1)
    check("overlapping windows, window_size=0.1, step_size=0.02", OrderedDict(x=c(100), y=c(100)), window_size=0.1, step_size=0.02)
    print("Part 2 | two sample rates")
    check("100 Hz and 50 Hz, window_size=0.1", OrderedDict(x=c(100), y=c(50)), window_size=0.1)
    check("100 Hz and 20 Hz, window_size=0.05", OrderedDict(x=c(100), y=c(20)), window_size=0.05)
    check("100 Hz and 20 Hz, window_size=0.1", OrderedDict(x=c(100), y=c(20)), window_size=0.1)
    check("100 Hz and 20 Hz, window_size=0.5", OrderedDict(x=c(100), y=c(20)), window_size=0.5)
    check("20 Hz and 100 Hz, the other order, window_size=0.5", OrderedDict(x=c(20), y=c(100)), window_size=0.5)
    check("1 kHz and 100 Hz, window_size=0.1", OrderedDict(x=c(1000), y=c(100)), window_size=0.1)
    check("100 Hz and 30 Hz, window_size=0.1", OrderedDict(x=c(100), y=c(30)), window_size=0.1)
    check("30 Hz and 1 kHz, the slower signal first, window_size=0.1", OrderedDict(x=c(30), y=c(1000)), window_size=0.1)
    check("100 Hz and 25 Hz, window_size=0.2, step_size=0.07", OrderedDict(x=c(100), y=c(25)), window_size=0.2, step_size=0.07)
    check("100 Hz and 50 Hz, window_size=0.1, step_size=0.02", OrderedDict(x=c(100), y=c(50)), window_size=0.1, step_size=0.02)
    check("100 Hz, 50 Hz and 20 Hz (X, W and Y), window_size=0.5", OrderedDict(x=c(100), w=c(50), y=c(20)), window_size=0.5)
    check("100 Hz and 20 Hz read with interpolation_method='linear', window_size=0.1", OrderedDict(x=c(100), y=c(20, interpolation='linear')), window_size=0.1)
    print("Part 3 | spike times")
    check("spike times and 20 Hz, window_size=0.05", OrderedDict(x=SpikeTimes(), y=c(20)), window_size=0.05)
    check("spike times and 20 Hz, window_size=0.5", OrderedDict(x=SpikeTimes(), y=c(20)), window_size=0.5)
    check("spike times and 100 Hz, window_size=0.05", OrderedDict(x=SpikeTimes(), y=c(100)), window_size=0.05)
    check("spike times and 1 kHz, window_size=0.05", OrderedDict(x=SpikeTimes(), y=c(1000)), window_size=0.05)
    check("spike times and 100 Hz read with interpolation_method='linear', window_size=0.05", OrderedDict(x=SpikeTimes(), y=c(100, interpolation='linear')), window_size=0.05)
    check("spike times and spike times, window_size=0.05", OrderedDict(x=SpikeTimes(), y=SpikeTimes(seed=8)), window_size=0.05)
    print("Part 4 | a categorical signal")
    check("100 Hz and labels at 100 Hz with a sample_rate, window_size=0.05", OrderedDict(x=c(100), y=c(100, kind='categorical')), window_size=0.05)
    check("100 Hz and labels at 20 Hz, window_size=0.1", OrderedDict(x=c(100), y=c(20, kind='categorical')), window_size=0.1)
    check("the same time stamps, labels start 3 periods later", OrderedDict(x=c(100, stamps=True), y=c(100, start=0.03, kind='categorical')), window_size=0.05)
    check("the same clock on a grid in time: X misses 50 samples, labels beside it", OrderedDict(x=c(100, missing=np.arange(1000, 1050)), y=c(100, stamps=True, kind='categorical')), window_size=0.05)
    jittered = c(100, jitter=0.05, seed=1)
    check("the same time stamps with a jitter of 5 %, labels beside a continuous signal", OrderedDict(x=jittered, y=c(100, jitter_of=jittered, kind='categorical')), window_size=0.05)
    labels = c(100, jitter=0.05, seed=1, kind='categorical')
    check("the same time stamps with a jitter of 5 %, labels beside labels", OrderedDict(x=labels, y=c(100, jitter_of=labels, kind='categorical')), window_size=0.05)
    check("spike times and labels at 100 Hz, window_size=0.05", OrderedDict(x=SpikeTimes(), y=c(100, kind='categorical')), window_size=0.05)


def without_a_clock():
    print("Part 5 | signals without a clock. A sample holds its number")
    x = np.arange(5000, dtype=float)[:, None]
    y = np.arange(1000, dtype=float)[:, None]
    cases = (("two plain arrays of 5000 and 1000 samples, window_size=10", OrderedDict(x=x, y=y), dict(window_size=10), 3),
             ("X with sample_rate=100 and 5000 samples, Y a plain array of 1000 samples, window_size=0.05",
              OrderedDict(x=nmi.Continuous(x, sample_rate=100.0), y=y), dict(window_size=0.05), None))
    for label, signals, window, offset in cases:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            plan = moving_plan(signals, **window)
            rows = plan.rows()
        shifter = rows['shifter']
        base = shifter.windows_at(0)
        first_x, last_x = np.asarray(base['x'])[:, 0, 0], np.asarray(base['x'])[:, 0, -1]
        first_y, last_y = np.asarray(base['y'])[:, 0, 0], np.asarray(base['y'])[:, 0, -1]
        said = [str(w.message) for w in caught]
        text = f"{label} | route '{plan.route}' | {len(rows['times'])} rows, which read the samples 0 to {int(last_x.max())} of X and 0 to {int(last_y.max())} of Y"
        text += f" | row 3 holds the samples {int(first_x[3])} to {int(last_x[3])} of X and {int(first_y[3])} to {int(last_y[3])} of Y"
        if offset is not None:
            moved = shifter.windows_at(offset)
            text += f", and at the offset {offset} the samples {int(np.asarray(moved['x'])[3, 0, 0])} to {int(np.asarray(moved['x'])[3, 0, -1])} of X and {int(np.asarray(moved['y'])[3, 0, 0])} to {int(np.asarray(moved['y'])[3, 0, -1])} of Y"
        else:
            values, counts = np.unique(first_y, return_counts=True)
            text += f" | the {len(rows['times'])} rows hold {len(values)} different samples of Y, and one sample of Y stands in up to {int(counts.max())} rows"
        text += " | the call says: " + (said[0] if said else "nothing")
        print(text, flush=True)


if __name__ == '__main__':
    main()
    without_a_clock()
