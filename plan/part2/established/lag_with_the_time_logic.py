"""The lag with the logic of the agreed time settings (ruling G-09 of 6_audit_fixes.md).

The owner said on 10 Dec 2026 that the lag follows exactly what the agreed time settings use. The script
measures what that gives, in three parts.

Part A runs the agreed time settings of today. A window of 2.5 samples runs and takes 3 samples, and one line of
the log says so. A count of steps takes no fraction. Rows that are built already refuse a window.

Part B writes a lag L as a shift of the clock. A lag moves the second signal in time against the first one, so
the script subtracts L from the time stamps of Y and passes no `lag`. The library then cuts the windows of two
signals whose clocks differ, with the reading that the plan agreed (W-13). Each line gives that estimate beside
the estimate of `lag=L` of today. The two agree for a lag that is a whole number of samples on signals with one
sample rate (B1). They differ between two samples (B1, B2), for two sample rates (B4), for a recording with a
pause (B5), with an interpolation (B6) and for a categorical signal (B8, the fault of F-32). B7 reads a shift
of half a sample. Two signals whose starts differ by up to half a period are cut by their sample numbers, so
the library reads such a shift as no shift. B9 adds jitter to the stamps. B10 shows that the moved clock puts
a call on the grid in time, where a step of 2.5 samples stays a duration. The other calls of part B use a window
and a step of whole samples, so the grid does not change their rows.

Part C runs the lag of today in the cases where a time setting has a rule.

In the data Y is X three samples later, at 100 Hz. The estimate is about 1.8 where a call pairs X with the
sample of Y three samples later, and about 0 elsewhere.

Run it with `python plan/part2/established/lag_with_the_time_logic.py 2>/dev/null`. It takes about half a
minute. The lines below are its output of 10 Dec 2026 on commit f2a49a2. Step F-24 changed three lines on 14 Dec
2026. A1 reads the message of a window in the warnings, because ruling G-30 made it a warning. B5 and B8 pass
lag=0.03, because a lag on time stamps is in the unit of the stamps since that step. Their lines below show the
call of 10 Dec 2026 with lag=3, a lag in samples.

A1 | mi(x, y, window_size=2.5, verbose=True) on plain arrays | ran. INFO A window of 2.5 and a step of 2.5 are 2.5 and 2.5 samples of the signal `x`. Each window takes 3 samples. The windows step by 3 samples.
A1 | the same call without verbose | ran. Lines of the log: 0. Warnings: 0
A2 | mi(Continuous(x, sample_rate=100), y, window_size=0.05), one signal with a clock and one without | ran. Warnings: ['The signal `x` has a clock. The signal `y` has none, so its window counts samples. The windows of the two signals may then cover different times, so t']
A3 | mi(x, y, window_size=5000) | ValueError: Not enough samples (3000) to build even one window of size 5000 with step 5000 across every shift in [0, 4999].
A3 | mi(x, y, window_size=nan) | ValueError: window_size in the window of the call for `x` must be a positive number, got nan.
A3 | mi(x, y, window_size=[]) | ValueError: window_size is an empty list. It needs one value at least.
A4 | transfer_entropy(source=x, target=y, history_window=2.5) | ValueError: history_window must be a whole number of steps, got 2.5. transfer_entropy() counts its windows in steps of the series.
A4 | transfer_entropy(source=x, target=y, history_window=5000) | ValueError: Offsets span -5000 to 0 and leave no valid samples in a series of 3000 timepoints. Shorten the offset range or use a longer recording.
A4 | transfer_entropy(source=Continuous(x, sample_rate=100), target=y, history_window=1) | ValueError: A function over time puts every signal on one grid in time. The signal `source` has a clock. The signal `target` has none, so its samples have no time on that
A5 | mi(rows_x, rows_y, window_size=5) on rows built already | ValueError: window_size cuts the rows of a raw signal. Every signal of this call holds rows that are built already, so the window has no signal to cut.
A5 | mi(Continuous(x, sample_rate=100), Continuous(y, sample_rate=100)) without a window | ValueError: The rows of the signal `x`, nmi.Continuous(3000 samples × 1 channels, sample_rate=100.0), are cut by the window of the call, and the call has no window_size. Pass window_size=... to the fu
B1 | 100 Hz, a window of one sample. Lag in seconds: the clock of Y moved | lag= of today | 
B1 |   lag 0.02 s (2 samples) | -0.00 | -0.00
B1 |   lag 0.025 s (2.5 samples) | -0.00 | -0.00
B1 |   lag 0.0254 s (2.54 samples) | -0.00 | 1.82
B1 |   lag 0.0257 s (2.57 samples) | 1.82 | 1.82
B1 |   lag 0.03 s (3 samples) | 1.82 | 1.82
B1 |   lag 0.034 s (3.4 samples) | 1.82 | 1.82
B1 |   lag 0.035 s (3.5 samples) | 1.82 | -0.00
B1 |   lag 0.0354 s (3.54 samples) | 1.82 | -0.00
B1 |   lag 0.0357 s (3.57 samples) | -0.00 | -0.00
B1 |   lag 0.04 s (4 samples) | -0.00 | -0.00
B2 | no clock, a window of one sample. Lag in samples: the clock of Y moved | mi(x, y, window_size=1, lag=...) of today | 
B2 |   lag 2 | -0.00 | -0.00
B2 |   lag 2.5 | -0.00 | -0.00
B2 |   lag 2.6 | 1.82 | -0.00
B2 |   lag 3 | 1.82 | 1.82
B2 |   lag 3.5 | 1.82 | 1.82
B2 |   lag 3.6 | -0.00 | 1.82
B3 | the order of the two signals at a tie of 2.5 samples: mi(x, y) with Y 0.025 s earlier | mi(y, x) with X 0.025 s later | -0.00 | 1.82
B3 | the same pair today: mi(x, y, window_size=1, lag=2.5) | mi(y, x, window_size=1, lag=-2.5) | -0.00 | -0.00
B4 | X at 100 Hz and Y at 50 Hz, Y is X 0.06 s later. Lags 0.03 and 0.06: the clock of Y moved | lag= of today | 0.04, 1.75 | 1.75, -0.00
B5 | a pause of 30 s in the time stamps, lag 0.03: the clock of Y moved | 1.82 on 2993 windows. The one warning: ['3003 of 5996 windows were dropped (50%)']
B5 | the same recording today: mi(Continuous(x, timestamps=t), Continuous(y, timestamps=t), window_size=0.01, lag=3) | ValueError: time_vector length (3000) must match the number of data time points (2997).
B6 | Y with interpolation_method='linear', lag 0.025 s (2.5 samples): the clock of Y moved | lag= of today | 0.44 | -0.00
B7 | half a sample. Y is X 0 sample(s) later, no clock, a window of one sample: the clock of Y moved by | +0.5: 1.84 | +0.56: -0.03 | -0.5: 1.84 | -0.56: 0.00
B7 | half a sample. Y is X 1 sample(s) later, no clock, a window of one sample: the clock of Y moved by | +0.5: -0.02 | +0.56: 1.82 | -0.5: -0.02 | -0.56: -0.02
B7 | the reader of W-13 alone, nearest_samples for the times 10.5, 9.5, 10.56 and 9.56 on stamps 0, 1, 2, ... | [10, 9, 11, 10]
B8 | a categorical Y, the sign of X three samples earlier: the clock of Y moved by 0.03 s | lag=3 of today | 0.30 | 0.98
B9 | jitter of 2% of a period in the stamps of X and of Y: the clock of Y moved by | 0.03: 1.82 | 0.0257: 1.82 | 0.0254: 1.82
B9 | jitter of 10% of a period in the stamps of X and of Y: the clock of Y moved by | 0.03: 1.82 | 0.0257: -0.00 | 0.0254: -0.00
B10 | a step of 2.5 samples, window_size=0.05 and step_size=0.025: lag=0.03 of today | 997 windows
B10 | a step of 2.5 samples, window_size=0.05 and step_size=0.025: the clock of Y moved by 0.03 | 1196 windows
C1 | mi(Continuous(x), Continuous(y), window_size=1, lag=3), two signals without a clock | 1.82. Warnings: ['Lag units of a continuous signal are ambiguous without a sample_rate. Treating lag=3 as samples (index offset). To specify lag in seconds, g']
C1 | mi(Continuous(x, sample_rate=100), y, window_size=0.01, lag=0.03), one clock | -0.04. Warnings: ['The signal `x` has a clock. The signal `y` has none, so its window counts samples. The windows of the two signals may then cover different t', "KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimator('ksg', warn_tied_fraction_ab"]
C2 | mi(x, y, lag=3.5, verbose=True) | 1.82. ['INFO Lag units: samples (no sample_rate provided).', 'INFO Lag on pre-processed data with shape (3000, 1). Axis 0 counts timepoints and lag=3.5 shifts by 3.5 samples.']
C3 | mi(x, y, lag=5000) | TypeError: unsupported operand type(s) for /: 'NoneType' and 'int'
C3 | mi(x, y, lag=nan) | ValueError: cannot convert float NaN to integer
C3 | mi(x, y, lag=[]) | 0.01
C4 | transfer_entropy(source=x, target=y, history_window=1, lag=[2, 2.5]) on plain arrays | 1.84, 1.84
C4 | transfer_entropy(source=Continuous(x, sample_rate=100), target=Continuous(y, sample_rate=100), history_window=1, lag=[0.02, 2]) | 1.84, 0.00
C5 | mi(rows_x, rows_y, lag=[1, 1.5]) on rows built already | ran, estimates 2.19, 2.19. Warnings: ['Lag on pre-processed data with shape (599, 5, 1). Axis 0 counts windows. lag=1 shifts by 1 windows (1 x step_size time']
C6 | mi(x, y, lag=[2.6, 3.6]), the rows as given | -0.00, 1.82. Rows: [2998, 2997]. Columns of the result that give a lag: ['lag']. Warnings: []
C6 | mi(x, y, window_size=1, lag=[2.6, 3.6]), the same rows cut by a window of one sample | -0.00, 1.82. Rows: [2998, 2997]. Columns of the result that give a lag: ['lag']. Warnings: ['Lag units of a continuous signal are ambiguous without a sample_ra']
"""
import io
import logging
import warnings

import numpy as np

import neural_mi as nmi

QUIET = dict(seed=0, show_progress=False, device='cpu')
KSG = dict(estimator=nmi.Estimator('ksg'))
RATE, N = 100.0, 3000
rng = np.random.default_rng(0)
base = rng.normal(size=(N + 3, 1))
x, y = base[3:], base[:N] + 0.3 * rng.normal(size=(N, 1))      # Y is X three samples later
t = np.arange(N) / RATE
samples = np.arange(N, dtype=float)


def observe(fn):
    """Run ``fn``. Return its value, its error as text, its warnings and the lines of its log with their level."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter('%(levelname)s %(message)s'))
    nmi.logger.addHandler(handler)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            value, error = fn(), None
        except Exception as exc:
            value, error = None, f"{type(exc).__name__}: {exc}"
    nmi.logger.removeHandler(handler)
    return value, error, [str(w.message) for w in caught], stream.getvalue().splitlines()


def estimate(fn):
    """The estimate of each row of a call, or its error."""
    r, error, _, _ = observe(fn)
    if error:
        return error[:200]
    return ', '.join(f"{value:.2f}" for value in r.dataframe['estimate_mean'])


def show(part, call, outcome):
    print(f"{part} | {call} | {outcome}")


def clocks(a, b, stamps_a, stamps_b, window, **more):
    return nmi.mi(nmi.Continuous(a, timestamps=stamps_a), nmi.Continuous(b, timestamps=stamps_b),
                  window_size=window, **KSG, **QUIET, **more)


# A  What the agreed time settings do today
r, error, warned, lines = observe(lambda: nmi.mi(x, y, window_size=2.5, **KSG, **QUIET, verbose=True))
said = [line for line in lines + warned if 'Each window takes' in line]
show('A1', "mi(x, y, window_size=2.5, verbose=True) on plain arrays", error or f"ran. {said[0] if said else 'no line'}")
r, error, warned, lines = observe(lambda: nmi.mi(x, y, window_size=2.5, **KSG, **QUIET))
show('A1', "the same call without verbose", error or f"ran. Lines of the log: {len(lines)}. Warnings: {len(warned)}")
r, error, warned, lines = observe(lambda: nmi.mi(nmi.Continuous(x, sample_rate=RATE), y, window_size=0.05, **KSG, **QUIET))
show('A2', "mi(Continuous(x, sample_rate=100), y, window_size=0.05), one signal with a clock and one without",
     error or f"ran. Warnings: {[m[:150] for m in warned if 'clock' in m]}")
for value in (5000, float('nan'), []):
    _, error, _, _ = observe(lambda: nmi.mi(x, y, window_size=value, **KSG, **QUIET))
    show('A3', f"mi(x, y, window_size={value})", (error or 'ran')[:170])
for value in (2.5, 5000):
    _, error, _, _ = observe(lambda: nmi.transfer_entropy(source=x, target=y, history_window=value, **KSG, **QUIET))
    show('A4', f"transfer_entropy(source=x, target=y, history_window={value})", (error or 'ran')[:170])
_, error, _, _ = observe(lambda: nmi.transfer_entropy(source=nmi.Continuous(x, sample_rate=RATE), target=y,
                                                      history_window=1, **KSG, **QUIET))
show('A4', "transfer_entropy(source=Continuous(x, sample_rate=100), target=y, history_window=1)", (error or 'ran')[:170])

rows_x = np.stack([x[i:i + 5] for i in range(0, N - 5, 5)])     # rows built already: 599 windows of 5 samples
rows_y = np.stack([y[i:i + 5] for i in range(0, N - 5, 5)])
_, error, warned, _ = observe(lambda: nmi.mi(rows_x, rows_y, window_size=5, **KSG, **QUIET))
show('A5', "mi(rows_x, rows_y, window_size=5) on rows built already", (error or 'ran')[:200])
_, error, warned, _ = observe(lambda: nmi.mi(nmi.Continuous(x, sample_rate=RATE), nmi.Continuous(y, sample_rate=RATE), **KSG, **QUIET))
show('A5', "mi(Continuous(x, sample_rate=100), Continuous(y, sample_rate=100)) without a window", (error or 'ran')[:200])

# B  A lag as a shift of the clock of Y, beside `lag=` of today
lags = [0.02, 0.025, 0.0254, 0.0257, 0.03, 0.034, 0.035, 0.0354, 0.0357, 0.04]
moved = [estimate(lambda: clocks(x, y, t, t - lag, 0.01)) for lag in lags]
today = estimate(lambda: nmi.mi(nmi.Continuous(x, sample_rate=RATE), nmi.Continuous(y, sample_rate=RATE),
                                window_size=0.01, lag=lags, **KSG, **QUIET)).split(', ')
show('B1', "100 Hz, a window of one sample. Lag in seconds: the clock of Y moved | lag= of today", '')
for lag, a, b in zip(lags, moved, today):
    show('B1', f"  lag {lag:g} s ({lag * RATE:g} samples)", f"{a} | {b}")

lags = [2, 2.5, 2.6, 3, 3.5, 3.6]
moved = [estimate(lambda: clocks(x, y, samples, samples - lag, 1)) for lag in lags]
today = estimate(lambda: nmi.mi(x, y, window_size=1, lag=lags, **KSG, **QUIET)).split(', ')
show('B2', "no clock, a window of one sample. Lag in samples: the clock of Y moved | mi(x, y, window_size=1, lag=...) of today", '')
for lag, a, b in zip(lags, moved, today):
    show('B2', f"  lag {lag:g}", f"{a} | {b}")

show('B3', "the order of the two signals at a tie of 2.5 samples: mi(x, y) with Y 0.025 s earlier | mi(y, x) with X 0.025 s later",
     f"{estimate(lambda: clocks(x, y, t, t - 0.025, 0.01))} | {estimate(lambda: clocks(y, x, t, t + 0.025, 0.01))}")
show('B3', "the same pair today: mi(x, y, window_size=1, lag=2.5) | mi(y, x, window_size=1, lag=-2.5)",
     f"{estimate(lambda: nmi.mi(x, y, window_size=1, lag=2.5, **KSG, **QUIET))} | {estimate(lambda: nmi.mi(y, x, window_size=1, lag=-2.5, **KSG, **QUIET))}")

base6 = rng.normal(size=(N + 6, 1))
x6, y6 = base6[6:], base6[:N] + 0.3 * rng.normal(size=(N, 1))   # Y is X 0.06 s later, and Y is read at 50 Hz
t50 = np.arange(N // 2) / 50.0
moved = [estimate(lambda: clocks(x6, y6[::2], t, t50 - lag, 0.02)) for lag in (0.03, 0.06)]
today = estimate(lambda: nmi.mi(nmi.Continuous(x6, sample_rate=100.0), nmi.Continuous(y6[::2], sample_rate=50.0),
                                window_size=0.02, lag=[0.03, 0.06], **KSG, **QUIET))
show('B4', "X at 100 Hz and Y at 50 Hz, Y is X 0.06 s later. Lags 0.03 and 0.06: the clock of Y moved | lag= of today",
     f"{', '.join(moved)} | {today}")

tp = t.copy()
tp[N // 2:] += 30.0                                              # one pause of 30 s in the recording
r, error, warned, _ = observe(lambda: clocks(x, y, tp, tp - 0.03, 0.01))
counted = [m.split('.')[0] for m in warned if 'dropped' in m]
show('B5', "a pause of 30 s in the time stamps, lag 0.03: the clock of Y moved",
     error or f"{r.dataframe['estimate_mean'][0]:.2f} on {int(r.repeats['n_windows_retained'][0])} windows. The one warning: {counted}")
show('B5', "the same recording today: mi(Continuous(x, timestamps=t), Continuous(y, timestamps=t), window_size=0.01, lag=0.03)",
     estimate(lambda: clocks(x, y, tp, tp, 0.01, lag=0.03)))

linear = nmi.Continuous(y, timestamps=t - 0.025, interpolation_method='linear')
today = estimate(lambda: nmi.mi(nmi.Continuous(x, sample_rate=RATE), nmi.Continuous(y, sample_rate=RATE, interpolation_method='linear'),
                                window_size=0.01, lag=0.025, **KSG, **QUIET))
show('B6', "Y with interpolation_method='linear', lag 0.025 s (2.5 samples): the clock of Y moved | lag= of today",
     f"{estimate(lambda: nmi.mi(nmi.Continuous(x, timestamps=t), linear, window_size=0.01, **KSG, **QUIET))} | {today}")

for delay in (0, 1):                                             # Y is X `delay` samples later
    y7 = base[3 - delay:N + 3 - delay] + 0.3 * rng.normal(size=(N, 1))
    shown = ' | '.join(f"{lag:+g}: {estimate(lambda: clocks(x, y7, samples, samples - lag, 1))}" for lag in (0.5, 0.56, -0.5, -0.56))
    show('B7', f"half a sample. Y is X {delay} sample(s) later, no clock, a window of one sample: the clock of Y moved by", shown)
from neural_mi.data.grid import nearest_samples
show('B7', "the reader of W-13 alone, nearest_samples for the times 10.5, 9.5, 10.56 and 9.56 on stamps 0, 1, 2, ...",
     nearest_samples(samples, np.array([10.5, 9.5, 10.56, 9.56]), 1.0)[0].tolist())

label = (base[:N, 0] > 0).astype(int)                             # the label is the sign of X three samples earlier
moved = estimate(lambda: nmi.mi(nmi.Continuous(x, timestamps=t), nmi.Categorical(label, timestamps=t - 0.03), window_size=0.01, **KSG, **QUIET))
today = estimate(lambda: nmi.mi(nmi.Continuous(x, timestamps=t), nmi.Categorical(label, timestamps=t), window_size=0.01, lag=0.03, **KSG, **QUIET))
show('B8', "a categorical Y, the sign of X three samples earlier: the clock of Y moved by 0.03 s | lag=0.03 of today", f"{moved} | {today}")

for sd in (0.0002, 0.001):                                       # jitter in the stamps of both signals
    jx, jy = t + rng.normal(0, sd, N), t + rng.normal(0, sd, N)
    shown = ' | '.join(f"{lag:g}: {estimate(lambda: clocks(x, y, jx, jy - lag, 0.01))}" for lag in (0.03, 0.0257, 0.0254))
    show('B9', f"jitter of {sd * RATE:.0%} of a period in the stamps of X and of Y: the clock of Y moved by", shown)

for label_of, call in (("lag=0.03 of today", lambda: nmi.mi(nmi.Continuous(x, sample_rate=RATE), nmi.Continuous(y, sample_rate=RATE),
                                                         window_size=0.05, step_size=0.025, lag=0.03, **KSG, **QUIET)),
                       ("the clock of Y moved by 0.03", lambda: clocks(x, y, t, t - 0.03, 0.05, step_size=0.025))):
    r, error, _, _ = observe(call)
    show('B10', f"a step of 2.5 samples, window_size=0.05 and step_size=0.025: {label_of}",
         error or f"{int(r.repeats['n_windows_retained'][0]) if r.repeats['n_windows_retained'][0] is not None else int(r.repeats['test_eval_rows'][0])} windows")

# C  The lag of today in the cases where a time setting has a rule
for label, call in (("mi(Continuous(x), Continuous(y), window_size=1, lag=3), two signals without a clock",
                     lambda: nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=1, lag=3, **KSG, **QUIET)),
                    ("mi(Continuous(x, sample_rate=100), y, window_size=0.01, lag=0.03), one clock",
                     lambda: nmi.mi(nmi.Continuous(x, sample_rate=RATE), y, window_size=0.01, lag=0.03, **KSG, **QUIET))):
    r, error, warned, _ = observe(call)
    show('C1', label, error or f"{r.dataframe['estimate_mean'][0]:.2f}. Warnings: {[m[:140] for m in warned]}")
r, error, warned, lines = observe(lambda: nmi.mi(x, y, lag=3.5, **KSG, **QUIET, verbose=True))
show('C2', "mi(x, y, lag=3.5, verbose=True)", error or f"{r.dataframe['estimate_mean'][0]:.2f}. {[line for line in lines if 'lag' in line.lower()]}")
for value in (5000, float('nan'), []):
    show('C3', f"mi(x, y, lag={value})", estimate(lambda: nmi.mi(x, y, lag=value, **KSG, **QUIET)))
show('C4', "transfer_entropy(source=x, target=y, history_window=1, lag=[2, 2.5]) on plain arrays",
     estimate(lambda: nmi.transfer_entropy(source=x, target=y, history_window=1, lag=[2, 2.5], **KSG, **QUIET)))
cx, cy = nmi.Continuous(x, sample_rate=RATE), nmi.Continuous(y, sample_rate=RATE)
show('C4', "transfer_entropy(source=Continuous(x, sample_rate=100), target=Continuous(y, sample_rate=100), history_window=1, lag=[0.02, 2])",
     estimate(lambda: nmi.transfer_entropy(source=cx, target=cy, history_window=1, lag=[0.02, 2], **KSG, **QUIET)))
r, error, warned, _ = observe(lambda: nmi.mi(rows_x, rows_y, lag=[1, 1.5], **KSG, **QUIET))
show('C5', "mi(rows_x, rows_y, lag=[1, 1.5]) on rows built already",
     (error or f"ran, estimates {', '.join(f'{v:.2f}' for v in r.dataframe['estimate_mean'])}. Warnings: {[m[:118] for m in warned][:1]}")[:330])
for label, more in (("mi(x, y, lag=[2.6, 3.6]), the rows as given", dict()), ("mi(x, y, window_size=1, lag=[2.6, 3.6]), the same rows cut by a window of one sample", dict(window_size=1))):
    r, error, warned, _ = observe(lambda: nmi.mi(x, y, lag=[2.6, 3.6], **more, **KSG, **QUIET))
    show('C6', label, error or f"{', '.join(f'{v:.2f}' for v in r.dataframe['estimate_mean'])}. Rows: {[int(v) for v in r.repeats['test_eval_rows']]}. "
                               f"Columns of the result that give a lag: {[c for c in r.repeats.columns if 'lag' in c]}. Warnings: {[m[:66] for m in warned][:1]}")
