"""The reading of today in the library itself: between samples, in time order and at a hole.

`reading_rules_exact.py` compares two ways to read a continuous stream with exact numbers. This
script checks on the library that the reading called `today` there is what the code does, and it
measures the cases that the exact model does not cover.

Part 1. Two streams whose clocks differ by a part of a sample period.
Part 2. The rows of a quantity over time when the clocks differ, and when one stream is slower.
Part 3. Quantities over time on a recording with missing samples: ten long holes, and single
        samples. KSG trains no network. `rows of a hole dropped` keeps the rows that touch no
        missing sample.
Part 4. Windows on a recording with missing frames and with pauses. The two columns of the
        suggestion count the windows where every slot has its recorded sample, and the windows
        that a line can fill when it reads across a pause of at most 2.5 sample periods.
Part 5. An estimate from windows of 5 values when single samples of one stream are missing. KSG.
Part 6. A trained network (default network, 40 epochs): the storage of part 3 a), windows of 50
        values with single missing samples, and two independent streams that lost the same
        samples. It runs with `--train`.

A run takes about 4 minutes, and about 7 minutes with `--train`.

Result on 4 Dec 2026 (commit 3696ca1, CPU):

Part 1. Two 100 Hz streams of white noise, windows of 5 samples. The clock of Y starts `phase`
        periods after the clock of X, so the grid sits on the samples of Y.
  phase |  a window of Y is  a window of X is a value of X is (1 - phase) * sample  variance of X
        |       its samples       its samples                + phase * next sample in the windows
   0.00 |              True              True                                 True          0.997
   0.25 |              True             False                                 True          0.622
   0.50 |              True             False                                 True          0.497

Part 2. The rows of a quantity over time for white noise.
  a) X and Y at 100 Hz, the clock of Y `phase` periods late. Correlation of a row with the next row.
     phase |       X  a line between samples gives       Y
      0.00 |  -0.012                         0.000  +0.001
      0.25 |  +0.287                         0.300  +0.001
      0.50 |  +0.488                         0.500  +0.001
  b) X at 100 Hz and Y at 30 Hz on the grid of X.
     Y has 6000 samples and 20000 rows, and 2000 rows are a recorded sample.
     Correlation of a row of Y with the next row: +0.881.
     Share of the rows of Y that continue the line of the two rows before: 0.50. Warnings: 0.

Part 3. Quantities over time with a history of 3 rows, 20000 samples at 100 Hz. Bits from KSG.
  A complete recording, storage of the AR(1) process: 0.3376 from the call of the library and 0.3376 from rows built by hand.
  a) Ten holes of one width.
     quantity                     missing in   true  missing |  complete  today: holes  rows of a hole       rows kept
                                                             | recording     on a line         dropped                
     storage of white noise                x  0.000       2% |    -0.003         0.094          -0.004  19567 of 19997
     storage of white noise                x  0.000      10% |    -0.003         0.650          -0.007  17967 of 19997
     storage of an AR(1) process           x  0.322       2% |     0.338         0.398           0.338  19567 of 19997
     storage of an AR(1) process           x  0.322      10% |     0.338         0.956           0.341  17967 of 19997
     TE X->Y, Y follows X            x and y  0.357       2% |     0.343         0.343           0.345  19567 of 19997
     TE X->Y, Y follows X            x and y  0.357      10% |     0.343         0.340           0.343  17967 of 19997
     TE X->Y, Y follows X                  x  0.357       2% |     0.343         0.335           0.345  19567 of 19997
     TE X->Y, Y follows X                  x  0.357      10% |     0.343         0.300           0.343  17967 of 19997
     TE Y->X, Y follows X            x and y  0.000       2% |     0.004         0.008           0.004  19567 of 19997
     TE Y->X, Y follows X            x and y  0.000      10% |     0.004         0.026           0.004  17967 of 19997
     TE Y->X, Y follows X                  x  0.000       2% |     0.004         0.004           0.004  19567 of 19997
     TE Y->X, Y follows X                  x  0.000      10% |     0.004         0.005           0.004  17967 of 19997
  b) Single samples, each one missing with the given probability.
     quantity                     missing in   true  missing |  complete  today: holes  rows of a hole       rows kept
                                                             | recording        filled         dropped                
     storage of white noise                x  0.000       1% |    -0.003        -0.005          -0.004  19261 of 19997
     storage of white noise                x  0.000       5% |    -0.003         0.016          -0.005  16336 of 19997
     storage of an AR(1) process           x  0.322       1% |     0.338         0.342           0.338  19304 of 19997
     storage of an AR(1) process           x  0.322       5% |     0.338         0.366           0.326  16303 of 19997
     TE X->Y, Y follows X            x and y  0.357       1% |     0.343         0.328           0.343  19160 of 19997
     TE X->Y, Y follows X            x and y  0.357       5% |     0.343         0.287           0.339  16269 of 19997
     TE X->Y, Y follows X                  x  0.357       1% |     0.343         0.336           0.341  19197 of 19997
     TE X->Y, Y follows X                  x  0.357       5% |     0.343         0.312           0.337  16503 of 19997
     TE Y->X, Y follows X            x and y  0.000       1% |     0.004         0.000           0.000  19154 of 19997
     TE Y->X, Y follows X            x and y  0.000       5% |     0.004         0.009           0.012  16245 of 19997
     TE Y->X, Y follows X                  x  0.000       1% |     0.004         0.004           0.003  19202 of 19997
     TE Y->X, Y follows X                  x  0.000       5% |     0.004         0.006           0.007  16284 of 19997

Part 4. Windows of 50 samples of a 100 Hz recording of 30000 samples.
  what is missing                    |  today:  kept  kept with a  created values in  warnings |  suggested, kept:  a line across at
                                     |   built       created value   the worst window           |  recorded samples  most 2.5 periods
  1 % of the frames, one at a time   |     600   600          233            4 of 50         0 |               367               599
  ten pauses of 0.3 s                |     600   600           10           30 of 50         1 |               590               590
      the warning: ContinuousWindowDataset: 10/600 retained window(s) have more than bridged_share=0.3 of their samples bridged by interpolation across
  ten pauses of 3 s                  |     600   550           20           30 of 50         1 |               530               530
      the warning: ContinuousWindowDataset: 20/550 retained window(s) have more than bridged_share=0.3 of their samples bridged by interpolation across

Part 5. Windows of 5 values of X and of Y, two recordings of one smooth signal with noise variance 1.
        The exact information is 0.850 bits. Single samples of X are missing, each with the given
        probability. Bits from KSG, mean and standard deviation over 5 recordings of 6000 windows.
   missing |  today: missing values  windows |  windows with a missing  windows
           |                 filled          |          sample dropped         
        0% |         0.811 +- 0.008     6000 |          0.811 +- 0.008     6000
        1% |         0.805 +- 0.009     6000 |          0.806 +- 0.009     5712
        5% |         0.802 +- 0.013     6000 |          0.810 +- 0.015     4654
       20% |         0.751 +- 0.009     6000 |          0.769 +- 0.015     1968

Part 6. A trained network (default network, 40 epochs).
  a) Storage of white noise, history of 3 rows, ten holes. The truth is 0 bits.
     complete recording: 0.000
     2% missing: today 0.009, rows of a hole dropped 0.000
     10% missing: today 0.055, rows of a hole dropped 0.000
  b) Windows of 50 values of X and of Y, two recordings of one smooth signal. Single samples of X are
     missing, each with the given probability.
        noise  exact  missing |  today: missing  windows |  windows with a missing  windows
     variance   bits          |   values filled          |          sample dropped         
            1  5.380       0% |           5.246     6000 |                   5.246     6000
            1  5.380       1% |           5.202     6000 |                   4.868     3588
            1  5.380       5% |           5.050     6000 |                   3.761      455
            4  2.249       0% |           2.357     6000 |                   2.357     6000
            4  2.249       1% |           2.336     6000 |                   2.403     3588
            4  2.249       5% |           2.295     6000 |                   2.029      455
  c) X and Y are independent white noise, and one recorder lost the same samples of both. The truth is
     0 bits. A missing value is filled in both streams, so the two windows share the shape of the line.
     what is missing                        channels  values per |   today  windows |  dropped  windows
     5 % of the samples, one at a time             1           5 |  +0.000     6000 |   +0.000     4705
     5 % of the samples, one at a time             8           5 |  +0.000     6000 |   +0.000     4653
     1000 pauses of 30 samples                     1          50 |  +0.002     5968 |   +0.002     4575
     1000 pauses of 30 samples                     8          50 |  +0.000     5962 |   +0.007     4600

What the numbers say.

1. The reading called `today` in `reading_rules_exact.py` is the reading of the library. A value of
   the stream that is off the grid is (1 - phase) times a sample plus phase times the next
   sample, and white noise keeps 62 % and 50 % of its variance.
2. On the grid of a quantity over time the stream that is off the grid has a correlation of 0.29
   and 0.49 between a row and the next row, for white noise. A stream that is slower than the
   grid gets rows on lines between its samples. Half of its rows continue the line of the two
   rows before, and no message says so.
3. A long hole that is filled by a line raises storage. With ten holes white noise has 0.09 and
   0.65 bits, where the truth is 0. The AR(1) process has 0.40 and 0.96 bits against 0.34 on the
   complete recording. With the rows of a hole dropped the estimate is within 0.004 bits of the
   complete recording.
4. With long holes the transfer entropy changes less than storage. When only X has holes, the
   transfer entropy from X to Y falls from 0.34 to 0.30 bits with 10 % missing, because a row of
   X on a line says nothing about Y. In the direction without a link it rises from 0.004 to
   0.026 bits when both streams have the holes.
5. Single missing samples change storage little. With 5 % of the samples missing, white noise has
   0.02 bits and the AR(1) process has 0.37 against 0.34 bits. They lower the transfer entropy in
   the direction of the link, from 0.34 to 0.29 bits with 5 % missing in both streams. With the
   rows of a missing sample dropped the estimates are within 0.012 bits of the complete
   recording, and 82 % of the rows are left.
6. With 1 % of the frames missing one at a time, the defaults of today keep all 600 windows of 50
   samples. 233 of them contain a created value, and no message says so. A reading of recorded
   samples only keeps 367 windows, and a line across at most 2.5 periods keeps 599. With pauses
   the defaults of today keep windows where 30 of 50 values are created, and one warning says so.
7. An estimate from windows of 5 values is the same with both treatments, within the spread over
   the recordings: 0.80 against 0.81 bits with 5 % missing, and 0.75 against 0.77 bits with 20 %
   missing. KSG gives 0.81 bits on the complete recording, and the exact value is 0.85 bits.
8. With windows of 50 values most windows contain a missing sample, and the estimate from the
   complete windows suffers. With 5 % missing and an exact value of 5.38 bits, a trained network
   gives 5.05 bits from the 6000 windows with filled values and 3.76 bits from the 455 complete
   windows. With 1 % missing it gives 5.20 against 4.87 bits. With more noise the two are 2.30
   against 2.03 bits at 5 % missing, where the exact value is 2.25 bits.
9. A trained network shows the effect of point 3 on a smaller scale: 0.009 and 0.055 bits for
   white noise, and 0.000 with the rows of a hole dropped.
10. Two independent streams that lost the same samples get a line at the same place in both
    windows, so the two windows share a shape that the signals do not share. The trained network
    found none of it: at most 0.002 bits with the values filled, for single samples and for
    pauses of 30 samples, with 1 and with 8 channels. A scratch run with 300 epochs gave the same.
"""
import sys
import warnings
from collections import OrderedDict

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.analysis.offsets import one_step_series
from neural_mi.data.handler import create_dataset
from neural_mi.utils import build_offset_arrays

from reading_rules_exact import kernel, window_mi

RATE = 100.0
KSG = dict(estimator='ksg', seed=0, verbose=False, show_progress=False)


def quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return call(*args, **kwargs)


def estimate(result):
    return float(result.dataframe['mi_mean'].iloc[0])


def continuous(data, time, window, **more):
    return dict(data=data, time=time, processor_type='continuous', processor_params=dict(window_size=window, **more))


# ------------------------------------------------------------------------------------------------
# Part 1. Is the reading `today` of reading_rules_exact.py what the library does?
# ------------------------------------------------------------------------------------------------

def part_1():
    rng = np.random.default_rng(0)
    n, slots = 4000, 5
    x, y = rng.standard_normal((n, 1)), rng.standard_normal((n, 1))
    t = np.arange(n) / RATE
    print("Part 1. Two 100 Hz streams of white noise, windows of 5 samples. The clock of Y starts `phase`")
    print("        periods after the clock of X, so the grid sits on the samples of Y.")
    print(f"  {'phase':>5} | {'a window of Y is':>17} {'a window of X is':>17} {'a value of X is (1 - phase) * sample':>36} {'variance of X':>14}")
    print(f"  {'':>5} | {'its samples':>17} {'its samples':>17} {'+ phase * next sample':>36} {'in the windows':>14}")
    for phase in (0.0, 0.25, 0.5):
        bundle = quiet(create_dataset, OrderedDict(x=continuous(x, t, slots / RATE),
                                                    y=continuous(y, t + phase / RATE, slots / RATE)))
        wx = bundle.stream('x').data.numpy()[:, 0, :]
        wy = bundle.stream('y').data.numpy()[:, 0, :]
        k = min(len(wx), n // slots - 1)
        samples = x[:k * slots, 0].reshape(k, slots)
        line = (1.0 - phase) * samples + phase * x[1:k * slots + 1, 0].reshape(k, slots)
        y_is = bool(np.allclose(wy[:k], y[:k * slots, 0].reshape(k, slots), atol=1e-5))
        x_is = bool(np.allclose(wx[:k], samples, atol=1e-5))
        x_line = bool(np.allclose(wx[:k], line, atol=1e-4))
        print(f"  {phase:5.2f} | {str(y_is):>17} {str(x_is):>17} {str(x_line):>36} {wx[:k].var():14.3f}")


# ------------------------------------------------------------------------------------------------
# Part 2. The rows of a quantity over time.
# ------------------------------------------------------------------------------------------------

def part_2():
    rng = np.random.default_rng(1)
    n = 20000
    x, y = rng.standard_normal((n, 1)), rng.standard_normal((n, 1))
    t = np.arange(n) / RATE
    print("\nPart 2. The rows of a quantity over time for white noise.")
    print("  a) X and Y at 100 Hz, the clock of Y `phase` periods late. Correlation of a row with the next row.")
    print(f"     {'phase':>5} | {'X':>7} {'a line between samples gives':>29} {'Y':>7}")
    for phase in (0.0, 0.25, 0.5):
        rows = quiet(one_step_series, OrderedDict(x=continuous(x, t, 1 / RATE),
                                                  y=continuous(y, t + phase / RATE, 1 / RATE)), 'this script')
        sx, sy = np.asarray(rows['x']).ravel()[:-1], np.asarray(rows['y']).ravel()[:-1]
        expect = phase * (1 - phase) / ((1 - phase) ** 2 + phase ** 2)
        print(f"     {phase:5.2f} | {np.corrcoef(sx[:-1], sx[1:])[0, 1]:+7.3f} {expect:29.3f} "
              f"{np.corrcoef(sy[:-1], sy[1:])[0, 1]:+7.3f}")
    slow = rng.standard_normal((n * 3 // 10, 1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rows = one_step_series(OrderedDict(x=continuous(x, t, 1 / RATE),
                                           y=continuous(slow, np.arange(len(slow)) / 30.0, 1 / RATE)), 'this script')
    sy = np.asarray(rows['y']).ravel()
    recorded = int(np.isin(sy, slow.astype(np.float32).ravel()).sum())
    on_line = float((np.abs(sy[2:] - 2 * sy[1:-1] + sy[:-2]) < 1e-5).mean())
    print("  b) X at 100 Hz and Y at 30 Hz on the grid of X.")
    print(f"     Y has {len(slow)} samples and {len(sy)} rows, and {recorded} rows are a recorded sample.")
    print(f"     Correlation of a row of Y with the next row: {np.corrcoef(sy[:-1], sy[1:])[0, 1]:+.3f}.")
    print(f"     Share of the rows of Y that continue the line of the two rows before: {on_line:.2f}. Warnings: {len(caught)}.")


# ------------------------------------------------------------------------------------------------
# Part 3. A quantity over time on a recording with missing samples.
# ------------------------------------------------------------------------------------------------

def ten_holes(n, share, count=10):
    """Which samples were recorded when `count` holes of one width, spread evenly, remove `share` of them."""
    keep = np.ones(n, dtype=bool)
    width = int(round(share * n / count))
    for i in range(count):
        keep[int((i + 0.5) * n / count):int((i + 0.5) * n / count) + width] = False
    return keep


def single_samples(n, share, rng):
    """Which samples were recorded when each sample is missing with the probability `share`, on its own."""
    keep = rng.random(n) >= share
    keep[[0, -1]] = True
    return keep


def rows_without_holes(series, keep, spec, k):
    """The rows of the quantity that touch no missing sample. Row r uses the samples r to r + k."""
    whole = np.convolve(keep.astype(int), np.ones(k + 1, dtype=int), mode='valid') == k + 1
    return tuple(None if part is None else part[torch.as_tensor(whole)] for part in build_offset_arrays(series, spec)[:3])


def ksg_rows(a, b, c=None):
    if c is None:
        return estimate(quiet(nmi.run, a, b, **KSG))
    return estimate(quiet(nmi.run, a, b, mode='conditional', conditional=nmi.Conditional(w_data=c), **KSG))


def processing(t, streams):
    spec = {}
    for name in streams:
        spec.update({name: 'continuous', f'{name}_time': t[name], f'{name}_params': {'window_size': 1 / RATE}})
    return nmi.Processing(**spec)


def test_signals(n, seed=2):
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n, 1))
    ar, e = np.zeros((n, 1)), rng.standard_normal(n)
    for i in range(1, n):
        ar[i, 0] = 0.6 * ar[i - 1, 0] + e[i]
    drive, driven = rng.standard_normal((n, 1)), np.zeros((n, 1))
    driven[1:, 0] = 0.8 * drive[:-1, 0] + rng.standard_normal(n - 1)
    return white, ar, drive, driven


def part_3(n=20000, k=3):
    white, ar, drive, driven = test_signals(n)
    ais = {'A': [('x', s) for s in range(-k, 0)], 'B': [('x', 0)]}
    te = {'A': [('x', s) for s in range(-k, 0)], 'B': [('y', 0)], 'C': [('y', s) for s in range(-k, 0)]}
    te_back = {'A': [('y', s) for s in range(-k, 0)], 'B': [('x', 0)], 'C': [('x', s) for s in range(-k, 0)]}
    t_full = np.arange(n) / RATE

    by_call = estimate(quiet(nmi.active_information_storage, ar, k=k, **KSG))
    by_hand = ksg_rows(*build_offset_arrays({'x': ar}, ais)[:3])
    print(f"\nPart 3. Quantities over time with a history of {k} rows, {n} samples at 100 Hz. Bits from KSG.")
    print(f"  A complete recording, storage of the AR(1) process: {by_call:.4f} from the call of the library and "
          f"{by_hand:.4f} from rows built by hand.")
    pair = {'x': drive, 'y': driven}
    cases = (
        ('storage of white noise', {'x': white}, ais, 0.0, 'ais', 'x'),
        ('storage of an AR(1) process', {'x': ar}, ais, -0.5 * np.log2(1 - 0.36), 'ais', 'x'),
        ('TE X->Y, Y follows X', pair, te, 0.5 * np.log2(1 + 0.64), 'te', 'x and y'),
        ('TE X->Y, Y follows X', pair, te, 0.5 * np.log2(1 + 0.64), 'te', 'x'),
        ('TE Y->X, Y follows X', pair, te_back, 0.0, 'te_back', 'x and y'),
        ('TE Y->X, Y follows X', pair, te_back, 0.0, 'te_back', 'x'),
    )
    complete = {}
    rng = np.random.default_rng(4)
    patterns = (("  a) Ten holes of one width.", 'on a line', lambda share: ten_holes(n, share), (0.02, 0.10)),
                ("  b) Single samples, each one missing with the given probability.", 'filled',
                 lambda share: single_samples(n, share, rng), (0.01, 0.05)))
    for title, word, pattern, shares in patterns:
        print(title)
        print(f"     {'quantity':28s} {'missing in':>10} {'true':>6} {'missing':>8} | {'complete':>9} {'today: holes':>13} "
              f"{'rows of a hole':>15} {'rows kept':>15}")
        print(f"     {'':28s} {'':>10} {'':>6} {'':>8} | {'recording':>9} {word:>13} {'dropped':>15} {'':>15}")
        for label, series, spec, truth, kind, where in cases:
            full = build_offset_arrays(series, spec)[:3]
            if (label, kind) not in complete:
                complete[label, kind] = ksg_rows(*full)
            for share in shares:
                keep = pattern(share)
                t = t_full[keep]
                rec = {name: s[keep] for name, s in series.items()}
                if where == 'x' and 'y' in series:            # only the recorder of X lost samples
                    rec, times = {'x': rec['x'], 'y': series['y']}, {'x': t, 'y': t_full}
                else:
                    times = {name: t for name in series}
                proc = processing(times, list(series))
                if kind == 'ais':
                    today = estimate(quiet(nmi.active_information_storage, rec['x'], k=k, processing=proc, **KSG))
                elif kind == 'te':
                    today = estimate(quiet(nmi.transfer_entropy, rec['x'], rec['y'], history_window=k,
                                           processing=proc, **KSG))
                else:
                    proc = processing({'x': times['y'], 'y': times['x']}, ['x', 'y'])
                    today = estimate(quiet(nmi.transfer_entropy, rec['y'], rec['x'], history_window=k,
                                           processing=proc, **KSG))
                a, b, c = rows_without_holes(series, keep, spec, k)
                print(f"     {label:28s} {where:>10} {truth:6.3f} {share:8.0%} | {complete[label, kind]:9.3f} {today:13.3f} "
                      f"{ksg_rows(a, b, c):15.3f} {f'{len(a)} of {len(full[0])}':>15}")


# ------------------------------------------------------------------------------------------------
# Part 4. Windows on a recording with missing frames and with pauses.
# ------------------------------------------------------------------------------------------------

def suggested_keeps(t, period, starts, slots, gap_factor=None):
    """Which windows the suggestion keeps. The grid sits on the samples in this part.

    Without `gap_factor` it is the default reading: every slot of the window has its recorded
    sample. With `gap_factor` it is an interpolation that reads across a pause of at most that
    many sample periods, and never outside the recording."""
    targets = starts[:, None] + np.arange(slots)[None, :] * period
    right = np.clip(np.searchsorted(t, targets - 1e-9, side='left'), 0, len(t) - 1)
    left = np.clip(right - 1, 0, len(t) - 1)
    on_sample = np.abs(t[right] - targets) <= 1e-6
    if gap_factor is None:
        return on_sample.all(axis=1)
    inside = (targets >= t[0] - 1e-9) & (targets <= t[-1] + 1e-9)
    return (inside & (on_sample | (t[right] - t[left] <= gap_factor * period))).all(axis=1)


def part_4(n=30000, slots=50):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((n, 1))
    t_full = np.arange(n) / RATE
    cases = []
    keep = np.ones(n, dtype=bool)
    keep[rng.choice(np.arange(1, n - 1), size=n // 100, replace=False)] = False
    cases.append(('1 % of the frames, one at a time', keep))
    for label, width in (('ten pauses of 0.3 s', 30), ('ten pauses of 3 s', 300)):
        keep = np.ones(n, dtype=bool)
        for start in range(1520, n - 2 * width, 3000):
            keep[start:start + width] = False
        cases.append((label, keep))
    print(f"\nPart 4. Windows of {slots} samples of a 100 Hz recording of {n} samples.")
    print(f"  {'what is missing':34s} | {'today:':>7} {'kept':>5} {'kept with a':>12} {'created values in':>18} {'warnings':>9} | "
          f"{'suggested, kept:':>17} {'a line across at':>17}")
    print(f"  {'':34s} | {'built':>7} {'':>5} {'created value':>12} {'the worst window':>18} {'':>9} | "
          f"{'recorded samples':>17} {'most 2.5 periods':>17}")
    for label, keep in cases:
        rec, t = x[keep], t_full[keep]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            bundle = create_dataset(OrderedDict(x=continuous(rec, t, slots / RATE)))
        w = bundle.stream('x').data.numpy()[:, 0, :]
        first = np.rint(bundle.window_manager.window_times * RATE).astype(int)
        index = first[:, None] + np.arange(slots)[None, :]
        # A value is created when it is not the sample that the complete recording has at its time.
        created = (index >= n) | ~np.isclose(w, x[np.minimum(index, n - 1), 0], atol=1e-5)
        starts = t[0] + np.arange(bundle.n_windows_built) * slots / RATE
        kept = [int(suggested_keeps(t, 1 / RATE, starts, slots, g).sum()) for g in (None, 2.5)]
        print(f"  {label:34s} | {bundle.n_windows_built:7d} {len(w):5d} {int(created.any(axis=1).sum()):12d} "
              f"{f'{int(created.sum(axis=1).max())} of {slots}':>18} {len(caught):9d} | {kept[0]:17d} {kept[1]:17d}")
        for message in caught:
            print(f"      the warning: {str(message.message)[:132]}")


# ------------------------------------------------------------------------------------------------
# Part 5. An estimate from windows when single samples of one stream are missing.
# ------------------------------------------------------------------------------------------------

def smooth_pair(n, var_noise, rng, ell=10.0):
    """Two recordings of one smooth signal, each with white noise. The signal has the variance 1 and
    the covariance exp(-d^2 / 2 ell^2), the `smooth` signal of reading_rules_exact.py."""
    taps = np.arange(-6 * int(ell), 6 * int(ell) + 1)
    g = np.exp(-(taps / ell) ** 2)
    g /= np.sqrt((g ** 2).sum())
    z = np.convolve(rng.standard_normal(n + len(taps) - 1), g, mode='valid')
    return ((z + np.sqrt(var_noise) * rng.standard_normal(n))[:, None],
            (z + np.sqrt(var_noise) * rng.standard_normal(n))[:, None])


def windows_of(streams, slots, step=None):
    """The windows of today's reading, and the index of the first sample of each window that was
    kept. Time is counted in samples here, so a step of several samples is not read as a fraction
    of the window."""
    more = {} if step is None else {'step_size': step}
    bundle = quiet(create_dataset, OrderedDict((name, continuous(data, time, slots, **more))
                                               for name, (data, time) in streams.items()))
    return bundle, np.rint(bundle.window_manager.window_times).astype(int)


def complete_windows(first, slots, keep):
    """Which windows contain no missing sample."""
    index = first[:, None] + np.arange(slots)[None, :]
    return (index < len(keep)).all(axis=1) & keep[np.minimum(index, len(keep) - 1)].all(axis=1)


def three_estimates(x, y, keep_x, keep_y, slots, step, settings):
    """The estimate from the windows of today, and from the windows without a missing sample."""
    t = np.arange(len(x), dtype=float)
    bundle, first = windows_of({'x': (x[keep_x], t[keep_x]), 'y': (y[keep_y], t[keep_y])}, slots, step)
    wx, wy = bundle.stream('x').data, bundle.stream('y').data
    whole = torch.as_tensor(complete_windows(first, slots, keep_x & keep_y))
    return (estimate(quiet(nmi.run, wx, wy, **settings)), len(wx),
            estimate(quiet(nmi.run, wx[whole], wy[whole], **settings)), int(whole.sum()))


def part_5(slots=5, step=40, windows=6000, recordings=5):
    n = step * windows
    exact = window_mi('ideal', slots, 0.0, kernel('smooth', 10.0), 1.0)
    everything = np.ones(n, dtype=bool)
    print(f"\nPart 5. Windows of {slots} values of X and of Y, two recordings of one smooth signal with noise variance 1.")
    print(f"        The exact information is {exact:.3f} bits. Single samples of X are missing, each with the given")
    print(f"        probability. Bits from KSG, mean and standard deviation over {recordings} recordings of {windows} windows.")
    print(f"  {'missing':>8} | {'today: missing values':>22} {'windows':>8} | {'windows with a missing':>23} {'windows':>8}")
    print(f"  {'':>8} | {'filled':>22} {'':>8} | {'sample dropped':>23} {'':>8}")
    rows = {share: [] for share in (0.0, 0.01, 0.05, 0.2)}
    for seed in range(recordings):
        rng = np.random.default_rng(100 + seed)
        x, y = smooth_pair(n, 1.0, rng)
        for share in rows:
            keep = single_samples(n, share, rng) if share else everything
            rows[share].append(three_estimates(x, y, keep, everything, slots, step, KSG))
    for share, values in rows.items():
        today, built, dropped, kept = (np.array(column, dtype=float) for column in zip(*values))
        print(f"  {share:8.0%} | {f'{today.mean():.3f} +- {today.std():.3f}':>22} {built.mean():8.0f} | "
              f"{f'{dropped.mean():.3f} +- {dropped.std():.3f}':>23} {kept.mean():8.0f}")


# ------------------------------------------------------------------------------------------------
# Part 6. The same questions with a trained network (default network, 40 epochs).
# ------------------------------------------------------------------------------------------------

def part_6(n=20000, k=3):
    common = dict(seed=0, verbose=False, show_progress=False, training=nmi.Training(n_epochs=40))
    print("\nPart 6. A trained network (default network, 40 epochs).")

    white = test_signals(n)[0]
    ais = {'A': [('x', s) for s in range(-k, 0)], 'B': [('x', 0)]}
    complete = estimate(quiet(nmi.active_information_storage, white, k=k, **common))
    print(f"  a) Storage of white noise, history of {k} rows, ten holes. The truth is 0 bits.")
    print(f"     complete recording: {complete:.3f}")
    for share in (0.02, 0.10):
        keep = ten_holes(n, share)
        today = estimate(quiet(nmi.active_information_storage, white[keep], k=k,
                               processing=processing({'x': (np.arange(n) / RATE)[keep]}, ['x']), **common))
        a, b, _ = rows_without_holes({'x': white}, keep, ais, k)
        print(f"     {share:.0%} missing: today {today:.3f}, rows of a hole dropped {estimate(quiet(nmi.run, a, b, **common)):.3f}")

    slots, step, windows = 50, 60, 6000
    everything = np.ones(step * windows, dtype=bool)
    print(f"  b) Windows of {slots} values of X and of Y, two recordings of one smooth signal. Single samples of X are")
    print("     missing, each with the given probability.")
    print(f"     {'noise':>8} {'exact':>6} {'missing':>8} | {'today: missing':>15} {'windows':>8} | {'windows with a missing':>23} {'windows':>8}")
    print(f"     {'variance':>8} {'bits':>6} {'':>8} | {'values filled':>15} {'':>8} | {'sample dropped':>23} {'':>8}")
    for var_noise in (1.0, 4.0):
        rng = np.random.default_rng(200)
        x, y = smooth_pair(step * windows, var_noise, rng)
        exact = window_mi('ideal', slots, 0.0, kernel('smooth', 10.0), var_noise)
        for share in (0.0, 0.01, 0.05):
            keep = single_samples(step * windows, share, rng) if share else everything
            today, built, dropped, kept = three_estimates(x, y, keep, everything, slots, step, common)
            print(f"     {var_noise:8g} {exact:6.3f} {share:8.0%} | {today:15.3f} {built:8d} | {dropped:23.3f} {kept:8d}")

    print("  c) X and Y are independent white noise, and one recorder lost the same samples of both. The truth is")
    print("     0 bits. A missing value is filled in both streams, so the two windows share the shape of the line.")
    print(f"     {'what is missing':38s} {'channels':>8} {'values per':>11} | {'today':>7} {'windows':>8} | {'dropped':>8} {'windows':>8}")
    for label, channels, slots, total in (('5 % of the samples, one at a time', 1, 5, 30000),
                                          ('5 % of the samples, one at a time', 8, 5, 30000),
                                          ('1000 pauses of 30 samples', 1, 50, 300000),
                                          ('1000 pauses of 30 samples', 8, 50, 300000)):
        rng = np.random.default_rng(20 + channels)
        x, y = rng.standard_normal((total, channels)), rng.standard_normal((total, channels))
        if 'pauses' in label:
            keep = np.ones(total, dtype=bool)
            for first in rng.choice(np.arange(100, total - 200), size=1000, replace=False):
                keep[first:first + 30] = False
        else:
            keep = single_samples(total, 0.05, rng)
        today, built, dropped, kept = three_estimates(x, y, keep, keep, slots, None, common)
        print(f"     {label:38s} {channels:8d} {slots:11d} | {today:+7.3f} {built:8d} | {dropped:+8.3f} {kept:8d}")


if __name__ == '__main__':
    part_1()
    part_2()
    part_3()
    part_4()
    part_5()
    if '--train' in sys.argv:
        part_6()
