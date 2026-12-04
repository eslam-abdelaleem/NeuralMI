"""What a window is worth when a part of it, or all of it, lies on a line across a pause.

The owner asked on 4 Dec 2026 whether a window still needs a recorded part when the user asks for
an interpolation. Today a window of a continuous stream is kept when 20 % of its values were
recorded (`min_coverage_fraction`). A line fills the rest. After the tenth answer a line fills a
pause only on request. `gap_factor` then says how long a pause the line may cross. `gap_factor`
bounds each pause. It does not bound the share of a window, so a window that is shorter than a
pause can consist of filled values alone. This script measures what such a window is worth and
what a floor on the recorded share of a window does to an estimate.

The model is the one of `reading_rules_exact.py`. X and Y see one signal with variance 1. Each
sample is the signal plus white noise with variance 1. Everything is Gaussian, so the information
between two windows follows from their covariance. Parts 1 to 3 therefore contain no estimator.
The signal is `smooth` (it changes over 10 sample periods) or `rough` (it changes over 2). Samples
are missing in X only. The window of Y is always complete. Part 4 repeats one case of part 3 with
the KSG estimator of the library on simulated recordings.

Five results.

1. A window with a pause keeps less information the less of it was recorded. At a recorded share
   of 20 %, the floor of today, a window keeps 21 to 67 % of the information of a complete window.
   A window without a recorded value keeps 2 to 66 % when the pause is as long as the window and
   0 to 45 % in the middle of a pause that is three times as long (part 1).
2. The recorded share says little about what a filled window keeps. A window of 5 values of the
   smooth signal keeps 66.9 % of its information at a recorded share of 20 % and 66.3 % without a
   recorded value. In the middle of a pause that is three times as long as the window it keeps
   44.9 %. For the rough signal the three numbers are 32.2, 16.0 and 0.1 % (part 1).
3. A row of one value that is filled with the mean of its two neighbours has 140 % of the
   information of a recorded row for the smooth signal and 59 % for the rough one. The mean has
   less noise than a sample. It is also no value from the time of the row. With 5 % of the
   samples missing, the rows together read 1.3 % too high or 2.0 % too low. With 20 % missing they
   read 4.1 % too high or 6.0 % too low (part 2).
4. When the line fills single missing samples only, the floor drops no window of 5, 15 or 50
   values. The line then keeps 5904 windows of 5 values in place of 4645 and 525 windows of 50
   values in place of 43 (part 3 a). The values of a window sit on the samples of the stream
   here. With one filled sample at a time no two filled values are neighbours. At least a third
   of a window of two or more values is then recorded, so the floor of 20 % can act only on a
   row of one value.
5. When the line crosses pauses that are longer than a window, the windows inside a pause have no
   recorded value. With 10 % of the recording in ten such pauses the kept windows have on average
   90 % of the information of a complete window. With the floor of 20 % they have 98.8 to 99.9 %
   (part 3 b). The floor also drops the windows next to a pause of which less than 20 % was
   recorded. KSG reads 81 % and 100 % in the one case of part 4. The script does not look for
   the reason why KSG reads lower than 90 %.

The average of part 3 is an upper limit of the information that the kept windows have together.
It is that information when each window shows which of its values are filled. The mixture of
part 2 is the information when no window shows it. As a rule that drops windows the script tests
the floor of today (20 %) and no other number.

Run `python plan/part2/established/filled_windows.py` (about 35 seconds).

Result on 4 Dec 2026 (commit 8bb2df9):

Part 1. A window of X with one pause, filled by the line. The pause is centred on the window
        to within half a sample. Information with the complete window of Y, in % of a
        complete window of X. `0 %` is a window without a recorded value. The line then runs
        between the sample before the window and the sample after it. In the last column the
        pause is three times as long as the window.
   signal  over  values per | recorded share of the window
                     window |   80 %   60 %   40 %   20 %    0 %  0 %, long pause
   smooth    10           5 |   92.5   82.2   67.6   66.9   66.3             44.9
   smooth    10          15 |   94.8   86.4   73.2   49.8   37.6              2.1
   smooth    10          50 |   91.3   74.7   55.7   36.3   13.3              0.0
    rough     2           5 |   85.6   67.6   48.2   32.2   16.0              0.1
    rough     2          15 |   82.9   63.2   43.5   23.4    5.5              0.0
    rough     2          50 |   80.9   61.0   41.0   21.1    1.7              0.0

Part 2. Rows of one value. A missing sample between two recorded samples is filled with the
        mean of the two (`'linear'` with `gap_factor=2.5`). Two missing samples in a row stay a
        hole. `filled row`: its information in % of a recorded row. `estimate`: the information
        of the kept rows together in % of a recorded row, when each sample is missing with the
        given probability on its own and no estimator can tell a filled row from a recorded
        one. A floor on the recorded share drops the filled rows. The estimate is then 100 %.
   signal  over | filled row |   estimate without a floor
                |            |  5 % missing  20 % missing
   smooth    10 |      140.4 |        101.3         104.1
    rough     2 |       58.7 |         98.0          94.0

Part 3. A recording of 30000 samples of X with missing samples. The windows do not overlap.
        `recorded samples only` is the default after the tenth answer. `average`: the mean
        information of the kept windows in % of a complete window. It is an upper limit of
        the information that the kept windows have together. It is that information when
        each window shows which of its values are filled. A window shows that for a filled
        value between two of its values, because the three lie on one line.
  a) 5 % of the samples are missing, each on its own. The line fills one missing sample (`gap_factor=2.5`).
      signal  over  values per |              treatment  windows   filled       without a   average
                        window |                            kept  in part  recorded value
      smooth    10           5 |  recorded samples only     4645        0               0     100.0
      smooth    10           5 |         line, no floor     5904     1259               0      98.9
      smooth    10           5 |    line, floor of 20 %     5904     1259               0      98.9
      smooth    10          15 |  recorded samples only      925        0               0     100.0
      smooth    10          15 |         line, no floor     1917      992               0      98.8
      smooth    10          15 |    line, floor of 20 %     1917      992               0      98.8
      smooth    10          50 |  recorded samples only       43        0               0     100.0
      smooth    10          50 |         line, no floor      525      482               0      98.8
      smooth    10          50 |    line, floor of 20 %      525      482               0      98.8
       rough     2           5 |  recorded samples only     4645        0               0     100.0
       rough     2           5 |         line, no floor     5904     1259               0      97.0
       rough     2           5 |    line, floor of 20 %     5904     1259               0      97.0
       rough     2          15 |  recorded samples only      925        0               0     100.0
       rough     2          15 |         line, no floor     1917      992               0      96.8
       rough     2          15 |    line, floor of 20 %     1917      992               0      96.8
       rough     2          50 |  recorded samples only       43        0               0     100.0
       rough     2          50 |         line, no floor      525      482               0      96.7
       rough     2          50 |    line, floor of 20 %      525      482               0      96.7
  b) Ten pauses of 300 samples each remove 10 % of the recording. The line fills every pause (`gap_factor` above 301).
      signal  over  values per |              treatment  windows   filled       without a   average
                        window |                            kept  in part  recorded value
      smooth    10           5 |  recorded samples only     5392        0               0     100.0
      smooth    10           5 |         line, no floor     6000       16             592      90.2
      smooth    10           5 |    line, floor of 20 %     5408       16               0      99.9
      smooth    10          15 |  recorded samples only     1791        0               0     100.0
      smooth    10          15 |         line, no floor     2000       18             191      90.2
      smooth    10          15 |    line, floor of 20 %     1806       15               0      99.8
      smooth    10          50 |  recorded samples only      530        0               0     100.0
      smooth    10          50 |         line, no floor      600       20              50      90.2
      smooth    10          50 |    line, floor of 20 %      546       16               0      99.0
       rough     2           5 |  recorded samples only     5392        0               0     100.0
       rough     2           5 |         line, no floor     6000       16             592      90.0
       rough     2           5 |    line, floor of 20 %     5408       16               0      99.9
       rough     2          15 |  recorded samples only     1791        0               0     100.0
       rough     2          15 |         line, no floor     2000       18             191      90.0
       rough     2          15 |    line, floor of 20 %     1806       15               0      99.7
       rough     2          50 |  recorded samples only      530        0               0     100.0
       rough     2          50 |         line, no floor      600       20              50      90.0
       rough     2          50 |    line, floor of 20 %      546       16               0      98.8

Part 4. The case of part 3 b) with the smooth signal and windows of 5 values, estimated with KSG
        on 5 simulated recordings. The exact value of a complete window is 0.850 bits.
               treatment  windows |  KSG, bits  lowest  highest |  in % of the complete
                                  |       mean                  |             recording
  the complete recording     6000 |      0.822   0.793    0.863 |                 100.0
   recorded samples only     5392 |      0.822   0.782    0.860 |                 100.0
          line, no floor     6000 |      0.663   0.629    0.715 |                  80.6
     line, floor of 20 %     5408 |      0.820   0.781    0.858 |                  99.8
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reading_rules_exact import info_bits, joint, kernel  # noqa: E402

VAR_NOISE = 1.0
SIGNALS = (('smooth', 10.0), ('rough', 2.0))
FLOOR = 0.2                                   # `min_coverage_fraction` of today
KSG = dict(estimator='ksg', seed=0, verbose=False, show_progress=False)


def line_reading(recorded, n, start):
    """A window of n values that starts at sample `start`, with a line across every pause.

    `recorded` marks the samples of the recording that exist. The result is the times of the
    samples that the window uses, counted from the start of the window, and the map from those
    samples to the n values of the window."""
    idx = np.flatnonzero(recorded)
    entries = []
    for slot in range(start, start + n):
        right = int(np.searchsorted(idx, slot))
        if right < len(idx) and idx[right] == slot:
            entries.append([(slot, 1.0)])
            continue
        if right == 0 or right == len(idx):
            raise ValueError("the window leaves the recording")
        lo, hi = idx[right - 1], idx[right]
        share = (slot - lo) / (hi - lo)
        entries.append([(lo, 1.0 - share), (hi, share)])
    samples = sorted({s for row in entries for s, _ in row})
    column = {s: j for j, s in enumerate(samples)}
    a = np.zeros((n, len(samples)))
    for i, row in enumerate(entries):
        for s, weight in row:
            a[i, column[s]] = weight
    return np.array(samples, dtype=float) - start, a


def complete_bits(n, kern):
    return info_bits(np.arange(n, dtype=float), np.eye(n), np.arange(n), kern, VAR_NOISE)


def window_bits(recorded, n, start, kern):
    return info_bits(*line_reading(recorded, n, start), np.arange(n), kern, VAR_NOISE)


def one_pause(n, missing):
    """A recording with one pause of `missing` samples whose middle is the middle of a window of
    n values. Returns the samples that exist and the start of the window."""
    first = (n - missing) // 2                      # negative when the pause is longer than the window
    lo, hi = min(first, 0) - 1, max(first + missing, n) + 1
    recorded = np.ones(hi - lo, dtype=bool)
    recorded[first - lo:first - lo + missing] = False
    return recorded, -lo


# ------------------------------------------------------------------------------------------------
# Part 1. One window, by the share of it that was recorded.
# ------------------------------------------------------------------------------------------------

def part_1():
    print("Part 1. A window of X with one pause, filled by the line. The pause is centred on the window")
    print("        to within half a sample. Information with the complete window of Y, in % of a")
    print("        complete window of X. `0 %` is a window without a recorded value. The line then runs")
    print("        between the sample before the window and the sample after it. In the last column the")
    print("        pause is three times as long as the window.")
    print(f"  {'signal':>7} {'over':>5} {'values per':>11} | recorded share of the window")
    print(f"  {'':>7} {'':>5} {'window':>11} | {'80 %':>6} {'60 %':>6} {'40 %':>6} {'20 %':>6} {'0 %':>6} {'0 %, long pause':>16}")
    for kind, ell in SIGNALS:
        kern = kernel(kind, ell)
        for n in (5, 15, 50):
            full = complete_bits(n, kern)
            cells = []
            for missing in (n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5, n, 3 * n):
                recorded, start = one_pause(n, missing)
                cells.append(100 * window_bits(recorded, n, start, kern) / full)
            cells = [round(c, 1) + 0.0 for c in cells]            # no "-0.0" for a rounding error
            print(f"  {kind:>7} {ell:5g} {n:11d} | " + " ".join(f"{c:6.1f}" for c in cells[:5]) + f" {cells[5]:16.1f}")


# ------------------------------------------------------------------------------------------------
# Part 2. Rows of one value, where a filled row is a window without a recorded value.
# ------------------------------------------------------------------------------------------------

def mixture_bits(covariances, weights, reach=12.0, points=2401):
    """I(X; Y) in bits when a row (x, y) is drawn from one of several Gaussians with mean 0, and
    the estimator does not know from which. The integral runs over a grid."""
    grid = np.linspace(-reach, reach, points)
    step = grid[1] - grid[0]
    gx, gy = np.meshgrid(grid, grid, indexing='ij')
    p = np.zeros_like(gx)
    for cov, weight in zip(covariances, weights):
        inv, det = np.linalg.inv(cov), np.linalg.det(cov)
        p += weight * np.exp(-0.5 * (inv[0, 0] * gx ** 2 + 2 * inv[0, 1] * gx * gy + inv[1, 1] * gy ** 2)) \
            / (2 * np.pi * np.sqrt(det))
    px, py = p.sum(axis=1) * step, p.sum(axis=0) * step
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(p > 0, p * np.log2(p / (px[:, None] * py[None, :])), 0.0)
    return float(terms.sum() * step * step)


def part_2():
    print("\nPart 2. Rows of one value. A missing sample between two recorded samples is filled with the")
    print("        mean of the two (`'linear'` with `gap_factor=2.5`). Two missing samples in a row stay a")
    print("        hole. `filled row`: its information in % of a recorded row. `estimate`: the information")
    print("        of the kept rows together in % of a recorded row, when each sample is missing with the")
    print("        given probability on its own and no estimator can tell a filled row from a recorded")
    print("        one. A floor on the recorded share drops the filled rows. The estimate is then 100 %.")
    print(f"  {'signal':>7} {'over':>5} | {'filled row':>10} | {'estimate without a floor':>26}")
    print(f"  {'':>7} {'':>5} | {'':>10} | {'5 % missing':>12} {'20 % missing':>13}")
    for kind, ell in SIGNALS:
        kern = kernel(kind, ell)
        recorded, start = one_pause(1, 1)
        tx, a = line_reading(recorded, 1, start)
        cov_filled = joint(tx, a, np.arange(1), kern, VAR_NOISE)
        cov_recorded = joint(np.arange(1, dtype=float), np.eye(1), np.arange(1), kern, VAR_NOISE)
        one_row = complete_bits(1, kern)
        filled = 100 * window_bits(recorded, 1, start, kern) / one_row
        check = mixture_bits([cov_recorded], [1.0])
        assert abs(check - one_row) < 1e-4, (check, one_row)
        cells = []
        for s in (0.05, 0.2):
            rows_recorded, rows_filled = 1 - s, s * (1 - s) ** 2
            share = rows_filled / (rows_recorded + rows_filled)
            cells.append(100 * mixture_bits([cov_recorded, cov_filled], [1 - share, share]) / one_row)
        print(f"  {kind:>7} {ell:5g} | {filled:10.1f} | {cells[0]:12.1f} {cells[1]:13.1f}")


# ------------------------------------------------------------------------------------------------
# Part 3. A recording with long pauses that the user lets the line cross.
# ------------------------------------------------------------------------------------------------

def single_samples(n_samples, share, seed=0):
    """Which samples exist when each sample is missing with the probability `share`, on its own."""
    recorded = np.random.default_rng(seed).random(n_samples) >= share
    recorded[[0, -1]] = True
    return recorded


def long_pauses(n_samples, share=0.1, count=10):
    """Which samples exist when `count` pauses of one length remove `share` of the recording.
    Pause i starts 3 + 7 i samples after the middle of its tenth of the recording, so the pauses
    start at different places of a window."""
    recorded = np.ones(n_samples, dtype=bool)
    width = int(round(share * n_samples / count))
    for i in range(count):
        first = int((i + 0.5) * n_samples / count) + 3 + 7 * i
        recorded[first:first + width] = False
    return recorded


def missing_run(recorded):
    """For every sample the number of missing samples in a row that it belongs to, 0 if it exists."""
    run = np.zeros(len(recorded), dtype=int)
    edges = np.flatnonzero(np.diff(np.concatenate(([True], recorded, [True])).astype(int)))
    for first, after in zip(edges[::2], edges[1::2]):
        run[first:after] = after - first
    return run


def windows_of(recorded, n, longest_fill):
    """The start of every window of n values, its recorded share, and whether it meets a hole. The
    windows do not overlap. A hole is a run of more than `longest_fill` missing samples, so the
    line fills the shorter runs. `gap_factor` is `longest_fill + 1.5`."""
    starts = np.arange(0, len(recorded) - n + 1, n)
    shares = recorded[:len(starts) * n].reshape(len(starts), n).mean(axis=1)
    hole = missing_run(recorded)[:len(starts) * n].reshape(len(starts), n).max(axis=1) > longest_fill
    return starts, shares, hole


TREATMENTS = (('recorded samples only', lambda share, hole: share == 1.0),
              ('line, no floor', lambda share, hole: not hole),
              ('line, floor of 20 %', lambda share, hole: not hole and share >= FLOOR))


def kept_by(keeps, shares, hole):
    return np.array([keeps(s, h) for s, h in zip(shares, hole)])


def part_3(n_samples=30000):
    cases = (("a) 5 % of the samples are missing, each on its own. The line fills one missing sample "
              "(`gap_factor=2.5`).", single_samples(n_samples, 0.05), 1),
             ("b) Ten pauses of 300 samples each remove 10 % of the recording. The line fills every pause "
              "(`gap_factor` above 301).", long_pauses(n_samples), 300))
    print(f"\nPart 3. A recording of {n_samples} samples of X with missing samples. The windows do not overlap.")
    print("        `recorded samples only` is the default after the tenth answer. `average`: the mean")
    print("        information of the kept windows in % of a complete window. It is an upper limit of")
    print("        the information that the kept windows have together. It is that information when")
    print("        each window shows which of its values are filled. A window shows that for a filled")
    print("        value between two of its values, because the three lie on one line.")
    for title, recorded, longest_fill in cases:
        print(f"  {title}")
        print(f"     {'signal':>7} {'over':>5} {'values per':>11} | {'treatment':>22} {'windows':>8} {'filled':>8} "
              f"{'without a':>15} {'average':>9}")
        print(f"     {'':>7} {'':>5} {'window':>11} | {'':>22} {'kept':>8} {'in part':>8} {'recorded value':>15} {'':>9}")
        for kind, ell in SIGNALS:
            kern = kernel(kind, ell)
            for n in (5, 15, 50):
                starts, shares, hole = windows_of(recorded, n, longest_fill)
                full, cache, bits = complete_bits(n, kern), {}, np.full(len(starts), np.nan)
                for i, (start, share) in enumerate(zip(starts, shares)):
                    if share == 1.0:
                        bits[i] = full
                    elif not hole[i]:
                        tx, a = line_reading(recorded, n, int(start))
                        key = (tuple(tx), a.tobytes())
                        if key not in cache:
                            cache[key] = info_bits(tx, a, np.arange(n), kern, VAR_NOISE)
                        bits[i] = cache[key]
                for name, keeps in TREATMENTS:
                    kept = kept_by(keeps, shares, hole)
                    partial = int((kept & (shares < 1.0) & (shares > 0.0)).sum())
                    empty = int((kept & (shares == 0.0)).sum())
                    print(f"     {kind:>7} {ell:5g} {n:11d} | {name:>22} {int(kept.sum()):8d} {partial:8d} {empty:15d} "
                          f"{100 * bits[kept].mean() / full:9.1f}")


# ------------------------------------------------------------------------------------------------
# Part 4. One case of part 3 with the KSG estimator of the library.
# ------------------------------------------------------------------------------------------------

def smooth_signal(n_samples, ell, rng):
    """White noise under a Gaussian filter. Its covariance at the distance d is exp(-d^2 / 2 ell^2)."""
    sigma = ell / np.sqrt(2.0)
    k = np.arange(-int(6 * sigma), int(6 * sigma) + 1)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    white = rng.standard_normal(n_samples + len(g) - 1)
    return np.convolve(white, g / np.sqrt((g ** 2).sum()), mode='valid')


def ksg_bits(a, b):
    import neural_mi as nmi
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.run(a, b, **KSG)
    return float(result.dataframe['mi_mean'].iloc[0])


def part_4(n_samples=30000, n=5, ell=10.0, recordings=5):
    recorded = long_pauses(n_samples)
    starts, shares, hole = windows_of(recorded, n, 300)
    exact = complete_bits(n, kernel('smooth', ell))
    print(f"\nPart 4. The case of part 3 b) with the smooth signal and windows of {n} values, estimated with KSG")
    print(f"        on {recordings} simulated recordings. The exact value of a complete window is {exact:.3f} bits.")
    print(f"  {'treatment':>22} {'windows':>8} | {'KSG, bits':>10} {'lowest':>7} {'highest':>8} | {'in % of the complete':>21}")
    print(f"  {'':>22} {'':>8} | {'mean':>10} {'':>7} {'':>8} | {'recording':>21}")
    idx = np.arange(n_samples)
    values = {name: [] for name in ('the complete recording',) + tuple(t[0] for t in TREATMENTS)}
    for seed in range(recordings):
        rng = np.random.default_rng(seed)
        z = smooth_signal(n_samples, ell, rng)
        x = z + np.sqrt(VAR_NOISE) * rng.standard_normal(n_samples)
        y = z + np.sqrt(VAR_NOISE) * rng.standard_normal(n_samples)
        line = np.interp(idx, idx[recorded], x[recorded])
        rows = len(starts)
        wx, wline, wy = (v[:rows * n].reshape(rows, n).astype(np.float32) for v in (x, line, y))
        values['the complete recording'].append(ksg_bits(wx, wy))
        for name, keeps in TREATMENTS:
            kept = kept_by(keeps, shares, hole)
            values[name].append(ksg_bits(wline[kept], wy[kept]))
    reference = float(np.mean(values['the complete recording']))
    counts = {'the complete recording': len(starts)}
    counts.update({name: int(kept_by(keeps, shares, hole).sum()) for name, keeps in TREATMENTS})
    for name, v in values.items():
        print(f"  {name:>22} {counts[name]:8d} | {np.mean(v):10.3f} {np.min(v):7.3f} {np.max(v):8.3f} | "
              f"{100 * np.mean(v) / reference:21.1f}")


if __name__ == '__main__':
    part_1()
    part_2()
    part_3()
    part_4()
