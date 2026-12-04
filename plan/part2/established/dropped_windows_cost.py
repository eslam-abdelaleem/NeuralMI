"""What a drop of windows costs: the estimate from a part of the windows of a recording.

The owner decided on 4 Dec 2026 that a window contains recorded samples only by default. A window
with a missing sample is then dropped. The owner asked for a message when a big drop leaves few
samples, and was not sure how a big drop is judged. This script measures what a drop costs, so
that the threshold of the message has a reason.

When samples are missing by chance, the windows that are dropped for them are dropped by chance.
The windows that are left are then a fair sample of the recording, and a smaller one. The script
therefore keeps a share of the complete windows of a recording, drawn by chance, and compares the
estimate with the estimate from all windows.

    part 1  KSG on windows of 5 values. `spread` is the standard deviation over the recordings.
    part 2  a trained network with the default settings and 40 epochs, on windows of 50 values,
            for two noise variances
    part 3  how many windows are complete when each sample is missing with the probability p

The recordings are the smooth signal of `reading_rules_exact.py` with white noise on each stream
(`smooth_pair` of `reading_rules_library.py`), so the formula of that script gives the exact value.

Run `python plan/part2/established/dropped_windows_cost.py` (about 2 minutes).

Result on 4 Dec 2026 (the package at commit 00b31ba):

Part 1. KSG, windows of 5 values, noise variance 1. The formula gives 0.850 bits.
        5 recordings of 6000 windows. Each row keeps a share of the windows, drawn by chance.
     share kept  windows |  estimate  spread |  in % of all windows
          100 %     6000 |     0.817   0.018 |                  100
           80 %     4800 |     0.816   0.018 |                  100
           50 %     3000 |     0.787   0.019 |                   96
           20 %     1200 |     0.783   0.010 |                   96
           10 %      600 |     0.750   0.048 |                   92
            5 %      300 |     0.703   0.033 |                   86

Part 2. A trained network, windows of 50 values. One recording of 6000 windows for each noise
        variance. Each row keeps a share of the windows, drawn by chance 5 times.
  Noise variance 1. The formula gives 5.380 bits.
     share kept  windows |  estimate  lowest  highest |  in % of all windows
          100 %     6000 |     5.246                  |                  100
           80 %     4800 |     5.004   4.848    5.079 |                   95
           50 %     3000 |     4.847   4.740    5.010 |                   92
           20 %     1200 |     4.772   4.329    5.087 |                   91
           10 %      600 |     4.287   4.091    4.469 |                   82
            5 %      300 |     2.727   2.536    2.905 |                   52
  Noise variance 4. The formula gives 2.249 bits.
     share kept  windows |  estimate  lowest  highest |  in % of all windows
          100 %     6000 |     2.357                  |                  100
           80 %     4800 |     2.346   2.311    2.388 |                  100
           50 %     3000 |     2.242   2.144    2.394 |                   95
           20 %     1200 |     2.177   2.045    2.287 |                   92
           10 %      600 |     2.273   2.093    2.407 |                   96
            5 %      300 |     1.836   1.738    1.986 |                   78

Part 3. The share of the windows without a missing sample, when each sample is missing by chance
        with the probability p. A window of n values is complete with the probability (1 - p)^n.
           p |     n = 5    n = 15    n = 50   n = 200  n = 1000 | fewer than half of the windows are left for
        0.1% |     99.5%     98.5%     95.1%     81.9%     36.8% | n above 692
        1.0% |     95.1%     86.0%     60.5%     13.4%      0.0% | n above 68
        5.0% |     77.4%     46.3%      7.7%      0.0%      0.0% | n above 13
       20.0% |     32.8%      3.5%      0.0%      0.0%      0.0% | n above 3

What the numbers say.

1. The cost of a drop is the cost of a smaller sample. Half of the windows cost 4 to 8 % of the
   estimate in the three tests, and a fifth of the windows cost 4 to 9 %.
2. The cost rises fast once few windows are left for the problem. 600 windows cost 4 to 18 %, and
   300 windows cost 14 to 48 %. The loss is largest for the windows of 50 values with the noise
   variance 1, the problem with the most information in a window.
3. A share alone does not say what a drop costs. A tenth of these 6000 windows is 600 windows, and
   a tenth of 60000 windows is as many as this recording has in all. The number of windows that
   are left says more. The library has a threshold for it today: it warns below 200 rows
   (`small_sample` of `nmi.Training`, after the renaming `warn_rows_below` of `nmi.Evaluation`).
4. A share says another thing: how much of the recording the estimate does not use. The library
   has a threshold for that today as well. It warns when fewer than half of the windows are kept
   (`report_retention`, data/handler.py, with the number 0.5 written in the code).
5. Single missing samples cross that second threshold fast when the windows are long (part 3).
   With 1 % of the samples missing, fewer than half of the windows are complete for windows of
   69 values or more. With 5 % missing this is true for windows of 14 values or more.
6. The test has limits. The five shares of one size differ among themselves, by 5 to 11 points
   at half of the windows, so a cost of 4 to 8 % is at the edge of what the test resolves. The
   windows of the test do not overlap and are dropped by chance. No number of the tables gives
   a reason for the threshold of a half.

The suggestion that follows from these numbers is in `plan/part2/README.md`, in the section "A
window contains recorded samples only".
"""
import sys

import numpy as np
import torch

import neural_mi as nmi
from reading_rules_exact import kernel, window_mi
from reading_rules_library import KSG, estimate, quiet, smooth_pair, windows_of

SHARES = (0.8, 0.5, 0.2, 0.1, 0.05)
TRAINED = dict(seed=0, verbose=False, show_progress=False, training=nmi.Training(n_epochs=40))


def windows_of_a_recording(slots, step, windows, var_noise, rng):
    """Complete windows of X and Y, two recordings of one smooth signal with white noise."""
    n = step * windows
    t = np.arange(n, dtype=float)
    x, y = smooth_pair(n, var_noise, rng)
    bundle, _ = windows_of({'x': (x, t), 'y': (y, t)}, slots, step)
    return bundle.stream('x').data, bundle.stream('y').data


def a_share(wx, wy, share, rng):
    keep = torch.as_tensor(np.sort(rng.choice(len(wx), size=int(round(share * len(wx))), replace=False)))
    return wx[keep], wy[keep]


def part_1(slots=5, step=40, windows=6000, recordings=5):
    exact = window_mi('ideal', slots, 0.0, kernel('smooth', 10.0), 1.0)
    print(f"Part 1. KSG, windows of {slots} values, noise variance 1. The formula gives {exact:.3f} bits.")
    print(f"        {recordings} recordings of {windows} windows. Each row keeps a share of the windows, drawn by chance.")
    print(f"     {'share kept':>10} {'windows':>8} | {'estimate':>9} {'spread':>7} | {'in % of all windows':>20}")
    rng, pick = np.random.default_rng(100), np.random.default_rng(101)
    data = [windows_of_a_recording(slots, step, windows, 1.0, rng) for _ in range(recordings)]
    full = np.array([estimate(quiet(nmi.run, wx, wy, **KSG)) for wx, wy in data])
    print(f"     {'100 %':>10} {windows:8d} | {full.mean():9.3f} {full.std(ddof=1):7.3f} | {100.0:20.0f}")
    for share in SHARES:
        v = np.array([estimate(quiet(nmi.run, *a_share(wx, wy, share, pick), **KSG)) for wx, wy in data])
        print(f"     {f'{100 * share:.0f} %':>10} {int(round(share * windows)):8d} | {v.mean():9.3f} {v.std(ddof=1):7.3f} | "
              f"{100 * v.mean() / full.mean():20.0f}")


def part_2(slots=50, step=60, windows=6000, subsets=5):
    print(f"\nPart 2. A trained network, windows of {slots} values. One recording of {windows} windows for each noise")
    print(f"        variance. Each row keeps a share of the windows, drawn by chance {subsets} times.")
    for var_noise in (1.0, 4.0):
        exact = window_mi('ideal', slots, 0.0, kernel('smooth', 10.0), var_noise)
        wx, wy = windows_of_a_recording(slots, step, windows, var_noise, np.random.default_rng(200))
        full = estimate(quiet(nmi.run, wx, wy, **TRAINED))
        print(f"  Noise variance {var_noise:g}. The formula gives {exact:.3f} bits.")
        print(f"     {'share kept':>10} {'windows':>8} | {'estimate':>9} {'lowest':>7} {'highest':>8} | {'in % of all windows':>20}")
        print(f"     {'100 %':>10} {windows:8d} | {full:9.3f} {'':>7} {'':>8} | {100.0:20.0f}")
        pick = np.random.default_rng(300)
        for share in SHARES:
            v = np.array([estimate(quiet(nmi.run, *a_share(wx, wy, share, pick), **TRAINED)) for _ in range(subsets)])
            print(f"     {f'{100 * share:.0f} %':>10} {int(round(share * windows)):8d} | {v.mean():9.3f} {v.min():7.3f} {v.max():8.3f} | "
                  f"{100 * v.mean() / full:20.0f}", flush=True)


def part_3():
    print("\nPart 3. The share of the windows without a missing sample, when each sample is missing by chance")
    print("        with the probability p. A window of n values is complete with the probability (1 - p)^n.")
    sizes = (5, 15, 50, 200, 1000)
    print(f"     {'p':>7} | " + " ".join(f"{'n = ' + str(n):>9}" for n in sizes) + " | fewer than half of the windows are left for")
    for p in (0.001, 0.01, 0.05, 0.2):
        print(f"     {p:>7.1%} | " + " ".join(f"{100 * (1 - p) ** n:8.1f}%" for n in sizes)
              + f" | n above {int(np.log(0.5) / np.log(1 - p))}")


if __name__ == '__main__':
    part_1()
    part_2()
    part_3()
