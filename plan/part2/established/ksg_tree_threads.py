"""The neighbour search of KSG: k-d trees on the threads of the process against the search over all pairs.

`neural_mi/estimators/ksg.py` searches the neighbours with k-d trees up to `KD_TREE_MAX_DIM = 20` joint
dimensions and compares every pair of rows above that. The comment of the constant said that the search over all
pairs is faster above 20 dimensions. The trees ran on one thread, and the search over all pairs runs on the threads
of torch. The owner measured on 9 Dec 2026 that trees on all cores were faster than the search over all pairs in two
cases. This script times the three searches on three kinds of data, so that the limit has a reason.

    tree 1   the k-d trees of scipy on one thread
    tree     the k-d trees on torch.get_num_threads() threads, the share of the cores of the process
    pairs    the search over all pairs, with torch.cdist on the same threads

The data have `n` rows and `d` joint dimensions, half for X and half for Y.

    noise    independent Gaussian noise, exclusion_window=0
    shared   X and Y each read the same Gaussian signal with noise of the same variance, exclusion_window=0
    windows  windows of d/2 samples, one row per sample, of a smooth signal and of a noisy copy of it,
             exclusion_window='auto'

Each time is the best of two runs of `ksg_mi` on the same rows, or one run when the first took more than 5 s. The
script also prints the largest difference between the estimates of the three searches.

Run `python plan/part2/established/ksg_tree_threads.py` for parts 1 and 2 (about 15 minutes) and
`python plan/part2/established/ksg_tree_threads.py 3` for part 3 (about 10 minutes) and
`python plan/part2/established/ksg_tree_threads.py 4` for part 4 (about 5 minutes). A search is forced through
`_Forced`, which patches the rule of the library (`_trees_answer`) and the threads of the trees.

Result on 9 Dec 2026 (the package at commit 8402664, with the threads of the trees). The times are in seconds.

Part 1. torch.get_num_threads() = 6
data          n    d |   tree 1    tree   pairs | pairs/tree |     diff
noise      1000   10 |     0.02    0.01    0.01 |       1.55 |  0.0e+00
noise      1000   20 |     0.04    0.01    0.01 |       1.01 |  0.0e+00
noise      1000   30 |     0.06    0.02    0.02 |       0.89 |  0.0e+00
noise      1000   50 |     0.09    0.03    0.02 |       0.83 |  0.0e+00
noise      1000  100 |     0.14    0.05    0.04 |       0.80 |  0.0e+00
noise      2000   10 |     0.06    0.02    0.04 |       2.10 |  0.0e+00
noise      2000   20 |     0.15    0.04    0.04 |       0.94 |  0.0e+00
noise      2000   30 |     0.22    0.06    0.05 |       0.87 |  0.0e+00
noise      2000   50 |     0.32    0.08    0.06 |       0.80 |  0.0e+00
noise      2000  100 |     0.52    0.13    0.10 |       0.77 |  0.0e+00
noise      5000   10 |     0.26    0.06    0.11 |       1.77 |  0.0e+00
noise      5000   20 |     0.99    0.21    0.17 |       0.83 |  0.0e+00
noise      5000   30 |     1.44    0.30    0.17 |       0.56 |  0.0e+00
noise      5000   50 |     2.15    0.45    0.24 |       0.53 |  0.0e+00
noise      5000  100 |     3.44    0.72    0.40 |       0.55 |  0.0e+00
shared     1000   10 |     0.02    0.01    0.01 |       1.60 |  0.0e+00
shared     1000   20 |     0.04    0.01    0.01 |       1.15 |  0.0e+00
shared     1000   30 |     0.06    0.02    0.02 |       0.96 |  0.0e+00
shared     1000   50 |     0.09    0.03    0.02 |       0.88 |  0.0e+00
shared     1000  100 |     0.14    0.04    0.04 |       0.84 |  0.0e+00
shared     2000   10 |     0.06    0.02    0.04 |       1.93 |  0.0e+00
shared     2000   20 |     0.15    0.04    0.04 |       0.99 |  0.0e+00
shared     2000   30 |     0.21    0.05    0.05 |       0.83 |  0.0e+00
shared     2000   50 |     0.30    0.08    0.06 |       0.76 |  0.0e+00
shared     2000  100 |     0.48    0.13    0.10 |       0.74 |  0.0e+00
shared     5000   10 |     0.23    0.06    0.11 |       2.04 |  0.0e+00
shared     5000   20 |     0.87    0.19    0.14 |       0.73 |  0.0e+00
shared     5000   30 |     1.40    0.32    0.17 |       0.55 |  0.0e+00
shared     5000   50 |     2.06    0.44    0.21 |       0.48 |  0.0e+00
shared     5000  100 |     3.51    0.76    0.41 |       0.54 |  0.0e+00
windows    1000   10 |     0.02    0.01    0.01 |       1.44 |  0.0e+00
windows    1000   20 |     0.03    0.01    0.01 |       1.00 |  0.0e+00
windows    1000   30 |     0.05    0.02    0.02 |       0.95 |  0.0e+00
windows    1000   50 |     0.08    0.03    0.02 |       0.78 |  0.0e+00
windows    1000  100 |     0.14    0.04    0.04 |       0.91 |  0.0e+00
windows    2000   10 |     0.05    0.02    0.03 |       1.70 |  0.0e+00
windows    2000   20 |     0.11    0.04    0.05 |       1.28 |  0.0e+00
windows    2000   30 |     0.20    0.05    0.05 |       0.94 |  0.0e+00
windows    2000   50 |     0.26    0.07    0.06 |       0.81 |  0.0e+00
windows    2000  100 |     0.56    0.13    0.10 |       0.80 |  0.0e+00
windows    5000   10 |     0.20    0.06    0.11 |       2.02 |  0.0e+00
windows    5000   20 |     0.62    0.14    0.15 |       1.10 |  0.0e+00
windows    5000   30 |     0.85    0.22    0.16 |       0.76 |  0.0e+00
windows    5000   50 |     1.67    0.38    0.24 |       0.64 |  0.0e+00
windows    5000  100 |     3.79    0.75    0.41 |       0.55 |  0.0e+00

Part 2. noise, 2000 rows. Threads 6 (torch) and 12 (os.cpu_count()).
form       d |    tree   tree  pairs  pairs
             |       6     12      6     12
mi       100 |    0.12   0.10   0.09   0.09
mi       300 |    0.29   0.25   0.24   0.24
mi      1000 |    0.89   0.80   0.81   0.76
cmi       30 |    0.07   0.06   0.06   0.06
cmi       99 |    0.16   0.13   0.10   0.12

On 5000 rows the trees on 6 threads take 4 to 5 times less time than on one thread. At 10 joint dimensions the
trees are faster than the search over all pairs. At 20 dimensions the two are about as fast (pairs/tree between
0.73 and 1.28). From 30 dimensions on the search over all pairs is faster, with and without an exclusion window.
On 12 threads and up to 1000 dimensions the search over all pairs is as fast as the trees or faster, and so it is
for the conditional form. The limit `KD_TREE_MAX_DIM = 20` therefore stays. The three searches give the same
estimate in every row.

Part 3 is the case that the owner measured on 9 Dec 2026: dataset 0 of the sample sweep of the README (20 latent
dimensions, 4 bits, seed 0), 4000 rows and k = 5. The owner timed the calls of the KSG of IDTxl, a k-d tree of
SciPy on 12 threads, on the raw rows of 5000 channels per side (6.0 s), against the search over all pairs of the
library on 6 threads (30.4 s). Here both searches run on rows that ksg_mi has prepared, at several widths of each
side, and only the neighbour search is timed. The run of 9 Dec 2026 at commit 0bbb3db gave, in seconds:

Part 3. Dataset 0 of the sample sweep, 4000 rows, k = 5. Threads 6 (torch) and 12.
 width      d |    tree   tree  pairs  pairs |  same
              |       6     12      6     12 |
    50    100 |    0.54   0.35   0.59   0.51 |  True
   250    500 |    2.33   1.38   1.77   1.39 |  True
   500   1000 |    4.24   2.67   3.08   2.36 |  True
  1000   2000 |    6.26   5.01   5.56   3.88 |  True
  2500   5000 |   25.46  18.22  26.09  14.46 |  True
  5000  10000 |   30.52  12.20  40.76  28.24 |  True

On the 6 threads of torch the two searches take about the same time up to 5000 joint dimensions. At 10000 the
trees take 25% less time. Most of the gap that the owner measured comes from the threads. The trees on 12
threads take 2.5 times less time than on 6 at 10000 dimensions. The two searches give the same distances and
counts at every width.

Part 4 asks what a call in one process should do. It times the whole call of ksg_mi on the data of part 1, with
the trees on every core against the search over all pairs on the threads of torch. The run of 9 Dec 2026 at
commit 81906d2 gave, in seconds:

Part 4. Trees on 12 threads against all pairs on 6 threads (torch).
data          n    d |     tree   pairs | pairs/tree
noise      1000   10 |     0.01    0.02 |       2.10
noise      1000   20 |     0.02    0.02 |       1.45
noise      1000   30 |     0.02    0.03 |       1.24
noise      1000   50 |     0.04    0.03 |       0.97
noise      1000  100 |     0.05    0.05 |       0.96
noise      2000   10 |     0.02    0.04 |       2.39
noise      2000   20 |     0.04    0.05 |       1.24
noise      2000   30 |     0.05    0.06 |       1.11
noise      2000   50 |     0.08    0.08 |       1.00
noise      2000  100 |     0.13    0.13 |       1.04
noise      5000   10 |     0.06    0.14 |       2.49
noise      5000   20 |     0.17    0.18 |       1.06
noise      5000   30 |     0.24    0.22 |       0.90
noise      5000   50 |     0.38    0.30 |       0.79
noise      5000  100 |     0.66    0.56 |       0.84
shared     1000   10 |     0.01    0.02 |       1.86
shared     1000   20 |     0.02    0.02 |       1.26
shared     1000   30 |     0.02    0.03 |       1.13
shared     1000   50 |     0.03    0.03 |       1.07
shared     1000  100 |     0.05    0.05 |       1.04
shared     2000   10 |     0.02    0.05 |       2.38
shared     2000   20 |     0.05    0.07 |       1.32
shared     2000   30 |     0.08    0.09 |       1.07
shared     2000   50 |     0.08    0.11 |       1.31
shared     2000  100 |     0.18    0.19 |       1.01
shared     5000   10 |     0.07    0.18 |       2.51
shared     5000   20 |     0.18    0.22 |       1.21
shared     5000   30 |     0.29    0.26 |       0.90
shared     5000   50 |     0.48    0.33 |       0.69
shared     5000  100 |     0.78    0.53 |       0.69
windows    1000   10 |     0.01    0.02 |       1.71
windows    1000   20 |     0.02    0.03 |       1.48
windows    1000   30 |     0.03    0.03 |       1.02
windows    1000   50 |     0.04    0.04 |       1.04
windows    1000  100 |     0.05    0.06 |       1.07
windows    2000   10 |     0.03    0.06 |       2.22
windows    2000   20 |     0.04    0.06 |       1.48
windows    2000   30 |     0.06    0.08 |       1.23
windows    2000   50 |     0.08    0.10 |       1.18
windows    2000  100 |     0.14    0.15 |       1.01
windows    5000   10 |     0.07    0.17 |       2.39
windows    5000   20 |     0.15    0.20 |       1.32
windows    5000   30 |     0.24    0.23 |       0.96
windows    5000   50 |     0.41    0.33 |       0.80
windows    5000  100 |     0.79    0.57 |       0.73

The trees on every core take less time up to 20 dimensions, about as long at 30, and up to 1.45 times as long
at 50 and 100 dimensions with 5000 rows (at most 0.25 s more). In part 3 they took less time at every width from
100 to 10000 dimensions, and 3.3 times less at 10000. The owner chose on 9 Dec 2026 that a call in one process
runs the trees on every core. The library therefore lets the trees answer every search in a process that is no
worker (`ksg._trees_answer`). A worker keeps the limit of 20 dimensions, because there both searches share the
worker's cores (part 3, the columns of 6 threads).
"""
import os
import time

import numpy as np
import torch

from neural_mi.estimators import ksg

THREADS = torch.get_num_threads()


def _noise(n, d, rng):
    return rng.standard_normal((n, d // 2)), rng.standard_normal((n, d // 2)), 0


def _shared(n, d, rng):
    signal = rng.standard_normal((n, d // 2))
    return signal + rng.standard_normal((n, d // 2)), signal + rng.standard_normal((n, d // 2)), 0


def _windows(n, d, rng):
    width = d // 2
    raw = rng.standard_normal(n + width + 19)
    smooth = np.convolve(raw, np.ones(20) / np.sqrt(20), mode='valid')
    copy = smooth + rng.standard_normal(len(smooth))
    rows = np.lib.stride_tricks.sliding_window_view
    return rows(smooth, width)[:n], rows(copy, width)[:n], 'auto'


DATA = {'noise': _noise, 'shared': _shared, 'windows': _windows}


class _Forced:
    """The search `search` on `threads` threads, whatever the rule of the library would choose: the trees get
    `threads` workers and torch gets `threads` threads."""

    def __init__(self, search, threads):
        self.search, self.threads = search, threads

    def __enter__(self):
        self.saved = torch.get_num_threads(), ksg._trees_answer, ksg.process_threads
        torch.set_num_threads(self.threads)
        ksg._trees_answer = lambda n_dims: self.search == 'tree'
        ksg.process_threads = lambda: self.threads

    def __exit__(self, *_):
        torch.set_num_threads(self.saved[0])
        ksg._trees_answer, ksg.process_threads = self.saved[1:]


def _run(search, threads, x, y, exclude, z=None):
    """ksg_mi, or ksg_cmi given `z`, with the search `search` on `threads` threads, and the seconds it took."""
    with _Forced(search, threads):
        start = time.perf_counter()
        value = (ksg.ksg_mi(x, y, exclusion_window=exclude) if z is None
                 else ksg.ksg_cmi(x, y, z, exclusion_window=exclude))
        return value, time.perf_counter() - start


def _best(search, threads, x, y, exclude, z=None):
    value, seconds = _run(search, threads, x, y, exclude, z)
    if seconds < 5:
        seconds = min(seconds, _run(search, threads, x, y, exclude, z)[1])
    return value, seconds


def part1():
    print(f"Part 1. torch.get_num_threads() = {THREADS}")
    print(f"{'data':<9}{'n':>6}{'d':>5} | {'tree 1':>8}{'tree':>8}{'pairs':>8} | {'pairs/tree':>10} | {'diff':>8}")
    for name, make in DATA.items():
        for n in (1000, 2000, 5000):
            for d in (10, 20, 30, 50, 100):
                x, y, exclude = make(n, d, np.random.default_rng(0))
                one, t_one = _best('tree', 1, x, y, exclude)
                tree, t_tree = _best('tree', THREADS, x, y, exclude)
                pairs, t_pairs = _best('pairs', THREADS, x, y, exclude)
                diff = max(abs(one - tree), abs(tree - pairs))
                print(f"{name:<9}{n:>6}{d:>5} | {t_one:>8.2f}{t_tree:>8.2f}{t_pairs:>8.2f} | "
                      f"{t_pairs / t_tree:>10.2f} | {diff:>8.1e}", flush=True)


def _search(search, threads, spaces, k=5, exclude=0):
    """The neighbour search of ksg_mi alone, on prepared rows: the k-th distances and the counts of X and Y, and
    the seconds it took."""
    with _Forced(search, threads):
        start = time.perf_counter()
        out = ksg._neighbours(spaces, [[0], [1]], k, exclude)
        return out, time.perf_counter() - start


def part3():
    """The case of the owner: dataset 0 of the sample sweep of the README (20 latent dimensions, 4 bits, seed 0),
    4000 rows and k = 5, at several widths of each side. The rows are prepared once, as ksg_mi prepares them, and
    only the neighbour search is timed."""
    import neural_mi as nmi
    every = os.cpu_count()
    print(f"Part 3. Dataset 0 of the sample sweep, 4000 rows, k = 5. Threads {THREADS} (torch) and {every}.")
    print(f"{'width':>6}{'d':>7} | {'tree':>7}{'tree':>7}{'pairs':>7}{'pairs':>7} | {'same':>5}")
    print(f"{'':>6}{'':>7} | {THREADS:>7}{every:>7}{THREADS:>7}{every:>7} |")
    for width in (50, 250, 500, 1000, 2500, 5000):
        x, y, _ = nmi.generators.generate_nonlinear_from_latent(n_samples=4000, latent_dim=20, observed_dim=width,
                                                             mi=4.0, seed=0)
        rng = np.random.default_rng(0)
        spaces = [ksg.prepare(a, True, rng) for a in (x, y)]
        runs = [_search(search, threads, spaces) for search, threads in
                (('tree', THREADS), ('tree', every), ('pairs', THREADS), ('pairs', every))]
        (eps_t, counts_t), (eps_p, counts_p) = runs[0][0], runs[2][0]
        same = np.allclose(eps_t, eps_p) and all(np.array_equal(a, b) for a, b in zip(counts_t, counts_p))
        print(f"{width:>6}{2 * width:>7} | " + ''.join(f"{t:>7.2f}" for _, t in runs) + f" | {str(same):>5}", flush=True)


def part4():
    """A call in one process: the trees on every core (os.cpu_count()) against the search over all pairs on the
    threads of torch, on the data of part 1. Each time is the whole call of ksg_mi, as in part 1."""
    every = os.cpu_count()
    print(f"Part 4. Trees on {every} threads against all pairs on {THREADS} threads (torch).")
    print(f"{'data':<9}{'n':>6}{'d':>5} | {'tree':>8}{'pairs':>8} | {'pairs/tree':>10}")
    for name, make in DATA.items():
        for n in (1000, 2000, 5000):
            for d in (10, 20, 30, 50, 100):
                x, y, exclude = make(n, d, np.random.default_rng(0))
                tree, t_tree = _best('tree', every, x, y, exclude)
                pairs, t_pairs = _best('pairs', THREADS, x, y, exclude)
                assert tree == pairs, (name, n, d, tree, pairs)
                print(f"{name:<9}{n:>6}{d:>5} | {t_tree:>8.2f}{t_pairs:>8.2f} | {t_pairs / t_tree:>10.2f}", flush=True)


def part2():
    """Independent noise of 2000 rows at more dimensions, on the threads of torch and on every core, and the
    conditional form with three spaces of d/3 dimensions."""
    every = os.cpu_count()
    print(f"Part 2. noise, 2000 rows. Threads {THREADS} (torch) and {every} (os.cpu_count()).")
    print(f"{'form':<6}{'d':>6} | {'tree':>7}{'tree':>7}{'pairs':>7}{'pairs':>7}")
    print(f"{'':<6}{'':>6} | {THREADS:>7}{every:>7}{THREADS:>7}{every:>7}")
    for form, d in (('mi', 100), ('mi', 300), ('mi', 1000), ('cmi', 30), ('cmi', 99)):
        rng = np.random.default_rng(0)
        if form == 'mi':
            x, y, exclude = _noise(2000, d, rng)
            z = None
        else:
            x, y, z = (rng.standard_normal((2000, d // 3)) for _ in range(3))
            exclude = 0
        times = [_best(search, threads, x, y, exclude, z)[1]
                 for search, threads in (('tree', THREADS), ('tree', every), ('pairs', THREADS), ('pairs', every))]
        print(f"{form:<6}{d:>6} | " + ''.join(f"{t:>7.2f}" for t in times), flush=True)


if __name__ == '__main__':
    import sys
    parts = sys.argv[1:] or ['1', '2']
    for part in parts:
        {'1': part1, '2': part2, '3': part3, '4': part4}[part]()
