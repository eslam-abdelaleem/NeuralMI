"""R83: where the blocked split places its held-out blocks. The script draws 20000 splits for each case, with the
seeds 0 to 19999.

Part 1 counts in how many splits a row is held out. It prints the share of the first rows, of the last rows and of a
row in the middle. Part 2 counts the separate stretches that the held-out rows form. A call asks for n_test_blocks
stretches.

The output on commit 3313962 (25 Dec 2026):

Part 1
n=100 train_fraction=0.9 n_test_blocks=5 | 10 held-out rows in 5 blocks of 2 rows | expected share of a row 10.00%
   first rows  0..4 :  5.50% 11.02% 10.54% 10.47% 10.51%
   last rows   95..99:  9.95%  9.99% 10.79%  5.66%  0.00%
   middle row  50  :  9.86% | lowest share of a row:  0.00% at row 99 | highest: 11.02%
n=103 train_fraction=0.9 n_test_blocks=5 | 11 held-out rows in 5 blocks of 2 rows, 1 of them one row longer | expected share of a row 10.68%
   first rows  0..4 :  5.33% 10.69% 11.14% 11.22% 11.21%
   last rows   98..102: 10.84% 11.12% 11.51%  6.45%  1.01%
   middle row  51  : 10.88% | lowest share of a row:  1.01% at row 102 | highest: 11.51%
n=1000 train_fraction=0.9 n_test_blocks=5 | 100 held-out rows in 5 blocks of 20 rows | expected share of a row 10.00%
   first rows  0..4 :  0.57%  1.13%  1.69%  2.10%  2.69%
   last rows   995..999:  2.15%  1.54%  1.02%  0.55%  0.00%
   middle row  500  : 10.16% | lowest share of a row:  0.00% at row 999 | highest: 10.81%
n=1000 train_fraction=0.9 n_test_blocks=1 | 100 held-out rows in 1 blocks of 100 rows | expected share of a row 10.00%
   first rows  0..4 :  0.07%  0.18%  0.29%  0.42%  0.55%
   last rows   995..999:  0.47%  0.33%  0.24%  0.10%  0.00%
   middle row  500  : 11.37% | lowest share of a row:  0.00% at row 999 | highest: 11.62%
n=1000 train_fraction=0.8 n_test_blocks=5 | 200 held-out rows in 5 blocks of 40 rows | expected share of a row 20.00%
   first rows  0..4 :  0.66%  1.25%  1.87%  2.40%  3.01%
   last rows   995..999:  2.35%  1.70%  1.10%  0.54%  0.00%
   middle row  500  : 20.71% | lowest share of a row:  0.00% at row 999 | highest: 23.12%
n=997 train_fraction=0.9 n_test_blocks=5 | 100 held-out rows in 5 blocks of 20 rows | expected share of a row 10.03%
   first rows  0..4 :  0.57%  1.13%  1.69%  2.10%  2.70%
   last rows   992..996:  2.06%  1.48%  0.95%  0.49%  0.00%
   middle row  498  : 10.21% | lowest share of a row:  0.00% at row 996 | highest: 10.85%

Part 2
n=100 train_fraction=0.9 n_test_blocks=5 | 10 held-out rows, 5 blocks of 2 rows, 0 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
n=103 train_fraction=0.9 n_test_blocks=5 | 11 held-out rows, 5 blocks of 2 rows, 1 one row longer | splits with fewer than 5 stretches: 879 of 20000 (4.4%)
n=104 train_fraction=0.9 n_test_blocks=5 | 11 held-out rows, 5 blocks of 2 rows, 1 one row longer | splits with fewer than 5 stretches: 840 of 20000 (4.2%)
n=1000 train_fraction=0.9 n_test_blocks=5 | 100 held-out rows, 5 blocks of 20 rows, 0 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
n=1003 train_fraction=0.9 n_test_blocks=5 | 101 held-out rows, 5 blocks of 20 rows, 1 one row longer | splits with fewer than 5 stretches: 101 of 20000 (0.5%)
n=1007 train_fraction=0.9 n_test_blocks=5 | 101 held-out rows, 5 blocks of 20 rows, 1 one row longer | splits with fewer than 5 stretches: 99 of 20000 (0.5%)
n=57 train_fraction=0.9 n_test_blocks=5 | 6 held-out rows, 5 blocks of 1 rows, 1 one row longer | splits with fewer than 5 stretches: 1551 of 20000 (7.8%)

The output after the step F-100 (27 Dec 2026):

Part 1
n=100 train_fraction=0.9 n_test_blocks=5 | 10 held-out rows in 5 blocks of 2 rows | expected share of a row 10.00%
   first rows  0..4 :  5.46% 10.91% 10.39% 10.35% 10.50%
   last rows   95..99: 10.18% 10.05% 10.05% 10.82%  5.76%
   middle row  50  :  9.97% | lowest share of a row:  5.46% at row 0 | highest: 10.91%
n=103 train_fraction=0.9 n_test_blocks=5 | 11 held-out rows in 5 blocks of 2 rows, 1 of them one row longer | expected share of a row 10.68%
   first rows  0..4 :  5.33% 10.69% 11.14% 11.19% 11.12%
   last rows   98..102: 10.79% 10.84% 11.06% 10.60%  5.45%
   middle row  51  : 10.71% | lowest share of a row:  5.33% at row 0 | highest: 11.36%
n=1000 train_fraction=0.9 n_test_blocks=5 | 100 held-out rows in 5 blocks of 20 rows | expected share of a row 10.00%
   first rows  0..4 :  0.57%  1.12%  1.69%  2.10%  2.69%
   last rows   995..999:  2.61%  2.09%  1.49%  0.99%  0.48%
   middle row  500  : 10.15% | lowest share of a row:  0.48% at row 999 | highest: 10.80%
n=1000 train_fraction=0.9 n_test_blocks=1 | 100 held-out rows in 1 blocks of 100 rows | expected share of a row 10.00%
   first rows  0..4 :  0.07%  0.18%  0.29%  0.41%  0.55%
   last rows   995..999:  0.57%  0.47%  0.33%  0.24%  0.10%
   middle row  500  : 11.31% | lowest share of a row:  0.07% at row 0 | highest: 11.60%
n=1000 train_fraction=0.8 n_test_blocks=5 | 200 held-out rows in 5 blocks of 40 rows | expected share of a row 20.00%
   first rows  0..4 :  0.66%  1.25%  1.87%  2.40%  3.01%
   last rows   995..999:  2.97%  2.31%  1.69%  1.12%  0.54%
   middle row  500  : 20.73% | lowest share of a row:  0.54% at row 999 | highest: 23.11%
n=997 train_fraction=0.9 n_test_blocks=5 | 100 held-out rows in 5 blocks of 20 rows | expected share of a row 10.03%
   first rows  0..4 :  0.57%  1.13%  1.69%  2.10%  2.70%
   last rows   992..996:  2.63%  2.10%  1.51%  1.01%  0.50%
   middle row  498  : 10.22% | lowest share of a row:  0.50% at row 996 | highest: 10.84%

Part 2
n=100 train_fraction=0.9 n_test_blocks=5 | 10 held-out rows, 5 blocks of 2 rows, 0 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
n=103 train_fraction=0.9 n_test_blocks=5 | 11 held-out rows, 5 blocks of 2 rows, 1 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
n=104 train_fraction=0.9 n_test_blocks=5 | 11 held-out rows, 5 blocks of 2 rows, 1 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
n=1000 train_fraction=0.9 n_test_blocks=5 | 100 held-out rows, 5 blocks of 20 rows, 0 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
n=1003 train_fraction=0.9 n_test_blocks=5 | 101 held-out rows, 5 blocks of 20 rows, 1 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
n=1007 train_fraction=0.9 n_test_blocks=5 | 101 held-out rows, 5 blocks of 20 rows, 1 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
n=57 train_fraction=0.9 n_test_blocks=5 | 6 held-out rows, 5 blocks of 1 rows, 1 one row longer | splits with fewer than 5 stretches: 0 of 20000 (0.0%)
"""
import numpy as np
from neural_mi.training.split import create_blocked_split, block_layout

DRAWS = 20000


def profile(n, frac, k):
    counts = np.zeros(n, dtype=int)
    for seed in range(DRAWS):
        _, test = create_blocked_split(n, frac, k, np.random.default_rng(seed), 0.0)
        counts[np.asarray(test, dtype=int)] += 1
    n_test, k_used, block, _ = block_layout(n, frac, k, 0.0)
    return counts, n_test, k_used, block


print('Part 1')
for n, frac, k in [(100, 0.9, 5), (103, 0.9, 5), (1000, 0.9, 5), (1000, 0.9, 1), (1000, 0.8, 5), (997, 0.9, 5)]:
    counts, n_test, k_used, block = profile(n, frac, k)
    rem = n_test - k_used * block
    share = lambda c: f"{100 * c / DRAWS:5.2f}%"
    print(f"n={n} train_fraction={frac} n_test_blocks={k} | {n_test} held-out rows in {k_used} blocks of {block} rows"
          f"{f', {rem} of them one row longer' if rem else ''} | expected share of a row {100 * n_test / n:.2f}%")
    print("   first rows  0..4 :", ' '.join(share(c) for c in counts[:5]))
    print(f"   last rows   {n-5}..{n-1}:", ' '.join(share(c) for c in counts[-5:]))
    print(f"   middle row  {n//2}  :", share(counts[n // 2]), "| lowest share of a row:", share(counts.min()),
          "at row", int(counts.argmin()), "| highest:", share(counts.max()))


# Part 2. The separate stretches of the held-out rows.
print()
print('Part 2')
for n, frac, k in [(100, 0.9, 5), (103, 0.9, 5), (104, 0.9, 5), (1000, 0.9, 5), (1003, 0.9, 5), (1007, 0.9, 5), (57, 0.9, 5)]:
    n_test, k_used, block, _ = block_layout(n, frac, k, 0.0)
    rem = n_test - k_used * block
    fewer = 0
    for seed in range(DRAWS):
        _, test = create_blocked_split(n, frac, k, np.random.default_rng(seed), 0.0)
        test = np.sort(np.asarray(test, dtype=int))
        stretches = 1 + int((np.diff(test) > 1).sum())
        fewer += stretches < k_used
        assert len(np.unique(test)) == n_test and test.min() >= 0 and test.max() < n
    print(f"n={n} train_fraction={frac} n_test_blocks={k} | {n_test} held-out rows, {k_used} blocks of {block} rows, "
          f"{rem} one row longer | splits with fewer than {k_used} stretches: {fewer} of {DRAWS} ({100 * fewer / DRAWS:.1f}%)")
