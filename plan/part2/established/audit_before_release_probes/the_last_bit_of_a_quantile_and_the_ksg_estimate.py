"""The KSG estimate of a call and the last bit of the standard normal quantiles.

The test ``test_trains_in_any_order_get_the_null_of_the_sorted_trains`` of ``tests/test_permutation.py`` passed on the
Mac of the session and failed in four jobs of GitHub on Linux for the commit a483f36, in its case of spike times with
the block shuffle. The test calls ``nmi.mi`` on spike times with the KSG estimator and a fixed seed. It asserted that
every value of the null lies below the estimate. The jobs printed the null
``[0.050289980445914956, 0.0, 0.08110310260028793, 0.0]``. The Mac gives 0.049783238246797916 as the first of these
four values and the same three other values. This script measures on one machine why the numbers of such a call can
differ between two machines. The session ran the call on no machine with Linux.

With ``gaussianize=True``, the default, KSG replaces each column by the standard normal quantiles of its ranks
(``Copula`` of ``neural_mi/transforms.py``). Every column then holds the same quantiles, so the distance between two
rows in the max norm is the difference between two of these quantiles. The quantiles of the ranks r and n + 1 - r
of n rows are the same number with opposite signs in exact arithmetic, so two different pairs of rows can have the
same distance in exact arithmetic. KSG counts the rows that are strictly closer than a distance (``_count_within``
and ``_neighbours`` of ``neural_mi/estimators/ksg.py``). For two such distances the last bit of a quantile decides
whether a row is counted.

The script changes the last bit of some quantiles and prints what the call returns. Which quantiles change, and in
which direction, depends on the argument of the quantile function alone, as it would in another implementation of
that function. Section 1 gives the four cases of the test as this machine computes them. Section 2 lists what leaves
these numbers as they are. Section 3 changes the last bits. Section 4 counts the distances of a row that repeat.
Section 5 runs other kinds of data. Section 6 runs the assertions of the test before and after its repair under every
change of the last bits. Section 7 adds tie-breaking noise to the quantiles as well and prints what the estimates of
section 5 become. It shows one change of the estimator that would remove the dependence. The library does not make it.

Run it with ``python plan/part2/established/audit_before_release_probes/the_last_bit_of_a_quantile_and_the_ksg_estimate.py``.
It takes about one minute and a half.

The output on the Mac of the session:

Darwin arm64 | Python 3.13.18 | numpy 2.5.3 | scipy 1.18.1 | torch 2.15.0

1. The four cases of the test on this machine
  spike times, circular: estimate 0.08232161941138819, p 0.2
      null [0.0018497071869034642, 0.04639384948596914, 0.0, 0.07824442168065257]
      the estimate lies 0.0041 above the largest value of the null
  spike times, block: estimate 0.08232161941138819, p 0.2
      null [0.049783238246797916, 0.0, 0.08110310260028793, 0.0]
      the estimate lies 0.0012 above the largest value of the null
  binned spikes, circular: estimate 0.6764777967063387, p 0.2
      null [0.015699748802004324, 0.0, 0.026701608303760064, 0.08882106133209791]
      the estimate lies 0.5877 above the largest value of the null
  binned spikes, block: estimate 0.6764777967063387, p 0.2
      null [0.03632633397310605, 0.09677641789274417, 0.08792589201707804, 0.04738369572333385]
      the estimate lies 0.5797 above the largest value of the null

2. What leaves the numbers of the case of spike times with the block shuffle as they are
  the neighbour search by k-d trees: the same numbers
  the neighbour search by every pair compared on torch: the same numbers
  every pair compared on torch with 1 thread(s): the same numbers
  every pair compared on torch with 2 thread(s): the same numbers
  every pair compared on torch with 4 thread(s): the same numbers
  n_workers=1: the same numbers
  n_workers=2: the same numbers
  n_workers=4: the same numbers
  the last bits of the standardized values changed at random, 30 times: the same numbers 30 times
  with nmi.Estimator('ksg', gaussianize=False) the call reads no quantile: estimate 1.7425088667833695
      null [0.038383604135236664, 0.0, 0.0, 0.0]

3. The case of spike times with the block shuffle under 60 changes of the last bits of the quantiles
  unchanged: estimate 0.08232161941138819, p 0.2
      null [0.049783238246797916, 0.0, 0.08110310260028793, 0.0]
  about 2 of 3 quantiles changed: 55 different outcomes, 0 of 60 changes give the unchanged numbers
      estimate 0.079043 to 0.083733 | first value of the null 0.039331 to 0.050290 | third value 0.074942 to 0.084270
      a value of the null is at or above the estimate in 35 of 60 changes
  about 2 of 16 quantiles changed: 28 different outcomes, 13 of 60 changes give the unchanged numbers
      estimate 0.079537 to 0.083733 | first value of the null 0.045407 to 0.050290 | third value 0.078144 to 0.084270
      a value of the null is at or above the estimate in 16 of 60 changes
      change 7 gives the null of the jobs of GitHub to the last digit, with the estimate 0.08232161941138819 and p 0.2
  about 2 of 64 quantiles changed: 10 different outcomes, 47 of 60 changes give the unchanged numbers
      estimate 0.080525 to 0.082322 | first value of the null 0.047680 to 0.049783 | third value 0.078633 to 0.084270
      a value of the null is at or above the estimate in 6 of 60 changes
  about 2 of 256 quantiles changed: 1 different outcomes, 60 of 60 changes give the unchanged numbers
      estimate 0.082322 to 0.082322 | first value of the null 0.049783 to 0.049783 | third value 0.081103 to 0.081103
      a value of the null is at or above the estimate in 0 of 60 changes

4. The distances of the rows of the case of spike times, as KSG reads them
  X has 73 rows and 28 columns, Y has 28 columns. The 4088 values of X and Y are 73 different numbers,
  the quantiles of the ranks 1 to 73. Of the 36 pairs of quantiles of the ranks r and 74 - r, 23 add up to exactly 0
  and 13 add up to a number between 1.1e-16 and 1.8e-15.
  Of the 5256 distances from a row to another row:
      X: 1057 are equal to another distance of the same row, 239 lie within 1e-12 of another one without being equal to it
      Y: 1070 are equal to another distance of the same row, 259 lie within 1e-12 of another one without being equal to it
      X and Y together: 1599 are equal to another distance of the same row, 407 lie within 1e-12 of another one without being equal to it

5. Other kinds of data: the estimate under 30 changes of the last bits of the quantiles
  Each line gives the estimate in bits, then for about 2 of 3 and for about 2 of 16 quantiles changed in how many
  of the 30 changes the estimate differs, with its smallest and its largest value.
  one continuous channel each, 500 rows: 0.419002
      | 2 of 3: 11 differ, 0.419002 to 0.419058 | 2 of 16: 3 differ, 0.419002 to 0.419058
  five continuous channels each, 500 rows: 0.945092
      | 2 of 3: 18 differ, 0.945056 to 0.945092 | 2 of 16: 6 differ, 0.945016 to 0.945092
  three continuous channels each, 3000 rows: 0.916235
      | 2 of 3: 0 differ, 0.916235 to 0.916235 | 2 of 16: 0 differ, 0.916235 to 0.916235
  20 continuous channels each, 200 rows: 0.838228
      | 2 of 3: 24 differ, 0.837188 to 0.838228 | 2 of 16: 20 differ, 0.837445 to 0.838428
  windows of 5 samples of two series of 700 samples: 0.169275
      | 2 of 3: 24 differ, 0.167807 to 0.169275 | 2 of 16: 7 differ, 0.168410 to 0.169275
  conditional MI of one continuous channel each, 500 rows: 0.388926
      | 2 of 3: 10 differ, 0.388926 to 0.388966 | 2 of 16: 7 differ, 0.388926 to 0.388966
  spike times of one train each, 600 spikes: 0.721377
      | 2 of 3: 6 differ, 0.721226 to 0.721377 | 2 of 16: 4 differ, 0.721226 to 0.721377
  binned spikes of one train each, 600 spikes: 0.833837
      | 2 of 3: 11 differ, 0.833713 to 0.833934 | 2 of 16: 2 differ, 0.833837 to 0.833934
  spike times of the test, four equal trains each: 0.082322
      | 2 of 3: 30 differ, 0.079537 to 0.083733 | 2 of 16: 9 differ, 0.080525 to 0.082322
  binned spikes of the test, four equal trains each: 0.676478
      | 2 of 3: 29 differ, 0.672570 to 0.678674 | 2 of 16: 11 differ, 0.674302 to 0.678674

6. The assertions of the test under 60 changes of the last bits of the quantiles
  Each line gives in how many of the changes three statements hold. (a) Every value of the null lies below the
  estimate and p is 1/5, as the test asserted. (b) The null is no copy of the estimate, as the repaired test
  asserts. (c) Trains in two other orders return the numbers of the sorted trains, as both forms assert.
  about 2 of 3 quantiles changed, spike times, circular: (a) 60 | (b) 60 | (c) 60
  about 2 of 3 quantiles changed, spike times, block: (a) 25 | (b) 60 | (c) 60
  about 2 of 3 quantiles changed, binned spikes, circular: (a) 60 | (b) 60 | (c) 60
  about 2 of 3 quantiles changed, binned spikes, block: (a) 60 | (b) 60 | (c) 60
  about 2 of 16 quantiles changed, spike times, circular: (a) 60 | (b) 60 | (c) 60
  about 2 of 16 quantiles changed, spike times, block: (a) 44 | (b) 60 | (c) 60
  about 2 of 16 quantiles changed, binned spikes, circular: (a) 60 | (b) 60 | (c) 60
  about 2 of 16 quantiles changed, binned spikes, block: (a) 60 | (b) 60 | (c) 60

7. The kinds of data of section 5 with tie-breaking noise after the gaussianization as well
  The library adds its noise before the gaussianization. Here the script also adds noise of the same size to
  the quantiles, from the generator of the call. Each line gives the estimate of the library in bits, the
  estimate with this noise, and in how many of the 30 changes of the last bits the second estimate differs.
  one continuous channel each, 500 rows: 0.419002
      | with the noise 0.418767 | 2 of 3: 0 differ | 2 of 16: 0 differ
  five continuous channels each, 500 rows: 0.945092
      | with the noise 0.944668 | 2 of 3: 0 differ | 2 of 16: 0 differ
  three continuous channels each, 3000 rows: 0.916235
      | with the noise 0.916233 | 2 of 3: 0 differ | 2 of 16: 0 differ
  20 continuous channels each, 200 rows: 0.838228
      | with the noise 0.835211 | 2 of 3: 0 differ | 2 of 16: 0 differ
  windows of 5 samples of two series of 700 samples: 0.169275
      | with the noise 0.168223 | 2 of 3: 0 differ | 2 of 16: 0 differ
  conditional MI of one continuous channel each, 500 rows: 0.388926
      | with the noise 0.388926 | 2 of 3: 0 differ | 2 of 16: 0 differ
  spike times of one train each, 600 spikes: 0.721377
      | with the noise 0.645843 | 2 of 3: 0 differ | 2 of 16: 0 differ
  binned spikes of one train each, 600 spikes: 0.833837
      | with the noise 0.881691 | 2 of 3: 0 differ | 2 of 16: 0 differ
  spike times of the test, four equal trains each: 0.082322
      | with the noise 0.219974 | 2 of 3: 0 differ | 2 of 16: 0 differ
  binned spikes of the test, four equal trains each: 0.676478
      | with the noise 0.731685 | 2 of 3: 0 differ | 2 of 16: 0 differ
"""
import collections
import contextlib
import platform
import sys
import warnings

import numpy as np
import scipy
import torch

import neural_mi as nmi
from neural_mi import transforms
from neural_mi.estimators import ksg
from neural_mi.transforms import Standardize

PPF = transforms.norm.ppf
# The null that the four jobs of GitHub printed for the case of spike times with the block shuffle.
GITHUB = [0.050289980445914956, 0.0, 0.08110310260028793, 0.0]
CASES = [(name, method, settings) for name, settings in (('spike times', {}), ('binned spikes', {'bin_size': 0.25}))
         for method in ('circular', 'block')]
VARIANTS = 60


def trains():
    """The spike trains of the test: four equal trains of X and four equal trains of Y around the same times."""
    base = np.sort(np.random.default_rng(0).uniform(0, 100, 150))
    return tuple([np.sort(base + np.random.default_rng(seed).normal(0, 0.05, 150)) for _ in range(4)]
                 for seed in (1, 2))


def tested(x, y, method, settings, **call):
    """The call of the test: the estimate, the null and the p-value."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(nmi.Spikes(x, **settings), nmi.Spikes(y, **settings), window_size=1.0,
                        permutation=nmi.Permutation(n_permutations=4, shuffle_method=method),
                        estimator=nmi.Estimator('ksg'), show_progress=False, seed=0, **call)
    null = [float(value) for value in np.ravel(result.get('null_distribution'))]
    return result.estimate, null, float(result.dataframe['p_value'].iloc[0])


def other_last_bits(variant, one_in):
    """The quantile function with the last bit of about 2 of every ``one_in`` quantiles changed, one upwards and one
    downwards. The argument alone decides whether a quantile changes."""
    def changed(p):
        q = PPF(p)
        key = (np.floor(np.asarray(p) * 2 ** 40).astype(np.uint64)
               * np.uint64(0x9E3779B97F4A7C15 + 2 * variant)) >> np.uint64(40)
        pick = key % np.uint64(one_in)
        return np.where(pick == 0, np.nextafter(q, np.inf), np.where(pick == 1, np.nextafter(q, -np.inf), q))
    return changed


@contextlib.contextmanager
def quantiles(function):
    """The library reads the standard normal quantiles from ``function`` inside the block."""
    transforms.norm.ppf = function
    try:
        yield
    finally:
        del transforms.norm.ppf


def section(title):
    print(f"\n{title}")


def the_cases_on_this_machine(x, y):
    section("1. The four cases of the test on this machine")
    for name, method, settings in CASES:
        estimate, null, p_value = tested(x, y, method, settings)
        print(f"  {name}, {method}: estimate {estimate!r}, p {p_value:g}")
        print(f"      null {null}")
        print(f"      the estimate lies {estimate - max(null):.4f} above the largest value of the null")


def what_leaves_the_numbers(x, y):
    section("2. What leaves the numbers of the case of spike times with the block shuffle as they are")
    plain = tested(x, y, 'block', {})
    library = ksg._trees_answer
    found = []
    for name, answer in (('k-d trees', lambda n_dims: True), ('every pair compared on torch', lambda n_dims: False)):
        ksg._trees_answer = answer
        try:
            found.append((f"the neighbour search by {name}", tested(x, y, 'block', {}) == plain))
            if name != 'k-d trees':
                threads = torch.get_num_threads()
                for n in (1, 2, 4):
                    torch.set_num_threads(n)
                    found.append((f"{name} with {n} thread(s)", tested(x, y, 'block', {}) == plain))
                torch.set_num_threads(threads)
        finally:
            ksg._trees_answer = library
    for n in (1, 2, 4):
        found.append((f"n_workers={n}", tested(x, y, 'block', {}, n_workers=n) == plain))
    transform = Standardize.transform
    same = 0
    for trial in range(30):
        rng = np.random.default_rng(100 + trial)
        Standardize.transform = lambda self, data, rng=rng: transform(self, data) * (
            1 + 2.2e-16 * rng.integers(-2, 3, size=np.shape(data)))
        try:
            same += tested(x, y, 'block', {}) == plain
        finally:
            Standardize.transform = transform
    for what, equal in found:
        print(f"  {what}: {'the same numbers' if equal else 'OTHER NUMBERS'}")
    print(f"  the last bits of the standardized values changed at random, 30 times: the same numbers {same} times")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        raw = tested_without_gaussianize(x, y)
    print(f"  with nmi.Estimator('ksg', gaussianize=False) the call reads no quantile: estimate {raw[0]!r}")
    print(f"      null {raw[1]}")


def tested_without_gaussianize(x, y):
    result = nmi.mi(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0,
                    permutation=nmi.Permutation(n_permutations=4, shuffle_method='block'),
                    estimator=nmi.Estimator('ksg', gaussianize=False), show_progress=False, seed=0)
    return result.estimate, [float(value) for value in np.ravel(result.get('null_distribution'))]


def the_last_bits(x, y):
    section(f"3. The case of spike times with the block shuffle under {VARIANTS} changes of the last bits of the quantiles")
    plain = tested(x, y, 'block', {})
    print(f"  unchanged: estimate {plain[0]!r}, p {plain[2]:g}")
    print(f"      null {plain[1]}")
    for one_in in (3, 16, 64, 256):
        outcomes, exact, not_below = collections.Counter(), [], 0
        for variant in range(VARIANTS):
            with quantiles(other_last_bits(variant, one_in)):
                estimate, null, p_value = tested(x, y, 'block', {})
            outcomes[(estimate, tuple(null), p_value)] += 1
            not_below += any(value >= estimate for value in null)
            if null == GITHUB:
                exact.append((variant, estimate, p_value))
        estimates = [estimate for estimate, _, _ in outcomes]
        firsts = [null[0] for _, null, _ in outcomes]
        thirds = [null[2] for _, null, _ in outcomes]
        print(f"  about 2 of {one_in} quantiles changed: {len(outcomes)} different outcomes, "
              f"{outcomes[(plain[0], tuple(plain[1]), plain[2])]} of {VARIANTS} changes give the unchanged numbers")
        print(f"      estimate {min(estimates):.6f} to {max(estimates):.6f} | first value of the null {min(firsts):.6f} to "
              f"{max(firsts):.6f} | third value {min(thirds):.6f} to {max(thirds):.6f}")
        print(f"      a value of the null is at or above the estimate in {not_below} of {VARIANTS} changes")
        for variant, estimate, p_value in exact:
            print(f"      change {variant} gives the null of the jobs of GitHub to the last digit, with the estimate "
                  f"{estimate!r} and p {p_value:g}")


def the_distances(x, y):
    section("4. The distances of the rows of the case of spike times, as KSG reads them")
    seen = []
    prepare = ksg.prepare

    def spy(a, *args, **kwargs):
        out = prepare(a, *args, **kwargs)
        seen.append(out.copy())
        return out

    ksg.prepare = spy
    try:
        tested(x, y, 'block', {})
    finally:
        ksg.prepare = prepare
    px, py = seen[0], seen[1]
    n = len(px)
    grid = PPF((np.arange(1, n + 1) - 0.5) / n)
    sums = np.abs(grid + grid[::-1])[:n // 2]
    print(f"  X has {px.shape[0]} rows and {px.shape[1]} columns, Y has {py.shape[1]} columns. The {px.size + py.size} "
          f"values of X and Y are {len(np.unique(np.hstack([px, py])))} different numbers,")
    print(f"  the quantiles of the ranks 1 to {n}. Of the {n // 2} pairs of quantiles of the ranks r and {n + 1} - r, "
          f"{int((sums == 0).sum())} add up to exactly 0")
    print(f"  and {int((sums > 0).sum())} add up to a number between {sums[sums > 0].min():.1e} and {sums.max():.1e}.")
    print(f"  Of the {n * (n - 1)} distances from a row to another row:")
    for name, points in (('X', px), ('Y', py), ('X and Y together', np.hstack([px, py]))):
        distance = np.abs(points[:, None, :] - points[None, :, :]).max(axis=2)
        exact = near = 0
        for i, row in enumerate(distance):
            others = np.sort(np.delete(row, i))
            gaps = np.diff(others)
            exact += int((gaps == 0).sum())
            near += int(((gaps > 0) & (gaps < 1e-12)).sum())
        print(f"      {name}: {exact} are equal to another distance of the same row, {near} lie within 1e-12 of another "
              f"one without being equal to it")


def kinds_of_data():
    """One call of the library for each of ten kinds of data, by name. Every use draws the same data."""
    rng = np.random.default_rng(0)

    def gauss(n, d, rho=0.6):
        z = rng.standard_normal((n, d))
        return z, rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal((n, d))

    x1, y1 = gauss(500, 1)
    x5, y5 = gauss(500, 5)
    x3, y3 = gauss(3000, 3)
    x20, y20 = gauss(200, 20)
    w = rng.standard_normal((500, 1))
    series = np.cumsum(rng.standard_normal((700, 2)), axis=0) * 0.1 + rng.standard_normal((700, 2))
    times = np.sort(rng.uniform(0, 400, 600))
    sx, sy = [np.sort(times + rng.normal(0, 0.05, 600))], [np.sort(times + rng.normal(0, 0.05, 600))]
    tx, ty = trains()
    estimator, common = nmi.Estimator('ksg'), dict(seed=0, show_progress=False)
    return {
        'one continuous channel each, 500 rows': lambda: nmi.mi(x1, y1, estimator=estimator, **common),
        'five continuous channels each, 500 rows': lambda: nmi.mi(x5, y5, estimator=estimator, **common),
        'three continuous channels each, 3000 rows': lambda: nmi.mi(x3, y3, estimator=estimator, **common),
        '20 continuous channels each, 200 rows': lambda: nmi.mi(x20, y20, estimator=estimator, **common),
        'windows of 5 samples of two series of 700 samples': lambda: nmi.mi(
            series[:, :1], series[:, 1:], window_size=5, estimator=estimator, **common),
        'conditional MI of one continuous channel each, 500 rows': lambda: nmi.conditional_mi(
            x1, y1, given=w, estimator=estimator, **common),
        'spike times of one train each, 600 spikes': lambda: nmi.mi(
            nmi.Spikes(sx), nmi.Spikes(sy), window_size=1.0, estimator=estimator, **common),
        'binned spikes of one train each, 600 spikes': lambda: nmi.mi(
            nmi.Spikes(sx, bin_size=0.25), nmi.Spikes(sy, bin_size=0.25), window_size=1.0, estimator=estimator, **common),
        'spike times of the test, four equal trains each': lambda: nmi.mi(
            nmi.Spikes(tx), nmi.Spikes(ty), window_size=1.0, estimator=estimator, **common),
        'binned spikes of the test, four equal trains each': lambda: nmi.mi(
            nmi.Spikes(tx, bin_size=0.25), nmi.Spikes(ty, bin_size=0.25), window_size=1.0, estimator=estimator, **common),
    }


def other_kinds_of_data():
    section("5. Other kinds of data: the estimate under 30 changes of the last bits of the quantiles")
    print("  Each line gives the estimate in bits, then for about 2 of 3 and for about 2 of 16 quantiles changed in how many")
    print("  of the 30 changes the estimate differs, with its smallest and its largest value.")
    for name, call in kinds_of_data().items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            plain = call().estimate
            line = f"  {name}: {plain:.6f}\n     "
            for one_in in (3, 16):
                values = []
                for variant in range(30):
                    with quantiles(other_last_bits(variant, one_in)):
                        values.append(call().estimate)
                line += (f" | 2 of {one_in}: {sum(value != plain for value in values)} differ, "
                         f"{min(values):.6f} to {max(values):.6f}")
        print(line)


def the_assertions_of_the_test(x, y):
    section(f"6. The assertions of the test under {VARIANTS} changes of the last bits of the quantiles")
    print("  Each line gives in how many of the changes three statements hold. (a) Every value of the null lies below the")
    print("  estimate and p is 1/5, as the test asserted. (b) The null is no copy of the estimate, as the repaired test")
    print("  asserts. (c) Trains in two other orders return the numbers of the sorted trains, as both forms assert.")
    mixer = np.random.default_rng(5)
    mixed = [mixer.permutation(train) for train in x], [mixer.permutation(train) for train in y]
    turned = [train[::-1].copy() for train in x], [train[::-1].copy() for train in y]
    for one_in in (3, 16):
        for name, method, settings in CASES:
            before = after = orders = 0
            for variant in range(VARIANTS):
                with quantiles(other_last_bits(variant, one_in)):
                    estimate, null, p_value = tested(x, y, method, settings)
                    in_other_orders = (tested(*mixed, method, settings) == (estimate, null, p_value)
                                       and tested(*turned, method, settings) == (estimate, null, p_value))
                before += len(null) == 4 and all(value < estimate for value in null) and abs(p_value - 1 / 5) < 1e-9
                after += len(null) == 4 and null != [estimate] * len(null)
                orders += in_other_orders
            print(f"  about 2 of {one_in} quantiles changed, {name}, {method}: (a) {before} | (b) {after} | (c) {orders}")


def noise_after_the_gaussianization():
    section("7. The kinds of data of section 5 with tie-breaking noise after the gaussianization as well")
    print("  The library adds its noise before the gaussianization. Here the script also adds noise of the same size to")
    print("  the quantiles, from the generator of the call. Each line gives the estimate of the library in bits, the")
    print("  estimate with this noise, and in how many of the 30 changes of the last bits the second estimate differs.")
    prepare = ksg.prepare

    def with_noise_after(a, gaussianize, rng, *args, **kwargs):
        out = prepare(a, gaussianize, rng, *args, **kwargs)
        return out + ksg.NOISE * rng.standard_normal(out.shape) if gaussianize else out

    for name, call in kinds_of_data().items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            library = call().estimate
            ksg.prepare = with_noise_after
            try:
                plain = call().estimate
                differ = []
                for one_in in (3, 16):
                    values = []
                    for variant in range(30):
                        with quantiles(other_last_bits(variant, one_in)):
                            values.append(call().estimate)
                    differ.append(sum(value != plain for value in values))
            finally:
                ksg.prepare = prepare
        print(f"  {name}: {library:.6f}\n      | with the noise {plain:.6f} | 2 of 3: {differ[0]} differ | "
              f"2 of 16: {differ[1]} differ")


def main():
    nmi.set_verbosity('critical')
    print(f"{platform.system()} {platform.machine()} | Python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"scipy {scipy.__version__} | torch {torch.__version__}")
    x, y = trains()
    the_cases_on_this_machine(x, y)
    what_leaves_the_numbers(x, y)
    the_last_bits(x, y)
    the_distances(x, y)
    other_kinds_of_data()
    the_assertions_of_the_test(x, y)
    noise_after_the_gaussianization()


if __name__ == '__main__':
    main()
