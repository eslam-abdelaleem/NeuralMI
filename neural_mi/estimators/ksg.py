# neural_mi/estimators/ksg.py
"""The Kraskov-Stögbauer-Grassberger (KSG) estimator of mutual information, and its conditional form.

Neither trains anything. Both read the information from the distances between
neighbouring rows: for each row, the distance to its k-th neighbour in the joint
space, and how many rows fall within that distance in each marginal space
(Kraskov, Stögbauer and Grassberger, 2004, their first algorithm). The
conditional form estimates ``I(X; Y | Z)`` from one neighbour search in the
space of all three (Frenzel and Pompe, 2007), so the biases of the terms cancel
inside the estimate.

Distances use the max norm. Before the search every column is scaled to unit
variance and given tie-breaking noise of ``NOISE`` standard deviations, drawn
from a seeded generator so a seeded call is reproducible. A call without a
seed draws the noise from the seed 0. With ``gaussianize=True`` each column is
then mapped through its ranks to a standard normal (Holmes and Nemenman, 2019):
the information is unchanged, and KSG's bias falls on skewed and heavy-tailed
data.

KSG assumes continuous values. On values that tie, such as a spike window's
empty slots or a count, the noise breaks each variable's ties in an order of its
own, so a variable and an exact copy of it stop looking alike. A column whose
values mostly tie, more than ``warn_tied_fraction_above`` of its rows, warns.

Rows of a time series are not independent. Rows a few steps apart resemble each
other, and the nearest neighbours of a row are then its own neighbours in time,
which reads as dependence. Rows within ``exclusion_window`` steps of each other are
therefore never counted as neighbours (Theiler, 1986). ``exclusion_window='auto'`` takes
the autocorrelation time of the rows: the first lag at which the correlation of
each column with itself that many rows later, averaged over the columns, falls
below 1/e.

A value that is NaN or infinite has no distance to another row, so :func:`ksg_mi` and :func:`ksg_cmi` refuse rows
with such a value. The message gives the argument, the count of such values and their channels.

The implementations checked against are ``bmi`` (Czyż et al., 2023), JIDT
(Lizier, 2014) and scikit-learn's ``mutual_info_regression``.
"""
import warnings
from typing import Optional, Union

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.special import digamma

from neural_mi.data.arrays import refuse_rows_that_are_not_finite
from neural_mi.defaults import BASE_PARAMS_SCHEMA, default_of
from neural_mi.messages import user_stacklevel
from neural_mi.parallel import in_worker, process_threads
from neural_mi.places import check_value
from neural_mi.transforms import Copula, Standardize, columns_without_variance

NOISE = 1e-8              # tie-breaking noise, in standard deviations of each column
# The seed of the tie-breaking noise of a call that gives none, so that every such call reads the same noise.
_NOISE_SEED = 0
KD_TREE_MAX_DIM = 20      # in a worker, above this many dimensions comparing every pair is as fast as k-d trees
_CHUNK = 256              # rows compared with every row at once on the brute-force path


def tied_share(a: np.ndarray) -> np.ndarray:
    """For each column of the 2-D array ``a``, the share of its rows whose value another row repeats."""
    s = np.sort(a, axis=0)
    same = s[1:] == s[:-1]
    tied = np.zeros(s.shape, dtype=bool)
    tied[1:] |= same
    tied[:-1] |= same
    return tied.mean(axis=0)


def prepare(a, gaussianize: bool, rng: np.random.Generator, name: str = 'a variable',
            warn_tied_fraction_above: float = default_of('warn_tied_fraction_above')) -> np.ndarray:
    """Rows of ``a`` flattened to columns, each scaled to unit variance with tie-breaking noise, and with
    ``gaussianize`` mapped through its ranks to a standard normal, by the transforms ``Preprocessing``
    applies to streams (:mod:`neural_mi.transforms`). A column whose values mostly tie warns, naming
    the variable as ``name``, when more than ``warn_tied_fraction_above`` of its rows tie."""
    a = np.asarray(a, dtype=float).reshape(len(a), -1)
    share = tied_share(a) if len(a) > 1 else np.zeros(a.shape[1])
    if share.size and share.max() > warn_tied_fraction_above:
        column = f" in column {int(np.argmax(share))}" if a.shape[1] > 1 else ""
        warnings.warn(
            f"KSG assumes continuous values, and {share.max():.0%} of {name}'s values{column} tie with another "
            f"row's. That share is above nmi.Estimator('ksg', warn_tied_fraction_above={warn_tied_fraction_above:g}). KSG breaks ties with noise that it "
            f"draws separately for each variable, so a variable and an exact copy of it no longer look alike. "
            f"An estimate conditioned on that copy then comes out different from zero where the true value is "
            f"0. Use the trained estimators on spike windows, counts and other values that tie.",
            UserWarning, stacklevel=user_stacklevel())
    a = Standardize().fit(a).transform(a) + NOISE * rng.standard_normal(a.shape)
    if gaussianize:
        a = Copula().fit(a).transform(a)
    return a


def autocorrelation_time(*arrays) -> int:
    """Steps between rows below which they still resemble each other, 0 for independent rows.

    The first lag at which the correlation of each column with itself that many
    rows later, averaged over the columns, falls below 1/e; the value returned is
    one less, the largest separation still excluded. A column without variance
    (:func:`neural_mi.transforms.columns_without_variance`) has no correlation with
    itself, so it takes no part in the average. Two or more rows without a column
    that varies have no autocorrelation time and raise ``ValueError``.
    """
    a = np.hstack([np.asarray(x, dtype=float).reshape(len(x), -1) for x in arrays])
    if len(a) < 2:
        return 0
    a = a[:, ~columns_without_variance(a)]
    if not a.shape[1]:
        raise ValueError(
            "KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', "
            "exclusion_window='auto'), the default). No column of these rows varies, so the rows have no "
            "autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a "
            "number as exclusion_window in nmi.Estimator('ksg', ...).")
    a = a - a.mean(axis=0)
    var = (a ** 2).mean(axis=0)
    a = a[:, var > 0] / np.sqrt(var[var > 0])
    n = len(a)
    for lag in range(1, n // 2):
        if np.mean((a[:-lag] * a[lag:]).sum(axis=0) / (n - lag)) < np.exp(-1):
            return lag - 1
    return n // 2


def _resolve_exclude(exclude, arrays) -> int:
    return autocorrelation_time(*arrays) if exclude == 'auto' else int(exclude)


def _kth_distance(points: np.ndarray, k: int, exclude: int) -> np.ndarray:
    """Max-norm distance from each row to its k-th nearest row more than ``exclude`` rows away in time, by k-d tree."""
    n = len(points)
    rows = np.arange(n)
    tree = cKDTree(points)
    n_query = min(n, k + 1 + 2 * exclude)
    while True:
        dist, idx = tree.query(points, k=n_query, p=np.inf, workers=process_threads())
        kept = np.abs(idx - rows[:, None]) > exclude
        position = np.argmax(np.cumsum(kept, axis=1) >= k, axis=1)
        found = kept.sum(axis=1) >= k
        if found.all() or n_query == n:
            return dist[rows, position]
        n_query = min(n, 2 * n_query)


def _count_within(points: np.ndarray, radius: np.ndarray, exclude: int) -> np.ndarray:
    """For each row, the rows strictly closer than its ``radius`` in the max norm, leaving out every row
    within ``exclude`` rows of it in time, itself included; by k-d tree."""
    n = len(points)
    rows = np.arange(n)
    counts = cKDTree(points).query_ball_point(points, np.nextafter(radius, 0), p=np.inf, return_length=True,
                                              workers=process_threads())
    for shift in range(-exclude, exclude + 1):           # take back the neighbours in time the search counted
        i = rows[max(0, -shift):n - max(0, shift)]
        close = np.abs(points[i] - points[i + shift]).max(axis=1) < radius[i]
        np.subtract.at(counts, i[close], 1)
    return counts


def _trees_answer(n_dims: int) -> bool:
    """Whether k-d trees answer a search over ``n_dims`` joint dimensions. In a process that is no worker of the
    library the trees run on every core. On a machine with 12 cores they took less time there than comparing every
    pair on the threads of torch from 100 to 10000 dimensions, and at most 1.45 times as long below 100. In a
    worker both run on the worker's share of the cores, and the trees are faster only up to ``KD_TREE_MAX_DIM``
    dimensions."""
    return not in_worker() or n_dims <= KD_TREE_MAX_DIM


def _neighbours(spaces, groups, k: int, exclude: int):
    """The distance from each row to its k-th neighbour in the joint space (``spaces`` side by side), and for each
    group of spaces the rows strictly closer than that distance in the group's own space. Rows within ``exclude``
    rows of each other in time are never neighbours. Returns the distances and one array of counts per group.

    k-d trees answer each search where they are faster (:func:`_trees_answer`), on the threads that the library gives
    this process. Otherwise every row is compared with every other, once, on the threads of torch. In the max norm a distance over several
    spaces is the largest of their distances, so one pass over the rows gives the k-th distance and every count."""
    joint = np.hstack(spaces)
    if _trees_answer(joint.shape[1]):
        eps = _kth_distance(joint, k, exclude)
        return eps, [_count_within(np.hstack([spaces[i] for i in g]), eps, exclude) for g in groups]
    n = len(joint)
    rows = np.arange(n)
    data = [torch.from_numpy(a) for a in spaces]
    eps, counts = np.empty(n), [np.empty(n, dtype=int) for _ in groups]

    def largest(dists):
        out = dists[0].clone()
        for d in dists[1:]:
            torch.maximum(out, d, out=out)
        return out

    for start in range(0, n, _CHUNK):
        block = rows[start:start + _CHUNK]
        near = torch.from_numpy(np.abs(block[:, None] - rows[None, :]) <= exclude)
        dist = [torch.cdist(d[block], d, p=float('inf')).masked_fill_(near, float('inf')) for d in data]
        e = torch.kthvalue(largest(dist), k, dim=1).values
        eps[block] = e.numpy()
        for c, g in zip(counts, groups):
            c[block] = (largest([dist[i] for i in g]) < e[:, None]).sum(dim=1).numpy()
    return eps, counts


def _candidates(n: int, exclude: int) -> np.ndarray:
    """For each row, how many rows can be its neighbour: every row more than ``exclude`` rows away in time."""
    rows = np.arange(n)
    return n - 1 - (np.minimum(rows, exclude) + np.minimum(n - 1 - rows, exclude))


def _check_rows(n: int, k: int, exclude: int) -> None:
    """Refuse rows too few for the search: every row needs ``k`` neighbours among the rows more than
    ``exclude`` rows away from it in time."""
    fewest = int(_candidates(n, exclude).min()) if n else 0
    if fewest < k:
        raise ValueError(
            f"KSG needs {k} neighbours for each row (nmi.Estimator('ksg', n_neighbors={k})) among the rows more than "
            f"{exclude} rows away in time (nmi.Estimator('ksg', exclusion_window={exclude})). {n} "
            f"{'row leaves' if n == 1 else 'rows leave'} as few as {fewest} such rows. Give the call more rows, or a "
            f"smaller n_neighbors or exclusion_window in nmi.Estimator('ksg', ...).")


def _check_options(function: str, **options) -> None:
    """Refuse a value of an option that its entry does not take (``places.check_value``), as a call through
    ``nmi.Estimator('ksg', ...)`` does before any work. ``function`` names the function in the message."""
    for name, value in options.items():
        check_value(f"{function}({name}=...)", BASE_PARAMS_SCHEMA[name], value)


def ksg_mi(x, y, n_neighbors: int = default_of('n_neighbors'), gaussianize: bool = default_of('gaussianize'),
           exclusion_window: Union[int, str] = default_of('exclusion_window'), seed: Optional[int] = None,
           warn_tied_fraction_above: float = default_of('warn_tied_fraction_above')) -> float:
    """KSG estimate of ``I(X; Y)`` in nats, one row per observation.

    ``I = psi(k) + <psi(M + 1)> - <psi(n_x + 1) + psi(n_y + 1)>``, where ``k`` is ``n_neighbors``, ``n_x``
    and ``n_y`` count the rows strictly within the distance to the k-th joint
    neighbour in each marginal space, and ``M`` is the number of rows a row can
    have as neighbours (``N - 1`` without an exclusion window).
    """
    _check_options('ksg_mi', n_neighbors=n_neighbors, gaussianize=gaussianize, exclusion_window=exclusion_window,
                   warn_tied_fraction_above=warn_tied_fraction_above)
    refuse_rows_that_are_not_finite(x=x, y=y)
    rng = np.random.default_rng(_NOISE_SEED if seed is None else seed)
    w = _resolve_exclude(exclusion_window, (x, y))
    _check_rows(len(x), n_neighbors, w)
    x, y = prepare(x, gaussianize, rng, 'X', warn_tied_fraction_above), prepare(y, gaussianize, rng, 'Y', warn_tied_fraction_above)
    eps, (n_x, n_y) = _neighbours([x, y], [(0,), (1,)], n_neighbors, w)
    return float(digamma(n_neighbors) + digamma(_candidates(len(x), w) + 1).mean()
                 - (digamma(n_x + 1) + digamma(n_y + 1)).mean())


def ksg_cmi(x, y, z, n_neighbors: int = default_of('n_neighbors'), gaussianize: bool = default_of('gaussianize'),
            exclusion_window: Union[int, str] = default_of('exclusion_window'), seed: Optional[int] = None,
            warn_tied_fraction_above: float = default_of('warn_tied_fraction_above')) -> float:
    """Frenzel-Pompe estimate of ``I(X; Y | Z)`` in nats, one row per observation.

    ``I = psi(k) - <psi(n_xz + 1) + psi(n_yz + 1) - psi(n_z + 1)>``, where ``k`` is ``n_neighbors``, with
    the counts taken within the distance to the k-th neighbour in the space of all
    three.
    """
    _check_options('ksg_cmi', n_neighbors=n_neighbors, gaussianize=gaussianize, exclusion_window=exclusion_window,
                   warn_tied_fraction_above=warn_tied_fraction_above)
    refuse_rows_that_are_not_finite(x=x, y=y, z=z)
    rng = np.random.default_rng(_NOISE_SEED if seed is None else seed)
    w = _resolve_exclude(exclusion_window, (x, y, z))
    _check_rows(len(x), n_neighbors, w)
    x, y, z = (prepare(a, gaussianize, rng, name, warn_tied_fraction_above) for a, name in ((x, 'X'), (y, 'Y'), (z, 'Z')))
    eps, (n_xz, n_yz, n_z) = _neighbours([x, y, z], [(0, 2), (1, 2), (2,)], n_neighbors, w)
    return float(digamma(n_neighbors) - (digamma(n_xz + 1) + digamma(n_yz + 1) - digamma(n_z + 1)).mean())
