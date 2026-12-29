# neural_mi/generators/oracle.py
"""Exact ground truth for temporal information quantities.

Most generators in this package produce data whose mutual information is known
for one specific pairing. :class:`LatentGaussian` is stronger: it exposes
the exact value of ``I(A; B | C)`` for *any* choice of processes and time
offsets, so every quantity in the temporal taxonomy (active information
storage, excess entropy, MI rate, transfer entropy, instantaneous exchange,
directed information rate, conditional TE, interaction information) has an
exact number to check an estimate against.

The model is a set of observed processes read out from one linear latent::

    Z_t = Phi Z_{t-1} + eta_t              eta ~ N(0, Q),  Z_t in R^d
    V_t = M_V Z_t + eps_V                  eps_V ~ N(0, diag(s_V^2))   for each V

:meth:`LatentGaussian.shared` is the case ``Phi = phi I`` and ``Q = I``, one
latent every process reads.

Everything is jointly Gaussian and jointly stationary, so every quantity is a
log-determinant of a covariance block and is exact up to floating point. The
one exception is :meth:`mi_rate`, a spectral integral and therefore
exact up to quadrature.

A shared latent deliberately violates Massey's no-feedback condition: Y's past
informs Z's past, which informs Z_t, which informs X_t. The directed quantities
therefore converge to strictly smaller values than the symmetric MI rate, and
only a two-sided (acausal) window over X recovers the rate. That is a property
of the system instead of a defect, and it is what makes the system a useful
test of whether an estimator is measuring the estimand it claims to.
"""
import inspect
import math
import numbers
import re
import sys
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any, Dict, List, Optional, Sequence, Tuple

from contextlib import contextmanager

import numpy as np
import torch
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

from neural_mi.data.offsets import OFFSET
from neural_mi.messages import warn_ignored_settings
from neural_mi.places import Place, check_value, describe, listed_as, name_error, read_as, wrong_value
from neural_mi.units import LN2


# numpy 2.x renamed trapz to trapezoid; support both.
_TRAPZ = getattr(np, "trapezoid", None) or np.trapz

Spec = Sequence[Tuple[object, int]]     # (process name or channel indices, offset)

# The entries of the arguments of this module, for the one check of a value (neural_mi.places.check_value).
_COUNT = {'type': int, 'min': 0}
_AT_LEAST_ONE = {'type': int, 'min': 1}
_WHOLE = {'type': int}
_POSITIVE = {'type': float, 'above': 0.0}
_PROBABILITY = {'type': float, 'min': 0.0, 'max': 1.0}
_INFORMATION = {'type': float, 'min': 0.0, 'infinite': True}
_LEVELS = {'type': int, 'min': 2}
_DIAGONAL = {'type': float, 'above': 0.0, 'below': 1.0}
_AGREEMENT = {'type': float, 'above': 0.0, 'max': 1.0}
# The coefficient of an AR(1) latent. The latent is stationary between -1 and 1 only.
_LATENT_MEMORY = {'type': float, 'above': -1.0, 'below': 1.0, 'reason': "Other values give no stationary latent."}
_SEED = {'type': (int, type(None)), 'min': 0}


def _number(value: Any) -> Any:
    """``value`` as it is given, with a tensor read as an array and an array of one number read as this number."""
    if isinstance(value, torch.Tensor):
        value = value.numpy(force=True)
    return value.reshape(-1)[0] if isinstance(value, np.ndarray) and value.size == 1 else value


def _value(place: str, entry: Dict[str, Any], value: Any) -> Any:
    """``value`` as a generator reads it, after the one check against ``entry``
    (:func:`neural_mi.places.check_value`). A count becomes a whole number and an information a float of Python. Any
    other number keeps its type, because the type decides the rounding of the numbers that a generator returns."""
    value = _number(value)
    check_value(place, entry, value)
    if entry is _INFORMATION:
        # From about 12 bits per channel, a correlation in 32 bits gives data with another information.
        return float(value)
    return value if entry['type'] is float else read_as(entry, value)


def _checked(function: str, **arguments) -> List[Any]:
    """The ``arguments`` of a call of ``function`` as :func:`_value` reads them. Each comes as a value with its
    entry."""
    return [_value(f"{function}({name}=...)", entry, value) for name, (value, entry) in arguments.items()]


@contextmanager
def _refusals_name(function: str):
    """A refusal of :class:`LatentGaussian` inside this context names ``function``, the generator that the caller
    called and whose arguments the class reads."""
    try:
        yield
    except (TypeError, ValueError) as error:
        raise type(error)(re.sub(r'^LatentGaussian(\.\w+)?\(', f'{function}(', str(error))) from None


def _count_list(place: str, value: Any) -> Sequence[int]:
    """A list of counts as :func:`_value` reads it. An array or a range is read as a list."""
    if not isinstance(value, (list, tuple)):
        value = np.asarray(value, dtype=object).tolist()
    return _value(place, {'type': (list, tuple), 'items': _COUNT}, value)


def _computed(place: str, value: Any, what: str, compute: Callable) -> np.ndarray:
    """The numbers that ``compute`` gives for ``value``, an argument that can be an array. A value that leads to an
    error or to a number that is not finite is refused. ``what`` says in the message what the argument must be."""
    try:
        with np.errstate(all='ignore'):
            result = compute()
        if np.isfinite(result).all():
            return result
    except (TypeError, ValueError, ArithmeticError):
        pass
    raise ValueError(wrong_value(place, value, what))


def _warn_unread(function: Callable, readers: str, **arguments) -> None:
    """Warn about each of the ``arguments`` that a call of ``function`` does not read, unless it has its default.
    ``readers`` says which calls read them."""
    parameters = inspect.signature(function).parameters
    unread = [f"{function.__name__}({name}=...)" for name, value in arguments.items()
              if not np.array_equal(value, parameters[name].default)]
    if unread:
        warn_ignored_settings(f"{listed_as(unread)} ({readers})")


def _stream(function: str, seed: Any, child: bool = False) -> np.random.Generator:
    """The random stream of a call of ``function``. ``None`` gives a fresh one. A list of whole numbers and the random
    objects of NumPy are seeds as well, as in ``np.random.default_rng``. ``child`` gives the first child of the stream
    of a seed, the one that ``np.random.SeedSequence.spawn`` makes first. The two streams are independent. An object
    with a state, such as a ``np.random.Generator``, continues from its state in both cases."""
    place, seed = f"{function}(seed=...)", _number(seed)
    if np.isscalar(seed):
        seed = _value(place, _SEED, seed)
    try:
        if child and not isinstance(seed, (np.random.Generator, np.random.BitGenerator, np.random.RandomState)):
            parent = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
            seed = np.random.SeedSequence(parent.entropy, spawn_key=(*parent.spawn_key, 0),
                                          pool_size=parent.pool_size)
        return np.random.default_rng(seed)
    except (TypeError, ValueError):
        raise ValueError(wrong_value(place, seed, describe(_SEED))) from None


@contextmanager
def _torch_seed(seed: Optional[int]):
    """Seed torch's CPU stream for the duration of the block, then restore it. ``None`` seeds it afresh.

    ``torch.nn.Linear`` draws its initial weights from the global generator and
    takes no ``generator=`` argument, so a generator that builds a network has
    no way to seed it locally. Saving and restoring the state keeps that from
    leaking into the caller's stream. ``torch.manual_seed`` would also seed the
    streams of the other devices, so the block seeds the CPU stream alone.
    """
    with torch.random.fork_rng(devices=[]):
        if seed is None:
            torch.default_generator.seed()
        else:
            torch.default_generator.manual_seed(seed)
        yield


def _singular() -> np.linalg.LinAlgError:
    """The error for channels whose covariance has no finite log-determinant."""
    return np.linalg.LinAlgError(
        "The covariance of these channels is not positive definite, so its log-determinant gives no value. This "
        "usually means that channels without observation noise, or with noise far below their signal, are "
        "combinations of one another. A larger noise gives each channel a part of its own.")


def _slogdet(matrix: np.ndarray, noise: np.ndarray) -> float:
    """Log-determinant of a positive-definite covariance, real symmetric or complex Hermitian.

    ``noise`` is the variance of the observation noise of each channel. A noise that is lost in the rounding of the
    variance of its channel leaves the matrix singular where such channels are combinations of one another. Rounding
    can give this matrix a positive determinant, so the function checks the rank of these channels.
    """
    variance = matrix.diagonal().real
    quiet = noise <= sys.float_info.epsilon * variance
    if quiet.any():
        scale = np.sqrt(np.where(variance[quiet] > 0, variance[quiet], 1.0))
        correlation = matrix[np.ix_(quiet, quiet)] / np.outer(scale, scale)
        if np.linalg.matrix_rank(correlation, hermitian=True) < len(scale):
            raise _singular()
    sign, logdet = np.linalg.slogdet(matrix)
    if not (sign.real > 0 and math.isfinite(logdet)):
        raise _singular()
    return float(logdet)


def _refuse_repeats(start: str, groups: Dict[str, List[Tuple[np.ndarray, Optional[int]]]]) -> None:
    """Refuse a call whose ``groups`` name one channel twice at one offset, in one group or in two of them.

    The covariance of a channel and its copy is singular. Rounding would decide whether the call stops or returns a
    number. A group is a list of (channels, offset) pairs, with the offset None where the call has none. ``start``
    says what the call reads and begins the message.
    """
    holders = {}
    for group, pairs in groups.items():
        for channels, offset in pairs:
            for channel in channels.tolist():
                holders.setdefault((channel, offset), []).append(group)
    for (channel, offset), held_by in holders.items():
        if len(held_by) > 1:
            first, second = held_by[:2]
            at = '' if offset is None else f" at offset {offset}"
            where = f"twice in `{first}`" if first == second else f"in `{first}` and in `{second}`"
            reason = "The covariance of a channel and its copy is singular, so its log-determinant gives no value."
            if {first, second} in ({'A', 'B'}, {'a', 'b'}):
                reason = "The information between a channel and itself is infinite."
            raise ValueError(f"{start} Channel {channel} of the stacked processes is{at} {where}. {reason}")


def _matrix(value: Any, columns: Optional[int] = None) -> np.ndarray:
    """``value`` as a matrix with ``columns`` columns, or as a square matrix without ``columns``. A vector is a
    matrix of one row. The matrix is a copy, so a later change of ``value`` does not reach it."""
    matrix = np.atleast_2d(np.asarray(value, dtype=float).copy())
    rows, width = matrix.shape
    # A square matrix has at least one row. A process can have no channel.
    if width != (max(rows, 1) if columns is None else columns):
        raise ValueError(f"The shape is {matrix.shape}.")
    return matrix


def _covariance(value: Any, size: int) -> np.ndarray:
    """``value`` as the covariance of ``size`` variables, a symmetric matrix without a negative eigenvalue. Both
    properties are checked up to rounding. The function returns the symmetric part of the matrix."""
    matrix = _matrix(value, size)
    rounding = 1e-8 * np.abs(matrix).max()
    if (len(matrix) != size or np.abs(matrix - matrix.T).max() > rounding
            or np.linalg.eigvalsh(matrix).min() < -rounding):
        raise ValueError("The matrix is no covariance.")
    return (matrix + matrix.T) / 2


class LatentGaussian:
    """Jointly Gaussian processes read out from one linear latent, with exact information values.

    The latent evolves as ``Z_t = Phi Z_{t-1} + eta_t`` with ``eta ~ N(0, Q)``,
    and each named process reads it through its own matrix with independent
    noise, ``V_t = M_V Z_t + eps_V``. ``Phi`` can couple latent components, so
    one group of latents can drive another (directed influence), a process can
    read a latent of its own (private memory), and components can have
    different timescales. :meth:`shared` builds the common case of one latent
    of ``d`` independent AR(1) components shared by every process.

    Parameters
    ----------
    Phi : array_like of shape (d, d)
        Latent dynamics. Every eigenvalue must lie inside the unit circle for a
        stationary latent.
    proj : dict of str to array_like
        Each process's readout matrix ``M_V``, of shape ``(n_channels, d)``,
        keyed by name in the order the processes are stacked.
    noise : float or dict of str to float or array_like, optional
        Observation-noise standard deviation: one value for every channel, or
        per process a value or one per channel. Defaults to 1.0.
    Q : array_like of shape (d, d), optional
        Covariance of the latent innovations. Defaults to the identity. It can be singular.

    Attributes
    ----------
    n_channels : dict of str to int
        Channels of each process.
    names : tuple of str
        Process names, in order.
    d : int
        Latent dimensionality.
    Sigma_Z : ndarray
        Stationary covariance of the latent.
    phi, tau : float
        Memory per bin of the slowest latent mode (the spectral radius of
        ``Phi``) and its correlation time ``-1 / log(phi)`` in bins.

    Examples
    --------
    >>> from neural_mi.generators import LatentGaussian
    >>> oracle = LatentGaussian.shared(n_channels={'x': 8, 'y': 8}, latent_dim=2, phi=0.9)
    >>> ais = oracle.exact(A=[('x', s) for s in range(-10, 0)], B=[('x', 0)])
    >>> samples = oracle.sample(n_samples=20000, seed=0)
    >>> samples['x'].shape
    (20000, 8)
    """

    def __init__(self, Phi, proj: Dict[str, np.ndarray], noise=1.0, Q=None):
        if not isinstance(proj, Mapping):
            raise TypeError(wrong_value("LatentGaussian(proj=...)", proj, "a dictionary of matrices"))
        if not proj:
            raise ValueError(wrong_value("LatentGaussian(proj=...)", proj, "a dictionary with at least one matrix"))
        self.Phi = _computed("LatentGaussian(Phi=...)", Phi, "a square matrix of finite numbers", lambda: _matrix(Phi))
        self.d = self.Phi.shape[0]
        self.Q = np.eye(self.d) if Q is None else _computed(
            "LatentGaussian(Q=...)", Q, f"a symmetric matrix of finite numbers of shape ({self.d}, {self.d}) without a "
            f"negative eigenvalue", lambda: _covariance(Q, self.d))
        self.phi = float(np.max(np.abs(np.linalg.eigvals(self.Phi))))
        if self.phi >= 1.0:
            raise ValueError(wrong_value("LatentGaussian(Phi=...)", Phi, "a matrix with a spectral radius below 1, as "
                                         "a stationary latent needs") + f" Its spectral radius is {self.phi:.3g}.")
        self.tau = -1.0 / np.log(self.phi) if self.phi > 0 else 0.0
        self.proj = OrderedDict((v, _computed(
            f"LatentGaussian(proj=...) for {v!r}", m, f"a matrix of finite numbers of shape (n_channels, {self.d})",
            lambda: _matrix(m, self.d))) for v, m in proj.items())
        self.n_channels = OrderedDict((v, m.shape[0]) for v, m in self.proj.items())
        self.names = tuple(self.n_channels)
        if isinstance(noise, Mapping):
            missing = set(self.names) - set(noise)
            if missing:
                raise ValueError(wrong_value("LatentGaussian(noise=...)", noise, "a number or a dictionary with an "
                                             "entry for every process")
                                 + f" It has no entry for {listed_as([repr(v) for v in self.names if v in missing])}.")
            place = Place("LatentGaussian(noise=...) has no process `{name}`.",
                          tuple(v for v in self.names if isinstance(v, str)),
                          f"The processes are {listed_as([repr(v) for v in self.names])}.")
            for v in noise:
                if v not in self.names:
                    raise name_error(place, v)
            self.noise = {v: noise[v] for v in self.names}
        else:
            self.noise = {v: noise for v in self.names}
        self.Sigma_Z = solve_discrete_lyapunov(self.Phi, self.Q)

        # Every process stacked into one set of channels, for channel-level specs and the infinite past.
        self._C = np.vstack(list(self.proj.values()))
        self._r = np.concatenate([_computed(
            f"LatentGaussian(noise=...) for {v!r}", self.noise[v],
            f"a number with a finite square or an array of such numbers of shape ({n},)",
            lambda: np.broadcast_to(np.asarray(self.noise[v], dtype=float) ** 2, (n,)))
            for v, n in self.n_channels.items()])
        # Copies, so that a later change of an array of the caller does not move the data away from the exact value.
        self.noise = {v: np.asarray(std, dtype=float).copy() for v, std in self.noise.items()}
        bounds = np.cumsum([0, *self.n_channels.values()])
        self._index = {v: np.arange(lo, hi) for v, lo, hi in zip(self.names, bounds[:-1], bounds[1:])}
        for v, channels in self._index.items():
            # A whole number names a channel, so a process can have it as its name only where the two are the same.
            if not isinstance(v, str) and channels.tolist() != [v]:
                check_value("The name of a process", {'type': str, 'reason': "A whole number names a channel."}, v)

    @classmethod
    def shared(cls, n_channels: Optional[Dict[str, int]] = None, latent_dim: int = 2, phi: float = 0.9,
               noise=1.0, coupling: float = 1.0, seed: Optional[int] = 0) -> 'LatentGaussian':
        """Processes sharing one latent of ``latent_dim`` independent AR(1) components with memory ``phi``.

        Parameters
        ----------
        n_channels : dict of str to int, optional
            Number of channels of each process, keyed by name. Defaults to
            ``{'x': 8, 'y': 8}``. Add a third entry (conventionally ``'w'``) for
            interaction information or conditional transfer entropy. Both need a
            third process to be defined at all.
        latent_dim : int, optional
            Dimensionality of the shared latent, so the true number of shared
            factors. Defaults to 2.
        phi : float, optional
            AR(1) coefficient of the latent, between -1 and 1. Its size sets the correlation
            timescale ``tau = -1 / log(|phi|)``, so ``phi=0.9`` gives roughly 9.5
            bins. With a negative value the latent tends to change its sign from bin to bin. Defaults to 0.9.
        noise : float or dict of str to float, optional
            Observation-noise standard deviation, either one value shared by all
            processes or one per process. Defaults to 1.0.
        coupling : float, optional
            Scales every projection matrix. Larger values raise the mutual
            information without changing the timescale. Defaults to 1.0.
        seed : int or None, optional
            Seeds the projection matrices. Defaults to 0. None draws fresh randomness.
        """
        name = 'LatentGaussian.shared'
        if n_channels is None:
            n_channels = {'x': 8, 'y': 8}
        if not isinstance(n_channels, Mapping):
            raise TypeError(wrong_value(f"{name}(n_channels=...)", n_channels, "a dictionary of whole numbers"))
        if not n_channels:
            raise ValueError(wrong_value(f"{name}(n_channels=...)", n_channels,
                                         "a dictionary with at least one process"))
        n_channels = {v: _value(f"{name}(n_channels=...) for {v!r}", _COUNT, n) for v, n in n_channels.items()}
        latent_dim, phi = _checked(name, latent_dim=(latent_dim, _AT_LEAST_ONE), phi=(phi, _LATENT_MEMORY))
        rng = _stream(name, seed)
        proj = {v: _computed(f"{name}(coupling=...)", coupling, "a finite number", lambda: (
            _number(coupling) * rng.normal(size=(n, latent_dim)) / np.sqrt(latent_dim)).reshape(n, latent_dim))
            for v, n in n_channels.items()}
        return cls(phi * np.eye(latent_dim), proj, noise)

    # ------------------------------------------------------------------
    # covariance machinery
    # ------------------------------------------------------------------
    def snr(self, name: str) -> np.ndarray:
        """Per-channel signal-to-noise ratio of one process.

        Channel ``c`` of process ``V`` has latent-driven variance
        ``[M_V Sigma_Z M_V^T]_cc`` and observation-noise variance ``s_V^2``,
        and this returns their ratio for every channel. Random projections let
        channels of the same process differ by orders of magnitude in how much
        of the latent they carry.

        Returns
        -------
        ndarray
            One ratio per channel, of shape ``(n_channels,)``. Infinite where
            the process was given zero observation noise.
        """
        channels = self._channels(name)
        signal = np.einsum('ij,jk,ik->i', self._C[channels], self.Sigma_Z, self._C[channels])
        with np.errstate(divide='ignore'):
            return np.where(self._r[channels] == 0.0, np.inf, signal / self._r[channels])

    def _channels(self, process) -> np.ndarray:
        """The stacked channels of a process name or of channel indices. A negative index counts from the end."""
        if isinstance(process, str):
            check_value("A process of LatentGaussian", {'type': str, 'choices': list(self.names)}, process)
            return self._index[process]
        n = len(self._r)
        entry = {'type': int, 'min': -n, 'max': n - 1, 'reason': f"The processes stack {n} channels."}
        indices = np.atleast_1d(np.asarray(process, dtype=object)).tolist()
        return np.array([_value("A channel of LatentGaussian", entry, i) for i in indices], dtype=int) % max(n, 1)

    def _pairs(self, group: str, spec: Spec) -> List[Tuple[np.ndarray, int]]:
        """The pairs of the group ``group`` of :meth:`exact`, each with its stacked channels and its offset."""
        try:
            pairs = [(process, offset) for process, offset in spec]
        except (TypeError, ValueError):
            raise TypeError(wrong_value(f"LatentGaussian.exact({group}=...)", spec,
                                        "a list of (process, offset) pairs")) from None
        place = f"An offset of LatentGaussian.exact({group}=...)"
        return [(self._channels(process), _value(place, OFFSET, offset)) for process, offset in pairs]

    def _latent_cov(self, lag: int) -> np.ndarray:
        """``E[Z_t Z_{t+lag}^T]``."""
        power = np.linalg.matrix_power(self.Phi, abs(lag))
        return self.Sigma_Z @ power.T if lag >= 0 else power @ self.Sigma_Z

    def _cov_from_spec(self, spec: Spec) -> np.ndarray:
        items = [(self._channels(v), o) for (v, o) in spec]
        rows = []
        for (c1, o1) in items:
            row = []
            for (c2, o2) in items:
                block = self._C[c1] @ self._latent_cov(o2 - o1) @ self._C[c2].T
                if o1 == o2:
                    block = block + (c1[:, None] == c2[None, :]) * self._r[c1][:, None]
                row.append(block)
            rows.append(np.hstack(row))
        return np.vstack(rows)

    def _width(self, spec: Spec) -> int:
        return sum(len(self._channels(v)) for (v, _) in spec)

    # ------------------------------------------------------------------
    # the primitive
    # ------------------------------------------------------------------
    def exact(self, A: Spec, B: Spec, C: Spec = ()) -> float:
        """Exact ``I(A; B | C)`` in bits.

        Each of ``A``, ``B`` and ``C`` is a sequence of ``(process, offset)``
        pairs, where offset is measured in time bins relative to a common
        reference. Negative offsets are past, zero is present, positive is
        future. A process is a name, or channel indices into the processes
        stacked in order, to pick single channels. A channel appears at most
        once at each offset. An empty ``C`` gives the unconditional ``I(A; B)``.

        Every named quantity in the taxonomy is this function under a different
        offset pattern. Active information storage is
        ``exact(A=[('x', -k)..('x', -1)], B=[('x', 0)])``; transfer entropy
        from x to y is the same A with ``B=[('y', 0)]`` and
        ``C=[('y', -k)..('y', -1)]``.

        Parameters
        ----------
        A, B : sequence of (str or int or array_like, int)
            The two groups whose shared information is measured.
        C : sequence of (str or int or array_like, int), optional
            The conditioning group. Empty by default.

        Returns
        -------
        float
            Mutual information in bits.
        """
        A, B, C = self._pairs('A', A), self._pairs('B', B), self._pairs('C', C)
        for group, pairs in (('A', A), ('B', B)):
            if not pairs:
                raise ValueError(wrong_value(f"LatentGaussian.exact({group}=...)", pairs,
                                             "a list of at least one (process, offset) pair"))
        _refuse_repeats("LatentGaussian.exact() reads one channel twice at one offset.", {'A': A, 'B': B, 'C': C})

        spec = A + B + C
        cov = self._cov_from_spec(spec)
        noise = np.concatenate([self._r[channels] for channels, _ in spec])
        w_a, w_b = self._width(A), self._width(B)
        idx_a = np.arange(w_a)
        idx_b = np.arange(w_a, w_a + w_b)
        idx_c = np.arange(w_a + w_b, cov.shape[0])

        def logdet(idx):
            return 0.0 if len(idx) == 0 else _slogdet(cov[np.ix_(idx, idx)], noise[idx])

        return (logdet(np.r_[idx_a, idx_c]) + logdet(np.r_[idx_b, idx_c])
                - logdet(idx_c) - logdet(np.r_[idx_a, idx_b, idx_c])) / (2.0 * LN2)

    # ------------------------------------------------------------------
    # named conveniences
    # ------------------------------------------------------------------
    def storage_transfer(self, target, sources, k: Optional[int] = None) -> Tuple[float, float]:
        """Active information storage of ``target`` and transfer entropy from ``sources`` into it, in bits.

        Both are per step, from ``k`` bins of history, or from the infinite past
        when ``k`` is None. The infinite-past values come from the steady-state
        Kalman filter: storage is ``log det Var(target) - log det E_own`` and
        transfer ``log det E_own - log det E_joint``, halved and in bits, where
        ``E`` is the one-step prediction error of the target given its own past,
        or its past and the sources' past. ``target`` and ``sources`` are
        process names or channel indices, as in :meth:`exact`, without a
        channel in common.
        """
        tgt, src = self._channels(target), self._channels(sources)
        _refuse_repeats(f"LatentGaussian.storage_transfer() reads target={target!r} and sources={sources!r}.",
                        {'target': [(tgt, None)], 'sources': [(src, None)]})
        if k is not None:
            k = _value("LatentGaussian.storage_transfer(k=...)", _AT_LEAST_ONE, k)
            own = [(tgt, -j) for j in range(1, k + 1)]
            return (self.exact(own, [(tgt, 0)]),
                    self.exact([(src, -j) for j in range(1, k + 1)], [(tgt, 0)], own))
        variance = self._C[tgt] @ self.Sigma_Z @ self._C[tgt].T + np.diag(self._r[tgt])
        own = self._innovation(tgt)
        joint = self._innovation(np.r_[tgt, src])[:len(tgt), :len(tgt)]
        noise = self._r[tgt]
        return ((_slogdet(variance, noise) - _slogdet(own, noise)) / (2.0 * LN2),
                (_slogdet(own, noise) - _slogdet(joint, noise)) / (2.0 * LN2))

    def _innovation(self, channels: np.ndarray) -> np.ndarray:
        """One-step prediction-error covariance of ``channels`` given their whole joint past."""
        C, R = self._C[channels], np.diag(self._r[channels])
        # The solver can return numbers for channels with a singular covariance, so the covariance is checked first.
        _slogdet(C @ self.Sigma_Z @ C.T + R, self._r[channels])
        try:
            P = solve_discrete_are(self.Phi.T, C.T, self.Q, R)
        except np.linalg.LinAlgError:
            raise _singular() from None
        return C @ P @ C.T + R

    def block_mi(self, w: int, a=None, b=None) -> float:
        """Exact ``I(A_1^w; B_1^w)`` in bits, the extensive block quantity.

        Grows without bound as ``w`` increases, approaching ``rate * w + b``.
        Use :meth:`affine_fit` to recover the slope and intercept. ``a`` and
        ``b`` are process names or channel indices, as in :meth:`exact`,
        without a channel in common. They default to the first and the second
        process.
        """
        w = _value("LatentGaussian.block_mi(w=...)", _AT_LEAST_ONE, w)
        a, b = self._default_pair('block_mi', a, b)
        offsets = range(w)
        return self.exact(A=[(a, o) for o in offsets], B=[(b, o) for o in offsets])

    def mi_rate(self, a=None, b=None, n_omega: int = 4096) -> float:
        """Exact information rate in bits per bin, via the coherence integral.

        This is the intensive counterpart of :meth:`block_mi`, and equals the
        slope that :meth:`affine_fit` recovers. The spectral density of the
        latent is ``H Q H^*`` with ``H = (I - Phi e^{-i omega})^{-1}``. Exact up
        to quadrature, so ``n_omega`` controls the only approximation in this
        class. ``a`` and ``b`` are those of :meth:`block_mi`.
        """
        n_omega = _value("LatentGaussian.mi_rate(n_omega=...)", _AT_LEAST_ONE, n_omega)
        a, b = self._default_pair('mi_rate', a, b)
        ia, ib = self._channels(a), self._channels(b)
        Ca, Cb = self._C[ia], self._C[ib]
        r_a, r_b = self._r[ia], self._r[ib]
        noise_a, noise_b = np.diag(r_a), np.diag(r_b)
        omega = np.linspace(-np.pi, np.pi, n_omega, endpoint=False)
        eye = np.eye(self.d)
        vals = np.empty(n_omega)
        for i, w in enumerate(omega):
            H = np.linalg.inv(eye - self.Phi * np.exp(-1j * w))
            S = H @ self.Q @ H.conj().T
            Saa = Ca @ S @ Ca.T + noise_a
            Sbb = Cb @ S @ Cb.T + noise_b
            Sab = Ca @ S @ Cb.T
            joint = np.block([[Saa, Sab], [Sab.conj().T, Sbb]])
            vals[i] = _slogdet(Saa, r_a) + _slogdet(Sbb, r_b) - _slogdet(joint, np.r_[r_a, r_b])
        # The integrand has the period 2 pi, so the trapezoid rule over one period is the mean of the values.
        return float(vals.mean() / 2 / LN2)

    def affine_fit(self, w_lo: int, w_hi: int, a=None, b=None) -> Tuple[float, float]:
        """Fit ``block_mi(w) = rate * w + intercept`` over ``[w_lo, w_hi]``.

        The slope converges to :meth:`mi_rate` and the intercept to the
        subextensive part of the block MI. Fit well away from ``w=1``, where
        edge effects still dominate. ``a`` and ``b`` are those of
        :meth:`block_mi`.

        Returns
        -------
        tuple of (float, float)
            Slope in bits per bin, and intercept in bits.
        """
        w_lo, w_hi = _checked('LatentGaussian.affine_fit', w_lo=(w_lo, _AT_LEAST_ONE), w_hi=(w_hi, _AT_LEAST_ONE))
        if w_hi <= w_lo:
            raise ValueError(wrong_value("LatentGaussian.affine_fit(w_hi=...)", w_hi,
                                         f"a whole number above w_lo, which is {w_lo}") + " A line needs two widths.")
        a, b = self._default_pair('affine_fit', a, b)
        widths = np.arange(w_lo, w_hi + 1)
        values = np.array([self.block_mi(int(w), a, b) for w in widths])
        slope, intercept = np.polyfit(widths, values, 1)
        return float(slope), float(intercept)

    def _default_pair(self, function: str, a, b):
        """The groups ``a`` and ``b`` of a call of ``function``. The first process stands for ``a`` and the second for
        ``b`` where the call leaves them out."""
        note = ''
        if a is None or b is None:
            if len(self.names) < 2:
                raise ValueError(
                    "This oracle defines a single process and has no pair to "
                    "measure. Name two processes or pass a and b explicitly."
                )
            a = a if a is not None else self.names[0]
            b = b if b is not None else self.names[1]
            note = " The first process stands for `a` and the second for `b` where a call leaves them out."
        _refuse_repeats(f"LatentGaussian.{function}() reads a={a!r} and b={b!r}.{note}",
                        {'a': [(self._channels(a), None)], 'b': [(self._channels(b), None)]})
        return a, b

    # ------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------
    def sample(self, n_samples: int, burn: int = 500, return_latents: bool = False, seed: Optional[int] = 0):
        """Draw ``n_samples`` time steps from the model.

        Parameters
        ----------
        n_samples : int
            Number of time steps to return.
        burn : int, optional
            Latent steps discarded so the returned series starts stationary.
            Defaults to 500.
        return_latents : bool, optional
            If True, also return the latent that drove the sample. Defaults to
            False.
        seed : int or None, optional
            Seeds the draws of the latent and of the noise. They have a random stream of their own, so they share no
            random number with the projections of a model that was built from the same seed. The projections are fixed
            when the model is built. Defaults to 0. None draws fresh randomness.

        Returns
        -------
        dict of str to ndarray
            One array per process, each of shape ``(n_samples, n_channels)``, the
            samples-first convention the library's processors expect.

        ndarray, optional
            The latent ``Z``, of shape ``(n_samples, d)``, only if ``return_latents=True``.
        """
        n_samples, burn = _checked('LatentGaussian.sample', n_samples=(n_samples, _COUNT), burn=(burn, _COUNT))
        rng = _stream('LatentGaussian.sample', seed, child=True)
        try:
            root = np.linalg.cholesky(self.Q)
        except np.linalg.LinAlgError:
            # A singular Q has no Cholesky factor, so the root comes from its eigenvectors.
            values, vectors = np.linalg.eigh(self.Q)
            root = vectors * np.sqrt(np.clip(values, 0.0, None))
        z = rng.multivariate_normal(np.zeros(self.d), self.Sigma_Z)
        eta = rng.normal(size=(n_samples + burn, self.d)) @ root.T
        latent = np.empty((n_samples + burn, self.d))
        for t in range(n_samples + burn):
            z = self.Phi @ z + eta[t]
            latent[t] = z
        latent = latent[burn:]
        observed = {v: (latent @ self.proj[v].T
                        + self.noise[v] * rng.normal(size=(n_samples, n)))
                    for v, n in self.n_channels.items()}
        if return_latents:
            return observed, latent
        return observed


def generate_shared_latent_gaussian(n_samples: int = 20000, n_channels: Optional[Dict[str, int]] = None,
                                    latent_dim: int = 2, phi: float = 0.9, noise=1.0,
                                    coupling: float = 1.0, return_latents: bool = False,
                                    seed: Optional[int] = 0):
    """Sample from :meth:`LatentGaussian.shared` and return the oracle with it.

    A convenience for the common case of wanting data and its exact values
    together. Equivalent to building the oracle and calling
    :meth:`~LatentGaussian.sample`.

    Parameters
    ----------
    n_samples : int, optional
        Number of time steps to sample. Defaults to 20000.
    n_channels, latent_dim, phi, noise, coupling : optional
        The arguments of :meth:`LatentGaussian.shared`.
    return_latents : bool, optional
        If True, append the shared latent to the returned tuple. Defaults to
        False.
    seed : int or None, optional
        Seeds the projection matrices and the draw of the samples. Defaults to 0. None draws fresh randomness.

    Returns
    -------
    tuple of (dict, LatentGaussian)
        The sampled processes keyed by name, and the oracle that generated
        them, so any exact value can be queried afterwards. With
        ``return_latents=True`` the shared latent follows as a third element,
        of shape ``(n_samples, latent_dim)``.
    """
    with _refusals_name('generate_shared_latent_gaussian'):
        oracle = LatentGaussian.shared(n_channels=n_channels, latent_dim=latent_dim, phi=phi, noise=noise,
                                       coupling=coupling, seed=seed)
        data, latent = oracle.sample(n_samples, seed=seed, return_latents=True)
    return (data, oracle, latent) if return_latents else (data, oracle)


# ---------------------------------------------------------------------------
# Closed-form generators
#
# Each of these fixes the mutual information by construction, so a sample
# comes with the number an estimator is supposed to recover. The windowed
# pair report the *observed* MI, computed from the SNR, instead of the
# latent MI they were built from.
# ---------------------------------------------------------------------------

def mi_to_rho(n_channels: int, mi: float) -> float:
    """Calculates the correlation coefficient `rho` for a given MI and number of channels.

    This function is used for generating correlated Gaussian variables with a
    pre-defined mutual information. The formula is derived from the analytical
    expression for MI between two multivariate Gaussian variables.

    Parameters
    ----------
    n_channels : int
        The number of channels of each Gaussian variable.
    mi : float
        The desired mutual information in bits.

    Returns
    -------
    float
        The corresponding correlation coefficient `rho`.
    """
    for name, value, entry in (('n_channels', n_channels, {**_POSITIVE, 'infinite': True}), ('mi', mi, _INFORMATION)):
        for number in value.ravel().tolist() if isinstance(value, (np.ndarray, torch.Tensor)) else [value]:
            check_value(f"mi_to_rho({name}=...)", entry, number)
    # Convert MI from bits to nats for the formula
    mi_nats = mi * LN2
    return np.sqrt(1 - np.exp(-2.0 / n_channels * mi_nats))


def generate_correlated_gaussians(
    n_samples: int, n_channels: int, mi: float, use_torch: bool = False, seed: Optional[int] = 0
) -> Tuple[Any, Any, float]:
    """Two correlated multivariate Gaussian datasets, with their exact mutual information.

    Each channel of X is correlated with the same channel of Y, so the mutual information of the pair has a
    closed form. The correlation is chosen so that the mutual information equals ``mi``.

    Parameters
    ----------
    n_samples : int
        The number of samples to generate.
    n_channels : int
        The number of channels of each dataset.
    mi : float
        The ground truth mutual information in bits.
    use_torch : bool, optional
        Return ``torch.Tensor`` instead of ``np.ndarray``. Defaults to False.
    seed : int or None, optional
        Seeds the draws. Defaults to 0. None draws fresh randomness.

    Returns
    -------
    x : array of shape (n_samples, n_channels)
    y : array of shape (n_samples, n_channels)
    exact : float
        The mutual information ``I(X; Y)`` in bits, the argument ``mi``.
    """
    name = 'generate_correlated_gaussians'
    n_samples, n_channels, mi = _checked(
        name, n_samples=(n_samples, _COUNT), n_channels=(n_channels, _AT_LEAST_ONE), mi=(mi, _INFORMATION))
    rho = mi_to_rho(n_channels, mi)
    mean = np.zeros(2 * n_channels)
    cov = np.eye(2 * n_channels)
    cov[n_channels:, :n_channels] = np.eye(n_channels) * rho
    cov[:n_channels, n_channels:] = np.eye(n_channels) * rho
    
    data = _stream(name, seed).multivariate_normal(mean, cov, size=n_samples)
    x = data[:, :n_channels]
    y = data[:, n_channels:]
    
    if use_torch:
        return torch.from_numpy(x).float(), torch.from_numpy(y).float(), float(mi)
    return x, y, float(mi)


def _window_times(function: str, window_size: int, sample_rate: Any) -> np.ndarray:
    """The times of the samples of a window in seconds."""
    return _computed(f"{function}(sample_rate=...)", sample_rate, "a number other than 0",
                     lambda: np.broadcast_to(np.arange(window_size) / _number(sample_rate), (window_size,)))


def _phase(function: str, name: str, frequency: Any, times: np.ndarray) -> np.ndarray:
    """The phase of a carrier at ``times``. The argument ``name`` of ``function`` gives its ``frequency`` in Hz."""
    return _computed(f"{function}({name}=...)", frequency, "a finite number",
                     lambda: np.broadcast_to(2.0 * np.pi * _number(frequency) * times, times.shape))


def _noise_std(function: str, snr: Any) -> float:
    """The standard deviation ``1 / snr`` of the noise of the windows. One above 1e37 can give noise that float32 does
    not hold."""
    number = _number(snr)
    if not isinstance(number, numbers.Real) or not abs(number) >= 1e-37:
        raise ValueError(wrong_value(f"{function}(snr=...)", snr, "a number with an absolute value of at least 1e-37")
                         + " The noise of the windows has the standard deviation 1 / snr.")
    return 1.0 / number


def _observed_mi(latent_mi: float, v_sq: float, noise_std: float) -> float:
    """The mutual information of one channel of two windows in bits. The latents of the two windows share ``latent_mi``
    bits and scale a carrier with the squared norm ``v_sq``. ``noise_std`` is the standard deviation of the noise of
    each sample."""
    # 1 - rho_obs^2 is the sum of a term of the latents and a term of the noise. The difference itself loses its digits
    # near a correlation of 1.
    lack, noise_var = 2.0 ** (-2.0 * latent_mi), float(noise_std) ** 2
    share = noise_var / (v_sq + noise_var) if v_sq else 1.0
    with np.errstate(divide='ignore'):
        return 0.5 * np.log2(1.0 / np.float64(lack + (1.0 - lack) * share * (2.0 - share)))


def generate_windowed_oscillatory(
    n_windows: int,
    n_channels: int = 1,
    window_size: int = 256,
    f_carrier_hz: float = 10.0,
    sample_rate: float = 512.0,
    latent_mi: float = 1.0,
    snr: float = 3.0,
    seed: Optional[int] = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate IID windows of amplitude-modulated oscillations with known MI.

    Each window pair ``(X[i], Y[i])`` shares a scalar latent amplitude drawn
    from correlated Gaussians.  The observable is:

        X[i, ch, t] = z_x[i] * sin(2π f t / fs) + ε_t

    The MI between X and Y is analytically computable from the SNR:

        ρ_obs = ρ_latent * v² / (v² + σ²)
        I_obs = −½ log₂(1 − ρ_obs²) per channel

    where v is the norm of the carrier and σ = 1 / snr is the standard deviation of the noise.

    Parameters
    ----------
    n_windows : int
        Number of independent windows.
    n_channels : int, optional
        Number of channels. Defaults to 1.
    window_size : int, optional
        Number of samples per window. Defaults to 256.
    f_carrier_hz : float, optional
        Carrier frequency in Hz. Defaults to 10.0.
    sample_rate : float, optional
        Sampling rate in Hz. Defaults to 512.0.
    latent_mi : float, optional
        Desired MI in bits between the scalar latents. Defaults to 1.0.
    snr : float, optional
        Signal amplitude relative to noise std. Defaults to 3.0.
    seed : int or None, optional
        Seeds the latents and the noise. Defaults to 0. None draws fresh randomness.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        ``(X, Y, exact)`` where X and Y have shape
        ``(n_windows, n_channels, window_size)`` and ``exact`` is in bits.
    """
    name = 'generate_windowed_oscillatory'
    n_windows, n_channels, window_size, latent_mi = _checked(
        name, n_windows=(n_windows, _COUNT), n_channels=(n_channels, _COUNT), window_size=(window_size, _COUNT),
        latent_mi=(latent_mi, _INFORMATION))
    t, noise_std = _window_times(name, window_size, sample_rate), _noise_std(name, snr)
    carrier = np.sin(_phase(name, 'f_carrier_hz', f_carrier_hz, t))  # (window_size,)
    v_sq = float(np.dot(carrier, carrier))             # ||v||²

    rho = mi_to_rho(1, latent_mi)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    _rng = _stream(name, seed)
    latents = _rng.multivariate_normal([0.0, 0.0], cov, size=(n_windows, n_channels))
    z_x = latents[:, :, 0]  # (n_windows, n_channels), independent per channel
    z_y = latents[:, :, 1]  # (n_windows, n_channels)

    X = z_x[:, :, None] * carrier[None, None, :]      # (n_windows, n_channels, window_size)
    Y = z_y[:, :, None] * carrier[None, None, :]
    X = X + noise_std * _rng.standard_normal(X.shape)
    Y = Y + noise_std * _rng.standard_normal(Y.shape)

    exact = float(n_channels * _observed_mi(latent_mi, v_sq, noise_std)) if n_channels else 0.0

    return X.astype(np.float32), Y.astype(np.float32), exact


def generate_windowed_multichannel(
    n_windows: int,
    n_channels: int = 8,
    window_size: int = 200,
    f_min_hz: float = 4.0,
    f_max_hz: float = 40.0,
    sample_rate: float = 500.0,
    latent_mi: float = 0.5,
    snr: float = 3.0,
    seed: Optional[int] = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate IID multi-channel windows where each channel has a different carrier.

    Channel ``c`` uses carrier frequency
    ``f_c = f_min + c * (f_max - f_min) / (n_channels - 1)``.
    Per-channel latent pairs ``(z_{x,c}, z_{y,c})`` are drawn
    independently for each channel from correlated Gaussians with MI ``latent_mi``.
    Total observable MI = sum of per-channel observable MIs.

    Each channel's MI lives at a different frequency, so this is useful for
    validating estimator behaviour on multi-channel data where naively mixing
    channels would create cross-channel interference.

    Parameters
    ----------
    n_windows : int
        Number of independent windows.
    n_channels : int, optional
        Number of channels. Defaults to 8.
    window_size : int, optional
        Number of samples per window. Defaults to 200.
    f_min_hz : float, optional
        Carrier frequency for channel 0 in Hz. Defaults to 4.0.
    f_max_hz : float, optional
        Carrier frequency for the last channel in Hz. Defaults to 40.0. A
        single channel has the frequency ``f_min_hz``.
    sample_rate : float, optional
        Sampling rate in Hz. Defaults to 500.0.
    latent_mi : float, optional
        Desired MI per channel in bits. Defaults to 0.5.
    snr : float, optional
        Signal amplitude relative to noise std. Defaults to 3.0.
    seed : int or None, optional
        Seeds the latents and the noise. Defaults to 0. None draws fresh randomness.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        ``(X, Y, exact)`` where X and Y have shape
        ``(n_windows, n_channels, window_size)`` and ``exact`` is total bits.
    """
    name = 'generate_windowed_multichannel'
    n_windows, n_channels, window_size, latent_mi = _checked(
        name, n_windows=(n_windows, _COUNT), n_channels=(n_channels, _COUNT), window_size=(window_size, _COUNT),
        latent_mi=(latent_mi, _INFORMATION))
    f_min_hz, f_max_hz = _number(f_min_hz), _number(f_max_hz)
    if n_channels == 1:
        if not np.array_equal(f_max_hz, f_min_hz):
            _warn_unread(generate_windowed_multichannel, "two or more channels only", f_max_hz=f_max_hz)
        f_max_hz = f_min_hz
    t, noise_std = _window_times(name, window_size, sample_rate), _noise_std(name, snr)
    for argument, frequency in (('f_min_hz', f_min_hz), ('f_max_hz', f_max_hz)):
        _phase(name, argument, frequency, t)
    rho = mi_to_rho(1, latent_mi)

    n_ch = max(n_channels, 2)
    _rng = _stream(name, seed)
    freqs = [f_min_hz + c * (f_max_hz - f_min_hz) / (n_ch - 1) for c in range(n_channels)]

    X = np.zeros((n_windows, n_channels, window_size), dtype=np.float32)
    Y = np.zeros((n_windows, n_channels, window_size), dtype=np.float32)
    total_mi = 0.0

    for c, fc in enumerate(freqs):
        carrier = np.sin(2.0 * np.pi * fc * t)
        v_sq = float(np.dot(carrier, carrier))
        cov = np.array([[1.0, rho], [rho, 1.0]])
        latents = _rng.multivariate_normal([0.0, 0.0], cov, size=n_windows)
        z_x, z_y = latents[:, 0], latents[:, 1]
        X[:, c, :] = (z_x[:, None] * carrier[None, :] +
                      noise_std * _rng.standard_normal((n_windows, window_size)))
        Y[:, c, :] = (z_y[:, None] * carrier[None, :] +
                      noise_std * _rng.standard_normal((n_windows, window_size)))
        total_mi += _observed_mi(latent_mi, v_sq, noise_std)

    return X, Y, float(total_mi)


def generate_nonlinear_from_latent(
    n_samples: int, n_channels: int, latent_dim: int, mi: float,
    hidden_dim: int = 64, use_torch: bool = False, return_latents: bool = False,
    seed: Optional[int] = 0
) -> tuple:
    """Generates two nonlinearly related datasets from two correlated latents.

    Two Gaussian latents `z_x` and `z_y` of low dimension are first generated.
    The observed variable `x` is then created as a nonlinear projection of
    `z_x`, and `y` as another one of `z_y`. No noise is added.

    Parameters
    ----------
    n_samples : int
        The number of samples to generate.
    n_channels : int
        The number of channels of each of the observed variables `x` and `y`.
    latent_dim : int
        The dimensionality of each latent.
    mi : float
        The ground truth MI between the latent variables Z_x and Z_y in bits.
    hidden_dim : int, optional
        The hidden dimension of the transforming MLPs. Defaults to 64.
    use_torch : bool, optional
        Return ``torch.Tensor`` instead of ``np.ndarray``. Defaults to False.
    return_latents : bool, optional
        If True, also return the latents `(z_x, z_y)` used to construct `x`
        and `y`. Defaults to False.
    seed : int or None, optional
        Seeds the latents and the two MLPs. Defaults to 0. None draws fresh randomness.

    Returns
    -------
    x : array of shape (n_samples, n_channels)
    y : array of shape (n_samples, n_channels)
    exact : float
        The mutual information of the two latents in bits, the argument ``mi``. X and Y are functions of the
        latents, so ``I(X; Y)`` cannot exceed it.
    z_x, z_y : arrays of shape (n_samples, latent_dim)
        The two latents, after ``exact``, only with ``return_latents=True``.
    """
    # torch seeds the two MLPs with a whole number of 64 bits.
    n_samples, latent_dim, n_channels, mi, hidden_dim, seed = _checked(
        'generate_nonlinear_from_latent', n_samples=(n_samples, _COUNT), latent_dim=(latent_dim, _AT_LEAST_ONE),
        n_channels=(n_channels, _COUNT), mi=(mi, _INFORMATION), hidden_dim=(hidden_dim, _COUNT),
        seed=(seed, {**_SEED, 'max': 2 ** 64 - 1}))
    z_x, z_y, _ = generate_correlated_gaussians(n_samples, latent_dim, mi, use_torch=True, seed=seed)

    # The two projections are part of the construction, so they are seeded too:
    # without this the "same" call returns different observables every time.
    # They have the device and the dtype of the latents, whatever the defaults of torch are.
    like = {'device': z_x.device, 'dtype': z_x.dtype}
    with _torch_seed(seed):
        mlp_x = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, hidden_dim, **like), torch.nn.Softplus(),
            torch.nn.Linear(hidden_dim, n_channels, **like)
        )
        mlp_y = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, hidden_dim, **like), torch.nn.Softplus(),
            torch.nn.Linear(hidden_dim, n_channels, **like)
        )

    with torch.no_grad():
        x = mlp_x(z_x)
        y = mlp_y(z_y)

    if not use_torch:
        x, y = x.numpy(), y.numpy()
        z_x, z_y = z_x.numpy(), z_y.numpy()
    if return_latents:
        return x, y, float(mi), z_x, z_y
    return x, y, float(mi)


# ---------------------------------------------------------------------------
# Discrete-latent generators
#
# A shared discrete latent is drawn from a known joint pmf, so the pair's mutual
# information is that pmf's, computed exactly. The observable is then built so
# that the latent is recoverable from it and nothing else is shared, which makes
# the pmf value the mutual information of the observables too.
# ---------------------------------------------------------------------------


def symmetric_joint_pmf(n_levels: int, rho: float) -> np.ndarray:
    """Joint pmf over ``n_levels`` x ``n_levels`` with ``rho`` on the diagonal.

    Both marginals are uniform, so ``rho`` alone sets how much the two agree:
    ``rho=1/n_levels`` makes them independent (zero MI) and ``rho -> 1`` makes
    them identical (``log2(n_levels)`` bits).
    """
    n_levels, rho = _checked('symmetric_joint_pmf', n_levels=(n_levels, _LEVELS), rho=(rho, _DIAGONAL))
    p = np.full((n_levels, n_levels), (1.0 - rho) / (n_levels * n_levels - n_levels))
    np.fill_diagonal(p, rho / n_levels)
    return p / p.sum()


def _joint_pmf(value: Any) -> np.ndarray:
    """``value`` as a matrix of probabilities. They sum to 1 up to rounding."""
    p = np.asarray(value, dtype=float)
    if p.ndim != 2 or (p < -1e-8).any() or not np.isclose(p.sum(), 1.0):
        raise ValueError("The array is no joint pmf.")
    return p


def pmf_mi_bits(p: np.ndarray) -> float:
    """Exact mutual information of a joint pmf, in bits."""
    p = _computed("pmf_mi_bits(p=...)", p, "a matrix of probabilities that sum to 1", lambda: _joint_pmf(p))
    px, py = p.sum(1), p.sum(0)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / np.outer(px, py)[nz])).sum())


def generate_spike_pair(n_windows: int = 4000, n_channels: int = 4,
                        window_size: float = 1.0, coding: str = 'count',
                        n_levels: int = 4, rho: float = 0.85,
                        lag_windows: int = 0,
                        counts: Optional[Sequence[int]] = None,
                        count_range: Tuple[int, int] = (2, 9),
                        burst_sd: float = 0.035,
                        seed: Optional[int] = 0):
    """Two spike populations sharing a discrete latent, with exact MI.

    Each window carries a latent level drawn from
    :func:`symmetric_joint_pmf`, and the window's spikes are generated so that
    the level is the only thing the two populations share. The mutual
    information between a window of X and the matching window of Y is therefore
    the pmf's, exactly. The returned value accounts for two cases in which a
    window does not show its level. With ``coding='count'``, levels with the
    same entry of ``counts`` cannot be told apart. With ``coding='timing'``, a
    window in which a population is silent does not show the level of this
    population. ``count_range=(0, high)`` allows such windows.

    Two codings, differing in what carries the information:

    - ``'count'``: the level sets how many spikes the window holds, and the
      times within the window are uniform noise. Information is in the rate.
    - ``'timing'``: the level sets *where* in the window a spike burst falls,
      while the number of spikes is drawn independently for each population and
      so carries nothing. Information is in the timing.

    Whether a padded slot is distinguishable from a real spike
    matters for ``'timing'`` in a way it does not for ``'count'``, so the two
    make different demands of an estimator and of the spike representation.

    .. warning::
       The returned value is the MI **between windows that align with this
       generator's own windows**. The window origin is handled here (a single
       spike at ``t=0`` pins the grid, since spike windowing takes its origin
       from the earliest spike), but the caller still has to match the window
       size and not re-tile::

           x, y, exact = generate_spike_pair(coding='timing', window_size=1.0)
           nmi.mi(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0,
                  training=nmi.Training(use_random_window_offset=False))

       With ``use_random_window_offset`` left on (the default),
       or with a different ``window_size``, an analysis window spans two
       independent latent draws and can carry *more* than the returned value.
       An estimate above it therefore signals an error in the setup. A quick check: the result of this call has
       ``n_windows_built`` equal to ``n_windows - 1``. A recording of spikes ends at its last spike, so the last window
       is not built. Silent windows at the end lower the number further.

       A window can be silent with ``count_range=(0, high)`` or with a 0 in ``counts``. The returned value counts
       such a window, but ``nmi.Spikes`` drops it by default. Pass ``drop_empty_windows=False`` to ``nmi.Spikes``
       for both signals then.

    Parameters
    ----------
    n_windows : int, optional
        Number of windows to generate. Defaults to 4000.
    n_channels : int, optional
        The neurons of each population, one channel for each. Every neuron in a population sees the same
        latent, so more neurons make it easier to read without adding information.
        Defaults to 4.
    window_size : float, optional
        Window duration, in the same units as the returned spike times.
        Defaults to 1.0.
    coding : str, optional
        ``'count'`` or ``'timing'``. Defaults to ``'count'``.
    n_levels : int, optional
        Size of the latent alphabet. Caps the MI at ``log2(n_levels)``.
        Defaults to 4.
    rho : float, optional
        Probability the two populations share the same level. Defaults to 0.85.
    lag_windows : int, optional
        Whole-window delay of Y relative to X. The exact MI is unchanged and sits at this delay instead of at zero.
        The ``lag`` of ``nmi.mi`` has the unit of the spike times, so ``nmi.mi(..., lag=[...])`` should find the peak at
        ``lag_windows * window_size``. Defaults to 0.
    counts : sequence of int, optional
        ``coding='count'`` only: the spike count for each latent level.
        Defaults to ``[2, 5, 8, 11]`` truncated or extended to ``n_levels``.
    count_range : tuple of int, optional
        ``coding='timing'`` only: ``(low, high)`` for the nuisance spike count,
        drawn independently per population so it carries no information. ``high`` is excluded.
        Defaults to ``(2, 9)``.
    burst_sd : float, optional
        ``coding='timing'`` only: burst width as a fraction of the window.
        Defaults to 0.035. The centres of two neighbouring levels are
        ``1 / n_levels`` of a window apart. The returned value is an upper bound
        when the bursts are so wide that the spikes of a window fit two levels.
    seed : int or None, optional
        Defaults to 0. None draws fresh randomness.

    Returns
    -------
    x_spikes : list of np.ndarray
        One sorted array of spike times per neuron.
    y_spikes : list of np.ndarray
        The same for the second population.
    exact : float
        Exact mutual information in bits, per aligned window pair.

    Examples
    --------
    >>> x, y, exact = generate_spike_pair(n_windows=500, coding='count')
    >>> len(x), round(exact, 3)
    (4, 1.152)
    """
    name = 'generate_spike_pair'
    check_value(f"{name}(coding=...)", {'type': str, 'choices': ['count', 'timing']}, coding)
    n_windows, window_size, n_channels, n_levels, rho, lag_windows = _checked(
        name, n_windows=(n_windows, _WHOLE), window_size=(window_size, _POSITIVE),
        n_channels=(n_channels, _AT_LEAST_ONE), n_levels=(n_levels, _LEVELS), rho=(rho, _DIAGONAL),
        lag_windows=(lag_windows, _COUNT))
    if lag_windows >= n_windows:
        raise ValueError(wrong_value(f"{name}(lag_windows=...)", lag_windows,
                                     f"a whole number below n_windows, which is {n_windows}")
                         + " Otherwise no overlapping windows remain.")
    _computed(f"{name}(window_size=...)", window_size,
              "a number that keeps the spike times within the range of float64",
              lambda: n_windows * np.float64(window_size))

    rng = _stream(name, seed)
    pmf = symmetric_joint_pmf(n_levels, rho)
    exact = pmf_mi_bits(pmf)

    flat = rng.choice(pmf.size, size=n_windows, p=pmf.ravel())
    level_x, level_y = np.unravel_index(flat, pmf.shape)

    if coding == 'count':
        _warn_unread(generate_spike_pair, f"{name}(coding='timing') only", count_range=count_range, burst_sd=burst_sd)
        if counts is None:
            base = [2, 5, 8, 11]
            counts = [base[i] if i < len(base) else base[-1] + 3 * (i - len(base) + 1)
                      for i in range(n_levels)]
        counts = np.asarray(_count_list(f"{name}(counts=...)", counts), dtype=int)
        if len(counts) != n_levels:
            raise ValueError(wrong_value(f"{name}(counts=...)", counts.tolist(),
                                         f"a list of one count for each of the {n_levels} levels of n_levels"))
        values, symbol = np.unique(counts, return_inverse=True)
        if len(values) < n_levels:
            # Levels with one spike count cannot be told apart, so their probabilities add up.
            merged = np.zeros((len(values), len(values)))
            np.add.at(merged, (symbol[:, None], symbol[None, :]), pmf)
            exact = pmf_mi_bits(merged)
    else:
        _warn_unread(generate_spike_pair, f"{name}(coding='count') only", counts=counts)
        burst_sd = _value(f"{name}(burst_sd=...)", {'type': float, 'min': 0.0}, burst_sd)
        count_range = _count_list(f"{name}(count_range=...)", count_range)
        if len(count_range) != 2 or count_range[0] >= count_range[1]:
            raise ValueError(wrong_value(f"{name}(count_range=...)", count_range,
                                         "two whole numbers, the first below the second"))
        # A window shows its level unless all neurons of the population are silent in it.
        low, high = count_range
        silent = 1.0 / (high - low) if low == 0 else 0.0
        exact *= (1.0 - silent ** n_channels) ** 2
        centres = (np.arange(n_levels) + 0.5) / n_levels

    def build(levels, window_offset):
        population = []
        for _ in range(n_channels):
            times = []
            for w, lvl in enumerate(levels):
                if coding == 'count':
                    within = np.sort(rng.random(counts[lvl])) * 0.98
                else:
                    n = rng.integers(*count_range)   # nuisance, independent
                    within = np.sort(np.clip(
                        rng.normal(centres[lvl], burst_sd, n), 0.01, 0.99))
                times.append((w + window_offset) * window_size + within * window_size)
            population.append(np.concatenate(times) if times else np.array([]))
        return population

    x_pop = build(level_x, 0)
    y_pop = build(level_y, lag_windows)

    # Pin the window grid to zero. Spike windowing takes its origin from the
    # earliest spike in the data (SpikeWindowDataset.get_temporal_extent), which
    # otherwise lands mid-window and makes every analysis window straddle two of
    # the windows built here, spanning two independent latent draws. One spike
    # at t=0 in the first train of each population fixes the origin; against
    # n_windows * n_channels windows of content its own contribution is
    # negligible, and without it the returned MI is not the quantity being
    # estimated.
    x_pop[0] = np.concatenate([[0.0], x_pop[0]])
    y_pop[0] = np.concatenate([[0.0], y_pop[0]])

    # Y is emitted `lag_windows` later, so X's window w pairs with Y's w + lag.
    return x_pop, y_pop, exact


def generate_xor_pair(n_samples: int, noise: float = 0.1, use_torch: bool = False,
                      seed: Optional[int] = 0):
    """The XOR synergy problem, with exact mutual information.

    ``X = (x1, x2)`` are independent fair bits and ``Y = (x1 XOR x2) + N(0, noise)``.
    Neither bit alone says anything about ``Y``, so ``I(x1; Y) = I(x2; Y) = 0``
    exactly. The pair determines it together. The information is purely synergistic
    and cannot be found one variable at a time.

    The returned MI is the 1 bit of ``x1 XOR x2`` minus the entropy that this bit
    has once ``Y`` is known. That entropy is an average over the noise and is
    evaluated by quadrature. The value is therefore exact to quadrature instead
    of in closed form. As ``noise -> 0`` it approaches exactly 1 bit.

    Parameters
    ----------
    n_samples : int
        Number of samples.
    noise : float, optional
        Standard deviation of the Gaussian added to Y. Defaults to 0.1. Must be
        positive. At exactly zero, Y is discrete and has no noise to average
        over. The limit is still 1 bit.
    use_torch : bool, optional
        Return ``torch.Tensor`` instead of ``np.ndarray``. Defaults to False.
    seed : int or None, optional
        Defaults to 0. None draws fresh randomness, as for the other generators.

    Returns
    -------
    x : array of shape (n_samples, 2)
    y : array of shape (n_samples, 1)
    exact : float
        Mutual information ``I(X; Y)`` in bits.
    """
    reason = "At exactly zero Y is discrete and has no noise to average over. The limiting value is 1 bit."
    n_samples, noise = _checked('generate_xor_pair', n_samples=(n_samples, _COUNT),
                                noise=(noise, {**_POSITIVE, 'reason': reason}))
    noise = float(noise)
    rng = _stream('generate_xor_pair', seed)
    x1 = rng.integers(0, 2, size=n_samples)
    x2 = rng.integers(0, 2, size=n_samples)
    bit = np.bitwise_xor(x1, x2).astype(float)
    kind = np.float32 if use_torch else np.float64
    y = _computed("generate_xor_pair(noise=...)", noise,
                  f"a number that keeps the data within the range of {kind.__name__}",
                  lambda: (bit + rng.normal(size=n_samples) * noise).astype(kind))

    # The entropy of the bit given Y is an average over z, the noise of a sample in units of its standard deviation.
    # The wrong value of the bit has the log-odds -(0.5 / noise + z) / noise. The grid has the scale of z, so it fits
    # every noise.
    z = np.linspace(-40.0, 40.0, 20001)
    with np.errstate(over='ignore'):
        log_odds = -(0.5 / noise + z) / noise
    entropy = _TRAPZ(np.exp(-0.5 * z ** 2) * np.logaddexp(0.0, log_odds), z) / (np.sqrt(2 * np.pi) * LN2)
    exact = float(np.clip(1.0 - entropy, 0.0, 1.0))

    x = np.vstack([x1, x2]).T
    y = y.reshape(-1, 1)
    if use_torch:
        return torch.from_numpy(x).float(), torch.from_numpy(y).float(), exact
    return x, y, exact


def generate_categorical_pair(n_samples: int, n_channels: int = 1,
                              n_categories: int = 3, agreement: float = 0.9,
                              stay_probability: float = 0.95,
                              use_torch: bool = False, seed: Optional[int] = 0):
    """Two correlated categorical series, with exact per-channel MI.

    ``x`` is a Markov chain that holds its state with probability
    ``stay_probability`` and otherwise redraws uniformly, giving a uniform
    stationary distribution. ``y_t`` copies ``x_t`` with probability
    ``agreement`` and is otherwise uniform, so the channel is

        ``P(y=j | x=i) = agreement * [i == j] + (1 - agreement) / n_categories``

    and the joint pmf, hence the mutual information, is known in closed form.

    Parameters
    ----------
    n_samples : int
        Series length.
    n_channels : int, optional
        Independent channels, each carrying the same per-channel MI. Defaults to 1.
    n_categories : int, optional
        Alphabet size. Defaults to 3.
    agreement : float, optional
        Probability that ``y`` copies ``x``. Defaults to 0.9.
    stay_probability : float, optional
        Probability the chain holds its state. It sets the temporal smoothness
        without affecting the per-sample MI. Defaults to 0.95.
    use_torch : bool, optional
        Return ``torch.Tensor`` instead of ``np.ndarray``. Defaults to False.
    seed : int or None, optional
        Defaults to 0. None draws fresh randomness.

    Returns
    -------
    x, y : arrays of shape (n_samples, n_channels), dtype int
    exact : float
        Per-channel ``I(x_t; y_t)`` in bits. Channels are independent, so the
        joint MI over all channels is ``n_channels`` times this.
    """
    name = 'generate_categorical_pair'
    n_samples, n_channels, n_categories, agreement, stay_probability = _checked(
        name, n_samples=(n_samples, _COUNT), n_channels=(n_channels, _COUNT),
        n_categories=(n_categories, _AT_LEAST_ONE), agreement=(agreement, _AGREEMENT),
        stay_probability=(stay_probability, _PROBABILITY))
    rng = _stream(name, seed)
    K = n_categories

    joint = np.full((K, K), (1.0 - agreement) / (K * K))
    np.fill_diagonal(joint, joint[0, 0] + agreement / K)
    exact = pmf_mi_bits(joint)

    x = np.zeros((n_samples, n_channels), dtype=int)
    y = np.zeros((n_samples, n_channels), dtype=int)
    for ch in range(n_channels):
        x[:1, ch] = rng.integers(K)
        for t in range(1, n_samples):
            x[t, ch] = x[t - 1, ch] if rng.random() < stay_probability else rng.integers(K)
        copy = rng.random(n_samples) < agreement
        y[:, ch] = np.where(copy, x[:, ch], rng.integers(K, size=n_samples))

    if use_torch:
        return torch.from_numpy(x), torch.from_numpy(y), exact
    return x, y, exact


def generate_lagged_pair(n_samples: int = 5000, n_channels: int = 1, lag: int = 30,
                         phi: float = 0.95, noise: float = 0.5,
                         coupling: float = 3.0, seed: Optional[int] = 0):
    """A pair whose dependence sits at a known lag, with exact MI at that lag.

    Built from :meth:`LatentGaussian.shared` and then offset, so both the lag
    and the mutual information at it are known. An estimate over a list of lags
    (``nmi.mi(x, y, lag=[...])``) should recover ``lag`` as the peak, and the MI it reports there should approach
    ``exact``.

    Parameters
    ----------
    n_samples : int, optional
        Series length. Defaults to 5000.
    n_channels : int, optional
        Channels per signal. Defaults to 1.
    lag : int, optional
        Samples by which Y trails X, so the peak sits at ``+lag``. Defaults to 30.
    phi : float, optional
        Latent autocorrelation. It sets how broad the lag peak is. Defaults
        to 0.95.
    noise : float, optional
        Observation-noise standard deviation. Defaults to 0.5.
    coupling : float, optional
        Scales the projections, raising the MI at the peak without moving it.
        Defaults to 3.0. Together with ``noise`` this sets ``exact``, which the function computes and returns.
    seed : int or None, optional
        Defaults to 0. None draws fresh randomness.

    Returns
    -------
    x, y : np.ndarray of shape (n_samples, n_channels), float32
    exact : float
        ``I`` in bits at the peak, i.e. between ``x[t]`` and ``y[t + lag]``.
        Y trails X by ``lag`` samples, so the dependence sits at ``x[t - lag]``
        for a given ``y[t]``. An estimate over a list of lags reports the peak
        at ``+lag``.

    Examples
    --------
    >>> x, y, exact = generate_lagged_pair(n_samples=4000, lag=20)
    >>> x.shape, round(exact, 3)
    ((4000, 1), 0.969)
    """
    n_samples, lag, n_channels = _checked('generate_lagged_pair', n_samples=(n_samples, _COUNT), lag=(lag, _COUNT),
                                          n_channels=(n_channels, _COUNT))
    with _refusals_name('generate_lagged_pair'):
        oracle = LatentGaussian.shared(n_channels={'x': n_channels, 'y': n_channels}, latent_dim=1, phi=phi,
                                       noise=noise, coupling=coupling, seed=seed)
        sample = oracle.sample(n_samples + lag, seed=seed)
    # Taking X from later in the series makes Y trail it, so the cross-lag peak
    # sits at +lag. The value there is the aligned (offset-0) MI of the source
    # processes, since the offset is exactly what the slicing undoes.
    x, y = (_computed("generate_lagged_pair(coupling=..., noise=...)", (coupling, noise),
                      "numbers that keep the data within the range of float32", lambda: side.astype('float32'))
            for side in (sample['x'][lag:lag + n_samples], sample['y'][:n_samples]))
    # All channels read one latent, so the signal-to-noise ratios of the channels of a signal add up. The two sums give
    # the information in closed form. A signal without a readout has none.
    with np.errstate(divide='ignore'):
        a, b = (1.0 / oracle.snr(v).sum() if oracle.proj[v].any() else np.inf for v in ('x', 'y'))
        exact = float(0.5 * np.log2(1.0 + 1.0 / (a + b + a * b)))
    return x, y, exact
