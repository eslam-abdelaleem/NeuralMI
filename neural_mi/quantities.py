# neural_mi/quantities.py
"""Named functions for the information-quantities taxonomy.

Every quantity here builds the arrays its offset pattern needs (via
``data/offsets.py``, or the library's own windowed ``Processing`` for
``block_mi``) and calls :func:`neural_mi.run`, returning its
:class:`~neural_mi.results.Results`. None adds estimation logic of its own.

They split by whether the pattern has a conditioning set, and that decides
the mode each one routes to:

* **Unconditioned** :math:`I(A;B)`, one network per repeat:
  :func:`active_information_storage`, :func:`predictive_information`,
  :func:`instantaneous_mi`, :func:`cross_predictive_information`,
  :func:`block_mi`.
* **Conditioned** :math:`I(A;B \\mid C)`, a chain-rule difference of two larger
  estimates: :func:`transfer_entropy` and
  :func:`conditional_transfer_entropy` (``mode='transfer'``), and
  :func:`mi_rate`, :func:`instantaneous_exchange`,
  :func:`directed_information_rate` (``mode='conditional'``, whose joint term
  reads the pair (A, C), each group at its own window length).
* **A three-estimate combination**: :func:`interaction_information`
  (``mode='interaction'``).

Everything in the second and third groups reports an
``amplification_factor``, because a small difference of two large estimates
inherits their error magnified. Amplification says how fragile the arithmetic
is. Whether the result is distinguishable from zero is a separate question
that only repeats can settle, through ``mi_std`` or a permutation test.

Every function takes the same controls as :func:`neural_mi.run`, and they
compose the same way:

* The quantity's own parameter (``k``, ``history_window``, ``window_size``,
  ``h``, ``half_width``) takes a scalar or an iterable. An iterable is a grid
  key like any other: every value runs, in parallel across ``n_workers``, and
  the values are configurations of one :class:`~neural_mi.results.Results`.
* ``sweep_grid`` adds repeats (``run_id``) and further settings at every value.
* ``rigorous=True``, or a :class:`~neural_mi.config.Rigorous` with the fit
  settings, extrapolates each repeat to infinite data.
* ``permutation=True``, or a :class:`~neural_mi.config.Permutation` with its
  settings, tests every row of the result against a null.
"""
from dataclasses import replace
from typing import Any, Dict, Union

from neural_mi.analysis.quantity import Quantity
from neural_mi.config import Processing, check_form
from neural_mi.results import Results
from neural_mi.engine import run


def _is_sweep(value: Any) -> bool:
    """True if *value* names several values, not one scalar."""
    import numpy as np
    return isinstance(value, (list, tuple, range, np.ndarray))


































# ---------------------------------------------------------------------------
# Unconditioned quantities
# ---------------------------------------------------------------------------

def active_information_storage(
    x_data, k: Union[int, list], future_k: int = 1, stride: int = 1, rigorous=False, permutation=False,
    n_workers: int = 1, show_progress: bool = True, **run_kwargs
) -> Results:
    r"""Active information storage :math:`I(X_{past}; X_0)`.

    How much a window of X's own past predicts its present: X's ``k`` steps
    before the present against its ``future_k`` steps from the present on.

    Parameters
    ----------
    x_data : array-like, shape (T, n_channels)
        Raw time series, or any stream ``processing`` can put on a grid.
    k : int or iterable of int
        History length, a whole number of steps of at least 1. An iterable runs
        every value, and each value is one configuration of the result, with
        ``k`` a column of ``dataframe``.
    future_k : int, default=1
        Future window length (1 is the present; use
        :func:`predictive_information` for a longer future window).
    stride : int, default=1
        Distance in samples between consecutive rows of the arrays this builds.
        At 1, every valid position becomes a row and neighbours share all but
        one of their samples. That is the densest sampling of the recording, and
        it overstates the InfoNCE ceiling the most, since the ceiling counts rows
        without knowing how many are near copies. Raising it thins the rows
        without changing which quantity is measured. It counts whole samples,
        because these quantities have no single window length that a fraction
        such as a processor's ``step_fraction`` could refer to.
    permutation : bool or Permutation, default=False
        Test every row of the result against a null built by rerunning the call
        with X moved in time. A :class:`~neural_mi.config.Permutation` sets the test.
    rigorous : bool or Rigorous, default=False
        Extrapolate each repeat to infinite data (the rigorous correction).
        A :class:`~neural_mi.config.Rigorous` sets the fit.
    n_workers : int, default=1
        Worker processes. An iterable ``k`` runs its values in parallel;
        otherwise they go to the call's own training tasks.
    **run_kwargs
        Forwarded to :func:`neural_mi.run`: ``model=``, ``training=``,
        ``sweep_grid=`` (repeats and settings at every ``k``),
        ``processing=``, and so on. ``processing=`` puts a stream that is
        not already a regular series (spike times, a separate clock) on a grid
        of rows one step wide first.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x_data, _quantity=Quantity('active_information_storage', k=k, future_k=future_k, stride=stride),
               rigorous=_correction(rigorous, 'active_information_storage'), permutation=_test(permutation, 'active_information_storage'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)


def predictive_information(
    x_data, k: Union[int, list], stride: int = 1, rigorous=False, permutation=False,
    n_workers: int = 1, show_progress: bool = True, **run_kwargs
) -> Results:
    r"""Predictive information :math:`I(X_{past}(k); X_{fut}(k))`.

    How much a window of a process's own past tells you about an equally long
    window of its future. The two windows have the same length by definition,
    so ``k`` sets both.

    Excess entropy is the :math:`k \to \infty` limit of this quantity. Sweep
    ``k`` to read it: where the curve plateaus, the plateau is that limit;
    where it keeps climbing, no finite excess entropy exists for the process
    and the growth law is the result.

    Parameters
    ----------
    x_data : array-like, shape (T, n_channels)
        Raw time series.
    k : int or iterable of int
        Length of both the past and the future window. See
        :func:`active_information_storage` for an iterable.
    stride, rigorous, n_workers, show_progress, **run_kwargs
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x_data, _quantity=Quantity('predictive_information', k=k, stride=stride),
               rigorous=_correction(rigorous, 'predictive_information'), permutation=_test(permutation, 'predictive_information'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)


def instantaneous_mi(x_data, y_data, stride: int = 1, rigorous=False, permutation=False, n_workers: int = 1,
                     show_progress: bool = True, **run_kwargs) -> Results:
    r"""Instantaneous mutual information :math:`I(X_0; Y_0)`.

    MI at matching time steps, built from the same rows as the ``k=0`` forms
    of :func:`instantaneous_exchange` and :func:`directed_information_rate`.
    ``mode='estimate'`` computes MI on rows built in any other way.

    This function records that consecutive rows are consecutive steps, so a
    ladder cuts contiguous chunks and the leak checks of the split apply.
    ``run(x, y)`` treats rows given without a processor as unordered and cuts
    them in a random order, so the two agree by default but can differ with a
    random split and an evaluation subset.

    Parameters
    ----------
    x_data, y_data : array-like, shape (T, n_channels)
        Raw time series, same leading dimension, or any streams ``processing``
        can put on a grid.
    stride, rigorous, n_workers, show_progress, **run_kwargs
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x_data, y_data, _quantity=Quantity('instantaneous_mi', stride=stride),
               rigorous=_correction(rigorous, 'instantaneous_mi'), permutation=_test(permutation, 'instantaneous_mi'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)


def cross_predictive_information(
    x_data, y_data, k: Union[int, list], stride: int = 1, rigorous=False, permutation=False,
    n_workers: int = 1, show_progress: bool = True, **run_kwargs
) -> Results:
    r"""Cross-predictive information :math:`I(X_{past}(k); Y_{fut}(k))`.

    Predictive information's two-process form: one process's past against the
    other's future, both windows of length ``k``. Unconditioned, so one
    training run and no subtraction. It measures the shared predictive content
    without isolating X's unique contribution, the thing transfer entropy
    conditions for.

    The name is descriptive; the literature calls this predictive information
    too, and measures it in this cross-process form.

    Parameters
    ----------
    x_data, y_data : array-like, shape (T, n_channels)
        Raw time series, same leading dimension.
    k : int or iterable of int
        Length of X's past window and of Y's future window. See
        :func:`active_information_storage` for an iterable.
    stride, rigorous, n_workers, show_progress, **run_kwargs
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x_data, y_data, _quantity=Quantity('cross_predictive_information', k=k, stride=stride),
               rigorous=_correction(rigorous, 'cross_predictive_information'), permutation=_test(permutation, 'cross_predictive_information'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)


def _test(permutation, function: str):
    """The permutation test that the named function ``function`` asks for, checked in its one form: ``True`` for
    the defaults, ``False`` for none, or a ``Permutation(...)`` with its settings (``config.check_form``)."""
    check_form(function, 'permutation', permutation)
    return permutation


def _correction(rigorous, function: str):
    """The rigorous correction that the named function ``function`` asks for, checked in its one form: ``True`` for
    the defaults, ``False`` for none, or a ``Rigorous(...)`` with the settings of the fit (``config.check_form``)."""
    check_form(function, 'rigorous', rigorous)
    return rigorous


def _processing_with_window(processing, window_size):
    """The caller's ``Processing`` with ``window_size`` set for X and Y.

    ``block_mi`` is the one quantity that windows through a processor instead
    of slicing by offset, so it owns ``window_size`` while the caller owns
    everything else about how the data are read. With no ``Processing`` both
    streams are read as continuous.
    """
    if processing is None:
        return Processing(x='continuous', y='continuous',
                          x_params={'window_size': window_size},
                          y_params={'window_size': window_size})
    if isinstance(processing, dict):
        processing = Processing(**processing)
    merged = replace(processing)
    merged.x = processing.x if processing.x is not None else 'continuous'
    merged.y = processing.y if processing.y is not None else merged.x
    merged.x_params = {**(processing.x_params or {}), 'window_size': window_size}
    merged.y_params = {**(processing.y_params or {}), 'window_size': window_size}
    return merged


def block_mi(
    x_data, y_data, window_size: Union[float, list], rigorous=False, permutation=False,
    n_workers: int = 1, show_progress: bool = True, **run_kwargs
) -> Results:
    r"""Block mutual information :math:`I(X_{1:w}; Y_{1:w})`.

    MI between windows of length ``window_size``. ``mode='estimate'`` computes
    the same quantity with a windowed ``Processing``. It grows with
    ``window_size``; see ``THEORY.md`` for why values at different window sizes
    are not comparable without normalising.

    Parameters
    ----------
    x_data, y_data : array-like, shape (T, n_channels)
        Raw time series, same leading dimension.
    window_size : float or iterable of float
        An iterable runs every value through the processor grid of
        :func:`neural_mi.run`, with ``window_size`` a column of ``dataframe``.
    rigorous, n_workers, show_progress, **run_kwargs
        See :func:`active_information_storage`. ``processing=`` sets how X and Y
        are read (a spike processor, a sample rate); this function sets its
        ``window_size``.

    Returns
    -------
    neural_mi.results.Results
    """
    rigorous = _correction(rigorous, 'block_mi')
    permutation = _test(permutation, 'block_mi')
    grid = dict(run_kwargs.pop('sweep_grid', None) or {})
    if 'window_size' in grid:
        raise ValueError(
            "block_mi() takes 'window_size' as its own argument. Pass the values as "
            "window_size=[...] and leave 'window_size' out of sweep_grid."
        )
    values = list(window_size) if _is_sweep(window_size) else [window_size]
    processing = _processing_with_window(run_kwargs.pop('processing', None), values[0])
    if _is_sweep(window_size):
        grid = {'window_size': values, **grid}
    result = run(x_data, y_data, mode='sweep' if grid else 'estimate', processing=processing,
                 sweep_grid=grid or None, rigorous=rigorous, permutation=permutation, n_workers=n_workers,
                 show_progress=show_progress,
                 **run_kwargs)
    result.params['quantity'] = 'block_mi'
    if not _is_sweep(window_size):
        result.params['window_size'] = window_size
    return result


# ---------------------------------------------------------------------------
# Transfer entropy and interaction information
# ---------------------------------------------------------------------------

def transfer_entropy(
    x_data, y_data, history_window: Union[int, list], stride: int = 1,
    bidirectional: bool = False, rigorous=False, permutation=False,
    n_workers: int = 1, show_progress: bool = True, *, prediction_horizon: int = 1, **run_kwargs
) -> Results:
    r"""Transfer entropy :math:`\text{TE}_{X\to Y} = I(Y_0; X_{past} \mid Y_{past})`.

    How much of :math:`Y`'s present is predicted by :math:`X`'s past beyond what
    :math:`Y`'s own past already predicts. Runs ``mode='transfer'``.

    TE is a difference of two separately trained MI estimates, and on real
    recordings the difference is often small relative to both. The result's
    ``amplification_factor`` reports
    :math:`(|I(XY_{past};Y_0)| + |I(Y_{past};Y_0)|)\,/\,|\text{TE}|`, and the
    library warns when it is large. Amplification is a property of the
    decomposition. Whether the answer is measurable is a separate question
    that repeats settle, so run several with ``sweep_grid={'run_id': ...}`` and
    compare ``mi_mean`` with ``mi_std`` before reporting a value.

    Parameters
    ----------
    x_data, y_data : array-like, shape (T, n_channels)
        Raw time series, same leading dimension. ``mode='transfer'`` builds its
        own history and prediction arrays, so do not window these first.
    history_window : int or iterable of int
        History length for X_past and Y_past. See
        :func:`active_information_storage` for an iterable.
    stride : int, default=1
        See :func:`active_information_storage`.
    prediction_horizon : int, default=1
        The number of Y's next rows that form its future. It is one whole
        number for the call, not an iterable, and it is passed by keyword.
    bidirectional : bool, default=False
        Also estimate :math:`\text{TE}_{Y\to X}` and the directionality index.
        With ``rigorous=True`` the ladder corrects the direction from X to Y
        only, and the call warns that the reverse direction is not in the result.
    rigorous, n_workers, show_progress, **run_kwargs
        See :func:`active_information_storage`. ``processing=`` puts spike
        times or streams on separate clocks onto one grid of one-step rows.

    Returns
    -------
    neural_mi.results.Results

    See Also
    --------
    conditional_transfer_entropy : the same quantity with a third signal's
        history folded into the conditioning side.
    """
    return run(x_data, y_data, _quantity=Quantity('transfer_entropy', history_window=history_window,
                                                 prediction_horizon=prediction_horizon, stride=stride,
                                                 bidirectional=bidirectional),
               rigorous=_correction(rigorous, 'transfer_entropy'), permutation=_test(permutation, 'transfer_entropy'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)


def conditional_transfer_entropy(
    x_data, y_data, w_data, history_window: Union[int, list], stride: int = 1,
    bidirectional: bool = False, rigorous=False, permutation=False,
    n_workers: int = 1, show_progress: bool = True, *, prediction_horizon: int = 1, **run_kwargs
) -> Results:
    r"""Conditional transfer entropy :math:`\text{TE}_{X\to Y}(W) = I(Y_0; X_{past} \mid Y_{past}, W_{past})`.

    Transfer entropy with a third signal's history on the conditioning side,
    which controls for how much of :math:`X`'s apparent influence on :math:`Y` a
    third process :math:`W` already explains. Runs ``mode='transfer'`` with ``w_data``.

    Parameters
    ----------
    x_data, y_data, w_data : array-like, shape (T, n_channels)
        Raw time series, same leading dimension.
    history_window : int or iterable of int
        History length for X_past, Y_past and W_past. See
        :func:`active_information_storage` for an iterable.
    stride : int, default=1
        See :func:`active_information_storage`.
    prediction_horizon : int, default=1
        The number of Y's next rows that form its future. It is one whole
        number for the call, not an iterable, and it is passed by keyword.
    bidirectional : bool, default=False
        Also estimate the reverse direction, conditioned on W as well. With
        ``rigorous=True`` the ladder corrects the direction from X to Y only.
    rigorous, n_workers, show_progress, **run_kwargs
        See :func:`transfer_entropy`. ``processing=`` reads W with
        ``Processing(w=..., w_params=..., w_time=...)``, or with X's settings
        when those are unset.

    Returns
    -------
    neural_mi.results.Results
    """
    result = run({'x': x_data, 'y': y_data, 'w': w_data},
                 _quantity=Quantity('transfer_entropy', history_window=history_window,
                                   prediction_horizon=prediction_horizon, stride=stride, bidirectional=bidirectional),
                 rigorous=_correction(rigorous, 'conditional_transfer_entropy'), permutation=_test(permutation, 'conditional_transfer_entropy'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)
    result.params['quantity'] = 'conditional_transfer_entropy'
    return result


def interaction_information(x_data, y_data, w_data, rigorous=False, permutation=False, n_workers: int = 1,
                            show_progress: bool = True, **run_kwargs) -> Results:
    r"""Interaction information :math:`II = I(X,W;Y) - I(X;Y) - I(W;Y)`.

    How much the information X and Y share changes once a third population W
    is also observed. It is built from three MI estimates combined by a
    formula, so it runs ``mode='interaction'``, on the data as given.

    Parameters
    ----------
    x_data, y_data, w_data : array-like
        Data for the three populations, same leading (sample) dimension.
    rigorous, n_workers, show_progress, **run_kwargs
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    result = run({'x': x_data, 'y': y_data, 'w': w_data}, _quantity='interaction',
                 rigorous=_correction(rigorous, 'interaction_information'), permutation=_test(permutation, 'interaction_information'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)
    result.params['quantity'] = 'interaction_information'
    return result


# ---------------------------------------------------------------------------
# MI rate, instantaneous exchange, directed information rate
# ---------------------------------------------------------------------------
#
# A and C have different window lengths for all three. The joint term's X is
# the pair (A, C), each group at its own length, as for every difference.

def mi_rate(
    x_data, y_data, h: Union[int, list], half_width: Union[int, list], stride: int = 1,
    rigorous=False, permutation=False, n_workers: int = 1, show_progress: bool = True, **run_kwargs
) -> Results:
    r"""MI rate :math:`I(X_{all}; Y_0 \mid Y_{past}(h))`, the two-sided,
    per-sample information rate as :math:`h \to \infty`.

    :math:`X_{all}` is a symmetric two-sided window of half-width
    ``half_width`` around the same time index as :math:`Y_0`.
    :math:`X_{all}` and :math:`Y_{past}(h)` generally differ in window length,
    and the joint term reads them as a pair. At ``h=0`` there is no
    conditioning and one network estimates the quantity. See ``THEORY.md`` for why the rate converges to its
    true value only once ``h`` covers Y's own dependence structure.

    Parameters
    ----------
    x_data, y_data : array-like, shape (T, n_channels)
        Raw time series, same leading dimension.
    h : int or iterable of int
        Y's conditioning history length, in steps. See
        :func:`active_information_storage` for an iterable. At ``h=0`` there is
        no history to condition on, and the call computes
        :math:`I(X_{-L..L}; Y_0)` with one network and warns.
    half_width : int or iterable of int
        X_all's half-width, in steps; the full window spans
        ``2 * half_width + 1`` steps. It has no default: the answer depends on
        it as much as on ``h``.
        Either ``h`` or ``half_width`` may be an iterable, and the other stays
        fixed. Both windows change the answer. A curve that has flattened along
        one of them is therefore no evidence on its own. Too narrow a window on
        X omits signal and reads low. Too little conditioning history reads high
        when Y's memory comes from what it shares with X and low when Y has
        private memory its own past would cancel. Sweep one, fix it past its
        knee, then sweep the other.
        Passing iterables for both raises, since the grid multiplies training
        runs for a reading two sequential sweeps already give.
    stride : int, default=1
        See :func:`active_information_storage`.
    rigorous, n_workers, show_progress, **run_kwargs
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x_data, y_data, _quantity=Quantity('mi_rate', h=h, half_width=half_width, stride=stride),
               rigorous=_correction(rigorous, 'mi_rate'), permutation=_test(permutation, 'mi_rate'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)


def instantaneous_exchange(
    x_data, y_data, k: Union[int, list], stride: int = 1, rigorous=False, permutation=False,
    n_workers: int = 1, show_progress: bool = True, **run_kwargs
) -> Results:
    r"""Instantaneous exchange :math:`I(X_0; Y_0 \mid X_{past}(k), Y_{past}(k))`.

    How much X and Y share at the same instant, beyond what their shared
    past already predicts. :math:`A=X_0` (window length 1) and
    :math:`C=[X_{past}(k) \Vert Y_{past}(k)]` (window length k) differ in
    length whenever ``k > 0``, and the joint term reads them as a pair. At
    ``k=0`` there is no conditioning and one network estimates the quantity.

    Parameters
    ----------
    x_data, y_data : array-like, shape (T, n_channels)
        Raw time series, same leading dimension.
    k : int or iterable of int
        Conditioning history length for both X_past and Y_past, in steps. See
        :func:`active_information_storage` for an iterable. At ``k=0`` there is
        no past to condition on, and the call computes :func:`instantaneous_mi`
        with one network and warns.
    stride : int, default=1
        See :func:`active_information_storage`.
    rigorous, n_workers, show_progress, **run_kwargs
        See :func:`mi_rate`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x_data, y_data, _quantity=Quantity('instantaneous_exchange', k=k, stride=stride),
               rigorous=_correction(rigorous, 'instantaneous_exchange'), permutation=_test(permutation, 'instantaneous_exchange'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)


def directed_information_rate(
    x_data, y_data, k: Union[int, list], stride: int = 1, rigorous=False, permutation=False,
    n_workers: int = 1, show_progress: bool = True, **run_kwargs
) -> Results:
    r"""Directed information rate :math:`I(X_{past}(k), X_0; Y_0 \mid Y_{past}(k))`.

    Computed from its own :math:`A`/:math:`B`/:math:`C` arrays. The identity
    :math:`\text{TE}_{X\to Y} + \text{instantaneous exchange}` is exact on the
    oracle, but going through it would carry TE's small, high-variance residual
    into this estimate (see ``THEORY.md``). :math:`A=[X_{past}(k) \Vert X_0]`
    (window length k+1) and :math:`C=Y_{past}(k)` (window length k) differ by
    one position whenever ``k > 0``, and the joint term reads them as a pair,
    so :math:`X_0` is kept.

    Parameters
    ----------
    x_data, y_data : array-like, shape (T, n_channels)
        Raw time series, same leading dimension.
    k : int or iterable of int
        History length for both X_past and Y_past, in steps. See
        :func:`active_information_storage` for an iterable. At ``k=0`` there is
        no past to condition on, and the call computes :func:`instantaneous_mi`
        with one network and warns.
    stride : int, default=1
        See :func:`active_information_storage`.
    rigorous, n_workers, show_progress, **run_kwargs
        See :func:`mi_rate`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x_data, y_data, _quantity=Quantity('directed_information_rate', k=k, stride=stride),
               rigorous=_correction(rigorous, 'directed_information_rate'), permutation=_test(permutation, 'directed_information_rate'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)


# ---------------------------------------------------------------------------
# Any quantity defined by time offsets
# ---------------------------------------------------------------------------

def offset_quantity(data: Dict[str, Any], spec: Dict[str, Any], stride: int = 1, rigorous=False, permutation=False,
                    n_workers: int = 1, show_progress: bool = True, **run_kwargs) -> Results:
    r"""The quantity a spec of time offsets defines, :math:`I(A; B \mid C)`, for one with no
    function of its own.

    Every named quantity defined by time offsets is such a spec. This runs any
    other the way they run: the rows come from
    :func:`neural_mi.data.offsets.build_offset_arrays`, and their geometry reaches the
    split's leak checks, the rigorous chunks and the permutation blocks, which
    rows built by hand and passed to :func:`neural_mi.run` do not carry. A spec
    with a C group runs ``mode='conditional'``, a difference of two networks
    whose joint term reads the pair (A, C), and one without is one MI estimate.

    Parameters
    ----------
    data : dict of str to array-like
        The streams by name, each ``(T, n_channels)`` with the same ``T``. With
        ``processing=`` the names are ``'x'``, ``'y'`` and ``'w'``, which say
        which processor reads each stream, and the streams go onto one grid of
        rows one step wide first.
    spec : dict
        ``{'A': [...], 'B': [...], 'C': [...]}``, each group a list of
        ``(stream, offset)`` pairs, offsets counting steps with the past
        negative. C is optional. See :func:`neural_mi.data.offsets.build_offset_arrays`.
    stride, rigorous, n_workers, show_progress, **run_kwargs
        See :func:`active_information_storage`. ``result.params['spec']``
        records the spec.

    Returns
    -------
    neural_mi.results.Results
    """
    if run_kwargs.get('processing') is not None and set(data) - {'x', 'y', 'w'}:
        raise ValueError(
            f"With processing=, offset_quantity() reads its streams with the processors of "
            f"'x', 'y' and 'w', and data names {sorted(set(data) - {'x', 'y', 'w'})}. Name the "
            f"streams 'x', 'y' and 'w', or pass regular (T, n_channels) series without processing=."
        )
    return run(dict(data), _quantity=Quantity('offset_quantity', spec=spec, stride=stride),
               rigorous=_correction(rigorous, 'offset_quantity'), permutation=_test(permutation, 'offset_quantity'), n_workers=n_workers, show_progress=show_progress, **run_kwargs)
