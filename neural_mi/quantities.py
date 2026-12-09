# neural_mi/quantities.py
"""The functions of the quantities. Each quantity is a function of its own.

Every function builds the request of its quantity (:class:`~neural_mi.analysis.quantity.Quantity`) and calls the
entry of the engine, :func:`neural_mi.run`. The engine returns a :class:`~neural_mi.results.Results`. No function
adds estimation logic of its own.

The functions split by whether the quantity has a conditioning set:

* **Unconditioned**, :math:`I(A;B)`, one network per repeat: :func:`mi`, :func:`active_information_storage`,
  :func:`predictive_information`, :func:`instantaneous_mi`, :func:`cross_predictive_information` and
  :func:`block_mi`.
* **Conditioned**, :math:`I(A;B \\mid C)`, the difference of two larger estimates: :func:`conditional_mi`,
  :func:`transfer_entropy`, :func:`conditional_transfer_entropy`, :func:`mi_rate`,
  :func:`instantaneous_exchange` and :func:`directed_information_rate`. The joint term reads the pair (A, C),
  each group at its own window length.
* **A combination of three estimates**: :func:`interaction_information`.

Two functions measure something other than an MI value. :func:`dimensionality` reports a number of embedding
dimensions, and :func:`coding_precision` reports a scale. Their arguments are the settings of their procedure.

Every conditioned quantity and the combination report an ``amplification_factor``, because a small difference of
two large estimates inherits their error magnified. Amplification says how fragile the arithmetic is. Whether the
result is distinguishable from zero is a separate question that only repeats can settle, through ``mi_std`` or a
permutation test.

A signal is passed by position as ``x``, ``y`` and ``w``. The value of four quantities changes when their two
signals change places (:data:`DIRECTED`). Their functions take the two signals by name, as ``source`` and
``target``, so that the order of the arrays cannot be mixed up. The engine reads the source as X and the target
as Y. A third signal that a quantity is conditioned on is ``given``.

Every function takes the same other arguments: the two checks of an estimate (``rigorous`` and ``permutation``),
the groups of settings and the settings of the run. They are written once (:data:`SHARED`), and each signature
lists them, so that ``help()`` and an editor show them. The two measurements take every one of them but the two
checks (:data:`MEASUREMENTS`). One check reads every call before the engine sees it
(:func:`_named`). A keyword that the function does not take stops the call with the message of the rule on a name
that a place does not have (:mod:`neural_mi.places`). A group or a step that is not written in its one form stops
the call as well (:func:`neural_mi.config.check_form`).

The window of a quantity (``k``, ``history_window``, ``window_size``, ``h``, ``half_width``) takes a scalar or a
list. A list runs every value, in parallel across ``n_workers``, and the values are configurations of one
:class:`~neural_mi.results.Results`.
"""
import functools
import inspect
from dataclasses import replace
from typing import Any, Dict, Optional, Union

import numpy as np

from neural_mi.analysis.quantity import Quantity
from neural_mi.config import (GROUPS, STEPS, Estimator, Model, Output, Permutation, Preprocessing, Processing,
                              Rigorous, Split, Training, check_form)
from neural_mi.engine import run
from neural_mi.places import function_place, grid_keys, grid_place, refuse, register_function
from neural_mi.results import Results

# The functions whose value depends on the order of their two signals. They take the two signals by the required
# keywords `source` and `target`.
DIRECTED = ('transfer_entropy', 'conditional_transfer_entropy', 'directed_information_rate',
            'cross_predictive_information')

# The arguments that hold the signals of a call. They are no argument of the quantity.
SIGNALS = ('x', 'y', 'w', 'data', 'source', 'target', 'given')

# The functions of the two measurements that are no MI value: a number of dimensions and a scale. Their analyses
# refuse the two checks of an estimate (analysis/modes.py, ANALYSES), so they do not list them. Their own arguments
# are the settings of their procedure, and none of them is a key of a grid.
MEASUREMENTS = ('dimensionality', 'coding_precision')

# The two checks of an estimate.
CHECKS = ('rigorous', 'permutation')


def _shared(name: str, default: Any, annotation: Any) -> inspect.Parameter:
    return inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=annotation)


# The two checks of an estimate, the groups of settings and the settings of the run. Every function takes them, in
# this order, after the arguments of its quantity.
SHARED = (
    _shared('rigorous', False, Union[bool, Rigorous]),
    _shared('permutation', False, Union[bool, Permutation]),
    _shared('processing', None, Optional[Processing]),
    _shared('preprocessing', None, Optional[Preprocessing]),
    _shared('model', None, Optional[Model]),
    _shared('training', None, Optional[Training]),
    _shared('split', None, Optional[Split]),
    _shared('estimator', None, Optional[Estimator]),
    _shared('output', None, Optional[Output]),
    _shared('sweep_grid', None, Optional[Dict[str, Any]]),
    _shared('equalize_rows', False, bool),
    _shared('n_workers', 1, int),
    _shared('warn_networks_above', 100, int),
    _shared('seed', None, Optional[int]),
    _shared('device', None, Optional[str]),
    _shared('verbose', None, Optional[bool]),
    _shared('show_progress', True, bool),
)

# The description of the shared arguments. The docstring of every function ends with it. A measurement leaves out
# the two checks.
_HEADING = """
    Other Parameters
    ----------------
"""
_CHECKS_DOC = """    rigorous : bool or Rigorous, default=False
        Extrapolates each repeat to infinite data (the rigorous correction). ``True`` takes the defaults of the
        fit, and ``Rigorous(...)`` sets them.
    permutation : bool or Permutation, default=False
        Tests every row of the result against a null built by rerunning the call with the first signal moved in
        time (the source of a function with a direction), and adds a ``p_value`` column. ``True`` takes the
        defaults of the test, and ``Permutation(...)`` sets them.
"""
_SETTINGS_DOC = """    processing, preprocessing, model, training, split, estimator, output : objects of their classes, optional
        The groups of settings: how each stream is read, the transforms of the streams, the networks, their
        training, the split of the rows, the estimator and the output. Each is an object of its class, as in
        ``model=Model(embedding_dim=16)``. A group that is left out has its defaults. :func:`neural_mi.run`
        describes each group.
    sweep_grid : dict, optional
        Setting names mapped to the values to run. Every combination of values is one configuration, and
        ``run_id`` repeats each one.
    equalize_rows : bool, default=False
        Every point of a grid that changes the number of rows, such as a list of lags or of window sizes, keeps as
        many rows as the point with the fewest rows has: its first ones.
    n_workers : int, default=1
        Worker processes. A list of windows runs its values in parallel. Otherwise the workers run the training
        tasks of the call.
    warn_networks_above : int, default=100
        The call warns when it trains more networks than this, the runs of a permutation test included.
    seed : int, optional
        The random seed. Without one, the call draws a seed and records it in ``Results.params['random_seed']``.
    device : str, optional
        The compute device, ``'cpu'``, ``'cuda'`` or ``'mps'``. None detects it.
    verbose : bool, optional
        True shows the informational log lines of the call, and False hides them. None keeps the level set by
        ``nmi.set_verbosity()``.
    show_progress : bool, default=True
        Progress bars.
"""
_SHARED_DOC = _HEADING + _CHECKS_DOC + _SETTINGS_DOC


def _check_direction(function: str, signature: inspect.Signature, args: tuple, kwargs: dict) -> None:
    """Refuse a call of a function with a direction that does not name its two signals as ``source`` and
    ``target``."""
    required = [p.name for p in signature.parameters.values()
                if p.kind is p.KEYWORD_ONLY and p.default is p.empty and p.name not in ('source', 'target')]
    written = f"Write {function}(source=..., target=..., {', '.join(f'{name}=...' for name in required)})."
    named = [role for role in ('source', 'target') if kwargs.get(role) is not None]
    args = args or ((kwargs['x'],) if kwargs.get('x') is not None else ())
    if len(args) >= 2:
        raise TypeError(f"{function}() takes its two signals by name, because its value depends on their order. "
                        f"{written}")
    if args and named:
        raise TypeError(f"{function}() takes two signals as `source` and `target`, or one recording alone with "
                        f"pairwise. It got both forms.")
    if args and 'pairwise' not in signature.parameters:
        raise TypeError(f"{function}() takes its two signals by name. {written}")
    if args and kwargs.get('pairwise', False) is False:
        raise TypeError(f"{function}() needs `source` and `target`. With one recording, pairwise=True estimates "
                        f"every pair of its channels.")
    if not args and len(named) < 2:
        got = f"`{named[0]}` alone" if named else 'neither'
        raise TypeError(f"{function}() needs `source` and `target`. It got {got}.")


def _refuse_missing(function: str, signal: str) -> None:
    """Refuse a signal that a call of ``function`` passes as None. The signal that a quantity is conditioned on
    names the function of the same quantity without it."""
    if signal == 'given':
        plain = function.replace('conditional_', '')
        raise TypeError(f"{function}() needs `given`, the signal that it is conditioned on. nmi.{plain}() is the "
                        f"same quantity without it.")
    raise TypeError(f"{function}() needs the signal `{signal}`, and it got None.")


def _named(function):
    """Make ``function`` the public function of its quantity.

    ``function`` lists the signals and the arguments of its quantity, and ``**call`` for the shared arguments
    (:data:`SHARED`). Its signature gets every shared argument. Its docstring gets their description. Every call
    goes through one check before the engine sees it. A keyword that the function does not take stops the call
    with the message of the rule on a name that a place does not have. A function with a direction refuses signals
    that are not named ``source`` and ``target``. Python refuses a missing argument, and the check refuses a signal
    passed as None. A group or a step that is not written in its one form stops the call, and so does a key of
    ``sweep_grid`` that the grid of the function does not take. The function is registered as a place of the rule
    (:mod:`neural_mi.places`).
    """
    name = function.__name__
    own = [p for p in inspect.signature(function).parameters.values() if p.kind is not p.VAR_KEYWORD]
    shared = [p for p in SHARED if not (name in MEASUREMENTS and p.name in CHECKS)]
    signature = inspect.signature(function).replace(parameters=own + shared)
    accepted = set(signature.parameters)
    # The signals that the function needs. A function with a direction checks its two signals by name.
    required = [p.name for p in own if p.name in SIGNALS and p.default is p.empty
                and not (name in DIRECTED and p.name in ('source', 'target'))]

    @functools.wraps(function)
    def checked(*args, **kwargs):
        for keyword in kwargs:
            if keyword not in accepted:
                raise refuse(function_place(name), keyword)
        if name in DIRECTED:
            _check_direction(name, signature, args, kwargs)
        bound = signature.bind(*args, **kwargs)
        for signal in required:
            if bound.arguments.get(signal) is None:
                _refuse_missing(name, signal)
        # The second signal may be left out only when the call asks for the pairs of the channels of the first.
        if 'y' in accepted and 'pairwise' in accepted and bound.arguments.get('y') is None \
                and bound.arguments.get('pairwise', False) is False:
            raise TypeError(f"{name}() needs a second signal `y`. With one signal, pairwise=True estimates every "
                            f"pair of its channels.")
        for keyword, value in kwargs.items():
            if keyword in GROUPS or keyword in STEPS:
                check_form(name, keyword, value)
        grid = kwargs.get('sweep_grid')
        for key in grid if isinstance(grid, dict) else ():
            if key not in grid_keys(name):
                raise refuse(grid_place(name), key)
        bound.apply_defaults()
        return function(*bound.args, **bound.kwargs)

    checked.__signature__ = signature
    checked.__doc__ = (function.__doc__ or '').rstrip() + '\n' + (
        _HEADING + _SETTINGS_DOC if name in MEASUREMENTS else _SHARED_DOC)
    register_function(name, tuple(signature.parameters),
                      own=() if name in MEASUREMENTS else tuple(p.name for p in own if p.name not in SIGNALS))
    return checked


def _is_sweep(value: Any) -> bool:
    """Whether *value* names several values rather than one."""
    return isinstance(value, (list, tuple, range, np.ndarray))


# ---------------------------------------------------------------------------
# Plain MI and conditional MI
# ---------------------------------------------------------------------------

@_named
def mi(x, y=None, *, window_size=None, step_size=None, step_fraction=None, lag=0, pairwise=False,
       **call) -> Results:
    r"""Mutual information :math:`I(X;Y)` between two signals.

    One network estimates it on each repeat. :func:`conditional_mi` is the same quantity given a third signal.

    Rows given without a processor carry no order in time, so the rigorous correction cuts them in a random
    order. :func:`instantaneous_mi` records that consecutive rows are consecutive steps, so its chunks are
    contiguous and the leak checks of the split apply. On the same arrays and seed the two can therefore differ
    with a random split and an evaluation subset.

    Parameters
    ----------
    x, y : array-like
        The two signals, with the same number of rows. With ``processing=Processing(x='continuous', ...)`` or
        ``'categorical'`` a raw array has the shape ``(n_timepoints, n_channels)``, and a 1-D array is one channel.
        With ``processing=Processing(x='spike', ...)`` a signal is a list of 1-D arrays of spike times, one for each
        channel. Without ``processing`` a signal is rows that are built already, of the shape
        ``(n_samples, n_channels, window_size)`` or ``(n_samples, n_channels)``.
    window_size, step_size, step_fraction : number, optional
        The window of the call. It cuts the rows of every signal that the call reads: a record of a signal
        (:class:`~neural_mi.Continuous`, :class:`~neural_mi.Spikes`, :class:`~neural_mi.Categorical`) and a plain
        array of one or two dimensions. Such an array is a continuous signal without a clock. ``window_size`` is in the unit
        of time of the signals: seconds for spikes and for a signal with ``timestamps`` or a ``sample_rate``, and
        samples otherwise. ``step_size`` is the distance between the starts of two windows. ``step_fraction`` writes
        the step as a fraction of ``window_size``. Without a step the windows tile the recording. Without
        ``window_size`` a plain array holds its rows as given.
    lag : number or list, default=0
        Moves X in time against Y (and W). A number estimates the quantity at that lag, and a list estimates it at
        every lag of the list, as ``sweep_grid={'lag': [...]}`` does. A positive lag compares X with the future of
        Y. A lag counts samples, or seconds with a ``sample_rate`` or a spike stream.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair, and a list of pairs
        ``[(i, j), ...]`` takes those pairs. Without a second signal the pairs are pairs of channels of the one
        recording. ``details[config_id]['mi_matrix']`` holds the value of each pair.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, y, _quantity=Quantity('mi'), window_size=window_size, step_size=step_size,
               step_fraction=step_fraction, lag=lag, pairwise=pairwise, **call)


@_named
def conditional_mi(x, y=None, *, given, window_size=None, step_size=None, step_fraction=None, lag=0,
                   pairwise=False, **call) -> Results:
    r"""Conditional mutual information :math:`I(X;Y \mid W)`: the information that X and Y share beyond what a
    third signal W explains.

    The call estimates :math:`I(X,W;Y)` and :math:`I(W;Y)` with one network each on the same rows and reports their
    difference. The first network reads X and W as a pair, each part on a branch of its own and at its own window
    length. :func:`mi` is the same quantity without W.

    Parameters
    ----------
    x, y : array-like
        The two signals, as for :func:`mi`.
    given : array-like
        The third signal W, with the same rows as X and Y. ``processing=`` reads it with
        ``Processing(w=..., w_params=..., w_time=...)``, or with the settings of X when those are unset.
    window_size, step_size, step_fraction : number, optional
        The window of the call, as for :func:`mi`.
    lag : number or list, default=0
        Moves X in time against Y (and W). A number estimates the quantity at that lag, and a list estimates it at
        every lag of the list, as ``sweep_grid={'lag': [...]}`` does. A positive lag compares X with the future of
        Y. A lag counts samples, or seconds with a ``sample_rate`` or a spike stream.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair, and a list of pairs
        ``[(i, j), ...]`` takes those pairs. Without a second signal the pairs are pairs of channels of the one
        recording. ``details[config_id]['mi_matrix']`` holds the value of each pair.

    Returns
    -------
    neural_mi.results.Results
    """
    streams = {'x': x, 'w': given} if y is None else {'x': x, 'y': y, 'w': given}
    result = run(streams, _quantity=Quantity('conditional'), window_size=window_size, step_size=step_size,
                 step_fraction=step_fraction, lag=lag, pairwise=pairwise, **call)
    result.params['quantity'] = 'conditional_mi'
    return result


# ---------------------------------------------------------------------------
# Unconditioned quantities over time
# ---------------------------------------------------------------------------

@_named
def active_information_storage(x, *, k: Union[int, list], future_k: int = 1, stride: int = 1, **call) -> Results:
    r"""Active information storage :math:`I(X_{past}; X_0)`.

    How much a window of X's own past predicts its present: the ``k`` steps of X before the present against its
    ``future_k`` steps from the present on.

    Parameters
    ----------
    x : array-like, shape (T, n_channels)
        A raw time series, or any stream that ``processing`` can put on a grid of rows one step wide.
    k : int or list of int
        The length of the history, a whole number of steps of at least 1. A list runs every value, and each value is
        one configuration of the result, with ``k`` a column of ``dataframe``.
    future_k : int, default=1
        The length of the future window. 1 is the present. :func:`predictive_information` takes a longer future
        window.
    stride : int, default=1
        The distance in samples between consecutive rows of the arrays that the call builds. At 1, every valid
        position becomes a row, and neighbours share all but one of their samples. That is the densest sampling of
        the recording. It overstates the InfoNCE ceiling the most, since the ceiling counts rows without knowing
        how many are near copies. A larger stride thins the rows without changing which quantity is measured. It
        counts whole samples, because these quantities have no single window length that a fraction such as a
        processor's ``step_fraction`` could refer to.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, _quantity=Quantity('active_information_storage', k=k, future_k=future_k, stride=stride), **call)


@_named
def predictive_information(x, *, k: Union[int, list], stride: int = 1, **call) -> Results:
    r"""Predictive information :math:`I(X_{past}(k); X_{fut}(k))`.

    How much a window of a process's own past tells about an equally long window of its future. The two windows
    have the same length by definition, so ``k`` sets both.

    Excess entropy is the :math:`k \to \infty` limit of this quantity. Sweep ``k`` to read it. Where the curve
    plateaus, the plateau is that limit. Where it keeps climbing, no finite excess entropy exists for the process,
    and the growth law is the result.

    Parameters
    ----------
    x : array-like, shape (T, n_channels)
        A raw time series.
    k : int or list of int
        The length of both the past and the future window. See :func:`active_information_storage` for a list.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, _quantity=Quantity('predictive_information', k=k, stride=stride), **call)


@_named
def instantaneous_mi(x, y, *, stride: int = 1, **call) -> Results:
    r"""Instantaneous mutual information :math:`I(X_0; Y_0)`.

    MI at matching time steps, built from the same rows as the ``k=0`` forms of :func:`instantaneous_exchange` and
    :func:`directed_information_rate`. :func:`mi` computes MI on rows built in any other way.

    This function records that consecutive rows are consecutive steps, so the rigorous correction cuts contiguous
    chunks and the leak checks of the split apply. :func:`mi` treats rows given without a processor as unordered
    and cuts them in a random order, so the two agree by default but can differ with a random split and an
    evaluation subset.

    Parameters
    ----------
    x, y : array-like, shape (T, n_channels)
        Raw time series with the same leading dimension, or any streams that ``processing`` can put on a grid.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, y, _quantity=Quantity('instantaneous_mi', stride=stride), **call)


@_named
def cross_predictive_information(*, source, target, k: Union[int, list], stride: int = 1, **call) -> Results:
    r"""Cross-predictive information :math:`I(X_{past}(k); Y_{fut}(k))` from the source X to the target Y.

    The two-process form of predictive information: the past of one process against the future of the other, both
    windows of length ``k``. It is unconditioned, so it trains one network and subtracts nothing. It measures the
    shared predictive content without isolating the unique contribution of the source. Transfer entropy conditions
    for that contribution. The name is descriptive. The literature calls this quantity predictive information too and
    measures it in this cross-process form.

    The first input of the network holds the past of the source. The second input holds the future of the target,
    its ``k`` steps from the present on.

    Parameters
    ----------
    source, target : array-like, shape (T, n_channels)
        The two signals, with the same leading dimension. The value depends on their order, so the call names them.
    k : int or list of int
        The length of the past window of the source and of the future window of the target. See
        :func:`active_information_storage` for a list.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(source, target, _quantity=Quantity('cross_predictive_information', k=k, stride=stride), **call)


def _processing_with_window(processing, window_size):
    """The caller's ``Processing`` with ``window_size`` set for X and Y.

    ``block_mi`` is the one quantity that windows through a processor instead of slicing by offset, so it owns
    ``window_size`` while the caller owns everything else about how the data are read. Without a ``Processing``
    both streams are read as continuous.
    """
    if processing is None:
        return Processing(x='continuous', y='continuous',
                          x_params={'window_size': window_size},
                          y_params={'window_size': window_size})
    merged = replace(processing)
    merged.x = processing.x if processing.x is not None else 'continuous'
    merged.y = processing.y if processing.y is not None else merged.x
    merged.x_params = {**(processing.x_params or {}), 'window_size': window_size}
    merged.y_params = {**(processing.y_params or {}), 'window_size': window_size}
    return merged


@_named
def block_mi(x, y, *, window_size: Union[float, list], **call) -> Results:
    r"""Block mutual information :math:`I(X_{1:w}; Y_{1:w})`.

    MI between windows of length ``window_size``. :func:`mi` computes the same quantity with a windowed
    ``Processing``. It grows with ``window_size``. ``THEORY.md`` explains why values at different window sizes are
    not comparable without normalising.

    Parameters
    ----------
    x, y : array-like, shape (T, n_channels)
        Raw time series with the same leading dimension.
    window_size : float or list of float
        A list runs every value through the processor grid of :func:`neural_mi.run`, with ``window_size`` a column
        of ``dataframe``. ``processing=`` sets how X and Y are read (a spike processor, a sample rate). This function
        sets its ``window_size``.

    Returns
    -------
    neural_mi.results.Results
    """
    grid = dict(call.pop('sweep_grid') or {})
    if 'window_size' in grid:
        raise ValueError(
            "block_mi() takes 'window_size' as its own argument. Pass the values as "
            "window_size=[...] and leave 'window_size' out of sweep_grid."
        )
    values = list(window_size) if _is_sweep(window_size) else [window_size]
    processing = _processing_with_window(call.pop('processing'), values[0])
    if _is_sweep(window_size):
        grid = {'window_size': values, **grid}
    result = run(x, y, mode='estimate', processing=processing, sweep_grid=grid or None, **call)
    result.params['quantity'] = 'block_mi'
    if not _is_sweep(window_size):
        result.params['window_size'] = window_size
    return result


# ---------------------------------------------------------------------------
# Transfer entropy and interaction information
# ---------------------------------------------------------------------------

@_named
def transfer_entropy(x=None, *, source=None, target=None, history_window: Union[int, list], stride: int = 1,
                     bidirectional: bool = False, prediction_horizon: int = 1, lag=0, pairwise=False,
                     **call) -> Results:
    r"""Transfer entropy :math:`\text{TE}_{X\to Y} = I(Y_0; X_{past} \mid Y_{past})` from the source X to the
    target Y.

    How much of the present of the target is predicted by the past of the source beyond what the past of the
    target already predicts. :func:`conditional_transfer_entropy` is the same quantity given a third signal.

    TE is a difference of two separately trained MI estimates, and on real recordings the difference is often small
    relative to both. The result's ``amplification_factor`` reports
    :math:`(|I(XY_{past};Y_0)| + |I(Y_{past};Y_0)|)\,/\,|\text{TE}|`. The library warns when the factor is large.
    Amplification is a property of the decomposition. Whether the answer is measurable is a separate question that
    repeats settle. Run several with ``sweep_grid={'run_id': ...}`` and compare ``mi_mean`` with ``mi_std`` before
    reporting a value.

    Each of the two networks reads pasts on its first input and the future of the target on its second input. The
    first input of the first network holds the pasts of the source and of the target. The first input of the second
    network holds the past of the target alone. The second input of both holds the next ``prediction_horizon``
    steps of the target.

    Parameters
    ----------
    x : array-like, optional
        One recording alone, with ``pairwise``: the pairs are pairs of its channels, each from its first channel
        to its second.
    source, target : array-like, shape (T, n_channels)
        Raw time series with the same leading dimension. The call builds its own history and prediction arrays, so
        do not window these first. ``processing=`` puts spike times or streams on separate clocks onto one grid of
        rows one step wide.
    history_window : int or list of int
        The length of the history of the source and of the target. See :func:`active_information_storage` for a
        list.
    stride : int, default=1
        See :func:`active_information_storage`.
    bidirectional : bool, default=False
        Also estimate the transfer entropy from the target to the source, and the directionality index. With
        ``rigorous=True`` the correction covers the direction from the source to the target only, and the call
        warns that the reverse direction is not in the result.
    prediction_horizon : int, default=1
        The number of the next rows of the target that form its future. It is one whole number for the call.
    lag : number or list, default=0
        Moves the source in time against the target. A number estimates the quantity at that lag, and a list estimates it at
        every lag of the list, as ``sweep_grid={'lag': [...]}`` does. A positive lag compares X with the future of
        Y. A lag counts samples, or seconds with a ``sample_rate`` or a spike stream.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair, and a list of pairs
        ``[(i, j), ...]`` takes those pairs. Without a second signal the pairs are pairs of channels of the one
        recording. ``details[config_id]['mi_matrix']`` holds the value of each pair.

    Returns
    -------
    neural_mi.results.Results
    """
    signals = (x, None) if x is not None else (source, target)
    return run(*signals, _quantity=Quantity('transfer_entropy', history_window=history_window,
                                            prediction_horizon=prediction_horizon, stride=stride,
                                            bidirectional=bidirectional), lag=lag, pairwise=pairwise, **call)


@_named
def conditional_transfer_entropy(x=None, *, source=None, target=None, given, history_window: Union[int, list],
                                 stride: int = 1, bidirectional: bool = False, prediction_horizon: int = 1, lag=0,
                                 pairwise=False, **call) -> Results:
    r"""Conditional transfer entropy :math:`\text{TE}_{X\to Y}(W) = I(Y_0; X_{past} \mid Y_{past}, W_{past})` from
    the source X to the target Y, given a third signal W.

    Transfer entropy with the history of a third signal on the conditioning side. It controls for how much of the
    apparent influence of the source on the target a third process W already explains. :func:`transfer_entropy`
    is the same quantity without W.

    Each of the two networks reads pasts on its first input and the future of the target on its second input. The
    first input of the first network holds the pasts of the source, the target and W. The first input of the second
    network holds the pasts of the target and W. The second input of both holds the next ``prediction_horizon``
    steps of the target.

    Parameters
    ----------
    x : array-like, optional
        One recording alone, with ``pairwise``: the pairs are pairs of its channels, each from its first channel
        to its second.
    source, target : array-like, shape (T, n_channels)
        Raw time series with the same leading dimension. The value depends on their order, so the call names them.
    given : array-like, shape (T, n_channels)
        The third signal W, with the same leading dimension. ``processing=`` reads it with
        ``Processing(w=..., w_params=..., w_time=...)``, or with the settings of X when those are unset.
    history_window : int or list of int
        The length of the history of the source, the target and W. See :func:`active_information_storage` for a
        list.
    stride : int, default=1
        See :func:`active_information_storage`.
    bidirectional : bool, default=False
        Also estimate the reverse direction, conditioned on W as well. With ``rigorous=True`` the correction covers
        the direction from the source to the target only.
    prediction_horizon : int, default=1
        The number of the next rows of the target that form its future. It is one whole number for the call.
    lag : number or list, default=0
        Moves the source in time against the target and W. A number estimates the quantity at that lag, and a list estimates it at
        every lag of the list, as ``sweep_grid={'lag': [...]}`` does. A positive lag compares X with the future of
        Y. A lag counts samples, or seconds with a ``sample_rate`` or a spike stream.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair, and a list of pairs
        ``[(i, j), ...]`` takes those pairs. Without a second signal the pairs are pairs of channels of the one
        recording. ``details[config_id]['mi_matrix']`` holds the value of each pair.

    Returns
    -------
    neural_mi.results.Results
    """
    streams = {'x': x, 'w': given} if x is not None else {'x': source, 'y': target, 'w': given}
    result = run(streams,
                 _quantity=Quantity('transfer_entropy', history_window=history_window,
                                    prediction_horizon=prediction_horizon, stride=stride, bidirectional=bidirectional),
                 lag=lag, pairwise=pairwise, **call)
    result.params['quantity'] = 'conditional_transfer_entropy'
    return result


@_named
def interaction_information(x, y, w, *, window_size=None, step_size=None, step_fraction=None,
                            **call) -> Results:
    r"""Interaction information :math:`II = I(X,W;Y) - I(X;Y) - I(W;Y)`.

    How much the information that X and Y share changes once a third population W is also observed. It is built
    from three MI estimates combined by a formula, on the data as given. The three signals have equal roles in the
    call, so they are passed by position.

    Parameters
    ----------
    x, y, w : array-like
        The data of the three populations, with the same leading (sample) dimension.
    window_size, step_size, step_fraction : number, optional
        The window of the call, as for :func:`mi`.

    Returns
    -------
    neural_mi.results.Results
    """
    result = run({'x': x, 'y': y, 'w': w}, _quantity='interaction', window_size=window_size, step_size=step_size,
                 step_fraction=step_fraction, **call)
    result.params['quantity'] = 'interaction_information'
    return result


# ---------------------------------------------------------------------------
# MI rate, instantaneous exchange, directed information rate
# ---------------------------------------------------------------------------
#
# A and C have different window lengths for all three. The joint term's X is the pair (A, C), each group at its
# own length, as for every difference.

@_named
def mi_rate(x, y, *, h: Union[int, list], half_width: Union[int, list], stride: int = 1, **call) -> Results:
    r"""MI rate :math:`I(X_{all}; Y_0 \mid Y_{past}(h))`, the two-sided, per-sample information rate as
    :math:`h \to \infty`.

    :math:`X_{all}` is a symmetric two-sided window of half-width ``half_width`` around the same time index as
    :math:`Y_0`. :math:`X_{all}` and :math:`Y_{past}(h)` generally differ in window length, and the joint term reads
    them as a pair. At ``h=0`` there is no conditioning, and one network estimates the quantity. ``THEORY.md``
    explains why the rate converges to its true value only once ``h`` covers the dependence structure of Y.

    Parameters
    ----------
    x, y : array-like, shape (T, n_channels)
        Raw time series with the same leading dimension.
    h : int or list of int
        The conditioning history of Y, in steps. See :func:`active_information_storage` for a list. At ``h=0``
        there is no history to condition on. The call then computes :math:`I(X_{-L..L}; Y_0)` with one network and
        warns.
    half_width : int or list of int
        The half-width of X_all, in steps. The full window spans ``2 * half_width + 1`` steps. It has no default,
        because the answer depends on it as much as on ``h``. Either ``h`` or ``half_width`` may be a list, and the
        other stays fixed. Both windows change the answer, so a curve that has flattened along one of them is no
        evidence on its own. Too narrow a window on X omits signal and reads low. Too little conditioning history
        reads high when the memory of Y comes from what it shares with X, and low when Y has private memory that
        its own past would cancel. Sweep one, fix it past its knee, then sweep the other. Lists for both raise,
        since the grid multiplies training runs for a reading that two sequential sweeps already give.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, y, _quantity=Quantity('mi_rate', h=h, half_width=half_width, stride=stride), **call)


@_named
def instantaneous_exchange(x, y, *, k: Union[int, list], stride: int = 1, **call) -> Results:
    r"""Instantaneous exchange :math:`I(X_0; Y_0 \mid X_{past}(k), Y_{past}(k))`.

    How much X and Y share at the same instant, beyond what their shared past already predicts.
    :math:`A=X_0` (window length 1) and :math:`C=[X_{past}(k) \Vert Y_{past}(k)]` (window length k) differ in
    length whenever ``k > 0``, and the joint term reads them as a pair. At ``k=0`` there is no conditioning, and
    one network estimates the quantity.

    Parameters
    ----------
    x, y : array-like, shape (T, n_channels)
        Raw time series with the same leading dimension.
    k : int or list of int
        The conditioning history of both X and Y, in steps. See :func:`active_information_storage` for a list. At
        ``k=0`` there is no past to condition on. The call then computes :func:`instantaneous_mi` with one network
        and warns.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, y, _quantity=Quantity('instantaneous_exchange', k=k, stride=stride), **call)


@_named
def directed_information_rate(*, source, target, k: Union[int, list], stride: int = 1, **call) -> Results:
    r"""Directed information rate :math:`I(X_{past}(k), X_0; Y_0 \mid Y_{past}(k))` from the source X to the
    target Y.

    The call computes it from its own :math:`A`/:math:`B`/:math:`C` arrays. The identity
    :math:`\text{TE}_{X\to Y} + \text{instantaneous exchange}` is exact on the oracle, but going through it would
    carry the small, high-variance residual of TE into this estimate (``THEORY.md``). :math:`A=[X_{past}(k) \Vert
    X_0]` (window length k+1) and :math:`C=Y_{past}(k)` (window length k) differ by one position whenever
    ``k > 0``. The joint term reads them as a pair, so :math:`X_0` is kept.

    The first input of the first network holds the past and the present of the source and the past of the target.
    The first input of the second network holds the past of the target alone. The second input of both holds the
    present of the target.

    Parameters
    ----------
    source, target : array-like, shape (T, n_channels)
        Raw time series with the same leading dimension. The value depends on their order, so the call names them.
    k : int or list of int
        The history of both the source and the target, in steps. See :func:`active_information_storage` for a
        list. At ``k=0`` there is no past to condition on. The call then computes :func:`instantaneous_mi` with one
        network and warns.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(source, target, _quantity=Quantity('directed_information_rate', k=k, stride=stride), **call)


# ---------------------------------------------------------------------------
# Any quantity defined by time offsets
# ---------------------------------------------------------------------------

@_named
def offset_quantity(data: Dict[str, Any], spec: Dict[str, Any], *, stride: int = 1, **call) -> Results:
    r"""The quantity that a spec of time offsets defines, :math:`I(A; B \mid C)`, for one without a function of its
    own.

    Every named quantity defined by time offsets is such a spec. This function runs any other in the way they run.
    The rows come from :func:`neural_mi.data.offsets.build_offset_arrays`. Their geometry reaches the leak checks of
    the split, the chunks of the rigorous correction and the blocks of the permutation test. Rows built by hand
    and passed to :func:`mi` do not carry it. A spec with a C group is a difference of two networks whose joint
    term reads the pair (A, C). A spec without one is one MI estimate.

    Parameters
    ----------
    data : dict of str to array-like
        The streams by name, each ``(T, n_channels)`` with the same ``T``. With ``processing=`` the names are
        ``'x'``, ``'y'`` and ``'w'``. They say which processor reads each stream. The streams then go onto one grid
        of rows one step wide first.
    spec : dict
        ``{'A': [...], 'B': [...], 'C': [...]}``, each group a list of ``(stream, offset)`` pairs, the offsets
        counting steps with the past negative. C is optional. See
        :func:`neural_mi.data.offsets.build_offset_arrays`. ``result.params['spec']`` records the spec.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    if call['processing'] is not None and set(data) - {'x', 'y', 'w'}:
        raise ValueError(
            f"With processing=, offset_quantity() reads its streams with the processors of "
            f"'x', 'y' and 'w', and data names {sorted(set(data) - {'x', 'y', 'w'})}. Name the "
            f"streams 'x', 'y' and 'w', or pass regular (T, n_channels) series without processing=."
        )
    return run(dict(data), _quantity=Quantity('offset_quantity', spec=spec, stride=stride), **call)


# ---------------------------------------------------------------------------
# Two measurements that are no MI value: a number of dimensions and a scale
# ---------------------------------------------------------------------------

@_named
def dimensionality(x, y=None, *, window_size=None, step_size=None, step_fraction=None,
                   embedding_dims: Union[list, range, str] = 'auto', n_restarts: int = 4,
                   plateau_fraction: float = 0.95, reference_dim: Union[int, str] = 'auto',
                   channel_split_method: str = 'random', n_channel_splits: Optional[int] = None,
                   temporal_lag: int = 1, first_side_channels: Optional[list] = None, confirm_steps: int = 3,
                   warn_restart_spread_above: float = 0.1, warn_reference_held_out_shortfall_above: float = 0.1,
                   **call) -> Results:
    r"""The number of embedding dimensions that carry what two views share.

    The function estimates the MI at a series of embedding sizes with the hybrid critic. At each size the best of
    ``n_restarts`` networks counts, and the curve is the running maximum over the sizes. The reading is the
    smallest size whose curve reaches ``plateau_fraction`` of its plateau. It bounds from above the number of
    dimensions that carry that fraction of the shared information (``reference/THEORY.md``). With ``y`` the two
    views are X and Y. Without ``y`` they are two parts of X. ``result.get('dimension_at_most')`` gives the
    reading.

    Parameters
    ----------
    x, y : array-like
        The two views, as for :func:`mi`. Without ``y``, ``channel_split_method`` divides X into two views.
    window_size, step_size, step_fraction : number, optional
        The window of the call, as for :func:`mi`.
    embedding_dims : list, range or 'auto', default='auto'
        The embedding sizes to fit. ``'auto'`` chooses them from the participation ratio of the reference fit, and
        the grid of each split stops once ``confirm_steps`` sizes in a row reach the threshold. A list or a range
        fits every size that it holds.
    n_restarts : int, default=4
        The networks trained at each size of each split. The best one counts.
    plateau_fraction : float, default=0.95
        The fraction of the plateau that the curve must reach. The reading is the smallest size that reaches it.
    reference_dim : int or 'auto', default='auto'
        The embedding size of the large reference fit that runs first. ``'auto'`` fits 64 and fits the reference
        again at a larger size when its participation ratio comes close to 64.
    channel_split_method : str, default='random'
        Without ``y``, how X is divided into two views: ``'random'`` (two random halves of the channels),
        ``'spatial'`` (the channels divided at the midpoint), ``'lagged'`` (X against X at ``temporal_lag``), or,
        for image data, ``'horizontal'``, ``'vertical'``, ``'row_interleaved'``, ``'col_interleaved'``,
        ``'diagonal'`` and ``'antidiagonal'``.
    n_channel_splits : int, optional
        The number of random divisions of the channels of X (5 when None). Only ``'random'`` draws more than one.
        No two of its divisions are the same, so a few channels can give fewer of them. A call with ``y`` refuses
        it.
    temporal_lag : int, default=1
        The lag of ``channel_split_method='lagged'``, in samples.
    first_side_channels : list of int, optional
        The channels of the first view. The second view gets the other channels. A list selects this division of
        the channels in place of ``channel_split_method``.
    confirm_steps : int, default=3
        The sizes in a row that must reach the threshold. They stop the default grid of a split, and the call warns
        when fewer of them confirm a reading.
    warn_restart_spread_above : float, default=0.1
        The call warns when the restarts at a size below the reading differ by more than this share of the
        plateau.
    warn_reference_held_out_shortfall_above : float, default=0.1
        The call warns when the held-out MI of the reference networks falls short of their training MI by more
        than this share of it.

    Returns
    -------
    neural_mi.results.Results
    """
    settings = dict(embedding_dims=embedding_dims, n_restarts=n_restarts, plateau_fraction=plateau_fraction,
                    reference_dim=reference_dim, channel_split_method=channel_split_method,
                    n_channel_splits=n_channel_splits, temporal_lag=temporal_lag,
                    first_side_channels=first_side_channels, confirm_steps=confirm_steps,
                    warn_restart_spread_above=warn_restart_spread_above,
                    warn_reference_held_out_shortfall_above=warn_reference_held_out_shortfall_above)
    return run(x, y, _procedure='dimensionality', _settings=settings, window_size=window_size, step_size=step_size,
               step_fraction=step_fraction, **call)


@_named
def coding_precision(x, y, *, window_size=None, step_size=None, step_fraction=None, corruption_levels: list,
                     corrupted_signal: str = 'x',
                     corruption_method: str = 'rounding', n_noise_draws: int = 50,
                     threshold_fraction: Union[float, list] = 0.9, **call) -> Results:
    r"""The corruption level at which the information between two signals falls: the precision of the code.

    The function trains one network on the two signals at full precision. It then evaluates the frozen network on
    copies of its training rows that are corrupted at each level of ``corruption_levels``. The coding precision is
    the smallest level at which the MI falls below ``threshold_fraction`` of the MI at full precision.
    ``result.get('coding_precision')`` gives it.

    Parameters
    ----------
    x, y : array-like
        The two signals, as for :func:`mi`.
    window_size, step_size, step_fraction : number, optional
        The window of the call, as for :func:`mi`.
    corruption_levels : list of float
        The corruption levels :math:`\tau` to evaluate.
    corrupted_signal : {'x', 'y', 'both'}, default='x'
        The signal that is corrupted.
    corruption_method : {'rounding', 'noise'}, default='rounding'
        ``'rounding'`` moves each value to the centre of its bin of width :math:`\tau`. ``'noise'`` adds uniform
        jitter on :math:`[-\tau/2, \tau/2]`. Either way, entries that contain no measurement, such as unused
        spike-time slots, stay as they are.
    n_noise_draws : int, default=50
        The noise draws at each level under ``'noise'``.
    threshold_fraction : float or list, default=0.9
        The coding precision is the smallest level at which the MI falls below this fraction of the MI at full
        precision. A list gives one threshold for each value.

    Returns
    -------
    neural_mi.results.Results
    """
    settings = dict(corruption_levels=corruption_levels, corrupted_signal=corrupted_signal,
                    corruption_method=corruption_method, n_noise_draws=n_noise_draws,
                    threshold_fraction=threshold_fraction)
    return run(x, y, _procedure='precision', _settings=settings, window_size=window_size, step_size=step_size,
               step_fraction=step_fraction, **call)
