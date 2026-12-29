# neural_mi/quantities.py
"""The functions of the quantities. Each quantity is a function of its own.

Every function builds the request of its quantity (:class:`~neural_mi.analysis.quantity.Quantity`) and calls the
engine (:func:`neural_mi.engine.run`, which the package does not export). The engine returns a
:class:`~neural_mi.results.Results`. No function adds estimation logic of its own.

The functions split by whether the quantity has a conditioning set:

* **Unconditioned**, :math:`I(A;B)`, one network per repeat: :func:`mi`, :func:`active_information_storage`,
  :func:`predictive_information` and :func:`cross_predictive_information`.
* **Conditioned**, :math:`I(A;B \\mid C)`, the difference of two larger estimates: :func:`conditional_mi`,
  :func:`transfer_entropy`, :func:`conditional_transfer_entropy`, :func:`mi_rate`,
  :func:`instantaneous_exchange` and :func:`directed_information_rate`. The joint term reads the pair (A, C),
  each group at its own window length.
* **A combination of three estimates**: :func:`interaction_information`.

Two functions measure something other than an MI value. :func:`dimensionality` reports a number of embedding
dimensions, and :func:`coding_precision` reports a scale. Their arguments are the settings of their analysis.

Every conditioned quantity and the combination report an ``error_amplification``, because a small difference of
two large estimates inherits their error magnified. Amplification says how fragile the arithmetic is. Whether the
result is distinguishable from zero is a separate question that only repeats can settle, through ``estimate_std`` or a
permutation test.

A signal is passed by position as ``x``, ``y`` and ``w``. The value of four quantities changes when their two
signals change places (:data:`DIRECTED`). Their functions take the two signals by name, as ``source`` and
``target``, so that the order of the arrays cannot be mixed up. The engine reads the source as X and the target
as Y. A third signal that a quantity is conditioned on is ``given``.

Every function takes the same other arguments: the two steps ``rigorous`` and ``permutation``,
the groups of settings and the settings of the run. They are written once (:data:`SHARED`), and each signature
lists them, so that ``help()`` and an editor show them. The two measurements take every one of them but the two
steps (:data:`MEASUREMENTS`). One check reads every call before the engine sees it
(:func:`_named`). A keyword that the function does not take stops the call with the message of the rule on a name
that a place does not have (:mod:`neural_mi.places`). A group or a step that is not written in its one form stops
the call as well (:func:`neural_mi.config.check_form`).

A window of a quantity (``history_window``, ``future_window``, ``half_window_x``) and the window of a call
(``window_size``) take a scalar or a list. A list runs every value, in parallel across ``n_workers``, and the values
are configurations of one :class:`~neural_mi.results.Results`.
"""
import functools
import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from neural_mi.analysis.analyses import ANALYSES, refusal
from neural_mi.analysis.quantity import QUANTITIES, Quantity
from neural_mi.config import (GROUPS, STEPS, Categorical, Continuous, Estimator, Evaluation, Model, Output,
                              Permutation, Preprocessing, Rigorous, Spikes, Split, Training, check_form)
from neural_mi.data.offsets import signals_by_name
from neural_mi.defaults import ARGUMENTS, default_of
from neural_mi.engine import run
from neural_mi.places import (ARGUMENTS_OF_THE_CALL, function_place, grid_keys, grid_place, listed_as, name_error,
                              plain, register_function)
from neural_mi.results import Results

# A signal as a function takes it: an array or a tensor of samples or of rows built already, a list, a tuple or a table
# of pandas with the numbers of such an array, or a record of the signal.
Signal = Union[np.ndarray, torch.Tensor, Sequence, pd.DataFrame, pd.Series, Continuous, Spikes, Categorical]
# A value of the window of a call, or a list of values that each run as a configuration of the result.
Window = Optional[Union[float, List[float]]]
# A lag, or a list of lags that each run as a configuration of the result.
Lag = Union[float, List[float]]
# True for every pair of channels, or a list of the pairs (i, j).
Pairs = Union[bool, List[Tuple[int, int]]]

# The functions whose value depends on the order of their two signals. They take the two signals by the required
# keywords `source` and `target`.
DIRECTED = ('transfer_entropy', 'conditional_transfer_entropy', 'directed_information_rate',
            'cross_predictive_information')

# The arguments that hold the signals of a call. They are no argument of the quantity.
SIGNAL_ARGUMENTS = ('x', 'y', 'w', 'data', 'source', 'target', 'given')

# The functions of the two measurements that are no MI value: a number of dimensions and a scale. Each runs the
# analysis of its name (analysis/analyses.py, ANALYSES). Their analyses refuse the two steps `rigorous` and
# `permutation`, so they do not list them. Their own arguments are the settings of their analysis, and none of them is
# a key of a grid.
MEASUREMENTS = tuple(spec.function for spec in ANALYSES.values() if spec.function is not None)


def _shared(name: str, default: Any, annotation: Any) -> inspect.Parameter:
    return inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=annotation)


# The two steps `rigorous` and `permutation`, the groups of settings and the settings of the run. Every function takes
# them in this order after its own arguments. The functions of MEASUREMENTS take all of them but the two steps.
SHARED = (
    _shared('rigorous', False, Union[bool, Rigorous]),
    _shared('permutation', False, Union[bool, Permutation]),
    _shared('preprocessing', None, Optional[Preprocessing]),
    _shared('model', None, Optional[Model]),
    _shared('training', None, Optional[Training]),
    _shared('evaluation', None, Optional[Evaluation]),
    _shared('split', None, Optional[Split]),
    _shared('estimator', None, Optional[Estimator]),
    _shared('output', None, Optional[Output]),
    _shared('sweep_grid', None, Optional[Dict[str, Any]]),
    _shared('n_repeats', ARGUMENTS['n_repeats']['default'], int),
    _shared('equalize_rows', ARGUMENTS['equalize_rows']['default'], bool),
    _shared('n_workers', ARGUMENTS['n_workers']['default'], int),
    *(_shared(name, default_of(name), annotation) for name, annotation in ARGUMENTS_OF_THE_CALL.items()),
)

# The description of the shared arguments. The docstring of every function ends with it. A measurement leaves out
# the two steps.
_HEADING = """
    Other Parameters
    ----------------
"""
_STEPS_DOC = """    rigorous : bool or Rigorous, default=False
        Extrapolates each repeat to infinite data (the rigorous correction). ``True`` takes the defaults of the
        fit, and ``Rigorous(...)`` sets them.
    permutation : bool or Permutation, default=False
        Tests every row of the result against a null built by rerunning the call with the first signal moved in
        time (the source of a function with a direction), and adds a ``p_value`` column. For the pairs of the
        channels of one recording, the first channel of each pair moves and the second stays in place. ``True``
        takes the defaults of the test, and ``Permutation(...)`` sets them.
"""
_SETTINGS_DOC = """    preprocessing, model, training, evaluation, split, estimator, output : objects of their classes, optional
        The groups of settings: the transforms of the signals, the networks, their training, how an estimate is
        read from a training run and checked, the split of the rows, the estimator and the output. Each is an object
        of its class, as in ``model=Model(embedding_dim=16)``. A group that is left out has its defaults.
        ``reference/PARAMETERS.md`` describes each group.
    sweep_grid : dict, optional
        Setting names mapped to the values to run. Every combination of values is one configuration.
    n_repeats : int, default=1
        {repeats}
    equalize_rows : bool, default=False
        Every point of a grid that changes the number of rows, such as a list of lags or of window sizes, keeps as
        many rows as the point with the fewest rows has: its first ones. The pairs of channels and the two directions
        of a transfer entropy keep one number of rows in the same way, with or without a grid.
    n_workers : int, default=1
        Worker processes. A list of windows runs its values in parallel. Otherwise the workers run the training
        tasks of the call.
    warn_networks_above : int, default=100
        The call warns when it trains more networks than this, the runs of a permutation test included.
    seed : int, optional
        The random seed. Without one, the call draws a seed and records it in ``Results.settings['seed']``.
    device : str, optional
        The compute device, ``'cpu'``, ``'cuda'`` or ``'mps'``. None trains on the CPU unless a GPU, timed on the
        first network of the call, is clearly faster.
    verbose : bool, optional
        True shows the informational log lines of the call, and False hides them. None keeps the level set by
        ``nmi.set_verbosity()``.
    show_progress : bool, default=True
        Progress bars.
"""


def _shared_doc(name: str) -> str:
    """The description of the shared arguments of the function ``name``. A measurement has no two steps and refuses
    repeats, and the table of the analyses gives the reason."""
    if name in MEASUREMENTS:
        return _HEADING + _SETTINGS_DOC.format(repeats=f"Takes 1 only, because {refusal(name, 'repeats')}.")
    return _HEADING + _STEPS_DOC + _SETTINGS_DOC.format(
        repeats="How many times each configuration runs. Each repeat trains its networks from seeds of its own.")


def _with_direction(function: str, signature: inspect.Signature) -> str:
    """The sentence that writes a call of a function with a direction, with every argument that it needs."""
    required = [p.name for p in signature.parameters.values()
                if p.kind is p.KEYWORD_ONLY and p.default is p.empty and p.name not in ('source', 'target')]
    return f"Write {function}(source=..., target=..., {', '.join(f'{name}=...' for name in required)})."


def _refuse_keyword(function: str, signature: inspect.Signature, keyword: str) -> None:
    """Refuse a keyword that ``function`` does not take. A signal that the function takes in another form gets that
    form. Every other keyword gets the message of the rule on a name that a place does not have."""
    start = f"{function}() takes no `{keyword}`."
    if function in DIRECTED and keyword in ('x', 'y'):
        raise TypeError(f"{start} Its two signals are `source` and `target`, because its value depends on their order. "
                        f"{_with_direction(function, signature)}")
    if 'data' in signature.parameters and keyword in SIGNAL_ARGUMENTS:
        raise TypeError(f"{start} It takes its signals as one dict by name, as in "
                        f"{function}({{'x': x, 'y': y}}, spec).")
    third = {'given': 'w', 'w': 'given'}.get(keyword)
    if third in signature.parameters:
        raise TypeError(f"{start} Its third signal is `{third}`, as in {function}(..., {third}=...).")
    raise name_error(function_place(function), keyword)


def _check_direction(function: str, signature: inspect.Signature, args: tuple, kwargs: dict) -> None:
    """Refuse a call of a function with a direction that does not name its two signals as ``source`` and
    ``target``."""
    written = _with_direction(function, signature)
    named = [role for role in ('source', 'target') if kwargs.get(role) is not None]
    args = args or ((kwargs['x'],) if kwargs.get('x') is not None else ())
    if len(args) == 1 and args[0] is None:
        _refuse_missing(function, 'x')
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


def _without_given(function: str) -> str:
    """The key in ``QUANTITIES`` of the quantity of ``function``: the name of the function, or without an entry of that
    name the name of the function of the same quantity without its third signal."""
    return function if function in QUANTITIES else function.replace('conditional_', '')


def _refuse_missing(function: str, signal: str) -> None:
    """Refuse a signal that a call of ``function`` passes as None. The signal that a quantity is conditioned on
    names the function of the same quantity without it."""
    if signal == 'given':
        raise TypeError(f"{function}() needs `given`, the signal that it is conditioned on. "
                        f"nmi.{function.replace('conditional_', '')}() is the same quantity without it.")
    raise TypeError(f"{function}() needs the signal `{signal}`, and it got None.")


def _refuse_binding(function: str, signature: inspect.Signature, args: tuple, kwargs: dict) -> None:
    """Refuse a call whose arguments do not fit the signature of ``function``: too many signals by position, or an
    argument without a default that the call left out. A missing ``given`` gets the message of
    :func:`_refuse_missing`, which names the function of the quantity without it."""
    parameters = list(signature.parameters.values())
    by_position = [p.name for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(args) > len(by_position):
        raise TypeError(f"{function}() takes {len(by_position)} signal{'' if len(by_position) == 1 else 's'} by "
                        f"position: {listed_as([f'`{n}`' for n in by_position])}. The call gave {len(args)}.")
    given = set(by_position[:len(args)]) | set(kwargs)
    for p in parameters:
        if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and p.name not in given:
            if p.name == 'given':
                _refuse_missing(function, p.name)
            raise TypeError(f"{function}() needs {'the signal ' if p.name in SIGNAL_ARGUMENTS else ''}`{p.name}`.")


def _named(function):
    """Make ``function`` the public function of its quantity.

    ``function`` lists the signals and the arguments of its quantity, and ``**call`` for the shared arguments
    (:data:`SHARED`). Its signature gets every shared argument. Its docstring gets their description. Every call
    goes through one check before the engine sees it. A keyword that the function does not take stops the call
    with the message of the rule on a name that a place does not have. A function with a direction refuses signals
    that are not named ``source`` and ``target``. The check refuses a missing argument and a signal
    passed as None. A group or a step that is not written in its one form stops the call, and so does a key of
    ``sweep_grid`` that the grid of the function does not take. The function is registered as a place of the rule
    (:mod:`neural_mi.places`).
    """
    name = function.__name__
    own = [p for p in inspect.signature(function).parameters.values() if p.kind is not p.VAR_KEYWORD]
    # The arguments of a measurement are the settings of its analysis, and those of a quantity over time are the
    # parameters of its kind. Their defaults live in the entry of ANALYSES or of QUANTITIES, and the signature reads
    # them. A required setting is a required argument.
    declared = ANALYSES[name].settings if name in ANALYSES else QUANTITIES[_without_given(name)].parameters
    own = [p.replace(default=p.empty if declared[p.name].get('required') else declared[p.name].get('default'))
           if p.name in declared else p for p in own]
    shared = [p for p in SHARED if not (name in MEASUREMENTS and p.name in STEPS)]
    signature = inspect.signature(function).replace(parameters=own + shared)
    accepted = set(signature.parameters)
    # The signals that the function needs. A function with a direction checks its two signals by name.
    required = [p.name for p in own if p.name in SIGNAL_ARGUMENTS and p.default is p.empty
                and not (name in DIRECTED and p.name in ('source', 'target'))]

    # The shared arguments that the function does not take, the two steps of a measurement, reach the engine with
    # their defaults (SHARED).
    fixed = {p.name: p.default for p in SHARED if p.name not in signature.parameters}

    @functools.wraps(function)
    def checked(*args, **kwargs):
        for keyword in kwargs:
            if keyword not in accepted:
                _refuse_keyword(name, signature, keyword)
        # An argument given as None is an argument that the call does not give, so its default applies. A signal given
        # as None stays, and the checks below name it. A switch of NumPy counts as the one of Python. The other
        # arguments are read where the engine checks them.
        kwargs = {keyword: plain(value) if isinstance(value, np.bool_) else value for keyword, value in kwargs.items()
                  if value is not None or keyword in SIGNAL_ARGUMENTS}
        if name in DIRECTED:
            _check_direction(name, signature, args, kwargs)
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            _refuse_binding(name, signature, args, kwargs)
            raise
        for signal in required:
            if bound.arguments.get(signal) is None:
                _refuse_missing(name, signal)
        # A signal is an array or a record of its kind. custom_quantity() alone takes a dict of the signals.
        for signal in SIGNAL_ARGUMENTS:
            if name != 'custom_quantity' and isinstance(bound.arguments.get(signal), dict):
                raise TypeError(f"{name}() takes `{signal}` as an array or as a record of its kind, as in "
                                f"nmi.Continuous(data). It is a dict. custom_quantity() takes the signals of a call as "
                                f"a dict.")
        if name == 'custom_quantity':
            bound.arguments['data'] = signals_by_name(name, bound.arguments['data'])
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
                raise name_error(grid_place(name), key)
        bound.apply_defaults()
        # The engine names the function of the call in its messages, and it reads from the keywords that the caller
        # wrote which settings of the analysis the caller wrote.
        return function(*bound.args, **bound.kwargs, **fixed, _function=name, _written=frozenset(kwargs))

    checked.__signature__ = signature
    checked.__doc__ = f"{inspect.cleandoc(function.__doc__)}\n\n{inspect.cleandoc(_shared_doc(name))}\n"
    # A function of a measurement does not take the two steps, and the table of the analyses gives the reason.
    register_function(name, tuple(signature.parameters),
                      own=() if name in MEASUREMENTS else tuple(p.name for p in own if p.name not in SIGNAL_ARGUMENTS),
                      refused={step: refusal(name, step) for step in STEPS
                               if name in MEASUREMENTS and refusal(name, step) is not None},
                      sets_itself=tuple(ANALYSES[name].sets_itself) if name in ANALYSES else ())
    return checked


# ---------------------------------------------------------------------------
# Plain MI and conditional MI
# ---------------------------------------------------------------------------

@_named
def mi(x: Signal, y: Optional[Signal] = None, *, window_size: Window = None, step_size: Window = None,
       step_fraction: Window = None, lag: Lag = 0, pairwise: Pairs = False,
       **call) -> Results:
    r"""Mutual information :math:`I(X;Y)` between two signals.

    One network estimates it on each repeat. :func:`conditional_mi` is the same quantity given a third signal.

    ``mi(x, y)`` takes the rows as given, one row for each observation. The rows carry no order in time, so the
    rigorous correction cuts them in a random order. ``mi(x, y, window_size=1)`` reads the rows as the samples of
    a recording, one sample for each row. Its chunks are contiguous in time. The leak checks of the split apply to
    them. ``mi(x, y, window_size=10)`` reads windows of 10 samples. It gives the MI of blocks of the two recordings.
    On the same arrays and seed the first two calls can differ with a random split and an evaluation subset.

    Parameters
    ----------
    x, y : array-like or record of a signal
        The two signals. A record says what a signal is and how to read it: ``nmi.Continuous(data)`` for an array
        of the shape ``(n_samples, n_channels)``, ``nmi.Spikes(spike_times)`` for a list of 1-D arrays of spike
        times, one for each channel, and ``nmi.Categorical(labels)`` for labels. A plain array of one or two
        dimensions is a continuous signal without a clock when the call has a window. Without a window a plain
        array holds rows that are built already, of the shape ``(n_samples, n_channels)`` or
        ``(n_samples, n_channels, window_size)``, with the same number of rows in both signals. An array of one
        dimension is one channel. A list, a tuple and a table of pandas give the result of the array of their numbers.
    window_size, step_size, step_fraction : number, optional
        The window of the call. It cuts the rows of every signal that the call reads: a record of a signal
        (:class:`~neural_mi.Continuous`, :class:`~neural_mi.Spikes`, :class:`~neural_mi.Categorical`) and a plain
        array of one or two dimensions. Such an array is a continuous signal without a clock. ``window_size`` is in the unit
        of time of the signals: seconds for spikes and for a signal with ``timestamps`` or a ``sample_rate``, and
        samples otherwise. ``step_size`` is the distance between the starts of two windows. ``step_fraction`` writes
        the step as a fraction of ``window_size``. Without a step the windows tile the recording. Without
        ``window_size`` a plain array holds its rows as given.
    lag : number or list, default=0
        Moves ``x`` in time against ``y``. A number estimates the quantity at that lag, and a list estimates it at
        every lag of the list, as ``sweep_grid={'lag': [...]}`` does. A positive lag compares ``x`` with the future
        of ``y``. With a window a lag is in the unit of time of the window of each signal. Without one it counts rows.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair, and a list of pairs
        ``[(i, j), ...]`` takes those pairs. Without a second signal the pairs are pairs of channels of the one
        recording. ``details[config_id]['estimate_matrix']`` holds the value of each pair.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, y, _quantity=Quantity('mi'), window_size=window_size, step_size=step_size,
               step_fraction=step_fraction, lag=lag, pairwise=pairwise, **call)


@_named
def conditional_mi(x: Signal, y: Optional[Signal] = None, *, given: Signal, window_size: Window = None,
                   step_size: Window = None, step_fraction: Window = None, lag: Lag = 0, pairwise: Pairs = False,
                   **call) -> Results:
    r"""Conditional mutual information :math:`I(X;Y \mid W)`: the information that X and Y share beyond what a
    third signal W explains.

    The call estimates :math:`I(X,W;Y)` and :math:`I(W;Y)` with one network each on the same rows and reports their
    difference. The first network reads X and W as a pair, each part on a branch of its own and at its own window
    length. :func:`mi` is the same quantity without W.

    Parameters
    ----------
    x, y : array-like
        The two signals, as for :func:`mi`.
    given : array-like or record of a signal
        The third signal W, as for :func:`mi`.
    window_size, step_size, step_fraction : number, optional
        The window of the call, as for :func:`mi`.
    lag : number or list, default=0
        Moves ``x`` in time against ``y`` and ``given``. A number estimates the quantity at that lag, and a list
        estimates it at every lag of the list, as ``sweep_grid={'lag': [...]}`` does. A positive lag compares ``x``
        with the future of ``y``. With a window a lag is in the unit of time of the window of each signal. Without one
        it counts rows.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair, and a list of pairs
        ``[(i, j), ...]`` takes those pairs. Without a second signal the pairs are pairs of channels of the one
        recording. ``details[config_id]['estimate_matrix']`` holds the value of each pair.

    Returns
    -------
    neural_mi.results.Results
    """
    streams = {'x': x, 'w': given} if y is None else {'x': x, 'y': y, 'w': given}
    return run(streams, _quantity=Quantity('conditional_mi'), window_size=window_size, step_size=step_size,
               step_fraction=step_fraction, lag=lag, pairwise=pairwise, **call)


# ---------------------------------------------------------------------------
# Unconditioned quantities over time
# ---------------------------------------------------------------------------

@_named
def active_information_storage(x: Signal, *, history_window: Union[int, list], future_window: Union[int, list],
                               stride: int, **call) -> Results:
    r"""Active information storage :math:`I(X_{past}; X_0)`.

    How much a window of X's own past predicts its present: the ``history_window`` steps of X before the present
    against its ``future_window`` steps from the present on.

    Parameters
    ----------
    x : array-like, shape (n_samples, n_channels)
        A raw time series, or a record of a signal that the call reads at its time step: one sample of a
        continuous signal or the ``bin_size`` of spikes.
    history_window : int or list of int
        The length of the history, a whole number of steps of at least 1. A list runs every value. Each value is one
        configuration of the result, with ``history_window`` a column of ``dataframe``.
    future_window : int or list of int, default=1
        The length of the future window, a whole number of steps of at least 1. 1 is the present. A list runs every
        value, as for ``history_window``.
    stride : int, default=1
        The distance between consecutive rows of the arrays that the call builds, in steps of its grid. A step is a
        sample of a signal or a bin of a spike signal. At 1, every valid
        position becomes a row, and neighbours share all but one of their samples. That is the densest sampling of
        the recording. It overstates the InfoNCE ceiling the most, since the ceiling counts rows without knowing
        how many are near copies. A larger stride thins the rows without changing which quantity is measured. It
        counts whole steps, because these quantities have no single window length that a fraction such as the
        ``step_fraction`` of a call could refer to.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, _quantity=Quantity('active_information_storage', history_window=history_window,
                                     future_window=future_window, stride=stride), **call)


@_named
def predictive_information(x: Signal, *, history_window: Union[int, list],
                           future_window: Optional[Union[int, list]], stride: int, **call) -> Results:
    r"""Predictive information :math:`I(X_{past}; X_{fut})`.

    How much a window of a process's own past tells about a window of its future. Without ``future_window`` the two
    windows have the same length, so ``history_window`` sets both.

    Excess entropy is the limit of this quantity as the two windows grow. Sweep ``history_window`` to read it. Where
    the curve plateaus, the plateau is that limit. Where it keeps climbing, no finite excess entropy exists for the
    process, and the growth law is the result.

    Parameters
    ----------
    x : array-like, shape (n_samples, n_channels)
        A raw time series.
    history_window : int or list of int
        The length of the past window. See :func:`active_information_storage` for a list.
    future_window : int or list of int, optional
        The length of the future window. Without it the future window is as long as the past window.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, _quantity=Quantity('predictive_information', history_window=history_window,
                                     future_window=future_window, stride=stride), **call)


@_named
def cross_predictive_information(*, source: Signal, target: Signal, history_window: Union[int, list],
                                 future_window: Optional[Union[int, list]], stride: int,
                                 **call) -> Results:
    r"""Cross-predictive information :math:`I(X_{past}; Y_{fut})` from the source X to the target Y.

    The two-process form of predictive information: the past of one process against the future of the other. The
    future window is as long as the past window unless ``future_window`` sets it. It is unconditioned, so it trains
    one network and subtracts nothing. It measures the shared predictive content without isolating the unique
    contribution of the source. Transfer entropy conditions for that contribution. The name is descriptive. The
    literature calls this quantity predictive information too and measures it in this cross-process form.

    The first input of the network holds the past of the source. The second input holds the future of the target,
    its ``future_window`` steps from the present on.

    Parameters
    ----------
    source, target : array-like, shape (n_samples, n_channels)
        The two signals, with the same leading dimension. The value depends on their order, so the call names them.
    history_window : int or list of int
        The length of the past window of the source. See :func:`active_information_storage` for a list.
    future_window : int or list of int, optional
        The length of the future window of the target. Without it the future window is as long as the past window.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(source, target, _quantity=Quantity('cross_predictive_information', history_window=history_window,
                                                  future_window=future_window, stride=stride), **call)


# ---------------------------------------------------------------------------
# Transfer entropy and interaction information
# ---------------------------------------------------------------------------

@_named
def transfer_entropy(x: Optional[Signal] = None, *, source: Optional[Signal] = None, target: Optional[Signal] = None,
                     history_window: Union[int, list], future_window: Union[int, list],
                     both_directions: bool, stride: int, lag: Lag = 0, pairwise: Pairs = False,
                     **call) -> Results:
    r"""Transfer entropy :math:`\text{TE}_{X\to Y} = I(Y_0; X_{past} \mid Y_{past})` from the source X to the
    target Y.

    How much of the present of the target is predicted by the past of the source beyond what the past of the
    target already predicts. :func:`conditional_transfer_entropy` is the same quantity given a third signal.

    TE is a difference of two separately trained MI estimates, and on real recordings the difference is often small
    relative to both. The result's ``error_amplification`` reports
    :math:`(|I(XY_{past};Y_0)| + |I(Y_{past};Y_0)|)\,/\,|\text{TE}|`. The library warns when the factor is large.
    Amplification is a property of the decomposition. Whether the answer is measurable is a separate question that
    repeats settle. Run several with ``n_repeats=...`` and compare ``estimate_mean`` with ``estimate_std`` before
    reporting a value.

    Each of the two networks reads pasts on its first input and the future of the target on its second input. The
    first input of the first network holds the pasts of the source and of the target. The first input of the second
    network holds the past of the target alone. The second input of both holds the next ``future_window``
    steps of the target.

    Parameters
    ----------
    x : array-like, optional
        One recording alone, with ``pairwise``: the pairs are pairs of its channels, each from its first channel
        to its second.
    source, target : array-like, shape (n_samples, n_channels)
        Raw time series with the same leading dimension. The call builds its own history and prediction arrays, so
        do not window these first. Records of signals, as in ``nmi.Spikes(spike_times, bin_size=...)``, put spike
        times or signals on separate clocks onto one grid of rows one step wide.
    history_window : int or list of int
        The length of the history of the source and of the target. See :func:`active_information_storage` for a
        list.
    future_window : int or list of int, default=1
        The number of the next steps of the target that form its future. A list runs every value, as for
        ``history_window``.
    both_directions : bool, default=False
        Also estimate the transfer entropy from the target to the source, and the directionality index. With
        ``rigorous=True`` the correction extrapolates each direction.
    stride : int, default=1
        See :func:`active_information_storage`.
    lag : number or list, default=0
        Moves the source in time against the target. A number estimates the quantity at that lag, and a list estimates it at
        every lag of the list, as ``sweep_grid={'lag': [...]}`` does. A positive lag compares the source with the
        future of the target. A lag counts the steps of the grid of the function, so it is a whole
        number. A step is a sample of a signal or a bin of a spike signal.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair, and a list of pairs
        ``[(i, j), ...]`` takes those pairs. Without a second signal the pairs are pairs of channels of the one
        recording. ``details[config_id]['estimate_matrix']`` holds the value of each pair.

    Returns
    -------
    neural_mi.results.Results
    """
    signals = (x, None) if x is not None else (source, target)
    return run(*signals, _quantity=Quantity('transfer_entropy', history_window=history_window,
                                            future_window=future_window, stride=stride,
                                            both_directions=both_directions), lag=lag, pairwise=pairwise, **call)


@_named
def conditional_transfer_entropy(x: Optional[Signal] = None, *, source: Optional[Signal] = None,
                                 target: Optional[Signal] = None, given: Signal, history_window: Union[int, list],
                                 future_window: Union[int, list], both_directions: bool, stride: int,
                                 lag: Lag = 0, pairwise: Pairs = False, **call) -> Results:
    r"""Conditional transfer entropy :math:`\text{TE}_{X\to Y}(W) = I(Y_0; X_{past} \mid Y_{past}, W_{past})` from
    the source X to the target Y, given a third signal W.

    Transfer entropy with the history of a third signal on the conditioning side. It controls for how much of the
    apparent influence of the source on the target a third process W already explains. :func:`transfer_entropy`
    is the same quantity without W.

    Each of the two networks reads pasts on its first input and the future of the target on its second input. The
    first input of the first network holds the pasts of the source, the target and W. The first input of the second
    network holds the pasts of the target and W. The second input of both holds the next ``future_window``
    steps of the target.

    Parameters
    ----------
    x : array-like, optional
        One recording alone, with ``pairwise``: the pairs are pairs of its channels, each from its first channel
        to its second.
    source, target : array-like, shape (n_samples, n_channels)
        Raw time series with the same leading dimension. The value depends on their order, so the call names them.
    given : array-like, shape (n_samples, n_channels)
        The third signal W, with the same leading dimension, or a record of a signal as for ``source``.
    history_window : int or list of int
        The length of the history of the source, the target and W. See :func:`active_information_storage` for a
        list.
    future_window : int or list of int, default=1
        The number of the next steps of the target that form its future. A list runs every value, as for
        ``history_window``.
    both_directions : bool, default=False
        Also estimate the reverse direction, conditioned on W as well. With ``rigorous=True`` the correction
        extrapolates each direction.
    stride : int, default=1
        See :func:`active_information_storage`.
    lag : number or list, default=0
        Moves the source in time against the target and W. A number estimates the quantity at that lag, and a list estimates it at
        every lag of the list, as ``sweep_grid={'lag': [...]}`` does. A positive lag compares the source with the
        future of the target. A lag counts the steps of the grid of the function, so it is a whole
        number. A step is a sample of a signal or a bin of a spike signal.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair, and a list of pairs
        ``[(i, j), ...]`` takes those pairs. Without a second signal the pairs are pairs of channels of the one
        recording. ``details[config_id]['estimate_matrix']`` holds the value of each pair.

    Returns
    -------
    neural_mi.results.Results
    """
    streams = {'x': x, 'w': given} if x is not None else {'x': source, 'y': target, 'w': given}
    return run(streams,
               _quantity=Quantity('transfer_entropy', history_window=history_window,
                                  future_window=future_window, stride=stride, both_directions=both_directions),
               lag=lag, pairwise=pairwise, **call)


@_named
def interaction_information(x: Signal, y: Signal, w: Signal, *, window_size: Window = None,
                            step_size: Window = None, step_fraction: Window = None, **call) -> Results:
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
    return run({'x': x, 'y': y, 'w': w}, _quantity=Quantity('interaction_information'), window_size=window_size,
               step_size=step_size, step_fraction=step_fraction, **call)


# ---------------------------------------------------------------------------
# MI rate, instantaneous exchange, directed information rate
# ---------------------------------------------------------------------------
#
# A and C have different window lengths for all three. The joint term's X is the pair (A, C), each group at its
# own length, as for every difference.

@_named
def mi_rate(x: Signal, y: Signal, *, history_window: Union[int, list], half_window_x: Union[int, list], stride: int,
            **call) -> Results:
    r"""MI rate :math:`I(X_{all}; Y_0 \mid Y_{past})`, the two-sided, per-sample information rate as the history
    of Y grows.

    :math:`X_{all}` is a symmetric two-sided window of half-width ``half_window_x`` around the same time index as
    :math:`Y_0`. :math:`Y_{past}` holds the ``history_window`` steps of Y before :math:`Y_0`. The two windows
    generally differ in length, and the joint term reads them as a pair. At ``history_window=0`` there is no
    conditioning, and one network estimates the quantity. ``THEORY.md`` explains why the rate converges to its true
    value only once ``history_window`` covers the dependence structure of Y.

    Parameters
    ----------
    x, y : array-like, shape (n_samples, n_channels)
        Raw time series with the same leading dimension.
    history_window : int or list of int
        The conditioning history of Y, in steps. See :func:`active_information_storage` for a list. At
        ``history_window=0`` there is no history to condition on. The call then computes :math:`I(X_{-L..L}; Y_0)`
        with one network and warns.
    half_window_x : int or list of int
        The half-width of X_all, in steps. The full window spans ``2 * half_window_x + 1`` steps. It has no default,
        because the answer depends on it as much as on ``history_window``. A list runs every value, as for
        ``history_window``. Both windows change the answer, so a curve that has
        flattened along one of them is no evidence on its own. Too narrow a window on X omits signal and reads low.
        Too little conditioning history reads high when the memory of Y comes from what it shares with X, and low
        when Y has private memory that its own past would cancel. Sweep one, fix it past its knee, then sweep the
        other. Lists for both run every combination of their values.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, y, _quantity=Quantity('mi_rate', history_window=history_window, half_window_x=half_window_x,
                                        stride=stride), **call)


@_named
def instantaneous_exchange(x: Signal, y: Signal, *, history_window: Union[int, list], stride: int,
                           **call) -> Results:
    r"""Instantaneous exchange :math:`I(X_0; Y_0 \mid X_{past}, Y_{past})`.

    How much X and Y share at the same instant, beyond what their shared past already predicts.
    :math:`A=X_0` (window length 1) and :math:`C=[X_{past} \Vert Y_{past}]` (window length ``history_window``)
    differ in length whenever ``history_window > 0``, and the joint term reads them as a pair. At
    ``history_window=0`` there is no conditioning, and the quantity is one estimate.

    Parameters
    ----------
    x, y : array-like, shape (n_samples, n_channels)
        Raw time series with the same leading dimension.
    history_window : int or list of int
        The conditioning history of both X and Y, in steps. See :func:`active_information_storage` for a list. At
        ``history_window=0`` there is no past to condition on. The call then computes :math:`I(X_0; Y_0)`, the MI
        within one time step, as one estimate and warns.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(x, y, _quantity=Quantity('instantaneous_exchange', history_window=history_window, stride=stride),
               **call)


@_named
def directed_information_rate(*, source: Signal, target: Signal, history_window: Union[int, list], stride: int,
                              **call) -> Results:
    r"""Directed information rate :math:`I(X_{past}, X_0; Y_0 \mid Y_{past})` from the source X to the
    target Y.

    The call computes it from its own :math:`A`/:math:`B`/:math:`C` arrays. The identity
    :math:`\text{TE}_{X\to Y} + \text{instantaneous exchange}` is exact on the oracle, but going through it would
    carry the small, high-variance residual of TE into this estimate (``THEORY.md``). :math:`A=[X_{past} \Vert
    X_0]` (window length ``history_window + 1``) and :math:`C=Y_{past}` (window length ``history_window``) differ by
    one position whenever ``history_window > 0``. The joint term reads them as a pair, so :math:`X_0` is kept.

    The first input of the first network holds the past and the present of the source and the past of the target.
    The first input of the second network holds the past of the target alone. The second input of both holds the
    present of the target.

    Parameters
    ----------
    source, target : array-like, shape (n_samples, n_channels)
        Raw time series with the same leading dimension. The value depends on their order, so the call names them.
    history_window : int or list of int
        The history of both the source and the target, in steps. See :func:`active_information_storage` for a
        list. At ``history_window=0`` there is no past to condition on. The call then computes
        :math:`I(X_0; Y_0)`, the MI within one time step, as one estimate and warns.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(source, target, _quantity=Quantity('directed_information_rate', history_window=history_window,
                                                  stride=stride), **call)


# ---------------------------------------------------------------------------
# Any quantity defined by time offsets
# ---------------------------------------------------------------------------

@_named
def custom_quantity(data: Dict[str, Any], spec: Dict[str, Any], *, stride: int, **call) -> Results:
    r"""The quantity that a spec of time offsets defines, :math:`I(A; B \mid C)`, for one without a function of its
    own.

    Every named quantity defined by time offsets is such a spec. This function runs any other in the way they run.
    The rows come from :func:`neural_mi.data.offsets.build_offset_arrays`. Their geometry reaches the leak checks of
    the split, the chunks of the rigorous correction and the blocks of the permutation test. Rows built by hand
    and passed to :func:`mi` do not carry it. A spec with a C group is a difference of two networks whose joint
    term reads the pair (A, C). A spec without one is one MI estimate.

    Parameters
    ----------
    data : dict of str to array-like or record of a signal
        The signals by name, each a series ``(n_samples, n_channels)`` with the same ``n_samples`` or a record of a signal.
        Records put the signals onto one grid of rows one step wide first. A signal that no group of ``spec`` reads is
        left out with a warning.
    spec : dict
        ``{'A': [...], 'B': [...], 'C': [...]}``, each group a list of ``(signal, offset)`` pairs, the offsets
        counting steps with the past negative. C is optional. See
        :func:`neural_mi.data.offsets.build_offset_arrays`. ``result.settings['spec']`` records the spec.
    stride : int, default=1
        See :func:`active_information_storage`.

    Returns
    -------
    neural_mi.results.Results
    """
    return run(dict(data), _quantity=Quantity('custom_quantity', spec=spec, stride=stride), **call)


# ---------------------------------------------------------------------------
# Two measurements that are no MI value: a number of dimensions and a scale
# ---------------------------------------------------------------------------

@_named
def dimensionality(x: Signal, y: Optional[Signal] = None, *, window_size: Window = None, step_size: Window = None,
                   step_fraction: Window = None,
                   embedding_dims: Union[list, range, str], n_restarts: int,
                   plateau_fraction: float, reference_dim: Union[int, str],
                   channel_split_method: str, n_channel_splits: Optional[int],
                   temporal_lag: int, first_side_channels: Optional[list], confirm_steps: int,
                   warn_restart_spread_above: float, warn_reference_held_out_shortfall_above: float,
                   **call) -> Results:
    r"""The number of embedding dimensions that carry what two views share.

    The function estimates the MI at a series of embedding sizes with the hybrid critic. At each size the best of
    ``n_restarts`` networks counts, and the curve is the running maximum over the sizes. The reported dimension is the
    smallest size whose curve reaches ``plateau_fraction`` of its plateau. It bounds from above the number of
    dimensions that carry that fraction of the shared information (``reference/THEORY.md``). With ``y`` the two
    views are X and Y. Without ``y`` they are two parts of X. ``result.get('dimension_at_most')`` gives the
    reported dimension, or None when the networks found no information.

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
        The fraction of the plateau that the curve must reach. The reported dimension is the smallest size that
        reaches it.
    reference_dim : int or 'auto', default='auto'
        The embedding size of the large reference fit that runs first. ``'auto'`` fits 64 and fits the reference
        again at a larger size when its participation ratio comes close to 64.
    channel_split_method : str, default='random'
        Without ``y``, how X is divided into two views: ``'random'`` (two random halves of the channels),
        ``'spatial'`` (the channels divided at the midpoint), ``'lagged'`` (X against X at ``temporal_lag``), or,
        for image data, ``'horizontal'``, ``'vertical'``, ``'row_interleaved'``, ``'column_interleaved'``,
        ``'diagonal'`` and ``'antidiagonal'``.
    n_channel_splits : int, optional
        The number of random divisions of the channels of X (5 when None). Only ``'random'`` draws more than one.
        No two of its divisions are the same, so a few channels can give fewer of them. A call with ``y`` refuses
        it.
    temporal_lag : int, default=1
        The lag of ``channel_split_method='lagged'``. It counts samples with a window and without one. For rows built
        already it counts rows.
    first_side_channels : list of int, optional
        The channels of the first view. The second view gets the other channels. A list selects this division of
        the channels in place of ``channel_split_method``. A neuron that ``drop_bursty_neurons=True`` leaves out keeps
        its number and is in neither view.
    confirm_steps : int, default=3
        The sizes in a row that must reach the threshold. They stop the default grid of a split, and the call warns
        when fewer of them confirm a dimension.
    warn_restart_spread_above : float, default=0.1
        The call warns when the restarts at a size below the reported dimension differ by more than this share of the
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
    return run(x, y, _settings=settings, window_size=window_size, step_size=step_size, step_fraction=step_fraction,
               **call)


@_named
def coding_precision(x: Signal, y: Signal, *, window_size: Window = None, step_size: Window = None,
                     step_fraction: Window = None, corruption_levels: list,
                     corrupted_signal: str, corruption_method: str, n_noise_draws: int,
                     threshold_fraction: Union[float, list], **call) -> Results:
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
        precision. A list gives one threshold for each value, in ``result.get('coding_precision_by_threshold')``.
        ``result.get('coding_precision')`` then gives the threshold of the largest fraction.

    Returns
    -------
    neural_mi.results.Results
    """
    settings = dict(corruption_levels=corruption_levels, corrupted_signal=corrupted_signal,
                    corruption_method=corruption_method, n_noise_draws=n_noise_draws,
                    threshold_fraction=threshold_fraction)
    return run(x, y, _settings=settings, window_size=window_size, step_size=step_size, step_fraction=step_fraction,
               **call)
