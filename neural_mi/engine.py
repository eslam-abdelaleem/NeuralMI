# neural_mi/engine.py
"""The engine of a call: :func:`run`, the record of a call (:class:`Call`) that :func:`resolve_call` builds from its
arguments, the loop over the preparations of the data (:func:`_run_preparation_grid`) and the code that turns a
plan of rows into a result (:func:`_estimate`).
"""
import glob
import os
import time
import warnings
import numpy as np
import torch
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union
import random
import inspect
from dataclasses import dataclass, field, fields, replace

from .analysis.runner import one_call
from .analysis.task import _decoder_lambda
from .analysis.assemble import build_results
from .analysis.grid import grid_settings, split_grid, split_preparation
from collections import OrderedDict
from collections.abc import Mapping

from .data.rows import PHASES_KEY, ROWS_AT_MOST_KEY, kept_rows, record_rows, row_geometry
from neural_mi.analysis.lag import _shift_streams
from .results import Results
from .validation import (DataValidator, ENCODER_CHOICES, ParameterValidator, _PROCESSOR_KEYS, _check_custom_split,
                         _check_estimator_options, _check_grid, _check_requests, _normalise_grid, _stream_processors,
                         _warn_ineffective_settings, check_encoders)
from .data.check import check_settings as _check_settings
from .data.streams import prepare as _prepare_streams
from neural_mi.messages import call_verbosity, logger, signal_words, user_stacklevel
from neural_mi.repeats import collect_repeats
from .models.embeddings import ENCODERS
from .models.factory import _encoders_scale, check_custom_critic, takes_width_list
from .models.io import MODEL_LABELS, announce_saving_several, resolve_model_path
from .data.processors import scaled_streams, stream_kind_of
from .defaults import default_of, PERMUTATION_SETTINGS, PROCESSOR_PARAMS_SCHEMA, resolved as resolved_settings, RIGOROUS_SETTINGS, setting
from .analysis.modes import MODES
from .config import (
    Model, Training, Evaluation, Split, Estimator, Output, Preprocessing,
    Rigorous, Permutation, SIGNALS,
)
from neural_mi.analysis.assemble import merge_results
from neural_mi.analysis.modes import networks_of, produce, refuse, view_of, named
from neural_mi.analysis import estimate
from neural_mi.analysis.estimate import prepare_offsets
from neural_mi.analysis.pairwise import pair_rows
from neural_mi.analysis.estimate import offsets_of
from neural_mi.analysis.quantity import QUANTITIES, Quantity, QuantityKind, resolve_quantity
from neural_mi.analysis.permutation import (attach_nulls, check_circular_room, check_permutation_settings,
                                          permutation_nulls)
from neural_mi.data.grid import refuse_mixed_streams
from neural_mi.data.plan import (RowPlan, Stream, resolve_stream, resolve_streams, report_dropped, drop_note,
                                 refuse_spike_times, signal_entry, check_record, check_clocks, clock_of,
                                 warn_spikes_at_window_start)
from neural_mi.estimators import ESTIMATORS, trains_network
from neural_mi.models.critics import embeds_each_side
from neural_mi.transforms import describe as _describe_preprocessing, resolve as _resolve_preprocessing


# Each mode is declared once, in analysis/modes.py (MODES): its producer, its
# settings, what it accepts and the settings it sets itself.


def _preparation_grid(mode: str, sweep_grid: Optional[dict], streams: dict, quantity_keys=()) -> dict:
    """The keys of `sweep_grid` that need one preparation of the data each: the window, the settings of a signal
    and the settings that the preparation itself reads (defaults.PREPARATION_SETTINGS).

    Raises when the grid varies a setting that no signal of the call reads.
    """
    if not sweep_grid:
        return {}
    keys = [k for k in sweep_grid if k in _PROCESSOR_KEYS]
    for key in keys:
        if not any(key in PROCESSOR_PARAMS_SCHEMA.get(proc, ()) for proc in streams.values()):
            records = [f"nmi.{cls.__name__}" for cls in SIGNALS.values() if key in {f.name for f in fields(cls)}]
            if records:
                raise ValueError(
                    f"sweep_grid varies `{key}`, a setting of {' and of '.join(r + '()' for r in records)}. No "
                    f"signal of this call has this setting. Pass the signal as a record that has it, as in "
                    f"{records[0]}(data, {key}=...), or remove `{key}` from the grid.")
            raise ValueError(
                f"sweep_grid varies `{key}`, the window of the call. Every signal of this call holds rows that are "
                f"built already, so the window has no signal to cut. Remove `{key}` from the grid.")
    keys += list(split_preparation(sweep_grid)[0])
    # A window of the call's quantity changes its rows by offset, and a lag shifts X against the other streams.
    keys += [k for k in sweep_grid if k in quantity_keys or k == 'lag']
    return {k: v for k, v in sweep_grid.items() if k in keys}


def _n_channels(data) -> int:
    """The channels of a stream: the spike trains of a list, or axis 1 of an array of two or more axes."""
    if data is None:
        return 0
    if isinstance(data, list):
        return len(data)
    return int(data.shape[1]) if getattr(data, 'ndim', 1) >= 2 else 1


def _n_pairs(call: 'Call') -> int:
    """The channel pairs of a pairwise call: the pairs it names, or every pair of its channels. A lag gives a
    quantity without a direction a value for each order of a pair of one recording (pairwise.pair_plans)."""
    if call.mode_settings.get('pairs') is not None:
        return len(call.mode_settings['pairs'])
    n_x = _n_channels(call.x_stream().data)
    y_data = call.data('y')
    if y_data is not None:
        return n_x * _n_channels(y_data)
    both_orders = 'lag' in (call.grid or {}) and call.quantity.reverse is None
    return n_x * (n_x - 1) // (1 if both_orders else 2)


def _announce_call(call: 'Call', networks: Tuple[int, bool]) -> None:
    """Messages about the cost of the whole call, given once per call. ``networks`` is the number of estimates of
    the call and whether it is exact (modes.networks_of). Each estimate trains a network, unless its estimator
    trains nothing, as 'ksg' and 'gaussian' do. The count of the networks therefore keeps the configurations whose
    estimator trains one."""
    configs, run_ids = split_grid(call.grid)
    n_configs = len(configs)
    estimates, exact = networks
    base = call.settings.get('estimator')
    training = sum(1 for config in configs if trains_network(config.get('estimator', base)))
    count = estimates // n_configs * training
    trained = f"{count} networks" if exact else f"at least {count} networks"
    if count == 0:
        logger.info("This call trains no network, because its estimator reads the rows directly.")
    elif count > call.warn_networks_above:
        warnings.warn(
            f"This call trains {trained}, more than {call.function}(warn_networks_above={call.warn_networks_above}). The number "
            f"multiplies the configurations and repeats, the lags or pairs, the terms of the quantity, the rungs of "
            f"the gamma ladder and the runs of a permutation test. The call runs as asked. A larger "
            f"warn_networks_above leaves out this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    else:
        logger.info(f"This call trains {trained}.")
    if call.permutation is not None:
        n_permutations, below = call.permutation['n_permutations'], call.permutation['warn_permutations_below']
        across = (f" with all {n_configs} configurations of sweep_grid"
                  if n_configs > 1 else "")
        cost = (f"Each permutation reruns the whole call{across}. The test costs "
                f"{n_permutations} times the call itself.")
        if n_permutations < below:
            warnings.warn(
                f"With n_permutations={n_permutations} the smallest p-value the permutation "
                f"test can report is 1/{n_permutations + 1} = {1 / (n_permutations + 1):.2g}. The call "
                f"warns when n_permutations is below Permutation(warn_permutations_below={below}). {cost}",
                UserWarning, stacklevel=user_stacklevel(),
            )
        else:
            logger.info(cost)
    one_network = exact and count == 1
    save_path = call.settings.get('save_best_model_path')
    if save_path and count and not one_network:
        announce_saving_several(save_path)
    if call.n_workers > 1 and call.permutation is None and exact and estimates == 1:
        warnings.warn(
            f"n_workers={call.n_workers} has no effect here. This call "
            f"{'trains one network' if count == 1 else 'computes one estimate'} and has nothing to run in parallel.",
            UserWarning, stacklevel=user_stacklevel(),
        )


def _run_preparation_grid(call: 'Call', prep_grid: dict, processors: dict) -> Results:
    """Run a grid that varies processor parameters, a setting that the preparation reads, a window of the quantity
    or the lag (:func:`_preparation_grid`).

    The data are prepared once per combination of these values, and each preparation runs the rest of the grid,
    so that every configuration computes what a separate call with its settings computes. Each part is a copy of
    the record with the values of the part. The parts merge into one result whose configurations follow the full
    grid. ``processors`` maps the slot of the settings of each stream's processor to that processor
    (validation._stream_processors).
    """
    full_grid = dict(call.grid)
    inner = {k: v for k, v in full_grid.items() if k not in prep_grid}
    lagged = {}
    if 'lag' in prep_grid and MODES[call.mode].pairs_of_channels and 'y' not in call.streams:
        # The pairs of one recording: the lag moves the first channel of each pair against the second, as it moves
        # X against Y in the pairs of two signals. Y is a copy of X that the lag moves.
        call = replace(call, streams=OrderedDict([*call.streams.items(), ('y', call.streams['x'])]),
                       pairs_of_one_signal=True)
    if 'lag' in prep_grid:
        # The data of the call are checked before the lags move them in time (DataValidator(lagged=...)).
        DataValidator(call.x_stream().data, call.data('y'), call.settings.get('processor_type_x'),
                      call.settings.get('processor_type_y'), names=call.quantity.signals[:2]).validate()
        lagged = _lagged_streams(call, prep_grid['lag'], call.equalize_rows)
    records = []
    for fixed in split_grid(prep_grid)[0]:
        settings = dict(call.settings)
        streams = OrderedDict(call.streams)
        # The values of the part are labels of each network of the part (models.io.with_model_labels). They name a
        # saved network and a network that fails to train.
        settings[MODEL_LABELS] = {**(settings.get(MODEL_LABELS) or {}), **fixed}
        if 'lag' in fixed:
            for name, data in lagged[fixed['lag']].items():
                streams[name] = replace(streams[name], data=data)
        # X's processor takes the values of the part that it reads. Y and W arrive with their settings resolved,
        # X's where they had none, so each adds the values of the part that its processor takes.
        settings['processor_params_x'] = {**(settings.get('processor_params_x') or {}),
                                          **_accepted(fixed, processors['processor_params_x'])}
        if 'x' in streams and streams['x'].processor is not None:
            streams['x'] = replace(streams['x'], params=settings['processor_params_x'])
        if 'processor_params_y' in processors and settings.get('processor_params_y') is not None:
            settings['processor_params_y'] = {**settings['processor_params_y'],
                                              **_accepted(fixed, processors['processor_params_y'])}
            if 'y' in streams and streams['y'].processor is not None:
                streams['y'] = replace(streams['y'], params=settings['processor_params_y'])
        if 'w_processor_params' in processors and 'w' in streams and streams['w'].processor is not None:
            streams['w'] = replace(streams['w'], params={**streams['w'].params,
                                                         **_accepted(fixed, processors['w_processor_params'])})
        if call.quantity.offsets is not None:
            # A function over time reads one row for each time step, the shortest step of its signals. A part reads
            # the step from its own settings, so a bin_size or a sample_rate of the grid sets its rows.
            steps = [_time_step(s.processor, s.params.get('bin_size'), s.params.get('sample_rate'), s.time)
                     for s in streams.values() if s.processor is not None]
            if steps and None not in steps:
                streams = OrderedDict((name, replace(s, params={**s.params, 'window_size': min(steps)})
                                       if s.processor is not None else s) for name, s in streams.items())
        # A setting the preparation reads is the part's own, as in a separate call.
        settings.update(split_preparation(fixed)[0])
        # A window of the quantity takes the part's value.
        parameters = dict(call.quantity_parameters)
        if call.quantity_named:
            parameters.update({k: v for k, v in fixed.items() if k in call.quantity.parameters})
        part = replace(call, settings=settings, streams=streams, grid=inner, grid_part=fixed,
                       quantity_parameters=parameters, mode_settings=dict(call.mode_settings),
                       rigorous=dict(call.rigorous) if call.rigorous is not None else None)
        records.append((fixed, part))
    if call.equalize_rows and len(records) > 1:
        records = _equalized(records)
    parts = [(fixed, _run(part)) for fixed, part in records]
    params = dict(parts[0][1].settings)
    for key in ('processor_params_x', 'processor_params_y'):
        params[key] = call.settings.get(key)
    params['base_params'] = {**params.get('base_params', {}), **prep_grid}
    return merge_results(parts, full_grid, params)


def _equalized(records):
    """The parts of a preparation grid, each cut to the rows that the part with the fewest rows has
    (``equalize_rows=True``). A part keeps its first rows, as a lag does.

    Each part is counted on the plan of its rows (:func:`_estimate` with ``rows_only``), on a copy of its record.
    The count trains nothing, keeps its messages to itself and leaves the random state as it found it, so the call
    reads what the run reads.
    """
    counts = []
    state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        with call_verbosity(False), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for _, part in records:
                copy = replace(part, settings=dict(part.settings), mode_settings=dict(part.mode_settings),
                               rigorous=dict(part.rigorous) if part.rigorous is not None else None)
                counts.append(_estimate(copy, rows_only=True))
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
    least = min(counts)
    logger.info(f"equalize_rows=True: every point of the grid keeps its first {least} rows, as many as the point "
                f"with the fewest has.")
    return [(fixed, replace(part, settings={**part.settings, ROWS_AT_MOST_KEY: least})) for fixed, part in records]


def _pairs_of(pairwise) -> Optional[List[Tuple[int, int]]]:
    """The pairs of channels that ``pairwise`` names: None for every pair (``True`` or ``False``), or the list of
    pairs as written. A pair is two channel indices."""
    if isinstance(pairwise, bool):
        return None
    if not isinstance(pairwise, (list, tuple)) or not all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(c, (int, np.integer)) and
                                                                 not isinstance(c, bool) for c in p)
            for p in pairwise):
        raise TypeError(f"pairwise takes True, for every pair of channels, or a list of pairs of channel indices, "
                        f"as in pairwise=[(0, 1), (2, 5)]. It got {pairwise!r}.")
    return [(int(i), int(j)) for i, j in pairwise]


def _grid_with_lags(lag, grid: Optional[dict]) -> Optional[dict]:
    """The grid of a call with the lags of ``lag`` as the key ``'lag'``. A list asks for every lag of the list
    and a number other than 0 for that lag, as ``sweep_grid={'lag': [...]}`` does. The two forms of one request
    cannot be given together. A lag is a number of samples, or of seconds with a sample rate."""
    lags = list(lag) if isinstance(lag, (list, tuple, range, np.ndarray)) else ([] if lag in (None, 0) else [lag])
    given = lags or list((grid or {}).get('lag', []))
    bad = [v for v in given if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))]
    if bad:
        raise ValueError(f"A lag is a number, and the call gives {bad[:5]}{'...' if len(bad) > 5 else ''}. Use "
                         f"range(-10, 11), a list of integers or np.arange(...) for lags in seconds.")
    if not lags:
        return grid
    if 'lag' in (grid or {}):
        raise ValueError("lag=[...] and sweep_grid={'lag': [...]} ask for the same thing. Give the lags once.")
    return {'lag': lags, **(grid or {})}


def _call_quantity(x_data, y_data, quantity, sweep_grid: Optional[dict]):
    """The streams and the quantity of a call that names its quantity (``run(_quantity=...)``, which the named
    functions set).

    A mapping in place of ``x_data`` gives the streams by name: ``'x'``, ``'y'`` and ``'w'``, or the names that
    the offsets of the quantity read. A list for a window of the quantity runs every value as a key of the grid,
    and the grid refuses a window that the call also gives. ``several`` says whether each estimate trains the terms
    of a quantity of several terms. A quantity over time whose windows leave its conditioning group empty trains
    one term.
    Returns ``(x_data, y_data, w_data, streams, quantity, sweep_grid, several)``.
    """
    streams = None
    w_data = None
    if isinstance(x_data, Mapping):
        streams = OrderedDict(x_data)
        x_data = streams.get('x', next(iter(streams.values())))
        y_data = streams.get('y', y_data)
        w_data = streams.get('w')
    if quantity is None:
        return x_data, y_data, w_data, streams, None, sweep_grid, False
    given = quantity.parameters if isinstance(quantity, Quantity) else {}
    kind, parameters = resolve_quantity(quantity)
    for name in given:
        if name in (sweep_grid or {}):
            raise ValueError(f"{kind.name}() takes '{name}' as its own argument. Pass the values as {name}=[...] "
                             f"and leave '{name}' out of sweep_grid.")
    swept = {name: list(value) for name, value in parameters.items() if isinstance(value, list)}
    fixed = {name: (value[0] if name in swept else value) for name, value in parameters.items()}
    if swept:
        sweep_grid = {**swept, **(sweep_grid or {})}
    with_w = w_data is not None or (streams is not None and 'w' in streams)
    several = len(kind.terms) > 1 and (kind.offsets is None or bool(offsets_of(kind, fixed, with_w).get('C')))
    return x_data, y_data, w_data, streams, Quantity(kind.name, **{k: v for k, v in fixed.items() if v is not None}), \
        sweep_grid, several


# The keys of the settings that describe a stream, by its name.
_READING_KEYS = {'x': ('processor_type_x', 'processor_params_x', 'x_time'),
                 'y': ('processor_type_y', 'processor_params_y', 'y_time'),
                 'w': ('w_processor_type', 'w_processor_params', 'w_time')}


def _signals_record(data_of, resolved, kind) -> Dict[str, Dict[str, Any]]:
    """What a result records of each signal of the call: under the argument that took it, the class of its record
    (``'record'``) and every argument of that class with the value that the call read, defaults included. The data
    are no setting, and the window is an argument of the call, so both are left out. A plain array has no record,
    so its entry is ``{'record': None}``."""
    out = {}
    for name, signal in data_of.items():
        word = _argument_of(name, kind)
        if not isinstance(signal, tuple(SIGNALS.values())):
            out[word] = {'record': None}
            continue
        params = resolved[name].params or {}
        arguments = [a for a in inspect.signature(type(signal)).parameters if a != 'data']
        out[word] = {'record': type(signal).__name__,
                     **{a: params[a] if a in params else getattr(signal, a, None) for a in arguments}}
    return out


def _argument_of(name: str, kind) -> str:
    """The argument of a function that holds the stream ``name``, as the call writes it (``QuantityKind.signals``)."""
    return dict(zip(('x', 'y', 'w'), kind.signals)).get(name, name)


def _where_described(name: str, signal, kind) -> str:
    """Where a call wrote the settings of the stream ``name`` that a signal of the call describes."""
    if isinstance(signal, tuple(SIGNALS.values())):
        return f"nmi.{type(signal).__name__}() of `{_argument_of(name, kind)}`"
    return f"the window of the call for `{_argument_of(name, kind)}`"


def _step_of(record) -> Optional[float]:
    """The time step of a record of a signal: the bin of a spike signal, or one sample of a continuous signal, in
    the unit of its clock. None for spikes without a bin."""
    return _time_step(record.kind, getattr(record, 'bin_size', None), getattr(record, 'sample_rate', None),
                      clock_of(record))


def _time_step(kind: str, bin_size: Optional[float], sample_rate: Optional[float], clock) -> Optional[float]:
    """The time step of a signal of a function over time from its kind and its settings: the bin of a spike signal,
    or one sample of a continuous signal, in the unit of its clock. None for spikes without a bin."""
    if kind == 'spike':
        return bin_size
    if sample_rate is not None:
        return 1.0 / sample_rate
    clock = None if clock is None else np.asarray(clock, dtype=float).ravel()
    if clock is not None and len(clock) > 1:
        return float(np.median(np.diff(clock)))
    return 1.0


def _rows_are_the_samples(described, data_of) -> bool:
    """Whether every stream of the call is a plain array that a window of one sample cuts with a step of one sample:
    the rows are then the samples that the call passed, in order, and custom split indices still address them."""
    plain = [entry for name, entry in described.items() if not isinstance(data_of[name], tuple(SIGNALS.values()))]
    return (bool(plain) and len(plain) == len(described)
            and all(entry[3].get('window_size') == 1 and entry[3].get('step_size') in (None, 1)
                    and entry[3].get('step_fraction') in (None, 1) for entry in plain))


def _grid_with_window(window: Dict[str, Any], grid: Optional[dict]) -> Tuple[Dict[str, Any], Optional[dict]]:
    """The window of a call with a list in place of a value: the values of the list are a key of the grid, before
    the keys that the grid gives, as the values of a list of lags are. The window keeps the first value, so
    that every signal that it cuts has a window before the grid sets one. A key that the call writes as an argument
    and in sweep_grid is refused, because the call asks for it twice."""
    fixed, swept = {}, {}
    for key, value in window.items():
        if grid and key in grid:
            raise ValueError(f"{key} is written twice: as an argument and in sweep_grid. Write it once.")
        if isinstance(value, (list, tuple, range, np.ndarray)):
            values = list(value)
            if not values:
                raise ValueError(f"{key} is an empty list. It needs one value at least.")
            swept[key], fixed[key] = values, values[0]
        else:
            fixed[key] = value
    return fixed, ({**swept, **(grid or {})} if swept else grid)


def _described_signals(data_of, window: Dict[str, Any], kind,
                       grid: Optional[dict] = None) -> Tuple['OrderedDict[str, tuple]', dict]:
    """The streams that a signal of the call describes, each as ``(data, clock, processor, settings)``, with the
    channel names that the records of X and Y give (``channel_names_x`` and ``channel_names_y``).

    A record of a signal gives its data, its clock (``timestamps``), its kind and its settings. A function that cuts
    windows adds its window to the settings of every signal that it cuts: every record and every plain array of one
    or two dimensions. Such an array is a continuous signal without a clock. A function over time reads each record
    at its time step: the bin of spikes and one sample of a continuous signal. When the records give different
    steps, the grid has the shortest one, so every recorded sample has a row. A plain array has no clock and counts
    samples. Beside a record with a clock it has no time on that grid, so the call stops (data.plan.check_clocks).
    Without a record, a function over time reads its plain arrays as the series that they are. A window key of the
    grid is the window of the call for every signal that it cuts.
    """
    over_time = kind.offsets is not None
    records = OrderedDict((name, signal) for name, signal in data_of.items()
                          if isinstance(signal, tuple(SIGNALS.values())))
    if over_time:
        steps = OrderedDict()
        for name, record in records.items():
            argument = _argument_of(name, kind)
            if record.kind == 'categorical':
                raise ValueError(f"The signal `{argument}` is a nmi.Categorical() signal. A function over time reads "
                                 f"one row for each time step. A categorical signal spends the last axis of its rows "
                                 f"on its categories, so a function over time cannot read it.")
            check_record(record, _where_described(name, record, kind))
            step = _step_of(record)
            if step is None and (grid or {}).get('bin_size'):
                # The grid gives the bin. Each part of the preparation loop reads its own (_run_preparation_grid).
                step = list(grid['bin_size'])[0]
            if step is None:
                raise ValueError(f"The signal `{argument}` is a nmi.Spikes() signal without bin_size. A function over "
                                 f"time reads one row for each time step. The step of a spike signal is its bin_size. "
                                 f"Pass nmi.Spikes(data, bin_size=...).")
            steps[name] = step
        cut = {'window_size': min(steps.values())} if steps else {}
    else:
        cut = dict(window)
        for key in ('window_size', 'step_size', 'step_fraction'):
            if key not in cut and key in (grid or {}):
                cut[key] = list(grid[key])[0]
        moved = [key for key in ('step_size', 'step_fraction') if key in cut]
        if moved and 'window_size' not in cut:
            raise ValueError(f"The call gives {moved[0]} without window_size. {moved[0]} moves the window that "
                             f"window_size sets, so pass window_size=... with it.")
        if records and 'window_size' not in cut:
            name, record = next(iter(records.items()))
            raise ValueError(f"The rows of the signal `{_argument_of(name, kind)}`, {record!r}, are cut by the window "
                             f"of the call, and the call has no window_size. Pass window_size=... to the function.")
    described = OrderedDict()
    for name, signal in data_of.items():
        entry = (signal_entry(signal, cut, where=_where_described(name, signal, kind), over_time=over_time)
                 if not over_time or records else None)
        if entry is not None:
            described[name] = entry
        else:
            refuse_spike_times(_argument_of(name, kind), signal)
    check_clocks(described, lambda name: f"`{_argument_of(name, kind)}`", over_time)
    if window and not over_time and not described:
        raise ValueError("window_size cuts the rows of a raw signal. Every signal of this call holds rows that are "
                         "built already, so the window has no signal to cut.")
    channels = {f"channel_names_{name}": records[name].channel_names for name in ('x', 'y')
                if name in records and records[name].channel_names is not None}
    return described, channels


def _rows_are_the_input(kind, parameters) -> bool:
    """Whether the rows that a quantity builds by offset are the rows that the call passed, in order: every
    offset is 0 and the stride is 1. Custom split indices then still address them."""
    first = {k: (v[0] if isinstance(v, list) else v) for k, v in parameters.items()}
    spec = offsets_of(kind, first)
    return int(first.get('stride') or 1) == 1 and all(offset == 0 for group in spec.values()
                                                      for _, offset in (group or []))


def _lagged_streams(call: 'Call', lags, equalize: bool) -> Dict[Any, Dict[str, Any]]:
    """The data of the streams of a call with X moved against the other streams by each lag
    (analysis.lag._shift_streams), by lag and name. With ``equalize`` each stream of samples keeps, at every lag,
    as many first samples as it has at the lag with the fewest. A stream at another rate than X is measured in its
    own samples. The items of a spike signal are its neurons, so a spike signal keeps every neuron.
    :func:`_equalized` then gives the rows of every lag one number."""
    named = OrderedDict((name, stream.data) for name, stream in call.streams.items())
    kind_x = call.settings.get('processor_type_x')
    kinds = {name: stream.processor or kind_x for name, stream in call.streams.items()}
    sample_rate = next((params.get('sample_rate') for params in (call.settings.get('processor_params_x'),
                                                                  call.settings.get('processor_params_y')) if params
                        and params.get('sample_rate') is not None), None)
    lags = list(lags)
    if sample_rate is not None:
        logger.info(f"Lag units: seconds (sample_rate={sample_rate} Hz). Lag range [{min(lags)}, {max(lags)}]s = "
                    f"[{int(round(min(lags) * sample_rate))}, {int(round(max(lags) * sample_rate))}] samples.")
    elif all(kind == 'spike' for kind in kinds.values()):
        logger.info("Lag units: seconds (the lags of a spike stream are in seconds).")
    else:
        logger.info("Lag units: samples (no sample_rate provided).")
    shifted = {lag: _shift_streams(named, kinds, lag, sample_rate=sample_rate) for lag in lags}
    if equalize:
        for name in named:
            if kinds[name] == 'spike':
                continue
            least = min(len(streams[name]) for streams in shifted.values())
            shifted = {lag: {**streams, name: streams[name][:least]} for lag, streams in shifted.items()}
    return shifted


def _accepted(values: dict, processor: Optional[str]) -> dict:
    accepted = PROCESSOR_PARAMS_SCHEMA.get(processor, ())
    return {k: v for k, v in values.items() if k in accepted}


# The settings that say which network takes a list of widths and which depth stands beside the list.
_WIDTH_AND_DEPTH_SETTINGS = ('hidden_dim', 'n_layers', 'hidden_dim_y', 'n_layers_y', 'hidden_dim_head',
                             'n_layers_head', 'critic', 'encoder', 'encoder_y')


def _warn_depths_beside_a_list(base_params: dict, sweep_grid: Optional[dict], set_by_caller: set) -> None:
    """Warn about each depth that the caller set beside a list of widths, in every configuration of a grid.

    A network that takes a list of widths has one hidden layer for each width, so it does not read its
    depth. A call can name three such pairs: ``hidden_dim`` with ``n_layers``, the widths of Y with
    ``n_layers_y`` and ``hidden_dim_head`` with ``n_layers_head``. Each network is judged as
    models.factory.build_critic builds it. The encoder of Y takes the widths of X where ``hidden_dim_y`` is unset
    and the depth of X where ``n_layers_y`` is unset. The head exists for ``critic='hybrid'`` only.
    A depth that equals the number of widths agrees with the list and is not named. A custom critic and a
    custom encoder read the two settings as they like, and an encoder that takes one width refuses a list
    when it is built, so none of them is judged. Each warning says how to ask for that many layers of
    one width.
    """
    found = OrderedDict()
    for params in grid_settings(base_params, sweep_grid, _WIDTH_AND_DEPTH_SETTINGS):
        if params.get('custom_critic') is not None:
            continue
        critic = setting(params, 'critic')
        each_side = embeds_each_side(critic)
        widths_x, own_y = params.get('hidden_dim'), params.get('hidden_dim_y')
        widths_y, widths_head = (widths_x if own_y is None else own_y), params.get('hidden_dim_head')
        depth_x, depth_y, depth_head = params.get('n_layers'), params.get('n_layers_y'), params.get('n_layers_head')
        model_x = str(setting(params, 'encoder')).lower()
        custom_x = params.get('custom_encoder')
        custom_y = params.get('custom_encoder_y') or (None if params.get('encoder_y') else custom_x)
        takes_x = custom_x is None and takes_width_list(model_x)
        takes_y = custom_y is None and takes_width_list(params.get('encoder_y') or model_x)

        pairs = []   # (the list, its name, the networks that take it, the names of the pair, the depth)
        if isinstance(widths_x, list) and 'n_layers' in set_by_caller and depth_x != len(widths_x):
            # Y reads the depth of X only where it has neither a list nor a depth of its own.
            sides = ['X'] * takes_x + ['Y'] * (takes_y and own_y is None and depth_y is None)
            who = ("the network of critic='concat' has" if not each_side
                   else f"the encoder of {sides[0]} has" if len(sides) == 1
                   else "the encoders of X and Y have" if sides else None)
            pairs.append((widths_x, 'hidden_dim', who, 'hidden_dim', 'n_layers', depth_x))
        if each_side and takes_y and isinstance(widths_y, list) and depth_y not in (None, len(widths_y)):
            pairs.append((widths_y, 'hidden_dim' if own_y is None else 'hidden_dim_y', "the encoder of Y has",
                          'hidden_dim_y', 'n_layers_y', depth_y))
        # An empty list for the head is refused when the head is built.
        if (critic == 'hybrid' and isinstance(widths_head, list) and widths_head
                and depth_head not in (None, len(widths_head))):
            pairs.append((widths_head, 'hidden_dim_head', "the head of the hybrid critic has",
                          'hidden_dim_head', 'n_layers_head', depth_head))
        for widths, name, who, own, depth_name, depth in pairs:
            if who is None:
                continue
            width = widths[0] if widths else default_of('hidden_dim')
            remedy = (f"For no hidden layer, pass the empty list {own}=[]." if depth == 0 else
                      f"For {depth} hidden layer{'' if depth == 1 else 's'} of width {width}, pass "
                      f"{own}={width} and {depth_name}={depth}.")
            found[(name, str(widths), who, depth_name, depth, remedy)] = None
    for name, widths, who, depth_name, depth, remedy in found:
        reads = 'do' if who.endswith('have') else 'does'
        warnings.warn(
            f"{name}={widths} is a list, so {who} one hidden layer for each of its widths and {reads} not "
            f"read {depth_name}={depth}. {remedy}",
            UserWarning, stacklevel=user_stacklevel(),
        )


# The settings that the loss of a network with decoders or a variational encoder reads.
_LOSS_SETTINGS = ('use_decoder', 'use_variational', 'mi_weight', 'reconstruction_weight', 'reconstruction_weight_x',
                  'reconstruction_weight_y')


def _announce_loss(params: dict) -> None:
    """Say what mi_weight and the lambdas of one configuration mean whenever the bottleneck terms are in play,
    and warn about a lambda that outweighs the MI term."""
    variational = bool(setting(params, 'use_variational'))
    if setting(params, 'use_decoder'):
        mi_weight = float(setting(params, 'mi_weight'))
        lam_x = _decoder_lambda(params, 'x')
        lam_y = _decoder_lambda(params, 'y')
        if variational:
            logger.info(
                f"With decoders and a variational encoder the loss is "
                f"KL - mi_weight * (MI - lambda_x * rec_x - lambda_y * rec_y). Each lambda "
                f"is measured against the MI term. The effective weight on "
                f"reconstruction is mi_weight * lambda ({mi_weight * float(lam_x):.4g} for X and "
                f"{mi_weight * float(lam_y):.4g} for Y at mi_weight={mi_weight:g}). Lower the lambdas "
                f"to hold reconstruction further back."
            )
        else:
            logger.info(
                f"With decoders the loss is "
                f"-(MI - lambda_x * rec_x - lambda_y * rec_y). Each lambda is measured "
                f"against the MI term and carries its full weight here "
                f"({float(lam_x):.4g} for X and {float(lam_y):.4g} for Y). mi_weight "
                f"applies only once a variational encoder supplies a KL term."
            )
        for name, value in (('reconstruction_weight_x', lam_x), ('reconstruction_weight_y', lam_y)):
            if float(value) >= 1.0:
                warnings.warn(
                    f"{name}={float(value):g} weighs reconstruction at least as "
                    f"heavily as the mutual information it is there to regularise. "
                    f"The lambdas are relative to the MI term. Values well below 1 are "
                    f"the usual choice.",
                    UserWarning, stacklevel=user_stacklevel(),
                )
    elif variational:
        logger.info(
            f"With a variational encoder the loss is KL - mi_weight * MI. "
            f"mi_weight={float(setting(params, 'mi_weight')):g} sets how far the MI term "
            f"outweighs the KL penalty on the embedding."
        )


def run(
    x_data: Union[np.ndarray, torch.Tensor, List],
    y_data: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
    *,
    # The quantity that a named function sets (analysis.quantity.Quantity). No page documents it.
    _quantity: Optional[Union[str, Quantity]] = None,
    # The procedure that the function of a measurement runs (a key of analysis.modes.MODES, such as
    # 'dimensionality'), with its settings, the arguments of that function. No page documents them.
    _procedure: Optional[str] = None,
    _settings: Optional[Dict[str, Any]] = None,
    # The public function that the call called, which a message names. No page documents it.
    _function: Optional[str] = None,
    preprocessing: Optional[Preprocessing] = None,
    model: Optional[Model] = None,
    training: Optional[Training] = None,
    evaluation: Optional[Evaluation] = None,
    split: Optional[Split] = None,
    estimator: Optional[Estimator] = None,
    output: Optional[Output] = None,
    sweep_grid: Optional[Dict[str, list]] = None,
    n_repeats: int = 1,
    window_size: Optional[float] = None,
    step_size: Optional[float] = None,
    step_fraction: Optional[float] = None,
    rigorous: Union[bool, Rigorous] = False,
    lag: Any = 0,
    equalize_rows: bool = False,
    pairwise: Union[bool, List[Tuple[int, int]]] = False,
    n_workers: int = 1,
    warn_networks_above: int = 100,
    seed: Optional[int] = None,
    verbose: Optional[bool] = None,
    show_progress: bool = True,
    device: Optional[str] = None,
    permutation: Union[bool, Permutation] = False,
) -> Results:
    """The engine of every public function of the package.

    Each public function, such as :func:`neural_mi.mi`, checks its call and calls this function with the quantity
    or the procedure that it asks for. The package does not export this function. Every config is optional.
    Omitted configs and unset fields fall back to the defaults in :data:`neural_mi.defaults.BASE_PARAMS_SCHEMA`.
    The procedure of the call follows from the function that was called and from ``pairwise``.

    Parameters
    ----------
    x_data, y_data : array-like or record of a signal
        Input data for variables X and Y. ``y_data`` may be left out with
        ``pairwise`` (the pairs of the channels of X). A record of a signal
        (``nmi.Continuous``, ``nmi.Spikes``, ``nmi.Categorical``) holds the data
        and says how to read them, and the window of the call cuts its rows. A
        plain array of one or two dimensions is a continuous signal without a
        clock when the call has a window. Without a window a plain array of
        shape ``(n_samples, n_channels)`` holds the rows as given, and one of
        shape ``(n_samples, n_channels, window_size)`` holds rows built already.

        Rows given as they are carry no order in time, so a rigorous ladder cuts
        them in a random order. A window of one sample (``window_size=1``) reads the rows as
        the samples of a recording, so the chunks of the ladder are contiguous and the leak
        checks of the split apply. On the same arrays and seed the two calls can differ with a
        random split and an evaluation subset.
    preprocessing : Preprocessing, optional
        Transforms of each continuous stream before rows are built from it,
        e.g. ``Preprocessing(channel_transform='std')``. Recorded in
        ``result.settings['preprocessing']``. See :mod:`neural_mi.transforms`.
    model : Model, optional
        Architecture, e.g. ``Model(embedding_dim=16, hidden_dim=64, critic='separable')``.
    training : Training, optional
        Optimisation loop, e.g. ``Training(learning_rate=1e-3, batch_size=128)``.
    evaluation : Evaluation, optional
        How the estimate is read from a training run and checked, e.g. ``Evaluation(max_eval_rows=4096)``.
    split : Split, optional
        Splitting strategy, e.g. ``Split(split_method='random')``.
    estimator : Estimator, optional
        The MI estimator, e.g. ``Estimator('smile', clip=5.0)``.
    output : Output, optional
        Units, spectral tracking and embedding returns.
    sweep_grid : dict, optional
        Setting names mapped to the values to run. A list, tuple, range or
        array gives one configuration per value and a single value fixes the
        setting. Every combination of values is one configuration. What each
        analysis accepts is its row of ``analysis.modes.ANALYSES``.
    n_repeats : int, default=1
        How many times each configuration runs. The repeats are the values of
        the key ``repeat_id`` of the grid of the call, which seed them.
    window_size, step_size, step_fraction : number, optional
        The window of the call, which cuts the rows of every signal that it
        reads: a record of a signal (``Continuous``, ``Spikes``,
        ``Categorical``) and a plain array of one or two dimensions. Such an
        array is a continuous signal without a clock. ``step_size`` is the distance between
        the starts of two windows. ``step_fraction`` writes the step as a
        fraction of ``window_size``. Without a step the windows tile the
        recording. A quantity over time takes no window, because it reads its
        signals at their time step.
    rigorous : bool or Rigorous, default=False
        Extrapolates each repeat to infinite data (the rigorous correction) in
        every analysis that accepts it (``analysis.modes.ANALYSES``). ``True``
        takes the defaults of the fit, and ``Rigorous(...)`` sets them, e.g.
        ``rigorous=Rigorous(confidence_level=0.68)``.
    lag : number or list, default=0
        Moves X in time against the other streams. A number estimates the
        quantity at that lag, and a list estimates it at every lag of the
        list, as ``sweep_grid={'lag': [...]}`` does. A lag counts samples, or
        seconds with a ``sample_rate`` or a spike stream.
    equalize_rows : bool, default=False
        Every point of a grid that changes the number of rows, such as a list
        of lags or of window sizes, keeps as many rows as the point with the
        fewest rows has: its first ones.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair,
        and a list of pairs ``[(i, j), ...]`` takes those pairs. Without
        ``y_data`` the pairs are pairs of channels of X.
    n_workers : int, default=1
        Worker processes for parallelisable modes.
    warn_networks_above : int, default=100
        The call warns when it trains more networks than this, the runs of a
        permutation test included. The log gives the number for every call.
    seed : int, optional
        Random seed (``random``/``numpy``/``torch``). **Reproducible at any
        ``n_workers``.** Each task seeds itself from ``seed``, its repeat and
        its role (``neural_mi/seeds.py``), so which worker runs which task, and
        in what order, does not change what it draws. Results at different
        ``n_workers`` agree to within float rounding. On some platforms a worker
        process rounds the last digits of its arithmetic differently from the
        calling process. Without a seed one is drawn and
        recorded in ``Results.settings['random_seed']``: the terms of a difference
        quantity share their split and evaluation rows through it.
    verbose : bool, optional
        True shows the library's informational log lines for this call. False hides them and
        keeps the log lines at warning level and above. Python warnings do not depend on it.
        None, the default, keeps the level set by ``nmi.set_verbosity()``.
    show_progress : bool
        Progress bars.
    device : str, optional
        Compute device ('cpu'/'cuda'/'mps'); auto-detected if None.
    permutation : bool or Permutation, default=False
        Tests every row of the result against a null built by rerunning the
        call with X moved in time, and adds a ``p_value`` column. ``True``
        takes the defaults of the test, and ``Permutation(...)`` sets them, e.g.
        ``permutation=Permutation(n_permutations=100)``.

    Returns
    -------
    neural_mi.results.Results
    """
    started = time.time()
    correction = Rigorous() if rigorous is True else (rigorous or None)
    test = Permutation() if permutation is True else (permutation or None)
    with call_verbosity(verbose), collect_repeats(), one_call():
        call = resolve_call(
            x_data, y_data, quantity=_quantity, function=_function, preprocessing=preprocessing,
            model=model, training=training, evaluation=evaluation, split=split, estimator=estimator, output=output,
            sweep_grid=sweep_grid,
            n_repeats=n_repeats,
            correction=correction, procedure=_procedure, procedure_settings=_settings,
            window={k: v for k, v in (('window_size', window_size), ('step_size', step_size),
                                      ('step_fraction', step_fraction)) if v is not None},
            n_workers=n_workers, warn_networks_above=warn_networks_above, seed=seed, verbose=verbose,
            show_progress=show_progress, device=device, permutation=test, lag=lag, equalize_rows=equalize_rows,
            pairwise=pairwise)
        with signal_words(dict(zip(('x', 'y', 'w'), call.quantity.signals))):
            result = _run(call)
    save_path = call.settings.get('save_best_model_path')
    if save_path:
        _report_saved_networks(save_path, started)
    return result


def _report_saved_networks(save_path: str, started: float) -> None:
    """Say how many networks the call saved, and how much space they take."""
    root, ext = os.path.splitext(save_path)
    saved = [f for f in glob.glob(glob.escape(root) + '*' + ext)
             if os.path.getmtime(f) >= started - 1]
    if not saved:
        return
    size = sum(os.path.getsize(f) for f in saved) / 2 ** 20
    where = save_path if len(saved) == 1 else f"{root}_<labels>{ext}"
    logger.info(f"Saved {len(saved)} network(s) of {size:.1f} MB in total as {where}.")


@dataclass
class Call:
    """The record of one call of :func:`run`: everything that the engine, the checks and the hooks of the modes
    read about the call.

    :func:`resolve_call` builds it from the arguments of ``run()``, with the settings that the caller gave.
    ``validation.ParameterValidator`` checks it, and ``apply_defaults`` then fills ``settings`` from the schema,
    ``mode_settings`` from the declaration of the mode and ``rigorous`` from ``RIGOROUS_SETTINGS``. A part of a
    preparation grid is a copy of the record with the values of the part (:func:`_run_preparation_grid`).
    """
    # The analysis (analysis/modes.py, MODES).
    mode: str
    # The kind of quantity that the call estimates and the values of its parameters. ``quantity_named`` says that
    # the call named the quantity. ``several_terms`` says that each estimate trains the terms of a quantity of
    # several terms. A quantity over time whose windows leave its conditioning group empty trains one term.
    quantity: QuantityKind
    quantity_parameters: Dict[str, Any]
    quantity_named: bool
    several_terms: bool
    # Every base setting (defaults.BASE_PARAMS_SCHEMA) and the keys that the caller gave in a config or in the
    # grid.
    settings: Dict[str, Any]
    set_by_caller: FrozenSet[str]
    # The settings of the mode (Mode.settings) without the number of workers and the settings of the correction.
    mode_settings: Dict[str, Any]
    # The settings of the rigorous correction when the call asks for it, or None.
    rigorous: Optional[Dict[str, Any]]
    # The settings of the permutation test (defaults.PERMUTATION_SETTINGS), or None without a test.
    permutation: Optional[Dict[str, Any]]
    grid: Dict[str, list]
    # Each stream by name with every setting of its processor (data.plan.resolve_streams). Y without data, the
    # second half of the pairs of the channels of X, reads with the processor and the settings of X.
    streams: Dict[str, Stream]
    preprocessing: Optional[Preprocessing]
    # The channel names of the records of X and Y. They label the result.
    labels: Dict[str, Any]
    n_workers: int
    seed: int
    verbose: Optional[bool]
    show_progress: bool
    device: Optional[str]
    warn_networks_above: int
    # Every point of a grid that changes the rows keeps as many rows as the point with the fewest (_equalized).
    equalize_rows: bool = False
    # The values that a part of a preparation grid holds fixed, or None for the whole call.
    grid_part: Optional[Dict[str, Any]] = None
    # The public function that the call called, which a message names (analysis.modes.named).
    function: Optional[str] = None
    # The pairs of one recording under a lag. Y is then a copy of X that the lag moves, and the pairs stay pairs of
    # the channels of one signal (analysis/pairwise.py).
    pairs_of_one_signal: bool = False
    # What a result records of the signals of the call (_signals_record) and the window of the call.
    signals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    window: Dict[str, Any] = field(default_factory=dict)

    def data(self, name: str):
        """The data of the stream ``name``, or None when the call has no such stream."""
        return self.streams[name].data if name in self.streams else None

    def x_stream(self) -> Stream:
        """The stream X: the stream named ``'x'``, or the first stream of a mapping without one."""
        return self.streams['x'] if 'x' in self.streams else next(iter(self.streams.values()))


def resolve_call(x_data, y_data, *, quantity, preprocessing, model, training, evaluation, split,
                 estimator, output, sweep_grid, correction: Optional[Rigorous], n_workers: int, n_repeats: int = 1,
                 warn_networks_above: int,
                 seed: Optional[int], verbose: Optional[bool], show_progress: bool, device: Optional[str],
                 permutation: Optional[Permutation], lag: Any = None, equalize_rows: bool = False,
                 pairwise: Any = False, procedure: Optional[str] = None,
                 procedure_settings: Optional[Dict[str, Any]] = None,
                 window: Optional[Dict[str, Any]] = None, function: Optional[str] = None) -> Call:
    """The record of a call of :func:`run` (:class:`Call`), built from its arguments.

    Each config is read through ``settings()``. The fields of the shared configs are base settings. The record of a
    signal says how its stream is read, and its channel names label the result. ``correction`` asks for
    the rigorous correction in every analysis that accepts it. ``procedure`` is the procedure that the function of
    a measurement runs, with ``procedure_settings``, the arguments of that function. Without it the procedure is the
    pairs of channels with ``pairwise`` and the estimate otherwise. ``function`` is the public function of the call,
    which a message names. A quantity defined by time offsets takes its windows from the call.
    The checks that read the call as a whole run here: the grid, the requests that the analysis refuses, the
    estimator, the permutation test and custom split indices.
    """
    # The procedure of the call: the one that the function of a measurement asks for, the one that pairwise= asks
    # for, or else the estimate, the procedure that no argument and no function asks for.
    if procedure is not None:
        mode = procedure
    elif pairwise is not False:
        mode = next(name for name, spec in MODES.items() if spec.argument == 'pairwise')
    else:
        mode = next(name for name, spec in MODES.items() if spec.argument is None and spec.function is None)
    pairs = _pairs_of(pairwise)
    if model is not None:
        check_custom_critic(model.custom_critic)
    if preprocessing is not None:
        _resolve_preprocessing(preprocessing)       # a name or transform it cannot use raises here
    grid = _normalise_grid(sweep_grid)
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, (int, np.integer)) or n_repeats < 1:
        raise ValueError(f"n_repeats is how many times each configuration runs, a whole number of at least 1. "
                         f"Got {n_repeats!r}.")
    if n_repeats > 1:
        # The repeats of every configuration are the values of the key repeat_id of the grid, which seed them.
        grid = {**(grid or {}), 'repeat_id': list(range(int(n_repeats)))}
    grid = _grid_with_lags(lag, grid)
    window, grid = _grid_with_window(window or {}, grid)
    x_data, y_data, w_data, named_streams, request, grid, several = _call_quantity(x_data, y_data, quantity, grid)
    _warn_ineffective_settings(mode, model, training, output, split, estimator, several_terms=several,
                               evaluation=evaluation)
    _check_estimator_options(estimator, grid)
    # The estimator of the group and every estimator of a grid: each configuration computes what a separate call
    # with its settings computes, and such a call refuses an estimator that trains no network.
    estimators = ([estimator.name] if estimator is not None else []) + [
        getattr(value, 'name', value) for value in ((grid or {}).get('estimator') or ())]
    untrained = next((name for name in estimators if not trains_network(name)), None)
    if untrained is not None and MODES[mode].reads_critic:
        raise ValueError(
            f"{named(mode, function)} reads the embeddings of a trained critic, and estimator='{untrained}' "
            f"trains none. Use a critic estimator ('infonce' or 'smile')."
        )
    spec = MODES[mode]

    # The base settings that the caller gave.
    settings: Dict[str, Any] = {}
    for config in (model, training, evaluation, split, estimator, output):
        if config is not None:
            settings.update(config.settings())
    if preprocessing is not None:
        # The data check's settings, which every task reads where it checks rows.
        settings.update(_check_settings(preprocessing))

    # The settings of the procedure that a function runs, and the rigorous correction (Rigorous), which every
    # analysis that accepts it reads.
    given_mode = dict(procedure_settings or {})
    if pairwise is not False:
        given_mode['pairs'] = pairs
    if correction is not None:
        given_mode.update(correction.settings(), rigorous=True)
    kind, parameters = resolve_quantity(request) if request is not None else (QUANTITIES['mi'], {})
    corrected = bool(given_mode.get('rigorous'))
    fit = {name: value for name, value in given_mode.items() if name in RIGOROUS_SETTINGS}
    own = {name: value for name, value in given_mode.items()
           if name in spec.settings and name not in RIGOROUS_SETTINGS and name != 'rigorous'}
    _check_grid(mode, grid, model, training, output, split, estimator,
                quantity_keys=tuple(kind.parameters) if request is not None else (), several_terms=several,
                function=function, evaluation=evaluation)
    _check_requests(mode, model, output, grid, y_data is not None or kind.offsets is not None,
                    permutation is not None, corrected, several_terms=len(kind.terms) > 1, function=function)

    # The terms of a difference quantity (conditional MI, transfer entropy, interaction information and the named
    # quantities built on them) are separate trainings. They train and evaluate on the same rows only because
    # every training draws its split, its evaluation rows and its shifts from generators seeded by the call's
    # seed, so a call without one gets one. It is drawn from NumPy's global state, so a session seeded globally
    # (np.random.seed) still reproduces its calls.
    if seed is None:
        seed = int(np.random.randint(2 ** 31))
        logger.info(f"No seed was given: using seed={seed}, recorded in Results.settings['random_seed'].")
    if not isinstance(warn_networks_above, int) or isinstance(warn_networks_above, bool) or warn_networks_above < 1:
        raise ValueError(f"warn_networks_above must be an int of at least 1, got {warn_networks_above!r}.")
    # The settings of the permutation test, resolved and checked in one place, or None without a test.
    tested = resolved_settings(PERMUTATION_SETTINGS, permutation.settings()) if permutation is not None else None
    if tested is not None:
        check_permutation_settings(tested)

    # How each stream is read, resolved once with every setting of its processor (data.plan.resolve_streams). Y is
    # resolved without data too, because a producer that builds its Y from the channels of X reads it with the
    # processor and the settings of X.
    reads_w = 'w' in kind.streams_read()
    data_of = OrderedDict(named_streams) if named_streams is not None else OrderedDict(
        (name, data) for name, data in (('x', x_data), ('y', y_data), ('w', w_data)) if data is not None)
    if w_data is not None and 'w' not in data_of:
        data_of['w'] = w_data
    # A record of a signal (Continuous, Spikes, Categorical) describes its stream, and a plain array that the window
    # of the call cuts is a continuous signal without a clock.
    described, labels = _described_signals(data_of, window, kind, grid)
    # A quantity defined by time offsets keeps every bin of a spike signal, so a record that asks to drop the silent
    # bins is told that the setting has no effect. A record without the setting keeps the default and stays silent.
    if kind.offsets is not None:
        for name, signal in data_of.items():
            if isinstance(signal, SIGNALS['spike']) and signal.drop_empty_windows is True:
                warnings.warn(
                    f"drop_empty_windows=True in {_where_described(name, signal, kind)} has no effect here. A "
                    f"quantity defined by time offsets keeps every bin of a spike signal, because dropping a bin would "
                    f"put two distant bins next to each other and change what an offset means.",
                    UserWarning, stacklevel=user_stacklevel(),
                )
    entries = OrderedDict((name, described.get(name, (data, None, None, None))) for name, data in data_of.items())
    if 'x' in entries:
        entries.move_to_end('x', last=False)
    first = next(iter(entries))
    if 'y' not in entries:
        # Y without data, the second half of the channels of X, reads with the clock, the processor and the
        # settings of X.
        entries['y'] = (None,) + tuple(entries[first][1:])

    def where(name: str) -> str:
        # Y without data has the settings of X.
        name = name if name in data_of else first
        return _where_described(name, data_of[name], kind)

    resolved = resolve_streams(entries, where=where)
    streams = OrderedDict((name, resolved[name]) for name in data_of)
    signals = _signals_record(data_of, resolved, kind)
    x_name = 'x' if 'x' in resolved else next(iter(resolved))
    processor_x, processor_y = resolved[x_name].processor, resolved['y'].processor
    params_x = resolved[x_name].params if processor_x is not None else None
    params_y = resolved['y'].params if processor_y is not None else None
    processor_w = resolved['w'].processor if 'w' in resolved else None
    if w_data is not None and not reads_w:
        warnings.warn(
            f"A third stream W was given, but {kind.label} does not read it. A quantity of several terms, such as "
            f"conditional MI, reads it.",
            UserWarning, stacklevel=user_stacklevel()
        )

    # The custom split indices address the rows that the caller passed (validation._check_custom_split).
    if settings.get('train_indices') is not None or settings.get('test_indices') is not None:
        _check_custom_split(mode, settings.get('train_indices'), settings.get('test_indices'),
                            processed=(any(p is not None for p in (processor_x, processor_y, processor_w))
                                       and not _rows_are_the_samples(described, data_of)),
                            rigorous=corrected,
                            # A lag of the call shifts X, and the lagged split of dimensionality() shifts one half.
                            lag=own.get('channel_split_method') == 'lagged' or 'lag' in (grid or {}),
                            by_offsets=kind.offsets is not None and not _rows_are_the_input(kind, parameters),
                            function=function)

    # A stream that a record or the window of the call describes counts as described by the caller.
    by_record = {key for name in described for key in _READING_KEYS.get(name, ())
                 if not key.endswith('_time') or described[name][1] is not None}
    set_by_caller = (frozenset(settings) | frozenset(by_record) | frozenset(own) | frozenset(fit)
                     | frozenset(grid or {}))
    # The tasks read how X and Y are read, the clocks and the run's own settings from the settings.
    for key, value in (('x_time', resolved[x_name].time), ('y_time', resolved['y'].time),
                       ('processor_type_x', processor_x), ('processor_params_x', params_x),
                       ('processor_type_y', processor_y), ('processor_params_y', params_y),
                       ('verbose', verbose), ('show_progress', show_progress), ('device', device),
                       ('random_seed', seed)):
        if value is not None:
            settings[key] = value
    # A directory becomes one file stem, named after the quantity that the call names, or else after its mode.
    save_path = resolve_model_path(settings.get('save_best_model_path'), request.name if request is not None else mode)
    if save_path:
        settings['save_best_model_path'] = save_path
    return Call(mode=mode, quantity=kind, quantity_parameters=parameters, quantity_named=request is not None,
                several_terms=several, settings=settings, set_by_caller=set_by_caller, mode_settings=own,
                rigorous=fit if corrected else None, permutation=tested, grid=dict(grid or {}),
                streams=streams, preprocessing=preprocessing, labels=labels, n_workers=n_workers, seed=seed,
                verbose=verbose, show_progress=show_progress, device=device,
                warn_networks_above=warn_networks_above, equalize_rows=bool(equalize_rows), function=function,
                signals=signals, window={k: v for k, v in window.items() if v is not None})


def _run(call: Call) -> Results:
    """The engine of one call: seed the call, announce what it costs, and run its preparations of the data.

    A grid over a key that changes the rows runs one preparation for each of its values
    (:func:`_run_preparation_grid`). Every other call is one preparation (:func:`_estimate`). Results do not
    depend on ``n_workers`` beyond float rounding: each task seeds random, NumPy and torch inside its worker from
    the call's seed, its repeat and its role (neural_mi/seeds.py), so which worker runs a task, and when, does not
    change what it draws.
    """
    previous_cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        random.seed(call.seed)
        np.random.seed(call.seed)
        torch.manual_seed(call.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(call.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if call.grid_part is None:
            processors = _stream_processors('w' in call.quantity.streams_read(), call.settings.get('processor_type_x'),
                                            call.settings.get('processor_type_y'),
                                            call.streams['w'].processor if 'w' in call.streams else None,
                                            call.data('w'))
            prep_grid = _preparation_grid(call.mode, call.grid, processors,
                                          quantity_keys=tuple(call.quantity.parameters) if call.quantity_named else ())
            counted = {**call.mode_settings, **(call.rigorous or {}), 'rigorous': call.rigorous is not None,
                       'both_directions': call.quantity_parameters.get('both_directions')}
            _announce_call(call, networks_of(call.mode, call.grid, {k: v for k, v in counted.items() if v is not None},
                                             n_pairs=_n_pairs(call),
                                             n_terms=len(call.quantity.terms) if call.several_terms else 1,
                                             n_permutations=call.permutation['n_permutations'] if call.permutation
                                             else 0))
            if prep_grid:
                return _run_preparation_grid(call, prep_grid, processors)
        return _estimate(call)
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous_cudnn


def _estimate(call: Call, rows_only: bool = False) -> Union[Results, int]:
    """One preparation of the data of a call: check the record and fill its defaults, check the streams, build the
    plan of the rows, run the analysis and build the result. With ``rows_only`` it returns the number of rows of
    the plan and trains nothing (:func:`_equalized`)."""
    validator = ParameterValidator(call)
    validator.validate()
    validator.apply_defaults()
    spec = MODES[call.mode]
    settings, grid = call.settings, dict(call.grid)
    kind, parameters = call.quantity, call.quantity_parameters
    offsets = kind.offsets is not None
    reads_w = 'w' in kind.streams_read()
    x_stream = call.x_stream()
    x_data, y_data, w_data = x_stream.data, call.data('y'), call.data('w')
    x_time = x_stream.time
    y_time = call.streams['y'].time if 'y' in call.streams else None
    w_time = call.streams['w'].time if 'w' in call.streams else None
    processor_type_x, processor_params_x = settings.get('processor_type_x'), settings.get('processor_params_x')
    processor_type_y, processor_params_y = settings.get('processor_type_y'), settings.get('processor_params_y')
    w_processor_type = call.streams['w'].processor if 'w' in call.streams else None
    w_processor_params = call.streams['w'].params if 'w' in call.streams and w_processor_type else None

    # The settings the mode sets itself where the caller left them unset (analysis/modes.py, MODES). A grid key
    # counts as set: each grid point is resolved where it is merged.
    if spec.overrides is not None:
        settings.update(spec.overrides(settings, call.set_by_caller, y_data is not None))
    # A depth beside a list of widths is not read by the network that takes the list.
    _warn_depths_beside_a_list(settings, grid, call.set_by_caller)
    # The encoders of every configuration of a grid, and how each is loaded and trained.
    for params in grid_settings(settings, grid, ENCODER_CHOICES):
        check_encoders(params, call.mode)
    # Announce what mi_weight and the lambdas mean whenever the bottleneck terms are in play. Each configuration of a
    # grid that differs in them is announced.
    for params in grid_settings(settings, grid, _LOSS_SETTINGS):
        _announce_loss(params)

    DataValidator(x_data, y_data, processor_type_x, processor_type_y,
                  lagged=bool(call.grid_part and 'lag' in call.grid_part), names=kind.signals[:2]).validate()
    # Checked per side, since the two sides can name different encoders and are read through their own
    # processor. A sequential encoder on Y with a static Y is the same mistake as on X. Every encoder a grid names
    # is checked. A quantity defined by time offsets builds its rows from raw (T, n_channels) series. That is the
    # shape that it expects.
    sides = [('encoder', setting(params, 'encoder'), 'processor_type_x', x_data)
             for params in grid_settings(settings, grid, ('encoder',))]
    sides += [('encoder_y', params['encoder_y'], 'processor_type_y', y_data)
              for params in grid_settings(settings, grid, ('encoder_y',))
              if params.get('encoder_y') is not None]
    for name, encoder, processor_key, side_data in sides:
        side_time_dim = hasattr(side_data, 'ndim') and side_data.ndim == 3
        if (settings.get(processor_key) is None and getattr(ENCODERS.get(str(encoder).lower()), 'needs_time_axis', False)
                and not side_time_dim and not offsets):
            stream = processor_key[-1]
            raise ValueError(
                f"{name}='{encoder}' needs rows with a time axis. The call takes the rows of {stream.upper()} as "
                f"given, so they have none. Pass window_size=..., so that the window of the call cuts "
                f"{stream.upper()}, or switch {name} to 'mlp' or 'linear'."
            )

    # How the encoders scale each stream (Model(use_input_scaling=...)), decided once here from the kind of rows each
    # stream gives, before the paths below clear the processor types of rows they build themselves
    # (data.processors.stream_scaling). Without y_data, Y is half of X's channels.
    scaling_kinds = {
        'x': stream_kind_of(processor_type_x, processor_params_x),
        'w': stream_kind_of(w_processor_type, w_processor_params),
        'y': (stream_kind_of(processor_type_y, processor_params_y) if y_data is not None
              else stream_kind_of(processor_type_x, processor_params_x))}
    settings['_scaled_streams'] = scaled_streams(settings, scaling_kinds)
    # An estimator that reads the covariance of the rows reads nothing meaningful in padded spike times.
    estimator_spec = ESTIMATORS.get(settings.get('estimator'))
    times = [name for name, kind in scaling_kinds.items() if kind == 'spike_times' and call.data(name) is not None]
    if estimator_spec is not None and estimator_spec.reads_covariance and times:
        warnings.warn(
            f"The estimator '{estimator_spec.name}' reads the covariance of the rows, and the rows of "
            f"{', '.join(times)} hold spike times padded to a common length. Their covariance has no meaning. "
            f"Give the spikes a bin_size, as in nmi.Spikes(data, bin_size=...), so that the rows hold counts.",
            UserWarning, stacklevel=user_stacklevel())
    # The streams as Preprocessing(...) asks, before any rows are built from them, and the data check, which
    # changes nothing (neural_mi/transforms.py). A quantity defined by time offsets takes both on its series,
    # once its streams are on one grid (estimate.prepare_offsets).
    processor_of = {'x': processor_type_x, 'y': processor_type_y, 'w': w_processor_type}
    if not offsets:
        prepared = _prepare_streams(OrderedDict(x=x_data, y=y_data, w=w_data), processor_of, call.preprocessing,
                                    quantity=named(call.mode, call.function), rate=False, check=True,
                                    encoder_scales=_encoders_scale(settings))
        x_data, y_data, w_data = prepared['x'], prepared['y'], prepared['w']
    # Every mode cuts its rows from one plan of the streams it reads (neural_mi/data/plan.py). Under use_random_window_offset
    # the rows move each epoch, so a call whose rows move leaves the cutting to each training task.
    # Every other call cuts them once, here. Every stream is read by a processor, its own or X's, or arrives as
    # rows built already, and the two cannot share a call.
    reads_w_rows = reads_w and not offsets and w_data is not None
    kinds = OrderedDict([('x', processor_type_x)] + ([('w', w_processor_type)] if reads_w_rows else [])
                        + ([('y', processor_type_y)] if y_data is not None else []))
    if not offsets:
        refuse_mixed_streams([n for n, k in kinds.items() if k is None], [n for n, k in kinds.items() if k is not None])
    windowed = processor_type_x is not None
    shifts = bool(settings.get('use_random_window_offset')) and windowed and not offsets
    streams = OrderedDict()
    if windowed and not offsets:
        streams['x'] = resolve_stream(x_data, x_time, processor_type_x, processor_params_x)
        if reads_w_rows:
            streams['w'] = resolve_stream(w_data, w_time, w_processor_type, w_processor_params)
        if y_data is not None:
            streams['y'] = resolve_stream(y_data, y_time, processor_type_y, processor_params_y)
    plan = None
    if not offsets:
        if reads_w and w_data is None:
            raise ValueError(f"{kind.label} needs a third stream W, and this call gives none.")
        if y_data is None:
            refuse(call.mode, 'without_y', 'A call without y_data', function=call.function)
        # One plan of every stream of the call: the streams that a processor windows, or the rows built already.
        # A task keeps one of those rows in every phase when a stride thins them and they shift.
        if windowed:
            plan = RowPlan(streams, shift=shifts)
        else:
            given = OrderedDict([('x', Stream(x_data))] + ([('w', Stream(w_data))] if reads_w_rows else [])
                                + ([('y', Stream(y_data))] if y_data is not None else []))
            plan = RowPlan(given, phases=int(settings.get(PHASES_KEY) or 1), row_geometry=row_geometry(settings))
        # Every point of a grid keeps as many rows as the point with the fewest (equalize_rows): its first ones.
        cap = settings.get(ROWS_AT_MOST_KEY)
        if cap is not None and len(plan) > cap:
            plan = plan.cut(np.arange(cap))
        if rows_only:
            return len(plan)
        processors = {name: s.processor for name, s in streams.items()}
        # The rows at offset 0, built here for the count and the data check. Rows that do not shift are kept,
        # and every task reads them. Rows that shift stay unbuilt, and each task builds them in its own
        # process.
        n_rows = kept_rows(len(plan), settings)
        report_dropped(plan.rows(), setting(settings, 'warn_retained_window_fraction_below'))
        dropped = drop_note(plan.rows())
        warn_spikes_at_window_start(plan)
        if not shifts and plan.route != 'rows':
            plan = plan.materialize()
        built = plan.rows()
        if plan.geometry() is not None:
            record_rows(settings, plan.geometry())
        estimate._warn_small_sample(n_rows, 'windows' if windowed else 'samples', settings, call.mode,
                                      rows=dict(built['windows']), processors=processors, sweep_grid=grid,
                                      encoder_scales=_encoders_scale(settings, processors), dropped=dropped)
    estimate._warn_if_shift_windows_dead(settings, call.mode, shifts or (offsets and int(parameters.get('stride') or 1) > 1),
                                user_set_keys=call.set_by_caller, offsets=offsets)

    record = _params_of(call)
    # The settings of the producer (its ctx): the correction, the quantity, the rows by offset of a quantity
    # defined by time offsets (estimate.prepare_offsets) and the mode's own settings. The declaration of the mode
    # prepares its own settings from the record (analysis/modes.py, MODES).
    ctx = {'rigorous': call.rigorous, 'quantity': kind}
    if offsets:
        # The messages about the rows by offset name the function of the quantity.
        where = f"{kind.name}()"
        plan, built_ctx = prepare_offsets(call, where)
        cap = settings.get(ROWS_AT_MOST_KEY)
        if 'offsets' in built_ctx:
            # The pairs of channels build their rows afterwards, each from its own two channels, so the rows of the
            # pairs are counted and cut there (pairwise._offset_pairs). The plan holds the series.
            built_ctx['rows_at_most'] = cap
            if rows_only:
                return pair_rows(plan, kind, settings, {**built_ctx, **(spec.prepare(call) if spec.prepare else {})})
        elif cap is not None and len(plan) > cap:
            plan = plan.cut(np.arange(cap))
            if built_ctx.get('reverse') is not None:
                built_ctx['reverse'] = built_ctx['reverse'].cut(np.arange(min(cap, len(built_ctx['reverse']))))
        if rows_only:
            return len(plan)
        ctx.update(built_ctx)
    if spec.prepare is not None:
        ctx.update(spec.prepare(call))
    to_bits = settings['units'] == 'bits'
    if call.permutation is not None and call.permutation['shuffle_method'] == 'circular':
        # The shift moves the samples of X in the plan, so its room is known once the plan is built.
        check_circular_room(plan, call.permutation['min_shift_fraction'])
    produced = produce(call.mode, plan, None, None, settings, grid, ctx=ctx, to_bits=to_bits, n_workers=call.n_workers)
    result = build_results(record, produced['rows'],
                           config_keys=produced['config_keys'],
                           axis_keys=produced['axis_keys'],
                           mean_cols=produced['mean_cols'], first_cols=produced['first_cols'],
                           details=produced['details'],
                           row_scalars=produced['row_scalars'],
                           view=view_of(call.mode, ctx['quantity'], call.rigorous is not None),
                           counted=produced.get('counted'))
    if call.permutation is not None:
        # resolve_call refused a null the mode cannot give (_check_requests).
        trials = permutation_nulls(
            produce, call.mode, plan, None, None, settings, grid, ctx=ctx, to_bits=to_bits,
            n_permutations=call.permutation['n_permutations'], n_workers=call.n_workers,
            shuffle_method=call.permutation['shuffle_method'],
            min_shift_fraction=call.permutation['min_shift_fraction'])
        attach_nulls(result, trials, produced['axis_keys'])
    return result


def _as_list(value):
    """A range or an array of a setting as a list, as the record of a result keeps it."""
    return list(value) if isinstance(value, (range, np.ndarray)) else value


# The keys under which the engine hands the resolved streams to the tasks. A result records the signals of the call
# in their place (_signals_record).
_STREAM_KEYS = frozenset(key for keys in _READING_KEYS.values() for key in keys)


def _params_of(call: Call) -> Dict[str, Any]:
    """The settings recorded on the result: the signals of the call under the arguments that took them
    (``signals``), the window of the call and the resolved settings, with every grid key holding its grid in
    ``base_params``. A call with the correction records ``rigorous`` and the settings of the fit. A call that
    names its quantity, or a quantity defined by time offsets, records the quantity and the values of its
    parameters that the grid does not vary."""
    settings = call.settings
    params = {'function': call.function,
              'signals': call.signals,
              **call.window,
              'base_params': {k: v for k, v in {**settings, **call.grid}.items() if k not in _STREAM_KEYS},
              'sweep_grid': call.grid or None,
              'units': settings['units'],
              'estimator': settings['estimator'],
              'random_seed': call.seed,
              'n_workers': call.n_workers,
              **{name: _as_list(value) for name, value in call.mode_settings.items()}}
    if call.rigorous is not None:
        params.update({name: _as_list(value) for name, value in call.rigorous.items()}, rigorous=True)
    if call.preprocessing is not None:
        params['preprocessing'] = _describe_preprocessing(call.preprocessing)
    if call.quantity_named or call.quantity.offsets is not None:
        params.update(quantity=call.quantity.name,
                      **{k: v for k, v in call.quantity_parameters.items() if k not in call.grid})
    return params


