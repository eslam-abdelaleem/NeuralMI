# neural_mi/engine.py
"""The engine of a call: :func:`run`, the record of a call (:class:`Call`) that :func:`resolve_call` builds from its
arguments, the loop over the preparations of the data (:func:`_run_preparation_grid`) and the code that turns a
plan of rows into a result (:func:`_estimate`).
"""
import functools
import inspect
import os
import random
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

from neural_mi.analysis import report
from neural_mi.analysis.assemble import build_results, merge_results
from neural_mi.analysis.estimate import estimated_kind, offsets_of, prepare_offsets, stream_plan
from neural_mi.analysis.grid import grid_settings, network_labels, split_grid, split_preparation, written_twice
from neural_mi.analysis.analyses import ANALYSES, named, networks_of, produce, refusal, view_of
from neural_mi.analysis.pairwise import PairsOfAPlan, channel_pairs, check_pairs, n_channels, report_pair_rows
from neural_mi.analysis.permutation import attach_nulls, check_room, permutation_nulls, tested_signals
from neural_mi.analysis.quantity import QUANTITIES, Quantity, QuantityKind, given_w, resolve_quantity, takes_a_list
from neural_mi.analysis.report import covariance_reader, direct_reading, scaled_inputs
from neural_mi.analysis.runner import one_call
from neural_mi.config import (SIGNALS, Estimator, Evaluation, Model, Output, Permutation, Preprocessing, Rigorous,
                              Split, Training)
from neural_mi.data.check import data_check_settings, refuse_values_that_are_not_finite
from neural_mi.data.grid import refuse_mixed_streams, sample_clock
from neural_mi.data.offsets import signals_of_spec
from neural_mi.data.plan import (RowPlan, Stream, check_clocks, check_rate, check_record, clock_of, drop_note,
                                 read_signal, record_without_window, refuse_step_without_window,
                                 refuse_unread_grid_keys, report_rows, resolve_streams, signal_entry,
                                 warn_first_interval, warn_unread_record_settings, window_without_signal)
from neural_mi.data.processors import scaled_streams, stream_kind_of
from neural_mi.data.rows import PHASES_KEY, ROWS_AT_MOST_KEY, SPAN_KEY, STEP_KEY, kept_rows, record_rows
from neural_mi.data.streams import prepare as _prepare_streams
from neural_mi.defaults import (ARGUMENTS, PERMUTATION_SETTINGS, PROCESSOR_PARAMS_SCHEMA, RIGOROUS_SETTINGS,
                                processor_setting, resolved as resolved_settings, setting)
from neural_mi.estimators import ESTIMATORS, trains_network
from neural_mi.messages import (call_verbosity, function_name, logger, signal_name, signal_words,
                                user_stacklevel)
from neural_mi.models.embeddings import encoder_class
from neural_mi.models.factory import SIDE_ENCODER_SETTINGS, check_custom_critic, image_decoders, library_encoders
from neural_mi.training.epochs import check_custom_smoothing
from neural_mi.models.io import announce_saving_several, resolve_model_path, with_labels, with_model_labels
from neural_mi.places import (FUNCTIONS, WINDOW_KEYS, check_value, empty_list, is_list, listed_as, plain, read_as,
                              wrong_value)
from neural_mi.repeats import collect_repeats
from neural_mi.results import Results
from neural_mi.seeds import generators_kept
from neural_mi.transforms import (describe as _describe_preprocessing, resolve as _resolve_preprocessing,
                                  transforms_of_each)
from neural_mi.validation import (ENCODER_CHOICES, LOSS_SETTINGS, PROCESSOR_KEYS, ParameterValidator,
                                  announce_loss, check_custom_split, check_encoders, check_estimator_options,
                                  check_grid, check_pair, check_requests, check_signal, check_values, entry_of,
                                  normalise_grid, warn_depths_beside_a_list, warn_ineffective_settings)


# Each analysis is declared once, in analysis/analyses.py (ANALYSES): its producer, its
# settings, what it accepts and the settings it sets itself.


def _preparation_grid(sweep_grid: Optional[dict], processors: List[Optional[str]], quantity_keys=()) -> dict:
    """The keys of `sweep_grid` that need one preparation of the data each: the window, the settings of a signal, the
    settings that the preparation itself reads (defaults.PREPARATION_SETTINGS), the windows of the quantity and the lag.
    ``processors`` lists the processor of each signal of the call.

    Raises when the grid varies a setting that no signal of the call reads.
    """
    if not sweep_grid:
        return {}
    keys = [k for k in sweep_grid if k in PROCESSOR_KEYS]
    for key in keys:
        if not any(key in PROCESSOR_PARAMS_SCHEMA.get(processor, ()) for processor in processors):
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


def _n_pairs(call: 'Call') -> List[int]:
    """The channel pairs that each configuration of a pairwise call estimates, in the order of the configurations of
    its grid: the pairs it names, or every pair of its channels. A lag other than 0 gives a quantity without a
    direction a value for each order of a pair of one recording (pairwise.PairsOfAPlan)."""
    configs, _ = split_grid(call.grid)
    if call.listed_pairs is not None:
        return [len(call.listed_pairs)] * len(configs)
    y_data = call.data('y')
    shape = (n_channels(call.x_stream().data), n_channels(y_data) if y_data is not None else None)
    one_order = len(channel_pairs(*shape))
    both_orders = len(channel_pairs(*shape, both_orders=True)) if call.quantity.reverse is None else one_order
    return [both_orders if config.get('lag') else one_order for config in configs]


def _terms_of_each(kind: QuantityKind, parameters: Dict[str, Any], grid: Optional[dict]) -> List[int]:
    """The networks that a repeat of each configuration of ``grid`` trains for its estimate, in the order of the
    configurations: one for each term of the quantity that the configuration estimates (estimate.estimated_kind).
    ``parameters`` gives the parameters of ``kind`` that the grid does not vary."""
    configs, _ = split_grid(grid)
    return [len(estimated_kind(kind, {**parameters, **{k: v for k, v in config.items() if k in kind.parameters}}).terms)
            for config in configs]


def _announce_call(call: 'Call') -> None:
    """Messages about the cost of the whole call, given once per call. The count of the networks adds the networks
    of each configuration (analyses.networks_of): one for each term of the quantity that the configuration estimates
    (:func:`_terms_of_each`) and for each pair that it estimates (:func:`_n_pairs`). An estimate trains no network
    when its estimator trains nothing, as 'ksg' and 'gaussian' do. The count therefore keeps the configurations
    whose estimator trains one."""
    configs, _ = split_grid(call.grid)
    n_configs = len(configs)
    counted = functools.partial(
        networks_of, call.analysis, call.grid, call.analysis_settings, rigorous=call.rigorous,
        both_directions=bool(call.quantity_parameters.get('both_directions')), n_pairs=_n_pairs(call),
        n_terms=_terms_of_each(call.quantity, call.quantity_parameters, call.grid), has_y=call.data('y') is not None,
        n_channels=n_channels(call.x_stream().data))
    each, exact = counted(n_permutations=call.permutation['n_permutations'] if call.permutation else 0)
    estimates = sum(each)
    trains = [trains_network(config.get('estimator', call.settings.get('estimator'))) for config in configs]
    count = sum(n for n, a_network in zip(each, trains) if a_network)
    trained = (f"{count} {'network' if count == 1 else 'networks'}" if exact
               else f"at least {count} {'network' if count == 1 else 'networks'}")
    if count == 0:
        logger.info("This call trains no network, because its estimator reads the rows directly.")
    elif count > call.warn_networks_above:
        warnings.warn(
            f"This call trains {trained}, more than {call.function}(warn_networks_above={call.warn_networks_above}). The number "
            f"grows with the configurations and repeats, the lags or pairs, the terms of the quantity, the rungs of "
            f"the gamma ladder, the directions of transfer entropy and the trials of a permutation test. The call "
            f"runs as asked. A larger warn_networks_above leaves out this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    else:
        logger.info(f"This call trains {trained}.")
    if call.permutation is not None:
        n_permutations, below = call.permutation['n_permutations'], call.permutation['warn_permutations_below']
        across = f" with all {n_configs} configurations" if n_configs > 1 else ""
        # A trial estimates one direction of transfer entropy (permutation.permutation_nulls).
        reruns, estimate = "the whole call", "the call itself"
        if call.quantity_parameters.get('both_directions'):
            moved, in_place = tested_signals(call.pairs_of_one_signal)
            reruns = f"the direction from {moved} to {in_place}"
            estimate = "the estimate of this direction"
        cost = f"Each permutation reruns {reruns}{across}. The test costs {n_permutations} times {estimate}."
        if n_permutations < below:
            warnings.warn(
                f"With Permutation(n_permutations={n_permutations}) the smallest p-value the permutation "
                f"test can report is 1/{n_permutations + 1} = {1 / (n_permutations + 1):.2g}. The call "
                f"warns when n_permutations is below Permutation(warn_permutations_below={below}). {cost}",
                UserWarning, stacklevel=user_stacklevel(),
            )
        else:
            logger.info(cost)
    # A grid can give several paths, with None for a configuration that saves nothing. No trial of a permutation test
    # is saved. The networks have no label when no other key makes configurations and each path gets one network.
    given = [config.get('save_best_model_path', call.settings.get('save_best_model_path')) for config in configs]
    paths = list(dict.fromkeys(path for path in given if path))
    saved = sum(n for n, a_network, path in zip(counted()[0], trains, given) if a_network and path)
    if saved > 1 or (saved and not exact):
        announce_saving_several(paths, one_each=exact and len(set(given)) == n_configs and saved == len(paths))
    if call.n_workers > 1 and call.permutation is None and exact and estimates == 1:
        warnings.warn(
            f"n_workers={call.n_workers} has no effect here. This call "
            f"{'trains one network' if count == 1 else 'computes one estimate'} and has nothing to run in parallel.",
            UserWarning, stacklevel=user_stacklevel(),
        )


def _run_preparation_grid(call: 'Call', prep_grid: dict) -> Results:
    """Run a grid that varies processor parameters, a setting that the preparation reads, a window of the quantity
    or the lag (:func:`_preparation_grid`).

    The data are prepared once per combination of these values, and each preparation runs the rest of the grid,
    so that every configuration computes what a separate call with its settings computes. Each part is a copy of
    the record with the values of the part. The trainings of every part go to the runner in one list, with the
    workers of the call (:func:`_results`). The parts merge into one result whose configurations follow the full
    grid.
    """
    full_grid = dict(call.grid)
    inner = {k: v for k, v in full_grid.items() if k not in prep_grid}
    one_recording = 'lag' in prep_grid and call.pairs_of_one_signal
    first = _first_name(call.streams)
    records = []
    for at, fixed in enumerate(split_grid(prep_grid)[0]):
        # The values of the part are labels of each network of the part. They name a saved network, a network that
        # fails to train and a rigorous fit.
        settings = with_model_labels(call.settings, **network_labels(prep_grid, at))
        streams = OrderedDict(call.streams)
        if one_recording and fixed['lag']:
            # The pairs of one recording: the lag moves the first channel of each pair against the second, as it
            # moves X against Y in the pairs of two signals. Y is a copy of X that the lag moves.
            streams['y'] = call.streams['x']
        elif one_recording:
            # The lag 0 moves nothing, so its part is the call without a lag. It estimates each pair once and refuses
            # a listed pair of a channel with itself, before any part runs.
            n_x = n_channels(call.x_stream().data)
            check_pairs(call.listed_pairs, (n_x, n_x), cross=False, lagged=False)
        if 'lag' in fixed:
            # The windows of every stream but X start the lag later than the windows of X, each in the unit of its own
            # window. The row plan reads each stream on its own clock (data.plan.RowPlan).
            _say_lag_unit(call, fixed['lag'], first, one_recording)
            streams = OrderedDict((name, replace(s, lag=0.0 if name == first else float(fixed['lag'])))
                                  for name, s in streams.items())
        # Each stream that a processor reads takes the values of the part that its processor accepts. Y and W
        # arrive with their settings resolved, X's where they had none (data.plan.resolve_streams).
        streams = OrderedDict((name, s if s.processor is None else
                               replace(s, params={**s.params, **_accepted(fixed, s.processor)}))
                              for name, s in streams.items())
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
                       quantity_parameters=parameters, analysis_settings=dict(call.analysis_settings),
                       rigorous=dict(call.rigorous) if call.rigorous is not None else None)
        records.append((fixed, part))
    # A setting of a record that no part reads stops the call before any work.
    plans, over_time = _row_plans([part for _, part in records]), call.quantity.offsets is not None
    if plans:
        refuse_unread_grid_keys(plans, tuple(prep_grid), over_time)
        # A wrong time stamp can leave a call without a row, so this warning comes before the rows are built.
        warn_first_interval(plans)
    if call.equalize_rows or (len(records) > 1 and 'lag' in prep_grid):
        # Every part is counted before any work, so that a lag that leaves no row stops the call first.
        records = _equalized(records, cut=call.equalize_rows)
    # Each value is prepared from the seed of the call, as a call of its own is. The trainings of every value then go
    # to the runner in one list, with the workers of the call (_results).
    values = []
    for _, part in records:
        _seed(part.seed)
        values.append(_prepare(part))
    if plans:
        warn_unread_record_settings(plans, over_time)
    parts = [(fixed, result) for (fixed, _), result in zip(records, _results(values))]
    # The record of the merged result holds the values of the whole grid, as the record of a call without
    # preparation does, and the record of the rows that every part read.
    params = _with_grid({**parts[0][1].settings, **_read_by_the_parts(parts), 'sweep_grid': call.varied or None,
                         'n_repeats': call.n_repeats}, call.varied)
    # A result whose parts estimated different quantities is described as the quantity that the call named.
    return merge_results(parts, full_grid, params, view=view_of(call.analysis, call.quantity, call.rigorous is not None))


# The record of the rows of a part: the lag that each signal read and the step and the span of a row.
_ROW_RECORD = ('row_lags', STEP_KEY, SPAN_KEY)


def _read_by_the_parts(parts) -> Dict[str, Any]:
    """The record of the rows of the parts of a call (:data:`_ROW_RECORD`). Each key holds the value that every part
    read, or each value once in the order of the parts where the parts read different values, as a setting that a
    list varies holds its values. A key that no part records stays out."""
    record = {}
    for key in _ROW_RECORD:
        values = [result.settings[key] for _, result in parts if key in result.settings]
        if values:
            record[key] = _each_once(values)
    return record


def _each_once(values: List[Any]) -> Any:
    """The value of a setting in the record of a call whose parts or configurations read ``values``: the value that
    all of them read, or the list of each value once in their order."""
    different = []
    for value in values:
        if value not in different:
            different.append(value)
    return different[0] if len(different) == 1 else different


def _equalized(records, cut: bool = True):
    """The parts of a call, each counted on the plan of its rows before any work, and with ``cut`` cut to the smallest
    of the numbers of rows (``equalize_rows=True``). A part is one point of a preparation grid, or the whole call
    without such a grid. The pairs of channels and the two directions of a transfer entropy can have different numbers
    of rows within a part. Every pair and each direction of every part keeps its first rows. A part whose plan has no
    row stops the call with the reason of its plan before any part runs.

    Each part is counted on the plan of its rows (:func:`_prepare` with ``rows_only``), on a copy of its record.
    The count trains nothing, keeps its messages to itself and leaves the random state as it found it, so the call
    reads what the run reads. A call of one part without pairs and without a second direction has one number of rows,
    so it needs no count. A call of one part whose numbers of rows are equal stays as it is and warns.
    """
    call = records[0][1]
    # What can have a number of rows of its own within a part.
    within = ('direction' if call.quantity_parameters.get('both_directions') else
              'pair of channels' if ANALYSES[call.analysis].pairs_of_channels else None)
    counts = []
    with generators_kept(), call_verbosity(False), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for _, part in (records if within or len(records) > 1 else []):
            copy = replace(part, settings=dict(part.settings), analysis_settings=dict(part.analysis_settings),
                           rigorous=dict(part.rigorous) if part.rigorous is not None else None)
            counts.append(_prepare(copy, rows_only=True))
    if not cut:
        return records
    differ = any(len(set(rows)) > 1 for rows in counts)
    if len(records) == 1 and not differ:
        warnings.warn(f"equalize_rows=True has no effect here, because every {within or 'configuration'} of the call "
                      f"has the same number of rows. equalize_rows cuts rows where the values of a list of lags or of "
                      f"windows, the values of a grid over a setting of the rows, the pairs of channels or the two "
                      f"directions of a transfer entropy have different numbers of rows.", UserWarning,
                      stacklevel=user_stacklevel())
        return records
    least = min(min(rows) for rows in counts)
    what = within if differ else 'point of the grid'
    where = ' at every point of the grid' if differ and len(records) > 1 else ''
    logger.info(f"equalize_rows=True: every {what}{where} keeps its first {least} rows, as many as the "
                f"{what.split()[0]} with the fewest has.")
    return [(fixed, replace(part, settings={**part.settings, ROWS_AT_MOST_KEY: least})) for fixed, part in records]


def _first_name(streams: Mapping[str, Any]) -> str:
    """The name of the stream that a call reads as X: ``'x'``, or the first name of a mapping without it."""
    return 'x' if 'x' in streams else next(iter(streams))


def _pairs_of(pairwise) -> Union[bool, List[Tuple[int, int]]]:
    """``pairwise`` as the engine reads it: True for every pair, False without pairs, or the list of the pairs. A pair
    is two channel indices."""
    if isinstance(pairwise, bool):
        return pairwise
    if not is_list(pairwise) or not len(pairwise) or not all(
            is_list(p) and len(p) == 2 and all(isinstance(c, (int, np.integer)) and not isinstance(c, bool) for c in p)
            for p in pairwise):
        raise TypeError(wrong_value("pairwise=...", pairwise,
                                    "True, for every pair of channels, or a list of one or more pairs of channel "
                                    "indices, as in pairwise=[(0, 1), (2, 5)]"))
    return [(int(i), int(j)) for i, j in pairwise]


def _grid_with_lags(lag, grid: Optional[dict]) -> Optional[dict]:
    """The grid of a call with the lags of ``lag`` as the key ``'lag'``. A list asks for every lag of the list
    and a number other than 0 for that lag, as ``sweep_grid={'lag': [...]}`` does. The two forms of one request
    cannot be given together. A lag is a number of samples, or of seconds with a sample rate. The call checked each
    lag before (validation.check_values)."""
    if is_list(lag) and not len(lag):
        raise ValueError(empty_list('lag'))
    lags = [plain(value) for value in lag] if is_list(lag) else (
        [] if lag in (None, 0) else [lag])
    if not lags:
        return grid
    if 'lag' in (grid or {}):
        raise ValueError("lag=[...] and sweep_grid={'lag': [...]} ask for the same thing. Give the lags once.")
    return {'lag': lags, **(grid or {})}


def _call_quantity(x_data, y_data, quantity, sweep_grid: Optional[dict], function: Optional[str] = None):
    """The streams and the quantity of a call that names its quantity (``run(_quantity=...)``, which the named
    functions set).

    A mapping in place of ``x_data`` gives the streams by name: ``'x'``, ``'y'`` and ``'w'``, or the names that
    the offsets of the quantity read. A stream that no group of the spec of a call reads is left out
    (:func:`neural_mi.data.offsets.signals_of_spec`). A list for a window of the quantity runs every value as a key
    of the grid, and the grid refuses a window that the call also gives. ``several`` says whether the estimate of
    some value of such a list trains the terms of a quantity of several terms. A quantity over time whose windows
    leave its conditioning group empty trains one term (:func:`_terms_of_each`).
    Returns ``(x_data, y_data, w_data, streams, quantity, sweep_grid, several)``.
    """
    streams = OrderedDict(x_data) if isinstance(x_data, Mapping) else None
    w_data = None
    kind, parameters = resolve_quantity(quantity, function) if quantity is not None else (None, {})
    if streams is not None:
        if 'spec' in parameters:
            streams = signals_of_spec(function or kind.name, streams, parameters['spec'])
        x_data = streams[_first_name(streams)]
        y_data = streams.get('y', y_data)
        w_data = streams.get('w')
    if quantity is None:
        return x_data, y_data, w_data, streams, None, sweep_grid, False
    kind = given_w(kind, w_data is not None)
    given = quantity.parameters if isinstance(quantity, Quantity) else {}
    for name in given:
        if name in (sweep_grid or {}):
            own = f"{function or kind.name}() takes '{name}' as its own argument."
            # A window takes a list and runs every value. Every other argument of a quantity takes one value.
            if takes_a_list(name, kind.parameters[name]):
                raise ValueError(f"{own} Pass the values as {name}=[...] and leave '{name}' out of sweep_grid.")
            raise ValueError(f"{own} The argument takes one value, so leave '{name}' out of sweep_grid and make one "
                             f"call for each value.")
    swept = {name: list(value) for name, value in parameters.items() if isinstance(value, list)}
    fixed = {name: (value[0] if name in swept else value) for name, value in parameters.items()}
    if swept:
        sweep_grid = {**swept, **(sweep_grid or {})}
    several = any(n > 1 for n in _terms_of_each(kind, fixed, swept))
    return x_data, y_data, w_data, streams, Quantity(kind.name, **{k: v for k, v in fixed.items() if v is not None}), \
        sweep_grid, several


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


def _where_described(name: str, signal) -> str:
    """Where a call wrote the settings of the stream ``name`` that a signal of the call describes."""
    if isinstance(signal, tuple(SIGNALS.values())):
        return f"nmi.{type(signal).__name__}() of {signal_name(name)}"
    return f"the window of the call for {signal_name(name)}"


def _step_of(record) -> Optional[float]:
    """The time step of a record of a signal: the bin of a spike signal, or one sample of a continuous signal, in
    the unit of its clock. None for spikes without a bin."""
    return _time_step(record.kind, getattr(record, 'bin_size', None), getattr(record, 'sample_rate', None),
                      clock_of(record))


def _time_step(kind: str, bin_size: Optional[float], sample_rate: Optional[float], clock) -> Optional[float]:
    """The time step of a signal of a function over time from its kind and its settings: the bin of a spike signal,
    or one sample of a continuous signal (:func:`neural_mi.data.grid.sample_clock`), in the unit of its clock. None
    for spikes without a bin."""
    if kind == 'spike':
        return bin_size
    clock = None if clock is None else np.asarray(clock, dtype=float).ravel()
    return sample_clock(0 if clock is None else len(clock), clock, sample_rate)[1]


def _rows_are_the_samples(described, data_of, window: Mapping[str, Any]) -> bool:
    """Whether every stream of the call is a plain array that ``window``, the window of one configuration, cuts into
    windows of one sample with a step of one sample: the rows are then the samples that the call passed, in order, and
    custom split indices still address them."""
    return (bool(described) and not any(isinstance(data_of[name], tuple(SIGNALS.values())) for name in described)
            and window.get('window_size') == 1 and window.get('step_size') in (None, 1)
            and window.get('step_fraction') in (None, 1))


def _grid_with_window(window: Dict[str, Any], grid: Optional[dict]) -> Tuple[Dict[str, Any], Optional[dict]]:
    """The window of a call with a list in place of a value: the values of the list are a key of the grid, before
    the keys that the grid gives, as the values of a list of lags are. The window keeps the first value, so
    that every signal that it cuts has a window before the grid sets one. A key that the call writes as an argument
    and in sweep_grid is refused, because the call asks for it twice."""
    fixed, swept = {}, {}
    for key, value in window.items():
        if grid and key in grid:
            raise ValueError(f"{key} is written twice: as an argument and in sweep_grid. Write it once.")
        if is_list(value):
            values = list(value)
            if not values:
                raise ValueError(empty_list(key))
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
            if record.kind == 'categorical':
                raise ValueError(f"The signal {signal_name(name)} is a nmi.Categorical() signal. A function over time "
                                 f"reads one row for each time step. A categorical signal spends the last axis of its "
                                 f"rows on its categories, so a function over time cannot read it.")
            check_record(record, _where_described(name, record))
            step = _step_of(record)
            if step is None and (grid or {}).get('bin_size'):
                # The grid gives the bin. Each part of the preparation loop reads its own (_run_preparation_grid).
                step = list(grid['bin_size'])[0]
            if step is None:
                raise ValueError(f"The signal {signal_name(name)} is a nmi.Spikes() signal without bin_size. A "
                                 f"function over time reads one row for each time step. The step of a spike signal is "
                                 f"its bin_size. Pass nmi.Spikes(data, bin_size=...).")
            steps[name] = step
        cut = {'window_size': min(steps.values())} if steps else {}
    else:
        cut = dict(window)
        for key in WINDOW_KEYS:
            if key not in cut and key in (grid or {}):
                cut[key] = list(grid[key])[0]
        refuse_step_without_window(cut)
        if records and 'window_size' not in cut:
            raise record_without_window(data_of, 'the function')
    described = OrderedDict()
    for name, signal in data_of.items():
        entry = (signal_entry(signal, cut, where=_where_described(name, signal))
                 if not over_time or records else None)
        if entry is not None:
            described[name] = entry
    # A grid over sample_rate gives each record that holds time stamps each of its values (data.plan.check_rate).
    for value in (grid or {}).get('sample_rate') or ():
        for name, record in records.items():
            check_rate(record, _where_described(name, record), value)
    check_clocks(described, signal_name, over_time, lagged='lag' in (grid or {}))
    if window and not over_time and not described:
        raise window_without_signal(window)
    channels = {f"channel_names_{name}": records[name].channel_names for name in ('x', 'y')
                if name in records and records[name].channel_names is not None}
    return described, channels


def _rows_are_the_input(kind, parameters) -> bool:
    """Whether the rows that a quantity builds by offset are the rows that the call passed, in order: every
    offset is 0 and the stride is 1. Custom split indices then still address them. ``parameters`` are the parameters
    of the quantity in one configuration."""
    spec = offsets_of(kind, parameters)
    return int(parameters.get('stride') or 1) == 1 and all(offset == 0 for group in spec.values()
                                                           for _, offset in (group or []))


def _check_lag_counts(grid: Optional[dict], over_time: bool, rows_given: bool) -> None:
    """Refuse a lag that is no whole number where a lag counts: rows given without a window, and the steps of the grid
    of a function over time. A float with a whole value, such as 2.0, counts (places.check_value)."""
    if not (over_time or rows_given):
        return
    reason = ("A function over time counts its lag in steps of its grid." if over_time else
              "A call without a window reads its rows as given, so its lag counts rows.")
    for value in (grid or {}).get('lag', []):
        check_value("lag=...", {'type': int, 'reason': reason}, value)


def _record_lags(call: 'Call', settings: Dict[str, Any], lags) -> None:
    """Record the lag that each signal read under ``row_lags``, by the argument that took the signal, beside the
    lag of the call. A call without a lag records none. A signal read by its samples reads a lag at the sample that
    a start at that time reads (data.plan.RowPlan)."""
    if 'lag' in (call.grid_part or {}) and lags:
        settings['row_lags'] = {_argument_of(name, call.quantity): float(value) for name, value in lags.items()}


def _say_lag_unit(call: 'Call', lag, first: str, one_recording: bool) -> None:
    """Say in the log what a lag of the call pairs: the windows of the first signal with the windows of every other
    signal, the rows of rows given, or the steps of the grid of a function over time. The pairs of ``one_recording``
    read the first signal twice, so their lag pairs it with itself as well."""
    x, others = signal_name(first), [signal_name(name) for name in call.streams if name != first]
    others = listed_as(others + [x] if one_recording else others)
    later = f"{'+' if lag >= 0 else '-'} {abs(lag):g}"
    if call.quantity.offsets is not None:
        mine = f"step t of {x}"
        theirs = f"step t {later} of {others}. The lag counts steps of the grid of the function."
    elif all(s.processor is None for s in call.streams.values()):
        mine, theirs = f"row i of {x}", f"row i {later} of {others}."
    else:
        mine = f"the window of {x} at the time t"
        theirs = (f"the window of {others} at the time t {later}. The lag is in the unit of the window of each "
                  f"signal.")
    logger.info(f"At lag={lag:g} {mine} pairs with {theirs}")


def _accepted(values: dict, processor: Optional[str]) -> dict:
    accepted = PROCESSOR_PARAMS_SCHEMA.get(processor, ())
    return {k: v for k, v in values.items() if k in accepted}



def _words_of(quantity) -> Dict[str, str]:
    """The arguments that take the signals of a call of ``quantity``: the signals of its kind, as in ``source``
    and ``target`` for transfer entropy. A measurement and a name that no kind has keep ``x``, ``y`` and ``w``."""
    name = quantity.name if isinstance(quantity, Quantity) else quantity
    signals = QUANTITIES[name].signals if name in QUANTITIES else ('x', 'y', 'w')
    return dict(zip(('x', 'y', 'w'), signals))


def run(
    x_data: Any,
    y_data: Any = None,
    *,
    # The quantity that a named function sets (analysis.quantity.Quantity). No page documents it.
    _quantity: Optional[Union[str, Quantity]] = None,
    # The settings of the analysis that the function of a measurement runs, the arguments of that function. No page
    # documents them.
    _settings: Optional[Dict[str, Any]] = None,
    # The public function that the call called, which a message names. No page documents it.
    _function: Optional[str] = None,
    # The keywords that the caller wrote, of the public function that the call called. A setting of the analysis that
    # the caller did not write holds its default, so the call reads from them which ones the caller wrote. No page
    # documents it.
    _written: Optional[FrozenSet[str]] = None,
    # The shared arguments (quantities.SHARED). Every public function applies their defaults before it calls the
    # engine, so the engine writes none of them again.
    preprocessing: Optional[Preprocessing],
    model: Optional[Model],
    training: Optional[Training],
    evaluation: Optional[Evaluation],
    split: Optional[Split],
    estimator: Optional[Estimator],
    output: Optional[Output],
    sweep_grid: Optional[Dict[str, list]],
    n_repeats: int,
    rigorous: Union[bool, Rigorous],
    equalize_rows: bool,
    n_workers: int,
    warn_networks_above: int,
    seed: Optional[int],
    verbose: Optional[bool],
    show_progress: bool,
    device: Optional[str],
    permutation: Union[bool, Permutation],
    # The window of the call, the lag and the pairs, which only some functions take.
    window_size: Optional[float] = None,
    step_size: Optional[float] = None,
    step_fraction: Optional[float] = None,
    lag: Any = None,
    pairwise: Union[bool, List[Tuple[int, int]]] = False,
) -> Results:
    """The engine of every public function of the package.

    Each public function, such as :func:`neural_mi.mi`, checks its call and calls this function with the quantity
    or the analysis that it asks for. The package does not export this function. Every config is optional.
    Omitted configs and unset fields fall back to the defaults in :data:`neural_mi.defaults.BASE_PARAMS_SCHEMA`.
    The analysis of the call follows from the function that was called and from ``pairwise``.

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
        A list, a tuple and a table of pandas give the result of the array of
        their numbers.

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
        analysis accepts is its entry of ``analysis.analyses.ANALYSES``.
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
        every analysis that accepts it (``analysis.analyses.ANALYSES``). ``True``
        takes the defaults of the fit, and ``Rigorous(...)`` sets them, e.g.
        ``rigorous=Rigorous(confidence_level=0.68)``.
    lag : number or list, default=0
        Moves X in time against the other streams. A number estimates the
        quantity at that lag, and a list estimates it at every lag of the
        list, as ``sweep_grid={'lag': [...]}`` does. With a window a lag is in
        the unit of time of the window of each signal. Without one it counts
        rows. A function over time counts its lag in the steps of its grid.
    equalize_rows : bool, default=False
        Every point of a grid that changes the number of rows, such as a list
        of lags or of window sizes, keeps as many rows as the point with the
        fewest rows has: its first ones. The pairs of channels and the two
        directions of a transfer entropy keep one number of rows in the same
        way, with or without a grid.
    pairwise : bool or list of pairs, default=False
        Estimates the quantity for pairs of channels. ``True`` takes every pair,
        and a list of pairs ``[(i, j), ...]`` takes those pairs. Without
        ``y_data`` the pairs are pairs of channels of X.
    n_workers : int, default=1
        Worker processes for the networks of the call.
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
        recorded in ``Results.settings['seed']``: the terms of a difference
        quantity share their split and evaluation rows through it.
    verbose : bool, optional
        True shows the library's informational log lines for this call. False hides them and
        keeps the log lines at warning level and above. Python warnings do not depend on it.
        None, the default, keeps the level set by ``nmi.set_verbosity()``.
    show_progress : bool
        Progress bars.
    device : str, optional
        Compute device, 'cpu', 'cuda' or 'mps'. None trains on the CPU unless a GPU, timed on the first network of the
        call, is clearly faster.
    permutation : bool or Permutation, default=False
        Tests every row of the result against a null built by rerunning the
        call with X moved in time, and adds a ``p_value`` column. For the pairs
        of the channels of X without ``y_data``, the first channel of each pair
        moves and the second stays in place. ``True`` takes the defaults of the
        test, and ``Permutation(...)`` sets them, e.g.
        ``permutation=Permutation(n_permutations=100)``.

    Returns
    -------
    neural_mi.results.Results
    """
    correction = Rigorous() if rigorous is True else (rigorous or None)
    test = Permutation() if permutation is True else (permutation or None)
    # Every message of the call names a signal by the argument that took it, from its first check on. Every function
    # takes one recording for the pairs of its channels as the argument x. Under a lag the call reads a copy of it as Y
    # (Call.pairs_of_one_signal). A message names that copy `x` as well. So it does for the two halves of one recording
    # in dimensionality(). A function with a third signal gives its signals by name in place of ``x_data``
    # (_call_quantity).
    words = _words_of(_quantity)
    second = x_data.get('y') if isinstance(x_data, Mapping) else y_data
    if second is None and (pairwise is not False or _function == 'dimensionality'):
        words = {**words, 'x': 'x', 'y': 'x'}
    with call_verbosity(verbose), collect_repeats(), one_call(), signal_words(words):
        call = resolve_call(
            x_data, y_data, quantity=_quantity, function=_function, written=_written, preprocessing=preprocessing,
            model=model, training=training, evaluation=evaluation, split=split, estimator=estimator, output=output,
            sweep_grid=sweep_grid,
            n_repeats=n_repeats,
            correction=correction, analysis_settings=_settings,
            window={k: v for k, v in (('window_size', window_size), ('step_size', step_size),
                                      ('step_fraction', step_fraction)) if v is not None},
            n_workers=n_workers, warn_networks_above=warn_networks_above, seed=seed, verbose=verbose,
            show_progress=show_progress, device=device, permutation=test, lag=lag, equalize_rows=equalize_rows,
            pairwise=pairwise)
        with generators_kept():
            result = _run(call)
        # A function or a class that the caller gave stands in the result as the text that names it, so that the result
        # is saved and loaded without it.
        for table in (result.dataframe, result.repeats):
            for key in call.grid:
                if key in table and any(callable(value) for value in table[key]):
                    table[key] = [_with_functions_named(value) for value in table[key]]
        result.settings = _with_functions_named(result.settings)
        _report_saved_networks(result)
    return result


def _with_functions_named(value):
    """``value`` with the text that names each function and each class of the caller in place of it
    (``messages.function_name``), through dicts, lists and tuples."""
    if isinstance(value, dict):
        return {key: _with_functions_named(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_with_functions_named(item) for item in value)
    return function_name(value) if callable(value) else value


def _report_saved_networks(result) -> None:
    """Say how many networks the call saved, how much space they take and where they are. The result records the path of
    each one as ``model_path``: in the rows of ``repeats``, in the trainings of a configuration or in the entry of the
    frozen network of a configuration."""
    entries = list(result.details.values())
    tables = [result.repeats,
              *(value for entry in entries for value in entry.values() if isinstance(value, pd.DataFrame))]
    cells = [cell for table in tables if 'model_path' in table for cell in table['model_path'].dropna()]
    cells += [entry['model_path'] for entry in entries if 'model_path' in entry]
    # The row of a combined repeat holds the paths of its terms.
    saved = list(dict.fromkeys(path for cell in cells for path in ([cell] if isinstance(cell, str) else cell)))
    if saved:
        size = sum(os.path.getsize(path) for path in saved) / 2 ** 20
        # A grid can hold several paths, and None. A path under which no network lies is the stem of the names.
        given = result.settings['save_best_model_path']
        given = list(dict.fromkeys(path for path in (given if isinstance(given, list) else [given]) if path))
        stems = given if {os.path.abspath(path) for path in given} == set(saved) else with_labels(given)
        logger.info(f"Saved {len(saved)} network{'' if len(saved) == 1 else 's'} of {size:.1f} MB in total as "
                    f"{saved[0] if len(saved) == 1 else listed_as(stems)}.")


@dataclass
class Call:
    """The record of one call of :func:`run`: everything that the engine, the checks and the hooks of the analyses
    read about the call.

    :func:`resolve_call` builds it from the arguments of :func:`run`, with the settings that the caller gave.
    ``validation.ParameterValidator`` checks it, and ``apply_defaults`` then fills ``settings`` from the schema,
    ``analysis_settings`` from the declaration of the analysis and ``rigorous`` from ``RIGOROUS_SETTINGS``. A part of a
    preparation grid is a copy of the record with the values of the part (:func:`_run_preparation_grid`).
    """
    # The analysis (analysis/analyses.py, ANALYSES).
    analysis: str
    # The kind of quantity that the call estimates and the values of its parameters. ``quantity_named`` says that
    # the call named the quantity.
    quantity: QuantityKind
    quantity_parameters: Dict[str, Any]
    quantity_named: bool
    # Every base setting (defaults.BASE_PARAMS_SCHEMA) and the keys that the caller gave in a config or in the
    # grid.
    settings: Dict[str, Any]
    set_by_caller: FrozenSet[str]
    # The settings of the analysis (Analysis.settings).
    analysis_settings: Dict[str, Any]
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
    # Every point of a grid that changes the rows, every pair of channels and each direction of a transfer entropy keeps
    # as many rows as the one with the fewest (_equalized).
    equalize_rows: bool = False
    # The values that a part of a preparation grid holds fixed, or None for the whole call.
    grid_part: Optional[Dict[str, Any]] = None
    # The public function that the call called, which a message names (analysis.analyses.named).
    function: Optional[str] = None
    # The pairs of the channels of one recording, without a second signal (analysis/pairwise.py). A lag moves the first
    # channel of each pair against the second through a copy of X as Y (_run_preparation_grid). The pairs stay pairs of
    # the channels of one signal.
    pairs_of_one_signal: bool = False
    # What a result records of the signals of the call (_signals_record), and the window, the lag and the pairs of the
    # call as it gave them. The lag and the pairs have an entry in the call of every function that takes them.
    signals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    arguments: Dict[str, Any] = field(default_factory=dict)

    @property
    def varied(self) -> Dict[str, list]:
        """The settings that the call varies, each with its values. The repeats and a lag given as a number are keys of
        the grid inside the library only. The call gives them as ``n_repeats`` and ``lag``."""
        lag = self.arguments.get('lag')
        one_lag = not is_list(lag) and lag not in (None, 0)
        return {key: values for key, values in self.grid.items()
                if key != 'repeat_id' and not (key == 'lag' and one_lag)}

    @property
    def n_repeats(self) -> int:
        """How many times each configuration runs."""
        return len(self.grid.get('repeat_id') or [0])

    @property
    def listed_pairs(self) -> Optional[List[Tuple[int, int]]]:
        """The pairs of channels that the call lists, or None where it takes every pair."""
        pairs = self.arguments.get('pairwise')
        return pairs if is_list(pairs) else None

    def data(self, name: str):
        """The data of the stream ``name``, or None when the call has no such stream."""
        return self.streams[name].data if name in self.streams else None

    def x_stream(self) -> Stream:
        """The stream X: the stream named ``'x'``, or the first stream of a mapping without one."""
        return self.streams[_first_name(self.streams)]

    def can_add_rigorous(self) -> bool:
        """Whether the call can still turn on the rigorous correction: its analysis accepts the correction
        (:func:`neural_mi.analysis.analyses.refusal`) and the call does not use it. A message names ``rigorous=True``
        as a next step only then."""
        return self.rigorous is None and refusal(self.analysis, 'rigorous') is None


def resolve_call(x_data, y_data, *, quantity, preprocessing, model, training, evaluation, split,
                 estimator, output, sweep_grid, correction: Optional[Rigorous], n_workers: int, n_repeats: int,
                 warn_networks_above: int,
                 seed: Optional[int], verbose: Optional[bool], show_progress: bool, device: Optional[str],
                 permutation: Optional[Permutation], lag: Any, equalize_rows: bool,
                 pairwise: Any = False, analysis_settings: Optional[Dict[str, Any]] = None,
                 window: Optional[Dict[str, Any]] = None, function: Optional[str] = None,
                 written: Optional[FrozenSet[str]] = None) -> Call:
    """The record of a call of :func:`run` (:class:`Call`), built from its arguments.

    Each config is read through ``settings()``. The fields of the shared configs are base settings. The record of a
    signal says how its stream is read, and its channel names label the result. ``correction`` asks for
    the rigorous correction in every analysis that accepts it. The function of a measurement runs the analysis of
    its name, with ``analysis_settings``, the arguments of that function. Every other call runs the pairs of
    channels with ``pairwise`` and the estimate otherwise. ``function`` is the public function of the call,
    which a message names. A quantity defined by time offsets takes its windows from the call.
    The checks that read the call as a whole run here: the grid, the requests that the analysis refuses, the
    estimator, the permutation test and custom split indices.
    """
    # The analysis of the call: the one that the function of a measurement runs, the one that pairwise= asks for,
    # or else the estimate.
    if function in ANALYSES:
        analysis = function
    elif pairwise is not False:
        analysis = 'pairwise'
    else:
        analysis = 'estimate'
    pairwise = _pairs_of(pairwise)
    grid = normalise_grid(sweep_grid)
    for recipe in [model and model.custom_critic, *(grid or {}).get('custom_critic', ())]:
        check_custom_critic(recipe)
    for smooth in [evaluation and evaluation.custom_smoothing_fn, *(grid or {}).get('custom_smoothing_fn', ())]:
        if smooth is not None:
            check_custom_smoothing(smooth)
    if preprocessing is not None:
        _resolve_preprocessing(preprocessing)       # a name or transform it cannot use raises here
    spec = ANALYSES[analysis]
    # The base settings that the caller gave, and the settings of the analysis that a function runs.
    settings: Dict[str, Any] = {}
    for config in (model, training, evaluation, split, estimator, output):
        if config is not None:
            settings.update(config.settings())
    if preprocessing is not None:
        # The settings of the data check. Every task reads them where it checks rows.
        settings.update(data_check_settings(preprocessing))
    own = {name: value for name, value in (analysis_settings or {}).items() if name in spec.settings}
    # Every value of the call against its entry, before the checks that read the values of settings and before any
    # work. Only the checks of pairwise, of a custom critic, of a custom smoothing function, of the transforms and of
    # the form of the grid come first. They read no value that this check reads.
    check_values(settings=settings, grid=grid, analysis=analysis, own=own,
                 rigorous=correction.settings() if correction is not None else None,
                 permutation=permutation.settings() if permutation is not None else None,
                 arguments={'n_workers': n_workers, 'n_repeats': n_repeats, 'seed': seed, 'device': device,
                            'warn_networks_above': warn_networks_above, 'equalize_rows': equalize_rows,
                            'verbose': verbose, 'show_progress': show_progress},
                 window=window, lag=lag)
    # The call reads each value as a value of Python, whichever kind the caller gave, and a count given as a float
    # with a whole value as the whole number (places.read_as). The groups hold the same values, because a check below
    # reads a setting from its group.
    settings = {key: read_as(entry_of(key)[0], value) for key, value in settings.items()}
    model, training, evaluation, split, output = (
        None if group is None else replace(group, **{key: settings[key] for key in group.settings()})
        for group in (model, training, evaluation, split, output))
    own = {key: read_as(spec.settings.get(key), value) for key, value in own.items()}
    grid = {key: [read_as(entry_of(key)[0], value) for value in values] for key, values in grid.items()} if grid else grid
    window = {key: plain(value.tolist() if isinstance(value, np.ndarray) else value)
              for key, value in (window or {}).items()}
    lag, seed, equalize_rows = plain(lag), read_as(entry_of('seed')[0], seed), plain(equalize_rows)
    n_workers, n_repeats = read_as(ARGUMENTS['n_workers'], n_workers), read_as(ARGUMENTS['n_repeats'], n_repeats)
    warn_networks_above = read_as(entry_of('warn_networks_above')[0], warn_networks_above)
    verbose, show_progress = plain(verbose), plain(show_progress)
    if n_repeats > 1:
        # The repeats of every configuration are the values of the key repeat_id of the grid, which seed them.
        grid = {**(grid or {}), 'repeat_id': list(range(int(n_repeats)))}
    grid = _grid_with_lags(lag, grid)
    window, grid = _grid_with_window(window or {}, grid)
    x_data, y_data, w_data, named_streams, request, grid, several = _call_quantity(x_data, y_data, quantity, grid,
                                                                                 function)
    for key, value, count in written_twice(grid):
        warnings.warn(f"{key}={value!r} is written {'twice' if count == 2 else f'{count} times'}. Each written value "
                      f"runs as a configuration of its own, with a config_id of its own.", UserWarning,
                      stacklevel=user_stacklevel())
    # A pair of channels is an axis inside a configuration, so a pair that the list names twice is one row.
    for _, pair, count in written_twice({'pairwise': pairwise if is_list(pairwise) else []}):
        warnings.warn(f"The pair {tuple(pair)!r} is written {'twice' if count == 2 else f'{count} times'} in pairwise. "
                      f"Its estimates are repeats of one row of the result.", UserWarning, stacklevel=user_stacklevel())
    # The rows of a call can move where a window of the call cuts them, alone or as a key of the grid, and where a
    # stride above one thins the rows of a quantity over time.
    rows_move = ('window_size' in (window or {}) or 'window_size' in (grid or {})
                 or (request is not None and int(request.parameters.get('stride') or 1) > 1))
    signals = OrderedDict((name, signal) for name, signal in (
        list((named_streams or {}).items()) or [('x', x_data), ('y', y_data), ('w', w_data)]) if signal is not None)
    records = OrderedDict((name, signal) for name, signal in signals.items()
                          if isinstance(signal, tuple(SIGNALS.values())))
    # The kind of each signal, as its record gives it. An array has no record and is a continuous signal.
    kinds = {next((kind for kind, record in SIGNALS.items() if isinstance(signal, record)), 'continuous')
             for signal in signals.values()}
    warn_ineffective_settings(analysis, model, training, output, split, estimator, several_terms=several,
                               evaluation=evaluation, rows_move=rows_move, grid=grid, records=records, device=device,
                               preprocessing=preprocessing, kinds=kinds,
                               rate=request is not None and QUANTITIES[request.name].rate,
                               permutation=permutation, correction=correction)
    check_estimator_options(estimator, grid)
    # The estimator of the group and every estimator of a grid: each configuration computes what a separate call
    # with its settings computes, and such a call refuses an estimator that trains no network.
    estimators = ([estimator.name] if estimator is not None else []) + list((grid or {}).get('estimator') or ())
    untrained = next((name for name in estimators if not trains_network(name)), None)
    if untrained is not None and ANALYSES[analysis].reads_critic:
        raise ValueError(
            f"{named(analysis, function)} reads the embeddings of a trained critic. nmi.Estimator('{untrained}') "
            f"trains none. Use an estimator that trains a critic "
            f"({listed_as([repr(name) for name in ESTIMATORS if trains_network(name)], 'or')})."
        )
    # The settings of the rigorous correction (Rigorous). Every analysis that accepts the correction reads them.
    corrected = correction is not None
    fit = {key: read_as(RIGOROUS_SETTINGS.get(key), value) for key, value in correction.settings().items()} \
        if corrected else {}
    if isinstance(fit.get('n_chunks'), list):
        # The line is fitted through the different values of gamma. The chunks of a value that the list holds twice are
        # the same rows.
        fit['n_chunks'] = list(dict.fromkeys(fit['n_chunks']))
    kind, parameters = resolve_quantity(request, function) if request is not None else (QUANTITIES['mi'], {})
    kind = given_w(kind, w_data is not None)
    check_grid(analysis, grid, model, training, output, split, estimator,
                quantity_keys=tuple(kind.parameters) if request is not None else (), several_terms=several,
                function=function, evaluation=evaluation, rows_move=rows_move)
    check_requests(analysis, model, output, grid, permutation is not None, corrected, several_terms=several,
                    function=function)

    # The terms of a difference quantity (conditional MI, transfer entropy, interaction information and the named
    # quantities built on them) are separate trainings. They train and evaluate on the same rows only because
    # every training draws its split, its evaluation rows and its shifts from generators seeded by the call's
    # seed, so a call without one gets one. It is drawn from NumPy's global state, so a session seeded globally
    # (np.random.seed) still reproduces its calls.
    if seed is None:
        seed = int(np.random.randint(2 ** 31))
        logger.info(f"No seed was given: using seed={seed}, recorded in Results.settings['seed'].")
    # The settings of the permutation test, resolved, or None without a test.
    tested = resolved_settings(PERMUTATION_SETTINGS, {key: read_as(PERMUTATION_SETTINGS.get(key), value) for key, value
                                                      in permutation.settings().items()}) \
        if permutation is not None else None

    # How each stream is read, resolved once with every setting of its processor (data.plan.resolve_streams). Y is
    # resolved without data too, because a producer that builds its Y from the channels of X reads it with the
    # processor and the settings of X.
    given = named_streams.items() if named_streams is not None else [
        (name, data) for name, data in (('x', x_data), ('y', y_data), ('w', w_data)) if data is not None]
    data_of = OrderedDict()
    for name, signal in given:
        data_of[name] = read_signal(name, signal)
        check_signal(signal_name(name), data_of[name])
    # A record of a signal (Continuous, Spikes, Categorical) describes its stream, and a plain array that the window
    # of the call cuts is a continuous signal without a clock.
    described, labels = _described_signals(data_of, window, kind, grid)
    _check_lag_counts(grid, over_time=kind.offsets is not None, rows_given=not described)
    entries = OrderedDict((name, described.get(name, (data, None, None, None))) for name, data in data_of.items())
    if 'x' in entries:
        entries.move_to_end('x', last=False)
    first = next(iter(entries))
    if 'y' not in entries:
        # Y without data, the second half of the channels of X, reads with the clock, the processor and the
        # settings of X.
        entries['y'] = (None,) + tuple(entries[first][1:])

    resolved = resolve_streams(entries)
    streams = OrderedDict((name, resolved[name]) for name in data_of)
    signals = _signals_record(data_of, resolved, kind)
    x_name = _first_name(resolved)
    processor_x, processor_y = resolved[x_name].processor, resolved['y'].processor
    processor_w = resolved['w'].processor if 'w' in resolved else None
    # The custom split indices address the rows that the caller passed. Each configuration that has them is checked
    # with its own window, lag and parameters of the quantity (validation.check_custom_split).
    windowed = any(p is not None for p in (processor_x, processor_y, processor_w))
    for params in grid_settings({**settings, **window, **parameters}, grid,
                                ('train_indices', 'test_indices', 'lag', *WINDOW_KEYS, *kind.parameters)):
        if params.get('train_indices') is not None or params.get('test_indices') is not None:
            check_custom_split(named(analysis, function), params.get('train_indices'), params.get('test_indices'),
                               rigorous=corrected,
                               by_offsets=kind.offsets is not None and not _rows_are_the_input(
                                   kind, {name: params[name] for name in kind.parameters if name in params}),
                               lagged_split=own.get('channel_split_method') == 'lagged', lag=bool(params.get('lag')),
                               windowed=windowed and not _rows_are_the_samples(described, data_of, params))

    # A group holds only the settings that the caller wrote. The settings of the analysis hold their defaults, so
    # the keywords that the caller wrote tell them apart.
    set_by_caller = (frozenset(settings) | frozenset(key for key in own if written is None or key in written)
                     | frozenset(fit) | frozenset(grid or {}))
    # The tasks read the run's own settings from the settings, and every stream from the plan of its rows.
    for key, value in (('verbose', verbose), ('show_progress', show_progress), ('device', device),
                       ('warn_networks_above', warn_networks_above), ('seed', seed)):
        if value is not None:
            settings[key] = value
    # A directory becomes one file stem, named after the function of the call. Only a call whose estimator trains
    # a network writes one, so only such a call resolves and checks the path.
    if any(trains_network(name) for name in (grid or {}).get('estimator') or [settings.get('estimator')]):
        name, key = function or (request.name if request is not None else analysis), 'save_best_model_path'
        if settings.get(key) is not None:
            settings[key] = resolve_model_path(settings[key], name)
        if key in (grid or {}):
            grid[key] = [resolve_model_path(path, name) for path in grid[key]]
    return Call(analysis=analysis, quantity=kind, quantity_parameters=parameters, quantity_named=request is not None,
                settings=settings, set_by_caller=set_by_caller, analysis_settings=own,
                rigorous=fit if corrected else None, permutation=tested, grid=dict(grid or {}),
                streams=streams, preprocessing=preprocessing, labels=labels, n_workers=n_workers, seed=seed,
                verbose=verbose, show_progress=show_progress, device=device,
                warn_networks_above=warn_networks_above, equalize_rows=bool(equalize_rows), function=function,
                pairs_of_one_signal=spec.pairs_of_channels and y_data is None,
                signals=signals, arguments={
                    **{name: value for name, value in window.items() if value is not None},
                    **{name: value for name, value in (('lag', lag), ('pairwise', pairwise))
                       if name in FUNCTIONS.get(function, ())}})


def _run(call: Call) -> Results:
    """The engine of one call: seed the call, announce what it costs, and run its preparations of the data.

    A grid over a key that changes the rows runs one preparation for each of its values
    (:func:`_run_preparation_grid`). Every other call is one preparation (:func:`_estimate`). The call leaves the
    generators of the process as it found them (:func:`neural_mi.seeds.generators_kept`). Results do not
    depend on ``n_workers`` beyond float rounding: each task seeds random, NumPy and torch inside its worker from
    the call's seed, its repeat and its role (neural_mi/seeds.py), so which worker runs a task, and when, does not
    change what it draws.
    """
    if call.grid_part is None:
        refuse_values_that_are_not_finite(call.streams)
    previous_cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        _seed(call.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if call.grid_part is None:
            prep_grid = _preparation_grid(call.grid, [s.processor for s in call.streams.values()],
                                          quantity_keys=tuple(call.quantity.parameters) if call.quantity_named else ())
            _announce_call(call)
            if call.permutation is not None and call.quantity_parameters.get('both_directions'):
                moved, in_place = tested_signals(call.pairs_of_one_signal)
                warnings.warn(f"The permutation test moves {moved} and tests the direction from {moved} to {in_place} "
                              f"only. both_directions=True adds the reverse direction without a p_value.",
                              UserWarning, stacklevel=user_stacklevel())
            if prep_grid:
                return _run_preparation_grid(call, prep_grid)
        return _estimate(call)
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous_cudnn


def _seed(seed) -> None:
    """Seed random, NumPy and torch with the seed of a call, before the call prepares its data."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _estimate(call: Call) -> Results:
    """One preparation of the data of a call and its result (:func:`_prepare` and :func:`_results`)."""
    plans = _row_plans([call])
    if plans:
        # A wrong time stamp can leave a call without a row, so this warning comes before the rows are built.
        warn_first_interval(plans)
    if call.equalize_rows:
        [(_, call)] = _equalized([({}, call)])
    value = _prepare(call)
    if plans:
        warn_unread_record_settings(plans, call.quantity.offsets is not None)
    return _results([value])[0]


def _row_plans(parts) -> List[RowPlan]:
    """The plans that say which settings of its records a call reads
    (:func:`neural_mi.data.plan.warn_unread_record_settings` and
    :func:`neural_mi.data.plan.refuse_unread_grid_keys`) and on which clock
    (:func:`neural_mi.data.plan.warn_first_interval`). ``parts`` lists the call, or its part for each value of a grid
    that changes the rows. Rows built already have no record, so a call that gets such rows has no plan here. A setting
    that the grid sets as well counts as a setting of the grid. The warning about settings that have no effect names it
    (:func:`neural_mi.validation.warn_ineffective_settings`)."""
    return [RowPlan(OrderedDict((name, replace(s, written=s.written - frozenset(part.grid_part or {})))
                                for name, s in part.streams.items()))
            for part in parts if all(s.processor is not None for s in part.streams.values())]


def _prepare(call: Call, rows_only: bool = False) -> Union['_Value', List[int]]:
    """One preparation of the data of a call: check the record and fill its defaults, check the streams, build the
    plan of the rows and the settings of the producer of the analysis. With ``rows_only`` it returns the numbers of
    rows that a task reads, as :func:`_equalized` compares them: one for the call, one for each pair of channels where
    the pairs keep different windows, or one for each direction of a transfer entropy."""
    validator = ParameterValidator(call)
    validator.validate()
    validator.apply_defaults()
    spec = ANALYSES[call.analysis]
    settings, grid = call.settings, dict(call.grid)
    kind, parameters = call.quantity, call.quantity_parameters
    offsets = kind.offsets is not None
    reads_w = 'w' in kind.streams_read()
    # Every stream of the call as the call resolved it (data.plan.Stream): its data, clock, processor and settings.
    x_stream, y_stream, w_stream = call.x_stream(), call.streams.get('y'), call.streams.get('w')
    x_data, y_data, w_data = x_stream.data, call.data('y'), call.data('w')
    processor_of = {name: (stream.processor if stream is not None else None)
                    for name, stream in (('x', x_stream), ('y', y_stream), ('w', w_stream))}

    # The settings that the analysis sets itself where the caller left them unset (analysis/analyses.py, ANALYSES). A
    # grid key counts as set. Each grid point is resolved where it is merged, so no setting follows here from the value
    # that the call gives beside the grid.
    if spec.overrides is not None:
        settings.update(spec.overrides({k: v for k, v in settings.items() if k not in grid}, call.set_by_caller,
                                       call.analysis_settings, call.data('y') is not None))
    # A depth beside a list of widths is not read by the network that takes the list.
    warn_depths_beside_a_list(settings, grid, call.set_by_caller)
    # The encoders of every configuration of a grid, and how each is loaded and trained.
    for params in grid_settings(settings, grid, ENCODER_CHOICES):
        check_encoders(params, call.analysis, tuple(grid or {}))
    # Announce what mi_weight and the reconstruction weights mean whenever the bottleneck terms are in play. Each
    # configuration of a grid that differs in them is announced.
    for params in grid_settings(settings, grid, LOSS_SETTINGS):
        announce_loss(params)

    # The first stream of a mapping without a stream 'x' has the name that the caller gave it.
    check_pair(x_data, y_data, processor_of['x'], processor_of['y'], (_first_name(call.streams), 'y'))
    # Checked per signal, since the two sides can name different encoders and each signal is read through its own
    # processor. Each signal is checked against the encoder of the library that embeds it (library_encoders) and
    # against the decoder of images that rebuilds it (image_decoders), in every configuration that a grid over the
    # critic, over an encoder or over use_decoder gives. The encoder of X also embeds the third signal of a quantity
    # of three signals, and the decoder of X rebuilds it. Without a signal Y, the Y side reads rows that the analysis
    # cuts out of X.
    data_of = {'x': x_data, 'y': y_data, 'w': w_data}
    sides, third = [], []
    for params in grid_settings(settings, grid, (*SIDE_ENCODER_SETTINGS, 'use_decoder')):
        for decodes, encoders in ((False, library_encoders(params)), (True, image_decoders(params))):
            for own, (name, encoder) in encoders.items():
                stream = 'x' if y_data is None else own
                side = (name, encoder, own, decodes, stream, data_of[stream])
                if side not in sides:
                    sides.append(side)
                side = (name, encoder, own, decodes, 'w', w_data)
                if own == 'x' and reads_w and w_data is not None and side not in third:
                    third.append(side)
    for name, encoder, own, decodes, stream, side_data in sides + third:
        # An encoder that reads only images takes rows of four axes. The call passes such rows as they are. A quantity
        # defined by time offsets builds windows from each signal, so it has no such rows.
        images = decodes or getattr(encoder_class(encoder), 'needs_image', False)
        if images and (offsets or processor_of[stream] is not None or getattr(side_data, 'ndim', 4) != 4):
            windows = "windows of shape (samples, channels, window)"
            if offsets:
                have = (f"{named(call.analysis, call.function)} builds the rows of {signal_name(stream)} as {windows}. "
                        f"Choose")
            else:
                shape = windows if processor_of[stream] is not None else f"of the shape {tuple(side_data.shape)}"
                pass_images = ("Give images of one channel their channel axis, as in images[:, None]"
                               if processor_of[stream] is None and side_data.ndim == 3 else
                               "Pass the images as they are, without a window")
                have = f"The rows of {signal_name(stream)} are {shape}. {pass_images}, or choose"
            raise ValueError(
                f"{'The decoder of ' if decodes else ''}Model({name}='{encoder}') {'rebuilds' if decodes else 'reads'} "
                f"images, rows of shape (samples, channels, height, width). {have} an encoder for rows of their shape, "
                f"such as Model({'encoder' if own == 'x' else 'encoder_y'}='mlp')."
            )

    # How the encoders scale each stream (Model(use_input_scaling=...)), from the kind of rows each stream gives
    # (data.processors.stream_scaling). Without y_data, Y is half of X's channels. The rows of a quantity over time
    # consist of groups of streams, and the task takes the scaling of each group from the plan
    # (analysis.task._scale_inputs).
    def kind_of(stream):
        return stream_kind_of(stream.processor, stream.params if stream.processor else None) if stream is not None \
            else stream_kind_of(None, None)
    scaling_kinds = {'x': kind_of(x_stream), 'w': kind_of(w_stream),
                     'y': kind_of(y_stream) if y_data is not None else kind_of(x_stream)}
    settings['_scaled_streams'] = scaled_streams(settings, scaling_kinds)
    # The value that pads the spike times of each signal, as its record gives it. Y reads X's record where the call has
    # no Y. Rows of another kind have the default, because their record does not read the setting. A network reads the
    # value where it masks padded slots or scales spike times (models.factory), and a saved network keeps it.
    records = {'x': x_stream, 'w': w_stream, 'y': y_stream if y_stream is not None else x_stream}
    settings['_padding_values'] = {
        name: processor_setting('spike', record.params if scaling_kinds[name] == 'spike_times' else {}, 'padding_value')
        for name, record in records.items()}
    report.warn_covariance_rows(settings, grid, {name: kind for name, kind in scaling_kinds.items()
                                                 if call.data(name) is not None})
    # The transforms that change each signal before its rows are built. A saved network keeps them, because its rows are
    # those of the transformed signals (models.io.save_network). The signals of a custom quantity have the names that
    # the caller gave them.
    read = {name: stream for name, stream in {'x': x_stream, 'y': x_stream if y_data is None else y_stream,
                                              'w': w_stream, **call.streams}.items() if stream is not None}
    settings['_transforms'] = transforms_of_each({name: stream.data for name, stream in read.items()},
                                                 {name: stream.processor for name, stream in read.items()},
                                                 call.preprocessing)
    # What the estimators of the call do with the rows, when none of them trains a network.
    direct = direct_reading(settings, grid)
    # The streams as Preprocessing(...) asks, before any rows are built from them, and the data check, which
    # changes nothing (neural_mi/transforms.py). A quantity defined by time offsets takes both on its series,
    # once its streams are on one grid (estimate.prepare_offsets).
    if not offsets:
        prepared = _prepare_streams(OrderedDict(x=x_data, y=y_data, w=w_data), processor_of, call.preprocessing,
                                    quantity=named(call.analysis, call.function), rate=False,
                                    encoder_scales=scaled_inputs(settings), direct=direct,
                                    covariance_reader=covariance_reader(settings, grid))
        x_data, y_data, w_data = prepared['x'], prepared['y'], prepared['w']
    # Every analysis cuts its rows from one plan of the streams it reads (neural_mi/data/plan.py). Under use_random_window_offset
    # the rows move each epoch, so a call whose rows move leaves the cutting to each training task.
    # Every other call cuts them once, here. Every stream is read by a processor, its own or X's, or arrives as
    # rows built already, and the two cannot share a call.
    reads_w_rows = reads_w and not offsets and w_data is not None
    kinds = OrderedDict([('x', processor_of['x'])] + ([('y', processor_of['y'])] if y_data is not None else [])
                        + ([('w', processor_of['w'])] if reads_w_rows else []))
    if not offsets:
        refuse_mixed_streams([n for n, k in kinds.items() if k is None], [n for n, k in kinds.items() if k is not None])
    windowed = processor_of['x'] is not None
    shifts = bool(settings.get('use_random_window_offset')) and windowed and not offsets
    asked = shifts
    streams = OrderedDict()
    if windowed and not offsets:
        # The records of the call with the data as Preprocessing(...) left them. Their settings are resolved once. They
        # keep the order of the call, because the grid starts on a sample of the first stream that has a clock.
        streams['x'] = replace(x_stream, data=x_data)
        if y_data is not None:
            streams['y'] = replace(y_stream, data=y_data)
        if reads_w_rows:
            streams['w'] = replace(w_stream, data=w_data)
    plan, kept, own, fewest = None, None, None, None
    if not offsets:
        # One plan of every stream of the call: the streams that a processor windows, or the rows built already.
        # A task keeps one of those rows in every phase when a stride thins them and they shift.
        lag_of = {name: (call.streams[name].lag if name in call.streams else 0.0) for name in ('y', 'w')}
        given = OrderedDict([('x', Stream(x_data))]
                            + ([('y', Stream(y_data, lag=lag_of['y']))] if y_data is not None else [])
                            + ([('w', Stream(w_data, lag=lag_of['w']))] if reads_w_rows else []))
        planned = streams if windowed else given
        if spec.streams is not None:
            planned = spec.streams(planned, call.analysis_settings)
        plan = stream_plan(planned, settings)
        # The windows move while a network trains. A call whose estimators train none reads them at their places.
        trains = direct is None
        # The rows move only where an offset other than 0 keeps every stream paired (data.plan.RowPlan.offsets).
        # The call says which offsets it draws, or why its rows cannot move.
        if shifts:
            shifts = plan.shift
            report.say_offsets(plan, call.set_by_caller, trains)
        # A pair of channels keeps the windows in which its own spike trains fired. Where the pairs keep different
        # windows, a message of the call about its rows describes the pair with the fewest.
        if spec.pairs_of_channels:
            own = spec.prepare(call)
            pairs = PairsOfAPlan(plan, own)
            fewest = pairs.fewest()
        if rows_only:
            return [len(plan)] if fewest is None else fewest.of_each_pair
        # Under equalize_rows the plan keeps its first rows, as many as _equalized found. Each pair of channels keeps
        # the first ones of its own, so ``kept`` reaches up to the last one of them.
        cap = settings.get(ROWS_AT_MOST_KEY)
        kept = plan if cap is None else plan.first(cap if fewest is None else pairs.rows_up_to(cap))
        # The rows at offset 0, built here for the count and the data check. Rows that do not shift are kept,
        # and every task reads them. Rows that shift stay unbuilt, and each task builds them in its own
        # process.
        n_rows = kept_rows(len(kept), settings) if fewest is None else fewest.count if cap is None else cap
        rows_of_the_messages = kept.rows() if fewest is None else fewest.rows
        report_rows(kept, rows=rows_of_the_messages, threshold=setting(settings, 'warn_retained_window_fraction_below'),
                    pair=None if fewest is None else fewest.pair, moves=trains)
        dropped = drop_note(rows_of_the_messages)
        # The lag that each signal read (data.plan.RowPlan), recorded beside the lag of the call. The whole plan gives
        # it, because the streams of a plan that equalize_rows cut can start at their lag (RowPlan.cut).
        _record_lags(call, settings, plan.rows().get('lags'))
        built = kept.rows()
        if kept.geometry() is not None:
            record_rows(settings, kept.geometry())
        # The producer of the pairs cuts the rows of each pair from the signals of the call (PairsOfAPlan.plans).
        if own is None:
            plan = kept = kept.materialize()
        else:
            own['rows_at_most'] = cap
        report.warn_small_sample(n_rows, 'windows' if windowed else 'rows', settings,
                                      rows=dict(built['windows']), streams=streams, sweep_grid=grid,
                                      encoder_scales=scaled_inputs(settings), dropped=dropped,
                                      of_pair=None if fewest is None else fewest.pair,
                                      advise_rigorous=call.can_add_rigorous())
    report.warn_if_shift_windows_dead(settings, asked or (offsets and int(parameters.get('stride') or 1) > 1),
                                user_set_keys=call.set_by_caller, offsets=offsets, trains=direct is None)

    if offsets:
        # A function over time reads its lag as it is, in steps of its grid.
        _record_lags(call, settings, OrderedDict((name, s.lag) for name, s in call.streams.items()))
    record = _params_of(call)
    # The settings of the producer (its ctx): the correction, the quantity, the rows by offset of a quantity
    # defined by time offsets (estimate.prepare_offsets) and the settings of the analysis. The declaration of the
    # analysis prepares its own settings from the record (analysis/analyses.py, ANALYSES).
    ctx = {'rigorous': call.rigorous, 'quantity': kind}
    of_a_pair = None
    if offsets:
        # The messages about the rows by offset name the function of the call.
        where = named(call.analysis, call.function or kind.name)
        plan, built_ctx = prepare_offsets(call, where)
        # The reverse direction of transfer entropy reads rows of its own.
        directions = plan, built_ctx.get('reverse')
        if 'offsets' in built_ctx:
            # The pairs of channels build their rows afterwards, each from its own two channels, so the rows of the
            # pairs are counted and cut there (pairwise._offset_pairs). The plan holds the series. Any other plan
            # keeps its rows under equalize_rows where it is built (estimate.prepare_offsets).
            built_ctx['rows_at_most'] = settings.get(ROWS_AT_MOST_KEY)
            # The pairs say once for the call which rows they drop and whether few rows reach the estimator.
            directions = report_pair_rows(plan, kind, settings, {**built_ctx, **spec.prepare(call)}, call)
            of_a_pair = directions[0]
        if rows_only:
            return [kept_rows(len(rows), {PHASES_KEY: rows.phases}) for rows in directions if rows is not None]
        ctx.update(built_ctx)
    if spec.prepare is not None:
        ctx.update(spec.prepare(call) if own is None else own)
    to_bits = settings['units'] == 'bits'
    if call.permutation is not None:
        # The shuffle moves what the plan holds of X. These are the samples of X, its windows where the call built them
        # once because they stay, or its rows in a quantity over time. A pair of a quantity over time builds its rows
        # afterwards, so its plan stands for the rows of each pair. The room is known once these rows are built.
        # A pair of channels moves the windows that it keeps, so the pair with the fewest needs the room.
        built_windows = windowed and not offsets and not plan.shift
        pair = fewest.pair if built_windows and fewest is not None else None
        check_room((plan if offsets else kept) if of_a_pair is None else of_a_pair, settings,
                   call.permutation['shuffle_method'], call.permutation['min_shift_fraction'],
                   moved=tested_signals(call.pairs_of_one_signal, pair)[0],
                   unit='rows' if offsets else 'windows' if built_windows else 'samples',
                   count=n_rows if built_windows else None)
    return _Value(call, plan, settings, grid, ctx, record, to_bits)


class _Value(NamedTuple):
    """One prepared value of a call (:func:`_prepare`): its record of the call, the plan of its rows, its settings,
    its grid, the settings of its producer (ctx), the record of its result and whether the result is in bits."""
    call: 'Call'
    plan: Any
    settings: Dict[str, Any]
    grid: Dict[str, Any]
    ctx: Dict[str, Any]
    record: Dict[str, Any]
    to_bits: bool


def _results(values: List[_Value]) -> List[Results]:
    """The result of each prepared value of a call, in their order. The trainings of every value go to the runner in
    one list, with the workers of the call (``analyses.produce``). So do the trials of the permutation test of every
    value (``permutation.permutation_nulls``)."""
    call, to_bits = values[0].call, values[0].to_bits
    inputs = [(value.plan, value.settings, value.grid, value.ctx) for value in values]
    made = produce(call.analysis, inputs, to_bits=to_bits, n_workers=call.n_workers)
    results = []
    for value, produced in zip(values, made):
        if 'row_lags' in value.settings:
            # Every repeat read the lag of each signal that the plan of the value read (_record_lags), also a repeat
            # that combines several networks or fits a ladder.
            for row in produced['rows']:
                row.setdefault('row_lags', value.settings['row_lags'])
        results.append(build_results(value.record, produced['rows'],
                                     config_keys=produced['config_keys'],
                                     axis_keys=produced['axis_keys'],
                                     mean_cols=produced['mean_cols'], first_cols=produced['first_cols'],
                                     details=produced['details'],
                                     row_scalars=produced['row_scalars'],
                                     view=view_of(value.call.analysis, value.ctx['quantity'],
                                                  value.call.rigorous is not None),
                                     counted=produced['counted'], signed=produced['signed']))
    if call.permutation is not None:
        # resolve_call refused a null that the analysis cannot give (check_requests).
        trials = permutation_nulls(
            produce, call.analysis, inputs, to_bits=to_bits,
            n_permutations=call.permutation['n_permutations'], n_workers=call.n_workers,
            shuffle_method=call.permutation['shuffle_method'],
            min_shift_fraction=call.permutation['min_shift_fraction'])
        for result, produced, found in zip(results, made, trials):
            attach_nulls(result, found, produced['axis_keys'])
    return results


def _as_list(value):
    """A range or an array of a setting as a list, as the record of a result keeps it."""
    return list(value) if isinstance(value, (range, np.ndarray)) else value


def _set_by_the_analysis(call: Call) -> Dict[str, Any]:
    """The settings that the analysis of the call sets itself where the caller left them unset (``Analysis.overrides``),
    for the record of the call. Such a setting can depend on a key of the grid, as the normalisation of
    ``dimensionality()`` depends on ``critic``. The record then contains the values of all configurations
    (:func:`_each_once`)."""
    overrides = ANALYSES[call.analysis].overrides
    if overrides is None:
        return {}
    configurations = list(grid_settings(call.settings, call.grid, tuple(call.grid)))
    each = [overrides(params, call.set_by_caller, call.analysis_settings, call.data('y') is not None)
            for params in configurations]
    return {name: _each_once([own.get(name, setting(params, name)) for own, params in zip(each, configurations)])
            for name in dict.fromkeys(name for own in each for name in own)}


def _params_of(call: Call) -> Dict[str, Any]:
    """The settings recorded on the result, the record of what the call ran. ``function`` names the function of the
    call, and with it the quantity. ``signals`` holds the signals under the arguments that took them. Every resolved
    setting stands under its own name, beside the window of the call, ``n_repeats`` and ``equalize_rows``. A call
    with the correction records ``rigorous`` and the settings of the fit, and a call with a permutation test records
    ``permutation`` and the settings of the test. A call that names its quantity, or a quantity defined by time
    offsets, records the values of the parameters of its quantity. A setting that a grid varies holds the values of
    the grid in the order of the call (:func:`_with_grid`). The keys of a task that start with an underscore stay
    with the task."""
    settings = {name: value for name, value in {**call.settings, **_set_by_the_analysis(call)}.items()
                if not name.startswith('_')}
    params = {'function': call.function,
              'signals': call.signals,
              **settings,
              **call.arguments,
              'sweep_grid': call.varied or None,
              'seed': call.seed,
              'n_workers': call.n_workers,
              'n_repeats': call.n_repeats,
              'equalize_rows': call.equalize_rows,
              **{name: _as_list(value) for name, value in call.analysis_settings.items()}}
    if call.rigorous is not None:
        params.update({name: _as_list(value) for name, value in call.rigorous.items()}, rigorous=True)
    if call.permutation is not None:
        params.update(call.permutation, permutation=True)
    if call.preprocessing is not None:
        params['preprocessing'] = _describe_preprocessing(call.preprocessing)
    if call.quantity_named or call.quantity.offsets is not None:
        params.update(call.quantity_parameters)
    return _with_grid(params, call.varied)


def _with_grid(params: Dict[str, Any], grid: Dict[str, Any]) -> Dict[str, Any]:
    """``params`` with every key of ``grid`` (``Call.varied``) holding the values of the grid, in the order of the call,
    at the first level and in the entry of each signal whose record has that setting. No key holds the value of one
    configuration of the grid."""
    varied = {key: list(values) for key, values in grid.items()}
    signals = {word: {**entry, **{key: values for key, values in varied.items()
                                  if entry.get('record') is not None and key in entry}}
               for word, entry in (params.get('signals') or {}).items()}
    return {**params, **varied, 'signals': signals}


