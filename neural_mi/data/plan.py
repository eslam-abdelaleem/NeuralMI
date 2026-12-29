# neural_mi/data/plan.py
"""One row plan per quantity: every stream a quantity reads, on one grid.

A quantity's rows are the windows its processors cut from the streams it
reads: where the grid starts and ends, its one window and step, the windows
kept, the fits to the data and the offset each epoch moves them by. A
:class:`RowPlan` holds the streams with their settings resolved once, and
every task builds its rows from the whole plan. A term of a difference reads
some of the plan's streams (the conditioning term of conditional MI reads W
and Y) and only selects them (:class:`Roles`). Its rows, the windows kept, the
fits (each stream's category count, bursty exclusion and spike slot width) and
the shifts are those of every other term, because they come from the same
streams.

Two routes cut the rows. Streams on a regular clock (continuous or
categorical, with a ``sample_rate``, regular time stamps or neither) that
start together and step together are windowed by sample number, each in its
own samples, and every full window is a row. Any other plan (a spike stream,
an irregular clock, clocks that start apart, streams whose whole-sample steps
differ in time, a stream with an interpolation, labels read at their time
stamps or with a window shorter than one of their periods) puts every stream
on one grid in time, which starts at the latest start among the streams and
ends at the earliest end, and keeps a window only where every stream is valid. ``drop_empty_windows``, on by
default, makes a silent spike window invalid, so the rows are then the windows
where every spike stream fired.

Under ``Training(use_random_window_offset=True)`` the rows stay the same rows and their
content moves: each epoch draws one offset within one step, and every stream's
windows start that much later. The grid leaves one step at its end for it. On
the grid in time, a row whose moved window fails a stream's rule (a silent
spike window, a continuous window across a gap) keeps its unmoved windows in
every stream for that epoch. Evaluation reads the unmoved rows.

Besides the plan, the module holds two blocks. The first reads the signals of a call and turns each into a
stream (:func:`read_signal`, :func:`check_record`, :func:`signal_entry`, :func:`check_clocks`,
:func:`resolve_stream` and :func:`resolve_streams`, with the refusals :func:`refuse_no_data`,
:func:`refuse_step_without_window`, :func:`window_without_signal` and :func:`record_without_window`). The second says
which windows a plan dropped and why (:func:`drop_message`, :func:`drop_details`, :func:`drop_note` and
:func:`report_dropped`). It also warns about filled values, labels off their clock, spikes at the start of a window, an
irregular first interval and the settings of a record that the call does not read. A grid over such a setting is refused
(:func:`refuse_unread_grid_keys`).
"""
import hashlib
import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from neural_mi.config import SIGNALS
from neural_mi.defaults import PROCESSOR_SETTINGS, default_of
from neural_mi.devices import storage_device
from neural_mi.exceptions import DataShapeError, InsufficientDataError

from neural_mi.places import check_value, class_place, describe, is_list, listed_as, name_error, read_as, wrong_value
from neural_mi.data.arrays import (as_array, float_tensor, placed, plain_numbers, refuse_uneven_parts,
                                   refuse_values_that_are_no_numbers, signal_array, uneven_shapes, with_window_axis)
from neural_mi.data.dataset import RowsDataset
from neural_mi.data.grid import (EARLIER_UP_TO, ONE_MISSING, ROUNDING, WHOLE_TOLERANCE, WindowManager, as_rows_too,
                                 common_period, first_sample_from, nearest_index, offsets_inside, one_grid,
                                 refuse_mixed_streams, rows_line_up, sample_clock, samples_in, shorter_than_a_period,
                                 stream_period, stretch_of_samples, time_text, time_tolerance, whole_number)
from neural_mi.data.processors import PROCESSORS, create_single_dataset, regular_clock
from neural_mi.data.processors.categorical import (ENCODINGS, FAR_AFTER_SLOT, FAR_BEFORE_SLOT, READINGS,
                                                   warn_if_encoding_is_wide)
from neural_mi.data.processors.continuous import (AROUND, KINDS, ContinuousWindowDataset, SINC_HALF_WIDTH,
                                                  check_interpolation, interpolation_reach)
from neural_mi.data.processors.spikes import SpikeTrains, is_sorted, sorted_trains, spike_population_extent
from neural_mi.data.rows import PAIR, RowGeometry, Roles, pack
from neural_mi.data.shifters import (BundleShifter, GridShifter, RoleShifter, RowPhaseShifter, attach,
                                     prep_shift_side, stream_spec)
from neural_mi.messages import as_written, logger, signal_name, streams_of_each_signal, user_stacklevel


@dataclass(frozen=True)
class Stream:
    """One stream of a plan: its data, its time stamps and its processor with every setting resolved.

    A stream without a processor holds rows already built, ``(N, C, W)`` or ``(N, C)``. ``clock`` is set for a
    stream of samples cut from a longer one on the grid in time (:meth:`RowPlan.cut`). It holds the period of the
    longer stream and the time of each sample on the clock fitted to its stretch in the longer stream
    (:func:`neural_mi.data.grid.nearest_samples`). The cut reads its samples on that clock, so a window of the cut
    holds the samples that the same window of the longer stream holds. A categorical stream that is read at its time
    stamps has no fitted clock, so its ``clock`` holds the period and ``None``. ``width`` is set for a spike or
    categorical stream cut from a longer one. It holds what fixes the width of a row of the longer stream (the
    ``width()`` of its reader), so that a row of the cut is as wide as a row of the longer stream. ``lag`` is how
    much later the windows of the stream start than the windows of the first stream, in the unit of the window. A
    lag of a call gives it to every stream but X. On rows built already it counts rows. ``written`` names the
    settings that the caller wrote in the record of the signal, so that a warning about a setting that the call does
    not read asks whether the caller wrote it. ``name`` is the name of the stream in its plan (:class:`RowPlan`), so
    that a message of its reader names the signal (:attr:`signal`).
    """
    data: Any
    time: Any = None
    processor: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    clock: Optional[Tuple[float, np.ndarray]] = None
    width: Optional[Dict[str, Any]] = None
    lag: float = 0.0
    written: frozenset = frozenset()
    name: Optional[str] = None

    @property
    def signal(self) -> str:
        """The signal of the stream in a message, as in "the signal `x`" (:func:`neural_mi.messages.signal_name`), or
        "the signal" for a stream that is in no plan."""
        return "the signal" if self.name is None else f"the signal {signal_name(self.name)}"


def select_channels(stream: Stream, indices) -> Stream:
    """The stream with only the channels at ``indices``: the spike times of those neurons, the columns of a
    raw series, or those channels of rows built already. Its clock, processor and settings stay."""
    data = stream.data
    if isinstance(data, list):
        selected = [data[k] for k in indices]
    else:
        selected = data[:, list(indices), ...]
    return replace(stream, data=selected)


# The choices of the settings of a record that a registry of the data layer holds. The entries of the settings are
# in neural_mi.defaults.PROCESSOR_SETTINGS.
RECORD_CHOICES = {'interpolation_method': (None, *KINDS), 'encoding_method': ENCODINGS, 'reading_method': READINGS}

def check_window(window: Dict[str, Any], place=lambda key: f"{key}=...", takes_lists: bool = True) -> None:
    """Refuse a value of the window of a call that its entry does not take (``places.check_value``). With
    ``takes_lists`` a value of the window may be a list of values, each of which is checked. A list of steps can hold
    None, the step of one window. A list of windows cannot. ``place`` writes a key of the window in a message."""
    for key, value in (window or {}).items():
        listed = takes_lists and is_list(value)
        for one in list(value) if listed else [value]:
            if one is None and listed and key == 'window_size':
                raise TypeError(wrong_value(place(key), one, describe(PROCESSOR_SETTINGS['continuous'][key])))
            if one is not None:
                check_value(place(key), PROCESSOR_SETTINGS['continuous'][key], one)


def check_record_settings(record, where: str) -> None:
    """Refuse a setting of a record of a signal that its entry does not take (``places.check_value``). ``where``
    names the record as the call wrote it, as in "nmi.Spikes() of `x`"."""
    entries = PROCESSOR_SETTINGS[record.kind]
    for name, value in record.settings().items():
        check_value(where.replace('()', f"({name}=...)", 1), entries[name], value, RECORD_CHOICES.get(name))


def resolve_stream(data, time=None, processor=None, params=None, name=None) -> Stream:
    """A stream with every setting its processor takes, from ``params`` or the schema's default.

    A setting that the processor does not take is refused with the message of the record of its kind. The values of
    the settings were checked where the call first read them (:func:`check_record_settings`, :func:`check_window` and
    ``validation.check_values``). The data of the stream have a form that numpy reads
    (:func:`neural_mi.data.arrays.plain_numbers`). ``name`` is the name of the stream in its plan.
    """
    data = plain_numbers(data)
    if processor is None:
        return Stream(data, time, None, dict(params or {}), name=name)
    record = PROCESSORS[processor]
    unknown = sorted(set(params or {}) - set(record.settings))
    if unknown:
        raise name_error(class_place(SIGNALS[processor].__name__), unknown[0])
    # A count given as a float with a whole value is read as the whole number (places.read_as).
    entries = PROCESSOR_SETTINGS.get(processor, {})
    settings = {key: read_as(entries.get(key), value) for key, value in record.resolve(params).items()}
    stream = Stream(data, time, processor, settings, written=frozenset(params or {}), name=name)
    if processor == 'continuous':
        check_interpolation(settings['interpolation_method'], settings['gap_factor'], stream.signal)
    return stream


def _ragged(data) -> bool:
    """Whether ``data`` is a list of arrays of different lengths, as spike times are. A text has a length as well, but
    it is one value of a list."""
    return (isinstance(data, (list, tuple)) and len(data) > 1
            and all(hasattr(a, '__len__') and not isinstance(a, (str, bytes)) for a in data)
            and len({len(a) for a in data}) > 1)


def clock_of(record) -> Optional[np.ndarray]:
    """The time stamps of a record as numbers, or None without them. A column of shape (samples, 1) gives one time
    for each sample, as a vector does. Time stamps that are no real numbers raise a ``TypeError``."""
    timestamps = getattr(record, 'timestamps', None)
    if timestamps is None:
        return None
    refuse_values_that_are_no_numbers('`timestamps`', timestamps, text=True)
    clock = as_array(timestamps, float)
    return clock[:, 0] if clock.ndim == 2 and clock.shape[1] == 1 else clock


def check_record(record, where: str) -> None:
    """Refuse a record whose data, clock or step a call cannot read, with the reason. ``where`` names the record as
    the call wrote it, as in "nmi.Continuous() of `x`". The other settings are checked where the call resolves them
    (:func:`resolve_stream`)."""
    data = plain_numbers(record.data) if record.kind == 'spike' else signal_array(record.data)
    if data is None:
        raise ValueError(f"{where} holds no data.")
    check_record_settings(record, where)
    if record.kind == 'spike':
        if not isinstance(data, (list, tuple)) or not data or not all(np.ndim(train) == 1 for train in data):
            raise DataShapeError(f"The data of {where} must be a list with one 1-D array of spike times for each "
                                 f"neuron.")
        refuse_values_that_are_no_numbers(where, data, spike_times=True)
        _check_channel_names(record, len(data), where)
        return
    if _ragged(data):
        raise DataShapeError(f"The data of {where} is a {type(data).__name__} of arrays of different lengths, so it "
                             f"has no samples. A list with one array of spike times for each neuron is read by "
                             f"nmi.Spikes(...).")
    uneven = uneven_shapes(data)
    if uneven or np.ndim(data) != 2:
        got = (f"It is a {type(data).__name__} of parts with different shapes, such as {uneven[0]} and {uneven[1]}."
               if uneven else f"It has the shape {tuple(np.shape(data))}.")
        raise DataShapeError(f"The data of {where} must be an array of shape (samples, channels), or of shape "
                             f"(samples,) for one channel. {got}")
    refuse_no_data(where, data)
    _check_channel_names(record, data.shape[1], where)
    try:
        clock = clock_of(record)
    except (TypeError, ValueError):
        raise ValueError(wrong_value(where.replace('()', '(timestamps=...)', 1), record.timestamps,
                                     "an array of one time for each sample, as a real number")) from None
    if clock is None:
        return
    n_samples = len(data)
    if clock.ndim != 1:
        raise DataShapeError(f"The time stamps of {where} must give one time for each sample. They have the shape "
                             f"{clock.shape}.")
    if len(clock) != n_samples:
        raise DataShapeError(f"{where} has {n_samples} samples and {len(clock)} time stamps. Each sample needs one "
                             f"time stamp.")
    if not np.all(np.isfinite(clock)):
        raise ValueError(f"The time stamps of {where} hold a value that is not a finite number.")
    if n_samples > 1:
        _check_order(record, clock, where)
        check_rate(record, where)


# A sample rate beside time stamps describes their clock when its period differs from the period of the time stamps by
# at most this share of the period of the time stamps (check_rate).
RATE_TOLERANCE = 0.01


def check_rate(record, where: str, rate: Optional[float] = None) -> None:
    """Refuse a sample rate that conflicts with the time stamps of a record that is read on a clock. Such a record takes
    its period from its rate (:func:`neural_mi.data.grid.sample_clock`), so the rate and the time stamps describe one
    clock in two ways. The call stops when the period of the rate and the period that the time stamps give differ by
    more than a hundredth of the period of the time stamps. ``rate`` is a value of a grid over ``sample_rate``, or
    None for the rate of the record. Labels that are read at their time stamps lie on no clock. Their rate gives the
    length of a slot, so the check leaves them out."""
    rate = getattr(record, 'sample_rate', None) if rate is None else rate
    if not rate or record.kind == 'spike' or getattr(record, 'reading_method', None) == 'timestamps':
        return
    clock = clock_of(record)
    if clock is None or len(clock) < 2:
        return
    measured = sample_clock(len(clock), clock)[1]
    differ = abs(1.0 / rate - measured) / measured
    if differ > RATE_TOLERANCE:
        raise ValueError(
            f"{where} gives its period twice: {1.0 / rate:g} by sample_rate={rate:g} and {measured:g} by its "
            f"time stamps. The two periods differ by {differ:.1%} of the period of the time stamps. They may differ "
            f"by {RATE_TOLERANCE:.0%} at most. Pass the time stamps alone, or a sample_rate that agrees with them.")


def _check_channel_names(record, n_channels: int, where: str) -> None:
    """Refuse channel names that do not give one name for each channel of the record. A string is one name rather
    than a list of names."""
    names = record.channel_names
    if names is None:
        return
    if isinstance(names, (str, bytes)) or not isinstance(names, (list, tuple, np.ndarray)) or len(names) != n_channels:
        raise ValueError(wrong_value(where.replace('()', '(channel_names=...)', 1), names,
                                     f"a list of {n_channels} name{'' if n_channels == 1 else 's'}, one for each "
                                     f"channel"))


def _check_order(record, clock: np.ndarray, where: str) -> None:
    """Refuse time stamps that go back. Labels that are read at their time stamps (``reading_method='timestamps'``)
    can share a time stamp. Their period (:func:`neural_mi.data.grid.sample_clock`) must then stay above 0, because
    a window has one slot for each period. Every other record is read on a clock, which has one sample at each time,
    so its time stamps must increase."""
    steps = np.diff(clock)
    at_stamps = record.kind == 'categorical' and getattr(record, 'reading_method', None) == 'timestamps'
    if at_stamps:
        if np.any(steps < 0):
            raise ValueError(f"The time stamps of {where} must not decrease from one label to the next.")
        if sample_clock(len(clock), clock, record.sample_rate)[1] <= 0:
            raise ValueError(
                f"The period of the labels of {where} is 0, because more than half of the intervals between their "
                f"time stamps are 0. The period of a signal is measured from the median interval of its time stamps. "
                f"A window has one slot for each period, so the labels need a period above 0.")
        return
    if np.all(steps > 0):
        return
    if record.kind == 'categorical' and np.all(steps >= 0):
        raise ValueError(
            f"{int(np.sum(steps == 0))} of the {len(clock)} labels of {where} have the time stamp of the label before "
            f"them. nmi.Categorical(..., reading_method='clock') reads the labels on a clock and holds one sample "
            f"at each time. nmi.Categorical(..., reading_method='timestamps') reads each label at its time stamp, "
            f"so several labels can share one.")
    raise ValueError(f"The time stamps of {where} must increase from each sample to the next.")


def read_signal(name: str, signal):
    """A signal of a call as the library reads it. A record of a signal stays as it is. Every other signal becomes an
    array or a tensor (:func:`neural_mi.data.arrays.signal_array`). A signal that forms no array with an axis and one
    without a value are refused with the reason. A record checks its own data (:func:`check_record`). ``name`` is the
    name of its stream."""
    if isinstance(signal, tuple(SIGNALS.values())):
        return signal
    data, named = signal_array(signal), signal_name(name)
    if isinstance(data, (np.ndarray, torch.Tensor)):
        if data.ndim == 0:
            raise DataShapeError(f"{named} is a 0-D array, so it has no rows. A signal has the shape (n_samples, "
                                 f"n_channels).")
        refuse_no_data(named, data)
        return data
    if not isinstance(data, (list, tuple)):
        given = f"the string {data!r}" if isinstance(data, str) else f"of the type {type(data).__name__}"
        raise TypeError(f"{named} must be array-like (a numpy array, a torch.Tensor, a list, a tuple or a table of "
                        f"pandas) or a record of a signal, such as nmi.Continuous(data). It is {given}.")
    if _ragged(data):
        raise DataShapeError(f"{named} is a {type(data).__name__} of {len(data)} arrays with different lengths, so it "
                             f"has no rows. If each array contains the spike times of one neuron, pass "
                             f"nmi.Spikes({named.strip('`')}, bin_size=...).")
    refuse_uneven_parts(name, data)
    refuse_no_data(named, data)
    return data


def signal_entry(signal, window: Dict[str, Any], where: Optional[str] = None) -> Optional[tuple]:
    """The stream that a signal of a call describes, as ``(data, clock, processor, settings)``.

    A record of a signal (``nmi.Continuous``, ``nmi.Spikes``, ``nmi.Categorical``) gives its data, its clock, its
    kind and its settings, and the window ``window`` joins its settings. A plain array of two axes that the window cuts
    is a continuous signal without a clock (:func:`read_signal` gives every other form as an array and one channel as
    a column). The data of a stream are therefore an array, a tensor or a list of spike trains. None for a signal
    whose rows the call takes as given.

    A record is checked first (:func:`check_record`). ``where`` names it in a message.
    """
    if isinstance(signal, tuple(SIGNALS.values())):
        where = where or f"nmi.{type(signal).__name__}()"
        check_record(signal, where)
        clock = getattr(signal, 'timestamps', None)
        if signal.kind == 'spike':
            # numpy subtracts no bools, so an array of bools becomes an array of floats, as a list of times does.
            data = [train if isinstance(train, np.ndarray) and train.dtype != bool else np.asarray(train, dtype=float)
                    for train in plain_numbers(signal.data)]
        else:
            data = signal_array(signal.data)
            if signal.kind == 'categorical':
                # numpy reads the labels.
                data = as_array(data)
            clock = clock_of(signal)
        return (data, clock, signal.kind, {**signal.settings(), **window})
    if 'window_size' in window and signal.ndim == 2:
        return (signal, None, 'continuous', dict(window))
    return None


def _has_clock(clock, kind: str, settings: Optional[Dict[str, Any]]) -> bool:
    """Whether a signal has a clock: spike times, time stamps or a sample rate."""
    return kind == 'spike' or clock is not None or (settings or {}).get('sample_rate') is not None


def clock_for(kind: str) -> str:
    """The sentence that says how a signal of ``kind`` without a clock gets one."""
    return f"Give it time stamps or a sample_rate, as in nmi.{SIGNALS[kind].__name__}(data, sample_rate=...)."


def check_clocks(entries, label, over_time: bool = False, lagged: bool = False) -> None:
    """Compare the clocks of the signals of a call. A clock puts a signal in time, and a signal without one counts
    its samples, so the two cannot share a grid in time. A function over time puts every signal on one such grid,
    so it refuses the pair. A function that cuts windows warns, because its windows may then cover different
    times. ``entries`` are the streams that the signals describe (:func:`signal_entry`), and ``label`` names a
    signal in a message. ``lagged`` says that the call has a lag, which counts samples as the window does."""
    clocked = [name for name, (_, clock, kind, settings) in entries.items() if _has_clock(clock, kind, settings)]
    plain = [name for name, (_, _, kind, _) in entries.items() if kind is not None and name not in clocked]
    if not clocked or not plain:
        return
    fix = clock_for(entries[plain[0]][2])
    if over_time:
        raise ValueError(f"A function over time puts every signal on one grid in time. The signal "
                         f"{label(clocked[0])} has a clock. The signal {label(plain[0])} has none, so its samples "
                         f"have no time on that grid. {fix}")
    lag = " Its lag counts samples as well." if lagged else ""
    warnings.warn(f"The signal {label(clocked[0])} has a clock. The signal {label(plain[0])} has none, so its window "
                  f"counts samples.{lag} The windows of the two signals may then cover different times, so their "
                  f"alignment can be meaningless. {fix}", UserWarning, stacklevel=user_stacklevel())


def refuse_step_without_window(window: Dict[str, Any]) -> None:
    """Refuse a step of the window in a call without window_size. ``window`` maps each setting of the window that the
    call gives to its value."""
    moved = [key for key in ('step_size', 'step_fraction') if key in window]
    if moved and 'window_size' not in window:
        raise ValueError(f"The call gives {listed_as(moved)} without window_size. {listed_as(moved)} "
                         f"{'moves' if len(moved) == 1 else 'move'} the window that window_size sets, so pass "
                         f"window_size=... with {'it' if len(moved) == 1 else 'them'}.")


def window_without_signal(window: Dict[str, Any]) -> ValueError:
    """The refusal of a window in a call whose signals are all given as rows that are built already. ``window`` maps
    each setting of the window that the call gives to its value."""
    return ValueError(f"{listed_as(list(window))} {'sets' if len(window) == 1 else 'set'} the window that cuts the "
                      f"rows of a raw signal. Every signal of this call holds rows that are built already, so the "
                      f"window has no signal to cut.")


def record_without_window(signals: Dict[str, Any], function: str) -> ValueError:
    """The refusal of a record whose rows the window of the call cuts, in a call without window_size. ``signals`` are
    the signals of the call by name and ``function`` is the function that takes the window. A window cuts no rows that
    are built already, so beside such rows the record needs rows of its own."""
    records = [name for name, signal in signals.items() if isinstance(signal, tuple(SIGNALS.values()))]
    built = [name for name, signal in signals.items() if getattr(signal, 'ndim', 0) > 2]
    text = (f"The rows of the signal {signal_name(records[0])}, {signals[records[0]]!r}, are cut by the window of the "
            f"call, and the call has no window_size. ")
    if not built:
        return ValueError(f"{text}Pass window_size=... to {function}.")
    whose = listed_as([signal_name(name) for name in built])
    fix = as_rows_too(built, records)
    return ValueError(f"{text}A window cannot cut the rows of {whose}, because they are built already. "
                      f"{fix[0].upper()}{fix[1:]}")


def refuse_no_data(named: str, data) -> None:
    """Refuse a signal without a value. ``named`` is the signal as the message writes it."""
    if (data.numel() if isinstance(data, torch.Tensor) else np.size(data) if isinstance(data, np.ndarray)
            else len(data)) == 0:
        raise InsufficientDataError(f"{named} holds no data.")


def resolve_streams(entries) -> 'OrderedDict[str, Stream]':
    """Every stream of a call with every setting of its processor, resolved once.

    ``entries`` maps the name of each stream to its data, its clock, its processor and the settings that the
    caller gave, X first. The log names the neurons whose spike times are not in the order of time.
    """
    streams = OrderedDict((name, resolve_stream(*entry, name)) for name, entry in OrderedDict(entries).items())
    for name, stream in streams.items():
        if stream.processor == 'spike' and stream.data is not None:
            mixed = [str(i) for i, train in enumerate(stream.data) if not is_sorted(np.asarray(train))]
            if mixed:
                logger.info(f"The spike times of {'neuron' if len(mixed) == 1 else 'neurons'} {listed_as(mixed)} of "
                            f"{signal_name(name)} are not sorted. The library sorts them.")
    return streams


class RowPlan:
    """The rows of one quantity: every stream it reads, on one grid.

    Parameters
    ----------
    streams : mapping of str to Stream
        The streams in order, X first. The grid's window and step are those
        that the streams name (:func:`neural_mi.data.grid.one_grid`).
    shift : bool, optional
        Whether the rows move each epoch. The grid then leaves one step at its
        end.
    times : array-like or ChosenTimes, optional
        The rows' start times, given instead of derived: a chunk of a larger
        plan (:meth:`cut`) keeps its parent's rows, and a pair of channels reads
        rows of the plan of its call (:meth:`with_streams`).
    periods : mapping of str to float, optional
        Each stream's seconds per sample, given instead of read from the
        stream: a chunk of a plan whose rows are cut by sample number is cut
        the same way, with its parent's periods.
    row_geometry : RowGeometry, optional
        How rows built already lie in time, when they were built in time order
        (:func:`neural_mi.data.offsets.spec_geometry`). :meth:`geometry` returns it.
    phases : int, optional
        For rows built already at every step of their series: a term keeps one
        row in every ``phases``, from a phase drawn each epoch
        (:class:`~neural_mi.data.shifters.RowPhaseShifter`). One keeps every row.
    kinds : mapping, optional
        The kind of the rows of each stream, or of each signal in a stream that several signals share. It decides how
        the encoder scales the stream (:func:`neural_mi.data.processors.stream_scaling`). A task
        reads it instead of the kinds that the call decided for its raw streams.
    signals : mapping of str to tuple of str, optional
        The signals whose values each stream contains, for rows that are built from several series by time offsets.
        A message of an estimator and a saved network name the signals of the call by it.
    keep_every_window : bool, optional
        Keep every window of the grid, also a window that a stream has no valid
        data in, so that the rows stay one step apart. A continuous stream marks
        such a window as missing (``rows()['missing']``). The quantities defined by
        time offsets read such a grid (:func:`neural_mi.data.offsets.grid_rows`).
    in_single_precision : bool, optional
        The windows that the plan cuts from a continuous stream are floats of 32 bits, the type of the rows of a
        call. ``False`` gives them the type of floats that keeps every value of the caller
        (:func:`neural_mi.data.arrays.float_type_of`). The grid of a quantity defined by time offsets is built so,
        because ``Preprocessing`` and the check of the signals read its series before the rows of the quantity
        are built.
    over_time : bool, optional
        The plan is the grid of a quantity defined by time offsets. Its window is the shortest time step of the
        signals. The caller wrote no window, so the plan gives no warning about the size of the window in samples
        (:func:`_say_samples`).
    """

    def __init__(self, streams, *, shift: bool = False, times=None, identity=None, periods=None,
                 row_geometry=None, phases: int = 1, kinds=None, signals=None, keep_every_window: bool = False,
                 in_single_precision: bool = True, over_time: bool = False):
        self.streams = OrderedDict((name, replace(s, name=name)) for name, s in OrderedDict(streams).items())
        self.shift = bool(shift)
        self.keep_every_window = bool(keep_every_window)
        self.in_single_precision = bool(in_single_precision)
        self.over_time = bool(over_time)
        self._times = times if times is None or isinstance(times, ChosenTimes) else np.asarray(times, dtype=float)
        self._periods = None if periods is None else dict(periods)
        self._identity = identity
        self.row_geometry = row_geometry
        self.phases = int(phases or 1)
        self.kinds = None if kinds is None else dict(kinds)
        self.signals = None if signals is None else dict(signals)
        self._retention = None
        self._drop = None
        self._filled = []
        self._widths = None
        self._rows = None
        windowed = OrderedDict((name, s.params) for name, s in self.streams.items() if s.processor is not None)
        refuse_mixed_streams(set(self.streams) - set(windowed), list(windowed))
        self.window = self.step = None
        if windowed:
            self.window, self.step = one_grid(windowed)
            if self.window is None:
                raise ValueError("The signals of this call have no window. Pass window_size=... to the "
                                 "function.")
        # A plan moves its rows only where an offset other than 0 keeps every stream paired (offsets). Otherwise it
        # keeps no step at its end for a shift.
        self.asked_to_shift = self.shift
        self.shift = self.shift and self.window is not None and self.offsets() != [0.0]

    def geometry(self):
        """How the rows lie in time (:mod:`neural_mi.data.rows`) as the plan cuts them, or ``None`` when that is not
        known. On the unfold route the step is the whole number of samples that the windows step by. On the grid in
        time the step stays a duration. The span of a row is the longest stretch that a stream reads in a window:
        its whole samples, and the reach of an interpolation beyond them (:meth:`reach`). A window of spike times and
        a window of labels read at their time stamps span the window itself."""
        if self.row_geometry is not None or self.window is None:
            return self.row_geometry
        step = float(self.step)
        if self.route == 'unfold':
            period = self._period(next(iter(self.streams)))
            step = samples_in(self.step, period) * period
        spans = [float(self.window) + self.reach()] + [
            samples_in(self.window, period) * period for period in
            (_sample_period(s, self._periods, name) for name, s in self.streams.items()) if period]
        return RowGeometry(step, max(spans))

    def offsets(self, interpolated=()) -> Optional[list]:
        """The offsets that the rows of this plan move by at an epoch, in the unit of the window, from 0, or None for
        any time inside one step.

        Each offset is a whole number of periods of every stream that a window reads by its samples: a continuous
        stream without an interpolation, a categorical stream on a clock and a plain array that a window cuts. The
        offsets are the whole multiples inside one step of the shortest such time
        (:func:`neural_mi.data.grid.common_period`), so every moved row keeps the pairing of its unmoved form. Spike
        times and a stream with an interpolation follow any time, so a plan without a stream read by its samples
        draws any time inside one step. These offsets do not depend on the order of the streams.

        Where no time inside one step but 0 is a whole number of every period, the only offset is 0, on both routes,
        because every other offset would move one stream against another. Such a plan does not move its rows. Rows
        one sample apart that are cut by sample number are such a plan. A stream with one sample for each step beside
        a faster stream gives another.

        ``interpolated`` names streams that count as read with an interpolation. The offsets are then those of the
        call that a message offers with an interpolation of these streams."""
        periods = [_sample_period(s, self._periods, name) for name, s in self.streams.items()
                   if _reads_samples(s) and name not in interpolated]
        periods = [period for period in periods if period]
        if not periods:
            return None
        unit = common_period(periods)
        return offsets_inside(unit, float(self.step)) if unit is not None else [0.0]

    def reach(self) -> float:
        """How far the windows of a grid in time read beyond the window, in the unit of the window. A window of n
        slots of a stream with an interpolation reads n periods and the reach of its kind
        (:func:`interpolation_reach`). On a grid that is faster than the stream a window of one slot reads more
        than the window, a period and the reach. The plan returns the longest such excess, or 0. A plan cut by
        sample number reads every value at a sample and reaches nowhere."""
        if self.window is None or self.route != 'grid':
            return 0.0
        reach = 0.0
        for name, s in self.streams.items():
            method = s.params.get('interpolation_method') if s.processor == 'continuous' else None
            if isinstance(method, str):
                period = _sample_period(s, self._periods, name)
                read = samples_in(self.window, period) * period + interpolation_reach(method, period)
                reach = max(reach, read - float(self.window))
        return reach

    # ------------------------------------------------------------------
    # What the plan is
    # ------------------------------------------------------------------

    @property
    def route(self) -> str:
        """``'rows'`` for rows built already, ``'unfold'`` for streams on a regular clock that start
        together and step together, ``'grid'`` for everything else. A stream with an interpolation, labels
        read at their time stamps and labels with a window shorter than one of their periods need the grid in
        time, so a plan with one of them takes it on a regular clock as well. A chunk keeps the route of the
        plan it was cut from, which its ``periods`` or its ``times`` record."""
        kinds = {s.processor for s in self.streams.values()}
        if kinds == {None}:
            return 'rows'
        if self._periods is not None:
            return 'unfold'
        if any(s.processor == 'continuous' and s.params.get('interpolation_method') is not None
               for s in self.streams.values()):
            # An interpolation reads each value at the time of its slot. Only the grid in time reads a slot
            # between two samples, so a stream with one never takes the unfold route.
            return 'grid'
        if any(s.processor == 'categorical' and s.params.get('reading_method') == 'timestamps'
               for s in self.streams.values()):
            # Labels that are read at their time stamps go to the windows that they are stamped in. Only the grid
            # in time reads them so, so such a stream never takes the unfold route.
            return 'grid'
        if self._times is not None or not all(regular_clock(kind) for kind in kinds):
            return 'grid'
        periods, starts, steps, lengths = [], [], [], []
        for s in self.streams.values():
            period = stream_period(s.params, s.time)
            if period is None:
                return 'grid'
            if s.processor == 'categorical' and self.window is not None \
                    and shorter_than_a_period(self.window, period):
                # A window that is shorter than one period of its labels holds a label only near its start
                # (grid.slotted_samples, with the hundredth of a period of samples_in). Only the grid in time reads
                # that rule, so such a stream never takes the unfold route.
                return 'grid'
            periods.append(period)
            starts.append(_first_time(s))
            steps.append(samples_in(self.step, period) * period)
            lengths.append(len(s.data) * period)
        if any(nearest_index(starts[0], start, period) for start, period in zip(starts, periods)):
            # The first sample of a stream must be the sample that a start at the first sample of the first stream
            # reads: the nearest, and the earlier one at a tie (grid.nearest_index). Otherwise the grid in time pairs
            # other samples, so such a stream is read there.
            return 'grid'
        # Each stream steps by a whole number of its own samples. Streams whose steps differ in time
        # move apart row by row (0.5 s is 13 samples at 25 Hz and 50 at 100 Hz), so they are cut by
        # sample number only while they stay within half a sample over the whole plan, the tolerance
        # of their starts.
        apart = (max(steps) - min(steps)) * (min(lengths) / max(steps))
        return 'grid' if apart > 0.5 * max(periods) else 'unfold'

    def _period(self, name: str) -> float:
        """Seconds per sample of one stream on the unfold route: its parent's for a chunk."""
        if self._periods is not None:
            return self._periods[name]
        s = self.streams[name]
        return stream_period(s.params, s.time)

    def __len__(self) -> int:
        return len(self.rows()['times'])

    def identity(self) -> Dict[str, Any]:
        """Which rows a task reads, before any shift: their number (``count``), the ``origin`` and the ``step`` of the
        grid, the window of each stream (``spans``) and a digest of the start times of the rows (``kept``)."""
        if self._identity is not None:
            return dict(self._identity)
        rows = self.rows()
        times = rows['times']
        return {'count': len(times), 'origin': rows['origin'], 'step': self.step,
                'spans': dict(rows['spans']),
                'kept': hashlib.md5(np.round(np.asarray(times, dtype=float), 9).tobytes()).hexdigest()[:16]}

    # ------------------------------------------------------------------
    # The rows
    # ------------------------------------------------------------------

    def rows(self) -> Dict[str, Any]:
        """The rows at offset 0, built once per process: ``windows`` by stream name, ``times`` (each
        row's start), ``origin``, ``spans``, ``retention`` and, for a plan that shifts, ``shifter``. A plan
        that keeps every window of a grid in time also gives ``missing``, the rows of each stream without a
        sample of their own, and ``periods``, the period of each of these streams. A plan that drops the windows
        without a spike gives ``fired``, the rows in which each neuron fired (:class:`Fired`)."""
        if self._rows is None:
            self._rows = {'rows': self._rows_given, 'unfold': self._rows_unfold,
                          'grid': self._rows_grid}[self.route]()
            if self._retention is not None:
                # The windows that the rows come from. The plan does not cut them itself (record_drops, materialize)
                # or cuts only the first of them (first).
                self._rows.update(retention=self._retention, drop=self._drop)
        return self._rows

    def __getstate__(self):
        # A task builds the rows in its own process. Rows already built are
        # sent along only for a plan that holds them as its data.
        state = dict(self.__dict__)
        state['_rows'] = None
        return state

    def latest_start(self) -> float:
        """The latest start of the streams (:func:`_sample_times`), where the grid in time begins.

        A spike population without a spike starts at 0, or with the other streams when these start before 0."""
        starts = [_sample_times(s)[1][0] for s in self.streams.values()]
        own = [start for start in starts if start is not None]
        return max(own) if own else 0.0

    def unread(self, moves: bool = True) -> Optional[Dict[str, Any]]:
        """The samples of each stream that no window reads because the streams cover different stretches of time,
        because the spikes of a stream go on after its ``duration`` or because a spike lies at the end of its stream.
        The windows read the stretch that every stream covers, from the latest start to the earliest end
        (:func:`_sample_times`). A window of a plan with a lag can read beyond the stretch, so a sample that a window
        reaches is not counted. A window of a plan that shifts moves at each epoch. A call that trains no network has no
        epoch and passes ``moves=False``. The count takes every window at every offset, also a window that stays where
        it is at an offset because a stream has no sample there. A window reads the spikes before its end and does not
        reach beyond the end of its stream, so no window reads a spike at that end.

        Returns the stretch and, for each signal, ``(outside the stretch, at the end of the signal, after its
        duration, all samples, the word for its samples)`` under the name of its first stream. A sample of a signal
        that several streams read (:func:`streams_of_each_signal`) is counted when the windows of none of them reach
        it. A chunk of a plan, rows built already and streams that mix a clock with none give None. The engine reports
        the counts once for a call (:func:`say_unread_samples`)."""
        starts = self.rows().get('starts')
        if starts is None or self._times is not None or self._periods is not None:
            return None
        timed = [s.processor == 'spike' or s.time is not None or s.params.get('sample_rate') is not None
                 for s in self.streams.values()]
        if any(timed) and not all(timed):
            return None
        times = OrderedDict((name, _sample_times(s)) for name, s in self.streams.items())
        if any(not len(t[0]) for t in times.values()):
            return None
        start = max(t[1][0] for t in times.values())
        end = min(t[1][1] for t in times.values())
        # A window moves at an epoch by one of the offsets, or by any time up to one step when they are None.
        offsets = self.offsets() if self.shift and moves else [0.0]
        counts = OrderedDict()
        for name, reads in streams_of_each_signal(self.streams).items():
            at, (_, own_end), word, half = times[name]
            edge = float(time_tolerance(self.window, end))
            tolerance = half if half else edge
            lost = at[(at < start - edge) | (at >= end - tolerance)]
            early, late, latest = _read_by_a_window(self.streams[name], self.window, 2 * half, end)
            for read in reads:
                # The last start of a window, moved by an offset, that can read each sample.
                limit = np.minimum(lost + early, np.max(at) + latest)
                last = _last_before(starts + float(self.streams[read].lag), limit)
                last = last + (np.clip(limit - last, 0.0, self.step) if offsets is None else
                               _last_before(np.asarray(offsets), limit - last))
                # A window that moves by any time can start exactly at the limit, up to the rounding of the times.
                rounding = time_tolerance(0.0, lost)
                lost = lost[(lost - last < -early - rounding) | (lost - last >= late)]
            late, beyond_duration = lost[lost >= end - tolerance], 0
            duration = self.streams[name].params.get('duration') if word == 'spikes' else None
            if duration is not None and float(np.max(at)) > float(duration):
                beyond_duration = int(np.sum(late >= float(duration) - tolerance))
            at_end = len(late) - beyond_duration if word == 'spikes' and own_end <= end + tolerance else 0
            counts[name] = (len(lost) - at_end - beyond_duration, at_end, beyond_duration, len(at), word)
        return {'stretch': (float(start), float(end)), 'streams': counts}

    def _rows_given(self) -> Dict[str, Any]:
        windows = OrderedDict()
        for name, s in self.streams.items():
            data = s.data if isinstance(s.data, tuple) else with_window_axis(float_tensor(s.data))
            windows[name] = data
        n = rows_line_up({name: (w[0] if isinstance(w, tuple) else w).shape[0] for name, w in windows.items()})
        lags = OrderedDict((name, int(s.lag)) for name, s in self.streams.items())
        if any(lags.values()):
            # A lag of rows given pairs row i of the first stream with row i + lag of every other stream.
            _warn_lag_on_windows(self.streams, lags)
            low = max(0, -min(lags.values()))
            kept = max(0, min(n - low - lag for lag in lags.values()))
            if not kept:
                raise InsufficientDataError(_no_rows_at_lag(self.streams, lags, n))
            windows = OrderedDict((name, _take_rows(w, slice(low + lags[name], low + lags[name] + kept)))
                                  for name, w in windows.items())
            n = kept
        return {'windows': windows, 'times': np.arange(n, dtype=float), 'origin': None, 'spans': {},
                'retention': None, 'drop': None, 'filled': self._filled, 'widths': self._widths, 'shifter': None,
                'lags': OrderedDict((name, float(lag)) for name, lag in lags.items())}

    def _rows_unfold(self) -> Dict[str, Any]:
        specs, widths, offsets, notes = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
        # The windows start at samples of the first stream, from its first sample at or after the latest start of the
        # streams, as on the grid in time. The first row of a chunk starts at the first sample of each of its streams.
        first, whole = next(iter(self.streams)), self._periods is None
        begins = OrderedDict((name, _first_time(s)) for name, s in self.streams.items())
        origin = begins[first]
        if whole:
            stamps = _stamps(self.streams[first])
            origin = float(stamps[first_sample_from(stamps, max(begins.values()), self._period(first))])
        lag_samples = OrderedDict()
        for name, s in self.streams.items():
            period = self._period(name)
            raw, encoder, width = prep_shift_side(s.data, s.processor, s.params, s.width,
                                                  in_single_precision=self.in_single_precision)
            window, step = samples_in(self.window, period), samples_in(self.step, period)
            # The first window of a stream starts with the sample that its start reads. A lag moves this start.
            at_no_lag, offsets[name] = ((nearest_index(origin + lag, begins[name], period) for lag in (0.0, s.lag))
                                        if whole else (0, 0))
            lag_samples[name] = offsets[name] - at_no_lag
            if s.processor == 'categorical':
                widths[name] = width
                if s.params.get('encoding_method') == 'full_trajectory':
                    warn_if_encoding_is_wide(width['n_categories'], window, s.params['warn_encoding_width_above'],
                                             s.signal)
            specs[name] = stream_spec(raw, window, step, encoder, period)
        # One note for each signal. A signal that several streams read (messages.streams_of_each_signal) has the note
        # of the stream that the lag moves, because that note names the lag as well.
        for name, reads in streams_of_each_signal(self.streams).items():
            moved = next((stream for stream in reads if self.streams[stream].lag), name)
            notes[name] = _samples_note(self.streams[moved], self.window, self.step, specs[moved]['period'],
                                        step_samples=specs[moved]['step_size'],
                                        lag_samples=lag_samples[moved] if self.streams[moved].lag else None)
        # A chunk leaves these messages to the plan that it was cut from.
        if not self.over_time and whole:
            _say_samples(notes, self.streams)
        # Row i of a stream starts at its sample offset + i * step. A negative lag leaves the first rows without a
        # sample in a lagged stream, so every stream starts at the first row that all of them hold.
        low = max([0] + [math.ceil(-offsets[name] / spec['step_size']) for name, spec in specs.items()])
        firsts = OrderedDict((name, offsets[name] + low * spec['step_size']) for name, spec in specs.items())
        for name, spec in specs.items():
            held = len(spec['raw'])
            spec['raw'] = spec['raw'][firsts[name]:]
            if firsts[name] and len(spec['raw']) < spec['window_size']:
                lags = {n: st.lag for n, st in self.streams.items()}
                why = 'At this lag' if any(lags.values()) else 'Another signal starts later, so'
                raise InsufficientDataError(
                    f"The signals hold no window of {self.window:g} with a step of {self.step:g}{_at_lag(lags)}. {why} "
                    f"the windows of {signal_name(name)} start at its sample {firsts[name]}, counted from 0. The "
                    f"signal holds {held} {'sample' if held == 1 else 'samples'}.")
        shifter = BundleShifter(specs, shift=self.shift, offsets=self.offsets() if self.shift else None)
        reference = specs[first]
        step = reference['step_size'] * reference['period']
        n = shifter.n_windows
        times = origin + (low + np.arange(n)) * step
        return {'windows': shifter.windows_at(0), 'times': times,
                'origin': origin, 'spans': {name: spec['window_size'] * spec['period']
                                            for name, spec in specs.items()},
                'retention': (n, n, 1.0), 'shifter': shifter if self.shift else None, 'widths': widths,
                'firsts': firsts, 'starts': times,
                'lags': OrderedDict((name, _lag_read(self.streams[name].lag, spec['period'], lag_samples[name]))
                                    for name, spec in specs.items())}

    def _rows_grid(self) -> Dict[str, Any]:
        datasets = OrderedDict((name, create_single_dataset(s))
                               for name, s in self.streams.items())
        # Each stream reads its windows on a manager of its own, at the starts of the rows plus its lag.
        managers = OrderedDict((name, WindowManager(self.window, keep_every_window=self.keep_every_window,
                                                     in_single_precision=self.in_single_precision))
                               for name in datasets)
        lags = OrderedDict((name, float(s.lag)) for name, s in self.streams.items())
        starts = None
        if self._times is not None:
            times = np.asarray(self._times)
            origin = float(times[0]) if len(times) else None
        else:
            origin = latest = self.latest_start()
            # A spike population without a spike starts at 0, or with the other streams when these start before 0
            # (latest_start). Without a duration it ends there as well.
            extents = OrderedDict((name, [min(0.0, latest) if time is None else time
                                          for time in ds.get_temporal_extent()]) for name, ds in datasets.items())
            # The grid starts on a sample of the first stream that is read on a regular clock, at or after the
            # latest start. A categorical stream that is read at its time stamps is read on no clock.
            sampled = next((name for name, ds in datasets.items() if getattr(ds, 'clock', None) is not None), None)
            if sampled is not None:
                stamps = datasets[sampled].timestamps
                origin = float(stamps[first_sample_from(stamps, latest, datasets[sampled].period)])
            # The windows of the plan at lag 0 start at origin + i * step. A lag keeps them and leaves out the windows
            # that it pushes off the recording of a stream. In the time of the first stream, a stream with a lag
            # covers its extent less its lag.
            lower = float(max(e[0] - lags[name] for name, e in extents.items()))
            end = float(min(e[1] - lags[name] for name, e in extents.items()))
            shared = max(latest, lower)
            silent = next((name for name, (begin, finish) in extents.items() if begin >= finish), None)
            if silent is not None:
                raise InsufficientDataError(
                    f"The signal {signal_name(silent)} covers no stretch of time. A spike signal lasts from its first "
                    f"spike to its last one, unless nmi.Spikes(duration=...) gives its end.")
            if shared >= end:
                raise InsufficientDataError(
                    f"The signals share no stretch of time{_at_lag(lags)}. The latest of their starts is "
                    f"{time_text(shared, self.step)}. The earliest of their ends is {time_text(end, self.step)}."
                )
            if origin >= end:
                one = 'row' if self.keep_every_window else 'window'
                raise InsufficientDataError(
                    f"The signal {signal_name(sampled)} has no sample in the stretch of time that every signal covers"
                    f"{_at_lag(lags)}, from {time_text(shared, self.step)} to {time_text(end, self.step)}. The first "
                    f"{one} starts at a sample of this "
                    f"signal, so the call has no {one}."
                )
            # Every window starts within the bounds of each stream (window_starts of the processors), with one step
            # left at the end for the shifts.
            bounds = OrderedDict((name, ds.window_starts(self.window, extents[name])) for name, ds in datasets.items())
            starts_from = float(max(earliest - lags[name] for name, (earliest, _) in bounds.items()))
            starts_end = float(min(last - lags[name] for name, (_, last) in bounds.items()))
            # Each start is origin + i * step, rounded once. np.arange(origin, ..., step) adds a step that is
            # rounded at the origin, so its starts drift: by 4.2e-8 s per window of 0.006 s at 1.7e9 s.
            if not np.isfinite(starts_end):
                raise InsufficientDataError(_longer_than_a_stream(datasets, self.streams, self.window, self.step, lags))
            first = max(0, int(np.ceil((starts_from - origin) / self.step)))

            def windows_in(shift: bool) -> int:
                """How many windows the grid has, with one step left at its end for a ``shift``."""
                last = starts_end - (self.step if shift else 0.0)
                return max(0, int(np.ceil((last - origin) / self.step)) - first)

            times = origin + np.arange(first, first + windows_in(self.shift)) * self.step
            if not len(times):
                raise InsufficientDataError(
                    f"The signals hold no window of {self.window:g} with a step of {self.step:g}{_at_lag(lags)}. The "
                    f"earliest start of a window is {time_text(max(origin, lower), self.step)}. The stretch of time "
                    f"that every signal covers ends at {time_text(end, self.step)}. The time between them is shorter "
                    f"than one window"
                    + (" plus the step that the shift of the rows leaves at its end. "
                       "Training(use_random_window_offset=False) needs no such step." if self.shift else "."))
            starts = times
        attach(datasets, managers, times, lags)
        # The streams that are read on a clock. Labels that are read at their time stamps have a period and no clock.
        periods = {name: ds.period for name, ds in datasets.items() if getattr(ds, 'clock', None) is not None}
        read, samples = OrderedDict(), OrderedDict()
        for name, ds in datasets.items():
            # A lag moves the windows of a stream that is read by its samples by a number of them. The lag stays a time
            # where this number differs between the windows, for spike times and for a stream with an interpolation.
            samples[name] = (ds.samples_moved(times, lags[name]) if lags[name] and _reads_samples(self.streams[name])
                             else None)
            read[name] = lags[name] if samples[name] is None else _lag_read(lags[name], ds.period, samples[name])
        # A message describes each signal once. A signal that several streams read
        # (messages.streams_of_each_signal) has the note of the stream that the lag moves, because that note names
        # the lag as well. The note gives the largest distance of a window of these streams from its first sample.
        signals, notes = streams_of_each_signal(datasets), OrderedDict()
        for name, reads in signals.items():
            moved = next((stream for stream in reads if lags[stream]), name)
            if moved in periods:
                distance = max(getattr(datasets[stream], 'start_distance', None) or 0.0 for stream in reads)
                notes[name] = _samples_note(self.streams[moved], self.window, self.step, periods[moved],
                                            distance=distance, fit=common_period(periods.values()),
                                            lag_samples=samples[moved])
            elif self.streams[name].processor == 'spike' and self.streams[name].params.get('bin_size'):
                notes[name] = _bins_note(self.window, self.streams[name].params['bin_size'])
        # A plan of rows that were chosen before leaves these messages to the plan that chose them.
        if not self.over_time and self._times is None:
            _say_samples(notes, self.streams)
        # Where each neuron fired, for the pairs of channels. A signal that keeps its silent windows drops none.
        fired = OrderedDict((name, Fired.of(ds)) for name, ds in datasets.items()
                            if isinstance(ds, SpikeTrains) and ds.drop_empty_windows and not self.keep_every_window)
        retention, drop = None, None
        if self._times is None and not self.keep_every_window:
            valid = OrderedDict((name, ds.validate_window_coverage()) for name, ds in datasets.items())
            kept = np.logical_and.reduce(list(valid.values()))
            built, retained = int(kept.size), int(kept.sum())
            once = _each_window_once(signals, times, read, {name: kept for name in datasets}, self.step)
            retention = (built, retained, retained / built)
            # An interpolation can let rows move that stay without it, so the grid of a call with it can be shorter.
            drop = _drops(datasets, valid, kept, once, windows_with=lambda reads: windows_in(
                self.asked_to_shift and self.offsets(interpolated=reads) != [0.0]))
            if not kept.any():
                raise InsufficientDataError(f"No window is left. {drop_message(retention, drop)}")
            filled, off_clock = _filled_windows(datasets, once), _labels_off_clock(datasets, once)
            times = times[kept]
            fired = OrderedDict((name, each._replace(rows=each.rows[kept])) for name, each in fired.items())
            # Each processor keeps its own rows and reports what it keeps
            # (a continuous window mostly bridged across a gap, for one).
            for name, ds in datasets.items():
                managers[name].valid_windows = kept
                ds.remove_invalid_windows()
                managers[name].window_times, managers[name].n_windows = times + lags[name], len(times)
                managers[name].valid_windows = np.ones(len(times), dtype=bool)
            windows = OrderedDict((name, ds.data) for name, ds in datasets.items())
        else:
            # A plan of rows that were chosen before counts each of them. A plan that keeps every window counts the
            # windows of a stream that are not missing.
            counted = OrderedDict((name, np.ones(len(times), dtype=bool) if getattr(ds, 'missing', None) is None
                                   else ~ds.missing) for name, ds in datasets.items())
            once = _each_window_once(signals, times, read, counted, self.step)
            filled, off_clock = _filled_windows(datasets, once), _labels_off_clock(datasets, once)
            windows = OrderedDict((name, ds.data) for name, ds in datasets.items())
        # The spikes that each signal of spike times stores as its padding value, counted on the rows at
        # offset 0, before any shift moves them (warn_spikes_at_window_start), and the spikes that
        # max_spikes_per_window drops from the same rows (warn_spikes_beyond_the_cap). A window of a signal that
        # several streams read counts once (_each_window_once).
        once = _each_window_once(signals, times, read, {name: np.ones(len(times), dtype=bool) for name in datasets},
                                 self.step)
        at_start, capped = OrderedDict(), OrderedDict()
        for name, reads in signals.items():
            if hasattr(datasets[name], 'spikes_at_window_start'):
                counts = [datasets[stream].spikes_at_window_start(once[stream]) for stream in reads]
                at_start[name] = (sum(empty for empty, _ in counts), sum(stored for _, stored in counts))
            if hasattr(datasets[name], 'spikes_beyond_the_cap') and datasets[name].spikes_beyond_the_cap() is not None:
                counts = [datasets[stream].spikes_beyond_the_cap(once[stream]) for stream in reads]
                capped[name] = (sum(count[0] for count in counts), sum(count[1] for count in counts), *counts[0][2:])
        shifter = (GridShifter(datasets, managers, times, windows, self.step, lags, offsets=self.offsets())
                   if self.shift else None)
        # A grid that keeps every window marks the windows of a stream that have no sample of their own
        # (ContinuousWindowDataset.missing), with the period of that stream, the marks that reach outside the
        # recording, its holes, the interpolation that fills them and the windows that it reads between samples.
        missing = OrderedDict((name, ds.missing) for name, ds in datasets.items()
                              if getattr(ds, 'missing', None) is not None and ds.missing.any())
        created = OrderedDict((name, int(ds.created_values[~ds.missing].sum())) for name, ds in datasets.items()
                              if getattr(ds, 'created_values', None) is not None and ds.missing is not None
                              and ds.created_values[~ds.missing].any())
        marked = list(OrderedDict.fromkeys([*missing, *created]))
        # For a stream slower than the grid, the rows that 'linear' keeps, read as a call with it reads them.
        linear = OrderedDict()
        for name in missing:
            kept = getattr(datasets[name], 'linear_reading', lambda: None)()
            if kept is not None:
                linear[name] = kept
        # The period of each stream of samples and the clock that it is read on. A chunk of this plan reads its
        # samples with them (cut). A categorical stream that is read at its time stamps has no clock.
        clocks = OrderedDict((name, (ds.period, ds.clock)) for name, ds in datasets.items()
                             if hasattr(ds, 'timestamps'))
        # What fixes the width of a row of each spike and categorical stream. A chunk keeps it (cut).
        widths = OrderedDict((name, ds.width()) for name, ds in datasets.items() if hasattr(ds, 'width'))
        return {'windows': windows, 'times': times, 'origin': origin, 'clocks': clocks, 'widths': widths,
                'fired': fired, 'spans': {name: float(self.window) for name in datasets}, 'lags': read,
                'retention': retention, 'drop': drop, 'at_start': at_start, 'capped': capped, 'starts': starts,
                'shifter': shifter, 'filled': filled, 'off_clock': off_clock,
                'missing': missing, 'created': created,
                'fills': OrderedDict((name, (datasets[name].filled_values, datasets[name].created_values,
                                             _fill_settings(datasets[name]))) for name in created),
                'periods': OrderedDict((name, datasets[name].period) for name in marked),
                'outside': OrderedDict((name, datasets[name].outside & missing[name]) for name in missing),
                'between': OrderedDict((name, datasets[name].unowned & missing[name]) for name in missing),
                'linear': linear,
                'pauses': OrderedDict((name, (datasets[name].common_hole, datasets[name].longest_pause))
                                      for name in missing),
                'remedy': OrderedDict((name, datasets[name].remedy()) for name in missing
                                      if datasets[name].remedy() is not None),
                'gaps': OrderedDict((name, datasets[name].gap_factor) for name in marked),
                'methods': OrderedDict((name, datasets[name].interpolation_method) for name in marked)}

    # ------------------------------------------------------------------
    # What a task does with it
    # ------------------------------------------------------------------

    def build(self, roles: Roles = PAIR, dataset_device: Optional[str] = None, device=None):
        """The dataset a term trains on: its roles' rows at offset 0, with a shifter attached when the
        plan shifts. Rows built at every step keep one in every ``phases``, with the shifter that moves
        the phase. The dataset carries the rows' identity and retention. The rows lie on the device that
        :func:`neural_mi.devices.storage_device` gives for ``dataset_device`` and the compute device ``device``."""
        needed = [*roles.x, roles.y]
        if any(name not in self.streams for name in needed):
            raise ValueError(f"The rows of a training read the signals "
                             f"{listed_as([signal_name(name) for name in needed])}. This plan has the signals "
                             f"{listed_as([signal_name(name) for name in self.streams])}. create_dataset(x, y, ...) "
                             f"names its two signals `x` and `y`.")
        rows = self.rows()
        x, y = pack(rows['windows'], roles)
        shifter = None
        if self.phases > 1:
            shifter = RowPhaseShifter(x, y, self.phases)
            x, y = shifter.windows_at(0)
        elif rows['shifter'] is not None:
            shifter = RoleShifter(rows['shifter'], roles)
        stored = storage_device(device, dataset_device)
        return RowsDataset(placed(x, stored), placed(y, stored), shifter=shifter, identity=self.identity(),
                           retention=rows['retention'])

    def record_drops(self, retention, drops) -> None:
        """Record what the rows of this plan lost before the plan was built: ``retention``, the rows built and the rows
        kept, and ``drops``, the loss of each signal. The rows of a quantity over time lose them as they are built from
        their series (``data.offsets.offset_drops``)."""
        self._retention, self._drop = retention, drops
        self._filled = [d.filled for d in drops if d.filled is not None]

    def materialize(self) -> 'RowPlan':
        """The same rows, built once: a plan whose streams hold their rows at offset 0. A plan whose rows move at each
        epoch is returned as it is, because each training cuts its windows anew. So is a plan of rows built already."""
        if self.shift or self.route == 'rows':
            return self
        rows = self.rows()
        streams = OrderedDict(
            (name, Stream(window, None, None, {}))
            for name, window in rows['windows'].items())
        plan = RowPlan(streams, identity=self.identity(), row_geometry=self.geometry(), phases=self.phases,
                       kinds=self.kinds, signals=self.signals)
        plan._widths = rows.get('widths')
        return plan.with_windows_of(self)

    def with_windows_of(self, plan: 'RowPlan', retention: Optional[Tuple[int, int, float]] = None) -> 'RowPlan':
        """This plan with the record of the windows that ``plan`` built and dropped. A plan of the rows of ``plan``, of
        its first rows or of some of its channels reports these windows. ``retention`` is the record of a pair of
        channels that keeps fewer of them."""
        rows = plan.rows()
        self._retention, self._drop = retention or rows['retention'], rows.get('drop')
        return self

    def cut(self, rows) -> 'RowPlan':
        """The plan of the rows at indices ``rows``: a chunk of a rigorous ladder. Rows built already
        are taken as indexed. The rows of raw streams form one contiguous stretch, and the streams are
        cut to the stretch those rows and their shifts cover. The chunk is built by the route of this
        plan, so its rows are these rows. On the grid in time a stream of samples keeps the clock that
        this plan reads it on (:class:`Stream`), and a spike stream keeps every spike that its readers
        count in a window of the chunk (:func:`_cut_in_time`). A spike or categorical stream keeps the width
        of a row of this plan (``Stream.width``)."""
        rows = np.asarray(rows, dtype=int)
        if self.route == 'rows':
            windows = self.rows()['windows']
            plan = RowPlan(OrderedDict((name, Stream(_take_rows(windows[name], rows), None, None, s.params))
                                       for name, s in self.streams.items()),
                           row_geometry=self.row_geometry, phases=self.phases, kinds=self.kinds,
                           signals=self.signals)
            plan._filled = [filled.of(rows) for filled in self._filled]
            return plan
        lo, hi = int(rows[0]), int(rows[-1]) + 1
        times = self.rows()['times'][lo:hi]
        widths = self.rows().get('widths') or {}
        start, end = float(times[0]), float(times[-1]) + self.window + (self.step if self.shift else 0.0)
        if self.route == 'unfold':
            # Row i of a stream starts at its sample i * step. A stream needs the samples that its
            # rows and their shifts read. BundleShifter cuts every stream to the shortest one in
            # time, so no stream is left shorter in time than the longest need.
            periods = OrderedDict((name, self._period(name)) for name in self.streams)
            needs = OrderedDict()
            firsts = self.rows().get('firsts') or {}
            for name, period in periods.items():
                window, step = samples_in(self.window, period), samples_in(self.step, period)
                # A chunk starts at the sample of its first row, the lag of the stream included, so its streams
                # have no lag of their own.
                needs[name] = (firsts.get(name, 0) + lo * step,
                               (hi - lo - 1) * step + window + (step - 1 if self.shift else 0))
            longest = max(need * periods[name] for name, (_, need) in needs.items())
            streams = OrderedDict()
            for name, s in self.streams.items():
                a, need = needs[name]
                b = a + max(need, samples_in(longest, periods[name]))
                time = None if s.time is None else np.asarray(s.time)[a:b]
                streams[name] = Stream(_take_rows(s.data, slice(a, b)), time, s.processor, s.params,
                                       width=widths.get(name))
            return RowPlan(streams, shift=self.shift, periods=periods)
        clocks = self.rows().get('clocks') or {}
        streams = OrderedDict((name, replace(_cut_in_time(s, start + s.lag, end + s.lag, self.window,
                                                          clocks.get(name)), width=widths.get(name)))
                              for name, s in self.streams.items())
        return RowPlan(streams, shift=self.shift, times=times)

    def first(self, most: int) -> 'RowPlan':
        """The plan of the first rows of which a task reads ``most``, as ``equalize_rows=True`` cuts a point of a
        grid, a pair of channels or a direction (engine._equalized). A task reads one in every ``phases`` rows of a
        plan (:func:`neural_mi.data.rows.kept_rows`). A plan without more rows is returned as it is. The first rows
        keep the record of the windows that the whole plan built and dropped, because the cut leaves out rows that the
        data give."""
        if len(self) <= most * self.phases:
            return self
        return self.cut(np.arange(most * self.phases)).with_windows_of(self)

    def replace(self, name: str, data) -> 'RowPlan':
        """The plan with one stream's data replaced and the grid kept: a permutation trial's moved X."""
        return self.with_streams(OrderedDict(self.streams, **{name: replace(self.streams[name], data=data)}))

    def with_streams(self, streams, marks: Optional[np.ndarray] = None) -> 'RowPlan':
        """The plan of ``streams`` on the rows of this plan, such as two channels of its streams (a pair of
        neural_mi/analysis/pairwise.py) or its streams with a moved X (:meth:`replace`). A stream that this plan does
        not have is read on the clock of X. ``marks`` marks the rows of a grid in time that the new plan reads. Without
        it the new plan reads each row of this plan."""
        if self.route == 'grid':
            times = self.rows()['times'] if self._times is None else self._times
            return RowPlan(streams, shift=self.shift, times=times if marks is None else ChosenTimes(times, marks))
        periods = None if self._periods is None else {name: self._periods.get(name, self._periods.get('x'))
                                                      for name in streams}
        return RowPlan(streams, shift=self.shift, periods=periods, row_geometry=self.row_geometry,
                       phases=self.phases, kinds=self.kinds, signals=self.signals)

    def channels_of(self, name: str) -> Tuple[list, int]:
        """The channels that the rows of the stream ``name`` have, each by its number in the data of the call, and how
        many channels these data have. The rows leave out the neurons that ``nmi.Spikes(drop_bursty_neurons=True)``
        leaves out. The other neurons keep their number."""
        stream, left_out = self.streams[name], set()
        if stream.processor in (None, 'spike'):
            left_out = set((self.rows().get('widths') or {}).get(name, {}).get('left_out', ()))
        if stream.processor is None:
            given = self.rows()['windows'][name].shape[1] + len(left_out)
        else:
            given = len(stream.data) if stream.processor == 'spike' else stream.data.shape[1]
        return [channel for channel in range(given) if channel not in left_out], given


def _samples_note(stream: Stream, window: float, step: float, period: float, step_samples: Optional[int] = None,
                  distance: Optional[float] = None, fit: Optional[float] = None,
                  lag_samples: Optional[int] = None) -> Optional[Tuple[str, str, str, str, str]]:
    """What :func:`_say_samples` says of a stream whose window, step or lag is no whole number of its samples, or
    None: the unit, the settings, their verb, their sizes in samples and the sentences that follow. A whole number is
    judged as :func:`samples_in` judges it.

    A window takes every sample inside it (:func:`samples_in`). On the unfold route the windows step by
    ``step_samples`` samples. On the grid route the step stays a duration. A continuous stream then reads the samples
    nearest to each start, up to ``distance`` away from it, and ``fit`` is the smallest step that is a whole number
    of samples of every stream. A distance within a hundredth of a sample counts as none (:func:`whole_number`), so
    the text leaves it out. The lag of a stream that is read by its samples moves each of its windows by
    ``lag_samples`` samples. With None it moves them by different numbers, so it stays a duration. The text names each
    setting with the value that the caller wrote."""
    lag = float(stream.lag or 0.0) if _reads_samples(stream) else 0.0
    in_window, in_step, in_lag = window / period, step / period, lag / period
    # A window and a step count at least one sample, so a size that comes near no sample is no whole number of them.
    odd_window, odd_step, odd_lag = not whole_number(in_window), not whole_number(in_step), whole_number(in_lag) is None
    if not (odd_window or odd_step or odd_lag):
        return None
    written = []
    if odd_window:
        written.append((f"window_size={window:g}", in_window))
    if odd_step and stream.params.get('step_size') is not None:
        written.append((f"step_size={step:g}", in_step))
    elif odd_step and stream.params.get('step_fraction') is not None:
        written.append((f"the step of step_fraction={stream.params['step_fraction']:g}", in_step))
    if odd_lag:
        written.append((f"lag={lag:g}", in_lag))
    settings = listed_as([setting for setting, _ in written])
    sizes = listed_as([f'{size:g}' for _, size in written])
    tail = ""
    away = ("" if distance is None or whole_number(distance / period) == 0 else
            f" A window starts up to {distance:g} away from the first sample that it reads.")
    if odd_window or odd_step:
        takes = samples_in(window, period)
        tail += f" Each window takes {takes} {'sample' if takes == 1 else 'samples'}."
        if step_samples is not None:
            tail += f" The windows step by {step_samples} {'sample' if step_samples == 1 else 'samples'}."
        else:
            tail += f" The windows start {step:g} apart in time.{away}"
            if fit is not None:
                tail += f" A step that is a multiple of {fit:g} is a whole number of samples of every signal."
    if odd_lag and lag_samples is None:
        tail += f" The lag moves these windows by {lag:g} in time.{'' if odd_window or odd_step else away}"
    elif odd_lag:
        unit = 'sample' if abs(lag_samples) == 1 else 'samples'
        tail += f" The call uses a lag of {lag_samples} {unit}"
        tail += f" ({_lag_read(lag, period, lag_samples):g})." if period != 1 else "."
    return 'samples', settings, 'is' if len(written) == 1 else 'are', sizes, tail


def _bins_note(window: float, bin_size: float) -> Optional[Tuple[str, str, str, str, str]]:
    """What :func:`_say_samples` says of a spike stream with ``bin_size`` whose window is no whole number of bins, or
    None. The window keeps its length and takes the next whole number of bins, each that share of the window
    (:mod:`neural_mi.data.processors.binned`). A bin that is longer than the window has a warning of its own
    (:func:`warn_long_bins`)."""
    in_window = window / bin_size
    if whole_number(in_window) is not None or _longer_bin(bin_size, window):
        return None
    takes = samples_in(window, bin_size)
    return 'bins', f"window_size={window:g}", 'is', f"{in_window:g}", (f" Each window takes {takes} "
                                                                       f"{'bin' if takes == 1 else 'bins'} of {window / takes:g}.")


def _say_samples(notes, streams) -> None:
    """Warn that a window, a step or a lag is no whole number of the samples of a signal, with the samples that the
    call uses (:func:`_samples_note`). ``notes`` gives the text of each signal under the name of its first stream.
    One warning names every signal with the same text. The messages of a call group the repeats of this warning. When
    none of the ``streams`` of the plan has a clock, the text says that the signals count their samples. Beside a
    signal with a clock :func:`check_clocks` says it."""
    clocked = any(_has_clock(s.time, s.processor, s.params) for s in streams.values())
    unit_of_time = "" if clocked else (f" A signal without a clock counts its samples. "
                                       f"{clock_for(next(iter(streams.values())).processor)}")
    grouped = OrderedDict()
    for name, note in notes.items():
        if note is not None:
            grouped.setdefault(note, []).append(name)
    for (unit, settings, verb, sizes, tail), names in grouped.items():
        signals = listed_as([signal_name(name) for name in names])
        several = 's' if len(names) > 1 else ''
        if unit == 'bins':
            warnings.warn(f"In bins of the signal{several} {signals}, {settings} {verb} {sizes}.{tail}", UserWarning,
                          stacklevel=user_stacklevel())
        else:
            warnings.warn(f"In samples of the signal{several} {signals}, {settings} {verb} {sizes}.{tail}"
                          f"{unit_of_time}", UserWarning, stacklevel=user_stacklevel())


def _lag_read(lag: float, period: float, samples: int) -> float:
    """The lag that a stream read by its samples reads: ``samples`` of its periods, or the lag of the call when the lag
    is that whole number of samples (:func:`whole_number`)."""
    if whole_number(lag / period) == samples:
        return float(lag)
    return float(np.round(samples * period, 12))


def _reads_samples(stream: Stream) -> bool:
    """Whether a stream is read by its samples: a continuous stream without an interpolation or a categorical stream
    read on a clock. Spike times and a stream read with an interpolation are read at any time."""
    if stream.processor == 'continuous':
        return stream.params.get('interpolation_method') is None
    return stream.processor == 'categorical' and stream.params.get('reading_method') != 'timestamps'


def _at_lag(lags) -> str:
    """The lag of a plan in a message, as `` with lag=0.03``, or nothing at lag 0."""
    lag = next((value for value in lags.values() if value), None)
    return f" with lag={lag:g}" if lag is not None else ""


def _longer_than_a_stream(datasets, streams, window: float, step: float, lags) -> str:
    """The reason why a window of a grid in time is longer than every sample of a stream."""
    text = f"The signals hold no window of {window:g} with a step of {step:g}{_at_lag(lags)}."
    for name in streams_of_each_signal(datasets):
        ds = datasets[name]
        period = getattr(ds, 'period', None)
        if period and samples_in(window, period) > len(getattr(ds, 'timestamps', ())):
            rate = streams[name].params.get('sample_rate')
            needed = samples_in(window, period)
            held = len(ds.timestamps)
            text += (f" A window takes {needed} {'sample' if needed == 1 else 'samples'} of the signal "
                     f"{signal_name(name)} at its sample period of {period:g}"
                     + (f", from nmi.{SIGNALS[streams[name].processor].__name__}(sample_rate={rate:g})" if rate else "")
                     + f". The signal holds {held} {'sample' if held == 1 else 'samples'}.")
    return text


def _no_rows_at_lag(streams, lags, n: int) -> str:
    """The reason why a lag of rows given leaves no row."""
    first = next(iter(streams))
    lag = next(value for value in lags.values() if value)
    others = listed_as([signal_name(name) for name in streams if name != first])
    return (f"The signals hold no row with lag={lag}. A lag of rows given pairs row i of {signal_name(first)} with "
            f"row i {'+' if lag > 0 else '-'} {abs(lag)} of {others}. The signals hold {n} rows.")


def _warn_lag_on_windows(streams, lags) -> None:
    """Warn that a lag of rows built already counts windows, as the rows of three axes say (USING.md)."""
    built = [name for name, s in streams.items() if not isinstance(s.data, tuple) and np.ndim(s.data) >= 3]
    if not built:
        return
    lag = next(value for value in lags.values() if value)
    warnings.warn(
        f"The signal {signal_name(built[0])} holds rows that are built already. Axis 0 of its shape "
        f"{tuple(np.shape(streams[built[0]].data))} counts windows. lag={lag} shifts by {lag} windows ({lag} x "
        f"step_size samples). Pass the recording itself with a window of the call, as in "
        f"mi(x, y, window_size=..., lag=...), for a lag in samples.",
        UserWarning, stacklevel=user_stacklevel())


class ChosenTimes:
    """The start times of some rows of a plan, as a pair of channels reads them. A call can have thousands of pairs.
    They share the start times of all rows, and each pair keeps one bit for each row. A copy for another process has
    the times of its own rows alone."""

    def __init__(self, times: np.ndarray, marks: np.ndarray):
        self._times, self._bits = times, np.packbits(marks)

    def __array__(self, dtype=None, copy=None):
        chosen = self._times[np.unpackbits(self._bits, count=len(self._times)).astype(bool)]
        return chosen if dtype is None else chosen.astype(dtype)

    def __reduce__(self):
        return np.asarray, (np.asarray(self),)


class Fired(NamedTuple):
    """Where the neurons of a spike stream fired. ``rows`` says for each row of the plan and each neuron of the rows
    whether the neuron fired in the row. ``silent`` counts for each neuron the windows of the grid without a spike of
    the neuron. The count includes the dropped windows."""
    rows: np.ndarray
    silent: np.ndarray

    @classmethod
    def of(cls, dataset) -> 'Fired':
        """Where the neurons of ``dataset`` fired in the windows of its grid."""
        rows = dataset.windows_of_each_neuron()
        return cls(rows, len(rows) - rows.sum(axis=0))


@dataclass(frozen=True)
class TermRows:
    """What a term's task receives: a plan and the streams its term reads."""
    plan: RowPlan
    roles: Roles = PAIR

    def dataset(self, dataset_device: Optional[str] = None, device=None):
        return self.plan.build(self.roles, dataset_device, device)


# ---------------------------------------------------------------------------
# Packing and moving
# ---------------------------------------------------------------------------


def _take_rows(data, rows):
    if torch.is_tensor(data) and not isinstance(rows, slice):
        return data[torch.as_tensor(rows)]
    return data[rows]


def _cut_in_time(stream: Stream, start: float, end: float, window: float, clock=None) -> Stream:
    """The part of a raw stream that the windows between ``start`` and ``end`` read, in its own time.

    A spike stream keeps its spikes in ``[start, end)`` and the spikes up to the tolerance of an edge of a window
    before ``start`` (:func:`neural_mi.data.grid.time_tolerance`). Its readers count a spike that close to the start
    of a window in that window (:func:`neural_mi.data.processors.spikes.spikes_in_windows`). The trains are searched
    in the order of time, as the readers search them (:func:`neural_mi.data.processors.spikes.sorted_trains`). The
    recording of the part ends at ``end``, so a ``duration`` after it becomes ``end``. A permutation trial moves the
    spikes of the part inside this recording. A stream of samples keeps its samples in ``[start, end)`` and the samples
    around them (:func:`_samples_around` and :func:`_margin`). ``clock`` is the clock that the plan reads the stream on
    (:class:`Stream`). The part keeps the times of its own samples on that clock."""
    if stream.processor == 'spike':
        first = start - float(time_tolerance(window, start))
        neurons = sorted_trains(stream.data)
        duration = stream.params.get('duration')
        params = stream.params if duration is None else {**stream.params, 'duration': min(duration, end)}
        return replace(stream, params=params, data=[neuron[np.searchsorted(neuron, first, side='left'):
                                                           np.searchsorted(neuron, end, side='left')]
                                                    for neuron in neurons])
    stamps = _stamps(stream)
    a, b = _samples_around(stamps, start, end, _margin(stream, window))
    return replace(stream, data=stream.data[a:b], time=stamps[a:b],
                   clock=None if clock is None else (clock[0], None if clock[1] is None else np.asarray(clock[1])[a:b]))


def _margin(stream: Stream, window: Optional[float] = None) -> int:
    """The samples that a chunk keeps on each side of its stretch of a sampled stream: one, the samples that
    the sinc kernel reads beyond a value, and a window of samples when windows of recorded samples may reach
    across a missing sample (``gap_factor`` above 1.5). Such a window takes one more sample after its end for
    each sample that it misses."""
    params = stream.params or {}
    margin = SINC_HALF_WIDTH + 1 if params.get('interpolation_method') == 'sinc' else 1
    if (stream.processor == 'continuous' and params.get('interpolation_method') is None and window is not None
            and (params.get('gap_factor') or 0) > ONE_MISSING):
        margin += samples_in(window, _sample_period(stream))
    return margin


def _sample_period(stream: Stream, periods=None, name: Optional[str] = None) -> Optional[float]:
    """The period of a stream that a window reads by its samples or slots: a continuous stream and a categorical
    stream on a clock. A chunk reads the period of the whole stream (``clock`` and ``periods``). The period of a
    stream is measured once, by :func:`neural_mi.data.grid.sample_clock`. None for spike times and for labels read at
    their time stamps, whose windows span the window itself."""
    if stream.processor not in ('continuous', 'categorical') or stream.params.get('reading_method') == 'timestamps':
        return None
    if periods is not None and name in periods:
        return periods[name]
    if stream.clock is not None:
        return stream.clock[0]
    return sample_clock(len(stream.data), stream.time, stream.params.get('sample_rate'))[1]


def _samples_around(time: np.ndarray, start: float, end: float, margin: int = 1) -> Tuple[int, int]:
    """The samples stamped in ``[start, end)`` and ``margin`` on each side. A continuous window starts with
    the sample nearest to its start. That sample can lie before the start. An interpolation reads samples
    around its slots. The window at an edge of a chunk needs those samples to hold what it held in the whole
    recording."""
    a, b = np.searchsorted(time, start, side='left'), np.searchsorted(time, end, side='left')
    return max(0, int(a) - margin), min(len(time), int(b) + margin)


def _each_window_once(signals, times, lags, rows, step: float) -> 'OrderedDict[str, np.ndarray]':
    """For each stream, the rows among its ``rows`` whose window counts for its signal. ``signals`` gives the streams
    that read each signal (:func:`neural_mi.messages.streams_of_each_signal`). A signal that one stream reads counts
    every row of ``rows``. Under a lag the pairs of one recording read the recording through two streams. The window
    of one of them in a row can then be the window of the other in another row. The window of the row at the time t
    starts at t plus the lag that the stream reads (``lags``). Two windows of a signal are the same window when their
    starts differ by a hundredth of a step at most, as a whole number of steps is judged
    (:func:`neural_mi.data.grid.whole_number`). Such a window counts once, for the first of the streams that reads it
    in one of its rows. ``times`` gives the time of each row and ``rows`` the rows of each stream that count."""
    times, close = np.asarray(times, dtype=float), WHOLE_TOLERANCE * float(step)
    once = OrderedDict()
    for reads in signals.values():
        for at, name in enumerate(reads):
            counted = np.array(rows[name], dtype=bool)
            for earlier in reads[:at] if len(times) else ():
                theirs, mine = times + lags[earlier], times + lags[name]
                near = np.clip(np.searchsorted(theirs, mine - close), 0, len(theirs) - 1)
                counted &= ~(np.asarray(rows[earlier], dtype=bool)[near] & (np.abs(theirs[near] - mine) <= close))
            once[name] = counted
    return once


class FilledRows(NamedTuple):
    """The windows (or rows) of the signal ``name`` that an interpolation fills. ``above`` marks the windows with more
    than ``warn_bridged_fraction_above`` of their values in a pause longer than 1.5 periods. ``unrecorded`` marks the
    windows that hold no recorded value. ``settings`` gives the settings of the interpolation."""
    name: str
    above: np.ndarray
    unrecorded: np.ndarray
    settings: Dict[str, Any]

    def of(self, rows) -> 'FilledRows':
        """The marks of the windows ``rows``."""
        return self._replace(above=self.above[rows], unrecorded=self.unrecorded[rows])


def _fill_settings(ds) -> Dict[str, Any]:
    """The settings of the interpolation of a stream that a message about its filled values names."""
    return {key: getattr(ds, key) for key in ('warn_bridged_fraction_above', 'interpolation_method', 'gap_factor')}


def _filled_windows(datasets, once) -> list:
    """The kept windows that an interpolation fills, as :class:`FilledRows` for each signal that is read with one. A
    value is filled when it lies in a pause longer than 1.5 periods. ``once`` marks the windows of each stream that
    count: the windows that every stream keeps or, in a plan that keeps every window, the windows that are not
    missing. A window of a signal that several streams read counts once (:func:`_each_window_once`)."""
    out = []
    for name, reads in streams_of_each_signal(datasets).items():
        ds = datasets[name]
        if getattr(ds, 'created_values', None) is None:
            continue
        n = ds.max_samples_per_window
        above = [datasets[stream].filled_values[once[stream]] > ds.warn_bridged_fraction_above * n for stream in reads]
        unrecorded = [datasets[stream].created_values[once[stream]] == n for stream in reads]
        out.append(FilledRows(name, np.concatenate(above), np.concatenate(unrecorded), _fill_settings(ds)))
    return out


def warn_filled(plan: 'RowPlan', unit: str = 'windows') -> None:
    """Warn about each signal whose interpolation fills more than ``warn_bridged_fraction_above`` of the values of a
    kept window (or row) of the plan (:class:`FilledRows`). A plan of rows that move has a row at every step. The
    first of every ``phases`` rows is the unmoved one, so the warning counts these rows. A call plans its rows once
    and warns there."""
    remedy = ("A gap_factor that is shorter than a window keeps windows that consist of filled values out."
              if unit == 'windows' else
              "A gap_factor that is shorter than a pause keeps out the rows that read this pause.")
    for rows in plan.rows().get('filled') or []:
        if plan.phases > 1:
            rows = rows.of(slice(0, len(plan) // plan.phases * plan.phases, plan.phases))
        if not rows.above.any():
            continue
        warnings.warn(
            f"{int(rows.above.sum())} of the {len(rows.above)} kept {unit} of the signal {signal_name(rows.name)} have "
            f"more than nmi.Continuous(warn_bridged_fraction_above={rows.settings['warn_bridged_fraction_above']:g}) "
            f"of their values filled across a pause longer than {ONE_MISSING:g} periods. "
            f"{int(rows.unrecorded.sum())} kept {unit} hold no recorded value. "
            f"nmi.Continuous(interpolation_method={as_written(rows.settings['interpolation_method'])}) fills every "
            f"pause of up to nmi.Continuous(gap_factor={rows.settings['gap_factor']:g}) periods. {remedy}",
            UserWarning, stacklevel=user_stacklevel())


def _labels_off_clock(datasets, once) -> 'OrderedDict[str, Tuple[int, int]]':
    """For each categorical signal that is read on a clock, the number of the labels of its kept windows that are
    stamped far from the time of their slot (``CategoricalWindowDataset.far_labels``) and the number of all their
    labels. On a clock a slot reads a label from 0.55 slots before its time to 0.45 slots after it. A stamp of a
    clock lies less than a quarter of a period off it. A label stamped farther away lies on no clock.

    A far label is left out of the count when every other stream of the call that is read on a clock holds, in the
    same window at the place of the slot, a sample with the time stamp of the label (``stamps_held`` of the
    stream). Such a label is the label of the sample beside it, as when two channels of one device share their time
    stamps. A stream is read on a clock when it is a continuous stream without an interpolation or a categorical
    stream with ``reading_method='clock'``. The place of slot k is the sample k label periods after the first
    sample of the window, rounded to a whole sample of that stream. Two time stamps are the same up to their rounding
    (:func:`neural_mi.data.grid.time_tolerance`). A call without another stream on a clock counts every far label. ``once`` marks the windows
    of each stream that count: the windows that every stream keeps or, in a plan that keeps every window, all of
    them. Each window of a signal that several streams read (:func:`neural_mi.messages.streams_of_each_signal`)
    counts once (:func:`_each_window_once`)."""
    out = OrderedDict()
    for name, reads in streams_of_each_signal(datasets).items():
        if getattr(datasets[name], 'far_labels', None) is None:
            continue
        n_far, n_held = 0, 0
        for stream in reads:
            ds = datasets[stream]
            others = [other for key, other in datasets.items() if key != stream and hasattr(other, 'stamps_held')]
            far, rows = ds.far_labels, once[stream]
            on_kept = rows[far[0]]
            window, slot, sample = far[0][on_kept], far[1][on_kept], far[2][on_kept]
            stamp, beside = ds.timestamps[sample], np.zeros(len(window), dtype=bool)
            held = [other.stamps_held(window, np.clip(np.rint(slot * ds.period / other.period).astype(np.int64), 0,
                                                      other.max_samples_per_window - 1)) for other in others]
            held = [stamps for stamps in held if stamps is not None]
            if held:
                beside = np.logical_and.reduce([np.abs(stamps - stamp) <= time_tolerance(ds.period, stamp)
                                                for stamps in held])
            n_far, n_held = n_far + int(np.sum(~beside)), n_held + int(ds.filled_slots[rows].sum())
        out[name] = (n_far, n_held)
    return out


def warn_labels_off_clock(plan: 'RowPlan') -> None:
    """Warn about each categorical signal whose kept windows contain labels that lie on no clock
    (:func:`_labels_off_clock`). Reading such a label at its time stamp (``reading_method='timestamps'``) puts it into
    the window that it is stamped in. A call plans its rows once and warns there."""
    for name, (n_far, n_held) in (plan.rows().get('off_clock') or {}).items():
        if n_far:
            warnings.warn(
                f"{n_far} of the {n_held} labels of the kept windows of the signal {signal_name(name)} are stamped "
                f"far from the time of their slot (more than {FAR_BEFORE_SLOT:g} slots before it or more than "
                f"{FAR_AFTER_SLOT:g} slots after it). "
                f"The call reads a categorical signal as samples on a clock. A label whose time stamp lies off that "
                f"clock can then go into another window than the window that it is stamped in. "
                f"{_settings_text(name, 'Categorical', {'reading_method': 'timestamps'})} reads each label at its "
                f"time stamp.",
                UserWarning, stacklevel=user_stacklevel())


def say_label_numbers(plan: 'RowPlan') -> None:
    """Say once for a call in which order the labels of each categorical signal are numbered
    (:func:`neural_mi.data.processors.categorical.number_labels`). The labels 0, 1, 2 and so on are their own numbers,
    so a signal with these labels needs no line."""
    widths = plan.rows().get('widths') or {}
    for name in streams_of_each_signal(plan.streams):
        labels = widths.get(name, {}).get('labels')
        if labels is None or labels.tolist() == list(range(len(labels))):
            continue
        first = ', '.join(f"'{label}'" if isinstance(label, str) else str(label) for label in labels[:10])
        others = f" and {len(labels) - 10} more" if len(labels) > 10 else ""
        logger.info(f"The library numbers the labels of the signal {signal_name(name)} in sorted order: "
                    f"{first}{others}.")


@dataclass
class StreamDrop:
    """What one stream dropped from the windows (or rows) of a call, and why.

    ``hole`` counts the windows that meet a hole of a continuous stream, ``outside`` those that reach outside
    its recording, ``empty`` the windows of a spike stream without a spike, ``unlabelled`` the windows of a
    categorical stream without a label and ``labels`` the windows of a categorical stream with labels in fewer
    than ``min_coverage_fraction`` of their slots. ``between`` counts the rows of a quantity over time that read a row
    between the samples of a stream that is slower than the grid. Its ``period`` and the ``step`` of the grid
    name the fix. A window can fail in several streams. ``common`` is the most
    frequent hole and ``longest`` the longest pause, in periods. ``gap`` is the ``gap_factor`` with which
    ``'linear'`` fills the most frequent hole, and ``rescued`` the windows that the call keeps with it. ``together``
    is the number of windows that the call keeps when every signal with such a hole is filled.
    ``slipped`` counts the kept windows that reach across a missing sample, and ``created`` the values of the
    kept windows that are no recorded sample. ``filled`` marks the kept rows of a quantity over time that an
    interpolation fills (:class:`FilledRows`). ``about`` marks a count of ``rescued`` that a time transform of
    ``Preprocessing`` makes an estimate. ``neuron`` is the neuron of a spike stream whose windows ``empty`` counts, by
    its number in the data of the call. Without it ``empty`` counts the windows without a spike of any neuron.
    """
    name: str
    hole: int = 0
    outside: int = 0
    empty: int = 0
    unlabelled: int = 0
    labels: int = 0
    between: int = 0
    period: Optional[float] = None
    step: Optional[float] = None
    linear_keeps: Optional[int] = None
    common: Optional[float] = None
    longest: Optional[float] = None
    gap: Optional[float] = None
    rescued: Optional[int] = None
    slipped: int = 0
    created: int = 0
    filled: Optional['FilledRows'] = None
    gap_factor: Optional[float] = None
    interpolation_method: Any = None
    min_coverage: Optional[float] = None
    rate: Optional[float] = None
    min_labels: Optional[int] = None
    slots: Optional[int] = None
    about: bool = False
    neuron: Optional[int] = None
    together: Optional[int] = None

    @property
    def any(self) -> bool:
        return bool(self.hole or self.outside or self.empty or self.unlabelled or self.labels or self.between
                    or self.slipped or self.created)


def _drops(datasets, valid, kept, once=None, windows_with=None) -> list:
    """The :class:`StreamDrop` of each signal of a grid in time: why the windows that it is not valid on were
    dropped, and what fills its holes. ``valid`` holds the windows that each stream is valid on and ``kept``
    those that every stream is valid on.

    A signal that several streams read (:func:`neural_mi.messages.streams_of_each_signal`) has one record, under
    the name of its first stream. A window counts for a cause when one of these streams gives the cause. The setting
    that fills the holes of the signal fills them for each of these streams, so ``rescued`` counts the windows that
    the call keeps with it. ``windows_with`` gives the number of the windows that the grid of the call has when these
    streams are read with an interpolation. Without it the grid is the one of ``kept``. ``once`` marks the kept windows
    of each stream that count for its signal, each window of the signal once (:func:`_each_window_once`). Without it
    every signal has one stream."""
    once = OrderedDict((name, kept) for name in datasets) if once is None else once
    out, filled_streams, least = [], {}, len(kept)
    for name, reads in streams_of_each_signal(datasets).items():
        ds = datasets[name]
        invalid = [~np.asarray(valid[stream], dtype=bool) for stream in reads]
        drop = StreamDrop(name)
        if isinstance(ds, ContinuousWindowDataset):
            outside = [bad & datasets[stream].outside for bad, stream in zip(invalid, reads)]
            drop.outside = int(np.logical_or.reduce(outside).sum())
            drop.hole = int(np.logical_or.reduce([bad & ~out_of for bad, out_of in zip(invalid, outside)]).sum())
            drop.common, drop.longest = ds.common_hole, ds.longest_pause
            drop.gap_factor, drop.interpolation_method = ds.gap_factor, ds.interpolation_method
            drop.rate = getattr(ds, 'rate_beside_stamps', None)
            drop.slipped = sum(int((datasets[stream].slipped & once[stream]).sum()) for stream in reads
                               if datasets[stream].slipped is not None)
            drop.created = sum(int(datasets[stream].created_values[once[stream]].sum()) for stream in reads
                               if datasets[stream].created_values is not None)
            remedies = [datasets[stream].remedy() if drop.hole else None for stream in reads]
            if all(remedy is not None for remedy in remedies):
                others = np.logical_and.reduce([np.asarray(v, dtype=bool) for other, v in valid.items()
                                                if other not in reads] or [np.ones(len(kept), dtype=bool)])
                filled = np.logical_and.reduce([remedy[1] for remedy in remedies])
                n_windows = len(kept) if windows_with is None else windows_with(reads)
                drop.gap, drop.rescued = remedies[0][0], int((filled & others)[:n_windows].sum())
                filled_streams.update(dict.fromkeys(reads, filled))
                least = min(least, n_windows)
        elif getattr(ds, 'min_coverage_fraction', None) is not None:
            # A window without any label is a cause of its own, because no min_coverage_fraction keeps it.
            unlabelled = [bad & (np.asarray(datasets[stream].filled_slots) == 0) for bad, stream in zip(invalid, reads)]
            drop.unlabelled = int(np.logical_or.reduce(unlabelled).sum())
            drop.labels = int(np.logical_or.reduce([bad & ~none for bad, none in zip(invalid, unlabelled)]).sum())
            drop.min_coverage = ds.min_coverage_fraction
            drop.min_labels, drop.slots = ds.min_labels(), ds.max_samples_per_window
        else:
            drop.empty = int(np.logical_or.reduce(invalid).sum())
        if drop.any:
            out.append(drop)
    # Two signals can have their holes at the same time. Then neither interpolation alone brings back a window.
    filled = [drop for drop in out if drop.rescued is not None]
    if len(filled) > 1:
        every = np.logical_and.reduce([filled_streams.get(name, np.asarray(v, dtype=bool))
                                       for name, v in valid.items()])
        for drop in filled:
            drop.together = int(every[:least].sum())
    return out


def _settings_text(name: str, cls: str, settings: Dict[str, Any]) -> str:
    """How the caller writes settings of the signal ``name``: as arguments of the record of its kind, given to the
    argument of the call that takes the signal, as in ``given=nmi.Continuous(data, interpolation_method='linear')``."""
    shown = ', '.join(f"{key}={value:g}" if isinstance(value, float) else f"{key}={value!r}"
                      for key, value in settings.items())
    return f"{signal_name(name).strip('`')}=nmi.{cls}(data, {shown})"


def drop_message(retention, drops, unit: str = 'windows', over_time: bool = False) -> str:
    """The message about the windows (or rows) that a call dropped: how many, and the details of
    :func:`drop_details`."""
    built, retained, share = retention
    head = (f"{built - retained} of {built} {unit} {'was' if built - retained == 1 else 'were'} dropped "
            f"({1 - share:.0%})." if retained < built
            else f"The call keeps all {built} {unit}.")
    return f"{head} {drop_details(retention, drops, unit, over_time)}".strip()


def _remedies(d: 'StreamDrop', built: int, unit: str) -> list:
    """The settings that bring back the windows (or rows) that stream ``d`` dropped, one sentence for each
    cause that has one. A window outside the recording has none."""
    out = []
    if d.hole and d.rescued is not None:
        settings = {'interpolation_method': 'linear', 'gap_factor': float(d.gap)}
        out.append(f"An interpolation fills the most frequent of them. {_settings_text(d.name, 'Continuous', settings)} "
                   f"keeps {'about ' if d.about else ''}{d.rescued} of the {built} {unit}.")
    if d.between:
        out.append(f"A step of {d.period:g} gives every row a sample. When the faster signals are spike signals, "
                   f"nmi.Spikes(data, bin_size={d.period:g}) gives each of them that step.")
        if d.linear_keeps is not None:
            out.append(f"{_settings_text(d.name, 'Continuous', {'interpolation_method': 'linear'})} reads a value "
                       f"for each row between its samples and keeps {'about ' if d.about else ''}{d.linear_keeps} of "
                       f"the {built} {unit}.")
    if d.empty:
        out.append(f"{_settings_text(d.name, 'Spikes', {'drop_empty_windows': False})} keeps silent {unit} "
                   f"and estimates the unrestricted quantity.")
    if d.labels:
        out.append(f"A lower min_coverage_fraction, as in {signal_name(d.name).strip('`')}=nmi.Categorical(data, "
                   f"min_coverage_fraction=...), keeps them.")
    return out


def _periods(length: float) -> str:
    """The length of a pause in sample periods, as a message writes it."""
    return f"{length:.0f}" if length >= 100 else f"{length:.3g}"


def drop_details(retention, drops, unit: str = 'windows', over_time: bool = False) -> str:
    """For each stream, the number of the dropped windows (or rows) with its cause and the setting that brings
    them back (:func:`_remedies`). The details also give the kept windows that reach across a missing sample and
    the values that an interpolation read. For a quantity over time they add that such a value changes the
    quantity."""
    built = retention[0]
    parts, fills = [], False
    for d in drops:
        remedies = _remedies(d, built, unit)
        if d.hole:
            parts.append(f"The signal {signal_name(d.name)} has a pause longer than {d.gap_factor:g} sample periods "
                         f"(gap_factor) inside {d.hole} of them.")
            if d.rate:
                parts.append(f"The sample period of the signal {signal_name(d.name)} comes from "
                             f"nmi.Continuous(sample_rate={d.rate:g}) and is {1.0 / d.rate:g}.")
            if d.common is not None:
                usual, longest = _periods(d.common), _periods(d.longest)
                parts.append(f"Such a pause is about {usual} periods long." if usual == longest else
                             f"Most such pauses are about {usual} periods long. The longest pause is {longest} "
                             f"periods.")
            fills = fills or d.rescued is not None
        if d.between:
            parts.append(f"The signal {signal_name(d.name)} has one sample every {d.period:g}, where the grid steps by "
                         f"{d.step:g}. {d.between} of them read a row of the grid between its samples. Such a row has "
                         f"no sample of its own.")
            fills = fills or d.linear_keeps is not None
        if d.empty:
            parts.append(f"The signal {signal_name(d.name)} has no spike in {d.empty} of them." if d.neuron is None else
                         f"Neuron {d.neuron} of the signal {signal_name(d.name)} has no spike in {d.empty} of the "
                         f"{built} {unit}.")
        if d.unlabelled:
            parts.append(f"The signal {signal_name(d.name)} has no label in {d.unlabelled} of them.")
        if d.labels:
            parts.append(f"The signal {signal_name(d.name)} has labels in fewer than {d.min_labels} of the {d.slots} slots "
                         f"of {d.labels} of them (min_coverage_fraction={d.min_coverage:g}).")
        # The two neurons of a pair can belong to one signal. Its setting is then named once.
        parts.extend(remedy for remedy in remedies if remedy not in parts)
        if d.outside:
            parts.append(f"{d.outside} of them reach outside the recording of the signal {signal_name(d.name)}.")
        if d.slipped:
            parts.append(f"{d.slipped} kept {unit} of the signal {signal_name(d.name)} reach across a missing sample, because "
                         f"gap_factor={d.gap_factor:g} lets them. Their later values are one slot early.")
        if d.created:
            parts.append(f"{d.created} values of the kept {unit} of the signal {signal_name(d.name)} are no recorded sample. "
                         f"interpolation_method={as_written(d.interpolation_method)} reads them between samples.")
            fills = True
    together = next((d for d in drops if d.together is not None), None)
    if together is not None:
        parts.append(f"The interpolations of these signals together keep {'about ' if together.about else ''}"
                     f"{together.together} of the {built} {unit}.")
    if over_time and fills:
        parts.append("A value read between samples changes a quantity over time. In a test with 5% of the samples "
                     "filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16%.")
    return ' '.join(parts)


def retention_record(retention: Optional[Tuple[int, int, float]]) -> Dict[str, Any]:
    """The share of the windows of the grid that rows keep, with the counts behind it, from ``retention``, the
    triple (built, retained, share). Rows passed in built already, and the rows that a shift moves, drop nothing,
    so 1.0 is the truthful share without a triple."""
    built, retained, share = retention or (None, None, None)
    return {'retained_window_fraction': share or 1.0, 'n_windows_built': built, 'n_windows_retained': retained}


def drop_note(rows, unit: str = 'windows') -> Optional[str]:
    """The sentence about the dropped windows that the small-sample warning adds, or ``None`` when no window
    was dropped. It names the setting that brings back the windows of each cause (:func:`_remedies`)."""
    retention = rows.get('retention')
    if retention is None or retention[1] >= retention[0]:
        return None
    lost = retention[0] - retention[1]
    sentences = [f"{lost} {unit[:-1] if lost == 1 else unit} {'was' if lost == 1 else 'were'} dropped before "
                 f"{'it' if lost == 1 else 'they'} reached the estimator."]
    for d in rows.get('drop') or []:
        sentences.extend(remedy for remedy in _remedies(d, retention[0], unit) if remedy not in sentences)
    return ' '.join(sentences)


def report_dropped(rows, threshold: Optional[float] = None, unit: str = 'windows', over_time: bool = False,
                   pair: Optional[Tuple[int, int]] = None) -> None:
    """Say once for a call which windows (or rows) it dropped (:func:`drop_message`). ``rows`` are the rows of a
    plan (``RowPlan.rows``). The message is a line of the log, and a warning when the share of the kept
    windows is below ``threshold`` (``warn_retained_window_fraction_below`` and its default). A call plans its
    rows once and reports there. Where the pairs of channels of a call keep different windows, ``pair`` names the pair
    with the fewest and ``rows`` describe the windows of this pair (neural_mi/analysis/pairwise.py)."""
    retention = rows.get('retention')
    if retention is None:
        return
    drops = rows.get('drop') or []
    if retention[1] == retention[0] and not drops:
        return
    built, retained, share = retention
    threshold = default_of('warn_retained_window_fraction_below') if threshold is None else threshold
    if pair is not None:
        kept = (f"Each pair of channels keeps the windows in which each of its spike trains has a spike. The pair "
                f"{pair} keeps the fewest, {retained} of {built} windows ({share:.0%}). "
                f"{drop_details(retention, drops)}")
        if share < threshold:
            warnings.warn(kept + " Change the threshold of this warning with "
                                 "Evaluation(warn_retained_window_fraction_below=...).", UserWarning,
                          stacklevel=user_stacklevel())
        else:
            logger.info(kept)
    elif share < threshold:
        warnings.warn(f"{built - retained} of {built} {unit} {'was' if built - retained == 1 else 'were'} dropped "
                      f"({1 - share:.0%}). {drop_details(retention, drops, unit, over_time)} Change the threshold of "
                      f"this warning with Evaluation(warn_retained_window_fraction_below=...).", UserWarning,
                      stacklevel=user_stacklevel())
    else:
        logger.info(drop_message(retention, drops, unit, over_time))


def report_rows(plan: 'RowPlan', *, rows=None, threshold: Optional[float] = None,
                pair: Optional[Tuple[int, int]] = None, over_time: bool = False, moves: bool = True) -> None:
    """Every message about the rows of a plan, once for a call or for the rows of ``create_dataset``. ``rows``,
    ``threshold`` and ``pair`` belong to the message about the dropped windows (:func:`report_dropped`). ``over_time``
    says that the rows are the grid of a quantity over time, which warns about the filled values of its own rows
    (:func:`neural_mi.analysis.estimate.report_offset_rows`). ``moves=False`` says that the windows stay at their
    places (:meth:`RowPlan.unread`)."""
    report_dropped(plan.rows() if rows is None else rows, threshold, pair=pair)
    if not over_time:
        warn_filled(plan)
    warn_long_bins(plan, over_time)
    say_label_numbers(plan)
    warn_labels_off_clock(plan)
    warn_spikes_at_window_start(plan)
    warn_spikes_beyond_the_cap(plan)
    say_unread_samples(plan, moves=moves)


def _sample_times(stream: Stream) -> Tuple[np.ndarray, Tuple[float, float], str, float]:
    """The time of each sample of a stream, the stretch of time that the stream covers, the word for its samples
    and half its period. Spike times cover the stretch from the first spike to ``duration`` or to the last spike
    (:func:`neural_mi.data.processors.spikes.spike_population_extent`). Their period is 0. A stream on a clock
    covers the stretch from its first sample to the end of the period of its last sample
    (:func:`neural_mi.data.grid.stretch_of_samples`)."""
    if stream.processor == 'spike':
        trains = [np.asarray(train, dtype=float).ravel() for train in stream.data]
        times = np.concatenate(trains) if trains else np.zeros(0)
        return times, spike_population_extent(trains, stream.params.get('duration')), 'spikes', 0.0
    stamps, period = sample_clock(len(stream.data), stream.time, stream.params.get('sample_rate'))
    if not len(stamps):
        return stamps, (0.0, 0.0), 'samples', 0.5 * period
    return stamps, stretch_of_samples(stamps, period), 'samples', 0.5 * period


def _read_by_a_window(stream: Stream, window: float, period: float, end: float) -> Tuple[float, float, float]:
    """Which samples a window of a stream reads, as three times. A window that starts at s reads the samples from the
    first time before s up to the second time after s. The third time is the last start of a window, counted from the
    last sample of the stream. It is infinite where the grid of the plan sets the last start. ``end`` is the end of the
    grid. It gives the tolerance of a comparison of two times (:func:`neural_mi.data.grid.time_tolerance`).

    A stream that is read by its samples gives a window a whole number of them (:func:`samples_in`). The first of
    them is the sample that the start of the window reads (:func:`neural_mi.data.grid.nearest_samples`). It lies at
    most ``EARLIER_UP_TO`` periods before the start. A categorical window that is shorter than a period applies this
    bound with the window in the place of the period (:func:`neural_mi.data.grid.slotted_samples`). A window of a
    stream with an interpolation reads the samples around the times of its slots
    (:data:`neural_mi.data.processors.continuous.AROUND`). Its last slot needs these samples as well, so the last
    window starts early enough for them."""
    if stream.processor == 'continuous' and stream.params.get('interpolation_method') is not None:
        before, after = AROUND.get(stream.params['interpolation_method'], (0, 0))
        edge = float(time_tolerance(period, end))
        last_slot = (samples_in(window, period) - 1) * period
        return (before * period - edge if before else edge, last_slot + (after * period - edge if after else edge),
                edge - last_slot - max(after - 1, 0) * period)
    if not _reads_samples(stream):
        edge = float(time_tolerance(window, end))
        return edge, window - edge, np.inf
    covers = samples_in(window, period) * period
    if stream.processor == 'categorical' and shorter_than_a_period(window, period):
        covers = period = window
    early = EARLIER_UP_TO * period + float(time_tolerance(period, end))
    return early, covers - early, np.inf


def _last_before(places: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The last of the sorted ``places`` at or before each of ``times``, or the first place without one."""
    return places[np.maximum(np.searchsorted(places, times, side='right') - 1, 0)]


def warn_lengths_without_clock(lengths: Dict[str, int], unread: Optional[Dict[str, int]] = None) -> None:
    """Warn that the signals without a clock ``lengths`` (their names and their numbers of samples) differ in
    length. The call reads them on one clock from their first samples. Two signals of different length can also
    come from different sample rates. The call cannot know which of the two is the case. A signal that several
    streams read (:func:`neural_mi.messages.streams_of_each_signal`) is listed once. ``unread`` gives for each signal
    how many of its samples after the end of the shortest signal no window reads. Under a lag the windows can read
    some of them. Without it the call leaves out all of them."""
    lengths = OrderedDict((name, lengths[name]) for name in streams_of_each_signal(lengths))
    if len(set(lengths.values())) < 2:
        return
    shortest = min(lengths.values())
    names = listed_as([signal_name(name) for name in lengths])
    counts = listed_as([f"{signal_name(name)} has {n} {'sample' if n == 1 else 'samples'}" if i == 0 else
                        f"{signal_name(name)} has {n}" for i, (name, n) in enumerate(lengths.items())])
    lost = []
    for name, n in lengths.items():
        after = n - shortest
        left_out = after if unread is None else unread.get(name, 0)
        if left_out:
            last = 'the last sample' if after == 1 else f'the last {after} samples'
            lost.append(f"{last if left_out == after else f'{left_out} of {last}'} of {signal_name(name)}")
    warnings.warn(f"The signals {names} have no clock and differ in length. {counts}. The "
                  f"call reads them on one clock from their first samples"
                  f"{f', so it leaves out {listed_as(lost)}' if lost else ''}. Signals of "
                  f"different length can have different sample rates. A record with its rate, as in "
                  f"nmi.Continuous(data, sample_rate=...), puts each signal on a clock of its own.", UserWarning,
                  stacklevel=user_stacklevel())


def say_unread_samples(plan: 'RowPlan', moves: bool = True) -> None:
    """Say once for a call which samples no window reads (:meth:`RowPlan.unread`). Signals without a clock that
    differ in length warn (:func:`warn_lengths_without_clock`), because the call cannot know whether they have
    different sample rates. Otherwise a line of the log gives the spikes after the ``duration`` of a record, the
    spikes at the end of a signal and the samples outside the stretch that every signal covers."""
    unread = plan.unread(moves)
    if not unread:
        return
    clockless = [name for name, s in plan.streams.items()
                 if s.processor != 'spike' and s.time is None and s.params.get('sample_rate') is None]
    if clockless and len(clockless) == len(plan.streams):
        warn_lengths_without_clock(OrderedDict((name, len(plan.streams[name].data)) for name in clockless),
                                   unread={name: counts[0] for name, counts in unread['streams'].items()})
        return
    start, end = (time_text(time, plan.step) for time in unread['stretch'])
    for name, (_, at_end, after, total, _) in unread['streams'].items():
        if after:
            duration = time_text(plan.streams[name].params['duration'], plan.step)
            logger.info(f"nmi.Spikes(duration={duration}) ends the signal {signal_name(name)} at {duration}. The "
                        f"windows leave out {after} of its {total} spikes, because these come at or after that time.")
        if at_end:
            lie, these = ('lies', 'this spike') if at_end == 1 else ('lie', 'these spikes')
            logger.info(f"{at_end} of the {total} spikes of {signal_name(name)} {lie} at {end}, the end of the "
                        f"signal. No window of the signal reaches beyond this time. A window reads the spikes before "
                        f"its end, so no window reads {these}.")
    outside = [f"{outside} of the {total} {word} of {signal_name(name)}"
               for name, (outside, _, _, total, word) in unread['streams'].items() if outside]
    at_lag = _at_lag({name: s.lag for name, s in plan.streams.items()})
    if outside and at_lag:
        # Under a lag the windows of one signal can read beyond the stretch that every signal covers.
        logger.info(f"The signals cover different stretches of time. Every signal covers the stretch from {start} "
                    f"to {end}. Outside it the windows{at_lag} leave out {listed_as(outside)}.")
    elif outside:
        logger.info(f"The signals cover different stretches of time. The windows read the stretch from {start} "
                    f"to {end} that every signal covers, so they leave out {listed_as(outside)}.")


def _first_time(stream: Stream) -> float:
    """The time of the first sample of a stream on a clock: its first time stamp, or 0 without time stamps."""
    times = np.asarray([] if stream.time is None else stream.time, dtype=float).ravel()
    return float(times[0]) if len(times) else 0.0


def _stamps(stream: Stream) -> np.ndarray:
    """A regular stream's time stamps, as its processor reads them."""
    return sample_clock(len(stream.data), stream.time, stream.params.get('sample_rate'))[0]


def _reasons_unread(plan: 'RowPlan', stream: Stream, over_time: bool = False) -> Dict[str, list]:
    """The settings of the record of ``stream`` that the rows of ``plan`` do not read. Each has one pair of sentences
    for every reason that is true: what the setting does and why the rows do not read it.
    :func:`warn_unread_record_settings` and :func:`refuse_unread_grid_keys` fill the braces of the sentences.
    ``over_time`` says that the call is a function over time.

    A pause and a first interval are read from time stamps. A signal without time stamps has neither. Time stamps on a
    regular clock have no pause. Their first interval is as long as every other one. The windows of a call are cut by
    sample number only when the time stamps of every signal lie on a regular clock, so such a call needs neither
    setting. Each slot of a window that is cut by sample number holds a label.
    A plan that keeps every window of its grid leaves out no window with few labels or without a spike."""
    settings, by_number = stream.params, plan.route == 'unfold'
    no_stamps = "{signals} no time stamps."
    stamps = ([no_stamps] if stream.time is None else
              ["{signals} time stamps on a regular clock, so the call cuts the windows by sample number."]
              if by_number else [])
    keeps = []
    if over_time:
        keeps = ["A function over time keeps every bin of a spike signal, because dropping a bin would put two distant "
                 "bins next to each other and change what an offset means."]
    elif plan.keep_every_window:
        keeps = ["create_dataset(keep_every_window=True) keeps every window of the grid."]
    if stream.processor == 'continuous':
        counts = "warn_bridged_fraction_above counts the values that an interpolation fills"
        filled = [] if settings['interpolation_method'] is not None else [
            (f"{counts}.", "{signals} no interpolation_method.")]
        if stream.time is None:
            filled.append((f"{counts} in a pause between two time stamps.", no_stamps))
        clock = ("warn_clock_deviation_above compares the time stamps with a regular clock for "
                 "interpolation_method='sinc'.")
        off_clock = [] if stream.time is not None and settings['interpolation_method'] == 'sinc' else [
            (clock, no_stamps if stream.time is None else "{signals} another interpolation_method.")]
        return {'warn_clock_deviation_above': off_clock,
                'gap_factor': [("gap_factor sets which pause between two time stamps is a hole.", why)
                               for why in stamps],
                'warn_period_deviation_above': [("warn_period_deviation_above compares the first interval between two "
                                                 "time stamps with the median interval.", why) for why in stamps],
                'warn_bridged_fraction_above': filled}
    if stream.processor == 'categorical':
        full = ["The call cuts the windows by sample number, so every slot holds a label."] if by_number else keeps
        return {'min_coverage_fraction': [("min_coverage_fraction sets the share of the slots of a window that must "
                                           "hold a label.", why) for why in full],
                'warn_encoding_width_above': [] if settings['encoding_method'] == 'full_trajectory' else [
                    ("warn_encoding_width_above counts the columns of a window under "
                     "encoding_method='full_trajectory'.", "{signals} another encoding_method.")]}
    other_form = (("{settings} {are} read only without bin_size, where each window holds the spike times.",
                   "With bin_size a window holds the counts of its bins, so nmi.Spikes() does not read {them}.")
                  if settings['bin_size'] is not None else
                  ("{settings} {are} read only with bin_size.",
                   "Without bin_size a window holds the spike times and bins nothing."))
    return {**{setting: [other_form] for setting in PROCESSORS['spike'].unread(settings)},
            'drop_empty_windows': [("drop_empty_windows leaves out the windows without a spike.", why)
                                   for why in keeps]}


def warn_unread_record_settings(plans, over_time: bool = False) -> None:
    """Warn about each setting that the caller wrote in the record of a signal and that the call does not read, with
    what the setting does and why the call does not read it (:func:`_reasons_unread`). ``plans`` lists the plan of the
    call, or the plan of each part of a call that prepares its rows once for each value of a grid. A setting that one
    of these plans reads is read by the call. ``drop_empty_windows=False`` describes a call that keeps every window, so
    it gets no warning. Signals whose records write the same unread settings share one warning. A call warns once."""
    alike = OrderedDict()
    for name in streams_of_each_signal(plans[0].streams):
        stream = plans[0].streams[name]
        if stream.processor is None:
            continue
        reasons, *others = [_reasons_unread(plan, plan.streams[name], over_time)
                            for plan in plans if name in plan.streams]
        if not stream.params.get('drop_empty_windows'):
            reasons.pop('drop_empty_windows', None)
        shared = [(setting, next((pair for pair in pairs if all(pair in other.get(setting, ()) for other in others)),
                                 None)) for setting, pairs in reasons.items() if setting in stream.written]
        unread = tuple((setting, *pair) for setting, pair in shared if pair is not None)
        if unread:
            alike.setdefault((stream.processor, unread), []).append(name)
    for (processor, unread), names in alike.items():
        plural = '' if len(names) == 1 else 's'
        by_reason, text = OrderedDict(), []
        for setting, what, why in unread:
            by_reason.setdefault(why, OrderedDict()).setdefault(what, []).append(setting)
        for why, whats in by_reason.items():
            text += [what.format(settings=listed_as(of), are='is' if len(of) == 1 else 'are')
                     for what, of in whats.items()]
            text.append(why.format(signals='The signals have' if plural else 'The signal has',
                                   them='it' if sum(map(len, whats.values())) == 1 else 'them'))
        warnings.warn(f"Settings of nmi.{SIGNALS[processor].__name__}() of the signal{plural} "
                      f"{listed_as([signal_name(name) for name in names])} given but not used: "
                      f"{listed_as([setting for setting, _, _ in unread])}. {' '.join(text)} Remove "
                      f"{'it' if len(unread) == 1 else 'them'} from the record{plural}.", UserWarning,
                      stacklevel=user_stacklevel())


def refuse_unread_grid_keys(plans, keys: Sequence[str], over_time: bool = False) -> None:
    """Refuse a grid over a setting of a record that no configuration reads, because every configuration would give the
    same result. ``plans`` lists the plan of the rows of each configuration. ``keys`` lists the settings that the grid
    varies. The grid keeps a setting that one signal reads in one configuration (:func:`_reasons_unread`). The message
    says what the setting does and why each signal that has it does not read it."""
    names = streams_of_each_signal(plans[0].streams)
    reasons = {name: [_reasons_unread(plan, plan.streams[name], over_time) for plan in plans if name in plan.streams]
               for name in names}
    for key in keys:
        each = OrderedDict((name, [of_plan.get(key) for of_plan in reasons[name]]) for name in names
                           if key in plans[0].streams[name].params)
        if not each or not all(all(of_plans) for of_plans in each.values()):
            continue
        alike, text = OrderedDict(), []
        for name, (first, *others) in each.items():
            what, why = next((pair for pair in first if all(pair in other for other in others)), first[0])
            alike.setdefault(what, OrderedDict()).setdefault(why, []).append(signal_name(name))
        for what, whys in alike.items():
            text.append(what.format(settings=key, are='is'))
            text += [why.format(signals=f"The signal {listed_as(of)} has" if len(of) == 1 else
                                f"The signals {listed_as(of)} have", them='it') for why, of in whys.items()]
        raise ValueError(f"sweep_grid varies `{key}`, but nothing in this call reads it. {' '.join(text)} Every "
                         f"configuration would give the same result. Remove `{key}` from the grid.")


def _longer_bin(bin_size: Optional[float], window: Optional[float]) -> bool:
    """Whether the bin of a spike record is longer than the window by more than the rounding of the two numbers."""
    return bin_size is not None and window is not None and bin_size > window * (1 + ROUNDING)


def warn_first_interval(plans) -> None:
    """Warn about each continuous signal with time stamps whose first interval differs from the median interval by more
    than ``warn_period_deviation_above`` of the median. The warning gives the period that the windows read, the one of
    a ``sample_rate`` or the mean of the intervals of one period (:func:`neural_mi.data.grid.sample_clock`). ``plans``
    lists the plans of the call (:func:`warn_unread_record_settings`). A call raises each warning once."""
    said = set()
    for stream in (plan.streams[name] for plan in plans for name in streams_of_each_signal(plan.streams)):
        if stream.processor != 'continuous' or stream.time is None:
            continue
        rate, above = stream.params['sample_rate'], stream.params['warn_period_deviation_above']
        stamps, period = sample_clock(len(stream.data), stream.time, rate)
        intervals = np.diff(stamps.ravel())
        if len(intervals) < 2:
            continue
        first, median = float(intervals[0]), float(np.median(intervals))
        if abs(first - median) <= above * abs(median) + float(time_tolerance(median, stamps.ravel()[1])):
            continue
        origin = f" of sample_rate={rate:g}" if rate else ", the mean of the intervals of one period"
        text = (f"The first inter-sample interval of the signal {signal_name(stream.name)} ({first:.6g}) differs from "
                f"the median ({median:.6g}) by more than nmi.Continuous(warn_period_deviation_above={above:g}) of the "
                f"median. The windows read the period {period:.6g}{origin}. Check your time stamps for boundary "
                f"artifacts.")
        if text not in said:
            said.add(text)
            warnings.warn(text, UserWarning, stacklevel=user_stacklevel())


def warn_long_bins(plan: 'RowPlan', over_time: bool = False) -> None:
    """Warn when the bin of a spike record is longer than the window that the call reads it with. The window then
    holds one bin as wide as itself. ``over_time`` says that the window is the shortest time step of the signals of a
    function over time. One warning names every signal with the same bin. A call plans its rows once and warns
    there."""
    alike, window = OrderedDict(), plan.window
    for name in streams_of_each_signal(plan.streams):
        stream = plan.streams[name]
        if stream.processor == 'spike' and _longer_bin(stream.params['bin_size'], window):
            alike.setdefault(stream.params['bin_size'], []).append(signal_name(name))
    for bin_size, names in alike.items():
        if over_time:
            than = (f"{window:g}, the shortest time step of the signals. A function over time reads every signal at "
                    f"that step, so it counts the spikes in bins of {window:g}.")
        else:
            than = (f"window_size={window:g}, so each window holds one bin of {window:g}. A window_size of at least "
                    f"the bin_size keeps the bins of the record.")
        warnings.warn(f"bin_size={bin_size:g} in nmi.Spikes() of {listed_as(names)} is longer than {than}",
                      UserWarning, stacklevel=user_stacklevel())


def warn_spikes_beyond_the_cap(plan: 'RowPlan') -> None:
    """Warn about each signal of spike times that loses a spike to ``max_spikes_per_window``, with the slots that its
    fullest window needs and the count of the spikes that the cap drops. The fullest window is searched at every place
    of the recording (:func:`neural_mi.data.processors.spikes.max_events_in_window`), so a cap below its slots can drop
    no spike of the rows. Such a cap gives no warning. The count reads the rows at offset 0, on which the estimate is
    measured. A call plans its rows once and warns there."""
    for name, (dropped, held, needed, kept) in (plan.rows().get('capped') or {}).items():
        if dropped:
            warnings.warn(
                f"The fullest window of the signal {signal_name(name)} needs {needed} slots, more than the {kept} that "
                f"nmi.Spikes(max_spikes_per_window={kept}) keeps. The cap drops {dropped} of the {held} spikes in the "
                f"windows of the signal ({dropped / held:.1%}).", UserWarning, stacklevel=user_stacklevel())


def warn_spikes_at_window_start(plan: 'RowPlan') -> None:
    """Warn about each stream of spike times that stores more than ``warn_window_start_spike_fraction_above``
    of its spikes as its padding value, and the estimate reads such a spike as no spike. With the padding value 0
    such a spike is at the start of its window. Another padding value is the time of a spike inside its window. The count reads the rows at offset 0, on which the estimate is measured. A call plans its rows
    once and warns there."""
    for name, (empty, stored) in (plan.rows().get('at_start') or {}).items():
        settings = plan.streams[name].params
        threshold, padding = settings['warn_window_start_spike_fraction_above'], settings['padding_value']
        share = empty / stored if stored else 0.0
        if share > threshold and padding == 0:
            warnings.warn(
                f"{empty} of the {stored} spikes of the signal {signal_name(name)} ({share:.1%}) are exactly at the start of their "
                f"window, more than nmi.Spikes(warn_window_start_spike_fraction_above={threshold:g}) of them. A window "
                f"stores such a spike as 0, the value of an empty slot, so the estimate reads it as no spike. "
                f"{_settings_text(name, 'Spikes', {'start_pad_fraction': 0.05})} stores every spike 5% of a window "
                f"later, so that no spike is stored as 0.",
                UserWarning, stacklevel=user_stacklevel())
        elif share > threshold:
            # A window stores each spike as its time since the start of the window, so another padding value is the
            # time of a spike inside the window.
            warnings.warn(
                f"{empty} of the {stored} spikes of the signal {signal_name(name)} ({share:.1%}) are stored as {padding:g}, "
                f"the value of an empty slot of nmi.Spikes(padding_value={padding:g}), more than "
                f"nmi.Spikes(warn_window_start_spike_fraction_above={threshold:g}) of them. The estimate reads such a "
                f"spike as no spike. A window stores each spike as its time since the start of the window, so a "
                f"padding_value below 0 keeps every spike apart from an empty slot.",
                UserWarning, stacklevel=user_stacklevel())
