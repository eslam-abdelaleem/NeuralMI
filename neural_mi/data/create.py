# neural_mi/data/create.py
"""The rows of a call without training: ``create_dataset``.

``create_dataset`` builds the row plan of its streams (:class:`~neural_mi.data.plan.RowPlan`), the plan
that a call trains on, and returns its rows at offset 0 as :class:`PreparedRows`. A user reads in them
the width of a window, the number of windows and the share of the windows that a call keeps.
"""
from collections import OrderedDict
from collections.abc import Mapping
import functools
import inspect
from typing import Optional, Tuple

import numpy as np
import torch

from neural_mi.data.plan import (RowPlan, Stream, check_clocks, check_window, read_signal, record_without_window,
                                 refuse_no_data, refuse_step_without_window, report_dropped, resolve_streams,
                                 say_label_numbers, say_unread_samples, signal_entry, warn_filled,
                                 warn_first_interval, warn_labels_off_clock, warn_long_bins,
                                 warn_spikes_at_window_start, warn_spikes_beyond_the_cap,
                                 warn_unread_record_settings, window_without_signal)
from neural_mi.data.arrays import placed
from neural_mi.data.check import refuse_values_that_are_not_finite
from neural_mi.defaults import default_of
from neural_mi.devices import check_device, storage_device
from neural_mi.messages import signal_name
from neural_mi.places import Place, name_error
from neural_mi.repeats import groups_repeats


def _width(data):
    """The size of the last axis of the windows of a stream: a tuple of sizes for the pair
    ``(rest of X, conditioning set)``, ``None`` when the stream is absent."""
    if data is None:
        return None
    if isinstance(data, tuple):
        return tuple(d.shape[-1] for d in data)
    return data.shape[-1]


def _is_pair(signal) -> bool:
    """Whether a signal is the pair of the rows of a joint term (:func:`_width`): a tuple of tensors of two or more
    axes. The two parts can have different numbers of channels. Any other tuple gives the result of its array."""
    return isinstance(signal, tuple) and bool(signal) and all(
        torch.is_tensor(part) and part.ndim > 1 for part in signal)


class PreparedRows:
    """The rows of a row plan at offset 0, as :func:`create_dataset` returns them.

    ``stream(name).data`` holds the windows of one stream, of shape ``(n_windows, n_channels, width)``.
    ``x_data`` and ``y_data`` are the windows of the first two streams. ``x_window_width`` and
    ``y_window_width`` are the sizes of their last axis. What that axis counts depends on the processor:
    the samples of a continuous window, the categories or the categories times the samples of a
    categorical window, the spike slots or the bins of a spike window. ``window_times`` holds the start of
    each window in the unit of the window, or ``None`` for rows that were passed in built.
    ``n_windows_built``, ``n_windows_retained`` and ``retained_window_fraction`` say how many windows the grid held,
    how many of them every stream is valid on and their share. ``plan`` is the row plan itself, and
    ``plan.build()`` gives the dataset that the ``Trainer`` trains on.
    """

    def __init__(self, plan: RowPlan, device=None, dataset_device=None):
        rows = plan.rows()
        target = storage_device(device, dataset_device)
        self.plan = plan
        self._streams = OrderedDict((name, Stream(placed(window, target), None, None, {}))
                                    for name, window in rows['windows'].items())
        self._n = len(rows['times'])
        self.window_times = None if plan.route == 'rows' else np.asarray(rows['times'], dtype=float)
        self.n_windows_built, self.n_windows_retained, self.retained_window_fraction = (
            rows['retention'] or (self._n, self._n, 1.0))

    @property
    def stream_names(self) -> Tuple[str, ...]:
        """The names of the streams, in order."""
        return tuple(self._streams)

    def stream(self, name: str) -> Optional[Stream]:
        """The rows of one stream, as a stream whose ``data`` holds its windows, or ``None`` when there is no
        stream of that name."""
        return self._streams.get(name)

    def _data(self, position: int):
        streams = list(self._streams.values())
        return streams[position].data if position < len(streams) else None

    @property
    def x_data(self):
        return self._data(0)

    @property
    def y_data(self):
        return self._data(1)

    @property
    def x_window_width(self):
        return _width(self.x_data)

    @property
    def y_window_width(self):
        return _width(self.y_data)

    def __len__(self) -> int:
        return self._n


def _named_keywords(function):
    """Refuse a keyword that ``function`` does not take with the rule on names (``places.name_error``), as the
    named functions of a call do."""
    parameters = tuple(inspect.signature(function).parameters)
    place = Place("create_dataset() takes no `{name}`.", parameters,
                  "help(neural_mi.data.create_dataset) lists its arguments.")

    @functools.wraps(function)
    def checked(*args, **kwargs):
        for keyword in kwargs:
            if keyword not in parameters:
                raise name_error(place, keyword)
        return function(*args, **kwargs)
    return checked


@groups_repeats
@_named_keywords
def create_dataset(x, y=None, *, window_size=None, step_size=None, step_fraction=None,
                   device=None, dataset_device=None, keep_every_window=False) -> 'PreparedRows':
    """Build the rows of one, two or any number of signals on the row plan that an estimate trains on.

    The function takes the signals and the window as an estimate takes them. An array of one dimension is one channel.
    A list, a tuple and a table of pandas give the rows of the array of their numbers. A signal is a record of its
    kind (:class:`~neural_mi.Continuous`, :class:`~neural_mi.Spikes`, :class:`~neural_mi.Categorical`), a plain array
    of one or two dimensions that the window cuts, or rows built already:

    .. code-block:: python

        rows = create_dataset(nmi.Spikes(spikes, bin_size=0.01), nmi.Continuous(pos, timestamps=pos_t),
                              window_size=0.1)

    A mapping in place of ``x`` gives any number of named signals:

    .. code-block:: python

        create_dataset({'x': nmi.Spikes(spikes, bin_size=0.1),
                        'y': nmi.Continuous(pos, timestamps=pos_t),
                        'w': nmi.Categorical(labels, timestamps=pos_t)}, window_size=1.0)

    Every signal lands on one grid, and a window survives only where all of them have data. The rows are those of
    the row plan of an estimate (:class:`~neural_mi.data.plan.RowPlan`) with the default of every group. The plan
    cuts signals on regular clocks that start and step together by sample number. It places every other set of
    signals on one grid in time, and also a set in which one signal needs that grid
    (:attr:`~neural_mi.data.plan.RowPlan.route`). The default call moves its windows
    (``use_random_window_offset=True``) where a step leaves an offset other than 0, so such a plan keeps one step at
    the end of the recording for the offsets. A call with other settings of its rows can build other rows, such as one
    window more under ``Training(use_random_window_offset=False)``.

    Parameters
    ----------
    x, y : signal or mapping
        The signals, or a mapping from a name to a signal in place of ``x``.
    window_size, step_size, step_fraction : number, optional
        The window of the call, as for :func:`neural_mi.mi`.
    keep_every_window : bool, optional
        ``True`` keeps every window of the grid, so that the grid stays evenly spaced, as the quantities defined by
        time offsets need. A window of a continuous signal without a sample of its own is then NaN, and
        ``plan.rows()['missing']`` marks it. The default keeps only the windows that every signal is valid on.
    device, dataset_device
        ``dataset_device='auto'`` stores the rows on the compute device ``device``. The default keeps them on the
        CPU.

    Returns
    -------
    PreparedRows
        The rows of every signal (``stream(name).data``), the first two also as ``x_data`` and ``y_data``, and the
        number of windows that the grid held and kept.
    """
    window = {key: value for key, value in (('window_size', window_size), ('step_size', step_size),
                                            ('step_fraction', step_fraction)) if value is not None}
    check_window(window, place=lambda key: f"create_dataset({key}=...)", takes_lists=False)
    check_device("create_dataset(device=...)", device)
    check_device("create_dataset(dataset_device=...)", dataset_device, ('auto',))
    if isinstance(x, Mapping):
        if y is not None:
            raise ValueError("create_dataset received a mapping of signals and a second signal `y`. Put every signal "
                             "in the mapping, or pass the two signals as x and y.")
        signals = OrderedDict(x)
    else:
        signals = OrderedDict([('x', x)] + ([('y', y)] if y is not None else []))
    if not signals:
        raise ValueError("create_dataset needs at least one signal.")
    refuse_step_without_window(window)
    entries = OrderedDict()
    for name, signal in signals.items():
        if _is_pair(signal):
            entries[name] = (signal, None, None, None)
            continue
        signal = read_signal(name, signal)
        entry = signal_entry(signal, window, where=f"nmi.{type(signal).__name__}() of {signal_name(name)}")
        if entry is None:
            entry = (signal, None, None, None)
        elif 'window_size' not in window:
            raise record_without_window(signal_name(name), signal, 'create_dataset')
        refuse_no_data(signal_name(name), entry[0])
        entries[name] = entry
    if window and not any(entry[2] is not None for entry in entries.values()):
        raise window_without_signal(window)
    # The rows of a call with the default of every group. A windowed estimate moves its windows by default. The
    # grid of a quantity over time keeps every window and moves none.
    return _prepared_rows(entries, keep_every_window=keep_every_window, device=device,
                          dataset_device=dataset_device,
                          shift=not keep_every_window and bool(default_of('use_random_window_offset')))


def _prepared_rows(entries, *, keep_every_window=False, device=None, dataset_device=None,
                   shift: bool = False, in_single_precision: bool = True,
                   over_time: bool = False) -> 'PreparedRows':
    """The rows of the streams ``entries``, each ``(data, clock, processor, settings)``, on one row plan: what
    create_dataset does once it has read the signals. The rows of a quantity over time are built the same way
    from the records of the call (:func:`prepared_rows`), whose settings are resolved already, so they are not
    resolved again. ``shift`` says that the windows move each epoch, so that the plan keeps one step at its end.
    ``in_single_precision=False`` gives the windows of a continuous stream the type of floats that keeps every
    value of the caller (:class:`neural_mi.data.plan.RowPlan`). ``over_time`` says that the rows are the grid of a
    quantity over time. The quantity cuts its rows from this grid and warns about the filled values of those rows
    (:func:`neural_mi.analysis.estimate.report_offset_rows`). The engine warns about the settings of its records that
    no part of the call reads and about the first interval of their time stamps."""
    records = all(isinstance(entry, Stream) for entry in entries.values())
    if len(entries) > 1:
        check_clocks(OrderedDict((name, (s.data, s.time, s.processor, s.params)) for name, s in entries.items())
                     if records else entries, signal_name)
    streams = OrderedDict(entries) if records else resolve_streams(entries)
    refuse_values_that_are_not_finite(streams)
    plan = RowPlan(streams, shift=shift, keep_every_window=keep_every_window,
                   in_single_precision=in_single_precision, over_time=over_time)
    if not over_time:
        # A wrong time stamp can leave a call without a row, so this warning comes before the rows are built.
        warn_first_interval([plan])
    prepared = PreparedRows(plan, device=device, dataset_device=dataset_device)
    report_dropped(plan.rows())
    if not over_time:
        warn_filled(plan)
        warn_unread_record_settings([plan])
    warn_long_bins(plan, over_time)
    say_label_numbers(plan)
    warn_labels_off_clock(plan)
    warn_spikes_at_window_start(plan)
    warn_spikes_beyond_the_cap(plan)
    say_unread_samples(plan)
    return prepared


# The rows of streams that the library describes itself, as those of a quantity over time
# (neural_mi.data.offsets.grid_rows).
prepared_rows = groups_repeats(_prepared_rows)
