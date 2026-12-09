# neural_mi/data/create.py
"""The rows of a call without training: ``create_dataset``.

``create_dataset`` builds the row plan of its streams (:class:`~neural_mi.data.plan.RowPlan`), the plan
that ``run()`` trains on, and returns its rows at offset 0 as :class:`PreparedRows`. A user reads in them
the width of a window, the number of windows and the share of the windows that a call keeps.
"""
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from typing import Optional, Tuple

import numpy as np

from neural_mi.data.plan import (RowPlan, Stream, refuse_spike_times, report_dropped, resolve_streams,
                                 signal_entry, warn_spikes_at_window_start)
from neural_mi.data.processors import regular_clock
from neural_mi.data.arrays import storage_device
from neural_mi.messages import user_stacklevel
from neural_mi.repeats import groups_repeats


def _width(data):
    """The size of the last axis of the windows of a stream: a tuple of sizes for the pair
    ``(rest of X, conditioning set)``, ``None`` when the stream is absent."""
    if data is None:
        return None
    if isinstance(data, tuple):
        return tuple(d.shape[-1] for d in data)
    return data.shape[-1]


def _moved(data, device):
    if isinstance(data, tuple):
        return tuple(d.to(device) for d in data)
    return data.to(device)


class PreparedRows:
    """The rows of a row plan at offset 0, as :func:`create_dataset` returns them.

    ``stream(name).data`` holds the windows of one stream, of shape ``(n_windows, n_channels, width)``.
    ``x_data`` and ``y_data`` are the windows of the first two streams. ``x_window_width`` and
    ``y_window_width`` are the sizes of their last axis. What that axis counts depends on the processor:
    the samples of a continuous window, the categories or the categories times the samples of a
    categorical window, the spike slots or the bins of a spike window. ``window_times`` holds the start of
    each window in the unit of the window, or ``None`` for rows that were passed in built.
    ``n_windows_built``, ``n_windows_retained`` and ``window_retention`` say how many windows the grid held,
    how many of them every stream is valid on and their share. ``plan`` is the row plan itself, and
    ``plan.build()`` gives the dataset that the ``Trainer`` trains on.
    """

    def __init__(self, plan: RowPlan, device=None, data_device='cpu'):
        rows = plan.rows()
        target = storage_device(device, data_device)
        self.plan = plan
        self._streams = OrderedDict((name, Stream(_moved(window, target), None, None, {}))
                                    for name, window in rows['windows'].items())
        self._n = len(rows['times'])
        self.window_times = None if plan.route == 'rows' else np.asarray(rows['times'], dtype=float)
        self.n_windows_built, self.n_windows_retained, self.window_retention = (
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


@groups_repeats
def create_dataset(x, y=None, *, window_size=None, step_size=None, step_fraction=None,
                   device=None, data_device='cpu', validate_windows=True) -> 'PreparedRows':
    """Build the rows of one, two or any number of signals on the row plan that an estimate trains on.

    The function takes the signals and the window as an estimate takes them. A signal is a record of its kind
    (:class:`~neural_mi.Continuous`, :class:`~neural_mi.Spikes`, :class:`~neural_mi.Categorical`), a plain array of
    one or two dimensions that the window cuts, or rows built already:

    .. code-block:: python

        rows = create_dataset(nmi.Spikes(spikes, bin_size=0.01), nmi.Continuous(pos, timestamps=pos_t),
                              window_size=0.1)

    A mapping in place of ``x`` gives any number of named signals:

    .. code-block:: python

        create_dataset({'x': nmi.Spikes(spikes, bin_size=0.1),
                        'y': nmi.Continuous(pos, timestamps=pos_t),
                        'w': nmi.Categorical(labels, timestamps=pos_t)}, window_size=1.0)

    Every signal lands on one grid, and a window survives only where all of them have data. The rows are those of
    the row plan of an estimate (:class:`~neural_mi.data.plan.RowPlan`). Signals on a regular clock that start
    together are cut by sample number. Every other set of signals is placed on one grid in time. A call that shifts
    its windows (``shift_windows=True``, the default) keeps one step at the end of the recording for the shifts, so
    its plan can hold one window less.

    Parameters
    ----------
    x, y : signal or mapping
        The signals, or a mapping from a name to a signal in place of ``x``.
    window_size, step_size, step_fraction : number, optional
        The window of the call, as for :func:`neural_mi.mi`.
    validate_windows : bool, optional
        Keep only the windows every signal is valid on. ``False`` keeps every window of the grid, so that the grid
        stays evenly spaced, as the quantities defined by time offsets need. A window of a continuous signal without
        a sample of its own is then NaN, and ``plan.rows()['missing']`` marks it.
    device, data_device
        ``data_device='auto'`` stores the rows on the compute device ``device``. The default keeps them on the CPU.

    Returns
    -------
    PreparedRows
        The rows of every signal (``stream(name).data``), the first two also as ``x_data`` and ``y_data``, and the
        number of windows that the grid held and kept.
    """
    window = {key: value for key, value in (('window_size', window_size), ('step_size', step_size),
                                            ('step_fraction', step_fraction)) if value is not None}
    if isinstance(x, Mapping):
        if y is not None:
            raise ValueError("create_dataset received a mapping of signals and a second signal `y`. Put every signal "
                             "in the mapping, or pass the two signals as x and y.")
        signals = OrderedDict(x)
    else:
        signals = OrderedDict([('x', x)] + ([('y', y)] if y is not None else []))
    if not signals:
        raise ValueError("create_dataset needs at least one signal.")
    for name, signal in signals.items():
        if isinstance(signal, str):
            raise ValueError(f"The signal {name!r} is the string {signal!r}. A signal is array-like (a list, a numpy "
                             f"array or a torch.Tensor) or a record of its kind, as in nmi.Continuous(data).")
    entries = OrderedDict()
    for name, signal in signals.items():
        entry = signal_entry(signal, window)
        if entry is None:
            refuse_spike_times(name, signal)
            entry = (signal, None, None, None)
        elif 'window_size' not in window:
            raise ValueError(f"The rows of the signal {name!r}, {signal!r}, are cut by the window of the call, and "
                             f"the call has no window_size. Pass window_size=... to create_dataset.")
        entries[name] = entry
    if window and not any(entry[2] is not None for entry in entries.values()):
        raise ValueError("window_size cuts the rows of a raw signal. Every signal of this call holds rows that are "
                         "built already, so the window has no signal to cut.")
    return _prepared_rows(entries, validate_windows=validate_windows, device=device, data_device=data_device,
                          where=lambda name: (f"nmi.{type(signals[name]).__name__}() of {name!r}"
                                              if hasattr(signals[name], 'kind') else f"the window of {name!r}"))


def _prepared_rows(entries, *, validate_windows=True, device=None, data_device='cpu', where=None) -> 'PreparedRows':
    """The rows of the streams ``entries``, each ``(data, clock, processor, settings)``, on one row plan: what
    create_dataset does once it has read the signals. The rows of a quantity over time are built the same way
    (:func:`prepared_rows`)."""
    if len(entries) > 1:
        _warn_on_mixed_units(entries)
    streams = resolve_streams(entries, inheriting=(), where=where or (lambda name: f"the settings of {name!r}"))
    plan = RowPlan(streams, keep_every_window=not validate_windows)
    prepared = PreparedRows(plan, device=device, data_device=data_device)
    report_dropped(plan.rows())
    warn_spikes_at_window_start(plan)
    return prepared


# The rows of streams that the library describes itself, as those of a quantity over time
# (neural_mi.data.offsets.grid_rows).
prepared_rows = groups_repeats(_prepared_rows)


def _warn_on_mixed_units(entries):
    """Warn when a spike signal meets a signal on a regular grid in another unit.

    Spike times are in seconds. A continuous or a categorical signal without ``timestamps`` and without a
    ``sample_rate`` counts samples. Every signal shares one grid, which combines their extents by their plain
    numbers, so a mismatch destroys the alignment. A continuous recording of 20000 samples against spike times of 40
    seconds keeps only the samples 0 to 40 of the continuous signal. A time vector puts a signal in real time, as a
    ``sample_rate`` does.
    """
    spikes = [name for name, entry in entries.items() if entry[2] == 'spike']
    if not spikes:
        return
    for name, (_, time, kind, params) in entries.items():
        if not regular_clock(kind) or time is not None or (params or {}).get('sample_rate'):
            continue
        warnings.warn(
            f"The spike times of {', '.join(spikes)} are in seconds. The {kind} signal {name!r} has no clock, so it "
            f"counts samples. The windows of the signals may then cover different times and make the alignment "
            f"meaningless. Give {name!r} timestamps or a sample_rate, as in nmi.Continuous(data, sample_rate=...).",
            UserWarning, stacklevel=user_stacklevel()
        )
