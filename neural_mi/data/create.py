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

from neural_mi.data.plan import RowPlan, Stream, report_dropped, resolve_streams, warn_spikes_at_window_start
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
def create_dataset(x_data, y_data=None,
                   x_time=None, y_time=None,
                   processor_type_x=None, processor_params_x=None,
                   processor_type_y=None, processor_params_y=None,
                   device=None, data_device='cpu', validate_windows=True) -> 'PreparedRows':
    """Build the rows of one, two or any number of streams on the row plan that ``run()`` trains on.

    The two-argument form takes ``x_data``/``y_data`` with their own
    ``processor_type_*``/``processor_params_*``. Y without a processor or
    settings of its own reads with X's. Passing a mapping as the first argument
    builds that many named streams:

    .. code-block:: python

        create_dataset(OrderedDict((
            ('x', dict(data=spikes, processor_type='spike',
                       processor_params={'window_size': 1.0, 'bin_size': 0.1})),
            ('y', dict(data=pos, time=pos_t, processor_type='continuous',
                       processor_params={'window_size': 1.0})),
            ('w', dict(data=labels, time=pos_t, processor_type='categorical',
                       processor_params={'window_size': 1.0})),
        )))

    The mapping form is what a third stream needs. Every stream lands on one
    grid, and a window survives only where all of them have data. The rows are
    those of the row plan of ``run()`` (:class:`~neural_mi.data.plan.RowPlan`).
    Streams on a regular clock that start together are cut by sample number.
    Every other set of streams is placed on one grid in time. A call that shifts
    its windows (``shift_windows=True``, the default) keeps one step at the end
    of the recording for the shifts, so its plan can hold one window less.

    Parameters
    ----------
    x_data : array-like or mapping
        Raw data for X, or a mapping of named stream specs (see above). With a
        mapping, the remaining ``x_*``/``y_*`` arguments must be left unset.
    validate_windows : bool, optional
        Keep only the windows every stream is valid on. ``False`` keeps every
        window of the grid, so that the grid stays evenly spaced, as the
        quantities defined by time offsets need. A window of a continuous stream
        without a sample of its own is then NaN, and ``plan.rows()['missing']``
        marks it.
    device, data_device
        ``data_device='auto'`` stores the rows on the compute device ``device``.
        The default keeps them on the CPU.

    Returns
    -------
    PreparedRows
        The rows of every stream (``stream(name).data``), the first two also as
        ``x_data`` and ``y_data``, and the number of windows that the grid held
        and kept.
    """
    if isinstance(x_data, Mapping):
        if any(v is not None for v in (y_data, x_time, y_time, processor_type_x,
                                       processor_params_x, processor_type_y,
                                       processor_params_y)):
            raise ValueError(
                "create_dataset received a mapping of streams and also one of the "
                "x_*/y_* arguments. Put every stream's data, time and processor "
                "settings in the mapping or use the two-argument form."
            )
        specs = OrderedDict(x_data)
        argument_names = {name: f"stream {name!r}" for name in specs}
        pair_form = False
    else:
        specs = _stream_specs_from_pair(x_data, y_data, x_time, y_time,
                                        processor_type_x, processor_params_x,
                                        processor_type_y, processor_params_y)
        argument_names = {'x': 'x_data', 'y': 'y_data'}
        pair_form = True
    if not specs:
        raise ValueError("create_dataset needs at least one stream.")

    # A string is never valid data, and there is one way it reliably gets there:
    # create_dataset's second positional argument is y_data, so the
    # natural-looking create_dataset(x, 'continuous', {...}) passes the processor
    # type as data. Caught here, where the stream's name is known. Further down
    # the code sees an anonymous array and can name neither the argument nor
    # the mistake.
    for name, spec in specs.items():
        if isinstance(spec.get('data'), str):
            hint = ("create_dataset's second positional argument is y_data, so "
                    "create_dataset(x, 'continuous', ...) puts the processor type "
                    "there. Pass it by keyword: create_dataset(x, "
                    "processor_type_x='continuous', processor_params_x={...}).")
            raise ValueError(
                f"{argument_names[name]} was given the string {spec['data']!r} as data. "
                f"Data must be array-like (list, numpy array or torch.Tensor). "
                + (hint if pair_form and name == 'y' else "")
            )

    if len(specs) > 1:
        _warn_on_mixed_units(specs)
    streams = resolve_streams(
        OrderedDict((name, (spec.get('data'), spec.get('time'), spec.get('processor_type'),
                            spec.get('processor_params'))) for name, spec in specs.items()),
        inheriting=('y',) if pair_form else (),
        where=lambda name: f"processor_params_{name}" if pair_form else f"the processor_params of stream {name!r}")
    plan = RowPlan(streams, keep_every_window=not validate_windows)
    prepared = PreparedRows(plan, device=device, data_device=data_device)
    report_dropped(plan.rows(), written='pair' if pair_form else 'mapping')
    warn_spikes_at_window_start(plan)
    return prepared


def _stream_specs_from_pair(x_data, y_data, x_time, y_time,
                            processor_type_x, processor_params_x,
                            processor_type_y, processor_params_y):
    """The two-argument form, as an ordered stream mapping. Y without a processor or settings of its own reads
    with X's when the streams are resolved (:func:`neural_mi.data.plan.resolve_streams`)."""
    specs = OrderedDict()
    specs['x'] = dict(data=x_data, time=x_time, processor_type=processor_type_x,
                      processor_params=processor_params_x)
    if y_data is not None:
        specs['y'] = dict(data=y_data, time=y_time, processor_type=processor_type_y,
                          processor_params=processor_params_y)
    return specs


def _warn_on_mixed_units(specs):
    """Warn when a spike stream meets a regular-grid stream in a different unit.

    'spike' timestamps are always in seconds; 'continuous'/'categorical' default
    to raw sample-index units unless `sample_rate` is given. Every stream shares
    one WindowManager, which combines their extents by plain numeric min/max, so
    a mismatch there destroys the alignment outright: a 20000-sample continuous
    recording against a 40-second spike recording windows only "sample 0 to 40"
    of the continuous side, silently discarding 99.8% of it. An explicit time vector already puts a stream in real time, supplying what `sample_rate` otherwise would.
    """
    spikes = [n for n, spec in specs.items() if spec.get('processor_type') == 'spike']
    if not spikes:
        return
    for name, spec in specs.items():
        kind = spec.get('processor_type')
        if not regular_clock(kind) or spec.get('time') is not None:
            continue
        if not (spec.get('processor_params') or {}).get('sample_rate'):
            warnings.warn(
                f"processor_type mixes 'spike' ({', '.join(spikes)}) with "
                f"'{kind}' on stream {name!r} without a 'sample_rate' on it. "
                f"'spike' timestamps are always in seconds. '{kind}' is in raw "
                f"sample-index units without a sample_rate. The streams' window "
                f"boundaries may then cover different real times and make the "
                f"alignment meaningless. Set {{'sample_rate': ...}} in the processor "
                f"parameters of {name!r} or give it a time vector to put them on a "
                f"shared time unit.",
                UserWarning, stacklevel=user_stacklevel()
            )
