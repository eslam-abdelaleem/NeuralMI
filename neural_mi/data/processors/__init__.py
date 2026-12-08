# neural_mi/data/processors/__init__.py
"""The processors and what each one is.

A processor reads the raw data of a stream and builds its windows of rows. ``PROCESSORS`` holds one record for
each processor. The record holds the settings that the processor takes with their defaults, whether its samples
sit on a regular clock, and its forms. A form is one dataset class that builds the rows, together with the kind
of rows that it gives and with how ``input_scaling='auto'`` scales them. The spike processor has two forms. Its
setting ``bin_size`` chooses between them. Each other processor has one form.

Every part of the library that needs to know what a processor is reads its record. ``create_single_dataset``
builds the dataset of a stream with the class of its form. The row plan unfolds only streams on a regular clock.
The encoders scale each stream as the kind of its rows asks.

The defaults of the settings are written in ``neural_mi.defaults.PROCESSOR_DEFAULTS``, because the dataset
classes read them there for the defaults of their own arguments. This module imports the dataset classes, so the
classes cannot import their defaults from here.
"""
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from neural_mi.data.processors.binned import BinnedSpikeDataset
from neural_mi.data.processors.categorical import CategoricalWindowDataset
from neural_mi.data.processors.continuous import ContinuousWindowDataset
from neural_mi.data.processors.spikes import SpikeWindowDataset
from neural_mi.defaults import PROCESSOR_DEFAULTS, processor_setting, setting
from neural_mi.messages import user_stacklevel


@dataclass(frozen=True)
class Form:
    """One way in which a processor builds the rows of a stream.

    ``dataset`` is the class that builds the rows from a stream with every setting of its processor.
    ``settings`` names the settings that the class reads. ``kind`` is the kind of rows that the class gives.
    ``scaling`` is how ``input_scaling='auto'`` scales these rows (``SCALING_OF_KIND``). ``chosen_by`` names
    the setting that chooses the form when the setting is set.
    """
    dataset: type
    settings: Tuple[str, ...]
    kind: str
    scaling: Optional[str]
    chosen_by: Optional[str] = None

    def reads(self, settings: Mapping[str, Any]) -> Tuple[str, ...]:
        """The names among ``settings`` that the form reads."""
        return tuple(name for name in settings if name in self.settings)

    def build(self, stream, device=None, data_device='cpu'):
        """The dataset of a stream with every setting of its processor."""
        return self.dataset(stream, device=device, data_device=data_device)


@dataclass(frozen=True)
class Processor:
    """What a processor is.

    ``settings`` holds every setting that the processor takes, with its default. ``regular_clock`` says whether
    the samples of a stream sit on a regular clock, one sample per period. The windows of streams on a regular
    clock can be cut by unfolding their samples (``RowPlan.route``). ``forms`` holds the forms in which the
    processor builds its rows (``Processor.form``). ``warn``, when it is set, gives the warnings of the
    processor about the settings and the time vector of a stream. The streams of a call are resolved once, and
    each stream warns there (``data.plan.resolve_streams``).
    """
    name: str
    settings: Mapping[str, Any]
    regular_clock: bool
    forms: Tuple[Form, ...]
    warn: Optional[Callable[[Mapping[str, Any], Any], None]] = None

    def resolve(self, params: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        """Every setting of the processor, from ``params`` or from its default."""
        return {name: processor_setting(self.name, params, name) for name in self.settings}

    def form(self, settings: Mapping[str, Any]) -> Form:
        """The form that builds the rows under ``settings``. The forms are tried in their order. A form is
        taken when its ``chosen_by`` setting is set or when it has no ``chosen_by``."""
        return next(form for form in self.forms
                    if form.chosen_by is None or settings.get(form.chosen_by) is not None)

    def unread(self, settings: Mapping[str, Any]) -> Tuple[str, ...]:
        """The settings that another form reads and the form chosen under ``settings`` does not, in the order
        of the settings of the processor. The setting that chooses a form is left out."""
        chosen = self.form(settings)
        read = set(chosen.reads(self.settings))
        others = {name for form in self.forms if form is not chosen for name in form.reads(self.settings)
                  if name != form.chosen_by}
        return tuple(name for name in self.settings if name in others and name not in read)


# The spike processor has two forms, and each reads only some of its settings (Processor.unread). A value
# that differs from the default counts as given by the caller, because run() fills in the defaults before the
# data is built.
def _warn_spike_stream(s: Mapping[str, Any], time) -> None:
    """Warn about what the spike processor does not read of a stream: the settings that only the other form
    reads, when they differ from their defaults, and a time vector. Neither form reads a time vector."""
    binned = s['bin_size'] is not None
    given = [n for n in PROCESSORS['spike'].unread(s) if s[n] != PROCESSOR_DEFAULTS['spike'][n]]
    if given:
        names = ', '.join(given)
        verb, pronoun = ('are', 'They') if len(given) > 1 else ('is', 'It')
        if binned:
            advice = (f"With bin_size the processor bins the spikes into counts and reads {'none of them' if len(given) > 1 else 'it'}. "
                      f"{pronoun} {verb} read only without bin_size, where each window holds the spike times. "
                      f"Remove {'them' if len(given) > 1 else 'it'} or remove bin_size.")
        else:
            advice = (f"Without bin_size the processor keeps the spike times and bins nothing. "
                      f"{pronoun} {verb} read only with bin_size. "
                      f"Remove {'them' if len(given) > 1 else 'it'} or set bin_size.")
        warnings.warn(f"Spike processor settings given but not used: {names}. {advice}",
                      UserWarning, stacklevel=user_stacklevel())
    if time is not None:
        warnings.warn("A time vector was given for a spike stream and is not read. A spike stream needs none, "
                      "because its values are the spike times. Remove the time vector of this stream.",
                      UserWarning, stacklevel=user_stacklevel())


# Silence is only discarded on the spike side. drop_empty_windows leaves the windows of a continuous partner
# alone, and a window that reaches into a hole of the continuous partner is dropped. A timestamped continuous
# variable therefore keeps masking stretches that were not observed, while the silent windows of a spike stream
# can be kept as data.
PROCESSORS = {processor.name: processor for processor in (
    Processor('continuous', PROCESSOR_DEFAULTS['continuous'], regular_clock=True,
              forms=(Form(ContinuousWindowDataset, ('sample_rate', 'period_tolerance', 'gap_multiple',
                                                    'bridged_share', 'interpolation_method'),
                          kind='continuous', scaling='channel'),)),
    Processor('spike', PROCESSOR_DEFAULTS['spike'], regular_clock=False,
              forms=(Form(BinnedSpikeDataset, ('n_seconds', 'bin_size', 'normalize_bins', 'drop_empty_windows'),
                          kind='spike_counts', scaling='counts', chosen_by='bin_size'),
                     Form(SpikeWindowDataset, ('max_spikes_per_window', 'n_seconds', 'no_spike_value',
                                               'exclude_bursty_neurons', 'burst_threshold_multiplier',
                                               'drop_empty_windows', 'warn_window_start_spike_fraction_above',
                                               'start_pad_fraction'),
                          kind='spike_times', scaling='times')),
              warn=_warn_spike_stream),
    Processor('categorical', PROCESSOR_DEFAULTS['categorical'], regular_clock=True,
              forms=(Form(CategoricalWindowDataset, ('sample_rate', 'min_coverage_fraction', 'encoding',
                                                     'max_encoding_width'),
                          kind='categorical', scaling=None),)),
)}

# How input_scaling='auto' scales the rows of each kind (stream_scaling). It uses one scale per unit. The
# channels of a continuous stream, or of rows passed in built already, can each be a different quantity.
# 'channel' therefore centres each channel by its own mean and scales it by its own spread. Every channel of a
# spike stream has the same unit, so the stream takes one scale and a quiet neuron stays quiet. 'counts'
# centres each channel of spike counts and divides it by the spread of the whole stream. 'times' divides the
# spike times by their root mean square and leaves the padding where it is. A categorical stream is encoded as
# one-hot vectors or as probabilities. This encoding has no unit to remove, so its rows are left as they are.
# Rows that mix streams of different kinds ('mixed') are left as they are too.
SCALING_OF_KIND = {**{form.kind: form.scaling for processor in PROCESSORS.values() for form in processor.forms},
                   'mixed': None}


def regular_clock(processor: Optional[str]) -> bool:
    """Whether the samples of a stream read by ``processor`` sit on a regular clock. A stream without a
    processor has rows built already and no clock."""
    return processor in PROCESSORS and PROCESSORS[processor].regular_clock


def stream_kind_of(processor: Optional[str], params: Optional[Dict[str, Any]] = None) -> str:
    """The kind of rows a stream gives its encoder: the kind of the form that its processor takes under
    ``params`` (:meth:`Processor.form`). A stream without a processor gives the rows that were passed in built
    already. These count as continuous rows, as do the rows of a processor that ``PROCESSORS`` does not
    declare."""
    record = PROCESSORS.get(processor)
    return record.form(params or {}).kind if record is not None else 'continuous'


# The values of input_scaling. 'auto' scales each stream as the kind of its rows asks. 'none' leaves
# every input as it is.
INPUT_SCALINGS = ('auto', 'none')


def stream_scaling(input_scaling: Optional[str], kind: Optional[str]) -> Optional[str]:
    """How an encoder scales the rows of a stream of ``kind`` (:func:`stream_kind_of`): under
    ``input_scaling='auto'`` as :data:`SCALING_OF_KIND` says, and under ``'none'`` not at all."""
    if input_scaling != 'auto':
        return None
    return SCALING_OF_KIND[kind or 'continuous']


def scaled_streams(params: Dict[str, Any], kinds: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    """How the encoders scale each stream of ``kinds``, a stream's name to its kind, under the
    ``input_scaling`` of ``params`` (:func:`stream_scaling`)."""
    mode = setting(params, 'input_scaling')
    return {name: stream_scaling(mode, kind) for name, kind in kinds.items()}


def side_scaling(params: Dict[str, Any], x_streams=('x',), y_stream: str = 'y'
                 ) -> Tuple[Tuple[Optional[str], ...], Optional[str]]:
    """How a network scales each part of its X input, read from the streams ``x_streams``, and its Y
    input, read from ``y_stream``: as :func:`neural_mi.run` decided for every stream
    (``_scaled_streams``), or else as the processors in ``params`` give, Y reading with X's when it has
    none of its own."""
    decided = params.get('_scaled_streams')
    if decided is None:
        kind_x = stream_kind_of(params.get('processor_type_x'), params.get('processor_params_x'))
        kind_y = (stream_kind_of(params.get('processor_type_y'), params.get('processor_params_y'))
                  if params.get('processor_type_y') else kind_x)
        decided = scaled_streams(params, {'x': kind_x, 'w': kind_x, 'y': kind_y})

    def scaling(names) -> Optional[str]:
        # A part built from several streams (a conditioning past of Y and W) is scaled as they are when they
        # agree, and left as it is when they do not.
        modes = {decided.get(name, decided.get('x')) for name in ((names,) if isinstance(names, str) else names)}
        return modes.pop() if len(modes) == 1 else None
    return tuple(scaling(names) for names in x_streams), scaling(y_stream)


def create_single_dataset(stream, device=None, data_device='cpu'):
    """The windower of one stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`),
    from the form of its processor that its settings choose. ``data_device='auto'`` stores the windows on the
    compute device ``device``."""
    return PROCESSORS[stream.processor].form(stream.params).build(stream, device=device, data_device=data_device)
