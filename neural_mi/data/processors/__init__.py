# neural_mi/data/processors/__init__.py
"""The processors and what each one is.

A processor reads the raw data of a stream and builds its windows of rows. ``PROCESSORS`` holds one record for
each processor. The record holds the settings that the processor takes with their defaults, whether its samples
sit on a regular clock, and its forms. A form is one dataset class that builds the rows, together with the kind
of rows that it gives and with how ``use_input_scaling=True`` scales them. The spike processor has two forms. Its
setting ``bin_size`` chooses between them. Each other processor has one form.

Every part of the library that needs to know what a processor is reads its record. ``create_single_dataset``
builds the dataset of a stream with the class of its form. The row plan unfolds only streams on a regular clock.
The encoders scale each stream as the kind of its rows asks.

The defaults of the settings are written in ``neural_mi.defaults.PROCESSOR_DEFAULTS``. A record of a processor
takes its settings from there, and the dataset classes read every setting from ``stream.params``, the settings of
the stream with its defaults resolved.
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

# The names that the rest of the library takes from the processors. No page documents the package for a user.
__all__ = ['PROCESSORS', 'create_single_dataset', 'builds_its_rows', 'stream_kind_of', 'stream_scaling',
           'scaled_streams', 'side_scaling', 'regular_clock', 'BinnedSpikeDataset', 'CategoricalWindowDataset',
           'ContinuousWindowDataset', 'SpikeWindowDataset']


@dataclass(frozen=True)
class Form:
    """One way in which a processor builds the rows of a stream.

    ``dataset`` is the class that builds the rows from a stream with every setting of its processor.
    ``settings`` names the settings that the class reads. ``kind`` is the kind of rows that the class gives.
    ``scaling`` is how ``use_input_scaling=True`` scales these rows (``SCALING_OF_KIND``). ``chosen_by`` names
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

    def build(self, stream):
        """The dataset of a stream with every setting of its processor."""
        return self.dataset(stream)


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
    warn: Optional[Callable[[Mapping[str, Any], Any, frozenset], None]] = None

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


# The spike processor has two forms, and each reads only some of its settings (Processor.unread). The record of a
# signal holds the settings that the caller wrote, so a setting written at its default value counts as given.
def _warn_spike_stream(s: Mapping[str, Any], time, written: frozenset = frozenset()) -> None:
    """Warn about what the spike processor does not read of a stream: the settings that only the other form
    reads, when the caller wrote them in the record (``written``), also at their default value."""
    binned = s['bin_size'] is not None
    given = [n for n in PROCESSORS['spike'].unread(s) if n in written]
    if given:
        names = ', '.join(given)
        verb, pronoun = ('are', 'They') if len(given) > 1 else ('is', 'It')
        if binned:
            advice = (f"With bin_size a window holds the counts of its bins, so nmi.Spikes() "
                      f"{'reads none of them' if len(given) > 1 else 'does not read it'}. "
                      f"{pronoun} {verb} read only without bin_size, where each window holds the spike times. "
                      f"Remove {'them' if len(given) > 1 else 'it'} or remove bin_size.")
        else:
            advice = (f"Without bin_size a window holds the spike times and bins nothing. "
                      f"{pronoun} {verb} read only with bin_size. "
                      f"Remove {'them' if len(given) > 1 else 'it'} or set bin_size.")
        warnings.warn(f"Settings of nmi.Spikes() given but not used: {names}. {advice}",
                      UserWarning, stacklevel=user_stacklevel())


# Silence is only discarded on the spike side. drop_empty_windows leaves the windows of a continuous partner
# alone, and a window that reaches into a hole of the continuous partner is dropped. A timestamped continuous
# variable therefore keeps masking stretches that were not observed, while the silent windows of a spike stream
# can be kept as data.
PROCESSORS = {processor.name: processor for processor in (
    Processor('continuous', PROCESSOR_DEFAULTS['continuous'], regular_clock=True,
              forms=(Form(ContinuousWindowDataset, ('sample_rate', 'warn_period_deviation_above', 'gap_factor',
                                                    'warn_bridged_fraction_above', 'interpolation_method'),
                          kind='continuous', scaling='channel'),)),
    Processor('spike', PROCESSOR_DEFAULTS['spike'], regular_clock=False,
              forms=(Form(BinnedSpikeDataset, ('duration', 'bin_size', 'convert_counts_to_rates', 'drop_empty_windows'),
                          kind='spike_counts', scaling='counts', chosen_by='bin_size'),
                     Form(SpikeWindowDataset, ('max_spikes_per_window', 'duration', 'padding_value',
                                               'drop_bursty_neurons', 'burst_factor',
                                               'drop_empty_windows', 'warn_window_start_spike_fraction_above',
                                               'start_pad_fraction'),
                          kind='spike_times', scaling='times')),
              warn=_warn_spike_stream),
    Processor('categorical', PROCESSOR_DEFAULTS['categorical'], regular_clock=True,
              forms=(Form(CategoricalWindowDataset, ('sample_rate', 'min_coverage_fraction', 'encoding_method',
                                                     'reading_method', 'warn_encoding_width_above'),
                          kind='categorical', scaling=None),)),
)}

# How use_input_scaling=True scales the rows of each kind (stream_scaling). It uses one scale per unit. The
# channels of a continuous stream, or of rows passed in built already, can each be a different quantity.
# 'channel' therefore centres each channel by its own mean and scales it by its own spread. Every channel of a
# spike stream has the same unit, so the stream takes one scale and a quiet neuron stays quiet. 'counts'
# centres each channel of spike counts and divides it by the spread of the whole stream. 'times' divides the
# spike times by their root mean square and leaves the padding where it is. A categorical stream is encoded as
# one-hot vectors, as probabilities or as the number of the labels of each category in each slot. Such an encoding
# has no unit to remove, so its rows are left as they are. Rows that mix streams of different kinds ('mixed') are
# left as they are too.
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


def builds_its_rows(processor: Optional[str], data) -> bool:
    """Whether the processor of a stream builds its rows itself: a processor whose rows are not continuous
    (:func:`stream_kind_of`), or spike times passed without a processor, which count as a spike stream."""
    return stream_kind_of(processor) != 'continuous' or isinstance(data, list)


def stream_scaling(use_input_scaling: Optional[bool], kind: Optional[str]) -> Optional[str]:
    """How an encoder scales the rows of a stream of ``kind`` (:func:`stream_kind_of`): under
    ``use_input_scaling=True`` as :data:`SCALING_OF_KIND` says, and under ``False`` not at all."""
    if not use_input_scaling:
        return None
    return SCALING_OF_KIND[kind or 'continuous']


def scaled_streams(params: Dict[str, Any], kinds: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    """How the encoders scale each stream of ``kinds``, a stream's name to its kind, under the
    ``use_input_scaling`` of ``params`` (:func:`stream_scaling`)."""
    mode = setting(params, 'use_input_scaling')
    return {name: stream_scaling(mode, kind) for name, kind in kinds.items()}


def side_scaling(params: Dict[str, Any], x_streams=('x',), y_stream: str = 'y'
                 ) -> Tuple[Tuple[Optional[str], ...], Optional[str]]:
    """How a network scales each part of its X input, read from the streams ``x_streams``, and its Y
    input, read from ``y_stream``: as the call decided for every stream from its record (``_scaled_streams``,
    :func:`neural_mi.engine._estimate`). Settings without that decision scale no input."""
    decided = params.get('_scaled_streams') or {}

    def scaling(names) -> Optional[str]:
        # A part built from several streams (a conditioning past of Y and W) is scaled as they are when they
        # agree, and left as it is when they do not.
        modes = {decided.get(name, decided.get('x')) for name in ((names,) if isinstance(names, str) else names)}
        return modes.pop() if len(modes) == 1 else None
    return tuple(scaling(names) for names in x_streams), scaling(y_stream)


def create_single_dataset(stream):
    """The windower of one stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`),
    from the form of its processor that its settings choose."""
    return PROCESSORS[stream.processor].form(stream.params).build(stream)
