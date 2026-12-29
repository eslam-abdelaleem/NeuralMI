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
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from neural_mi.data.processors.binned import BinnedSpikeDataset
from neural_mi.data.processors.categorical import CategoricalWindowDataset
from neural_mi.data.processors.continuous import ContinuousWindowDataset
from neural_mi.data.processors.spikes import SpikeWindowDataset
from neural_mi.defaults import PROCESSOR_DEFAULTS, processor_setting, setting

# The names that the rest of the library takes from the processors. No page documents the package for a user.
__all__ = ['PROCESSORS', 'create_single_dataset', 'builds_its_rows', 'stream_kind_of', 'stream_scaling',
           'scaled_streams', 'side_scaling', 'regular_clock', 'BinnedSpikeDataset', 'CategoricalWindowDataset',
           'ContinuousWindowDataset', 'SpikeWindowDataset']


@dataclass(frozen=True)
class Form:
    """One way in which a processor builds the rows of a stream.

    ``dataset`` is the class that builds the rows from a stream with every setting of its processor.
    ``settings`` names the settings that a call reads for rows of this form. ``kind`` is the kind of rows that the
    class gives.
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
    processor builds its rows (``Processor.form``).
    """
    name: str
    settings: Mapping[str, Any]
    regular_clock: bool
    forms: Tuple[Form, ...]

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
        of the settings of the processor. The setting that chooses a form is left out. A call warns about those that
        the record of a signal writes (``data.plan.warn_unread_record_settings``)."""
        chosen = self.form(settings)
        read = set(chosen.reads(self.settings))
        others = {name for form in self.forms if form is not chosen for name in form.reads(self.settings)
                  if name != form.chosen_by}
        return tuple(name for name in self.settings if name in others and name not in read)


# Silence is only discarded on the spike side. drop_empty_windows leaves the windows of a continuous partner
# alone, and a window that reaches into a hole of the continuous partner is dropped. A continuous variable with time
# stamps therefore keeps masking stretches that were not observed, while the silent windows of a spike stream
# can be kept as data.
PROCESSORS = {processor.name: processor for processor in (
    Processor('continuous', PROCESSOR_DEFAULTS['continuous'], regular_clock=True,
              forms=(Form(ContinuousWindowDataset, ('sample_rate', 'warn_period_deviation_above', 'gap_factor',
                                                    'warn_bridged_fraction_above', 'interpolation_method',
                                                    'warn_clock_deviation_above'),
                          kind='continuous', scaling='channel'),)),
    Processor('spike', PROCESSOR_DEFAULTS['spike'], regular_clock=False,
              forms=(Form(BinnedSpikeDataset, ('duration', 'bin_size', 'convert_counts_to_rates', 'drop_empty_windows'),
                          kind='spike_counts', scaling='counts', chosen_by='bin_size'),
                     Form(SpikeWindowDataset, ('max_spikes_per_window', 'duration', 'padding_value',
                                               'drop_bursty_neurons', 'burst_factor',
                                               'drop_empty_windows', 'warn_window_start_spike_fraction_above',
                                               'start_pad_fraction'),
                          kind='spike_times', scaling='times'))),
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
# has no unit to remove, so its rows are left as they are.
SCALING_OF_KIND = {form.kind: form.scaling for processor in PROCESSORS.values() for form in processor.forms}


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


def builds_its_rows(processor: Optional[str]) -> bool:
    """Whether the processor of a stream builds its rows itself: a processor whose rows are not continuous
    (:func:`stream_kind_of`)."""
    return stream_kind_of(processor) != 'continuous'


def stream_scaling(use_input_scaling: Optional[bool], kind: Union[str, tuple, None]
                   ) -> Union[str, tuple, None]:
    """How an encoder scales the rows of a stream of ``kind`` (:func:`stream_kind_of`): under
    ``use_input_scaling=True`` as :data:`SCALING_OF_KIND` says, and under ``False`` not at all. The kind of a stream
    that several signals share has a pair ``(kind, number of channels)`` for each signal
    (:func:`neural_mi.data.offsets.plan_by_offsets`). Its answer then has a pair ``(scaling, number of channels)`` for
    each signal, or is None when no signal is scaled."""
    if not use_input_scaling:
        return None
    if isinstance(kind, tuple):
        of_each = tuple((SCALING_OF_KIND[own], width) for own, width in kind)
        return of_each if any(scaling for scaling, _ in of_each) else None
    return SCALING_OF_KIND[kind or 'continuous']


def scaled_streams(params: Dict[str, Any], kinds: Dict[str, Any]) -> Dict[str, Any]:
    """How the encoders scale each stream of ``kinds``, a stream's name to its kind, under the
    ``use_input_scaling`` of ``params`` (:func:`stream_scaling`)."""
    mode = setting(params, 'use_input_scaling')
    return {name: stream_scaling(mode, kind) for name, kind in kinds.items()}


def side_scaling(params: Dict[str, Any], x_streams=('x',), y_stream: str = 'y') -> Tuple[tuple, Any]:
    """How a network scales each part of its X input, read from the streams ``x_streams``, and its Y
    input, read from ``y_stream``: as the call or the task decided for every stream (``_scaled_streams``,
    :func:`neural_mi.engine._prepare` and ``neural_mi.analysis.task``). Settings without that decision scale no
    input."""
    decided = params.get('_scaled_streams') or {}
    return tuple(decided.get(name, decided.get('x')) for name in x_streams), decided.get(y_stream, decided.get('x'))


def create_single_dataset(stream):
    """The windower of one stream with every setting of its processor (:func:`neural_mi.data.plan.resolve_stream`),
    from the form of its processor that its settings choose."""
    return PROCESSORS[stream.processor].form(stream.params).build(stream)
