# neural_mi/config.py
"""Typed configuration objects of the public functions of the package.

These dataclasses group the settings of the public functions into a few
cohesive, discoverable objects (:class:`Model`, :class:`Training`,
:class:`Evaluation`, :class:`Split`, :class:`Estimator`, :class:`Output`,
:class:`Preprocessing`), the two steps
(:class:`Rigorous`, :class:`Permutation`) and the three records of a signal
(:class:`Continuous`, :class:`Spikes`, :class:`Categorical`).

Design notes
------------
* **Single source of defaults.** Every field defaults to ``None`` meaning
  "unset". ``settings()`` returns the fields that are set, so that
  the tables of :mod:`neural_mi.defaults` remain the only place where default
  values live. The config layer never duplicates a default value, so the two
  cannot drift.
* **Pure grouping layer.** The name of a field that sets a number, a text or a switch is the key of its setting in
  the tables of :mod:`neural_mi.defaults`: ``BASE_PARAMS_SCHEMA`` for the groups, ``RIGOROUS_SETTINGS`` and
  ``PERMUTATION_SETTINGS`` for the steps and ``PROCESSOR_PARAMS_SCHEMA`` for the records. The name of an
  ``Estimator`` is the key ``estimator``. Each option of the estimator is a key of its own. The data, the time
  stamps and the channel names of a record and the two transforms of ``Preprocessing`` have no entry there.
  :func:`neural_mi.validation.check_values` checks the values.
* **One form.** A call takes a group as an object of its class and a step as
  ``True`` or an object of its class (:func:`check_form`). A setting that a
  class does not have stops the call with the message of the rule on a name
  that a place does not have (:mod:`neural_mi.places`).
"""
import functools
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple, Union

from neural_mi.defaults import default_of
from neural_mi.messages import as_written
from neural_mi.places import ESTIMATOR_OPTIONS, class_place, estimator_place, name_error, register_class

__all__ = [
    "Model", "Training", "Evaluation", "Split", "Estimator", "Output", "Preprocessing",
    "Rigorous", "Permutation", "Continuous", "Spikes", "Categorical",
    "check_form",
]

def _refuse_unknown_keywords(cls) -> Tuple[str, ...]:
    """Wrap the constructor that ``dataclass`` writes for ``cls``, so that a keyword that the class does not have
    stops the call with the message of the rule on a name that a place does not have
    (:func:`neural_mi.places.name_error`). The message says where the library has the name. Returns the names of
    the fields."""
    written = cls.__init__
    names = tuple(f.name for f in fields(cls))

    @functools.wraps(written)
    def __init__(self, *args, **kwargs):
        for name in kwargs:
            if name not in names:
                raise name_error(class_place(cls.__name__), name)
        written(self, *args, **kwargs)

    cls.__init__ = __init__
    return names


def _group(keyword: str):
    """The constructor that every group and every step shares (:func:`_refuse_unknown_keywords`). The decorator also
    registers the class as a place of the rule on a name, with ``keyword``, the argument of a call that takes an
    object of the class."""
    def decorate(cls):
        register_class(cls.__name__, _refuse_unknown_keywords(cls), keyword)
        return cls
    return decorate


class _Group:
    """What the groups of settings and the steps share: the settings that are set."""

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}


# ---------------------------------------------------------------------------
# The groups of settings that every function shares
# ---------------------------------------------------------------------------

@_group('model')
@dataclass
class Model(_Group):
    """Model architecture: embedding network + critic."""
    encoder: Optional[str] = None          # a name of models.embeddings.ENCODERS or of torchvision
    embedding_dim: Optional[int] = None
    hidden_dim: Optional[Union[int, List[int]]] = None
    n_layers: Optional[int] = None
    # The Y side follows X unless given its own. Unset means "same as X", the
    # convention that a signal Y without settings follows. embedding_dim_y needs
    # critic='hybrid', which concatenates the two embeddings; 'separable'
    # takes their dot product and needs one width.
    encoder_y: Optional[str] = None
    embedding_dim_y: Optional[int] = None
    hidden_dim_y: Optional[Union[int, List[int]]] = None
    n_layers_y: Optional[int] = None
    n_layers_head: Optional[int] = None
    hidden_dim_head: Optional[Union[int, List[int]]] = None
    critic: Optional[str] = None              # 'separable'|'concat'|'hybrid'
    kernel_size: Optional[int] = None              # CNN/TCN
    pooling_method: Optional[str] = None              # CNN: 'flatten' (every position) | 'mean'
    use_bidirectional: Optional[bool] = None           # RNN
    n_heads: Optional[int] = None                    # Transformer
    dropout: Optional[float] = None
    norm_layer: Optional[str] = None               # 'auto'|'layer'|'batch'|'none'; 'auto' = layer for hybrid in dimensionality()
    use_spectral_norm: Optional[bool] = None
    use_input_scaling: Optional[bool] = None           # True (each stream as its kind asks) | False
    use_zero_start: Optional[bool] = None              # every score starts at exactly zero; default True
    use_linear_path: Optional[bool] = None             # MLP encoders: a linear path from input to embedding; default True
    activation: Optional[str] = None               # every rectified hidden layer; default 'leaky_relu'
    warn_first_layer_parameters_above: Optional[int] = None        # a first layer with more parameters is noted
    use_bias: Optional[bool] = None                    # embedding-layer bias terms; default True
    use_shared_encoder: Optional[bool] = None
    max_rows_at_once: Optional[int] = None            # critic chunking
    custom_critic: Optional[Any] = None            # class or function that builds the critic
    custom_encoder: Optional[type] = None
    custom_encoder_y: Optional[type] = None
    # A network of torchvision is a value of encoder. These two switches load its weights and keep an encoder
    # fixed while a head on top of it trains. A Y side with an encoder of its own has switches of its own.
    use_pretrained_weights: Optional[bool] = None
    freeze_encoder: Optional[bool] = None
    use_pretrained_weights_y: Optional[bool] = None
    freeze_encoder_y: Optional[bool] = None
    use_variational: Optional[bool] = None
    mi_weight: Optional[float] = None
    # Optional decoder / information-bottleneck head
    use_decoder: Optional[bool] = None
    reconstruction_weight: Optional[float] = None       # against the MI term, so mi_weight multiplies it as well
    reconstruction_weight_x: Optional[float] = None
    reconstruction_weight_y: Optional[float] = None
    decoder_output_activation_x: Optional[str] = None
    decoder_output_activation_y: Optional[str] = None


@_group('training')
@dataclass
class Training(_Group):
    """The optimisation loop: epochs, optimizer, scheduler, the offsets of the windows and the augmentations."""
    max_epochs: Optional[int] = None
    learning_rate: Optional[float] = None
    batch_size: Optional[int] = None
    patience: Optional[int] = None
    min_improvement_fraction: Optional[float] = None
    # Training stops after this many epochs in a row whose held-out evaluation is NaN.
    max_nan_epochs: Optional[int] = None
    optimizer: Optional[Union[str, type]] = None
    optimizer_params: Optional[Dict[str, Any]] = None
    scheduler: Optional[Union[str, type]] = None
    scheduler_params: Optional[Dict[str, Any]] = None
    learning_rate_factor_head: Optional[float] = None
    max_gradient_norm: Optional[float] = None
    use_mixed_precision: Optional[Union[bool, str]] = None
    use_random_window_offset: Optional[bool] = None
    augmentation_params: Optional[Dict[str, Any]] = None
    augmentation_params_x: Optional[Dict[str, Any]] = None
    augmentation_params_y: Optional[Dict[str, Any]] = None
    dataset_device: Optional[str] = None
    warn_sequential_networks_above: Optional[int] = None


@_group('evaluation')
@dataclass
class Evaluation(_Group):
    """How the estimate is read from a training run and checked: the rows that an evaluation scores, the epoch that
    the held-out curve gives and the warnings about the run (neural_mi/training/epochs.py and trainer.py)."""
    max_eval_rows: Optional[int] = None
    train_eval_rows: Optional[Union[int, str]] = None   # count | 'full'
    test_eval_rows: Optional[Union[int, str]] = None    # count | 'full'
    curve_median_window: Optional[int] = None
    curve_smoothing_sigma: Optional[float] = None
    custom_smoothing_fn: Optional[Any] = None                  # function that smooths the held-out curve
    epoch_selection_method: Optional[str] = None               # 'plateau_start' | 'peak'
    peak_fraction: Optional[float] = None
    top_within_noise: Optional[float] = None
    plateau_start_within_noise: Optional[float] = None
    resolved_above_noise: Optional[float] = None
    above_zero_se: Optional[float] = None
    band_within_se: Optional[float] = None
    flat_top_change_fraction: Optional[float] = None
    too_fast_fall_epochs: Optional[int] = None
    too_fast_fall_noise: Optional[float] = None
    still_rising_epochs: Optional[int] = None
    still_rising_noise: Optional[float] = None
    warn_ceiling_fraction_above: Optional[float] = None
    saturated_above_ceiling_fraction: Optional[float] = None
    warn_held_out_shortfall_above: Optional[float] = None
    warn_saturated_epoch_fraction_above: Optional[float] = None
    # When a quantity combined from several terms warns (neural_mi/analysis/quantity.py).
    warn_error_amplification_above: Optional[float] = None
    # A call with fewer rows than this reaching the estimator warns that the dataset is small.
    warn_rows_below: Optional[int] = None
    # A call that keeps a smaller share of its windows than this warns about the windows that it dropped.
    warn_retained_window_fraction_below: Optional[float] = None


@_group('split')
@dataclass
class Split(_Group):
    """Train/test splitting strategy."""
    split_method: Optional[str] = None             # 'blocked'|'random'
    train_fraction: Optional[float] = None
    n_test_blocks: Optional[int] = None
    split_gap_fraction: Optional[float] = None
    train_indices: Optional[Any] = None
    test_indices: Optional[Any] = None


class Estimator:
    """The estimator of mutual information, chosen by its name, with the options of that estimator as keywords.

    ``nmi.Estimator('ksg', n_neighbors=8)`` selects KSG with eight neighbours. Without a name the estimator is
    ``'infonce'``. A bound (``'infonce'``, ``'smile'``, ``'tuba'``, ``'nwj'``) is the objective on which the critic is
    trained. KSG (``'ksg'``) and the Gaussian estimator (``'gaussian'``) read the information from the rows and train
    nothing. Each estimator has options of its own, the arguments of its function. An option that the named
    estimator does not have stops the call. reference/PARAMETERS.md gives the default and the meaning of each
    option. The options of each estimator are listed below.
    """

    def __init__(self, name: Optional[str] = None, **options: Any):
        chosen = name if name is not None else default_of('estimator')
        # A name that is no string is refused by the call, with the names of the estimators (validation.check_values).
        if isinstance(chosen, str) and chosen in ESTIMATOR_OPTIONS:
            for option in options:
                if option not in ESTIMATOR_OPTIONS[chosen]:
                    raise name_error(estimator_place(chosen), option)
        self.name = name
        self.options = dict(options)

    def settings(self) -> Dict[str, Any]:
        """The name under the key ``estimator`` and each option that is set under its own name."""
        named = {} if self.name is None else {'estimator': self.name}
        return {**named, **{key: value for key, value in self.options.items() if value is not None}}

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Estimator) and (self.name, self.options) == (other.name, other.options)

    __hash__ = None

    def __repr__(self) -> str:
        written = ([] if self.name is None else [repr(self.name)]) + [f"{k}={v!r}" for k, v in self.options.items()]
        return f"Estimator({', '.join(written)})"


register_class('Estimator', ('name',), 'estimator')


@_group('output')
@dataclass
class Output(_Group):
    """Result units, spectral tracking, embedding returns, the training curve and the saved networks."""
    units: Optional[str] = None                    # 'bits'|'nats'
    track_embedding_spectrum: Optional[bool] = None  # per-epoch participation_ratio_eig/participation_ratio_singular/spectrum
    return_embeddings: Optional[bool] = None
    track_embeddings: Optional[Union[bool, float, int, str]] = None
    return_rotated_embeddings: Optional[bool] = None
    embedding_whitening_method: Optional[str] = None  # 'std' | 'zca' | 'none', for spectra and rotations
    rotate_each_epoch: Optional[bool] = None
    return_rotation_matrices: Optional[bool] = None
    track_train_mi: Optional[Union[bool, float, int, str]] = None   # True | 'full' | 1.0 | frac | count
    save_best_model_path: Optional[str] = None


@_group('preprocessing')
@dataclass
class Preprocessing(_Group):
    """Transforms of each continuous signal before rows are built from it, made only when asked.

    ``channel_transform`` acts across the channels of a signal: ``'std'``, ``'zca'``, ``'pca'`` or ``'copula'``, each
    leaving every quantity unchanged. ``time_transform`` acts along each channel: ``'ar'`` filters it by its own
    autoregressive fit, which leaves the rate quantities unchanged in the limit of long windows and changes the
    others. Either also takes a transform object (:mod:`neural_mi.transforms`), such as ``PCA(n_components=8)``
    or one of your own. Each is fitted on X, Y and W apart, the time transform first.

    The settings that begin with ``warn_`` or ``check_`` set the data check that every call runs on its signals,
    whether or not it asks for a transform.
    """
    channel_transform: Optional[Any] = None
    time_transform: Optional[Any] = None
    # The data check that every call runs on its signals (neural_mi/data/check.py).
    warn_scale_factor_above: Optional[float] = None
    warn_predictable_fraction_above: Optional[float] = None
    check_rows_at_once: Optional[int] = None
    check_first_rows: Optional[int] = None
    warn_scale_spread_above: Optional[float] = None
    warn_offset_above: Optional[float] = None
    warn_heavy_tail_above: Optional[float] = None
    warn_constant_fraction_above: Optional[float] = None


# ---------------------------------------------------------------------------
# The configs of the two checks of an estimate: the rigorous correction and the permutation test
# ---------------------------------------------------------------------------

@_group('rigorous')
@dataclass
class Rigorous(_Group):
    """The settings of the rigorous correction, which extrapolates each repeat to infinite data. A call asks for
    it with ``rigorous=Rigorous(...)``, or with ``rigorous=True`` for the defaults, in every analysis that accepts
    it. ``reference/PARAMETERS.md`` lists the defaults."""
    n_chunks: Optional[Any] = None
    max_fit_curvature_t: Optional[float] = None
    min_fit_points: Optional[int] = None
    confidence_level: Optional[float] = None
    warn_residual_above: Optional[float] = None
    warn_leverage_above: Optional[float] = None
    max_failed_fraction: Optional[float] = None
    chunk_method: Optional[str] = None
    # The rows of a chunk below which the ladder warns. None derives the line from the batch and the split.
    warn_chunk_rows_below: Optional[int] = None


@_group('permutation')
@dataclass
class Permutation(_Group):
    """The settings of the permutation test, which compares every row of the result with a null built by rerunning
    the call with X moved in time. A call asks for it with ``permutation=Permutation(...)``, or with
    ``permutation=True`` for the defaults. ``reference/PARAMETERS.md`` lists the defaults."""
    n_permutations: Optional[int] = None
    shuffle_method: Optional[str] = None
    min_shift_fraction: Optional[float] = None
    warn_permutations_below: Optional[int] = None


# ---------------------------------------------------------------------------
# The signals of a call
# ---------------------------------------------------------------------------

def _signal(kind: str):
    """The constructor that the three classes of a signal share (:func:`_refuse_unknown_keywords`). The decorator
    registers the class as a place of the rule on a name with its settings, the fields after the data. It records
    the kind of signal that the class describes (``kind``, the processor that reads it)."""
    def decorate(cls):
        names = _refuse_unknown_keywords(cls)
        cls.kind = kind
        register_class(cls.__name__, names[1:], None)
        return cls
    return decorate


def _shown(value: Any) -> str:
    """A setting of a record as the record prints it: a long sequence of values by its length and a function by its
    name."""
    if hasattr(value, '__len__') and getattr(value, 'ndim', 1) and not isinstance(value, str) and len(value) > 6:
        return f"<{len(value)} values>"
    return as_written(value)


def shape_of(data: Any) -> Optional[tuple]:
    """The shape of the data of a signal. A list has the shape of the array of its values. A list whose parts have
    different shapes has none."""
    if not isinstance(data, (list, tuple)):
        return tuple(getattr(data, 'shape', ()))
    shapes = {shape_of(part) for part in data} or {()}
    shape = shapes.pop()
    return None if shapes or shape is None else (len(data), *shape)


class _Signal:
    """What the three classes of a signal share: the settings that are set, and how a record prints itself."""

    def settings(self) -> Dict[str, Any]:
        """The settings of the processor that are set: every field but the data, the clock and the channel names."""
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name not in ('data', 'timestamps', 'channel_names') and getattr(self, f.name) is not None}

    def _size(self) -> str:
        shape = shape_of(self.data)
        if shape is not None and len(shape) == 2:
            return (f"{shape[0]} {'sample' if shape[0] == 1 else 'samples'} × {shape[1]} "
                    f"{'channel' if shape[1] == 1 else 'channels'}")
        if shape is not None and len(shape) == 1:
            return f"{shape[0]} {'sample' if shape[0] == 1 else 'samples'}"
        return f"data of type {type(self.data).__name__}"

    def __repr__(self) -> str:
        set_ = [f"{f.name}={_shown(getattr(self, f.name))}" for f in fields(self)[1:]
                if getattr(self, f.name) is not None]
        return f"nmi.{type(self).__name__}({', '.join([self._size()] + set_)})"


@_signal('continuous')
@dataclass(repr=False)
class Continuous(_Signal):
    """A continuous signal: an array of shape (samples, channels), with how to read it.

    An object of the class is a record. It keeps the data and the settings. When it is built it refuses a setting
    that its kind does not have and computes nothing. The function that receives it checks the data and the values
    of the settings, reads it and builds the rows. A function that cuts windows cuts them
    with its argument ``window_size``. A function over time reads one row for each sample. ``timestamps`` gives the
    time of each sample. A setting that is left out has the default of the library (``reference/PARAMETERS.md``).
    """
    data: Any
    timestamps: Optional[Any] = None
    sample_rate: Optional[float] = None
    warn_period_deviation_above: Optional[float] = None
    gap_factor: Optional[float] = None
    warn_bridged_fraction_above: Optional[float] = None
    channel_names: Optional[List[str]] = None
    interpolation_method: Optional[str] = None
    warn_clock_deviation_above: Optional[float] = None


@_signal('spike')
@dataclass(repr=False)
class Spikes(_Signal):
    """Spike times: a list with one array of spike times for each neuron, with how to read them.

    An object of the class is a record, as :class:`Continuous` is. Without ``bin_size`` a window keeps the time of
    each spike. With ``bin_size`` a window counts the spikes in bins of that width, and a function over time reads
    one row for each bin.
    """
    data: Any
    bin_size: Optional[float] = None
    convert_counts_to_rates: Optional[bool] = None
    max_spikes_per_window: Optional[int] = None
    padding_value: Optional[float] = None
    duration: Optional[float] = None
    drop_empty_windows: Optional[bool] = None
    drop_bursty_neurons: Optional[bool] = None
    burst_factor: Optional[float] = None
    warn_window_start_spike_fraction_above: Optional[float] = None
    start_pad_fraction: Optional[float] = None
    channel_names: Optional[List[str]] = None

    def _size(self) -> str:
        if not isinstance(self.data, (list, tuple)):
            return super()._size()
        return f"{len(self.data)} neuron{'' if len(self.data) == 1 else 's'}"


@_signal('categorical')
@dataclass(repr=False)
class Categorical(_Signal):
    """A categorical signal: an array of labels, with how to read it.

    An object of the class is a record, as :class:`Continuous` is. Each distinct label is one category. A label can be
    an integer, a word, a date or any other value that can be sorted. A window encodes the labels that fall into it.
    """
    data: Any
    timestamps: Optional[Any] = None
    sample_rate: Optional[float] = None
    min_coverage_fraction: Optional[float] = None
    encoding_method: Optional[str] = None
    reading_method: Optional[str] = None
    warn_encoding_width_above: Optional[int] = None
    channel_names: Optional[List[str]] = None


# The class of each kind of signal, by the processor that reads it.
SIGNALS: Dict[str, type] = {cls.kind: cls for cls in (Continuous, Spikes, Categorical)}


# The groups of settings of a call, by the argument that takes each one. A group is an object of its class.
GROUPS: Dict[str, type] = {'preprocessing': Preprocessing, 'model': Model, 'training': Training,
                           'evaluation': Evaluation, 'split': Split, 'estimator': Estimator, 'output': Output}

# The steps of a call: an argument that is True for its defaults, False to leave it out, or an object of its class.
STEPS: Dict[str, type] = {'rigorous': Rigorous, 'permutation': Permutation}


def check_form(function: str, name: str, value) -> None:
    """Refuse a group or a step that is not written in its one form, and show that form.

    A group is an object of its class, or None for its defaults (:data:`GROUPS`). A step is ``True`` for its
    defaults, ``False`` to leave it out, or an object of its class (:data:`STEPS`). The message names ``function``,
    the function of the call.
    """
    if name in GROUPS:
        group = GROUPS[name]
        if value is None or isinstance(value, group):
            return
        message = f"{function}() takes `{name}` as nmi.{group.__name__}(...)."
        other = next((key for key, cls in GROUPS.items() if isinstance(value, cls)), None)
        if other is not None:
            message += f" The value is nmi.{type(value).__name__}(...). {function}() takes it as {other}=..."
        elif isinstance(value, str) and group is Estimator:
            message += f" Write {name}=nmi.Estimator({value!r})."
        elif isinstance(value, dict):
            inside = ', '.join(f"{key}={item!r}" for key, item in value.items())
            message += f" Write {name}=nmi.{group.__name__}({inside})."
        elif isinstance(value, bool):
            message += " Leave it out for the defaults."
        raise TypeError(message)
    step = STEPS[name]
    if value is True or value is False or isinstance(value, step):
        return
    message = f"{function}() takes `{name}` as True, for the defaults, or as nmi.{step.__name__}(...)."
    if isinstance(value, dict):
        inside = ', '.join(f"{key}={item!r}" for key, item in value.items())
        message += f" Write {name}=nmi.{step.__name__}({inside})."
    raise TypeError(message)
