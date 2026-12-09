# neural_mi/config.py
"""Typed configuration objects for :func:`neural_mi.run`.

These dataclasses group the many individual parameters of ``run()`` into a few
cohesive, discoverable objects (:class:`Model`, :class:`Training`, :class:`Split`,
:class:`Estimator`, :class:`Output`, :class:`Processing`, :class:`Preprocessing`)
plus the two steps (:class:`Rigorous`, :class:`Permutation`).

Design notes
------------
* **Single source of defaults.** Every field defaults to ``None`` meaning
  "unset". ``settings()`` returns the fields that are set, so that
  :data:`neural_mi.defaults.BASE_PARAMS_SCHEMA` (via ``apply_defaults``) remains
  the *only* place default values live. The config layer never duplicates a
  default value, so the two cannot drift.
* **Pure grouping + rename layer.** Field names equal the underlying
  ``base_params`` schema keys except for a few friendlier names (``Split.mode``
  → ``split_mode``, ``Split.gap_fraction`` → ``split_gap_fraction``,
  ``Estimator.name`` → ``estimator_name``, ``Estimator.params`` →
  ``estimator_params``). Validation of the lowered values is still performed by
  the existing ``ParameterValidator``.
* **One form.** A call takes a group as an object of its class and a step as
  ``True`` or an object of its class (:func:`check_form`). A setting that a
  class does not have stops the call with the message of the rule on a name
  that a place does not have (:mod:`neural_mi.places`).
"""
import functools
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Union

from neural_mi.places import class_place, refuse, register_class

__all__ = [
    "Model", "Training", "Split", "Estimator", "Output", "Processing", "Preprocessing",
    "Rigorous", "Permutation", "Continuous", "Spikes", "Categorical",
    "check_form",
]

_UNSET = None

# The fields of Output that label a result and are no setting of the schema.
LABELS = ("channel_names_x", "channel_names_y")


def _non_none(obj: Any, rename: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Return the dataclass's set (non-None) fields, applying key renames."""
    rename = rename or {}
    out: Dict[str, Any] = {}
    for f in fields(obj):
        val = getattr(obj, f.name)
        if val is _UNSET:
            continue
        out[rename.get(f.name, f.name)] = val
    return out


def _group(keyword: str):
    """The constructor that every group and every step shares, around the one that ``dataclass`` writes.

    A keyword that the class does not have stops the call with the message of the rule on a name that a place does
    not have (:func:`neural_mi.places.refuse`). The message says where the library has the name. The decorator also
    registers the class as a place of that rule, with ``keyword``, the argument of a call that takes an object of
    the class.
    """
    def decorate(cls):
        written = cls.__init__
        settings = tuple(f.name for f in fields(cls))

        @functools.wraps(written)
        def __init__(self, *args, **kwargs):
            for name in kwargs:
                if name not in settings:
                    raise refuse(class_place(cls.__name__), name)
            written(self, *args, **kwargs)

        cls.__init__ = __init__
        register_class(cls.__name__, settings, keyword)
        return cls
    return decorate


# ---------------------------------------------------------------------------
# Shared configs (lower into base_params)
# ---------------------------------------------------------------------------

@_group('model')
@dataclass
class Model:
    """Model architecture: embedding network + critic."""
    embedding_model: Optional[str] = None          # a name of models.embeddings.ENCODERS
    embedding_dim: Optional[int] = None
    hidden_dim: Optional[Union[int, List[int]]] = None
    n_layers: Optional[int] = None
    # The Y side follows X unless given its own. Unset means "same as X", the
    # convention processor_type_y already uses. embedding_dim_y needs
    # critic_type='hybrid', which concatenates the two embeddings; 'separable'
    # takes their dot product and needs one width.
    embedding_model_y: Optional[str] = None
    embedding_dim_y: Optional[int] = None
    hidden_dim_y: Optional[Union[int, List[int]]] = None
    n_layers_y: Optional[int] = None
    n_layers_head: Optional[int] = None
    hidden_dim_head: Optional[Union[int, List[int]]] = None
    critic_type: Optional[str] = None              # 'separable'|'concat'|'hybrid'
    kernel_size: Optional[int] = None              # CNN/TCN
    cnn_pooling: Optional[str] = None              # CNN: 'flatten' (every position) | 'mean'
    bidirectional: Optional[bool] = None           # RNN
    nhead: Optional[int] = None                    # Transformer
    dropout: Optional[float] = None
    norm_layer: Optional[str] = None               # 'auto'|'layer'|'batch'|'none'; 'auto' = layer for hybrid in dimensionality()
    use_spectral_norm: Optional[bool] = None
    input_scaling: Optional[str] = None            # 'auto' (each stream as its kind asks) | 'none'
    zero_start: Optional[bool] = None              # every score starts at exactly zero; default True
    linear_path: Optional[bool] = None             # MLP encoders: a linear path from input to embedding; default True
    activation: Optional[str] = None               # every rectified hidden layer; default 'leaky_relu'
    large_first_layer: Optional[int] = None        # a first layer with more parameters is noted
    bias: Optional[bool] = None                    # embedding-layer bias terms; default True
    shared_encoder: Optional[bool] = None
    max_n_batches: Optional[int] = None            # critic chunking
    custom_critic: Optional[Any] = None            # class or function that builds the critic
    custom_embedding_cls: Optional[type] = None
    custom_embedding_cls_y: Optional[type] = None
    pytorch_predefined: Optional[str] = None       # torchvision backbone name
    pretrained: Optional[bool] = None
    use_variational: Optional[bool] = None
    beta: Optional[float] = None
    # Optional decoder / information-bottleneck head
    use_decoder: Optional[bool] = None
    decoder_lambda: Optional[float] = None       # reconstruction weight measured against the MI term; effective weight is beta * lambda when variational
    decoder_lambda_x: Optional[float] = None
    decoder_lambda_y: Optional[float] = None
    decoder_output_activation_x: Optional[str] = None
    decoder_output_activation_y: Optional[str] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names."""
        return _non_none(self)


@_group('training')
@dataclass
class Training:
    """Optimisation loop: epochs, optimizer, scheduler, evaluation, augmentation."""
    n_epochs: Optional[int] = None
    learning_rate: Optional[float] = None
    batch_size: Optional[int] = None
    patience: Optional[int] = None
    optimizer: Optional[Union[str, type]] = None
    optimizer_params: Optional[Dict[str, Any]] = None
    scheduler: Optional[Union[str, type]] = None
    scheduler_params: Optional[Dict[str, Any]] = None
    gradient_clip_val: Optional[float] = None
    use_amp: Optional[Union[bool, str]] = None
    eval_train: Optional[Union[bool, float, int, str]] = None   # True | 'full' | 1.0 | frac | count
    peak_fraction: Optional[float] = None
    epoch_rule: Optional[str] = None               # 'plateau_start' | 'peak'
    smoothing_sigma: Optional[float] = None
    median_window: Optional[int] = None
    min_improvement: Optional[float] = None
    max_eval_samples: Optional[int] = None
    train_subset_size: Optional[Union[int, str]] = None   # count | 'full'
    test_subset_size: Optional[Union[int, str]] = None    # count | 'full'
    lr_head_multiplier: Optional[float] = None
    save_best_model_path: Optional[str] = None
    shift_windows: Optional[bool] = None
    augmentation_params: Optional[Dict[str, Any]] = None
    augmentation_params_x: Optional[Dict[str, Any]] = None
    augmentation_params_y: Optional[Dict[str, Any]] = None
    dataset_device: Optional[str] = None
    min_reliable_samples: Optional[int] = None
    # How the held-out curve is read and judged, and when the trainer warns
    # (neural_mi/training/epochs.py and trainer.py).
    level_noise: Optional[float] = None
    start_noise: Optional[float] = None
    resolved_noise: Optional[float] = None
    fast_epochs: Optional[int] = None
    fall_noise: Optional[float] = None
    top_se: Optional[float] = None
    band_share: Optional[float] = None
    clear_se: Optional[float] = None
    rising_epochs: Optional[int] = None
    rising_noise: Optional[float] = None
    ceiling_fraction: Optional[float] = None
    saturation_fraction: Optional[float] = None
    saturated_epoch_fraction: Optional[float] = None
    gap_share: Optional[float] = None
    # When a quantity combined from several terms warns (neural_mi/analysis/sweep.py).
    amplification_threshold: Optional[float] = None
    # A call with fewer rows than this reaching the estimator warns that the dataset is small.
    small_sample: Optional[int] = None
    # A call that keeps a smaller share of its windows than this warns about the windows that it dropped.
    warn_retained_window_fraction_below: Optional[float] = None
    # Training stops after this many epochs in a row whose held-out evaluation is NaN.
    nan_streak: Optional[int] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names."""
        return _non_none(self)


@_group('split')
@dataclass
class Split:
    """Train/test splitting strategy."""
    mode: Optional[str] = None                     # 'blocked'|'random'
    train_fraction: Optional[float] = None
    n_test_blocks: Optional[int] = None
    gap_fraction: Optional[float] = None
    train_indices: Optional[Any] = None
    test_indices: Optional[Any] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names: ``mode`` is ``split_mode`` and ``gap_fraction`` is
        ``split_gap_fraction``."""
        return _non_none(self, rename={"mode": "split_mode", "gap_fraction": "split_gap_fraction"})


@_group('estimator')
@dataclass
class Estimator:
    """MI estimator selection: a critic's lower bound, or KSG, which trains nothing."""
    name: Optional[str] = None                     # 'infonce'|'smile'|'ksg'
    params: Optional[Dict[str, Any]] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names: ``name`` is ``estimator_name`` and ``params`` is
        ``estimator_params``."""
        return _non_none(self, rename={"name": "estimator_name", "params": "estimator_params"})


@_group('output')
@dataclass
class Output:
    """Result units, spectral tracking, embedding returns, and display labels."""
    units: Optional[str] = None                    # 'bits'|'nats'
    track_spectral_history: Optional[bool] = None  # per-epoch pr_eig/pr_singular/spectrum
    return_embeddings: Optional[bool] = None
    track_embeddings: Optional[Union[bool, float, int, str]] = None
    return_rotated_embeddings: Optional[bool] = None
    whitening: Optional[str] = None                # 'std'|'zca'|None, for spectra and rotations
    rotated_embeddings_per_epoch: Optional[bool] = None
    return_rotation_matrices: Optional[bool] = None
    # Channel labels for the pairwise heatmap (LABELS), which are no setting of the schema.
    channel_names_x: Optional[List[str]] = None
    channel_names_y: Optional[List[str]] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names: ``units`` is ``output_units``. The channel names
        keep their names (:data:`LABELS`)."""
        return _non_none(self, rename={"units": "output_units"})


@_group('processing')
@dataclass
class Processing:
    """How each raw stream is read: its processor, parameters and clock.

    ``w`` is the third stream of a call that has one: ``given`` of
    :func:`~neural_mi.quantities.conditional_mi` and of
    :func:`~neural_mi.quantities.conditional_transfer_entropy`, ``w`` of
    :func:`~neural_mi.quantities.interaction_information` and the stream ``'w'``
    of :func:`~neural_mi.quantities.offset_quantity`. A stream whose
    processor is unset reads with X's, and one whose parameters are unset reads
    with X's parameters, kept to the keys its processor takes
    (``defaults.stream_processing``). Every stream of a call is built on one
    window grid.
    """
    x: Optional[str] = None                        # processor_type_x
    x_params: Optional[Dict[str, Any]] = None
    y: Optional[str] = None                        # processor_type_y
    y_params: Optional[Dict[str, Any]] = None
    w: Optional[str] = None                        # w_processor_type
    w_params: Optional[Dict[str, Any]] = None
    x_time: Optional[Any] = None
    y_time: Optional[Any] = None
    w_time: Optional[Any] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names: ``x`` is ``processor_type_x``, ``x_params`` is
        ``processor_params_x``, and so on for Y and W."""
        return _non_none(self, rename={
            "x": "processor_type_x", "x_params": "processor_params_x",
            "y": "processor_type_y", "y_params": "processor_params_y",
            "w": "w_processor_type", "w_params": "w_processor_params",
        })


@_group('preprocessing')
@dataclass
class Preprocessing:
    """Transforms of each continuous stream before rows are built from it, made only when asked.

    ``channel`` acts across a stream's channels: ``'zscore'``, ``'zca'``,
    ``'pca'`` or ``'copula'``, each leaving every quantity unchanged. ``time``
    acts along each channel: ``'ar'`` filters it by its own autoregressive fit,
    which leaves the rate quantities unchanged in the limit of long windows and
    changes the others. Either also takes a transform object
    (:mod:`neural_mi.preprocessing`), such as ``PCA(n_components=8)`` or one of
    your own. Each is fitted on X, Y and W apart, the time transform first.

    ``scale_band``, ``predicted_share``, ``check_rows`` and ``sample_rows`` set the data check that
    every call runs on its streams, whether or not it asks for a transform.
    """
    channel: Optional[Any] = None
    time: Optional[Any] = None
    # The data check every call runs on its streams (neural_mi/preprocessing.py).
    scale_band: Optional[float] = None
    predicted_share: Optional[float] = None
    check_rows: Optional[int] = None
    sample_rows: Optional[int] = None
    spread_band: Optional[float] = None
    offset_band: Optional[float] = None
    tail_band: Optional[float] = None
    tie_share: Optional[float] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names."""
        return _non_none(self)


# ---------------------------------------------------------------------------
# Mode-specific configs (the settings of a mode, of its quantity and of the rigorous correction)
# ---------------------------------------------------------------------------

@_group('rigorous')
@dataclass
class Rigorous:
    """The settings of the rigorous correction, which extrapolates each repeat to infinite data. A call asks for
    it with ``rigorous=Rigorous(...)``, or with ``rigorous=True`` for the defaults, in every analysis that accepts
    it (``analysis.modes.ANALYSES``)."""
    gamma_range: Optional[Any] = None
    curvature_t_threshold: Optional[float] = None
    min_gamma_points: Optional[int] = None
    confidence_level: Optional[float] = None
    residual_threshold: Optional[float] = None
    leverage_threshold: Optional[float] = None
    left_out_share: Optional[float] = None
    temporal_chunking: Optional[bool] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names."""
        return _non_none(self)


@_group('permutation')
@dataclass
class Permutation:
    """The settings of the permutation test, which compares every row of the result with a null built by rerunning
    the call with X moved in time. A call asks for it with ``permutation=Permutation(...)``, or with
    ``permutation=True`` for the defaults (``defaults.PERMUTATION_SETTINGS``)."""
    n_permutations: Optional[int] = None
    shuffle_method: Optional[str] = None
    min_shift_fraction: Optional[float] = None
    warn_permutations_below: Optional[int] = None

    def settings(self) -> Dict[str, Any]:
        """The fields that are set, under their schema names."""
        return _non_none(self)


# ---------------------------------------------------------------------------
# The signals of a call
# ---------------------------------------------------------------------------

def _signal(kind: str):
    """The constructor that the three classes of a signal share, around the one that ``dataclass`` writes.

    A keyword that the class does not have stops the call with the message of the rule on a name that a place does
    not have (:func:`neural_mi.places.refuse`). The decorator registers the class as a place of that rule with its
    settings, and it records the kind of signal that the class describes (``kind``, the processor that reads it).
    """
    def decorate(cls):
        written = cls.__init__
        names = tuple(f.name for f in fields(cls))

        @functools.wraps(written)
        def __init__(self, *args, **kwargs):
            for name in kwargs:
                if name not in names:
                    raise refuse(class_place(cls.__name__), name)
            written(self, *args, **kwargs)

        cls.__init__ = __init__
        cls.kind = kind
        register_class(cls.__name__, names[1:], None)
        return cls
    return decorate


def _shown(value: Any) -> str:
    """A setting of a record as the record prints it: a long sequence of values by its length."""
    if hasattr(value, '__len__') and not isinstance(value, str) and len(value) > 6:
        return f"<{len(value)} values>"
    return repr(value)


class _Signal:
    """What the three classes of a signal share: the settings that are set, and how a record prints itself."""

    def settings(self) -> Dict[str, Any]:
        """The settings of the processor that are set: every field but the data, the clock and the channel names."""
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name not in ('data', 'timestamps', 'channel_names') and getattr(self, f.name) is not None}

    def _size(self) -> str:
        shape = getattr(self.data, 'shape', None)
        if shape is not None and len(shape) == 2:
            return f"{shape[0]} samples × {shape[1]} channels"
        if shape is not None and len(shape) == 1:
            return f"{shape[0]} samples"
        if isinstance(self.data, (list, tuple)):
            return f"{len(self.data)} channels"
        return f"data of type {type(self.data).__name__}"

    def __repr__(self) -> str:
        set_ = [f"{f.name}={_shown(getattr(self, f.name))}" for f in fields(self)[1:]
                if getattr(self, f.name) is not None]
        return f"nmi.{type(self).__name__}({', '.join([self._size()] + set_)})"


@_signal('continuous')
@dataclass(repr=False)
class Continuous(_Signal):
    """A continuous signal: an array of shape (samples, channels), with how to read it.

    An object of the class is a record. It keeps the data and the settings, and it computes and checks nothing when
    it is built. The function that receives it reads it and builds the rows. A function that cuts windows cuts them
    with its argument ``window_size``. A function over time reads one row for each sample. ``timestamps`` gives the
    time of each sample. A setting that is left out has the default of the library (``reference/PARAMETERS.md``).
    """
    data: Any
    timestamps: Optional[Any] = None
    sample_rate: Optional[float] = None
    period_tolerance: Optional[float] = None
    gap_multiple: Optional[float] = None
    bridged_share: Optional[float] = None
    channel_names: Optional[List[str]] = None
    interpolation_method: Optional[str] = None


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
    normalize_bins: Optional[bool] = None
    max_spikes_per_window: Optional[int] = None
    no_spike_value: Optional[float] = None
    n_seconds: Optional[float] = None
    drop_empty_windows: Optional[bool] = None
    exclude_bursty_neurons: Optional[bool] = None
    burst_threshold_multiplier: Optional[float] = None
    warn_window_start_spike_fraction_above: Optional[float] = None
    start_pad_fraction: Optional[float] = None
    channel_names: Optional[List[str]] = None

    def _size(self) -> str:
        return f"{len(self.data)} neurons" if isinstance(self.data, (list, tuple)) else super()._size()


@_signal('categorical')
@dataclass(repr=False)
class Categorical(_Signal):
    """A categorical signal: an array of labels, with how to read it.

    An object of the class is a record, as :class:`Continuous` is. A window encodes the labels that fall into it.
    """
    data: Any
    timestamps: Optional[Any] = None
    min_coverage_fraction: Optional[float] = None
    sample_rate: Optional[float] = None
    encoding: Optional[str] = None
    max_encoding_width: Optional[int] = None
    channel_names: Optional[List[str]] = None


# The class of each kind of signal, by the processor that reads it.
SIGNALS: Dict[str, type] = {cls.kind: cls for cls in (Continuous, Spikes, Categorical)}


# The groups of settings of a call, by the argument that takes each one. A group is an object of its class.
GROUPS: Dict[str, type] = {'processing': Processing, 'preprocessing': Preprocessing, 'model': Model,
                           'training': Training, 'split': Split, 'estimator': Estimator, 'output': Output}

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
        if isinstance(value, str) and group is Estimator:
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
