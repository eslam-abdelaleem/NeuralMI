# neural_mi/validation.py
"""Provides classes for validating input data and parameters.

This module contains validators that are used by the main `run` function to
ensure that the provided data and hyperparameters are valid and compatible
before starting a potentially long-running analysis.
"""
import dataclasses
import itertools
import numbers
import warnings
from collections import OrderedDict
from dataclasses import fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from neural_mi.analysis.grid import grid_settings
from neural_mi.analysis.analyses import ANALYSES, analysis_settings, named, refusal, refuse
from neural_mi.analysis.report import direct_reading
from neural_mi.analysis.task import reconstruction_weight_of
from neural_mi.config import SIGNALS, Estimator, Evaluation, Model, Output, Preprocessing, Split, Training
from neural_mi.defaults import (ARGUMENTS, BASE_PARAMS_SCHEMA, CHECK_SETTINGS, PERMUTATION_SETTINGS,
                                PROCESSOR_PARAMS_SCHEMA, PROCESSOR_SETTINGS, RIGOROUS_SETTINGS, base_settings,
                                default_of, rigorous_settings, setting)
from neural_mi.devices import check_device
from neural_mi.estimators import ESTIMATORS, has_log_n_ceiling, options_of, trains_network
from neural_mi.exceptions import DataShapeError
from neural_mi.messages import logger, signal_name, user_stacklevel, warn_ignored_settings
from neural_mi.places import (Place, check_value, estimator_place, grid_place, listed_as, name_error, setting_place,
                              setting_with)
from neural_mi.models.critics import CRITICS, ConcatCritic, embeds_each_side
from neural_mi.models.embeddings import (ENCODERS, MLP, TorchvisionEncoder, encoder_class, hidden_widths,
                                         loads_pretrained_weights, unknown_encoder)
from neural_mi.models.factory import (CRITIC_SETTINGS, MODEL_CHOICES, MODEL_SETTINGS, SIDE_ENCODER_SETTINGS,
                                      accepts_kwarg, names, critic_recipe_takes, encoders_scale, side_encoders,
                                      takes_width_list)
from neural_mi.data.arrays import refuse_values_that_are_no_numbers
from neural_mi.data.check import unread_checks
from neural_mi.data.plan import RECORD_CHOICES, check_window, no_signal, refuse_no_data
from neural_mi.data.rows import ROWS_AT_MOST_KEY
from neural_mi.models.io import MODEL_LABELS
from neural_mi.training.augmentations import check_augmentations
from neural_mi.training.epochs import EPOCH_RULES
from neural_mi.training.optim import OPTIMIZERS, SCHEDULER_NAMES, class_of, keywords_taken
from neural_mi.training.spectrum import WHITENING_METHODS
from neural_mi.training.split import SPLIT_MODES
from neural_mi.units import UNITS
from neural_mi.data.grid import rows_line_up

# The values of the settings of choices that a registry of a lower layer holds. The check of a value
# (places.check_value) reads them beside the entries of the schema.
ALLOWED_VALUES = {
    **MODEL_CHOICES,
    'split_method': list(SPLIT_MODES),
    'units': list(UNITS),
    'estimator': list(ESTIMATORS),
    'optimizer': list(OPTIMIZERS),
    'scheduler': [None, *SCHEDULER_NAMES],
    'embedding_whitening_method': [None, *WHITENING_METHODS],
    'epoch_selection_method': list(EPOCH_RULES),
}

# The kinds of data that a signal of a call takes beside a record of a signal (config.SIGNALS).
ARRAY_KINDS = (np.ndarray, torch.Tensor, list)


def holds_numbers(array: np.ndarray) -> bool:
    """Whether the values of an array read as numbers: numbers, bools and objects that are numbers. ``None`` among
    such objects reads as NaN. Text is no number, also where it spells one, as in ``'10'``. The check of a signal and
    the check of the stream of a record both read it."""
    if np.issubdtype(array.dtype, np.number) or array.dtype == bool:
        return True
    if array.dtype != object:
        return False
    kinds = {type(value) for value in array.flat}
    if not all(issubclass(kind, (numbers.Number, np.bool_, type(None))) for kind in kinds):
        return False
    try:
        return array.astype(float) is not None
    except (TypeError, ValueError):
        return False


def check_signal(name: str, data: Any, labels: bool = False) -> None:
    """Refuse a signal that is neither array-like (a numpy array, a torch.Tensor or a list) nor a record of a signal,
    such as ``nmi.Continuous(data)``, a signal without data and a signal of values that are no real numbers. ``name``
    is the name of the signal in a message (``messages.signal_name``). ``labels`` says that the values are the labels
    of a categorical signal (``data.arrays.refuse_values_that_are_no_numbers``). A record checks its own data
    (``data.plan.check_record``)."""
    if not isinstance(data, (*ARRAY_KINDS, *SIGNALS.values())):
        raise no_signal(name, data)
    if isinstance(data, tuple(SIGNALS.values())):
        return
    refuse_no_data(name, data)
    refuse_values_that_are_no_numbers(name, data, labels=labels)
    if isinstance(data, np.ndarray) and not holds_numbers(data):
        raise TypeError(f"{name} must contain numeric data and holds type {data.dtype}.")


class DataValidator:
    """Validates the type, the shape and the content of each stream of a call, and X and Y against each other."""
    def __init__(self, x_data: Any, y_data: Any, processor_x: Optional[str], processor_y: Optional[str],
                 names: Tuple[str, str] = ('x', 'y'), others: Sequence[Tuple[Any, Optional[str], str]] = (),
                 over_time: bool = False):
        """
        Parameters
        ----------
        x_data : Any
            The data for variable X.
        y_data : Any
            The data for variable Y.
        processor_x : str, optional
            The processor of X ('continuous', 'spike', 'categorical').
        processor_y : str, optional
            The processor of Y ('continuous', 'spike', 'categorical').
        names : tuple of str, optional
            The names of the two streams. A message gives the signal of each (:func:`neural_mi.messages.signal_name`).
        others : sequence of (data, processor, name), optional
            Every further stream of the call, such as the signal that a quantity conditions on. Each one passes the
            checks of one stream, as X and Y do.
        over_time : bool, optional
            Whether the call is a function over time. Such a function reads a plain array as a series and has no
            window_size.
        """
        self.x_data, self.y_data = x_data, y_data
        self.names = tuple(names)
        self.proc_type_x, self.proc_type_y = processor_x, processor_y
        self.others = tuple(others)
        self.over_time = over_time

    def validate(self):
        """Runs the checks of one stream for every stream, then the checks of X against Y."""
        self._validate_stream(self.x_data, self.names[0], self.proc_type_x)
        self._validate_stream(self.y_data, self.names[1], self.proc_type_y)
        for data, processor, name in self.others:
            self._validate_stream(data, name, processor)
        self._validate_compatibility()

    def _validate_stream(self, data: Any, name: str, proc_type: Optional[str]):
        """Runs a full validation suite on a single data stream."""
        if data is None: return
        name = signal_name(name)
        self._validate_type(data, name, proc_type)
        self._validate_shape(data, name, proc_type)
        self._validate_values(data, name, proc_type)

    def _validate_type(self, data: Any, name: str, proc_type: Optional[str]):
        """Validates the base type and dtype of a data stream."""
        check_signal(name, data, labels=proc_type == 'categorical')

        if proc_type in ['continuous', 'categorical']:
            is_numeric = False
            dtype_repr = type(data).__name__
            if isinstance(data, np.ndarray):
                is_numeric = holds_numbers(data)
                dtype_repr = data.dtype
            elif isinstance(data, torch.Tensor):
                is_numeric = data.is_floating_point() or data.is_complex() or \
                             data.dtype in [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool]
                dtype_repr = data.dtype
            elif isinstance(data, list):
                # A signal may be a list. It is converted once here, as create_dataset converts it later. A numeric
                # list then passes the check. A list that is not numeric or not regular gets this error, where
                # `data.dtype` would raise an AttributeError, because a list has no dtype.
                try:
                    arr = np.asarray(data)
                    is_numeric = holds_numbers(arr)
                    dtype_repr = arr.dtype
                except Exception:
                    is_numeric = False

            if not is_numeric:
                raise TypeError(f"{name} must contain numeric data and holds type {dtype_repr}.")

            # Non-integer numeric data for the categorical processor (e.g. float
            # labels) is not an error here: CategoricalWindowDataset relabels it
            # to consecutive integer category codes automatically and warns when
            # it does, so no separate integer-dtype check is enforced at this
            # earlier validation stage.

    def _validate_shape(self, data: Any, name: str, proc_type: Optional[str]):
        """Validates the dimensions and size of a data stream."""
        if proc_type in ['continuous', 'categorical']:
            if not isinstance(data, (np.ndarray, torch.Tensor)): return
            if data.ndim not in [2, 3]:
                raise DataShapeError(
                    f"{name} must be a 2D array of shape (n_samples, n_channels) "
                    f"or rows built already of three dimensions. It is a {data.ndim}D array."
                )
        elif proc_type is None and isinstance(data, (np.ndarray, torch.Tensor)) and data.ndim < 2:
            if self.over_time:
                raise DataShapeError(
                    f"{name} is a {data.ndim}-D array. A function over time reads a plain array as a series of shape "
                    f"(n_samples, n_channels). The series of one channel is the column data[:, None]."
                )
            raise DataShapeError(
                f"{name} holds the rows of the call as given, of shape (samples, channels) or (samples, channels, "
                f"window). It is a {data.ndim}-D array. The rows of one channel are the column data[:, None], and "
                f"window_size=... cuts a signal of one channel into rows."
            )
        elif proc_type == 'spike':
            if not isinstance(data, list) or len(data) == 0:
                raise TypeError(f"{name} must be a non-empty list of arrays for spike data.")
            for i, spikes in enumerate(data):
                if not isinstance(spikes, np.ndarray) or spikes.ndim != 1:
                    raise TypeError(f"The spike times of neuron {i} of {name} must be a 1D np.ndarray.")

    def _validate_values(self, data: Any, name: str, proc_type: Optional[str]):
        """Refuses a spike time below 0 and logs a line when the spike times of a neuron are not sorted. Every
        signal was checked for values that are not finite before
        (:func:`neural_mi.data.check.refuse_values_that_are_not_finite`)."""
        if proc_type == 'spike':
            for i, spikes in enumerate(data):
                if len(spikes) > 0 and np.any(spikes < 0):
                    raise ValueError(f"The spike times of neuron {i} of {name} contain negative values.")
                if len(spikes) > 1 and not np.all(spikes[:-1] <= spikes[1:]):
                    logger.info(f"The spike times of neuron {i} of {name} are not sorted. The library sorts them.")

    def _validate_compatibility(self):
        """Validates that the two data streams are compatible."""
        if self.y_data is None: return
        
        is_x_list = isinstance(self.x_data, list)
        is_y_list = isinstance(self.y_data, list)
        
        if self.proc_type_x == 'spike' and self.proc_type_y == 'spike':
            if is_x_list and is_y_list and len(self.x_data) != len(self.y_data):
                logger.debug(f"{signal_name(self.names[0])} has {len(self.x_data)} channels. "
                             f"{signal_name(self.names[1])} has {len(self.y_data)}.")
        elif not is_x_list and not is_y_list:
            if self.x_data.ndim == 3 and self.y_data.ndim == 3:
                rows_line_up({'x': self.x_data.shape[0], 'y': self.y_data.shape[0]})


class ParameterValidator:
    """Checks the record of a call (``engine.Call``) and fills its defaults.

    :meth:`validate` checks the keys of the record, the settings that the analysis needs and the checks that its
    declaration names. Each value was checked where the call first read it (:func:`check_values`).
    :meth:`apply_defaults` then fills every setting that the caller left unset.
    """
    def __init__(self, call):
        self.call, self.analysis = call, call.analysis

    def validate(self):
        """Runs all parameter validation checks in sequence."""
        self._validate_base()
        self._validate_analysis_settings()

    def _validate_base(self):
        # The labels of a network (models.io.MODEL_LABELS) and the rows that a point of an equalized grid keeps
        # (data.rows.ROWS_AT_MOST_KEY) are the library's own keys. A part of a preparation grid carries them
        # (engine._run_preparation_grid).
        bp = {key: value for key, value in self.call.settings.items() if key not in (MODEL_LABELS, ROWS_AT_MOST_KEY)}
        # Check for unknown parameters in the settings
        unknown_keys = set(bp.keys()) - set(BASE_PARAMS_SCHEMA.keys())
        if unknown_keys:
            raise ValueError(f"Unknown parameters: {unknown_keys}. "
                             f"Allowed: {list(BASE_PARAMS_SCHEMA.keys())}")

    def _validate_analysis_settings(self):
        """A required setting of the analysis that is missing, refused with the function that takes it, and the
        checks of the analysis that its declaration names (``Analysis.check``)."""
        spec = ANALYSES[self.analysis]
        for key, entry in spec.settings.items():
            if entry.get('required') and self.call.analysis_settings.get(key) is None:
                raise ValueError(f"{named(self.analysis)} needs {key}.")
        if spec.check is not None:
            spec.check(self.call)

    def apply_defaults(self):
        """Fills every setting that the caller left unset: the base settings from the schema, the settings of
        the analysis from its declaration and those of the correction from ``RIGOROUS_SETTINGS``. Each base
        setting that the call fills gets one line of the logger at the debug level."""
        bp = self.call.settings
        filled = base_settings(bp)
        for key in filled:
            if key not in bp:
                logger.debug(f"{setting_place(key).removeprefix('nmi.')} is not set, so the call uses its default "
                             f"{filled[key]!r}.")
        bp.update(filled)
        self.call.analysis_settings = analysis_settings(self.analysis, self.call.analysis_settings)
        if self.call.rigorous is not None:
            self.call.rigorous = rigorous_settings(self.call.rigorous)


# The checks of the settings of a call, run before any work. They read the declarations of the analyses
# (ANALYSES) and the settings that the encoders and the critics read (models/factory.py).

# Settings the data check reads once per call, before any configuration or network: a call without a
# network reads them as well, and a sweep_grid cannot vary them.
_CALL_LEVEL_CHECKS = (*CHECK_SETTINGS, 'warn_rows_below', 'warn_retained_window_fraction_below')


PROCESSOR_KEYS = frozenset().union(*PROCESSOR_PARAMS_SCHEMA.values())


def stream_processors(reads_w: bool, processor_x, processor_y, processor_w, w_data) -> dict:
    """The processor that reads each stream, by the name of the stream, Y's and W's as the record of the call
    resolved them (engine.resolve_call)."""
    streams = {'x': processor_x, 'y': processor_y}
    if reads_w and w_data is not None:
        streams['w'] = processor_w
    return streams


def normalise_grid(sweep_grid: Optional[dict]) -> Optional[dict]:
    """Every value of `sweep_grid` as a list of the values to run.

    An iterable (list, tuple, range, array, generator) gives one configuration
    per item and is read once, here. A string, a dict or a scalar is one fixed
    value; iterating it would split 'mlp' into letters or a dict into its keys.
    """
    if sweep_grid is None:
        return None
    if not isinstance(sweep_grid, dict):
        raise TypeError(
            f"sweep_grid must be a dict of setting names to values, got "
            f"{type(sweep_grid).__name__}."
        )
    grid = {}
    for key, values in sweep_grid.items():
        if isinstance(values, (str, bytes, dict)) or not hasattr(values, '__iter__'):
            grid[key] = [values]
        elif hasattr(values, 'tolist'):
            grid[key] = list(values.tolist()) if getattr(values, 'ndim', 1) else [values.tolist()]
        else:
            grid[key] = list(values)
        if not grid[key]:
            raise ValueError(
                f"sweep_grid['{key}'] holds no values and leaves the grid no configuration "
                f"to run. Give it at least one value or remove the key."
            )
    return grid


def _configurations(sweep_grid: Optional[dict], groups: Dict[type, Any], estimator: Optional[Estimator]):
    """The groups and the estimator of each configuration of a grid, one after the other. A configuration takes
    the value of each key of the grid that a group holds, and the estimator that the key ``estimator`` names.
    ``groups`` holds the group of each class as the call fixes it. Without such a key there is one configuration,
    the one that the call fixes."""
    names = {cls: {f.name for f in fields(cls)} for cls in groups}
    varied = [key for key in sweep_grid or {} if key == 'estimator' or any(key in owned for owned in names.values())]
    for values in itertools.product(*((sweep_grid or {})[key] for key in varied)):
        point = dict(zip(varied, values))
        at = {cls: dataclasses.replace(cfg, **{k: v for k, v in point.items() if k in names[cls]})
              for cls, cfg in groups.items()}
        yield at, (Estimator(getattr(point['estimator'], 'name', point['estimator'])) if 'estimator' in point
                   else estimator)


def check_grid(analysis: str, sweep_grid: Optional[dict], model: Optional[Model] = None,
                training: Optional[Training] = None, output: Optional[Output] = None,
                split: Optional[Split] = None, estimator: Optional[Estimator] = None,
                quantity_keys=(), several_terms: bool = False, function: Optional[str] = None,
                evaluation: Optional[Evaluation] = None, rows_move: bool = False) -> None:
    """Refuse a sweep_grid that would run configurations that do not differ, before any work.

    A grid varies the settings of Model, Training, Evaluation, Split, Estimator and the
    processors. A grid over a name that no setting has would run identical
    configurations and label them as different. So would a grid over a setting
    that nothing in the call reads (:func:`_unread_settings`), in every
    configuration of the grid. A configuration reads with its own groups and its own estimator
    (:func:`_configurations`). The check reads the configurations until one of them has read each key, so it reads
    all of them only for a grid that it refuses. ``rows_move`` says that the rows of the call can move
    (:func:`_unread_settings`).
    """
    spec = ANALYSES[analysis]
    if not sweep_grid:
        return
    if 'repeat_id' in sweep_grid:
        refuse(analysis, 'repeats', 'n_repeats', function=function)
    for key, through in spec.sets_itself.items():
        if key in sweep_grid:
            raise ValueError(
                f"{named(analysis)} sets '{key}' itself, through {through}. A sweep_grid over it would "
                f"be overridden in every configuration. Remove '{key}' from sweep_grid."
            )
    for key in sweep_grid or {}:
        # A window of the call's quantity changes its rows, and each value runs a preparation of its own.
        if key == 'repeat_id' or key in PROCESSOR_KEYS or key in quantity_keys:
            continue
        if key in _CALL_LEVEL_CHECKS:
            raise ValueError(
                f"'{key}' sets the data check, which runs once per call before any configuration. A "
                f"sweep_grid over it would check every configuration the same way. Run one call per value."
            )
        # A key of the schema is a setting of the network or of the training, such as
        # Model(use_bidirectional=...) for a recurrent encoder.
        if key in BASE_PARAMS_SCHEMA and key != 'units':
            continue
        if key == 'units':
            raise ValueError(
                "sweep_grid varies 'units'. That setting fixes the units of the whole "
                "result. Set Output(units=...) and leave it out of the grid."
            )
        raise name_error(grid_place(function), key)
    # A setting that nothing reads in any configuration of the grid, asked the
    # way the settings warning asks about a fixed one.
    configs = {Model: model or Model(), Training: training or Training(), Output: output or Output(),
               Evaluation: evaluation or Evaluation(), Split: split or Split()}
    judged = [key for key in sweep_grid if any(key in {f.name for f in fields(cls)} for cls in configs)]
    if not judged:
        return
    read, why = set(), {}
    for at, estimator_at in _configurations(sweep_grid, configs, estimator):
        unread = set()
        for group, text in _unread_settings(analysis, at[Model], at[Training], at[Output], at[Split], estimator_at,
                                            chosen=set(judged), several_terms=several_terms,
                                            evaluation=at[Evaluation], rows_move=rows_move):
            unread |= set(group)
            why.update({name: text for name in group})
        read |= set(judged) - unread
        if read == set(judged):
            return
    for key in judged:
        if key not in read:
            raise ValueError(
                f"sweep_grid varies '{key}', but nothing in this call reads {why[key]}. Every "
                f"configuration would give the same result. Remove '{key}' from the grid."
            )


# Settings that only take effect with particular encoders, read the way
# models.factory.build_critic routes them to each side's model.
_HEAD_SETTINGS = ('n_layers_head', 'hidden_dim_head')


# What a critic without an encoder per side (the concat critic) does not
# build: it scores the raw pair with one MLP.
_ENCODER_ONLY = ('encoder', 'embedding_dim', 'custom_encoder', 'encoder_y',
                 'embedding_dim_y', 'hidden_dim_y', 'n_layers_y', 'custom_encoder_y', 'use_shared_encoder',
                 'freeze_encoder', 'use_pretrained_weights_y', 'freeze_encoder_y',
                 'warn_first_layer_parameters_above')


def _unread_model_settings(analysis: str, model: Model, chosen: set,
                           several_terms: bool = False) -> List[Tuple[List[str], str]]:
    """The Model settings in ``chosen`` that no network this call builds reads, each with where it applies.

    Each built-in encoder declares the settings it reads
    (``BaseEncoder.settings``), a custom one reads those its ``__init__``
    names, and the MLPs built around the encoders (the hybrid critic's head,
    the concat critic's network, the head of a difference term's branched
    encoder) read the MLP settings. ``several_terms`` says that each estimate of
    the call trains the terms of a quantity of several terms, whose branched
    encoders have a head. What a network reads can depend on its
    number of layers (``BaseEncoder.reads``), so each network is asked at
    the depth that the call builds it with.
    """
    critic = model.critic or _default_critic(analysis)
    n_default = BASE_PARAMS_SCHEMA['n_layers']['default']

    def depth(hidden_dim, n_layers):
        return len(hidden_widths(hidden_dim, n_layers if n_layers is not None else n_default))

    encoders = side_encoders(model.settings())
    own_y = encoders['y'].of_y
    x_cls, y_cls = [own.custom if own.custom is not None else encoder_class(own.name)
                    for own in (encoders['x'], encoders['y'])]
    # Y takes X's width and depth where its own are unset, as models.factory.build_critic builds it.
    x_depth = depth(model.hidden_dim, model.n_layers)
    y_depth = depth(model.hidden_dim_y if model.hidden_dim_y is not None else model.hidden_dim,
                    model.n_layers_y if model.n_layers_y is not None else model.n_layers)
    sides = [(x_cls, x_depth), (y_cls, y_depth)] if embeds_each_side(critic) else []
    # The MLPs around the encoders. The concat critic's network is built at the depth of the call. The
    # hybrid critic's head and the head of a difference term's branched encoder
    # (neural_mi/models/embeddings.py, BranchedEncoder) always have a hidden layer.
    if not embeds_each_side(critic):
        head_depth = x_depth
    elif getattr(CRITICS.get(critic), 'has_mlp_head', False) or several_terms:
        head_depth = 1
    else:
        head_depth = None
    # A frozen encoder trains an MLP head on top of it at the depth of its side (FrozenEncoder), unless it names a
    # frozen part of its own and trains the rest of itself. The X encoder of several terms is a BranchedEncoder,
    # which names the frozen parts of its branches.
    frozen_sides = [(bool(model.freeze_encoder), x_cls, x_depth, several_terms),
                    (bool(model.freeze_encoder_y if own_y else model.freeze_encoder), y_cls, y_depth, False)]
    frozen_heads = [depth for frozen, cls, depth, branched in frozen_sides
                    if sides and frozen and not branched and not hasattr(cls, 'frozen_part')]

    def reads(cls, name, n_layers):
        if cls is None:          # an unknown encoder, which the build refuses
            return True
        if cls in ENCODERS.values() or cls is TorchvisionEncoder:
            return cls.reads(name, n_layers)
        return names(cls, name) or (name == 'use_bias' and accepts_kwarg(cls, 'use_bias'))

    def head_reads(name):
        if name not in MLP.head_settings:
            return False
        return ((head_depth is not None and MLP.reads(name, head_depth))
                or any(MLP.reads(name, depth) for depth in frozen_heads))

    # The setting that makes an MLP of this call a single linear layer, for the text of the warning.
    of_x = 'hidden_dim=[]' if model.hidden_dim == [] else 'n_layers=0'
    linear = [of_x] if (x_cls is MLP and x_depth == 0 and sides) or head_depth == 0 else []
    if sides and y_cls is MLP and y_depth == 0:
        linear.append('hidden_dim_y=[]' if model.hidden_dim_y == [] else
                      of_x if model.hidden_dim_y is None and model.hidden_dim == [] else
                      'n_layers_y=0' if model.n_layers_y == 0 else 'n_layers=0')
    linear = ' and '.join(f"Model({item})" for item in dict.fromkeys(linear))

    ignored = []
    for name in MODEL_SETTINGS:
        # check_encoders stops a call whose encoder of X has no weights to load, so the warning would come
        # before that stop. A class that declares weights and does not take the switch leaves it unread.
        if name not in chosen or (name == 'use_pretrained_weights' and sides
                                  and not getattr(x_cls, 'has_pretrained_weights', False)):
            continue
        if any(reads(cls, name, n) for cls, n in sides) or head_reads(name):
            continue
        where = [f"'{key}'" for key, cls in ENCODERS.items() if name in cls.settings]
        if name in TorchvisionEncoder.settings:
            where.append("'resnet18' and the other networks of torchvision")
        text = (f"the encoder {where[0]}" if len(where) == 1 else f"the encoders {listed_as(where)}") if where else ""
        if name in MLP.head_settings:
            text += (" and to the MLP heads of Model(critic='hybrid') or Model(critic='concat'), of a difference "
                     "quantity and of a frozen encoder")
        if linear and name in (MLP.head_settings if head_depth == 0 else MLP.settings):
            text += (f", but an MLP without a hidden layer ({linear}) is one linear layer and reads only "
                     f"Model(use_bias=...)")
        if name == 'dropout' and any(cls in ENCODERS.values() and cls is not MLP
                                     and 'dropout' in cls.settings for cls, _ in sides):
            text += (", but a recurrent encoder applies it between stacked layers, and Model(n_layers=1) stacks "
                     "none")
        ignored.append(([name], f"{named_settings([name])} (applies to {text.strip()})"))
    # The switches of Y apply to a Y side with an encoder of its own. Any other Y side is built like X.
    switches_y = [name for name in ('use_pretrained_weights_y', 'freeze_encoder_y') if name in chosen]
    if switches_y and sides and not own_y:
        ignored.append((switches_y, f"{named_settings(switches_y)} (applies to a Y side with an encoder of its own, "
                                    f"set by Model(encoder_y=...) or Model(custom_encoder_y=...))"))
    # A class of the caller takes the place of the name of an encoder, so the call does not read the name.
    for name in ('encoder', 'encoder_y'):
        if embeds_each_side(critic) and name in chosen and getattr(model, f'custom_{name}') is not None:
            ignored.append(([name], f"{named_settings([name])} (Model(custom_{name}=...) takes its place)"))
    if (critic == 'concat' and 'max_rows_at_once' in chosen
            and not ConcatCritic.reads_max_rows_at_once(bool(model.use_variational), x_depth)):
        ignored.append((['max_rows_at_once'],
                        "Model(max_rows_at_once=...) (Model(critic='concat') reads it only for a variational "
                        "network and for a network without a hidden layer)"))
    if not embeds_each_side(critic):
        unbuilt = [name for name in _ENCODER_ONLY if name in chosen]
        if unbuilt:
            ignored.append((unbuilt, f"{named_settings(unbuilt)} (Model(critic='{critic}') scores the raw pair "
                                     f"with one MLP and builds no encoder)"))
    return ignored


def named_settings(names) -> str:
    """The settings ``names`` in a message, each in the call of its group, as ``Model(hidden_dim=...)``."""
    return listed_as([setting_place(name).removeprefix('nmi.') for name in names])


_DECODER_SETTINGS = ('reconstruction_weight', 'reconstruction_weight_x', 'reconstruction_weight_y',
                     'decoder_output_activation_x', 'decoder_output_activation_y')
# The thresholds that only the warnings about the log(n) ceiling of an estimator read. A network of any estimator
# reads saturated_above_ceiling_fraction for the saturated_epoch_fraction of its result.
_CEILING_THRESHOLDS = ('warn_ceiling_fraction_above', 'warn_saturated_epoch_fraction_above')


def _rotation_settings_ignored(output: Optional[Output], chosen: Optional[set] = None) -> List[Tuple[List[str], str]]:
    """The rotation settings in ``output`` that nothing in this call reads.

    The final embeddings are rotated when they are returned, and the per-epoch
    history when it is tracked.
    """
    if output is None:
        return []
    returned, tracked = bool(output.return_embeddings), bool(output.track_embeddings)
    rotated = bool(output.return_rotated_embeddings)
    asked = (lambda name: name in chosen) if chosen is not None else (lambda name: getattr(output, name) is not None)
    ignored = []
    if asked('return_rotated_embeddings') and not (returned or tracked):
        ignored.append((['return_rotated_embeddings'],
                        "Output(return_rotated_embeddings=...) (needs Output(return_embeddings=True) or "
                        "Output(track_embeddings=...))"))
    if asked('rotate_each_epoch') and not (rotated and tracked):
        ignored.append((['rotate_each_epoch'], "Output(rotate_each_epoch=...) (needs Output(track_embeddings=...) "
                                               "and Output(return_rotated_embeddings=True))"))
    if asked('return_rotation_matrices') and not rotated:
        ignored.append((['return_rotation_matrices'], "Output(return_rotation_matrices=...) (needs "
                                                      "Output(return_rotated_embeddings=True))"))
    return ignored


# The settings that choose the encoder of each side and how it is loaded and trained, and the estimator, which
# decides whether any encoder is built (check_encoders).
ENCODER_CHOICES = ('estimator', *SIDE_ENCODER_SETTINGS, 'use_pretrained_weights', 'freeze_encoder',
                   'use_pretrained_weights_y', 'freeze_encoder_y')


def check_encoders(params: Dict[str, Any], analysis: str, grid_keys=()) -> None:
    """The encoders of one configuration of a call, checked before any work. ``grid_keys`` are the keys of the grid
    of the call, so that the refusal of an encoder of the grid says so, as the refusal of every value of a grid does.

    An encoder that neither the library nor torchvision knows stops the call. So does
    ``use_pretrained_weights=True`` for an encoder without weights to load. A frozen encoder with random weights
    warns. The last two checks need a network: a ``custom_critic``, a critic without an encoder per side and an
    estimator that trains no network skip them. A Y side with an encoder of its own (``encoder_y`` or
    ``custom_encoder_y``) reads the switches of Y. Any other Y side is built like X, so the checks of X cover it.
    """
    for key in ('encoder', 'encoder_y'):
        name = params.get(key)
        if isinstance(name, str) and encoder_class(name) is None:
            raise unknown_encoder(name, key, f"{setting_place(key)} in sweep_grid" if key in grid_keys else None)
    critic = params.get('critic') or _default_critic(analysis)
    if (params.get('custom_critic') is not None or not embeds_each_side(critic)
            or not trains_network(params.get('estimator') or default_of('estimator'))):
        return
    encoders = side_encoders(params)
    sides = [('', encoders['x'])]
    if encoders['y'].of_y:
        sides.append(('_y', encoders['y']))
    for suffix, (_, name, custom) in sides:
        load, freeze = params.get(f'use_pretrained_weights{suffix}'), params.get(f'freeze_encoder{suffix}')
        shown = (f"custom_encoder{suffix}={getattr(custom, '__name__', custom)}" if custom is not None
                 else f"encoder{suffix}={name!r}")
        has_weights = (getattr(custom, 'has_pretrained_weights', False) if custom is not None
                       else loads_pretrained_weights(name))
        if load and not has_weights:
            own = " A class of your own loads its own weights when it is built." if custom is not None else ""
            raise ValueError(
                f"Model(use_pretrained_weights{suffix}=True) loads the trained weights of a network of torchvision, "
                f"such as Model(encoder{suffix}='resnet18'). Model({shown}) has no weights to load.{own}"
            )
        if freeze and not load and custom is None:
            how = (f"Model(use_pretrained_weights{suffix}=True) loads its trained weights." if has_weights else
                   f"Model(use_pretrained_weights{suffix}=True) loads the trained weights of a network of "
                   f"torchvision, such as Model(encoder{suffix}='resnet18').")
            rest = ("Only its MLP head trains, with a channel adapter where the images need one."
                    if encoder_class(name) is TorchvisionEncoder else "Only the head on top of it trains.")
            warnings.warn(
                f"Model({shown}) is frozen with random weights. {rest} {how}",
                UserWarning, stacklevel=user_stacklevel(),
            )


# The settings that say which network takes a list of widths and which depth stands beside the list.
WIDTH_AND_DEPTH_SETTINGS = ('hidden_dim', 'n_layers', 'hidden_dim_y', 'n_layers_y', 'hidden_dim_head',
                            'n_layers_head', *SIDE_ENCODER_SETTINGS)


def warn_depths_beside_a_list(settings: dict, sweep_grid: Optional[dict], set_by_caller: set) -> None:
    """Warn about each depth that the caller set beside a list of widths, in every configuration of a grid.

    A network that takes a list of widths has one hidden layer for each width, so it does not read its
    depth. A call can name three such pairs: ``hidden_dim`` with ``n_layers``, the widths of Y with
    ``n_layers_y`` and ``hidden_dim_head`` with ``n_layers_head``. Each network is judged as
    :func:`neural_mi.models.factory.build_critic` builds it. The encoder of Y takes the widths of X where
    ``hidden_dim_y`` is unset and the depth of X where ``n_layers_y`` is unset. The head exists for
    ``critic='hybrid'`` only.
    A depth that equals the number of widths agrees with the list and is not named. A custom critic and a
    custom encoder read the two settings as they like, and an encoder that takes one width refuses a list
    when it is built, so none of them is judged. Each warning says how to ask for that many layers of
    one width.
    """
    found = OrderedDict()
    for params in grid_settings(settings, sweep_grid, WIDTH_AND_DEPTH_SETTINGS):
        if params.get('custom_critic') is not None:
            continue
        critic = setting(params, 'critic')
        each_side = embeds_each_side(critic)
        widths_x, own_y = params.get('hidden_dim'), params.get('hidden_dim_y')
        widths_y, widths_head = (widths_x if own_y is None else own_y), params.get('hidden_dim_head')
        depth_x, depth_y, depth_head = params.get('n_layers'), params.get('n_layers_y'), params.get('n_layers_head')
        encoders = side_encoders(params)
        takes_x, takes_y = [own.custom is None and takes_width_list(own.name)
                            for own in (encoders['x'], encoders['y'])]

        pairs = []   # (the list, its name, the networks that take it, the names of the pair, the depth)
        if isinstance(widths_x, list) and 'n_layers' in set_by_caller and depth_x != len(widths_x):
            # Y reads the depth of X only where it has neither a list nor a depth of its own.
            sides = ['X'] * takes_x + ['Y'] * (takes_y and own_y is None and depth_y is None)
            who = ("the network of critic='concat' has" if not each_side
                   else f"the encoder of {sides[0]} has" if len(sides) == 1
                   else "the encoders of X and Y have" if sides else None)
            pairs.append((widths_x, 'hidden_dim', who, 'hidden_dim', 'n_layers', depth_x))
        if each_side and takes_y and isinstance(widths_y, list) and depth_y not in (None, len(widths_y)):
            pairs.append((widths_y, 'hidden_dim' if own_y is None else 'hidden_dim_y', "the encoder of Y has",
                          'hidden_dim_y', 'n_layers_y', depth_y))
        # An empty list for the head is refused when the head is built.
        head = CRITICS.get(critic)
        if (head is not None and head.has_mlp_head and head.embeds_each_side and isinstance(widths_head, list)
                and widths_head
                and depth_head not in (None, len(widths_head))):
            pairs.append((widths_head, 'hidden_dim_head', "the head of the hybrid critic has",
                          'hidden_dim_head', 'n_layers_head', depth_head))
        for widths, name, who, own, depth_name, depth in pairs:
            if who is None:
                continue
            width = widths[0] if widths else default_of('hidden_dim')
            remedy = (f"For no hidden layer, pass the empty list {own}=[]." if depth == 0 else
                      f"For {depth} hidden layer{'' if depth == 1 else 's'} of width {width}, pass "
                      f"{own}={width} and {depth_name}={depth}.")
            found[(name, str(widths), who, depth_name, depth, remedy)] = None
    for name, widths, who, depth_name, depth, remedy in found:
        reads = 'do' if who.endswith('have') else 'does'
        warnings.warn(
            f"{name}={widths} is a list, so {who} one hidden layer for each of its widths and {reads} not "
            f"read {depth_name}={depth}. {remedy}",
            UserWarning, stacklevel=user_stacklevel(),
        )


# The settings that the loss of a network with decoders or a variational encoder reads.
LOSS_SETTINGS = ('use_decoder', 'use_variational', 'mi_weight', 'reconstruction_weight', 'reconstruction_weight_x',
                  'reconstruction_weight_y')


def announce_loss(params: dict) -> None:
    """Say what mi_weight and the reconstruction weights of one configuration mean whenever the bottleneck terms are
    in play, and warn about a reconstruction weight that outweighs the MI term."""
    variational = bool(setting(params, 'use_variational'))
    if setting(params, 'use_decoder'):
        mi_weight = float(setting(params, 'mi_weight'))
        lam_x = reconstruction_weight_of(params, 'x')
        lam_y = reconstruction_weight_of(params, 'y')
        if variational:
            logger.info(
                f"With decoders and a variational encoder the loss is "
                f"KL - mi_weight * (MI - reconstruction_weight_x * rec_x - reconstruction_weight_y * rec_y). "
                f"Each reconstruction weight is measured against the MI term. The effective weight of each "
                f"reconstruction is mi_weight times its weight. At Model(mi_weight={mi_weight:g}) it is "
                f"{mi_weight * float(lam_x):.4g} for reconstruction_weight_x and {mi_weight * float(lam_y):.4g} for "
                f"reconstruction_weight_y. Lower the reconstruction weights to hold the reconstruction further back."
            )
        else:
            logger.info(
                f"With decoders the loss is "
                f"-(MI - reconstruction_weight_x * rec_x - reconstruction_weight_y * rec_y). Each reconstruction "
                f"weight is measured against the MI term and carries its full weight here. The weights are "
                f"reconstruction_weight_x={float(lam_x):.4g} and reconstruction_weight_y={float(lam_y):.4g}. "
                f"Model(mi_weight=...) applies only once a variational encoder supplies a KL term."
            )
        for name, value in (('reconstruction_weight_x', lam_x), ('reconstruction_weight_y', lam_y)):
            if float(value) >= 1.0:
                warnings.warn(
                    f"Model({name}={float(value):g}) weighs the reconstruction at least as "
                    f"heavily as the mutual information that it is there to regularise. "
                    f"The reconstruction weights are relative to the MI term. Values well below 1 are "
                    f"the usual choice.",
                    UserWarning, stacklevel=user_stacklevel(),
                )
    elif variational:
        logger.info(
            f"With a variational encoder the loss is KL - mi_weight * MI. "
            f"Model(mi_weight={float(setting(params, 'mi_weight')):g}) sets how far the MI term "
            f"outweighs the KL penalty on the embedding."
        )


def _default_critic(analysis: str) -> str:
    """The critic that a call of ``analysis`` builds when it names none: the critic of the analysis, or the default of
    the schema."""
    return ANALYSES[analysis].critic or default_of('critic')


def _unread_settings(analysis: str, model: Optional[Model], training: Optional[Training],
                     output: Optional[Output] = None, split: Optional[Split] = None,
                     estimator: Optional[Estimator] = None,
                     chosen: Optional[set] = None, several_terms: bool = False,
                     evaluation: Optional[Evaluation] = None, rows_move: bool = False,
                     preprocessing: Optional[Preprocessing] = None, kinds=frozenset(), rate: bool = False
                     ) -> List[Tuple[List[str], str]]:
    """The Model, Training, Evaluation, Output and Split settings that nothing this call builds or runs reads, and the
    settings of ``preprocessing`` that the data check reads for no signal of the call.

    Each group is the settings' names and the text that says why. ``chosen``
    names the settings asked about. ``several_terms`` says that each estimate of
    the call trains the terms of a quantity of several terms. By default they are the settings that the caller
    wrote, also at their default value: a group holds None for a setting that the caller did not write. The
    settings warning and the grid check both ask here: a
    setting nothing reads is ignored with a warning, and a grid over one is
    refused (:func:`check_grid`). ``rows_move`` says that the rows of the call can move: a window of the call cuts
    them, or a stride above one thins the rows of a quantity over time. The plan of such a call keeps a step at
    the end of its grid for the offset of the rows (``RowPlan.shift``), so every estimator reads
    ``use_random_window_offset``. ``kinds`` holds the kind of each signal of the call and ``rate`` says whether the
    call estimates a rate quantity (:func:`neural_mi.data.check.unread_checks`).
    """

    def set_away(cfg, name):
        if cfg is None or not hasattr(cfg, name):
            return False
        if chosen is not None:
            return name in chosen
        return getattr(cfg, name) is not None

    checks = []
    if preprocessing is not None:
        network = model.settings() if model is not None else {}
        reasons = unread_checks(
            preprocessing, kinds, rate,
            encoders_scale(setting(network, 'use_input_scaling'), network.get('custom_critic')),
            direct_reading({'estimator': default_of('estimator'), **(estimator.settings() if estimator else {})}))
        for reason in dict.fromkeys(reasons.values()):
            unread = [name for name, why in reasons.items() if why == reason and set_away(preprocessing, name)]
            if unread:
                checks.append((unread, f"{named_settings(unread)} ({reason})"))

    groups = []
    if estimator is not None and not trains_network(estimator.name):
        # Nothing is trained, so every Model, Training, Evaluation and Split setting goes unread. So does every
        # Output setting but the units of the result.
        unread = sorted(f.name for cfg in (model, training, evaluation, split, output) if cfg is not None
                        for f in fields(cfg) if set_away(cfg, f.name) and f.name not in _CALL_LEVEL_CHECKS
                        and f.name != 'units' and not (rows_move and f.name == 'use_random_window_offset'))
        if unread:
            groups.append((unread, f"{named_settings(unread)} (Estimator('{estimator.name}') trains no network "
                                   f"and estimates on every row)"))
        return groups + checks

    model_set = {f.name for f in fields(model) if set_away(model, f.name)} if model is not None else set()
    # Without a variational encoder the loss has no KL term, so nothing reads mi_weight.
    no_kl = ([(['mi_weight'], "Model(mi_weight=...) (Model(use_variational=True) only)")]
             if 'mi_weight' in model_set and not (model.use_variational or False) else [])
    if model is not None and model.custom_critic is not None:
        takes = critic_recipe_takes(model.custom_critic)
        taken = set(CRITIC_SETTINGS) if takes is None else takes
        # The trainer reads use_variational and mi_weight whatever builds the critic:
        # the loss is the KL term the critic returns minus mi_weight times the MI term.
        others = sorted(model_set - {'custom_critic', 'use_variational', 'mi_weight'} - taken)
        if others:
            groups.append((others, f"{named_settings(others)} (Model(custom_critic=...) builds the critic and takes "
                                   f"only the settings that it names)"))
        groups += no_kl
    else:
        if model is not None:
            groups += _unread_model_settings(analysis, model, model_set, several_terms)
        critic = (model.critic if model is not None else None) or _default_critic(analysis)
        head = [n for n in _HEAD_SETTINGS if n in model_set]
        if set_away(training, 'learning_rate_factor_head'):
            head.append('learning_rate_factor_head')
        # The head settings are read by the head that scores the two embeddings (CRITICS, has_mlp_head and
        # embeds_each_side).
        spec = CRITICS.get(critic)
        if head and not (spec is not None and spec.has_mlp_head and spec.embeds_each_side):
            groups.append((head, f"{named_settings(head)} (Model(critic='hybrid') only)"))
        groups += no_kl
        decoder = [n for n in _DECODER_SETTINGS if n in model_set]
        if decoder and not (model.use_decoder or False):
            groups.append((decoder, f"{named_settings(decoder)} (Model(use_decoder=True) only)"))
    for key, through in ANALYSES[analysis].sets_itself.items():
        if key in model_set:
            groups.append(([key], f"{named_settings([key])} ({named(analysis)} sets it from {through})"))
    groups += _rotation_settings_ignored(output, chosen)
    if split is not None and (split.train_indices is not None or split.test_indices is not None):
        keys = ('split_method', 'train_fraction', 'n_test_blocks', 'split_gap_fraction')
        replaced = [key for key in keys if set_away(split, key)]
        if replaced:
            groups.append((replaced, f"{named_settings(replaced)} (Split(train_indices=...) and "
                                     f"Split(test_indices=...) replace the split)"))
    elif split is not None and split.split_method == 'random':
        blocked = [key for key in ('n_test_blocks', 'split_gap_fraction') if set_away(split, key)]
        if blocked:
            groups.append((blocked, f"{named_settings(blocked)} (Split(split_method='blocked') only)"))
    # The function of the caller replaces the two filters where it is set, whichever settings are asked about.
    if evaluation is not None and evaluation.custom_smoothing_fn is not None:
        filters = [key for key in ('curve_smoothing_sigma', 'curve_median_window') if set_away(evaluation, key)]
        if filters:
            groups.append((filters, f"{named_settings(filters)} (Evaluation(custom_smoothing_fn=...) smooths the "
                                    f"held-out curve in their place)"))
    if set_away(training, 'scheduler_params') and training.scheduler is None:
        groups.append((['scheduler_params'], "Training(scheduler_params=...) (Training(scheduler=...) only)"))
    thresholds = [key for key in _CEILING_THRESHOLDS if set_away(evaluation, key)]
    if thresholds and not has_log_n_ceiling((estimator and estimator.name) or default_of('estimator')):
        bounded = [f"Estimator('{name}')" for name in ESTIMATORS if has_log_n_ceiling(name)]
        groups.append((thresholds, f"{named_settings(thresholds)} ({listed_as(bounded, 'or')} only)"))
    if set_away(evaluation, 'warn_error_amplification_above') and not several_terms:
        groups.append((['warn_error_amplification_above'],
                       "Evaluation(warn_error_amplification_above=...) (a quantity of several terms only)"))
    return groups + checks


def _fixed_beside_the_grid(grid: Optional[dict], configs, estimator: Optional[Estimator],
                           records: Optional[Dict[str, Any]]) -> List[Tuple[List[str], str]]:
    """The settings that the caller fixed in a group (``configs``), in the estimator or in the record of a signal and
    that a key of ``grid`` also sets, each with its fixed value. Every configuration reads the value of the grid, so
    the fixed value goes unread. ``records`` holds the record of each signal by the name of its stream."""
    groups = []
    for key in grid or {}:
        reason = f"sweep_grid sets {key} in every configuration"
        for cfg in configs:
            if cfg is not None and key in {f.name for f in fields(cfg)} and getattr(cfg, key) is not None:
                groups.append(([key], f"{type(cfg).__name__}({key}={getattr(cfg, key)!r}) ({reason})"))
        if estimator is not None and (key in estimator.options or (key == 'estimator' and estimator.name is not None)):
            written = ([repr(estimator.name)] if estimator.name is not None else []) + (
                [f"{key}={estimator.options[key]!r}"] if key in estimator.options else [])
            groups.append(([key], f"Estimator({', '.join(written)}) ({reason})"))
        for name, record in (records or {}).items():
            fixed = record.settings()
            if key in fixed:
                groups.append(([key], f"{type(record).__name__}({key}={fixed[key]!r}) of {signal_name(name)} ({reason})"))
    return groups


def warn_ineffective_settings(analysis: str, model: Optional[Model], training: Optional[Training],
                               output: Optional[Output] = None, split: Optional[Split] = None,
                               estimator: Optional[Estimator] = None, several_terms: bool = False,
                               evaluation: Optional[Evaluation] = None, rows_move: bool = False,
                               grid: Optional[dict] = None, records: Optional[Dict[str, Any]] = None,
                               device: Any = None, preprocessing: Optional[Preprocessing] = None,
                               kinds=frozenset(), rate: bool = False) -> None:
    """Warn about Model, Training, Evaluation, Output, Split and Preprocessing settings that this call would ignore,
    about a setting of a group, of the estimator or of the record of a signal that a key of ``grid`` also sets, and
    about ``device`` where no estimator of the call trains a network.

    A setting counts when the caller wrote it, also at its default value. With a grid over a setting of a group or
    over the estimator, a setting has no effect when no configuration of the grid reads it
    (:func:`_configurations`). The warning then gives the reason of the first configuration. ``rows_move`` says
    that the rows of the call can move, ``kinds`` gives the kinds of its signals and ``rate`` says whether it
    estimates a rate quantity (:func:`_unread_settings`). ``records`` holds the record of each signal by the name of
    its stream. ``device`` is the argument of the call, None when the call does not write it.
    """
    fixed = {Model: model, Training: training, Output: output, Evaluation: evaluation, Split: split,
             Preprocessing: preprocessing}
    call = dict(several_terms=several_terms, rows_move=rows_move, kinds=kinds, rate=rate)
    if any(key == 'estimator' or key in {f.name for f in fields(cls)} for key in grid or {} for cls in fixed):
        written = {f.name for cfg in fixed.values() if cfg is not None for f in fields(cfg)
                   if getattr(cfg, f.name) is not None}
        points = _configurations(grid, {cls: cfg or cls() for cls, cfg in fixed.items()}, estimator)

        def unread(point, chosen):
            at, estimator_at = point
            return _unread_settings(analysis, at[Model], at[Training], at[Output], at[Split], estimator_at,
                                    chosen=chosen, evaluation=at[Evaluation], preprocessing=at[Preprocessing], **call)

        # The settings that no configuration has read so far. The loop ends when none is left.
        first = next(points)
        nowhere = written & {name for group, _ in unread(first, written) for name in group}
        for point in points:
            if not nowhere:
                break
            nowhere &= {name for group, _ in unread(point, written) for name in group}
        groups = unread(first, nowhere) if nowhere else []
    else:
        groups = _unread_settings(analysis, model, training, output, split, estimator, evaluation=evaluation,
                                  preprocessing=preprocessing, **call)
    groups += _fixed_beside_the_grid(grid, (model, training, evaluation, output, split), estimator, records)
    # The device is the device of the networks, so a call whose estimators train none does not read it.
    estimators = list(dict.fromkeys(getattr(value, 'name', value) for value in (
        (grid or {}).get('estimator') or [(estimator and estimator.name) or default_of('estimator')])))
    if device is not None and not any(trains_network(name) for name in estimators):
        written = listed_as([f"Estimator('{name}')" for name in estimators])
        groups.append((['device'], f"device=... ({written} {'trains' if len(estimators) == 1 else 'train'} no "
                                   f"network)"))
    if groups:
        warn_ignored_settings(listed_as([text for _, text in groups]))


def check_requests(analysis: str, model: Optional[Model], output: Optional[Output], sweep_grid: Optional[dict],
                    has_y: bool, permutation: bool, rigorous: bool, several_terms: bool = False,
                    function: Optional[str] = None, directed: bool = False) -> None:
    """Refuse, before any work, what the call asks of an analysis or critic that cannot give it: the rigorous
    correction, a permutation null, returned embeddings, or the embeddings of a critic that has none. What each
    analysis accepts is its entry of analysis/analyses.py, ANALYSES."""
    spec = ANALYSES[analysis]
    several = several_terms
    if several:
        refuse(analysis, 'several_terms', 'A quantity of several terms', function=function)
    if rigorous:
        refuse(analysis, 'rigorous', 'The rigorous correction', function=function)
    if permutation:
        refuse(analysis, 'permutation', 'permutation=True', function=function,
               advice=f"Permutation testing is available for "
                      f"{' and '.join(named(m) for m in ANALYSES if refusal(m, 'permutation') is None)}.")
        if not has_y:
            moved = "the source against the target" if directed else f"{signal_name('x')} against it"
            raise ValueError(
                f"permutation=True needs a second signal, because the null moves {moved}. "
                f"The pairs of the channels of one recording move together and leave no null to compute."
            )
    flags = [k for k in ('return_embeddings', 'track_embeddings', 'return_rotated_embeddings',
                         'return_rotation_matrices') if output is not None and getattr(output, k)]
    if flags:
        refuse(analysis, 'embeddings', f"Output({flags[0]}=...)", several_terms=several, rigorous=rigorous,
               function=function,
               advice=(f"{named(analysis, function)} without rigorous returns the embeddings of its networks."
                       if rigorous and not several else "Call mi() on the pair whose embeddings you want."))
    if spec.reads_embeddings and (model is None or model.custom_critic is None):
        critics = {(model.critic if model is not None else None) or _default_critic(analysis)}
        if 'critic' in (sweep_grid or {}):
            critics |= set(sweep_grid['critic'])
        cannot = sorted(c for c in critics if not embeds_each_side(c))
        if cannot:
            raise ValueError(
                f"{named(analysis, function)} reads the embedding of each side from the critic. "
                f"Model(critic='{cannot[0]}') gives none, because it scores the two sides together. The default "
                f"Model(critic='{_default_critic(analysis)}') and Model(critic='separable') give one."
            )


def entry_of(key: str) -> Tuple[Optional[Dict[str, Any]], Optional[list]]:
    """The entry of the setting ``key``, of the schema or of a processor, with the values that a registry holds for
    it, or ``(None, None)`` for a key without an entry."""
    if key in BASE_PARAMS_SCHEMA:
        return BASE_PARAMS_SCHEMA[key], ALLOWED_VALUES.get(key)
    for settings in PROCESSOR_SETTINGS.values():
        if key in settings:
            return settings[key], RECORD_CHOICES.get(key)
    return None, None


# The settings that name a device, with the words that each takes beside a device.
_DEVICES = {'device': (), 'dataset_device': ('auto',)}

# The dicts of settings whose keys depend on another setting: the keys of an optimiser and of a scheduler.
_KEYED = {'optimizer_params': 'optimizer', 'scheduler_params': 'scheduler'}
_AUGMENTATIONS = ('augmentation_params', 'augmentation_params_x', 'augmentation_params_y')


def _check_setting(key: str, value: Any, place: Optional[str] = None, trains: bool = True) -> None:
    """One value of the setting ``key`` against its entry, and a device against the kinds of device. The device that
    holds the rows must be a device of this machine. So must the device of the networks where a network trains
    (``trains``), because a call that trains none does not read it."""
    entry, choices = entry_of(key)
    place = place or setting_place(key)
    check_value(place, entry, value, choices)
    if key in _DEVICES:
        check_device(place, value, _DEVICES[key], here=trains or key != 'device')


def _check_keys(params: Dict[str, Any]) -> None:
    """The keys of the dicts of settings of one configuration: the keys of ``optimizer_params`` and of
    ``scheduler_params`` against the optimiser and the scheduler, and the augmentations. An unknown key gets the
    message of the rule on a name."""
    for key, owner in _KEYED.items():
        given, chosen = params.get(key), setting(params, owner)
        taken = keywords_taken(owner, chosen) if given else None
        if taken is None:
            continue
        cls = class_of(owner, chosen)
        written = (f"{setting_place(owner)[:-len('...)')]}{chosen.__name__})" if isinstance(chosen, type)
                   else setting_with(owner, chosen))
        listed = (f"help({cls.__module__}.{cls.__qualname__}) lists the settings that it takes." if cls is not None
                  else f"reference/PARAMETERS.md lists the settings of {written}.")
        if owner == 'optimizer':
            listed += " nmi.Training(learning_rate=...) sets the learning rate."
        place = Place(f"{setting_place(key)} takes no setting `{{name}}` beside {written}.", taken, listed)
        for name in given:
            if name not in taken:
                raise name_error(place, name)
    for key in _AUGMENTATIONS:
        check_augmentations(key, params.get(key))


def _own_place(analysis: str, key: str) -> str:
    """How a message writes the setting ``key`` of an analysis: as an argument of its function, as in
    ``dimensionality(n_restarts=...)``."""
    function = ANALYSES[analysis].function
    return f"{function}({key}=...)" if function is not None else f"{key}=..."


def check_values(*, settings: Optional[Dict[str, Any]] = None, grid: Optional[Dict[str, list]] = None,
                 analysis: Optional[str] = None, own: Optional[Dict[str, Any]] = None,
                 rigorous: Optional[Dict[str, Any]] = None, permutation: Optional[Dict[str, Any]] = None,
                 arguments: Optional[Dict[str, Any]] = None, window: Optional[Dict[str, Any]] = None,
                 lag: Any = None) -> None:
    """Every value that a call gives, against its entry (:func:`neural_mi.places.check_value`), before the checks
    that read the values of settings and before any work. ``engine.resolve_call`` calls it first. Only the checks of
    ``pairwise``, of a custom critic, of the transforms of ``Preprocessing`` and of the form of the grid come before
    it. They read no value that it checks.

    The values are the settings of the groups (``settings``), each value of the grid, the settings of the analysis
    (``own``), of the rigorous correction and of the permutation test, the arguments of the call, its window and its
    lag. A setting of a group or a key of the grid takes the entry of the schema or of a processor, and a message
    names the setting in its group (:func:`neural_mi.places.setting_place`). A device must be a CPU or a GPU. The
    device that holds the rows must be on this machine, and so must the device of the networks where a network
    trains. The keys of ``optimizer_params``, of ``scheduler_params`` and of the augmentations are checked in every
    configuration of the grid. The records of the signals are checked where the call reads them
    (:func:`neural_mi.data.plan.check_record_settings`). The windows and the stride of a quantity over time are
    checked where the quantity is resolved (``analysis.quantity.resolve_quantity``). A value of None leaves a setting
    unset.
    """
    for key, value in (settings or {}).items():
        if key in BASE_PARAMS_SCHEMA and value is not None:
            _check_setting(key, value)
    for key, values in (grid or {}).items():
        if key != 'repeat_id' and entry_of(key)[0] is not None:
            for value in values:
                _check_setting(key, value, f"{setting_place(key)} in sweep_grid")
    for params in grid_settings(settings or {}, grid, (*_KEYED, *_KEYED.values(), *_AUGMENTATIONS)):
        _check_keys(params)
    if analysis is not None:
        declared = ANALYSES[analysis].settings
        for key, value in (own or {}).items():
            if key in declared and key != 'pairs' and value is not None:
                check_value(_own_place(analysis, key), declared[key], value)
    for table, given in ((RIGOROUS_SETTINGS, rigorous), (PERMUTATION_SETTINGS, permutation)):
        for key, value in (given or {}).items():
            if value is not None:
                check_value(setting_place(key), table[key], value)
    estimators = (grid or {}).get('estimator') or [(settings or {}).get('estimator') or default_of('estimator')]
    trains = any(trains_network(name) for name in estimators)
    for name, value in (arguments or {}).items():
        if value is None:
            continue
        if name in ARGUMENTS:
            check_value(f"{name}=...", ARGUMENTS[name], value)
        else:
            _check_setting(name, value, f"{name}=...", trains=trains)
    check_window(window)
    for value in (lag if isinstance(lag, (list, tuple, range, np.ndarray)) else [lag]):
        if value is not None:
            check_value("lag=...", BASE_PARAMS_SCHEMA['lag'], value)


def check_estimator_options(estimator: Optional[Estimator], grid: Optional[Dict[str, Any]]) -> None:
    """Refuse an option that an estimator of the call does not have, before any work. The estimators of the call are
    the values of the key ``estimator`` of the grid, or else the name of ``estimator``. An option is one of
    ``nmi.Estimator(...)`` or a key of the grid. The values of the options were checked before
    (:func:`check_values`)."""
    fixed = estimator.name if estimator is not None and estimator.name is not None else default_of('estimator')
    names = [name for name in (grid or {}).get('estimator', [fixed]) if name in ESTIMATORS]
    options = {option for name in ESTIMATORS for option in options_of(name)}
    in_grid = [key for key in grid or {} if key in options]
    for name in names:
        for option in list(estimator.options if estimator is not None else ()) + in_grid:
            if option not in options_of(name):
                raise name_error(estimator_place(name), option)


def check_custom_split(analysis: str, train_indices, test_indices, processed: bool, rigorous: bool, lag,
                        by_offsets: bool, function: Optional[str] = None) -> None:
    """Refuse custom split indices wherever they would index the wrong rows.

    The indices address the rows the network trains on. They mean what the
    caller intends only when those rows are the ones the caller passed.
    """
    if (train_indices is None) != (test_indices is None):
        raise ValueError(
            "Split(train_indices=...) and Split(test_indices=...) are used together. "
            "Pass both or neither."
        )
    reason = refusal(analysis, 'custom_split', rigorous=rigorous, by_offsets=by_offsets)
    if reason is None and lag:
        reason = 'it shifts one half of the data in time by lag'
    if reason is None and processed:
        reason = 'it windows the data first and trains on the windows it builds'
    if reason is not None:
        raise ValueError(
            f"Split(train_indices=..., test_indices=...) indexes the rows the network trains on. It is not "
            f"available for {named(analysis, function)}, because {reason}. The indices would then address rows other "
            f"than the ones you passed. Pass the prepared rows as the data or split with "
            f"Split(split_method=...) and Split(train_fraction=...)."
        )
