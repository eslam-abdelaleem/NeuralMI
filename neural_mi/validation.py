# neural_mi/validation.py
"""Provides classes for validating input data and parameters.

This module contains validators that are used by the main `run` function to
ensure that the provided data and hyperparameters are valid and compatible
before starting a potentially long-running analysis.
"""
import copy
import inspect as _inspect
import warnings
from dataclasses import fields
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch

from neural_mi.analysis.modes import MODES, refusal, refuse
from neural_mi.config import Estimator, Model, Output, Split, Training
from neural_mi.data.processors import INPUT_SCALINGS
from neural_mi.analysis.ladder import check_rigorous_settings
from neural_mi.defaults import (BASE_PARAMS_SCHEMA, CHECK_SETTINGS, NO_NORM_LAYER, PROCESSOR_PARAMS_SCHEMA,
                                RIGOROUS_SETTINGS, default_of)
from neural_mi.estimators import ESTIMATORS, trains_network
from neural_mi.exceptions import DataShapeError
from neural_mi.messages import logger, user_stacklevel
from neural_mi.models.critics import CRITICS, embeds_each_side
from neural_mi.models.embeddings import ACTIVATIONS, ENCODERS, MLP, NORM_LAYERS
from neural_mi.models.factory import CRITIC_SETTINGS, MODEL_SETTINGS, _accepts_kwarg, _names, critic_recipe_takes
from neural_mi.training.optim import _OPTIMIZERS, _SCHEDULER_NAMES
from neural_mi.training.trainer import SPLIT_MODES
from neural_mi.units import UNITS
from neural_mi.data.plan import rows_line_up

def _check_type(value: Any, expected_type: Any, key: str, context: str) -> None:
    """Raise TypeError unless `value` matches `expected_type`.

    Two deliberate departures from a plain `isinstance` check.

    `bool` is a subclass of `int` in Python, so a plain check lets
    `n_epochs=True` silently validate as an int. Reject `bool` values unless the
    schema explicitly lists `bool` among the expected types.

    An `int` is accepted wherever a `float` is expected, following Python's own
    numeric tower. Without this, `gap_fraction=1` fails while `gap_fraction=1.0`
    succeeds, a distinction no caller expects to have to make, and it
    applies to every float-typed parameter in the schema (`learning_rate=1`,
    `dropout=0`, `beta=1024` and so on). `bool` is still excluded, so
    `dropout=True` does not quietly become 1.0.
    """
    allowed = expected_type if isinstance(expected_type, tuple) else (expected_type,)
    if isinstance(value, bool) and bool not in allowed:
        raise TypeError(f"{context} '{key}' must be of type {expected_type}, got bool ({value!r}).")
    if float in allowed and isinstance(value, int):
        return
    if not isinstance(value, expected_type):
        raise TypeError(f"{context} '{key}' must be of type {expected_type}, got {type(value)}.")


ALLOWED_VALUES = {
    'critic_type': list(CRITICS),
    'embedding_model': list(ENCODERS),
    'split_mode': list(SPLIT_MODES),
    'output_units': list(UNITS),
    'estimator_name': list(ESTIMATORS),
    'optimizer': list(_OPTIMIZERS),
    'scheduler': [None, *_SCHEDULER_NAMES],
    'norm_layer': [None, *NO_NORM_LAYER, *NORM_LAYERS],
    'input_scaling': [None, *INPUT_SCALINGS],
    'activation': [None, *ACTIVATIONS],
}

class DataValidator:
    """Validates the input data for type, shape, and content for two potentially different streams."""
    def __init__(self, x_data: Any, y_data: Any, processor_type_x: Optional[str], processor_type_y: Optional[str]):
        """
        Parameters
        ----------
        x_data : Any
            The data for variable X.
        y_data : Any
            The data for variable Y.
        processor_type_x : str, optional
            The processor type for X ('continuous', 'spike', 'categorical').
        processor_type_y : str, optional
            The processor type for Y ('continuous', 'spike', 'categorical').
        """
        self.x_data, self.y_data = x_data, y_data
        self.proc_type_x, self.proc_type_y = processor_type_x, processor_type_y

    def validate(self):
        """Runs all validation checks in sequence for both data streams."""
        self._validate_stream(self.x_data, 'x_data', self.proc_type_x)
        self._validate_stream(self.y_data, 'y_data', self.proc_type_y)
        self._validate_compatibility()

    def _validate_stream(self, data: Any, name: str, proc_type: Optional[str]):
        """Runs a full validation suite on a single data stream."""
        if data is None: return
        self._validate_type(data, name, proc_type)
        self._validate_shape(data, name, proc_type)
        self._validate_values(data, name, proc_type)

    def _validate_type(self, data: Any, name: str, proc_type: Optional[str]):
        """Validates the base type and dtype of a data stream."""
        if not isinstance(data, (np.ndarray, torch.Tensor, list)):
            raise TypeError(f"{name} must be an np.ndarray, a torch.Tensor or a list. Got {type(data)}.")

        if proc_type in ['continuous', 'categorical']:
            is_numeric = False
            dtype_repr = type(data).__name__
            if isinstance(data, np.ndarray):
                is_numeric = np.issubdtype(data.dtype, np.number)
                dtype_repr = data.dtype
            elif isinstance(data, torch.Tensor):
                is_numeric = data.is_floating_point() or data.is_complex() or \
                             data.dtype in [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8]
                dtype_repr = data.dtype
            elif isinstance(data, list):
                # run()'s own docstring documents `list` as an accepted x_data/y_data
                # type; convert once here (create_dataset does the same downstream)
                # so a numeric list passes validation, and a genuinely non-numeric
                # or malformed one gets this clear error instead of an unrelated
                # AttributeError from `data.dtype` (plain lists have no such attribute).
                try:
                    arr = np.asarray(data)
                    is_numeric = np.issubdtype(arr.dtype, np.number)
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
                    f"{name} must be a 2D array of shape (n_timepoints, n_channels) "
                    f"or a pre-processed 3D tensor. It is a {data.ndim}D array."
                )
            if data.size == 0: raise ValueError(f"{name} is empty.")
        elif proc_type == 'spike':
            if not isinstance(data, list) or len(data) == 0:
                raise TypeError(f"{name} must be a non-empty list of arrays for spike data.")
            for i, spikes in enumerate(data):
                if not isinstance(spikes, np.ndarray) or spikes.ndim != 1:
                    raise TypeError(f"{name}[{i}] must be a 1D np.ndarray.")

    def _validate_values(self, data: Any, name: str, proc_type: Optional[str]):
        """Validates the content of the data (e.g., for NaNs, sorting)."""
        if proc_type == 'spike':
            for i, spikes in enumerate(data):
                if len(spikes) > 0 and np.any(spikes < 0):
                    raise ValueError(f"{name}[{i}] contains negative spike times.")
                if len(spikes) > 1 and not np.all(spikes[:-1] <= spikes[1:]):
                    logger.info(
                        f"{name}[{i}] spike times are not sorted. "
                        "The dataset sorts them."
                    )
        elif proc_type in ['continuous', 'categorical']:
            if isinstance(data, (np.ndarray, torch.Tensor)):
                d_np = data.numpy() if isinstance(data, torch.Tensor) else data
                if np.any(np.isnan(d_np)): raise ValueError(f"{name} contains NaN values.")
                if np.any(np.isinf(d_np)): raise ValueError(f"{name} contains Inf values.")

    def _validate_compatibility(self):
        """Validates that the two data streams are compatible."""
        if self.y_data is None: return
        
        is_x_list = isinstance(self.x_data, list)
        is_y_list = isinstance(self.y_data, list)
        
        if self.proc_type_x == 'spike' and self.proc_type_y == 'spike':
            if is_x_list and is_y_list and len(self.x_data) != len(self.y_data):
                logger.debug(f"x_data has {len(self.x_data)} channels, y_data has {len(self.y_data)}.")
        elif not is_x_list and not is_y_list:
            if self.x_data.ndim == 3 and self.y_data.ndim == 3:
                rows_line_up({'x': self.x_data.shape[0], 'y': self.y_data.shape[0]})


class ParameterValidator:
    """Validates the hyperparameter dictionary provided to the `run` function."""
    def __init__(self, params: Dict[str, Any]):
        """
        Parameters
        ----------
        params : Dict[str, Any]
            A dictionary of parameters, typically generated from `locals()`
            in the `run` function's scope.
        """
        self.params, self.mode = params, params.get("mode")

    def validate(self):
        """Runs all parameter validation checks in sequence."""
        self._validate_required()
        self._validate_base()
        self._validate_processor()
        self._validate_mode_kwargs()

    def _validate_required(self):
        if self.params.get("base_params") is None: raise ValueError("'base_params' is required.")

    def _validate_base(self):
        bp = self.params["base_params"]
        if not isinstance(bp, dict): raise TypeError("'base_params' must be a dictionary.")

        # Check for unknown parameters in base_params
        unknown_keys = set(bp.keys()) - set(BASE_PARAMS_SCHEMA.keys())
        if unknown_keys:
            raise ValueError(f"Unknown parameters: {unknown_keys}. "
                             f"Allowed: {list(BASE_PARAMS_SCHEMA.keys())}")

        # Validate types and values
        for key, value in bp.items():
            schema = BASE_PARAMS_SCHEMA[key]
            # Type check
            expected_type = schema['type']
            _check_type(value, expected_type, key, "Parameter")

            # Min value check (skip for non-scalar types like list/dict)
            if 'min' in schema and value is not None and not isinstance(value, (list, dict, str)) and value < schema['min']:
                raise ValueError(f"Parameter '{key}' must be >= {schema['min']}.")

            # Allowed values check. If a parameter accepts a class (e.g. a custom
            # optimizer type), skip the string-based lookup.
            if key in ALLOWED_VALUES and not isinstance(value, type) and value not in ALLOWED_VALUES[key]:
                raise ValueError(f"Parameter '{key}' has invalid value '{value}'. Allowed: {ALLOWED_VALUES[key]}")

    def _validate_processor(self):
        """Check each stream's processor parameters against its processor."""
        streams = (('x', 'processor_type_x', 'processor_params_x'),
                   ('y', 'processor_type_y', 'processor_params_y'),
                   ('w', 'w_processor_type', 'w_processor_params'))
        for name, type_key, params_key in streams:
            proc_type = self.params.get(type_key)
            proc_params = self.params.get(params_key)
            if not proc_type or proc_params is None:
                continue
            where = f"Processing({name}_params=...)"
            if proc_type in PROCESSOR_PARAMS_SCHEMA:
                allowed = set(PROCESSOR_PARAMS_SCHEMA[proc_type])
                unknown = set(proc_params.keys()) - allowed
                if unknown:
                    raise ValueError(
                        f"Unknown parameters for the {proc_type} processor in {where}: "
                        f"{sorted(unknown)}. Allowed: {sorted(allowed)}."
                    )
            ws = proc_params.get('window_size')
            if ws is not None:
                if not isinstance(ws, (int, float)) or not np.isfinite(ws) or ws <= 0:
                    raise ValueError(f"window_size in {where} must be a positive number, got {ws!r}.")
            sr = proc_params.get('sample_rate')
            if sr is not None:
                if not isinstance(sr, (int, float)) or not np.isfinite(sr) or sr <= 0:
                    raise ValueError(f"sample_rate in {where} must be a positive number, got {sr!r}.")
            ss = proc_params.get('step_size')
            if ss is not None:
                if not isinstance(ss, (int, float)) or not np.isfinite(ss) or ss <= 0:
                    raise ValueError(
                        f"step_size in {where} must be a positive number (a fraction of "
                        f"window_size if below 1, absolute time units otherwise), got {ss!r}."
                    )

    def _mode_kwarg(self, key: str):
        """Look up a mode kwarg from either the named top-level params (e.g.
        `lag_range`, `curvature_t_threshold`) or from inside `analysis_kwargs`, where
        mode kwargs without a dedicated named parameter live (e.g. `n_splits`,
        `gamma_range`, `equalize_n`, `pairs`).

        Returns
        -------
        tuple[bool, Any]
            ``(present, value)``.
        """
        if key in self.params:
            return True, self.params[key]
        analysis_kwargs = self.params.get('analysis_kwargs') or {}
        if key in analysis_kwargs:
            return True, analysis_kwargs[key]
        return False, None

    def _validate_mode_kwargs(self):
        """Validates **analysis_kwargs passed to run() for the specific mode. The rigorous correction of a mode that
        does not extrapolate itself brings its own settings and their checks."""
        spec = MODES.get(self.mode)
        mode_schema = dict(spec.settings) if spec is not None else {}
        corrected = spec is not None and not spec.extrapolates and bool(self._mode_kwarg('rigorous')[1])
        if corrected:
            mode_schema = {**RIGOROUS_SETTINGS, **mode_schema}
        if not mode_schema:
            return

        # Check required kwargs
        for key, schema in mode_schema.items():
            present, _ = self._mode_kwarg(key)
            if schema.get('required', False) and not present:
                raise ValueError(
                    f"Mode '{self.mode}' requires keyword argument '{key}'."
                )

        # Check types of provided kwargs that match the schema
        for key, schema in mode_schema.items():
            present, val = self._mode_kwarg(key)
            if present and val is not None:
                expected_type = schema.get('type')
                if expected_type:
                    _check_type(val, expected_type, key, f"Keyword argument (mode='{self.mode}')")

        # The mode's own checks of its settings, which its declaration names.
        if spec is not None and spec.check is not None:
            spec.check(self)
        if corrected:
            check_rigorous_settings(self)

        # The minimum a setting declares, for one the mode's own checks leave to it.
        for key, schema in mode_schema.items():
            present, val = self._mode_kwarg(key)
            if (present and 'min' in schema and isinstance(val, (int, float)) and not isinstance(val, bool)
                    and val < schema['min']):
                raise ValueError(f"{key}={val!r} (mode='{self.mode}') must be at least {schema['min']}.")

    def apply_defaults(self):
        """Populates missing parameters in base_params with defaults."""
        bp = self.params["base_params"]
        verbose = bp.get('verbose', BASE_PARAMS_SCHEMA['verbose']['default'])

        for key, schema in BASE_PARAMS_SCHEMA.items():
            if key not in bp and 'default' in schema:
                default_val = schema['default']
                # Apply the default. If default is None, only apply it when the
                # schema explicitly allows None (i.e. type is a tuple containing type(None)).
                schema_type = schema['type']
                type_allows_none = isinstance(schema_type, tuple) and type(None) in schema_type
                if default_val is not None or type_allows_none:
                    bp[key] = copy.deepcopy(default_val)
                    if verbose:
                        logger.info(f"Parameter '{key}' not specified. Defaulting to {default_val}.")


# The checks of the settings of a call, run before any work. They read the declarations of the modes
# (MODES) and the settings that the encoders and the critics read (models/factory.py).

# Settings the data check reads once per call, before any configuration or network: a nonparametric
# estimate keeps them, and a sweep_grid cannot vary them.
_CALL_LEVEL_CHECKS = (*CHECK_SETTINGS, 'small_sample')


_PROCESSOR_KEYS = frozenset().union(*PROCESSOR_PARAMS_SCHEMA.values())


def _stream_processors(reads_w: bool, processor_type_x, processor_type_y, w_processor_type, w_data) -> dict:
    """Each stream's parameter slot, mapped to the processor that reads it, Y's and W's as _run_flat
    resolved them."""
    streams = {'processor_params_x': processor_type_x, 'processor_params_y': processor_type_y}
    if reads_w and w_data is not None:
        streams['w_processor_params'] = w_processor_type
    return streams


# Config fields that the parameter schema, and so a sweep_grid, knows by another name.
_GRID_NAMES = {'mode': 'split_mode', 'gap_fraction': 'split_gap_fraction',
               'name': 'estimator_name', 'params': 'estimator_params'}


def _normalise_grid(sweep_grid: Optional[dict]) -> Optional[dict]:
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


def _check_grid(mode: str, sweep_grid: Optional[dict], model: Optional[Model] = None,
                training: Optional[Training] = None, output: Optional[Output] = None,
                split: Optional[Split] = None, estimator: Optional[Estimator] = None,
                quantity_keys=()) -> None:
    """Refuse a sweep_grid that would run configurations that do not differ, before any work.

    A grid varies the settings of Model, Training, Split, Estimator and the
    processors. A mode that trains one network runs no grid. A mode's own
    settings are read once from its config, so a grid over one of them, or over
    a name no setting has, would run identical configurations and label them as
    different. So would a grid over a setting that nothing in the call reads
    (:func:`_unread_settings`), in every configuration of the grid.
    """
    import dataclasses
    spec = MODES[mode]
    if not sweep_grid:
        return
    refuse(mode, 'grid', 'sweep_grid')
    if 'run_id' in sweep_grid:
        refuse(mode, 'repeats', "sweep_grid={'run_id': ...}")
    for key, through in spec.sets_itself.items():
        if key in sweep_grid:
            raise ValueError(
                f"mode='{mode}' sets '{key}' itself, through {through}. A sweep_grid over it would "
                f"be overridden in every configuration. Remove '{key}' from sweep_grid."
            )
    mode_keys = set(spec.settings) - {'n_workers'}
    if spec.config is not None:
        mode_keys |= {f.name for f in dataclasses.fields(spec.config)}
    for key in sweep_grid or {}:
        # A window of the call's quantity changes its rows, and each value runs a preparation of its own.
        if key == 'run_id' or key in _PROCESSOR_KEYS or key in quantity_keys:
            continue
        if key in _CALL_LEVEL_CHECKS:
            raise ValueError(
                f"'{key}' sets the data check, which runs once per call before any configuration. A "
                f"sweep_grid over it would check every configuration the same way. Run one call per value."
            )
        # A network setting wins over a mode setting of the same name, such as
        # Model(bidirectional=...) for a recurrent encoder in mode='transfer'.
        if key in BASE_PARAMS_SCHEMA and key != 'output_units':
            continue
        if key in mode_keys:
            raise ValueError(
                f"mode='{mode}' reads '{key}' once from its config. A sweep_grid over it "
                f"would run every configuration with the same value. Run one call per value "
                f"or use a named quantity whose own parameter takes a list (such as "
                f"transfer_entropy(history_window=[...]))."
            )
        if key == 'output_units':
            raise ValueError(
                "sweep_grid varies 'output_units'. That setting fixes the units of the whole "
                "result. Set Output(units=...) and leave it out of the grid."
            )
        hint = (f" That config field is swept under the name '{_GRID_NAMES[key]}'."
                if key in _GRID_NAMES else "")
        raise ValueError(
            f"NeuralMI reads no setting named '{key}'. A sweep_grid over it would run the "
            f"same call in every configuration.{hint} PARAMETERS.md lists the settings a "
            f"grid can vary."
        )
    # A setting that nothing reads in any configuration of the grid, asked the
    # way the settings warning asks about a fixed one.
    configs = {Model: model or Model(), Training: training or Training(), Output: output or Output()}
    names = {cls: {f.name for f in fields(cls)} for cls in configs}
    judged = [key for key in sweep_grid if any(key in owned for owned in names.values())]
    if not judged:
        return
    import itertools
    read, why = set(), {}
    for values in itertools.islice(itertools.product(*(sweep_grid[k] for k in judged)), 1024):
        point = dict(zip(judged, values))
        at = {cls: dataclasses.replace(cfg, **{k: v for k, v in point.items() if k in names[cls]})
              for cls, cfg in configs.items()}
        unread = set()
        for group, text in _unread_settings(mode, at[Model], at[Training], at[Output], split, estimator,
                                            chosen=set(judged)):
            unread |= set(group)
            why.update({name: text for name in group})
        read |= set(judged) - unread
    for key in judged:
        if key not in read:
            raise ValueError(
                f"sweep_grid varies '{key}', which nothing in this call reads: {why[key]}. Every "
                f"configuration would train the same networks. Remove '{key}' from the grid."
            )


# Settings that only take effect with particular encoders, read the way
# models.factory.build_critic routes them to each side's model.
_HEAD_SETTINGS = ('n_layers_head', 'hidden_dim_head')


# What a critic without an encoder per side (the concat critic) does not
# build: it scores the raw pair with one MLP.
_ENCODER_ONLY = ('embedding_model', 'embedding_dim', 'custom_embedding_cls', 'embedding_model_y',
                 'embedding_dim_y', 'hidden_dim_y', 'n_layers_y', 'custom_embedding_cls_y', 'shared_encoder')


def _unread_model_settings(mode: str, model: Model, chosen: set) -> List[Tuple[List[str], str]]:
    """The Model settings in ``chosen`` that no network this call builds reads, each with where it applies.

    Each built-in encoder declares the settings it reads
    (``BaseEmbedding.settings``), a custom one reads those its ``__init__``
    names, and the MLPs built around the encoders (the hybrid critic's head,
    the concat critic's network, the head of a difference term's branched
    encoder) read the MLP settings. What a network reads can depend on its
    number of layers (``BaseEmbedding.reads``), so each network is asked at
    the depth that the call builds it with.
    """
    critic = model.critic_type or _default_critic(mode)
    n_default = BASE_PARAMS_SCHEMA['n_layers']['default']

    def depth(hidden_dim, n_layers):
        # A list hidden_dim gives one layer per width, so an empty list gives none. Otherwise n_layers
        # gives the number.
        if isinstance(hidden_dim, list):
            return len(hidden_dim)
        return n_layers if n_layers is not None else n_default

    def encoder(custom, name):
        return custom if custom is not None else ENCODERS.get((name or 'mlp').lower())

    x_cls = encoder(model.custom_embedding_cls, model.embedding_model)
    if model.custom_embedding_cls_y is not None or model.embedding_model_y is not None:
        y_cls = encoder(model.custom_embedding_cls_y, model.embedding_model_y)
    else:
        y_cls = x_cls
    # Y takes X's width and depth where its own are unset, as models.factory.build_critic builds it.
    x_depth = depth(model.hidden_dim, model.n_layers)
    y_depth = depth(model.hidden_dim_y if model.hidden_dim_y is not None else model.hidden_dim,
                    model.n_layers_y if model.n_layers_y is not None else model.n_layers)
    sides = [(x_cls, x_depth), (y_cls, y_depth)] if embeds_each_side(critic) else []
    # The MLPs around the encoders. The concat critic's network is built at the depth of the call. The
    # hybrid critic's head and the head of a difference term's branched encoder
    # (neural_mi/models/embeddings.py, BranchedEmbedding) always have a hidden layer.
    if not embeds_each_side(critic):
        head_depth = x_depth
    elif getattr(CRITICS.get(critic), 'has_mlp_head', False) or MODES[mode].quantity is not None:
        head_depth = 1
    else:
        head_depth = None

    def reads(cls, name, n_layers):
        if cls is None:          # an unknown embedding_model, which the build refuses
            return True
        if cls in ENCODERS.values():
            return cls.reads(name, n_layers)
        return _names(cls, name) or (name == 'bias' and _accepts_kwarg(cls, 'bias'))

    def head_reads(name):
        return head_depth is not None and name in MLP.head_settings and MLP.reads(name, head_depth)

    # The setting that makes an MLP of this call a single linear layer, for the text of the warning.
    of_x = 'hidden_dim=[]' if model.hidden_dim == [] else 'n_layers=0'
    linear = [of_x] if (x_cls is MLP and x_depth == 0 and sides) or head_depth == 0 else []
    if sides and y_cls is MLP and y_depth == 0:
        linear.append('hidden_dim_y=[]' if model.hidden_dim_y == [] else
                      of_x if model.hidden_dim_y is None and model.hidden_dim == [] else
                      'n_layers_y=0' if model.n_layers_y == 0 else 'n_layers=0')
    linear = ' and '.join(dict.fromkeys(linear))

    ignored = []
    for name in MODEL_SETTINGS:
        if name not in chosen:
            continue
        if any(reads(cls, name, n) for cls, n in sides) or head_reads(name):
            continue
        where = [f"'{key}'" for key, cls in ENCODERS.items() if name in cls.settings]
        text = f"embedding_model {', '.join(where)}" if where else ""
        if name in MLP.head_settings:
            text += (" and to the MLP heads of critic_type='hybrid' or 'concat' and of a difference "
                     "quantity")
        if linear and name in (MLP.head_settings if head_depth == 0 else MLP.settings):
            text += f"; an MLP without a hidden layer ({linear}) is one linear layer and reads only bias"
        if name == 'dropout' and any(cls in ENCODERS.values() and cls is not MLP
                                     and 'dropout' in cls.settings for cls, _ in sides):
            text += "; a recurrent encoder applies it between stacked layers, which n_layers=1 lacks"
        ignored.append(([name], f"{name} (applies to {text.strip()})"))
    if not embeds_each_side(critic):
        unbuilt = [name for name in _ENCODER_ONLY if name in chosen]
        if unbuilt:
            ignored.append((unbuilt, f"{', '.join(unbuilt)} (critic_type='{critic}' scores the raw pair with "
                                     f"one MLP and builds no encoder)"))
    return ignored


_DECODER_SETTINGS = ('decoder_lambda', 'decoder_lambda_x', 'decoder_lambda_y',
                     'decoder_output_activation_x', 'decoder_output_activation_y')


def _rotation_settings_ignored(output: Optional[Output], chosen: Optional[set] = None) -> List[Tuple[List[str], str]]:
    """The rotation settings in ``output`` that nothing in this call reads.

    The final embeddings are rotated when they are returned, and the per-epoch
    history when it is tracked.
    """
    if output is None:
        return []
    returned, tracked = bool(output.return_embeddings), bool(output.track_embeddings)
    rotated = bool(output.return_rotated_embeddings)
    asked = (lambda name: name in chosen) if chosen is not None else (lambda name: bool(getattr(output, name)))
    ignored = []
    if asked('return_rotated_embeddings') and not (returned or tracked):
        ignored.append((['return_rotated_embeddings'],
                        "return_rotated_embeddings (needs return_embeddings or track_embeddings)"))
    if asked('rotated_embeddings_per_epoch') and not (rotated and tracked):
        ignored.append((['rotated_embeddings_per_epoch'], "rotated_embeddings_per_epoch (needs track_embeddings "
                                                          "and return_rotated_embeddings)"))
    if asked('return_rotation_matrices') and not rotated:
        ignored.append((['return_rotation_matrices'], "return_rotation_matrices (needs return_rotated_embeddings)"))
    return ignored


def _default_critic(mode: str) -> str:
    """The critic a call of ``mode`` builds when it names none: the mode's own, or the schema's default."""
    return MODES[mode].critic or default_of('critic_type')


def _unread_settings(mode: str, model: Optional[Model], training: Optional[Training],
                     output: Optional[Output] = None, split: Optional[Split] = None,
                     estimator: Optional[Estimator] = None,
                     chosen: Optional[set] = None) -> List[Tuple[List[str], str]]:
    """The Model, Training, Output and Split settings that nothing this call builds or runs reads.

    Each group is the settings' names and the text that says why. ``chosen``
    names the settings asked about. By default they are the ones the caller set
    away from their default, so a setting spelled out at its default goes
    unremarked. The settings warning and the grid check both ask here: a
    setting nothing reads is ignored with a warning, and a grid over one is
    refused (:func:`_check_grid`).
    """

    def set_away(cfg, name):
        if cfg is None or not hasattr(cfg, name):
            return False
        if chosen is not None:
            return name in chosen
        value = getattr(cfg, name)
        if value is None or not np.isscalar(value):
            return value is not None
        return value != BASE_PARAMS_SCHEMA.get(name, {}).get('default')

    groups = []
    if estimator is not None and not trains_network(estimator.name):
        # Nothing is trained: every Model, Training and Split setting goes unread.
        unread = sorted(f.name for cfg in (model, training, split) if cfg is not None
                        for f in fields(cfg) if set_away(cfg, f.name) and f.name not in _CALL_LEVEL_CHECKS)
        if unread:
            groups.append((unread, f"{', '.join(unread)} (estimator='{estimator.name}' trains no network "
                                   f"and estimates on every row)"))
        return groups

    model_set = {f.name for f in fields(model) if set_away(model, f.name)} if model is not None else set()
    if model is not None and model.custom_critic is not None:
        takes = critic_recipe_takes(model.custom_critic)
        taken = set(CRITIC_SETTINGS) if takes is None else takes
        # The trainer reads use_variational and beta whatever builds the critic:
        # the loss is the KL term the critic returns minus beta times the MI term.
        others = sorted(model_set - {'custom_critic', 'use_variational', 'beta'} - taken)
        if others:
            groups.append((others, f"{', '.join(others)} (custom_critic builds the critic and takes only the "
                                   f"settings it names)"))
        if 'beta' in model_set and not (model.use_variational or False):
            groups.append((['beta'], "beta (use_variational=True only)"))
    else:
        if model is not None:
            groups += _unread_model_settings(mode, model, model_set)
        critic = (model.critic_type if model is not None else None) or _default_critic(mode)
        head = [n for n in _HEAD_SETTINGS if n in model_set]
        if set_away(training, 'lr_head_multiplier'):
            head.append('lr_head_multiplier')
        if head and critic != 'hybrid':
            groups.append((head, f"{', '.join(head)} (critic_type='hybrid' only)"))
        if 'beta' in model_set and not (model.use_variational or False):
            groups.append((['beta'], "beta (use_variational=True only)"))
        decoder = [n for n in _DECODER_SETTINGS if n in model_set]
        if decoder and not (model.use_decoder or False):
            groups.append((decoder, f"{', '.join(decoder)} (use_decoder=True only)"))
    for key, through in MODES[mode].sets_itself.items():
        if key in model_set:
            groups.append(([key], f"{key} (mode='{mode}' sets it from {through})"))
    groups += _rotation_settings_ignored(output, chosen)
    if split is not None and (split.train_indices is not None or split.test_indices is not None):
        keys = {'mode': 'split_mode', 'train_fraction': 'train_fraction', 'n_test_blocks': 'n_test_blocks',
                'gap_fraction': 'split_gap_fraction'}
        replaced = [name for name, key in keys.items()
                    if getattr(split, name) not in (None, BASE_PARAMS_SCHEMA[key]['default'])]
        if replaced:
            groups.append(([keys[name] for name in replaced],
                           f"Split {', '.join(replaced)} (train_indices and test_indices replace the split)"))
    return groups


def _warn_ineffective_settings(mode: str, model: Optional[Model], training: Optional[Training],
                               output: Optional[Output] = None, split: Optional[Split] = None,
                               estimator: Optional[Estimator] = None) -> None:
    """Warn about Model, Training, Output and Split settings that this call would ignore.

    Only values the caller set away from their default count, so a setting
    that is spelled out at its default does not warn.
    """
    groups = _unread_settings(mode, model, training, output, split, estimator)
    if groups:
        warnings.warn(
            f"These settings have no effect in this call and are ignored: "
            f"{'; '.join(text for _, text in groups)}.",
            UserWarning, stacklevel=user_stacklevel(),
        )


def _check_requests(mode: str, model: Optional[Model], output: Optional[Output], sweep_grid: Optional[dict],
                    has_y: bool, permutation_test: bool, rigorous: bool, several_terms: bool = False) -> None:
    """Refuse, before any work, what the call asks of a mode or critic that cannot give it: the rigorous
    correction, a permutation null, returned embeddings, or the embeddings of a critic that has none. What each
    analysis accepts is its row of analysis/modes.py, ANALYSES."""
    spec = MODES[mode]
    several = several_terms
    if several:
        refuse(mode, 'several_terms', 'A quantity of several terms')
    if rigorous:
        refuse(mode, 'rigorous', 'The rigorous correction')
    if permutation_test:
        refuse(mode, 'permutation', 'permutation_test=True',
               advice=f"Permutation testing is available for "
                      f"{', '.join(repr(m) for m in MODES if refusal(m, 'permutation') is None)}.")
        if not has_y:
            raise ValueError(
                f"permutation_test=True needs y_data for mode='{mode}'. The null moves X against Y. "
                f"Without Y every pair is two channels of X, which move together and leave no null "
                f"to compute."
            )
    flags = [k for k in ('return_embeddings', 'track_embeddings', 'return_rotated_embeddings',
                         'return_rotation_matrices') if output is not None and getattr(output, k)]
    if flags:
        refuse(mode, 'embeddings', f"Output({flags[0]}=...)", several_terms=several, rigorous=rigorous,
               advice="Use mode='estimate' or mode='sweep' on the pair whose embeddings you want.")
    if spec.reads_embeddings and (model is None or model.custom_critic is None):
        critics = {(model.critic_type if model is not None else None) or _default_critic(mode)}
        if 'critic_type' in (sweep_grid or {}):
            critics |= set(sweep_grid['critic_type'])
        cannot = sorted(c for c in critics if not embeds_each_side(c))
        if cannot:
            raise ValueError(
                f"mode='{mode}' reads the critic's embedding of each side, and critic_type='{cannot[0]}' "
                f"gives none: it scores X and Y jointly. Use the default '{_default_critic(mode)}' or "
                f"'separable'."
            )


def _check_estimator_params(estimator: Optional[Estimator]) -> None:
    """Refuse estimator parameters the chosen estimator does not take, before any work."""
    if estimator is None or not estimator.params:
        return
    name = estimator.name or BASE_PARAMS_SCHEMA['estimator_name']['default']
    spec = ESTIMATORS.get(name)
    if spec is None:
        return  # an unknown name is refused with the other settings
    bound = spec.fn
    takes = [p for p in _inspect.signature(bound).parameters if p not in ('scores', 'x', 'y', 'seed')]
    unknown = sorted(set(estimator.params) - set(takes))
    if unknown:
        allowed = ', '.join(repr(p) for p in takes) or 'no parameters'
        raise ValueError(
            f"Estimator(params=...) names {unknown}. The '{name}' estimator takes {allowed}."
        )


def _check_custom_split(mode: str, train_indices, test_indices, processed: bool,
                        analysis_kwargs: dict, by_offsets: bool = False) -> None:
    """Refuse custom split indices wherever they would index the wrong rows.

    The indices address the rows the network trains on. They mean what the
    caller intends only when those rows are the ones the caller passed.
    """
    if (train_indices is None) != (test_indices is None):
        raise ValueError(
            "Split(train_indices=...) and Split(test_indices=...) are used together. "
            "Pass both or neither."
        )
    reason = refusal(mode, 'custom_split', rigorous=MODES[mode].extrapolates or bool(analysis_kwargs.get('rigorous')),
                     by_offsets=by_offsets)
    if reason is None and analysis_kwargs.get('lag'):
        reason = 'it shifts one half of the data in time by lag'
    if reason is None and processed:
        reason = 'it windows the data first and trains on the windows it builds'
    if reason is not None:
        raise ValueError(
            f"Split(train_indices=..., test_indices=...) indexes the rows the network trains on. It is not "
            f"available for mode='{mode}', because {reason}. The indices would then address rows other "
            f"than the ones you passed. Pass the prepared rows as the data or split with "
            f"Split(mode=...) and Split(train_fraction=...)."
        )
