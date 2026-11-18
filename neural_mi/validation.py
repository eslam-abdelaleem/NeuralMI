# neural_mi/validation.py
"""Provides classes for validating input data and parameters.

This module contains validators that are used by the main `run` function to
ensure that the provided data and hyperparameters are valid and compatible
before starting a potentially long-running analysis.
"""
from typing import Dict, Any, Optional
import numpy as np
import torch
import copy
import warnings
from neural_mi.logger import logger, user_stacklevel
from neural_mi.exceptions import DataShapeError
from neural_mi.estimators import ESTIMATORS, NONPARAMETRIC
from neural_mi.defaults import BASE_PARAMS_SCHEMA, PROCESSOR_PARAMS_SCHEMA
from neural_mi.models.embeddings import ACTIVATIONS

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
    'critic_type': ['separable', 'concat', 'hybrid'],
    'embedding_model': ['mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'transformer',
                        'pretrained_backbone', 'lru', 'deepsets'],
    'split_mode': ['blocked', 'random'],
    'output_units': ['bits', 'nats'],
    'estimator_name': [*ESTIMATORS, *NONPARAMETRIC],  # 'infonce', 'smile', 'ksg'
    'optimizer': ['adam', 'adamw', 'sgd', 'rmsprop', 'adagrad'],
    'scheduler': [None, 'cosine', 'step', 'plateau', 'cosine_warmup'],
    'norm_layer': [None, 'auto', 'none', 'batch', 'layer'],
    'input_scaling': [None, 'auto', 'none'],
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
                from neural_mi.data.plan import rows_line_up
                rows_line_up({'x': self.x_data.shape[0], 'y': self.y_data.shape[0]})


def check_lag_settings(validator) -> None:
    """lag_range entries must be numeric (int for sample lags, float for time lags)."""
    _, lr = validator._mode_kwarg('lag_range')
    if lr is not None:
        items = list(lr)
        non_numeric = [x for x in items
                       if not isinstance(x, (int, float, np.integer, np.floating))]
        if non_numeric:
            raise ValueError(
                f"lag_range entries must all be numeric. Non-numeric "
                f"values: {non_numeric[:5]}{'...' if len(non_numeric) > 5 else ''}. "
                f"Use range(-10, 11), a list of integers or np.arange(...) for "
                f"time-based lags (for example spike trains)."
            )


def check_precision_settings(validator) -> None:
    """threshold_ratio lies in (0, 1]."""
    tr = validator.params.get('threshold_ratio')
    if tr is not None:
        ratios = tr if isinstance(tr, (list, tuple)) else [tr]
        for r in ratios:
            if not isinstance(r, (int, float)) or not (0 < r <= 1):
                raise ValueError(
                    f"threshold_ratio must be a float in (0, 1] "
                    f"(or a list of such floats), got {r!r}."
                )


def check_dimensionality_settings(validator) -> None:
    """The counts and the grid, refused where they were passed, and a Y-side encoder reported."""
    for key in ('n_splits', 'n_restarts'):
        _, n = validator._mode_kwarg(key)
        if n is not None and (not isinstance(n, (int, np.integer))
                              or isinstance(n, bool) or n < 1):
            raise ValueError(f"{key} must be a whole number of 1 or more, got {n!r}.")
    _, ratio = validator._mode_kwarg('saturation_ratio')
    if ratio is not None and not (0 < ratio <= 1):
        raise ValueError(f"saturation_ratio must lie in (0, 1], got {ratio!r}.")
    _, ref = validator._mode_kwarg('reference_dim')
    if ref is not None and (not isinstance(ref, (int, np.integer))
                            or isinstance(ref, bool) or ref < 2):
        raise ValueError(f"reference_dim must be a whole number of 2 or more, got {ref!r}.")
    _, dims = validator._mode_kwarg('embedding_dims')
    if dims is not None:
        dims = list(dims)
        bad = [k for k in dims if not isinstance(k, (int, np.integer))
               or isinstance(k, bool) or k < 1]
        if not dims or bad:
            raise ValueError(
                f"embedding_dims must hold whole numbers of 1 or more, got {dims!r}."
            )

    # The two sides of this mode are two halves of one recording. An
    # encoder that differs between them is allowed and reported, because
    # it is usually unintended.
    _bp = validator.params.get('base_params') or {}
    _y_side = [k for k in ('embedding_model_y', 'custom_embedding_cls_y',
                           'hidden_dim_y', 'n_layers_y', 'embedding_dim_y')
               if _bp.get(k) is not None]
    if _y_side:
        warnings.warn(
            f"{_y_side[0]} was set for mode='dimensionality'. The mode's two "
            f"sides are two halves of the same recording. An encoder that differs "
            f"between the halves makes the curve hard to interpret. Leave the Y "
            f"overrides unset unless you mean the halves to be encoded differently.",
            UserWarning, stacklevel=user_stacklevel()
        )


def check_rigorous_settings(validator) -> None:
    """curvature_t_threshold is positive and confidence_level lies in (0, 1)."""
    dt = validator.params.get('curvature_t_threshold')
    if dt is not None and (not isinstance(dt, (int, float)) or dt <= 0):
        raise ValueError(
            f"curvature_t_threshold must be a positive float, got {dt!r}."
        )
    cl = validator.params.get('confidence_level')
    if cl is not None and (not isinstance(cl, (int, float)) or not (0 < cl < 1)):
        raise ValueError(
            f"confidence_level must be a float in (0, 1), got {cl!r}."
        )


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
                # 'preprocessed' is an internal flag the engine sets.
                unknown = set(proc_params.keys()) - allowed - {'preprocessed'}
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
        """Validates **analysis_kwargs passed to run() for the specific mode."""
        from neural_mi.analysis.modes import MODES
        spec = MODES.get(self.mode)
        mode_schema = spec.settings if spec is not None else {}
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

