# neural_mi/run.py
"""Provides the main `run` function, the primary entry point for the library.

This module orchestrates the entire analysis pipeline, from data validation
and preprocessing to model training and results aggregation. The `run` function
acts as a unified interface for all supported analysis modes.
"""
import glob
import os
import time
import warnings
import numpy as np
import torch
from typing import Union, Optional, Dict, Any, List, Tuple
import random
from types import SimpleNamespace

from .analysis.runner import one_call
from .analysis.task import _decoder_lambda
from .analysis.assemble import build_results
from .analysis.grid import split_grid, split_preparation
from collections import OrderedDict
from collections.abc import Mapping

from .data.rows import PHASES_KEY, kept_rows, record_rows, row_geometry
from neural_mi.data.offsets import validate_window
from neural_mi.analysis.lag import _shift_streams
from .results import Results
from .validation import (DataValidator, ParameterValidator, _PROCESSOR_KEYS, _check_custom_split,
                         _check_estimator_params, _check_grid, _check_requests, _normalise_grid, _stream_processors,
                         _warn_ineffective_settings)
from .data import check as data_check
from .data.check import _deferred_window_count, _grid_settings, _warn_if_shift_windows_dead
from .data.check import check_settings as _check_settings
from .data.streams import prepare as _prepare_streams
from neural_mi.messages import call_verbosity, logger, user_stacklevel
from neural_mi.repeats import collect_repeats
from .models.embeddings import ENCODERS
from .models.factory import _encoders_scale, check_custom_critic, takes_width_list
from .models.io import resolve_model_path, announce_saving_several
from .data.processors import scaled_streams, stream_kind_of
from .defaults import PROCESSOR_PARAMS_SCHEMA, default_of, setting, stream_processing
from .analysis.modes import MODES
import inspect as _inspect
from .config import (
    Model, Training, Split, Estimator, Output, Processing, Preprocessing,
    Rigorous, Precision, Lag, Transfer, Dimensionality, Conditional,
    Interaction, Pairwise, as_config, LABELS,
)
from neural_mi.analysis.assemble import merge_results
from neural_mi.analysis.modes import (correction_of, networks_of, prepare_offsets, produce, quantity_of, refuse,
                                      view_of)
from neural_mi.analysis.estimate import offsets_of
from neural_mi.analysis.quantity import QUANTITIES, Quantity, resolve_quantity
from neural_mi.analysis.permutation import attach_nulls, permutation_nulls
from neural_mi.data.handler import reset_retention_warnings as _reset_retention
from neural_mi.data.plan import RowPlan, Stream, refuse_mixed_streams, resolve_stream
from neural_mi.estimators import trains_network
from neural_mi.models.critics import embeds_each_side
from neural_mi.preprocessing import describe as _describe_preprocessing, resolve as _resolve_preprocessing


# Each mode is declared once, in analysis/modes.py (MODES): its config, its
# producer, what it accepts and the settings it sets itself.


def _preparation_grid(mode: str, sweep_grid: Optional[dict], streams: dict, quantity_keys=()) -> dict:
    """The keys of `sweep_grid` that need one preparation of the data each: the processor parameters,
    and the settings that the preparation itself reads (defaults.PREPARATION_SETTINGS).

    Raises when the grid varies a processor parameter that no stream's
    processor reads.
    """
    if not sweep_grid:
        return {}
    keys = [k for k in sweep_grid if k in _PROCESSOR_KEYS]
    for key in keys:
        if not any(key in PROCESSOR_PARAMS_SCHEMA.get(proc, ()) for proc in streams.values()):
            takers = [name for name, accepted in PROCESSOR_PARAMS_SCHEMA.items() if key in accepted]
            raise ValueError(
                f"sweep_grid varies the processor parameter '{key}'. No stream in this call "
                f"has a processor that reads it. Set Processing(x=...) to a processor that "
                f"takes '{key}' ({', '.join(repr(n) for n in takers)}) or remove '{key}' "
                f"from the grid."
            )
    keys += list(split_preparation(sweep_grid)[0])
    # A window of the call's quantity changes its rows by offset, and a lag shifts X against the other streams.
    keys += [k for k in sweep_grid if k in quantity_keys or k == 'lag']
    return {k: v for k, v in sweep_grid.items() if k in keys}


def _n_channels(data) -> int:
    """The channels of a stream: the spike trains of a list, or axis 1 of an array of two or more axes."""
    if data is None:
        return 0
    if isinstance(data, list):
        return len(data)
    return int(data.shape[1]) if getattr(data, 'ndim', 1) >= 2 else 1


def _n_pairs(analysis_kwargs: dict, x_data, y_data) -> int:
    """The channel pairs of a pairwise call: the pairs it names, or every pair of its channels."""
    if analysis_kwargs.get('pairs') is not None:
        return len(analysis_kwargs['pairs'])
    n_x = _n_channels(x_data)
    return n_x * _n_channels(y_data) if y_data is not None else n_x * (n_x - 1) // 2


def _announce_call(mode: str, sweep_grid: Optional[dict], permutation_test: bool,
                   n_permutations: int, analysis_kwargs: dict, networks: Tuple[int, bool], warn_networks_above: int,
                   has_y: bool = True, save_path: Optional[str] = None, min_permutations: int = 100) -> None:
    """Messages about the cost of the whole call, given once per call. ``networks`` is the number of networks
    that the call trains and whether it is exact (modes.networks_of)."""
    configs, run_ids = split_grid(sweep_grid)
    n_configs = len(configs)
    count, exact = networks
    trained = f"{count} networks" if exact else f"at least {count} networks"
    if count > warn_networks_above:
        warnings.warn(
            f"This call trains {trained}, more than warn_networks_above={warn_networks_above}. The number "
            f"multiplies the configurations and repeats, the lags or pairs, the terms of the quantity, the rungs of "
            f"the gamma ladder and the runs of a permutation test. The call runs as asked. A larger "
            f"warn_networks_above leaves out this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    else:
        logger.info(f"This call trains {trained}.")
    if permutation_test:
        across = (f" with all {n_configs} configurations of sweep_grid"
                  if n_configs > 1 else "")
        cost = (f"Each permutation reruns the whole call{across}. The test costs "
                f"{n_permutations} times the call itself.")
        if n_permutations < min_permutations:
            warnings.warn(
                f"With n_permutations={n_permutations} the smallest p-value the permutation "
                f"test can report is 1/{n_permutations + 1} = {1 / (n_permutations + 1):.2g}. The call "
                f"warns when n_permutations is below min_permutations={min_permutations}. {cost}",
                UserWarning, stacklevel=user_stacklevel(),
            )
        else:
            logger.info(cost)
    one_network = exact and count == 1
    if save_path and not one_network:
        announce_saving_several(save_path)
    n_workers = analysis_kwargs.get('n_workers') or 1
    if n_workers > 1 and not permutation_test and one_network:
        warnings.warn(
            f"n_workers={n_workers} has no effect here. This call trains one network and "
            f"has nothing to run in parallel.",
            UserWarning, stacklevel=user_stacklevel(),
        )


def _run_preparation_grid(call_args: dict, prep_grid: dict, streams: dict) -> Results:
    """Run a grid that varies processor parameters or a setting that the preparation reads
    (:func:`_preparation_grid`).

    The data are prepared once per combination of these values, and each
    preparation runs the rest of the grid, so that every configuration computes
    what a separate call with its settings computes. The parts merge into one
    result whose configurations follow the full grid.
    """
    args = dict(call_args)
    analysis_kwargs = args.pop('analysis_kwargs')
    full_grid = dict(args['sweep_grid'])
    inner = {k: v for k, v in full_grid.items() if k not in prep_grid} or None
    lagged = _lagged_streams(args, prep_grid['lag'], bool(analysis_kwargs.get('equalize_n'))) if 'lag' in prep_grid else {}
    parts = []
    for fixed in split_grid(prep_grid)[0]:
        part = dict(args, sweep_grid=inner, _grid_part=fixed)
        part['base_params'] = dict(args.get('base_params') or {})
        if args.get('save_best_model_path'):
            # Each saved network is named by the values of the part, through the labels that every task adds to.
            part['base_params']['_model_labels'] = {**(part['base_params'].get('_model_labels') or {}), **fixed}
        if 'lag' in fixed:
            part.update(lagged[fixed['lag']])
        x_params = {**(args.get('processor_params_x') or {}),
                    **_accepted(fixed, streams['processor_params_x'])}
        part['processor_params_x'] = x_params
        # Y and W arrive with their settings resolved (_run_flat), X's where
        # they had none, so each part adds the grid's values its processor takes.
        for slot in ('processor_params_y', 'w_processor_params'):
            if slot in streams and args.get(slot) is not None:
                part[slot] = {**args[slot], **_accepted(fixed, streams[slot])}
        # A setting the preparation reads is the part's own, as in a separate call.
        prepared = split_preparation(fixed)[0]
        if prepared:
            part['base_params'] = {**part['base_params'], **prepared}
        # A window of the quantity takes the part's value.
        if args.get('quantity') is not None:
            request = args['quantity']
            own = {k: v for k, v in fixed.items() if k in resolve_quantity(request)[0].parameters}
            if own:
                part['quantity'] = Quantity(request.name, **{**request.parameters, **own})
        parts.append((fixed, _run_flat(**part, **analysis_kwargs)))
    params = dict(parts[0][1].params)
    for key in ('processor_params_x', 'processor_params_y'):
        params[key] = args.get(key)
    params['base_params'] = {**params.get('base_params', {}), **prep_grid}
    return merge_results(parts, full_grid, params)


def _call_quantity(x_data, y_data, quantity, mode: str, sweep_grid: Optional[dict], rigorous):
    """The streams and the quantity of a call that names its quantity (``run(_quantity=...)``, which the named
    functions set).

    A mapping in place of ``x_data`` gives the streams by name: ``'x'``, ``'y'`` and ``'w'``, or the names that
    the offsets of the quantity read. A list for a window of the quantity runs every value as a key of the grid.
    When ``mode`` names a single estimate of plain MI, the quantity sets it. A quantity of several terms runs the mode of
    its terms, and a quantity of one term runs ``'rigorous'`` with the correction, ``'sweep'`` with a grid and
    ``'estimate'`` otherwise. A mode that names its own quantity refuses another one.
    Returns ``(x_data, y_data, w_data, streams, quantity, mode, sweep_grid)``.
    """
    streams = None
    w_data = None
    if isinstance(x_data, Mapping):
        streams = OrderedDict(x_data)
        x_data = streams.get('x', next(iter(streams.values())))
        y_data = streams.get('y', y_data)
        w_data = streams.get('w')
    if quantity is None:
        return x_data, y_data, w_data, streams, None, mode, sweep_grid
    given = quantity.parameters if isinstance(quantity, Quantity) else {}
    quantity = _with_grid_windows(quantity, sweep_grid)
    kind, parameters = resolve_quantity(quantity)
    for name in given:
        if name in (sweep_grid or {}):
            raise ValueError(f"{kind.name}() takes '{name}' as its own argument. Pass the values as {name}=[...] "
                             f"and leave '{name}' out of sweep_grid.")
    own = MODES[mode].quantity
    if own is not None and own is not kind:
        raise ValueError(f"mode='{mode}' estimates {own.label}, and quantity names {kind.name}. Pass one of the two.")
    swept = {name: list(value) for name, value in parameters.items() if isinstance(value, list)}
    fixed = {name: (value[0] if name in swept else value) for name, value in parameters.items()}
    if swept:
        sweep_grid = {**swept, **(sweep_grid or {})}
    if MODES[mode].analysis == 'estimate' and MODES[mode].quantity is None:
        with_w = w_data is not None or (streams is not None and 'w' in streams)
        several = len(kind.terms) > 1 and (kind.offsets is None or bool(offsets_of(kind, fixed, with_w).get('C')))
        if several:
            mode = next(name for name, spec in MODES.items() if spec.quantity is not None
                        and spec.quantity.terms == kind.terms)
        else:
            mode = 'rigorous' if rigorous is not None else ('sweep' if sweep_grid else 'estimate')
    return x_data, y_data, w_data, streams, Quantity(kind.name, **{k: v for k, v in fixed.items() if v is not None}), \
        mode, sweep_grid


def _with_grid_windows(quantity, sweep_grid):
    """The request of a quantity with each window that it needs and leaves unset taken from the first value of
    the grid, which runs every value of it."""
    request = quantity if isinstance(quantity, Quantity) else Quantity(quantity)
    kind = QUANTITIES.get(request.name)
    missing = {name: list(sweep_grid[name])[0] for name, schema in (kind.parameters.items() if kind else ())
               if schema.get('required') and name not in request.parameters and name in (sweep_grid or {})}
    return Quantity(request.name, **request.parameters, **missing) if missing else quantity


def _config_quantity(kind, config, sweep_grid, mode: str):
    """The request of the quantity of a mode whose quantity is defined by time offsets, from the fields of its
    config and from the grid. A window given in both is refused."""
    given = {name: getattr(config, name) for name in kind.parameters
             if config is not None and getattr(config, name, None) is not None}
    for name in given:
        if name in (sweep_grid or {}):
            raise ValueError(
                f"mode='{mode}' reads '{name}' once from its config. A sweep_grid over it "
                f"would run every configuration with the same value. Give it in the config or in the grid.")
    if 'history_window' in kind.parameters and given.get('history_window') is None \
            and 'history_window' not in (sweep_grid or {}):
        raise ValueError(f"`history_window` must be provided for mode='{mode}'.")
    for name in ('history_window', 'prediction_horizon'):
        if given.get(name) is not None:
            validate_window(given[name], name, f"mode='{mode}'", 1)
    return _with_grid_windows(Quantity(kind.name, **given), sweep_grid)


def _quantity_of_flat(quantity, spec, history_window, prediction_horizon, stride, bidirectional):
    """The kind of quantity of a call and the values of its parameters: the quantity that the call names, the
    quantity of its mode, or plain MI. ``mode='transfer'`` reads the windows of transfer entropy from its
    config."""
    if quantity is not None:
        return resolve_quantity(quantity)
    if spec.quantity is not None and spec.quantity.offsets is not None:
        if history_window is None:
            raise ValueError("`history_window` must be provided for mode='transfer'.")
        validate_window(history_window, 'history_window', "mode='transfer'", 1)
        validate_window(prediction_horizon, 'prediction_horizon', "mode='transfer'", 1)
        return resolve_quantity(Quantity(spec.quantity.name, history_window=history_window,
                                         prediction_horizon=prediction_horizon, stride=stride or 1,
                                         bidirectional=bool(bidirectional)))
    return spec.quantity or QUANTITIES['mi'], {}


def _rows_are_the_input(kind, parameters) -> bool:
    """Whether the rows that a quantity builds by offset are the rows that the call passed, in order: every
    offset is 0 and the stride is 1 (``instantaneous_mi``). Custom split indices then still address them."""
    first = {k: (v[0] if isinstance(v, list) else v) for k, v in parameters.items()}
    spec = offsets_of(kind, first)
    return int(first.get('stride') or 1) == 1 and all(offset == 0 for group in spec.values()
                                                      for _, offset in (group or []))


def _lagged_streams(args: dict, lags, equalize: bool) -> Dict[Any, Dict[str, Any]]:
    """The streams of a call with X moved against the other streams by each lag (analysis.lag._shift_streams),
    as the arguments of each part. With ``equalize`` every lag keeps the first items of each stream, as many as
    the lag with the fewest has."""
    named = OrderedDict(args['streams']) if args.get('streams') is not None else OrderedDict(
        (name, args.get(slot)) for name, slot in (('x', 'x_data'), ('y', 'y_data'), ('w', 'w_data'))
        if args.get(slot) is not None)
    kind_x = args.get('processor_type_x')
    kinds = {name: (args.get({'x': 'processor_type_x', 'y': 'processor_type_y', 'w': 'w_processor_type'}.get(name, ''))
                    or kind_x) for name in named}
    sample_rate = next((params.get('sample_rate') for params in (args.get('processor_params_x'),
                                                                  args.get('processor_params_y')) if params
                        and params.get('sample_rate') is not None), None)
    shifted = {lag: _shift_streams(named, kinds, lag, sample_rate=sample_rate) for lag in lags}
    if equalize:
        least = min(len(streams['x']) for streams in shifted.values())
        shifted = {lag: {name: data[:least] for name, data in streams.items()} for lag, streams in shifted.items()}
    out = {}
    for lag, streams in shifted.items():
        part = {'x_data': streams.get('x'), 'y_data': streams.get('y')}
        if 'w' in streams:
            part['w_data'] = streams['w']
        if args.get('streams') is not None:
            part['streams'] = streams
        out[lag] = part
    return out


def _accepted(values: dict, processor: Optional[str]) -> dict:
    accepted = PROCESSOR_PARAMS_SCHEMA.get(processor, ())
    return {k: v for k, v in values.items() if k in accepted}


# The settings that say which network takes a list of widths and which depth stands beside the list.
_WIDTH_AND_DEPTH_SETTINGS = ('hidden_dim', 'n_layers', 'hidden_dim_y', 'n_layers_y', 'hidden_dim_head',
                             'n_layers_head', 'critic_type', 'embedding_model', 'embedding_model_y')


def _warn_depths_beside_a_list(base_params: dict, sweep_grid: Optional[dict], set_by_caller: set) -> None:
    """Warn about each depth that the caller set beside a list of widths, in every configuration of a grid.

    A network that takes a list of widths has one hidden layer for each width, so it does not read its
    depth. A call can name three such pairs: ``hidden_dim`` with ``n_layers``, the widths of Y with
    ``n_layers_y`` and ``hidden_dim_head`` with ``n_layers_head``. Each network is judged as
    models.factory.build_critic builds it. The encoder of Y takes the widths of X where ``hidden_dim_y`` is unset
    and the depth of X where ``n_layers_y`` is unset. The head exists for ``critic_type='hybrid'`` only.
    A depth that equals the number of widths agrees with the list and is not named. A custom critic and a
    custom encoder read the two settings as they like, and an encoder that takes one width refuses a list
    when it is built, so none of them is judged. Each warning says how to ask for that many layers of
    one width.
    """
    found = OrderedDict()
    for params in _grid_settings(base_params, sweep_grid, _WIDTH_AND_DEPTH_SETTINGS):
        if params.get('custom_critic') is not None:
            continue
        critic = setting(params, 'critic_type')
        each_side = embeds_each_side(critic)
        widths_x, own_y = params.get('hidden_dim'), params.get('hidden_dim_y')
        widths_y, widths_head = (widths_x if own_y is None else own_y), params.get('hidden_dim_head')
        depth_x, depth_y, depth_head = params.get('n_layers'), params.get('n_layers_y'), params.get('n_layers_head')
        model_x = str(setting(params, 'embedding_model')).lower()
        custom_x = params.get('custom_embedding_cls')
        custom_y = params.get('custom_embedding_cls_y') or (None if params.get('embedding_model_y') else custom_x)
        takes_x = custom_x is None and takes_width_list(model_x)
        takes_y = custom_y is None and takes_width_list(params.get('embedding_model_y') or model_x)

        pairs = []   # (the list, its name, the networks that take it, the names of the pair, the depth)
        if isinstance(widths_x, list) and 'n_layers' in set_by_caller and depth_x != len(widths_x):
            # Y reads the depth of X only where it has neither a list nor a depth of its own.
            sides = ['X'] * takes_x + ['Y'] * (takes_y and own_y is None and depth_y is None)
            who = ("the network of critic_type='concat' has" if not each_side
                   else f"the encoder of {sides[0]} has" if len(sides) == 1
                   else "the encoders of X and Y have" if sides else None)
            pairs.append((widths_x, 'hidden_dim', who, 'hidden_dim', 'n_layers', depth_x))
        if each_side and takes_y and isinstance(widths_y, list) and depth_y not in (None, len(widths_y)):
            pairs.append((widths_y, 'hidden_dim' if own_y is None else 'hidden_dim_y', "the encoder of Y has",
                          'hidden_dim_y', 'n_layers_y', depth_y))
        # An empty list for the head is refused when the head is built.
        if (critic == 'hybrid' and isinstance(widths_head, list) and widths_head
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
_LOSS_SETTINGS = ('use_decoder', 'use_variational', 'beta', 'decoder_lambda', 'decoder_lambda_x',
                  'decoder_lambda_y')


def _announce_loss(params: dict) -> None:
    """Say what beta and the lambdas of one configuration mean whenever the bottleneck terms are in play,
    and warn about a lambda that outweighs the MI term."""
    variational = bool(setting(params, 'use_variational'))
    if setting(params, 'use_decoder'):
        beta = float(setting(params, 'beta'))
        lam_x = _decoder_lambda(params, 'x')
        lam_y = _decoder_lambda(params, 'y')
        if variational:
            logger.info(
                f"With decoders and a variational encoder the loss is "
                f"KL - beta * (MI - lambda_x * rec_x - lambda_y * rec_y). Each lambda "
                f"is measured against the MI term. The effective weight on "
                f"reconstruction is beta * lambda ({beta * float(lam_x):.4g} for X and "
                f"{beta * float(lam_y):.4g} for Y at beta={beta:g}). Lower the lambdas "
                f"to hold reconstruction further back."
            )
        else:
            logger.info(
                f"With decoders the loss is "
                f"-(MI - lambda_x * rec_x - lambda_y * rec_y). Each lambda is measured "
                f"against the MI term and carries its full weight here "
                f"({float(lam_x):.4g} for X and {float(lam_y):.4g} for Y). beta "
                f"applies only once a variational encoder supplies a KL term."
            )
        for name, value in (('decoder_lambda_x', lam_x), ('decoder_lambda_y', lam_y)):
            if float(value) >= 1.0:
                warnings.warn(
                    f"{name}={float(value):g} weighs reconstruction at least as "
                    f"heavily as the mutual information it is there to regularise. "
                    f"The lambdas are relative to the MI term. Values well below 1 are "
                    f"the usual choice.",
                    UserWarning, stacklevel=user_stacklevel(),
                )
    elif variational:
        logger.info(
            f"With a variational encoder the loss is KL - beta * MI. "
            f"beta={float(setting(params, 'beta')):g} sets how far the MI term "
            f"outweighs the KL penalty on the embedding."
        )


def run(
    x_data: Union[np.ndarray, torch.Tensor, List],
    y_data: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
    *,
    mode: str = 'estimate',
    # The quantity that a named function sets (analysis.quantity.Quantity). No page documents it.
    _quantity: Optional[Union[str, Quantity]] = None,
    processing: Optional[Union[Processing, Dict[str, Any]]] = None,
    preprocessing: Optional[Union[Preprocessing, Dict[str, Any]]] = None,
    model: Optional[Union[Model, Dict[str, Any]]] = None,
    training: Optional[Union[Training, Dict[str, Any]]] = None,
    split: Optional[Union[Split, Dict[str, Any]]] = None,
    estimator: Optional[Union[Estimator, str, Dict[str, Any]]] = None,
    output: Optional[Union[Output, Dict[str, Any]]] = None,
    sweep_grid: Optional[Dict[str, list]] = None,
    rigorous: Optional[Union[Rigorous, Dict[str, Any]]] = None,
    precision: Optional[Union[Precision, Dict[str, Any]]] = None,
    lag: Optional[Union[Lag, Dict[str, Any]]] = None,
    transfer: Optional[Union[Transfer, Dict[str, Any]]] = None,
    dimensionality: Optional[Union[Dimensionality, Dict[str, Any]]] = None,
    conditional: Optional[Union[Conditional, Dict[str, Any]]] = None,
    interaction: Optional[Union[Interaction, Dict[str, Any]]] = None,
    pairwise: Optional[Union[Pairwise, Dict[str, Any]]] = None,
    n_workers: int = 1,
    warn_networks_above: int = 100,
    seed: Optional[int] = None,
    verbose: Optional[bool] = None,
    show_progress: bool = True,
    device: Optional[str] = None,
    permutation_test: bool = False,
    n_permutations: int = 10,
    permutation_shuffle: str = 'circular',
    permutation_min_shift: float = 0.1,
    min_permutations: int = 100,
) -> Results:
    """Unified entry point for all NeuralMI analyses (config-based API).

    Parameters are grouped into a small set of typed config objects (see
    :mod:`neural_mi.config`). Every config is optional. Omitted configs and unset fields fall back to the defaults in
    :data:`neural_mi.defaults.BASE_PARAMS_SCHEMA`. Anywhere a config is accepted
    a plain ``dict`` with the same keys works too, so importing the classes is
    optional.

    Parameters
    ----------
    x_data, y_data : array-like
        Input data for variables X and Y. ``y_data`` is required for all modes
        except ``'dimensionality'``/``'pairwise'`` (self-pairwise). With
        ``processing=Processing(x='continuous'|'categorical', ...)``, raw arrays
        are shape ``(n_timepoints, n_channels)`` (a 1-D array is treated as
        ``(n_timepoints, 1)``). With ``processing=Processing(x='spike', ...)``,
        pass a list of 1-D arrays of spike times, one per channel/neuron.
        Already-processed data (``processing=None``) is shape
        ``(n_samples, n_channels, window_size)`` (3-D) or ``(n_samples, n_channels)``
        (2-D, treated as a trailing window size of 1).

        Rows given without a processor carry no order in time, so a rigorous ladder cuts
        them in a random order. The named functions such as :func:`instantaneous_mi` record
        that consecutive rows are consecutive steps, so their chunks are contiguous and the
        leak checks of the split apply. On the same arrays and seed the two can therefore
        differ with a random split and an evaluation subset.
    mode : {'estimate', 'sweep', 'rigorous', 'lag', 'precision', 'conditional', 'interaction', 'transfer', 'pairwise', 'dimensionality'}, default='estimate'
        The analysis to run.
    processing : Processing or dict, optional
        Raw-data processors, e.g. ``Processing(x='continuous', x_params={'window_size': 1})``.
    preprocessing : Preprocessing or dict, optional
        Transforms of each continuous stream before rows are built from it,
        e.g. ``Preprocessing(channel='zscore')``. Recorded in
        ``result.params['preprocessing']``. See :mod:`neural_mi.preprocessing`.
    model : Model or dict, optional
        Architecture, e.g. ``Model(embedding_dim=16, hidden_dim=64, critic_type='separable')``.
    training : Training or dict, optional
        Optimisation loop, e.g. ``Training(learning_rate=1e-3, batch_size=128)``.
    split : Split or dict, optional
        Splitting strategy, e.g. ``Split(mode='random')``.
    estimator : Estimator, str, or dict, optional
        MI estimator. Accepts a bare name (``estimator='smile'``) or
        ``Estimator(name='smile', params={'clip': 5.0})``.
    output : Output or dict, optional
        Units, spectral tracking, embedding returns, and display labels.
    sweep_grid : dict, optional
        Setting names mapped to the values to run. A list, tuple, range or
        array gives one configuration per value and a single value fixes the
        setting. Every combination of values is one configuration and
        ``run_id`` repeats each one. What each analysis accepts is its row of
        ``analysis.modes.ANALYSES``.
    rigorous, precision, lag, transfer, dimensionality, conditional, interaction, pairwise : mode config or dict, optional
        Mode-specific parameters. Only the one matching ``mode`` is used, except
        ``rigorous``, which asks for the rigorous correction in every other mode
        whose analysis accepts it. E.g.
        ``rigorous=Rigorous(confidence_level=0.68)``,
        ``precision=Precision(tau_grid=[...])``,
        ``transfer=Transfer(history_window=10)`` (or ``Transfer(history_window=10, w_data=w)`` for conditional TE),
        ``conditional=Conditional(w_data=w)``,
        ``interaction=Interaction(w_data=w)``,
        ``pairwise=Pairwise(pairs=[(0, 1), (0, 2)])``.
    n_workers : int, default=1
        Worker processes for parallelisable modes.
    warn_networks_above : int, default=100
        The call warns when it trains more networks than this, the runs of a
        permutation test included. The log gives the number for every call.
    seed : int, optional
        Random seed (``random``/``numpy``/``torch``). **Reproducible at any
        ``n_workers``.** Each task seeds itself from ``seed``, its repeat and
        its role (``neural_mi/seeds.py``), so which worker runs which task, and
        in what order, does not change what it draws. Results at different
        ``n_workers`` agree to within float rounding. On some platforms a worker
        process rounds the last digits of its arithmetic differently from the
        calling process. Without a seed one is drawn and
        recorded in ``Results.params['random_seed']``: the terms of a difference
        quantity share their split and evaluation rows through it.
    verbose : bool, optional
        True shows the library's informational log lines for this call. False hides them and
        keeps the log lines at warning level and above. Python warnings do not depend on it.
        None, the default, keeps the level set by ``nmi.set_verbosity()``.
    show_progress : bool
        Progress bars.
    device : str, optional
        Compute device ('cpu'/'cuda'/'mps'); auto-detected if None.
    permutation_test : bool, default=False
        Test every ``dataframe`` row against a null built by rerunning the call
        with X moved in time. The move breaks X's alignment with Y (and W) and
        leaves every other relation in place. Adds a ``p_value`` column and
        stores each row's null under ``details[config_id]['null_distribution']``.
    n_permutations : int, default=10
        Number of shifts when ``permutation_test=True``. Each one reruns the
        whole call. The smallest p-value reachable is ``1 / (n_permutations + 1)``,
        and a call with fewer than ``min_permutations`` warns.
    permutation_shuffle : {'circular', 'block'}, default='circular'
        How X is moved. ``'circular'`` shifts it by one random offset along
        its time axis, wrapping at the end, with offsets within
        ``permutation_min_shift`` of the recording's length of zero excluded.
        ``'block'`` cuts it into contiguous blocks one window long and reorders
        them.
    permutation_min_shift : float, default=0.1
        The share of the recording's length within which a circular shift is
        too close to zero, in either direction, to break the dependence. It
        must be at least 0 and below 0.5.
    min_permutations : int, default=100
        The call warns when a permutation test runs fewer trials than this,
        since the smallest p-value that the test can report is
        ``1 / (n_permutations + 1)``.

    Returns
    -------
    neural_mi.results.Results

    Examples
    --------
    >>> import neural_mi as nmi
    >>> from neural_mi import Model, Training, Split, Processing, Rigorous
    >>> results = nmi.run(
    ...     x_raw, y_raw, mode='rigorous',
    ...     processing=Processing(x='continuous', x_params={'window_size': 1}),
    ...     model=Model(embedding_dim=16, hidden_dim=64),
    ...     training=Training(batch_size=128),
    ...     split=Split(mode='random'),
    ...     rigorous=Rigorous(confidence_level=0.68),
    ...     n_workers=4, seed=42,
    ... )
    """
    if mode not in MODES:
        raise ValueError(
            f"Unknown mode: '{mode}'. Expected one of: "
            f"{', '.join(repr(m) for m in MODES)}."
        )
    # Coerce dict/str inputs to config instances.
    model = as_config(model, Model)
    if model is not None:
        check_custom_critic(model.custom_critic)
    training = as_config(training, Training)
    split = as_config(split, Split)
    output = as_config(output, Output)
    processing = as_config(processing, Processing)
    preprocessing = as_config(preprocessing, Preprocessing)
    if preprocessing is not None:
        _resolve_preprocessing(preprocessing)       # a name or transform it cannot use raises here
    if isinstance(estimator, str):
        estimator = Estimator(name=estimator)
    else:
        estimator = as_config(estimator, Estimator)
    sweep_grid = _normalise_grid(sweep_grid)
    x_data, y_data, _w_given, _streams_given, quantity, mode, sweep_grid = _call_quantity(
        x_data, y_data, _quantity, mode, sweep_grid, rigorous)
    _warn_ineffective_settings(mode, model, training, output, split, estimator)
    _check_estimator_params(estimator)
    if estimator is not None and not trains_network(estimator.name) and MODES[mode].reads_critic:
        raise ValueError(
            f"mode='{mode}' reads the embeddings of a trained critic, and estimator='{estimator.name}' "
            f"trains none. Use a critic estimator ('infonce' or 'smile') for this mode."
        )

    # Named engine parameters (computed once at import, see _ENGINE_PARAMS) decide
    # each lowered key's bucket: a named engine kwarg vs the base_params dict /
    # analysis_kwargs.
    _named = _ENGINE_PARAMS

    base_params: Dict[str, Any] = {}
    flat: Dict[str, Any] = {}
    analysis_kwargs: Dict[str, Any] = {}

    def _route_base(d):
        for k, v in d.items():
            (flat if k in _named else base_params)[k] = v

    def _route_analysis(d):
        for k, v in d.items():
            (flat if k in _named else analysis_kwargs)[k] = v

    if model is not None:
        _route_base(model.settings())
    if training is not None:
        _route_base(training.settings())
    if split is not None:
        _route_base(split.settings())
    if output is not None:
        given = output.settings()
        # The channel names label the result.
        flat.update({name: given.pop(name) for name in LABELS if name in given})
        _route_base(given)
    if estimator is not None:
        if estimator.name is not None:
            flat['estimator'] = estimator.name
        if estimator.params is not None:
            flat['estimator_params'] = estimator.params
    if processing is not None:
        _route_analysis(processing.settings())
    if preprocessing is not None:
        # The data check's settings, which every task reads where it checks rows.
        _route_base(_check_settings(preprocessing))

    # Mode-specific config: only the one matching `mode` is consulted.
    _provided = {'rigorous': rigorous, 'precision': precision, 'lag': lag,
                 'transfer': transfer, 'dimensionality': dimensionality,
                 'conditional': conditional, 'interaction': interaction,
                 'pairwise': pairwise}
    _spec = MODES[mode]
    # Rigorous(...) is the config of mode='rigorous' and the rigorous correction of every other mode.
    _correction = as_config(rigorous, Rigorous) if rigorous is not None and not _spec.extrapolates else None
    _stray = [name for name, cfg in _provided.items()
              if cfg is not None and name != mode and not (name == 'rigorous' and _correction is not None)]
    if _stray:
        warnings.warn(
            f"Mode config(s) {_stray} were provided for a call with mode='{mode}' and are "
            f"ignored. Only the config of the active mode is used.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    mode_cfg = as_config(_provided[mode], _spec.config) if _spec.config is not None else None
    if mode_cfg is not None:
        given = mode_cfg.settings()
        if 'w_data' in given:
            flat['w_data'] = given.pop('w_data')
        if 'bidirectional' in given:
            # The engine knows it as bidirectional_te, apart from Model(bidirectional) of a recurrent encoder.
            given['bidirectional_te'] = given.pop('bidirectional')
        _route_analysis(given)
    if _correction is not None:
        if getattr(mode_cfg, 'rigorous', None):
            raise ValueError(
                f"The call asks for the rigorous correction twice, with rigorous=Rigorous(...) and with "
                f"{type(mode_cfg).__name__}(rigorous=True). Give its settings in one of the two."
            )
        _route_analysis({**_correction.settings(), 'rigorous': True})
    if quantity is None and _spec.quantity is not None and _spec.quantity.offsets is not None:
        # mode='transfer' estimates transfer entropy with the windows of its config or of the grid.
        quantity = _config_quantity(_spec.quantity, mode_cfg, sweep_grid, mode)
    _check_grid(mode, sweep_grid, model, training, output, split, estimator,
                quantity_keys=tuple(resolve_quantity(quantity)[0].parameters) if quantity is not None else ())
    # A quantity defined by time offsets builds both of its groups from its streams.
    _call_kind = resolve_quantity(quantity)[0] if quantity is not None else (_spec.quantity or QUANTITIES['mi'])
    _check_requests(mode, model, output, sweep_grid, y_data is not None or _call_kind.offsets is not None,
                    permutation_test, _spec.extrapolates or bool(analysis_kwargs.get('rigorous')),
                    several_terms=len(_call_kind.terms) > 1)
    if _w_given is not None and flat.get('w_data') is None:
        flat['w_data'] = _w_given

    # Runtime / dispatch args (always forwarded).
    flat['mode'] = mode
    flat['sweep_grid'] = sweep_grid
    # The terms of a difference quantity (conditional MI, transfer entropy,
    # interaction information and the named quantities built on them) are
    # separate training runs. They are trained and evaluated on the same rows
    # only because every run draws its split, its evaluation rows and its shifts
    # from generators seeded by the call's seed, so a call without one gets one.
    # It is drawn from NumPy's global state, so a session seeded globally
    # (np.random.seed) still reproduces its calls.
    if seed is None:
        seed = int(np.random.randint(2 ** 31))
        logger.info(f"No seed was given: using seed={seed}, recorded in Results.params['random_seed'].")
    flat['random_seed'] = seed
    flat['verbose'] = verbose
    flat['show_progress'] = show_progress
    if not isinstance(warn_networks_above, int) or isinstance(warn_networks_above, bool) or warn_networks_above < 1:
        raise ValueError(f"warn_networks_above must be an int of at least 1, got {warn_networks_above!r}.")
    flat['warn_networks_above'] = warn_networks_above
    flat['device'] = device
    flat['permutation_test'] = permutation_test
    flat['n_permutations'] = n_permutations
    flat['permutation_shuffle'] = permutation_shuffle
    flat['permutation_min_shift'] = permutation_min_shift
    flat['min_permutations'] = min_permutations
    flat['preprocessing'] = preprocessing
    flat['quantity'] = quantity
    flat['streams'] = _streams_given
    analysis_kwargs['n_workers'] = n_workers

    if base_params:
        flat['base_params'] = base_params

    # A directory becomes one file stem, named after the quantity that the call names, or else after its mode.
    save_path = resolve_model_path(flat.get('save_best_model_path'), quantity.name if quantity is not None else mode)
    if save_path:
        flat['save_best_model_path'] = save_path
    started = time.time()
    with call_verbosity(verbose), collect_repeats(), one_call():
        result = _run_flat(x_data, y_data, **flat, **analysis_kwargs)
    if save_path:
        _report_saved_networks(save_path, started)
    return result


def _report_saved_networks(save_path: str, started: float) -> None:
    """Say how many networks the call saved, and how much space they take."""
    root, ext = os.path.splitext(save_path)
    saved = [f for f in glob.glob(glob.escape(root) + '*' + ext)
             if os.path.getmtime(f) >= started - 1]
    if not saved:
        return
    size = sum(os.path.getsize(f) for f in saved) / 2 ** 20
    where = save_path if len(saved) == 1 else f"{root}_<labels>{ext}"
    logger.info(f"Saved {len(saved)} network(s) of {size:.1f} MB in total as {where}.")


def _run_flat(
    x_data: Union[np.ndarray, torch.Tensor, List],
    y_data: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
    x_time: Optional[np.ndarray] = None,
    y_time: Optional[np.ndarray] = None,
    mode: str = 'estimate',
    processor_type_x: Optional[str] = None,
    processor_params_x: Optional[Dict[str, Any]] = None,
    processor_type_y: Optional[str] = None,
    processor_params_y: Optional[Dict[str, Any]] = None,
    base_params: Optional[Dict[str, Any]] = None,
    sweep_grid: Optional[Dict[str, list]] = None,
    output_units: str = 'bits',
    estimator: str = 'infonce',
    estimator_params: Optional[Dict[str, Any]] = None,
    custom_critic: Optional[Any] = None,
    custom_embedding_cls: Optional[type] = None,
    save_best_model_path: Optional[str] = None,
    random_seed: Optional[int] = None,
    verbose: Optional[bool] = None,
    show_progress: bool = True,
    device: Optional[str] = None,
    split_mode: str = 'blocked',
    train_fraction: float = 0.9,
    n_test_blocks: int = 5,
    split_gap_fraction: float = 0.5,
    train_indices: Optional[np.ndarray] = None,
    test_indices: Optional[np.ndarray] = None,
    curvature_t_threshold: float = 2.0,
    min_gamma_points: int = 5,
    confidence_level: float = 0.68,
    max_eval_samples: int = 5000,
    train_subset_size: Optional[Union[int, str]] = None,
    test_subset_size: Optional[Union[int, str]] = None,
    track_spectral_history: bool = False,
    tau_grid: Optional[List[float]] = None,
    corrupt_target: str = 'x',
    corruption_method: str = 'rounding',
    n_noise_samples: int = 50,
    threshold_ratio: Union[float, List[float]] = 0.9,
    permutation_test: bool = False,
    n_permutations: int = 10,
    permutation_shuffle: str = 'circular',
    permutation_min_shift: float = 0.1,
    min_permutations: int = 100,
    history_window: Optional[int] = None,
    prediction_horizon: int = 1,
    stride: int = 1,
    bidirectional_te: bool = False,
    w_data: Optional[Union[np.ndarray, torch.Tensor]] = None,
    w_time: Optional[np.ndarray] = None,
    w_processor_type: Optional[str] = None,
    w_processor_params: Optional[Dict[str, Any]] = None,
    n_epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    shared_encoder: Optional[bool] = None,
    return_embeddings: bool = False,
    lag_range: Optional[List] = None,
    use_spectral_norm: bool = True,
    gradient_clip_val: Optional[float] = None,
    optimizer: Union[str, type] = 'adam',
    optimizer_params: Optional[Dict[str, Any]] = None,
    scheduler: Union[str, type, None] = None,
    scheduler_params: Optional[Dict[str, Any]] = None,
    eval_train: Union[bool, float, int] = False,
    peak_fraction: float = 1.0,
    epoch_rule: str = 'plateau_start',
    dropout: Optional[float] = None,
    norm_layer: Optional[str] = None,
    use_amp: Union[bool, str] = 'auto',
    track_embeddings: Optional[Union[bool, float, int, str]] = None,
    return_rotated_embeddings: Optional[bool] = None,
    whitening: Optional[str] = None,
    rotated_embeddings_per_epoch: Optional[bool] = None,
    return_rotation_matrices: Optional[bool] = None,
    channel_names_x: Optional[List[str]] = None,
    channel_names_y: Optional[List[str]] = None,
    preprocessing: Optional[Preprocessing] = None,
    _grid_part: Optional[Dict[str, Any]] = None,
    warn_networks_above: Optional[int] = None,
    quantity: Optional[Any] = None,
    streams: Optional[Dict[str, Any]] = None,
    **analysis_kwargs
) -> Results:
    """Flat-kwarg engine behind :func:`run`; see that function's docstring for
    the public API and parameter semantics.

    ``_grid_part`` marks a call that runs one preparation of a larger grid
    (see :func:`_run_preparation_grid`); it skips the checks and messages
    that belong to the whole call. ``quantity`` is the quantity that the call
    names, and ``streams`` the streams of a mapping passed in place of ``x_data``.
    """
    sweep_grid = _normalise_grid(sweep_grid)
    if isinstance(min_permutations, bool) or not isinstance(min_permutations, int) or min_permutations < 1:
        raise ValueError(f"min_permutations must be a positive integer, got {min_permutations!r}.")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, int) or n_permutations < 1:
        raise ValueError(f"n_permutations must be a positive integer, got {n_permutations!r}.")
    _call_args = dict(locals())
    # Y and W read with X's processor and settings when they have none of their
    # own (defaults.stream_processing), resolved here once for every path below:
    # the rows cut here, the tasks that cut their own, and a processor grid's
    # parts. A stream passed as rows built already (3-D) inherits nothing.
    _spec = MODES[mode]
    # The quantity of the call (_quantity_of_flat). One defined by time offsets builds its rows from the
    # series of its streams (modes.prepare_offsets). A quantity whose terms read W reads the stream W.
    _kind, _qparams = _quantity_of_flat(quantity, _spec, history_window, prediction_horizon, stride,
                                        bidirectional_te)
    _offsets = _kind.offsets is not None
    _quantity_reads_w = 'w' in _kind.streams_read()
    _w_reads_x = _quantity_reads_w and w_data is not None
    _w_named = w_processor_type
    processor_type_y, processor_params_y = stream_processing(
        processor_type_y, processor_params_y, processor_type_x, processor_params_x, y_data)
    if _w_reads_x:
        w_processor_type, w_processor_params = stream_processing(
            w_processor_type, w_processor_params, processor_type_x, processor_params_x, w_data)
    _w_takes_xs_processor = _w_reads_x and _w_named is None and w_processor_type is not None
    _call_args.update(processor_type_y=processor_type_y, processor_params_y=processor_params_y,
                      w_processor_type=w_processor_type, w_processor_params=w_processor_params)

    # run(verbose=True) logs INFO for this call and verbose=False only warnings
    # and errors. None keeps the level nmi.set_verbosity() chose.
    import logging as _logging
    _reset_retention()  # dedup is per run, not per process lifetime
    _prev_level = logger.level
    _prev_handler_levels = [h.level for h in logger.handlers]
    _prev_cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    if verbose is not None:
        target_level = _logging.INFO if verbose else _logging.WARNING
        logger.setLevel(target_level)
        for h in logger.handlers:
            h.setLevel(target_level)
    try:
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(random_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        if _grid_part is None:
            _streams = _stream_processors(_quantity_reads_w, processor_type_x, processor_type_y,
                                          w_processor_type, w_data)
            _prep_grid = _preparation_grid(mode, sweep_grid, _streams,
                                           quantity_keys=(tuple(resolve_quantity(quantity)[0].parameters)
                                                          if quantity is not None else ()))
            _settings = {**analysis_kwargs, 'lag_range': lag_range if lag_range is not None
                         else analysis_kwargs.get('lag_range'), 'bidirectional': bidirectional_te,
                         'curvature_t_threshold': curvature_t_threshold, 'min_gamma_points': min_gamma_points,
                         'confidence_level': confidence_level}
            _networks = networks_of(mode, sweep_grid, {k: v for k, v in _settings.items() if v is not None},
                                    n_pairs=_n_pairs(analysis_kwargs, x_data, y_data),
                                    n_permutations=n_permutations if permutation_test else 0)
            _announce_call(mode, sweep_grid, permutation_test, n_permutations, analysis_kwargs, _networks,
                           warn_networks_above if warn_networks_above is not None
                           else default_of('warn_networks_above'),
                           has_y=y_data is not None, save_path=save_best_model_path,
                           min_permutations=min_permutations)
            if _prep_grid:
                return _run_preparation_grid(_call_args, _prep_grid, _streams)
        # Results do not depend on n_workers beyond float rounding:
        # run_training_task seeds random/numpy/torch inside each worker from the
        # call's seed, the task's repeat and its role (neural_mi/seeds.py), so
        # which worker runs a task, and when, does not change what it draws.

        if base_params is None: base_params = {}
        # Copy so we never mutate the caller's dict across multiple calls
        base_params = dict(base_params)

        def _inject(bp: dict, key: str, val) -> None:
            """Set bp[key] to val when val was given."""
            if val is not None:
                bp[key] = val

        # Explicit arguments go into base_params, where they are validated.
        # Time vectors travel with the params so that windowing done inside a
        # task sees the same clock create_dataset(x_time=...) sees here. Without
        # them a continuous X would be windowed in sample units while a spike Y
        # is in seconds, and no window could satisfy coverage.
        _inject(base_params, 'x_time', x_time)
        _inject(base_params, 'y_time', y_time)
        _inject(base_params, 'output_units', output_units)
        _inject(base_params, 'verbose', verbose)
        _inject(base_params, 'show_progress', show_progress)
        _inject(base_params, 'device', device)
        _inject(base_params, 'estimator_name', estimator)
        # No `or {}` here: an unset argument must leave base_params alone, and
        # apply_defaults() fills the key when neither sets it.
        _inject(base_params, 'estimator_params', estimator_params)
        _inject(base_params, 'custom_critic', custom_critic)
        _inject(base_params, 'custom_embedding_cls', custom_embedding_cls)
        _inject(base_params, 'save_best_model_path', save_best_model_path)
        _inject(base_params, 'split_mode', split_mode)
        _inject(base_params, 'train_fraction', train_fraction)
        _inject(base_params, 'n_test_blocks', n_test_blocks)
        _inject(base_params, 'split_gap_fraction', split_gap_fraction)
        _inject(base_params, 'train_indices', train_indices)
        _inject(base_params, 'test_indices', test_indices)
        # Said here, where the caller's own indices arrive. The trainer also
        # receives indices the library chose itself (precision reuses one split
        # for its whole sweep, dimensionality shares one across its fits), and
        # those are no reason to warn.
        if train_indices is not None or test_indices is not None:
            _check_custom_split(mode, train_indices, test_indices,
                                processed=any(p is not None for p in
                                              (processor_type_x, processor_type_y, w_processor_type)),
                                analysis_kwargs=analysis_kwargs,
                                by_offsets=_offsets and not _rows_are_the_input(_kind, _qparams))
        # Trainer arguments
        _inject(base_params, 'max_eval_samples', max_eval_samples)
        _inject(base_params, 'train_subset_size', train_subset_size)
        _inject(base_params, 'test_subset_size', test_subset_size)
        _inject(base_params, 'use_spectral_norm', use_spectral_norm)
        _inject(base_params, 'gradient_clip_val', gradient_clip_val)
        _inject(base_params, 'optimizer', optimizer)
        # No `or {}`, as for estimator_params.
        _inject(base_params, 'optimizer_params', optimizer_params)
        _inject(base_params, 'scheduler', scheduler)
        _inject(base_params, 'scheduler_params', scheduler_params)
        _inject(base_params, 'eval_train', eval_train)
        _inject(base_params, 'peak_fraction', peak_fraction)
        _inject(base_params, 'epoch_rule', epoch_rule)
        _inject(base_params, 'dropout', dropout)
        _inject(base_params, 'norm_layer', norm_layer)
        _inject(base_params, 'use_amp', use_amp)

        _inject(base_params, 'track_spectral_history', track_spectral_history)

        _inject(base_params, 'processor_type_x', processor_type_x)
        _inject(base_params, 'processor_params_x', processor_params_x)
        _inject(base_params, 'processor_type_y', processor_type_y)
        _inject(base_params, 'processor_params_y', processor_params_y)
        if random_seed is not None:
            _inject(base_params, 'random_seed', random_seed)

        # Top-level shortcuts: inject into base_params
        _inject(base_params, 'n_epochs', n_epochs)
        _inject(base_params, 'batch_size', batch_size)
        _inject(base_params, 'shared_encoder', shared_encoder)
        if return_embeddings:
            base_params['return_embeddings'] = True
        _inject(base_params, 'track_embeddings', track_embeddings)
        _inject(base_params, 'return_rotated_embeddings', return_rotated_embeddings)
        _inject(base_params, 'whitening', whitening)
        _inject(base_params, 'rotated_embeddings_per_epoch', rotated_embeddings_per_epoch)
        _inject(base_params, 'return_rotation_matrices', return_rotation_matrices)

        if permutation_shuffle not in ('circular', 'block'):
            raise ValueError(
                f"permutation_shuffle must be 'circular' or 'block', got {permutation_shuffle!r}."
            )
        if not 0.0 <= permutation_min_shift < 0.5:
            raise ValueError(
                f"permutation_min_shift must be at least 0 and below 0.5, got {permutation_min_shift!r}. A "
                f"circular shift is drawn between that share of the recording and one minus it."
            )

        # Verify conditional-MI / interaction-information / conditional-TE input.
        # w_data is the shared "third variable" slot for all three modes
        # (Conditional/Interaction/Transfer all name it identically, see
        # config.py) -- one variable, three possible roles, dispatched by mode.
        if w_data is not None and not _quantity_reads_w:
            warnings.warn(
                f"w_data was provided but {_kind.label} does not use it. A quantity of several terms, such as "
                f"conditional MI, reads it.",
                UserWarning, stacklevel=user_stacklevel()
            )

        # Validate parameters and apply defaults to base_params
        _pre_default_keys = set(base_params.keys())
        param_validator = ParameterValidator(locals())
        param_validator.validate()
        param_validator.apply_defaults()
        # The settings the mode sets itself where the caller left them unset
        # (analysis/modes.py, MODES). A grid key counts as set: each grid point
        # is resolved where it is merged.
        if _spec.overrides is not None:
            base_params.update(_spec.overrides(base_params, _pre_default_keys | set(sweep_grid or {}),
                                               y_data is not None))

        # A depth beside a list of widths is not read by the network that takes the list. n_layers
        # counts only when the caller set it (before the defaults were applied, or in the grid).
        _warn_depths_beside_a_list(base_params, sweep_grid, _pre_default_keys | set(sweep_grid or {}))

        # Announce what beta and the lambdas mean whenever the bottleneck terms
        # are in play, since the same numbers meant something else under an
        # absolute-weight reading of the reconstruction terms. Each configuration
        # of a grid that differs in them is announced.
        for _params in _grid_settings(base_params, sweep_grid, _LOSS_SETTINGS):
            _announce_loss(_params)

        DataValidator(x_data, y_data, processor_type_x, processor_type_y).validate()
    
        # A 3-D array/tensor passed with processor_type=None is already
        # pre-windowed (N, C, W) sequential data, so an encoder that needs a
        # time axis may read it without a processor.
        _has_time_dim = hasattr(x_data, 'ndim') and x_data.ndim == 3
        # A quantity defined by time offsets builds its rows from raw (T, n_channels) series, which is the
        # shape that it expects. Every other call windows its streams with a processor or passes rows built
        # already.
        _mode_builds_own_windows = _offsets
        # Checked per side, since the two sides can name different encoders and
        # are read through their own processor. A sequential encoder on Y with a
        # static Y is the same mistake as on X. Every encoder a grid names is checked.
        _sides = [('embedding_model', setting(_params, 'embedding_model'), 'processor_type_x', x_data)
                  for _params in _grid_settings(base_params, sweep_grid, ('embedding_model',))]
        _sides += [('embedding_model_y', _params['embedding_model_y'], 'processor_type_y', y_data)
                   for _params in _grid_settings(base_params, sweep_grid, ('embedding_model_y',))
                   if _params.get('embedding_model_y') is not None]
        for _name, _emb, _proc_key, _side_data in _sides:
            _side_proc = base_params.get(_proc_key, None)
            _side_time_dim = hasattr(_side_data, 'ndim') and _side_data.ndim == 3
            if (_side_proc is None and getattr(ENCODERS.get(str(_emb).lower()), 'needs_time_axis', False)
                    and not _side_time_dim and not _mode_builds_own_windows):
                _stream = _proc_key[-1]
                raise ValueError(
                    f"{_name}='{_emb}' needs input with a time axis. "
                    f"{_stream.upper()} has no processor and so no time axis. Set "
                    f"Processing({_stream}=...) to a windowed processor ('continuous', "
                    f"'spike' or 'categorical') or switch {_name} to 'mlp' or 'linear'."
                )
    
        run_params = {"mode": mode, "processor_type_x": processor_type_x, "processor_params_x": processor_params_x,
                      "processor_type_y": processor_type_y, "processor_params_y": processor_params_y,
                      "base_params": base_params, "sweep_grid": sweep_grid, "output_units": output_units,
                      "estimator": estimator, "random_seed": random_seed, "curvature_t_threshold": curvature_t_threshold,
                      "min_gamma_points": min_gamma_points, "confidence_level": confidence_level,
                      **analysis_kwargs}
        if channel_names_x is not None: run_params['channel_names_x'] = channel_names_x
        if channel_names_y is not None: run_params['channel_names_y'] = channel_names_y
        if preprocessing is not None:
            run_params['preprocessing'] = _describe_preprocessing(preprocessing)

    
        # Y and W were resolved at the top: each reads with X's processor and
        # settings when it has none of its own.
        _effective_processor_type_y = processor_type_y
        # How the encoders scale each stream (Model(input_scaling=...)), decided
        # once here from the kind of rows each stream gives, before the paths
        # below clear the processor types of rows they build themselves
        # (data.processors.stream_scaling). Without y_data, Y is half of X's channels.
        _scaling_kinds = {
            'x': stream_kind_of(processor_type_x, processor_params_x),
            'w': stream_kind_of(w_processor_type, w_processor_params),
            'y': (stream_kind_of(_effective_processor_type_y, processor_params_y) if y_data is not None
                  else stream_kind_of(processor_type_x, processor_params_x))}
        base_params['_scaled_streams'] = scaled_streams(base_params, _scaling_kinds)
        if _w_takes_xs_processor:
            logger.info(
                f"mode='{mode}': w_data has no processor of its own, so X's processor "
                f"('{processor_type_x}') builds its rows on the same grid. Set Processing(w=...) to "
                f"process it differently."
            )
        # The streams as Preprocessing(...) asks, before any rows are built from
        # them, and the data check, which changes nothing
        # (neural_mi/preprocessing.py). A quantity defined by time offsets takes
        # both on its series, once its streams are on one grid
        # (modes.prepare_offsets).
        _processor_of = {'x': processor_type_x, 'y': _effective_processor_type_y, 'w': w_processor_type}
        if not _offsets:
            _prepared = _prepare_streams(OrderedDict(x=x_data, y=y_data, w=w_data), _processor_of,
                                         preprocessing, quantity=f"mode='{mode}'", rate=False,
                                         check=True,
                                         encoder_scales=_encoders_scale(base_params))
            x_data, y_data, w_data = _prepared['x'], _prepared['y'], _prepared['w']
        # Every mode but transfer entropy, which builds its histories itself, cuts
        # its rows from one plan of the streams it reads (neural_mi/data/plan.py).
        # Under shift_windows the rows move each epoch, and a call whose rows
        # move and mode='lag' leave the cutting to each training task. Every
        # other call cuts them once, here. A grid over a processor parameter or
        # over shift_windows runs one preparation per value (_run_preparation_grid),
        # each with its own data check.
        # Every stream is read by a processor, its own or X's, or arrives as
        # rows built already, and the two cannot share a call.
        _reads_w = _quantity_reads_w and not _offsets and w_data is not None
        _kinds = OrderedDict([('x', processor_type_x)] + ([('w', w_processor_type)] if _reads_w else [])
                             + ([('y', _effective_processor_type_y)] if y_data is not None else []))
        if not _offsets:
            refuse_mixed_streams([n for n, k in _kinds.items() if k is None],
                                 [n for n, k in _kinds.items() if k is not None])
        _windowed = processor_type_x is not None
        _shifts = bool(base_params.get('shift_windows')) and _windowed and not _offsets
        _streams = OrderedDict()
        if _windowed and not _offsets:
            _streams['x'] = resolve_stream(x_data, x_time, processor_type_x, processor_params_x)
            if _reads_w:
                _streams['w'] = resolve_stream(w_data, w_time, w_processor_type, w_processor_params)
            if y_data is not None:
                _streams['y'] = resolve_stream(
                    y_data, y_time, _effective_processor_type_y,
                    processor_params_y)
        if _offsets:
            # A quantity defined by time offsets builds its rows from the series of its streams, after the
            # call is resolved (modes.prepare_offsets).
            x_run_data, y_run_data = None, None
        else:
            if _quantity_reads_w and w_data is None:
                raise ValueError(f"`w_data` must be provided for "
                                 f"{f'mode={mode!r}' if _spec.quantity is _kind else _kind.label}.")
            if y_data is None:
                refuse(mode, 'without_y', 'A call without y_data')
            # One plan of every stream of the call (neural_mi/data/plan.py): the streams that a processor
            # windows, or the rows built already. A task keeps one of those rows in every phase when a
            # stride thins them and they shift.
            if _windowed:
                _plan = RowPlan(_streams, shift=_shifts)
            else:
                _given = OrderedDict([('x', Stream(x_data))] + ([('w', Stream(w_data))] if _reads_w else [])
                                     + ([('y', Stream(y_data))] if y_data is not None else []))
                _plan = RowPlan(_given, phases=int(base_params.get(PHASES_KEY) or 1),
                                row_geometry=row_geometry(base_params))
            _processors = {name: s.processor for name, s in _streams.items()}
            if _spec.windows_in_task:
                # The lag analysis shifts the raw streams itself, so its plan stays unbuilt. Each lag trains
                # on what the shift leaves, so the scan is counted at its largest lag from X's extent,
                # window and step.
                logger.info("Windowing inside each training task.")
                _lags = lag_range if lag_range is not None else analysis_kwargs.get('lag_range')
                _largest_lag = max((abs(float(v)) for v in _lags), default=0.0) if _lags is not None else 0.0
                _counted = _deferred_window_count(x_data, base_params, _largest_lag)
                if _counted is not None:
                    # The data check reads the rows' scale from the rows at offset 0, which the tasks
                    # move from. Filters that remove windows later (drop_empty_windows) are not in the
                    # prediction, so those rows bound it from above.
                    _at_zero = _plan.rows()['windows']
                    _n_counted, _unit = _counted
                    _n_counted = min(_n_counted, next(iter(_at_zero.values())).shape[0])
                    data_check._warn_small_sample(_n_counted, _unit, base_params=base_params, mode=mode,
                                                  rows=dict(_at_zero), processors=_processors,
                                                  sweep_grid=sweep_grid,
                                                  encoder_scales=_encoders_scale(base_params, _processors))
            else:
                # The rows at offset 0, built here for the count and the data check. Rows that do not shift
                # are kept, and every task reads them. Rows that shift stay unbuilt, and each task builds
                # them in its own process.
                _n_rows = kept_rows(len(_plan), base_params)
                if not _shifts and _plan.route != 'rows':
                    _plan = _plan.materialize()
                _rows_built = _plan.rows()
                if _plan.geometry() is not None:
                    record_rows(base_params, _plan.geometry())
                data_check._warn_small_sample(_n_rows, 'windows' if _windowed else 'samples', base_params, mode,
                                              rows=dict(_rows_built['windows']), processors=_processors,
                                              sweep_grid=sweep_grid,
                                              encoder_scales=_encoders_scale(base_params, _processors))
            x_run_data, y_run_data = _plan, None

        _warn_if_shift_windows_dead(base_params, mode, _shifts or (_offsets and int(_qparams.get('stride') or 1) > 1),
                                    user_set_keys=_pre_default_keys, offsets=_offsets)

        _to_bits = output_units == 'bits'
        n_workers = analysis_kwargs.get('n_workers', 1)
        grid = dict(sweep_grid or {})


        # The params recorded on the result: the resolved configuration, with every
        # grid key holding its grid.
        _record = {**run_params, 'base_params': {**base_params, **grid}}
        if quantity is not None or _offsets:
            # The quantity and the values of its parameters that the grid does not vary.
            _record.update(quantity=_kind.name, **{k: v for k, v in _qparams.items() if k not in grid})
        # The mode's own settings for its producer (its ctx), which its
        # declaration prepares from the call (analysis/modes.py, MODES). A mode
        # that builds its own rows from the series puts them in call.x_run,
        # call.y_run and call.w_run.
        call = SimpleNamespace(
            mode=mode, base_params=base_params, record=_record, analysis_kwargs=analysis_kwargs,
            x_run=x_run_data, y_run=y_run_data, w_run=None, x_data=x_data, y_data=y_data, w_data=w_data,
            x_time=x_time, y_time=y_time, w_time=w_time,
            processor_type_x=processor_type_x, processor_params_x=processor_params_x,
            processor_type_y=_effective_processor_type_y, processor_params_y=processor_params_y,
            w_processor_type=w_processor_type, w_processor_params=w_processor_params,
            processor_of=_processor_of, preprocessing=preprocessing,
            quantity=_kind, quantity_parameters=_qparams,
            streams=streams if streams is not None else OrderedDict(
                (name, data) for name, data in (('x', x_data), ('y', y_data), ('w', w_data)) if data is not None),
            processor_params={'x': processor_params_x, 'y': processor_params_y, 'w': w_processor_params},
            times={'x': x_time, 'y': y_time, 'w': w_time},
            lag_range=lag_range, tau_grid=tau_grid, corrupt_target=corrupt_target,
            corruption_method=corruption_method, n_noise_samples=n_noise_samples,
            threshold_ratio=threshold_ratio, curvature_t_threshold=curvature_t_threshold,
            min_gamma_points=min_gamma_points, confidence_level=confidence_level,
            history_window=history_window, prediction_horizon=prediction_horizon, stride=stride,
            bidirectional=bidirectional_te, channel_names_x=channel_names_x,
            channel_names_y=channel_names_y, user_set_keys=_pre_default_keys, sweep_grid=sweep_grid,
            rigorous=bool(analysis_kwargs.get('rigorous', False)))
        # The settings of the rigorous correction, resolved once for every analysis (modes.correction_of).
        ctx = {'rigorous': correction_of(call), 'quantity': quantity_of(call),
               **(prepare_offsets(call) if _offsets else {}),
               **(_spec.prepare(call) if _spec.prepare is not None else {})}
        x_run, y_run, w_run = call.x_run, call.y_run, call.w_run

        produced = produce(mode, x_run, y_run, w_run, base_params, grid, ctx=ctx,
                           to_bits=_to_bits, n_workers=n_workers)
        result = build_results(mode, _record, produced['rows'],
                               config_keys=produced['config_keys'],
                               axis_keys=produced['axis_keys'],
                               mean_cols=produced['mean_cols'], first_cols=produced['first_cols'],
                               details=produced['details'],
                               row_scalars=produced['row_scalars'],
                               view=view_of(mode, ctx['quantity'], ctx['rigorous'] is not None))
        if permutation_test:
            # run() refused a null the mode cannot give (_check_requests).
            trials = permutation_nulls(
                mode, x_run, y_run, w_run, base_params, grid, ctx=ctx, to_bits=_to_bits,
                n_permutations=n_permutations, n_workers=n_workers,
                permutation_shuffle=permutation_shuffle, permutation_min_shift=permutation_min_shift)
            attach_nulls(result, trials, produced['axis_keys'])
        return result
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = _prev_cudnn
        logger.setLevel(_prev_level)
        for h, lv in zip(logger.handlers, _prev_handler_levels):
            h.setLevel(lv)


# Named parameters of the engine, computed once at import. run() consults this
# (via `_named`) to route each lowered config key to the correct bucket. Defined
# here because it depends on _run_flat's signature.
_ENGINE_PARAMS = frozenset(
    n for n, p in _inspect.signature(_run_flat).parameters.items()
    if p.kind in (_inspect.Parameter.POSITIONAL_OR_KEYWORD,
                  _inspect.Parameter.KEYWORD_ONLY)
) - {'x_data', 'y_data'}


