# neural_mi/engine.py
"""The engine of a call: :func:`run`, the record of a call (:class:`Call`) that :func:`resolve_call` builds from its
arguments, the loop over the preparations of the data (:func:`_run_preparation_grid`) and the code that turns a
plan of rows into a result (:func:`_estimate`).
"""
import glob
import os
import time
import warnings
import numpy as np
import torch
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union
import random
from dataclasses import dataclass, replace

from .analysis.runner import one_call
from .analysis.task import _decoder_lambda
from .analysis.assemble import build_results
from .analysis.grid import grid_settings, split_grid, split_preparation
from collections import OrderedDict
from collections.abc import Mapping

from .data.rows import PHASES_KEY, kept_rows, record_rows, row_geometry
from neural_mi.data.offsets import validate_window
from neural_mi.analysis.lag import _shift_streams
from .results import Results
from .validation import (DataValidator, ParameterValidator, _PROCESSOR_KEYS, _check_custom_split,
                         _check_estimator_params, _check_grid, _check_requests, _normalise_grid, _stream_processors,
                         _warn_ineffective_settings)
from .data.check import check_settings as _check_settings
from .data.streams import prepare as _prepare_streams
from neural_mi.messages import call_verbosity, logger, user_stacklevel
from neural_mi.repeats import collect_repeats
from .models.embeddings import ENCODERS
from .models.factory import _encoders_scale, check_custom_critic, takes_width_list
from .models.io import MODEL_LABELS, announce_saving_several, resolve_model_path
from .data.processors import scaled_streams, stream_kind_of
from .defaults import PROCESSOR_PARAMS_SCHEMA, RIGOROUS_SETTINGS, default_of, setting
from .analysis.modes import MODES
from .config import (
    Model, Training, Split, Estimator, Output, Processing, Preprocessing,
    Rigorous, Precision, Lag, Transfer, Dimensionality, Conditional,
    Interaction, Pairwise, as_config, LABELS,
)
from neural_mi.analysis.assemble import merge_results
from neural_mi.analysis.modes import networks_of, produce, refuse, view_of
from neural_mi.analysis import estimate
from neural_mi.analysis.estimate import prepare_offsets
from neural_mi.analysis.estimate import offsets_of
from neural_mi.analysis.quantity import QUANTITIES, Quantity, QuantityKind, resolve_quantity
from neural_mi.analysis.permutation import attach_nulls, permutation_nulls
from neural_mi.data.grid import refuse_mixed_streams
from neural_mi.data.plan import (RowPlan, Stream, resolve_stream, resolve_streams, report_dropped, drop_note,
                                 warn_spikes_at_window_start)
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


def _n_pairs(call: 'Call') -> int:
    """The channel pairs of a pairwise call: the pairs it names, or every pair of its channels."""
    if call.mode_settings.get('pairs') is not None:
        return len(call.mode_settings['pairs'])
    n_x = _n_channels(call.x_stream().data)
    y_data = call.data('y')
    return n_x * _n_channels(y_data) if y_data is not None else n_x * (n_x - 1) // 2


def _announce_call(call: 'Call', networks: Tuple[int, bool]) -> None:
    """Messages about the cost of the whole call, given once per call. ``networks`` is the number of networks
    that the call trains and whether it is exact (modes.networks_of)."""
    configs, run_ids = split_grid(call.grid)
    n_configs = len(configs)
    count, exact = networks
    trained = f"{count} networks" if exact else f"at least {count} networks"
    if count > call.warn_networks_above:
        warnings.warn(
            f"This call trains {trained}, more than warn_networks_above={call.warn_networks_above}. The number "
            f"multiplies the configurations and repeats, the lags or pairs, the terms of the quantity, the rungs of "
            f"the gamma ladder and the runs of a permutation test. The call runs as asked. A larger "
            f"warn_networks_above leaves out this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    else:
        logger.info(f"This call trains {trained}.")
    if call.permutation is not None:
        n_permutations, min_permutations = call.permutation['n_permutations'], call.permutation['min_permutations']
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
    save_path = call.settings.get('save_best_model_path')
    if save_path and not one_network:
        announce_saving_several(save_path)
    if call.n_workers > 1 and call.permutation is None and one_network:
        warnings.warn(
            f"n_workers={call.n_workers} has no effect here. This call trains one network and "
            f"has nothing to run in parallel.",
            UserWarning, stacklevel=user_stacklevel(),
        )


def _run_preparation_grid(call: 'Call', prep_grid: dict, processors: dict) -> Results:
    """Run a grid that varies processor parameters, a setting that the preparation reads, a window of the quantity
    or the lag (:func:`_preparation_grid`).

    The data are prepared once per combination of these values, and each preparation runs the rest of the grid,
    so that every configuration computes what a separate call with its settings computes. Each part is a copy of
    the record with the values of the part. The parts merge into one result whose configurations follow the full
    grid. ``processors`` maps the slot of the settings of each stream's processor to that processor
    (validation._stream_processors).
    """
    full_grid = dict(call.grid)
    inner = {k: v for k, v in full_grid.items() if k not in prep_grid}
    lagged = (_lagged_streams(call, prep_grid['lag'], bool(call.mode_settings.get('equalize_n')))
              if 'lag' in prep_grid else {})
    parts = []
    for fixed in split_grid(prep_grid)[0]:
        settings = dict(call.settings)
        streams = OrderedDict(call.streams)
        # The values of the part are labels of each network of the part (models.io.with_model_labels). They name a
        # saved network and a network that fails to train.
        settings[MODEL_LABELS] = {**(settings.get(MODEL_LABELS) or {}), **fixed}
        if 'lag' in fixed:
            for name, data in lagged[fixed['lag']].items():
                streams[name] = replace(streams[name], data=data)
        # X's processor takes the values of the part that it reads. Y and W arrive with their settings resolved,
        # X's where they had none, so each adds the values of the part that its processor takes.
        settings['processor_params_x'] = {**(settings.get('processor_params_x') or {}),
                                          **_accepted(fixed, processors['processor_params_x'])}
        if 'x' in streams and streams['x'].processor is not None:
            streams['x'] = replace(streams['x'], params=settings['processor_params_x'])
        if 'processor_params_y' in processors and settings.get('processor_params_y') is not None:
            settings['processor_params_y'] = {**settings['processor_params_y'],
                                              **_accepted(fixed, processors['processor_params_y'])}
            if 'y' in streams and streams['y'].processor is not None:
                streams['y'] = replace(streams['y'], params=settings['processor_params_y'])
        if 'w_processor_params' in processors and 'w' in streams and streams['w'].processor is not None:
            streams['w'] = replace(streams['w'], params={**streams['w'].params,
                                                         **_accepted(fixed, processors['w_processor_params'])})
        # A setting the preparation reads is the part's own, as in a separate call.
        settings.update(split_preparation(fixed)[0])
        # A window of the quantity takes the part's value.
        parameters = dict(call.quantity_parameters)
        if call.quantity_named:
            parameters.update({k: v for k, v in fixed.items() if k in call.quantity.parameters})
        part = replace(call, settings=settings, streams=streams, grid=inner, grid_part=fixed,
                       quantity_parameters=parameters, mode_settings=dict(call.mode_settings),
                       rigorous=dict(call.rigorous) if call.rigorous is not None else None)
        parts.append((fixed, _run(part)))
    params = dict(parts[0][1].params)
    for key in ('processor_params_x', 'processor_params_y'):
        params[key] = call.settings.get(key)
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


def _rows_are_the_input(kind, parameters) -> bool:
    """Whether the rows that a quantity builds by offset are the rows that the call passed, in order: every
    offset is 0 and the stride is 1 (``instantaneous_mi``). Custom split indices then still address them."""
    first = {k: (v[0] if isinstance(v, list) else v) for k, v in parameters.items()}
    spec = offsets_of(kind, first)
    return int(first.get('stride') or 1) == 1 and all(offset == 0 for group in spec.values()
                                                      for _, offset in (group or []))


def _lagged_streams(call: 'Call', lags, equalize: bool) -> Dict[Any, Dict[str, Any]]:
    """The data of the streams of a call with X moved against the other streams by each lag
    (analysis.lag._shift_streams), by lag and name. With ``equalize`` every lag keeps the first items of each
    stream, as many as the lag with the fewest has."""
    named = OrderedDict((name, stream.data) for name, stream in call.streams.items())
    kind_x = call.settings.get('processor_type_x')
    kinds = {name: stream.processor or kind_x for name, stream in call.streams.items()}
    sample_rate = next((params.get('sample_rate') for params in (call.settings.get('processor_params_x'),
                                                                  call.settings.get('processor_params_y')) if params
                        and params.get('sample_rate') is not None), None)
    shifted = {lag: _shift_streams(named, kinds, lag, sample_rate=sample_rate) for lag in lags}
    if equalize:
        least = min(len(streams['x']) for streams in shifted.values())
        shifted = {lag: {name: data[:least] for name, data in streams.items()} for lag, streams in shifted.items()}
    return shifted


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
    for params in grid_settings(base_params, sweep_grid, _WIDTH_AND_DEPTH_SETTINGS):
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
    started = time.time()
    with call_verbosity(verbose), collect_repeats(), one_call():
        call = resolve_call(
            x_data, y_data, mode=mode, quantity=_quantity, processing=processing, preprocessing=preprocessing,
            model=model, training=training, split=split, estimator=estimator, output=output, sweep_grid=sweep_grid,
            configs={'rigorous': rigorous, 'precision': precision, 'lag': lag, 'transfer': transfer,
                     'dimensionality': dimensionality, 'conditional': conditional, 'interaction': interaction,
                     'pairwise': pairwise},
            n_workers=n_workers, warn_networks_above=warn_networks_above, seed=seed, verbose=verbose,
            show_progress=show_progress, device=device, permutation_test=permutation_test,
            n_permutations=n_permutations, permutation_shuffle=permutation_shuffle,
            permutation_min_shift=permutation_min_shift, min_permutations=min_permutations)
        result = _run(call)
    save_path = call.settings.get('save_best_model_path')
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


@dataclass
class Call:
    """The record of one call of :func:`run`: everything that the engine, the checks and the hooks of the modes
    read about the call.

    :func:`resolve_call` builds it from the arguments of ``run()``, with the settings that the caller gave.
    ``validation.ParameterValidator`` checks it, and ``apply_defaults`` then fills ``settings`` from the schema,
    ``mode_settings`` from the declaration of the mode and ``rigorous`` from ``RIGOROUS_SETTINGS``. A part of a
    preparation grid is a copy of the record with the values of the part (:func:`_run_preparation_grid`).
    """
    # The analysis (analysis/modes.py, MODES).
    mode: str
    # The kind of quantity that the call estimates and the values of its parameters. ``quantity_named`` says that
    # the call named the quantity, or that its mode took the windows of its quantity from its config.
    quantity: QuantityKind
    quantity_parameters: Dict[str, Any]
    quantity_named: bool
    # Every base setting (defaults.BASE_PARAMS_SCHEMA) and the keys that the caller gave in a config or in the
    # grid.
    settings: Dict[str, Any]
    set_by_caller: FrozenSet[str]
    # The settings of the mode (Mode.settings) without the number of workers and the settings of the correction.
    mode_settings: Dict[str, Any]
    # The settings of the rigorous correction when the call asks for it, or None.
    rigorous: Optional[Dict[str, Any]]
    # The permutation test: n_permutations, shuffle, min_shift and min_permutations, or None without a test.
    permutation: Optional[Dict[str, Any]]
    grid: Dict[str, list]
    # Each stream by name with every setting of its processor (data.plan.resolve_streams). Y and W read with X's
    # processor and settings when they have none of their own.
    streams: Dict[str, Stream]
    preprocessing: Optional[Preprocessing]
    # The channel names that label the result (config.LABELS).
    labels: Dict[str, Any]
    n_workers: int
    seed: int
    verbose: Optional[bool]
    show_progress: bool
    device: Optional[str]
    warn_networks_above: int
    # The values that a part of a preparation grid holds fixed, or None for the whole call.
    grid_part: Optional[Dict[str, Any]] = None

    def data(self, name: str):
        """The data of the stream ``name``, or None when the call has no such stream."""
        return self.streams[name].data if name in self.streams else None

    def x_stream(self) -> Stream:
        """The stream X: the stream named ``'x'``, or the first stream of a mapping without one."""
        return self.streams['x'] if 'x' in self.streams else next(iter(self.streams.values()))


def resolve_call(x_data, y_data, *, mode: str, quantity, processing, preprocessing, model, training, split,
                 estimator, output, sweep_grid, configs: Dict[str, Any], n_workers: int, warn_networks_above: int,
                 seed: Optional[int], verbose: Optional[bool], show_progress: bool, device: Optional[str],
                 permutation_test: bool, n_permutations: int, permutation_shuffle: str, permutation_min_shift: float,
                 min_permutations: int) -> Call:
    """The record of a call of :func:`run` (:class:`Call`), built from its arguments.

    Each config is read through ``settings()``. The fields of the shared configs are base settings, the channel
    names of ``Output`` label the result, and ``Processing`` says how each stream is read. Of the configs of the
    modes only the config of ``mode`` is read, and ``rigorous``, which asks for the rigorous correction in every
    other mode (``configs`` holds them by name). A quantity defined by time offsets takes its windows from the call
    or from the config of its mode. The checks that read the call as a whole run here: the grid, the requests that
    the analysis refuses, the estimator, the permutation test and custom split indices.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: '{mode}'. Expected one of: {', '.join(repr(m) for m in MODES)}.")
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
    estimator = Estimator(name=estimator) if isinstance(estimator, str) else as_config(estimator, Estimator)
    grid = _normalise_grid(sweep_grid)
    x_data, y_data, w_given, named_streams, request, mode, grid = _call_quantity(
        x_data, y_data, quantity, mode, grid, configs.get('rigorous'))
    _warn_ineffective_settings(mode, model, training, output, split, estimator)
    _check_estimator_params(estimator)
    if estimator is not None and not trains_network(estimator.name) and MODES[mode].reads_critic:
        raise ValueError(
            f"mode='{mode}' reads the embeddings of a trained critic, and estimator='{estimator.name}' "
            f"trains none. Use a critic estimator ('infonce' or 'smile') for this mode."
        )
    spec = MODES[mode]

    # The base settings that the caller gave, the labels of the result and how each stream is read.
    settings: Dict[str, Any] = {}
    for config in (model, training, split, estimator):
        if config is not None:
            settings.update(config.settings())
    labels: Dict[str, Any] = {}
    if output is not None:
        given = output.settings()
        labels = {name: given.pop(name) for name in LABELS if name in given}
        settings.update(given)
    if preprocessing is not None:
        # The data check's settings, which every task reads where it checks rows.
        settings.update(_check_settings(preprocessing))
    reading = processing.settings() if processing is not None else {}

    # The config of the mode. Rigorous(...) is the config of mode='rigorous' and the rigorous correction of every
    # other mode.
    correction = (as_config(configs['rigorous'], Rigorous)
                  if configs.get('rigorous') is not None and not spec.extrapolates else None)
    stray = [name for name, cfg in configs.items()
             if cfg is not None and name != mode and not (name == 'rigorous' and correction is not None)]
    if stray:
        warnings.warn(
            f"Mode config(s) {stray} were provided for a call with mode='{mode}' and are "
            f"ignored. Only the config of the active mode is used.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    mode_cfg = as_config(configs.get(mode), spec.config) if spec.config is not None else None
    given_mode = mode_cfg.settings() if mode_cfg is not None else {}
    w_data = given_mode.pop('w_data', None)
    if correction is not None:
        if given_mode.get('rigorous'):
            raise ValueError(
                f"The call asks for the rigorous correction twice, with rigorous=Rigorous(...) and with "
                f"{type(mode_cfg).__name__}(rigorous=True). Give its settings in one of the two."
            )
        given_mode.update(correction.settings(), rigorous=True)
    if request is None and spec.quantity is not None and spec.quantity.offsets is not None:
        # mode='transfer' estimates transfer entropy with the windows of its config or of the grid.
        request = _config_quantity(spec.quantity, mode_cfg, grid, mode)
    kind, parameters = resolve_quantity(request) if request is not None else (spec.quantity or QUANTITIES['mi'], {})
    corrected = spec.extrapolates or bool(given_mode.get('rigorous'))
    fit = {name: value for name, value in given_mode.items() if name in RIGOROUS_SETTINGS}
    own = {name: value for name, value in given_mode.items()
           if name in spec.settings and name not in RIGOROUS_SETTINGS and name != 'rigorous'}
    _check_grid(mode, grid, model, training, output, split, estimator,
                quantity_keys=tuple(kind.parameters) if request is not None else ())
    _check_requests(mode, model, output, grid, y_data is not None or kind.offsets is not None,
                    permutation_test, corrected, several_terms=len(kind.terms) > 1)
    if w_data is None:
        w_data = w_given

    # The terms of a difference quantity (conditional MI, transfer entropy, interaction information and the named
    # quantities built on them) are separate trainings. They train and evaluate on the same rows only because
    # every training draws its split, its evaluation rows and its shifts from generators seeded by the call's
    # seed, so a call without one gets one. It is drawn from NumPy's global state, so a session seeded globally
    # (np.random.seed) still reproduces its calls.
    if seed is None:
        seed = int(np.random.randint(2 ** 31))
        logger.info(f"No seed was given: using seed={seed}, recorded in Results.params['random_seed'].")
    if not isinstance(warn_networks_above, int) or isinstance(warn_networks_above, bool) or warn_networks_above < 1:
        raise ValueError(f"warn_networks_above must be an int of at least 1, got {warn_networks_above!r}.")
    for name, value in (('min_permutations', min_permutations), ('n_permutations', n_permutations)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    if permutation_shuffle not in ('circular', 'block'):
        raise ValueError(f"permutation_shuffle must be 'circular' or 'block', got {permutation_shuffle!r}.")
    if not 0.0 <= permutation_min_shift < 0.5:
        raise ValueError(
            f"permutation_min_shift must be at least 0 and below 0.5, got {permutation_min_shift!r}. A "
            f"circular shift is drawn between that share of the recording and one minus it."
        )

    # How each stream is read, resolved once with every setting of its processor (data.plan.resolve_streams). Y and
    # W read with X's processor and settings when they have none of their own. Y is resolved without data too,
    # because a producer that builds its Y from the channels of X reads it with the settings of the call.
    reads_w = 'w' in kind.streams_read()
    given = {'x': (x_data, reading.get('x_time'), reading.get('processor_type_x'), reading.get('processor_params_x')),
             'y': (y_data, reading.get('y_time'), reading.get('processor_type_y'), reading.get('processor_params_y')),
             'w': (w_data, reading.get('w_time'), reading.get('w_processor_type'), reading.get('w_processor_params'))}
    data_of = OrderedDict(named_streams) if named_streams is not None else OrderedDict(
        (name, entry[0]) for name, entry in given.items() if entry[0] is not None)
    if w_data is not None and 'w' not in data_of:
        data_of['w'] = w_data
    entries = OrderedDict((name, (data,) + given[name][1:] if name in given else (data, None, None, None))
                          for name, data in data_of.items())
    if 'y' not in entries:
        entries['y'] = given['y']
    if 'x' in entries:
        entries.move_to_end('x', last=False)
    resolved = resolve_streams(entries, inheriting=('y', 'w') if reads_w else ('y',),
                               where=lambda name: f"Processing({name}_params=...)")
    streams = OrderedDict((name, resolved[name]) for name in data_of)
    x_name = 'x' if 'x' in resolved else next(iter(resolved))
    processor_x, processor_y = resolved[x_name].processor, resolved['y'].processor
    params_x = resolved[x_name].params if processor_x is not None else None
    params_y = resolved['y'].params if processor_y is not None else None
    processor_w = resolved['w'].processor if 'w' in resolved else given['w'][2]
    if reads_w and w_data is not None and given['w'][2] is None and processor_w is not None:
        logger.info(
            f"mode='{mode}': w_data has no processor of its own, so X's processor "
            f"('{processor_x}') builds its rows on the same grid. Set Processing(w=...) to "
            f"process it differently."
        )
    if w_data is not None and not reads_w:
        warnings.warn(
            f"w_data was provided but {kind.label} does not use it. A quantity of several terms, such as "
            f"conditional MI, reads it.",
            UserWarning, stacklevel=user_stacklevel()
        )

    # The custom split indices address the rows that the caller passed (validation._check_custom_split).
    if settings.get('train_indices') is not None or settings.get('test_indices') is not None:
        _check_custom_split(mode, settings.get('train_indices'), settings.get('test_indices'),
                            processed=any(p is not None for p in (processor_x, processor_y, processor_w)),
                            rigorous=corrected, lag=own.get('lag'),
                            by_offsets=kind.offsets is not None and not _rows_are_the_input(kind, parameters))

    set_by_caller = frozenset(settings) | frozenset(reading) | frozenset(own) | frozenset(fit) | frozenset(grid or {})
    # The tasks read how X and Y are read, the clocks and the run's own settings from the settings.
    for key, value in (('x_time', reading.get('x_time')), ('y_time', reading.get('y_time')),
                       ('processor_type_x', processor_x), ('processor_params_x', params_x),
                       ('processor_type_y', processor_y), ('processor_params_y', params_y),
                       ('verbose', verbose), ('show_progress', show_progress), ('device', device),
                       ('random_seed', seed)):
        if value is not None:
            settings[key] = value
    # A directory becomes one file stem, named after the quantity that the call names, or else after its mode.
    save_path = resolve_model_path(settings.get('save_best_model_path'), request.name if request is not None else mode)
    if save_path:
        settings['save_best_model_path'] = save_path
    permutation = (dict(n_permutations=n_permutations, shuffle=permutation_shuffle,
                        min_shift=permutation_min_shift, min_permutations=min_permutations)
                   if permutation_test else None)
    return Call(mode=mode, quantity=kind, quantity_parameters=parameters, quantity_named=request is not None,
                settings=settings, set_by_caller=set_by_caller, mode_settings=own,
                rigorous=fit if corrected else None, permutation=permutation, grid=dict(grid or {}),
                streams=streams, preprocessing=preprocessing, labels=labels, n_workers=n_workers, seed=seed,
                verbose=verbose, show_progress=show_progress, device=device,
                warn_networks_above=warn_networks_above)


def _run(call: Call) -> Results:
    """The engine of one call: seed the call, announce what it costs, and run its preparations of the data.

    A grid over a key that changes the rows runs one preparation for each of its values
    (:func:`_run_preparation_grid`). Every other call is one preparation (:func:`_estimate`). Results do not
    depend on ``n_workers`` beyond float rounding: each task seeds random, NumPy and torch inside its worker from
    the call's seed, its repeat and its role (neural_mi/seeds.py), so which worker runs a task, and when, does not
    change what it draws.
    """
    previous_cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        random.seed(call.seed)
        np.random.seed(call.seed)
        torch.manual_seed(call.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(call.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if call.grid_part is None:
            processors = _stream_processors('w' in call.quantity.streams_read(), call.settings.get('processor_type_x'),
                                            call.settings.get('processor_type_y'),
                                            call.streams['w'].processor if 'w' in call.streams else None,
                                            call.data('w'))
            prep_grid = _preparation_grid(call.mode, call.grid, processors,
                                          quantity_keys=tuple(call.quantity.parameters) if call.quantity_named else ())
            counted = {**call.mode_settings, **(call.rigorous or {}), 'rigorous': call.rigorous is not None,
                       'bidirectional': call.quantity_parameters.get('bidirectional')}
            _announce_call(call, networks_of(call.mode, call.grid, {k: v for k, v in counted.items() if v is not None},
                                             n_pairs=_n_pairs(call),
                                             n_permutations=call.permutation['n_permutations'] if call.permutation
                                             else 0))
            if prep_grid:
                return _run_preparation_grid(call, prep_grid, processors)
        return _estimate(call)
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = previous_cudnn


def _estimate(call: Call) -> Results:
    """One preparation of the data of a call: check the record and fill its defaults, check the streams, build the
    plan of the rows, run the analysis and build the result."""
    validator = ParameterValidator(call)
    validator.validate()
    validator.apply_defaults()
    spec = MODES[call.mode]
    settings, grid = call.settings, dict(call.grid)
    kind, parameters = call.quantity, call.quantity_parameters
    offsets = kind.offsets is not None
    reads_w = 'w' in kind.streams_read()
    x_stream = call.x_stream()
    x_data, y_data, w_data = x_stream.data, call.data('y'), call.data('w')
    x_time = x_stream.time
    y_time = call.streams['y'].time if 'y' in call.streams else None
    w_time = call.streams['w'].time if 'w' in call.streams else None
    processor_type_x, processor_params_x = settings.get('processor_type_x'), settings.get('processor_params_x')
    processor_type_y, processor_params_y = settings.get('processor_type_y'), settings.get('processor_params_y')
    w_processor_type = call.streams['w'].processor if 'w' in call.streams else None
    w_processor_params = call.streams['w'].params if 'w' in call.streams and w_processor_type else None

    # The settings the mode sets itself where the caller left them unset (analysis/modes.py, MODES). A grid key
    # counts as set: each grid point is resolved where it is merged.
    if spec.overrides is not None:
        settings.update(spec.overrides(settings, call.set_by_caller, y_data is not None))
    # A depth beside a list of widths is not read by the network that takes the list.
    _warn_depths_beside_a_list(settings, grid, call.set_by_caller)
    # Announce what beta and the lambdas mean whenever the bottleneck terms are in play. Each configuration of a
    # grid that differs in them is announced.
    for params in grid_settings(settings, grid, _LOSS_SETTINGS):
        _announce_loss(params)

    DataValidator(x_data, y_data, processor_type_x, processor_type_y).validate()
    # Checked per side, since the two sides can name different encoders and are read through their own
    # processor. A sequential encoder on Y with a static Y is the same mistake as on X. Every encoder a grid names
    # is checked. A quantity defined by time offsets builds its rows from raw (T, n_channels) series. That is the
    # shape that it expects.
    sides = [('embedding_model', setting(params, 'embedding_model'), 'processor_type_x', x_data)
             for params in grid_settings(settings, grid, ('embedding_model',))]
    sides += [('embedding_model_y', params['embedding_model_y'], 'processor_type_y', y_data)
              for params in grid_settings(settings, grid, ('embedding_model_y',))
              if params.get('embedding_model_y') is not None]
    for name, encoder, processor_key, side_data in sides:
        side_time_dim = hasattr(side_data, 'ndim') and side_data.ndim == 3
        if (settings.get(processor_key) is None and getattr(ENCODERS.get(str(encoder).lower()), 'needs_time_axis', False)
                and not side_time_dim and not offsets):
            stream = processor_key[-1]
            raise ValueError(
                f"{name}='{encoder}' needs input with a time axis. "
                f"{stream.upper()} has no processor and so no time axis. Set "
                f"Processing({stream}=...) to a windowed processor ('continuous', "
                f"'spike' or 'categorical') or switch {name} to 'mlp' or 'linear'."
            )

    # How the encoders scale each stream (Model(input_scaling=...)), decided once here from the kind of rows each
    # stream gives, before the paths below clear the processor types of rows they build themselves
    # (data.processors.stream_scaling). Without y_data, Y is half of X's channels.
    scaling_kinds = {
        'x': stream_kind_of(processor_type_x, processor_params_x),
        'w': stream_kind_of(w_processor_type, w_processor_params),
        'y': (stream_kind_of(processor_type_y, processor_params_y) if y_data is not None
              else stream_kind_of(processor_type_x, processor_params_x))}
    settings['_scaled_streams'] = scaled_streams(settings, scaling_kinds)
    # The streams as Preprocessing(...) asks, before any rows are built from them, and the data check, which
    # changes nothing (neural_mi/preprocessing.py). A quantity defined by time offsets takes both on its series,
    # once its streams are on one grid (estimate.prepare_offsets).
    processor_of = {'x': processor_type_x, 'y': processor_type_y, 'w': w_processor_type}
    if not offsets:
        prepared = _prepare_streams(OrderedDict(x=x_data, y=y_data, w=w_data), processor_of, call.preprocessing,
                                    quantity=f"mode='{call.mode}'", rate=False, check=True,
                                    encoder_scales=_encoders_scale(settings))
        x_data, y_data, w_data = prepared['x'], prepared['y'], prepared['w']
    # Every mode cuts its rows from one plan of the streams it reads (neural_mi/data/plan.py). Under shift_windows
    # the rows move each epoch, and a call whose rows move and mode='lag' leave the cutting to each training task.
    # Every other call cuts them once, here. Every stream is read by a processor, its own or X's, or arrives as
    # rows built already, and the two cannot share a call.
    reads_w_rows = reads_w and not offsets and w_data is not None
    kinds = OrderedDict([('x', processor_type_x)] + ([('w', w_processor_type)] if reads_w_rows else [])
                        + ([('y', processor_type_y)] if y_data is not None else []))
    if not offsets:
        refuse_mixed_streams([n for n, k in kinds.items() if k is None], [n for n, k in kinds.items() if k is not None])
    windowed = processor_type_x is not None
    shifts = bool(settings.get('shift_windows')) and windowed and not offsets
    streams = OrderedDict()
    if windowed and not offsets:
        streams['x'] = resolve_stream(x_data, x_time, processor_type_x, processor_params_x)
        if reads_w_rows:
            streams['w'] = resolve_stream(w_data, w_time, w_processor_type, w_processor_params)
        if y_data is not None:
            streams['y'] = resolve_stream(y_data, y_time, processor_type_y, processor_params_y)
    plan = None
    if not offsets:
        if reads_w and w_data is None:
            raise ValueError(f"`w_data` must be provided for "
                             f"{f'mode={call.mode!r}' if spec.quantity is kind else kind.label}.")
        if y_data is None:
            refuse(call.mode, 'without_y', 'A call without y_data')
        # One plan of every stream of the call: the streams that a processor windows, or the rows built already.
        # A task keeps one of those rows in every phase when a stride thins them and they shift.
        if windowed:
            plan = RowPlan(streams, shift=shifts)
        else:
            given = OrderedDict([('x', Stream(x_data))] + ([('w', Stream(w_data))] if reads_w_rows else [])
                                + ([('y', Stream(y_data))] if y_data is not None else []))
            plan = RowPlan(given, phases=int(settings.get(PHASES_KEY) or 1), row_geometry=row_geometry(settings))
        processors = {name: s.processor for name, s in streams.items()}
        if spec.windows_in_task:
            # The lag analysis shifts the raw streams itself, so its plan stays unbuilt. Each lag trains on what
            # the shift leaves, so the scan is counted at its largest lag from X's extent, window and step.
            logger.info("Windowing inside each training task.")
            lags = call.mode_settings.get('lag_range')
            largest = max((abs(float(v)) for v in lags), default=0.0) if lags is not None else 0.0
            counted = estimate._deferred_window_count(x_data, settings, largest)
            if counted is not None:
                # The data check reads the rows' scale from the rows at offset 0, which the tasks move from.
                # Filters that remove windows later (drop_empty_windows) are not in the prediction, so those rows
                # bound it from above.
                at_zero = plan.rows()['windows']
                report_dropped(plan.rows(), setting(settings, 'warn_retained_window_fraction_below'))
                warn_spikes_at_window_start(plan)
                n_counted, unit = counted
                n_counted = min(n_counted, next(iter(at_zero.values())).shape[0])
                estimate._warn_small_sample(n_counted, unit, base_params=settings, mode=call.mode,
                                              rows=dict(at_zero), processors=processors, sweep_grid=grid,
                                              encoder_scales=_encoders_scale(settings, processors),
                                              dropped=drop_note(plan.rows()))
        else:
            # The rows at offset 0, built here for the count and the data check. Rows that do not shift are kept,
            # and every task reads them. Rows that shift stay unbuilt, and each task builds them in its own
            # process.
            n_rows = kept_rows(len(plan), settings)
            report_dropped(plan.rows(), setting(settings, 'warn_retained_window_fraction_below'))
            dropped = drop_note(plan.rows())
            warn_spikes_at_window_start(plan)
            if not shifts and plan.route != 'rows':
                plan = plan.materialize()
            built = plan.rows()
            if plan.geometry() is not None:
                record_rows(settings, plan.geometry())
            estimate._warn_small_sample(n_rows, 'windows' if windowed else 'samples', settings, call.mode,
                                          rows=dict(built['windows']), processors=processors, sweep_grid=grid,
                                          encoder_scales=_encoders_scale(settings, processors), dropped=dropped)
    estimate._warn_if_shift_windows_dead(settings, call.mode, shifts or (offsets and int(parameters.get('stride') or 1) > 1),
                                user_set_keys=call.set_by_caller, offsets=offsets)

    record = _params_of(call)
    # The settings of the producer (its ctx): the correction, the quantity, the rows by offset of a quantity
    # defined by time offsets (estimate.prepare_offsets) and the mode's own settings. The declaration of the mode
    # prepares its own settings from the record (analysis/modes.py, MODES).
    ctx = {'rigorous': call.rigorous, 'quantity': kind}
    if offsets:
        # A quantity of the mode itself is named by the mode, and another one by its function.
        where = f"mode='{call.mode}'" if spec.quantity is kind else f"{kind.name}()"
        plan, built_ctx = prepare_offsets(call, where)
        ctx.update(built_ctx)
    if spec.prepare is not None:
        ctx.update(spec.prepare(call))
    to_bits = settings['output_units'] == 'bits'
    produced = produce(call.mode, plan, None, None, settings, grid, ctx=ctx, to_bits=to_bits, n_workers=call.n_workers)
    result = build_results(call.mode, record, produced['rows'],
                           config_keys=produced['config_keys'],
                           axis_keys=produced['axis_keys'],
                           mean_cols=produced['mean_cols'], first_cols=produced['first_cols'],
                           details=produced['details'],
                           row_scalars=produced['row_scalars'],
                           view=view_of(call.mode, ctx['quantity'], call.rigorous is not None))
    if call.permutation is not None:
        # resolve_call refused a null the mode cannot give (_check_requests).
        trials = permutation_nulls(
            produce, call.mode, plan, None, None, settings, grid, ctx=ctx, to_bits=to_bits,
            n_permutations=call.permutation['n_permutations'], n_workers=call.n_workers,
            permutation_shuffle=call.permutation['shuffle'], permutation_min_shift=call.permutation['min_shift'])
        attach_nulls(result, trials, produced['axis_keys'])
    return result


def _as_list(value):
    """A range or an array of a setting as a list, as the record of a result keeps it."""
    return list(value) if isinstance(value, (range, np.ndarray)) else value


def _params_of(call: Call) -> Dict[str, Any]:
    """The params recorded on the result: the resolved record of the call, with every grid key holding its grid
    in ``base_params``. A call with the correction records ``rigorous`` and the settings of the fit. A call that
    names its quantity, or a quantity defined by time offsets, records the quantity and the values of its
    parameters that the grid does not vary."""
    settings = call.settings
    params = {'mode': call.mode,
              'processor_type_x': settings.get('processor_type_x'),
              'processor_params_x': settings.get('processor_params_x'),
              'processor_type_y': settings.get('processor_type_y'),
              'processor_params_y': settings.get('processor_params_y'),
              'base_params': {**settings, **call.grid},
              'sweep_grid': call.grid or None,
              'output_units': settings['output_units'],
              'estimator': settings['estimator_name'],
              'random_seed': call.seed,
              'n_workers': call.n_workers,
              **{name: _as_list(value) for name, value in call.mode_settings.items()}}
    if call.rigorous is not None:
        params.update({name: _as_list(value) for name, value in call.rigorous.items()}, rigorous=True)
    params.update(call.labels)
    if call.preprocessing is not None:
        params['preprocessing'] = _describe_preprocessing(call.preprocessing)
    if call.quantity_named or call.quantity.offsets is not None:
        params.update(quantity=call.quantity.name,
                      **{k: v for k, v in call.quantity_parameters.items() if k not in call.grid})
    return params


