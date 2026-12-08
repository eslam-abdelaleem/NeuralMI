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

from .analysis.task import _decoder_lambda
from .analysis.assemble import build_results
from collections import OrderedDict
from dataclasses import fields

from .data.rows import PHASES_KEY, RowGeometry, kept_rows, record_rows, row_geometry
from .data.arrays import float_tensor, with_window_axis
from .results import Results
from .validation import ParameterValidator, DataValidator
from .logger import call_verbosity, collect_repeats, logger, user_stacklevel
from .embeddings_io import model_file, resolve_model_path, announce_saving_several
from .defaults import (BASE_PARAMS_SCHEMA, CHECK_SETTINGS, PROCESSOR_PARAMS_SCHEMA, default_of, norm_layer_of,
                       scaled_streams, setting, stream_kind_of, stream_processing)
from .analysis.modes import MODES
import inspect as _inspect
from .config import (
    Model, Training, Split, Estimator, Output, Processing, Preprocessing,
    Rigorous, Precision, Lag, Transfer, Dimensionality, Conditional,
    Interaction, Pairwise, as_config,
)

# Settings the data check reads once per call, before any configuration or network: a nonparametric
# estimate keeps them, and a sweep_grid cannot vary them.
_CALL_LEVEL_CHECKS = (*CHECK_SETTINGS, 'small_sample')

# Each mode is declared once, in analysis/modes.py (MODES): its config, its
# producer, what it accepts and the settings it sets itself.

_PROCESSOR_KEYS = frozenset().union(*PROCESSOR_PARAMS_SCHEMA.values())


def _stream_processors(mode, processor_type_x, processor_type_y, w_processor_type, w_data) -> dict:
    """Each stream's parameter slot, mapped to the processor that reads it, Y's and W's as _run_flat
    resolved them."""
    streams = {'processor_params_x': processor_type_x, 'processor_params_y': processor_type_y}
    if MODES[mode].reads_w and w_data is not None:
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
                split: Optional[Split] = None, estimator: Optional[Estimator] = None) -> None:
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
    if spec.needs_grid and not sweep_grid:
        raise ValueError(f"'sweep_grid' required for mode='{mode}'.")
    if not sweep_grid:
        return
    if spec.one_network is not None:
        trains, instead = spec.one_network
        raise ValueError(
            f"mode='{mode}' {trains} and runs no sweep_grid. The grid {sorted(sweep_grid)} would "
            f"run once with the base configuration. {instead}"
        )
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
        if key == 'run_id' or key in _PROCESSOR_KEYS:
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
# utils.build_critic routes them to each side's model.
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
    from .utils import _EMBEDDING_CLASSES, MODEL_SETTINGS, _accepts_kwarg, _names
    from .models.critics import CRITICS, embeds_each_side
    from .models.embeddings import MLP
    critic = model.critic_type or _default_critic(mode)
    n_default = BASE_PARAMS_SCHEMA['n_layers']['default']

    def depth(hidden_dim, n_layers):
        # A list hidden_dim gives one layer per width, so an empty list gives none. Otherwise n_layers
        # gives the number.
        if isinstance(hidden_dim, list):
            return len(hidden_dim)
        return n_layers if n_layers is not None else n_default

    def encoder(custom, name):
        return custom if custom is not None else _EMBEDDING_CLASSES.get((name or 'mlp').lower())

    x_cls = encoder(model.custom_embedding_cls, model.embedding_model)
    if model.custom_embedding_cls_y is not None or model.embedding_model_y is not None:
        y_cls = encoder(model.custom_embedding_cls_y, model.embedding_model_y)
    else:
        y_cls = x_cls
    # Y takes X's width and depth where its own are unset, as utils.build_critic builds it.
    x_depth = depth(model.hidden_dim, model.n_layers)
    y_depth = depth(model.hidden_dim_y if model.hidden_dim_y is not None else model.hidden_dim,
                    model.n_layers_y if model.n_layers_y is not None else model.n_layers)
    sides = [(x_cls, x_depth), (y_cls, y_depth)] if embeds_each_side(critic) else []
    # The MLPs around the encoders. The concat critic's network is built at the depth of the call. The
    # hybrid critic's head and the head of a difference term's branched encoder
    # (neural_mi/models/embeddings.py, BranchedEmbedding) always have a hidden layer.
    if not embeds_each_side(critic):
        head_depth = x_depth
    elif getattr(CRITICS.get(critic), 'has_mlp_head', False) or MODES[mode].terms is not None:
        head_depth = 1
    else:
        head_depth = None

    def reads(cls, name, n_layers):
        if cls is None:          # an unknown embedding_model, which the build refuses
            return True
        if cls in _EMBEDDING_CLASSES.values():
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
        where = [f"'{key}'" for key, cls in _EMBEDDING_CLASSES.items() if name in cls.settings]
        text = f"embedding_model {', '.join(where)}" if where else ""
        if name in MLP.head_settings:
            text += (" and to the MLP heads of critic_type='hybrid' or 'concat' and of a difference "
                     "quantity")
        if linear and name in (MLP.head_settings if head_depth == 0 else MLP.settings):
            text += f"; an MLP without a hidden layer ({linear}) is one linear layer and reads only bias"
        if name == 'dropout' and any(cls in _EMBEDDING_CLASSES.values() and cls is not MLP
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
    from .estimators import NONPARAMETRIC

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
    if estimator is not None and estimator.name in NONPARAMETRIC:
        # Nothing is trained: every Model, Training and Split setting goes unread.
        unread = sorted(f.name for cfg in (model, training, split) if cfg is not None
                        for f in fields(cfg) if set_away(cfg, f.name) and f.name not in _CALL_LEVEL_CHECKS)
        if unread:
            groups.append((unread, f"{', '.join(unread)} (estimator='{estimator.name}' trains no network "
                                   f"and estimates on every row)"))
        return groups

    model_set = {f.name for f in fields(model) if set_away(model, f.name)} if model is not None else set()
    if model is not None and model.custom_critic is not None:
        from .utils import CRITIC_SETTINGS, critic_recipe_takes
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
                    has_y: bool, permutation_test: bool, rigorous: bool) -> None:
    """Refuse, before any work, what the call asks of a mode or critic that cannot give it: a permutation
    null, returned embeddings, or the embeddings of a critic that has none (analysis/modes.py, MODES)."""
    from .models.critics import embeds_each_side
    spec = MODES[mode]
    if permutation_test:
        if spec.permutation is not None:
            raise ValueError(
                f"permutation_test=True is not supported for mode='{mode}'. {spec.permutation} "
                f"Permutation testing is available for "
                f"{', '.join(repr(m) for m, s in MODES.items() if s.permutation is None)}."
            )
        if rigorous:
            raise ValueError(
                "permutation_test=True is not supported with rigorous=True or with "
                "mode='rigorous'. The extrapolation reports its own error estimate. Test "
                "the plain estimate (rigorous=False) against its null."
            )
        if not has_y:
            raise ValueError(
                f"permutation_test=True needs y_data for mode='{mode}'. The null moves X against Y. "
                f"Without Y every pair is two channels of X, which move together and leave no null "
                f"to compute."
            )
    flags = [k for k in ('return_embeddings', 'track_embeddings', 'return_rotated_embeddings',
                         'return_rotation_matrices') if output is not None and getattr(output, k)]
    if flags and spec.embeddings is not None:
        raise ValueError(
            f"Output({flags[0]}=...) is not available for mode='{mode}': {spec.embeddings}. "
            f"Use mode='estimate' or mode='sweep' on the pair whose embeddings you want."
        )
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
    from .estimators import ESTIMATORS, NONPARAMETRIC
    if estimator is None or not estimator.params:
        return
    name = estimator.name or BASE_PARAMS_SCHEMA['estimator_name']['default']
    bound = ESTIMATORS.get(name) or NONPARAMETRIC.get(name)
    if bound is None:
        return  # an unknown name is refused with the other settings
    takes = [p for p in _inspect.signature(bound).parameters if p not in ('scores', 'x', 'y', 'seed')]
    unknown = sorted(set(estimator.params) - set(takes))
    if unknown:
        allowed = ', '.join(repr(p) for p in takes) or 'no parameters'
        raise ValueError(
            f"Estimator(params=...) names {unknown}. The '{name}' estimator takes {allowed}."
        )


def _check_custom_split(mode: str, train_indices, test_indices, processed: bool,
                        analysis_kwargs: dict) -> None:
    """Refuse custom split indices wherever they would index the wrong rows.

    The indices address the rows the network trains on. They mean what the
    caller intends only when those rows are the ones the caller passed.
    """
    if (train_indices is None) != (test_indices is None):
        raise ValueError(
            "Split(train_indices=...) and Split(test_indices=...) are used together. "
            "Pass both or neither."
        )
    reason = MODES[mode].rows_differ
    if reason is None and analysis_kwargs.get('rigorous'):
        reason = 'trains on chunks of the data with rigorous=True'
    if reason is None and analysis_kwargs.get('lag'):
        reason = 'shifts one half of the data in time by lag'
    if reason is None and processed:
        reason = 'windows the data first and trains on the windows it builds'
    if reason is not None:
        raise ValueError(
            f"Split(train_indices=..., test_indices=...) indexes the rows the network "
            f"trains on. mode='{mode}' {reason}. The indices would then address rows other "
            f"than the ones you passed. Pass the prepared rows as the data or split with "
            f"Split(mode=...) and Split(train_fraction=...)."
        )


def _preparation_grid(mode: str, sweep_grid: Optional[dict], streams: dict) -> dict:
    """The keys of `sweep_grid` that need one preparation of the data each: the processor parameters,
    and the settings that the preparation itself reads (defaults.PREPARATION_SETTINGS).

    Raises when the grid varies a processor parameter that no stream's
    processor reads.
    """
    from .analysis.assemble import split_preparation
    if MODES[mode].one_network is not None or not sweep_grid:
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
    return {k: v for k, v in sweep_grid.items() if k in keys}


def _trains_one_network(mode: str, n_configs: int, n_repeats: int) -> bool:
    spec = MODES[mode]
    return spec.one_network is not None or (spec.one_network_per_repeat and n_configs * n_repeats == 1)


def _announce_call(mode: str, sweep_grid: Optional[dict], permutation_test: bool,
                   n_permutations: int, analysis_kwargs: dict, has_y: bool = True,
                   save_path: Optional[str] = None, min_permutations: int = 100) -> None:
    """Messages about the cost of the whole call, given once per call."""
    from .analysis.assemble import split_grid
    configs, run_ids = split_grid(sweep_grid)
    n_configs = len(configs)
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
    if save_path and not _trains_one_network(mode, n_configs, len(run_ids)):
        announce_saving_several(save_path)
    n_workers = analysis_kwargs.get('n_workers') or 1
    if (n_workers > 1 and not permutation_test
            and _trains_one_network(mode, n_configs, len(run_ids))):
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
    from .analysis.assemble import merge_results, split_grid, split_preparation
    args = dict(call_args)
    analysis_kwargs = args.pop('analysis_kwargs')
    full_grid = dict(args['sweep_grid'])
    inner = {k: v for k, v in full_grid.items() if k not in prep_grid} or None
    parts = []
    for fixed in split_grid(prep_grid)[0]:
        part = dict(args, sweep_grid=inner, _grid_part=fixed)
        if args.get('save_best_model_path'):
            part['save_best_model_path'] = model_file(
                {'save_best_model_path': args['save_best_model_path'], '_model_labels': fixed})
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
            part['base_params'] = {**(args.get('base_params') or {}), **prepared}
        parts.append((fixed, _run_flat(**part, **analysis_kwargs)))
    params = dict(parts[0][1].params)
    for key in ('processor_params_x', 'processor_params_y'):
        params[key] = args.get(key)
    params['base_params'] = {**params.get('base_params', {}), **prep_grid}
    return merge_results(parts, full_grid, params)


def _accepted(values: dict, processor: Optional[str]) -> dict:
    accepted = PROCESSOR_PARAMS_SCHEMA.get(processor, ())
    return {k: v for k, v in values.items() if k in accepted}


def _grid_settings(base_params: dict, sweep_grid: Optional[dict], names) -> List[dict]:
    """The params of every configuration of `sweep_grid` that differs in the settings ``names``:
    `base_params` with the grid's values of those settings in place. A check or a message made once per
    call reads its settings through this, so that it judges every configuration of a grid rather than the
    base configuration alone."""
    from .analysis.assemble import split_grid
    varied = {k: v for k, v in (sweep_grid or {}).items() if k in names}
    return [{**base_params, **combo} for combo in split_grid(varied)[0]]


def _listed(values) -> str:
    """The distinct values, in order, as a phrase: '64', '16 and 64', '16, 32 and 64'."""
    distinct = list(dict.fromkeys(str(v) for v in values))
    return distinct[0] if len(distinct) == 1 else f"{', '.join(distinct[:-1])} and {distinct[-1]}"


# The settings that say which network takes a list of widths and which depth stands beside the list.
_WIDTH_AND_DEPTH_SETTINGS = ('hidden_dim', 'n_layers', 'hidden_dim_y', 'n_layers_y', 'hidden_dim_head',
                             'n_layers_head', 'critic_type', 'embedding_model', 'embedding_model_y')


def _warn_depths_beside_a_list(base_params: dict, sweep_grid: Optional[dict], set_by_caller: set) -> None:
    """Warn about each depth that the caller set beside a list of widths, in every configuration of a grid.

    A network that takes a list of widths has one hidden layer for each width, so it does not read its
    depth. A call can name three such pairs: ``hidden_dim`` with ``n_layers``, the widths of Y with
    ``n_layers_y`` and ``hidden_dim_head`` with ``n_layers_head``. Each network is judged as
    utils.build_critic builds it. The encoder of Y takes the widths of X where ``hidden_dim_y`` is unset
    and the depth of X where ``n_layers_y`` is unset. The head exists for ``critic_type='hybrid'`` only.
    A depth that equals the number of widths agrees with the list and is not named. A custom critic and a
    custom encoder read the two settings as they like, and an encoder that takes one width refuses a list
    when it is built, so none of them is judged. Each warning says how to ask for that many layers of
    one width.
    """
    from .utils import _LIST_ENCODERS
    from .models.critics import embeds_each_side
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
        takes_x = custom_x is None and model_x in _LIST_ENCODERS
        takes_y = custom_y is None and str(params.get('embedding_model_y') or model_x).lower() in _LIST_ENCODERS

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
    seed: Optional[int] = None,
    verbose: Optional[bool] = None,
    show_progress: bool = True,
    device: Optional[str] = None,
    permutation_test: bool = False,
    n_permutations: int = 10,
    permutation_shuffle: str = 'circular',
    permutation_min_shift: float = 0.1,
    min_permutations: int = 100,
    _rows: Optional[RowGeometry] = None,
    _row_phases: Optional[int] = None,
    _stream_kinds: Optional[Dict[str, Optional[str]]] = None,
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
        ``run_id`` repeats each one. Every mode except ``'estimate'`` and
        ``'precision'`` accepts it.
    rigorous, precision, lag, transfer, dimensionality, conditional, interaction, pairwise : mode config or dict, optional
        Mode-specific parameters; only the one matching ``mode`` is used. E.g.
        ``rigorous=Rigorous(confidence_level=0.68)``,
        ``precision=Precision(tau_grid=[...])``,
        ``transfer=Transfer(history_window=10)`` (or ``Transfer(history_window=10, w_data=w)`` for conditional TE),
        ``conditional=Conditional(w_data=w)``,
        ``interaction=Interaction(w_data=w)``,
        ``pairwise=Pairwise(pairs=[(0, 1), (0, 2)])``.
    n_workers : int, default=1
        Worker processes for parallelisable modes.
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
        from .utils import check_custom_critic
        check_custom_critic(model.custom_critic)
    training = as_config(training, Training)
    split = as_config(split, Split)
    output = as_config(output, Output)
    processing = as_config(processing, Processing)
    preprocessing = as_config(preprocessing, Preprocessing)
    if preprocessing is not None:
        from .preprocessing import resolve as _resolve_preprocessing
        _resolve_preprocessing(preprocessing)       # a name or transform it cannot use raises here
    if isinstance(estimator, str):
        estimator = Estimator(name=estimator)
    else:
        estimator = as_config(estimator, Estimator)
    sweep_grid = _normalise_grid(sweep_grid)
    _warn_ineffective_settings(mode, model, training, output, split, estimator)
    _check_estimator_params(estimator)
    _check_grid(mode, sweep_grid, model, training, output, split, estimator)
    from .estimators import NONPARAMETRIC
    if estimator is not None and estimator.name in NONPARAMETRIC and MODES[mode].reads_critic:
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
        _route_base(model.to_base_params())
    if training is not None:
        _route_base(training.to_base_params())
    if split is not None:
        _route_base(split.to_base_params())
    if output is not None:
        _route_base(output.to_base_params())
        flat.update(output.to_labels())
    if estimator is not None:
        if estimator.name is not None:
            flat['estimator'] = estimator.name
        if estimator.params is not None:
            flat['estimator_params'] = estimator.params
    if processing is not None:
        _route_analysis(processing.to_kwargs())
    if preprocessing is not None:
        # The data check's settings, which every task reads where it checks rows.
        from .preprocessing import check_settings as _check_settings
        _route_base(_check_settings(preprocessing))

    # Mode-specific config: only the one matching `mode` is consulted.
    _provided = {'rigorous': rigorous, 'precision': precision, 'lag': lag,
                 'transfer': transfer, 'dimensionality': dimensionality,
                 'conditional': conditional, 'interaction': interaction,
                 'pairwise': pairwise}
    _stray = [name for name, cfg in _provided.items() if cfg is not None and name != mode]
    if _stray:
        warnings.warn(
            f"Mode config(s) {_stray} were provided for a call with mode='{mode}' and are "
            f"ignored. Only the config of the active mode is used.",
            UserWarning, stacklevel=user_stacklevel(),
        )
    _spec = MODES[mode]
    mode_cfg = as_config(_provided[mode], _spec.config) if _spec.config is not None else None
    if mode_cfg is not None:
        if _spec.reads_w:
            flat.update(mode_cfg.to_w_kwargs())
        _route_analysis(mode_cfg.to_analysis_kwargs())
    _check_requests(mode, model, output, sweep_grid, y_data is not None, permutation_test,
                    bool(getattr(mode_cfg, 'rigorous', None)))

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
    flat['device'] = device
    flat['permutation_test'] = permutation_test
    flat['n_permutations'] = n_permutations
    flat['permutation_shuffle'] = permutation_shuffle
    flat['permutation_min_shift'] = permutation_min_shift
    flat['min_permutations'] = min_permutations
    flat['preprocessing'] = preprocessing
    # Private: the geometry of rows a named quantity built in time order
    # (neural_mi/data/rows.py). Arrays passed in already built carry none.
    flat['_rows'] = _rows
    # Private: rows built at every step of their series so that they can shift,
    # of which each task keeps one in every _row_phases (data/rows.py).
    flat['_row_phases'] = _row_phases
    # Private: the kind of each stream of rows a named quantity built, which
    # decides how its encoder scales it (defaults.stream_scaling).
    flat['_stream_kinds'] = _stream_kinds
    analysis_kwargs['n_workers'] = n_workers

    if base_params:
        flat['base_params'] = base_params

    save_path = resolve_model_path(flat.get('save_best_model_path'), mode)
    if save_path:
        flat['save_best_model_path'] = save_path
    started = time.time()
    with call_verbosity(verbose), collect_repeats():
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
    _rows: Optional[RowGeometry] = None,
    _row_phases: Optional[int] = None,
    _stream_kinds: Optional[Dict[str, Optional[str]]] = None,
    **analysis_kwargs
) -> Results:
    """Flat-kwarg engine behind :func:`run`; see that function's docstring for
    the public API and parameter semantics.

    ``_grid_part`` marks a call that runs one preparation of a larger grid
    (see :func:`_run_preparation_grid`); it skips the checks and messages
    that belong to the whole call. ``_rows`` is the geometry of rows the caller
    built in time order itself (the named quantities, :mod:`neural_mi.data.rows`),
    and ``_row_phases`` says those rows hold every step of their series, of
    which each task keeps one in every ``_row_phases`` so that they can shift.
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
    _w_reads_x = _spec.reads_w and w_data is not None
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
    from .data.handler import reset_retention_warnings as _reset_retention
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
            _streams = _stream_processors(mode, processor_type_x, processor_type_y,
                                          w_processor_type, w_data)
            _prep_grid = _preparation_grid(mode, sweep_grid, _streams)
            _announce_call(mode, sweep_grid, permutation_test, n_permutations,
                           analysis_kwargs, has_y=y_data is not None,
                           save_path=save_best_model_path, min_permutations=min_permutations)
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
                                analysis_kwargs=analysis_kwargs)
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
        if w_data is not None and not _spec.reads_w:
            warnings.warn(
                f"w_data was provided but mode='{mode}' does not use it. Only "
                f"{', '.join(repr(m) for m, s in MODES.items() if s.reads_w)} use it.",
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
        # Rows the caller built in time order carry their geometry from here on.
        record_rows(base_params, _rows)
        if _row_phases and int(_row_phases) > 1:
            base_params[PHASES_KEY] = int(_row_phases)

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
        # pre-windowed (N, C, W) sequential data, not a StaticDataset -- this
        # matches the same auto-detection ParameterSweep uses
        # to allow 'gru'/'lstm' on pre-processed data without re-running a
        # processor.
        _has_time_dim = hasattr(x_data, 'ndim') and x_data.ndim == 3
        # mode='transfer' builds its own (N, C, history_window) arrays from
        # raw 2-D (T, n_channels) input internally, by offset
        # (analysis/transfer.py's te_spec) -- raw 2-D input there is
        # the intended, documented shape, not a mistake this check should
        # catch. Everywhere else (mode='estimate'/'conditional'/'interaction'/
        # etc.), the caller is expected to have already windowed the data
        # themselves before it reaches this validation.
        _mode_builds_own_windows = _spec.builds_own_rows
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
            if (_side_proc is None and str(_emb).lower() in ('gru', 'lstm')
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
            from .preprocessing import describe as _describe_preprocessing
            run_params['preprocessing'] = _describe_preprocessing(preprocessing)

    
        def _to_tensor(arr):
            """An array as a float32 tensor, 2-D input with its trailing window axis of 1."""
            return with_window_axis(float_tensor(arr))

        # Y and W were resolved at the top: each reads with X's processor and
        # settings when it has none of its own.
        _effective_processor_type_y = processor_type_y
        # How the encoders scale each stream (Model(input_scaling=...)), decided
        # once here from the kind of rows each stream gives, before the paths
        # below clear the processor types of rows they build themselves
        # (defaults.stream_scaling). Without y_data, Y is half of X's channels.
        _scaling_kinds = _stream_kinds or {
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
        # (neural_mi/preprocessing.py). Transfer entropy takes both in its
        # branch below, once its streams are on one grid, as the named
        # quantities do on theirs (quantities._by_offsets). Rows a named
        # quantity built (_rows) were checked there as series.
        _processor_of = {'x': processor_type_x, 'y': _effective_processor_type_y, 'w': w_processor_type}
        if not _spec.builds_own_rows:
            from .preprocessing import prepare as _prepare_streams
            _prepared = _prepare_streams(OrderedDict(x=x_data, y=y_data, w=w_data), _processor_of,
                                         preprocessing, quantity=f"mode='{mode}'", rate=False,
                                         check=_rows is None,
                                         encoder_scales=_encoders_scale(base_params))
            x_data, y_data, w_data = _prepared['x'], _prepared['y'], _prepared['w']
        # Every mode but transfer entropy, which builds its histories itself, cuts
        # its rows from one plan of the streams it reads (neural_mi/data/plan.py).
        # Under shift_windows the rows move each epoch, and a call whose rows
        # move and mode='lag' leave the cutting to each training task. Every
        # other call cuts them once, here. A grid over a processor parameter or
        # over shift_windows runs one preparation per value (_run_preparation_grid),
        # each with its own data check.
        from .data.plan import RowPlan, Stream, refuse_mixed_streams, resolve_stream, rows_line_up
        # Every stream is read by a processor, its own or X's, or arrives as
        # rows built already, and the two cannot share a call.
        _reads_w = _spec.reads_w and not _spec.builds_own_rows and w_data is not None
        _kinds = OrderedDict([('x', processor_type_x)] + ([('w', w_processor_type)] if _reads_w else [])
                             + ([('y', _effective_processor_type_y)] if y_data is not None else []))
        if not _spec.builds_own_rows:
            refuse_mixed_streams([n for n, k in _kinds.items() if k is None],
                                 [n for n, k in _kinds.items() if k is not None])
        _windowed = processor_type_x is not None
        _shifts = bool(base_params.get('shift_windows')) and _windowed and not _spec.builds_own_rows
        _streams = OrderedDict()
        if _windowed and not _spec.builds_own_rows:
            _streams['x'] = resolve_stream(x_data, x_time, processor_type_x, processor_params_x)
            if _reads_w:
                _streams['w'] = resolve_stream(w_data, w_time, w_processor_type, w_processor_params)
            if y_data is not None:
                _streams['y'] = resolve_stream(
                    y_data, y_time, _effective_processor_type_y,
                    processor_params_y)
        if _spec.builds_own_rows:
            # Transfer entropy builds its histories from rows of a (T, C) series;
            # the transfer branch below puts the streams on one grid itself.
            x_run_data, y_run_data = x_data, y_data
        elif _spec.reads_w:
            if w_data is None:
                raise ValueError(f"`w_data` must be provided for mode='{mode}'.")
            if y_data is None:
                raise ValueError(f"y_data must be provided for mode '{mode}'.")
            _plan = (RowPlan(_streams, shift=_shifts) if _windowed else
                     RowPlan(OrderedDict(x=Stream(x_data), w=Stream(w_data), y=Stream(y_data))))
            _n_rows = len(_plan)
            if not _shifts:
                _plan = _plan.materialize() if _plan.route != 'rows' else _plan
            _rows_built = _plan.rows()
            if _rows_built['retention'] is not None:
                base_params['_window_retention'] = _rows_built['retention'][2]
                base_params['_n_windows_built'] = _rows_built['retention'][0]
                base_params['_n_windows_retained'] = _rows_built['retention'][1]
            if _plan.geometry() is not None:
                record_rows(base_params, _plan.geometry())
            _warn_small_sample(_n_rows, 'windows' if _windowed else 'samples', base_params, mode,
                               rows=dict(_rows_built['windows']),
                               processors={name: s.processor for name, s in _streams.items()},
                               sweep_grid=sweep_grid)
            x_run_data, y_run_data = _plan, None
        elif _spec.windows_in_task or _shifts:
            logger.info("Windowing inside each training task.")
            x_run_data, y_run_data = x_data, y_data
            # The windows are built later, in each task. X's extent, window
            # and step give their count now. Each lag trains on what the
            # shift leaves, so a lag scan is counted at its largest lag.
            _lags = lag_range if lag_range is not None else analysis_kwargs.get('lag_range')
            _largest_lag = max((abs(float(v)) for v in _lags), default=0.0) if _lags is not None else 0.0
            _counted = _deferred_window_count(x_data, base_params, _largest_lag)
            if _counted is not None:
                # The data check reads the rows' scale from the rows at
                # offset 0, which the tasks move from. They are built here
                # for the check alone and let go after it.
                _at_zero = RowPlan(_streams, shift=_shifts).rows()['windows'] if _streams else None
                _n_counted, _unit = _counted
                if _at_zero is not None:
                    # Filters that remove windows later (drop_empty_windows) are not in the
                    # prediction, so the rows built at offset 0 bound it from above.
                    _n_counted = min(_n_counted, next(iter(_at_zero.values())).shape[0])
                _warn_small_sample(_n_counted, _unit, base_params=base_params, mode=mode,
                                   rows=None if _at_zero is None else dict(_at_zero),
                                   processors={name: s.processor for name, s in _streams.items()},
                                   sweep_grid=sweep_grid)
                del _at_zero
        elif processor_type_x is None and processor_type_y is None:
            # Fast path: data is already pre-processed. Convert to tensors inline and skip
            # the full create_dataset / PairedDataset allocation.
            x_run_data = _to_tensor(x_data)
            y_run_data = _to_tensor(y_data) if y_data is not None else None
            if y_run_data is not None:
                rows_line_up({'x': x_run_data.shape[0], 'y': y_run_data.shape[0]})
            base_params['processor_type_x'] = None
            base_params['processor_type_y'] = None
            if base_params.get('processor_params_x') is None:
                base_params['processor_params_x'] = {}
            if base_params.get('processor_params_y') is None:
                base_params['processor_params_y'] = {}
            base_params['processor_params_x']['preprocessed'] = True
            base_params['processor_params_y']['preprocessed'] = True
            _warn_small_sample(kept_rows(x_run_data.shape[0], base_params), 'samples', base_params, mode,
                               rows={'x': x_run_data, 'y': y_run_data}, sweep_grid=sweep_grid)
            if _spec.needs_y and y_run_data is None:
                raise ValueError(f"y_data must be provided for mode '{mode}'.")
        else:
            # The pair's rows, cut once, here, from one plan of the streams.
            _plan = RowPlan(_streams)
            _rows_built = _plan.rows()
            if not _spec.needs_y:
                # A mode that does not need Y can operate on x_data alone
                x_run_data = _rows_built['windows']['x']
                y_run_data = _rows_built['windows'].get('y') if y_data is not None else None
            else:
                if y_data is None: raise ValueError(f"y_data must be provided for mode '{mode}'.")
                x_run_data = _rows_built['windows']['x']
                y_run_data = _rows_built['windows']['y']
            base_params['processor_type_x'] = None
            base_params['processor_type_y'] = None
            if base_params.get('processor_params_x') is None: base_params['processor_params_x'] = {}
            if base_params.get('processor_params_y') is None: base_params['processor_params_y'] = {}
            base_params['processor_params_x']['preprocessed'] = True
            base_params['processor_params_y']['preprocessed'] = True
            # The rows' geometry, while the plan still knows it (data/rows.py).
            record_rows(base_params, _plan.geometry())
            # Retention is reported per task (see analysis/task.py), since it
            # varies between tasks and one run-level scalar would misdescribe
            # every row but one on a sweep. When windowing happens here the
            # tasks receive already-windowed tensors and never see the plan, so
            # the value goes down through base_params for them to report.
            if _rows_built['retention'] is not None:
                base_params['_n_windows_built'], base_params['_n_windows_retained'], \
                    base_params['_window_retention'] = _rows_built['retention']
            _warn_small_sample(len(_plan), 'windows', base_params, mode,
                               rows={'x': x_run_data, 'y': y_run_data},
                               processors={'x': processor_type_x, 'y': _effective_processor_type_y},
                               sweep_grid=sweep_grid)

        _warn_if_shift_windows_dead(base_params, mode, _shifts or (_spec.builds_own_rows and stride > 1),
                                    user_set_keys=_pre_default_keys, offsets=_spec.builds_own_rows)

        _to_bits = output_units == 'bits'
        n_workers = analysis_kwargs.get('n_workers', 1)
        grid = dict(sweep_grid or {})


        # The params recorded on the result: the resolved configuration, with every
        # grid key holding its grid.
        _record = {**run_params, 'base_params': {**base_params, **grid}}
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
            processor_of=_processor_of, preprocessing=preprocessing, rows=_rows,
            lag_range=lag_range, tau_grid=tau_grid, corrupt_target=corrupt_target,
            corruption_method=corruption_method, n_noise_samples=n_noise_samples,
            threshold_ratio=threshold_ratio, curvature_t_threshold=curvature_t_threshold,
            min_gamma_points=min_gamma_points, confidence_level=confidence_level,
            history_window=history_window, prediction_horizon=prediction_horizon, stride=stride,
            bidirectional=bidirectional_te, channel_names_x=channel_names_x,
            channel_names_y=channel_names_y, user_set_keys=_pre_default_keys, sweep_grid=sweep_grid,
            rigorous=bool(analysis_kwargs.get('rigorous', False)))
        ctx = _spec.prepare(call) if _spec.prepare is not None else {}
        x_run, y_run, w_run = call.x_run, call.y_run, call.w_run

        from .analysis.modes import produce
        from .analysis.permutation import permutation_nulls, attach_nulls
        produced = produce(mode, x_run, y_run, w_run, base_params, grid, ctx=ctx,
                           to_bits=_to_bits, n_workers=n_workers)
        result = build_results(mode, _record, produced['rows'],
                               config_keys=produced['config_keys'],
                               axis_keys=produced['axis_keys'],
                               mean_cols=produced['mean_cols'], first_cols=produced['first_cols'],
                               details=produced['details'],
                               row_scalars=produced['row_scalars'])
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




def _deferred_window_count(x_data, base_params: dict, largest_lag: float = 0.0):
    """``(count, unit)`` of the rows X yields once the tasks have windowed it,
    or None when X's shape does not say.

    A spike population is counted from its time span, a regular stream from its
    length, both in the stream's own units (seconds with a clock or a
    ``sample_rate``, samples otherwise). ``largest_lag`` is taken off the extent,
    since a lag shortens the stretch where X and Y overlap.
    """
    from .analysis.permutation import _spike_population_extent
    from .data.shift_windowing import resolve_step_size, seconds_to_samples, safe_n_windows
    wp = base_params.get('processor_params_x') or {}
    window = wp.get('window_size')
    if isinstance(x_data, list):
        if window is None:
            return None
        t_start, t_end = _spike_population_extent(x_data, base_params, 'x')
        step = resolve_step_size(window, wp.get('step_size'))
        # A plan that shifts leaves one step at its end (neural_mi/data/plan.py).
        span = t_end - t_start - largest_lag - (step if base_params.get('shift_windows') else 0.0)
        return max(0, int((span - window) // step) + 1), 'windows'
    if getattr(x_data, 'ndim', None) is None:
        return None
    if window is None:
        return max(0, x_data.shape[0] - int(round(largest_lag))), 'samples'
    if getattr(x_data, 'ndim', None) != 2:
        return None
    period = 1.0 / wp['sample_rate'] if wp.get('sample_rate') else 1.0
    step = seconds_to_samples(resolve_step_size(window, wp.get('step_size')), period)
    n_rows = x_data.shape[0] - int(round(largest_lag / period))
    return safe_n_windows(max(n_rows, 0), seconds_to_samples(window, period), step,
                          step - 1 if base_params.get('shift_windows') else 0), 'windows'


def _held_out_count(n_rows: int, base_params: dict) -> int:
    """The held-out rows of ``n_rows``: the caller's own test indices when given, otherwise what
    ``train_fraction`` leaves (``trainer.held_out_rows``, the count the split itself takes)."""
    from .training.trainer import held_out_rows
    test_indices = base_params.get('test_indices')
    if test_indices is not None:
        return len(test_indices)
    return held_out_rows(n_rows, setting(base_params, 'train_fraction'))


def _encoders_scale(base_params: dict, processors: Optional[dict] = None) -> Dict[str, bool]:
    """Whether the encoders this call builds scale the input from each stream: as run() decided for the
    stream, or else as the kind of its processor in ``processors`` gives, when the setting reaches the
    encoders (utils.encoders_scale)."""
    from .utils import encoders_scale
    reaches = encoders_scale(setting(base_params, 'input_scaling'), base_params.get('custom_critic'))
    decided = base_params.get('_scaled_streams') or scaled_streams(
        base_params, {name: stream_kind_of(kind, base_params.get(f'processor_params_{name}'))
                      for name, kind in (processors or {}).items()})
    return {name: reaches and mode is not None for name, mode in decided.items()}


def _report_rows(n_samples: int, unit: str, base_params: dict, rows: Optional[dict],
                 processors: Optional[dict], sweep_grid: Optional[dict] = None) -> None:
    """The part of the data check that needs the rows: how many reach the estimator, how many are held out,
    and their scale. The held-out rows are counted for every configuration of `sweep_grid`. Rows a spike
    processor built far from unit scale warn when the encoders leave them as they are; a continuous
    stream's scale was checked before its rows were built (neural_mi/preprocessing.py). A categorical
    processor's rows are one-hot or probabilities, with no unit to remove."""
    from .estimators import NONPARAMETRIC
    from .training.trainer import too_few_held_out
    scale_band, sample_rows = setting(base_params, 'scale_band'), setting(base_params, 'sample_rows')
    trained = [p for p in _grid_settings(base_params, sweep_grid, ('estimator_name', 'train_fraction',
                                                                   'batch_size'))
               if p.get('estimator_name') not in NONPARAMETRIC]
    counts = sorted({_held_out_count(n_samples, p) for p in trained})
    if not trained:
        held = "a nonparametric estimate holds none out"
    elif len(counts) == 1:
        held = f"{counts[0]} of them held out"
    else:
        held = f"{counts[0]} to {counts[-1]} of them held out, as train_fraction varies"
    short = sorted((_held_out_count(n_samples, p), setting(p, 'batch_size')) for p in trained
                   if too_few_held_out(_held_out_count(n_samples, p), setting(p, 'batch_size')))
    if short:
        # Not a warning: the curve warnings name the count when it matters.
        n_held_out, batch = short[0]
        held += (f", fewer than one training batch (batch_size={batch})"
                 + (" in some configurations of the grid" if len(short) < len(trained) else "")
                 + f", so the held-out curve's noise is large and its ceiling of log({n_held_out}) low")
    scales = []
    for name, data in (rows or {}).items():
        if not (torch.is_tensor(data) or isinstance(data, np.ndarray)) or len(data) == 0:
            continue
        # The first rows tell the scale; reading every row would copy a large dataset.
        sample = data[:sample_rows]
        scale = float(np.std(sample.detach().cpu().numpy() if torch.is_tensor(sample) else sample))
        scales.append(f"{name} {scale:.3g}")
        kind = (processors or {}).get(name)
        if (kind == 'spike' and not 1.0 / scale_band <= scale <= scale_band
                and not _encoders_scale(base_params, processors).get(name, False)):
            side = base_params.get(f'processor_params_{name}') or {}
            if side.get('bin_size') is not None:
                held_in = ("They hold spike counts per bin, divided by the bin width when normalize_bins is "
                           "set, which makes them rates. normalize_bins=False keeps the counts.")
            else:
                held_in = "They hold spike times within each window, in the stream's time unit."
            warnings.warn(
                f"The rows {name}'s spike processor builds have a typical scale of {scale:.3g}, more than "
                f"a factor of Preprocessing(scale_band={scale_band:g}) from unit scale, where the networks start. "
                f"{held_in} Model(input_scaling='auto'), the default, divides them by one number for the whole "
                f"stream. That removes the unit and keeps the neurons' relative scales.",
                UserWarning, stacklevel=user_stacklevel(),
            )
    logger.info(f"Data check: {n_samples} {unit} reach the estimator, {held}"
                + (f"; their scale is {', '.join(scales)}" if scales else "") + ".")


def _warn_small_sample(n_samples: int, unit: str, base_params: dict,
                       mode: str = 'estimate', rows: Optional[dict] = None,
                       processors: Optional[dict] = None, sweep_grid: Optional[dict] = None) -> None:
    """The warning for a small dataset, whether the caller passed arrays or the
    library windowed the data (``unit`` is 'samples' or 'windows'): too few rows
    in all. The rows' part of the data check (:func:`_report_rows`) is reported
    here, where their count is known. It says when fewer rows are held out than
    one training batch, which is not a warning of its own: it costs the curve
    only where the curve then cannot be read, and every warning about the curve
    names the count (:func:`neural_mi.training.epochs.warn_about_curve`). The
    advice reads the settings of every configuration of `sweep_grid`."""
    _report_rows(n_samples, unit, base_params, rows, processors, sweep_grid)
    small_sample = setting(base_params, 'small_sample')
    if not 0 < n_samples < small_sample:
        return
    configs = _grid_settings(base_params, sweep_grid, ('dropout', 'norm_layer', 'hidden_dim', 'embedding_dim',
                                                       'optimizer', 'optimizer_params'))
    tips = []
    if any(setting(p, 'dropout') == 0.0 for p in configs):
        tips.append("a dropout above 0")
    if any(norm_layer_of(p) is None for p in configs):
        tips.append("norm_layer='layer'")
    hidden = _listed(setting(p, 'hidden_dim') for p in configs)
    embed = _listed(setting(p, 'embedding_dim') for p in configs)
    tips.append(f"a smaller hidden_dim (now {hidden}) and embedding_dim (now {embed})")
    if any(not (setting(p, 'optimizer_params') or {}).get('weight_decay') for p in configs):
        tips.append("optimizer='adamw' with a weight_decay in optimizer_params")
    warnings.warn(
        f"Only {n_samples} {unit} reach the estimator, which is fewer than Training(small_sample="
        f"{small_sample}). "
        f"The samples an estimate needs grow "
        f"roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent "
        f"dimensions that carry the shared information and I is the information itself. "
        f"Neither is known before estimating. A few latent dimensions that carry several bits need "
        f"few samples. Many dimensions or little information need far more. "
        f"mode='rigorous' tests whether the estimate still moves with the sample size. At "
        f"this size regularisation also helps: {'; '.join(tips)}.",
        UserWarning, stacklevel=user_stacklevel(),
    )


def _warn_if_shift_windows_dead(base_params: dict, mode: str, shifts: bool,
                                user_set_keys: Optional[set] = None, offsets: bool = False) -> None:
    """Warn when an explicit shift_windows=True cannot take effect on this call.

    Rows a processor cuts from raw streams move in every mode but transfer
    entropy, and rows built by offset move when a stride above one thins them.
    ``shifts`` says whether this call's rows move. Only an explicit setting
    warns (a key in `user_set_keys`, the keys present before defaults were
    applied); the schema default stays silent.
    """
    if user_set_keys is not None and 'shift_windows' not in user_set_keys:
        return
    if base_params.get('shift_windows') is not True or shifts or base_params.get(PHASES_KEY):
        return
    if row_geometry(base_params) is not None or offsets:
        # Rows built by offset at every step of their series (stride=1).
        warnings.warn(
            "shift_windows=True has no effect here: the rows start one step apart, so a shift "
            "would only relabel them. The rows of a quantity built by time offsets shift when a "
            "stride above one thins them. Set Training(shift_windows=False) to silence this warning.",
            UserWarning, stacklevel=user_stacklevel(),
        )
        return
    warnings.warn(
        f"shift_windows=True has no effect for mode='{mode}' here: no processor windows the streams, so "
        "there are no windows to move. "
        f"Set Training(shift_windows=False) to silence this warning.",
        UserWarning, stacklevel=user_stacklevel(),
    )
