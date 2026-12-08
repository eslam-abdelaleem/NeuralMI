# neural_mi/analysis/task.py
"""
Contains the core, parallelizable training task function.
"""
import gc as _gc
import threading
import warnings
import weakref
import torch
import numpy as np
from typing import Dict, Any

from neural_mi.devices import get_device
from neural_mi.training.optim import build_optimizer_and_scheduler
from neural_mi.training.spectrum import compute_cross_covariance_rotation
from neural_mi.models.factory import ARCHITECTURE_KEYS, build_critic
from neural_mi.estimators import ESTIMATORS, NONPARAMETRIC, NONPARAMETRIC_CONDITIONAL
from neural_mi.training.trainer import Trainer
from neural_mi.messages import logger, user_stacklevel
from neural_mi.models.io import _EMBEDDING_BATCH, save_network
from neural_mi.data.handler import create_dataset
from neural_mi.data.rows import IDENTITY_KEY, record_rows, row_geometry, row_identity
from neural_mi.defaults import CURVE_SETTINGS, default_of, setting, side_scaling
from neural_mi.seeds import network_seed, repeat_seed

# ---------------------------------------------------------------------------
# Module-level dataset cache
# ---------------------------------------------------------------------------
# Keyed by (x_data_ptr, y_data_ptr, frozenset_of_construction_params).
# Only *static* (PairedDataset) instances are cached because temporal datasets
# move their windows in place during training (window shifting) and cannot be
# shared safely across sequential tasks.
#
# In sequential sweeps where data and processor params are constant across
# tasks, this means create_dataset() is called once and every subsequent task
# reuses the pre-built object, eliminating N-1 redundant tensor copies.
#
# In multiprocessing (spawn) mode each worker starts with an empty cache; the
# first task in a worker populates it and later tasks in the same worker
# benefit automatically.
#
# The key is built from data_ptr()/id(), which identifies an *allocation*, not
# a specific object: if a source array is freed and a new one happens to be
# allocated at the same address, the key can collide. Each entry also stores a
# weakref to the original x_data/y_data so a hit can verify true object
# identity before being trusted; a mismatch (or a dead weakref) is treated as
# a miss and the dataset is rebuilt.
_DATASET_CACHE_LOCK = threading.Lock()
_DATASET_CACHE: dict = {}       # {cache_key -> (PairedDataset, x_weakref, y_weakref)}
_DATASET_CACHE_MAXSIZE = 4      # LRU eviction when this is exceeded


def _safe_weakref(obj):
    """Return a weakref to obj, or None if obj is None or not weakly referenceable."""
    if obj is None:
        return None
    try:
        return weakref.ref(obj)
    except TypeError:
        return None

# Keys that fully determine dataset construction (anything else is a model/
# training hyperparameter and does NOT affect the dataset).
_DATASET_CONSTRUCTION_KEYS = frozenset([
    'processor_type_x', 'processor_type_y',
    'processor_params_x', 'processor_params_y',
    'dataset_device',
])


def _make_hashable(v):
    """Recursively convert dicts/lists to hashable tuples."""
    if isinstance(v, dict):
        return tuple(sorted((k, _make_hashable(w)) for k, w in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_make_hashable(i) for i in v)
    return v


def _dataset_cache_key(x_data, y_data, params: dict):
    """Build a cache key from data identity + construction params."""
    dp_x = x_data.data_ptr() if isinstance(x_data, torch.Tensor) else id(x_data)
    if y_data is None:
        dp_y = None
    elif isinstance(y_data, torch.Tensor):
        dp_y = y_data.data_ptr()
    else:
        dp_y = id(y_data)
    construction = tuple(sorted(
        (k, _make_hashable(params.get(k))) for k in _DATASET_CONSTRUCTION_KEYS
    ))
    return (dp_x, dp_y, construction)


# Saved with a network: every setting build_critic reads (models.factory.ARCHITECTURE_KEYS),
# which extract_embeddings rebuilds it from, and the decoder's settings.
_BUILD_PARAMS_KEYS = [*ARCHITECTURE_KEYS,
                      'use_decoder', 'decoder_lambda', 'decoder_lambda_x', 'decoder_lambda_y',
                      'decoder_output_activation_x', 'decoder_output_activation_y']


def _decoder_lambda(params: Dict[str, Any], axis: str) -> float:
    """Resolve the reconstruction weight for one axis.

    The per-axis keys carry an explicit ``None`` once defaults have been
    applied, so a plain ``dict.get`` fallback would return that ``None``
    instead of the shared ``decoder_lambda``. Both levels are therefore
    checked for ``None`` by hand.
    """
    value = params.get(f'decoder_lambda_{axis}')
    if value is None:
        value = params.get('decoder_lambda')
    return default_of('decoder_lambda') if value is None else float(value)


def _reported(params: Dict[str, Any]) -> Dict[str, Any]:
    """The task's settings as its result carries them, without the objects and private keys."""
    return {k: v for k, v in params.items()
            if k not in ('custom_critic', 'custom_embedding_cls', '_role', '_keep_trained')}


def _seeds(params: Dict[str, Any]):
    """The seed of the task's network and the seed of its repeat."""
    seed, run_id = setting(params, 'random_seed'), params.get('run_id', 0)
    return network_seed(seed, run_id, params.get('_role', '')), repeat_seed(seed, run_id)


def _nonparametric(dataset, params: Dict[str, Any]) -> Dict[str, Any]:
    """A nonparametric estimate (``estimator_name='ksg'``) on every row of the dataset, in nats.

    No network is trained, so there is no split, epoch or held-out value. The
    joint term of a difference, whose X is the pair (rest, conditioning set),
    estimates the conditioning set's own MI with Y plus the conditional MI of
    the rest given it (Frenzel and Pompe). Its conditioning term estimates that
    same MI on the same rows, so the difference of the two is the conditional
    estimate itself.
    """
    as_array = lambda t: t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    x, y = dataset.x_data, as_array(dataset.y_data)
    settings = dict(params.get('estimator_params') or {}, seed=_seeds(params)[0])
    name = params['estimator_name']
    if isinstance(x, tuple):
        rest, z = (as_array(part) for part in x)
        value = NONPARAMETRIC[name](z, y, **settings) + NONPARAMETRIC_CONDITIONAL[name](rest, y, z, **settings)
    else:
        value = NONPARAMETRIC[name](as_array(x), y, **settings)
    return {'train_mi': value, 'eval_size': len(y), 'train_eval_size': len(y)}


# The settings that read the critic's embedding of each side.
_READ_EMBEDDINGS = ('use_decoder', 'return_embeddings', 'track_embeddings', 'track_spectral_history')


def run_training_task(args: tuple) -> Dict[str, Any]:
    """A top-level function that can be pickled for multiprocessing."""
    import random as _random
    x_data, y_data, params, run_id = args

    # The task's seeds come from the call's seed, its repeat and its role
    # (neural_mi/seeds.py), so which worker runs it, and when, and where it sits
    # in a grid change nothing. The run_id of the task tuple only labels it.
    task_seed, shift_seed = _seeds(params)
    if task_seed is not None:
        _random.seed(task_seed)
        np.random.seed(task_seed)
        torch.manual_seed(task_seed)
        logger.debug(f"Task {run_id} seeded with {task_seed}.")

    # ------------------------------------------------------------------
    # Resolve dataset_device: 'auto' → use the compute device; anything
    # else is forwarded verbatim ('cpu', 'cuda', 'mps', …).
    # ------------------------------------------------------------------
    _compute_device = get_device(params.get('device'))
    _raw_dd = setting(params, 'dataset_device')
    _data_device: str = str(_compute_device) if _raw_dd == 'auto' else (_raw_dd or 'cpu')

    # ------------------------------------------------------------------
    # Dataset construction, with module-level cache for static datasets.
    # ------------------------------------------------------------------
    from neural_mi.data.plan import PAIR, RowPlan, TermRows
    from neural_mi.data.shift_windowing import try_build_row_phase_dataset
    _plan = None
    dataset = None
    if isinstance(x_data, TermRows):
        # A term of a quantity: its streams selected from the quantity's one
        # plan, whose rows every term shares (neural_mi/data/plan.py).
        _plan = x_data.plan
        dataset = x_data.dataset(data_device=_data_device)
    else:
        # Rows built by offset at every step, kept one in every stride: at
        # phase 0, with the shifter that moves the phase each epoch under
        # shift_windows.
        dataset = try_build_row_phase_dataset(x_data, y_data, params, data_device=_data_device)
        if dataset is None and params.get('processor_type_x') is not None:
            # Raw streams, windowed here: the pair's plan.
            _plan = RowPlan.of_pair(x_data, y_data, params)
            dataset = _plan.build(PAIR, data_device=_data_device)
    if dataset is not None:
        _cache_key = None  # never cached: a shifter rewrites its data every
        # epoch, and the cleanup step near the end of this function reads
        # _cache_key back out of _DATASET_CACHE to decide whether `dataset` is
        # safe to `del` -- None always misses, so it's always deleted.
    else:
        _cache_key = _dataset_cache_key(x_data, y_data,
                                        {**params, 'dataset_device': _data_device})
        with _DATASET_CACHE_LOCK:
            _cache_entry = _DATASET_CACHE.get(_cache_key)
        if _cache_entry is not None:
            _cached_dataset, _x_ref, _y_ref = _cache_entry
            _x_is_live = _x_ref is None or _x_ref() is x_data
            _y_is_live = _y_ref is None or _y_ref() is y_data
            if _x_is_live and _y_is_live:
                dataset = _cached_dataset
            else:
                logger.debug("Dataset cache key collision (stale data_ptr/id), rebuilding.")

        if dataset is None:
            dataset = create_dataset(x_data, y_data, data_device=_data_device)
            with _DATASET_CACHE_LOCK:
                if len(_DATASET_CACHE) >= _DATASET_CACHE_MAXSIZE:
                    # Evict the oldest entry (dict preserves insertion order).
                    _DATASET_CACHE.pop(next(iter(_DATASET_CACHE)))
                _DATASET_CACHE[_cache_key] = (dataset, _safe_weakref(x_data), _safe_weakref(y_data))
            logger.debug("Dataset cached (key=%s).", str(_cache_key)[:80])
        else:
            logger.debug("Dataset cache hit, reusing pre-built dataset.")

    # A dataset this task windowed itself records its rows' geometry here, as
    # run.py records it for a dataset windowed there (neural_mi/data/rows.py).
    if _plan is not None and _plan.geometry() is not None:
        record_rows(params, _plan.geometry())
    # Which rows this task reads, for the terms of a difference to be checked
    # against each other once they are all trained (sweep.combine_terms).
    _rows = row_identity(dataset, params)

    # Models that natively support 4-D input (N, C, H, W):
    #   'cnn2d', Conv2d + AdaptiveAvgPool2d; spatial structure preserved.
    #   'mlp', flattens C*H*W into a feature vector; spatial structure ignored.
    # Models that require 3-D input (N, C, W):
    #   'cnn', raises ValueError for 4-D (ambiguous channel/spatial axes).
    #   sequence models (gru, lstm, tcn, transformer), emit UserWarning; their
    #                   forward() methods expect 3-D and will fail at the first batch
    #                   if the user proceeds.  Use 'cnn2d' or 'mlp' instead.
    _4D_NATIVE = {'cnn2d', 'mlp', 'pretrained_backbone'}

    if isinstance(dataset.x_data, tuple):
        # Compound "X-role" data (BranchedEmbedding's two-tensor input,
        # the joint term of a difference) -- dims become a matching
        # 2-tuple instead of a single int. The hasattr(..., 'shape') guard
        # below is False for a tuple, so without this branch the whole
        # dim-computation block would be silently skipped and
        # BranchedEmbedding would never receive the dims it needs.
        _a, _c = dataset.x_data
        params['n_channels_x'] = (_a.shape[1], _c.shape[1])
        params['input_dim_x'] = (_a.shape[1] * _a.shape[2], _c.shape[1] * _c.shape[2])
    elif dataset.x_data is not None and hasattr(dataset.x_data, 'shape'):
        _x = dataset.x_data
        params['n_channels_x'] = _x.shape[1]
        if _x.ndim == 4:
            params['input_dim_x'] = _x.shape[1] * _x.shape[2] * _x.shape[3]
            params['input_height_x'] = _x.shape[2]
            params['input_width_x'] = _x.shape[3]
            _emb = setting(params, 'embedding_model')
            if _emb == 'cnn':
                raise ValueError(
                    f"embedding_model='cnn' (CNN1D) does not support 4-D input "
                    f"(shape {tuple(_x.shape)}). "
                    "Use embedding_model='cnn2d' to preserve spatial structure "
                    "or embedding_model='mlp' to process flattened C×H×W features."
                )
            elif _emb not in _4D_NATIVE:
                warnings.warn(
                    f"embedding_model='{_emb}' received 4-D input "
                    f"(shape {tuple(_x.shape)}). "
                    "Spatial dimensions H×W are not preserved by this model. "
                    "Consider embedding_model='cnn2d' for spatially-structured data.",
                    UserWarning,
                    stacklevel=user_stacklevel(),
                )
        else:
            params['input_dim_x'] = _x.shape[1] * _x.shape[2]

    if dataset.y_data is not None and hasattr(dataset.y_data, 'shape'):
        _y = dataset.y_data
        params['n_channels_y'] = _y.shape[1]
        if _y.ndim == 4:
            params['input_dim_y'] = _y.shape[1] * _y.shape[2] * _y.shape[3]
            params['input_height_y'] = _y.shape[2]
            params['input_width_y'] = _y.shape[3]
        else:
            params['input_dim_y'] = _y.shape[1] * _y.shape[2]

    if params.get('estimator_name') in NONPARAMETRIC:
        return {**_reported(params), **_nonparametric(dataset, params), IDENTITY_KEY: _rows}

    # Which inputs the encoders scale (Model(input_scaling=...)): each part of X
    # and Y as the stream behind it decides, recorded with the network so that
    # it rebuilds the same way (defaults.side_scaling).
    _x_streams, _y_stream = ((x_data.roles.x, x_data.roles.y) if isinstance(x_data, TermRows)
                             else params.get('_term_streams') or (PAIR.x, PAIR.y))
    params['input_scaling_x'], params['input_scaling_y'] = side_scaling(params, _x_streams, _y_stream)
    # A custom critic is the caller's recipe, built here under this task's seed
    # like every other critic (build_critic).
    critic = build_critic(setting(params, 'critic_type'), params, params.get('custom_embedding_cls'))
    # Decoders, returned and tracked embeddings and the spectrum of the
    # embeddings read the critic's embedding of each side. A critic without one
    # (the concat critic, or a custom critic without a get_training_embeddings
    # of its own) cannot serve them, which is said before it trains.
    from neural_mi.models.critics import embeds_each_side
    if not embeds_each_side(critic):
        _wanted = [f"{name}={setting(params, name)!r}" for name in _READ_EMBEDDINGS if setting(params, name)]
        if _wanted:
            raise ValueError(
                f"{' and '.join(_wanted)} {'needs' if len(_wanted) == 1 else 'need'} the critic's embedding "
                f"of each side, and this critic gives none. critic_type='concat' scores the pair without "
                f"embedding either side, and a custom_critic gives embeddings only when it defines "
                f"get_training_embeddings(x, y) returning (z_x, z_y). Use critic_type='separable' or 'hybrid'."
            )

    # Build decoders if use_decoder is enabled
    decoder_x = None
    decoder_y = None
    if setting(params, 'use_decoder'):
        from neural_mi.models.critics import side_embedding_sizes
        from neural_mi.models.decoders import PairDecoder, build_decoder
        from neural_mi.training.trainer import _to_device

        # A decoder rebuilds each side from the critic's embedding of it, at the
        # size the critic gives, read on two rows.
        _probe = torch.arange(min(2, len(dataset)))
        _on = next(critic.parameters()).device
        _size_x, _size_y = side_embedding_sizes(critic, _to_device(dataset.x_dataset[_probe, ...], _on),
                                                _to_device(dataset.y_dataset[_probe, ...], _on))

        for _key in ('hidden_dim', 'hidden_dim_y'):
            if isinstance(params.get(_key), list):
                raise ValueError(
                    f"use_decoder=True needs one hidden width, because a decoder takes one width, "
                    f"and {_key} is the list {params[_key]}. Pass an int."
                )

        # Each decoder follows the encoder of its side. Y takes X's setting where its own is unset, as the
        # encoders do (models/factory.py, build_critic).
        _y_model = params.get('embedding_model_y')
        _x_custom = params.get('custom_embedding_cls')
        _y_custom = params.get('custom_embedding_cls_y') or (None if _y_model else _x_custom)
        _side = {
            'x': (setting(params, 'embedding_model'), _x_custom, setting(params, 'hidden_dim'),
                  setting(params, 'n_layers')),
            'y': (_y_model or setting(params, 'embedding_model'), _y_custom,
                  params.get('hidden_dim_y') or setting(params, 'hidden_dim'),
                  setting(params, 'n_layers') if params.get('n_layers_y') is None else params['n_layers_y']),
        }

        def _decoder(side, n_channels, input_dim, activation, embedding_dim, height=None, width=None):
            _model, _custom, _hidden, _layers = _side[side]
            return build_decoder(
                # A custom encoder has no decoder of its own, and a name that no decoder is built for says so.
                embedding_model=f'custom class {_custom.__name__}' if _custom is not None else _model,
                embedding_dim=embedding_dim,
                hidden_dim=_hidden,
                n_channels=n_channels,
                window_size=max(1, input_dim // n_channels),
                n_layers=_layers,
                output_activation=activation,
                kernel_size=setting(params, 'kernel_size'),
                nhead=setting(params, 'nhead'),
                height=height,
                width=width,
                dropout=setting(params, 'dropout'),
                activation=setting(params, 'activation'),
            )

        # A pair X (the joint term of a difference) is reconstructed part by
        # part, each by a decoder of its own shape.
        _act_x = setting(params, 'decoder_output_activation_x')
        if isinstance(params['n_channels_x'], tuple):
            decoder_x = PairDecoder([_decoder('x', c, d, _act_x, _size_x)
                                     for c, d in zip(params['n_channels_x'], params['input_dim_x'])])
        else:
            decoder_x = _decoder('x', params['n_channels_x'], params['input_dim_x'], _act_x, _size_x,
                                 params.get('input_height_x'), params.get('input_width_x'))
        # Always build a dedicated decoder_y -- X and Y may differ in n_channels/
        # window_size/activation even when shared_encoder=True.
        decoder_y = _decoder('y', params['n_channels_y'], params['input_dim_y'],
                             setting(params, 'decoder_output_activation_y'), _size_y,
                             params.get('input_height_y'), params.get('input_width_y'))
        logger.debug(
            f"Built decoder_x ({type(decoder_x).__name__}) and decoder_y ({type(decoder_y).__name__}) "
            f"for use_decoder=True."
        )

    optimizer, scheduler = build_optimizer_and_scheduler(
        params, critic, decoder_x=decoder_x, decoder_y=decoder_y,
    )

    device = _compute_device  # already resolved above

    # Resolve augmentation params: shared baseline, per-variable override.
    # None means "fall back to shared"; {} means "explicitly no augmentation".
    _aug_shared = setting(params, 'augmentation_params')
    _aug_x = params.get('augmentation_params_x')
    _aug_y = params.get('augmentation_params_y')
    aug_x = _aug_x if _aug_x is not None else _aug_shared
    aug_y = _aug_y if _aug_y is not None else _aug_shared

    # Inject custom smoothing into Trainer init
    trainer = Trainer(
        model=critic.to(device),
        estimator_fn=ESTIMATORS[params['estimator_name']],
        optimizer=optimizer,
        device=device,
        use_variational=setting(params, 'use_variational'),
        beta=setting(params, 'beta'),
        estimator_params=params.get('estimator_params'),
        custom_smoothing_fn=params.get('custom_smoothing_fn'),
        whitening=setting(params, 'whitening'),
        gradient_clip_val=setting(params, 'gradient_clip_val'),
        decoder_x=decoder_x,
        decoder_y=decoder_y,
        decoder_lambda_x=_decoder_lambda(params, 'x'),
        decoder_lambda_y=_decoder_lambda(params, 'y'),
        decoder_output_activation_x=setting(params, 'decoder_output_activation_x'),
        decoder_output_activation_y=setting(params, 'decoder_output_activation_y'),
        use_amp=setting(params, 'use_amp'),
        augmentation_params_x=aug_x,
        augmentation_params_y=aug_y,
    )

    if params.get('_time_steps'):
        # neural_mi.device.choose_device times this network's training steps instead of training it.
        n_train = int(len(dataset) * setting(params, 'train_fraction'))
        return {'seconds_per_step': trainer.seconds_per_step(dataset, params['batch_size']),
                'steps_per_epoch': -(-n_train // params['batch_size'])}

    # Intercept save_best_model_path to use the extended format
    # which includes build_params alongside state_dict for later extract_embeddings()
    _save_path = params.get('save_best_model_path')

    # Inject memory, logging, and spectral metrics parameters into train
    results = trainer.train(
        dataset,
        params['n_epochs'],
        params['batch_size'],
        train_fraction=setting(params, 'train_fraction'),
        n_test_blocks=setting(params, 'n_test_blocks'),
        shift_seed=shift_seed,
        split_seed=task_seed,
        shift_windows=setting(params, 'shift_windows'),
        patience=params['patience'],
        smoothing_sigma=setting(params, 'smoothing_sigma'),
        median_window=setting(params, 'median_window'),
        min_improvement=setting(params, 'min_improvement'),
        output_units=setting(params, 'output_units'),
        verbose=setting(params, 'verbose'),
        show_progress=setting(params, 'show_progress'),
        split_mode=setting(params, 'split_mode'),
        train_indices=params.get('train_indices'),
        test_indices=params.get('test_indices'),
        max_eval_samples=setting(params, 'max_eval_samples'),
        split_gap_fraction=setting(params, 'split_gap_fraction'),
        train_subset_size=params.get('train_subset_size'),
        test_subset_size=params.get('test_subset_size'),
        track_spectral_history=setting(params, 'track_spectral_history'),
        eval_train=setting(params, 'eval_train'),
        peak_fraction=setting(params, 'peak_fraction'),
        epoch_rule=setting(params, 'epoch_rule'),
        **{name: setting(params, name) for name in CURVE_SETTINGS},
        scheduler=scheduler,
        track_embeddings=setting(params, 'track_embeddings'),
        return_rotated_embeddings=setting(params, 'return_rotated_embeddings'),
        rotated_embeddings_per_epoch=setting(params, 'rotated_embeddings_per_epoch'),
        return_rotation_matrices=setting(params, 'return_rotation_matrices'),
        rows=row_geometry(params),
    )
    results['device'] = str(device)

    # Save the best epoch's network with what rebuilding it needs, under a name
    # that carries the labels identifying this network within the call.
    if _save_path:
        results['model_path'] = save_network(trainer.model, params, _BUILD_PARAMS_KEYS)

    # Optionally extract embeddings from the trained model.
    # Uses the full dataset in original sample order, no capping, no shuffling —
    # so the returned arrays align index-for-index with the caller's raw data.
    # Reads through the frozen pre-shift snapshot when one was taken (the rows
    # shifted): dataset.x_data/.y_data reflect whatever shift was last applied
    # during training, not the canonical view best_model_state was scored
    # against.
    if setting(params, 'return_embeddings'):
        _all_x = results.get('_frozen_eval_x', dataset.x_data)
        _all_y = results.get('_frozen_eval_y', dataset.y_data)
        if _all_y is None:
            # Unreachable through run(). Only 'dimensionality' and 'pairwise'
            # accept y_data=None, and both build their own second side before
            # any training happens; the model scores pairs, so a task that
            # trained at all has two of them.
            raise ValueError(
                "Embedding extraction reached a trained task with no Y side. Both "
                "sides exist by construction for every mode. This is a broken "
                "internal invariant and a bug in NeuralMI."
            )
        else:
            trainer.model.eval()
            # _all_x may be a plain tensor or a tuple (BranchedEmbedding's
            # pair, the joint term of a difference).
            _is_tuple_x = isinstance(_all_x, tuple)
            _n = (_all_x[0] if _is_tuple_x else _all_x).shape[0]
            _zx_parts, _zy_parts = [], []
            with torch.no_grad():
                for _start in range(0, _n, _EMBEDDING_BATCH):
                    _end = min(_start + _EMBEDDING_BATCH, _n)
                    _x_batch = (tuple(t[_start:_end].to(device) for t in _all_x)
                                if _is_tuple_x else _all_x[_start:_end].to(device))
                    _bzx, _bzy = trainer.model.get_embeddings(
                        _x_batch,
                        _all_y[_start:_end].to(device),
                    )
                    _zx_parts.append(_bzx.detach().cpu())
                    _zy_parts.append(_bzy.detach().cpu())
            results['embeddings_x'] = torch.cat(_zx_parts, dim=0).numpy()
            results['embeddings_y'] = torch.cat(_zy_parts, dim=0).numpy()
            logger.debug(
                f"Extracted embeddings for all {_n} samples in original order "
                f"(shape: {results['embeddings_x'].shape})."
            )

            if setting(params, 'return_rotated_embeddings'):
                _whitening = setting(params, 'whitening')
                _rot = compute_cross_covariance_rotation(
                    results['embeddings_x'], results['embeddings_y'],
                    whitening=_whitening,
                )
                results['embeddings_x_rotated'] = _rot['zx_rotated']
                results['embeddings_y_rotated'] = _rot['zy_rotated']
                results['embeddings_rotation_singular_values'] = _rot['singular_values']
                if setting(params, 'return_rotation_matrices'):
                    results['embeddings_rotation_x'] = _rot['rotation_x']
                    results['embeddings_rotation_y'] = _rot['rotation_y']
                logger.debug("Computed rotated embeddings (whitening=%r).", _whitening)

    frozen_x = results.pop('_frozen_eval_x', None)
    frozen_y = results.pop('_frozen_eval_y', None)

    final_result = {**_reported(params), **results, IDENTITY_KEY: _rows}
    if params.get('_keep_trained'):
        # mode='precision' evaluates this network again on corrupted copies of
        # its training rows, so it needs the trainer, the dataset and, when the
        # windows were shifted during training, the pre-shift snapshot the
        # network was scored on.
        final_result['_trainer'] = trainer
        final_result['_dataset'] = dataset
        if frozen_x is not None:
            final_result['_frozen_eval_x'] = frozen_x
            final_result['_frozen_eval_y'] = frozen_y

    # Window retention belongs with the per-task numbers instead of on the run
    # as a whole: it varies per task, systematically so across a window_size
    # sweep on spike data, where the retained subensemble can go from a small
    # fraction of the recording to all of it. Reported here it lands beside
    # train_mi in the results frame, and it reaches the caller whether the
    # windowing happened here or in run() itself.
    # Windowing happens either here or in run(), so read this task's own
    # dataset first and fall back to the value run() handed down when it did
    # the windowing itself. The shift_windows reslice path drops nothing by
    # construction, so 1.0 is the truthful value when neither is present.
    _retention = getattr(dataset, 'window_retention', None)
    if _retention is not None:
        final_result['window_retention'] = _retention
        final_result['n_windows_built'] = getattr(dataset, 'n_windows_built', None)
        final_result['n_windows_retained'] = getattr(dataset, 'n_windows_retained', None)
    else:
        final_result['window_retention'] = params.get('_window_retention', 1.0)
        final_result['n_windows_built'] = params.get('_n_windows_built')
        final_result['n_windows_retained'] = params.get('_n_windows_retained')
    for _k in ('_window_retention', '_n_windows_built', '_n_windows_retained'):
        final_result.pop(_k, None)

    # ------------------------------------------------------------------
    # Release device-bound objects so the backend allocator can reclaim
    # memory.  Model + optimizer are always on the compute device; dataset
    # tensors are on data_device (usually CPU, so this is a no-op for them).
    # ------------------------------------------------------------------
    del trainer, critic, optimizer
    if decoder_x is not None:
        del decoder_x
    if decoder_y is not None:
        del decoder_y
    # Only delete the dataset reference if it is NOT in the shared cache —
    # cached datasets are intentionally kept alive for reuse by future tasks.
    _cache_entry = _DATASET_CACHE.get(_cache_key)
    _cached_dataset = _cache_entry[0] if _cache_entry is not None else None
    if _cached_dataset is not dataset:
        del dataset
    if scheduler is not None:
        del scheduler

    _device_type = getattr(device, 'type', 'cpu')
    if _device_type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    elif _device_type == 'mps':
        if hasattr(torch, 'mps') and hasattr(torch.mps, 'synchronize'):
            torch.mps.synchronize()
        if hasattr(torch, 'mps') and hasattr(torch.mps, 'empty_cache'):
            torch.mps.empty_cache()
    _gc.collect()


    return final_result