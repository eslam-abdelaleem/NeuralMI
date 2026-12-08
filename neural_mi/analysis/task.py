# neural_mi/analysis/task.py
"""
Contains the core, parallelizable training task function.
"""
import gc as _gc
import warnings
from dataclasses import dataclass, field
import torch
import numpy as np
from typing import Dict, Any

from neural_mi.devices import get_device
from neural_mi.models.embeddings import ENCODERS
from neural_mi.training.optim import build_optimizer_and_scheduler
from neural_mi.training.spectrum import compute_cross_covariance_rotation
from neural_mi.models.factory import ARCHITECTURE_KEYS, build_critic
from neural_mi.estimators import ESTIMATORS, trains_network
from neural_mi.training.trainer import Trainer
from neural_mi.messages import logger, user_stacklevel
from neural_mi.models.io import _EMBEDDING_BATCH, MODEL_LABELS, save_network
from neural_mi.data.rows import IDENTITY_KEY, record_rows, row_geometry, row_identity
from neural_mi.data.processors import scaled_streams, side_scaling
from neural_mi.defaults import CURVE_SETTINGS, default_of, setting
from neural_mi.seeds import network_seed, repeat_seed
from neural_mi.data.plan import TermRows
from neural_mi.data.rows import PAIR
from neural_mi.models.critics import embeds_each_side, side_embedding_sizes
from neural_mi.models.decoders import PairDecoder, build_decoder
from neural_mi.training.trainer import _to_device

# ---------------------------------------------------------------------------
# Saved with a network: every setting build_critic reads (models.factory.ARCHITECTURE_KEYS),
# which extract_embeddings rebuilds it from, and the decoder's settings.
_BUILD_PARAMS_KEYS = [*ARCHITECTURE_KEYS,
                      'use_decoder', 'decoder_lambda', 'decoder_lambda_x', 'decoder_lambda_y',
                      'decoder_output_activation_x', 'decoder_output_activation_y']


@dataclass
class Task:
    """One training of a call (:func:`run_training_task`).

    ``rows`` are the streams of a plan that the network reads (``TermRows``). ``settings`` are the resolved
    settings of its configuration with the values of its point of the grid. ``role`` and the repeat ``run_id``
    give the seed of its network (neural_mi/seeds.py). ``labels`` name the file of its saved network.
    ``term`` marks a term of a quantity of several terms, whose X encoder has one branch for each part of X.
    ``keep_trained`` returns the trainer and the dataset with the result, for ``mode='precision'``.
    ``time_steps`` times training steps instead of training (:func:`neural_mi.analysis.runner.choose_device`).
    """
    rows: Any
    settings: Dict[str, Any]
    role: str = ''
    run_id: Any = 0
    labels: Dict[str, Any] = field(default_factory=dict)
    term: bool = False
    keep_trained: bool = False
    time_steps: bool = False


def make_task(rows: Any, params: Dict[str, Any], *, role: str = '', term: bool = False,
              keep_trained: bool = False) -> Task:
    """The task of ``rows`` with ``params``: the settings, the repeat that they give and the labels that a
    producer added to them (:func:`neural_mi.models.io.with_model_labels`), which become a field of the task."""
    settings = dict(params)
    labels = settings.pop(MODEL_LABELS, None) or {}
    return Task(rows=rows, settings=settings, role=role, run_id=settings.get('run_id', 0), labels=labels,
                term=term, keep_trained=keep_trained)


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
    """The task's settings as its result carries them, without the objects of the caller."""
    return {k: v for k, v in params.items() if k not in ('custom_critic', 'custom_embedding_cls')}


def _seeds(task: Task):
    """The seed of the task's network and the seed of its repeat."""
    seed = setting(task.settings, 'random_seed')
    return network_seed(seed, task.run_id, task.role), repeat_seed(seed, task.run_id)


def _nonparametric(dataset, task: Task) -> Dict[str, Any]:
    """A nonparametric estimate (``estimator_name='ksg'``) on every row of the dataset, in nats.

    No network is trained, so there is no split, epoch or held-out value. The
    joint term of a difference, whose X is the pair (rest, conditioning set),
    estimates the conditioning set's own MI with Y plus the conditional MI of
    the rest given it (Frenzel and Pompe). Its conditioning term estimates that
    same MI on the same rows, so the difference of the two is the conditional
    estimate itself.
    """
    as_array = lambda t: t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    params = task.settings
    x, y = dataset.x_data, as_array(dataset.y_data)
    settings = dict(params.get('estimator_params') or {}, seed=_seeds(task)[0])
    spec = ESTIMATORS[params['estimator_name']]
    if isinstance(x, tuple):
        rest, z = (as_array(part) for part in x)
        value = spec.fn(z, y, **settings) + spec.conditional_fn(rest, y, z, **settings)
    else:
        value = spec.fn(as_array(x), y, **settings)
    return {'train_mi': value, 'eval_size': len(y), 'train_eval_size': len(y)}


def _retention(dataset) -> Dict[str, Any]:
    """The share of the windows of the grid that the rows of a task keep, with the counts behind it. Rows passed
    in built already, and the rows that a shift moves, drop nothing, so 1.0 is the truthful share when the
    dataset carries none. Every result reports it, a nonparametric estimate included."""
    built, retained, share = dataset.retention or (None, None, None)
    return {'window_retention': share or 1.0, 'n_windows_built': built, 'n_windows_retained': retained}


# The settings that read the critic's embedding of each side.
_READ_EMBEDDINGS = ('use_decoder', 'return_embeddings', 'track_embeddings', 'track_spectral_history')


def run_training_task(task: Task) -> Dict[str, Any]:
    """Train the network of one task and return its measurements with its settings. A top-level function, so
    that a pool of workers can pickle it."""
    import random as _random
    x_data, params = task.rows, task.settings

    # The task's seeds come from the call's seed, its repeat and its role
    # (neural_mi/seeds.py), so which worker runs it, and when, and where it sits
    # in a grid change nothing.
    task_seed, shift_seed = _seeds(task)
    if task_seed is not None:
        _random.seed(task_seed)
        np.random.seed(task_seed)
        torch.manual_seed(task_seed)
        logger.debug(f"Task {task.role or 'network'} of repeat {task.run_id} seeded with {task_seed}.")

    # ------------------------------------------------------------------
    # Resolve dataset_device: 'auto' → use the compute device; anything
    # else is forwarded verbatim ('cpu', 'cuda', 'mps', …).
    # ------------------------------------------------------------------
    _compute_device = get_device(params.get('device'))
    _raw_dd = setting(params, 'dataset_device')
    _data_device: str = str(_compute_device) if _raw_dd == 'auto' else (_raw_dd or 'cpu')

    # A term of a quantity: its streams selected from the quantity's one plan,
    # whose rows every term shares (neural_mi/data/plan.py).
    _plan = x_data.plan
    dataset = x_data.dataset(data_device=_data_device)

    # The rows' geometry, which a plan that its task builds knows (neural_mi/data/rows.py).
    if _plan.geometry() is not None:
        record_rows(params, _plan.geometry())
    # Which rows this task reads, for the terms of a difference to be checked
    # against each other once they are all trained (quantity.combine_terms).
    _rows = row_identity(dataset, params)

    # An encoder whose class has image_input reads a 4-D input (N, C, H, W). One that reads its input as a
    # rectangle of known axes (needs_rectangular_input) and no image cannot guess them, so it refuses the input.
    # Any other encoder expects 3-D input and warns, because it fails at its first batch.
    # The sizes of the inputs are the task's own values. The critic and its saved file read them beside the
    # settings.
    sizes: Dict[str, Any] = {}
    if isinstance(dataset.x_data, tuple):
        # Compound "X-role" data (BranchedEmbedding's two-tensor input,
        # the joint term of a difference) -- dims become a matching
        # 2-tuple instead of a single int. The hasattr(..., 'shape') guard
        # below is False for a tuple, so without this branch the whole
        # dim-computation block would be silently skipped and
        # BranchedEmbedding would never receive the dims it needs.
        _a, _c = dataset.x_data
        sizes['n_channels_x'] = (_a.shape[1], _c.shape[1])
        sizes['input_dim_x'] = (_a.shape[1] * _a.shape[2], _c.shape[1] * _c.shape[2])
    elif dataset.x_data is not None and hasattr(dataset.x_data, 'shape'):
        _x = dataset.x_data
        sizes['n_channels_x'] = _x.shape[1]
        if _x.ndim == 4:
            sizes['input_dim_x'] = _x.shape[1] * _x.shape[2] * _x.shape[3]
            sizes['input_height_x'] = _x.shape[2]
            sizes['input_width_x'] = _x.shape[3]
            _emb = setting(params, 'embedding_model')
            _cls = ENCODERS.get(str(_emb).lower())
            if _cls is not None and _cls.needs_rectangular_input and not _cls.image_input:
                raise ValueError(
                    f"embedding_model='{_emb}' ({_cls.__name__}) does not support 4-D input "
                    f"(shape {tuple(_x.shape)}). "
                    "Use embedding_model='cnn2d' to preserve spatial structure "
                    "or embedding_model='mlp' to process flattened C×H×W features."
                )
            elif _cls is None or not _cls.image_input:
                warnings.warn(
                    f"embedding_model='{_emb}' received 4-D input "
                    f"(shape {tuple(_x.shape)}). "
                    "Spatial dimensions H×W are not preserved by this model. "
                    "Consider embedding_model='cnn2d' for spatially-structured data.",
                    UserWarning,
                    stacklevel=user_stacklevel(),
                )
        else:
            sizes['input_dim_x'] = _x.shape[1] * _x.shape[2]

    if dataset.y_data is not None and hasattr(dataset.y_data, 'shape'):
        _y = dataset.y_data
        sizes['n_channels_y'] = _y.shape[1]
        if _y.ndim == 4:
            sizes['input_dim_y'] = _y.shape[1] * _y.shape[2] * _y.shape[3]
            sizes['input_height_y'] = _y.shape[2]
            sizes['input_width_y'] = _y.shape[3]
        else:
            sizes['input_dim_y'] = _y.shape[1] * _y.shape[2]

    if not trains_network(params.get('estimator_name')):
        return {**_reported(params), **_nonparametric(dataset, task), **_retention(dataset), IDENTITY_KEY: _rows}

    # Which inputs the encoders scale (Model(input_scaling=...)): each part of X
    # and Y as the stream behind it decides, recorded with the network so that
    # it rebuilds the same way (data.processors.side_scaling).
    if isinstance(x_data, TermRows):
        _x_streams, _y_stream = x_data.roles.x, x_data.roles.y
        if x_data.plan.kinds is not None:
            # Rows built from several series, such as the histories of transfer entropy, scale as the
            # kinds of their groups ask, which the plan carries.
            params['_scaled_streams'] = scaled_streams(params, x_data.plan.kinds)
    else:
        _x_streams, _y_stream = PAIR.x, PAIR.y
    params['input_scaling_x'], params['input_scaling_y'] = side_scaling(params, _x_streams, _y_stream)
    # What builds the network: the settings, the sizes of the inputs and whether the task is a term of a quantity of
    # several terms. A saved network keeps the same (models.io.save_network).
    architecture = {**params, **sizes, 'difference_term': task.term}
    # A custom critic is the caller's recipe, built here under this task's seed
    # like every other critic (build_critic).
    critic = build_critic(setting(params, 'critic_type'), architecture, params.get('custom_embedding_cls'))
    # Decoders, returned and tracked embeddings and the spectrum of the
    # embeddings read the critic's embedding of each side. A critic without one
    # (the concat critic, or a custom critic without a get_training_embeddings
    # of its own) cannot serve them, which is said before it trains.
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

        # A decoder rebuilds each side from the critic's embedding of it, at the
        # size the critic gives, read on two rows.
        _probe = torch.arange(min(2, len(dataset)))
        _on = next(critic.parameters()).device
        _probe_x, _probe_y = dataset[_probe]
        _size_x, _size_y = side_embedding_sizes(critic, _to_device(_probe_x, _on), _to_device(_probe_y, _on))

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
        if isinstance(sizes['n_channels_x'], tuple):
            decoder_x = PairDecoder([_decoder('x', c, d, _act_x, _size_x)
                                     for c, d in zip(sizes['n_channels_x'], sizes['input_dim_x'])])
        else:
            decoder_x = _decoder('x', sizes['n_channels_x'], sizes['input_dim_x'], _act_x, _size_x,
                                 sizes.get('input_height_x'), sizes.get('input_width_x'))
        # Always build a dedicated decoder_y -- X and Y may differ in n_channels/
        # window_size/activation even when shared_encoder=True.
        decoder_y = _decoder('y', sizes['n_channels_y'], sizes['input_dim_y'],
                             setting(params, 'decoder_output_activation_y'), _size_y,
                             sizes.get('input_height_y'), sizes.get('input_width_y'))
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
        estimator_fn=ESTIMATORS[params['estimator_name']].fn,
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

    if task.time_steps:
        # neural_mi.analysis.runner.choose_device times this network's training steps instead of training it.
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
        results['model_path'] = save_network(trainer.model, architecture, _BUILD_PARAMS_KEYS, task.labels)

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
    if task.keep_trained:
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
    # The plan that a processor windowed carries the retention of its rows. Rows
    # passed in built already, and the shift_windows reslice path, drop nothing,
    # so 1.0 is the truthful value when the dataset carries none.
    final_result.update(_retention(dataset))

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