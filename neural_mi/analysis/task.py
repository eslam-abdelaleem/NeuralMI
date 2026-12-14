# neural_mi/analysis/task.py
"""
Contains the core, parallelizable training task function.
"""
import gc
import random
import warnings
from dataclasses import dataclass, field
import torch
import numpy as np
from typing import Dict, Any

from neural_mi.analysis.grid import GRID_VALUES_KEY, RESOLVED_SETTINGS
from neural_mi.devices import get_device
from neural_mi.exceptions import TrainingError, TrainingFailedWarning
from neural_mi.models.embeddings import encoder_class
from neural_mi.training.optim import build_optimizer_and_scheduler
from neural_mi.training.spectrum import compute_cross_covariance_rotation
from neural_mi.models.factory import ARCHITECTURE_KEYS, build_critic
from neural_mi.estimators import ESTIMATORS, options_in, trains_network
from neural_mi.training.trainer import Trainer
from neural_mi.messages import logger, user_stacklevel
from neural_mi.models.io import _EMBEDDING_BATCH, MODEL_LABELS, save_network
from neural_mi.data.rows import IDENTITY_KEY, record_rows, row_identity
from neural_mi.data.processors import scaled_streams, side_scaling, stream_kind_of
from neural_mi.defaults import default_of, setting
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
                      'use_decoder', 'reconstruction_weight', 'reconstruction_weight_x', 'reconstruction_weight_y',
                      'decoder_output_activation_x', 'decoder_output_activation_y']


@dataclass
class Task:
    """One training of a call (:func:`run_training_task`).

    ``rows`` are the streams of a plan that the network reads (``TermRows``). ``settings`` are the resolved
    settings of its configuration with the values of its point of the grid. ``role`` and the repeat ``repeat_id``
    give the seed of its network (neural_mi/seeds.py). ``labels`` tell its network apart from the other networks
    of the call. They name the file of a saved network and a network that fails to train.
    ``term`` marks a term of a quantity of several terms, whose X encoder has one branch for each part of X.
    ``keep_trained`` returns the record of the training run with the trainer under ``TRAINED_KEY``, for
    ``coding_precision()``.
    ``time_steps`` times training steps instead of training (:func:`neural_mi.analysis.runner.choose_device`).
    """
    rows: Any
    settings: Dict[str, Any]
    role: str = ''
    repeat_id: Any = 0
    labels: Dict[str, Any] = field(default_factory=dict)
    term: bool = False
    keep_trained: bool = False
    time_steps: bool = False


# The key of the result of a task that keeps its network (Task.keep_trained): the record of its training run
# (neural_mi.training.trainer.TrainingRun), with the trainer.
TRAINED_KEY = '_trained'


def make_task(rows: Any, params: Dict[str, Any], *, role: str = '', term: bool = False,
              keep_trained: bool = False) -> Task:
    """The task of ``rows`` with ``params``: the settings, the repeat that they give and the labels that a
    producer added to them (:func:`neural_mi.models.io.with_model_labels`), which become a field of the task."""
    settings = dict(params)
    labels = settings.pop(MODEL_LABELS, None) or {}
    return Task(rows=rows, settings=settings, role=role, repeat_id=settings.get('repeat_id', 0), labels=labels,
                term=term, keep_trained=keep_trained)


def _decoder_lambda(params: Dict[str, Any], axis: str) -> float:
    """Resolve the reconstruction weight for one axis.

    The per-axis keys carry an explicit ``None`` once defaults have been
    applied, so a plain ``dict.get`` fallback would return that ``None``
    instead of the shared ``reconstruction_weight``. Both levels are therefore
    checked for ``None`` by hand.
    """
    value = params.get(f'reconstruction_weight_{axis}')
    if value is None:
        value = params.get('reconstruction_weight')
    return default_of('reconstruction_weight') if value is None else float(value)


def _reported(params: Dict[str, Any]) -> Dict[str, Any]:
    """The task's settings as its result carries them, without the objects of the caller. The values of the settings
    that the network reports resolved stay apart, for the lookup of the configuration (``GRID_VALUES_KEY``)."""
    return {**{k: v for k, v in params.items() if k not in ('custom_critic', 'custom_encoder')},
            GRID_VALUES_KEY: {k: params.get(k) for k in RESOLVED_SETTINGS}}


def _seeds(task: Task):
    """The seed of the task's network and the seed of its repeat."""
    seed = setting(task.settings, 'random_seed')
    return network_seed(seed, task.repeat_id, task.role), repeat_seed(seed, task.repeat_id)


def _nonparametric(dataset, task: Task) -> Dict[str, Any]:
    """A nonparametric estimate (``estimator='ksg'``) on every row of the dataset, in nats.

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
    settings = dict(options_in(params), seed=_seeds(task)[0])
    spec = ESTIMATORS[params['estimator']]
    if isinstance(x, tuple):
        rest, z = (as_array(part) for part in x)
        value = spec.fn(z, y, **settings) + spec.conditional_fn(rest, y, z, **settings)
    else:
        value = spec.fn(as_array(x), y, **settings)
    return {'train_mi': value, 'test_eval_rows': len(y), 'train_eval_rows': len(y)}


def _retention(dataset) -> Dict[str, Any]:
    """The share of the windows of the grid that the rows of a task keep, with the counts behind it. Rows passed
    in built already, and the rows that a shift moves, drop nothing, so 1.0 is the truthful share when the
    dataset carries none. Every result reports it, a nonparametric estimate included."""
    built, retained, share = dataset.retention or (None, None, None)
    return {'retained_window_fraction': share or 1.0, 'n_windows_built': built, 'n_windows_retained': retained}


# The settings that read the critic's embedding of each side.
_READ_EMBEDDINGS = ('use_decoder', 'return_embeddings', 'track_embeddings', 'track_embedding_spectrum')


def run_training_task(task: Task) -> Dict[str, Any]:
    """Train the network of one task and return its measurements with its settings. A top-level function, so
    that a pool of workers can pickle it.

    The parts run in order: the seeds, the rows, the sizes of the inputs, then the network, its training and its
    result (:func:`_train`). A nonparametric estimator (``estimator='ksg'``) trains no network and returns
    after the sizes. A network whose training stops with a ``TrainingError`` is recorded as failed
    (:func:`_failed`), and the call goes on with its other networks. Any other exception stops the call.
    """
    params = task.settings
    task_seed, shift_seed = _seed_generators(task)
    device = get_device(params.get('device'))
    dataset, rows = _dataset(task, device)
    sizes = _input_sizes(dataset, params)
    if not trains_network(params.get('estimator')):
        return {**_reported(params), **_nonparametric(dataset, task), **_retention(dataset), IDENTITY_KEY: rows}
    result = _train(task, dataset, rows, sizes, device, task_seed, shift_seed)
    # The network, its optimiser and its decoders were local to _train, so their memory can be reclaimed now.
    _free_memory(device)
    return result


def _seed_generators(task: Task):
    """Seed Python, NumPy and PyTorch with the seed of the task's network, and return it with the seed of its
    repeat (:func:`_seeds`).

    The seeds come from the call's seed, the repeat and the role of the network (neural_mi/seeds.py), so which
    worker runs the task, and when, and where it sits in a grid change nothing.
    """
    task_seed, shift_seed = _seeds(task)
    if task_seed is not None:
        random.seed(task_seed)
        np.random.seed(task_seed)
        torch.manual_seed(task_seed)
        logger.debug(f"Task {task.role or 'network'} of repeat {task.repeat_id} seeded with {task_seed}.")
    return task_seed, shift_seed


def _dataset(task: Task, device):
    """The rows of the task as a dataset, and their identity.

    ``dataset_device='auto'`` keeps the data on the compute device ``device``. Any other value names the device of
    the data. A term of a quantity selects its streams from the one plan of the quantity, whose rows every term
    shares (neural_mi/data/plan.py). The geometry of the rows goes into the settings (neural_mi/data/rows.py). The
    identity says which rows the task read, so that the terms of a difference can be checked against each other
    once they are all trained (quantity.combine_terms).
    """
    params = task.settings
    data_device = setting(params, 'dataset_device')
    dataset = task.rows.dataset(data_device=str(device) if data_device == 'auto' else (data_device or 'cpu'))
    if task.rows.plan.geometry() is not None:
        record_rows(params, task.rows.plan.geometry())
    return dataset, row_identity(dataset, params)


def _input_sizes(dataset, params: Dict[str, Any]) -> Dict[str, Any]:
    """The sizes of the inputs of the network: the channels and the flat size of each side, and the height and the
    width of an image. The critic and its saved file read them beside the settings.

    An encoder whose class has image_input reads a 4-D input (N, C, H, W). One that reads its input as a rectangle
    of known axes (needs_rectangular_input) and no image cannot guess them, so it refuses the input. Any other
    encoder expects 3-D input and warns, because it fails at its first batch.
    """
    sizes: Dict[str, Any] = {}
    if isinstance(dataset.x_data, tuple):
        # Compound "X-role" data (BranchedEncoder's two-tensor input,
        # the joint term of a difference) -- dims become a matching
        # 2-tuple instead of a single int. The hasattr(..., 'shape') guard
        # below is False for a tuple, so without this branch the whole
        # dim-computation block would be silently skipped and
        # BranchedEncoder would never receive the dims it needs.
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
            _emb = setting(params, 'encoder')
            _cls = encoder_class(str(_emb).lower())
            if _cls is not None and _cls.needs_rectangular_input and not _cls.image_input:
                raise ValueError(
                    f"encoder='{_emb}' ({_cls.__name__}) does not support 4-D input "
                    f"(shape {tuple(_x.shape)}). "
                    "Use encoder='cnn2d' to preserve spatial structure "
                    "or encoder='mlp' to process flattened C×H×W features."
                )
            elif _cls is None or not _cls.image_input:
                warnings.warn(
                    f"encoder='{_emb}' received 4-D input "
                    f"(shape {tuple(_x.shape)}). "
                    "Spatial dimensions H×W are not preserved by this model. "
                    "Consider encoder='cnn2d' for spatially-structured data.",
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
    return sizes


def _train(task: Task, dataset, rows, sizes: Dict[str, Any], device, task_seed, shift_seed) -> Dict[str, Any]:
    """Build the network of the task with its trainer, train it and return its result.

    ``Task.time_steps`` times training steps instead of training. The result holds the settings of the task, the
    measurements of the run (:meth:`neural_mi.training.trainer.Trainer.train`), the identity of its rows and their
    retention. A task that keeps its network (``Task.keep_trained``) adds the record of its training run with the
    trainer under ``TRAINED_KEY``.
    """
    params = task.settings
    _scale_inputs(task)
    # What builds the network: the settings, the sizes of the inputs and whether the task is a term of a quantity of
    # several terms. A saved network keeps the same (models.io.save_network).
    architecture = {**params, **sizes, 'difference_term': task.term}
    critic = _critic(params, architecture)
    decoder_x, decoder_y = (_decoders(critic, dataset, params, sizes) if setting(params, 'use_decoder')
                            else (None, None))
    trainer = _trainer(critic, decoder_x, decoder_y, params, device, task_seed, shift_seed)
    if task.time_steps:
        # neural_mi.analysis.runner.choose_device times this network's training steps instead of training it.
        n_train = int(len(dataset) * setting(params, 'train_fraction'))
        return {'seconds_per_step': trainer.seconds_per_step(dataset, params['batch_size']),
                'steps_per_epoch': -(-n_train // params['batch_size'])}
    try:
        # The trainer reads every setting of the task from its settings, with the defaults of the schema.
        run = trainer.train(dataset, params)
    except TrainingError as error:
        return _failed(task, error, dataset, rows)
    results = run.results
    results['device'] = str(device)
    # Save the best epoch's network with what rebuilding it needs, under a name
    # that carries the labels identifying this network within the call.
    if params.get('save_best_model_path'):
        results['model_path'] = save_network(trainer.model, architecture, _BUILD_PARAMS_KEYS, task.labels)
    if setting(params, 'return_embeddings'):
        results.update(_embeddings(trainer.model, run, params, device))
    result = {**_reported(params), **results, IDENTITY_KEY: rows}
    if task.keep_trained:
        # coding_precision() evaluates this network again on corrupted copies of
        # its training rows, so it needs the trainer, the training rows and the
        # rows that the network was scored on.
        run.trainer = trainer
        result[TRAINED_KEY] = run
    # Window retention belongs with the per-task numbers instead of on the run
    # as a whole: it varies per task, systematically so across a window_size
    # sweep on spike data, where the retained subensemble can go from a small
    # fraction of the recording to all of it. Reported here it lands beside
    # train_mi in the results frame, and it reaches the caller whether the
    # windowing happened here or in run() itself.
    result.update(_retention(dataset))
    return result


def _scale_inputs(task: Task) -> None:
    """Record in the settings which inputs the encoders scale (Model(use_input_scaling=...)): each part of X and Y as
    the stream behind it decides. The record goes with the network, so that it rebuilds the same way
    (data.processors.side_scaling)."""
    params, rows = task.settings, task.rows
    if isinstance(rows, TermRows):
        x_streams, y_stream = rows.roles.x, rows.roles.y
        if rows.plan.kinds is not None:
            # Rows built from several series, such as the histories of transfer entropy, scale as the
            # kinds of their groups ask, which the plan carries.
            params['_scaled_streams'] = scaled_streams(params, rows.plan.kinds)
        elif '_scaled_streams' not in params:
            # A task that no call prepared reads the records of its plan (data.plan.Stream).
            params['_scaled_streams'] = scaled_streams(params, {name: stream_kind_of(s.processor, s.params)
                                                                for name, s in rows.plan.streams.items()})
    else:
        x_streams, y_stream = PAIR.x, PAIR.y
    params['input_scaling_x'], params['input_scaling_y'] = side_scaling(params, x_streams, y_stream)


def _critic(params: Dict[str, Any], architecture: Dict[str, Any]):
    """The critic that ``critic`` names, built from ``architecture`` under the seed of the task.

    A custom critic is the caller's recipe, built here like every other critic (build_critic). Decoders, returned
    and tracked embeddings and the spectrum of the embeddings read the critic's embedding of each side. A critic
    without one (the concat critic, or a custom critic without a get_embeddings of its own) cannot serve
    them, which is said before it trains.
    """
    critic = build_critic(setting(params, 'critic'), architecture, params.get('custom_encoder'))
    if not embeds_each_side(critic):
        _wanted = [f"{name}={setting(params, name)!r}" for name in _READ_EMBEDDINGS if setting(params, name)]
        if _wanted:
            raise ValueError(
                f"{' and '.join(_wanted)} {'needs' if len(_wanted) == 1 else 'need'} the critic's embedding "
                f"of each side, and this critic gives none. critic='concat' scores the pair without "
                f"embedding either side, and a custom_critic gives embeddings only when it defines "
                f"get_embeddings(x, y) returning (z_x, z_y). Use critic='separable' or 'hybrid'."
            )
    return critic


def _decoders(critic, dataset, params: Dict[str, Any], sizes: Dict[str, Any]):
    """The decoders of ``use_decoder=True``, one for each side.

    A decoder rebuilds each side from the critic's embedding of it, at the size that the critic gives, read on two
    rows. Each decoder follows the encoder of its side. Y takes the setting of X where its own is unset, as the
    encoders do (models/factory.py, build_critic).
    """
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

    _y_model = params.get('encoder_y')
    _x_custom = params.get('custom_encoder')
    _y_custom = params.get('custom_encoder_y') or (None if _y_model else _x_custom)
    _side = {
        'x': (setting(params, 'encoder'), _x_custom, setting(params, 'hidden_dim'),
              setting(params, 'n_layers')),
        'y': (_y_model or setting(params, 'encoder'), _y_custom,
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
            n_heads=setting(params, 'n_heads'),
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
    # window_size/activation even when use_shared_encoder=True.
    decoder_y = _decoder('y', sizes['n_channels_y'], sizes['input_dim_y'],
                         setting(params, 'decoder_output_activation_y'), _size_y,
                         sizes.get('input_height_y'), sizes.get('input_width_y'))
    logger.debug(
        f"Built decoder_x ({type(decoder_x).__name__}) and decoder_y ({type(decoder_y).__name__}) "
        f"for use_decoder=True."
    )
    return decoder_x, decoder_y


def _trainer(critic, decoder_x, decoder_y, params: Dict[str, Any], device, task_seed, shift_seed) -> Trainer:
    """The trainer of the critic and its decoders, with the optimiser and the scheduler that the settings ask for.

    The trainer draws the split and the evaluated rows from ``task_seed`` and the shifts of the rows from
    ``shift_seed``. Each side augments its rows with its own augmentation settings, or with the shared ones where
    its own are None. ``{}`` asks for no augmentation.
    """
    optimizer, scheduler = build_optimizer_and_scheduler(params, critic, decoder_x=decoder_x, decoder_y=decoder_y)
    _aug_shared = setting(params, 'augmentation_params')
    _aug_x = params.get('augmentation_params_x')
    _aug_y = params.get('augmentation_params_y')
    return Trainer(
        model=critic.to(device),
        estimator_fn=ESTIMATORS[params['estimator']].fn,
        optimizer=optimizer,
        device=device,
        use_variational=setting(params, 'use_variational'),
        mi_weight=setting(params, 'mi_weight'),
        estimator_options=options_in(params),
        custom_smoothing_fn=params.get('custom_smoothing_fn'),
        whitening=setting(params, 'embedding_whitening_method'),
        max_gradient_norm=setting(params, 'max_gradient_norm'),
        decoder_x=decoder_x,
        decoder_y=decoder_y,
        reconstruction_weight_x=_decoder_lambda(params, 'x'),
        reconstruction_weight_y=_decoder_lambda(params, 'y'),
        decoder_output_activation_x=setting(params, 'decoder_output_activation_x'),
        decoder_output_activation_y=setting(params, 'decoder_output_activation_y'),
        use_mixed_precision=setting(params, 'use_mixed_precision'),
        augmentation_params_x=_aug_x if _aug_x is not None else _aug_shared,
        augmentation_params_y=_aug_y if _aug_y is not None else _aug_shared,
        scheduler=scheduler,
        split_seed=task_seed,
        shift_seed=shift_seed,
    )


def _failed(task: Task, error: TrainingError, dataset, rows) -> Dict[str, Any]:
    """The result of a network whose training stopped with ``error``: NaN as its ``train_mi``, with the message of
    the error as ``training_error``.

    A warning (:class:`neural_mi.exceptions.TrainingFailedWarning`) names the network by the labels that tell it
    apart within its call (``Task.labels``) and gives the cause. A summary over repeats counts the network as
    failed, and a ladder leaves its rung out.
    """
    labels = ', '.join(f"{name}={value!r}" for name, value in task.labels.items())
    named = f"The network of {labels}" if labels else "The network"
    warnings.warn(
        f"{named} failed to train. {error} Its result records train_mi as NaN and the message as "
        f"training_error. The call goes on with its other networks.",
        TrainingFailedWarning, stacklevel=user_stacklevel(),
    )
    return {**_reported(task.settings), 'train_mi': float('nan'), 'training_error': str(error), IDENTITY_KEY: rows,
            **_retention(dataset)}


def _embeddings(model, run, params: Dict[str, Any], device) -> Dict[str, Any]:
    """The embeddings of every row by the trained network (``return_embeddings``), rotated when asked.

    The rows are those of the whole dataset in their order, with no cap and no shuffle, so that the arrays align
    row for row with the caller's data. They are the rows that evaluation read (TrainingRun): after a shift the
    rows of the dataset hold the windows of the last shift drawn, not the rows that the network was scored on.
    """
    all_x, all_y = run.x, run.y
    if all_y is None:
        # Unreachable through the functions. Only dimensionality() and pairwise=True
        # accept one signal, and both build their own second side before
        # any training happens; the model scores pairs, so a task that
        # trained at all has two of them.
        raise ValueError(
            "Embedding extraction reached a trained task with no Y side. Both "
            "sides exist by construction for every analysis. This is a broken "
            "internal invariant and a bug in NeuralMI."
        )
    model.eval()
    # all_x may be a plain tensor or a tuple (BranchedEncoder's
    # pair, the joint term of a difference).
    is_tuple = isinstance(all_x, tuple)
    n = (all_x[0] if is_tuple else all_x).shape[0]
    zx_parts, zy_parts = [], []
    with torch.no_grad():
        for start in range(0, n, _EMBEDDING_BATCH):
            end = min(start + _EMBEDDING_BATCH, n)
            x_batch = (tuple(t[start:end].to(device) for t in all_x) if is_tuple
                       else all_x[start:end].to(device))
            zx, zy = model.get_embeddings(x_batch, all_y[start:end].to(device))
            zx_parts.append(zx.detach().cpu())
            zy_parts.append(zy.detach().cpu())
    out = {'embeddings_x': torch.cat(zx_parts, dim=0).numpy(), 'embeddings_y': torch.cat(zy_parts, dim=0).numpy()}
    logger.debug(f"Extracted embeddings for all {n} samples in original order "
                 f"(shape: {out['embeddings_x'].shape}).")
    if setting(params, 'return_rotated_embeddings'):
        whitening = setting(params, 'embedding_whitening_method')
        rotation = compute_cross_covariance_rotation(out['embeddings_x'], out['embeddings_y'], whitening=whitening)
        out['embeddings_x_rotated'] = rotation['zx_rotated']
        out['embeddings_y_rotated'] = rotation['zy_rotated']
        out['embeddings_rotation_singular_values'] = rotation['singular_values']
        if setting(params, 'return_rotation_matrices'):
            out['embeddings_rotation_x'] = rotation['rotation_x']
            out['embeddings_rotation_y'] = rotation['rotation_y']
        logger.debug("Computed rotated embeddings (embedding_whitening_method=%r).", whitening)
    return out


def _free_memory(device) -> None:
    """Return the cached memory of a GPU (cuda or mps) to its allocator and collect garbage, once the objects of a
    task's network are gone. The data of a task sits on its data device, usually the CPU."""
    device_type = getattr(device, 'type', 'cpu')
    if device_type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    elif device_type == 'mps':
        if hasattr(torch, 'mps') and hasattr(torch.mps, 'synchronize'):
            torch.mps.synchronize()
        if hasattr(torch, 'mps') and hasattr(torch.mps, 'empty_cache'):
            torch.mps.empty_cache()
    gc.collect()
