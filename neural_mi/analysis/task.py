# neural_mi/analysis/task.py
"""One training: the record of a task (:class:`Task`) and the function that trains it (:func:`run_training_task`).

A task builds the network and the trainer of one term of an estimate and trains it on the rows of the plan. Tasks
are independent, so the runner can send them to workers.
"""
import random
import warnings
from dataclasses import dataclass, field
import torch
import numpy as np
from typing import Any, Dict, Optional, Tuple

from neural_mi.analysis.grid import GRID_VALUES_KEY, RESOLVED_SETTINGS
from neural_mi.devices import free_memory, get_device
from neural_mi.exceptions import InsufficientDataError, TrainingError, TrainingFailedWarning
from neural_mi.models.embeddings import encoder_class
from neural_mi.training.optim import build_optimizer_and_scheduler
from neural_mi.training.split import held_out_rows, n_training_batches
from neural_mi.training.spectrum import compute_cross_covariance_rotation
from neural_mi.models.factory import ARCHITECTURE_KEYS, build_critic, library_encoders, side_encoders
from neural_mi.estimators import ESTIMATORS, options_in, trains_network
from neural_mi.training.trainer import Trainer
from neural_mi.messages import function_name, logger, signal_name, signal_words, user_stacklevel, words_of
from neural_mi.places import listed_as, setting_with, values_text
from neural_mi.models.io import EMBEDDING_BATCH, MODEL_LABELS, save_network
from neural_mi.data.rows import IDENTITY_KEY, PAIR, Roles, record_rows
from neural_mi.data.processors import scaled_streams, side_scaling, stream_kind_of
from neural_mi.defaults import default_of, setting, setting_of_y
from neural_mi.seeds import network_seed, repeat_seed
from neural_mi.data.plan import TermRows, retention_record
from neural_mi.data.arrays import as_array
from neural_mi.models.critics import (OWN_EMBEDDINGS, embeds_each_side, side_embedding_sizes,
                                      try_inherited_embeddings)
from neural_mi.models.decoders import CUSTOM_ENCODER_PREFIX, PairDecoder, build_decoder
from neural_mi.training.trainer import to_device



@dataclass
class Task:
    """One training of a call (:func:`run_training_task`).

    ``rows`` are the streams of a plan that the network reads (``TermRows``). ``settings`` are the resolved
    settings of its configuration with the values of its point of the grid. ``role`` and the repeat ``repeat_id``
    give the seed of its network (neural_mi/seeds.py). ``labels`` tell its network apart from the other networks
    of the call. They name the file of a saved network, a network that fails to train and an estimate that stops the
    call.
    ``term`` marks a term of a quantity of several terms, whose X encoder has one branch for each part of X.
    ``keep_trained`` returns the record of the training run with the trainer under ``TRAINED_KEY``, for
    ``coding_precision()``.
    ``time_steps`` times training steps instead of training (:func:`neural_mi.analysis.runner.choose_device`).
    ``n_networks`` is the number of networks of the list that a timing stands for, so that the timing takes no more
    steps than they train together.
    """
    rows: TermRows
    settings: Dict[str, Any]
    role: str = ''
    repeat_id: Any = 0
    labels: Dict[str, Any] = field(default_factory=dict)
    term: bool = False
    keep_trained: bool = False
    time_steps: bool = False
    n_networks: int = 1


# The key of the result of a task that keeps its network (Task.keep_trained): the record of its training run
# (neural_mi.training.trainer.TrainingRun), with the trainer.
TRAINED_KEY = '_trained'
# The key of the result of a chunk with too few rows (run_training_task): the message that stops the call when no
# rung of its ladder has a value (neural_mi.analysis.ladder.refuse_valueless).
REFUSAL_KEY = '_refusal'


def make_task(rows: TermRows, settings: Dict[str, Any], *, role: str = '', term: bool = False,
              keep_trained: bool = False) -> Task:
    """The task of ``rows`` with ``settings``: the settings, the repeat that they give and the labels that a
    producer added to them (:func:`neural_mi.models.io.with_model_labels`). The labels become a field of the task."""
    settings = dict(settings)
    labels = settings.pop(MODEL_LABELS, None) or {}
    return Task(rows=rows, settings=settings, role=role, repeat_id=settings.get('repeat_id', 0), labels=labels,
                term=term, keep_trained=keep_trained)


def reconstruction_weight_of(settings: Dict[str, Any], axis: str) -> float:
    """Resolve the reconstruction weight for one axis.

    The per-axis keys carry an explicit ``None`` once defaults have been
    applied, so a plain ``dict.get`` fallback would return that ``None``
    instead of the shared ``reconstruction_weight``. Both levels are therefore
    checked for ``None`` by hand.
    """
    value = settings.get(f'reconstruction_weight_{axis}')
    if value is None:
        value = settings.get('reconstruction_weight')
    return default_of('reconstruction_weight') if value is None else float(value)


def _reported(settings: Dict[str, Any]) -> Dict[str, Any]:
    """The task's settings as its result carries them, with the text that names a function or a class of the caller in
    its place (``messages.function_name``). The values of the settings that the network reports resolved stay apart, for
    the lookup of the configuration (``GRID_VALUES_KEY``)."""
    return {**{k: function_name(v) if callable(v) else v for k, v in settings.items()},
            GRID_VALUES_KEY: {k: settings.get(k) for k in RESOLVED_SETTINGS}}


def _seeds(task: Task):
    """The seed of the task's network and the seed of its repeat."""
    seed = setting(task.settings, 'seed')
    return network_seed(seed, task.repeat_id, task.role), repeat_seed(seed, task.repeat_id)


def _without_network(dataset, task: Task) -> Dict[str, Any]:
    """The estimate of an estimator that trains no network (``nmi.Estimator('ksg')``) on every row of the dataset,
    in nats.

    No network is trained, so there is no split, epoch or held-out value. The
    joint term of a difference, whose X is the pair (rest, conditioning set),
    estimates the conditioning set's own MI with Y plus the conditional MI of
    the rest given it (Frenzel and Pompe). Its conditioning term estimates that
    same MI on the same rows, so the difference of the two is the conditional
    estimate itself.
    """
    settings = task.settings
    x, y = dataset.x_data, as_array(dataset.y_data)
    options = dict(options_in(settings), seed=_seeds(task)[0])
    spec, roles = ESTIMATORS[settings['estimator']], task.rows.roles
    signals = task.rows.plan.signals or {}
    # The messages of the estimator name the signals of the call in place of its own arguments.
    of_x = [words_of(signals.get(name) or (name,)) for name in roles.x]
    of_y = words_of(signals.get(roles.y) or (roles.y,))
    if isinstance(x, tuple):
        rest, z = (as_array(part) for part in x)
        with signal_words({'x': of_x[1], 'y': of_y}):
            value = spec.fn(z, y, **options)
        with signal_words({'x': of_x[0], 'y': of_y, 'z': of_x[1]}):
            value += spec.conditional_fn(rest, y, z, **options)
    else:
        with signal_words({'x': of_x[0], 'y': of_y}):
            value = spec.fn(as_array(x), y, **options)
    return {'train_mi': value, 'test_eval_rows': 0, 'train_eval_rows': len(y)}


def _retention(dataset) -> Dict[str, Any]:
    """The share of the windows of the grid that the rows of a task keep, with the counts behind it. Rows passed
    in built already, and the rows that a shift moves, drop nothing, so 1.0 is the truthful share when the
    dataset carries none. Every result reports it, an estimate without a network included."""
    return retention_record(dataset.retention)


# The settings that read the critic's embedding of each side.
_READ_EMBEDDINGS = ('use_decoder', 'return_embeddings', 'track_embeddings', 'track_embedding_spectrum')


def run_training_task(task: Task) -> Dict[str, Any]:
    """Train the network of one task and return its measurements with its settings. A top-level function, so
    that a pool of workers can pickle it.

    The parts run in order: the seeds, the rows, the sizes of the inputs, then the network, its training and its
    result (:func:`_train`). A task whose estimator trains no network (``nmi.Estimator('ksg')``) returns its estimate
    after the sizes (:func:`_without_network`). A network whose training stops with a ``TrainingError`` is recorded
    as failed (:func:`_failed`), and the call goes on with its other networks. A chunk of a ladder with too few rows for
    its estimate is recorded without a value (:func:`_too_few_rows`), and the fit goes on with the other rungs. Any
    other exception stops the call. The message of a ``ValueError`` then names the estimate that it stops
    (:func:`_name_the_estimate`).
    """
    try:
        return _run(task)
    except ValueError as error:
        reason = str(error)
        _name_the_estimate(task, error)
        if isinstance(error, InsufficientDataError) and _one_of_several_chunks(task):
            return _too_few_rows(task, reason, str(error))
        raise


def _run(task: Task) -> Dict[str, Any]:
    """The parts of :func:`run_training_task`."""
    settings = task.settings
    task_seed, shift_seed = _seed_generators(task)
    device = get_device(settings.get('device'))
    dataset, rows = _dataset(task, device)
    sizes = _input_sizes(dataset, settings, task.rows.roles)
    if not trains_network(settings.get('estimator')):
        return {**_reported(settings), **_without_network(dataset, task), **_retention(dataset), IDENTITY_KEY: rows}
    result = _train(task, dataset, rows, sizes, device, task_seed, shift_seed)
    # The network, its optimiser and its decoders were local to _train, so their memory can be reclaimed now.
    free_memory(device)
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

    ``dataset_device`` and the compute device ``device`` choose the device of the data
    (:func:`neural_mi.devices.storage_device`). A term of a quantity selects its streams from the one plan of the quantity, whose rows every term
    shares (neural_mi/data/plan.py). The geometry of the rows goes into the settings (neural_mi/data/rows.py). The
    identity says which rows the task read, so that the terms of a difference can be checked against each other
    once they are all trained (quantity.combine_terms).
    """
    settings = task.settings
    dataset = task.rows.dataset(dataset_device=setting(settings, 'dataset_device'), device=device)
    if task.rows.plan.geometry() is not None:
        record_rows(settings, task.rows.plan.geometry())
    return dataset, dict(dataset.identity)


def _check_image_rows(side: str, name: str, encoder, shape: Tuple[int, ...], stream: Optional[str] = None) -> None:
    """Check rows of four axes (N, C, H, W) or more against the encoder of the library that embeds them. ``side`` is
    the side of the critic that the encoder embeds, ``'x'`` or ``'y'``, and ``name`` is the setting that names the
    encoder. ``stream`` is the stream of the call that gives the rows, the side itself when None. The encoder of X
    also embeds the third signal of a quantity of three signals, so the message names the signal of the rows.

    An encoder whose class has image_input reads rows of four axes. One that reads its input as a rectangle of known
    axes (needs_rectangular_input) and no image cannot guess them, so it refuses the rows. Any other encoder reads the
    H*W values of each channel as one window (models.embeddings._WindowEncoder), so the call warns and runs. The MLP
    reads rows of more than four axes as flat vectors. Every other encoder refuses them.
    """
    cls = encoder_class(str(encoder))
    own = 'encoder' if side == 'x' else 'encoder_y'
    stream = side if stream is None else stream
    if cls is not None and len(shape) > 4 and encoder != 'mlp':
        windows = "windows of shape (samples, channels, window)"
        images = "images of shape (samples, channels, height, width)"
        reads = images if cls.needs_image else windows if cls.needs_rectangular_input else f"{windows} and {images}"
        raise ValueError(
            f"Model({name}='{encoder}') reads {reads}. The rows of {signal_name(stream)} have the shape {shape}. "
            f"Model({own}='mlp') reads the values of each row as one flat row."
        )
    if cls is not None and cls.needs_rectangular_input and not cls.image_input:
        raise ValueError(
            f"Model({name}='{encoder}') reads no images. The rows of {signal_name(stream)} have the shape {shape}. "
            f"Model({own}='cnn2d') keeps their spatial structure. Model({own}='mlp') reads their C×H×W values as "
            f"one flat row."
        )
    if cls is None or not cls.image_input:
        warnings.warn(
            f"Model({name}='{encoder}') received 4-D input of shape {shape}. The encoder flattens the spatial "
            f"axes H and W. Model({own}='cnn2d') keeps them for data with a spatial structure.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def _flat_size(rows) -> int:
    """The number of the values of one row, over all its axes."""
    return rows.shape[1:].numel()


def _input_sizes(dataset, settings: Dict[str, Any], roles: Roles = PAIR) -> Dict[str, Any]:
    """The sizes of the inputs of the network: the channels and the flat size of each side (:func:`_flat_size`), and
    the height and the width of an image. The critic and its saved file read them beside the settings.

    The rows of four axes or more of each signal are checked against the encoder of the library that embeds them
    (:func:`_check_image_rows`). ``roles`` names the streams of the call that the term reads as X and as Y, so that
    a message names the signal of the rows. The encoder of X embeds every part of X.
    """
    sizes: Dict[str, Any] = {}
    encoders = library_encoders(settings)

    def check(side: str, stream: str, rows) -> None:
        if rows.ndim >= 4 and side in encoders:
            _check_image_rows(side, *encoders[side], tuple(rows.shape), stream=stream)

    if isinstance(dataset.x_data, tuple):
        # The X of the joint term of a difference is a pair of rows (BranchedEncoder), so each size is a pair.
        for stream, part in zip(roles.x, dataset.x_data):
            check('x', stream, part)
        sizes['n_channels_x'] = tuple(part.shape[1] for part in dataset.x_data)
        sizes['input_dim_x'] = tuple(_flat_size(part) for part in dataset.x_data)
        if any(part.ndim == 4 for part in dataset.x_data):
            # The height and the width of each part that is an image, and None for a part that is none.
            sizes['input_height_x'] = tuple(part.shape[2] if part.ndim == 4 else None for part in dataset.x_data)
            sizes['input_width_x'] = tuple(part.shape[3] if part.ndim == 4 else None for part in dataset.x_data)
    elif dataset.x_data is not None and hasattr(dataset.x_data, 'shape'):
        _x = dataset.x_data
        check('x', roles.x[0], _x)
        sizes['n_channels_x'] = _x.shape[1]
        sizes['input_dim_x'] = _flat_size(_x)
        if _x.ndim == 4:
            sizes['input_height_x'] = _x.shape[2]
            sizes['input_width_x'] = _x.shape[3]

    if dataset.y_data is not None and hasattr(dataset.y_data, 'shape'):
        _y = dataset.y_data
        check('y', roles.y, _y)
        sizes['n_channels_y'] = _y.shape[1]
        sizes['input_dim_y'] = _flat_size(_y)
        if _y.ndim == 4:
            sizes['input_height_y'] = _y.shape[2]
            sizes['input_width_y'] = _y.shape[3]
    return sizes


def _train(task: Task, dataset, rows, sizes: Dict[str, Any], device, task_seed, shift_seed) -> Dict[str, Any]:
    """Build the network of the task with its trainer, train it and return its result.

    ``Task.time_steps`` times training steps instead of training. The result holds the settings of the task, the
    measurements of the run (:meth:`neural_mi.training.trainer.Trainer.train`), the identity of its rows and their
    retention. A task that keeps its network (``Task.keep_trained``) adds the record of its training run with the
    trainer under ``TRAINED_KEY``.
    """
    settings = task.settings
    _scale_inputs(task)
    # What builds the network: the settings, the sizes of the inputs and whether the task is a term of a quantity of
    # several terms, and the streams that it reads as X and as Y. A saved network keeps the same
    # (models.io.save_network). It names the signals behind each stream, for rows built from several series.
    roles = task.rows.roles
    architecture = {**settings, **sizes, 'difference_term': task.term, 'streams_x': roles.x, 'stream_y': roles.y,
                    '_signals': task.rows.plan.signals or {}}
    critic = _critic(settings, architecture, dataset)
    decoder_x, decoder_y = (_decoders(critic, dataset, settings, sizes) if setting(settings, 'use_decoder')
                            else (None, None))
    trainer = _trainer(critic, decoder_x, decoder_y, settings, device, task_seed, shift_seed)
    if task.time_steps:
        # neural_mi.analysis.runner.choose_device times this network's training steps instead of training it. A
        # timed step holds the rows that a training step holds: batch_size rows, and at most the training rows. The
        # timing takes no more steps than the networks of its list train together (Task.n_networks).
        n_train = len(dataset) - held_out_rows(len(dataset), setting(settings, 'train_fraction'))
        batch_size = max(1, min(settings['batch_size'], n_train))
        steps_per_epoch = n_training_batches(n_train, batch_size)
        trained = steps_per_epoch * setting(settings, 'max_epochs') * task.n_networks
        return {'seconds_per_step': trainer.seconds_per_step(dataset, batch_size, most=trained),
                'steps_per_epoch': steps_per_epoch}
    try:
        # The trainer reads every setting of the task from its settings, with the defaults of the schema.
        run = trainer.train(dataset, settings)
    except TrainingError as error:
        return _failed(task, error, dataset, rows)
    results = run.results
    results['device'] = str(device)
    # Save the best epoch's network with what rebuilding it needs, under a name
    # that carries the labels identifying this network within the call.
    if settings.get('save_best_model_path'):
        results['model_path'] = save_network(trainer.model, architecture, ARCHITECTURE_KEYS, task.labels)
    if setting(settings, 'return_embeddings'):
        results.update(_embeddings(trainer.model, run, settings, device))
    result = {**_reported(settings), **results, IDENTITY_KEY: rows}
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
    # windowing happened here or in engine.run.
    result.update(_retention(dataset))
    return result


def _scale_inputs(task: Task) -> None:
    """Record in the settings which inputs the encoders scale (Model(use_input_scaling=...)): each part of X and Y as
    the stream behind it decides. The record goes with the network, so that it rebuilds the same way
    (data.processors.side_scaling)."""
    settings, rows = task.settings, task.rows
    if rows.plan.kinds is not None:
        # Rows built from several series, such as the histories of transfer entropy, scale as the
        # kinds of their groups ask, which the plan carries.
        settings['_scaled_streams'] = scaled_streams(settings, rows.plan.kinds)
    elif '_scaled_streams' not in settings:
        # A task that no call prepared reads the records of its plan (data.plan.Stream).
        settings['_scaled_streams'] = scaled_streams(settings, {name: stream_kind_of(s.processor, s.params)
                                                            for name, s in rows.plan.streams.items()})
    settings['input_scaling_x'], settings['input_scaling_y'] = side_scaling(settings, rows.roles.x, rows.roles.y)


def _critic(settings: Dict[str, Any], architecture: Dict[str, Any], dataset):
    """The critic that ``critic`` names, built from ``architecture`` under the seed of the task.

    A custom critic is the caller's recipe, built here like every other critic (build_critic). Decoders, returned
    and tracked embeddings and the spectrum of the embeddings read the critic's embedding of each side. A critic
    without one (:func:`neural_mi.models.critics.embeds_each_side`) cannot serve them, and the call stops before the
    training when a setting asks for them.
    """
    critic = build_critic(setting(settings, 'critic'), architecture)
    stopped = try_inherited_embeddings(critic, *_two_rows(critic, dataset))
    if not embeds_each_side(critic):
        _wanted = [setting_with(name, setting(settings, name)) for name in _READ_EMBEDDINGS if setting(settings, name)]
        if _wanted:
            raise ValueError(
                f"{listed_as(_wanted)} {'needs' if len(_wanted) == 1 else 'need'} the embedding of each side from "
                f"the critic. This critic gives none. Model(critic='concat') scores the pair without embedding "
                f"either side. {OWN_EMBEDDINGS}"
                + ("" if stopped is None else f" {stopped}")
                + " Model(critic='separable') and Model(critic='hybrid') give embeddings as well."
            )
    return critic


def _two_rows(critic, dataset):
    """Two rows of X and of Y on the device of the critic, for a look at what the critic gives before it trains."""
    device = next((weight.device for weight in critic.parameters()), None)
    return tuple(to_device(side, device) for side in dataset[torch.arange(min(2, len(dataset)))])


def _decoders(critic, dataset, settings: Dict[str, Any], sizes: Dict[str, Any]):
    """The decoders of ``use_decoder=True``, one for each side.

    A decoder rebuilds each side from the critic's embedding of it, at the size that the critic gives, read on two
    rows. Each decoder follows the encoder of its side. Y takes the setting of X where its own is unset, as the
    encoders do (models/factory.py, build_critic).
    """
    _size_x, _size_y = side_embedding_sizes(critic, *_two_rows(critic, dataset))

    for _key in ('hidden_dim', 'hidden_dim_y'):
        if isinstance(settings.get(_key), list):
            raise ValueError(
                f"Model(use_decoder=True) needs one hidden width, because a decoder takes one width. "
                f"Model({_key}=...) is the list {settings[_key]}. Pass an int."
            )

    _encoders = side_encoders(settings)
    _side = {
        'x': (_encoders['x'].name, _encoders['x'].custom, setting(settings, 'hidden_dim'),
              setting(settings, 'n_layers')),
        'y': (_encoders['y'].name, _encoders['y'].custom,
              setting_of_y(settings, 'hidden_dim'), setting_of_y(settings, 'n_layers')),
    }

    def _decoder(side, n_channels, input_dim, activation, embedding_dim, height=None, width=None):
        _model, _custom, _hidden, _layers = _side[side]
        return build_decoder(
            # A custom encoder has no decoder of its own, and a name that no decoder is built for says so.
            encoder=f'{CUSTOM_ENCODER_PREFIX}{_custom.__name__}' if _custom is not None else _model,
            embedding_dim=embedding_dim,
            hidden_dim=_hidden,
            n_channels=n_channels,
            window_size=max(1, input_dim // n_channels),
            n_layers=_layers,
            output_activation=activation,
            kernel_size=setting(settings, 'kernel_size'),
            n_heads=setting(settings, 'n_heads'),
            height=height,
            width=width,
            dropout=setting(settings, 'dropout'),
            activation=setting(settings, 'activation'),
        )

    # A pair X (the joint term of a difference) is reconstructed part by
    # part, each by a decoder of its own shape.
    _act_x = setting(settings, 'decoder_output_activation_x')
    if isinstance(sizes['n_channels_x'], tuple):
        _no_image = (None,) * len(sizes['n_channels_x'])
        decoder_x = PairDecoder([_decoder('x', c, d, _act_x, _size_x, h, w)
                                 for c, d, h, w in zip(sizes['n_channels_x'], sizes['input_dim_x'],
                                                       sizes.get('input_height_x', _no_image),
                                                       sizes.get('input_width_x', _no_image))])
    else:
        decoder_x = _decoder('x', sizes['n_channels_x'], sizes['input_dim_x'], _act_x, _size_x,
                             sizes.get('input_height_x'), sizes.get('input_width_x'))
    # Always build a dedicated decoder_y -- X and Y may differ in n_channels/
    # window_size/activation even when use_shared_encoder=True.
    decoder_y = _decoder('y', sizes['n_channels_y'], sizes['input_dim_y'],
                         setting(settings, 'decoder_output_activation_y'), _size_y,
                         sizes.get('input_height_y'), sizes.get('input_width_y'))
    logger.debug(
        f"Built decoder_x ({type(decoder_x).__name__}) and decoder_y ({type(decoder_y).__name__}) "
        f"for use_decoder=True."
    )
    return decoder_x, decoder_y


def _trainer(critic, decoder_x, decoder_y, settings: Dict[str, Any], device, task_seed, shift_seed) -> Trainer:
    """The trainer of the critic and its decoders, with the optimiser and the scheduler that the settings ask for.

    The trainer draws the split and the evaluated rows from ``task_seed`` and the shifts of the rows from
    ``shift_seed``. Each side augments its rows with its own augmentation settings, or with the shared ones where
    its own are None. ``{}`` asks for no augmentation.
    """
    optimizer, scheduler = build_optimizer_and_scheduler(settings, critic, decoder_x=decoder_x, decoder_y=decoder_y)
    _aug_shared = setting(settings, 'augmentation_params')
    _aug_x = settings.get('augmentation_params_x')
    _aug_y = settings.get('augmentation_params_y')
    return Trainer(
        model=critic.to(device),
        estimator_fn=ESTIMATORS[settings['estimator']].fn,
        optimizer=optimizer,
        device=device,
        use_variational=setting(settings, 'use_variational'),
        mi_weight=setting(settings, 'mi_weight'),
        estimator_options=options_in(settings),
        custom_smoothing_fn=settings.get('custom_smoothing_fn'),
        embedding_whitening_method=setting(settings, 'embedding_whitening_method'),
        max_gradient_norm=setting(settings, 'max_gradient_norm'),
        decoder_x=decoder_x,
        decoder_y=decoder_y,
        reconstruction_weight_x=reconstruction_weight_of(settings, 'x'),
        reconstruction_weight_y=reconstruction_weight_of(settings, 'y'),
        decoder_output_activation_x=setting(settings, 'decoder_output_activation_x'),
        decoder_output_activation_y=setting(settings, 'decoder_output_activation_y'),
        use_mixed_precision=setting(settings, 'use_mixed_precision'),
        augmentation_params_x=_aug_x if _aug_x is not None else _aug_shared,
        augmentation_params_y=_aug_y if _aug_y is not None else _aug_shared,
        scheduler=scheduler,
        split_seed=task_seed,
        shift_seed=shift_seed,
    )


def _one_of_several_chunks(task: Task) -> bool:
    """Whether the rows of the task are one of the chunks into which a ladder cuts the rows of the call. The one chunk
    at gamma=1 has every row of the call."""
    return task.labels.get('n_chunks', 1) > 1


def _name_the_estimate(task: Task, error: ValueError) -> None:
    """Put the labels of the task in front of the message of ``error``, so that the message says which estimate of
    the call it stops. A chunk of a ladder has fewer rows than the call, so the message of a chunk names the setting
    that gives it more rows. A call of one estimate has no label, so its message stays as it is."""
    if not task.labels:
        return
    advice = (" Smaller values of Rigorous(n_chunks=...) give each chunk more rows."
              if _one_of_several_chunks(task) else '')
    error.args = (f"The estimate of {values_text(task.labels)} cannot be made. {error}{advice}",)


def _failed(task: Task, error: TrainingError, dataset, rows) -> Dict[str, Any]:
    """The result of a network whose training stopped with ``error``: NaN as its ``train_mi``, with the message of
    the error as ``training_error``.

    A warning (:class:`neural_mi.exceptions.TrainingFailedWarning`) names the network by the labels that tell it
    apart within its call (``Task.labels``) and gives the cause. A summary over repeats counts the network as
    failed, and a ladder leaves its rung out.
    """
    labels = values_text(task.labels)
    named = f"The network of {labels}" if labels else "The network"
    warnings.warn(
        f"{named} failed to train. {error} Its result records train_mi as NaN and the message as "
        f"training_error. The call goes on with its other networks.",
        TrainingFailedWarning, stacklevel=user_stacklevel(),
    )
    return {**_reported(task.settings), 'train_mi': float('nan'), 'training_error': str(error), IDENTITY_KEY: rows,
            **_retention(dataset)}


def _too_few_rows(task: Task, reason: str, refusal: str) -> Dict[str, Any]:
    """The result of a chunk of a ladder with too few rows for its estimate: NaN as its ``train_mi``, with the
    ``reason`` as ``training_error``.

    The fit of the ladder leaves the rung out and gives one warning for all such rungs
    (:func:`neural_mi.analysis.ladder.fit_ladder`), so a chunk gives no warning of its own. ``refusal`` is the message
    that names the estimate (``REFUSAL_KEY``).
    """
    return {**_reported(task.settings), 'train_mi': float('nan'), 'training_error': reason, REFUSAL_KEY: refusal}


def _embeddings(model, run, settings: Dict[str, Any], device) -> Dict[str, Any]:
    """The embeddings of every row by the trained network (``return_embeddings``), rotated when asked.

    The rows are those of the whole dataset in their order, with no cap and no shuffle, so that the arrays align
    row for row with the caller's data. They are the rows that evaluation read (TrainingRun): after a shift the
    rows of the dataset hold the windows of the last shift drawn, not the rows that the network was scored on.
    """
    all_x, all_y = run.x, run.y
    model.eval()
    # all_x may be a plain tensor or a tuple (BranchedEncoder's
    # pair, the joint term of a difference).
    is_tuple = isinstance(all_x, tuple)
    n = (all_x[0] if is_tuple else all_x).shape[0]
    zx_parts, zy_parts = [], []
    with torch.no_grad():
        for start in range(0, n, EMBEDDING_BATCH):
            end = min(start + EMBEDDING_BATCH, n)
            x_batch = (tuple(t[start:end].to(device) for t in all_x) if is_tuple
                       else all_x[start:end].to(device))
            zx, zy = model.get_embeddings(x_batch, all_y[start:end].to(device))
            zx_parts.append(zx.detach().cpu())
            zy_parts.append(zy.detach().cpu())
    out = {'embeddings_x': torch.cat(zx_parts, dim=0).numpy(), 'embeddings_y': torch.cat(zy_parts, dim=0).numpy()}
    logger.debug(f"Extracted embeddings for all {n} samples in original order "
                 f"(shape: {out['embeddings_x'].shape}).")
    if setting(settings, 'return_rotated_embeddings'):
        whitening = setting(settings, 'embedding_whitening_method')
        rotation = compute_cross_covariance_rotation(out['embeddings_x'], out['embeddings_y'],
                                                     embedding_whitening_method=whitening)
        out['embeddings_x_rotated'] = rotation['zx_rotated']
        out['embeddings_y_rotated'] = rotation['zy_rotated']
        out['embeddings_rotation_singular_values'] = rotation['singular_values']
        if setting(settings, 'return_rotation_matrices'):
            out['embeddings_rotation_x'] = rotation['rotation_x']
            out['embeddings_rotation_y'] = rotation['rotation_y']
        logger.debug("Computed rotated embeddings (embedding_whitening_method=%r).", whitening)
    return out


