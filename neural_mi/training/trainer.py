# neural_mi/training/trainer.py
"""Handles the training and evaluation of critic models for MI estimation.

This module provides the `Trainer` class. It trains a critic model, evaluates it
after each epoch, stops early and leaves the network of the best epoch loaded.
"""
import warnings
import torch
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from tqdm.auto import tqdm
from typing import Dict, Any, Tuple, Optional, List, Callable, Mapping, Union
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
import copy
import contextlib
import time
from dataclasses import dataclass

from neural_mi.data.dataset import RowsDataset
from neural_mi.data.rows import row_geometry
from neural_mi.defaults import default_of, setting
from neural_mi.devices import synchronize
from neural_mi.models.critics import batch_size_of
from neural_mi.messages import in_worker, logger, user_stacklevel
from neural_mi.exceptions import TrainingError
from neural_mi.units import mi_report_units
from neural_mi.training.epochs import (EvalRows, Reading, band_floor, choose_epoch, conservative_epoch, diagnose,
                                       standard_error, top_band)
from neural_mi.training.spectrum import (compute_cross_covariance_rotation, compute_cross_covariance_spectrum,
                                         compute_spectral_metrics)
from neural_mi.training.augmentations import apply_augmentations
from neural_mi.training.split import (blocks_note, blocks_of, check_training_rows, evaluated_rows, split_rows,
                                      subset_rows, training_batches)
from neural_mi.models.critics import embeds_each_side, fit_input_scaling, has_input_scaling, read_by_encoders
from neural_mi.estimators import ESTIMATORS

def to_device(x, device):
    """``.to(device)``, mapped over each element if x is a tuple."""
    if isinstance(x, tuple):
        return tuple(t.to(device) for t in x)
    return x.to(device)


def _capped_batch_size(batch_size: int, n_train: int) -> int:
    """``batch_size``, capped with a warning to the ``n_train`` training rows."""
    if batch_size > n_train > 0:
        # Say so instead of capping silently. Batch size sets how many
        # contrastive samples each estimate is scored against, so raising it
        # is the standard response to an estimate that looks bounded -- and
        # above n_train that response does nothing at all. Naming the real
        # constraint here is what stops a user tuning a knob that cannot
        # move.
        warnings.warn(
            f"Training(batch_size={batch_size}) exceeds the {n_train} training rows, so a batch holds "
            f"{n_train}. The batch size sets how many negatives each training step sees. A batch cannot hold "
            f"more rows than the training set. A longer recording, a smaller window_size or a smaller step_size "
            f"gives more training rows and allows larger batches.",
            UserWarning, stacklevel=user_stacklevel(),
        )
        batch_size = n_train
    return batch_size


def _why_nan(n_held_out: int, *rows) -> str:
    """Why every held-out MI of a run is NaN, for the message that stops the run: too few held-out rows, ``rows``
    that hold values that are not finite, or a training that diverged."""
    if n_held_out < 2:
        return (f"The split holds out {n_held_out} {'row' if n_held_out == 1 else 'rows'}, fewer than the 2 that a "
                f"held-out MI needs.")
    tensors = [part for side in rows for part in (side if isinstance(side, (tuple, list)) else (side,))]
    if any(torch.is_tensor(t) and t.is_floating_point() and not torch.isfinite(t).all() for t in tensors):
        return "The rows hold values that are not finite numbers."
    return ("Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for "
            "example exploding gradients or channels without variance.")


def _count_nan(mi_nats: float, nan_count: int, epoch: int, max_nan_epochs: int, why) -> int:
    """The number of consecutive epochs up to ``epoch`` whose held-out value is NaN. An epoch with a NaN value warns,
    and the run stops with a ``TrainingError`` when the count reaches ``max_nan_epochs``. ``why`` gives the reason
    that the message of the stop names (:func:`_why_nan`)."""
    if not np.isnan(mi_nats):
        return 0
    nan_count += 1
    if nan_count >= max_nan_epochs:
        raise TrainingError(
            f"Training stopped after {nan_count} consecutive NaN values of the held-out MI (epochs "
            f"{epoch + 1 - nan_count} to {epoch}), the limit of Training(max_nan_epochs={max_nan_epochs}). "
            f"{why()}"
        )
    warnings.warn(
        f"NaN MI detected at epoch {epoch} (consecutive NaN streak: "
        f"{nan_count} of Training(max_nan_epochs={max_nan_epochs})). This epoch will be skipped for early stopping. "
        f"If this persists, check the data and the settings of nmi.Training, such as learning_rate.",
        UserWarning, stacklevel=user_stacklevel()
    )
    return nan_count


def _step_scheduler(scheduler, mi_nats: float) -> None:
    """Step the scheduler of the learning rate after an epoch. ``ReduceLROnPlateau`` steps on the held-out value of
    the epoch and skips an epoch whose value is NaN."""
    if isinstance(scheduler, ReduceLROnPlateau):
        if not np.isnan(mi_nats):
            scheduler.step(mi_nats)
    else:
        scheduler.step()


def _rows_in_order(indices) -> torch.Tensor:
    """The given row indices in their order, as a ``torch.long`` tensor on the CPU."""
    return torch.as_tensor(indices, dtype=torch.long)


def _sorted_indices(indices) -> torch.Tensor:
    """The given row indices in ascending order, as a ``torch.long`` tensor on the CPU."""
    return torch.as_tensor(np.sort(np.asarray(indices)), device='cpu', dtype=torch.long)


def _index_batch(x, idx):
    """Index the leading (sample) dim of x by idx (an int array/tensor or a
    slice), mapped over each element if x is a tuple."""
    if isinstance(x, tuple):
        return tuple(t[idx] for t in x)
    return x[idx]


def _detach_clone(x):
    """``.detach().clone()``, mapped over each element if x is a tuple
    (the pair a difference's joint term reads)."""
    if isinstance(x, tuple):
        return tuple(t.detach().clone() for t in x)
    return x.detach().clone()


class _Checkpoints:
    """Copies of the networks at every epoch that can still turn out to be one that is evaluated: the peak of the
    held-out curve smoothed after training, the first epoch to reach a threshold below it (epoch_selection_method
    'plateau_start', peak_fraction < 1, the band's first epoch), and the band's last epoch (epochs.top_band).

    An epoch's smoothed value depends on up to ``reach`` epochs after it. Once it is final, the epoch is kept if it
    beats every earlier final epoch (the first epoch to reach any threshold always does). Otherwise it is kept, in
    place of the epoch kept before it on the same grounds, if it lies within ``band_within_se`` standard errors of the top
    so far. The band's last epoch comes at or after the top, where the top no longer moves, so it is the last epoch
    kept on these grounds. A new top drops the copy. A custom smoothing function has no known reach
    (``reach=None``), so every epoch is kept.

    The smoothed values of the epochs around a NaN are open until training ends, and one of them can be the top. Every
    epoch is therefore kept once the curve holds a NaN.
    """

    def __init__(self, smooth: Callable[[List[float]], np.ndarray], reach: Optional[int], curve_median_window: int,
                 n_rows: int, band_within_se: float):
        self.smooth, self.reach, self.curve_median_window = smooth, reach, curve_median_window
        self.n_rows, self.band_within_se = n_rows, band_within_se
        self.states: Dict[int, Any] = {}
        self._record, self._band_ep, self._n_final = -np.inf, None, 0

    def keep(self, epoch: int, state: Dict[str, Any], history: List[float]) -> None:
        """Keep a copy of ``state``, the networks after ``epoch`` (:meth:`Trainer.state`), and drop the copies of the
        epochs that just became final when they can no longer be evaluated. ``history`` is the held-out curve up to
        ``epoch``. The median filter starts once the curve has ``curve_median_window`` epochs, so the first epochs can
        become final together."""
        self.states[epoch] = copy.deepcopy(state)
        if self.reach is None or len(history) < self.curve_median_window or np.isnan(history).any():
            return
        for final in range(self._n_final, epoch - self.reach + 1):
            self._n_final = final + 1
            value = self.smooth(history)[final]
            if value >= band_floor(self._record, self.n_rows, self.band_within_se):
                # A new top, or the latest epoch within band_within_se standard errors of the top so far.
                if self._band_ep is not None:
                    del self.states[self._band_ep]
                if value > self._record:
                    self._record, self._band_ep = value, None
                else:
                    self._band_ep = final
            else:
                del self.states[final]

    def __getitem__(self, epoch: int) -> Dict[str, Any]:
        return self.states[epoch]


# The rows whose embeddings are kept at every epoch when track_embeddings is True.
_TRACKED_ROWS = 512


class _EmbeddingTracker:
    """The embeddings of the first ``n_rows`` rows at every epoch (``track_embeddings``), for an animation after
    training, and their rotation onto the axes of the cross-covariance of the two sides.

    With ``rotate`` the history is rotated: at every epoch with ``per_epoch`` (``rotate_each_epoch``),
    else once, with the rotation of the best epoch applied to every epoch, so that the axes stay the same across
    epochs. The entries of the rotation (``embedding_history_rotation_*``) have one value for each epoch in the first
    case and one in the second. ``matrices`` also returns the rotations (``return_rotation_matrices``).
    ``embedding_whitening_method`` normalises the embeddings before the rotation
    (:func:`neural_mi.training.spectrum.cross_covariance_svd`).
    """

    def __init__(self, n_rows: int, batch_size: int, rotate: bool, per_epoch: bool, matrices: bool,
                 embedding_whitening_method: str):
        self.n_rows, self.batch_size = n_rows, batch_size
        self.embedding_whitening_method = embedding_whitening_method
        self.rotate, self.per_epoch, self.matrices = rotate, per_epoch, matrices
        self.rows = np.arange(n_rows)
        self.x, self.y = [], []
        self.x_rotated, self.y_rotated, self.singular_values = [], [], []
        self.rotation_x, self.rotation_y = [], []

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], n_rows: int, batch_size: int,
                      embedding_whitening_method: str) -> Optional['_EmbeddingTracker']:
        """The tracker that ``track_embeddings`` asks for over the ``n_rows`` rows of a task, or None when it asks for
        none. The tracked rows are always the FIRST rows, so that the labels of the user align with the order of the
        data."""
        track_embeddings = setting(settings, 'track_embeddings')
        n_tracked = subset_rows(track_embeddings, n_rows, _TRACKED_ROWS)
        if track_embeddings == 'full' or (isinstance(track_embeddings, float) and track_embeddings == 1.0):
            warnings.warn(
                f"Output(track_embeddings={track_embeddings!r}) stores the embeddings of all {n_rows} rows at "
                f"every epoch. The embeddings of X and of Y take {n_rows} × (embedding_dim + embedding_dim_y) × "
                f"max_epochs × 4 bytes. A whole number, as in Output(track_embeddings=512), tracks the first rows "
                f"only.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        if n_tracked == 0:
            return None
        # The trainer rotates the history, so it has work only when embeddings are tracked. The final embeddings
        # are rotated after training (analysis/task.py) whether or not they were tracked, and the call warns up front
        # about a rotation setting that nothing uses. A critic without an embedding of each side has none to track,
        # which analysis/task.py says before it trains.
        return cls(n_tracked, batch_size, bool(setting(settings, 'return_rotated_embeddings')),
                   setting(settings, 'rotate_each_epoch'), setting(settings, 'return_rotation_matrices'),
                   embedding_whitening_method)

    def record(self, model: nn.Module, x_source, y_source, device: torch.device) -> None:
        """Keep the embeddings of the tracked rows by the network as it is after an epoch, in batches."""
        zx, zy = [], []
        for start in range(0, self.n_rows, self.batch_size):
            rows = self.rows[start:start + self.batch_size]
            xb = to_device(_index_batch(x_source, rows), device)
            yb = y_source[rows, ...].to(device)
            zx_b, zy_b = model.get_embeddings(xb, yb)
            zx.append(zx_b.cpu().numpy())
            zy.append(zy_b.cpu().numpy())
        self.x.append(np.concatenate(zx, axis=0))
        self.y.append(np.concatenate(zy, axis=0))
        if self.rotate and self.per_epoch:
            rotation = compute_cross_covariance_rotation(
                self.x[-1], self.y[-1], embedding_whitening_method=self.embedding_whitening_method)
            self.x_rotated.append(rotation['zx_rotated'])
            self.y_rotated.append(rotation['zy_rotated'])
            self.singular_values.append(rotation['singular_values'])
            if self.matrices:
                self.rotation_x.append(rotation['rotation_x'])
                self.rotation_y.append(rotation['rotation_y'])

    def results(self, best_epoch: int) -> Dict[str, Any]:
        """The history of the embeddings as the result of a run reports it, rotated when asked."""
        out = {'embedding_history_x': self.x, 'embedding_history_y': self.y}
        if not self.rotate:
            return out
        if self.per_epoch:
            # Per-epoch mode: rotation already computed at every epoch.
            out.update(embedding_history_x_rotated=self.x_rotated, embedding_history_y_rotated=self.y_rotated,
                       embedding_history_rotation_singular_values=self.singular_values)
            if self.matrices:
                out.update(embedding_history_rotation_x=self.rotation_x, embedding_history_rotation_y=self.rotation_y)
            return out
        # Global mode: derive one rotation from the best epoch's stored embeddings (best_epoch indexes into the
        # history since both sides are kept every epoch), then apply it uniformly to every epoch's history so the
        # coordinate system is consistent across epochs.
        ref = min(best_epoch, len(self.x) - 1)
        rotation = compute_cross_covariance_rotation(
            self.x[ref], self.y[ref], embedding_whitening_method=self.embedding_whitening_method)
        U, V = rotation['rotation_x'], rotation['rotation_y']
        for zx, zy in zip(self.x, self.y):
            self.x_rotated.append((zx - zx.mean(axis=0, keepdims=True)) @ U)
            self.y_rotated.append((zy - zy.mean(axis=0, keepdims=True)) @ V)
        out.update(embedding_history_x_rotated=self.x_rotated, embedding_history_y_rotated=self.y_rotated,
                   embedding_history_rotation_singular_values=rotation['singular_values'])
        if self.matrices:
            out.update(embedding_history_rotation_x=U, embedding_history_rotation_y=V)
        return out


@dataclass
class TrainingRun:
    """What :meth:`Trainer.train` returns: the measurements of a run and the rows that its network was evaluated
    on.

    ``results`` holds the measurements that the result of a task reports. ``x`` and ``y`` are the rows that
    evaluation read. When the training rows moved between epochs (``use_random_window_offset``), they are a copy of the
    rows as they were before training. Otherwise they are the rows of the dataset. ``estimate_rows`` indexes the
    training rows behind the reported estimate (``train_eval_rows``) in ``x`` and ``y``, in the order in which
    evaluation read them. ``estimate_state`` is the state of the networks
    at the epoch of the reported estimate (:meth:`Trainer.state`) when the run left the networks of another epoch
    loaded, else None. A run leaves the networks of the best epoch loaded, and ``peak_fraction`` below 1 can read
    the estimate at an earlier epoch. ``trainer`` is the trainer itself when the task keeps its network
    (``Task.keep_trained``). ``coding_precision()`` keeps it to evaluate the network of the estimate again on
    corrupted copies of the rows behind its estimate.
    """
    results: Dict[str, Any]
    x: Any
    y: Any
    estimate_rows: Any = None
    estimate_state: Optional[Dict[str, Any]] = None
    trainer: Optional['Trainer'] = None


class Trainer:
    """Manages the training loop for a critic model.

    The Trainer class encapsulates the logic for training a critic model to
    estimate mutual information. It handles data splitting, batching, epoch
    iteration, loss calculation, backpropagation, and model evaluation.

    It stops early on a smoothed validation MI score. It keeps copies of the
    network in memory and leaves the network of the best epoch loaded. The task
    writes that network to a file (``Output(save_best_model_path=...)``).
    """
    def __init__(self, model: nn.Module, estimator_fn: Callable, optimizer: torch.optim.Optimizer,
                 device: torch.device, use_variational: bool = default_of('use_variational'), mi_weight: float = default_of('mi_weight'),
                 estimator_options: Optional[Dict[str, Any]] = None,
                 custom_smoothing_fn: Optional[Callable] = None,
                 embedding_whitening_method: str = default_of('embedding_whitening_method'),
                 max_gradient_norm: Optional[float] = default_of('max_gradient_norm'),
                 decoder_x: Optional[nn.Module] = None,
                 decoder_y: Optional[nn.Module] = None,
                 reconstruction_weight_x: float = default_of('reconstruction_weight'),
                 reconstruction_weight_y: float = default_of('reconstruction_weight'),
                 decoder_output_activation_x: str = default_of('decoder_output_activation_x'),
                 decoder_output_activation_y: str = default_of('decoder_output_activation_y'),
                 use_mixed_precision: Union[bool, str] = default_of('use_mixed_precision'),
                 augmentation_params_x: Optional[Dict[str, Any]] = None,
                 augmentation_params_y: Optional[Dict[str, Any]] = None,
                 scheduler: Optional[Any] = None, split_seed: Optional[int] = None,
                 shift_seed: Optional[int] = None):
        """The trainer of the critic ``model``.

        Parameters
        ----------
        model : nn.Module
            The critic model to be trained.
        estimator_fn : Callable
            A function that takes the critic's score matrix and returns a scalar
            MI estimate.
        optimizer : torch.optim.Optimizer
            The optimizer to use for training (e.g., Adam).
        device : torch.device
            The device (CPU or GPU) on which to perform training.
        use_variational : bool, optional
            If True, the trainer will expect the model to return a KL divergence
            loss term, which will be incorporated into the total loss.
            Defaults to False.
        mi_weight : float, optional
            Weight applied to the MI term in the variational loss:
            ``L = KL - mi_weight * MI``.  A large ``mi_weight`` (default 1024.0) causes
            MI maximisation to dominate while the KL term acts as a mild
            regulariser on the embedding distributions.  Decrease ``mi_weight``
            to increase the influence of the KL prior relative to MI.
            Only used when ``use_variational=True``.  Defaults to 1024.0.
        estimator_options : dict, optional
            The options of the estimator function, as keywords.
        custom_smoothing_fn : Callable, optional
            A custom function for smoothing the validation MI history, which takes
            a list of MI values and returns a smoothed array. If not provided, a default Gaussian + median filter will be used.
        embedding_whitening_method : {'std', 'zca', 'none'}, optional
            Normalization of the embeddings before the cross-covariance SVD behind
            both the spectral metrics and the rotated embeddings (see
            :func:`neural_mi.training.spectrum.cross_covariance_svd`). Defaults to 'std'.
        max_gradient_norm : float, optional
            If set, applies ``torch.nn.utils.clip_grad_norm_`` with this value as
            the maximum gradient norm after each backward pass, before the
            optimiser step.  Helps prevent gradient explosions with high learning
            rates or difficult distributions.  ``None`` disables clipping.
        decoder_x : nn.Module, optional
            Decoder module that reconstructs X from the X-embedding Z_X. With a linear output it reconstructs
            the values that the encoder of X reads (:func:`~neural_mi.models.critics.read_by_encoders`).
            When provided, a reconstruction term enters the objective inside the
            bottleneck bracket. Defaults to ``None`` (no decoder).
        decoder_y : nn.Module, optional
            Decoder module for Y. Defaults to ``None``.
        reconstruction_weight_x : float, optional
            What reconstructing X is worth *relative to the MI term*, so the
            coefficient it actually contributes with is ``mi_weight * reconstruction_weight_x``
            when ``use_variational`` and ``reconstruction_weight_x`` otherwise. Defaults
            to 0.001, so at the default ``mi_weight`` of 1024 a reconstruction enters
            the loss with an absolute coefficient near 1.
        reconstruction_weight_y : float, optional
            The same for Y. Defaults to 0.001.
        decoder_output_activation_x : str, optional
            Output activation of decoder_x: ``'linear'``, ``'sigmoid'``, or ``'softmax'``.
            When ``'softmax'``, NLL loss (equivalent to cross-entropy) is used instead of MSE.
            Defaults to ``'linear'``.
        decoder_output_activation_y : str, optional
            Output activation of decoder_y.  Same options as above.  Defaults to ``'linear'``.
        use_mixed_precision : bool or str, optional
            Mixed-precision (AMP) training.  ``'auto'`` (default) enables AMP when
            ``device.type == 'cuda'`` and is a no-op on CPU/MPS.  ``True`` enables
            explicitly.  It runs on CUDA only, and ``True`` on another device warns.
            ``False`` disables entirely.
        scheduler : torch.optim.lr_scheduler instance, optional
            A learning-rate scheduler, stepped at the end of each epoch.
            ``ReduceLROnPlateau`` is stepped with the held-out MI of the epoch as
            its metric. ``task.py`` builds it from the settings ``scheduler`` and
            ``scheduler_params`` of the call.
        split_seed : int, optional
            Seeds a generator of the run's own for the split, the evaluated rows
            and their subsampling. Runs given the same split_seed share all three,
            whatever else draws random numbers, which pairs the terms of a
            difference. Without it they come from NumPy's global state.
        shift_seed : int, optional
            Seeds the generator that the shifts of the rows are drawn from.
        """
        # The split, the evaluation rows and their subsampling are drawn from
        # self._rng: NumPy's global state, or a generator of its own that
        # train() seeds with split_seed.
        self._rng = np.random
        self.device, self.model = device, model.to(device)
        self.estimator_fn, self.optimizer = estimator_fn, optimizer
        # What the messages about a value may assume about its bound, read from the record of its function.
        self.estimator_spec = next((spec for spec in ESTIMATORS.values() if spec.fn is estimator_fn), None)
        self.use_variational, self.mi_weight = use_variational, mi_weight
        self.estimator_options = estimator_options if estimator_options is not None else {}
        self.custom_smoothing_fn = custom_smoothing_fn
        self.embedding_whitening_method = embedding_whitening_method
        self.max_gradient_norm = max_gradient_norm
        self.decoder_x = decoder_x.to(device) if decoder_x is not None else None
        self.decoder_y = decoder_y.to(device) if decoder_y is not None else None
        self.reconstruction_weight_x = reconstruction_weight_x if reconstruction_weight_x is not None else default_of('reconstruction_weight')
        self.reconstruction_weight_y = reconstruction_weight_y if reconstruction_weight_y is not None else default_of('reconstruction_weight')
        self.decoder_output_activation_x = decoder_output_activation_x or default_of('decoder_output_activation_x')
        self.decoder_output_activation_y = decoder_output_activation_y or default_of('decoder_output_activation_y')
        self.use_mixed_precision = use_mixed_precision
        self.aug_params_x = augmentation_params_x or {}
        self.aug_params_y = augmentation_params_y or {}
        self.scheduler, self.split_seed, self.shift_seed = scheduler, split_seed, shift_seed

    def train(self, dataset: RowsDataset, settings: Mapping[str, Any]) -> TrainingRun:
        """Train the critic on the rows of ``dataset`` and return the measurements of the run.

        ``settings`` is the resolved mapping of the task (:func:`neural_mi.defaults.base_settings`). A setting that
        it leaves out takes the default of the schema, as in a call. ``reference/PARAMETERS.md`` says what each
        setting does. The trainer reads the settings of the split (``split_method``, ``train_fraction``,
        ``n_test_blocks``, ``split_gap_fraction``, ``train_indices`` and ``test_indices``), of the loop
        (``max_epochs``, ``batch_size``, ``patience``, ``min_improvement_fraction``, ``max_nan_epochs`` and
        ``use_random_window_offset``), of the evaluation
        (``max_eval_rows``, ``train_eval_rows``, ``test_eval_rows`` and ``track_train_mi``), of the reported
        epoch (``epoch_selection_method``, ``peak_fraction``, ``curve_smoothing_sigma``, ``curve_median_window`` and the thresholds
        of the curve), of the embeddings (``track_embedding_spectrum``, ``track_embeddings``,
        ``return_rotated_embeddings``, ``rotate_each_epoch`` and ``return_rotation_matrices``) and of
        the report (``units`` and ``show_progress``). The geometry of the rows comes from the
        settings as well (:func:`neural_mi.data.rows.row_geometry`). With it the split warns when a training row
        and a held-out row share samples.

        The held-out rows are drawn once, right after the split, so every epoch scores the same rows. The trainer
        draws the split and the evaluated rows from the generator of its ``split_seed``, the shifts of the rows
        from the generator of its ``shift_seed``, and it steps its ``scheduler`` after each epoch
        (:class:`Trainer`).

        Returns
        -------
        TrainingRun
            The measurements of the run and the rows that evaluation read.
        """
        max_epochs = setting(settings, 'max_epochs')
        batch_size = setting(settings, 'batch_size')
        patience = setting(settings, 'patience')
        min_improvement_fraction = setting(settings, 'min_improvement_fraction')
        use_random_window_offset = setting(settings, 'use_random_window_offset')
        curve_smoothing_sigma = setting(settings, 'curve_smoothing_sigma')
        curve_median_window = setting(settings, 'curve_median_window')
        max_eval_rows = setting(settings, 'max_eval_rows')
        track_embedding_spectrum = setting(settings, 'track_embedding_spectrum')
        max_nan_epochs = setting(settings, 'max_nan_epochs')
        units = setting(settings, 'units')
        # The workers of a pool write to one line, so a training inside a worker shows no bar. The bar of the list that
        # the workers run shows in the process of the call (analysis.runner.run_tasks).
        show_progress = setting(settings, 'show_progress') and not in_worker()
        epoch_selection_method = setting(settings, 'epoch_selection_method')
        band_within_se = setting(settings, 'band_within_se')
        nats_to_bits, _ = mi_report_units(units=units)
        rows = row_geometry(settings)
        # A seed of the library lies below 2**31 already (neural_mi.seeds).
        self._rng = np.random.RandomState(int(self.split_seed)) if self.split_seed is not None else np.random

        # 1. The split and the rows that are evaluated (training/split.py). Both are drawn before anything else
        # draws from the generator of the run. Every epoch therefore scores the same rows, and the terms of a
        # difference (same split_seed) score the same rows whatever their other settings.
        train_idx, test_idx = split_rows(len(dataset), settings, rows, dataset.shifter, self._rng)
        check_training_rows(len(train_idx), len(dataset), setting(settings, 'train_fraction'))
        batch_size = _capped_batch_size(batch_size, len(train_idx))
        train_indices = _sorted_indices(train_idx)
        test_rows, train_rows, curve_rows = evaluated_rows(train_idx, test_idx, settings, rows, self._rng)
        tracker = _EmbeddingTracker.from_settings(settings, len(dataset), batch_size, self.embedding_whitening_method)

        # Shifting is a training-time augmentation only: evaluation always
        # reads a frozen, pre-shift snapshot of the data instead of whatever
        # the dataset currently holds. Training batches read the live,
        # currently-shifted rows of `dataset` below.
        shifter = dataset.shifter if use_random_window_offset else None
        if shifter is not None:
            x_source, y_source = _detach_clone(dataset.x_data), dataset.y_data.detach().clone()
            as_rows = _rows_in_order
        else:
            x_source, y_source = dataset.x_data, dataset.y_data
            as_rows = _sorted_indices
        test_eval, train_eval = as_rows(test_rows), as_rows(train_rows)
        curve_eval = as_rows(curve_rows) if curve_rows is not None else None
        # The shifts of the epochs are drawn from a generator of their own, seeded with shift_seed. A quantity built
        # as a difference of estimates, such as a conditional MI, trains one network for each term. With one shift_seed
        # every term moves its rows by the same offset at the same epoch, so the terms train on the same rows.
        shift_generator = None
        if self.shift_seed is not None:
            shift_generator = torch.Generator()
            shift_generator.manual_seed(int(self.shift_seed))

        if self.use_mixed_precision is True and self.device.type != 'cuda':
            warnings.warn(
                f"Training(use_mixed_precision=True) has no effect here. Mixed precision runs on a GPU of CUDA only, "
                f"and this training runs on the device '{self.device.type}'.",
                UserWarning, stacklevel=user_stacklevel())
        scaler = self._amp_scaler()
        history, train_history, metrics_tracked, best_mi, no_improve, nan_count = [], [], [], -float('inf'), 0, 0
        # Copies of the network at every epoch that can still turn out to be one that is evaluated (_Checkpoints).
        reach = None if self.custom_smoothing_fn else self._smoothing_reach(curve_smoothing_sigma, curve_median_window)
        states = _Checkpoints(lambda h: self._smooth(h, curve_smoothing_sigma, curve_median_window), reach, curve_median_window,
                              len(test_rows), band_within_se)
        epoch_iterator = tqdm(range(max_epochs), desc="Training", leave=False, disable=not show_progress)

        # Model(use_input_scaling=True): the scaling of every encoder's input
        # takes its statistics from the training rows, before the first epoch.
        if has_input_scaling(self.model):
            fit_input_scaling(self.model, _index_batch(x_source, train_indices), y_source[train_indices, ...])

        # 2. The epoch loop
        for epoch in epoch_iterator:
            self._train_mode()
            # Manual batching for efficiency and temporal shifting support
            order = train_indices[torch.randperm(train_indices.nelement())]
            for batch_idx in training_batches(order, batch_size):
                self._step(dataset, batch_idx, scaler)

            # Fast evaluation using safety chunking
            self._eval_mode()
            with torch.no_grad():
                mi_nats = self.evaluate(_index_batch(x_source, test_eval), y_source[test_eval, ...],
                                        max_eval_rows)
                if curve_eval is not None:
                    train_history.append(self.evaluate(_index_batch(x_source, curve_eval),
                                                       y_source[curve_eval, ...], max_eval_rows))
                # Per-epoch spectral history if requested (can be expensive, so optional)
                if track_embedding_spectrum:
                    metrics_tracked.append(self._extract_spectral_metrics(_index_batch(x_source, train_eval),
                                                                          y_source[train_eval, ...]))
                if tracker is not None:
                    tracker.record(self.model, x_source, y_source, self.device)

            nan_count = _count_nan(mi_nats, nan_count, epoch, max_nan_epochs,
                                   lambda: _why_nan(len(test_rows), x_source, y_source))
            history.append(mi_nats)
            states.keep(epoch, self.state(), history)

            smoothed_nats = self._smooth(history, curve_smoothing_sigma, curve_median_window)[-1]
            has_valid_baseline = not np.isinf(best_mi)
            improvement = (smoothed_nats - best_mi) / (abs(best_mi) + 1e-8) if has_valid_baseline else float('inf')

            # Data augmentation: the training rows' windows move by one offset,
            # the same for every stream (neural_mi/data/plan.py). Drawn from the
            # shared generator, so every term of a difference moves its rows by
            # the same offset at the same epoch.
            if shifter is not None:
                dataset.replace_rows(*shifter.windows_at(shifter.random_shift(shift_generator)))

            if show_progress:
                epoch_iterator.set_description(f"Training | MI: {mi_nats * nats_to_bits:.3f}")
            if self.scheduler is not None:
                _step_scheduler(self.scheduler, mi_nats)

            # Early stopping on the running smoothed curve. It decides when to
            # stop, not which network is evaluated. An epoch whose held-out value
            # is NaN is skipped. It neither improves the curve nor counts toward
            # patience. max_nan_epochs bounds a run of such epochs (_count_nan).
            if not np.isnan(mi_nats):
                if not np.isnan(smoothed_nats) and (improvement > min_improvement_fraction or np.isinf(best_mi)):
                    best_mi, no_improve = smoothed_nats, 0
                else:
                    no_improve += 1
            if no_improve >= patience:
                logger.debug(f"Early stopping at epoch {epoch}.")
                break

        # 3. The networks that the reading of the held-out curve names (_read_curve). The network of the epoch read
        # stays loaded.
        train_x, train_y = _index_batch(x_source, train_eval), y_source[train_eval, ...]
        reading, best_state = self._read_curve(history, states, reach, settings, (train_x, train_y),
                                               (_index_batch(x_source, test_eval), y_source[test_eval, ...]),
                                               len(test_rows), smoothing=(curve_smoothing_sigma, curve_median_window),
                                               max_eval_rows=max_eval_rows, max_epochs=max_epochs,
                                               epoch_selection_method=epoch_selection_method,
                                               band_within_se=band_within_se)
        for value, n_rows in (('MI', len(train_rows)), ('curve', len(curve_rows) if curve_rows is not None else 0)):
            if n_rows > max_eval_rows:
                n_blocks, per_block = blocks_of(n_rows, max_eval_rows)
                logger.info(
                    f"The training {value} is evaluated on all {n_rows} rows in {n_blocks} blocks of at most "
                    f"{per_block} rows, averaged. {blocks_note(n_rows, max_eval_rows)} Raise "
                    f"Evaluation(max_eval_rows=...) to evaluate in fewer, larger blocks if memory allows."
                )

        # 4. The values that the run reports, their ceilings and the warnings about them (epochs.diagnose).
        counts = EvalRows(len(test_rows), *blocks_of(len(test_rows), max_eval_rows), len(train_rows),
                          *blocks_of(len(train_rows), max_eval_rows), len(test_idx), len(train_idx), batch_size,
                          moved=shifter is not None and shifter.largest_shift > 0)
        results, read_ep = diagnose(reading, counts, settings, units, nats_to_bits, self.estimator_spec)
        if curve_rows is not None:
            results['train_mi_history'] = train_history
        if track_embedding_spectrum:
            results['embedding_spectrum_history'] = metrics_tracked
        if tracker is not None:
            results.update(tracker.results(reading.best_epoch))
        if self.decoder_x is not None or self.decoder_y is not None:
            results['decoder_recon_loss'] = self._reconstruction_loss(train_x, train_y)

        # 5. Final spectral metrics (participation_ratio_eig, participation_ratio_singular, spectrum) of the network
        # that gives the reported estimate: at the conservative epoch when
        # peak_fraction chose one, else at the best epoch. They are independent of
        # track_embedding_spectrum above and need a critic that embeds each side.
        # The concat critic has no embeddings to take a spectrum of.
        if embeds_each_side(self.model):
            if read_ep != reading.best_epoch:
                self.load_state(states[read_ep])
            results.update(self._extract_spectral_metrics(train_x, train_y))
            if read_ep != reading.best_epoch:
                self.load_state(best_state)
        # A later read of the rows (the embeddings of task.py, the corrupted rows of coding_precision()) reads
        # x_source and y_source. After a shift the rows of the dataset hold the windows of the last shift drawn,
        # not the rows that the network was scored on.
        return TrainingRun(results, x_source, y_source, estimate_rows=train_eval,
                           estimate_state=states[read_ep] if read_ep != reading.best_epoch else None)

    def _read_curve(self, history: List[float], states: _Checkpoints, reach: Optional[int],
                    settings: Mapping[str, Any], train: Tuple[Any, torch.Tensor], test: Tuple[Any, torch.Tensor],
                    n_rows: int, *, smoothing: Tuple[float, int], max_eval_rows: int, max_epochs: int,
                    epoch_selection_method: str, band_within_se: float) -> Tuple[Reading, Dict[str, torch.Tensor]]:
        """Read the held-out curve after training and evaluate the networks that the reading names.

        ``epoch_selection_method`` picks the epoch read from the smoothed curve (:func:`neural_mi.training.epochs.choose_epoch`).
        The networks at the two ends of the top band (:func:`neural_mi.training.epochs.top_band`) and at the
        conservative epoch (``peak_fraction``) are evaluated on the training rows ``train`` behind the estimate. The
        network of the epoch read is evaluated on ``train`` and on the ``n_rows`` held-out rows ``test`` and stays
        loaded, with the decoders of that epoch. Returns the reading and the state of these networks
        (:meth:`state`). :meth:`train` reads the settings that it shares
        with the loop (``smoothing`` is ``curve_smoothing_sigma`` and ``curve_median_window``). The settings of the
        reading alone come from ``settings``.
        """
        peak_fraction = setting(settings, 'peak_fraction')
        smoothed = self._smooth(history, *smoothing)
        if smoothed.shape != (len(history),):
            raise ValueError(f"Evaluation(custom_smoothing_fn=...) must return one value for each epoch. For the "
                             f"{len(history)} epochs of this training it returns {smoothed.size} values.")
        if np.isnan(smoothed).all():
            raise TrainingError(f"Every epoch gave a held-out MI of NaN, so no epoch can be read. "
                                f"{_why_nan(n_rows, *train, *test)}")
        # Whether training ran to max_epochs (ran_to_limit). A run that stopped earlier had stopped improving, so the
        # messages suggest more epochs only when it did not.
        best_ep, peak_ep, diagnosis, plateau_start = choose_epoch(
            history, smoothed, epoch_selection_method, reach, ran_to_limit=len(history) == max_epochs,
            n_rows=n_rows, top_within_noise=setting(settings, 'top_within_noise'), plateau_start_within_noise=setting(settings, 'plateau_start_within_noise'),
            resolved_above_noise=setting(settings, 'resolved_above_noise'), too_fast_fall_epochs=setting(settings, 'too_fast_fall_epochs'),
            too_fast_fall_noise=setting(settings, 'too_fast_fall_noise'), above_zero_se=setting(settings, 'above_zero_se'),
            still_rising_epochs=setting(settings, 'still_rising_epochs'), still_rising_noise=setting(settings, 'still_rising_noise'))
        # The networks at the band's two ends, read on the same rows before the
        # network reported (epochs.py). The epoch read is evaluated below.
        band_first, band_last = top_band(smoothed, n_rows, band_within_se)
        at_band = {}
        for ep in sorted({band_first, band_last} - {best_ep}):
            self.load_state(states[ep])
            with torch.no_grad():
                at_band[ep], _ = self._train_side(*train, max_eval_rows)
        best_state = states[best_ep]
        self.load_state(best_state)
        with torch.no_grad():
            test_mi = self.evaluate(*test, max_eval_rows)
            train_mi, train_se = self._train_side(*train, max_eval_rows)
        at_band.setdefault(best_ep, train_mi)

        # The network at the conservative epoch (epochs.conservative_epoch) is evaluated afresh, then the best-epoch
        # network is restored.
        conservative_ep = conservative_mi = conservative_se = None
        if peak_fraction < 1.0:
            conservative_ep = conservative_epoch(smoothed, peak_ep, best_ep, peak_fraction)
            if conservative_ep != best_ep:
                self.load_state(states[conservative_ep])
                with torch.no_grad():
                    conservative_mi, conservative_se = self._train_side(*train, max_eval_rows)
                self.load_state(best_state)
            else:
                conservative_mi = train_mi
        reading = Reading(history, smoothed, best_ep, peak_ep, diagnosis, (band_first, band_last),
                          (at_band[band_first], at_band[band_last]), test_mi, train_mi, train_se, max_epochs,
                          reach=reach, conservative_epoch=conservative_ep, conservative_train_mi=conservative_mi,
                          conservative_se=conservative_se, plateau_start=plateau_start)
        return reading, best_state

    def _networks(self) -> Dict[str, nn.Module]:
        """The networks that a run trains, by name: the critic and each decoder that the run has."""
        networks = {'critic': self.model, 'decoder_x': self.decoder_x, 'decoder_y': self.decoder_y}
        return {name: network for name, network in networks.items() if network is not None}

    def state(self) -> Dict[str, Any]:
        """The state of the critic and of each decoder as they are loaded. A decoder trains with the critic, so the
        networks of one epoch are the critic and the decoders of that epoch."""
        return {name: network.state_dict() for name, network in self._networks().items()}

    def load_state(self, state: Dict[str, Any]) -> None:
        """Load the critic and each decoder from ``state``, a state that :meth:`state` gave."""
        for name, network in self._networks().items():
            network.load_state_dict(state[name])

    def _reconstructions(self, x, y: torch.Tensor):
        """For each decoder, the weight of its reconstruction in the objective and its loss on the rows ``x`` and
        ``y``. A decoder with a linear output rebuilds the values that the encoder of its side reads, so its loss does
        not depend on the unit of the signal (``Model(use_input_scaling=True)``). A decoder with a sigmoid or a softmax
        output gives numbers from 0 to 1, so it rebuilds the values of the signal."""
        # In the bottleneck Lagrangian mi_weight scales everything on the relevance side, the MI term and both
        # reconstructions alike. The reconstruction weights therefore stay relative to the MI term.
        coefficient = self.mi_weight if self.use_variational else 1.0
        embeddings, read = self.model.get_embeddings(x, y), read_by_encoders(self.model, x, y)
        sides = ((self.decoder_x, self.reconstruction_weight_x, self.decoder_output_activation_x),
                 (self.decoder_y, self.reconstruction_weight_y, self.decoder_output_activation_y))
        for (decoder, weight, activation), z, rows, scaled in zip(sides, embeddings, (x, y), read):
            if decoder is not None:
                yield coefficient * weight, self._decoder_loss(decoder(z), scaled if activation == 'linear' else rows,
                                                               activation)

    def _reconstruction_loss(self, x, y: torch.Tensor) -> float:
        """The reconstruction loss of the loaded decoders on the rows ``x`` and ``y``, weighted as in training."""
        with torch.no_grad():
            return sum(weight * float(loss.item()) for weight, loss in
                       self._reconstructions(to_device(x, self.device), y.to(self.device)))

    def _amp_scaler(self):
        """A gradient scaler when mixed precision is on, which it can be only on CUDA, else None."""
        if self.device.type == 'cuda' and (self.use_mixed_precision is True or self.use_mixed_precision == 'auto'):
            return torch.amp.GradScaler('cuda')
        return None

    def _train_mode(self) -> None:
        for net in (self.model, self.decoder_x, self.decoder_y):
            if net is not None:
                net.train()

    def _eval_mode(self) -> None:
        for net in (self.model, self.decoder_x, self.decoder_y):
            if net is not None:
                net.eval()

    def _step(self, dataset, batch_idx: torch.Tensor, scaler) -> None:
        """One optimisation step on the rows ``batch_idx``, with :meth:`_amp_scaler`'s scaler."""
        self.optimizer.zero_grad()
        x_batch, y_batch = dataset[batch_idx]
        x_batch, y_batch = to_device(x_batch, self.device), y_batch.to(self.device)
        if self.aug_params_x:
            x_batch = apply_augmentations(x_batch, self.aug_params_x, 'x')
        if self.aug_params_y:
            y_batch = apply_augmentations(y_batch, self.aug_params_y, 'y')
        _fwd_ctx = (torch.autocast(device_type='cuda')
                    if scaler is not None else contextlib.nullcontext())
        with _fwd_ctx:
            scores, kl_loss = self.model(x_batch, y_batch)
            mi_estimate = self.estimator_fn(scores, **self.estimator_options)
            if self.use_variational:
                loss = kl_loss - self.mi_weight * mi_estimate
            else:
                loss = -mi_estimate
            # Optional decoder reconstruction loss
            if self.decoder_x is not None or self.decoder_y is not None:
                for weight, reconstruction in self._reconstructions(x_batch, y_batch):
                    loss = loss + weight * reconstruction
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if self.max_gradient_norm is not None:
            # Clip gradients across model + decoder parameters
            if scaler is not None:
                scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_([p for net in (self.model, self.decoder_x, self.decoder_y)
                                      if net is not None for p in net.parameters()], self.max_gradient_norm)
        if scaler is not None:
            scaler.step(self.optimizer)
            scaler.update()
        else:
            self.optimizer.step()

    def seconds_per_step(self, dataset, batch_size: int, n_steps: int = 20, n_warmup: int = 5,
                         most: Optional[int] = None) -> float:
        """Wall time of one training step on this trainer's device, after ``n_warmup`` untimed
        steps that let the device settle. ``most`` caps the steps that it takes, the untimed ones
        included: it times at most ``most`` steps and lets the device settle for the steps that are
        left. The steps train the network, so time a trainer that is thrown away afterwards."""
        if most is not None:
            n_steps = max(1, min(n_steps, most))
            n_warmup = max(0, min(n_warmup, most - n_steps))
        scaler = self._amp_scaler()
        rows = torch.randperm(len(dataset))
        self._train_mode()
        for k in range(n_warmup + n_steps):
            if k == n_warmup:
                synchronize(self.device)
                start = time.perf_counter()
            self._step(dataset, rows[(torch.arange(batch_size) + k * batch_size) % len(rows)], scaler)
        synchronize(self.device)
        return (time.perf_counter() - start) / n_steps

    @staticmethod
    def _decoder_loss(recon, target, activation: str) -> torch.Tensor:
        """Compute decoder reconstruction loss appropriate for the output activation.

        A pair (the joint term's X of a difference, reconstructed part by part)
        takes each part's loss, weighted by the part's share of the entries, which
        for the squared error is the loss over the two parts taken together.

        Parameters
        ----------
        recon : torch.Tensor
            Decoder output, shape ``(batch, n_channels, window_size)``.
            For ``activation='softmax'`` this is a probability distribution over
            channels (already post-softmax).
        target : torch.Tensor
            Ground-truth input, same shape as *recon*. An image ``(batch, channels, height, width)`` is compared
            with a reconstruction ``(batch, channels, height * width)`` value by value.
        activation : str
            Output activation used by the decoder: ``'linear'``, ``'sigmoid'``,
            or ``'softmax'``.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        if isinstance(recon, tuple):
            losses = [Trainer._decoder_loss(r, x, activation) for r, x in zip(recon, target)]
            sizes = [float(x.numel()) for x in target]
            return sum(loss * size for loss, size in zip(losses, sizes)) / sum(sizes)
        if target.ndim > recon.ndim:
            # A decoder of flat rows gives the values of each channel of an image on one axis, in the order in which
            # its encoder reads them (MLPDecoder).
            target = target.flatten(recon.ndim - 1)
        if activation == 'softmax':
            # recon: (B, C, W), probability over C channels for each time step.
            # target: (B, C, W), ground-truth (one-hot or soft target over channels).
            # Use distributional cross-entropy:
            #   L = -E_{b,w} [ sum_c target_{b,c,w} * log(recon_{b,c,w}) ].
            log_probs = torch.log(recon.clamp(min=1e-8))  # (B, C, W)
            loss_per_timestep = -(target * log_probs).sum(dim=1)  # (B, W)
            return loss_per_timestep.mean()
        else:
            # 'linear' or 'sigmoid': MSE is appropriate.
            return nn.functional.mse_loss(recon, target)

    def evaluate(self, x: torch.Tensor, y: torch.Tensor, max_rows: int) -> float:
        """The MI of the network on every row of ``x`` and ``y``, in nats, never evaluated on more than ``max_rows``
        rows at once.

        Up to ``max_rows`` rows are evaluated in one go. Above that, every row is evaluated in blocks of at most
        ``max_rows`` rows, and the blocks are averaged, weighted by their sizes. Row r goes to block r % n_blocks,
        so every block spans the whole set. Each block is an ordinary evaluation whose own rows are its negatives.
        The average therefore keeps the bound and the ceiling of one block, log(rows per block), and has the
        precision of all the rows.

        Parameters
        ----------
        x, y : torch.Tensor
            The rows to evaluate.
        max_rows : int
            The most rows a single evaluation uses, which bounds its memory.
        """
        n_samples = batch_size_of(x)
        if n_samples < 2:
            return float('nan')
        values, sizes = self._eval_blocks(x, y, max_rows)
        result = float(np.average(values, weights=sizes))

        if np.isnan(result):
            warnings.warn(
                "MI evaluation returned NaN. This may indicate numerical instability, "
                "a degenerate batch or exploding gradients. Check Training(learning_rate=...), "
                "Training(batch_size=...) and the data for anomalies.",
                UserWarning, stacklevel=user_stacklevel()
            )
        return result

    def _eval_blocks(self, x: torch.Tensor, y: torch.Tensor, max_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """The MI of every row in blocks of at most max_samples rows, and the blocks' sizes. Row r goes to
        block r % n_blocks, so every block spans the whole set."""
        n_samples = batch_size_of(x)
        n_blocks, _ = blocks_of(n_samples, max_samples)
        blocks = [torch.arange(b, n_samples, n_blocks) for b in range(n_blocks)]
        return (np.array([self._eval_mi(_index_batch(x, idx), y[idx]) for idx in blocks]),
                np.array([len(idx) for idx in blocks]))

    def _train_side(self, x: torch.Tensor, y: torch.Tensor, max_samples: int) -> Tuple[float, float]:
        """The training-side estimate on every row, and its standard error."""
        values, sizes = self._eval_blocks(x, y, max_samples)
        return float(np.average(values, weights=sizes)), standard_error(values, int(sizes.sum()))

    def _eval_mi(self, x: torch.Tensor, y: torch.Tensor) -> float:
        scores, _ = self.model(to_device(x, self.device), y.to(self.device))
        if torch.isnan(scores).any():
            warnings.warn(
                "Score matrix contains NaN values during evaluation. "
                "Returning NaN for this step. Check for exploding gradients or "
                "degenerate embeddings.",
                UserWarning, stacklevel=user_stacklevel()
            )
            return float('nan')
        if torch.isinf(scores).any():
            dtype = scores.dtype
            safe_max = torch.finfo(dtype).max / 2
            scores = torch.clamp(scores, min=-safe_max, max=safe_max)
            warnings.warn(
                f"Score matrix contains Inf values. Clamping to ±{safe_max:.3e} "
                f"(dtype={dtype}, machine-epsilon-aware bound).",
                UserWarning, stacklevel=user_stacklevel()
            )
        return self.estimator_fn(scores, **self.estimator_options).item()

    def _extract_spectral_metrics(self, x: torch.Tensor, y: torch.Tensor) -> Dict[str, Any]:
        """Extracts embeddings and computes cross-covariance spectral metrics.

        Always returns both participation-ratio variants (``participation_ratio_eig``,
        ``participation_ratio_singular``) plus the raw spectrum (singular values) they were
        computed from.
        """
        self.model.eval()
        with torch.no_grad():
            zx, zy = self.model.get_embeddings(to_device(x, self.device), y.to(self.device))

        spectrum = compute_cross_covariance_spectrum(zx, zy,
                                                     embedding_whitening_method=self.embedding_whitening_method)
        metrics = compute_spectral_metrics(spectrum)

        results = {
            'embedding_whitening_method': self.embedding_whitening_method,
            'participation_ratio_eig': metrics['participation_ratio_eig'],
            'participation_ratio_singular': metrics['participation_ratio_singular'],
            'embedding_spectrum': spectrum,
        }
            
        return results

    @staticmethod
    def _smoothing_reach(sigma: float, med_win: int) -> int:
        """How many later epochs the smoothed value at an epoch depends on (see _smooth):
        half the median window plus the Gaussian's radius, which scipy cuts at 4 sigma."""
        return (med_win // 2 if med_win > 1 else 0) + (int(4.0 * sigma + 0.5) if sigma > 0 else 0)

    def _smooth(self, arr: List[float], sigma: float, med_win: int) -> np.ndarray:
        """The held-out curve ``arr`` smoothed by ``custom_smoothing_fn``, or else by a median filter of ``med_win``
        epochs and a Gaussian filter of width ``sigma``."""
        if self.custom_smoothing_fn is not None:
            return np.asarray(self.custom_smoothing_fn(list(arr)), dtype=float)
        hist = np.array(arr)
        if len(hist) < 2: return hist
        nan_mask = np.isnan(hist)
        valid_hist = hist[~nan_mask]
        if len(valid_hist) == 0: return hist
        hist[nan_mask] = valid_hist[-1]
        # Beyond its ends the curve is held at its end values. Mirroring it would
        # give the first epoch the values of the epochs after it, so a curve that
        # rises within an epoch or two would put its top at an undertrained epoch.
        if med_win > 1 and len(hist) >= med_win:
            hist = median_filter(hist, size=med_win, mode='nearest')
        if sigma > 0:
            hist = gaussian_filter1d(hist, sigma=sigma, mode='nearest')
        hist[nan_mask] = np.nan
        return hist
        
