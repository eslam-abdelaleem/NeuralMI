# neural_mi/training/trainer.py
"""Handles the training and evaluation of critic models for MI estimation.

This module provides the `Trainer` class, a comprehensive utility for training
a critic model, monitoring its performance, implementing early stopping, and
saving the best-performing model state.
"""
import warnings
import torch
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from tqdm.auto import tqdm
from typing import Dict, Any, Tuple, Optional, List, Callable, Mapping, Union
import torch.nn as nn
import copy
import contextlib
import time

from neural_mi.data import RowsDataset
from neural_mi.data.rows import row_geometry
from neural_mi.defaults import default_of, setting
from neural_mi.models.critics import _batch_size_of
from neural_mi.messages import logger, user_stacklevel
from neural_mi.exceptions import TrainingError
from neural_mi.units import mi_report_units
from neural_mi.training.epochs import (EPOCH_RULES, band_floor, choose_epoch, falls_short, standard_error,
                                     stands_above_zero, top_band, warn_about_ceiling, warn_about_curve,
                                     warn_about_gap)
from neural_mi.training.spectrum import (compute_cross_covariance_rotation, compute_cross_covariance_spectrum,
                                         compute_spectral_metrics)
from neural_mi.data.rows import warn_if_random_split_leaks
from neural_mi.training.augmentations import apply_augmentations
from neural_mi.training.split import (create_blocked_split, create_random_split, select_eval_indices,
                                      too_few_held_out)
from neural_mi.models.critics import embeds_each_side, fit_input_scaling, has_input_scaling
from neural_mi.estimators import ESTIMATORS

def _subset_rows(value, pool: int, true_rows: int, name: str, true_text: str, pool_text: str) -> int:
    """How many of ``pool`` rows a setting of the form of ``eval_train`` and ``track_embeddings`` asks for. False, None
    and 0 ask for none, True for ``true_rows``, 'full' and 1.0 for every row, a float in (0, 1) for that share (at
    least 2), and an int of 1 or more for that many, never more than the pool. ``true_text`` and ``pool_text`` say
    in the message of an unknown value what True and 'full' mean for the setting ``name``."""
    if value is False or value is None or (not isinstance(value, str) and value == 0):
        return 0
    # True must be tested before the numbers: True == 1.0, and isinstance(True, int) holds.
    if value is True:
        return min(true_rows, pool)
    if value == 'full' or (isinstance(value, float) and value == 1.0):
        return pool
    if isinstance(value, float) and 0.0 < value < 1.0:
        return max(2, min(int(pool * value), pool))
    if isinstance(value, int) and value >= 1:
        return min(value, pool)
    raise ValueError(
        f"{name}={value!r} is not a recognised value. Use False to disable, True for {true_text}, 'full' or 1.0 "
        f"for {pool_text}, a float in (0, 1) for a fraction of them, or an int >= 1 for that many.")


def _blocks_of(n_rows: int, max_rows: int) -> Tuple[int, int]:
    """Blocks of at most max_rows that n_rows are evaluated in, and the rows of the largest."""
    n_blocks = -(-n_rows // max_rows)
    return n_blocks, -(-n_rows // n_blocks)


def _to_device(x, device):
    """``.to(device)``, mapped over each element if x is a tuple."""
    if isinstance(x, tuple):
        return tuple(t.to(device) for t in x)
    return x.to(device)


def _synchronize(device: torch.device) -> None:
    """Wait for the work queued on a GPU, so that a clock read after it has the work done."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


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
    """Copies of the network at every epoch that can still turn out to be one that is evaluated: the peak of the
    held-out curve smoothed after training, the first epoch to reach a threshold below it (epoch_rule
    'plateau_start', peak_fraction < 1, the band's first epoch), and the band's last epoch (epochs.top_band).

    An epoch's smoothed value depends on up to ``reach`` epochs after it. Once it is final, the epoch is kept if it
    beats every earlier final epoch (the first epoch to reach any threshold always does). Otherwise it is kept, in
    place of the epoch kept before it on the same grounds, if it lies within ``top_se`` standard errors of the top
    so far. The band's last epoch comes at or after the top, where the top no longer moves, so it is the last epoch
    kept on these grounds. A new top drops the copy. A custom smoothing function has no known reach
    (``reach=None``), so every epoch is kept.
    """

    def __init__(self, smooth: Callable[[List[float]], np.ndarray], reach: Optional[int], median_window: int,
                 n_rows: int, top_se: float):
        self.smooth, self.reach, self.median_window = smooth, reach, median_window
        self.n_rows, self.top_se = n_rows, top_se
        self.states: Dict[int, Any] = {}
        self._record, self._band_ep = -np.inf, None

    def keep(self, epoch: int, state: Dict[str, Any], history: List[float]) -> None:
        """Keep a copy of ``state``, the network after ``epoch``, and drop the copy of the epoch that just became
        final when it can no longer be evaluated. ``history`` is the held-out curve up to ``epoch``."""
        self.states[epoch] = copy.deepcopy(state)
        final = epoch - self.reach if self.reach is not None else -1
        if (final >= 0 and len(history) >= self.median_window
                and not np.isnan(history[max(0, final - self.reach):]).any()):
            value = self.smooth(history)[final]
            if value >= band_floor(self._record, self.n_rows, self.top_se):
                # A new top, or the latest epoch within top_se standard errors of the top so far.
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


class Trainer:
    """Manages the training loop for a critic model.

    The Trainer class encapsulates the logic for training a critic model to
    estimate mutual information. It handles data splitting, batching, epoch
    iteration, loss calculation, backpropagation, and model evaluation.

    It also includes features like early stopping based on a smoothed validation
    MI score, and the ability to save the best model checkpoint.
    """
    def __init__(self, model: nn.Module, estimator_fn: Callable, optimizer: torch.optim.Optimizer,
                 device: torch.device, use_variational: bool = default_of('use_variational'), beta: float = default_of('beta'),
                 estimator_params: Optional[Dict[str, Any]] = None,
                 custom_smoothing_fn: Optional[Callable] = None,
                 whitening: Optional[str] = default_of('whitening'),
                 gradient_clip_val: Optional[float] = default_of('gradient_clip_val'),
                 decoder_x: Optional[nn.Module] = None,
                 decoder_y: Optional[nn.Module] = None,
                 decoder_lambda_x: float = default_of('decoder_lambda'),
                 decoder_lambda_y: float = default_of('decoder_lambda'),
                 decoder_output_activation_x: str = default_of('decoder_output_activation_x'),
                 decoder_output_activation_y: str = default_of('decoder_output_activation_y'),
                 use_amp: Union[bool, str] = default_of('use_amp'),
                 augmentation_params_x: Optional[Dict[str, Any]] = None,
                 augmentation_params_y: Optional[Dict[str, Any]] = None,
                 scheduler: Optional[Any] = None, split_seed: Optional[int] = None,
                 shift_seed: Optional[int] = None):

        # The split, the evaluation rows and their subsampling are drawn from
        # self._rng: NumPy's global state, or a generator of its own that
        # train() seeds with split_seed.
        self._rng = np.random
        """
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
        beta : float, optional
            Weight applied to the MI term in the variational loss:
            ``L = KL - beta * MI``.  A large ``beta`` (default 1024.0) causes
            MI maximisation to dominate while the KL term acts as a mild
            regulariser on the embedding distributions.  Decrease ``beta``
            to increase the influence of the KL prior relative to MI.
            Only used when ``use_variational=True``.  Defaults to 1024.0.
        estimator_params : dict, optional
            Additional keyword arguments for the estimator function.
        custom_smoothing_fn : Callable, optional
            A custom function for smoothing the validation MI history, which takes
            a list of MI values and returns a smoothed array. If not provided, a default Gaussian + median filter will be used.
        whitening : {'std', 'zca', None}, optional
            Normalization of the embeddings before the cross-covariance SVD behind
            both the spectral metrics and the rotated embeddings (see
            :func:`neural_mi.training.spectrum.cross_covariance_svd`). Defaults to 'std'.
        gradient_clip_val : float, optional
            If set, applies ``torch.nn.utils.clip_grad_norm_`` with this value as
            the maximum gradient norm after each backward pass, before the
            optimiser step.  Helps prevent gradient explosions with high learning
            rates or difficult distributions.  ``None`` disables clipping.
        decoder_x : nn.Module, optional
            Decoder module that reconstructs X from the X-embedding Z_X.
            When provided, a reconstruction term enters the objective inside the
            bottleneck bracket. Defaults to ``None`` (no decoder).
        decoder_y : nn.Module, optional
            Decoder module for Y. Defaults to ``None``.
        decoder_lambda_x : float, optional
            What reconstructing X is worth *relative to the MI term*, so the
            coefficient it actually contributes with is ``beta * decoder_lambda_x``
            when ``use_variational`` and ``decoder_lambda_x`` otherwise. Defaults
            to 0.001, so at the default ``beta`` of 1024 a reconstruction enters
            the loss with an absolute coefficient near 1.
        decoder_lambda_y : float, optional
            The same for Y. Defaults to 0.001.
        decoder_output_activation_x : str, optional
            Output activation of decoder_x: ``'linear'``, ``'sigmoid'``, or ``'softmax'``.
            When ``'softmax'``, NLL loss (equivalent to cross-entropy) is used instead of MSE.
            Defaults to ``'linear'``.
        decoder_output_activation_y : str, optional
            Output activation of decoder_y.  Same options as above.  Defaults to ``'linear'``.
        use_amp : bool or str, optional
            Mixed-precision (AMP) training.  ``'auto'`` (default) enables AMP when
            ``device.type == 'cuda'`` and is a no-op on CPU/MPS.  ``True`` enables
            explicitly (CUDA only; silently ignored on other devices).  ``False``
            disables entirely.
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
        self.device, self.model = device, model.to(device)
        self.estimator_fn, self.optimizer = estimator_fn, optimizer
        # A bound that cannot exceed the log of the rows it scores, read from the record of its function.
        self.log_n_ceiling = any(spec.fn is estimator_fn and spec.log_n_ceiling for spec in ESTIMATORS.values())
        self.use_variational, self.beta = use_variational, beta
        self.estimator_params = estimator_params if estimator_params is not None else {}
        self.custom_smoothing_fn = custom_smoothing_fn
        self.whitening = whitening
        self.gradient_clip_val = gradient_clip_val
        self.decoder_x = decoder_x.to(device) if decoder_x is not None else None
        self.decoder_y = decoder_y.to(device) if decoder_y is not None else None
        self.decoder_lambda_x = decoder_lambda_x if decoder_lambda_x is not None else default_of('decoder_lambda')
        self.decoder_lambda_y = decoder_lambda_y if decoder_lambda_y is not None else default_of('decoder_lambda')
        self.decoder_output_activation_x = decoder_output_activation_x or default_of('decoder_output_activation_x')
        self.decoder_output_activation_y = decoder_output_activation_y or default_of('decoder_output_activation_y')
        self.use_amp = use_amp
        self.aug_params_x = augmentation_params_x or {}
        self.aug_params_y = augmentation_params_y or {}
        self.scheduler, self.split_seed, self.shift_seed = scheduler, split_seed, shift_seed

    def train(self, dataset: RowsDataset, settings: Mapping[str, Any]) -> Dict[str, Any]:
        """Train the critic on the rows of ``dataset`` and return the measurements of the run.

        ``settings`` is the resolved mapping of the task (:func:`neural_mi.defaults.base_settings`). A setting that
        it leaves out takes the default of the schema, as in ``run()``. ``reference/PARAMETERS.md`` says what each
        setting does. The trainer reads the settings of the split (``split_mode``, ``train_fraction``,
        ``n_test_blocks``, ``split_gap_fraction``, ``train_indices`` and ``test_indices``), of the loop
        (``n_epochs``, ``batch_size``, ``patience``, ``min_improvement`` and ``shift_windows``), of the evaluation
        (``max_eval_samples``, ``train_subset_size``, ``test_subset_size`` and ``eval_train``), of the reported
        epoch (``epoch_rule``, ``peak_fraction``, ``smoothing_sigma``, ``median_window`` and the thresholds of
        ``CURVE_SETTINGS``), of the embeddings (``track_spectral_history``, ``track_embeddings``,
        ``return_rotated_embeddings``, ``rotated_embeddings_per_epoch`` and ``return_rotation_matrices``) and of
        the report (``output_units``, ``verbose`` and ``show_progress``). The geometry of the rows comes from the
        settings as well (:func:`neural_mi.data.rows.row_geometry`). With it the split warns when a training row
        and a held-out row share samples.

        The held-out rows are drawn once, right after the split, so every epoch scores the same rows. The trainer
        draws the split and the evaluated rows from the generator of its ``split_seed``, the shifts of the rows
        from the generator of its ``shift_seed``, and it steps its ``scheduler`` after each epoch
        (:class:`Trainer`).

        Returns
        -------
        Dict[str, Any]
            A dictionary containing the results of the training run.
        """
        n_epochs = setting(settings, 'n_epochs')
        batch_size = setting(settings, 'batch_size')
        patience = setting(settings, 'patience')
        split_mode = setting(settings, 'split_mode')
        train_fraction = setting(settings, 'train_fraction')
        n_test_blocks = setting(settings, 'n_test_blocks')
        split_gap_fraction = setting(settings, 'split_gap_fraction')
        shift_windows = setting(settings, 'shift_windows')
        smoothing_sigma = setting(settings, 'smoothing_sigma')
        median_window = setting(settings, 'median_window')
        min_improvement = setting(settings, 'min_improvement')
        output_units = setting(settings, 'output_units')
        verbose = setting(settings, 'verbose')
        show_progress = setting(settings, 'show_progress')
        max_eval_samples = setting(settings, 'max_eval_samples')
        eval_train = setting(settings, 'eval_train')
        train_subset_size = setting(settings, 'train_subset_size')
        test_subset_size = setting(settings, 'test_subset_size')
        track_spectral_history = setting(settings, 'track_spectral_history')
        track_embeddings = setting(settings, 'track_embeddings')
        return_rotated_embeddings = setting(settings, 'return_rotated_embeddings')
        rotated_embeddings_per_epoch = setting(settings, 'rotated_embeddings_per_epoch')
        return_rotation_matrices = setting(settings, 'return_rotation_matrices')
        peak_fraction = setting(settings, 'peak_fraction')
        epoch_rule = setting(settings, 'epoch_rule')
        level_noise = setting(settings, 'level_noise')
        start_noise = setting(settings, 'start_noise')
        resolved_noise = setting(settings, 'resolved_noise')
        fast_epochs = setting(settings, 'fast_epochs')
        fall_noise = setting(settings, 'fall_noise')
        top_se = setting(settings, 'top_se')
        band_share = setting(settings, 'band_share')
        clear_se = setting(settings, 'clear_se')
        rising_epochs = setting(settings, 'rising_epochs')
        rising_noise = setting(settings, 'rising_noise')
        ceiling_fraction = setting(settings, 'ceiling_fraction')
        saturation_fraction = setting(settings, 'saturation_fraction')
        saturated_epoch_fraction = setting(settings, 'saturated_epoch_fraction')
        gap_share = setting(settings, 'gap_share')
        nan_streak = setting(settings, 'nan_streak')
        train_indices, test_indices = settings.get('train_indices'), settings.get('test_indices')
        rows = row_geometry(settings)
        split_seed, shift_seed, scheduler = self.split_seed, self.shift_seed, self.scheduler
        if epoch_rule not in EPOCH_RULES:
            raise ValueError(f"epoch_rule={epoch_rule!r} is not a recognised value. Use one of {EPOCH_RULES}.")
        nats_to_bits, _ = mi_report_units(output_units=output_units)
        self._rng = np.random.RandomState(int(split_seed) % (2 ** 31)) if split_seed is not None else np.random

        # Move decoders to device and set to training mode
        if self.decoder_x is not None:
            self.decoder_x = self.decoder_x.to(self.device)
        if self.decoder_y is not None:
            self.decoder_y = self.decoder_y.to(self.device)

        # 1. Split Data
        if train_indices is not None and test_indices is not None:
            train_idx, test_idx = train_indices, test_indices
        elif split_mode == 'random':
            if rows is not None and rows.overlapping:
                warn_if_random_split_leaks(rows)
            train_idx, test_idx = create_random_split(len(dataset), train_fraction, self._rng)
        else:
            # The rows' geometry is recorded where they were built: a processor
            # (the engine, or this task for windowing done here), an offset builder
            # of a named quantity, transfer entropy (neural_mi/data/rows.py).
            _leak_kwargs = {}
            if rows is not None:
                _leak_kwargs = {'span': rows.span, 'step': rows.step}
            _shifter = dataset.shifter
            if (shift_windows and _shifter is not None and getattr(_shifter, 'moves', True)
                    and 'span' in _leak_kwargs):
                # A shift moves a training row by less than one row step, so a
                # row reaches that much further. Whether it can move is the
                # shifter's to say: the step is in the rows' own unit, seconds
                # or samples.
                _leak_kwargs = {**_leak_kwargs, 'span': _leak_kwargs['span'] + rows.step}
            train_idx, test_idx = create_blocked_split(len(dataset), train_fraction, n_test_blocks, self._rng,
                                                       gap_fraction=split_gap_fraction, **_leak_kwargs)
        # Kept for callers that evaluate the trained network again afterwards,
        # as mode='precision' does on corrupted copies of the training rows.
        self.last_train_indices = train_idx

        n_train = len(train_idx)
        if batch_size > n_train > 0:
            # Say so instead of capping silently. Batch size sets how many
            # contrastive samples each estimate is scored against, so raising it
            # is the standard response to an estimate that looks bounded -- and
            # above n_train that response does nothing at all. Naming the real
            # constraint here is what stops a user tuning a knob that cannot
            # move.
            warnings.warn(
                f"batch_size={batch_size} exceeds the {n_train} training samples "
                f"available and is capped to {n_train}. Batch size sets how many "
                f"negatives each training step sees. A batch cannot hold more samples "
                f"than the training set. A longer recording, a smaller window_size or "
                f"a smaller step_size gives more training samples and allows larger "
                f"batches.",
                UserWarning, stacklevel=user_stacklevel(),
            )
            batch_size = n_train
        if batch_size < 2 and n_train > 1:
            raise ValueError(f"batch_size must be >= 2, got {batch_size}.")

        train_indices = _sorted_indices(train_idx)

        # Evaluation subsets follow the split on both sides: one contiguous
        # stretch per segment for a blocked split, random rows for a random one.
        # Rows in time order always take stretches (see split.select_eval_indices).
        _contiguous = rows is not None or split_mode != 'random'

        # Lock in the held-out rows every evaluation scores. Drawn once, before
        # anything else draws from the run's generator, so every epoch scores the
        # same rows, and the terms of a difference (same split_seed) score the
        # same rows whatever their other settings.
        if isinstance(test_subset_size, str):
            if test_subset_size != 'full':
                raise ValueError(
                    f"test_subset_size={test_subset_size!r} is not a recognised value. Use an int >= 1, "
                    f"'full' for the whole held-out set, or None for min(n_test, max_eval_samples)."
                )
            test_subset_size = len(test_idx)
        if test_subset_size is not None and test_subset_size > len(test_idx):
            warnings.warn(
                f"test_subset_size={test_subset_size} exceeds the number of held-out samples "
                f"({len(test_idx)}). Clamping to {len(test_idx)}.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        actual_test_subset_size = min(test_subset_size or max_eval_samples, len(test_idx))
        test_eval_idx = select_eval_indices(test_idx, actual_test_subset_size, _contiguous, self._rng)
        test_eval_indices = _sorted_indices(test_eval_idx)
        # The blocks that each evaluation of the held-out rows takes, counted once.
        _test_blocks, _test_block_size = (_blocks_of(actual_test_subset_size, max_eval_samples)
                                          if actual_test_subset_size else (1, None))
        if actual_test_subset_size > max_eval_samples:
            logger.info(
                f"Held-out MI evaluated on all {actual_test_subset_size} rows in {_test_blocks} blocks of at most "
                f"{_test_block_size} rows at every epoch, averaged. A single evaluation is limited to "
                f"max_eval_samples={max_eval_samples}. Each block uses its own rows as negatives, so the "
                f"ceiling is log({_test_block_size}) and the precision is that of all {actual_test_subset_size} rows. "
                f"Every epoch costs {_test_blocks} evaluations. Raise max_eval_samples to evaluate in fewer, "
                f"larger blocks if memory allows."
            )

        # 2. Lock in a Train Evaluation Subset (to prevent OOM/slowdown during train_mi tracking)
        # Deliberately NOT coupled to len(test_idx): the reported train-side MI's
        # ceiling is log(actual_train_subset_size), and there is no statistical
        # reason to let a small test split (e.g. 10-20% of windows by default)
        # needlessly shrink that ceiling. Only max_eval_samples and the available
        # training pool bound it.
        if isinstance(train_subset_size, str):
            if train_subset_size != 'full':
                raise ValueError(
                    f"train_subset_size={train_subset_size!r} is not a recognised value. Use an int >= 1, "
                    f"'full' for the whole training set, or None for min(n_train, max_eval_samples)."
                )
            train_subset_size = len(train_idx)
        actual_train_subset_size = train_subset_size or min(len(train_idx), max_eval_samples)
        if train_subset_size is not None and train_subset_size > len(train_idx):
            warnings.warn(
                f"train_subset_size={train_subset_size} exceeds the number of available "
                f"training samples ({len(train_idx)}). Clamping to {len(train_idx)}. "
                f"Evaluation metrics may be less stable than expected.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        # Clamp to available training samples to avoid ValueError from np.random.choice
        actual_train_subset_size = min(actual_train_subset_size, len(train_idx))
        train_eval_idx = select_eval_indices(train_idx, actual_train_subset_size, _contiguous, self._rng)
        train_eval_indices = _sorted_indices(train_eval_idx)
        # The blocks that the evaluation of the training rows behind the estimate takes, counted once.
        _train_blocks, _train_block_size = (_blocks_of(actual_train_subset_size, max_eval_samples)
                                            if actual_train_subset_size else (1, None))

        # The rows of the training curve (eval_train). 'full' or 1.0 is the whole training set, deliberately not
        # capped by max_eval_samples, so the curve can be read against the reported estimate instead of sitting
        # below it on a smaller set with a lower InfoNCE ceiling.
        epoch_train_n = _subset_rows(eval_train, len(train_idx), min(len(train_idx), max_eval_samples),
                                     'eval_train', f"a fixed subset of up to max_eval_samples={max_eval_samples} "
                                     f"training rows", "every training row")
        _do_epoch_train_eval = epoch_train_n > 0 and len(train_idx) > 0
        if _do_epoch_train_eval:
            epoch_train_eval_idx = select_eval_indices(train_idx, epoch_train_n, _contiguous, self._rng)
            epoch_train_eval_indices = _sorted_indices(epoch_train_eval_idx)

        # The rows whose embeddings are kept at every epoch (track_embeddings): always the FIRST N rows, so that
        # the labels of the user align with the order of the data.
        _N_total = len(dataset)
        _DEFAULT_EMBED_N = 512
        embed_track_n = _subset_rows(track_embeddings, _N_total, _DEFAULT_EMBED_N, 'track_embeddings',
                                     f"the first {_DEFAULT_EMBED_N} samples", "every sample")
        _do_embed_tracking = embed_track_n > 0
        if track_embeddings == 'full' or (isinstance(track_embeddings, float) and track_embeddings == 1.0):
            warnings.warn(
                f"track_embeddings={track_embeddings!r}: storing embeddings for all "
                f"{_N_total} samples at every epoch can be very memory-intensive "
                f"({_N_total} × embedding_dim × n_epochs × 4 bytes). "
                f"Pass an integer (e.g. track_embeddings=512) to limit tracking to the "
                f"first N samples.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        if _do_embed_tracking:
            embed_track_idx = np.arange(embed_track_n)

        # The trainer rotates the per-epoch history, so it has work only when
        # embeddings are tracked. The final embeddings are rotated after
        # training (analysis/task.py) whether or not they were tracked, and
        # run() warns up front about a rotation setting that nothing uses. A
        # critic without an embedding of each side has none to track, which
        # analysis/task.py says before it trains.
        _do_rotation = bool(return_rotated_embeddings) and _do_embed_tracking

        _scaler = self._amp_scaler()

        # Shifting is a training-time augmentation only: evaluation always
        # reads a frozen, pre-shift snapshot of the data instead of whatever
        # the dataset currently holds. Training batches read the live,
        # currently-shifted rows of `dataset` below.
        # Per-epoch shifts are drawn from their own generator, seeded from the
        # run's base seed instead of the per-task one. Quantities built as a
        # difference of estimates (conditional MI, interaction information) train
        # one leg per term. Drawn from the global stream, the shifts had every leg
        # looking at a different stretch of the recording each epoch, and
        # subtracting estimates taken on different data adds between-chunk
        # variance to a residual that is already a small difference of large
        # numbers. A shared seed puts every leg on the same shift at the same
        # epoch, which costs nothing: no coordination between runs, just a
        # generator they can each rebuild.
        _shift_generator = None
        if shift_seed is not None:
            _shift_generator = torch.Generator()
            _shift_generator.manual_seed(int(shift_seed) % (2 ** 31))
        _window_shifter = dataset.shifter
        _shifting_active = shift_windows and _window_shifter is not None
        if _shifting_active:
            _eval_x_source = _detach_clone(dataset.x_data)
            _eval_y_source = dataset.y_data.detach().clone()
            _eval_test_idx = torch.as_tensor(test_eval_idx, dtype=torch.long)
            _eval_train_eval_idx = torch.as_tensor(train_eval_idx, dtype=torch.long)
            if _do_epoch_train_eval:
                _eval_epoch_train_eval_idx = torch.as_tensor(epoch_train_eval_idx, dtype=torch.long)
        else:
            _eval_x_source = dataset.x_data
            _eval_y_source = dataset.y_data
            _eval_test_idx = test_eval_indices
            _eval_train_eval_idx = train_eval_indices
            if _do_epoch_train_eval:
                _eval_epoch_train_eval_idx = epoch_train_eval_indices

        history, train_history, metrics_tracked, best_mi, no_improve = [], [], [], -float('inf'), 0
        embedding_history_x: list = []
        embedding_history_y: list = []
        embedding_history_x_rotated: list = []
        embedding_history_y_rotated: list = []
        _rotation_singular_values_history: list = []
        _rotation_history_x: list = []
        _rotation_history_y: list = []
        # Copies of the network at every epoch that can still turn out to be one that is evaluated (_Checkpoints).
        _reach = None if self.custom_smoothing_fn else self._smoothing_reach(smoothing_sigma, median_window)
        _states = _Checkpoints(lambda h: self._smooth(h, smoothing_sigma, median_window), _reach, median_window,
                               actual_test_subset_size, top_se)
        nan_count = 0
        
        display_progress = show_progress if show_progress is not None else verbose
        epoch_iterator = tqdm(range(n_epochs), desc="Training", leave=False,
                              disable=not display_progress)

        # Model(input_scaling='auto'): the scaling of every encoder's input
        # takes its statistics from the training rows, before the first epoch.
        if has_input_scaling(self.model):
            fit_input_scaling(self.model, _index_batch(_eval_x_source, _eval_train_eval_idx),
                              _eval_y_source[_eval_train_eval_idx, ...])
        
        # 3. Epoch Loop
        for epoch in epoch_iterator:
            self._train_mode()

            # Manual batching for efficiency and temporal shifting support
            current_train_idx = train_indices
            shuffled_train_idx = current_train_idx[torch.randperm(current_train_idx.nelement())]
            
            for batch_idx in shuffled_train_idx.split(batch_size):
                self._step(dataset, batch_idx, _scaler)

            # Fast evaluation using safety chunking
            self.model.eval()
            if self.decoder_x is not None:
                self.decoder_x.eval()
            if self.decoder_y is not None:
                self.decoder_y.eval()
            with torch.no_grad():
                x_test = _index_batch(_eval_x_source, _eval_test_idx)
                y_test = _eval_y_source[_eval_test_idx, ...]
                mi_nats = self._safe_eval_mi(x_test, y_test, max_eval_samples, all_rows=True)

                if _do_epoch_train_eval:
                    x_etrain = _index_batch(_eval_x_source, _eval_epoch_train_eval_idx)
                    y_etrain = _eval_y_source[_eval_epoch_train_eval_idx, ...]
                    train_mi_nats = self._safe_eval_mi(x_etrain, y_etrain, max_eval_samples, all_rows=True)
                    train_history.append(train_mi_nats)

                # Per-epoch spectral history if requested (can be expensive, so optional)
                if track_spectral_history:
                    metrics_during = self._extract_spectral_metrics(
                        _index_batch(_eval_x_source, _eval_train_eval_idx),
                        _eval_y_source[_eval_train_eval_idx, ...],
                    )
                    metrics_tracked.append(metrics_during)

                # Per-epoch embedding tracking
                if _do_embed_tracking:
                    _zx_list, _zy_list = [], []
                    for _b_start in range(0, embed_track_n, batch_size):
                        _b_idx = embed_track_idx[_b_start:_b_start + batch_size]
                        _xb = _to_device(_index_batch(_eval_x_source, _b_idx), self.device)
                        _yb = _eval_y_source[_b_idx, ...].to(self.device)
                        _zx_b, _zy_b = self.model.get_embeddings(_xb, _yb)
                        _zx_list.append(_zx_b.cpu().numpy())
                        _zy_list.append(_zy_b.cpu().numpy())
                    embedding_history_x.append(np.concatenate(_zx_list, axis=0))
                    embedding_history_y.append(np.concatenate(_zy_list, axis=0))
                    if _do_rotation and rotated_embeddings_per_epoch:
                        _rot = compute_cross_covariance_rotation(
                            embedding_history_x[-1], embedding_history_y[-1],
                            whitening=self.whitening,
                        )
                        embedding_history_x_rotated.append(_rot['zx_rotated'])
                        embedding_history_y_rotated.append(_rot['zy_rotated'])
                        _rotation_singular_values_history.append(_rot['singular_values'])
                        if return_rotation_matrices:
                            _rotation_history_x.append(_rot['rotation_x'])
                            _rotation_history_y.append(_rot['rotation_y'])

            if np.isnan(mi_nats):
                nan_count += 1
                if nan_count >= nan_streak:
                    raise TrainingError(
                        f"Training aborted: {nan_count} consecutive NaN MI values "
                        f"(epochs {epoch + 2 - nan_count} to {epoch + 1}) reached the limit of Training("
                        f"nan_streak={nan_streak}). "
                        f"Check your learning_rate, batch_size and input data for "
                        f"numerical instability (for example exploding gradients or "
                        f"zero-variance channels)."
                    )
                warnings.warn(
                    f"NaN MI detected at epoch {epoch + 1} (consecutive NaN streak: "
                    f"{nan_count} of Training(nan_streak={nan_streak})). This step will be skipped for early stopping. "
                    f"If this persists, check your data and hyperparameters.",
                    UserWarning, stacklevel=user_stacklevel()
                )
            else:
                nan_count = 0
            history.append(mi_nats)
            _states.keep(epoch, self.model.state_dict(), history)

            # Smoothing (Custom or Default)
            if self.custom_smoothing_fn:
                smoothed_nats = self.custom_smoothing_fn(history)[-1]
            else:
                smoothed_nats = self._smooth(history, smoothing_sigma, median_window)[-1]
            
            has_valid_baseline = not np.isinf(best_mi)
            improvement = (smoothed_nats - best_mi) / (abs(best_mi) + 1e-8) if has_valid_baseline else float('inf')

            # Data augmentation: the training rows' windows move by one offset,
            # the same for every stream (neural_mi/data/plan.py). Drawn from the
            # shared generator, so every term of a difference moves its rows by
            # the same offset at the same epoch. No-op unless `dataset` was
            # built with a shifter.
            if shift_windows and _window_shifter is not None:
                _shift = _window_shifter.random_shift(_shift_generator)
                dataset.replace_rows(*_window_shifter.windows_at(_shift))

            if display_progress:
                epoch_iterator.set_description(f"Training | MI: {mi_nats * nats_to_bits:.3f}")

            # LR scheduler step
            if scheduler is not None:
                from torch.optim.lr_scheduler import ReduceLROnPlateau as _ROP
                if isinstance(scheduler, _ROP):
                    if not np.isnan(mi_nats):
                        scheduler.step(mi_nats)
                else:
                    scheduler.step()

            # Early stopping on the running smoothed curve. It decides when to
            # stop, not which network is evaluated.
            if not np.isnan(smoothed_nats) and (improvement > min_improvement or np.isinf(best_mi)):
                best_mi, no_improve = smoothed_nats, 0
            else:
                no_improve += 1
                
            if no_improve >= patience:
                logger.debug(f"Early stopping at epoch {epoch+1}.")
                break
        
        # 4. Finalization: the network at the epoch that epoch_rule picks from the smoothed held-out curve
        _smoothed_history = np.asarray(
            self.custom_smoothing_fn(history) if self.custom_smoothing_fn
            else self._smooth(history, smoothing_sigma, median_window)
        )
        if np.isnan(_smoothed_history).all():
            raise TrainingError("Training failed to produce a valid model checkpoint.")
        # Whether training ran to n_epochs. A run that stopped earlier had stopped improving, so the messages
        # suggest more epochs only when it did not.
        _ran_to_limit = len(history) == n_epochs
        best_ep, peak_ep, curve_diagnosis = choose_epoch(
            history, _smoothed_history, epoch_rule, _reach, ran_to_limit=_ran_to_limit,
            n_rows=actual_test_subset_size, level_noise=level_noise, start_noise=start_noise,
            resolved_noise=resolved_noise, fast_epochs=fast_epochs, fall_noise=fall_noise,
            clear_se=clear_se, rising_epochs=rising_epochs, rising_noise=rising_noise)
        _train_x = _index_batch(_eval_x_source, _eval_train_eval_idx)
        _train_y = _eval_y_source[_eval_train_eval_idx, ...]
        # The networks at the band's two ends, read on the same rows before the
        # network reported (epochs.py). The epoch read is evaluated below.
        band_first, band_last = top_band(_smoothed_history, actual_test_subset_size, top_se)
        _at_band = {}
        for _ep in sorted({band_first, band_last} - {best_ep}):
            self.model.load_state_dict(_states[_ep])
            with torch.no_grad():
                _at_band[_ep], _ = self._train_side(_train_x, _train_y, max_eval_samples)
        best_model_state = _states[best_ep]
        self.model.load_state_dict(best_model_state)

        with torch.no_grad():
            final_test_mi = self._safe_eval_mi(
                _index_batch(_eval_x_source, _eval_test_idx),
                _eval_y_source[_eval_test_idx, ...], max_eval_samples, all_rows=True)
            final_train_mi, _train_se = self._train_side(_train_x, _train_y, max_eval_samples)
        
        _scale = nats_to_bits  # 1/ln(2) for bits, 1.0 for nats -- same scale as every other reported MI
        _units = output_units

        # Ceiling diagnostics, for every estimator: even one without a hard
        # ceiling is informative about its distance from log(n_eval).
        # `eval_size` is the held-out sample count, and `train_eval_size` the
        # count behind the reported estimate (`train_mi`). They can differ, so
        # each has its own name and ceiling. Each side evaluates every row of its
        # subset, in blocks of at most max_eval_samples rows when the subset is
        # larger. Each block's rows are its own negatives, so the rows of one
        # block set the ceiling.
        _eval_size = actual_test_subset_size if actual_test_subset_size > 0 else None
        _train_eval_size = actual_train_subset_size if actual_train_subset_size > 0 else None
        _test_ceiling_mi = (np.log(_test_block_size) * _scale) if _test_block_size and _test_block_size >= 2 else None
        _train_ceiling_mi = (np.log(_train_block_size) * _scale) if _train_block_size and _train_block_size >= 2 else None
        _test_saturation = (final_test_mi * _scale / _test_ceiling_mi) if _test_ceiling_mi else None

        _rows = max(actual_train_subset_size, epoch_train_n if _do_epoch_train_eval else 0)
        if _rows > max_eval_samples:
            _blocks, _per_block = _blocks_of(_rows, max_eval_samples)
            logger.info(
                f"Train-side MI evaluated on all {_rows} rows in {_blocks} blocks of at most {_per_block} "
                f"rows, averaged. A single evaluation is limited to max_eval_samples={max_eval_samples}. "
                f"Each block uses its own rows as negatives, so the ceiling is log({_per_block}) "
                f"and the precision is that of all {_rows} rows. Raise max_eval_samples to evaluate "
                f"in fewer, larger blocks if memory allows."
            )
        # Does peak-epoch selection distinguish epochs at all? When the
        # smoothed test trace rides near its ceiling for most of training, the
        # argmax is close to a coin flip over flat noise, and the reported
        # best_epoch is arbitrary.
        _test_trace_saturated_fraction = None
        if _test_ceiling_mi is not None and _smoothed_history.size > 0:
            _valid = _smoothed_history[~np.isnan(_smoothed_history)]
            if _valid.size > 0:
                _test_trace_saturated_fraction = float(
                    np.mean((_valid * _scale) > saturation_fraction * _test_ceiling_mi)
                )
                if _test_trace_saturated_fraction > saturated_epoch_fraction:
                    warnings.warn(
                        f"The chosen epoch may be unreliable. "
                        f"{_test_trace_saturated_fraction:.0%} of the epochs of the smoothed held-out "
                        f"curve lie above Training(saturation_fraction={saturation_fraction:g}) of its "
                        f"ceiling ({_test_ceiling_mi:.3f} {_units}). That share is above "
                        f"Training(saturated_epoch_fraction={saturated_epoch_fraction:g}). With so much of "
                        f"the curve near its ceiling, the epoch that Training(epoch_rule=...) chooses is "
                        f"close to arbitrary. Raise max_eval_samples, or set peak_fraction below 1 to take "
                        f"the value at an earlier epoch, before the curve reaches its ceiling.",
                        UserWarning, stacklevel=user_stacklevel()
                    )

        # All-negative flag (from test MI history; warning deferred until _raw_train_mi is set)
        valid_history = [v for v in history if not np.isnan(v)]
        _all_mi_negative = bool(valid_history and max(valid_history) <= 0)

        # At this point the model is loaded at best_ep; final_train_mi is the fresh eval there.
        _best_ep_train_mi = final_train_mi  # save for train_mi_at_peak reporting
        _at_band.setdefault(best_ep, final_train_mi)
        _band = (_at_band[band_first], _at_band[band_last])

        # Conservative epoch: the first epoch whose smoothed test MI reaches
        # peak_fraction of the maximum, when that is earlier than the epoch read.
        # Its network is evaluated afresh, then the best-epoch network is restored.
        _conservative_ep = None
        _conservative_train_mi = None
        _read_se = None
        if peak_fraction < 1.0:
            _peak = _smoothed_history[peak_ep]
            _conservative_ep = (min(best_ep, int(np.flatnonzero(_smoothed_history >= peak_fraction * _peak)[0]))
                                if _peak > 0 else best_ep)
            if _conservative_ep != best_ep:
                self.model.load_state_dict(_states[_conservative_ep])
                with torch.no_grad():
                    _conservative_train_mi, _read_se = self._train_side(_train_x, _train_y, max_eval_samples)
                self.model.load_state_dict(best_model_state)
            else:
                _conservative_train_mi = _best_ep_train_mi

        # Assign final_train_mi and _raw_train_mi
        if _conservative_train_mi is not None:
            final_train_mi = _conservative_train_mi
            _raw_train_mi = _conservative_train_mi
        else:
            _raw_train_mi = _best_ep_train_mi  # peak_fraction == 1.0 path

        # What the held-out curve says about the epoch read: its shape, and
        # whether the estimate read at the band's two ends differs by more than
        # band_share of the estimate. A curve that never rose above zero has its
        # own message below, and so does a reading at or below zero.
        _read_ep = best_ep if _conservative_ep is None else _conservative_ep
        # The standard error of the estimate read: at the conservative epoch when peak_fraction chose one.
        _read_se = _train_se if _read_se is None else _read_se
        if curve_diagnosis == 'ok' and _raw_train_mi > 0 and abs(_band[1] - _band[0]) > band_share * _raw_train_mi:
            curve_diagnosis = 'flat top'
        # The held-out value of the network read: the curve at the epoch read, on the rows every epoch scores.
        _held_at_read = final_test_mi if _read_ep == best_ep else history[_read_ep]

        # All-negative warning and zeroing (now that _raw_train_mi is correctly set)
        if _all_mi_negative:
            warnings.warn(
                f"All test MI values in the training history are non-positive "
                f"(max test MI = {max(valid_history) * _scale:.4f} {_units} at epoch {best_ep}). "
                f"The model learned no representation that generalises. This usually "
                f"means {'too few epochs, ' if _ran_to_limit else ''}too high a learning rate or degenerate data. "
                f"Train MI is reported as 0 {_units}. The raw train MI was "
                f"{_raw_train_mi * _scale:.4f} {_units} and most likely reflects overfitting. "
                f"{'Raise n_epochs, lower' if _ran_to_limit else 'Lower'} learning_rate or inspect the data.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
            final_train_mi = 0.0
        elif final_train_mi is not None and final_train_mi < 0:
            # The training-side value at the reported epoch came out below zero.
            # MI cannot be negative, so it is reported as 0 like the case above,
            # with the measured value kept as raw_train_mi. Whether the network
            # learned something decides what that means: a network that learned nothing
            # gives a held-out value within noise of zero, and a held-out value clearly
            # above zero contradicts the negative training value
            # (stands_above_zero, the rule that combining terms follows too).
            if stands_above_zero(_held_at_read, _eval_size, clear_se):
                warnings.warn(
                    f"The train MI at the reported epoch is negative "
                    f"({final_train_mi * _scale:.4f} {_units}) while the test MI "
                    f"({_held_at_read * _scale:.4f} {_units}) stands more than Training(clear_se={clear_se:g}) standard "
                    f"errors above zero on its {_eval_size} rows. The two values of the network "
                    f"contradict each other, and MI cannot be negative. Train MI is reported as 0 "
                    f"{_units} and the measured value is kept as raw_train_mi. This usually means "
                    f"{'too few epochs or ' if _ran_to_limit else ''}too few samples for the network to learn the "
                    f"dependence. Data far from unit scale can also cause it when the encoders do not scale "
                    f"their input.",
                    UserWarning,
                    stacklevel=user_stacklevel(),
                )
            else:
                warnings.warn(
                    f"The train MI at the reported epoch is negative "
                    f"({final_train_mi * _scale:.4f} {_units}) while the test MI "
                    f"({_held_at_read * _scale:.4f} {_units}) is within Training(clear_se={clear_se:g}) standard errors "
                    f"of zero on its {_eval_size} rows. The network learned nothing distinguishable "
                    f"from zero. A dependence of zero gives the same result. Train MI is reported as "
                    f"0 {_units} and the measured value is kept as raw_train_mi. When the data should "
                    f"hold a dependence, {'more epochs or samples' if _ran_to_limit else 'more samples'} may "
                    f"resolve it.",
                    UserWarning,
                    stacklevel=user_stacklevel(),
                )
            final_train_mi = 0.0

        # The warnings about the value the run reports, now that it is final: the curve's (which states the
        # values when the curve did not resolve), each side's ceiling, and a held-out value far below the
        # estimate. A curve that never rose above zero has had its own message.
        if not (curve_diagnosis == 'not resolved' and _all_mi_negative):
            warn_about_curve(curve_diagnosis, _read_ep, peak_ep, _reach, n_epochs, _units,
                             held_out=_eval_size if too_few_held_out(_eval_size or 0, batch_size) else None,
                             values=(final_train_mi * _scale, _raw_train_mi * _scale, _held_at_read * _scale),
                             band=(band_first, band_last, _band[0] * _scale, _band[1] * _scale),
                             resolved_noise=resolved_noise, clear_se=clear_se, rising_noise=rising_noise,
                             rising_epochs=rising_epochs, fall_noise=fall_noise, fast_epochs=fast_epochs,
                             top_se=top_se, band_share=band_share, ran_to_limit=_ran_to_limit)
        _train_saturation = (final_train_mi * _scale / _train_ceiling_mi) if _train_ceiling_mi else None
        _ceiling_side = None
        if self.log_n_ceiling and final_train_mi > 0:
            _ceiling_side = warn_about_ceiling(
                final_train_mi * _scale, _held_at_read * _scale, _train_ceiling_mi, _test_ceiling_mi,
                _train_block_size, _test_block_size, len(test_idx), _units, ceiling_fraction)
        if (curve_diagnosis != 'not resolved' and _ceiling_side != 'training'
                and falls_short(final_train_mi, _held_at_read, _read_se, _eval_size, gap_share, clear_se)):
            warn_about_gap(final_train_mi * _scale, _held_at_read * _scale, _units, gap_share, clear_se)

        results = {
            'train_mi': final_train_mi,
            'raw_train_mi': _raw_train_mi,
            'test_mi': final_test_mi,
            'best_epoch': best_ep,
            'peak_epoch': peak_ep,
            'curve_diagnosis': curve_diagnosis,
            'band_first_epoch': band_first,
            'band_last_epoch': band_last,
            'band_low': min(_band),
            'band_high': max(_band),
            'test_mi_history': history,
            'all_mi_negative': _all_mi_negative,
        }
        if _shifting_active:
            # Any post-training read of the dataset (e.g. task.py's
            # return_embeddings extraction) must use this frozen, pre-shift
            # snapshot instead of dataset.x_data/y_data directly -- those
            # rows reflect whatever shift was last applied during
            # training, not the canonical view best_model_state was scored
            # against.
            results['_frozen_eval_x'] = _eval_x_source
            results['_frozen_eval_y'] = _eval_y_source
        if _eval_size is not None:
            # eval_size, the held-out rows every evaluation scores. Its ceiling
            # is log(rows per block), not log(batch_size).
            results['eval_size'] = _eval_size
            results['test_eval_blocks'] = _test_blocks
            results['test_ceiling_mi'] = _test_ceiling_mi
            results['test_saturation'] = _test_saturation
        if _train_eval_size is not None:
            # train_eval_size, the sample count behind the reported estimate
            # (train_mi). It can exceed eval_size, and it is the ceiling that
            # applies to the number the caller is shown.
            results['train_eval_size'] = _train_eval_size
            results['train_eval_blocks'] = _train_blocks
            results['train_ceiling_mi'] = _train_ceiling_mi
            results['train_saturation'] = _train_saturation
        if _test_trace_saturated_fraction is not None:
            results['test_trace_saturated_fraction'] = _test_trace_saturated_fraction
        if _conservative_ep is not None:
            results['conservative_epoch'] = _conservative_ep
            results['train_mi_at_peak'] = _best_ep_train_mi
        if _do_epoch_train_eval:
            results['train_mi_history'] = train_history

        if track_spectral_history:
            results['spectral_metrics_history'] = metrics_tracked

        if _do_embed_tracking:
            results['embedding_history_x'] = embedding_history_x
            results['embedding_history_y'] = embedding_history_y
            results['embedding_track_n'] = embed_track_n

        if _do_rotation:
            if rotated_embeddings_per_epoch:
                # Per-epoch mode: rotation already computed inside the loop.
                results['embedding_history_x_rotated'] = embedding_history_x_rotated
                results['embedding_history_y_rotated'] = embedding_history_y_rotated
                results['embedding_rotation_singular_values'] = _rotation_singular_values_history
                if return_rotation_matrices:
                    results['embedding_rotation_history_x'] = _rotation_history_x
                    results['embedding_rotation_history_y'] = _rotation_history_y
            else:
                # Global mode: derive one rotation from the best epoch's stored embeddings
                # (best_ep indexes into embedding_history_x since both are populated every epoch),
                # then apply it uniformly to every epoch's history so the coordinate system is
                # consistent across epochs.
                _ref_ep = min(best_ep, len(embedding_history_x) - 1)
                _rot = compute_cross_covariance_rotation(
                    embedding_history_x[_ref_ep], embedding_history_y[_ref_ep],
                    whitening=self.whitening,
                )
                U, V = _rot['rotation_x'], _rot['rotation_y']
                for _zx_ep, _zy_ep in zip(embedding_history_x, embedding_history_y):
                    _zx_c = _zx_ep - _zx_ep.mean(axis=0, keepdims=True)
                    _zy_c = _zy_ep - _zy_ep.mean(axis=0, keepdims=True)
                    embedding_history_x_rotated.append(_zx_c @ U)
                    embedding_history_y_rotated.append(_zy_c @ V)
                results['embedding_history_x_rotated'] = embedding_history_x_rotated
                results['embedding_history_y_rotated'] = embedding_history_y_rotated
                results['embedding_rotation_singular_values'] = _rot['singular_values']
                if return_rotation_matrices:
                    results['embedding_rotation_x'] = U
                    results['embedding_rotation_y'] = V

        # Optionally evaluate reconstruction loss for decoder-augmented training
        if self.decoder_x is not None or self.decoder_y is not None:
            with torch.no_grad():
                # Evaluate on train eval subset
                _tx = _to_device(_index_batch(_eval_x_source, _eval_train_eval_idx), self.device)
                _ty = _eval_y_source[_eval_train_eval_idx, ...].to(self.device)
                _zx, _zy = self.model.get_embeddings(_tx, _ty)  # uses existing no_grad method
                _mi_coeff = self.beta if self.use_variational else 1.0
                _recon_loss = 0.0
                if self.decoder_x is not None:
                    _recon_x = self.decoder_x(_zx)
                    _recon_loss += _mi_coeff * self.decoder_lambda_x * float(
                        self._decoder_loss(_recon_x, _tx, self.decoder_output_activation_x).item())
                if self.decoder_y is not None:
                    _recon_y = self.decoder_y(_zy)
                    _recon_loss += _mi_coeff * self.decoder_lambda_y * float(
                        self._decoder_loss(_recon_y, _ty, self.decoder_output_activation_y).item())
            results['decoder_recon_loss'] = _recon_loss

        # 5. Final spectral metrics (pr_eig, pr_singular, spectrum) of the network
        # that gives the reported estimate: at the conservative epoch when
        # peak_fraction chose one, else at the best epoch. They are independent of
        # track_spectral_history above and need a critic that embeds each side.
        # The concat critic has no embeddings to take a spectrum of.
        if embeds_each_side(self.model):
            if _read_ep != best_ep:
                self.model.load_state_dict(_states[_read_ep])
            results.update(self._extract_spectral_metrics(
                _index_batch(_eval_x_source, _eval_train_eval_idx),
                _eval_y_source[_eval_train_eval_idx, ...],
            ))
            if _read_ep != best_ep:
                self.model.load_state_dict(best_model_state)

        return results

    def _amp_scaler(self):
        """A gradient scaler when mixed precision is on, which it can be only on CUDA, else None."""
        if self.device.type == 'cuda' and (self.use_amp is True or self.use_amp == 'auto'):
            return torch.amp.GradScaler('cuda')
        return None

    def _train_mode(self) -> None:
        for net in (self.model, self.decoder_x, self.decoder_y):
            if net is not None:
                net.train()

    def _step(self, dataset, batch_idx: torch.Tensor, scaler) -> None:
        """One optimisation step on the rows ``batch_idx``, with :meth:`_amp_scaler`'s scaler."""
        self.optimizer.zero_grad()
        x_batch, y_batch = dataset[batch_idx]
        x_batch, y_batch = _to_device(x_batch, self.device), y_batch.to(self.device)
        if self.aug_params_x:
            x_batch = apply_augmentations(x_batch, self.aug_params_x)
        if self.aug_params_y:
            y_batch = apply_augmentations(y_batch, self.aug_params_y)
        _fwd_ctx = (torch.autocast(device_type='cuda')
                    if scaler is not None else contextlib.nullcontext())
        with _fwd_ctx:
            scores, kl_loss = self.model(x_batch, y_batch)
            mi_estimate = self.estimator_fn(scores, **self.estimator_params)
            # In the bottleneck Lagrangian beta scales everything on the
            # relevance side, the MI term and both reconstructions alike.
            # Keeping the reconstructions inside it is what lets the
            # lambdas stay relative to the MI term: without it, changing
            # beta would silently re-weight reconstruction against MI.
            mi_coeff = self.beta if self.use_variational else 1.0
            if self.use_variational:
                loss = kl_loss - self.beta * mi_estimate
            else:
                loss = -mi_estimate
            # Optional decoder reconstruction loss
            if self.decoder_x is not None or self.decoder_y is not None:
                z_x, z_y = self.model.get_training_embeddings(x_batch, y_batch)
                if self.decoder_x is not None:
                    recon_x = self.decoder_x(z_x)
                    loss = loss + mi_coeff * self.decoder_lambda_x * self._decoder_loss(
                        recon_x, x_batch, self.decoder_output_activation_x)
                if self.decoder_y is not None:
                    recon_y = self.decoder_y(z_y)
                    loss = loss + mi_coeff * self.decoder_lambda_y * self._decoder_loss(
                        recon_y, y_batch, self.decoder_output_activation_y)
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if self.gradient_clip_val is not None:
            # Clip gradients across model + decoder parameters
            if scaler is not None:
                scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_([p for net in (self.model, self.decoder_x, self.decoder_y)
                                      if net is not None for p in net.parameters()], self.gradient_clip_val)
        if scaler is not None:
            scaler.step(self.optimizer)
            scaler.update()
        else:
            self.optimizer.step()

    def seconds_per_step(self, dataset, batch_size: int, n_steps: int = 20, n_warmup: int = 5) -> float:
        """Wall time of one training step on this trainer's device, after ``n_warmup`` untimed
        steps that let the device settle. The steps train the network, so time a trainer that
        is thrown away afterwards."""
        scaler = self._amp_scaler()
        rows = torch.randperm(len(dataset))
        self._train_mode()
        for k in range(n_warmup + n_steps):
            if k == n_warmup:
                _synchronize(self.device)
                start = time.perf_counter()
            self._step(dataset, rows[(torch.arange(batch_size) + k * batch_size) % len(rows)], scaler)
        _synchronize(self.device)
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
            Ground-truth input, same shape as *recon*.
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

    def _safe_eval_mi(self, x: torch.Tensor, y: torch.Tensor, max_samples: int, all_rows: bool = False) -> float:
        """Evaluates the MI on the given rows, never on more than max_samples at once.

        Up to max_samples rows are evaluated in one go. Above that, the held-out
        side (``all_rows=False``) draws one random subset of max_samples rows, and
        the train side (``all_rows=True``) evaluates every row in blocks of at most
        max_samples and averages the blocks, weighted by their sizes. Row r goes to
        block r % n_blocks, so every block spans the whole set. Each block is an
        ordinary evaluation whose own rows are its negatives: the average keeps
        the bound and the ceiling of one block, log(rows per block), and the
        precision of all the rows.

        Parameters
        ----------
        x, y : torch.Tensor
            The rows to evaluate.
        max_samples : int
            The most rows a single evaluation uses, which bounds its memory.
        all_rows : bool, optional
            Evaluate every row, in blocks if needed, instead of a random subset.
        """
        n_samples = _batch_size_of(x)
        if n_samples < 2:
            return float('nan')

        if all_rows:
            values, sizes = self._eval_blocks(x, y, max_samples)
            result = float(np.average(values, weights=sizes))
        elif n_samples <= max_samples:
            result = self._eval_mi(x, y)
        else:
            idx_t = torch.from_numpy(self._rng.choice(n_samples, max_samples, replace=False))
            result = self._eval_mi(_index_batch(x, idx_t), y[idx_t])

        if np.isnan(result):
            warnings.warn(
                "MI evaluation returned NaN. This may indicate numerical instability, "
                "a degenerate batch or exploding gradients. Check your learning_rate, "
                "batch_size and input data for anomalies.",
                UserWarning, stacklevel=user_stacklevel()
            )
        return result

    def _eval_blocks(self, x: torch.Tensor, y: torch.Tensor, max_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """The MI of every row in blocks of at most max_samples rows, and the blocks' sizes. Row r goes to
        block r % n_blocks, so every block spans the whole set."""
        n_samples = _batch_size_of(x)
        n_blocks = -(-n_samples // max_samples)
        blocks = [torch.arange(b, n_samples, n_blocks) for b in range(n_blocks)]
        return (np.array([self._eval_mi(_index_batch(x, idx), y[idx]) for idx in blocks]),
                np.array([len(idx) for idx in blocks]))

    def _train_side(self, x: torch.Tensor, y: torch.Tensor, max_samples: int) -> Tuple[float, float]:
        """The training-side estimate on every row, and its standard error."""
        values, sizes = self._eval_blocks(x, y, max_samples)
        return float(np.average(values, weights=sizes)), standard_error(values, int(sizes.sum()))

    def _eval_mi(self, x: torch.Tensor, y: torch.Tensor) -> float:
        scores, _ = self.model(_to_device(x, self.device), y.to(self.device))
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
        return self.estimator_fn(scores, **self.estimator_params).item()

    def _extract_spectral_metrics(self, x: torch.Tensor, y: torch.Tensor) -> Dict[str, Any]:
        """Extracts embeddings and computes cross-covariance spectral metrics.

        Always returns both participation-ratio variants (``pr_eig``,
        ``pr_singular``) plus the raw spectrum (singular values) they were
        computed from, ``effective_rank``/``spectral_entropy`` are omitted
        since they're cheaply derivable from the spectrum if ever needed.
        """
        self.model.eval()
        with torch.no_grad():
            zx, zy = self.model.get_embeddings(_to_device(x, self.device), y.to(self.device))

        spectrum = compute_cross_covariance_spectrum(zx, zy, whitening=self.whitening)
        metrics = compute_spectral_metrics(spectrum)

        results = {
            'whitening': self.whitening,
            'pr_eig': metrics['pr_eig'],
            'pr_singular': metrics['pr_singular'],
            'spectrum': spectrum,
        }
            
        return results

    @staticmethod
    def _smoothing_reach(sigma: float, med_win: int) -> int:
        """How many later epochs the smoothed value at an epoch depends on (see _smooth):
        half the median window plus the Gaussian's radius, which scipy cuts at 4 sigma."""
        return (med_win // 2 if med_win > 1 else 0) + (int(4.0 * sigma + 0.5) if sigma > 0 else 0)

    def _smooth(self, arr: List[float], sigma: float, med_win: int) -> np.ndarray:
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
        
