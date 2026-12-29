# neural_mi/defaults.py
"""
Centralized definition of default parameters and allowed keys for validation.
"""
import copy
import os
from collections.abc import Callable
from typing import Any, Dict, Mapping, Optional

import torch

# The kinds of value that a setting of the form of track_train_mi takes: True or False, a count of rows, a share of the
# rows or 'full' (training.split.subset_rows).
_TRACKED = ({'type': bool}, {'type': int, 'min': 0}, {'type': float, 'min': 0.0, 'max': 1.0}, {'words': ('full',)})

# Every setting of a call. Each entry is a dictionary with the type of the setting and its default. A number has
# its bounds. 'min' and 'max' take their bound, and 'above' and 'below' do not. A setting of numbers that also takes
# words lists them ('words'). A list gives the entry of each item ('items'). A limit that the code only compares with
# a measured value also takes infinity ('infinite'). places.check_value reads an entry and takes a NumPy number as the
# number of Python. A group reads None as a setting that is not set, so an entry takes None only where its default is
# None.
BASE_PARAMS_SCHEMA = {
    # Trainer parameters
    'max_epochs': {'type': int, 'min': 1, 'default': 300},
    'learning_rate': {'type': float, 'min': 0.0, 'default': 5e-4},
    'batch_size': {'type': int, 'min': 2, 'default': 128},
    # Training stops once the smoothed held-out curve has not improved for
    # `patience` epochs, and max_epochs caps a curve that keeps improving. Shifted
    # windows keep the curve rising for longer, and a curve without shifting often
    # tops early and falls.
    'patience': {'type': int, 'min': 0, 'default': 30},
    'units': {'type': str, 'default': 'bits'},
    # None keeps the level that nmi.set_verbosity set.
    'verbose': {'type': (bool, type(None)), 'default': None},
    'show_progress': {'type': bool, 'default': True},
    # The call warns when it trains more networks than this, the runs of a permutation test included.
    'warn_networks_above': {'type': int, 'min': 1, 'default': 100},
    'device': {'type': (str, type(None), torch.device), 'default': None},
    'split_method': {'type': str, 'default': 'blocked'},
    # Every epoch the windows a processor cuts start one offset later, the same
    # for every stream, drawn within one step (neural_mi/data/plan.py).
    'use_random_window_offset': {'type': bool, 'default': True},
    'curve_smoothing_sigma': {'type': float, 'min': 0.0, 'default': 1.0},
    'curve_median_window': {'type': int, 'min': 1, 'default': 5},
    # A function of the caller that smooths the held-out curve in place of the two filters above.
    'custom_smoothing_fn': {'type': (object, type(None)), 'default': None},
    'min_improvement_fraction': {'type': float, 'min': 0.0, 'infinite': True, 'default': 0.001},
    'max_eval_rows': {'type': int, 'min': 2, 'default': 5000},
    'train_eval_rows': {'type': (int, str, type(None)), 'min': 1, 'words': ('full',), 'default': None},
    'test_eval_rows': {'type': (int, str, type(None)), 'min': 2, 'words': ('full',), 'default': None},
    'split_gap_fraction': {'type': float, 'min': 0.0, 'default': 0.5},
    'track_embedding_spectrum': {'type': bool, 'default': False},
    'return_embeddings': {'type': bool, 'default': False},
    # Normalization applied to the embeddings before the cross-covariance SVD
    # behind both the participation ratios and the rotated embeddings.
    'embedding_whitening_method': {'type': str, 'default': 'std'},
    'use_spectral_norm': {'type': bool, 'default': True},
    # An encoder's input with its units and offset removed by the training rows'
    # statistics, saved with the network: True scales each stream as its kind asks
    # (data.processors.stream_scaling), and False leaves every input as it is.
    'use_input_scaling': {'type': bool, 'default': True},
    # Every score of a critic the library builds starts at exactly zero
    # (BaseCritic.start_at_zero), so the start does not depend on the data's
    # dimension or on the spread of the first scores.
    'use_zero_start': {'type': bool, 'default': True},
    # An MLP encoder adds a linear map from its input to its embedding, which
    # starts closed (embeddings.MLP).
    'use_linear_path': {'type': bool, 'default': True},
    # The nonlinearity of every rectified hidden layer the library builds
    # (embeddings.ACTIVATIONS): in the MLP, CNN, CNN2D, TCN, transformer and
    # DeepSets encoders, the MLP heads and the decoders that mirror them.
    'activation': {'type': str, 'default': 'leaky_relu'},
    # A first embedding layer with more parameters than this is noted at the info
    # level: it may overfit a small dataset.
    'warn_first_layer_parameters_above': {'type': int, 'min': 0, 'default': 500_000},
    'use_decoder': {'type': bool, 'default': False},
    'reconstruction_weight': {'type': float, 'min': 0.0, 'default': 0.001},
    'reconstruction_weight_x': {'type': (float, type(None)), 'min': 0.0, 'default': None},
    'reconstruction_weight_y': {'type': (float, type(None)), 'min': 0.0, 'default': None},
    'decoder_output_activation_x': {'type': str, 'default': 'linear'},
    'decoder_output_activation_y': {'type': str, 'default': 'linear'},
    'max_gradient_norm': {'type': (float, type(None)), 'min': 0.0, 'default': None},
    'save_best_model_path': {'type': (str, os.PathLike, type(None)), 'default': None},
    'estimator': {'type': str, 'default': 'infonce'},
    # The options of the estimators, each a key of its own. An estimator reads only its own options, the
    # arguments of its function (estimators.options_of).
    # A number, or 'none' for no clip.
    'clip': {'type': (float, str), 'min': 0.0, 'words': ('none',), 'infinite': True, 'default': 5.0},
    'n_neighbors': {'type': int, 'min': 1, 'default': 4},
    'gaussianize': {'type': bool, 'default': True},
    # A number of rows, or 'auto' for the autocorrelation time of the rows.
    'exclusion_window': {'type': (int, str), 'min': 0, 'words': ('auto',), 'default': 'auto'},
    'warn_tied_fraction_above': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.5},
    # Small enough to keep the differences between the neighbouring samples of a slow signal. A transfer entropy reads
    # these differences.
    'ridge_fraction': {'type': float, 'min': 0.0, 'default': 1e-12},
    'warn_rows_per_dimension_below': {'type': float, 'min': 0.0, 'default': 10.0},
    # Online augmentations applied per-batch during training only.
    # augmentation_params applies to both X and Y unless overridden by _x/_y.
    # Set augmentation_params_x or augmentation_params_y to {} to disable for one variable.
    'augmentation_params':   {'type': dict, 'default': {}},
    'augmentation_params_x': {'type': (dict, type(None)), 'default': None},
    'augmentation_params_y': {'type': (dict, type(None)), 'default': None},
    'use_variational': {'type': bool, 'default': False},
    'mi_weight': {'type': float, 'min': 0.0, 'default': 1024.0},
    'train_fraction': {'type': float, 'above': 0.0, 'below': 1.0, 'default': 0.9},
    'n_test_blocks': {'type': int, 'min': 1, 'default': 5},
    'optimizer': {'type': (str, type), 'default': 'adam'},
    'optimizer_params': {'type': dict, 'default': {}},
    'learning_rate_factor_head': {'type': (float, int, type(None)), 'min': 0.0, 'default': None},  # Hybrid only; None → same LR as encoders
    'scheduler': {'type': (str, type, type(None)), 'default': None},
    'scheduler_params': {'type': dict, 'default': {}},
    # Per-epoch train MI tracking, yielding 'train_mi_history'.
    #   False, no per-epoch train evaluation.
    #   True, a fixed subset of up to max_eval_rows training rows, drawn apart from train_mi's.
    #   int >= 1, exactly that many training samples.
    #   float (0, 1), that fraction of the training set.
    #   1.0 / 'full', the entire training set, uncapped.
    # An unrecognised value raises instead of silently disabling tracking.
    'track_train_mi': {'type': (bool, float, int, str), 'kinds': _TRACKED, 'default': False},

    # Per-epoch embedding tracking.
    # Controls whether embeddings are extracted and stored at every epoch.
    # Mirroring track_train_mi style:
    #   False, no tracking (the default).
    #   True, track first 512 samples.
    #   int >= 1, track exactly that many samples (first N in the dataset).
    #   float (0, 1), track that fraction of the dataset.
    #   'full', track all samples (emits a UserWarning about memory cost).
    # The tracked subset is always the *first* N samples so that user-supplied
    # labels (passed to result.animate()) align with the original data ordering.
    'track_embeddings': {'type': (bool, float, int, str), 'kinds': _TRACKED, 'default': False},
    'return_rotated_embeddings': {'type': bool, 'default': False},
    # False (default): one global rotation derived from the best epoch, applied to all
    # tracked epochs uniformly (consistent coordinate system across epochs).
    # True: each tracked epoch gets its own SVD-based rotation (shows structure emerging).
    'rotate_each_epoch': {'type': bool, 'default': False},
    # Whether to include U and V (the rotation matrices) in the result.
    'return_rotation_matrices': {'type': bool, 'default': False},

    # Model architecture parameters
    'use_shared_encoder': {'type': bool, 'default': False},
    'embedding_dim': {'type': int, 'min': 1, 'default': 64},
    # hidden_dim may be an int (uniform width) or a list of ints (per-layer widths).
    # When a list is given, n_layers is inferred from the list length and any
    # explicit n_layers value is ignored for the layers that receive a list.
    'hidden_dim': {'type': (int, list), 'min': 1, 'items': {'type': int, 'min': 1}, 'default': 64},
    'n_layers': {'type': int, 'min': 0, 'default': 2},
    'n_layers_head': {'type': (int, type(None)), 'min': 1, 'default': None},  # Hybrid critic head; None → max(1, n_layers-1)
    'hidden_dim_head': {'type': (int, list, type(None)), 'min': 1, 'items': {'type': int, 'min': 1}, 'min_items': 1,
                        'default': None},  # Hybrid critic head; None → min(64, hidden_dim)
    'critic': {'type': str, 'default': 'separable'},
    'encoder': {'type': str, 'default': 'mlp'},  # a name of models.embeddings.ENCODERS or of torchvision
    'kernel_size': {'type': int, 'min': 1, 'default': 3}, # CNN/TCN
    'pooling_method': {'type': str, 'default': 'flatten'},   # CNN: 'flatten' keeps every position, 'mean' averages
    'use_bidirectional': {'type': bool, 'default': False}, # RNN
    'n_heads': {'type': int, 'min': 1, 'default': 4}, # Transformer
    # Per-side encoder overrides. None means "same as X" throughout.
    'encoder_y': {'type': str, 'default': None},
    'embedding_dim_y': {'type': int, 'min': 1, 'default': None},
    'hidden_dim_y': {'type': (int, list), 'min': 1, 'items': {'type': int, 'min': 1}, 'default': None},
    'n_layers_y': {'type': int, 'min': 0, 'default': None},
    'custom_encoder_y': {'type': type, 'default': None},
    'max_rows_at_once': {'type': int, 'min': 1, 'default': 512}, # Critic chunking
    'dropout': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.0},
    # 'auto' is layer normalisation for the hybrid critic of dimensionality()
    # and none otherwise. Layer norm stops the fits of that analysis from stalling. It
    # also divides out each sample's overall scale and the information it carries.
    'norm_layer': {'type': str, 'default': 'auto'},
    # Whether embedding layers carry bias terms. Without them the network is
    # positively homogeneous, so an all-zero input embeds to exactly zero.
    # A mean-centring `norm_layer` is served by an affine-free RMSNorm when
    # this is off, since centring would otherwise undo the property.
    'use_bias': {'type': bool, 'default': True},
    # The weights of a network of torchvision, and an encoder that stays fixed while a head on top of it trains.
    # The switches of Y apply to a Y side with an encoder of its own. Unset, such a side has neither, and a
    # Y side without an encoder of its own follows X.
    'use_pretrained_weights': {'type': bool, 'default': False},
    'freeze_encoder': {'type': bool, 'default': False},
    'use_pretrained_weights_y': {'type': (bool, type(None)), 'default': None},
    'freeze_encoder_y': {'type': (bool, type(None)), 'default': None},

    # Settings that the call passes down to its tasks: the caller's objects and indices. Each task reads its streams
    # from the plan of its rows (data.plan.Stream).
    'custom_critic': {'type': (object, type(None))}, # class or function that builds the critic
    'custom_encoder': {'type': (type, type(None))},
    'train_indices': {'type': (object, type(None))}, # numpy array
    'test_indices': {'type': (object, type(None))},
    # A lag of a grid (lag=[...] or sweep_grid={'lag': [...]}): samples, or seconds for a signal with a clock.
    'lag': {'type': (int, float)},
    # Reproducibility, used by engine.run and by the tasks
    'seed': {'type': (int, type(None)), 'min': 0, 'max': 2 ** 32 - 1, 'default': None},

    # Conservative epoch selection:
    # 1.0 (default) → the values are read at the epoch that epoch_selection_method picks.
    # < 1.0          → they are read at the first epoch where the smoothed test MI ≥ peak_fraction * its
    #                  maximum, when that epoch is the earlier one. This gives a more conservative train-MI
    #                  estimate. The train MI at the epoch that epoch_selection_method picks is then in
    #                  result.repeats as 'train_mi_at_peak'.
    'peak_fraction': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 1.0},
    # The epoch of the held-out curve at which the reported values are taken: the earliest at its top
    # ('plateau_start') or its maximum ('peak'). See neural_mi/training/epochs.py.
    'epoch_selection_method': {'type': str, 'default': 'plateau_start'},
    # How the held-out curve is judged (neural_mi/training/epochs.py), in units of the
    # curve's epoch-to-epoch noise, of standard errors or of epochs.
    # The level of the top is the median of the smoothed values within top_within_noise noise
    # units of the maximum. The plateau starts at the first epoch within plateau_start_within_noise noise
    # units of that level.
    'top_within_noise': {'type': float, 'min': 0.0, 'default': 2.0},
    'plateau_start_within_noise': {'type': float, 'min': 0.0, 'default': 0.5},
    # The top must stand resolved_above_noise noise units above zero to count as resolved.
    'resolved_above_noise': {'type': float, 'min': 0.0, 'infinite': True, 'default': 8.0},
    # A top reached within the smoothing's reach of the start that falls by more than
    # too_fast_fall_noise noise units within too_fast_fall_epochs epochs came too fast.
    'too_fast_fall_epochs': {'type': int, 'min': 0, 'default': 8},
    'too_fast_fall_noise': {'type': float, 'min': 0.0, 'infinite': True, 'default': 3.0},
    # The band: the epochs whose smoothed held-out value lies within band_within_se standard
    # errors of the curve's top, which the held-out rows cannot tell apart. A band
    # whose two ends give estimates further apart than flat_top_change_fraction of the estimate
    # is a flat top.
    'band_within_se': {'type': float, 'min': 0.0, 'default': 1.0},
    'flat_top_change_fraction': {'type': float, 'min': 0.0, 'infinite': True, 'default': 0.3},
    # A held-out value more than above_zero_se standard errors above zero shows that the
    # network learned something.
    'above_zero_se': {'type': float, 'min': 0.0, 'infinite': True, 'default': 3.0},
    # A curve that rose by still_rising_noise noise units over its last still_rising_epochs epochs,
    # when training ran to its limit, was still rising.
    'still_rising_epochs': {'type': int, 'min': 1, 'default': 20},
    'still_rising_noise': {'type': float, 'min': 0.0, 'infinite': True, 'default': 3.0},
    # A value above warn_ceiling_fraction_above of its InfoNCE ceiling, log of the rows per
    # evaluation, is near that ceiling.
    'warn_ceiling_fraction_above': {'type': float, 'min': 0.0, 'infinite': True, 'default': 0.85},
    # The chosen epoch may be unreliable when more than warn_saturated_epoch_fraction_above of the
    # smoothed held-out curve lies above saturated_above_ceiling_fraction of its ceiling.
    'saturated_above_ceiling_fraction': {'type': float, 'min': 0.0, 'infinite': True, 'default': 0.9},
    'warn_saturated_epoch_fraction_above': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.5},
    # The held-out value of the network at the chosen epoch falls short of a positive estimate when the
    # difference is more than warn_held_out_shortfall_above of the estimate and more than above_zero_se
    # standard errors of the difference.
    'warn_held_out_shortfall_above': {'type': float, 'min': 0.0, 'infinite': True, 'default': 0.5},
    # A quantity combined from several terms warns when an error in a term reaches
    # its value amplified this many times (neural_mi/analysis/quantity.py).
    'warn_error_amplification_above': {'type': float, 'min': 1.0, 'infinite': True, 'default': 10.0},

    # The data check (neural_mi/data/check.py), read from Preprocessing(...).
    # A stream's typical channel scale more than warn_scale_factor_above from unit scale warns.
    'warn_scale_factor_above': {'type': float, 'min': 1.0, 'infinite': True, 'default': 10.0},
    # For a rate quantity on a series, a channel whose own past predicts more than
    # warn_predictable_fraction_above of its variance is reported.
    'warn_predictable_fraction_above': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.9},
    # The check reads at most check_rows_at_once rows at a time, and fits a channel's own past on
    # the first check_rows_at_once rows.
    'check_rows_at_once': {'type': int, 'min': 1, 'default': 100_000},
    # The scale of rows a spike-time or categorical processor builds is measured on their
    # first check_first_rows rows.
    'check_first_rows': {'type': int, 'min': 1, 'default': 10_000},
    # Channels of a stream whose standard deviations spread over more than a factor
    # of warn_scale_spread_above warn: scaling channel by channel gives them equal weight.
    'warn_scale_spread_above': {'type': float, 'min': 1.0, 'infinite': True, 'default': 10.0},
    # A channel whose mean lies more than warn_offset_above of its standard deviations from
    # zero warns: in single precision its variation is resolved coarsely. None takes a value of OFFSET_LIMITS.
    'warn_offset_above': {'type': float, 'min': 1.0, 'infinite': True, 'default': None},
    # A channel whose standard deviation exceeds warn_heavy_tail_above interquartile ranges warns
    # that its tails are heavy.
    'warn_heavy_tail_above': {'type': float, 'min': 0.0, 'infinite': True, 'default': 1.5},
    # A channel with more than warn_constant_fraction_above of its values equal to one value warns, as
    # padded or sparse rows do.
    'warn_constant_fraction_above': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.9},
    # A call with fewer than warn_rows_below rows reaching the estimator warns that the
    # dataset is small (Evaluation(...)).
    'warn_rows_below': {'type': int, 'min': 0, 'default': 200},
    # A call that keeps a smaller share of its windows than this warns about the windows that it dropped
    # (Evaluation(...)). Above it the call says so in a line of the log.
    'warn_retained_window_fraction_below': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.5},
    # Training stops with TrainingError after max_nan_epochs epochs in a row whose held-out
    # evaluation is NaN.
    'max_nan_epochs': {'type': int, 'min': 1, 'default': 3},

    # Mixed-precision (AMP) training.
    # 'auto', enable on CUDA, no-op on CPU/MPS (safe default).
    # True, explicitly enable (CUDA only). A training on another device warns and runs without it.
    # False, explicitly disable.
    'use_mixed_precision': {'type': (bool, str), 'choices': (True, False, 'auto'), 'default': 'auto'},

    # Memory / device layout
    # 'cpu', store dataset tensors on CPU (default; safe for long sweeps).
    # 'auto', store on the compute device (faster repeated evaluation, e.g. coding_precision()).
    # Any explicit device string is also accepted.
    'dataset_device': {'type': str, 'default': 'cpu'},
    # A call that trains more networks than this one after the other warns when their data lie on an accelerator.
    'warn_sequential_networks_above': {'type': int, 'min': 0, 'default': 20},
}

# The arguments of every call that no group, step or record holds, with their entries and their defaults. The
# signature of each public function takes the defaults (neural_mi/quantities.py). The schema holds the others, such as
# seed.
ARGUMENTS = {
    'n_workers': {'type': int, 'min': 1, 'default': 1},
    'n_repeats': {'type': int, 'min': 1, 'default': 1},
    'equalize_rows': {'type': bool, 'default': False},
}

# The settings of the data check (neural_mi/data/check.py). Each is a field of
# Preprocessing(...).
CHECK_SETTINGS = ('warn_scale_factor_above', 'warn_predictable_fraction_above', 'check_rows_at_once', 'check_first_rows', 'warn_scale_spread_above', 'warn_offset_above',
                  'warn_heavy_tail_above', 'warn_constant_fraction_above')

# The limits that warn_offset_above=None takes. An estimator that reads the covariance of the rows reads small
# differences between the channels, and the rounding to single precision reaches them at a smaller mean.
OFFSET_LIMITS = {'covariance': 30.0, 'other': 1e5}

# The settings that a call reads while it prepares its data, before the configurations of a grid exist.
# use_input_scaling decides how the encoders scale each stream, from the kind of rows the stream gives.
# use_random_window_offset decides how the rows are built: once for the whole call, or by each task so that they can
# move. A grid over one of these runs one preparation per value, as a grid over processor parameters does,
# so that every configuration computes what a separate call with its settings computes (INTERNALS.md).
PREPARATION_SETTINGS = ('use_input_scaling', 'use_random_window_offset')

# The settings of each augmentation (Training(augmentation_params=...), training/augmentations.py), each with its
# entry and its default. An augmentation given as True takes every default, and one given as a dict takes the defaults
# of the settings that it leaves out. A mask of width or height None covers up to a quarter of the width or of the
# height of the batch. A probability lies from 0 to 1. A padding and the width of a mask are whole numbers of pixels.
# The blur needs a kernel of at least one pixel and a sigma above 0, because its kernel divides by sigma. The noise has
# a standard deviation of at least 0. The range of the area of an erased rectangle and the range of a scale are pairs
# whose first value is no larger than the second (training.augmentations.check_augmentations).
_PROBABILITY = {'type': float, 'min': 0.0, 'max': 1.0}
AUGMENTATION_SETTINGS = {
    'random_flip_vertical': {'prob': {**_PROBABILITY, 'default': 0.5}},
    'random_flip_horizontal': {'prob': {**_PROBABILITY, 'default': 0.5}},
    'random_rotation_90': {},
    'random_crop': {'padding': {'type': int, 'min': 0, 'default': 4}},
    'random_erase': {'prob': {**_PROBABILITY, 'default': 0.5},
                     'scale': {'type': list, 'items': {'type': float, 'min': 0.0, 'max': 1.0}, 'min_items': 2,
                               'default': [0.02, 0.33]}},
    'time_mask': {'max_width': {'type': (int, type(None)), 'min': 0, 'default': None}},
    'freq_mask': {'max_height': {'type': (int, type(None)), 'min': 0, 'default': None}},
    'gaussian_blur': {'kernel_size': {'type': int, 'min': 1, 'default': 3},
                      'sigma': {'type': float, 'above': 0.0, 'default': 1.0}},
    'gaussian_noise': {'std': {'type': float, 'min': 0.0, 'default': 0.1}},
    'intensity_scale': {'lo': {'type': float, 'default': 0.8}, 'hi': {'type': float, 'default': 1.2}},
    'channel_dropout': {'prob': {**_PROBABILITY, 'default': 0.1}},
}
AUGMENTATION_DEFAULTS = {name: {key: entry['default'] for key, entry in settings.items()}
                         for name, settings in AUGMENTATION_SETTINGS.items()}

# The window of a call and the time step of a record are durations on the clock of the signal, so each is a
# positive number. A rate is a positive number too.
_POSITIVE = {'type': float, 'above': 0.0, 'default': None}
_WINDOW = {'window_size': _POSITIVE, 'step_size': _POSITIVE, 'step_fraction': _POSITIVE}

# The settings of each processor, with their entries. A default of None means unset: a window_size has to be given,
# a step_size of None is one window, and so on. A share of the slots, of the spikes or of the values of a window lies
# between 0 and 1. A pause is never shorter than one period of the clock, so gap_factor is at least 1. The duration of
# spike times is the time at which their recording ends. It has any sign, as a spike time has.
PROCESSOR_SETTINGS = {
    'continuous': {**_WINDOW, 'sample_rate': _POSITIVE,
                   'warn_period_deviation_above': {'type': float, 'min': 0.0, 'infinite': True, 'default': 0.05},
                   'gap_factor': {'type': float, 'min': 1.0, 'infinite': True, 'default': 1.5},
                   'warn_bridged_fraction_above': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.3},
                   'interpolation_method': {'type': (str, Callable, type(None)), 'default': None},
                   'warn_clock_deviation_above': {'type': float, 'min': 0.0, 'infinite': True, 'default': 0.1}},
    'spike': {**_WINDOW, 'max_spikes_per_window': {'type': int, 'min': 1, 'default': None},
              'duration': {'type': float, 'default': None},
              'padding_value': {'type': float, 'default': 0.0}, 'bin_size': _POSITIVE,
              'convert_counts_to_rates': {'type': bool, 'default': False},
              'drop_bursty_neurons': {'type': bool, 'default': False},
              'burst_factor': {'type': float, 'above': 0.0, 'infinite': True, 'default': 5.0},
              'drop_empty_windows': {'type': bool, 'default': True},
              'warn_window_start_spike_fraction_above': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.01},
              'start_pad_fraction': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.0}},
    'categorical': {**_WINDOW, 'sample_rate': _POSITIVE,
                    'min_coverage_fraction': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.2},
                    'encoding_method': {'type': str, 'default': 'majority_vote'},
                    'reading_method': {'type': str, 'default': 'clock'},
                    'warn_encoding_width_above': {'type': int, 'min': 0, 'default': 500}},
}

# The default of each setting of each processor.
PROCESSOR_DEFAULTS = {processor: {name: entry['default'] for name, entry in settings.items()}
                      for processor, settings in PROCESSOR_SETTINGS.items()}


# The settings each processor takes.
PROCESSOR_PARAMS_SCHEMA = {processor: list(defaults) for processor, defaults in PROCESSOR_DEFAULTS.items()}


# The ways in which the rigorous correction cuts its chunks (RIGOROUS_SETTINGS['chunk_method']).
CHUNK_METHODS = ('blocked', 'random')

# The settings of the rigorous correction: the gamma ladder and its fit (analysis/ladder.py, fit_ladder).
# Every analysis that takes the correction (rigorous=True or rigorous=Rigorous(...)) reads the same settings.
RIGOROUS_SETTINGS = {
    # At gamma the rows are cut into gamma chunks, and each chunk is estimated on its own. A line of the fit needs two
    # values of gamma (reference/MESSAGES.md).
    'n_chunks': {'type': (list, type(None)), 'items': {'type': int, 'min': 1}, 'min_different': 2,
                 'default': range(1, 11)},
    # None: contiguous chunks for rows recorded in time order (neural_mi/data/rows.py), permuted otherwise.
    # 'blocked' or 'random' overrides that choice.
    'chunk_method': {'type': (str, type(None)), 'choices': (None, *CHUNK_METHODS), 'default': None},
    'max_fit_curvature_t': {'type': float, 'above': 0.0, 'infinite': True, 'default': 2.0},
    'min_fit_points': {'type': int, 'min': 0, 'default': 5},
    'confidence_level': {'type': float, 'above': 0.0, 'below': 1.0, 'default': 0.68},
    'warn_residual_above': {'type': float, 'min': 0.0, 'infinite': True, 'default': 2.5},
    'warn_leverage_above': {'type': float, 'min': 0.0, 'infinite': True, 'default': 0.20},
    'max_failed_fraction': {'type': float, 'min': 0.0, 'max': 1.0, 'default': 0.5},
    # The rows of a chunk below which the ladder warns. None derives the line from the batch and the split.
    'warn_chunk_rows_below': {'type': int, 'min': 1, 'default': None},
}


# The ways in which a permutation test moves X (PERMUTATION_SETTINGS['shuffle_method']).
SHUFFLE_METHODS = ('circular', 'block')

# The settings of the permutation test (config.Permutation, analysis/permutation.py). The defaults are 25
# permutations and a warning below 20. From 20 permutations on, the smallest p-value that the test can report,
# 1/(n_permutations + 1), lies below 0.05.
PERMUTATION_SETTINGS = {
    # The null trials. Each reruns the whole call.
    'n_permutations': {'type': int, 'min': 1, 'default': 25},
    # How X moves: 'circular' shifts it by one offset with wrap-around, 'block' reorders blocks of it.
    'shuffle_method': {'type': str, 'choices': SHUFFLE_METHODS, 'default': 'circular'},
    # The share of the recording within which a circular shift counts as too close to zero.
    'min_shift_fraction': {'type': float, 'min': 0.0, 'below': 0.5, 'default': 0.1,
                           'reason': "A circular shift is drawn between that share of the recording and one minus it."},
    # The call warns when a test runs fewer trials than this.
    'warn_permutations_below': {'type': int, 'min': 1, 'default': 20},
}



def resolved(schema: Mapping[str, Dict[str, Any]], given: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Every setting of ``schema``: the value in ``given`` that is not None, or else its default. A setting
    without a default, such as a required one, is None when ``given`` has no value for it."""
    given = given or {}
    return {name: (given[name] if given.get(name) is not None else copy.copy(entry.get('default')))
            for name, entry in schema.items()}


def rigorous_settings(given: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Every setting of the rigorous correction (:data:`RIGOROUS_SETTINGS`): the value in ``given`` that is
    not None, or else its default."""
    return resolved(RIGOROUS_SETTINGS, given)


def processor_setting(processor: str, params: Dict[str, Any], name: str) -> Any:
    """Processor setting ``name`` from ``params``, or the schema's default for ``processor`` when
    ``params`` lacks it."""
    params = params or {}
    return params[name] if name in params else copy.copy(PROCESSOR_DEFAULTS[processor][name])


def base_settings(given: Mapping[str, Any]) -> Dict[str, Any]:
    """The base settings ``given`` with every setting that they leave out taken from the schema
    (:data:`BASE_PARAMS_SCHEMA`). A default of None is taken only when the type of the setting allows None. A
    mutable default comes as a copy."""
    out = dict(given)
    for key, schema in BASE_PARAMS_SCHEMA.items():
        if key not in out and 'default' in schema:
            allows_none = isinstance(schema['type'], tuple) and type(None) in schema['type']
            if schema['default'] is not None or allows_none:
                out[key] = copy.deepcopy(schema['default'])
    return out


def default_of(name: str) -> Any:
    """The schema's default for setting ``name``: the one place a default is written. A mutable default comes
    back as a copy, so a caller cannot change it for every other caller."""
    return copy.copy(BASE_PARAMS_SCHEMA[name]['default'])


def setting(params: Dict[str, Any], name: str) -> Any:
    """Setting ``name`` from ``params``, or its schema default when ``params`` lacks it."""
    return params[name] if name in params else default_of(name)


def setting_of_y(params: Dict[str, Any], name: str) -> Any:
    """The setting ``name`` of the network of Y: its own setting ``{name}_y`` where it is set, and the setting of X
    otherwise. A depth of 0 and an empty list of widths are values of their own, so only None means unset."""
    own = params.get(f'{name}_y')
    return setting(params, name) if own is None else own


# The values of norm_layer that build no norm layer. 'none' turns the norm layer off. 'auto' lets the
# library choose, and the choice is none unless an analysis sets norm_layer first.
NO_NORM_LAYER = ('auto', 'none')


def norm_layer_of(params: Dict[str, Any]) -> Optional[str]:
    """The normalisation layer the networks build: ``norm_layer``, with 'auto' and 'none' read as none.

    An analysis that wants another reading of 'auto' sets norm_layer before anything is built, as
    dimensionality() does for its hybrid critic."""
    norm = setting(params, 'norm_layer')
    return None if norm in NO_NORM_LAYER else norm
