"""What a call says about a setting, a name and a signal that it cannot read (the step F-96).

The script has four parts. The first part runs a grid over one setting of a record at a time. No configuration reads the
setting in the first ten grids. A configuration reads it in the other four. The second part gives a signal of 100 Hz
time stamps with one irregular interval and compares its record with and without a ``sample_rate``. The third part
writes the name of an augmentation, of one of its settings or of an argument of a transform in a place that does not
have it. The fourth part passes a function of the caller, signals without names, a list of parts with different shapes
and a list of text labels. It runs for about 6 seconds.

    python plan/part2/established/audit_before_release_probes/settings_names_and_signals_that_a_call_cannot_read.py

OUTPUT_BEFORE (commit 6522792, before the step F-96)
Part 1. A grid over a setting of a record, 400 samples, KSG.
 No configuration reads the setting:
  no time stamps, sweep_grid={'gap_factor': [1.5, 5.5]}: runs, 1.047784 and 1.047784
  time stamps on a regular clock, sweep_grid={'gap_factor': [1.5, 5.5]}: runs, 1.047784 and 1.047784
  no time stamps, sweep_grid={'warn_period_deviation_above': [0.05, 0.5]}: runs, 1.047784 and 1.047784
  no interpolation, sweep_grid={'warn_bridged_fraction_above': [0.5, 0.9]}: runs, 1.047784 and 1.047784
  labels cut by sample number, sweep_grid={'min_coverage_fraction': [0.5, 1.0]}: runs, 0.103064 and 0.103064
  labels under 'majority', sweep_grid={'warn_encoding_width_above': [10, 100]}: runs, 0.103064 and 0.103064
  spikes with a bin_size, sweep_grid={'max_spikes_per_window': [5, 50]}: runs, 0.064064 and 0.064064
  spikes with a bin_size, sweep_grid={'burst_factor': [2.0, 9.0]}: runs, 0.064064 and 0.064064
  spikes without a bin_size, sweep_grid={'convert_counts_to_rates': [False, True]}: runs, 0.000000 and 0.000000
  transfer_entropy of binned spikes, sweep_grid={'drop_empty_windows': [False, True]}: runs, 0.000000 and 0.000000
 A configuration reads the setting:
  a pause of 4 periods, sweep_grid={'gap_factor': [1.5, 5.5]}: runs, 0.958256 and 0.966441
  an interpolation in one configuration, sweep_grid={'interpolation_method': [None, 'linear'],
      'warn_bridged_fraction_above': [0.5, 0.9]}: runs, 0.958256 and 0.958256 and 0.958256 and 0.958256
  spikes without a bin_size, sweep_grid={'max_spikes_per_window': [1, 50]}: runs, 0.000000 and 0.000000
  spikes with a bin_size, one of two signals, sweep_grid={'convert_counts_to_rates': [False, True]}: runs, 0.064064
      and 0.064064
Part 2. A sample_rate beside time stamps at 100 Hz, windows of 5 samples.
  one pause of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t, gap_factor=1.2)): 78 of 79 windows
  one pause of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t)): 79 of 79 windows
  a first interval of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t)): 79 of 79 windows
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01001, the mean of
      the intervals of one period. Check your time stamps for boundary artifacts.
  a first interval of 1.4 periods and one pause of 4, create_dataset(nmi.Continuous(x, timestamps=t)): 78 of 79
      windows
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.0100101, the mean
      of the intervals of one period. Check your time stamps for boundary artifacts.
  one pause of 1.4 periods, nmi.mi of two signals with (timestamps=t, gap_factor=1.2): runs, 0.898556
  one pause of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t, sample_rate=100, gap_factor=1.2)): 79 of 79
      windows
      warns: Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor. gap_factor sets which
      pause between two time stamps is a hole. The call cuts the windows by sample number, because the time stamps of
      every signal lie on one regular clock. Remove it from the record.
  one pause of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t, sample_rate=100)): 79 of 79 windows
  a first interval of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t, sample_rate=100)): 79 of 79 windows
  a first interval of 1.4 periods and one pause of 4, create_dataset(nmi.Continuous(x, timestamps=t,
      sample_rate=100)): 78 of 79 windows
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01, the mean of
      the intervals of one period. Check your time stamps for boundary artifacts.
  one pause of 1.4 periods, nmi.mi of two signals with (timestamps=t, sample_rate=100, gap_factor=1.2): runs, 0.925297
      warns: Settings of nmi.Continuous() of the signals `x` and `y` given but not used: gap_factor. gap_factor sets
      which pause between two time stamps is a hole. The call cuts the windows by sample number, because the time
      stamps of every signal lie on one regular clock. Remove it from the records.
 A first interval of 1.4 periods in a call that prepares its rows several times:
  nmi.mi with lag=[0, 0.05]: runs
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01001, the mean of
      the intervals of one period. Check your time stamps for boundary artifacts.
      warns: 'The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) b...' was
      raised 2 times in this call and shown once.
  nmi.dimensionality(x): runs
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01001, the mean of
      the intervals of one period. Check your time stamps for boundary artifacts.
      warns: The first inter-sample interval of the signal `y` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01001, the mean of
      the intervals of one period. Check your time stamps for boundary artifacts.
      warns: 'The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) b...' was
      raised 7 times in this call and shown once.
      warns: 'The first inter-sample interval of the signal `y` (0.014) differs from the median (0.01) b...' was
      raised 5 times in this call and shown once.
Part 3. A name that a place does not have.
  nmi.mi(x, y, prob=0.5): TypeError: mi() takes no `prob`. No other part of the library has it. help(nmi.mi) lists the
      arguments of mi().
  nmi.mi(x, y, std=0.5): TypeError: mi() takes no `std`. No other part of the library has it. help(nmi.mi) lists the
      arguments of mi().
  nmi.Training(prob=0.5): TypeError: nmi.Training() has no setting `prob`. No other part of the library has it.
      help(nmi.Training) lists the settings of nmi.Training().
  nmi.Training(gaussian_noise={'std': 0.1}): TypeError: nmi.Training() has no setting `gaussian_noise`. Did you mean
      `gaussianize`? It is an option of the estimator 'ksg', as in estimator=nmi.Estimator('ksg', gaussianize=...).
  nmi.mi(x, y, gaussian_noise=True): TypeError: mi() takes no `gaussian_noise`. Did you mean `gaussianize`? It is an
      option of the estimator 'ksg', as in estimator=nmi.Estimator('ksg', gaussianize=...).
  nmi.mi(x, y, sweep_grid={'channel_dropout': [True]}): TypeError: sweep_grid of mi() takes no key `channel_dropout`.
      Did you mean `dropout`?
  nmi.Training(kernel_size=3): TypeError: nmi.Training() has no setting `kernel_size`. It is a setting of nmi.Model(),
      as in model=nmi.Model(kernel_size=...).
  nmi.mi(x, y, n_components=1): TypeError: mi() takes no `n_components`. No other part of the library has it.
      help(nmi.mi) lists the arguments of mi().
  nmi.Preprocessing(order=2): TypeError: nmi.Preprocessing() has no setting `order`. No other part of the library has
      it. help(nmi.Preprocessing) lists the settings of nmi.Preprocessing().
Part 4. A signal and a function that a call cannot read.
  mi, interpolation_method=mine: ValueError: nmi.Continuous(interpolation_method=<function mine at 0x...>) of the
      signal `x` returned an array of shape (3,). The call needs an array of shape (395, 2), with one row for each
      target time and one column for each channel.
  the text of the record: nmi.Continuous(400 samples × 2 channels, interpolation_method=<function mine at 0x...>)
  custom_quantity([x, y], spec): TypeError: custom_quantity() takes `data` as a dict of the signals of the call by
      name, as in {'x': x, 'y': y}. It is of the type list.
  build_offset_arrays([x, y], spec): AttributeError: 'list' object has no attribute 'items'
  build_offset_arrays(x, spec): AttributeError: 'numpy.ndarray' object has no attribute 'items'
  build_offset_arrays({}, spec): ValueError: spec references `x` and `y`. data provides no signal.
  mi(wide, y): ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape
      after 2 dimensions. The detected shape was (2, 400) + inhomogeneous part.
  mi(nmi.Continuous(wide), y, window_size=5): ValueError: setting an array element with a sequence. The requested
      array has an inhomogeneous shape after 2 dimensions. The detected shape was (2, 400) + inhomogeneous part.
  transfer_entropy(source=wide, target=y): ValueError: setting an array element with a sequence. The requested array
      has an inhomogeneous shape after 2 dimensions. The detected shape was (2, 400) + inhomogeneous part.
  create_dataset(wide): ValueError: setting an array element with a sequence. The requested array has an inhomogeneous
      shape after 2 dimensions. The detected shape was (2, 400) + inhomogeneous part.
  build_offset_arrays({'x': wide, 'y': y}, spec): ValueError: setting an array element with a sequence. The requested
      array has an inhomogeneous shape after 2 dimensions. The detected shape was (2, 400) + inhomogeneous part.
  mi(nmi.Categorical(words), nmi.Continuous(y), window_size=5): TypeError: `x` must contain numeric data and holds
      type <U4.
  create_dataset(nmi.Categorical(words), window_size=5): 79 of 79 windows
  create_dataset(words): TypeError: `x` must contain numeric data and holds type <U4.
  mi(nmi.Categorical(words.tolist()), nmi.Continuous(y), window_size=5): ValueError: The data of nmi.Categorical() of
      `x` is a list of arrays of different lengths, so it has no samples. A list with one array of spike times for
      each neuron is read by nmi.Spikes(...).
  create_dataset(nmi.Categorical(words.tolist()), window_size=5): ValueError: The data of nmi.Categorical() of `x` is
      a list of arrays of different lengths, so it has no samples. A list with one array of spike times for each
      neuron is read by nmi.Spikes(...).
  create_dataset(words.tolist()): DataShapeError: `x` is a list of 400 arrays with different lengths, so it has no
      rows. If each array contains the spike times of one neuron, pass nmi.Spikes(x, bin_size=...).

OUTPUT_AFTER (after the step F-96)
Part 1. A grid over a setting of a record, 400 samples, KSG.
 No configuration reads the setting:
  no time stamps, sweep_grid={'gap_factor': [1.5, 5.5]}: ValueError: sweep_grid varies `gap_factor`, but nothing in
      this call reads it. gap_factor sets which pause between two time stamps is a hole. The signals `x` and `y` have
      no time stamps. Every configuration would give the same result. Remove `gap_factor` from the grid.
  time stamps on a regular clock, sweep_grid={'gap_factor': [1.5, 5.5]}: ValueError: sweep_grid varies `gap_factor`,
      but nothing in this call reads it. gap_factor sets which pause between two time stamps is a hole. The signals
      `x` and `y` have time stamps on a regular clock, so the call cuts the windows by sample number. Every
      configuration would give the same result. Remove `gap_factor` from the grid.
  no time stamps, sweep_grid={'warn_period_deviation_above': [0.05, 0.5]}: ValueError: sweep_grid varies
      `warn_period_deviation_above`, but nothing in this call reads it. warn_period_deviation_above compares the first
      interval between two time stamps with the median interval. The signals `x` and `y` have no time stamps. Every
      configuration would give the same result. Remove `warn_period_deviation_above` from the grid.
  no interpolation, sweep_grid={'warn_bridged_fraction_above': [0.5, 0.9]}: ValueError: sweep_grid varies
      `warn_bridged_fraction_above`, but nothing in this call reads it. warn_bridged_fraction_above counts the values
      that an interpolation fills. The signals `x` and `y` have no interpolation_method. Every configuration would
      give the same result. Remove `warn_bridged_fraction_above` from the grid.
  labels cut by sample number, sweep_grid={'min_coverage_fraction': [0.5, 1.0]}: ValueError: sweep_grid varies
      `min_coverage_fraction`, but nothing in this call reads it. min_coverage_fraction sets the share of the slots of
      a window that must hold a label. The call cuts the windows by sample number, so every slot holds a label. Every
      configuration would give the same result. Remove `min_coverage_fraction` from the grid.
  labels under 'majority', sweep_grid={'warn_encoding_width_above': [10, 100]}: ValueError: sweep_grid varies
      `warn_encoding_width_above`, but nothing in this call reads it. warn_encoding_width_above counts the columns of
      a window under encoding_method='full_trajectory'. The signal `x` has another encoding_method. Every
      configuration would give the same result. Remove `warn_encoding_width_above` from the grid.
  spikes with a bin_size, sweep_grid={'max_spikes_per_window': [5, 50]}: ValueError: sweep_grid varies
      `max_spikes_per_window`, but nothing in this call reads it. max_spikes_per_window is read only without bin_size,
      where each window holds the spike times. With bin_size a window holds the counts of its bins, so nmi.Spikes()
      does not read it. Every configuration would give the same result. Remove `max_spikes_per_window` from the grid.
  spikes with a bin_size, sweep_grid={'burst_factor': [2.0, 9.0]}: ValueError: sweep_grid varies `burst_factor`, but
      nothing in this call reads it. burst_factor is read only without bin_size, where each window holds the spike
      times. With bin_size a window holds the counts of its bins, so nmi.Spikes() does not read it. Every
      configuration would give the same result. Remove `burst_factor` from the grid.
  spikes without a bin_size, sweep_grid={'convert_counts_to_rates': [False, True]}: ValueError: sweep_grid varies
      `convert_counts_to_rates`, but nothing in this call reads it. convert_counts_to_rates is read only with
      bin_size. Without bin_size a window holds the spike times and bins nothing. Every configuration would give the
      same result. Remove `convert_counts_to_rates` from the grid.
  transfer_entropy of binned spikes, sweep_grid={'drop_empty_windows': [False, True]}: ValueError: sweep_grid varies
      `drop_empty_windows`, but nothing in this call reads it. drop_empty_windows leaves out the windows without a
      spike. A function over time keeps every bin of a spike signal, because dropping a bin would put two distant bins
      next to each other and change what an offset means. Every configuration would give the same result. Remove
      `drop_empty_windows` from the grid.
 A configuration reads the setting:
  a pause of 4 periods, sweep_grid={'gap_factor': [1.5, 5.5]}: runs, 0.958256 and 0.966441
  an interpolation in one configuration, sweep_grid={'interpolation_method': [None, 'linear'],
      'warn_bridged_fraction_above': [0.5, 0.9]}: runs, 0.958256 and 0.958256 and 0.958256 and 0.958256
  spikes without a bin_size, sweep_grid={'max_spikes_per_window': [1, 50]}: runs, 0.000000 and 0.000000
  spikes with a bin_size, one of two signals, sweep_grid={'convert_counts_to_rates': [False, True]}: runs, 0.064064
      and 0.064064
Part 2. A sample_rate beside time stamps at 100 Hz, windows of 5 samples.
  one pause of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t, gap_factor=1.2)): 78 of 79 windows
  one pause of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t)): 79 of 79 windows
  a first interval of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t)): 79 of 79 windows
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01001, the mean of
      the intervals of one period. Check your time stamps for boundary artifacts.
  a first interval of 1.4 periods and one pause of 4, create_dataset(nmi.Continuous(x, timestamps=t)): 78 of 79
      windows
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.0100101, the mean
      of the intervals of one period. Check your time stamps for boundary artifacts.
  one pause of 1.4 periods, nmi.mi of two signals with (timestamps=t, gap_factor=1.2): runs, 0.898556
  one pause of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t, sample_rate=100, gap_factor=1.2)): 78 of 79
      windows
  one pause of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t, sample_rate=100)): 79 of 79 windows
  a first interval of 1.4 periods, create_dataset(nmi.Continuous(x, timestamps=t, sample_rate=100)): 79 of 79 windows
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01 of
      sample_rate=100. Check your time stamps for boundary artifacts.
  a first interval of 1.4 periods and one pause of 4, create_dataset(nmi.Continuous(x, timestamps=t,
      sample_rate=100)): 78 of 79 windows
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01 of
      sample_rate=100. Check your time stamps for boundary artifacts.
  one pause of 1.4 periods, nmi.mi of two signals with (timestamps=t, sample_rate=100, gap_factor=1.2): runs, 0.898556
 A first interval of 1.4 periods in a call that prepares its rows several times:
  nmi.mi with lag=[0, 0.05]: runs
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01001, the mean of
      the intervals of one period. Check your time stamps for boundary artifacts.
  nmi.dimensionality(x): runs
      warns: The first inter-sample interval of the signal `x` (0.014) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01001, the mean of
      the intervals of one period. Check your time stamps for boundary artifacts.
Part 3. A name that a place does not have.
  nmi.mi(x, y, prob=0.5): TypeError: mi() takes no `prob`. It is a setting of the augmentations
      'random_flip_vertical', 'random_flip_horizontal', 'random_erase' and 'channel_dropout', as in
      training=nmi.Training(augmentation_params={'random_flip_vertical': {'prob': ...}}).
  nmi.mi(x, y, std=0.5): TypeError: mi() takes no `std`. It is a setting of the augmentation 'gaussian_noise', as in
      training=nmi.Training(augmentation_params={'gaussian_noise': {'std': ...}}).
  nmi.Training(prob=0.5): TypeError: nmi.Training() has no setting `prob`. It is a setting of the augmentations
      'random_flip_vertical', 'random_flip_horizontal', 'random_erase' and 'channel_dropout', as in
      training=nmi.Training(augmentation_params={'random_flip_vertical': {'prob': ...}}).
  nmi.Training(gaussian_noise={'std': 0.1}): TypeError: nmi.Training() has no setting `gaussian_noise`. It is an
      augmentation, as in training=nmi.Training(augmentation_params={'gaussian_noise': ...}).
  nmi.mi(x, y, gaussian_noise=True): TypeError: mi() takes no `gaussian_noise`. It is an augmentation, as in
      training=nmi.Training(augmentation_params={'gaussian_noise': ...}).
  nmi.mi(x, y, sweep_grid={'channel_dropout': [True]}): TypeError: sweep_grid of mi() takes no key `channel_dropout`.
      It is an augmentation, as in training=nmi.Training(augmentation_params={'channel_dropout': ...}).
  nmi.Training(kernel_size=3): TypeError: nmi.Training() has no setting `kernel_size`. It is a setting of nmi.Model(),
      as in model=nmi.Model(kernel_size=...). It is a setting of the augmentation 'gaussian_blur', as in
      training=nmi.Training(augmentation_params={'gaussian_blur': {'kernel_size': ...}}).
  nmi.mi(x, y, n_components=1): TypeError: mi() takes no `n_components`. It is an argument of nmi.transforms.PCA(), as
      in preprocessing=nmi.Preprocessing(channel_transform=nmi.transforms.PCA(n_components=...)).
  nmi.Preprocessing(order=2): TypeError: nmi.Preprocessing() has no setting `order`. It is an argument of
      nmi.transforms.ARWhitening(), as in
      preprocessing=nmi.Preprocessing(time_transform=nmi.transforms.ARWhitening(order=...)).
Part 4. A signal and a function that a call cannot read.
  mi, interpolation_method=mine: ValueError: nmi.Continuous(interpolation_method=mine) of the signal `x` returned an
      array of shape (3,). The call needs an array of shape (395, 2), with one row for each target time and one column
      for each channel.
  the text of the record: nmi.Continuous(400 samples × 2 channels, interpolation_method=mine)
  custom_quantity([x, y], spec): TypeError: custom_quantity() takes `data` as a dict of the signals of the call by
      name, as in {'x': x, 'y': y}. It is of the type list.
  build_offset_arrays([x, y], spec): TypeError: build_offset_arrays() takes `data` as a dict of the signals of the
      call by name, as in {'x': x, 'y': y}. It is of the type list.
  build_offset_arrays(x, spec): TypeError: build_offset_arrays() takes `data` as a dict of the signals of the call by
      name, as in {'x': x, 'y': y}. It is of the type ndarray.
  build_offset_arrays({}, spec): ValueError: build_offset_arrays() takes `data` as a dict of the signals of the call
      by name, as in {'x': x, 'y': y}. It holds no signal.
  mi(wide, y): DataShapeError: `x` is a list of parts with different shapes, such as (400, 2) and (400, 1), so it has
      no rows. A signal has the shape (n_samples, n_channels).
  mi(nmi.Continuous(wide), y, window_size=5): ValueError: The data of nmi.Continuous() of `x` must be an array of
      shape (samples, channels), or of shape (samples,) for one channel. It is a list of parts with different shapes,
      such as (400, 2) and (400, 1).
  transfer_entropy(source=wide, target=y): DataShapeError: `source` is a list of parts with different shapes, such as
      (400, 2) and (400, 1), so it has no rows. A signal has the shape (n_samples, n_channels).
  create_dataset(wide): DataShapeError: `x` is a list of parts with different shapes, such as (400, 2) and (400, 1),
      so it has no rows. A signal has the shape (n_samples, n_channels).
  build_offset_arrays({'x': wide, 'y': y}, spec): DataShapeError: `x` is a list of parts with different shapes, such
      as (400, 2) and (400, 1), so it has no rows. A signal has the shape (n_samples, n_channels).
  mi(nmi.Categorical(words), nmi.Continuous(y), window_size=5): TypeError: `x` must contain numeric data and holds
      type <U4.
  create_dataset(nmi.Categorical(words), window_size=5): 79 of 79 windows
  create_dataset(words): TypeError: `x` must contain numeric data and holds type <U4.
  mi(nmi.Categorical(words.tolist()), nmi.Continuous(y), window_size=5): TypeError: `x` must contain numeric data and
      holds type <U4.
  create_dataset(nmi.Categorical(words.tolist()), window_size=5): 79 of 79 windows
  create_dataset(words.tolist()): TypeError: `x` must contain numeric data and holds type <U4.
"""
import re
import textwrap
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.data import build_offset_arrays, create_dataset

C, S, L = nmi.Continuous, nmi.Spikes, nmi.Categorical
rng = np.random.default_rng(0)
N = 400
x = rng.normal(size=(N, 2))
y = x + rng.normal(size=(N, 2))
labels = (x[:, :1] > 0).astype(int)
clock = np.arange(N) / 100
hole = clock.copy()
hole[200:] += 0.03                    # one pause of 4 periods
short = clock.copy()
short[203:] += 0.004                  # one pause of 1.4 periods, inside the window that starts at sample 200
early = clock.copy()
early[0] = -0.004                     # a first interval of 1.4 periods
trains = [np.sort(rng.uniform(0, 40, 400)) for _ in range(2)]
words = np.array(['left', 'up', 'down'])[rng.integers(0, 3, N)]
KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
SMALL = dict(model=nmi.Model(hidden_dim=4, n_layers=1, embedding_dim=2), training=nmi.Training(max_epochs=1),
             show_progress=False, seed=0, device='cpu')


def run(label, call, show):
    """Print what a call returns or raises and the warnings that name a setting of a record or a period."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            text = show(call())
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
    text = re.sub('0x[0-9a-f]+', '0x...', text)
    print(textwrap.fill(f"{label}: {text}", 118, initial_indent='  ', subsequent_indent='      '))
    for warning in caught:
        if 'given but not used' in str(warning.message) or 'inter-sample' in str(warning.message):
            print(textwrap.fill(f"warns: {warning.message}", 118, initial_indent='      ', subsequent_indent='      '))


def estimates(result):
    return 'runs, ' + ' and '.join(f"{value:.6f}" for value in result.dataframe['estimate_mean'])


def grid(label, a, b, sweep, function=nmi.mi, **kw):
    names = ('source', 'target') if function is nmi.transfer_entropy else ('x', 'y')
    run(f"{label}, sweep_grid={sweep}", lambda: function(**dict(zip(names, (a, b))), sweep_grid=sweep, **{**KSG, **kw}),
        estimates)


def windows(rows):
    return f"{len(rows)} of {rows.n_windows_built} windows"


print("Part 1. A grid over a setting of a record, 400 samples, KSG.")
print(" No configuration reads the setting:")
plain = C(x), C(y)
grid("no time stamps", *plain, {'gap_factor': [1.5, 5.5]}, window_size=1)
stamped = C(x, timestamps=clock), C(y, timestamps=clock)
grid("time stamps on a regular clock", *stamped, {'gap_factor': [1.5, 5.5]}, window_size=.01)
grid("no time stamps", *plain, {'warn_period_deviation_above': [.05, .5]}, window_size=1)
grid("no interpolation", *plain, {'warn_bridged_fraction_above': [.5, .9]}, window_size=1)
grid("labels cut by sample number", L(labels), C(y), {'min_coverage_fraction': [.5, 1.]}, window_size=4)
grid("labels under 'majority'", L(labels), C(y), {'warn_encoding_width_above': [10, 100]}, window_size=4)
spikes = S(trains, bin_size=.02), C(y, sample_rate=10.)
grid("spikes with a bin_size", *spikes, {'max_spikes_per_window': [5, 50]}, window_size=.1)
grid("spikes with a bin_size", *spikes, {'burst_factor': [2., 9.]}, window_size=.1)
grid("spikes without a bin_size", S(trains), C(y, sample_rate=10.), {'convert_counts_to_rates': [False, True]},
     window_size=.1)
binned = S(trains, bin_size=.1), C(y, sample_rate=10.)
grid("transfer_entropy of binned spikes", *binned, {'drop_empty_windows': [False, True]}, nmi.transfer_entropy,
     history_window=1)
print(" A configuration reads the setting:")
grid("a pause of 4 periods", C(x, timestamps=hole), C(y, timestamps=hole), {'gap_factor': [1.5, 5.5]}, window_size=.05)
grid("an interpolation in one configuration", C(x, timestamps=hole), C(y, timestamps=hole),
     {'interpolation_method': [None, 'linear'], 'warn_bridged_fraction_above': [.5, .9]}, window_size=.05)
grid("spikes without a bin_size", S(trains), C(y, sample_rate=10.), {'max_spikes_per_window': [1, 50]}, window_size=.1)
grid("spikes with a bin_size, one of two signals", S(trains, bin_size=.02), C(y, sample_rate=10.),
     {'convert_counts_to_rates': [False, True]}, window_size=.1)

print("Part 2. A sample_rate beside time stamps at 100 Hz, windows of 5 samples.")
for rate in ({}, {'sample_rate': 100.}):
    for name, stamps, kw in (('one pause of 1.4 periods', short, {'gap_factor': 1.2}),
                             ('one pause of 1.4 periods', short, {}),
                             ('a first interval of 1.4 periods', early, {}),
                             ('a first interval of 1.4 periods and one pause of 4', np.where(np.arange(N) < 200, early,
                                                                                            hole), {})):
        given = ''.join(f", {k}={v:g}" for k, v in {**rate, **kw}.items())
        run(f"{name}, create_dataset(nmi.Continuous(x, timestamps=t{given}))",
            lambda: create_dataset(C(x, timestamps=stamps, **rate, **kw), window_size=.05), windows)
    given = ''.join(f", {k}={v:g}" for k, v in {**rate, 'gap_factor': 1.2}.items())
    run(f"one pause of 1.4 periods, nmi.mi of two signals with (timestamps=t{given})",
        lambda: nmi.mi(*(C(v, timestamps=short, gap_factor=1.2, **rate) for v in (x, y)), window_size=.05, **KSG),
        estimates)
print(" A first interval of 1.4 periods in a call that prepares its rows several times:")
run("nmi.mi with lag=[0, 0.05]", lambda: nmi.mi(C(x, timestamps=early), C(y), window_size=.05, lag=[0, .05], **KSG),
    lambda result: 'runs')
run("nmi.dimensionality(x)", lambda: nmi.dimensionality(C(x, timestamps=early), window_size=.05, **SMALL),
    lambda result: 'runs')

print("Part 3. A name that a place does not have.")
for call in ("nmi.mi(x, y, prob=0.5)", "nmi.mi(x, y, std=0.5)", "nmi.Training(prob=0.5)",
             "nmi.Training(gaussian_noise={'std': 0.1})", "nmi.mi(x, y, gaussian_noise=True)",
             "nmi.mi(x, y, sweep_grid={'channel_dropout': [True]})", "nmi.Training(kernel_size=3)",
             "nmi.mi(x, y, n_components=1)", "nmi.Preprocessing(order=2)"):
    run(call, lambda: eval(call), lambda result: 'runs')

print("Part 4. A signal and a function that a call cannot read.")


def mine(timestamps, values, targets):
    return np.zeros(3)


SPEC = {'A': [('x', 0)], 'B': [('y', 0)]}
wide = [np.zeros((N, 2)), np.zeros((N, 1))]
run("mi, interpolation_method=mine", lambda: nmi.mi(C(x, timestamps=clock, interpolation_method=mine),
                                                    C(y, timestamps=clock), window_size=.05, **KSG), estimates)
run("the text of the record", lambda: C(x, interpolation_method=mine), repr)
run("custom_quantity([x, y], spec)", lambda: nmi.custom_quantity([x, y], SPEC, **KSG), estimates)
run("build_offset_arrays([x, y], spec)", lambda: build_offset_arrays([x, y], SPEC), str)
run("build_offset_arrays(x, spec)", lambda: build_offset_arrays(x, SPEC), str)
run("build_offset_arrays({}, spec)", lambda: build_offset_arrays({}, SPEC), str)
run("mi(wide, y)", lambda: nmi.mi(wide, y, **KSG), estimates)
run("mi(nmi.Continuous(wide), y, window_size=5)", lambda: nmi.mi(C(wide), y, window_size=5, **KSG), estimates)
run("transfer_entropy(source=wide, target=y)",
    lambda: nmi.transfer_entropy(source=wide, target=y, history_window=1, **KSG), estimates)
run("create_dataset(wide)", lambda: create_dataset(wide), windows)
run("build_offset_arrays({'x': wide, 'y': y}, spec)", lambda: build_offset_arrays({'x': wide, 'y': y}, SPEC), str)
for name, form in (('words', words), ('words.tolist()', words.tolist())):
    run(f"mi(nmi.Categorical({name}), nmi.Continuous(y), window_size=5)",
        lambda: nmi.mi(L(form), C(y), window_size=5, **KSG), estimates)
    run(f"create_dataset(nmi.Categorical({name}), window_size=5)", lambda: create_dataset(L(form), window_size=5),
        windows)
    run(f"create_dataset({name})", lambda: create_dataset(form), windows)
