"""What does a call say about its data: the name of a signal, the settings of a record, a refused form and a scale?

The script follows the entries R6, R7, R20, R23, R28, R29, R33, R34, R130, R131, R165, R193, R204, R212 and R213 of
plan/part2/7_audit_before_release.md.

- Part 1 writes settings in the record of a signal that the call does not read. Two of its calls read the setting
  (R6).
- Part 2 gives a step without a window and a window without a raw signal (R7).
- Part 3 runs calls whose messages name a signal: the warnings of the preprocessing, of a burst, of a first interval,
  of a bin that is longer than the window, of a channel far from zero and of a lag on rows, the line of the scales and
  two refusals (R20 and R23). The last call prints the text of a record of a list (R213).
- Part 4 passes six forms of a signal to build_offset_arrays() and to create_dataset(). Then it passes a tuple to
  create_dataset() and a record to build_offset_arrays() (R28). Four more forms have no data or are no signal (R212).
- Part 5 draws the shift of the windows on a grid in time with a generator and without one, under seeds of torch and of
  numpy (R29).
- Part 6 passes the probability of channel_dropout under the names prob and p. Two more calls pass a setting to an
  augmentation that does not have it (R34 and R33).
- Part 7 passes a signal of one axis to a function over time and to mi() (R130).
- Part 8 passes a key that the grid of a call refuses. Then it asks for the text about every name of four places in each
  of these places and counts the texts whose hint is the name itself (R131).
- Part 9 passes a constant signal and values whose squares are infinite in 32 bits. It prints the line of the data
  check about the scales (R165).
- Part 10 passes specs of another form, an offset that is no whole number and a tuple of pairs that runs (R193).
- Part 11 estimates two pairs of channels under a lag with a third signal. Beside them it prints the values of the same
  channels as two signals. The last call cuts windows of one sample (R204).
- Part 12 runs calls of the three records, of arrays, of a third signal and of a network. Their numbers stay the same.

Each entry gives a call and below it what the call returns or the error that stops it. A line "warns" or "logs" gives a
message of the call that the part is about. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_messages_of_the_data.py

A copy of the script in the root of a worktree of an earlier commit prints the lines of that commit.

OUTPUT_BEFORE (commit 316f6f3, before the step F-91)
PART 1. The settings of a record that the call does not read (R6)
  mi(nmi.Continuous(x, warn_period_deviation_above=0.01), y, window_size=5)
    returns 0.999307
  the same with time stamps on one regular clock
    returns 0.999307
  the same with time stamps that jitter, so the call reads the setting
    returns 0.999307
  mi(nmi.Categorical(x, warn_encoding_width_above=5, min_coverage_fraction=0.5), y, window_size=5)
    returns 0.050057
  mi(nmi.Spikes(x, bin_size=0.05, padding_value=0.0), y, window_size=0.1)
    returns 0.013352
    warns: Settings of nmi.Spikes() given but not used: padding_value. With bin_size a window holds the counts
      of its bins, so nmi.Spikes() does not read it. It is read only without bin_size, where each window holds
      the spike times. Remove it or remove bin_size.
  the setting warn_bridged_fraction_above beside sweep_grid={'interpolation_method': [None, 'linear']}, so one of two
  configurations reads it
    returns 0.999307 0.975435
    warns: Settings of nmi.Continuous() of the signal `x` given but not used: warn_bridged_fraction_above.
      warn_bridged_fraction_above counts the values that an interpolation fills. The signal has no
      interpolation_method. Remove it from the record.
  create_dataset(nmi.Spikes(x, drop_empty_windows=True), window_size=0.05, keep_every_window=True)
    returns rows of the shapes (80, 3, 4), digest e0301f2c3dd4
PART 2. A step without a window and a window without a raw signal (R7)
  create_dataset(x, x, step_size=2)
    ValueError: window_size cuts the rows of a raw signal. Every signal of this call holds rows that are built
      already, so the window has no signal to cut.
  create_dataset(nmi.Continuous(x), step_fraction=0.5)
    ValueError: The rows of the signal 'x', nmi.Continuous(400 samples × 2 channels), are cut by the window of
      the call, and the call has no window_size. Pass window_size=... to create_dataset.
  mi(x, y, step_size=2)
    ValueError: The call gives step_size without window_size. step_size moves the window that window_size sets,
      so pass window_size=... with it.
  create_dataset(rows of three axes, window_size=5, step_size=2)
    ValueError: window_size cuts the rows of a raw signal. Every signal of this call holds rows that are built
      already, so the window has no signal to cut.
PART 3. The name of a signal in a message (R20 and R23)
  transfer_entropy(source=spikes, target=spikes) with a channel transform
    warns: Preprocessing leaves x, a nmi.Spikes() signal, as it is. The settings of its record (its bin_size and
      convert_counts_to_rates) set the values of its rows. Model(use_input_scaling=True), the default, divides
      the rows of a spike signal by one number for the whole signal inside the network.
    warns: Preprocessing leaves y, a nmi.Spikes() signal, as it is. The settings of its record (its bin_size and
      convert_counts_to_rates) set the values of its rows. Model(use_input_scaling=True), the default, divides
      the rows of a spike signal by one number for the whole signal inside the network.
  transfer_entropy(source=x, target=y) with PCA(n_components=1)
    warns: PCA keeps 1 of the 2 components of x, those of largest variance. The information need not lie in
      them: a signal shared under larger private ones is cut first. n_components=None keeps every component and
      leaves every quantity unchanged.
    warns: PCA keeps 1 of the 2 components of y, those of largest variance. The information need not lie in
      them: a signal shared under larger private ones is cut first. n_components=None keeps every component and
      leaves every quantity unchanged.
    logs: Data check: 399 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1,
      y 1.58 and w 1.58.
  mi(x, spikes with a burst, window_size=0.1)
    warns: Neuron 3 sets the width of the rows. The rows give every neuron 39 slots in a window, more than
      nmi.Spikes(burst_factor=5) times the median of 5.5 spikes that the neurons reach in their fullest window.
      nmi.Spikes(drop_bursty_neurons=True) leaves such neurons out.
  mi() of two signals whose first interval is six times the others
    warns: The first inter-sample interval (0.06) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01, the mean
      of the intervals of one period. Check your time stamps for boundary artifacts.
    warns: 'The first inter-sample interval (0.06) differs from the median (0.01) by more than nmi.Con...' was
      raised 2 times in this call and shown once.
  create_dataset(nmi.Spikes(x, bin_size=0.5), y, window_size=0.1)
    warns: bin_size=0.5 in nmi.Spikes() of 'x' is longer than window_size=0.1, so each window holds one bin of
      0.1. A window_size of at least the bin_size keeps the bins of the record.
    warns: In bins of the signal `x`, window_size=0.1 is 0.2. Each window takes 1 bin of 0.1.
  mi(x, y) with one channel of y far from zero
    warns: Channel 0 of the signal `y` lie more than Preprocessing(warn_offset_above=100000) of their standard
      deviations from zero. The networks receive the rows in single precision. Single precision resolves the
      variation of such a channel only coarsely, so no scaling inside a network can recover what is lost.
      Subtract each channel's mean before the call, while the data are in double precision, or set
      Preprocessing(channel_transform='std'), which centres each channel before the rows are built.
  mi(x, y, lag=2) with the rows of x built already
    warns: Lag on rows built already with shape (400, 2, 1). Axis 0 counts windows. lag=2 shifts by 2 windows (2
      x step_size samples). Pass the recording itself with a window of the call, as in mi(x, y, window_size=...,
      lag=...), for a lag in samples.
  conditional_mi(x, y, given=w)
    logs: Data check: 400 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1,
      w 1.45 and y 1.45.
  active_information_storage(spikes) with a spike before 0
    ValueError: x[0] contains negative spike times.
  create_dataset({'state': labels below 0}, window_size=2)
    ValueError: The integer labels of a categorical signal must not be negative, because each label counts as
      the code of its category. The smallest label is -1. Labels that are no integers, such as strings or
      floats, are relabelled to consecutive codes automatically. Remap category codes to the range from 0 to the
      number of categories first.
  create_dataset(nmi.Continuous(x.tolist()))
    ValueError: The rows of the signal 'x', nmi.Continuous(400 channels), are cut by the window of the call, and
      the call has no window_size. Pass window_size=... to create_dataset.
PART 4. The forms of a signal in build_offset_arrays() and in create_dataset() (R28)
  build_offset_arrays() of an array with one NaN
    returns rows of the shapes (399, 2, 1), (399, 2, 1), digest 571b23b69ded
  create_dataset() of an array with one NaN
    ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before
      the call.
  build_offset_arrays() of an array with one infinite value
    returns rows of the shapes (399, 2, 1), (399, 2, 1), digest 48d6fc382dfc
  create_dataset() of an array with one infinite value
    ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before
      the call.
  build_offset_arrays() of complex numbers
    returns rows of the shapes (399, 2, 1), (399, 2, 1), digest 30c9bea71728
  create_dataset() of complex numbers
    TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal
      is one real number. Pass the real part and the imaginary part as two channels, as in
      np.column_stack([np.real(data), np.imag(data)]).
  build_offset_arrays() of an array of objects
    TypeError: can't convert np.ndarray of type numpy.object_. The only supported types are: float64, float32,
      float16, complex64, complex128, int64, int32, int16, int8, uint64, uint32, uint16, uint8, and bool.
  create_dataset() of an array of objects
    returns rows of the shapes (400, 2, 1), digest 4cdf1b4cfdc1
  build_offset_arrays() of big-endian floats
    ValueError: given numpy array has byte order different from the native byte order. Conversion between byte
      orders is currently not supported.
  create_dataset() of big-endian floats
    returns rows of the shapes (400, 2, 1), digest 4cdf1b4cfdc1
  build_offset_arrays() of lists of different lengths
    ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1
      dimensions. The detected shape was (2,) + inhomogeneous part.
  create_dataset() of lists of different lengths
    DataShapeError: `x` is a list of 2 arrays with different lengths, so it has no rows. If each array contains
      the spike times of one neuron, pass nmi.Spikes(x, bin_size=...).
  create_dataset((x, y))
    AttributeError: 'numpy.ndarray' object has no attribute 'to'
  build_offset_arrays() of nmi.Continuous(x)
    TypeError: can't convert np.ndarray of type numpy.object_. The only supported types are: float64, float32,
      float16, complex64, complex128, int64, int32, int16, int8, uint64, uint32, uint16, uint8, and bool.
  build_offset_arrays() of an array of the shape (0, 2)
    ValueError: The offsets span -1 to 0 steps and leave no row in a series of 0 steps. Shorter windows or a
      longer recording give rows.
  create_dataset() of an array of the shape (0, 2)
    returns rows of the shapes (0, 2, 1), digest e3b0c44298fc
  build_offset_arrays() of an array of the shape (400, 0)
    returns rows of the shapes (399, 0, 1), (399, 0, 1), digest e3b0c44298fc
  create_dataset() of an array of the shape (400, 0)
    returns rows of the shapes (400, 0, 1), digest e3b0c44298fc
  build_offset_arrays() of None
    TypeError: can't convert np.ndarray of type numpy.object_. The only supported types are: float64, float32,
      float16, complex64, complex128, int64, int32, int16, int8, uint64, uint32, uint16, uint8, and bool.
  create_dataset() of None
    ValueError: `x` holds 1 value that is NaN or infinite, in channel 0. Remove or fill each such value before
      the call.
  build_offset_arrays() of an array of a single value
    ValueError: The signal 'x' has the shape (). Expected (n_samples, n_channels).
  create_dataset() of an array of a single value
    IndexError: tuple index out of range
PART 5. The draw of a shift on a grid in time (R29)
  with torch.Generator().manual_seed(7): 0.26746127009391785
  without a generator, seed 3 of torch and seed 5 of numpy: 0.11099658554486974
  without a generator, seed 3 of torch and seed 6 of numpy: 0.4464300757180008
  without a generator, seed 4 of torch and seed 5 of numpy: 0.11099658554486974
  the seed of torch alone sets the draw: no
PART 6. The settings of an augmentation (R34 and R33)
  augmentation_params={'channel_dropout': {'prob': 0.5}}
    TypeError: The augmentation 'channel_dropout' of nmi.Training(augmentation_params=...) has no setting
      `prob`. No other part of the library has it. reference/USING.md lists the settings of each augmentation.
  augmentation_params={'channel_dropout': {'p': 0.5}}
    returns 0.530889
  augmentation_params={'gaussian_noise': {'prob': 0.5}}
    TypeError: The augmentation 'gaussian_noise' of nmi.Training(augmentation_params=...) has no setting `prob`.
      No other part of the library has it. reference/USING.md lists the settings of each augmentation.
  augmentation_params={'random_crop': {'std': 1.0}}
    TypeError: The augmentation 'random_crop' of nmi.Training(augmentation_params=...) has no setting `std`. No
      other part of the library has it. reference/USING.md lists the settings of each augmentation.
PART 7. A signal of one axis (R130)
  transfer_entropy(source=x[:, 0], target=y)
    DataShapeError: source holds the rows of the call as given, of shape (samples, channels) or (samples,
      channels, window). It is a 1-D array. The rows of one channel are the column data[:, None], and
      window_size=... cuts a signal of one channel into rows.
  transfer_entropy(source=x[:, 0][:, None], target=y), as the refusal says
    returns 0.004294
  mi(x[:, 0], y)
    DataShapeError: x holds the rows of the call as given, of shape (samples, channels) or (samples, channels,
      window). It is a 1-D array. The rows of one channel are the column data[:, None], and window_size=... cuts
      a signal of one channel into rows.
PART 8. The hint of a refused name (R131)
  mi(x, y, sweep_grid={'pairwise': [True]})
    TypeError: sweep_grid of mi() takes no key `pairwise`. Did you mean `pairwise`? It is an argument of mi(),
      conditional_mi(), transfer_entropy() and conditional_transfer_entropy(), as in mi(..., pairwise=...).
  mi(x, y, sweep_grid={'n_layer': [2]})
    TypeError: sweep_grid of mi() takes no key `n_layer`. Did you mean `n_layers`?
  652 pairs of a place and a name of the library, texts whose hint is the name itself: 324
PART 9. The scale of a constant signal in the line of the data check (R165)
  mi(x, y) with x = 0.1 in 64 bits
    logs: Data check: 400 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x
      1.49e-08 and y 1.45.
  mi(x, y) with x = 0.7 in 32 bits
    logs: Data check: 400 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x
      1.19e-07 and y 1.45.
  mi(x, y) with x = random values times 1e30
    warns: overflow encountered in square
    logs: Data check: 400 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x
      inf and y 1.45.
PART 10. The form of a spec (R193)
  build_offset_arrays() with the group A = ['x']
    ValueError: not enough values to unpack (expected 2, got 1)
  build_offset_arrays() with the group A = [('x', 0, 1)]
    ValueError: too many values to unpack (expected 2)
  build_offset_arrays() with the group A = [3]
    TypeError: cannot unpack non-iterable int object
  build_offset_arrays() with the group A = 5
    TypeError: 'int' object is not iterable
  build_offset_arrays() with the group A = [(['x'], 0)]
    TypeError: unhashable type: 'list'
  build_offset_arrays() with the group A = [('x', 0.5)]
    TypeError: The offset of 'x' in group 'A' must be a whole number. It is 0.5. An offset counts time steps.
  build_offset_arrays() with the group A = (('x', 0), ('x', 1))
    returns rows of the shapes (399, 2, 2), (399, 2, 1), digest 701ddf321fc4
PART 11. The pairs of conditional_mi() under a lag (R204)
  Gaussian, lag=2: conditional_mi(x, y, given=w, pairwise=[(0, 0), (1, 1)])
    DataShapeError: The signals given as rows built already differ in their number of rows. `x` has 398, `given`
      has 400 and `y` has 398. Rows built before the call must come one per row of every other signal. Pass the
      signals raw, as records or with a window of the call, to put them on one grid.
    the two pairs as two signals each: 1.209381 0.005148
  KSG, lag=-2: conditional_mi(x, y, given=w, pairwise=[(0, 0), (1, 1)])
    DataShapeError: The signals given as rows built already differ in their number of rows. `x` has 398, `given`
      has 400 and `y` has 398. Rows built before the call must come one per row of every other signal. Pass the
      signals raw, as records or with a window of the call, to put them on one grid.
    the two pairs as two signals each: 0.000000 1.369055
  network, lag=2: conditional_mi(x, y, given=w, pairwise=[(0, 0), (1, 1)])
    DataShapeError: The signals given as rows built already differ in their number of rows. `x` has 398, `given`
      has 400 and `y` has 398. Rows built before the call must come one per row of every other signal. Pass the
      signals raw, as records or with a window of the call, to put them on one grid.
    the two pairs as two signals each: 0.853034 0.004394
  Gaussian, lag=2, window_size=1: the same pairs
    returns 1.209381 0.005148
PART 12. Calls that keep their numbers
  mi of two arrays
    returns 1.024657
  mi of records of a signal and of labels
    returns 0.050057
  mi of spike times under a lag
    returns 0.355508
  the pairs of conditional_mi
    returns 0.324586 0.074703 0.000000 0.513111
  transfer_entropy of spikes
    returns 28.386696
  mi with a transform and a network
    returns 0.783443
  build_offset_arrays
    returns rows of the shapes (399, 2, 1), (399, 2, 1), digest 30c9bea71728

OUTPUT_AFTER (after the step F-91)
PART 1. The settings of a record that the call does not read (R6)
  mi(nmi.Continuous(x, warn_period_deviation_above=0.01), y, window_size=5)
    returns 0.999307
    warns: Settings of nmi.Continuous() of the signal `x` given but not used: warn_period_deviation_above.
      warn_period_deviation_above compares the first interval between two time stamps with the median interval.
      The signal has no time stamps. Remove it from the record.
  the same with time stamps on one regular clock
    returns 0.999307
    warns: Settings of nmi.Continuous() of the signal `x` given but not used: warn_period_deviation_above.
      warn_period_deviation_above compares the first interval between two time stamps with the median interval.
      The call cuts the windows by sample number, because the time stamps of every signal lie on one regular
      clock. Remove it from the record.
  the same with time stamps that jitter, so the call reads the setting
    returns 0.999307
  mi(nmi.Categorical(x, warn_encoding_width_above=5, min_coverage_fraction=0.5), y, window_size=5)
    returns 0.050057
    warns: Settings of nmi.Categorical() of the signal `x` given but not used: min_coverage_fraction and
      warn_encoding_width_above. min_coverage_fraction sets the share of the slots of a window that must hold a
      label. The call cuts the windows by sample number, so every slot holds a label. warn_encoding_width_above
      counts the columns of a window under encoding_method='full_trajectory'. The signal has another
      encoding_method. Remove them from the record.
  mi(nmi.Spikes(x, bin_size=0.05, padding_value=0.0), y, window_size=0.1)
    returns 0.013352
    warns: Settings of nmi.Spikes() of the signal `x` given but not used: padding_value. padding_value is read
      only without bin_size, where each window holds the spike times. With bin_size a window holds the counts of
      its bins, so nmi.Spikes() does not read it. Remove it from the record.
  the setting warn_bridged_fraction_above beside sweep_grid={'interpolation_method': [None, 'linear']}, so one of two
  configurations reads it
    returns 0.999307 0.975435
  create_dataset(nmi.Spikes(x, drop_empty_windows=True), window_size=0.05, keep_every_window=True)
    returns rows of the shapes (80, 3, 4), digest e0301f2c3dd4
    warns: Settings of nmi.Spikes() of the signal `x` given but not used: drop_empty_windows. drop_empty_windows
      leaves out the windows without a spike. create_dataset(keep_every_window=True) keeps every window of the
      grid. Remove it from the record.
PART 2. A step without a window and a window without a raw signal (R7)
  create_dataset(x, x, step_size=2)
    ValueError: The call gives step_size without window_size. step_size moves the window that window_size sets,
      so pass window_size=... with it.
  create_dataset(nmi.Continuous(x), step_fraction=0.5)
    ValueError: The call gives step_fraction without window_size. step_fraction moves the window that
      window_size sets, so pass window_size=... with it.
  mi(x, y, step_size=2)
    ValueError: The call gives step_size without window_size. step_size moves the window that window_size sets,
      so pass window_size=... with it.
  create_dataset(rows of three axes, window_size=5, step_size=2)
    ValueError: window_size and step_size set the window that cuts the rows of a raw signal. Every signal of
      this call holds rows that are built already, so the window has no signal to cut.
PART 3. The name of a signal in a message (R20 and R23)
  transfer_entropy(source=spikes, target=spikes) with a channel transform
    warns: Preprocessing leaves `source`, a nmi.Spikes() signal, as it is. The settings of its record (its
      bin_size and convert_counts_to_rates) set the values of its rows. Model(use_input_scaling=True), the
      default, divides the rows of a spike signal by one number for the whole signal inside the network.
    warns: Preprocessing leaves `target`, a nmi.Spikes() signal, as it is. The settings of its record (its
      bin_size and convert_counts_to_rates) set the values of its rows. Model(use_input_scaling=True), the
      default, divides the rows of a spike signal by one number for the whole signal inside the network.
  transfer_entropy(source=x, target=y) with PCA(n_components=1)
    warns: PCA keeps 1 of the 2 components of `source`, those of largest variance. The information need not lie
      in them: a signal shared under larger private ones is cut first. n_components=None keeps every component
      and leaves every quantity unchanged.
    warns: PCA keeps 1 of the 2 components of `target`, those of largest variance. The information need not lie
      in them: a signal shared under larger private ones is cut first. n_components=None keeps every component
      and leaves every quantity unchanged.
    logs: Data check: 399 rows reach the estimator, a nonparametric estimate holds none out. Their scale is
      `source` 1 and `target` 1.58.
  mi(x, spikes with a burst, window_size=0.1)
    warns: Neuron 3 of the signal `y` sets the width of the rows. The rows give every neuron 39 slots in a
      window, more than nmi.Spikes(burst_factor=5) times the median of 5.5 spikes that the neurons reach in
      their fullest window. nmi.Spikes(drop_bursty_neurons=True) leaves such neurons out.
  mi() of two signals whose first interval is six times the others
    warns: The first inter-sample interval of the signal `x` (0.06) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01, the mean
      of the intervals of one period. Check your time stamps for boundary artifacts.
    warns: The first inter-sample interval of the signal `y` (0.06) differs from the median (0.01) by more than
      nmi.Continuous(warn_period_deviation_above=0.05) of the median. The windows read the period 0.01, the mean
      of the intervals of one period. Check your time stamps for boundary artifacts.
  create_dataset(nmi.Spikes(x, bin_size=0.5), y, window_size=0.1)
    warns: bin_size=0.5 in nmi.Spikes() of `x` is longer than window_size=0.1, so each window holds one bin of
      0.1. A window_size of at least the bin_size keeps the bins of the record.
  mi(x, y) with one channel of y far from zero
    warns: Channel 0 of the signal `y` lies more than Preprocessing(warn_offset_above=100000) of its standard
      deviations from zero. The networks receive the rows in single precision. Single precision resolves the
      variation of such a channel only coarsely, so no scaling inside a network can recover what is lost.
      Subtract each channel's mean before the call, while the data are in double precision, or set
      Preprocessing(channel_transform='std'), which centres each channel before the rows are built.
  mi(x, y, lag=2) with the rows of x built already
    warns: The signal `x` holds rows that are built already. Axis 0 of its shape (400, 2, 1) counts windows.
      lag=2 shifts by 2 windows (2 x step_size samples). Pass the recording itself with a window of the call, as
      in mi(x, y, window_size=..., lag=...), for a lag in samples.
  conditional_mi(x, y, given=w)
    logs: Data check: 400 rows reach the estimator, a nonparametric estimate holds none out. Their scale is `x`
      1, `given` 1.45 and `y` 1.45.
  active_information_storage(spikes) with a spike before 0
    ValueError: The spike times of neuron 0 of `x` contain negative values.
  create_dataset({'state': labels below 0}, window_size=2)
    ValueError: The integer labels of the signal `state` must not be negative, because each label counts as the
      code of its category. The smallest label is -1. Labels that are no integers, such as strings or floats,
      are relabelled to consecutive codes automatically. Remap category codes to the range from 0 to the number
      of categories first.
  create_dataset(nmi.Continuous(x.tolist()))
    ValueError: The rows of the signal `x`, nmi.Continuous(400 samples × 2 channels), are cut by the window of
      the call, and the call has no window_size. Pass window_size=... to create_dataset.
PART 4. The forms of a signal in build_offset_arrays() and in create_dataset() (R28)
  build_offset_arrays() of an array with one NaN
    ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before
      the call.
  create_dataset() of an array with one NaN
    ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before
      the call.
  build_offset_arrays() of an array with one infinite value
    ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before
      the call.
  create_dataset() of an array with one infinite value
    ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before
      the call.
  build_offset_arrays() of complex numbers
    TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal
      is one real number. Pass the real part and the imaginary part as two channels, as in
      np.column_stack([np.real(data), np.imag(data)]).
  create_dataset() of complex numbers
    TypeError: `x` must contain real numbers and holds complex numbers of type complex128. One value of a signal
      is one real number. Pass the real part and the imaginary part as two channels, as in
      np.column_stack([np.real(data), np.imag(data)]).
  build_offset_arrays() of an array of objects
    returns rows of the shapes (399, 2, 1), (399, 2, 1), digest 30c9bea71728
  create_dataset() of an array of objects
    returns rows of the shapes (400, 2, 1), digest 4cdf1b4cfdc1
  build_offset_arrays() of big-endian floats
    returns rows of the shapes (399, 2, 1), (399, 2, 1), digest 30c9bea71728
  create_dataset() of big-endian floats
    returns rows of the shapes (400, 2, 1), digest 4cdf1b4cfdc1
  build_offset_arrays() of lists of different lengths
    DataShapeError: `x` is a list of 2 arrays with different lengths, so it has no rows. If each array contains
      the spike times of one neuron, pass nmi.Spikes(x, bin_size=...).
  create_dataset() of lists of different lengths
    DataShapeError: `x` is a list of 2 arrays with different lengths, so it has no rows. If each array contains
      the spike times of one neuron, pass nmi.Spikes(x, bin_size=...).
  create_dataset((x, y))
    TypeError: `x` must be an np.ndarray, a torch.Tensor, a list or a record of a signal, such as
      nmi.Continuous(data). It is of the type tuple.
  build_offset_arrays() of nmi.Continuous(x)
    TypeError: The signal `x` must be an array of shape (n_samples, n_channels). It is nmi.Continuous(400
      samples × 2 channels). nmi.custom_quantity() puts the records of signals on one grid of rows and takes the
      same spec.
  build_offset_arrays() of an array of the shape (0, 2)
    ValueError: `x` holds no data.
  create_dataset() of an array of the shape (0, 2)
    ValueError: `x` holds no data.
  build_offset_arrays() of an array of the shape (400, 0)
    ValueError: `x` holds no data.
  create_dataset() of an array of the shape (400, 0)
    ValueError: `x` holds no data.
  build_offset_arrays() of None
    TypeError: `x` must be an np.ndarray, a torch.Tensor, a list or a record of a signal, such as
      nmi.Continuous(data). It is of the type NoneType.
  create_dataset() of None
    TypeError: `x` must be an np.ndarray, a torch.Tensor, a list or a record of a signal, such as
      nmi.Continuous(data). It is of the type NoneType.
  build_offset_arrays() of an array of a single value
    DataShapeError: `x` is a 0-D array, so it has no rows. A signal has the shape (n_samples, n_channels).
  create_dataset() of an array of a single value
    DataShapeError: `x` is a 0-D array, so it has no rows. A signal has the shape (n_samples, n_channels).
PART 5. The draw of a shift on a grid in time (R29)
  with torch.Generator().manual_seed(7): 0.26746127009391785
  without a generator, seed 3 of torch and seed 5 of numpy: 0.0021317601203918457
  without a generator, seed 3 of torch and seed 6 of numpy: 0.0021317601203918457
  without a generator, seed 4 of torch and seed 5 of numpy: 0.2798193097114563
  the seed of torch alone sets the draw: yes
PART 6. The settings of an augmentation (R34 and R33)
  augmentation_params={'channel_dropout': {'prob': 0.5}}
    returns 0.530889
  augmentation_params={'channel_dropout': {'p': 0.5}}
    TypeError: The augmentation 'channel_dropout' of nmi.Training(augmentation_params=...) has no setting `p`.
      No other part of the library has it. reference/USING.md lists the settings of each augmentation.
  augmentation_params={'gaussian_noise': {'prob': 0.5}}
    TypeError: The augmentation 'gaussian_noise' of nmi.Training(augmentation_params=...) has no setting `prob`.
      It is a setting of the augmentations 'random_flip_vertical', 'random_flip_horizontal', 'random_erase' and
      'channel_dropout', as in nmi.Training(augmentation_params={'random_flip_vertical': {'prob': ...}}).
  augmentation_params={'random_crop': {'std': 1.0}}
    TypeError: The augmentation 'random_crop' of nmi.Training(augmentation_params=...) has no setting `std`. It
      is a setting of the augmentation 'gaussian_noise', as in
      nmi.Training(augmentation_params={'gaussian_noise': {'std': ...}}).
PART 7. A signal of one axis (R130)
  transfer_entropy(source=x[:, 0], target=y)
    DataShapeError: `source` is a 1-D array. A function over time reads a plain array as a series of shape
      (n_samples, n_channels). The series of one channel is the column data[:, None].
  transfer_entropy(source=x[:, 0][:, None], target=y), as the refusal says
    returns 0.004294
  mi(x[:, 0], y)
    DataShapeError: `x` holds the rows of the call as given, of shape (samples, channels) or (samples, channels,
      window). It is a 1-D array. The rows of one channel are the column data[:, None], and window_size=... cuts
      a signal of one channel into rows.
PART 8. The hint of a refused name (R131)
  mi(x, y, sweep_grid={'pairwise': [True]})
    TypeError: sweep_grid of mi() takes no key `pairwise`. It is an argument of mi(), conditional_mi(),
      transfer_entropy() and conditional_transfer_entropy(), as in mi(..., pairwise=...).
  mi(x, y, sweep_grid={'n_layer': [2]})
    TypeError: sweep_grid of mi() takes no key `n_layer`. Did you mean `n_layers`?
  652 pairs of a place and a name of the library, texts whose hint is the name itself: 0
PART 9. The scale of a constant signal in the line of the data check (R165)
  mi(x, y) with x = 0.1 in 64 bits
    logs: Data check: 400 rows reach the estimator, a nonparametric estimate holds none out. Their scale is `x`
      0 and `y` 1.45.
  mi(x, y) with x = 0.7 in 32 bits
    logs: Data check: 400 rows reach the estimator, a nonparametric estimate holds none out. Their scale is `x`
      0 and `y` 1.45.
  mi(x, y) with x = random values times 1e30
    logs: Data check: 400 rows reach the estimator, a nonparametric estimate holds none out. Their scale is `x`
      1e+30 and `y` 1.45.
PART 10. The form of a spec (R193)
  build_offset_arrays() with the group A = ['x']
    TypeError: Group 'A' of the spec must be a list of pairs (name, offset), as in {'A': [('x', 0)], 'B': [('y',
      0)]}. It is ['x'].
  build_offset_arrays() with the group A = [('x', 0, 1)]
    TypeError: Group 'A' of the spec must be a list of pairs (name, offset), as in {'A': [('x', 0)], 'B': [('y',
      0)]}. It is [('x', 0, 1)].
  build_offset_arrays() with the group A = [3]
    TypeError: Group 'A' of the spec must be a list of pairs (name, offset), as in {'A': [('x', 0)], 'B': [('y',
      0)]}. It is [3].
  build_offset_arrays() with the group A = 5
    TypeError: Group 'A' of the spec must be a list of pairs (name, offset), as in {'A': [('x', 0)], 'B': [('y',
      0)]}. It is 5.
  build_offset_arrays() with the group A = [(['x'], 0)]
    TypeError: Group 'A' of the spec must be a list of pairs (name, offset), as in {'A': [('x', 0)], 'B': [('y',
      0)]}. It is [(['x'], 0)].
  build_offset_arrays() with the group A = [('x', 0.5)]
    TypeError: The offset of `x` in group 'A' must be a whole number. It is 0.5. An offset counts time steps.
  build_offset_arrays() with the group A = (('x', 0), ('x', 1))
    returns rows of the shapes (399, 2, 2), (399, 2, 1), digest 701ddf321fc4
PART 11. The pairs of conditional_mi() under a lag (R204)
  Gaussian, lag=2: conditional_mi(x, y, given=w, pairwise=[(0, 0), (1, 1)])
    returns 1.209381 0.005148
    the two pairs as two signals each: 1.209381 0.005148
  KSG, lag=-2: conditional_mi(x, y, given=w, pairwise=[(0, 0), (1, 1)])
    returns 0.000000 1.369055
    the two pairs as two signals each: 0.000000 1.369055
  network, lag=2: conditional_mi(x, y, given=w, pairwise=[(0, 0), (1, 1)])
    returns 0.853034 0.004394
    the two pairs as two signals each: 0.853034 0.004394
  Gaussian, lag=2, window_size=1: the same pairs
    returns 1.209381 0.005148
PART 12. Calls that keep their numbers
  mi of two arrays
    returns 1.024657
  mi of records of a signal and of labels
    returns 0.050057
  mi of spike times under a lag
    returns 0.355508
  the pairs of conditional_mi
    returns 0.324586 0.074703 0.000000 0.513111
  transfer_entropy of spikes
    returns 28.386696
  mi with a transform and a network
    returns 0.783443
  build_offset_arrays
    returns rows of the shapes (399, 2, 1), (399, 2, 1), digest 30c9bea71728
"""
import hashlib
import io
import logging
import textwrap
import warnings

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.data import build_offset_arrays, create_dataset
from neural_mi.data.shifters import GridShifter
from neural_mi.places import class_place, function_place, grid_place, name_error
from neural_mi.transforms import PCA

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
KSG = dict(estimator=nmi.Estimator('ksg'), show_progress=False, seed=0)
NETWORK = dict(model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2), show_progress=False, seed=0, device='cpu')
STANDARD = nmi.Preprocessing(channel_transform='std')
rng = np.random.default_rng(0)
X = rng.normal(size=(400, 2))
Y = X @ np.array([[1.0, 0.3], [0.2, 1.0]]) + rng.normal(size=(400, 2))
W = X[:, :1] + rng.normal(size=(400, 1))
LABELS = rng.integers(0, 3, (400, 1))
CLOCK = np.arange(400) / 100
FIRST = np.concatenate([[-0.05], CLOCK[1:]])
JITTER = CLOCK + rng.uniform(-1e-3, 1e-3, 400)
SPIKES = [np.sort(rng.uniform(0, 4, 60)) for _ in range(3)]
BURST = SPIKES + [np.sort(rng.uniform(0, 4, 900))]
LATER = [train + 0.005 for train in SPIKES]
SPEC = {'A': [('x', -1)], 'B': [('x', 0)]}


def show(text: str, indent: str = '    ') -> None:
    """Print ``text`` in lines of at most 112 characters."""
    print(textwrap.fill(' '.join(text.split()), 112, initial_indent=indent, subsequent_indent=indent + '  ',
                        break_long_words=False, break_on_hyphens=False))


def heard(fn) -> tuple:
    """The outcome of ``fn()``, the texts of its warnings and the lines of its log. The log of the call goes to no other
    place."""
    stream, kept = io.StringIO(), list(nmi.logger.handlers)
    nmi.logger.handlers[:] = [logging.StreamHandler(stream)]
    nmi.set_verbosity('debug')
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                outcome = fn()
            except Exception as error:  # the probe prints every outcome
                outcome = error
    finally:
        nmi.set_verbosity('warning')
        nmi.logger.handlers[:] = kept
    return outcome, [' '.join(str(w.message).split()) for w in caught], stream.getvalue().splitlines()


def value(outcome) -> str:
    """What a call returns, as one text: an estimate, a table of estimates, a digest of rows or an error."""
    if isinstance(outcome, Exception):
        return f"{type(outcome).__name__}: {outcome}"
    if isinstance(outcome, nmi.Results):
        return "returns " + ' '.join(f"{v:.6f}" for v in outcome.dataframe['estimate_mean'])
    if isinstance(outcome, tuple):
        parts = [part.numpy() for part in outcome if part is not None]
    else:
        parts = [np.asarray(outcome.signal(name).data) for name in outcome.signal_names]
    digest = hashlib.sha256(b''.join(part.tobytes() for part in parts)).hexdigest()[:12]
    return f"returns rows of the shapes {', '.join(str(part.shape) for part in parts)}, digest {digest}"


def run(label: str, fn, *about: str, outcome: bool = True) -> None:
    """Print the outcome of a call, unless ``outcome`` is False, and each warning and line of the log that contains one
    of the texts ``about``."""
    print(f"  {label}")
    result, warned, logged = heard(fn)
    if outcome or isinstance(result, Exception):
        show(value(result))
    for kind, texts in (('warns', warned), ('logs', logged)):
        for text in texts:
            if any(part in text for part in about):
                show(f"{kind}: {text}")


def part_1() -> None:
    print("PART 1. The settings of a record that the call does not read (R6)")
    unread = 'given but not used'
    y, timed = nmi.Continuous(Y), nmi.Continuous(Y, timestamps=CLOCK)
    x = nmi.Continuous(X, warn_period_deviation_above=0.01)
    run("mi(nmi.Continuous(x, warn_period_deviation_above=0.01), y, window_size=5)",
        lambda: nmi.mi(x, y, window_size=5, **KSG), unread)
    x2 = nmi.Continuous(X, timestamps=CLOCK, warn_period_deviation_above=0.01)
    run("the same with time stamps on one regular clock", lambda: nmi.mi(x2, timed, window_size=0.05, **KSG), unread)
    x3 = nmi.Continuous(X, timestamps=JITTER, warn_period_deviation_above=0.5)
    run("the same with time stamps that jitter, so the call reads the setting",
        lambda: nmi.mi(x3, timed, window_size=0.05, **KSG), unread)
    x4 = nmi.Categorical(LABELS, warn_encoding_width_above=5, min_coverage_fraction=0.5)
    run("mi(nmi.Categorical(x, warn_encoding_width_above=5, min_coverage_fraction=0.5), y, window_size=5)",
        lambda: nmi.mi(x4, y, window_size=5, **KSG), unread)
    x5 = nmi.Spikes(SPIKES, bin_size=0.05, padding_value=0.0)
    run("mi(nmi.Spikes(x, bin_size=0.05, padding_value=0.0), y, window_size=0.1)",
        lambda: nmi.mi(x5, timed, window_size=0.1, **KSG), unread)
    x6 = nmi.Continuous(X, timestamps=JITTER, warn_bridged_fraction_above=0.2)
    run("the setting warn_bridged_fraction_above beside sweep_grid={'interpolation_method': [None, 'linear']}, so one "
        "of two\n  configurations reads it",
        lambda: nmi.mi(x6, timed, window_size=0.05, sweep_grid={'interpolation_method': [None, 'linear']}, **KSG),
        unread)
    run("create_dataset(nmi.Spikes(x, drop_empty_windows=True), window_size=0.05, keep_every_window=True)",
        lambda: create_dataset(nmi.Spikes(SPIKES, drop_empty_windows=True), window_size=0.05, keep_every_window=True),
        unread)


def part_2() -> None:
    print("PART 2. A step without a window and a window without a raw signal (R7)")
    run("create_dataset(x, x, step_size=2)", lambda: create_dataset(X, X, step_size=2))
    run("create_dataset(nmi.Continuous(x), step_fraction=0.5)",
        lambda: create_dataset(nmi.Continuous(X), step_fraction=0.5))
    run("mi(x, y, step_size=2)", lambda: nmi.mi(X, Y, step_size=2, **GAUSSIAN))
    run("create_dataset(rows of three axes, window_size=5, step_size=2)",
        lambda: create_dataset(X[..., None], window_size=5, step_size=2))


def part_3() -> None:
    print("PART 3. The name of a signal in a message (R20 and R23)")
    timed = nmi.Continuous(Y, timestamps=CLOCK)
    binned = nmi.Spikes(SPIKES, bin_size=0.05)
    run("transfer_entropy(source=spikes, target=spikes) with a channel transform",
        lambda: nmi.transfer_entropy(source=binned, target=binned, history_window=1, preprocessing=STANDARD,
                                     **GAUSSIAN), 'Preprocessing leaves', outcome=False)
    run("transfer_entropy(source=x, target=y) with PCA(n_components=1)",
        lambda: nmi.transfer_entropy(source=X, target=Y, history_window=1, **GAUSSIAN,
                                     preprocessing=nmi.Preprocessing(channel_transform=PCA(n_components=1))),
        'PCA keeps', 'Their scale is', outcome=False)
    run("mi(x, spikes with a burst, window_size=0.1)",
        lambda: nmi.mi(timed, nmi.Spikes(BURST), window_size=0.1, **KSG), 'sets the width', outcome=False)
    run("mi() of two signals whose first interval is six times the others",
        lambda: nmi.mi(nmi.Continuous(X, timestamps=FIRST, gap_factor=20),
                       nmi.Continuous(Y, timestamps=FIRST, gap_factor=20), window_size=0.05, **KSG),
        'first inter-sample', outcome=False)
    run("create_dataset(nmi.Spikes(x, bin_size=0.5), y, window_size=0.1)",
        lambda: create_dataset(nmi.Spikes(SPIKES, bin_size=0.5), timed, window_size=0.1), 'bin', outcome=False)
    run("mi(x, y) with one channel of y far from zero", lambda: nmi.mi(X, Y + np.array([1e7, 0.0]), **GAUSSIAN),
        'from zero', outcome=False)
    run("mi(x, y, lag=2) with the rows of x built already", lambda: nmi.mi(X[..., None], Y, lag=2, **GAUSSIAN),
        'built already', outcome=False)
    run("conditional_mi(x, y, given=w)", lambda: nmi.conditional_mi(X, Y, given=W, **GAUSSIAN), 'Their scale is',
        outcome=False)
    run("active_information_storage(spikes) with a spike before 0",
        lambda: nmi.active_information_storage(nmi.Spikes([np.array([-1.0, 2.0])], bin_size=0.1), history_window=1,
                                               **KSG))
    run("create_dataset({'state': labels below 0}, window_size=2)",
        lambda: create_dataset({'state': nmi.Categorical(LABELS - 1)}, window_size=2))
    run("create_dataset(nmi.Continuous(x.tolist()))", lambda: create_dataset(nmi.Continuous(X.tolist())))


def part_4() -> None:
    print("PART 4. The forms of a signal in build_offset_arrays() and in create_dataset() (R28)")

    def with_value(value, dtype=float):
        rows = X.astype(dtype)
        rows[3, 1] = value
        return rows

    forms = {'an array with one NaN': with_value(np.nan), 'an array with one infinite value': with_value(np.inf),
             'complex numbers': X + 1j, 'an array of objects': X.astype(object), 'big-endian floats': X.astype('>f8'),
             'lists of different lengths': [np.zeros(3), np.zeros(4)]}
    for label, rows in forms.items():
        run(f"build_offset_arrays() of {label}", lambda: build_offset_arrays({'x': rows}, SPEC))
        run(f"create_dataset() of {label}", lambda: create_dataset(rows))
    run("create_dataset((x, y))", lambda: create_dataset((X, Y)))
    run("build_offset_arrays() of nmi.Continuous(x)", lambda: build_offset_arrays({'x': nmi.Continuous(X)}, SPEC))
    for label, form in {"an array of the shape (0, 2)": X[:0], "an array of the shape (400, 0)": X[:, :0], "None": None,
                        "an array of a single value": np.array(3.0)}.items():
        run(f"build_offset_arrays() of {label}", lambda: build_offset_arrays({'x': form}, SPEC))
        run(f"create_dataset() of {label}", lambda: create_dataset(form))


def part_5() -> None:
    print("PART 5. The draw of a shift on a grid in time (R29)")
    grid = GridShifter({}, {}, np.arange(3.0), {}, 0.5, offsets=None)
    print(f"  with torch.Generator().manual_seed(7): {grid.random_shift(torch.Generator().manual_seed(7))!r}")
    drawn = {}
    for torch_seed, numpy_seed in ((3, 5), (3, 6), (4, 5)):
        torch.manual_seed(torch_seed)
        np.random.seed(numpy_seed)
        drawn[torch_seed, numpy_seed] = grid.random_shift()
        print(f"  without a generator, seed {torch_seed} of torch and seed {numpy_seed} of numpy: "
              f"{drawn[torch_seed, numpy_seed]!r}")
    print(f"  the seed of torch alone sets the draw: {'yes' if drawn[3, 5] == drawn[3, 6] else 'no'}")


def part_6() -> None:
    print("PART 6. The settings of an augmentation (R34 and R33)")

    def call(**params):
        return nmi.mi(X, Y, training=nmi.Training(max_epochs=20, learning_rate=1e-2, augmentation_params=params),
                      **NETWORK)

    run("augmentation_params={'channel_dropout': {'prob': 0.5}}", lambda: call(channel_dropout={'prob': 0.5}))
    run("augmentation_params={'channel_dropout': {'p': 0.5}}", lambda: call(channel_dropout={'p': 0.5}))
    run("augmentation_params={'gaussian_noise': {'prob': 0.5}}", lambda: call(gaussian_noise={'prob': 0.5}))
    run("augmentation_params={'random_crop': {'std': 1.0}}", lambda: call(random_crop={'std': 1.0}))


def part_7() -> None:
    print("PART 7. A signal of one axis (R130)")
    one = X[:, 0]
    run("transfer_entropy(source=x[:, 0], target=y)",
        lambda: nmi.transfer_entropy(source=one, target=Y, history_window=1, **GAUSSIAN))
    run("transfer_entropy(source=x[:, 0][:, None], target=y), as the refusal says",
        lambda: nmi.transfer_entropy(source=one[:, None], target=Y, history_window=1, **GAUSSIAN))
    run("mi(x[:, 0], y)", lambda: nmi.mi(one, Y, **GAUSSIAN))


def part_8() -> None:
    print("PART 8. The hint of a refused name (R131)")
    run("mi(x, y, sweep_grid={'pairwise': [True]})",
        lambda: nmi.mi(X, Y, sweep_grid={'pairwise': [True]}, **GAUSSIAN))
    run("mi(x, y, sweep_grid={'n_layer': [2]})", lambda: nmi.mi(X, Y, sweep_grid={'n_layer': [2]}, **GAUSSIAN))
    places = [grid_place('mi'), grid_place('transfer_entropy'), function_place('mi'), class_place('Training')]
    names = sorted({name for place in places for name in place.has})
    texts = [(name, str(name_error(place, name))) for place in places for name in names]
    print(f"  {len(texts)} pairs of a place and a name of the library, texts whose hint is the name itself: "
          f"{sum(f'Did you mean `{name}`?' in text for name, text in texts)}")


def part_9() -> None:
    print("PART 9. The scale of a constant signal in the line of the data check (R165)")
    for label, rows in (('0.1 in 64 bits', np.full((400, 1), 0.1)), ('0.7 in 32 bits', np.full((400, 1), 0.7, 'f4')),
                        ('random values times 1e30', X * 1e30)):
        run(f"mi(x, y) with x = {label}", lambda: nmi.mi(rows, Y, **GAUSSIAN), 'Their scale is', 'overflow',
            outcome=False)


def part_10() -> None:
    print("PART 10. The form of a spec (R193)")
    for group in (['x'], [('x', 0, 1)], [3], 5, [(['x'], 0)], [('x', 0.5)], (('x', 0), ('x', np.int64(1)))):
        run(f"build_offset_arrays() with the group A = {group!r}".replace('np.int64(1)', '1'),
            lambda: build_offset_arrays({'x': X, 'y': Y}, {'A': group, 'B': [('y', 0)]}))


def part_11() -> None:
    print("PART 11. The pairs of conditional_mi() under a lag (R204)")
    drive = np.random.default_rng(1).normal(size=(400, 1))
    x = np.random.default_rng(2).normal(size=(400, 2)) + 0.6 * drive
    y = (np.column_stack([np.roll(x[:, 0], 2), np.roll(x[:, 1], -2)])
         + 0.5 * np.random.default_rng(3).normal(size=(400, 2)))
    trained = {**NETWORK, 'training': nmi.Training(max_epochs=25, batch_size=64, learning_rate=5e-3)}
    for name, settings, lag in (('Gaussian', GAUSSIAN, 2), ('KSG', KSG, -2), ('network', trained, 2)):
        run(f"{name}, lag={lag}: conditional_mi(x, y, given=w, pairwise=[(0, 0), (1, 1)])",
            lambda: nmi.conditional_mi(x, y, given=drive, pairwise=[(0, 0), (1, 1)], lag=lag, **settings))
        alone = [heard(lambda: nmi.conditional_mi(x[:, [i]], y[:, [i]], given=drive, lag=lag, **settings))[0].estimate
                 for i in (0, 1)]
        print(f"    the two pairs as two signals each: {' '.join(f'{v:.6f}' for v in alone)}")
    run("Gaussian, lag=2, window_size=1: the same pairs",
        lambda: nmi.conditional_mi(nmi.Continuous(x), nmi.Continuous(y), given=nmi.Continuous(drive), lag=2,
                                   pairwise=[(0, 0), (1, 1)], window_size=1, **GAUSSIAN))


def part_12() -> None:
    print("PART 12. Calls that keep their numbers")
    timed = nmi.Continuous(Y, timestamps=CLOCK)
    calls = {
        'mi of two arrays': lambda: nmi.mi(X, Y, **KSG),
        'mi of records of a signal and of labels': lambda: nmi.mi(nmi.Categorical(LABELS, timestamps=CLOCK), timed,
                                                                 window_size=0.05, **KSG),
        'mi of spike times under a lag': lambda: nmi.mi(nmi.Spikes(SPIKES), nmi.Spikes(LATER), window_size=0.1,
                                                        lag=0.01, **KSG),
        'the pairs of conditional_mi': lambda: nmi.conditional_mi(X, Y, given=W, pairwise=True, **KSG),
        'transfer_entropy of spikes': lambda: nmi.transfer_entropy(source=nmi.Spikes(SPIKES, bin_size=0.005),
                                                                  target=nmi.Spikes(LATER, bin_size=0.005),
                                                                  history_window=2, **GAUSSIAN),
        'mi with a transform and a network': lambda: nmi.mi(X, Y, preprocessing=STANDARD, **NETWORK,
                                                            training=nmi.Training(max_epochs=20, learning_rate=1e-2)),
        'build_offset_arrays': lambda: build_offset_arrays({'x': X}, SPEC),
    }
    for label, call in calls.items():
        run(label, call)


if __name__ == '__main__':
    for part in (part_1, part_2, part_3, part_4, part_5, part_6, part_7, part_8, part_9, part_10, part_11, part_12):
        part()
