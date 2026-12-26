"""What does a direct call of an estimator do with a value that is NaN or infinite, and which channels count as constant?

The script follows three entries of plan/part2/7_audit_before_release.md and three faults that the step F-81 found.

- Part 1 follows the entry R153. It calls ksg_mi(), ksg_cmi(), gaussian_mi() and gaussian_cmi() on rows with one value
  that is NaN, +inf or -inf in each of their arguments, for both values of `gaussianize` and for `exclusion_window` as
  'auto' and as 0. It also passes the rows as a tensor, as a list and as windows, rows of integers, rows whose values
  are all NaN and rows with a value that is finite in 64 bits and beyond the range of 32 bits. The functions of the
  library are called on the same signals beside them.
- Part 2 follows the entry R149. A channel of one value is judged by the three readers of the judgement of the
  transforms (neural_mi.transforms.constant_channels): the transform Standardize, the scaling of the input of an
  encoder (ChannelScaling) and the check of the signals of a call. The channel has the value 0.1, 0.3, 0.7 or 5.0, in
  64 bits and in 32 bits. It is alone in its signal, or it lies beside a channel of noise of the scale 1 or of the
  scale 1e-9. The part also passes the signal to the transforms ZCA, ARWhitening and PCA. It prints a channel with two
  values as well, a channel that varies, and the estimates of the calls that read such signals. One table gives the
  estimate of a call whose Y follows the other channel of X, for four values of the channel of one value, under each
  transform and for both estimators without a network. The last lines of the part give a direct call of ksg_cmi()
  for four values of a conditioning column of one value. Below each call they give the column as the search reads
  it before the ranks, with the noise that the call draws for it.
- Part 3 follows the entry R151. It passes rows of five axes to each encoder of the library, to the concat critic and
  to the two estimators without a network. The step F-81 does not change these calls.
- Part 4 gives three faults that the step F-81 found and does not repair. A quantity over time reads a signal of 64
  bits in 32 bits before the preprocessing (R163). ZCA scales a channel of a small scale by less than it scales the
  other channels (R166). KSG with `gaussianize=True` returns another estimate after a monotone change of a column
  that leaves a few values far from the others (R164). For each change the part also prints how many rows get
  another rank from the search (neural_mi.estimators.ksg.prepare) than the column has before the change.
- Part 5 passes 18 kinds of data to each transform of the library. No channel of these data has a mean that the
  arithmetic rounds. The part prints the type, the precision and the shape of what the transform returns, with a
  digest of its values and a digest of what the transform fits. The step F-81 does not change these lines.

Each line gives a call and what it returns or the error that stops it. A line "warns" or "logs" below it gives a
message of the call. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/values_that_are_not_finite_and_channels_of_one_value.py

A copy of the script in a worktree of an earlier commit prints the lines of that commit.

OUTPUT_BEFORE (commit a813f81, before step F-81)
PART 1. A value that is NaN or infinite in a direct call of an estimator (R153)
  the rows: A, B and C are 400 rows of two channels of 64 bits. Channel 0 of B follows channel 0 of A.
  ksg_mi(a, b)                                                                   returns 0.2357 nats
  ksg_mi(a, b, gaussianize=False, exclusion_window=0)                            returns 0.2396 nats
  ksg_cmi(a, b, c)                                                               returns 0.2130 nats
  gaussian_mi(a, b)                                                              returns 0.2791 nats
  gaussian_cmi(a, b, c)                                                          returns 0.2800 nats
  one NaN in row 7 of channel 1 of x
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        returns 0.2718 nats
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             returns 0.2718 nats
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: data must be finite, check for nan or inf values
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: data must be finite, check for nan or inf values
  gaussian_mi(x, y)                                                              returns nan nats
      warns (2 times): invalid value encountered in slogdet
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2300 nats
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (2 times): invalid value encountered in slogdet
  one NaN in row 7 of channel 1 of y
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        returns 0.2741 nats
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             returns 0.2741 nats
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: data must be finite, check for nan or inf values
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: data must be finite, check for nan or inf values
  gaussian_mi(x, y)                                                              returns nan nats
      warns (2 times): invalid value encountered in slogdet
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2286 nats
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (2 times): invalid value encountered in slogdet
  one NaN in row 7 of channel 1 of z
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2290 nats
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (4 times): invalid value encountered in slogdet
  one +inf in row 7 of channel 1 of x
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        returns 0.2718 nats
      warns (3 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             returns 0.2718 nats
      warns (2 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: data must be finite, check for nan or inf values
      warns (3 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_mi(x, y)                                                              returns nan nats
      warns (2 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2300 nats
      warns (2 times): invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (2 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  one +inf in row 7 of channel 1 of y
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        returns 0.2741 nats
      warns (3 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             returns 0.2741 nats
      warns (2 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: data must be finite, check for nan or inf values
      warns (3 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_mi(x, y)                                                              returns nan nats
      warns (2 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2286 nats
      warns (2 times): invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (2 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  one +inf in row 7 of channel 1 of z
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2290 nats
      warns (2 times): invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (4 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  one -inf in row 7 of channel 1 of x
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        returns 0.2718 nats
      warns (3 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             returns 0.2718 nats
      warns (2 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: data must be finite, check for nan or inf values
      warns (3 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_mi(x, y)                                                              returns nan nats
      warns (2 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2300 nats
      warns (2 times): invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (2 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  one -inf in row 7 of channel 1 of y
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        returns 0.2741 nats
      warns (3 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             returns 0.2741 nats
      warns (2 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: data must be finite, check for nan or inf values
      warns (3 times): invalid value encountered in subtract
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_mi(x, y)                                                              returns nan nats
      warns (2 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2286 nats
      warns (2 times): invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (2 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  one -inf in row 7 of channel 1 of z
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         returns 0.2290 nats
      warns (2 times): invalid value encountered in subtract
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: data must be finite, check for nan or inf values
      warns (2 times): invalid value encountered in subtract
  gaussian_cmi(x, y, z)                                                          returns nan nats
      warns (4 times): invalid value encountered in slogdet
      warns: invalid value encountered in subtract
  other rows and other forms of rows
  ksg_mi(x, b, exclusion_window=0), every value of x is NaN                      returns 0.0000 nats
  gaussian_mi(x, b), every value of x is NaN                                     returns nan nats
      warns (2 times): invalid value encountered in slogdet
  ksg_mi(a, y, exclusion_window=0), y has 3 such values in 2 channels            returns 0.0000 nats
  gaussian_mi(a, y), y has 3 such values in 2 channels                           returns nan nats
      warns (2 times): invalid value encountered in slogdet
  ksg_mi(tensor, tensor, exclusion_window=0), one NaN in y                       returns 0.2741 nats
  gaussian_mi(tensor, tensor), one NaN in y                                      returns nan nats
      warns (2 times): invalid value encountered in slogdet
  ksg_mi(list, list, exclusion_window=0), one NaN in y                           returns 0.2741 nats
  gaussian_mi(a, y), rows of 32 bits, one NaN in y                               returns nan nats
      warns (2 times): invalid value encountered in slogdet
  ksg_mi(a, windows, exclusion_window=0), windows (400, 2, 3), one NaN in channel 1 returns -0.0276 nats
      the same call without the NaN returns -0.0417 nats
  gaussian_mi(a, windows), windows (400, 2, 3), one NaN in channel 1             returns nan nats
      warns (2 times): invalid value encountered in slogdet
  ksg_mi(a, y, exclusion_window=0), one value of y is 1e39 in 64 bits            returns 0.2587 nats
  gaussian_mi(a, y), one value of y is 1e39 in 64 bits                           returns 0.2740 nats
  ksg_mi(a, y, exclusion_window=0), one value of y is 1e200 in 64 bits           returns 0.2761 nats
      warns: overflow encountered in square
  gaussian_mi(a, y), one value of y is 1e200 in 64 bits                          returns nan nats
      warns: invalid value encountered in divide
      warns (2 times): invalid value encountered in slogdet
  ksg_mi(x, y, exclusion_window=0), rows of integers                             returns 0.2318 nats
      warns: KSG assumes continuous values, and 68% of X's values in column 0 tie with another row's. That share is above nmi.Estim
      warns: KSG assumes continuous values, and 68% of Y's values in column 1 tie with another row's. That share is above nmi.Estim
  gaussian_mi(x, y), rows of integers                                            returns 0.2789 nats
  the functions of the library on A and on the Y with one NaN
  nmi.mi(a, y, estimator=nmi.Estimator('ksg'))                                   ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  nmi.conditional_mi(a, b, given=y, estimator=nmi.Estimator('ksg'))              ValueError: `given` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  nmi.mi(a, b, estimator=nmi.Estimator('ksg'))                                   returns 0.3400 bits
  nmi.conditional_mi(a, b, given=c, estimator=nmi.Estimator('ksg'))              returns 0.3073 bits
  nmi.mi(a, y, estimator=nmi.Estimator('gaussian'))                              ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  nmi.conditional_mi(a, b, given=y, estimator=nmi.Estimator('gaussian'))         ValueError: `given` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  nmi.mi(a, b, estimator=nmi.Estimator('gaussian'))                              returns 0.4027 bits
  nmi.conditional_mi(a, b, given=c, estimator=nmi.Estimator('gaussian'))         returns 0.4039 bits

PART 2. A channel of one value under the readers that judge whether a channel varies (R149)
  2a. Standardize().fit(x).transform(x): the number that divides channel 0 and the values of the channel after it
    float64 value 0.1  alone                           divides by 1.39e-17  gives -1 in every row
    float64 value 0.1  beside noise of the scale 1     divides by 1         gives 3.54e-15 in every row
    float64 value 0.1  beside noise of the scale 1e-9  divides by 3.54e-15  gives 1 in every row
    float64 value 0.3  alone                           divides by 1.11e-16  gives 1 in every row
    float64 value 0.3  beside noise of the scale 1     divides by 1         gives -1.67e-16 in every row
    float64 value 0.3  beside noise of the scale 1e-9  divides by 1.67e-16  gives -1 in every row
    float64 value 0.7  alone                           divides by 1.11e-16  gives 1 in every row
    float64 value 0.7  beside noise of the scale 1     divides by 1         gives -2.6e-14 in every row
    float64 value 0.7  beside noise of the scale 1e-9  divides by 2.6e-14   gives -1 in every row
    float64 value 5    alone                           divides by 1         gives 0 in every row
    float64 value 5    beside noise of the scale 1     divides by 1         gives 0 in every row
    float64 value 5    beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float32 value 0.1  alone                           divides by 1.49e-08  gives -1 in every row
    float32 value 0.1  beside noise of the scale 1     divides by 1.51e-06  gives -1 in every row
    float32 value 0.1  beside noise of the scale 1e-9  divides by 1.51e-06  gives -1 in every row
    float32 value 0.3  alone                           divides by 1         gives 0 in every row
    float32 value 0.3  beside noise of the scale 1     divides by 6.08e-06  gives 1 in every row
    float32 value 0.3  beside noise of the scale 1e-9  divides by 6.08e-06  gives 1 in every row
    float32 value 0.7  alone                           divides by 1.19e-07  gives 1 in every row
    float32 value 0.7  beside noise of the scale 1     divides by 6.79e-06  gives 1 in every row
    float32 value 0.7  beside noise of the scale 1e-9  divides by 6.79e-06  gives 1 in every row
    float32 value 5    alone                           divides by 1         gives 0 in every row
    float32 value 5    beside noise of the scale 1     divides by 1         gives 0 in every row
    float32 value 5    beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float64 the values 0.1 and 0.1 + 1e-12 in the two halves of one channel: divides by 5e-13, gives 2 values from -1 to 1
      ZCA, ARWhitening and PCA on the signal of 64 bits: the channel after the transform. Beside noise, the line also gives the largest difference of the other channel from the transform of the noise alone.
    ZCA()         value 0.1  alone                           gives -1 in every row
    ZCA()         value 0.1  beside noise of the scale 1     gives 2000 values from 3.48e-11 to 3.48e-11, the other channel differs by 2.2e-16 of its largest value
    ZCA()         value 0.1  beside noise of the scale 1e-9  gives 0.0348 in every row, the other channel differs by 3.4e-16 of its largest value
    ZCA()         value 0.7  alone                           gives 1 in every row
    ZCA()         value 0.7  beside noise of the scale 1     gives 2000 values from -2.56e-10 to -2.56e-10, the other channel differs by 2.2e-16 of its largest value
    ZCA()         value 0.7  beside noise of the scale 1e-9  gives -0.256 in every row, the other channel differs by 3.4e-16 of its largest value
    ZCA()         value 5    alone                           gives 0 in every row
    ZCA()         value 5    beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.6e-17 of its largest value
    ZCA()         value 5    beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 3.4e-16 of its largest value
    ARWhitening() value 0.1  alone                           gives 2 values from -1.39e-17 to -6.94e-21
    ARWhitening() value 0.1  beside noise of the scale 1     gives 2 values from 1.77e-18 to 3.54e-15, the other channel differs by 5.5e-17 of its largest value
    ARWhitening() value 0.1  beside noise of the scale 1e-9  gives 2 values from 1.77e-18 to 3.54e-15, the other channel differs by 1.3e-17 of its largest value
    ARWhitening() value 0.7  alone                           gives 2 values from 5.55e-20 to 1.11e-16
    ARWhitening() value 0.7  beside noise of the scale 1     gives 2 values from -2.6e-14 to -1.3e-17, the other channel differs by 5.5e-17 of its largest value
    ARWhitening() value 0.7  beside noise of the scale 1e-9  gives 2 values from -2.6e-14 to -1.3e-17, the other channel differs by 1.3e-17 of its largest value
    ARWhitening() value 5    alone                           gives 0 in every row
    ARWhitening() value 5    beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.5e-17 of its largest value
    ARWhitening() value 5    beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 1.3e-17 of its largest value
    PCA()         value 0.1  alone                           gives -1.39e-17 in every row
    PCA()         value 0.1  beside noise of the scale 1     gives 2000 values from 3.54e-15 to 3.54e-15, the other channel differs by 2.2e-16 of its largest value
    PCA()         value 0.1  beside noise of the scale 1e-9  gives 3.54e-15 in every row, the other channel differs by 1.3e-17 of its largest value
    PCA()         value 0.7  alone                           gives 1.11e-16 in every row
    PCA()         value 0.7  beside noise of the scale 1     gives 2000 values from -2.6e-14 to -2.6e-14, the other channel differs by 5.5e-17 of its largest value
    PCA()         value 0.7  beside noise of the scale 1e-9  gives -2.6e-14 in every row, the other channel differs by 1.3e-17 of its largest value
    PCA()         value 5    alone                           gives 0 in every row
    PCA()         value 5    beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.5e-17 of its largest value
    PCA()         value 5    beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 1.3e-17 of its largest value
  2b. ChannelScaling(n).fit(rows): the number that divides channel 0
    centre=True  float64 value 0.1  alone                           divides by 1.39e-17
    centre=True  float64 value 0.1  beside noise of the scale 1     divides by 1
    centre=True  float64 value 0.1  beside noise of the scale 1e-9  divides by 2.78e-17
    centre=True  float64 value 0.7  alone                           divides by 1.11e-16
    centre=True  float64 value 0.7  beside noise of the scale 1     divides by 1
    centre=True  float64 value 0.7  beside noise of the scale 1e-9  divides by 1.11e-16
    centre=True  float64 value 5    alone                           divides by 1
    centre=True  float64 value 5    beside noise of the scale 1     divides by 1
    centre=True  float64 value 5    beside noise of the scale 1e-9  divides by 1
    centre=True  float32 value 0.1  alone                           divides by 1
    centre=True  float32 value 0.1  beside noise of the scale 1     divides by 1
    centre=True  float32 value 0.1  beside noise of the scale 1e-9  divides by 1
    centre=True  float32 value 0.7  alone                           divides by 1
    centre=True  float32 value 0.7  beside noise of the scale 1     divides by 1
    centre=True  float32 value 0.7  beside noise of the scale 1e-9  divides by 1
    centre=True  float32 value 5    alone                           divides by 1
    centre=True  float32 value 5    beside noise of the scale 1     divides by 1
    centre=True  float32 value 5    beside noise of the scale 1e-9  divides by 1
    centre=False float64 value 0.1  alone                           divides by 0.1
    centre=False float64 value 0.1  beside noise of the scale 1     divides by 0.1
    centre=False float64 value 0.1  beside noise of the scale 1e-9  divides by 0.1
    centre=False float64 value 0.7  alone                           divides by 0.7
    centre=False float64 value 0.7  beside noise of the scale 1     divides by 0.7
    centre=False float64 value 0.7  beside noise of the scale 1e-9  divides by 0.7
    centre=False float64 value 5    alone                           divides by 5
    centre=False float64 value 5    beside noise of the scale 1     divides by 5
    centre=False float64 value 5    beside noise of the scale 1e-9  divides by 5
    centre=False float32 value 0.1  alone                           divides by 0.1
    centre=False float32 value 0.1  beside noise of the scale 1     divides by 0.1
    centre=False float32 value 0.1  beside noise of the scale 1e-9  divides by 0.1
    centre=False float32 value 0.7  alone                           divides by 0.7
    centre=False float32 value 0.7  beside noise of the scale 1     divides by 0.7
    centre=False float32 value 0.7  beside noise of the scale 1e-9  divides by 0.7
    centre=False float32 value 5    alone                           divides by 5
    centre=False float32 value 5    beside noise of the scale 1     divides by 5
    centre=False float32 value 5    beside noise of the scale 1e-9  divides by 5
  2c. The check of the signals of a call: nmi.mi(x, noise, estimator=nmi.Estimator('gaussian'))
  float64 value 0.1 alone                            returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      logs: Data check for mi(): `x`: 1 channel, scale 1.39e-17 to 1.39e-17, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.999 to 0.999, centred and scaled channel by channel by it
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 0.999.
  float64 value 0.1 beside noise of the scale 1      returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Mode
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.72 and y 1.
  float64 value 0.1 beside noise of the scale 1e-9   returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: The standard deviations of the channels of the signal `x` span a factor of 2.87e+05, more than Preprocessing(warn_scal
      logs: Data check for mi(): `x`: 2 channels, scale 3.54e-15 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 1.
  float64 value 0.3 alone                            returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      logs: Data check for mi(): `x`: 1 channel, scale 1.11e-16 to 1.11e-16, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.02 to 1.02, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.02.
  float64 value 0.3 beside noise of the scale 1      returns 0.0001 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.04 to 1.04, centred and scaled channel by channel by its encoder
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.734 and y 1.04.
  float64 value 0.3 beside noise of the scale 1e-9   returns 0.0001 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: The standard deviations of the channels of the signal `x` span a factor of 6.1e+06, more than Preprocessing(warn_scale
      logs: Data check for mi(): `x`: 2 channels, scale 1.67e-16 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.15 and y 1.01.
  float64 value 0.7 alone                            returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      logs: Data check for mi(): `x`: 1 channel, scale 1.11e-16 to 1.11e-16, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.985 to 0.985, centred and scaled channel by channel by it
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.19e-07 and y 0.985.
  float64 value 0.7 beside noise of the scale 1      returns 0.0001 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.998 to 0.998, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.799 and y 0.998.
  float64 value 0.7 beside noise of the scale 1e-9   returns 0.0002 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: The standard deviations of the channels of the signal `x` span a factor of 3.91e+04, more than Preprocessing(warn_scal
      logs: Data check for mi(): `x`: 2 channels, scale 2.6e-14 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.35 and y 1.01.
  float64 value 5 alone                              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.
  float64 value 5 beside noise of the scale 1        returns 0.0003 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its encoder
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 2.6 and y 1.01.
  float64 value 5 beside noise of the scale 1e-9     returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 2.5 and y 1.
  float32 value 0.1 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 1.
  float32 value 0.1 beside noise of the scale 1      returns 0.0011 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.975 to 0.975, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.72 and y 0.975.
  float32 value 0.1 beside noise of the scale 1e-9   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.03 to 1.03, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 1.03.
  float32 value 0.3 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.01.
  float32 value 0.3 beside noise of the scale 1      returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.993 to 0.993, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.734 and y 0.993.
  float32 value 0.3 beside noise of the scale 1e-9   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.15 and y 1.
  float32 value 0.7 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 0.983 to 0.983, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.19e-07 and y 0.983.
  float32 value 0.7 beside noise of the scale 1      returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.991 to 0.991, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.799 and y 0.991.
  float32 value 0.7 beside noise of the scale 1e-9   returns 0.0002 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.03 to 1.03, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.35 and y 1.03.
  float32 value 5 alone                              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.01.
  float32 value 5 beside noise of the scale 1        returns 0.0001 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.03 to 1.03, centred and scaled channel by channel by its encoder
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 2.6 and y 1.03.
  float32 value 5 beside noise of the scale 1e-9     returns 0.0003 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 2.5 and y 1.
  2d. The same signal of 64 bits in other calls
  the channel alone: estimator=nmi.Estimator('ksg', exclusion_window=0)                            returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      logs: Data check for mi(): `x`: 1 channel, scale 1.39e-17 to 1.39e-17, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by it
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 0.997.
  the channel alone: preprocessing=nmi.Preprocessing(channel_transform='std'), Gaussian            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.
  the channel alone: preprocessing=nmi.Preprocessing(check_rows_at_once=300), Gaussian             returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      logs: Data check for mi(): `x`: 1 channel, scale 1.38e-17 to 1.38e-17, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by it
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 0.997.
  the channel alone: a network of one epoch                                                        returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      logs: Data check for mi(): `x`: 1 channel, scale 1.39e-17 to 1.39e-17, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by it
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 1.49e-08 and y 0.997.
  the channel alone: a network of one epoch, preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0 and y 1.
  the channel alone: a network of one epoch without the scaling of its encoder, preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1.
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0 and y 1.
  the channel alone: preprocessing=nmi.Preprocessing(channel_transform='zca'), Gaussian            returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      logs: Data check for mi(): `x`: 1 channel, scale 1.11e-16 to 1.11e-16, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encode
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.19e-07 and y 1.
  the channel alone: window_size=2, preprocessing=nmi.Preprocessing(time_transform='ar'), Gaussian returns 0.0015 bits
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: Preprocessing(time_transform='ar') filters each channel by its own past, which changes what mi() measures. Only the ra
      logs: Data check for mi(): `x`: 1 channel, scale 3.1e-19 to 3.1e-19, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by its
      logs: Data check: 999 windows reach the estimator, a nonparametric estimate holds none out. Their scale is x 3.1e-19 and y 0.997.
  the channel beside noise of the scale 1e-9: estimator=nmi.Estimator('ksg', exclusion_window=0)   returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's. That share is above nmi.Esti
      warns: The standard deviations of the channels of the signal `x` span a factor of 2.87e+05, more than Preprocessing(warn_scal
      logs: Data check for mi(): `x`: 2 channels, scale 3.54e-15 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by i
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 0.997.
  the channel beside noise of the scale 1e-9: preprocessing=nmi.Preprocessing(channel_transform='std'), Gaussian returns 0.0006 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.866 and y 1.
  the channel beside noise of the scale 1e-9: preprocessing=nmi.Preprocessing(check_rows_at_once=300), Gaussian returns 0.0006 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: The standard deviations of the channels of the signal `x` span a factor of 2.01e+06, more than Preprocessing(warn_scal
      logs: Data check for mi(): `x`: 2 channels, scale 5.05e-16 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by i
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 0.997.
  the channel beside noise of the scale 1e-9: a network of one epoch                               returns 0.0003 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: The standard deviations of the channels of the signal `x` span a factor of 2.87e+05, more than Preprocessing(warn_scal
      logs: Data check for mi(): `x`: 2 channels, scale 3.54e-15 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by i
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0.05 and y 0.997.
  the channel beside noise of the scale 1e-9: a network of one epoch, preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0003 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0.866 and y 1.
  the channel beside noise of the scale 1e-9: a network of one epoch without the scaling of its encoder, preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0001 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1 to 1; `y`: 1 channel, scale 1 to 1.
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0.866 and y 1.
  the channel beside noise of the scale 1e-9: preprocessing=nmi.Preprocessing(channel_transform='zca'), Gaussian returns 0.0006 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.707 and y 1.
  the channel beside noise of the scale 1e-9: window_size=2, preprocessing=nmi.Preprocessing(time_transform='ar'), Gaussian returns 0.0027 bits
      warns: In channel 0 of the signal `x`, more than Preprocessing(warn_constant_fraction_above=0.9) of the values are one repeat
      warns: Preprocessing(time_transform='ar') filters each channel by its own past, which changes what mi() measures. Only the ra
      warns: The standard deviations of the channels of the signal `x` span a factor of 1.29e+07, more than Preprocessing(warn_scal
      logs: Data check for mi(): `x`: 2 channels, scale 7.91e-17 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by i
      logs: Data check: 999 windows reach the estimator, a nonparametric estimate holds none out. Their scale is x 7.19e-10 and y 0.997.
  a channel with the value 0.1 in its first half and 0.2 in its second, check_rows_at_once=500     returns 0.0006 bits
      logs: Data check for mi(): `x`: 1 channel, scale 0.05 to 0.05, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by its encode
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 0.997.
      Y follows the other channel of X: the estimate in bits for the values 0.1, 0.3, 0.7 and 5 of the channel of one value
    beside a channel of the scale 1, no transform, gaussian                              0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1, no transform, gaussian, window_size=2               1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1, no transform, ksg                                   0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1, no transform, ksg, window_size=2                    0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1, channel_transform='std', gaussian                   0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1, channel_transform='std', gaussian, window_size=2    1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1, channel_transform='std', ksg                        0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1, channel_transform='std', ksg, window_size=2         0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1, channel_transform='zca', gaussian                   0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1, channel_transform='zca', gaussian, window_size=2    1.016033 1.016031 1.016031 1.016031
    beside a channel of the scale 1, channel_transform='zca', ksg                        0.534196 0.534033 0.534290 0.534290
    beside a channel of the scale 1, channel_transform='zca', ksg, window_size=2         0.884199 0.884228 0.884218 0.884218
    beside a channel of the scale 1, channel_transform='pca', gaussian                   0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1, channel_transform='pca', gaussian, window_size=2    1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1, channel_transform='pca', ksg                        0.489611 0.489611 0.489611 0.489611
    beside a channel of the scale 1, channel_transform='pca', ksg, window_size=2         0.902781 0.902781 0.902781 0.902781
    beside a channel of the scale 1, channel_transform='copula', gaussian                0.507150 0.507150 0.507150 0.507150
    beside a channel of the scale 1, channel_transform='copula', gaussian, window_size=2 1.016117 1.016117 1.016117 1.016117
    beside a channel of the scale 1, channel_transform='copula', ksg                     0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1, channel_transform='copula', ksg, window_size=2      0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1, time_transform='ar', gaussian                       0.502966 0.502966 0.502966 0.502902
    beside a channel of the scale 1, time_transform='ar', gaussian, window_size=2        1.010264 1.010264 1.010264 1.008792
    beside a channel of the scale 1, time_transform='ar', ksg                            0.514558 0.514558 0.514558 0.514558
    beside a channel of the scale 1, time_transform='ar', ksg, window_size=2             0.863510 0.863510 0.863510 0.863510
    beside a channel of the scale 1e-9, no transform, gaussian                           0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1e-9, no transform, gaussian, window_size=2            1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1e-9, no transform, ksg                                0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1e-9, no transform, ksg, window_size=2                 0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1e-9, channel_transform='std', gaussian                0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1e-9, channel_transform='std', gaussian, window_size=2 1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1e-9, channel_transform='std', ksg                     0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1e-9, channel_transform='std', ksg, window_size=2      0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1e-9, channel_transform='zca', gaussian                0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1e-9, channel_transform='zca', gaussian, window_size=2 1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1e-9, channel_transform='zca', ksg                     0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1e-9, channel_transform='zca', ksg, window_size=2      0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1e-9, channel_transform='pca', gaussian                0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1e-9, channel_transform='pca', gaussian, window_size=2 1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1e-9, channel_transform='pca', ksg                     0.489611 0.489611 0.489611 0.489611
    beside a channel of the scale 1e-9, channel_transform='pca', ksg, window_size=2      0.902781 0.902781 0.902781 0.902781
    beside a channel of the scale 1e-9, channel_transform='copula', gaussian             0.507150 0.507150 0.507150 0.507150
    beside a channel of the scale 1e-9, channel_transform='copula', gaussian, window_size=2 1.016117 1.016117 1.016117 1.016117
    beside a channel of the scale 1e-9, channel_transform='copula', ksg                  0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1e-9, channel_transform='copula', ksg, window_size=2   0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1e-9, time_transform='ar', gaussian                    0.502966 0.502966 0.502966 0.502902
    beside a channel of the scale 1e-9, time_transform='ar', gaussian, window_size=2     1.010264 1.010264 1.010264 1.008792
    beside a channel of the scale 1e-9, time_transform='ar', ksg                         0.515059 0.514558 0.514169 0.514558
    beside a channel of the scale 1e-9, time_transform='ar', ksg, window_size=2          0.862488 0.863510 0.864174 0.863510
  2e. Direct calls of the estimators on rows of 64 bits with a channel of the value 0.1 (X) and 0.3 (Y)
  ksg_mi([noise, 0.1], [noise, 0.3], gaussianize=True, exclusion_window=0)       returns 0.0091 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above nmi.Esti
  ksg_mi(0.1, noise, gaussianize=True, exclusion_window=0)                       returns 0.0132 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
  ksg_mi(0.1, 0.3, gaussianize=True, exclusion_window=0)                         returns -0.0119 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimator('ksg',
  ksg_mi([noise, 0.1], [noise, 0.3], gaussianize=False, exclusion_window=0)      returns 0.0018 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above nmi.Esti
  ksg_mi(0.1, noise, gaussianize=False, exclusion_window=0)                      returns 0.0000 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
  ksg_mi(0.1, 0.3, gaussianize=False, exclusion_window=0)                        returns -0.0172 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimator('ksg',
  gaussian_mi([noise, 0.1], [noise, 0.3])                                        returns 0.0002 nats
      The value of a column of one value: ksg_cmi([noise, 0.1], y, z, exclusion_window=0) with Z of one value, to seven digits, and the column of Z as the search reads it before the ranks, with the noise of the call (neural_mi.estimators.ksg.prepare)
  Z of the value 0                                                               returns 0.3429836 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimator('ksg',
      the search reads the column with 2000 different values in 2000 rows, between -3.37158459e-08 and 3.1317064e-08
  Z of the value 0.3                                                             returns 0.3429819 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimator('ksg',
      the search reads the column with 1999 different values in 2000 rows, between 0.999999966 and 1.00000003
  Z of the value 0.7                                                             returns 0.3429819 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimator('ksg',
      the search reads the column with 1999 different values in 2000 rows, between 0.999999966 and 1.00000003
  Z of the value 5                                                               returns 0.3429836 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimator('ksg',
      the search reads the column with 2000 different values in 2000 rows, between -3.37158459e-08 and 3.1317064e-08

PART 3. Rows of five axes (R151). The step F-81 does not change these calls.
  the rows: X has the shape (200, 1, 2, 3, 4) and Y the shape (200, 2, 1)
  nmi.mi(x, y, model=nmi.Model(encoder='cnn'))                   RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 2, 3, 4]
  nmi.mi(x, y, model=nmi.Model(encoder='cnn2d'))                 ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 1, 2, 3, 4). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder='mlp')
  nmi.mi(x, y, model=nmi.Model(encoder='deepsets'))              RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x768 and 64x64)
  nmi.mi(x, y, model=nmi.Model(encoder='gru'))                   ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
  nmi.mi(x, y, model=nmi.Model(encoder='lru'))                   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x4 and 1x64)
  nmi.mi(x, y, model=nmi.Model(encoder='lstm'))                  ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
  nmi.mi(x, y, model=nmi.Model(encoder='mlp'))                   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x64)
  nmi.mi(x, y, model=nmi.Model(encoder='tcn'))                   RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 2, 3, 4]
  nmi.mi(x, y, model=nmi.Model(encoder='transformer'))           RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 5 is not equal to len(dims) = 3
  nmi.mi(y, x, model=nmi.Model(encoder_y='mlp'))                 RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x64)
  nmi.mi(x, y, model=nmi.Model(critic='concat'))                 RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (128x26 and 4x64)
  nmi.mi(x, y, model=nmi.Model(custom_encoder=Flat))             returns 0.0000 bits
  nmi.conditional_mi(x, y, given=y)                              RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x64)
  nmi.mi(x, pairwise=True)                                       ValueError: pairwise=True needs the signal `x` as an array of shape (samples, channels), as rows of shape (samples, channels, window) or as a list with one array of spike times for each neuron. It is a Tensor of shape (200, 1, 2, 3, 4).
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                   returns 0.0000 bits
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))              returns 0.1834 bits
      warns: The Gaussian estimator reads 200 rows of 26 dimensions, fewer than nmi.Estimator('gaussian', warn_rows_per_dimension_b
  nmi.mi(x, y, model=nmi.Model(encoder='mlp')), X of the shape (200, 1, 2, 3) returns 0.0008 bits
  nmi.mi(x, y), X of the shape (200,)                            DataShapeError: x holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D array. The rows of one channel are the column data[:, None], and window_size=... cuts a signal of one channel into rows.

PART 4. Three faults that the step F-81 found and does not repair (R163, R166 and R164)
  4a. A signal of 64 bits far from zero. X is 1e6 plus 1e-3 times a drive. Y is the drive one sample earlier plus noise (4000 samples).
  nmi.mi(x, y, lag=1, window_size=1), 'gaussian', preprocessing=nmi.Preprocessing(channel_transform='std')         returns 0.5023 bits
  nmi.transfer_entropy(source=x, target=y, history_window=1), 'gaussian', preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform=
  nmi.mi(x, y, lag=1, window_size=1), 'gaussian', no preprocessing                                                 returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
  nmi.transfer_entropy(source=x, target=y, history_window=1), 'gaussian', no preprocessing                         returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform=
  nmi.transfer_entropy(source=x - x.mean(), target=y, history_window=1), 'gaussian', no preprocessing              returns 0.5022 bits
  nmi.mi(x, y, lag=1, window_size=1), 'ksg', preprocessing=nmi.Preprocessing(channel_transform='std')              returns 0.4906 bits
  nmi.transfer_entropy(source=x, target=y, history_window=1), 'ksg', preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform=
  nmi.mi(x, y, lag=1, window_size=1), 'ksg', no preprocessing                                                      returns 0.0241 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
  nmi.transfer_entropy(source=x, target=y, history_window=1), 'ksg', no preprocessing                              returns 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform=
  nmi.transfer_entropy(source=x - x.mean(), target=y, history_window=1), 'ksg', no preprocessing                   returns 0.5266 bits
  4b. ZCA().fit(x).transform(x) on a channel of a small scale beside a channel of the scale 1 (4000 rows): the standard deviation of the small channel after the transform
    a channel of the scale 0.001: 0.9999
    a channel of the scale 0.0001: 0.9976
    a channel of the scale 1e-05: 0.09976
    a channel of the scale 1e-06: 0.009976
  4c. KSG with gaussianize=True after a monotone change of channel 0 of Y. A and B are the rows of part 1.
  ksg_mi(a, b, exclusion_window=0)                                               returns 0.2357 nats
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power 3          returns 0.2357 nats
      the search gives 0 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power 9          returns 0.2438 nats
      the search gives 106 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power 21         returns 0.1710 nats
      the search gives 276 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power 41         returns 0.0382 nats
      the search gives 366 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is exp(5 times channel 0 of b)            returns 0.1883 nats
      the search gives 190 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is exp(10 times channel 0 of b)           returns 0.1025 nats
      the search gives 344 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is exp(20 times channel 0 of b)           returns -0.0060 nats
      the search gives 385 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is 1e+06                     returns 0.2276 nats
  ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is 1e+09                     returns 0.1923 nats
  ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is 1e+10                     returns -0.0152 nats
  ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is 1e+12                     returns -0.0286 nats
  nmi.mi(a, b, estimator=nmi.Estimator('ksg', exclusion_window=0))                           returns 0.3400 bits
  nmi.mi(a, y, estimator=...), channel 0 of y is channel 0 of b to the power 21              returns 0.2669 bits
      warns: Channel 0 of the signal `y` has heavy tails. In it, the standard deviation exceeds Preprocessing(warn_heavy_tail_above
      warns: The signal `y` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transform='zca'
  nmi.mi(a, y, preprocessing=nmi.Preprocessing(channel_transform='copula'), estimator=...), power 21 returns 0.3400 bits
  nmi.mi(a, y, estimator=...), channel 0 of y is channel 0 of b to the power 41              returns 0.1173 bits
      warns: Channel 0 of the signal `y` has heavy tails. In it, the standard deviation exceeds Preprocessing(warn_heavy_tail_above
      warns: The signal `y` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transform='zca'
      warns: overflow encountered in square
  nmi.mi(a, y, preprocessing=nmi.Preprocessing(channel_transform='copula'), estimator=...), power 41 returns 0.3400 bits

PART 5. Each transform on data without a channel whose mean the arithmetic rounds: what the transform returns and a digest of what it fits. The step F-81 does not change these lines.
    float64                                    Standardize()         returns ndarray float64 (600, 3) 58b82d5c45, fits bcd1b22039
    float64                                    ZCA()                 returns ndarray float64 (600, 3) 24596cbbf9, fits f5a3f21c2e
    float64                                    PCA()                 returns ndarray float64 (600, 3) d0e2f5e5cf, fits 5d3f2debe7
    float64                                    PCA(n_components=1)   returns ndarray float64 (600, 1) 849d8e3def, fits bc2e1f2bb3
    float64                                    Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits 9c5c9cf5e1
    float64                                    ARWhitening()         returns ndarray float64 (600, 3) 22888705a9, fits 792c7b9202
    float64                                    ARWhitening(order=3)  returns ndarray float64 (600, 3) cc66d67a13, fits 5732e4d260
    float32                                    Standardize()         returns ndarray float32 (600, 3) 7412a3a0c5, fits b893e5df1e
    float32                                    ZCA()                 returns ndarray float32 (600, 3) 81d358034a, fits d3f5f29eb4
    float32                                    PCA()                 returns ndarray float32 (600, 3) 88d68e626d, fits 93e92c86f1
    float32                                    PCA(n_components=1)   returns ndarray float32 (600, 1) 118b293ac0, fits a98abc0803
    float32                                    Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits f42e622054
    float32                                    ARWhitening()         returns ndarray float64 (600, 3) 02e11ecefa, fits 6943f37151
    float32                                    ARWhitening(order=3)  returns ndarray float64 (600, 3) 9b6ab02920, fits cd4549d1f1
    integers                                   Standardize()         returns ndarray float64 (600, 3) 09d10ac884, fits ab25e8d1d5
    integers                                   ZCA()                 returns ndarray float64 (600, 3) 234d20dd91, fits 9254a992a6
    integers                                   PCA()                 returns ndarray float64 (600, 3) bd9690126b, fits 73b71c6186
    integers                                   PCA(n_components=1)   returns ndarray float64 (600, 1) 07a2ff6910, fits 61a511e420
    integers                                   Copula()              returns ndarray float64 (600, 3) 9b2ff5e7eb, fits 1235aa8a79
    integers                                   ARWhitening()         returns ndarray float64 (600, 3) a3590f0c5a, fits e90b4c6cb1
    integers                                   ARWhitening(order=3)  returns ndarray float64 (600, 3) fce89c981c, fits edb1ee82a8
    bool                                       Standardize()         returns ndarray float64 (600, 3) f5cbf79b63, fits d734e91d92
    bool                                       ZCA()                 returns ndarray float64 (600, 3) 6ea3cd74f1, fits 5b52e4efd7
    bool                                       PCA()                 returns ndarray float64 (600, 3) 0f254e66fd, fits f0d984a18c
    bool                                       PCA(n_components=1)   returns ndarray float64 (600, 1) 1d79161533, fits 31b6d9a6b7
    bool                                       Copula()              returns ndarray float64 (600, 3) 78515e4983, fits 9fd0137456
    bool                                       ARWhitening()         returns ndarray float64 (600, 3) 51feeaee8d, fits b6e27bd194
    bool                                       ARWhitening(order=3)  returns ndarray float64 (600, 3) 757fec9ae2, fits acbcad45f4
    an autoregressive series                   Standardize()         returns ndarray float64 (600, 2) 7171d4c236, fits 2d4bf96746
    an autoregressive series                   ZCA()                 returns ndarray float64 (600, 2) 563a213a7b, fits 42be0ea38e
    an autoregressive series                   PCA()                 returns ndarray float64 (600, 2) 5ef096e750, fits 3d3a2f7b47
    an autoregressive series                   PCA(n_components=1)   returns ndarray float64 (600, 1) 73b6cf8ea3, fits ca24da9bc9
    an autoregressive series                   Copula()              returns ndarray float64 (600, 2) 41ffa8e656, fits 3e9a03b357
    an autoregressive series                   ARWhitening()         returns ndarray float64 (600, 2) 22c8ad22e3, fits 51f5e28ee8
    an autoregressive series                   ARWhitening(order=3)  returns ndarray float64 (600, 2) d9f75e938b, fits 5643258fbf
    an autoregressive series with rows of NaN  Standardize()         returns ndarray float64 (600, 2) 8c66255c34, fits e076011a9f
    an autoregressive series with rows of NaN  ZCA()                 LinAlgError: SVD did not converge
    an autoregressive series with rows of NaN  PCA()                 LinAlgError: SVD did not converge
    an autoregressive series with rows of NaN  PCA(n_components=1)   LinAlgError: SVD did not converge
    an autoregressive series with rows of NaN  Copula()              returns ndarray float64 (600, 2) b0a4cca696, fits a387f447c2
    an autoregressive series with rows of NaN  ARWhitening()         returns ndarray float64 (600, 2) a4c31e92cf, fits c77d5ba355
    an autoregressive series with rows of NaN  ARWhitening(order=3)  returns ndarray float64 (600, 2) bba2c5af0b, fits d3a55c98ea
    a tensor of 64 bits                        Standardize()         returns Tensor float64 (600, 3) 3f4e17622b, fits bf75e6aea6
    a tensor of 64 bits                        ZCA()                 returns Tensor float64 (600, 3) a27b401cb1, fits 22303d9bbb
    a tensor of 64 bits                        PCA()                 returns Tensor float64 (600, 3) 1d68241007, fits f268aab66d
    a tensor of 64 bits                        PCA(n_components=1)   returns Tensor float64 (600, 1) ab24f67ec0, fits d3718854f2
    a tensor of 64 bits                        Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits 9c5c9cf5e1
    a tensor of 64 bits                        ARWhitening()         returns ndarray float64 (600, 3) cfb2101cee, fits 8a01194556
    a tensor of 64 bits                        ARWhitening(order=3)  returns ndarray float64 (600, 3) 0376c1ce7b, fits e0e1e1bf33
    a tensor of 32 bits                        Standardize()         returns Tensor float32 (600, 3) 95307d9787, fits 34e46725d8
    a tensor of 32 bits                        ZCA()                 returns Tensor float32 (600, 3) de1c575003, fits fbb063a04d
    a tensor of 32 bits                        PCA()                 returns Tensor float32 (600, 3) d929978ec7, fits e46d49d575
    a tensor of 32 bits                        PCA(n_components=1)   returns Tensor float32 (600, 1) 2a798c3c81, fits 98d90a8edf
    a tensor of 32 bits                        Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits f42e622054
    a tensor of 32 bits                        ARWhitening()         returns ndarray float64 (600, 3) 203b6f4f55, fits e10dc537c7
    a tensor of 32 bits                        ARWhitening(order=3)  returns ndarray float64 (600, 3) 44b7cb8ac3, fits 2864efff6e
    no row                                     Standardize()         returns ndarray float64 (0, 3) da39a3ee5e, fits 100596d9de
    no row                                     ZCA()                 returns ndarray float64 (0, 3) da39a3ee5e, fits 03344d1f6e
    no row                                     PCA()                 returns ndarray float64 (0, 3) da39a3ee5e, fits 8eb22bd020
    no row                                     PCA(n_components=1)   returns ndarray float64 (0, 1) da39a3ee5e, fits 6b93a9f3d2
    no row                                     Copula()              ZeroDivisionError: float division by zero
    no row                                     ARWhitening()         ValueError: v cannot be empty
    no row                                     ARWhitening(order=3)  IndexError: index 0 is out of bounds for axis 0 with size 0
    one row                                    Standardize()         returns ndarray float64 (1, 3) d3399b7262, fits 473b42b7f0
    one row                                    ZCA()                 returns ndarray float64 (1, 3) d3399b7262, fits 8e5c197439
    one row                                    PCA()                 returns ndarray float64 (1, 3) d3399b7262, fits 967729fb3a
    one row                                    PCA(n_components=1)   returns ndarray float64 (1, 1) 05fe405753, fits 4649a16eab
    one row                                    Copula()              returns ndarray float64 (1, 3) d3399b7262, fits 76ef3ecc75
    one row                                    ARWhitening()         returns ndarray float64 (1, 3) d3399b7262, fits 9c4a8baa60
    one row                                    ARWhitening(order=3)  returns ndarray float64 (1, 3) d3399b7262, fits 9c4a8baa60
    two rows                                   Standardize()         returns ndarray float64 (2, 3) bf3b423cda, fits b7abdf5ae3
    two rows                                   ZCA()                 returns ndarray float64 (2, 3) 8448a8861f, fits 0960a85b23
    two rows                                   PCA()                 returns ndarray float64 (2, 3) 047f3375c0, fits 89ffa3411c
    two rows                                   PCA(n_components=1)   returns ndarray float64 (2, 1) a0447d993d, fits 06dbb28ae1
    two rows                                   Copula()              returns ndarray float64 (2, 3) de7dbbd52a, fits d8ed6e7a8a
    two rows                                   ARWhitening()         returns ndarray float64 (2, 3) 71c6298500, fits fc6aa268b3
    two rows                                   ARWhitening(order=3)  returns ndarray float64 (2, 3) a97bd0039d, fits a4bf838945
    one channel                                Standardize()         returns ndarray float64 (600, 1) 8a6f2796f9, fits 9195876b3a
    one channel                                ZCA()                 returns ndarray float64 (600, 1) 80ad05b1eb, fits 9d807d52fd
    one channel                                PCA()                 returns ndarray float64 (600, 1) 9d18af0713, fits 8cf80cbd01
    one channel                                PCA(n_components=1)   returns ndarray float64 (600, 1) 9d18af0713, fits 8cf80cbd01
    one channel                                Copula()              returns ndarray float64 (600, 1) c40c5ff922, fits 660de796e8
    one channel                                ARWhitening()         returns ndarray float64 (600, 1) 28b19a572b, fits 0f7adf9131
    one channel                                ARWhitening(order=3)  returns ndarray float64 (600, 1) c3c5578dff, fits 7d9edc4728
    collinear channels                         Standardize()         returns ndarray float64 (600, 3) 8150702291, fits e12b421d13
    collinear channels                         ZCA()                 returns ndarray float64 (600, 3) 9e74f2b970, fits 9b2f4da26e
    collinear channels                         PCA()                 returns ndarray float64 (600, 3) cdcf814b8b, fits 091e6f247d
    collinear channels                         PCA(n_components=1)   returns ndarray float64 (600, 1) 69cddc006b, fits 3d225ef61a
    collinear channels                         Copula()              returns ndarray float64 (600, 3) 7d8c862cd4, fits c038159758
    collinear channels                         ARWhitening()         returns ndarray float64 (600, 3) 5c7dc6ac40, fits d1c0e917f3
    collinear channels                         ARWhitening(order=3)  returns ndarray float64 (600, 3) 2489307a55, fits 196c41745c
    a channel of two values                    Standardize()         returns ndarray float64 (600, 2) c64ee99112, fits dc6e2fa91c
    a channel of two values                    ZCA()                 returns ndarray float64 (600, 2) 3a828285e6, fits 27a446cfe8
    a channel of two values                    PCA()                 returns ndarray float64 (600, 2) 3c5aff8d81, fits 757d8c7de1
    a channel of two values                    PCA(n_components=1)   returns ndarray float64 (600, 1) d926d00133, fits 04c25d7202
    a channel of two values                    Copula()              returns ndarray float64 (600, 2) 5d965c9d79, fits ac91ea298e
    a channel of two values                    ARWhitening()         returns ndarray float64 (600, 2) b3fc94e2e7, fits 45a64f90e0
    a channel of two values                    ARWhitening(order=3)  returns ndarray float64 (600, 2) 58af8937dc, fits f57c158538
    a channel of the scale 1e-9                Standardize()         returns ndarray float64 (600, 2) 459f35f7d6, fits a2b33c1fe9
    a channel of the scale 1e-9                ZCA()                 returns ndarray float64 (600, 2) e7532c6174, fits a41f37b76d
    a channel of the scale 1e-9                PCA()                 returns ndarray float64 (600, 2) 4badcc629c, fits 53c61c200d
    a channel of the scale 1e-9                PCA(n_components=1)   returns ndarray float64 (600, 1) 9b0985154b, fits fd799b7b3c
    a channel of the scale 1e-9                Copula()              returns ndarray float64 (600, 2) aa889129a5, fits a73e668cb3
    a channel of the scale 1e-9                ARWhitening()         returns ndarray float64 (600, 2) 5f580eb53a, fits 6b997f9e12
    a channel of the scale 1e-9                ARWhitening(order=3)  returns ndarray float64 (600, 2) 8ca6e8c426, fits 257f47b542
    an offset of 1e6                           Standardize()         returns ndarray float64 (600, 3) febc3673a7, fits f7f7812d38
    an offset of 1e6                           ZCA()                 returns ndarray float64 (600, 3) 2ee90d2cdf, fits da3357c296
    an offset of 1e6                           PCA()                 returns ndarray float64 (600, 3) 8186aea222, fits f80fdbdcb8
    an offset of 1e6                           PCA(n_components=1)   returns ndarray float64 (600, 1) a8808a2612, fits 9e4c96f752
    an offset of 1e6                           Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits 0ea8ab1117
    an offset of 1e6                           ARWhitening()         returns ndarray float64 (600, 3) fddf8b22a8, fits 49acdad6da
    an offset of 1e6                           ARWhitening(order=3)  returns ndarray float64 (600, 3) ccb2b70a12, fits 252b430aa7
    a channel of zeros                         Standardize()         returns ndarray float64 (600, 2) 99e9951529, fits 96ea40d165
    a channel of zeros                         ZCA()                 returns ndarray float64 (600, 2) 65783086d9, fits c31abbe690
    a channel of zeros                         PCA()                 returns ndarray float64 (600, 2) 6e2a64772b, fits c3ebd9c0bb
    a channel of zeros                         PCA(n_components=1)   returns ndarray float64 (600, 1) 517e08da47, fits f8ae50831d
    a channel of zeros                         Copula()              returns ndarray float64 (600, 2) 55dec7a4fa, fits d926b3b2c7
    a channel of zeros                         ARWhitening()         returns ndarray float64 (600, 2) 7d93c1b4a0, fits b9501714ee
    a channel of zeros                         ARWhitening(order=3)  returns ndarray float64 (600, 2) e579541efd, fits ad8725bf1c
    a channel of the value 5                   Standardize()         returns ndarray float64 (600, 2) 99e9951529, fits 6ba6c39e7c
    a channel of the value 5                   ZCA()                 returns ndarray float64 (600, 2) 65783086d9, fits 10dd7d5e9a
    a channel of the value 5                   PCA()                 returns ndarray float64 (600, 2) 6e2a64772b, fits fd3e2209c7
    a channel of the value 5                   PCA(n_components=1)   returns ndarray float64 (600, 1) 517e08da47, fits de609bdb62
    a channel of the value 5                   Copula()              returns ndarray float64 (600, 2) 55dec7a4fa, fits ecaa04ff64
    a channel of the value 5                   ARWhitening()         returns ndarray float64 (600, 2) 7d93c1b4a0, fits bcfe967a2d
    a channel of the value 5                   ARWhitening(order=3)  returns ndarray float64 (600, 2) e579541efd, fits b32e3612b0

TOTALS. 375 calls. 39 of them stop.

OUTPUT_AFTER (step F-81)
PART 1. A value that is NaN or infinite in a direct call of an estimator (R153)
  the rows: A, B and C are 400 rows of two channels of 64 bits. Channel 0 of B follows channel 0 of A.
  ksg_mi(a, b)                                                                   returns 0.2357 nats
  ksg_mi(a, b, gaussianize=False, exclusion_window=0)                            returns 0.2396 nats
  ksg_cmi(a, b, c)                                                               returns 0.2130 nats
  gaussian_mi(a, b)                                                              returns 0.2791 nats
  gaussian_cmi(a, b, c)                                                          returns 0.2800 nats
  one NaN in row 7 of channel 1 of x
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_mi(x, y)                                                              ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  one NaN in row 7 of channel 1 of y
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_mi(x, y)                                                              ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  one NaN in row 7 of channel 1 of z
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  one +inf in row 7 of channel 1 of x
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_mi(x, y)                                                              ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  one +inf in row 7 of channel 1 of y
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_mi(x, y)                                                              ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  one +inf in row 7 of channel 1 of z
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  one -inf in row 7 of channel 1 of x
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_mi(x, y)                                                              ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  one -inf in row 7 of channel 1 of y
  ksg_mi(x, y, gaussianize=True, exclusion_window='auto')                        ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=True, exclusion_window=0)                             ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window='auto')                       ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(x, y, gaussianize=False, exclusion_window=0)                            ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_mi(x, y)                                                              ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  one -inf in row 7 of channel 1 of z
  ksg_cmi(x, y, z, gaussianize=True, exclusion_window=0)                         ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_cmi(x, y, z, gaussianize=False, exclusion_window=0)                        ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_cmi(x, y, z)                                                          ValueError: `z` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  other rows and other forms of rows
  ksg_mi(x, b, exclusion_window=0), every value of x is NaN                      ValueError: `x` holds 800 values that are NaN or infinite, in channels [0, 1]. Remove or fill each such value before the call.
  gaussian_mi(x, b), every value of x is NaN                                     ValueError: `x` holds 800 values that are NaN or infinite, in channels [0, 1]. Remove or fill each such value before the call.
  ksg_mi(a, y, exclusion_window=0), y has 3 such values in 2 channels            ValueError: `y` holds 3 values that are NaN or infinite, in channels [0, 1]. Remove or fill each such value before the call.
  gaussian_mi(a, y), y has 3 such values in 2 channels                           ValueError: `y` holds 3 values that are NaN or infinite, in channels [0, 1]. Remove or fill each such value before the call.
  ksg_mi(tensor, tensor, exclusion_window=0), one NaN in y                       ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_mi(tensor, tensor), one NaN in y                                      ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(list, list, exclusion_window=0), one NaN in y                           ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  gaussian_mi(a, y), rows of 32 bits, one NaN in y                               ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(a, windows, exclusion_window=0), windows (400, 2, 3), one NaN in channel 1 ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
      the same call without the NaN returns -0.0417 nats
  gaussian_mi(a, windows), windows (400, 2, 3), one NaN in channel 1             ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  ksg_mi(a, y, exclusion_window=0), one value of y is 1e39 in 64 bits            returns 0.2587 nats
  gaussian_mi(a, y), one value of y is 1e39 in 64 bits                           returns 0.2740 nats
  ksg_mi(a, y, exclusion_window=0), one value of y is 1e200 in 64 bits           returns 0.2761 nats
      warns: overflow encountered in square
  gaussian_mi(a, y), one value of y is 1e200 in 64 bits                          returns nan nats
      warns: invalid value encountered in divide
      warns (2 times): invalid value encountered in slogdet
  ksg_mi(x, y, exclusion_window=0), rows of integers                             returns 0.2318 nats
      warns: KSG assumes continuous values, and 68% of X's values in column 0 tie with another row's. That share is above nmi.Estim
      warns: KSG assumes continuous values, and 68% of Y's values in column 1 tie with another row's. That share is above nmi.Estim
  gaussian_mi(x, y), rows of integers                                            returns 0.2789 nats
  the functions of the library on A and on the Y with one NaN
  nmi.mi(a, y, estimator=nmi.Estimator('ksg'))                                   ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  nmi.conditional_mi(a, b, given=y, estimator=nmi.Estimator('ksg'))              ValueError: `given` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  nmi.mi(a, b, estimator=nmi.Estimator('ksg'))                                   returns 0.3400 bits
  nmi.conditional_mi(a, b, given=c, estimator=nmi.Estimator('ksg'))              returns 0.3073 bits
  nmi.mi(a, y, estimator=nmi.Estimator('gaussian'))                              ValueError: `y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  nmi.conditional_mi(a, b, given=y, estimator=nmi.Estimator('gaussian'))         ValueError: `given` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call.
  nmi.mi(a, b, estimator=nmi.Estimator('gaussian'))                              returns 0.4027 bits
  nmi.conditional_mi(a, b, given=c, estimator=nmi.Estimator('gaussian'))         returns 0.4039 bits

PART 2. A channel of one value under the readers that judge whether a channel varies (R149)
  2a. Standardize().fit(x).transform(x): the number that divides channel 0 and the values of the channel after it
    float64 value 0.1  alone                           divides by 1         gives 0 in every row
    float64 value 0.1  beside noise of the scale 1     divides by 1         gives 0 in every row
    float64 value 0.1  beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float64 value 0.3  alone                           divides by 1         gives 0 in every row
    float64 value 0.3  beside noise of the scale 1     divides by 1         gives 0 in every row
    float64 value 0.3  beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float64 value 0.7  alone                           divides by 1         gives 0 in every row
    float64 value 0.7  beside noise of the scale 1     divides by 1         gives 0 in every row
    float64 value 0.7  beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float64 value 5    alone                           divides by 1         gives 0 in every row
    float64 value 5    beside noise of the scale 1     divides by 1         gives 0 in every row
    float64 value 5    beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float32 value 0.1  alone                           divides by 1         gives 0 in every row
    float32 value 0.1  beside noise of the scale 1     divides by 1         gives 0 in every row
    float32 value 0.1  beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float32 value 0.3  alone                           divides by 1         gives 0 in every row
    float32 value 0.3  beside noise of the scale 1     divides by 1         gives 0 in every row
    float32 value 0.3  beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float32 value 0.7  alone                           divides by 1         gives 0 in every row
    float32 value 0.7  beside noise of the scale 1     divides by 1         gives 0 in every row
    float32 value 0.7  beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float32 value 5    alone                           divides by 1         gives 0 in every row
    float32 value 5    beside noise of the scale 1     divides by 1         gives 0 in every row
    float32 value 5    beside noise of the scale 1e-9  divides by 1         gives 0 in every row
    float64 the values 0.1 and 0.1 + 1e-12 in the two halves of one channel: divides by 5e-13, gives 2 values from -1 to 1
      ZCA, ARWhitening and PCA on the signal of 64 bits: the channel after the transform. Beside noise, the line also gives the largest difference of the other channel from the transform of the noise alone.
    ZCA()         value 0.1  alone                           gives 0 in every row
    ZCA()         value 0.1  beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.6e-17 of its largest value
    ZCA()         value 0.1  beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 3.4e-16 of its largest value
    ZCA()         value 0.7  alone                           gives 0 in every row
    ZCA()         value 0.7  beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.6e-17 of its largest value
    ZCA()         value 0.7  beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 3.4e-16 of its largest value
    ZCA()         value 5    alone                           gives 0 in every row
    ZCA()         value 5    beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.6e-17 of its largest value
    ZCA()         value 5    beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 3.4e-16 of its largest value
    ARWhitening() value 0.1  alone                           gives 0 in every row
    ARWhitening() value 0.1  beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.5e-17 of its largest value
    ARWhitening() value 0.1  beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 1.3e-17 of its largest value
    ARWhitening() value 0.7  alone                           gives 0 in every row
    ARWhitening() value 0.7  beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.5e-17 of its largest value
    ARWhitening() value 0.7  beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 1.3e-17 of its largest value
    ARWhitening() value 5    alone                           gives 0 in every row
    ARWhitening() value 5    beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.5e-17 of its largest value
    ARWhitening() value 5    beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 1.3e-17 of its largest value
    PCA()         value 0.1  alone                           gives 0 in every row
    PCA()         value 0.1  beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.5e-17 of its largest value
    PCA()         value 0.1  beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 1.3e-17 of its largest value
    PCA()         value 0.7  alone                           gives 0 in every row
    PCA()         value 0.7  beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.5e-17 of its largest value
    PCA()         value 0.7  beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 1.3e-17 of its largest value
    PCA()         value 5    alone                           gives 0 in every row
    PCA()         value 5    beside noise of the scale 1     gives 0 in every row, the other channel differs by 5.5e-17 of its largest value
    PCA()         value 5    beside noise of the scale 1e-9  gives 0 in every row, the other channel differs by 1.3e-17 of its largest value
  2b. ChannelScaling(n).fit(rows): the number that divides channel 0
    centre=True  float64 value 0.1  alone                           divides by 1
    centre=True  float64 value 0.1  beside noise of the scale 1     divides by 1
    centre=True  float64 value 0.1  beside noise of the scale 1e-9  divides by 1
    centre=True  float64 value 0.7  alone                           divides by 1
    centre=True  float64 value 0.7  beside noise of the scale 1     divides by 1
    centre=True  float64 value 0.7  beside noise of the scale 1e-9  divides by 1
    centre=True  float64 value 5    alone                           divides by 1
    centre=True  float64 value 5    beside noise of the scale 1     divides by 1
    centre=True  float64 value 5    beside noise of the scale 1e-9  divides by 1
    centre=True  float32 value 0.1  alone                           divides by 1
    centre=True  float32 value 0.1  beside noise of the scale 1     divides by 1
    centre=True  float32 value 0.1  beside noise of the scale 1e-9  divides by 1
    centre=True  float32 value 0.7  alone                           divides by 1
    centre=True  float32 value 0.7  beside noise of the scale 1     divides by 1
    centre=True  float32 value 0.7  beside noise of the scale 1e-9  divides by 1
    centre=True  float32 value 5    alone                           divides by 1
    centre=True  float32 value 5    beside noise of the scale 1     divides by 1
    centre=True  float32 value 5    beside noise of the scale 1e-9  divides by 1
    centre=False float64 value 0.1  alone                           divides by 0.1
    centre=False float64 value 0.1  beside noise of the scale 1     divides by 0.1
    centre=False float64 value 0.1  beside noise of the scale 1e-9  divides by 0.1
    centre=False float64 value 0.7  alone                           divides by 0.7
    centre=False float64 value 0.7  beside noise of the scale 1     divides by 0.7
    centre=False float64 value 0.7  beside noise of the scale 1e-9  divides by 0.7
    centre=False float64 value 5    alone                           divides by 5
    centre=False float64 value 5    beside noise of the scale 1     divides by 5
    centre=False float64 value 5    beside noise of the scale 1e-9  divides by 5
    centre=False float32 value 0.1  alone                           divides by 0.1
    centre=False float32 value 0.1  beside noise of the scale 1     divides by 0.1
    centre=False float32 value 0.1  beside noise of the scale 1e-9  divides by 0.1
    centre=False float32 value 0.7  alone                           divides by 0.7
    centre=False float32 value 0.7  beside noise of the scale 1     divides by 0.7
    centre=False float32 value 0.7  beside noise of the scale 1e-9  divides by 0.7
    centre=False float32 value 5    alone                           divides by 5
    centre=False float32 value 5    beside noise of the scale 1     divides by 5
    centre=False float32 value 5    beside noise of the scale 1e-9  divides by 5
  2c. The check of the signals of a call: nmi.mi(x, noise, estimator=nmi.Estimator('gaussian'))
  float64 value 0.1 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 0.999 to 0.999, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 0.999.
  float64 value 0.1 beside noise of the scale 1      returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Mode
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.72 and y 1.
  float64 value 0.1 beside noise of the scale 1e-9   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 1.
  float64 value 0.3 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.02.
  float64 value 0.3 beside noise of the scale 1      returns 0.0001 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.04 to 1.04, centred and scaled channel by channel by its encoder
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.734 and y 1.04.
  float64 value 0.3 beside noise of the scale 1e-9   returns 0.0001 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.15 and y 1.01.
  float64 value 0.7 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 0.985 to 0.985, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.19e-07 and y 0.985.
  float64 value 0.7 beside noise of the scale 1      returns 0.0001 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.998 to 0.998, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.799 and y 0.998.
  float64 value 0.7 beside noise of the scale 1e-9   returns 0.0002 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.35 and y 1.01.
  float64 value 5 alone                              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.
  float64 value 5 beside noise of the scale 1        returns 0.0003 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its encoder
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 2.6 and y 1.01.
  float64 value 5 beside noise of the scale 1e-9     returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 2.5 and y 1.
  float32 value 0.1 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 1.
  float32 value 0.1 beside noise of the scale 1      returns 0.0011 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.975 to 0.975, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.72 and y 0.975.
  float32 value 0.1 beside noise of the scale 1e-9   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.03 to 1.03, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 1.03.
  float32 value 0.3 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.01.
  float32 value 0.3 beside noise of the scale 1      returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.993 to 0.993, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.734 and y 0.993.
  float32 value 0.3 beside noise of the scale 1e-9   returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.15 and y 1.
  float32 value 0.7 alone                            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 0.983 to 0.983, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.19e-07 and y 0.983.
  float32 value 0.7 beside noise of the scale 1      returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.991 to 0.991, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.799 and y 0.991.
  float32 value 0.7 beside noise of the scale 1e-9   returns 0.0002 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.03 to 1.03, centred and scaled channel by channel by its
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.35 and y 1.03.
  float32 value 5 alone                              returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1.01 to 1.01, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.01.
  float32 value 5 beside noise of the scale 1        returns 0.0001 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02 to 1.02, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1.03 to 1.03, centred and scaled channel by channel by its encoder
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 2.6 and y 1.03.
  float32 value 5 beside noise of the scale 1e-9     returns 0.0003 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encod
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 2.5 and y 1.
  2d. The same signal of 64 bits in other calls
  the channel alone: estimator=nmi.Estimator('ksg', exclusion_window=0)                            returns 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 0.997.
  the channel alone: preprocessing=nmi.Preprocessing(channel_transform='std'), Gaussian            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.
  the channel alone: preprocessing=nmi.Preprocessing(check_rows_at_once=300), Gaussian             returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 0.997.
  the channel alone: a network of one epoch                                                        returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 1.49e-08 and y 0.997.
  the channel alone: a network of one epoch, preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0 and y 1.
  the channel alone: a network of one epoch without the scaling of its encoder, preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1.
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0 and y 1.
  the channel alone: preprocessing=nmi.Preprocessing(channel_transform='zca'), Gaussian            returns 0.0000 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 1.
  the channel alone: window_size=2, preprocessing=nmi.Preprocessing(time_transform='ar'), Gaussian returns 0.0000 bits
      warns: Preprocessing(time_transform='ar') filters each channel by its own past, which changes what mi() measures. Only the ra
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 1 channel; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by its encoder. Model(use_input_scaling=False) turns the encoders' scaling off.
      logs: Data check: 999 windows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0 and y 0.997.
  the channel beside noise of the scale 1e-9: estimator=nmi.Estimator('ksg', exclusion_window=0)   returns 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values in column 0 tie with another row's. That share is above nmi.Esti
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by i
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 0.997.
  the channel beside noise of the scale 1e-9: preprocessing=nmi.Preprocessing(channel_transform='std'), Gaussian returns 0.0006 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.707 and y 1.
  the channel beside noise of the scale 1e-9: preprocessing=nmi.Preprocessing(check_rows_at_once=300), Gaussian returns 0.0006 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by i
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 0.997.
  the channel beside noise of the scale 1e-9: a network of one epoch                               returns 0.0003 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by i
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0.05 and y 0.997.
  the channel beside noise of the scale 1e-9: a network of one epoch, preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0003 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0.707 and y 1.
  the channel beside noise of the scale 1e-9: a network of one epoch without the scaling of its encoder, preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0003 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1 to 1; `y`: 1 channel, scale 1 to 1.
      logs: Data check: 2000 rows reach the estimator, 200 of them held out in 5 blocks of 40 rows, with a gap of 20 rows on each side of each block. Their scale is x 0.707 and y 1.
  the channel beside noise of the scale 1e-9: preprocessing=nmi.Preprocessing(channel_transform='zca'), Gaussian returns 0.0006 bits
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1 to 1, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 1 to 1, centred and scaled channel by channel by its encoder. Model(use_
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.707 and y 1.
  the channel beside noise of the scale 1e-9: window_size=2, preprocessing=nmi.Preprocessing(time_transform='ar'), Gaussian returns 0.0012 bits
      warns: Preprocessing(time_transform='ar') filters each channel by its own past, which changes what mi() measures. Only the ra
      warns: The signal `x` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform='zca'
      logs: Data check for mi(): `x`: 2 channels, scale 1.02e-09 to 1.02e-09, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by i
      logs: Data check: 999 windows reach the estimator, a nonparametric estimate holds none out. Their scale is x 7.19e-10 and y 0.997.
  a channel with the value 0.1 in its first half and 0.2 in its second, check_rows_at_once=500     returns 0.0006 bits
      logs: Data check for mi(): `x`: 1 channel, scale 0.05 to 0.05, centred and scaled channel by channel by its encoder; `y`: 1 channel, scale 0.997 to 0.997, centred and scaled channel by channel by its encode
      logs: Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 0.05 and y 0.997.
      Y follows the other channel of X: the estimate in bits for the values 0.1, 0.3, 0.7 and 5 of the channel of one value
    beside a channel of the scale 1, no transform, gaussian                              0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1, no transform, gaussian, window_size=2               1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1, no transform, ksg                                   0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1, no transform, ksg, window_size=2                    0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1, channel_transform='std', gaussian                   0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1, channel_transform='std', gaussian, window_size=2    1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1, channel_transform='std', ksg                        0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1, channel_transform='std', ksg, window_size=2         0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1, channel_transform='zca', gaussian                   0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1, channel_transform='zca', gaussian, window_size=2    1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1, channel_transform='zca', ksg                        0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1, channel_transform='zca', ksg, window_size=2         0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1, channel_transform='pca', gaussian                   0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1, channel_transform='pca', gaussian, window_size=2    1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1, channel_transform='pca', ksg                        0.489611 0.489611 0.489611 0.489611
    beside a channel of the scale 1, channel_transform='pca', ksg, window_size=2         0.902781 0.902781 0.902781 0.902781
    beside a channel of the scale 1, channel_transform='copula', gaussian                0.507150 0.507150 0.507150 0.507150
    beside a channel of the scale 1, channel_transform='copula', gaussian, window_size=2 1.016117 1.016117 1.016117 1.016117
    beside a channel of the scale 1, channel_transform='copula', ksg                     0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1, channel_transform='copula', ksg, window_size=2      0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1, time_transform='ar', gaussian                       0.502902 0.502902 0.502902 0.502902
    beside a channel of the scale 1, time_transform='ar', gaussian, window_size=2        1.008792 1.008792 1.008792 1.008792
    beside a channel of the scale 1, time_transform='ar', ksg                            0.514558 0.514558 0.514558 0.514558
    beside a channel of the scale 1, time_transform='ar', ksg, window_size=2             0.863510 0.863510 0.863510 0.863510
    beside a channel of the scale 1e-9, no transform, gaussian                           0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1e-9, no transform, gaussian, window_size=2            1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1e-9, no transform, ksg                                0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1e-9, no transform, ksg, window_size=2                 0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1e-9, channel_transform='std', gaussian                0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1e-9, channel_transform='std', gaussian, window_size=2 1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1e-9, channel_transform='std', ksg                     0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1e-9, channel_transform='std', ksg, window_size=2      0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1e-9, channel_transform='zca', gaussian                0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1e-9, channel_transform='zca', gaussian, window_size=2 1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1e-9, channel_transform='zca', ksg                     0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1e-9, channel_transform='zca', ksg, window_size=2      0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1e-9, channel_transform='pca', gaussian                0.507025 0.507025 0.507025 0.507025
    beside a channel of the scale 1e-9, channel_transform='pca', gaussian, window_size=2 1.016031 1.016031 1.016031 1.016031
    beside a channel of the scale 1e-9, channel_transform='pca', ksg                     0.489611 0.489611 0.489611 0.489611
    beside a channel of the scale 1e-9, channel_transform='pca', ksg, window_size=2      0.902781 0.902781 0.902781 0.902781
    beside a channel of the scale 1e-9, channel_transform='copula', gaussian             0.507150 0.507150 0.507150 0.507150
    beside a channel of the scale 1e-9, channel_transform='copula', gaussian, window_size=2 1.016117 1.016117 1.016117 1.016117
    beside a channel of the scale 1e-9, channel_transform='copula', ksg                  0.534290 0.534290 0.534290 0.534290
    beside a channel of the scale 1e-9, channel_transform='copula', ksg, window_size=2   0.884218 0.884218 0.884218 0.884218
    beside a channel of the scale 1e-9, time_transform='ar', gaussian                    0.502902 0.502902 0.502902 0.502902
    beside a channel of the scale 1e-9, time_transform='ar', gaussian, window_size=2     1.008792 1.008792 1.008792 1.008792
    beside a channel of the scale 1e-9, time_transform='ar', ksg                         0.514558 0.514558 0.514558 0.514558
    beside a channel of the scale 1e-9, time_transform='ar', ksg, window_size=2          0.863510 0.863510 0.863510 0.863510
  2e. Direct calls of the estimators on rows of 64 bits with a channel of the value 0.1 (X) and 0.3 (Y)
  ksg_mi([noise, 0.1], [noise, 0.3], gaussianize=True, exclusion_window=0)       returns 0.0091 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above nmi.Esti
  ksg_mi(0.1, noise, gaussianize=True, exclusion_window=0)                       returns 0.0132 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
  ksg_mi(0.1, 0.3, gaussianize=True, exclusion_window=0)                         returns -0.0119 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimator('ksg',
  ksg_mi([noise, 0.1], [noise, 0.3], gaussianize=False, exclusion_window=0)      returns 0.0018 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Y's values in column 1 tie with another row's. That share is above nmi.Esti
  ksg_mi(0.1, noise, gaussianize=False, exclusion_window=0)                      returns 0.0000 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
  ksg_mi(0.1, 0.3, gaussianize=False, exclusion_window=0)                        returns -0.0172 nats
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: KSG assumes continuous values, and 100% of Y's values tie with another row's. That share is above nmi.Estimator('ksg',
  gaussian_mi([noise, 0.1], [noise, 0.3])                                        returns 0.0002 nats
      The value of a column of one value: ksg_cmi([noise, 0.1], y, z, exclusion_window=0) with Z of one value, to seven digits, and the column of Z as the search reads it before the ranks, with the noise of the call (neural_mi.estimators.ksg.prepare)
  Z of the value 0                                                               returns 0.3429836 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimator('ksg',
      the search reads the column with 2000 different values in 2000 rows, between -3.37158459e-08 and 3.1317064e-08
  Z of the value 0.3                                                             returns 0.3429836 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimator('ksg',
      the search reads the column with 2000 different values in 2000 rows, between -3.37158459e-08 and 3.1317064e-08
  Z of the value 0.7                                                             returns 0.3429836 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimator('ksg',
      the search reads the column with 2000 different values in 2000 rows, between -3.37158459e-08 and 3.1317064e-08
  Z of the value 5                                                               returns 0.3429836 nats
      warns: KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's. That share is above nmi.Esti
      warns: KSG assumes continuous values, and 100% of Z's values tie with another row's. That share is above nmi.Estimator('ksg',
      the search reads the column with 2000 different values in 2000 rows, between -3.37158459e-08 and 3.1317064e-08

PART 3. Rows of five axes (R151). The step F-81 does not change these calls.
  the rows: X has the shape (200, 1, 2, 3, 4) and Y the shape (200, 2, 1)
  nmi.mi(x, y, model=nmi.Model(encoder='cnn'))                   RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 2, 3, 4]
  nmi.mi(x, y, model=nmi.Model(encoder='cnn2d'))                 ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (200, 1, 2, 3, 4). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder='mlp')
  nmi.mi(x, y, model=nmi.Model(encoder='deepsets'))              RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x768 and 64x64)
  nmi.mi(x, y, model=nmi.Model(encoder='gru'))                   ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
  nmi.mi(x, y, model=nmi.Model(encoder='lru'))                   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (384x4 and 1x64)
  nmi.mi(x, y, model=nmi.Model(encoder='lstm'))                  ValueError: Model(encoder='lstm') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
  nmi.mi(x, y, model=nmi.Model(encoder='mlp'))                   RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x64)
  nmi.mi(x, y, model=nmi.Model(encoder='tcn'))                   RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [64, 1, 2, 3, 4]
  nmi.mi(x, y, model=nmi.Model(encoder='transformer'))           RuntimeError: permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 5 is not equal to len(dims) = 3
  nmi.mi(y, x, model=nmi.Model(encoder_y='mlp'))                 RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x64)
  nmi.mi(x, y, model=nmi.Model(critic='concat'))                 RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (128x26 and 4x64)
  nmi.mi(x, y, model=nmi.Model(custom_encoder=Flat))             returns 0.0000 bits
  nmi.conditional_mi(x, y, given=y)                              RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x64)
  nmi.mi(x, pairwise=True)                                       ValueError: pairwise=True needs the signal `x` as an array of shape (samples, channels), as rows of shape (samples, channels, window) or as a list with one array of spike times for each neuron. It is a Tensor of shape (200, 1, 2, 3, 4).
  nmi.mi(x, y, estimator=nmi.Estimator('ksg'))                   returns 0.0000 bits
  nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))              returns 0.1834 bits
      warns: The Gaussian estimator reads 200 rows of 26 dimensions, fewer than nmi.Estimator('gaussian', warn_rows_per_dimension_b
  nmi.mi(x, y, model=nmi.Model(encoder='mlp')), X of the shape (200, 1, 2, 3) returns 0.0008 bits
  nmi.mi(x, y), X of the shape (200,)                            DataShapeError: x holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D array. The rows of one channel are the column data[:, None], and window_size=... cuts a signal of one channel into rows.

PART 4. Three faults that the step F-81 found and does not repair (R163, R166 and R164)
  4a. A signal of 64 bits far from zero. X is 1e6 plus 1e-3 times a drive. Y is the drive one sample earlier plus noise (4000 samples).
  nmi.mi(x, y, lag=1, window_size=1), 'gaussian', preprocessing=nmi.Preprocessing(channel_transform='std')         returns 0.5023 bits
  nmi.transfer_entropy(source=x, target=y, history_window=1), 'gaussian', preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform=
  nmi.mi(x, y, lag=1, window_size=1), 'gaussian', no preprocessing                                                 returns 0.0000 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
  nmi.transfer_entropy(source=x, target=y, history_window=1), 'gaussian', no preprocessing                         returns 0.0000 bits
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform=
  nmi.transfer_entropy(source=x - x.mean(), target=y, history_window=1), 'gaussian', no preprocessing              returns 0.5022 bits
  nmi.mi(x, y, lag=1, window_size=1), 'ksg', preprocessing=nmi.Preprocessing(channel_transform='std')              returns 0.4906 bits
  nmi.transfer_entropy(source=x, target=y, history_window=1), 'ksg', preprocessing=nmi.Preprocessing(channel_transform='std') returns 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform=
  nmi.mi(x, y, lag=1, window_size=1), 'ksg', no preprocessing                                                      returns 0.0241 bits
      warns: Channel 0 of the signal `x` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from ze
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
  nmi.transfer_entropy(source=x, target=y, history_window=1), 'ksg', no preprocessing                              returns 0.0000 bits
      warns: KSG assumes continuous values, and 100% of X's values tie with another row's. That share is above nmi.Estimator('ksg',
      warns: The signal `source` has constant channel(s) [0]. They carry no information and, under Preprocessing(channel_transform=
  nmi.transfer_entropy(source=x - x.mean(), target=y, history_window=1), 'ksg', no preprocessing                   returns 0.5266 bits
  4b. ZCA().fit(x).transform(x) on a channel of a small scale beside a channel of the scale 1 (4000 rows): the standard deviation of the small channel after the transform
    a channel of the scale 0.001: 0.9999
    a channel of the scale 0.0001: 0.9976
    a channel of the scale 1e-05: 0.09976
    a channel of the scale 1e-06: 0.009976
  4c. KSG with gaussianize=True after a monotone change of channel 0 of Y. A and B are the rows of part 1.
  ksg_mi(a, b, exclusion_window=0)                                               returns 0.2357 nats
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power 3          returns 0.2357 nats
      the search gives 0 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power 9          returns 0.2438 nats
      the search gives 106 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power 21         returns 0.1710 nats
      the search gives 276 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power 41         returns 0.0382 nats
      the search gives 366 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is exp(5 times channel 0 of b)            returns 0.1883 nats
      the search gives 190 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is exp(10 times channel 0 of b)           returns 0.1025 nats
      the search gives 344 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), channel 0 of y is exp(20 times channel 0 of b)           returns -0.0060 nats
      the search gives 385 of the 400 rows another rank than channel 0 of b has
  ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is 1e+06                     returns 0.2276 nats
  ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is 1e+09                     returns 0.1923 nats
  ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is 1e+10                     returns -0.0152 nats
  ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is 1e+12                     returns -0.0286 nats
  nmi.mi(a, b, estimator=nmi.Estimator('ksg', exclusion_window=0))                           returns 0.3400 bits
  nmi.mi(a, y, estimator=...), channel 0 of y is channel 0 of b to the power 21              returns 0.2669 bits
      warns: Channel 0 of the signal `y` has heavy tails. In it, the standard deviation exceeds Preprocessing(warn_heavy_tail_above
      warns: The signal `y` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transform='zca'
  nmi.mi(a, y, preprocessing=nmi.Preprocessing(channel_transform='copula'), estimator=...), power 21 returns 0.3400 bits
  nmi.mi(a, y, estimator=...), channel 0 of y is channel 0 of b to the power 41              returns 0.1173 bits
      warns: Channel 0 of the signal `y` has heavy tails. In it, the standard deviation exceeds Preprocessing(warn_heavy_tail_above
      warns: The signal `y` has constant channel(s) [1]. They carry no information and, under Preprocessing(channel_transform='zca'
      warns: overflow encountered in square
  nmi.mi(a, y, preprocessing=nmi.Preprocessing(channel_transform='copula'), estimator=...), power 41 returns 0.3400 bits

PART 5. Each transform on data without a channel whose mean the arithmetic rounds: what the transform returns and a digest of what it fits. The step F-81 does not change these lines.
    float64                                    Standardize()         returns ndarray float64 (600, 3) 58b82d5c45, fits bcd1b22039
    float64                                    ZCA()                 returns ndarray float64 (600, 3) 24596cbbf9, fits f5a3f21c2e
    float64                                    PCA()                 returns ndarray float64 (600, 3) d0e2f5e5cf, fits 5d3f2debe7
    float64                                    PCA(n_components=1)   returns ndarray float64 (600, 1) 849d8e3def, fits bc2e1f2bb3
    float64                                    Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits 9c5c9cf5e1
    float64                                    ARWhitening()         returns ndarray float64 (600, 3) 22888705a9, fits 792c7b9202
    float64                                    ARWhitening(order=3)  returns ndarray float64 (600, 3) cc66d67a13, fits 5732e4d260
    float32                                    Standardize()         returns ndarray float32 (600, 3) 7412a3a0c5, fits b893e5df1e
    float32                                    ZCA()                 returns ndarray float32 (600, 3) 81d358034a, fits d3f5f29eb4
    float32                                    PCA()                 returns ndarray float32 (600, 3) 88d68e626d, fits 93e92c86f1
    float32                                    PCA(n_components=1)   returns ndarray float32 (600, 1) 118b293ac0, fits a98abc0803
    float32                                    Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits f42e622054
    float32                                    ARWhitening()         returns ndarray float64 (600, 3) 02e11ecefa, fits 6943f37151
    float32                                    ARWhitening(order=3)  returns ndarray float64 (600, 3) 9b6ab02920, fits cd4549d1f1
    integers                                   Standardize()         returns ndarray float64 (600, 3) 09d10ac884, fits ab25e8d1d5
    integers                                   ZCA()                 returns ndarray float64 (600, 3) 234d20dd91, fits 9254a992a6
    integers                                   PCA()                 returns ndarray float64 (600, 3) bd9690126b, fits 73b71c6186
    integers                                   PCA(n_components=1)   returns ndarray float64 (600, 1) 07a2ff6910, fits 61a511e420
    integers                                   Copula()              returns ndarray float64 (600, 3) 9b2ff5e7eb, fits 1235aa8a79
    integers                                   ARWhitening()         returns ndarray float64 (600, 3) a3590f0c5a, fits e90b4c6cb1
    integers                                   ARWhitening(order=3)  returns ndarray float64 (600, 3) fce89c981c, fits edb1ee82a8
    bool                                       Standardize()         returns ndarray float64 (600, 3) f5cbf79b63, fits d734e91d92
    bool                                       ZCA()                 returns ndarray float64 (600, 3) 6ea3cd74f1, fits 5b52e4efd7
    bool                                       PCA()                 returns ndarray float64 (600, 3) 0f254e66fd, fits f0d984a18c
    bool                                       PCA(n_components=1)   returns ndarray float64 (600, 1) 1d79161533, fits 31b6d9a6b7
    bool                                       Copula()              returns ndarray float64 (600, 3) 78515e4983, fits 9fd0137456
    bool                                       ARWhitening()         returns ndarray float64 (600, 3) 51feeaee8d, fits b6e27bd194
    bool                                       ARWhitening(order=3)  returns ndarray float64 (600, 3) 757fec9ae2, fits acbcad45f4
    an autoregressive series                   Standardize()         returns ndarray float64 (600, 2) 7171d4c236, fits 2d4bf96746
    an autoregressive series                   ZCA()                 returns ndarray float64 (600, 2) 563a213a7b, fits 42be0ea38e
    an autoregressive series                   PCA()                 returns ndarray float64 (600, 2) 5ef096e750, fits 3d3a2f7b47
    an autoregressive series                   PCA(n_components=1)   returns ndarray float64 (600, 1) 73b6cf8ea3, fits ca24da9bc9
    an autoregressive series                   Copula()              returns ndarray float64 (600, 2) 41ffa8e656, fits 3e9a03b357
    an autoregressive series                   ARWhitening()         returns ndarray float64 (600, 2) 22c8ad22e3, fits 51f5e28ee8
    an autoregressive series                   ARWhitening(order=3)  returns ndarray float64 (600, 2) d9f75e938b, fits 5643258fbf
    an autoregressive series with rows of NaN  Standardize()         returns ndarray float64 (600, 2) 8c66255c34, fits e076011a9f
    an autoregressive series with rows of NaN  ZCA()                 LinAlgError: SVD did not converge
    an autoregressive series with rows of NaN  PCA()                 LinAlgError: SVD did not converge
    an autoregressive series with rows of NaN  PCA(n_components=1)   LinAlgError: SVD did not converge
    an autoregressive series with rows of NaN  Copula()              returns ndarray float64 (600, 2) b0a4cca696, fits a387f447c2
    an autoregressive series with rows of NaN  ARWhitening()         returns ndarray float64 (600, 2) a4c31e92cf, fits c77d5ba355
    an autoregressive series with rows of NaN  ARWhitening(order=3)  returns ndarray float64 (600, 2) bba2c5af0b, fits d3a55c98ea
    a tensor of 64 bits                        Standardize()         returns Tensor float64 (600, 3) 3f4e17622b, fits bf75e6aea6
    a tensor of 64 bits                        ZCA()                 returns Tensor float64 (600, 3) a27b401cb1, fits 22303d9bbb
    a tensor of 64 bits                        PCA()                 returns Tensor float64 (600, 3) 1d68241007, fits f268aab66d
    a tensor of 64 bits                        PCA(n_components=1)   returns Tensor float64 (600, 1) ab24f67ec0, fits d3718854f2
    a tensor of 64 bits                        Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits 9c5c9cf5e1
    a tensor of 64 bits                        ARWhitening()         returns ndarray float64 (600, 3) cfb2101cee, fits 8a01194556
    a tensor of 64 bits                        ARWhitening(order=3)  returns ndarray float64 (600, 3) 0376c1ce7b, fits e0e1e1bf33
    a tensor of 32 bits                        Standardize()         returns Tensor float32 (600, 3) 95307d9787, fits 34e46725d8
    a tensor of 32 bits                        ZCA()                 returns Tensor float32 (600, 3) de1c575003, fits fbb063a04d
    a tensor of 32 bits                        PCA()                 returns Tensor float32 (600, 3) d929978ec7, fits e46d49d575
    a tensor of 32 bits                        PCA(n_components=1)   returns Tensor float32 (600, 1) 2a798c3c81, fits 98d90a8edf
    a tensor of 32 bits                        Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits f42e622054
    a tensor of 32 bits                        ARWhitening()         returns ndarray float64 (600, 3) 203b6f4f55, fits e10dc537c7
    a tensor of 32 bits                        ARWhitening(order=3)  returns ndarray float64 (600, 3) 44b7cb8ac3, fits 2864efff6e
    no row                                     Standardize()         returns ndarray float64 (0, 3) da39a3ee5e, fits 100596d9de
    no row                                     ZCA()                 returns ndarray float64 (0, 3) da39a3ee5e, fits 03344d1f6e
    no row                                     PCA()                 returns ndarray float64 (0, 3) da39a3ee5e, fits 8eb22bd020
    no row                                     PCA(n_components=1)   returns ndarray float64 (0, 1) da39a3ee5e, fits 6b93a9f3d2
    no row                                     Copula()              ZeroDivisionError: float division by zero
    no row                                     ARWhitening()         ValueError: v cannot be empty
    no row                                     ARWhitening(order=3)  IndexError: index 0 is out of bounds for axis 0 with size 0
    one row                                    Standardize()         returns ndarray float64 (1, 3) d3399b7262, fits 473b42b7f0
    one row                                    ZCA()                 returns ndarray float64 (1, 3) d3399b7262, fits 8e5c197439
    one row                                    PCA()                 returns ndarray float64 (1, 3) d3399b7262, fits 967729fb3a
    one row                                    PCA(n_components=1)   returns ndarray float64 (1, 1) 05fe405753, fits 4649a16eab
    one row                                    Copula()              returns ndarray float64 (1, 3) d3399b7262, fits 76ef3ecc75
    one row                                    ARWhitening()         returns ndarray float64 (1, 3) d3399b7262, fits 9c4a8baa60
    one row                                    ARWhitening(order=3)  returns ndarray float64 (1, 3) d3399b7262, fits 9c4a8baa60
    two rows                                   Standardize()         returns ndarray float64 (2, 3) bf3b423cda, fits b7abdf5ae3
    two rows                                   ZCA()                 returns ndarray float64 (2, 3) 8448a8861f, fits 0960a85b23
    two rows                                   PCA()                 returns ndarray float64 (2, 3) 047f3375c0, fits 89ffa3411c
    two rows                                   PCA(n_components=1)   returns ndarray float64 (2, 1) a0447d993d, fits 06dbb28ae1
    two rows                                   Copula()              returns ndarray float64 (2, 3) de7dbbd52a, fits d8ed6e7a8a
    two rows                                   ARWhitening()         returns ndarray float64 (2, 3) 71c6298500, fits fc6aa268b3
    two rows                                   ARWhitening(order=3)  returns ndarray float64 (2, 3) a97bd0039d, fits a4bf838945
    one channel                                Standardize()         returns ndarray float64 (600, 1) 8a6f2796f9, fits 9195876b3a
    one channel                                ZCA()                 returns ndarray float64 (600, 1) 80ad05b1eb, fits 9d807d52fd
    one channel                                PCA()                 returns ndarray float64 (600, 1) 9d18af0713, fits 8cf80cbd01
    one channel                                PCA(n_components=1)   returns ndarray float64 (600, 1) 9d18af0713, fits 8cf80cbd01
    one channel                                Copula()              returns ndarray float64 (600, 1) c40c5ff922, fits 660de796e8
    one channel                                ARWhitening()         returns ndarray float64 (600, 1) 28b19a572b, fits 0f7adf9131
    one channel                                ARWhitening(order=3)  returns ndarray float64 (600, 1) c3c5578dff, fits 7d9edc4728
    collinear channels                         Standardize()         returns ndarray float64 (600, 3) 8150702291, fits e12b421d13
    collinear channels                         ZCA()                 returns ndarray float64 (600, 3) 9e74f2b970, fits 9b2f4da26e
    collinear channels                         PCA()                 returns ndarray float64 (600, 3) cdcf814b8b, fits 091e6f247d
    collinear channels                         PCA(n_components=1)   returns ndarray float64 (600, 1) 69cddc006b, fits 3d225ef61a
    collinear channels                         Copula()              returns ndarray float64 (600, 3) 7d8c862cd4, fits c038159758
    collinear channels                         ARWhitening()         returns ndarray float64 (600, 3) 5c7dc6ac40, fits d1c0e917f3
    collinear channels                         ARWhitening(order=3)  returns ndarray float64 (600, 3) 2489307a55, fits 196c41745c
    a channel of two values                    Standardize()         returns ndarray float64 (600, 2) c64ee99112, fits dc6e2fa91c
    a channel of two values                    ZCA()                 returns ndarray float64 (600, 2) 3a828285e6, fits 27a446cfe8
    a channel of two values                    PCA()                 returns ndarray float64 (600, 2) 3c5aff8d81, fits 757d8c7de1
    a channel of two values                    PCA(n_components=1)   returns ndarray float64 (600, 1) d926d00133, fits 04c25d7202
    a channel of two values                    Copula()              returns ndarray float64 (600, 2) 5d965c9d79, fits ac91ea298e
    a channel of two values                    ARWhitening()         returns ndarray float64 (600, 2) b3fc94e2e7, fits 45a64f90e0
    a channel of two values                    ARWhitening(order=3)  returns ndarray float64 (600, 2) 58af8937dc, fits f57c158538
    a channel of the scale 1e-9                Standardize()         returns ndarray float64 (600, 2) 459f35f7d6, fits a2b33c1fe9
    a channel of the scale 1e-9                ZCA()                 returns ndarray float64 (600, 2) e7532c6174, fits a41f37b76d
    a channel of the scale 1e-9                PCA()                 returns ndarray float64 (600, 2) 4badcc629c, fits 53c61c200d
    a channel of the scale 1e-9                PCA(n_components=1)   returns ndarray float64 (600, 1) 9b0985154b, fits fd799b7b3c
    a channel of the scale 1e-9                Copula()              returns ndarray float64 (600, 2) aa889129a5, fits a73e668cb3
    a channel of the scale 1e-9                ARWhitening()         returns ndarray float64 (600, 2) 5f580eb53a, fits 6b997f9e12
    a channel of the scale 1e-9                ARWhitening(order=3)  returns ndarray float64 (600, 2) 8ca6e8c426, fits 257f47b542
    an offset of 1e6                           Standardize()         returns ndarray float64 (600, 3) febc3673a7, fits f7f7812d38
    an offset of 1e6                           ZCA()                 returns ndarray float64 (600, 3) 2ee90d2cdf, fits da3357c296
    an offset of 1e6                           PCA()                 returns ndarray float64 (600, 3) 8186aea222, fits f80fdbdcb8
    an offset of 1e6                           PCA(n_components=1)   returns ndarray float64 (600, 1) a8808a2612, fits 9e4c96f752
    an offset of 1e6                           Copula()              returns ndarray float64 (600, 3) 4998cfb2c7, fits 0ea8ab1117
    an offset of 1e6                           ARWhitening()         returns ndarray float64 (600, 3) fddf8b22a8, fits 49acdad6da
    an offset of 1e6                           ARWhitening(order=3)  returns ndarray float64 (600, 3) ccb2b70a12, fits 252b430aa7
    a channel of zeros                         Standardize()         returns ndarray float64 (600, 2) 99e9951529, fits 96ea40d165
    a channel of zeros                         ZCA()                 returns ndarray float64 (600, 2) 65783086d9, fits c31abbe690
    a channel of zeros                         PCA()                 returns ndarray float64 (600, 2) 6e2a64772b, fits c3ebd9c0bb
    a channel of zeros                         PCA(n_components=1)   returns ndarray float64 (600, 1) 517e08da47, fits f8ae50831d
    a channel of zeros                         Copula()              returns ndarray float64 (600, 2) 55dec7a4fa, fits d926b3b2c7
    a channel of zeros                         ARWhitening()         returns ndarray float64 (600, 2) 7d93c1b4a0, fits b9501714ee
    a channel of zeros                         ARWhitening(order=3)  returns ndarray float64 (600, 2) e579541efd, fits ad8725bf1c
    a channel of the value 5                   Standardize()         returns ndarray float64 (600, 2) 99e9951529, fits 6ba6c39e7c
    a channel of the value 5                   ZCA()                 returns ndarray float64 (600, 2) 65783086d9, fits 10dd7d5e9a
    a channel of the value 5                   PCA()                 returns ndarray float64 (600, 2) 6e2a64772b, fits fd3e2209c7
    a channel of the value 5                   PCA(n_components=1)   returns ndarray float64 (600, 1) 517e08da47, fits de609bdb62
    a channel of the value 5                   Copula()              returns ndarray float64 (600, 2) 55dec7a4fa, fits ecaa04ff64
    a channel of the value 5                   ARWhitening()         returns ndarray float64 (600, 2) 7d93c1b4a0, fits bcfe967a2d
    a channel of the value 5                   ARWhitening(order=3)  returns ndarray float64 (600, 2) e579541efd, fits b32e3612b0

TOTALS. 375 calls. 85 of them stop.
"""
import builtins
import hashlib
import logging
import re
import warnings

import numpy as np
import torch
from scipy.signal import lfilter
from scipy.stats import rankdata

import neural_mi as nmi
from neural_mi.estimators import gaussian_cmi, gaussian_mi, ksg_cmi, ksg_mi
from neural_mi.estimators.ksg import _NOISE_SEED, prepare
from neural_mi.models.embeddings import ENCODERS, ChannelScaling
from neural_mi.transforms import PCA, ZCA, ARWhitening, Copula, Standardize

QUICK = nmi.Training(max_epochs=1, batch_size=64)
SMALL = nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1)
# The warnings that every short run of one epoch gives. They say nothing about the entries of this script.
EVERY_RUN = ('does not rise', 'best epoch', 'windows reach', 'rows reach', 'may let a training row',
             'Every held-out MI', 'is negative', 'exceeds the', 'No held-out MI')
TOTALS = {'calls': 0, 'stops': 0}


def print(line: str = '') -> None:  # noqa: A001
    """Print a line without the spaces that a cut text leaves at its end."""
    builtins.print(line.rstrip())


def run(label, call, value=lambda v: f"{v:.4f} nats", width=78, logs=None):
    """Print what ``call`` returns or the error that stops it, with its warnings. ``logs`` is a text that selects the
    lines of the log to print."""
    logger, lines = logging.getLogger('neural_mi'), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(' '.join(record.getMessage().split()))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO if logs else logging.ERROR)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                outcome = "returns " + value(call())
            except Exception as error:  # the probe prints every outcome
                outcome = f"{type(error).__name__}: {' '.join(str(error).split())[:260]}"
                TOTALS['stops'] += 1
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    TOTALS['calls'] += 1
    print(f"  {label:{width}s} {outcome}")
    counts = {}
    for w in caught:
        text = re.sub(r"\(-?\d+\.\d+ bits\)", "(... bits)", ' '.join(str(w.message).split()))[:118]
        if not any(part in text for part in EVERY_RUN):
            counts[text] = counts.get(text, 0) + 1
    for text, count in sorted(counts.items()):
        print(f"      warns{'' if count == 1 else f' ({count} times)'}: {text}")
    for text in lines:
        if logs and logs in text:
            print(f"      logs: {text[:200]}")


def bits(result) -> str:
    """The estimate of each row of a result, in bits."""
    return ' '.join(f"{v:.4f}" for v in result.dataframe['estimate_mean']) + " bits"


def part_1() -> None:
    print("PART 1. A value that is NaN or infinite in a direct call of an estimator (R153)")
    rng = np.random.default_rng(153)
    a, b, c = (rng.standard_normal((400, 2)) for _ in range(3))
    b[:, 0] += a[:, 0]
    print("  the rows: A, B and C are 400 rows of two channels of 64 bits. Channel 0 of B follows channel 0 of A.")
    run("ksg_mi(a, b)", lambda: ksg_mi(a, b))
    run("ksg_mi(a, b, gaussianize=False, exclusion_window=0)",
        lambda: ksg_mi(a, b, gaussianize=False, exclusion_window=0))
    run("ksg_cmi(a, b, c)", lambda: ksg_cmi(a, b, c))
    run("gaussian_mi(a, b)", lambda: gaussian_mi(a, b))
    run("gaussian_cmi(a, b, c)", lambda: gaussian_cmi(a, b, c))
    for what, bad in (('NaN', np.nan), ('+inf', np.inf), ('-inf', -np.inf)):
        for place in ('x', 'y', 'z'):
            rows = {'x': a.copy(), 'y': b.copy(), 'z': c.copy()}
            rows[place][7, 1] = bad
            x, y, z = rows['x'], rows['y'], rows['z']
            print(f"  one {what} in row 7 of channel 1 of {place}")
            if place != 'z':
                for gaussianize in (True, False):
                    for window in ('auto', 0):
                        run(f"ksg_mi(x, y, gaussianize={gaussianize}, exclusion_window={window!r})",
                            lambda: ksg_mi(x, y, gaussianize=gaussianize, exclusion_window=window))
                run("gaussian_mi(x, y)", lambda: gaussian_mi(x, y))
            for gaussianize in (True, False):
                run(f"ksg_cmi(x, y, z, gaussianize={gaussianize}, exclusion_window=0)",
                    lambda: ksg_cmi(x, y, z, gaussianize=gaussianize, exclusion_window=0))
            run("gaussian_cmi(x, y, z)", lambda: gaussian_cmi(x, y, z))
    print("  other rows and other forms of rows")
    y = b.copy()
    y[7, 1] = np.nan
    every = np.full_like(a, np.nan)
    run("ksg_mi(x, b, exclusion_window=0), every value of x is NaN", lambda: ksg_mi(every, b, exclusion_window=0))
    run("gaussian_mi(x, b), every value of x is NaN", lambda: gaussian_mi(every, b))
    three = b.copy()
    three[[7, 8, 300], [0, 1, 1]] = np.nan, np.inf, np.nan
    run("ksg_mi(a, y, exclusion_window=0), y has 3 such values in 2 channels",
        lambda: ksg_mi(a, three, exclusion_window=0))
    run("gaussian_mi(a, y), y has 3 such values in 2 channels", lambda: gaussian_mi(a, three))
    run("ksg_mi(tensor, tensor, exclusion_window=0), one NaN in y",
        lambda: ksg_mi(torch.tensor(a), torch.tensor(y), exclusion_window=0))
    run("gaussian_mi(tensor, tensor), one NaN in y", lambda: gaussian_mi(torch.tensor(a), torch.tensor(y)))
    run("ksg_mi(list, list, exclusion_window=0), one NaN in y",
        lambda: ksg_mi(a.tolist(), y.tolist(), exclusion_window=0))
    run("gaussian_mi(a, y), rows of 32 bits, one NaN in y",
        lambda: gaussian_mi(a.astype(np.float32), y.astype(np.float32)))
    windows = rng.standard_normal((400, 2, 3))
    clean = ksg_mi(a, windows, exclusion_window=0)
    windows[100, 1, 2] = np.nan
    run("ksg_mi(a, windows, exclusion_window=0), windows (400, 2, 3), one NaN in channel 1",
        lambda: ksg_mi(a, windows, exclusion_window=0))
    print(f"      the same call without the NaN returns {clean:.4f} nats")
    run("gaussian_mi(a, windows), windows (400, 2, 3), one NaN in channel 1", lambda: gaussian_mi(a, windows))
    large = b.copy()
    large[7, 1] = 1e39
    run("ksg_mi(a, y, exclusion_window=0), one value of y is 1e39 in 64 bits",
        lambda: ksg_mi(a, large, exclusion_window=0))
    run("gaussian_mi(a, y), one value of y is 1e39 in 64 bits", lambda: gaussian_mi(a, large))
    large[7, 1] = 1e200
    run("ksg_mi(a, y, exclusion_window=0), one value of y is 1e200 in 64 bits",
        lambda: ksg_mi(a, large, exclusion_window=0))
    run("gaussian_mi(a, y), one value of y is 1e200 in 64 bits", lambda: gaussian_mi(a, large))
    whole_a, whole_b = (a * 100).astype(int), (b * 100).astype(int)
    run("ksg_mi(x, y, exclusion_window=0), rows of integers", lambda: ksg_mi(whole_a, whole_b, exclusion_window=0))
    run("gaussian_mi(x, y), rows of integers", lambda: gaussian_mi(whole_a, whole_b))
    print("  the functions of the library on A and on the Y with one NaN")
    for name in ('ksg', 'gaussian'):
        run(f"nmi.mi(a, y, estimator=nmi.Estimator('{name}'))",
            lambda: nmi.mi(a, y, estimator=nmi.Estimator(name), seed=1, show_progress=False), bits)
        run(f"nmi.conditional_mi(a, b, given=y, estimator=nmi.Estimator('{name}'))",
            lambda: nmi.conditional_mi(a, b, given=y, estimator=nmi.Estimator(name), seed=1, show_progress=False), bits)
        run(f"nmi.mi(a, b, estimator=nmi.Estimator('{name}'))",
            lambda: nmi.mi(a, b, estimator=nmi.Estimator(name), seed=1, show_progress=False), bits)
        run(f"nmi.conditional_mi(a, b, given=c, estimator=nmi.Estimator('{name}'))",
            lambda: nmi.conditional_mi(a, b, given=c, estimator=nmi.Estimator(name), seed=1, show_progress=False), bits)
    print()


def _signal(value, beside, dtype, rng, n=2000):
    """A signal with one channel of ``value`` in every row. ``beside`` is the scale of a second channel of noise, None
    for a signal of the one channel."""
    columns = [np.full((n, 1), value)] + ([] if beside is None else [beside * rng.standard_normal((n, 1))])
    return np.hstack(columns).astype(dtype)


def _seen(values) -> str:
    """The values of a channel after a transform: the one value of a channel of one value, or the number of its values
    with the smallest and the largest."""
    unique = np.unique(values)
    if len(unique) == 1:
        return f"{unique[0]:.3g} in every row"
    return f"{len(unique)} values from {unique[0]:.3g} to {unique[-1]:.3g}"


def part_2() -> None:
    print("PART 2. A channel of one value under the readers that judge whether a channel varies (R149)")
    places = ((None, 'alone'), (1.0, 'beside noise of the scale 1'), (1e-9, 'beside noise of the scale 1e-9'))
    print("  2a. Standardize().fit(x).transform(x): the number that divides channel 0 and the values of the channel "
          "after it")
    for dtype in (np.float64, np.float32):
        for value in (0.1, 0.3, 0.7, 5.0):
            for beside, where in places:
                x = _signal(value, beside, dtype, np.random.default_rng(149))
                fitted = Standardize().fit(x)
                builtins.print(f"    {dtype.__name__} value {value:<4g} {where:31s} divides by "
                               f"{fitted.scale_[0]:<9.3g} gives {_seen(fitted.transform(x)[:, 0])}")
    two = np.where(np.arange(2000)[:, None] < 1000, 0.1, 0.1 + 1e-12)
    fitted = Standardize().fit(two)
    print(f"    float64 the values 0.1 and 0.1 + 1e-12 in the two halves of one channel: divides by "
          f"{fitted.scale_[0]:.3g}, gives {_seen(fitted.transform(two)[:, 0])}")
    print("      ZCA, ARWhitening and PCA on the signal of 64 bits: the channel after the transform. Beside noise, the "
          "line also gives the largest difference of the other channel from the transform of the noise alone.")
    for make, name in ((ZCA, 'ZCA()'), (ARWhitening, 'ARWhitening()'), (PCA, 'PCA()')):
        for value in (0.1, 0.7, 5.0):
            for beside, where in places:
                x = _signal(value, beside, np.float64, np.random.default_rng(149))
                out = make().fit(x).transform(x)
                # PCA orders its components by their variance, so the channel of one value is the last of them.
                channel, other = (out[:, -1], out[:, 0]) if name == 'PCA()' else (out[:, 0], out[:, -1])
                line = f"    {name:13s} value {value:<4g} {where:31s} gives {_seen(channel)}"
                if beside is not None:
                    alone = make().fit(x[:, 1:]).transform(x[:, 1:])[:, 0]
                    # The sign of a component of PCA is free, so the sizes are compared.
                    gap = np.abs(np.abs(other) - np.abs(alone)).max() / np.abs(alone).max()
                    line += f", the other channel differs by {gap:.1e} of its largest value"
                print(line)
    print("  2b. ChannelScaling(n).fit(rows): the number that divides channel 0")
    for centre in (True, False):
        for dtype in (np.float64, np.float32):
            for value in (0.1, 0.7, 5.0):
                for beside, where in places:
                    x = torch.as_tensor(_signal(value, beside, dtype, np.random.default_rng(149)))[:, :, None]
                    scaling = ChannelScaling(x.shape[1], centre=centre)
                    scaling.fit(x)
                    builtins.print(f"    centre={centre!s:5s} {dtype.__name__} value {value:<4g} {where:31s} "
                                   f"divides by {scaling.scale[0].item():.3g}")
    print("  2c. The check of the signals of a call: nmi.mi(x, noise, estimator=nmi.Estimator('gaussian'))")
    rng = np.random.default_rng(1490)
    for dtype in (np.float64, np.float32):
        for value in (0.1, 0.3, 0.7, 5.0):
            for beside, where in places:
                x = _signal(value, beside, dtype, np.random.default_rng(149))
                noise = rng.standard_normal((2000, 1)).astype(dtype)
                run(f"{dtype.__name__} value {value:g} {where}",
                    lambda: nmi.mi(x, noise, estimator=nmi.Estimator('gaussian'), seed=1, show_progress=False), bits,
                    width=50, logs='Data check')
    print("  2d. The same signal of 64 bits in other calls")
    x = _signal(0.1, None, np.float64, np.random.default_rng(149))
    both = _signal(0.1, 1e-9, np.float64, np.random.default_rng(149))
    noise = np.random.default_rng(1491).standard_normal((2000, 1))
    calls = (
        ("estimator=nmi.Estimator('ksg', exclusion_window=0)",
         dict(estimator=nmi.Estimator('ksg', exclusion_window=0))),
        ("preprocessing=nmi.Preprocessing(channel_transform='std'), Gaussian",
         dict(estimator=nmi.Estimator('gaussian'), preprocessing=nmi.Preprocessing(channel_transform='std'))),
        ("preprocessing=nmi.Preprocessing(check_rows_at_once=300), Gaussian",
         dict(estimator=nmi.Estimator('gaussian'), preprocessing=nmi.Preprocessing(check_rows_at_once=300))),
        ("a network of one epoch", dict(model=SMALL, training=QUICK)),
        ("a network of one epoch, preprocessing=nmi.Preprocessing(channel_transform='std')",
         dict(model=SMALL, training=QUICK, preprocessing=nmi.Preprocessing(channel_transform='std'))),
        ("a network of one epoch without the scaling of its encoder, preprocessing=nmi.Preprocessing("
         "channel_transform='std')",
         dict(model=nmi.Model(hidden_dim=8, embedding_dim=4, n_layers=1, use_input_scaling=False), training=QUICK,
              preprocessing=nmi.Preprocessing(channel_transform='std'))),
        ("preprocessing=nmi.Preprocessing(channel_transform='zca'), Gaussian",
         dict(estimator=nmi.Estimator('gaussian'), preprocessing=nmi.Preprocessing(channel_transform='zca'))),
        ("window_size=2, preprocessing=nmi.Preprocessing(time_transform='ar'), Gaussian",
         dict(estimator=nmi.Estimator('gaussian'), window_size=2,
              preprocessing=nmi.Preprocessing(time_transform='ar'))),
    )
    for name, signal in (('the channel alone', x), ('the channel beside noise of the scale 1e-9', both)):
        for label, kwargs in calls:
            run(f"{name}: {label}", lambda: nmi.mi(signal, noise, seed=1, show_progress=False, **kwargs), bits,
                width=96, logs='Data check')
    steps = np.where(np.arange(2000)[:, None] < 1000, 0.1, 0.2)
    run("a channel with the value 0.1 in its first half and 0.2 in its second, check_rows_at_once=500",
        lambda: nmi.mi(steps, noise, estimator=nmi.Estimator('gaussian'), seed=1, show_progress=False,
                       preprocessing=nmi.Preprocessing(check_rows_at_once=500)), bits, width=96, logs='Data check')
    print("      Y follows the other channel of X: the estimate in bits for the values 0.1, 0.3, 0.7 and 5 of the "
          "channel of one value")
    drive = np.random.default_rng(1493).standard_normal((2000, 1))
    transforms = (("no transform", None), ("channel_transform='std'", nmi.Preprocessing(channel_transform='std')),
                  ("channel_transform='zca'", nmi.Preprocessing(channel_transform='zca')),
                  ("channel_transform='pca'", nmi.Preprocessing(channel_transform='pca')),
                  ("channel_transform='copula'", nmi.Preprocessing(channel_transform='copula')),
                  ("time_transform='ar'", nmi.Preprocessing(time_transform='ar')))
    for place, scale in (('beside a channel of the scale 1', 1.0), ('beside a channel of the scale 1e-9', 1e-9)):
        for label, preprocessing in transforms:
            for estimator in (nmi.Estimator('gaussian'), nmi.Estimator('ksg', exclusion_window=0)):
                for window in ({}, {'window_size': 2}):
                    estimates = []
                    for value in (0.1, 0.3, 0.7, 5.0):
                        signal = np.hstack([np.full((2000, 1), value), scale * drive])
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            result = nmi.mi(signal, drive + noise, seed=1, show_progress=False, verbose=False,
                                            preprocessing=preprocessing, estimator=estimator, **window)
                        estimates.append(float(result.dataframe['estimate_mean'].iloc[0]))
                        TOTALS['calls'] += 1
                    name = f"{place}, {label}, {estimator.name}{', window_size=2' if window else ''}"
                    print(f"    {name:84s} " + ' '.join(f"{e:.6f}" for e in estimates))
    print("  2e. Direct calls of the estimators on rows of 64 bits with a channel of the value 0.1 (X) and 0.3 (Y)")
    rng = np.random.default_rng(1492)
    n1, n2 = rng.standard_normal((2000, 1)), rng.standard_normal((2000, 1))
    cx, cy = np.full((2000, 1), 0.1), np.full((2000, 1), 0.3)
    for gaussianize in (True, False):
        run(f"ksg_mi([noise, 0.1], [noise, 0.3], gaussianize={gaussianize}, exclusion_window=0)",
            lambda: ksg_mi(np.hstack([n1, cx]), np.hstack([n2, cy]), gaussianize=gaussianize, exclusion_window=0))
        run(f"ksg_mi(0.1, noise, gaussianize={gaussianize}, exclusion_window=0)",
            lambda: ksg_mi(cx, n2, gaussianize=gaussianize, exclusion_window=0))
        run(f"ksg_mi(0.1, 0.3, gaussianize={gaussianize}, exclusion_window=0)",
            lambda: ksg_mi(cx, cy, gaussianize=gaussianize, exclusion_window=0))
    run("gaussian_mi([noise, 0.1], [noise, 0.3])", lambda: gaussian_mi(np.hstack([n1, cx]), np.hstack([n2, cy])))
    print("      The value of a column of one value: ksg_cmi([noise, 0.1], y, z, exclusion_window=0) with Z of one "
          "value, to seven digits, and the column of Z as the search reads it before the ranks, with the noise of "
          "the call (neural_mi.estimators.ksg.prepare)")
    for value in (0.0, 0.3, 0.7, 5.0):
        z = np.full((2000, 1), value)
        run(f"Z of the value {value:g}", lambda: ksg_cmi(np.hstack([n1, cx]), n1 + n2, z, exclusion_window=0),
            lambda v: f"{v:.7f} nats")
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')    # the warning about the tied values of the column
            draws = np.random.default_rng(_NOISE_SEED)    # a call without `seed` draws the noise of X, of Y and of Z
            for rows in (np.hstack([n1, cx]), n1 + n2):
                prepare(rows, False, draws)
            column = prepare(z, False, draws)
        print(f"      the search reads the column with {len(np.unique(column))} different values in 2000 rows, between "
              f"{column.min():.9g} and {column.max():.9g}")
    print()


class Flat(torch.nn.Module):
    """An encoder of the caller that reads every row as one flat vector."""
    input_style = 'channels'

    def __init__(self, input_dim, embedding_dim=4, **_):
        super().__init__()
        self.net = torch.nn.LazyLinear(embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


def part_3() -> None:
    print("PART 3. Rows of five axes (R151). The step F-81 does not change these calls.")
    rng = np.random.default_rng(151)
    x = rng.standard_normal((200, 1, 2, 3, 4)).astype(np.float32)
    y = rng.standard_normal((200, 2, 1)).astype(np.float32)
    print("  the rows: X has the shape (200, 1, 2, 3, 4) and Y the shape (200, 2, 1)")
    for encoder in sorted(ENCODERS):
        run(f"nmi.mi(x, y, model=nmi.Model(encoder='{encoder}'))",
            lambda: nmi.mi(x, y, model=nmi.Model(encoder=encoder), training=QUICK, seed=1, show_progress=False), bits,
            width=62)
    run("nmi.mi(y, x, model=nmi.Model(encoder_y='mlp'))",
        lambda: nmi.mi(y, x, model=nmi.Model(encoder_y='mlp'), training=QUICK, seed=1, show_progress=False), bits,
        width=62)
    run("nmi.mi(x, y, model=nmi.Model(critic='concat'))",
        lambda: nmi.mi(x, y, model=nmi.Model(critic='concat'), training=QUICK, seed=1, show_progress=False), bits,
        width=62)
    run("nmi.mi(x, y, model=nmi.Model(custom_encoder=Flat))",
        lambda: nmi.mi(x, y, model=nmi.Model(custom_encoder=Flat), training=QUICK, seed=1, show_progress=False), bits,
        width=62)
    run("nmi.conditional_mi(x, y, given=y)",
        lambda: nmi.conditional_mi(x, y, given=y, training=QUICK, seed=1, show_progress=False), bits, width=62)
    run("nmi.mi(x, pairwise=True)", lambda: nmi.mi(x, pairwise=True, training=QUICK, seed=1, show_progress=False), bits,
        width=62)
    for name in ('ksg', 'gaussian'):
        run(f"nmi.mi(x, y, estimator=nmi.Estimator('{name}'))",
            lambda: nmi.mi(x, y, estimator=nmi.Estimator(name), seed=1, show_progress=False), bits, width=62)
    four = x[:, :, :, :, 0]
    run("nmi.mi(x, y, model=nmi.Model(encoder='mlp')), X of the shape (200, 1, 2, 3)",
        lambda: nmi.mi(four, y, model=nmi.Model(encoder='mlp'), training=QUICK, seed=1, show_progress=False), bits,
        width=62)
    run("nmi.mi(x, y), X of the shape (200,)",
        lambda: nmi.mi(x[:, 0, 0, 0, 0], y, training=QUICK, seed=1, show_progress=False), bits, width=62)
    print()


def part_4() -> None:
    print("PART 4. Three faults that the step F-81 found and does not repair (R163, R166 and R164)")
    print("  4a. A signal of 64 bits far from zero. X is 1e6 plus 1e-3 times a drive. Y is the drive one sample "
          "earlier plus noise (4000 samples).")
    rng = np.random.default_rng(163)
    drive, noise = rng.standard_normal((4001, 1)), rng.standard_normal((4000, 1))
    x, y = 1e6 + 1e-3 * drive[1:], drive[:-1] + noise
    std = nmi.Preprocessing(channel_transform='std')
    for name in ('gaussian', 'ksg'):
        estimator = nmi.Estimator(name)
        for label, preprocessing in (("preprocessing=nmi.Preprocessing(channel_transform='std')", std),
                                     ("no preprocessing", None)):
            run(f"nmi.mi(x, y, lag=1, window_size=1), '{name}', {label}",
                lambda: nmi.mi(x, y, lag=1, window_size=1, preprocessing=preprocessing, estimator=estimator, seed=1,
                               show_progress=False), bits, width=112)
            run(f"nmi.transfer_entropy(source=x, target=y, history_window=1), '{name}', {label}",
                lambda: nmi.transfer_entropy(source=x, target=y, history_window=1, preprocessing=preprocessing,
                                             estimator=estimator, seed=1, show_progress=False), bits, width=112)
        run(f"nmi.transfer_entropy(source=x - x.mean(), target=y, history_window=1), '{name}', no preprocessing",
            lambda: nmi.transfer_entropy(source=x - x.mean(), target=y, history_window=1, estimator=estimator, seed=1,
                                         show_progress=False), bits, width=112)
    print("  4b. ZCA().fit(x).transform(x) on a channel of a small scale beside a channel of the scale 1 (4000 rows): "
          "the standard deviation of the small channel after the transform")
    rng = np.random.default_rng(166)
    large, small = rng.standard_normal(4000), rng.standard_normal(4000)
    for scale in (1e-3, 1e-4, 1e-5, 1e-6):
        both = np.c_[large, scale * small]
        print(f"    a channel of the scale {scale:g}: {ZCA().fit(both).transform(both)[:, 1].std():.4g}")
    print("  4c. KSG with gaussianize=True after a monotone change of channel 0 of Y. A and B are the rows of part 1.")
    rng = np.random.default_rng(153)
    a, b = rng.standard_normal((400, 2)), rng.standard_normal((400, 2))
    b[:, 0] += a[:, 0]

    def changed(change):
        rows = b.copy()
        rows[:, 0] = change(rows[:, 0])
        return rows

    def with_value(value):
        rows = b.copy()
        rows[7, 0] = value
        return rows

    def moved(rows) -> None:
        """Print how many rows of channel 0 get another rank from the search than channel 0 of B has."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            seen = prepare(rows, True, np.random.default_rng(0))[:, 0]
        count = int((rankdata(seen) != rankdata(b[:, 0])).sum())
        print(f"      the search gives {count} of the 400 rows another rank than channel 0 of b has")

    run("ksg_mi(a, b, exclusion_window=0)", lambda: ksg_mi(a, b, exclusion_window=0))
    for power in (3, 9, 21, 41):
        run(f"ksg_mi(a, y, exclusion_window=0), channel 0 of y is channel 0 of b to the power {power}",
            lambda: ksg_mi(a, changed(lambda column: column ** power), exclusion_window=0), width=90)
        moved(changed(lambda column: column ** power))
    for rate in (5, 10, 20):
        run(f"ksg_mi(a, y, exclusion_window=0), channel 0 of y is exp({rate} times channel 0 of b)",
            lambda: ksg_mi(a, changed(lambda column: np.exp(rate * column)), exclusion_window=0), width=90)
        moved(changed(lambda column: np.exp(rate * column)))
    for value in (1e6, 1e9, 1e10, 1e12):
        run(f"ksg_mi(a, y, exclusion_window=0), one value of channel 0 of y is {value:g}",
            lambda: ksg_mi(a, with_value(value), exclusion_window=0), width=90)
    ksg = nmi.Estimator('ksg', exclusion_window=0)
    copula = nmi.Preprocessing(channel_transform='copula')
    run("nmi.mi(a, b, estimator=nmi.Estimator('ksg', exclusion_window=0))",
        lambda: nmi.mi(a, b, estimator=ksg, seed=1, show_progress=False), bits, width=90)
    for power in (21, 41):
        y = changed(lambda column: column ** power)
        run(f"nmi.mi(a, y, estimator=...), channel 0 of y is channel 0 of b to the power {power}",
            lambda: nmi.mi(a, y, estimator=ksg, seed=1, show_progress=False), bits, width=90)
        run(f"nmi.mi(a, y, preprocessing=nmi.Preprocessing(channel_transform='copula'), estimator=...), power {power}",
            lambda: nmi.mi(a, y, preprocessing=copula, estimator=ksg, seed=1, show_progress=False), bits, width=90)
    print()


def _digest(value) -> str:
    """The type, the precision and the shape of an array or of a tensor, with a digest of its values. A list gives
    the digest of each of its parts."""
    if isinstance(value, (list, tuple)):
        return '[' + ' '.join(_digest(part) for part in value) + ']'
    array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    values = hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()[:10]
    return f"{type(value).__name__} {array.dtype} {array.shape} {values}"


def part_5() -> None:
    print("PART 5. Each transform on data without a channel whose mean the arithmetic rounds: what the transform "
          "returns and a digest of what it fits. The step F-81 does not change these lines.")
    rng = np.random.default_rng(81)
    n = 600
    noise = rng.standard_normal((n, 3))
    series = lfilter([1.0], [1.0, -0.7, 0.2], rng.standard_normal((n, 2)), axis=0)
    holes = series.copy()
    holes[[5, 77, 300]] = np.nan
    kinds = {
        'float64': noise, 'float32': noise.astype(np.float32), 'integers': rng.integers(0, 9, (n, 3)),
        'bool': rng.random((n, 3)) > 0.5, 'an autoregressive series': series,
        'an autoregressive series with rows of NaN': holes, 'a tensor of 64 bits': torch.as_tensor(noise),
        'a tensor of 32 bits': torch.as_tensor(noise, dtype=torch.float32), 'no row': noise[:0], 'one row': noise[:1],
        'two rows': noise[:2], 'one channel': noise[:, :1],
        'collinear channels': np.c_[noise[:, 0], 2 * noise[:, 0], noise[:, 1]],
        'a channel of two values': np.c_[np.where(np.arange(n) < n // 2, 0.1, 0.2), noise[:, 0]],
        'a channel of the scale 1e-9': np.c_[1e-9 * noise[:, 0], noise[:, 1]], 'an offset of 1e6': 1e6 + noise,
        'a channel of zeros': np.c_[np.zeros(n), noise[:, 0]],
        'a channel of the value 5': np.c_[np.full(n, 5.0), noise[:, 0]],
    }
    transforms = (('Standardize()', Standardize), ('ZCA()', ZCA), ('PCA()', PCA),
                  ('PCA(n_components=1)', lambda: PCA(n_components=1)), ('Copula()', Copula),
                  ('ARWhitening()', ARWhitening), ('ARWhitening(order=3)', lambda: ARWhitening(order=3)))
    for name, data in kinds.items():
        for label, make in transforms:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    fitted = make().fit(data)
                    state = ' '.join(f"{key} {_digest(part)}" for key, part in sorted(vars(fitted).items())
                                     if key.endswith('_'))
                    line = (f"returns {_digest(fitted.transform(data))}, fits "
                            f"{hashlib.sha1(state.encode()).hexdigest()[:10]}")
                except Exception as error:  # the probe prints every outcome
                    line = f"{type(error).__name__}: {' '.join(str(error).split())[:90]}"
            builtins.print(f"    {name:42s} {label:21s} {line}")
    print()


if __name__ == '__main__':
    part_1()
    part_2()
    part_3()
    part_4()
    part_5()
    print(f"TOTALS. {TOTALS['calls']} calls. {TOTALS['stops']} of them stop.")
