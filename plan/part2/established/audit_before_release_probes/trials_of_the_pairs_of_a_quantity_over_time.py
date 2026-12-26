"""Which rows does a trial of the permutation test read for a pair of channels of a quantity over time?

The entry R155 of plan/part2/7_audit_before_release.md says that a trial of the pairs of two signals of
transfer_entropy reads rows without a sample when the recording has a pause. This script runs the permutation test of
a pair beside the test of the call of its two channels as two signals. For each call it prints the estimate, the
p_value and the values of the trials. Where a value of a trial was set to zero, it adds the measured values of the
trials ("measured"). The line "rows of each pair" gives every plan of rows that the call built for a pair, the
observed plan and the plans of the trials: the pair, the number of its rows and the number of its rows with a value
that is no number. The line "rows of X of a trial that the observed value does not have" counts, in each plan that a
trial built, the rows of X that are no row of X of a plan of the observed value. The line "a trial moves" gives what
each trial moved: the number of rows of X, the shape of one row and, for a block shuffle, the number of rows of one
block. With n_workers=2 the trials run in other processes, so these two lines are missing. A line "says" gives the
sentence of the log on the shift of X, or the start of a warning about the trials. A line "SAME TRIALS" or "OTHER
TRIALS" compares the values and the measured values of the trials of a pair with those of the call of its two
channels. Part 4 passes one recording alone and as both signals (the entry R157). The library stops a permutation
test of the pairs of one recording. Part 5 runs these calls with that stop taken out: the script tells the check of
the call (validation.check_requests) that a second signal is given. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/trials_of_the_pairs_of_a_quantity_over_time.py

OUTPUT_BEFORE (commit acb050c, before step F-79)

PART 1. Two recordings of 600 samples on one clock, history_window=3, four trials

[gaussian, circular] transfer_entropy, the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0023, 0.0013, 0.0014, 0.0059]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] transfer_entropy, the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[gaussian, block] transfer_entropy, the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0029, 0.0045, 0.0038, 0.0013]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 293 to 299 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,), in blocks of 4 rows

[gaussian, block] transfer_entropy, the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.0035, 0.005, 0.0006, 0.0055]
  a trial moves: 597 rows of X, each of shape (1, 3), in blocks of 4 rows
  OTHER TRIALS

[ksg, circular] transfer_entropy, the pair
  returns: pair (0, 1): 0.3224 | p_value 0.2000 | trials [0.0, 0.0418, 0.0, 0.0] | measured [-0.0069, 0.0418, -0.0038, -0.0289]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[ksg, circular] transfer_entropy, the two channels as two signals
  returns: 0.3224 | p_value 0.2000 | trials [0.0, 0.0363, 0.0, 0.0] | measured [-0.024, 0.0363, -0.0094, -0.0467]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[ksg, block] transfer_entropy, the pair
  returns: pair (0, 1): 0.3224 | p_value 0.2000 | trials [0.0, 0.0055, 0.0, 0.0] | measured [-0.0297, 0.0055, -0.0027, -0.004]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 293 to 299 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,), in blocks of 4 rows

[ksg, block] transfer_entropy, the two channels as two signals
  returns: 0.3224 | p_value 0.2000 | trials [0.0038, 0.0, 0.0097, 0.0006] | measured [0.0038, -0.013, 0.0097, 0.0006]
  a trial moves: 597 rows of X, each of shape (1, 3), in blocks of 4 rows
  OTHER TRIALS

[gaussian, circular] transfer_entropy, lag=2, the pair
  returns: pair (0, 1): 0.0002 | p_value 1.0000 | trials [0.004, 0.004, 0.0027, 0.0023]
  rows of each pair: [((0, 1), 595, 0)]
  rows of X of a trial that the observed value does not have: 5 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] transfer_entropy, lag=2, the two channels as two signals
  returns: 0.0002 | p_value 1.0000 | trials [0.0069, 0.0026, 0.0022, 0.0027]
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, lag=[0, 2], the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0023, 0.0013, 0.0014, 0.0059]; pair (0, 1): 0.0002 | p_value 1.0000 | trials [0.004, 0.004, 0.0027, 0.0023]
  rows of each pair: [((0, 1), 595, 0), ((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 8 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] transfer_entropy, lag=[0, 2], the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]; 0.0002 | p_value 1.0000 | trials [0.0069, 0.0026, 0.0022, 0.0027]
  a trial moves: 595 rows of X, each of shape (1, 3)
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.
  OTHER TRIALS

[gaussian, circular] conditional_transfer_entropy, the pair
  returns: pair (0, 1): 0.4474 | p_value 0.2000 | trials [0.0024, 0.0011, 0.0018, 0.0057]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] conditional_transfer_entropy, the two channels as two signals
  returns: 0.4474 | p_value 0.2000 | trials [0.0044, 0.0025, 0.0024, 0.001]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, stride=2, the pair
  returns: pair (0, 1): 0.4880 | p_value 0.2000 | trials [0.006, 0.0031, 0.0101, 0.0042]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] transfer_entropy, stride=2, the two channels as two signals
  returns: 0.4880 | p_value 0.2000 | trials [0.0026, 0.0036, 0.0022, 0.0063]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True, the pair
  returns: pair (0, 1): 0.4425 | p_value 0.2000 | trials [0.0012, 0.0006, 0.0012, 0.006]; pair (0, 1): 0.4438 | p_value 0.2000 | trials [0.0043, 0.0014, 0.0015, 0.0062]
  rows of each pair: [((0, 1), 596, 0), ((0, 1), 598, 0)]
  rows of X of a trial that the observed value does not have: 2 to 4 in each of the 8 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True, the two channels as two signals
  returns: 0.4425 | p_value 0.2000 | trials [0.002, 0.0017, 0.0021, 0.0007]; 0.4438 | p_value 0.2000 | trials [0.0034, 0.0052, 0.0033, 0.002]
  a trial moves: 596 rows of X, each of shape (1, 2)
  a trial moves: 596 rows of X, each of shape (1, 4)
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4), the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0008, 0.0018, 0.0077, 0.0022]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.4) shifts the 600 samples of `source` by 240 to 360 samples.

[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4), the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.0058, 0.0045, 0.0036, 0.0046]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.4) shifts the 597 samples of `source` by 239 to 358 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, both_directions=True, the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0023, 0.0013, 0.0014, 0.0059]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] transfer_entropy, both_directions=True, the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, n_workers=2, the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0023, 0.0013, 0.0014, 0.0059]
  rows of each pair: [((0, 1), 597, 0)]
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] transfer_entropy, n_workers=2, the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, every pair of the two recordings
  returns: pair (0, 0): 0.0003 | p_value 1.0000 | trials [0.0018, 0.0079, 0.0069, 0.0054]; pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0023, 0.0013, 0.0014, 0.0059]; pair (1, 0): 0.0024 | p_value 1.0000 | trials [0.0037, 0.0063, 0.0067, 0.0053]; pair (1, 1): 0.0050 | p_value 0.2000 | trials [0.0024, 0.003, 0.0005, 0.0031]
  rows of each pair: [((0, 0), 597, 0), ((0, 1), 597, 0), ((1, 0), 597, 0), ((1, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 16 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] transfer_entropy, the pair (1, 0) alone
  returns: pair (1, 0): 0.0024 | p_value 1.0000 | trials [0.0037, 0.0063, 0.0067, 0.0053]
  rows of each pair: [((1, 0), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian, circular] mi, window_size=5, the pair
  returns: pair (0, 1): 1.9696 | p_value 0.2000 | trials [0.2031, 0.1613, 0.1444, 0.1626]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian, circular] mi, window_size=5, the two channels as two signals
  returns: 1.9696 | p_value 0.2000 | trials [0.2031, 0.1613, 0.1444, 0.1626]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian, circular] conditional_mi, window_size=5, the pair
  returns: pair (0, 1): 2.0159 | p_value 0.2000 | trials [0.2279, 0.1682, 0.1555, 0.1648]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian, circular] conditional_mi, window_size=5, the two channels as two signals
  returns: 2.0159 | p_value 0.2000 | trials [0.2279, 0.1682, 0.1555, 0.1648]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

PART 2. Two recordings of 600 samples with a pause, history_window=3, four trials

[gaussian, circular] transfer_entropy, the pair
  returns: pair (0, 1): 0.4454 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 245), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] transfer_entropy, the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian, block] transfer_entropy, the pair
  returns: pair (0, 1): 0.4454 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 287), ((0, 1), 594, 303), ((0, 1), 594, 305), ((0, 1), 594, 331)]
  rows of X of a trial that the observed value does not have: 405 to 427 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,), in blocks of 4 rows
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give

[gaussian, block] transfer_entropy, the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0041, 0.0037, 0.0022, 0.0007]
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows
  OTHER TRIALS

[ksg, circular] transfer_entropy, the pair
  returns: pair (0, 1): 0.3226 | p_value 0.2000 | trials [0.0, 0.0, 0.0, 0.0]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 245), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[ksg, circular] transfer_entropy, the two channels as two signals
  returns: 0.3226 | p_value 0.2000 | trials [0.0111, 0.0243, 0.0, 0.0] | measured [0.0111, 0.0243, -0.0092, -0.0086]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[ksg, block] transfer_entropy, the pair
  returns: pair (0, 1): 0.3226 | p_value 0.2000 | trials [0.0, 0.0, 0.0, 0.0]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 287), ((0, 1), 594, 303), ((0, 1), 594, 305), ((0, 1), 594, 331)]
  rows of X of a trial that the observed value does not have: 405 to 427 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,), in blocks of 4 rows

[ksg, block] transfer_entropy, the two channels as two signals
  returns: 0.3226 | p_value 0.2000 | trials [0.0172, 0.0, 0.0005, 0.012] | measured [0.0172, -0.0292, 0.0005, 0.012]
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows
  OTHER TRIALS

[gaussian, circular] transfer_entropy, lag=2, the pair
  returns: pair (0, 1): 0.0002 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 590, 0), ((0, 1), 590, 121), ((0, 1), 590, 243), ((0, 1), 590, 397)]
  rows of X of a trial that the observed value does not have: 126 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] transfer_entropy, lag=2, the two channels as two signals
  returns: 0.0002 | p_value 1.0000 | trials [0.0035, 0.0014, 0.0013, 0.0006]
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, lag=[0, 2], the pair
  returns: pair (0, 1): 0.4454 | p_value nan | trials [nan, nan, nan, nan]; pair (0, 1): 0.0002 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 590, 0), ((0, 1), 590, 121), ((0, 1), 590, 243), ((0, 1), 590, 397), ((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 245), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 8 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: 'Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so t...' was raised 2 times in this call and shown once.
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] transfer_entropy, lag=[0, 2], the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]; 0.0002 | p_value 1.0000 | trials [0.0035, 0.0014, 0.0013, 0.0006]
  a trial moves: 590 rows of X, each of shape (1, 3)
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.
  OTHER TRIALS

[gaussian, circular] conditional_transfer_entropy, the pair
  returns: pair (0, 1): 0.4488 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 245), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] conditional_transfer_entropy, the two channels as two signals
  returns: 0.4488 | p_value 0.2000 | trials [0.0003, 0.0029, 0.0016, 0.0052]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, stride=2, the pair
  returns: pair (0, 1): 0.4888 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 246), ((0, 1), 594, 398)]
  rows of X of a trial that the observed value does not have: 125 to 399 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] transfer_entropy, stride=2, the two channels as two signals
  returns: 0.4888 | p_value 0.2000 | trials [0.0062, 0.0045, 0.0041, 0.0063]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True, the pair
  returns: pair (0, 1): 0.4429 | p_value nan | trials [nan, nan, nan, nan]; pair (0, 1): 0.4453 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 592, 0), ((0, 1), 592, 121), ((0, 1), 592, 245), ((0, 1), 592, 395), ((0, 1), 592, 399), ((0, 1), 596, 0)]
  rows of X of a trial that the observed value does not have: 123 to 400 in each of the 8 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: 'Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so t...' was raised 2 times in this call and shown once.
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True, the two channels as two signals
  returns: 0.4429 | p_value 0.2000 | trials [0.0019, 0.0012, 0.0003, 0.0012]; 0.4453 | p_value 0.2000 | trials [0.0024, 0.0056, 0.0021, 0.0036]
  a trial moves: 592 rows of X, each of shape (1, 2)
  a trial moves: 592 rows of X, each of shape (1, 4)
  says: Permutation(min_shift_fraction=0.1) shifts the 592 samples of `source` by 60 to 532 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 592 samples of `source` by 60 to 532 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4), the pair
  returns: pair (0, 1): 0.4454 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.4) shifts the 1000 samples of `source` by 400 to 600 samples.

[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4), the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.002, 0.0012, 0.0092, 0.0088]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.4) shifts the 594 samples of `source` by 238 to 356 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, both_directions=True, the pair
  returns: pair (0, 1): 0.4454 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 245), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] transfer_entropy, both_directions=True, the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, n_workers=2, the pair
  returns: pair (0, 1): 0.4454 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0)]
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] transfer_entropy, n_workers=2, the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, every pair of the two recordings
  returns: pair (0, 0): 0.0004 | p_value nan | trials [nan, nan, nan, nan]; pair (0, 1): 0.4454 | p_value nan | trials [nan, nan, nan, nan]; pair (1, 0): 0.0022 | p_value nan | trials [nan, nan, nan, nan]; pair (1, 1): 0.0052 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 0), 594, 0), ((0, 0), 594, 121), ((0, 0), 594, 245), ((0, 0), 594, 399), ((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 245), ((0, 1), 594, 399), ((1, 0), 594, 0), ((1, 0), 594, 121), ((1, 0), 594, 245), ((1, 0), 594, 399), ((1, 1), 594, 0), ((1, 1), 594, 121), ((1, 1), 594, 245), ((1, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 16 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] transfer_entropy, the pair (1, 0) alone
  returns: pair (1, 0): 0.0022 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((1, 0), 594, 0), ((1, 0), 594, 121), ((1, 0), 594, 245), ((1, 0), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian, circular] mi, window_size=5, the pair
  returns: pair (0, 1): 1.9696 | p_value 0.2000 | trials [0.2031, 0.1613, 0.1444, 0.1626]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian, circular] mi, window_size=5, the two channels as two signals
  returns: 1.9696 | p_value 0.2000 | trials [0.2031, 0.1613, 0.1444, 0.1626]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian, circular] conditional_mi, window_size=5, the pair
  returns: pair (0, 1): 2.0159 | p_value 0.2000 | trials [0.2279, 0.1682, 0.1555, 0.1648]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian, circular] conditional_mi, window_size=5, the two channels as two signals
  returns: 2.0159 | p_value 0.2000 | trials [0.2279, 0.1682, 0.1555, 0.1648]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

PART 3. Other recordings and settings

[gaussian] transfer_entropy with a pause, rigorous=True, the pair
  returns: pair (0, 1): 0.4402 | p_value 0.5000 | trials [nan, 0.0] | measured [nan, -0.0188]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 2 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 1 of the 2 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian] transfer_entropy with a pause, rigorous=True, the two channels as two signals
  returns: 0.4402 | p_value 0.3333 | trials [0.0, 0.0014] | measured [-0.0029, 0.0014]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[a network of 3 epochs] transfer_entropy with a pause, the pair
  returns: pair (0, 1): 0.0016 | p_value nan | trials [nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 2 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 2 of the 2 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[a network of 3 epochs] transfer_entropy with a pause, the two channels as two signals
  returns: 0.0016 | p_value 0.3333 | trials [0.0, 0.0] | measured [-0.0003, -0.0004]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[a network of 3 epochs] transfer_entropy with a pause, stride=2 and Training(use_random_window_offset=True), the pair
  returns: pair (0, 1): 0.0002 | p_value nan | trials [nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 398)]
  rows of X of a trial that the observed value does not have: 125 to 399 in each of the 2 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 2 of the 2 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[a network of 3 epochs] transfer_entropy with a pause, stride=2 and Training(use_random_window_offset=True), the two channels as two signals
  returns: 0.0002 | p_value 0.3333 | trials [0.0, 0.0] | measured [-0.0002, -0.0001]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian, block] transfer_entropy with a pause, stride=2, the pair
  returns: pair (0, 1): 0.4888 | p_value nan | trials [nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 302), ((0, 1), 594, 332)]
  rows of X of a trial that the observed value does not have: 414 to 429 in each of the 2 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,), in blocks of 4 rows
  says: Permutation test: 2 of the 2 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give

[gaussian, block] transfer_entropy with a pause, stride=2, the two channels as two signals
  returns: 0.4888 | p_value 0.3333 | trials [0.0077, 0.0017]
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows
  OTHER TRIALS

[gaussian] transfer_entropy, a source at half the rate of the target, 'linear', the pair
  returns: pair (0, 1): 0.0014 | p_value 0.8000 | trials [0.0047, 0.0032, 0.0024, 0.0003]
  rows of each pair: [((0, 1), 596, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 599 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 599 samples of `source` by 60 to 539 samples.

[gaussian] transfer_entropy, a source at half the rate of the target, 'linear', the two channels as two signals
  returns: 0.0014 | p_value 1.0000 | trials [0.006, 0.0048, 0.0049, 0.0017]
  a trial moves: 596 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.
  OTHER TRIALS

[gaussian, circular] transfer_entropy, spike trains in bins of 1 s, the pair
  returns: pair (0, 1): 0.0352 | p_value 0.4000 | trials [0.0197, 0.001, 0.0026, 0.0365]
  rows of each pair: [((0, 1), 97, 0)]
  rows of X of a trial that the observed value does not have: 1 in each of the 4 plans of a trial
  a trial moves: 100 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 100 samples of `source` by 10 to 90 samples.

[gaussian, circular] transfer_entropy, spike trains in bins of 1 s, the two channels as two signals
  returns: 0.0352 | p_value 0.2000 | trials [0.0097, 0.0266, 0.0167, 0.0239]
  a trial moves: 97 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 97 samples of `source` by 10 to 87 samples.
  OTHER TRIALS

[gaussian, block] transfer_entropy, spike trains in bins of 1 s, the pair
  returns: pair (0, 1): 0.0352 | p_value 0.4000 | trials [0.0113, 0.0076, 0.0582, 0.0248]
  rows of each pair: [((0, 1), 97, 0)]
  rows of X of a trial that the observed value does not have: 26 to 30 in each of the 4 plans of a trial
  a trial moves: 100 rows of X, each of shape (2,), in blocks of 4 rows

[gaussian, block] transfer_entropy, spike trains in bins of 1 s, the two channels as two signals
  returns: 0.0352 | p_value 0.2000 | trials [0.0037, 0.0306, 0.0104, 0.022]
  a trial moves: 97 rows of X, each of shape (1, 3), in blocks of 4 rows
  OTHER TRIALS

[gaussian] transfer_entropy, arrays without time stamps, the pair
  returns: pair (0, 1): 0.0052 | p_value 0.8000 | trials [0.016, 0.0147, 0.0118, 0.0022]
  rows of each pair: [((0, 1), 297, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 300 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 300 samples of `source` by 30 to 270 samples.

[gaussian] transfer_entropy, arrays without time stamps, the two channels as two signals
  returns: 0.0052 | p_value 0.6000 | trials [0.0021, 0.0129, 0.0018, 0.0089]
  a trial moves: 297 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 297 samples of `source` by 30 to 267 samples.
  OTHER TRIALS

[gaussian] transfer_entropy, 12 samples and Permutation(min_shift_fraction=0.45), the pair
  returns: pair (0, 1): 1.6037 | p_value 0.2000 | trials [0.5024, 0.5024, 0.5024, 0.5024]
  rows of each pair: [((0, 1), 9, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 12 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.45) shifts the 12 samples of `source` by 6 to 6 samples.

[gaussian] transfer_entropy, 12 samples and Permutation(min_shift_fraction=0.45), the two channels as two signals
  returns: ValueError: Permutation(min_shift_fraction=0.45) leaves no circular shift of the 9 samples of `source`. A shift is drawn from 0.45 to 0.55 of the samples, here from 5 to 4 samples. No whole number of samples lies in that range. A smaller Permutation(min_shift_fraction=...) leaves room for a shift.
  ONE OF THE TWO CALLS STOPS

PART 4. One recording of two channels, alone and as both signals, four trials

[gaussian] transfer_entropy, one recording on one clock, the pair (0, 1)
  returns: ValueError: permutation=True needs a second signal, because the null moves the source against the target. The pairs of the channels of one recording move together and leave no null to compute.

[gaussian] transfer_entropy, the recording on one clock as source and as target, the pair
  returns: pair (0, 1): 0.3273 | p_value 0.2000 | trials [0.0032, 0.0014, 0.0017, 0.0022]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `source` by 60 to 540 samples.

[gaussian] transfer_entropy, the recording on one clock as source and as target, the two channels as two signals
  returns: 0.3273 | p_value 0.2000 | trials [0.0036, 0.0056, 0.0029, 0.0023]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[gaussian] mi, window_size=5, one recording on one clock, the pair (0, 1)
  returns: ValueError: permutation=True needs a second signal, because the null moves `x` against it. The pairs of the channels of one recording move together and leave no null to compute.

[gaussian] mi, window_size=5, the recording on one clock as x and as y, the pair
  returns: pair (0, 1): 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, the recording on one clock as x and as y, the two channels as two signals
  returns: 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian] transfer_entropy, one recording with a pause, the pair (0, 1)
  returns: ValueError: permutation=True needs a second signal, because the null moves the source against the target. The pairs of the channels of one recording move together and leave no null to compute.

[gaussian] transfer_entropy, the recording with a pause as source and as target, the pair
  returns: pair (0, 1): 0.3272 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 121), ((0, 1), 594, 245), ((0, 1), 594, 399)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples.

[gaussian] transfer_entropy, the recording with a pause as source and as target, the two channels as two signals
  returns: 0.3272 | p_value 0.2000 | trials [0.0058, 0.0116, 0.0012, 0.0024]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian] mi, window_size=5, one recording with a pause, the pair (0, 1)
  returns: ValueError: permutation=True needs a second signal, because the null moves `x` against it. The pairs of the channels of one recording move together and leave no null to compute.

[gaussian] mi, window_size=5, the recording with a pause as x and as y, the pair
  returns: pair (0, 1): 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, the recording with a pause as x and as y, the two channels as two signals
  returns: 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

PART 5. The pairs of one recording with the stop of the permutation test taken out, four trials

[gaussian] transfer_entropy, one recording on one clock, lag=0, the pair
  returns: pair (0, 1): 0.3273 | p_value 0.2000 | trials [0.3212, 0.3218, 0.3211, 0.3179]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] transfer_entropy, one recording on one clock, lag=0, the two channels as two signals
  returns: 0.3273 | p_value 0.2000 | trials [0.0036, 0.0056, 0.0029, 0.0023]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[gaussian] conditional_transfer_entropy, one recording on one clock, lag=0, the pair
  returns: pair (0, 1): 0.3286 | p_value 0.2000 | trials [0.3208, 0.3199, 0.3216, 0.3208]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 3 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_transfer_entropy, one recording on one clock, lag=0, the two channels as two signals
  returns: 0.3286 | p_value 0.2000 | trials [0.0038, 0.0056, 0.0026, 0.0022]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  OTHER TRIALS

[gaussian] mi, window_size=5, one recording on one clock, lag=0, the pair
  returns: pair (0, 1): 1.5763 | p_value 0.2000 | trials [1.3634, 1.5029, 1.5233, 1.3868]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, one recording on one clock, lag=0, the two channels as two signals
  returns: 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  OTHER TRIALS

[gaussian] conditional_mi, window_size=5, one recording on one clock, lag=0, the pair
  returns: pair (0, 1): 1.5737 | p_value 0.2000 | trials [1.32, 1.4909, 1.5302, 1.3971]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_mi, window_size=5, one recording on one clock, lag=0, the two channels as two signals
  returns: 1.5737 | p_value 0.2000 | trials [0.2506, 0.127, 0.0775, 0.1732]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  OTHER TRIALS

[gaussian] transfer_entropy, one recording on one clock, lag=2, the pair
  returns: pair (0, 1): 0.0004 | p_value 1.0000 | trials [0.0013, 0.0026, 0.001, 0.0037]
  rows of each pair: [((0, 1), 595, 0)]
  rows of X of a trial that the observed value does not have: 5 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] transfer_entropy, one recording on one clock, lag=2, the two channels as two signals
  returns: 0.0004 | p_value 1.0000 | trials [0.0032, 0.0012, 0.0033, 0.0094]
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.
  OTHER TRIALS

[gaussian] conditional_transfer_entropy, one recording on one clock, lag=2, the pair
  returns: pair (0, 1): 0.0005 | p_value 1.0000 | trials [0.0014, 0.0025, 0.001, 0.0039]
  rows of each pair: [((0, 1), 595, 0)]
  rows of X of a trial that the observed value does not have: 5 in each of the 4 plans of a trial
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_transfer_entropy, one recording on one clock, lag=2, the two channels as two signals
  returns: 0.0005 | p_value 1.0000 | trials [0.0029, 0.001, 0.0034, 0.0097]
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.
  OTHER TRIALS

[gaussian] mi, window_size=5, one recording on one clock, lag=2, the pair
  returns: pair (0, 1): 1.5578 | p_value 0.2000 | trials [0.1626, 0.1822, 0.1126, 0.1524]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, one recording on one clock, lag=2, the two channels as two signals
  returns: 1.5578 | p_value 0.2000 | trials [0.1626, 0.1822, 0.1126, 0.1524]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian] conditional_mi, window_size=5, one recording on one clock, lag=2, the pair
  returns: pair (0, 1): 1.5282 | p_value 0.2000 | trials [0.17, 0.1972, 0.1138, 0.1454]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_mi, window_size=5, one recording on one clock, lag=2, the two channels as two signals
  returns: 1.5282 | p_value 0.2000 | trials [0.17, 0.1972, 0.1138, 0.1454]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian] transfer_entropy, one recording with a pause, lag=0, the pair
  returns: pair (0, 1): 0.3272 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 360), ((0, 1), 594, 736), ((0, 1), 594, 1195)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `x` by 100 to 900 samples.

[gaussian] transfer_entropy, one recording with a pause, lag=0, the two channels as two signals
  returns: 0.3272 | p_value 0.2000 | trials [0.0058, 0.0116, 0.0012, 0.0024]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian] conditional_transfer_entropy, one recording with a pause, lag=0, the pair
  returns: pair (0, 1): 0.3285 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 594, 0), ((0, 1), 594, 360), ((0, 1), 594, 736), ((0, 1), 594, 1195)]
  rows of X of a trial that the observed value does not have: 124 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `x` by 100 to 900 samples.

[gaussian] conditional_transfer_entropy, one recording with a pause, lag=0, the two channels as two signals
  returns: 0.3285 | p_value 0.2000 | trials [0.0056, 0.0116, 0.0013, 0.0026]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  OTHER TRIALS

[gaussian] mi, window_size=5, one recording with a pause, lag=0, the pair
  returns: pair (0, 1): 1.5763 | p_value 0.2000 | trials [1.3634, 1.5029, 1.5233, 1.3868]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, one recording with a pause, lag=0, the two channels as two signals
  returns: 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  OTHER TRIALS

[gaussian] conditional_mi, window_size=5, one recording with a pause, lag=0, the pair
  returns: pair (0, 1): 1.5737 | p_value 0.2000 | trials [1.32, 1.4909, 1.5302, 1.3971]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_mi, window_size=5, one recording with a pause, lag=0, the two channels as two signals
  returns: 1.5737 | p_value 0.2000 | trials [0.2506, 0.127, 0.0775, 0.1732]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  OTHER TRIALS

[gaussian] transfer_entropy, one recording with a pause, lag=2, the pair
  returns: pair (0, 1): 0.0005 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 590, 0), ((0, 1), 590, 121), ((0, 1), 590, 243), ((0, 1), 590, 397)]
  rows of X of a trial that the observed value does not have: 126 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `x` by 100 to 900 samples.

[gaussian] transfer_entropy, one recording with a pause, lag=2, the two channels as two signals
  returns: 0.0005 | p_value 1.0000 | trials [0.0008, 0.008, 0.0032, 0.0009]
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.
  OTHER TRIALS

[gaussian] conditional_transfer_entropy, one recording with a pause, lag=2, the pair
  returns: pair (0, 1): 0.0005 | p_value nan | trials [nan, nan, nan, nan]
  rows of each pair: [((0, 1), 590, 0), ((0, 1), 590, 121), ((0, 1), 590, 243), ((0, 1), 590, 397)]
  rows of X of a trial that the observed value does not have: 126 to 400 in each of the 4 plans of a trial
  a trial moves: 1000 rows of X, each of shape (2,)
  says: Permutation test: 4 of the 4 trials gave no value for at least one row of the result, so the p_value of such a row uses the other trials. A trial give
  says: Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `x` by 100 to 900 samples.

[gaussian] conditional_transfer_entropy, one recording with a pause, lag=2, the two channels as two signals
  returns: 0.0005 | p_value 1.0000 | trials [0.0008, 0.0078, 0.0032, 0.0008]
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.
  OTHER TRIALS

[gaussian] mi, window_size=5, one recording with a pause, lag=2, the pair
  returns: pair (0, 1): 1.5692 | p_value 0.2000 | trials [0.1609, 0.1831, 0.1143, 0.1511]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, one recording with a pause, lag=2, the two channels as two signals
  returns: 1.5692 | p_value 0.2000 | trials [0.1609, 0.1831, 0.1143, 0.1511]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian] conditional_mi, window_size=5, one recording with a pause, lag=2, the pair
  returns: pair (0, 1): 1.5337 | p_value 0.2000 | trials [0.1698, 0.2009, 0.1157, 0.1425]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_mi, window_size=5, one recording with a pause, lag=2, the two channels as two signals
  returns: 1.5337 | p_value 0.2000 | trials [0.1698, 0.2009, 0.1157, 0.1425]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

OUTPUT_AFTER (step F-79)

PART 1. Two recordings of 600 samples on one clock, history_window=3, four trials

[gaussian, circular] transfer_entropy, the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[gaussian, circular] transfer_entropy, the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[gaussian, block] transfer_entropy, the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0035, 0.005, 0.0006, 0.0055]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3), in blocks of 4 rows

[gaussian, block] transfer_entropy, the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.0035, 0.005, 0.0006, 0.0055]
  a trial moves: 597 rows of X, each of shape (1, 3), in blocks of 4 rows
  SAME TRIALS

[ksg, circular] transfer_entropy, the pair
  returns: pair (0, 1): 0.3224 | p_value 0.2000 | trials [0.0, 0.0363, 0.0, 0.0] | measured [-0.024, 0.0363, -0.0094, -0.0467]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[ksg, circular] transfer_entropy, the two channels as two signals
  returns: 0.3224 | p_value 0.2000 | trials [0.0, 0.0363, 0.0, 0.0] | measured [-0.024, 0.0363, -0.0094, -0.0467]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[ksg, block] transfer_entropy, the pair
  returns: pair (0, 1): 0.3224 | p_value 0.2000 | trials [0.0038, 0.0, 0.0097, 0.0006] | measured [0.0038, -0.013, 0.0097, 0.0006]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3), in blocks of 4 rows

[ksg, block] transfer_entropy, the two channels as two signals
  returns: 0.3224 | p_value 0.2000 | trials [0.0038, 0.0, 0.0097, 0.0006] | measured [0.0038, -0.013, 0.0097, 0.0006]
  a trial moves: 597 rows of X, each of shape (1, 3), in blocks of 4 rows
  SAME TRIALS

[gaussian, circular] transfer_entropy, lag=2, the pair
  returns: pair (0, 1): 0.0002 | p_value 1.0000 | trials [0.0069, 0.0026, 0.0022, 0.0027]
  rows of each pair: [((0, 1), 595, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.

[gaussian, circular] transfer_entropy, lag=2, the two channels as two signals
  returns: 0.0002 | p_value 1.0000 | trials [0.0069, 0.0026, 0.0022, 0.0027]
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, lag=[0, 2], the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]; pair (0, 1): 0.0002 | p_value 1.0000 | trials [0.0069, 0.0026, 0.0022, 0.0027]
  rows of each pair: [((0, 1), 595, 0), ((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 8 plans of a trial
  a trial moves: 595 rows of X, each of shape (1, 3)
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.

[gaussian, circular] transfer_entropy, lag=[0, 2], the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]; 0.0002 | p_value 1.0000 | trials [0.0069, 0.0026, 0.0022, 0.0027]
  a trial moves: 595 rows of X, each of shape (1, 3)
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.
  SAME TRIALS

[gaussian, circular] conditional_transfer_entropy, the pair
  returns: pair (0, 1): 0.4474 | p_value 0.2000 | trials [0.0044, 0.0025, 0.0024, 0.001]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[gaussian, circular] conditional_transfer_entropy, the two channels as two signals
  returns: 0.4474 | p_value 0.2000 | trials [0.0044, 0.0025, 0.0024, 0.001]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, stride=2, the pair
  returns: pair (0, 1): 0.4880 | p_value 0.2000 | trials [0.0026, 0.0036, 0.0022, 0.0063]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[gaussian, circular] transfer_entropy, stride=2, the two channels as two signals
  returns: 0.4880 | p_value 0.2000 | trials [0.0026, 0.0036, 0.0022, 0.0063]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True, the pair
  returns: pair (0, 1): 0.4425 | p_value 0.2000 | trials [0.002, 0.0017, 0.0021, 0.0007]; pair (0, 1): 0.4438 | p_value 0.2000 | trials [0.0034, 0.0052, 0.0033, 0.002]
  rows of each pair: [((0, 1), 596, 0), ((0, 1), 598, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 8 plans of a trial
  a trial moves: 596 rows of X, each of shape (1, 2)
  a trial moves: 596 rows of X, each of shape (1, 4)
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.

[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True, the two channels as two signals
  returns: 0.4425 | p_value 0.2000 | trials [0.002, 0.0017, 0.0021, 0.0007]; 0.4438 | p_value 0.2000 | trials [0.0034, 0.0052, 0.0033, 0.002]
  a trial moves: 596 rows of X, each of shape (1, 2)
  a trial moves: 596 rows of X, each of shape (1, 4)
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4), the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.0058, 0.0045, 0.0036, 0.0046]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.4) shifts the 597 samples of `source` by 239 to 358 samples.

[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4), the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.0058, 0.0045, 0.0036, 0.0046]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.4) shifts the 597 samples of `source` by 239 to 358 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, both_directions=True, the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[gaussian, circular] transfer_entropy, both_directions=True, the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, n_workers=2, the pair
  returns: pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  rows of each pair: [((0, 1), 597, 0)]
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[gaussian, circular] transfer_entropy, n_workers=2, the two channels as two signals
  returns: 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, every pair of the two recordings
  returns: pair (0, 0): 0.0003 | p_value 1.0000 | trials [0.0008, 0.007, 0.0131, 0.0018]; pair (0, 1): 0.4436 | p_value 0.2000 | trials [0.004, 0.0022, 0.0027, 0.001]; pair (1, 0): 0.0024 | p_value 0.6000 | trials [0.0014, 0.0065, 0.0007, 0.0089]; pair (1, 1): 0.0050 | p_value 0.2000 | trials [0.0024, 0.0009, 0.002, 0.0015]
  rows of each pair: [((0, 0), 597, 0), ((0, 1), 597, 0), ((1, 0), 597, 0), ((1, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 16 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[gaussian, circular] transfer_entropy, the pair (1, 0) alone
  returns: pair (1, 0): 0.0024 | p_value 0.6000 | trials [0.0014, 0.0065, 0.0007, 0.0089]
  rows of each pair: [((1, 0), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[gaussian, circular] mi, window_size=5, the pair
  returns: pair (0, 1): 1.9696 | p_value 0.2000 | trials [0.2031, 0.1613, 0.1444, 0.1626]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian, circular] mi, window_size=5, the two channels as two signals
  returns: 1.9696 | p_value 0.2000 | trials [0.2031, 0.1613, 0.1444, 0.1626]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian, circular] conditional_mi, window_size=5, the pair
  returns: pair (0, 1): 2.0159 | p_value 0.2000 | trials [0.2279, 0.1682, 0.1555, 0.1648]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian, circular] conditional_mi, window_size=5, the two channels as two signals
  returns: 2.0159 | p_value 0.2000 | trials [0.2279, 0.1682, 0.1555, 0.1648]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

PART 2. Two recordings of 600 samples with a pause, history_window=3, four trials

[gaussian, circular] transfer_entropy, the pair
  returns: pair (0, 1): 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian, circular] transfer_entropy, the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian, block] transfer_entropy, the pair
  returns: pair (0, 1): 0.4454 | p_value 0.2000 | trials [0.0041, 0.0037, 0.0022, 0.0007]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows

[gaussian, block] transfer_entropy, the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0041, 0.0037, 0.0022, 0.0007]
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows
  SAME TRIALS

[ksg, circular] transfer_entropy, the pair
  returns: pair (0, 1): 0.3226 | p_value 0.2000 | trials [0.0111, 0.0243, 0.0, 0.0] | measured [0.0111, 0.0243, -0.0092, -0.0086]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[ksg, circular] transfer_entropy, the two channels as two signals
  returns: 0.3226 | p_value 0.2000 | trials [0.0111, 0.0243, 0.0, 0.0] | measured [0.0111, 0.0243, -0.0092, -0.0086]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[ksg, block] transfer_entropy, the pair
  returns: pair (0, 1): 0.3226 | p_value 0.2000 | trials [0.0172, 0.0, 0.0005, 0.012] | measured [0.0172, -0.0292, 0.0005, 0.012]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows

[ksg, block] transfer_entropy, the two channels as two signals
  returns: 0.3226 | p_value 0.2000 | trials [0.0172, 0.0, 0.0005, 0.012] | measured [0.0172, -0.0292, 0.0005, 0.012]
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows
  SAME TRIALS

[gaussian, circular] transfer_entropy, lag=2, the pair
  returns: pair (0, 1): 0.0002 | p_value 1.0000 | trials [0.0035, 0.0014, 0.0013, 0.0006]
  rows of each pair: [((0, 1), 590, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.

[gaussian, circular] transfer_entropy, lag=2, the two channels as two signals
  returns: 0.0002 | p_value 1.0000 | trials [0.0035, 0.0014, 0.0013, 0.0006]
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, lag=[0, 2], the pair
  returns: pair (0, 1): 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]; pair (0, 1): 0.0002 | p_value 1.0000 | trials [0.0035, 0.0014, 0.0013, 0.0006]
  rows of each pair: [((0, 1), 590, 0), ((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 8 plans of a trial
  a trial moves: 590 rows of X, each of shape (1, 3)
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.

[gaussian, circular] transfer_entropy, lag=[0, 2], the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]; 0.0002 | p_value 1.0000 | trials [0.0035, 0.0014, 0.0013, 0.0006]
  a trial moves: 590 rows of X, each of shape (1, 3)
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.
  SAME TRIALS

[gaussian, circular] conditional_transfer_entropy, the pair
  returns: pair (0, 1): 0.4488 | p_value 0.2000 | trials [0.0003, 0.0029, 0.0016, 0.0052]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian, circular] conditional_transfer_entropy, the two channels as two signals
  returns: 0.4488 | p_value 0.2000 | trials [0.0003, 0.0029, 0.0016, 0.0052]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, stride=2, the pair
  returns: pair (0, 1): 0.4888 | p_value 0.2000 | trials [0.0062, 0.0045, 0.0041, 0.0063]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian, circular] transfer_entropy, stride=2, the two channels as two signals
  returns: 0.4888 | p_value 0.2000 | trials [0.0062, 0.0045, 0.0041, 0.0063]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True, the pair
  returns: pair (0, 1): 0.4429 | p_value 0.2000 | trials [0.0019, 0.0012, 0.0003, 0.0012]; pair (0, 1): 0.4453 | p_value 0.2000 | trials [0.0024, 0.0056, 0.0021, 0.0036]
  rows of each pair: [((0, 1), 592, 0), ((0, 1), 596, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 8 plans of a trial
  a trial moves: 592 rows of X, each of shape (1, 2)
  a trial moves: 592 rows of X, each of shape (1, 4)
  says: Permutation(min_shift_fraction=0.1) shifts the 592 samples of `source` by 60 to 532 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 592 samples of `source` by 60 to 532 samples.

[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True, the two channels as two signals
  returns: 0.4429 | p_value 0.2000 | trials [0.0019, 0.0012, 0.0003, 0.0012]; 0.4453 | p_value 0.2000 | trials [0.0024, 0.0056, 0.0021, 0.0036]
  a trial moves: 592 rows of X, each of shape (1, 2)
  a trial moves: 592 rows of X, each of shape (1, 4)
  says: Permutation(min_shift_fraction=0.1) shifts the 592 samples of `source` by 60 to 532 samples.
  says: Permutation(min_shift_fraction=0.1) shifts the 592 samples of `source` by 60 to 532 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4), the pair
  returns: pair (0, 1): 0.4454 | p_value 0.2000 | trials [0.002, 0.0012, 0.0092, 0.0088]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.4) shifts the 594 samples of `source` by 238 to 356 samples.

[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4), the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.002, 0.0012, 0.0092, 0.0088]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.4) shifts the 594 samples of `source` by 238 to 356 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, both_directions=True, the pair
  returns: pair (0, 1): 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian, circular] transfer_entropy, both_directions=True, the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, n_workers=2, the pair
  returns: pair (0, 1): 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  rows of each pair: [((0, 1), 594, 0)]
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian, circular] transfer_entropy, n_workers=2, the two channels as two signals
  returns: 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, every pair of the two recordings
  returns: pair (0, 0): 0.0004 | p_value 1.0000 | trials [0.0024, 0.0051, 0.009, 0.0005]; pair (0, 1): 0.4454 | p_value 0.2000 | trials [0.0003, 0.0025, 0.0019, 0.0047]; pair (1, 0): 0.0022 | p_value 0.6000 | trials [0.0022, 0.0067, 0.0008, 0.0002]; pair (1, 1): 0.0052 | p_value 0.4000 | trials [0.0007, 0.0012, 0.0053, 0.0012]
  rows of each pair: [((0, 0), 594, 0), ((0, 1), 594, 0), ((1, 0), 594, 0), ((1, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 16 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian, circular] transfer_entropy, the pair (1, 0) alone
  returns: pair (1, 0): 0.0022 | p_value 0.6000 | trials [0.0022, 0.0067, 0.0008, 0.0002]
  rows of each pair: [((1, 0), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian, circular] mi, window_size=5, the pair
  returns: pair (0, 1): 1.9696 | p_value 0.2000 | trials [0.2031, 0.1613, 0.1444, 0.1626]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian, circular] mi, window_size=5, the two channels as two signals
  returns: 1.9696 | p_value 0.2000 | trials [0.2031, 0.1613, 0.1444, 0.1626]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian, circular] conditional_mi, window_size=5, the pair
  returns: pair (0, 1): 2.0159 | p_value 0.2000 | trials [0.2279, 0.1682, 0.1555, 0.1648]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian, circular] conditional_mi, window_size=5, the two channels as two signals
  returns: 2.0159 | p_value 0.2000 | trials [0.2279, 0.1682, 0.1555, 0.1648]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

PART 3. Other recordings and settings

[gaussian] transfer_entropy with a pause, rigorous=True, the pair
  returns: pair (0, 1): 0.4402 | p_value 0.3333 | trials [0.0, 0.0014] | measured [-0.0029, 0.0014]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 2 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian] transfer_entropy with a pause, rigorous=True, the two channels as two signals
  returns: 0.4402 | p_value 0.3333 | trials [0.0, 0.0014] | measured [-0.0029, 0.0014]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[a network of 3 epochs] transfer_entropy with a pause, the pair
  returns: pair (0, 1): 0.0016 | p_value 0.3333 | trials [0.0, 0.0] | measured [-0.0003, -0.0004]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 2 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[a network of 3 epochs] transfer_entropy with a pause, the two channels as two signals
  returns: 0.0016 | p_value 0.3333 | trials [0.0, 0.0] | measured [-0.0003, -0.0004]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[a network of 3 epochs] transfer_entropy with a pause, stride=2 and Training(use_random_window_offset=True), the pair
  returns: pair (0, 1): 0.0002 | p_value 0.3333 | trials [0.0, 0.0] | measured [-0.0002, -0.0001]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 2 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[a network of 3 epochs] transfer_entropy with a pause, stride=2 and Training(use_random_window_offset=True), the two channels as two signals
  returns: 0.0002 | p_value 0.3333 | trials [0.0, 0.0] | measured [-0.0002, -0.0001]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian, block] transfer_entropy with a pause, stride=2, the pair
  returns: pair (0, 1): 0.4888 | p_value 0.3333 | trials [0.0077, 0.0017]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 2 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows

[gaussian, block] transfer_entropy with a pause, stride=2, the two channels as two signals
  returns: 0.4888 | p_value 0.3333 | trials [0.0077, 0.0017]
  a trial moves: 594 rows of X, each of shape (1, 3), in blocks of 4 rows
  SAME TRIALS

[gaussian] transfer_entropy, a source at half the rate of the target, 'linear', the pair
  returns: pair (0, 1): 0.0014 | p_value 1.0000 | trials [0.006, 0.0048, 0.0049, 0.0017]
  rows of each pair: [((0, 1), 596, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 596 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.

[gaussian] transfer_entropy, a source at half the rate of the target, 'linear', the two channels as two signals
  returns: 0.0014 | p_value 1.0000 | trials [0.006, 0.0048, 0.0049, 0.0017]
  a trial moves: 596 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 596 samples of `source` by 60 to 536 samples.
  SAME TRIALS

[gaussian, circular] transfer_entropy, spike trains in bins of 1 s, the pair
  returns: pair (0, 1): 0.0352 | p_value 0.2000 | trials [0.0097, 0.0266, 0.0167, 0.0239]
  rows of each pair: [((0, 1), 97, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 97 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 97 samples of `source` by 10 to 87 samples.

[gaussian, circular] transfer_entropy, spike trains in bins of 1 s, the two channels as two signals
  returns: 0.0352 | p_value 0.2000 | trials [0.0097, 0.0266, 0.0167, 0.0239]
  a trial moves: 97 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 97 samples of `source` by 10 to 87 samples.
  SAME TRIALS

[gaussian, block] transfer_entropy, spike trains in bins of 1 s, the pair
  returns: pair (0, 1): 0.0352 | p_value 0.2000 | trials [0.0037, 0.0306, 0.0104, 0.022]
  rows of each pair: [((0, 1), 97, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 97 rows of X, each of shape (1, 3), in blocks of 4 rows

[gaussian, block] transfer_entropy, spike trains in bins of 1 s, the two channels as two signals
  returns: 0.0352 | p_value 0.2000 | trials [0.0037, 0.0306, 0.0104, 0.022]
  a trial moves: 97 rows of X, each of shape (1, 3), in blocks of 4 rows
  SAME TRIALS

[gaussian] transfer_entropy, arrays without time stamps, the pair
  returns: pair (0, 1): 0.0052 | p_value 0.6000 | trials [0.0021, 0.0129, 0.0018, 0.0089]
  rows of each pair: [((0, 1), 297, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 297 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 297 samples of `source` by 30 to 267 samples.

[gaussian] transfer_entropy, arrays without time stamps, the two channels as two signals
  returns: 0.0052 | p_value 0.6000 | trials [0.0021, 0.0129, 0.0018, 0.0089]
  a trial moves: 297 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 297 samples of `source` by 30 to 267 samples.
  SAME TRIALS

[gaussian] transfer_entropy, 12 samples and Permutation(min_shift_fraction=0.45), the pair
  returns: ValueError: Permutation(min_shift_fraction=0.45) leaves no circular shift of the 9 samples of `source`. A shift is drawn from 0.45 to 0.55 of the samples, here from 5 to 4 samples. No whole number of samples lies in that range. A smaller Permutation(min_shift_fraction=...) leaves room for a shift.
  rows of each pair: [((0, 1), 9, 0)]

[gaussian] transfer_entropy, 12 samples and Permutation(min_shift_fraction=0.45), the two channels as two signals
  returns: ValueError: Permutation(min_shift_fraction=0.45) leaves no circular shift of the 9 samples of `source`. A shift is drawn from 0.45 to 0.55 of the samples, here from 5 to 4 samples. No whole number of samples lies in that range. A smaller Permutation(min_shift_fraction=...) leaves room for a shift.
  BOTH CALLS STOP

PART 4. One recording of two channels, alone and as both signals, four trials

[gaussian] transfer_entropy, one recording on one clock, the pair (0, 1)
  returns: ValueError: permutation=True needs a second signal, because the null moves the source against the target. The pairs of the channels of one recording move together and leave no null to compute.

[gaussian] transfer_entropy, the recording on one clock as source and as target, the pair
  returns: pair (0, 1): 0.3273 | p_value 0.2000 | trials [0.0036, 0.0056, 0.0029, 0.0023]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.

[gaussian] transfer_entropy, the recording on one clock as source and as target, the two channels as two signals
  returns: 0.3273 | p_value 0.2000 | trials [0.0036, 0.0056, 0.0029, 0.0023]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[gaussian] mi, window_size=5, one recording on one clock, the pair (0, 1)
  returns: ValueError: permutation=True needs a second signal, because the null moves `x` against it. The pairs of the channels of one recording move together and leave no null to compute.

[gaussian] mi, window_size=5, the recording on one clock as x and as y, the pair
  returns: pair (0, 1): 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, the recording on one clock as x and as y, the two channels as two signals
  returns: 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian] transfer_entropy, one recording with a pause, the pair (0, 1)
  returns: ValueError: permutation=True needs a second signal, because the null moves the source against the target. The pairs of the channels of one recording move together and leave no null to compute.

[gaussian] transfer_entropy, the recording with a pause as source and as target, the pair
  returns: pair (0, 1): 0.3272 | p_value 0.2000 | trials [0.0058, 0.0116, 0.0012, 0.0024]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.

[gaussian] transfer_entropy, the recording with a pause as source and as target, the two channels as two signals
  returns: 0.3272 | p_value 0.2000 | trials [0.0058, 0.0116, 0.0012, 0.0024]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian] mi, window_size=5, one recording with a pause, the pair (0, 1)
  returns: ValueError: permutation=True needs a second signal, because the null moves `x` against it. The pairs of the channels of one recording move together and leave no null to compute.

[gaussian] mi, window_size=5, the recording with a pause as x and as y, the pair
  returns: pair (0, 1): 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, the recording with a pause as x and as y, the two channels as two signals
  returns: 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

PART 5. The pairs of one recording with the stop of the permutation test taken out, four trials

[gaussian] transfer_entropy, one recording on one clock, lag=0, the pair
  returns: pair (0, 1): 0.3273 | p_value 0.2000 | trials [0.0036, 0.0056, 0.0029, 0.0023]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `x` by 60 to 537 samples.

[gaussian] transfer_entropy, one recording on one clock, lag=0, the two channels as two signals
  returns: 0.3273 | p_value 0.2000 | trials [0.0036, 0.0056, 0.0029, 0.0023]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[gaussian] conditional_transfer_entropy, one recording on one clock, lag=0, the pair
  returns: pair (0, 1): 0.3286 | p_value 0.2000 | trials [0.0038, 0.0056, 0.0026, 0.0022]
  rows of each pair: [((0, 1), 597, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `x` by 60 to 537 samples.

[gaussian] conditional_transfer_entropy, one recording on one clock, lag=0, the two channels as two signals
  returns: 0.3286 | p_value 0.2000 | trials [0.0038, 0.0056, 0.0026, 0.0022]
  a trial moves: 597 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples.
  SAME TRIALS

[gaussian] mi, window_size=5, one recording on one clock, lag=0, the pair
  returns: pair (0, 1): 1.5763 | p_value 0.2000 | trials [1.3634, 1.5029, 1.5233, 1.3868]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, one recording on one clock, lag=0, the two channels as two signals
  returns: 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  OTHER TRIALS

[gaussian] conditional_mi, window_size=5, one recording on one clock, lag=0, the pair
  returns: pair (0, 1): 1.5737 | p_value 0.2000 | trials [1.32, 1.4909, 1.5302, 1.3971]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_mi, window_size=5, one recording on one clock, lag=0, the two channels as two signals
  returns: 1.5737 | p_value 0.2000 | trials [0.2506, 0.127, 0.0775, 0.1732]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  OTHER TRIALS

[gaussian] transfer_entropy, one recording on one clock, lag=2, the pair
  returns: pair (0, 1): 0.0004 | p_value 1.0000 | trials [0.0032, 0.0012, 0.0033, 0.0094]
  rows of each pair: [((0, 1), 595, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `x` by 60 to 535 samples.

[gaussian] transfer_entropy, one recording on one clock, lag=2, the two channels as two signals
  returns: 0.0004 | p_value 1.0000 | trials [0.0032, 0.0012, 0.0033, 0.0094]
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.
  SAME TRIALS

[gaussian] conditional_transfer_entropy, one recording on one clock, lag=2, the pair
  returns: pair (0, 1): 0.0005 | p_value 1.0000 | trials [0.0029, 0.001, 0.0034, 0.0097]
  rows of each pair: [((0, 1), 595, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `x` by 60 to 535 samples.

[gaussian] conditional_transfer_entropy, one recording on one clock, lag=2, the two channels as two signals
  returns: 0.0005 | p_value 1.0000 | trials [0.0029, 0.001, 0.0034, 0.0097]
  a trial moves: 595 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 595 samples of `source` by 60 to 535 samples.
  SAME TRIALS

[gaussian] mi, window_size=5, one recording on one clock, lag=2, the pair
  returns: pair (0, 1): 1.5578 | p_value 0.2000 | trials [0.1626, 0.1822, 0.1126, 0.1524]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, one recording on one clock, lag=2, the two channels as two signals
  returns: 1.5578 | p_value 0.2000 | trials [0.1626, 0.1822, 0.1126, 0.1524]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian] conditional_mi, window_size=5, one recording on one clock, lag=2, the pair
  returns: pair (0, 1): 1.5282 | p_value 0.2000 | trials [0.17, 0.1972, 0.1138, 0.1454]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_mi, window_size=5, one recording on one clock, lag=2, the two channels as two signals
  returns: 1.5282 | p_value 0.2000 | trials [0.17, 0.1972, 0.1138, 0.1454]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian] transfer_entropy, one recording with a pause, lag=0, the pair
  returns: pair (0, 1): 0.3272 | p_value 0.2000 | trials [0.0058, 0.0116, 0.0012, 0.0024]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `x` by 60 to 534 samples.

[gaussian] transfer_entropy, one recording with a pause, lag=0, the two channels as two signals
  returns: 0.3272 | p_value 0.2000 | trials [0.0058, 0.0116, 0.0012, 0.0024]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian] conditional_transfer_entropy, one recording with a pause, lag=0, the pair
  returns: pair (0, 1): 0.3285 | p_value 0.2000 | trials [0.0056, 0.0116, 0.0013, 0.0026]
  rows of each pair: [((0, 1), 594, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `x` by 60 to 534 samples.

[gaussian] conditional_transfer_entropy, one recording with a pause, lag=0, the two channels as two signals
  returns: 0.3285 | p_value 0.2000 | trials [0.0056, 0.0116, 0.0013, 0.0026]
  a trial moves: 594 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples.
  SAME TRIALS

[gaussian] mi, window_size=5, one recording with a pause, lag=0, the pair
  returns: pair (0, 1): 1.5763 | p_value 0.2000 | trials [1.3634, 1.5029, 1.5233, 1.3868]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, one recording with a pause, lag=0, the two channels as two signals
  returns: 1.5763 | p_value 0.2000 | trials [0.2044, 0.1071, 0.0846, 0.1795]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  OTHER TRIALS

[gaussian] conditional_mi, window_size=5, one recording with a pause, lag=0, the pair
  returns: pair (0, 1): 1.5737 | p_value 0.2000 | trials [1.32, 1.4909, 1.5302, 1.3971]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_mi, window_size=5, one recording with a pause, lag=0, the two channels as two signals
  returns: 1.5737 | p_value 0.2000 | trials [0.2506, 0.127, 0.0775, 0.1732]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  OTHER TRIALS

[gaussian] transfer_entropy, one recording with a pause, lag=2, the pair
  returns: pair (0, 1): 0.0005 | p_value 1.0000 | trials [0.0008, 0.008, 0.0032, 0.0009]
  rows of each pair: [((0, 1), 590, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `x` by 59 to 531 samples.

[gaussian] transfer_entropy, one recording with a pause, lag=2, the two channels as two signals
  returns: 0.0005 | p_value 1.0000 | trials [0.0008, 0.008, 0.0032, 0.0009]
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.
  SAME TRIALS

[gaussian] conditional_transfer_entropy, one recording with a pause, lag=2, the pair
  returns: pair (0, 1): 0.0005 | p_value 1.0000 | trials [0.0008, 0.0078, 0.0032, 0.0008]
  rows of each pair: [((0, 1), 590, 0)]
  rows of X of a trial that the observed value does not have: 0 in each of the 4 plans of a trial
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `x` by 59 to 531 samples.

[gaussian] conditional_transfer_entropy, one recording with a pause, lag=2, the two channels as two signals
  returns: 0.0005 | p_value 1.0000 | trials [0.0008, 0.0078, 0.0032, 0.0008]
  a trial moves: 590 rows of X, each of shape (1, 3)
  says: Permutation(min_shift_fraction=0.1) shifts the 590 samples of `source` by 59 to 531 samples.
  SAME TRIALS

[gaussian] mi, window_size=5, one recording with a pause, lag=2, the pair
  returns: pair (0, 1): 1.5692 | p_value 0.2000 | trials [0.1609, 0.1831, 0.1143, 0.1511]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] mi, window_size=5, one recording with a pause, lag=2, the two channels as two signals
  returns: 1.5692 | p_value 0.2000 | trials [0.1609, 0.1831, 0.1143, 0.1511]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS

[gaussian] conditional_mi, window_size=5, one recording with a pause, lag=2, the pair
  returns: pair (0, 1): 1.5337 | p_value 0.2000 | trials [0.1698, 0.2009, 0.1157, 0.1425]
  a trial moves: 600 rows of X, each of shape (2,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.

[gaussian] conditional_mi, window_size=5, one recording with a pause, lag=2, the two channels as two signals
  returns: 1.5337 | p_value 0.2000 | trials [0.1698, 0.2009, 0.1157, 0.1425]
  a trial moves: 600 rows of X, each of shape (1,)
  says: Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.
  SAME TRIALS
"""
import logging
import re
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi import engine
from neural_mi.analysis import pairwise, permutation

SEEN, MOVED, OBSERVED, OTHER, IN_TRIAL = [], [], set(), [], []
_original, _move, _trial = pairwise._plan_of_a_pair, permutation._move_stream, permutation._trial


def _traced(series, pair, cross, kind, params, ctx):
    plan, reverse, built = _original(series, pair, cross, kind, params, ctx)
    rows = plan.rows()['windows']
    without = int(sum(int(np.isnan(np.asarray(v)).any(axis=tuple(range(1, np.asarray(v).ndim))).sum())
                      for v in rows.values()))
    SEEN.append((pair, len(plan), without))
    of_x = [np.asarray(row).tobytes() for row in rows['x']]
    if IN_TRIAL:
        OTHER.append(sum(row not in OBSERVED for row in of_x))
    else:
        OBSERVED.update(of_x)
    return plan, reverse, built


def _traced_trial(args):
    IN_TRIAL.append(True)
    try:
        return _trial(args)
    finally:
        IN_TRIAL.pop()


def _traced_move(data, settings, shuffle_method, min_shift, block_rows, spikes):
    rows = data.shape[0] if hasattr(data, 'shape') else len(data)
    shape = tuple(data.shape[1:]) if hasattr(data, 'shape') else 'spike trains'
    MOVED.append((rows, shape, block_rows() if shuffle_method == 'block' and not spikes else None))
    return _move(data, settings, shuffle_method, min_shift, block_rows, spikes)


pairwise._plan_of_a_pair = _traced
permutation._move_stream = _traced_move
permutation._trial = _traced_trial


def run(label, function, *args, **kwargs):
    """One call: its estimate, its p_value, the values of its trials and what it says about the shift of X."""
    SEEN.clear()
    MOVED.clear()
    OBSERVED.clear()
    OTHER.clear()
    logger, lines = logging.getLogger('neural_mi'), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    trials = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = function(*args, show_progress=False, seed=1, **kwargs)
                frame = result.dataframe
                outcome = []
                for config, row in zip(frame['config_id'], frame.to_dict(orient='records')):
                    details = result.details[int(config)]
                    null, measured = details['null_distribution'], details['null_distribution_raw']
                    pair = tuple(int(row[k]) for k in ('channel_source', 'channel_target', 'channel_x', 'channel_y')
                                 if k in row)
                    if isinstance(null, dict):
                        null, measured = null[pair], measured[pair]
                    values, measured = [round(float(v), 4) for v in null], [round(float(v), 4) for v in measured]
                    outcome.append(f"{f'pair {pair}: ' if pair else ''}{row['estimate_mean']:.4f} | p_value "
                                   f"{row['p_value']:.4f} | trials {values}"
                                   + (f" | measured {measured}" if str(measured) != str(values) else ''))
                    trials = (trials or []) + values + measured
                outcome = '; '.join(outcome)
            except Exception as error:  # a refusal is a line of the output
                outcome = f"{type(error).__name__}: {' '.join(str(error).split())[:300]}"
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    print(f"\n{label}\n  returns: {outcome}")
    if SEEN:
        print(f"  rows of each pair: {sorted(set(SEEN))}")
    if OTHER:
        print(f"  rows of X of a trial that the observed value does not have: "
              f"{min(OTHER) if min(OTHER) == max(OTHER) else f'{min(OTHER)} to {max(OTHER)}'} in each of the "
              f"{len(OTHER)} plans of a trial")
    for rows, shape, block in sorted(set(MOVED), key=str):
        print(f"  a trial moves: {rows} rows of X, each of shape {shape}"
              + (f", in blocks of {block} {'row' if block == 1 else 'rows'}" if block is not None else ''))
    said = [' '.join(str(w.message).split()) for w in caught] + [' '.join(line.split()) for line in lines]
    for text in said:
        if re.search(r"shifts the [0-9]+ samples", text):
            print(f"  says: {text}")
        elif 'trials gave no value' in text or 'Permutation trial failed' in text or 'leaves no circular shift' in text:
            print(f"  says: {text[:150]}")
    return trials


def both(label, function, pair_form, two_form, **settings):
    """The call of a pair and the call of its two channels, and whether their trials have the same values."""
    of_pair = run(f"{label}, the pair", function, **pair_form, **settings)
    of_two = run(f"{label}, the two channels as two signals", function, **two_form, **settings)
    if of_pair is None or of_two is None:
        print(f"  {'BOTH CALLS STOP' if of_pair is None and of_two is None else 'ONE OF THE TWO CALLS STOPS'}")
        return
    same = len(of_pair) == len(of_two) and np.allclose(of_pair, of_two, equal_nan=True)
    print(f"  {'SAME TRIALS' if same else 'OTHER TRIALS'}")


_check = engine.check_requests


def _check_without_the_stop(analysis, model, output, sweep_grid, has_y, *rest, **named):
    """The check of a call that is told that a second signal is given, so that a permutation test of the pairs of
    one recording runs (part 5)."""
    return _check(analysis, model, output, sweep_grid, True, *rest, **named)


def signals(t, seed=3):
    """Two recordings of two channels on the time stamps ``t``. Channel 1 of the second follows channel 0 of the first
    by one sample. Returns the two recordings, the two channels of the pair as two signals and a third signal."""
    rng = np.random.default_rng(seed)
    first, second = rng.normal(size=(len(t), 2)), rng.normal(size=(len(t), 2))
    for i in range(1, len(t)):
        first[i] += 0.5 * first[i - 1]
    second[1:, 1] += 0.8 * first[:-1, 0]
    record = lambda values: nmi.Continuous(values, timestamps=t)
    return (record(first), record(second), record(first[:, [0]]), record(second[:, [1]]),
            record(np.random.default_rng(seed + 2).normal(size=(len(t), 1))))


if __name__ == '__main__':
    te, cte = nmi.transfer_entropy, nmi.conditional_transfer_entropy
    ksg, gaussian = nmi.Estimator('ksg', exclusion_window=0), nmi.Estimator('gaussian')
    clocks = {'on one clock': np.arange(600).astype(float),
              'with a pause': np.concatenate([np.arange(0, 300), np.arange(700, 1000)]).astype(float)}

    for part, (clock, t) in enumerate(clocks.items(), start=1):
        x, y, a, b, w = signals(t)
        print(f"\nPART {part}. Two recordings of 600 samples {clock}, history_window=3, four trials")
        for name, estimator in (('gaussian', gaussian), ('ksg', ksg)):
            for method in ('circular', 'block'):
                own = dict(history_window=3, estimator=estimator,
                           permutation=nmi.Permutation(n_permutations=4, shuffle_method=method))
                both(f"[{name}, {method}] transfer_entropy", te, dict(source=x, target=y, pairwise=[(0, 1)]),
                     dict(source=a, target=b), **own)
        own = dict(history_window=3, estimator=gaussian, permutation=nmi.Permutation(n_permutations=4))
        both("[gaussian, circular] transfer_entropy, lag=2", te, dict(source=x, target=y, pairwise=[(0, 1)]),
             dict(source=a, target=b), lag=2, **own)
        both("[gaussian, circular] transfer_entropy, lag=[0, 2]", te, dict(source=x, target=y, pairwise=[(0, 1)]),
             dict(source=a, target=b), lag=[0, 2], **own)
        both("[gaussian, circular] conditional_transfer_entropy", cte,
             dict(source=x, target=y, given=w, pairwise=[(0, 1)]), dict(source=a, target=b, given=w), **own)
        both("[gaussian, circular] transfer_entropy, stride=2", te, dict(source=x, target=y, pairwise=[(0, 1)]),
             dict(source=a, target=b), stride=2, **own)
        both("[gaussian, circular] transfer_entropy, history_window=[2, 4], equalize_rows=True", te,
             dict(source=x, target=y, pairwise=[(0, 1)]), dict(source=a, target=b),
             **{**own, 'history_window': [2, 4]}, equalize_rows=True)
        both("[gaussian, circular] transfer_entropy, Permutation(min_shift_fraction=0.4)", te,
             dict(source=x, target=y, pairwise=[(0, 1)]), dict(source=a, target=b),
             **{**own, 'permutation': nmi.Permutation(n_permutations=4, min_shift_fraction=0.4)})
        both("[gaussian, circular] transfer_entropy, both_directions=True", te,
             dict(source=x, target=y, pairwise=[(0, 1)]), dict(source=a, target=b), both_directions=True, **own)
        both("[gaussian, circular] transfer_entropy, n_workers=2", te, dict(source=x, target=y, pairwise=[(0, 1)]),
             dict(source=a, target=b), n_workers=2, **own)
        run("[gaussian, circular] transfer_entropy, every pair of the two recordings", te, source=x, target=y,
            pairwise=True, **own)
        run("[gaussian, circular] transfer_entropy, the pair (1, 0) alone", te, source=x, target=y,
            pairwise=[(1, 0)], **own)
        windows = dict(window_size=5, estimator=gaussian, permutation=nmi.Permutation(n_permutations=4))
        both("[gaussian, circular] mi, window_size=5", nmi.mi, dict(x=x, y=y, pairwise=[(0, 1)]), dict(x=a, y=b),
             **windows)
        both("[gaussian, circular] conditional_mi, window_size=5", nmi.conditional_mi,
             dict(x=x, y=y, given=w, pairwise=[(0, 1)]), dict(x=a, y=b, given=w), **windows)

    print("\nPART 3. Other recordings and settings")
    x, y, a, b, w = signals(clocks['with a pause'])
    own = dict(history_window=3, permutation=nmi.Permutation(n_permutations=2))
    both("[gaussian] transfer_entropy with a pause, rigorous=True", te, dict(source=x, target=y, pairwise=[(0, 1)]),
         dict(source=a, target=b), estimator=gaussian, rigorous=True, **own)
    network = dict(training=nmi.Training(max_epochs=3, batch_size=64),
                   model=nmi.Model(hidden_dim=16, embedding_dim=4, n_layers=1))
    both("[a network of 3 epochs] transfer_entropy with a pause", te, dict(source=x, target=y, pairwise=[(0, 1)]),
         dict(source=a, target=b), **network, **own)
    moving = dict(training=nmi.Training(max_epochs=3, batch_size=64, use_random_window_offset=True),
                  model=nmi.Model(hidden_dim=16, embedding_dim=4, n_layers=1))
    both("[a network of 3 epochs] transfer_entropy with a pause, stride=2 and "
         "Training(use_random_window_offset=True)", te, dict(source=x, target=y, pairwise=[(0, 1)]),
         dict(source=a, target=b), stride=2, **moving, **own)
    both("[gaussian, block] transfer_entropy with a pause, stride=2", te, dict(source=x, target=y, pairwise=[(0, 1)]),
         dict(source=a, target=b), stride=2, estimator=gaussian,
         **{**own, 'permutation': nmi.Permutation(n_permutations=2, shuffle_method='block')})
    own = dict(history_window=3, estimator=gaussian, permutation=nmi.Permutation(n_permutations=4))
    slow_t, fast_t = np.arange(0, 300, 1.0), np.arange(0, 300, 0.5)
    rng = np.random.default_rng(11)
    slow, fast = rng.normal(size=(len(slow_t), 2)), rng.normal(size=(len(fast_t), 2))
    both("[gaussian] transfer_entropy, a source at half the rate of the target, 'linear'", te,
         dict(source=nmi.Continuous(slow, timestamps=slow_t, interpolation_method='linear'),
              target=nmi.Continuous(fast, timestamps=fast_t), pairwise=[(0, 1)]),
         dict(source=nmi.Continuous(slow[:, [0]], timestamps=slow_t, interpolation_method='linear'),
              target=nmi.Continuous(fast[:, [1]], timestamps=fast_t)), **own)
    rng = np.random.default_rng(7)
    trains = [np.sort(np.concatenate([[0.0, 100.0], rng.uniform(0, 100, size=300)])) for _ in range(4)]
    for method in ('circular', 'block'):
        both(f"[gaussian, {method}] transfer_entropy, spike trains in bins of 1 s", te,
             dict(source=nmi.Spikes(trains[:2], bin_size=1.0), target=nmi.Spikes(trains[2:], bin_size=1.0),
                  pairwise=[(0, 1)]),
             dict(source=nmi.Spikes(trains[:1], bin_size=1.0), target=nmi.Spikes(trains[3:], bin_size=1.0)),
             **{**own, 'permutation': nmi.Permutation(n_permutations=4, shuffle_method=method)})
    plain_x, plain_y = np.random.default_rng(9).normal(size=(300, 2)), np.random.default_rng(10).normal(size=(300, 2))
    both("[gaussian] transfer_entropy, arrays without time stamps", te,
         dict(source=plain_x, target=plain_y, pairwise=[(0, 1)]),
         dict(source=plain_x[:, [0]], target=plain_y[:, [1]]), **own)
    short = np.random.default_rng(12).normal(size=(12, 2))
    both("[gaussian] transfer_entropy, 12 samples and Permutation(min_shift_fraction=0.45)", te,
         dict(source=short, target=short[::-1].copy(), pairwise=[(0, 1)]),
         dict(source=short[:, [0]], target=short[::-1][:, [1]].copy()),
         **{**own, 'permutation': nmi.Permutation(n_permutations=4, min_shift_fraction=0.45)})

    print("\nPART 4. One recording of two channels, alone and as both signals, four trials")
    for clock, t in clocks.items():
        values = np.random.default_rng(3).normal(size=(len(t), 2))
        values[1:, 1] += 0.8 * values[:-1, 0]
        one, first, second = (nmi.Continuous(v, timestamps=t) for v in (values, values[:, [0]], values[:, [1]]))
        own = dict(estimator=gaussian, permutation=nmi.Permutation(n_permutations=4))
        run(f"[gaussian] transfer_entropy, one recording {clock}, the pair (0, 1)", te, x=one, pairwise=[(0, 1)],
            history_window=3, **own)
        both(f"[gaussian] transfer_entropy, the recording {clock} as source and as target", te,
             dict(source=one, target=one, pairwise=[(0, 1)]), dict(source=first, target=second), history_window=3,
             **own)
        run(f"[gaussian] mi, window_size=5, one recording {clock}, the pair (0, 1)", nmi.mi, x=one, pairwise=[(0, 1)],
            window_size=5, **own)
        both(f"[gaussian] mi, window_size=5, the recording {clock} as x and as y", nmi.mi,
             dict(x=one, y=one, pairwise=[(0, 1)]), dict(x=first, y=second), window_size=5, **own)

    print("\nPART 5. The pairs of one recording with the stop of the permutation test taken out, four trials")
    engine.check_requests = _check_without_the_stop
    for clock, t in clocks.items():
        values = np.random.default_rng(3).normal(size=(len(t), 2))
        values[1:, 1] += 0.8 * values[:-1, 0]
        one, first, second = (nmi.Continuous(v, timestamps=t) for v in (values, values[:, [0]], values[:, [1]]))
        third = nmi.Continuous(np.random.default_rng(5).normal(size=(len(t), 1)), timestamps=t)
        own = dict(estimator=gaussian, permutation=nmi.Permutation(n_permutations=4))
        for lag in (0, 2):
            both(f"[gaussian] transfer_entropy, one recording {clock}, lag={lag}", te,
                 dict(x=one, pairwise=[(0, 1)]), dict(source=first, target=second), history_window=3, lag=lag, **own)
            both(f"[gaussian] conditional_transfer_entropy, one recording {clock}, lag={lag}", cte,
                 dict(x=one, given=third, pairwise=[(0, 1)]), dict(source=first, target=second, given=third),
                 history_window=3, lag=lag, **own)
            both(f"[gaussian] mi, window_size=5, one recording {clock}, lag={lag}", nmi.mi,
                 dict(x=one, pairwise=[(0, 1)]), dict(x=first, y=second), window_size=5, lag=lag, **own)
            both(f"[gaussian] conditional_mi, window_size=5, one recording {clock}, lag={lag}", nmi.conditional_mi,
                 dict(x=one, given=third, pairwise=[(0, 1)]), dict(x=first, y=second, given=third), window_size=5,
                 lag=lag, **own)
    engine.check_requests = _check
