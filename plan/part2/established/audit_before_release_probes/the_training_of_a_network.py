"""Which network does a training report, and what does a training say about its split, its scheduler and its batches?

The script follows seven entries of plan/part2/7_audit_before_release.md, R81, R82 and R84 to R88. Each of them is
about one training of a network.

- Part 1 calls coding_precision() with Evaluation(peak_fraction=...) at 1 and below 1. Below 1 the estimate can come
  from the network of an earlier epoch than the best one. The part prints the estimate of the clean data beside the
  row of each level of corruption. The row at level 0 scores the rows of the estimate without a corruption, so it
  must be the estimate (R81).
- Part 2 builds each scheduler of the learning rate and steps it as the trainer does, first with a held-out value
  that rises at every epoch and then with one that rises for 20 epochs and stays flat for 40. It also trains a
  network with each scheduler and prints the estimate and the learning rate after the last epoch. Three classes of
  ReduceLROnPlateau differ in what their constructor takes: every keyword, every keyword beside a mode of its own,
  and no keyword (R82).
- Part 3 asks the blocked split for more held-out blocks than fit into the rows. It counts the outcomes over a grid
  of row counts, shares of training rows, numbers of blocks and gaps, and prints a digest of every split whose
  blocks fit. Then it prints calls of mi() on each side of the bound and calls on windows whose blocks have no room.
  The last calls of the part ask both splits for a share of training rows that is less than one row (R84 and R177).
- Part 4 trains with decoders and prints the reported decoder_recon_loss beside the loss of the decoders of the best
  epoch and of the last epoch. The script records the decoders of each epoch for this (R85).
- Part 5 passes images to the three augmentations that depend on the shape of a row or on an odd size: the rotation,
  the crop and the blur. Each is called on each side of its bound, through mi() and directly. One call asks for the
  blur on rows that are no images (R86).
- Part 6 trains each estimator of a critic on data whose curve lies near the logarithm of the held-out rows. Only
  InfoNCE has a ceiling there. The part prints whether the call warns that the chosen epoch may be unreliable, with
  the rigorous correction whether the fit counts a value of gamma as saturated, and with dimensionality() whether
  the call warns about the ceiling. It also writes the thresholds of these warnings in calls of each estimator
  (R87).
- Part 7 splits windows at random that move each epoch, beside windows that stay and beside the blocked split. It
  also compares the count of rows that the warning of the random split names with two counts of its own: the rows
  within the reach that the blocked split reads, one step beyond the span, and the rows that a shift of whole
  samples reaches (R88).
- Part 8 trains each estimator of a critic with batch sizes that leave a last batch of one row and with batch sizes
  that leave a larger one. It trains InfoNCE with batch normalisation in both cases as well. The entry R80 is about
  these calls. It waits for the owner, so the step F-83 leaves them as they are.

Each line gives a call and what it returns or the error that stops it. A line "warns" below it gives a message of the
call. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_training_of_a_network.py

A copy of the script in a worktree of an earlier commit prints the lines of that commit.

OUTPUT_BEFORE (commit 2e14548, before step F-83)
PART 1. coding_precision() and the network of the reported estimate (R81)
  the signals: 1500 rows of four channels, y = x + 0.3 * noise. Each call trains one network for 40
  epochs and scores it on x rounded or with noise at six levels.
  infonce, peak_fraction=1.0, 'rounding'                     returns estimate 6.2130 bits, threshold 5.5917 | rows 0:6.2130 0.25:6.1461 0.5:5.8673 1:4.9441 1.5:3.3183 2:1.2624 3:0.0000 | coding_precision 1.0 | best epoch 36, conservative epoch None | the row at level 0 is the estimate: yes
  infonce, peak_fraction=1.0, 'noise'                        returns estimate 6.2130 bits, threshold 5.5917 | rows 0:6.2130 0.25:6.1202 0.5:5.8910 1:4.9625 1.5:3.4593 2:1.3642 3:0.0000 | coding_precision 1.0 | best epoch 36, conservative epoch None | the row at level 0 is the estimate: yes
  infonce, peak_fraction=0.8, 'rounding'                     returns estimate 4.9813 bits, threshold 4.4832 | rows 0:6.2130 0.25:6.1461 0.5:5.8673 1:4.9441 1.5:3.3183 2:1.2624 3:0.0000 | coding_precision 1.5 | best epoch 36, conservative epoch 18 | the row at level 0 is the estimate: NO
  infonce, peak_fraction=0.8, 'noise'                        returns estimate 4.9813 bits, threshold 4.4832 | rows 0:6.2130 0.25:6.1202 0.5:5.8910 1:4.9625 1.5:3.4593 2:1.3642 3:0.0000 | coding_precision 1.5 | best epoch 36, conservative epoch 18 | the row at level 0 is the estimate: NO
  infonce, peak_fraction=0.5, 'rounding'                     returns estimate 3.3848 bits, threshold 3.0463 | rows 0:6.2130 0.25:6.1461 0.5:5.8673 1:4.9441 1.5:3.3183 2:1.2624 3:0.0000 | coding_precision 2.0 | best epoch 36, conservative epoch 12 | the row at level 0 is the estimate: NO
  infonce, peak_fraction=0.5, 'noise'                        returns estimate 3.3848 bits, threshold 3.0463 | rows 0:6.2130 0.25:6.1202 0.5:5.8910 1:4.9625 1.5:3.4593 2:1.3642 3:0.0000 | coding_precision 2.0 | best epoch 36, conservative epoch 12 | the row at level 0 is the estimate: NO
  smile, peak_fraction=1.0, 'rounding'                       returns estimate 4.6829 bits, threshold 4.2146 | rows 0:4.6829 0.25:4.6516 0.5:4.5213 1:4.1220 1.5:3.4438 2:2.7031 3:1.5581 | coding_precision 1.0 | best epoch 38, conservative epoch None | the row at level 0 is the estimate: yes
  smile, peak_fraction=1.0, 'noise'                          returns estimate 4.6829 bits, threshold 4.2146 | rows 0:4.6829 0.25:4.6425 0.5:4.5400 1:4.1249 1.5:3.4569 2:2.5551 3:0.3444 | coding_precision 1.0 | best epoch 38, conservative epoch None | the row at level 0 is the estimate: yes
  smile, peak_fraction=0.8, 'rounding'                       returns estimate 3.9872 bits, threshold 3.5885 | rows 0:4.6829 0.25:4.6516 0.5:4.5213 1:4.1220 1.5:3.4438 2:2.7031 3:1.5581 | coding_precision 1.5 | best epoch 38, conservative epoch 21 | the row at level 0 is the estimate: NO
  smile, peak_fraction=0.8, 'noise'                          returns estimate 3.9872 bits, threshold 3.5885 | rows 0:4.6829 0.25:4.6425 0.5:4.5400 1:4.1249 1.5:3.4569 2:2.5551 3:0.3444 | coding_precision 1.5 | best epoch 38, conservative epoch 21 | the row at level 0 is the estimate: NO
  smile, peak_fraction=0.5, 'rounding'                       returns estimate 2.9029 bits, threshold 2.6126 | rows 0:4.6829 0.25:4.6516 0.5:4.5213 1:4.1220 1.5:3.4438 2:2.7031 3:1.5581 | coding_precision 3.0 | best epoch 38, conservative epoch 11 | the row at level 0 is the estimate: NO
  smile, peak_fraction=0.5, 'noise'                          returns estimate 2.9029 bits, threshold 2.6126 | rows 0:4.6829 0.25:4.6425 0.5:4.5400 1:4.1249 1.5:3.4569 2:2.5551 3:0.3444 | coding_precision 2.0 | best epoch 38, conservative epoch 11 | the row at level 0 is the estimate: NO
  peak_fraction=0.5, corrupted_signal='both'                 returns estimate 3.3848 bits, threshold 3.0463 | rows 0:6.2130 0.25:6.0710 0.5:5.6195 1:3.7714 1.5:0.6045 2:0.0000 3:0.0000 | coding_precision 1.5 | best epoch 36, conservative epoch 12 | the row at level 0 is the estimate: NO
  peak_fraction=0.5, epoch_selection_method='peak'           returns estimate 3.3848 bits, threshold 3.0463 | rows 0:6.3217 0.25:6.2426 0.5:5.9271 1:4.9061 1.5:3.1110 2:0.8045 3:0.0000 | coding_precision 2.0 | best epoch 39, conservative epoch 12 | the row at level 0 is the estimate: NO
  peak_fraction=0.5, Model(use_decoder=True)                 returns estimate 3.3477 bits, threshold 3.0130 | rows 0:6.2162 0.25:6.1458 0.5:5.8553 1:4.9251 1.5:3.2730 2:1.1887 3:0.0000 | coding_precision 2.0 | best epoch 36, conservative epoch 12 | the row at level 0 is the estimate: NO
  peak_fraction=0.5, Model(use_variational=True)             returns estimate 3.0171 bits, threshold 2.7153 | rows 0:6.0871 0.25:6.0082 0.5:5.7126 1:4.7848 1.5:3.1531 2:1.0737 3:0.0000 | coding_precision 2.0 | best epoch 39, conservative epoch 26 | the row at level 0 is the estimate: NO
  peak_fraction=0.5, Model(critic='concat')                  returns estimate 0.8472 bits, threshold 0.7624 | rows 0:1.8065 0.25:1.7974 0.5:1.7603 1:1.6612 1.5:1.5165 2:1.3928 3:1.3225 | coding_precision None | best epoch 39, conservative epoch 20 | the row at level 0 is the estimate: NO
  records of spikes: 300 windows of one second, the spike times of y follow those of x
  nmi.Spikes, peak_fraction=1.0, 'noise'                     returns estimate 0.6206 bits, threshold 0.5585 | rows 0:0.6206 0.01:0.6204 0.05:0.6208 0.3:0.6219 | coding_precision None | best epoch 23, conservative epoch None | the row at level 0 is the estimate: yes
  nmi.Spikes, peak_fraction=0.5, 'noise'                     returns estimate 0.3134 bits, threshold 0.2820 | rows 0:0.6206 0.01:0.6204 0.05:0.6208 0.3:0.6219 | coding_precision None | best epoch 23, conservative epoch 12 | the row at level 0 is the estimate: NO

PART 2. The scheduler of the learning rate (R82)
  the scheduler that the library builds and the learning rate after 60 epochs, from 1e-3. The trainer
  steps ReduceLROnPlateau with the held-out MI of the epoch. On a value that rises at every epoch a
  scheduler that follows the held-out MI keeps 1e-3. On a value that rises for 20 epochs and stays for
  40 it lowers the rate.
  scheduler=None                                                                   rising: no scheduler                               rising, then flat: no scheduler
  scheduler='plateau'                                                              rising: ReduceLROnPlateau, mode 'max': 1.0e-03     rising, then flat: ReduceLROnPlateau, mode 'max': 1.0e-06
  scheduler='plateau', scheduler_params={'mode': 'min'}                            rising: ReduceLROnPlateau, mode 'min': 1.0e-08     rising, then flat: ReduceLROnPlateau, mode 'min': 1.0e-08
  scheduler=ReduceLROnPlateau                                                      rising: ReduceLROnPlateau, mode 'min': 1.0e-08     rising, then flat: ReduceLROnPlateau, mode 'min': 1.0e-08
  scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'max'}                    rising: ReduceLROnPlateau, mode 'max': 1.0e-03     rising, then flat: ReduceLROnPlateau, mode 'max': 1.0e-06
  scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'min'}                    rising: ReduceLROnPlateau, mode 'min': 1.0e-08     rising, then flat: ReduceLROnPlateau, mode 'min': 1.0e-08
  scheduler=ReduceLROnPlateau, scheduler_params={'factor': 0.5, 'patience': 3}     rising: ReduceLROnPlateau, mode 'min': 6.1e-08     rising, then flat: ReduceLROnPlateau, mode 'min': 6.1e-08
  scheduler=a class of ReduceLROnPlateau                                           rising: PlateauOfTheCaller, mode 'min': 1.0e-08    rising, then flat: PlateauOfTheCaller, mode 'min': 1.0e-08
  scheduler=a class of it that forwards every keyword                              rising: PlateauThatForwards, mode 'min': 1.0e-08   rising, then flat: PlateauThatForwards, mode 'min': 1.0e-08
  scheduler=a class of it that sets mode='max' itself                              rising: PlateauThatSetsItsMode, mode 'max': 1.0e-03 rising, then flat: PlateauThatSetsItsMode, mode 'max': 1.0e-06
  scheduler=a class of it that takes no keyword and sets no mode                   rising: PlateauWithoutKeywords, mode 'min': 3.1e-05 rising, then flat: PlateauWithoutKeywords, mode 'min': 3.1e-05
  scheduler='step', scheduler_params={'step_size': 20}                             rising: StepLR: 1.0e-06                            rising, then flat: StepLR: 1.0e-06
  scheduler=StepLR, scheduler_params={'step_size': 20}                             rising: StepLR: 1.0e-06                            rising, then flat: StepLR: 1.0e-06
  scheduler='cosine'                                                               rising: CosineAnnealingLR: 0.0e+00                 rising, then flat: CosineAnnealingLR: 0.0e+00
  scheduler=CosineAnnealingLR, scheduler_params={'T_max': 60}                      rising: CosineAnnealingLR: 0.0e+00                 rising, then flat: CosineAnnealingLR: 0.0e+00
  scheduler='cosine_warmup'                                                        rising: SequentialLR: 0.0e+00                      rising, then flat: SequentialLR: 0.0e+00
  scheduler=ExponentialLR, scheduler_params={'gamma': 0.9}                         rising: ExponentialLR: 1.8e-06                     rising, then flat: ExponentialLR: 1.8e-06
  mi(x, y) on 1200 rows with Training(max_epochs=60, patience=60) and each scheduler
  scheduler=None                                                                   returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler='plateau'                                                              returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler='plateau', scheduler_params={'mode': 'min'}                            returns 2.121825 bits, learning rate after the last epoch 5.0e-09
  scheduler=ReduceLROnPlateau                                                      returns 2.121825 bits, learning rate after the last epoch 5.0e-09
  scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'max'}                    returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'min'}                    returns 2.121825 bits, learning rate after the last epoch 5.0e-09
  scheduler=ReduceLROnPlateau, scheduler_params={'factor': 0.5, 'patience': 3}     returns 1.486082 bits, learning rate after the last epoch 3.1e-08
  scheduler=a class of ReduceLROnPlateau                                           returns 2.121825 bits, learning rate after the last epoch 5.0e-09
  scheduler=a class of it that forwards every keyword                              returns 2.121825 bits, learning rate after the last epoch 5.0e-09
  scheduler=a class of it that sets mode='max' itself                              returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler=a class of it that takes no keyword and sets no mode                   returns 3.045073 bits, learning rate after the last epoch 1.6e-05
  scheduler='step', scheduler_params={'step_size': 20}                             returns 3.022642 bits, learning rate after the last epoch 5.0e-07
  scheduler=StepLR, scheduler_params={'step_size': 20}                             returns 3.022642 bits, learning rate after the last epoch 5.0e-07
  scheduler='cosine'                                                               returns 3.222111 bits, learning rate after the last epoch 0.0e+00
  scheduler=CosineAnnealingLR, scheduler_params={'T_max': 60}                      returns 3.222111 bits, learning rate after the last epoch 0.0e+00
  scheduler='cosine_warmup'                                                        returns 3.245887 bits, learning rate after the last epoch 0.0e+00
  scheduler=ExponentialLR, scheduler_params={'gamma': 0.9}                         returns 1.734883 bits, learning rate after the last epoch 9.0e-07

PART 3. A blocked split whose blocks do not fit (R84)
  create_blocked_split(n, train_fraction, n_test_blocks, gap_fraction) for n from 2 to 60, five shares of
  training rows, eight numbers of blocks and two gaps. The starts of k blocks of b rows lie at least
  b + 1 rows apart, so the blocks fit when n is at least k * (b + 1). When the share of training rows is
  less than one row, every row is held out.
  every row is held out: 12 combinations give the error 'a must be greater than 0 unless no samples are taken'
  every row is held out: 28 combinations give the error of numpy
  every row is held out: 136 combinations give the warning about the blocks and no training row
  the blocks do not fit: 1030 combinations give the error of numpy
  the blocks fit: 3086 combinations give blocks
  the blocks fit: 428 combinations give the refusal of the library that no row is left to train on
  digest of every split whose blocks fit: 7dbfdb8eda98a0ff
  mi(x, y) on 100 rows with Split(train_fraction=0.2, n_test_blocks=k): 80 rows are held out. Five
  blocks of 16 rows need 85 rows and fit. 40 blocks of two rows need 120 rows. 50 blocks of one row need
  100 rows and fit. 51 blocks need 102 rows.
  Split(train_fraction=0.2, n_test_blocks=5, split_gap_fraction=0.0) returns 0.003635 bits
  Split(train_fraction=0.2, n_test_blocks=40, split_gap_fraction=0.0) ValueError: Cannot take a larger sample than population when 'replace=False'
  Split(train_fraction=0.2, n_test_blocks=50, split_gap_fraction=0.0) returns 0.003626 bits
  Split(train_fraction=0.2, n_test_blocks=51, split_gap_fraction=0.0) ValueError: Cannot take a larger sample than population when 'replace=False'
  Split(train_fraction=0.2, n_test_blocks=60, split_gap_fraction=0.0) ValueError: Cannot take a larger sample than population when 'replace=False'
  Split(train_fraction=0.2, n_test_blocks=60)                      ValueError: Cannot take a larger sample than population when 'replace=False'
  Split(train_fraction=0.2, n_test_blocks=80, split_gap_fraction=0.0) ValueError: Cannot take a larger sample than population when 'replace=False'
  Split(train_fraction=0.2, n_test_blocks=200, split_gap_fraction=0.0) ValueError: Cannot take a larger sample than population when 'replace=False'
  mi(x, y) on 30 rows with Split(train_fraction=0.5, n_test_blocks=k, split_gap_fraction=0.0)
  Split(train_fraction=0.5, n_test_blocks=7, split_gap_fraction=0.0) returns 0.004768 bits
  Split(train_fraction=0.5, n_test_blocks=8, split_gap_fraction=0.0) returns 0.004685 bits
  Split(train_fraction=0.5, n_test_blocks=15, split_gap_fraction=0.0) returns 0.004210 bits
  Split(train_fraction=0.5, n_test_blocks=30, split_gap_fraction=0.0) returns 0.004210 bits
  mi(x, y, window_size=...) on 1000 samples with Split(train_fraction=0.2, n_test_blocks=501). The blocks
  have no room in the rows of any of these calls. Windows share samples when they overlap or move.
  window_size=10                                                   ValueError: Cannot take a larger sample than population when 'replace=False'
  window_size=10, use_random_window_offset=False                   ValueError: Cannot take a larger sample than population when 'replace=False'
  window_size=10, step_size=5                                      ValueError: Cannot take a larger sample than population when 'replace=False'
  window_size=10, step_size=5, use_random_window_offset=False      ValueError: Cannot take a larger sample than population when 'replace=False'
  window_size=1                                                    ValueError: Cannot take a larger sample than population when 'replace=False'
      warns: Training(use_random_window_offset=True) has no effect here. No time inside one step of 1 but 0 is a whole number of the periods of every signal that the call reads by its samples, so the rows do not move. An interpolation reads a signal at any time, as in nmi.Continuous(data, interpolation_method='linear'), and lets the rows move.
  Calls on few rows with Split(split_method=..., train_fraction=...). A share of less than one row leaves
  no row to train on. 0.067 of 15 rows is 1.005 rows.
  mi, 15 rows, 'blocked', train_fraction=0.05                      ValueError: a must be greater than 0 unless no samples are taken
  mi, 15 rows, 'blocked', train_fraction=0.066                     ValueError: a must be greater than 0 unless no samples are taken
  mi, 15 rows, 'blocked', train_fraction=0.067                     ValueError: Split(split_gap_fraction=0.5) leaves a gap of 1 rows on each side of each of the 5 held-out blocks of 2 rows. The gaps and the blocks cover all 15 rows, so no row is left to train on. A smaller Split(split_gap_fraction=...) or Split(n_test_blocks=...) leaves training rows.
      warns: The network trains on 0 of the 1 rows that are not held out (0%), below Evaluation(warn_retained_window_fraction_below=0.5). The gaps of the blocked split leave out 1 of the 15 rows, 1 on each side of every held-out block. A small
  mi, 1 row, 'blocked', train_fraction=0.9                         RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any value and is ambiguous
      warns: Only 1 row reaches the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shar
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
      warns: The signal `x` has constant channel(s) [0, 1, 2]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
      warns: The signal `y` has constant channel(s) [0, 1, 2]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
  conditional_mi, 15 rows, 'blocked', train_fraction=0.05          ValueError: a must be greater than 0 unless no samples are taken
  coding_precision, 15 rows, 'blocked', train_fraction=0.05        ValueError: a must be greater than 0 unless no samples are taken
  dimensionality, 15 rows, 'blocked', train_fraction=0.05          ValueError: a must be greater than 0 unless no samples are taken
  dimensionality, 300 rows, 'blocked', train_fraction=0.001        ValueError: a must be greater than 0 unless no samples are taken
  mi with KSG, 15 rows, 'blocked', train_fraction=0.05             returns 0.462619 bits
      warns: These settings have no effect in this call and are ignored: Split(split_method=...) and Split(train_fraction=...) (Estimator('ksg') trains no network and estimates on every row).
  mi, 15 rows, 'random', train_fraction=0.05                       RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any value and is ambiguous
  mi, 15 rows, 'random', train_fraction=0.066                      RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any value and is ambiguous
  mi, 15 rows, 'random', train_fraction=0.067                      returns 0.000000 bits
  mi, 1 row, 'random', train_fraction=0.9                          RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any value and is ambiguous
      warns: Only 1 row reaches the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shar
      warns: The signal `x` has constant channel(s) [0, 1, 2]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
      warns: The signal `y` has constant channel(s) [0, 1, 2]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
  conditional_mi, 15 rows, 'random', train_fraction=0.05           RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any value and is ambiguous
  coding_precision, 15 rows, 'random', train_fraction=0.05         RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any value and is ambiguous
  dimensionality, 15 rows, 'random', train_fraction=0.05           ValueError: The fits of dimensionality() read 15 rows, too few to hold out rows and to train on the others.
  dimensionality, 300 rows, 'random', train_fraction=0.001         ValueError: The fits of dimensionality() read 300 rows, too few to hold out rows and to train on the others.
  mi with KSG, 15 rows, 'random', train_fraction=0.05              returns 0.462619 bits
      warns: These settings have no effect in this call and are ignored: Split(split_method=...) and Split(train_fraction=...) (Estimator('ksg') trains no network and estimates on every row).

PART 4. The reconstruction loss of the decoders (R85)
  the signals: 300 rows, x of ten channels and y = the first three of x + 0.5 * noise. Each line gives
  the estimate, the reported loss, the loss with the decoders of the best epoch and the loss with the
  decoders of the last epoch.
  the default weight of the reconstruction (0.001)               returns 3.293703 bits | decoder_recon_loss 0.000676 | best epoch 15 of 80: 0.000486 | last epoch: 0.000676
  reconstruction_weight=1.0                                      returns 3.354101 bits | decoder_recon_loss 0.387025 | best epoch 19 of 80: 0.075923 | last epoch: 0.387025
  reconstruction_weight=1.0, learning_rate=2e-2, 60 epochs       returns 3.143851 bits | decoder_recon_loss 0.585188 | best epoch 9 of 60: 0.279115 | last epoch: 0.585188
  reconstruction_weight=1.0, peak_fraction=0.5                   returns 1.654320 bits | decoder_recon_loss 0.387025 | best epoch 19 of 80: 0.075923 | last epoch: 0.387025 | conservative epoch 8
  reconstruction_weight=1.0, epoch_selection_method='peak'       returns 3.521982 bits | decoder_recon_loss 0.357159 | best epoch 22 of 80: 0.067802 | last epoch: 0.357159
  reconstruction_weight=1.0, use_variational=True                returns 3.308302 bits | decoder_recon_loss 792.721420 | best epoch 32 of 80: 675.524790 | last epoch: 792.721420
  reconstruction_weight=1.0, Estimator('smile')                  returns 3.046036 bits | decoder_recon_loss 0.080204 | best epoch 55 of 80: 0.020684 | last epoch: 0.080204
  reconstruction_weight=1.0, 10 epochs (the best epoch is late)  returns 1.853036 bits | decoder_recon_loss 0.250514 | best epoch 9 of 10: 0.250514 | last epoch: 0.250514
  reconstruction_weight=1.0, encoder='cnn', 600 windows of 5     returns 7.767790 bits | decoder_recon_loss 0.677705 | best epoch 10 of 40: 0.715444 | last epoch: 0.677705
      warns: The held-out MI (... bits) is near its ceiling of log(60) = 5.9069 bits. InfoNCE cannot give more than this when each evaluation scores 60 held-out rows. The value is above Evaluation(warn_ceiling_fraction_above=0.85) of the ceili
  conditional_mi(x, y, given=z), reconstruction_weight=1.0       returns 3.401237 bits | decoder_recon_loss 0.391095 | best epoch 17 of 40: 0.372231 | last epoch: 0.391095 || decoder_recon_loss 0.640372 | best epoch 2 of 40: 0.855402 | last epoch: 0.640372

PART 5. The rotation, the crop and the blur of images (R86)
  mi(images, y) with Model(encoder='cnn2d', encoder_y='mlp') and an augmentation of the images. The
  images have 300 rows of one channel. Each call trains for 10 epochs.
  no augmentation, images of 6 by 10                             returns 0.106130 bits
  random_rotation_90=True, images of 6 by 10                     RuntimeError: shape mismatch: value tensor of shape [14, 1, 10, 6] cannot be broadcast to indexing result of shape [14, 1, 6, 10]
  random_rotation_90=True, images of 6 by 6                      returns 0.257539 bits
  random_rotation_90=True, images of 4 by 4                      returns 0.452152 bits
  random_crop=True (padding 4), images of 4 by 4                 RuntimeError: Argument #4: Padding size should be less than the corresponding input dimension, but got: padding (4, 4) at dimension 3 of input [64, 1, 4, 4]
  random_crop={'padding': 3}, images of 4 by 4                   returns 0.414234 bits
  random_crop={'padding': 0}, images of 6 by 10                  returns 0.112045 bits
  random_crop={'padding': 4}, images of 6 by 10                  returns 0.118525 bits
  random_crop={'padding': 5}, images of 6 by 10                  returns 0.110072 bits
  random_crop={'padding': 6}, images of 6 by 10                  RuntimeError: Argument #6: Padding size should be less than the corresponding input dimension, but got: padding (6, 6) at dimension 2 of input [64, 1, 6, 10]
  random_crop={'padding': 10}, images of 6 by 10                 RuntimeError: Argument #4: Padding size should be less than the corresponding input dimension, but got: padding (10, 10) at dimension 3 of input [64, 1, 6, 10]
  gaussian_blur=True (kernel_size 3), images of 6 by 10          returns 0.144652 bits
  gaussian_blur={'kernel_size': 1}, images of 6 by 10            returns 0.106146 bits
  gaussian_blur={'kernel_size': 2}, images of 6 by 10            returns 0.144652 bits
  gaussian_blur={'kernel_size': 3}, images of 6 by 10            returns 0.144652 bits
  gaussian_blur={'kernel_size': 4}, images of 6 by 10            returns 0.304861 bits
  gaussian_blur={'kernel_size': 5}, images of 6 by 10            returns 0.304861 bits
  gaussian_blur={'kernel_size': 6}, images of 6 by 10            returns 0.315042 bits
  augmentation_params with gaussian_blur={'kernel_size': 4}      returns 0.304861 bits
      warns: The spatial augmentations 'gaussian_blur' need rows of shape (N, C, H, W). The rows have 3 axes, so the spatial augmentations are skipped.
  augmentation_params with random_rotation_90=True, 6 by 6       returns 0.257539 bits
      warns: The spatial augmentations 'random_rotation_90' need rows of shape (N, C, H, W). The rows have 3 axes, so the spatial augmentations are skipped.
  gaussian_blur={'kernel_size': 4}, rows of 4 channels, no images returns 0.063897 bits
      warns: The spatial augmentations 'gaussian_blur' need rows of shape (N, C, H, W). The rows have 3 axes, so the spatial augmentations are skipped.
  apply_augmentations(batch, {...}) on a batch of 8 rows of two channels
  random_rotation_90 on rows of 5 by 5                           returns a batch of shape (8, 2, 5, 5)
  random_rotation_90 on rows of 6 by 10                          RuntimeError: shape mismatch: value tensor of shape [2, 10, 6] cannot be broadcast to indexing result of shape [1, 2, 6, 10]
  random_rotation_90 on rows of 10 by 6                          RuntimeError: shape mismatch: value tensor of shape [2, 6, 10] cannot be broadcast to indexing result of shape [1, 2, 10, 6]
  random_rotation_90 on rows of 1 by 1                           returns a batch of shape (8, 2, 1, 1)
  random_rotation_90 on rows of 1 by 3                           RuntimeError: shape mismatch: value tensor of shape [2, 3, 1] cannot be broadcast to indexing result of shape [1, 2, 1, 3]
  random_crop with padding 3 on rows of 4 by 4                   returns a batch of shape (8, 2, 4, 4)
  random_crop with padding 4 on rows of 4 by 4                   RuntimeError: Argument #4: Padding size should be less than the corresponding input dimension, but got: padding (4, 4) at dimension 3 of input [8, 2, 4, 4]
  random_crop with padding 5 on rows of 6 by 10                  returns a batch of shape (8, 2, 6, 10)
  random_crop with padding 6 on rows of 6 by 10                  RuntimeError: Argument #6: Padding size should be less than the corresponding input dimension, but got: padding (6, 6) at dimension 2 of input [8, 2, 6, 10]
  random_crop with padding 5 on rows of 10 by 6                  returns a batch of shape (8, 2, 10, 6)
  random_crop with padding 6 on rows of 10 by 6                  RuntimeError: Argument #4: Padding size should be less than the corresponding input dimension, but got: padding (6, 6) at dimension 3 of input [8, 2, 10, 6]
  gaussian_blur with kernel_size 2 on rows of 6 by 10            returns a batch of shape (8, 2, 6, 10), equal to the batch of {'gaussian_blur': {'kernel_size': 3}}: True
  gaussian_blur with kernel_size 4 on rows of 6 by 10            returns a batch of shape (8, 2, 6, 10), equal to the batch of {'gaussian_blur': {'kernel_size': 5}}: True
  gaussian_blur with kernel_size 6 on rows of 6 by 10            returns a batch of shape (8, 2, 6, 10), equal to the batch of {'gaussian_blur': {'kernel_size': 7}}: True

PART 6. The ceiling of InfoNCE and the estimators without it (R87)
  mi(x, y) on 400 rows of eight channels with y = x + 0.01 * noise, 150 epochs at a learning rate of
  0.005. Each evaluation scores 40 held-out rows, and log(40) is 5.322 bits. InfoNCE cannot give more
  than this value. The other three estimators can.
  Estimator('infonce'), epoch_selection_method='plateau_start' returns 8.319 bits, held-out MI 5.320 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.920
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(40) = 5.3219 bits. InfoNCE cannot give more than this when each evaluation scores 40 held-out rows. The value is above Evaluation(warn_c
  Estimator('infonce'), epoch_selection_method='peak'        returns 8.319 bits, held-out MI 5.320 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.920
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(40) = 5.3219 bits. InfoNCE cannot give more than this when each evaluation scores 40 held-out rows. The value is above Evaluation(warn_c
  Estimator('smile'), epoch_selection_method='plateau_start' returns 21.777 bits, held-out MI 21.425 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.947
      warns: The chosen epoch may be unreliable. 95% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
  Estimator('smile'), epoch_selection_method='peak'          returns 32.089 bits, held-out MI 28.020 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.947
      warns: The chosen epoch may be unreliable. 95% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
  Estimator('tuba'), epoch_selection_method='plateau_start'  returns 8.021 bits, held-out MI 8.230 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.647
      warns: The chosen epoch may be unreliable. 65% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
  Estimator('tuba'), epoch_selection_method='peak'           returns 8.172 bits, held-out MI 8.275 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.647
      warns: The chosen epoch may be unreliable. 65% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
  Estimator('nwj'), epoch_selection_method='plateau_start'   returns 5.795 bits, held-out MI 5.908 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.267
  Estimator('nwj'), epoch_selection_method='peak'            returns 4.656 bits, held-out MI 6.310 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.267
  the same data with Evaluation(warn_saturated_epoch_fraction_above=0.0), a share that every curve
  with one epoch near the ceiling exceeds
  Estimator('infonce')                                       returns 8.319 bits, held-out MI 5.320 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.920
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(40) = 5.3219 bits. InfoNCE cannot give more than this when each evaluation scores 40 held-out rows. The value is above Evaluation(warn_c
  Estimator('smile')                                         returns 21.777 bits, held-out MI 21.425 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.947
      warns: The chosen epoch may be unreliable. 95% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
  the rigorous correction on 1200 rows of four channels with y = x + 0.1 * noise, 100 epochs. A rung is
  saturated when its value lies above 0.85 of the ceiling of InfoNCE on its training rows.
  mi(x, y, rigorous=...), Estimator('infonce')               returns 9.426 bits, is_reliable False, is_linear True, has_high_leverage False, saturated_gammas [1, 2, 3], saturation of each gamma 1:0.90 2:0.94 3:0.95 4:0.97
      warns: Fit for this call: the fit is unreliable: gamma=[1, 2, 3] used in the fit are ceiling-saturated.
      warns: Fit for this call: the mean train_ceiling_fraction of the rungs at gamma=[1, 2, 3] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolation anchored on
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(120) = 6.9069 bits. InfoNCE cannot give more than this when each evaluation scores 120 held-out rows. The value is above Evaluation(warn
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  mi(x, y, rigorous=...), Estimator('smile')                 returns 9.283 bits, is_reliable False, is_linear True, has_high_leverage False, saturated_gammas [1, 2, 3, 4], saturation of each gamma 1:0.91 2:0.88 3:0.91 4:0.92
      warns: Fit for this call: the fit is unreliable: gamma=[1, 2, 3, 4] used in the fit are ceiling-saturated.
      warns: Fit for this call: the mean train_ceiling_fraction of the rungs at gamma=[1, 2, 3, 4] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolation anchored
      warns: The chosen epoch may be unreliable. 84% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  mi(x, y, rigorous=...), Estimator('tuba')                  returns 4.709 bits, is_reliable True, is_linear True, has_high_leverage False, saturated_gammas [], saturation of each gamma 1:0.48 2:0.54 3:0.52 4:0.62
      warns: Fit for this call: 1 of 10 rungs of the gamma ladder did not resolve and are left out of the fit (gamma 3: 1 of 3). A rung does not resolve when the held-out curve of its network, or of the
      warns: The chosen epoch may be unreliable. 59% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  mi(x, y, rigorous=...), Estimator('nwj')                   returns 5.496 bits, is_reliable True, is_linear True, has_high_leverage False, saturated_gammas [], saturation of each gamma 1:0.55 2:0.56 3:0.54 4:0.62
      warns: Fit for this call: 1 of 10 rungs of the gamma ladder did not resolve and are left out of the fit (gamma 3: 1 of 3). A rung does not resolve when the held-out curve of its network, or of the
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  conditional_mi(x, y, given=z, rigorous=...), Estimator('infonce') returns 8.164 bits, is_reliable False, is_linear False, has_high_leverage False, saturated_gammas [2, 3], saturation of each gamma 1:0.81 2:0.92 3:0.95 4:0.95
      warns: Fit for this call: the fit is unreliable. No linear region was found down to Rigorous(min_fit_points=3). The fit uses gamma=[1, 2, 3] without having satisfied the curvature criterion.
      warns: Fit for this call: the fit is unreliable: gamma=[2, 3] used in the fit are ceiling-saturated.
      warns: Fit for this call: the mean train_ceiling_fraction of the rungs at gamma=[2, 3] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolation anchored on sat
      warns: The chosen epoch may be unreliable. 94% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(120) = 6.9069 bits. InfoNCE cannot give more than this when each evaluation scores 120 held-out rows. The value is above Evaluation(warn
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  conditional_mi(x, y, given=z, rigorous=...), Estimator('smile') returns 11.314 bits, is_reliable False, is_linear True, has_high_leverage False, saturated_gammas [1, 2], saturation of each gamma 1:1.02 2:0.92 3:0.83 4:0.75
      warns: Fit for this call: the fit is unreliable: gamma=[1, 2] used in the fit are ceiling-saturated.
      warns: Fit for this call: the mean train_ceiling_fraction of the rungs at gamma=[1, 2] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolation anchored on sat
      warns: The chosen epoch may be unreliable. 86% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  mi(x, y, rigorous=..., sweep_grid={'estimator': [...]})    returns 9.426 bits, is_reliable False, is_linear True, has_high_leverage False, saturated_gammas [1, 2, 3], saturation of each gamma 1:0.90 2:0.94 3:0.95 4:0.97 || 9.283 bits, is_reliable False, is_linear True, has_high_leverage False, saturated_gammas [1, 2, 3, 4], saturation of each gamma 1:0.91 2:0.88 3:0.91 4:0.92
      warns: Fit for {'estimator': 'infonce'}: the fit is unreliable: gamma=[1, 2, 3] used in the fit are ceiling-saturated.
      warns: Fit for {'estimator': 'infonce'}: the mean train_ceiling_fraction of the rungs at gamma=[1, 2, 3] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolati
      warns: Fit for {'estimator': 'smile'}: the fit is unreliable: gamma=[1, 2, 3, 4] used in the fit are ceiling-saturated.
      warns: Fit for {'estimator': 'smile'}: the mean train_ceiling_fraction of the rungs at gamma=[1, 2, 3, 4] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolat
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(120) = 6.9069 bits. InfoNCE cannot give more than this when each evaluation scores 120 held-out rows. The value is above Evaluation(warn
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  dimensionality(x, y) on 600 rows of six channels that share three directions, 60 epochs
  dimensionality(x, y), Estimator('infonce')                 returns dimension_at_most 3
      warns: Dimensionality: the reference fits' MI (... bits) is near its evaluation ceiling (5.907 bits, the log of the held-out rows that one evaluation scores). The ceiling may have set the plateau.
      warns: Dimensionality: the reported dimension of split(s) [0] is among the last 2 values of the grid, so fewer than dimensionality(confirm_steps=3) values in a row confirm it. Pass dimensionality(e
      warns: The chosen epoch may be unreliable. 83% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(60) = 5.9069 bits. InfoNCE cannot give more than this when each evaluation scores 60 held-out rows. The value is above Evaluation(warn_c
  dimensionality(x, y), Estimator('smile')                   returns dimension_at_most 8
      warns: Dimensionality: the curve of split(s) [0] reached 95% of its plateau only at the reference embedding_dim=8. The reported dimension then equals the reference and bounds nothing below it. Pass
      warns: Dimensionality: the reference fits' MI (... bits) is near its evaluation ceiling (5.907 bits, the log of the held-out rows that one evaluation scores). The ceiling may have set the plateau.
      warns: The chosen epoch may be unreliable. 70% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
  dimensionality(x, y), Estimator('tuba')                    returns dimension_at_most 8
      warns: Dimensionality: the curve of split(s) [0] reached 95% of its plateau only at the reference embedding_dim=8. The reported dimension then equals the reference and bounds nothing below it. Pass
      warns: Dimensionality: the reference fits' MI (... bits) is near its evaluation ceiling (5.907 bits, the log of the held-out rows that one evaluation scores). The ceiling may have set the plateau.
      warns: The chosen epoch may be unreliable. 87% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
  dimensionality(x, y), Estimator('nwj')                     returns dimension_at_most 3
      warns: Dimensionality: the reference fits' MI (... bits) is near its evaluation ceiling (5.907 bits, the log of the held-out rows that one evaluation scores). The ceiling may have set the plateau.
      warns: Dimensionality: the reported dimension of split(s) [0] is among the last 2 values of the grid, so fewer than dimensionality(confirm_steps=3) values in a row confirm it. Pass dimensionality(e
      warns: The chosen epoch may be unreliable. 85% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
  a call that writes the thresholds of the ceiling, on 400 rows, 3 epochs
  Estimator('infonce') and the three thresholds              returns 0.0140 bits
  Estimator('smile') and the three thresholds                returns 0.0140 bits
  Estimator('tuba') and the three thresholds                 returns 0.0140 bits
  Estimator('nwj') and the three thresholds                  returns 0.0000 bits
  Estimator('ksg') and the three thresholds                  returns 0.9083 bits
      warns: These settings have no effect in this call and are ignored: Training(max_epochs=...), Evaluation(saturated_above_ceiling_fraction=...), Evaluation(warn_ceiling_fraction_above=...) and Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('ksg') trains no network and estimates on every row).
  sweep_grid={'estimator': ['infonce', 'smile']}, thresholds returns 0.0140 0.0140 bits
  Estimator('infonce'), sweep_grid over warn_ceiling_fraction_above                  returns 0.0140 0.0140 bits
  Estimator('infonce'), sweep_grid over saturated_above_ceiling_fraction             returns 0.0140 0.0140 bits
  Estimator('infonce'), sweep_grid over warn_saturated_epoch_fraction_above          returns 0.0140 0.0140 bits
  Estimator('smile'), sweep_grid over warn_ceiling_fraction_above                    returns 0.0140 0.0140 bits
  Estimator('smile'), sweep_grid over saturated_above_ceiling_fraction               returns 0.0140 0.0140 bits
  Estimator('smile'), sweep_grid over warn_saturated_epoch_fraction_above            returns 0.0140 0.0140 bits
  the note about few held-out rows that ends each warning about the held-out curve, on 300 rows
  Estimator('infonce'): The curve scores only 30 held-out rows, fewer than one training batch, so its noise is large and its ceiling of log(30) low.
  Estimator('smile'): The curve scores only 30 held-out rows, fewer than one training batch, so its noise is large and its ceiling of log(30) low.
  Estimator('tuba'): The curve scores only 30 held-out rows, fewer than one training batch, so its noise is large and its ceiling of log(30) low.
  Estimator('nwj'): The curve scores only 30 held-out rows, fewer than one training batch, so its noise is large and its ceiling of log(30) low.
  the lines of the log about an evaluation in blocks, Evaluation(max_eval_rows=32, test_eval_rows='full',
  train_eval_rows='full')
  Estimator('infonce') logs: ... Each block uses its own rows as negatives, so the ceiling is log(20) and the precision is that of all 40 rows.
  Estimator('infonce') logs: ... Each block uses its own rows as negatives, so the ceiling is log(32) and the precision is that of all 320 rows.
  Estimator('smile') logs: ... Each block uses its own rows as negatives, so the ceiling is log(20) and the precision is that of all 40 rows.
  Estimator('smile') logs: ... Each block uses its own rows as negatives, so the ceiling is log(32) and the precision is that of all 320 rows.

PART 7. A random split of windows that move (R88)
  mi(x, y, window_size=10) on 3000 samples. A window moves by less than one step each epoch when
  Training(use_random_window_offset=True), the default of mi(). A moved window of the training reads
  samples of the window after it.
  window_size=10, random split                                                   returns 0.009572 bits
  window_size=10, random split, use_random_window_offset=True                    returns 0.009572 bits
  window_size=10, random split, use_random_window_offset=False                   returns 0.010717 bits
  window_size=10, step_size=5, random split                                      returns 0.015862 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 5 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 2 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows t
  window_size=10, step_size=5, random split, use_random_window_offset=False      returns 0.016629 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 5 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 2 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows t
  window_size=10, step_size=20, random split                                     returns 0.006750 bits
  window_size=10, step_size=1, random split                                      returns 0.247258 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 1 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 18 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows
  window_size=1, random split                                                    returns 0.339713 bits
  rows as they are given, random split                                           returns 0.339713 bits
  window_size=10, blocked split, split_gap_fraction=0.0                          returns 0.009387 bits
      warns: Split(split_method='blocked') may let a training row and a held-out row share samples. Consecutive rows start 10 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 20 from the start of its place. With a gap of 0 rows around a held-out block, the nearest training row starts 10 away from a held-out row, so a training row and a held-out row can share up to 10. Increase Split(split_gap_fraction=...
  window_size=10, blocked split, split_gap_fraction=0.0, use_random_window_offset=False returns 0.010322 bits
  window_size=10, blocked split with its default gap                             returns 0.007799 bits
  transfer_entropy(source, target, history_window=3) on the first channel of each signal
  stride=1, random split                                                         returns 0.000377 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 1 apart and cover 4 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 6 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows th
  stride=1, random split, use_random_window_offset=False                         returns 0.000377 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 1 apart and cover 4 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 6 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows th
  stride=4, random split                                                         returns 0.000000 bits
  stride=4, random split, use_random_window_offset=False                         returns 0.000000 bits
  the rows that the warning of the random split names, for rows that start `step` samples apart and
  cover `span` samples each. A training row that moves starts up to one step later. The blocked split
  reads its reach as the span plus one step. A shift of whole samples is at most step - 1 samples.
  35 of 63 geometries: the warning names the rows within the reach, or no row lies within it
  and the call gives no warning
      step 2, span 1, moving: the warning names 0 and 1 rows lie within the reach
      step 2, span 2, moving: the warning names 0 and 1 rows lie within the reach
      step 2, span 3, moving: the warning names 2 and 3 rows lie within the reach
      step 2, span 5, moving: the warning names 4 and 5 rows lie within the reach
      step 2, span 10, moving: the warning names 8 and 9 rows lie within the reach
      step 2, span 12, moving: the warning names 10 and 11 rows lie within the reach
      step 2, span 30, moving: the warning names 28 and 29 rows lie within the reach
      step 3, span 1, moving: the warning names 0 and 1 rows lie within the reach
      step 3, span 2, moving: the warning names 0 and 1 rows lie within the reach
      step 3, span 3, moving: the warning names 0 and 1 rows lie within the reach
      step 3, span 5, moving: the warning names 2 and 3 rows lie within the reach
      step 3, span 10, moving: the warning names 6 and 7 rows lie within the reach
      step 3, span 12, moving: the warning names 6 and 7 rows lie within the reach
      step 3, span 30, moving: the warning names 18 and 19 rows lie within the reach
      step 5, span 1, moving: the warning names 0 and 1 rows lie within the reach
      step 5, span 2, moving: the warning names 0 and 1 rows lie within the reach
      step 5, span 3, moving: the warning names 0 and 1 rows lie within the reach
      step 5, span 5, moving: the warning names 0 and 1 rows lie within the reach
      step 5, span 10, moving: the warning names 2 and 3 rows lie within the reach
      step 5, span 12, moving: the warning names 4 and 5 rows lie within the reach
      step 5, span 30, moving: the warning names 10 and 11 rows lie within the reach
      step 10, span 1, moving: the warning names 0 and 1 rows lie within the reach
      step 10, span 2, moving: the warning names 0 and 1 rows lie within the reach
      step 10, span 3, moving: the warning names 0 and 1 rows lie within the reach
      step 10, span 5, moving: the warning names 0 and 1 rows lie within the reach
      step 10, span 10, moving: the warning names 0 and 1 rows lie within the reach
      step 10, span 12, moving: the warning names 2 and 3 rows lie within the reach
      step 10, span 30, moving: the warning names 4 and 5 rows lie within the reach
  7 of 63 geometries: a shift of whole samples reaches fewer rows than the reach
      step 2, span 1, moving: 1 rows within the reach, 0 with a shift of whole samples
      step 2, span 3, moving: 3 rows within the reach, 2 with a shift of whole samples
      step 2, span 5, moving: 5 rows within the reach, 4 with a shift of whole samples
      step 3, span 1, moving: 1 rows within the reach, 0 with a shift of whole samples
      step 3, span 10, moving: 7 rows within the reach, 6 with a shift of whole samples
      step 5, span 1, moving: 1 rows within the reach, 0 with a shift of whole samples
      step 10, span 1, moving: 1 rows within the reach, 0 with a shift of whole samples

PART 8. A last batch of one row (R80)
  mi(x, y) on 400 rows with seed=0. The default split leaves 321 rows to train on, so a batch size of 64,
  of 160 or of 320 leaves a last batch of one row in every epoch. Each call trains for 6 epochs.
  Estimator('infonce'), batch_size=64  a last batch of   1 rows  returns 0.0391 bits
  Estimator('infonce'), batch_size=160 a last batch of   1 rows  returns 0.0161 bits
  Estimator('infonce'), batch_size=320 a last batch of   1 rows  returns 0.0091 bits
  Estimator('infonce'), batch_size=107 a last batch of 107 rows  returns 0.0193 bits
  Estimator('infonce'), batch_size=128 a last batch of  65 rows  returns 0.0194 bits
  Estimator('infonce'), batch_size=60  a last batch of  21 rows  returns 0.0426 bits
  Estimator('smile'), batch_size=64  a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('smile'), batch_size=160 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('smile'), batch_size=320 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('smile'), batch_size=107 a last batch of 107 rows  returns 0.0193 bits
  Estimator('smile'), batch_size=128 a last batch of  65 rows  returns 0.0194 bits
  Estimator('smile'), batch_size=60  a last batch of  21 rows  returns 0.0426 bits
  Estimator('tuba'), batch_size=64  a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('tuba'), batch_size=160 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('tuba'), batch_size=320 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('tuba'), batch_size=107 a last batch of 107 rows  returns 0.0193 bits
  Estimator('tuba'), batch_size=128 a last batch of  65 rows  returns 0.0194 bits
  Estimator('tuba'), batch_size=60  a last batch of  21 rows  returns 0.0427 bits
  Estimator('nwj'), batch_size=64  a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('nwj'), batch_size=160 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('nwj'), batch_size=320 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('nwj'), batch_size=107 a last batch of 107 rows  returns 0.0000 bits
  Estimator('nwj'), batch_size=128 a last batch of  65 rows  returns 0.0000 bits
  Estimator('nwj'), batch_size=60  a last batch of  21 rows  returns 0.0000 bits
  the same rows with InfoNCE and Model(norm_layer='batch')
  batch_size=64, a last batch of 1 row     ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 8])
  batch_size=128, a last batch of 65 rows  returns 0.052271 bits

197 calls, 37 of them stop with an error

OUTPUT_AFTER (step F-83)
PART 1. coding_precision() and the network of the reported estimate (R81)
  the signals: 1500 rows of four channels, y = x + 0.3 * noise. Each call trains one network for 40
  epochs and scores it on x rounded or with noise at six levels.
  infonce, peak_fraction=1.0, 'rounding'                     returns estimate 6.2130 bits, threshold 5.5917 | rows 0:6.2130 0.25:6.1461 0.5:5.8673 1:4.9441 1.5:3.3183 2:1.2624 3:0.0000 | coding_precision 1.0 | best epoch 36, conservative epoch None | the row at level 0 is the estimate: yes
  infonce, peak_fraction=1.0, 'noise'                        returns estimate 6.2130 bits, threshold 5.5917 | rows 0:6.2130 0.25:6.1202 0.5:5.8910 1:4.9625 1.5:3.4593 2:1.3642 3:0.0000 | coding_precision 1.0 | best epoch 36, conservative epoch None | the row at level 0 is the estimate: yes
  infonce, peak_fraction=0.8, 'rounding'                     returns estimate 4.9813 bits, threshold 4.4832 | rows 0:4.9813 0.25:4.9541 0.5:4.8312 1:4.4260 1.5:3.7140 2:2.8894 3:1.4884 | coding_precision 1.0 | best epoch 36, conservative epoch 18 | the row at level 0 is the estimate: yes
  infonce, peak_fraction=0.8, 'noise'                        returns estimate 4.9813 bits, threshold 4.4832 | rows 0:4.9813 0.25:4.9389 0.5:4.8398 1:4.4267 1.5:3.7645 2:2.8700 3:0.6699 | coding_precision 1.0 | best epoch 36, conservative epoch 18 | the row at level 0 is the estimate: yes
  infonce, peak_fraction=0.5, 'rounding'                     returns estimate 3.3848 bits, threshold 3.0463 | rows 0:3.3848 0.25:3.3697 0.5:3.3112 1:3.1110 1.5:2.7627 2:2.3339 3:1.4937 | coding_precision 1.5 | best epoch 36, conservative epoch 12 | the row at level 0 is the estimate: yes
  infonce, peak_fraction=0.5, 'noise'                        returns estimate 3.3848 bits, threshold 3.0463 | rows 0:3.3848 0.25:3.3643 0.5:3.3147 1:3.1109 1.5:2.7782 2:2.3294 3:1.2023 | coding_precision 1.5 | best epoch 36, conservative epoch 12 | the row at level 0 is the estimate: yes
  smile, peak_fraction=1.0, 'rounding'                       returns estimate 4.6829 bits, threshold 4.2146 | rows 0:4.6829 0.25:4.6516 0.5:4.5213 1:4.1220 1.5:3.4438 2:2.7031 3:1.5581 | coding_precision 1.0 | best epoch 38, conservative epoch None | the row at level 0 is the estimate: yes
  smile, peak_fraction=1.0, 'noise'                          returns estimate 4.6829 bits, threshold 4.2146 | rows 0:4.6829 0.25:4.6425 0.5:4.5400 1:4.1249 1.5:3.4569 2:2.5551 3:0.3444 | coding_precision 1.0 | best epoch 38, conservative epoch None | the row at level 0 is the estimate: yes
  smile, peak_fraction=0.8, 'rounding'                       returns estimate 3.9872 bits, threshold 3.5885 | rows 0:3.9872 0.25:3.9660 0.5:3.8784 1:3.6014 1.5:3.1223 2:2.6570 3:1.9188 | coding_precision 1.5 | best epoch 38, conservative epoch 21 | the row at level 0 is the estimate: yes
  smile, peak_fraction=0.8, 'noise'                          returns estimate 3.9872 bits, threshold 3.5885 | rows 0:3.9872 0.25:3.9585 0.5:3.8895 1:3.6003 1.5:3.1442 2:2.5356 3:1.0497 | coding_precision 1.5 | best epoch 38, conservative epoch 21 | the row at level 0 is the estimate: yes
  smile, peak_fraction=0.5, 'rounding'                       returns estimate 2.9029 bits, threshold 2.6126 | rows 0:2.9029 0.25:2.8907 0.5:2.8456 1:2.7047 1.5:2.4519 2:2.2017 3:1.8846 | coding_precision 1.5 | best epoch 38, conservative epoch 11 | the row at level 0 is the estimate: yes
  smile, peak_fraction=0.5, 'noise'                          returns estimate 2.9029 bits, threshold 2.6126 | rows 0:2.9029 0.25:2.8887 0.5:2.8535 1:2.6978 1.5:2.4737 2:2.1557 3:1.3646 | coding_precision 1.5 | best epoch 38, conservative epoch 11 | the row at level 0 is the estimate: yes
  peak_fraction=0.5, corrupted_signal='both'                 returns estimate 3.3848 bits, threshold 3.0463 | rows 0:3.3848 0.25:3.3564 0.5:3.2759 1:2.9761 1.5:2.5409 2:2.1757 3:1.2300 | coding_precision 1.0 | best epoch 36, conservative epoch 12 | the row at level 0 is the estimate: yes
  peak_fraction=0.5, epoch_selection_method='peak'           returns estimate 3.3848 bits, threshold 3.0463 | rows 0:3.3848 0.25:3.3697 0.5:3.3112 1:3.1110 1.5:2.7627 2:2.3339 3:1.4937 | coding_precision 1.5 | best epoch 39, conservative epoch 12 | the row at level 0 is the estimate: yes
  peak_fraction=0.5, Model(use_decoder=True)                 returns estimate 3.3477 bits, threshold 3.0130 | rows 0:3.3477 0.25:3.3324 0.5:3.2771 1:3.0859 1.5:2.7518 2:2.3407 3:1.5417 | coding_precision 1.5 | best epoch 36, conservative epoch 12 | the row at level 0 is the estimate: yes
  peak_fraction=0.5, Model(use_variational=True)             returns estimate 3.0171 bits, threshold 2.7153 | rows 0:3.0171 0.25:2.9977 0.5:2.9373 1:2.7372 1.5:2.3907 2:1.9598 3:1.1145 | coding_precision 1.5 | best epoch 39, conservative epoch 26 | the row at level 0 is the estimate: yes
  peak_fraction=0.5, Model(critic='concat')                  returns estimate 0.8472 bits, threshold 0.7624 | rows 0:0.8472 0.25:0.8434 0.5:0.8288 1:0.7893 1.5:0.7295 2:0.6814 3:0.6664 | coding_precision 1.5 | best epoch 39, conservative epoch 20 | the row at level 0 is the estimate: yes
  records of spikes: 300 windows of one second, the spike times of y follow those of x
  nmi.Spikes, peak_fraction=1.0, 'noise'                     returns estimate 0.6206 bits, threshold 0.5585 | rows 0:0.6206 0.01:0.6204 0.05:0.6208 0.3:0.6219 | coding_precision None | best epoch 23, conservative epoch None | the row at level 0 is the estimate: yes
  nmi.Spikes, peak_fraction=0.5, 'noise'                     returns estimate 0.3134 bits, threshold 0.2820 | rows 0:0.3134 0.01:0.3134 0.05:0.3134 0.3:0.3121 | coding_precision None | best epoch 23, conservative epoch 12 | the row at level 0 is the estimate: yes

PART 2. The scheduler of the learning rate (R82)
  the scheduler that the library builds and the learning rate after 60 epochs, from 1e-3. The trainer
  steps ReduceLROnPlateau with the held-out MI of the epoch. On a value that rises at every epoch a
  scheduler that follows the held-out MI keeps 1e-3. On a value that rises for 20 epochs and stays for
  40 it lowers the rate.
  scheduler=None                                                                   rising: no scheduler                               rising, then flat: no scheduler
  scheduler='plateau'                                                              rising: ReduceLROnPlateau, mode 'max': 1.0e-03     rising, then flat: ReduceLROnPlateau, mode 'max': 1.0e-06
  scheduler='plateau', scheduler_params={'mode': 'min'}                            rising: ReduceLROnPlateau, mode 'min': 1.0e-08     rising, then flat: ReduceLROnPlateau, mode 'min': 1.0e-08
  scheduler=ReduceLROnPlateau                                                      rising: ReduceLROnPlateau, mode 'max': 1.0e-03     rising, then flat: ReduceLROnPlateau, mode 'max': 1.0e-06
  scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'max'}                    rising: ReduceLROnPlateau, mode 'max': 1.0e-03     rising, then flat: ReduceLROnPlateau, mode 'max': 1.0e-06
  scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'min'}                    rising: ReduceLROnPlateau, mode 'min': 1.0e-08     rising, then flat: ReduceLROnPlateau, mode 'min': 1.0e-08
  scheduler=ReduceLROnPlateau, scheduler_params={'factor': 0.5, 'patience': 3}     rising: ReduceLROnPlateau, mode 'max': 1.0e-03     rising, then flat: ReduceLROnPlateau, mode 'max': 9.8e-07
  scheduler=a class of ReduceLROnPlateau                                           rising: PlateauOfTheCaller, mode 'max': 1.0e-03    rising, then flat: PlateauOfTheCaller, mode 'max': 1.0e-06
  scheduler=a class of it that forwards every keyword                              rising: PlateauThatForwards, mode 'max': 1.0e-03   rising, then flat: PlateauThatForwards, mode 'max': 1.0e-06
  scheduler=a class of it that sets mode='max' itself                              rising: PlateauThatSetsItsMode, mode 'max': 1.0e-03 rising, then flat: PlateauThatSetsItsMode, mode 'max': 1.0e-06
  scheduler=a class of it that takes no keyword and sets no mode                   rising: PlateauWithoutKeywords, mode 'min': 3.1e-05 rising, then flat: PlateauWithoutKeywords, mode 'min': 3.1e-05
  scheduler='step', scheduler_params={'step_size': 20}                             rising: StepLR: 1.0e-06                            rising, then flat: StepLR: 1.0e-06
  scheduler=StepLR, scheduler_params={'step_size': 20}                             rising: StepLR: 1.0e-06                            rising, then flat: StepLR: 1.0e-06
  scheduler='cosine'                                                               rising: CosineAnnealingLR: 0.0e+00                 rising, then flat: CosineAnnealingLR: 0.0e+00
  scheduler=CosineAnnealingLR, scheduler_params={'T_max': 60}                      rising: CosineAnnealingLR: 0.0e+00                 rising, then flat: CosineAnnealingLR: 0.0e+00
  scheduler='cosine_warmup'                                                        rising: SequentialLR: 0.0e+00                      rising, then flat: SequentialLR: 0.0e+00
  scheduler=ExponentialLR, scheduler_params={'gamma': 0.9}                         rising: ExponentialLR: 1.8e-06                     rising, then flat: ExponentialLR: 1.8e-06
  mi(x, y) on 1200 rows with Training(max_epochs=60, patience=60) and each scheduler
  scheduler=None                                                                   returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler='plateau'                                                              returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler='plateau', scheduler_params={'mode': 'min'}                            returns 2.121825 bits, learning rate after the last epoch 5.0e-09
  scheduler=ReduceLROnPlateau                                                      returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'max'}                    returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'min'}                    returns 2.121825 bits, learning rate after the last epoch 5.0e-09
  scheduler=ReduceLROnPlateau, scheduler_params={'factor': 0.5, 'patience': 3}     returns 3.304261 bits, learning rate after the last epoch 1.3e-04
  scheduler=a class of ReduceLROnPlateau                                           returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler=a class of it that forwards every keyword                              returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler=a class of it that sets mode='max' itself                              returns 3.316651 bits, learning rate after the last epoch 5.0e-04
  scheduler=a class of it that takes no keyword and sets no mode                   returns 3.045073 bits, learning rate after the last epoch 1.6e-05
  scheduler='step', scheduler_params={'step_size': 20}                             returns 3.022642 bits, learning rate after the last epoch 5.0e-07
  scheduler=StepLR, scheduler_params={'step_size': 20}                             returns 3.022642 bits, learning rate after the last epoch 5.0e-07
  scheduler='cosine'                                                               returns 3.222111 bits, learning rate after the last epoch 0.0e+00
  scheduler=CosineAnnealingLR, scheduler_params={'T_max': 60}                      returns 3.222111 bits, learning rate after the last epoch 0.0e+00
  scheduler='cosine_warmup'                                                        returns 3.245887 bits, learning rate after the last epoch 0.0e+00
  scheduler=ExponentialLR, scheduler_params={'gamma': 0.9}                         returns 1.734883 bits, learning rate after the last epoch 9.0e-07

PART 3. A blocked split whose blocks do not fit (R84)
  create_blocked_split(n, train_fraction, n_test_blocks, gap_fraction) for n from 2 to 60, five shares of
  training rows, eight numbers of blocks and two gaps. The starts of k blocks of b rows lie at least
  b + 1 rows apart, so the blocks fit when n is at least k * (b + 1). When the share of training rows is
  less than one row, every row is held out.
  every row is held out: 176 combinations give no training row and no warning
  the blocks do not fit: 1030 combinations give a random split with the warning
  the blocks fit: 3086 combinations give blocks
  the blocks fit: 428 combinations give the refusal of the library that no row is left to train on
  digest of every split whose blocks fit: 7dbfdb8eda98a0ff
  mi(x, y) on 100 rows with Split(train_fraction=0.2, n_test_blocks=k): 80 rows are held out. Five
  blocks of 16 rows need 85 rows and fit. 40 blocks of two rows need 120 rows. 50 blocks of one row need
  100 rows and fit. 51 blocks need 102 rows.
  Split(train_fraction=0.2, n_test_blocks=5, split_gap_fraction=0.0) returns 0.003635 bits
  Split(train_fraction=0.2, n_test_blocks=40, split_gap_fraction=0.0) returns 0.003370 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
  Split(train_fraction=0.2, n_test_blocks=50, split_gap_fraction=0.0) returns 0.003626 bits
  Split(train_fraction=0.2, n_test_blocks=51, split_gap_fraction=0.0) returns 0.003370 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
  Split(train_fraction=0.2, n_test_blocks=60, split_gap_fraction=0.0) returns 0.003370 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
  Split(train_fraction=0.2, n_test_blocks=60)                      returns 0.003370 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
  Split(train_fraction=0.2, n_test_blocks=80, split_gap_fraction=0.0) returns 0.003370 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
  Split(train_fraction=0.2, n_test_blocks=200, split_gap_fraction=0.0) returns 0.003370 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
  mi(x, y) on 30 rows with Split(train_fraction=0.5, n_test_blocks=k, split_gap_fraction=0.0)
  Split(train_fraction=0.5, n_test_blocks=7, split_gap_fraction=0.0) returns 0.004768 bits
  Split(train_fraction=0.5, n_test_blocks=8, split_gap_fraction=0.0) returns 0.004685 bits
  Split(train_fraction=0.5, n_test_blocks=15, split_gap_fraction=0.0) returns 0.004210 bits
  Split(train_fraction=0.5, n_test_blocks=30, split_gap_fraction=0.0) returns 0.004210 bits
  mi(x, y, window_size=...) on 1000 samples with Split(train_fraction=0.2, n_test_blocks=501). The blocks
  have no room in the rows of any of these calls. Windows share samples when they overlap or move.
  window_size=10                                                   returns 0.014973 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
      warns: The random split of this call draws the held-out rows from rows that share samples. Consecutive rows start 10 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 20 from the start of its place. A held-out row therefore shares samples with the row before it when that row is in training. An encoder
  window_size=10, use_random_window_offset=False                   returns 0.015292 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
  window_size=10, step_size=5                                      returns 0.007450 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
      warns: The random split of this call draws the held-out rows from rows that share samples. Consecutive rows start 5 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 15 from the start of its place. A held-out row therefore shares samples with up to 3 rows around it, most of them in training. An encoder
  window_size=10, step_size=5, use_random_window_offset=False      returns 0.009309 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
      warns: The random split of this call draws the held-out rows from rows that share samples. Consecutive rows start 5 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 2 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averag
  window_size=1                                                    returns 0.004419 bits
      warns: Split(split_method='blocked') cannot place its held-out blocks in these rows, so the call splits the rows at random. A smaller Split(n_test_blocks=...) or more data gives room for the blocks.
      warns: Training(use_random_window_offset=True) has no effect here. No time inside one step of 1 but 0 is a whole number of the periods of every signal that the call reads by its samples, so the rows do not move. An interpolation reads a signal at any time, as in nmi.Continuous(data, interpolation_method='linear'), and lets the rows move.
  Calls on few rows with Split(split_method=..., train_fraction=...). A share of less than one row leaves
  no row to train on. 0.067 of 15 rows is 1.005 rows.
  mi, 15 rows, 'blocked', train_fraction=0.05                      ValueError: Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  mi, 15 rows, 'blocked', train_fraction=0.066                     ValueError: Split(train_fraction=0.066) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  mi, 15 rows, 'blocked', train_fraction=0.067                     ValueError: Split(split_gap_fraction=0.5) leaves a gap of 1 rows on each side of each of the 5 held-out blocks of 2 rows. The gaps and the blocks cover all 15 rows, so no row is left to train on. A smaller Split(split_gap_fraction=...) or Split(n_test_blocks=...) leaves training rows.
      warns: The network trains on 0 of the 1 rows that are not held out (0%), below Evaluation(warn_retained_window_fraction_below=0.5). The gaps of the blocked split leave out 1 of the 15 rows, 1 on each side of every held-out block. A small
  mi, 1 row, 'blocked', train_fraction=0.9                         ValueError: Split(train_fraction=0.9) of 1 row is less than one row, so no row is left to train on. More data leaves training rows.
      warns: Only 1 row reaches the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shar
      warns: The signal `x` has constant channel(s) [0, 1, 2]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
      warns: The signal `y` has constant channel(s) [0, 1, 2]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
  conditional_mi, 15 rows, 'blocked', train_fraction=0.05          ValueError: Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  coding_precision, 15 rows, 'blocked', train_fraction=0.05        ValueError: Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  dimensionality, 15 rows, 'blocked', train_fraction=0.05          ValueError: Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  dimensionality, 300 rows, 'blocked', train_fraction=0.001        ValueError: Split(train_fraction=0.001) of 300 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  mi with KSG, 15 rows, 'blocked', train_fraction=0.05             returns 0.462619 bits
      warns: These settings have no effect in this call and are ignored: Split(split_method=...) and Split(train_fraction=...) (Estimator('ksg') trains no network and estimates on every row).
  mi, 15 rows, 'random', train_fraction=0.05                       ValueError: Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  mi, 15 rows, 'random', train_fraction=0.066                      ValueError: Split(train_fraction=0.066) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  mi, 15 rows, 'random', train_fraction=0.067                      returns 0.000000 bits
  mi, 1 row, 'random', train_fraction=0.9                          ValueError: Split(train_fraction=0.9) of 1 row is less than one row, so no row is left to train on. More data leaves training rows.
      warns: Only 1 row reaches the estimator, which is fewer than Evaluation(warn_rows_below=200). The samples an estimate needs grow roughly as N ~ d^2/I (tutorial 02, section 2). Here d is the number of latent dimensions that carry the shar
      warns: The signal `x` has constant channel(s) [0, 1, 2]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
      warns: The signal `y` has constant channel(s) [0, 1, 2]. They carry no information and, under Preprocessing(channel_transform='zca'), no direction to sphere. Drop them before the call.
  conditional_mi, 15 rows, 'random', train_fraction=0.05           ValueError: Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  coding_precision, 15 rows, 'random', train_fraction=0.05         ValueError: Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  dimensionality, 15 rows, 'random', train_fraction=0.05           ValueError: Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  dimensionality, 300 rows, 'random', train_fraction=0.001         ValueError: Split(train_fraction=0.001) of 300 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows.
  mi with KSG, 15 rows, 'random', train_fraction=0.05              returns 0.462619 bits
      warns: These settings have no effect in this call and are ignored: Split(split_method=...) and Split(train_fraction=...) (Estimator('ksg') trains no network and estimates on every row).

PART 4. The reconstruction loss of the decoders (R85)
  the signals: 300 rows, x of ten channels and y = the first three of x + 0.5 * noise. Each line gives
  the estimate, the reported loss, the loss with the decoders of the best epoch and the loss with the
  decoders of the last epoch.
  the default weight of the reconstruction (0.001)               returns 3.293703 bits | decoder_recon_loss 0.000486 | best epoch 15 of 80: 0.000486 | last epoch: 0.000676
  reconstruction_weight=1.0                                      returns 3.354101 bits | decoder_recon_loss 0.075923 | best epoch 19 of 80: 0.075923 | last epoch: 0.387025
  reconstruction_weight=1.0, learning_rate=2e-2, 60 epochs       returns 3.143851 bits | decoder_recon_loss 0.279115 | best epoch 9 of 60: 0.279115 | last epoch: 0.585188
  reconstruction_weight=1.0, peak_fraction=0.5                   returns 1.654320 bits | decoder_recon_loss 0.075923 | best epoch 19 of 80: 0.075923 | last epoch: 0.387025 | conservative epoch 8
  reconstruction_weight=1.0, epoch_selection_method='peak'       returns 3.521982 bits | decoder_recon_loss 0.067802 | best epoch 22 of 80: 0.067802 | last epoch: 0.357159
  reconstruction_weight=1.0, use_variational=True                returns 3.308302 bits | decoder_recon_loss 675.524790 | best epoch 32 of 80: 675.524790 | last epoch: 792.721420
  reconstruction_weight=1.0, Estimator('smile')                  returns 3.046036 bits | decoder_recon_loss 0.020684 | best epoch 55 of 80: 0.020684 | last epoch: 0.080204
  reconstruction_weight=1.0, 10 epochs (the best epoch is late)  returns 1.853036 bits | decoder_recon_loss 0.250514 | best epoch 9 of 10: 0.250514 | last epoch: 0.250514
  reconstruction_weight=1.0, encoder='cnn', 600 windows of 5     returns 7.767790 bits | decoder_recon_loss 0.715444 | best epoch 10 of 40: 0.715444 | last epoch: 0.677705
      warns: The held-out MI (... bits) is near its ceiling of log(60) = 5.9069 bits. InfoNCE cannot give more than this when each evaluation scores 60 held-out rows. The value is above Evaluation(warn_ceiling_fraction_above=0.85) of the ceili
  conditional_mi(x, y, given=z), reconstruction_weight=1.0       returns 3.401237 bits | decoder_recon_loss 0.372231 | best epoch 17 of 40: 0.372231 | last epoch: 0.391095 || decoder_recon_loss 0.855402 | best epoch 2 of 40: 0.855402 | last epoch: 0.640372

PART 5. The rotation, the crop and the blur of images (R86)
  mi(images, y) with Model(encoder='cnn2d', encoder_y='mlp') and an augmentation of the images. The
  images have 300 rows of one channel. Each call trains for 10 epochs.
  no augmentation, images of 6 by 10                             returns 0.106130 bits
  random_rotation_90=True, images of 6 by 10                     ValueError: The augmentation 'random_rotation_90' rotates each row by a multiple of 90 degrees. A row keeps its shape under such a rotation only when its height equals its width. The rows have a height of 6 and a width of 10.
  random_rotation_90=True, images of 6 by 6                      returns 0.257539 bits
  random_rotation_90=True, images of 4 by 4                      returns 0.452152 bits
  random_crop=True (padding 4), images of 4 by 4                 ValueError: The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the height and the width of the rows. The padding is 4 and the rows have a height of 4 and a width of 4.
  random_crop={'padding': 3}, images of 4 by 4                   returns 0.414234 bits
  random_crop={'padding': 0}, images of 6 by 10                  returns 0.112045 bits
  random_crop={'padding': 4}, images of 6 by 10                  returns 0.118525 bits
  random_crop={'padding': 5}, images of 6 by 10                  returns 0.110072 bits
  random_crop={'padding': 6}, images of 6 by 10                  ValueError: The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the height and the width of the rows. The padding is 6 and the rows have a height of 6 and a width of 10.
  random_crop={'padding': 10}, images of 6 by 10                 ValueError: The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the height and the width of the rows. The padding is 10 and the rows have a height of 6 and a width of 10.
  gaussian_blur=True (kernel_size 3), images of 6 by 10          returns 0.144652 bits
  gaussian_blur={'kernel_size': 1}, images of 6 by 10            returns 0.106146 bits
  gaussian_blur={'kernel_size': 2}, images of 6 by 10            returns 0.144652 bits
      warns: The augmentation 'gaussian_blur' of nmi.Training(augmentation_params_x=...) has kernel_size=2. A kernel of an even size cannot centre on its sample, so a kernel of 3 takes its place.
  gaussian_blur={'kernel_size': 3}, images of 6 by 10            returns 0.144652 bits
  gaussian_blur={'kernel_size': 4}, images of 6 by 10            returns 0.304861 bits
      warns: The augmentation 'gaussian_blur' of nmi.Training(augmentation_params_x=...) has kernel_size=4. A kernel of an even size cannot centre on its sample, so a kernel of 5 takes its place.
  gaussian_blur={'kernel_size': 5}, images of 6 by 10            returns 0.304861 bits
  gaussian_blur={'kernel_size': 6}, images of 6 by 10            returns 0.315042 bits
      warns: The augmentation 'gaussian_blur' of nmi.Training(augmentation_params_x=...) has kernel_size=6. A kernel of an even size cannot centre on its sample, so a kernel of 7 takes its place.
  augmentation_params with gaussian_blur={'kernel_size': 4}      returns 0.304861 bits
      warns: The augmentation 'gaussian_blur' of nmi.Training(augmentation_params=...) has kernel_size=4. A kernel of an even size cannot centre on its sample, so a kernel of 5 takes its place.
      warns: The spatial augmentations 'gaussian_blur' need rows of shape (N, C, H, W). The rows have 3 axes, so the spatial augmentations are skipped.
  augmentation_params with random_rotation_90=True, 6 by 6       returns 0.257539 bits
      warns: The spatial augmentations 'random_rotation_90' need rows of shape (N, C, H, W). The rows have 3 axes, so the spatial augmentations are skipped.
  gaussian_blur={'kernel_size': 4}, rows of 4 channels, no images returns 0.063897 bits
      warns: The augmentation 'gaussian_blur' of nmi.Training(augmentation_params_x=...) has kernel_size=4. A kernel of an even size cannot centre on its sample, so a kernel of 5 takes its place.
      warns: The spatial augmentations 'gaussian_blur' need rows of shape (N, C, H, W). The rows have 3 axes, so the spatial augmentations are skipped.
  apply_augmentations(batch, {...}) on a batch of 8 rows of two channels
  random_rotation_90 on rows of 5 by 5                           returns a batch of shape (8, 2, 5, 5)
  random_rotation_90 on rows of 6 by 10                          ValueError: The augmentation 'random_rotation_90' rotates each row by a multiple of 90 degrees. A row keeps its shape under such a rotation only when its height equals its width. The rows have a height of 6 and a width of 10.
  random_rotation_90 on rows of 10 by 6                          ValueError: The augmentation 'random_rotation_90' rotates each row by a multiple of 90 degrees. A row keeps its shape under such a rotation only when its height equals its width. The rows have a height of 10 and a width of 6.
  random_rotation_90 on rows of 1 by 1                           returns a batch of shape (8, 2, 1, 1)
  random_rotation_90 on rows of 1 by 3                           ValueError: The augmentation 'random_rotation_90' rotates each row by a multiple of 90 degrees. A row keeps its shape under such a rotation only when its height equals its width. The rows have a height of 1 and a width of 3.
  random_crop with padding 3 on rows of 4 by 4                   returns a batch of shape (8, 2, 4, 4)
  random_crop with padding 4 on rows of 4 by 4                   ValueError: The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the height and the width of the rows. The padding is 4 and the rows have a height of 4 and a width of 4.
  random_crop with padding 5 on rows of 6 by 10                  returns a batch of shape (8, 2, 6, 10)
  random_crop with padding 6 on rows of 6 by 10                  ValueError: The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the height and the width of the rows. The padding is 6 and the rows have a height of 6 and a width of 10.
  random_crop with padding 5 on rows of 10 by 6                  returns a batch of shape (8, 2, 10, 6)
  random_crop with padding 6 on rows of 10 by 6                  ValueError: The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the height and the width of the rows. The padding is 6 and the rows have a height of 10 and a width of 6.
  gaussian_blur with kernel_size 2 on rows of 6 by 10            returns a batch of shape (8, 2, 6, 10), equal to the batch of {'gaussian_blur': {'kernel_size': 3}}: True
  gaussian_blur with kernel_size 4 on rows of 6 by 10            returns a batch of shape (8, 2, 6, 10), equal to the batch of {'gaussian_blur': {'kernel_size': 5}}: True
  gaussian_blur with kernel_size 6 on rows of 6 by 10            returns a batch of shape (8, 2, 6, 10), equal to the batch of {'gaussian_blur': {'kernel_size': 7}}: True

PART 6. The ceiling of InfoNCE and the estimators without it (R87)
  mi(x, y) on 400 rows of eight channels with y = x + 0.01 * noise, 150 epochs at a learning rate of
  0.005. Each evaluation scores 40 held-out rows, and log(40) is 5.322 bits. InfoNCE cannot give more
  than this value. The other three estimators can.
  Estimator('infonce'), epoch_selection_method='plateau_start' returns 8.319 bits, held-out MI 5.320 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.920
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(40) = 5.3219 bits. InfoNCE cannot give more than this when each evaluation scores 40 held-out rows. The value is above Evaluation(warn_c
  Estimator('infonce'), epoch_selection_method='peak'        returns 8.319 bits, held-out MI 5.320 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.920
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(40) = 5.3219 bits. InfoNCE cannot give more than this when each evaluation scores 40 held-out rows. The value is above Evaluation(warn_c
  Estimator('smile'), epoch_selection_method='plateau_start' returns 21.777 bits, held-out MI 21.425 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.947
  Estimator('smile'), epoch_selection_method='peak'          returns 32.089 bits, held-out MI 28.020 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.947
  Estimator('tuba'), epoch_selection_method='plateau_start'  returns 8.021 bits, held-out MI 8.230 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.647
  Estimator('tuba'), epoch_selection_method='peak'           returns 8.172 bits, held-out MI 8.275 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.647
  Estimator('nwj'), epoch_selection_method='plateau_start'   returns 5.795 bits, held-out MI 5.908 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.267
  Estimator('nwj'), epoch_selection_method='peak'            returns 4.656 bits, held-out MI 6.310 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.267
  the same data with Evaluation(warn_saturated_epoch_fraction_above=0.0), a share that every curve
  with one epoch near the ceiling exceeds
  Estimator('infonce')                                       returns 8.319 bits, held-out MI 5.320 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.920
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(40) = 5.3219 bits. InfoNCE cannot give more than this when each evaluation scores 40 held-out rows. The value is above Evaluation(warn_c
  Estimator('smile')                                         returns 21.777 bits, held-out MI 21.425 bits, test_mi_ceiling 5.322 bits, saturated_epoch_fraction 0.947
      warns: These settings have no effect in this call and are ignored: Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('infonce') only).
  the rigorous correction on 1200 rows of four channels with y = x + 0.1 * noise, 100 epochs. A rung is
  saturated when its value lies above 0.85 of the ceiling of InfoNCE on its training rows.
  mi(x, y, rigorous=...), Estimator('infonce')               returns 9.426 bits, is_reliable False, is_linear True, has_high_leverage False, saturated_gammas [1, 2, 3], saturation of each gamma 1:0.90 2:0.94 3:0.95 4:0.97
      warns: Fit for this call: the fit is unreliable: gamma=[1, 2, 3] used in the fit are ceiling-saturated.
      warns: Fit for this call: the mean train_ceiling_fraction of the rungs at gamma=[1, 2, 3] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolation anchored on
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(120) = 6.9069 bits. InfoNCE cannot give more than this when each evaluation scores 120 held-out rows. The value is above Evaluation(warn
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  mi(x, y, rigorous=...), Estimator('smile')                 returns 9.283 bits, is_reliable True, is_linear True, has_high_leverage False, saturated_gammas [], saturation of each gamma 1:0.91 2:0.88 3:0.91 4:0.92
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  mi(x, y, rigorous=...), Estimator('tuba')                  returns 4.709 bits, is_reliable True, is_linear True, has_high_leverage False, saturated_gammas [], saturation of each gamma 1:0.48 2:0.54 3:0.52 4:0.62
      warns: Fit for this call: 1 of 10 rungs of the gamma ladder did not resolve and are left out of the fit (gamma 3: 1 of 3). A rung does not resolve when the held-out curve of its network, or of the
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  mi(x, y, rigorous=...), Estimator('nwj')                   returns 5.496 bits, is_reliable True, is_linear True, has_high_leverage False, saturated_gammas [], saturation of each gamma 1:0.55 2:0.56 3:0.54 4:0.62
      warns: Fit for this call: 1 of 10 rungs of the gamma ladder did not resolve and are left out of the fit (gamma 3: 1 of 3). A rung does not resolve when the held-out curve of its network, or of the
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  conditional_mi(x, y, given=z, rigorous=...), Estimator('infonce') returns 8.164 bits, is_reliable False, is_linear False, has_high_leverage False, saturated_gammas [2, 3], saturation of each gamma 1:0.81 2:0.92 3:0.95 4:0.95
      warns: Fit for this call: the fit is unreliable. No linear region was found down to Rigorous(min_fit_points=3). The fit uses gamma=[1, 2, 3] without having satisfied the curvature criterion.
      warns: Fit for this call: the fit is unreliable: gamma=[2, 3] used in the fit are ceiling-saturated.
      warns: Fit for this call: the mean train_ceiling_fraction of the rungs at gamma=[2, 3] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolation anchored on sat
      warns: The chosen epoch may be unreliable. 94% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(120) = 6.9069 bits. InfoNCE cannot give more than this when each evaluation scores 120 held-out rows. The value is above Evaluation(warn
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  conditional_mi(x, y, given=z, rigorous=...), Estimator('smile') returns 11.314 bits, is_reliable True, is_linear True, has_high_leverage False, saturated_gammas [], saturation of each gamma 1:1.02 2:0.92 3:0.83 4:0.75
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  mi(x, y, rigorous=..., sweep_grid={'estimator': [...]})    returns 9.426 bits, is_reliable False, is_linear True, has_high_leverage False, saturated_gammas [1, 2, 3], saturation of each gamma 1:0.90 2:0.94 3:0.95 4:0.97 || 9.283 bits, is_reliable True, is_linear True, has_high_leverage False, saturated_gammas [], saturation of each gamma 1:0.91 2:0.88 3:0.91 4:0.92
      warns: Fit for {'estimator': 'infonce'}: the fit is unreliable: gamma=[1, 2, 3] used in the fit are ceiling-saturated.
      warns: Fit for {'estimator': 'infonce'}: the mean train_ceiling_fraction of the rungs at gamma=[1, 2, 3] lies above Evaluation(warn_ceiling_fraction_above=0.85) of their own ceiling. An extrapolati
      warns: The chosen epoch may be unreliable. 92% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(120) = 6.9069 bits. InfoNCE cannot give more than this when each evaluation scores 120 held-out rows. The value is above Evaluation(warn
      warns: gamma=1: the smallest data subset has 1200 samples. Below about 1271 the held-out partition of a chunk cannot fill one evaluation batch (Training(batch_size=128), Split(train_fraction=0.9)).
  dimensionality(x, y) on 600 rows of six channels that share three directions, 60 epochs
  dimensionality(x, y), Estimator('infonce')                 returns dimension_at_most 3
      warns: Dimensionality: the reference fits' MI (... bits) is near its evaluation ceiling (5.907 bits, the log of the held-out rows that one evaluation scores). The ceiling may have set the plateau.
      warns: Dimensionality: the reported dimension of split(s) [0] is among the last 2 values of the grid, so fewer than dimensionality(confirm_steps=3) values in a row confirm it. Pass dimensionality(e
      warns: The chosen epoch may be unreliable. 83% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling (... bits). That share is above
      warns: The held-out MI (... bits) is near its ceiling of log(60) = 5.9069 bits. InfoNCE cannot give more than this when each evaluation scores 60 held-out rows. The value is above Evaluation(warn_c
  dimensionality(x, y), Estimator('smile')                   returns dimension_at_most 8
      warns: Dimensionality: the curve of split(s) [0] reached 95% of its plateau only at the reference embedding_dim=8. The reported dimension then equals the reference and bounds nothing below it. Pass
  dimensionality(x, y), Estimator('tuba')                    returns dimension_at_most 8
      warns: Dimensionality: the curve of split(s) [0] reached 95% of its plateau only at the reference embedding_dim=8. The reported dimension then equals the reference and bounds nothing below it. Pass
  dimensionality(x, y), Estimator('nwj')                     returns dimension_at_most 3
      warns: Dimensionality: the reported dimension of split(s) [0] is among the last 2 values of the grid, so fewer than dimensionality(confirm_steps=3) values in a row confirm it. Pass dimensionality(e
  a call that writes the thresholds of the ceiling, on 400 rows, 3 epochs
  Estimator('infonce') and the three thresholds              returns 0.0140 bits
  Estimator('smile') and the three thresholds                returns 0.0140 bits
      warns: These settings have no effect in this call and are ignored: Evaluation(warn_ceiling_fraction_above=...) and Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('infonce') only).
  Estimator('tuba') and the three thresholds                 returns 0.0140 bits
      warns: These settings have no effect in this call and are ignored: Evaluation(warn_ceiling_fraction_above=...) and Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('infonce') only).
  Estimator('nwj') and the three thresholds                  returns 0.0000 bits
      warns: These settings have no effect in this call and are ignored: Evaluation(warn_ceiling_fraction_above=...) and Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('infonce') only).
  Estimator('ksg') and the three thresholds                  returns 0.9083 bits
      warns: These settings have no effect in this call and are ignored: Training(max_epochs=...), Evaluation(saturated_above_ceiling_fraction=...), Evaluation(warn_ceiling_fraction_above=...) and Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('ksg') trains no network and estimates on every row).
  sweep_grid={'estimator': ['infonce', 'smile']}, thresholds returns 0.0140 0.0140 bits
  Estimator('infonce'), sweep_grid over warn_ceiling_fraction_above                  returns 0.0140 0.0140 bits
  Estimator('infonce'), sweep_grid over saturated_above_ceiling_fraction             returns 0.0140 0.0140 bits
  Estimator('infonce'), sweep_grid over warn_saturated_epoch_fraction_above          returns 0.0140 0.0140 bits
  Estimator('smile'), sweep_grid over warn_ceiling_fraction_above                    ValueError: sweep_grid varies 'warn_ceiling_fraction_above', but nothing in this call reads Evaluation(warn_ceiling_fraction_above=...) (Estimator('infonce') only). Every configuration would give the same result. Remove 'warn_ceiling_fraction_above' from the grid.
  Estimator('smile'), sweep_grid over saturated_above_ceiling_fraction               returns 0.0140 0.0140 bits
  Estimator('smile'), sweep_grid over warn_saturated_epoch_fraction_above            ValueError: sweep_grid varies 'warn_saturated_epoch_fraction_above', but nothing in this call reads Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('infonce') only). Every configuration would give the same result. Remove 'warn_saturated_epoch_fraction_above' from the grid.
  the note about few held-out rows that ends each warning about the held-out curve, on 300 rows
  Estimator('infonce'): The curve scores only 30 held-out rows, fewer than one training batch, so its noise is large and its ceiling of log(30) low.
  Estimator('smile'): The curve scores only 30 held-out rows, fewer than one training batch, so its noise is large.
  Estimator('tuba'): The curve scores only 30 held-out rows, fewer than one training batch, so its noise is large.
  Estimator('nwj'): The curve scores only 30 held-out rows, fewer than one training batch, so its noise is large.
  the lines of the log about an evaluation in blocks, Evaluation(max_eval_rows=32, test_eval_rows='full',
  train_eval_rows='full')
  Estimator('infonce') logs: ... Each block uses its own rows as negatives, so the InfoNCE ceiling is log(20) and the precision is that of all 40 rows.
  Estimator('infonce') logs: ... Each block uses its own rows as negatives, so the InfoNCE ceiling is log(32) and the precision is that of all 320 rows.
  Estimator('smile') logs: ... Each block uses its own rows as negatives, so the InfoNCE ceiling is log(20) and the precision is that of all 40 rows.
  Estimator('smile') logs: ... Each block uses its own rows as negatives, so the InfoNCE ceiling is log(32) and the precision is that of all 320 rows.

PART 7. A random split of windows that move (R88)
  mi(x, y, window_size=10) on 3000 samples. A window moves by less than one step each epoch when
  Training(use_random_window_offset=True), the default of mi(). A moved window of the training reads
  samples of the window after it.
  window_size=10, random split                                                   returns 0.009572 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 10 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 20 from the start of its place. A held-out row therefore shares samples with the row before it when that row is in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that average
  window_size=10, random split, use_random_window_offset=True                    returns 0.009572 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 10 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 20 from the start of its place. A held-out row therefore shares samples with the row before it when that row is in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that average
  window_size=10, random split, use_random_window_offset=False                   returns 0.010717 bits
  window_size=10, step_size=5, random split                                      returns 0.015862 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 5 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 15 from the start of its place. A held-out row therefore shares samples with up to 3 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averag
  window_size=10, step_size=5, random split, use_random_window_offset=False      returns 0.016629 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 5 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 2 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows t
  window_size=10, step_size=20, random split                                     returns 0.006750 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 20 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 30 from the start of its place. A held-out row therefore shares samples with the row before it when that row is in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that average
  window_size=10, step_size=1, random split                                      returns 0.247258 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 1 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 18 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows
  window_size=1, random split                                                    returns 0.339713 bits
  rows as they are given, random split                                           returns 0.339713 bits
  window_size=10, blocked split, split_gap_fraction=0.0                          returns 0.009387 bits
      warns: Split(split_method='blocked') may let a training row and a held-out row share samples. Consecutive rows start 10 apart and cover 10 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 20 from the start of its place. With a gap of 0 rows around a held-out block, the nearest training row starts 10 away from a held-out row, so a training row and a held-out row can share up to 10. Increase Split(split_gap_fraction=...
  window_size=10, blocked split, split_gap_fraction=0.0, use_random_window_offset=False returns 0.010322 bits
  window_size=10, blocked split with its default gap                             returns 0.007799 bits
  transfer_entropy(source, target, history_window=3) on the first channel of each signal
  stride=1, random split                                                         returns 0.000377 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 1 apart and cover 4 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 6 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows th
  stride=1, random split, use_random_window_offset=False                         returns 0.000377 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 1 apart and cover 4 each, in the units of window_size or, for a quantity over time, in steps of its grid. A held-out row therefore shares samples with up to 6 rows around it, most of them in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages over positions, treats those rows as copies of the held-out one. Its held-out curve then follows th
  stride=4, random split                                                         returns 0.000000 bits
      warns: Split(split_method='random') draws the held-out rows from rows that share samples. Consecutive rows start 4 apart and cover 4 each, in the units of window_size or, for a quantity over time, in steps of its grid. A training row moves by less than one step each epoch, so it reaches 8 from the start of its place. A held-out row therefore shares samples with the row before it when that row is in training. An encoder that responds to a pattern wherever it occurs in a row, such as a recurrent one or a CNN that averages o
  stride=4, random split, use_random_window_offset=False                         returns 0.000000 bits
  the rows that the warning of the random split names, for rows that start `step` samples apart and
  cover `span` samples each. A training row that moves starts up to one step later. The blocked split
  reads its reach as the span plus one step. A shift of whole samples is at most step - 1 samples.
  63 of 63 geometries: the warning names the rows within the reach, or no row lies within it
  and the call gives no warning
  7 of 63 geometries: a shift of whole samples reaches fewer rows than the reach
      step 2, span 1, moving: 1 rows within the reach, 0 with a shift of whole samples
      step 2, span 3, moving: 3 rows within the reach, 2 with a shift of whole samples
      step 2, span 5, moving: 5 rows within the reach, 4 with a shift of whole samples
      step 3, span 1, moving: 1 rows within the reach, 0 with a shift of whole samples
      step 3, span 10, moving: 7 rows within the reach, 6 with a shift of whole samples
      step 5, span 1, moving: 1 rows within the reach, 0 with a shift of whole samples
      step 10, span 1, moving: 1 rows within the reach, 0 with a shift of whole samples

PART 8. A last batch of one row (R80)
  mi(x, y) on 400 rows with seed=0. The default split leaves 321 rows to train on, so a batch size of 64,
  of 160 or of 320 leaves a last batch of one row in every epoch. Each call trains for 6 epochs.
  Estimator('infonce'), batch_size=64  a last batch of   1 rows  returns 0.0391 bits
  Estimator('infonce'), batch_size=160 a last batch of   1 rows  returns 0.0161 bits
  Estimator('infonce'), batch_size=320 a last batch of   1 rows  returns 0.0091 bits
  Estimator('infonce'), batch_size=107 a last batch of 107 rows  returns 0.0193 bits
  Estimator('infonce'), batch_size=128 a last batch of  65 rows  returns 0.0194 bits
  Estimator('infonce'), batch_size=60  a last batch of  21 rows  returns 0.0426 bits
  Estimator('smile'), batch_size=64  a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('smile'), batch_size=160 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('smile'), batch_size=320 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('smile'), batch_size=107 a last batch of 107 rows  returns 0.0193 bits
  Estimator('smile'), batch_size=128 a last batch of  65 rows  returns 0.0194 bits
  Estimator('smile'), batch_size=60  a last batch of  21 rows  returns 0.0426 bits
  Estimator('tuba'), batch_size=64  a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('tuba'), batch_size=160 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('tuba'), batch_size=320 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('tuba'), batch_size=107 a last batch of 107 rows  returns 0.0193 bits
  Estimator('tuba'), batch_size=128 a last batch of  65 rows  returns 0.0194 bits
  Estimator('tuba'), batch_size=60  a last batch of  21 rows  returns 0.0427 bits
  Estimator('nwj'), batch_size=64  a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('nwj'), batch_size=160 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('nwj'), batch_size=320 a last batch of   1 rows  returns nan bits  warns: The network failed to train.
  Estimator('nwj'), batch_size=107 a last batch of 107 rows  returns 0.0000 bits
  Estimator('nwj'), batch_size=128 a last batch of  65 rows  returns 0.0000 bits
  Estimator('nwj'), batch_size=60  a last batch of  21 rows  returns 0.0000 bits
  the same rows with InfoNCE and Model(norm_layer='batch')
  batch_size=64, a last batch of 1 row     ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 8])
  batch_size=128, a last batch of 65 rows  returns 0.052271 bits

197 calls, 28 of them stop with an error
"""

import builtins
import copy
import hashlib
import logging
import re
import types
import warnings

import numpy as np
import torch
from torch.optim import lr_scheduler

import neural_mi as nmi
from neural_mi.data.rows import RowGeometry
from neural_mi.training import trainer as trainer_module
from neural_mi.training.augmentations import apply_augmentations
from neural_mi.training.optim import build_optimizer_and_scheduler
from neural_mi.training.split import block_layout, create_blocked_split, split_rows
from neural_mi.training.trainer import Trainer

QUIET = dict(show_progress=False, verbose=False, seed=1, device='cpu')
# The warnings that say nothing about the entries of this script.
EVERY_RUN = ('does not rise', 'best epoch', 'windows reach', 'rows reach', 'Every held-out MI', 'exceeds the',
             'No held-out MI', 'was still rising', 'stays within', 'falls short', 'The held-out set',
             'fewer rows than one batch', 'is negative', 'MI goes negative', 'never dropped below', 'was raised',
             'weighs the reconstruction', 'a term learned nothing')
TOTALS = {'calls': 0, 'stops': 0}


def print(line: str = '') -> None:  # noqa: A001
    """Print a line without the spaces that a cut text leaves at its end."""
    builtins.print(line.rstrip())


def bits(result, digits: int = 6) -> str:
    """The estimate of each row of a result, in bits."""
    return ' '.join(f"{v:.{digits}f}" for v in result.dataframe['estimate_mean']) + " bits"


def run(label, call, value=bits, width=92, cut=230):
    """Print what ``call`` returns or the error that stops it, with its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            outcome = "returns " + value(call())
        except Exception as error:  # the probe prints every outcome
            outcome = f"{type(error).__name__}: {' '.join(str(error).split())[:cut + 60]}"
            TOTALS['stops'] += 1
    TOTALS['calls'] += 1
    print(f"  {label:{width}s} {outcome}")
    counts = {}
    for w in caught:
        text = re.sub(r"\(-?\d+\.\d+ bits\)", "(... bits)", ' '.join(str(w.message).split()))[:cut]
        if not any(part in text for part in EVERY_RUN):
            counts[text] = counts.get(text, 0) + 1
    for text, count in sorted(counts.items()):
        print(f"      warns{'' if count == 1 else f' ({count} times)'}: {text}")


class Trainings:
    """A record of each training of a call: the results of the run, the learning rate after the last epoch and the
    loss of the decoders of each epoch. It replaces three functions of the trainer while a call runs and puts them
    back afterwards."""

    def __init__(self):
        self.runs = []

    def __enter__(self):
        record = self
        self._kept = (Trainer.train, trainer_module._Checkpoints.keep, Trainer._reconstruction_loss)
        train, keep, loss = self._kept

        def spy_train(trainer, dataset, settings):
            record.runs.append({'trainer': trainer, 'decoders': {}})
            run_ = train(trainer, dataset, settings)
            record.runs[-1].update(results=run_.results, rate=trainer.optimizer.param_groups[0]['lr'])
            return run_

        def spy_keep(checkpoints, epoch, state, history):
            trainer = record.runs[-1]['trainer']
            record.runs[-1]['decoders'][epoch] = {
                name: copy.deepcopy(getattr(trainer, name).state_dict())
                for name in ('decoder_x', 'decoder_y') if getattr(trainer, name) is not None}
            return keep(checkpoints, epoch, state, history)

        def spy_loss(trainer, x, y):
            reported = loss(trainer, x, y)
            loaded = {name: copy.deepcopy(getattr(trainer, name).state_dict())
                      for name in ('decoder_x', 'decoder_y') if getattr(trainer, name) is not None}
            by_epoch = {}
            for epoch, states in record.runs[-1]['decoders'].items():
                for name, state in states.items():
                    getattr(trainer, name).load_state_dict(state)
                by_epoch[epoch] = loss(trainer, x, y)
            for name, state in loaded.items():
                getattr(trainer, name).load_state_dict(state)
            record.runs[-1]['loss_by_epoch'] = by_epoch
            return reported

        Trainer.train, trainer_module._Checkpoints.keep, Trainer._reconstruction_loss = spy_train, spy_keep, spy_loss
        return self

    def __exit__(self, *error):
        Trainer.train, trainer_module._Checkpoints.keep, Trainer._reconstruction_loss = self._kept
        for run_ in self.runs:
            run_.pop('trainer')


# ---------------------------------------------------------------------------------------------------------------
# Part 1. coding_precision() and the network of the reported estimate
# ---------------------------------------------------------------------------------------------------------------

def precision_line(result, trainings) -> str:
    """The estimate of the clean data, the row of each level and the epochs of the baseline network."""
    details, frame = result.details[0], result.dataframe
    rows = ' '.join(f"{level:g}:{value:.4f}" for level, value in zip(frame['corruption_level'], frame['estimate_mean']))
    trained = trainings.runs[0]['results']
    same = abs(frame['estimate_mean'].iloc[0] - details['baseline_mi']) <= 1e-9 * abs(details['baseline_mi'])
    return (f"estimate {details['baseline_mi']:.4f} bits, threshold {details['threshold_mi']:.4f} | rows {rows} | "
            f"coding_precision {details['coding_precision']} | best epoch {trained['best_epoch']}, conservative "
            f"epoch {trained.get('conservative_epoch')} | the row at level 0 is the estimate: "
            f"{'yes' if same else 'NO'}")


def part_1() -> None:
    print("PART 1. coding_precision() and the network of the reported estimate (R81)")
    rng = np.random.default_rng(81)
    x = rng.standard_normal((1500, 4))
    y = x + 0.3 * rng.standard_normal((1500, 4))
    levels = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    print("  the signals: 1500 rows of four channels, y = x + 0.3 * noise. Each call trains one network for 40")
    print("  epochs and scores it on x rounded or with noise at six levels.")

    def call(label, **settings):
        with Trainings() as trainings:
            run(label, lambda: nmi.coding_precision(x, y, corruption_levels=levels,
                                                    training=nmi.Training(max_epochs=40), **settings, **QUIET),
                value=lambda result: precision_line(result, trainings), width=58, cut=150)

    for estimator in ('infonce', 'smile'):
        for peak_fraction in (1.0, 0.8, 0.5):
            for method in ('rounding', 'noise'):
                call(f"{estimator}, peak_fraction={peak_fraction}, {method!r}", corruption_method=method,
                     estimator=nmi.Estimator(estimator), evaluation=nmi.Evaluation(peak_fraction=peak_fraction),
                     **({'n_noise_draws': 5} if method == 'noise' else {}))
    call("peak_fraction=0.5, corrupted_signal='both'", corrupted_signal='both',
         evaluation=nmi.Evaluation(peak_fraction=0.5))
    call("peak_fraction=0.5, epoch_selection_method='peak'",
         evaluation=nmi.Evaluation(peak_fraction=0.5, epoch_selection_method='peak'))
    call("peak_fraction=0.5, Model(use_decoder=True)", model=nmi.Model(use_decoder=True),
         evaluation=nmi.Evaluation(peak_fraction=0.5))
    call("peak_fraction=0.5, Model(use_variational=True)", model=nmi.Model(use_variational=True),
         evaluation=nmi.Evaluation(peak_fraction=0.5))
    call("peak_fraction=0.5, Model(critic='concat')", model=nmi.Model(critic='concat'),
         evaluation=nmi.Evaluation(peak_fraction=0.5))
    print("  records of spikes: 300 windows of one second, the spike times of y follow those of x")
    from neural_mi import generators
    spikes_x, spikes_y, _ = generators.generate_spike_pair(n_windows=300, window_size=1.0, coding='timing', seed=0)
    for peak_fraction in (1.0, 0.5):
        with Trainings() as trainings:
            run(f"nmi.Spikes, peak_fraction={peak_fraction}, 'noise'",
                lambda: nmi.coding_precision(
                    nmi.Spikes(spikes_x), nmi.Spikes(spikes_y), corruption_levels=[0.01, 0.05, 0.3],
                    corruption_method='noise', n_noise_draws=3, window_size=1.0,
                    training=nmi.Training(max_epochs=30, batch_size=64, use_random_window_offset=False),
                    evaluation=nmi.Evaluation(peak_fraction=peak_fraction), **QUIET),
                value=lambda result: precision_line(result, trainings), width=58, cut=150)
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 2. The scheduler of the learning rate
# ---------------------------------------------------------------------------------------------------------------

class PlateauOfTheCaller(lr_scheduler.ReduceLROnPlateau):
    """A scheduler of a caller that is a class of ReduceLROnPlateau."""


class PlateauThatForwards(lr_scheduler.ReduceLROnPlateau):
    """Its constructor passes every keyword on."""
    def __init__(self, optimizer, **keywords):
        super().__init__(optimizer, **keywords)


class PlateauThatSetsItsMode(lr_scheduler.ReduceLROnPlateau):
    """Its constructor takes keywords and passes a mode of its own."""
    def __init__(self, optimizer, **keywords):
        super().__init__(optimizer, mode='max', **keywords)


class PlateauWithoutKeywords(lr_scheduler.ReduceLROnPlateau):
    """Its constructor takes the optimiser alone."""
    def __init__(self, optimizer):
        super().__init__(optimizer, factor=0.5)


SCHEDULERS = (
    ("scheduler=None", None, {}),
    ("scheduler='plateau'", 'plateau', {}),
    ("scheduler='plateau', scheduler_params={'mode': 'min'}", 'plateau', {'mode': 'min'}),
    ("scheduler=ReduceLROnPlateau", lr_scheduler.ReduceLROnPlateau, {}),
    ("scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'max'}", lr_scheduler.ReduceLROnPlateau, {'mode': 'max'}),
    ("scheduler=ReduceLROnPlateau, scheduler_params={'mode': 'min'}", lr_scheduler.ReduceLROnPlateau, {'mode': 'min'}),
    ("scheduler=ReduceLROnPlateau, scheduler_params={'factor': 0.5, 'patience': 3}", lr_scheduler.ReduceLROnPlateau,
     {'factor': 0.5, 'patience': 3}),
    ("scheduler=a class of ReduceLROnPlateau", PlateauOfTheCaller, {}),
    ("scheduler=a class of it that forwards every keyword", PlateauThatForwards, {}),
    ("scheduler=a class of it that sets mode='max' itself", PlateauThatSetsItsMode, {}),
    ("scheduler=a class of it that takes no keyword and sets no mode", PlateauWithoutKeywords, {}),
    ("scheduler='step', scheduler_params={'step_size': 20}", 'step', {'step_size': 20}),
    ("scheduler=StepLR, scheduler_params={'step_size': 20}", lr_scheduler.StepLR, {'step_size': 20}),
    ("scheduler='cosine'", 'cosine', {}),
    ("scheduler=CosineAnnealingLR, scheduler_params={'T_max': 60}", lr_scheduler.CosineAnnealingLR, {'T_max': 60}),
    ("scheduler='cosine_warmup'", 'cosine_warmup', {}),
    ("scheduler=ExponentialLR, scheduler_params={'gamma': 0.9}", lr_scheduler.ExponentialLR, {'gamma': 0.9}),
)


def rate_after(scheduler, params, curve) -> str:
    """The scheduler that the library builds and the learning rate after it stepped through ``curve`` as the trainer
    steps it, from a learning rate of 1e-3."""
    settings = {'learning_rate': 1e-3, 'max_epochs': len(curve), 'scheduler': scheduler, 'scheduler_params': params}
    optimizer, built = build_optimizer_and_scheduler(settings, torch.nn.Linear(2, 2))
    if built is None:
        return "no scheduler"
    for value in curve:
        optimizer.step()
        trainer_module._step_scheduler(built, float(value))
    mode = f", mode {built.mode!r}" if hasattr(built, 'mode') else ""
    return f"{type(built).__name__}{mode}: {optimizer.param_groups[0]['lr']:.1e}"


def part_2() -> None:
    print("PART 2. The scheduler of the learning rate (R82)")
    rising = np.linspace(0.1, 2.0, 60)
    flat = np.concatenate([np.linspace(0.1, 2.0, 20), np.full(40, 2.0)])
    print("  the scheduler that the library builds and the learning rate after 60 epochs, from 1e-3. The trainer")
    print("  steps ReduceLROnPlateau with the held-out MI of the epoch. On a value that rises at every epoch a")
    print("  scheduler that follows the held-out MI keeps 1e-3. On a value that rises for 20 epochs and stays for")
    print("  40 it lowers the rate.")
    for label, scheduler, params in SCHEDULERS:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            print(f"  {label:80s} rising: {rate_after(scheduler, params, rising):42s} "
                  f"rising, then flat: {rate_after(scheduler, params, flat)}")
    rng = np.random.default_rng(85)
    x = rng.standard_normal((1200, 6))
    y = x[:, :3] + 0.5 * rng.standard_normal((1200, 3))
    print("  mi(x, y) on 1200 rows with Training(max_epochs=60, patience=60) and each scheduler")
    for label, scheduler, params in SCHEDULERS:
        with Trainings() as trainings:
            given = {'scheduler_params': params} if params else {}
            run(label, lambda: nmi.mi(x, y, training=nmi.Training(max_epochs=60, patience=60, scheduler=scheduler,
                                                                  **given), **QUIET),
                value=lambda result: f"{bits(result)}, learning rate after the last epoch "
                                     f"{trainings.runs[0]['rate']:.1e}", width=80)
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 3. A blocked split whose blocks do not fit
# ---------------------------------------------------------------------------------------------------------------

def part_3() -> None:
    print("PART 3. A blocked split whose blocks do not fit (R84)")
    print("  create_blocked_split(n, train_fraction, n_test_blocks, gap_fraction) for n from 2 to 60, five shares of")
    print("  training rows, eight numbers of blocks and two gaps. The starts of k blocks of b rows lie at least")
    print("  b + 1 rows apart, so the blocks fit when n is at least k * (b + 1). When the share of training rows is")
    print("  less than one row, every row is held out.")
    outcomes, digest = {}, hashlib.sha256()
    for n in range(2, 61):
        for fraction in (0.1, 0.2, 0.5, 0.8, 0.9):
            for blocks in (1, 2, 3, 5, 10, 20, 40, 60):
                for gap in (0.0, 0.5):
                    n_test, k, block, _ = block_layout(n, fraction, blocks, gap)
                    fits = n_test == 0 or n - k * block >= k
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        try:
                            train, test = create_blocked_split(n, fraction, blocks, np.random.RandomState(7),
                                                               gap_fraction=gap)
                            random = any('cannot place its held-out blocks' in str(w.message) for w in caught)
                            outcome = "a random split with the warning" if random else "blocks"
                            if len(train) == 0:
                                outcome = ("the warning about the blocks and no training row" if random
                                           else "no training row and no warning")
                        except ValueError as error:
                            outcome = ("the error of numpy" if 'larger sample than population' in str(error)
                                       else "the refusal of the library that no row is left to train on"
                                       if 'no row is left to train on' in str(error)
                                       else f"the error {' '.join(str(error).split())[:60]!r}")
                    held_out = "every row is held out" if n_test == n else "the blocks do not fit"
                    key = ("the blocks fit" if fits else held_out, outcome)
                    outcomes[key] = outcomes.get(key, 0) + 1
                    if fits and outcome == "blocks":
                        digest.update(repr((n, fraction, blocks, gap, np.asarray(train).tolist(),
                                            np.asarray(test).tolist())).encode())
    for (fit, outcome), count in sorted(outcomes.items()):
        print(f"  {fit}: {count} combinations give {outcome}")
    print(f"  digest of every split whose blocks fit: {digest.hexdigest()[:16]}")
    rng = np.random.default_rng(84)
    x = rng.standard_normal((100, 3))
    y = x + rng.standard_normal((100, 3))
    print("  mi(x, y) on 100 rows with Split(train_fraction=0.2, n_test_blocks=k): 80 rows are held out. Five")
    print("  blocks of 16 rows need 85 rows and fit. 40 blocks of two rows need 120 rows. 50 blocks of one row need")
    print("  100 rows and fit. 51 blocks need 102 rows.")
    for blocks, gap in ((5, 0.0), (40, 0.0), (50, 0.0), (51, 0.0), (60, 0.0), (60, None), (80, 0.0), (200, 0.0)):
        gap_text = "" if gap is None else f", split_gap_fraction={gap}"
        given = {} if gap is None else {'split_gap_fraction': gap}
        split = nmi.Split(train_fraction=0.2, n_test_blocks=blocks, **given)
        run(f"Split(train_fraction=0.2, n_test_blocks={blocks}{gap_text})",
            lambda: nmi.mi(x, y, split=split, training=nmi.Training(max_epochs=3), **QUIET), width=64)
    print("  mi(x, y) on 30 rows with Split(train_fraction=0.5, n_test_blocks=k, split_gap_fraction=0.0)")
    for blocks in (7, 8, 15, 30):
        run(f"Split(train_fraction=0.5, n_test_blocks={blocks}, split_gap_fraction=0.0)",
            lambda: nmi.mi(x[:30], y[:30], split=nmi.Split(train_fraction=0.5, n_test_blocks=blocks,
                                                            split_gap_fraction=0.0),
                           training=nmi.Training(max_epochs=3), **QUIET), width=64)
    print("  mi(x, y, window_size=...) on 1000 samples with Split(train_fraction=0.2, n_test_blocks=501). The blocks")
    print("  have no room in the rows of any of these calls. Windows share samples when they overlap or move.")
    x = rng.standard_normal((1000, 3))
    y = x + rng.standard_normal((1000, 3))
    for settings, moves in (({'window_size': 10}, True), ({'window_size': 10}, False),
                            ({'window_size': 10, 'step_size': 5}, True), ({'window_size': 10, 'step_size': 5}, False),
                            ({'window_size': 1}, True)):
        label = ', '.join(f"{name}={value}" for name, value in settings.items())
        run(f"{label}{'' if moves else ', use_random_window_offset=False'}",
            lambda: nmi.mi(x, y, split=nmi.Split(train_fraction=0.2, n_test_blocks=501),
                           training=nmi.Training(max_epochs=2, use_random_window_offset=moves), **settings, **QUIET),
            width=64, cut=420)
    print("  Calls on few rows with Split(split_method=..., train_fraction=...). A share of less than one row leaves")
    print("  no row to train on. 0.067 of 15 rows is 1.005 rows.")
    x = rng.standard_normal((15, 3))
    y = x + rng.standard_normal((15, 3))
    few = dict(training=nmi.Training(max_epochs=2), **QUIET)
    for method in ('blocked', 'random'):
        for rows, fraction in ((15, 0.05), (15, 0.066), (15, 0.067), (1, 0.9)):
            run(f"mi, {rows} {'row' if rows == 1 else 'rows'}, {method!r}, train_fraction={fraction}",
                lambda: nmi.mi(x[:rows], y[:rows], split=nmi.Split(split_method=method, train_fraction=fraction), **few),
                width=64)
        share = nmi.Split(split_method=method, train_fraction=0.05)
        run(f"conditional_mi, 15 rows, {method!r}, train_fraction=0.05",
            lambda: nmi.conditional_mi(x, y, given=y[:, :1], split=share, **few), width=64)
        run(f"coding_precision, 15 rows, {method!r}, train_fraction=0.05",
            lambda: nmi.coding_precision(x, y, corruption_levels=[0.5], split=share, **few), width=64)
        run(f"dimensionality, 15 rows, {method!r}, train_fraction=0.05",
            lambda: nmi.dimensionality(x, y, embedding_dims=[1], reference_dim=2, n_restarts=1, split=share, **few),
            width=64)
        run(f"dimensionality, 300 rows, {method!r}, train_fraction=0.001",
            lambda: nmi.dimensionality(np.tile(x, (20, 1)), np.tile(y, (20, 1)), embedding_dims=[1], reference_dim=2,
                                       n_restarts=1, split=nmi.Split(split_method=method, train_fraction=0.001),
                                       **few), width=64)
        run(f"mi with KSG, 15 rows, {method!r}, train_fraction=0.05",
            lambda: nmi.mi(x, y, estimator=nmi.Estimator('ksg'), split=share, **QUIET), width=64)
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 4. The reconstruction loss of the decoders
# ---------------------------------------------------------------------------------------------------------------

def decoder_line(result, trainings) -> str:
    """The estimate and, for each network of the call, the reported loss beside the loss of two epochs."""
    lines = []
    for trained in trainings.runs:
        results, by_epoch = trained['results'], trained['loss_by_epoch']
        best, last = results['best_epoch'], max(by_epoch)
        lines.append(f"decoder_recon_loss {results['decoder_recon_loss']:.6f} | best epoch {best} of {last + 1}: "
                     f"{by_epoch[best]:.6f} | last epoch: {by_epoch[last]:.6f}"
                     + (f" | conservative epoch {results['conservative_epoch']}"
                        if results.get('conservative_epoch') is not None else ""))
    return f"{bits(result)} | " + ' || '.join(lines)


def part_4() -> None:
    print("PART 4. The reconstruction loss of the decoders (R85)")
    rng = np.random.default_rng(85)
    x = rng.standard_normal((300, 10))
    y = x[:, :3] + 0.5 * rng.standard_normal((300, 3))
    z = rng.standard_normal((300, 2))
    long_x = rng.standard_normal((3000, 4))
    long_y = long_x[:, :2] + 0.5 * rng.standard_normal((3000, 2))
    print("  the signals: 300 rows, x of ten channels and y = the first three of x + 0.5 * noise. Each line gives")
    print("  the estimate, the reported loss, the loss with the decoders of the best epoch and the loss with the")
    print("  decoders of the last epoch.")

    def call(label, function=None, model=None, training=None, **settings):
        function = function or (lambda **kw: nmi.mi(x, y, **kw))
        training = {'max_epochs': 80, 'patience': 80, 'learning_rate': 5e-3, **(training or {})}
        with Trainings() as trainings:
            run(label, lambda: function(model=nmi.Model(use_decoder=True, **(model or {})),
                                        training=nmi.Training(**training), **settings, **QUIET),
                value=lambda result: decoder_line(result, trainings), width=62)

    call("the default weight of the reconstruction (0.001)")
    call("reconstruction_weight=1.0", model={'reconstruction_weight': 1.0})
    call("reconstruction_weight=1.0, learning_rate=2e-2, 60 epochs", model={'reconstruction_weight': 1.0},
         training={'learning_rate': 2e-2, 'max_epochs': 60, 'patience': 60})
    call("reconstruction_weight=1.0, peak_fraction=0.5", model={'reconstruction_weight': 1.0},
         evaluation=nmi.Evaluation(peak_fraction=0.5))
    call("reconstruction_weight=1.0, epoch_selection_method='peak'", model={'reconstruction_weight': 1.0},
         evaluation=nmi.Evaluation(epoch_selection_method='peak'))
    call("reconstruction_weight=1.0, use_variational=True", model={'reconstruction_weight': 1.0,
                                                                  'use_variational': True})
    call("reconstruction_weight=1.0, Estimator('smile')", model={'reconstruction_weight': 1.0},
         estimator=nmi.Estimator('smile'))
    call("reconstruction_weight=1.0, 10 epochs (the best epoch is late)", model={'reconstruction_weight': 1.0},
         training={'max_epochs': 10, 'patience': 10})
    call("reconstruction_weight=1.0, encoder='cnn', 600 windows of 5", model={'reconstruction_weight': 1.0,
                                                                           'encoder': 'cnn'},
         function=lambda **kw: nmi.mi(long_x, long_y, window_size=5, **kw),
         training={'max_epochs': 40, 'patience': 40, 'use_random_window_offset': False})
    call("conditional_mi(x, y, given=z), reconstruction_weight=1.0", model={'reconstruction_weight': 1.0},
         function=lambda **kw: nmi.conditional_mi(x, y, given=z, **kw), training={'max_epochs': 40, 'patience': 40})
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 5. Three augmentations of images
# ---------------------------------------------------------------------------------------------------------------

def images(rng, height: int, width: int):
    """300 images of one channel that mix three latent values, and a signal of the three values with noise."""
    latent = rng.standard_normal((300, 3))
    patterns = rng.standard_normal((3, height, width))
    image = np.einsum('nk,khw->nhw', latent, patterns)[:, None] + 0.5 * rng.standard_normal((300, 1, height, width))
    return image.astype(np.float32), (latent + 0.5 * rng.standard_normal((300, 3))).astype(np.float32)


def part_5() -> None:
    print("PART 5. The rotation, the crop and the blur of images (R86)")
    rng = np.random.default_rng(86)
    wide, square, small = images(rng, 6, 10), images(rng, 6, 6), images(rng, 4, 4)
    model = nmi.Model(encoder='cnn2d', encoder_y='mlp')
    print("  mi(images, y) with Model(encoder='cnn2d', encoder_y='mlp') and an augmentation of the images. The")
    print("  images have 300 rows of one channel. Each call trains for 10 epochs.")

    def call(label, data, both=False, **augmentations):
        given = ({'augmentation_params': augmentations} if both
                 else {'augmentation_params_x': augmentations, 'augmentation_params_y': {}})
        run(label, lambda: nmi.mi(*data, model=model, training=nmi.Training(max_epochs=10, batch_size=64, **given),
                                  **QUIET), width=62)

    call("no augmentation, images of 6 by 10", wide)
    call("random_rotation_90=True, images of 6 by 10", wide, random_rotation_90=True)
    call("random_rotation_90=True, images of 6 by 6", square, random_rotation_90=True)
    call("random_rotation_90=True, images of 4 by 4", small, random_rotation_90=True)
    call("random_crop=True (padding 4), images of 4 by 4", small, random_crop=True)
    call("random_crop={'padding': 3}, images of 4 by 4", small, random_crop={'padding': 3})
    for padding in (0, 4, 5, 6, 10):
        call(f"random_crop={{'padding': {padding}}}, images of 6 by 10", wide, random_crop={'padding': padding})
    call("gaussian_blur=True (kernel_size 3), images of 6 by 10", wide, gaussian_blur=True)
    for size in (1, 2, 3, 4, 5, 6):
        call(f"gaussian_blur={{'kernel_size': {size}}}, images of 6 by 10", wide, gaussian_blur={'kernel_size': size})
    call("augmentation_params with gaussian_blur={'kernel_size': 4}", wide, both=True,
         gaussian_blur={'kernel_size': 4})
    call("augmentation_params with random_rotation_90=True, 6 by 6", square, both=True, random_rotation_90=True)
    flat = rng.standard_normal((300, 4))
    run("gaussian_blur={'kernel_size': 4}, rows of 4 channels, no images",
        lambda: nmi.mi(flat, flat + rng.standard_normal((300, 4)), training=nmi.Training(
            max_epochs=10, augmentation_params_x={'gaussian_blur': {'kernel_size': 4}}, augmentation_params_y={}),
            **QUIET), width=62)
    print("  apply_augmentations(batch, {...}) on a batch of 8 rows of two channels")

    def applied(label, shape, augmentations, same_as=None):
        def value(out):
            if same_as is None:
                return f"a batch of shape {tuple(out.shape)}"
            torch.manual_seed(0)
            other = apply_augmentations(batch.clone(), same_as)
            return f"a batch of shape {tuple(out.shape)}, equal to the batch of {same_as}: {torch.equal(out, other)}"
        torch.manual_seed(5)
        batch = torch.randn(8, 2, *shape)
        torch.manual_seed(0)
        run(label, lambda: apply_augmentations(batch.clone(), augmentations), value=value, width=62)

    for shape in ((5, 5), (6, 10), (10, 6), (1, 1), (1, 3)):
        applied(f"random_rotation_90 on rows of {shape[0]} by {shape[1]}", shape, {'random_rotation_90': True})
    for shape in ((4, 4), (6, 10), (10, 6)):
        for padding in (min(shape) - 1, min(shape)):
            applied(f"random_crop with padding {padding} on rows of {shape[0]} by {shape[1]}", shape,
                    {'random_crop': {'padding': padding}})
    for size in (2, 4, 6):
        applied(f"gaussian_blur with kernel_size {size} on rows of 6 by 10", (6, 10),
                {'gaussian_blur': {'kernel_size': size}}, same_as={'gaussian_blur': {'kernel_size': size + 1}})
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 6. The ceiling of InfoNCE and the estimators without it
# ---------------------------------------------------------------------------------------------------------------

def part_6() -> None:
    print("PART 6. The ceiling of InfoNCE and the estimators without it (R87)")
    rng = np.random.default_rng(87)
    x = rng.standard_normal((400, 8))
    y = x + 0.01 * rng.standard_normal((400, 8))
    print("  mi(x, y) on 400 rows of eight channels with y = x + 0.01 * noise, 150 epochs at a learning rate of")
    print("  0.005. Each evaluation scores 40 held-out rows, and log(40) is 5.322 bits. InfoNCE cannot give more")
    print("  than this value. The other three estimators can.")

    def value(result):
        row = result.repeats.iloc[0]
        return (f"{bits(result, 3)}, held-out MI {row['test_mi']:.3f} bits, test_mi_ceiling "
                f"{row['test_mi_ceiling']:.3f} bits, saturated_epoch_fraction {row['saturated_epoch_fraction']:.3f}")

    for estimator in ('infonce', 'smile', 'tuba', 'nwj'):
        for selection in ('plateau_start', 'peak'):
            run(f"Estimator({estimator!r}), epoch_selection_method={selection!r}",
                lambda: nmi.mi(x, y, estimator=nmi.Estimator(estimator),
                               evaluation=nmi.Evaluation(epoch_selection_method=selection),
                               training=nmi.Training(max_epochs=150, learning_rate=5e-3, patience=150), **QUIET),
                value=value, width=58, cut=190)
    print("  the same data with Evaluation(warn_saturated_epoch_fraction_above=0.0), a share that every curve")
    print("  with one epoch near the ceiling exceeds")
    for estimator in ('infonce', 'smile'):
        run(f"Estimator({estimator!r})",
            lambda: nmi.mi(x, y, estimator=nmi.Estimator(estimator),
                           evaluation=nmi.Evaluation(warn_saturated_epoch_fraction_above=0.0),
                           training=nmi.Training(max_epochs=150, learning_rate=5e-3, patience=150), **QUIET),
            value=value, width=58, cut=190)
    the_ceiling_of_a_ladder()
    the_ceiling_of_a_dimension()
    the_thresholds_of_the_ceiling()
    print()


def the_ceiling_of_a_ladder() -> None:
    """The calls of part 6 with the rigorous correction."""
    print("  the rigorous correction on 1200 rows of four channels with y = x + 0.1 * noise, 100 epochs. A rung is")
    print("  saturated when its value lies above 0.85 of the ceiling of InfoNCE on its training rows.")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1200, 4)).astype(np.float32)
    y = (x + 0.1 * rng.standard_normal((1200, 4))).astype(np.float32)
    z = rng.standard_normal((1200, 1)).astype(np.float32)
    ladder = dict(rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4], min_fit_points=3),
                  training=nmi.Training(max_epochs=100, learning_rate=5e-3), **{**QUIET, 'seed': 0})

    def value(result):
        fits = []
        for place, (_, row) in enumerate(result.repeats.iterrows()):
            shares = ' '.join(f"{gamma}:{share:.2f}" for gamma, share in
                              result.details[row.get('config_id', place)]['per_gamma_saturation'][0].items())
            fits.append(f"{row['estimate']:.3f} bits, is_reliable {bool(row['is_reliable'])}, is_linear "
                        f"{bool(row['is_linear'])}, has_high_leverage {bool(row['has_high_leverage'])}, "
                        f"saturated_gammas {list(row['saturated_gammas'])}, saturation of each gamma {shares}")
        return ' || '.join(fits)

    for estimator in ('infonce', 'smile', 'tuba', 'nwj'):
        run(f"mi(x, y, rigorous=...), Estimator({estimator!r})",
            lambda: nmi.mi(x, y, estimator=nmi.Estimator(estimator), **ladder), value=value, width=58, cut=190)
    for estimator in ('infonce', 'smile'):
        run(f"conditional_mi(x, y, given=z, rigorous=...), Estimator({estimator!r})",
            lambda: nmi.conditional_mi(x, y, given=z, estimator=nmi.Estimator(estimator), **ladder), value=value,
            width=58, cut=190)
    run("mi(x, y, rigorous=..., sweep_grid={'estimator': [...]})",
        lambda: nmi.mi(x, y, sweep_grid={'estimator': ['infonce', 'smile']}, **ladder), value=value, width=58, cut=190)


def the_ceiling_of_a_dimension() -> None:
    """The calls of part 6 with dimensionality()."""
    print("  dimensionality(x, y) on 600 rows of six channels that share three directions, 60 epochs")
    rng = np.random.default_rng(0)
    z = rng.standard_normal((600, 3))
    x = (np.hstack([z, z]) + 0.01 * rng.standard_normal((600, 6))).astype(np.float32)
    y = (np.hstack([z, -z]) + 0.01 * rng.standard_normal((600, 6))).astype(np.float32)
    for estimator in ('infonce', 'smile', 'tuba', 'nwj'):
        run(f"dimensionality(x, y), Estimator({estimator!r})",
            lambda: nmi.dimensionality(x, y, embedding_dims=[1, 2, 3, 4], reference_dim=8, n_restarts=1,
                                       estimator=nmi.Estimator(estimator),
                                       training=nmi.Training(max_epochs=60, learning_rate=5e-3),
                                       **{**QUIET, 'seed': 0}),
            value=lambda r: f"dimension_at_most {r.get('dimension_at_most')}", width=58, cut=190)


def the_thresholds_of_the_ceiling() -> None:
    """The settings of nmi.Evaluation that the warnings of the ceiling read, and the lines of the log about blocks."""
    print("  a call that writes the thresholds of the ceiling, on 400 rows, 3 epochs")
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 2)).astype(np.float32)
    y = (x + rng.standard_normal((400, 2))).astype(np.float32)
    short = dict(training=nmi.Training(max_epochs=3), **QUIET)
    thresholds = dict(warn_ceiling_fraction_above=0.8, saturated_above_ceiling_fraction=0.8,
                      warn_saturated_epoch_fraction_above=0.6)
    for estimator in ('infonce', 'smile', 'tuba', 'nwj', 'ksg'):
        run(f"Estimator({estimator!r}) and the three thresholds",
            lambda: nmi.mi(x, y, estimator=nmi.Estimator(estimator), evaluation=nmi.Evaluation(**thresholds), **short),
            value=lambda r: bits(r, 4), width=58, cut=320)
    run("sweep_grid={'estimator': ['infonce', 'smile']}, thresholds",
        lambda: nmi.mi(x, y, sweep_grid={'estimator': ['infonce', 'smile']}, evaluation=nmi.Evaluation(**thresholds),
                       **short), value=lambda r: bits(r, 4), width=58, cut=320)
    for estimator in ('infonce', 'smile'):
        for key in thresholds:
            run(f"Estimator({estimator!r}), sweep_grid over {key}",
                lambda: nmi.mi(x, y, estimator=nmi.Estimator(estimator), sweep_grid={key: [0.5, 0.8]}, **short),
                value=lambda r: bits(r, 4), width=82, cut=260)
    print("  the note about few held-out rows that ends each warning about the held-out curve, on 300 rows")
    small, noisy = rng.standard_normal((300, 2)), rng.standard_normal((300, 2))
    for estimator in ('infonce', 'smile', 'tuba', 'nwj'):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            nmi.mi(small, small + 0.1 * noisy, estimator=nmi.Estimator(estimator), training=nmi.Training(max_epochs=30),
                   **QUIET)
        TOTALS['calls'] += 1
        notes = {re.search(r"The curve scores only[^.]*[.]", str(w.message)).group(0) for w in caught
                 if 'The curve scores only' in str(w.message)}
        print(f"  Estimator({estimator!r}): {' | '.join(sorted(notes)) or 'no warning about the curve'}")
    print("  the lines of the log about an evaluation in blocks, Evaluation(max_eval_rows=32, test_eval_rows='full',")
    print("  train_eval_rows='full')")
    for estimator in ('infonce', 'smile'):
        lines = []
        handler = logging.Handler(logging.INFO)
        handler.emit = lambda record: lines.append(record.getMessage())
        logger = logging.getLogger('neural_mi')
        logger.addHandler(handler)
        try:
            nmi.mi(x, y, estimator=nmi.Estimator(estimator), training=nmi.Training(max_epochs=3),
                   evaluation=nmi.Evaluation(max_eval_rows=32, test_eval_rows='full', train_eval_rows='full'),
                   **{**QUIET, 'verbose': True})
        finally:
            logger.removeHandler(handler)
        TOTALS['calls'] += 1
        for line in lines:
            if 'Each block uses its own rows as negatives' in line:
                print(f"  Estimator({estimator!r}) logs: ... Each block{line.split('Each block')[1].split('.')[0]}.")


# ---------------------------------------------------------------------------------------------------------------
# Part 7. A random split of windows that move
# ---------------------------------------------------------------------------------------------------------------

def named_rows(message: str) -> int:
    """The number of rows that a warning of the random split says a held-out row shares samples with."""
    found = re.search(r"shares samples with up to (\d+) rows around it", message)
    if found:
        return int(found.group(1))
    return 1 if "shares samples with the row before it" in message else -1


def part_7() -> None:
    print("PART 7. A random split of windows that move (R88)")
    rng = np.random.default_rng(88)
    x = rng.standard_normal((3000, 3))
    y = x + rng.standard_normal((3000, 3))
    random, epochs = nmi.Split(split_method='random'), {'max_epochs': 2}
    print("  mi(x, y, window_size=10) on 3000 samples. A window moves by less than one step each epoch when")
    print("  Training(use_random_window_offset=True), the default of mi(). A moved window of the training reads")
    print("  samples of the window after it.")

    def call(label, function=nmi.mi, signals=(x, y), training=None, **settings):
        run(label, lambda: function(*signals, training=nmi.Training(**epochs, **(training or {})), **settings, **QUIET),
            width=78, cut=520)

    still = {'use_random_window_offset': False}
    call("window_size=10, random split", window_size=10, split=random)
    call("window_size=10, random split, use_random_window_offset=True", window_size=10, split=random,
         training={'use_random_window_offset': True})
    call("window_size=10, random split, use_random_window_offset=False", window_size=10, split=random, training=still)
    call("window_size=10, step_size=5, random split", window_size=10, step_size=5, split=random)
    call("window_size=10, step_size=5, random split, use_random_window_offset=False", window_size=10, step_size=5,
         split=random, training=still)
    call("window_size=10, step_size=20, random split", window_size=10, step_size=20, split=random)
    call("window_size=10, step_size=1, random split", window_size=10, step_size=1, split=random)
    call("window_size=1, random split", window_size=1, split=random)
    call("rows as they are given, random split", split=random)
    call("window_size=10, blocked split, split_gap_fraction=0.0", window_size=10,
         split=nmi.Split(split_gap_fraction=0.0))
    call("window_size=10, blocked split, split_gap_fraction=0.0, use_random_window_offset=False", window_size=10,
         split=nmi.Split(split_gap_fraction=0.0), training=still)
    call("window_size=10, blocked split with its default gap", window_size=10)
    print("  transfer_entropy(source, target, history_window=3) on the first channel of each signal")
    for stride in (1, 4):
        for training in ({}, still):
            call(f"stride={stride}, random split" + (", use_random_window_offset=False" if training else ""),
                 function=lambda *s, **kw: nmi.transfer_entropy(source=s[0], target=s[1], **kw),
                 signals=(x[:, :1], y[:, :1]), history_window=3, stride=stride, split=random, training=training)
    print("  the rows that the warning of the random split names, for rows that start `step` samples apart and")
    print("  cover `span` samples each. A training row that moves starts up to one step later. The blocked split")
    print("  reads its reach as the span plus one step. A shift of whole samples is at most step - 1 samples.")
    total, right, wrong, fewer = 0, 0, [], []
    for step in (1, 2, 3, 5, 10):
        for span in (1, 2, 3, 5, 10, 12, 30):
            for moves in (False, True):
                if moves and step == 1:
                    continue
                # A training row k steps from a held-out row shares samples with it when the two stretches overlap.
                reach = span + step if moves else span
                within = sum(1 for k in range(1, 61) if k * step < span) + sum(
                    1 for k in range(1, 61) if k * step < reach)
                whole = len({k for k in range(-60, 61) if k != 0 and any(
                    k * step + shift < span and k * step + shift + span > 0
                    for shift in (range(step) if moves else (0,)))})
                settings = {'split_method': 'random', 'use_random_window_offset': moves}
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    split_rows(200, settings, rows=RowGeometry(float(step), float(span)),
                               shifter=types.SimpleNamespace(moves=moves), rng=np.random.RandomState(0))
                messages = [str(w.message) for w in caught if 'share samples' in str(w.message)]
                named = named_rows(' '.join(messages[0].split())) if messages else 0
                total += 1
                where = f"step {step}, span {span}{', moving' if moves else ''}"
                if named == within:
                    right += 1
                else:
                    wrong.append(f"{where}: the warning names {named} and {within} rows lie within the reach")
                if whole != within:
                    fewer.append(f"{where}: {within} rows within the reach, {whole} with a shift of whole samples")
    print(f"  {right} of {total} geometries: the warning names the rows within the reach, or no row lies within it")
    print("  and the call gives no warning")
    for line in wrong:
        print(f"      {line}")
    print(f"  {len(fewer)} of {total} geometries: a shift of whole samples reaches fewer rows than the reach")
    for line in fewer:
        print(f"      {line}")
    print()


# ---------------------------------------------------------------------------------------------------------------
# Part 8. A last batch of one row
# ---------------------------------------------------------------------------------------------------------------

def part_8() -> None:
    print("PART 8. A last batch of one row (R80)")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((400, 3))
    y = x + 0.5 * rng.standard_normal((400, 3))
    print("  mi(x, y) on 400 rows with seed=0. The default split leaves 321 rows to train on, so a batch size of 64,")
    print("  of 160 or of 320 leaves a last batch of one row in every epoch. Each call trains for 6 epochs.")
    for estimator in ('infonce', 'smile', 'tuba', 'nwj'):
        for batch_size in (64, 160, 320, 107, 128, 60):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                result = nmi.mi(x, y, estimator=nmi.Estimator(estimator),
                                model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1),
                                training=nmi.Training(max_epochs=6, patience=6, batch_size=batch_size),
                                **{**QUIET, 'seed': 0})
            TOTALS['calls'] += 1
            failed = any('The network failed to train' in str(w.message) for w in caught)
            last = 321 % batch_size or batch_size
            print(f"  Estimator({estimator!r}), batch_size={batch_size:<3d} a last batch of {last:3d} rows  returns "
                  f"{bits(result, 4)}{'  warns: The network failed to train.' if failed else ''}")
    print("  the same rows with InfoNCE and Model(norm_layer='batch')")
    for batch_size in (64, 128):
        run(f"batch_size={batch_size}, a last batch of {321 % batch_size} row{'' if 321 % batch_size == 1 else 's'}",
            lambda: nmi.mi(x, y, model=nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1, norm_layer='batch'),
                           training=nmi.Training(max_epochs=6, patience=6, batch_size=batch_size),
                           **{**QUIET, 'seed': 0}), width=40)
    print()


if __name__ == '__main__':
    for part in (part_1, part_2, part_3, part_4, part_5, part_6, part_7, part_8):
        part()
    print(f"{TOTALS['calls']} calls, {TOTALS['stops']} of them stop with an error")
