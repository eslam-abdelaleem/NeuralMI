"""What the analyses check, count and say: the residual and the leverage of a rigorous fit, the record of the rows under
equalize_rows, the rows of the pairs of a quantity over time, the name of each signal in a message, a term of constant
columns under KSG, the trials of a permutation test, the splits of an image, the rows that the encoder of each side
reads, the networks that dimensionality() announces and two settings that a call does not read.

Each section runs real calls and prints what a user reads. The sections follow the entries R52 to R60 of
plan/part2/7_audit_before_release.md and the entries R140, R141 and R146 that the step F-76 found. The step does not
change the lines of R54 and of R146. The step F-77 changes the lines of R146. The function autocorrelation_time()
then refuses rows without a column that varies, and the first line of that section prints the refusal. Run the
script from the root of the repository:

    python plan/part2/established/audit_before_release_probes/checks_and_messages_of_the_analyses.py

A copy of the script in a worktree of an earlier commit prints the lines of that commit. The script reads the package
from the folder in which it lies or, when that folder holds none, from the installed package.

OUTPUT_BEFORE (commit 16308bc, before step F-76)

R52. has_large_residual and max_residual on 1000 straight ladders of each kind
  gamma 1 to 5 (15 rungs), noise equal at every rung: has_large_residual in 990 of 1000, the largest externally studentized residual is above 2.5 in 472 of 1000, max_residual is 1.46 times that residual (median)
  gamma 1 to 5 (15 rungs), noise that grows with the root of gamma: has_large_residual in 999 of 1000, the largest externally studentized residual is above 2.5 in 374 of 1000, max_residual is 1.67 times that residual (median)
  gamma 1 to 10 (55 rungs), noise equal at every rung: has_large_residual in 1000 of 1000, the largest externally studentized residual is above 2.5 in 860 of 1000, max_residual is 2.01 times that residual (median)
  gamma 1 to 10 (55 rungs), noise that grows with the root of gamma: has_large_residual in 1000 of 1000, the largest externally studentized residual is above 2.5 in 657 of 1000, max_residual is 2.67 times that residual (median)
R53. The leverage of a fit whose rungs lie at gamma 1, 2 and 2 (min_fit_points=2)
  leverage 0.51, has_high_leverage True, is_reliable False
  warns: Fit for this call: the fit is unreliable. No linear region was found down to Rigorous(min_fit_points=2). The fit uses gamma=[1, 2] without having sati
  warns: Fit for this call: the fit depends strongly on the full data. Leaving out the rungs at gamma=1 shifts its intercept by more than Rigorous(warn_leverag
R54. The record of the rows of each value of a list, without and with equalize_rows=True
  mi(x, y, window_size=[1, 40]), equalize_rows=False
      window_size=1: built 1000, kept 800, share 0.800, rows that the estimator scores 800
      window_size=40: built 24, kept 19, share 0.792, rows that the estimator scores 19
      warnings about its rows: ['Only 19 windows reach the estimator, which is fewer than Evaluation(wa']
  mi(x, y, window_size=[1, 40]), equalize_rows=True
      window_size=1: built None, kept None, share 1.000, rows that the estimator scores 19
      window_size=40: built 24, kept 19, share 0.792, rows that the estimator scores 19
      warnings about its rows: ['Only 19 windows reach the estimator, which is fewer than Evaluation(wa', "'Only 19 windows reach the estimator, which is fewer than Evaluation(w"]
  mi(x, y, window_size=2, lag=[0, 30]), equalize_rows=False
      lag=0: built 499, kept 399, share 0.800, rows that the estimator scores 399
      lag=30: built 484, kept 369, share 0.762, rows that the estimator scores 369
      warnings about its rows: none
  mi(x, y, window_size=2, lag=[0, 30]), equalize_rows=True
      lag=0: built None, kept None, share 1.000, rows that the estimator scores 369
      lag=30: built 484, kept 369, share 0.762, rows that the estimator scores 369
      warnings about its rows: none
  active_information_storage(x, history_window=[1, 40]), equalize_rows=False
      history_window=1: built 999, kept 798, share 0.799, rows that the estimator scores 798
      history_window=40: built 960, kept 720, share 0.750, rows that the estimator scores 720
      warnings about its rows: none
  active_information_storage(x, history_window=[1, 40]), equalize_rows=True
      history_window=1: built None, kept None, share 1.000, rows that the estimator scores 720
      history_window=40: built 960, kept 720, share 0.750, rows that the estimator scores 720
      warnings about its rows: none
  active_information_storage(x, history_window=[1, 2]), equalize_rows=False
      history_window=1: built 999, kept 798, share 0.799, rows that the estimator scores 798
      history_window=2: built 998, kept 796, share 0.798, rows that the estimator scores 796
      warnings about its rows: none
  active_information_storage(x, history_window=[1, 2]), equalize_rows=True
      history_window=1: built None, kept None, share 1.000, rows that the estimator scores 796
      history_window=2: built 998, kept 796, share 0.798, rows that the estimator scores 796
      warnings about its rows: none
  transfer_entropy(source=x, target=y, history_window=[1, 40]), equalize_rows=False
      history_window=1: built 999, kept 798, share 0.799, rows that the estimator scores 798
      history_window=40: built 960, kept 720, share 0.750, rows that the estimator scores 720
      warnings about its rows: none
  transfer_entropy(source=x, target=y, history_window=[1, 40]), equalize_rows=True
      history_window=1: built None, kept None, share 1.000, rows that the estimator scores 720
      history_window=40: built 960, kept 720, share 0.750, rows that the estimator scores 720
      warnings about its rows: none
R55. What a call says about the rows that it dropped, without and with the pairs of the channels
  transfer_entropy(source=x, target=y)
      375 of 425 rows were dropped (88%). The signal `source` has a pause longer
      Only 50 rows reach the estimator, which is fewer than Evaluation(warn_rows
  transfer_entropy(source=x, target=y, pairwise=True)
      no warning about its rows
  transfer_entropy(source=x, target=y, pairwise=True, both_directions=True)
      no warning about its rows
  transfer_entropy(source=x, target=y, pairwise=True, lag=2)
      no warning about its rows
  transfer_entropy(source=x, target=y, pairwise=True, permutation=Permutation(n_permutations=2))
      no warning about its rows
  transfer_entropy(source=x, target=y, pairwise=True, history_window=[3, 5])
      no warning about its rows
  transfer_entropy(x, pairwise=True)
      no warning about its rows
  conditional_transfer_entropy(source=x, target=y, given=w)
      375 of 425 rows were dropped (88%). The signal `source` has a pause longer
      Only 50 rows reach the estimator, which is fewer than Evaluation(warn_rows
  conditional_transfer_entropy(source=x, target=y, given=w, pairwise=True)
      no warning about its rows
  two signals with pauses at different times, transfer_entropy(source=a, target=b)
      no warning about its rows
  two signals with pauses at different times, transfer_entropy(source=a, target=b, pairwise=True)
      no warning about its rows
R141. The name that a message gives a signal `bad`
  `bad` holds one value that is NaN
      mi(a, bad, pairwise=True)                                                    ValueError: `y` holds 1 value that is NaN or infinite, in
      mi(bad, pairwise=True)                                                       ValueError: `x` holds 1 value that is NaN or infinite, in
      conditional_mi(a, bad, given=w)                                              ValueError: `y` holds 1 value that is NaN or infinite, in
      conditional_mi(a, bad, given=w, pairwise=True)                               ValueError: `x` holds 1 value that is NaN or infinite, in
      conditional_mi(bad, a, given=w, pairwise=True)                               ValueError: `x` holds 1 value that is NaN or infinite, in
      conditional_mi(a, a, given=bad, pairwise=True)                               ValueError: `given` holds 1 value that is NaN or infinite,
      transfer_entropy(source=a, target=bad, pairwise=True)                        ValueError: `target` holds 1 value that is NaN or infinite
      transfer_entropy(bad, pairwise=True)                                         ValueError: `x` holds 1 value that is NaN or infinite, in
      conditional_transfer_entropy(source=a, target=bad, given=w)                  ValueError: `target` holds 1 value that is NaN or infinite
      conditional_transfer_entropy(source=a, target=bad, given=w, pairwise=True)   ValueError: `x` holds 1 value that is NaN or infinite, in
  one channel of `bad` is constant
      mi(a, bad, pairwise=True)                                                    The signal `y` has constant channel(s) [1]. They carry no
      mi(bad, pairwise=True)                                                       The signal `x` has constant channel(s) [1]. They carry no
      conditional_mi(a, bad, given=w)                                              The signal `y` has constant channel(s) [1]. They carry no
      conditional_mi(a, bad, given=w, pairwise=True)                               The signal `x` has constant channel(s) [1]. They carry no
      conditional_mi(bad, a, given=w, pairwise=True)                               The signal `x` has constant channel(s) [1]. They carry no
      conditional_mi(a, a, given=bad, pairwise=True)                               The signal `given` has constant channel(s) [1]. They carry
      transfer_entropy(source=a, target=bad, pairwise=True)                        ValueError: KSG needs 4 neighbours for each row (nmi.Estim
      transfer_entropy(bad, pairwise=True)                                         ValueError: KSG needs 4 neighbours for each row (nmi.Estim
      conditional_transfer_entropy(source=a, target=bad, given=w)                  The signal `target` has constant channel(s) [1]. They carr
      conditional_transfer_entropy(source=a, target=bad, given=w, pairwise=True)   The signal `x` has constant channel(s) [1]. They carry no
R146. A term whose columns are all constant, with Estimator('ksg') and its exclusion_window='auto'
  autocorrelation_time of 298 rows of one constant column: 149
  autocorrelation_time of 298 rows of one constant column and one column of white noise: 0
  mi(a, constant): runs, estimate 0.0000 bits
  mi(constant, constant): ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 150 rows away in time (nmi.Estimator('k
  active_information_storage(constant, history_window=2): ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 149 rows away in time (nmi.Estimator('k
  active_information_storage(constant, history_window=2), exclusion_window=0: runs, estimate 0.0000 bits
  active_information_storage(two channels of which one is constant, history_window=2): runs, estimate 0.0000 bits
  transfer_entropy(source=a, target=constant, history_window=2): ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 149 rows away in time (nmi.Estimator('k
  transfer_entropy(source=a, target=constant, history_window=2), exclusion_window=0: runs, estimate 0.0119 bits
  transfer_entropy(source=constant, target=a, history_window=2): runs, estimate 0.0491 bits
R56. A permutation test with two repeats on strongly dependent data
  the estimates of the two repeats: [5.635, 5.505], p_value 0.20
  warnings about a repeat that produced nothing: ['1 of 2 repeats produced nothing (reported as 0) and are left out of estimate_mean and estimate_std. A repeat that produced nothing', "'1 of 2 repeats produced nothing (reported as 0) and are left out of estimate_mean and esti...' was raised 3 times in this call an"]
R57. dimensionality() on an image of shape (300, 1, 1, 8)
  channel_split_method='horizontal': ValueError: dimensionality(channel_split_method='horizontal') needs H of 2 or more in the shape (N, C, H, W). `x
  channel_split_method='row_interleaved': ValueError: dimensionality(channel_split_method='row_interleaved') needs H of 2 or more in the shape (N, C, H, W
  channel_split_method='diagonal': runs, estimates [0.0, 0.0]
  channel_split_method='antidiagonal': runs, estimates [0.0, 0.0]
  channel_split_method='vertical': runs, estimates [0.0, 0.0]
R58 and R140. What a call does with each layout of rows, for each encoder
  The six columns are the layouts of X and Y. They are an image and rows, rows and an image, two images,
  rows and rows, rows with a time axis and rows, and rows and rows with a time axis. An image has the shape
  (120, 1, 6, 6). Rows have the shape (120, 3). Rows with a time axis have the shape (120, 3, 4).
  runs: the call returns a result. torch: the call stops with an error of torch.
  no-image:s: the library refuses, because the encoder reads no images. The message names the signal s.
  image:s: the library refuses, because the encoder reads images only.
  time:s: the library refuses, because the encoder needs rows with a time axis.
  +4D: the call warns that the encoder flattens the spatial axes of rows of four axes.
  Flat is a class of the caller that embeds one side. Scores is a class of the caller that builds the
  critic.
  critic=separable, encoder=cnn                no-image:x    torch         no-image:x    runs          runs          runs
  critic=separable, encoder=cnn2d              torch         image:x       runs          image:x       image:x       image:x
  critic=separable, encoder=deepsets           torch+4D      torch         torch+4D      runs          runs          runs
  critic=separable, encoder=gru                time:x        time:x        time:x        time:x        runs          time:x
  critic=separable, encoder=lru                torch+4D      torch         torch+4D      runs          runs          runs
  critic=separable, encoder=lstm               time:x        time:x        time:x        time:x        runs          time:x
  critic=separable, encoder=mlp                runs          runs          runs          runs          runs          runs
  critic=separable, encoder=tcn                torch+4D      torch         torch+4D      runs          runs          runs
  critic=separable, encoder=transformer        torch+4D      torch         torch+4D      runs          runs          runs
  critic=hybrid, encoder=cnn                   no-image:x    torch         no-image:x    runs          runs          runs
  critic=hybrid, encoder=cnn2d                 torch         image:x       runs          image:x       image:x       image:x
  critic=hybrid, encoder=deepsets              torch+4D      torch         torch+4D      runs          runs          runs
  critic=hybrid, encoder=gru                   time:x        time:x        time:x        time:x        runs          time:x
  critic=hybrid, encoder=lru                   torch+4D      torch         torch+4D      runs          runs          runs
  critic=hybrid, encoder=lstm                  time:x        time:x        time:x        time:x        runs          time:x
  critic=hybrid, encoder=mlp                   runs          runs          runs          runs          runs          runs
  critic=hybrid, encoder=tcn                   torch+4D      torch         torch+4D      runs          runs          runs
  critic=hybrid, encoder=transformer           torch+4D      torch         torch+4D      runs          runs          runs
  critic=concat, encoder=cnn                   no-image:x    runs          no-image:x    runs          runs          runs
  critic=concat, encoder=cnn2d                 runs          image:x       runs          image:x       image:x       image:x
  critic=concat, encoder=deepsets              runs+4D       runs          runs+4D       runs          runs          runs
  critic=concat, encoder=gru                   time:x        time:x        time:x        time:x        runs          time:x
  critic=concat, encoder=lru                   runs+4D       runs          runs+4D       runs          runs          runs
  critic=concat, encoder=lstm                  time:x        time:x        time:x        time:x        runs          time:x
  critic=concat, encoder=mlp                   runs          runs          runs          runs          runs          runs
  critic=concat, encoder=tcn                   runs+4D       runs          runs+4D       runs          runs          runs
  critic=concat, encoder=transformer           runs+4D       runs          runs+4D       runs          runs          runs
  encoder=mlp, encoder_y=cnn                   runs          torch         torch         runs          runs          runs
  encoder=mlp, encoder_y=tcn                   runs          torch         torch         runs          runs          runs
  encoder=mlp, encoder_y=cnn2d                 image:y       runs          runs          image:y       image:y       image:y
  encoder=mlp, encoder_y=gru                   time:y        time:y        time:y        time:y        time:y        runs
  encoder=cnn2d, encoder_y=mlp                 runs          image:x       runs          image:x       image:x       image:x
  encoder=cnn, encoder_y=cnn2d                 image:y       runs          no-image:x    image:y       image:y       image:y
  custom_encoder=Flat, encoder=cnn             no-image:x    runs          no-image:x    runs          runs          runs
  encoder=cnn, custom_encoder_y=Flat           no-image:x    runs          no-image:x    runs          runs          runs
  custom_encoder=Flat, encoder=cnn2d           runs          image:x       runs          image:x       image:x       image:x
  encoder=cnn2d, custom_encoder_y=Flat         runs          image:x       runs          image:x       image:x       image:x
  custom_encoder=Flat, encoder=gru             time:x        time:x        time:x        time:x        runs          time:x
  encoder=gru, custom_encoder_y=Flat           time:x        time:x        time:x        time:x        runs          time:x
  custom_encoder=Flat, encoder=tcn             runs+4D       runs          runs+4D       runs          runs          runs
  encoder=tcn, custom_encoder_y=Flat           torch+4D      runs          torch+4D      runs          runs          runs
  custom_critic=Scores, encoder=cnn            no-image:x    runs          no-image:x    runs          runs          runs
  custom_critic=Scores, encoder=cnn2d          runs          image:x       runs          image:x       image:x       image:x
  custom_critic=Scores, encoder=gru            time:x        time:x        time:x        time:x        runs          time:x
  custom_critic=Scores, encoder=tcn            runs+4D       runs          runs+4D       runs          runs          runs
  A quantity of three signals, with the image as X, as Y and as the third signal
  conditional_mi, encoder=cnn                  torch         torch         torch
  conditional_mi, encoder=cnn2d                torch         image:x       image:x
  conditional_mi, encoder=mlp                  torch         runs          torch
  conditional_mi, encoder=tcn                  torch         torch         torch
  A grid over the critic or over the encoder
  sweep_grid={'critic': ['concat', 'separable']}, encoder=cnn2d, rows and rows image:x
  sweep_grid={'critic': ['concat']}, encoder=cnn2d, rows and rows              image:x
  sweep_grid={'encoder': ['mlp', 'cnn2d']}, image and rows                     torch
  sweep_grid={'encoder_y': ['mlp', 'cnn2d']}, encoder=cnn2d, image and rows    image:y
  The text of the three refusals and of the warning
  encoder=cnn, image and rows: ValueError: Model(encoder='cnn') reads no images. The rows of X have the shape (120, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  encoder=cnn, rows and image: RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [32, 1, 6, 6]
  encoder=cnn2d, image and rows: RuntimeError: Given groups=1, weight of size [8, 3, 3, 3], expected input[1, 32, 3, 1] to have 3 channels, but got 32 channels instead
  encoder=gru, rows and rows: ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
  encoder=tcn, rows and image: RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [32, 1, 6, 6]
R59. The networks that dimensionality(embedding_dims=[1, 2], reference_dim=4, n_restarts=1) announces and trains
  x of 8 channels                                                    announces: This call trains 3 networks           trains: 15
  x of 8 channels, warn_networks_above=2                             announces: This call trains 3 networks           trains: 15
  x of 8 channels, n_channel_splits=3                                announces: This call trains 9 networks           trains:  9
  x of 3 channels                                                    announces: This call trains 3 networks           trains:  9
  x of 4 channels, n_channel_splits=10                               announces: This call trains 30 networks          trains:  9
  x of 2 channels                                                    announces: This call trains 3 networks           trains:  3
  x of 8 channels and y                                              announces: This call trains 3 networks           trains:  3
  x of 8 channels, channel_split_method='spatial'                    announces: This call trains 3 networks           trains:  3
  x of 8 channels, channel_split_method='lagged', temporal_lag=5     announces: This call trains 3 networks           trains:  3
  x of 8 channels, first_side_channels=[0, 1, 2]                     announces: This call trains 3 networks           trains:  3
  x of 8 channels, n_restarts=2, embedding_dims=[1, 2, 3]            announces: This call trains 8 networks           trains: 40
  x of 8 channels, embedding_dims='auto', confirm_steps=1            announces: This call trains at least 1 network   trains: 13
  x of 8 channels, sweep_grid={'hidden_dim': [8, 16]}                announces: This call trains 6 networks           trains: 30
  spike times of 4 trains, window_size=0.3                           announces: This call trains 3 networks           trains:  9
  a record of 4 channels with time stamps, window_size=0.3           announces: This call trains 3 networks           trains:  9
  rows of shape (300, 5, 7)                                          announces: This call trains 3 networks           trains: 15
  images of 6 channels                                               announces: This call trains 3 networks           trains: 15
  images of 6 channels, channel_split_method='horizontal'            announces: This call trains 3 networks           trains:  3
R60. Two settings that a call accepts and does not read
  dimensionality(x, temporal_lag=50)                                 announces: This call trains 3 networks           trains: 15
  dimensionality(x, temporal_lag=50, channel_split_method='spatial') announces: This call trains 3 networks           trains:  3
  dimensionality(x, y, temporal_lag=50)                              announces: This call trains 3 networks           trains:  3
      warns: These settings have no effect in this call and are ignored: dimensionality(temporal_lag=...) (with `y` every fit compares `x` and `y` and splits no channels).
  dimensionality(x, temporal_lag=5, channel_split_method='lagged')   announces: This call trains 3 networks           trains:  3
  coding_precision(x, y, corruption_method='rounding', n_noise_draws=7) announces: This call trains 1 network            trains:  1
  coding_precision(x, y, n_noise_draws=7)                            announces: This call trains 1 network            trains:  1
  coding_precision(x, y, corruption_method='noise', n_noise_draws=7) announces: This call trains 1 network            trains:  1
  coding_precision(x, y, corruption_method='rounding')               announces: This call trains 1 network            trains:  1

OUTPUT_AFTER (step F-76)

R52. has_large_residual and max_residual on 1000 straight ladders of each kind
  gamma 1 to 5 (15 rungs), noise equal at every rung: has_large_residual in 472 of 1000, the largest externally studentized residual is above 2.5 in 472 of 1000, max_residual is 1.00 times that residual (median)
  gamma 1 to 5 (15 rungs), noise that grows with the root of gamma: has_large_residual in 374 of 1000, the largest externally studentized residual is above 2.5 in 374 of 1000, max_residual is 1.00 times that residual (median)
  gamma 1 to 10 (55 rungs), noise equal at every rung: has_large_residual in 860 of 1000, the largest externally studentized residual is above 2.5 in 860 of 1000, max_residual is 1.00 times that residual (median)
  gamma 1 to 10 (55 rungs), noise that grows with the root of gamma: has_large_residual in 657 of 1000, the largest externally studentized residual is above 2.5 in 657 of 1000, max_residual is 1.00 times that residual (median)
R53. The leverage of a fit whose rungs lie at gamma 1, 2 and 2 (min_fit_points=2)
  leverage nan, has_high_leverage False, is_reliable False
  warns: Fit for this call: the fit is unreliable. No linear region was found down to Rigorous(min_fit_points=2). The fit uses gamma=[1, 2] without having sati
R54. The record of the rows of each value of a list, without and with equalize_rows=True
  mi(x, y, window_size=[1, 40]), equalize_rows=False
      window_size=1: built 1000, kept 800, share 0.800, rows that the estimator scores 800
      window_size=40: built 24, kept 19, share 0.792, rows that the estimator scores 19
      warnings about its rows: ['Only 19 windows reach the estimator, which is fewer than Evaluation(wa']
  mi(x, y, window_size=[1, 40]), equalize_rows=True
      window_size=1: built None, kept None, share 1.000, rows that the estimator scores 19
      window_size=40: built 24, kept 19, share 0.792, rows that the estimator scores 19
      warnings about its rows: ['Only 19 windows reach the estimator, which is fewer than Evaluation(wa', "'Only 19 windows reach the estimator, which is fewer than Evaluation(w"]
  mi(x, y, window_size=2, lag=[0, 30]), equalize_rows=False
      lag=0: built 499, kept 399, share 0.800, rows that the estimator scores 399
      lag=30: built 484, kept 369, share 0.762, rows that the estimator scores 369
      warnings about its rows: none
  mi(x, y, window_size=2, lag=[0, 30]), equalize_rows=True
      lag=0: built None, kept None, share 1.000, rows that the estimator scores 369
      lag=30: built 484, kept 369, share 0.762, rows that the estimator scores 369
      warnings about its rows: none
  active_information_storage(x, history_window=[1, 40]), equalize_rows=False
      history_window=1: built 999, kept 798, share 0.799, rows that the estimator scores 798
      history_window=40: built 960, kept 720, share 0.750, rows that the estimator scores 720
      warnings about its rows: none
  active_information_storage(x, history_window=[1, 40]), equalize_rows=True
      history_window=1: built None, kept None, share 1.000, rows that the estimator scores 720
      history_window=40: built 960, kept 720, share 0.750, rows that the estimator scores 720
      warnings about its rows: none
  active_information_storage(x, history_window=[1, 2]), equalize_rows=False
      history_window=1: built 999, kept 798, share 0.799, rows that the estimator scores 798
      history_window=2: built 998, kept 796, share 0.798, rows that the estimator scores 796
      warnings about its rows: none
  active_information_storage(x, history_window=[1, 2]), equalize_rows=True
      history_window=1: built None, kept None, share 1.000, rows that the estimator scores 796
      history_window=2: built 998, kept 796, share 0.798, rows that the estimator scores 796
      warnings about its rows: none
  transfer_entropy(source=x, target=y, history_window=[1, 40]), equalize_rows=False
      history_window=1: built 999, kept 798, share 0.799, rows that the estimator scores 798
      history_window=40: built 960, kept 720, share 0.750, rows that the estimator scores 720
      warnings about its rows: none
  transfer_entropy(source=x, target=y, history_window=[1, 40]), equalize_rows=True
      history_window=1: built None, kept None, share 1.000, rows that the estimator scores 720
      history_window=40: built 960, kept 720, share 0.750, rows that the estimator scores 720
      warnings about its rows: none
R55. What a call says about the rows that it dropped, without and with the pairs of the channels
  transfer_entropy(source=x, target=y)
      375 of 425 rows were dropped (88%). The signal `source` has a pause longer
      Only 50 rows reach the estimator, which is fewer than Evaluation(warn_rows
  transfer_entropy(source=x, target=y, pairwise=True)
      375 of 425 rows were dropped (88%). The signal `source` has a pause longer
      Only 50 rows reach the estimator, which is fewer than Evaluation(warn_rows
  transfer_entropy(source=x, target=y, pairwise=True, both_directions=True)
      375 of 425 rows were dropped (88%). The signal `source` has a pause longer
      Only 50 rows reach the estimator, which is fewer than Evaluation(warn_rows
  transfer_entropy(source=x, target=y, pairwise=True, lag=2)
      377 of 423 rows were dropped (89%). The signal `source` has a pause longer
      Only 46 rows reach the estimator, which is fewer than Evaluation(warn_rows
  transfer_entropy(source=x, target=y, pairwise=True, permutation=Permutation(n_permutations=2))
      375 of 425 rows were dropped (88%). The signal `source` has a pause longer
      Only 50 rows reach the estimator, which is fewer than Evaluation(warn_rows
  transfer_entropy(source=x, target=y, pairwise=True, history_window=[3, 5])
      373 of 427 rows were dropped (87%). The signal `source` has a pause longer
      Only 54 rows reach the estimator, which is fewer than Evaluation(warn_rows
      '373 of 427 rows were dropped (87%)' was raised 2 times in this call and s
      'Only 54 rows reach the estimator, which is fewer than Evaluation(warn_row
  transfer_entropy(x, pairwise=True)
      374 of 425 rows were dropped (88%). The signal `x` has a pause longer than
      Only 51 rows reach the estimator, which is fewer than Evaluation(warn_rows
  conditional_transfer_entropy(source=x, target=y, given=w)
      375 of 425 rows were dropped (88%). The signal `source` has a pause longer
      Only 50 rows reach the estimator, which is fewer than Evaluation(warn_rows
  conditional_transfer_entropy(source=x, target=y, given=w, pairwise=True)
      375 of 425 rows were dropped (88%). The signal `source` has a pause longer
      Only 50 rows reach the estimator, which is fewer than Evaluation(warn_rows
  two signals with pauses at different times, transfer_entropy(source=a, target=b)
      no warning about its rows
  two signals with pauses at different times, transfer_entropy(source=a, target=b, pairwise=True)
      no warning about its rows
R141. The name that a message gives a signal `bad`
  `bad` holds one value that is NaN
      mi(a, bad, pairwise=True)                                                    ValueError: `y` holds 1 value that is NaN or infinite, in
      mi(bad, pairwise=True)                                                       ValueError: `x` holds 1 value that is NaN or infinite, in
      conditional_mi(a, bad, given=w)                                              ValueError: `y` holds 1 value that is NaN or infinite, in
      conditional_mi(a, bad, given=w, pairwise=True)                               ValueError: `y` holds 1 value that is NaN or infinite, in
      conditional_mi(bad, a, given=w, pairwise=True)                               ValueError: `x` holds 1 value that is NaN or infinite, in
      conditional_mi(a, a, given=bad, pairwise=True)                               ValueError: `given` holds 1 value that is NaN or infinite,
      transfer_entropy(source=a, target=bad, pairwise=True)                        ValueError: `target` holds 1 value that is NaN or infinite
      transfer_entropy(bad, pairwise=True)                                         ValueError: `x` holds 1 value that is NaN or infinite, in
      conditional_transfer_entropy(source=a, target=bad, given=w)                  ValueError: `target` holds 1 value that is NaN or infinite
      conditional_transfer_entropy(source=a, target=bad, given=w, pairwise=True)   ValueError: `target` holds 1 value that is NaN or infinite
  one channel of `bad` is constant
      mi(a, bad, pairwise=True)                                                    The signal `y` has constant channel(s) [1]. They carry no
      mi(bad, pairwise=True)                                                       The signal `x` has constant channel(s) [1]. They carry no
      conditional_mi(a, bad, given=w)                                              The signal `y` has constant channel(s) [1]. They carry no
      conditional_mi(a, bad, given=w, pairwise=True)                               The signal `y` has constant channel(s) [1]. They carry no
      conditional_mi(bad, a, given=w, pairwise=True)                               The signal `x` has constant channel(s) [1]. They carry no
      conditional_mi(a, a, given=bad, pairwise=True)                               The signal `given` has constant channel(s) [1]. They carry
      transfer_entropy(source=a, target=bad, pairwise=True)                        ValueError: KSG needs 4 neighbours for each row (nmi.Estim
      transfer_entropy(bad, pairwise=True)                                         ValueError: KSG needs 4 neighbours for each row (nmi.Estim
      conditional_transfer_entropy(source=a, target=bad, given=w)                  The signal `target` has constant channel(s) [1]. They carr
      conditional_transfer_entropy(source=a, target=bad, given=w, pairwise=True)   The signal `target` has constant channel(s) [1]. They carr
R146. A term whose columns are all constant, with Estimator('ksg') and its exclusion_window='auto'
  autocorrelation_time of 298 rows of one constant column: 149
  autocorrelation_time of 298 rows of one constant column and one column of white noise: 0
  mi(a, constant): runs, estimate 0.0000 bits
  mi(constant, constant): ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 150 rows away in time (nmi.Estimator('k
  active_information_storage(constant, history_window=2): ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 149 rows away in time (nmi.Estimator('k
  active_information_storage(constant, history_window=2), exclusion_window=0: runs, estimate 0.0000 bits
  active_information_storage(two channels of which one is constant, history_window=2): runs, estimate 0.0000 bits
  transfer_entropy(source=a, target=constant, history_window=2): ValueError: KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 149 rows away in time (nmi.Estimator('k
  transfer_entropy(source=a, target=constant, history_window=2), exclusion_window=0: runs, estimate 0.0119 bits
  transfer_entropy(source=constant, target=a, history_window=2): runs, estimate 0.0491 bits
R56. A permutation test with two repeats on strongly dependent data
  the estimates of the two repeats: [5.635, 5.505], p_value 0.20
  warnings about a repeat that produced nothing: none
R57. dimensionality() on an image of shape (300, 1, 1, 8)
  channel_split_method='horizontal': ValueError: dimensionality(channel_split_method='horizontal') needs H of 2 or more in the shape (N, C, H, W). `x
  channel_split_method='row_interleaved': ValueError: dimensionality(channel_split_method='row_interleaved') needs H of 2 or more in the shape (N, C, H, W
  channel_split_method='diagonal': ValueError: dimensionality(channel_split_method='diagonal') needs H of 2 or more in the shape (N, C, H, W). `x`
  channel_split_method='antidiagonal': ValueError: dimensionality(channel_split_method='antidiagonal') needs H of 2 or more in the shape (N, C, H, W).
  channel_split_method='vertical': runs, estimates [0.0, 0.0]
R58 and R140. What a call does with each layout of rows, for each encoder
  The six columns are the layouts of X and Y. They are an image and rows, rows and an image, two images,
  rows and rows, rows with a time axis and rows, and rows and rows with a time axis. An image has the shape
  (120, 1, 6, 6). Rows have the shape (120, 3). Rows with a time axis have the shape (120, 3, 4).
  runs: the call returns a result. torch: the call stops with an error of torch.
  no-image:s: the library refuses, because the encoder reads no images. The message names the signal s.
  image:s: the library refuses, because the encoder reads images only.
  time:s: the library refuses, because the encoder needs rows with a time axis.
  +4D: the call warns that the encoder flattens the spatial axes of rows of four axes.
  Flat is a class of the caller that embeds one side. Scores is a class of the caller that builds the
  critic.
  critic=separable, encoder=cnn                no-image:x    no-image:y    no-image:x    runs          runs          runs
  critic=separable, encoder=cnn2d              image:y       image:x       runs          image:x       image:x       image:x
  critic=separable, encoder=deepsets           torch+4D      torch+4D      torch+4D      runs          runs          runs
  critic=separable, encoder=gru                time:x        time:x        time:x        time:x        runs          time:x
  critic=separable, encoder=lru                torch+4D      torch+4D      torch+4D      runs          runs          runs
  critic=separable, encoder=lstm               time:x        time:x        time:x        time:x        runs          time:x
  critic=separable, encoder=mlp                runs          runs          runs          runs          runs          runs
  critic=separable, encoder=tcn                torch+4D      torch+4D      torch+4D      runs          runs          runs
  critic=separable, encoder=transformer        torch+4D      torch+4D      torch+4D      runs          runs          runs
  critic=hybrid, encoder=cnn                   no-image:x    no-image:y    no-image:x    runs          runs          runs
  critic=hybrid, encoder=cnn2d                 image:y       image:x       runs          image:x       image:x       image:x
  critic=hybrid, encoder=deepsets              torch+4D      torch+4D      torch+4D      runs          runs          runs
  critic=hybrid, encoder=gru                   time:x        time:x        time:x        time:x        runs          time:x
  critic=hybrid, encoder=lru                   torch+4D      torch+4D      torch+4D      runs          runs          runs
  critic=hybrid, encoder=lstm                  time:x        time:x        time:x        time:x        runs          time:x
  critic=hybrid, encoder=mlp                   runs          runs          runs          runs          runs          runs
  critic=hybrid, encoder=tcn                   torch+4D      torch+4D      torch+4D      runs          runs          runs
  critic=hybrid, encoder=transformer           torch+4D      torch+4D      torch+4D      runs          runs          runs
  critic=concat, encoder=cnn                   runs          runs          runs          runs          runs          runs
  critic=concat, encoder=cnn2d                 runs          runs          runs          runs          runs          runs
  critic=concat, encoder=deepsets              runs          runs          runs          runs          runs          runs
  critic=concat, encoder=gru                   runs          runs          runs          runs          runs          runs
  critic=concat, encoder=lru                   runs          runs          runs          runs          runs          runs
  critic=concat, encoder=lstm                  runs          runs          runs          runs          runs          runs
  critic=concat, encoder=mlp                   runs          runs          runs          runs          runs          runs
  critic=concat, encoder=tcn                   runs          runs          runs          runs          runs          runs
  critic=concat, encoder=transformer           runs          runs          runs          runs          runs          runs
  encoder=mlp, encoder_y=cnn                   runs          no-image:y    no-image:y    runs          runs          runs
  encoder=mlp, encoder_y=tcn                   runs          torch+4D      torch+4D      runs          runs          runs
  encoder=mlp, encoder_y=cnn2d                 image:y       runs          runs          image:y       image:y       image:y
  encoder=mlp, encoder_y=gru                   time:y        time:y        time:y        time:y        time:y        runs
  encoder=cnn2d, encoder_y=mlp                 runs          image:x       runs          image:x       image:x       image:x
  encoder=cnn, encoder_y=cnn2d                 image:y       runs          no-image:x    image:y       image:y       image:y
  custom_encoder=Flat, encoder=cnn             runs          runs          runs          runs          runs          runs
  encoder=cnn, custom_encoder_y=Flat           no-image:x    runs          no-image:x    runs          runs          runs
  custom_encoder=Flat, encoder=cnn2d           runs          runs          runs          runs          runs          runs
  encoder=cnn2d, custom_encoder_y=Flat         runs          image:x       runs          image:x       image:x       image:x
  custom_encoder=Flat, encoder=gru             runs          runs          runs          runs          runs          runs
  encoder=gru, custom_encoder_y=Flat           time:x        time:x        time:x        time:x        runs          time:x
  custom_encoder=Flat, encoder=tcn             runs          runs          runs          runs          runs          runs
  encoder=tcn, custom_encoder_y=Flat           torch+4D      runs          torch+4D      runs          runs          runs
  custom_critic=Scores, encoder=cnn            runs          runs          runs          runs          runs          runs
  custom_critic=Scores, encoder=cnn2d          runs          runs          runs          runs          runs          runs
  custom_critic=Scores, encoder=gru            runs          runs          runs          runs          runs          runs
  custom_critic=Scores, encoder=tcn            runs          runs          runs          runs          runs          runs
  A quantity of three signals, with the image as X, as Y and as the third signal
  conditional_mi, encoder=cnn                  torch         no-image:y    torch
  conditional_mi, encoder=cnn2d                image:y       image:x       image:x
  conditional_mi, encoder=mlp                  torch         runs          torch
  conditional_mi, encoder=tcn                  torch         torch+4D      torch
  A grid over the critic or over the encoder
  sweep_grid={'critic': ['concat', 'separable']}, encoder=cnn2d, rows and rows image:x
  sweep_grid={'critic': ['concat']}, encoder=cnn2d, rows and rows              runs
  sweep_grid={'encoder': ['mlp', 'cnn2d']}, image and rows                     image:y
  sweep_grid={'encoder_y': ['mlp', 'cnn2d']}, encoder=cnn2d, image and rows    image:y
  The text of the three refusals and of the warning
  encoder=cnn, image and rows: ValueError: Model(encoder='cnn') reads no images. The rows of `x` have the shape (120, 1, 6, 6). Model(encoder='cnn2d') keeps their spatial structure. Model(encoder='mlp') reads their C×H×W values as one flat row.
  encoder=cnn, rows and image: ValueError: Model(encoder='cnn') reads no images. The rows of `y` have the shape (120, 1, 6, 6). Model(encoder_y='cnn2d') keeps their spatial structure. Model(encoder_y='mlp') reads their C×H×W values as one flat row.
  encoder=cnn2d, image and rows: ValueError: Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (120, 3). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder_y='
  encoder=gru, rows and rows: ValueError: Model(encoder='gru') needs rows with a time axis. The call takes the rows of `x` as given, so they have none. Pass window_size=... so that the window of the call cuts `x`, or set Model(encoder='mlp') or Model(encoder='linear').
  encoder=tcn, rows and image: RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [32, 1, 6, 6]
      warns: Model(encoder='tcn') received 4-D input of shape (120, 1, 6, 6). The encoder flattens the spatial axes H and W. Model(encoder_y='cnn2d') keeps them for data with a spatial structure.
R59. The networks that dimensionality(embedding_dims=[1, 2], reference_dim=4, n_restarts=1) announces and trains
  x of 8 channels                                                    announces: This call trains 15 networks          trains: 15
  x of 8 channels, warn_networks_above=2                             announces: This call trains 15 networks          trains: 15
  x of 8 channels, n_channel_splits=3                                announces: This call trains 9 networks           trains:  9
  x of 3 channels                                                    announces: This call trains 9 networks           trains:  9
  x of 4 channels, n_channel_splits=10                               announces: This call trains 9 networks           trains:  9
  x of 2 channels                                                    announces: This call trains 3 networks           trains:  3
  x of 8 channels and y                                              announces: This call trains 3 networks           trains:  3
  x of 8 channels, channel_split_method='spatial'                    announces: This call trains 3 networks           trains:  3
  x of 8 channels, channel_split_method='lagged', temporal_lag=5     announces: This call trains 3 networks           trains:  3
  x of 8 channels, first_side_channels=[0, 1, 2]                     announces: This call trains 3 networks           trains:  3
  x of 8 channels, n_restarts=2, embedding_dims=[1, 2, 3]            announces: This call trains 40 networks          trains: 40
  x of 8 channels, embedding_dims='auto', confirm_steps=1            announces: This call trains at least 5 networks  trains: 13
  x of 8 channels, sweep_grid={'hidden_dim': [8, 16]}                announces: This call trains 30 networks          trains: 30
  spike times of 4 trains, window_size=0.3                           announces: This call trains 9 networks           trains:  9
  a record of 4 channels with time stamps, window_size=0.3           announces: This call trains 9 networks           trains:  9
  rows of shape (300, 5, 7)                                          announces: This call trains 15 networks          trains: 15
  images of 6 channels                                               announces: This call trains 15 networks          trains: 15
  images of 6 channels, channel_split_method='horizontal'            announces: This call trains 3 networks           trains:  3
R60. Two settings that a call accepts and does not read
  dimensionality(x, temporal_lag=50)                                 announces: This call trains 15 networks          trains: 15
      warns: These settings have no effect in this call and are ignored: dimensionality(temporal_lag=...) (dimensionality(channel_split_method='lagged') only).
  dimensionality(x, temporal_lag=50, channel_split_method='spatial') announces: This call trains 3 networks           trains:  3
      warns: These settings have no effect in this call and are ignored: dimensionality(temporal_lag=...) (dimensionality(channel_split_method='lagged') only).
  dimensionality(x, y, temporal_lag=50)                              announces: This call trains 3 networks           trains:  3
      warns: These settings have no effect in this call and are ignored: dimensionality(temporal_lag=...) (with `y` every fit compares `x` and `y` and splits no channels).
  dimensionality(x, temporal_lag=5, channel_split_method='lagged')   announces: This call trains 3 networks           trains:  3
  coding_precision(x, y, corruption_method='rounding', n_noise_draws=7) announces: This call trains 1 network            trains:  1
      warns: These settings have no effect in this call and are ignored: coding_precision(n_noise_draws=...) (coding_precision(corruption_method='noise') only).
  coding_precision(x, y, n_noise_draws=7)                            announces: This call trains 1 network            trains:  1
      warns: These settings have no effect in this call and are ignored: coding_precision(n_noise_draws=...) (coding_precision(corruption_method='noise') only).
  coding_precision(x, y, corruption_method='noise', n_noise_draws=7) announces: This call trains 1 network            trains:  1
  coding_precision(x, y, corruption_method='rounding')               announces: This call trains 1 network            trains:  1
"""
import logging
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from statsmodels.stats.outliers_influence import OLSInfluence

import neural_mi as nmi
from neural_mi.analysis import task as task_module
from neural_mi.analysis.ladder import _compute_fit_diagnostics, fit_ladder
from neural_mi.defaults import rigorous_settings
from neural_mi.models.embeddings import ENCODERS, BaseEncoder

QUIET = dict(show_progress=False, verbose=False)
KSG = nmi.Estimator('ksg')


def said(call):
    """The result of ``call`` (or the text of the error that stops it), its warnings and the lines of its log."""
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    shown = list(nmi.logger.handlers)
    nmi.logger.handlers = [handler]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = call()
            except Exception as error:
                result = f"{type(error).__name__}: {' '.join(str(error).split())}"
    finally:
        nmi.logger.handlers = shown
    return result, [' '.join(str(w.message).split()) for w in caught], lines


# ---------------------------------------------------------------------------
# R52 and R53. The residual and the leverage of a rigorous fit
# ---------------------------------------------------------------------------

def _straight_ladder(gammas, rng, grows):
    """A ladder on a straight line with ``gamma`` rungs at each gamma. With ``grows`` the noise of a rung grows with the
    root of gamma, as the weights of the fit assume. Without it every rung has the same noise."""
    gamma = np.repeat(gammas, gammas)
    noise = 0.05 * (np.sqrt(gamma) if grows else 1.0)
    return pd.DataFrame({'gamma': gamma, 'train_mi': 1.0 - 0.05 * gamma + rng.normal(0, 1, len(gamma)) * noise})


def _studentized(ladder):
    """The externally studentized residuals of the weighted fit of ``ladder``, by the influence measures of statsmodels
    for the ordinary fit of the rows scaled by the roots of their weights."""
    weights = 1 / ladder['gamma'].map(ladder['gamma'].value_counts())
    fit = sm.WLS(ladder['train_mi'], sm.add_constant(ladder['gamma']), weights=weights).fit()
    return np.abs(OLSInfluence(sm.OLS(fit.model.wendog, fit.model.wexog).fit()).resid_studentized_external)


def residual_and_leverage():
    print("R52. has_large_residual and max_residual on 1000 straight ladders of each kind")
    for gammas in (list(range(1, 6)), list(range(1, 11))):
        for grows in (False, True):
            flagged = above = 0
            ratios = []
            for seed in range(1000):
                ladder = _straight_ladder(gammas, np.random.default_rng(seed), grows)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    out = _compute_fit_diagnostics(ladder, gammas, 2.5, 0.2)
                    largest = _studentized(ladder).max()
                flagged += bool(out['has_large_residual'])
                above += bool(largest > 2.5)
                ratios.append(out['max_residual'] / largest)
            print(f"  gamma 1 to {gammas[-1]} ({len(ladder)} rungs), noise "
                  f"{'that grows with the root of gamma' if grows else 'equal at every rung'}: has_large_residual in "
                  f"{flagged} of 1000, the largest externally studentized residual is above 2.5 in {above} of 1000, "
                  f"max_residual is {np.median(ratios):.2f} times that residual (median)")
    print("R53. The leverage of a fit whose rungs lie at gamma 1, 2 and 2 (min_fit_points=2)")
    rungs = pd.DataFrame({'gamma': [1, 2, 2], 'train_mi': [1.00, 0.99, 0.99], 'curve_diagnosis': ['ok'] * 3})
    fit, texts, _ = said(lambda: fit_ladder(rungs, rigorous_settings({'min_fit_points': 2}), "Fit for this call: "))
    print(f"  leverage {fit['leverage']:.2f}, has_high_leverage {fit['has_high_leverage']}, is_reliable "
          f"{fit['is_reliable']}")
    for text in texts:
        print(f"  warns: {text[:150]}")


# ---------------------------------------------------------------------------
# R54. The record of the rows under equalize_rows (the step F-76 does not change it)
# ---------------------------------------------------------------------------

def record_under_equalize_rows():
    print("R54. The record of the rows of each value of a list, without and with equalize_rows=True")
    rng = np.random.default_rng(0)
    t = np.concatenate([np.arange(0, 400), np.arange(600, 1000)]).astype(float)
    s = rng.normal(size=(len(t), 1))
    u = s + rng.normal(size=s.shape)
    x, y = nmi.Continuous(s, timestamps=t), nmi.Continuous(u, timestamps=t)
    settings = dict(estimator=KSG, seed=1, **QUIET)
    calls = {
        "mi(x, y, window_size=[1, 40])":
            (lambda eq: nmi.mi(x, y, window_size=[1, 40], equalize_rows=eq, **settings), 'window_size'),
        "mi(x, y, window_size=2, lag=[0, 30])":
            (lambda eq: nmi.mi(x, y, window_size=2, lag=[0, 30], equalize_rows=eq, **settings), 'lag'),
        "active_information_storage(x, history_window=[1, 40])":
            (lambda eq: nmi.active_information_storage(x, history_window=[1, 40], equalize_rows=eq, **settings),
             'history_window'),
        "active_information_storage(x, history_window=[1, 2])":
            (lambda eq: nmi.active_information_storage(x, history_window=[1, 2], equalize_rows=eq, **settings),
             'history_window'),
        "transfer_entropy(source=x, target=y, history_window=[1, 40])":
            (lambda eq: nmi.transfer_entropy(source=x, target=y, history_window=[1, 40], equalize_rows=eq, **settings),
             'history_window'),
    }
    for label, (call, key) in calls.items():
        for equalize in (False, True):
            result, texts, _ = said(lambda: call(equalize))
            print(f"  {label}, equalize_rows={equalize}")
            for config_id, value in enumerate(result.dataframe[key]):
                # A repeat of several networks keeps the record of each network under details[config_id]['trainings'].
                table = result.repeats
                if 'n_windows_built' not in table.columns:
                    table = result.details[config_id]['trainings']
                row = table[table[key] == value].iloc[0] if key in table.columns else table.iloc[0]
                built, kept, share = row['n_windows_built'], row['n_windows_retained'], row['retained_window_fraction']
                rows = row['train_eval_rows'] if 'train_eval_rows' in row.index else None
                print(f"      {key}={value}: built {None if built is None or pd.isna(built) else int(built)}, kept "
                      f"{None if kept is None or pd.isna(kept) else int(kept)}, share {share:.3f}, rows that the "
                      f"estimator scores {None if rows is None or pd.isna(rows) else int(rows)}")
            told = [text[:70] for text in texts if 'were dropped (' in text or 'reach the estimator' in text]
            print(f"      warnings about its rows: {told if told else 'none'}")


# ---------------------------------------------------------------------------
# R55. The rows of the pairs of a quantity over time
# ---------------------------------------------------------------------------

def rows_of_the_pairs():
    print("R55. What a call says about the rows that it dropped, without and with the pairs of the channels")
    rng = np.random.default_rng(0)
    t = np.concatenate([np.arange(0, 30), np.arange(400, 430)]).astype(float)
    source = nmi.Continuous(rng.normal(size=(len(t), 2)), timestamps=t)
    target = nmi.Continuous(rng.normal(size=(len(t), 2)), timestamps=t)
    given = nmi.Continuous(rng.normal(size=(len(t), 1)), timestamps=t)
    settings = dict(history_window=5, estimator=KSG, seed=1, **QUIET)
    t_a = np.concatenate([np.arange(0, 200), np.arange(260, 430)]).astype(float)
    t_b = np.concatenate([np.arange(0, 100), np.arange(130, 430)]).astype(float)
    a = nmi.Continuous(rng.normal(size=(len(t_a), 2)), timestamps=t_a)
    b = nmi.Continuous(rng.normal(size=(len(t_b), 2)), timestamps=t_b)
    calls = {
        "transfer_entropy(source=x, target=y)": lambda: nmi.transfer_entropy(source=source, target=target, **settings),
        "transfer_entropy(source=x, target=y, pairwise=True)":
            lambda: nmi.transfer_entropy(source=source, target=target, pairwise=True, **settings),
        "transfer_entropy(source=x, target=y, pairwise=True, both_directions=True)":
            lambda: nmi.transfer_entropy(source=source, target=target, pairwise=True, both_directions=True, **settings),
        "transfer_entropy(source=x, target=y, pairwise=True, lag=2)":
            lambda: nmi.transfer_entropy(source=source, target=target, pairwise=True, lag=2, **settings),
        "transfer_entropy(source=x, target=y, pairwise=True, permutation=Permutation(n_permutations=2))":
            lambda: nmi.transfer_entropy(source=source, target=target, pairwise=True,
                                         permutation=nmi.Permutation(n_permutations=2), **settings),
        "transfer_entropy(source=x, target=y, pairwise=True, history_window=[3, 5])":
            lambda: nmi.transfer_entropy(source=source, target=target, pairwise=True,
                                         **{**settings, 'history_window': [3, 5]}),
        "transfer_entropy(x, pairwise=True)": lambda: nmi.transfer_entropy(source, pairwise=True, **settings),
        "conditional_transfer_entropy(source=x, target=y, given=w)":
            lambda: nmi.conditional_transfer_entropy(source=source, target=target, given=given, **settings),
        "conditional_transfer_entropy(source=x, target=y, given=w, pairwise=True)":
            lambda: nmi.conditional_transfer_entropy(source=source, target=target, given=given, pairwise=True,
                                                     **settings),
        "two signals with pauses at different times, transfer_entropy(source=a, target=b)":
            lambda: nmi.transfer_entropy(source=a, target=b, **settings),
        "two signals with pauses at different times, transfer_entropy(source=a, target=b, pairwise=True)":
            lambda: nmi.transfer_entropy(source=a, target=b, pairwise=True, **settings),
    }
    for label, call in calls.items():
        _, texts, _ = said(call)
        told = [text[:74] for text in texts if 'rows were dropped (' in text or 'reach the estimator' in text]
        print(f"  {label}")
        for text in told or ['no warning about its rows']:
            print(f"      {text}")


# ---------------------------------------------------------------------------
# R141. The name of each signal in a message
# ---------------------------------------------------------------------------

def names_of_the_signals():
    print("R141. The name that a message gives a signal `bad`")
    rng = np.random.default_rng(0)
    a, w = rng.normal(size=(300, 2)), rng.normal(size=(300, 1))
    with_nan, constant = rng.normal(size=(300, 2)), rng.normal(size=(300, 2))
    with_nan[5, 1] = np.nan
    constant[:, 1] = 3.0
    settings = dict(estimator=KSG, seed=0, **QUIET)
    for kind, bad in (("`bad` holds one value that is NaN", with_nan), ("one channel of `bad` is constant", constant)):
        print(f"  {kind}")
        calls = {
            "mi(a, bad, pairwise=True)": lambda: nmi.mi(a, bad, pairwise=True, **settings),
            "mi(bad, pairwise=True)": lambda: nmi.mi(bad, pairwise=True, **settings),
            "conditional_mi(a, bad, given=w)": lambda: nmi.conditional_mi(a, bad, given=w, **settings),
            "conditional_mi(a, bad, given=w, pairwise=True)":
                lambda: nmi.conditional_mi(a, bad, given=w, pairwise=True, **settings),
            "conditional_mi(bad, a, given=w, pairwise=True)":
                lambda: nmi.conditional_mi(bad, a, given=w, pairwise=True, **settings),
            "conditional_mi(a, a, given=bad, pairwise=True)":
                lambda: nmi.conditional_mi(a, a[::-1].copy(), given=bad, pairwise=True, **settings),
            "transfer_entropy(source=a, target=bad, pairwise=True)":
                lambda: nmi.transfer_entropy(source=a, target=bad, pairwise=True, history_window=2, **settings),
            "transfer_entropy(bad, pairwise=True)":
                lambda: nmi.transfer_entropy(bad, pairwise=True, history_window=2, **settings),
            "conditional_transfer_entropy(source=a, target=bad, given=w)":
                lambda: nmi.conditional_transfer_entropy(source=a, target=bad, given=w, history_window=2, **settings),
            "conditional_transfer_entropy(source=a, target=bad, given=w, pairwise=True)":
                lambda: nmi.conditional_transfer_entropy(source=a, target=bad, given=w, pairwise=True,
                                                         history_window=2, **settings),
        }
        for label, call in calls.items():
            result, texts, _ = said(call)
            told = result if isinstance(result, str) else next((text for text in texts if 'constant channel' in text),
                                                               'runs and names no signal')
            print(f"      {label:76s} {told[:58]}".rstrip())


def a_term_of_constant_columns():
    print("R146. A term whose columns are all constant, with Estimator('ksg') and its exclusion_window='auto'")
    from neural_mi.estimators.ksg import autocorrelation_time
    rng = np.random.default_rng(0)
    a = rng.normal(size=(300, 2))
    flat = a.copy()
    flat[:, 1] = 3.0
    def time_of(*rows):
        try:
            return autocorrelation_time(*rows)
        except ValueError as error:
            return f"ValueError: {str(error)[:150]}"

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        print(f"  autocorrelation_time of 298 rows of one constant column: {time_of(np.ones((298, 1)))}")
        print(f"  autocorrelation_time of 298 rows of one constant column and one column of white noise: "
              f"{time_of(np.ones((298, 1)), rng.normal(size=(298, 1)))}")
    settings = dict(seed=0, **QUIET)
    without = nmi.Estimator('ksg', exclusion_window=0)
    calls = {
        "mi(a, constant)": lambda: nmi.mi(a, flat[:, 1:], estimator=KSG, **settings),
        "mi(constant, constant)": lambda: nmi.mi(flat[:, 1:], flat[:, 1:].copy(), estimator=KSG, **settings),
        "active_information_storage(constant, history_window=2)":
            lambda: nmi.active_information_storage(flat[:, 1:], history_window=2, estimator=KSG, **settings),
        "active_information_storage(constant, history_window=2), exclusion_window=0":
            lambda: nmi.active_information_storage(flat[:, 1:], history_window=2, estimator=without, **settings),
        "active_information_storage(two channels of which one is constant, history_window=2)":
            lambda: nmi.active_information_storage(flat, history_window=2, estimator=KSG, **settings),
        "transfer_entropy(source=a, target=constant, history_window=2)":
            lambda: nmi.transfer_entropy(source=a, target=flat[:, 1:], history_window=2, estimator=KSG, **settings),
        "transfer_entropy(source=a, target=constant, history_window=2), exclusion_window=0":
            lambda: nmi.transfer_entropy(source=a, target=flat[:, 1:], history_window=2, estimator=without,
                                         **settings),
        "transfer_entropy(source=constant, target=a, history_window=2)":
            lambda: nmi.transfer_entropy(source=flat[:, 1:], target=a, history_window=2, estimator=KSG, **settings),
    }
    for label, call in calls.items():
        result, _, _ = said(call)
        outcome = result[:150].rstrip() if isinstance(result, str) else f"runs, estimate {result.estimate:.4f} bits"
        print(f"  {label}: {outcome}")


# ---------------------------------------------------------------------------
# R56 and R57. The trials of a permutation test, and an image that is one pixel high
# ---------------------------------------------------------------------------

def trials_and_a_flat_image():
    print("R56. A permutation test with two repeats on strongly dependent data")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 3)).astype('float32')
    y = (x + 0.2 * rng.normal(size=x.shape)).astype('float32')
    result, texts, _ = said(lambda: nmi.mi(
        x, y, n_repeats=2, permutation=nmi.Permutation(n_permutations=4),
        training=nmi.Training(max_epochs=25, patience=25, learning_rate=1e-2, batch_size=64),
        model=nmi.Model(hidden_dim=16, embedding_dim=4), seed=1, device='cpu', **QUIET))
    print(f"  the estimates of the two repeats: {result.repeats['estimate'].round(3).tolist()}, p_value "
          f"{result.dataframe['p_value'].iloc[0]:.2f}")
    told = [text[:130] for text in texts if 'produced nothing' in text]
    print(f"  warnings about a repeat that produced nothing: {told if told else 'none'}")
    print("R57. dimensionality() on an image of shape (300, 1, 1, 8)")
    image = rng.normal(size=(300, 1, 1, 8)).astype('float32')
    for method in ('horizontal', 'row_interleaved', 'diagonal', 'antidiagonal', 'vertical'):
        result, _, _ = said(lambda: nmi.dimensionality(
            image, channel_split_method=method, embedding_dims=[1], reference_dim=4, n_restarts=1,
            training=nmi.Training(max_epochs=1), seed=1, device='cpu', **QUIET))
        outcome = (result[:112].rstrip() if isinstance(result, str)
                   else f"runs, estimates {result.dataframe['estimate_mean'].round(4).tolist()}")
        print(f"  channel_split_method='{method}': {outcome}")


# ---------------------------------------------------------------------------
# R58 and R140. The rows that the encoder of each side reads
# ---------------------------------------------------------------------------

class Flat(BaseEncoder):
    """A class of the caller that reads rows of any shape as one flat row."""

    def __init__(self, input_dim, embedding_dim, **settings):
        super().__init__()
        self.net = torch.nn.Linear(input_dim, embedding_dim)

    def forward(self, x):
        return self.net(x.flatten(1))


class Scores(torch.nn.Module):
    """A critic of the caller that scores the flat rows of each pair with two linear maps."""

    def __init__(self, input_dim_x, input_dim_y):
        super().__init__()
        self.f, self.g = torch.nn.Linear(input_dim_x, 4), torch.nn.Linear(input_dim_y, 4)

    def forward(self, x, y):
        return self.f(x.flatten(1)) @ self.g(y.flatten(1)).T, torch.tensor(0.0)


def _outcome(call):
    """One word for what ``call`` does: it runs, the library refuses it with one of its three messages on the rows of
    an encoder, or it stops with an error of torch. ``+4D`` marks the warning about rows of four axes."""
    result, texts, _ = said(call)
    warned = '+4D' if any('received 4-D input' in text for text in texts) else ''
    if not isinstance(result, str):
        return 'runs' + warned
    for words, code in (('reads no images', 'no-image'), ('reads images, rows of shape', 'image'),
                        ('with a time axis', 'time')):
        if words in result:
            # The message names the signal by its argument. The code before the step F-76 wrote X for the first one.
            side = next((name for name in ('x', 'y') if f"of `{name}`" in result or f"of {name.upper()} " in result),
                        '?')
            return f"{code}:{side}{warned}"
    return f"{'torch' if result.startswith('RuntimeError') else result.split(':')[0]}{warned}"


def rows_of_each_encoder():
    print("R58 and R140. What a call does with each layout of rows, for each encoder")
    print("  The six columns are the layouts of X and Y. They are an image and rows, rows and an image, two images,")
    print("  rows and rows, rows with a time axis and rows, and rows and rows with a time axis. An image has the shape")
    print("  (120, 1, 6, 6). Rows have the shape (120, 3). Rows with a time axis have the shape (120, 3, 4).")
    print("  runs: the call returns a result. torch: the call stops with an error of torch.")
    print("  no-image:s: the library refuses, because the encoder reads no images. The message names the signal s.")
    print("  image:s: the library refuses, because the encoder reads images only.")
    print("  time:s: the library refuses, because the encoder needs rows with a time axis.")
    print("  +4D: the call warns that the encoder flattens the spatial axes of rows of four axes.")
    print("  Flat is a class of the caller that embeds one side. Scores is a class of the caller that builds the")
    print("  critic.")
    rng = np.random.default_rng(0)
    image = rng.normal(size=(120, 1, 6, 6)).astype(np.float32)
    rows = rng.normal(size=(120, 3)).astype(np.float32)
    series = rng.normal(size=(120, 3, 4)).astype(np.float32)
    layouts = [(image, rows), (rows, image), (image, image), (rows, rows), (series, rows), (rows, series)]
    training = nmi.Training(max_epochs=1, batch_size=32)

    def model(**settings):
        return nmi.Model(hidden_dim=8, embedding_dim=4, **settings)

    def line(label, **settings):
        cells = [_outcome(lambda: nmi.mi(x, y, model=model(**settings), training=training, seed=0, **QUIET))
                 for x, y in layouts]
        print(f"  {label:44s} " + ' '.join(f"{cell:13s}" for cell in cells).rstrip())

    for critic in ('separable', 'hybrid', 'concat'):
        for encoder in sorted(ENCODERS):
            line(f"critic={critic}, encoder={encoder}", critic=critic, encoder=encoder)
    for encoder, encoder_y in (('mlp', 'cnn'), ('mlp', 'tcn'), ('mlp', 'cnn2d'), ('mlp', 'gru'), ('cnn2d', 'mlp'),
                               ('cnn', 'cnn2d')):
        line(f"encoder={encoder}, encoder_y={encoder_y}", encoder=encoder, encoder_y=encoder_y)
    for encoder in ('cnn', 'cnn2d', 'gru', 'tcn'):
        line(f"custom_encoder=Flat, encoder={encoder}", custom_encoder=Flat, encoder=encoder)
        line(f"encoder={encoder}, custom_encoder_y=Flat", encoder=encoder, custom_encoder_y=Flat)
    for encoder in ('cnn', 'cnn2d', 'gru', 'tcn'):
        line(f"custom_critic=Scores, encoder={encoder}", custom_critic=Scores, encoder=encoder)
    print("  A quantity of three signals, with the image as X, as Y and as the third signal")
    for encoder in ('cnn', 'cnn2d', 'mlp', 'tcn'):
        cells = [_outcome(lambda: nmi.conditional_mi(x, y, given=w, model=model(encoder=encoder), training=training,
                                                     seed=0, **QUIET))
                 for x, y, w in ((image, rows, rows), (rows, image, rows), (rows, rows, image))]
        print(f"  {'conditional_mi, encoder=' + encoder:44s} " + ' '.join(f"{cell:13s}" for cell in cells).rstrip())
    print("  A grid over the critic or over the encoder")
    grids = {
        "sweep_grid={'critic': ['concat', 'separable']}, encoder=cnn2d, rows and rows":
            lambda: nmi.mi(rows, rows, model=model(encoder='cnn2d'), sweep_grid={'critic': ['concat', 'separable']},
                           training=training, seed=0, **QUIET),
        "sweep_grid={'critic': ['concat']}, encoder=cnn2d, rows and rows":
            lambda: nmi.mi(rows, rows, model=model(encoder='cnn2d'), sweep_grid={'critic': ['concat']},
                           training=training, seed=0, **QUIET),
        "sweep_grid={'encoder': ['mlp', 'cnn2d']}, image and rows":
            lambda: nmi.mi(image, rows, model=model(), sweep_grid={'encoder': ['mlp', 'cnn2d']}, training=training,
                           seed=0, **QUIET),
        "sweep_grid={'encoder_y': ['mlp', 'cnn2d']}, encoder=cnn2d, image and rows":
            lambda: nmi.mi(image, rows, model=model(encoder='cnn2d'), sweep_grid={'encoder_y': ['mlp', 'cnn2d']},
                           training=training, seed=0, **QUIET),
    }
    for label, call in grids.items():
        print(f"  {label:76s} {_outcome(call)}")
    print("  The text of the three refusals and of the warning")
    for label, x, y, settings in (("encoder=cnn, image and rows", image, rows, dict(encoder='cnn')),
                                  ("encoder=cnn, rows and image", rows, image, dict(encoder='cnn')),
                                  ("encoder=cnn2d, image and rows", image, rows, dict(encoder='cnn2d')),
                                  ("encoder=gru, rows and rows", rows, rows, dict(encoder='gru')),
                                  ("encoder=tcn, rows and image", rows, image, dict(encoder='tcn'))):
        result, texts, _ = said(lambda: nmi.mi(x, y, model=model(**settings), training=training, seed=0, **QUIET))
        print(f"  {label}: {str(result)[:260]}")
        for text in texts:
            if 'received 4-D input' in text:
                print(f"      warns: {text[:230]}")


# ---------------------------------------------------------------------------
# R59 and R60. The networks that dimensionality() announces, and two settings that a call does not read
# ---------------------------------------------------------------------------

def _counted(label, call):
    """Print the number of networks that ``call`` announces, the number that it trains and its warnings about settings
    without an effect."""
    trained = []
    train = task_module._train

    def counting(task, *args, **kwargs):
        # A task that only times training steps trains no network of the result.
        if not task.time_steps:
            trained.append(1)
        return train(task, *args, **kwargs)

    task_module._train = counting
    try:
        result, texts, lines = said(call)
    finally:
        task_module._train = train
    if isinstance(result, str):
        print(f"  {label:66s} stops: {result[:120]}")
        return
    announced = next((text.split(', more than')[0].rstrip('.') for text in texts + lines
                      if text.startswith('This call trains')), 'nothing')
    print(f"  {label:66s} announces: {announced:37s} trains: {len(trained):2d}")
    for text in texts:
        if 'have no effect' in text:
            print(f"      warns: {text[:200]}")


def networks_and_settings():
    rng = np.random.default_rng(0)
    model, training = nmi.Model(hidden_dim=8), nmi.Training(max_epochs=1, batch_size=64)
    x8, x3, x4, x2 = (rng.normal(size=(400, n)).astype(np.float32) for n in (8, 3, 4, 2))
    y = rng.normal(size=(400, 3)).astype(np.float32)
    settings = dict(embedding_dims=[1, 2], reference_dim=4, n_restarts=1, model=model, training=training, seed=0,
                    n_workers=1, show_progress=False, verbose=True)
    print("R59. The networks that dimensionality(embedding_dims=[1, 2], reference_dim=4, n_restarts=1) announces and "
          "trains")
    _counted("x of 8 channels", lambda: nmi.dimensionality(x8, **settings))
    _counted("x of 8 channels, warn_networks_above=2",
             lambda: nmi.dimensionality(x8, warn_networks_above=2, **settings))
    _counted("x of 8 channels, n_channel_splits=3", lambda: nmi.dimensionality(x8, n_channel_splits=3, **settings))
    _counted("x of 3 channels", lambda: nmi.dimensionality(x3, **settings))
    _counted("x of 4 channels, n_channel_splits=10", lambda: nmi.dimensionality(x4, n_channel_splits=10, **settings))
    _counted("x of 2 channels", lambda: nmi.dimensionality(x2, **settings))
    _counted("x of 8 channels and y", lambda: nmi.dimensionality(x8, y, **settings))
    _counted("x of 8 channels, channel_split_method='spatial'",
             lambda: nmi.dimensionality(x8, channel_split_method='spatial', **settings))
    _counted("x of 8 channels, channel_split_method='lagged', temporal_lag=5",
             lambda: nmi.dimensionality(x8, channel_split_method='lagged', temporal_lag=5, **settings))
    _counted("x of 8 channels, first_side_channels=[0, 1, 2]",
             lambda: nmi.dimensionality(x8, first_side_channels=[0, 1, 2], **settings))
    _counted("x of 8 channels, n_restarts=2, embedding_dims=[1, 2, 3]",
             lambda: nmi.dimensionality(x8, **{**settings, 'n_restarts': 2, 'embedding_dims': [1, 2, 3]}))
    _counted("x of 8 channels, embedding_dims='auto', confirm_steps=1",
             lambda: nmi.dimensionality(x8, confirm_steps=1, **{**settings, 'embedding_dims': 'auto'}))
    _counted("x of 8 channels, sweep_grid={'hidden_dim': [8, 16]}",
             lambda: nmi.dimensionality(x8, sweep_grid={'hidden_dim': [8, 16]},
                                        **{k: v for k, v in settings.items() if k != 'model'}))
    spikes = [np.sort(rng.uniform(0, 60, 600)) for _ in range(4)]
    t = np.arange(0, 60, 0.01)
    record = np.sin(t)[:, None] + 0.1 * rng.normal(size=(len(t), 4))
    _counted("spike times of 4 trains, window_size=0.3",
             lambda: nmi.dimensionality(nmi.Spikes(spikes, bin_size=0.05), window_size=0.3, **settings))
    _counted("a record of 4 channels with time stamps, window_size=0.3",
             lambda: nmi.dimensionality(nmi.Continuous(record, timestamps=t), window_size=0.3, **settings))
    _counted("rows of shape (300, 5, 7)",
             lambda: nmi.dimensionality(rng.normal(size=(300, 5, 7)).astype(np.float32), **settings))
    _counted("images of 6 channels",
             lambda: nmi.dimensionality(rng.normal(size=(300, 6, 4, 4)).astype(np.float32), **settings))
    _counted("images of 6 channels, channel_split_method='horizontal'",
             lambda: nmi.dimensionality(rng.normal(size=(300, 6, 4, 4)).astype(np.float32),
                                        channel_split_method='horizontal', **settings))
    print("R60. Two settings that a call accepts and does not read")
    _counted("dimensionality(x, temporal_lag=50)", lambda: nmi.dimensionality(x8, temporal_lag=50, **settings))
    _counted("dimensionality(x, temporal_lag=50, channel_split_method='spatial')",
             lambda: nmi.dimensionality(x8, temporal_lag=50, channel_split_method='spatial', **settings))
    _counted("dimensionality(x, y, temporal_lag=50)", lambda: nmi.dimensionality(x8, y, temporal_lag=50, **settings))
    _counted("dimensionality(x, temporal_lag=5, channel_split_method='lagged')",
             lambda: nmi.dimensionality(x8, temporal_lag=5, channel_split_method='lagged', **settings))
    precision = dict(corruption_levels=[0.0, 0.5], model=model, training=training, seed=0, show_progress=False,
                     verbose=True)
    _counted("coding_precision(x, y, corruption_method='rounding', n_noise_draws=7)",
             lambda: nmi.coding_precision(x3, y, corruption_method='rounding', n_noise_draws=7, **precision))
    _counted("coding_precision(x, y, n_noise_draws=7)",
             lambda: nmi.coding_precision(x3, y, n_noise_draws=7, **precision))
    _counted("coding_precision(x, y, corruption_method='noise', n_noise_draws=7)",
             lambda: nmi.coding_precision(x3, y, corruption_method='noise', n_noise_draws=7, **precision))
    _counted("coding_precision(x, y, corruption_method='rounding')",
             lambda: nmi.coding_precision(x3, y, corruption_method='rounding', **precision))


if __name__ == '__main__':
    residual_and_leverage()
    record_under_equalize_rows()
    rows_of_the_pairs()
    names_of_the_signals()
    a_term_of_constant_columns()
    trials_and_a_flat_image()
    rows_of_each_encoder()
    networks_and_settings()
