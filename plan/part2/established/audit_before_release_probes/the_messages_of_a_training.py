"""What does a training say about its epochs, its settings and its augmentations, and which network does it read?

The script follows the entries R89 to R98 and R125 of plan/part2/7_audit_before_release.md. Each call trains small
networks on 300 rows of two channels.

- Part 1 makes the held-out evaluation return NaN at chosen epochs. It prints the number of epochs that the training
  ran, the epoch that the library chose and the estimate, beside the messages about the epochs (R89 and R92).
- Part 2 gives the held-out curve a known shape and prints the two messages that name an epoch (R125).
- Part 3 turns mixed precision on for the CPU (R91), keeps the embeddings of every row (R93) and passes each value of
  embedding_whitening_method (R90).
- Part 4 trains a conditional MI with augmentations. The joint term of this quantity augments a pair (R98).
- Part 5 makes calls whose estimate and messages do not depend on any of these entries (R94 to R97). It prints every
  digit of each estimate.

Each line gives a call and what it returns or the error that stops it. A line "warns" or "logs" below it gives a
message of the call, cut after 300 characters. Run it from the root of the repository:

    python plan/part2/established/audit_before_release_probes/the_messages_of_a_training.py

A copy of the script in the root of a worktree of an earlier commit prints the lines of that commit.

OUTPUT_BEFORE (commit df9cb58)

PART 1. An epoch whose held-out value is NaN (R89, R92)
  no NaN, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
  no NaN, patience=30: epochs 12, best_epoch 11, estimate 0.0034692340332045757
  NaN at epoch 0, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
      warns: NaN MI detected at epoch 1 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
  NaN at epoch 2, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
      warns: NaN MI detected at epoch 3 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
  NaN at epoch 2, patience=1: epochs 3, best_epoch 1, estimate 0.0003102567021565068
      warns: NaN MI detected at epoch 3 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The held-out MI curve does not rise clearly above its own noise. Its top lies less than Evaluation(resolved_above_noise=8) times its epoch-to-epoch noise above zero, or less than Evaluation(above_zero_se=3) standard errors of its held-out rows, so the data determine neither the epoch at which the es
      logs: Early stopping at epoch 3.
  NaN at epochs 2 and 3, patience=2: epochs 4, best_epoch 1, estimate 0.0003102567021565068
      warns: NaN MI detected at epoch 3 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The held-out MI curve does not rise clearly above its own noise. Its top lies less than Evaluation(resolved_above_noise=8) times its epoch-to-epoch noise above zero, or less than Evaluation(above_zero_se=3) standard errors of its held-out rows, so the data determine neither the epoch at which the es
      warns: 'NaN MI detected at epoch 3 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 2 times in this call and shown once.
      logs: Early stopping at epoch 4.
  NaN at epochs 1, 3, 5, 7, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
      warns: NaN MI detected at epoch 2 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: 'NaN MI detected at epoch 2 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 4 times in this call and shown once.
  NaN from epoch 4 on, patience=30: failed: Training stopped after 3 consecutive NaN values of the held-out MI (epochs 5 to 7), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels without variance.
      warns: NaN MI detected at epoch 5 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The network failed to train. Training stopped after 3 consecutive NaN values of the held-out MI (epochs 5 to 7), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels wi
      warns: 'NaN MI detected at epoch 5 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 2 times in this call and shown once.
  NaN from epoch 4 on, patience=1: epochs 5, best_epoch 3, estimate 0.000651470281468319
      warns: NaN MI detected at epoch 5 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The held-out MI curve does not rise clearly above its own noise. Its top lies less than Evaluation(resolved_above_noise=8) times its epoch-to-epoch noise above zero, or less than Evaluation(above_zero_se=3) standard errors of its held-out rows, so the data determine neither the epoch at which the es
      logs: Early stopping at epoch 5.
  NaN from epoch 4 on, patience=2, max_nan_epochs=10: epochs 6, best_epoch 3, estimate 0.000651470281468319
      warns: NaN MI detected at epoch 5 (consecutive NaN streak: 1 of Training(max_nan_epochs=10)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The held-out MI curve does not rise clearly above its own noise. Its top lies less than Evaluation(resolved_above_noise=8) times its epoch-to-epoch noise above zero, or less than Evaluation(above_zero_se=3) standard errors of its held-out rows, so the data determine neither the epoch at which the es
      warns: 'NaN MI detected at epoch 5 (consecutive NaN streak: 1 of Training(max_nan_epochs=10))' was raised 2 times in this call and shown once.
      logs: Early stopping at epoch 6.
  NaN from epoch 4 on, max_nan_epochs=10, max_epochs=8: epochs 8, best_epoch 3, estimate 0.000651470281468319
      warns: NaN MI detected at epoch 5 (consecutive NaN streak: 1 of Training(max_nan_epochs=10)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: 'NaN MI detected at epoch 5 (consecutive NaN streak: 1 of Training(max_nan_epochs=10))' was raised 4 times in this call and shown once.
  NaN from epoch 0 on: failed: Training stopped after 3 consecutive NaN values of the held-out MI (epochs 1 to 3), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels without variance.
      warns: NaN MI detected at epoch 1 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This step will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The network failed to train. Training stopped after 3 consecutive NaN values of the held-out MI (epochs 1 to 3), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels wi
      warns: 'NaN MI detected at epoch 1 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 2 times in this call and shown once.
PART 2. The two messages that name an epoch (R125)
  a top that comes and goes early, epoch_selection_method='plateau_start': best_epoch 2, peak_epoch 2, curve_diagnosis too_fast
      warns: The held-out MI reached its top at epoch 2 and fell clearly soon after, by more than Evaluation(too_fast_fall_noise=3) noise units within Evaluation(too_fast_fall_epochs=8) epochs. A top this early lies within the 6 epochs over which the curve is smoothed, so the start of the curve determined it. Lo
  a top that comes and goes early, epoch_selection_method='peak': best_epoch 2, peak_epoch 2, curve_diagnosis too_fast
      warns: The held-out MI reached its top at epoch 2 and fell clearly soon after, by more than Evaluation(too_fast_fall_noise=3) noise units within Evaluation(too_fast_fall_epochs=8) epochs. A top this early lies within the 6 epochs over which the curve is smoothed, so the start of the curve determined it. Lo
  a noisy early top, epoch_selection_method='plateau_start': best_epoch 2, peak_epoch 3, curve_diagnosis too_fast
      warns: The held-out MI reached its top at epoch 3 and fell clearly soon after, by more than Evaluation(too_fast_fall_noise=3) noise units within Evaluation(too_fast_fall_epochs=8) epochs. A top this early lies within the 6 epochs over which the curve is smoothed, so the start of the curve determined it. Lo
  a noisy early top, epoch_selection_method='peak': best_epoch 3, peak_epoch 3, curve_diagnosis too_fast
      warns: The held-out MI reached its top at epoch 3 and fell clearly soon after, by more than Evaluation(too_fast_fall_noise=3) noise units within Evaluation(too_fast_fall_epochs=8) epochs. A top this early lies within the 6 epochs over which the curve is smoothed, so the start of the curve determined it. Lo
  a curve below zero, epoch_selection_method='plateau_start': best_epoch 5, peak_epoch 5, curve_diagnosis not_resolved
      warns: Every held-out MI of the training history is at most 0 (the largest is -0.0029 bits at epoch 5). The network learned no representation that generalises. This usually means too few epochs, too high a learning rate or degenerate data. The training MI is reported as 0 bits. The raw training MI was 0.00
  a curve below zero, epoch_selection_method='peak': best_epoch 5, peak_epoch 5, curve_diagnosis not_resolved
      warns: Every held-out MI of the training history is at most 0 (the largest is -0.0029 bits at epoch 5). The network learned no representation that generalises. This usually means too few epochs, too high a learning rate or degenerate data. The training MI is reported as 0 bits. The raw training MI was 0.00
PART 3. Mixed precision, tracked embeddings and whitening (R90, R91, R93)
  use_mixed_precision=True: estimate 0.000651470281468319
  use_mixed_precision='auto': estimate 0.000651470281468319
  use_mixed_precision=False: estimate 0.000651470281468319
  use_mixed_precision=True, a grid of two sizes: estimate 0.0005028772711228525
  track_embeddings='full': estimate 0.000651470281468319
      warns: Output(track_embeddings='full') stores the embeddings of all 300 rows at every epoch. That takes 300 × embedding_dim × max_epochs × 4 bytes. A whole number, as in Output(track_embeddings=512), tracks the first rows only.
  embedding_whitening_method=None: estimate 0.000651470281468319, participation_ratio_eig 2.018751777968184
  embedding_whitening_method='std': estimate 0.000651470281468319, participation_ratio_eig 2.018751777968184
  embedding_whitening_method='zca': estimate 0.000651470281468319, participation_ratio_eig 2.8000464070925
  embedding_whitening_method='none': estimate 0.000651470281468319, participation_ratio_eig 1.3533436221685602
PART 4. The augmentations of a conditional MI (R98)
  conditional_mi, intensity_scale: estimate 0.03515600555877189, mi_xw_y 0.0351642607260133, mi_w_y 8.255167241414813e-06
  conditional_mi, custom: estimate 0.028383328767794484, mi_xw_y 0.028383328767794484, mi_w_y 0.0
  conditional_mi, intensity_scale and gaussian_noise: estimate 0.03493036432083988, mi_xw_y 0.03493036432083988, mi_w_y 0.0
  conditional_mi, intensity_scale and channel_dropout: estimate 0.035666450066532705, mi_xw_y 0.035666450066532705, mi_w_y 0.0
  conditional_mi, gaussian_noise, channel_dropout and custom: estimate 0.02764586716089476, mi_xw_y 0.02764586716089476, mi_w_y 0.0
  conditional_mi, intensity_scale and custom: estimate 0.028666068245812942, mi_xw_y 0.028666068245812942, mi_w_y 0.0
  conditional_mi, all four: estimate 0.027246179480289595, mi_xw_y 0.027246179480289595, mi_w_y 0.0
  mi, intensity_scale and custom: estimate 0.09808376957887012
  mi, all four: estimate 0.08859651862667414
PART 5. Calls that must not change (R94 to R97)
  scheduler='cosine': estimate 0.0003694187340533129
  scheduler='step': estimate 0.0001891809159490895
  scheduler='plateau': estimate 0.000651470281468319
  scheduler='cosine_warmup': estimate 0.00029993774310473824
  split_method='blocked', every row in blocks of 16: estimate 0.0005761050775186194
      logs: The held-out MI is evaluated on all 30 rows in 2 blocks of at most 15 rows at every epoch, averaged. A single evaluation is limited to Evaluation(max_eval_rows=16). Each block uses its own rows as negatives, so the InfoNCE ceiling is log(15) and the precision is that of all 30 rows. Every epoch cost
      logs: The training MI is evaluated on all 243 rows in 16 blocks of at most 16 rows, averaged. A single evaluation is limited to Evaluation(max_eval_rows=16). Each block uses its own rows as negatives, so the InfoNCE ceiling is log(16) and the precision is that of all 243 rows. Raise Evaluation(max_eval_ro
  split_method='random', every row in blocks of 16: estimate 0.0010069138327070764
      logs: The held-out MI is evaluated on all 30 rows in 2 blocks of at most 15 rows at every epoch, averaged. A single evaluation is limited to Evaluation(max_eval_rows=16). Each block uses its own rows as negatives, so the InfoNCE ceiling is log(15) and the precision is that of all 30 rows. Every epoch cost
      logs: The training MI is evaluated on all 270 rows in 17 blocks of at most 16 rows, averaged. A single evaluation is limited to Evaluation(max_eval_rows=16). Each block uses its own rows as negatives, so the InfoNCE ceiling is log(16) and the precision is that of all 270 rows. Raise Evaluation(max_eval_ro
  rotated embeddings, 'std': estimate 0.000651470281468319
  rotated embeddings, 'zca': estimate 0.000651470281468319
  rotated embeddings, 'none': estimate 0.000651470281468319
  split_gap_fraction=0.5, n_test_blocks=3: estimate 0.0005978116943991228

OUTPUT_AFTER

PART 1. An epoch whose held-out value is NaN (R89, R92)
  no NaN, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
  no NaN, patience=30: epochs 12, best_epoch 11, estimate 0.0034692340332045757
  NaN at epoch 0, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
      warns: NaN MI detected at epoch 0 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
  NaN at epoch 2, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
      warns: NaN MI detected at epoch 2 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
  NaN at epoch 2, patience=1: epochs 30, best_epoch 29, estimate 0.029525293569523534
      warns: NaN MI detected at epoch 2 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
  NaN at epochs 2 and 3, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
      warns: NaN MI detected at epoch 2 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: 'NaN MI detected at epoch 2 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 2 times in this call and shown once.
  NaN at epochs 1, 3, 5, 7, patience=2: epochs 30, best_epoch 29, estimate 0.029525293569523534
      warns: NaN MI detected at epoch 1 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: 'NaN MI detected at epoch 1 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 4 times in this call and shown once.
  NaN from epoch 4 on, patience=30: failed: Training stopped after 3 consecutive NaN values of the held-out MI (epochs 4 to 6), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels without variance.
      warns: NaN MI detected at epoch 4 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The network failed to train. Training stopped after 3 consecutive NaN values of the held-out MI (epochs 4 to 6), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels wi
      warns: 'NaN MI detected at epoch 4 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 2 times in this call and shown once.
  NaN from epoch 4 on, patience=1: failed: Training stopped after 3 consecutive NaN values of the held-out MI (epochs 4 to 6), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels without variance.
      warns: NaN MI detected at epoch 4 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The network failed to train. Training stopped after 3 consecutive NaN values of the held-out MI (epochs 4 to 6), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels wi
      warns: 'NaN MI detected at epoch 4 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 2 times in this call and shown once.
  NaN from epoch 4 on, patience=2, max_nan_epochs=10: failed: Training stopped after 10 consecutive NaN values of the held-out MI (epochs 4 to 13), the limit of Training(max_nan_epochs=10). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels without variance.
      warns: NaN MI detected at epoch 4 (consecutive NaN streak: 1 of Training(max_nan_epochs=10)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The network failed to train. Training stopped after 10 consecutive NaN values of the held-out MI (epochs 4 to 13), the limit of Training(max_nan_epochs=10). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels
      warns: 'NaN MI detected at epoch 4 (consecutive NaN streak: 1 of Training(max_nan_epochs=10))' was raised 9 times in this call and shown once.
  NaN from epoch 4 on, max_nan_epochs=10, max_epochs=8: epochs 8, best_epoch 3, estimate 0.000651470281468319
      warns: NaN MI detected at epoch 4 (consecutive NaN streak: 1 of Training(max_nan_epochs=10)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: 'NaN MI detected at epoch 4 (consecutive NaN streak: 1 of Training(max_nan_epochs=10))' was raised 4 times in this call and shown once.
  NaN from epoch 0 on: failed: Training stopped after 3 consecutive NaN values of the held-out MI (epochs 0 to 2), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels without variance.
      warns: NaN MI detected at epoch 0 (consecutive NaN streak: 1 of Training(max_nan_epochs=3)). This epoch will be skipped for early stopping. If this persists, check your data and hyperparameters.
      warns: The network failed to train. Training stopped after 3 consecutive NaN values of the held-out MI (epochs 0 to 2), the limit of Training(max_nan_epochs=3). Check Training(learning_rate=...), Training(batch_size=...) and the data for numerical instability, for example exploding gradients or channels wi
      warns: 'NaN MI detected at epoch 0 (consecutive NaN streak: 1 of Training(max_nan_epochs=3))' was raised 2 times in this call and shown once.
PART 2. The two messages that name an epoch (R125)
  a top that comes and goes early, epoch_selection_method='plateau_start': best_epoch 2, peak_epoch 2, curve_diagnosis too_fast
      warns: The held-out MI reached its top at epoch 2 and fell clearly soon after, by more than Evaluation(too_fast_fall_noise=3) noise units within Evaluation(too_fast_fall_epochs=8) epochs. A top this early lies within the 6 epochs over which the curve is smoothed, so the start of the curve determined it. Lo
  a top that comes and goes early, epoch_selection_method='peak': best_epoch 2, peak_epoch 2, curve_diagnosis too_fast
      warns: The held-out MI reached its top at epoch 2 and fell clearly soon after, by more than Evaluation(too_fast_fall_noise=3) noise units within Evaluation(too_fast_fall_epochs=8) epochs. A top this early lies within the 6 epochs over which the curve is smoothed, so the start of the curve determined it. Lo
  a noisy early top, epoch_selection_method='plateau_start': best_epoch 2, peak_epoch 3, curve_diagnosis too_fast
      warns: The held-out MI reached its top at epoch 2 and fell clearly soon after, by more than Evaluation(too_fast_fall_noise=3) noise units within Evaluation(too_fast_fall_epochs=8) epochs. A top this early lies within the 6 epochs over which the curve is smoothed, so the start of the curve determined it. Lo
  a noisy early top, epoch_selection_method='peak': best_epoch 3, peak_epoch 3, curve_diagnosis too_fast
      warns: The held-out MI reached its top at epoch 2 and fell clearly soon after, by more than Evaluation(too_fast_fall_noise=3) noise units within Evaluation(too_fast_fall_epochs=8) epochs. A top this early lies within the 6 epochs over which the curve is smoothed, so the start of the curve determined it. Lo
  a curve below zero, epoch_selection_method='plateau_start': best_epoch 5, peak_epoch 5, curve_diagnosis not_resolved
      warns: Every held-out MI of the training history is at most 0 (the largest is -0.0029 bits at epoch 17). The network learned no representation that generalises. This usually means too few epochs, too high a learning rate or degenerate data. The training MI is reported as 0 bits. The raw training MI was 0.0
  a curve below zero, epoch_selection_method='peak': best_epoch 5, peak_epoch 5, curve_diagnosis not_resolved
      warns: Every held-out MI of the training history is at most 0 (the largest is -0.0029 bits at epoch 17). The network learned no representation that generalises. This usually means too few epochs, too high a learning rate or degenerate data. The training MI is reported as 0 bits. The raw training MI was 0.0
PART 3. Mixed precision, tracked embeddings and whitening (R90, R91, R93)
  use_mixed_precision=True: estimate 0.000651470281468319
      warns: Training(use_mixed_precision=True) has no effect here. Mixed precision runs on a GPU of CUDA only, and this training runs on the device 'cpu'.
  use_mixed_precision='auto': estimate 0.000651470281468319
  use_mixed_precision=False: estimate 0.000651470281468319
  use_mixed_precision=True, a grid of two sizes: estimate 0.0005028772711228525
      warns: Training(use_mixed_precision=True) has no effect here. Mixed precision runs on a GPU of CUDA only, and this training runs on the device 'cpu'.
      warns: 'Training(use_mixed_precision=True) has no effect here' was raised 2 times in this call and shown once.
  track_embeddings='full': estimate 0.000651470281468319
      warns: Output(track_embeddings='full') stores the embeddings of all 300 rows at every epoch. The embeddings of X and of Y take 300 × (embedding_dim + embedding_dim_y) × max_epochs × 4 bytes. A whole number, as in Output(track_embeddings=512), tracks the first rows only.
  embedding_whitening_method=None: estimate 0.000651470281468319, participation_ratio_eig 2.018751777968184
  embedding_whitening_method='std': estimate 0.000651470281468319, participation_ratio_eig 2.018751777968184
  embedding_whitening_method='zca': estimate 0.000651470281468319, participation_ratio_eig 2.8000464070925
  embedding_whitening_method='none': estimate 0.000651470281468319, participation_ratio_eig 1.3533436221685602
PART 4. The augmentations of a conditional MI (R98)
  conditional_mi, intensity_scale: estimate 0.03515600555877189, mi_xw_y 0.0351642607260133, mi_w_y 8.255167241414813e-06
  conditional_mi, custom: estimate 0.028383328767794484, mi_xw_y 0.028383328767794484, mi_w_y 0.0
  conditional_mi, intensity_scale and gaussian_noise: estimate 0.03493036432083988, mi_xw_y 0.03493036432083988, mi_w_y 0.0
  conditional_mi, intensity_scale and channel_dropout: estimate 0.035666450066532705, mi_xw_y 0.035666450066532705, mi_w_y 0.0
  conditional_mi, gaussian_noise, channel_dropout and custom: estimate 0.02764586716089476, mi_xw_y 0.02764586716089476, mi_w_y 0.0
  conditional_mi, intensity_scale and custom: estimate 0.028540176945381367, mi_xw_y 0.028540176945381367, mi_w_y 0.0
  conditional_mi, all four: estimate 0.027375510433738426, mi_xw_y 0.027375510433738426, mi_w_y 0.0
  mi, intensity_scale and custom: estimate 0.09808376957887012
  mi, all four: estimate 0.08859651862667414
PART 5. Calls that must not change (R94 to R97)
  scheduler='cosine': estimate 0.0003694187340533129
  scheduler='step': estimate 0.0001891809159490895
  scheduler='plateau': estimate 0.000651470281468319
  scheduler='cosine_warmup': estimate 0.00029993774310473824
  split_method='blocked', every row in blocks of 16: estimate 0.0005761050775186194
      logs: The held-out MI is evaluated on all 30 rows in 2 blocks of at most 15 rows at every epoch, averaged. A single evaluation is limited to Evaluation(max_eval_rows=16). Each block uses its own rows as negatives, so the InfoNCE ceiling is log(15) and the precision is that of all 30 rows. Every epoch cost
      logs: The training MI is evaluated on all 243 rows in 16 blocks of at most 16 rows, averaged. A single evaluation is limited to Evaluation(max_eval_rows=16). Each block uses its own rows as negatives, so the InfoNCE ceiling is log(16) and the precision is that of all 243 rows. Raise Evaluation(max_eval_ro
  split_method='random', every row in blocks of 16: estimate 0.0010069138327070764
      logs: The held-out MI is evaluated on all 30 rows in 2 blocks of at most 15 rows at every epoch, averaged. A single evaluation is limited to Evaluation(max_eval_rows=16). Each block uses its own rows as negatives, so the InfoNCE ceiling is log(15) and the precision is that of all 30 rows. Every epoch cost
      logs: The training MI is evaluated on all 270 rows in 17 blocks of at most 16 rows, averaged. A single evaluation is limited to Evaluation(max_eval_rows=16). Each block uses its own rows as negatives, so the InfoNCE ceiling is log(16) and the precision is that of all 270 rows. Raise Evaluation(max_eval_ro
  rotated embeddings, 'std': estimate 0.000651470281468319
  rotated embeddings, 'zca': estimate 0.000651470281468319
  rotated embeddings, 'none': estimate 0.000651470281468319
  split_gap_fraction=0.5, n_test_blocks=3: estimate 0.0005978116943991228
"""
import logging
import sys
import warnings

sys.path.insert(0, '.')

import numpy as np
import torch

import neural_mi as nmi
from neural_mi.messages import logger
from neural_mi.training.trainer import Trainer

torch.set_num_threads(2)

X = np.random.default_rng(0).standard_normal((300, 2))
Y = X + np.random.default_rng(1).standard_normal((300, 2))
W = np.random.default_rng(2).standard_normal((300, 2))
CLOSE = X + 0.3 * np.random.default_rng(3).standard_normal((300, 2))
E = np.arange(30)
REAL_EVALUATE = Trainer.evaluate


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def said(call, keep):
    """The outcome of ``call``, its warnings that contain one of ``keep`` and its log lines that do."""
    handler = _Lines()
    level, handlers = logger.level, list(logger.handlers)
    logger.handlers = [handler]
    logger.setLevel(logging.DEBUG)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                out = call()
            except Exception as error:
                out = f"{type(error).__name__}: {error}"
    finally:
        logger.handlers = handlers
        logger.setLevel(level)
    lines = []
    for kind, texts in (('warns', [str(w.message) for w in caught]), ('logs', handler.lines)):
        for text in texts:
            if any(part in text for part in keep):
                line = f"      {kind}: {text[:300]}"
                if line not in lines:
                    lines.append(line)
    return out, lines


def held_out(values):
    """Replace the held-out value of epoch k by ``values(k, real value)``. The evaluation of the chosen network
    after the training keeps its value."""
    count = [0]

    def evaluate(self, x, y, max_rows):
        real = REAL_EVALUATE(self, x, y, max_rows)
        if sys._getframe(1).f_code.co_name != 'train':
            return real
        k = count[0]
        count[0] += 1
        return values(k, real)
    Trainer.evaluate = evaluate


def run(label, keep=(), patch=None, epochs=4, training=None, show=('estimate',), function=None, signals=(X, Y), **kw):
    if patch is not None:
        held_out(patch)
    settings = dict(max_epochs=epochs, **(training or {}))
    kw.setdefault('model', nmi.Model(hidden_dim=16, embedding_dim=4))
    try:
        out, lines = said(lambda: (function or nmi.mi)(*signals, training=nmi.Training(**settings), seed=0,
                                                       n_workers=1, device='cpu', show_progress=False, **kw), keep)
    finally:
        Trainer.evaluate = REAL_EVALUATE
    if isinstance(out, str):
        text = out
    else:
        row = out.repeats.iloc[0]
        if isinstance(row.get('training_error'), str):
            show, text_error = (), f"failed: {row['training_error']}"
        else:
            text_error = ''
        parts = []
        for name in show:
            if name == 'epochs_run':
                parts.append(f"epochs {len(row['test_mi_history'])}")
            elif name == 'estimate':
                parts.append(f"estimate {float(row['estimate'])!r}")
            else:
                parts.append(f"{name} {row[name]}")
        text = ', '.join(parts) or text_error
    print(f"  {label}: {text[:300]}")
    for line in lines:
        print(line)


def nan_at(*epochs):
    return lambda k, real: float('nan') if k in epochs else real


print("PART 1. An epoch whose held-out value is NaN (R89, R92)")
EPOCH_WORDS = ('NaN', 'Early stopping', 'Training stopped')
shown = ('epochs_run', 'best_epoch', 'estimate')
for label, epochs, patience, patch, extra in (
        ('no NaN, patience=2', 30, 2, None, {}),
        ('no NaN, patience=30', 12, 30, None, {}),
        ('NaN at epoch 0, patience=2', 30, 2, nan_at(0), {}),
        ('NaN at epoch 2, patience=2', 30, 2, nan_at(2), {}),
        ('NaN at epoch 2, patience=1', 30, 1, nan_at(2), {}),
        ('NaN at epochs 2 and 3, patience=2', 30, 2, nan_at(2, 3), {}),
        ('NaN at epochs 1, 3, 5, 7, patience=2', 30, 2, nan_at(1, 3, 5, 7), {}),
        ('NaN from epoch 4 on, patience=30', 30, 30, nan_at(*range(4, 99)), {}),
        ('NaN from epoch 4 on, patience=1', 30, 1, nan_at(*range(4, 99)), {}),
        ('NaN from epoch 4 on, patience=2, max_nan_epochs=10', 30, 2, nan_at(*range(4, 99)), {'max_nan_epochs': 10}),
        ('NaN from epoch 4 on, max_nan_epochs=10, max_epochs=8', 8, 30, nan_at(*range(4, 99)), {'max_nan_epochs': 10}),
        ('NaN from epoch 0 on', 30, 30, nan_at(*range(99)), {}),
):
    run(label, EPOCH_WORDS, patch, epochs, {'patience': patience, **extra}, show=shown)

print("PART 2. The two messages that name an epoch (R125)")
fast = np.where(E <= 2, 1 - 0.3 * (2 - E), 1 - 0.15 * np.abs(E - 2) ** 1.5)
# The same kind of top with noise on it. Its smoothed maximum lies one epoch after the earliest epoch at its top.
noisy = np.where(E <= 4, 1 - 0.02 * (4 - E), 1 - 0.08 * (E - 4))
noisy[0] = 0.7
noisy = noisy + np.random.default_rng(0).normal(0, 0.03, 30)
negative = -0.01 - 0.001 * np.abs(E - 5) + np.where(E == 17, 0.02, 0.0)
for name, curve in (('a top that comes and goes early', fast), ('a noisy early top', noisy),
                    ('a curve below zero', negative)):
    for rule in ('plateau_start', 'peak'):
        run(f"{name}, epoch_selection_method='{rule}'", ('reached its top', 'Every held-out MI'),
            lambda k, real, c=curve: float(c[min(k, len(c) - 1)]), 30, {'patience': 30},
            show=('best_epoch', 'peak_epoch', 'curve_diagnosis'),
            evaluation=nmi.Evaluation(epoch_selection_method=rule))

print("PART 3. Mixed precision, tracked embeddings and whitening (R90, R91, R93)")
for value in (True, 'auto', False):
    run(f"use_mixed_precision={value!r}", ('mixed_precision',), training={'use_mixed_precision': value})
run("use_mixed_precision=True, a grid of two sizes", ('mixed_precision',), training={'use_mixed_precision': True},
    sweep_grid={'hidden_dim': [8, 16]})
run("track_embeddings='full'", ('track_embeddings',), output=nmi.Output(track_embeddings='full'))
for method in (None, 'std', 'zca', 'none'):
    run(f"embedding_whitening_method={method!r}", show=('estimate', 'participation_ratio_eig'),
        output=nmi.Output(embedding_whitening_method=method))


def plus_one(rows):
    return rows + 1.0


print("PART 4. The augmentations of a conditional MI (R98)")
scale, noise, drop = {'intensity_scale': True}, {'gaussian_noise': True}, {'channel_dropout': True}
for label, augmentations in (
        ('intensity_scale', scale), ('custom', {'custom': plus_one}),
        ('intensity_scale and gaussian_noise', {**scale, **noise}),
        ('intensity_scale and channel_dropout', {**scale, **drop}),
        ('gaussian_noise, channel_dropout and custom', {**noise, **drop, 'custom': plus_one}),
        ('intensity_scale and custom', {**scale, 'custom': plus_one}),
        ('all four', {**scale, **noise, **drop, 'custom': plus_one})):
    run(f"conditional_mi, {label}", show=('estimate', 'mi_xw_y', 'mi_w_y'),
        function=lambda x, y, **kw: nmi.conditional_mi(x, y, given=W, **kw), signals=(X, CLOSE), epochs=10,
        training={'augmentation_params': augmentations, 'learning_rate': 3e-3})
for label, augmentations in (('intensity_scale and custom', {**scale, 'custom': plus_one}),
                             ('all four', {**scale, **noise, **drop, 'custom': plus_one})):
    run(f"mi, {label}", signals=(X, CLOSE), epochs=10,
        training={'augmentation_params': augmentations, 'learning_rate': 3e-3})

print("PART 5. Calls that must not change (R94 to R97)")
for name in ('cosine', 'step', 'plateau', 'cosine_warmup'):
    run(f"scheduler='{name}'", training={'scheduler': name})
for method in ('blocked', 'random'):
    run(f"split_method='{method}', every row in blocks of 16", ('blocks of at most',),
        split=nmi.Split(split_method=method),
        evaluation=nmi.Evaluation(max_eval_rows=16, test_eval_rows='full', train_eval_rows='full'))
for method in ('std', 'zca', 'none'):
    run(f"rotated embeddings, '{method}'", output=nmi.Output(
        track_embeddings=True, return_embeddings=True, return_rotated_embeddings=True,
        embedding_whitening_method=method))
run("split_gap_fraction=0.5, n_test_blocks=3", split=nmi.Split(split_gap_fraction=0.5, n_test_blocks=3))
