# The names of the settings

**Status on 3 Dec 2026.** This file contains suggestions of the author for point 13 of
`README.md`. The owner asked for them and has not answered them. No name has changed in the
package or in `call_forms.py`.

**The result.** A user of the library can write 195 settings. Two readers who had never seen the
library guessed what each setting does from its name. Both read 131 names right, and both read 21
names wrong. The author suggests a new name for 76 settings. For 55 of them a reader misread the
name of today. The other 21 were read right and change for a rule that the other names follow.
118 names stay. In a second reading, with the new names, both readers read 177 of 195 names right
and 3 names wrong.

## How the names were read

1. **The list.** Every setting of `reference/PARAMETERS.md` and every argument of the functions of
   `call_forms.py`. These are 195 names in 15 groups.
2. **The readers.** Two language models of the sonnet class, without tools and without any file.
   The first was told that it is an experimental neuroscientist who analyses spike trains and LFP
   and knows mutual information from papers. The second was told that it is a machine-learning
   engineer who knows contrastive learning and has little background in neuroscience. Each reader
   saw the names of a group under one line that says where the group is written. For each name it
   wrote what it believes the setting does, in at most 15 words, and how sure it is.
3. **The verdict.** The author compared each guess with the documented meaning. R is right. P is
   partly right, the gist with an important part missing. W is wrong. In the tables the first
   letter is the neuroscientist and the second letter is the engineer, and the arrow goes from
   the first reading to the second.
4. **The second reading.** Two new readers of the same two kinds read the list with the names
   that the author suggested after the first reading. That list left 109 names as they were. For
   those names the author compared the two readings by the words that they share and read the 22
   pairs that differ most. Each of the 22 pairs states one meaning in other words. A change of a
   verdict between the readings therefore comes from the name.

The test has limits. The readers are language models and no users of the library. The author
judged the guesses. A name that both readers read wrong is a strong sign that it misleads. A name
that both read right can still mislead a person.

`names_readings.jsonl` contains one line for each setting: the name of today, the name shown in
the second reading, the suggested name, both verdicts and the four guesses.

## The rules behind the suggestions

1. **A setting that only decides when the library speaks says so.** Its name starts with `warn_`
   and ends with `_above` or `_below`. A change of such a setting changes no number of a result.
   24 settings get such a name. The readers took many of the thresholds of today for limits that
   reject a fit or remove data.
2. **A threshold of a diagnosis of the training curve carries the name of that diagnosis.** The
   last word is the unit: `_noise` for noise units, `_se` for standard errors and `_epochs` for
   epochs. Ten settings get such a name.
3. **One word for one idea.** A share between 0 and 1 is a `_fraction`, where the library writes
   `_share`, `_ratio` and `_fraction` today. A count starts with `n_`. The network that embeds a
   signal is the `encoder`. A record at every epoch starts with `track_`.
4. **Two things in one call do not share a name.** Today `bidirectional`, `lag` and `split` each
   name two things.
5. **A plain word replaces a symbol that a reader misread**, as for `gamma` and `beta`.
6. **A name that reads right stays where a new name reads no better.** The second reading showed
   nine names that the author had changed for a rule and that the readers read no better, or
   with less confidence. Those nine keep the name of today.

`stride` of a function and `step_size` of a processor stay two words. A call can have both. A
quantity that is defined by time offsets takes a processor whose rows are one step wide, and
`stride` counts those rows.

## What the two readings showed

| | First reading, the names of today | Second reading, the names shown |
|--|--|--|
| read right by both readers | 131 of 195 | 177 of 195 |
| read wrong by both readers | 21 | 3 |
| in between | 43 | 15 |

Of the 21 names that both readers read wrong, 13 are read right by both under the new name, 5 are
read partly and 3 are still read wrong. The second list contained one name less and one name
more than the first. `params` of `nmi.Estimator` goes, and `step_fraction` is new. The suggestions
of this file differ from the second list in ten names. Nine go back to the name of today by rule
6, and `threshold_fraction` replaces a name that read worse.

## The names, group by group

### Arguments of a quantity function

17 settings. 2 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `half_width` | `x_half_window` | It did not say whose window it is. It is the window of X. It reaches this many steps to each side of the present. | PP → RR |
| `bidirectional` | `both_directions` | `nmi.Model` has a `bidirectional` for another thing, a GRU or an LSTM that reads a sequence both ways. | RR → RR |

Kept, read right by both readers: `given`, `history_window`, `future_window`, `window_size`, `stride`, `lag`, `pairwise`, `sweep_grid`, `rigorous`, `permutation`, `n_workers`, `seed`, `device`, `verbose`, `show_progress`.

### `nmi.Permutation`

4 settings. 2 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `min_shift` | `min_shift_fraction` | It is a fraction of the length of the recording. The readers could not tell the unit. | PP → RR |
| `min_permutations` | `warn_permutations_below` | It only sets when the call warns. The readers took it for a number that the test requires. | PP → RR |

Kept, read right by both readers: `n_permutations`, `shuffle`.

### `nmi.Rigorous`

8 settings. 5 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `gamma_range` | `n_chunks` | Both readers took γ for a fraction of the data. It is the number of chunks that the data are cut into. | WW → RR |
| `min_gamma_points` | `min_fit_points` | It follows `n_chunks`. It is the fewest points that the fit may use. | PP → RR |
| `residual_threshold` | `warn_residual_above` | It only sets a warning. The readers believed that the fit is rejected above it. | PP → RR |
| `leverage_threshold` | `warn_leverage_above` | It only sets a warning. The readers believed that points are removed above it. | PP → RR |
| `left_out_share` | `max_failed_fraction` | Both readers took it for the share of the data that a subsample leaves out. It is the share of failed runs at which one number of chunks is left out of the fit. | WW → RP |

Kept, read right by both readers: `curvature_t_threshold`, `confidence_level`, `temporal_chunking`.

### Arguments of `nmi.dimensionality`

18 settings. 12 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `saturation_ratio` | `plateau_fraction` | It is a fraction of the plateau. `Training` uses the word saturation for another thing. | RP → RR |
| `split_method` | `channel_split` | `split=nmi.Split(...)` in the same call divides the rows into training rows and held-out rows. This setting divides the channels. | RR → RR |
| `n_splits` | `n_channel_splits` | As `channel_split`. | RR → RR |
| `lag` | `temporal_lag` | It is read only with the temporal split. `lag` of `nmi.mi` is the delay between two signals and may be a list. | WW → RR |
| `channel_indices_x` | `first_side_channels` | Both readers were sure that it selects the channels of X that the call uses. It names the channels of the first of the two sides. | WW → RR |
| `ceiling_mi_fraction` | `warn_ceiling_fraction_above` | It only sets when the call warns. `Training` has the same threshold, and the two now have one name. | WW → RR |
| `grid_small` | `small_grid_max` | The default grid has three sizes: every value up to 10, every value up to 20, or 10 values on a log scale. The old name read as a count of small dimensions. | WW → PP |
| `grid_medium` | `medium_grid_max` | As `small_grid_max`. | WW → PP |
| `grid_points` | `large_grid_points` | As `small_grid_max`. The readers took the old name for the size of every grid. | PP → RR |
| `reference_fill` | `refit_fill_fraction` | Both names were read wrong. See the names that stay unclear. | WW → WW |
| `restart_spread` | `warn_restart_spread_above` | It only sets when the call warns. | PP → RR |
| `held_out_gap` | `warn_held_out_shortfall_above` | Both readers took the gap for a stretch of time between training rows and test rows. `Split(gap_fraction=...)` is that stretch. | WW → RR |

Kept, although not read right by both readers:

- `reference_dim` (RP → RP). One reader read it as the reference of a comparison. No shorter name says that it is the size of the first, large fit.
- `grid_reach` (PP → PP). See the names that stay unclear.
- `refit_reach` (WW → WW). See the names that stay unclear.

Kept, read right by both readers: `embedding_dims`, `n_restarts`, `confirm_steps`.

### Arguments of `nmi.precision`

5 settings. 3 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `tau_grid` | `corruption_levels` | τ is a symbol. `corruption_method` already has the word. | RR → RR |
| `corrupt_target` | `corrupt` | One reader took the word target for the signal y. The value is `'x'`, `'y'` or `'both'`. | RW → RR |
| `threshold_ratio` | `threshold_fraction` | One word for a share. `baseline_fraction` was shown to the readers and read worse than the name of today. | RR → not shown |

Kept, read right by both readers: `corruption_method`, `n_noise_samples`.

### `nmi.Processing`

9 settings. None changes.

Kept, read right by both readers: `x`, `x_params`, `y`, `y_params`, `w`, `w_params`, `x_time`, `y_time`, `w_time`.

### Settings of a continuous stream

8 settings. 3 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `period_tolerance` | `warn_period_deviation_above` | It only sets when the call warns. The median interval sets the period either way. | PP → RR |
| `padded_share` | `warn_padded_fraction_above` | It only sets when the call warns. The readers took it for a limit that removes windows. | PP → RR |
| `bridged_share` | `warn_bridged_fraction_above` | As `warn_padded_fraction_above`. | PP → RR |
| new | `step_fraction` | A step as a fraction of a window. Today `step_size` has this reading for a value below 1 (see below). | RR |

Kept, although not read right by both readers:

- `step_size` (PP → RR). The name is right. The setting has two readings (see below).

Kept, read right by both readers: `window_size`, `min_coverage_fraction`, `sample_rate`, `gap_multiple`.

### Settings of a spike stream

8 settings. 2 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `normalize_bins` | `counts_as_rates` | The readers could not tell what the bins are normalised by. | PP → RR |
| `no_spike_value` | `padding_value` | Both readers took it for the value of a bin without spikes. It fills the empty slots of a window of spike times. | PP → RR |

Kept, read right by both readers: `bin_size`, `max_spikes_per_window`, `n_seconds`, `drop_empty_windows`, `exclude_bursty_neurons`, `burst_threshold_multiplier`.

### Settings of a categorical stream

2 settings. 1 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `max_encoding_width` | `warn_encoding_width_above` | It only sets when the call warns. | PP → RR |

Kept, read right by both readers: `encoding`.

### `nmi.Preprocessing`

10 settings. 8 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `scale_band` | `warn_scale_factor_above` | It only sets when the data check warns. The word band did not say so. | PP → PP |
| `predicted_share` | `warn_predictable_fraction_above` | It only sets when the data check writes a note. | PP → RR |
| `check_rows` | `check_batch_rows` | Both readers took it for the number of rows that the check reads. It is the number of rows that the check reads at a time. | WW → RR |
| `sample_rows` | `check_first_rows` | The check reads the first rows. It draws no sample. | RR → RR |
| `spread_band` | `warn_scale_spread_above` | As `warn_scale_factor_above`. | PP → RR |
| `offset_band` | `warn_offset_above` | As `warn_scale_factor_above`. | PP → RR |
| `tail_band` | `warn_heavy_tail_above` | As `warn_scale_factor_above`. | PP → RR |
| `tie_share` | `warn_tied_fraction_above` | It only sets when the data check warns. | RR → RR |

Shown under another name in the second reading and kept as they are:

- `channel` (The readers read `channel_transform` as they read `channel`.)
- `time` (The readers read `time_transform` as they read `time`.)

### `nmi.Model`

39 settings. 10 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `embedding_model` | `encoder` | The pages call it the encoder, and so does `shared_encoder`. Today three words name one thing: `embedding_model`, `custom_embedding_cls` and `shared_encoder`. | RR → RR |
| `embedding_model_y` | `encoder_y` | As `encoder`. | RR → RR |
| `critic_type` | `critic` | Its neighbour is `custom_critic`. | RR → RR |
| `nhead` | `n_heads` | Every other count starts with `n_`. | RR → RR |
| `large_first_layer` | `warn_first_layer_parameters_above` | Both readers took it for a switch that makes the first layer wider. It is a number of parameters above which the call writes a note. | WW → RR |
| `max_n_batches` | `max_rows_at_once` | It is a number of rows. Both readers took it for a number of batches. | WW → RR |
| `custom_embedding_cls` | `custom_encoder` | As `encoder`. | RR → RR |
| `custom_embedding_cls_y` | `custom_encoder_y` | As `encoder`. | RR → RR |
| `pytorch_predefined` | `backbone` | It is the name of a torchvision network, such as `'resnet18'`. | WW → RR |
| `beta` | `mi_weight` | Both readers took it for the weight of the KL term, as in a β-VAE. It is the weight of the MI term, as β is in DVSIB. | WW → RR |

Shown under another name in the second reading and kept as they are:

- `use_spectral_norm` (The readers were as sure of `use_spectral_norm`.)
- `use_variational` (The readers were less sure of `variational` than of `use_variational`.)
- `use_decoder` (The readers were less sure of `decoder`. `use_decoder` reads as a switch.)
- `decoder_lambda` (The readers were less sure of `decoder_weight`. It can also mean the weights of the decoder.)
- `decoder_lambda_x` (As `decoder_lambda`.)
- `decoder_lambda_y` (As `decoder_lambda`.)

Kept, read right by both readers: `embedding_dim`, `hidden_dim`, `n_layers`, `embedding_dim_y`, `hidden_dim_y`, `n_layers_y`, `hidden_dim_head`, `n_layers_head`, `kernel_size`, `cnn_pooling`, `bidirectional`, `dropout`, `norm_layer`, `input_scaling`, `zero_start`, `linear_path`, `activation`, `bias`, `shared_encoder`, `custom_critic`, `pretrained`, `decoder_output_activation_x`, `decoder_output_activation_y`.

### `nmi.Training`

44 settings. 23 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `level_noise` | `top_within_noise` | It defines the top of the curve, the values within this many noise units of the maximum. | PP → RP |
| `start_noise` | `plateau_start_within_noise` | It belongs to `epoch_rule='plateau_start'`. Both readers took it for the noise at the start of training. | WW → RR |
| `resolved_noise` | `resolved_above_noise` | It belongs to the diagnosis `'not resolved'`. Both readers read the direction the wrong way round. | WW → RR |
| `clear_se` | `above_zero_se` | A value counts as above zero when it exceeds this many of its standard errors. | PP → RR |
| `top_se` | `band_within_se` | It defines the band, the epochs within this many standard errors of the maximum. | PP → RR |
| `band_share` | `flat_top_spread_above` | It belongs to the diagnosis `'flat top'`. See the names that stay unclear. | WW → WP |
| `fast_epochs` | `too_fast_epochs` | It belongs to the diagnosis `'too fast'`. See the names that stay unclear. | WW → PP |
| `fall_noise` | `too_fast_fall_noise` | As `too_fast_epochs`. | PP → RR |
| `rising_epochs` | `still_rising_epochs` | It belongs to the diagnosis `'still rising'`. | PP → RR |
| `rising_noise` | `still_rising_noise` | As `still_rising_epochs`. | PP → RR |
| `ceiling_fraction` | `warn_ceiling_fraction_above` | It only sets when the call warns. | RR → RR |
| `saturation_fraction` | `saturated_above_ceiling_fraction` | It defines a saturated epoch for `warn_saturated_epochs_above`. | PP → RR |
| `gap_share` | `warn_held_out_shortfall_above` | The same check as in `nmi.dimensionality`, under the same name. The two definitions must then agree (see below). | PP → RR |
| `saturated_epoch_fraction` | `warn_saturated_epochs_above` | It only sets when the call warns. | RR → RR |
| `amplification_threshold` | `warn_amplification_above` | It only sets when the call warns. See the names that stay unclear. | WW → WW |
| `small_sample` | `warn_rows_below` | It only sets when the call warns. | RR → RR |
| `gradient_clip_val` | `max_gradient_norm` | The value is a norm, and `val` also abbreviates validation. | RR → RR |
| `use_amp` | `mixed_precision` | AMP is an abbreviation. | RR → RR |
| `train_subset_size` | `train_eval_samples` | One family with `max_eval_samples`. One reader took the name of today for a subsample of the training data. | RP → RR |
| `test_subset_size` | `test_eval_samples` | As `train_eval_samples`. | RP → RR |
| `eval_train` | `track_train_mi` | `track_` is the word of `Output` for a record at every epoch. | RR → RR |
| `shift_windows` | `random_window_offset` | Both readers took it for a way to build shuffled pairs. It moves the start of the training windows by a random offset at every epoch. | WW → RR |
| `min_reliable_samples` | `warn_chunk_rows_below` | It belongs to the correction and is a setting of `Training` today. It only sets when the call warns. It moves to `nmi.Rigorous`. | PP → RR |

Kept, although not read right by both readers:

- `peak_fraction` (PP → PP). Both readers read the fraction of the peak and missed that the epoch is reported only when it is earlier.

Kept, read right by both readers: `n_epochs`, `learning_rate`, `batch_size`, `patience`, `min_improvement`, `median_window`, `smoothing_sigma`, `epoch_rule`, `nan_streak`, `optimizer`, `optimizer_params`, `scheduler`, `scheduler_params`, `lr_head_multiplier`, `max_eval_samples`, `augmentation_params`, `augmentation_params_x`, `augmentation_params_y`, `save_best_model_path`, `dataset_device`.

### `nmi.Split`

6 settings. 1 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `mode` | `method` | `mode` leaves the library, and `corruption_method` has the same word. | RR → RR |

Kept, although not read right by both readers:

- `gap_fraction` (PP → PP). Both readers missed that it is a fraction of one test block.

Kept, read right by both readers: `train_fraction`, `n_test_blocks`, `train_indices`, `test_indices`.

### `nmi.Estimator`

7 settings. 2 change. `params` becomes keywords.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `params` | keywords | The options of an estimator become keywords, as in `nmi.Estimator('ksg', k=4)`. | RR |
| `exclude` | `exclusion_window` | It is a number of time steps. | RP → RR |
| `max_tied_share` | `warn_tied_fraction_above` | The same threshold as in the data check, under the same name. | RR → RR |

Kept, read right by both readers: `name`, `clip`, `k`, `gaussianize`.

### `nmi.Output`

10 settings. 2 change.

| Today | Suggested | Why | Reading |
|--|--|----|--|
| `track_spectral_history` | `track_embedding_spectrum` | One reader took it for the spectrum of the weights. | RW → RR |
| `rotated_embeddings_per_epoch` | `rotate_each_epoch` | Both readers took it for a switch that stores embeddings at every epoch. It changes the rotation that is applied. | PP → RR |

Shown under another name in the second reading and kept as they are:

- `whitening` (The readers read `embedding_whitening` as they read `whitening`.)

Kept, read right by both readers: `units`, `return_embeddings`, `track_embeddings`, `return_rotated_embeddings`, `return_rotation_matrices`, `channel_names_x`, `channel_names_y`.

## Names that stay unclear

After the second reading, 17 names are not read right by both readers: 9 suggested names and 8
names that stay as they are. For most of them no short name carries the part that the readers
missed.

- **The default grid of `nmi.dimensionality`**, five names. `grid_reach`, `small_grid_max`,
  `medium_grid_max`, `refit_fill_fraction` and `refit_reach` are five of the seven numbers of one
  rule. The call first fits a large reference network and takes its participation ratio. The
  grid reaches `grid_reach` times that ratio. It contains every value up to 10 or up to 20 when
  the reach is at most 10 or 20, and 10 values on a log scale above that. The reference is fitted
  again when the reach comes close to its own size. A user who changes one of these numbers has
  to read the rule first, whatever the names are. One test of the library sets one of them.
- **`flat_top_spread_above`** (W, P). The diagnosis `'flat top'` is given when the estimate
  differs between the two ends of the band. A reader expects a flat top to mean a small
  difference. A second suggestion that no reader saw is `flat_top_estimate_change_above`.
- **`too_fast_epochs`** (P, P). Both readers took it for the epoch before which a peak counts as
  early. It is the number of epochs after the top within which the curve must fall. A second
  suggestion that no reader saw is `too_fast_fall_epochs`, the partner of `too_fast_fall_noise`.
- **`warn_amplification_above`** (W, W). The readers did not see that it concerns the error of a
  quantity that is combined from several terms. A second suggestion that no reader saw is
  `warn_error_amplification_above`.
- **`max_failed_fraction`** (R, P). One reader believed that the call stops above it.
- **`top_within_noise`** (R, P) and **`warn_scale_factor_above`** (P, P). The readers read the
  kind of the setting and missed what is measured.
- **`reference_dim`**, **`peak_fraction`**, **`gap_fraction`**, **`channel`**, **`time`** and
  **`whitening`** keep the name of today. The readers read the gist of each one, and the part
  that they missed is a detail of the documentation.

## Suggestions that are more than a name

The reading test found seven places where a new name alone does not help. Each one is a small
change of what the user writes. The owner has not seen them.

1. **`step_size` has two readings.** A value below 1 is a fraction of the window, and a value of
   1 or more is a distance in the unit of the window (`resolve_step_size` in
   `neural_mi/data/shift_windowing.py`). With a window in seconds, no step below one second can
   be written. `window_size=0.5` with `step_size=0.1` gives a step of 0.05 s. The tests, the
   tutorials and the pages write a value below 1 in 22 of 90 places. The suggestion is that
   `step_size` is always a distance in the unit of `window_size`, that the new `step_fraction`
   is the fraction, and that a stream with both is refused. Both readers read both names right.
2. **The options of an estimator are keywords.** `nmi.Estimator('ksg', k=4)` replaces
   `nmi.Estimator(name='ksg', params={'k': 4})`. Every other group writes its settings as
   keywords. An option that the estimator does not have stops the call with the list of its
   options, as `call_forms.py` shows.
3. **`min_reliable_samples` moves from `nmi.Training` to `nmi.Rigorous`**, where the ladder that
   reads it is set.
4. **One definition for the shortfall of the held-out value.** `Training(gap_share=0.5)` warns
   when the held-out value is below this share of the estimate. `held_out_gap=0.1` of
   `nmi.dimensionality` warns when the held-out value falls short of the training value by more
   than this share. One name needs one definition. With the second definition the default of
   `Training` stays 0.5, and any other value v becomes 1 - v.
5. **Two thresholds with one meaning.** `ceiling_mi_fraction` of `nmi.dimensionality` and
   `ceiling_fraction` of `nmi.Training` are both 0.85, and both warn near the ceiling of the
   estimator. `nmi.dimensionality` could read the threshold of `Training`.
6. **`channel_indices_x` could go.** `channel_split` could take the list of channels in place of
   `'index'`, as in `channel_split=[0, 1, 2, 5]`.
7. **The default permutation test warns about itself.** `n_permutations` is 10 by default, and
   the call warns below `min_permutations=100`. A call that only switches the test on therefore
   warns. Its smallest p-value is 1/11 = 0.091. A default that the library itself warns
   about is the owner's decision, because each permutation runs the whole call again.

Two more observations belong to other points of `README.md`. `window_size` and the step are
written in the settings of each stream, although every stream of a call must share them (point 2,
phase W). The seven numbers of the default grid of `nmi.dimensionality` are arguments of that
function in `call_forms.py`, and a group of their own is the alternative (point 1, open detail 3).

## What this audit did not cover

- The names of the functions and of the groups. `processing` and `preprocessing` differ by three
  letters, and no reader was asked about them.
- The values of a setting, such as `'pretrained_backbone'` or `'plateau_start'`.
- The keys of a result.

## For the session that renames

Nothing is released, so a new name replaces the old one in one pass over the package, the tests,
the tutorials and the pages, and no old name stays. The pass comes after the form of a call is
settled (point 1), because both touch the same lines. The columns `today` and `suggested` of
`names_readings.jsonl` are the map. A name is in the map only after the owner has agreed to it.
