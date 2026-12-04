# The names of the settings

**Status on 4 Dec 2026.** This file answers point 13 of `README.md`. The owner read the first
audit on 3 Dec 2026, accepted every suggestion that the answer did not mention, and raised five
points. The sections below contain the answers of the author to those points. On 4 Dec 2026 the
owner read a summary of them and accepted the rules of a name (see "The fourth answer of the
owner"). Three things are open: the name `custom_quantity`, the moves of settings between groups,
and the names of `nmi.dimensionality`. No name has changed in the package or in `call_forms.py`.

**The result.** A user of the library can write 195 settings. Eleven rules now say how a name is
built, and `names_grammar.py` tests them on every setting. A rule covers 125 of the settings.
Today 51 of them follow every rule that covers them. With the names of this file all 125 do. 120
names change, 74 stay, one setting goes and one is new. Two readers who had never seen the library
read 131 of the 195 names of today right, and 179 of the 195 names that the third reading
showed. Eight names of this file were changed after that reading, and no reader has seen them.
Readers of the same two kinds read 171 other names: the functions, the values of a setting and
the keys of a result. They read 150 of them right.

## The five points of the owner

| | The owner asked | The answer in one line | Where |
|--|--|----|--|
| 1 | Should every switch start with `use_`? | Every switch starts with a verb. `use_` is the verb for a switch that turns a part on, and four other verbs say what else a switch does. | The rules of a name |
| 2 | Can more rules, at the start or at the end of a name, make all names consistent? | Yes. A name has up to four parts in one order, and each part comes from a short closed list. | The rules of a name |
| 3 | Should `nmi.Split` say `split_method` in place of `method`? | Yes. A setting has one name everywhere, so the name must make sense without its group. | The rules of a name |
| 4 | Do these rules resolve the names that stayed unclear? | Partly. 16 names are still not read right by both readers. Six of them are tuning numbers of `nmi.dimensionality`. | Names that stay unclear |
| 5 | What about the rest: the functions, the groups, the values and the keys of a result? | Audited in the last sections. Both readers misread five names, among them `precision` and `CombinationWarning`. | From "Where a reader looks for a setting" on |

## The fourth answer of the owner

On 4 Dec 2026 the owner answered the seven questions that closed the summary of this file.

| | The question | The answer of the owner | State |
|--|----|----|--|
| 1 | The rules of a name, with a verb on every switch and `use_` as one of five verbs | yes | decided |
| 2 | `split_method`, and one name for a setting everywhere | yes | decided |
| 3 | `estimate` as the word for the value of a quantity in a result | yes | decided |
| 4 | `coding_precision`, `DifferenceWarning` and `custom_quantity` | yes to the first two. The owner did not remember what `offset_quantity` is | `custom_quantity` is open. "The functions and the groups" describes the function |
| 5 | Repeats as a setting of the run, `n_repeats=5` | yes | decided |
| 6 | The moves of settings between groups, and the layout of `nmi.Training` as a point of its own | the owner asked for more detail | open. "Where a reader looks for a setting" contains the detail |
| 7 | One last blind reading once the names are final | yes | agreed. It runs after the open names are settled |

With the seventh answer the owner asked three things about `nmi.dimensionality`. What does the
author understand of the function? Should its reference fit be done or written differently, or
does it only need better names? Should a name such as `embedding_dims` start with `n_`? The
section "The function `nmi.dimensionality`" answers them.

## The rules of a name

**A name has up to four parts in one order.** The role comes first, then the thing, then the unit,
then the side.

| Role | Thing | Unit | Side | The name |
|--|--|--|--|--|
| `warn_` | `padded` | `_fraction_above` | | `warn_padded_fraction_above` |
| `max_` | `eval` | `_rows` | | `max_eval_rows` |
| `use_` | `linear_path` | | | `use_linear_path` |
| `n_` | `layers` | | `_head` | `n_layers_head` |
| | `reconstruction` | `_weight` | `_x` | `reconstruction_weight_x` |
| | `encoder` | | `_y` | `encoder_y` |

A reader who knows the three lists below can tell what kind of setting a name is before reading
its documentation.

**The role is the first word.** It says what kind of setting this is. 80 of the 195 names start
with a role. Today 38 do.

| First word | The setting is | Settings | Examples |
|--|----|--|--|
| `n_` | a number of things that the call makes or has | 13 | `n_permutations`, `n_chunks`, `n_layers`, `n_neighbors` |
| `min_`, `max_` | a limit that the call enforces. A change of it changes the result. | 15 | `max_epochs`, `min_fit_points`, `max_gradient_norm` |
| `warn_` | a threshold that only makes the library speak. A change of it changes no number. The name ends in `_above` or `_below`. | 24 | `warn_rows_below`, `warn_ceiling_fraction_above` |
| `use_` | a switch that turns a part of the model or of the training on | 12 | `use_bias`, `use_decoder`, `use_mixed_precision` |
| `drop_` | a switch that removes data | 2 | `drop_empty_windows`, `drop_bursty_neurons` |
| `return_` | a switch that adds something to the result | 3 | `return_embeddings` |
| `track_` | a switch that records something at every epoch | 3 | `track_train_mi`, `track_embeddings` |
| `show_` | a switch that prints | 1 | `show_progress` |
| `save_` | something that is written to disk | 1 | `save_best_model_path` |
| `custom_` | an object of the user that replaces a part | 3 | `custom_encoder`, `custom_critic` |

Three more switches keep a verb of their own: `gaussianize`, `rotate_each_epoch` and
`convert_counts_to_rates`.

**The unit is the last word before the side.** It says what kind of value this is. 127 names end
in a unit.

| Last word | The value is | Examples |
|--|----|--|
| `_fraction` | a share between 0 and 1 | `train_fraction`, `plateau_fraction` |
| `_factor` | "this many times something" | `gap_factor`, `burst_factor` |
| `_method`, `_transform` | a choice of how a step is done, by its name | `split_method`, `channel_transform` |
| `_rows`, `_epochs`, `_steps`, `_points` | a size or a duration, counted in that unit | `test_eval_rows`, `still_rising_epochs` |
| `_size`, `_dim`, `_window` | a size in the unit of the data, the size of an embedding or of a layer, a length in time steps | `batch_size`, `hidden_dim`, `history_window` |
| `_noise`, `_se`, `_t` | a threshold in noise units, in standard errors, or a t-statistic | `top_within_noise`, `band_within_se` |
| `_weight`, `_rate`, `_level` | the weight of a term of the loss, a rate, a level | `mi_weight`, `learning_rate`, `confidence_level` |
| `_params` | a dict that is passed on to a part | `optimizer_params` |
| `_path`, `_device`, `_indices`, `_names`, `_value` | what the word says | `train_indices`, `padding_value` |

**The side is the last word.** `_x`, `_y` and `_w` name the signal, and `_head` names the head of
the hybrid critic. 26 names end in a side. Today the side stands first in six settings of
`nmi.Processing` (`x_params`, `x_time`), in the middle of `lr_head_multiplier`, and last everywhere
else.

**A name without a role and without a unit is the thing itself.** 31 names are of this kind. They
are a part that is chosen by its name (`encoder`, `critic`, `optimizer`, `scheduler`,
`activation`), a term that every user of the field knows (`dropout`, `patience`, `seed`, `stride`,
`lag`), or an argument that says what the function estimates (`given`, `pairwise`,
`both_directions`, `rigorous`, `permutation`).

**What the rules change.** `names_grammar.py` counts, for each rule, the settings that the rule
covers and the names that follow it.

| Rule | Settings that it covers | Follow it today | Follow it after |
|----|--|--|--|
| A switch starts with a verb | 24 | 12 | 24 |
| A number of things that the call makes or has starts with `n_` | 13 | 9 | 13 |
| A limit that the call enforces starts with `min_` or `max_` | 15 | 7 | 15 |
| A threshold that only warns is `warn_..._above` or `warn_..._below` | 24 | 0 | 24 |
| A share between 0 and 1 ends in `_fraction` | 12 | 5 | 12 |
| "This many times something" ends in `_factor` | 5 | 0 | 5 |
| A choice of how a step is done ends in `_method` or `_transform` | 11 | 2 | 11 |
| The signal or the part that a setting belongs to comes last | 23 | 15 | 23 |
| A request for more output starts with `return_`, `track_` or `save_` | 7 | 6 | 7 |
| A dict that is passed on to a part ends in `_params` | 8 | 8 | 8 |
| An object of the user that replaces a part starts with `custom_` | 3 | 3 | 3 |

Today one idea is written with many words. A share ends in `_fill`, `_fraction`, `_improvement`,
`_ratio`, `_share` or `_shift`. A factor ends in `_multiple`, `_multiplier` or `_reach`. A choice
of a method ends in ten different words. A switch starts with 18 different first words, and with
8 after. Four settings start with `min_` or `max_` today and only warn (`min_permutations`,
`max_encoding_width`, `min_reliable_samples`, `max_tied_share`). Two start with `n_` and are no
number of things that the call makes (`n_seconds`, `n_epochs`). 74 names of today have no role and
no unit and are no plain thing. None is left after.

**Should every switch start with `use_`?** The owner asked this as point 1. The suggestion is a
verb for every switch, with `use_` as one of five verbs.

- `use_` fits a switch that turns a part on, and 12 switches take it. Seven of them have no verb
  today: `bias`, `bidirectional`, `linear_path`, `zero_start`, `shared_encoder`, `pretrained` and
  `input_scaling`.
- `use_` does not fit a switch that removes data, adds an output, records a value or prints.
  `use_drop_empty_windows` and `use_return_embeddings` read worse than the names of today. Those
  nine switches start with the verb of what they do: `drop_`, `return_`, `track_` or `show_`.
- Three switches name a transformation with a verb of its own and keep it (`gaussianize`,
  `rotate_each_epoch`, `convert_counts_to_rates`).
- An argument of a function that says what is estimated has no verb: `pairwise`,
  `both_directions`, `rigorous`, `permutation`. `nmi.transfer_entropy(x, y, both_directions=True)`
  reads as a sentence, and `use_both_directions=True` does not.
- A switch whose `False` selects another way of doing the step is a choice.
  `temporal_chunking=False` cuts random chunks, so the setting becomes `chunk_method` with the
  values `'blocked'` and `'random'`.
- A setting with two states is a switch. `input_scaling` takes `'auto'` and `'none'` today and
  becomes `use_input_scaling`.

The readers do not decide this point. They read the bare names of today right (`bias`,
`linear_path`, `zero_start`). The reason for the verb is that a reader then sees which settings
are switches. Two observations support it. In the second reading the names `variational` and
`decoder` were read with less confidence than `use_variational` and `use_decoder`. In the third
reading both readers read every `use_` name right.

**A number is written in one of two ways.** A number of things that the call makes or has starts
with `n_`, as in `n_layers` and `n_permutations`. A size or a duration ends in the unit that it is
counted in, as in `test_eval_rows` and `too_fast_fall_epochs`. A limit or a warning threshold
keeps its own first word and has the unit at the end, so the library writes `max_epochs` and
`warn_rows_below` and never `max_n_epochs`.

The owner asked on 4 Dec 2026 whether a name such as `embedding_dims` should start with `n_` as
well. It should not. `n_` answers how many separate things there are, as in `n_restarts` and
`n_layers`. A name that ends in `_dim` answers how large one thing is. `embedding_dim` is the size
of one embedding, and `hidden_dim` is the width of one layer. PyTorch separates the two in the
same way, in `nn.Embedding(num_embeddings, embedding_dim)`. `embedding_dims` is the plural, the
list of the sizes that `nmi.dimensionality` fits. `n_embedding_dims` would read as the number of
sizes in that list.

**One setting, one name everywhere.** The owner asked as point 3 whether `nmi.Split` should say
`split_method`. The suggestion is yes, for a reason that reaches further than this one name.
Today a setting has two names. In `nmi.Split(mode='blocked')` the field is `mode`. In
`sweep_grid={'split_mode': [...]}`, in the engine and in the columns of a result it is
`split_mode`. `neural_mi/config.py` contains this second name for 11 fields, and the order of its
parts differs between them (`processor_type_x` and `w_processor_type`).

The rule is that the name of the field is also the key of a sweep, the column of a result and the
word in a message. A name must therefore make sense without its group. `method` does not, and
`split_method` does. Both readers read `split_method` right, with high confidence. The repeated
word in `nmi.Split(split_method='blocked')` is the price. The same rule gives
`split_gap_fraction`, `processor_x`, `processor_params_x` and `timestamps_x`. It also removes the
second names from `config.py`. The name of the estimator is the one field that is written without
a keyword, as in `nmi.Estimator('ksg')`, and a sweep calls it `estimator`.

**One idea, one word.** The same thing has one word in every name, in every key of a result and on
the pages.

| The idea | The word | Words of today |
|--|--|--|
| a share between 0 and 1 | fraction | share, ratio, fraction, fill |
| "this many times something" | factor | multiple, multiplier, reach, band |
| the network that embeds a signal | encoder | embedding_model, embedding_cls, encoder |
| one input of the estimator | row | sample, row, size, batch |
| one time point of a recording | sample | sample |
| a choice of how a step is done | method | mode, method, rule, chunking |
| the weight of a term of the loss | weight | beta, lambda |
| rows that stay together in time | `'blocked'` | blocked, contiguous, temporal |
| rows in random order | `'random'` | random, permuted |
| one run of the whole procedure | repeat | run, repeat |
| one MI estimate inside a quantity that combines several | term | term, component |
| what the user sets | setting | parameter, param, setting |
| a dict that is passed on to a part | `params` | params |
| the weights of a network | parameters | parameters |

**Names that a user may know from another library.** Five names change for a rule alone, and a
user may know the name of today from PyTorch or from a paper: `bias`, `bidirectional`,
`pretrained`, `n_epochs` and `k`. Each new name is the name of another well-known library. Keras
writes `use_bias`. PyTorch Lightning writes `max_epochs`. scikit-learn writes `n_neighbors`, also
for its own nearest-neighbour estimator of mutual information. The readers read both forms right.
`learning_rate`, `batch_size`, `dropout`, `kernel_size` and `patience` already follow the rules
and stay.

`stride` of a function and `step_size` of a processor stay two words. A call can have both. A
quantity that is defined by time offsets takes a processor whose rows are one step wide, and
`stride` counts those rows.

## How the names were read

1. **The list.** Every setting of `reference/PARAMETERS.md` and every argument of the functions of
   `call_forms.py`. These are 195 names in 15 groups.
2. **The readers.** Two language models of the sonnet class, without tools and without any file.
   The first was told that it is an experimental neuroscientist who analyses spike trains and LFP
   and knows mutual information from papers. The second was told that it is a machine-learning
   engineer who knows contrastive learning and has little background in neuroscience. Each reader
   saw the names of a group under one line that says where the group is written. For each name it
   wrote what it believes the setting does, in at most 15 words, and how sure it is. Each reading
   used two new readers.
3. **The verdict.** The author compared each guess with the documented meaning. R is right. P is
   partly right, the gist with an important part missing, or the right meaning beside a wrong one.
   W is wrong. In the tables the first letter is the neuroscientist and the second letter is the
   engineer, and the arrows go from the first reading to the third.
4. **Three readings.** The first showed the names of today. The second showed the names that the
   author suggested after the first. The third showed the names under the rules of this file. A
   name that did not change between two readings was read again, and the author compared the two
   guesses.

The test has limits. The readers are language models and no users of the library. The author
judged the guesses. The two readers of one reading often gave nearly the same words, so two
readings count for less than two people. A name that both readers read wrong is a strong sign that
it misleads. A name that both read right can still mislead a person.

`names_readings.jsonl` contains one line for each setting: the name of today, the suggested name
(`final`), the name shown in each reading, the three verdicts, the six guesses and the rules that
cover the setting. `names_other_readings.jsonl` contains the readings of the functions, the values
and the keys of a result, and the groups that the readers chose for each setting.

## What the three readings showed

| | First reading, the names of today | Second reading, the first suggestions | Third reading, the names under the rules |
|--|--|--|--|
| read right by both readers | 131 | 177 | 179 |
| in between | 43 | 15 | 14 |
| read wrong by both readers | 21 | 3 | 2 |

Each column counts 195 names. The second and the third list contain `step_fraction` and leave out
`params` of `nmi.Estimator`.

The rules changed 63 names after the second reading. The third reading shows that the rules did
not cost what the second reading had gained. Eight names were read better than in the second
reading and two were read worse.

- Better: `max_small_grid_dim`, `max_medium_grid_dim`, `threshold_fraction`, `channel_transform`,
  `flat_top_change_fraction`, `too_fast_fall_epochs`, `warn_error_amplification_above` and
  `whitening_method`.
- Worse: `warn_reference_shortfall_above` and `warn_constant_fraction_above`. Each one replaced a
  name that two settings would have shared. Both are discussed under the names that stay unclear.

Five suggested names were seen by no reader, because the author added a word after the third
reading. The tables mark them with †.

## The names, group by group

"Why" gives the rule or the misreading behind a new name. "Readings" gives the verdicts of the
three readings in order.

### Arguments of a quantity function

17 settings. 2 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `half_width` | `half_window_x` | It is the window of X. It reaches this many steps to each side of the present. The signal comes last. | PP → RR → RR |
| `bidirectional` | `both_directions` | `nmi.Model` has a `bidirectional` for another thing, a GRU or an LSTM that reads a sequence both ways. | RR → RR → RR |

Kept, read right by both readers: `given`, `history_window`, `future_window`, `window_size`, `stride`, `lag`, `pairwise`, `sweep_grid`, `rigorous`, `permutation`, `n_workers`, `seed`, `device`, `verbose`, `show_progress`.

### `nmi.Permutation`

4 settings. 3 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `shuffle` | `shuffle_method` | A choice of how a step is done ends in `_method`. | RR → RR → RR |
| `min_shift` | `min_shift_fraction` | It is a fraction of the length of the recording. The readers could not tell the unit. | PP → RR → RR |
| `min_permutations` | `warn_permutations_below` | It only sets when the call warns. The readers took it for a number that the test requires. | PP → RR → RR |

Kept, read right by both readers: `n_permutations`.

### `nmi.Rigorous`

8 settings. 7 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `gamma_range` | `n_chunks` | Both readers took γ for a fraction of the data. It is the number of chunks that the data are cut into. | WW → RR → RR |
| `curvature_t_threshold` | `max_fit_curvature_t` | It is a limit that the call enforces. A ladder above it counts as curved. The last word is the unit, a t-statistic. | RR → RR → RR † |
| `min_gamma_points` | `min_fit_points` | It follows `n_chunks`. It is the fewest points that the fit may use. | PP → RR → RR |
| `residual_threshold` | `warn_residual_above` | It only sets a warning. The readers believed that the fit is rejected above it. | PP → RR → RR |
| `leverage_threshold` | `warn_leverage_above` | It only sets a warning. The readers believed that points are removed above it. | PP → RR → RR |
| `left_out_share` | `max_failed_fraction` | Both readers took it for the share of the data that a subsample leaves out. It is the share of failed runs at which one number of chunks is left out of the fit. | WW → RP → RP |
| `temporal_chunking` | `chunk_method` | A switch whose `False` selects another way is a choice. The values become `'blocked'` and `'random'`, the words of `split_method`, and `None` still lets the call choose. | RR → RR → RR |

† No reader saw `max_fit_curvature_t`. The third reading showed `max_curvature_t`.

Kept, read right by both readers: `confidence_level`.

### Arguments of `nmi.dimensionality`

18 settings. 14 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `saturation_ratio` | `plateau_fraction` | It is a fraction of the plateau. `Training` uses the word saturation for another thing. | RP → RR → RR |
| `split_method` | `channel_split_method` | It says how x is divided into two views, by its channels in the default and in most uses. `split=nmi.Split(...)` in the same call divides the rows. A choice ends in `_method`. | RR → RR → RR |
| `n_splits` | `n_channel_splits` | As `channel_split_method`. | RR → RR → RR |
| `lag` | `temporal_lag` | It is read only with the temporal split. `lag` of `nmi.mi` is the delay between two signals and may be a list. | WW → RR → RR |
| `channel_indices_x` | `first_side_channels` | Both readers were sure that it selects the channels of X that the call uses. It names the channels of the first of the two sides. | WW → RR → RR |
| `ceiling_mi_fraction` | `warn_ceiling_fraction_above` | It only sets when the call warns. `Training` has the same threshold, and the two now have one name. | WW → RR → RR |
| `grid_reach` | `grid_reach_factor` | "This many times something" ends in `_factor`. | PP → PP → PP |
| `grid_small` | `max_small_grid_dim` | A limit starts with `max_`, and the last word says that it is an embedding size. The default grid contains every size up to this value when its reach is at most this value. | WW → PP → RR |
| `grid_medium` | `max_medium_grid_dim` | As `max_small_grid_dim`. | WW → PP → RP |
| `grid_points` | `n_log_grid_points` | A number of things that the call makes starts with `n_`. It is the number of sizes of a grid on a log scale. The default grid above `max_medium_grid_dim` uses it, and so does the extension of a grid, so the word large was too narrow. | PP → RR → RR † |
| `reference_fill` | `max_reference_fill_fraction` | It is a limit that the call enforces. When the default grid would end above this share of the size of the reference, the reference is fitted again. Both readers took `refit_fill_fraction` for a setting of a grid that is filled again, and the word reference now says what is filled. | WW → WW → WW † |
| `refit_reach` | `reference_refit_factor` | The reference that is fitted again has this many times the participation ratio. Both readers took `refit_reach_factor` for the reach of a grid, and the word reference now says what is fitted again. | WW → WW → WW † |
| `restart_spread` | `warn_restart_spread_above` | It only sets when the call warns. | PP → RR → RR |
| `held_out_gap` | `warn_reference_held_out_shortfall_above` | It only sets when the call warns. Both readers took the gap for a stretch of time between training rows and test rows. It concerns the reference fit. Its default (0.1) differs from the one of `Training` (0.5), so the two cannot share a name. | WW → RR → PW † |

† No reader saw `n_log_grid_points`. The third reading showed `n_large_grid_points`.

† No reader saw `max_reference_fill_fraction`. The third reading showed `refit_fill_fraction`.

† No reader saw `reference_refit_factor`. The third reading showed `refit_reach_factor`.

† No reader saw `warn_reference_held_out_shortfall_above`. The third reading showed `warn_reference_shortfall_above`.

Kept, with a note:

- `reference_dim` (RP → RP → RP). One reader read it as the reference of a comparison. No shorter name says that it is the size of the first, large fit.

Kept, read right by both readers: `embedding_dims`, `n_restarts`, `confirm_steps`.

The section "The function `nmi.dimensionality`" describes the procedure that these settings tune and gives the state of each name. `nmi.dimensionality` reads the ceiling threshold of `nmi.Training`, so it has no such argument of its own.

### Arguments of `nmi.precision`

5 settings. 4 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `tau_grid` | `corruption_levels` | τ is a symbol. `corruption_method` already has the word. | RR → RR → RR |
| `corrupt_target` | `corrupted_signal` | A setting that names a thing is a noun. The value is `'x'`, `'y'` or `'both'`. One reader took the word target for the signal y. | RW → RR → RR |
| `n_noise_samples` | `n_noise_draws` | A sample is one time point of a recording. These are draws of the noise. | RR → RR → RR |
| `threshold_ratio` | `threshold_fraction` | One word for a share. `baseline_fraction` was shown to the readers and read worse than the name of today. | RR → PP → RR |

Kept, read right by both readers: `corruption_method`.

### `nmi.Processing`

9 settings. 9 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `x` | `processor_x` | The name is the same everywhere. The engine and a sweep call it `processor_type_x` today. The signal comes last. | RR → RR → RR |
| `x_params` | `processor_params_x` | As `processor_x`. A dict that is passed on to a part ends in `_params`. | RR → RR → RR |
| `y` | `processor_y` | As `processor_x`. | RR → RR → RR |
| `y_params` | `processor_params_y` | As `processor_params_x`. | RR → RR → RR |
| `w` | `processor_w` | As `processor_x`. Today the engine writes `w_processor_type`, with the signal first. | RR → RR → RR |
| `w_params` | `processor_params_w` | As `processor_params_x`. | RR → RR → RR |
| `x_time` | `timestamps_x` | The value is the list of the time stamps of the samples. The signal comes last. | RR → RR → RR |
| `y_time` | `timestamps_y` | As `timestamps_x`. | RR → RR → RR |
| `w_time` | `timestamps_w` | As `timestamps_x`. | RR → RR → RR |

The shape of this group is a part of point 2 of `README.md`. The names above fit the shape of today, one processor and one dict of settings for each signal.

### Settings of a continuous stream

8 settings. 4 change. `step_fraction` is new.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `period_tolerance` | `warn_period_deviation_above` | It only sets when the call warns. The median interval sets the period either way. | PP → RR → RR |
| `padded_share` | `warn_padded_fraction_above` | It only sets when the call warns. The readers took it for a limit that removes windows. | PP → RR → RR |
| `gap_multiple` | `gap_factor` | "This many times something" ends in `_factor`. It counts median periods. | RR → RR → RR |
| `bridged_share` | `warn_bridged_fraction_above` | As `warn_padded_fraction_above`. | PP → RR → RR |
| new | `step_fraction` | A step as a fraction of a window. Today `step_size` has this reading for a value below 1. | RR → RR |

Kept, with a note:

- `step_size` (PP → RR → RR). The name is right. A value below 1 had a second reading, and `step_fraction` now takes it.

Kept, read right by both readers: `window_size`, `min_coverage_fraction`, `sample_rate`.

### Settings of a spike stream

8 settings. 5 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `normalize_bins` | `convert_counts_to_rates` | A switch starts with a verb. The readers could not tell what the bins are normalised by. | PP → RR → RR |
| `no_spike_value` | `padding_value` | Both readers took it for the value of a bin without spikes. It fills the empty slots of a window of spike times. | PP → RR → RR |
| `n_seconds` | `duration` | `n_` is for a number of things that the call makes. This is the length of the recording. | RR → RR → RR |
| `exclude_bursty_neurons` | `drop_bursty_neurons` | One verb for a switch that removes data, as in `drop_empty_windows`. | RR → RR → RR |
| `burst_threshold_multiplier` | `burst_factor` | "This many times something" ends in `_factor`. | RR → RR → RR |

Kept, read right by both readers: `bin_size`, `max_spikes_per_window`, `drop_empty_windows`.

### Settings of a categorical stream

2 settings. 2 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `encoding` | `encoding_method` | A choice of how a step is done ends in `_method`. | RR → RR → RR |
| `max_encoding_width` | `warn_encoding_width_above` | It only sets when the call warns. | PP → RR → RR |

### `nmi.Preprocessing`

10 settings. 10 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `channel` | `channel_transform` | A choice of a transform ends in `_transform`. The name now makes sense alone, as the key of a sweep. | PP → PP → RP |
| `time` | `time_transform` | As `channel_transform`. | PP → PP → PP |
| `scale_band` | `warn_scale_factor_above` | It only sets when the data check warns. The word band did not say so. | PP → PP → PP |
| `predicted_share` | `warn_predictable_fraction_above` | It only sets when the data check writes a note. | PP → RR → RR |
| `check_rows` | `check_rows_at_once` | Both readers took it for the number of rows that the check reads. It is the number of rows that the check reads at a time, as in `max_rows_at_once`. | WW → RR → RR |
| `sample_rows` | `check_first_rows` | The check reads the first rows. It draws no sample. | RR → RR → RR |
| `spread_band` | `warn_scale_spread_above` | As `warn_scale_factor_above`. | PP → RR → RR |
| `offset_band` | `warn_offset_above` | As `warn_scale_factor_above`. | PP → RR → RR |
| `tail_band` | `warn_heavy_tail_above` | As `warn_scale_factor_above`. | PP → RR → RR |
| `tie_share` | `warn_constant_fraction_above` | It only sets when the data check warns. It is the share of the values of a channel that equal one value. KSG measures another thing under `warn_tied_fraction_above`. | RR → RR → RP |

### `nmi.Model`

39 settings. 21 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `embedding_model` | `encoder` | The pages call it the encoder, and so does `shared_encoder`. Today three words name one thing: `embedding_model`, `custom_embedding_cls` and `shared_encoder`. | RR → RR → RR |
| `embedding_model_y` | `encoder_y` | As `encoder`. | RR → RR → RR |
| `critic_type` | `critic` | Its neighbour is `custom_critic`. | RR → RR → RR |
| `cnn_pooling` | `pooling_method` | A choice of how a step is done ends in `_method`. | RR → RR → RR |
| `bidirectional` | `use_bidirectional` | A switch starts with a verb. | RR → RR → RR |
| `nhead` | `n_heads` | Every other count starts with `n_`. | RR → RR → RR |
| `large_first_layer` | `warn_first_layer_parameters_above` | Both readers took it for a switch that makes the first layer wider. It is a number of parameters above which the call writes a note. | WW → RR → RR |
| `input_scaling` | `use_input_scaling` | It has two values today, `'auto'` and `'none'`. A setting with two states is a switch, and a switch starts with a verb. | RR → RR → RR |
| `zero_start` | `use_zero_start` | A switch starts with a verb. | RR → RR → RR |
| `linear_path` | `use_linear_path` | A switch starts with a verb. | RR → RR → RR |
| `bias` | `use_bias` | A switch starts with a verb. | RR → RR → RR |
| `shared_encoder` | `use_shared_encoder` | A switch starts with a verb. | RR → RR → RR |
| `max_n_batches` | `max_rows_at_once` | It is a number of rows. Both readers took it for a number of batches. | WW → RR → RR |
| `custom_embedding_cls` | `custom_encoder` | As `encoder`. | RR → RR → RR |
| `custom_embedding_cls_y` | `custom_encoder_y` | As `encoder`. | RR → RR → RR |
| `pytorch_predefined` | `backbone` | It is the name of a torchvision network, such as `'resnet18'`. | WW → RR → RR |
| `pretrained` | `use_pretrained_weights` | A switch starts with a verb. The word weights says what is pretrained. | RR → RR → RR |
| `beta` | `mi_weight` | Both readers took it for the weight of the KL term, as in a β-VAE. It is the weight of the MI term, as β is in DVSIB. | WW → RR → RR |
| `decoder_lambda` | `reconstruction_weight` | A weight of a term of the loss ends in `_weight`, as in `mi_weight`. `decoder_weight` can also mean the weights of the decoder. | RR → RR → RR |
| `decoder_lambda_x` | `reconstruction_weight_x` | As `reconstruction_weight`. | RR → RR → RR |
| `decoder_lambda_y` | `reconstruction_weight_y` | As `reconstruction_weight`. | RR → RR → RR |

Kept, read right by both readers: `embedding_dim`, `hidden_dim`, `n_layers`, `embedding_dim_y`, `hidden_dim_y`, `n_layers_y`, `hidden_dim_head`, `n_layers_head`, `kernel_size`, `dropout`, `norm_layer`, `activation`, `use_spectral_norm`, `custom_critic`, `use_variational`, `use_decoder`, `decoder_output_activation_x`, `decoder_output_activation_y`.

### `nmi.Training`

44 settings. 31 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `n_epochs` | `max_epochs` | It is a limit. The training usually ends earlier, by `patience`. `n_` is for a number of things that the call makes. | RR → RR → RR |
| `min_improvement` | `min_improvement_fraction` | It is a share of the best value so far, and a share ends in `_fraction`. | RR → RR → RR |
| `median_window` | `curve_median_window` | Both readers placed `median_window` in `Preprocessing`. It smooths the held-out curve, and the name now says so. | RR → RR → RR † |
| `smoothing_sigma` | `curve_smoothing_sigma` | As `curve_median_window`. | RR → RR → RR † |
| `epoch_rule` | `epoch_selection_method` | A choice of how a step is done ends in `_method`. | RR → RR → RR |
| `level_noise` | `top_within_noise` | It defines the top of the curve, the values within this many noise units of the maximum. | PP → RP → RP |
| `start_noise` | `plateau_start_within_noise` | It belongs to `epoch_selection_method='plateau_start'`. Both readers took it for the noise at the start of training. | WW → RR → RR |
| `resolved_noise` | `resolved_above_noise` | It belongs to the diagnosis `'not_resolved'`. Both readers read the direction the wrong way round. | WW → RR → RR |
| `clear_se` | `above_zero_se` | A value counts as above zero when it exceeds this many of its standard errors. | PP → RR → RR |
| `top_se` | `band_within_se` | It defines the band, the epochs within this many standard errors of the maximum. | PP → RR → RR |
| `band_share` | `flat_top_change_fraction` | It belongs to the diagnosis `'flat_top'`. It is a share of the estimate. | WW → WP → PP |
| `fast_epochs` | `too_fast_fall_epochs` | It belongs to the diagnosis `'too_fast'`. It is the number of epochs after the top within which the curve must fall. | WW → PP → RR |
| `fall_noise` | `too_fast_fall_noise` | As `too_fast_fall_epochs`. | PP → RR → RR |
| `rising_epochs` | `still_rising_epochs` | It belongs to the diagnosis `'still_rising'`. | PP → RR → RR |
| `rising_noise` | `still_rising_noise` | As `still_rising_epochs`. | PP → RR → RR |
| `ceiling_fraction` | `warn_ceiling_fraction_above` | It only sets when the call warns. | RR → RR → RR |
| `saturation_fraction` | `saturated_above_ceiling_fraction` | It defines a saturated epoch for `warn_saturated_epoch_fraction_above`. | PP → RR → RR |
| `gap_share` | `warn_held_out_shortfall_above` | It only sets when the call warns. `nmi.dimensionality` has a check of the same kind for its reference fit, with a default of its own. | PP → RR → RR |
| `saturated_epoch_fraction` | `warn_saturated_epoch_fraction_above` | It only sets when the call warns, and the measure is a fraction of the epochs. | RR → RR → RR |
| `amplification_threshold` | `warn_error_amplification_above` | It only sets when the call warns. The word error says what is amplified. | WW → WW → PP |
| `small_sample` | `warn_rows_below` | It only sets when the call warns. | RR → RR → RR |
| `nan_streak` | `max_nan_epochs` | It is a limit. The training stops after this many epochs in a row without a number. | RR → RR → RR |
| `lr_head_multiplier` | `learning_rate_factor_head` | `learning_rate` is written out in the same group. A factor ends in `_factor`, and the part of the network comes last. | RR → RR → RR |
| `gradient_clip_val` | `max_gradient_norm` | The value is a norm, and `val` also abbreviates validation. | RR → RR → RR |
| `use_amp` | `use_mixed_precision` | AMP is an abbreviation. A switch starts with a verb. | RR → RR → RR |
| `max_eval_samples` | `max_eval_rows` | One input of the estimator is a row. A sample is one time point of a recording. | RR → RR → RR |
| `train_subset_size` | `train_eval_rows` | One family with `max_eval_rows`. One reader took the name of today for a subsample of the training data. | RP → RR → RR |
| `test_subset_size` | `test_eval_rows` | As `train_eval_rows`. | RP → RR → RR |
| `eval_train` | `track_train_mi` | `track_` is the word for a record at every epoch. It moves to `nmi.Output`. | RR → RR → RR |
| `shift_windows` | `use_random_window_offset` | A switch starts with a verb. Both readers took the name of today for a way to build shuffled pairs. It moves the start of the training windows by a random offset at every epoch. | WW → RR → RR |
| `min_reliable_samples` | `warn_chunk_rows_below` | It belongs to the correction and is a setting of `Training` today. It only sets when the call warns. It moves to `nmi.Rigorous`. | PP → RR → RR |

† No reader saw `curve_median_window`. The third reading showed `median_window`.

† No reader saw `curve_smoothing_sigma`. The third reading showed `smoothing_sigma`.

Kept, with a note:

- `peak_fraction` (PP → PP → PP). Both readers read the fraction of the peak and missed that the epoch is reported only when it is earlier.

Kept, and moved to another group (see the section on where a reader looks for a setting): `save_best_model_path` to `nmi.Output`.

Kept, read right by both readers: `learning_rate`, `batch_size`, `patience`, `optimizer`, `optimizer_params`, `scheduler`, `scheduler_params`, `augmentation_params`, `augmentation_params_x`, `augmentation_params_y`, `dataset_device`.

### `nmi.Split`

6 settings. 2 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `mode` | `split_method` | The name is the same everywhere, and a sweep already calls it `split_mode`. `mode` leaves the library. | RR → RR → RR |
| `gap_fraction` | `split_gap_fraction` | As `split_method`. A sweep already calls it `split_gap_fraction`. `gap_factor` of a stream is another gap. | PP → PP → PP |

Kept, read right by both readers: `train_fraction`, `n_test_blocks`, `train_indices`, `test_indices`.

### `nmi.Estimator`

7 settings. 3 change. `params` goes.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `k` | `n_neighbors` | A number of things starts with `n_`. scikit-learn uses the same name. | RR → RR → RR |
| `exclude` | `exclusion_window` | It is a number of time steps. | RP → RR → RR |
| `max_tied_share` | `warn_tied_fraction_above` | It only sets when the call warns. | RR → RR → RR |
| `params` | keywords | The options of an estimator become keywords, as in `nmi.Estimator('ksg', n_neighbors=4)`. | RR |

Kept, read right by both readers: `name`, `clip`, `gaussianize`.

`name` keeps its name and becomes the first argument without a keyword, as in `nmi.Estimator('ksg', n_neighbors=4)`. A sweep calls it `estimator`.

### `nmi.Output`

10 settings. 3 change.

| Today | Suggested | Why | Readings |
|--|--|----|--|
| `track_spectral_history` | `track_embedding_spectrum` | One reader took it for the spectrum of the weights. | RW → RR → RR |
| `whitening` | `embedding_whitening_method` | A choice ends in `_method`. Both readers placed `whitening_method` in `Preprocessing`, so the name says what is whitened. | PP → PP → RR † |
| `rotated_embeddings_per_epoch` | `rotate_each_epoch` | Both readers took it for a switch that stores embeddings at every epoch. It changes the rotation that is applied. | PP → RR → RR |

† No reader saw `embedding_whitening_method`. The third reading showed `whitening_method`.

Kept, and moved to another group (see the section on where a reader looks for a setting): `channel_names_x` to `nmi.Processing`, `channel_names_y` to `nmi.Processing`.

Kept, read right by both readers: `units`, `return_embeddings`, `track_embeddings`, `return_rotated_embeddings`, `return_rotation_matrices`.

## Names that stay unclear

The owner asked as point 4 whether the rules resolve the names that stayed unclear. They resolve a
part. After the third reading 16 names are not read right by both readers, against 18 after the
second. Two are read wrong by both.

- **The default grid and the reference fit of `nmi.dimensionality`**, six names: `reference_dim`
  (R, P), `grid_reach_factor` (P, P), `max_medium_grid_dim` (R, P), `refit_fill_fraction` (W, W),
  `refit_reach_factor` (W, W) and the threshold for the reference fit (P, W). They are numbers of
  one procedure, and a reader who does not know the procedure cannot read them. Both readers took
  the two `refit_` names for settings of a grid that is filled again. The refit is a second fit
  of the reference. On 4 Dec 2026 the owner asked for names that follow from the procedure. The
  next section describes the procedure and suggests `max_reference_fill_fraction` and
  `reference_refit_factor` for these two, with the word reference in each. One test of the
  library sets one of the six numbers. Whether they are arguments of the function or a group of
  their own is an open detail of point 1.
- **The threshold for the reference fit** is one of the six. The third reading showed
  `warn_reference_shortfall_above`, and the readers took the word reference for a reference value
  (P, W). The second reading had shown `warn_held_out_shortfall_above`, the name of the same check
  in `nmi.Training`, and both readers read it right. The two settings cannot share a name, because
  their defaults differ (0.1 and 0.5) and a name is the same everywhere. The suggestion is
  `warn_reference_held_out_shortfall_above`, with the phrase that was read right. No reader saw
  it. It is the longest name, with 39 characters.
- **`warn_constant_fraction_above`** (R, P). The data check warns when more than this share of
  the values of a channel equal one value. One reader read the share of the channels. The second
  reading had shown `warn_tied_fraction_above`, the name of the threshold of KSG, and both read it
  right. KSG counts the rows that tie with another row, so the two settings measure two things and
  keep two names.
- **`flat_top_change_fraction`** (P, P). The diagnosis `'flat_top'` is given when the estimate
  differs between the two ends of the top by more than this share. Both readers read the limit the
  other way round, as the largest change at which the top still counts as flat. The cause is the
  name of the diagnosis. A reader expects a flat top to be good news (see the values of a
  setting).
- **`warn_error_amplification_above`** (P, P). Both readers now read that an error is amplified.
  Both name the correction as the cause. The cause is a quantity that combines several terms.
- **Seven names whose gist was read.** `max_failed_fraction` (R, P), `top_within_noise` (R, P),
  `warn_scale_factor_above` (P, P), `channel_transform` (R, P), `time_transform` (P, P),
  `split_gap_fraction` (P, P) and `peak_fraction` (P, P). The readers read the kind of the setting
  and its gist. The part that they missed is a detail of the documentation, such as what the
  fraction is a fraction of.

## The function `nmi.dimensionality`

On 4 Dec 2026 the owner asked what the author understands of this function, whether its procedure
or its reference fit should change, and for names that follow from the procedure. This section is
the answer. The author read `neural_mi/analysis/dimensionality.py` and the theory page, and ran
one small call with the messages on. The owner has seen the answer in the chat and has not
answered it yet.

**What the function answers.** How many embedding dimensions does the estimator need to carry
what two views share? With y, the two views are x and y. Without y, they are two parts of x.

**The procedure.**

1. *The critic.* Each view is embedded on its own into k dimensions, and a small network scores
   the pair of embeddings (the hybrid critic). The MI is estimated at a series of sizes k. A
   critic that scores the pair by a dot product needs more dimensions than the shared structure
   has, so the function warns when the user chooses it.
2. *The views.* Without y, x is divided into two views. By default the channels are divided at
   random into two halves. The function draws five such divisions and never the same one twice.
   Each division has a curve and a reading of its own. Every other method gives one division.
3. *The rows.* All fits of a call share one division of the rows into a training set and a
   held-out set.
4. *The reference fit.* For each division of x, `n_restarts` networks (4) are trained at one
   large size, 64 unless the user sets `reference_dim`.
5. *The grid.* The participation ratio of the reference fit is a first guess of the dimension.
   The default grid ends at twice this guess (`grid_reach`).
6. *The fits.* The sizes are fitted from 1 upward, three at a time, with `n_restarts` networks at
   each size. The value of a network is its training-side MI at the epoch that the library
   selects from its held-out curve. A fit at a small size can stall below what its embedding can
   carry, so the best network counts at each size.
7. *The reading.* A larger embedding can represent any solution of a smaller one, so the curve is
   the running maximum over the sizes. The plateau is the largest value of any fit, the reference
   included. The reading of a division is the smallest size whose curve reaches
   `saturation_ratio` (0.95) of the plateau.
8. *The early stop.* A division stops once three sizes in a row (`confirm_steps`) reach 0.95 of
   the largest value so far. With a list in `embedding_dims`, every size of the list is fitted
   and nothing stops early.
9. *The extension.* When the curve of a division reaches the fraction only at the reference, its
   default grid is extended once, by at most 10 sizes on a log scale between the end of the grid
   and the reference.
10. *The result.* `dimension_at_most` is the median of the readings over the divisions of x.

**Why the reading is an upper bound.** A direction that the encoder builds from the true factors
is a function of them. It adds no information about the other view, so it cannot raise the curve.
A fit that stalls can only move the reading up. The reading therefore bounds from above the
number of dimensions that carry 95% of the shared information, and the result calls it
`dimension_at_most`. A factor that carries less than 5% of the information can go uncounted.

**The default grid in numbers.** These rows come from the function that builds the grid, with the
defaults of today.

| Participation ratio of the reference | The grid ends at | The default grid | The reference |
|--|--|----|--|
| 3 | 6 | every size from 1 to 10 | 64 |
| 8 | 16 | every size from 1 to 20 | 64 |
| 15 | 30 | 1, 2, 3, 5, 7, 10, 14, 21, 30 | 64 |
| 30 | 60 | 1, 2, 4, 6, 10, 15, 24, 38, 60 | fitted again at 120 |

**The reference fit has three jobs.**

1. It measures the level of the plateau before the first size of the grid is fitted. The early
   stop needs this level. Without it, three stalled fits in a row at small sizes would look like
   a plateau.
2. Its participation ratio chooses the grid.
3. Two checks are made on it. The function warns when the MI of the reference is close to the
   ceiling of the estimator, because the ceiling may then have set the plateau, and the reading
   can be too low. It warns when the held-out value of the reference networks falls short of
   their training value by more than 10%, because the data then contain few samples for the
   information of each dimension, and the reading can be too high.

**A reference that is too small.** The reference has to stay clearly above every size of the
grid. When the default grid would end at 75% of the size of the reference or above
(`reference_fill`), the reference is fitted again, once, at 4 times the participation ratio
(`refit_reach`). The fits of the first reference are dropped. A `reference_dim` that the user
sets is never changed.

**Which numbers act when.** Six of the 18 settings tune the two choices that the function makes
alone. `grid_reach`, `grid_small`, `grid_medium` and `grid_points` shape the default grid.
`reference_fill` and `refit_reach` say when the reference is fitted again and at what size. A
user who passes both `embedding_dims` and `reference_dim` makes both choices by hand, and none of
the six then acts.

**The small call.** One call on data with two shared factors confirmed the order of the steps.
The reference was fitted at 64 and had a participation ratio of 2.1. The grid was 1 to 10. The
sizes 1 to 9 were fitted in three groups of three, the grid stopped at 9, and the reading was 3.
The training was cut to 40 epochs for this call, and the function warned that the next sizes did
not confirm the reading.

**Should the procedure change?** The author suggests keeping it. Each part answers a failure that
the theory page names.

| Part of the procedure | The failure that it answers |
|----|----|
| Several restarts at each size, and the best one counts | a fit that stalls below what its embedding can carry |
| The running maximum over the sizes | a stalled fit at a larger size |
| The reference fit | a plateau whose level is unknown before the grid is fitted |
| A grid that ends at twice the participation ratio, and one extension | a participation ratio that is too low |
| Three sizes in a row | one restart that came out high |
| The reading from the curve and never from the spectrum | directions that the encoder builds from the true factors |

A search by bisection would need fewer fits. It trusts single sizes, and a stalled fit misleads
it. The author found no simpler procedure that keeps these protections.

One limit remains. On a log grid the reading can only be one of about ten sizes. With a
participation ratio of 15 the grid is 1, 2, 3, 5, 7, 10, 14, 21, 30, so data that need 11
dimensions give a reading of 14. The reading is still a correct upper bound. The message at the
start says that the grid is on a log scale. No message at the end says that the next smaller size
that was fitted is 10. Two remedies are possible.

- A sentence in the final message and in the summary names the next smaller size that was fitted.
  It costs no fit. The author suggests this one.
- A second pass fits the sizes between the two. It costs up to ten more sizes for each division
  of x.

**Should the reference fit be done or written differently?** The author suggests neither. The
reference does three jobs that nothing else in the procedure does. The two numbers of the refit
are a trigger and a target, and a refit needs both. One other way of writing them was considered.
Both numbers become shares of the size of the reference, 0.75 before a refit and 0.5 after it.
This gives the same sizes with the defaults and removes the condition that ties `refit_reach`,
`reference_fill` and `grid_reach` together. The gain is small, and the author does not suggest
it. The names are what needs to change. Each setting of the reference now has the word
`reference` in its name.

**The names.** The table lists all 18 settings of the function.

| Today | Suggested | What the setting is | State |
|--|--|----|----|
| `embedding_dims` | stays | the sizes to fit, in place of the default grid | read right by both readers in all three readings |
| `n_restarts` | stays | the networks at each size of each division | read right |
| `reference_dim` | stays | the size of the reference fit. Left unset it is 64, and larger when needed | R, P. The pages say "the reference fit" everywhere, and three more settings share the word |
| `saturation_ratio` | `plateau_fraction` | the fraction of the plateau that the curve must reach | accepted with the first audit |
| `confirm_steps` | stays | the sizes in a row that must reach the fraction. It sets the early stop and one warning | read right |
| `split_method` | `channel_split_method` | how x is divided into two views | accepted with the first audit, and `_method` comes from the rules. See the note below |
| `n_splits` | `n_channel_splits` | the random divisions of the channels | accepted with the first audit |
| `lag` | `temporal_lag` | the shift of the value `'lagged'` | accepted with the first audit |
| `channel_indices_x` | `first_side_channels` | the channels of the first view, when the user names them | accepted with the first audit |
| `ceiling_mi_fraction` | leaves the function | the function reads `warn_ceiling_fraction_above` of `nmi.Training`. The two defaults are equal | in the first audit, no point raised |
| `grid_reach` | `grid_reach_factor` | the default grid ends at this many times the participation ratio | P, P. Both readers read how far the grid extends, and no name says times what |
| `grid_small` | `max_small_grid_dim` | the default grid contains every size up to this one | R, R |
| `grid_medium` | `max_medium_grid_dim` | a grid that must end above `max_small_grid_dim` contains every size up to this one | R, P |
| `grid_points` | `n_log_grid_points` | the number of sizes of a grid on a log scale. The default grid above `max_medium_grid_dim` uses it, and so does the extension | new on 4 Dec 2026. Both readers read `n_large_grid_points` right |
| `reference_fill` | `max_reference_fill_fraction` | when the default grid would end above this share of the size of the reference, the reference is fitted again | new on 4 Dec 2026. `refit_fill_fraction` was read W, W |
| `refit_reach` | `reference_refit_factor` | the reference that is fitted again has this many times the participation ratio | new on 4 Dec 2026. `refit_reach_factor` was read W, W |
| `restart_spread` | `warn_restart_spread_above` | the function warns when the restarts at a size below the reading differ by more than this share of the plateau | accepted with the first audit |
| `held_out_gap` | `warn_reference_held_out_shortfall_above` | the function warns when the held-out value of the reference networks falls short of their training value by more than this share | no reader has seen it. It is the name of the same check of `nmi.Training` with the word reference |

A note on `channel_split_method`. Two of its nine values divide the channels, `'random'` and
`'spatial'`. One compares x with itself at a lag, and six cut an image. The word channel is loose
for those seven. `view_split_method`, with `n_view_splits`, is exact for all nine and says less
to a reader with a recording of neurons. The owner accepted the `channel` names with the first
audit. They stay unless the last reading shows that the other form reads better.

**How the last reading tests these names.** Six of the settings tune a procedure, and a name
alone cannot carry a procedure. The three earlier readings showed the names without any text.
The last reading shows the readers one paragraph on the procedure and asks which setting does
what.

## Where a reader looks for a setting

The owner asked as point 5 for the names of the groups. A group name works when a reader looks for
a setting in the group that contains it. Two readers each saw 138 settings as bare names in a
mixed order and the nine group names without any description. For each setting they chose the
group in which they would look for it. The list left out the second and the third signal of a
setting (`_y`, `_w`) and the name of the estimator.

| Group | Settings in the list | Both readers chose it | One reader | Neither |
|--|--|--|--|--|
| `processing` (with the settings of the streams) | 21 | 16 | 4 | 1 |
| `preprocessing` | 10 | 6 | 2 | 2 |
| `model` | 32 | 28 | 0 | 4 |
| `training` | 42 | 28 | 1 | 13 |
| `split` | 6 | 6 | 0 | 0 |
| `estimator` | 5 | 1 | 0 | 4 |
| `output` | 9 | 6 | 0 | 3 |
| `rigorous` | 9 | 7 | 1 | 1 |
| `permutation` | 4 | 4 | 0 | 0 |
| all | 138 | 102 | 8 | 28 |

**The group names can stay.** `processing` and `preprocessing` differ by three letters. The
readers chose one for a setting of the other in 3 of 62 placements. The test gives no reason to
rename either.

**Four settings move.** For the first three, both readers looked in another group, and that group
fits what the setting does. The fourth comes from the first audit. On 4 Dec 2026 the owner asked
for more detail, so the moves are open. A move changes the group in which a user writes the
setting. It changes no name and no behaviour.

| Setting | What it does | Today in | Moves to | Why |
|--|----|--|--|----|
| `save_best_model_path` | The path of a file. The weights of each trained network are saved there at its best epoch. | `nmi.Training` | `nmi.Output` | It changes nothing in the training. It asks for something that the call leaves behind. Both readers chose `output`, with high confidence. |
| `track_train_mi` (today `eval_train`) | The MI on the training rows is also measured at every epoch, and the curve is kept. The value is `True`, a fraction of the rows, a number of rows or `'full'`. | `nmi.Training` | `nmi.Output` | It adds a curve to the result and changes no estimate. `nmi.Output` already contains `track_embeddings` and `track_embedding_spectrum`. Both readers chose `output`. |
| `channel_names_x`, `channel_names_y` | The names of the channels. Only the result and the figure of `pairwise` use them, as labels. | `nmi.Output` | `nmi.Processing` | They describe the signal. Both readers chose `processing`. |
| `warn_chunk_rows_below` (today `min_reliable_samples`) | The correction warns when a chunk has fewer rows than this. | `nmi.Training` | `nmi.Rigorous` | Only the correction reads it. |

```python
# today
training=nmi.Training(eval_train=True, save_best_model_path='best.pt', min_reliable_samples=200)
output=nmi.Output(channel_names_x=['CA1-1', 'CA1-2'])

# after the moves, with the new names
rigorous=nmi.Rigorous(warn_chunk_rows_below=200)
processing=nmi.Processing(channel_names_x=['CA1-1', 'CA1-2'])
output=nmi.Output(track_train_mi=True, save_best_model_path='best.pt')
```

**Four names gain a word.** The readers placed them in another group because the name alone did
not say what it acts on. Each new name was seen by no reader.

| Read as | Both readers chose | Suggested |
|--|--|--|
| `whitening_method` | `preprocessing`, with high confidence | `embedding_whitening_method` |
| `median_window` | `preprocessing` | `curve_median_window` |
| `smoothing_sigma` | `preprocessing` | `curve_smoothing_sigma` |
| `max_curvature_t` | `training` | `max_fit_curvature_t` |

**The options of an estimator need no change.** The readers placed `gaussianize`, `clip`,
`exclusion_window` and `warn_tied_fraction_above` in other groups. A user always writes them
beside the name of their estimator, as in `nmi.Estimator('ksg', exclusion_window=5)`, and the
readers of the lists with context read all four right.

**Left where they are.** `reconstruction_weight`, `reconstruction_weight_x` and `mi_weight` are in
`nmi.Model`, and both readers chose `training`. They are read only together with `use_decoder` and
`use_variational` of `nmi.Model`. `gap_factor` of a continuous stream was placed in `split` by
both readers, with low confidence. It is written inside the settings of its stream and never
alone.

**`nmi.Training` is the group where the readers were lost.** It contains 44 settings today, and 41
once `warn_chunk_rows_below`, `track_train_mi` and `save_best_model_path` have moved. Both readers
looked elsewhere for 13 of them. The group contains four kinds of settings.

| Kind | Settings | Where the readers looked |
|--|--|--|
| The optimisation: `max_epochs`, `learning_rate`, `batch_size`, `patience`, the optimizer, the scheduler, the augmentations | 18 | `training` |
| How the estimate is read from the training curve: the choice of the epoch, the two filters, the ten thresholds of the diagnosis | 14 | `training` for most, `preprocessing` for the two filters |
| The size of an evaluation: `max_eval_rows`, `train_eval_rows`, `test_eval_rows` | 3 | `estimator` |
| Thresholds of warnings about the estimate: the ceiling, the saturation, the shortfall of the held-out value, the error amplification, the number of rows | 6 | `estimator`, `output`, `split` and `processing` |

The suggestion is to treat the layout of this group as a point of its own in `README.md` (point
14 there). On 4 Dec 2026 the owner asked what that means. It means that the choice between the
two layouts below is made later, and that no name depends on it. A setting keeps its name in
either layout. Only the group in which a user writes it differs.

- **One group, as today.** `nmi.Training` keeps its 41 settings, and the pages list them under
  four headings.
- **Two groups.** `nmi.Training` keeps the 18 settings of the optimisation. A new group contains
  the 23 settings that say how the estimate is read from a training run and checked.
  `nmi.Evaluation` is a working name for it.

```python
# one group
training=nmi.Training(max_epochs=300, learning_rate=1e-3, patience=30,
                      epoch_selection_method='peak', curve_smoothing_sigma=2.0,
                      max_eval_rows=4096, warn_held_out_shortfall_above=0.5)

# two groups
training=nmi.Training(max_epochs=300, learning_rate=1e-3, patience=30),
evaluation=nmi.Evaluation(epoch_selection_method='peak', curve_smoothing_sigma=2.0,
                          max_eval_rows=4096, warn_held_out_shortfall_above=0.5)
```

The 18 settings of the optimisation are `max_epochs`, `learning_rate`, `batch_size`, `patience`,
`min_improvement_fraction`, `optimizer`, `optimizer_params`, `scheduler`, `scheduler_params`,
`max_gradient_norm`, `learning_rate_factor_head`, `use_mixed_precision`, `max_nan_epochs`, the
three `augmentation_params`, `dataset_device` and `use_random_window_offset`.

The 23 other settings are of three kinds.

- The choice of the epoch and the diagnosis of the curve, 14: `epoch_selection_method`,
  `curve_median_window`, `curve_smoothing_sigma`, `peak_fraction`, `top_within_noise`,
  `plateau_start_within_noise`, `resolved_above_noise`, `above_zero_se`, `band_within_se`,
  `flat_top_change_fraction`, `too_fast_fall_epochs`, `too_fast_fall_noise`,
  `still_rising_epochs` and `still_rising_noise`.
- The size of an evaluation, 3: `max_eval_rows`, `train_eval_rows` and `test_eval_rows`.
- The thresholds of the warnings about the estimate, 6: `warn_ceiling_fraction_above`,
  `saturated_above_ceiling_fraction`, `warn_saturated_epoch_fraction_above`,
  `warn_held_out_shortfall_above`, `warn_error_amplification_above` and `warn_rows_below`.

Two groups cost an eighth group that every function takes. They give a `nmi.Training` that
contains what a user of PyTorch expects there. The card sort had no group of this kind, so it
does not show whether a reader would look there. The last reading can add the name to the list of
groups and repeat the sort for these 23 settings. `warn_error_amplification_above` concerns a
quantity that combines several terms and no training at all, so it needs a place in any layout.

## The functions and the groups

Readers of the same two kinds read 22 names of functions and classes with one example call each.
Both read 19 right.

The functions already follow one rule. It needs no change. A quantity is a noun (`mi`,
`transfer_entropy`, `dimensionality`). An action is a verb (`set_verbosity`,
`extract_embeddings`, `create_dataset`, `generate_...`, `plot_...`).

| Name | Reading | What the readers missed | Suggested |
|--|--|----|--|
| `precision(x, y, corruption_levels=...)` | P, W | It finds the corruption level at which the MI falls to a set fraction of its baseline, the precision of the code. One reader read the sensitivity of the estimator. The key `precision` of its result was read wrong by both readers, as the resolution of the estimate. The library also has `use_mixed_precision`. | `coding_precision`, as the function and as the key |
| `CombinationWarning` | W, W | It warns about a quantity that is combined from several terms. Both readers read a questionable combination of settings. The library plans a second warning, for a call that trains many networks, and that one is about a combination of settings. | `DifferenceWarning` |
| `offset_quantity(data, spec)` | P, P | It estimates a quantity that the user defines by the time offsets of each signal. The readers read one time offset. | `custom_quantity` |

No reader saw the three suggested names. On 4 Dec 2026 the owner agreed to `coding_precision` and
to `DifferenceWarning`. `custom_quantity` is open, because the owner did not remember the
function.

**What `offset_quantity` is.** Transfer entropy, active information storage and the other
quantities over time are all `I(A; B | C)`. They differ in which signal, at which time steps, is
in A, in B and in C. `offset_quantity` takes this choice directly, as a dict with the keys `'A'`,
`'B'` and `'C'`, and runs it in the way in which the named functions run theirs. It exists for a
quantity that has no function of its own.

```python
spec = {'A': [('x', s) for s in range(-10, 0)],     # the past of x
        'B': [('y', 0)],                            # y now
        'C': [('y', s) for s in range(-10, 0)]}     # given the past of y
result = nmi.offset_quantity({'x': x, 'y': y}, spec)
```

This spec is the transfer entropy from x to y, written by hand. The word offset in the name
refers to the time offsets in the spec. Both readers read a quantity at one time offset.
`custom_quantity` says that the user defines the quantity.

Four more findings came from reading the list of public names.

- `set_verbose(True)` and `set_verbosity(level)` do the same thing. One function is enough, and
  `set_verbosity` is the one that says what it sets.
- `set_verbosity` takes its levels in capitals only (`'ERROR'`). Every other value of the library
  is in lower case.
- `nmi.preprocessing` is a module, `nmi.Preprocessing` is a class, and `preprocessing=` is an
  argument. The module contains the transform objects (`PCA`, `ARWhitening`). `nmi.transforms` is
  a name for it that does not repeat the word.
- `nmi.utils` shows 40 internal helpers to the user. This belongs to the steps of `README.md` that
  decide what is public.

All the function names from the literature were read right: `transfer_entropy`,
`active_information_storage`, `predictive_information`, `instantaneous_mi`, `block_mi`, `mi_rate`,
`instantaneous_exchange` and `directed_information_rate`.

## The values of a setting

Both readers read 41 of 44 values right, among them every processor, every critic and every value
of `split_method`, `shuffle_method`, `chunk_method` and `corruption_method`.

**Four rules for a value.**

1. A value is in lower case with underscores, without capitals and without spaces.
2. `None` means that the setting is not set, and the default then applies. An "off" state is the
   word `'none'`, as `norm_layer='none'` already is.
3. `'auto'` means that the library chooses, and `'full'` means all of it. Six settings use
   `'auto'` and four use `'full'` today, all in this sense.
4. One operation has one word in every setting.

| Today | The finding | Suggested |
|--|----|--|
| `whitening=None` | The pages give `None` as the value that switches the whitening off. `nmi.Output(whitening=None)` reads as "not set", and the default `'std'` applies. The value cannot be written. | `embedding_whitening_method='none'` |
| `whitening='std'` | It runs the transform that `Preprocessing(channel='zscore')` runs. | `'zscore'` in both |
| `input_scaling='auto'`, `'none'` | A switch written as two strings. | `use_input_scaling=True`, `False` |
| `temporal_chunking=True`, `False`, `None` | The result reports the same choice as `chunking_mode='contiguous'` or `'permuted'`, and `Split` writes it as `'blocked'` or `'random'`. | `chunk_method='blocked'`, `'random'` in the setting and in the result |
| `encoder='pretrained_backbone'` (P, P) | It selects a torchvision network. The weights are random unless the switch for pretrained weights is on, and the switch is off by default. Both readers read a network with trained weights. | `encoder='backbone'`, with `backbone='resnet18'` and `use_pretrained_weights` |
| `split_method='temporal'` of `nmi.dimensionality` (W, W) | It compares X with a copy of X at a lag. Both readers read the past against the future. | `channel_split_method='lagged'` |
| `split_method='index'` of `nmi.dimensionality` (P, P) | The split is the list of `channel_indices_x`. The readers read a split at one index. | The value goes. A list in `first_side_channels` selects this split. |
| `'col_interleaved'` | It abbreviates beside `'row_interleaved'`. | `'column_interleaved'` |
| `'flat top'`, `'not resolved'`, `'too fast'`, `'still rising'` | The values of `curve_diagnosis` contain a space. | `'flat_top'`, `'not_resolved'`, `'too_fast'`, `'still_rising'` |
| `'flat_top'` (P, P) | The verdict says that the estimate differs between the two ends of the top. Both readers read a description of a plateau. | Stays. No better word was tested. |
| `set_verbosity('ERROR')` | Capitals. | `'error'`, with the capitals still accepted |

`shuffle_method='block'` stays beside `split_method='blocked'`. A block shuffle is the name of the
method. `'blocked'` says that rows stay together.

No reader saw `'none'`, `'zscore'` as a value of the whitening, `'backbone'`, `'lagged'` or
`'column_interleaved'`.

## The keys of a result

The result of a call has about 130 attributes, columns and keys. This list is measured. The
author ran every analysis on small data and collected the names. Readers of the same two kinds
read 105 of them, with the suggested names. Both read 90 right.

**Six rules for a key.**

1. A key that reports a setting has the name of the setting: `chunk_method`, `plateau_fraction`,
   `corrupted_signal`, `test_eval_rows`.
2. The measure that a `warn_` setting compares is a key with the same word.
   `warn_leverage_above` compares `leverage`, `warn_ceiling_fraction_above` compares
   `test_ceiling_fraction`, and `warn_error_amplification_above` compares `error_amplification`.
3. A flag starts with `is_` or `has_`. Today six flags have no such start, among them
   `fit_quality_warning`, `linear_region_found` and `stopped_early`.
4. A number of things starts with `n_`, and the things are named: `n_zero_repeats`,
   `n_failed_repeats`, `n_zero_chunks`.
5. An aggregate over the repeats ends in `_mean` or `_std`. `_raw` marks the value before the
   floor at zero and comes before the aggregate, as in `estimate_raw_mean`. Today the library
   writes `raw_train_mi` and `mi_raw`.
6. One idea, one word. A repeat is `run` and `repeat` today, a term is `term` and `component`, and
   a chunk is `chunk`, `rung` and `gamma`.

**The word for the value.** Today the value of every quantity is in a column `mi_mean`, also for
transfer entropy or for a difference of three terms. On 4 Dec 2026 the owner chose two words.
`estimate` is the value of the quantity that the user asked for, and `mi` is the MI of one
network: `result.estimate`, `estimate_mean`, `estimate_error`, beside `train_mi` and `test_mi`.
The tables below use these words, and the readers read them right. The other choice, `mi_` for
the value of any quantity, is set aside.

**The result object.** Attributes of the object that every function returns.

| Today | Suggested | Reading |
|--|--|--|
| `mode` | `quantity` | RR |
| `params` | `settings` | RR |
| `mi_estimate` | `estimate` | RR |
| `runs` | `repeats` | RR |

Kept: `dataframe`, `details`, `config_ids`, `get` (PP), `best`, `summary`, `plot`, `compare`, `animate`, `save`, `load`, `to_dict`, `to_json`.

**Columns of `dataframe`.** One row for each configuration.

| Today | Suggested | Reading |
|--|--|--|
| `mi_mean` | `estimate_mean` | RR |
| `mi_std` | `estimate_std` | RR |
| `mi_raw_mean` | `estimate_raw_mean` | PP |
| `n_runs` | `n_repeats` | RR |
| `n_zero` | `n_zero_repeats` | RR |
| `n_failed` | `n_failed_repeats` | RR |

Kept: `config_id`, `test_mi_mean`, `p_value`.

**Columns of `repeats`.** One row for each repeat, today `runs`.

| Today | Suggested | Reading |
|--|--|--|
| `run_id` | `repeat_id` | RR |
| `mi` | `estimate` | RR |
| `mi_raw` | `estimate_raw` | PP |
| `raw_train_mi` | `train_mi_raw` | PR |
| `all_mi_negative` | `is_all_negative` | RR |
| `eval_size` | `test_eval_rows` | RR |
| `train_eval_size` | `train_eval_rows` | not read |
| `test_eval_blocks` | `n_test_eval_blocks` | RR |
| `train_eval_blocks` | `n_train_eval_blocks` | not read |
| `test_ceiling_mi` | `test_mi_ceiling` | RR |
| `train_ceiling_mi` | `train_mi_ceiling` | not read |
| `test_saturation` | `test_ceiling_fraction` | RR |
| `train_saturation` | `train_ceiling_fraction` | not read |
| `test_trace_saturated_fraction` | `saturated_epoch_fraction` | RR |
| `pr_eig` | `participation_ratio_eig` | RR |
| `pr_singular` | `participation_ratio_singular` | RR |
| `spectrum` | `embedding_spectrum` | RR |
| `window_retention` | `retained_window_fraction` | RR |
| `band_low` | `band_train_mi_low` | not read. `band_low` was read PP |
| `band_high` | `band_train_mi_high` | not read |

Kept: `config_id`, `train_mi`, `test_mi`, `best_epoch`, `peak_epoch`, `curve_diagnosis`, `band_first_epoch`, `band_last_epoch`, `n_windows_built`, `n_windows_retained`, `device`, `test_mi_history`.

**Keys added by `rigorous=True`.** `estimate_error` and `n_reliable_repeats` are columns of `dataframe`. `n_chunks` and `chunk_id` are columns of `details[config_id]['trainings']`. The others are columns of `repeats`.

| Today | Suggested | Reading |
|--|--|--|
| `mi_error` | `estimate_error` | RR |
| `mi_error_pred` | `estimate_prediction_error` | PR |
| `n_reliable` | `n_reliable_repeats` | RR |
| `linear_region_found` | `is_linear` | RR |
| `enough_gamma_points` | `has_enough_fit_points` | RR |
| `fit_quality_warning` | `has_large_residual` | RR |
| `leverage_warning` | `has_high_leverage` | RR |
| `max_abs_residual` | `max_residual` | RR |
| `loo_intercept_shift` | `leverage` | PP |
| `gamma` | `n_chunks` | PP |
| `gammas_used` | `n_chunks_used` | PP |
| `chunk` | `chunk_id` | RR |
| `chunking_mode` | `chunk_method` | RR |
| `n_tasks_created` | `n_tasks` | not read |
| `zero_rungs` | `n_zero_chunks` | RR |
| `unresolved_rungs` | `n_unresolved_chunks` | RR |

Kept: `slope`, `is_reliable`, `r_squared`.

**Keys of a quantity that combines several terms.** Conditional MI, interaction information and transfer entropy.

| Today | Suggested | Reading |
|--|--|--|
| `component` | `term` | RR |
| `amplification_factor` | `error_amplification` | RR |
| `amplification_factor_yx` | `error_amplification_yx` | RR |
| `i_xypast_yfuture` | `mi_xypast_yfuture` | RR |
| `i_ypast_yfuture` | `mi_ypast_yfuture` | RR |
| `i_yxpast_xfuture` | `mi_yxpast_xfuture` | not read |
| `i_xpast_xfuture` | `mi_xpast_xfuture` | not read |
| `te_yx` | `estimate_yx` | RR |
| `te_yx_raw` | `estimate_yx_raw` | not read |

Kept: `mi_xw_y`, `mi_w_y`, `mi_x_y`, `failed_term`, `directionality_index`, `row_step`, `row_span`.

**Keys of `pairwise` and of `nmi.precision`.**

| Today | Suggested | Reading |
|--|--|--|
| `ch_x` | `channel_x` | RR |
| `ch_y` | `channel_y` | RR |
| `mi_matrix` | `estimate_matrix` | RR |
| `tau` | `corruption_level` | RR |
| `precision_tau` | `precision` | WW |
| `threshold_ratio` | `threshold_fraction` | RR |
| `threshold_value` | `threshold_mi` | RR |
| `precision_thresholds` | `precision_by_threshold` | RR |
| `corrupt_target` | `corrupted_signal` | the name of the setting |

Kept: `lag`, `n_channels`, `baseline_mi`, `corruption_method`.

**Keys of `nmi.dimensionality`, of the embeddings and of the permutation test.**

| Today | Suggested | Reading |
|--|--|--|
| `split_id` | `channel_split_id` | not read. `split_id` was read WW |
| `pr_eig_mean` | `participation_ratio_eig_mean` | not read |
| `pr_singular_mean` | `participation_ratio_singular_mean` | not read |
| `mi_best` | `best_restart_mi` | RR |
| `mi_curve` | `mi_running_max` | RR |
| `plateau` | `plateau_mi` | RR |
| `stopped_early` | `has_stopped_early` | RR |
| `saturation_ratio` | `plateau_fraction` | the name of the setting |
| `spectral_metrics_history` | `embedding_spectrum_history` | RR |
| `embeddings_at_bound` | `embeddings_at_reported_dim` | not read. `embeddings_at_bound` was read WW |

Kept: `embedding_dim`, `dimension_at_most`, `dimension_at_most_std`, `dimension_at_most_per_split`, `embedding_dims`, `reference_dim`, `n_restarts`, `embeddings`, `embeddings_x`, `embeddings_y`, `p_value`, `null_distribution`, `null_distribution_raw` (PP), `config_keys`, `axis_keys` (PP).

**The keys that the readers did not read right.**

- `estimate_raw`, `estimate_raw_mean`, `train_mi_raw` and `null_distribution_raw`. The readers
  read the value before the correction for the finite sample. `_raw` is the value before the
  floor at zero. The pages have to say so. No shorter word was found.
- `precision` (W, W). See the function. `coding_precision` and `coding_precision_by_threshold`
  follow the function.
- `split_id` (W, W). Both readers read the split into training rows and held-out rows.
  `channel_split_id` follows `channel_split_method`.
- `embeddings_at_bound` (W, W). They are the embeddings at the dimension that the split reports.
  `embeddings_at_reported_dim` says so.
- `band_low` (P, P). It is the lower of the two training values at the first and the last epoch
  of the band. The readers read the lower edge of a band of accepted values. `band_train_mi_low`
  and `band_train_mi_high` name the value.
- `leverage` (P, P). Both readers read the textbook leverage of each point. The value is the
  relative shift of the intercept when the fit leaves out the full data. `intercept_shift`, with
  the setting `warn_intercept_shift_above`, is the exact alternative. The owner has accepted
  `warn_leverage_above`, and the key follows it.
- `n_chunks` (P, P) and `n_chunks_used` (P, P). The first is the number of chunks of one row, and
  the second is the list of those numbers that the fit used. The readers gave the right reading
  beside a wrong one. A table with both columns shows the meaning.
- `estimate_prediction_error` (P, R), `get(key)` (P, P) and `axis_keys` (P, P). The readers read
  the gist.

## Suggestions that are more than a name

The first audit listed seven suggestions that change more than a name. This audit adds nine.

| | Suggestion | State |
|--|----|--|
| 1 | `step_size` is always a distance in the unit of `window_size`, and a new `step_fraction` is the fraction. A stream with both is refused. | agreed by the owner on 3 Dec 2026 |
| 2 | The options of an estimator are keywords, as in `nmi.Estimator('ksg', n_neighbors=4)`. | in the first audit, no point raised by the owner |
| 3 | `warn_chunk_rows_below` (today `min_reliable_samples`) moves from `nmi.Training` to `nmi.Rigorous`. | in the first audit, no point raised. Shown again on 4 Dec 2026 with the other moves |
| 4 | One definition for the shortfall of the held-out value. `Training(gap_share=0.5)` warns when the held-out value is below this share of the estimate. `held_out_gap=0.1` of `nmi.dimensionality` warns when it falls short of the training value by more than this share. With the second definition the default of `Training` stays 0.5, and any other value v becomes 1 - v. The two settings keep two names. | in the first audit, changed here: two names in place of one |
| 5 | `ceiling_mi_fraction` of `nmi.dimensionality` and `ceiling_fraction` of `nmi.Training` are both 0.85 and warn near the ceiling of the estimator. `nmi.dimensionality` reads the threshold of `Training`, and one setting is left. | in the first audit, no point raised |
| 6 | The value `'index'` of the channel split goes, and a list in `first_side_channels` selects that split. | changed here. The first audit let `channel_split` take the list. |
| 7 | `n_permutations` is 10 by default, and the call warns below 100. A call that only switches the test on therefore warns about its own default. | open, a detail of point 1 |
| 8 | Repeats are a setting of the run, as in `n_repeats=5`. Today a user writes `sweep_grid={'run_id': range(5)}`, and the pages call the same thing a repeat. | agreed by the owner on 4 Dec 2026 |
| 9 | `set_verbose` goes, and `set_verbosity` takes its levels in lower case. | new |
| 10 | "Off" is the word `'none'`, because `None` means "not set". This repairs `whitening=None`. | new |
| 11 | Two settings move to `nmi.Output` and one pair moves to `nmi.Processing` (see where a reader looks for a setting). | open. The owner asked for more detail on 4 Dec 2026 |
| 12 | The layout of `nmi.Training` becomes a point of its own. | open. The owner asked for more detail on 4 Dec 2026 |
| 13 | The second names of 11 fields in `neural_mi/config.py` go, because a setting has one name everywhere. | agreed by the owner on 4 Dec 2026, with `split_method` |
| 14 | `encoder='pretrained_backbone'` becomes `'backbone'`, `'std'` becomes `'zscore'`, and the values of `curve_diagnosis` lose their spaces. | new |
| 15 | The module `nmi.preprocessing` becomes `nmi.transforms`. | new |
| 16 | The final message and the summary of `nmi.dimensionality` name the next smaller size that was fitted, when the grid skipped sizes below the reading (see the section on the function). | new on 4 Dec 2026 |

Two more observations belong to other points of `README.md`. `window_size` and the step are
written in the settings of each stream, although every stream of a call must share them (point 2,
phase W). The numbers of the default grid of `nmi.dimensionality` are arguments of that function
in `call_forms.py`, and a group of their own is the alternative (point 1).

## Names that no reader has seen

The author changed these names after the last reading, or derived them from a name that was read.
On 4 Dec 2026 the owner agreed to one more reading of the complete list. It runs once the open
names are settled. It costs about as much as the third reading.

- Settings: `max_fit_curvature_t`, `curve_median_window`, `curve_smoothing_sigma`,
  `embedding_whitening_method`, `warn_reference_held_out_shortfall_above`, `n_log_grid_points`,
  `max_reference_fill_fraction`, `reference_refit_factor`, and the new setting `n_repeats`.
- Functions and classes: `coding_precision`, `custom_quantity`, `DifferenceWarning`,
  `nmi.transforms`.
- Values: `'none'`, `'zscore'` for the whitening, `'backbone'`, `'lagged'`, `'column_interleaved'`.
- The 16 keys marked "not read" in the tables above.

The last reading does three more things. It compares `channel_split_method` with
`view_split_method`. It shows the six tuning numbers of `nmi.dimensionality` together with one
paragraph on the procedure. It can repeat the card sort with a group for how the estimate is
read, if the owner wants the layout of `nmi.Training` tested.

## For the session that renames

Nothing is released, so a new name replaces the old one in one pass over the package, the tests,
the tutorials and the pages, and no old name stays. The pass comes after the form of a call is
settled (point 1), because both touch the same lines.

- The map of the settings is `names_readings.jsonl`, with the columns `today` and `final`.
- The map of the keys of a result is the section above. `names_other_readings.jsonl` contains the
  readings.
- `python plan/part2/names_grammar.py` must pass after any change of a name. It stops when a name
  breaks a rule that covers it, when a name has no part that the rules know, and when two
  settings share a name by accident.
- A setting that a later step adds follows the rules of this file as well.
- The field `open` of a line of `names_readings.jsonl` says what the owner has not decided yet
  for that setting, a name or a move. The session acts on a line only when the field is empty.
