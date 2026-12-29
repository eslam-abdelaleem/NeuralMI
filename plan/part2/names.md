# The names of the settings

**Status on 7 Dec 2026.** This file answers point 13 of `README.md`. The owner read the first audit
on 3 Dec 2026, accepted every suggestion that the answer did not mention, and raised five points.
The sections below contain the answers of the author to those points. On 4 Dec 2026 the owner
accepted the rules of a name (see "The fourth answer of the owner"). On the same day the owner
accepted the last open names, the moves between groups, two groups in place of `nmi.Training` and
the names of `nmi.dimensionality` (see "The fifth answer of the owner"). A fourth blind reading then
read every name of this file. The names are decided. Six smaller changes come with them, and the
owner answered them on the same day. The last two questions were how a network of torchvision is
selected and what the module with the transform classes is called. The owner answered both (see "The
eighth answer of the owner"). One small point came up afterwards, the classes of `nmi.models` that
end in `Embedding`. The owner agreed on 4 Dec 2026 that they end in `Encoder` (see "The functions
and the groups"). In the tenth answer the owner accepted a new setting of a continuous stream,
`interpolation_method`, and a new meaning of `gap_factor` (see "The tenth answer of the owner"). The
eleventh answer decided the values of `interpolation_method` (see "The eleventh answer of the
owner"). The twelfth answer decided what becomes of the three coverage settings of a continuous
stream and added one threshold (see "The twelfth answer of the owner"). The thirteenth answer
decided the group of that threshold, the default of the permutation test, a threshold for a call
that trains many networks, and that the six tuning numbers of `nmi.dimensionality` are a group (see
"The thirteenth answer of the owner"). The fourteenth answer decided the threshold of the warning
about few permutations, the name `equalize_rows` and the place of `warn_networks_above`. It rejected
the name of the group of the six tuning numbers and left the default of `padding_value` open (see
"The fourteenth answer of the owner"). In the fifteenth answer (5 Dec 2026) the owner said that the
names of the six tuning numbers mean nothing to a user. In the sixteenth answer (5 Dec 2026) the
owner decided that the six become constants of the module and that the default of `padding_value`
stays 0.0. A spike stream gains a warning threshold and a pad for a spike at the start of a window
(see "The sixteenth answer of the owner"). The owner has not confirmed the names of these two
settings. On 7 Dec 2026 the owner decided how a call describes its signals (see "The eighteenth to
the twentieth answer of the owner"). The group `nmi.Processing` goes. A signal is a plain array or
an object of one of three classes. The window is an argument of the function. Four functions name
their two signals `source` and `target`. No name has changed in the package.

**The result.** A user of the library can write 195 settings. Eleven rules now say how a name is
built, and `names_grammar.py` tests them on every setting. A rule covers 109 of the settings. Today
49 of them follow every rule that covers them. With the names of this file all 109 do. 107 names
change, 72 stay, 16 settings go and 13 are new. The finished library then has 188 different names of
a setting. Two readers who had never seen the library read 131 of the 195 names of today right. Two
other readers read the 195 names that the owner had accepted by then. They read 182 right, and no
name was read wrong by both. Later answers of the owner added 13 names. No reader has seen them.
Readers of the same two kinds read 184 other names: the functions, the values of a setting and the
keys of a result. They read 167 of them right, and none was read wrong by both.

## The five points of the owner

| | The owner asked | The answer in one line | Where |
|--|--|----|--|
| 1 | Should every switch start with `use_`? | Every switch starts with a verb. `use_` is the verb for a switch that turns a part on, and four other verbs say what else a switch does. | The rules of a name |
| 2 | Can more rules, at the start or at the end of a name, make all names consistent? | Yes. A name has up to four parts in one order, and each part comes from a short closed list. | The rules of a name |
| 3 | Should `nmi.Split` say `split_method` in place of `method`? | Yes. A setting has one name everywhere, so the name must make sense without its group. | The rules of a name |
| 4 | Do these rules resolve the names that stayed unclear? | Most of them. Ten names are still not read right by both readers. None is read wrong by both. | Names that stay unclear |
| 5 | What about the rest: the functions, the groups, the values and the keys of a result? | Audited in the last sections. Both readers of the third reading misread five names, among them `precision` and `CombinationWarning`. With the new names no name is read wrong by both readers. | From "Where a reader looks for a setting" on |

## The fourth answer of the owner

On 4 Dec 2026 the owner answered the seven questions that closed the summary of this file.

| | The question | The answer of the owner | State |
|--|----|----|--|
| 1 | The rules of a name, with a verb on every switch and `use_` as one of five verbs | yes | decided |
| 2 | `split_method`, and one name for a setting everywhere | yes | decided |
| 3 | `estimate` as the word for the value of a quantity in a result | yes | decided |
| 4 | `coding_precision`, `DifferenceWarning` and `custom_quantity` | yes to the first two. The owner did not remember what `offset_quantity` is | `custom_quantity` was decided by the fifth answer. "The functions and the groups" describes the function |
| 5 | Repeats as a setting of the run, `n_repeats=5` | yes | decided |
| 6 | The moves of settings between groups, and the layout of `nmi.Training` as a point of its own | the owner asked for more detail | decided by the fifth answer. "Where a reader looks for a setting" contains the detail |
| 7 | One last blind reading once the names are final | yes | done. It is the fourth reading of this file |

With the seventh answer the owner asked three things about `nmi.dimensionality`. What does the
author understand of the function? Should its reference fit be done or written differently, or
does it only need better names? Should a name such as `embedding_dims` start with `n_`? The
section "The function `nmi.dimensionality`" answers them.

## The fifth answer of the owner

On 4 Dec 2026 the owner answered the six questions that were left.

| | The question | The answer of the owner | What follows |
|--|----|----|----|
| 1 | `custom_quantity` in place of `offset_quantity` | yes | decided |
| 2 | Four moves between groups: `save_best_model_path` and `track_train_mi` to `nmi.Output`, the channel names to `nmi.Processing`, `warn_chunk_rows_below` to `nmi.Rigorous` | yes | decided. Since the eighteenth answer the channel names are the setting `channel_names` of each signal |
| 3 | One group or two groups for the 41 settings of `nmi.Training` | two groups | `nmi.Training` keeps 18 settings. The new group `nmi.Evaluation` contains 23 |
| 4 | The understanding of `nmi.dimensionality` and of its reference fit, as the author described it | it is correct | the procedure stays |
| 5 | The names of `nmi.dimensionality` | yes | 17 names. The ceiling threshold leaves the function |
| 6 | The final message of `nmi.dimensionality` names the next smaller size that was fitted | yes | decided |

The fourth reading ran after this answer. It showed every name in the group that the answer
gives it.

## The sixth answer of the owner

Six smaller changes come with the names. The owner answered them on 4 Dec 2026, after the fourth
reading.

| | The change | The answer of the owner | State |
|--|----|----|--|
| 1 | The options of an estimator are keywords, as in `nmi.Estimator('ksg', n_neighbors=4)` | yes | decided |
| 2 | One definition for the two thresholds of the held-out shortfall | The owner asked whether two settings are left or one | decided by the seventh answer: two settings are left, with one definition |
| 3 | The value `'index'` of the channel split goes | yes | decided |
| 4 | `set_verbose` goes, and `set_verbosity` takes lower-case levels | yes | decided |
| 5 | Six values change | The owner asked why `'zscore'` replaces `'std'`, whether the backbone encoder should be `'pretrained'` or stay `'pretrained_backbone'`, and where `'temporal'` is written | decided by the seventh and the eighth answer. The owner raised no point on `'none'`, on `'column_interleaved'` or on the values of `curve_diagnosis` |
| 6 | The module `nmi.preprocessing` becomes `nmi.transforms` | The owner asked why, and noted that the word transforms can carry another meaning | decided by the eighth answer: `nmi.transforms` |

The next two answers closed rows 2, 5 and 6. The replies of the author to the questions of the
owner are at the end of "Suggestions that are more than a name".

## The seventh answer of the owner

On 4 Dec 2026 the owner answered the rows that the sixth answer had left open.

| | The question | The answer of the owner | State |
|--|----|----|--|
| 1 | Two thresholds of the held-out shortfall with one definition | yes | decided |
| 2 | `'zscore'` in place of `'std'` | `'std'` for both settings, as the better known word | decided. `Preprocessing(channel='zscore')` becomes `channel_transform='std'`, and the whitening keeps `'std'` |
| 3 | The backbone encoder: `'pretrained_backbone'` with pretrained weights by default, or `'backbone'` | Neither. The owner asked why a network of torchvision is another kind of encoder than `'cnn'`, and suggested three choices that do not depend on each other: the network, pretrained weights, and an encoder that stays frozen, also for a custom encoder | decided by the eighth answer. The reply of the author is row 17 of "Suggestions that are more than a name" |
| 4 | `'lagged'` in place of `'temporal'` | yes | decided |
| 5 | The module: `nmi.transforms`, or `nmi.preprocessing` as today | The owner asked whether two modules are left or one | decided by the eighth answer. One module is left, under a new name |

## The eighth answer of the owner

On 4 Dec 2026 the owner answered the last three questions about the names.

| | The question | The answer of the owner | What follows |
|--|----|----|----|
| 1 | The encoder as three choices that do not depend on each other: the network, pretrained weights, and an encoder that stays frozen. Both switches are off by default, and a Y side with an encoder of its own has switches of its own | yes | `encoder='resnet18'`, `use_pretrained_weights`, the new `freeze_encoder`, and a `_y` form of both switches. The value `'pretrained_backbone'` and the setting for the name of the network go. The work is step A-11 of `5_api_pages_release.md` |
| 2 | The module with the six transform classes: `nmi.transforms`, or `nmi.preprocessing` as today | `nmi.transforms` | The group `nmi.Preprocessing` and the argument `preprocessing=` stay |
| 3 | The class `ZScore` becomes `Standardize` | yes | One operation has one word: the value `'std'` and the class `Standardize` |

These were the last questions that the author had asked about the names. Rows 15 and 17 of
"Suggestions that are more than a name" contain the detail.

## The tenth answer of the owner

On 4 Dec 2026 the owner answered the questions about how a continuous stream is read (point 2 of
`README.md`). The ninth answer had asked for a comparison first. Three of the four answers touch
a name.

| | The question | The answer of the owner | What follows for the names |
|--|----|----|----|
| 1 | The default reading: recorded samples only, or the line of today | recorded samples only, with a message that names the interpolation when a big drop leaves few samples | The message needs a threshold for "a big drop". The author suggests the one that the library has today, fewer than half of the windows. It is a number in the code today and would become `warn_retained_window_fraction_below` in `nmi.Evaluation`. Below `warn_rows_below` rows the small-sample warning of today would name the drop as well. The eleventh answer agreed to the second (see the next part). The twelfth answer decided the first as well |
| 2 | A hole is a pause longer than `gap_factor` sample periods, with the default 1.5, and a window with a hole is dropped | yes | `gap_factor` keeps its name. It now decides which windows are kept. Today it only feeds a warning, with the default 3.0 |
| 3 | The names `interpolation_method` and `gap_factor` | "yes, feel free to suggest other good options as well to include by default" | `interpolation_method` is a new setting of a continuous stream. Its values are `None`, a name, or a function `f(timestamps, values, target_times)`. The author suggested the names `'linear'`, `'previous'` and `'sinc'`. The eleventh answer decided them (see the next part) |
| 4 | Whether the three coverage settings of a continuous stream go | not understood | `README.md` asks again in plain words. The author suggested then that `min_coverage_fraction` of a continuous stream and `warn_padded_fraction_above` go, and that `warn_bridged_fraction_above` stays as the threshold of the warning about values that an interpolation filled. The next part gives the state after the eleventh answer. The twelfth answer decided the three |

`interpolation_method` follows the rule for a choice of how a step is done. No blind reader has
seen it.

## The eleventh answer of the owner

On 4 Dec 2026 the owner answered the three details that the tenth answer had left open.
`README.md` gives the detail in the part "The eleventh answer".

| | The question | The answer of the owner | What follows for the names |
|--|----|----|----|
| 1 | When the message about dropped windows is a warning | The owner agreed that the small-sample warning names the drop. The author read the answer as a yes to the warning below half of the windows as well. The twelfth answer confirmed this reading | `warn_rows_below` stays the one threshold for few rows. `warn_retained_window_fraction_below` waited for the confirmation. The twelfth answer gave it |
| 2 | Three kinds of interpolation with a name and no fourth | yes | The values of `interpolation_method` are `None`, `'linear'`, `'previous'`, `'sinc'` or a function `f(timestamps, values, target_times)` |
| 3 | Whether the three coverage settings of a continuous stream go | The owner asked back whether a window still needs a recorded part when the user asks for an interpolation | The three stayed marked as open in the record. The author compared the two answers (`README.md`, "The floor on the recorded share of a window") and suggested as before that `min_coverage_fraction` goes for a continuous stream. The suggestions for the other two were unchanged. The twelfth answer decided the three (see the next part) |

## The twelfth answer of the owner

On 4 Dec 2026 the owner decided the details that the eleventh answer had left open. `README.md`
gives the detail in the part "The twelfth answer".

| | The question | The answer of the owner | What follows for the names |
|--|----|----|----|
| 1 | Whether the call warns when fewer than half of the windows are left, with the threshold `warn_retained_window_fraction_below=0.5` | yes | `warn_retained_window_fraction_below` is a new setting. The author placed it beside `warn_rows_below` in `nmi.Evaluation`. The owner agreed to the group in the thirteenth answer |
| 2 | What becomes of the 20 % rule of a continuous stream. A removes it and keeps the warning about filled windows. B keeps it as a default | A | `min_coverage_fraction` goes for a continuous stream and stays a setting of a categorical stream. `warn_bridged_fraction_above` stays |
| 3 | Whether the warning about zeros outside the recording goes (`padded_share`) | "yes, does this apply to spikes as well? as for spikes we pad things. if not, then it goes away no problem" | The setting goes. It acts on a continuous stream only (`PROCESSOR_DEFAULTS`, defaults.py, and `ContinuousWindowDataset`, data/temporal.py). The padding of a spike stream is another thing and stays. `padding_value` (today `no_spike_value`) fills the empty slots of a window. `max_spikes_per_window` limits the number of the slots |

The counts of this file change with the answer. 117 names change, 74 stay, four settings go and
seven are new. The library keeps 198 settings. A rule covers 123 of the settings of today.
`padded_share` was one of the 23 thresholds of today that only warn. With the new threshold the
library has 23 of them after the renaming. The readings showed `warn_padded_fraction_above`.
Their numbers in this file count that name. No reader has seen
`warn_retained_window_fraction_below`.

## The thirteenth answer of the owner

On 4 Dec 2026 the owner answered thirteen small points. `README.md` gives the answer in the part
"The thirteenth answer". Six of the points are about a setting.

| | The point | The answer of the owner | What follows for the names |
|--|----|----|----|
| 1 | The group of `warn_retained_window_fraction_below` | `nmi.Evaluation`, as suggested | The record has no open text for the setting any more |
| 2 | The default of the permutation test, 10 today | 25 | `n_permutations` keeps its name. `warn_permutations_below` is 100 today, so a call with the new default would warn about its own default. The author suggested 20, and the owner agreed in the fourteenth answer |
| 3 | A warning for a call that trains very many networks | `warn_networks_above`, with the default 100 | A new setting. The author makes it an argument of every function beside `n_workers`. The owner agreed in the fourteenth answer |
| 4 | `equalize_n` of the lag analysis | It stays and becomes an option of every sweep that changes the number of rows | The setting needs a new name, because `n` does not say what is counted. The author suggested `equalize_rows`, a switch with a verb of its own. The owner agreed in the fourteenth answer |
| 5 | The six tuning numbers of `nmi.dimensionality` | A group of their own | The six names stay. The group needs a name. The author suggested `default_grid=nmi.DefaultGrid(...)`. The owner rejected the name in the fourteenth answer. In the sixteenth answer the owner decided that the six are constants, so no group is needed |
| 6 | The two flips of an image, `random_flip_h` and `random_flip_v` | renamed, as suggested | `random_flip_h` flips an image top to bottom and becomes `random_flip_vertical`. `random_flip_v` flips it left to right and becomes `random_flip_horizontal`. The record of the settings does not contain the two names. W-10 renames them |

The counts of this file did not change with this answer. The record gained
`warn_networks_above` and `equalize_rows` with the fourteenth answer.

One more detail is about a default. A spike at the start of a window is stored as 0.0. This is also
the default of `padding_value` (today `no_spike_value`), so the spike reads as an empty slot. The
author suggested a default that no spike time of a window can have, such as -1. In the fourteenth
answer the owner said that -1 was tried before and may bias the estimate. The default was open after
that answer. In the sixteenth answer the owner decided that it stays 0.0 (see "The sixteenth answer
of the owner").

## The fourteenth answer of the owner

On 4 Dec 2026 the owner answered the details that followed from the thirteenth answer.
`README.md` gives the answer in the part "The fourteenth answer". Six of its points are about a
setting. The answer starts with "For the 6 small points, if i didn't mention i agree", so the
points that it does not mention are decided as the author suggested.

| | The point | The answer of the owner | What follows for the names |
|--|----|----|----|
| 1 | The default of `warn_permutations_below` | not mentioned, so agreed | The default is 20. The record has no open text for the setting any more |
| 2 | The name `equalize_rows` | not mentioned, so agreed | A new setting of every function, beside `sweep_grid`. It replaces `Lag(equalize_n=...)`. `names_grammar.py` knows the verb `equalize_` |
| 3 | The place of `warn_networks_above` | not mentioned, so agreed | A new setting of every function, beside `n_workers` |
| 4 | The group of the six tuning numbers of `nmi.dimensionality` | "I don't like default grid, i though it'd would be a dimensionality object like when we have nmi.Estimator for example. i feel that now this is not thought properly, let's see what's the best organization here" | The name `DefaultGrid` is rejected. How the settings of the function are organised is open. `README.md` compares four ways to organise them in the part "The settings of `nmi.dimensionality`". The six names stay. Until the owner has decided, the six are arguments of the function in the record. The owner decided in the sixteenth answer that the six are constants |
| 5 | The default of `padding_value` | "at some point we tried the -1, but i think it can introduce biases and issues in the estimation itself. so not sure what's the best way here, other thoughts?" | open after this answer. `README.md` compares six ways to store a window in the part "A spike at the start of a window", with the measurements of `established/spike_at_window_start.py`. The owner decided in the sixteenth answer that the default stays 0.0 |
| 6 | `pairwise` for a quantity that depends on the order of its two signals | "On pairwise, A is good" | `both_directions` keeps its name and gains a second use. With `pairwise` it adds the other half of the matrix (A-03) |

The counts of this file change with the answer. 117 names change, 74 stay, four settings go and nine
are new. The library then has 200 settings. No reader has seen `equalize_rows` and
`warn_networks_above`. The sixteenth answer changed the counts again (see the next section).

## The sixteenth answer of the owner

On 5 Dec 2026 the owner answered six questions. `README.md` gives the answer in the part "The
sixteenth answer". Three of its points are about a setting. With them the owner decided the two
points that the fourteenth answer had left open. The fifteenth answer (5 Dec 2026) came between
these two answers. In it the owner said that the names of the six tuning numbers mean nothing to a
user. The owner also asked for a warning about a spike at the start of a window, together with an
option that the warning names. The owner decided no name in that answer.

| | The point | The answer of the owner | What follows for the names |
|--|----|----|----|
| 1 | Which option the warning about a spike at the start of a window names: the pad, `padding_value=-1.0`, or the pad as the default | "both are options to choose from, i'd go with pad as the one the warning shows. nothing defaults to one of the options" | `padding_value` keeps the default 0.0. The record has no open text for it any more. A spike stream gains two settings (W-11). `warn_window_start_spike_fraction_above` is the threshold of the warning. `start_pad_fraction` is the pad that the warning names, with the default 0.0 |
| 2 | Whether the warning fires above 1% of the spikes of a stream | "yes" | The default of `warn_window_start_spike_fraction_above` is 0.01 |
| 3 | Whether the six tuning numbers of `nmi.dimensionality` become constants or stay settings in an object | "agree with your suggestion as constants" | Six settings go: `grid_reach`, `grid_small`, `grid_medium`, `grid_points`, `reference_fill` and `refit_reach`. The six names that the owner had accepted for them in the fifth answer are no names of a setting any more. The function has 11 settings (A-12) |

**Two names that the owner has not confirmed.** The author built
`warn_window_start_spike_fraction_above` and `start_pad_fraction` by the rules of this file. The
question about the threshold, the two example calls and the draft of the warning showed both names
to the owner. The owner answered the questions and did not remark on the names, so both count as
assumed. Each has an open text in the record. `names_grammar.py` prints the two texts.

- `warn_window_start_spike_fraction_above` is a threshold that only warns, so it starts with `warn_`
  and ends in `_above`. Its middle says what the library counts. It is the fraction of the spikes of
  a stream that are exactly at the start of their window.
- `start_pad_fraction` is a share between 0 and 1, so it ends in `_fraction`. A slot of a window
  then contains the time of its spike since the start of the window plus this fraction of the window
  size.

The counts of this file change with the answer. 111 names change, 74 stay, ten settings go and
eleven are new. The library then has 196 settings. A rule covers 117 of the settings of today. No
reader has seen the two new names. The answers of 7 Dec 2026 changed the counts again (see the next
section).

## The eighteenth to the twentieth answer of the owner

On 7 Dec 2026 the owner decided how a call describes its signals. `README.md` gives the three
answers in the parts "The eighteenth answer", "The nineteenth answer" and "The twentieth answer".
`signals.md` describes the form. Four points of the answers are about a name. The seventeenth answer
(5 Dec 2026) decided no name.

| | The point | The answer of the owner | What follows for the names |
|--|----|----|----|
| 1 | Where a call describes its signals: in the group `nmi.Processing`, or on each signal, with the window as an argument of the function | "Agree on C" | The group `nmi.Processing` goes. A signal is a plain array or an object of a class that contains the data and their description. The six settings for the kind and for the settings of a stream have no name any more. The class says the kind. The settings of a stream are the arguments of the class. `timestamps_x`, `timestamps_y` and `timestamps_w` become the one setting `timestamps`. `channel_names_x` and `channel_names_y` become the one setting `channel_names`. `window_size`, `step_size` and `step_fraction` keep their names and are arguments of the five functions that cut windows |
| 2 | The three functions for plain MI | "All are the same thing with window size as an option, agree" | `instantaneous_mi` and `block_mi` go. Plain MI is `nmi.mi`, with `window_size`. The library has twelve quantity functions. With `nmi.dimensionality` and `nmi.coding_precision`, 14 functions estimate |
| 3 | The names of the three classes | "all works, except something that i might have not got about c". Point c is the message for spike times without a description, and the names were another point | `nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical` are decided |
| 4 | How a function with a direction takes its two signals | "yes" to the two required keywords | `source` and `target` are new. Four functions take them: `transfer_entropy`, `conditional_transfer_entropy`, `directed_information_rate` and `cross_predictive_information` |

**The keys of a directed result.** Seven keys of a result named a signal as `x` or `y` in the fourth
reading, as in `estimate_yx`. A call of the four functions names its signals `source` and `target`,
so the result uses the same two words. The author suggested the seven names together with the two
keywords. The owner said yes to that form and did not remark on the seven names, so they count as
assumed. No reader has read them. The section "The keys of a result" lists them.

**The answer to a name in the wrong place.** In the twentieth answer the owner asked whether the
message for a name in the wrong place says where the name belongs, and whether it does so for every
input. `README.md` states the one rule that answers this ("One answer for a name that a place does
not have"). The owner confirmed the rule in the twenty-first answer. The rule changes no name. It
uses the record of this file. `call_forms.py` reads from `names_readings.jsonl` which place has each
name.

**The counts of this file change with the answers.** 107 names change, 72 stay, 16 settings go and
13 are new. The 192 lines of the record with a name after the renaming contain 188 different names.
Three names are written in more than one line of the record: `window_size` in two, `timestamps` in
three and `channel_names` in two. A rule covers 109 of the settings of today. Eight settings left
the rules. They ended in a side or in `_params` because the group had one field for each signal. No
reader has seen `timestamps`, `channel_names`, `source` and `target`. Both readers of the fourth
reading had read right each of the eleven names that went.

## The rules of a name

**A name has up to four parts in one order.** The role comes first, then the thing, then the unit,
then the side.

| Role | Thing | Unit | Side | The name |
|--|--|--|--|--|
| `warn_` | `bridged` | `_fraction_above` | | `warn_bridged_fraction_above` |
| `max_` | `eval` | `_rows` | | `max_eval_rows` |
| `use_` | `linear_path` | | | `use_linear_path` |
| `n_` | `layers` | | `_head` | `n_layers_head` |
| | `reconstruction` | `_weight` | `_x` | `reconstruction_weight_x` |
| | `encoder` | | `_y` | `encoder_y` |

A reader who knows the three lists below can tell what kind of setting a name is before reading
its documentation.

**The role is the first word.** It says what kind of setting this is. 82 of the 188 names start with
a role. Today 38 of the 195 do.

| First word | The setting is | Settings | Examples |
|--|----|--|--|
| `n_` | a number of things that the call makes or has | 13 | `n_permutations`, `n_chunks`, `n_layers`, `n_neighbors` |
| `min_`, `max_` | a limit that the call enforces. A change of it changes the result. | 12 | `max_epochs`, `min_fit_points`, `max_gradient_norm` |
| `warn_` | a threshold that only makes the library speak. A change of it changes no number. The name ends in `_above` or `_below`. | 25 | `warn_rows_below`, `warn_ceiling_fraction_above` |
| `use_` | a switch that turns a part of the model or of the training on | 13 | `use_bias`, `use_decoder`, `use_mixed_precision` |
| `drop_` | a switch that removes data | 2 | `drop_empty_windows`, `drop_bursty_neurons` |
| `return_` | a switch that adds something to the result | 3 | `return_embeddings` |
| `track_` | a switch that records something at every epoch | 3 | `track_train_mi`, `track_embeddings` |
| `show_` | a switch that prints | 1 | `show_progress` |
| `save_` | something that is written to disk | 1 | `save_best_model_path` |
| `custom_` | an object of the user that replaces a part | 3 | `custom_encoder`, `custom_critic` |

Six more switches have a verb of their own: `gaussianize`, `rotate_each_epoch`,
`convert_counts_to_rates`, `freeze_encoder`, `freeze_encoder_y` and `equalize_rows`.

**The unit is the last word before the side.** It says what kind of value this is. 120 names end in
a unit.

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

**The side is the last word.** `_x` and `_y` name the signal, and `_head` names the head of the
hybrid critic. 17 names end in a side: 16 settings of `nmi.Model` and of `nmi.Training`, and
`half_window_x` of `nmi.mi_rate`. The description of a signal has no side since the eighteenth
answer of the owner. Its settings are the arguments of the class of the signal, as in
`nmi.Continuous(lfp, timestamps=t)`. Today the side stands first in six settings of `nmi.Processing`
(`x_params`, `x_time`), in the middle of `lr_head_multiplier`, and last everywhere else.

**A name without a role and without a unit is the thing itself.** 27 names are of this kind. They
are a part that is chosen by its name (`encoder`, `critic`, `optimizer`, `scheduler`, `activation`),
a term that every user of the field knows (`dropout`, `patience`, `seed`, `stride`, `lag`,
`timestamps`), or an argument that says what the function estimates (`given`, `source`, `target`,
`pairwise`, `both_directions`, `rigorous`, `permutation`).

**What the rules change.** `names_grammar.py` counts, for each rule, the settings that the rule
covers and the names that follow it.

| Rule | Settings that it covers | Follow it today | Follow it after |
|----|--|--|--|
| A switch starts with a verb | 24 | 12 | 24 |
| A number of things that the call makes or has starts with `n_` | 12 | 9 | 12 |
| A limit that the call enforces starts with `min_` or `max_` | 12 | 7 | 12 |
| A threshold that only warns is `warn_..._above` or `warn_..._below` | 22 | 0 | 22 |
| A share between 0 and 1 ends in `_fraction` | 11 | 5 | 11 |
| "This many times something" ends in `_factor` | 3 | 0 | 3 |
| A choice of how a step is done ends in `_method` or `_transform` | 11 | 2 | 11 |
| The signal or the part that a setting belongs to comes last | 15 | 13 | 15 |
| A request for more output starts with `return_`, `track_` or `save_` | 7 | 6 | 7 |
| A dict that is passed on to a part ends in `_params` | 5 | 5 | 5 |
| An object of the user that replaces a part starts with `custom_` | 3 | 3 | 3 |

The table counts the settings of today. The 13 new settings follow their rules as well. `n_repeats`
starts with `n_`. `step_fraction` and `start_pad_fraction` end in `_fraction`.
`interpolation_method` ends in `_method`. The three new thresholds start with `warn_` and end in
`_above` or `_below`. The four new switches start with a verb. Two of them end in the side `_y`.
`source` and `target` are plain things.

Today one idea is written with many words. A share ends in `_fraction`, `_improvement`, `_ratio`,
`_share` or `_shift`. A factor ends in `_multiple` or `_multiplier`. A choice of a method ends in
ten different words. A switch starts with 18 different first words today. After, the 28 switches
start with 10. Four settings start with `min_` or `max_` today and only warn (`min_permutations`,
`max_encoding_width`, `min_reliable_samples`, `max_tied_share`). Two start with `n_` and are no
number of things that the call makes (`n_seconds`, `n_epochs`). 74 names of today have no role and
no unit and are no plain thing. None is left after.

**Should every switch start with `use_`?** The owner asked this as point 1. The rule is a verb
for every switch, with `use_` as one of five verbs. The owner accepted it on 4 Dec 2026.

- `use_` fits a switch that turns a part on, and 13 switches take it. Seven of them have no verb
  today: `bias`, `bidirectional`, `linear_path`, `zero_start`, `shared_encoder`, `pretrained` and
  `input_scaling`. One is new, `use_pretrained_weights_y`.
- `use_` does not fit a switch that removes data, adds an output, records a value or prints.
  `use_drop_empty_windows` and `use_return_embeddings` read worse than the names of today. Those
  nine switches start with the verb of what they do: `drop_`, `return_`, `track_` or `show_`.
- Three switches name a transformation with a verb of its own and keep it (`gaussianize`,
  `rotate_each_epoch`, `convert_counts_to_rates`). The new switch `freeze_encoder` has a verb of
  its own as well. Freeze is the word of the field for weights that are not trained, and
  `use_frozen_encoder` says the same with more words.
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
and in the fourth reading both readers read every `use_` name right.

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
`split_method`. The answer is yes, for a reason that reaches further than this one name.
Today a setting has two names. In `nmi.Split(mode='blocked')` the field is `mode`. In
`sweep_grid={'split_mode': [...]}`, in the engine and in the columns of a result it is
`split_mode`. `neural_mi/config.py` contains this second name for 11 fields of the groups, and
the order of its parts differs between them (`processor_type_x` and `w_processor_type`). A
twelfth is `bidirectional_te`, for a field of the class `Transfer`. That class goes (A-02), and
N-02 removes the second name.

The rule is that the name of the field is also the key of a sweep, the column of a result and the
word in a message. A name must therefore make sense without its group. `method` does not, and
`split_method` does. Both readers read `split_method` right, with high confidence. The repeated word
in `nmi.Split(split_method='blocked')` is the price. The same rule gives `split_gap_fraction`. It
also removes the second names from `config.py`. The name of the estimator is the one field that is
written without a keyword, as in `nmi.Estimator('ksg')`, and a sweep calls it `estimator`.

**One idea, one word.** The same thing has one word in every name, in every key of a result and on
the pages.

| The idea | The word | Words of today |
|--|--|--|
| a share between 0 and 1 | fraction | share, ratio, fraction |
| "this many times something" | factor | multiple, multiplier, band |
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

`stride` and `step_size` stay two words. `step_size` is the distance between two windows of a
function that cuts windows, in the unit of `window_size`. `stride` counts the time steps between two
rows of a function over time. No function takes both (`OWN` in `call_forms.py`).

## How the names were read

1. **The list.** Every setting of `reference/PARAMETERS.md` and every argument of the functions of
   `call_forms.py`. These are 195 names in 15 groups, and in 16 groups once `nmi.Evaluation` exists.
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
   engineer, and the arrows go from the first reading to the fourth.
4. **Four readings.** The first showed the names of today. The second showed the names that the
   author suggested after the first. The third showed the names under the rules of this file. The
   fourth showed the names that the owner accepted, each in its group after the fifth answer. A
   name that did not change between two readings was read again, and the author compared the two
   guesses.

The test has limits. The readers are language models and no users of the library. The author
judged the guesses. The two readers of one reading often gave nearly the same words, so two
readings count for less than two people. A name that both readers read wrong is a strong sign that
it misleads. A name that both read right can still mislead a person.

`names_readings.jsonl` contains one line for each setting: the name of today, the name after the
renaming (`final`), the name shown in each reading, the four verdicts, the eight guesses, the rules
that cover the setting and the place that it moves to (`moves_to`). The place is a group, a class of
a signal or "a quantity function". A setting of a signal that two or three classes have lists each
of them. `names_other_readings.jsonl` contains the readings of the functions, the values and the
keys of a result, the groups that the readers chose for each setting, and the matching task on
`nmi.dimensionality`.

## What the four readings showed

| | First reading, the names of today | Second reading, the first suggestions | Third reading, the names under the rules | Fourth reading, the accepted names |
|--|--|--|--|--|
| read right by both readers | 131 | 177 | 179 | 182 |
| in between | 43 | 15 | 14 | 13 |
| read wrong by both readers | 21 | 3 | 2 | 0 |

Each column counts 195 names. The second and the third list contain `step_fraction` and leave out
`params` of `nmi.Estimator`. The fourth list also contains `n_repeats` and leaves out the ceiling
threshold of `nmi.dimensionality`.

The eighth answer of the owner came after the fourth reading. It removes `backbone`, one of the 182
names that both readers read right, and adds three switches that no reader saw. The tenth answer
adds `interpolation_method`. The twelfth answer removes `warn_padded_fraction_above` and adds
`warn_retained_window_fraction_below`. Both readers had read the removed name right. The fourteenth
answer adds `equalize_rows` and `warn_networks_above`. The sixteenth answer removes the six tuning
numbers of `nmi.dimensionality` and adds two settings of a spike stream. Both readers had read three
of the six names right. The other three were in between. The eighteenth answer removes eleven names
that both readers had read right. They are the six names for the kind and for the settings of a
stream and the five names with a side for the time stamps and for the channel names. The answer adds
`timestamps` and `channel_names`. The nineteenth answer adds `source` and `target`. Of the 188
different names after, both readers read 165 right, ten are in between and 13 were not read. The
paragraphs below report the readings as they were, so they contain the names that went.

**From the second reading to the third.** The rules changed 63 names after the second reading.
The third reading shows that the rules did not cost what the second reading had gained. Eight
names were read better than in the second reading and two were read worse.

- Better: `max_small_grid_dim`, `max_medium_grid_dim`, `threshold_fraction`, `channel_transform`,
  `flat_top_change_fraction`, `too_fast_fall_epochs`, `warn_error_amplification_above` and
  `whitening_method`.
- Worse: `warn_reference_shortfall_above` and `warn_constant_fraction_above`. Each one replaced a
  name that two settings would have shared. Both are discussed under the names that stay unclear.

**From the third reading to the fourth.** After the third reading the author changed eight names
and added `n_repeats`. The fourth reading is the first that showed these nine names.

- Both readers read seven of them right: `n_repeats`, `max_fit_curvature_t`, `n_log_grid_points`,
  `curve_median_window`, `curve_smoothing_sigma`, `embedding_whitening_method` and
  `warn_reference_held_out_shortfall_above`. The last one replaces a name that one reader of the
  third reading had read wrong.
- Both readers read `max_reference_fill_fraction` and `reference_refit_factor` partly right. They
  replace the two names that both readers of the third reading had read wrong.

The fourth reading showed two more names in another form, `view_split_method` and
`n_view_splits`. Both readers read them right, as both readers of the third reading had read
`channel_split_method` and `n_channel_splits`. The section on `nmi.dimensionality` says why the
`channel` form stays.

The other 184 names were the same in the third and in the fourth reading. Two new readers gave
180 of them the same verdict. `max_failed_fraction` and `max_medium_grid_dim` went from one
partly right guess to two right ones. `grid_reach_factor` went from two partly right guesses to
one. For `reference_dim` the partly right guess came from the other reader.

## The names, group by group

"Why" gives the rule or the misreading behind a new name. "Readings" gives the verdicts of the
four readings in order.

### Arguments of a quantity function

17 settings. 2 change. Five settings are new: `n_repeats`, `equalize_rows`, `warn_networks_above`,
`source` and `target`. Since the eighteenth answer `step_size` and `step_fraction` are arguments of
a function as well. The record lists both under the continuous stream.

| Today | After | Why | Readings |
|--|--|----|--|
| `half_width` | `half_window_x` | It is the window of X. It reaches this many steps to each side of the present. The signal comes last. | PP → RR → RR → RR |
| `bidirectional` | `both_directions` | `nmi.Model` has a `bidirectional` for another thing, a GRU or an LSTM that reads a sequence both ways. | RR → RR → RR → RR |
| new | `n_repeats` | The number of times that each configuration is run. Today a user writes `sweep_grid={'run_id': range(5)}`, and the pages call the same thing a repeat. | RR |
| new | `equalize_rows` | A switch with a verb of its own. It is an option of every sweep that changes the number of rows. It replaces `Lag(equalize_n=...)` (the thirteenth and the fourteenth answer). | not read |
| new | `warn_networks_above` | A threshold that only warns. It is the threshold of the warning for a call that trains very many networks, with the default 100 (the thirteenth and the fourteenth answer). | not read |
| new | `source` | The signal whose past is read. It is a required keyword of the four functions with a direction (the nineteenth answer). | not read |
| new | `target` | The signal that is predicted. It is a required keyword of the same four functions. | not read |

Kept, read right by both readers: `given`, `history_window`, `future_window`, `window_size`, `stride`, `lag`, `pairwise`, `sweep_grid`, `rigorous`, `permutation`, `n_workers`, `seed`, `device`, `verbose`, `show_progress`.

`window_size` is the window of a call since the eighteenth answer. `nmi.mi(x, y, window_size=10)` is
the `block_mi` of today. Five functions take it: `mi`, `conditional_mi`, `interaction_information`,
`dimensionality` and `coding_precision`.

### `nmi.Permutation`

4 settings. 3 change.

| Today | After | Why | Readings |
|--|--|----|--|
| `shuffle` | `shuffle_method` | A choice of how a step is done ends in `_method`. | RR → RR → RR → RR |
| `min_shift` | `min_shift_fraction` | It is a fraction of the length of the recording. The readers could not tell the unit. | PP → RR → RR → RR |
| `min_permutations` | `warn_permutations_below` | It only sets when the call warns. The readers took it for a number that the test requires. | PP → RR → RR → RR |

Kept, read right by both readers: `n_permutations`.

### `nmi.Rigorous`

8 settings. 7 change.

| Today | After | Why | Readings |
|--|--|----|--|
| `gamma_range` | `n_chunks` | Both readers took γ for a fraction of the data. It is the number of chunks that the data are cut into. | WW → RR → RR → RR |
| `curvature_t_threshold` | `max_fit_curvature_t` | It is a limit that the call enforces. A ladder above it counts as curved. The last word is the unit, a t-statistic. | RR → RR → RR → RR |
| `min_gamma_points` | `min_fit_points` | It follows `n_chunks`. It is the fewest points that the fit may use. | PP → RR → RR → RR |
| `residual_threshold` | `warn_residual_above` | It only sets a warning. The readers believed that the fit is rejected above it. | PP → RR → RR → RR |
| `leverage_threshold` | `warn_leverage_above` | It only sets a warning. The readers believed that points are removed above it. | PP → RR → RR → RR |
| `left_out_share` | `max_failed_fraction` | Both readers took it for the share of the data that a subsample leaves out. It is the share of failed runs at which one number of chunks is left out of the fit. | WW → RP → RP → RR |
| `temporal_chunking` | `chunk_method` | A switch whose `False` selects another way is a choice. The values become `'blocked'` and `'random'`, the words of `split_method`, and `None` still lets the call choose. | RR → RR → RR → RR |

Kept, read right by both readers: `confidence_level`.

### Arguments of `nmi.dimensionality`

18 settings. 7 change. 7 go: `ceiling_mi_fraction` and the six tuning numbers.

| Today | After | Why | Readings |
|--|--|----|--|
| `saturation_ratio` | `plateau_fraction` | It is a fraction of the plateau. `Training` uses the word saturation for another thing. | RP → RR → RR → RR |
| `split_method` | `channel_split_method` | It says how x is divided into two views, by its channels in the default and in most uses. `split=nmi.Split(...)` in the same call divides the rows. A choice ends in `_method`. | RR → RR → RR → RR ‡ |
| `n_splits` | `n_channel_splits` | As `channel_split_method`. | RR → RR → RR → RR ‡ |
| `lag` | `temporal_lag` | It is read only with the temporal split. `lag` of `nmi.mi` is the delay between two signals and may be a list. | WW → RR → RR → RR |
| `channel_indices_x` | `first_side_channels` | Both readers were sure that it selects the channels of X that the call uses. It names the channels of the first of the two sides. | WW → RR → RR → RR |
| `grid_reach` | goes | The six tuning numbers become constants of the module (the owner, sixteenth answer). The default grid ends at this many times the participation ratio. The last two readings showed the name `grid_reach_factor`. | PP → PP → PP → RP |
| `grid_small` | goes | As `grid_reach`. The default grid contains every size up to this value when its reach is at most this value. The last two readings showed the name `max_small_grid_dim`. | WW → PP → RR → RR |
| `grid_medium` | goes | As `grid_small`. The last two readings showed the name `max_medium_grid_dim`. | WW → PP → RP → RR |
| `grid_points` | goes | As `grid_reach`. It is the number of sizes of a grid on a log scale. The default grid above the value of `grid_medium` uses it, and so does the extension of a grid. The last reading showed the name `n_log_grid_points`. | PP → RR → RR → RR |
| `reference_fill` | goes | As `grid_reach`. When the default grid would end above this share of the size of the reference, the reference is fitted again. Both readers took `refit_fill_fraction` for a setting of a grid that is filled again. The last reading showed the name `max_reference_fill_fraction`. | WW → WW → WW → PP |
| `refit_reach` | goes | As `grid_reach`. The reference that is fitted again has this many times the participation ratio. Both readers took `refit_reach_factor` for the reach of a grid. The last reading showed the name `reference_refit_factor`. | WW → WW → WW → PP |
| `restart_spread` | `warn_restart_spread_above` | It only sets when the call warns. | PP → RR → RR → RR |
| `held_out_gap` | `warn_reference_held_out_shortfall_above` | It only sets when the call warns. Both readers took the gap for a stretch of time between training rows and test rows. It concerns the reference fit. Its default (0.1) differs from the one of `warn_held_out_shortfall_above` (0.5), so the two cannot share a name. | WW → RR → PW → RR |
| `ceiling_mi_fraction` | goes | It only sets when the call warns, and `nmi.Evaluation` has the same threshold with the same default (0.85). The function reads `warn_ceiling_fraction_above` of `nmi.Evaluation`, and one setting is left. | WW → RR → RR |

‡ The fourth reading showed `view_split_method` in place of `channel_split_method`, to compare the two forms.

‡ The fourth reading showed `n_view_splits` in place of `n_channel_splits`, to compare the two forms.

Kept, with a note:

- `reference_dim` (RP → RP → RP → PR). In each reading one reader read it as the reference of a comparison. No shorter name says that it is the size of the first, large fit.

Kept, read right by both readers: `embedding_dims`, `n_restarts`, `confirm_steps`. The default of
`embedding_dims` and of `reference_dim` is written `'auto'` after the sixteenth answer (A-12).

The section "The function `nmi.dimensionality`" describes the procedure that these settings tune.

### Arguments of `nmi.coding_precision`, today `nmi.precision`

5 settings. 4 change.

| Today | After | Why | Readings |
|--|--|----|--|
| `tau_grid` | `corruption_levels` | τ is a symbol. `corruption_method` already has the word. | RR → RR → RR → RR |
| `corrupt_target` | `corrupted_signal` | A setting that names a thing is a noun. The value is `'x'`, `'y'` or `'both'`. One reader took the word target for the signal y. | RW → RR → RR → RR |
| `n_noise_samples` | `n_noise_draws` | A sample is one time point of a recording. These are draws of the noise. | RR → RR → RR → RR |
| `threshold_ratio` | `threshold_fraction` | One word for a share. `baseline_fraction` was shown to the readers and read worse than the name of today. | RR → PP → RR → RR |

Kept, read right by both readers: `corruption_method`.

### `nmi.Processing`

9 settings. The group goes with the eighteenth answer of the owner. Six of its settings then have no
name. The other three become one setting of a signal.

| Today | After | Why | Readings |
|--|--|----|--|
| `x`, `y`, `w` | no name | The kind of a signal is the class of its object: `nmi.Continuous`, `nmi.Spikes` or `nmi.Categorical`. A plain array needs no kind. | RR → RR → RR → RR each |
| `x_params`, `y_params`, `w_params` | no name | The settings of a signal are the arguments of its class, as in `nmi.Spikes(spike_times, bin_size=0.01)`. | RR → RR → RR → RR each |
| `x_time`, `y_time`, `w_time` | `timestamps` | The value is the list of the time stamps of the samples. It is a setting of `nmi.Continuous` and of `nmi.Categorical`. A setting of a signal has no side. | RR → RR → RR → RR each. `timestamps` was not read |

The third and the fourth reading showed nine names with a side for this group: `processor_x`,
`processor_params_x` and `timestamps_x`, and the same three for `y` and for `w`. The owner had
accepted them on 4 Dec 2026. They fitted the shape of today, one kind and one dict of settings for
each signal. `signals.md` lists where each setting of a stream is written in the finished library.

### Settings of a continuous stream

8 settings. 3 change and `padded_share` goes. `min_coverage_fraction` goes for a continuous stream
and stays for a categorical one. `step_fraction` and `interpolation_method` are new. Since the
eighteenth answer the settings of a continuous stream are the arguments of `nmi.Continuous`,
together with `timestamps` and `channel_names`. `window_size`, `step_size` and `step_fraction` are
arguments of the function.

| Today | After | Why | Readings |
|--|--|----|--|
| `period_tolerance` | `warn_period_deviation_above` | It only sets when the call warns. The median interval sets the period either way. | PP → RR → RR → RR |
| `padded_share` | goes | A window that reaches outside the recording is dropped, so the library writes no zeros that the warning could count (the owner, twelfth answer). The readings showed the name `warn_padded_fraction_above`. | PP → RR → RR → RR |
| `gap_multiple` | `gap_factor` | "This many times something" ends in `_factor`. It counts median periods. | RR → RR → RR → RR |
| `bridged_share` | `warn_bridged_fraction_above` | It only sets when the call warns. The first readers took `bridged_share` for a limit. | PP → RR → RR → RR |
| new | `step_fraction` | A step as a fraction of a window. Today `step_size` has this reading for a value below 1. | RR → RR → RR |
| new | `interpolation_method` | A choice of how a step is done ends in `_method`. The step is the reading of a value between two samples or across a pause. | not read |

After the tenth answer of the owner a window of a continuous stream contains recorded samples
only. `gap_factor` then says how long a pause may be before it is a hole, with the default 1.5,
and a window with a hole is dropped. The twelfth answer decided what becomes of the three
coverage settings (see "The twelfth answer of the owner"). `min_coverage_fraction` goes for a
continuous stream and stays a setting of a categorical stream. `padded_share` goes.
`warn_bridged_fraction_above` stays. It is the threshold of the warning about a kept window of
which an interpolation filled more than this fraction. The number of settings did not change
with that answer, because `warn_retained_window_fraction_below` of `nmi.Evaluation` is new.

Kept, with a note:

- `step_size` (PP → RR → RR → RR). The name is right. A value below 1 had a second reading, and `step_fraction` now takes it.

Kept, read right by both readers: `window_size`, `sample_rate`. Both readers also read
`min_coverage_fraction` right. It stays a setting of a categorical stream.

### Settings of a spike stream

8 settings. 5 change. `warn_window_start_spike_fraction_above` and `start_pad_fraction` are new.
Since the eighteenth answer the settings of a spike stream are the arguments of `nmi.Spikes`,
together with `channel_names`.

| Today | After | Why | Readings |
|--|--|----|--|
| `normalize_bins` | `convert_counts_to_rates` | A switch starts with a verb. The readers could not tell what the bins are normalised by. | PP → RR → RR → RR |
| `no_spike_value` | `padding_value` | Both readers took it for the value of a bin without spikes. It fills the empty slots of a window of spike times. | PP → RR → RR → RR |
| `n_seconds` | `duration` | `n_` is for a number of things that the call makes. This is the length of the recording. | RR → RR → RR → RR |
| `exclude_bursty_neurons` | `drop_bursty_neurons` | One verb for a switch that removes data, as in `drop_empty_windows`. | RR → RR → RR → RR |
| `burst_threshold_multiplier` | `burst_factor` | "This many times something" ends in `_factor`. | RR → RR → RR → RR |
| new | `warn_window_start_spike_fraction_above` | A threshold that only warns starts with `warn_` and ends in `_above`. The call warns when more than this fraction of the spikes of a stream is stored with the padding value. With the default padding value these are the spikes exactly at the start of their window. | not read |
| new | `start_pad_fraction` | A share between 0 and 1 ends in `_fraction`. A slot contains the time of its spike since the start of the window plus this fraction of the window size. | not read |

After the sixteenth answer of the owner the default call stores a window of spike times as today.
`padding_value` keeps the default 0.0, so a spike exactly at the start of a window reads as an empty
slot. The call warns above the threshold. The warning names the pad. `padding_value=-1.0` is the
other option that a user can choose (W-11). The owner has not confirmed the two new names (see "The
sixteenth answer of the owner").

Kept, read right by both readers: `bin_size`, `max_spikes_per_window`, `drop_empty_windows`.

### Settings of a categorical stream

2 settings. 2 change.

| Today | After | Why | Readings |
|--|--|----|--|
| `encoding` | `encoding_method` | A choice of how a step is done ends in `_method`. | RR → RR → RR → RR |
| `max_encoding_width` | `warn_encoding_width_above` | It only sets when the call warns. | PP → RR → RR → RR |

A categorical stream also keeps `min_coverage_fraction`. The record lists that setting under the
continuous stream. A continuous stream loses it with the twelfth answer. Since the eighteenth answer
the settings of a categorical stream are the arguments of `nmi.Categorical`, together with
`timestamps`, `sample_rate` and `channel_names`.

### `nmi.Preprocessing`

10 settings. 10 change.

| Today | After | Why | Readings |
|--|--|----|--|
| `channel` | `channel_transform` | A choice of a transform ends in `_transform`. The name now makes sense alone, as the key of a sweep. | PP → PP → RP → RP |
| `time` | `time_transform` | As `channel_transform`. | PP → PP → PP → PP |
| `scale_band` | `warn_scale_factor_above` | It only sets when the data check warns. The word band did not say so. | PP → PP → PP → PP |
| `predicted_share` | `warn_predictable_fraction_above` | It only sets when the data check writes a note. | PP → RR → RR → RR |
| `check_rows` | `check_rows_at_once` | Both readers took it for the number of rows that the check reads. It is the number of rows that the check reads at a time, as in `max_rows_at_once`. | WW → RR → RR → RR |
| `sample_rows` | `check_first_rows` | The check reads the first rows. It draws no sample. | RR → RR → RR → RR |
| `spread_band` | `warn_scale_spread_above` | As `warn_scale_factor_above`. | PP → RR → RR → RR |
| `offset_band` | `warn_offset_above` | As `warn_scale_factor_above`. | PP → RR → RR → RR |
| `tail_band` | `warn_heavy_tail_above` | As `warn_scale_factor_above`. | PP → RR → RR → RR |
| `tie_share` | `warn_constant_fraction_above` | It only sets when the data check warns. It is the share of the values of a channel that equal one value. KSG measures another thing under `warn_tied_fraction_above`. | RR → RR → RP → RP |

### `nmi.Model`

39 settings. 20 change. `pytorch_predefined` goes. `use_pretrained_weights_y` is new. `freeze_encoder` is new. `freeze_encoder_y` is new.

| Today | After | Why | Readings |
|--|--|----|--|
| `embedding_model` | `encoder` | The pages call it the encoder, and so does `shared_encoder`. Today three words name one thing: `embedding_model`, `custom_embedding_cls` and `shared_encoder`. | RR → RR → RR → RR |
| `embedding_model_y` | `encoder_y` | As `encoder`. | RR → RR → RR → RR |
| `critic_type` | `critic` | Its neighbour is `custom_critic`. | RR → RR → RR → RR |
| `cnn_pooling` | `pooling_method` | A choice of how a step is done ends in `_method`. | RR → RR → RR → RR |
| `bidirectional` | `use_bidirectional` | A switch starts with a verb. | RR → RR → RR → RR |
| `nhead` | `n_heads` | Every other count starts with `n_`. | RR → RR → RR → RR |
| `large_first_layer` | `warn_first_layer_parameters_above` | Both readers took it for a switch that makes the first layer wider. It is a number of parameters above which the call writes a note. | WW → RR → RR → RR |
| `input_scaling` | `use_input_scaling` | It has two values today, `'auto'` and `'none'`. A setting with two states is a switch, and a switch starts with a verb. | RR → RR → RR → RR |
| `zero_start` | `use_zero_start` | A switch starts with a verb. | RR → RR → RR → RR |
| `linear_path` | `use_linear_path` | A switch starts with a verb. | RR → RR → RR → RR |
| `bias` | `use_bias` | A switch starts with a verb. | RR → RR → RR → RR |
| `shared_encoder` | `use_shared_encoder` | A switch starts with a verb. | RR → RR → RR → RR |
| `max_n_batches` | `max_rows_at_once` | It is a number of rows. Both readers took it for a number of batches. | WW → RR → RR → RR |
| `custom_embedding_cls` | `custom_encoder` | As `encoder`. | RR → RR → RR → RR |
| `custom_embedding_cls_y` | `custom_encoder_y` | As `encoder`. | RR → RR → RR → RR |
| `pretrained` | `use_pretrained_weights` | A switch starts with a verb. The word weights says what is pretrained. | RR → RR → RR → RR |
| `beta` | `mi_weight` | Both readers took it for the weight of the KL term, as in a β-VAE. It is the weight of the MI term, as β is in DVSIB. | WW → RR → RR → RR |
| `decoder_lambda` | `reconstruction_weight` | A weight of a term of the loss ends in `_weight`, as in `mi_weight`. `decoder_weight` can also mean the weights of the decoder. | RR → RR → RR → RR |
| `decoder_lambda_x` | `reconstruction_weight_x` | As `reconstruction_weight`. | RR → RR → RR → RR |
| `decoder_lambda_y` | `reconstruction_weight_y` | As `reconstruction_weight`. | RR → RR → RR → RR |
| `pytorch_predefined` | goes | A network of torchvision is a value of `encoder` itself, as in `encoder='resnet18'`. The owner decided this on 4 Dec 2026. The readings 2 to 4 showed the name `backbone`. | WW → RR → RR → RR |
| new | `use_pretrained_weights_y` | The switch of the Y side, for a Y side with an encoder of its own. It is off unless set. | no reader saw it |
| new | `freeze_encoder` | It keeps the encoder fixed while a head is trained on top of it. It works with every encoder and with `custom_encoder`. A frozen encoder with random weights warns. | no reader saw it |
| new | `freeze_encoder_y` | The switch of the Y side, for a Y side with an encoder of its own. It is off unless set. | no reader saw it |

Kept, read right by both readers: `embedding_dim`, `hidden_dim`, `n_layers`, `embedding_dim_y`, `hidden_dim_y`, `n_layers_y`, `hidden_dim_head`, `n_layers_head`, `kernel_size`, `dropout`, `norm_layer`, `activation`, `use_spectral_norm`, `custom_critic`, `use_variational`, `use_decoder`, `decoder_output_activation_x`, `decoder_output_activation_y`.

### `nmi.Training`

44 settings. 31 change. The group becomes two groups. 18 settings stay in `nmi.Training`, 23 form the new group `nmi.Evaluation`, and 3 move to a group that exists.

**The settings that stay in `nmi.Training`.** The optimisation loop.

| Today | After | Why | Readings |
|--|--|----|--|
| `n_epochs` | `max_epochs` | It is a limit. The training usually ends earlier, by `patience`. `n_` is for a number of things that the call makes. | RR → RR → RR → RR |
| `min_improvement` | `min_improvement_fraction` | It is a share of the best value so far, and a share ends in `_fraction`. | RR → RR → RR → RR |
| `nan_streak` | `max_nan_epochs` | It is a limit. The training stops after this many epochs in a row without a number. | RR → RR → RR → RR |
| `lr_head_multiplier` | `learning_rate_factor_head` | `learning_rate` is written out in the same group. A factor ends in `_factor`, and the part of the network comes last. | RR → RR → RR → RR |
| `gradient_clip_val` | `max_gradient_norm` | The value is a norm, and `val` also abbreviates validation. | RR → RR → RR → RR |
| `use_amp` | `use_mixed_precision` | AMP is an abbreviation. A switch starts with a verb. | RR → RR → RR → RR |
| `shift_windows` | `use_random_window_offset` | A switch starts with a verb. Both readers took the name of today for a way to build shuffled pairs. It moves the start of the training windows by a random offset at every epoch. | WW → RR → RR → RR |

Kept, read right by both readers: `learning_rate`, `batch_size`, `patience`, `optimizer`, `optimizer_params`, `scheduler`, `scheduler_params`, `augmentation_params`, `augmentation_params_x`, `augmentation_params_y`, `dataset_device`.

**The settings of the new group `nmi.Evaluation`.** How the estimate is read from the training run of a network, and the checks on it.

| Today | After | Why | Readings |
|--|--|----|--|
| `median_window` | `curve_median_window` | Both readers placed `median_window` in `Preprocessing`. It smooths the held-out curve, and the name now says so. | RR → RR → RR → RR |
| `smoothing_sigma` | `curve_smoothing_sigma` | As `curve_median_window`. | RR → RR → RR → RR |
| `epoch_rule` | `epoch_selection_method` | A choice of how a step is done ends in `_method`. | RR → RR → RR → RR |
| `level_noise` | `top_within_noise` | It defines the top of the curve, the values within this many noise units of the maximum. | PP → RP → RP → RP |
| `start_noise` | `plateau_start_within_noise` | It belongs to `epoch_selection_method='plateau_start'`. Both readers took it for the noise at the start of training. | WW → RR → RR → RR |
| `resolved_noise` | `resolved_above_noise` | It belongs to the diagnosis `'not_resolved'`. Both readers read the direction the wrong way round. | WW → RR → RR → RR |
| `clear_se` | `above_zero_se` | A value counts as above zero when it exceeds this many of its standard errors. | PP → RR → RR → RR |
| `top_se` | `band_within_se` | It defines the band, the epochs within this many standard errors of the maximum. | PP → RR → RR → RR |
| `band_share` | `flat_top_change_fraction` | It belongs to the diagnosis `'flat_top'`. It is a share of the estimate. | WW → WP → PP → PP |
| `fast_epochs` | `too_fast_fall_epochs` | It belongs to the diagnosis `'too_fast'`. It is the number of epochs after the top within which the curve must fall. | WW → PP → RR → RR |
| `fall_noise` | `too_fast_fall_noise` | As `too_fast_fall_epochs`. | PP → RR → RR → RR |
| `rising_epochs` | `still_rising_epochs` | It belongs to the diagnosis `'still_rising'`. | PP → RR → RR → RR |
| `rising_noise` | `still_rising_noise` | As `still_rising_epochs`. | PP → RR → RR → RR |
| `ceiling_fraction` | `warn_ceiling_fraction_above` | It only sets when the call warns. | RR → RR → RR → RR |
| `saturation_fraction` | `saturated_above_ceiling_fraction` | It defines a saturated epoch for `warn_saturated_epoch_fraction_above`. | PP → RR → RR → RR |
| `gap_share` | `warn_held_out_shortfall_above` | It only sets when the call warns. `nmi.dimensionality` has a check of the same kind for its reference fit, with a default of its own. | PP → RR → RR → RR |
| `saturated_epoch_fraction` | `warn_saturated_epoch_fraction_above` | It only sets when the call warns, and the measure is a fraction of the epochs. | RR → RR → RR → RR |
| `amplification_threshold` | `warn_error_amplification_above` | It only sets when the call warns. The word error says what is amplified. | WW → WW → PP → PP |
| `small_sample` | `warn_rows_below` | It only sets when the call warns. | RR → RR → RR → RR |
| `max_eval_samples` | `max_eval_rows` | One input of the estimator is a row. A sample is one time point of a recording. | RR → RR → RR → RR |
| `train_subset_size` | `train_eval_rows` | One family with `max_eval_rows`. One reader took the name of today for a subsample of the training data. | RP → RR → RR → RR |
| `test_subset_size` | `test_eval_rows` | As `train_eval_rows`. | RP → RR → RR → RR |

Kept, with a note:

- `peak_fraction` (PP → PP → PP → PP). Both readers read the fraction of the peak and missed that the epoch is reported only when it is earlier.

**The settings that move to a group that exists.**

| Today | After | Why | Readings |
|--|--|----|--|
| `eval_train` | `track_train_mi` | `track_` is the word for a record at every epoch. It moves to `nmi.Output`. | RR → RR → RR → RR |
| `min_reliable_samples` | `warn_chunk_rows_below` | It belongs to the correction and is a setting of `Training` today. It only sets when the call warns. It moves to `nmi.Rigorous`. | PP → RR → RR → RR |

Kept, and moved to another group: `save_best_model_path` to `nmi.Output`.

### `nmi.Split`

6 settings. 2 change.

| Today | After | Why | Readings |
|--|--|----|--|
| `mode` | `split_method` | The name is the same everywhere, and a sweep already calls it `split_mode`. `mode` leaves the library. | RR → RR → RR → RR |
| `gap_fraction` | `split_gap_fraction` | As `split_method`. A sweep already calls it `split_gap_fraction`. `gap_factor` of a stream is another gap. | PP → PP → PP → PP |

Kept, read right by both readers: `train_fraction`, `n_test_blocks`, `train_indices`, `test_indices`.

### `nmi.Estimator`

7 settings. 3 change. `params` goes.

| Today | After | Why | Readings |
|--|--|----|--|
| `k` | `n_neighbors` | A number of things starts with `n_`. scikit-learn uses the same name. | RR → RR → RR → RR |
| `exclude` | `exclusion_window` | It is a number of time steps. | RP → RR → RR → RR |
| `max_tied_share` | `warn_tied_fraction_above` | It only sets when the call warns. | RR → RR → RR → RR |
| `params` | keywords | The options of an estimator become keywords, as in `nmi.Estimator('ksg', n_neighbors=4)`. | RR |

Kept, read right by both readers: `name`, `clip`, `gaussianize`.

`name` keeps its name and becomes the first argument without a keyword, as in `nmi.Estimator('ksg', n_neighbors=4)`. A sweep calls it `estimator`.

### `nmi.Output`

10 settings. 5 change.

| Today | After | Why | Readings |
|--|--|----|--|
| `track_spectral_history` | `track_embedding_spectrum` | One reader took it for the spectrum of the weights. | RW → RR → RR → RR |
| `whitening` | `embedding_whitening_method` | A choice ends in `_method`. Both readers placed `whitening_method` in `Preprocessing`, so the name says what is whitened. | PP → PP → RR → RR |
| `rotated_embeddings_per_epoch` | `rotate_each_epoch` | Both readers took it for a switch that stores embeddings at every epoch. It changes the rotation that is applied. | PP → RR → RR → RR |
| `channel_names_x`, `channel_names_y` | `channel_names` | The names of the channels describe a signal. They are a setting of each of the three signal classes, without a side (the eighteenth answer). | RR → RR → RR → RR each. `channel_names` was not read |

Kept, read right by both readers: `units`, `return_embeddings`, `track_embeddings`, `return_rotated_embeddings`, `return_rotation_matrices`.

## Names that stay unclear

The owner asked as point 4 whether the rules resolve the names that stayed unclear. They resolve
most of them. After the fourth reading 13 names are not read right by both readers, against 16 after
the third and 18 after the second. No name is read wrong by both. Three of the 13 were names of
tuning numbers of `nmi.dimensionality`. The six tuning numbers are no settings since the sixteenth
answer, so ten names are left.

- **`reference_dim`** (P, R). It is the size of the first, large fit of `nmi.dimensionality`. In
  each reading one reader read it as the reference of a comparison. Three more names of this
  function were on this list after the fourth reading: `grid_reach_factor` (R, P),
  `max_reference_fill_fraction` (P, P) and `reference_refit_factor` (P, P). They are numbers of one
  procedure, so a reader who does not know the procedure cannot read all of a name. In the fifteenth
  answer the owner said that these names mean nothing to a user. The three numbers are constants
  since the sixteenth answer (see the next section).
- **`warn_constant_fraction_above`** (R, P). The data check warns when more than this share of
  the values of a channel equal one value. One reader read the share of the channels beside the
  share of the values. The second reading had shown `warn_tied_fraction_above`, the name of the
  threshold of KSG, and both read it right. KSG counts the rows that tie with another row, so the
  two settings measure two things and keep two names.
- **`flat_top_change_fraction`** (P, P). The diagnosis `'flat_top'` is given when the estimate
  differs between the two ends of the top by more than this share. Both readers read the limit the
  other way round, as the largest change at which the top still counts as flat. The cause is the
  name of the diagnosis. A reader expects a flat top to be good news (see the values of a
  setting).
- **`warn_error_amplification_above`** (P, P). Both readers read that an error is amplified. Both
  name the correction as the cause. The cause is a quantity that combines several terms.
- **Six names whose gist was read.** `top_within_noise` (R, P), `warn_scale_factor_above` (P, P),
  `channel_transform` (R, P), `time_transform` (P, P), `split_gap_fraction` (P, P) and
  `peak_fraction` (P, P). The readers read the kind of the setting and its gist. The part that
  they missed is a detail of the documentation, such as what the fraction is a fraction of.

Three names left this list with the fourth reading. Both new readers read `max_failed_fraction`
and `max_medium_grid_dim` right. The threshold for the reference fit is now
`warn_reference_held_out_shortfall_above`, and both readers read it right. The third reading had
shown `warn_reference_shortfall_above`, and the readers had taken the word reference for a
reference value (P, W). The new name contains the phrase of the same check of `nmi.Evaluation`,
`warn_held_out_shortfall_above`. The two settings cannot share a name, because their defaults
differ (0.1 and 0.5) and a name is the same everywhere. The new name is the longest of the
library, with 39 characters.

## The function `nmi.dimensionality`

On 4 Dec 2026 the owner asked what the author understands of this function, whether its procedure or
its reference fit should change, and for names that follow from the procedure. This section is the
answer. The author read `neural_mi/analysis/dimensionality.py` and the theory page, and ran one
small call with the messages on. On the same day the owner read the answer and said that the
understanding below is correct. The owner accepted the names of the table and the sentence that the
final message gains. On 5 Dec 2026, in the sixteenth answer, the owner decided that the six numbers
that tune the sizes that the function chooses are constants of the module. The procedure does not
change with that decision.

**What the function answers.** How many embedding dimensions does the estimator need to carry
what two views share? With y, the two views are x and y. Without y, they are two parts of x.

**The procedure.** The steps use the names of today, as the code does. The table at the end of
this section gives the names after the renaming.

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

**Which numbers act when.** Six of the 18 settings of today tune the two choices that the function
makes alone. `grid_reach`, `grid_small`, `grid_medium` and `grid_points` shape the default grid.
`reference_fill` and `refit_reach` say when the reference is fitted again and at what size. A user
who passes both `embedding_dims` and `reference_dim` makes both choices by hand, and none of the six
then acts. After the sixteenth answer the six are constants of the module, so these two settings are
the way to fit other sizes.

**The small call.** One call on data with two shared factors confirmed the order of the steps.
The reference was fitted at 64 and had a participation ratio of 2.1. The grid was 1 to 10. The
sizes 1 to 9 were fitted in three groups of three, the grid stopped at 9, and the reading was 3.
The training was cut to 40 epochs for this call, and the function warned that the next sizes did
not confirm the reading.

**Should the procedure change?** It stays. The author suggested keeping it, and the owner agreed
on 4 Dec 2026. Each part answers a failure that the theory page names.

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
that was fitted is 10. Two remedies were considered.

- A sentence in the final message and in the summary names the next smaller size that was fitted.
  It costs no fit. The owner chose this one on 4 Dec 2026.
- A second pass fits the sizes between the two. It costs up to ten more sizes for each division
  of x. It is set aside.

**Should the reference fit be done or written differently?** Neither, and the owner agreed. The
reference does three jobs that nothing else in the procedure does. The two numbers of the refit are
a trigger and a target, and a refit needs both. One other way of writing them was considered. Both
numbers become shares of the size of the reference, 0.75 before a refit and 0.5 after it. This gives
the same sizes with the defaults and removes the condition that ties `refit_reach`, `reference_fill`
and `grid_reach` together. The gain is small, and the idea is set aside. The names are what changes.
Each setting of the reference now has the word `reference` in its name. After the sixteenth answer
the two numbers of the refit are constants. The condition is then no check of a call any more
(A-12).

**The names.** The table lists all 18 settings that the function has today. The owner accepted the
names on 4 Dec 2026. The six tuning numbers are constants since the sixteenth answer. Their rows
give the value of the constant and the name that the fourth reading showed. "Readings" gives the
verdict of the fourth reading, and an earlier verdict where it differs.

| Today | After | What the setting is | Readings |
|--|--|----|----|
| `embedding_dims` | stays | the sizes to fit, in place of the default grid | R, R in all four readings |
| `n_restarts` | stays | the networks at each size of each division | R, R in all four readings |
| `reference_dim` | stays | the size of the reference fit. Left unset it is 64, and larger when needed | P, R. One reader of each reading read a size to compare against and missed that networks are fitted at it |
| `saturation_ratio` | `plateau_fraction` | the fraction of the plateau that the curve must reach | R, R |
| `confirm_steps` | stays | the sizes in a row that must reach the fraction. It sets the early stop and one warning | R, R in all four readings |
| `split_method` | `channel_split_method` | how x is divided into two views | R, R. See the note below |
| `n_splits` | `n_channel_splits` | the random divisions of the channels | R, R |
| `lag` | `temporal_lag` | the shift of the value `'lagged'` | R, R |
| `channel_indices_x` | `first_side_channels` | the channels of the first view, when the user names them | R, R |
| `ceiling_mi_fraction` | leaves the function | the function reads `warn_ceiling_fraction_above` of `nmi.Evaluation`. The two defaults are equal | the fourth reading did not show it |
| `grid_reach` | a constant (2.0). The reading showed `grid_reach_factor` | the default grid ends at this many times the participation ratio | R, P. One reader read a factor that extends the grid and missed times what. The third reading: P, P |
| `grid_small` | a constant (10). The reading showed `max_small_grid_dim` | the default grid contains every size up to this one | R, R |
| `grid_medium` | a constant (20). The reading showed `max_medium_grid_dim` | a grid that must end above the value of `grid_small` contains every size up to this one | R, R. The third reading: R, P |
| `grid_points` | a constant (10). The reading showed `n_log_grid_points` | the number of sizes of a grid on a log scale. The default grid above the value of `grid_medium` uses it, and so does the extension | R, R |
| `reference_fill` | a constant (0.75). The reading showed `max_reference_fill_fraction` | when the default grid would end at or above this share of the size of the reference, the reference is fitted again | P, P. The third reading showed `refit_fill_fraction`: W, W |
| `refit_reach` | a constant (4.0). The reading showed `reference_refit_factor` | the reference that is fitted again has this many times the participation ratio | P, P. The third reading showed `refit_reach_factor`: W, W |
| `restart_spread` | `warn_restart_spread_above` | the function warns when the restarts at a size below the reading differ by more than this share of the plateau | R, R |
| `held_out_gap` | `warn_reference_held_out_shortfall_above` | the function warns when the held-out value of the reference networks falls short of their training value by more than this share | R, R. The third reading showed `warn_reference_shortfall_above`: P, W |

A note on `channel_split_method`. Two of its nine values divide the channels, `'random'` and
`'spatial'`. One compares x with itself at a lag, and six cut an image. The word channel is loose
for those seven. `view_split_method`, with `n_view_splits`, is exact for all nine and says less
to a reader with a recording of neurons. The third reading showed the `channel` form and the
fourth reading showed the `view` form. Both readers read both names right in both readings. The
readings give no reason to change, so the names that the owner accepted stay. The library says
split and side for this step everywhere, and view would be one more word.

**What the last reading showed.** Six of the settings of today tune a procedure, and a name alone
cannot carry a procedure. The fourth reading tested the six names in two ways.

- Two readers saw the bare names, as in the earlier readings. Both read `max_small_grid_dim`,
  `max_medium_grid_dim` and `n_log_grid_points` right. One read `grid_reach_factor` right. Both
  read the two names of the refit partly right.
- Two other readers saw one paragraph on the procedure. The paragraph had the letters A to F in
  place of the six numbers, and the six names stood below it in alphabetical order. The readers
  named the setting behind each letter. Both named all six right.

A user who has read what the function does can therefore tell the six numbers apart by their
names. A user who has not read it learns from the names which numbers shape the grid and which
belong to the reference.

**What the owner decided.** In the fifteenth answer (5 Dec 2026) the owner said that the six names
mean nothing to someone who uses the function, that the library uses the six numbers to get a decent
search range and that a user is unlikely to set them. In the sixteenth answer the owner decided that
the six are constants of the module. Everywhere else in the library a user gives a search range as
one list. A user of `nmi.dimensionality` now does the same with `embedding_dims` and
`reference_dim`. The function has 11 settings (A-12).

## Where a reader looks for a setting

The owner asked as point 5 for the names of the groups. A group name works when a reader looks for
a setting in the group that contains it. Two readers each saw 138 settings as bare names in a
mixed order and the group names without any description. For each setting they chose the group in
which they would look for it. The list left out the second and the third signal of a setting
(`_y`, `_w`) and the name of the estimator.

The test ran twice. The third reading used the nine groups of today. Its result led to four moves,
to four names with one more word and to the question of a second group beside `nmi.Training`. The
owner decided all three on 4 Dec 2026. The fourth reading repeated the test with new readers, with
ten groups and with every setting in its group after these decisions. The test ran before the owner
decided the form of the signals on 7 Dec 2026. Its group `processing` contained the settings of the
streams. In the finished library they are the arguments of the three signal classes and the window
arguments of a function (`signals.md`).

| Group | Settings in the list | Both readers chose it | One reader | Neither |
|--|--|--|--|--|
| `processing` (with the settings of the streams) | 22 | 15 | 3 | 4 |
| `preprocessing` | 10 | 2 | 0 | 8 |
| `model` | 32 | 26 | 0 | 6 |
| `training` | 17 | 16 | 1 | 0 |
| `evaluation` | 23 | 18 | 0 | 5 |
| `split` | 6 | 6 | 0 | 0 |
| `estimator` | 5 | 2 | 1 | 2 |
| `output` | 10 | 8 | 0 | 2 |
| `rigorous` | 9 | 8 | 1 | 0 |
| `permutation` | 4 | 3 | 1 | 0 |
| all, fourth reading | 138 | 104 | 7 | 27 |
| all, third reading with nine groups | 138 | 102 | 8 | 28 |

**Two changes are behind the two totals.** The settings that are no warning threshold were found
more often than in the third reading. The warning thresholds were found less often.

| | Settings | Both readers chose the group, third reading | Fourth reading |
|--|--|--|--|
| settings that are no warning threshold | 117 | 92 | 102 |
| warning thresholds, with `warn_` | 21 | 10 | 2 |

In the first row, both readers found 14 settings that the readers of the third reading had not
both found. Ten of the 14 are settings that a decision of 4 Dec 2026 moved, renamed or placed in
the new group. The other four are differences between readers (`clip`, `gap_factor`,
`min_coverage_fraction`, `max_failed_fraction`). Four settings went the other way. They are
differences between readers as well: `use_zero_start`, and three settings of a spike stream that
one reader placed in `preprocessing`.

**The group names work.** `evaluation` was new in the fourth reading. Both readers placed in it all
18 settings of the group that are no warning threshold. Both readers of the third reading had found
12 of the same 18 in `training`. `training` now contains what a reader expects there. Both readers
found 16 of its 17 settings, and one looked for `use_random_window_offset` in `processing`.
`processing` and `preprocessing` differ by three letters. The readers chose one for a setting of the
other in 3 of 62 placements in the third reading and in 3 of 64 in the fourth. The test gives no
reason to rename a group. The group `nmi.Processing` goes with the eighteenth answer, so the
finished library has one of these two names.

**Four settings move.** The owner agreed to the moves on 4 Dec 2026. For the first three, both
readers of the third reading looked in another group, and that group fits what the setting does.
The fourth comes from the first audit. A move changes the group in which a user writes the
setting. It changes no name and no behaviour.

| Setting | What it does | Today in | Moves to | Why | Fourth reading |
|--|----|--|--|----|--|
| `save_best_model_path` | The path of a file. The weights of each trained network are saved there at its best epoch. | `nmi.Training` | `nmi.Output` | It changes nothing in the training. It asks for something that the call leaves behind. | both chose `output` |
| `track_train_mi` (today `eval_train`) | The MI on the training rows is also measured at every epoch, and the curve is kept. The value is `True`, a fraction of the rows, a number of rows or `'full'`. | `nmi.Training` | `nmi.Output` | It adds a curve to the result and changes no estimate. `nmi.Output` already contains `track_embeddings` and `track_embedding_spectrum`. | both chose `output` |
| `channel_names_x`, `channel_names_y` | The names of the channels. Only the result and the figure of `pairwise` use them, as labels. | `nmi.Output` | `nmi.Processing` in the fourth reading. Since the eighteenth answer they are the setting `channel_names` of each signal class | They describe the signal. | both chose `processing` |
| `warn_chunk_rows_below` (today `min_reliable_samples`) | The correction warns when a chunk has fewer rows than this. | `nmi.Training` | `nmi.Rigorous` | Only the correction reads it. | one chose `rigorous`, one chose `output` |

```python
# today
training=nmi.Training(eval_train=True, save_best_model_path='best.pt', min_reliable_samples=200)
output=nmi.Output(channel_names_x=['CA1-1', 'CA1-2'])

# after the moves, with the new names
lfp = nmi.Continuous(recording, channel_names=['CA1-1', 'CA1-2'])
rigorous=nmi.Rigorous(warn_chunk_rows_below=200)
output=nmi.Output(track_train_mi=True, save_best_model_path='best.pt')
```

**Four names gained a word.** The name alone did not say what it acts on, so the readers of the
third reading placed each one in another group.

| Shown in the third reading | Both readers chose | The name after | Fourth reading |
|--|--|--|--|
| `whitening_method` | `preprocessing`, with high confidence | `embedding_whitening_method` | `preprocessing` and `estimator` |
| `median_window` | `preprocessing` | `curve_median_window` | both chose `evaluation`, its group |
| `smoothing_sigma` | `preprocessing` | `curve_smoothing_sigma` | both chose `evaluation`, its group |
| `max_curvature_t` | `training` | `max_fit_curvature_t` | both chose `rigorous`, its group |

Three of the four are now found. Neither reader looked for `embedding_whitening_method` in
`output`. The setting says how the embeddings are normalised before the library computes the
participation ratios and the rotated embeddings. It is written beside `return_embeddings` and
`track_embedding_spectrum`, and both readers of the list with context read it right. It stays in
`nmi.Output`.

**A bare `warn_` name does not say where it is written.** The 21 warning thresholds of the list
are in seven groups, each beside the step that it watches. Both readers of the third reading
found 10 of them in their group. Both readers of the fourth reading placed 17 of the 21 in
`output`, with low confidence, and both found 2. The five misses of `evaluation` and six of the
eight misses of `preprocessing` are thresholds. The 21 names were the same in both readings, so
the difference comes from the readers. A reader of a bare threshold guesses between two places:
the step that the threshold watches, and the group of everything that the call reports.

A user does not meet a threshold as a bare name. A warning of today names the setting with its
group, as in "above Training(ceiling_fraction=0.85)". The session that renames keeps this in
every warning, with the new names. The thresholds therefore stay beside the step that they watch.
One group for all thresholds is the alternative. It would take `warn_chunk_rows_below` away from
the correction that reads it, and the thresholds of a stream away from the settings of that
stream.

**The options of an estimator need no change.** Both readers placed `gaussianize` in
`preprocessing` and `warn_tied_fraction_above` in `output`, and one placed `exclusion_window` in
`split`. A user always writes them beside the name of their estimator, as in
`nmi.Estimator('ksg', exclusion_window=5)`, and the readers of the lists with context read all
three right.

**Left where they are.**

- `reconstruction_weight`, `reconstruction_weight_x` and `mi_weight` are in `nmi.Model`, and both
  readers of both readings chose `training`. They are read only together with `use_decoder` and
  `use_variational` of `nmi.Model`.
- `max_rows_at_once` is in `nmi.Model`, and both readers of the fourth reading chose
  `evaluation`. It limits how many rows an encoder embeds at once, in training and in evaluation
  alike. It is an argument of the critic.
- `check_first_rows` and `check_rows_at_once` are in `nmi.Preprocessing`, and both readers of the
  fourth reading chose `output`, with low confidence. They are settings of the data check, and
  the thresholds of that check are written beside them.
- `rotate_each_epoch` is in `nmi.Output`, and the readers chose `training` and `estimator`, with
  low confidence. It acts on the embeddings that `track_embeddings` records.

**`nmi.Training` becomes two groups.** The group contains 44 settings today, and 41 once
`warn_chunk_rows_below`, `track_train_mi` and `save_best_model_path` have moved. Both readers of
the third reading looked elsewhere for 13 of them. The group contains four kinds of settings.

| Kind | Settings | Where the readers looked |
|--|--|--|
| The optimisation: `max_epochs`, `learning_rate`, `batch_size`, `patience`, the optimizer, the scheduler, the augmentations | 18 | `training` |
| How the estimate is read from the training curve: the choice of the epoch, the two filters, the ten thresholds of the diagnosis | 14 | `training` for most, `preprocessing` for the two filters |
| The size of an evaluation: `max_eval_rows`, `train_eval_rows`, `test_eval_rows` | 3 | `estimator` |
| Thresholds of warnings about the estimate: the ceiling, the saturation, the shortfall of the held-out value, the error amplification, the number of rows | 6 | `estimator`, `output`, `split` and `processing` |

The author described two layouts: one group with four headings on the pages, or two groups. On 4 Dec
2026 the owner chose two groups. `nmi.Training` keeps the 18 settings of the optimisation. The new
group `nmi.Evaluation` contains the 23 settings that say how the estimate is read from a training
run and checked. The twelfth answer added a 24th setting, `warn_retained_window_fraction_below`. A
setting keeps its name, and only the group in which a user writes it differs.

```python
# one group, the layout of today with the new names
training=nmi.Training(max_epochs=300, learning_rate=1e-3, patience=30,
                      epoch_selection_method='peak', curve_smoothing_sigma=2.0,
                      max_eval_rows=4096, warn_held_out_shortfall_above=0.5)

# two groups, as the owner decided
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
contains what a user of PyTorch expects there. `warn_error_amplification_above` concerns a
quantity that combines several terms and no training at all. It is in `nmi.Evaluation` with the
other checks on the estimate.

## The functions and the groups

Readers of the same two kinds read the names of the functions and classes with one example call
each. The third reading showed 22 names, and both readers read 19 right. The fourth reading
showed 23 names with the changes of this section, and both read 21 right.

The functions already follow one rule. It needs no change. A quantity is a noun (`mi`,
`transfer_entropy`, `dimensionality`). An action is a verb (`set_verbosity`,
`extract_embeddings`, `create_dataset`, `generate_...`, `plot_...`).

| Name in the third reading | Reading | What the readers missed | The name after | Fourth reading |
|--|--|----|--|--|
| `precision(x, y, corruption_levels=...)` | P, W | It finds the corruption level at which the MI falls to a set fraction of its baseline, the precision of the code. One reader read the sensitivity of the estimator. The key `precision` of its result was read wrong by both readers, as the resolution of the estimate. The library also has `use_mixed_precision`. | `coding_precision`, as the function and as the key | R, R |
| `CombinationWarning` | W, W | It warns about a quantity that is combined from several terms. Both readers read a questionable combination of settings. The library plans a second warning, for a call that trains many networks, and that one is about a combination of settings. | `DifferenceWarning` | R, R |
| `offset_quantity(data, spec)` | P, P | It estimates a quantity that the user defines by the time offsets of each signal. The readers read one time offset. | `custom_quantity` | R, R |

The owner agreed to all three on 4 Dec 2026. `custom_quantity` came second, once the function was
described, because the owner did not remember it.

**What `custom_quantity` is.** Transfer entropy, active information storage and the other
quantities over time are all `I(A; B | C)`. They differ in which signal, at which time steps, is
in A, in B and in C. The function takes this choice directly, as a dict with the keys `'A'`,
`'B'` and `'C'`, and runs it in the way in which the named functions run theirs. It exists for a
quantity that has no function of its own. Today it is `offset_quantity`.

```python
spec = {'A': [('x', s) for s in range(-10, 0)],     # the past of x
        'B': [('y', 0)],                            # y now
        'C': [('y', s) for s in range(-10, 0)]}     # given the past of y
result = nmi.custom_quantity({'x': x, 'y': y}, spec)
```

This spec is the transfer entropy from x to y, written by hand. The word offset in the name of
today refers to the time offsets in the spec, and both readers of the third reading read a
quantity at one time offset. Both readers of the fourth reading read `custom_quantity(data, spec)`
as a quantity that the user defines by a specification.

**`nmi.Evaluation` as a name.** It was a working name when the owner chose two groups. The fourth
reading showed `Evaluation(...)` among the classes and asked which settings a reader expects in
it. Both readers named how a trained network is scored, the choice of the epoch and the rows of
an evaluation. In the card sort both readers placed in `evaluation` every setting of the group
that is no warning threshold. The name stays.

**Two names that the fourth reading read less well.** Both stay.

- `dimensionality(x)` (R, P). One reader read the intrinsic dimension of the embedding of x. The
  prompt of this reader also contained a paragraph on the procedure of the function, and the
  paragraph may have coloured the guess. Both readers of the third reading had read the name
  right.
- `grouped_warnings()` (P, P). It is a context manager that shows each kind of warning once
  across several calls. The readers read a function that returns or prints the warnings by kind.
  Both readers of the third reading had read the name right. The pages show it in a `with`
  statement.

Five more findings came from reading the list of public names.

- `set_verbose(True)` and `set_verbosity(level)` do the same thing. One function is enough, and
  `set_verbosity` is the one that says what it sets.
- `set_verbosity` takes its levels in capitals only (`'ERROR'`). Every other value of the library
  is in lower case.
- `nmi.preprocessing` is a module, `nmi.Preprocessing` is a class, and `preprocessing=` is an
  argument. The module contains the transform objects (`PCA`, `ARWhitening`). `nmi.transforms` is
  a name for it that does not repeat the word. Both readers of the fourth reading read
  `transforms.ZCA()` right. The owner chose `nmi.transforms` on 4 Dec 2026.
- `nmi.utils` shows 40 internal helpers to the user. This belongs to the steps of `README.md` that
  decide what is public.
- A user who writes an encoder of their own subclasses `nmi.models.BaseEmbedding`, and the class
  goes into `custom_encoder`. Under the rule "one idea, one word" the class is `BaseEncoder`.
  Three more classes of `nmi.models` end in `Embedding`: `LRUEmbedding`, `BranchedEmbedding` and
  `PretrainedBackboneEmbedding`. The last one needs a new name in any case (step A-11), because
  its network can then be trained and its weights can be random. This point came up on 4 Dec
  2026, after the eighth answer, while step A-11 was written. The owner agreed on the same day.
  The four classes become `BaseEncoder`, `LRUEncoder`, `BranchedEncoder` and
  `TorchvisionEncoder`. No reader read these class names. The setting `embedding_dim` keeps its
  name, because it is the size of what an encoder returns.

All the function names from the literature were read right in both readings: `transfer_entropy`,
`active_information_storage`, `predictive_information`, `instantaneous_mi`, `block_mi`, `mi_rate`,
`instantaneous_exchange` and `directed_information_rate`. `instantaneous_mi` and `block_mi` go with
the eighteenth answer. Plain MI is the one function `nmi.mi`. Its argument `window_size` selects
what the two functions computed.

**The three signal classes.** `nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical` are new with the
eighteenth answer. The owner accepted the names in the nineteenth answer. Each name is the kind of a
stream of today: `'continuous'`, `'spike'` and `'categorical'`. No reading of this file showed the
class names. Four of the six readers of the test of the shapes read and wrote calls with them, two
of them in the form that the owner chose. All four answered every question right and wrote every
call right (`established/shape_readers.md`).

## The values of a setting

The third reading showed 44 values, and both readers read 41 right. The fourth reading showed 45
values with the changes of this section. Both readers read 43 right, among them every processor,
every critic and every value of `split_method`, `shuffle_method`, `chunk_method` and
`corruption_method`.

**Four rules for a value.**

1. A value is in lower case with underscores, without capitals and without spaces.
2. `None` means that the setting is not set, and the default then applies. An "off" state is the
   word `'none'`, as `norm_layer='none'` already is.
3. `'auto'` means that the library chooses, and `'full'` means all of it. Six settings use `'auto'`
   and four use `'full'` today, all in this sense. After A-12 the default of `embedding_dims` and of
   `reference_dim` is written `'auto'` as well.
4. One operation has one word in every setting.

| Today | The finding | Suggested |
|--|----|--|
| `whitening=None` | The pages give `None` as the value that switches the whitening off. `nmi.Output(whitening=None)` reads as "not set", and the default `'std'` applies. The value cannot be written. | `embedding_whitening_method='none'` |
| `whitening='std'` and `channel='zscore'` | Both run one transform, the class `ZScore`. One operation has two words. | `'std'` in both, and the class becomes `Standardize`. The owner chose both on 4 Dec 2026 |
| `input_scaling='auto'`, `'none'` | A switch written as two strings. | `use_input_scaling=True`, `False` |
| `temporal_chunking=True`, `False`, `None` | The result reports the same choice as `chunking_mode='contiguous'` or `'permuted'`, and `Split` writes it as `'blocked'` or `'random'`. | `chunk_method='blocked'`, `'random'` in the setting and in the result |
| `encoder='pretrained_backbone'` (P, P) | It selects a torchvision network. The weights are random unless the switch for pretrained weights is on, and the switch is off by default. Both readers read a network with trained weights. | The value goes. The network is named in `encoder` itself, as in `encoder='resnet18'`. The owner decided this on 4 Dec 2026 (row 17 of the suggestions) |
| `split_method='temporal'` of `nmi.dimensionality` (W, W) | It compares X with a copy of X at a lag. Both readers read the past against the future. | `channel_split_method='lagged'` |
| `split_method='index'` of `nmi.dimensionality` (P, P) | The split is the list of `channel_indices_x`. The readers read a split at one index. | The value goes. A list in `first_side_channels` selects this split. |
| `'col_interleaved'` | It abbreviates beside `'row_interleaved'`. | `'column_interleaved'` |
| `'flat top'`, `'not resolved'`, `'too fast'`, `'still rising'` | The values of `curve_diagnosis` contain a space. | `'flat_top'`, `'not_resolved'`, `'too_fast'`, `'still_rising'` |
| `'flat_top'` (P, P) | The verdict says that the estimate differs between the two ends of the top. Both readers read a description of a plateau. | Stays. No better word was tested. |
| `set_verbosity('ERROR')` | Capitals. | `'error'`, with the capitals still accepted |

`shuffle_method='block'` stays beside `split_method='blocked'`. A block shuffle is the name of the
method. `'blocked'` says that rows stay together.

**How the new values were read.** The fourth reading showed them.

- Both readers read `'none'`, `'zscore'` as a value of the whitening, and `'column_interleaved'`
  right.
- Both read `encoder='backbone'` partly right, as the readers of the third reading had read
  `'pretrained_backbone'`. They read a network that the user supplies, and one still read
  pretrained weights. The gain of the new value is that it no longer says that the weights are
  trained. The eighth answer of the owner removes this value, and no reader saw
  `encoder='resnet18'`.
- Both read `'lagged'` partly right. Both readers of the third reading had read `'temporal'`
  wrong. The new readers read the lag and missed that the two views are the same channels.
- The four values of `curve_diagnosis` with an underscore were read as before, apart from
  `'too_fast'` (see the keys of a result).

The value `'index'` and the function `set_verbose` were not shown, because they go. The lower-case
levels of `set_verbosity` were not shown either.

The setting names and the values of this table are decided. The owner agreed on 4 Dec 2026 that
the value `'index'` goes, and decided the other values in the seventh and in the eighth answer
(rows 14 and 17 of "Suggestions that are more than a name"). After the reading the owner chose
`'std'` in place of `'zscore'`. The third reading had shown `whitening_method='std'`,
and both readers read it right. No reader saw `channel_transform='std'`.

## The keys of a result

The result of a call has about 130 attributes, columns and keys. This list is measured. The
author ran every analysis on small data and collected the names. The third reading showed
105 of them with the names of that time, and both readers read 90 right. The fourth reading
showed 116 with the names of this file. Both readers read 103 right, and no key was read wrong
by both.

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

In the tables, "Reading" is the verdict of the fourth reading. Where the third reading showed
another name or gave another verdict, the cell says so.

**The result object.** Attributes of the object that every function returns.

| Today | After | Reading |
|--|--|--|
| `mode` | `quantity` | RR |
| `params` | `settings` | RR |
| `mi_estimate` | `estimate` | RR |
| `runs` | `repeats` | RR |

Kept: `dataframe`, `details`, `config_ids`, `get`, `best`, `summary`, `plot`, `compare`, `animate`, `save`, `load`, `to_dict`, `to_json`.

**Columns of `dataframe`.** One row for each configuration.

| Today | After | Reading |
|--|--|--|
| `mi_mean` | `estimate_mean` | RR |
| `mi_std` | `estimate_std` | RR |
| `mi_raw_mean` | `estimate_raw_mean` | PP |
| `n_runs` | `n_repeats` | RR |
| `n_zero` | `n_zero_repeats` | RR |
| `n_failed` | `n_failed_repeats` | RR |

Kept: `config_id`, `test_mi_mean`, `p_value`.

**Columns of `repeats`.** One row for each repeat, today `runs`.

| Today | After | Reading |
|--|--|--|
| `run_id` | `repeat_id` | RR |
| `mi` | `estimate` | RR |
| `mi_raw` | `estimate_raw` | PP |
| `raw_train_mi` | `train_mi_raw` | PR → PP |
| `all_mi_negative` | `is_all_negative` | RR |
| `eval_size` | `test_eval_rows` | RR |
| `train_eval_size` | `train_eval_rows` | RR |
| `test_eval_blocks` | `n_test_eval_blocks` | RR |
| `train_eval_blocks` | `n_train_eval_blocks` | RR |
| `test_ceiling_mi` | `test_mi_ceiling` | RR |
| `train_ceiling_mi` | `train_mi_ceiling` | RR |
| `test_saturation` | `test_ceiling_fraction` | RR |
| `train_saturation` | `train_ceiling_fraction` | RR |
| `test_trace_saturated_fraction` | `saturated_epoch_fraction` | RR |
| `pr_eig` | `participation_ratio_eig` | RR |
| `pr_singular` | `participation_ratio_singular` | RR |
| `spectrum` | `embedding_spectrum` | RR |
| `window_retention` | `retained_window_fraction` | RR |
| `band_low` | `band_train_mi_low` | PP. The third reading showed `band_low`: PP |
| `band_high` | `band_train_mi_high` | PP |

Kept: `config_id`, `train_mi`, `test_mi`, `best_epoch`, `peak_epoch`, `curve_diagnosis`, `band_first_epoch`, `band_last_epoch`, `n_windows_built`, `n_windows_retained`, `device`, `test_mi_history`.

**Keys added by `rigorous=True`.** `estimate_error` and `n_reliable_repeats` are columns of `dataframe`. `estimate_prediction_error` is one as well after the step F-174 of `7_audit_before_release.md`. `n_chunks` and `chunk_id` are columns of `details[config_id]['trainings']`. The others are columns of `repeats`.

| Today | After | Reading |
|--|--|--|
| `mi_error` | `estimate_error` | RR |
| `mi_error_pred` | `estimate_prediction_error` | PR → RR |
| `n_reliable` | `n_reliable_repeats` | RR |
| `linear_region_found` | `is_linear` | RR |
| `enough_gamma_points` | `has_enough_fit_points` | RR |
| `fit_quality_warning` | `has_large_residual` | RR |
| `leverage_warning` | `has_high_leverage` | RR |
| `max_abs_residual` | `max_residual` | RR |
| `loo_intercept_shift` | `leverage` | PP |
| `gamma` | `n_chunks` | PP → PR |
| `gammas_used` | `n_chunks_used` | PP |
| `chunk` | `chunk_id` | RR |
| `chunking_mode` | `chunk_method` | RR |
| `n_tasks_created` | `n_tasks` | RR |
| `zero_rungs` | `n_zero_chunks` | RR |
| `unresolved_rungs` | `n_unresolved_chunks` | RR |

Kept: `slope`, `is_reliable`, `r_squared`.

**Keys of a quantity that combines several terms.** Conditional MI, interaction information and transfer entropy.

| Today | After | Reading |
|--|--|--|
| `component` | `term` | RR |
| `amplification_factor` | `error_amplification` | RR |
| `amplification_factor_yx` | `error_amplification_reverse` | not read. The fourth reading showed `error_amplification_yx`: RR |
| `i_xypast_yfuture` | `mi_both_pasts_target_future` | not read. The fourth reading showed `mi_xypast_yfuture`: RR |
| `i_ypast_yfuture` | `mi_target_past_target_future` | not read. The fourth reading showed `mi_ypast_yfuture`: RR |
| `i_yxpast_xfuture` | `mi_both_pasts_source_future` | not read. The fourth reading showed `mi_yxpast_xfuture`: RR |
| `i_xpast_xfuture` | `mi_source_past_source_future` | not read. The fourth reading showed `mi_xpast_xfuture`: RR |
| `te_yx` | `estimate_reverse` | not read. The fourth reading showed `estimate_yx`: RR |
| `te_yx_raw` | `estimate_reverse_raw` | not read. The fourth reading showed `estimate_yx_raw`: PP |

Kept: `mi_xw_y`, `mi_w_y`, `mi_x_y`, `failed_term`, `directionality_index`, `row_step`, `row_span`.

Seven keys of this table name the two signals of a function with a direction. Since the nineteenth
answer such a function takes its signals as `source` and `target`, so the keys use these two words
in place of `x` and `y`. `reverse` marks the transfer from the target to the source, the direction
that `both_directions=True` adds. `both_pasts` is the past of the source together with the past of
the target. The author suggested the seven names on 7 Dec 2026 with the two keywords. The owner said
yes to that form and did not remark on the names. No reader has read them.

**Keys of `pairwise` and of `nmi.coding_precision`.**

| Today | After | Reading |
|--|--|--|
| `ch_x` | `channel_x` | RR |
| `ch_y` | `channel_y` | RR |
| `mi_matrix` | `estimate_matrix` | RR |
| `tau` | `corruption_level` | RR |
| `precision_tau` | `coding_precision` | RR. The third reading showed `precision`: WW |
| `threshold_ratio` | `threshold_fraction` | RR |
| `threshold_value` | `threshold_mi` | RR |
| `precision_thresholds` | `coding_precision_by_threshold` | RR. The third reading showed `precision_by_threshold`: RR |
| `corrupt_target` | `corrupted_signal` | the name of the setting |

Kept: `lag`, `n_channels`, `baseline_mi`, `corruption_method`.

A pairwise result of a function with a direction names the two channels of a pair `channel_source`
and `channel_target` (A-03). The two words are the keywords of the call. They come last, as a side
does. No reader has read these two keys.

**Keys of `nmi.dimensionality`, of the embeddings and of the permutation test.**

| Today | After | Reading |
|--|--|--|
| `split_id` | `channel_split_id` | RR. The third reading showed `split_id`: WW |
| `pr_eig_mean` | `participation_ratio_eig_mean` | RR |
| `pr_singular_mean` | `participation_ratio_singular_mean` | RR |
| `mi_best` | `best_restart_mi` | RR |
| `mi_curve` | `mi_running_max` | RR |
| `plateau` | `plateau_mi` | RR |
| `stopped_early` | `has_stopped_early` | RR |
| `saturation_ratio` | `plateau_fraction` | the name of the setting |
| `spectral_metrics_history` | `embedding_spectrum_history` | RR |
| `embeddings_at_bound` | `embeddings_at_reported_dim` | RR. The third reading showed `embeddings_at_bound`: WW |

Kept: `embedding_dim`, `dimension_at_most`, `dimension_at_most_std`, `dimension_at_most_per_split`, `embedding_dims`, `reference_dim`, `n_restarts`, `embeddings`, `embeddings_x`, `embeddings_y`, `p_value`, `null_distribution`, `null_distribution_raw` (PP), `config_keys`, `axis_keys` (PP).

**The keys that the readers did not read right.** These are 13 of the 116. Each was read partly
right by at least one reader, and none was read wrong.

- `estimate_raw`, `estimate_raw_mean`, `estimate_yx_raw` (now `estimate_reverse_raw`),
  `train_mi_raw` and `null_distribution_raw` (P, P each). `_raw` is the value before the floor at
  zero. The readers read the value before the correction for the finite sample, alone or beside the
  right reading. The pages have to say what `_raw` means. No shorter word was found.
- `band_train_mi_low` and `band_train_mi_high` (P, P each). The first is the lower of the two
  training values at the first and the last epoch of the band. The readers read the lower edge of
  a band of training values, as the readers of the third reading had read `band_low`. The gain of
  the new names is that they say which value the band is about.
- `leverage` (P, P). Both readers read the textbook leverage of each point. The value is the
  relative shift of the intercept when the fit leaves out the full data. `intercept_shift`, with
  the setting `warn_intercept_shift_above`, is the exact alternative. The owner has accepted
  `warn_leverage_above`, and the key follows it.
- `n_chunks` (P, R) and `n_chunks_used` (P, P). The first is the number of chunks of one row, and
  the second is the list of those numbers that the fit used. A table with both columns shows the
  meaning.
- `'flat_top'` (P, P) and `'too_fast'` (R, P), two values of `curve_diagnosis`. The first is
  discussed under the values of a setting. The second says that the curve reaches its top within
  the first epochs and falls. One reader read a curve that changes too fast to resolve.
- `axis_keys` (P, P). They are the columns that an analysis adds inside each configuration, such
  as the lag. The readers read the axes of a grid or of an array.

Three keys that both readers of the third reading had read wrong are read right under their new
names. `precision` became `coding_precision`, with `coding_precision_by_threshold` beside it.
`split_id` became `channel_split_id`. `embeddings_at_bound` became `embeddings_at_reported_dim`.
`estimate_prediction_error` and `get(key)` did not change, and both new readers read them right.

## Suggestions that are more than a name

The first audit listed seven suggestions that change more than a name. This audit adds nine,
and the seventh answer of the owner adds one.

| | Suggestion | State |
|--|----|--|
| 1 | `step_size` is always a distance in the unit of `window_size`, and a new `step_fraction` is the fraction. A call with both is refused. | agreed by the owner on 3 Dec 2026. Since the eighteenth answer both are arguments of a function that cuts windows |
| 2 | The options of an estimator are keywords, as in `nmi.Estimator('ksg', n_neighbors=4)`. | agreed by the owner on 4 Dec 2026, in the sixth answer |
| 3 | `warn_chunk_rows_below` (today `min_reliable_samples`) moves from `nmi.Training` to `nmi.Rigorous`. | agreed by the owner on 4 Dec 2026, with the other moves |
| 4 | One definition for the shortfall of the held-out value. `Training(gap_share=0.5)` warns when the held-out value is below this share of the estimate. `held_out_gap=0.1` of `nmi.dimensionality` warns when it falls short of the training value by more than this share. With the second definition the default of `Training` stays 0.5, and any other value v becomes 1 - v. The two settings keep two names. | agreed by the owner on 4 Dec 2026, in the seventh answer: two settings, one definition |
| 5 | `ceiling_mi_fraction` of `nmi.dimensionality` and `ceiling_fraction` of `nmi.Training` are both 0.85 and warn near the ceiling of the estimator. `nmi.dimensionality` reads the threshold, now in `nmi.Evaluation`, and one setting is left. | agreed by the owner on 4 Dec 2026, with the names of `nmi.dimensionality` |
| 6 | The value `'index'` of the channel split goes, and a list in `first_side_channels` selects that split. | agreed by the owner on 4 Dec 2026, in the sixth answer |
| 7 | `n_permutations` is 10 by default, and the call warns below 100. A call that only switches the test on therefore warns about its own default. | The owner decided on 4 Dec 2026, in the thirteenth answer, that the default is 25. The default of `warn_permutations_below` is 20 since the fourteenth answer |
| 8 | Repeats are a setting of the run, as in `n_repeats=5`. Today a user writes `sweep_grid={'run_id': range(5)}`, and the pages call the same thing a repeat. | agreed by the owner on 4 Dec 2026 |
| 9 | `set_verbose` goes, and `set_verbosity` takes its levels in lower case. | agreed by the owner on 4 Dec 2026, in the sixth answer |
| 10 | "Off" is the word `'none'`, because `None` means "not set". This repairs `whitening=None`. | the owner raised no point on it in the sixth answer |
| 11 | Two settings move to `nmi.Output` and one pair moves to `nmi.Processing` (see where a reader looks for a setting). | agreed by the owner on 4 Dec 2026. Since the eighteenth answer the pair is the setting `channel_names` of each signal class |
| 12 | `nmi.Training` becomes two groups, `nmi.Training` and `nmi.Evaluation`. | decided by the owner on 4 Dec 2026 |
| 13 | The second names of 11 fields in `neural_mi/config.py` go, because a setting has one name everywhere. | agreed by the owner on 4 Dec 2026, with `split_method` |
| 14 | `'zscore'` of `Preprocessing(channel=...)` becomes `'std'`, the word that the whitening has today. `'temporal'` becomes `'lagged'`, `'col_interleaved'` becomes `'column_interleaved'`, and the values of `curve_diagnosis` lose their spaces. | decided by the owner on 4 Dec 2026, in the seventh answer. The author had suggested `'zscore'` for both settings, and the owner chose `'std'` as the better known word |
| 15 | The module `nmi.preprocessing` becomes `nmi.transforms`, and the class `ZScore` becomes `Standardize`. | decided by the owner on 4 Dec 2026, in the eighth answer (see below) |
| 16 | The final message and the summary of `nmi.dimensionality` name the next smaller size that was fitted, when the grid skipped sizes below the reading (see the section on the function). | agreed by the owner on 4 Dec 2026 |
| 17 | A network of torchvision is a value of `encoder`, as in `encoder='resnet18'`. `use_pretrained_weights` loads its weights. A new switch, `freeze_encoder`, keeps any encoder fixed while a head is trained on top of it. The value `'pretrained_backbone'` and the setting `backbone` go. | the idea of the owner on 4 Dec 2026, in place of a new name for the value. The owner confirmed the details in the eighth answer (see below) |

No row waits for a word of the owner. Each row is decided, or the owner raised no point on it.

**The rows that the seventh answer decided.**

- *Row 4.* Two settings are left, with one definition. `warn_held_out_shortfall_above` of
  `nmi.Evaluation` checks every trained network of every call and has the default 0.5.
  `warn_reference_held_out_shortfall_above` of `nmi.dimensionality` checks the reference fit of
  that function and has the default 0.1. Both warn when the held-out value falls short of the
  training value by more than this share. Today `Training(gap_share=0.5)` is written the other
  way round and warns when the held-out value is below this share of the training value. A value
  v of today becomes 1 - v, and the default stays 0.5.
- *Row 14, `'std'`.* `whitening='std'` and `Preprocessing(channel='zscore')` run one transform,
  the class `ZScore`. The owner chose `'std'` as the one word for both settings. The class needs
  the same word, and the owner agreed in the eighth answer that it becomes `Standardize`.
- *Row 14, `'lagged'`.* The value belongs to `split_method` of `nmi.dimensionality`. Without y,
  it compares x with the same x `lag` steps later. Both readers of the third reading read
  `'temporal'` as the past of the recording against its future.

**Row 17, a network of torchvision.** Today the value `'pretrained_backbone'` bundles three
things. The network comes from torchvision. ImageNet weights can be loaded into it. It is always
frozen, also with random weights, and a trainable MLP head maps its features to the embedding.
The weights are random unless `pretrained=True`, and the default is `False`, so the word
pretrained in the value is false for a user who sets nothing else. The author had offered two
names for the value. The owner answered that the kind of encoder is the wrong place for this
word, because a ResNet is one more architecture beside `'cnn'`. The owner suggested three choices
that do not depend on each other.

1. *The network.* `encoder` takes the name of a network of torchvision beside the names of the
   library, as in `encoder='resnet18'`. The value `'pretrained_backbone'` goes, and so does the
   setting for the name of the network (`pytorch_predefined` today, `backbone` in the tables
   above).
2. *The weights.* `use_pretrained_weights=True` loads them. For an encoder that has no pretrained
   weights the call stops, and the message lists the encoders that have them.
3. *What is trained.* A new switch, `freeze_encoder=True`, keeps the encoder fixed. The library
   then trains a head on top of it. This is the MLP head that only the backbone encoder has
   today, with the sizes `hidden_dim`, `n_layers` and `embedding_dim`. The switch works with
   every encoder, also with `custom_encoder`.

The author agreed with this split and added four details. The owner confirmed them in the
eighth answer.

- Both switches are off by default, so every encoder is trained from scratch unless the user
  asks for more. What the backbone encoder does today is then written
  `encoder='resnet18', freeze_encoder=True`.
- The change is more than a name. A network of torchvision can be trained, and today it cannot.
  Its default changes from frozen to trained. A custom encoder can be frozen.
- The two switches describe the encoder beside which they are written. A Y side with an encoder
  of its own (`encoder_y` or `custom_encoder_y`) has switches of its own,
  `use_pretrained_weights_y` and `freeze_encoder_y`. Both are off unless set.
- A frozen encoder with random weights is allowed and warns. Today it is the silent default of
  the backbone encoder.

```python
model=nmi.Model(encoder='resnet18')                               # trained from scratch
model=nmi.Model(encoder='resnet18', use_pretrained_weights=True)  # ImageNet weights, trained further
model=nmi.Model(encoder='resnet18', use_pretrained_weights=True,
                freeze_encoder=True)                              # only the head is trained
model=nmi.Model(encoder='mlp', use_pretrained_weights=True)       # stops: no pretrained weights for 'mlp'
model=nmi.Model(custom_encoder=MyNet, freeze_encoder=True)        # a network of the user stays fixed
model=nmi.Model(encoder='resnet18', use_pretrained_weights=True, freeze_encoder=True,
                encoder_y='mlp')                                  # images on x, spikes on y
```

In the last call the two switches describe `encoder`, the network of the X side. The MLP of the Y
side is trained from scratch.

`freeze_` is a verb of its own in the rules of a name, beside `gaussianize`, `rotate_` and
`convert_`. The records and the tables of this file contain the change. `pytorch_predefined`
goes, and `use_pretrained_weights_y`, `freeze_encoder` and `freeze_encoder_y` are new. The work
is more than a rename, and step A-11 of `5_api_pages_release.md` describes it.

**Row 15, the module.** One module is left, under a new name. Three things share one word today.

| What it is | Today | With the change |
|--|--|--|
| the group of settings, a class | `nmi.Preprocessing(...)` | stays |
| the argument of every function | `preprocessing=` | stays |
| the module that contains the six transform classes | `nmi.preprocessing` | `nmi.transforms` |

The group says which transform is applied, by a name such as `'std'` or by an object. The module
is where the objects are. A user writes it for a transform with a setting, as in
`nmi.transforms.ARWhitening(order=4)`, or for a transform of their own. The module and the class
`nmi.Preprocessing` differ by one capital letter today. Transform is already the word of the
library for these objects, in `channel_transform`, in `time_transform` and in the base class
`Transform`. The owner noted that the word can carry another meaning. In torchvision it means an
augmentation. Keeping `nmi.preprocessing` was the alternative, and the owner chose `nmi.transforms` in
the eighth answer. The pages name the module four times. The functions of the file that no page
shows to a user, such as the data check, stay in a module that is not public. With the same
answer the class `ZScore` becomes `Standardize`. The six classes of the module are then
`Transform`, `Standardize`, `ZCA`, `PCA`, `Copula` and `ARWhitening`.

Two more observations belong to other points of `README.md`. `window_size` and the step are written
in the settings of each stream, although every stream of a call must share them (point 2, phase W).
The numbers of the default grid of `nmi.dimensionality` were arguments of that function in
`call_forms.py`. Since the sixteenth answer they are constants of the module (point 1).

## Names that no reader has seen

13 names of a setting are left. Three are the ones that the eighth answer of the owner added:
`use_pretrained_weights_y`, `freeze_encoder` and `freeze_encoder_y`. The fourth is
`interpolation_method` of the tenth answer. The fifth is `warn_retained_window_fraction_below` of
the twelfth answer. The fourteenth answer added `equalize_rows` and `warn_networks_above`. The
sixteenth answer added `warn_window_start_spike_fraction_above` and `start_pad_fraction`. The
eighteenth answer added `timestamps` and `channel_names`. The readers had read both with a side at
the end. The nineteenth answer added `source` and `target`. `names_grammar.py` lists the 13. The
fourth reading showed every other setting under its name after the renaming. The two exceptions are
`channel_split_method` and `n_channel_splits`, and the third reading had shown those.

The fourth reading showed every function, class and value that this file renamed up to then under
its new name. The module name `nmi.transforms` was read as a part of `transforms.ZCA()`. Of the 74
keys of a result that change, the readers read 72 under the new name. The other two,
`corrupted_signal` and `plateau_fraction`, report a setting, and the readers read the setting. The
nineteenth answer changes seven of the 72 again. Step A-03 adds two keys for the channels of a
directed pair. No reader has read these nine keys (see "The keys of a result").

The seventh and the eighth answer of the owner came after the reading. No reader saw the values
`channel_transform='std'` and `encoder='resnet18'`, the three new settings or the class
`Standardize`. Each is a usual word of the field. A user of PyTorch freezes a network and loads
pretrained weights, and a ResNet is known by its name in torchvision. `interpolation_method` is
built by the rule for a choice of how a step is done, and interpolation is the usual word for the
operation. `warn_retained_window_fraction_below` is built by the rule for a threshold that only
warns. Its middle is the key `retained_window_fraction` of a result. `equalize_rows` has a verb of
its own. `warn_networks_above` and `warn_window_start_spike_fraction_above` are built by the rule
for a threshold that only warns. `start_pad_fraction` is built by the rule for a share. `timestamps`
and `channel_names` are two names that both readers read right, without the side at their end.
`source` and `target` are the words that the code of today uses for the two signals of a transfer
entropy, in `te_spec(..., source='x', target='y')` (analysis/transfer.py:28). No further reading is
planned for these names.

## For the session that renames

Nothing is released, so a new name replaces the old one in one pass over the package, the tests,
the tutorials and the pages, and no old name stays. The pass comes after the form of a call is
settled (point 1), because both touch the same lines.

- The map of the settings is `names_readings.jsonl`, with the fields `today` and `final`. A setting
  that goes has no `final`, and a new setting has no `today`. `moves_to` is the place that a setting
  moves to. The place is a group, one or several classes of a signal, or "a quantity function".
  `note` says what else changes with the setting.
- The map of the keys of a result is the section above. `names_other_readings.jsonl` contains the
  readings.
- `python plan/part2/names_grammar.py` must pass after any change of a name. It stops when a name
  breaks a rule that covers it, when a name has no part that the rules know, and when two
  settings share a name by accident.
- A setting that a later step adds follows the rules of this file as well.
- Every warning names the `warn_` setting that it compares, with its group, as in
  `Evaluation(warn_ceiling_fraction_above=0.85)`. The warnings of today do this with the names of
  today. A reader of a bare `warn_` name does not know its group, and the warning is where a user
  meets the threshold.
- The pages show `grouped_warnings()` in a `with` statement and say what `_raw` means in a key.
- Two changes of the eighth answer are more than a rename. The encoder is chosen, loaded and
  frozen by three settings (step A-11). The file `neural_mi/preprocessing.py` is divided. Its
  data check moves to `data/` (L-09), and the rest becomes the public module `nmi.transforms`
  (N-07). The six transform classes are the public names of that module, with `ZScore` under the
  name `Standardize`. Three helpers stay in the file and are no public names.
- The description of a signal is no group. `nmi.Processing` goes. Its settings are the arguments of
  `nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical`, or arguments of the function. `signals.md`
  has the table of all 33 settings. `established/signal_settings.py` checks the record against the
  schema of the library.
- A name that is written in the wrong place gets one answer in every place (`README.md`, "One answer
  for a name that a place does not have"). `call_forms.py` tests the rule on every name of the
  record.
- The field `open` of a line of `names_readings.jsonl` says what the owner has not decided for that
  setting. After the sixteenth answer two lines have an open text. Both are about a name that the
  owner has seen and has not confirmed: `warn_window_start_spike_fraction_above` and
  `start_pad_fraction`.
