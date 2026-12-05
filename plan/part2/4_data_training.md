# Phases W and T: the data layer, the trainer and the task

Phase W leaves one builder of windows and one rule for the width of a window. Phase T splits the
two longest functions of the package along their seams. Phase W comes after phase E, because by
then every mode reads its rows from the row plan and the second builder has no other user.

## Phase W: one window grid and the data layer

**State on 4 Dec 2026.** This phase is rewritten around the rule that a window contains recorded
samples only. The owner decided the details of the rule on 4 Dec 2026 (`README.md`). The rewrite
waits for the shape of `nmi.Processing`. The paragraphs **After Part 1** below give the state of
each step as it is written today.

**A spike at the start of a window.** A window of spike times stores a spike exactly at its start as
0.0, the value of a slot without a spike, so the estimate reads the spike as no spike. The owner
decided on 5 Dec 2026 what the library does about it (the sixteenth answer). A default call stores
its windows as today. It warns when more than 1% of the spikes of a stream are stored so. The
warning names a pad that a user can set. `padding_value=-1.0` stays the other option. W-11 is the
step. The rewrite of this phase does not change it.

A window is cut on one of two routes today. Streams on a regular clock that start together are
windowed by sample number (the *unfold* route). Every other set of streams is put on one grid in
time (the *grid* route). `run()` chooses the route from the data, and `create_dataset` always
takes the grid route. The two routes disagree on the width of a window, and W-01 and W-02 remove
that disagreement.

### W-01 One rule converts a duration to samples

**After Part 1.** Step C-01 of Part 1 made `seconds_to_samples` call `slots_in_window`
(data/shift_windowing.py:51). The first two rows of the table now return 13, 3, 14 and 3, and eight
of the nine expressions follow the rule. The rows that `BundleShifter` keeps still round down
(data/shift_windowing.py:285), and the `full_trajectory` message computes its width with its own
`np.ceil` (data/temporal.py:1001). The numbers of this step changed in C-01 already. What remains is
the one function `samples_in`, the two expressions above, and the log message of item 4 on the grid
route. The unfold route has that message (data/plan.py:267-272).

**Why.** Nine expressions turn a duration into a number of samples or bins. They follow three
different rules. The table gives what each returns for a duration of 12.5, 2.5 and 13.5 samples,
and for 0.3 divided by 0.1. A script produced it by calling each function, and its output is in
`plan/evidence/conversions.txt`.

| Expression | Where | 12.5 | 2.5 | 13.5 | 0.3 / 0.1 |
|---|---|---|---|---|---|
| `seconds_to_samples` | data/shift_windowing.py:37-51 | 12 | 2 | 14 | 3 |
| `permutation._window_rows` | analysis/permutation.py:163 | 12 | 2 | 14 | 3 |
| the rows that `BundleShifter` keeps | data/shift_windowing.py:283 | 12 | 2 | 13 | 3 |
| `slots_in_window` | data/temporal.py:69-86 | 13 | 3 | 14 | 3 |
| the samples of a continuous window | data/temporal.py:379 | 13 | 3 | 14 | 3 |
| the samples of a categorical window | data/temporal.py:985 | 13 | 3 | 14 | 3 |
| the bins of a binned spike window | data/temporal.py:826 | 13 | 3 | 14 | 3 |
| the width in the `full_trajectory` message | data/temporal.py:1001 | 13 | 3 | 14 | 3 |
| `RowGeometry.rows_per_span` | data/rows.py:49 | 13 | 3 | 14 | 3 |

The first two round to the nearest even number, the third rounds down, and the others round up.
For 25 Hz data and a window of 0.5 s, `run()` therefore trains on windows of 12 samples, and
`create_dataset` returns windows of 13 samples.

The owner's rule is that a window contains every sample whose time stamp falls inside it. A
window of 0.5 s that starts on a sample of 25 Hz data contains the samples at 0 s, 0.04 s and so
on up to 0.48 s, so it has 13 samples. Six of the nine expressions already follow this rule.

**Change.**
1. Establish first that the table is still correct by calling the nine expressions again.
2. Add one function to `data/grid.py`.

   ```python
   def samples_in(duration: float, period: float) -> int:
       """The samples stamped inside a window of `duration` that starts on a sample."""
       return max(1, int(math.ceil(duration / period - 1e-9)))
   ```
3. Make all nine expressions call it. On the unfold route the step is converted by the same
   function, and a step that is left unset is one window, so the windows tile the samples. On
   the grid route the step stays a duration.
4. Say once per call, in a log message, when a window or a step is not a whole number of
   samples, and give the number of samples that is used.
5. Keep dropping the incomplete window at the end of a recording. A window needs a fixed width,
   so keeping it would need a rule for padding. With `shift_windows` on, each epoch moves the
   rows by up to one step, so samples beyond the last unmoved window are read in training.

**Tests.** Add a parametrised test of `samples_in` with the four columns of the table. Add a
test that `run()` and `create_dataset` give the same width for 25 Hz data and a window of 0.5 s.

**Pages.** State the rule where `reference/USING.md` introduces `window_size`.

**Numbers.** They change on the unfold route wherever a window or a step is not a whole number
of samples: 12.5 samples gave 12 and now give 13, and 2.5 gave 2 and now give 3. `run()` takes
this route for regular streams that start together. The grid route and `create_dataset` already
round up. Data whose windows are whole numbers of samples are unaffected.

**Done when.** `grep -rn "int(round" neural_mi/data/` shows no conversion of a duration, and the
new tests pass.

### W-02 `create_dataset` reads the row plan

**Why.** `create_dataset` (data/handler.py:754-888) builds its windows with a second builder and
never asks `RowPlan` for the route. `reference/USING.md:1034` tells users to check widths and
retention with it, but it can report other windows than the ones `run()` trains on. The offset
path also depends on it (`offsets.grid_rows`, analysis/offsets.py:102).

**Change.**
1. Establish first every attribute and method that `reference/USING.md` (lines 1032-1067),
   tutorial 04 (17 calls) and the tests (57 calls in 12 files) read from what `create_dataset`
   returns. The audit found `stream(name).data`, `stream_names`, `x_window_width`,
   `y_window_width`, `n_windows_built`, `n_windows_retained` and `window_retention`.
2. Make `create_dataset` build a `RowPlan` and return a small object with those attributes,
   filled from `RowPlan.rows()`.
3. Give `RowPlan` an option that keeps every window, for `grid_rows`. It replaces
   `validate_windows=False` and skips the filter at data/plan.py:311-322.
4. Move the function to `data/create.py`.

**Tests.** Add a test that `create_dataset` and `run()` see the same rows for regular streams
that start together, for a stream that starts late and for a spike stream. Update
`tests/test_data_processors.py`.

**Numbers.** `create_dataset` now returns what `run()` trains on, so its output changes for
regular streams that start together.

**Done when.** `create.py` imports `RowPlan` and no dataset class of `handler.py`.

### W-03 Delete the second builder of windows

**After Part 1.** `WindowManager.update_parameters` is also called by
`tests/test_data_processors.py:792`, and the datasets register as observers at data/temporal.py:155.
This step removes both with the builder. `reference/INTERNALS.md` names `create_dataset` at line 335
today.

**Why.** After W-02 nothing uses `AlignedStreams._initialize_windows` and `_build_windows`
(data/handler.py:321-376). The two methods repeat `RowPlan._rows_grid` (data/plan.py:288-337).

**Change.** Delete `AlignedStreams`, `StreamBundle`, `PairedTemporalDataset`,
`AlignedStaticStreams`, `_NamedStreams`, `_PairAccessors`, the observer part of `WindowManager`,
`update_parameters` and `set_window_size`.

**Tests.** These classes are named 9 times in one test file (`tests/test_data_processors.py`).
Delete the tests that exercise only them, and keep the tests of the documented behaviour of
`create_dataset`.

**Pages.** `reference/INTERNALS.md:53-57` and `:331` describe the classes.

**Done when.** `grep -rn "AlignedStreams\|StreamBundle\|PairedTemporalDataset" neural_mi/` shows
nothing.

### W-04 One dataset class

**Why.** The trainer sees a `PairedDataset` of two `StaticDataset` objects, and other modules
patch attributes onto it: `_window_shifter`, `_row_identity` and the retention counts
(data/plan.py:347-350, data/shift_windowing.py:233). The trainer writes `x_dataset.data` directly
(training/trainer.py:882-883). `BaseStaticDataset` has one subclass and an empty
`_process` stub (data/static.py:42).

**Change.** Add `data/dataset.py` with one class `RowsDataset` whose declared fields are the X
rows, the Y rows, the shifter, the identity and the retention, with one method that replaces the
rows for an epoch. Delete `PairedDataset`, `StaticDataset` and `BaseStaticDataset`.

**Tests.** Update `tests/test_trainer.py`, `tests/test_plan.py` and
`tests/test_shift_windowing.py`.

**Done when.** No module sets an attribute of a dataset from outside its class.

### W-05 The windowers share their clock, their search and their encoder

**Why.** `data/temporal.py` (1,172 lines) contains four windowers that repeat each other. The clock
and period are set up for continuous streams (lines 334-352) and again for categorical streams
(951-962), and `plan._clock` (data/plan.py:550) and `stream_period` are two more versions. Only
the continuous copy checks `period_tolerance`. The three categorical movers repeat one loop
(1025-1160) and duplicate `make_categorical_encoder`. The two spike classes repeat the search
and the scatter into windows (719-738 and 855-869). The resolution of `data_device` is written in
`temporal.py:143` and `static.py:26`.

**Change.**
1. Split the file into `data/processors/continuous.py`, `spikes.py`, `binned.py` and
   `categorical.py`, with their base class.
2. Keep one function for the clock and the period in `data/grid.py`. Establish first what the
   `period_tolerance` check does, and decide whether a categorical stream must pass it.
3. Keep one encoder for categories that both routes call, and one helper for the search and the
   scatter of spikes.

**Tests.** `tests/test_data_processors.py`, `tests/test_empty_windows.py` and the snapshot guard
this step.

**Done when.** `data/temporal.py` does not exist and each of the four patterns is written once.

### W-06 The spike processor declares its two forms

**After Part 1.** Steps B-16 and B-17 of Part 1 did most of this step. Both forms now read
`n_seconds`. `_warn_unused_spike_settings` (data/handler.py:560) warns about a setting that the
chosen form does not read, and the pages have the entry and the marks (reference/MESSAGES.md:748 and
the spike table of reference/PARAMETERS.md). The check of Done when passes today. What remains is
item 2, the two forms declared in the processor's record of R-04, and item 3.

**Why.** The name `'spike'` covers two processors. The audit read that with `bin_size` set, the
settings `n_seconds`, `max_spikes_per_window`, `exclude_bursty_neurons` and `no_spike_value` are
ignored, and that without it `normalize_bins` is ignored. A setting that is accepted and then
ignored is the kind of fault that this plan removes.

**Change.**
1. Establish the two lists first, by reading which settings each of the two classes takes
   (data/handler.py:643-657).
2. Declare the two forms in the processor's record of R-04, each with its own settings. Keep
   the one name `'spike'`, with `bin_size` choosing the form.
3. Drive `_warn_unused_spike_settings` (data/handler.py:560) from that record.

**Pages.** Mark in the spike table of `reference/PARAMETERS.md` which form reads each setting.
Add the warning to `reference/MESSAGES.md`.

**Done when.** A call with `bin_size` and `max_spikes_per_window` warns.

### W-07 The settings of a stream are resolved once

**After Part 1.** Three messages are raised where a dataset is built, so a call raises them once
for each stream and each task. They are the warning about low retention (`report_retention`,
data/handler.py:58), the warning about a `step_size` that can be read in two ways
(data/handler.py:133), and the two warnings about a spike setting or a time vector that the stream
does not read (data/handler.py:560 and 585). Three sets in `data/handler.py` suppress their repeats
inside one process (`_RETENTION_WARNED`, `_AMBIGUOUS_STEP_WARNED` and `_UNUSED_SPIKE_WARNED`, lines
39-55), and `run()` empties them at the start of a call (run.py:1065). Part 1 added the third set.
This is a second mechanism beside `collect_repeats`, and what a user sees depends on `n_workers`.
A call with four tasks shows the spike warning once with one worker. With two workers it adds that
the warning was raised 3 times, and with four workers 5 times
(`plan/part2/established/warn_once_workers.py`). Add item 4 to the Change: raise the messages
about settings where the streams are resolved, raise the retention warning where the rows are
planned, and delete the three sets with `reset_retention_warnings`. The messages then appear once
for a call, whatever `n_workers` is. The owner has not seen this item yet.

**Why.** The rule that Y and W read with X's processor and settings is in
`defaults.stream_processing`, but six places apply it: `run.py:1053-1058`,
`analysis/lag.py:58-62`, `analysis/sweep.py:49-51`, `analysis/offsets.py:40-58`,
`handler._stream_specs_from_pair` and `RowPlan.of_pair`. The dataset constructors also repeat
defaults as literals (`min_coverage_fraction=0.2`, `encoding`).

**Change.**
1. Resolve every stream once in `resolve_call` (E-12) with `resolve_stream`
   (data/plan.py:85-92), and pass resolved `Stream` objects from there on.
2. Remove the other calls of `stream_processing`.
3. Make each windower take a resolved `Stream` instead of keyword arguments with defaults.

**Done when.** `stream_processing` is called from one place.

### W-08 One vocabulary for the kind of a stream

**Why.** `preprocessing.stream_kind` (preprocessing.py:324) answers series, rows or spike.
`defaults.stream_kind_of` answers continuous, spike counts and other values. Both describe the
same property of a stream.

**Change.** Keep the vocabulary of `stream_kind_of` as the `kind` of the processor's record
(R-04) and derive what the data check needs from it.

**Done when.** `stream_kind` is defined once.

### W-09 The modules of `data/` in layers

**Why.** `handler.py` and `plan.py` import each other (handler.py:531 and 866, plan.py:128, 289 and
340), and `shift_windowing.py` imports `handler` and `static` inside a function (224-225).

**Change.** Arrange the modules from the bottom up as `arrays`, `grid`, `processors/`,
`shifters`, `rows`, `dataset`, `plan`, `offsets`, `check`, `streams`, `create`. Move `one_grid`,
`resolve_step_size`, `stream_period`, `refuse_mixed_streams` and `rows_line_up` to `grid.py`, and
the shifters (`WindowShifter`, `BundleShifter`, `RowPhaseShifter`, `GridShifter`, `RoleShifter`)
to `shifters.py`. Move every import in `data/` to the top of its module.

**Done when.** The allowlists of S-03 hold no entry for `data/`.

### W-10 The augmentations read their defaults from the schema

**After Part 1.** Item 2 is established. `random_flip_h` flips the height axis of a 4-D batch (dim
2) and `random_flip_v` flips the width axis (dim 3), as the docstring says (augmentations.py:15),
and a 3-D batch skips both. A reader who knows torchvision expects a horizontal flip to mirror the
width axis, so the two names can be read the other way round. The owner decided on 4 Dec 2026,
in the thirteenth answer, that they are renamed (item 2). The check of Done when cannot see
these defaults. S-05 reads signatures, and the defaults
here are arguments of `dict.get` (augmentations.py:92-183). Add a test of the augmentation defaults
instead.

**Why.** `apply_augmentations` writes its defaults inline. Only `kernel_size` is read
from the schema (augmentations.py:158). The audit also read that `random_flip_h` flips the
second axis and calls it the height.

**Change.**
1. Read every default of an augmentation from the schema.
2. Rename the two flips. `random_flip_h` flips an image top to bottom and becomes
   `random_flip_vertical`. `random_flip_v` flips it left to right and becomes
   `random_flip_horizontal`. The letter of each old name is the first letter of the other new
   name, so check each call site by what it flips. No old name stays.

**Done when.** The test of S-05 lists no augmentation default.

### W-11 A spike at the start of a window gets a warning and a pad

**Decided.** The owner asked for a message and for an option in the fifteenth answer and chose both
in the sixteenth answer (5 Dec 2026, `README.md`, "The sixteenth answer"). A default call stores its
windows as it does today. The owner has not confirmed the two names of this step,
`warn_window_start_spike_fraction_above` and `start_pad_fraction`. The rewrite of this phase does
not change the step. It adds two settings of a spike stream and writes them where the settings of a
stream are written when it runs.

**Why.** A window of spike times has one row of slots for each neuron. A slot contains the time of a
spike since the start of the window. A slot without a spike contains the padding value
(`no_spike_value` today, `padding_value` after N-02), with the default 0.0. A spike exactly at the
start of a window is therefore stored as 0.0 and reads as a slot without a spike. Three parts of the
library find the slots without a spike by their value: the input scaling of spike times
(`ChannelScaling`, models/embeddings.py:1244 and 1263), the mask of the DeepSets encoder
(models/embeddings.py:899) and the corruption of `coding_precision` (data/corruption.py:58). The
estimate therefore reads such a spike as no spike.

Many spikes are at a start when the spike times of a recording are on a clock and a window is a
whole number of ticks. About one spike in N is then at a start for a window of N ticks.
`established/spike_at_window_start.py` measured the loss on a benchmark with an exact value. With a
window of 10 ticks the windows store 859 of the 8037 spikes of X as 0.0. The estimate is then 0.369
bits where the exact value is 0.477. The default shift of the windows does not remove the fault. The
shift moves the windows that the network is trained on, but the estimate is measured on the windows
without a shift (training/trainer.py, `_eval_x_source`).

**Change.**
1. Count the spikes that read as no spike. For each spike stream, take the rows of the call at the
   offset 0, the windows on which the estimate is measured. Count the stored spike times that are
   equal to the padding value. Count all stored spike times as well.
   `SpikeWindowDataset.move_data_to_windows` writes every stored time (data/temporal.py:692-756), so
   it knows the slots that contain a spike. A spike that several overlapping windows contain counts
   once for each window.
2. Warn when the share is above `warn_window_start_spike_fraction_above`, a new setting of a spike
   stream with the default 0.01. The message is a Python warning, because the estimate reads these
   spikes as no spike (principle 4 of `README.md`). It gives the count, the share and the stream.
   Its last sentence names the pad. The owner read this draft: "859 of the 8037 spikes of x (10.7%)
   are exactly at the start of their window. A window stores such a spike as 0.0, the value of an
   empty slot, so the estimate reads it as no spike. `start_pad_fraction=0.05` stores every spike 5%
   of a window later, so that no spike is stored as 0.0." The final text also names the threshold
   with its value, as every warning names the `warn_` setting that it compares (`names.md`, "For the
   session that renames"). The threshold is needed because the window grid of a call on spike
   streams alone starts at the earliest spike of one of its streams (data/temporal.py:669,
   `get_temporal_extent`), so such a call always has a spike at a start.
3. Add the pad as `start_pad_fraction`, a new setting of a spike stream with the default 0.0. A slot
   then contains the time of its spike since the start of the window plus this fraction of the
   window size (data/temporal.py:751). A slot without a spike contains the padding value as before.
   With a pad above 0 and the default padding value no stored time is 0.0. `GridShifter.windows_at`
   writes the moved windows of the training with the same function (data/plan.py:480 and 509), so
   they have the pad too.
4. `coding_precision` corrupts the time since the start of the window. `corrupt` rounds a stored
   value to the centre of its bin of width tau (data/corruption.py:53). With a pad in the stored
   value the edges of the bins would move by the pad. Subtract the pad before the corruption and add
   it again afterwards, so that a call with the pad rounds and jitters the same times as a call
   without it.
5. `padding_value=-1.0` stays the other option that a user can choose. This step changes nothing in
   it. No stored time is then equal to the padding value, so the count of item 1 is zero and the
   call does not warn.

**Tests.**
- Spike times on a clock with a window of 10 ticks give the warning with the count, the share and
  the name of the stream. The same call gives no such warning with `start_pad_fraction=0.05` and
  none with a padding value of -1.0.
- A call on the spikes of `generate_spike_pair` gives no such warning. One spike of each side is at
  a start there.
- The stored windows with a pad are the stored windows without it plus the pad in every slot that
  contains a spike. Every other slot contains the padding value.
- For both corruption methods the corrupted windows of `coding_precision` with a pad are the
  corrupted windows without it plus the pad, for the same draw.

**Pages.** The spike table of `reference/PARAMETERS.md` gets the two settings. Its row of
`no_spike_value` (line 101) says that a spike at the start of a window is stored as this value by
default. `reference/MESSAGES.md` gets the entry of the warning. `tests/test_docs_drift.py` checks
its heading. The paragraphs on a spike window in `reference/USING.md` (411-417) and
`reference/THEORY.md` (1152) say what a slot contains with a pad. `reference/TESTING.md` lists the
new tests.

**Numbers.** No number of a default call changes. A call that sets the pad stores other windows, so
its estimate changes. `established/spike_at_window_start.py` measured a pad of 5% of the window with
the MLP encoder and the input scaling, as the mean of five seeds. On the clock benchmark with a
window of 10 ticks the estimate rose from 0.369 to 0.458 bits (exact 0.477). With a window of 100
ticks it rose from 0.496 to 0.533 bits (exact 0.582). On the spikes of `generate_spike_pair` with
`coding='timing'` it was 0.985 bits against 1.001 (exact 1.152).

**Done when.** The four tests pass and the snapshot of S-02 is unchanged.

## Phase T: the trainer and the task

`Trainer.train` is one method of 989 lines with 44 keyword arguments (training/trainer.py:247-1235),
and `run_training_task` is one function of 456 lines (analysis/task.py:152-607). Both have clear
seams. Each step below moves one part out without changing what it computes, and the snapshot of
S-02 guards every step. A step may claim that the numbers are unchanged only after it has checked
that the random draws keep their order.

### T-01 The split helpers become functions

**After Part 1.** `held_out_rows`, `rows_to_fill_a_batch` and `too_few_held_out` are already
functions of `training/trainer.py` (lines 66, 76 and 89). The three split methods are still methods
(lines 1480, 1485 and 1534). Move all six to `training/split.py`. The importers of the three
functions follow: run.py:1560 and 1587, analysis/rigorous.py:671, and the docstring at
training/epochs.py:187.

**Why.** `_create_random_split`, `_create_blocked_split`, `_select_eval_indices`,
`held_out_rows`, `rows_to_fill_a_batch` and `too_few_held_out` are methods of the trainer, but
`analysis/dimensionality.py:109-119` calls them on a stand-in object that contains only a
generator. `_rng_of` (trainer.py:57) exists for that call.

**Change.** Move the six to `training/split.py` as functions that take a generator. Update
`dimensionality.py`, `analysis/rigorous.py:671-676` and the trainer, and delete `_rng_of`.

**Tests.** `tests/test_held_out.py` and `tests/test_trainer.py` guard this step.

**Done when.** `grep -n "SimpleNamespace" neural_mi/analysis/dimensionality.py` shows nothing.

### T-02 `train()` takes the settings as one object

**Why.** `train()` has 44 keyword arguments with literal defaults, and `task.py:406-472`
forwards each one and resolves again the defaults that the trainer already has. The docstrings
repeat default values that can drift from the schema.

**Change.**
1. Change the signature to `train(dataset, settings)`, where `settings` is the resolved mapping
   of the task. The trainer reads each value with `setting(settings, name)`.
2. Replace the forwarding in `task.py` by one argument.
3. Add a helper for the tests that returns the schema's defaults with overrides.

**Tests.** `Trainer(` is built 16 times in five test files. Update the calls of `train`.

**Done when.** `train` has two parameters, and the test of S-05 lists no default of the trainer.

### T-03 Evaluation in blocks is one function

**After Part 1.** The loop over evaluation blocks exists already as `Trainer._eval_blocks`
(trainer.py:1398), and both sides use it. What remains is one parser for `eval_train` and
`track_embeddings` (trainer.py:617-686) and one place that computes the number of blocks.
`_blocks_of` is called for it in several places today (trainer.py:580 and 955-965).

**Why.** Two nearly identical blocks parse `eval_train` and `track_embeddings`
(trainer.py:617-686), and the evaluation of a partition in blocks is written for the training
side and for the held-out side.

**Change.** Write one parser for the two settings and one function that evaluates a set of rows
in blocks of at most `max_eval_samples`.

**Tests.** `tests/test_blocked_evaluation.py` guards this step.

**Done when.** The trainer has one loop over evaluation blocks.

### T-04 The checkpoint keeper, the diagnosis and the embedding tracker leave `train()`

**Why.** `train()` also keeps and drops checkpoint copies (lines 735-864), diagnoses the curve
and gives its warnings (943-1115), and tracks and rotates embeddings (806-833 and 1160-1196).

**Change.** Move each part to its own function or small class, one commit each. Put the
diagnosis in `training/epochs.py`, beside the rule for the reported epoch.

**Tests.** `tests/test_best_epoch.py`, `tests/test_epoch_rule.py` and
`tests/test_embedding_extraction.py` guard this step.

**Done when.** `train()` is the epoch loop with calls to these parts, in under about 200 lines.

### T-05 Precision and dimensionality use public hooks of the trainer

**Why.** `run_precision_analysis` reads `trainer._safe_eval_mi` and
`trainer.last_train_indices`, and takes the trainer, the dataset and the frozen evaluation rows
out of the result dict under the keys `_trainer`, `_dataset`, `_frozen_eval_x` and
`_frozen_eval_y` (analysis/precision.py).

**Change.**
1. Give the trainer a public method `evaluate(x, y, max_rows)`.
2. Return from `train()` a small record with declared fields, among them the indices of the
   training rows and the frozen evaluation rows.
3. Return the trainer itself in a declared field when the task asks for it.

**Tests.** `tests/test_precision.py` guards this step.

**Done when.** `grep -rn "trainer\._" neural_mi/analysis/` shows nothing.

### T-06 `run_training_task` becomes a short function

**Why.** After E-05 and E-13 the function still infers the sizes of the inputs (task.py:244-289),
runs the KSG branch (291-292), builds the critic and the decoders (293-389), trains, extracts
embeddings and assembles the result, all inline.

**Change.** Write one function for each of these parts and call them in order. Delete the
`del dataset` and the cache check at task.py:588-592, since both do nothing after E-05.

**Done when.** `run_training_task` is under about 60 lines.

### T-07 Small repairs in the trainer and the critics

**After Part 1.** Item 5 is done. Step B-19 of Part 1 made `TransformerDecoder` refuse a
`hidden_dim` that `nhead` does not divide (models/decoders.py:407-408). Items 1 to 4 remain. For
item 4, question Q-02 of Part 1 showed only that chunking in evaluation mode gives the same values.
Chunking in training mode is still to establish.

**Why.** These are single faults that the audit found.

**Change.**
1. Move the docstring of `Trainer.__init__` above its first statement (trainer.py:166-167), so
   that `help()` shows it.
2. Move the decoders to the device once (they are moved at trainer.py:237-238 and again at 498-500).
3. Keep one method for the embeddings of a critic. `get_embeddings` and
   `get_training_embeddings` run the same lines (models/critics.py:250-292).
4. Give `max_n_batches` one meaning. It is used as a number of rows per encoder chunk and, as
   `max_n_batches // batch_size`, as a number of rows of pairs. Establish first whether chunking
   during training splits the statistics of a batch-norm layer, as the audit read.
5. Say in `TransformerDecoder` that it rounds `hidden_dim` (models/decoders.py:407-408), or refuse a
   value that needs rounding.

**Pages.** Correct the row of `max_n_batches` in `reference/PARAMETERS.md`.

**Done when.** `Trainer.__init__.__doc__` is not `None`.

### T-08 The encoders share what they repeat

**Why.** `GRU` and `LSTM` are nearly identical (models/embeddings.py:404-502). The Xavier
initialisation is written five times. Every built-in encoder except `MLP` and `CNN1D` accepts
`**kwargs` that it ignores, so a mistyped setting goes unnoticed.

**Change.**
1. Write one recurrent encoder with the cell type as an argument, and keep `GRU` and `LSTM` as
   its two registered names. Keep the names of the parameters and the order in which they are
   created, so that the initial weights do not change.
2. Write one helper for the initialisation.
3. Remove the `**kwargs` from the built-in encoders.

**Tests.** `tests/test_models.py` and the snapshot guard this step.

**Done when.** `grep -n "\*\*kwargs" neural_mi/models/embeddings.py` shows only the custom
classes that need it.
