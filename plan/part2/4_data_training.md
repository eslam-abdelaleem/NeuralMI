# Phases W and T: the data layer, the trainer and the task

Phase W leaves one builder of windows and one rule for the width of a window. It also implements the
rule that a window contains recorded samples only. Phase T splits the two longest functions of the
package along their seams. Phase W comes after phase E, because by then every mode reads its rows
from the row plan and the second builder has no other user.

## Phase W: one window grid and the data layer

**State on 7 Dec 2026.** The phase is ready. It has 16 steps of three kinds. W-01 to W-10 leave one
builder of windows, one rule for the width of a window and one place for each part of the data
layer. W-11 warns about a spike at the start of a window. W-12 to W-16 were added on 7 Dec 2026.
W-12 separates a step that is a distance from a step that is a fraction of the window. W-13 to W-16
implement the rule that a window contains recorded samples only. The owner decided that rule on 3
Dec 2026 and its details on 4 Dec 2026 (`README.md`, "A window contains recorded samples only"). The
paragraphs **After Part 1** give the state of a step in the code after Part 1.

**The phase runs with the public API of today.** Phase A changes what a user types. It comes after
this phase. While this phase runs, a call describes its streams in the group `Processing`. A stream
is a signal of a call as the data layer reads it (`Stream`, data/plan.py:74). The settings of a
stream are the keys of a dict, as in `Processing(x='continuous', x_time=t, x_params={'window_size':
0.5})`. A step of this phase that adds a setting of a stream therefore adds a key of that dict
(`PROCESSOR_DEFAULTS`, defaults.py:301). Step A-15 then moves every setting of a stream to the class
of its signal and the window to the arguments of the functions (`signals.md`). A paragraph **After
the decided form** says what A-15 changes in a step of this phase. Two rules on names apply, as in
phase A.

1. A setting that a step of this phase creates has its name of `names.md` from the start. The five
   settings are `step_fraction` (W-12), `interpolation_method` (W-15),
   `warn_retained_window_fraction_below` (W-16) and the two settings of W-11,
   `warn_window_start_spike_fraction_above` and `start_pad_fraction`.
2. A setting that exists today keeps its name until N-02 renames it. The steps of this phase write
   such a setting with its name of today. The new steps name three of them often: `gap_multiple`
   (`gap_factor` after N-02), `bridged_share` (`warn_bridged_fraction_above`) and `small_sample`
   (`warn_rows_below`).

**The order of the steps.** The steps run in the order of their numbers, with one exception. W-12
runs after W-01, because both steps say how a number of the call becomes a number of samples. W-13
to W-16 run last. They then change one builder of windows (W-03), one windower of a continuous
stream (W-05) and one place that raises the messages of a call (W-07).

**The terms of the rule.** `README.md` defines four terms (item 1 of "The rule in detail"). The
*period* of a stream is the median interval of its time stamps, or `1 / sample_rate` when the user
gives the rate. A *pause* is the time between two samples that follow each other. A *hole* is a
pause longer than `gap_multiple` periods. A *stretch* is a run of samples without a hole.

**A spike at the start of a window.** A window of spike times stores a spike exactly at its start as
0.0, the value of a slot without a spike, so the estimate reads the spike as no spike. The owner
decided on 5 Dec 2026 what the library does about it (the sixteenth answer). A default call stores
its windows as today. It warns when more than 1% of the spikes of a stream are stored so. The
warning names a pad that a user can set. `padding_value=-1.0` stays the other option. W-11 is the
step.

**The two routes of today.** A window is cut on one of two routes today. Streams on a regular clock
that start together are windowed by sample number (the *unfold* route). Every other set of streams
is put on one grid in time (the *grid* route). `run()` chooses the route from the data.
`create_dataset` always takes the grid route. The two routes disagree on the width of a window. W-01
and W-02 remove that disagreement. The rule on recorded samples changes the grid route. The unfold
route reads recorded samples already. W-13 names the one case in which it reads them across a hole
(item 11).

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

**As executed.** `samples_in` keeps the relative tolerance of `slots_in_window` in place of the absolute 1e-9 of item 2. With the absolute tolerance, an hour of a 30 Hz recording with a measured period gives 108001 samples instead of 108000 (`tests/test_shift_windowing.py`). `seconds_to_samples` and `slots_in_window` are gone, because a renamed function keeps no alias. Each of their callers calls `samples_in`. `RowGeometry.rows_per_span` and the count of windows of the report on the rows call it too. `BundleShifter` now keeps every sample of a stream stamped inside the duration of the shortest stream. One `int(round(...))` stays in `data/`. It converts a shift of the windows from the samples of the first stream into the samples of another stream (`BundleShifter.windows_at`). A shift is an offset in time and goes to the nearest sample, as a lag does. It is no duration of a window. One function, `_say_samples` in `data/plan.py`, writes the log message of item 4 on both routes. The message has an entry in `reference/MESSAGES.md`. `tests/test_plan.py` already compared `create_dataset` with the plan of the unfold route. A new test there spies on the rows that `run()` reads. No number of the snapshot changed.

### W-02 `create_dataset` reads the row plan

**After the decided form.** The function keeps its arguments of today in this step, because the
phase runs with the public API of today. Step A-15 gives it the signals and the window of the
estimate, as in `nmi.data.create_dataset(spikes, position, window_size=0.1)` (`signals.md`, "How a
user reads the prepared rows").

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
   `validate_windows=False` and skips the filter at data/plan.py:311-322. W-14 changes what
   `grid_rows` does with a row that has no recorded sample.
4. Move the function to `data/create.py`.

**Tests.** Add a test that `create_dataset` and `run()` see the same rows for regular streams
that start together, for a stream that starts late and for a spike stream. Update
`tests/test_data_processors.py`.

**Numbers.** `create_dataset` now returns what `run()` trains on, so its output changes for
regular streams that start together.

**Done when.** `create.py` imports `RowPlan` and no dataset class of `handler.py`.

**As executed.** The audit of item 1 found more than the list of the plan. The tests and tutorial 04 also read `x_data`, `y_data`, the length and `window_manager.window_times`, and two tests read the datasets of the processors. `PreparedRows` gives the attributes of the list, `x_data`, `y_data`, its length, `window_times` in place of the window manager and the plan itself. `plan.build()` gives the dataset that the `Trainer` trains on. Its `stream(name)` is a `Stream` whose `data` holds the windows, as `RowPlan.materialize` builds it. `create_dataset` keeps its arguments, and `validate_windows=False` sets the new option `keep_every_window` of `RowPlan` (item 3). The plan of `create_dataset` does not shift, so a call with `shift_windows=True` can read one window less. The new test of `tests/test_plan.py` compares the two with and without the shifts. `grid_rows` reads the geometry of the plan. `run()` already cut such streams by sample number. That route had no check of the width of `encoding='full_trajectory'`. `create_dataset` showed the gap, because it takes that route now as well. The check is now one function (`temporal.warn_if_encoding_is_wide`) that both routes call. The two tests that read the settings of a processor build the processor with `create_single_dataset`. `BaseStaticDataset` and `PreparedRows` place their rows through one function, `static.storage_device`. `reference/INTERNALS.md` now also names `data/grid.py` of W-01. No number of the snapshot changed. Tutorial 04 prints and draws the same numbers with the new function, checked on its cells that count windows.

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

**As executed.** `PairedDataset` inherited from `_PairAccessors` and `AlignedStaticStreams`, and the trainer trains on it. It now stands on its own with what it used of them: the two sides, their rows, its length, one row of each side for an index and the refusal of rows that do not line up. W-04 replaces it with `RowsDataset`. `set_window_size` went with `AlignedStreams`. `_truncate_leading` had no caller, so it went too. The datasets of the processors no longer register with their window manager, so `_on_window_manager_updated` is gone. Three tests of the warnings of a continuous processor built a `PairedTemporalDataset`. They call `create_dataset` now. A clean clock with a small jitter keeps one of them on the grid in time, where the warning is checked. `test_paired_temporal_dataset` tested only the deleted class, so it went. No number of the snapshot changed.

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

**As executed.** The fields that hold the rows keep the names `x_data` and `y_data`, the names that the trainer, the task and `PreparedRows` read for the rows of X and Y. `RowsDataset` takes the rows as they are given. `RowPlan.build` hands it tensors with a window axis on the data device (`placed` and `storage_device`). `storage_device` moved to `dataset.py` from `static.py`. The trainer indexes the dataset for a batch, so the pair (rest of X, conditioning set) of a joint term needs no wrapper. `try_build_row_phase_dataset` had no caller, so it went. `create_single_dataset` takes a processor only, because rows passed in built take the route of rows given (`RowPlan._rows_given`). The tests of `StaticDataset` now test the window axis of rows passed in built through `create_dataset` and the data device through `RowPlan.build`. No number of the snapshot changed.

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
   `period_tolerance` check does, and decide whether a categorical stream must pass it. The record
   of the names has no such setting for a categorical stream. If the check applies to a categorical
   stream after this step, add the setting to the record (`HANDOVER.md`, "When a step does not go as
   written", case 2). W-13 adds the function for the stretches of a stream beside this function.
3. Keep one encoder for categories that both routes call, and one helper for the search and the
   scatter of spikes.

**Tests.** `tests/test_data_processors.py`, `tests/test_empty_windows.py` and the snapshot guard
this step.

**Done when.** `data/temporal.py` does not exist and each of the four patterns is written once.

**As executed.** The base class sits in `processors/base.py`, and the registry of R-04 is the `__init__.py` of the package. The module tree of `README.md` lists the four modules without the base. The check of `period_tolerance` compares the first interval of a time vector with the median interval and warns when they differ by more than this fraction of the median. It stays with the continuous processor, because the record of the names gives a categorical stream no such setting and a new setting would need a new name. `sample_clock` is the one function for the clock and the period. `stream_period` asks it for the period and keeps its own test of a regular clock. The categorical processor finds the samples of every window with one search and builds the labels of the windows, slot by slot under `'full_trajectory'` and in time order otherwise. `encode_categories` encodes them on both routes. A window without a sample gives zeros, as before, also on a grid that keeps every window. `storage_device` and `placed` moved to `data/arrays.py`, below the processors in the order of W-09. No number of the snapshot changed.

### W-06 The spike processor declares its two forms

**After the decided form.** `nmi.Spikes` is the one class for both forms (A-15). `bin_size` chooses
the form there as well. The warning of item 3 then names the arguments of `nmi.Spikes`.

**After Part 1.** Steps B-16 and B-17 of Part 1 did most of this step. Both forms now read
`n_seconds`. `_warn_unused_spike_settings` (data/handler.py:560) warns about a setting that the
chosen form does not read, and the pages have the entry and the marks (reference/MESSAGES.md:756 and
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

**As executed.** Item 1 gave the lists of today. The binned form reads `n_seconds`, `bin_size`, `normalize_bins` and `drop_empty_windows`. The form of spike times reads `max_spikes_per_window`, `n_seconds`, `no_spike_value`, `exclude_bursty_neurons`, `burst_threshold_multiplier` and `drop_empty_windows`. A form declares its settings through the arguments of its class (`Form.reads`), so the record and the class cannot disagree. `Processor.unread` leaves out the setting that chooses a form, `bin_size`. The warning lists the same names in the same order as before. The pages had the entry and the marks since Part 1. No number of the snapshot changed.

### W-07 The settings of a stream are resolved once

**After Part 1.** Three messages are raised where a dataset is built, so a call raises them once for
each stream and each task. They are the warning about low retention (`report_retention`,
data/handler.py:58), the warning about a `step_size` that can be read in two ways
(data/handler.py:133), and the two warnings about a spike setting or a time vector that the stream
does not read (data/handler.py:560 and 585). Three sets in `data/handler.py` suppress their repeats
inside one process (`_RETENTION_WARNED`, `_AMBIGUOUS_STEP_WARNED` and `_UNUSED_SPIKE_WARNED`, lines
39-55). `run()` empties them at the start of a call (run.py:1164). Part 1 added the third set. The
sets are a second mechanism beside `collect_repeats`. With them, what a user sees depends on
`n_workers`. A call with four tasks shows the spike warning once with one worker. With two workers
it adds that the warning was raised 3 times, and with four workers 5 times
(`plan/part2/established/warn_once_workers.py`). Item 4 of the Change removes the sets. The owner
has not seen this item yet. W-12 runs before this step. It deletes the warning about a `step_size`
with two readings together with its set. Three warnings and two sets are therefore left when this
step starts: the warning about low retention and the two warnings about a setting that a stream does
not read.

**After the decided form.** The rule that Y and W read with the processor and the settings of X goes
with the group `Processing` (A-15). Each signal then has its own description. This step leaves one
place that applies the rule, so A-15 removes it in one place.

**Why.** The rule that Y and W read with X's processor and settings is in
`defaults.stream_processing`, but six places apply it: `run.py:1152-1157`,
`analysis/lag.py:58-62`, `analysis/sweep.py:49-51`, `analysis/offsets.py:40-58`,
`handler._stream_specs_from_pair` and `RowPlan.of_pair`. The dataset constructors also repeat
defaults as literals (`min_coverage_fraction=0.2`, `encoding`).

**Change.**
1. Resolve every stream once in `resolve_call` (E-12) with `resolve_stream`
   (data/plan.py:85-92), and pass resolved `Stream` objects from there on.
2. Remove the other calls of `stream_processing`.
3. Make each windower take a resolved `Stream` instead of keyword arguments with defaults.
4. Remove the sets. Raise the two warnings about a setting that a stream does not read where the
   streams are resolved (item 1). A call then raises each of them once, in its own process. Raise
   the warning about low retention where the rows are planned, with its text of today. W-16 replaces
   that warning and writes its final text. Delete `_RETENTION_WARNED` and `_UNUSED_SPIKE_WARNED`
   together with `reset_retention_warnings` and its call in `run()`. `collect_repeats` then groups
   the repeats of every message, so what a user sees does not depend on `n_workers`.

**Tests.** `tests/test_data_processors.py` and `tests/test_empty_windows.py` call
`reset_retention_warnings` before a test of a warning. Remove the calls with the function. Add a
test that the call of `established/warn_once_workers.py` shows the spike warning once and without a
count of repeats, with one worker and with two.

**Done when.** `stream_processing` is called from one place. `grep -rn "_WARNED" neural_mi/` shows
nothing.

**As executed.** The step ran in three parts with one commit each (h1 to h3). The changelog entry of the step came with h3. Part h1 gave each windower a resolved stream in place of keyword arguments with defaults. A form now names the settings that its class reads, because the arguments of the class no longer name them. Part h2 added `resolve_streams` beside `resolve_stream` in `data/plan.py`. It applies the rule of the second streams to the streams named in `inheriting`: Y, and W when the quantity reads it. A stream of a mapping with another name keeps its own settings, as before. `resolve_stream` now refuses an unknown setting and a window, a rate or a step that is not positive, with the texts of the validator. The validator no longer checks them. The settings of a call hold every setting of X and Y after their resolution, so a result records the defaults beside the given settings. Y is resolved without data too, because a producer that builds its Y from the channels of X reads its settings from the call. Six tests called `pair_plan` or `run_precision_analysis` with settings that no call had resolved. They pass the settings of Y now. The spike processor raises its two warnings itself, so the pages and `tests/test_docs_drift.py` see their texts. `resolve_streams` calls it once for streams with the same processor, settings and kind of clock, so a pair of streams with the same settings warns once. Part h3 raised the warning about a low retention in the engine where it builds the rows at offset 0, and in `create_dataset`. The rows of a plan carry the streams that dropped windows for its text. No number of the snapshot changed.

### W-08 One vocabulary for the kind of a stream

**After the decided form.** A-15 names the processor of a signal by the class of the signal:
`nmi.Continuous`, `nmi.Spikes` or `nmi.Categorical`. The `kind` of this step is read from the record
of that processor, as before.

**Why.** `preprocessing.stream_kind` (preprocessing.py:324) answers series, rows or spike.
`defaults.stream_kind_of` answers continuous, spike counts and other values. Both describe the
same property of a stream.

**Change.** Keep the vocabulary of `stream_kind_of` as the `kind` of the processor's record
(R-04) and derive what the data check needs from it.

**Done when.** `stream_kind` is defined once.

**As executed.** `stream_kind` of `preprocessing.py` is gone, so the kind of a stream has one definition, `stream_kind_of` of the record. The kind of the record decides whether a processor builds the rows of a stream. The shape of the data decides whether a continuous stream is a series or rows built already, because no processor says that. The two callers derive both in two lines each. A list passed without a processor still counts as spike times, as before. No message and no number of the snapshot changed.

### W-09 The modules of `data/` in layers

**Why.** `handler.py` and `plan.py` import each other (handler.py:531 and 866, plan.py:128, 289 and
340), and `shift_windowing.py` imports `handler` and `static` inside a function (224-225).

**Change.** Arrange the modules from the bottom up as `arrays`, `grid`, `processors/`,
`shifters`, `rows`, `dataset`, `plan`, `offsets`, `check`, `streams`, `create`. Move `one_grid`,
`resolve_step_size`, `stream_period`, `refuse_mixed_streams` and `rows_line_up` to `grid.py`, and
the shifters (`WindowShifter`, `BundleShifter`, `RowPhaseShifter`, `GridShifter`, `RoleShifter`)
to `shifters.py`. Move every import in `data/` to the top of its module.

**Done when.** The allowlists of S-03 hold no entry for `data/`.

**As executed.** The order of the change puts `shifters` below `rows`. `RowPhaseShifter` counts the rows that a phase keeps (`rows.kept_rows`), and `RoleShifter` packs rows into the roles of a term. `rows.py` therefore sits below `shifters.py`, and `Roles`, `PAIR` and `pack` moved to `rows.py`. `handler.py` is gone. `one_grid` and `WindowManager` moved to `grid.py`. `create_single_dataset` moved to `processors/__init__.py`, and the report on the retention of the windows moved to `plan.py`. `shift_windowing.py` became `shifters.py`, with `GridShifter`, `RoleShifter` and `_attach` from `plan.py`. `resolve_step_size` and `stream_period` moved to `grid.py`. Both lists of the layer test are empty. No number of the snapshot changed.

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

**As executed.** The schema of the augmentations is `AUGMENTATION_DEFAULTS` in `defaults.py`, one dict of settings for each augmentation. `gaussian_blur` read its `kernel_size` through `setting`. That function gave the `kernel_size` of the convolutional encoder. It now has its own default, 3, the value of today. A mask without a width or height keeps the quarter of the batch that it covered before, because a default of the schema cannot depend on the batch. `tests/test_augmentations.py` checks that an augmentation given as `True` takes the defaults of the schema, and that each flip flips the axis that its name says. No number of the snapshot changed.

### W-11 A spike at the start of a window gets a warning and a pad

**Decided.** The owner asked for a message and for an option in the fifteenth answer and chose both
in the sixteenth answer (5 Dec 2026, `README.md`, "The sixteenth answer"). A default call stores its
windows as it does today. The owner has not confirmed the two names of this step,
`warn_window_start_spike_fraction_above` and `start_pad_fraction`. The step adds two settings of a
spike stream. While this phase runs, they are keys of the settings of a spike stream
(`PROCESSOR_DEFAULTS['spike']`). A-15 makes them arguments of `nmi.Spikes`.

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

**As executed.** The windower of spike times counts, for each window, its stored spikes and those of them that equal the padding value. It keeps the counts of the windows that every stream is valid on. The rows of a plan carry the two totals of each stream of spike times. `warn_spikes_at_window_start` in `data/plan.py` warns from them, and the engine calls it beside the warning about a low retention, before the rows are cut once. The two settings follow the names of `names.md`. The owner has not confirmed them yet, so the report of the phase lists them. The text of the warning is the draft that the owner read, with the threshold and its value in the first sentence. The four tests are in the new file `tests/test_window_start_spikes.py`. The test of the corruption compares the slots that hold a spike in both windows, because a spike at a start is an empty slot without the pad. No number of the snapshot changed.

### W-12 A step is a distance or a fraction of the window

**Decided.** The owner decided this on 3 Dec 2026, in the third answer (`README.md`, "Decisions").
The step runs after W-01.

**Why.** `step_size` has two readings today. A value below 1 is a fraction of the window. A value of
1 or more is a distance in the unit of the window (`resolve_step_size`,
data/shift_windowing.py:54-73). The two readings meet when a window is shorter than one unit of
time. With `window_size=0.5` in seconds, `step_size=0.25` gives a step of 0.125 s. A user who wants
a step of 0.25 s has to write `step_size=0.5`. The call warns in this case and names both readings
(`_warn_if_step_is_ambiguous`, data/handler.py:133-176). A step that is longer than such a window
and shorter than 1 cannot be written.

**Change.**
1. `step_size` is a distance in the unit of `window_size`, for every value above 0.
   `resolve_step_size` returns it as it is.
2. Add the setting `step_fraction`. The step is then this fraction of `window_size`, so
   `step_fraction=0.25` is an overlap of 75 % at every window size. A fraction above 1 leaves
   samples between two windows unread, as a `step_size` above the window does today. The call runs
   with it (principle 2).
3. A call that sets neither of the two has a step of one window, as today. A call that sets both
   stops. The message says that both write the step between two windows and asks for one of them.
   `call` in `call_forms.py` has the text for the decided form, where the two are arguments of a
   function.
4. While this phase runs, `step_fraction` is a key of the settings of each kind of stream, beside
   `step_size` (`PROCESSOR_DEFAULTS`, defaults.py:301). `one_grid` resolves the step of each stream
   before it compares two streams (data/handler.py:715-750). It resolves a fraction in the same way,
   so two streams that write one step in the two forms share a grid. A-15 makes the window and the
   two forms of the step arguments of the functions that cut windows.
5. Delete `_warn_if_step_is_ambiguous` and the set `_AMBIGUOUS_STEP_WARNED` (data/handler.py:52 and
   133-176). Delete with them the two calls of the method in `WindowManager` (lines 96 and 123), the
   sentence of the docstring that names the method (line 188) and the line of
   `reset_retention_warnings` that empties the set (line 45).

**Tests.** A `step_size` below 1 is written 15 times in 5 test files. Rewrite each one as
`step_fraction`. `tests/test_shift_windowing.py:41-57` tests the two readings of
`resolve_step_size`. `tests/test_data_processors.py:739-792` tests the warning. Replace these tests
by three. The first checks that `resolve_step_size(0.5, 0.25)` returns 0.25. The second checks that
`step_fraction=0.25` gives the windows that `step_size=0.25` gives today. The third checks that a
call with both settings stops with the message. `tests/test_repeated_messages.py:262-268` is no test
of this warning. It replaces `handler.resolve_step_size` by a function that warns at every call, to
test how `create_dataset` groups its repeats. Keep that test.

**Pages.** The table of `step_size` in `reference/USING.md` (849-864), the entry of the warning in
`reference/MESSAGES.md` (356-359) and the tables of the three kinds of stream in
`reference/PARAMETERS.md`. A `step_size` below 1 is written 4 times in the pages and 3 times in the
tutorials. Rewrite each one as `step_fraction`.

**Numbers.** A call that writes its fraction as `step_fraction` keeps its numbers. A call that keeps
a `step_size` below 1 steps by that distance, so its windows change.

**Done when.** `grep -rn "taken as a fraction" neural_mi/` shows nothing. `resolve_step_size(0.5,
0.25)` returns 0.25. The three tests pass.

**As executed.** `resolve_step_size(window_size, step_size, step_fraction)` turns both forms into a distance and refuses a call that sets both. Its message names the two values, says that both write the step between two windows and asks for one of them. The message of `call_forms.py` names the arguments of a function, and A-15 takes it over with the decided form. `one_grid` returns the window and the step as a distance, so `RowPlan` keeps no `step_size` of its own. `create_dataset` drops `step_fraction` from the settings of its streams together with the window and the step. The validator checks `step_fraction` as it checks `step_size`. The tests of the deleted warning were a class of `tests/test_data_processors.py`. The three tests of this step are in `tests/test_shift_windowing.py`. The stored output of tutorial 04 lost the warning that the call no longer raises. The other outputs of that cell stay, because `step_fraction=0.25` gives the windows that `step_size=0.25` gave before this step. The message of `validate_stride` and the message about a grid whose rows overlap (`data/offsets.py`) name `step_fraction`. No number of the snapshot changed.

### W-13 A window of a continuous stream contains recorded samples

**Decided.** The owner decided the rule on 3 Dec 2026 and the default reading on 4 Dec 2026, in the
tenth answer. The twelfth answer decided what becomes of the coverage settings. `README.md` states
the rule in twelve items ("The rule in detail"). This step implements the default reading for the
windows of a call: the default of item 2 and the items 3, 4, 6 and 8 to 12. The items 4, 8, 9, 10
and 12 are details of the author. The owner has not been asked about them one by one.

**Why.** On the grid route each value of a window is read with `np.interp` against every time stamp
of its stream (`move_data_to_windows`, data/temporal.py:382-481). The library therefore creates
values in three places. A window that starts between two samples gets a weighted mean of two
neighbours for each value. A window is kept when 20 % of it was recorded. The rest of it then lies
on a line across the hole (`validate_window_coverage`, data/temporal.py:483-524). A value outside
the recording is a zero.

The same reading acts at each epoch of a default call. The shift of the rows moves every window to a
start between two samples and reads it again (`GridShifter.windows_at`, data/plan.py:474-493). In a
pair of 100 Hz streams whose starts differ, no value of the moved rows was a recorded value in any
of 200 draws. White noise kept 69 % of its variance on average
(`established/shift_reads_between_samples.py`). The network then trains on smoother rows than the
rows that it is evaluated on.

The reading changes an estimate. On one clock with windows between its samples, rows of one value
read 2 to 61 % too high, where the recorded samples are exact
(`established/reading_rules_exact.py`). `README.md` gives the whole comparison ("The comparison of 4
Dec 2026").

**Change.**
1. *The stretches.* Add one function to `data/grid.py` that divides the time stamps of a stream into
   its stretches. It compares each pause with `gap_multiple` periods. The comparison has a small
   tolerance, so that the rounding of a time stamp does not decide. The check of the unfold route
   uses 1e-6 of a period (`stream_period`, data/shift_windowing.py:330).
2. *The default of `gap_multiple`.* It becomes 1.5 (`PROCESSOR_DEFAULTS['continuous']` has 3.0
   today, where the setting only feeds a warning). One missing sample makes a pause of two periods,
   so it is a hole. A clock whose stamps are off by less than a quarter of a period makes pauses
   shorter than 1.5 periods, so its jitter drops no window.
3. *The reading.* A window of n values is n samples of one stretch that follow each other, with n
   from `samples_in` (W-01). The first one is the sample nearest to the start of the window. At a
   tie it is the earlier one. The window is dropped when the stretch ends before the window is full.
   It is also dropped when its start lies in a hole or outside the recording, more than half a
   period away from the nearest sample. For the windows of a call this reading replaces the
   `np.interp` of `move_data_to_windows` and the count of `validate_window_coverage`. No value of
   such a window is a zero. The rows of a quantity over time keep the reader of today until W-14
   (item 12).
4. *A stream half a period off the grid* (item 8). The two samples around the start of a window are
   then about equally near, so jitter in the stamps decides between them from one window to the
   next. The reading therefore keeps the alignment of the window before. It takes the sample on the
   side that the window before took. It takes the other side only when that sample lies more than
   three quarters of a period from the start.
5. *The shift of the rows at each epoch* (item 12). `GridShifter.windows_at` reads every stream
   again at the moved starts, with the reader of item 3. A continuous stream therefore takes the
   samples that start nearest to the moved start, so it moves by whole samples of its own. A plan
   that is cut by sample number moves in this way today. A moved window is tested as an unmoved one.
   A row whose moved window meets a hole or leaves the recording keeps its unmoved window in that
   epoch, in every stream, as it does today after the 20 % test.
6. *Whether the rows can move.* `GridShifter.moves` answers today that the rows of a grid in time
   always move (data/plan.py:469-472, `established/hole_with_sample_rate.py`). Its docstring gives
   the reason that a stream reads between its samples. The trainer reads the answer when it adds one
   step to the span of a row for the gap of the split (training/trainer.py:516-523). After this step
   a continuous stream moves by whole samples. A shift of more than half a period moves the start of
   a window to the next sample, also when the rows are one sample apart. A row can therefore still
   reach up to one step further. The answer of `moves` stays as it is, for every plan on the grid in
   time. Rewrite its docstring for the reading of this step.
7. *The two coverage settings* (item 6). Remove `min_coverage_fraction` of a continuous stream and
   `padded_share` from `PROCESSOR_DEFAULTS['continuous']`, together with the warning about
   zero-padded values (data/temporal.py:434-446). A call that passes one of the two for a continuous
   stream then stops as a call with any unknown setting of a stream does (validation.py:319-320). A
   categorical stream keeps `min_coverage_fraction` (item 11). `bridged_share` stays in the schema.
   The default reading fills no value, so its warning has nothing to count until W-15 gives it its
   new role.
8. *The grid starts on a sample* (item 10). Today the grid starts at the latest start among the
   streams (data/plan.py:296-297). For a spike stream that start is its first spike. The grid starts
   on a sample of a regularly sampled stream wherever the plan has one, for example in a plan of a
   spike stream and a continuous stream. With several such streams it starts on a sample of the
   first one in the order of the call. The rule does not say which stream, so this choice is a
   detail of the author.
9. *A step that does not fit* (item 9). When the step is not a whole number of samples of a stream,
   the windows of that stream start up to half a period away from the grid. The call runs and says
   so once, in a line of the log, with the largest distance and with the steps that fit every
   stream. This line is the message of W-01 (item 4) on the grid route. No setting moves the step,
   so the library changes no setting of the user.
10. *A larger `gap_multiple`* (item 4). `gap_multiple=2.5` lets a window continue across a single
    missing sample, so its later values are one slot early. The call says so in a line of the log
    with the number of such windows. W-16 makes the number a part of the one line about the windows
    of a call. `README.md` says that the call says so. It gives no level for the message. A line of
    the log follows the pattern of the rule, where a drop of windows is a line of the log until
    fewer than half of the windows are left. The level is a detail of the author.
11. *A hole beside a sample rate.* A stream with `sample_rate` beside its time stamps takes the
    unfold route whatever the time stamps contain, because `stream_period` returns `1 / sample_rate`
    and does not read them. In `established/hole_with_sample_rate.py` one window then contains five
    samples from before a hole of 1.95 s and five samples from after it. No message says so. Make
    the check of the route read the time stamps of a stream that has them. A stream whose time
    stamps contain a hole takes the grid route. A user whose samples are regular and whose stamps
    are wrong passes `sample_rate` and no time stamps (item 4 of the rule).
12. *The rows of a quantity over time.* `grid_rows` builds them with the windower of a continuous
    stream as well (analysis/offsets.py:60-106), through the option of W-02 (item 3) that keeps
    every window. The reader of item 3 drops a window that it cannot fill, so it cannot serve a plan
    that keeps every window. Keep the reader of today for such a plan until W-14. The windower then
    has two readers between this step and W-14. A plan that keeps every window reads its rows as
    today, with `np.interp` and a zero outside the recording. Every other plan reads with the reader
    of item 3. W-14 removes the reader of today. The warning about zero-padded values goes in this
    step (item 7), so a zero at the end of such rows is silent until W-14.

**Tests.**
- A regular stream whose windows start on its samples gives the windows of today.
- Every value of every window is a recorded sample. The n values of a window are samples that follow
  each other. The test covers a grid between the samples, a recording with missing samples and the
  moved rows of 200 draws.
- The kept windows are the windows without a hole. A window that reaches outside the recording is
  dropped.
- Time stamps that are off by less than a quarter of a period drop no window.
- A window whose start lies exactly between two samples starts with the earlier one.
- A stream half a period off the grid, with jitter in its stamps, keeps one alignment over the whole
  recording.
- A call that passes `min_coverage_fraction` or `padded_share` for a continuous stream stops. A
  categorical stream still takes `min_coverage_fraction`.
- The grid of a spike stream with a continuous stream starts on a sample of the continuous stream.
- A step that is not a whole number of samples of a stream gives one line of the log for the call.
- `gap_multiple=2.5` keeps a window across one missing sample and counts it in the line of the log.
- A stream with `sample_rate` and time stamps that contain a hole gets no window with samples from
  both sides of the hole.
- Rows of a continuous stream that are one sample apart take the window of the next row when the
  shift is above half a period. `GridShifter.moves` is true for them.

**Pages.** `reference/USING.md` says how a continuous stream is read in three parts: "Units of time"
(827-864), "One grid for every stream" (866-916) and "Window shifting" (997-1031). Rewrite the three
parts for the reading of this step. `reference/PARAMETERS.md` loses two rows of a continuous stream
and gets the new default of `gap_multiple` (84-89). `reference/MESSAGES.md` loses the entry of the
warning about zero-padded values (398-401). Tutorial 04 names the interpolation of a continuous
stream 8 times. Edit those cells.

**Numbers.** Every call on the grid route that has a continuous stream changes. Its rows moved
between samples at each epoch with the default `shift_windows=True`, also when its grid sits on the
samples. A call whose grid does not sit on its samples changes in its unmoved rows as well. A
recording with missing samples keeps fewer windows. A call on the unfold route keeps its numbers,
apart from the case of item 11. The snapshot of S-02 is regenerated.

**Done when.** `PROCESSOR_DEFAULTS['continuous']` has no `min_coverage_fraction` and no
`padded_share`. The new tests pass.

**As executed.** Item 4 is done in another way. The plan kept the side of the window before. With that memory the reading of a window depended on the windows before it. A chunk of the rows therefore read other samples than the whole set of rows, so the test of the chunks failed. A clock that starts at the first sample and steps by the median period drifts away from the stamps over a long recording. Each stretch therefore gets its own clock, the least-squares line of its stamps against their sample numbers (`grid._fitted_clock`). A start between two samples of one stretch reads the sample that is nearer on that clock. Where one of the two samples is stamped a quarter of a period or more off the clock, the time stamps of both take the place of the clock (F-64 of `6_audit_fixes.md`, decided by the owner on 15 Dec 2026). Within a twentieth of a period of the middle it reads the earlier one. A stream half a period off the grid with jitter in its stamps keeps one alignment with this rule (`tests/test_recorded_samples.py`). A start between two samples of one stretch lies on the recording, also when a pause of up to 1.5 periods puts it more than half a period from both samples. A start beyond the ends of a stretch lies on the recording only within half a period of the nearest sample. Two details of item 3 came from stamps with jitter. The median period of such stamps differs slightly from the period of the clock, so a window of 10 periods was 10.0003 periods and got 11 samples. `samples_in` now takes a duration within a hundredth of a sample of a whole number as that number. The last start of a window of a continuous stream lies half a period after the sample from which the stream still holds a full window (`window_starts_end`). It lies 0.55 periods after this sample since the step F-130 of `7_audit_before_release.md`, by the rule of the edges below. Item 7 keeps `bridged_share` in the schema. The warning that read it counted the values that `np.interp` read across a hole in a kept window. The reader of item 3 reads no such value, so the step removes the warning together with its entry in `reference/MESSAGES.md`. `tests/test_docs_drift.py` fails for an entry whose message the code no longer raises. W-15 writes the warning for its new role. The check of the route of item 11 finds a hole in the stamps with the `gap_multiple` of the stream. Tutorial 04 swept `min_coverage_fraction` of the tracked position in section 10. A call with that setting now stops, so the section sweeps the window size (0.5, 1 and 2 s) and gives the share of the kept windows. The cells are edited and not run (rule 7). A script on the two sessions gave the numbers for the text. The call of section 9 keeps 1136 of 2646 windows (43 %), where it kept 1754 (66 %). The sessions keep 10 %, 8 % and 3 % (linear) and 50 %, 43 % and 33 % (circular) of their windows at the three window sizes. A larger `gap_multiple` keeps few windows more there, because most pauses in the tracking are longer than five frames. The pages also lost two sentences that said that the coverage warnings show the gaps in the rows of a quantity over time (`reference/MESSAGES.md` and the docstring of `offsets.grid_rows`). No warning shows such a gap until W-14.

**After the review.** An independent review of the phase (8 Dec 2026) found five defects, and W-13 h2 repairs them. The clock of a stretch now counts slots in place of sample numbers, so a stretch that misses samples under a larger `gap_multiple` keeps its line on the stamps. Its sums are taken about the means of the stretch, so stamps of Unix time keep their precision. The median of the stamps finds the intervals of one period, and the period of a clock is their mean. The median of stamps with jitter had turned a window of 50 periods into 51 samples. Item 1 of the rule calls the period the median interval. The mean of the intervals that the median marks as one period is a closer estimate of the same period, so the change keeps the meaning of the term. The owner agreed on 8 Dec 2026 that the period is this estimate and that no option chooses another one. The edges of a stretch follow the rule of its inside. A time is read up to 0.55 periods after the last sample of a stretch and from 0.45 periods before its first sample. Item 3 said half a period on both sides. That broke the alignment of a stream about half a period off the grid next to a hole (a finding of the review of W-14). The record gives no reason for half a period beyond the nearest sample, and the owner agreed to the rule of the inside on 8 Dec 2026. A stream with a `sample_rate` whose stamps miss a sample takes the grid route for any `gap_multiple`, so the line about the windows that reach across a missing sample counts them. A chunk of a rigorous ladder keeps a window of samples beyond its end when its windows can reach across missing samples. No number of the snapshot changed.

### W-14 A quantity over time reads recorded samples

**Decided.** The owner decided the rule on 3 Dec 2026. Item 7 of the rule says what it means for a
quantity over time (`README.md`, "The rule in detail"). The item is a detail of the author.
`README.md` marks it as new work for this phase. The owner has not been asked about it.

**Why.** A quantity that is defined by time offsets counts rows, so its grid keeps every row
(`grid_rows`, analysis/offsets.py:60-106). Today each row is read on the line between two samples.
Three things follow.

- A hole of any length becomes rows on a straight line. No message says so
  (`established/time_quantity_reads_across_hole.py`). Ten holes that remove 10 % of a recording of
  white noise raise its storage to 0.65 bits with KSG, where the truth is 0.
- In two of eight recordings without a hole the last sample is replaced by a zero, because rounding
  puts the last row just after the last time stamp (the same script).
- A stream that is slower than the grid gets a value for every row. A 30 Hz stream on a 100 Hz grid
  gets 20000 rows from 6000 samples. 2000 of the rows are a recorded sample
  (`established/reading_rules_library.py`, part 2 b).

In time order the line is wrong in kind. Two neighbouring rows on a line share a sample, so the past
predicts the present. With two clocks half a sample apart the storage of white noise reads 0.21 to
0.44 bits, where the truth is 0 (`README.md`, "The comparison of 4 Dec 2026").

**Change.** The step changes how the rows of a continuous stream are read. The rows of a spike
stream are its bins, as today.
1. *The grid keeps its spacing.* The rows of the grid stay one step apart, as today, because a
   dropped row would change what an offset means.
2. *A row is a recorded sample.* A row gets the sample of its stream that is nearest to its time.
   Every sample is used once, because a sample belongs to the one row that is nearest to its time. A
   row without a sample of its own is marked as missing. A stream half a period off the grid keeps
   its alignment from row to row, as in W-13 (item 4).
3. *A row of the quantity.* A row of the quantity reads the rows of the grid at its offsets, with
   its history and its future (`build_offset_arrays`, utils.py:172). It is dropped when it touches a
   missing row. The marks therefore travel with the rows from `grid_rows` to the builder of the rows
   by offset.
4. *A stream that is slower than the grid* has a sample for a part of the rows only. The call stops
   when no row of the quantity is left. Its message names the step of the slower stream as the fix.
   W-15 adds the second fix, an interpolation.
5. *A hole.* The rows inside a hole are missing, so the rows of the quantity around the hole are
   dropped. The call says so in a line of the log with the number of the dropped rows. W-16 makes
   the number a part of the one message about the rows of a call.
6. *The reader of today goes.* W-13 kept it for these rows. No value of a row is on a line or a zero
   after this step.

**Tests.**
- A recording on one clock without a hole gives the rows of today, apart from a last row that is a
  zero today. Its last row is its last sample.
- A recording with a hole gives no row of the quantity that touches a row inside the hole. The
  storage of white noise with ten holes is near 0 with KSG. `README.md` gives -0.007 bits for this
  case.
- A stream at the rate of the grid whose clock starts half a period late gives one sample to each
  row, also with jitter in its stamps.
- The storage of a 30 Hz stream on a 100 Hz grid stops the call with the message.
- A source that is half as fast as the grid, with a history of one row, keeps the rows of the
  quantity whose history row has a sample.

**Pages.** The part "Calling them" of `reference/USING.md` (1195-1222) says today that every window
is kept and that gaps stay visible through the coverage warnings. Rewrite it for the rule. The grid
keeps every row. A row of the quantity that touches a missing row is dropped.
`reference/MESSAGES.md` gets the entry of the message that stops the call. `reference/TESTING.md`
lists the new tests.

**Numbers.** A quantity over time changes when its streams are described in `Processing` and one of
them is a continuous stream with a hole, on a second clock or slower than the grid. A recording on
one clock without a hole keeps its rows. The exception is a last row that is a zero today. The
snapshot of S-02 is regenerated.

**Done when.** `np.interp` is called nowhere in `neural_mi/data/`. The new tests pass.

**As executed.** The marks of the missing rows travel as `offsets.MissingRows`, with the period of each stream that has such rows and the step of the grid, from `grid_rows` through `one_step_series` and the preprocessing to `build_offset_arrays`. The values of a missing row are NaN, so a row that escaped the marks would show as NaN rather than as a number. Item 2 is `grid.owned_samples`. A sample belongs to the row nearest to it on the clock of its stretch, and to the later row at a tie, as a row between two samples reads the earlier one. Three cases had no rule in the plan. First, `Preprocessing` acts on the series of the grid before the rows are built. Its transforms are now fitted on the rows that are not missing (`_autocovariance` and `ARWhitening.fit` skip a NaN). The AR filter reads the rows before each row, so a row whose filter reads a missing row is missing as well (`streams.missing_after`). The check of the streams reads the other rows. Second, rows that a stride thins and that shift are built at every step. A task keeps one row in every `stride` at a phase drawn each epoch (`RowPhaseShifter`). The builder keeps or drops such rows in whole groups of `stride` rows, so every phase of a kept row exists. The shifter stays as it is. Third, the geometry of the rows stays the geometry of rows `stride` apart. A dropped row only puts two kept rows further apart, so the checks of the split that read the geometry stay on the safe side. `reference/MESSAGES.md` lists the warnings and the lines of the log. `tests/test_docs_drift.py` reads only these. The message that stops the call is an error, so the part "Calling them" of `reference/USING.md` describes it. `reference/MESSAGES.md` gets the entry of the line of the log about the dropped rows. It also gets the line of W-13 about the windows that reach across a missing sample. The entry of the line of W-01 now says what the line gives on the grid route (W-13, item 9). A single stream of 30 Hz with `window_size=0.01` takes the unfold route and steps by one of its own samples, so it has no grid of 100 Hz. The test of item 4 therefore puts a stream of 100 Hz on the grid and reads the storage of the 30 Hz stream with `offset_quantity`. The storage of white noise with ten holes is -0.0069 bits with KSG on 17967 of 19997 rows, as `README.md` gives. No number of the snapshot changed, so the snapshot stays as it is.

**After the review.** The review of 8 Dec 2026 compared two ways to keep strided rows that shift next to a missing row. The builder kept or dropped them in whole groups of `stride` rows. With scattered missing samples that dropped more rows than needed. At 5 % of the samples missing one by one, storage over a history of 3 rows with `stride=3` kept 73.9 % of its rows in whole groups and 81.6 % with the other way (`established/strided_rows_next_to_a_hole.py`). The owner decided on 8 Dec 2026 that a group is kept when its unmoved row reads no missing row. At a phase whose moved row reads a missing row, the row stays unmoved for that epoch (`offsets._rows_left`). A moved window on a grid in time follows the same rule (W-13, item 5). W-14 h2 makes the change. Ten long holes that miss 10 % of the samples give nearly the same count both ways (89.8 % and 89.9 %).

### W-15 A user can ask for an interpolation

**Decided.** The owner asked for the option in the ninth answer and decided it in the tenth (4 Dec
2026). The eleventh answer decided the three kinds that the library offers by name. The twelfth
answer decided the warning about filled windows. `README.md` compares the kinds and gives five
details that come with them ("The kinds of interpolation"). The five details are details of the
author.

**Why.** The default reading has two costs (`README.md`, "The two costs of the default"). Long
windows with single missing samples lose most of their windows. In the test with 5 % of the samples
missing, the estimate of windows of 50 values fell from 5.05 to 3.76 bits. Rows of one value of a
clean signal on two clocks read 15 % too low on average when one stream is off the clock. A user who
knows the signal can ask for values between its samples on purpose.

**Change.**
1. *The setting.* Add `interpolation_method` to the settings of a continuous stream, with the
   default `None`. `None` is the default reading of W-13 and W-14. `'linear'`, `'previous'` and
   `'sinc'` are the kinds that the library offers by name. A function `f(timestamps, values,
   target_times)` is a kind of the user's own. The list has no fourth name. A kind `'nearest'` would
   be a second name for the default reading. The three names are a small set of names beside their
   code, as R-05 keeps them.
2. *The form of a kind.* Each kind of the library is a function of the form of the user's own.
   `values` has one row for each sample and one column for each channel. The result has one row for
   each target time. The library calls the function once for each stretch, with the target times
   inside that stretch. `established/interpolation_kinds_exact.py` contains the three kinds in this
   form (`linear`, `previous` and `sinc`). `'linear'` reads a value on the line between its two
   neighbours. `'previous'` reads the last sample before the time. `'sinc'` reads a weighted sum of
   the 32 samples around the time. Its weights are a sinc function under a Lanczos window that
   reaches 16 periods to each side. Write the kinds beside the windower of a continuous stream
   (`data/processors/continuous.py`, W-05).
3. *The reading of a window.* Each value is read at the exact time of its slot, between two samples
   of one stretch. A window is dropped when one of its slots lies in a hole, before the first sample
   or after the last one. The reader counts the values of the kept windows that are no recorded
   sample (item 5 of the rule). A value is a recorded sample when its slot lies on the time of a
   sample, within the tolerance of the stretches (W-13, item 1). The call gives the number in a line
   of the log. W-16 makes the number a part of the one line about the windows of a call.
4. *How long a pause a kind may cross.* `gap_multiple` says it. With the default 1.5 a kind fills no
   missing sample. `'linear'` with `gap_multiple=2.5` fills a single missing sample with the mean of
   its two neighbours.
5. *`'sinc'`.* A value needs 16 samples of its stretch on each side, so a window nearer to a hole or
   to an end of the recording is dropped and counted. The call stops when `'sinc'` meets a
   `gap_multiple` of 2 or more, because the kernel cannot read around a missing sample. The message
   names `'linear'`. The call warns when the time stamps of the stream lie more than a tenth of a
   period off a regular clock. Up to that distance the kernel reads as on a regular clock.
6. *The warning about filled windows.* `bridged_share` gets its new role. A value counts as filled
   when it lies in a pause longer than 1.5 periods. The call warns when more than this share of the
   values of a kept window is filled (30 % by default). The warning gives the number of such
   windows. Its text gains the number of the kept windows without a recorded value. It also names
   the remedy, a `gap_multiple` shorter than a window.
7. *The split.* A kind that uses samples outside its window makes neighbouring windows share
   samples. `'sinc'` does this for every window, by 16 periods on each side. `'linear'` does it by
   one sample, for windows that start between two samples. The checks of the split read the span of
   a row (training/trainer.py:507-525). Add the reach of the kind to that span, so that the gap
   between the training rows and the test rows covers it. The library cannot know the reach of a
   function of the user's own. The page of the setting says so. This sentence of the page is a
   detail of the author.
8. *The shift of the rows at each epoch.* A stream with a kind moves between its samples, as every
   continuous stream on the grid route does today (item 12 of the rule). A moved window is tested as
   an unmoved one. `GridShifter.moves` keeps its answer (W-13, item 6).
9. *A quantity over time.* With a kind the rows are read at their times inside a stretch. A row in a
   hole is missing, as in W-14. The message that stops the call names both fixes: the step of the
   slower stream or an interpolation. The line of the log counts the rows that are no recorded
   sample.

While this phase runs, the two settings are keys of the settings of a continuous stream, as in
`Processing(y='continuous', y_time=t_speed, y_params={'window_size': 0.5, 'interpolation_method':
'linear', 'gap_multiple': 2.5})`. `README.md` shows four calls in the decided form (after "The two
costs of the default").

**Tests.**
- `'linear'` with the default `gap_multiple` reads a window between two samples on the line and
  drops a window with a missing sample.
- `'linear'` with `gap_multiple=2.5` fills a single missing sample with the mean of its two
  neighbours. It drops a window with two missing samples in a row.
- `'previous'` gives each value the last sample before its time.
- `'sinc'` gives the values of `sinc` in `established/interpolation_kinds_exact.py` on the same
  samples. A window nearer than 16 samples to a hole or to an end of the recording is dropped and
  counted.
- `'sinc'` with `gap_multiple=2` stops the call with a message that names `'linear'`. `'sinc'` on
  time stamps that lie more than a tenth of a period off a regular clock warns.
- A function of the user's own is called once for each stretch, with the samples of that stretch and
  the target times inside it.
- The warning of `bridged_share` is raised for windows of 5 values inside a pause that
  `gap_multiple` lets the line cross. It gives the number of the kept windows without a recorded
  value.
- The check of the split counts the reach of `'sinc'` and of `'linear'` in the span of a row.
- A call with `'linear'` on a grid between the samples gives the number of the values of its windows
  in a line of the log, because none of them is a recorded sample. With `gap_multiple=2.5` on a grid
  on the samples the number is the number of the filled values.
- A 30 Hz stream with `'linear'` on a 100 Hz grid gives a quantity over time its rows. The line of
  the log counts the rows that are no recorded sample.

**Pages.** `reference/PARAMETERS.md` gets the row of `interpolation_method`. Its rows of
`gap_multiple` and `bridged_share` say what the two settings do after this step (88-89).
`reference/USING.md` gets a part on how a continuous stream is read, with the table of the three
kinds and what the page of each kind warns about (`README.md`, "The kinds of interpolation").
`reference/MESSAGES.md` gets the entries of the two new messages of `'sinc'` and the new text of the
warning about bridged values (403-408). `reference/TESTING.md` lists the new tests.

**Numbers.** No number of a call that leaves `interpolation_method` unset changes.

**Done when.** The new tests pass. The snapshot of S-02 is unchanged.

**As executed.** The three kinds are the functions `linear`, `previous` and `sinc` of `data/processors/continuous.py`, written after `established/interpolation_kinds_exact.py`. `interpolation_kind` turns the setting into a function and refuses any other name. A slot that lies on a sample within the tolerance of the stretches reads at the time of that sample, so every kind returns the recorded sample there. `'previous'` would otherwise take the sample before. Item 7 gives a reach to `'previous'` as well, one period, because its first value reads the sample before the first slot. The reach of `'sinc'` is 32 periods, 16 on each side. `RowPlan.geometry` adds the longest reach of the streams on the grid in time to the span of a row (`RowPlan.reach`). A plan cut by sample number puts every slot on a sample, so a kind changes no value there and reaches nowhere. `'sinc'` drops no window near an end on that route. For a quantity over time `one_step_series` returns the reach in rows of the grid as a third value. `spec_geometry` adds it to the span. Its check that the rows tile time reads the window and the step without the reach. A chunk of a rigorous ladder keeps 17 samples on each side of its stretch of a stream read with `'sinc'` (`plan._margin`), so the window at an edge of the chunk reads what it read in the whole recording. The warning about an irregular clock measures how far the stamps lie from the least-squares clock of their stretch (`grid._fitted_clock`). The stop of `'sinc'` with a `gap_multiple` of 2 or more is an error, so `reference/USING.md` and `reference/PARAMETERS.md` describe it, as in W-14. The warning of `bridged_share` counts the kept windows without a recorded value among all kept windows. A result whose settings hold a function of the user's own writes `<function>` for it to JSON. `Results.save` pickles the function, so `Results.load` needs it importable, as any pickle does.

**After the review.** The review of 8 Dec 2026 found four defects, and W-15 h2 repairs them. A plan of streams that start together and step together took the unfold route. That route never builds the windower of a continuous stream, so an interpolation had no effect there. A stream with an interpolation now always takes the grid in time. The paragraph above said that a kind changes no value on the unfold route. That held only for streams whose clocks agree exactly, and a clock 0.3 periods late took that route as well. An unknown kind and `'sinc'` with a `gap_multiple` of 2 or more now stop the call where the settings of a stream are resolved (`check_interpolation`), on every route. The reach of item 7 is now the samples that a window reads beyond the window. A window of n slots reads n periods and the reach of its kind. On a grid faster than the stream this is more than one period beyond the window. The windower of a kind reads the samples of a stretch as one slice, so its cost grows with the recording and no longer with its square. No number of the snapshot changed.

### W-16 One message about the windows that a call dropped

**Decided.** The owner asked for the message in the tenth answer (4 Dec 2026). The owner agreed to
rule 3 of the message in the eleventh answer and to rule 2 in the twelfth. The thirteenth answer
agreed to the group of the new threshold. `README.md` states the six rules ("The message about
dropped windows"). The rules 1, 4, 5 and 6 are details of the author.

**Why.** The warning about dropped windows is raised where the windows of a task are built
(`report_retention`, data/handler.py:58-87). It compares the kept share with a number that is
written in the code, 0.5. Its text names one remedy, `drop_empty_windows` of a spike stream,
whatever dropped the windows. A call that keeps more than half of its windows says nothing about the
windows that it dropped.

Since W-13 a missing sample drops every window that contains it. With 5 % of the samples missing one
at a time, 46 % of the windows of 15 values are left and 8 % of the windows of 50 values
(`README.md`, statement 5 of the comparison). The user then needs the number, the cause and the
setting that brings the windows back.

**Change.**
1. *Where the windows are counted.* Count the dropped windows once for a call, where the rows are
   planned (W-07, item 4). Count them for each stream with the cause: a hole of a continuous stream,
   an empty window of a spike stream, too few labels of a categorical stream, or a window that
   reaches outside the recording. A window that reaches outside the recording is counted apart.
2. *One line of the log.* A call that drops windows says so in one line of the log. The line gives
   the number of the dropped windows of each stream with the cause. For a hole it adds the longest
   pause. The line also contains the two numbers that W-13 and W-15 report. W-13 counts the windows
   that continue across a missing sample (item 10). W-15 counts the values that are no recorded
   sample (item 3).
3. *A big drop is a warning.* The line becomes a warning when the share of the windows that are left
   is below `warn_retained_window_fraction_below`. The setting is new. Its default is 0.5, the
   number of today. The warning takes the place of the warning of `report_retention`, so a call
   raises one warning about dropped windows. Delete `report_retention`. The row plan takes the three
   numbers that the function returns from the count of item 1: the windows that were built, the
   windows that were kept and their share (data/plan.py:314 and 350). While this phase runs, the
   setting is a field of `Training` beside `small_sample`. N-01 moves both to `Evaluation`.
4. *The warning names the remedy.* For the windows that a hole of a continuous stream dropped, the
   warning writes the setting in a form that the user can copy. The form is `'linear'` with the
   `gap_multiple` that covers the most frequent pause. The warning adds the number of the windows
   that this setting keeps. The count needs the time stamps only. The warning also names the longest
   pause, so that the user sees how many values in a row a larger `gap_multiple` would create. For
   windows that were dropped for another cause the warning names the setting of that cause, as the
   warning of today does with `drop_empty_windows` of a spike stream. It names no interpolation for
   a window that reaches outside the recording. The warning ends with the name of its threshold.
5. *Few rows after a drop.* The small-sample warning stays the one warning about few rows
   (`_warn_small_sample`, run.py:1725-1764). When windows were dropped, its text gains one sentence
   with the number of the dropped windows and the remedy of item 4. A short recording that keeps 180
   of 300 windows then hears about the drop, although more than half of its windows are left.
6. *A quantity over time.* The same message counts rows. It adds that a filled row changes a
   quantity over time. With 5 % of the samples filled by a line, storage rose by up to 0.03 bits and
   the transfer entropy fell by up to 16 % (`established/reading_rules_library.py`, part 3 b).
7. *The result.* A result reports the share of the windows that were kept (`window_retention`,
   `retained_window_fraction` after N-06). Today the table of the runs has this column for a trained
   estimator only (analysis/task.py:565-574). A KSG result has none
   (`established/small_sample_after_drop.py`). Give the column to every result.

`README.md` shows the warning of item 3 with numbers that are made up. Its words are those of the
decided form. While this phase runs, the warning writes the remedy as a key of the settings of the
stream, as in `y_params={'interpolation_method': 'linear', 'gap_multiple': 2.5}`. It names the group
`Training`. A-15, N-01 and N-02 give the text its final words.

**Tests.**
- A call that drops a fifth of its windows writes one line to the log and raises no warning. The
  line gives the number for each stream with its cause.
- A call that keeps fewer than half of its windows raises one warning with the remedy and the name
  of the threshold, whatever `n_workers` is. A call that keeps 40 % of its windows raises none with
  `warn_retained_window_fraction_below=0.3`.
- The call that the warning writes keeps the number of windows that the warning gives.
- A spike stream with empty windows gets the remedy `drop_empty_windows`. A window that reaches
  outside the recording is counted apart.
- A recording that keeps 180 of 300 windows raises the small-sample warning with the sentence about
  the 120 dropped windows.
- A quantity over time with a filled row gets the sentence that a filled row changes a quantity over
  time.
- A KSG result has the column of the kept share.

**Pages.** `reference/MESSAGES.md` gets the new text of the warning about dropped windows and of the
small-sample warning. `reference/PARAMETERS.md` gets the row of the new threshold. The paragraph on
`window_retention` in `reference/USING.md` ("One grid for every stream") says what the line of the
log and the warning contain. `reference/TESTING.md` lists the new tests.

**Numbers.** No estimate changes. A KSG result gains the column `window_retention`.

**Done when.** `grep -rn "report_retention" neural_mi/` shows nothing. The new tests pass.

**As executed.** The count is `plan._drops` for the windows of a grid in time and `offsets.offset_drops` for the rows of a quantity over time. Both give a `StreamDrop` for each stream. `plan.report_dropped` writes the line or the warning, and `plan.drop_note` gives the sentence of the small-sample warning. The windower of a continuous stream marks the invalid windows that reach outside the recording (`outside`). Its `remedy` reads which windows `'linear'` keeps with a `gap_multiple` half a period above the most frequent hole. The most frequent hole is the most frequent length of a hole in whole periods. Two details had no rule in the plan. First, the rows of a quantity over time that a stream slower than the grid leaves without a sample are no hole. The message counts them as a cause of their own and names the step of that stream and `'linear'`, as the message of W-14 that stops the call does. Second, the count of the windows that the remedy keeps must be the count of the call with the remedy, as the test of the plan asks. W-15 ended the grid of a stream read with a kind at the window whose last slot lies on the last sample, so that call built one window more. A kind now ends the grid where the default reading ends it. A window whose last slot then lies after the last sample reaches outside the recording and is counted apart. The message is composed from sentences, so `tests/test_docs_drift.py` reads the warning from its literal parts. The entry of `reference/MESSAGES.md` is keyed by its first and its last sentence. The line of the log that stays below the threshold has no entry of its own, and the entry of the warning describes both. The three lines of the log of W-13, W-14 and W-15 that the message contains now lost their entries. The snapshot changed in the columns of four KSG cases. No estimate changed.

**After the review.** The review of 8 Dec 2026 found six defects, and W-16 h2 repairs them. The count of the remedy of a quantity over time now accounts for a time filter of `Preprocessing`. `MissingRows.after_preprocessing` measures how far the filter reached after each missing row and takes the same reach from the rows that the remedy keeps. The filter that the call with the remedy fits can have another order, so the message says "keeps about" there. The plan asks that the call of the warning keep the number that the warning gives. That holds for windows and for rows without a time filter. The small-sample warning names the setting of every cause (`plan._remedies`). A rigorous result reports the kept share of its whole plan (`estimate._retention_of`). A grid without a window says that the streams hold no window. The remedy is written in the form of the caller, `processor_params_x=...` for `create_dataset`. The check of the settings reads the maximum of a schema entry. The review also found that KSG failed with an `IndexError` when it had fewer rows than its neighbours need. It now stops with the reason (`ksg._check_rows`). Seven rigorous cases of the snapshot gained the columns of the kept share. No estimate changed.

## Phase T: the trainer and the task

`Trainer.train` is one method of 989 lines with 44 keyword arguments (training/trainer.py:247-1235),
and `run_training_task` is one function of 456 lines (analysis/task.py:152-607). Both have clear
seams. Each step below moves one part out without changing what it computes, and the snapshot of
S-02 guards every step. A step may claim that the numbers are unchanged only after it has checked
that the random draws keep their order.

**After the second review.** The review of phase T (8 Dec 2026) found that the count for `'linear'` of a stream slower than the grid counted the rows after its last sample as filled. A transfer entropy with a stream at 33 Hz promised 1998 rows, and the call with `'linear'` kept 1997. W-16 h3 counts from the reading of `'linear'` itself (`ContinuousWindowDataset.linear_reading`, `MissingRows.linear`). A test compares the count with a call that uses `'linear'` at three rates and two strides.

### T-01 The split helpers become functions

**After Part 1.** `held_out_rows`, `rows_to_fill_a_batch` and `too_few_held_out` are already
functions of `training/trainer.py` (lines 66, 76 and 89). The three split methods are still methods
(lines 1480, 1485 and 1534). Move all six to `training/split.py`. The importers of the three
functions follow: run.py:1650 and 1677, analysis/rigorous.py:671, and the docstring at
training/epochs.py:187.

**Why.** `_create_random_split`, `_create_blocked_split`, `_select_eval_indices`,
`held_out_rows`, `rows_to_fill_a_batch` and `too_few_held_out` are methods of the trainer, but
`analysis/dimensionality.py:109-119` calls them on a stand-in object that contains only a
generator. `_rng_of` (trainer.py:57) exists for that call.

**Change.** Move the six to `training/split.py` as functions that take a generator. Update
`dimensionality.py`, `analysis/rigorous.py:671-676` and the trainer, and delete `_rng_of`.

**Tests.** `tests/test_held_out.py` and `tests/test_trainer.py` guard this step.

**Done when.** `grep -n "SimpleNamespace" neural_mi/analysis/dimensionality.py` shows nothing.

**As executed.** The three methods are the functions `create_random_split`, `create_blocked_split` and `select_eval_indices`, each with the generator as an argument. `_ranks` and `_sample_with_minimum_distance` moved with them. `SPLIT_MODES` moved too, because it names the ways in which the rows are split. The call of the rigorous ladder that the step names is in `analysis/ladder.py` now (E-02). The tests that spied on the methods now replace the functions in the module of the trainer.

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

**As executed.** `train(dataset, settings)` reads each setting with `setting(settings, name)`, one line for each, at the start of the method. `tests/test_settings_are_read.py` finds a read by such a call, so a shorter form would hide the reads from it. `train_indices` and `test_indices` have no default in the schema and are read with `.get`. The scheduler and the two seeds are no settings of the call. The task builds the scheduler and draws the seeds, so they became arguments of `Trainer(...)` beside the optimiser. The trainer still makes a new generator from `split_seed` at each call of `train`. The helper of item 3 is `tests/train_settings.py`. It calls `base_settings`. The spies of four tests read the settings in place of the keyword arguments.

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

**As executed.** The parser is `_subset_rows` of `training/trainer.py`. It keeps the meaning of every value of the two settings and the two texts of the message. The warning about tracking every row stays with `track_embeddings`. The number of blocks of the held-out rows and of the training rows behind the estimate is counted once, where each set is drawn. The line of the log about the training side counts the blocks of the larger of its two sets, the rows behind the estimate and the rows of the curve, so it keeps its own count. `_eval_blocks` was already the one loop over evaluation blocks (After Part 1).

### T-04 The checkpoint keeper, the diagnosis and the embedding tracker leave `train()`

**Why.** `train()` also keeps and drops checkpoint copies (lines 735-864), diagnoses the curve
and gives its warnings (943-1115), and tracks and rotates embeddings (806-833 and 1160-1196).

**Change.** Move each part to its own function or small class, one commit each. Put the
diagnosis in `training/epochs.py`, beside the rule for the reported epoch.

**Tests.** `tests/test_best_epoch.py`, `tests/test_epoch_rule.py` and
`tests/test_embedding_extraction.py` guard this step.

**Done when.** `train()` is the epoch loop with calls to these parts, in under about 200 lines.

**As executed.** The three parts of the step left `train()` in three commits. `_Checkpoints` keeps the copies of the network (h1). `diagnose` of `training/epochs.py` takes the reading of the curve (`Reading`) and the counts of the evaluated rows (`EvalRows`) and returns the results together with the epoch whose network gives the estimate (h2). `_EmbeddingTracker` records and rotates the embeddings (h3). These three parts alone left `train()` with 513 lines. A fourth commit (h4) therefore moved the split, the evaluated rows and the reading of the networks after training. `split_rows` and `evaluated_rows` of `training/split.py` draw from the generator of the run in the same order as before. The parser `subset_rows` and the count `blocks_of` moved with them. The method `_read_curve` reads the curve and evaluates the networks that the reading names. Small functions of the module take the cap of the batch size, the count of epochs with a NaN value and the step of the scheduler. `train()` has 210 lines, including its docstring of 26 lines. It still moves the decoders to the device, because item 2 of T-07 removes one of the two moves. Five settings that `train()` read after h2 without using them are now read only by `diagnose`. The tests that spy on the split now replace the functions in `training/split.py`. No number of the snapshot changed.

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

**As executed.** `evaluate` is `_safe_eval_mi` under a public name, with `max_rows` in place of `max_samples`. It keeps `all_rows`. The trainer evaluates every row in blocks, but the sweep of `mode='precision'` draws one random subset of `max_rows` rows when its rows are more. The record is `TrainingRun` of `training/trainer.py`. Its field `trainer` holds the trainer when the task keeps its network. `run_training_task` then returns the record under `TRAINED_KEY` of `analysis/task.py`. The attribute `last_train_indices` and the keys `_trainer`, `_dataset`, `_frozen_eval_x` and `_frozen_eval_y` are gone. The tests that call `train()` read the field `results` of the record. `mode='dimensionality'` reads no private part of the trainer since T-01.

**Decided after the phase.** The report on phase T showed that the sweep scored each tau on a random subset of its own when the training rows outnumbered `max_eval_samples` (`established/precision_subsets.py`). The owner chose on 8 Dec 2026 that every tau scores the rows behind the reported estimate. T-05 h2 adds `estimate_rows` to `TrainingRun`, the index of these rows as evaluation read them, and the sweep scores them with `evaluate`. `evaluate` then had no caller of its random subset, so it lost the subset and the argument `all_rows`. Its signature is `evaluate(x, y, max_rows)`, as the step asks. The values at tau = 0 and at five levels that change nothing now equal the baseline.

### T-06 `run_training_task` becomes a short function

**Why.** After E-05 and E-13 the function still infers the sizes of the inputs (task.py:244-289),
runs the KSG branch (291-292), builds the critic and the decoders (293-389), trains, extracts
embeddings and assembles the result, all inline.

**Decided.** The owner decided on 8 Dec 2026 that a network whose training fails does not stop
the call (point 4 of the report on phase E). A sweep of twenty configurations keeps the
configurations that trained when one fails, instead of losing all of them.

**Change.** Write one function for each of these parts and call them in order. Delete the
`del dataset` and the cache check at task.py:588-592, since both do nothing after E-05. The
function catches a `TrainingError` of its network and records the network as failed: `train_mi`
is NaN, and the result carries the message of the error. The call warns once for each failed
network, with its configuration and the cause, and goes on. Any other exception still stops the
call with its traceback. A ladder leaves a failed rung out and counts it, as it does for a rung
that produced nothing.

**Tests.** A sweep in which one configuration raises `TrainingError` returns the other
configurations, with a warning that names the failed one.

**Done when.** `run_training_task` is under about 60 lines.

**As executed.** `run_training_task` has 22 lines. It calls `_seed_generators`, `_dataset`, `_input_sizes` and, for a network, `_train`. `_train` calls `_scale_inputs`, `_critic`, `_decoders`, `_trainer`, the training, `_embeddings` and `_failed`. The memory of the device is freed after `_train` has returned, when the objects of the network are gone. E-05 had already removed the cache check, and the step deletes `del dataset`. The warning about a failed network names it by its labels. `with_model_labels` gave the labels only to a network that is saved, so it now gives them to every network. The rule of the ladder needed no change, because a failed network gives a NaN rung. The fit already leaves such a rung out and counts it in `zero_rungs`. The message of the ladder and its entry in `reference/MESSAGES.md` now name the failed training as a cause. `training_error` joins the columns of `runs` (`assemble.NETWORK_KEYS`). A script checked a conditional MI whose term fails to train in one of two repeats. That repeat is NaN with `failed_term='mi_xw_y'`, `n_failed` is 1 and the other repeat keeps its value. A baseline of `mode='precision'` that failed had no record of its run, so the sweep stopped with a `KeyError`. A second commit (T-06 h2) gives such a configuration NaN at every tau and no threshold (`precision._without_baseline`).

**After the review.** Two sonnet agents reviewed T-06, T-07 h2 and W-14 h2 before the push. They only read and ran scripts. The review of the failed networks confirmed four defects, and T-06 h3 repairs them. Two failed networks whose labels differ only in numbers gave one warning, because `repeats._kind` takes the numbers out of a message. The warning has the category `TrainingFailedWarning`. Its attribute `each_shown` makes each message its own kind. `engine._run_preparation_grid` gave the values of a part to the labels only for a saved network, and the validator of the part refused the key of the labels. Both now hold for every network. A permutation trial ignores the warnings of its networks, so `attach_nulls` says how many trials gave no value. `dimensionality._best` leaves a failed fit out, so a split whose fits all failed has no plateau and its own warning. Each fix has a test that fails on the code before it. The review of T-07 h2 and W-14 h2 found no defect. It showed that the count for `'linear'` of a slower stream counted the rows after its last sample (W-16 h3), and that the description of `max_n_batches` overstated the bound for a network that scores pairs (T-07 h3). A transfer entropy with `bidirectional=True` named a failed reverse term in `failed_term`, but `n_failed` of `dataframe` counted only the forward value. The owner decided on 8 Dec 2026 to count the reverse direction apart and to take the name from the grammar of `names.md`. T-06 h4 adds `n_failed_repeats_reverse`. A count names its things (`n_failed_repeats` in phase N). `reverse` marks the direction that `bidirectional=True` adds, as in `estimate_reverse`.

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

**As executed.** Two commits. h1 made items 1 to 3. The docstring of `Trainer.__init__` got a first line, and `train()` declares that it returns a `TrainingRun`. The trainer moves the decoders when it is built and no longer in `train()`. `get_embeddings` is the one method. A custom critic defines it, so the pages and the message of the refusal name it in place of `get_training_embeddings`. h2 made item 4. A script established the reading of the audit (`established/chunking_in_training.py`). In training, chunks of 64 rows changed the embeddings of an encoder with a batch-norm layer by up to 2.77 and its running mean by 0.025. They kept 1,172,992 bytes for the backward pass where one pass kept 926,080. In evaluation the chunks changed nothing. `names.md` renames the setting to `max_rows_at_once` in phase N, so it is a number of rows. A network reads the whole batch at once in training (`self.training`) and reads at most `max_n_batches` rows at once in evaluation. The rows of a network that scores pairs are the pairs. The test of chunking now runs the critics in evaluation mode. A new test checks that a critic with a batch-norm layer embeds a training batch alike with `max_n_batches` 512 and 16.

### T-08 The encoders share what they repeat

**Why.** `GRU` and `LSTM` are nearly identical (models/embeddings.py:409-507). The Xavier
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

**As executed.** The recurrent encoder is `_Recurrent`. Its cell type is the class attribute `cell` of `GRU` and `LSTM`, because the factory passes an encoder only its own settings and would never set an argument of `__init__` for the cell. `_Recurrent` stores its layers under the name of the cell, so the names of the parameters stay. `_xavier(module, kinds)` replaces the six methods `_initialize_weights` and `_initialize_final_layers` of the MLP, the CNN1D, the transformer and the CNN2D. Without `kinds` it draws every parameter of more than one dimension, as the transformer did. The six `**kwargs` of the other built-in encoders are gone. `BranchedEmbedding` keeps `**branch_kwargs`, because it passes the settings of its branches through. A script compared the state dicts of nine encoders built under one seed before and after the step. Every name and every value was the same.
