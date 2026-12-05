# Part 1: the steps

This file contains every step of Part 1, in the order in which the steps are executed. The
`README.md` of this folder gives the scope rule and the rules for executing a step. Line numbers
refer to the source at commit `52ab085`. They drift as steps are committed, so find each symbol by
its name.

Every step has the same fields. **Why** gives the fault and the evidence. **Change** lists the
edits. **Tests** names the tests to add and the test files that must follow. **Pages** names the
reference pages that must follow. **Numbers** appears only when the step changes a number that a
user sees. **Done when** gives a check that passes or fails. **As executed** appears when the
step went another way than its text. It says what was done.

The steps are grouped in batches. One batch is the work of one sitting, and a second sitting
reviews its commits before the next batch starts.

| Batch | Steps |
|---|---|
| `flow` | V-01 |
| `spikes` | B-01, B-02, B-16, B-17 |
| `window` | C-01 |
| `run-a` | B-03, B-04, B-05, B-06, B-18 |
| `run-b` | B-14, B-13 |
| `review` | C-05 |
| `models` | B-07, B-08, B-09, B-19 |
| `analysis-a` | B-11, B-12 |
| `analysis-b` | C-02, C-03 |
| `results` | B-10, C-04, B-15 |
| `dead-a` | X-01, X-02, X-03 |
| `dead-b` | X-04, X-05 |
| `dead-c` | X-06, X-07, X-10 |
| `final review` | B-20 |
| `open points` | B-21 |
| `linear encoder` | B-22, B-23, B-24 |
| `establish` | Q-01 to Q-05 (done, see the last section) |

## The flow test, the guard for every later step

### V-01 The flow check becomes a test file

**Why.** The flow check of 18 Nov 2026 ran 42 checks through the public calls. Two routes to one
quantity gave identical numbers in 16 pairs, and every named function and mode gave its known
answer with KSG. The checks exist only as scripts in `plan/part1/flow_check/`. The suite has no
test that compares two routes, so a later step could break an agreement and no test would fail.

**Change.** Add `tests/test_flow.py`, built from `flow_check.py` and `followup.py`, with one test
for each check and three groups.
1. Two routes give one number (group A of the script, 16 checks). Each test asserts identical
   values for the same seed.
2. Known answers (group B, 17 checks). Each test uses `estimator='ksg'` and compares with
   `LatentGaussian.exact`, with the tolerance of the script.
3. Nulls (group C, 4 checks).

Follow these rules.
- Build the data in fixtures with module scope, and cache a result that several tests read.
- Run nothing at import time. The script had no `__main__` guard. Its check with two workers
  therefore started the script again in each worker.
- Skip a check that the suite already contains. Search `tests/test_reproducibility.py`,
  `tests/test_parallel.py`, `tests/test_known_answers.py` and `tests/test_oracle.py` first, and
  name in a comment the existing test that covers a skipped check.
- The file takes under two minutes with `-n0`. Shorten the training or the data before dropping a
  check, and drop the check with two workers if it alone takes more than 20 seconds.
- Leave group D (calls that only have to run) out, except its check of `plot()` on a KSG estimate.
  That check belongs to B-15.

**Pages.** Add the file to `reference/TESTING.md`.

**Done when.** `python -m pytest tests/test_flow.py -n0 -q` passes in under two minutes and
`tests/test_docs_drift.py` passes.

## The data layer

### B-01 Sort spike times before they are binned

**Why.** `BinnedSpikeDataset.__init__` (data/temporal.py:865-878) stores each neuron's spike
times unsorted, but its extent (884-888) and its counts (921-922) assume that they are sorted. In
the reproduction, 400 shuffled spikes gave 7 windows instead of 20, with spikes counted in the
wrong bins. `SpikeWindowDataset` sorts them (640-646), and `validation.py:148-152` tells the user
that the dataset sorts them in both cases.

**Change.**
1. Sort each neuron's times in `BinnedSpikeDataset.__init__`.
2. Reword the message at `validation.py:148-152` so that it names no class.

**Tests.** Add a test that shuffled and sorted spike times give equal tensors with `bin_size`
set, through `create_dataset` and through `run()`.

**Pages.** Update the entry of the reworded message in `reference/MESSAGES.md` if it has one.

**Numbers.** They change only for unsorted spike times with `bin_size`.

**Done when.** The new test passes.

### B-02 Remove `sample_rate` from the settings of a spike stream

**Why.** The schema accepts `sample_rate` for a spike stream (defaults.py:305-306), but
`create_single_dataset` passes it to neither spike dataset (data/handler.py:626-637). For a spike
stream it reaches only a log line in `analysis/lag.py:78`. `reference/PARAMETERS.md:106` says
that `mode='lag'` uses it. The owner decided that a setting that does nothing goes.

**Change.**
1. First confirm with a search that no code reads `sample_rate` for a spike stream apart from the
   log line. If some code does, stop and report.
2. Remove the key from the spike entry of the processor schema.
3. Make the log line in `lag.py` say that the lags of a spike stream are in seconds.

**Tests.** Add a test that a spike stream with `sample_rate` is reported as every other unknown
processor setting is. Remove the key from the tests that pass it (search `sample_rate` in
`tests/`).

**Pages.** Remove the row at `reference/PARAMETERS.md:106`.

**Done when.** `grep -n sample_rate neural_mi/defaults.py` shows no line in the spike entry.

### B-16 The binned form of a spike stream reads `n_seconds`

**Why.** `reference/PARAMETERS.md:102` describes `n_seconds` as the length of a recording that
runs past its last spike. The form with padded spike times uses it as the end of its extent
(`SpikeWindowDataset.get_temporal_extent`, data/temporal.py:708-725). The form with `bin_size`
has no such argument (`BinnedSpikeDataset`, 865-888), and `create_single_dataset` does not pass
it (data/handler.py:626-628). With `drop_empty_windows=False` and `n_seconds=20`, the padded form
built 20 windows and the binned form built 16 (script `established/q01b.py`). Two other places
already assume that the setting applies to both forms. They are
`permutation._spike_population_extent` (analysis/permutation.py:61-63) and
`run._deferred_window_count`.

**Change.**
1. `BinnedSpikeDataset` takes `n_seconds` and uses it as the end of its extent, by the rule of
   `SpikeWindowDataset`.
2. `create_single_dataset` passes it.

**Tests.** With `drop_empty_windows=False` and `n_seconds` past the last spike, both forms build
the same number of windows through `create_dataset`, and the windows after the last spike contain
zero counts. Without `n_seconds` nothing changes.

**Pages.** None. The page already describes the setting for both forms.

**Numbers.** They change only for a call with `bin_size`, `drop_empty_windows=False` and an
`n_seconds` past the last spike. Such a call now keeps the silent windows at the end.

**Done when.** The new test passes.

### B-17 A spike setting that the chosen form does not read is reported

**Why.** The spike processor has two forms, and `create_single_dataset` (data/handler.py:620-637)
passes each form only the settings that it reads. A setting of the other form is accepted and
ignored without a message. With `bin_size`, the ignored settings are `max_spikes_per_window`,
`no_spike_value`, `exclude_bursty_neurons` and `burst_threshold_multiplier`. Without `bin_size`,
the ignored setting is `normalize_bins`. Script `established/q01.py` shows identical tensors and
no message in each case.

**Change.**
1. First establish how the settings reach `create_single_dataset` through `create_dataset` and
   through `run()`, and whether the caller's own keys can still be told from the defaults there.
2. Warn once when the caller passed a setting that the chosen form does not read. The warning
   names the settings and the form that reads them. If the defaults are already filled in at
   that place, treat a value that differs from its default as passed by the caller.
3. Name the form that reads each of the five settings in its row of `reference/PARAMETERS.md`.

**Tests.** Add one parametrised test over the five settings. The warning is given through
`create_dataset` and through `run()`. No warning is given for a call that sets none of them, or
that sets one together with the form that reads it.

**Pages.** Add the warning to `reference/MESSAGES.md`.

**Done when.** The new test passes.

### C-01 A window contains every sample stamped inside it

**Why.** A window of 0.5 s at 25 Hz spans 12.5 samples. `RowPlan` cuts windows on one of two
routes for raw streams. The grid route counts every sample stamped inside the window and gives 13
(`slots_in_window`, data/temporal.py:69-86). The unfold route rounds to the nearest whole number
(`seconds_to_samples`, data/shift_windowing.py:37-48) and gives 12, because Python rounds 12.5
down and 13.5 up. `create_dataset` always uses the grid route, and `run()` uses the unfold route
for regular streams that start together. The same arguments therefore give windows of 13 samples
in one call and of 12 in the other. `permutation._window_rows` (analysis/permutation.py:162) has
its own copy of the rounding. The owner decided the rule: a window contains every sample stamped
inside it, so 12.5 samples make 13. `plan/evidence/conversions.txt` lists what each conversion
returns today.

**Change.**
1. `seconds_to_samples` returns `max(1, slots_in_window(value, period))`, so that one function
   defines the rule. Rewrite its docstring. Check which of the two modules imports the other, and
   import inside the function if a module-level import would form a cycle.
2. The step is converted by the same function (data/plan.py:241). This stays. A step equal to the
   window then equals it in samples, so consecutive windows share no sample.
3. The last line of `permutation._window_rows` calls `seconds_to_samples`.
4. `RowPlan.cut` (data/plan.py:352) converts a stretch of `end - start` seconds with the same
   function. Check with a test that a chunk of k rows, cut from a plan with a window of 12.5
   samples, has exactly k rows with `shift` off and with `shift` on. If it does not, compute the
   stretch from the sample counts of the window and the step.
5. Leave the two conversions that are not a width. The first is the count of samples that
   `BundleShifter` keeps (data/shift_windowing.py:285), a count of whole samples in a duration.
   The second is every conversion of a lag.
6. `RowPlan._rows_unfold` logs one line at information level when the window or the step is not a
   whole number of samples of a stream. The line names the stream and the samples that are used,
   for example "window_size=0.5 is 12.5 samples of stream 'x'. Each window takes 13 samples and
   the windows step by 13 samples."

**Tests.**
- In `tests/test_shift_windowing.py`, the conversions 12.5 to 13, 2.5 to 3, 13.5 to 14, 0.3/0.1
  to 3 and 1.0/0.1 to 10, and a window of 1.0 with the measured period 0.03333333333333144 to 30.
- In `tests/test_plan.py`, for 500 samples with `sample_rate=25` and `window_size=0.5`, the rows
  of `RowPlan` and the dataset of `create_dataset` both have 13 samples in a window. With the
  default step the unfold route gives 38 rows, and consecutive rows share no sample.
- The test of `cut` from point 4.
- Update every test that asserts the old rounding (search `seconds_to_samples` in `tests/`).
- Run `tests/test_shift_windowing.py`, `tests/test_plan.py`, `tests/test_data_processors.py`,
  `tests/test_permutation.py`, `tests/test_rows.py` and `tests/test_flow.py`. Confirm the names
  with `ls tests` first.

**Pages.** Add one sentence to `reference/USING.md` where `window_size` is introduced. A window
that is not a whole number of samples takes every sample stamped inside it, so 0.5 s at 25 Hz
takes 13 samples.

**Numbers.** They change only for a window or a step that is not a whole number of samples, on
regular streams that start together. Such a window takes one more sample in the cases that used
to round down.

**Done when.** The new tests pass and `grep -n "int(round(float(window)"
neural_mi/analysis/permutation.py` shows nothing.

### C-05 A chunk contains the rows of its parent, and streams of two rates stay together

**Why.** The rigorous ladder cuts a plan of raw streams into the plans of its chunks
(`RowPlan.cut`, data/plan.py). The review of the first batches probed 1,680 chunks of two continuous
streams, and 1,129 of them did not contain the rows of their parent. Four faults were behind
them. Three are older than Part 1.

1. A plan cuts its rows by sample number when its streams are regular and start together. Each
   stream then steps by a whole number of its own samples. A step of 0.25 s is 7.5 samples at
   30 Hz and 25 samples at 100 Hz, so the first stream stepped by 8 samples (0.267 s) and the
   second by 0.25 s. After 150 rows the two streams were 2.5 s apart, and no message said so.
2. A chunk of streams with two rates had one row too few, or raised "Not enough samples". Each
   stream was cut to its own need, and `BundleShifter` then cut every stream to the shortest one
   in time.
3. A chunk of a plan on the grid in time chose its route again. Regular streams whose clocks
   start apart are on the grid. Their chunk started together, so it was cut by sample number, and
   its rows were not the rows of its parent.
4. A continuous window on the grid is read by interpolation between samples. A chunk kept only
   the samples inside its stretch, so the first value of its first row was zero.

The follow-up of C-01 (`ff1f789`) made the count right for streams of one rate. With two rates
and shifting windows it made fault 2 worse.

**Change.** Every change is in data/plan.py.
1. `RowPlan.route` puts a plan on the grid when its streams would move more than half a sample
   apart over the plan. Half a sample is the tolerance that the route already applies to the
   starts of the streams.
2. On the route by sample number, `RowPlan.cut` counts in samples. Row i of a stream starts at
   its sample `i * step`. Every stream gets the samples that its rows and their shifts read, and
   no stream is left shorter in time than the longest need.
3. A chunk keeps the route of its parent. A chunk cut by sample number carries the periods of
   its parent (a new argument `periods` of `RowPlan`), and a plan with given `times` is on the
   grid.
4. A cut in time keeps one sample on each side of its stretch (`_samples_around`).
5. The information line of C-01 names the step as well as the window.

**Tests.** In `tests/test_plan.py`, `TestStreamsStepTogether` checks that row i starts at the same
time in every stream. `TestAChunkContainsTheRowsOfItsParent` checks five chunks in each of eight
plans, with fixed and with shifting windows. It compares the count, the route, the values at
offset 0 and the values at the largest shift. Thirteen of the 22 cases failed before the change.
The script `established/chunk_probe.py` repeats the comparison for 14,664 chunks of continuous,
categorical and spike streams. No chunk has a wrong count or a wrong route, and no value differs
from its parent's by more than rounding. One difference remains by design. A chunk numbers the
labels of a categorical stream again, so a chunk that lacks a label has other codes than its
parent.

**Pages.** `reference/USING.md` (units of time, window shifting) and `reference/INTERNALS.md`
(the row plan) state the rule for streams of two rates.

**Numbers.** They change in three cases.
1. Streams with two sample rates, when the step is not a whole number of samples in each stream.
   Their rows are now placed on the grid in time. Before, the rows of the two streams were
   misaligned.
2. A rigorous run on streams with two rates. A chunk no longer loses a row, and the run no longer
   stops with "Not enough samples".
3. A rigorous run on the grid in time (a spike stream with a continuous stream, or clocks that
   start apart). The first row of a chunk no longer contains a zero in place of an interpolated
   value, and a chunk of regular streams keeps the rows of its parent.

Streams of one rate that start together are not affected.

**Done when.** The new tests pass.

### B-20 A time vector given for a spike stream is reported and not read

**Why.** `create_single_dataset` passed the time vector of a spike stream to `SpikeWindowDataset`
in the position of its `window_manager` (data/handler.py). A call such as
`Processing(x='spike', x_time=t)` therefore stopped with `AttributeError: 'numpy.ndarray' object
has no attribute 'register_observer'`. With `bin_size` the same vector was dropped without a
message. A spike stream needs no time vector, because its values are the spike times. The review
of X-04 found the call.

**Change.** Do not pass the vector. Warn once per run that a time vector given for a spike stream
is not read.

**Tests.** `tests/test_data_processors.py`: for both forms of the processor, through
`create_dataset` and through `run()`, a call with the vector warns once and builds the same
windows as a call without it.

**Pages.** A new entry in `reference/MESSAGES.md`, one sentence in "Units of time" of
`reference/USING.md`, and the row of `x_time` in `reference/PARAMETERS.md`.

**Numbers.** None for a call that ran before. A call that stopped with the error now runs.

**Done when.** The new tests pass.

**As executed.** The estimate with the vector equals the estimate without it in `estimate`,
`sweep` with two workers, `rigorous`, `lag`, `conditional` with a spike W, a permutation test and
transfer entropy on binned spikes.

### B-21 `full_trajectory` places a label in the slot of its timestamp

**Why.** `encoding='full_trajectory'` gives a window one slot per sample period, and
`CategoricalWindowDataset._move_full_trajectory` (data/temporal.py) filled the slots in the order
of the samples. A window with missing samples therefore moved every label after the gap to an
earlier time. With the samples from 0.3 s to 0.6 s missing, a window of ten slots contained
`0 1 2 1 2 0` and four empty slots, where the recording says `0 1 2`, four empty slots, `1 2 0`.
A jittered clock did the same on a small scale, because windows of ten slots received 9, 10 or 11
samples. No message said so. The owner asked for a closer look at Q-03, and it found this
(`established/q03_gap.py`).

**Change.** A label goes into the slot that its timestamp falls in. When two timestamps fall into
one slot, the later label stays. A stamp that rounds to the end of the window is left to the next
window.

**Tests.** `tests/test_data_processors.py`, `TestTrajectoryPlacesALabelAtItsTime`: a complete
clock, a gap, two labels in one slot, and a window that starts between two samples. Two of the
four failed before the change.

**Pages.** The row of `encoding` in `reference/PARAMETERS.md`.

**Numbers.** They change only for this encoding on a clock with gaps or jitter. A regular clock
gives the same windows as before, and the 49 guarded calls are unchanged.

**Done when.** The new tests pass.

## The entry `run()` and the named functions

### B-03 Validate `n_permutations`

**Why.** Only `min_permutations` is validated (run.py:1047). `n_permutations=0` returns a NaN
p-value, and `-1` raises `ZeroDivisionError` from a log message (run.py:512).

**Change.** Refuse a value that is not a positive integer, next to the check at run.py:1047 and
under the same condition as that check.

**Tests.** Add a test in `tests/test_permutation.py` that 0, -1 and 2.5 raise a `ValueError` that
names the setting.

**Pages.** Add the message to `reference/MESSAGES.md` if the page lists the message of
`min_permutations`.

**Done when.** The new test passes.

### B-04 Restore the cuDNN flags after a call

**Why.** `_run_flat` sets `torch.backends.cudnn.deterministic` and `benchmark` (run.py:1084-1085)
and never restores them, so one call slows the user's other GPU code for the rest of the session.

**Change.** Save both flags before they are set and restore them in the `finally` block at
run.py:1502-1505.

**Tests.** Add a test that both flags have their earlier values after `run()` returns and after
it raises.

**Done when.** The new test passes.

### B-05 Copy a mutable default when it is applied

**Why.** `apply_defaults` assigns the schema's default object itself (validation.py:409). The
four dict defaults (`estimator_params`, `augmentation_params`, `optimizer_params`,
`scheduler_params`) are then shared with `result.params`, and editing a result changes the
default of every later call.

**Change.** Copy the default with `copy.deepcopy`, as `default_of` already does.

**Tests.** Add a test that edits `result.params['base_params']['optimizer_params']` and then
checks that the schema's default is still empty.

**Done when.** The new test passes.

### B-06 Let Python report an unknown argument of `run()`

**Why.** `run()` collects unknown keywords in `**_removed` (run.py:672) and answers with a
paragraph about config objects (794-803). The paragraph was written for an older API that was
never released. A typo such as `seeds=1` gets this paragraph as its answer.

**Change.** Remove `**_removed` and the block that raises. Python then names the argument.

**Tests.** Replace the tests that match the old text (search `unexpected keyword` and the words
of the paragraph in `tests/`) by one that checks a `TypeError` naming the argument.

**Pages.** Remove the entry from `reference/MESSAGES.md` if it has one.

**Done when.** `grep -n _removed neural_mi/run.py` shows nothing.

### B-18 The small-sample warning counts the rows that are built

**Why.** When the windows are built inside each task (`mode='lag'`, or a processor with
`shift_windows`), `_run_flat` predicts their number from the extent of X in time
(`_deferred_window_count`, run.py:1520-1551) and gives the number to `_warn_small_sample`
(run.py:1387-1396). The prediction ignores every filter that removes windows later, such as
`drop_empty_windows`. For three neurons that fire only in the first 60 s of a recording of 300 s,
the prediction was 299 windows and 60 were built. The call with `shift_windows=True` gave no
small-sample warning, and the same data with `shift_windows=False` gave "Only 60 windows reach
the estimator" (scripts `established/q04.py` and `established/q04b.py`). The rows at offset 0
are already built at this place, for the data check.

**Change.** Give `_warn_small_sample` the smaller of the predicted count and the number of rows
built at offset 0. Change nothing else.

**Tests.** Add a test with the data of `q04b.py`, made small. The small-sample warning is given
with `shift_windows=True` as it is with `shift_windows=False`.

**Done when.** The new test passes.

### B-14 `transfer_entropy()` takes `prediction_horizon`

**Why.** `mode='transfer'` reads `prediction_horizon` (`Transfer` in config.py:365,
analysis/modes.py:562), and `te_spec` builds Y's future from it (analysis/transfer.py:27-41). The
two named functions cannot set it. `transfer_entropy` (quantities.py:677-731) passes only
`history_window`, `stride` and `bidirectional` in its `build`, and
`conditional_transfer_entropy` (734-774) does the same. The pages also describe the setting
loosely. `reference/PARAMETERS.md:326` says "how many rows ahead Y's future is", but the code
takes Y's next `prediction_horizon` rows as a block.

**Change.**
1. Add `prediction_horizon: int = 1` to both functions, as a keyword beside `stride`.
2. Validate it as `history_window` is validated, pass it in each `build` dict, and record it in
   `construction`.
3. Describe it in both docstrings as the number of Y's next rows that form its future.

**Tests.** Add tests with `estimator='ksg'` on a `LatentGaussian` series, in the test file of the
named quantities or in `tests/test_flow.py`.
- `transfer_entropy(x, y, history_window=2, prediction_horizon=2)` equals
  `offset_quantity({'x': x, 'y': y}, te_spec(2, 2))` for the same settings.
- The value is close to `oracle.exact` for A the two past rows of X, B the rows of Y at offsets 0
  and 1, and C the two past rows of Y.
- The default gives the same number as before the change.

**Pages.** In `reference/USING.md`, add the argument where the two functions are described and
correct the sentence at line 501. Correct the row at `reference/PARAMETERS.md:326`.

**Done when.** The new tests pass.

### B-13 Say in the pages where two calls differ by design

**Why.** Three differences are by design and are written nowhere.
1. On the same arrays and seed, `run(x, y)` and `instantaneous_mi(x, y)` agree by default, but
   they gave 0.73 and 0.61 bits with a random split and an evaluation subset. Rows given to
   `run()` without a processor carry no order in time, so a ladder cuts them in a random order
   (analysis/rigorous.py:624-643). The named functions record that consecutive rows are
   consecutive steps (quantities.py:384-388), so chunks are contiguous and the split's leak
   checks apply.
2. `create_dataset` always places windows on a grid in time. `run()` windows regular streams that
   start together by sample number. After C-01 the two give windows of the same width. The step
   and the rule that drops a window at the end can still differ when the window is not a whole
   number of samples.
3. The docstring of `run` says that `verbose=False` shows only errors. The code sets the level to
   warnings (run.py:1074).

**Change.** State the first difference in the docstrings of `run` and `instantaneous_mi`, where
quantities.py:544 now says only that `mode='estimate'` handles rows built in another way. State
the second in the docstring of `create_dataset`. Correct the third in the docstring of `run`.

**Pages.** Add the first paragraph to the part of `reference/USING.md` that introduces the named
quantities, and the second to the part on `create_dataset`.

**Done when.** The docstrings and the page say which call treats rows as ordered in time, and
how `create_dataset` places windows.

## The models

### B-07 Merge `scheduler_params` with the scheduler's own arguments

**Why.** `build_optimizer_and_scheduler` passes `step_size` to the `step` scheduler and then
passes `**scheduler_params` again (utils.py:1038-1050), so `scheduler_params={'step_size': 5}`
raises "multiple values". The same happens for `T_max` with `cosine` and `mode` with `plateau`.
The `cosine_warmup` branch never reads `scheduler_params`.

**Change.**
1. Build each scheduler's arguments as the library's values overridden by `scheduler_params`.
2. Read `scheduler_params` in the `cosine_warmup` branch, and refuse a key that the branch does
   not take.

**Tests.** Add a test for each of the four schedulers with its natural key.

**Done when.** The new tests pass.

**As executed.** `cosine_warmup` takes `start_factor`, `end_factor` and `total_iters` for its warm-up
and `T_max` and `eta_min` for its cosine part. Any other key raises a `ValueError` that lists
these five.

### B-08 Refuse a list `hidden_dim` where an encoder or a decoder cannot use it

**Why.** The schema accepts a list for `hidden_dim` (defaults.py:124). The list works for `mlp`,
`cnn`, `cnn2d` and `tcn`. For `gru`, `lstm`, `lru` and `transformer` it fails with an unrelated
torch error. `deepsets` silently uses only the first width (models/embeddings.py:871). With
`use_decoder=True` every encoder crashes at `models/decoders.py:124`.

**Change.**
1. First establish with a test which of the encoder names accept a list today.
2. In the validation of the model settings, refuse a list for an encoder that takes one width,
   with a message that names the encoder.
3. Refuse a list in `DeepSets` instead of cutting it.
4. Refuse a list together with `use_decoder=True`, with a message that says a decoder takes one
   width.

**Tests.** Add one parametrised test over the encoder names, and one for the decoder.

**Pages.** Add the new messages to `reference/MESSAGES.md`.

**Numbers.** A `deepsets` call with a list now raises instead of using the first width.

**Done when.** The new tests pass.

**As executed.** Both refusals are raised errors. `reference/MESSAGES.md` lists warnings and log
lines only, so the two texts are not on that page.

### B-09 Build each decoder from the settings of its own side

**Why.** With `use_decoder=True`, `run_training_task` builds both decoders from X's
`embedding_model`, `hidden_dim` and `n_layers` (analysis/task.py:333-348). The settings
`embedding_model_y`, `hidden_dim_y` and `n_layers_y` are ignored. A custom or `deepsets` encoder
gets an MLP decoder, and the only notice is a log line at information level
(models/decoders.py:584-593).

**Change.**
1. Build the Y decoder from the Y settings where they are set. Use X's settings otherwise. This
   is the rule that the encoders follow.
2. Turn the notice of the MLP fallback into a warning, and give it for a custom encoder too.

**Tests.** Add a test that spies on `build_decoder` with different X and Y encoders.

**Pages.** Add the new warning to `reference/MESSAGES.md`.

**Numbers.** They change for a call with `use_decoder=True` whose Y settings differ from X's.

**Done when.** The new test passes.

**As executed.** The message that no decoder exists for an encoder is now a warning. It was a log
line. For a custom encoder class it names the class.

### B-19 `TransformerDecoder` refuses a `hidden_dim` that its heads do not divide

**Why.** `TransformerDecoder` (models/decoders.py:407-410) lowers `hidden_dim` to a multiple of
its number of heads without a message, so `hidden_dim=30` with four heads builds a width of 28.
The `Transformer` encoder raises a `ValueError` in the same case (models/embeddings.py:775-777).
Through `run()` the encoder raises first, so only a caller of `build_decoder` or of the class
reaches the rounding (script `established/q05.py`).

**Change.** Replace the rounding by the `ValueError` of the encoder, with the same text.

**Tests.** `TransformerDecoder` with `hidden_dim=30` and four heads raises, and `hidden_dim=32`
builds a width of 32.

**Done when.** The new test passes.

### B-22 An MLP without a hidden layer reports the settings that it does not read

**Why.** `n_layers=0` builds an MLP of one linear layer (models/embeddings.py, `MLP`). The layer
has a bias. It has no hidden layer for `dropout`, `norm_layer`, `use_spectral_norm` and
`activation` to act on. It adds no linear path, because it is linear already. `MLP.reads`
answered at every depth that the encoder reads all six of its settings. The settings warning of
`run()` therefore did not list the five. A `sweep_grid` over one of them trained the same
network at every point. `ROADMAP.md` listed the fault. The owner asked for the fix on
4 Dec 2026.

**Change.**
1. `MLP.reads` answers at the depth 0 that the encoder reads `bias` only.
2. `_unread_model_settings` (run.py) asks each network at the depth that the call builds it
   with. The depth of a side is the length of a list `hidden_dim`. Without a list it is
   `n_layers`. Y uses its own `hidden_dim_y` and `n_layers_y` where they are set. The network of
   the concat critic is built with the depth of the call. The head of the hybrid critic and the
   head of a difference term always have a hidden layer.
3. The text of the warning says that an MLP without a hidden layer is one linear layer and reads
   only `bias`. It names the setting that gives the depth 0.

**Tests.** `tests/test_network_settings.py`, `TestAnMLPWithoutAHiddenLayerReadsOnlyTheBias`,
with 14 tests. Three of them build an MLP with two values of each of its six settings, at the
depths 0, 1 and 2. They compare the answer of `MLP.reads` with whether the two networks differ.
The others cover a list of widths, the text of the warning, five calls that stay quiet, the
hybrid critic, the concat critic, a difference term and the refusal of a grid. Six of the 14
failed before the change.

**Pages.** The entry of the warning in `reference/MESSAGES.md` and the row of `n_layers` in
`reference/PARAMETERS.md`.

**Numbers.** None changes, because the networks are built as before.

**Done when.** The new tests pass.

### B-23 `n_layers_y=0` builds a linear encoder for Y

**Why.** Y takes the depth of X where `n_layers_y` is unset. `build_critic` read the depth of Y
as `n_layers_y or n_layers` (utils.py), so the value 0 counted as unset. With `n_layers=2` and
`n_layers_y=0` both encoders had two hidden layers, and no message said so. The schema gave
`n_layers_y` no minimum, so `n_layers_y=-1` built the linear encoder that 0 asks for. The Y
decoder read its depth in the same way (analysis/task.py). The fault was found during B-22. The
settings check of `run()` already read `n_layers_y=0` as a depth of 0, so the check and the
builder disagreed.

**Change.**
1. `build_critic` and the builder of the Y decoder take the depth of X only where `n_layers_y`
   is None.
2. The schema gives `n_layers_y` the minimum 0, as `n_layers` has.
3. The refusal of a depth of 0 for an encoder that cannot be linear names the settings of its
   side. These are `n_layers_y` and `embedding_model_y` where they are set.

**Tests.** `tests/test_network_settings.py`, `TestADepthOfZeroForYIsAValue`, with five tests,
and `test_a_y_depth_of_zero_is_a_value` in `tests/test_decoders.py`. Four of the six failed
before the change.

**Pages.** The row of `n_layers_y` in `reference/PARAMETERS.md`.

**Numbers.** They change only for a call with `n_layers_y=0`. A call with a negative
`n_layers_y` now raises.

**Done when.** The new tests pass.

**As executed.** The owner asked for B-22 and had not seen this step when it was made. It is a
commit of its own, so that it can be taken back alone. On 5 Dec 2026 the owner confirmed that the
fix stays in Part 1 (`plan/part2/README.md`, "The sixteenth answer").

### B-24 An empty list of widths builds the linear encoder

**Why.** A list for `hidden_dim` gives one hidden layer for each width, so an empty list asks for no
hidden layer. The MLP builds this network (models/embeddings.py, `MLP`). `build_critic` read the
first and the last width of the list for the note on a large first layer and for the default width
of the hybrid head (utils.py). `Model(hidden_dim=[])` therefore stopped with `IndexError: list index
out of range` for the MLP, the CNN and the TCN. `hidden_dim_y=[]` and `hidden_dim_head=[]` counted
as unset through `or`. No message said so. The settings check of `run()` read an empty list as no
list. The fault was found during B-23. The owner decided on 5 Dec 2026 that an empty list means no
hidden layer and that the call says so.

**Change.**
1. `build_critic` reads an empty list as no hidden layer. The MLP is then the linear encoder
   that `n_layers=0` builds. An info message says how the call read the list. It names the
   encoder of X, the encoder of Y or both.
2. Y takes the widths of X only where `hidden_dim_y` is None, so `hidden_dim_y=[]` gives Y a
   linear encoder.
3. The CNN, the CNN2D and the TCN refuse an empty list with the reason that they give for
   `n_layers=0`. An encoder that takes one width refuses every list, as before.
4. The head of the hybrid critic needs a hidden layer (the schema refuses `n_layers_head=0`),
   so `hidden_dim_head=[]` is refused. With `hidden_dim=[]` the head takes its default width
   from the default of `hidden_dim`.
5. The note on a large first layer counts the only layer of such an encoder (the input times
   `embedding_dim`) and names `embedding_dim`.
6. The settings check (run.py, `depth`) reads an empty list as a depth of 0. The text of the
   settings warning names `hidden_dim=[]` or `hidden_dim_y=[]`.

**Tests.** `tests/test_network_settings.py`, `TestAnEmptyListOfWidthsIsNoHiddenLayer`, with 12
tests. One of them runs a call with `hidden_dim=[]` and a call with `n_layers=0` at one seed and
compares the two estimates. Ten of the 12 failed before the change.

**Pages.** The rows of `hidden_dim`, `hidden_dim_y` and `hidden_dim_head` in
`reference/PARAMETERS.md`. A new entry and two changed entries in `reference/MESSAGES.md`. The
row of the test file in `reference/TESTING.md`.

**Numbers.** None changes for a call that ran before. `Model(hidden_dim=[])` gives the estimate
of `Model(n_layers=0)`. A call with `hidden_dim_y=[]` gave the estimate of an unset
`hidden_dim_y` before and gives that of a linear encoder for Y now. A call with
`hidden_dim_head=[]` ran with the default head before and is refused now.

**Done when.** The new tests pass.

**As executed.** The owner decided what an empty list means. The owner did not say whether the fix
belongs to Part 1 or to the plan of Part 2. The author made it here, because a call that stops with
`IndexError` is a correctness fault with a clear fix. It is a commit of its own, so that it can be
taken back alone. The fast part of the suite passes with the change (2778 passed, 12 skipped). One
call on spike times gave the same estimate to the last digit with and without the change, at one
seed, with the shift of the windows and without it. On 5 Dec 2026 the owner confirmed that the fix
stays in Part 1. The owner also said that the level of a message follows from the written rules. By
these rules the message of an empty list stays at the info level (`plan/part2/README.md`, "The
sixteenth answer").

### B-25 A depth beside a list of widths warns for each network

**Why.** A network that takes a list of widths has one hidden layer for each width, so it does not
read its depth (models/embeddings.py, `MLP`). By principle 3 of the plan, a setting that the call
accepts and does not read produces a warning that names it (`plan/part2/README.md`, "The principles
that every step follows"). A call can set three pairs of a list and a depth: `hidden_dim` with
`n_layers`, the widths of Y with `n_layers_y`, and `hidden_dim_head` with `n_layers_head`. `run()`
warned for the first pair only. `Model(hidden_dim=[32], hidden_dim_y=[8], n_layers_y=3)` and
`Model(critic_type='hybrid', hidden_dim=[32], hidden_dim_head=[16], n_layers_head=3)` built the
network of the list and named no setting. The warning of the first pair read "n_layers=3 is
ignored". It did not say how to get three layers. It had the same text in a call in which the
encoder of Y or the head of the hybrid critic reads `n_layers`. The check of the sixteenth answer
found the gap (`plan/part2/established/sixteenth_answer_facts.py`, part 2). On 5 Dec 2026 the owner
asked that the warning says what to do for three layers of one width.

**Change.**
1. One function of run.py (`_warn_depths_beside_a_list`) judges the three pairs in every
   configuration of a grid, as `build_critic` builds the networks. It replaces the check of the
   first pair in `run()`.
2. The warning names the list, the network that takes it and the depth that this network does not
   read. The network is the encoder of X, the encoder of Y, both encoders, the network of
   `critic_type='concat'` or the head of the hybrid critic. Beside `n_layers` the encoder of Y is
   named only where it has neither widths nor a depth of its own.
3. The warning ends with the call for that many hidden layers of one width. For `hidden_dim=[32]`
   with `n_layers=3` it ends with "For 3 hidden layers of width 32, pass hidden_dim=32 and
   n_layers=3." The width is the first width of the list, or the default of `hidden_dim` for an
   empty list. For a depth of 0 the warning names the empty list.
4. For Y the list is `hidden_dim_y`, or `hidden_dim` where `hidden_dim_y` is unset. The call that
   the warning names for Y sets `hidden_dim_y` and `n_layers_y`.
5. A depth that equals the number of widths gives no warning, as before. `n_layers` counts only
   when the caller set it, as before.
6. A custom critic and a custom encoder read the two settings as they like, so the call no longer
   warns for them. An encoder that takes one width refuses a list when it is built, so the call
   gives no warning before that refusal.

**Tests.** `tests/test_network_settings.py`, `TestADepthBesideAListOfWidthsWarns`, with 21 tests.
Four of them compare the estimate of a call with the depth and without it at one seed. One builds
the networks of the call that the warning names and counts their hidden layers. Thirteen of the 21
failed before the change.

**Pages.** The entry of the warning in `reference/MESSAGES.md`. The rows of `hidden_dim`,
`hidden_dim_y`, `n_layers_y` and `hidden_dim_head` in `reference/PARAMETERS.md`. The row of the test
file in `reference/TESTING.md`.

**Numbers.** None changes.

**Done when.** The new tests pass.

**As executed.** The answer of the owner of 5 Dec 2026 reads "For the warning , would it name that
if they want 3 layers with same hidden size what to do? I think it should, done properly of course".
The author read it as the agreement to this step. The step is a commit of its own, so that it can be
taken back alone. The fast part of the suite passes with the change (2799 passed, 12 skipped). The
old warning said that `n_layers` is ignored in two calls in which another network reads it. In
`Model(hidden_dim=[32], hidden_dim_y=16, n_layers=3)` the encoder of Y has three hidden layers of
width 16. In `Model(critic_type='hybrid', hidden_dim=[32], n_layers=4)` the head has three hidden
layers, because it takes `max(1, n_layers - 1)`. The new warning names the encoders that take the
list in both calls. A grid over a depth beside a list runs every configuration, as before, and warns
for each depth that differs from the number of widths.

## The analyses

### B-11 Compute the directionality index in one place

**Why.** `run_transfer_entropy` computes the index for its log (analysis/transfer.py:207-208) and
`_difference_rows` computes it for the result (analysis/modes.py:224-228). The first returns 0.0
when a direction is NaN and the second returns NaN, so the log can contradict the result.

**Change.** Add one function `directionality_index(te_xy, te_yx)` with the rule of `modes.py`
and call it from both places. Put it in the module that both can import without a cycle.

**Tests.** Add a unit test of the function with a NaN, with two zeros and with two values.

**Done when.** `grep -rn "te_sum" neural_mi/` shows nothing.

**As executed.** The log line of `run_transfer_entropy` shows the index of the mean values of the
two directions. The result contains the index of the repeats after each is floored at zero. Both
come from the one function, and each is consistent with its own numbers.

### B-12 A ladder of transfer entropy trains one direction

**Why.** With `rigorous=True` and `bidirectional=True`, `_te_rigorous_scalar` forwards
`bidirectional` to `run_transfer_entropy` at every rung (analysis/transfer.py:229-255). Every
rung then trains the two networks of the reverse direction. `rung` combines only the forward
terms, and `produce_difference_rigorous` (analysis/modes.py:290-317) reports only the forward
ladder. The reverse networks are trained and thrown away, and the result does not say that the
reverse direction is missing. The audit read this in the code and did not run it.

**Change.**
1. First establish the fault with a test that counts the calls of `run_training_task` in such a
   call with small settings. If the reverse networks are not trained, stop and report.
2. `_te_rigorous_scalar` passes `bidirectional=False` to `run_transfer_entropy`.
3. `_prepare_transfer` (analysis/modes.py:618-622) warns once when `rigorous` and `bidirectional`
   are both set. The warning says that the correction extrapolates the direction from X to Y
   only, and that the other direction needs its own call with the two signals swapped.

**Tests.** In `tests/test_conditional_transfer_rigorous.py`, check that the count of calls equals
the count for `bidirectional=False`, that the corrected value equals the value for
`bidirectional=False`, and that the warning is given.

**Pages.** Add the warning to `reference/MESSAGES.md` and one sentence to the part of
`reference/USING.md` on transfer entropy.

**Numbers.** None. The forward ladder is unchanged.

**Done when.** The new tests pass.

**As executed.** The argument `bidirectional` of `_te_rigorous_scalar` is removed, together with its
entry in the keywords of the ladder. A keyword that the function did not take would have made
every chunk fail, because the ladder catches the error of a chunk.

### C-02 `lag` and `dimensionality` choose the device as the other modes do

**Why.** `ParameterSweep.run` passes its tasks through `with_device` (analysis/sweep.py:234).
That function chooses the device of each task and applies `dataset_device='auto'`.
`run_lag_analysis` (analysis/lag.py:117-119) and `run_dimensionality_analysis`
(analysis/dimensionality.py:307-313) call `_run_parallel` directly, so their tasks skip the
choice. The lag runner is also built with `x_data=None` and `y_data=None`, so the memory warning
(analysis/sweep.py:127-151) measures nothing in `mode='lag'`. The scripts `a1.py` and `a2.py` in
`plan/evidence/verify_scripts/` reproduce both faults.

**Change.**
1. Pass the tasks of both modes through `with_device` before `_run_parallel`, with the worker
   count that `ParameterSweep.run` uses.
2. Give the lag runner the data, so that the memory warning measures it as in `mode='sweep'`.

**Tests.** Model them on `a1.py` and `a2.py`. Patch `neural_mi.device.accelerator`, spy on
`choose_device`, and check that both modes consult it. Check that a lag call with 22 tasks and
`Training(dataset_device='auto')` gives the memory warning under the conditions in which a sweep
gives it.

**Numbers.** None on a machine without a GPU.

**Done when.** The new tests pass, together with the test files of the two modes.

### C-03 The second ladder counts gammas and warns as the first does

**Why.** The two ladders of the library treat a short ladder differently.
`_post_process_and_correct` (analysis/rigorous.py:458-581) counts the distinct gammas that have a
value. With fewer than `min_gamma_points` it warns (lines 503-506) and returns an uncorrected
result. `run_rigorous_scalar_analysis` (955-1216) counts rows (line 1125) and raises
`InsufficientDataError`. It warns only when it has enough points and finds no linear region
(line 1169). With three gammas and `min_gamma_points=5`, `mode='rigorous'` warns and a rigorous
difference quantity stays silent or raises (script `a3.py`).

**Change.**
1. First establish the present behaviour of both ladders with one test each, on a ladder of
   three gammas with `min_gamma_points=5`. If the two already agree, stop and report.
2. In `run_rigorous_scalar_analysis`, count the distinct gammas that have a value and compare the
   count with `min_gamma_points`. In that case give the warning of lines 503-506 and return the
   kind of result that the first ladder returns.
3. Put the text of the warning in one place that both ladders read.
4. Leave the rest of the two ladders apart. Merging them is Part 2.

**Tests.** In `tests/test_rigorous_diagnostics.py`, check that both ladders give the same warning
for the same short ladder.

**Pages.** Update `reference/MESSAGES.md` if the text or the place of the warning changes.

**Done when.** The new tests pass.

**As executed.** With one value of gamma both ladders return NaN with the warning. The second ladder
raises only when no chunk gave an estimate. The first version of the step raised for fewer than
two rows, and the review found that the first ladder returns NaN there.

## Results and plots

### B-10 Give `plot_embeddings` a `show` argument and `animate` a legend

**Why.** `reference/USING.md:1686` says that every plot takes `show`, but `plot_embeddings`
(visualize/plot.py:424-432) forwards it to matplotlib and crashes. In `animate`,
`_resolve_scatter_color` turns category codes into floats (visualize/animate.py:487-488), so the
check at line 317 is always true and the legend for categories is never drawn. The embeddings of
Y are reduced (171-172) and never shown.

**Change.**
1. Add `show: bool = True` to `plot_embeddings`, as in the four other plot functions.
2. Make `_resolve_scatter_color` report whether the labels are categories, and draw the legend
   for them instead of the colour bar.
3. Stop reducing the embeddings of Y.

**Tests.** Add tests in `tests/test_visualize.py` and `tests/test_animate.py`.

**Done when.** The new tests pass.

**As executed.** `animate` reads the history of X only. Its fallback to the history of Y could not
run, because the trainer appends both histories together. The fallback is removed.

### C-04 A result of a named quantity is titled with its name

**Why.** `mi_rate`, `instantaneous_exchange`, `directed_information_rate` and `offset_quantity`
run `mode='conditional'`. Their result records the quantity in `result.params['quantity']`
(quantities.py:205, 212). `Results._draw_components` (results.py:208-218) titles the figure with
the mode, and `Results.summary` (679-731) names only the mode. A `mi_rate` result is therefore
presented as a conditional MI.

**Change.**
1. `_draw_components` puts the recorded quantity in its title when one is recorded.
2. `summary` adds a line that names the quantity.
3. The labels of the bars stay as they are.

**Tests.** In `tests/test_results.py`, check the title and the summary of a `mi_rate` result, and
check that a `mode='conditional'` result is unchanged.

**Done when.** The new tests pass.

**As executed.** The title names the function only when its name differs from the label of the mode,
so `interaction_information` is not named twice. `summary()` prints a line `quantity`.

### B-15 `plot()` draws a bar for an estimate without a training history

**Why.** `Results.plot()` on an estimate with `estimator='ksg'` raises "This result holds no
training history to draw" (results.py:106-148). KSG trains no network, so the result has a value
and no curve. The owner decided that the plot is a bar.

**Change.** When no repeat has a training history, draw one bar with the estimate and its spread
over the repeats, with the helper `_bars` (results.py:195-207). Keep the error for a result that
has neither a history nor a value.

**Tests.** In `tests/test_results.py` or `tests/test_ksg.py`, check that `plot(show=False)` on a
KSG estimate returns a figure with one bar. Add the same check to `tests/test_flow.py`.

**Pages.** Update the entry of the error in `reference/MESSAGES.md` if its text changes.

**Done when.** The new tests pass.

## Dead code in the data layer

Each step of the two sections on dead code first proves again that nothing in `neural_mi/` reaches the code.
It then removes the code together with its tests and its mentions in the pages. If a search
finds a caller, the step stops and reports.

### X-01 Delete the corruption methods of the datasets and their copy of the data

**Why.** `apply_noise`, `apply_precision`, their `*_by_name` forms and `reset` exist on every
dataset and container (data/handler.py:265, 272, 475, 478, data/views.py:223, 227,
data/static.py:157-163, and data/temporal.py:574-591, 817-834, 964-978, 1235). Nothing in the
package calls them, because `mode='precision'` calls `corrupt()` on tensors. Each temporal dataset
also keeps a full copy of its data for them (`data_master`, temporal.py:499, 796, 944, 1096), and
the trainer has to clear it (training/trainer.py:882-883).

**Change.** Delete the methods, the `data_master` copies and the two lines in the trainer.

**Tests.** Delete the tests of these methods (25 mentions in two test files).

**Pages.** Remove their mentions from `reference/`.

**Done when.** `grep -rn "apply_noise\|apply_precision\|data_master" neural_mi/` shows nothing.

**As executed.** Fifteen tests went with the methods. The function `corrupt()` and its tests in
`tests/test_precision.py` stay.

### X-02 Replace `SubsetView` by a tensor of indices

**Why.** The trainer builds `SubsetView(indices=...)` (training/trainer.py:549, 576, 613, 642)
and reads only `.indices`. The mode that selects by time, the registry of views and
`_on_dataset_updated` cannot be reached, and `AlignedStreams._notify_subset_views`
(data/handler.py:381-386) is their only reader.

**Change.**
1. Keep each partition as a sorted `LongTensor` in the trainer.
2. Delete `data/views.py`, its export in `data/__init__.py` and `_notify_subset_views`.

**Tests.** Delete `tests/test_views.py` and the other tests of the class (15 mentions in two
files). Remove the file from `reference/TESTING.md`.

**Pages.** Remove the entry at `reference/MESSAGES.md:992` and the mentions in
`reference/INTERNALS.md:53-57` and `:331`.

**Numbers.** None. Check with `tests/test_flow.py` and `tests/test_reproducibility.py` that no
estimate changes.

**Done when.** `grep -rn SubsetView neural_mi/ reference/` shows nothing.

**As executed.** The trainer builds the tensor in a helper, `_sorted_indices`. Seven tests of the
class went. Two tests of the helper check that the tensor is sorted, of type `torch.long` and on
the CPU.

### X-03 Delete the `device` argument of the datasets

**Why.** Every dataset constructor takes a `device` that it keeps only for reference. For this
argument `data/static.py:6` and `data/temporal.py:6` import `utils.get_device`, and `utils`
imports every model class, so the data layer depends on the models.

**Change.** Delete the argument and the two imports. Keep `data_device`.

**Done when.** `grep -n "get_device" neural_mi/data/` shows nothing.

**As executed.** Not done. The premise was wrong: with `data_device='auto'` a dataset stores its
data on `device`, and three tests in `tests/test_data_processors.py` check this. The argument and
the two imports stay. The seven docstrings that called the argument unused are corrected. The
dependency of the data layer on the models through `utils.get_device` is left to Part 2.

## Dead code in the other layers

### X-04 Delete the arguments that nothing passes or reads

**Why.** These arguments have no effect, and each one suggests a behaviour that does not exist.

**Change.** Delete each of these.
1. `windows_in_task` of `ParameterSweep.run` and `_prepare_tasks`. Both branches are identical
   (analysis/sweep.py:214-221). Remove it from the callers at `pairwise.py:74` and
   `dimensionality.py:307`. Keep the field `Mode.windows_in_task`, because `run.py:1379` reads it.
2. `**kwargs` of `ParameterSweep.__init__`, `run` and `_prepare_tasks`, and of `run_lag_analysis`
   (analysis/lag.py:24).
3. `std_cols` in `modes._produced`, at `run.py:1492` and in `assemble.build_results`. No producer
   sets it.
4. The `mode` argument of `permutation.row_values` and of `modes.produce_single_network`, the
   `ctx` argument of `permutation._window_rows`, and the `n_workers` argument of
   `run_precision_analysis`.
5. The line `info.pop('raw_results', None)` at `modes.py:439` and the docstring line in
   `precision.py` that documents the key.
6. The `pack` argument of `BundleShifter`, the `window_manager` argument of the four temporal
   datasets, and the pass-through `StreamBundle.__init__` (data/handler.py:489).

**Done when.** `grep -rn "windows_in_task" neural_mi/analysis/sweep.py` shows nothing.

**As executed.** Items 1 to 5 are done. Of item 6, the `pack` argument and the pass-through
`__init__` are deleted. The `window_manager` argument stays, because 14 tests build a dataset on
a given grid with it. The review of this step found that `create_single_dataset` passed a time
vector in the position of this argument (step B-20). Two arguments that the step left without a
caller are deleted as well: `extra_processor_params` of `merge_grid_values` and `n_workers` of
`produce_precision`.

### X-05 Delete the functions and tables that nothing calls

**Why.** Each of these has no caller in the package.

**Change.** Delete each of these.
1. `assemble.expand` (analysis/assemble.py:154).
2. `Estimator.to_base_params` (config.py:213) and its test at `tests/test_config.py:61`.
   `run.py:859-863` builds the same two keys by hand. (Not done, see below.)
3. `ESTIMATOR_DEFAULTS` (estimators/__init__.py:30).
4. `utils._names` (utils.py:644), in favour of `utils._accepts_kwarg` (utils.py:468). (Wrong and
   not done, see below.)
5. The loop over a per-side bias at `utils.py:839-850`, where both values are always equal. (Done
   as a merge of the two names, see below.)

The TUBA and NWJ bounds of `estimators/bounds.py` stay, by the owner's decision.

**Done when.** `grep -rn "ESTIMATOR_DEFAULTS\|def expand" neural_mi/` shows nothing.

**As executed.** Items 1, 3 and 5 are done. Item 2 is not done. The guard
`tests/test_settings_are_read.py` calls every `to_*` method of a config to learn the key that each
field becomes, so it reads the method of `Estimator`. Item 4 was wrong and is not done. `_names`
asks whether a class names a parameter itself, `_accepts_kwarg` also accepts `**kwargs`, and both
have callers. Item 5 became the merge of the two names `bias_x` and `bias_y`. The two were always
equal. Both loops stay, because each gives a warning about `bias=False`.

### X-06 Delete the second way to save a network and the loader of its format

**Why.** `Trainer.train(save_best_model_path=...)` writes a bare state dict
(training/trainer.py:935-936). Its only caller passes `None` (analysis/task.py:433) and saves the
bundled format through `save_network`. The loader keeps a branch for the bare format
(embeddings_io.py:223-239, with `_REQUIRED_BUILD_KEYS`), and only a simulated file tests it
(tests/test_embedding_extraction.py:176-178). No release has written that format.

**Change.** Delete the argument of `train`, the branch of the loader and the test.

**Done when.** `grep -n "save_best_model_path" neural_mi/training/trainer.py` shows nothing.

**As executed.** The loader refuses a file that is not in the bundled format with a `ValueError`
that names the format. One test of the old branch went, and one test of the refusal came.

### X-07 Delete the unreachable branches in the models

**Why.** These branches cannot run.

**Change.**
1. In `models/critics.py`, delete the check `isinstance(kl, float)` at line 231 and the fallback
   for the concat critic at 290-292. Correct the docstring at 274-275, since neither method wraps
   `no_grad`. Keep one copy of the comment block that is pasted at 303-306, 352-355 and 428-431.
2. In `models/embeddings.py`, delete the fallback for an older torchvision at 1066-1077. It
   catches `AttributeError`, but `get_model` raises `ValueError`, and `pyproject.toml` asks for
   torchvision 0.19 or later.

**Done when.** The tests of the models pass and the two blocks are gone.

**As executed.** Item 2 could not be run in the container, where torchvision is missing. It was run
afterwards with a copy of torchvision 0.29.2 beside the environment. `get_model` raises
`ValueError` for an unknown name, and the eight tests of the backbone pass.

### X-10 Correct the comments that name things that are gone

**Why.** These lines describe code that no longer exists, and a reader follows them to nothing.

**Change.** Correct or delete each of these.
1. The docstring of `data/__init__.py`, with its `ContinuousDataset` and `SpikeDataset`.
2. The orphan comment at `data/handler.py:540-541` and the log text "Created PairedDataset" at
   line 556.
3. `analysis/pairwise.py:109`, with its `_dispatch_splits`.
4. `utils.py:72` (`workflow.py`), `utils.py:138` and `utils.py:146` (a `step_size` of `block_mi`).
5. The mentions of `VarMLP` and `base_params` in the docstring of `VariationalWrapper`, at
   `models/decoders.py:9` and at `training/trainer.py:464`.
6. The `**kwargs` in the docstring of `build_decoder`, and the claim in the docstring of
   `build_optimizer_and_scheduler` that `precision.py` uses it.
7. The module docstring of `config.py`. It lists only some of the configs.
8. The sentence at `reference/INTERNALS.md:191` that says permutation trials use
   `dispatch_tasks`, and the one at `reference/INTERNALS.md:50` that says `data/` contains the
   preprocessing.

**Done when.** `grep -rn "VarMLP\|_dispatch_splits\|ContinuousDataset" neural_mi/` shows nothing.

**As executed.** Two texts that a user can see changed with the comments. The log line of
`AlignedStaticStreams` names its own class, and the error of `validate_stride` advises `block_mi`
with a `step_size` in the `x_params` of its processing.

## Five behaviours that were established

The audits read five behaviours in the code that nobody had run. One sitting ran them without
changing the package. Its scripts are in `plan/part1/established/`. A behaviour that turned out
to be a fault became a step above when it has a clear fix in one place.

| Question | What was established | Outcome |
|---|---|---|
| Q-01 | Each form of the spike processor ignores the settings of the other form without a message. The binned form also ignores `n_seconds`. | Steps B-16 and B-17. |
| Q-02 | An encoder with batch normalisation gives the same value in one piece and in chunks of 512 rows when it is evaluated, because the trainer evaluates in evaluation mode. The largest difference was 0.0. | No fault. |
| Q-03 | A continuous stream warns about an irregular clock and about gaps. A categorical stream with the same clock gives no warning. The warning of the continuous stream also looks only at the first interval. | A fault in two parts. `full_trajectory` placed a label by its order in the window (step B-21). The missing messages are left to Part 2, where the clock check is written once for both kinds of stream. |
| Q-04 | The count of windows that is predicted before they are built ignores `drop_empty_windows`. A call that shifts its windows then misses the small-sample warning. | Step B-18. |
| Q-05 | `TransformerDecoder` rounds `hidden_dim` down without a message. The encoder raises in the same case. | Step B-19. |
