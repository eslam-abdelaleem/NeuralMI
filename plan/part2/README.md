# Part 2: plan to consolidate NeuralMI before its first release

**State on 4 Dec 2026.** Part 1 (`plan/part1/`) is executed and pushed, and the library is correct
as it is. This plan is the next stage. The owner and the author discuss it point by point before
any step is executed, and the execution happens in a session of its own.

On 3 Dec 2026 every remaining step was compared with the code as it is after Part 1 (commit
`b712070`). Of 81 steps, 65 stand as written, and 44 of those needed new line numbers. Ten steps
are partly done by Part 1, and six needed a correction of a detail. No step is obsolete. A step
that changed carries a paragraph **After Part 1**. The steps A-02 and A-03 were left out of the
comparison, because their form was open.

On 4 Dec 2026 the steps of phase A were rewritten for the form that the owner decided, and a
phase N was added for the names. The plan then has 95 open steps: the 81 of the comparison, A-02
and A-03, four new steps of phase A (A-11 to A-14) and the eight steps of phase N.

On the same day one independent reader compared the rewritten steps with the decisions, with the
record of the names and with the code. Its 14 findings were checked against the files, and the
steps were corrected. Six corrections change what a session does. A-11 runs after phase N,
because it is written with the names after the renaming. A step edits the source of a tutorial
cell and does not run the notebook (rule 7). `tests/test_call_forms.py` grows step by step.
`run.py` becomes `engine.py` alone (E-14). N-02 renames 101 settings, because A-12 gives 17
their names. The options that A-10 and E-08 add have suggested names.

Four things in this folder are known to change.

1. The steps B-01 to B-13, X-01 to X-07 and X-10 moved to `plan/part1/fixes.md` and are closed.
   X-03 changed no code, because the datasets read the `device` argument. Part 1 also fixed the
   five behaviours that this plan had left to the consolidation (B-14 and C-01 to C-04). It added
   the steps B-16 to B-21 and C-05.
2. The form of the public API in phase A was rejected. The owner decided the new form on 3 Dec
   2026 in three answers, with the rule for how a setting is passed (see "The public API at the
   end" below). The owner accepted the rules of a name on 4 Dec 2026, and then the
   last open names, four moves between groups, a new group `nmi.Evaluation` beside
   `nmi.Training`, and the names of `nmi.dimensionality` (`names.md`). A fourth blind reading
   read every name. The names are decided. Six smaller changes come with them, and the owner
   answered them on the same day. The last answer decided that an encoder is chosen, loaded and
   frozen by three settings (step A-11), and that the module with the transform classes is
   `nmi.transforms` (`names.md`). The steps of phase A describe this form since 4 Dec 2026, and the new phase N contains the work on the names
   (`5_api_pages_release.md`). `call_forms.py` tests the form with the names after the renaming.
3. Phase S (the safety net) is still needed. The flow test of Part 1 (`tests/test_flow.py`)
   compares the two routes of a call with each other and stores no numbers.
4. The owner decided on 3 Dec 2026 that the library creates no samples by default (see "A
   window contains recorded samples only" below). How a stream is read between its samples and
   what a user can ask for are open: the owner asked for a comparison on 4 Dec 2026, the
   comparison is done and checked by an independent reader, and the suggestion that follows from
   it waits for an answer. Phase W is rewritten after that answer.

## The points to discuss before the execution

The owner and the author go through these points one at a time. A point that is settled moves to
"Decisions" below, and the steps that it changes are rewritten.

| # | Point | State on 4 Dec 2026 |
|---|---|---|
| 1 | The form of a call (A-02, A-03, A-12, A-13, E-09) | The owner decided the form on 3 Dec 2026 in two answers. Each quantity is a function of its own with the arguments that it allows. `run` and `mode` go, `lag` and `pairwise` are arguments, `dimensionality` and `precision` are functions, the names stay full, and a wrong argument stops with a message that names the right function. The owner agreed on 3 Dec 2026 to the rule for how a setting is passed: a group is always an object, a step is `True` or an object, and every other argument is a plain value. One signal with `pairwise` is the one exception to two signals, and `bidirectional` stays as `both_directions`. `call_forms.py` tests the rule. Repeats are a setting of the run, `n_repeats` (decided on 4 Dec 2026). Since 4 Dec 2026 every function takes eight groups, with `evaluation=nmi.Evaluation(...)` beside `training`. The steps of phase A describe this form since 4 Dec 2026. Open details: where `equalize_n` goes, ordered pairs for a directed quantity under `pairwise`, whether the tuning numbers of `dimensionality` are arguments of the function or a group of their own (their names are decided), and the default of the permutation test |
| 2 | The details of the rule that a window contains recorded samples only: what a user can ask for on purpose, and what becomes of the coverage settings | The rule is decided and its details are open (see the next section). In the ninth answer the owner asked for a comparison of the reading of today with the suggested one, and for interpolation as an option. The comparison is done (`established/reading_rules_exact.py`, `established/reading_rules_library.py`). By accuracy alone neither reading is closer everywhere. The suggestion after it keeps recorded samples as the default and has two settings, `interpolation_method` and `gap_factor`. It waits for the owner. Phase W is rewritten after this point |
| 3 | The table of what can be combined with what (E-08) | open |
| 4 | `Results.best`: the ranking by held-out MI, a column for the gap, and no rule of its own for configurations that the held-out rows cannot tell apart (A-07) | assumed by the plan and not confirmed yet |
| 5 | The Gaussian estimator on the same rows as the trained estimators (A-10) | assumed by the plan and not confirmed yet |
| 6 | The renames of `run.py` to `engine.py` and of `logger.py` to `messages.py` (L-10, E-14) | assumed by the plan and not confirmed yet. With the decided form no public function is called `run`, so the plan no longer adds a module `api.py`. The sixteen public functions are in `quantities.py`, and the owner may want another name for that file |
| 7 | The optional steps: seaborn (X-11), the generators (A-09), and the names `random_flip_h` and `random_flip_v` (W-10) | open |
| 8 | The choices of the release (phase P) | open |
| 9 | The order and the size of the execution | open |
| 10 | Named roles for transfer entropy, `source=` and `target=` (found by the panel) | open |
| 11 | One argument for an analysis and its settings, in place of `mode='lag'` with `lag=nmi.Lag(...)` (found by the panel) | settled inside point 1 on 3 Dec 2026. `mode` goes, and `lag=` and `pairwise=` are arguments |
| 12 | The three functions for plain MI once `run` is `mi`: `mi`, `instantaneous_mi` and `block_mi` | open |
| 13 | Whether each setting reads in plain language: the arguments of the functions and the fields of `Model`, `Training`, `Processing` and the other groups, 195 names | The owner read the first audit on 3 Dec 2026, accepted every suggestion that the answer did not mention, and raised five points: `use_` for every switch, more general rules at the start or the end of a name, `split_method`, the names that stayed unclear, and the functions, the groups, the values and the keys of a result. `names.md` contains the answers of the author: eleven rules that `names_grammar.py` tests on all 195 settings, 118 new names, four blind readings (131 names of today read right by both readers, 182 after, and none read wrong by both), and an audit of the functions, the values and the keys. On 4 Dec 2026 the owner accepted the rules, `split_method` with one name for a setting everywhere, `estimate` as the word for the value in a result, `coding_precision`, `DifferenceWarning` and `n_repeats`. In a fifth answer on the same day the owner accepted `custom_quantity`, four moves between groups and the names of `nmi.dimensionality`. The last blind reading is done. The names are decided. Six smaller changes come with them, and the owner answered them in a sixth, a seventh and an eighth answer. The last two questions are decided. A network of torchvision is a value of `encoder`, as in `encoder='resnet18'`, with the switches `use_pretrained_weights` and `freeze_encoder`. The module with the transform classes is `nmi.transforms`. The classes of `nmi.models` that end in `Embedding` end in `Encoder` (ninth answer). The work on the names is phase N |
| 14 | The layout of `nmi.Training`: 44 settings of four kinds, and two blind readers looked in another group for 13 of them. One option is a new group for how the estimate is read from the training curve and checked (found by the audit of the names) | decided on 4 Dec 2026: two groups. `nmi.Training` keeps the 18 settings of the optimisation. The new group `nmi.Evaluation` contains the 23 settings that say how the estimate is read from a training run and checked. In the fourth reading both readers placed in `evaluation` all 18 of its settings that are no warning threshold (`names.md`, "Where a reader looks for a setting") |

## A window contains recorded samples only

**The decision.** The library does not create samples by default. It may lose samples, and it
then says so. The user can ask for another treatment on purpose (owner, 3 Dec 2026).

**The state on 4 Dec 2026.** In the ninth answer the owner asked for a comparison of the reading
of today with the reading that this section suggested, because the reading of today has some
validity. The owner also asked for interpolation as an option of the user, and was open to a
suggestion of what a hole is. The comparison is done. An independent reader confirmed its
formulas and found that its first version tested too few cases, to the advantage of the suggested
reading. The missing cases are added. The result and the suggestion that follows from it are
below. The owner has not answered the suggestion yet, so phase W waits.

**What the library does today.** On the grid in time it creates values in four places, all for
a continuous stream.

1. Between two samples. A window that starts between two samples is read by linear
   interpolation, so each value is a weighted mean of two neighbours.
2. Across a hole in the recording. A window is kept when 20 % of it was recorded
   (`min_coverage_fraction`), and the rest is interpolated across the hole. A quantity over time
   keeps every row, so a hole of any length becomes rows on a straight line
   (`plan/part2/established/time_quantity_reads_across_hole.py`).
3. Outside the recorded range, where the values are zeros. In two of eight recordings without a
   hole the last sample of a quantity over time is replaced by a zero, because rounding puts the
   last row just after the last time stamp (the same script).
4. On the grid of a quantity over time, for a stream that is slower than the grid. A 30 Hz
   stream on a 100 Hz grid gets 20000 rows from 6000 samples. 2000 of the rows are a recorded
   sample, and no message says so (`plan/part2/established/reading_rules_library.py`, part 2 b).

The first case acts whenever the grid does not sit on the samples. Two examples are two streams
whose step is not a whole number of samples of each, and a spike stream with a continuous stream,
whose grid starts at the first spike.

The first case also acts while a network trains, in every call on the grid in time that keeps
the default `shift_windows=True`. Each epoch moves the rows by one offset drawn inside one step,
and the moved rows start between two samples. This happens also when the grid itself sits on the
samples. In a pair of 100 Hz streams whose starts differ, no value of the moved rows was a
recorded value in any of 200 draws, and white noise kept 69 % of its variance on average
(`plan/part2/established/shift_reads_between_samples.py`). The estimate is read from the unmoved
rows, so the network trains on smoother rows than the rows that it is evaluated on. A plan that
is cut by sample number moves by whole samples and keeps its recorded values.

**The comparison of 4 Dec 2026.** Two scripts in `plan/part2/established/` compare two readings
of a continuous stream. "The line" is the reading of today, where each value lies on the straight
line between the two samples around its time. "The samples" is a window of recorded samples that
follow each other, started at the sample nearest to the start of the window.
`reading_rules_exact.py` uses a model where the information between two windows has a formula,
so no estimator and no training enters a number. `reading_rules_library.py` checks that the line
of that model is the reading of the library. It also measures the cases with missing samples on
the library, with KSG and with a trained network.

Each reading changes one thing. A value on the line is a weighted mean of two samples, so it has
less noise than a sample. A value of the samples was recorded up to half a sample period away
from the time that the window asks for.

| Case | The line (today) | The samples |
|---|---|---|
| **The two agree** | | |
| The streams share one clock, and the windows start on its samples | the recorded samples | the recorded samples |
| Two clocks, 15 values or more in a window | at most 1.6 points away from the samples, and 3.6 when both streams are off the grid | at most 1.6 points away from the line |
| Windows of 5 values, 5 % of the samples of X missing one at a time (KSG gives 0.81 bits on the complete recording) | 0.80 bits | 0.81 bits from 78 % of the windows |
| Storage of white noise and of an AR(1) process, 5 % of the samples missing one at a time (the truth is 0, and 0.34 bits on the complete recording) | 0.016 and 0.366 bits | -0.005 and 0.326 bits |
| Two independent streams that lost the same samples (the truth is 0, trained network) | 0.000 to 0.002 bits | 0.000 to 0.007 bits |
| **The samples are closer** | | |
| Two clocks, rows of one value, a signal that moves little between two samples | 5 to 25 % too high, and 59 % when both streams are off the grid | within 1 %, and within 2 % when both streams are off the grid |
| One clock, windows that start between its samples, rows of one value | 2 to 61 % too high | exact |
| Regular samples whose time stamps are off by up to 0.2 periods, rows of one value | up to 11 % away | exact |
| Storage of white noise, two clocks half a sample apart, history of 1 to 10 rows (the truth is 0) | 0.21 to 0.44 bits | 0 |
| Storage of a signal, two clocks | 1.2 to 4 times the value of a recording on the grid | the value of a recording on the grid |
| Storage of white noise, 10 % of the recording missing in ten holes (the truth is 0) | 0.65 bits with KSG, 0.055 with a trained network | -0.007 bits with KSG, 0.000 with a trained network |
| Storage of an AR(1) process, the same holes (0.34 bits on the complete recording) | 0.96 bits | 0.34 bits |
| Transfer entropy from X to Y, 5 % of the samples of both streams missing one at a time (0.34 bits on the complete recording) | 0.29 bits | 0.34 bits |
| **The line is closer** | | |
| Two clocks, rows of one value, a smooth signal that moves between two samples, little noise | 3 % too high | 15 % too low, and 34 % at the worst phase |
| Two clocks, rows of one value, a rough signal that changes over two sample periods | 6 to 53 % too low | 24 to 58 % too low |
| Windows of 50 values, 5 % of the samples of X missing one at a time (the exact value is 5.38 bits, trained network) | 5.05 bits from 6000 windows | 3.76 bits from the 455 complete windows |
| The same with 1 % missing | 5.20 bits from 6000 windows | 4.87 bits from the 3588 complete windows |

Six statements summarise the table.

1. Most calls see no difference. Streams that share a clock get the same windows from both
   readings when the windows start on samples. With 15 values or more in a window the two
   readings differ by at most 3.6 points.
2. For rows of one value on two clocks neither reading is closer everywhere. The line is closer
   in 13 of the 24 combinations of the model, and the samples in 11. The line is too high when
   the signal moves little between two samples, because it averages the noise of two samples.
   The samples are too low when a clean signal moves between two samples, because a value is up
   to half a period old.
3. The samples read no combination above the value of a recording on the grid, as long as the two
   streams see the signal at the same time. The line reads up to 41 % above it, and up to 104 %
   when both streams are off the grid. With a delay between the streams that is shorter than a
   sample period, both readings lie above or below that value, and the phase decides.
4. In time order the line is wrong in kind. Two neighbouring rows share a sample, so the past
   predicts the present, also for white noise.
5. In a window a line across missing samples does little harm. A window with one filled value
   keeps 93 to 100 % of its information. No test found information that the line created, also
   where two independent streams lost the same samples. Dropping the windows costs more when the
   windows are long. 5 % of the samples missing one at a time leave 77 % of the windows of 5
   values, 46 % of the windows of 15 and 8 % of the windows of 50, and the estimate from the
   windows that are left falls. A long hole on a line loses more than a single value: 21 to 36 %
   of the information is left when 40 of 50 values are missing.
6. In time order a long hole on a line raises storage far above the truth. Single missing samples
   change storage little and lower the transfer entropy by up to 16 %. With the rows of a missing
   sample dropped, every estimate is within 0.012 bits of the complete recording.

The simulation of Part 1 (`plan/part1/established/two_rates_reading.py`) found 0.44 bits with
the line against 0.35 bits with the samples, for one value of a 3 Hz stream and four samples of a
10 Hz stream, with KSG. It is a case of statement 2 with noise.

The comparison has three limits. The model is Gaussian with one shared signal. Every test lets
samples go missing by chance, so no test covers a recorder that loses samples at particular
values of the signal. The windows that are left are then no fair sample, with either treatment.
The tests with two independent streams used the default network, and a shape that two windows
share is information in principle.

By accuracy alone the default is a close call. The line is wrong in kind in time order. The
samples lose most windows when the windows are long and single samples are missing. The decision
of 3 Dec 2026 settles the default of the suggestion: the library creates no value unless the user
asks for it.

**The suggestion of the author after the comparison.** The owner has not answered it yet.

1. *The terms.* The period of a stream is the median interval of its time stamps, or
   `1 / sample_rate` when the user gives the rate. A pause is the time between two samples that
   follow each other. A hole is a pause longer than `gap_factor` periods. A stretch is a run of
   samples without a hole.
2. *Two settings of a continuous stream.* `interpolation_method` says how a value is read. `None`
   is the default and reads recorded samples only. `'linear'` is the line of today. A function
   `f(timestamps, values, target_times)` is a kind of the user's own, for example a spline.
   `gap_factor` says how long a pause may be before it is a hole, in sample periods. Its default
   is 1.5. One missing sample makes a pause of two periods. A clock whose stamps are off by up to
   a quarter of a period makes pauses of at most 1.5 periods. The setting exists today as
   `gap_multiple` with the default 3.0, where it only feeds a warning.
3. *No reading crosses a hole.* With the default reading a window of n values is n samples of one
   stretch that follow each other. The first one is the sample nearest to the start of the
   window, and the earlier one at a tie. The window is dropped when the stretch ends before the
   window is full. It is also dropped when its start lies in a hole or outside the recording,
   more than half a period away from the nearest sample. With an interpolation each value is read
   at the exact time of its slot, between two samples of one stretch. A window is dropped when
   one of its slots lies in a hole, before the first sample or after the last one. The library
   calls the function of a user once for each stretch.
4. *What a larger `gap_factor` does.* `'linear'` with `gap_factor=2.5` fills a single missing
   sample with the mean of its two neighbours. Without an interpolation `gap_factor=2.5` lets a
   window continue across a single missing sample, so its later values are one slot early. The
   call says so. A window with one such slip keeps 93 to 101 % of the information of a complete
   window (`reading_rules_exact.py`, part 3 a, `slip`). A user whose clock is irregular raises
   `gap_factor`. A user whose samples are regular and whose stamps are wrong passes `sample_rate`
   and no time stamps.
5. *One message for a call.* The call counts the dropped windows once, where the rows are
   planned. The message names the share of the windows that were dropped, the longest pause and
   the setting that fills it. With an interpolation the message counts the values that are no
   recorded sample. Today the message about kept windows is raised where each dataset is built,
   and a set in `data/handler.py` suppresses its repeats inside one process (W-07, **After Part
   1**). The warning about a low share of kept windows stays, and a result keeps reporting that
   share.
6. *The settings that go.* A window of a continuous stream is complete or it is dropped, and no
   value is a zero outside the recording. Three settings of today then have nothing left to set:
   `min_coverage_fraction` of a continuous stream, `padded_share` and `bridged_share`. In the
   record of the names the last two are `warn_padded_fraction_above` and
   `warn_bridged_fraction_above`, and `gap_multiple` is `gap_factor`. The record then has 196
   settings, because two go and `interpolation_method` is new. One difference to today stays.
   Today a window is kept when 20 % of it was recorded, whatever the number of its holes, and
   `gap_factor` bounds each pause on its own.
7. *The quantities over time.* A quantity that is defined by time offsets keeps every row of its
   grid today, because a dropped row would change what an offset means (`grid_rows`,
   analysis/offsets.py). Under the suggestion the grid keeps its spacing. With the default
   reading a row gets the sample of each stream that is nearest to its time. Every sample is used
   once, and a row without a sample of its own is marked as missing. A row of the quantity, with
   its history and its future, is dropped when it touches a missing row. A stream that is slower
   than the grid has a sample for a part of the rows only. The call stops when no row of the
   quantity is left. Its message names the two fixes: the step of the slower stream, or an
   interpolation. With an interpolation the rows are read at their times inside a stretch, and
   the message counts the rows that are no recorded sample. This is new work for phase W.
8. *A stream half a period off the grid.* The nearest sample of a row must stay the same from row
   to row when a stream lies half a period off the grid and its stamps have jitter. The step that
   implements the default reading keeps the alignment of the row before. It changes the alignment
   only when a sample lies more than three quarters of a period from its row.
9. *A step that does not fit.* When the step is not a whole number of samples of a stream, the
   windows of that stream start up to half a sample period away from the grid under the default
   reading. The call runs and says so once, in a line of the log, with the largest distance and
   with the steps that fit every stream. The author would add no setting that moves the step, so
   the library changes no setting of the user.
10. *The grid sits on samples.* The grid starts on a sample of a regularly sampled stream
    wherever one exists, for example in a plan of a spike stream and a continuous stream.
11. *A categorical stream.* Its window is built from the recorded labels that fall inside it, and
    a slot without a label stays empty. Nothing is interpolated, so its `min_coverage_fraction`
    keeps a meaning and stays.
12. *The shift of the rows at each epoch.* The shift moves the start of every window by one
    offset inside one step. Each stream then reads the moved window by its own reading. With the
    default reading a stream takes the samples that start nearest to the moved start, so it
    moves by whole samples of its own, as it does today in a plan that is cut by sample number.
    With an interpolation it moves between samples, as it does today. The owner has not heard yet
    that a default call on the grid in time trains on interpolated rows today.

The default of the suggestion has two costs, and a message names the remedy for each.

- Long windows with single missing samples, for example an imaging recording with lost frames.
  Most windows are dropped until the user asks for `'linear'` with `gap_factor=2.5`. In the test
  with 5 % missing the estimate fell from 5.05 to 3.76 bits.
- Rows of one value of a clean signal on two clocks. In the model the estimate is 15 to 21 % too
  low on average until the user asks for `'linear'`.

The alternative keeps the reading of today as the default and adds a message that counts the
created values. It contradicts the decision of 3 Dec 2026. The quantities over time would then
need a default of their own, because the line is wrong in kind there.

Three calls show the two settings in the form of the group that the owner accepted. The form of
`nmi.Processing` is the next part of this section. It changes where the settings are written.

```python
# The default: recorded samples only. A window with a missing sample is dropped and counted.
nmi.mi(lfp, speed, processing=nmi.Processing(
    processor_x='continuous', timestamps_x=t_lfp, processor_params_x={'window_size': 0.5},
    processor_y='continuous', timestamps_y=t_speed, processor_params_y={'window_size': 0.5}))

# Interpolation on purpose: the line of today, also across a single missing frame.
nmi.mi(lfp, speed, processing=nmi.Processing(
    processor_x='continuous', timestamps_x=t_lfp, processor_params_x={'window_size': 0.5},
    processor_y='continuous', timestamps_y=t_speed,
    processor_params_y={'window_size': 0.5, 'interpolation_method': 'linear', 'gap_factor': 2.5}))

# A kind of the user's own.
def spline(timestamps, values, target_times):
    return scipy.interpolate.CubicSpline(timestamps, values)(target_times)

nmi.mi(lfp, speed, processing=nmi.Processing(
    processor_x='continuous', timestamps_x=t_lfp, processor_params_x={'window_size': 0.5},
    processor_y='continuous', timestamps_y=t_speed,
    processor_params_y={'window_size': 0.5, 'interpolation_method': spline}))
```

**The shape of `nmi.Processing`, a draft of the author.** The owner has not seen it. It belongs to
this point, because the rule above removes settings of a stream and phase W rewrites how a
stream is resolved (W-07).

Today a stream is described by three fields of the group: its kind (`x`), a dict of its settings
(`x_params`) and its clock (`x_time`). After the renaming they are `processor_x`,
`processor_params_x` and `timestamps_x`. `window_size` and `step_size` are keys of the dict,
although every stream of a call is put on one grid with one window and one step (`one_grid`,
data/handler.py:715-750). Four observations speak against this shape.

1. The window is written once for each stream. The tests, the tutorials and the pages build 128
   `Processing` objects, and a parser reads the stream settings of 111. In 74 of them two or
   more streams name `window_size`, 73 times with the same value. The one object with two values
   is the test that such a call is refused. The settings of Y or W are a copy of the settings of
   X in 76 of 86 cases (`plan/part2/established/processing_shape.py`).
2. A dict of settings is the form that the rule of four kinds removed everywhere else. A wrong
   key of the dict is found late.
3. For a quantity over time the dict has one legal form. `window_size` must be one time step,
   the `bin_size` of a spike stream or one sample, `step_size` must stay unset, and a spike
   stream needs `drop_empty_windows=False` (`reference/USING.md`, "Calling them"). The call
   refuses or warns otherwise. A setting with one legal value is no choice of the user.
4. The fields end in `_x`, `_y` and `_w`, and the functions name their signals `x`, `y`, `given`
   and, if point 10 is accepted, `source` and `target`. `custom_quantity` takes any number of
   named streams, and the group has fields for three. With `processing=` the function of today
   stops unless its streams are named `x`, `y` and `w` (quantities.py, `_series`).

The engine already describes a stream as one record with its data, its clock, its kind and its
settings (`Stream`, data/plan.py:73-83). Three shapes are candidates.

- *As today.* The group keeps the kind, the dict and the clock of each stream, with the names
  that the owner accepted.
- *In the group.* `window_size` and `step_size` are written once, and each stream is an object
  inside the group.

  ```python
  nmi.mi(spike_times, speed,
         processing=nmi.Processing(window_size=0.5,
                                   x=nmi.Spikes(bin_size=0.01),
                                   y=nmi.Continuous(timestamps=t)))
  ```
- *With the data.* The description travels with the signal.

  ```python
  nmi.mi(nmi.Spikes(spike_times, bin_size=0.01),
         nmi.Continuous(speed, timestamps=t),
         window_size=0.5)
  ```
  `window_size` and `step_size` are arguments of the functions that cut windows, beside
  `history_window` and `stride` of the functions over time. The group `processing` goes, and no
  field ends in a side. This shape is the record of the engine in public form. It works for any
  number of streams. `block_mi(x, y, window_size)` is then `mi(x, y, window_size=...)`, and
  point 12 gets smaller.

The author would take the third shape. It changes eleven names that the owner accepted on 4 Dec
2026: the nine fields of `Processing` for the kind, the settings and the clock, and the two
channel names that moved into the group. The names of the three classes are open.

## What Part 1 left to this plan

Part 1 handed over six things (`plan/part1/README.md`). Each one has a home here.

| Left by Part 1 | Its home in this plan |
|---|---|
| The copies that Part 1 made agree: the engines of the modes, the two ladders and the two builders of windows | E-01 to E-07, W-02 and W-03 |
| The public names that nothing uses: `set_verbose`, `plot_cross_correlation` and `analyze_mi_heatmap` | X-08 and X-09 |
| The rule for messages | X-09 |
| The set of settings "given by the caller" that also contains 16 defaults | E-12 |
| The rule that a window contains recorded samples only, the clock checks of the sampled streams, and a message for a time vector that is given without a processor | phase W, once it is rewritten |
| The `device` argument of the datasets, the `window_manager` argument of the temporal datasets, and `Estimator.to_base_params` | L-02 and W-04, W-03, E-12 |

## About this plan

This folder contains the plan to consolidate the `neural_mi` package before its first public release.
The library was built in steps, and several steps left a second copy of code that already existed.
A fix made in one copy is then missing from the other, and most of the wrong behaviours that Part 1
fixed arose this way. The plan removes the copies so that each concept of the library is defined
in one place. The public API gets the form that the owner decided on 3 and 4 Dec 2026.

The plan was written against commit `39f42d1` of `dev`. Its line numbers were brought to commit
`b712070`, the code after Part 1, on 3 Dec 2026. The numbers drift once the first steps are
merged, so find each symbol by its name.

## How to use this plan

The plan has eleven phases in five files. Work through them in this order.

| File | Phases |
|---|---|
| `1_safety_fixes_deletions.md` | S: the safety net. B: wrong behaviours fixed on their own. X: code that nothing reaches. |
| `2_moves_registries.md` | L: moves that put each module in its layer. R: one table for each kind of name. |
| `3_engine.md` | E: one path from a call to its result. |
| `4_data_training.md` | W: one window grid and the data layer. T: the trainer and the task. |
| `5_api_pages_release.md` | A: the public API. N: the names. P: the pages, the packaging and the release. |

The folder `plan/evidence/` contains what the plan was built from: six audits of the package, a second
pass that ran code to confirm or refute 35 of their claims, the scripts of that pass, and three
tables that scripts produced. `plan/evidence/README.md` lists them. Read an audit when a step cites a
fault and you want its full context.

Every step has the same fields. **Why** gives the problem and the evidence. **Change** lists the
edits. **Tests** names the tests to add and the test files that must follow. **Pages** names the
reference pages that must follow, when there are any. **Numbers** appears only when the step
changes a number that a user sees. **Done when** gives checks that pass or fail.

These rules apply to every step.

1. One step is one commit on `dev`. A step with lettered parts is one commit per part.
2. Before each commit, run `pytest -m "not slow"`, the characterisation check of S-02 and the layer
   test of S-03. Run the full suite at the end of each phase.
3. A step changes no number unless it has a **Numbers** field. A step that has one regenerates the
   snapshot of S-02 in the same commit. Its commit message lists the cases that changed.
4. The pages follow the code in the same commit. `tests/test_docs_drift.py` compares
   `reference/PARAMETERS.md` with the schemas, the headings of `reference/MESSAGES.md` with the
   texts of the warnings, every name in backticks in `reference/*.md` and `ROADMAP.md` with the
   code, and the list of test files in `reference/TESTING.md` with `tests/`.
5. A step that moves or renames a symbol updates the tests that import it in the same commit. It
   leaves no alias under the old name, because nothing has been published.
6. Read the code that a step names before you edit it. Where a step says "establish first", write
   what you found in the commit message.
7. Do not run a notebook before P-13. The notebooks store their outputs, and P-13 runs them all
   once. A step that changes what a cell uses edits the source of that cell, so that the searches
   of its **Done when** find nothing. The stored output of an edited cell is stale until P-13.

## The principles that every step follows

Four principles decide the small choices that the steps leave open.

1. **One home.** Each concept is defined in one place, and every other place reads it from there.
2. **Refuse only what cannot be done.** The library refuses a call only when it cannot give it
   a meaningful answer, and the message gives the reason. One table marks every combination
   that is refused. The library never refuses a call because the call is expensive or unwise.
   It announces the cost, warns, and runs.
3. **A setting that is accepted is read.** A setting that the chosen path does not read produces
   a warning that names it.
4. **A message informs and a warning asks for attention.** What the library is doing goes to the
   logger, and one switch controls how much of it is shown. Anything that may change how a result
   should be read is a Python warning, whatever the level of the logger.

## The model behind the library

Every quantity that the library estimates is `I(A; B | C)`. A and B are the two groups of
variables whose shared information is measured, and C is an optional group that is conditioned
out. A quantity without a C is one estimate, made by one trained network. A quantity with a C is
the difference of two estimates, `I(A,C; B) - I(C; B)`. Interaction information is the only
quantity with three estimates, `I(A,C; B) - I(A; B) - I(C; B)`. We call each estimate a *term*.
All the terms of one quantity must be trained and evaluated on the same rows, with the same split
and the same seed.

A call to the library makes three independent choices, and each choice is one argument.

- **The quantity** says what A, B and C are. They are chosen signals when each row is one
  snapshot, such as an image, a trial or a window that a processor cut. They are chosen times
  when each row is one placement along a recording and A, B and C are streams at offsets around
  the present. The two cases differ only in how a row is built.
- **The analysis** says what is done with the estimator. It makes one estimate, or one for each
  lag, for each pair of channels, for each embedding dimension, or for each level of jitter in
  spike times. The argument `mode` names the analysis.
- **The modifiers** say how the analysis is repeated and checked. A grid of settings repeats it
  for each configuration. The rigorous correction replaces each fit by a ladder of fits on
  subsamples of the rows (55 by default) and extrapolates to infinite data. The permutation test
  builds a null distribution by running the analysis again on data in which A is moved in time.

Today the argument `mode` mixes the first two choices. `mode='conditional'`, `'interaction'` and
`'transfer'` name quantities. `mode='lag'`, `'pairwise'`, `'dimensionality'` and `'precision'`
name analyses. `mode='sweep'` and `mode='rigorous'` name modifiers. The plan separates them, so
that any quantity can be combined with any analysis and any modifier for which the combination
has a meaning.

## What the code looks like at the end

The library has one base function, the entry of the engine. It is the `run()` of today, and it
is public until A-13. Every public function, such as `mi` or `transfer_entropy`, builds a
quantity and calls it. One call follows one path.

1. The entry resolves its arguments into one call record. The record contains the quantity, the
   analysis, the settings with the set of keys that the caller set, the settings of the
   modifiers and the grid.
2. The engine runs one preparation for each value of a setting that changes the rows. A
   preparation builds one row plan. It takes the rows as given, lets the processors cut windows,
   or builds the rows by offset, as the quantity asks. It then checks the data.
3. The procedure of the analysis asks for estimates. One function trains every term of a repeat
   on the plan's rows, and one function combines the terms.
4. When the call asks for the rigorous correction, the same function is called on each chunk of
   the ladder, and one function fits each ladder.
5. Every list of tasks runs through one runner. No other code chooses the device or opens a pool
   of workers.
6. One module builds the tables of the result. The result records how it is shown, so the
   `Results` class and the figures need nothing from the analysis package.

Each concept has one home.

| Concept | Its home at the end | Where it is written today |
|---|---|---|
| The rows of a call | `data/plan.py`, `RowPlan` | five branches in `run._run_flat`, four forms of data in `analysis/task.py`, a second builder of windows in `data/handler.py` |
| A duration as a number of samples | `data/grid.py` | nine expressions that follow three rules (see W-01) |
| Rows by offset | `data/offsets.py` | `utils.build_offset_arrays`, `analysis/offsets.py`, `modes._prepare_transfer`, `quantities._by_offsets` |
| What a quantity is | `analysis/quantity.py`, one registry | `MODES[...].terms`, `conditional.py`, `interaction.py`, `transfer.py`, the `_spec_*` functions and the wrappers of `quantities.py`, `preprocessing.RATE_QUANTITIES` |
| Training the terms of a repeat | `analysis/estimate.py` | `_joint_marginal_difference`, `_train_single_term`, three `run_*` functions |
| Running a list of tasks | `analysis/runner.py` | five loops, two direct calls of a private method, `parallel.dispatch_tasks` |
| The ladder and its fit | `analysis/ladder.py` | `AnalysisWorkflow`, `run_rigorous_scalar_analysis`, two copies of the fit |
| A grid over a setting that changes the rows | `engine.py` | `run._run_preparation_grid`, `quantities._named_run`, a recursion in `quantities._by_offsets` |
| What can be combined with what | one table beside `MODES` | fields of `Mode`, checks in `run.py`, refusals inside the wrappers |
| The settings of a call | `engine.py`, the call record | config exporters with five names, the 80 arguments of `_run_flat`, `_inject`, a namespace of 40 fields |
| A default value | the schemas in `defaults.py` and `MODES[mode].settings` | literals in the signatures of `_run_flat` and of the analysis functions |
| The names a user can pass | one registry for each kind | encoders in six places, estimators in three tables and nine branches |
| How a result is shown | recorded in the `Results` object | fields of `MODES` that import private functions of `results.py` |
| The conversion between nats and bits | `units.py` | five places |

Each layer imports only from the layers below it, and S-03 adds the test that enforces this.

| Layer | Modules |
|---|---|
| 0 Foundations | `exceptions`, `messages`, `seeds`, `units`, `devices`, `defaults`, `config`, `parallel` |
| 1 Containers and data | `results`, `preprocessing`, `data/` |
| 2 Learning core | `estimators/`, `models/`, `training/` |
| 3 Estimation | `analysis/`: `task`, `runner`, `quantity`, `estimate`, `ladder`, `permutation`, `assemble`, `grid` |
| 4 Analyses | `analysis/`: `modes`, `lag`, `pairwise`, `dimensionality`, `precision` |
| 5 Engine | `validation`, `engine` |
| 6 Front | `quantities`, `visualize/`, `generators/` |

The package tree at the end is this one.

```
neural_mi/
  __init__.py        the public names
  quantities.py      the sixteen public functions, each a wrapper around the engine
  engine.py          the entry, the call record, the preparation loop, the path from a plan to a result
  validation.py      the checks of settings
  config.py          the setting classes
  defaults.py        the schemas
  results.py         the Results container and its summary
  transforms.py      the transforms (`preprocessing.py` until N-07)
  messages.py  repeats.py  exceptions.py  seeds.py  units.py  devices.py  parallel.py
  analysis/
    modes.py         the declaration of every analysis, and the table of what can be combined
    quantity.py      the registry of quantities, their terms, and how terms combine
    estimate.py      the terms of a repeat, trained on one plan
    runner.py        the one runner of tasks, with the choice of device
    task.py          one network on the rows of one term
    ladder.py        the rigorous ladder and its fit
    permutation.py  assemble.py  grid.py
    lag.py  pairwise.py  dimensionality.py  precision.py
  data/
    arrays.py  grid.py  rows.py  offsets.py  plan.py  dataset.py  check.py  streams.py
    corruption.py  shifters.py  create.py
    processors/      continuous.py  spikes.py  binned.py  categorical.py
  models/            embeddings.py  critics.py  decoders.py  factory.py  io.py
  training/          trainer.py  split.py  epochs.py  optim.py  spectrum.py  augmentations.py
  estimators/        __init__.py (the registry)  bounds.py  ksg.py  gaussian.py
  visualize/         plot.py  animate.py  figures.py
  generators/
```

## The public API at the end

**Where this section stands on 4 Dec 2026.** The owner has decided the frame. Each quantity is a
function of its own with the arguments that it allows, and `run` leaves the public surface. The
functions keep their full names. A conditional quantity is a function of its own that takes
`given=`. An argument that a function does not take stops the call with a message that names the
function that takes it. `mode` goes, together with the classes `Lag`, `Pairwise`, `Dimensionality`
and `Precision`. `lag` and `pairwise` are arguments, and `dimensionality` and `precision` are
functions. The owner has also agreed to the rule for how a setting is passed ("How a setting is
passed" below). The owner accepted the rules of a name on 4 Dec 2026, and then every name,
four moves between groups and an eighth shared group, `nmi.Evaluation` (`names.md`). The last
answer of that day decided how an encoder is chosen, loaded and frozen (step A-11). The parts of
this section follow the order of the discussion,
so the earlier parts describe forms that are set aside. The steps of phase A describe the
decided form since 4 Dec 2026. The engine of phase E depends on the public form in one place: a
list of lags is a key of the grid (E-10).

**How the discussion started.** The owner rejected the form at the end of this section on 18
November 2026. A third positional argument hides that the conditioning signal has a role of its
own, and the argument `quantity=` treats conditional MI in one way and every other quantity in
another.

**The three forms on the table.** In all three, plain MI is `nmi.run(x, y)`, the argument `mode`
names the analysis, and `sweep_grid`, `rigorous` and `permutation` are keywords of every call.
No call takes `quantity=`. The forms differ in how a call asks for a quantity other than plain
MI. The author presented forms A and B to the owner on 3 Dec 2026. The owner asked for a wider
look, and a panel of that day added form C and ranked all three (see below).

Form A is a keyword on `run`. The keyword `given=` passes the signal to condition on.

```python
nmi.run(x, y, given=w)                                  # I(X; Y | W)
nmi.run(x, y, given=w, mode='lag', lag=nmi.Lag(...))
nmi.transfer_entropy(x, y, history_window=5)
nmi.transfer_entropy(x, y, history_window=5, given=w)   # conditional transfer entropy
```

Form B is a function for each quantity. A function whose name starts with `conditional_` takes
`given=`, and no other function does.

```python
nmi.conditional_mi(x, y, given=w)
nmi.conditional_mi(x, y, given=w, mode='lag', lag=nmi.Lag(...))
nmi.transfer_entropy(x, y, history_window=5)
nmi.conditional_transfer_entropy(x, y, given=w, history_window=5)
```

Form C is a quantity object. The first argument of `run` is two arrays for plain MI, or an object
that says what is measured.

```python
nmi.run(nmi.I(x, y, given=w))
nmi.run(nmi.I(x, y, given=w), mode='lag', lag=nmi.Lag(...))
nmi.run(nmi.TE(x, y, history_window=5))
nmi.run(nmi.TE(x, y, history_window=5, given=w))
```

| | The rule that a user learns | What it costs |
|---|---|---|
| A | `run` is MI, and `given=` conditions it | The quantity is said in two places, the name of the function and a keyword. `given=` exists on two functions only. It means W at the same time in `run` and the past of W in `transfer_entropy` |
| B | The function says what is measured | One more function for each conditional quantity. `run` is the one function that is not named after its quantity |
| C | The first argument of `run` says what is measured | Every call except plain MI gets longer. The twelve named functions become classes. Their 208 call sites change. An object with one recording, such as `nmi.TE(x, history_window=5)`, is complete only together with `mode='pairwise'` |

In forms A and B, `interaction_information(x, y, w)` keeps its three positional signals, because
their roles are equal. In all three forms the modes `conditional`, `interaction`, `transfer`,
`sweep` and `rigorous` go, with the config classes `Conditional`, `Interaction` and `Transfer`.
Form A also removes the function `conditional_transfer_entropy`. Form B adds the function
`conditional_mi`, so the two forms differ by two public names.

**What other libraries do.** NPEET has `mi(x, y, z=None)` and marks its separate `cmi` as a legacy
function. ennemi has `estimate_mi(y, x, cond=...)`, and PyInform has
`transfer_entropy(source, target, k, condition=None)`. Frites has one method
`estimate(x, y, z=None)` for MI and conditional MI. These four follow form A. IDTxl has one
estimator class for MI and one for conditional MI, and JIDT has one calculator class for each
quantity. These two follow form B. infomeasure has forms A and B at once. Its
`mutual_information(x, y, cond=w)` takes the keyword. Its `conditional_mutual_information` only
checks that `cond` is given and then calls the first. infomeasure 0.6.3 and Frites 0.4.6 were
read from the source of their packages, because their pages could not be reached.

**The panel of 3 Dec 2026.** Three agents each designed a form without seeing any candidate, one
as a newcomer, one as an information theorist and one as a maintainer. Three more agents then
tried to break nine candidates and ranked them, one for misuse, one for the integrity of the
rule and one against the statements of the owner. Each agent wrote one report from a brief and
read no file. The brief and the reports are in the transcript of the session, and what matters
of them is here.

- The three designers arrived at three different forms. The newcomer wrote form A, and the
  theorist wrote form C. The maintainer wrote form B for conditional MI, with `run` renamed to
  `mi`. No form wins on logic alone.
- No critic put form A among its first four of nine. The common objection is that `given=` turns
  `run` into another quantity, and that this is a milder case of what the owner called weird
  about `quantity=`.
- Two critics put the candidates of form B first. The third, who judged the integrity of the
  rule, put form C first, because a new quantity is then one new class and no function is doubled
  for a conditional variant.
- Every critic put the same two candidates last. One offers forms A and B together, so that a
  conditional quantity has two spellings. The other turns each analysis into a function, as in
  `nmi.lag(x, y, lag_range=...)`, and so reverses the decision that `mode` names the analysis.
- All three critics ranked form B higher without `run`, as `nmi.mi(x, y)` or
  `nmi.mutual_information(x, y)`. The rename touches 534 call sites of `nmi.run`.

**What the author recommends.** Form B. This replaces the earlier recommendation of form A. Form
B completes what the library does today. Eleven quantities have a function, and conditional MI is
the one quantity that has a mode and no function. The quantity is then said in one place. The
earlier reason for form A was a smaller number of names, and the difference is two names. The
author first advised to keep the name `run`. The owner then asked for a test of the form without
it, and the next block gives that test.

**The direction of the owner on 3 Dec 2026 and the test of it.** The owner found form C clunky and
set it aside. The owner no longer sees a use for one entry called `run`, because it mixes things
together. The form to test is this: every quantity is a named function, plain MI is `nmi.mi`,
and every function takes `mode`, `sweep_grid`, `rigorous` and `permutation`. This is form B
without `run`. All three critics of the panel ranked it above form B with `run`.

```python
# The function says what is measured.
nmi.mi(x, y)                                                         # I(X; Y)
nmi.conditional_mi(x, y, given=w)                                    # I(X; Y | W)
nmi.interaction_information(x, y, w)                                 # three equal roles
nmi.transfer_entropy(x, y, history_window=5)                         # from x to y
nmi.conditional_transfer_entropy(x, y, given=w, history_window=5)
nmi.active_information_storage(x, history_window=5)
nmi.predictive_information(x, history_window=5)

# `mode` says which analysis runs.
nmi.mi(x, y, mode='lag', lag=nmi.Lag(lag_range=range(-10, 11)))
nmi.mi(x, mode='pairwise')
nmi.mi(x, y, mode='dimensionality')
nmi.conditional_mi(x, y, given=w, mode='lag', lag=nmi.Lag(lag_range=range(-10, 11)))
nmi.transfer_entropy(x, history_window=5, mode='pairwise')

# The checks are keywords of every function.
nmi.mi(x, y, rigorous=True, permutation=True)
nmi.mi(x, y, sweep_grid={'window_size': [0.1, 0.5, 1.0]})
nmi.transfer_entropy(x, y, history_window=5, bidirectional=True, rigorous=True)
```

The owner asked how a conditional quantity is written: as a function of its own, as the option
`given=` of the plain function, or as both. The answer of the author is a function of its own
that takes `given=` as a required keyword. The plain functions take no `given=`.

1. The library has two conditional quantities, conditional MI and conditional transfer entropy.
   For most of the other quantities, "given W" has more than one meaning, because W can enter
   through its past, at the present or through both. An option on every function would promise
   what the library does not define. A user who needs such a quantity states the offsets of W
   with `custom_quantity(data, spec)`, the `offset_quantity` of today.
2. With functions of their own, the list of the functions is the list of what the library
   measures. `given=` appears in the functions whose name starts with `conditional_`, and in no
   other.
3. `given=` stays a required keyword in them. The call then reads as the formula, and the order
   of three arrays cannot be mixed up. This is the objection of the owner to `run(x, y, w)`.
4. Both spellings together are the redundancy that the owner wants to avoid. Every critic of the
   panel ranked that candidate last or second to last.
5. The names carry the link between a quantity and its conditional form, as in `mi` and
   `conditional_mi`. The page of each plain function names its conditional form.

The owner also asked whether the names should shrink. The author would keep the full names, with
`mi` as the one short word. The full names are the terms of the literature, and a reader needs no
glossary for them. `mi` is already part of `instantaneous_mi`, `block_mi` and `mi_rate`, and it
is the name of the library. Short names would read as `nmi.te`, `nmi.cte`, `nmi.ais`, `nmi.pi`
and `nmi.ii`. infomeasure exports both the full names and such short aliases, and aliases are a
second spelling.

The test showed two things that need a word in the pages, and one cost.

1. Plain MI then has three functions: `mi`, `instantaneous_mi` and `block_mi`. Their docstrings
   say that they measure the same quantity and differ in how the rows are built. The name `run`
   hid this. It is point 12 of the list above.
2. `nmi.mi(x, mode='dimensionality')` is the MI between two halves of X for each embedding
   dimension. The call is exact, and a reader may still expect a second array.
3. `nmi.run` is written at 534 call sites. The rename is mechanical.

**The answer of the owner on 3 Dec 2026.** The owner decided five things.

1. Each quantity is a function of its own, with the arguments that it allows.
2. The functions keep their full names.
3. A conditional quantity is a function of its own and takes `given=`.
4. An argument that is passed to the wrong function stops the call, and the message names the
   right function.
5. A call that trains many networks warns and runs. Item 7 of E-08 plans this message.

The owner also asked for two things. The first is a check that every argument reads in plain
language. The second is a second look at `mode`: how many analyses remain, whether an option for
them is worth having, and whether `mode='lag'` together with `lag=nmi.Lag(...)` is still needed.
The owner wants neither a long list of checks in every call nor a construct that is hardly used.
The owner pushes once, when the planning is over.

**`mode` and the classes of the analyses.** The owner agreed to this part on 3 Dec 2026 (see the
second answer below). After the steps that are planned already, five analyses remain: `estimate`, `lag`, `pairwise`,
`dimensionality` and `precision`. They are of two kinds.

- `estimate`, `lag` and `pairwise` are one procedure. It estimates the quantity once, at each lag
  of a list, or for each pair of channels of a list. `analysis/lag.py` shifts the data and runs
  one independent estimate at each lag.
- `dimensionality` and `precision` measure something else. The first reports a number of
  dimensions and the second reports a scale. Both work on plain MI only, and both refuse the
  rigorous correction and the permutation test, today and in the table of E-08.

An option `mode` would have five values. Three of them are one procedure, and the other two fit
one quantity of fourteen. The author recommends that `mode` goes, together with the four classes
`Lag`, `Pairwise`, `Dimensionality` and `Precision`.

1. `lag` is an argument of a quantity of two signals. Its default 0 is no shift. A number
   estimates the quantity at that lag, and a list estimates it at every lag of the list. A-05 and
   E-10 already apply this rule to a window, where a list in an argument is a key of the grid.
2. `pairwise` is an argument of the same functions. `True` takes every pair of channels, and a
   list of pairs takes those pairs.
3. `dimensionality` and `precision` are functions of their own. Their settings are their
   arguments.

```python
nmi.run(x, y, mode='lag', lag=nmi.Lag(lag_range=range(-10, 11)))    # today
nmi.mi(x, y, mode='lag', lag=nmi.Lag(lag_range=range(-10, 11)))     # the form of the test above
nmi.mi(x, y, lag=range(-10, 11))                                    # without `mode`
```

One sentence then says where a setting goes. A setting that belongs to one function is an
argument of that function, and a group of settings that every function shares is an object, such
as `Model`, `Training`, `Split`, `Processing`, `Rigorous` and `Permutation`. `rigorous` and
`permutation` keep the form of A-01 and A-04, `True` for the defaults and an object for the
details. Every quantity takes them. Their eight and four settings would otherwise be arguments
of every function.

No argument has to be checked against a mode. The defaults of `lag` and `pairwise` have a meaning
in every call of a function that lists them. A function that cannot take an argument does not
list it, and Python refuses the call. One rule writes the message from the signatures, and it
names the functions that take the argument. One rule between two arguments is left. The second
signal may be left out only with `pairwise`. Today `run()` takes eight configs of a mode and warns
when one of them belongs to another mode, and 33 lines of `run.py` read the mode or its record.

The classes carry little. The table counts the calls that a parser reads in the tests, the
tutorials and the pages.

| Class | Fields | What the calls set |
|---|---|---|
| `Lag` | `lag_range`, `equalize_n` | 21 uses. Each one sets `lag_range` only |
| `Pairwise` | `pairs` | no use. `mode='pairwise'` runs 16 times without it |
| `Dimensionality` | 18 fields | 13 uses that set 7 of the fields |
| `Precision` | 5 fields | 12 uses. Each one sets `tau_grid` |

`plan/part2/call_forms.py` contains the signatures of the sixteen functions, the full calls that
the owner saw, and a test of the form against the calls of today. The test reads 457 calls of
`nmi.run` and 165 calls of the named functions. It writes 565 of them in the new form, and each
of the 565 fits its signature. Six more are refused by a signature, and each of the six is a test
that expects an error today: a missing `w_data`, a missing `history_window`, two unknown
arguments, and two requests of the permutation test with the dimensionality analysis. The
remaining 51 pass the mode, the data or the config through a variable that a parser cannot read.
One limit applies. Of the calls that fit, 73 pass more keywords in a dict that the parser cannot
read, and the test did not see those keywords.

The plan changes in these places.

1. The groups of settings go from fifteen classes to nine. `Transfer`, `Conditional` and
   `Interaction` go by A-02, the four classes above go by A-03 and A-12, and `Permutation` comes
   by A-04. `Evaluation` is the tenth since 4 Dec 2026 (N-01).
2. The public functions are fourteen quantities, `dimensionality` and `coding_precision`.
3. The table of E-08 becomes the signatures. Its entries that are marked "check" decide which
   functions list `lag` and `pairwise`. The sketch lists them for `mi`, `conditional_mi`,
   `transfer_entropy` and `conditional_transfer_entropy`. Today both work for plain MI only.
4. A result records no mode. Its figure follows the keys of its grid: a curve for a list of lags
   and a matrix for pairs of channels (E-11, A-07).
5. A-01 to A-04 are rewritten for this form, and A-12 and A-13 are new (4 Dec 2026). E-08 to
   E-12 and E-14 carry a paragraph **After the decided form**. A-06 needed no change.

Four details are open in this form.

1. `Lag(equalize_n=True)` cuts every lag to the same number of samples. No test and no tutorial
   sets it, and two reference pages describe it. The author would make it one setting of every
   sweep that changes the number of rows, because a sweep of a window has the same need.
2. For a directed quantity such as transfer entropy, `pairwise` needs both orders of a pair.
   Today it estimates each pair of plain MI once and mirrors the matrix.
3. `dimensionality` has 18 settings today and 17 after A-12. Six of them tune the two choices
   that the function makes alone, its default grid and its reference fit. Point 13 decided their
   names. Whether the six are arguments of the function or a group of their own is open, and
   until then they are arguments (A-12).
4. The two new functions carry the names of the modes of today. `precision` rounds or jitters
   the values of a stream, and for a spike stream the values are spike times.

**The second answer of the owner on 3 Dec 2026.** The owner agreed to three things.

1. `mode` goes. `lag` and `pairwise` are arguments, and `dimensionality` and `precision` are
   functions of their own. The classes `Lag`, `Pairwise`, `Dimensionality` and `Precision` go.
2. The full calls of `call_forms.py` read well, and a window is always written by name.
3. All names are checked together, with a suggestion for each one (point 13, `names.md`).

The owner also asked four questions.

1. In a full call most arguments read `nmi.Something(...)`, while `estimator` is a string, and
   `rigorous` and `permutation` are `True` in one call and an object in another. The owner asked
   whether one thing can be passed in two ways, and wants one rule: either one way everywhere, or
   a switch with a careful form wherever a switch makes sense. The rule should also cover `lag`
   and `pairwise`.
2. Transfer entropy is a quantity of two signals. The owner asked whether one signal with
   `pairwise` is a common form of the library or an exception.
3. What `bidirectional` is, and why the library needs it.
4. Whether `dimensionality` and `precision` take `nmi.Model(...)` and the other groups, since
   bare arguments then stand beside wrapped ones.

**The third answer of the owner on 3 Dec 2026.** The owner decided four things and asked for more
work on the names.

1. The rule of four kinds below is agreed. A group of settings is always an object, and a string
   or a dict in its place stops the call.
2. A step that is off unless asked is `True` or an object. The stricter rule, an object always,
   is set aside.
3. One signal with `pairwise` is the one exception to the rule that a quantity of two signals
   takes two signals. `bidirectional` of transfer entropy stays, under the name
   `both_directions`.
4. `step_size` is always absolute, and a new `step_fraction` writes the step as a fraction of the
   window.
5. The names that the audit suggested are accepted wherever the owner raised no point. The owner
   raised five points. Should every switch start with `use_`? Can more rules, written at the
   start or at the end of a name, make all names consistent? Should `nmi.Split` say `split_method`
   in place of `method`? The names that stayed unclear can be looked at again after these rules.
   The audit should also cover what it left out: the names of the functions and of the groups,
   the values of a setting, and the keys of a result.

The answers of the author to these five points are in `names.md`, written on 4 Dec 2026. In
short: a name has up to four parts in one order (role, thing, unit, side), every switch starts
with a verb and `use_` is one of five, a setting has one name everywhere and `nmi.Split` therefore
says `split_method`, 16 names were still not read right by both readers after the third reading, and the
audit of the functions, the values and the keys of a result found five names that both readers
misread. After the fourth reading 13 settings are not read right by both readers, and no name is
read wrong by both.

**The fourth answer of the owner on 4 Dec 2026.** The owner read a summary of `names.md` and
answered its seven questions.

1. The rules of a name are accepted, with a verb on every switch and `use_` as one of five verbs.
2. `nmi.Split` says `split_method`, and a setting has one name everywhere.
3. In a result, `estimate` is the word for the value of the quantity.
4. `precision` becomes `coding_precision` and `CombinationWarning` becomes `DifferenceWarning`.
   The owner did not remember what `offset_quantity` is, so `custom_quantity` stayed open until
   the fifth answer.
5. Repeats become a setting of the run, `n_repeats=5`.
6. The owner asked for more detail on the moves of settings between groups and on the layout of
   `nmi.Training`.
7. The owner agreed to one last blind reading once the names are final, and asked three things
   about `nmi.dimensionality`. What does the author understand of the function? Should its
   reference fit be done or written differently, or does it only need better names? Should a
   name such as `embedding_dims` start with `n_`?

`names.md` contains the answers of the author to the points 4, 6 and 7, in the sections "The
functions and the groups", "Where a reader looks for a setting" and "The function
`nmi.dimensionality`". The fifth answer below decides them. In
short: `offset_quantity` runs a quantity that the user writes as `I(A; B | C)` over time offsets.
Four settings move to the group that fits what they do. The procedure of
`nmi.dimensionality` and its reference fit stay as they are, and three of its settings get names
with the word that says what they tune. `n_` counts separate things, and a name that ends in
`_dim` gives the size of one thing.

**The fifth answer of the owner on 4 Dec 2026.** The owner answered the six questions that were
left.

1. `offset_quantity` becomes `custom_quantity`.
2. Four settings move. `save_best_model_path` and `track_train_mi` go from `nmi.Training` to
   `nmi.Output`. `channel_names_x` and `channel_names_y` go from `nmi.Output` to
   `nmi.Processing`. `warn_chunk_rows_below` goes from `nmi.Training` to `nmi.Rigorous`.
3. `nmi.Training` becomes two groups. `nmi.Training` keeps the 18 settings of the optimisation.
   A new group, `nmi.Evaluation`, contains the 23 settings that say how the estimate is read from
   a training run and checked. Every function takes eight groups from now on.
4. The understanding of `nmi.dimensionality` and of its reference fit in `names.md` is correct.
   The procedure stays.
5. The names of `nmi.dimensionality` are accepted. Its ceiling threshold leaves the function,
   and the function reads `warn_ceiling_fraction_above` of `nmi.Evaluation`.
6. The final message and the summary of `nmi.dimensionality` name the next smaller size that was
   fitted.

**The last blind reading.** It ran after the fifth answer, with four new readers. `names.md`
contains the result, and the two `.jsonl` files beside it contain every guess.

- Settings. Both readers read 182 of the 195 names right, and none was read wrong by both. Nine
  names had been seen by no reader. Seven of them were read right and two partly right.
- Functions, values and keys of a result. Both readers read 167 of 184 names right, and none was
  read wrong by both. In the third reading five of these names had been read wrong by both.
- `nmi.Evaluation` works as a group name. Both readers placed in `evaluation` all 18 settings of
  the group that are no warning threshold. Both expected the choice of the epoch and the rows of
  an evaluation there.
- The readers do not find a bare `warn_` threshold in its group. Both placed 17 of 21 in
  `output`. A warning names its setting with its group, so the thresholds stay beside the step
  that they watch, and the session that renames keeps the group in every warning.
- `channel_split_method` and `n_channel_splits` stay. The form with `view_` was read equally
  well and would add a word to the library.
- With one paragraph on the procedure, both readers matched the six tuning numbers of
  `nmi.dimensionality` to their names.

**The sixth answer of the owner on 4 Dec 2026.** Six smaller changes come with the names.

1. The options of an estimator are keywords, as in `nmi.Estimator('ksg', n_neighbors=4)`. The
   owner agreed.
2. One definition for the two thresholds of the held-out shortfall. The owner asked whether two
   settings are left or one. Two are left, with one definition.
3. The value `'index'` of the channel split goes. The owner agreed.
4. `set_verbose` goes, and `set_verbosity` takes lower-case levels. The owner agreed.
5. Six values change. The owner asked why `'zscore'` replaces `'std'`, whether the backbone
   encoder should be `'pretrained'` or stay `'pretrained_backbone'`, and where `'temporal'` is
   written. The owner raised no point on the other three values.
6. The module `nmi.preprocessing` becomes `nmi.transforms`. The owner asked why, and noted that
   the word transforms can carry another meaning.

The author answered the points 2, 5 and 6 and offered two choices: a value for the backbone
encoder, and a name for the module.

**The seventh answer of the owner on 4 Dec 2026.**

1. The held-out shortfall keeps two settings with one definition. Both warn when the held-out
   value falls short of the training value by more than this share.
2. `'std'` is the word in both settings. `Preprocessing(channel='zscore')` becomes
   `channel_transform='std'`, and the whitening keeps `'std'`. The author had suggested
   `'zscore'` for both.
3. The owner took neither value for the backbone encoder. A network of torchvision is one more
   architecture, so the kind of encoder is the wrong place for the word pretrained. The owner
   suggested three choices that do not depend on each other: the network, as in
   `encoder='resnet18'`, pretrained weights (`use_pretrained_weights`), and an encoder that
   stays frozen while a head is trained on it, also for a custom encoder.
4. `'temporal'` becomes `'lagged'`.
5. On the module the owner asked whether two modules are left or one. One is left, under a new
   name, and the group `nmi.Preprocessing` and the argument `preprocessing=` stay.

`names.md` contains the reply of the author to the idea of point 3, with four details (row 17 of
"Suggestions that are more than a name"). The next answer decided the points 3 and 5.

**The eighth answer of the owner on 4 Dec 2026.** It answers the last questions that the author
had asked about the names.

1. The encoder is three choices that do not depend on each other, as the owner suggested, with
   the four details of the author.
   - The network. `encoder` takes the name of a network of torchvision beside the names of the
     library, as in `encoder='resnet18'`. The value `'pretrained_backbone'` and the setting for
     the name of the network (`pytorch_predefined` today) go.
   - The weights. `use_pretrained_weights=True` loads them. For an encoder without pretrained
     weights the call stops, and the message names the encoders that have them.
   - What is trained. The new switch `freeze_encoder=True` keeps the encoder fixed, and the
     library trains a head on top of it. It works with every encoder and with `custom_encoder`.
   - Both switches are off by default. A Y side with an encoder of its own has the switches
     `use_pretrained_weights_y` and `freeze_encoder_y`. A frozen encoder with random weights is
     allowed and warns.
   - Three behaviours change. A network of torchvision can be trained, its default becomes
     "trained from scratch", and any encoder can be frozen. Step A-11 describes the work.
2. The module with the six transform classes becomes `nmi.transforms`. The group
   `nmi.Preprocessing` and the argument `preprocessing=` stay.
3. The class `ZScore` becomes `Standardize`, so one operation has one word with the value
   `'std'`.

After this answer 118 settings change their name, 74 keep it, three go and five are new. The
library then has 197 settings. No blind reader has seen the three new switches of the encoder.

One small point came up while step A-11 was written. A user who writes an encoder of their own
subclasses `nmi.models.BaseEmbedding`, and three more classes of `nmi.models` end in `Embedding`.
The owner agreed on 4 Dec 2026, in a ninth answer, that the four classes end in `Encoder`:
`BaseEncoder`, `LRUEncoder`, `BranchedEncoder` and `TorchvisionEncoder` (N-07 and A-11). In the
same answer the owner asked for a comparison of the two ways to read a window, and for
interpolation as an option (see "A window contains recorded samples only").

**How a setting is passed.** The owner agreed to this rule on 3 Dec 2026, with `True` or an
object for a step. `check_form` in `call_forms.py` tests the rule.

Every argument is of one of four kinds, and each kind has one written form.

| Kind | Arguments | Written as |
|---|---|---|
| An argument of one function or of a few | the signals, `given`, `history_window`, `future_window`, `stride`, `lag`, `pairwise`, `both_directions`, and the settings of `dimensionality` and `precision` | a plain value |
| A group of settings that every function shares | `processing`, `preprocessing`, `model`, `training`, `evaluation`, `split`, `estimator`, `output` | an object, as in `model=nmi.Model(...)`. A group that is left out has its defaults |
| A step that every quantity can add | `rigorous`, `permutation` | `True` for its defaults, or an object for other settings |
| A setting of the run | `sweep_grid`, `seed`, `n_workers`, `device`, `verbose`, `show_progress` | a plain value |

`evaluation` is the eighth group. It was added on 4 Dec 2026, when `nmi.Training` became two
groups. `call_forms.py` contains the group and the accepted names since 4 Dec 2026. It reads the
names from `names_readings.jsonl`. It also counts what becomes of every setting that the tests,
the tutorials and the pages write.

Four consequences follow.

1. `estimator` is an object like every other group, `estimator=nmi.Estimator('smile', clip=5.0)`.
   The bare string goes. The calls of today write the string 47 times and the object 22 times.
2. A dict in place of an object goes. The calls of today write one 11 times.
3. `True` and an object with settings are two different requests. `permutation=True` runs the
   test with its default settings, and `permutation=nmi.Permutation(n_permutations=200)` runs it
   with 200 permutations. Only `True` and the empty object `nmi.Permutation()` are two spellings
   of one request. A group needs no `True`, because a group that is left out has its defaults. A
   step is off when it is left out, so it needs a way to be switched on.
4. `lag` and `pairwise` have no object. `lag` is a number or a list of numbers, and 0 is no
   shift. `pairwise` is `True` for every pair of channels or a list of pairs. `pairwise` follows
   the form of a step. It is off unless asked, `True` takes the default, and the careful form
   names the pairs.

The stricter rule writes a step always as an object, `rigorous=nmi.Rigorous()`, and refuses
`True`. It has one written form for everything that has settings. The calls of today would lose
little by it. Of the 38 calls that ask for the correction, 36 also write one of its settings, and
of the 27 that ask for the permutation test, 26 do. Most of them are tests that shorten the
ladder to save time, or calls that raise the 10 permutations of the default. The owner chose
`True` or an object. A step whose defaults are right is switched on without a setting, and
`pairwise=True` reads the same way.

One signal with `pairwise` is the one exception to the rule that a quantity of two signals takes
two signals. The quantity is still measured between two signals. They are two channels of the
one recording. The alternative passes the recording twice. The library would then have to
see that the two arguments are one recording, in order to leave out the pair of a channel with
itself and, for a symmetric quantity, the second order of each pair. Of the 16 pairwise calls of
today, 13 pass one recording. `call_forms.py` checks the exception, and `nmi.mi(x)` without
`pairwise` stops with a message.

`both_directions` (today `bidirectional`) is a convenience of transfer entropy.
`transfer_entropy(x, y)` measures the transfer from x to y. With `both_directions=True` the call
also estimates the transfer from y to x
on the same rows and reports a directionality index, the difference of the two values over the
sum of their absolute values. The index is 1 when all transfer runs from x to y and -1 when all
runs from y to x. Two calls with the signals swapped give the two values, so the library can do
without the option. It saves the second call, keeps the two estimates on the same rows and gives
the index. The tests, the tutorials and the pages set it 12 times. `nmi.Model` has another
`bidirectional`, a GRU or an LSTM that reads a sequence both ways, so this one has the name
`both_directions`. The owner decided to keep the option under that name.

`dimensionality` and `precision` take the groups like every function. In
`dimensionality(x, embedding_dims=[1, 2, 4, 8], model=nmi.Model(...))` the bare argument stands
beside the group as `history_window` does in
`transfer_entropy(x, y, history_window=5, model=nmi.Model(...))`. The first kind of the table
belongs to the function, and the second kind is shared by all functions. `dimensionality` has 18
arguments of its own today, and ten of them tune its default grid and its warnings (open detail 3
above).

Two findings concern the defaults behind `True`. The permutation test runs 10 permutations by
default and warns below 100, so `permutation=True` warns about its own default (`names.md`,
suggestion 7). `Lag(equalize_n=...)` has no place yet (open detail 1 above).

**The names of the arguments of a call.** The owner asked that every argument reads in plain
language. The table covers the arguments that a call takes directly. `names.md` covers every
setting of the library, with a reading test of each name, and replaces the open entries of this
table.

| Today | Does it read plainly | At the end |
|---|---|---|
| `x_data`, `y_data` | the suffix adds nothing | `x` and `y`, written without a name |
| `w_data` | no | `given=` in the conditional functions (decided). `interaction_information(x, y, w)` keeps three signals in a row |
| `k`, `h`, `future_k`, `prediction_horizon` | no | `history_window` and `future_window` (decided, A-05), always written by name |
| `window_size` of `block_mi` | yes | unchanged |
| `bidirectional` | yes, and `nmi.Model` has another `bidirectional` | `both_directions` (decided by the owner on 3 Dec 2026) |
| `rigorous`, `sweep_grid` | yes | unchanged |
| `permutation_test` and four more | five arguments for one test | `permutation` (A-04) |
| `mode='lag'`, `Lag(lag_range=...)` | the analysis is named twice | `lag=` |
| `Pairwise(pairs=...)` | a class for one list | `pairwise=` |
| `n_workers`, `seed`, `device`, `verbose`, `show_progress` | yes | unchanged |
| `half_width` of `mi_rate` | half of what | `half_window_x` is suggested in `names.md`, with the signal last. It is the number of steps of X on each side of the present |
| `stride` | yes | unchanged. A processor has a `step_size`, and one call can have both. A quantity that is defined by time offsets takes a processor whose rows are one step wide, and `stride` counts those rows |
| `Lag(equalize_n=...)` | n of what | open, see the details above |
| `tau_grid` of `precision` | no | `corruption_levels` (accepted by the owner with the first audit) |
| `split_method`, `n_splits` of `dimensionality` | they read as the `split=` of every call. They divide X in two views, by its channels in most cases | `channel_split_method` and `n_channel_splits` (accepted by the owner with the first audit). The last reading compares them with `view_split_method` (`names.md`) |
| `lag` of `dimensionality` | a second meaning of `lag`, the shift of one way to divide X | `temporal_lag` (accepted by the owner with the first audit) |
| `Processing(w=..., w_params=..., w_time=...)` | `w` where the call says `given` | open. `names.md` suggests `processor_w`, `processor_params_w` and `timestamps_w` for the shape of today, and the shape is a part of point 2 |
| `spec` of `offset_quantity`, with the keys `'A'`, `'B'` and `'C'` | `'C'` is the group that the other functions call `given` | The function becomes `custom_quantity` (decided on 4 Dec 2026). Both readers of the third reading read `offset_quantity` as one time offset, and both readers of the fourth read the new name right. The keys of the spec are open |

**Three points that hold for every form.** The panel found them, and the owner has not seen them
as questions yet.

1. Transfer entropy is the call that is misread most easily. Its direction is given by the order
   of two positional arguments. The roles could be named, as in
   `transfer_entropy(source=x, target=y, history_window=5)`.
2. A conditioning signal of transfer entropy enters through its past, with the same
   `history_window`. In conditional MI it enters at the same time. The pages must say this
   wherever `given=` is described.
3. `mode='lag'` with `lag=nmi.Lag(...)` names the analysis twice, and the two can disagree. The
   same is true of `precision`. One argument could carry both, a name for an analysis without
   settings and an object for one with settings.
   The form without `mode` above removes this point.

With any form, A-02 and A-03 are rewritten, and in E-09 the quantity goes to the entry of the
engine in place of a public `quantity=`. The word `given` is open as well. Other libraries use
`cond`, `condition` or `conditional`.

**The call sites that change.** The table gives each change with the number of places that use
the old form in the code after Part 1 (commit `b712070`). A count of tests is the number of uses
and the number of files. The last three columns are the same for forms A and B. Form C changes
the same call sites, and the 208 call sites of the twelve named functions as well.

| Today | With form A | With form B | Tests | Tutorial cells | Lines of the pages |
|---|---|---|---|---|---|
| `mode='rigorous'` | `rigorous=True` or `rigorous=Rigorous(...)` | the same | 17 in 11 files | 3 | 18 |
| `mode='sweep'` | any analysis with a `sweep_grid` | the same | 47 in 20 files | 8 in 3 notebooks | 7 |
| `mode='conditional'`, `Conditional(w_data=w)` | `run(x, y, given=w)` | `conditional_mi(x, y, given=w)` | 155 in 22 files | 1 | 9 |
| `mode='interaction'`, `Interaction(w_data=w)` | `interaction_information(x, y, w)` | the same | 88 in 11 files | 0 | 4 |
| `mode='transfer'`, `Transfer(...)` | `transfer_entropy(...)` | the same | 82 in 9 files | 0 | 5 |
| `conditional_transfer_entropy(x, y, w, ...)` | `transfer_entropy(x, y, ..., given=w)` | `conditional_transfer_entropy(x, y, given=w, ...)` | 7 in 3 files | 1 | 4 |
| `permutation_test=`, `n_permutations=` and three more | `permutation=True` or `permutation=Permutation(...)` | the same | 67 in 6 files | 0 | 15 |
| `k`, `h`, `future_k`, `prediction_horizon` | `history_window`, `future_window` | the same | 97 calls, see A-05 | 4 | 17 |
| `offset_quantity(data, spec)` | unchanged for the caller | `custom_quantity(data, spec)` | none | none | none |

**The rejected form.**

```python
nmi.run(x_data, y_data=None, w_data=None, *, quantity=None, mode='estimate',
        sweep_grid=None, rigorous=None, permutation=None,
        processing=None, preprocessing=None, model=None, training=None, split=None,
        estimator=None, output=None,
        lag=None, pairwise=None, dimensionality=None, precision=None,
        n_workers=1, seed=None, verbose=None, show_progress=True, device=None)
```

- `quantity` says what is measured. Left unset, it is `I(X; Y)`, or `I(X; Y | W)` when `w_data`
  is given. The name `'interaction'` asks for the three-term form. A `Quantity` object asks for
  a quantity at chosen times, such as `nmi.Quantity('transfer_entropy', history_window=5)`.
- `mode` says what is done with it: `'estimate'`, `'lag'`, `'pairwise'`, `'dimensionality'` or
  `'precision'`.
- `sweep_grid`, `rigorous` and `permutation` work with every analysis that the table of E-08
  does not mark as refused. A key of `sweep_grid` can be a setting of the network, a setting of a processor, or a
  parameter of the quantity, such as `history_window`.

Each named function is a wrapper of a few lines.

```python
def transfer_entropy(x_data, y_data, history_window, future_window=1, *, stride=1,
                     bidirectional=False, **run_arguments):
    quantity = Quantity('transfer_entropy', history_window=history_window,
                        future_window=future_window, stride=stride, bidirectional=bidirectional)
    return run(x_data, y_data, quantity=quantity, **run_arguments)
```

## Decisions

The owner has settled these points.

- The core of the library is the estimate of one quantity `I(A; B | C)` from one, two or three
  terms on the same rows.
- The rigorous correction is an argument that works wherever the machinery allows it,
  including `lag` and `pairwise`. A grid and the permutation test follow the same rule.
- The library refuses only what cannot be done. Cost is a matter for a message and for the pages
  (principle 2 above).
- The past window is `history_window` and the future window is `future_window`.
- A window of 12.5 samples has 13 samples (W-01).
- The verbosity has one right way, and the other ways go (X-09).
- These go: `analyze_mi_heatmap`, the loader of the old network format, `sample_rate` for a
  spike stream, and any test or path that exists only for something that is gone.
- The TUBA and NWJ bounds stay and are registered, so that they can be selected (R-03).
- The tutorial data come from the CRCNS data set hc-11, and a subset may stay in the repository
  (P-08).
- The plan lives in `plan/` on `dev`. Nothing is published, so no step keeps an old name alive.
- Each quantity is a public function of its own, with the arguments that it allows. `run` leaves
  the public surface, and plain MI is `nmi.mi(x, y)` (3 Dec 2026).
- The functions keep their full names, with `mi` as the one short word.
- A conditional quantity is a function of its own and takes the conditioning signal as `given=`.
- An argument that is passed to the wrong function stops the call, and the message names the
  right function.
- A call that trains many networks warns and runs.
- `mode` goes, together with the classes `Lag`, `Pairwise`, `Dimensionality` and `Precision`.
  `lag` and `pairwise` are arguments of the functions that allow them, and `dimensionality` and
  `precision` are functions of their own (3 Dec 2026, second answer).
- A window is always written by name.
- A group of settings that every function shares is always an object, as in
  `model=nmi.Model(...)` and `estimator=nmi.Estimator('smile')`. A string or a dict in its place
  stops the call (3 Dec 2026, third answer).
- A step that is off unless asked, `rigorous` or `permutation`, is `True` or an object.
- A quantity of two signals takes two signals. One signal with `pairwise` is the one exception.
- `bidirectional` of transfer entropy stays, under the name `both_directions`.
- `step_size` is always a distance in the unit of the window, and a new `step_fraction` writes
  the step as a fraction of the window.
- The names of the first audit are accepted wherever the owner raised no point. `names.md` marks
  them: they are the names whose first suggestion still stands.
- A name has up to four parts in one order: role, thing, unit, side. Every switch starts with a
  verb, and `use_` is one of five verbs. `names_grammar.py` tests the rules (4 Dec 2026, fourth
  answer).
- A setting has one name everywhere. `nmi.Split` says `split_method`, and the second names in
  `neural_mi/config.py` go.
- In a result, `estimate` is the value of the quantity that the user asked for, and `mi` is the
  MI of one network.
- `precision` becomes `coding_precision`, as the function and as the key of its result, and
  `CombinationWarning` becomes `DifferenceWarning`.
- Repeats are a setting of the run, `n_repeats=5`, in place of a grid over `run_id`.
- `offset_quantity` becomes `custom_quantity` (4 Dec 2026, fifth answer).
- Four settings move to the group that fits what they do. `save_best_model_path` and
  `track_train_mi` go to `nmi.Output`, the channel names go to `nmi.Processing`, and
  `warn_chunk_rows_below` goes to `nmi.Rigorous`.
- `nmi.Training` becomes two groups. `nmi.Training` keeps the 18 settings of the optimisation,
  and `nmi.Evaluation` contains the 23 settings that say how the estimate is read from a
  training run and checked. Every function takes eight groups.
- The procedure of `nmi.dimensionality` and its reference fit stay as they are. Its 17 names are
  the ones of `names.md`. Its ceiling threshold goes, and the function reads
  `warn_ceiling_fraction_above` of `nmi.Evaluation`. Its final message and its summary name the
  next smaller size that was fitted.
- The last blind reading of all names is done, and no name is read wrong by both readers. Every
  warning names its `warn_` setting with its group, because a reader of the bare name does not
  know the group.
- The options of an estimator are keywords of `nmi.Estimator`, as in
  `nmi.Estimator('ksg', n_neighbors=4)`. The setting `params` goes (4 Dec 2026, sixth
  answer).
- The value `'index'` of the channel split of `nmi.dimensionality` goes. A list in
  `first_side_channels` selects that split.
- `set_verbose` goes. `set_verbosity` takes its levels in lower case.
- The held-out shortfall keeps two settings with one definition. Both warn when the held-out
  value falls short of the training value by more than this share (4 Dec 2026, seventh answer).
- `'std'` is the one word for the transform that centres a channel and divides it by its
  standard deviation, in `channel_transform` and in `embedding_whitening_method`.
- `'temporal'` of the channel split becomes `'lagged'`. `'none'` is the word for "off",
  `'col_interleaved'` becomes `'column_interleaved'`, and the values of `curve_diagnosis` are
  written with an underscore.
- The encoder is three choices that do not depend on each other. `encoder` names the network,
  and a network of torchvision is one of its values, as in `encoder='resnet18'`.
  `use_pretrained_weights` loads pretrained weights and stops the call for an encoder that has
  none. `freeze_encoder` keeps any encoder fixed while a head is trained on top of it. Both
  switches are off by default, and a Y side with an encoder of its own has a `_y` form of each.
  The value `'pretrained_backbone'` and the setting `pytorch_predefined` go (4 Dec 2026, eighth
  answer, step A-11).
- The module with the transform classes is `nmi.transforms`, and the class `ZScore` becomes
  `Standardize`. The group `nmi.Preprocessing` and the argument `preprocessing=` stay.
- The classes of `nmi.models` that end in `Embedding` end in `Encoder`: `BaseEncoder`,
  `LRUEncoder`, `BranchedEncoder` and `TorchvisionEncoder` (4 Dec 2026, ninth answer).
- The plan is pushed once, when the planning is over.

The plan assumes these points, and the owner has not confirmed them yet. Each one names the steps
that change if the answer differs.

1. The library has one base inside the engine, and every public function is a wrapper of it
   (E-02, E-09). The owner rejected a third positional argument for the conditioning signal and
   the argument `quantity=`, and decided the frame of the public form on 3 Dec 2026 (see the
   list above). `mode` and the classes of the analyses go, and how a setting is passed is decided.
   The names are decided (`names.md`). The steps of phase A describe the decided form since
   4 Dec 2026.
2. A Gaussian estimator gives the cheap linear answer for every quantity and every analysis, on
   the same rows as the trained estimators. It can be selected like any estimator, and it can
   run beside a trained one in the same call. It replaces `plot_cross_correlation` (A-10).
3. `Results.best` keeps ranking by held-out MI, and gains a column for the gap between the
   training and the held-out value. It applies no rule of its own to configurations that the
   held-out rows cannot tell apart (A-07).
4. Each quantity keeps the column names that it has today (E-02).
5. The modules `run.py` and `logger.py` are renamed `engine.py` and `messages.py`, so that the
   package attributes `run` and `logger` no longer hide them (L-10, E-14). An earlier form of the
   plan divided `run.py` into `api.py` and `engine.py`. With the decided form the public
   functions are the ones of `quantities.py`, so `api.py` would contain nothing.

## Index of steps

**S. Safety net**
- [ ] S-01 Record the baseline of the test suite
- [ ] S-02 Add a characterisation snapshot of every mode and named function
- [ ] S-03 Add a test of the import layers
- [ ] S-04 Add a snapshot of the public surface
- [ ] S-05 Add a test that no signature repeats a default

**B. Wrong behaviours fixed on their own** (done in Part 1, with B-14 to B-21 and C-01 to C-05 of `plan/part1/fixes.md`)
- [x] B-01 Sort spike times before they are binned
- [x] B-02 Remove `sample_rate` from the settings of a spike stream
- [x] B-03 Validate `n_permutations`
- [x] B-04 Restore the cuDNN flags after a call
- [x] B-05 Copy a mutable default when it is applied
- [x] B-06 Let Python report an unknown argument of `run()`
- [x] B-07 Merge `scheduler_params` with the scheduler's own arguments
- [x] B-08 Refuse a list `hidden_dim` where an encoder or a decoder cannot use it
- [x] B-09 Build each decoder from the settings of its own side
- [x] B-10 Give `plot_embeddings` a `show` argument and `animate` a legend
- [x] B-11 Compute the directionality index in one place
- [x] B-12 Record with a test that a ladder trains the reverse direction for nothing
- [x] B-13 Say in the pages how `run(x, y)` differs from `instantaneous_mi(x, y)`

**X. Code that nothing reaches** (X-01 to X-07 and X-10 closed in Part 1)
- [x] X-01 Delete the corruption methods of the datasets and their copy of the data
- [x] X-02 Replace `SubsetView` by a tensor of indices
- [x] X-03 Delete the `device` argument of the datasets (closed without a change: the datasets read it)
- [x] X-04 Delete the arguments that nothing passes or reads (the `window_manager` argument stays until W-03)
- [x] X-05 Delete the functions and tables that nothing calls (`Estimator.to_base_params` and `utils._names` stay)
- [x] X-06 Delete the second way to save a network and the loader of its format
- [x] X-07 Delete the unreachable branches in the models
- [ ] X-08 Delete the two plots that nothing calls
- [ ] X-09 One switch for messages, and a warning for what needs attention
- [x] X-10 Correct the comments that name things that are gone
- [ ] X-11 Replace seaborn by matplotlib (optional)

**L. Moves and layers**
- [ ] L-01 One module for units
- [ ] L-02 The tensor helpers and the device helper leave `utils.py`
- [ ] L-03 The optimiser builder and the spectrum functions move to `training/`
- [ ] L-04 The critic factory and the network files move to `models/`
- [ ] L-05 Rows by offset move to `data/offsets.py`, and `utils.py` is deleted
- [ ] L-06 `augmentations.py` moves to `training/`
- [ ] L-07 The figures leave `results.py`
- [ ] L-08 The setting checks and the data reports leave `run.py`
- [ ] L-09 The data check leaves `preprocessing.py`
- [ ] L-10 `logger.py` becomes `messages.py`, and its three jobs separate
- [ ] L-11 One module for grids
- [ ] L-12 `device.py` moves next to the code that it times
- [ ] L-13 Remove the imports inside functions that only avoided a cycle

**R. Registries**
- [ ] R-01 Encoders
- [ ] R-02 Critics, optimisers, schedulers and activations
- [ ] R-03 Estimators
- [ ] R-04 Processors
- [ ] R-05 The small sets of names
- [ ] R-06 A test that the registries and the validator agree

**E. Engine**
- [ ] E-01 One function runs every list of tasks
- [ ] E-02 A quantity is declared once
- [ ] E-03 One function trains the terms of a quantity
- [ ] E-04 Transfer entropy trains from a row plan
- [ ] E-05 Every mode trains from a row plan (parts a to h)
- [ ] E-06 One fit of the ladder
- [ ] E-07 One ladder for every quantity
- [ ] E-08 The modifiers apply wherever they have a meaning
- [ ] E-09 `run()` takes the quantity, and the named functions call `run()`
- [ ] E-10 One preparation loop
- [ ] E-11 A result describes itself
- [ ] E-12 One call record
- [ ] E-13 A typed task record
- [ ] E-14 `run.py` becomes `engine.py`, and `modes.py` keeps the declaration only

**W. Window grid and data layer**
- [ ] W-01 One rule converts a duration to samples
- [ ] W-02 `create_dataset` reads the row plan
- [ ] W-03 Delete the second builder of windows
- [ ] W-04 One dataset class
- [ ] W-05 The windowers share their clock, their search and their encoder
- [ ] W-06 The spike processor declares its two forms
- [ ] W-07 The settings of a stream are resolved once
- [ ] W-08 One vocabulary for the kind of a stream
- [ ] W-09 The modules of `data/` in layers
- [ ] W-10 The augmentations read their defaults from the schema

**T. Trainer and task**
- [ ] T-01 The split helpers become functions
- [ ] T-02 `train()` takes the settings as one object
- [ ] T-03 Evaluation in blocks is one function
- [ ] T-04 The checkpoint keeper, the diagnosis and the embedding tracker leave `train()`
- [ ] T-05 Precision and dimensionality use public hooks of the trainer
- [ ] T-06 `run_training_task` becomes a short function
- [ ] T-07 Small repairs in the trainer and the critics
- [ ] T-08 The encoders share what they repeat

**A. Public API**
- [ ] A-01 `rigorous` is one argument of every quantity
- [ ] A-02 Each quantity is a function of its own
- [ ] A-03 `lag` and `pairwise` are arguments of the functions that allow them
- [ ] A-04 `permutation` is one argument
- [ ] A-05 `history_window` and `future_window` name every window in time
- [ ] A-06 `sweep_grid` works with every analysis, and `mode='sweep'` goes
- [ ] A-07 A result names its quantity, lists its keys and shows what separates its best configurations
- [ ] A-08 The public names of the package
- [ ] A-09 The generators return one form (optional)
- [ ] A-10 A Gaussian estimator gives the cheap linear answer
- [ ] A-11 An encoder is chosen, loaded and frozen by three settings (runs after N-08)
- [ ] A-12 `dimensionality` and `coding_precision` are functions of their own
- [ ] A-13 `run` and `mode` leave the public surface
- [ ] A-14 Repeats are a setting of the run

**N. Names**
- [ ] N-01 `nmi.Training` becomes two groups, and four settings move
- [ ] N-02 Every setting has one name, the name of `names.md`
- [ ] N-03 The values of a setting follow four rules
- [ ] N-04 The held-out shortfall has one definition
- [ ] N-05 The options of an estimator are keywords
- [ ] N-06 The keys of a result follow six rules
- [ ] N-07 The functions, the classes and the modules
- [ ] N-08 Every warning names its setting with its group

**P. Pages, packaging and release**
- [ ] P-01 Write the changelog of the first release
- [ ] P-02 Keep the version in one place
- [ ] P-03 Set the classifiers and test Python 3.13
- [ ] P-04 Check what the wheel and the source distribution contain
- [ ] P-05 Publish from a tag
- [ ] P-06 Make the README work on PyPI
- [ ] P-07 Move the roadmap out of the release
- [ ] P-08 Store the tutorial data as arrays, with their source
- [ ] P-09 Build the documentation site without warnings
- [ ] P-10 Limit the CI runs
- [ ] P-11 Cite the software
- [ ] P-12 Rewrite INTERNALS.md and TESTING.md for the new layout
- [ ] P-13 Rewrite USING.md around the functions, and run the tutorials again
- [ ] P-14 Remove this folder
