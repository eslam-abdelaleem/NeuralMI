# Map of the library as it is

This page describes `neural_mi` after Part 1, at commit `9470eda`. It says what a call does from
its arguments to its result, and where two paths in the code do the same job. Line numbers refer
to that commit. The last two sections say what Part 1 removed and what was checked.

## What a user can call

| Entry | What it is |
|---|---|
| `nmi.run(x, y, mode=...)` | The one entry for ten modes: `estimate`, `sweep`, `rigorous`, `lag`, `precision`, `conditional`, `interaction`, `transfer`, `pairwise`, `dimensionality`. |
| twelve named functions | Quantities defined by offsets in time, such as `transfer_entropy`. Each builds its rows and calls `run()`. |
| `Results` | What every call returns: the tables `dataframe` and `runs`, `details`, `summary()`, `plot()`, `best()`, `save()`. |
| helpers | `extract_embeddings`, `data.create_dataset`, the generators with exact answers, the transforms of `preprocessing`, the plots of `visualize`. |

## The path of one call to `run()`

1. `run()` (run.py:638) checks the mode and turns each group of settings into its config class
   with `as_config` (800-815). It warns about settings that nothing will read
   (`_warn_ineffective_settings`, 817) and normalises the grid (`_check_grid`, 819).
2. It flattens the configs into three dicts (832-921): `base_params` for the settings of the
   model, the training, the split and the output, `flat` for the arguments that `_run_flat`
   names, and `analysis_kwargs` for the mode's own settings.
3. It draws a seed when none is given (896-899) and calls `_run_flat` (927-928).
4. `_run_flat` (946) gives Y and W the processor of X when they have none (1053-1057) and seeds
   the global generators (1076-1080). When a key of the grid changes the rows, it runs itself
   once for each value and merges the parts (`_run_preparation_grid`, 1091-1092).
5. It puts about 40 named arguments back into `base_params` (1098-1177), validates them and
   fills the defaults from the schema (`ParameterValidator`, 1202-1204), applies the mode's own
   defaults (1208-1210) and validates the data (1236).
6. It applies the transforms and runs the data check (`preprocessing.prepare`, 1317-1322).
7. It builds the rows in one of five branches (1350-1450). The next section lists them.
8. The mode's `prepare` hook turns the call into the settings of its producer (1467-1483).
9. `modes.produce` (analysis/modes.py:899) runs the mode's producer, and
   `assemble.build_results` (run.py:1490) builds the `Results`.
10. With `permutation_test=True`, `permutation_nulls` runs the producer again on data in which
    X is moved in time, and `attach_nulls` adds the p-values (1496-1502).

## Where the rows come from

`_run_flat` hands the data to the tasks in one of five forms.

| Case | Lines | What reaches each task |
|---|---|---|
| `transfer` builds its own rows | 1350-1353 | The raw series. `_prepare_transfer` (modes.py:543) puts them on series one step wide, and `run_transfer_entropy` builds arrays by offset. |
| `conditional` and `interaction` read W | 1354-1375 | A `RowPlan` of X, W and Y. Each term selects its streams from it. |
| `lag`, or a processor with `shift_windows` | 1376-1399 | The raw arrays. Each task windows them itself with `RowPlan.of_pair`. |
| no processor | 1400-1418 | Tensors, the rows as given. |
| a processor and rows that do not shift | 1419-1450 | The windows, cut once from `RowPlan(streams).rows()`. |

A task (`run_training_task`, analysis/task.py:152) accepts four forms in turn: a `TermRows`, rows
with a stride phase, raw arrays with processor settings, and tensors (lines 182-224).

`RowPlan` (data/plan.py) cuts windows on one of three routes (lines 178-207). Rows that are built
already are taken as they are. Streams on a regular clock that start together and step together
are windowed by sample number (the *unfold* route). Every other set of streams is put on one grid
in time (the *grid* route). A plan with a spike stream, an irregular clock, clocks that start
apart, or streams whose whole-sample steps differ in time takes the grid route. A chunk of a
ladder keeps the route of the plan that it was cut from, so its rows are rows of that plan.

On both routes a window contains every sample stamped inside it. A window of 0.5 s at 25 Hz
therefore takes 13 samples on both.

`create_dataset` (data/handler.py:754) always uses the grid route, through a second builder of
windows.

A spike stream is its own clock. Its processor has two forms: without `bin_size` each window
contains the spike times, and with `bin_size` it contains counts. Each form reports the settings
of the other form when they are given, and both report a time vector.

## The ten modes

| Mode | Producer in `modes.py` | Procedure | What it trains | Result |
|---|---|---|---|---|
| `estimate` | `produce_single_network` (87) | `ParameterSweep.run` | one network | a training curve |
| `sweep` | the same | the same | one network per configuration and repeat | a table that `best()` ranks |
| `rigorous` | `produce_rigorous` (140) | `AnalysisWorkflow` (rigorous.py:694) | one network per chunk of the ladder, 55 by default | an extrapolation |
| `lag` | `produce_lag` (94) | `run_lag_analysis` (lag.py:17) | one network per lag and repeat | a curve over the lag |
| `conditional` | `produce_difference` (262) | `run_conditional_mi` | two networks per repeat | the two terms and their difference |
| `interaction` | the same | `run_interaction_information` | three networks per repeat | the three terms and their combination |
| `transfer` | the same | `run_transfer_entropy` (transfer.py:45) | two networks per repeat, four with `bidirectional` | one or two directions |
| `pairwise` | `produce_pairwise` (320) | `run_pairwise_mi` | one network per pair of channels and repeat | a matrix |
| `dimensionality` | `produce_dimensionality` (360) | `run_dimensionality_analysis` | restarts at each embedding dimension of each split | a curve and a dimension |
| `precision` | `produce_precision` (410) | `run_precision_analysis` | one network, evaluated at every jitter | a curve over the jitter |

The three difference modes take `rigorous=True` on their config. They then use
`produce_difference_rigorous` (286) and a second ladder, `run_rigorous_scalar_analysis`
(rigorous.py:959). The ladder of transfer entropy corrects the direction from X to Y only, and a
call that also asks for `bidirectional=True` is told so.

Every list of training tasks passes through `device.with_device` (device.py:43) before it runs.
This function chooses between the CPU and a GPU once for the list. The lists of `lag` and
`dimensionality` skipped it before C-02.

## The twelve named functions

Each function is `I(A; B | C)` for the offsets below. `k` is the length of the past in steps.

| Function | A | B | C | Mode that it runs |
|---|---|---|---|---|
| `instantaneous_mi(x, y)` | X now | Y now | none | `estimate` |
| `active_information_storage(x, k, future_k=1)` | X past | X from now, `future_k` steps | none | `estimate` |
| `predictive_information(x, k)` | X past | X from now, `k` steps | none | `estimate` |
| `cross_predictive_information(x, y, k)` | X past | Y from now, `k` steps | none | `estimate` |
| `block_mi(x, y, window_size)` | a window of X | the same window of Y | none | `estimate`, with a windowed `Processing` |
| `transfer_entropy(x, y, history_window, prediction_horizon=1)` | X past | Y from now, `prediction_horizon` steps | Y past | `transfer` |
| `conditional_transfer_entropy(x, y, w, history_window, prediction_horizon=1)` | X past | Y from now, `prediction_horizon` steps | Y past and W past | `transfer` |
| `instantaneous_exchange(x, y, k)` | X now | Y now | X past and Y past | `conditional` |
| `directed_information_rate(x, y, k)` | X past and X now | Y now | Y past | `conditional` |
| `mi_rate(x, y, h, half_width)` | X from `-half_width` to `half_width` | Y now | Y past, `h` steps | `conditional` |
| `interaction_information(x, y, w)` | rows as given | | | `interaction` |
| `offset_quantity(data, spec)` | any offsets | | | `conditional` with a C, `estimate` without |

A grid makes `estimate` a `sweep`, and `rigorous=True` makes it `rigorous`. Eight functions build
their rows in `quantities._by_offsets` (quantities.py:321) and call `run()` on rows that are
built already. The two transfer functions call `run(mode='transfer')`, and `block_mi` and
`interaction_information` call `run()` directly.

A named function records its name on the result. `summary()` prints it, and a plot of the
components gives it in the title when it differs from the label of the mode.

## One network

`run_training_task` seeds itself from the call's seed, its repeat and its role (seeds.py). It
builds the dataset, infers the sizes of the inputs, builds the critic (`utils.build_critic`) and,
when asked, one decoder per side from the settings of that side, and calls `Trainer.train`
(training/trainer.py:247). The trainer splits the rows, keeps the rows of each partition as a
sorted tensor of indices, trains, and evaluates the held-out rows after every epoch.
`training/epochs.py` chooses the reported epoch from the held-out curve. The reported estimate is
the value on the training rows at that epoch (`train_mi`), and the held-out value at that epoch is
`test_mi`. With `estimator='ksg'` no network is trained, and the task returns the estimate on
every row. `plot()` draws such an estimate as one bar.

`Training(save_best_model_path=...)` saves every trained network in one format, a file with the
weights and the settings that rebuild the critic. `extract_embeddings` reads that format and
refuses any other file.

## Seams: where two paths do one job

The flow check of Part 1 ran both sides of each seam where it could. "Agree" means identical
numbers for the same seed. The last column gives the state after Part 1.

| Seam | The two paths | State |
|---|---|---|
| Rows of transfer entropy | `mode='transfer'` and the offset path of the other time quantities | Agree, term by term. |
| A window's width in samples | the unfold route and the grid route | Agree since C-01. |
| A chunk and its parent | the rows of a chunk of a ladder and the rows of the whole plan | Agree since C-05. A chunk is cut by the route of its parent. |
| `create_dataset` and `run()` | the second builder and `RowPlan` | Agree in width. The step and the rule that drops a window at the end can still differ, and the pages say so (B-13). Part 2 merges the builders. |
| The ladder | `AnalysisWorkflow` and `run_rigorous_scalar_analysis` | Agree with exact values. Since C-03 they also count the gammas and warn alike. Two ladders remain (Part 2). |
| Running a list of tasks | five loops and two direct calls of `_run_parallel` | Every one chooses the device through `with_device` since C-02. The loops remain (Part 2). |
| The value of a difference | once in each `run_*` function, once in `modes._difference_rows` | Agree. The directionality index comes from one function since B-11. |
| A grid over the rows | `run._run_preparation_grid`, `quantities._named_run`, a recursion in `_by_offsets` | Agree with separate calls. |
| `estimate` and `sweep` | one producer | Agree. |
| Conditional MI | the row plan and the offset path at offset 0 | Agree. |
| `lag` at 0, `pairwise` for one pair | against a plain estimate | Agree. |
| The settings of a call | flattened, then put back | The set of keys "set by the caller" contains 16 defaults. It has no visible effect (Part 2). |
| The lowering of `Estimator` | `Estimator.to_base_params`, and two keys that `run.py` builds by hand | Agree. Only a test reads the method (Part 2). |
| Units | five conversions | Agree. |
| The name of a result | the mode, and the recorded quantity | A named quantity is titled with its name since C-04. |
| The two forms of the spike processor | spike times, and counts with `bin_size` | Both read `n_seconds` (B-16). Each reports what it does not read (B-17, B-20). |
| The decoders of the two sides | the settings of X, and the settings of Y | Each decoder follows the encoder of its own side since B-09. |

## What Part 1 removed

Nothing in the package reached the code below. It is gone with its tests.

- The corruption methods of the datasets (`apply_noise`, `apply_precision`, `reset`) and the
  second copy of the data that each dataset kept for them. `mode='precision'` calls `corrupt()`
  on tensors, as before.
- `SubsetView` and `data/views.py`.
- The arguments that nothing passed or read, such as `windows_in_task` of `ParameterSweep.run`,
  `std_cols` of the assembly, and the `**kwargs` of four functions.
- `assemble.expand` and `ESTIMATOR_DEFAULTS`.
- The second way to save a network (a bare state dict) and the branch of the loader for it.
- Three unreachable branches in the critics and in the encoder of pretrained backbones.

Three things that the plan named as dead are still there, because a test or a setting reaches
them: the `device` argument of the datasets (it places the data with `data_device='auto'`), the
`window_manager` argument of the temporal datasets, and `Estimator.to_base_params`.

## What was checked and what was not

- The test suite without the slow tests passes at this commit. `README.md` gives the count.
- The flow check ran 42 checks and four follow-ups on continuous data before Part 1. They cover
  16 pairs of routes, every named function and mode against an exact value with KSG, four nulls,
  the ladder for three kinds of quantity, and trained estimates over six repeats.
  `flow_check/README.md` gives the table. The checks are now the test file `tests/test_flow.py`.
- A guard of 49 small public calls with fixed seeds was run before and after the steps from B-07
  on. Every number of every result was the same to the last digit. The calls cover every mode,
  the three kinds of stream, shifting windows, decoders, permutation tests and two workers.
- Each step was reviewed twice after it was made, and the reviews ran the settings that its tests
  did not run. Examples are decoders with a pair X, the two ladders on short ranges of gamma,
  and the choice of device with a faked GPU.
- No check ran on a real GPU, because the machine of the sittings has none. Spike and categorical
  data with known answers and `mode='precision'` are covered by the suite only.
