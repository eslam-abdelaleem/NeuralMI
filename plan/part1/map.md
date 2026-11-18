# Map of the library as it is

This page describes `neural_mi` at commit `52ab085`, before any fix of Part 1. It says what a call
does from its arguments to its result, and where two paths in the code do the same job. Line
numbers refer to that commit.

## What a user can call

| Entry | What it is |
|---|---|
| `nmi.run(x, y, mode=...)` | The one entry for ten modes: `estimate`, `sweep`, `rigorous`, `lag`, `precision`, `conditional`, `interaction`, `transfer`, `pairwise`, `dimensionality`. |
| twelve named functions | Quantities defined by offsets in time, such as `transfer_entropy`. Each builds its rows and calls `run()`. |
| `Results` | What every call returns: the tables `dataframe` and `runs`, `details`, `summary()`, `plot()`, `best()`, `save()`. |
| helpers | `extract_embeddings`, `data.create_dataset`, the generators with exact answers, the transforms of `preprocessing`, the plots of `visualize`. |

## The path of one call to `run()`

1. `run()` (run.py:638) checks the mode and turns each group of settings into its config class
   with `as_config` (806-821). It normalises the grid and warns about settings that nothing will
   read (`_warn_ineffective_settings`, `_check_grid`).
2. It flattens the configs into three dicts (838-924): `base_params` for the settings of the
   model, the training, the split and the output, `flat` for the arguments that `_run_flat`
   names, and `analysis_kwargs` for the mode's own settings.
3. It draws a seed when none is given (902-905) and calls `_run_flat` (933-934).
4. `_run_flat` (952) gives Y and W the processor of X when they have none (1057-1061) and seeds
   the global generators (1079-1085). When a key of the grid changes the rows, it runs itself
   once for each value and merges the parts (`_run_preparation_grid`, 1094-1095).
5. It puts about 40 named arguments back into `base_params` (1105-1180), validates them and
   fills the defaults from the schema (`ParameterValidator`, 1205-1207), applies the mode's own
   defaults (1211-1213) and validates the data (1239).
6. It applies the transforms and runs the data check (`preprocessing.prepare`, 1320-1325).
7. It builds the rows in one of five branches (1353-1448). The next section lists them.
8. The mode's `prepare` hook turns the call into the settings of its producer (1465-1481).
9. `modes.produce` (analysis/modes.py:899) runs the mode's producer, and
   `assemble.build_results` (run.py:1488) builds the `Results`.
10. With `permutation_test=True`, `permutation_nulls` runs the producer again on data in which
    X is moved in time, and `attach_nulls` adds the p-values (1494-1500).

## Where the rows come from

`_run_flat` hands the data to the tasks in one of five forms.

| Case | Lines | What reaches each task |
|---|---|---|
| `transfer` builds its own rows | 1353-1356 | The raw series. `_prepare_transfer` (modes.py:548) puts them on series one step wide, and `run_transfer_entropy` builds arrays by offset. |
| `conditional` and `interaction` read W | 1357-1378 | A `RowPlan` of X, W and Y. Each term selects its streams from it. |
| `lag`, or a processor with `shift_windows` | 1379-1397 | The raw arrays. Each task windows them itself with `RowPlan.of_pair`. |
| no processor | 1398-1416 | Tensors, the rows as given. |
| a processor and rows that do not shift | 1417-1448 | The windows, cut once from `RowPlan(streams).rows()`. |

A task (`run_training_task`, analysis/task.py:152) accepts four forms in turn: a `TermRows`, rows
with a stride phase, raw arrays with processor settings, and tensors (lines 182-224).

`RowPlan` (data/plan.py) cuts windows on one of three routes (lines 170-188). Rows that are built
already are taken as they are. Streams on a regular clock that start together are windowed by
sample number (the *unfold* route). Every other set of streams is put on one grid in time (the
*grid* route). `create_dataset` (data/handler.py:736) always uses the grid route, through a second
builder of windows.

## The ten modes

| Mode | Producer in `modes.py` | Procedure | What it trains | Result |
|---|---|---|---|---|
| `estimate` | `produce_single_network` (87) | `ParameterSweep.run` | one network | a training curve |
| `sweep` | the same | the same | one network per configuration and repeat | a table that `best()` ranks |
| `rigorous` | `produce_rigorous` (140) | `AnalysisWorkflow` (rigorous.py:690) | one network per chunk of the ladder, 55 by default | an extrapolation |
| `lag` | `produce_lag` (94) | `run_lag_analysis` (lag.py:16) | one network per lag and repeat | a curve over the lag |
| `conditional` | `produce_difference` (266) | `run_conditional_mi` | two networks per repeat | the two terms and their difference |
| `interaction` | the same | `run_interaction_information` | three networks per repeat | the three terms and their combination |
| `transfer` | the same | `run_transfer_entropy` | two networks per repeat, four with `bidirectional` | one or two directions |
| `pairwise` | `produce_pairwise` (324) | `run_pairwise_mi` | one network per pair of channels and repeat | a matrix |
| `dimensionality` | `produce_dimensionality` (364) | `run_dimensionality_analysis` | restarts at each embedding dimension of each split | a curve and a dimension |
| `precision` | `produce_precision` (414) | `run_precision_analysis` | one network, evaluated at every jitter | a curve over the jitter |

The three difference modes take `rigorous=True` on their config. They then use
`produce_difference_rigorous` (290) and a second ladder, `run_rigorous_scalar_analysis`
(rigorous.py:955).

## The twelve named functions

Each function is `I(A; B | C)` for the offsets below. `k` is the length of the past in steps.

| Function | A | B | C | Mode that it runs |
|---|---|---|---|---|
| `instantaneous_mi(x, y)` | X now | Y now | none | `estimate` |
| `active_information_storage(x, k, future_k=1)` | X past | X from now, `future_k` steps | none | `estimate` |
| `predictive_information(x, k)` | X past | X from now, `k` steps | none | `estimate` |
| `cross_predictive_information(x, y, k)` | X past | Y from now, `k` steps | none | `estimate` |
| `block_mi(x, y, window_size)` | a window of X | the same window of Y | none | `estimate`, with a windowed `Processing` |
| `transfer_entropy(x, y, history_window)` | X past | Y now | Y past | `transfer` |
| `conditional_transfer_entropy(x, y, w, history_window)` | X past | Y now | Y past and W past | `transfer` |
| `instantaneous_exchange(x, y, k)` | X now | Y now | X past and Y past | `conditional` |
| `directed_information_rate(x, y, k)` | X past and X now | Y now | Y past | `conditional` |
| `mi_rate(x, y, h, half_width)` | X from `-half_width` to `half_width` | Y now | Y past, `h` steps | `conditional` |
| `interaction_information(x, y, w)` | rows as given | | | `interaction` |
| `offset_quantity(data, spec)` | any offsets | | | `conditional` with a C, `estimate` without |

A grid makes `estimate` a `sweep`, and `rigorous=True` makes it `rigorous`. Eight functions build
their rows in `quantities._by_offsets` (quantities.py:321) and call `run()` on rows that are
built already. The two transfer functions call `run(mode='transfer')`, and `block_mi` and
`interaction_information` call `run()` directly.

## One network

`run_training_task` seeds itself from the call's seed, its repeat and its role (seeds.py). It
builds the dataset, infers the sizes of the inputs, builds the critic (`utils.build_critic`) and,
when asked, the decoders, and calls `Trainer.train` (training/trainer.py:242). The trainer splits
the rows, trains, and evaluates the held-out rows after every epoch. `training/epochs.py` chooses
the reported epoch from the held-out curve. The reported estimate is the value on the training
rows at that epoch (`train_mi`), and the held-out value at that epoch is `test_mi`. With
`estimator='ksg'` no network is trained, and the task returns the estimate on every row.

## Seams: where two paths do one job

The flow check of Part 1 ran both sides of each seam where it could. "Agree" means identical
numbers for the same seed.

| Seam | The two paths | State |
|---|---|---|
| Rows of transfer entropy | `mode='transfer'` and the offset path of the other time quantities | Agree, term by term. |
| A window's width in samples | the unfold route and the grid route | Disagree for a window that is not a whole number of samples (C-01). |
| `create_dataset` and `run()` | the second builder and `RowPlan` | Agree in width after C-01. The step and the coverage filter still differ (B-13 says so, Part 2 merges). |
| The ladder | `AnalysisWorkflow` and `run_rigorous_scalar_analysis` | Agree with exact values. Their warnings differ (C-03). |
| Running a list of tasks | five loops and two direct calls of `_run_parallel` | `lag` and `dimensionality` skip the choice of device (C-02). |
| The value of a difference | once in each `run_*` function, once in `modes._difference_rows` | Agree. The directionality index has two rules for NaN (B-11). |
| A grid over the rows | `run._run_preparation_grid`, `quantities._named_run`, a recursion in `_by_offsets` | Agree with separate calls. |
| `estimate` and `sweep` | one producer | Agree. |
| Conditional MI | the row plan and the offset path at offset 0 | Agree. |
| `lag` at 0, `pairwise` for one pair | against a plain estimate | Agree. |
| The settings of a call | flattened, then put back | The set of keys "set by the caller" contains 16 defaults. It has no visible effect (Part 2). |
| Units | five conversions | Agree. |
| The name of a result | the mode, and the recorded quantity | A named quantity is titled as conditional MI (C-04). |

## What was checked and what was not

- The test suite passes on CI for `dev` at this source.
- The flow check ran 42 checks and four follow-ups on continuous data. They cover 16 pairs of
  routes, every named function and mode against an exact value with KSG, four nulls, the ladder
  for three kinds of quantity, and trained estimates over six repeats. `flow_check/README.md`
  gives the table.
- The flow check did not cover spike or categorical data with known answers, `mode='precision'`,
  rows that shift, decoders or a GPU. For those the evidence is the suite and the audits in
  `plan/evidence/`.
