# Phase E: one path from a call to its result

This phase is the centre of the plan. It starts from an engine in which each mode reaches the
trainer in its own way. It ends with the path that `plan/part2/README.md` describes: one row plan,
one declaration of each quantity, one function that trains the terms, one runner, one ladder, one
preparation loop and one call record.

The steps are ordered so that each one removes a copy while the public API stays as it is. Phase A
changes the API afterwards, to the form that the owner decided on 3 and 4 Dec 2026. A step that
this form touches carries a paragraph **After the decided form**. Every step is checked with the characterisation snapshot of S-02. A
step says under **Numbers** where a number may change, and such a step is merged only once the
change is understood and written in its commit message.

Three terms are used throughout. A *row plan* is the `RowPlan` of `data/plan.py`: every stream of
a call on one grid of rows. A *term* is one estimate `I(X side; Y side)`, made by one trained
network or by one KSG estimate. A *rung* is the estimate of a quantity on one chunk of the rows
at one value of gamma, and the rungs of one configuration and repeat form its *ladder*.

### E-01 One function runs every list of tasks

**After Part 1.** Step C-02 of Part 1 fixed two of the differences that the Why names. `lag` and
`dimensionality` now choose the device through `with_device` (lag.py:119, dimensionality.py:314),
and `lag.py:117` gives `ParameterSweep` its data, so the memory warning fires.
`tests/test_device.py:116` and `:135` test both. What remains is the loop in five places with three
borrowers, and the device that is timed again for each term and each chunk (sweep.py:198). The test
of the memory warning for `mode='lag'` exists, and the sentence on a GPU in Numbers no longer
applies.

**Why.** The loop that runs tasks in sequence or in a pool is written five times
(analysis/sweep.py:102-150, analysis/rigorous.py:791-803 and 1102-1118,
analysis/pairwise.py:100-127, analysis/permutation.py:275-281). `lag.py:117-119` and
`dimensionality.py:304-314` borrow a private method of `ParameterSweep` instead, and
`quantities.py:221` uses `parallel.dispatch_tasks`. The copies differ. The two borrowed calls skip
the choice of device, so `mode='lag'` and `mode='dimensionality'` train on the CPU whenever `device`
is unset, even on a machine with a GPU. `lag.py` builds `ParameterSweep(x_data=None, ...)`, so the
memory warning of sweep.py:118-142 never fires for it. The device is timed again for each term and
each chunk.

**Change.**
1. Add `analysis/runner.py`.

   ```python
   def run_tasks(tasks, worker, *, n_workers=1, desc='', show_progress=True, device=None):
       """Run worker(task) for every task and return the results in the order of the tasks."""
   ```
   It chooses the device once per call and reuses the choice, gives the memory warning from the
   data of the tasks, runs in sequence or in `worker_pool`, captures the workers' warnings with
   `CapturedTask` and `released`, and shows one progress bar.
2. Put the rule for nested loops in one function of the same module. The outermost loop with
   more than one item gets the workers, and the loops inside it run in sequence.
3. Switch each of the eight places to `run_tasks`, one commit per place.
4. Fold `analysis/device.py` into the runner.

**Tests.** Update `tests/test_device.py`, `tests/test_parallel.py` and `tests/test_sweep.py`. Add
a test that `mode='lag'` with 22 tasks and `dataset_device='auto'` gives the memory warning. Add
a test, with the accelerator patched, that the device is chosen once in a conditional call and
once in a lag call.

**Numbers.** They are unchanged on a CPU. On a machine with a GPU, `lag` and `dimensionality`
may now train on it, as the other modes do.

**Done when.** `grep -rn "worker_pool(" neural_mi/` shows only `runner.py` and `parallel.py`.

**As executed.** Eight commits, one for each place. `run_tasks` takes no argument `device`. A list without a `worker` holds training tasks, and the runner gives them the device of the call. `one_call` keeps the device that the first trainings of a call chose. `run()` opens it. The outermost `run_tasks` opens it too. A conditional call and a lag call therefore each time the device once. The runner applies the rule for nested lists itself (`workers_for`). Every caller passes the `n_workers` of the call, and a list inside a task of a list with several tasks runs in sequence. A list of one task leaves the workers to the list inside it, as `_dispatch_pairs` did for one pair. A pool has at most one worker for each task. `parallel.dispatch_tasks` had no caller after the last commit, so it went in E-01 instead of E-10. Its tests became tests of `run_tasks`. The warning for an empty grid stays in `ParameterSweep`. The memory warning moved into the runner.

### E-02 A quantity is declared once

**After Part 1.** The two strings of Done when also appear in `analysis/assemble.py:54-55`. That
module reads the names from the registry as well, or the check allows it.

**Why.** What a quantity is, is written in several places. For conditional MI the terms are in
`MODES['conditional']` (analysis/modes.py:814-820, the fields `terms`, `components`, `symbol`,
`title` and `label`), in `run_conditional_mi` (analysis/conditional.py:65-70) and in
`_cmi_rigorous_scalar` (conditional.py:94). Interaction information and transfer entropy repeat
the pattern, and the reverse direction of transfer entropy is a separate constant
(`_TRANSFER_REVERSE`, modes.py:51-52). A quantity at chosen times is spread further. Its offsets
are in a `_spec_*` function (quantities.py:400-445) or in `te_spec`. The bounds of its windows
and its warning for an empty conditioning group are in its wrapper. Whether it is a rate is in
`preprocessing.RATE_QUANTITIES` (preprocessing.py:41-42), and the name of its result is a
`sweep_mode` argument.

**Change.**
1. Add `analysis/quantity.py` with two records.

   ```python
   @dataclass(frozen=True)
   class Term:
       key: str                  # its column in result.runs, such as 'mi_xw_y'
       sign: int                 # +1 or -1 in the combination
       x: Tuple[str, ...]        # the plan's streams on the X side
       y: str = 'y'
       label: str = ''           # its name in messages, such as 'X,W;Y'

   @dataclass(frozen=True)
   class QuantityKind:
       name: str
       symbol: str
       terms: Tuple[Term, ...]
       signed: bool = False              # the value may be negative
       title: str = ''
       joint: Optional[str] = None       # the key of the term that contains every variable
       parameters: Mapping[str, dict] = field(default_factory=dict)   # name -> type, bounds, default
       offsets: Optional[Callable[..., dict]] = None   # parameters -> the spec of A, B and C
       rate: bool = False                # a time transform leaves it unchanged
       reverse: Optional[str] = None     # the kind that measures the other direction
   ```
2. Keep one registry `QUANTITIES` from name to `QuantityKind`. It declares `mi`, `conditional`
   and `interaction` for chosen signals, and one kind for each named quantity at chosen times,
   with the offsets that its `_spec_*` function gives today.
3. Add the public request `Quantity(name, **parameters)`. It names a kind and gives values for
   its parameters, and one function resolves it against the registry.
4. Keep every key, sign and label as it is today, so that no column of a result changes. Keep
   the order of the streams of each joint term: conditional MI reads `('x', 'w')`
   (conditional.py:66) and interaction information reads `('w', 'x')` (interaction.py:94). The
   second stream of the pair is the conditioning set of its difference, and KSG reads the pair
   in that order (task.py:145-147).
5. Move to the same module the functions that combine terms: `amplification_factor`,
   `warn_combination`, `rung`, `combined_spread`, `term_values`, `combine_terms` and
   `_refuse_different_rows` (analysis/sweep.py:204-537), and `directionality_index` of B-11.
6. Give `Mode` one field for the kind in place of `terms`, `signed`, `label`, `symbol`,
   `components` and `title`. Derive `_DIFFERENCES`, `_SIGNED` and `_QUANTITY_NAMES`
   (modes.py:894-896) and `RATE_QUANTITIES` from the registry.

**Tests.** Update `tests/test_mode_registry.py`, `tests/test_combining_terms.py`,
`tests/test_amplification_factor.py` and `tests/test_paired_terms.py`. Add a test that the
offsets of each kind equal what its `_spec_*` function returns today.

**Done when.** Inside `neural_mi/analysis/`, the strings `'mi_xw_y'` and `'i_xypast_yfuture'`
appear only in `quantity.py`.

**As executed.** `QuantityKind` has two fields more than the plan lists. `label` is the name of the quantity in messages. `Mode` held it before. `shows_terms` says that the figure and the summary show the terms beside the quantity, as they do for conditional MI and interaction information. Transfer entropy draws both directions instead. `joint_term` and `components` follow from the terms, and `Term.raw` gives the key of the task results of a term. `Quantity` is not a public name, because the owner decided on 3 Dec 2026 that each quantity is a function of its own and E-09 keeps `quantity` an argument that no page documents. `RATE_QUANTITIES` stays in `preprocessing.py`, and `QuantityKind.rate` reads it. `preprocessing.py` sits two layers below the registry and names the rate quantities in a message. The list names public functions, and two of them, `transfer_entropy` and `conditional_transfer_entropy`, compute the kind `transfer_entropy`. The other direction of transfer entropy is the kind `transfer_entropy_reverse`. The kind `offset_quantity` takes its offsets as its parameter `spec`. A kind whose offsets can give a group C declares the terms of conditional MI. A mode without a quantity of its own estimates plain MI, so `_QUANTITY_NAMES` reads `QUANTITIES['mi']` for it. The message of conditional MI named its joint term `XW;Y` and the message of interaction information `X,W;Y`. Both now use `X,W;Y`, the name that the figures and MESSAGES.md use. The test is `tests/test_quantity.py`.

### E-03 One function trains the terms of a quantity

**Why.** Three functions train the terms of a difference. `_joint_marginal_difference`
(analysis/sweep.py:539-642) trains two terms with two `ParameterSweep` runs.
`_train_single_term` (analysis/interaction.py:27-44) trains the third term of interaction
information. `ParameterSweep.run` trains the one term of plain MI. Each quantity then computes
its value twice: once inside `run_conditional_mi`, `run_interaction_information` or
`run_transfer_entropy`, and again in `modes._difference_rows` (modes.py:199-232). Only the
second value is used.

**Change.**
1. Add `analysis/estimate.py`.

   ```python
   def estimate_terms(plan, quantity, params, grid=None, n_workers=1):
       """Train every term of `quantity` on the rows of `plan`, for every point of `grid`.
       Return the task results by term key, in the order of the grid."""
   ```
   It builds one task for each term and each grid point with
   `TermRows(plan, Roles(term.x, term.y))`, labels each network with its term, and runs all the
   tasks in one call of `run_tasks`. It takes over the grid handling of
   `ParameterSweep._prepare_tasks` (sweep.py:153-194).
2. Make `produce_difference` (modes.py:262-283) call `estimate_terms` and combine once. Move the
   log line and the call of `warn_combination` (sweep.py:626-641) into the producer, with their
   texts unchanged, so that each warning is still given once.
3. Replace `_cmi_rigorous_scalar` and `_ii_rigorous_scalar` by one module-level function that
   calls `estimate_terms` and `rung` for a quantity passed as an argument.
4. Delete `_joint_marginal_difference`, `_train_single_term`, `run_conditional_mi`,
   `run_interaction_information`, `modes._call_difference`, `_conditional_terms`,
   `_interaction_terms` and the field `Mode.run_terms`. The files `conditional.py` and
   `interaction.py` go.

**Tests.** The deleted functions are named 26 times in six test files
(`tests/test_combining_terms.py`, `test_conditional.py`, `test_interaction.py`,
`test_permutation.py`, `test_quantities.py`, `test_sweep.py`). Rewrite those tests against
`estimate_terms` with `combine_terms`, or through `run()`.

**Numbers.** They should not change. The terms of a repeat keep their role and their repeat
seed (seeds.py, task.py:120-123), so the order in which they train does not matter. The snapshot
confirms it.

**Done when.**
`grep -rn "_joint_marginal_difference\|run_conditional_mi\|run_interaction_information" neural_mi/`
shows nothing.

**As executed.** Transfer entropy passes arrays to `_joint_marginal_difference`. It reaches a row plan only in E-04. The step therefore covers conditional MI and interaction information. `_joint_marginal_difference`, the field `Mode.run_terms` and `_transfer_terms` stay for transfer entropy until E-04 deletes them, so the search of **Done when** finds `_joint_marginal_difference` until then. `estimate.py` holds `grid_tasks`, the grid handling of `ParameterSweep._prepare_tasks`. The sweep now calls it. The producer and the rung share its `combine_results` and `report_combination`. The rung of the ladder is `terms_rung`, and the ladder passes it the name of the quantity in `extra_kwargs`. The terms train in the order of their kind, the joint term first. `tests/test_custom_critic.py` records the order in which the critics are built, so its expected order changed. The log line of a combination has one form for every quantity. The tests of the deleted functions call `estimate_terms` and `combine_results` instead, and the test of the null of conditional transfer entropy watches `run_transfer_entropy`.

### E-04 Transfer entropy trains from a row plan

**After Part 1.** `run_transfer_entropy` has two callers, `modes._transfer_terms` (modes.py:639) and
`transfer._te_rigorous_scalar` (transfer.py:255). In item 1, the new field and the method
`geometry()` (data/plan.py:163) cannot share one name, so the field gets its own.

**Why.** `run_transfer_entropy` builds its arrays with `build_rows(series, te_spec(...))` and passes
the X side of the joint term as a tuple of arrays, with `joint_streams` and `marginal_streams`
naming the streams behind each part (analysis/transfer.py:162-175 and 204-205). The eight other time
quantities build the same groups and pass them through a row plan (quantities.py:384-388). The
library contains two constructions of one thing.

**Change.**
1. Give `RowPlan` three optional fields for rows that are built already: `geometry` (a
   `RowGeometry`), `phases` (the stride phases, held today under `PHASES_KEY` in `base_params`)
   and `kinds` (each stream's kind for input scaling, held today in `_stream_kinds` and
   `_term_streams`). `RowPlan.geometry()` returns the first. `RowPlan.build()` attaches the
   shifter that `try_build_row_phase_dataset` builds today (task.py:191). The task reads the
   kinds from the plan (task.py:297-298).
2. Add `plan_by_offsets(series, spec, stride, shift, kinds)` to `data/offsets.py`. It calls
   `build_rows` and returns the plan of the three groups under the names `x` (group A), `y`
   (group B) and `w` (group C).
3. Make `run_transfer_entropy` build that plan and call `estimate_terms` with the kind `transfer_entropy`.
   For `bidirectional=True` it builds a second plan from `te_spec(source='y', target='x')` and
   trains the reverse quantity on it.
4. Delete `joint_streams`, `marginal_streams`, `_term_streams` and the tuple branch of
   `ParameterSweep.__init__` (sweep.py:89-100).

**Tests.** Update `tests/test_transfer.py`, `tests/test_conditional_transfer_rigorous.py` and
`tests/test_input_scaling.py`.

**Numbers.** Establish first. For streams of one kind, both constructions hold the same rows in
the same order, so the numbers should not change. A conditioning group that mixes kinds, such as
a continuous Y with a binned W, is scaled part by part today and as one mixed group on the plan
path (quantities.py:367-371). Run both on one such case and record the outcome.

**Done when.** `grep -rn "_term_streams\|joint_streams" neural_mi/` shows nothing.

**As executed.** The field of the geometry is `row_geometry`, and `RowPlan.geometry()` returns it first. The plan also has `phases` and `kinds`, and `materialize`, `cut` and `replace` keep all three. `RowPlan.build` keeps one row in every phase with a `RowPhaseShifter`. Only transfer entropy gives its plan phases in this step. The conditional quantities at chosen times reach the engine as rows built already. Their plan gets phases in E-09. `run_transfer_entropy` still writes the geometry and the phases into `base_params` as well, because the data check, the count of samples and the permutation test read them there until E-09. A task of a plan with kinds decides the scaling of each stream from them. `_prepare_transfer` takes the kind of each series from the processors of the call, as `run()` does. `_joint_marginal_difference` had no other caller, so it went in this step. The field `Mode.run_terms` and `_transfer_terms` stay until E-09 moves the building of rows by offset into the engine. Established: with a continuous Y and a binned spike W, `conditional_transfer_entropy` gives 0.067927 bits before and after the step, the same to every digit (`plan/part2/established/e04_mixed_conditioning.py`). The old route left a part made of the histories of Y and W unscaled when their scalings differed. The new route gives the group the kind `'mixed'`. A group of that kind stays unscaled.

*Correction of 28 Dec 2026.* An encoder scales each signal of such a group by itself after the step F-170 of `7_audit_before_release.md`. The kind `'mixed'` is gone.

### E-05 Every mode trains from a row plan

**After Part 1.** For part h, `RowPlan.of_pair` has a caller at analysis/rigorous.py:622 and
`count_rows` at analysis/dimensionality.py:86. The flag `'preprocessed'` is also set at
run.py:1503-1526 and allowed at validation.py:321-322. The 15 mentions of `ParameterSweep` in the
tests are in `tests/test_sweep.py` (9), `test_safety.py` (3), `test_combining_terms.py` (2) and
`test_reproducibility.py` (1).

**Why.** `_run_flat` builds the rows in five branches (run.py:1440-1540), and
`run_training_task` accepts four forms of data (analysis/task.py:182-224). Only conditional MI
and interaction information use the plan. Each branch repeats the same bookkeeping: the
`'preprocessed'` flags (run.py:1497-1504 and 1519-1526), the retention keys (1456-1458 and
1534-1536) and the geometry (1460 and 1528). One branch counts the rows outside the plan
(`_deferred_window_count`, run.py:1613-1644).

**Change.** At the end, `_run_flat` builds one `RowPlan` for every mode, calls `materialize()`
when the rows do not shift, and every task receives `TermRows(plan, PAIR)`. Each part below is
one commit.

a. **Estimate and sweep.** `produce_single_network` (modes.py:87-91) calls
   `estimate_terms` with the kind `mi`. Check with the snapshot each of the three forms that it
   replaces: rows given already (run.py:1490-1508), rows cut once in `run()` (1509-1540) and rows
   cut in each task (1466-1489).

b. **The ladder of plain MI.** `_Chunker` already cuts a plan (analysis/rigorous.py:592-692).
   Pass the plan, so that `AnalysisWorkflow._prepare_tasks` always builds
   `TermRows(cut, PAIR)`, as it does today only when the cut is a plan (lines 855-856).

c. **Lag.** `run_lag_analysis` shifts the raw arrays with `_shift_data` and every task windows
   them (analysis/lag.py:88-119). Build one plan per lag from the shifted streams and leave it
   unbuilt, so that each task cuts its rows in its own process as today. Truncate for
   `equalize_n` (lag.py:95-105) before the plan is built.

d. **Pairwise.** `_slice_channel` (analysis/pairwise.py:45-56) slices raw lists, raw arrays and
   built rows. Add `select_channels(stream, indices)` to `data/` and build one plan of two
   streams per pair. Put the tasks of every pair and repeat in one list for `run_tasks`. This
   replaces `_dispatch_pairs` (pairwise.py:100-127) and the two copied branches for the self and
   the cross map (lines 199-274).

e. **Dimensionality.** Establish first what the mode receives when `shift_windows` is on
   (run.py:1466). `_halves` (analysis/dimensionality.py:146-262) splits built rows into two
   views. Wrap each pair of views in a plan of rows given already, and replace the private calls
   of `ParameterSweep` (dimensionality.py:304-314) by `estimate_terms`.

f. **Precision.** `run_precision_analysis` trains one network and then evaluates it on corrupted
   rows (analysis/precision.py). Give the baseline task `TermRows(plan.materialize(), PAIR)`. The
   corruption keeps reading the rows of the trained dataset.

g. **The permutation test.** `shift_x` already moves X inside a plan
   (analysis/permutation.py:186-193). Its branches for a bare tensor and for a spike list remain
   only as the helpers that move the data of one stream. `_window_rows` (permutation.py:132-163)
   reads the size of a block from `plan.geometry()` and the plan's phases.

h. **Delete what the old forms needed.** Delete the branches of `run_training_task` for data
   that is not a `TermRows` (task.py:187-224) with the dataset cache (task.py:51-98),
   `RowPlan.of_pair` and `count_rows`, the size inference in `ParameterSweep.__init__`
   (sweep.py:77-100) and `AnalysisWorkflow.__init__` (rigorous.py:717-723), the `'preprocessed'`
   flags and their readers (sweep.py:165-168, modes.py:595-597, permutation.py:152), the
   retention keys in `base_params`, `_deferred_window_count`, `Mode.windows_in_task`, and the
   class `ParameterSweep`.

**Tests.** `ParameterSweep` is named 15 times in four test files. Update them, with
`tests/test_sweep.py`, `test_workflow_internals.py`, `test_pairwise.py`, `test_dimensionality.py`,
`test_precision.py`, `test_permutation.py` and `test_plan.py`.

**Numbers.** Each part must leave the snapshot unchanged. Report a part that cannot, with the
cause, before it is merged.

**Done when.**
`grep -n "create_dataset\|of_pair\|try_build_row_phase_dataset" neural_mi/analysis/task.py` shows
nothing, and the part of `_run_flat` that builds rows has one branch.

**As executed.** Nine commits: one for each part, with part h in two. `estimate.pair_plan` builds the plan of a pair from any form of data, and the producers of parts a, b, c, e and f read it. Part e builds the tasks of every view with `estimate.grid_tasks` and runs them in one list, because the role of a fit depends on its `embedding_dim`. Part f builds the plan of the precision baseline before the task only when its rows do not shift. The precision mode supports `shift_windows`. Its corruption reads the rows at offset 0 that the trainer keeps. Part g moves the data of one stream with one helper, `_move_stream`, and `_window_rows` reads the geometry and the phases of a plan. Part h1 builds one plan in `_run_flat` for every mode but transfer entropy, so that part has one branch for the plan and one for transfer entropy. E-09 removes the second. The lag analysis shifts the raw streams itself, so its plan stays unbuilt. `Mode.windows_in_task` and `_deferred_window_count` therefore stay until E-10 moves the lag into the preparation loop. A plan that is built keeps the geometry of its parent. Part h1 also fixes a fault: the plan of the conditional quantities at chosen times had no phases, so a stride that thins shifting rows had no effect. `mi_rate` with `stride=3` and `shift_windows=True` trained on 897 rows before and on 299 after (`plan/part2/established/e05_conditional_stride_phases.py`). Part h2 deletes the forms of the plan's list. The warning "No tasks to run" went with `ParameterSweep`, because `run()` refuses an empty grid value before any task exists. Its entry in `reference/MESSAGES.md` went too. Transfer entropy marks the series that it prepares by clearing their processors, in place of the `'preprocessed'` flag. The test of the size inference of the ladder went with the inference, and `tests/test_cnn2d.py` checks the inference of the task.

### E-06 One fit of the ladder

**Why.** The fit that extrapolates a ladder is written twice, in `_post_process_and_correct`
(analysis/rigorous.py:464-585) and inline in `run_rigorous_scalar_analysis` (lines 1137-1223). Step
C-03 of Part 1 made the two copies agree on two points. Both count the distinct gammas that are
left, through `_unfittable_ladder` (rigorous.py:193), and both warn through `_warn_few_gamma_points`
when too few are left (lines 515 and 1175). Four differences remain. The inline copy computes no
diagnostics for each gamma. The texts of the warnings differ. On too few points the first copy logs
an error and drops the configuration (582-583), and the second falls back to every gamma
(1152-1168). When no rung has a value the first raises `TrainingError` (line 475) and the second
`InsufficientDataError` (line 1131). The defaults of the fit are literals in three places
(rigorous.py:810-815 and 968-974, modes.py:461-467).

**Change.**
1. Write one function in `rigorous.py`.

   ```python
   def fit_ladder(ladder: pd.DataFrame, settings: Mapping[str, Any], where: str) -> Dict[str, Any]:
       """Fit the rungs of one configuration and repeat, and return the fit with its diagnostics."""
   ```
   It calls `_drop_rungs`, `_unfittable_ladder`, `_find_linear_region`, `_extrapolate_mi`,
   `_compute_fit_diagnostics` and `_compute_per_gamma_diagnostics`, as both copies do.
2. Give the four differences one behaviour. Compute the diagnostics for each gamma in every case. On
   too few points return a fit that is marked unreliable, and raise `InsufficientDataError` only
   when no rung has a value.
3. Add one schema `RIGOROUS_SETTINGS` to `defaults.py` with the content of `modes._FIT`,
   `gamma_range` and `temporal_chunking`. `fit_ladder` reads its settings from the resolved
   mapping, and no signature repeats a default.
4. Keep `per_gamma_train_mi_spread`, `per_gamma_ceiling_mi` and `per_gamma_saturation` in the
   result, under `details[config_id]`. They are computed today (rigorous.py:403-461) and then
   dropped by `modes._FIT_KEYS` (modes.py:43-49), although the docstring of `_Chunker` points
   the reader to them.
5. Use one set of warning texts, with `where` naming the call.

**Tests.** Update `tests/test_rigorous_diagnostics.py`, `tests/test_workflow_internals.py` and
`tests/test_conditional_transfer_rigorous.py`. Add a test that the same short ladder gives the
same warning and the same flags for plain MI and for conditional MI.

**Pages.** `reference/MESSAGES.md` has two families of headings for the fit. They become one.

**Numbers.** A fit is unchanged where the two copies agreed. A ladder with too few gammas now
returns an unreliable fit in every case.

**Done when.** `_extrapolate_mi` is called from one function.

**As executed.** `fit_ladder` takes the resolved settings and the beginning of its messages, `where`. `mode='rigorous'` passes `Fit for` and the values of the grid, and the ladder of a difference passes `Rigorous fit (rigorous=True)`, so the two ladders give one text after that beginning. The fit turns the values of gamma that it uses into plain integers. `RIGOROUS_SETTINGS` holds eight settings: the six of `modes._FIT`, `gamma_range` with its default `range(1, 11)` and `temporal_chunking`. The schema of the mode `rigorous` reads all eight, and the drift test reads the default of `gamma_range` there. `_post_process_and_correct` stays as the loop over the configurations of the ladder of plain MI until E-07 deletes it. `_drop_rungs` and `_compute_fit_diagnostics` keep their default arguments. The list of S-05 tags them E-12. `fit_ladder` passes them every value. `details[config_id]` keeps the diagnostics of each value of gamma by repeat, with the spread and the ceiling in the units of the call. The snapshot was written again. The cases `rigorous`, `rigorous_windows`, `conditional_rigorous`, `transfer_rigorous` and `named_transfer_entropy_rigorous` gained the column `saturated_gammas` of `runs`, an empty list in each. Every other number of every case is the same. The test that a short ladder warns alike in both ladders compares the text after the beginning.

### E-07 One ladder for every quantity

**Why.** `AnalysisWorkflow` (analysis/rigorous.py:694-871) builds one flat list of tasks for
every configuration of plain MI. `run_rigorous_scalar_analysis` (lines 959-1223) builds one
ladder per configuration and repeat for a difference quantity, runs the chunks in a pool, and
trains the terms of a rung in sequence inside a worker. Only `_Chunker` is shared.

**Change.**
1. Write one function.

   ```python
   def ladder(plan, quantity, params, grid, settings, n_workers=1) -> List[Dict[str, Any]]:
       """One fit for every configuration and repeat of `grid`."""
   ```
   For every configuration, repeat, gamma and chunk, it cuts the plan with `_Chunker.cut` and
   builds the tasks of the rung's terms with the role `gamma{g}chunk{c}`. Both copies use this
   role today (rigorous.py:860 and 1096). All the tasks go through one call of `run_tasks`.
2. Combine the terms of each rung with `combine_terms` and `rung`. `rung` keeps the rule that a
   rung whose joint term did not resolve is left out of the fit (sweep.py:348-368).
3. Fit each ladder with `fit_ladder`.
4. Merge `produce_rigorous` and `produce_difference_rigorous` (modes.py:140-165 and 286-317)
   into one producer.
5. Delete `AnalysisWorkflow`, `run_rigorous_analysis`, `run_rigorous_scalar_analysis`,
   `_run_scalar_fn_task`, `_post_process_and_correct`, the scalar function of E-03,
   `_te_rigorous_scalar` and `Mode.rigorous_scalar`. Rename `rigorous.py` to `ladder.py`.

**Tests.** The old entry points are named 37 times in eight test files. Rewrite those tests
against `ladder` and `fit_ladder`.

**Numbers.** Plain MI and the quantities on a plan keep their chunks, roles and seeds, so their
numbers should not change, and the snapshot confirms it. The ladder of transfer entropy changes.
Today it cuts the series and builds the histories inside each chunk (rigorous.py:1081-1097).
After E-04 it cuts the built rows, as the eight other time quantities already do, so each chunk
keeps the rows at its edges.

**Done when.** `grep -rn "AnalysisWorkflow\|run_rigorous_" neural_mi/` shows nothing.

**As executed.** `ladder` takes `n_workers=None`. The runner counts an unset number of workers as one. The test of S-05 refuses a literal default of 1, because it repeats a default of a schema. For each configuration and repeat it returns the values of the grid, the fit, `chunking_mode`, `n_tasks_created` and `rungs`, the table that the fit read. `modes.produce_ladder` is the producer of `mode='rigorous'` and of the three difference quantities with `rigorous=True`. For transfer entropy it builds the plan of the histories with `transfer.transfer_plan`. `run_transfer_entropy` uses the same function until E-09 deletes both. A training that raises an error now stops the call, as in every other mode. The ladder of a difference used to catch the error of a chunk inside the scalar function of its rung. That function is gone. A term that fails without an error makes its rung NaN. `fit_ladder` counts such a rung in `zero_rungs` for every quantity. `ladder` raises `InsufficientDataError` when no rung of the call has a value. Every message of a fit begins with `_fit_label`, so the beginning `Rigorous fit (rigorous=True)` is gone. `n_tasks_created` counts the rungs of one configuration and repeat. The check `Rigorous analysis expected ... tasks` could not fail, because the ladder builds every rung by construction. It is gone with its entry in MESSAGES.md. The entry of the warning about a chunk whose estimate failed is gone too. `rung_of` combines the terms of a rung without the warnings of a combination, as the scalar function did. `details[config_id]['trainings']` keeps one row for each rung. That row is the network for plain MI and the combined value under the component `combined` for a quantity of several terms. The snapshot was written again. Only `transfer_rigorous` and `named_transfer_entropy_rigorous` changed. In both cases the rung at gamma 1 keeps its value. The rungs at gamma 2 and 3 change. `zero_rungs` and `unresolved_rungs` change with them. `mi` stays NaN in both cases.

### E-08 The modifiers apply wherever they have a meaning

**After the decided form.** `mode` goes, and `lag` and `pairwise` are arguments of the public
functions (A-03). This step stays a step of the engine and keeps the public API of today. Three
things change in it.
- A lag shifts the rows, so E-10 treats `lag` as a key of the grid. The row `lag` of the table
  below then says which quantities accept a lag.
- Phase A turns the table into the signatures. A public function lists `lag`, `pairwise`,
  `rigorous` or `permutation` only where the table says yes (A-03, A-12).
- A lag together with pairs of channels must run, as in
  `transfer_entropy(spikes, history_window=5, pairwise=True, lag=[0, 1, 2])`. Add this cell to
  the ones to establish.

**Why.** The rigorous correction is a mode for plain MI and a field of three configs for the
difference quantities. `modes._difference` branches on it (modes.py:749-753), and three
functions prepare its settings in two ways (`_prepare_rigorous`, `_rigorous_terms` and
`_scalar_rigorous_kwargs`, modes.py:473-536). What may be combined with what is spread over
seven fields of `Mode` (`table`, `needs_grid`, `one_network`, `permutation`, `embeddings`,
`rows_differ` and `needs_y`), over `_check_requests` in `run.py` and over refusals inside the
wrappers. Several of those refusals exist only because a call is expensive, and principle 2 of
`plan/part2/README.md` says that cost is announced and never refused.

**Change.**
1. The engine resolves the settings of the correction once, for every analysis, into
   `ctx['rigorous']`. The value is `None` or the resolved `RIGOROUS_SETTINGS`.
2. Add one function `estimates(plan, kind, params, grid, ctx)` that returns the rows of a plain
   estimate or of a ladder. Every procedure that makes estimates calls it: the plain estimate,
   `lag` for each lag and `pairwise` for each pair. The correction and the grid then reach these
   analyses through one function, and none of them needs a branch of its own.
3. Make every analysis loop over the configurations of a grid in the same way. `precision`
   refuses a grid today (modes.py:806-808). It then runs once for each configuration.
4. Keep one table beside `MODES` that says, for each analysis, whether it accepts a quantity
   with several terms, a grid, the rigorous correction, the permutation test and returned
   embeddings. An entry is `True`, or it is marked as refused with a reason. One function reads
   the table and raises with the reason. It replaces the seven fields of `Mode` and the
   scattered checks.
5. Fill the table by principle 2. The table below is the starting point. Establish each entry marked
   "check" before you write it. The value of a quantity such as transfer entropy depends on the
   order of its two signals. In the fourteenth answer (4 Dec 2026) the owner decided which orders of
   a pair `pairwise` estimates for such a quantity (`plan/part2/README.md`, "Two directions and
   `pairwise`", answer A). The analysis estimates each pair once, from the channel with the smaller
   index to the other one. It mirrors no matrix of such a quantity. A list of pairs is estimated as
   it is written. The public switch `both_directions` asks for the other half of the matrix. A-03
   adds the switch. Establish the entry with one order of each pair. With a lag other than 0, plain
   MI between two channels depends on their order as well. The entry (j, i) at the lag L is the
   entry (i, j) at the lag -L, so a call with `pairwise` and a lag can mirror the matrix only at the
   lag 0.

   | Analysis | Several terms | Grid | Rigorous | Permutation |
   |---|---|---|---|---|
   | `estimate` | yes | yes | yes | yes |
   | `lag` | yes, X moves against Y and W (check) | yes | yes, one ladder per lag | yes |
   | `pairwise` | yes, W stays whole (check) | yes | yes, one ladder per pair | yes |
   | `dimensionality` | refused: it reads the embeddings of one critic | yes | refused: no ladder is defined for its curve | refused: its curve has no null |
   | `precision` | refused: it evaluates one frozen critic | yes | refused: no ladder is defined for its curve | refused: its curve has no null |

6. Lift the refusals that only protect the user from a cost: two lists of windows in `mi_rate`
   (quantities.py:875-881), the permutation test together with the correction (run.py:422-427),
   and `Rigorous(temporal_chunking=...)` for a difference quantity (quantities.py:87-92). Keep
   the refusals of what cannot be done, such as custom split indices for rows that the library
   builds (quantities.py:160-169) and a stream of built rows beside a windowed one
   (data/plan.py:48-58).
7. Extend `_announce_call` (run.py:528-559) so that it states the number of networks that the
   call will train, for every combination. The number includes the runs of a permutation test.
   Turn the message into a warning above a number that is a setting. The owner decided the
   name `warn_networks_above` and the default 100 on 4 Dec 2026, in the thirteenth answer. In
   the fourteenth answer the owner agreed that it is an argument of every function beside
   `n_workers`, because it is a setting of the run. `plan/part2/names_readings.jsonl` and
   `SHARED` in `call_forms.py` contain the setting.
8. Give each direction of transfer entropy its own ladder, and remove the mark of B-12.
9. `Results._is_rigorous` (results.py:517) reads the recorded modifier. The figures of the lag
   curve and of the pairwise map draw the error of the fit when the modifier is on.

**Tests.** Add one snapshot case for each cell of the table that says yes and has none today:
`lag` and `pairwise` with the correction (`gamma_range=range(1, 4)`), `lag` and `pairwise` with
a conditioning stream, and `precision` with a grid. Add one test per refused cell that checks
the reason. Update the table check in `tests/test_mode_registry.py`.

**Pages.** The table of `reference/USING.md` that lists what each mode accepts is generated from
the new table. Add the new warning to `reference/MESSAGES.md`.

**Done when.** `ctx['rigorous']` is written in one place, no producer has a rigorous twin, and
`grep -n "one_network\|needs_grid" neural_mi/analysis/modes.py` shows nothing.

**As executed.** The step ran in five parts with one commit each (h1 to h5). `estimates` takes a list of parts instead of one plan. A part holds a plan, the parameters of its tasks, the values of the axis of its analysis and, for transfer entropy, the plan of the reverse direction. The trainings of every lag or pair then go to the runner in one list. `ctx['quantity']` is resolved once beside `ctx['rigorous']`. `rigorous=Rigorous(...)` asks for the correction in every mode whose analysis accepts it. A call that also sets `rigorous=True` on the config of its quantity stops. A quantity config beside `mode='lag'` or `mode='pairwise'` is not read yet, because E-09 gives `run()` the quantity of a call. The engine already makes those estimates. `plan/part2/established/e08_lag_and_pairs_of_a_difference.py` establishes the two cells marked "check" through the engine, and `tests/test_modifiers.py` tests them. Their two snapshot cases wait for E-09. The cell of a lag together with pairs waits for E-10, because a call of today has one mode and E-10 makes the lag a key of the grid. The table has eight columns. Repeats, a call without Y and custom split indices joined the five of the step, because the fields `needs_y` and `rows_differ` and the refusal of repeats in `mode='precision'` went into it. `mode='dimensionality'` takes its repeats from its restarts in the table and no longer through `sets_itself`. A quantity of several terms and the correction refuse returned embeddings in every analysis. The correction and transfer entropy refuse custom split indices. A refusal says that the request is not available for the mode and gives the reason of the table. The refusal of the permutation test still names the modes that do test. The named quantities of several terms pass their `Rigorous(...)` whole to `run()`, so `_difference_fit` and `_FIT_FIELDS` went here and not in E-09. `mi_rate` with a list for both windows loops over `h` and merges the parts with `merge_results` until E-10. The reverse direction of transfer entropy reports `te_yx`, `te_yx_error` and `te_yx_is_reliable`. Its rungs are the component `combined_yx`. `warn_networks_above` is an argument of `run()` beside `n_workers`. The named quantities pass it on. A named quantity that runs one call for each value of a window counts each call apart until E-10. `run_lag_analysis` and `run_pairwise_mi` are gone. No number of the 60 cases of the snapshot changed. Three cases joined it (`lag_rigorous`, `pairwise_rigorous` and `precision_grid`).

### E-09 `run()` takes the quantity, and the named functions call `run()`

**After the decided form.** The owner rejected the public argument `quantity=` and decided on
3 Dec 2026 that each quantity is a function of its own. The engine part of this step stands.
`run()` is the entry of the engine in this phase. It stays public until A-13. Read item 1 as an
argument of that entry. The public functions set it, and no page documents it. A-02 adds `mi`
and `conditional_mi` on top of this step.

**Why.** A quantity at chosen times reaches the engine through a side door.
`quantities._by_offsets` builds the rows itself and then calls `run()` on rows that are built
already. It passes their geometry, stride phases and stream kinds through three private
arguments of the public function (run.py:768-770). It also repeats decisions that `run()` makes:
the input scaling (quantities.py:352-371), the split of the grid (332-345) and the paths of
saved networks (138-150). `transfer_entropy` calls `run(mode='transfer')` instead, and the hook
of that mode (modes.py:543-624) prepares the streams in a second way. The two families of
quantities differ only in how a row is built, so one function can serve both.

**Change.**
1. Give `run()` the argument `quantity`. It takes a name or a `Quantity` (E-02). Left unset, it
   is `mi`, or `conditional` when a third stream is given.
2. Move the building of rows by offset into the engine, as the second case of one function
   that builds the plan of a call. When the kind has offsets, the function puts the streams on
   series one step wide (`_series`, quantities.py:232-260), prepares and checks them
   (`_prepared_series`, 285-295), and calls `plan_by_offsets` (E-04) with the kind's `stride`.
   Otherwise it builds the plan from the signals, as E-05 left it. `RATE_QUANTITIES` already
   lists both transfer functions (preprocessing.py:41-42), so the `rate` flag of the transfer
   hook (modes.py:586-590) is kept.
3. Let the first argument of `run()` be a mapping from stream names to arrays, for a kind whose
   offsets name its own streams. `offset_quantity` passes one today.
4. Reduce each named function to a wrapper that builds a `Quantity` and calls `run()`. The
   validation of its windows and its warning for an empty conditioning group
   (`_warn_if_unconditioned`, quantities.py:311-318) move to the kind's declaration.
5. `transfer_entropy` and `conditional_transfer_entropy` use the kind `transfer_entropy`. Its
   offsets are `te_spec`, and `bidirectional` trains the reverse kind on the same series.
6. Delete `quantities._by_offsets`, `_named`, `_named_run`, `_call`, `_task`,
   `_rigorous_settings`, `_difference_fit` and `_FIT_FIELDS`, `modes._prepare_transfer`,
   `_transfer_terms` and `_to_2d`, `run_transfer_entropy`, `Mode.builds_own_rows`, and the
   arguments `_rows`, `_row_phases` and `_stream_kinds` of `run()` and `_run_flat` with the code
   that reads them (run.py:1010-1016, 1311-1313, 1387-1391).
7. Keep `mode='transfer'`, `mode='conditional'` and `mode='interaction'` as names that set the
   quantity, until A-02 removes them.
8. `block_mi` keeps building its rows through the processors, so it stays a call of `run()`
   with a windowed `Processing`.

**Tests.** Update `tests/test_quantities.py`, `test_quantities_sweep.py`, `test_transfer.py`,
`test_known_answers.py` and `test_oracle.py`. Add a test that each named function and the
matching call of `run()` with a `Quantity` return the same result.

**Numbers.** They are unchanged for the eight functions that are on the offset path today. For
transfer entropy they follow from E-04.

**Done when.** `grep -n "_row_phases\|_stream_kinds" neural_mi/run.py` shows nothing, and no
function of `quantities.py` is longer than about 15 lines.

**As executed.** `run()` takes `_quantity` as a name or a `Quantity`. The leading underscore marks an argument that the library passes to itself, so the docs test asks no page to document it, as the note above says. A call decides from its quantity whether it reads W, so `run({'x': x, 'y': y, 'w': w}, mode='lag', _quantity='conditional')` reaches the cell of E-08 for a lag of a quantity of several terms. The two snapshot cases that E-08 left for this step (`lag_conditional` and `pairwise_conditional`) joined the snapshot in a second commit. A mapping in place of `x_data` gives the streams by name for every quantity, so `interaction_information` and `conditional_transfer_entropy` pass X, Y and W in one mapping. When the mode names a single estimate of plain MI (`estimate`, `sweep` or `rigorous`), the quantity sets the mode. A quantity of several terms runs the mode of its terms. A quantity of one term runs `rigorous` with the correction, `sweep` with a grid and `estimate` otherwise. The snapshot records these modes, so they stay as the named functions gave them. A mode that names its own quantity refuses another one. The rows by offset are built in `modes.prepare_offsets`. `_run_flat` calls it once the call is resolved. `estimate.offsets_plan` builds them beside `pair_plan`. The data check of transfer entropy now counts and reads the rows built, as it does for the other quantities at chosen times. A list for a window that the kind needs runs as a key of the grid through `_run_preparation_grid`, so this step already does item 2 of E-10 for the named functions. A window that has a default (`future_k`, `prediction_horizon`) takes one value, as before. A parameter given to the function and in `sweep_grid` is still refused. Custom split indices are refused for rows built by offset unless every offset is 0 and the stride is 1. A trial of a permutation test moves X in the plan of the call and trains no reverse direction, because only the direction from X to Y gets a null. A directory in `save_best_model_path` becomes a stem named after the quantity of the call, as the named functions named it. `_difference_fit` and `_FIT_FIELDS` went in E-08. No number of the snapshot changed.

### E-10 One preparation loop

**After the decided form.** `lag` is an argument of four public functions at the end (A-03), and
a list of lags is a key of the grid. Add `lag` to the keys that change the rows. For each value
the loop gives the lag to every stream but X and builds the plan. The plan reads each stream on
its own clock, at the start of each window plus the lag of the stream. Step F-24 of
`6_audit_fixes.md` put this reading in place of the shift of the arrays of `analysis/lag.py`
on 14 Dec 2026. The loop of `analysis/lag.py` then uses this one mechanism, and the mode `'lag'` is a name
for it until A-03. Establish first what `equalize_n` does to the rows of each lag, and keep the
behaviour of its default. The owner decided on 4 Dec 2026, in the thirteenth answer, that the
cut becomes an option of every sweep that changes the number of rows. Build it into the loop
of this step. With the option on, every combination of the keys that change the rows keeps as
many rows as the combination with the fewest rows has. Each one keeps its first rows, as a lag
does today (analysis/lag.py). The option stays `Lag(equalize_n=...)` in the public API until
A-03 makes it the argument `equalize_rows` of every function (decided in the fourteenth
answer), so A-03 adds the test of the option with a grid over a window. Add a test that
`mode='lag'` and `sweep_grid={'lag': [...]}` give the same numbers.

**Why.** A grid key that changes the rows needs one preparation per value. This loop is written
three times. `run._preparation_grid` and `_run_preparation_grid` (run.py:499-520 and 561-598)
handle the settings of a processor. `quantities._named_run` (quantities.py:194-226) handles a
function's own window, with `parallel.dispatch_tasks` and `merge_results`. A recursion in
`_by_offsets` (quantities.py:332-345) handles the first kind inside the second. A user also
cannot put a window of a quantity in `sweep_grid`. The wrapper refuses it and asks for a list
in its own argument (quantities.py:200-204).

**Change.**
1. Add `run_preparations(call)` to the engine. It sorts the keys of the grid into three groups:
   a parameter of the call's quantity, a setting that changes the rows
   (`defaults.PREPARATION_SETTINGS`), and every other setting. For each combination of the first
   two groups it builds the plan and runs the analysis on the remaining grid. It merges the
   parts with `assemble.merge_results`.
2. Accept a parameter of the quantity as a key of `sweep_grid`. A wrapper that receives a list
   for one of its windows passes it on as such a key, so the two spellings are one mechanism.
3. Use the rule of E-01 for the workers. Establish first what `_run_preparation_grid` does
   today, and keep one behaviour.
4. Label the saved networks in one place (today `_with_save_path` at quantities.py:138-150 and
   `with_model_labels`).
5. Delete the three copies and `parallel.dispatch_tasks`.

**Tests.** Update `tests/test_grid_contract.py`, `tests/test_quantities_sweep.py` and
`tests/test_run.py`. Add a test that `sweep_grid={'history_window': [1, 2]}` and
`history_window=[1, 2]` give the same result.

**Done when.** `merge_results` is called from one place.

**As executed.** E-09 had removed the copies of the loop in `quantities.py`, and E-01 had removed `parallel.dispatch_tasks`. The loop is `_run_preparation_grid`, and `run_preparations` would be a second name for it, so it keeps its name. It runs the parts in sequence. The tasks of each part get the workers by the rule of E-01, as before. The lag is a key of this loop. `_lagged_streams` shifts the streams of the call for each lag with `analysis.lag._shift_streams`, the function that `mode='lag'` uses through `lag_plans`. `Lag(equalize_n=True)` cuts every lag to the first rows of the lag with the fewest, in both paths. The option keeps its name until A-03 makes it `equalize_rows`. `mode='lag'` keeps its producer, because its result has the lag as an axis within each configuration. A grid over `lag` makes the lag a configuration. `tests/test_run.py` checks that both give the same numbers. `mode='transfer'` builds its quantity from its config (`_config_quantity`). A window that the quantity needs may come from the grid alone (`_with_grid_windows`). `tests/test_quantities_sweep.py` checks that both spellings give the same result. The grid is now checked once the quantity of the call is known. The labels of a part go into `_model_labels` instead of the path of the saved networks.

### E-11 A result describes itself

**After the decided form.** A result records no mode at the end (A-13). `view` is where the
choice of the figure and of the summary is stored, so this step needs no change. A-07 says what
the choice follows once `mode` is gone.

**Why.** `Results` looks up `MODES` to learn how to draw and summarise itself (results.py:160, 219,
236, 514 and 600, through imports inside functions), and `MODES` contains the drawing
functions (modes.py:35-38). The analysis package therefore imports the figures, and the results
import the analysis package. A result loaded from disk depends on the registry of the version
that loads it. A `mi_rate` result is drawn with the bars "I(X,W;Y)" and "I(W;Y)", the labels of the
conditional mode. Step C-04 of Part 1 added the name of the quantity to its title.

**Change.**
1. Give `Results` one field `view`, a plain dict that `build_results` writes. It contains the names
   of the figure, the summary and the overlay, the quantity's name, symbol and title, the keys
   and labels of its terms, the axis keys, and the flags that `Mode` contains today (`signed`,
   `extrapolates`, `ranks`, `own_figure`, `draws_per_config`, `groups_by_axis`,
   `axis_is_networks`).
2. Keep one table from figure name to function in `visualize/figures.py` and one from summary
   name to function in `results.py`. `Results._spec` (results.py:512) and the five lookups read
   `self.view`.
3. `Mode` contains the three names instead of the functions, and `modes.py` imports nothing from
   `results` or `visualize`.
4. Give transfer entropy a summary function of its own, in place of the columns that
   `Results.summary` names itself (results.py:723-727). Make `animate.py` read the axis names
   from `view`.
5. Store the rungs that a fit left out in `details` when the result is built, and remove the
   import of `analysis.rigorous.rungs_left_out` from `visualize/plot.py:384`.
6. `save`, `load`, `to_dict` and `to_json` carry `view`.

**Tests.** Update `tests/test_mode_registry.py`, `tests/test_results.py`,
`tests/test_visualize.py` and `tests/results_factory.py`. Add a test that a `mi_rate` result
names itself and its terms. Add a test, in a subprocess, that a saved result is loaded and drawn
without `neural_mi.analysis` in `sys.modules`.

**Done when.** `grep -rn "neural_mi.analysis" neural_mi/results.py neural_mi/visualize/` shows
nothing.

**As executed.** `modes.view_of(mode, kind, rigorous)` builds the view from the declaration of the mode and the quantity that the call estimated. `_run_flat` passes it to `build_results`, and `merge_results` takes the view of the first part. The flag `extrapolates` holds for a mode that extrapolates and for every call with the correction, so `Results._is_rigorous` reads only the view. With the correction a single estimate names the figure of its ladder, and a mode with an axis keeps its figure, as before. The terms of the view are those that the figure and the summary show (`QuantityKind.components`), so transfer entropy lists none. The quantity of the view is the kind that the call estimated. A `mi_rate` call with `h=0` estimates plain MI, so its view names `mi`. The line `quantity` of the summary still prints `params['quantity']`. That is the name that the call asked for. It can be the name of a function such as `conditional_transfer_entropy`. The four quantities at chosen times of several terms got their terms, symbol and title from the formulas of their docstrings. A `Term` compares without its label, so these quantities still find the mode of conditional MI. The refusal of `best` names `mode='sweep'` as text, because `results.py` reads no registry. The two lines of transfer entropy now come after the other lines of the summary. `animate.py` named no table of modes. It passes the values of the axis to `Results._one_network`. That method reads the names of the axis from the view. `Results._repeat_view` became `Results._one_network`, and the argument of each figure function became `panel`, so that `view` names one thing. Item 5 stores the rungs left out as the column `left_out` of `details[config_id]['trainings']`. The snapshot records every column of that table, so the column joined seven cases of the snapshot although this step has no **Numbers** field. No value of the snapshot changed. In these seven small cases every rung of each ladder is left out.

### E-12 One call record

**After the decided form.** `mode` leaves the public API in A-13. The field `mode` of the record
then contains the name of the procedure, written by the public function that was called.
`mode_settings` contains the arguments of `dimensionality` or of `coding_precision` (A-12).

**Why.** `run()` flattens the configs into three dicts (run.py:935-1021). `_run_flat` takes about
80 named arguments (1045-1128) and puts about 40 of them back into `base_params` with `_inject`
(1201-1276). Its signature repeats schema defaults as literals, so the set of keys that the
caller set (run.py:1300) wrongly contains 16 keys. `ParameterValidator` receives `locals()` (line
1301), and the hooks of the modes read a namespace of 40 fields (1557-1572). A mode's settings
are defined four times: in its config class, in `MODES[mode].settings`, in the signature of
`_run_flat` and in the signature of its analysis function.

**Change.**
1. Add the record to the engine.

   ```python
   @dataclass
   class Call:
       mode: str
       quantity: Any                        # the resolved kind with its parameters
       settings: Dict[str, Any]             # every base setting, resolved
       set_by_caller: FrozenSet[str]        # the keys given in a config or in the grid
       mode_settings: Dict[str, Any]        # the mode's own settings, resolved
       rigorous: Optional[Dict[str, Any]]
       permutation: Optional[Dict[str, Any]]
       grid: Dict[str, list]
       streams: Dict[str, Any]              # for each stream: processor, parameters, clock
       preprocessing: Optional[Preprocessing]
       labels: Dict[str, Any]
       n_workers: int
       seed: int
       verbose: Optional[bool]
       show_progress: bool
       device: Optional[str]
   ```
2. One function `resolve_call(...)` builds the record from the arguments of `run()`. It reads each config
   through one method `settings()`. The method returns the fields that are set, under their
   schema names, and replaces `to_base_params`, `to_kwargs`, `to_analysis_kwargs`,
   `to_w_kwargs` and `to_labels` (config.py).
3. `ParameterValidator` validates the record. `apply_defaults` fills `settings` from
   `BASE_PARAMS_SCHEMA` and `mode_settings` from `MODES[mode].settings`. `Mode.overrides`
   receives `settings` and `set_by_caller`.
4. The hooks and the producers read the record. Delete the namespace, `_inject`,
   `_ENGINE_PARAMS` (run.py:1604-1609), the named arguments of `_run_flat` and the second copy
   of the code that sets the log level (run.py:1161-1173, since `call_verbosity` at line 927
   already does it).
5. Remove every literal default that the test of S-05 lists. Each analysis function receives its
   resolved settings. This covers `precision.py:45-47`, `dimensionality.py:428-445` and the dead
   fallbacks at `modes.py:477-483`.

**Tests.** `_run_flat` is called 7 times in `tests/test_run_config_api.py`,
`tests/test_schema_defaults.py` and `tests/test_settings_are_read.py`. Rewrite those tests
against `resolve_call`. Add a test that `set_by_caller` contains exactly the keys that the caller
gave.

**Pages.** `reference/INTERNALS.md` describes `_run_flat` in six places.

**Done when.** `_run_flat` does not exist and the allowlist of S-05 is empty.

**As executed.** The step ran in three parts with one commit each (h1 to h3). Part h1 gave every analysis function its resolved settings. `defaults.resolved` resolves a schema, and `modes.mode_settings` resolves the settings of a mode. Part h2 gave each config the method `settings()`. `Mode.reads_w` went in that part, because the quantity of a call says whether it reads W. Part h3 built the record. The record keeps the quantity in three fields: the kind, the values of its parameters and whether the call named it (`quantity_named`). The result records the quantity only in that case or for a quantity defined by time offsets, as before. The record also has two fields that the plan does not list: `warn_networks_above` and `grid_part`. `streams` keeps the data of each stream beside its processor, its settings and its clock. `mode_settings` leaves out the settings of the rigorous correction. Those are in `rigorous`. `resolve_call` runs inside the verbosity of the call, so its log lines follow `verbose`. The engine consists of `_run` and `_estimate`. A part of a preparation grid is a copy of the record (`dataclasses.replace`). `prepare_offsets` returns the plan with the ctx instead of writing it into the namespace. The hooks of `lag` and `precision` no longer refuse a missing setting themselves. `ParameterValidator` refuses every missing required setting of a mode with one message. The check of the rigorous settings runs on `call.rigorous` for every call with the correction, so `mode='rigorous'` names no check of its own. The params of a result record the resolved settings of the mode, with ranges and arrays as lists. They record the settings of the fit only with the correction. `defaults.base_settings` fills base settings from the schema for `apply_defaults` and for the tests that call an analysis directly. Two findings changed code beyond the plan. `Results.best` read `top_se` from the top level of the params, where no call records it, so it always used the default. It now reads the settings of the call (`results._top_se`), and `tests/test_sweep_best.py` checks it on a real sweep. The test `test_engine_defaults_match_the_schema` compared the signature of `_run_flat` with the schema. A test that `set_by_caller` holds exactly the keys that the caller gave replaces it. No number of the snapshot changed.

### E-13 A typed task record

**Why.** A task is the tuple `(x, y, params, run_id)`. Its `params` contains the settings together
with keys that are not settings: `_role`, `_difference_term`, `_model_labels`, `_keep_trained`,
the geometry of the rows, and the sizes `input_dim_x` and `n_channels_x` that the task writes
itself (analysis/task.py:252-282). The schema lists some of these beside the user's settings
(defaults.py:155-170).

**Change.**
1. Add a record `Task` with the fields `rows`, `settings`, `role`, `run_id`, `labels`, `term`
   and `keep_trained`.
2. `run_training_task(task)` reads these fields, and the sizes become local values that it
   passes to `build_critic`.
3. Remove the internal keys from `BASE_PARAMS_SCHEMA` and the underscore keys from `params`.

**Tests.** `run_training_task` is named 22 times in six test files. Update them.

**Done when.** `grep -rn "'_role'\|'_difference_term'\|'_keep_trained'" neural_mi/` shows nothing.

**As executed.** `Task` has the seven fields of the plan and `time_steps`. That field marks the timing of a device (`runner.choose_device`). `run_id` is the repeat of the task, and the seeds of the task read it. The label that the tuple carried for the log is gone. `make_task` builds a task from the params of a producer. The labels of the saved file stay a key of those params while the producers compose them (`models.io.with_model_labels`), and `make_task` moves them into `Task.labels`. The sizes of the inputs are local values of the task. The task passes them to `build_critic` and `save_network` beside the settings, with `difference_term`. That plain name is now the mark of a term in the factory and in a saved network. The schema lost `input_dim_x`, `input_dim_y`, `n_channels_x` and `n_channels_y`. The result of a task no longer carries the sizes, the mark of a term and the labels. No table of a result read them (`assemble.NETWORK_KEYS`). Two keys with an underscore stay in the settings: `_row_phases` and `_scaled_streams`. The engine records them for the whole call before any task exists, and the count of the rows, the data check and the record of the result read them there. `grid_tasks` takes the rows of the task and no Y. The heading of a dataset cache in `task.py` named a cache that no longer exists, so it is gone. No number of the snapshot changed.

### E-14 `run.py` becomes `engine.py`, and `modes.py` keeps the declaration only

**After the decided form.** No public function is called `run` at the end (A-13), so the first
reason below ends with phase A. The second reason stands: one file contains the public entry and
the engine. The public functions of the end are the ones of `quantities.py`, with `mi`,
`conditional_mi`, `dimensionality` and `coding_precision` added (A-02, A-12). One new module,
`engine.py`, is then enough. An earlier form of this step also added `api.py` for the public
`run()`, and that file would contain nothing after A-13. The names of the modules are point 6 of
`plan/part2/README.md`. The owner agreed to them on 4 Dec 2026, in the thirteenth answer. The
public functions stay in `quantities.py`.

**Why.** `from .run import run` makes the package attribute `run` hide the module `neural_mi.run`,
and `tests/test_run_config_api.py:13` and `:197` work around it with `importlib`. `modes.py` is
at once a registry, a set of producers and a set of hooks.

**Change.**
1. Move `run()`, `Call`, `resolve_call`, `run_preparations` and the code that turns a plan into
   a result to `neural_mi/engine.py`. Delete `run.py`. The package keeps exporting `run` until
   A-13, now from `engine.py`, and the module `neural_mi.engine` is hidden by no attribute.
2. Keep `Mode` and `MODES` in `analysis/modes.py`. Move each producer and each hook to the module
   of its procedure (`lag.py`, `pairwise.py`, `dimensionality.py`, `precision.py`), and the
   producers of plain estimates and ladders to `analysis/estimate.py`.
3. Move the last imports out of functions and empty both allowlists of S-03.

**Tests.** Update every test that imports `neural_mi.run`, and remove the two workarounds.

**Pages.** Update `docs/source/api_reference.rst`.

**Done when.** `python -c "import neural_mi.engine"` works, `neural_mi/run.py` does not exist, and
the allowlists of
S-03 hold only the optional packages.

**As executed.** The step ran in four parts with one commit each (h1 to h4). `run.py` became `engine.py`. `modes.py` keeps the declaration: `MODES`, `ANALYSES`, `mode_settings`, `view_of`, `networks_of`, `refusal`, `refuse` and `produce`. `estimate.py` holds the estimates of a quantity, the producer of a single estimate and `prepare_offsets`. The four procedures hold their producers and hooks. `combine_results` and `rung_of` moved to `quantity.py`, because `ladder.py` needs `rung_of` and `estimate.py` needs the ladder. The engine names the call for the messages of `prepare_offsets`, which no longer reads `MODES`. No step removed the upward imports (S-03 and L-08, **As executed**). The engine hands the producer to the permutation test (`permutation_nulls(produce, ...)`), as the layer table asks. The owner chose the two other designs on 8 Dec 2026 (choices 1a and 2a of the report on phase E). The figures sit below the result. `visualize` and its modules are in layer 1, and `results` is in layer 2. `results.py` imports the figures, the animation and `band_floor` at its top. `_scalar`, `_finite`, `_unreliable_reasons` and `_rigorous_unreliable_reason` moved into `visualize/figures.py`. The report on the rows of a call moved from `data/check.py` into `analysis/estimate.py`: `_warn_small_sample`, `_report_rows`, `_held_out_count`, `_listed`, `_deferred_window_count` and `_warn_if_shift_windows_dead`. `data/check.py` keeps the check of the streams. `_grid_settings` became `grid_settings` in `analysis/grid.py`. The engine calls the report through the module `estimate`, so `tests/test_data_check_routes.py` watches it there. The function of the engine that turns a range into a list for the record of a result is now `_as_list`, so the package has one `_listed`. `UPWARD` is empty, and `INSIDE_FUNCTIONS` holds only the entries of W-09. The tests that patched a plot function in `visualize.plot` patch it in `results`, where the result now calls it. No number of the snapshot changed.
