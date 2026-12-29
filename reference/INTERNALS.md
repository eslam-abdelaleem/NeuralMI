# Internals

This page describes how the library is put together and where to change it. You need none of it to use NeuralMI. [USING.md](USING.md) explains how to use it.

## Contents

- [The path of a call](#the-path-of-a-call)
- [The layers](#the-layers)
- [The package](#the-package)
- [The home of each concept](#the-home-of-each-concept)
- [Design decisions](#design-decisions)
- [Extending the library](#extending-the-library)

---

## The path of a call

Every public function goes through one base function, `engine.run()`. A function of a quantity, such as `mi` or `transfer_entropy`, passes the quantity that it estimates (`_quantity`). A function of a measurement, `dimensionality` or `coding_precision`, runs the analysis of its name and passes its settings (`_settings`). `ANALYSES` (`neural_mi/analysis/analyses.py`) declares each analysis. One call then follows one path.

1. `resolve_call` turns the arguments into one record of the call (`Call`). The record contains the quantity, the analysis, the settings with the set of keys that the caller set (`set_by_caller`), the settings of the steps `rigorous` and `permutation`, the grid and the streams.
2. `_run` seeds the call and gives the messages about the cost of the whole call (`_announce_call`, with the count of `analyses.networks_of`). These come before `_prepare` fills the defaults of the call. A call prepares its data once (`_estimate`). A call with a list of values of a setting that changes the rows prepares them once for each value (`_run_preparation_grid`). In each preparation, `_prepare` checks the record, fills its defaults and builds one row plan (`RowPlan`). A plan takes the rows as given, lets the processors cut windows or builds the rows by time offset, as the quantity asks. The streams are transformed and checked on the way (`data.streams.prepare`).
3. `_results` hands every prepared value of the call to the producer of the analysis at once (`analyses.produce`). Each producer hands its trainings to the runner in steps (`runner.drive`), so the trainings of every value go to the runner in one list. `estimate.estimate_steps` trains every term of a repeat on the rows of the plan. `quantity.combine_results` combines the terms into the value of the quantity.
4. With `rigorous`, the same function trains on every chunk of the ladder of chunks. `ladder.fit_ladders` then fits each ladder and extrapolates it to infinite data.
5. Every list of tasks runs through `runner.run_tasks`. No other code chooses the device or opens a pool of workers.
6. `assemble.build_results` builds the tables of the result. The result records how it is shown (its `view`), so `Results` and the figures need nothing from `neural_mi/analysis/`.
7. With `permutation`, `_results` ends with the permutation test. `permutation.permutation_nulls` runs the producer again for each trial with X moved in time, the trials of every value in one list. `permutation.attach_nulls` adds the null of each row to the result.

## The layers

Each module imports only from its own layer and from the layers below it. `tests/test_docs_drift.py` reads the table below and enforces this rule. It also refuses an import of a module of the package inside a function, because such an import hides a cycle that the layers should remove.

| layer | modules |
|---|---|
| 0 Foundations | `exceptions`, `messages`, `repeats`, `seeds`, `units`, `devices`, `defaults`, `places`, `config`, `parallel` |
| 1 Data and figures | `transforms`, `data/`, `visualize/` |
| 2 Learning core | `estimators/`, `models/`, `training/`, `results` |
| 3 Estimation | `analysis/`: `task`, `assemble`, `grid`, `permutation`, `ladder`, `runner`, `quantity`, `estimate`, `report` |
| 4 Analyses | `analysis/`: `analyses`, `pairwise`, `dimensionality`, `precision` |
| 5 Engine | `validation`, `engine` |
| 6 Front | `quantities`, `generators/` |
| 7 Public names | `neural_mi/__init__.py` |

## The package

```
neural_mi/
  __init__.py          the public names
  quantities.py        the public functions, each a call of engine.run (the decorator _named adds the shared arguments)
  engine.py            run, the record of a call (Call, resolve_call), the preparation of each value and their results
  validation.py        the checks of the settings and of the data that run before any work, and the messages about settings
  config.py            the groups of settings, the steps, Estimator and the records of a signal
  defaults.py          every setting with its type and default (BASE_PARAMS_SCHEMA, PROCESSOR_DEFAULTS)
  places.py            the places that take a name, the one message for a name that a place does not have, and the one check of a value
  results.py           the Results object that draws and summarises itself from its view
  transforms.py        the transforms of a stream before rows are built from it
  parallel.py          worker_pool, the one pool of workers, and the return of the messages of a worker
  repeats.py           repeated messages, shown once per call with a count
  messages.py          the logger, the warnings, the rule that separates them and whether the process is a worker
  seeds.py             every seed of a call, from its seed, the repeat and the role
  units.py             the one conversion between nats and bits, and the fields of a result in units of information
  devices.py           the devices: of a training, of the rows and the GPU of the machine with its memory
  exceptions.py        the exceptions of the library and its warning categories
  analysis/
    quantity.py        QUANTITIES, what each quantity is, and how its terms combine
    estimate.py        the estimates of a quantity: the plan of a pair or of offsets, its tasks and its producer
    report.py          the report on the rows of a call and the warnings when they are few
    task.py            Task, the record of one training, and run_training_task
    runner.py          run_tasks, the one function that runs a list of tasks, and the device of a call
    ladder.py          the rigorous correction: the ladder of chunks of a quantity and its fit
    permutation.py     the permutation null: the producer run again with X moved in time
    assemble.py        build_results: the records of the repeats into the tables of a result
    grid.py            the grid of a call: its configurations, its repeats and the configuration of a task
    analyses.py        ANALYSES, the declaration of each analysis and of what it accepts
    pairwise.py        the MI of every pair of channels
    dimensionality.py  the analysis of dimensionality()
    precision.py       the analysis of coding_precision()
  data/
    plan.py            RowPlan: every stream that a quantity reads, on one grid, the checks of the records and the dropped windows
    offsets.py         the one path to the rows of every quantity defined by time offsets
    grid.py            samples_in, the one rule that turns a duration into a number of samples, and the grid of a call
    processors/        the dataset of each processor and PROCESSORS, what each processor is
    rows.py            how the rows of a call lie in time, and which streams a term reads (Roles)
    shifters.py        the windowing behind the moves of a plan, and the rows that a stride thins
    dataset.py         RowsDataset, the rows that one task trains on
    check.py           the data check of the streams
    streams.py         the streams of a call, transformed and then checked
    create.py          create_dataset, the rows of a call without training
    corruption.py      the corruption of data for coding_precision()
    arrays.py          helpers that turn the data of a call into tensors
  estimators/          ESTIMATORS: the bounds (bounds.py), KSG (ksg.py) and the Gaussian estimator (gaussian.py)
  models/              the encoders (embeddings.py), the critics (critics.py), the decoders (decoders.py),
                       build_critic (factory.py) and saved networks (io.py)
  training/            the trainer (trainer.py), the choice of the epoch (epochs.py), the split (split.py),
                       the optimiser (optim.py), the spectrum of the embeddings (spectrum.py) and the augmentations
  visualize/           the figures of a result (figures.py), the plots (plot.py) and the animation (animate.py)
  generators/          data with a known answer, and LatentGaussian with the exact values of the temporal quantities
```

## The home of each concept

Each concept has one home. A change of the concept is a change of its home.

| concept | home |
|---|---|
| a signal of a call: what it can be and what is refused | `data/plan.py`, `read_signal` for a plain array and `check_record` for a record of a signal |
| a value that is no number | `data/arrays.py`, `refuse_values_that_are_no_numbers` |
| the transforms of the signals, and the data check after them | `data/streams.py`, `prepare` |
| a channel without variation | `transforms.py`, `constant_channels` |
| the rows of a call | `data/plan.py`, `RowPlan` |
| the messages about the rows | `data/plan.py`, `report_rows` |
| a duration as a number of samples | `data/grid.py`, `samples_in` |
| the period of a clock | `data/grid.py`, `sample_clock` |
| whether two times count as one | `data/grid.py`, `time_tolerance` |
| rows by time offset | `data/offsets.py` |
| what a quantity is | `analysis/quantity.py`, `QUANTITIES` |
| training the terms of a repeat | `analysis/estimate.py`, `estimate_steps` |
| combining the terms of a repeat | `analysis/quantity.py`, `combine_results` |
| an estimate of a quantity that cannot be negative | `analysis/estimate.py`, `floor_at_zero` |
| the training of one network | `analysis/task.py`, `run_training_task` |
| how an encoder scales its input | `data/processors/__init__.py`, `SCALING_OF_KIND` |
| the held-out rows | `training/split.py`, `split_rows` |
| the rows that an evaluation reads | `training/split.py`, `evaluated_rows` |
| the epoch that a network reports | `training/epochs.py`, `choose_epoch` |
| running a list of tasks | `analysis/runner.py`, `run_tasks` |
| the device of a call | `analysis/runner.py`, `choose_device` |
| a seed | `seeds.py`, `network_seed` and `repeat_seed` |
| the labels that tell the networks of a call apart, and the file of a saved network | `analysis/grid.py`, `network_labels`, and `models/io.py`, `model_file` |
| the ladder of chunks and its fit | `analysis/ladder.py` |
| the null of a permutation test and its p-value | `analysis/permutation.py`, `permutation_nulls` and `attach_nulls` |
| a grid over a setting that changes the rows | `engine.py`, `_run_preparation_grid` |
| what each analysis accepts | `analysis/analyses.py`, `ANALYSES` |
| the settings of a call | `engine.py`, `Call` |
| a default value | one table for each kind of setting ([One place for a default](#one-place-for-a-default)) |
| the check of a value, and the value that a call reads | `places.py`, `check_value` and `read_as` |
| the form of a refusal of a value | `places.py`, `wrong_value` |
| what counts as a list of values | `places.py`, `is_list` |
| a setting that a call does not read | `validation.py`, `unread`, and `messages.py`, `warn_ignored_settings` |
| the names that a user can pass | one table for each kind: `ENCODERS`, `CRITICS`, `ESTIMATORS`, `PROCESSORS` and `QUANTITIES`, with the places of `places.py` |
| the answer to a misspelt name | `places.py`, `name_error` |
| the path of a file that a call writes | `places.py`, `file_to_write` |
| how a message writes a signal, or a function of the user | `messages.py`, `signal_name` and `function_name` |
| a message that repeats within a call | `repeats.py`, `collect_repeats` |
| the tables of a result | `analysis/assemble.py`, `build_results`, with the columns of a network in `NETWORK_KEYS` |
| how a result is shown | the `view` that a `Results` object records |
| the figure of each view | `visualize/figures.py`, `FIGURES` |
| the conversion between nats and bits | `units.py` |
| the fields of a result in units of information | `units.py`, `is_information` |

---

## Design decisions

### One entry point, one pipeline

Every public function goes through `engine.run()` and the same pipeline. The call is expanded into configurations, axis values, repeats and the networks of each repeat. Each network is trained and yields one record. The records of a repeat are combined: unchanged for a single network, as a signed sum for a difference quantity, or by a weighted extrapolation for a rigorous fit. The repeats are then aggregated into one `dataframe` row per configuration and axis value. In its producer, an analysis declares only its networks and its combine step, so the shape of `Results` is the same for every function.

### One place for a default

Every default is written once, in the table of its kind. `neural_mi/defaults.py` has six of these tables: `BASE_PARAMS_SCHEMA` for the settings of the groups, `PROCESSOR_DEFAULTS` for the records of the signals, `RIGOROUS_SETTINGS` and `PERMUTATION_SETTINGS` for the two steps, `ARGUMENTS` for the arguments of every function and `AUGMENTATION_SETTINGS` for the augmentations. `ANALYSES` has the defaults of `dimensionality()` and `coding_precision()`. `QUANTITIES` has the defaults of the arguments of a quantity over time.

`ParameterValidator.apply_defaults` fills the settings that a call leaves unset from `BASE_PARAMS_SCHEMA` (`defaults.base_settings`). Code below `engine.run()` reads a setting with `defaults.setting(params, name)`. This function falls back to the default of the table. An argument of a public function that is given as `None` has its default as well (`quantities._named`). The signature of a public function reads its defaults from these tables. It writes only the defaults of the window, of `lag` and of `pairwise` itself. Below the public signatures, every signature default of a setting is `defaults.default_of(name)`. `tests/test_settings.py` compares the signatures of `Trainer` and of the encoder, decoder and critic classes with the schema.

`build_critic` uses only the settings in `models.factory.ARCHITECTURE_KEYS`. Two of them come from the records of the streams: `_padding_values`, the value that pads the spike times of each signal, and `input_scaling_x` and `input_scaling_y`, how each side is scaled. `streams_x` and `stream_y` name the signals that a task reads as its two sides, so each part of X has the padding value of its own signal. `save_network` saves exactly these settings with a network, so `extract_embeddings` rebuilds the network as it was trained. A value that pickle cannot store, such as a class defined inside a function, is saved as its name. `extract_embeddings` then requires that value in its argument `model`, as in `model=nmi.Model(custom_encoder=...)`.

### One unit conversion

Every network trains and reports in nats. `assemble.convert_record` converts the information-valued entries once, after training and before anything is combined. Terms, nulls, ceilings and fits therefore all appear in the result in the caller's units. A figure in the other unit draws a converted copy of the result (`Results._in_units`), so no figure converts a value itself. `units.is_information` names the fields that the copy converts.

### Values that cannot be negative

The trainer sets a network's value to 0 when its held-out MI never rose above zero or its training value came out negative. The measured value stays in `train_mi_raw`. A combined value follows the same rule where it is formed, through `estimate.floor_at_zero`: in `_difference_rows` for conditional MI and transfer entropy, in `_fit_row` for an extrapolation, in the precision rows, and in `_floor_plain_estimates` for a plain estimate of an estimator that trains no network. `estimate.floor_at_zero` keeps the measured value as `<key>_raw`. Wherever a repeat has a measured value, `assemble.aggregate` averages the measured values (`estimate_raw`, or `<col>_raw` for a column in `mean_cols`) and sets only the mean to 0 when it is negative. It decides this for each row of the dataframe, so a trained network in a grid beside KSG keeps its own path. Elsewhere, it leaves the values reported as 0 out of `estimate_mean` and `estimate_std` and counts them in `n_zero_repeats`. The permutation test also summarises each trial with `aggregate`. A rung of the rigorous ladder of a difference takes its signed measured value (`quantity.rung`). `ladder._drop_rungs` leaves out only three kinds of rung: the rungs reported as 0 (their networks learned nothing), the NaN rungs (their chunk has too few rows, their network failed to train or their term failed) and the rungs whose held-out curve did not resolve (`curve_diagnosis == 'not_resolved'`). For a difference, this curve is the curve of the joint term (`quantity.rung`). The function also leaves out every $\gamma$ that loses `max_failed_fraction` or more of its rungs for these reasons. Interaction information is signed and stays as measured.

Every quantity combined from separately trained networks goes through `quantity.combine_terms`. `quantity.combine_results` calls it for every quantity that `estimate_steps` trains, and for each chunk of a rigorous ladder. `quantity.term_values` classifies each network as measured, as having learned nothing (it enters as 0) or as failed (its repeat is NaN). The line between the last two is `epochs.stands_above_zero`. The trainer uses the same test to word its warning about a negative training value, so the warning of a network and its place in a combination agree. Before it uses a value, `combine_terms` compares the rows that each term's task used. A plan's dataset carries this identity from `RowPlan.identity`. The task's result keeps it under `_row_identity`. The comparison covers the count of the rows and, wherever both tasks know them, the origin and step of the grid, a digest of the start times of the kept rows and Y's window (`data.rows.same_rows`). A repeat whose terms used different rows is refused. This is the check that every term used the rows of its plan.

### Settings that change the preparation of a call

A call prepares its data once. It builds the rows or leaves them to each task, records their geometry and runs the data check. Every configuration of its grid then trains on that preparation. Three kinds of grid key change the preparation itself. A processor parameter, such as `window_size`, changes the rows. `Model(use_input_scaling=...)` sets how the encoders scale each stream. `_prepare` works out this scaling once from the kind of rows that each stream gives. `Training(use_random_window_offset=...)` sets whether the rows are cut once for the whole call or by each task, so that they can move. `defaults.PREPARATION_SETTINGS` lists these last two settings. For a grid over any of these keys, `_run_preparation_grid` prepares the data once per combination of their values, runs the rest of the grid on each preparation and merges the parts with `merge_results`. Each part is a copy of the record of the call with the values of the part. A part whose windows leave the conditioning group of its quantity empty estimates plain MI and has the view of that estimate. Where the views of the parts differ, the merged result takes the view of the quantity that the call named. Each configuration of another view keeps it in `details[config_id]['view']`. Configurations keep the order of the full grid. Each configuration therefore computes what a separate call with its settings computes. `tests/test_equal_calls.py` compares a grid with separate calls. A window of a quantity defined by time offsets is a key of this grid, given as a list to its function, with one preparation of the rows for each value. A lag in the grid gives every stream but X the lag of the part (`data.plan.Stream.lag`). The row plan then reads the windows of such a stream the lag later, each stream on its own clock and in the unit of its own window. Rows given count a lag in rows. A function over time counts it in steps of its grid (`analysis.estimate.lagged_spec`). The pairs of one recording (`Call.pairs_of_one_signal`) read the second channel of a pair from a copy of X with the lag. The part at the lag 0 reads no copy, so it is the call without a lag. Every part of a list of lags is counted before any work, so that a lag that leaves no row stops the call first. With `equalize_rows=True` every part keeps as many rows as the part with the fewest has (`engine._equalized`). The pairs of channels and the two directions of a transfer entropy can have different numbers of rows within a part. `_equalized` counts and cuts them as well. A call that prepares its data once goes the same way. Each part names its saved networks with its values (`grid.network_labels`), and every task adds its own labels to them (`io.with_model_labels`). A processor key that no stream's processor uses is refused.

A check or a message that runs once per call reads its settings from every configuration of the grid (`grid.grid_settings`) rather than from the base configuration alone. Examples are the count of held-out rows in the data check, the advice for a small dataset and the check that an encoder of images has images.

### The permutation null

A null trial reruns the producer of the analysis, with X moved in time, through the same `produce()` call as the observed value. The null is therefore built from exactly the rows that the observed value was built from. Each pair of channels reads rows of its own, so the producer of the pairs moves X itself. It says so in its context (`permutation.MOVES_X_KEY`). A trial then gives it the move. Each pair moves its first channel and reads it in the windows of its observed value. Its second channel stays in place (`pairwise.PairsOfAPlan.plans`). The pairs of a quantity defined by time offsets build the rows of each pair from its two channels (`pairwise._plan_of_a_pair`). Each of them moves the rows of X that it built. Moving the source leaves Y and W in place, so Y's history in transfer entropy and the link between Y and W in the conditional quantities are kept. The trials run through `run_tasks`, like every other list of independent work.

### Parallelism and seeds

Every list of independent work runs through `run_tasks` of `analysis/runner.py`, whether it holds configurations, repeats, lags, pairs, rigorous chunks, splits, permutation trials or the values of a quantity's window. A list with more than one task runs in a `spawn` pool when `n_workers` is above 1. Only the outermost such list gets the workers. A list inside one of its tasks runs in sequence and shows no progress bar of its own (`workers_for`). A training inside a worker shows no bar either, because the workers write to one line of the terminal (`Trainer.train`). With one worker the bar of each training shows below the bar of the list. Every pool opens through `parallel.worker_pool`. The progress bars of a worker take a lock between threads, because a pool stops its workers without letting them release the semaphore that `tqdm` uses otherwise. The runner wraps the task function in `parallel.CapturedTask` and collects the results through `parallel.released`. A worker then hands back the warnings and log messages of its task so that they are raised again in the calling process at the caller's line. `repeats.collect_repeats` wraps every call of `engine.run()`, and the decorator `repeats.groups_repeats` wraps `create_dataset()`. It shows each kind of message once per call and counts the rest. In IPython, every call of a cell shares the count. On import, `repeats._group_repeats_by_cell` registers `pre_run_cell` and `post_run_cell` hooks that open and close it. `grouped_warnings()` opens the same shared count over a block. The count of a repeated warning is raised as a warning of the same category. The count of a log message is logged at its level.

A message that needs the user's attention (a result that may be off, a setting not used as given, data that the library changed) is a `warnings.warn` with a category and is documented in `reference/MESSAGES.md`. Logging is used only for what the library did, at the info or the debug level. `tests/test_docs_drift.py` checks that `logger.warning` is not used.

When an outer loop runs in parallel, any loop inside one of its units runs with `n_workers=1` so that a pool never starts inside a pool.

Every seed comes from three things (`neural_mi/seeds.py`): the call's `seed`, the repeat, and the role of a network or a draw in its estimate. The repeat is the task's `repeat_id`. A call without one has the repeat 0. A role is a rung's gamma and chunk, a dimensionality fit's channel split and width, or one draw that a call makes outside its tasks: a channel split, the held-out rows of a dimensionality call, the noise of one level of `coding_precision()`, the noise that KSG adds to equal values or a permutation trial's move of X. A plain network and the terms of a difference have no role. The repeat alone seeds the shifts of the windows at each epoch and the order in which the ladder deals its rows into chunks. A network's own seed sets its initialisation, batch order and dropout, its split and its evaluation rows. Nothing else enters a seed. A seed does not depend on a configuration's settings, a task's place in the grid, the worker that runs it or whether a grid runs as one preparation per value. Every configuration therefore runs a repeat from the same seeds, as it would if each setting ran on its own with the seeds 0 to R-1. `tests/test_equal_calls.py` checks the rule for repeats, grids and workers.

### Tensors are three-dimensional

Inside the library, every stream is `(n_samples, n_channels, window)`. Unwindowed 2-D input gains a trailing axis of 1. Image-like 4-D input and rows of more than four axes pass through unchanged. The second axis of such rows has the channels. The MLP and the concat critic flatten each row.

### Blocked splits

The default split holds out `n_test_blocks` contiguous stretches spread over the recording. Each stretch lies at a random place. It can start at the first row and can end at the last one. At least one row that is not held out lies between two stretches. The split excludes from training a gap of `split_gap_fraction` of a block on either side of each stretch, so correlated neighbouring windows cannot end up on both sides of the split. A random split suits only independent samples.

### Preprocessing and the data check

`neural_mi/transforms.py` contains every transform of the data: the channel transforms, the autoregressive whitening and the interface that a transform of your own follows. `training.spectrum._whiten` (the embedding spectrum) and `ksg.prepare` use the same `Standardize`, `ZCA` and `Copula`. `data.streams.prepare` applies a `Preprocessing` to the streams of a call and runs the data check of `data/check.py` on the result. Every path calls it once before rows are built. `_prepare` calls it on the streams that a processor cuts and on rows given. `estimate.prepare_offsets` calls it on the series of a quantity defined by time offsets, after any grid and before `estimate.offsets_plan`. For a quantity defined by time offsets the engine leaves the check to `estimate.prepare_offsets`, so the series are checked once. The report on the rows (`report.warn_small_sample`) runs on every route, at the point where the route counts its rows: once in `_prepare` for rows cut there or passed in, at offset 0 for rows that each task cuts, once per preparation of a grid (`_run_preparation_grid`) and on the histories of transfer entropy. `tests/test_preprocessing.py` checks these routes.

### Rows in time order

Whatever builds rows from a time series records their geometry once, in the parameters that every task receives (`neural_mi/data/rows.py`). The record gives, in one unit, the distance between the starts of consecutive rows (`row_step`) and the stretch that one row covers (`row_span`). A processor records the geometry of its windows (`engine.py` when it windows once for the call, `task.py` when a task windows for itself). Rows built by offset get their geometry from the spec that builds them (`offsets.plan_by_offsets` and `offsets.spec_geometry`). `estimate.offsets_plan` records it in the settings of the call. Transfer entropy is such a quantity. `quantity.te_spec` gives the offsets of its histories. When windows shift, rows that a `stride` above one thins are built at every step. With `_row_phases`, each task then keeps one row in every `stride` (`shifters.RowPhaseShifter` moves the phase each epoch). A row whose moved version reads a missing row of the grid stays unmoved at that phase (`offsets._rows_left`). The record still gives the step of the kept rows. `data.rows.kept_rows` gives their count. Rows without the record, such as arrays passed in already built or samples in no order, are not known to be in time order. The record is reported per network in `repeats` and `details[config_id]['trainings']`. A plan records the geometry of its own grid (`RowPlan.geometry`).

Everything that depends on the time order uses the record and nothing else. The trainer's blocked split warns when the nearest training row of a held-out row starts less than the span of a row away from it. That row starts one row step beyond the gap. Its random split warns when rows share samples, as does the split that `dimensionality()` shares across its fits. A blocked split whose blocks have no room in the rows holds out rows at random and warns in the same way. A training row that moves each epoch reaches further by up to the largest shift that its shifter draws. Signals read by their samples move by whole samples, such as by up to 4 samples for a row step of 5 samples. Spike times move by any time inside one step. The warnings of both splits read this reach. The gamma ladder cuts recorded rows into contiguous chunks through `ladder._Chunker`. A block shuffle moves blocks of rows, each as long as the span of one row. How far rows move each epoch is a separate matter. The trainer takes it from the shifter that a dataset carries (`largest_shift`).

### The row plan

`_prepare` builds one `RowPlan` per call and processor configuration over every stream that the call uses (`data/plan.py`). Each stream carries its processor and every setting. `resolve_call` resolves these settings once, from the record of each signal, the window of the call and the schema (`data.plan.resolve_streams`), and keeps the records in `Call.streams`. The settings of the call hold no key of a stream. Every place that reads a stream reads its record, from `Call.streams` or from the `RowPlan` at hand. A part of a grid over a setting of a signal gives the records of the part the value of the part (`engine._run_preparation_grid`). The grid has the window and step of `one_grid`. A plan cuts its rows in one of two ways (`RowPlan.route`). Streams on a regular clock that start together and step together are windowed by sample number (`shifters.BundleShifter`). The time stamps of a stream that has them must lie on that clock, also beside a `sample_rate` (`grid.stream_period`). The first window of a stream starts with the sample that its start reads (`grid.nearest_index`), and a lag moves this start. Each stream then steps by a whole number of its own samples, so two streams whose steps differ in time (0.5 s is 13 samples at 25 Hz and 50 samples at 100 Hz) are not cut this way once they would move more than half a sample apart. Any other plan puts every stream on one grid in time, from the latest start to the earliest end, through the processors' own datasets, and keeps a window only where every stream is valid. Each dataset gives the earliest and the latest start of its windows (`window_starts`), so the grid in time has the windows that a cut by sample number has. A plan that moves its rows can have one row less on the grid in time, because the grid leaves one step at its end and the cut by sample number leaves one step less one sample at the end of each stream. `RowPlan.latest_start` gives the start of that grid. On both ways the first window starts at the first sample of the first stream of samples at or after that time (`grid.first_sample_from`). The plan records the lag that each stream reads. For a stream that is read by its samples, this is the number of samples by which the lag moves every window (`grid.samples_moved`), or the lag itself where this number differs between the windows. A spike stream without a spike has no time of its own (`spikes.spike_population_extent`). It starts at 0, or with the other streams when these start before 0. The pairs of channels read the grid of this plan. Each pair gets a plan of its two channels on some or all of the rows (`RowPlan.with_streams`, `pairwise.PairsOfAPlan`). For a spike stream that drops its silent windows, the plan records in which of its rows each neuron fired (`plan.Fired`). A pair reads the rows in which each of its spike trains fired. The pairs share the start times of the rows. Each pair keeps one bit for each row (`plan.ChosenTimes`). The spike slots and the categories of a pair are fitted to its two channels. A plan that moves its rows draws one offset of `RowPlan.offsets` at each epoch: a whole number of the periods of every stream that a window reads by its samples (`grid.common_period`), or any time inside one step when no stream reads by its samples. Where no offset of whole periods but 0 lies inside one step, the plan has the offset 0 alone, on both routes. Both shifters draw from these offsets (`BundleShifter` and `GridShifter`). Rows one sample apart that are cut by sample number are such a plan. Such a plan keeps no step at its end and has no shifter. A continuous stream reads the first sample of each window with `grid.nearest_samples`. A categorical stream reads the labels of its windows with `grid.slotted_samples`. Both readers place the samples of a stretch on the regular clock that fits its time stamps best (`grid.fitted_clock`). A sample that is stamped a quarter of a period or more off this clock counts at its own time stamp (`grid.off_the_clock`). The grid of a quantity over time shares its samples out by the same places (`grid.owned_samples`). Every comparison of two times allows the same distance between them (`grid.time_tolerance`): a millionth of the period or of the window, and four steps between two float numbers at that time when that is more. The rounding of a time stamp therefore does not decide which sample a window reads, also for time stamps as large as Unix time. A window that is shorter than one period of its labels holds a label only near its start, so it can hold none. Only the grid in time reads the rule, so such a stream never takes the route by sample number (`RowPlan.route`). `_drops` counts such a window as a cause of its own (`StreamDrop.unlabelled`), because no value of `min_coverage_fraction` keeps it. A categorical stream with `reading_method='timestamps'` takes the labels that are stamped inside each window instead (`grid.stamped_samples`). It fits no clock and always takes the grid in time. A chunk of it takes the period of its parent, so its slots are the slots of its parent (`Stream.clock` holds the period and `None`). `_labels_off_clock` counts the labels of a stream that is read on a clock when they are stamped far from their slots. It leaves out a label when every other stream that is read on a clock holds a sample with the time stamp of the label at the place of its slot (`stamps_held` of the continuous and of the categorical dataset). A call warns once for each plan about these labels and once about the values that an interpolation fills (`warn_labels_off_clock`, `warn_filled`). `plan.report_rows` gives every message about the rows of a plan, for a call and for `create_dataset`. It runs after `equalize_rows` has cut the rows, so the messages count the rows that the call keeps. A plan of rows that were built already (`'rows'`) packs them as given.

`TermRows` pairs the plan with a term's `Roles`. The roles name the streams that make up the term's X (one stream, or a pair of the rest of X and the conditioning set) and those that make up its Y. For the two halves of one recording in `dimensionality()` they name the channels of each half (`Roles.halves`). Every term takes its rows from the plan through `TermRows`. Every term of a difference therefore takes the same rows, the same kept windows and the same per-stream fits. Every task reads a `TermRows`, and `task.py` builds its dataset from it. `_prepare` builds the plan of the streams of a call. An analysis can give the plan other streams than those of the call (`Analysis.streams`). The lagged split of `dimensionality()` does so, because its Y is X `temporal_lag` samples later (`dimensionality.lagged_streams`). `estimate.offsets_plan` builds the plan of a quantity at chosen times, such as transfer entropy. `estimate.pair_plan` builds the plan of two signals, such as the two parts of an image. A plan that does not shift is cut once in `_prepare` (`RowPlan.materialize`), so its rows reach the tasks already built. Under `equalize_rows=True` a plan keeps its first rows (`RowPlan.first`). Where the pairs of channels keep different rows, the plan of the call keeps the rows up to the last one that a pair reads (`PairsOfAPlan.rows_up_to`). Both keep the record of the windows that the plan built and dropped, so every result reports the windows of its recording (`RowPlan.with_windows_of`). A plan that shifts reaches each task raw. Its dataset carries a shifter that draws one offset per epoch within one step and moves every stream by it. The shifter moves the streams either by sample number or, on the grid in time, by windowing every stream again at the starts of the rows plus the offset (`shifters.GridShifter`). On the grid, a row that fails a stream's rule at that offset keeps its unmoved windows. The rigorous ladder cuts a plan into the plans of its chunks (`RowPlan.cut`). A chunk is built by the route of its parent and contains the rows at its indices. On the grid in time a chunk reads each stream of samples with the period of its parent and on the line that its parent fitted to each stretch (`Stream.clock`). It also keeps the spikes that its readers count in its first window although they are stamped just before it. A permutation trial moves X inside the plan without moving its grid (`RowPlan.replace`).

The plan contains the rows but not what a task does with them. Each term's task draws the split, the rows that each epoch evaluates and the shifts from a split seed and a shift seed that every term of a repeat shares. These draws therefore match across the terms without the plan holding them. The quantities defined by time offsets build their rows from offsets (`offsets.plan_by_offsets`). With records of signals, they read their streams from the rows of the row plan with every window kept (`offsets.grid_rows`, through `data.create.prepared_rows`).

### Rigorous fits in $\gamma$

The ladder trains on chunks of $N/\gamma$ samples. For fixed $N$, the bias $a/N_\text{chunk} = (a/N)\gamma$ is linear in $\gamma$. The fit and the extrapolation to $\gamma = 0$ therefore work in $\gamma$ ([THEORY.md](THEORY.md#correcting-it)). The dependent variable is the training value of each chunk, for the same quantity that every other analysis reports.

The result of a chunk with too few rows for its estimate has the value NaN and the reason (`task._too_few_rows`). The fit then goes on with the other rungs. When no rung of the ladder has a value, `ladder.refuse_valueless` stops the call with the message of the first such chunk.

### Evaluation on clean, unshifted data

Augmentations apply only inside the training batch loop. Evaluation uses a snapshot of the data taken before any window shift, so the reported values never depend on an augmentation or on the last shift drawn. Within a batch, the image augmentations run first, then the others and then the custom ones.

---

## Extending the library

Each kind of name that a user can pass has one table. A new name goes into its table, and the checks, the messages and the pages read it from there. A class of your own needs no edit of the library. `custom_encoder` and `custom_critic` take it in a call ([USING.md](USING.md#custom-encoders-and-critics)). `custom_quantity` takes a quantity of your own as a spec of time offsets.

### A setting

A setting is a key of `BASE_PARAMS_SCHEMA` (`neural_mi/defaults.py`) with its type, its default and its bounds. It is a field of its group in `neural_mi/config.py` with the default `None`, so that the group records only what a call sets. A setting that takes one of the names of a registry, such as the critics, finds them in `ALLOWED_VALUES` (`neural_mi/validation.py`). One function checks a value against its entry. `places.check_value` reads the type, the bounds, the words, the choices and the items of a list. It takes a NumPy number as the number of Python. An entry of whole numbers is a count, and a count also takes a float with a whole value, such as 2.0. `validation.check_values` calls it at the start of `engine.resolve_call` for the settings of the groups, each value of a grid, the settings of the analysis, of the rigorous correction and of the permutation test, and the arguments of the call. The checks that read the values of settings come after it. The call then reads each value as a value of Python, and a count as an int (`places.read_as`). The windows and the stride of a quantity over time and the offsets of a spec take the same check where the quantity is resolved (`data.offsets.validate_window`, `validate_stride` and `check_spec`). A generator checks its arguments in the same way against the entries at the top of `neural_mi/generators/oracle.py`. A fraction of a count becomes a whole number in the function that needs the count. The labels that keep a categorical window are the next whole number that honours the fraction (`data.grid.whole_at_least`). The gap of the blocked split is the nearest whole number of rows (`training.split.block_layout`). A circular shift stays inside its two bounds (`analysis.permutation.circular_room`). The period of a signal is measured in one place, `data.grid.sample_clock`. A record of a signal checks its settings where the call first reads it (`data.plan.check_record_settings`). The code reads the setting with `defaults.setting`. That function gives the default of the schema where a call leaves the setting out. The name of the setting follows [the grammar of the names](#the-name-of-a-setting). Document the setting once in [PARAMETERS.md](PARAMETERS.md) with its default. `tests/test_docs_drift.py` compares the row with the schema.

### The name of a setting

A name has up to four parts in one order: a role, the thing, a unit and a side. The role says what kind of setting it is. The unit says what kind of value the setting takes. The side is the signal or the part of the network that the setting belongs to. `warn_bridged_fraction_above`, `max_eval_rows` and `reconstruction_weight_x` are examples. A name such as `encoder` or `seed` has no role and no unit, because it names the thing itself.

| the setting is | its name | examples |
|---|---|---|
| a switch | starts with a verb: `use_`, `drop_`, `return_`, `track_`, `show_` or the verb of its own action | `use_decoder`, `equalize_rows` |
| a number of things that the call makes or has | starts with `n_` | `n_layers`, `n_repeats` |
| a limit that the call enforces | starts with `min_` or `max_` | `max_epochs`, `min_shift_fraction` |
| a threshold that only warns | is `warn_..._above` or `warn_..._below` | `warn_rows_below` |
| a request for more output | starts with `return_`, `track_` or `save_` | `return_embeddings`, `save_best_model_path` |
| an object of the user that replaces a part | starts with `custom_` | `custom_encoder` |
| a choice of how a step is done | ends in `..._method` or `..._transform` | `split_method`, `channel_transform` |
| a share between 0 and 1 | ends in `..._fraction` | `train_fraction` |
| a number of times that something is taken | ends in `..._factor` | `gap_factor` |
| a dict that is passed on to a part | ends in `..._params` | `optimizer_params` |
| a setting of one signal or of the head of the critic | ends in `..._x`, `..._y` or `..._head` | `encoder_y`, `n_layers_head` |

### A quantity

A quantity is one `QuantityKind` in `QUANTITIES` (`neural_mi/analysis/quantity.py`). Its key is the name of its function. Two names have no partner. `conditional_transfer_entropy` is `transfer_entropy` with a third signal, so it has no entry of its own. The entry `transfer_entropy_reverse` describes the other direction of `transfer_entropy(..., both_directions=True)`, so it has no function. Its terms (`Term`) name the mutual informations that it combines, each with its sign and with the streams of its X and its Y. A quantity at chosen times also declares its parameters, such as `history_window`, and the function `offsets` that gives the time offsets of its rows from them. Its function goes in `neural_mi/quantities.py` under the decorator `_named`:

```python
@_named
def mi(x, y=None, *, window_size=None, step_size=None, step_fraction=None, lag=0, pairwise=False, **call):
    return run(x, y, _quantity=Quantity('mi'), window_size=window_size, step_size=step_size,
               step_fraction=step_fraction, lag=lag, pairwise=pairwise, **call)
```

The function lists its signals and its own arguments, and `**call` takes the rest. `_named` gives the function every shared argument (`SHARED`). It checks each call before the engine sees it and registers the function as a place of the rule on names (`neural_mi/places.py`). Add the function to `__all__` in `neural_mi/__init__.py` and to `docs/source/api_reference.rst`. A quantity whose value a time transform leaves unchanged also goes into `RATE_QUANTITIES` (`neural_mi/transforms.py`). A function that takes its two signals as `source` and `target` goes into `DIRECTED` (`neural_mi/quantities.py`). Describe it in [USING.md](USING.md) and [THEORY.md](THEORY.md). Add the function to the calls of `tests/test_known_answers.py` and to the list of the public functions in `tests/test_package.py`.

### An estimator

An estimator is one `EstimatorSpec` in `ESTIMATORS` (`neural_mi/estimators/__init__.py`). A bound on the scores of a critic is a function of the score matrix in `neural_mi/estimators/bounds.py`, with `trains_network=True`. A bound that cannot exceed the log of the number of rows that it scores also sets `log_n_ceiling=True`. Every warning about this ceiling is for such a bound only. A bound whose value on new rows is at most the information on average sets `is_lower_bound=True`. The warning about a held-out value far below the estimate reads it. An estimator that trains nothing is a function `(x, y, **options, seed)` that returns nats, as `ksg_mi` in `ksg.py` and `gaussian_mi` in `gaussian.py` are. Its conditional form `(x, y, z, **options, seed)` is its `conditional_fn`. The difference quantities use that form. `run_training_task` returns its value as `train_mi` before any network is built. Two more fields are for such an estimator. `scales_columns=True` says that it brings each column of the rows to unit scale itself. Every channel then has the same weight, so the data check warns when the channels of a signal have very different scales. `reads_covariance=True` says that it reads the covariance of the rows. The call then warns about rows of padded spike times and of labels, and about a mean that is far from zero.

The options of an estimator are the arguments of its function. Each option is a key of `BASE_PARAMS_SCHEMA` with its default. The function reads that default with `default_of`. `nmi.Estimator(name, **options)` then takes the options of the estimator and refuses the option of another estimator with the message of the rule on names. `help(nmi.Estimator)` lists the options of each estimator from the functions of the estimators, so the docstring of `Estimator` needs no edit.

### An encoder

An encoder is a subclass of `BaseEncoder` (`neural_mi/models/embeddings.py`) that maps its input to an array of shape `(batch, embedding_dim)`. Declare in its `settings` the `Model` settings that it reads, each a keyword of its `__init__`. Set the class attributes that describe it: `input_style`, `zero_preserving`, `image_input`, `needs_image`, `hidden_dim_list`, `needs_rectangular_input` and `has_pretrained_weights`. An encoder that `Model(freeze_encoder=True)` should freeze only in part names that part in a property `frozen_part`. An encoder of windows subclasses `_WindowEncoder` and embeds the windows in `_embed`. An image `(N, C, H, W)` then reaches it as windows `(N, C, H*W)`. Register the class under its name in `ENCODERS` at the end of the module. `check_encoders` and `MODEL_SETTINGS` read the table. `models.factory.library_encoders` gives the encoder of the library that embeds each side of the critic of a call. The checks of the rows of each side read it (`engine._prepare` and `analysis.task._input_sizes`). If the encoder has a decoder of its own, register the decoder in `DECODERS` at the end of `neural_mi/models/decoders.py`. The decoder names the settings that it reads in `reads`. Add any new setting to `BASE_PARAMS_SCHEMA` and give it a `default_of` default.

### A critic

A critic is a subclass of `BaseCritic` (`neural_mi/models/critics.py`). Its `forward(x, y)` returns the scores of every pair of rows and a KL term. It declares whether a network scores each pair (`has_mlp_head`) and whether it embeds each side on its own (`embeds_each_side`). The library reads these two attributes instead of the name of the critic. Register the class under its name in `CRITICS` at the end of the module. The check of `critic` takes its words from that table. `build_critic` builds a critic of the library from the settings of a call (`neural_mi/models/factory.py`), so a new critic also needs its branch there. A critic of your own needs none of this, because `custom_critic` takes a recipe that builds it ([USING.md](USING.md#custom-encoders-and-critics)).

### A processor

A processor turns one kind of stream into rows. Subclass `TemporalWindowDataset` of `neural_mi/data/processors/base.py` in a module of its own in `neural_mi/data/processors/`. The class takes a stream with every setting of its processor (`data.plan.resolve_stream`) and reads its settings from `stream.params`. Add the settings with their defaults to `PROCESSOR_DEFAULTS` in `neural_mi/defaults.py`. Then declare the record of the processor in `PROCESSORS` in `neural_mi/data/processors/__init__.py`. The record takes its settings from `PROCESSOR_DEFAULTS`, says whether the samples of the processor sit on a regular clock and lists its forms. A form names its dataset class, the settings that the class reads, the kind of rows that the class gives and how `use_input_scaling=True` scales them. `create_single_dataset` builds each stream with the class of its form and needs no edit. The record of the signal is a class of `neural_mi/config.py` under the decorator `_signal`. `config.SIGNALS` maps the kind of the signal to its record. Document the settings in [PARAMETERS.md](PARAMETERS.md) so that `tests/test_docs_drift.py` can check them against the schema.

### A measurement

A measurement such as `dimensionality()` runs one analysis, the analysis of its name. Its entry in `ANALYSES` names its producer, its settings with their types and defaults, the checks of its settings, its figure and summary, and what it accepts with the reason for each request that it refuses. Its function in `neural_mi/quantities.py` passes its arguments to `engine.run` as `_settings`. `MEASUREMENTS` of `quantities.py` is read from the table. The figure of the analysis is a function of `FIGURES` (`neural_mi/visualize/figures.py`). Its summary is a function of `SUMMARIES` (`neural_mi/results.py`). The entry of the analysis gives both names. An analysis that counts the networks of its estimate itself declares `networks`, a function of its resolved settings, of whether the call has a signal Y and of the number of channels of X. `analyses.networks_of` reads it for the messages about the cost of a call. Add the function to `__all__` in `neural_mi/__init__.py` and to `docs/source/api_reference.rst`. `tests/test_docs_drift.py` checks the declaration against the table of [USING.md](USING.md#what-each-analysis-accepts). Add a call of the function to the list `CALLS` of `tests/test_results.py`. The tests of that file then check the shared shape of `Results`.
