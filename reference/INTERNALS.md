# Internals

This page describes how the library is put together and where to change it. You
need none of it to use NeuralMI. [USING.md](USING.md) explains how to use it.

## Contents

- [Codebase map](#codebase-map)
- [Design decisions](#design-decisions)
- [Extending the library](#extending-the-library)

---

## Codebase map

`neural_mi.engine.run()` validates the settings of a call, prepares the streams and
hands the prepared data to the mode's producer. The producer trains and combines
the networks and returns result rows that the shared assembly layer turns into a
`Results`. A permutation test reruns the same producer on data in which X is
moved in time.

| file | contents |
|---|---|
| `neural_mi/engine.py` | `run()` builds the record of the call (`Call`) with `resolve_call` and hands it to the engine. `resolve_call` reads each config through `settings()` and runs the checks that read the call as a whole. `_run` seeds the call, announces what it costs (`_announce_call`) and runs the loop over preparations (`_run_preparation_grid`). `_estimate` checks the record and fills its defaults, builds the plan of the rows, runs the producer and builds the result |
| `neural_mi/config.py` | the config dataclasses from `Model` to `Permutation`, the records of a signal (`Continuous`, `Spikes`, `Categorical`) and the check of the form of a group (`check_form`) |
| `neural_mi/defaults.py` | `BASE_PARAMS_SCHEMA` and `PROCESSOR_DEFAULTS` (with `PROCESSOR_PARAMS_SCHEMA`, the names it declares): every setting's type and default. A mode's own settings are part of its declaration in `analysis/modes.py` |
| `neural_mi/validation.py` | `ParameterValidator`, the allowed values (`ALLOWED_VALUES`, read from the tables and the constants beside the code of each setting), the per-stream processor checks, and the checks of the settings that `run()` runs before any work (`_check_grid`, `_warn_ineffective_settings`, `_check_requests` and the others). Each mode's own check is in the module of its procedure, and `MODES` names it |
| `neural_mi/results.py` | the `Results` object: `get`, `summary`, `plot`, `compare`, `animate`, `save`, `load`, `to_dict`, `to_json`. A result draws and summarises itself from its `view`. `build_results` writes the view (`modes.view_of`). `SUMMARIES` holds the function of each summary that a view names |
| `neural_mi/quantities.py` | the named quantities. Each builds a `Quantity` and calls `run()`, which builds its rows by offset (`estimate.prepare_offsets`) |
| `neural_mi/parallel.py` | `worker_pool`, the one worker pool that `run_tasks` opens (`spawn` context, the parent's logging level, a share of the CPU threads per worker), and `CapturedTask` and `released`, which carry the warnings and log messages of a worker back to the calling process |
| `neural_mi/units.py` | `NATS_TO_BITS`, `LN2` and `mi_report_units`: the one conversion between nats and bits |
| `neural_mi/devices.py` | `get_device`: the device that a name gives, or the CPU when the call names none |
| `neural_mi/seeds.py` | `repeat_seed`, `network_seed` and `generator`: every seed of a call, from the call's `seed`, the repeat (`repeat_id`) and the role of a network or a draw in its estimate |
| `neural_mi/models/factory.py` | `build_critic` (the critic that the settings of a call name), `MODEL_SETTINGS` and `ARCHITECTURE_KEYS` (every setting that the build reads) |
| `neural_mi/models/io.py` | `extract_embeddings` (reloads a saved critic) and `save_network` |

**`neural_mi/analysis/`** contains the modes.

| file | contents |
|---|---|
| `modes.py` | `MODES`, the declaration of each mode: its producer, its config class, the axis it adds, its settings with their types and defaults, the settings that it sets itself, its hooks and the names of its figure, its summary and its overlay. `ANALYSES` says what each analysis accepts. `mode_settings` resolves the settings of a mode from its declaration, and `view_of` builds the view that a result carries. `produce()` runs a mode's producer. A producer takes the prepared data and the grid and returns the repeat rows, the per-configuration details and the columns to aggregate |
| `assemble.py` | `build_results` and `aggregate` (repeat rows into `repeats` and `dataframe`), `merge_results` (the parts of a grid that is prepared once per value into one result), `convert_record` (the one conversion from nats), `NETWORK_KEYS` (what a trained network reports about itself) |
| `grid.py` | the grid of a call: `split_grid` (its configurations and its repeats), `config_lookup` (the configuration that a task belongs to), `split_preparation` (the settings that a call reads while it prepares its data), `merge_grid_values` (the parameters of one task) and the one product and the one hashing of a grid |
| `runner.py` | `run_tasks`, the one function that runs a list of tasks in sequence or in a pool of workers, and `workers_for`, the rule that gives the workers to the outermost list with more than one task. `choose_device` and `with_device` give the device a call trains on when it names none. It is chosen once per call (`one_call`) by timing the first network on the CPU and, when the call is long enough, on the GPU |
| `permutation.py` | `shift_x` (moving X for a null trial), `permutation_nulls` (running the trials), `attach_nulls` (the null columns and `p_value`) |
| `quantity.py` | `QUANTITIES`, the one declaration of each quantity: its terms (`Term`), its names, its parameters and, for a quantity at chosen times, the offsets of its rows (`te_spec` among them). `Quantity` asks for a kind and `resolve_quantity` checks the request. The module also holds the functions that combine the terms: `combine_terms`, `combine_results`, `rung`, `rung_of`, `amplification_factor`, `warn_combination` and `directionality_index` |
| `task.py` | `Task`, the record of one training: the rows that it reads, its settings, its role and its repeat, the labels of its saved file and whether it is a term of a difference. `make_task` builds a task from the params of a producer. `run_training_task` trains the network of a task and returns its measurements with its settings |
| `ladder.py` | the $\gamma$ ladder of every quantity: `ladder` (it cuts the plan of every configuration and repeat into chunks and trains every rung in one list) with its three parts `ladder_tasks`, `ladder_tables` and `fit_ladders`, and `fit_ladder` with `_find_linear_region`, `_extrapolate_mi` and the fit diagnostics |
| `lag.py`, `precision.py`, `pairwise.py`, `dimensionality.py` | the shift of every lag of a grid (`lag._shift_streams`) and the procedures of the pairs of channels, of `dimensionality()` and of `coding_precision()`, each with its producer and the hooks of its declaration in `modes.MODES` (`produce_pairwise`, `produce_dimensionality` and `produce_precision`). `pairwise.pair_plans` gives the plan of every channel pair, with a stream W whole. A quantity that builds its rows by offset builds the rows of each pair from the two channels of the pair (`pairwise._offset_pairs`). Each pair is one estimate of `estimate.estimates` |
| `estimate.py` | `pair_plan` and `offsets_plan`, the two cases of the plan of a call (the streams as a processor cuts them or as given, and rows by time offset), `estimate_terms` (it trains the terms of a quantity on the rows of a plan) with `term_tasks` and `results_by_term` for its tasks and their results, `report_combination` for the report of the combination of the terms, `estimates` (it returns the rows of the plain estimates or of the fits of the gamma ladders of the parts that an analysis asks for), `produce_estimates` (the producer of a single estimate) and `prepare_offsets` (it builds the rows of a quantity defined by time offsets from the series of its streams) |

**`neural_mi/data/`** builds the rows from the streams. (The transforms that a call applies to a stream before this, `Preprocessing`, are in `neural_mi/preprocessing.py`.) In `plan.py`, `signal_entry` reads a signal of a call: a record of a signal, or a plain array that the window of the call cuts. `resolve_streams` resolves the streams of a call once. Every setting takes its default from the schema. Each processor warns there about the settings that it does not read. `RowPlan` is the one plan of every stream that a quantity uses. Both the rows of every task and the streams of every term come from this plan (see [The row plan](#the-row-plan) below). `create.py` has `create_dataset`. It returns the rows of the row plan of any number of streams (`PreparedRows`). The modules sit in layers from the bottom up: `arrays.py`, `grid.py`, `processors/`, `rows.py`, `shifters.py`, `dataset.py`, `plan.py`, `offsets.py`, `check.py`, `streams.py` and `create.py`. Each imports only from the modules below it, at its top. `grid.py` has `samples_in` (the one rule that turns a duration into a number of samples), `sample_clock` (the time stamps and the period of a stream), `one_grid` (the grid's one window and step), `resolve_step_size`, `stream_period`, `WindowManager` (the start of each window on the grid in time) and the two refusals of streams that cannot share a grid (`refuse_mixed_streams` and `rows_line_up`). The package `processors/` has the dataset of each processor in its own module (`continuous.py`, `spikes.py`, `binned.py` and `categorical.py`) on the base class of `base.py`. `categorical.py` also has `encode_categories`, the one encoder of categories that both routes of a plan call. `dataset.py` has `RowsDataset`, the rows of X and Y that a task trains on, with the shifter, the identity and the retention of the rows. The `__init__.py` of `processors/` declares what each processor is in `PROCESSORS`: the settings that it takes, whether its samples sit on a regular clock and the forms in which it builds its rows. Its `create_single_dataset` builds the windower of one stream. It also holds how `use_input_scaling=True` scales each kind of rows (`SCALING_OF_KIND`, `stream_kind_of` and `side_scaling`). `arrays.py` has the helpers that turn the data of a stream into a float32 tensor (`float_tensor`, `with_window_axis`, `_as_tensor` and `_ensure_cpu`). `shifters.py` has the windowing by sample number that implements the moves of a plan, and every shifter of rows: by sample number, on the grid in time, for the phases of rows thinned by a stride, and packed into the roles of a term. `offsets.py` holds the one path to the rows of every quantity defined by time offsets: `build_rows` (the rows a spec defines, through `build_offset_arrays`, and their geometry), `one_step_series` (streams onto one grid of rows one step wide that tile time, the one route of the records of a signal) and `grid_rows`. `check.py` has the check of the streams (`check_streams`). It reports the scale and the spread of each stream before rows are built. The report on the rows that reach the estimator is `estimate._warn_small_sample`, because it reads the grid, the split and the estimator of the call.

**`neural_mi/models/`** has the critics (`SeparableCritic`, `HybridCritic`, `ConcatCritic`), the encoders and `VariationalWrapper` in `embeddings.py`, and the reconstruction decoders in `decoders.py`. `BranchedEmbedding` is the X encoder of every term of a difference quantity. `term_tasks` (`analysis/estimate.py`) marks the task of every term of such a quantity as a term (`Task.term`). `estimate_terms` trains the terms in the order of their kind, the joint term first. The X of the joint term is the pair (rest of X, conditioning set). The plan packs this pair (`pack` in `data/plan.py`), or the quantity does so when it builds its rows by offset. `build_critic` then builds one branch per part of X from the call's encoder. Every stage that uses X takes the pair: `PairDecoder`, the augmentations, `ConcatCritic` and the nonparametric estimator. **`neural_mi/estimators/`** has the bounds in `bounds.py`, registered by name in `ESTIMATORS`. KSG is in `ksg.py` and registered in `NONPARAMETRIC`, with its conditional form in `NONPARAMETRIC_CONDITIONAL`. **`neural_mi/training/trainer.py`** has the training loop, the chunked evaluation and the epoch selection. `training/split.py` splits the rows of a task into training and held-out rows and chooses the rows that are evaluated. Its functions draw from the generator that they are given, so `dimensionality()` splits rows the way the trainer does. `training/optim.py` builds the optimiser and the scheduler. `training/spectrum.py` has the spectrum of the cross-covariance between the embeddings and its metrics. **`neural_mi/visualize/`** has the plots, the training animation and `figures.py`, which draws the figures of `Results.plot` and `Results.compare`. `FIGURES` and `OVERLAYS` hold the function of each figure that the view of a result names, so the package imports nothing from `neural_mi/analysis/`. **`neural_mi/generators/`** has the synthetic data.

---

## Design decisions

### One entry point, one pipeline

Every mode goes through `run()` and the same pipeline. The call is expanded into
configurations, axis values, repeats and the networks of each repeat. Each
network is trained and yields one record. The records of a repeat are combined:
unchanged for a single network, as a signed sum for a difference quantity, or by
a weighted extrapolation for a rigorous fit. The repeats are then aggregated
into one `dataframe` row per configuration and axis value. In its producer, a
mode declares only its networks and its combine step, so the shape of `Results`
is the same for every mode.

### One place for a default

Every setting's default is written once, in `BASE_PARAMS_SCHEMA` (`neural_mi/defaults.py`). `ParameterValidator.apply_defaults` fills the settings that a call leaves unset from it (`defaults.base_settings`). Code below `run()` reads a setting with `defaults.setting(params, name)`. This function falls back to that default. Below the public signatures, every signature default of a setting is `defaults.default_of(name)`. Only `run()` and the named quantities have literal defaults in their signatures. `tests/test_schema_defaults.py` checks the signatures of `Trainer` and of the encoder, decoder and critic classes against the schema and fails on any default written a second time as a literal.

`build_critic` uses only the settings in `models.factory.ARCHITECTURE_KEYS`. `save_network` saves exactly these settings with a network, so `extract_embeddings` rebuilds the network as it was trained. A value that pickle cannot store, such as a class defined inside a function, is saved as its name. `extract_embeddings` then requires that value in `base_params`.

### One unit conversion

Every network trains and reports in nats. `assemble.convert_record` converts the
information-valued entries once, after training and before anything is combined.
Components, nulls, ceilings and fits therefore all appear in the result in the
caller's units.

### Values that cannot be negative

The trainer sets a network's value to 0 when its held-out MI never rose above zero or its training value came out negative. The measured value stays in `train_mi_raw`. A combined value follows the same rule where it is formed, through `estimate._floor_at_zero`: in `_difference_rows` for conditional MI and transfer entropy, in `_fit_row` for an extrapolation, and in the precision rows. `estimate._floor_at_zero` keeps the measured value as `<key>_raw`. Wherever a repeat has a measured value, `assemble.aggregate` averages the measured values (`estimate_raw`, or `<col>_raw` for a column in `mean_cols`) and sets only the mean to 0 when it is negative. Elsewhere, it leaves the values reported as 0 out of `estimate_mean` and `estimate_std` and counts them in `n_zero_repeats`. The permutation test also summarises each trial with `aggregate`. A rung of the rigorous ladder of a difference takes its signed measured value (`quantity.rung`). `ladder._drop_rungs` leaves out only three kinds of rung: the rungs reported as 0 (their networks learned nothing), the NaN rungs (their term failed) and the rungs whose held-out curve did not resolve (`curve_diagnosis == 'not_resolved'`). For a difference, this curve is the curve of the joint term (`quantity.rung`). The function also leaves out every $\gamma$ that loses `max_failed_fraction` or more of its rungs for these reasons. Interaction information is signed and stays as measured.

Every quantity combined from separately trained networks goes through
`quantity.combine_terms`. Its callers are `quantity.combine_results` (every quantity that `estimate_terms` trains) and the `repeats` rows of `estimate._difference_rows`. The rungs of their rigorous ladders call the same functions on each chunk. `quantity.term_values` classifies
each network as measured, as having learned nothing (it enters as 0) or as
failed (its repeat is NaN). The line between the last two is
`epochs.stands_above_zero`. The trainer uses the same test to word its warning
about a negative training value, so the warning of a network and its place in a
combination agree. Before it uses a value, `combine_terms` compares the rows
that each term's task used (`data.rows.row_identity`). A plan's dataset carries
this identity from `RowPlan.identity`. The task's result keeps it under
`_row_identity`. The comparison covers the count of the rows and, wherever both
tasks know them, the origin and step of the grid, a digest of the start times of
the kept rows and Y's window (`data.rows.same_rows`). A repeat whose terms used
different rows is refused. This is the check that every term used the rows of
its plan.

### Settings that change the preparation of a call

A call prepares its data once. It builds the rows or leaves them to each task, records their geometry and runs the data check. Every configuration of its grid then trains on that preparation. Three kinds of grid key change the preparation itself. A processor parameter, such as `window_size`, changes the rows. `Model(use_input_scaling=...)` sets how the encoders scale each stream. `_estimate` works out this scaling once from the kind of rows that each stream gives. `Training(use_random_window_offset=...)` sets whether the rows are cut once for the whole call or by each task, so that they can move. `defaults.PREPARATION_SETTINGS` lists these last two settings. For a grid over any of these keys, `_run_preparation_grid` prepares the data once per combination of their values, runs the rest of the grid on each preparation and merges the parts with `merge_results`. Each part is a copy of the record of the call with the values of the part. Configurations keep the order of the full grid. Each configuration therefore computes what a separate call with its settings computes. `tests/test_grid_contract.py` checks this for every setting that a grid accepts. A window of a quantity defined by time offsets is a key of this grid, given as a list to its function or in `sweep_grid`, with one preparation of the rows for each value. A lag in the grid shifts X against the other streams for each value (`analysis.lag._shift_streams`). The pairs of one recording shift X against a copy of itself (`Mode.pairs_of_channels`). With `equalize_rows=True` every lag keeps as many rows as the lag with the fewest has. Each part names its saved networks with its values through the labels that every task adds to (`_model_labels`). A processor key that no stream's processor uses is refused.

A check or a message that runs once per call reads its settings from every configuration of the grid (`grid.grid_settings`) rather than from the base configuration alone. Examples are the count of held-out rows in the data check, the advice for a small dataset and the check that a sequential encoder has a time axis.

### The permutation null

A null trial reruns the mode's producer, with X moved in time, through the same
`produce()` call as the observed value. The null is therefore built from exactly
the rows that the observed value was built from. Moving the source leaves Y and
W in place, so Y's history in transfer entropy and the link between Y and W in
the conditional quantities are kept. The trials run through `run_tasks`, like every other list of independent work.

### Parallelism and seeds

Every list of independent work runs through `run_tasks` of `analysis/runner.py`, whether it holds configurations, repeats, lags, pairs, rigorous chunks, splits, permutation trials or the values of a quantity's window. A list with more than one task runs in a `spawn` pool when `n_workers` is above 1. Only the outermost such list gets the workers. A list inside one of its tasks runs in sequence and shows no progress bar of its own (`workers_for`). Every pool opens through `parallel.worker_pool`. The runner wraps the task function in `parallel.CapturedTask` and collects the results through `parallel.released`. A worker then hands back the warnings and log messages of its task so that they are raised again in the calling process at the caller's line. `repeats.collect_repeats` wraps every `run()`, named quantity and `create_dataset()`. It shows each kind of message once per call and counts the rest. In IPython, every call of a cell shares the count. On import, `repeats._group_repeats_by_cell` registers `pre_run_cell` and `post_run_cell` hooks that open and close it. `grouped_warnings()` opens the same shared count over a block. The count of a repeated warning is raised as a warning of the same category. The count of a log message is logged at its level.

A message that needs the user's attention (a result that may be off, a setting
not used as given, data that the library changed) is a `warnings.warn` with a
category and is documented in `reference/MESSAGES.md`. Logging is used only for
errors and for what the library did, at the info or debug level.
`test_docs_drift.py` checks that `logger.warning` is not used.

When an outer loop runs in parallel, any loop inside one of its units runs
with `n_workers=1` so that a pool never starts inside a pool.

Every seed comes from three things (`neural_mi/seeds.py`): the call's `seed`,
the repeat, and the role of a network or a draw in its estimate. The repeat is
the task's `repeat_id`. A call without one has the repeat 0. A role is a rung's
gamma and chunk, a dimensionality fit's channel split and width, or one draw
that a call makes outside its tasks: a channel split, the held-out rows of a
dimensionality call, the noise of `coding_precision()` or a permutation trial's
move of X. A plain network and the terms of a difference have no role. The
repeat alone seeds the shifts of the windows at each epoch and the order in
which the ladder deals its rows into chunks. A network's own seed sets its
initialisation, batch order and dropout, its split and its evaluation rows.
Nothing else enters a seed. A seed does not depend on a configuration's
settings, a task's place in the grid, the worker that runs it or whether a grid
runs as one preparation per value. Every configuration therefore runs a repeat
from the same seeds, as it would if each setting ran on its own with the seeds 0
to R-1. `tests/test_seeds.py` checks the rule.

### Tensors are three-dimensional

Inside the library, every stream is `(n_samples, n_channels, window)`.
Unwindowed 2-D input gains a trailing axis of 1. Image-like 4-D input passes
through unchanged.

### Blocked splits

The default split holds out `n_test_blocks` contiguous stretches spread over the
recording. It excludes from training a gap of `gap_fraction` of a block on
either side of each stretch, so correlated neighbouring windows cannot end up on
both sides of the split. A random split suits only independent samples.

### Preprocessing and the data check

`neural_mi/preprocessing.py` contains every transform of the data: the channel transforms, the autoregressive whitening and the interface that a transform of your own follows. `training.spectrum._whiten` (the embedding spectrum) and `ksg.prepare` use the same `ZScore`, `ZCA` and `Copula`. `data.streams.prepare` applies a `Preprocessing` to the streams of a call and runs the data check of `data/check.py` on the result. Every path calls it once before rows are built. `_estimate` calls it on the streams that a processor cuts and on rows given. `estimate.prepare_offsets` calls it on the series of a quantity defined by time offsets, after any grid and before `estimate.offsets_plan`. For a quantity defined by time offsets the engine leaves the check to `estimate.prepare_offsets`, so the series are checked once. The report on the rows (`estimate._warn_small_sample`) runs on every route, at the point where the route counts its rows: once in `_estimate` for rows cut there or passed in, at offset 0 for rows that each task cuts, once per preparation of a grid (`_run_preparation_grid`) and on the histories of transfer entropy (`tests/test_data_check_routes.py`).

### Rows in time order

Whatever builds rows from a time series records their geometry once, in the parameters that every task receives (`neural_mi/data/rows.py`). The record gives, in one unit, the distance between the starts of consecutive rows (`row_step`) and the stretch that one row covers (`row_span`). A processor records the geometry of its windows (`engine.py` when it windows once for the call, `task.py` when a task windows for itself). Rows built by offset get their geometry from the spec that builds them (`offsets.build_rows` and `offsets.spec_geometry`). `estimate.offsets_plan` records it in the settings of the call. Transfer entropy records it for its histories (`quantity.te_spec`). When windows shift, rows that a `stride` above one thins are built at every step. With `_row_phases`, each task then keeps one row in every `stride` (`shifters.RowPhaseShifter` moves the phase each epoch). A row whose moved version reads a missing row of the grid stays unmoved at that phase (`offsets._rows_left`). The record still gives the step of the kept rows. `data.rows.kept_rows` gives their count. Rows without the record, such as arrays passed in already built or samples in no order, are not known to be in time order. The record is reported per network in `repeats` and `details[config_id]['trainings']`. A plan records the geometry of its own grid (`RowPlan.geometry`).

Everything that depends on the time order uses the record and nothing else. The trainer's blocked split warns when its gap is shorter than the span of a row. Its random split warns when rows share samples, as does the split that `dimensionality()` shares across its fits. The gamma ladder cuts recorded rows into contiguous chunks through `ladder._Chunker`. A block shuffle moves blocks of rows, each as long as the span of one row. Whether rows move each epoch is a separate matter. The trainer takes it from the shifter that a dataset carries.

### The row plan

`run()` builds one `RowPlan` per call and processor configuration over every
stream that the call uses (`data/plan.py`). Each stream carries its processor
and every setting. `resolve_stream` resolves these settings once from the call's
parameters and the schema. The grid has the window and step of `one_grid`. A
plan cuts its rows in one of two ways (`RowPlan.route`). Streams on a regular
clock that start together and step together are windowed by sample number
(`shifters.BundleShifter`). Each stream then steps by a whole number of
its own samples, so two streams whose steps differ in time (0.5 s is 13 samples
at 25 Hz and 50 samples at 100 Hz) are not cut this way once they would move
more than half a sample apart. Any other plan puts every stream on one grid
in time, from the latest start to the earliest end, through the processors' own
datasets, and keeps a window only where every stream is valid. A plan of rows
that were built already (`'rows'`) packs them as given.

`TermRows` pairs the plan with a term's `Roles`. The roles name the streams that
make up the term's X (one stream, or a pair of the rest of X and the
conditioning set) and those that make up its Y. Every term takes its rows from
the plan through `TermRows`. Every term of a difference therefore takes the same
rows, the same kept windows and the same per-stream fits. Every task reads a `TermRows`, and `task.py` builds its dataset from it. `run()` builds one plan of the streams of every mode but transfer entropy, and `estimate.pair_plan` builds the plan of a pair. A plan that does not shift is cut once in `run()` (`RowPlan.materialize`), so its rows reach the tasks already built. A
plan that shifts reaches each task raw. Its dataset carries a shifter that draws
one offset per epoch within one step and moves every stream by it. The shifter
moves the streams either by sample number or, on the grid in time, by windowing
every stream again at the starts of the rows plus the offset
(`plan.GridShifter`). On the grid, a row that fails a stream's rule at that
offset keeps its unmoved windows. The rigorous ladder cuts a plan into the plans
of its chunks (`RowPlan.cut`). A chunk is built by the route of its parent and
contains the rows at its indices. A permutation trial moves X inside the plan
without moving its grid (`RowPlan.replace`).

The plan contains the rows but not what a task does with them. Each term's task draws the split, the rows that each epoch evaluates and the shifts from a split seed and a shift seed that every term of a repeat shares. These draws therefore match across the terms without the plan holding them. The quantities defined by time offsets build their rows from offsets (`offsets.build_rows`). With records of signals, they read their streams from the rows of the row plan with every window kept (`offsets.grid_rows`, through `data.create.prepared_rows`).

### Rigorous fits in $\gamma$

The ladder trains on chunks of $N/\gamma$ samples. For fixed $N$, the bias
$a/N_\text{chunk} = (a/N)\gamma$ is linear in $\gamma$. The fit and the
extrapolation to $\gamma = 0$ therefore work in $\gamma$
([THEORY.md](THEORY.md#correcting-it)). The dependent variable is the training
value of each chunk, for the same quantity that every other mode reports.

### Evaluation on clean, unshifted data

Augmentations apply only inside the training batch loop. Evaluation uses a
snapshot of the data taken before any window shift, so the reported values never
depend on an augmentation or on the last shift drawn. Within a batch, the image
augmentations run first, then the others and then the custom ones.

---

## Extending the library

To add an estimator, register an `EstimatorSpec` in `ESTIMATORS` in `neural_mi/estimators/__init__.py`. A bound on the scores of a critic goes in `neural_mi/estimators/bounds.py` with `trains_network=True`. An estimator that trains nothing is a function `(x, y, **options, seed)` that returns nats, as `ksg_mi` in `ksg.py` and `gaussian_mi` in `gaussian.py` are. Its conditional form `(x, y, z, **options, seed)` is its `conditional_fn`, and the difference quantities use it. `run_training_task` returns the value as `train_mi` before any network is built.

To add a processor, subclass `TemporalWindowDataset` of `neural_mi/data/processors/base.py` in a module of its own in `neural_mi/data/processors/`. The class takes a stream with every setting of its processor (`data.plan.resolve_stream`) and reads its settings from `stream.params`. Add the settings with their defaults to `PROCESSOR_DEFAULTS` in `neural_mi/defaults.py`. Then declare the record of the processor in `PROCESSORS` in `neural_mi/data/processors/__init__.py`. The record takes its settings from `PROCESSOR_DEFAULTS`, says whether the samples of the processor sit on a regular clock and lists its forms. A form names its dataset class, the settings that the class reads, the kind of rows that the class gives and how `use_input_scaling=True` scales them. `create_single_dataset` builds each stream with the class of its form and needs no edit. Document the parameters in [PARAMETERS.md](PARAMETERS.md) so that `tests/test_docs_drift.py` can check them against the schema.

To add an encoder, subclass `BaseEmbedding`. Declare in its `settings` the `Model` settings that it reads, and set the class attributes that describe it: `image_input`, `needs_time_axis`, `hidden_dim_list` and `needs_rectangular_input`. Register the class under its name in `ENCODERS` at the end of `neural_mi/models/embeddings.py`. If it has a decoder, register that in `DECODERS` at the end of `neural_mi/models/decoders.py`, and give the decoder the settings it reads in `reads`. The allowed values of `encoder` and `MODEL_SETTINGS` follow from the tables. Add any new setting to `BASE_PARAMS_SCHEMA` and give it a `default_of` default.

To add an analysis mode:

1. Write the procedure in a module under `neural_mi/analysis/` when it is more
   than a few lines.
2. Add a producer to the module of the procedure that returns its repeat rows through `estimate._produced(...)` with the columns to aggregate.
3. Add its config dataclass to `neural_mi/config.py`, export it from
   `neural_mi/__init__.py`, and add a parameter of its name to `run()`.
4. Declare it in `MODES`: its producer, its config, its settings with their types and defaults, the axis that it adds and its analysis. A new analysis gets a row of `ANALYSES`. The row says what the analysis does with a quantity of several terms, a grid, repeats, `rigorous`, a permutation null, returned embeddings, a call without Y and custom split indices. Give the reason for each request that it refuses. `refuse` quotes it. Name the function that prepares its own settings for its producer from the call (`prepare`) and the checks of its settings (`check`). Name its figure, its summary and its overlay (`figure`, `summary`, `overlay`) by their keys in `FIGURES`, `SUMMARIES` and `OVERLAYS`, and add a new figure or summary to its table. `run()`, the checks, the producers and the results all use the declaration, but none of them names a mode. A result carries the names of its declaration in its `view` (`view_of`). The row of its analysis is shown in [USING.md](USING.md#what-each-analysis-accepts). `tests/test_mode_registry.py` checks the table there against `ANALYSES`. `tests/test_contract.py` runs the mode with every kind of grid against the shared `Results` shape.
5. Document its config in [PARAMETERS.md](PARAMETERS.md) and the messages that
   it prints in [MESSAGES.md](MESSAGES.md). `tests/test_docs_drift.py` checks
   both.
