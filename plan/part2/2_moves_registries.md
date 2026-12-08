# Phases L and R: the moves and the registries

Phase L changes where code lives and nothing about what it does. At its end each module sits in
the layer that `plan/part2/README.md` gives it, `utils.py` is gone, and most imports inside functions
are gone with the cycles that they avoided. Phase R gives every kind of name that a user can pass
one table, and validation, the builders and the pages read that table.

No step of these two phases changes a number. Each step updates the imports of the tests that it
touches in the same commit, and shrinks the allowlists of S-03.

## Phase L: moves and layers

The table gives the destination of every module that moves or splits. Phase L does the moves
marked L. The moves marked E, W or T happen in those phases, because the code is rewritten there.

| Today | At the end | Step |
|---|---|---|
| `utils.py` | `units.py`, `devices.py`, `data/arrays.py`, `data/offsets.py`, `data/rows.py`, `models/factory.py`, `training/optim.py`, `training/spectrum.py`, `analysis/lag.py`, `parallel.py` | L-01 to L-05 |
| `embeddings_io.py` | `models/io.py` | L-04 |
| `augmentations.py` | `training/augmentations.py` | L-06 |
| the figures in `results.py` | `visualize/figures.py` | L-07 |
| the checks in `run.py` | `validation.py`, `data/check.py` | L-08 |
| the data check in `preprocessing.py` | `data/check.py`, `data/streams.py` | L-09 |
| `logger.py` | `messages.py`, `repeats.py`, `parallel.py` | L-10 |
| `analysis/offsets.py` | `data/offsets.py` | L-05 |
| `device.py` | `analysis/device.py`, then `analysis/runner.py` | L-12, E-01 |
| `analysis/sweep.py` | `analysis/quantity.py`, `analysis/estimate.py`, `analysis/runner.py`, `analysis/grid.py` | L-11, E-01 to E-03 |
| `analysis/conditional.py`, `interaction.py`, `transfer.py` | `analysis/quantity.py`, `analysis/estimate.py`, `quantities.py` | E-02 to E-04 |
| `analysis/rigorous.py` | `analysis/ladder.py` | E-06, E-07 |
| `run.py` | `engine.py` | E-14 |
| `data/handler.py`, `data/static.py` | `data/create.py`, `data/dataset.py` | W-02 to W-04 |
| `data/temporal.py` | `data/processors/` | W-05 |
| `data/shift_windowing.py` | `data/shifters.py`, `data/grid.py` | W-01, W-09 |
| `data/views.py` | deleted | X-02 |

### L-01 One module for units

**Why.** The conversion between nats and bits is written in five places: `utils.py:511`,
`analysis/assemble.py:58`, `results.py:610`, `training/trainer.py:493` and
`generators/oracle.py:41` (again at line 508). The constants agree today. The rule for when to
convert is coded three times and can drift.

**Change.**
1. Add `neural_mi/units.py` with the constant `NATS_TO_BITS` and one function that returns the
   scale and the name for a unit.
2. Move `mi_report_units` (utils.py:478-511) there, and make the four other places import the
   constant.

**Tests.** Update the tests that import `mi_report_units` from `utils`.

**Done when.** `grep -rn "log(2" neural_mi/` shows only `units.py`.

### L-02 The tensor helpers and the device helper leave `utils.py`

**Why.** `float_tensor`, `with_window_axis`, `_as_tensor`, `_is_spike_input` and `_ensure_cpu`
(utils.py:43-128) are data helpers. A module that imports one of them from `utils` also imports
every model class (utils.py:19-25).

**Change.**
1. Move the five functions to `data/arrays.py`.
2. Move `get_device` (utils.py:61) to a new `neural_mi/devices.py`.
3. Update the importers: `run.py`, `quantities.py:55`, `data/plan.py:251`, `analysis/modes.py:553`,
   `analysis/sweep.py:26`, `analysis/pairwise.py:37`, `analysis/rigorous.py:32`,
   `analysis/task.py:13`, `analysis/dimensionality.py:31`, `data/temporal.py:6`, `data/static.py:6`
   and `embeddings_io.py:31`.

**Done when.** No module of `data/` imports `neural_mi.utils`.

### L-03 The optimiser builder and the spectrum functions move to `training/`

**Why.** `build_optimizer_and_scheduler` (utils.py:1013-1120) and the spectrum functions
`_whiten`, `cross_covariance_svd`, `compute_cross_covariance_spectrum`,
`compute_cross_covariance_rotation` and `compute_spectral_metrics` (utils.py:1123-1241) are
called only by the trainer and the task.

**Change.** Move the first, with `_OPTIMIZERS` and `_SCHEDULER_NAMES` (utils.py:1003-1010), to
`training/optim.py`. Move the others to `training/spectrum.py`.

**Done when.** The two new modules exist and `utils.py` no longer defines these names.

### L-04 The critic factory and the network files move to `models/`

**After Part 1.** The list of item 1 misses two names of the same block, `_ONE_WIDTH_ENCODERS`
(utils.py:516, added by step B-08 of Part 1) and `_names` (utils.py:651). Move them as well, because
L-05 deletes `utils.py`.

**Why.** The functions that build a critic sit in `utils.py:469-1001`, outside the package that
holds the classes they build. `run.py:204` imports four private names of that block
(`_EMBEDDING_CLASSES`, `MODEL_SETTINGS`, `_accepts_kwarg` and `_names`).

**Change.**
1. Move to `models/factory.py`: `_accepts_kwarg`, `check_custom_critic`, `critic_recipe_takes`,
   `_scaling_modes`, `_scaled_input`, `encoders_scale`, `_custom_critic`, `build_critic`,
   `_library_critic`, `_EMBEDDING_CLASSES` (utils.py:30), `MODEL_SETTINGS` (utils.py:522),
   `ARCHITECTURE_KEYS` and the `CRITIC_*` constants.
2. Move `embeddings_io.py` to `models/io.py`. Keep `nmi.extract_embeddings` exported.
3. Remove the imports inside functions in `models/critics.py` that have no cycle to avoid.

**Tests.** `build_critic` is imported from `neural_mi.utils` in 13 test files, and 4 test files
patch `analysis.task.build_critic`. Update each.

**Done when.** `utils.py` contains none of these names and `embeddings_io.py` is gone.

### L-05 Rows by offset move to `data/offsets.py`, and `utils.py` is deleted

**After Part 1.** The search of Done when also matches `CHANGELOG.md`, where the old name is
history. Leave that file out of the search. `reference/INTERNALS.md` names `neural_mi/utils.py` at
lines 34, 377 and 379. These lines follow in this step.

**Why.** The builder of rows by offset is split between `utils.build_offset_arrays`
(utils.py:172-317) and `analysis/offsets.py`. It is a data concern that the named functions and
the row plan both need.

**Change.**
1. Create `data/offsets.py` from `build_offset_arrays`, `validate_stride`, `validate_window`
   (utils.py:129-170) and the whole of `analysis/offsets.py`.
2. Move `_shift_data` (utils.py:318-468) to `analysis/lag.py`, its only caller.
3. Move `warn_if_blocked_split_leaks` and `warn_if_random_split_leaks` (utils.py:1244-1294) to
   `data/rows.py`.
4. Move `_configure_multiprocessing` (utils.py:68) to `parallel.py`, its only caller.
5. Delete `utils.py`, and remove `utils` from the imports and from `__all__` in
   `neural_mi/__init__.py`.

**Tests.** `neural_mi.utils` is named in 16 test files and `build_offset_arrays` 18 times in one.
Update each. Keep `tests/test_utils.py` and change its imports.

**Pages.** `reference/USING.md:1314` and five docstrings (quantities.py:328, 991 and 1007,
analysis/offsets.py:5 and 34) name `neural_mi.utils.build_offset_arrays`.
Point them to `neural_mi.data.offsets.build_offset_arrays`.

**Done when.** `neural_mi/utils.py` does not exist and `grep -rn "neural_mi.utils\|nmi.utils"`
over the repository shows nothing.

**As executed.** The search of **Done when** leaves out `CHANGELOG.md` and the files of `plan/`, because both record the history. `data/offsets.py` imports `config`, `defaults`, `data.handler` and `data.rows` at its top, because none of them imports it back. `modes.py` and `dimensionality.py` import their helpers at their tops as well. Seven entries leave the list of imports inside functions of `tests/test_layers.py`. `_configure_multiprocessing` calls the `multiprocessing` of the standard library under that name, because `parallel.py` binds `mp` to `torch.multiprocessing`. `tests/public_surface.txt` loses `utils`.

### L-06 `augmentations.py` moves to `training/`

**Why.** Only the trainer applies augmentations, in `Trainer._step`.

**Change.** Move the file to `training/augmentations.py` and update the trainer and
`tests/test_augmentations.py`.

**Done when.** `neural_mi/augmentations.py` does not exist.

### L-07 The figures leave `results.py`

**After Part 1.** Drop item 4. `Results.plot` and `Results.compare` (results.py:756-887) call pyplot
themselves and name `plt.Axes` in their signatures, so the import at line 21 stays.

**Why.** `results.py` contains thirteen drawing functions beside the `Results` class, and
`analysis/modes.py:35-38` imports them by their private names.

**Change.**
1. Move `_draw_training`, `_draw_axis_curve`, `_draw_extrapolation`, `_bars`, `_draw_components`,
   `_draw_directions`, `_draw_precision`, `_draw_matrix`, `_draw_dimensionality`,
   `_one_repeat_each`, `_overlay_training`, `_overlay_extrapolations` and `_overlay_curves`
   (results.py:106-459) to `visualize/figures.py`.
2. Keep the summary functions (`_summary_*`, `_fit_lines`, `_unreliable_reasons`) in
   `results.py`, since they produce text.
3. Give `_draw_extrapolation` and `_overlay_extrapolations` one helper for the code that they
   repeat (results.py:168-173 and 414-417).
4. Remove the module-level import of pyplot from `results.py` (line 21).
5. Change the import in `modes.py`. It still points upward, and E-11 removes it.

**Tests.** Update `tests/test_results.py` and `tests/test_visualize.py` where they import a
drawing function.

**Done when.** `grep -n "^def _draw\|^def _overlay" neural_mi/results.py` shows nothing.

**As executed.** Item 4 is dropped, as "After Part 1" says. The helper of item 3, `_ladder_and_fit`, also keeps the rungs of the combined value of a quantity of several terms. `_draw_extrapolation` did this before and `_overlay_extrapolations` did not, so the overlay of such results drew and averaged the rungs of every term. `_heatmap` of X-11 is in `visualize/plot.py` beside `plot_sweep_heatmap`, because `figures.py` imports `plot.py` at its top and the two would otherwise import each other. `figures.py` calls the public plots through the module `plot`, so that the tests that patch them keep working. `Results.plot` and `Results.compare` import a figure inside the method, and `modes.py` imports the figures at its top, as item 5 says. These three imports point upward. They are new entries of `tests/test_layers.py`: the one of `modes.py` with the tag E-11, the two of `Results` with the tag E-14 like the other imports of `Results.plot`. Thirteen entries of the moved figures leave the lists.

### L-08 The setting checks and the data reports leave `run.py`

**After Part 1.** `tests/test_data_check_routes.py` patches `_warn_small_sample` on the `run` module
(lines 31-37), so it follows the move with the three test files that the step names.

**Why.** `run.py` contains about 450 lines of setting checks (49-497) and about 180 lines of
reports on the data (1613-1794). `analysis/modes.py:552` imports `_warn_small_sample` and
`_encoders_scale` back from `run`, and `validation.py:364` and `modes.py:39` import each other.

**Change.**
1. Move to `validation.py`: `_stream_processors`, `_normalise_grid`, `_check_grid`,
   `_unread_model_settings`, `_rotation_settings_ignored`, `_default_critic`, `_unread_settings`,
   `_warn_ineffective_settings`, `_check_requests`, `_check_estimator_params` and
   `_check_custom_split`.
2. Move to `data/check.py`: `_deferred_window_count`, `_held_out_count`, `_report_rows`,
   `_warn_small_sample` and `_warn_if_shift_windows_dead`. Keep `_encoders_scale` with the
   caller and pass its value in, because it reads the model settings.
3. Move `permutation._spike_population_extent` to `data/`, since `run.py:1622` imports it from
   `permutation`.
4. Move each mode's own check (`check_lag_settings`, `check_precision_settings`,
   `check_dimensionality_settings`, `check_rigorous_settings`) from `validation.py` to the module
   of its procedure. `validation.py` can then import `MODES` at module level.

**Tests.** Three test files import a report from `neural_mi.run`
(`tests/test_preprocessing.py:300`, `tests/test_one_reaction.py:17`,
`tests/test_shared_encoder.py:71`). Update them.

**Done when.** `modes.py` has no import of `neural_mi.run`, and `validation.py` imports `MODES`
at module level.

**As executed.** `_grid_settings` and `_listed` move to `data/check.py` with the reports that use them. `run.py` imports them from there. `_encoders_scale` is in `models/factory.py` beside `encoders_scale`, because it reads the model settings and both `run.py` and `modes.py` call it. Each caller passes its value to `_warn_small_sample` as `encoder_scales`. `_spike_population_extent` of item 3 is in `data/check.py`. `run.py` and `modes.py` call the data check through the module, so `tests/test_data_check_routes.py` spies on `neural_mi.data.check`. `precision.py` imports `ParameterValidator` inside `run_precision_analysis`, because `validation.py` imports `MODES` at its top and the import at the top of `precision.py` would close a cycle. E-12 removes that import. The data check reads the grid (`split_grid` of `analysis/assemble.py`), the split (`held_out_rows` and `too_few_held_out` of the trainer) and the table `NONPARAMETRIC` of the estimators. All three are in higher layers than `data/`. The reports import them inside their functions, as `run.py` did, and four new entries of `tests/test_layers.py` carry the tag E-14. T-01 and R-03 move these names but leave the dependency, so E-14 needs a decision for them. Sixteen entries leave the lists of S-03, among them every entry tagged L-08.

### L-09 The data check leaves `preprocessing.py`

**After Part 1.** `apply_preprocessing` (preprocessing.py:367) calls `stream_kind` at line 401. Once
`stream_kind` is in `data/check.py`, that call is an import from `data/`, and the check of Done when
fails. Keep `stream_kind` in `preprocessing.py`, or give `apply_preprocessing` the kind of each
stream as an argument.

**Why.** `preprocessing.py` contains the transforms and also the data check, with about 230
lines of warning text. `estimators/ksg.py:66`, `models/embeddings.py:1241` and the spectrum
functions reuse the transforms.

**Change.**
1. Move `check_streams`, `check_settings` and `stream_kind` to `data/check.py`.
2. Move `prepare`, the function that applies the transforms and then runs the check, to
   `data/streams.py`.
3. Keep the transforms, `resolve`, `describe` and `constant_channels` in `preprocessing.py`. It
   stays a public module, because `reference/USING.md:956` names `neural_mi.preprocessing.PCA`.
   N-07 renames the module to `nmi.transforms` and the class `ZScore` to `Standardize` (the
   owner, 4 Dec 2026).

**Tests.** Update the imports in `tests/test_preprocessing.py` and
`tests/test_data_check_routes.py`.

**Done when.** `preprocessing.py` imports nothing from `data/`.

**As executed.** `stream_kind` stays in `preprocessing.py`, the first way that "After Part 1" gives, because `apply_preprocessing` calls it. `data/check.py` imports it from there with `ARWhitening`, `constant_channels` and `describe`. The helpers of `check_streams` move with it (`_fmt`, `_channel_view`, `_channel_moments`, `_shapes`, `_channels`, `_warn_unit_scale`, `_warn_spread` and `_SAME_WEIGHT`). `run.py`, `quantities.py` and `modes.py` import `check_settings` and `prepare` at their tops, so three entries leave the list of imports inside functions of `tests/test_layers.py`. `tests/test_data_check_routes.py` imports nothing that moved in this step.

### L-10 `logger.py` becomes `messages.py`, and its three jobs separate

**After Part 1.** X-09 deletes `set_verbose` before this step. The private `_kind` (logger.py:188)
belongs to the grouping of repeated messages and moves to `repeats.py` with it.
`tests/test_epoch_rule.py:16` imports it and follows.

**Why.** `from .logger import logger` in `neural_mi/__init__.py:17` makes the package attribute
`logger` hide the module of the same name, so `import neural_mi.logger as m` returns the
`Logger` object. `tests/test_run.py:367` works around this with `importlib`. The module also
does three jobs and needs torch and tqdm to be imported (logger.py:67, 467).

**Change.**
1. Rename the module to `messages.py`. It keeps the logger, `set_verbosity`, `call_verbosity`
   and `user_stacklevel`.
2. Move `collect_repeats`, `grouped_warnings` and `_group_repeats_by_cell` to `repeats.py`. Call
   `_group_repeats_by_cell()` at the end of that module, and remove the private import and the
   call from `neural_mi/__init__.py:18` and `:43`.
3. Move `CapturedTask` and `released` to `parallel.py`.
4. Replace `neural_mi.logger` by `neural_mi.messages` in every importer.

**Tests.** Remove the `importlib` workaround in `tests/test_run.py:367`. Update
`tests/test_repeated_messages.py`.

**Pages.** `docs/source/api_reference.rst:107-109` names functions of `neural_mi.logger`.

**Done when.** `import neural_mi.messages` returns a module and `neural_mi/logger.py` does not
exist.

**As executed.** `repeats.py` holds the whole grouping of repeated messages: `_kind` and the other private helpers, `groups_repeats`, `collect_repeats`, `grouped_warnings` and the hooks of a notebook cell. It calls `_group_repeats_by_cell()` at its end. `parallel.py` holds `CapturedTask` and `released` with their helpers (`_ListHandler`, `_Captured`, `_category` and `_caller_location`). The flag `_in_worker` belongs to the grouping and stays in `repeats.py`. `CapturedTask` sets it through `repeats._enter_worker()`. 38 files of the package and the tests import from the new modules. The one entry of `tests/test_layers.py` that named `logger` names `messages`.

### L-11 One module for grids

**Why.** The product of a grid is written four times (`sweep._product_dict` at sweep.py:29,
`assemble._product` at assemble.py:124, rigorous.py:837 and rigorous.py:779-780). The hashing
of a grid value is written twice (`assemble._hashable` at line 164 and `task._make_hashable` at
line 69).

**Change.** Create `analysis/grid.py` with one product and one hashing function, and move
`split_grid`, `config_lookup`, `split_preparation` (assemble.py:78-150) and `merge_grid_values`
(sweep.py:36-62) there.

**Done when.** `grep -rn "itertools.product" neural_mi/analysis/` shows only `grid.py`.

### L-12 `device.py` moves next to the code that it times

**Why.** `device.py` sits at the top level but calls `analysis.task.run_training_task`
(device.py:75), so a low module calls a higher one.

**Change.** Move the file to `analysis/device.py` and update `analysis/sweep.py:21`,
`analysis/rigorous.py:27`, `analysis/precision.py:18`, `analysis/dimensionality.py:27`,
`analysis/lag.py:11` and `tests/test_device.py:13`. E-01 later folds it into the runner.

**Done when.** `neural_mi/device.py` does not exist.

### L-13 Remove the imports inside functions that only avoided a cycle

**Why.** After the moves above, many imports inside functions avoid nothing.

**Change.** For each entry of the second allowlist of S-03 that is tagged with a step of this
phase, move the import to the top of its module and delete the entry. Leave the entries that
phases E and W remove.

**Done when.** The allowlist contains only entries tagged E or W, and the optional packages.

**As executed.** A script lifted the 50 imports tagged L-13 to the top of their modules, merging each with an import of the same module there and leaving any name that would collide with a name of the module. No name collided. A fresh import of the package from fourteen entry points succeeded, so no lift closed a cycle. Five test files patched a function in the module that defines it, and the import at call time had picked up the patch. They now patch the function in the module that calls it: `analysis.task` for `build_decoder` and `try_build_row_phase_dataset`, `analysis.modes` for the analyses of `rigorous` and `precision`, and `run` for `produce`. The list of imports inside functions holds 36 entries: 19 tagged W-09, 6 tagged E-11, 1 tagged E-12 and 10 tagged E-14. Optional packages need no entry, as S-03 explains.

## Phase R: registries

A registry is one table that maps each name a user can pass to what implements it. Today the names
of the encoders are listed in about eight places, so adding an encoder takes about eight edits. Each
step below leaves one table and makes every other place read it.

### R-01 Encoders

**After Part 1.** `_ONE_WIDTH_ENCODERS` (utils.py:516), added by step B-08 of Part 1, is one more
list of encoder names. The attribute `hidden_dim_list` of item 2 replaces it.

**Why.** The encoder names are written in `utils._EMBEDDING_CLASSES` (utils.py:30),
`validation.ALLOWED_VALUES` (validation.py:46), the chain in `decoders.build_decoder`
(models/decoders.py:560-593), `_4D_NATIVE` (analysis/task.py:242), a list at
`analysis/dimensionality.py:241-242`, the checks for a time axis (run.py:1353,
analysis/sweep.py:172) and comments in `config.py:87` and `defaults.py:129`.

**Change.**
1. Keep one table `ENCODERS` in `models/`, from name to class. A-11 lets the table also resolve
   the name of a network of torchvision, and removes the entry `'pretrained_backbone'`.
2. Give `BaseEmbedding` the class attributes that replace each special case: `image_input` (true
   for `cnn2d`, `mlp` and `pretrained_backbone`, and after A-11 for every network of
   torchvision), `needs_time_axis` (true for `gru` and `lstm`) and `hidden_dim_list` (true for
   `mlp`, `cnn`, `cnn2d` and `tcn`). Establish first what the list at `dimensionality.py:241`
   asks, and add an attribute for it.
3. Replace the chain in `build_decoder` by a table `DECODERS` from encoder name to decoder
   class, in `models/decoders.py`.
4. Derive the allowed values in `validation.py` from `ENCODERS`.
5. Turn each `settings` dict into a frozenset, since every one maps each key to itself, and
   compute `MODEL_SETTINGS` as their union.
6. Keep the meaning of an empty list of widths. A list in `hidden_dim` sets the number of hidden
   layers by its length, so an empty list asks for no hidden layer. B-24 of Part 1 made this the
   reading of the library (owner, 5 Dec 2026). `Model(hidden_dim=[])` builds the linear MLP that
   `n_layers=0` builds. An info message says so. The CNN, the CNN2D and the TCN refuse an empty
   list. `hidden_dim_y=[]` gives Y a linear encoder. `hidden_dim_head=[]` is refused, because the
   head of the hybrid critic needs a hidden layer. B-24 added the tuple `_LIST_ENCODERS` beside
   `_ONE_WIDTH_ENCODERS` (utils.py). Replace both by the attribute `hidden_dim_list` of item 2.

**Tests.** Add a test that every key of `DECODERS` is a key of `ENCODERS`. The tests of item 6 exist
(`tests/test_network_settings.py`, `TestAnEmptyListOfWidthsIsNoHiddenLayer`). They pass after the
move.

**Pages.** `reference/INTERNALS.md:375-379` tells a contributor to edit `utils` and `validation` by
hand. Rewrite it for the table.

**Done when.** `grep -rn "'lstm'" neural_mi/ --include=*.py` shows the table and the class only.

**As executed.** `ENCODERS` sits at the end of `models/embeddings.py`, beside the classes. The list at `dimensionality.py:241` asks whether an encoder reads its input as a rectangle of known axes, so that it cannot take the triangular sets of pixels of a diagonal split. The same fact makes the task refuse an image for `'cnn'` and only warn for a sequential encoder, so one attribute, `needs_rectangular_input`, serves both. It is true for the CNN and the CNN2D. `hidden_dim_list` has three values, so that every encoder keeps its behaviour. It is `True` for the four encoders that take a list, `False` for the four of one width that the factory refuses a list for, and `None` for `deepsets` and `pretrained_backbone`, which read `hidden_dim` themselves. The head of `pretrained_backbone` is an MLP that takes a list, so a refusal would break principle 2. `MODEL_SETTINGS` is the sorted union of the settings of the encoders, the same twelve names in alphabetical order. The search of **Done when** finds `'lstm'` in the two tables, `ENCODERS` and the `DECODERS` of item 3. The test of item 3 is in `tests/test_decoders.py`.

### R-02 Critics, optimisers, schedulers and activations

**Why.** `validation.py:45` repeats `critics.CRITICS` (models/critics.py:493), and
`validation.py:51-52` repeats the optimiser and scheduler maps (utils.py:1003-1010). The
activations are already derived from `ACTIVATIONS`.

**Change.** Derive the three lists in `validation.py` from the tables.

**Done when.** `ALLOWED_VALUES` contains no literal list for these three kinds.

### R-03 Estimators

**Why.** The estimators are spread over three tables (`ESTIMATORS`, `NONPARAMETRIC`,
`NONPARAMETRIC_CONDITIONAL`), an identity check in the trainer
(`self.estimator_fn is infonce_lower_bound`, training/trainer.py:942 and 1107) and nine branches
on `'ksg'` or on `NONPARAMETRIC` (run.py:340, 459, 920 and 1681, analysis/task.py:291,
analysis/rigorous.py:669, analysis/sweep.py:281, device.py:54, validation.py:50). The bounds
`tuba_lower_bound` and `nwj_lower_bound` (estimators/bounds.py:30-76) take the same matrix of
scores as InfoNCE, but no table names them, so they cannot be selected.

**Change.**
1. Declare one record for each estimator in `estimators/__init__.py`.

   ```python
   @dataclass(frozen=True)
   class EstimatorSpec:
       name: str
       fn: Callable
       trains_network: bool
       conditional_fn: Optional[Callable] = None
       log_n_ceiling: bool = False
   ```
2. Replace each branch by the property that it asks about. The trainer's identity check reads
   `log_n_ceiling`. The branches on KSG read `trains_network` or `conditional_fn`.
3. Register the TUBA and NWJ bounds as `'tuba'` and `'nwj'`. Establish first that each trains
   on the data of a snapshot case.

**Tests.** Update `tests/test_estimators.py` and `tests/test_ksg.py` where they read the three
tables. Add a test that every registered name runs through `run()`.

**Pages.** Add the two names to the row of the estimator in `reference/PARAMETERS.md`, and say
there which estimators the oracle tests cover.

**Done when.** `grep -rn "NONPARAMETRIC\|is infonce_lower_bound" neural_mi/` shows nothing.

**As executed.** A helper `trains_network(name)` reads the record for the branches that ask whether a call trains a network. A name that no record has counts as one that trains, as it did when the branches asked `name in NONPARAMETRIC`. The trainer receives the function of the estimator, so it finds the record of that function and reads `log_n_ceiling`. Established first: on the data of the snapshot case `estimate_rows`, `'tuba'` and `'nwj'` each trained and gave a finite estimate. After six epochs TUBA gave 0.062642 bits and InfoNCE 0.062578 bits, so TUBA trains with its own bound. The tests of `tests/test_estimators.py` and `tests/test_ksg.py` read no table, so only the new test reads `ESTIMATORS`.

### R-04 Processors

**Why.** What a processor is, is written in `PROCESSOR_DEFAULTS` and `PROCESSOR_PARAMS_SCHEMA`
(defaults.py), the chain in `create_single_dataset` (data/handler.py:626-662), `REGULAR`
(data/plan.py:45), and `stream_kind_of` with `SCALING_OF_KIND` (defaults.py).

**Change.** Declare one record for each processor, with its dataset class, its settings with
their defaults, whether its clock is regular, and the kind of rows that it gives. Make the five
places read the record.

**Done when.** `create_single_dataset` contains no chain over processor names.

**As executed.** The record lives in the new module `data/processors.py`. W-05 turns this module into the package `data/processors/`. The defaults stay in `PROCESSOR_DEFAULTS`. The record takes its settings from there. The dataset classes read their defaults from that table for their own arguments. The record imports the classes, so the table cannot move into the record without a cycle. A form holds the dataset class, the kind of its rows and the scaling of that kind, so `SCALING_OF_KIND` follows from the forms. Only the kind `'mixed'` is written there by hand. `stream_kind_of`, `stream_scaling`, `scaled_streams` and `side_scaling` read the record, so they moved with it. The class of a form reads each setting that it names as an argument. The argument `normalize` of `BinnedSpikeDataset` became `normalize_bins` for this (decision 4 of CLAUDE.md, one name for a setting). The two warnings of the spike processor moved to the new module. The field `warn` of its record names them. W-06 drives them from the forms. `REGULAR` and `_REGULAR_GRID_TYPES` became the helper `regular_clock(name)`.

### R-05 The small sets of names

**After Part 1.** The reason is stated too broadly. `ALLOWED_VALUES` (validation.py:44-56) writes
the split modes, the units, the norm layers and the input scaling as literals. The epoch rules
(training/epochs.py:43), the values of `split_method` (analysis/dimensionality.py:38) and the names
of the transforms (preprocessing.py:283-284) are already constants beside their code and are checked
there. The step therefore covers the four literal lists, and the kinds of norm layer that
models/embeddings.py:39 writes again.

**Why.** `ALLOWED_VALUES` (validation.py:44-56) also repeats the split modes, the values of
`split_method`, the corruption methods, the epoch rules, the names of the transforms, the
permutation shuffles, the units, the norm layers and the pooling of the CNN.

**Change.** Keep each set as a constant next to its implementation and import it in
`validation.py`.

**Done when.** `ALLOWED_VALUES` is built only from imported constants.

**As executed.** The split modes are `SPLIT_MODES` in `training/trainer.py`. The units are `UNITS` in `units.py`. The values of `input_scaling` are `INPUT_SCALINGS` in `data/processors.py`, beside `stream_scaling`. The values `'auto'` and `'none'` of `norm_layer` build no norm layer. `norm_layer_of` reads them in `defaults.py`, so they are the constant `NO_NORM_LAYER` there. The kinds that `_make_norm` builds are `NORM_LAYERS` in `models/embeddings.py`. `None` stays in `ALLOWED_VALUES` as the value of a setting that is not set, as it does for the schedulers and the activations.

### R-06 A test that the registries and the validator agree

**After Part 1.** `tests/test_docs_drift.py` reads no list of allowed values. It compares the config
fields, the arguments of `run`, the settings of the processors and the messages with the schemas.
Drop the second sentence of the Change, and keep the new test.

**Why.** The registries only help if nothing lists the names again.

**Change.** Add a test that every name of a registry passes validation, and that every value the
validator allows comes from a registry. Establish first how `tests/test_docs_drift.py` reads the
allowed values for `reference/PARAMETERS.md`, and make it read the registries.

**Done when.** The new test passes, and adding a name to a registry needs no other edit for
validation to accept it.

**As executed.** The test is `tests/test_registries.py`. It maps each of the ten settings of `ALLOWED_VALUES` to the tables of its values and fails when a setting has no entry there. It checks that the check allows exactly the names of the tables, in their order, and that each name passes `ParameterValidator`. It also checks that every processor of `PROCESSOR_DEFAULTS` has a record in `PROCESSORS` and passes the check of its settings. Two places still compare the processor of a stream with the names `'continuous'`, `'categorical'` and `'spike'`. `DataValidator` checks the form of the data with them and passes a processor that it does not name. `_shift_data` of `analysis/lag.py` shifts the data with them and refuses a processor that it does not name. E-10 moves the shift of a lag into the preparation loop of the engine.
