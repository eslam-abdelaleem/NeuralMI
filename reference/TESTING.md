# Testing

This page describes how the test suite is laid out and where to look when something breaks.

## Contents

- [Running the tests](#running-the-tests)
- [Three tests that guard every change](#three-tests-that-guard-every-change)
- [Test map](#test-map)
- [Where to look when something breaks](#where-to-look-when-something-breaks)
- [Principles](#principles)

---

## Running the tests

```bash
pip install -e ".[test]"      # or ".[dev]" for every optional part

pytest                        # the whole suite
pytest -m "not slow"          # skip the long accuracy runs
pytest -n0 -v                 # serial, for a debugger
pytest tests/test_end_to_end.py -v   # one file
pytest tests/test_end_to_end.py::test_mi_returns_results_with_float -v
pytest --cov=neural_mi        # coverage report
```

With `addopts = -n auto` in `pytest.ini`, pytest-xdist spreads the tests across cores by default. The suite is bound by training, so running in parallel cuts the wall time several-fold. Pass `-n0` to turn it off for `pdb`.

The long accuracy runs that need real convergence to assert a result are marked with `@pytest.mark.slow`. Under `-n auto`, the longest single test sets the shortest possible wall time. Deselecting the slow tests shortens a run substantially but still exercises every module. `pytest --collect-only -m slow` lists those tests. `--durations=20` ranks the slowest ones.

A test that checks an estimate against an exact value uses the default model and training (the configuration that the documentation describes). A test that checks plumbing (shapes, routing, refusals, messages) uses a small network and a few epochs for speed.

CI runs the suite with the latest release of every dependency on Python 3.11, 3.12 and 3.13. A second job pins every dependency at the lowest version stated in `pyproject.toml` and runs the suite on Python 3.11, so a change that needs a newer release fails there first.

---

## Three tests that guard every change

Three tests check what a change must keep, whatever it is about: the numbers of a set of small calls, the layers of the package and its public surface. Each one fails with the place that changed and has one command that records a change made on purpose.

### The snapshot of small calls

`tests/test_characterisation.py` runs the 66 cases of `tests/characterisation/cases.py` and compares their numbers with `tests/characterisation/snapshot.json`, within a relative tolerance of 1e-6. Each case calls the library once on small synthetic data with a fixed seed, on the CPU and with a few epochs. The cases cover the analyses, the functions of the quantities, three estimators, every form of data, the shift of windows, a grid, the rigorous correction, the permutation test, the decoder, the returned embeddings and a pool of two workers. Every case draws its data from its own generator, so its numbers do not depend on the cases that ran before it.

A change that only moves or merges code must leave every number as it is. The snapshot stores the numbers of one machine, because training amplifies the rounding differences between machines. The test therefore skips on a machine whose platform or versions of Python, torch or numpy differ from the fingerprint that the snapshot stores. A change that alters a number on purpose writes the snapshot again and lists the cases whose numbers changed in its commit message:

```bash
python -m tests.characterisation.record            # write snapshot.json
python -m tests.characterisation.record --twice    # run every case twice and list the cases that differ
```

### The layers

`tests/test_layers.py` reads every module of the package and collects each import of another module of the package. A module imports only from its own layer and from the layers below it ([INTERNALS.md](INTERNALS.md#the-layers)). No module of the package is imported inside a function, because such an import hides a cycle. `LAYERS` in the test gives the layer of every module, so a new module needs its line there.

### The public surface

`tests/test_public_surface.py` builds the public surface from the package and compares it with `tests/public_surface.txt`. The surface is what a user can name: the names in `neural_mi.__all__`, the parameters of each public function with their defaults, the fields of each public dataclass with their defaults and the parameters of `Estimator`. A change of the surface that is meant writes the file again, so that the diff of the file shows the change:

```bash
python -m tests.test_public_surface
```

---

## Test map

Each file covers one functional area. Run `pytest --collect-only -q` for the current totals.

### Numbers and structure that a change keeps

| file | covers |
|---|---|
| `test_characterisation.py` | the numbers of the 66 small calls of `tests/characterisation/cases.py` stay as they are ([the snapshot of small calls](#the-snapshot-of-small-calls)) |
| `test_layers.py` | every module of the package sits in one layer of `LAYERS` and imports only from its own layer and the layers below it. No module of the package is imported inside a function ([the layers](#the-layers)) |
| `test_public_surface.py` | the public surface is the one recorded in `tests/public_surface.txt` ([the public surface](#the-public-surface)) |
| `test_registries.py` | every value that the check of the settings allows comes from a table of the code, and every name of a table passes the check. The tables are those of the critics, encoders, estimators, optimisers, schedulers, activations and processors, and the constants of the split modes, the units, the norm layers and the input scaling. A name added to a table therefore needs no other edit to be accepted |
| `test_setting_names.py` | the name of every setting follows the grammar of the names: a role, the thing, a unit and a side, in this order. Each rule lists the settings that it covers. Each setting that a rule covers shows the mark of the rule, such as `n_` for a count. Each setting whose name shows the mark is in the list of the rule. Every setting has a role, a unit or the name of a plain thing. The settings are those of the registers of `neural_mi.places`. Every threshold that only warns is named in a message with the place that takes it, as in `Evaluation(warn_ceiling_fraction_above=...)`. |

### The shared result and the reference pages

| file | covers |
|---|---|
| `test_signatures.py` | example calls of the public functions and wrong calls with their messages, on small data. Each example call runs. Each wrong call stops with its message. Every function lists the shared arguments after the arguments of its quantity, in one order and with one default each. The rule on a name that a place does not have is tested on the tables of the package. Every name is written in every place that does not have it. The message must name each place that has the name |
| `test_contract.py` | every analysis and every quantity of several terms with no grid, with repeats, with a configuration grid, with both, with a processor parameter in the grid, and with `rigorous=True` where it exists: each call returns the shared `Results` shape or refuses with a reason. Also embeddings kept per repeat, and the `n_workers` warning |
| `test_docs_drift.py` | the table of what each function accepts in `reference/USING.md` against the signatures (`python -m tests.test_docs_drift` writes it again), `reference/PARAMETERS.md` against every field and default of the configs and of the records of a signal and against the arguments of `mi()`, `dimensionality()` and `coding_precision()`, and `reference/MESSAGES.md` against every message the package emits, in both directions. It also checks that no message is logged as a warning (a warning is a `warnings.warn`) and that `docs/source/api_reference.rst` documents every name of `neural_mi.__all__`. The example of `LatentGaussian` in `reference/USING.md` runs as the page writes it |
| `test_earlier_names.py` | no page, no docstring of a public name, no message and no cell of a notebook names a setting, a function or a key of an earlier form of the library. No page and no message names an estimator by its name alone, a form that a call refuses. No message says stream for what a caller passes |
| `test_docstring_references.py` | every cross-reference of a docstring of the package names something that exists |
| `test_notebook_imports.py` | every import of every code cell of the notebooks resolves, without running a cell |
| `test_settings_are_read.py` | every declared setting and every config field reaches code that reads it. A setting that is accepted and then ignored fails. |
| `test_schema_defaults.py` | every default below `engine.run()` comes from the schema. No fallback of a `.get` writes a default a second time. Below the public signatures, a parameter named after a setting of the schema or of an analysis defaults to `None` or to `default_of()`. A saved network carries every setting that its build uses, so `extract_embeddings` rebuilds it as it was trained |
| `results_factory.py` | not a test: builds `Results` objects of any analysis through the same `build_results` every analysis uses, for the tests of `Results` and its plots |
| `call_factory.py` | not a test: builds records of a call (`engine.Call`) with chosen fields, for the tests of the checks that read a record |
| `plan_factory.py` | not a test: builds the plan of rows of arrays (`data.plan.RowPlan`) as a call builds it, and cuts a dataset into windows as a plan cuts it, for the tests that call a part of the library below `engine.run` |

### Estimators and bounds

| file | covers |
|---|---|
| `test_estimators.py` | the InfoNCE and SMILE bound functions, accuracy on known-MI data, SMILE's `clip` through the full pipeline, and the values of `clip` that a direct call of `smile_lower_bound()` takes and refuses |
| `test_gaussian_estimator.py` | the Gaussian estimator: one channel against $-\frac{1}{2}\log(1-r^2)$, the chain rule of its conditional form, MI, conditional MI and transfer entropy against `LatentGaussian.exact`, a list of lags, a grid that runs it beside a trained estimator, the refusal of too few rows, the warnings about few rows and spike times, and the copula transform on a signal with a heavy tail. A channel of one value leaves the value of `gaussian_mi` and of `gaussian_cmi` unchanged in 64 bits and in 32 bits |
| `test_ksg.py` | KSG and its conditional form: agreement with scikit-learn, accuracy on Gaussian data, invariance under monotone transforms, the k-d tree and brute-force paths, the time window, the warning about tied values and its `warn_tied_fraction_above`, the analyses through `engine.run()`, and the refusal of fewer rows than the neighbours need. A plain estimate below zero: reported as 0 with its measured value and a warning, null values of a permutation test that are not below zero, a term of a difference that keeps its measured value, and a grid of a network and KSG that keeps the numbers of the network. A column of one value takes no part in the autocorrelation time. Rows without a column that varies stop a direct call and a call of the library with the reason, and run with a number as `exclusion_window` |

### Known answers

| file | covers |
|---|---|
| `test_known_answers.py` | known answers the correctness fixes were found against, each with a tolerance that fails on the error its fix removed: the rate of a smooth process after whitening, an estimate unchanged across units under channel preprocessing, a W that starts late giving no conditional information, a W window unlike X's refused by `engine.run()` and placed by `custom_quantity`, a step longer than the window, and a rigorous ladder on a starved sample that is not reliable |
| `test_flow.py` | the flow check through the public calls. Two routes to one quantity give one number for the same seed (estimate and sweep, windows of one sample, a window of several samples, `lag` at 0, a grid over `window_size`, pairwise, bits and nats, the transfer entropy functions and `conditional_mi` against `custom_quantity`, a list of `history_window`, save and load). Each named function and analysis gives its known answer with KSG against `LatentGaussian.exact`. The quantities that must be zero are close to zero. The raw terms of transfer entropy match term by term, and a list of lags peaks at +3 when Y follows X by 3 rows |

### Data

| file | covers |
|---|---|
| `test_data_processors.py` | window construction for continuous, spike and categorical data, a spike on the edge of a bin, time shifting, every split mode, mixed-modality alignment, and the processors' checks of the time vector and the settings that set them |
| `test_recorded_samples.py` | the windows of a continuous stream hold recorded samples: the windows of the line when every window starts on a sample, consecutive samples of one stretch in every window, the windows without a hole, stamps with jitter that drop no window, one alignment for a stream half a period off the grid, the refusal of the two coverage settings, the start of the grid on a sample, the warning of a step that does not fit a stream, a larger `gap_factor` across one missing sample, a stream with a hole and a `sample_rate` on the grid route, a start on a sample with missing samples inside a stretch, the width of a window on stamps with jitter, the clock of epoch time stamps, a stream with a `sample_rate` and a missing sample, the edges of a stretch, chunks whose windows reach across missing samples, and the samples of a categorical window: the labels of the samples of a continuous signal on the same time stamps for five kinds of stamps and on a second clock up to 0.7 periods late, the earlier sample for a start midway between two samples, a jitter that the clock of a stretch removes, stamps that fit no clock and a label after a hole. A label that is slower than the window: the one window whose start is nearest to it for three places of the labels and the three encodings, five windows with a step of a fifth of the window, the message about the windows without a label, labels as fast as the window, a label midway between two starts and a window within a hundredth of a period of one period. Labels read at their time stamps: the labels stamped inside a window under each encoding, the count of the labels of each category in a slot, one label at most in a slot under the clock, a label every 1 to 3 s in the window that it is stamped in, a label on the start of a window, the refusal of an unknown reading and the start of the grid. The warning about labels on no clock for 22 kinds of stamps on a clock and 6 on no clock. The count of that warning leaves out a label with the time stamp of the sample beside it: no warning for labels on the seven kinds of stamps of X, on the stamps of every other signal and beside a second categorical signal on the same stamps. The warning stays for another signal or a second categorical signal on another clock, for labels that drift alone, beside an X with an interpolation and for slow labels with a jitter of a tenth of a period. A slow label on every route: on exact time stamps with a step of one label period, a held label within the bounds for six places of the first label, a call that stops for two places and for labels with a `sample_rate`, a moved row within the bounds of its moved window, a label on the bound 0.45 windows after a start and a billionth of a second around it, labels stamped in whole milliseconds and a sample half a millionth of a window before the bound. Labels that share a time stamp: two labels on one time stamp under each encoding, two classes in one slot, the refusal of a period of 0, the refusal under the clock that names the reading at the time stamps and time stamps that go back |
| `test_interpolation.py` | `interpolation_method` of a continuous stream: `'linear'` between two samples and across one missing sample, `'previous'`, `'sinc'` against its reference and the windows that it drops near a hole or an end, the stop of `'sinc'` with a larger `gap_factor` and its warning about an irregular clock, a function of the user's own called once for each stretch, the warning of `warn_bridged_fraction_above`, the reach of a kind in the span of a row, the line of the log that counts the values that are no recorded sample, a slower stream with `'linear'` in a quantity over time, the refusal of an unknown kind, a call with `'linear'`, the grid route for every stream with a kind, the refusal of a kind where the settings are resolved, and the reach of `'linear'` for a stream slower than the grid |
| `test_dropped_windows.py` | the one message about dropped windows: one line of the log for a drop of a fifth, one warning with the remedy and the name of its threshold below half for any `n_workers`, a lower threshold, the call that the warning writes keeping the windows that it gives, the remedy `drop_empty_windows` of a spike stream, the windows outside the recording counted apart, the sentence of the small-sample warning, the sentence about filled rows of a quantity over time, the kept share of a KSG result, the estimate of the remedy under a time filter, the remedy of every cause in the small-sample warning, the kept share of a rigorous result, streams that hold no window, the arguments of `create_dataset` in the remedy, and a threshold above one. The pairs of the channels of a quantity over time say which rows they dropped and that few rows reach the estimator, in the words of the same call without pairs, and every pair reads the rows of the first. The message of the pairs of one recording describes the recording once with a lag and without one, and the count of its remedy is the count of the recording with that remedy |
| `test_recorded_rows.py` | the rows of a quantity over time hold recorded samples: the samples of one clock up to the last one, the missing rows of a hole that no row of the quantity reads, the storage of white noise with ten holes, one sample for each row of a stream half a period late, the stop for a stream slower than the grid, the rows of a source half as fast that keep their sample, a time filter that makes the rows after a missing row missing, and the whole groups of strided rows that shift. The pairs of the channels of one recording drop a row that reads a missing row through either channel: a series that is a part of a stream reads the marks of that stream, each pair returns what its two channels return as two signals and the known answer of a channel that follows another, no row of a pair has a value that is no number in six forms of the call, and a pair that keeps no row stops with the reason |
| `test_window_start_spikes.py` | a spike at the start of its window: a spike a rounding error before the start, the warning with its count, share and stream, the pad of `start_pad_fraction` in every slot with a spike, and the corruption of padded windows |
| `test_random_window_offset.py` | windowing by sample number: step-size resolution, categorical re-encoding parity with `CategoricalWindowDataset`, streams at different sample rates moving by the same time, cross-unit warnings, and which route a row plan takes |
| `test_plan.py` | one row plan per quantity: one grid over every stream, every term on the same rows, settings resolved once, fits made per stream, one offset per epoch for every stream, one window and one step per grid, streams of two rates that step together, and a chunk that contains the rows of its parent, also with a spike a rounding error before its first window, with spike trains that are not sorted, with a second clock near the place where a start reads the next sample, for a chunk of a plan cut before and for the moved rows of a chunk, and with labels read at their time stamps, also in the moved rows. A chunk keeps the width of the rows of its parent for labels and for spike times. A spike on the edge of a bin counts in that bin with time stamps in Unix time, also in a chunk whose times cross a power of two. The starts of a grid do not drift there. A tensor of 64 bits or of integers gives rows of floats of 32 bits on both routes |
| `test_augmentations.py` | each augmentation's effect and shape contract, the spatial-on-3-D warning, custom callables, application order, and the boolean shortcuts |
| `test_empty_windows.py` | `drop_empty_windows`, its independence from the continuous coverage rule, retention reporting, and the mixed-unit warning |
| `test_rows.py` | how rows lie in time: the geometry each builder records, the split's leak checks, the rigorous chunks and the block shuffle that use it, the phase shifter of strided rows, and the identity of the rows each task reports |
| `test_preprocessing.py` | `Preprocessing(channel_transform=..., time_transform=...)` on each continuous stream apart: the channel transforms leave every quantity unchanged, whitening leaves the rate quantities unchanged and warns elsewhere, spike-time and categorical streams take neither, and the data check changes nothing, takes its thresholds from `Preprocessing(...)`, reports which streams the encoders scale and warns about the data that scaling does not suit. A tensor of integers, of bools or of floats takes the transformed values of the array. `columns_without_variance` finds a column of one value whatever the value |

### Generators and oracles

| file | covers |
|---|---|
| `test_oracle.py` | `LatentGaussian`: the exact identities, sampling, SNR, error paths, latent dynamics that couple components (lagged covariance against a sample, the rate against the block-MI slope, the infinite past against long histories, channel specs), and agreement between the offset builder and the named quantities |
| `test_generators.py` | the exact value and the form `x, y, exact` of every synthetic generator, in numpy and torch |

### Models

| file | covers |
|---|---|
| `test_models.py` | every encoder, `VariationalWrapper` for each, all three critics, chunking equivalence, gradients, `get_embeddings()`, the one recurrent encoder behind GRU and LSTM, a mistyped setting of an encoder, the transformer on a window of any length. The TCN with a kernel of one sample, the transformer with an odd width and its table of positions, and the LRU at a dropout of 1 |
| `test_critic_scoring.py` | the block scoring of the hybrid and concat critics against the pair-by-pair route, scores and gradients |
| `test_cnn2d.py` | the 2-D encoder, its `build_critic` path, 4-D input handling, the image splits of `dimensionality()`. The encoder of the library that embeds each side (`library_encoders`), the checks of the rows of each side for an image and for an encoder of images, and the calls that build no encoder of the library (the concat critic, a critic of the caller and an encoder of the caller). An image among the three signals of a conditional quantity: the MLP reads it, an encoder that reads no images refuses it with the name of its signal, and an encoder of images refuses a third signal of other rows |
| `test_branched_encoder.py` | `BranchedEncoder`, the X encoder of every term of a difference: its parts, the encoder each term gets, the pair in every stage that uses X (the permutation null, the decoder, the variational wrapper, augmentation and the concat critic), the pair's one grid under `use_random_window_offset`, and the quantities that use it against the oracle |
| `test_decoders.py` | decoder dispatch and the reconstruction-loss path end to end. A decoder on images: the decoder of flat rows under the MLP, under an encoder of the caller and with softmax outputs, the loss of an image against flat rows value by value, and a decoder of its own shape for each part of the pair of a joint term |
| `test_hidden_dim_list.py` | a list for `hidden_dim` is refused by the encoders and the decoders that take one width, and accepted by the four that take a list |
| `test_signals.py` | the records of a signal (`nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical`): what a record holds and prints, a wrong value that stops the call and not the record, the rule on a misplaced name, the windows that the window of a call cuts, one record in two calls with two windows, a record without a window, a window with no signal to cut, a list of spike times with different lengths, channel names, and a function over time that reads each signal at its time step. What a result records of its signals: each signal under the argument that took it, with the class of its record and every argument of that class, and the window of the call once. The data layer names a signal with the word of the call, also in a worker of the pool. A window, a rate and a bin take a NumPy number and refuse a bool. A record reads a list of samples and a list of time stamps as the arrays, also for the pairs of the channels of one signal. A message names each signal with the word of its argument. It does so with the pairs of the channels and without them, and in a call with a third signal. |
| `test_shared_encoder.py` | weight identity, parameter count, the concat critic ignoring it with a warning, the default of `dimensionality()` |
| `test_torchvision_encoder.py` | a network of torchvision as a value of `encoder`, the switches `use_pretrained_weights` and `freeze_encoder` and their forms for Y, a frozen encoder of the library and of the user, the resizing of images and the messages of these settings |
| `test_custom_critic.py` | `Model(custom_critic=...)` as a recipe built in every task: each repeat and each term of a difference trains its own, the joint term's pair reaches it, and an object is refused |
| `test_input_scaling.py` | `Model(use_input_scaling=...)`: `True` by default, each kind of stream scaled as its kind requires (continuous channel by channel, spike counts and spike times by one scale for the stream, categorical left as it is), encoders without biases left uncentred, DeepSets keeping its padding while every encoder that does not name a padding value is scaled as its stream requires, each stream and each side of a shared encoder with statistics of its own, the statistics saved with the network and applied on rebuild, estimates that do not depend on the units, and binned spikes kept as counts |
| `test_linear_path.py` | `Model(use_linear_path=True)`: MLP encoders taking the path by default and the MLP heads and an MLP without hidden layers never, the path starting closed so that it changes no output at the start, its spectral normalisation, its opening with training, the concat critic's block scoring keeping it, and the report for turning it off on an encoder without one |
| `test_zero_start.py` | `Model(use_zero_start=True)`: every encoder giving its readout, every library critic starting each score at exactly zero (the separable critic with every encoder, the hybrid and concat critics, scaled and variational encoders), the zeroed rows learning from the first step, and a shared encoder, `use_zero_start=False` and a custom critic keeping their own start |
| `test_network_settings.py` | every `Model` setting reaching every network that has the part it names, `activation` reaching every rectified layer of the encoders, the MLP heads and the decoders, a warning for a setting that no network of the call uses, the rule that an MLP without a hidden layer reads only `bias`, an empty list of widths as a way to ask for no hidden layer, and the warning for a depth that is set beside a list of widths |

### Training

| file | covers |
|---|---|
| `test_trainer.py` | the training loop, chunked evaluation, spectral tracking, custom smoothing, the default stopping rule, and the index tensor of each partition |
| `test_epoch_selection.py` | the epoch that the library picks for the estimate, the diagnosis of the held-out curve and the band at its top, on many noisy draws of curves of each shape, more epochs suggested only when training ran to `max_epochs`, and the `Training(...)` settings that set every threshold of them |
| `test_best_epoch.py` | that the network evaluated is the one at the reported best epoch, for each epoch rule and `peak_fraction`, and that the estimate at each end of the band is computed from the network at that epoch. A call chooses its epoch from `Evaluation(custom_smoothing_fn=...)`, the function is checked before any work, and the two filters beside it warn |
| `test_held_out.py` | the held-out rows counted once, and a held-out set smaller than one training batch named in the data check and in every warning about the curve, without a warning of its own |
| `test_blocked_evaluation.py` | which rows the trainer evaluates, and an evaluation set larger than `max_eval_rows` scored in blocks |
| `test_mixed_precision.py` | mixed-precision training, `Training(use_mixed_precision=...)` |
| `test_channel_names.py` | the channel names of the records of a signal and the names of the rows and the columns of a result of pairs |

### The call and its checks

| file | covers |
|---|---|
| `test_safety.py` | safety-critical regressions: shape errors, defaults, clamping warnings, the NaN-streak `TrainingError` and its `max_nan_epochs`, a sweep that goes on when one network fails to train, sweep guards, and the combinations of an analysis and an option that are defined but easy to leave unexercised |
| `test_validation.py` | `ParameterValidator` on records of a call, the check of the values of a call and `DataValidator`, plus integration-level checks through the public functions. A value that is NaN or infinite is refused on every path and in every kind of signal, also in `create_dataset`, in data of objects and in the pairs of one recording, and where an interpolation or a transform makes it. A padding value that is not finite is refused. An estimator without a network warns about the settings of `Output` and checks no path of a saved network. An existing file that the process may not write to is refused before any training |
| `test_config.py` | the typed config objects and how they lower into the settings of a call |
| `test_offsets_of_the_rows.py` | the offset of the windows keeps every signal paired: every offset of a plan moves every signal by the same time in six pairs of clocks in both orders, the offsets do not depend on the order and are whole multiples of every period. Six plans whose only offset of whole periods is 0 move no row, keep no step at their end and have no shifter, on both routes and in both orders. The two orders of 100 Hz beside 20 Hz with a window of 0.05 read the same rows and log the same line. The line of the log of a call that moves its rows, the warning of a call that asks for an offset that cannot move its rows and the line of a default call, the curve warning that names the offset, and trials with a gap after each that never move |
| `test_counts_and_durations.py` | a count is a whole number: a whole float counts and gives the number of the whole number, a fraction and a bool are refused with one text. The labels that keep a categorical window are the next whole number of slots that honours `min_coverage_fraction`. The data check gives the layout of the blocked split once, also for more blocks than held-out rows, and the log gives the bounds of a circular shift once. The record of the window and the step as the plan cut them, with each value once in `settings` where a list of windows or of steps gives different values, the warning of a spike window that is no whole number of bins, the period of a clock with jitter, the warning about the first interval, a sample rate beside time stamps that stops the call when its period differs from the period of the stamps by more than 1 %, also as a value of a grid, and runs beside five kinds of stamps at its rate, a start between two samples on both routes and the word for a sample |
| `test_rows_left_out.py` | a call says which rows, samples and spikes it leaves out: the rows that the gaps of the blocked split leave out and the rows that train, the warning when the gaps leave the training fewer than half of the rows that are not held out, the samples outside the stretch that every signal covers at its end and at its start, the warning about two plain arrays of different length, the plain arrays of different length that a quantity over time reads from their first samples, the refusal of rows built already whose counts differ, the spikes after the `duration` of a record, the spikes that the cap of the slots drops with one warning for each signal, the count of the rows that `equalize_rows` keeps, the offset of the windows that an estimator without a network reads in a call with a window, and the windows of `create_dataset` against a default call. The line of the log gives the same stretch of time for spike trains in any order |
| `test_values_written_twice.py` | a value that a call writes twice runs as a configuration of its own: the place of a configuration and the places of its values are inverse, a key of the grid, a lag, a window and `history_window` written twice give two configurations with one estimate and a warning, repeats come from `n_repeats`, a lag and a key of the grid keep the order of the grid, and a ladder, a permutation test, a trained network and the pairs of each configuration keep the configurations apart. A pair named twice stays two repeats of one row and warns. A list of different pairs warns about nothing |
| `test_settings_not_read.py` | a call warns about each setting that the caller wrote and that the call does not read, also at its default value: `gap_factor` and `warn_bridged_fraction_above` of a continuous record where the call reads no pause or fills no value, a setting of a spike record written at its default, a setting of a group written at its default, the blocks of a random split, `scheduler_params` without a scheduler, the split of the channels of `dimensionality()` with a second signal, `temporal_lag` of `dimensionality()` without the lagged split, `n_noise_draws` of `coding_precision()` without the corruption by noise, `equalize_rows` without a list of lags or windows and the permutation test of both directions of transfer entropy. A setting that a group, the estimator or a record fixes and that the grid also sets is named once with its fixed value. Each setting where the call reads it warns about nothing, and so does the grid alone. Beside a grid, a fixed setting is named when no configuration reads it and warns about nothing when one configuration reads it. A key of the grid that no configuration reads is refused with the reason. Each configuration is read with its own estimator and its own split. A grid of 2176 configurations is judged by all of them. A filter of the held-out curve beside `Evaluation(custom_smoothing_fn=...)` is named with a grid as without one, and a grid over such a filter is refused. A grid that changes nothing keeps the text of the warning, for fixed settings drawn from the settings of the five groups |
| `test_texts_that_say_what_is_so.py` | each message says what the library does, in the names of the call: a near name of the place of a wrong name first, the reason of an argument that a function refuses, a refusal of a window of a quantity that names the function of the call, a wrong encoder or critic of a grid that the refusal places in `sweep_grid`, the call to write for an argument of a function, a group in the place of another, the near word of a wrong choice, `create_dataset`, a dict as a signal, a near key of `result.get`, a near argument of `result.plot`, a near column of `plot_sweep_curve`, `best` of a difference quantity, a rate of 0 of `animate`, a setting of the other form of a spike record, spikes stored as a padding value inside the window, the small-sample warning without a network, the same warning naming `rigorous=True` only where the call can turn the correction on, a count of one, the remedy of dropped windows in the words of the call, the embeddings of a ladder, a signal in the place of the dict of signals of `custom_quantity()` and a dict without a signal |
| `test_source_distribution.py` | the source distribution holds the package and leaves out `tests/`: the test builds the archive from a copy of the files that the build reads |
| `test_main_guard.py` | a call with several workers in a script without the `__main__` guard stops within seconds with the guard. The same call runs with two repeats under five forms of the guard: the guard, a guard that calls `main()`, a guard with a second condition, a guard inside `try` and the call under the `else` of `if __name__ != '__main__'`. Each script runs in a process of its own |
| `test_each_value_of_a_list.py` | a call with a list is judged for each value of the list: a quantity over time without a conditioning group keeps the embeddings of its one network, a list with a value of two terms keeps none, a setting that one value of the list reads gives no warning, the announcement adds the networks of each value, each value is drawn as what it estimated in either order of the list, the views of the values are saved with the result, and the pairs of one recording at the lag 0 of a list are estimated once, as without a lag, with the refusal of a pair of a channel with itself |
| `test_wrong_values.py` | the one check of a value: each value of a grid, the settings of a record, of a group and of a step, the arguments of a call, NaN and infinity, a share above 1, the words of a choice, the items of a list and the keys of a dict of settings are refused before any work, with the setting in the message. Data that no call can read, pairs of channels that the signals do not have, custom split indices outside the rows and a window longer than the data are refused with the setting. The third signal of a call passes the checks of the first two. Each signal of a custom quantity is checked under the name that the caller gave. Bools and objects that are numbers run as rows and as a signal under a window. Text among objects is refused in each form of a signal |
| `test_values_a_call_can_use.py` | the one check of the values refuses only what a call cannot use: each limit that the code only compares with a measured value runs at infinity and stops at NaN, `clip` of `'smile'` at infinity gives the estimate of `clip='none'`, `n_workers`, `n_repeats` and `warn_networks_above` given as None run as the call without them, `extract_embeddings` refuses the settings of a model with the text of a call, a value of a signal beyond the range of numbers of 32 bits stops the call with every estimator, and a wrong value of a setting of an augmentation stops the call before any work |
| `test_end_to_end.py` | the routing of the analyses, the continuous processor pipeline, spike-data rigorous end to end, and that every warning points at the caller's line. `equalize_rows`: every pair of a list of lags on two spike signals, one number of rows for every lag of a spike signal beside a continuous signal, and one number of rows for every history window of a pairwise call over time with the count in the log. A signal at twice the rate of X that keeps every row of a list of lags. A function over time with a grid over `bin_size`, with and without a `bin_size` in the records, and with a grid over `sample_rate` gives the rows and the estimate of one call for each value. A grid over `estimator` in `dimensionality()` and `coding_precision()`: the refusal of an estimator that trains no network, and a grid over two critic estimators that runs. Each stream described once: a grid refuses a key that no place has, a grid answers an argument of every function as it answers `n_workers`, a record suggests no key of a grid, a result records no key of a stream, the scale of each stream is read from its own record, and a function over time resolves the settings of a record once |
| `test_repeated_messages.py` | repeated warnings and log lines shown once with a count, exact repeats included, one count line per text, across worker processes and at the caller's line, and a warning about a setting shown once with any number of workers. `set_verbosity` refuses a bool and keeps the level |
| `test_call_record.py` | the groups of settings of a call: the record of the call (`resolve_call`) that `engine.run()` builds, with the settings, the streams, the quantity and the keys that the caller gave (`set_by_caller`) |
| `test_one_reaction.py` | one reaction to each thing that a call cannot do, in every analysis: a warning for a setting that nothing uses, and a refusal of a request that the critic cannot serve and of a grid that varies nothing. Also the critics' declaration of whether they embed each side |
| `test_modifiers.py` | the modifiers wherever they have a meaning: the lag of a quantity of several terms (X moves against Y and W), the pair of such a quantity (W stays whole), a ladder for every lag, the number of networks that a call trains with the warning above `warn_networks_above` and its value in the record of the result, the networks of every split of `dimensionality()` with the announced number against the networks that the call trains for each kind of signal, and the half-widths of the fits in the figures of a corrected lag or pair |
| `test_analysis_registry.py` | each analysis declared once in `ANALYSES`: USING.md's table of what each analysis accepts, the arguments and defaults of the function of an analysis against its declaration, the requests that each analysis refuses, every field read somewhere, and no module that compares an analysis with the name of an analysis or keeps a table keyed by them |
| `test_quantity.py` | each quantity declared once in `QUANTITIES`: the offsets of every quantity at chosen times as its named function built them, the keys, signs and order of the terms, the terms that a figure shows, every analysis reading its quantity from the registry, and a request for a quantity checked against its kind |
| `test_data_check_routes.py` | every route through `engine.run()` reaches the data check: each setting of a processor grid with its own rows, and transfer entropy on every route with its histories |
| `test_grid_contract.py` | a grid runs every configuration as a separate call with its settings would, for every setting a grid accepts: the same estimate, epoch and diagnosis, including the settings that change the preparation (`use_input_scaling`, `use_random_window_offset`) in an estimate over a grid, a conditional MI and the named quantities |

### Named quantities

| file | covers |
|---|---|
| `test_quantities.py` | offset shapes, every convenience function, transfer entropy and its conditional form, sweeps, accuracy against the oracle |
| `test_quantities_sweep.py` | sweeping a quantity's construction parameter, including `mi_rate` over either window. A key of the grid that is an argument of the function is refused with a form that runs: the list for a window, and one call for each value for an argument that takes one value |

### Measurements and analyses

| file | covers |
|---|---|
| `test_dimensionality.py` | the grid chosen from the reference fit by the constants of the module, the curve and its reported dimension against curves of known dimension, the early stop and the extension, the median over splits, every warning, the settings and refusals, every split method and `first_side_channels`, and a run through `nmi.dimensionality()`. The line of the log and the summary write the reported dimension with one text. The text has a count of one in the singular. It says that a result has no reported dimension when no split has one |
| `test_interaction.py` | interaction information's plumbing and accuracy, and its shift routes across categorical, mixed and spike pairings |
| `test_permutation.py` | the permutation null: X moved by a circular shift or reordered blocks for windowed rows, raw series and spike times, one null per row, `p_value`, the default trial count and `warn_permutations_below`, and the analyses that compute no null. A circular shift without room: the refusal of a share that leaves no whole shift and a call with room. The pairs of the channels of one recording stop a permutation test in `mi` and in `transfer_entropy`, and two signals and one series keep their null. Rows given as a list get the null of the same rows given as an array, for both shuffles. Spike trains in any order get the extent and the null of the sorted trains, for both shuffles, as spike times and as binned spikes. A trial says nothing about a repeat of its own that produced nothing. A pair of two signals of a quantity over time gets the p-value and the trials of the call of its two channels on one clock and with a pause, for both shuffles, with a lag, a stride, a third signal and KSG. A trial moves the rows of X of the pair, so its rows of X are the rows of the observed value in another order and none of its rows has a value that is no number. A pair with a pause has a p-value of 1/20 from 19 trials where its target follows its source. Every pair of a call gets the trials of the pair alone. The log gives the bounds of the shift of the rows of a pair. A pair whose rows leave no whole shift stops as its two channels do |
| `test_conditional.py` | CMI independence and correlation properties, the component details, categorical conditioning variables, spike and mixed streams on one grid |
| `test_combining_terms.py` | the one rule for terms trained apart: measured, learned nothing or failed, repeats paired by position, terms that used different rows refused, the repeat rows and the rigorous rungs |
| `test_paired_terms.py` | the terms of a difference split and evaluate the same rows, with or without a seed |
| `test_rigorous_diagnostics.py` | the fit of one ladder and its diagnostics, the ladder of a quantity with a runner that trains nothing (one list for every configuration and repeat, the rows that each term of a rung reads, the same fit and warning for one term and for several, the refusal when no rung has a value), a chunk that reads its rows, and the rungs the fit leaves out: those that produced nothing or did not resolve, a difference's rung judged by its joint term and every gamma that loses `max_failed_fraction` of its rungs. The values of a fit that are MI values are in the units of the result, in a call in bits and in a call in nats. The largest residual of a fit against the externally studentized residuals of the weighted fit, the leverage against a refit without the rungs at gamma = 1, and a fit through two values of gamma |
| `test_grid_tasks.py` | the tasks of a grid (`estimate.grid_tasks`): processor-param sweeps, save-path collisions, the memory warning of a long run on an accelerator, the rows that a sweep builds once, and the difference of two terms |
| `test_sweep_best.py` | `result.best`: the configuration with the highest held-out MI first, then those within `Evaluation(band_within_se=...)` standard errors of it, the summary that names them, and only a sweep having one. A row of an analysis with an axis gives its value of the axis, and each row of `best` of a call is a row of its `dataframe` |
| `test_transfer.py` | transfer entropy in both directions and the directionality index |
| `test_conditional_transfer_rigorous.py` | conditional MI and transfer entropy through the rigorous path, including unit conversion |
| `test_error_amplification.py` | the amplification arithmetic and the warnings that report it |
| `test_lag.py` | a lag across data types, a known lag recovered from rows given as they are and from windows of one sample, the windows of a lag that a call moves and the routing of the parameters of a task. The rule of the lag on data with a planted delay: a time in the unit of the window, a count of rows without a window and a count of steps over time. Each signal is read on its own clock at the sample that a start reads, for time stamps, two sample rates, a lag between two samples, an interpolation, a pause, a categorical signal, spike times and a signal without a clock beside one with a clock. The conditioning signal moves with Y. The refusals of a lag that leaves no window or no row, of a lag that is not finite, of an empty list and of the key of a grid of a function without a lag. The windows of lag 0 that a lag keeps on both routes of the row plan, the warning of a window or a lag that is no whole number of samples, the record of the lag that each signal read in `repeats` and in `settings` for the four functions with a lag, with one lag and with a list of lags, and for a rigorous fit, and the line of the log of each kind of lag |
| `test_pairwise.py` | self- and cross-pairwise matrices, columns, finiteness. The pairs of transfer entropy: the pairs `(i, j)` with `i < j` from one recording, the other order with `both_directions=True`, and a listed pair that gives the number of the call on its two channels. A lag together with pairs, and the refusal of one signal without `pairwise`. The matrix holds the values of the dataframe for `mi` and for transfer entropy in both directions, each with a repeat that is reported as 0. With the rigorous correction the cell of a reverse direction shows the error of its fit |
| `test_precision.py` | the sweep of `coding_precision()` under rounding and noise, and its configurations as one list of the runner |
| `test_ladder_fit.py` | the helpers of the fit: linear-region detection, extrapolation and the fit of one ladder |

### Parallelism and reproducibility

| file | covers |
|---|---|
| `test_reproducibility.py` | seeded reproducibility of an estimate, a grid and the rigorous correction, the same repeats, `dimensionality` and pairs with and without workers, and the flags of cuDNN that a call restores |
| `test_seeds.py` | every seed from the call's seed, the repeat and the role: a configuration gives the same result alone, in a grid, in any order and in a processor grid, each repeat draws its own seeds and its terms share them, lag seeds alike with and without `repeat_id`, the rungs of both ladders draw apart, and the draws outside a task (the ladder's order, channel splits, corruption noise) do not depend on what was drawn before them |
| `test_device.py` | the device that `get_device` gives for a name, and the device a call trains on when it names none: a named device kept, no GPU timed without a GPU, in a worker or for a short call, a process that the user started and that chooses as the main process does, the GPU chosen only when it beats the CPU workers together by the margin, the timing path and the recorded `device` end to end, a timed step that holds no more rows than the task trains on, a timing that takes no more steps than the trainings of its list, `lag` and `dimensionality` that choose the device and give the memory warning as a sweep does, and a conditional call and a lag call that each choose the device once |
| `test_parallel.py` | `run_tasks`: an empty list, the parallel path matching the sequential one, and the rule that only the outermost list with more than one task gets the workers. The trainings of every value of a list of lags or of windows train in one pool of the call, with a ladder and with the trials of a permutation test, and a seeded list gives the numbers of one worker. `worker_pool`: each worker's share of the CPU threads, a count set through `OMP_NUM_THREADS` kept, and a fresh process that keeps the start method that its script chose and its temporary folder |

### Utilities

| file | covers |
|---|---|
| `test_factory.py` | the critics that `build_critic` builds, the bias of an encoder and DeepSets |
| `test_optim.py` | the optimiser and the scheduler of a training |
| `test_spectrum.py` | the cross-covariance spectrum, participation ratio and effective rank |
| `test_messages.py` | the filter for tqdm's ipywidgets warning |

### Results and visualisation

| file | covers |
|---|---|
| `test_results.py` | `Results` across analyses: `get`, `summary`, `plot`, `save`, `load`, `to_dict` and `to_json`. The figure of a result that holds none is refused with the reason. A result whose record names a function of the caller is saved and loads in a new process. The summary of the pairs gives the range of the cells in which the figure of the matrix writes a number. The summary of `coding_precision()` gives its two values of MI with the units of the result. Both give their lines for each configuration. The refusal of `compare()` names the figure of each result. A reader of JSON that takes neither NaN nor an infinity reads the export of every analysis |
| `test_animate.py` | panel selection, reducer fitting, scatter colouring, and `animate_training` across its panel and label options, including `Results.animate()`. A result of several terms, a rigorous result, a result without a network and a keyword that `animate()` does not take are refused with the reason. `animate` refuses a panel and a reduction that do not exist, a number of components outside 2 and 3 and fewer labels than drawn rows. It leaves out a panel without its recording with a warning, names the axes by the reduction that was applied and writes a video as a GIF on a machine without ffmpeg |
| `test_embedding_extraction.py` | `return_embeddings`, shapes, model saving, `extract_embeddings()`, `plot_embeddings()`. A path that cannot be written is refused before any training. Rows of another form than the rows of the training are refused with the form of both, also for the tuple of two parts of the network of a joint term. Rows with other channels than the rows of the training are refused for each encoder with and without the scaling of the input, an error of torch about a row becomes that refusal, and a network of the concat critic keeps its own refusal |
| `test_visualize.py` | the publication style, sweep curves with a known value and estimated values, the bias-correction fit, the figure of each analysis and quantity for estimate, dimensionality, conditional, transfer and rigorous, comparison and the reliability annotation. The heatmap of the pairs writes every estimate and leaves the diagonal of one signal empty. The three figures over the swept keys draw every kind of value of a key in one order. Each figure reads `title` and `figsize`. `plot()` warns about `kind` and `direction_band` where its figure does not read them. A figure of one configuration stops at any other keyword that it does not read. `compare` shows once, draws the band of `plot()` and refuses a result with a figure for each configuration. t-SNE takes its number of iterations under the name of the installed scikit-learn |

---

## Where to look when something breaks

| area | files |
|---|---|
| a wrong estimate or the estimator maths | `test_known_answers.py`, `test_estimators.py`, `test_ksg.py`, `test_oracle.py` |
| a number that moved in a change that should keep every number | `test_characterisation.py` |
| an import that points to a higher layer, or an import inside a function | `test_layers.py` |
| a public name, parameter or default that changed | `test_public_surface.py` |
| a new setting whose name breaks the grammar of the names | `test_setting_names.py` |
| a name that a table has but the check of the settings refuses, or a list of allowed values written by hand | `test_registries.py` |
| a column, row or field of `Results` missing or misplaced | `test_contract.py`, `test_results.py` |
| a reference page that no longer matches the code | `test_docs_drift.py` |
| a permutation null or p-value | `test_permutation.py` |
| windowing, alignment or a split | `test_data_processors.py`, `test_random_window_offset.py` |
| an encoder's output shape or gradients | `test_models.py`, `test_cnn2d.py`, `test_branched_encoder.py` |
| the training loop | `test_trainer.py` |
| the epoch that the library picks for an estimate, or a warning about the held-out curve | `test_epoch_selection.py`, `test_best_epoch.py`, `test_held_out.py` |
| a setting that does not reach the network, or a default | `test_network_settings.py`, `test_settings_are_read.py`, `test_schema_defaults.py` |
| units, scaling or preprocessing | `test_preprocessing.py`, `test_input_scaling.py` |
| an error that a call raises | `test_end_to_end.py`, `test_validation.py`, `test_wrong_values.py`, `test_config.py`, `test_one_reaction.py` |
| a configuration that gives a different result in a grid than alone | `test_grid_contract.py`, `test_seeds.py` |
| a named quantity | `test_quantities.py`, `test_quantities_sweep.py` |
| conditional MI, transfer entropy, interaction information | `test_conditional.py`, `test_transfer.py`, `test_interaction.py` |
| the rigorous correction | `test_ladder_fit.py`, `test_rigorous_diagnostics.py`, `test_conditional_transfer_rigorous.py` |
| dimensionality | `test_dimensionality.py` |
| amplification or a negative difference | `test_error_amplification.py` |
| parallel dispatch or a result that moved between runs | `test_parallel.py`, `test_reproducibility.py`, `test_seeds.py` |
| plotting | `test_visualize.py`, `test_results.py`, `test_animate.py` |

---

## Principles

Most tests train for 2 to 10 epochs on small batches. The accuracy runs that need real convergence are marked with `@pytest.mark.slow`.

Any test sensitive to initialisation seeds both numpy and torch explicitly. `test_reproducibility.py` checks that contract.

Routing-only tests mock the training engine and check the routing of the analyses without paying for a fit.

Each test file defines its data at module level. `tests/conftest.py` defines no fixture. It gives each worker of the suite one thread. `test_end_to_end.py` defines the fixtures `gaussian_data` and `raw_gaussian_data` for its own tests. A test of `Results` or of a plot builds its result with `results_factory.py` and trains nothing.
