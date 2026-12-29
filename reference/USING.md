# Using NeuralMI

This guide shows how to call NeuralMI for each task and how to read the results. Three other pages go deeper: [PARAMETERS.md](PARAMETERS.md) lists every setting with its default, [THEORY.md](THEORY.md) explains what each reported quantity means and why the estimators behave as they do, and [MESSAGES.md](MESSAGES.md) explains every warning that the library prints. [INTERNALS.md](INTERNALS.md) is for people who change the library.

## Contents

- [Installing and a first estimate](#installing-and-a-first-estimate)
- [What comes back](#what-comes-back)
- [The functions](#the-functions)
- [The signals and the arguments of a function](#the-signals-and-the-arguments-of-a-function)
- [Steps, repeats and grids](#steps-repeats-and-grids)
- [The groups of settings](#the-groups-of-settings)
- [Plotting and animation](#plotting-and-animation)
- [Speed, memory and logging](#speed-memory-and-logging)

---

## Installing and a first estimate

NeuralMI needs Python 3.11 or newer and PyTorch 2.4 or newer. Install it from the root of the repository:

```bash
pip install .
```

The `[viz]` extra adds scikit-learn and umap-learn for the embedding plots. The `[vision]` extra adds torchvision for the networks of torchvision as encoders, such as `encoder='resnet18'`.

```python
import numpy as np
import neural_mi as nmi

rng = np.random.default_rng(0)
x = rng.standard_normal((5000, 4))
y = 0.7 * x + 0.3 * rng.standard_normal((5000, 4))

result = nmi.mi(x, y, seed=0)
print(result.estimate)
result.summary()
```

`mi()` sets aside 10% of the samples in contiguous blocks as held-out data and trains a critic network on the rest. After each epoch it evaluates the mutual information on the held-out blocks. It then smooths this held-out curve, picks the earliest epoch at which the curve reaches its top and reports the mutual information on the training samples at that epoch as `estimate`. The value is in bits unless you ask for nats with `Output(units='nats')`. [THEORY.md](THEORY.md#the-reported-number) explains why the library reports the training value rather than the held-out one.

The held-out samples determine the epoch, so the library tells you when there are fewer of them than one training batch. The data check that runs before training says so, as does every message about the held-out curve.

The settings of a call come in groups: `Preprocessing` for the transforms of the signals and the data check, `Model` for the networks, `Training` for the optimisation loop, `Evaluation` for how an estimate is read from a training run and checked, `Split` for the training and held-out sets, `Estimator` for the estimator and `Output` for units and extras. How to read a signal belongs to the record of the signal ([Signals](#signals)). Every group of settings is optional. A plain `dict` in place of a group of settings stops the call with the object to write. The values in the example below only show where each setting goes. The library is tested and documented with its defaults, so they are a reasonable starting point for any data.

```python
from neural_mi import Model, Training, Split, Output

result = nmi.mi(x, y, model=Model(embedding_dim=32, hidden_dim=128),
                training=Training(max_epochs=100, batch_size=256), split=Split(split_method='random'),
                output=Output(units='nats'), seed=0)
```

---

## What comes back

Every call returns a `Results` object with the same fields in every analysis.

| field | holds |
|---|---|
| `estimate` | the headline value of a one-row result (`None` otherwise) |
| `dataframe` | one row per configuration and per value of the axis of its analysis |
| `repeats` | one row per repeat of the analysis |
| `details` | structured diagnostics, keyed by `config_id` |
| `settings` | the full configuration the call ran with, defaults included, and `function`, the function that the call called |
| `view` | how the result draws and summarises itself: the names of its figure, its summary and its overlay, its quantity and the terms that it shows beside the quantity, and its axis |

`settings['signals']` records each signal of the call under the argument that took it, such as `x`, `y`, `given`, `source` or `target`. Its entry `'record'` names the class of the record of the signal, as in `'Spikes'`, and is `None` for a plain array. Every other key of the entry is an argument of that class with the value that the call read, defaults included, as in `settings['signals']['x']['bin_size']`. The window of the call is recorded once, as the argument of the call: `settings['window_size']`, `settings['step_size']` or `settings['step_fraction']`.

Every other setting stands in `settings` under its own name, as in `settings['max_epochs']`. So do `n_repeats` and `equalize_rows`, and `lag` and `pairwise` for a function that takes them, as in `settings['lag'] == 2` for `lag=2`. With `rigorous` the record holds the settings of the fit, and with `permutation` the four settings of `nmi.Permutation`. A setting that a grid or a list varies holds the values of the grid in the order of the call, as in `settings['window_size'] == [2, 4]` for `window_size=[2, 4]`. A setting of the record of a signal holds them in the entry of its signal as well. `dimensionality()` sets `norm_layer` for each configuration where you leave it unset. Where the configurations have different values, the key contains each value once in the order of the call, as in `settings['norm_layer'] == ['layer', 'auto']` for `sweep_grid={'critic': ['hybrid', 'separable']}`. `settings['sweep_grid']` holds the grid itself. A function or a class that the caller gave, such as `nmi.Evaluation(custom_smoothing_fn=f)` or `nmi.Continuous(interpolation_method=f)`, stands in `settings` as a text with its module and its name, as in `'__main__.smooth'`. The columns of `dataframe` and `repeats` contain the same text where a grid varies the function. A saved result therefore loads without the function.

`row_lags`, `row_step` and `row_span` record the rows that a call read. `row_lags` gives the lag that each signal read, under the argument that took the signal ([`lag`](#lag)). `row_step` is the distance between the starts of two consecutive rows. `row_span` is the stretch that one row covers. Both are in the unit of the window. For a quantity over time both count time steps, as `history_window` does. `repeats` holds `row_lags` for every repeat of a call with a lag. It holds `row_step` and `row_span` where a repeat is one network or one estimate on rows cut from a series. Where a repeat combines several networks or fits a ladder, `details[config_id]['trainings']` holds these keys for each network. `settings` holds `row_lags` for a call with a lag, and `row_step` and `row_span` for a call with a window. Each key holds the value that every configuration read. Where the configurations read different values, the key holds each value once in the order of the call, as in `settings['row_span'] == [4.0, 2.0]` for `window_size=[4, 2]`.

A key that ends in `_raw` holds a value before its floor at zero. A quantity that cannot be negative, such as MI, is reported as 0 when its estimate comes out below zero. The key with `_raw` then keeps the measured value, as `estimate_raw` beside `estimate`. In an aggregate over the repeats `_raw` comes before `_mean`, as in `estimate_raw_mean`.

A *configuration* is one combination of the values in `sweep_grid`. A call without a grid has the single configuration `config_id=0`. Some analyses add an *axis* inside each configuration: `corruption_level` for `coding_precision()`, the two channels of a pair for `pairwise` (`channel_x` and `channel_y`, or `channel_source` and `channel_target` for transfer entropy), and `channel_split_id` and `embedding_dim` for `dimensionality()`. A *repeat* is one independent run of the whole analysis on the same data. `n_repeats` sets how many repeats each configuration runs. Each repeat has its own `repeat_id`. `result.settings['config_keys']` and `result.settings['axis_keys']` name the columns that index `dataframe`.

`dataframe` always has the columns `config_id`, the grid and axis keys, `estimate_mean`, `estimate_std`, `n_repeats`, `n_zero_repeats` and `n_failed_repeats`. The columns of the function follow them (listed for each function in [The functions](#the-functions)). How `estimate_mean` and `estimate_std` are computed depends on the kind of quantity. A difference quantity is the difference of the estimates of separately trained networks: conditional MI, transfer entropy, interaction information and the quantities over time built on them. For a difference quantity, a rigorous fit and a plain estimate of an estimator that trains no network, such as `nmi.Estimator('ksg')`, these columns use the measured value of every repeat, negative values included. `estimate_mean` is then reported as 0 when it is negative, while `estimate_raw_mean` keeps the measured mean. A repeat with no value (NaN) is counted in `n_failed_repeats` and left out ([THEORY.md](THEORY.md#the-reported-number)). This happens, for example, when a network failed to train or a term of a difference failed. A network fails to train when its held-out evaluation is NaN for `Training(max_nan_epochs=...)` epochs in a row. The call then warns (`nmi.TrainingFailedWarning`) and goes on with its other networks. For a single network, `estimate_mean` and `estimate_std` use the repeats that produced a value. A repeat reported as 0 produced nothing and is counted in `n_zero_repeats` ([THEORY.md](THEORY.md#the-spread-over-repeats)). When every repeat produced nothing, `estimate_mean` is 0 and `estimate_std` is NaN. A plain estimate below zero is a measured value, so `n_zero_repeats` does not count it.

`estimate_std` is the spread over repeats of the analysis on the same data (NaN with fewer than two repeats). It measures how much the estimate changes when the networks are retrained. It is never an interval on the population value ([THEORY.md](THEORY.md#the-spread-over-repeats)).

`repeats` has one row per repeat. Each row gives the repeat's value `estimate` and the diagnostics of the network behind it:

| column | meaning |
|---|---|
| `test_mi` | the held-out MI at `best_epoch` |
| `best_epoch` | the epoch that the library picked. With `Evaluation(peak_fraction=...)` below 1 the estimate can come from an earlier epoch, `conservative_epoch`. |
| `peak_epoch` | the epoch at which the smoothed held-out curve is highest |
| `curve_diagnosis` | the library's verdict on the held-out curve |
| `band_first_epoch`, `band_last_epoch` | the first and the last epoch of the top of the held-out curve (the *band* in the code) |
| `band_train_mi_low`, `band_train_mi_high` | the lower and the higher of the training values at those two epochs |
| `test_eval_rows`, `train_eval_rows` | the number of held-out and training samples that each evaluation scores. An estimator that trains no network holds out no samples and scores every one, so the first is 0 and the second is the number of all samples. |
| `n_test_eval_blocks`, `n_train_eval_blocks` | the number of blocks in which each of those groups is scored |
| `train_mi_ceiling`, `test_mi_ceiling` | the logarithm of the number of training and of held-out samples in one block of the evaluation, in the units of the result. For InfoNCE this number is the ceiling of the value. SMILE, TUBA and NWJ have no such ceiling, so their values can lie above it. A result of KSG or of the Gaussian estimator has neither these two columns nor the two fractions. |
| `train_ceiling_fraction`, `test_ceiling_fraction` | the training and the held-out values divided by these two numbers. For InfoNCE they say how close each value came to its ceiling. |
| `retained_window_fraction` and the window counts | for windowed data |
| `test_mi_history` | the held-out MI at every epoch |
| `training_error` | the message of the error when the network failed to train (its `train_mi` is then NaN) |

A repeat that trains several networks (the difference quantities and the rigorous ladder) keeps the diagnostics of each network in `details[config_id]['trainings']`.

`estimate` is `None` whenever `dataframe` has more than one row. The results of a lag scan, a pairwise matrix, a precision curve or any grid over several configurations are in `dataframe`.

### Reading one value

`result.get(key)` looks for the key in `dataframe`, then in `details`, then in the kept embeddings and then in `repeats`. It returns the value when exactly one row, configuration or repeat contains it. When several do, it raises an error that names the table to look in. `result.keys()` lists the keys that `get` reads, in the order of these tables.

```python
result.get('test_mi_mean')            # one configuration: a number
result.get('error_amplification')    # the difference quantities
result.get('test_eval_rows')               # one repeat: a number
result.get('no_such_key', default=0)  # nothing holds it: the default
```

### Printing, saving and exporting

`result.summary()` prints the headline value and its spread. For a difference quantity it also prints the terms. For a rigorous fit it prints the half-width of the prediction interval, the reliability and the checks behind it. For the fits of several repeats or configurations it prints how many of them are reliable. For a permutation test it prints the p-value, or the smallest and the largest p-value of several rows. The reverse direction of a transfer entropy has a line of its own. For `pairwise` it prints the size of the matrix and the range of its values. For `coding_precision()` it prints the MI on the clean data, the precision and the MI at the threshold. The precision reads `(none)` when the MI never fell below the threshold. For `dimensionality()` it prints the reported dimension and the participation ratio of the reference fit. A result of one of these three analyses with several configurations gets these lines for each configuration.

`result.save(path)` pickles the whole object and returns the absolute path. Without a path, or with a directory, the file is named `neuralmi_{function}_{YYYYMMDD_HHMMSS}.pkl` after the function of the call. A path that ends in `/` is a directory. The method creates the directory of the file when it does not exist and adds `.pkl` to a file name without an extension. It never overwrites an existing file. `Results.load(path)` loads the object back. A loaded result draws and summarises itself from its `view`, so it needs none of the modules that computed it.

`result.to_dict()` converts every field into values that JSON can store, with arrays as nested lists and tables as lists of records. JSON has no value for NaN or for an infinity, so a number that is not finite becomes `None`. `estimate_std` of a result with one repeat is such a number. `result.to_json(path)` writes these values to a file with the extension `.json`, named the same way. Use `save()` and `load()` for an exact round trip.

### Embeddings

`Output(return_embeddings=True)` keeps the embedding of every window for each repeat, in the original order of the samples. The arrays therefore line up with the windowed data and with any labels indexed the same way. Their keys in `details[config_id]['embeddings']` are `repeat_id`, `(channel_x, channel_y, repeat_id)` with `pairwise=True` and `(channel_split_id, embedding_dim, repeat_id)` in `dimensionality()`. A function whose signals are `source` and `target` names the channels of a pair `channel_source` and `channel_target`. Each entry contains `embeddings_x` and `embeddings_y`. `dimensionality()` also keeps, for each split, the embeddings of the best restart at the dimension that the split reports, in `details[config_id]['embeddings_at_reported_dim']`. `Output(return_rotated_embeddings=True)` adds versions rotated so that dimension 0 has the most variance shared between X and Y (`embeddings_x_rotated`, `embeddings_y_rotated`) and the singular values of the rotation (`embeddings_rotation_singular_values`). `Output(return_rotation_matrices=True)` adds the two matrices of the rotation (`embeddings_rotation_x`, `embeddings_rotation_y`). `Output(track_embeddings=True)` keeps the embeddings at every epoch for `result.animate()` (`embedding_history_x`, `embedding_history_y`). With the same two settings the entry also contains the rotated history (`embedding_history_x_rotated`, `embedding_history_y_rotated`) and its rotation (`embedding_history_rotation_singular_values`, `embedding_history_rotation_x`, `embedding_history_rotation_y`).

Embeddings are available where a repeat trains one network: in the estimate of a quantity of one term, at each lag, for each pair and in `dimensionality()`. The difference quantities, the rigorous correction and `coding_precision()` refuse the setting, because they train several networks per repeat or evaluate one network many times. A quantity over time whose windows leave its conditioning group empty estimates plain MI with one network and keeps its embeddings. `mi_rate`, `instantaneous_exchange` and `directed_information_rate` do so at `history_window=0`. `custom_quantity` does so with a spec without a group `C`. A list of windows keeps the embeddings when every value of the list trains one network.

### Saving the trained networks

`Output(save_best_model_path=...)` saves every critic that a call trains, with its encoders, at its best epoch and together with the settings needed to rebuild it. It saves no decoder of `Model(use_decoder=True)`. The file contains every weight, so a network with `use_pretrained_weights=True` is rebuilt without loading its default weights again. Later, `nmi.extract_embeddings(path, x, y)` embeds new rows with a saved network. It cuts no window, so the rows must have the form of the rows that the network was trained on. Windows can also be flat rows, with the values of one channel after the values of the other. `nmi.data.create_dataset(x, y, window_size=...)` builds such rows with the window of the call, as `x_data` and `y_data` of its result. The call stops when the network cannot read the rows or when the rows have other channels than the rows of the training. The message gives the shapes of the rows and the form of the rows of the training. A network that was trained with `Preprocessing(channel_transform=...)` or `Preprocessing(time_transform=...)` reads transformed signals. `extract_embeddings` transforms nothing, and it warns about such a network. Fit the transform on the signals of the training and apply it to the new signals, as in `nmi.transforms.Standardize().fit(x).transform(x_new)`, before you build their rows. The file has the name of a class of yours, such as a `custom_encoder`, and no copy of its code. A class of a module that Python can import is found by this name. A class that another script or a function defines comes as `model=nmi.Model(custom_encoder=...)`. The call stops when a setting differs from the saved one, because a trained network keeps its settings. The message gives both values. Two settings can differ, because they do not describe the network. `max_rows_at_once` bounds the memory of the call. `warn_first_layer_parameters_above` is the threshold of a line of the log.

A label of a categorical signal has the same column in the rows of two recordings only when the same labels occur in both ([Signals](#signals)). When the labels of the recordings differ, build the rows of both in one call of `create_dataset`. Rows with another number of labels stop `extract_embeddings`. Rows with the same number of other labels run, and the network then reads each label as the label of the training in the same column.

The path is read as in `result.save(path)`, with the extension `.pt`. A call that trains one network writes to this file. A call that trains several networks saves each one under the path with its identifying labels added to the name. These labels are its grid values and `repeat_id`, plus its `n_chunks` and `chunk_id`, `term`, channel pair or `channel_split_id` where the call has them. Two values of a grid can have the same name, such as two classes that one function returns. The file of the second one then has a number at its end.

```python
result = nmi.mi(x, y, n_repeats=2, sweep_grid={'embedding_dim': [16, 32]},
                output=nmi.Output(save_best_model_path='models/best.pt'))
# models/best_embedding_dim-16_repeat_id-0.pt, ..., models/best_embedding_dim-32_repeat_id-1.pt
result.repeats[['embedding_dim', 'repeat_id', 'model_path']]
```

Each path is recorded as `model_path` in the row of its network in `result.repeats`, or in `details[config_id]['trainings']` where a repeat trains several networks. A chunk of a rigorous difference lists the paths of its terms in one cell. The path of a single saved network is `result.get('model_path')`. If you give a directory instead of a file name, the networks are saved under the generated name `neuralmi_<name>_<timestamp>.pt` with the same labels. `<name>` is the quantity of the call, such as `mi`, or its analysis, such as `dimensionality`. A large grid or a rigorous ladder of whole networks can fill a disk. The log of a call that saves several networks says so before the training. Afterwards it gives the number of the saved networks and their total size. `verbose=True` shows the log. To keep one model, rerun the configuration you want on its own. Permutation trials are never saved.

---

## The functions

Each quantity and each measurement has a function of its own. Every function returns a `Results` object ([What comes back](#what-comes-back)). A function of a quantity, such as `mi()` or `transfer_entropy()`, estimates its quantity. `result.estimate` gives the value. Two functions measure a property of the dependence instead. `dimensionality()` reports the smallest embedding size that carries `plateau_fraction` of the MI, as `result.get('dimension_at_most')`. `coding_precision()` reports how the MI falls as X is coarsened in time or in value, as `result.get('coding_precision')`.

### What each function accepts

The table lists the signals and the own arguments of each function. A function with a direction takes its two signals as `source` and `target`. The two transfer entropies also take one recording as `x` with `pairwise=True` and estimate every pair of its channels. Every function also takes the shared arguments: the groups of settings (`preprocessing`, `model`, `training`, `evaluation`, `split`, `estimator`, `output`), `sweep_grid`, `n_repeats`, `equalize_rows`, `n_workers`, `warn_networks_above`, `seed`, `device`, `verbose` and `show_progress`. The functions of the quantities also take the two steps `rigorous` and `permutation` ([Steps, repeats and grids](#steps-repeats-and-grids)). `help(nmi.mi)` lists the arguments of a function with their descriptions.

<!-- functions-table-start -->
| function | signals | its own arguments |
|---|---|---|
| `mi` | `x`, `y` | `window_size`, `step_size`, `step_fraction`, `lag`, `pairwise` |
| `conditional_mi` | `x`, `y`, `given` | `window_size`, `step_size`, `step_fraction`, `lag`, `pairwise` |
| `active_information_storage` | `x` | `history_window`, `future_window`, `stride` |
| `predictive_information` | `x` | `history_window`, `future_window`, `stride` |
| `cross_predictive_information` | `source`, `target` | `history_window`, `future_window`, `stride` |
| `transfer_entropy` | `x`, `source`, `target` | `history_window`, `future_window`, `both_directions`, `stride`, `lag`, `pairwise` |
| `conditional_transfer_entropy` | `x`, `source`, `target`, `given` | `history_window`, `future_window`, `both_directions`, `stride`, `lag`, `pairwise` |
| `interaction_information` | `x`, `y`, `w` | `window_size`, `step_size`, `step_fraction` |
| `mi_rate` | `x`, `y` | `history_window`, `half_window_x`, `stride` |
| `instantaneous_exchange` | `x`, `y` | `history_window`, `stride` |
| `directed_information_rate` | `source`, `target` | `history_window`, `stride` |
| `custom_quantity` | `data` | `spec`, `stride` |
| `dimensionality` | `x`, `y` | `window_size`, `step_size`, `step_fraction`, `embedding_dims`, `n_restarts`, `plateau_fraction`, `reference_dim`, `channel_split_method`, `n_channel_splits`, `temporal_lag`, `first_side_channels`, `confirm_steps`, `warn_restart_spread_above`, `warn_reference_held_out_shortfall_above` |
| `coding_precision` | `x`, `y` | `window_size`, `step_size`, `step_fraction`, `corruption_levels`, `corrupted_signal`, `corruption_method`, `n_noise_draws`, `threshold_fraction` |
<!-- functions-table-end -->

### `mi`

`mi(x, y)` estimates the mutual information $I(X;Y)$ between two signals. One network estimates it on each repeat.

```python
result = nmi.mi(x, y)
result.estimate
result.plot()          # held-out MI against epoch, with the chosen epoch marked
```

`conditional_mi()` is the same quantity given a third signal W ([below](#conditional_mi)). `dataframe` also gives the held-out MI at the chosen epoch as `test_mi_mean`. Without a `sweep_grid` the call runs one configuration once. For one configuration, `result.plot()` draws the training curve of each repeat. For several configurations, it draws the MI against the swept settings. `result.summary()` then names the best configurations (`result.best`, below).

### `conditional_mi`

```python
result = nmi.conditional_mi(x, y, given=w, n_repeats=5, n_workers=4)
result.estimate, result.get('estimate_std')
result.dataframe[['mi_xw_y_mean', 'mi_w_y_mean', 'error_amplification']]
result.plot()          # the terms beside the difference
```

The library computes $I(X;Y \mid W)$ for each repeat as $I(X,W;Y) - I(W;Y)$ from two networks. `repeats` gives the value of each repeat and its terms `mi_xw_y` and `mi_w_y`. A repeat that comes out negative is reported as 0 and keeps the measured difference in `estimate_raw`. A term whose network learned nothing enters as 0 with a warning that names the term.

Sometimes the network of a term gives a negative value on its training rows although its held-out value lies clearly above zero. Such a repeat has no value (NaN). A repeat in which the network of a term failed to train has none either. `failed_term` names the term. The same rule applies to every quantity that combines separately trained networks ([THEORY.md](THEORY.md#the-reported-number)).

`dataframe` adds the means of the terms and the `error_amplification`. This factor says how much the difference magnifies the relative error of the terms. With networks, a factor of `Evaluation(warn_error_amplification_above=...)` or more triggers a warning, because a difference that small should be interpreted together with its terms ([THEORY.md](THEORY.md#amplification)). The terms of KSG and of the Gaussian estimator are no separate estimates ([THEORY.md](THEORY.md#the-conditional-form)), so these estimators give no such warning.

The joint term takes X and W as a pair and encodes each part on its own branch ([The encoder of a difference](#the-encoder-of-a-difference)). X and W therefore need not share a channel count, a window length or a modality. A spike X with a continuous W works, and so do rows of W that were built before the call with their own window length. When the window of the call cuts W, W shares the grid of X and Y ([One grid for every signal](#one-grid-for-every-signal)).

### `interaction_information`

```python
result = nmi.interaction_information(x, y, w)
result.estimate                      # negative for redundancy, positive for synergy
result.dataframe[['mi_xw_y_mean', 'mi_x_y_mean', 'mi_w_y_mean', 'error_amplification']]
```

Interaction information $I(X,W;Y) - I(X;Y) - I(W;Y)$ ([THEORY.md](THEORY.md#interaction-information)) combines three networks per repeat. The library reports it as measured, including its sign. Its amplification factor is the sum of the magnitudes of the three terms divided by the magnitude of the result. A combination of three terms reaches a large factor more readily than a combination of two.

### `transfer_entropy`

```python
result = nmi.transfer_entropy(source=x, target=y, history_window=10, both_directions=True, n_workers=4)
result.estimate                                   # TE from the source to the target
result.dataframe[['estimate_reverse_mean', 'directionality_index_mean']]
```

Transfer entropy from the source X to the target Y is $I(X_{past}, Y_{past}; Y_{fut}) - I(Y_{past}; Y_{fut})$ for histories of `history_window` time steps and a future made of Y's next `future_window` time steps. The value changes when the two signals change places, so the call names them `source` and `target`. Its terms are the columns `mi_both_pasts_target_future` and `mi_target_past_target_future`. `both_directions=True` also estimates the direction from Y to X and the directionality index $(\mathrm{TE}_{X \to Y} - \mathrm{TE}_{Y \to X}) / (|\mathrm{TE}_{X \to Y}| + |\mathrm{TE}_{Y \to X}|)$. The reverse direction is `estimate_reverse`, with terms `mi_both_pasts_source_future` and `mi_source_past_source_future` and its own `error_amplification_reverse`. A repeat that comes out negative is reported as 0 and keeps the measured value in `estimate_raw` (`estimate_reverse_raw` for the reverse direction). `dataframe` has the mean and the spread of the reverse direction as `estimate_reverse_mean`, `estimate_reverse_raw_mean` and `estimate_reverse_std`. `n_failed_repeats` counts the repeats without a value from X to Y, and `n_failed_repeats_reverse` counts those without a value of `estimate_reverse`, such as a repeat whose reverse network failed to train. With `rigorous=True` each direction has its own ladder, and the reverse direction reports `estimate_reverse` with `estimate_reverse_prediction_error`, `estimate_reverse_error` and `is_reliable_reverse`. `n_reliable_repeats_reverse` counts its reliable fits. Transfer entropy measures predictive information flow, so a large value in one direction is no evidence of a causal influence in that direction ([THEORY.md](THEORY.md#temporal-information-quantities)).

`conditional_transfer_entropy(source=x, target=y, given=w, history_window=...)` is the same quantity given a third signal W. It also conditions both terms on the history of W. Without the rigorous correction, `details[config_id]['n_rows']` gives the number of rows that every term reads. With `both_directions=True` it counts the rows of the direction from the source to the target. Under a `lag` the reverse direction can read another number of rows.

The library builds the histories row by row from input series of shape `(n_samples, n_channels)`. Records of signals are first put on one grid whose rows are one time step wide and cover time without gaps ([One grid for every signal](#one-grid-for-every-signal)). The step of a record is the `bin_size` of spikes and one sample of a continuous signal. Categorical signals use the last axis of their rows for their categories, so they are refused.

### The quantities over time

`nmi.transfer_entropy`, `nmi.mi_rate` and the other functions over time each build the arrays that their quantity needs and then run the analysis `estimate`. They take the arguments that every function of a quantity takes (`help(nmi.mi)` lists them) and return a `Results`. [THEORY.md](THEORY.md#temporal-information-quantities) defines each quantity and the identities between them.

These functions record that consecutive rows are consecutive steps in time, so a ladder cuts contiguous chunks and the leak checks of the split apply. Rows given to `mi()` without a window carry no order in time, so a ladder cuts them in a random order. `mi(x, y, window_size=1)` reads the rows as the samples of a recording, so its ladder cuts contiguous chunks. On the same arrays and seed, `mi(x, y)` and `mi(x, y, window_size=1)` agree by default but can differ with a random split and an evaluation subset.

| function | quantity |
|---|---|
| `active_information_storage(x, history_window=k, future_window=1)` | $I(X_{past}(k); X_0)$ |
| `predictive_information(x, history_window=k)` | $I(X_{past}(k); X_{fut}(k))$ |
| `mi(x, y, window_size=1)` | $I(X_0; Y_0)$ |
| `cross_predictive_information(source=x, target=y, history_window=k)` | $I(X_{past}(k); Y_{fut}(k))$ |
| `mi(x, y, window_size=w)` | $I(X_{1:w}; Y_{1:w})$, in windows of `w` samples |
| `transfer_entropy(source=x, target=y, history_window=k, future_window=1)` | $I(Y_0; X_{past} \mid Y_{past})$ |
| `conditional_transfer_entropy(source=x, target=y, given=w, history_window=k, future_window=1)` | $I(Y_0; X_{past} \mid Y_{past}, W_{past})$ |
| `interaction_information(x, y, w)` | $I(X,W;Y) - I(X;Y) - I(W;Y)$ |
| `mi_rate(x, y, history_window=h, half_window_x=L)` | $I(X_{all}(L); Y_0 \mid Y_{past}(h))$ |
| `instantaneous_exchange(x, y, history_window=k)` | $I(X_0; Y_0 \mid X_{past}(k), Y_{past}(k))$ |
| `directed_information_rate(source=x, target=y, history_window=k)` | $I(X_{past}(k), X_0; Y_0 \mid Y_{past}(k))$ |

The value of the four quantities with a direction changes when their two signals change places, so their functions take the two signals by name, as `source` and `target`. The source is X and the target is Y in the definitions.

$X_{all}(L)$ is a window of $2L+1$ steps centred on $Y_0$. `half_window_x` sets its $L$.

### Calling them

Plain arrays passed on their own are series of shape `(n_samples, n_channels)`, or `(n_samples,)` for one channel, sampled on a regular grid. The offsets count the rows of this grid. Records of signals first go onto one shared grid with one time step per row. The offsets then count the rows of that grid. The step of a record is the `bin_size` of spikes and one sample of a continuous signal, so the rows cover time without gaps. A spike record therefore needs a `bin_size`. A grid over `bin_size` can give it. Each configuration of a grid over `bin_size` or `sample_rate` reads the step of its own value. When the records give different steps, the grid has the shortest one, so every recorded sample has a row. A plain array has no clock and counts samples. Beside a record with a clock it has no time on that grid, so the call stops and asks for a record with `timestamps` or a `sample_rate`. Beside records without a clock it is read as they are, one row for each sample. This is the route for spike times and for signals on different clocks. It is the same for every quantity over time, transfer entropy included:

```python
r = nmi.active_information_storage(nmi.Spikes(spike_times, bin_size=0.1), history_window=3)
```

A function over time takes no window, because an offset of one row would otherwise skip the steps inside a row or reach back into the row before. A categorical signal spends the last axis of its rows on its categories, so a function over time refuses it. Pass rows built in any other way to `nmi.mi()`.

The grid keeps every row, because dropping one would put two distant rows next to each other and change what an offset means. The rows without a spike therefore stay, whatever `drop_empty_windows` says. A row of a continuous signal holds the sample of that signal that is nearest to its time. Each sample belongs to the one row that is nearest to it. The rows of a signal that is slower than the grid therefore share its samples out. A row without a sample of its own is missing. Such rows lie inside a hole of the recording and between the samples of a slower signal. A row of the quantity reads several rows of the grid at its offsets. It is dropped when one of them is missing. A line of the log gives the number of the dropped rows. The call stops when no row of the quantity is left. Its message names the `bin_size` that gives faster spike signals the step of the slower signal, and the interpolation that reads a value for every row of the slower signal. The transforms of `Preprocessing` are fitted on the rows that are not missing. Under `Preprocessing(time_transform='ar')` a row whose filter reads a missing row is missing as well.

The five functions that cut windows (`mi`, `conditional_mi`, `interaction_information`, `dimensionality` and `coding_precision`) take the window as their argument `window_size`. It cuts every signal of the call. A plain array is then a continuous signal without a clock.

`mi_rate`, `instantaneous_exchange` and `directed_information_rate` condition on a group with its own window length. Like every joint term, their joint term takes the two groups as a pair ([the encoder of a difference](#the-encoder-of-a-difference)).

```python
r = nmi.mi_rate(x, y, history_window=[0, 5, 10, 20], half_window_x=20, n_workers=4)
```

A window on X that is too narrow (`half_window_x`) leaves signal out, so the estimate comes out too low. Too little history on Y (`history_window`) can make the estimate too high or too low. It is too high when the memory of Y comes from what Y shares with X, and too low when Y has a private memory that its own past would cancel ([THEORY.md](THEORY.md#temporal-information-quantities)). Sweep one of the two, fix it past its knee and then sweep the other. An iterable for both runs every combination of their values. `half_window_x` has no default, because the answer depends on it as much as on `history_window`.

Every window parameter (`history_window`, `future_window`, `half_window_x`) is a whole number of steps and is checked the way `stride` is. The conditioning histories (`history_window` of `mi_rate`, `instantaneous_exchange` and `directed_information_rate`) may be 0. There is then nothing to condition on, so the call computes $I(X_0; Y_0)$, the MI within one time step, as one estimate and warns. For `mi_rate`, this is the MI between the present of Y and the whole window of X. In the sweep above, the `history_window=0` point is this baseline.

### Quantities without a named function

Every quantity above except interaction information is $I(A;B \mid C)$ for some choice of processes and offsets in each group. Each builds its rows from this *spec*. `custom_quantity` runs a spec for a quantity that has no function of its own, in the same way as the named functions:

```python
spec = {'A': [('x', s) for s in range(-10, 0)],     # X's past
        'B': [('y', 0)],                            # Y now
        'C': [('y', s) for s in range(-10, 0)]}     # given Y's past
r = nmi.custom_quantity({'x': x, 'y': y}, spec, stride=1)
```

An offset counts time steps, with negative offsets in the past and zero at the present. Every group is cut to the range over which all its offsets exist. A spec with a `C` group is the difference of two networks. Its joint term takes the pair (A, C). A spec without a `C` group is a single MI estimate. A signal of `data` that no group of the spec reads is left out with a warning that names it. `result.settings['spec']` records the spec. The rows record their geometry, so the leak checks of the split, the rigorous chunks and the permutation blocks treat them as the rows of a quantity over time. `neural_mi.data.build_offset_arrays(data, spec, stride=...)` returns the arrays of A, B and C themselves, each of shape `(n_valid, n_channels, n_offsets)`. C is `None` for a spec without a `C` group. If you pass these arrays to `nmi.mi()` by hand, the library does not know that they are in time order. `build_offset_arrays` takes each signal as an array of shape `(n_samples, n_channels)`. It refuses a signal with a value that is NaN, infinite or complex and a signal without data with the message of a call.

---

### `dimensionality`

```python
result = nmi.dimensionality(x, n_channel_splits=5, n_workers=4)
result.get('dimension_at_most'), result.get('dimension_at_most_std')
result.plot()          # MI against embedding_dim, with the reported dimension
```

`dimensionality()` estimates the MI at a series of embedding sizes and reports the smallest size whose curve reaches `plateau_fraction` (0.95) of its plateau ([THEORY.md](THEORY.md#the-dimension-that-carries-the-shared-information)). This value is an upper bound on the number of dimensions needed to carry that fraction of the shared information. An encoder with spare capacity can build combinations of the true factors. These combinations look like factors in its spectrum but add nothing to the MI, so the participation ratio counts them while the curve does not.

A large reference fit runs first (`reference_dim`, 64 unless set). Its participation ratio sets the size of the grid of `embedding_dim`. The grid of each split stops once three values in a row reach the threshold. `embedding_dims=range(1, 13)` fits exactly the values given. Each value gets `n_restarts` networks (4) and the best one counts. The messages say when the grid grows, stops early or is extended ([MESSAGES.md](MESSAGES.md#dimensionality)). A grid on a log scale skips values. With a participation ratio of 15 the grid is 1, 2, 3, 5, 7, 10, 14, 21, 30, so data that need 11 dimensions give a reported dimension of 14. The summary and the last line of the log then name the next smaller value that was fitted, here 10.

Without `y`, the function splits the channels of X into two halves with `channel_split_method` and compares the halves. `'random'` draws `n_channel_splits` (5) different channel assignments and reports the median value with the standard deviation over splits. The other split methods give one split. A list of `first_side_channels` gives one split as well. It divides the named channels from the other channels. With `y`, the two views are X and Y. The image splits (`'horizontal'`, `'vertical'`, `'row_interleaved'`, `'column_interleaved'`, `'diagonal'`, `'antidiagonal'`) need input of shape `(N, C, H, W)`. The two diagonal splits cannot be used with the encoders `'cnn'` and `'cnn2d'` or with a network of torchvision, because these encoders read each half as a rectangle.

The two halves are channels of the same rows, so every fit of the call reads the windows of the whole recording ([One grid for every signal](#one-grid-for-every-signal)). In a recording of spike times these are the windows in which at least one neuron fired, so one half can be silent in some of them. The choices that the library fits to a signal come from the whole recording as well. A neuron that `drop_bursty_neurons=True` leaves out is in neither half. It keeps its number, so `first_side_channels` counts it.

The lagged split (`'lagged'`) compares X with X `temporal_lag` samples later. The lag counts samples also when the call has a window. For rows built already it counts rows. With a window of 4 samples and `temporal_lag=1` the two sides of a row share 3 samples, so their MI is above zero even for white noise. From `temporal_lag=4` on they share none. Spike times have no samples, so a call that asks for this split of them stops.

`dataframe` has one row per split and `embedding_dim`. Its `estimate_mean` averages the restarts, `best_restart_mi` is the best of them and `mi_running_max` is the running maximum from which the reported dimension is taken. The participation ratios are `participation_ratio_eig_mean` and `participation_ratio_singular_mean`. `repeats` keeps every network. `details` gives `dimension_at_most`, `dimension_at_most_std`, `dimension_at_most_per_split`, `plateau_mi` (per split), `embedding_dims` (every value fitted), `reference_dim`, the participation ratios of the reference fit (`participation_ratio_singular` and `participation_ratio_eig`) and `has_stopped_early`. A split has no reported dimension when its reference networks found no information ([THEORY.md](THEORY.md#the-curve-and-the-reported-dimension)). When no split has one, `dimension_at_most` is `None`. `result.summary()` then says that the result has no reported dimension.

The function uses the hybrid critic unless `critic` is set. It runs a separable critic with a warning and refuses the concat critic, because that critic has no embedding of either side. Unless you set them, `max_epochs` is 500 with `patience` 50. Without `y`, each half has an encoder of its own, and the two encoders have the same form. `Model(use_shared_encoder=True)` gives halves of one size one encoder. The reported dimension can then be higher than the number of shared factors when the halves mix these factors with different weights ([THEORY.md](THEORY.md#the-reported-dimension-as-an-upper-bound)). The lagged split has the same channels on both sides, so one encoder reads both sides there unless you set `use_shared_encoder=False`. With a setting of the second encoder (`encoder_y`, `custom_encoder_y`, `hidden_dim_y`, `n_layers_y` or `embedding_dim_y`), the encoders of the halves differ in form. The call then warns, because an encoder that differs between the halves makes the curve hard to interpret. In this function the hybrid critic uses layer normalisation in its encoders and its head unless `norm_layer` is set. Layer normalisation keeps the fits at an embedding size equal to the dimension from stalling below the full value. It also divides out the overall scale of each sample's hidden activations, so it can lower the whole curve where that scale carries information. The reported dimension is measured against the curve's own plateau. The function sets the embedding sizes and the repeats itself, so it refuses `embedding_dim` in `sweep_grid` and `n_repeats` above 1.

---

### `coding_precision`

```python
result = nmi.coding_precision(nmi.Spikes(spikes), nmi.Continuous(behaviour, timestamps=behaviour_t),
                              window_size=0.05,
                              corruption_levels=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
                              threshold_fraction=[0.9, 0.5])
result.get('baseline_mi')
result.get('coding_precision')               # None when MI never fell below the threshold
result.get('coding_precision_by_threshold')           # one entry per fraction
result.plot()
```

`coding_precision()` trains one network on the clean data, freezes it and evaluates it on data corrupted at each level $\tau$ of `corruption_levels`. The frozen network is the one of the epoch at which the call reports the estimate. With `Evaluation(peak_fraction=...)` below 1 this epoch can come before the best one. Every $\tau$ scores the training rows behind the reported estimate (`Evaluation(train_eval_rows=...)`), in the blocks of the baseline. The value at $\tau = 0$ is the reported estimate. The `'rounding'` method moves every value to the centre of its bin of width $\tau$. A value on the edge between two bins belongs to the bin that starts there. It may lie before the edge by up to a millionth of a bin, or by four steps between two numbers of 32 bits at its size when that is more. The `'noise'` method adds uniform jitter on $[-\tau/2, \tau/2]$ and averages over `n_noise_draws` draws. Each level has draws of its own, so its value does not depend on the other levels of the list. The levels are in the units of the signal. Behind a transform of `Preprocessing` they are in the units of the transformed values, and the call warns. The coding precision is the smallest $\tau$ at which the MI falls below `threshold_fraction` times the baseline ([THEORY.md](THEORY.md#spike-timing-precision)). It is `None` when the MI stays above that value at every level and when the baseline is 0. With a list of fractions, `coding_precision_by_threshold` has one entry for each fraction. `details[config_id]['coding_precision']` then reports the entry of the largest fraction, whatever the order of the list. `corrupted_signal` sets whether X, Y or both are corrupted. `Split(train_indices=..., test_indices=...)` fixes the split on which the baseline is trained.

Both methods corrupt only the entries that contain a measurement. A spike window stores its spike times in a fixed number of slots and fills the unused slots with `padding_value`. A pad set with `start_pad_fraction` is taken off a stored time before the corruption and added back after it, so the pad does not move the bins of the rounding. The unused slots and the empty bins stay as they are. So does the 0 in the column of a label that a window does not contain. In a continuous signal a value of 0 is a measurement like every other value, such as the speed of an animal at rest. It is corrupted as well. The function reads a plain array as a continuous signal. It therefore corrupts the unused slots of rows that `create_dataset` built from spike times when the call receives these rows as an array. Pass such a signal as `nmi.Spikes(...)` with a `window_size`. Neither method creates a spike in an unused slot or moves a spike onto the empty value. On spike data with `bin_size`, the function degrades the counts in each bin and leaves the spike times alone. To measure timing precision, use the spike-time representation without `bin_size`.

`dataframe` has one row for each $\tau$, including $\tau = 0$. `estimate` is therefore `None`, and the baseline is `get('baseline_mi')`. `repeats` has one row per evaluation of the frozen network, without the diagnostics of its training. Under `'noise'` each draw of the noise is one evaluation, with its number in `noise_draw_id`. `n_repeats` and `estimate_std` of `dataframe` then give the number of the draws and the spread over them.

Beyond the threshold, the curve leaves the region in which the estimator can be trusted. The frozen critic saw only clean inputs, so a lower bound such as InfoNCE can fall arbitrarily far below zero on the corrupted inputs. Points below zero are reported as 0 with a warning and keep their measured values in `estimate_raw`. The coding precision is the $\tau$ at which the curve crosses the threshold.

`coding_precision()` trains one baseline network for each configuration of `sweep_grid`. It refuses repeats (`n_repeats` above 1) and `Output(return_embeddings=True)`. It takes no `rigorous` and no `permutation`. The baseline trains with the offset of the windows of [Window shifting](#window-shifting). Windows that are aligned to trials without a gap between them, or that are shorter than a trial, need `Training(use_random_window_offset=False)` here as well, because a network that learned the moved rows scores the unmoved rows worse.

## The signals and the arguments of a function

A function takes each signal as a plain array or as a record that says what the signal is. Its own arguments then say where and when the function estimates: the window of the call (`window_size`), the lags (`lag`), the pairs of channels (`pairwise`) and the stride of the rows over time (`stride`). The last parts describe the preparation of the signals, the rows of a call without training (`create_dataset`) and the generators of data with a known answer.

### Signals

Three words name the parts of the data of a call. A sample is one value of a signal at one time. A row is what the estimator receives, such as a window of each signal. A step is the time step at which a quantity over time reads its signals. `step_size` is the distance between the starts of two windows. It is no step in this sense.

A record says what a signal is and how to read it. Pass the data in the record of its kind. The window of the call (`window_size`) cuts every signal into rows. A plain array of one or two dimensions is a continuous signal without a clock when the call has a window. Without a window the library takes a plain array as rows that are built already. An array of one dimension is one channel, with a window and without one. It gives the result of the column `data[:, None]`.

| data | record | data shape |
|---|---|---|
| continuous signals (LFP, EEG, calcium) | `nmi.Continuous(data)` | `(n_samples, n_channels)` |
| spike trains | `nmi.Spikes(spike_times)` | a list with one array of spike times per neuron |
| discrete states | `nmi.Categorical(labels)` | `(n_samples, n_channels)` of labels |
| already windowed | none | `(n_rows, n_channels)` or `(n_rows, n_channels, window)` |
| image-like | none | `(N, C, H, W)`, passed through unchanged |
| rows of more than four axes | none | `(n_rows, n_channels, ...)`, passed through unchanged |

```python
result = nmi.mi(nmi.Spikes(spike_times, bin_size=0.01),
                nmi.Continuous(behaviour, timestamps=behaviour_t),
                window_size=0.1)
```

Every signal that the window cuts becomes a tensor of windows of shape `(n_windows, n_channels, width)`. Already windowed 2-D data get a last axis of size 1. 4-D data are passed on unchanged for `encoder='cnn2d'` and the image augmentations. Rows of more than four axes are passed on unchanged as well. The MLP, the concat critic, KSG and the Gaussian estimator read each of these rows as one flat vector, so the estimate is that of the windows `x.reshape(len(x), x.shape[1], -1)`. For every other encoder of the library the call refuses such rows and names the shapes that the encoder reads. An encoder or a critic of your own gets the rows as they are. A record keeps the data and the settings and checks nothing when it is built. The call that receives it reads it. [PARAMETERS.md](PARAMETERS.md#the-records-of-a-signal) lists the settings of each record.

The library numbers the labels of a categorical signal $0, \dots, n-1$ in sorted order. This is so for integers, floats, words and dates. The rows have one column for each label in this order, so the labels 3, 5 and 9 have three columns. A line of the log lists the labels unless they are the numbers $0, \dots, n-1$ already. The labels of one signal must all be numbers, all be words or all be dates, because labels of mixed kinds have no order. A label that is missing, such as `None` among words, stops the call as a sample that is NaN does.

The samples of a signal, its time stamps, its spike times and its labels can be numbers of any real type and of any layout in memory. An array of objects that are numbers, a big-endian array, a view with a negative stride such as `x[::-1]`, an array in the order of Fortran, a read-only array, a tensor that requires grad, a tensor of `torch.bfloat16` and a tensor on a GPU give the result of the plain array of the same numbers. So do a list, a tuple, a table or a series of pandas and every other object that numpy reads as an array. A call reads the rows of a table in the order in which they stand and does not read its index. A list with one array of spike times for each neuron is no array of samples. Pass it in the record `nmi.Spikes`. A list of tensors gives the result of the list of their numbers. A call reads a tensor that requires grad without its gradient. A signal of complex numbers is refused, because one value of a signal is one real number. `np.column_stack([np.real(x), np.imag(x)])` gives the real part and the imaginary part of the samples `x` as two channels.

The width of a window depends on the kind of signal:

| signal | width of a window of `window_size=w` |
|---|---|
| continuous | $\lceil w / p \rceil$ recorded samples that follow each other, for one sample every $p$ |
| categorical | the number of categories, under `encoding_method='majority_vote'` and `'probability'`; categories times samples under `'full_trajectory'` |
| spikes, spike times | `max_spikes_per_window`, set by the densest window |
| spikes, with `bin_size` | $\lceil w / \mathrm{bin\_size} \rceil$ bins |

A window that starts on a sample contains every sample whose time stamp falls inside it. A window of 0.5 s that starts on a sample of 25 Hz data therefore holds the samples at 0 s, 0.04 s and so on up to 0.48 s. These are 13 samples, although 0.5 s is 12.5 sample periods. A window of a continuous signal that starts between two samples holds as many samples, from the sample nearest to its start ([One grid for every signal](#one-grid-for-every-signal)). A warning gives the number of samples whenever a window, a step or a lag is not a whole number of samples.

`x_window_width` and `y_window_width` on the rows that `create_dataset` returns give the widths directly.

### Units of time

A signal with `timestamps` is windowed in the units of its time stamps. Time stamps are numbers, so a call refuses dates and durations. `(t - t0) / np.timedelta64(1, 's')` gives the seconds from the date `t0` to each date of an array `t`. Every signal of the call needs the same `t0`, because the signals share one clock. `t / np.timedelta64(1, 's')` gives the seconds of an array `t` of durations. A `sample_rate` beside time stamps describes the same clock, so its period must agree with the period of the time stamps within a hundredth of it. The rate then gives the period, and the time stamps still say when each sample was taken. A rate that disagrees stops the call. Labels that are read at their time stamps lie on no clock, so their rate gives the length of a slot. A continuous or categorical signal with a `sample_rate` but no time stamps is windowed in seconds on the clock $t_i = i / \mathrm{sample\_rate}$. A continuous or categorical signal with neither is windowed in samples. A plain array is windowed in samples too. Spike times are taken as seconds, so a record of spikes has no `timestamps`. `window_size` and `step_size` are in these units. Signals with different sample rates share one window and one step in time. The library cuts the windows in one of two ways. It cuts each signal by its own sample numbers when every signal has a regular clock, when the signals start together and when their steps of whole samples stay together. Over the whole recording the windows of two signals may then move apart by at most half a sample of the slowest signal. A step that is no whole number of samples is then rounded up. In a call on signals of 30 Hz, a step of 0.25 s is 7.5 samples, so the windows step by 8 samples, or 0.267 s. In every other call the windows are placed on one grid in time. The step then keeps its length. A call on a signal of 30 Hz and a signal of 100 Hz is an example. A step of 0.25 s is 7.5 samples of the first signal and 25 samples of the second. Spike times, a missing sample, an interpolation and labels that are slower than the window also need the grid in time. A window of a continuous signal on the grid starts with the sample nearest to its start, so the windows of the 30 Hz signal start up to about half a sample period away from the grid. The warning about such a step gives the largest distance and the steps that are a whole number of samples of every signal. A lag of a call with a window is in the unit of the window of each signal, as the window is ([`lag`](#lag)). A call without a window counts its lag in rows. A quantity over time counts its lag in steps of its grid. On data that are already windowed, a lag counts windows. The library warns when this happens.

A time can have any sign. A recording whose time counts from a stimulus at 0 has time stamps and spike times below 0. Only the times of the signals relative to each other matter, so a recording whose signals all move by one time gives the same rows and the same estimate. The `duration` of a spike signal is the time at which the signal ends, so it moves with the spike times. A continuous or categorical signal without time stamps starts at 0. A call with such a signal leaves out the spikes before 0.

`step_size` sets how far each window moves on, in the unit of `window_size`. `step_fraction` sets the same step as a fraction of `window_size`. A call that sets both stops, because both write the step between two windows.

| setting | step at `window_size=0.5` |
|---|---|
| neither (default) | 0.5: windows touch |
| `step_size=0.25` | 0.25, half of the window, 50% overlap |
| `step_fraction=0.25` | 0.125, a quarter of the window, 75% overlap |
| `step_size=2.0` | 2.0, with 1.5 unread between two windows |

`step_fraction=0.25` keeps an overlap of 75% at every window size. A step longer than the window leaves the samples between two windows unread. Where the windows are cut by sample numbers, the step is rounded up to whole samples ([units of time](#units-of-time)). A step of 0.125 s is then 0.13 s at 100 Hz.

### One grid for every signal

All the signals of a call are windowed on one grid (the *row plan* of the call). The grid starts at the latest start among the signals and ends at the earliest end. A spike signal starts at the first spike of any neuron. It ends at its `duration`, or at its last spike without one. A spike signal without a spike starts at 0, or with the other signals when these start before 0. When a continuous signal or a categorical signal that is read on a clock is part of the call, the grid starts on a sample of the first such signal in the order of the call. A window is kept only where every signal has data. A window that would reach beyond the end of a recording is left out. For spikes without `duration`, this is usually the window that contains the last spike. A window covers the same interval in X, Y and W. Each signal keeps its own kind, settings and clock:

```python
result = nmi.conditional_mi(nmi.Spikes(spikes, bin_size=0.1),
                            nmi.Continuous(position, timestamps=pos_t),
                            given=nmi.Categorical(direction, timestamps=pos_t),
                            window_size=1.0)
```

The grid leaves out the samples of a signal outside the stretch that every signal covers. A line of the log gives their number for each signal. The spikes of a record after its `duration` lie outside that stretch too. With a lag the windows of a signal can reach beyond the stretch. The line then names the lag and counts the samples that no window reads. Two signals without a clock count their samples. When they differ in length, the call reads them on one clock from their first samples to the end of the shortest signal. The call cannot know whether one recording is shorter or whether the signals have different sample rates, so it warns and names `sample_rate`. A quantity over time reads its plain arrays in the same way.

Each signal has its own description, so two signals of one kind are each written out, as in `nmi.Continuous(x, sample_rate=1000)` and `nmi.Continuous(y, sample_rate=1000)`. Every setting is resolved once for the whole call, from the records and the defaults (`data.plan.resolve_streams`). A record refuses a setting that its kind does not have when it is built.

Rows passed in already built (a 3-D array) have no raw series to cut. They cannot share a call with a signal that the window cuts, because they have no time axis to align windows against. Every signal is therefore either cut by the window of the call or passed already built. The classes of a set of images are such a case. `nmi.data.create_dataset(nmi.Categorical(labels), window_size=1).x_data` gives one row for each label, and `nmi.mi(images, rows)` reads them beside the images. When some signals need cutting, the row plan of the call builds the rows of every signal on one grid. Rows built in advance must also match every other signal row for row. Signals whose counts differ are refused rather than cut to the shorter one. The grid has one window and one step, those of the call. `nmi.custom_quantity` places a signal at its own offsets, before the window of X or across it ([Quantities without a named function](#quantities-without-a-named-function)).

Every term of a quantity uses the rows of the plan and only selects its signals. For example, the conditioning term of conditional MI uses W and Y on the same rows on which the joint term uses X, W and Y. The library fits its choices to the data of each signal, so they come out the same in every term. These choices are the categories of a categorical signal, the bursty neurons of a spike signal (`drop_bursty_neurons`) and its spike slots.

A window of a continuous signal holds recorded samples. Its n values are n samples that follow each other, from the sample nearest to the start of the window. When the start lies within a twentieth of a period of the middle between two samples, the earlier sample comes first. The period of a signal is `1 / sample_rate` when the signal has a `sample_rate`. Otherwise the median interval between its time stamps finds the intervals of one period, and the period is their mean. The mean keeps the count of the samples of a window when the stamps jitter. A pause between two samples longer than `gap_factor` periods is a hole (1.5 periods by default). The samples of a window never reach across a hole. A window is therefore dropped when the samples after its first one reach a hole or the end of the recording before the window is full. It is also dropped when its start lies in a hole or outside the recording. A stretch is a part of the recording without a hole. The library fits a regular clock to the time stamps of each stretch and compares the start of a window with the places of the samples on this clock. Small errors of the time stamps therefore do not change which sample comes first. When one of the two samples around the start is stamped a quarter of a period or more off the clock, the library compares the start with the two time stamps instead. The earlier sample then comes first up to 0.55 of the way to the later one. This happens in a recording whose rate drifts. The edges of a stretch follow the rule of the middle between two samples. A start is read up to 0.55 periods after the last sample of a stretch. It is also read when it lies less than 0.45 periods before the first sample. A sample at an edge counts at its time stamp as well when it is stamped a quarter of a period or more off the clock. One missing sample makes a pause of two periods, so every window that would contain it is dropped. Time stamps that lie less than a quarter of a period off a regular clock make no pause of 1.5 periods, so they drop no window. A signal whose samples lie half a period off the grid keeps one alignment over the whole recording, also when its time stamps jitter. With `gap_factor=2.5` a window reaches across one missing sample. Its later values are then one slot early. A line of the log gives the number of such windows.

A categorical window holds the labels of the samples that a continuous window with the same start holds. It has one slot for each sample period of its signal. Its first slot holds the label of the sample that the rule above takes first. The next slots hold the labels of the samples that follow it. A pause longer than 1.5 periods ends a stretch of labels. When a window reaches across such a pause, the slots after the last label of the stretch stay empty up to the first slot whose start takes a sample by the same rule. That slot holds the label of this sample. The slots after it hold the labels of the samples that follow it. A label after a pause therefore keeps its place in time. A window that is shorter than one period of its labels has one slot. It holds the label that its start takes only when the label lies at most 0.55 windows before the start or less than 0.45 windows after it. The library measures this distance on the clock of the labels, or by the time stamp of the label when it lies a quarter of a period or more off the clock. On a regular clock a label that is slower than the window therefore belongs to the window whose start is nearest to it. With a step shorter than the window, it belongs to every window whose start lies within these bounds. Where labels are stamped a quarter of a period or more off the clock, two of them can lie nearest to one window. The window then holds one of the two. A window within a hundredth of a period of one period counts as one period. A categorical window lies within the samples of its signal, from the first sample to the end of the sample period of the last one. No slot of a window lies after the last label. It is kept only when at least `min_coverage_fraction` of its slots hold a label, so a window without a label is always dropped.

This reading is the default, `nmi.Categorical(reading_method='clock')`. It reads the labels as samples on a clock. Labels whose time stamps lie on no clock, such as events or the labels of trials, need `reading_method='timestamps'`. A window then holds every label that is stamped inside it, from its start to its end. A label that is stamped before a start by up to a millionth of the window belongs to the window that starts there. With time stamps as large as Unix time, this distance is four steps between two float numbers. A label goes into the slot that its stamp falls in, counted in label periods from the start of the window, so a slot can hold several labels. Two labels can share a time stamp under this reading. The library measures the period of the labels as it measures the period of every signal, from the median interval of the time stamps. A call therefore stops when more than half of these intervals are 0. The reading on a clock holds one sample at each time and refuses labels that share a time stamp. Under `encoding_method='full_trajectory'` a slot holds the number of its labels of each category. `'majority_vote'` and `'probability'` count every label of the window. A call that reads labels on a clock counts the labels that are stamped more than 0.8 slots before the time of their slot or more than 0.7 slots after it. A slot here is one label period long and at most as long as the window. The count leaves out a label when every other signal that is read on a clock holds a sample with the time stamp of the label at the place of its slot in the same window. Such a label is the label of the sample beside it, as when X and the labels are two channels of one device and share their time stamps. A continuous signal without an interpolation and a categorical signal with `reading_method='clock'` are read on a clock. When the count is above zero, the call warns and names `reading_method='timestamps'`.

Every result reports the share of the windows that the call kept (`retained_window_fraction`) and the counts behind it (`n_windows_built`, `n_windows_retained`). These counts describe the windows of the recording. The row of a pair of channels in `result.repeats` counts the windows that the pair keeps ([`pairwise`](#pairwise)). `equalize_rows=True` keeps only the first rows of a value of a list or of a pair of channels, but each of them still reports every window of its recording. Rows passed in already built have no windows, so their counts are empty and their share is 1. A window must be valid in every signal, so three signals that each keep 62% of their windows keep only about 24% jointly. A call that drops windows says so once, in a line of the log. The line gives the number of the dropped windows of each signal with the cause: a hole of a continuous signal, a window that reaches outside the recording, a spike window without a spike, a categorical window without a label or a categorical window with too few labels. For a hole it gives the most frequent pause and the longest one. It names the setting that fills the most frequent pause and the number of the windows that this setting keeps. That setting is `'linear'` with a `gap_factor` half a period above the most frequent pause. Where the pairs of channels keep different windows, the line gives these numbers for the pair with the fewest windows. The line becomes a warning when the share of the kept windows is below `Evaluation(warn_retained_window_fraction_below=...)`, 0.5 by default. When fewer rows than `warn_rows_below` reach the estimator, the small-sample warning also gives the number of the dropped windows and the settings that bring them back.

### Interpolation of a continuous signal

By default a window of a continuous signal holds recorded samples ([One grid for every signal](#one-grid-for-every-signal)). `interpolation_method` of `nmi.Continuous` asks for values between its samples instead. Each value is then read at the time of its slot. The slots of a window lie one period apart, from the start of the window on. A window is dropped when one of its slots lies in a hole, before the first sample or after the last one. `gap_factor` says how long a pause an interpolation may cross. At the default of 1.5 it fills no missing sample.

```python
result = nmi.mi(nmi.Continuous(lfp, timestamps=t_lfp),
                nmi.Continuous(speed, timestamps=t_speed, interpolation_method='linear', gap_factor=2.5),
                window_size=0.5)
```

The library offers three kinds by name. The numbers come from a model of a smooth signal with noise. Every reading has an exact value in that model.

| kind | its use | what to watch |
|---|---|---|
| `'linear'` | Filling missing samples. Between samples it also tolerates a clock with jitter, where `'sinc'` fails. | Between two samples it removes up to half of the noise of a sample. Rows of one value then read up to 25% too high. They read up to 61% too high when both signals are read between samples. Storage rises. A filled value contains the next recorded sample. Across a pause of two or more samples that sample is later than the row after the filled one. |
| `'previous'` | A signal that keeps its value between two samples, such as a level that is logged when it changes. It is the one kind that uses no later sample. | For any other signal a value is old. Rows of one value read 0.4 to 33% too low for a smooth signal that changes over 2 to 10 periods. In a quantity over time a filled row repeats the row before it. |
| `'sinc'` | Reading a regularly sampled signal between its samples, such as two signals on two clocks, when the signal changes within a few sample periods. The default then reads 2 to 15% too low, and `'sinc'` reads at most 1.2% too high. | It fills no missing sample, so a call with a `gap_factor` of 2 or more stops. It needs a regular clock. The call warns when the time stamps lie more than `warn_clock_deviation_above` periods off one, a tenth by default. A value uses 16 samples on each side, so a window nearer than that to a hole or to an end of the recording is dropped. |

A function `f(timestamps, values, target_times)` is a kind of your own. `values` has one row for each sample and one column for each channel. The result has one row for each target time. The library calls the function once for each stretch between two holes, with the target times inside that stretch.

A kind that reads samples outside a window makes neighbouring windows share samples. `'sinc'` does so for every window, by 16 periods on each side. `'linear'` and `'previous'` do so by one sample. The span of a row that the checks of the split read includes this reach. On a grid that is faster than a signal, a row of one slot reads the samples within a period on each side of it, and the span covers them as well. The library cannot know how far a function of your own reads, so the span includes no reach for it.

A line of the log gives the number of the values of the kept windows that are no recorded sample. A value is filled when it lies in a pause longer than 1.5 periods. The call warns when more than `warn_bridged_fraction_above` of the values of a kept window are filled. For a quantity over time the line and the warning are about the kept rows. The rows of a quantity over time are read at their times inside a stretch. A row in a hole is missing. A signal with an interpolation always takes the grid in time, also when its windows start on its samples. A name that is no kind of the library stops the call where the settings of the signal are resolved, and so does `'sinc'` with a `gap_factor` of 2 or more.

### Silent spike windows

`drop_empty_windows=True` is the one default that changes the data. It drops spike windows that contain no spikes, so the MI is estimated in bits per active window over the windows in which the population fired. It is the default because, in spike times, silence looks the same as a stretch without recording. A row is kept only where every spike signal of the call fired, in every term. A pair of channels keeps the windows in which its own spike trains fired ([`pairwise`](#pairwise)). `nmi.Spikes(spike_times, drop_empty_windows=False)` keeps silent windows and estimates the MI in bits per window. Whether the population is active can itself carry information, so neither quantity is a rescaled version of the other ([THEORY.md](THEORY.md#silent-windows)).

Keeping silent windows is safe only when the whole extent was observed, because in spike times a stretch without spikes looks the same as a stretch without recording. This is the case when unobserved stretches were cut out beforehand. It is also the case when the pairing includes a continuous signal with its own clock, because the call drops every window that reaches into a hole of that signal.

Dropping silent windows also breaks the time axis, because consecutive windows can then lie more than one step apart. For that reason, the quantities over time keep every window. Setting `drop_empty_windows=True` for them warns that it has no effect. These quantities read a spike signal one bin at a time, so their series has one row per bin.

A sweep over the window size on spike data changes the quantity being estimated, because wider windows are more likely to contain a spike. On a sparsely firing population, retention rises from a small fraction of the windows at short windows to all of them at long ones. `drop_empty_windows=False` keeps every window across the sweep.

### `lag`

```python
result = nmi.mi(x, y, lag=range(-20, 21), n_workers=8)
df = result.dataframe
peak = df.loc[df['estimate_mean'].idxmax(), 'lag']
result.plot()
```

`lag` is an argument of `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy`. A number estimates the quantity at that lag. A list estimates it at every lag of the list. A list of lags is a key of the grid, so `lag=range(-20, 21)` and `sweep_grid={'lag': range(-20, 21)}` ask for the same estimates. Each lag is a configuration of the result. A lag pairs the window of X at the time t with the window of every other signal at the time t + lag, so a positive lag compares X with the future of Y. The lag of a call with a window is a time in the unit of the window of each signal ([units of time](#units-of-time)). It is in seconds for spike times and for a signal with a `sample_rate`, in the unit of the time stamps for a signal with `timestamps` and in samples for a signal with neither. Each signal is read on its own clock. A signal that is read by its samples starts each window on the sample that a start at the time t + lag reads. This is the nearest sample, or the earlier one at a tie. A lag of 2.5 samples therefore reads 2 samples. A warning says so. Spike times, labels that are read at their time stamps and a signal with an interpolation read the lag as it is. `repeats` records the lag that each signal read in `row_lags`. For a signal that is read by its samples, this is the time of the samples by which the lag moves every window. When the lag moves the windows by different numbers of samples, or when the labels of a signal are slower than the window, it is the lag of the call. A call without a window reads its rows as given, so its lag counts rows. A quantity over time counts its lag in steps of its grid. Both refuse a lag that is no whole number. A lag keeps the windows of lag 0 and leaves out the windows that it pushes off the recording of a signal. The rows of a quantity over time follow the same rule. `repeats` gives the number of windows at each lag in `n_windows_built`. Longer lags leave fewer windows. A lag that leaves no window stops the call before any work. `equalize_rows=True`, an argument of every function, cuts every point of a grid that changes the number of rows to the rows of the point with the fewest, so that all lags use the same amount of data. A point keeps its first rows. With `both_directions=True` the two directions of a transfer entropy can have different numbers of rows, so the direction with the fewest counts. A call with a single lag cuts its two directions in the same way. The same argument applies to a grid over a window, such as `sweep_grid={'window_size': [...]}`.

### `pairwise`

```python
result = nmi.mi(x, pairwise=True, n_workers=8)          # every pair of X's channels
result = nmi.mi(x, y, pairwise=True, n_workers=8)       # X's channels against Y's
matrix = result.get('estimate_matrix')
result.plot()                                            # the matrix as a heatmap
```

`pairwise` is an argument of `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy`. `pairwise=True` estimates the quantity for each pair of channels. `dataframe` has one row per pair with the values averaged over repeats. `estimate_matrix` arranges these values as a matrix. With two signals, the pairs are those of a channel of X with a channel of Y. The two signals can be of different kinds, such as samples and spike times. Without a second signal, the pairs are the pairs of the channels of X. Each pair is then estimated once and written to both halves of a matrix with a zero diagonal, so adding the matrix to its transpose would double every entry. A list of pairs, as in `pairwise=[(0, 1), (2, 5)]`, estimates only the listed pairs. The other entries stay 0. The heatmap leaves every entry without an estimate empty, such as the pairs that a list leaves out, the diagonal of the pairs of one signal and the half that a transfer entropy in one direction does not estimate. `result.summary()` leaves the same entries out of the range that it prints. An estimate of 0 is an estimate, so the heatmap writes it and the range includes it. The `channel_names` of a record label the heatmap, as in `nmi.Continuous(x, channel_names=[...])`.

All pairs of a call share one grid, so the windows of every pair start at the same times. By default a call drops the windows of spike trains without a spike ([Silent spike windows](#silent-spike-windows)). Each neuron is silent in windows of its own, so `mi` and `conditional_mi` apply this rule to each pair on its own:

```python
result = nmi.mi(nmi.Spikes(spikes, bin_size=0.1), pairwise=True, window_size=0.5)
result.repeats[['channel_x', 'channel_y', 'n_windows_built', 'n_windows_retained']]
```

A pair keeps the windows in which each of its spike trains has a spike. The other neurons of the recording do not change this choice. A spike signal `given` needs a spike in the window as well. Two pairs can therefore keep different windows. `n_windows_retained` gives the number of the windows of each pair. One message of the call gives the numbers of the pair with the fewest windows. Two neurons that never fire in the same window have no estimate. The call stops before any work in that case. Its error names a list of pairs that have windows. With `nmi.Spikes(spikes, drop_empty_windows=False)` every pair reads every window. With `equalize_rows=True` every pair keeps its first windows, as many as the pair with the fewest has.

In everything else a pair is the call on its two channels. Its spike slots and its categories are fitted to these two channels, so another channel of the recording does not change them. `nmi.Spikes(drop_bursty_neurons=True)` compares all neurons of the recording. A neuron that it leaves out is in no pair. The other neurons keep their number. The entries of the neuron in the matrix stay 0.

Transfer entropy changes when the two channels change places. `transfer_entropy(x, history_window=5, pairwise=True)` takes one recording by position and estimates the transfer from channel `i` to channel `j` for every pair with `i < j`. The other half of the matrix stays 0 unless `both_directions=True` also estimates the transfer from channel `j` to channel `i`. The columns of the pair are `channel_source` and `channel_target`. A list of pairs gives the direction of each pair, from its first channel to its second.

With a list of lags, each lag is a configuration with a matrix of its own in `result.details[config_id]['estimate_matrix']`. A lag pairs the first channel of each pair at the time t with the second at the time t + lag, as it pairs X with Y. For the pairs of one recording, a lag makes the two orders of a pair differ. `mi` and `conditional_mi` then estimate each order of each pair and fill both halves of the matrix. The lag 0 of a list moves nothing. At that lag each pair is estimated once and written to both halves, as in a call without a lag. `transfer_entropy(x, pairwise=True, both_directions=True, lag=...)` estimates the reverse direction of a pair with the same lag between its two channels, so the entry `[1, 0]` reads channel 1 at the time t + lag. A call with `pairwise=[(1, 0)]` reads channel 1 at the time t, so its entry `[1, 0]` has another value.

### `stride`

By default, the quantities over time cut a row at every time step, so neighbouring rows overlap in all but one step. `stride=n` cuts one row every `n` steps:

```python
r = nmi.active_information_storage(x, history_window=5, stride=4)
```

Neighbouring rows that nearly duplicate each other can inflate the estimate under a random split when the encoder treats them as copies (a recurrent encoder, or a CNN that averages over positions). They also overstate the $\log K$ ceiling, because $K$ counts rows without regard to how many of them are near copies. `stride` counts whole steps and refuses a fraction. It is separate from `step_size`, because the fractional meaning of `step_size` refers to a single window length that these quantities do not have.

### Window shifting

By default, `Training(use_random_window_offset=True)` moves the windows of the training rows at every epoch, so that the network sees many sets of window boundaries. The rows stay the same rows. At each epoch the library draws one offset within one step and starts the windows of every signal that much later. X, Y and W therefore move together. Every term of a difference also moves its rows by the same offset at the same epoch. The offset is a whole number of the periods of every signal that the call reads by its samples: a continuous signal without an interpolation, a categorical signal on a clock and a plain array that a window cuts. Each such signal then starts its windows a whole number of its own samples later, so every moved row keeps the pairing of its unmoved form. The offsets are the whole multiples inside one step of the shortest time that is a whole number of every period. They are counted as the samples of a window are counted, so time stamps that jitter give the offsets of a regular clock. Spike times and a signal read with an interpolation follow any time, so a call without a signal read by its samples draws any time inside one step. Where no time inside one step but 0 is a whole number of every period, the rows do not move, because every other offset would move one signal against another. A signal that has one sample for each step beside a faster signal is such a case. Rows cut by sample number that start one sample apart never move either, because a shift would only relabel them. The log says which offsets a call draws, or that its rows do not move. A call that sets `use_random_window_offset=True` by name warns when its rows cannot move. The grid leaves one step at its end for the shift when the rows move. Evaluation always uses the unshifted rows, so the reported values do not depend on the last shift drawn.

The offset assumes that a window may start anywhere in the recording. Windows that are aligned to trials lose that alignment when they move. Give trials as rows that are built before the call, or with time stamps that have the gaps between the trials and a window that is a whole trial. A window that would leave its trial then keeps its place. Trials without gaps between them and windows that are shorter than a trial need `Training(use_random_window_offset=False)`.

| call | rows that the library cuts | rows passed in built already |
|---|---|---|
| `mi`, `conditional_mi`, `interaction_information`, `dimensionality` and `coding_precision` | shifted | not shifted |
| `transfer_entropy`, the other quantities over time, `custom_quantity` | shifted at `stride` above 1 | shifted at `stride` above 1 |

On a grid in time (a spike signal, an irregular clock, clocks that start at different times or sample rates whose steps differ in time), a moved window can fail the rule of its signal. Examples are a spike window that falls silent under `drop_empty_windows` and a continuous window that moves into a hole or out of the recording. The row then keeps its unmoved windows in every signal for that epoch, so training never sees a row that the estimate leaves out.

Transfer entropy and the other quantities over time keep every step as a row at the default `stride=1`. At a larger `stride`, they are built at every step. Each epoch keeps one row in every `stride` from a newly drawn phase. This is the counterpart of a window shift for offsets. A row of the quantity whose moved version reads a missing row of the grid keeps its unmoved version for that epoch, as a moved window on a grid in time does. A row that moves reaches further by the distance of its move. The leak check of the split counts with the largest move. If you set `use_random_window_offset=True` explicitly where it cannot apply, the library warns. A windowed generator whose MI is known for its own windows needs shifting switched off ([Generators](#generators-with-a-known-answer)).

### Preprocessing the signals

Nothing changes the data unless you ask for it. `Preprocessing` transforms each continuous signal before rows are built from it. It fits each transform on X, Y and W separately. `result.settings['preprocessing']` records what it applied:

```python
from neural_mi import Preprocessing
from neural_mi.transforms import PCA

nmi.mi(x, y, preprocessing=Preprocessing(channel_transform='std'))
nmi.mi_rate(x, y, history_window=10, half_window_x=5, preprocessing=Preprocessing(time_transform='ar', channel_transform='std'))
nmi.mi(x, y, preprocessing=Preprocessing(channel_transform=PCA(n_components=8)))
```

The channel transforms (`'std'`, `'zca'`, `'pca'`, `'copula'`) are invertible, so every quantity keeps its value. They also remove the dependence of the estimate on units. As an example of this dependence, a pair gives an estimate close to its true value at unit scale but close to 0 at a thousand times that scale or a thousandth of it. `PCA(n_components=k)` with `k` below the channel count is the exception. It keeps only the directions of largest variance and warns, because the information need not lie in them.

`time_transform='ar'` filters each channel with its own autoregressive fit and keeps the length of the series. AIC chooses the order of each fit. The filter leaves the rate quantities unchanged in the limit of long windows and shrinks their conditioning term ([THEORY.md](THEORY.md#getting-a-rate)). On smooth, finely sampled signals, that term is several nats and the rate is only a small residual of it. The networks estimate such a residual poorly. In one test with a shared oscillation under larger private ones, `mi_rate` came close to the exact rate after whitening but gave 0 or failed without it. Every other quantity changes under the filter, so a call for any of them warns.

Spike times and categorical signals take neither transform, because their records set their rows. In a call that trains a network, the encoders then scale what they receive ([The scale of the rows](#the-scale-of-the-rows)). Arrays passed in as rows take only the channel transform. To write a transform of your own, subclass `nmi.transforms.Transform`. The subclass declares its `domain` (`'channel'` or `'time'`), learns from a signal in `fit` and applies itself in `transform`, both on `(n, n_channels)` arrays. `transform` returns one row for each row that it receives, because the rows align the signals of a call. The number of columns can change. A call stops when the array has another number of rows. The library warns that it cannot check whether your transform keeps the information.

A call refuses a signal that holds a value that is NaN or infinite before any work. A masked value of a masked numpy array (`np.ma`) counts as such a value, because the mask marks it as missing. The message gives the argument, the count of such values and their channels. `x.filled(0)` puts a number of your choice in the place of each masked value. `x[~np.ma.getmaskarray(x).any(axis=1)]` keeps the samples without one, and the other signals then need the same selection. Every call also checks its signals after any preprocessing and before rows are built. This check changes nothing. It stops the call when a transform made a value that is NaN or infinite. It warns about constant channels. It also warns about a property of a channel, such as its scale or heavy tails, where the property changes the estimate of the estimator of the call ([MESSAGES.md](MESSAGES.md#preprocessing-and-the-data-check)). Its report is logged at the info level (`verbose=True`). The report gives the channel scales of each signal and, for a rate quantity, how much of the variance of each channel its own past predicts, together with the option that would help.

### `create_dataset`

`neural_mi.data.create_dataset` builds the rows of a call without training anything. It takes the signals and the window as an estimate takes them and builds the row plan that the estimate trains on, so it returns the windows that the estimate reads. Use it to check the width of a window, the number of windows and the share of them that a call keeps. It raises a named error when a record of a signal and the shape of its data do not match. Given a mapping from a name to a signal, it builds any number of named signals on one grid:

```python
from neural_mi.data import create_dataset

built = create_dataset({'spikes': nmi.Spikes(spikes, bin_size=0.1),
                        'position': nmi.Continuous(pos, timestamps=pos_t),
                        'direction': nmi.Categorical(direction, timestamps=pos_t)}, window_size=1.0)
built.signal('direction').data                 # (n_windows, 1, width)
built.n_windows_retained, built.retained_window_fraction
```

`create_dataset(x, y, window_size=...)` builds two signals named `x` and `y`. The result gives the windows of every signal as `signal(name).data` and those of the first two signals as `x_data` and `y_data`. `window_times` holds the start of each window. The rows are those of a call with the default of every group. Such a call moves its windows (`use_random_window_offset=True`), so its plan keeps one step at the end of the recording for the offsets. A call with other settings of its rows can read other windows, such as one window more under `Training(use_random_window_offset=False)`. `built.plan.build()` gives the dataset that the `Trainer` trains on, from the two signals named `x` and `y`.

### Generators with a known answer

`nmi.generators` makes synthetic data with an exactly known MI or lag, so that you can check an analysis before you trust it on a recording. Every generator of a pair returns `x, y, exact`. `x` and `y` are numpy arrays, or lists of arrays of spike times for `generate_spike_pair`. `exact` is the known answer in bits. The docstring of each generator says which quantity it is. The `seed` of a generator is 0 by default, so a repeated call returns the same data. `seed=None` draws new data at each call.

```python
from neural_mi import generators

x, y, exact = generators.generate_correlated_gaussians(n_samples=5000, n_channels=4, mi=1.5)     # mi in bits
x, y, exact = generators.generate_nonlinear_from_latent(n_samples=5000, latent_dim=2,
                                                        n_channels=8, mi=1.0)
x, y, exact = generators.generate_categorical_pair(n_samples=5000, n_categories=3,
                                                   agreement=0.9)
x, y, exact = generators.generate_xor_pair(n_samples=5000, noise=0.05)
x, y, exact = generators.generate_lagged_pair(n_samples=5000, lag=30)
x, y, exact = generators.generate_spike_pair(n_windows=4000, window_size=1.0,
                                             coding='timing')
x, y, exact = generators.generate_windowed_oscillatory(n_windows=4000)
x, y, exact = generators.generate_windowed_multichannel(n_windows=4000, n_channels=8)
rho = generators.mi_to_rho(n_channels=4, mi=1.5)
```

The information in `generate_xor_pair` is purely synergistic. Each input alone carries no information about Y, but the two together determine it. `exact` approaches 1 bit as `noise` goes to zero. `generate_lagged_pair` puts the dependence at a known lag, so `mi(x, y, lag=[...])` should peak at `lag` and approach `exact` there. `generate_spike_pair` puts the information in the spike count under `coding='count'` and in the position of a burst under `coding='timing'`. Under timing coding, the count is drawn independently.

The `exact` of a generator that builds windows is the MI between these windows. `generate_spike_pair` returns spike times, so the analysis has to cut them with the same `window_size` and without shifting:

```python
x, y, exact = generators.generate_spike_pair(coding='timing', window_size=1.0)
nmi.mi(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0, training=Training(use_random_window_offset=False))
```

With shifting on, a window spans two independent draws and can carry more information than `exact`. An estimate above `exact` therefore points to a problem in the setup. A window can have no spike with `count_range=(0, high)` or with a count of 0 in `counts`. `exact` counts such a window, so pass `nmi.Spikes(x, drop_empty_windows=False)` for both signals then. `generate_windowed_oscillatory` and `generate_windowed_multichannel` return the windows as rows that are built already, so the call takes no `window_size`, as in `nmi.mi(x, y)`.

`LatentGaussian` gives the exact value of $I(A;B \mid C)$ for any choice of processes and time offsets, so every quantity over time has a number to check against:

```python
from neural_mi.generators import LatentGaussian

oracle = LatentGaussian.shared(n_channels={'x': 8, 'y': 8, 'w': 8}, latent_dim=2, phi=0.9)
data = oracle.sample(n_samples=20000, seed=0)                # {'x': (20000, 8), 'y': ..., 'w': ...}

past = lambda v, k=25: [(v, s) for s in range(-k, 0)]
oracle.exact(past('x'), [('x', 0)])                              # active information storage
oracle.exact(past('x'), [('y', 0)], past('y'))                   # transfer entropy, X to Y
oracle.exact([('x', 0)], [('y', 0)], past('x') + past('y'))      # instantaneous exchange
oracle.block_mi(30)                                              # grows without bound in w
oracle.mi_rate()                                                 # bits per step
oracle.affine_fit(30, 60)                                        # slope and intercept of I_w
oracle.storage_transfer('y', 'x')                                # storage of Y, transfer X to Y, infinite past
```

`LatentGaussian.shared` builds processes that share one AR(1) latent with correlation time $\tau = -1/\log|\phi|$. The shared latent violates Massey's no-feedback condition, so the directed quantities converge below the symmetric MI rate. Only a two-sided window over X recovers that rate ([THEORY.md](THEORY.md#temporal-information-quantities)). `oracle.sample(..., return_latents=True)` also returns the latent. `oracle.snr(name)` gives the ratio of latent to noise variance for each channel. The projections are random, so the channels of one process can differ in SNR by two orders of magnitude. Choose a channel to display by its SNR. `generate_shared_latent_gaussian(n_samples, ...)` returns the data and the oracle together.

The general model takes the latent dynamics, a readout matrix per process and the noise: `LatentGaussian(Phi, proj, noise, Q)`, with $Z_t = \Phi Z_{t-1} + \eta_t$, $\eta_t \sim N(0, Q)$ and $V_t = M_V Z_t + \epsilon_V$. A $\Phi$ that couples components lets one group of latents drive another, so transfer has a direction. A latent that only one process reads gives that process a memory of its own. To ask about single channels, a spec can name channel indices into the stacked processes instead of a process name. A call reads each channel at most once at each offset, because the information between a channel and itself is infinite. `mi_rate`, `block_mi` and `affine_fit` therefore need two groups `a` and `b` without a common channel. By default `a` is the first process and `b` the second.

```python
import numpy as np

Phi = np.array([[0.9, 0.0],                          # X's latent, with memory
                [0.5, 0.6]])                         # Y's latent, driven by X's at lag 1
proj = {'x': np.c_[np.ones((4, 1)), np.zeros((4, 1))],
        'y': np.c_[np.zeros((4, 1)), np.ones((4, 1))]}
directed = LatentGaussian(Phi, proj, noise=1.0)
directed.storage_transfer('y', 'x', k=10)            # from 10 bins of history
directed.exact([(0, -1)], [(4, 0)])                  # one channel of X to one of Y
```

---

## Steps, repeats and grids

Two steps run around an estimate. `rigorous` corrects the bias that comes from the size of the data. `permutation` tests the estimate against a null distribution. Repeats and grids run an estimate several times, with the same settings (`n_repeats`) or over a grid of settings (`sweep_grid`). `n_workers` runs these estimates in parallel.

### `rigorous`

```python
from neural_mi import Rigorous

result = nmi.mi(x, y, rigorous=Rigorous(n_chunks=range(1, 11), confidence_level=0.95), n_workers=4)
print(f"{result.estimate:.3f} ± {result.get('estimate_prediction_error'):.3f} bits,"
      f" reliable: {result.get('is_reliable')}")
result.plot()          # the ladder, the fit and the extrapolated point
```

`rigorous=True` takes the defaults of the fit, and `rigorous=Rigorous(...)` sets them. Every analysis that accepts the correction takes it in this one form ([What each analysis accepts](#what-each-analysis-accepts)).

For each $\gamma$ in `n_chunks`, the library cuts the data into $\gamma$ chunks and trains one network per chunk. The estimate on one chunk is a rung of the ladder. The library then fits the MI against $\gamma$ and extrapolates the fit to the limit of infinite data at $\gamma = 0$ ([THEORY.md](THEORY.md#correcting-it)). One call trains $\sum \gamma$ networks (55 for the default range).

A chunk has fewer rows than the call, so its estimate can have too few rows where the estimate on every row has enough. KSG, for example, needs `n_neighbors` neighbours for each row. The fit leaves out such a chunk with a warning and goes on with the other chunks. The call stops when the estimate on every row has too few rows, as it does without the correction.

Each row of `repeats` describes the fit of one repeat:

| column | meaning |
|---|---|
| `estimate` | the extrapolated value |
| `estimate_prediction_error`, `estimate_error` | the half-widths of the fit's prediction interval and of its confidence interval. The summary and the figures show the first one. The second one says how well the line is determined and is smaller than the spread of the estimate over new recordings ([THEORY.md](THEORY.md#correcting-it)) |
| `slope` | the slope of the fit |
| `is_reliable` | whether the fit can be reported (see below) |
| `has_enough_fit_points`, `is_linear`, `has_high_leverage`, `n_chunks_near_ceiling` | the checks behind `is_reliable` |
| `has_large_residual`, `r_squared`, `max_residual` | diagnostics reported alongside `is_reliable` |
| `n_zero_chunks`, `n_unresolved_chunks` | the rungs that produced nothing and the rungs whose held-out curves did not resolve, both left out of the fit |

`details[config_id]` has three more values of each repeat for each number of chunks that has a value in the fit. `per_n_chunks_train_mi_spread` is the standard deviation of the training values over the chunks. It is 0 where one chunk is left. `per_n_chunks_train_mi_ceiling` is their mean ceiling. `per_n_chunks_train_ceiling_fraction` is the mean of `train_ceiling_fraction`. The last two are empty for an estimator that trains no network. For example, `result.details[0]['per_n_chunks_train_mi_spread'][0][2]` is the spread at two chunks in the repeat 0 of the first configuration.

`repeats` also gives the curvature statistics on which the linear region was chosen. They come from a quadratic fit of the MI against $\gamma$: its linear coefficient `curvature_slope`, its quadratic coefficient `curvature_coefficient`, the standard error `curvature_se` of the quadratic coefficient and the test statistic `curvature_t`. The first three are in the units of the result, as `slope` is. `curvature_t` is the absolute value of the quadratic coefficient divided by its standard error, so it has no unit. When the fit extrapolates below zero, `estimate` is 0 and `estimate_raw` keeps the fitted value. `details[config_id]['trainings']` keeps every network of the ladder. Its column `left_out` marks the rungs that the fit leaves out because they produced nothing or did not resolve. Its column `training_error` gives the reason for a rung whose chunk has too few rows or whose network failed to train.

`is_reliable` is `False` in four cases:

- the fit used fewer than `min_fit_points` values of $\gamma$
- no linear region was found
- leaving out $\gamma = 1$ shifts the intercept by more than `warn_leverage_above`
- a value of $\gamma$ in the fit lies at the ceiling of its estimator (for a quantity of several terms, its joint term does)

The rungs that are left out are removed before these checks, so a ladder whose deep chunks are too small for their networks ends up with too few values of $\gamma$ instead of a fit through noise. Do not report an unreliable fit, even with a caveat. A reliable fit means that the part of the bias that shrinks with more data has been removed and that the fit is well determined. A bias that is the same at every chunk size passes through the extrapolation unchanged ([THEORY.md](THEORY.md#correcting-it)).

At $\gamma = k$ each chunk has about $N/k$ samples. The run warns when the held-out part of a chunk can no longer fill one evaluation batch, because the rungs beyond that point are noise that a straight line can still pass through. `Rigorous(warn_chunk_rows_below=...)` moves the point at which the run warns.

With repeats, `estimate_mean` and `estimate_std` are the mean and the spread of the extrapolated values of the repeats. `dataframe['n_reliable_repeats']` counts the reliable fits. `dataframe['estimate_prediction_error']` and `dataframe['estimate_error']` are filled only for a single repeat, because the intervals of repeats that share data cannot be combined. A transfer entropy in both directions has `dataframe['estimate_reverse_prediction_error']`, `dataframe['estimate_reverse_error']` and `dataframe['n_reliable_repeats_reverse']` for the fits of the reverse direction, by the same rules. Rows in time order (the windows that the window of a call cut, the rows that a quantity over time builds and the histories of transfer entropy) are cut into the same contiguous chunks for every repeat and every quantity. Other rows are reordered at random for each repeat, since the library cannot know whether an array that you pass in already built is in time order. `Rigorous(chunk_method='blocked')` tells it that the array is. `repeats['chunk_method']` records which chunking was used, `'blocked'` or `'random'`.

### Bias correction for the difference quantities

`rigorous=True` on a difference quantity extrapolates the quantity itself. At every chunk the terms are trained on the same samples, so part of their shared noise cancels when they are combined. The library then fits the combined values against $\gamma$.

```python
result = nmi.conditional_mi(x, y, given=w, rigorous=Rigorous(n_chunks=range(1, 11)), n_workers=8)
result.get('is_reliable'), result.get('estimate_prediction_error')
```

You set the fit with `rigorous=Rigorous(...)`, as for plain MI. `repeats` has the same fit columns as for plain MI. `details[config_id]['trainings']` has one row per chunk with the combined value.

### Permutation tests

`permutation=True` tests every row of the result against a null distribution. Each null trial reruns the call with the source X shifted in time while Y and W stay in place. Shifting X breaks its link with Y. Y, W, the link between them and the history of Y in transfer entropy stay as recorded. X keeps its own temporal structure except at the seams where it wraps around or where blocks meet.

```python
result = nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=200), n_workers=8, seed=0)
result.get('p_value')
result.get('null_distribution')
```

The default `Permutation(shuffle_method='circular')` shifts X by one random offset with wrap-around. The offset is at least 10% of the length of the recording away from zero, so that no trial leaves X nearly aligned. `Permutation(shuffle_method='block')` cuts X into blocks as long as the span of one row and reorders them, so rows that share samples move together. Both work on windowed rows, raw series and spike times. A spike population moves as a whole and keeps the structure among its neurons.

The null has one set of trials per row of `dataframe`. A lag scan gets a null at every lag, and a pairwise matrix gets one for every pair. A trial moves X and tests the direction from X to Y. `transfer_entropy(both_directions=True)` therefore gives the reverse direction no `p_value`, and the call warns. `details[config_id]['null_distribution']` contains the trial values: a list for a configuration without an axis and a dict keyed by the axis value otherwise. For a quantity that cannot be negative, the trials are reported like the result, with no value below zero ([THEORY.md](THEORY.md#the-reported-number)). `null_distribution_raw` keeps the same trials as measured. With `rigorous`, a trial without any value of $\gamma$ left in its fit counts as 0 in both. `dataframe['p_value']` is $(1 + \#\{\text{null} \geq \text{observed}\}) / (1 + n)$. It asks whether the value is higher than chance. Interaction information can be negative, and a clear redundancy then has a `p_value` near 1. Compare such a value with the lowest trials of `null_distribution`.

The pairs of the channels of one recording have no second signal. The first channel of each pair takes the place of X and the second the place of Y. A trial moves the first channel of each pair and leaves the second channel and the signal of `given` in place.

```python
result = nmi.mi(x, pairwise=True, permutation=nmi.Permutation(n_permutations=200), n_workers=8, seed=0)
result.dataframe[['channel_x', 'channel_y', 'estimate_mean', 'p_value']]
```

The estimates, the trials and the p-values are those of the call that takes the recording as both signals with the same list of pairs. For three channels this is `nmi.mi(x, x, pairwise=[(0, 1), (0, 2), (1, 2)])` with the same settings. Without a lag `pairwise=True` lists each pair once with the smaller channel first. A list of pairs gives the channel that a trial moves, so `pairwise=[(1, 0)]` moves channel 1. At every `lag` of a call a trial moves the first channel of each pair.

The smallest p-value that $n$ trials can give is $1/(n+1)$, so a test with fewer than `Permutation(warn_permutations_below=...)` trials warns, 20 by default. Every trial reruns the whole call with every configuration of the grid, so the test costs $n$ times as much as the call.

`coding_precision` and `dimensionality` refuse a permutation test before doing any work, because their result is a curve rather than a single value that a null could be compared with.

### Repeats and configurations

`n_repeats` repeats every configuration on the same data:

```python
result = nmi.mi(x, y, n_repeats=5, sweep_grid={'hidden_dim': [64, 256]}, n_workers=8, seed=0)
```

Each repeat retrains its networks from a different initialisation and draws a different window shift at every epoch. `estimate_std` measures how much the analysis varies over these repeats. It says nothing about how the estimate would change on a new recording.

A configuration grid runs every combination of its keys. The keys can be settings of any group of settings, the window of the call (`window_size`, `step_size`) or settings of a record of a signal, such as `bin_size`. The library windows the data separately for every value of such a key. It refuses a setting of a record that no signal of the call has. Values given as lists come back as tuples in `repeats` and `dataframe`. A `None` comes back as `None`.

### `sweep_grid`

```python
result = nmi.mi(x, y, n_repeats=3, sweep_grid={'embedding_dim': [16, 32, 64]}, n_workers=4)
result.dataframe[['embedding_dim', 'estimate_mean', 'estimate_std', 'n_repeats']]
result.plot()          # MI against embedding_dim, shaded by the spread over repeats
```

Every analysis takes a grid. A grid accepts three kinds of key. The first is a setting of a group: a setting of `Model`, `Training`, `Evaluation`, `Split`, `Estimator` or `Output`. A grid takes no transform of `Preprocessing`, no setting of the data check and no `units`. The settings of the data check include `Evaluation(warn_rows_below=...)` and `Evaluation(warn_retained_window_fraction_below=...)`. The second is a setting that changes the rows: the window of the call, such as `window_size`, a setting of a record of a signal, such as `bin_size`, or `lag`. The third is a parameter of the quantity. A function of a quantity over time sweeps it when it is given a list, as in `transfer_entropy(source=x, target=y, history_window=[2, 4])`. In a grid the name of the estimator is the key `estimator`. Each option of an estimator is a key of its own, as in `sweep_grid={'n_neighbors': [3, 8]}`.

The grid refuses four kinds of key, because each would run the same call under different labels:

- a key that no setting reads
- an argument of the function, such as `history_window` of `transfer_entropy()` or `n_restarts` of `dimensionality()`
- a key that the analysis sets itself, such as `embedding_dim` in `dimensionality()`
- a setting that nothing in the call reads, such as `embedding_dim` under the concat critic or `gap_factor` for signals without time stamps

A fixed setting that nothing reads is ignored with a warning instead. Each configuration of a grid computes what a separate call with its settings computes. A value that a list or a key of the grid holds twice runs twice, as two configurations with a `config_id` each, and the call warns. Repeats come from `n_repeats` alone. The window, the settings of a record, `use_input_scaling` and `use_random_window_offset` change how the call prepares its data, so a grid over one of them prepares the data once for each of its values. Before you commit to a rigorous run, sweep the capacity of the network (`embedding_dim`, `hidden_dim`, `n_layers`) and `max_epochs` to find a configuration whose estimate no longer changes.

### Sweeps, repeats and rigour

A window of a quantity (`history_window`, `future_window`, `half_window_x`) and the window of a call (`window_size`) take a scalar or an iterable. With an iterable, the call runs every value in parallel across `n_workers` and returns one `Results` with one configuration per value. `sweep_grid` adds repeats and further settings at every value.

```python
r = nmi.transfer_entropy(source=x, target=y, history_window=[2, 4, 8, 16], n_repeats=3,
                         n_workers=8)
r.dataframe[['history_window', 'estimate_mean', 'estimate_std']]
```

`rigorous=True` (or a `Rigorous(...)` with fit settings) extrapolates every repeat of every quantity. `transfer_entropy` and `conditional_transfer_entropy` also take `both_directions=True` and `future_window`, the number of Y's next rows that form its future.

For a quantity built as a difference, `estimate_std` over repeats tells you whether the difference is resolved at all. A value smaller than its spread has no reliable size or sign.

### Choosing between configurations

A single estimate is the best that its configuration can do, but another configuration may do better. For real work, sweep the configurations, take the best by held-out value and keep it for later analyses.

A configuration grid returns one estimate per configuration. Each is the training value at the epoch that the library picks from its held-out curve. Compare configurations by their held-out values (`test_mi` in `repeats`) rather than by the reported ones. With `'infonce'`, `'tuba'` and `'nwj'`, the held-out value is on average a lower bound on the information. The training value is not, because a network that overfits can push it above the true value. A value of SMILE can lie above the information at large MI, also on held-out rows ([THEORY.md](THEORY.md#smile)). A held-out value of SMILE that is higher than one of another estimator is therefore no sign of a better network. A run warns when the held-out value of its network falls short of the estimate by more than `Evaluation(warn_held_out_shortfall_above=...)` of it and by more than noise ([MESSAGES.md](MESSAGES.md#training)). For a difference quantity, compare the sum of the held-out values of its terms (`details[config_id]['trainings']`, one row per term).

`result.best` makes this comparison for a result of any analysis whose rows record a held-out MI. Its first row is the configuration with the highest held-out MI, averaged over the repeats of the configuration that produced a value (`test_mi_mean` in `dataframe`). The rows after it are the configurations whose held-out MI lies within `Evaluation(band_within_se=...)` standard errors of that value, so the held-out rows cannot tell them apart from the best one. `result.summary()` names them. The column `train_minus_held_out` gives the estimate minus the held-out MI of each row. With `Evaluation(peak_fraction=...)` below 1 the estimate can come from an earlier epoch than the held-out MI, so the difference can be negative. In an analysis with an axis, a row is one configuration and one value of the axis. The columns of the axis say which value it is, such as `channel_x` and `channel_y` for `pairwise`. No theory chooses among the configurations that the held-out rows cannot tell apart. The smallest `train_minus_held_out` and the smallest network are two reasonable ways to choose, and neither has a basis in theory.

The best value is the highest of several values measured on the same held-out rows, so it is optimistic. Report the value of the chosen configuration from a run of its own. Choose its nulls the same way, since the choice is part of the estimate. If configurations that tie on held-out data report different estimates, the held-out data cannot determine the estimate. That spread then belongs in its uncertainty.

### What each analysis accepts

Every function of a quantity runs the analysis `estimate`. It makes the estimate of the quantity. The argument `pairwise` runs the analysis `pairwise`. It makes the estimate for each pair of channels. The functions `dimensionality()` and `coding_precision()` run the analyses of their names. The table says what each analysis accepts. Every analysis also accepts a grid of configurations and custom split indices. A call that asks an analysis for something that it cannot give stops with the reason that the table gives. Without a second signal, `pairwise=True` estimates the pairs of the channels of X, and `dimensionality()` splits the channels of X into two sides. The other functions need the second signal.

| analysis | asked for by | difference quantity | repeats | `rigorous` | permutation test | returned embeddings |
|---|---|---|---|---|---|---|
| estimate | every function of a quantity | yes | yes | yes | yes | yes |
| pairwise | the argument `pairwise` | yes | yes | yes | yes | yes |
| dimensionality | the function `dimensionality()` | refused: it reads the embeddings of one critic | refused: its restarts are its repeats (n_restarts=...) | refused: no ladder is defined for its curve | refused: its curve has no null distribution | yes |
| coding_precision | the function `coding_precision()` | refused: it evaluates one frozen critic | refused: it trains one baseline network for each configuration, and its noise draws (n_noise_draws=...) give the spread of its curve | refused: no ladder is defined for its curve | refused: its curve has no null distribution | refused: it trains one baseline network and reports how its MI degrades, so there is no repeat whose embeddings the result could hold |

A difference quantity and the rigorous correction refuse returned embeddings in every analysis, because no one network describes the result. The rigorous correction refuses custom split indices in every analysis, because its networks train on chunks of the data. Transfer entropy refuses them too, because its networks train on histories built from the data. The argument `rigorous` asks for the correction in every analysis that accepts it and in every function of a quantity. It takes `True` for the defaults of the fit or `Rigorous(...)` to set them. Each lag or pair then has a ladder of its own.

A call with `n_workers` above 1 warns when it trains only one network, because there is nothing to run in parallel.

### Workers and seeds

`n_workers` runs the independent tasks of a call in parallel: repeats, configurations, lags, pairs, chunks of the rigorous ladder, splits, and permutation trials. With `seed` set, each network seeds itself from the seed, its repeat (`repeat_id`) and its role in the estimate (the gamma and chunk of a rung, the split and width of a dimensionality fit). Its place in a grid plays no part. A seeded call therefore makes the same random draws at any `n_workers`. A configuration gives the same number alone or in a grid, in any order, and whether a setting is passed in the call or as a grid value. Every configuration runs a given repeat from the same seeds, so a comparison between settings is paired. Each repeat draws its own seeds, including those of its window shifts. A call without a seed draws one from NumPy's global state and records it in `result.settings['seed']`, so passing that seed back reproduces the call.

Each worker gets an equal share of the CPU threads (`os.cpu_count() // n_workers`, and at least one). Workers that each used every core would compete for the cores. The small networks that are typical here would then train more slowly in parallel than with one thread each. Setting `OMP_NUM_THREADS` before the call keeps your own count.

The last digits of a sum depend on the number of threads that compute it. A training can carry this difference into the estimate, so an estimate can change with `n_workers` even though the random draws are the same. In one test on a machine with 12 cores, four networks on 2000 samples of 5000 channels gave the same four numbers with 1 and with 2 workers. With 4 workers the first network gave 8.292 bits instead of 8.295 bits. With one thread for each process, the second network gave 8.048 bits instead of 8.275 bits. One thread is the share of a worker when there are as many workers as cores. The four networks differ from each other by up to 0.34 bits. With `OMP_NUM_THREADS` set before the call, every process has the same number of threads. The four numbers were then the same with 1, 2 and 4 workers.

The terms of a difference quantity are separate trainings on the same rows. They use one plan of every signal that the quantity reads ([One grid for every signal](#one-grid-for-every-signal)). Every term of a repeat draws its split, its evaluation rows and its shifts from generators that are seeded alike, whether or not a seed is passed to the call. Each task reports which rows it used. The library would refuse a repeat whose terms used different rows.

A script that runs with `n_workers` above 1 needs a `__main__` guard. The workers start by re-importing the module that launched them, so a top-level `nmi.mi(...)` would run again in every worker and the call would never return. A call that a script makes at its top level outside the guard therefore stops before it starts the workers, and the message shows the guard.

```python
if __name__ == '__main__':
    result = nmi.mi(x, y, sweep_grid=grid, n_workers=4)
```

A notebook needs no guard because its kernel is never re-imported. A worker imports a class or a function of yours by its name, such as the class of `Model(custom_encoder=...)`. It finds a name of a module and a name of the top level of a script. It does not find a class or a function that a notebook or another function defines, so a call with `n_workers` above 1 stops and names it. Define it in a `.py` file that the notebook imports, or pass `n_workers=1`.

---

## The groups of settings

The groups of settings choose how an estimate is made. `Estimator` chooses the estimator. `Model` chooses the encoders and the critic. `Training` sets how they train. This part describes the estimators, the encoders, the critics, the scale of the rows, the regularised objectives and the augmentations. [PARAMETERS.md](PARAMETERS.md) lists every setting of every group with its default.

### Estimators

The critic scores every pairing of samples in a batch. The estimator turns the matrix of scores into a bound on the MI ([THEORY.md](THEORY.md#estimating-mutual-information-with-a-critic)). `'ksg'` trains no critic and estimates from nearest neighbours instead. `'gaussian'` trains no critic either and gives the linear answer ([The Gaussian estimator](#the-gaussian-estimator)).

| `Estimator(name)` | bias and variance | ceiling |
|---|---|---|
| `'infonce'` (default) | low variance, biased low near its ceiling | $\log N$ nats, $N$ the number of samples evaluated |
| `'smile'` | lower bias at large MI, higher variance. Its value can lie above the information there ([THEORY.md](THEORY.md#smile)). | none |
| `'tuba'`, `'nwj'` | lower than InfoNCE at large MI, higher variance. On Gaussian data with 3000 samples and an exact MI of 10 bits, TUBA gave 7.2 bits and NWJ 7.1 bits. InfoNCE gave 8.9 bits. | none |
| `'ksg'` | no training; comes out too low at large MI and in many dimensions | $\psi(N) - \psi(k)$ nats for $N$ rows and $k$ neighbours. This is 8.2 bits for 1000 rows and the default `n_neighbors=4`. |
| `'gaussian'` | no training; the information of a linear Gaussian relation, too low for a nonlinear one | set by `ridge_fraction`. At the default of 1e-12 it is 19.4 bits for one channel on each side. |

InfoNCE cannot report more than the logarithm of the number of samples on which it is evaluated. For the held-out set, the library draws `test_eval_rows` rows once and scores them at every epoch, in `n_test_eval_blocks` blocks of at most `max_eval_rows` rows. For the reported training value, it evaluates `train_eval_rows` rows in `n_train_eval_blocks` blocks in the same way. On each side, the rows of one block set the ceiling. `Evaluation(train_eval_rows='full')` evaluates the reported estimate on every training row in this way, with the precision of all the rows and the memory cost of one block. `Evaluation(test_eval_rows='full')` does the same for the held-out curve at every epoch. `repeats` reports the ceiling of each side and how close the estimate came to it (`train_ceiling_fraction`, `test_ceiling_fraction`). `batch_size` sets how many negatives each training step sees and places no cap on the reported value.

A held-out value near its ceiling calls for more held-out rows in each evaluation or for SMILE. A larger `max_eval_rows` gives more rows when the split has more held-out rows than one evaluation scores. Otherwise only more data helps. An estimate near the ceiling of the training values while its held-out value is far below may come from a network that memorised its training rows ([MESSAGES.md](MESSAGES.md#ceiling-and-capacity)).

The output of InfoNCE is bounded by $\log N$. SMILE clips only the scores of the unpaired samples in its normalising term, so its output has no such bound. `Estimator('smile', clip=5.0)` sets the clip. A lower clip lowers the variance but can raise the bias.

`nmi.Estimator('ksg')` is the Kraskov-Stögbauer-Grassberger estimator ([THEORY.md](THEORY.md#estimating-mutual-information-from-neighbours-ksg)). It trains no network and uses every row, so the `Model`, `Training` and `Split` settings have no effect. A call that sets any of them warns. KSG runs in every analysis except `dimensionality()` and `coding_precision()`, because these two analyses use the embeddings of a trained critic. The difference quantities use its conditional form on the same rows. `Estimator('ksg', ...)` takes four options:

- `n_neighbors` (default 4) is the number of neighbours.
- `gaussianize` (default True) maps each column through its ranks to a standard normal first.
- `exclusion_window` (default `'auto'`) is the largest separation in rows at which two rows are never neighbours. `'auto'` uses the autocorrelation time of the rows.
- `warn_tied_fraction_above` (default 0.5) is the share of the rows of a column that may tie with another row before the call warns.

`repeats` reports the value as `train_mi`. Repeats on the same rows return the same value when no two values of a column are equal. Otherwise each repeat orders the equal values with noise of its own, so the values of the repeats can differ. `rigorous=True` gives the spread and corrects the bias. The neighbour search uses k-d trees. In a call that runs in one process, the trees run on every core and answer every search. In a worker of a parallel call, the trees answer up to 20 dimensions on the worker's share of the cores. Beyond 20 dimensions the worker compares every pair of rows. The cost grows roughly with the square of the number of rows. Thousands of rows with a thousand dimensions take seconds on a laptop CPU. `neural_mi.estimators.ksg_mi(x, y)` and `ksg_cmi(x, y, z)` take arrays directly and return nats. They refuse rows with a value that is NaN or infinite, as a call does. They compute in 64 bits, so they also read values beyond the range of the 32 bits of a call, up to 1.8e308.

KSG assumes continuous values. Spike windows are not continuous, because their padded slots and their counts produce ties. KSG breaks the ties of each variable with its own noise, so a variable and an exact copy of it no longer look alike. A conditional estimate given that copy then comes out away from zero where the true value is 0. Use the trained estimators on spike data. KSG warns when most values of a column are tied.

### The Gaussian estimator

`estimator=nmi.Estimator('gaussian')` gives the information of Gaussian variables that have the covariance of the rows. It trains nothing and takes milliseconds, so run it first. It gives the linear answer that a trained estimate can be compared with. A grid over the name of the estimator runs both on the same rows:

```python
result = nmi.mi(x, y, sweep_grid={'estimator': ['infonce', 'gaussian']})
result.dataframe[['estimator', 'estimate_mean']]
```

The estimator reads the same rows as the trained estimators. A row is one vector, so the value depends on the kind of rows:

- Rows of one sample give $-\frac{1}{2}\log(1 - r^2)$ for one channel per side, with $r$ the correlation coefficient. Several channels give the same sum over the canonical correlations.
- A row that is a window is flattened. The value then contains the cross-covariance at every lag inside the window.
- A conditional quantity reads the partial correlations given its conditioning group. Transfer entropy is then half the Granger causality statistic.
- A list of lags gives the cross-correlation function in bits. `pairwise=True` gives the correlation map in bits.

Behind `Preprocessing(channel_transform='copula')` the estimator gives the Gaussian-copula estimate, because the transform maps each channel through its ranks to a normal variable. A call stops when its rows are not more numerous than the dimensions of a row, because their covariance is then singular. It warns when the rows are fewer than `warn_rows_per_dimension_below` times the dimensions, because the value is then biased upward. A window of many samples reaches this limit quickly, since its dimensions are the channels times the samples of the window. Padded spike times warn as well, because their covariance has no meaning. So do labels as X or as Y. Their rows have one column for each label, and the value can be larger than the information of the labels. In 3000 samples of three labels that were equally frequent, two copies of the labels gave 39 bits, where their information is 1.6 bits. An estimator that trains a network gave 1.6 bits. Labels as the condition of a conditional quantity give no warning. The estimator then compares the rows within each label. `ridge_fraction` adds a ridge to the diagonal of the correlation matrix of the rows. The diagonal of this matrix is 1 for each channel that varies, so the ridge is this share of the variance of each channel. The ridge keeps the logarithm finite for channels that are nearly collinear. Differences between the values of a row are hidden when their variance is far below the ridge. This matters for a transfer entropy of slow signals. When such a signal is sampled very often, its neighbouring samples are almost equal. A transfer entropy depends on the small differences between them. The default of 1e-12 keeps these differences. In 20,000 samples of two oscillations of 3 Hz at 1000 samples per second, the transfer entropy was 0.25 bits with this default and with a regression on the same rows. With a ridge of 1e-6 it was 0.007 bits.

A call stores its rows in 32 bits, so it keeps about seven digits of each value. When the mean of a signal is many times its standard deviation, the rounding of its values adds a noise that the ridge does not hide. This noise makes the value too high when many channels are combinations of each other or when a window contains many samples of a slow signal. An example is the MI of two independent signals that were interpolated from 100 to 1000 samples per second, in 1198 windows of 50 samples. It was 0.15 bits with a mean of 0 and 1.2 bits with a mean of 100 standard deviations. `Preprocessing(channel_transform='std')` subtracts the mean in 64 bits before the rows are stored. With it the value was 0.15 bits in both cases. A call with this estimator warns when the mean of a channel is more than 30 times its standard deviation. `Preprocessing(warn_offset_above=...)` moves this line.

`neural_mi.estimators.gaussian_mi(x, y)` and `gaussian_cmi(x, y, z)` take arrays directly and return nats. They refuse rows with a value that is NaN or infinite, as a call does. They compute in 64 bits, so they also read values beyond the range of the 32 bits of a call, up to 1.8e308.

### Encoders

Each side passes through an encoder before the critic scores it. Every encoder outputs an array of shape `(batch, embedding_dim)`.

| `encoder` | input | for |
|---|---|---|
| `'mlp'` (default) | rows of any shape, flattened | a general default |
| `'cnn'` | `(N, C, W)` | local patterns along the window, kept at their positions (`pooling_method='mean'` averages them over the window) |
| `'cnn2d'` | `(N, C, H, W)` | image-like input of any size |
| `'gru'`, `'lstm'` | `(N, C, W)` | sequences, optionally bidirectional |
| `'lru'` | `(N, C, W)` | long sequences (a linear recurrent unit) |
| `'tcn'` | `(N, C, W)` | long windows (dilated convolutions) |
| `'transformer'` | `(N, C, W)` | self-attention over the window with `n_heads` heads |
| `'deepsets'` | `(N, C, W)` | raw spike times, invariant to the order of a window's spikes |
| a network of torchvision, such as `'resnet18'` | `(N, C, H, W)` | images, with a network of `torchvision.models` and an MLP head ([below](#networks-of-torchvision-pretrained-weights-and-frozen-encoders)) |

The encoder classes in the table are importable from `neural_mi.models`. The class `TorchvisionEncoder` builds a network of torchvision. Every encoder for `(N, C, W)` reads rows without a window, `(N, C)`, as windows of one sample. `'gru'` and `'lstm'` then read each row as a single time step. A function over time builds its rows as windows of shape `(N, C, W)`, so it refuses an encoder that reads images. `'gru'`, `'lstm'`, `'lru'`, `'tcn'`, `'transformer'` and `'deepsets'` read an image `(N, C, H, W)` as windows `(N, C, H*W)` with a warning.

`encoder` sets the encoder of both sides. `encoder_y`, `custom_encoder_y`, `hidden_dim_y`, `n_layers_y` and `embedding_dim_y` override it for Y:

```python
model = Model(encoder='deepsets', encoder_y='mlp',
              hidden_dim=128, hidden_dim_y=32, embedding_dim=32)
```

A separable critic scores a pair by the dot product of the two embeddings and needs one `embedding_dim`. Only the hybrid critic accepts a different `embedding_dim_y`. The concat critic builds no encoder, so it ignores every encoder setting with a warning, including the settings for Y and `use_shared_encoder`. `use_shared_encoder=True` uses one encoder for both sides and refuses any asymmetry. The two windows may differ in length for an encoder that reads a window of any length, as `'gru'` does. The CNN does so with `pooling_method='mean'`.

`use_bias=False` builds the encoders without bias terms, so that an all-zero input has an embedding of exactly zero. The norm layers that `Model(norm_layer=...)` adds are then RMS normalisations without learned parameters, because `LayerNorm` and `BatchNorm` subtract the mean and move a zero away from zero. Spectral normalisation is unaffected. The positional encoding of the transformer and the biases inside a network of torchvision add terms that do not depend on the input. `Model(activation='sigmoid')` gives 0.5 at an input of 0. A call with such an encoder or with this activation warns that an input of zeros does not embed to zero.

`Model(activation=...)` sets the nonlinearity of every rectified hidden layer that the library builds. These are the hidden layers of the MLP, CNN, CNN2D, TCN and DeepSets encoders, the feed-forward blocks of the transformer, the MLPs around the encoders and the decoders. The default is a leaky ReLU. A ReLU gives zero output and zero gradient for a negative input, so a unit whose input is negative on every row stops learning. A leaky ReLU keeps a small slope for a negative input, so such a unit can still learn. The other options are `'relu'`, `'gelu'`, `'elu'`, `'silu'`, `'tanh'` and `'sigmoid'`. The GRU and LSTM cells and the LRU block keep their own nonlinearities. A call whose networks have none of these layers is told that the setting has no effect.

An MLP encoder also has a linear path from its input to its embedding (`Model(use_linear_path=True)`). The path is a linear map with spectral normalisation, multiplied by one trainable number that starts at zero. The path therefore starts closed and opens as training finds a use for it. It gives the encoder the linear part of the dependence directly. This helps when the information is spread over many weak directions and the rows are few, because the layers of the network would otherwise fit the training rows before they find every direction. The path is defined only for the flattened input of the MLP, so the other encoders have none. Neither do the MLP heads of the hybrid and concat critics. An MLP without hidden layers is already linear and has no path either. `use_linear_path=False` builds the MLP without it.

### Networks of torchvision, pretrained weights and frozen encoders

`encoder` takes the name of every classification network of torchvision, as in `encoder='resnet18'`. `torchvision.models.list_models(module=torchvision.models)` lists their names. The extra `[vision]` installs torchvision. The library drops the classification head of the network. A global average pool turns the features of the network into one vector for any size of image. A ViT gives one vector itself, its class token. A Swin network pools its features itself. An MLP head with `hidden_dim`, `n_layers` and `embedding_dim` maps the vector to the embedding. The whole network trains by default. Images with another number of channels than the network expects first pass through a trainable 1x1 convolution. Images of another size than the network reads are resized by bilinear interpolation, with a warning. This size is 224 by 224 pixels for every network except `'vit_h_14'` with its default weights. That network reads 518 by 518 pixels.

Two switches say how an encoder starts and which of its parts train. Both are off by default, so every encoder starts from random weights and trains as a whole.

- `use_pretrained_weights=True` loads the default weights of a network of torchvision. In torchvision 0.29 these are ImageNet weights for every network. The call stops before any training for an encoder without weights to load, such as `'mlp'` or a class of your own.
- `freeze_encoder=True` keeps the encoder fixed while a head on top of it trains. Its parameters keep their values. Its BatchNorm layers keep their statistics. The switch works with every encoder and with `custom_encoder`. When a network of torchvision is frozen, its channel adapter and its MLP head still train. Any other frozen encoder gets an MLP head with `hidden_dim` and `n_layers`. That head maps the embedding of the encoder to an embedding of the same size. A frozen encoder with random weights warns, because only its head learns from the data. A frozen class of your own does not warn, because it can load its own weights when it is built.

A Y side with an encoder of its own (`encoder_y` or `custom_encoder_y`) has the switches `use_pretrained_weights_y` and `freeze_encoder_y`. Both are off unless set. A Y side without an encoder of its own is built like the X side, with the switches of X.

```python
model = nmi.Model(encoder='resnet18')                               # trained from scratch
model = nmi.Model(encoder='resnet18', use_pretrained_weights=True)  # ImageNet weights, trained further
model = nmi.Model(encoder='resnet18', use_pretrained_weights=True,
                  freeze_encoder=True)                              # only the head trains
model = nmi.Model(encoder='mlp', use_pretrained_weights=True)       # a call with this group stops: 'mlp' has no weights
model = nmi.Model(custom_encoder=MyNet, freeze_encoder=True)        # a network of the user stays fixed
model = nmi.Model(encoder='resnet18', use_pretrained_weights=True, freeze_encoder=True,
                  encoder_y='mlp')                                  # images on X, another signal on Y
```

In the last call the two switches describe `encoder`, the network of X. The MLP of Y trains from scratch.

### The encoder of a difference

The difference quantities subtract one term from another. The subtracted term takes the conditioning set alone, while the joint term takes it together with the rest of X. Every term of such a difference encodes X with one branch per part of X and one small MLP head on top (`BranchedEncoder`). The joint term has two branches and every other term has one. Each branch is the encoder that `encoder` or `custom_encoder` names. The conditioning set therefore takes the same path, branch and then head, in every term that uses it. The terms learn what they share in the same way, so their errors on it cancel in the difference ([THEORY.md](THEORY.md#the-encoder-of-a-difference)). Each term keeps its own weights, training and epoch. The encoder of X embeds every part of X, so it also embeds the third signal. An image as the third signal is checked against this encoder as an image of `x` is. An encoder that reads images only, such as `cnn2d`, refuses a third signal that is no image.

In the joint term, X is the pair (rest of X, conditioning set), so its two parts may differ in channels, window length and modality. The pair is `(x, given)` for `conditional_mi()`. It is `(w, x)` for `interaction_information()`. Every stage that processes X takes the pair: the decoder reconstructs each part, the augmentations and the corruptions act on each part, a permutation null moves the part of the pair that belongs to X, and the `'concat'` critic joins the flattened parts. KSG estimates the joint term as the MI of the conditioning set with Y plus the conditional MI of the rest given the conditioning set. `use_shared_encoder=True` is refused for these terms, because the encoder of X is branched and the encoder of Y is not.

### Critics

| `critic` | scores a pair by |
|---|---|
| `'separable'` (default) | the dot product of separately computed embeddings |
| `'hybrid'` | a small network on the concatenated embeddings, sized by `hidden_dim_head` and `n_layers_head` |
| `'concat'` | one network on the concatenated raw inputs. It needs a hidden layer. Without one (`n_layers=0` or `hidden_dim=[]`), the score is a number from X plus a number from Y. Such a score cannot tell the samples that occurred together from other pairs, and the call warns. |

The separable critic scores a whole batch with one matrix product. The hybrid and concat critics pass every pairing through a network. Each side passes through the first layer of that network only once. The pairs are then scored in large blocks. On the CPU of a Mac, an epoch with the hybrid critic took two to three times as long as an epoch with the separable critic. An epoch with the concat critic took three to six times as long. On the GPU of the same Mac, an epoch with the hybrid critic took 1.3 times as long as one with the separable critic. The concat critic was about as fast as the separable critic there.

The concat critic has no `embedding_dim` and gives no embedding of either side. With this critic, a request that needs the embeddings (`use_decoder`, `return_embeddings`, `track_embeddings`, `track_embedding_spectrum`) is refused before training. Its results also have no participation ratios. Each critic declares whether it embeds each side (`embeds_each_side`). Every check uses this declaration. `dimensionality()` uses the hybrid critic.

`Model(norm_layer='layer')` helps the hybrid critic train on wide data. It also divides out the overall scale of each sample's hidden activations, so the estimate can come out lower where that scale carries information.

Every score of a critic that the library builds starts at exactly zero (`Model(use_zero_start=True)`). The separable critic starts half of the readout rows of each side at zero: the first half for X and the second half for Y. The two embeddings then start in complementary halves, so their dot product is zero for every pair, while each zeroed row receives a gradient from the live half of the other side. The hybrid and concat critics start the last layer of the network that scores the pair at zero. Without the zero start, the spread of the first scores depends on the dimension of the data and on the size of the network. With `use_variational=True` the training draws around the mean that a network gives. The scores of the separable and concat critics are then zero in evaluation only. The hybrid critic keeps its random start then, because its training with the default settings does not leave a start at zero. A shared encoder has one readout. It could start at zero only as a whole and would then never move, so a shared encoder keeps its start. The readout of a class of your own is the attribute `output_layer` of a subclass of `BaseEncoder`, or the attribute `readout` of another class. The separable critic starts it at zero when it is an `nn.Linear` layer. The two encoders keep their start when one of them has no such readout. A custom critic starts as its recipe builds it.

### Custom encoders and critics

A custom encoder subclasses `BaseEncoder` and declares how its `input_dim` is counted. The default `input_style = 'flattened'` gives `n_channels * window` as one number. `input_style = 'channels'` gives the channel count and suits an encoder that handles the window axis itself:

```python
import torch
import torch.nn as nn
from neural_mi.models import BaseEncoder

class MyEmbedding(BaseEncoder):
    def __init__(self, input_dim, embedding_dim, hidden_dim=64, **kwargs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, embedding_dim))

    def forward(self, x):                        # x: (batch, channels, window)
        return self.net(x.flatten(1))

class MySequenceEmbedding(BaseEncoder):
    input_style = 'channels'

    def __init__(self, input_dim, embedding_dim, **kwargs):
        super().__init__()
        self.net = nn.GRU(input_dim, embedding_dim, batch_first=True)

    def forward(self, x):
        _, h = self.net(x.permute(0, 2, 1))
        return h.squeeze(0)

result = nmi.mi(x, y, model=Model(custom_encoder=MyEmbedding, embedding_dim=32))
```

The first parameter of `__init__` receives the input size. A class receives `hidden_dim`, `embedding_dim`, `n_layers` and `use_bias` only when its `__init__` accepts them, directly or through `**kwargs`. A class that does not accept `embedding_dim` must return embeddings of `Model(embedding_dim=...)` values, because the library builds the networks around the encoder for that width. The `forward` returns one tensor of two axes, with one row for each row of its input. Another form stops the call, and the message says what came back. An explicit `use_bias=False` that cannot reach the class warns.

`Model(custom_critic=...)` takes a class or function that builds the whole critic, in the same way as `custom_encoder` takes an encoder class. Every task calls it under its own seed and passes the parameters that it names. These can be input sizes (`input_dim_x`, `input_dim_y`, `n_channels_x`, `n_channels_y`, `window_size_x`, `window_size_y`) and architecture settings (`embedding_dim`, `hidden_dim`, `n_layers` and the network settings). Every repeat and every term of a difference therefore trains its own critic, sized for its X. In the joint term of a difference, X is the pair (rest of X, conditioning set). The critic then receives a tuple of two tensors. Each size of X that it names is a pair of the sizes of the two parts. An architecture setting that neither the critic names nor a decoder reads is ignored with a warning. `use_input_scaling` reaches the critic only when the critic names it.

The `forward(x, y)` returns two values, the scores and a KL term. The scores have one row for each row of `x` and one column for each row of `y`. A critic without a KL term returns `torch.tensor(0.0)` for it. Another form stops the call, and the message says what came back. `use_variational` and `mi_weight` apply as they do to any critic. The loss is then the KL term that its `forward` returns minus `mi_weight` times the MI term. A recipe gives the embedding of each side by defining a method `get_embeddings(x, y)` that returns `(z_x, z_y)`. A subclass of `BaseCritic` with an encoder per side, `self.encoder` and `self.encoder_y`, has this method already. The method gives the rows to the encoders as they are. A critic whose `forward` prepares the rows first, for example by flattening them, needs a method of its own. A decoder rebuilds each side from this embedding. The library builds the decoder of a side for the encoder that `encoder` or `encoder_y` names, although the call builds no such encoder. The library uses these embeddings wherever it uses those of a critic (decoders, returned embeddings, `extract_embeddings`). An object is refused, because one object would be trained in place and shared by every repeat. With `n_workers` above 1, the class or function must be defined at module level so that the workers can import it.

```python
class MyCritic(nmi.models.BaseCritic):
    def __init__(self, input_dim_x, input_dim_y, embedding_dim):
        super().__init__()
        self.fx = torch.nn.Linear(input_dim_x, embedding_dim)
        self.fy = torch.nn.Linear(input_dim_y, embedding_dim)

    def forward(self, x, y):
        zx = self.fx(x.reshape(len(x), -1))
        zy = self.fy(y.reshape(len(y), -1))
        return zx @ zy.T, torch.tensor(0.0)

result = nmi.mi(x, y, model=Model(custom_critic=MyCritic, embedding_dim=16))
```

### The scale of the rows

The networks start from weights sized for inputs near zero and of unit scale. By default (`Model(use_input_scaling=True)`), each encoder therefore removes the units and the offset of its input before its first layer. It uses statistics of the training rows, so that an estimate does not depend on the units of the data. How it does so depends on the kind of signal behind the input:

- A continuous signal, or an array passed in as rows, can contain a different quantity in each channel. Each channel is centred and divided by its own standard deviation.
- Every neuron of a spike signal shares one unit, so the signal takes one scale and a quiet neuron stays quiet. Spike counts are centred neuron by neuron and divided by the spread of the whole signal. Spike times are divided by their root mean square over the whole signal and are not centred, so the padding of empty slots stays where it is.
- A categorical signal consists of one-hot vectors, probabilities or the numbers of the labels of each category in each slot and has no unit to remove, so it is left as it is.

An encoder built without biases (`Model(use_bias=False)`) cannot add an offset back, so its input is scaled without centring. DeepSets tells a spike from padding by the padding value, so its scaling leaves that value in place. X, Y and W each have their own statistics, as does each side of a shared encoder. A quantity over time can give one encoder the past of two signals, as `conditional_transfer_entropy()` does with the target and `given`. Each of the two signals has its own statistics there as well. The statistics are part of the network. They are saved with it and applied by `extract_embeddings`. `Model(use_input_scaling=False)` leaves every input as it is.

Scaling channel by channel gives every channel of a continuous signal the same weight. This is right when the channels differ only in units, but it amplifies the noise of a channel that is quiet because it carries little signal. The data check reports which signals the encoders scale. It warns in three cases: when the channel scales of a signal spread widely, when a channel is mostly one repeated value (as in padded or sparse rows) and when a channel has heavy tails. For heavy tails, `Preprocessing(channel_transform='copula')` is a better choice ([MESSAGES.md](MESSAGES.md#preprocessing-and-the-data-check)). KSG gives every channel the same weight too, so a call with it warns about channel scales that spread widely as well.

### Regularised objectives

`Model(use_variational=True)` makes any encoder variational and adds a KL term weighted against the MI term by `mi_weight`. Under the concat critic, the variational layer acts on the score of each pair, because there are no separate encoders.

`Model(use_decoder=True)` adds a decoder that reconstructs each input from its embedding. The decoder is built for the size of the embedding that the critic gives. It needs a critic that gives an embedding of each side. The separable and hybrid critics do, and a custom critic does through `get_embeddings`. `critic='concat'` scores the pair without embedding either side, so it refuses the decoder. The reconstruction loss keeps the embedding from collapsing. `reconstruction_weight` (or `reconstruction_weight_x` and `reconstruction_weight_y`) sets its weight. The decoder mirrors the encoder: an MLP, CNN, CNN2D, GRU, LSTM, LRU, TCN or transformer decoder for the matching encoder, and an MLP decoder with a warning for the others. The CNN2D decoder rebuilds images only. Every other decoder rebuilds an image or a row of more than four axes as the values of each channel in one row. The loss compares them with the input value by value. `decoder_output_activation_x` and `_y` choose `'linear'` or `'sigmoid'` outputs with a squared-error loss, or `'softmax'` outputs with cross-entropy. A decoder with a linear output rebuilds the values that the encoder reads, behind the scaling of `use_input_scaling`, so the loss does not depend on the unit of a signal. The other two outputs lie between 0 and 1, so such a decoder rebuilds the values of the signal themselves. `decoder_recon_loss` in `repeats` is the weighted reconstruction term at the best epoch. [THEORY.md](THEORY.md#regularised-objectives) gives the objectives.

### Augmentations

`Training(augmentation_params=...)` perturbs every training batch and leaves clean the evaluation batches from which the reported values come. `augmentation_params_x` and `augmentation_params_y` set each side separately. `{}` turns augmentation off for that side.

```python
training = Training(augmentation_params_x={'gaussian_noise': {'std': 0.1}},
                    augmentation_params_y={})
```

| key | settings and their defaults | effect |
|---|---|---|
| `gaussian_noise` | `{'std': 0.1}` | add Gaussian noise |
| `intensity_scale` | `{'lo': 0.8, 'hi': 1.2}` | multiply each sample by a random factor |
| `channel_dropout` | `{'prob': 0.1}` | zero each channel with probability `prob` |
| `random_flip_vertical`, `random_flip_horizontal` | `True` or `{'prob': 0.5}` | flip top to bottom (the height axis) or left to right (the width axis) |
| `random_rotation_90` | `True` | rotate by a random multiple of 90° |
| `random_crop` | `{'padding': 4}` | pad by reflection and crop back at random |
| `random_erase` | `{'prob': 0.5, 'scale': (0.02, 0.33)}` | zero a random rectangle whose area is a share of the image between the two numbers of `scale` and whose height is 0.3 to 3.3 times its width before both are rounded to whole pixels. The rectangle is drawn again up to nine times when it does not fit in the image. An image in which none fits stays as it is. Narrow images and large areas are therefore erased less often than `prob` says. |
| `time_mask`, `freq_mask` | `{'max_width': None}`, `{'max_height': None}` | zero a band of columns or rows |
| `gaussian_blur` | `{'kernel_size': 3, 'sigma': 1.0}` | blur each channel |
| `custom` | a callable or a list of them | any function from a batch to a batch of the same shape. A call stops when a function returns another shape. |

The flips, the rotation, the crop, the erase, the masks and the blur need input of shape `(N, C, H, W)`. On any other input they are skipped with a warning. The rotation needs rows whose height equals their width. The crop pads the rows by reflection, so its `padding` must be smaller than their height and their width. A call whose rows do not meet these two conditions stops with a message that gives their size. A blur with an even `kernel_size` uses a kernel one larger and warns, because a kernel of an even size cannot centre on its sample. Within a batch, the image augmentations run first, then the others and then the custom ones. An augmentation given as `True` takes the defaults that the table shows (`neural_mi.defaults.AUGMENTATION_DEFAULTS`). One given as a dict takes them for the settings that it leaves out. A mask without its width or height covers up to a quarter of the width or of the height.

---

## Plotting and animation

`result.plot()` draws the figure of the analysis of the result: the held-out MI against epoch for `estimate`, the ladder and fit for a rigorous result, one bar for each estimated direction for transfer entropy, the terms beside the difference for the other difference quantities, MI against $\tau$ for `coding_precision`, the matrix for `pairwise` and MI against embedding size for `dimensionality`. An estimate that trained no network (`nmi.Estimator('ksg')`) has no curve, so its figure is one bar with the estimate. A repeat whose network failed to train has no curve, so the figure shows only the other repeats. When a named function such as `mi_rate` ran the estimate, the figure of the terms is titled with the name of the function. The heading of `result.summary()` names the function as well. A result over several configurations (a sweep or a lag scan) is drawn against the swept settings: a line for one setting, a heatmap for two and bars for more. `kind='line'`, `'heatmap'` or `'bar'` overrides the choice. A line needs exactly one setting with several values. A heatmap needs exactly two settings and has one cell for each pair of their values. A grid that writes a value twice gives two rows for one cell, so its heatmap stops with an error. `kind='bar'` draws every row. The values of a setting rise along its axis. A missing value comes last and reads `None`. Values that are no numbers, such as names, lists of widths and `True` and `False`, stand at equal distances under their text. Values of kinds that cannot be compared, as a width beside a list of widths, keep the order of the grid. `config_id=` picks the configuration whose repeats the figure of the analysis draws. Each configuration of a list is drawn as what it estimated. In `mi_rate(x, y, history_window=[0, 2], half_window_x=1)` the configuration at 0 estimated plain MI, so its figure is the training curve. The configuration at 2 shows its terms beside the difference. `result.summary()` and the quantity in `result.view` describe the whole result as a result of `mi_rate`. `ax=` draws into existing axes, and `show=False` leaves the figure open. `title=` sets the title and `figsize=` the size of a new figure. `units='nats'` or `units='bits'` converts every value of information that the figure draws or writes to this unit. The result itself does not change. Without `units=` the figure has the units of the result. The matrix of the pairs and the figures over the swept settings give every other keyword to matplotlib, as `vmin=` for a heatmap. Every other figure stops at a keyword that it does not read. For transfer entropy estimated in both directions, the title names the direction that dominates when the directionality index lies more than `direction_band=` from zero (0.1 by default). A call with `title=` replaces that title and warns that it does not read `direction_band=`. The figures and `result.summary()` call the values of a quantity that is no plain MI by its symbol, such as `TE(source→target)` or `I(X;Y|W)`.

`Results.compare([r1, r2], labels=[...])` overlays results of one analysis: the training curves of `estimate` results, the curves of results over the same swept setting, and the extrapolations of rigorous results. The overlays of training curves and of extrapolations take one repeat per result. Every result is drawn in the unit that `units=` names, or else in the units of the first result. A curve over a swept setting has the band that `result.plot()` draws around it. The curves share one axis, which the values of all results give. A result whose figure is drawn for each configuration has no curve over a swept setting, so `compare` refuses it. The results of `pairwise`, of `dimensionality()` and of `coding_precision()` are such results.

`result.animate(path='training.gif')` animates the recorded training of one network: the MI, the spectral metrics, the spectrum and the embeddings. The embedding panel needs `Output(track_embeddings=True)`. The panels of the spectral metrics and of the spectrum need `Output(track_embedding_spectrum=True)`. `embedding_labels=` colours the points of the embedding panel by one or more labels. An array of labels holds one label for each row of the data. The animation draws the first rows, so it reads the first labels. The embedding panel alone reads `embedding_labels=`, `reduction_method=` and `n_components=`. A call that does not draw this panel warns about the ones that it gets. A `.mp4` path writes a video with ffmpeg. On a machine without ffmpeg the call warns and writes the animation as a GIF under the same name. `config_id=` and `repeat_id=` pick the network, together with the values of the axis under the names that `result.view['axis']` gives, such as `channel_x=` and `channel_y=` with `pairwise=True` and `channel_split_id=` and `embedding_dim=` in `dimensionality()`. A call that matches more than one network is refused with an error that names the keys to pass. A network that failed to train has no curve, so the call stops with the reason of the failure. An epoch whose values are NaN leaves a gap in the curves. The panels of the spectrum and of the embeddings are empty at such an epoch.

`neural_mi.visualize` contains the functions behind these figures. Each function whose name starts with `plot_` takes `ax=` and `show=` and returns the axes. `animate_training()` takes `show=` and no `ax=`. It returns the animation. `set_publication_style()` takes no argument and returns nothing. A function that takes `units=` writes it beside the values that it gets and converts none of them.

| function | draws |
|---|---|
| `plot_sweep_curve(dataframe, setting_col)` | MI against one swept setting |
| `plot_sweep_heatmap(dataframe, setting_x, setting_y)` | MI over two swept settings, one cell for each pair of values |
| `plot_sweep_bar(dataframe, setting_cols)` | MI as one bar for each row, for any number of swept settings |
| `plot_rigorous_fit(trainings, fit)` | a rigorous ladder, its fit and the extrapolated point |
| `plot_dimensionality_curve(repeats, details)` | MI against `embedding_dim` with the threshold and the reported dimension |
| `plot_embeddings(z, embedding_labels=...)` | embeddings in 2-D or 3-D, by PCA, t-SNE or UMAP |
| `animate_training(result, ...)` | the animation behind `result.animate()` |
| `set_publication_style()` | a matplotlib style for figures in papers |

---

## Speed, memory and logging

A call that names no device trains on the CPU unless a GPU is clearly faster for it. A GPU pays a fixed cost for every operation, so on the small networks and batches that are typical of neural data the CPU can be several times faster. Parallel workers that share one GPU also wait for each other, whereas each worker gets its own share of the CPU. Before the trainings start, NeuralMI times a few training steps of the first network on the CPU, with the number of threads that each worker will get. It times no more steps than the trainings of the call take together. If all the trainings would take less than `GPU_WORTH_SECONDS` on the CPU, the call stays there. Otherwise NeuralMI times the same steps on the GPU (CUDA, or else Apple's MPS). It uses the GPU only if the GPU beats the CPU workers together by the factor `GPU_MARGIN`. Both constants are set in `neural_mi/analysis/runner.py`. No argument of a call sets them. The choice holds for every training of the call. The call logs the device that it chose and the reason at the info level. The timing depends on the load of the machine, so the same call can train on the GPU on a busy machine and on the CPU on an idle one, with slightly different estimates. `repeats` or the trainings table records the `device` of each network. A worker process started by `n_workers` trains on the CPU unless the call names a device. `device='cpu'`, `'cuda'` or `'mps'` skips all of this. `Training(use_mixed_precision='auto')` uses mixed precision on CUDA.

`Evaluation(max_eval_rows=...)` limits memory by capping the number of samples that any one evaluation uses. `Model(max_rows_at_once=...)` limits it by capping the size of the block of the score matrix that is computed at once. The default `Training(dataset_device='cpu')` keeps the data in main memory and moves each batch to the device. `'auto'` keeps the data on the device and is faster when the data fit in its memory.

The library reports through two channels. One rule decides the channel of a message. What the library is doing is logged. Anything that may change how a result should be read is a Python warning, whatever the level of the logger. Such a warning reports a result that may be off, a setting that was not used as given or data that the library had to change. A call that cannot proceed raises an exception that gives the reason. When the exception stops one estimate of several, its message starts with the labels of that estimate, such as `window_size=10` for one value of a grid. The logger hides its informational messages by default. `nmi.set_verbosity(level)` sets its level for the session, with the levels `'debug'`, `'info'`, `'warning'`, `'error'` and `'critical'`. A call keeps that level unless it passes `verbose`. `verbose=True` shows the informational messages of the call. `verbose=False` shows warnings and errors only. `warnings.filterwarnings` silences a category of warnings or turns it into an error. Each kind of warning is shown once per call, notebook cell or `nmi.grouped_warnings()` block, with a count of its repeats. [MESSAGES.md](MESSAGES.md) explains each message under its text. The library's own exceptions derive from `nmi.NeuralMIError`: `nmi.DataShapeError` for a shape that a processor cannot read, `nmi.InsufficientDataError` for too little data for the request, and `nmi.TrainingError` for a training run that failed. The first two are also a `ValueError`. A loop over many recordings can catch `nmi.InsufficientDataError` to skip a recording that is too short for the window. The warnings about a quantity combined from several networks share the class `nmi.DifferenceWarning`, so that `warnings.filterwarnings` can silence them as a group.

Within one call, each kind of warning is shown the first time that it comes up. Later warnings whose first sentence differs only in its numbers are counted, and so are exact repeats. A `nmi.TrainingFailedWarning` names one network, so only an exact repeat of it is counted. The call ends with one line per kind that says how often it was raised. A log message at the warning level or above is counted in the same way. Every line of the log at the info or the debug level is shown. In IPython and Jupyter, the count runs over every NeuralMI call of a cell, so the line comes when the cell ends. A loop of calls in one cell therefore shows each warning once. In a script, `with nmi.grouped_warnings():` around the loop does the same:

```python
with nmi.grouped_warnings():
    for size in (5, 10, 20):
        results[size] = nmi.mi(x, y, window_size=size)
```

Messages raised outside a NeuralMI call are left alone. A warning raised in a worker process names the line of the call.
