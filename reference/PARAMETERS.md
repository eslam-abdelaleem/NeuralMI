# Parameters

This page lists every setting of the functions of the package, with its default and what it does. Each setting belongs to a group of settings. A group of settings is an object, such as `nmi.Model(...)`. A plain `dict` with the same keys stops the call with the object to write. A default of "X's" means that the setting falls back to the value given for X.

[USING.md](USING.md) shows how the settings combine for each task. [THEORY.md](THEORY.md) explains the settings whose meaning is statistical.

## Contents

- [`mi()` and the other functions](#mi-and-the-other-functions)
- [The records of a signal](#the-records-of-a-signal): [`Continuous`](#continuous), [`Spikes`](#spikes), [`Categorical`](#categorical)
- [`Preprocessing`](#preprocessing)
- [`Model`](#model)
- [`Training`](#training)
- [`Evaluation`](#evaluation)
- [`Split`](#split)
- [`Estimator`](#estimator)
- [`Output`](#output)
- The steps: [`Rigorous`](#rigorous), [`Permutation`](#permutation)
- The two measurements: [`dimensionality()`](#dimensionality), [`coding_precision()`](#coding_precision)

## `mi()` and the other functions

The arguments of `nmi.mi(x, y, ...)` beside its two signals and the groups of settings. `y` is optional with `pairwise` (the pairs of the channels of `x`). Every other function takes the arguments of this table that its signature lists (`help(nmi.transfer_entropy)`). An argument that is given as `None` has its default. Its signals and the arguments of its quantity come first.

| Parameter | Default | Meaning |
|--|--|----|
| `sweep_grid` | `None` | A dict that maps setting names to the values to run. A list, tuple, range or array gives one configuration per value, while a single value fixes the setting. Every combination of values is one configuration. The keys are the settings of `Model`, `Training`, `Evaluation`, `Split` and `Output`, the estimator and its options, the settings of the records of a signal, the window of a function that cuts windows and `lag` for a function that takes a lag. The call reads the settings of the data check (those of `Preprocessing`, `Evaluation(warn_rows_below=...)` and `Evaluation(warn_retained_window_fraction_below=...)`) and `Output(units=...)` once for all its configurations, so a grid over one of them is refused with the reason. A setting of a record reaches every signal whose record has it. A lag in the grid pairs X with the other signals at each value, as the argument `lag` does. In a grid the name of the estimator is the key `estimator`. Each option of an estimator is a key of its own, as in `sweep_grid={'n_neighbors': [3, 8]}`. |
| `n_repeats` | `1` | How many times each configuration runs. Each repeat trains its networks from seeds of its own. The result gives the mean and the spread over the repeats (`estimate_mean`, `estimate_std`). |
| `window_size` | `None` | The window of the call. It cuts the rows of every record of a signal (`nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical`) and of every plain array of one or two dimensions. Such an array is a continuous signal without a clock. It is in the unit of time of the signals ([USING.md](USING.md#units-of-time)). `mi`, `conditional_mi`, `interaction_information`, `dimensionality` and `coding_precision` take it. A function over time reads its signals at their time step and takes no window. |
| `step_size` | `None` | The distance between the starts of two windows, in the unit of `window_size`. Without a step the windows tile the recording. |
| `step_fraction` | `None` | The step as a fraction of `window_size`. A call that sets both `step_size` and `step_fraction` stops. |
| `lag` | `0` | Pairs the window of X at the time t with the window of every other signal at the time t + lag. A number estimates the quantity at that lag. A list estimates it at every lag of the list, as `sweep_grid={'lag': [...]}` does. Each lag of a list is a configuration of the result. With a window the lag is in the unit of the window of each signal. Without a window it counts rows. A quantity over time counts it in steps of its grid ([USING.md](USING.md#lag)). |
| `equalize_rows` | `False` | Every point of a grid that changes the number of rows, such as a list of lags or of window sizes, keeps as many rows as the point with the fewest rows has: its first ones. With `pairwise` every pair of channels keeps as many rows as the pair with the fewest. With `both_directions=True` each direction of a transfer entropy keeps as many rows as the direction with the fewest. A call without a grid cuts its pairs and its directions as well. In a grid the smallest number of all points counts. |
| `pairwise` | `False` | Estimates the quantity for pairs of channels. `True` takes every pair. A list of pairs, as in `[(0, 1), (2, 5)]`, takes the listed pairs. Without `y` the pairs are pairs of the channels of X. The windows of all pairs start at the same times. A pair of spike trains keeps the windows in which both fired. `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy` take it ([USING.md](USING.md#pairwise)). |
| `rigorous` | `False` | Extrapolate each repeat to infinite data (the rigorous correction) in every analysis that accepts it ([USING.md](USING.md#what-each-analysis-accepts)). `True` takes the fit settings of `Rigorous` at their defaults, and `rigorous=Rigorous(...)` sets them. A dict in place of the object stops the call and shows the object to write. |
| `n_workers` | `1` | Worker processes. Tasks run in parallel across repeats, configurations, chunks, pairs or permutation trials. Each worker gets an equal share of the CPU threads. The number of workers changes no random draw of a seeded call. It changes the number of threads and with it the rounding of sums, so an estimate can change ([USING.md](USING.md#workers-and-seeds)). |
| `warn_networks_above` | `100` | The call warns when it trains more networks than this. The number grows with the configurations and repeats, the lags or pairs, the terms of the quantity, the rungs of the gamma ladder, the directions of transfer entropy and the trials of a permutation test. An estimator that trains nothing adds no network. The log gives the number for every call. |
| `seed` | `None` | Seed for Python, NumPy and PyTorch. Each network seeds itself from it, from its repeat (`repeat_id`) and from its role in the estimate, but not from its place in a grid. Every configuration runs a given repeat from the same seeds. A seeded call makes the same random draws at any `n_workers` ([USING.md](USING.md#workers-and-seeds)). Without a seed, one is drawn from NumPy's global state and recorded in `Results.settings['seed']`. Apart from this draw, a call leaves the random generators of Python, NumPy and PyTorch as they were before it. |
| `verbose` | `None` | `True` logs informational messages for the call and `False` only warnings and errors. `None` keeps the level set by `nmi.set_verbosity()`. |
| `show_progress` | `True` | Show progress bars: one for the list of the trainings and one for the epochs of each training. A training that runs in a worker (`n_workers`) shows no bar. |
| `device` | `None` | Compute device, `'cpu'`, `'cuda'` or `'mps'`. `None` trains on the CPU unless a GPU, timed on the call's first network, is clearly faster ([USING.md](USING.md#speed-memory-and-logging)). |
| `permutation` | `False` | Test every row of the result against a null built by rerunning the call with X moved in time, and add a `p_value` column. For the pairs of the channels of one recording, the first channel of each pair moves and the second stays in place. `True` takes the settings of `Permutation` at their defaults, and `permutation=Permutation(...)` sets them. A dict in place of the object stops the call and shows the object to write. |

## The records of a signal

A record says what a signal is and how to read it. `nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical` take the data first and the settings of their kind as keywords, as in `nmi.Spikes(spike_times, bin_size=0.01)`. A record keeps the data and the settings. When it is built it refuses a setting that its kind does not have. The function that receives the record checks the data, the clock and the values of the settings, reads the record and builds the rows. A setting that is left out has the default of the table.

The window of a call is an argument of the functions that cut windows (`window_size`, `step_size` and `step_fraction` in the table of [`mi()`](#mi-and-the-other-functions)). It cuts every signal of the call. A plain array of one or two dimensions is then a continuous signal without a clock. Without a window a plain array holds the rows as given, of shape `(n_samples, n_channels)` or `(n_samples, n_channels, window_size)`. An array of one dimension is one channel in every function. A list, a tuple and a table of pandas give the result of the array of their numbers. A function over time takes no window. It reads each record at its time step: one sample of a continuous signal and one bin of spikes.

Every signal of a call is cut on one grid. On this grid a window covers the same interval in every signal and is kept only where every signal is valid. Every term of a quantity uses the rows of that grid ([USING.md](USING.md#one-grid-for-every-signal)).

### `Continuous`

`nmi.Continuous` reads a regularly sampled signal of shape `(n_samples, n_channels)`.

| Parameter | Default | Meaning |
|--|--|----|
| `data` | required | The samples, of shape `(n_samples, n_channels)`. A 1-D array is one channel. |
| `timestamps` | `None` | The time of each sample, as a number. The window of the call is then in the unit of the time stamps. A call refuses dates. [USING.md](USING.md#units-of-time) gives the expression that makes seconds of them. |
| `sample_rate` | `None` | The samples per second. Without `timestamps` the samples then lie at $t_i = i / \mathrm{sample\_rate}$ seconds, so the window of the call is in seconds. Beside `timestamps` the rate gives the period and must agree with the period of the time stamps within 1%. The time stamps still say when each sample was taken. A rate that disagrees stops the call. A lag (`lag=`) counts in seconds with it. Without `timestamps` and `sample_rate` the window counts samples. |
| `warn_period_deviation_above` | `0.05` | Read only with `timestamps`. The call warns when the first interval of the time stamps differs from the median interval by more than this fraction of the median interval. The setting changes only the warning. The period of the signal is `1 / sample_rate` when the signal has a `sample_rate`. Otherwise it is the mean of its intervals of one period. |
| `gap_factor` | `1.5` | Read only with `timestamps`. A pause between two samples longer than this many periods is a hole. No reading crosses a hole. One missing sample makes a pause of two periods, so it is a hole at the default. Without an interpolation, `2.5` lets a window reach across one missing sample. Its later values are then one slot early. With `interpolation_method='linear'`, `2.5` lets the line fill one missing sample. |
| `warn_bridged_fraction_above` | `0.3` | Read only with `timestamps` and an `interpolation_method`. A value is filled when it lies in a pause longer than 1.5 periods. The call warns when more than this share of the values of a kept window is filled. For a quantity over time the share is that of the values of a kept row. |
| `channel_names` | `None` | The names of the channels, for the heatmap of a pairwise result. |
| `interpolation_method` | `None` | How a value of a window is read. `None` reads the recorded samples. `'linear'`, `'previous'` and `'sinc'` read each value at the time of its slot, between the samples of one stretch. A function `f(timestamps, values, target_times)` is a kind of your own ([USING.md](USING.md#interpolation-of-a-continuous-signal)). `'sinc'` with a `gap_factor` of 2 or more stops the call. |
| `warn_clock_deviation_above` | `0.1` | Read only with `timestamps` and `interpolation_method='sinc'`. The kernel weighs the samples as samples of a regular clock. The call warns when a time stamp lies more than this many periods off that clock. |

### `Spikes`

`nmi.Spikes` reads a list with one array of spike times for each neuron. Spike times are their own clock, so a record of spikes has no `timestamps`.

| Parameter | Default | Meaning |
|--|--|----|
| `data` | required | A list with one array of spike times (in seconds) for each neuron. A spike time can lie below 0. |
| `bin_size` | `None` | Bin each window into counts of this width (in seconds). A spike on the edge between two bins counts in the bin that starts there. It may lie before the edge by up to a millionth of a bin, or by four steps between two float numbers at its time when that is more, as with time stamps in Unix time. When unset, each window contains the spike times themselves. A function over time reads one row for each bin, so it needs a `bin_size`. A grid over `bin_size` can give it. Each configuration of the grid then reads the rows of its own bin. |
| `convert_counts_to_rates` | `False` | Read only with `bin_size`. Divide the counts by the bin width to give rates. This is off by default, so a count enters as a count. As a rate, one spike becomes 100 in 10 ms bins and 1,000 in 1 ms bins. The networks handle such scales poorly unless the encoders scale their input, as `Model(use_input_scaling=True)` does by default. |
| `max_spikes_per_window` | `None` | Read only without `bin_size`. Maximum number of spike-time slots per window. Spikes beyond it are dropped, and a warning gives their number. |
| `padding_value` | `0.0` | Read only without `bin_size`. Value of an empty spike-time slot. By default a spike at the start of its window is stored as this value too, so the estimate reads it as no spike. It may lie before the start by up to a millionth of the window, or by four steps between two float numbers at its time when that is more. |
| `duration` | `None` | The time at which the recording ends (in seconds), on the clock of the spike times. A recording from 100 s to 160 s has `duration=160`. A recording that ends at a stimulus at 0 has `duration=0`. The recording starts at the first spike of any neuron. Without `duration` it ends at the last spike, so set `duration` when the recording goes on after that spike. A window that would reach beyond the end of the recording is left out. The windows read no spike after `duration`, and a line of the log gives the number of the spikes that they leave out. |
| `drop_empty_windows` | `True` | Drop windows without spikes. This is the one default that changes the data, because in spike times silence looks the same as a stretch without recording. A row is kept only where every spike signal fired, in every term of a quantity. A pair of channels keeps the rows in which its own spike trains fired. `False` keeps silent windows and so changes the quantity estimated (see [USING.md](USING.md#silent-spike-windows)). The setting has no effect on the rows that the quantities over time build, because these quantities keep every window. |
| `drop_bursty_neurons` | `False` | Read only without `bin_size`. Leave out neurons whose peak count exceeds `burst_factor` times the median. Such a neuron is in no pair of `pairwise`. |
| `burst_factor` | `5.0` | Read only without `bin_size`. The threshold for `drop_bursty_neurons`. |
| `warn_window_start_spike_fraction_above` | `0.01` | Read only without `bin_size`. The call warns when more than this share of the spikes of the signal are stored as `padding_value`, at the start of their window. The count reads the rows on which the estimate is measured. |
| `start_pad_fraction` | `0.0` | Read only without `bin_size`. A slot holds the time of its spike since the start of the window plus this fraction of the window, so with a value above 0 and the default `padding_value` no spike is stored as the value of an empty slot. |
| `channel_names` | `None` | The names of the neurons, for the heatmap of a pairwise result. |

### `Categorical`

`nmi.Categorical` reads labels of shape `(n_samples, n_channels)`. Each distinct label is one category. The library numbers the labels in sorted order, whether they are integers, floats, words or dates ([USING.md](USING.md#signals)). A function over time cannot read a categorical signal, because its rows spend their last axis on the categories.

| Parameter | Default | Meaning |
|--|--|----|
| `data` | required | The labels, of shape `(n_samples, n_channels)`: integers, words, dates or any other values that can be sorted. A 1-D array is one channel. |
| `timestamps` | `None` | The time of each label, as a number. The window of the call is then in the unit of the time stamps. |
| `sample_rate` | `None` | The labels per second. Without `timestamps` the labels then lie at $t_i = i / \mathrm{sample\_rate}$ seconds, so the window of the call is in seconds. Beside `timestamps` on a clock the rate gives the period and must agree with the period of the time stamps within 1%. A rate that disagrees stops the call. Beside labels read at their time stamps the rate gives the length of a slot. A lag (`lag=`) counts in seconds with it. Without `timestamps` and `sample_rate` the window counts labels. |
| `min_coverage_fraction` | `0.2` | The share of the slots of a window that must hold a label for the window to be kept. The count is the next whole number of slots that honours the share, so 0.07 of 100 slots is 7 slots. A window without a label is dropped at every value. A window never runs past the first or the last sample of the signal, whatever this setting allows. |
| `encoding_method` | `'majority_vote'` | `'majority_vote'` (the most frequent label, one-hot), `'probability'` (the label frequencies) or `'full_trajectory'` (the number of the labels of each category in each slot of the window, slot after slot, so a slot without a label stays empty). Under `reading_method='clock'` a slot holds one label at most, so its entries are a one-hot vector. |
| `reading_method` | `'clock'` | How a window reads the labels. `'clock'` reads them as samples on a clock: a window holds the labels of the samples that a continuous window with the same start holds. `'timestamps'` gives a window every label that is stamped inside it, each in the slot that its stamp falls in. Labels whose time stamps lie on no clock, such as events or the labels of trials, need `'timestamps'`. |
| `warn_encoding_width_above` | `500` | Read only with `encoding_method='full_trajectory'`. The call warns when a window's input would be wider than this. The width is the number of categories times the samples per window. |
| `channel_names` | `None` | The names of the channels, for the heatmap of a pairwise result. |

## `Preprocessing`

`Preprocessing` transforms each continuous signal before rows are built from it. It does so only when asked and records what it did in `result.settings['preprocessing']`. Each transform is fitted on X, Y and W separately, with the time transform first. Spike-time and categorical signals take neither transform, while arrays passed in as rows take only the channel transform. The transforms are in `nmi.transforms`. [USING.md](USING.md#preprocessing-the-signals) shows them in use. The settings after `time_transform` belong to the data check. Every call runs this check on its signals after any transform, whether or not it asks for one. What the check reads depends on the signals and on the estimator of the call. A call warns about a setting of the check that it sets and that its check does not read.

| Parameter | Default | Meaning |
|--|--|----|
| `channel_transform` | `None` | A transform across the channels of each signal: `'std'` (centre each channel and divide it by its standard deviation), `'zca'` (sphere the channels, apart from a direction whose standard deviation is below a ten-thousandth of the largest, which comes out with a standard deviation below 1), `'pca'` (rotate them onto their principal axes) or `'copula'` (map each channel through its ranks to a standard normal). Each leaves every quantity unchanged. `nmi.transforms.PCA(n_components=k)` keeps the first `k` components and warns. A `k` above the channel count of a signal keeps every component and warns. A transform of your own also goes here. |
| `time_transform` | `None` | A transform along the time axis of each channel. `'ar'` filters each channel with its own autoregressive fit. AIC chooses the order up to `10 log10(T)`. `nmi.transforms.ARWhitening(order=p)` fixes the order instead. The filter leaves the rate quantities unchanged in the limit of long windows. It changes every other quantity, and the call then warns. |
| `warn_scale_factor_above` | `10.0` | The data check warns when the typical channel scale of a continuous signal lies more than this factor from unit scale, in either direction, or when its typical channel mean lies more than this from zero. The scale of the rows of a spike signal has the same test. The check reads the setting for a signal that the encoders of a network leave as it is (`Model(use_input_scaling=False)`). A continuous signal with a `channel_transform` has no such test. |
| `warn_predictable_fraction_above` | `0.9` | For a rate quantity on a series, the data check notes a channel whose own past predicts more than this share of its variance and suggests `time_transform='ar'`. |
| `check_rows_at_once` | `100000` | The data check processes each signal in stretches of this many rows, so that it never copies a large signal. It fits the dependence of a channel on its own past on the first stretch. |
| `check_first_rows` | `10000` | The data check measures the scale of the rows that reach the estimator, and the quartiles and repeated values of each channel of a continuous signal, from this many rows at their start. |
| `warn_scale_spread_above` | `10.0` | The data check warns when the standard deviations of a signal's channels span more than this factor. The value of the Gaussian estimator does not depend on the scale of a channel, so a call whose only estimator is `'gaussian'` does not read the setting. |
| `warn_offset_above` | `None` | The data check warns when a channel's mean lies more than this many of its standard deviations from zero. Single precision resolves the variation of such a channel coarsely. `None` takes 30 when an estimator of the call is `'gaussian'` and 1e5 otherwise. |
| `warn_heavy_tail_above` | `1.5` | The data check warns that a channel has heavy tails when its standard deviation exceeds this many interquartile ranges. KSG reads each column through its ranks by default, so a call whose only estimator is `'ksg'` reads the setting only with `gaussianize=False`. |
| `warn_constant_fraction_above` | `0.9` | When an encoder scales a signal, the data check warns about a channel with more than this share of its values equal to one value, as in padded or sparse rows. The warning about heavy tails leaves out such a channel. |

## `Model`

`Model` sets the networks that embed X and Y and score their pairings.

| Parameter | Default | Meaning |
|--|--|----|
| `encoder` | `'mlp'` | The encoder: `'mlp'`, `'cnn'`, `'cnn2d'`, `'gru'`, `'lstm'`, `'lru'`, `'tcn'`, `'transformer'`, `'deepsets'` or the name of a network of torchvision, such as `'resnet18'` ([USING.md](USING.md#networks-of-torchvision-pretrained-weights-and-frozen-encoders)). In a difference quantity it encodes each part of X on a branch of its own ([USING.md](USING.md#the-encoder-of-a-difference)). |
| `embedding_dim` | `64` | Size of each embedding. `dimensionality()` sets it from its argument `embedding_dims` ([`dimensionality()`](#dimensionality)) and ignores this value. |
| `hidden_dim` | `64` | Hidden width. A list such as `[256, 1024, 256]` sets each layer and overrides `n_layers` (the MLP, the CNN, the CNN2D, the TCN and the MLP head of a network of torchvision). A call that sets `n_layers` to another number than the length of the list warns. The warning says how to ask for that many layers of one width. An empty list `[]` sets no hidden layer. The MLP is then the linear encoder of `n_layers=0`. The MLP head of a network of torchvision is then one linear layer. The call says so at the info level. The CNN, the CNN2D and the TCN need at least one width. A network with `n_layers=0` has no hidden layer, so it does not read a width. |
| `n_layers` | `2` | Encoder depth. For the MLP, 0 gives a linear encoder that maps the input straight to the embedding. Of the MLP settings a linear encoder reads only `use_bias`. It has no hidden layer for `dropout`, `norm_layer`, `use_spectral_norm` and `activation` to act on. It adds no `use_linear_path`, because it is linear already. The other encoders need at least one layer. The network of `critic='concat'` needs one as well, because it cannot tell the samples that occurred together from other pairs without a hidden layer. |
| `encoder_y` | X's | Y's encoder, when it differs from X's. |
| `embedding_dim_y` | X's | Y's embedding size. |
| `hidden_dim_y` | X's | Y's hidden width. A list sets each layer of Y's encoder and overrides `n_layers_y`. The call warns as it does for `hidden_dim`. An empty list `[]` gives Y a linear encoder, as `n_layers_y=0` does. |
| `n_layers_y` | X's | Y's depth. 0 gives Y a linear encoder, as `n_layers=0` does for X. Y's encoder does not read it beside a list of widths. The list is `hidden_dim_y`, or `hidden_dim` where `hidden_dim_y` is unset. |
| `critic` | `'separable'` | How the embeddings are scored: `'separable'` (dot product), `'concat'` (one network on the joined inputs) or `'hybrid'` (separate embeddings scored by a small network on their concatenation). `dimensionality()` uses `'hybrid'` when unset. |
| `hidden_dim_head` | `None` | Width of the head of the hybrid critic. `None` takes `min(64, hidden_dim)`, with the last width of a list and with 64 for an empty list. A list sets each hidden layer of the head and overrides `n_layers_head`. The call warns as it does for `hidden_dim`. The head needs at least one hidden layer, so an empty list for this setting is refused. |
| `n_layers_head` | `None` | Depth of the head of the hybrid critic. `None` takes `max(1, n_layers - 1)`. |
| `kernel_size` | `3` | Kernel width of the CNN, CNN2D and TCN encoders. An even kernel of the CNN and of the CNN2D reads one sample or pixel more after its place than before it. The window or the image keeps its size under every kernel. |
| `pooling_method` | `'flatten'` | How the CNN encoder combines its convolutions. `'flatten'` keeps every position of the window, so it keeps where a pattern occurs, as a lag or a history window needs. `'mean'` averages over the window and ignores where a pattern occurs. |
| `use_bidirectional` | `False` | Bidirectional GRU or LSTM. |
| `n_heads` | `4` | Attention heads of the transformer encoder. |
| `dropout` | `0.0` | Dropout after each hidden layer of an MLP, inside each block of the LRU, TCN and transformer encoders, and between the stacked layers of a GRU or LSTM. It also applies to the MLPs that the library builds around the encoders: the head of the hybrid critic, the network of the concat critic, the head of the branched encoder of a difference term and the head of a network of torchvision. A setting that no network of the call uses warns. |
| `norm_layer` | `'auto'` | Normalisation in the encoders: `'layer'`, `'batch'` or `'none'`. The MLP and convolutional encoders (`'mlp'`, `'cnn'`, `'cnn2d'`, `'tcn'`) normalise each hidden layer before its activation, and `'deepsets'` the hidden layer of its rho. The recurrent and attention encoders (`'gru'`, `'lstm'`, `'lru'`, `'transformer'`) normalise the features that their output layer maps to the embedding. It also applies to the MLPs that the library builds around the encoders (the head of the hybrid critic, the network of the concat critic, the head of the branched encoder of a difference term and the head of a network of torchvision). `'auto'` is layer normalisation for the hybrid critic in `dimensionality()` and no normalisation everywhere else. Layer normalisation divides out the overall scale of each sample, so it loses the information that this scale carries. |
| `warn_first_layer_parameters_above` | `500000` | A first embedding layer with more parameters than this is noted at the info level, since it may overfit a small dataset. The note counts the weights of the layer that is built, without its biases, for the encoder of X and for the encoder of Y. A shared encoder is noted once. A frozen layer is not noted. In a class of your own, the first layer is the first one with a matrix of weights, in the order in which the class defines its layers. |
| `use_input_scaling` | `True` | Removes the units and the offset of the input of an encoder with statistics of the training rows, so that an estimate does not depend on the units of the data. `True` scales each signal according to its kind. It centres and scales each channel of a continuous signal or of an array passed in as rows. For spike counts, it centres each neuron and divides the signal by one spread. It divides spike times by one root mean square without centring, so that the padding stays in place. It leaves categorical signals as they are. An encoder without biases is not centred. X, Y and W each have their own statistics, also where one encoder reads two of them. `False` scales nothing. The statistics are part of the network. They are saved with it and applied by `extract_embeddings`. Under `critic='concat'`, each side is scaled before the pair is formed. |
| `use_zero_start` | `True` | Every score of a critic that the library builds starts at exactly zero. The separable critic starts half of the readout rows of each side at zero: the first half for X and the second half for Y. The hybrid and concat critics start the last layer of the network that scores the pair at zero. With `use_variational=True` the scores of the separable and concat critics are zero in evaluation only, because the training draws around the mean that a network gives. The hybrid critic keeps its random start then, because its training with the default settings does not leave a start at zero. A shared encoder keeps its start, because its one readout could start at zero only as a whole and would then never move. The separable critic also keeps its start when a class of your own gives it no readout that can start at zero ([USING.md](USING.md#critics)). A custom critic starts as its recipe builds it. |
| `use_linear_path` | `True` | An MLP encoder adds a linear map from its flattened input to its embedding. The map has spectral normalisation and is multiplied by one trainable number that starts at zero. The path therefore starts closed and opens as training finds a use for it. It helps when the information is spread over many weak directions and the rows are few. Only MLP encoders with hidden layers have it. The MLP heads of the hybrid and concat critics do not. |
| `activation` | `'leaky_relu'` | The nonlinearity of every rectified hidden layer that the library builds. These are the hidden layers of the MLP, CNN, CNN2D, TCN and DeepSets encoders, the feed-forward blocks of the transformer, the MLPs that the library builds around the encoders, and the decoders. A ReLU gives zero output and zero gradient for a negative input, so a unit whose input is negative on every row stops learning. A leaky ReLU keeps a small slope for a negative input, so such a unit can still learn. The other options are `'relu'`, `'gelu'`, `'elu'`, `'silu'`, `'tanh'` and `'sigmoid'`. The GRU and LSTM cells and the LRU block keep their own nonlinearities. |
| `use_spectral_norm` | `True` | Spectral normalisation of the hidden layers of an MLP: the MLP encoder and the MLPs the library builds around the encoders (the hybrid critic's head, the concat critic's network, the head of a difference term's branched encoder, the head of a network of torchvision). |
| `use_bias` | `True` | Bias terms in the layers of every encoder and of the MLPs built around them. |
| `use_shared_encoder` | `False` | One encoder for X and Y. In `dimensionality()` without `y` it is one encoder for both halves of the channels. The lagged split of this function has the same channels on both sides, so its default there is `True`. |
| `max_rows_at_once` | `512` | The most rows that a network of the critic reads at once in evaluation, to bound the memory of an evaluation of many rows. A row is a sample for an encoder and a pair for a network that scores pairs (a custom decision head or a variational concat critic). Such a network reads the pairs of at least one row of X at once, so a chunk holds as many pairs as there are rows when the rows outnumber `max_rows_at_once`. Under `critic='concat'`, only a variational network and a network without a hidden layer (`n_layers=0` or `hidden_dim=[]`) read this setting. The other concat networks score the pairs in blocks of a fixed size. The call then warns that the setting has no effect. In training a network reads the whole batch at once. Chunks would split the statistics of a batch-norm layer and would keep more memory for the backward pass than one pass. |
| `custom_critic` | `None` | A class or function that builds the whole critic. Every task calls it under its own seed, so each repeat and each term of a difference trains its own critic. The call passes the parameters that it names among `input_dim_x`, `input_dim_y`, `n_channels_x`, `n_channels_y`, `window_size_x`, `window_size_y`, `embedding_dim`, `hidden_dim`, `n_layers` and the network settings above. In the joint term of a difference, X comes as the pair (rest of X, conditioning set). Each size of X is then a pair. An object is refused. Settings that the critic does not name are ignored with a warning. |
| `custom_encoder` | `None` | An encoder class to use in place of `encoder`, as each branch in a difference quantity. The call then does not read `encoder`. It warns when you set both. `custom_encoder_y` takes the place of `encoder_y` in the same way. |
| `custom_encoder_y` | X's | Y's encoder class. |
| `use_pretrained_weights` | `False` | Load the default weights of a network of torchvision. The call stops for an encoder without weights to load. |
| `freeze_encoder` | `False` | Keep the encoder fixed while a head on top of it trains. A frozen encoder of the library with random weights warns. |
| `use_pretrained_weights_y` | `None` | Y's `use_pretrained_weights`, for a Y side with an encoder of its own (`encoder_y` or `custom_encoder_y`). `None` means off. A Y side without an encoder of its own takes the switch of X. |
| `freeze_encoder_y` | `None` | Y's `freeze_encoder`, for a Y side with an encoder of its own. `None` means off. A Y side without an encoder of its own takes the switch of X. |
| `use_variational` | `False` | A variational encoder for any `encoder`, trained with a KL term (see [THEORY.md](THEORY.md)). Under `critic='concat'` it makes each pair's score variational. |
| `mi_weight` | `1024.0` | Weight of the MI term against the KL term in the variational loss. |
| `use_decoder` | `False` | Add a decoder that reconstructs each input from its embedding. With a linear output it reconstructs the values that the encoder reads, behind the scaling of `use_input_scaling`. Needs a critic that gives an embedding of each side (not `critic='concat'`). |
| `reconstruction_weight` | `0.001` | Weight of both reconstruction terms, measured against the MI term. |
| `reconstruction_weight_x` | `reconstruction_weight` | Weight of X's reconstruction term. |
| `reconstruction_weight_y` | `reconstruction_weight` | Weight of Y's reconstruction term. |
| `decoder_output_activation_x` | `'linear'` | X's decoder output: `'linear'` or `'sigmoid'` (mean squared error) or `'softmax'` (cross-entropy). |
| `decoder_output_activation_y` | `'linear'` | Y's decoder output. |

## `Training`

`Training` sets the optimisation loop.

| Parameter | Default | Meaning |
|--|--|----|
| `max_epochs` | `300` | The most epochs training runs. Training usually ends earlier, once the smoothed held-out curve has not improved for `patience` epochs. `dimensionality()` uses 500 when unset. |
| `learning_rate` | `0.0005` | Optimiser learning rate. |
| `batch_size` | `128` | Training batch size. It sets how many negatives each training step sees and does not cap the reported estimate. The last batch of an epoch has the rows that are left. When one row is left, it joins the batch before it, because a batch of one row has no negatives. |
| `patience` | `30` | Epochs without improvement of the smoothed held-out curve before training stops. With `use_random_window_offset`, the curve keeps rising for longer, and training runs as long as the curve rises. Without shifting, the curve often reaches its top early and falls, so training ends soon after. A value of `max_epochs` or more turns stopping off. Early stopping only determines when training ends, because the network evaluated is always the one at `best_epoch`. `dimensionality()` uses 50 when unset. |
| `min_improvement_fraction` | `0.001` | The rise in the smoothed held-out MI, as a fraction of its best value so far, that counts as an improvement for `patience`. |
| `max_nan_epochs` | `3` | The training of a network stops with `TrainingError` after this many epochs in a row whose held-out evaluation is NaN. The call warns at each such epoch and skips it for early stopping, so the epoch does not count toward `patience`. The result then records the network as failed. The call goes on with its other networks. |
| `optimizer` | `'adam'` | `'adam'`, `'adamw'`, `'sgd'`, `'rmsprop'`, `'adagrad'`, or a `torch.optim.Optimizer` class. |
| `optimizer_params` | `{}` | Extra arguments for the optimiser, such as `{'weight_decay': 1e-4}`. |
| `scheduler` | `None` | `'cosine'`, `'cosine_warmup'`, `'step'`, `'plateau'`, or a `torch.optim.lr_scheduler` class. The named schedules are sized on `max_epochs` (the cap), so a run that `patience` stops ends before they do. `'plateau'` and the class `ReduceLROnPlateau` follow the held-out curve instead. |
| `scheduler_params` | `{}` | Arguments for the scheduler. A key that the library also sets replaces the library's value: `T_max` for `'cosine'` (`max_epochs`), `step_size` for `'step'` (a third of `max_epochs`) and `mode` for `'plateau'` and for `ReduceLROnPlateau` (`'max'`). A class of yours that extends `ReduceLROnPlateau` gets this `mode` too, unless it sets its own `mode` or takes none. Every other class gets only the arguments that you give here. `'cosine_warmup'` takes `start_factor`, `end_factor` and `total_iters` for its warm-up and `T_max` and `eta_min` for its cosine part, and refuses any other key. Its warm-up takes a tenth of `max_epochs` and starts at a tenth of the learning rate. Its cosine part takes the other epochs. |
| `learning_rate_factor_head` | `None` | Learning-rate multiplier for the hybrid critic's head. |
| `max_gradient_norm` | `None` | Clip the gradient norm to this value. |
| `use_mixed_precision` | `'auto'` | Mixed precision: `'auto'` uses it on CUDA only. `True` on another device warns and trains without it. |
| `use_random_window_offset` | `True` | At every epoch the windows of the training rows start one offset later. The offset is drawn within one step and is the same for every signal. It is a whole number of the periods of every signal that the call reads by its samples, so the rows stay paired ([USING.md](USING.md#window-shifting)). Where no such offset but 0 lies inside one step, the rows do not move. The rows stay the same rows, the grid leaves one step at its end for the shift, and evaluation uses the unshifted rows. It moves the rows that a processor cuts from raw signals in every call except one of transfer entropy. It also moves the rows that a `stride` above one thins out in the quantities built by time offsets. Windows aligned to trials without gaps between them need `False`. In a call with a window and in a quantity over time with a `stride` above one, an estimator that trains no network reads the setting too, because the setting decides the step at the end of the grid. |
| `augmentation_params` | `{}` | Augmentations applied to both X and Y during training (listed in [USING.md](USING.md)). |
| `augmentation_params_x` | `augmentation_params` | The augmentations of X. `{}` turns them off for X. |
| `augmentation_params_y` | `augmentation_params` | Y's augmentations. |
| `dataset_device` | `'cpu'` | Where the dataset tensors live. `'auto'` puts them on the compute device. |
| `warn_sequential_networks_above` | `20` | Read only when `dataset_device` puts the data on an accelerator. The call warns when it trains more networks than this one after the other, because the memory of freed tensors can stay in the cache of the accelerator. |

## `Evaluation`

`Evaluation` sets how the estimate is read from a training run and checked: the rows that an evaluation scores, the epoch that the held-out curve gives and the warnings about the run.

| Parameter | Default | Meaning |
|--|--|----|
| `max_eval_rows` | `5000` | Most samples any single evaluation uses, test-side or train-side. A larger set is evaluated in blocks of at most this size whose values are averaged, so every row counts and the ceiling is that of one block. |
| `train_eval_rows` | `None` | Size of the fixed training subset on which the reported estimate is evaluated: a count, or `'full'` for the whole training set. `None` takes `min(n_train, max_eval_rows)`. Like the held-out subset, it takes a contiguous part of every stretch of training rows, in proportion to the length of the stretch. Only a random split of rows in no time order gives random rows. A subset larger than `max_eval_rows` is evaluated in blocks. Training uses every training sample either way. |
| `test_eval_rows` | `None` | Size of the fixed held-out subset that is evaluated at every epoch: a count, or `'full'` for the whole held-out set. `None` takes `min(n_test, max_eval_rows)`. The subset is drawn once, right after the split. It takes a contiguous part of every stretch of held-out rows, in proportion to the length of the stretch. Only a random split of rows in no time order gives random rows. A subset larger than `max_eval_rows` is evaluated in blocks at every epoch. |
| `curve_median_window` | `5` | Width of the median filter that smooths the held-out curve before the epoch is chosen from it. |
| `curve_smoothing_sigma` | `1.0` | Width of the Gaussian filter applied after the median filter. |
| `custom_smoothing_fn` | `None` | A function of your own that smooths the held-out curve in place of the two filters above. It receives the list of the held-out values of the epochs so far, in nats, and returns one smoothed value for each epoch. The trainer calls it after every epoch, so the call checks it on one, two and three values before any work. The early stop and the choice of the epoch read its values. With it the trainer cannot know how far the smoothing reaches, so it keeps a copy of the network for every epoch. `curve_median_window` and `curve_smoothing_sigma` beside it warn that they have no effect. |
| `epoch_selection_method` | `'plateau_start'` | Which epoch of the smoothed held-out curve gives the reported values (`best_epoch`). `'plateau_start'` picks the earliest epoch at the top of the curve, within `plateau_start_within_noise` noise units of the level of the top. `'peak'` picks the maximum. On a clean peak the two agree. On a plateau, `'plateau_start'` picks its start, before the network fits its training rows further. `repeats` gives the maximum as `peak_epoch` and a diagnosis of the curve as `curve_diagnosis`. |
| `peak_fraction` | `1.0` | Below 1, report the first epoch whose smoothed held-out MI reaches this fraction of its maximum, when that epoch is earlier than the one that `epoch_selection_method` picks. This is meant for a curve that saturates. The top of such a curve may be the ceiling of the estimator rather than the information, so the value is taken before the curve reaches its top. The chosen epoch is `conservative_epoch` in `repeats`. `best_epoch` and `test_mi` stay those of the epoch that `epoch_selection_method` picks. |
| `top_within_noise` | `2.0` | The level of the top of the curve is the median of its smoothed values within this many noise units of the maximum. A noise unit is the epoch-to-epoch noise of the curve itself. |
| `plateau_start_within_noise` | `0.5` | `epoch_selection_method='plateau_start'` picks the first epoch within this many noise units of the level of the top. |
| `resolved_above_noise` | `8.0` | The curve is diagnosed `'not_resolved'` unless its top lies this many noise units above zero. |
| `above_zero_se` | `3.0` | A held-out value counts as above zero when it exceeds this many of its standard errors. A curve whose top does not lie above zero in this sense is diagnosed `'not_resolved'`. When terms are combined, a term whose held-out value does not lie above zero counts as having learned nothing. |
| `band_within_se` | `1.0` | The *band* is the set of epochs whose smoothed held-out value lies within this many standard errors of the maximum of the curve. The standard error is that of the maximum on the held-out rows ($\sqrt{2I/N}$ for $I$ nats on $N$ rows), so the held-out rows cannot tell the epochs of the band apart. `repeats` gives the first and the last epoch of the band (`band_first_epoch`, `band_last_epoch`) and the lower and the higher of the estimates at these two epochs (`band_train_mi_low`, `band_train_mi_high`). This setting also determines which configurations of a sweep `result.best` lists after the best one. |
| `flat_top_change_fraction` | `0.3` | The curve is diagnosed `'flat_top'` when the estimates at the first and the last epoch of the band differ by more than this share of the estimate. |
| `too_fast_fall_epochs` | `8` | The curve is diagnosed `'too_fast'` when its top lies within the reach of the smoothing from its start and the curve falls by more than `too_fast_fall_noise` noise units within this many epochs after the top. |
| `too_fast_fall_noise` | `3.0` | The fall below the level of the top, in noise units, that the `too_fast_fall_epochs` check requires. |
| `still_rising_epochs` | `20` | When training runs to `max_epochs`, the curve is diagnosed `'still_rising'` if it rose by more than `still_rising_noise` noise units over its last `still_rising_epochs` epochs. In a training of two epochs any rise counts, because two values do not show the noise. |
| `still_rising_noise` | `3.0` | The rise, in noise units, that `still_rising_epochs` looks for. |
| `warn_ceiling_fraction_above` | `0.85` | The call warns when a held-out or a training value exceeds this fraction of its InfoNCE ceiling (the logarithm of the number of rows per evaluation). A call with the rigorous correction also warns about rungs above it. Only a call with InfoNCE reads the setting, because the other estimators do not have this ceiling. |
| `saturated_above_ceiling_fraction` | `0.9` | The call warns that epoch selection may be unreliable when the smoothed held-out curve lies above this fraction of its ceiling for more than `warn_saturated_epoch_fraction_above` of its epochs. The setting also determines the column `saturated_epoch_fraction` of `repeats`. This column gives the share of the epochs above the fraction for every estimator that trains a network. |
| `warn_held_out_shortfall_above` | `0.5` | The call warns when the held-out value of the network at the chosen epoch falls short of a positive estimate by more than this share of it and the difference exceeds `above_zero_se` of its standard errors. The check is skipped for a curve diagnosed `'not_resolved'`, because the message for that curve already states both values. |
| `warn_saturated_epoch_fraction_above` | `0.5` | The share of epochs above `saturated_above_ceiling_fraction` of the ceiling at which the call warns. Only a call with InfoNCE reads the setting. |
| `warn_error_amplification_above` | `10.0` | The call warns when a quantity combined from the networks of several terms has an error-amplification factor of this or more. Only such a quantity reads the setting. |
| `warn_rows_below` | `200` | The call warns that the dataset is small when fewer rows than this reach the estimator. |
| `warn_retained_window_fraction_below` | `0.5` | The call warns about the windows that it dropped when it keeps a smaller share of them than this. Above it, the call says so in a line of the log. The same share tests the rows that the gaps of a blocked split leave to the training (`Split(split_gap_fraction=...)`). |

## `Split`

`Split` sets how the samples are divided into training and held-out sets.

| Parameter | Default | Meaning |
|--|--|----|
| `split_method` | `'blocked'` | `'blocked'` holds out contiguous stretches, for time series. `'random'` holds out random samples, for independent samples. |
| `train_fraction` | `0.9` | Fraction of the samples used for training. A call stops when this fraction is less than one sample. |
| `n_test_blocks` | `5` | Number of contiguous test stretches under `'blocked'`. |
| `split_gap_fraction` | `0.5` | Gap left between training and test stretches as a fraction of a test block. The gap is that fraction of a block, rounded to the nearest whole number of rows and to the even number at a half. The data check gives the blocks and the gap in the log. When the blocks have no room in the rows, it says that the rows are held out at random. Each training gives the rows that its gaps leave out and the rows that it trains on in a line of the log. When the network trains on a smaller share of the rows that are not held out than `Evaluation(warn_retained_window_fraction_below=...)`, the line is a warning. |
| `train_indices`, `test_indices` | `None` | An explicit split given as two lists. It overrides the settings above. The indices address the rows that the network trains on, so they are refused where those rows are not the ones passed in: with a `lag`, in transfer entropy, with `rigorous=True`, with the lagged split of `dimensionality()`, for records of a signal, for the windows of plain arrays (a window and a step of one sample keep the samples as the rows) and for the rows that a quantity over time builds. |

## `Estimator`

`Estimator` selects the estimator by its name and takes the options of that estimator as keywords, as in `nmi.Estimator('ksg', n_neighbors=8)`. A bound (`'infonce'`, `'smile'`, `'tuba'`, `'nwj'`) is the objective on which the critic is trained. KSG and the Gaussian estimator read the information from the rows and train nothing. An option that the named estimator does not have stops the call.

| Parameter | Default | Meaning |
|--|--|----|
| `name` | `'infonce'` | `'infonce'` (low variance, capped at the logarithm of the number of samples evaluated), `'smile'` (lower bias, higher variance), `'tuba'` and `'nwj'` (the TUBA and NWJ bounds, which take the same scores as InfoNCE), `'ksg'` (nearest neighbours, no training, see [USING.md](USING.md#estimators)) or `'gaussian'` (the information of Gaussian variables with the covariance of the rows, no training, see [USING.md](USING.md#the-gaussian-estimator)). The tests of known answers cover `'infonce'`, `'smile'`, `'ksg'` and `'gaussian'`. |
| `clip` | `5.0` | An option of `'smile'`. The scores of the unpaired samples are clipped to `[-clip, clip]` in the normalising term. `'none'` switches the clip off. |
| `n_neighbors` | `4` | An option of `'ksg'`. The number of neighbours of each row. |
| `gaussianize` | `True` | An option of `'ksg'`. Map each column through its ranks to a standard normal before the search. |
| `exclusion_window` | `'auto'` | An option of `'ksg'`. Rows within this many rows of each other in time are never neighbours. `'auto'` takes the autocorrelation time of the rows. |
| `warn_tied_fraction_above` | `0.5` | An option of `'ksg'`. KSG warns when more than this share of the rows of a column tie with another row. |
| `ridge_fraction` | `1e-12` | An option of `'gaussian'`. The ridge added to the diagonal of the correlation matrix of the rows. |
| `warn_rows_per_dimension_below` | `10.0` | An option of `'gaussian'`. The Gaussian estimator warns when the rows are fewer than this many times the dimensions of a row. |

## `Output`

`Output` sets the units, the extra diagnostics, the embeddings, the training curve and the saved networks.

| Parameter | Default | Meaning |
|--|--|----|
| `units` | `'bits'` | `'bits'` or `'nats'`, for every MI value in the result. |
| `track_embedding_spectrum` | `False` | Record the participation ratios and spectrum every epoch in `repeats` (`embedding_spectrum_history`). An epoch whose embeddings are not all finite records NaN. Needs a critic that gives an embedding of each side (not `critic='concat'`). |
| `embedding_whitening_method` | `'std'` | Normalisation of the embeddings before the cross-covariance SVD behind the participation ratios and the rotated embeddings: `'std'`, `'zca'` or `'none'`. `'none'` leaves the embeddings as they are. |
| `return_embeddings` | `False` | Keep each repeat's embeddings of every window, in `details[config_id]['embeddings']`. Available in the analyses where a repeat is one network, with a critic that gives an embedding of each side (not `critic='concat'`). |
| `track_embeddings` | `False` | Keep embeddings every epoch for `result.animate()`: `True` (512 samples), a count, a fraction or `'full'`. Needs a critic that gives an embedding of each side (not `critic='concat'`). |
| `return_rotated_embeddings` | `False` | Also keep the embeddings rotated so that dimension 0 has the most shared variance. |
| `rotate_each_epoch` | `False` | With tracked embeddings, rotate each epoch on its own, not with the best epoch's rotation. |
| `return_rotation_matrices` | `False` | Keep the rotation matrices, to project new data into the same basis. Take the mean of the kept embeddings off the new ones first, as in `(zx_new - embeddings_x.mean(0)) @ embeddings_rotation_x`. |
| `track_train_mi` | `False` | Also record the train-side MI every epoch: `True`, a fraction, a sample count, or `'full'`. A set larger than `max_eval_rows` is evaluated in blocks. |
| `save_best_model_path` | `None` | Save the best epoch of every critic that the call trains here, with its encoders and without its decoders: a file name or a directory for generated names. A call that trains several networks adds the labels that identify each one to its name ([USING.md](USING.md#saving-the-trained-networks)). |

## The steps

### `Rigorous`

These settings are the fit of the rigorous correction. A call asks for the correction with `rigorous=Rigorous(...)`, or with `rigorous=True` for these defaults, in every analysis that accepts it ([USING.md](USING.md#what-each-analysis-accepts)).

| Parameter | Default | Meaning |
|--|--|----|
| `n_chunks` | `range(1, 11)` | The subdivisions of the data: at $\gamma$ the data are cut into $\gamma$ chunks and each chunk is estimated on its own. A value that is written twice counts once, because its chunks are the same rows. A value above the number of rows that reach the estimator stops the call, because each chunk needs a row. The fit leaves out a chunk with too few rows for the estimator, such as a chunk of 4 rows for KSG with `n_neighbors=4`. |
| `max_fit_curvature_t` | `2.0` | The t-statistic of the quadratic term below which the ladder counts as linear. |
| `min_fit_points` | `5` | Fewest $\gamma$ values a reliable fit may use. |
| `confidence_level` | `0.68` | Confidence level of `estimate_error` and of `estimate_prediction_error`, the two intervals of the fit. |
| `warn_residual_above` | `2.5` | Largest studentised residual before `has_large_residual` is set. The flag does not enter `is_reliable`, because the largest of many residuals often lies above the threshold for a valid fit. It did so in 374 of 1000 simulated valid ladders of 15 rungs and in 657 of 1000 with 55 rungs. |
| `warn_leverage_above` | `0.2` | Largest relative shift of the intercept when the $\gamma = 1$ points are left out before `has_high_leverage` is set. |
| `max_failed_fraction` | `0.5` | The fit leaves out a value of $\gamma$, with all its rungs, when the rungs that produced nothing or did not resolve make up this share of its rungs or more. |
| `chunk_method` | `None` | Cut chunks as contiguous stretches (`'blocked'`) or random subsets (`'random'`). `None` cuts contiguous chunks from rows in time order (windows a processor cut, the rows of a quantity over time, the histories of transfer entropy) and random subsets from other rows. |
| `warn_chunk_rows_below` | `None` | The chunk size below which a rigorous ladder warns. `None` derives it from `batch_size` and the training fraction. |

### `Permutation`

These settings are those of the permutation test. A call asks for the test with `permutation=Permutation(...)`, or with `permutation=True` for these defaults ([USING.md](USING.md#permutation-tests)).

| Parameter | Default | Meaning |
|--|--|----|
| `n_permutations` | `25` | The null trials. Each one reruns the whole call. The smallest p-value that the test can report is `1 / (n_permutations + 1)`. It lies below 0.05 from 20 trials on. |
| `shuffle_method` | `'circular'` | How X is moved. `'circular'` shifts it by one random offset with wrap-around and excludes offsets that lie within `min_shift_fraction` of the length of the recording from zero. `'block'` reorders contiguous blocks that are one window long. A call with `'block'` stops when X has one block only, because there is then nothing to reorder. |
| `min_shift_fraction` | `0.1` | The share of the recording's length within which a circular shift counts as too close to zero, in either direction, to break the dependence. It must be at least 0 and below 0.5. A circular shift moves the samples of X by a whole number of samples. Where the windows stay in place at every epoch, it moves the windows of X by a whole number of windows. In a quantity over time it moves the rows of X by a whole number of rows. The log gives the bounds. A call whose X leaves no whole number of samples, windows or rows between the two bounds stops before any work, as 0.499 does on 101 samples. |
| `warn_permutations_below` | `20` | The call warns when a permutation test runs fewer trials than this. |

## The two measurements

### `dimensionality()`

The arguments of `nmi.dimensionality(x, y=None, ...)` that are its own. The function also takes the arguments of the table of [`mi()`](#mi-and-the-other-functions) but `lag`, `pairwise`, `rigorous` and `permutation`. [USING.md](USING.md#dimensionality) describes the analysis.

| Parameter | Default | Meaning |
|--|--|----|
| `embedding_dims` | `'auto'` | A list or a range of the values of `embedding_dim` to fit. `'auto'` chooses them from the reference fit by the rule below, and each split stops once `confirm_steps` values in a row reach the threshold. Given values are all fitted. |
| `n_restarts` | `4` | Networks trained at each `embedding_dim` of each split. The best one counts. |
| `plateau_fraction` | `0.95` | The fraction of the plateau that the curve must reach. The reported dimension is the smallest `embedding_dim` that reaches it. |
| `reference_dim` | `'auto'` | The `embedding_dim` of the large reference fit that runs first. `'auto'` fits 64 and fits the reference again at a larger size by the rule below. |
| `channel_split_method` | `'random'` | Without `y`, how X's channels are split in two: `'random'`, `'spatial'` (at the midpoint), `'lagged'` (X against X at `temporal_lag`), or, for image data, `'horizontal'`, `'vertical'`, `'row_interleaved'`, `'column_interleaved'`, `'diagonal'`, `'antidiagonal'`. |
| `n_channel_splits` | `None` | The number of random channel splits of X (5 when `None`). Only `channel_split_method='random'` draws more than one. No two of its splits divide the channels the same way, so a few channels can give fewer splits. A call with `y` refuses it. |
| `temporal_lag` | `1` | The lag of `channel_split_method='lagged'`. It counts samples with a window and without one. For rows built already it counts rows. |
| `first_side_channels` | `None` | The channels of the first side. The second side gets the other channels. A list selects this split in place of `channel_split_method`. A neuron that `drop_bursty_neurons=True` leaves out keeps its number and is on neither side. |
| `confirm_steps` | `3` | Each split's default grid stops once the best restart has reached the threshold on this many values in a row. The call warns when fewer values confirm a reported dimension. |
| `warn_restart_spread_above` | `0.1` | The call warns when restarts below the reported dimension differ by more than this share of the plateau. |
| `warn_reference_held_out_shortfall_above` | `0.1` | The call warns when the held-out MI of the reference networks falls short of their training MI by more than this share of it. The check is skipped for a split whose reference networks found no information, because that split has no reported dimension. |

With `embedding_dims='auto'` the function chooses the values of `embedding_dim` from the participation ratio of the reference fit. The default grid ends at twice the participation ratio, because the ratio can fall below the true dimension. A grid that ends at 10 or below contains every value from 1 to 10. A grid that ends above 10 and at 20 or below contains every value from 1 to 20. A grid that ends above 20 contains at most 10 values on a log scale from 1 to its end. When the curve of a split does not reach the threshold on the default grid, its grid is extended once by at most 10 values on a log scale up to the reference. With `reference_dim='auto'` the reference of 64 is fitted again at 4 times the participation ratio when the default grid would end at 75% of 64 or above. A call that gives both `embedding_dims` and `reference_dim` makes both choices itself. The rule then does not act. The warning about the ceiling of the reference fit reads `Evaluation(warn_ceiling_fraction_above=...)`.

### `coding_precision()`

The arguments of `nmi.coding_precision(x, y, ...)` that are its own. The function also takes the arguments of the table of [`mi()`](#mi-and-the-other-functions) but `lag`, `pairwise`, `rigorous` and `permutation`. [USING.md](USING.md#coding_precision) describes the analysis.

| Parameter | Default | Meaning |
|--|--|----|
| `corruption_levels` | required | The corruption levels $\tau$ to evaluate, in the units of the signal. Behind a transform of `Preprocessing` they are in the units of the transformed values. |
| `corrupted_signal` | `'x'` | Which signal is corrupted: `'x'`, `'y'` or `'both'`. |
| `corruption_method` | `'rounding'` | `'rounding'` (move each value to the centre of its bin of width $\tau$) or `'noise'` (add uniform jitter on $[-\tau/2, \tau/2]$). Either way, entries that contain no measurement, such as unused spike-time slots, stay as they are. A value of 0 of a continuous signal is a measurement like every other value. |
| `n_noise_draws` | `50` | Noise draws per $\tau$ under `'noise'`. |
| `threshold_fraction` | `0.9` | The coding precision is the smallest $\tau$ at which MI falls below this fraction of the baseline. A list gives one threshold per value. |
