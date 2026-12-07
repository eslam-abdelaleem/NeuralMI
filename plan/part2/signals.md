# The signals of a call

A call describes each of its signals on the signal. The owner decided this shape on 7 Dec 2026, in
the eighteenth answer (`README.md`, "The eighteenth answer"). This file says what the shape is, what
a described signal is, how a user reads the prepared rows and where each setting of today's
`nmi.Processing` is written. The phase on the windows (`4_data_training.md`) and the steps of phase
A were rewritten from this file on 7 Dec 2026. Step A-15 writes the signals.

The file marks what the owner decided and what follows from a written rule. The owner checked the
four small points at its end on 7 Dec 2026, in the nineteenth and in the twentieth answer.

## The shape

A signal is passed as a plain array or as an object that contains the data together with their
description. The window belongs to the whole call, so it is an argument of the function.

```python
nmi.mi(x, y)                                   # the rows as given, one row is one observation
nmi.mi(x, y, window_size=10)                   # two recordings, in windows of 10 samples

spikes = nmi.Spikes(spike_times, bin_size=0.01)
position = nmi.Continuous(pos, timestamps=pos_t)
nmi.mi(spikes, position, window_size=0.1)      # spikes with behaviour, in windows of 0.1 s
nmi.conditional_mi(spikes, position, given=nmi.Categorical(direction, timestamps=pos_t),
                   window_size=0.1)
```

The owner decided two things on 7 Dec 2026.

1. The description travels with the signal. The group `nmi.Processing` goes.
2. Plain MI is one function. `nmi.mi(x, y, window_size=1)` is the instantaneous MI of today.
   `nmi.mi(x, y, window_size=10)` is the block MI of today. `instantaneous_mi` and `block_mi` go.

The owner accepted the class names `nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical` on 7 Dec
2026, in the nineteenth answer.

## What a described signal is

`nmi.Spikes(spike_times, bin_size=0.01)` is a record. It contains the data and the settings that say
how to read them. It computes nothing and checks nothing when it is built. The function that
receives the record reads it and builds the rows.

The owner asked on 7 Dec 2026 whether the object is the processed form of the data or a constructor.
The owner said that the answer must be consistent with the rest of the library. Three facts give the
answer. The owner agreed to it in the nineteenth answer.

1. *Every group of settings is a record.* The seven groups of today (`Model`, `Training`, `Split`,
   `Estimator`, `Output`, `Processing` and `Preprocessing`) are dataclasses without a
   `__post_init__`. The same is true of the eight classes with the settings of a mode (`Rigorous`,
   `Precision`, `Lag`, `Transfer`, `Dimensionality`, `Conditional`, `Interaction` and `Pairwise`).
   `nmi.Model(hidden_dim=[32], n_layers=3)` builds without a warning. The warning of step B-25 comes
   from the call that receives the group.
2. *One signal cannot know its rows.* The rows of a signal depend on the window of the call. They
   also depend on the other signals of the call. Every signal of a call is put on one grid. A window
   is kept only where every signal has data (`reference/USING.md`, "One grid for every stream"). One
   record can therefore go into two calls with two windows. `established/rows_of_a_record.py` builds
   the rows of today for one list of spike times with `bin_size=0.01`. A window of 0.1 s gives 595
   rows of 10 bins. A window of 0.5 s gives 119 rows of 50 bins. A window of 0.1 s beside a position
   signal that covers the first 20 s of the 60 s gives 197 rows.
3. *The rows are built in one place.* This is principle 1 of the plan (one home). The row plan of a
   call builds the rows (`RowPlan`, data/plan.py). A class that built rows of its own would be a
   second builder. The steps W-02 and W-03 remove such a copy.

## How a user reads the prepared rows

`create_dataset` builds the rows of a call without training. It takes the signals and the window as
the estimate takes them. Step W-02 makes it return the rows that the estimate trains on.

```python
rows = nmi.data.create_dataset(spikes, position, window_size=0.1)
rows.stream('x').data.shape                    # (windows, channels, width)
rows.n_windows_retained, rows.window_retention
```

The function exists today with the arguments `processor_type_x`, `processor_params_x` and `x_time`
for each signal (`reference/USING.md`, "`create_dataset`"). `neural_mi.data` exports it today. With
three or more signals it takes a mapping from a name to a signal, as today.

## The three classes

A class has the settings of its kind of signal. Each setting has one name, without a side. The
script `established/signal_settings.py` builds the lists from the record of the names and stops when
a setting of the schema of today has no place.

| Class | The data | The settings, in the order of the record |
|---|---|---|
| `nmi.Continuous` | an array of shape (samples, channels) | `timestamps`, `sample_rate`, `warn_period_deviation_above`, `gap_factor`, `warn_bridged_fraction_above`, `channel_names`, `interpolation_method` |
| `nmi.Spikes` | a list with one array of spike times for each neuron | `bin_size`, `convert_counts_to_rates`, `max_spikes_per_window`, `padding_value`, `duration`, `drop_empty_windows`, `drop_bursty_neurons`, `burst_factor`, `warn_window_start_spike_fraction_above`, `start_pad_fraction`, `channel_names` |
| `nmi.Categorical` | an array of labels | `timestamps`, `min_coverage_fraction`, `sample_rate`, `encoding_method`, `warn_encoding_width_above`, `channel_names` |

A setting that is left out has the default of the library, as in every group. The defaults stay in
`neural_mi/defaults.py`.

## The window of a call

`window_size`, `step_size` and `step_fraction` are arguments of the functions that cut windows:
`mi`, `conditional_mi`, `interaction_information`, `dimensionality` and `coding_precision`. This
follows from the rule "How a setting is passed" that the owner agreed to on 3 Dec 2026. A group
contains the settings that every function shares. An argument of one function or of a few is a plain
value.

A function over time takes none of the three. Such a function works at one time step. Today its call
must set `window_size` to one step and leave `step_size` unset. The library refuses every other
value (`one_step_series`, analysis/offsets.py:109-138). A setting with one legal value is no choice
of the user. The function reads the step from its signals. The step is the `bin_size` of a spike
signal and one sample of a continuous signal. Step A-15 says in its item 7 what a call does when its
signals give different steps.

A key of `sweep_grid` keeps its form. `sweep_grid={'window_size': [0.1, 0.5]}` names the argument.
Today a grid over the window reaches every stream of the call (`tests/test_stream_inheritance.py`).

## Where each setting of today is written

The table is the output of `established/signal_settings.py` on 7 Dec 2026. It has one row for each
of the 29 settings that a call of today writes for a stream and one row for each of the 4 new
settings.

| Today | In the finished library | Where it is written |
|---|---|---|
| `Processing(x=...)` | no name | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(x_params=...)` | no name | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(y=...)` | no name | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(y_params=...)` | no name | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(w=...)` | no name | the class of the signal: `nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical` |
| `Processing(w_params=...)` | no name | the arguments of that class. The three settings of the grid are arguments of the function |
| `Processing(x_time=...)` | `timestamps` | `nmi.Continuous(timestamps=...)` and `nmi.Categorical(timestamps=...)` |
| `Processing(y_time=...)` | `timestamps` | `nmi.Continuous(timestamps=...)` and `nmi.Categorical(timestamps=...)` |
| `Processing(w_time=...)` | `timestamps` | `nmi.Continuous(timestamps=...)` and `nmi.Categorical(timestamps=...)` |
| `Output(channel_names_x=...)` | `channel_names` | `nmi.Continuous(channel_names=...)` and `nmi.Spikes(channel_names=...)` and `nmi.Categorical(channel_names=...)` |
| `Output(channel_names_y=...)` | `channel_names` | `nmi.Continuous(channel_names=...)` and `nmi.Spikes(channel_names=...)` and `nmi.Categorical(channel_names=...)` |
| `window_size` of every kind of stream | `window_size` | an argument of the function |
| `step_size` of every kind of stream | `step_size` | an argument of the function |
| `min_coverage_fraction` of a continuous or a categorical stream | `min_coverage_fraction` | `nmi.Categorical(min_coverage_fraction=...)`. It goes for a continuous signal |
| `sample_rate` of a continuous or a categorical stream | `sample_rate` | `nmi.Continuous(sample_rate=...)` and `nmi.Categorical(sample_rate=...)` |
| `period_tolerance` of a continuous stream | `warn_period_deviation_above` | `nmi.Continuous(warn_period_deviation_above=...)` |
| `padded_share` of a continuous stream | goes | goes |
| `gap_multiple` of a continuous stream | `gap_factor` | `nmi.Continuous(gap_factor=...)` |
| `bridged_share` of a continuous stream | `warn_bridged_fraction_above` | `nmi.Continuous(warn_bridged_fraction_above=...)` |
| `bin_size` of a spike stream | `bin_size` | `nmi.Spikes(bin_size=...)` |
| `normalize_bins` of a spike stream | `convert_counts_to_rates` | `nmi.Spikes(convert_counts_to_rates=...)` |
| `max_spikes_per_window` of a spike stream | `max_spikes_per_window` | `nmi.Spikes(max_spikes_per_window=...)` |
| `no_spike_value` of a spike stream | `padding_value` | `nmi.Spikes(padding_value=...)` |
| `n_seconds` of a spike stream | `duration` | `nmi.Spikes(duration=...)` |
| `drop_empty_windows` of a spike stream | `drop_empty_windows` | `nmi.Spikes(drop_empty_windows=...)` |
| `exclude_bursty_neurons` of a spike stream | `drop_bursty_neurons` | `nmi.Spikes(drop_bursty_neurons=...)` |
| `burst_threshold_multiplier` of a spike stream | `burst_factor` | `nmi.Spikes(burst_factor=...)` |
| `encoding` of a categorical stream | `encoding_method` | `nmi.Categorical(encoding_method=...)` |
| `max_encoding_width` of a categorical stream | `warn_encoding_width_above` | `nmi.Categorical(warn_encoding_width_above=...)` |
| no setting of today, new for every kind of stream | `step_fraction` | an argument of the function |
| no setting of today, new for a continuous stream | `interpolation_method` | `nmi.Continuous(interpolation_method=...)` |
| no setting of today, new for a spike stream | `warn_window_start_spike_fraction_above` | `nmi.Spikes(warn_window_start_spike_fraction_above=...)` |
| no setting of today, new for a spike stream | `start_pad_fraction` | `nmi.Spikes(start_pad_fraction=...)` |

On 4 Dec 2026, in the twelfth answer, the owner removed two settings of a continuous stream:
`padded_share` and `min_coverage_fraction`.

## What the shape changes in the earlier decisions

The owner agreed to the shape together with these three changes (the seventeenth answer of the
author and the eighteenth answer of the owner).

1. Every function takes seven groups: `preprocessing`, `model`, `training`, `evaluation`, `split`,
   `estimator` and `output`. Since 4 Dec 2026 the plan had eight, with `processing`.
2. The channel names are the setting `channel_names` of each signal. The plan had moved
   `channel_names_x` and `channel_names_y` from `nmi.Output` to `nmi.Processing`.
3. The eleven names that the owner accepted for `nmi.Processing` on 4 Dec 2026 go. They are
   `processor_x`, `processor_params_x` and `timestamps_x` with their forms for Y and for W, together
   with the two channel names with a side. The first eleven rows of the table above say what stands
   in their place.

A rule of today goes with the group. A signal without settings of its own is read today with the
settings of X (`defaults.stream_processing`). With the shape each signal has its own description, so
two signals of one kind are each written out.

## Four small points that came with the shape

The author suggested the four points on 7 Dec 2026. The owner answered them on the same day, in the
nineteenth answer ("all works, except something that i might have not got about c").

1. *The names of the classes.* `nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical`. The kinds of
   today are `'continuous'`, `'spike'` and `'categorical'`. Decided.
2. *A plain array.* A plain array of two dimensions is a continuous signal without a clock, as in
   `block_mi` today. A plain array of three dimensions contains rows that were built before the
   call, as today. Decided.
3. *Spike times without a description.* A person who uses the library for the first time has spike
   times as a list with one array for each neuron and passes the list as a signal. The library
   cannot read such a list as rows, so the call stops. The message says what the call received and
   how spike times are described, as in "`x` is a list of 5 arrays with different lengths, so it has
   no rows. If each array contains the spike times of one neuron, pass nmi.Spikes(x, bin_size=...)".
   The owner gave a rule for this point. A message is written for a first user and names no earlier
   form of the library (principle 5 of `README.md`). The owner confirmed the message on 7 Dec 2026,
   in the twentieth answer. Today a list of arrays with different lengths stops with an error of
   NumPy. A list of arrays with the same length stops with a message about rows that do not line up.
4. *What a record shows.* A setting of a record is read as an attribute, as in `spikes.bin_size`. A
   record prints its kind, the size of its data and the settings that the user set. It does not
   print the data. Decided.

## What was rewritten from this file

The parts below described the form before 7 Dec 2026. They were rewritten on that day for the
eighteenth to the twenty-first answer.

- Phase W in `4_data_training.md`. It runs with the public API of today. Its new steps W-12 to W-16
  implement the step of a window and the rule on recorded samples.
- The steps of phase A in `5_api_pages_release.md`. The new step A-15 writes the three classes, the
  window of a call and the removal of `nmi.Processing`.
- The signatures and the translation of the 128 `Processing` objects of today in `call_forms.py`.
- The eleven names of `nmi.Processing` in `names.md` and the counts of that file.
- The rule "How a setting is passed" and the decision on the groups in `README.md`.
