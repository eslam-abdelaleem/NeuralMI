# Six readers on the three shapes for the signals of a call

This file is the record of a test of 5 Dec 2026. The test is behind the part "The seventeenth
answer" of `README.md`. The owner had asked which shape is the cleanest, the most consistent, easy
to use and not confusing for a user. The author tested one part of that question, namely whether a
new user reads and writes calls right in each shape and where this user has to guess.

All six readers answered every question right and wrote every call right, in each shape. The test
therefore does not separate the shapes by mistakes. It separates them by what a reader had to guess
and by how much a reader has to write.

## The three shapes

The shapes are the three of the draft in `README.md` ("The shape of `nmi.Processing`, a draft of the
author"). The same call is written in each.

| | The shape | A call of two signals of different kinds |
|---|---|---|
| A | as today | `nmi.mi(spike_times, position, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.2, 'bin_size': 0.02}, processor_y='continuous', processor_params_y={'window_size': 0.2}, timestamps_y=position_t))` |
| B | in the group | `nmi.mi(spike_times, position, processing=nmi.Processing(window_size=0.2, x=nmi.Spikes(bin_size=0.02), y=nmi.Continuous(timestamps=position_t)))` |
| C | with the data | `nmi.mi(nmi.Spikes(spike_times, bin_size=0.02), nmi.Continuous(position, timestamps=position_t), window_size=0.2)` |

## How the test ran

The readers were six language models of the sonnet class, without tools and without any file. Each
reader saw one shape only. Two readers read each shape. The first was told that it is a
neuroscientist who analyses spike trains and behaviour with Python and numpy. The second was told
that it is a machine-learning engineer who has never worked with neural recordings. Each reader
reported once. The six readers used 427,199 tokens together.

Every reader got one page of documentation, four reading questions, six writing tasks and the
request to list every place where it had to guess. The page has a part that is the same for all
readers and a part that describes one shape. The three parts give the same facts. The page does not
say which argument of `transfer_entropy` is the source, so that question R4 and task W5 test how a
reader reads the plain order of the two arguments.

## The page

The part that every reader got:

```text
neural_mi (imported as nmi) estimates mutual information (MI) and related quantities between recorded signals.

Signals. A signal is one of three kinds.
- Continuous samples: an array of shape (samples, channels).
- Spike times: a list with one array for each neuron. The array contains the times of the spikes of this neuron in seconds.
- Labels: an array of categories.

Functions.
- nmi.mi(x, y) estimates the MI between two signals.
- nmi.conditional_mi(x, y, given=w) estimates the MI between x and y given a third signal w.
- nmi.transfer_entropy(x, y, history_window=k) estimates the transfer entropy between two signals over time with a history of k time steps. One time step is one sample of a continuous signal or one bin of a spike signal.

Windows. To compare signals over time, the library cuts every signal of a call into windows on one common grid. window_size is the length of a window. step_size is the distance between the starts of two neighbouring windows (default: window_size, so the windows do not overlap). The unit is samples as long as every signal of the call is a continuous array without a clock. As soon as one signal has a clock, the unit is seconds and every signal of the call needs a clock. Spike times have a clock. Continuous samples get a clock from a time vector (timestamps, one time for each sample) or from a sample rate in Hz (sample_rate).

Settings of a spike signal. bin_size: the spikes of each neuron are counted in bins of this length (in seconds) inside each window. drop_empty_windows (default True): windows without any spike are dropped.
```

The part of shape A (as today):

```text
How a call describes its signals. Every function takes the argument processing, an object nmi.Processing. It has three fields for each signal.
- processor_x: 'continuous', 'spike' or 'categorical'.
- processor_params_x: a dict with the settings of this signal. Its keys are window_size and step_size for every kind, sample_rate for continuous samples, and bin_size and drop_empty_windows for spike times.
- timestamps_x: the time vector of a continuous signal.
The fields of the second signal end in _y. The fields of the signal passed as given end in _w. A signal whose processor is unset is read with the processor of x. A signal whose params are unset is read with the params of x. window_size and step_size must be the same for all signals of a call. Without processing, the rows of the arrays are used as they are: one row is one observation.
A function over time, such as nmi.transfer_entropy, works at one time step. For a spike signal the call must then set window_size equal to bin_size, leave step_size unset and set drop_empty_windows to False. Continuous arrays without a clock need no processing for such a function.

Examples.
nmi.mi(x, y, processing=nmi.Processing(processor_x='continuous', processor_params_x={'window_size': 10}))
nmi.mi(spike_times, behaviour, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.1, 'bin_size': 0.01}, processor_y='continuous', processor_params_y={'window_size': 0.1}, timestamps_y=behaviour_t))
nmi.transfer_entropy(spikes_a, spikes_b, history_window=5, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.01, 'bin_size': 0.01, 'drop_empty_windows': False}))
```

The part of shape B (in the group):

```text
How a call describes its signals. Every function takes the argument processing, an object nmi.Processing.
- window_size and step_size are fields of nmi.Processing. They are written once for the call.
- The fields x, y and w describe one signal each: x the first signal, y the second, w the signal passed as given. The value is an object: nmi.Continuous(timestamps=None, sample_rate=None), nmi.Spikes(bin_size=None, drop_empty_windows=True) or nmi.Categorical().
A signal whose field is unset is read as x is read. If x is unset as well, the signals are continuous samples without a clock. Without processing, the rows of the arrays are used as they are: one row is one observation.
A function over time, such as nmi.transfer_entropy, works at one time step and sets the windows itself. The call then leaves window_size and step_size out. Continuous arrays without a clock need no processing for such a function.

Examples.
nmi.mi(x, y, processing=nmi.Processing(window_size=10))
nmi.mi(spike_times, behaviour, processing=nmi.Processing(window_size=0.1, x=nmi.Spikes(bin_size=0.01), y=nmi.Continuous(timestamps=behaviour_t)))
nmi.transfer_entropy(spikes_a, spikes_b, history_window=5, processing=nmi.Processing(x=nmi.Spikes(bin_size=0.01)))
```

The part of shape C (with the data):

```text
How a call describes its signals. A signal is passed as a plain array or as an object that contains the data together with its description: nmi.Continuous(data, timestamps=None, sample_rate=None), nmi.Spikes(spike_times, bin_size=None, drop_empty_windows=True) or nmi.Categorical(labels). A plain array is read as continuous samples without a clock.
- window_size and step_size are arguments of the function. They are written once for the call.
Without window_size, the rows of plain arrays are used as they are: one row is one observation.
A function over time, such as nmi.transfer_entropy, works at one time step and sets the windows itself. It has no window_size and no step_size. Plain arrays need no description for such a function.

Examples.
nmi.mi(x, y, window_size=10)
nmi.mi(nmi.Spikes(spike_times, bin_size=0.01), nmi.Continuous(behaviour, timestamps=behaviour_t), window_size=0.1)
nmi.transfer_entropy(nmi.Spikes(spikes_a, bin_size=0.01), nmi.Spikes(spikes_b, bin_size=0.01), history_window=5)
```

## The questions and the tasks

The questions R1 to R3 show a call in the shape of the reader. The text below has the name of each
call in its place. The calls follow it.

```text
Part 1. Reading. st contains the spike times of 30 neurons. pos contains position samples, and pos_t is their time vector.

R1. <the call R1 of the shape>
  (a) How long is one window, and in which unit?
  (b) How many bins does one window of the first signal contain?
  (c) What kind of signal is pos in this call?
R2. <the call R2 of the shape>
  What kind of signal must b be for this call to be right, and with which bin size is b read?
R3. <the call R3 of the shape>
  Is this call right? If it is not, say in one sentence what is wrong.
R4. nmi.transfer_entropy(a, b, history_window=5), where a and b are two continuous arrays.
  Which array is the source (its past is used for the prediction) and which is the target (its next value is predicted)? Say how sure you are: sure, fairly sure or guessing.

Part 2. Writing. Write one call for each task.
W1. The MI between two continuous arrays lfp and emg that were sampled together, in windows of 50 samples.
W2. The MI between spike_times (40 neurons) and position (continuous samples with the time vector position_t), in windows of 0.2 s, with the spikes counted in bins of 0.02 s.
W3. The same as W2 with the two signals in the other order: position first and spike_times second.
W4. The MI between spike_times_a and spike_times_b given speed. Both spike signals are counted in bins of 0.01 s. speed is a continuous array with a sample rate of 100 Hz. The windows are 0.1 s long.
W5. The transfer entropy from spike_times_a to spike_times_b, with bins of 0.005 s and a history of 10 bins.
W6. The MI between two tables of trials, features and outcomes. One row is one trial. There is no time.

Part 3. List every place where you were unsure what to write or where you had to guess. Give an empty list if there was none.
```

| | R1 | R2 | R3, a call with a mistake |
|---|---|---|---|
| A | `nmi.mi(st, pos, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.5, 'bin_size': 0.02}, processor_y='continuous', processor_params_y={'window_size': 0.5}, timestamps_y=pos_t))` | `nmi.mi(a, b, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.2, 'bin_size': 0.01}))` | `nmi.mi(pos, st, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.5, 'bin_size': 0.02}, processor_y='continuous', processor_params_y={'window_size': 0.5}, timestamps_y=pos_t))` |
| B | `nmi.mi(st, pos, processing=nmi.Processing(window_size=0.5, x=nmi.Spikes(bin_size=0.02), y=nmi.Continuous(timestamps=pos_t)))` | `nmi.mi(a, b, processing=nmi.Processing(window_size=0.2, x=nmi.Spikes(bin_size=0.01)))` | `nmi.mi(pos, st, processing=nmi.Processing(window_size=0.5, x=nmi.Spikes(bin_size=0.02), y=nmi.Continuous(timestamps=pos_t)))` |
| C | `nmi.mi(nmi.Spikes(st, bin_size=0.02), nmi.Continuous(pos, timestamps=pos_t), window_size=0.5)` | `nmi.mi(nmi.Spikes(a, bin_size=0.01), nmi.Spikes(b, bin_size=0.01), window_size=0.2)` | `nmi.mi(nmi.Spikes(pos, bin_size=0.02), nmi.Continuous(st, timestamps=pos_t), window_size=0.5)` |

## The key

The right answers to the reading questions are the same for every shape.

- R1. The window is 0.5 seconds long. It contains 25 bins. `pos` is a continuous signal with a time
  vector.
- R2. `b` contains spike times and is read with bins of 0.01 s.
- R3. The call is wrong, because the descriptions are attached to the wrong signals.
- R4. `a` is the source and `b` is the target.

The table gives the shortest right call for each writing task and the number of its characters.

| Task | A, as today | B, in the group | C, with the data |
|---|---|---|---|
| W1 | `nmi.mi(lfp, emg, processing=nmi.Processing(processor_x='continuous', processor_params_x={'window_size': 50}))` (109) | `nmi.mi(lfp, emg, processing=nmi.Processing(window_size=50))` (59) | `nmi.mi(lfp, emg, window_size=50)` (32) |
| W2 | `nmi.mi(spike_times, position, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.2, 'bin_size': 0.02}, processor_y='continuous', processor_params_y={'window_size': 0.2}, timestamps_y=position_t))` (228) | `nmi.mi(spike_times, position, processing=nmi.Processing(window_size=0.2, x=nmi.Spikes(bin_size=0.02), y=nmi.Continuous(timestamps=position_t)))` (143) | `nmi.mi(nmi.Spikes(spike_times, bin_size=0.02), nmi.Continuous(position, timestamps=position_t), window_size=0.2)` (112) |
| W3 | `nmi.mi(position, spike_times, processing=nmi.Processing(processor_x='continuous', processor_params_x={'window_size': 0.2}, timestamps_x=position_t, processor_y='spike', processor_params_y={'window_size': 0.2, 'bin_size': 0.02}))` (228) | `nmi.mi(position, spike_times, processing=nmi.Processing(window_size=0.2, x=nmi.Continuous(timestamps=position_t), y=nmi.Spikes(bin_size=0.02)))` (143) | `nmi.mi(nmi.Continuous(position, timestamps=position_t), nmi.Spikes(spike_times, bin_size=0.02), window_size=0.2)` (112) |
| W4 | `nmi.conditional_mi(spike_times_a, spike_times_b, given=speed, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.1, 'bin_size': 0.01}, processor_w='continuous', processor_params_w={'window_size': 0.1, 'sample_rate': 100}))` (255) | `nmi.conditional_mi(spike_times_a, spike_times_b, given=speed, processing=nmi.Processing(window_size=0.1, x=nmi.Spikes(bin_size=0.01), w=nmi.Continuous(sample_rate=100)))` (169) | `nmi.conditional_mi(nmi.Spikes(spike_times_a, bin_size=0.01), nmi.Spikes(spike_times_b, bin_size=0.01), given=nmi.Continuous(speed, sample_rate=100), window_size=0.1)` (165) |
| W5 | `nmi.transfer_entropy(spike_times_a, spike_times_b, history_window=10, processing=nmi.Processing(processor_x='spike', processor_params_x={'window_size': 0.005, 'bin_size': 0.005, 'drop_empty_windows': False}))` (208) | `nmi.transfer_entropy(spike_times_a, spike_times_b, history_window=10, processing=nmi.Processing(x=nmi.Spikes(bin_size=0.005)))` (126) | `nmi.transfer_entropy(nmi.Spikes(spike_times_a, bin_size=0.005), nmi.Spikes(spike_times_b, bin_size=0.005), history_window=10)` (125) |
| W6 | `nmi.mi(features, outcomes)` (26) | `nmi.mi(features, outcomes)` (26) | `nmi.mi(features, outcomes)` (26) |
| Sum of the characters | 1054 | 666 | 572 |

## The result

| Reader | Reading answers right, of 6 | Calls right, of 6 | Calls equal to the shortest right call, of 6 | How sure about the direction in R4 | Places where the reader had to guess |
|---|---|---|---|---|---|
| A, neuroscientist | 6 | 6 | 6 | fairly sure | 8 |
| A, engineer | 6 | 6 | 5 | guessing | 9 |
| B, neuroscientist | 6 | 6 | 5 | fairly sure | 10 |
| B, engineer | 6 | 6 | 5 | fairly sure | 8 |
| C, neuroscientist | 6 | 6 | 6 | guessing | 7 |
| C, engineer | 6 | 6 | 6 | fairly sure | 8 |

The author graded the answers against the key. The six reading answers are R1a, R1b, R1c, R2, R3 and
R4. Three calls differ from the shortest right call. They are the calls for task W4 of the engineer
of shape A and of both readers of shape B. Each of the three wrote the description of the second
spike signal out. The rule of the page would have let them leave it out.

**What the readers had to guess.** The lists below are the words of the readers.

*Shape A (as today), the neuroscientist.*

- R3/W3: whether processor and params fields are really matched to arguments by position (x, y)
    rather than to the data kind. I assumed position.
- R4: the documentation does not say which argument of transfer_entropy is source and which is
    target. I guessed x is source and y is target.
- W4: the field names for the given signal (processor_w, processor_params_w) are inferred from the
    rule that fields of the given signal end in _w. Also whether sample_rate belongs in
    processor_params_w, and whether the third signal (speed) needs its own processor or inherits x's
    spike processor if unset (I set it explicitly to continuous).
- W4: y (spike_times_b) is unset and so inherits the spike processor and params of x. I assumed that
    is intended and that the 0.01 s bin size is thereby applied to both.
- W5: whether the params for y are inherited from x when unset for transfer_entropy with spikes. I
    assumed yes. Also whether the first argument's bin step is the same as the time step for
    history_window (I assumed 1 bin).
- W6: two tables of trials with several columns are treated as continuous (samples, channels) arrays
    with no processing. I assumed that passing them without processing is right. If the tables are
    pandas DataFrames, it is unclear whether they are accepted or need conversion to numpy arrays.
- W1: the document does not state whether step_size must be given. I assumed the default of
    window_size applies.
- R1b: whether the number of bins is exactly 25 or can differ by a rounding effect. I assumed an
    exact division.

*Shape A (as today), the engineer.*

- R4: the docs do not say which argument of transfer_entropy is the source and which the target; I
    guessed x is the source and y the target.
- W4: not stated whether sample_rate can be given in processor_params_w, but the text lists
    sample_rate for continuous samples, so I used it.
- W4: I wrote y's params explicitly although unset params are read from x; unsure whether that is
    allowed or redundant. Also unsure whether x's bin_size is inherited by y.
- W4: I assumed the processor for the given signal is spelled processor_w and processor_params_w, by
    analogy with the _x and _y fields.
- W3: I assumed timestamps_x is the right field for the time vector of the first signal.
- W5: unsure whether the processor of y can be left unset for spikes (read with x's, as the example
    does), and whether 0.005 s window_size is meant to equal bin_size.
- W6: I assumed no processing argument is needed and that rows of 2D arrays are observations; unsure
    how a table with categorical columns would be handled.
- W1: unsure whether 'continuous' needs to be set when no clock is used, since without processing
    rows are used as they are.
- General: unclear whether the window is 'step_size' unset by default for all kinds in my calls, and
    whether drop_empty_windows default True matters for W2 to W4.

*Shape B (in the group), the neuroscientist.*

- R4: the docs do not say which argument is the source in transfer_entropy. I assumed the usual
    order (first is source, second is target).
- R1b: the docs do not say whether a window holds floor or round of window_size/bin_size, or whether
    bins are per neuron. I assumed 25 per neuron.
- R2: it is not stated explicitly that an unset y inherits x's Spikes settings including bin_size. I
    inferred it from the rule 'unset is read as x is read'.
- R3: I assumed the field x always refers to the first positional argument and a mismatch of kind
    and data is an error.
- W1: it is not stated whether lfp and emg without a clock read window_size=50 as samples. I
    inferred samples from the unit rule.
- W4: the clocked signals get a clock, but it is unclear whether spike signals in w4 need
    w=Continuous(sample_rate=100) explicitly, and whether y must be set explicitly to Spikes or is
    inherited from x. I set y explicitly to be safe, though it could be left unset.
- W4: it is unclear whether a continuous signal with sample_rate and no timestamps starts at time 0.
- W5: the docs say Continuous arrays without a clock need no processing for TE, but spike signals
    need bin_size. It is unclear whether y inherits Spikes from x, which I assumed.
- W6: I assumed that tables of trials count as continuous arrays of shape (samples, channels) with
    rows as observations, and that no processing is needed. It is unclear whether categorical outcomes
    would need nmi.Categorical() in processing.
- W6: the docs do not say whether outcomes, if labels, is read as continuous since y inherits x, so
    I could not tell whether to write y=nmi.Categorical().

*Shape B (in the group), the engineer.*

- R3: unclear whether the intended error is the swapped arguments versus fields, or something else;
    the doc never states what happens when the data does not match the described kind.
- R4: the doc does not say which argument is the source in transfer_entropy; I assumed x is the
    source and y the target from the order.
- W4: I assumed an unset y field is read as x (so y=Spikes(bin_size=0.01) could be omitted), and
    wrote it explicitly to be safe.
- W4: not sure whether bin_size in an unset y field copies the x bin_size too, and whether
    drop_empty_windows default is fine for a call with a continuous conditioning signal.
- W5: the doc says an unset y is read as x, so I left y unset; I am not sure a time-based function
    wants bin_size on y explicitly.
- W5: the doc does not say whether a spike signal for transfer_entropy needs a window or how its
    length is chosen; I assumed the library sets it.
- W6: I assumed that two plain tables with no processing are treated as continuous (samples,
    channels) arrays and that no processing argument is needed.
- W1: I assumed window_size=50 in samples is right because neither array has a clock; step_size
    defaults to non-overlapping.

*Shape C (with the data), the neuroscientist.*

- R4 and W5: the documentation does not say which argument of transfer_entropy is the source and
    which is the target. I assumed the first is the source.
- R4/W5: the documentation does not say what the direction 'from a to b' maps to in the argument
    order.
- W4: whether the speed array with sample_rate=100 starts at time 0 (no offset given), and whether
    the spike times share that zero.
- W4: whether given= accepts an nmi.Continuous object (I assumed yes, as a signal of the call).
- W6: whether a table of trials (2D array) with outcomes that may be categories needs
    nmi.Categorical or plain arrays. I assumed plain arrays are fine.
- W6: if outcomes is a vector of labels, the documentation does not say whether it should be wrapped
    in nmi.Categorical.
- R1(b): whether a window of 0.5 s gives exactly 25 bins or whether edge effects change the count.

*Shape C (with the data), the engineer.*

- R4: the text does not say which argument of transfer_entropy is the source and which is the
    target. I assumed x to y, as in the sentence 'between two signals over time' and the usual
    convention.
- R1b: I assumed bins are counted per neuron, so one window has 25 bins for each of the 30 neurons.
    The text does not say whether the answer is 25 or 750.
- W4: I assumed a Continuous object with sample_rate=100 can be passed to given= and that windows in
    seconds apply to all three signals. The text does not show given= with an object.
- W4/W5: I assumed conditional_mi and transfer_entropy accept the same object descriptions as mi. W5
    also assumes no window_size is needed and no sample_rate or clock is needed for spikes.
- W6: I assumed plain 2D arrays (or tables converted to arrays) work, and that pandas tables are
    accepted. If outcomes are categories, I do not know whether to wrap them in
    nmi.Categorical(outcomes).
- W1/W6: I assumed lfp and emg need no clock and that window_size=50 is read as samples.
- R2: the text does not say whether the two spike signals must use the same bin size.
- W2/W3: I assumed the order of the two signals does not matter for the call format and that the
    bin_size on Spikes is the only place the bin size goes.

## What the lists show

1. **The direction of transfer entropy.** All six readers took the first argument as the source.
   This is the direction of the library. Four were fairly sure and two were guessing. All six named
   the missing sentence of the page as a place where they had to guess.
2. **The shapes A and B.** All four readers named the rule that an unset signal is read as X is read
   as a place where they had to guess. Three of the four wrote the second signal out in task W4.
   Three of the four also named the question of which field describes which argument. The fourth
   asked what happens when a description does not fit its data.
3. **The shape C.** Both readers asked whether `given=` and the other functions take an object as
   `mi` does. The page showed no such call. One reader asked whether two spike signals must have the
   same bin size. The same reader said that it assumed that the order of the two signals does not
   change the form of the call. Every other place of the two lists is also in a list of shape A or
   B: the direction, the labels, the unit of a window, the number of bins and the start of a clock.
4. **All shapes.** At least one reader of every shape asked how a table of trials with labels is
   described. Four readers asked how the bins of a window are counted.

## What the test does not show

The readers are language models and read with care. Two read each shape. The test therefore shows
that each shape can be learned from one page. It does not show how often a user in a hurry makes a
mistake. The counts of the places where a reader had to guess are close to each other (7 to 10). The
author reads the content of the lists and draws no conclusion from the counts.
