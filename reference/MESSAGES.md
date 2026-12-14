# Messages

This page lists every warning that `neural_mi` emits under the text that it prints. To find an entry, search for a distinctive phrase from the message. In the entries, `...` stands for the values that change from call to call. Each entry says what the message means, why it fired and what to do about it. The ceiling, amplification and coverage warnings change how a result should be reported.

A warning means that the call or its result needs your attention. It reports a result that may be off, a setting that was not used as given or data that the library had to change. Every warning is raised through Python's `warnings` module, so a filter can silence a category or turn it into an error. Each kind of warning is shown once per call, notebook cell or `nmi.grouped_warnings()` block. What the library did as asked is logged at the info level instead and listed at the end, under [Informational messages](#informational-messages).

## Contents

- [Ceiling and capacity](#ceiling-and-capacity)
- [Amplification](#amplification)
- [Training](#training)
- [Permutation tests](#permutation-tests)
- [Windowing and coverage](#windowing-and-coverage)
- [Bias correction](#bias-correction)
- [Preprocessing and the data check](#preprocessing-and-the-data-check)
- [Data shape and type](#data-shape-and-type)
- [Dimensionality](#dimensionality)
- [Settings that had no effect](#settings-that-had-no-effect)
- [Performance](#performance)
- [Other](#other)
- [A name that a place does not have](#a-name-that-a-place-does-not-have)
- [Informational messages](#informational-messages)

---

## Ceiling and capacity

The estimators are lower bounds with a ceiling at the logarithm of the number of samples on which they are evaluated. A value near its ceiling may have been limited by the bound rather than by the data.

**`The held-out MI (...) is near its ceiling of log(...)`** The held-out value of the network at the chosen epoch is above `Evaluation(warn_ceiling_fraction_above=...)` of $\log n$, where $n$ is the number of held-out rows that each evaluation scores. InfoNCE cannot give more than this ceiling, so the true value may be higher. A curve that flattens here has probably flattened against the bound. When the split has more held-out rows than one evaluation scores, raising `max_eval_rows` (and `test_eval_rows`, if set) puts more of them into each evaluation. Otherwise only more held-out rows raise the ceiling, either from more data or from a lower `Split(train_fraction=...)`. `estimator='smile'` has no $\log n$ ceiling but has a higher variance. With `peak_fraction` below 1, the warning judges the network at the chosen epoch (the conservative one), while `test_mi` and `test_ceiling_fraction` describe the network at `best_epoch`.

**`The estimate (...) is near its ceiling of log(...)`** The estimate is above `Evaluation(warn_ceiling_fraction_above=...)` of $\log m$, where $m$ is the number of training rows that each evaluation scores. The held-out value of the same network, however, is not near its own ceiling. A network can come this close to the ceiling on its training rows by memorising each row as well as by learning the information, so the estimate may lie far above the true value. The held-out value is a lower bound in expectation. `result.plot()` shows the held-out curve. `Output(track_train_mi=True)` adds the training curve. The call then does not also warn that the held-out value falls short of the estimate ([Training](#training)), because this message already states both values.

**`The chosen epoch may be unreliable`** More than `Evaluation(warn_saturated_epoch_fraction_above=...)` of the epochs of the smoothed held-out curve lie above `Evaluation(saturated_above_ceiling_fraction=...)` of its ceiling. With so much of the curve near its ceiling, the epoch that `Evaluation(epoch_selection_method=...)` chooses and the value reported there are close to arbitrary. The top of the curve may then be the ceiling rather than the information. Raise `max_eval_rows` so that the curve has room to separate, or set `peak_fraction` below 1 to take the value at an earlier epoch, before the curve reaches its top.

**`Rigorous fit uses the saturated gamma=...`** The deep rungs of the ladder have the smallest chunks and the lowest ceilings. When they are saturated, the fitted slope and the extrapolated intercept reflect the ceiling as much as the bias. A rung of a quantity of several terms counts as saturated when its joint term is, because the joint term has the largest value of the terms. Raise `max_eval_rows`, or narrow `n_chunks` to leave out the deep end while keeping at least `min_fit_points` values.

**`...the fit is unreliable: gamma=... used in the fit are ceiling-saturated`** The fit reports the same condition afterwards and sets `is_reliable` to `False`.

**`Dimensionality: the reference fits' MI (...) is near its evaluation ceiling`** The ceiling is the log of the held-out rows that one evaluation scores. When it caps the plateau, small embeddings reach the threshold early. The reported dimension can then fall below the dimension that it is meant to bound. Raise `max_eval_rows`.

---

## Amplification

A quantity formed as a difference of estimates inherits their errors, even though it is much smaller than either of them ([THEORY.md](THEORY.md#amplification)). The warnings in this section share the `UserWarning` subclass `nmi.DifferenceWarning`, so that `warnings.filterwarnings` can silence them as a group. With `estimator='ksg'` the terms are not separate estimates ([THEORY.md](THEORY.md#the-conditional-form)), so only a negative estimate is reported.

**`... has an error-amplification factor of ...x, which reaches Evaluation(warn_error_amplification_above=...)`** The result is a small residual of much larger estimates (two for a conditional quantity, three for interaction information). If the errors of the components were independent, a relative error on each component would become roughly the factor times that error on the result. The components are trained on the same rows, however, so their errors partly move together and some of this error cancels. Report the components beside the point estimate, and look at the spread over several repeats before drawing a conclusion.

**`... estimate is negative (...). The quantity cannot be negative`** The quantity is reported as 0 with its measured value kept in `estimate_raw` (or `estimate_reverse_raw`). With an estimator that trains no network, such as `'ksg'`, a plain estimate gets the same message. Its negative value is a value near zero that the bias and the spread of the estimator moved below zero. The joint term came out below the term that it contains, although the true values cannot be in that order. A high amplification factor means that the two terms are close and that the noise of the components flipped their order around a true value near zero. Without more repeats (`n_repeats=n`) or more data, the quantity is not resolved at this sample size. At a low factor, the gap is larger than noise can explain, because one network fell short. That network is usually the joint one. It needs longer training or more capacity. With `estimator='ksg'`, the result is one conditional estimate. A negative value is then a true value near zero, measured with the bias and the spread of the estimator.

**`... repeats produced nothing (reported as 0) and are left out of estimate_mean and estimate_std`**, **`... rows of dataframe hold ... of their ... repeats that produced nothing`** A repeat of a single network is reported as 0 when the network learned nothing that generalises or when its value came out negative. `estimate_mean` and `estimate_std` then average the other repeats, while `n_zero_repeats` counts the zeros in each row. A row whose repeats all produced nothing reports 0. A repeat of a difference quantity or a rigorous fit is a measurement whatever its sign. Its row averages the measured values of all repeats and leaves out only a repeat that has no value (the next entry). Among clearly positive repeats, a zero is most likely a failed run. When every repeat is near zero, the quantity itself may be near zero. `repeats` keeps every repeat with its measured value.

**`... of ... repeats are left out of estimate_mean and estimate_std because a term came out negative on its training rows`** A quantity combined from separately trained networks (conditional MI, transfer entropy and the quantities built from it, interaction information, `mi_rate`) takes the value of each term repeat by repeat. In the repeats counted, the network of a term gave a negative value on its training rows while its held-out value lay clearly above zero (the entry [`The train MI at the reported epoch is negative (...) while the test MI (...) stands more than ... standard errors above zero`](#training)). The two values of one network contradict each other, so the term has no value and neither does its repeat. The result and every term of it are then NaN in `repeats`, `failed_term` names the term, `n_failed_repeats` counts the repeat in its row, and `estimate_mean` and `estimate_std` average the other repeats. Treating the term as 0 instead would report the other terms alone, as though the term were zero. The usual causes are too few epochs or too few samples. Data far from unit scale can also cause it when the encoders do not scale their input. The values of each network are in `details[config_id]['trainings']`.

**`...: a term learned nothing distinguishable from zero and enters as 0`** In the repeats counted, the network of a term learned nothing distinguishable from zero. Either its held-out value never rose above zero, or its training value came out negative while its held-out value lay within noise of zero. The term enters the combination as 0. This is the right value for a term that is zero, such as $I(X;Y)$ in a purely synergistic interaction or the target's own memory in transfer entropy to a memoryless target. A term that is not zero but that its network missed looks the same. The result is then off by the value of the term: too high for a term that is subtracted and too low for one that is added. Nothing else reveals this, because a difference with one term at 0 has an amplification factor of 1. Where the term should not be zero, estimate it on its own with more samples, or with more epochs when its training ran to `max_epochs`.

**`The extrapolated ... is negative`** The rigorous fit extrapolated below zero. The value is reported as 0 with the extrapolated value kept as `estimate_raw`. The interval in the message usually includes zero, so the quantity is not resolved at this sample size.

**`The terms of ... (...) are in an impossible order`** A negative interaction information is a valid result, because the quantity is signed ([THEORY.md](THEORY.md#interaction-information)). Its joint term $I(X,W;Y)$ contains both $I(X;Y)$ and $I(W;Y)$, but here it came out below one of them. The message interprets this gap as the entry on a negative estimate does.

---

## Training

**`batch_size=... exceeds the ... training samples available`** The batch has been capped at the size of the training set. The batch size sets how many negatives each training step sees and does not cap the reported value. Larger batches need more training samples, for example from a longer recording, a smaller `window_size` or a smaller `step_size`.

**`train_eval_rows=... exceeds the number of available training samples`** The subset is clamped to the size of the training set. Every sample in it is evaluated, in blocks of at most `max_eval_rows` when there are more samples than that.

**`test_eval_rows=... exceeds the number of held-out samples`** The subset is clamped to the size of the held-out set. Every sample in it is evaluated at every epoch, in blocks of at most `max_eval_rows` when there are more samples than that.

**`Only ... reach the estimator, which is fewer than Evaluation(warn_rows_below=...)`** Whether these few samples or windows are enough depends on the data. The number of samples that an estimate needs grows roughly as $N \sim d^2/I$ ([tutorial 02](https://eslam-abdelaleem.github.io/NeuralMI/tutorials/02_Your_First_Number.html), section 2). Neither the number $d$ of latent dimensions that carry the shared information nor the information $I$ itself is known before estimating. `rigorous=True` tests whether the estimate still changes with the sample size ([THEORY.md](THEORY.md#finite-sampling-bias)). The message also lists the regularisation that the call does not use yet and suggests smaller networks, giving their current sizes.

When the call dropped windows, the message adds their number and the setting that brings back the windows of each cause. For a hole of a continuous stream that is the interpolation that fills the most frequent pause, with the number of the windows that it keeps. A short recording that keeps 180 of 300 windows then hears about the drop, although more than half of its windows are left.

**`The held-out MI was still rising when training reached max_epochs=...`** Training used every epoch that it was allowed, and the smoothed held-out curve rose by more than `Evaluation(still_rising_noise=...)` times its own noise over the last `Evaluation(still_rising_epochs=...)` epochs. The reported value may then come from a network that has not finished training. Raise `max_epochs`. `patience` still ends training once the curve stops improving. A higher `learning_rate` instead gets further in each epoch. Raised too far, it moves the top into the first few epochs. The message about a top reached at epoch ... and gone soon after then reports this. Here and in the three entries below, the message ends with the number of held-out rows when there are fewer of them than one training batch (as in the line of the data check on the rows, `Data check: ... reach the estimator, ...`).

**`The held-out MI curve does not rise clearly above its own noise`** The top of the smoothed held-out curve lies less than `Evaluation(resolved_above_noise=...)` times the epoch-to-epoch noise of the curve above zero, or less than `Evaluation(above_zero_se=...)` standard errors of its held-out rows ($\sqrt{2I/N}$ for a top of $I$ nats on $N$ rows). The epoch-to-epoch noise is measured from the curve itself, from its changes between epochs after any smooth trend is removed. Every epoch scores the same held-out rows, so their sampling error moves the whole curve together and never shows in that noise. A network that learned nothing can therefore lie flat a little above zero. The data then determine neither the epoch at which the estimate is taken nor the estimate. The message ends with the estimate and the held-out value of the network at the chosen epoch. Only the held-out value is measured on rows that the network did not train on. For an estimate reported as 0 after a negative value, the message also gives the measured value. The message suggests more epochs only when training ran to `max_epochs`. When training stopped earlier because the curve had stopped improving, more epochs would not change the curve, since the epochs after its top did not raise it. A curve whose values are all non-positive gets the message below instead.

**`The held-out MI reached its top at epoch ... and fell clearly soon after`** The earliest epoch at the top of the smoothed curve lies within the reach of the smoothing from the start, and the curve then falls by more than `Evaluation(too_fast_fall_noise=...)` noise units within `Evaluation(too_fast_fall_epochs=...)` epochs. The message gives this reach in epochs. `curve_median_window` and `curve_smoothing_sigma` set it. Before the curve begins, the smoothing holds it at its first value, so the start of the curve determined that epoch. A lower `learning_rate` spreads the rise over more epochs.

**`The held-out MI stays within Evaluation(band_within_se=...) standard errors of its top from epoch ... to epoch ...`** The *band* is the set of epochs whose smoothed held-out value lies within `Evaluation(band_within_se=...)` standard errors of the maximum of the curve ($\sqrt{2I/N}$ for $I$ nats on $N$ held-out rows), so the held-out rows cannot tell these epochs apart. The trainer evaluates the estimate at the first and the last epoch of the band, on the same rows as the estimate. The message fires when these two values differ by more than `Evaluation(flat_top_change_fraction=...)` of the estimate. The estimate at the epoch that the rule chooses is then one of several values that the held-out rows support equally well. Another configuration may determine the estimate more precisely, or the data may not allow a finer estimate. A reported value at or below zero is left out, because the entries on negative values cover its warnings. `repeats` keeps the epochs of the band as `band_first_epoch` and `band_last_epoch` and its two values as `band_train_mi_low` and `band_train_mi_high`. `result.plot()` shows the curve with the chosen epoch and the peak.

**`At the chosen epoch, the held-out MI of the network (...) falls short of the estimate (...) by more than Evaluation(warn_held_out_shortfall_above=...) of it`** The estimate comes from the rows that the network trained on. The held-out value of the same network comes from rows that it did not train on. Their ratio has no units and says how much of the estimate the held-out rows confirm. The call warns when the held-out value falls short of a positive estimate by more than `Evaluation(warn_held_out_shortfall_above=...)` of it and the difference is more than `Evaluation(above_zero_se=...)` of its standard errors. The second condition keeps a small estimate on few rows from warning because of noise alone. The estimate exceeds the information when the network fits its training rows beyond what generalises to new rows. The rest of the estimate may also be information that the network has not yet learned to generalise. The run cannot show which of the two applies. The message therefore says that the held-out rows do not confirm the estimate, rather than that the true value is lower. More rows narrow the difference. The check is skipped in two cases whose own messages already state both values: a curve that does not rise clearly above its noise and an estimate near the ceiling of the training values.

**`All test MI values in the training history are non-positive`** The network learned nothing that generalises, so the reported value is 0. The training value would be pure overfitting and is kept as `train_mi_raw`. Either there is no dependence to find or training failed. Check the learning rate before you check the data. In a deliberate null, this is the expected outcome.

**`The train MI at the reported epoch is negative (...) while the test MI (...) stands more than ... standard errors above zero`** The training value at the reported epoch came out negative. The held-out value of the network, however, lay more than `Evaluation(above_zero_se=...)` of its standard errors above zero ($\sqrt{2I/N}$ for a held-out value of $I$ nats on $N$ rows). MI cannot be negative, so the reported value is 0 and the measured value is kept as `train_mi_raw`. The two values of the network contradict each other, so a quantity combined from several networks has no value in that repeat (see the entry in [Amplification](#amplification) on repeats left out). The usual causes are too few epochs or too few samples. Data far from unit scale can also cause it when the encoders do not scale their input. The message names too few epochs only when training ran to `max_epochs`.

**`The train MI at the reported epoch is negative (...) while the test MI (...) is within ... standard errors of zero`** Both values of the network lie within noise of zero. The training value is negative, and the held-out value lies less than `Evaluation(above_zero_se=...)` standard errors above zero. The network learned nothing distinguishable from zero, as it would for a dependence of zero. The reported value is 0 with the measured value kept as `train_mi_raw`. In a quantity combined from several networks, the term enters as 0.

**`NaN MI detected at epoch ... (consecutive NaN streak: ... of Training(max_nan_epochs=...))`** An epoch whose evaluation produced NaN is skipped for early stopping. `Training(max_nan_epochs=...)` such epochs in a row stop the training of the network with `TrainingError`. The usual causes are a learning rate that is too high or a degenerate batch.

**`... failed to train. ... Its result records train_mi as NaN`** The training of a network stopped with `TrainingError`. The call records the network as failed and goes on with its other networks. The warning names the network by the labels that tell it apart within the call, such as its values of the grid and its repeat, and gives the cause. Its category is `nmi.TrainingFailedWarning`. Each failed network gets a warning of its own, also when two networks differ only in the numbers of their labels. The result of the network has `train_mi` NaN and the message of the error in `training_error`. A summary over repeats counts the network in `n_failed_repeats` and leaves it out of the mean. A ladder leaves its rung out and counts it in `n_zero_chunks`.

**`MI evaluation returned NaN`**, **`Score matrix contains NaN values during evaluation`** The critic became numerically unstable. Check `learning_rate`, `batch_size` and whether any channel has zero variance.

**`Score matrix contains Inf values. Clamping`** The scores overflowed and were clamped so that training can continue. If this keeps happening, the critic is diverging. `Model(norm_layer='layer')` may help.

**`...=... weighs reconstruction at least as heavily as the mutual information it is there to regularise`** The reconstruction weights are measured against the MI term, so a weight of 1 trades a unit of reconstruction error for a unit of shared information. A larger weight lets reconstruction dominate the embedding. The default is 0.001. With a variational encoder, the effective weight of a reconstruction is `mi_weight * lambda`.

---

## Permutation tests

**`With n_permutations=... the smallest p-value the permutation test can report is 1/...`** With $n$ trials, no p-value can fall below $1/(n+1)$. The call warns when $n$ is below `Permutation(warn_permutations_below=...)`, 20 by default. The message also states what the test costs.

**`Permutation trial failed`**, **`All ... permutation trials failed and left no null distribution`** One trial or every trial raised an exception. Without a null distribution, the test is inconclusive. The log shows each failure.

**`Permutation test: ... of the ... trials gave no value for at least one row of the result`** A trial trains its networks with their warnings off. A network of a trial that failed to train, or a term of a difference that failed, leaves the trial without a value for its row. The null distribution in `details` keeps such a trial as NaN, and the `p_value` of the row uses the other trials.

---

## Windowing and coverage

**`... of the ... spikes of the signal ... (...) are exactly at the start of their window`** A window of spike times stores each spike as its time since the start of the window, so a spike exactly at the start is stored as 0.0. That is the value of an empty slot (`padding_value`), and the estimate reads such a spike as no spike. When spike times lie on a clock and a window is a whole number of ticks, about one spike in N lies at a start for a window of N ticks. The call counts these spikes on the rows on which the estimate is measured and warns when their share is above `warn_window_start_spike_fraction_above`. `nmi.Spikes(spikes, start_pad_fraction=0.05)` stores every spike 5% of a window later, so that no spike is stored as the value of an empty slot. `padding_value=-1.0` is the other way.

**`use_random_window_offset=True has no effect here: the rows start one step apart`** At `stride=1`, the rows of a quantity built by time offsets cover every step of the series, so a shift would only relabel them. The rows shift when a stride above one thins them out. They are then built at every step, and each epoch keeps one row in every `stride` from a new phase.

**`At ...=0, ...() has nothing to condition on and computes ...`** A conditional quantity built by time offsets was given an empty conditioning history. It then has no difference to form and computes another quantity with one network. `instantaneous_exchange(history_window=0)` and `directed_information_rate(history_window=0)` compute $I(X_0; Y_0)$, the MI of `mi(x, y, window_size=1)`. `mi_rate(history_window=0)` computes $I(X_{-L..L}; Y_0)$ with $L$ = `half_window_x`. At `half_window_x=0` this is $I(X_0; Y_0)$ as well. In a sweep that starts at 0, the first point is this quantity. It is the baseline against which the conditioned values are compared.

**`interpolation_method='sinc' reads a stream whose time stamps lie up to ... periods off a regular clock`** The sinc kernel weighs the samples around a value as samples of a regular clock. Up to a tenth of a period off that clock it reads as on a regular clock. With stamps 0.25 periods off, the error of a value is up to 1.5 times that of a recorded sample. `interpolation_method='linear'` tolerates a clock with jitter ([USING.md](USING.md#interpolation-of-a-continuous-stream)).

**`... of the ... kept windows of the signal ... have more than nmi.Continuous(warn_bridged_fraction_above=...) of their values filled across a pause longer than 1.5 periods`** With `interpolation_method` and a `gap_factor` above 1.5, a kind fills the values that lie in a pause between two samples. `gap_factor` bounds the length of each pause and not the share of a window. A window of 5 values fits into one pause of 10 periods, so a kept window can consist of filled values alone. The warning gives the number of the kept windows with more than `warn_bridged_fraction_above` of their values filled and the number of the kept windows that hold no recorded value. A `gap_factor` that is shorter than a window keeps the windows that consist of filled values out.

**`... were dropped (...). ... Change the threshold of this warning with Evaluation(warn_retained_window_fraction_below=...)`** The call dropped windows, and fewer than the share `Evaluation(warn_retained_window_fraction_below=...)` of them are left (0.5 by default). Above that share the call writes the same message to the log as a line. The call counts the dropped windows once, where it plans its rows. The message gives the number of the dropped windows of each stream with its cause. A continuous stream drops a window with a hole, a pause longer than `gap_factor` sample periods. For a hole the message gives the most frequent pause and the longest one. It names the setting that fills the most frequent pause and the number of the windows that this setting keeps. That setting is `'linear'` with a `gap_factor` half a period above the most frequent pause. The longest pause shows how many values in a row a larger `gap_factor` would create. A window that reaches outside the recording of a stream is counted apart. No interpolation brings it back. A spike stream drops a window without a spike. `{'drop_empty_windows': False}` in its settings keeps silent windows. A categorical stream drops a window without a label and a window with labels in less than `min_coverage_fraction` of its slots. The message names a lower `min_coverage_fraction` for the second kind only, because no value keeps a window without a label. The message also gives the kept windows that reach across a missing sample under a larger `gap_factor`, and the values that an interpolation reads between samples. The message writes each setting as an argument of the record of its signal, as in `nmi.Continuous(y, interpolation_method='linear', gap_factor=2.5)`. The estimate describes the kept windows only. Every result reports their share (`retained_window_fraction`), a rigorous result included. For a quantity over time the message counts rows ([USING.md](USING.md#calling-them)). It adds that a filled row changes a quantity over time. In a test with 5 % of the samples filled by a line, storage rose by up to 0.03 bits and transfer entropy fell by up to 16 %. Under `Preprocessing(time_transform=...)` the filter also drops the rows that it computes from a missing row. The count of the remedy is then an estimate, and the message says "keeps about".

**`Blocked split may leak raw samples between train and test`** The gap around each test block is shorter than the stretch that one row covers, so rows on either side of a boundary share raw samples. The rows can be the windows of a processor, the rows that a named quantity cuts by offset or the histories of transfer entropy. Each kind records how far apart its rows start and how much one row covers. Raise `Split(split_gap_fraction=...)` to the value that the message gives.

**`Random split of rows that share samples`** `Split(split_method='random')` drew the held-out rows one by one from rows that overlap in time, so each held-out row lies among training rows that share most of its samples. An encoder that responds to a pattern wherever it lies in a row treats those rows as copies of the held-out one. Recurrent encoders and CNNs that average over positions behave this way. Their held-out curve then cannot separate fitting the training rows from learning the dependence. The curve keeps rising as the network overfits, the library picks a late epoch, and the value there is too high. An encoder that takes each position of a row on its own treats a row shifted by one step as a different input and is less exposed. The default MLP is such an encoder. Use the default `Split(split_method='blocked')`. It holds out contiguous blocks with a gap around each block.

**`Blocked split parameters produced an invalid configuration`** The requested blocks do not fit the dataset, so the split fell back to a random split. A random split leaks between neighbouring windows of a time series. Reduce `n_test_blocks` or use more data.

**`SpikeWindowDataset: max_spikes_per_window cap applied`** Spikes beyond the cap are dropped in each window. Shorten the window or raise the cap if the dropped spikes matter.

**`Spike tensor allocation dominated by burst`** The peak count of one neuron sets the width of the tensor for every neuron, so the unused width costs memory. `drop_bursty_neurons=True` leaves such neurons out.

---

## Bias correction

**`gamma=...: the smallest data subset has ... samples. Below about ... the held-out partition of a chunk cannot fill one evaluation batch`** Noise can dominate the values of the deep rungs, because their chunks are too small to evaluate reliably. The fit leaves out the rungs whose held-out curves do not resolve (see the entry on rungs that did not resolve, below). The rungs that do resolve can still be noisy. A straight line through noisy rungs still looks straight. Use a smaller `n_chunks` or more data. `Rigorous(warn_chunk_rows_below=...)` moves the point at which this message fires.

**`... of ... rungs of the gamma ladder produced nothing`** Either the networks behind those rungs learned nothing that generalises (the rung is 0), or a network behind a rung failed to train or a term of a difference failed on its chunk (the rung is NaN, as in the [Amplification](#amplification) entry on repeats left out). Otherwise a rung of a difference quantity keeps its signed measured value, even a negative one. The fit leaves these rungs out like failed chunks and counts them in the `n_zero_chunks` column of `repeats`. The message gives the count at each $\gamma$.

**`... of ... rungs of the gamma ladder did not resolve`** The held-out curves of the networks behind those rungs do not rise clearly above their own noise (the entry on such curves above), so their values say nothing about the dependence. If they entered the fit, they would pass its checks, because noise hides curvature. The fit therefore leaves them out and counts them in the `n_unresolved_chunks` column of `repeats`. A rung of a difference quantity is left out when its joint term does not resolve. The joint term contains every variable that the other terms contain, while a smaller term can come out as nothing because it is zero. The message gives the count at each $\gamma$.

**`...at gamma=... the rungs left out make up max_failed_fraction=... or more of the rungs, so the fit leaves out those values of gamma as well`** The rungs left out at these values of $\gamma$ produced nothing or did not resolve. The chunks there are likely too small to estimate the quantity. The rungs that remain come from the networks that happened to learn, so they would tilt the line. The fit therefore leaves out these values of $\gamma$ with all their rungs. With fewer than `min_fit_points` values of $\gamma$ left, the fit is unreliable. Use a smaller `n_chunks` or more data.

**`...every rung of the gamma ladder produced nothing`**, **`...no value of gamma is left`**, **`...only gamma=... has rungs left`** A line needs two values of $\gamma$. The fit reports 0 when every rung produced nothing, because then no network learned anything at any chunk size. It reports NaN when no value of $\gamma$ is left for another reason, because nothing then shows that the dependence is 0. It also reports NaN when only one value of $\gamma$ is left. Either way, `is_reliable` is `False`. Use a smaller `n_chunks`, more data or more training. With no rung left, the data may contain no dependence at all. `permutation=True` on a single estimate tests this.

Every message of a fit begins with the configuration and repeat that the fit is about. That beginning is `Fit for` and the values of the grid, or `Fit for this call` when the call has no grid. The fit of a quantity of several terms, such as conditional MI with `rigorous=True`, reads the combined value of each rung.

**`...the linear region is too small after pruning`** The fit draws its line through the rungs of the values of gamma that it keeps after it leaves out the curved end of the ladder. A line needs two rungs. With fewer, the fit uses every value of gamma that is left, and `is_reliable` is `False`. Use a smaller `n_chunks` or more data.

**`...the fit is unreliable, because it uses fewer values of gamma than min_fit_points=...`** `is_reliable` is `False` because the fit has fewer values of gamma than `min_fit_points`. Widen `n_chunks`, or lower `min_fit_points` and accept a weaker fit.

**`...the fit is unreliable. No linear region was found`** Enough rungs remain, but they never met the curvature criterion. The fit uses them without the linearity that it assumes, so its intercept cannot be trusted.

**`...the fit depends strongly on the full data`** Leaving out the rungs at $\gamma = 1$ moves the intercept by more than `Rigorous(warn_leverage_above=...)` of its value, because the extrapolation depends heavily on the point from the full data. `is_reliable` is `False`.

---

## Preprocessing and the data check

`Preprocessing(channel_transform=..., time_transform=...)` transforms each continuous stream before rows are built from it. Every call also checks its streams first ([USING.md](USING.md#preprocessing-the-streams)). The check changes nothing and warns about anything that needs attention. Its report is logged at the info level (`Data check for ...`, under [Informational messages](#informational-messages)).

**`The signal ... has non-finite values (NaN or infinite) in channel(s) ...`** Every network that receives a NaN or an infinite value produces NaN, so the call fails or reports nothing. A stream that a continuous or categorical processor handles is refused before this point, so this message catches arrays passed in already processed. Remove or fill the values before the call.

**`The signal ... has constant channel(s) ...`** A constant channel carries no information. The transforms leave it unscaled. Drop it before the call, especially before `channel_transform='zca'`, because ZCA has no direction along which to sphere it.

**`The channels of the signal ... have a typical scale of ..., more than a factor of ... from unit scale`**, **`The channels of the signal ... have a typical mean of ..., more than ... from zero`** The encoders leave this stream as it is, as they do under `Model(use_input_scaling=False)` and under a custom critic that does not take the setting. The median standard deviation of its channels lies more than a factor of `Preprocessing(warn_scale_factor_above=...)` from 1 in either direction, or their median mean lies further than that from zero. The networks start from weights sized for inputs near zero and of unit scale, so their estimate depends on units. The same dependence can give a value close to its true value at unit scale and close to 0 far from it. The default `Model(use_input_scaling=True)` centres and scales each channel of a continuous stream inside the network. `Preprocessing(channel_transform='std')` does the same before the rows are built. Neither changes any quantity. The check does not fire when a channel transform is set.

**`The standard deviations of the channels of ... span a factor of ..., more than Preprocessing(warn_scale_spread_above=...)`** When the encoders leave the channels as they are (`Model(use_input_scaling=False)`), the loudest channels dominate what the networks receive. The estimate can then miss information that the quiet channels carry. The default `Model(use_input_scaling=True)` brings each channel of a continuous stream to unit scale and so gives every channel the same weight. This is right when the scales differ only in units, as for variables recorded in different units. A channel can also be quiet because it carries little, like a neuron that rarely fires or an electrode that picks up only noise. Scaling then raises its noise to the level of the signal, so the network needs more rows to learn to ignore it. The two cases look the same to the check, so the message describes both. When the encoders scale the stream, the message names `Model(use_input_scaling=False)` as the setting that keeps the relative scales of the channels. Dividing the stream by one number before the call (such as its overall standard deviation) then brings it near unit scale.

**`... of the signal ... lie more than Preprocessing(warn_offset_above=...) of their standard deviations from zero`** The networks process their rows in single precision (about seven significant digits). For a channel whose mean is many standard deviations from zero, few of these digits are left for its variation, although the variation is where the information is. No scaling inside a network can recover them. Subtract the mean of each channel before the call, while the data are still in double precision, or set `Preprocessing(channel_transform='std')` to centre each channel before the rows are built. Data stored in single precision with such an offset have already lost these digits.

**`In ... of ..., more than Preprocessing(warn_constant_fraction_above=...) of the values are one repeated value`** Some channels of a stream that the encoder scales channel by channel consist mostly of one value. Padded or sparse rows look like this, for example spike rows built by hand, sparse counts or the padding of a window with few events. Scaling moves the repeated value away from 0, where an encoder may take it for an event. Scaling also raises a channel that is quiet because it carries little to the level of the others. The rows of a record of spikes (`nmi.Spikes`) are instead divided by one number for the whole stream, so the padding stays at 0 and quiet neurons stay quiet. `Model(use_input_scaling=False)` leaves the rows as they are.

**`... of the signal ... have heavy tails`** In these channels, the standard deviation exceeds `Preprocessing(warn_heavy_tail_above=...)` interquartile ranges, as it does for lognormal values. The extreme values set the standard deviation, so dividing by it squeezes most values of such a channel close together. `Preprocessing(channel_transform='copula')` maps each channel through its ranks to a normal distribution before the rows are built. This leaves every quantity unchanged. The entry above covers channels that are mostly one repeated value.

**`The rows of the spike signal ... have a typical scale of ..., more than a factor of ... from unit scale`** The rows of a spike signal come from its record, after any preprocessing. Here the encoders leave them as they are (`Model(use_input_scaling=False)`). The typical standard deviation of the rows lies more than a factor of `Preprocessing(warn_scale_factor_above=...)` from 1 in either direction. Spike times within a window are small numbers in seconds. Binned counts divided by the bin width (`convert_counts_to_rates`) are rates in the hundreds or thousands at fine bins. At such scales a clear dependence can come out as 0. The default `Model(use_input_scaling=True)` divides the rows by one number for the whole stream.

**`Preprocessing(time_transform=...) filters each channel by its own past, which changes what ... measures`** Filtering each process invertibly by its own past leaves the rate quantities unchanged in the limit of long windows (`mi_rate`, `transfer_entropy`, `conditional_transfer_entropy`, `directed_information_rate`, `instantaneous_exchange`). It changes every other quantity, because the information between the whitened streams is not the information between the original ones. Use it with another quantity only when that is the quantity that you want.

**`Preprocessing leaves ..., a ... signal, as it is`** A record of spikes or of labels has no continuous values to transform. The settings of its record set the values of its rows (`bin_size` and `convert_counts_to_rates` for spikes, `encoding` for labels). For spikes, the default `Model(use_input_scaling=True)` divides the rows that an encoder receives by one number for the whole signal.

**`Preprocessing(time_transform=...) leaves ... as it is in time`** The stream came as rows that were already built (three or more dimensions), so there is no single series to filter. It still takes the channel transform. Pass the series instead, so that the window of the call or a named quantity builds the rows.

**`Preprocessing applies ..., a transform of your own`** The library cannot check what a transform of your own does to the information in a stream. An invertible transform keeps the information, but one that drops, merges or clips values does not. The built-in transforms are invertible, apart from `PCA` with fewer components than channels.

**`PCA keeps ... of the ... components of ..., those of largest variance`** The kept components are the directions of largest variance, but the information need not lie in them. A shared signal that lies under larger private ones, as in field potentials, is cut first. `n_components=None` keeps every component. The transform is then a rotation and leaves every quantity unchanged.

---

## Data shape and type

**`The first inter-sample interval (...) differs from the median`** The first interval of the time vector differs from the median interval by more than the processor's `warn_period_deviation_above` of the median. The library uses the median period. Check the start of the recording.

**`The signal ... has a clock. The signal ... has none, so its window counts samples`** A clock puts a signal in time. Spike times have one. A record with `timestamps` or a `sample_rate` has one too. A signal without a clock counts its samples, so the windows of the two signals may cover different times. The message names the two signals. Give the signal without a clock `timestamps` or a `sample_rate`. A function over time stops in this case, because it puts every signal on one grid in time.

**`bin_size=... in ... is longer than ...`** A window shorter than the bin of a spike record holds one bin as wide as the window, so the spikes are counted in narrower bins than the record asks for. In a function over time the window is the shortest time step of the signals. A `window_size` of at least the `bin_size` keeps the bins of the record.

**`Unrecognised augmentation key(s) ... are ignored`** Training looks normal, but it never applies an augmentation whose key is not in the vocabulary. The message lists the valid keys. The cause is usually a typo.

**`encoder='...' received 4-D input`** The encoder flattens the spatial axes. Use `cnn2d` or a network of torchvision, such as `resnet18`, for image-shaped input.

**`The images are ...x.... The encoder resizes them to ...x... with a bilinear upsampling before the network ... of torchvision reads them`** A network of torchvision as the encoder reads images of 224 by 224 pixels. Images of another size are resized on the first forward pass. The upsampling adds no detail, so the pretrained features of very small images can be of lower quality.

**`Spatial augmentations ... require 4-D input`** The image augmentations are skipped because the batch is not image-shaped.

**`KSG assumes continuous values, and ... of ...'s values... tie with another row's`** KSG measures the information from the distances between neighbouring rows. Two rows that tie lie at distance zero. KSG breaks ties with noise drawn separately for each variable, so a tied group comes out of the ranks in a different order in each variable. A variable and an exact copy of it then no longer look alike. A conditional estimate given that copy comes out away from zero where the true value is 0. The empty slots of spike windows, spike counts and categories tie, so use the trained estimators on them. X, Y and Z are the variables of the estimate as KSG sees it, with Z the conditioning set of a conditional estimate. The message names the column whose values tie most. KSG warns when the share of tied rows in that column exceeds `Estimator('ksg', warn_tied_fraction_above=...)`.

**`The Gaussian estimator reads ... rows of ... dimensions, fewer than nmi.Estimator('gaussian', warn_rows_per_dimension_below=...) times the dimensions`** The estimator estimates the covariance of the rows from the rows. With few rows for the dimensions of a row its value comes out too high. A row of a window has the channels times the samples of the window as its dimensions. Use fewer channels, a shorter window or more data. `Estimator('gaussian', warn_rows_per_dimension_below=...)` sets the multiple.

**`The estimator '...' reads the covariance of the rows, and the rows of ... hold spike times padded to a common length`** A row of spike times holds the time of each spike since the start of its window and pads the empty slots with one value. The covariance of such rows describes no relation between the signals. `nmi.Spikes(data, bin_size=...)` gives rows of counts, whose covariance the estimator can read.

---

## Dimensionality

**`dimensionality() with critic='separable'`** A dot-product critic scores a pair by the inner product of its two embeddings. A nonlinear dependence then needs more dimensions than the shared structure has, so the reported dimension is too high. The default of the function is the hybrid critic.

**`Dimensionality: the curve of split(s) ... reached ... of its plateau only at the reference embedding_dim=...`** No fitted value below the reference reached the threshold, so the reported dimension equals the reference and bounds nothing below it. Training may have stopped short (raise `max_epochs`), the dimension may lie between the last grid value and the reference (pass `embedding_dims` closer to it), or the reference may be too small (pass a larger `reference_dim`).

**`Dimensionality: every network of split(s) ... failed to train`** Every fit of the split stopped with `TrainingError`. The split has no curve and no reported dimension, and the grid of the split is not stopped early.

**`Dimensionality: the views of split(s) ... share no information the estimator can find`** Every fit of the split ended at 0. With a plateau of 0, the split has no dimension to report and is left out of the median. Check that the two views are aligned and that training ran long enough to learn anything.

**`Dimensionality: the restarts at embedding_dim ... below the reported dimension differ by more than ...`** A restart can settle with fewer directions than its embedding allows and give a value that is too low. The curve uses the best restart at each value. When the restarts disagree this much below the reported dimension, the best one may also have settled short, so the reported dimension may be too high. Raise `n_restarts`.

**`Dimensionality: for split(s) ..., the best restart at the reported dimension reaches ... of the plateau, but at one of the next ... values of embedding_dim the best restart falls below that share again`** The curve is the running maximum of the best restarts, so a single restart that comes out too high at a small embedding size sets the reported dimension by itself. If the dimension is real, the values after it stay at the threshold. When one of the next `confirm_steps` values falls below it, the reported dimension may be too low. Raise `n_restarts` and check the curve with `result.plot()`.

**`Dimensionality: the reported dimension of split(s) ... is among the last ... values of the grid`** The grid ends before `confirm_steps` values in a row have reached the threshold from the reported dimension on. The values beyond it were not fitted, so nothing confirms that the curve stays at the threshold. Pass `embedding_dims` that reach further beyond the reported dimension.

**`Dimensionality: at the reference fit the held-out MI (...) falls short of the training MI of the same networks (...) by more than ...`** The check compares the median held-out value of the reference networks with their median training value. A held-out value far below the training value means that the data have few samples for the information that each dimension carries. The training value then keeps rising with the embedding size and pushes the reported dimension up. The reported dimension is still an upper bound. More data make it tighter.

**`Dimensionality: ... channels divide into only ... different pairs of halves`** With few channels, `channel_split_method='random'` cannot draw `n_channel_splits` different divisions of the channels into two halves. The call runs each possible division once, because a repeated division would count one split twice in the median and the spread. This is a warning when you set `n_channel_splits` yourself. With the default number of splits, the library logs the message at the info level instead.

**`... produced unequal halves`** The two halves of a split by `channel_split_method` or by `first_side_channels` differ in size. `use_shared_encoder=True` needs equal halves, so it is turned off for the run. This is a warning when you set `use_shared_encoder` yourself. When the library turns off the default of the function, it logs the message at the info level instead.

**`... was set for dimensionality(). Its two sides are two halves of the same recording`** An encoder setting for Y (`encoder_y`, `custom_encoder_y`, `hidden_dim_y`, `n_layers_y` or `embedding_dim_y`) was given. The run proceeds, but an encoder that differs between the halves makes the curve hard to interpret.

---

## Settings that had no effect

None of these messages reports an error. Each means that a setting had no effect, so the run did something other than what was asked.

**`A third stream W was given, but ... does not read it. A quantity of several terms, such as conditional MI, reads it.`** The quantity of the call has one term and reads no third stream. A quantity of several terms reads one: conditional MI, interaction information and conditional transfer entropy.

**`... is a list, so ... one hidden layer for each of its widths and ... not read ...`** A network that takes a list of widths has one hidden layer for each width, so it does not read its depth. The call set a depth that differs from the number of widths in the list of the same network. A call can name three such pairs: `hidden_dim` with `n_layers`, the widths of Y with `n_layers_y` and `hidden_dim_head` with `n_layers_head` (for `critic='hybrid'`). The encoder of Y takes the widths of X where `hidden_dim_y` is unset. The message names the list, the network that takes it and the depth that this network does not read. It ends with the call for that many hidden layers of one width. For example, `hidden_dim=[32]` with `n_layers=3` gives one hidden layer of width 32. The message then names `hidden_dim=32` and `n_layers=3` for three hidden layers of that width. For layers of different widths, pass a list with one width for each layer and no depth.

**`Settings of nmi.Spikes() given but not used: ...`** A record of spikes is read in one of two forms, and each form reads only some of the settings. With `bin_size`, `max_spikes_per_window`, `padding_value`, `drop_bursty_neurons` and `burst_factor` are not read, because the windows hold counts. Without `bin_size`, `convert_counts_to_rates` is not read, because the windows hold spike times. The message names the settings that were given with the other form and says which form reads them. A value that equals its default is not reported.

**`These settings have no effect in this call and are ignored: ...`** Each listed setting applies only with an encoder, a critic or a switch that this call does not use, and the message names it. The settings apply as follows:

- `kernel_size` applies to `'cnn'`, `'cnn2d'` and `'tcn'`.
- `use_bidirectional` applies to `'gru'` and `'lstm'`.
- `n_heads` applies to `'transformer'`.
- `use_pretrained_weights` applies to a network of torchvision, such as `'resnet18'`. With an encoder that has no weights to load the call stops instead.
- `use_pretrained_weights_y` and `freeze_encoder_y` apply to a Y side with an encoder of its own, set by `encoder_y` or `custom_encoder_y`. Any other Y side takes the switches of X.
- `use_spectral_norm`, `dropout` and `use_bias` apply to the MLP encoder and to the MLPs that the library builds around the encoders: the head of the hybrid critic, the network of the concat critic, the head of the branched encoder of a difference term, the head of a network of torchvision and the head of a frozen encoder.
- `norm_layer` applies to every built-in encoder and to the same MLPs.
- `dropout` also applies to the LRU, TCN and transformer encoders and to a GRU or LSTM of more than one layer.
- An MLP without a hidden layer (`n_layers=0` or `hidden_dim=[]`) is one linear layer. Of the MLP settings it reads only `use_bias`, so the message lists `use_spectral_norm`, `dropout`, `norm_layer`, `activation` and `use_linear_path` when no other network of the call reads them. The network of the concat critic follows the same rule, because it is built with `n_layers`. The head of the hybrid critic and the head of a difference term always have a hidden layer.
- Under `critic='concat'` no encoder is built, so the encoder settings (including those for Y) and `use_shared_encoder` do not apply.
- The head settings apply to `critic='hybrid'`, `mi_weight` applies to `use_variational=True` and the decoder settings apply to `use_decoder=True`.
- With `custom_critic`, the recipe builds the critic and takes only the architecture settings that it names. The other architecture settings are ignored. `use_variational` and `mi_weight` still apply, because the loss of the trainer is the KL term that the critic returns minus `mi_weight` times the MI term. `use_decoder=True` uses the embeddings that the recipe gives through `get_embeddings`.
- Of the `Output` settings, `return_rotated_embeddings` needs `return_embeddings` or `track_embeddings`, `rotate_each_epoch` needs both `track_embeddings` and `return_rotated_embeddings`, and `return_rotation_matrices` needs `return_rotated_embeddings`.
- `dimensionality()` sets `embedding_dim` itself.
- With `estimator='ksg'` nothing is trained, so every `Model`, `Training` and `Split` setting is listed.
- With `train_indices` and `test_indices`, the `Split` settings `mode`, `train_fraction`, `n_test_blocks` and `gap_fraction` have no effect.

A setting given explicitly at its default value does not count. A `sweep_grid` over a setting that has no effect is refused before any work, because every configuration would train the same networks.

**`use_random_window_offset=True has no effect here: no window cuts the signals`** The rows of the call cannot move, because no window cuts the signals (the rows were passed in already built). Shifting moves the rows that a window cuts from raw signals, in every mode except transfer entropy ([USING.md](USING.md#window-shifting)).

**`drop_empty_windows=True in ... has no effect here`** A quantity defined by time offsets keeps every bin of a spike signal, because dropping a bin would put two distant bins next to each other and change what an offset means. Silent stretches stay as silent rows. The warning appears only when a record sets `drop_empty_windows=True`, as in `nmi.Spikes(spikes, bin_size=0.01, drop_empty_windows=True)`.

**`panels includes 'embeddings' but this repeat holds no 'embedding_history_x'`** The animation drops its embedding panel. Set `Output(track_embeddings=...)` before the run to record the embeddings at every epoch.

---

## Performance

**`This call trains ..., more than ...(warn_networks_above=...)`** The call trains more networks than `warn_networks_above`, 100 by default. The number multiplies the configurations and repeats of the grid, the lags or pairs of the analysis, the terms of the quantity, the rungs of the gamma ladder of the rigorous correction and the runs of a permutation test. The call runs as asked. A call that is smaller in one of these trains fewer networks. A larger `warn_networks_above` leaves out the warning. An estimator that trains nothing, such as `'ksg'` or `'gaussian'`, adds no network to the count.

**`n_workers=... has no effect here`** The call trains one network, or computes one estimate with an estimator that trains nothing, and has nothing to run in parallel.

**`Running ... sequential tasks with dataset_device='...'`** Freed tensors can stay in the cache of an accelerator across many tasks. Use `Training(dataset_device='cpu')` for long sweeps.

**`encoding_method='full_trajectory' will produce a ...-dimensional input`** The input width of a window is the number of categories times the number of samples per window, so it grows quickly with the window. The call warns when the width exceeds the processor's `warn_encoding_width_above`. Use `'majority_vote'` or `'probability'` unless the time course within the window matters.

**`... of the ... labels of the kept windows of the signal ... are stamped far from the time of their slot`** A call reads a categorical signal as samples on a clock by default (`nmi.Categorical(reading_method='clock')`). A window then holds the labels of the samples that a continuous window with the same start holds. The call counts the labels of its kept windows that are stamped more than 0.8 slots before the time of their slot or more than 0.7 slots after it. A slot here is one label period long and at most as long as the window. The count leaves out a label when every other signal that is read on a clock holds a sample with the time stamp of the label at the place of its slot in the same window. Such a label is the label of the sample beside it, as when two channels of one device share their time stamps. On a clock a slot reads a label from 0.55 slots before its time to 0.45 slots after it. The stamps of a clock lie less than a quarter of a period off it. A label stamped farther away lies on no clock and can go into another window than the window that it is stamped in. Events and the labels of trials are such labels. `nmi.Categorical(..., reading_method='timestamps')` gives a window every label that is stamped inside it.

**`track_embeddings=...: storing embeddings for all ... samples at every epoch`** Storing every sample at every epoch takes a lot of memory. Pass a count to track only the first samples.

---

## Other

**`No dedicated decoder exists for encoder='...'`** With `use_decoder=True`, the encoder of a side has no decoder of its own. A custom encoder, a network of torchvision and `'deepsets'` are such encoders. The message names the class of a custom one. An MLP decoder rebuilds that side for the reconstruction loss, so the loss does not mirror the encoder. Each side's decoder follows the settings of its own side, and the Y side takes X's settings where its own (`encoder_y`, `hidden_dim_y`, `n_layers_y`) are unset.

**`... was raised ... times in this ... and shown once`** A rigorous ladder, a parallel grid or a loop of calls can raise the same warning or log message many times. The first message was shown when it happened. Later messages whose first sentence differed only in its numbers were counted rather than shown, and so were exact repeats. The count covers one call, one notebook cell or one `nmi.grouped_warnings()` block. The message quotes the start of the first message. This line comes through the same channel as the message that it counts. For a warning it is a warning of the same category, so a filter on that category also covers the count. For a log message it is a log line at the same level.

**`Lag on pre-processed data with shape .... Axis 0 counts windows`** The data were already windowed, so a lag of $n$ shifts by $n$ windows and therefore by $n$ times `step_size` samples. To lag in samples, pass the recording itself with a window of the call, as in `mi(x, y, window_size=..., lag=...)`.

**`Lag units of a ... signal are ambiguous without a sample_rate`** The lag is taken as a number of samples. With a `sample_rate`, as in `nmi.Continuous(data, sample_rate=...)`, it is in seconds.

**`MI never dropped below ...% of baseline`** No coding precision can be reported, because the MI never fell below the threshold at the levels of `corruption_levels`. Extend `corruption_levels` upward.

**`coding_precision(): MI goes negative from corruption_level=... onward`** Beyond its threshold, the function evaluates a critic trained on clean data on corrupted inputs. On these inputs the bound has no lower limit. The depth of the fall measures how badly the bound has broken down. The message reports it as a multiple of the baseline. These points are reported as 0 with their measured values kept in `estimate_raw`. The crossing of the threshold comes before them and is not affected.

**`use_bias=False was requested and ... carries an input-independent additive term`** A positional encoding or the biases inside a network of torchvision keep an all-zero input from embedding to zero, even when the bias terms of the encoder are removed.

**`... is frozen with random weights`** An encoder frozen by `Model(freeze_encoder=True)` keeps the weights that it was built with. Only the head on top of it learns from the data. An encoder of the library starts from random weights, so the estimate measures what a head can read from random features of the signal. `Model(use_pretrained_weights=True)` loads trained weights for a network of torchvision, such as `encoder='resnet18'`. For a network of torchvision the message says that its MLP head trains, with a channel adapter where the images need one. The message for Y names `encoder_y` and `use_pretrained_weights_y`. A frozen class of your own does not warn, because it can load its own weights when it is built.

**``use_bias=False applies to the embedding layers. ....__init__ does not accept a `use_bias` argument``** A custom encoder that cannot receive the setting keeps the bias terms in its layers. Accept `use_bias` in its `__init__` and pass it to the layers.

**`FFMpeg was not found and the animation is written with PillowWriter as a GIF`** Install ffmpeg to write MP4.

---

## A name that a place does not have

A call that writes a name in a place that does not have it stops with a `TypeError`. The place can be an argument of a function, a setting of a group or of a step, a setting of a stream, an option of an estimator or a key of a sweep grid. One rule writes the message for every such place (`neural_mi/places.py`). The message says where the library has the name, with the form to write:

```
mi() takes no `embedding_dim`. It is a setting of nmi.Model(), as in model=nmi.Model(embedding_dim=...).
```

A quantity of several terms is a function of its own, and the message names it, as in "mi() takes no `given`. nmi.conditional_mi() is the same quantity with `given`." When no place has the name, the message names the closest name of the library, as in "Did you mean `embedding_dim`?". Without a close name, it says that no part of the library has the name and where the names of the place are listed.

---

## Informational messages

These messages report what the library did. They are logged at the info level and shown with `verbose=True` or `nmi.set_verbosity('info')`. They need no action.


**`Data check: ... reach the estimator, ...`** This line is the part of the check that needs the rows. It is reported where the rows are counted and gives three numbers: how many rows reach the estimator, how many of them are held out (counted as the split counts them) and the typical scale of the rows of each variable where the rows are built at that point. The held-out rows are what `train_fraction` leaves, or the caller's `test_indices`. When there are fewer of them than one training batch, the line says so. The held-out curve determines the epoch at which the estimate is taken and shows whether the estimate is resolved. Its rows serve as each other's negatives, so its ceiling is the logarithm of their count. This ceiling lies below that of the training batch whose objective the curve follows, and the noise of the curve grows as the rows become fewer. A small held-out set costs the curve only where the curve then cannot be interpreted. Every warning about the curve names the count (the entries on the curve under [Training](#training)). More data or a lower `Split(train_fraction=...)` gives the curve more rows. The rigorous ladder prints the same line for its chunks and warns. With `estimator='ksg'`, nothing is held out.

**`Data check for ...`** Every call runs this check on its streams after any `Preprocessing` and before rows are built. For each stream, the check gives the channel count and the range of the channel scales. For a rate quantity on a series, it also gives the largest share of the variance of a channel that the channel's own past predicts linearly. This share comes from the autoregressive fit that `ARWhitening` uses, computed on the first `Preprocessing(check_rows_at_once=...)` rows. A share above `Preprocessing(warn_predictable_fraction_above=...)` means that the conditioning term is large and the rate is a small residual of it. The line then suggests `Preprocessing(time_transform='ar')`. This filter removes the term and leaves the rate unchanged. Spike-time and categorical streams are only named, because their processors build their rows. A stream whose encoder centres and scales it channel by channel is marked as such. The line then ends by naming `Model(use_input_scaling=False)` as the setting that turns this off.

**`A window of ... and a step of ... are ... and ... samples of the signal ...`** A window contains every sample whose time stamp falls inside it. A window that is not a whole number of samples therefore takes the next whole number of samples. The line gives that number for the stream that it names. Streams that are cut by their sample numbers round the step up in the same way. Streams on one grid in time keep the step as a duration. The line then says how far apart the windows start. A window of a continuous stream on the grid starts with the sample nearest to its start. The line gives the largest distance between the start of a window and its first sample. It also gives the smallest step that is a whole number of samples of every stream.

**`Dimensionality: the grid runs over embedding_dim 1 to ... because the reference fit has a participation ratio of ...`**, **`Dimensionality: the grid runs over ... values of embedding_dim from 1 to ... on a log scale`** The default grid ends at twice the participation ratio of the reference fit, because the ratio can fall below the true dimension. When it ends at 10 or below, the grid is every value from 1 to 10 without a message. When it ends at 20 or below, the grid is every value from 1 to 20. Beyond that, the grid is 10 values on a log scale up to its end. The reported dimension is then one of those values. Pass `embedding_dims` as a list or a range for a finer grid.

**`Dimensionality: the participation ratio of the reference fit (...) is close to its embedding_dim=...`** A reference may be too small to hold every shared direction when twice its participation ratio reaches 75% of its size. It is then fitted again once at 4 times the participation ratio. A `reference_dim` that you set is kept as given.

**`Dimensionality: the grid stopped at ... once ... consecutive values reached ...`** The default grid is fitted `confirm_steps` values at a time. That many values in a row at the threshold confirm the reported dimension against the plateau that the reference fit sets. Each split stops there and skips the values above, so its fits are the ones that a call with that split alone would make. Pass `embedding_dims` to fit every value.

**`Dimensionality: the curve of split(s) ... did not reach ... of its plateau by embedding_dim=...`** The default grid ended below the threshold. For these splits only, it is extended once with values on a log scale up to one below the reference. A curve that is still short of the threshold after the extension reports the reference as its dimension and raises the warning that the curve reached its plateau only at the reference ([Dimensionality](#dimensionality)).

**`CategoricalWindowDataset: input data has dtype ..., not an integer type`** The labels were mapped to consecutive integer codes in sorted order of the distinct values. Pass integer codes to choose the mapping yourself.

**`Excluding ... bursty neuron(s)`** The exclusion is active and leaves the listed neurons out of the estimate.

**`Training on ...`** The call named no device, so NeuralMI chose the device for its trainings as [USING.md](USING.md#speed-memory-and-logging) describes. The line names the device and the reason for the choice. Pass `device` to choose the device yourself.

**`Held-out MI evaluated on all ... rows in ... blocks of at most ... rows at every epoch, averaged`** The held-out subset (`test_eval_rows`) is larger than `max_eval_rows`, the largest number of rows that one evaluation may use. At every epoch, each block is evaluated on its own and the values are averaged, weighted by block size. The precision is then that of all the rows, while the InfoNCE ceiling is that of one block. Every epoch costs one evaluation per block. Raising `max_eval_rows` evaluates in fewer, larger blocks, at a memory cost that grows with the square of the block size.

**`Train-side MI evaluated on all ... rows in ... blocks of at most ... rows, averaged`** The training subset behind the reported estimate (`train_eval_rows`, or the per-epoch set of `track_train_mi`) is larger than `max_eval_rows`, the largest number of rows that one evaluation may use. Each block is evaluated on its own and the values are averaged, weighted by block size. The precision is then that of all the rows, while the InfoNCE ceiling is that of one block. Raising `max_eval_rows` evaluates in fewer, larger blocks, at a memory cost that grows with the square of the block size.

**`...=[] contains no width, so ... no hidden layer`** A list for `hidden_dim` gives one hidden layer for each width, so an empty list asks for no hidden layer. The MLP encoder is then one linear layer from the input to the embedding, as `n_layers=0` builds it. The message names the encoder that it applies to. `hidden_dim=[]` applies to the encoder of X and to the encoder of Y where Y has no widths of its own. `hidden_dim_y=[]` applies to the encoder of Y. The CNN, the CNN2D and the TCN need at least one width and refuse an empty list. The head of the hybrid critic needs a hidden layer, so `hidden_dim_head=[]` is refused too.

**`Large first embedding layer detected`** The first layer has more than `Model(warn_first_layer_parameters_above=...)` parameters because the flattened input is wide. With long windows and few samples, such a layer often overfits. Reduce `window_size` or `hidden_dim`. An encoder that handles the window axis itself (`cnn`, `gru`, `tcn`, `lru`) also helps. The only layer of an MLP that was built with `hidden_dim=[]` has `embedding_dim` outputs, so the message then names `embedding_dim`.

**`... spike times are not sorted`** The library sorts the spike times automatically, so the message is harmless.

**`save_best_model_path: this call trains several networks and saves every one of them`** The call saves every network under the path with its identifying labels added and records each path as `model_path`. Every file contains a whole network, so a large grid or a rigorous ladder can take a lot of disk space. To keep one model, rerun the configuration that you want on its own with this path ([USING.md](USING.md#saving-the-trained-networks)).

**`The network ... of torchvision expects ... channel(s). The images have .... A trainable 1x1 convolution maps the channels`** The encoder puts a trainable convolution before the network, so that the network can read the images. Its weights are not part of the pretrained network and train with the head, also when the network is frozen.

**`Each permutation reruns the whole call`** Every null trial repeats the full call with every configuration of the grid, so the test costs `n_permutations` times as much as the call.