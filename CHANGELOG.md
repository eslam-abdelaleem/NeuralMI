# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project adheres to [Semantic
Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0]

NeuralMI estimates mutual information and the quantities built from it in neural recordings with many channels. Its estimators train a neural network that maps each signal into a low-dimensional embedding and estimate the information in the embeddings. The number of samples that an estimate needs then depends on the latent structure of the data rather than on the number of channels. This is the first release of the library.

### Quantities and measurements

Each quantity has a function that returns a `Results` object. Every quantity except interaction information is the conditional mutual information $I(A;B \mid C)$ under its own choice of inputs and time offsets. Interaction information is the difference of two of them ([THEORY.md](reference/THEORY.md#interaction-information)).

- `active_information_storage` and `predictive_information` take one signal.
- `mi`, `cross_predictive_information`, `mi_rate`, `instantaneous_exchange`, `directed_information_rate` and `transfer_entropy` take two.
- `conditional_mi`, `conditional_transfer_entropy` and `interaction_information` take three.
- `custom_quantity` estimates any other quantity that is defined by time offsets.

Two measurements have functions of their own. `dimensionality()` estimates the MI at a series of embedding sizes and reports the smallest size whose curve reaches 95% of its plateau. `coding_precision()` trains a network on clean data and evaluates it on data that it rounds or jitters at a series of levels. The coding precision is the smallest level at which the MI falls below a set fraction of its value on the clean data.

### Signals

A signal is a plain array or one of three records: `nmi.Continuous` for continuous signals such as LFP, EEG or calcium, `nmi.Spikes` for spike trains and `nmi.Categorical` for discrete states. A record can carry its own clock. The window of the call (`window_size`) cuts every signal into rows on one grid in time, so signals with different clocks are analysed together.

### Estimators, encoders and critics

Four estimators train a network: InfoNCE (the default), SMILE, TUBA and NWJ. Two estimators train nothing. KSG estimates from nearest neighbours. The Gaussian estimator gives the information of a linear Gaussian relation.

Each side of a pair passes through an encoder. The encoders of the library are an MLP (the default), convolutional networks in one and two dimensions, a GRU, an LSTM, an LRU, a TCN, a transformer and a set encoder for spike times. Every classification network of torchvision is an encoder too and can load its pretrained weights. A class of your own can replace an encoder or the whole critic. The critic that scores the pairs of embeddings is separable (the default), hybrid or concat.

### Steps around an estimate

- `rigorous=True` corrects the finite-sample bias of an estimate. It splits the data into chunks of several sizes, estimates on each chunk and extrapolates the estimates to infinite data.
- `permutation=True` tests every row of the result against a null distribution. Each null trial reruns the call with the source shifted in time.
- `n_repeats` repeats an estimate.
- `sweep_grid` runs a call over a grid of settings.
- `n_workers` runs the independent tasks of a call in parallel. A seeded call makes the same random draws at any `n_workers`. An estimate can still change with the number of threads of each worker ([USING.md](reference/USING.md#workers-and-seeds)).

### Preparing the data

`nmi.Preprocessing` transforms each continuous signal before rows are built from it, with the transforms of `nmi.transforms`: `Standardize`, `ZCA`, `PCA`, `Copula` and `ARWhitening`. Nothing changes the data unless you ask for it. A check of the data reports how many rows reach the estimator.

### Data with a known answer

`nmi.generators` makes synthetic data with an exactly known MI or lag, so that you can check an analysis before you trust it on a recording. `LatentGaussian` gives the exact value of $I(A;B \mid C)$ for any choice of processes and time offsets, so every temporal quantity has a number to check against.

### Requirements

NeuralMI needs Python 3.11 or later and torch 2.4 or later. The test suite runs on Python 3.11, 3.12 and 3.13. One more run of the suite uses every dependency at its lowest allowed version. The extras `viz`, `vision`, `tutorials`, `docs` and `test` install optional packages ([README.md](README.md#installation)).

### Known limits

- InfoNCE cannot report more than the logarithm of the number of samples on which it is evaluated. SMILE has no such ceiling, but its variance is higher. The library warns when an estimate comes near its ceiling.
- The number of samples that an estimate needs grows roughly as $N \sim d^2/I$. Here $d$ is the number of latent dimensions that carry the shared information and $I$ is the information itself (tutorial 02).
- A difference quantity, such as conditional MI or transfer entropy, magnifies the relative error of its components. `result.dataframe` reports the factor as `error_amplification`.
- KSG comes out too low at large MI and in many dimensions. The Gaussian estimator comes out too low for a nonlinear relation.

# Development record

Everything below is the detailed change record kept on the development branch.
It is not part of the release notes.

## [Unreleased]

### Changed: The final cleaning of the tutorials, the pages and the files of the release

- The cleaning changes no code of the library and no number that a call returns.
- The five tutorials and the notebook of the README figures store the outputs of the code after the step F-178. The outputs before had come from 14 Dec 2026.
- The text of 27 cells of the tutorials changes. Most of the changed sentences did not fit what a cell shows or what another tutorial says. Others explain a warning that the text did not mention. Tutorial 05, for example, said that the hybrid critic runs about as fast as the separable one. Its cell prints 6 s for the separable critic and 17 s for the hybrid one.
- The legends of five figures of the tutorials 02 and 04 no longer cover the data. Code that nothing used is gone from tutorials 01 and 04 and from the notebook of the README figures.
- `reference/USING.md` said that the hybrid critic trains in about the time that the separable critic takes. It gives measured times for the three critics.
- The documentation site takes its authors from `pyproject.toml` and its copyright from `LICENSE`. `CITATION.cff` gives the library. Its first reference is the paper of the estimators. `MANIFEST.in`, `.gitignore` and the comments of two workflows no longer describe the development. The source distribution has the same entries.
- 40 files that are no programs were marked as executable. The mark is gone.
- The part "The final cleaning of 29 Dec 2026" of `plan/part2/7_audit_before_release.md` is the record. It lists the steps that are left before the release.

### The eight decisions of the owner (F-171 to F-178)

- The final check ended with eight questions for the owner. The owner agreed to all eight suggestions on 29 Dec 2026. The steps F-171 to F-178 carry them out. Each step has an entry below.
- The test suite is shorter again. The final check and these steps had added tests that check one repaired case or a rule that another test checks. They are gone.
- The part "The eight decisions of 29 Dec 2026" of `plan/part2/7_audit_before_release.md` is the record of these steps.

### Changed: A decoder rebuilds the scaled signal that its encoder reads (F-178)

- A decoder with linear outputs rebuilt the signal in its own unit. The loss of a signal with large values outweighed the information, so an estimate with `nmi.Model(use_decoder=True)` depended on the unit of the signal. With an exact value of 2.000 bits it was 1.904 bits for a signal and 1.270 bits for the same signal multiplied by 1000.
- The loss compares the linear outputs with the values behind the scaling of `use_input_scaling`. The estimate is 1.906 bits in both units.
- A decoder with `'sigmoid'` or `'softmax'` outputs still rebuilds the signal itself, because its outputs lie between 0 and 1. These calls, calls with `use_input_scaling=False` and calls without decoders give the same numbers as before.

### Changed: `dimensionality()` reports no dimension when its reference networks found nothing (F-177)

- On channels that share nothing, the call warned that its networks found nothing and reported a dimension anyway. Six recordings of noise gave 1, 64, 4, 64, 2 and 64.
- A split has no dimension when no reference network has a held-out curve that rises clearly above its own noise. Its grid is not extended. `dimension_at_most` is None when no split has a dimension.

### Changed: Each half of the channels has an encoder of its own in `dimensionality(x)` (F-176)

- Without `y`, one encoder read both halves of the channels unless the call named another choice. With 8 channels that read one, two or three factors, the reported dimension was the number of factors in 4 of 6 recordings and one more in the other 2.
- The default of `use_shared_encoder` is False in this function as well. The reported dimension is the number of factors in all 6 recordings. `nmi.Model(use_shared_encoder=True)` gives both halves one encoder.
- The lagged split keeps one encoder by default, because both of its sides have the same channels.
- In a grid over `critic`, a critic that the call gave beside the grid still chose the normalisation of every configuration, although the call says that it ignores this critic. Each configuration has its own default after the step.

### Fixed: A variational hybrid critic starts at random (F-175)

- `nmi.Model(critic='hybrid', use_variational=True)` gave 0 bits for any data. The last layer of the network that scores the pairs started at zero. The KL term then moved the embeddings to noise before the information had a gradient.
- This critic keeps its random start. The means of five seeds are 0.34, 1.43 and 3.81 bits for exact values of 0.4, 1.5 and 4.0 bits. A call that sets `use_zero_start` beside it names the setting as one without an effect.

### Changed: The ± of a corrected estimate is the prediction interval of its fit (F-174)

- The summary and the figures of a call with `rigorous=True` showed the half-width of the confidence interval of the line. In 720 recordings of three kinds this interval of 68 % contained the exact value in 41 %, 53 % and 41 % of the recordings. The prediction interval contained it in 68 %, 73 % and 70 %.
- The summary, every figure and the warning about an estimate within its error of 0 use the prediction interval.
- `dataframe` has the column `estimate_prediction_error`. A transfer entropy in both directions has `estimate_reverse_prediction_error` in `dataframe` and in `repeats`. `estimate_error` stays.
- The matrix of a corrected transfer entropy between the channels of two signals had the ± of a reverse direction in some of its cells with `both_directions=True`. It stopped with an IndexError when the two signals had different numbers of channels. Each cell has the ± of its own pair.

### Fixed: A sample of `LatentGaussian` has random numbers of its own (F-173)

- `LatentGaussian.sample` drew the same random numbers as the matrices of the model. Over many seeds the first value of a slow latent had a mean of 0.41 standard deviations in place of 0.
- The sample draws from a stream of its own. The data of each seeded call of `sample`, `generate_shared_latent_gaussian` and `generate_lagged_pair` change. The exact values stay the same.
- The data of the tutorials 03, 04 and 05 change. Six statements of these tutorials described results that the new data do not show in every case. They are reworded.

### Changed: Each level of `coding_precision()` draws its own noise (F-172)

- With `corruption_method='noise'`, the value of a level depended on the other levels of `corruption_levels`. The value at the level 1.5 was between 0.995 and 1.009 bits in four lists.
- The noise of a level comes from the seed of the call, the repeat and the level. The value is the same in every list.

### Fixed: A permutation test of a corrected estimate gives a p-value (F-171)

- `nmi.mi(x, y, rigorous=True, permutation=True)` gave no p-value with a network. The networks of a trial find nothing, so the correction left out all of their rungs and the trial had no value.
- A trial without a rung counts as 0 bits, as a trial without the correction does. A trial of several repeats counts as 0 when no repeat has a rung. Otherwise its value is the mean over the repeats with a value, as for the observed estimate. Two recordings with 0.5 bits have a p-value of 0.143 with six trials, the smallest possible value.

### The final check of the whole library (F-140 to F-170)

- The owner asked on 28 Dec 2026 for a last check of the library before the push. 16 agents read the package and its pages. 13 agents tested the repaired library, six of them against answers of their own. Two agents reviewed the repairs of the second round. They reported 374 findings.
- The steps F-140 to F-170 repair the findings that a written rule settles. Each step has an entry below. The entries call the round of the 16 agents "the first round" and the round of the 13 agents "the second round".
- The part "The final check of 28 Dec 2026" of `plan/part2/7_audit_before_release.md` is the record of the check. It has the findings, the eight questions that wait for the owner, and the checks that ran after the steps.

### Fixed: An encoder of two signals scales each of them by itself (F-170)

- A quantity over time can give one encoder two signals. `nmi.conditional_transfer_entropy(source=x, target=y, given=w)` gives it the past of the target and the past of W. With a continuous target and spike counts as W, the encoder left both as they were, so the estimate depended on the unit of the target. A target in volts has values near 0, and the network did not see it. The exact value of the example is 1.161 bits. With the target multiplied by 100,000 the network gave 0.000 bits and no message.
- The plan of the rows names the kind and the number of channels of each signal in a group of several signals (`data/offsets.plan_by_offsets`).
- `ChannelScaling` takes the statistics of each signal from its own channels. A group with one signal is scaled as before.
- The kind `'mixed'` is gone from `SCALING_OF_KIND`, and so is a branch of `side_scaling` that no call reached.
- The session ran 116 calls on the code before and after the step, with eight kinds of networks, such as `critic='hybrid'` and `encoder='deepsets'`. The 12 calls with one signal in each group and the 7 calls with `Model(use_input_scaling=False)` give the same numbers. So do 24 of the 27 other calls that join two continuous signals. The three others use `encoder='deepsets'`. This encoder divides a signal by one number, so two signals have two numbers after the step. The estimates of the calls with spike counts beside another signal change. The largest change of an estimate with the unit of a signal was 0.47 bits before the step and is 0.0001 bits after it. In the example above the network gave 1.125, 0.998 and 0.000 bits for the target multiplied by 1, 1000 and 100,000. It gives 1.123 bits for each of them.

### Fixed: The log counts the networks that are saved, and a path behind a file is refused with the reason (F-169)

- The log said that a call saves every network when the grid of `save_best_model_path` gives None for one of them. `result.save('file/x')` stopped with a `FileExistsError` of Python where `file` is a file and no folder.
- The line of the log counts the networks that have a path. It leaves out the trials of a permutation test. A call that saves one network does not write the line.
- `places.refuse_unwritable` checks the folder of `result.save`, of `to_json`, of `animate` and of `save_best_model_path`. A path that is no text and no path of Python is refused as well.
- No estimate changes.

### Fixed: Five messages give the right reason (F-168)

- Five messages gave a wrong reason or a claim that is not always true. A window that the last pause of a recording cuts was counted among the windows that reach outside the recording, so the message did not name the interpolation that keeps it. A call on a GPU said that `warn_sequential_networks_above` has no effect and then warned because of it. A held-out curve that fell after its first epoch was called still rising when a smoothing of 0 leaves no noise to compare with. The message about a concat critic without a hidden layer said that the estimate is 0 for any data. SMILE with a small `clip` gave 0.011 bits. The refusal of a smoothing function printed a Series of pandas over several lines.
- A window reaches outside the recording when its time does, or when it starts after the last pause and the recording ends before the window is full. Every other window that lacks a sample meets a pause.
- The check of the settings without an effect knows the device that the call uses.
- A curve still rises only when its last value lies above the value with which it is compared.
- The message says that an estimate of 0 of such a critic says nothing about the data.
- The refusal of a smoothing function gives the returned values as a list.
- No estimate changes. In 1,560 calls of `create_dataset`, 104 messages changed. All of them count windows that the last pause of a signal cuts.

### Fixed: A message names the signal, the setting and the function that the user wrote (F-167)

- The messages of five places named something else than the user wrote. For the reverse direction of a transfer entropy, KSG warned about ties in `source` when the values of `target` tie. `extract_embeddings()` named the wrong signals of a training with a transform when the quantity reads its signals over time. The refusal of a function that no worker can import named `gap_factor` in place of `interpolation_method`. Two generators refused a wrong value in the name of `LatentGaussian`. A function over time advised the user to pass both signals as rows, but it reads only series.
- A plan of rows knows the signals that each part of a row comes from (`RowPlan.signals`). The warning of KSG, the record of a saved network and the message of `extract_embeddings()` read the names from it.
- The record of what a signal loses has the setting under its name, `interpolation_method`.
- A generator that uses `LatentGaussian` refuses a value in its own name.
- A function over time that gets rows says that it builds its rows from series.
- `transforms.py` says in one function which signals a transform changes.
- No estimate changes.

### Fixed: A figure keeps the layout of the user and finds every known value (F-166)

- `result.plot()` of a heatmap or of a matrix of pairs stopped with a `RuntimeError` when the user had switched on `figure.constrained_layout.use` in matplotlib. The library then fitted a figure that has a layout of its own. A repair of the second round had caused this for `show=False`. `compare(true_value=...)` drew the line of the known value and also warned that it draws none, because each curve searched only its own values. `plot(true_value=[8, 4])` found no place on an axis of lists of widths, because the table contains tuples.
- `visualize.plot.fit_layout` fits a figure only when the figure has no layout of its own. Every figure of the library calls it.
- A known value is searched among the values of all curves on the axis. `compare()` draws its line once.
- A list and a tuple with the same values are one value of an axis.
- No estimate changes. The content of 268 figures is the same before and after the step.

### Fixed: A custom critic trains as its author wrote it, and a missing embedding has one explanation (F-165)

- The library asks a custom critic for its embeddings before the training, because it records their spectrum afterwards. PyTorch gives a layer without a fixed input size its first weights when it first reads data. A critic with such layers therefore drew its weights in this look. Its estimate changed from 1.5704 to 1.5773 bits with one seed. A critic whose encoders return no vector for each row stopped after its whole training. `extract_embeddings()` named the form of the rows, or stopped with an `AttributeError`, for a saved critic that gives no embeddings.
- The look before the training reads a copy of a critic whose layers have no weights yet.
- A critic whose encoders cannot read the rows, or return no vector for each row, trains without embeddings. The log says why.
- A call that needs the embeddings and `extract_embeddings()` refuse such a critic with one text that gives the reason.
- The critic with such layers gives 1.5704 bits with one seed and 1.5487 bits with a second, as it did before the look existed.

### Fixed: The first row of `coding_precision()` is the reported estimate (F-164)

- The row of the level 0 had the raw training MI of the network in place of the reported estimate. For two independent signals the table and the figure showed 0.005 bits at the level 0 beside a baseline of 0 bits. A repair of the second round had caused this. The warning about a negative MI had two smaller faults. It gave a shallow fall as "0.0 times the MI on the clean data". It also spoke of a lower bound for SMILE.
- The row of the level 0 reports the estimate of the network. Its `estimate_raw` is the measured value only where this value lies below 0, as at every other level.
- The warning gives the depth of the fall with two digits, such as 0.046. It says that the value of the estimator has no lower limit on inputs that the critic was not trained for.
- In 24 calls with rounding and with noise, three rows of the level 0 changed. They were 0.0051 bits, 0.0051 bits and 0.0036 nats before the step and are 0 after it. No other number of these calls changed.

### Fixed: An estimator of the covariance warns about labels, and three small points of the last user (F-163)

- The Gaussian estimator read labels without a message. Two copies of three equally frequent labels share 1.58 bits. In 3000 samples the estimator gave 39.4 bits for them. A copy that keeps 90 % of the labels and draws the others at random gave 2.50 bits in place of 1.16. The estimator already warned about padded spike times. They are the other kind of rows whose covariance does not give the information. KSG warned about the ties of the same labels. Three smaller points came from the user who worked through the pages and the notebooks.
- `report.warn_covariance_rows` takes the place of `warn_padded_times`. It warns about padded spike times in any signal and about labels as X or as Y. Labels as the condition of a conditional quantity give no warning, because the estimator then compares the rows within each label.
- `animate(path=...)` creates the folder of its file, as `save`, `to_json` and `save_best_model_path` do.
- `dimensionality()` compares the held-out MI of its reference networks with their training MI only for a split that has a resolved reference curve. The check of every other network leaves out an unresolved curve in the same way.
- A percentage of 100 is written as 100%. It was written as 1e+02%.
- The notebook `02_Your_First_Number.ipynb` called each value of $\gamma$ a rung. It says that the estimate on one chunk is a rung, and `reference/USING.md` says so where the word first comes.
- No estimate changes.

### Fixed: The figures over a grid and the summary follow the names and the lines of the rest of the library (F-162)

- Two points had been noted as open during this check. The first are the arguments `param_col`, `param_x`, `param_y` and `param_cols` of the three figures over a grid. The second is the summary. It prints what `rigorous=True` gives, but it printed nothing of `permutation=True`. Two users of this check noted its absence.
- The four arguments are `setting_col`, `setting_x`, `setting_y` and `setting_cols`.
- `result.summary()` names `permutation=True` beside the function of the call. It prints the p-value, or the smallest and the largest p-value of several rows.
- The page says that `train_minus_held_out` compares two epochs when `peak_fraction` is below 1.
- `reference/THEORY.md` and `reference/USING.md` say what one encoder for both halves means for the dimension that `dimensionality(x)` reports.
- Three texts of the package say "settings" in place of "hyperparameters".
- In a test with 8 channels that read one, two or three factors with random weights, the reported dimension was the number of factors in 4 of 6 recordings with one encoder and one more in the other 2. With an encoder for each half it was the number of factors in all 6. No number of the library changed.

### Fixed: Three results of a network come with their reason (F-161)

- Two warnings and two pages called every held-out value a lower bound on the information. A value of SMILE can lie above the information. A concat critic without a hidden layer gives 0 for any data, but the call said that more data may help. A training of two epochs that still rose had no message.
- The record of an estimator says whether its value on new rows is a lower bound (`EstimatorSpec.is_lower_bound`). The warning about a held-out value that falls short of the estimate reads it.
- The pages say that a value of SMILE can lie above the information. They give the numbers of a test.
- A concat critic without a hidden layer warns and says why its estimate is 0.
- A training of two epochs whose second value lies above the first is diagnosed `'still_rising'`. The message says that two epochs do not show the noise of the curve.
- On 200 samples of 600 rows with 20 channels, the exact scores give 7.61 bits with SMILE for 7 bits and 11.37 bits for 10 bits. InfoNCE gives 6.26 and 7.86 bits. TUBA and NWJ give 7.01 and 10.03 bits. No estimate changed.

### Fixed: The pages say what a fit, a block shuffle and a default give (F-160)

- Some sentences of the pages claimed more or less than the code does. Two of them concern numbers that a user would trust. The interval of the rigorous correction describes the fitted line and not the scatter of the estimate. A block shuffle removes the slow structure of X across its blocks.
- `reference/THEORY.md` says how often the interval contained the exact value in a test, and why.
- It says what a block shuffle keeps and removes and gives the numbers of a test.
- `reference/USING.md` says that `result.best` averages over the repeats that produced a value.
- `reference/PARAMETERS.md` says that the best restart stops the grid of `dimensionality()`.
- The other sentences name the Gaussian estimator beside KSG and the three values of each number of chunks.
- The session measured the interval on 720 recordings with an exact value. The 68% interval contained it in 41, 53 and 41 of 100 recordings of three cases. The prediction interval did so in 68, 73 and 70 of them.

### Fixed: A rounding of the computer decides no p-value and no bin (F-159)

- Two results depended on the last digits of a number. A trial of a permutation test that equals the observed value counted as smaller when its sums were added in another order. A spike time in whole milliseconds that lies on the edge of a bin of `coding_precision()` went to the bin below, because the rows have 32 bits.
- A trial counts when it lies at or above the observed value or equals it up to the share `ROUNDING`. The library compares two numbers with this share everywhere (`grid.same_number`).
- The bins of `coding_precision()` allow the distance to an edge that the bins of spike counts allow.
- A spike whose bin has its centre at the value of an empty slot is stored next to it.
- The call warns when a transform of `Preprocessing` changed the units of its levels.
- The p-value of 60 pairs of rare events with the Gaussian estimator was too small in 33 pairs before the step, by up to 0.70, and equals the exact one in all of them after it. A recording in whole milliseconds gave a coding precision of 0.002 s in seconds and of 8 ms in milliseconds. It gives 8 ms in both units after the step. Of 200,000 values that are spread evenly none changed its bin.

### Fixed: A call with workers stops when no worker can import a class of the caller (F-158)

- `n_workers` above 1 with a class or a function that a notebook defines made the call hang. Each worker failed to find the name, ended and was replaced by a new one. A class inside a function stopped the same call with an error of Python that named no setting.
- `parallel.refuse_what_no_worker_can_import` asks one worker for every class and every function of the caller in the tasks, before the first task runs. The call stops when the worker does not find one. The message names it, its setting and the two remedies.
- A call without a class of the caller does the same as before. A call that hung stops after about 3 s.

### Fixed: The names and the paths of the files of a call have one home (F-157)

- A call wrote its files by two rules. A network got a new name when its path was a folder, and a result did not get the extension that its loader needs. A grid over the rows of a split made a file name that is longer than the system allows, so the call stopped after its first training. The log named files that do not exist when a grid gives several paths.
- `places.file_to_write` forms the path of every file that a call writes.
- A list whose text is longer than 40 characters stands in a file name as the number of its values, as in `300-values`.
- The log names the paths of the grid when they are the names of the files, and the names with labels otherwise.
- A path that a grid gives twice gets a number at its second place.
- No estimate changes.

### Fixed: Images, labels beside them, classes of the caller and saved networks work as the pages say (F-156)

- Users who followed the pages met calls that stopped or gave wrong values. Labels beside images were refused. A saved network with a class of a script could not be loaded in another one. A custom critic with two encoders trained to its end and then stopped. `extract_embeddings()` gave wrong embeddings without a message for a network that a transform of `Preprocessing` had preceded.
- A record of labels can stand beside images. Each label then belongs to one image.
- A saved network keeps the name of a class of the caller. `extract_embeddings(..., model=nmi.Model(custom_encoder=...))` gives the class where Python cannot import it.
- A custom critic whose encoders do not read the rows as they are counts as one without embeddings. The library finds this out on two rows before the training.
- A custom augmentation that changes the form of its rows stops with the two forms.
- A saved network keeps the transforms of its signals, and `extract_embeddings()` warns about them and names the remedy.
- `build_critic` takes the class of the encoder from the settings alone.
- With each of the five transforms the embeddings differed by up to 4.9 from those of the call. With the remedy they differ by 0.

### Fixed: A message names the signal, the argument and the unit that the caller knows (F-155)

- Some messages were wrong in one detail or could not be understood by a first user. Some named `x` where the caller wrote `source`. Some gave a time of a recording in Unix seconds as 1.7e+09, so two different times read alike. Two messages with a long common beginning counted as one, so the second one was never shown.
- A window, a step or a lag that is no whole number of samples always warns, also when it is a part of one sample. The message says how a signal without a clock is counted.
- `transfer_entropy(x=...)` names `source`, and `conditional_mi(w=...)` names `given`. The other functions do the same for their arguments.
- KSG names the signals of the call in its warning about equal values.
- A signal of one value and a neuron without a spike give a warning.
- Two interpolations that keep the windows together are named together.
- A time has as many digits as the step of the windows needs (`grid.time_text`).
- Two messages count as one kind when their whole first sentences agree.
- `Training(warn_sequential_networks_above=...)` is named as unread when the data lie on the CPU.
- The checks of `custom_smoothing_fn`, of `hidden_dim=[]` with a network of torchvision and of two generators say what is true for the call.
- The warning about a negative MI of `coding_precision()` lists the levels and gives the depth with one decimal.
- No estimate changes.

### Fixed: A figure shows each row of its table and names its rows, its values and its line of code (F-154)

- Six cases of the figures did not show the table behind them. Two rows with one label became one bar. A setting with one value beside a swept one turned a curve into a heatmap. Long labels were cut at the edge. A known value on an axis of names stood at a wrong place. A warning of `animate()` named a line of Python and not the line of the caller.
- Each row of a bar plot has a position of its own.
- Only the settings with several values choose between a curve, a heatmap and bars.
- Every figure that the library makes is laid out so that its labels lie inside it.
- A known or an estimated value stands at the place of its value on an axis of names. A value that the axis does not have gives a warning and no line.
- `compare()` says which curve a keyword would overlay.
- The refusal of a keyword of a figure does not claim that no other part of the library has the name.
- A warning of a figure names the line of the caller.
- The labels of the bars of one example reached 143 pixels beyond the figure and lie 15 pixels inside it after the step. No table changed.

### Fixed: A result says what both directions and each repeat gave (F-153)

- A result left out four things that the pages promise or that its other direction has. The summary of a transfer entropy in both directions had no reliability of the reverse fit. A repeat of a quantity of several terms did not say how many windows it kept. The levels of `coding_precision()` had no measured value at the level 0. A mean over repeats that all found nothing had a spread of 0.
- The summary prints the error amplification, the half-width, the spread and the reliability of the reverse direction. `dataframe` has `n_reliable_repeats_reverse`, `estimate_reverse_raw_mean` and `estimate_reverse_std`.
- The rungs of a rigorous call have the window counts of the recording, and each repeat of a quantity of several terms has its own.
- A rigorous result with several rows prints how many of its fits are reliable.
- `row_step` and `row_span` of a quantity over time count time steps, as the page says of its settings.
- The baseline of `coding_precision()` keeps its measured value in `estimate_raw`.
- `estimate_std` is empty when no repeat of a network produced a value.
- The rungs of a rigorous call reported a share of 1.0 and no counts before the step. After it they report 0.118, 993 and 117 for the same recording. `estimate_raw` at the level 0 was 0 and is -0.000622, the value that `mi()` reports for the same network. No estimate changed.

### Fixed: The rows of a lag, of three signals and of a pause near the end follow the page (F-152)

- Three kinds of calls did not read the rows that the page gives them. A transfer entropy with a negative `lag` and a `stride` above 1 had rows in other places than the call without a lag. A call of three signals took its first window from the third signal when the first one has no clock. A pause among the last samples of a recording took windows away or left them out of the count.
- The rows of a quantity over time start where they start at lag 0. A lag leaves out the ones that it moves off a signal.
- `conditional_mi()` and `interaction_information()` read their signals in the order of the call: x, y and the third one.
- The windows of a stretch behind a pause near the end of a recording are counted, and an interpolation keeps the windows whose slots all have a value.
- Three sentences on the cut by sample number say when it applies.
- With `stride=4` and `lag=-1` a transfer entropy with the exact value 0.0009 bits gave 1.1660 bits before the step and gives 0.0009 after it. With `stride=1` it has one row less, 23,997 in place of 23,998. The rows of a call at lag 0 or at a positive lag did not change. Of 156 random calls of three signals 18 had other rows than `create_dataset` before the step and none after it. A pause of 4 s that ends 4.9 s before the end of a recording leaves 1039 windows with `interpolation_method='linear'` in place of 999. A recording that ends 0.98 s after a pause of 600 s reports 699 built and 100 kept windows in place of 99 of 99.

### Fixed: The page about the internals has a place for each concept and the pages say what the code does (F-151)

- `reference/INTERNALS.md` has a table of the places of the concepts. It lacked many of them and named one table as the place of every default. A reader could not find the place of a list of values, of the checks of a custom split or of the labels of a network.
- The table of homes has 43 rows. It names a place for each concept that the first round looked for.
- The part on the defaults names every table of defaults.
- The path of a call names `_estimate` for a call with one preparation.
- `reference/ANATOMY.md` compares its loop with a call that has the same network, with `n_layers=1` and `activation='relu'`.
- `reference/PARAMETERS.md` describes the schedules `cosine_warmup` and `step`. `reference/USING.md` says which rectangle `random_erase` takes.
- No estimate changes.

### Fixed: Each network of a call has its own file (F-150)

- `nmi.dimensionality(x, y, embedding_dims=[1, 2], sweep_grid={...}, output=nmi.Output(save_best_model_path=...))` trained twelve networks and kept six files. The names of the files lacked the value of the grid, so the networks of the second value replaced those of the first. Two classes of one name in a grid shared a file as well.
- `analysis/grid.network_labels` gives the labels of a configuration to every analysis.
- Two values with the same text get a number at the end of the second name.
- The line of the log about the saved networks counts the files of the call and follows `verbose`.
- No estimate changes.

### Fixed: The device, the memory and two thresholds follow the call (F-149)

- A grid whose first configuration uses KSG trained every later network on the CPU without timing the GPU, although the page promises the timing. A warning about the memory of an accelerator came when the data were on the CPU. Two warnings had their threshold as a number in the code.
- The device comes from the first configuration that trains a network. The timing run keeps its warnings to itself.
- The memory warning comes only for networks whose data are on an accelerator.
- `nmi.Training(warn_sequential_networks_above=20)` and `nmi.Continuous(warn_clock_deviation_above=0.1)` are settings.
- `OMP_NUM_THREADS` can be a list of numbers or empty. The check of the `__main__` guard reads a script in any encoding.
- No estimate changes on the CPU. A grid that begins with KSG can choose the GPU.

### Fixed: The generators return the information of the data that they draw (F-148)

- The exact value of a generator has to fit its data. `LatentGaussian` kept the arrays of the caller, so a later change of them changed the exact value and not the data. An information given as a number of 32 bits gave data of another information from about 12 bits for each channel.
- The model copies its matrices and its noise.
- An information is read as a number of Python.
- `phi` between -1 and 1 is accepted. A latent with a negative `phi` is stationary.
- The refusals have the one form of the library.
- The docstrings say how many windows a call builds, that a silent window counts in the exact value and that `high` of `count_range` is excluded.
- Every generator takes the size first, then `n_channels`, and `seed` last. Three generators had `n_channels` later, and two functions had `seed` before their last argument.
- The data of a call with an information in 32 bits change by about 1e-7, and by up to 0.043 where two channels share one information. A call by position with `n_channels` as its second or third argument means something else after the step. The data of every other call are the same to the last bit.

### Fixed: The figures, `best` and `compare()` show the values of the table (F-147)

- Two figures and one table showed something else than the result. `compare()` over a swept setting whose values are names drew points under the name of another value. `best` took the error of a pair from the held-out rows of all pairs. The third is the band of the correction over a grid. Its label said "±1 Std Dev", although it is the half-width of a confidence interval.
- `plot.curve_axes` forms one axis from the values of every curve.
- `best` reads the held-out rows of the configuration and of its pair, lag or window.
- The label of a band says what the band is. The bars of a rigorous result have the half-widths as well.
- The figures and the animation say "Held-out MI" and "Training MI", name the quantity of the call and write a missing value as "(none)".
- `plot()`, `compare()` and `animate()` give one reason when there is nothing to draw. They suggest a name for a misspelt argument in the same way.
- `animate()` warns about settings of the embeddings that it does not read. It draws a configuration that has no spectrum.
- `plot_embeddings(embedding_labels=...)` has the name that `animate()` uses. It was `color`.
- Every plot function takes `figsize`, and a call that stops leaves no empty figure open.
- `compare()` draws the correction of a difference quantity. The figure of `coding_precision()` says why it is empty after a failed training.
- `best` lists other rows where the pairs have different numbers of held-out rows. No estimate changes.

### Fixed: Networks of torchvision, of the caller and of spike times train as the pages say (F-146)

- Four kinds of networks did not read their input as the pages say. The empty slots of a third signal were read with the padding value of X. The networks of the Swin family of torchvision passed 7 numbers of each image to their last layers in place of 768. An LRU started with a parameter of minus infinity in 99 of 4000 starts. A custom encoder whose last layer is not linear stopped the default critic with an error of Python.
- Each signal has its own padding value, also where X and W are one input. A record with `bin_size` has none.
- The scale of spike times leaves out every empty slot, for each padding value.
- The pool of a torchvision network is over the two axes of the image.
- The LRU starts with finite parameters.
- A custom encoder can have any last layer. The critic then keeps its start.
- One check for a custom encoder and one for a custom critic say what the class returned and what the call needs.
- `extract_embeddings` builds a saved network without downloading its pretrained weights, reads flat rows of windows and takes the pair of X and W in the order that the page gives.
- Every setting that a call does not read is named in the warning and refused in a grid. The new cases are `hidden_dim` with `n_layers=0`, `use_zero_start` with a shared encoder, `embedding_whitening_method` with `critic='concat'`, the two settings of a fast fall beside `custom_smoothing_fn`, `reconstruction_weight` and `augmentation_params` when each side has its own, `min_shift_fraction` with a block shuffle and `warn_chunk_rows_below` without a network.
- The estimate of `conditional_mi()` with DeepSets on spike times was 0.5673 bits when the padding values of X, Y and W were 0. It was 0.8668 with -1 for W alone and 0.3435 with -1 for X and Y. It is 0.567 in every case after the step. DeepSets on counts gave 0.2950, 0.3848 and 0.1263 bits for three padding values that the call did not read, and gives 0.2950 for all of them. In 228 other calls of networks no number differs.

### Fixed: The evaluated rows cover the whole recording and leave the training alone (F-145)

- An evaluation reads at most `max_eval_rows` rows. The library takes them in stretches. The stretches with the largest rounding got the extra rows, and with many short stretches these lie in one part of the recording. For 40,000 rows of which every second one trains, all 5,000 evaluated rows came from five of its tenths. The input scaling read the same evaluated rows, so `train_eval_rows` changed the training.
- The shares of the stretches are added up along the recording and rounded there (`training/split.py`).
- The input scaling takes its statistics from every training row. It reads the rows in parts, so a call needs as much memory as before the step (2.26 GB for 100,000 rows of 20 channels and 40 samples).
- An epoch whose held-out value is no number does not stop the call.
- `custom_smoothing_fn` is checked on one, two and three values before any work.
- `too_fast_fall_epochs=N` looks N epochs past the top.
- One function gives the advice on the number of evaluated rows to the trainer, to `dimensionality()` and to the correction. It advises a larger `max_eval_rows` only where the split has more held-out rows.
- KSG and the Gaussian estimator report 0 held-out rows.
- The keys of the rotation of the tracked embeddings start with `embedding_history_rotation_`.
- An estimate changes when an evaluation reads a part of the rows. The table has the estimates in bits for the seeds 0, 1 and 2.

| Call | Before | After |
|---|---|---|
| 8000 rows, the default settings | 0.4152, 0.4418, 0.4264 | 0.4156, 0.4409, 0.4248 |
| 8000 rows, `train_eval_rows=200` | 0.4082, 0.4715, 0.4702 | 0.3937, 0.4812, 0.4716 |
| every second row for training, `max_eval_rows=1000` | 0.5899, 0.6035, 0.5682 | 0.4370, 0.4407, 0.4372 |
| conditional MI, 8000 rows | 0.0213, 0.1434, 0.2002 | 0.0216, 0.1490, 0.2115 |
| the correction, 8000 rows | 0.5355, 0.4981, 0.4317 | 0.5354, 0.4989, 0.4329 |

A call that evaluates every row keeps its number.

### Fixed: `coding_precision()` gives no precision when its network found nothing (F-144)

- For two independent signals the network of `coding_precision()` can learn nothing. The baseline is then 0 bits. The function reported a precision of 1000, the largest level of the call, and a value of "infx the baseline".
- A baseline of 0 gives the precision `None` and a warning of its own.
- The value at the level 0 is the reported estimate.
- The message about the first level below the threshold appears only where it is true.
- The column of the draws is `noise_draw_id`. The title of the figure fits values as well as spike times.
- `reference/USING.md` says that `n_repeats` and `estimate_std` of its table are over the draws of the noise.
- The precision of a call whose baseline is 0 changes from a number to `None`. No MI changes.

### Fixed: A result names what it measured and keeps what the call gave (F-143)

- A user reads a result by its labels, its columns and its settings. Two of them were wrong. `pairwise=[(0, 1), (1, 0)]` on one recording put the value of the later pair into both cells of the matrix. The summary of `conditional_transfer_entropy()` gave its terms the formulas of `transfer_entropy()`. These formulas leave out the third signal.
- The matrix of the pairs keeps the value of each listed order. A pair that the call lists in one order fills both cells for a symmetric quantity.
- The labels name W where a term reads it. `custom_quantity()` without a group C has the symbol $I(A;B)$.
- `settings['pairwise']` and `settings['lag']` are what the call gave. The key `pairs` is gone. The table of the pairs has no column `test_eval_rows`.
- `result.details[config_id]['n_rows']` is there for the pairs of a transfer entropy as well.
- A repeat of interaction information that measured exactly 0 counts in the mean. This quantity can have either sign, so 0 is a value like any other.
- A part of a difference is a "term" in every name, figure, message and page. The keys of the correction say `n_chunks` and `ceiling`: `per_n_chunks_train_mi_spread`, `per_n_chunks_train_mi_ceiling`, `per_n_chunks_train_ceiling_fraction` and `n_chunks_near_ceiling`.
- A refusal of a wrong value has the form of `places.wrong_value` in the verbosity, the grid, the spec of a custom quantity and `Results.load`.
- `create_dataset(...).signal(name)` gives the rows of a signal. The method was called `stream`.
- `ksg_mi` and `ksg_cmi` take `seed` last, as the Gaussian functions do. `nmi.Categorical` takes `sample_rate` third, as `nmi.Continuous` does.
- The random numbers of the session are after a call what they were before it (`seeds.generators_kept`).
- The matrix of a list with both orders of a pair and the mean of interaction information with a repeat of exactly 0 change. No other number changes.

### Fixed: The signals and their rows follow the rules of the page in seven more cases (F-142)

- Three faults changed an estimate or a p-value without a message. A copula transform kept the rounding of a constant channel, and KSG then read 0.93 bits from it. A transform of the caller that lost one sample moved the two signals against each other. A permutation trial read the spikes after `nmi.Spikes(duration=...)`, although no estimate reads them.
- `Copula` sets a constant channel to 0, as the other transforms do (`transforms.constant_columns`).
- The call checks what a transform of the caller returns and names the transform when the number of rows is another one.
- The number of slots of a window of spike times is counted with the tolerance for two times. The count can be one larger than before.
- One function says what a number is (`arrays.refuse_values_that_are_no_numbers`), for a call, for `create_dataset` and for the direct estimators.
- `spikes.trains_until` gives the spikes up to `duration` to the slots, to the search for neurons that burst and to the permutation trials.
- A block shuffle stops when the recording has room for one block. A circular shift stops in the same case since the step F-106.
- The counts of unread samples and spikes, the warning on the first interval and four refusals say what the call read.
- The estimates of the cases above change. A reader of the first round measured p = 0.04 in place of 0.09 for a recording with spikes after `duration`. A window of spike times can have one more empty slot.

### Fixed: A value means the same alone, in a list and in a grid (F-141)

- A setting can be given alone, as a list or as a key of `sweep_grid`. A check that read only the value given alone let a wrong call run. `nmi.mi(x, y, window_size=[1, 2], split=nmi.Split(train_indices=..., test_indices=...))` trained the second configuration on rows that the indices do not name, while `window_size=2` alone was refused.
- `check_custom_split`, `check_requests` and the checks of `custom_smoothing_fn`, `custom_critic` and `save_best_model_path` read every configuration of the call.
- `places.read_as` reads a value in every place. `None` in a grid is the default of the setting. A count takes 2.0 as 2. A value written as `1` is not taken for the switch `True`.
- One function (`places.is_list`) says what a list of values is. A list, a tuple, a range and an array are one, for the grid, `lag`, the windows, `n_chunks`, `corruption_levels`, `threshold_fraction` and `embedding_dims`.
- `None` for any argument of a function is an argument that the call does not give (`quantities._named`). A signal is the exception.
- A value that `n_chunks` has twice counts once.
- A grid of `custom_quantity()` over a setting of a record reaches signals of every name.
- The tables name a function or a class of a grid by its text. The column of a swept `test_eval_rows` or `train_eval_rows` has the values that the caller wrote.
- A call that ran with a wrong split, a `None` in its grid or a double value in `n_chunks` returns another number. No other number changes. For `n_chunks=[1, 2, 2, 3, 4]` a reader of the first round had measured that a double value lowers the error of the fit from 0.0786 to 0.0343.

### Fixed: Each rule and each number of the code stands in one place (F-140)

- The owner asked for a library in which "everything is having one home". The readers of the first round found rules, numbers and texts that stood in two or more places. Two of them had drifted apart already. The figures and the animation gave the classes of the embeddings different colours, and `dimensionality()` compared the held-out ceiling with `>=` where the trainer and the correction use `>`.
- The table of homes in `reference/INTERNALS.md` names the place that each thing has after the step.
- Code that nothing runs is gone. Examples are the class `DataValidator` that checked each signal a second time, a table that `run_precision_analysis` built and nobody read, the argument `set_by` of `build_offset_arrays` and branches for calls that the library refuses before.
- Some small parts follow a sister. `animate(path=...)` has the name that `save` and `to_json` use for a file. `report.report_checked_rows` has a name of its own beside `plan.report_rows`. The two masks of an augmentation are one function. Every comparison that allows a rounding of 1e-9 reads `ROUNDING` of `data/grid.py`. `data/offsets.OFFSET` is the one description of an offset.
- No estimate changes.

### Changed: The test suite is shorter and checks the same rules

- The owner asked for this step on 28 Dec 2026. The library does not change.
- The suite has 313 test functions in place of 357 and 608 tests that run in place of 683. It takes 37 s in place of 45 s on a machine with twelve cores. It is smaller than the suite of the cleaning step. The steps F-125 to F-138 had added tests. Most of these tests checked one repaired case.
- A test went when another test checks the same rule. Several tests of one rule became one test with several inputs. The suite runs as many lines of the library as before. It catches each of the 113 faults that the longer suite caught in 240 copies of the library with one random fault each.
- The test of the chunks of the rigorous correction reads spikes as well. No test of the small suite had done this.
- `reference/TESTING.md` tells a contributor to look first for a test that can take a new case as one more input.

### Changed: The Gaussian estimator warns when the mean of a channel is far from zero (F-139)

- The data check warns when the mean of a channel is more than 30 times its standard deviation and an estimator of the call is `'gaussian'`. Before the step the warning came at 100,000 for every estimator. It still does for the others. A call stores its rows in 32 bits. This rounding adds a noise to a channel whose mean is far from zero. The noise can raise the value of the Gaussian estimator when channels are combinations of each other or when a window contains many samples of a slow signal.
- The message says this and names the remedy, `Preprocessing(channel_transform='std')`. The default of `Preprocessing(warn_offset_above=...)` is `None`. It takes 30 or 100,000 by the estimator of the call. A number sets one limit for every estimator. `float('inf')` turns the warning off.
- No estimate changes.

### Changed: The default ridge of the Gaussian estimator is 1e-12 (F-138)

- `ridge_fraction` of `nmi.Estimator('gaussian')` is 1e-12 by default. It was 1e-6. That ridge hid the small differences between the neighbouring samples of a slow signal that is sampled very often. A transfer entropy depends on these differences. Two oscillations of 3 Hz at 1000 samples per second gave 0.007 bits. They give 0.248 bits with the new default, as a regression on the same rows does.
- The ceiling of the value is 19.4 bits for one channel on each side. It was 9.5 bits.
- The estimator computes its determinants from the rows. It computed them from the correlation matrix before. The rounding errors of that matrix reach the size of the new ridge when several hundred channels are combinations of each other. `gaussian_mi` on 800 channels on each side that mix 20 signals would have given 2.6 bits instead of 4.2 bits.
- A value that rounding puts below 0 is returned as 0. Such a value gave the warning "MI estimate is negative (-0.0000 bits)" in some calls with a constant channel.
- `reference/USING.md` says which differences a ridge hides. It also says when the rounding of a call to 32 bits adds a noise to them and how `Preprocessing(channel_transform='std')` avoids this.

### Fixed: A warning calls a training MI overfitting only when it is above 0 (F-137)

- The warning "Every held-out MI of the training history is at most 0" gives the raw training MI. It said that this value "most likely reflects overfitting" even when the value was below 0. A training of one epoch on 100 rows gave -1.17 bits, for example. The warning calls the value overfitting only when it is above 0.

### Fixed: The page says exactly which starts read the first sample of a stretch (F-136)

- `reference/USING.md` said that a start is read from 0.45 sample periods before the first sample of a stretch. A start at exactly 0.45 periods before it is not read, because the earlier of two samples comes first at that place. The page says that the start lies less than 0.45 periods before the first sample.

### Fixed: Twelve statements of the pages say what the library does (F-135)

- `reference/USING.md` says when the windows are cut by sample numbers and a step is rounded up to whole samples, and when they lie on one grid in time.
- The table of the estimators gives the largest value of `'ksg'` and of `'gaussian'`. It had said that they have none.
- Two pages say that rows up to `exclusion_window` rows apart are never neighbours. They had left out the last of these rows.
- Two pages say that repeats of KSG differ when values of a column are equal.
- `reference/USING.md` names `Rigorous(chunk_method='blocked')` for an array in time order. It names no key `repeat_id` of a grid, because repeats come from `n_repeats`.
- It says that `generate_windowed_oscillatory` and `generate_windowed_multichannel` return built rows. A call on them takes no window.
- It says how the library measures the period of labels at their time stamps. It also says which slow labels can belong to no window.
- It says that the log announces the saving of several networks. It also says that `n_rows` counts the rows from the source to the target.
- The docstring of the precision analysis says that a value of 0 of a continuous signal is corrupted like every other value.
- The refusal of labels whose period is 0 says that more than half of the intervals are 0. It had said "half or more".

### Fixed: The recorded lag and the messages about samples fit the rows (F-134)

- `row_lags` gives the lag that the rows read. On one grid in time the library had rounded the lag alone to whole samples. A call on labels every 1 s with windows of 0.1 s and `lag=0.3` had recorded a lag of 0, although its windows read the labels 0.3 s later.
- The warning about a lag gives the number of samples by which the lag moves every window of the signal. Where this number differs between the windows, the warning says by how much the lag moves the windows in time. `row_lags` is then the lag of the call.
- Labels with `reading_method='timestamps'` get no warning about samples, because they lie on no clock.
- The warning about labels that are stamped far from their slot counts each window of a recording once, also in a pairwise call with a lag.

### Fixed: Wrong and unusual inputs stop with a message of the library (F-133)

- An array without an axis, such as `np.array(5)`, counts as one value. `np.load` returns a saved number in this form. `window_size`, `step_size`, `step_fraction`, `lag`, `history_window` and `future_window` refuse it with the message that every other setting gives. They had stopped with an error of NumPy. `create_dataset(window_size=[5, 6])` is refused in the same way.
- `extract_embeddings` and `Results.load` refuse an object that is no path, a folder and a file that the library did not write. They had stopped with an error of torch or of pickle.
- `Output(save_best_model_path='')` is refused. The call had run and had saved nothing.
- A class of `Model(custom_encoder=...)` gets `hidden_dim`, `n_layers` and `embedding_dim` only when its `__init__` accepts them. It had needed all three. A class with a parameter that the library does not pass is refused with the names that it can have. A size that no network reads gets the warning about settings without an effect.
- `Model(use_shared_encoder=True)` refuses two signals with different input sizes. It had stopped inside torch.
- A list or a tuple of labels gives the result of the array of its values. NumPy had made the word 'nan' of a missing label among words, and the call had counted it as a category.
- A finite value above 3.4e38, the largest number that a row can hold, is refused with this reason. The message had called it "NaN, infinite or masked".

### Fixed: Five messages and summaries say what the pages promise (F-132)

- The refusal of windows or offsets that leave no row names every setting that set them. `mi_rate(x, y, history_window=2, half_window_x=1000)` on 500 rows had named `history_window=2` alone. A call whose lag is the cause advises a lag closer to 0.
- Every message of a rigorous fit begins with the values that the fit is about, also with a list of lags or of windows and with pairs of channels. It had begun with "Fit for this call" there.
- The warning about the scale of binned spikes says "spike rates" under `nmi.Spikes(convert_counts_to_rates=True)`. It had said that the rows hold counts and had advised the setting that was already on.
- `summary()` of `transfer_entropy` and of `conditional_transfer_entropy` prints the two terms of the difference, as for every other difference quantity. With `both_directions=True` it prints the terms of the reverse direction as well.
- The warnings "Every held-out MI ... is at most 0" and "The chosen epoch may be unreliable" give the number of the held-out rows when it is below one training batch, as the other messages about the held-out curve do.

### Fixed: `equalize_rows=True` gives every pair and both directions one number of rows without a list (F-131)

- `equalize_rows=True` cuts the pairs of channels and the two directions of a transfer entropy in every call. It had needed a list of lags or of windows, or a grid over a setting of the rows. A call without one had cut nothing and had said that every configuration reads the same rows. In a recording of four neurons the six pairs keep between 22 and 428 windows. Each of them reads its first 22.
- `row_lags` gives the lag that each signal read, also under `equalize_rows=True`. It had given 0 for every lag whose rows were cut.
- A permutation trial moves the spikes of a call with `equalize_rows=True` and `nmi.Spikes(duration=...)` inside the windows that the call keeps. It had spread them over the whole recording, so the moved signal had fewer spikes in its windows. For 47 windows with 92 spikes it had left between 24 and 55 of them in the windows of the trials.
- A grid over `Training(use_random_window_offset=...)` with a `stride` above 1 keeps the same number of rows at each value. The rows that move had been cut a second time by the stride, to 25 beside 100.
- The warning that `equalize_rows=True` has no effect comes when nothing differs within a call that prepares its rows once. It names the configurations, the pairs or the directions that have the same number of rows.

### Fixed: The ends of a stretch and of a recording follow the rules of the page (F-130)

- A window that starts in a pause of the recording is left out, also when the rate of the recording drifts. With a rate that falls from 30 to 25 Hz and a pause of 3 s, 7 of 635 windows had started inside the pause. They held the first samples after it, up to 1.37 s away. The call keeps 628 windows.
- `gap_factor` can let a window reach across a pause. A start inside such a pause reads the earlier sample up to a twentieth of a period after the middle of the pause, as it does between two samples that follow each other. It had read the earlier sample up to 0.55 of the pause. In a pause of ten periods this is half a period after the middle.
- A window of labels ends inside the recording of the labels. For one label in a second, windows of 5.3 s and a step of 0.1 s, 4 of 942 windows had ended after the last label period, up to 0.4 s after it. The call builds 936 windows.
- A lag of less than 0.45 sample periods toward the start of the recording keeps the first window. Signals that are cut on a grid in time had lost it, and signals that are cut by sample number had kept it. The two ways of cutting read the same samples.

### Fixed: Time stamps as large as Unix time give the rows of the same recording from 0 s (F-129)

- Two float numbers near 1.7e9 lie 2.4e-7 apart. That is more than the tolerance of a millionth of a sample period that the comparison of two times had. The rounding of a time stamp could therefore decide which sample a window reads. Every comparison of two times allows four steps between two float numbers as well. Only the comparison of a spike with the edge of a bin had done so.
- `nmi.Continuous(x, timestamps=t, interpolation_method='previous')` beside a signal without an interpolation had read the sample before the right one in many windows. White noise with an exact MI of 17.30 bits had given 10.35 bits in Unix seconds. It gives 17.20 bits, as from 0 s.
- `gap_factor=2` lets a window reach across a pause of two periods. At 1000 Hz in Unix seconds the rounding had made holes of many such pauses, and a call had kept 406 of 598 windows. It keeps 598.
- Regular time stamps in Unix seconds take the same way of cutting the windows as from 0 s. A step that is no whole number of samples had moved by another distance there.
- A start that lies at 0.55 of the way between two samples, the last place that reads the earlier sample, always reads the earlier sample. The rounding of the times had decided there at any time stamp.

### Fixed: A lag and the first window follow the time stamps when two signals start a part of a sample apart (F-128)

- Two signals on regular clocks that start less than half a sample apart have their windows cut by sample number. A lag then reads the sample nearest to the start plus the lag, as it does on the grid in time. It had been rounded to samples without the distance between the two starts. With X and Y at 10 Hz, Y from 0.03 s on and `lag=0.26`, the call had read the sample at 0.33 s after the start of X in place of the one at 0.23 s. For a copy of X at 0.23 s it had given 0.0 nats. It gives 2.99 nats.
- The first window starts at the first sample of X that is not before the start of any signal. It had started at the first sample of X. With X at 1000 Hz from 0 s and Y at 1 Hz from 0.4 s, the first window had paired X from 0 s with Y from 0.4 s.

### Fixed: The time stamps say when the samples of a signal with a sample rate were taken (F-127)

- `nmi.Continuous(y, timestamps=t, sample_rate=30)` had its windows cut by sample number whenever no sample was missing. The time stamps were then not read. A camera that runs at 29.97 frames per second slid away from the other signal, by 0.6 s after 600 s. `nmi.mi` between a signal of 100 Hz and such a camera had given 0.08 bits. It gives 5.11 bits, as it does without the rate.
- The rate still gives the period of the signal. Without time stamps it also gives the times of the samples, as before.
- A signal with a rate and time stamps that carry small errors is read on the grid in time, as the same signal without the rate is.

### Fixed: A direct KSG call draws its noise from a seed of its own (F-126)

- `ksg_mi(x, y, seed=0)` and `ksg_cmi(x, y, z, seed=0)` mix the seed with the name of the draw, as every other seed of the library is mixed (`neural_mi/seeds.py`). Data from `np.random.default_rng(0)` and the noise of `seed=0` had been the same numbers. For such a signal and a constant, `ksg_mi` had given 5.65 nats. It gives 0.00 nats.
- The noise on equal values changes, so every KSG estimate with a seed changes on data with equal values. The change is as large as between two seeds. Data without equal values keep their estimate.
- The seed of a direct call takes the check of the seed of `nmi.mi`. A negative number and a fraction stop with the message of the library.

### Fixed: A window on time stamps that drift starts with the right sample (F-64)

- The library fits a regular clock to the time stamps of each stretch and compares the start of a window with the places of the samples on it. When one of the two samples around the start is stamped a quarter of a period or more off this clock, the time stamps themselves decide.
- With X at 100 Hz on such time stamps and Y on a regular clock, `nmi.mi(X, Y, window_size=0.01)` gives 1.62, 2.02 and 2.04 bits for three kinds of drift. It had given 0.35, 0.52 and 0.31 bits. The exact value is 2.04 bits. Signals with evenly spaced time stamps keep their numbers.
- A label that is slower than the window is compared with the starts of the windows in the same way. With one label every 1.5 to 2.5 s and windows of 0.5 s the call reads 1494 of 1500 labels. It had read 894.
- A call with a lag on two signals that share such time stamps pairs up to 1 % of its rows with a neighbouring sample. For white noise with intervals that vary by 1 % the estimate goes from 2.05 to 1.84 bits.

### Fixed: A function over time gives no warning about a window, and a warning names no distance that is only rounding (F-125)

- The step repairs R283 and R284.
- `nmi.transfer_entropy(source=..., target=..., history_window=2)` on signals of 100 Hz and 50 Hz had warned "In samples of the signal `target`, window_size=0.01 is 0.5." A function over time takes no window. The call gives no such warning, and neither do the other functions over time.
- The warning about a window that is no whole number of samples gives the distance between the start of a window and its first sample. It leaves out a distance within a hundredth of a sample. It had given distances such as 7.10543e-15 that come from the rounding of the times.
- No estimate changes.

### Changed: A small test suite for the core of the library replaces the suite of the development

- The owner asked for this step on 28 Dec 2026, after the fixes of the library. No behaviour of the library changes.
- The suite has 21 test files with 340 test functions in place of 119 files with 2832. It runs in 33 s in place of about 6 minutes on a machine with twelve cores. The tests run 89 % of the lines of the library in place of 98 %. `reference/TESTING.md` lists what each file covers. The commit `dfca7a0` is the last one with the suite of the development.
- The tests compare each public function with exact values, the rows of each kind of signal with rows known from the data and pairs of calls that must agree. The suite fails on the library without a repair of the audit in eleven of twelve cases, and on 62 of 98 copies of the library with one random fault each.
- `reference/INTERNALS.md` states the grammar of the names of the settings. Before the step only the docstring of a test had it.
- The checks that no file of a user names a note of the development or an earlier name of a setting are in `plan/part2/established/traces_of_the_development.py`.
- The commit `ef47475` took one sentence out of the docstring of `neural_mi/messages.py`, because it spoke of an earlier form of the library.

### Fixed: A call takes a NumPy number as the width of the hidden layers (F-124)

- The step repairs R282.
- `nmi.Model(hidden_dim=np.int64(16))` stopped a call with the error "The truth value of an empty array is ambiguous", and so did `hidden_dim_y` beside `n_layers=0`. A loop over `np.array([16, 32])` gives such numbers. The call reads them as the numbers of Python, as it does for every other setting.

### Fixed: A direct call of KSG without a seed draws its noise from a seed that no caller chooses (F-123)

- The step repairs R148. The owner answered the point on 28 Dec 2026.
- `ksg_mi` and `ksg_cmi` without `seed` drew their tie-breaking noise from the seed 0. Data from `np.random.default_rng(0)` could be the same numbers, and the estimate was then far too high. For two counts from this generator the call gave 1.17 nats instead of 0.39 nats. The noise of such a call now comes from a fixed seed of 19 digits. The functions of the library, such as `nmi.mi`, never had the fault.

### Fixed: A channel is constant by its own values and not beside the largest channel (F-122)

- The step repairs R150. The owner answered the point on 28 Dec 2026.
- A channel in a small unit beside a channel in a large one counted as constant. The networks left it unscaled and lost its information. For the units 1e-13 and 2e-5 a network gave 0.47 bits where the exact value is 1 bit. After the step the spread of a channel is compared with the size of its own values, and the network gives 0.94 bits.
- `constant_columns` replaces `columns_without_variance` in `neural_mi/transforms.py`. Every estimator, the transforms and the data check read one judgement. A constant that comes out of a computation is constant for all of them.

### Fixed: The ranks of KSG follow the values, and noise only sets the order of equal values (F-121)

- The step repairs R164. The owner answered the point on 28 Dec 2026.
- `nmi.Estimator('ksg')` with the default `gaussianize=True` takes the ranks of the values themselves. Noise only sets the order of equal values. Before the step the noise came first, so one value far from the others mixed up the order of all other values. One sample of 1e10 among 2000 changed an estimate from 1.13 to 0.05 bits. After the step it gives 1.13 bits.
- A monotone change of a column leaves the estimate unchanged at a given exclusion window. With `gaussianize=False` nothing changes.

### Fixed: A masked value stops the call like every other missing value (F-120)

- The step repairs R267 and R281. The owner answered the first point on 28 Dec 2026.
- A call read the number under the mask of a masked numpy array. A masked value now counts as missing in every place that takes numbers. The call stops with the count of such values and their channels, as in "`x` holds 1 value that is NaN, infinite or masked, in channel 0. Remove or fill each such value before the call." An array whose mask marks no value runs as its data.
- `extract_embeddings` refuses a value that is NaN or infinite. It gave NaN for such a row before the step.

### Fixed: The pages say how far a result can depend on the number of workers (F-119)

- The step repairs R108. The owner answered the point on 28 Dec 2026. No code changes.
- `reference/USING.md` and `reference/PARAMETERS.md` said that a seeded call gives the same numbers at any `n_workers`. The random draws are the same. The last digits of a sum depend on the number of CPU threads of each worker, and a training can carry the difference into the estimate. The pages say that `OMP_NUM_THREADS` gives every process the same number of threads.

### Fixed: The windows of spikes end inside the recording (F-118)

- The step repairs R8. The owner answered the point on 28 Dec 2026.
- A window of spike times or of spikes in bins that would reach beyond the end of its recording is left out, as for samples and labels. A recording of spikes ends at its `duration`, or at its last spike without one. Most calls on spikes therefore have one window less, because their last window reached beyond this end.
- Windows that overlap could reach beyond the end by more than one step. In a recording from 0 to 10 s, windows of 3 s with a step of 1 s gave 9 windows for spikes and 7 for samples. Both give 7 after the step.

### Changed: Every call reads an array of one axis as one channel (F-117)

- The step repairs R268. The owner answered the point on 28 Dec 2026.
- `nmi.mi(x, y)`, the functions over time, `extract_embeddings` and every other function read an array of one axis as one channel. Such an array gives the result of its column `data[:, None]`. Before the step these calls stopped without a window.
- `create_dataset` without a window gives the rows of such an array the shape `(n_samples, 1, 1)`. Before the step the shape was `(n_samples,)`.

### Changed: `custom_quantity` leaves out a signal that no group of the spec reads and warns (F-116)

- The step repairs R221. The owner answered the point on 28 Dec 2026.
- A signal of `data` that no group of `spec` reads is left out with a warning that names it. Before the step such a signal could shorten the rows, change the step of the grid or stop the call.
- `neural_mi.data.build_offset_arrays` does the same.
- A spec that names a signal that `data` lacks is refused before any signal is read. The message lists every signal of `data`.

### Fixed: The last row of an epoch joins the batch before it when it would be a batch of its own (F-115)

- The step repairs R80. The owner answered the point on 28 Dec 2026.
- When one training row is left after the last full batch, it joins that batch. Before the step it was a batch of its own. SMILE, TUBA and NWJ then returned no estimate, and a batch norm stopped the call with an error of torch.
- The number of a call changes only when its training rows leave one row over.

### Changed: `extract_embeddings` stops when a setting of `model` differs from the saved one (F-114)

- The step repairs R76 and R280. The owner answered R76 on 28 Dec 2026.
- A setting of `model=nmi.Model(...)` that differs from the setting of the saved network stops the call. The message gives both values. Before the step the setting of the call was used without a message, so the embeddings were those of another network.
- `model` gives a class that the file could not store, as before. `max_rows_at_once` and `warn_first_layer_parameters_above` can differ from the saved values, because they do not describe the network.
- A setting that only a training reads, such as `mi_weight` or `use_decoder`, produces the warning about settings that have no effect.

### Changed: `coding_precision` corrupts every value of a continuous signal (F-113)

- The step repairs R9. The owner answered the point on 28 Dec 2026.
- A value of exactly 0 of a continuous signal is a measurement, so the function corrupts it as it corrupts every other value. Before the step it left such a value as it was. The curve of a signal with zeros falls at a finer level after the step.
- An array without a record is a continuous signal. The unused slots of spike windows that a call receives as an array are therefore corrupted as well. `nmi.Spikes(...)` with a `window_size` keeps them.
- Unused slots of spike times, empty bins and the columns of labels keep their rule.

### Changed: The labels of a categorical signal are numbered in sorted order, whatever their type (F-112)

- The step repairs R242 and R279. The owner decided on 27 Dec 2026 how integer labels are read.
- `nmi.Categorical` numbers integer labels in sorted order, as it numbers words, dates and floats. The rows have one column for each label that occurs in the signal. Before the step an integer label was its own column, so the labels 1001, 1002 and 1003 gave rows of 1004 columns.
- Integer labels that are negative or above 2147483647 run. Such a label stopped the call before the step.
- KSG and a network return another number for integer labels with gaps and for integer labels that do not start at 0. The number is that of the labels 0, 1, 2 and so on. The Gaussian estimator keeps its number. Before the step it counted the empty columns as dimensions of a row, so it stopped calls that run after the step.
- The line of the log about the labels lists them in the order of their columns. The pairs of a call and the trials of its permutation test write the line once. Before the step each pair and each trial wrote it again.
- `reference/USING.md` says how to build the rows of two recordings with different labels for one saved network.

### Changed: All pairs of channels share one clock, and a pair keeps the windows of its own spike trains (F-111)

- The step repairs R263, R277 and R278. The owner decided on 27 Dec 2026 how the pairs of spike trains read their windows.
- With `pairwise` the windows of every pair start at the same times. A pair keeps the windows in which each of its spike trains has a spike. This is so for windows that move at each epoch and for windows that stay. Before the step, windows that move started with the later first spike of the two trains of a pair. A pair whose windows stay kept the windows in which any neuron of the recording fired.
- In everything else a pair is the call of its two channels. This includes the spike slots, the categories and the trials of the permutation test. Another channel of the recording does not change them.
- One message gives the numbers of the pair with the fewest windows. The data check, the small-sample warning and the line about a circular shift name this pair as well.
- Two neurons that never fire in the same window stop the call before any work. The error names a list of pairs that have windows. The call returned an estimate for them when the windows stayed.
- `equalize_rows=True` gives every pair as many windows as the pair with the fewest. `n_windows_built` and `n_windows_retained` in `result.repeats` still count the windows of the recording.
- A neuron that `nmi.Spikes(drop_bursty_neurons=True)` leaves out is in no pair, and the other neurons keep their number. A list that names such a neuron stops the call.

### Changed: The permutation test runs on the pairs of the channels of one recording (F-110)

- The step repairs R157, R275 and R276. The owner decided on 27 Dec 2026 that this call runs.
- `permutation=True` with `pairwise=True` runs on one recording in `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy`. A trial moves the first channel of each pair and leaves the second channel and the signal of `given` in place. The numbers are those of the call that takes the recording as both signals with the same list of pairs.
- The trials of a pair in `details[config_id]['null_distribution']` have the pair of its channels as their key, such as `(0, 1)`. The key was a pair of floats of numpy before. The JSON file of a result has the channels as well.
- The log of a trial gave advice about `both_directions=True` in a call that had this setting. The line belongs to the call alone.

### Changed: The encoders for windows read rows without a window and the CNN reads a kernel of an even size (F-109)

- The step repairs R143, R175 and R272 to R274. The owner decided on 27 Dec 2026 that these calls run.
- `Model(encoder='gru')` and `Model(encoder='lstm')` read rows without a window as windows of one sample, as every other encoder for windows does. They read an image as `'lru'`, `'tcn'`, `'transformer'` and `'deepsets'` read it. The warning about the image is the same. The class attribute `needs_time_axis` of an encoder is gone.
- `Model(encoder='cnn', kernel_size=4)` and `Model(encoder='cnn2d', kernel_size=4)` run with a kernel of 4. The decoders of these encoders read an even `kernel_size` at its own size as well. They read it as one larger before.
- `nmi.extract_embeddings()` reads the rows without a window that trained a network, for every encoder. Only the MLP read them before.
- A class of `Model(custom_encoder=...)` gets its settings by name in every quantity. A difference such as `conditional_mi` passed them by place before, so the example classes of `reference/USING.md` stopped there.

### Changed: `nmi.mi` reads labels that are words or dates (F-108)

- The step repairs R129 and R269 to R271. The owner decided on 27 Dec 2026 that words run as labels.
- `nmi.Categorical(['left', 'right', 'left'])` runs in every function that reads labels. The words are numbered in sorted order, as `create_dataset` numbers them. So are dates and every other kind of labels that can be sorted. `nmi.mi` stopped on them before.
- A label that is missing, such as `None` among words or `NaT` among dates, stops a call with the text for a value that is NaN. `create_dataset` counted `NaT` as a category before.
- Labels that cannot be sorted, such as words beside numbers, stop a call with a text that names their types.
- The line of the log about the codes of the labels named the expression `data.astype(int)`. This expression fails for words, so the line names none.

### Changed: a list, a tuple and a table of pandas give the result of the array of the same numbers (F-107)

- The step repairs R126, R222 and R264 to R266. The owner decided on 27 Dec 2026 that a list, a tuple and a table give the result of the array.
- Every signal of a call, of `create_dataset` and of `build_offset_arrays` can be a list, a tuple, a table or a series of pandas, a memory view or any other object that numpy reads as an array. The data of `nmi.Continuous` and of `nmi.Categorical` and the rows of `extract_embeddings` can be such an object as well. `nmi.mi(x.tolist(), y.tolist(), window_size=3)` stopped before, and `nmi.mi(table, y)` was refused.
- A transform of `Preprocessing` reads a list. The warning "Preprocessing leaves ... as it is, because its rows are a list" is gone.
- A list of numbers in a function over time is refused as the array of one axis is refused. It ran as one channel before.
- A call refuses dates and durations as samples and as time stamps. They ran before as counts of the unit in which numpy keeps them, so a window of 1.0 was one microsecond for the dates of pandas. `reference/USING.md` gives the expression that turns dates into seconds. A date stays a label.
- `gaussian_cmi`, the other direct calls of an estimator and `extract_embeddings` give the same last digits for every order of the values in memory.
- A read-only array, such as the array of a table of pandas 3, gives no warning of torch. The call copies nothing.
- The refusal of a signal that forms no array has one text in every place. It names the form that the caller passed.

### Changed: one name for the reduction of embeddings, for the width of a generated signal and for the rows of a transfer entropy (F-106)

- The step repairs the findings 16 and 17 of the scan of the audit and R64. No number changes. No earlier name stays as an alias.
- `plot_embeddings` takes `reduction_method` and `n_components` in place of `method` and `dim`. `animate_training` and `result.animate()` take `reduction_method` in place of `reduction`.
- `mi_to_rho`, `generate_correlated_gaussians`, `generate_lagged_pair`, `generate_nonlinear_from_latent`, `generate_shared_latent_gaussian` and `LatentGaussian.shared` take the width of a signal as `n_channels`. It was `dim`, `observed_dim` or `dims` before. The attribute `dims` of `LatentGaussian` is `n_channels`. The method `dim(name)` is gone, because `n_channels[name]` gives the same number.
- `details[config_id]['n_rows']` gives the number of rows of a transfer entropy. The key was `n_samples` before.
- The warning about a small chunk of the rigorous correction counts rows.

### Fixed: every fit of `dimensionality(x)` reads the windows of the whole recording, its lagged split counts samples, every result reports its windows, and the pairs of channels take two signals of different forms (F-105)

- The step repairs R54 and R256 to R262.
- `dimensionality(x)` runs on a recording of spike times and on labels whose channels have different numbers of categories in the default setting. The call stopped before, because each half cut windows of its own. The two halves are channels of the rows of the whole recording.
- `temporal_lag` of the lagged split counts samples whether the windows move at each epoch or stay. With `Training(use_random_window_offset=False)` it counted windows before, so the estimate of such a call changes. The lagged split of spike times stops in both settings, because spike times have no samples.
- `first_side_channels` counts every neuron of the recording beside `nmi.Spikes(drop_bursty_neurons=True)`. A bursty neuron is in neither half. With windows that stay the list counted the neurons that were left before.
- Under `equalize_rows=True` each value of a list reports the windows of its whole recording. It reported `None` and a share of 1 before. The pairs of channels, `dimensionality()` and `coding_precision()` report their windows as well.
- `equalize_rows=True` counts the reverse direction of a transfer entropy, so both directions of every value have the same number of rows.
- `pairwise=True` pairs the channels of a continuous signal or of labels with spike trains in the default setting. The call stopped before.
- The windows of the pairs of spike trains do not change. The entry R263 of the record of the audit describes an open point about them.

### Fixed: the figure of a result draws the units that `plot(units=...)` names, an entry of the matrix without an estimate stays empty, a `None` of a grid stays `None` in the tables, and a worker shows no bar of its trainings (F-104)

- The step repairs R35, R45, R183, R185 and R255.
- `result.plot(units='nats')` converts every value of information that the figure draws or writes. A result in bits had its values in bits under the label of nats before. `Results.compare` draws every result in the unit that `units=` names, or else in the unit of the first result. An unknown unit is refused.
- The heatmap of the pairs and the range of `summary()` leave out an entry without an estimate, such as a pair that a list leaves out. The entry counted as an estimate of 0 before. `estimate_matrix` does not change.
- The column of a swept key contains the values of the grid. `sweep_grid={'norm_layer': [None, 'layer']}` gave NaN in place of `None` before.
- A training inside a worker (`n_workers`) shows no progress bar. The bars of the workers wrote over the bar of the list before.
- The heatmap of a rigorous transfer entropy in both directions gives each cell the half-width of its own fit. A cell of the reverse direction had the half-width of the forward fit where both estimates are 0.
- `reference/USING.md` says which times the reverse direction of a pair reads under a lag. `reference/THEORY.md` says that the last digits of a seeded KSG estimate can differ between two machines. `reference/PARAMETERS.md` says why `has_large_residual` does not enter `is_reliable`.

### Fixed: an encoder of windows reads an image as windows, the MLP and the concat critic read rows of more than four axes, and a setting of the second half gives each half of `dimensionality(x)` an encoder of its own (F-103)

- The step repairs R142, R151 and R189.
- `Model(encoder=...)` with `'deepsets'`, `'lru'`, `'tcn'` or `'transformer'` runs on an image. The encoder reads the `H*W` values of each channel as one window, as the warning says. The call stopped with an error of torch before.
- `Model(encoder='mlp')` and `Model(critic='concat')` run on rows of more than four axes. The estimate is that of the windows `x.reshape(len(x), x.shape[1], -1)`. Every other encoder of the library refuses such rows with a message that names the shapes that it reads.
- `nmi.dimensionality(x, model=nmi.Model(hidden_dim_y=16))` runs for any number of channels. A setting of the second half gives each half an encoder of its own, with a warning. The settings are `encoder_y`, `custom_encoder_y`, `hidden_dim_y`, `n_layers_y` and `embedding_dim_y`. The call stopped when the two halves had the same number of channels.
- `result.settings['use_shared_encoder']` of `dimensionality(x)` contains the value of each configuration of a grid, as in `[True, False]`.

### Fixed: spike times below 0 run, a cap that drops no spike gives no warning, KSG runs on rows that never vary, time stamps with jitter draw the offsets of exact ones and the rigorous correction leaves out a chunk with too few rows (F-102)

- The step repairs R5, R12, R146, R205, R234 and R253.
- A spike time can have any sign. A call stopped with "The spike times of neuron 0 of `x` contain negative values." After the step a recording whose time counts from a stimulus at 0 gives the rows and the estimate of the same recording at any other time.
- `nmi.Spikes(duration=...)` is the time at which the recording ends. It can be 0 or lie below 0. The page called it a length.
- The warning about `nmi.Spikes(max_spikes_per_window=...)` comes only when the cap drops a spike.
- `nmi.Estimator('ksg')` takes 0 as its exclusion window when no column of the rows varies. The call stopped before.
- Time stamps with jitter give the windows and the offsets of exact time stamps. `nmi.mi(x, y, window_size=5, step_size=1)` could have one window less when the measured period was a little shorter than the true one.
- The offsets of the windows are the same in both orders of two signals whose sample rates do not divide each other. Before the step one offset could move one signal further than the other.
- `rigorous=True` leaves out a chunk with too few rows for KSG, for the Gaussian estimator or for a network. The column `training_error` of `details[config_id]['trainings']` gives the reason, and one warning counts these chunks. One such chunk stopped the whole call before. The call still stops when no chunk has a value.

### Fixed: the warnings of the split about rows that share samples count with the largest move of the training rows (F-101)

- The step repairs R179 and R252.
- The two warnings count the rows and the samples that a training row can share with a held-out row at its largest move. A signal that a window reads by its samples moves by whole samples, so by up to 4 samples for a step of 5. The warnings had counted a move of the whole step.
- `nmi.mi(x, y, window_size=1, step_size=5, split=nmi.Split(split_method='random'))` gives no warning, because no two of its windows share a sample. With windows of 6 samples the warning names 2 rows. It had named 3.
- The warnings give the largest move, as in "A training row moves by up to 4 each epoch, so it reaches 9 from the start of its place."
- No estimate changes.
- `create_blocked_split` takes `shift`, the largest move of a training row, in place of `moves`. It has no `leak_check_label`, because no call gave one.

### Fixed: the blocked split can hold out every row of the data, leaves a row between two blocks and says in the log when it holds out rows at random (F-100)

- The step repairs R83 and R251. The owner chose the repair of R83 on 27 Dec 2026.
- The default split can hold out the last row of the data. It never did when its blocks had one size. With 100 rows the first row and the last row are each held out with a chance of 5 in 91.
- No two held-out blocks touch each other. With 103 rows two blocks had touched in 4.4% of the splits.
- The estimate of a call that trains a network with a blocked split changes, because the call holds out other rows. Over 40 seeds the mean of four default calls changed by 0.001 to 0.008 bits. Each change is smaller than its standard error.
- Held-out blocks have room when at least one row that is not held out can lie between every two of them. A call holds out rows at random and warns when they have none. Such a call had run with blocks that touch when some of the blocks were one row longer than the others.
- The data check says that the rows are held out at random when the blocks have no room. It had named blocks.
- The snapshot of the small calls is written again. 60 of its 66 cases changed.

### Fixed: the library calls a setting of a decoder ignored only when no decoder reads it, gives the reason when an encoder or a decoder of images gets other rows, announces the number of networks that a transfer entropy in both directions trains with a permutation test, gives the reason of a repeat without a value and describes in its docstrings what the code does (F-99)

- The step repairs the faults R245 to R250. No estimate changes.
- A call with `Model(custom_critic=..., use_decoder=True)` gives no warning about the settings that its decoders read. The library builds the decoders of such a call. The warning had called `use_decoder` and every setting of a decoder ignored. A grid over such a setting runs. It had stopped with "nothing in this call reads".
- `Model(activation=...)` gives no such warning in a call with `n_layers=0` and `use_decoder=True`, because the decoder reads it.
- `Model(encoder='cnn2d', use_decoder=True)` beside a critic of the caller stops with the reason when the rows are no images. The call had stopped with an error of torch.
- A function over time stops with the reason for an encoder that reads images. It had stopped with an error of torch.
- The log gives the number of networks that `transfer_entropy(both_directions=True)` trains with a permutation test. A trial estimates one direction, but the count had taken two. The announced cost of the test is the cost of this direction.
- The log says "at least" before the number of networks of `dimensionality()` with `reference_dim='auto'`, because such a call can fit its reference a second time.
- The warning about repeats without a value gives the reason. The network of a term failed to train, or its two values contradict each other. The warning had given the second reason for both.
- `dimensionality(x, y)` gives no warning that the two sides are two halves of one recording.
- The message about a permutation test whose trials all failed names the warning that gives the reason. The refusal of a grid over a setting of the data check, the warning about `use_bias=False` and the warning about a channel that is mostly one repeated value say what the code does.
- The pages say that the scores of a separable or concat critic with `use_variational=True` start at zero in evaluation only.
- Docstrings and comments that disagreed with the code are corrected.

### Fixed: the library trains on rows that lie on the GPU of a Mac, goes on with a call when one of its networks diverges, names the signal whose pause covers the time that the signals share, refuses an integer label above the largest code and removes the branches that no call reaches (F-98)

- The step repairs the faults R235 to R241, R243 and R244. A call with an integer label above 2147483647 stops. No other number changes.
- `Training(dataset_device='auto')` trains on the GPU of a Mac. The call had stopped with an error of torch. The scaling of the input computes its statistics in double precision. This GPU has no double precision, so the statistics of rows that lie there come from the CPU.
- A call records a network that diverges as failed and goes on with its other networks. It had stopped with "SVD did not converge" under `Output(track_embedding_spectrum=True)`, under a rotation of the tracked embeddings at each epoch and when the network diverged at a late epoch. The participation ratios and the rotated embeddings of such a network are NaN.
- `result.plot()` draws the repeats that trained beside a repeat whose network failed. `result.animate()` gives the reason for a network that failed and draws a network with an epoch at NaN. The figure of `dimensionality()` has empty axes when every network failed. These calls had stopped with an error of Python, of scikit-learn or of matplotlib.
- `result.animate()` says that a rigorous difference and `coding_precision()` have no training curve. It had named a column that the result does not have.
- An integer label above 2147483647 is refused with the reason. Such a label had read as another label without a message, because the code of a category has 32 bits.
- A label beyond the range of a float of 32 bits, such as 1e300, is a category like any other label. It had been refused as infinite.
- A signal without a sample in the stretch of time that every signal covers stops the call with this reason. The call had said that the signals share no stretch of time or had stopped with an error of Python. A `custom_quantity` whose spec does not read this signal runs.
- The refusal of a stretch of time that is shorter than one window gives the earliest start of a window and the end of the stretch.
- A tensor of whole numbers without a sign of 16, 32 or 64 bits runs with a window, in a record and in a function over time. It had stopped there.
- `create_dataset` reads a table of pandas, a tuple of rows and a memory view in a record with an interpolation and with time stamps that lie on no regular clock. It had stopped with an error of Python.
- A whole number beyond the range of a float is refused as a value that is no number. `Model(custom_critic=dict)` is refused as a class that builds no network. Both calls had stopped with an error of Python about something else.
- The branches that no call reaches are gone. One of them gave the warning about a linear region that is too small after pruning.
- Assertions in 13 test files could not fail, because they looked for texts that the library never writes. They are repaired or gone. New cases test the decoder of each encoder, `use_bias=False` with each norm layer, a frozen encoder in a conditional MI, the rotation of the tracked embeddings and two warnings.

### Fixed: the library names the estimate that an error stops, raises `nmi.InsufficientDataError` for too little data and raises `nmi.DataShapeError` for a signal whose shape it cannot read (F-97)

- The step repairs the faults R230 to R233. No number changes.
- The message of an error that stops one estimate of several starts with the labels of that estimate, such as "The estimate of n_chunks=6, chunk_id=4 cannot be made." The message of a chunk of the rigorous correction names the setting `Rigorous(n_chunks=...)`.
- Each refusal for too little data raises `nmi.InsufficientDataError`. Only the rigorous correction had raised it. A script that reads many recordings can catch this class to skip a recording that is too short.
- Each refusal of a signal for its shape raises `nmi.DataShapeError`, in a record as for a plain array. The direct calls of KSG and of the Gaussian estimator and `nmi.extract_embeddings` raise it too.
- `nmi.InsufficientDataError` is a `ValueError` as well, as `nmi.DataShapeError` is. A script that catches a `ValueError` still works.
- A number, None and a text in place of a signal raise a `TypeError` in every function. The direct calls of the two estimators, `create_dataset` and `build_offset_arrays` had raised a `ValueError` for some of them. `nmi.extract_embeddings` had stopped with an `IndexError`.
- `ksg_mi`, `ksg_cmi`, `gaussian_mi` and `gaussian_cmi` refuse a list of parts with different shapes and arguments with different numbers of rows with a message of the library. They had stopped with an error of numpy, as `nmi.extract_embeddings` had for such a list.

### Fixed: the library refuses a grid over a setting of a record that no configuration reads, reads the pauses of a signal that has time stamps and a sample rate, says where it has the names of the augmentations and of the transforms and gives its own reason for each signal that it cannot read (F-96)

- The step repairs the faults R215 to R220 and R229. They are about settings, names and signals that a call does not read.
- A `sweep_grid` over a setting of a record that no configuration reads stops with the reason. An example is `gap_factor` for signals without time stamps. Such a grid had returned one estimate under several labels.
- The common warning about the settings that a record gives and a call does not read names `drop_empty_windows=True` in a function over time. It had a warning of its own.
- A signal with time stamps and a `sample_rate` is read with its `gap_factor` when the factor is below 1.5. The windows that cross a longer pause are dropped. In the measured case `create_dataset` keeps 78 of 79 windows. It had kept all 79.
- The warning about an irregular first interval of the time stamps comes for a signal with a `sample_rate` too. It comes once for each signal of a call and gives the period that the windows read.
- The refusal of a name says where the library has it when the name is an augmentation, a setting of an augmentation or an argument of a transform.
- A message writes a function of the caller by its name. It had written the address of the function in the memory.
- `build_offset_arrays` refuses signals without names with the text of `custom_quantity`. A list of parts with different shapes is refused with the shapes of two of its parts.
- A list of text labels gets the answer of the array of these labels. A call says that the labels are no numbers. `create_dataset` cuts their windows. Both had called the list a list of arrays of different lengths.

### Fixed: the library describes no network in a call that trains none, warns there about the properties of a signal that change the estimate and names each threshold that a call does not read (F-95)

- The step repairs six faults of the messages of a call with KSG or the Gaussian estimator (R223 to R228). No estimate changes.
- Such a call builds no encoder and trains no network. Its log said that each signal is "centred and scaled channel by channel by its encoder", and the line about the gamma ladder counted each estimate as a network. The messages of such a call describe neither after the step. The line reads "the gamma ladder makes 55 estimates without a network".
- The data check warns such a call about a property of a signal where the property changes the estimate. Channel scales that spread widely warn with KSG, because KSG gives every channel the same weight. Heavy tails warn with KSG under `gaussianize=False` and with the Gaussian estimator, because its value depends on the covariance. An offset far from zero warns with every estimator. Each warning gives the reason of its estimator. A scale far from 1 and one repeated value warn only where a network trains.
- `Training(use_random_window_offset=...)` decides the number of rows of a quantity over time with a `stride` above one for every estimator. The call said that the setting has no effect, and a grid over it stopped. It accepts the setting and the grid.
- The warning about the covariance of padded spike times reads every estimator of a grid.
- A call names each threshold that it sets and does not read: the settings of the data check, `Evaluation(warn_error_amplification_above=...)` in a quantity of one term and `Model(warn_first_layer_parameters_above=...)` under the concat critic. A grid over one of the last two stops where no configuration reads it.
- `result.settings['preprocessing']` has the keys `channel_transform` and `time_transform`, the names of the two settings. They were `channel` and `time`.

### Fixed: the library names the signal and the record in each message about the data, names every setting of a record that a call does not read, refuses in the functions that build rows what a call refuses and runs the pairs of a conditional quantity under a lag (F-91)

- **Each message about the data names its signal.** The message has the name that the call uses, such as `source`, `target` or a key of `data`, in backticks. Two signals with the same case both get their warning. A bin that is longer than the window gives one warning in place of two.
- **A setting of a record that a call does not read is named.** A call warns about each setting that the caller wrote in `nmi.Continuous`, `nmi.Spikes` or `nmi.Categorical` and that no part of the call reads, such as `warn_period_deviation_above` without time stamps. The warning says what the setting does and why the call does not read it. Signals whose records write the same settings share one warning.
- **`build_offset_arrays` and `create_dataset` refuse what a call refuses.** `build_offset_arrays` had returned rows for NaN, infinite and complex values. Both functions had returned rows without a value for a signal without data. They stop with the message of a call. They also refuse None, a number and a tuple of arrays with the reason. They read arrays of objects, big-endian floats and long doubles, as a call does. A spec of another form is refused with the form of a spec.
- **The pairs of a conditional quantity take a lag.** `nmi.conditional_mi(x, y, given=w, pairwise=True, lag=2)` stopped for arrays. Each pair has the value of its two channels as two signals.
- **The setting of `channel_dropout` is `prob`.** It was `p`. The three other augmentations with a probability say `prob`.
- **A refusal names what the call gave.** A step without a window, a series of one axis in a function over time and the key `pairwise` in a grid get a text that names what the call wrote and what the library needs.
- **The data check gives a constant signal the scale 0.** It gave a signal of the value 0.1 the scale 1.49e-08.
- **The random offset of a window without a seed comes from torch.** It came from numpy.
- **No estimate, no p-value and no row of a call that ran before changes.**

### Fixed: the library removes code that nothing reads, writes each number and each text in one place, gives a network, a setting and a time stamp one name each and describes what it does in its docstrings (F-93)

- **Code that no call reaches is gone.** This is the function `whole_at_most`, the attribute `slipped_windows`, the times and the method `resolve_step` of `WindowManager`, a branch for data of three dimensions and three refusals that another check reaches first. `run_dimensionality_analysis` is gone as well, because only the tests called it. Arguments, imports and variables that no line reads are gone.
- **Each number, text and list stands in one place.** The comparisons of two times read their constant. The warning about settings without an effect, the refusal of an empty list and the list of the arguments that every function takes stand once. The default of `verbose` is `None` in the table of the defaults, as in every signature. `result.settings['verbose']` is therefore `None` after a call without `verbose`. It was `False`.
- **A thing has one name.** `nmi.models.VariationalWrapper` takes `use_bias` in place of `bias`. `SeparableCritic` and `HybridCritic` take `encoder` and `encoder_y` in place of `embedding_net_x` and `embedding_net_y`. `ConcatCritic` takes `network` in place of `embedding_net`. The internal function `sinc` takes `half_width` in place of `half_window_x`. A network that was saved before this change does not load after it, because the names of its weights follow the names of the networks.
- **The word for the time of a sample is "time stamp".** The messages, the pages and the fourth tutorial said "timestamp" and "time vector" as well. The argument `timestamps` keeps its name. `repr(nmi.Spikes([train]))` says "1 neuron".
- **The docstrings describe the code.** The docstrings of `transfer_entropy` and `conditional_transfer_entropy` say that a lag counts the steps of the grid. `reference/PARAMETERS.md` says which direction `'zca'` does not sphere. Docstrings that told of the development say what their function does.
- **No estimate changes.**

### Fixed: the tests use the one word for an analysis, say what they check and import only what they read (F-94)

- The step repairs the findings 1, 9, 18 and 20 that the audit before the release made in its own scan. It changes no file of the package. No number changes.
- The tests called an analysis a mode in docstrings, comments and names. The package has called it an analysis since the step F-07. The tests follow the package. An argument of a test that names a quantity is called `quantity`. The word "mode" stays for the argument of a scheduler of torch, for the training and the eval mode of a network and for an attribute of the chunker and of the scaler.
- Docstrings of the tests told what the library did before a repair, as in "It used to skip a processor grid in a sweep". Each of them says what its test checks. The docstring of `tests/test_contract.py` pointed to a file that the repository does not have.
- Thirteen imports and two variables of the tests that nothing read are gone. `plan/part2/established/audit_before_release_probes/names_that_nothing_reads.py` lists such names for any folder.
- `reference/TESTING.md` says "split methods". The paragraph "As executed" of the step F-56 says that 6 of the 638 calls and 59 of the 142 calls of the two records changed with that step. It had said that none did.

### Fixed: the library warns about a device that a call does not read, writes each text of the results in one place, removes code that no call reaches and describes what it does in its docstrings and pages (F-92)

- The step repairs the faults R19, R48 to R51, R61 to R63, R75, R111 to R116, R119 to R121, R171, R174, R190, R206 and R207 of the audit before the release. No estimate changes.
- A call whose estimators train no network warns that `device` has no effect (R19).
- The title of the figure of `dimensionality()` says "no reported dimension" or "at most 1 embedding dimension carries 95% of the MI", as the log and the summary do (R206). The default of `plateau_fraction` and two texts of the messages stand in one place (R49).
- Every refusal without scikit-learn or umap-learn gives the line `pip install "neural_mi[viz]"` (R50).
- The legends of the figures say "repeat 0" in place of "run 0" (R51).
- The figure `'axis_curve'`, the key `signed` of `result.view` and the function `estimates` of `neural_mi/analysis/estimate.py` are gone, because no call of the library reached them (R48 and R61).
- The docstrings, the pages, the README and the third tutorial describe what the library does (R50, R61 to R63, R75, R111 to R116, R119 to R121, R171, R174, R190 and R207). Interaction information is the one quantity that is the difference of two conditional mutual informations. The table of the estimators has a row for `'tuba'` and `'nwj'` with measured values.
- The whole suite passes with 5480 tests and 2 skipped.

### Fixed: a message counts the rows, windows, samples and spikes that the call has, names them in the unit of the call and gives the reason that applies (F-88)

- The step repairs the faults R156, R158 to R161, R176 and R197 to R202 of the audit before the release. No estimate and no p-value changes.
- The line and the refusal about a circular shift count the rows of a quantity over time and the windows of a call whose windows stay in place (R156 and R197). They called both samples.
- The line about signals that cover different stretches of time counts the samples and the spikes that no window reads (R158). Under a lag it counted samples that a window reads. A spike at the end of its signal has a line of its own, because a window leaves out a spike at its end. The line about `duration` says that its spikes come at or after that time (R198). The warning about signals without a clock leaves out the samples that a window reads under a lag (R199).
- The line of a lag names the recording a second time for the pairs of one recording beside a third signal (R159).
- The message about dropped windows gives the number of the windows that the call keeps with the setting of the message (R160).
- The warning about filled values counts the rows of a quantity over time (R161). This warning and the warning about labels off their clock count the windows that `equalize_rows` leaves. Each plan of a call raises them once (R200).
- A random split warns only when another row starts inside the span of a held-out row (R176).
- The line about the rows of a pair of channels over time counts the rows that a `stride` leaves to the estimate, so the warning about few rows comes for a pair as well (R201).
- A call whose estimators train no network has no line about training rows that move (R202).
- The whole suite passes with 5462 tests and 2 skipped.

### Fixed: a call reads the same numbers in every form, refuses complex numbers and values that are no numbers, and gives a direct call of an estimator one value on every scale (F-85)

- The step repairs the faults R22, R127, R128, R168, R170, R194 and R195 of the audit before the release.
- An array of objects that are numbers, a big-endian array, an array of long doubles, a view with a negative stride, a tensor that requires grad, a tensor of `torch.bfloat16`, a tensor on a GPU and a list of tensors run in every place that takes numbers (R127, R128 and R194). Each gives the result of the plain array of the same numbers. The places are the samples, the time stamps, the spike times and the labels of a signal, `ksg_mi()`, `ksg_cmi()`, `gaussian_mi()`, `gaussian_cmi()`, `create_dataset()`, `extract_embeddings()` and `nmi.Split(train_indices=..., test_indices=...)`.
- A signal, time stamps or spike times of complex numbers stop a call with the reason (R22). The library read their real part before. `np.column_stack([np.real(x), np.imag(x)])` gives the two parts as two channels. Complex labels run as before.
- Text, dates and objects that are no numbers get the message of the library in every place. The indices of a split can be a range, a tuple, a tensor or a column. A bare number and lists of different lengths are refused as indices. A direct call of an estimator refuses an argument without rows (R194).
- A direct call of `gaussian_mi()`, `gaussian_cmi()`, `ksg_mi()` or `ksg_cmi()` gives one value on every scale of its columns up to the largest number of 64 bits (R168). With one value of 1e200 `gaussian_mi()` returned nan.
- A signal of floats of 16 bits gives no warning of numpy (R170). Under a transform it keeps the digits of the transform, so its estimate is the one of the same numbers in 64 bits (R195). Under `channel_transform='std'` an estimate of the script changes from 1.147810 to 1.147864 bits.
- The whole suite passes with 5294 tests and 2 skipped.

### Fixed: the generators return the exact value of their data, refuse a channel paired with itself and a value without a meaning, warn about an argument that they do not read and describe every argument (F-84)

- The step repairs the faults R99 to R102, R191 and R192 of the audit before the release. All of them are in `nmi.generators`. No generated data change.
- `generate_xor_pair()` returns the right mutual information for every noise (R99). It returned 2.1757 bits for `noise=2e-5` and 17.9099 bits for `noise=1e-6`. The true value is 1 bit. At the default `noise=0.1` the value changes from 0.9999987287 to 0.9999987547 bits.
- `LatentGaussian.mi_rate()` integrates over the whole period (R191). It left out the last interval between two frequencies. On `LatentGaussian.shared()` it returns 1.197658 bits in place of 1.197601 bits, as the slope of `affine_fit()` does. `n_omega=1` is accepted.
- `generate_spike_pair()` returns the information that its windows show (R192). Two levels with the same entry of `counts` cannot be told apart. `count_range=(0, high)` allows windows without a spike. The docstring of `burst_sd` says when the value is an upper bound. The windowed generators return more than 12.7877 bits for a channel that has more. `generate_lagged_pair()` returns the right value for a small noise. Its value for `noise=0.0` is infinite.
- `mi_rate()`, `block_mi()`, `affine_fit()`, `storage_transfer()` and `exact()` of `LatentGaussian` refuse a channel that a call names twice at one offset (R100). `mi_rate(a='y')` compared Y with Y and returned 1.1354 bits. The message names the groups, the channel and the reason.
- The generators check their arguments with the one check of the library (R101). A value without a meaning stops the call with the name of the argument. Examples are a negative or a missing mutual information, a `stay_probability` of 2, a `burn` of -1 and a matrix `Q` that is no covariance. A singular `Q` is accepted. A whole float counts as a whole number.
- `seed=None` draws new data in every generator. `generate_nonlinear_from_latent()` leaves the streams of torch on every device as they are (R101).
- An argument that a call does not read gets the warning about settings without an effect (R101). They are `counts` with `coding='timing'`, `count_range` and `burst_sd` with `coding='count'` and `f_max_hz` with one channel.
- The docstring of every generator describes every argument (R102).
- Tests: 219 new cases in `tests/test_generators.py` and `tests/test_oracle.py`. 158 of them fail on the code before the step. The whole suite passes with 5111 tests and 2 skipped. The script `the_values_of_the_generators.py` of the audit contains its output before and after the step.

### Fixed: a call names the settings of Y for the encoder of Y, counts the weights of the first layer that it builds, warns about an encoder setting that it does not read and checks the encoder of each side (F-89)

- The step repairs the faults R70 to R74, R77 to R79, R124, R145 and R186 to R188 of the audit before the release.
- A message about the encoder of Y names the setting of Y that gave the encoder or its width (R71). The refusal of an unknown `encoder_y`, of a list of widths for DeepSets, of a width that the heads of a transformer do not divide and the warning about `use_bias=False` named the setting of X.
- The refusal of a sequential encoder for rows without a time axis advises `Model(encoder='mlp')`. It says that `Model(n_layers=0)` makes the MLP a linear map (R70). It advised an encoder `'linear'` that the library does not have. The refusal of a value of `activation` in a grid no longer lists `None` among the choices (R72).
- The note on a first layer with more weights than `Model(warn_first_layer_parameters_above=...)` counts the weights of the layer that is built, for the encoder of X and for the encoder of Y (R73). It names what makes the layer of that encoder smaller. A frozen layer is not noted. The note multiplied the size of the input by `hidden_dim` for every encoder. A CNN of width 8 on 3 channels has 72 weights in its first layer. The note said 24.
- `Model(encoder=...)` beside `Model(custom_encoder=...)` and `Model(max_rows_at_once=...)` with `Model(critic='concat')` get the warning about settings without an effect (R74 and R145). A `sweep_grid` over such a setting stops, as a grid over any setting that no configuration reads does.
- `dimensionality(x)` and `mi(x, pairwise=True)` accept a sequential encoder of Y when the window of the call cuts X (R186). They were refused because the check read a signal Y that the call does not have.
- The two diagonal splits of `dimensionality()` check the encoder of each side (R187). `encoder_y='cnn'` ran and stops as `encoder='cnn'` does. `encoder_y='cnn2d'` and the networks of torchvision stopped with an error of torch and stop with a reason. A class of the caller that reads the triangles runs beside any name.
- The checks of the rows and the warning about a depth beside a list of widths read a grid over `custom_encoder` (R188).
- `side_encoders` of `models/factory.py` gives the encoder of each side to every other part of the package (R145). Values, sentences and a check that stood in two places stand in one (R79 and R124). Two arguments without an effect are gone (R78). Docstrings and comments follow the code (R77 and R124).
- Tests: 52 cases in the new file `tests/test_messages_of_the_models.py`. 39 of them fail on the code before the step. The whole suite passes with 4892 tests and 2 skipped. The script `the_messages_of_the_models.py` of the audit contains its output before and after the step. No estimate changes.

### Fixed: a training skips an epoch with NaN for early stopping, counts every epoch from 0, warns when mixed precision has no effect and applies the custom augmentations of a pair last (F-90)

- The step repairs the faults R89 to R98 and R125 of the audit before the release.
- An epoch whose held-out MI is NaN no longer counts toward `Training(patience=...)` (R89). The warning about such an epoch said that early stopping skips it, but the training counted it as an epoch without improvement. A network with a NaN at epoch 2 and `patience=1` stopped after 3 epochs with 0.0003 bits. It trains for its 30 epochs after the step and gives 0.0295 bits. With a small `patience` as well, a network that stays at NaN fails after `Training(max_nan_epochs=...)` epochs in a row.
- Every message counts the epochs from 0, as `best_epoch` does (R92). The warning about an epoch with NaN, the error about a run of such epochs and the line of the log about early stopping counted from 1.
- `Training(use_mixed_precision=True)` warns on a device without CUDA, because mixed precision runs on CUDA only (R91). It said nothing before.
- The joint term of `conditional_mi()` has a pair of signals as its X. The pair gets its custom augmentations after `intensity_scale`, as one signal does (R98). A conditional MI with both augmentations changed from 0.028666 to 0.028540 bits.
- The warning about a top of the held-out curve that comes too fast names the earliest epoch at the top. The warning about a curve that is never above 0 names the epoch of its largest value (R125). Both named the epoch of another value.
- The warning about `Output(track_embeddings='full')` gives the memory of the embeddings of X and of Y. It gave that of one signal (R93).
- Inside the package, the arguments of the split and of the spectrum have the names of the settings: `train_fraction`, `n_test_blocks`, `split_gap_fraction` and `embedding_whitening_method` (R97). The text about an evaluation in blocks, the number of these blocks and the table of the schedulers each stand in one place (R95). A refusal that no call reached is gone. So are the metrics `effective_rank` and `spectral_entropy`, because no result reports them (R96). Docstrings and comments follow the code (R90 and R94).
- Tests: 15 cases in the new file `tests/test_messages_of_a_training.py`. 10 of them fail on the code before the step. The whole suite passes with 4840 passed and 2 skipped. The script `the_messages_of_a_training.py` of the audit contains its output before and after the step.

### Fixed: a call warns about more components than channels, leaves a failed restart out of every comparison, leaves no semaphore and no open file behind and refuses more chunks than rows with the reason (F-86)

- The step repairs the faults R104, R106, R107, R109, R110 and R178 of the audit before the release. It also repairs the fault R184 that the step found. No estimate changes.
- `nmi.transforms.PCA(n_components=...)` with a count above the channels of a signal keeps every component. The call warns about it after the step (R104). For `n_components=10` it says "PCA(n_components=10) exceeds the 3 channels of `x`, so PCA keeps every component. A signal has as many components as channels." It said nothing before.
- A restart of `dimensionality()` that failed to train takes no part in the comparison of the restarts, wherever it stands among them (R106). With the values NaN, 0.5 and 1.0 the call gave no warning about restarts that differ, and `embeddings_at_reported_dim` was `None`. The call warns after the step and keeps the embeddings of the best restart.
- A script with `n_workers` above 1 ended with the line of Python "There appear to be 4 leaked semaphore objects to clean up at shutdown" (R110). Each worker made a semaphore for the lock of its progress bars, and the pool stopped the worker before it released the semaphore. A worker uses a lock between its threads after the step. The line is also gone after an error in a task and after an interrupt.
- A call with workers closes the script that it reads to find the `__main__` guard (R109).
- A rigorous call with more chunks than rows stops with `nmi.InsufficientDataError` and the reason, such as "Rigorous(n_chunks=...) contains 20, but only 19 rows reach the estimator. Each chunk needs at least one row. Use smaller values of n_chunks or more data." (R178). On windows it stopped with "index 0 is out of bounds for axis 0 with size 0". On rows as given it stopped with a message of the estimator.
- The refusal of the Gaussian estimator for too few rows says "It got 1 row of 8 dimensions". In a rigorous call it said "The call gives 1 rows of 8 dimensions" of a chunk (R184).
- The engine loses two lines that no call reached (R107).
- The step adds 41 cases to `tests/test_dimensionality.py`, `tests/test_preprocessing.py`, `tests/test_rigorous_diagnostics.py`, `tests/test_parallel.py` and `tests/test_main_guard.py`. 23 of them fail on the code before the step. The whole suite passes with 4824 passed and 2 skipped. The script `the_workers_the_restarts_and_the_chunks.py` of the audit contains its output before and after the step.
- The step found two entries (R184 and R185). R185 is open. With workers, the bars of the trainings are drawn over the bar of the list.

### Fixed: the figures, the summary and `best` of a result give the reason of a refusal, write a missing value as the grid does and leave no empty figure open (F-87)

- The step repairs the faults R118, R133, R134, R135, R136 and R138 of the audit before the release. It also repairs the faults R180, R181 and R182 that the step found. No estimate and no other value of a result changes.
- The heatmap of a grid that writes a value twice stopped with "Index contains duplicate entries, cannot reshape", an error of pandas (R134). For `sweep_grid={'hidden_dim': [4, 8, 4], 'embedding_dim': [2, 4]}` it says after the step "A heatmap has one cell for each pair of values of hidden_dim and embedding_dim, but 2 rows have hidden_dim=4 and embedding_dim=2. plot(kind='bar') and plot_sweep_bar() draw every row."
- `result.plot(kind='line')` of a result over two swept keys drew one line through every row (R136). For `sweep_grid={'hidden_dim': [4, 8], 'embedding_dim': [2, 4]}` its points stood at x = 4, 4, 8 and 8. It stops after the step and names the two keys. A key with one value needs no axis, so `{'embedding_dim': [2], 'hidden_dim': [4, 8]}` gives a line over `hidden_dim`. Its two points stood at x = 2 before.
- `Results.compare()` drew a curve over `hidden_dim` and a curve over `embedding_dim` on one axis with the name "Embedding Dim" (R181). It stops after the step and names the key of each result. It draws results whose other keys have one value. It refused them before.
- The refusals of `plot(kind=...)`, `plot_embeddings(method=...)` and `animate(reduction=...)` have the one form of a wrong value (R135). `plot(kind='pie')` says "plot(kind=...) must be one of 'line', 'heatmap' or 'bar'. It is 'pie'." It said "Unknown kind='pie'. Expected 'line', 'heatmap' or 'bar'." A value of another type stops with a `TypeError`.
- The refusal of `result.best` names the reason of its result (R138). It told a result of `coding_precision()` that an estimator without a network holds out no rows and that the gamma ladder reports a fit. The call used neither.
- A missing value of a swept key reads `None` in the figures and in `result.summary()` (R133). For `sweep_grid={'norm_layer': [None, 'layer']}` they wrote "nan" under pandas 3.0.5.
- `result.summary()` of `coding_precision()` prints "Coding precision τ: (none)" when the MI never fell below the threshold (R182). It printed no line for the precision.
- A call of `result.plot()` or `Results.compare()` that stops leaves no empty figure open (R180). `result.plot(config_id=9)` on a result with two configurations left one.
- `reference/USING.md` says what a line and a heatmap need. It gives the arguments and the return value of each function of `neural_mi.visualize` (R118). Its table of these functions gains `plot_sweep_heatmap()` and `plot_sweep_bar()`.
- The step adds 34 tests with 51 cases in `tests/test_refusals_of_a_result.py`. 29 of them fail on the code before the step. The whole suite passes with 4782 passed and 2 skipped. The script `the_figures_and_the_summary.py` of the audit runs 84 calls and contains its output before and after the step.
- The step found four entries (R180 to R183). R183 is open. A table of a result has NaN where the grid wrote `None`.

### Fixed: the training follows the written rules on the network of an epoch, the scheduler, the split, the augmentations and the ceiling of InfoNCE (F-83)

- The step repairs the faults R81, R82, R84 to R88 and R117 of the audit before the release. It also repairs the faults R172, R173 and R177 that the step found. One kind of call returns another estimate. Its scheduler is the class `ReduceLROnPlateau`, or a class of it that takes a `mode`. The caller gives no `mode` in it. A blocked split without room for its blocks returns an estimate in place of an error. Every other estimate stays.
- `coding_precision()` scored the network of the best epoch when its estimate came from an earlier epoch (R81). This is the case under `Evaluation(peak_fraction=...)` below 1. X has 1500 rows of four channels and Y is X plus 0.3 times noise. `nmi.coding_precision(x, y, corruption_levels=[0.25, 0.5, 1, 1.5, 2, 3], training=nmi.Training(max_epochs=40), evaluation=nmi.Evaluation(peak_fraction=0.5))` reports the estimate 3.3848 bits before and after the step. Its row for the level 0 gave 6.2130 bits and gives 3.3848 bits after the step. The coding precision changes from 2.0 to 1.5. The trainer keeps the state of the epoch of the estimate (`TrainingRun.estimate_state`). The function loads it before the first level.
- The class `ReduceLROnPlateau` lowered the learning rate while the held-out MI rose (R82). The name `'plateau'` builds it with `mode='max'`. The class kept the default of torch, `mode='min'`. X has 1200 rows of six channels and Y is the first three channels plus 0.5 times noise. `nmi.mi(x, y, training=nmi.Training(max_epochs=60, patience=60, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau))` returned 2.1218 bits and returns 3.3167 bits after the step, the estimate of the name. A `mode` in `Training(scheduler_params=...)` replaces the mode of the library. A class of the caller that takes no `mode`, or passes one itself, keeps its own.
- A blocked split without room for its blocks stopped with an error of numpy (R84). `nmi.mi(x, y, split=nmi.Split(train_fraction=0.2, n_test_blocks=60), training=nmi.Training(max_epochs=3))` on 100 rows stopped with "Cannot take a larger sample than population when 'replace=False'". After the step it warns that the blocks have no room, splits the rows at random and returns 0.003370 bits. When its rows share samples it also gives the warning of a random split. The split is the one of `Split(split_method='random')` with the same seed.
- A share of training rows below one row stopped with an error of torch or of numpy (R177). `nmi.mi(x, y, split=nmi.Split(train_fraction=0.05))` on 15 rows stops after the step with "Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows." `dimensionality()` gives the same message in place of its own.
- `decoder_recon_loss` paired the critic of the best epoch with the decoders of the last epoch (R85). `nmi.mi(x, y, model=nmi.Model(use_decoder=True, reconstruction_weight=1.0), training=nmi.Training(max_epochs=80, patience=80, learning_rate=5e-3))` on 300 rows has its best epoch at 19. It reported a loss of 0.3870 and reports 0.0759 after the step. The state of an epoch contains the critic and its decoders (`Trainer.state`).
- `random_rotation_90` on rows that are not square and `random_crop` with a padding that a side cannot reflect stopped with an error of torch (R86). Each stops after the step with a message that gives the size of the rows. `gaussian_blur` with an even `kernel_size` used a kernel one larger without a message. It warns after the step and returns the same estimate.
- The warnings about a ceiling came for SMILE, TUBA and NWJ as well (R87 and R172). These estimators have no such ceiling. `nmi.mi(x, y, estimator=nmi.Estimator('smile'), ...)` on 400 rows returned 21.78 bits and warned that the chosen epoch may be unreliable, because the held-out curve lay above 5.32 bits. After the step only InfoNCE gives these warnings, in an estimate, in a rigorous call and in `dimensionality()`. A rigorous call with SMILE on 1200 rows returns 9.283 bits before and after the step. Its `is_reliable` changes from False to True and its `saturated_gammas` from [1, 2, 3, 4] to []. A call that sets `Evaluation(warn_ceiling_fraction_above=...)` or `Evaluation(warn_saturated_epoch_fraction_above=...)` with one of these estimators warns that the setting has no effect. A `sweep_grid` over one of them is refused there. `has_log_n_ceiling` of `neural_mi/estimators/__init__.py` is the one place that says which estimator has the ceiling.
- A random split gave no warning for windows that move (R88). Under `Training(use_random_window_offset=True)` a training window moves by less than one step at each epoch and reads samples of the window after it. `nmi.mi(x, y, window_size=10, split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=2))` warns after the step that a held-out row shares samples with the row before it. With `step_size=5` its warning names 3 rows in place of 2.
- `reference/MESSAGES.md` gave every estimator a ceiling at the logarithm of the scored rows (R117). It gives the ceiling to InfoNCE after the step. `reference/USING.md` and `reference/THEORY.md` restricted the check of the ceiling in the rigorous correction to plain MI (R173). They name the joint term of a quantity of several terms after the step.
- The step adds `tests/test_training_of_a_network.py` with 40 tests and 141 cases. 96 cases fail on the code before the step. `tests/test_held_out.py` gains one test with 4 cases. 3 of them fail on the code before the step. The whole suite passes with 4731 passed and 2 skipped.
- `rules_as_checks.py` gains seven kinds of check. They are "the level zero of a precision sweep", "a scheduler by its class", "the decoders of the best epoch", "the ceiling of an estimator", "blocks without room", "rows that share samples" and "the error of a call that stops". The script runs 2312 checks on 1690 recorded calls and none fails. On the code before the step 146 fail, all of them in the new kinds. 145 of the 1690 calls return something else after the step. Each of them is a call that an item of the step names. The 142 calls of the wider record return the same before and after the step.
- The kept script `plan/part2/established/audit_before_release_probes/the_training_of_a_network.py` runs 197 calls in eight parts and prints them for the code before the step and after it. 94 calls return something else after the step or give other messages. 37 calls stop before the step and 28 after it.
- The step found 8 entries (R172 to R179 of `plan/part2/7_audit_before_release.md`) and repairs R172, R173 and R177. R174 is about the words of a page, R176 about the words of a warning and R178 about a rigorous call with more chunks than rows. R175 and R179 wait for the owner. R175 is the treatment of an even kernel. R179 is the margin of the warning about rows that share samples.

### Fixed: a quantity over time preprocesses and checks its signals in the precision of the caller (F-82)

- The step repairs the fault R163 of the audit before the release. It also repairs the fault R169 that the step found. A quantity over time is a function that builds its rows from offsets in time, such as `transfer_entropy`. It read an array and a record of a continuous signal as floats of 32 bits before the preprocessing and the check of the signals. After the step it reads them in the type that keeps every value of the caller, as `mi` does. Its rows are floats of 32 bits as before. The estimate of a quantity over time under a preprocessing changes for floats of 64 bits and for whole numbers of more than 16 bits, in an array or in a record. Every other estimate stays.
- The series of an array of 64 bits were floats of 32 bits (R163). X is 1e6 plus 1e-3 times a drive in 4000 samples. Y follows the drive one sample later, so the transfer entropy from X to Y is 0.5 bits. Every sample of X is 1e6 in 32 bits. `nmi.transfer_entropy(source=x, target=y, history_window=1, preprocessing=nmi.Preprocessing(channel_transform='std'), estimator=nmi.Estimator('gaussian'))` returned 0.0000 bits and warned "The signal `source` has constant channel(s) [0]." After the step it returns 0.5020 bits, the value that the same call returned for tensors of 64 bits. `nmi.mi(x, y, lag=1, window_size=1)` with the same settings returns 0.5022 bits before and after the step. `as_tensor` of `neural_mi/data/arrays.py` gives the series of an array the type of `float_type_of`. This type is floats of 64 bits for floats of 64 bits and for whole numbers of more than 16 bits.
- The series of a record of a continuous signal were floats of 32 bits (R169). The call above returned 0.0000 bits for `nmi.Continuous(x, sample_rate=1)`, for records with time stamps, for records with a pause and for records with an interpolation. After the step it returns 0.5020 bits. With a pause of 40 steps it returns 0.5019 bits. The plan of the grid of a quantity over time takes `in_single_precision=False` (`RowPlan`). Both routes of the plan then cut the windows of a continuous stream in the type of `float_type_of`. Every other plan keeps floats of 32 bits, so the rows of `mi` and of `create_dataset` are unchanged.
- For a signal of 64 bits near zero the estimate of a quantity over time under a preprocessing can change in its last digits. The transform is fitted on the values of 64 bits and its result is rounded to 32 bits once, at the rows. Part 4 of the kept script of the step has signals of the scale 1 in 4000 samples. The largest change with the Gaussian estimator there is from 0.502059237 to 0.502058770 bits, for a signal 1000 away from zero under `'std'`. With KSG it is from 0.501002277 to 0.501014705 bits under `time_transform='ar'`. A network of 20 epochs returns 0.486974 bits and returned 0.487133 bits before the step. Each of these calls returns after the step what it returned for a tensor of 64 bits before it.
- Without a preprocessing the rows are the same numbers of 32 bits, so the estimate stays. The check of the signals reads the series of 64 bits. For the signal far from zero it warns "Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero." Before the step it warned about a constant channel there.
- No page changes what it says of the behaviour. `reference/MESSAGES.md` names `Preprocessing(channel_transform='std')` as a way to keep the variation of a channel far from zero. A quantity over time follows this sentence after the step.
- The step adds `tests/test_precision_of_a_quantity_over_time.py` with 12 tests and 208 cases. 109 cases fail on the code before the step. Two existing tests compared the series of a quantity over time with values of 32 bits. After the step one of them compares the series with the samples of the caller and the other rounds the series to 32 bits. The whole suite passes with 4585 passed and 2 skipped.
- `rules_as_checks.py` gains a fourteenth kind of check, "the mean of a signal far from zero". Under a channel transform a call on signals far from zero must return the estimate and the warnings of the call on the same signals with their means subtracted before the call (192 comparisons). On the code before the step 144 of them fail. Of the 1164 calls of the record of the step F-81, 8 return something else. Each is a transfer entropy from a channel of one value. It returns 0 bits before and after the step and gives or loses the warning that its estimate is negative. The 142 calls of the wider record return the same before and after the step.
- The kept script `plan/part2/established/audit_before_release_probes/the_precision_of_the_series_of_a_quantity_over_time.py` runs 269 calls in six parts and prints them for the code before the step and after it. 94 calls return something else after the step. 8 calls stop before the step and after it.
- The step found 3 entries (R169 to R171 of `plan/part2/7_audit_before_release.md`) and repairs R169. The two others are entries on messages. A call on a signal of floats of 16 bits shows the warning of numpy "overflow encountered in cast" (R170). A call warns that an estimate is negative when the measured value is -2.56e-15 bits (R171). None of them waits for the owner.

### Fixed: the library refuses a value that is NaN or infinite in a direct call of an estimator and judges a channel of one value as constant whatever its value (F-81)

- The step repairs the faults R153 and R149 of the audit before the release. It also repairs the fault R162 that the step found. A direct call of `ksg_mi`, `ksg_cmi`, `gaussian_mi` or `gaussian_cmi` on rows with a value that is NaN or infinite stops with the message of a call. A call whose signal of 64 bits has a channel of one value warns that the channel is constant. An estimate changes where a transform read the rounding of the mean of such a channel. This is the case under `channel_transform='std'`, `'zca'` or `'pca'`, under `time_transform='ar'` and in a direct call of KSG. Each such estimate becomes the estimate that the same call returned for a channel of the value 5.
- A direct call of an estimator read rows with a value that is NaN or infinite (R153). With one NaN in its first argument, `ksg_mi(x, y)` returned 0.2718 nats on 400 rows. The rows without the NaN give 0.2357 nats. `gaussian_mi(x, y)` returned nan after a warning of numpy. With `gaussianize=False`, `ksg_mi` stopped with "data must be finite, check for nan or inf values". After the step each of the four functions stops with "`x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call." `refuse_not_finite` of `neural_mi/data/arrays.py` is the one place of this refusal. A direct function computes in 64 bits, so it reads a value of 1e39 as it did before the step.
- A channel of one value counted as a channel that varies when the arithmetic gave it a standard deviation above zero (R149). In 64 bits the mean of 2000 values of 0.1 is not 0.1. `Standardize` divided such a channel by 1.39e-17 and gave -1 in every row. `ChannelScaling.fit` divided it by 1.39e-17. The check of `nmi.mi(x, noise, estimator=nmi.Estimator('gaussian'))` gave no warning "has constant channel(s)" and logged "`x`: 1 channel, scale 1.39e-17 to 1.39e-17". After the step `constant_channels` reads the smallest and the largest value of each channel beside its standard deviation. Each of the three readers leaves the channel unscaled. The check warns "The signal `x` has constant channel(s) [0]." The value 5 and an array of 32 bits under the check gave this outcome before the step.
- `ZCA`, `PCA` and `ARWhitening` kept the rounding of the mean of a channel of one value in the channel (R162). The estimate of a call then depended on the value of a constant channel. With a Y that follows the other channel of X in 2000 rows, `nmi.mi(x, y, preprocessing=nmi.Preprocessing(time_transform='ar'), estimator=nmi.Estimator('gaussian'))` returned 0.502966 bits for the values 0.1, 0.3 and 0.7 of the constant channel and 0.502902 bits for the value 5. After the step it returns 0.502902 bits for the four values. The three transforms and `Standardize` read the mean of a channel from `_mean` of `neural_mi/transforms.py`. The mean of a channel of one value is that value there.
- A direct call of KSG scales each column with `Standardize`, so it follows the change. `ksg_cmi([noise, 0.1], y, z, exclusion_window=0)` with a conditioning column of the value 0.3 returned 0.3429819 nats and returns 0.3429836 nats, the estimate of the value 5. `ChannelScaling.fit` without centring and `Copula` are unchanged.
- `reference/USING.md` says of the direct functions of both estimators that they refuse rows with a value that is NaN or infinite. The docstrings of `ZCA`, `PCA` and `ARWhitening` say what the transform does with a constant channel.
- The step adds 13 tests with 111 cases to `tests/test_validation.py`, `tests/test_preprocessing.py`, `tests/test_input_scaling.py` and `tests/test_ksg.py`. 60 cases fail on the code before the step. The whole suite passes with 4377 passed and 2 skipped.
- `rules_as_checks.py` gains two kinds of check. The kind "the value of a constant channel" compares the estimate and the warnings of a call for the values 0.1, 0.3 and 0.7 of a constant channel with those for the value 5 (324 comparisons). The kind "the refusal of a direct call" compares the refusal of each direct function with the refusal of `nmi.mi` or of `nmi.conditional_mi` on the same rows (30 comparisons). On the code before the step 53 of the 324 and all of the 30 fail. The 702 calls of the record of the step F-80 and the 142 calls of the wider record return the same before and after the step.
- The kept script `plan/part2/established/audit_before_release_probes/values_that_are_not_finite_and_channels_of_one_value.py` runs 375 calls in five parts and prints them for the code before the step and after it. 39 calls stop before the step and 85 after it.
- The step found 7 entries (R162 to R168 of `plan/part2/7_audit_before_release.md`) and repairs R162. R163 waits for a step of its own. A quantity over time preprocesses and checks an array of 64 bits in 32 bits. `nmi.transfer_entropy` under `channel_transform='std'` then returns 0.0000 bits for a signal that lies far from zero. `nmi.mi` returns 0.5023 bits on the same signals. Two entries wait for the owner. They are the rows of five axes (R151) and the estimate of KSG after a monotone change of a column with a few values far from the others (R164).

### Fixed: a call of the pairs of one recording describes the recording once and counts each of its windows once (F-80)

- The step repairs the fault R154 of the audit before the release. No estimate and no row changes. The messages change for a call with `pairwise` on one recording under a lag. Under a lag such a call reads the recording a second time, the lag later. Its messages described each of the two reads as the signal `x`.
- The message about dropped windows described the recording twice and gave a count that no call keeps. A recording of two channels has 600 samples at the times 0 to 299 and 700 to 999. `nmi.mi(x, pairwise=True, window_size=5, lag=5)` logged "81 of 198 windows were dropped (41%)". It said twice that the pause lies inside 80 of them and that `x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5)` "keeps 118 of the 198 windows". The call with that setting keeps 198 windows. The message now describes the recording once, counts the pause inside 81 windows and says that the setting "keeps 198 of the 198 windows".
- The counts over the kept windows were the counts of one read each. They are now the counts of the signal. Each window of the recording counts once. At a lag of a whole number of steps these are the counts of the call without a lag. The recording with the setting that fills its pause said twice at `lag=5` that "400 values" are no recorded sample. It now says so once. At another lag the second read has windows of its own, so both sets of windows count. At `lag=2` the call now gives 800 filled values in 396 windows. The windows across a missing sample, the labels stamped far from their slot, the spikes beyond `max_spikes_per_window` and the spikes at the start of their window are counted in the same way.
- Other messages gave the recording twice, as in "`x` has 600 samples, `given` has 500 and `x` has 600". They are the line of the data check, the warnings of the check, the warning about arrays of different length, the warning about a setting of the record that no window reads, the line about spikes after `duration`, the warning of an estimator that reads the covariance and three stops. Each now gives the recording once. The warning about a window that is no whole number of samples named "the signals `x` and `x`" or showed one text for each read. It now shows one text.
- Two messages no longer show in some calls. The warning about spikes at the start of their window read the share of one read. Two spike trains of 40 spikes each warned at `lag=0.5` about "1 of the 63 spikes" (1.6%). The share of the signal is 1 of 125 spikes (0.8%), below `warn_window_start_spike_fraction_above=0.01`, so the call no longer warns. The line of the log about the spikes that no window reads is not written where the second read reaches the spikes that the first leaves out.
- `streams_of_each_signal` of `neural_mi/messages.py` is the one place that says which streams of a call read one signal. Every message of this step reads it.
- The step adds `tests/test_one_recording_under_a_lag.py` with 51 test cases. 38 of them fail on the code before the step. `established/rules_as_checks.py` gains an eleventh kind of check. It asserts that no message of a call with `pairwise` on one recording describes a signal twice (32 calls). It fails in 16 calls on the code before the step. `established/audit_before_release_probes/messages_of_one_recording_under_a_lag.py` runs 82 calls. Its docstring contains their output before and after the step. 48 calls differ. 45 of them are calls of one recording under a lag. The 70 calls that return a result return the same estimates.
- The step found four entries on messages (R158 to R161 of `plan/part2/7_audit_before_release.md`). None of them waits for the owner.

### Fixed: the permutation test of the pairs of a quantity over time moves the rows that each pair built, reads no row without a sample and checks the room of these rows (F-79)

- The step repairs the fault R155 of the audit before the release and two faults with the same cause. The values of the trials change for the calls of `transfer_entropy` and of `conditional_transfer_entropy` with `pairwise`, two signals and a permutation test. The `p_value` of such a call can change with them. A pair now returns the `p_value` and the trials of the call of its two channels as two signals. No estimate changes.
- A trial moved the series of X on the grid in time. Each pair then built its rows from the moved series. On a recording with a pause the series has rows without a sample. The moved series put them into rows that the pair kept. Two recordings of two channels have 600 samples at the times 0 to 299 and 700 to 999. `transfer_entropy(source=x, target=y, pairwise=[(0, 1)], history_window=3)` with the Gaussian estimator and four trials returned 0.4454 bits and no `p_value`, because 121 to 399 of the 594 rows of each trial had a value that is no number. It now returns a `p_value` of 0.2 and the trials 0.0003, 0.0025, 0.0019 and 0.0047 bits.
- On one clock a pair had other trials than the call of its two channels. On the same recordings at the times 0 to 599 the pair returned the trials 0.0023, 0.0013, 0.0014 and 0.0059 bits. It now returns 0.0040, 0.0022, 0.0027 and 0.0010 bits. In each trial of a circular shift 3 of the 597 rows of X of the pair were no row of X of the observed value. Under the block shuffle 293 to 299 of them were none. Every row of X of a trial is now a row of X of the observed value. For two arrays of 300 samples without time stamps the `p_value` of the pair was 0.8 and is 0.6.
- The room of a circular shift was counted on the series. Two arrays of 12 samples give a pair 9 rows with `history_window=3`. With `Permutation(min_shift_fraction=0.45)` the call ran. Each trial moved the series by 6 samples. It now stops with "leaves no circular shift of the 9 samples", as the call of its two channels does. The log gives the bounds for the rows of a pair.
- `_trial` of `analysis/permutation.py` gives the move of a trial to the producer of the pairs of a quantity over time. `_plan_of_a_pair` of `analysis/pairwise.py` moves the rows of X that the pair built with `moved_by_trial`, the function that moves the plan of every other call. Every pair starts its draw from the seed of the trial.
- The step adds 27 test cases in `tests/test_permutation.py`. All of them fail on the code before the step. `established/rules_as_checks.py` gains a tenth kind of check that compares the permutation test of each pair with the test of the call of its two channels (32 calls). It fails in 16 calls on the code before the step. `established/audit_before_release_probes/trials_of_the_pairs_of_a_quantity_over_time.py` runs 122 calls. Its docstring contains their output before and after the step. 47 calls differ. Each of them is a call of the pairs of a quantity over time.
- The step found two entries (R156 and R157 of `plan/part2/7_audit_before_release.md`). The log and the stop of a circular shift call the rows of a quantity over time samples (R156). The pairs of one recording stop a permutation test because the two sides of a pair "move together". After the step this reason is true only for `mi` and `conditional_mi` without a lag (R157). The page states the stop, so it stays and the entry waits for the owner.

### Fixed: the pairs of one recording drop a row that reads a missing row through either channel, count the rows of the recording once and stop when no row is left (F-78)

- The step repairs the fault R152 of the audit before the release and two faults with the same cause. The estimate of a pair of one recording changes when the recording has rows without a sample and the call has no lag. No other estimate changes.
- `transfer_entropy(x, pairwise=True)` and `conditional_transfer_entropy(x, given=w, pairwise=True)` kept a row that reads a missing row of the recording through the second channel of a pair. The marks of the missing rows had the name of the stream `x`, but the second channel of a pair is the series `y`. A recording of two channels has 60 samples at the times 0 to 29 and 400 to 429. With `history_window=5` the pair built 51 rows, one of them without a value as the future of the target. It returned 0.0000 bits with KSG and no estimate with the Gaussian estimator. It now builds 50 rows and returns 0.0044 and 0.1965 bits, the values of the call of its two channels as two signals. A network failed to train on the rows of such a pair and trains now.
- Under a lag the rows were right, but the message described the recording twice. `transfer_entropy(x, pairwise=True, history_window=5, lag=2)` counted the pause inside 374 and inside 375 of the 423 rows. Its two remedies ended with "keeps 48 of the 423 rows" and "keeps 49 of the 423 rows", although both name the same setting. The message now describes the recording once. It counts the pause inside 377 rows. Its remedy "keeps 423 of the 423 rows". The recording with that setting keeps 423 rows. A recording that an interpolation fills said twice that 370 values of its kept rows are no recorded sample. It says so once.
- A pair whose rows all read a missing row ran on rows without a value. A recording at half the rate of a third signal returned 0.0000 bits with `history_window=1` from 119 rows that all had no value as the future of the target. The call now stops with "No row of the quantity is left", as the call of the two channels as two signals does.
- `MissingRows.parts` of `data/offsets.py` gives the stream of each series that is a part of a stream of another name. `_reads` adds the offsets of such a series to the offsets of its stream, so the builder of the rows, the stop and the message read the same offsets. `_plan_of_a_pair` names the second channel of a pair of one recording as a part of the stream `x`.
- The step adds 12 test cases in `tests/test_recorded_rows.py` and `tests/test_dropped_windows.py`. It changes one test of the step F-76 that asserted "374 of 425", the count of the fault. 12 of the 13 cases fail on the code before the step. `established/rules_as_checks.py` gains a ninth kind of check that compares each pair of a call with `pairwise` with the call of its two channels (32 calls). It fails in 4 calls on the code before the step. `established/audit_before_release_probes/pairs_of_one_recording_with_a_pause.py` runs 66 calls. Its docstring contains their output before and after the step. 23 calls differ. Each of them is a call of the pairs of one recording of a quantity over time.
- The step found two entries that wait for a step of their own (R154 and R155 of `plan/part2/7_audit_before_release.md`). Under a lag `nmi.mi(x, pairwise=True, window_size=5, lag=5)` describes one recording twice in its message (R154). A trial of the permutation test of `transfer_entropy(source=x, target=y, pairwise=...)` reads rows without a sample when the recording has a pause, so the test returns no `p_value` with the Gaussian estimator (R155).

### Fixed: the models and the estimators leave out a column of one value, give the reason when they stop and run the settings that they accept (F-77)

- The step repairs the faults R66, R68, R69 and R144 of the audit before the release, the fault R67 apart from one part and the message of R146. Two kinds of numbers change. A direct call of `gaussian_mi`, `gaussian_cmi`, `ksg_mi` or `ksg_cmi` on rows of 64 bits with a channel of one value returns another number. The reconstruction loss of an image of one row of pixels changes under an MLP decoder. No estimate of a call on channels that vary changes.
- A channel with one value in every row changed the value of a direct call of an estimator on rows of 64 bits. In 64 bits the mean of 2000 values of 0.1 is not 0.1, so the standard deviation of such a channel is 1.39e-17 and not zero. `gaussian_mi(x, y)` of independent rows with such a channel returned 6.5612 nats and returns 0.0000 nats. `ksg_mi(x, y)` on the same rows stopped with the message of too few neighbours and returns -0.0005 nats. A function of the library passes rows of 32 bits to its estimator, so its numbers did not show the fault. `transforms.columns_without_variance` is the one place that says which columns have one value in every row.
- A KSG call with `exclusion_window='auto'`, the default, on rows without a column that varies stopped with a message about a value that the caller did not write. `nmi.active_information_storage(constant, history_window=2, estimator=nmi.Estimator('ksg'))` named `exclusion_window=149` after 148 warnings of NumPy of each of two kinds. The call now stops with "No column of these rows varies, so the rows have no autocorrelation time." and gives no warning of NumPy.
- `extract_embeddings` returned embeddings for rows with other channels than the rows of the training when the network could read them. The scaling of the input repeats a row of one channel for every channel of the training. An encoder that flattens its rows reads the values of other channels in the place of its own. The call refuses such rows with the form of the rows of the training. An `IndexError` of torch becomes the same `ValueError` as a `RuntimeError`. Of the 207 calls of the script of the step, 29 stop with the `ValueError` of the library after the step and not before it.
- Four settings of a model that a call accepts stopped the call with an error of torch or returned no estimate. `Model(use_decoder=True)` with an MLP decoder stopped on an image in the reconstruction loss. For an image of one row of pixels the loss compared each image with the reconstruction of every row of the batch. `Model(encoder='tcn', kernel_size=1)` and `Model(encoder='transformer')` with an odd `hidden_dim` stopped with an error of torch. `Model(encoder='lru', dropout=1.0)` returned no estimate. All four run. Of the 48 calls of the script, 23 run where they stopped with an error of torch.
- A direct call of `smile_lower_bound` checks `clip` as `nmi.Estimator('smile', clip=...)` does. `clip=True` returned -1.1358 nats, `clip=-1.0` returned 0.2836 nats and `clip=float('nan')` returned NaN. Each of them is refused with the reason.
- An image among the three signals of `conditional_mi` or of `interaction_information` stopped the call with an error of torch. The encoder of X embeds the third signal, so an image as the third signal or as a part of X is checked as an image of `x` is. Of the 113 calls of the script, 5 run where they stopped with an error of torch and 13 stop with a message of the library.
- The step adds 52 test cases in eight files. 43 of them fail on the code before the step. `established/audit_before_release_probes/rows_that_a_model_or_an_estimator_cannot_read.py` runs the calls of every item. Its docstring contains their output before and after the step. `a_channel_of_one_value_in_rows_of_32_bits.py` in the same folder scans 400 pairs of channels of one value in rows of 32 bits.
- Four points wait for the owner: whether a KSG call on rows without a column that varies runs (R146), whether `extract_embeddings` reads rows with another number of values in a channel (R67), the seed of the tie-breaking noise of a direct call of KSG (R148) and the Gaussian estimate of a channel that the check of the signals calls constant (R150). The step found four entries that wait for a step of their own (R149, R151, R152 and R153 of `plan/part2/7_audit_before_release.md`). R152 is a fault of `transfer_entropy(x, pairwise=True)` on one recording with a pause. A pair keeps one row that reads a missing sample.

### Fixed: an analysis reports the studentised residual of its fit, says which rows its pairs drop, checks each side against the encoder that embeds it and announces the networks that it trains (F-76)

- The step repairs the faults R52, R53 and R55 to R60 of the audit before the release and two faults that it found in the same code (R140 and R141). `max_residual` and `has_large_residual` of every rigorous result change. `leverage` and `has_high_leverage` change for a fit through two values of gamma. No estimate, no error and no value of `is_reliable` changes.
- `max_residual` of a rigorous fit was no studentised residual. The code asked the weighted fit of statsmodels for its influence measures. Such a fit has none, so another formula always ran. It divided the unweighted residuals by the root of the weighted mean square. `has_large_residual` was set in 990 of 1000 straight ladders of 15 rungs. `max_residual` is now the largest externally studentized residual of the weighted fit. The flag is set in 472 of these ladders. For `nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4]), estimator=nmi.Estimator('ksg'), seed=0)` the value was 2.580 and is 1.766. `reference/THEORY.md` now gives the measured reason for which the flag does not enter the test of reliability.
- The check of the leverage compared an intercept with a slope when the rungs without gamma = 1 lay at one value of gamma. The rungs 1.00, 0.99 and 0.99 at gamma 1, 2 and 2 gave a leverage of 0.51 and the warning about the rungs at gamma = 1. The check now needs two values of gamma without gamma = 1. Such a fit has a leverage of NaN and no flag. It was unreliable before the step and stays so, because it found no linear region.
- `transfer_entropy` and `conditional_transfer_entropy` with `pairwise=True` said nothing about the rows that they dropped. On two signals with a long pause the call without pairs warned "375 of 425 rows were dropped (88%)" and "Only 50 rows reach the estimator". The call with pairs gave neither warning. It now writes the same line of the log and gives the same two warnings.
- `conditional_mi(a, b, given=w, pairwise=True)` and `conditional_transfer_entropy(source=a, target=b, given=w, pairwise=True)` named their second signal `x` in a refusal and in a warning. They name it `y` and `target`.
- A trial of a permutation test warned "1 of 2 repeats produced nothing (reported as 0) and are left out of estimate_mean and estimate_std" for a repeat of its own. The summary of the repeats of a trial now runs with the warnings off, as the networks of the trial do.
- `dimensionality(channel_split_method='diagonal')` and `'antidiagonal'` on an image that is one pixel high left one side without a pixel and returned 0.0. They refuse such an image with the text of `'horizontal'`.
- An image as Y and an encoder of images on rows of Y were not checked. `nmi.mi(rows, image, model=nmi.Model(encoder='cnn'))` and `nmi.mi(image, rows, model=nmi.Model(encoder='cnn2d'))` stopped with an error of torch. They stop with the refusal of the library. It names `y` and advises `Model(encoder_y=...)`.
- The checks of the rows of a side no longer read an encoder that the call does not build. Under `critic='concat'`, with `custom_encoder` and with `custom_critic` a call was refused or warned because of `Model(encoder=...)`. Of the 286 calls of the script of the step, 39 run where they were refused and 12 lose a warning about rows of four axes. No call that ran before the step stops after it. `models.factory.library_encoders` is the one place that says which encoder of the library embeds each side.
- `dimensionality()` without `y` announced a fifth of the networks that it trains. For rows of 8 channels with two embedding sizes it announced 3 networks and trained 15. It announces 15. The count reads the number of the random splits from the place that makes them. It also reads the number of the channels. Rows of 4 channels have 3 different splits, so the call with `n_channel_splits=10` announces 9 networks where it announced 30.
- `dimensionality(x, temporal_lag=50)` with another split than `'lagged'` and `coding_precision(x, y, n_noise_draws=7)` with another corruption than `'noise'` now warn that the setting has no effect in the call.
- The step adds 90 test cases in seven files. 73 of them fail on the code before the step. `established/audit_before_release_probes/checks_and_messages_of_the_analyses.py` runs the calls of every item. Its docstring contains their output before and after the step.
- Four points wait for the owner: the record of the rows of a value that `equalize_rows=True` cut (R54), the default of `warn_residual_above` (R147), the sequential encoders that warn about rows of four axes and then stop (R142) and the time axis of Y when its encoder follows X (R143). The entries R144, R145 and R146 of `plan/part2/7_audit_before_release.md` wait for the batch of their area.

### Tests: the test of the null of spike trains in any order asserts what its docstring claims (F-75)

- `test_trains_in_any_order_get_the_null_of_the_sorted_trains` of `tests/test_permutation.py` failed in four jobs of GitHub for the commit `a483f36`, in its case of spike times with the block shuffle. For the sorted trains it asserted that every value of the null lies below the estimate. On the Mac of the session the estimate of this call is 0.0823 bits and the largest value of its null is 0.0811 bits. In the jobs of GitHub the estimate was at most 0.0811 bits.
- The test now asserts what its docstring claims. The null is no copy of the estimate. Trains in a random order and in descending order return the estimate, the null and the p-value of the sorted trains. No file of the package changes.
- `established/audit_before_release_probes/the_last_bit_of_a_quantile_and_the_ksg_estimate.py` measures the cause on one machine. With `gaussianize=True` KSG reads the standard normal quantiles of the ranks, so distances between rows can be equal in exact arithmetic and differ by rounding. The last bit of a quantile then decides whether KSG counts a row. The finding is the entry R139 of `plan/part2/7_audit_before_release.md`. It waits for the owner.
- The repaired test fails on the code before the step F-70 in its four cases and passes on the current code. A run of GitHub has not confirmed it yet.

### Fixed: a result names its best rows, prints a summary for every configuration, exports values that JSON can store and gives every coefficient of a fit in its units (F-74)

- The step repairs the faults R44, R46, R47, R105 and R132 of the audit before the release and all of R45 but one part. Each concerns what a result gives back: `result.best`, `result.summary()`, `result.to_dict()`, `result.to_json()`, the warning of few rows, the refusal of `Results.compare` and three values of a rigorous result. Three values of a rigorous result in bits change. No estimate changes.
- `result.best` did not say which pair or which embedding size a row is. A row of an analysis with an axis now gives its value of the axis after the swept settings, as `channel_x` and `channel_y` for `pairwise` and `channel_split_id` and `embedding_dim` for `dimensionality()`. A result without an axis keeps its columns.
- `summary()` took the range of the matrix of the pairs over every cell. The pairs of one signal have no estimate on the diagonal, so `nmi.mi(x, pairwise=True)` with estimates from 0.0362 to 0.5733 bits printed "range 0.0000 to 0.5733 bits". It prints "range 0.0362 to 0.5733 bits". The summary and the heatmap now read the cells without an estimate from one function, `cells_without_estimate` of `neural_mi/visualize/figures.py`. The zeros of the pairs that a list of pairs leaves out stay in the range, because `reference/USING.md` says that these entries stay 0.
- `summary()` of `coding_precision()` printed "Baseline MI : 0.899" and "Threshold MI: 0.8091" without a unit. It prints "0.899 bits" and "0.8091 bits". For a result with several configurations the summary printed no line on the precision and no line on the matrix of the pairs. It prints these lines for each configuration, followed by "(configuration N)".
- `to_dict()` returned NaN and the infinities. `to_json()` wrote them into its file. JSON has neither value. `estimate_std` of a result with one repeat is NaN, so `json.dumps(result.to_dict(), allow_nan=False)` stopped for such a result. A number that is not finite is now `None` in the export. The result itself keeps its numbers.
- The warning of few rows named `rigorous=True` in every call. It now names it only in a function that takes `rigorous`, when the call does not use the correction. `dimensionality()`, `coding_precision()` and a call with `rigorous=True` no longer get the sentence.
- The refusal of `Results.compare` said "These results draw None, training." for a result of a grid beside a result of one configuration. It says "These results draw curves, training." `dimensionality()` wrote "at most None embedding dimensions" in its log line and in its summary for a result without a reported dimension. Both say "no reported dimension" now. The summary of a reading of one says "At most 1 embedding dimension carries 95% of the MI".
- `curvature_slope`, `curvature_coefficient` and `curvature_se` of a rigorous result stayed in nats in a result in bits. They are in the units of the result now, as `slope` is. In bits each is 1.442695 times its value before the step. For `nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4]), estimator=nmi.Estimator('ksg'), seed=0)` the quadratic coefficient was −0.01202 in both units and is −0.01734 in bits. `curvature_t` has no unit and stays as it is. The estimate, its errors and the verdicts of the fit do not change.
- The step adds 51 test cases. 37 of them fail on the code before the step. `established/audit_before_release_probes/tables_and_texts_of_a_result.py` and `every_number_of_a_rigorous_result_in_two_units.py` hold what a result gave before the step and what it gives after it.
- One part of R45 waits for the owner. It asks whether a cell of the matrix of the pairs that the call did not estimate holds 0 or no number. The step recorded one new finding, R138, in `plan/part2/7_audit_before_release.md`.

### Tests: the test of the message of an unknown encoder runs where torchvision is installed (F-73)

- `test_an_unknown_encoder_names_the_encoders_of_the_library_and_torchvision` of `tests/test_torchvision_encoder.py` asserts the message that the library gives for an unknown encoder when torchvision is installed. The test had no mark, so it failed in an environment without torchvision. It now carries the mark `needs_torchvision` of its file. No file of the package changes.
- In an environment with Python 3.12.15 and without torchvision the file gave 1 failed, 18 passed and 14 skipped. It gives 18 passed and 15 skipped.

### Fixed: the figures of a result write every estimate, read the keywords that their docstrings name and say why a call stops (F-72)

- The step repairs the faults R36 to R43 and finding 13 of the audit before the release. Each concerns a figure of a result: `result.plot()`, `Results.compare()`, `result.animate()` or a public function of `neural_mi/visualize/plot.py`. No estimate and no other value of a result changes.
- The heatmap of the pairs hid estimates. It left the diagonal empty when the matrix was equal to its transpose. `nmi.mi(x, y, pairwise=[(0, 0), (1, 1)])` gives such a matrix, so the figure wrote no number in the two cells of the estimates. It writes 0.581 and 0.511 now. The figure reads from the result whether the pairs are those of one signal. It then leaves a cell of the diagonal empty unless the result holds the pair of that cell. The diagonal of `nmi.transfer_entropy(s, pairwise=True)` wrote "0.000" and is empty.
- `Results.compare(results, show=False)` showed the figure once for each result. It shows nothing now. `show=True` shows the figure once. The curve of a rigorous result has the band of `plot()` in `compare` as well. `compare` drew one line through every row of a result with pairs and of a result of `dimensionality()`. It now stops with "Result 'Result 0' (index 0) has a figure for each configuration and no curve over lag. compare() overlays curves. Call result.plot() on each result."
- `plot(title=...)` and `plot(figsize=...)` stopped inside matplotlib for a result over swept keys. Every figure that the docstring of `plot` names them for reads them now. A call with `ax` draws into axes that exist, so it warns that it does not read `figsize`.
- The line over one swept key stopped at values that are no numbers: names, a missing value and lists of widths. It drew the values in the order of the grid, while the heatmap and the bars sort them. The three figures now share one order. Values that can be compared rise. A missing value comes last. Values of kinds that cannot be compared keep the order of the grid. The line places numbers at their values and every other kind at equal distances under its text. `sweep_grid={'hidden_dim': [16, [16, 16]], 'embedding_dim': [2, 4]}` stopped the heatmap and draws it now.
- A keyword that a figure does not read ran without a message in the figures of one configuration, in `plot_rigorous_fit`, in `plot_dimensionality_curve` and in two overlays of `compare`. `plot(kind=...)` of one configuration and `plot(direction_band=...)` of a figure without two directions now warn. Any other keyword that such a figure does not read stops the call with the message of a name that a place does not have, as in "plot() of a training curve takes no `colour`. No other part of the library has it. plot() of a training curve reads `ax`, `config_id`, `show`, `units`, `figsize` and `title`." The heatmap of the pairs and the three figures over the swept keys give their other keywords to matplotlib, as before.
- `plot_embeddings(method='tsne')` gives t-SNE the number of iterations under the name that the installed scikit-learn takes, `max_iter` or `n_iter`. Neither name ran with scikit-learn 1.9.1.
- `result.animate` checks its arguments before it reads the result. A panel that does not exist and `n_components` outside 2 and 3 are refused in the form of a wrong value. A panel of the spectrum without its recording is left out with a warning, as the embedding panel is. `n_components=3` on embeddings of two dimensions and fewer labels than drawn rows are refused with the reason. An array with a label for each row of the data runs. The animation reads its first labels. The axes say "Dim 1" where no reduction is applied. A path that ends in `.mp4` stopped with a FileNotFoundError on a machine without ffmpeg. It now warns and writes a GIF under the same name with the extension `.gif`, as `reference/MESSAGES.md` describes.
- The step adds 96 test cases. 66 of them fail on the code before the step. `established/audit_before_release_probes/figures_of_a_result.py` and `values_of_a_swept_key_in_the_three_figures.py` hold what each figure drew before the step and what it draws after it.
- The step did not fix the entry R35 on a figure in other units than its result. No written sentence settles it, so it waits for the owner. The step recorded six new findings, R132 to R137, in `plan/part2/7_audit_before_release.md`.

### Tests: the test of the initializer of a worker puts back the mark of a worker (F-71)

- `test_a_worker_starts_with_the_words_of_the_call` of `tests/test_signals.py` calls the initializer of a worker of the pool in the process of the tests. The initializer marks the process as a worker. The test put back the words of the call, the threads and the levels of the log, but it left the mark. Every later test of the same process then ran as in a worker. `test_a_worker_knows_that_it_is_one_and_uses_its_share_of_the_cores` of `tests/test_parallel.py` failed when it ran after that test in one process.
- The test now puts the mark back and asserts that the initializer set it. No file of the package changes.
- The two files pass in one process in both orders. The whole suite passes under Python 3.11.13 (3820 passed, 68 skipped). It also passes under Python 3.13.18 with the test files of each process in the reverse order of the alphabet (3886 passed, 2 skipped).

### Fixed: a grid keeps the warning of a filter beside a smoothing function, text among objects is refused and the permutation test reads spike trains in any order (F-70)

- Two readers reviewed the steps F-66, F-67 and F-69. The step repairs three faults that they found and that a written rule settles. The first two came with the step F-67. The third is older.
- A fixed filter of the held-out curve beside a smoothing function of the caller lost its warning in a call with a grid. `Evaluation(curve_smoothing_sigma=2.0, custom_smoothing_fn=f)` warns that the function smooths the curve in place of the filter. With `sweep_grid={'batch_size': [32, 64]}` or with a grid over the estimator the call gave no warning. `_unread_settings` of `validation.py` now reads the function from the configuration, as it reads every other setting that decides whether a call reads another one.
- The check of a grid reads the function in the same way. `sweep_grid={'curve_smoothing_sigma': [1.0, 2.0]}` beside a fixed function ran with two rows. It is refused with "sweep_grid varies 'curve_smoothing_sigma', but nothing in this call reads Evaluation(curve_smoothing_sigma=...)". `sweep_grid={'curve_smoothing_sigma': [0.5, 2.0], 'custom_smoothing_fn': [None, f]}` was refused. It runs with four rows, because the two configurations without the function read the filter.
- Text among objects counted as numbers. `holds_numbers` of `validation.py` asked numpy to convert the objects, and numpy converts the text `'10'`. Labels `'1'`, `'2'` and `'10'` in an array of objects ran under a window. Before the step F-67 the library refused them there. An array of objects now counts as numbers when each object is a number, a bool or `None`. Text among objects is refused in every form of a signal with "`x` must contain numeric data and holds type object.", as an array of text is. It is refused as rows built already as well. It ran there before both steps.
- The permutation test of spike trains that are not sorted used a wrong extent of the recording. `spike_population_extent` of `data/processors/spikes.py` took the first and the last time of a train for its earliest and its latest spike. The call of the step is `nmi.mi(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0, estimator=nmi.Estimator('ksg'), permutation=nmi.Permutation(n_permutations=20))` on four neurons of 150 spikes over 100 s. The sorted trains give 0.4110 bits and a p-value of 0.0476. The same trains in descending order gave the extent (99.642, 0.3195), so the shuffle left X in its place. Every value of the null was 0.4110 bits and the p-value was 1.0. The function now reads the smallest and the largest time of each train. The trains in descending order and in a random order return the estimate, the null and the p-value of the sorted trains, for both shuffles and for binned spikes.
- The line of the log about the stretch of time that every signal covers read the same function. For the trains in descending order it said "from 99.642 to 0.319495". It gives the stretch of the sorted trains.
- A new test draws the fixed settings of 4000 calls from the settings of the five groups. It compares the warning of each call with a grid that changes nothing and without the grid. `established/audit_before_release_probes/warning_with_and_without_a_grid_every_setting.py` makes the same comparison on 40000 calls. 2662 of them differ before the step, each on one or on both of the two filters. None differs after it.
- No estimate of a call that still runs changes. Twelve earlier scripts of `established/audit_before_release_probes/` print the same 664 lines on the code before the step and after it.

### Fixed: the check of a grid reads every configuration of a large grid (F-69)

- The check of a grid and the warning about settings without effect read the first 1024 configurations of a grid and no more. A larger grid was refused for a key that only a later configuration reads. `sweep_grid={'critic': ['concat', 'separable'], 'embedding_dim': [8, 16], 'hidden_dim': [...], 'learning_rate': [...]}` with 32 values of `hidden_dim` and 17 values of `learning_rate` has 2176 configurations. The separable critic of the last 1088 reads `embedding_dim`. The grid stopped with "sweep_grid varies 'embedding_dim', but nothing in this call reads Model(embedding_dim=...)". The same grid with the key `critic` last was accepted.
- `_configurations` of `validation.py` gives every configuration. `check_grid` ends at the first configuration after which each key has been read. `warn_ineffective_settings` ends when no written setting is left that no configuration has read. Both read the whole grid only for a key or a setting that no configuration reads.
- A grid of at most 1024 configurations is judged as before. The three scripts of the grid of the step F-67 print the same 168 lines on the code before the step and after it.
- The check of a grid that it refuses takes 2.9 s for 100000 configurations on the owner's machine.

### Tests: the test of the start method of a pool holds on every supported Python (F-68)

- `test_a_pool_leaves_the_start_method_and_the_temporary_folder_of_the_process` of `tests/test_parallel.py` failed under Python 3.11 and passed under Python 3.13. It asserted that a process that chose no start method has none after a pool. The standard library of Python 3.11 and of Python 3.12 reads `get_start_method()` when it starts a spawned worker (`multiprocessing/spawn.py:187`). That read fixes the default of the platform as the start method of the process. Python 3.13 reads `get_start_method(allow_none=True)` there and fixes nothing.
- The test now has two cases. A start method that the script chose before the pool stays. A script that chose none has none after the pool or has the default of the platform. `TMPDIR` is the same before and after the pool in both cases.
- No file of the package changes. A pool of `worker_pool` and a pool of the standard library with a spawn context leave the same start method in each of the four choices that `start_method_of_a_pool.py` of `plan/part2/established/audit_before_release_probes/` runs, on Python 3.11.13 and on Python 3.13.18.
- The jobs of GitHub for Python 3.11, for Python 3.12 and for the dependency floors had failed on the commit `c263679` in the step of the tests. Their logs need a sign-in, so the session reproduced the failure with Python 3.11.13 on the owner's machine. The whole suite passes there with the new test (3796 passed, 68 skipped).

### Fixed: a call checks every signal, reads every form of a number and judges a grid by its configurations (F-67)

- A transform returns floats for a tensor of integers or of bools (`_like` of `transforms.py`). The transformed values were cut to whole numbers without a message. `nmi.mi(x, y, preprocessing=nmi.Preprocessing(channel_transform='std'), estimator=nmi.Estimator('gaussian'))` on counts as tensors of `torch.int64` returned 0.4623 bits and now returns the 0.7534 bits of the arrays. A tensor of floats keeps its type.
- Every signal of a call passes the checks of one stream (`DataValidator` takes the further streams as `others`). The signal `given` of `conditional_mi()` and of `conditional_transfer_entropy()`, the signal `w` of `interaction_information()` and every signal of `custom_quantity()` but the first and the one named `y` skipped them. A plain array of one axis as `given` stopped with "IndexError tuple index out of range" and now gets the message of `x`. Text in a record of `given` stopped with an error of Python or ran. It is now refused as in `x`. A spike time below 0 in `given` ran and now stops the call as in `x`. A plain array of one axis as `given` of `conditional_transfer_entropy()` ran as one channel and is now refused as in `source` and `target`. A refusal names a signal of `custom_quantity()` by its key in the dict.
- Bools and objects that are numbers are numbers in both checks of a signal (`holds_numbers` of `validation.py`). `nmi.mi(x > 0, y)` returned a value. The same call with `window_size=1` stopped with "x must contain numeric data and holds type bool". It now returns the estimate of the same values as floats.
- The check of a grid and the warning about settings without effect read each configuration of a grid with its own settings and its own estimator (`_configurations` of `validation.py`). `sweep_grid={'n_test_blocks': [3, 5]}` under `Split(split_method='random')` ran and returned one number twice. It is refused now. So is a grid over a setting of `Split`, `Model` or `Training` when every configuration has an estimator that trains no network. `estimator=nmi.Estimator('ksg')` with `sweep_grid={'estimator': ['infonce'], 'embedding_dim': [8, 16]}` was refused and runs now. `Model(n_heads=2)` beside `sweep_grid={'encoder': ['transformer']}` warned that `n_heads` has no effect and warns no longer. `Model(embedding_dim=8)` beside `sweep_grid={'estimator': ['ksg']}` gave no warning and warns now.
- `nmi.set_verbosity()` refuses a bool. `True` set the level of errors and `False` the level above it.
- A key of `sweep_grid` that is an argument of the function is refused with a form that runs. For `stride`, `both_directions` and `spec` the refusal offered a list that was refused as well. It now says that the argument takes one value. A window, such as `history_window`, keeps the offer of the list.
- `custom_quantity()` refuses a value of `data` that is no dict of signals and a dict without a signal (`_signals_by_name` of `quantities.py`). The refusal gives the form that the function takes. An array stopped with "dictionary update sequence element #0 has length 4; 2 is required" and an empty dict with "StopIteration".

### Fixed: the data layer reads unsorted spike trains, tensors of any type and lists as it reads the other forms (F-66)

- A cut of a row plan searches the spike trains in the order of time (`sorted_trains` of `data/processors/spikes.py`). The two datasets of spike times call the same function. The chunks of a rigorous call searched the trains of the caller as if they were sorted. `nmi.mi(nmi.Spikes(x), nmi.Spikes(x), window_size=1.0, estimator=nmi.Estimator('ksg'), rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]))` on three trains in a random order returned 1.1424 bits and now returns the 1.1096 bits of the sorted trains.
- A continuous signal as a tensor gives rows of floats of 32 bits when the plan cuts by sample number (`prep_shift_side` calls `float_tensor`). A tensor of 64 bits stopped the training with "mat1 and mat2 must have the same dtype". A tensor of integers gave rows of integers.
- A record reads a list of samples and a list of time stamps as the arrays (`signal_entry` of `data/plan.py`). `nmi.mi(nmi.Continuous(x.tolist()), pairwise=True, window_size=4)` read the list as spike trains and stopped. `nmi.Continuous(x, timestamps=[[0.0], [1.0], ...])` stopped with "list indices must be integers or slices, not tuple". Both now return what the arrays return. A list of labels of text is refused with the message of the array.

### Changed: the sampler of the oracle takes its size as n_samples (F-61)

- `LatentGaussian.sample` takes `n_samples` in place of `T`, without an alias. Every function of the library now takes its size as `n_samples`, as `generate_shared_latent_gaussian` and the other generators do. The owner decided this on 15 Dec 2026. The example of `reference/USING.md`, the docstring of `LatentGaussian` and the tutorials 03, 04 and 05 follow.

### Fixed: the timing of the device takes no more steps than the call trains (F-60)

- A call that names no device times training steps of its first network before it chooses a device (`runner.choose_device`). The timing now takes no more steps than the networks of the list train together, the untimed steps included (`Task.n_networks`, `Trainer.seconds_per_step(..., most=...)`). A long training takes its 5 untimed and 20 timed steps as before. `nmi.mi(x, x, window_size=5200, step_size=5000, model=nmi.Model(encoder='transformer', hidden_dim=16, embedding_dim=8), training=nmi.Training(max_epochs=1))` trains one step. Its timing took 25 steps of about 1.07 s each and now takes one, so the call returns in 5 s. The owner decided this on 15 Dec 2026.

### Changed: the values of a list run in parallel, as the pairs do (F-49)

- The trainings of every value of a list of lags or of windows, or of a grid over a setting of the rows, go to the runner in one list with the `n_workers` of the call, as the trainings of every pair of channels do. The engine prepares each value from the seed of the call (`engine._prepare`) and then runs the producers of every value together (`engine._results`). `analyses.produce` takes the plans of all values. Each producer is a generator that hands its trainings to the runner in batches (`runner.Batch`, `runner.drive`), so the rounds of the fit of `dimensionality()` hand over their batches together as well. `permutation.permutation_nulls` takes the plans of all values and runs the trials of every value in one list.
- `nmi.mi(x, y, window_size=2, lag=[0, 1, 2], n_workers=3)` trains its three networks in one pool of 3 workers. Before, the three lags ran one after the other without a pool. A ladder of 3 networks in each of 2 windows trains in one pool of 4 workers, where two pools of 3 ran before. A permutation test of 6 trials in each of 2 windows trains the 2 observed networks in a pool of 2 workers and the 12 trials in a pool of 4. No training of a call runs with fewer workers than before, and no number changes.

### Changed: words, pages and unused imports after the 53 commits (F-62)

- The example of `LatentGaussian` in `reference/USING.md` writes `latent_dim=2` and runs as the page writes it.
- The messages and the pages write an estimator as a call takes it, as in `nmi.Estimator('smile')`. The warning about the ceiling of a held-out value ended with "estimator='smile' has no log(n) ceiling".
- The warnings about the scale of a signal, the refusal of terms that read different rows and the API page say signal where they said stream.
- `reference/PARAMETERS.md` lists the groups whose settings a grid takes: `Model`, `Training`, `Evaluation`, `Split` and `Output`, with the estimator and its options. It says that a grid over a setting of the data check or over `Output(units=...)` is refused with the reason.
- The pages write `coding_precision` where they wrote `precision`, and analysis where they wrote procedure.
- The refusal of a wrong encoder of a grid says `in sweep_grid`, as the refusal of every other value of a grid does.
- `reference/USING.md` says that a plain estimate of an estimator that trains no network is a measured value. Below zero it is reported as 0 and `n_zero_repeats` does not count it. `reference/PARAMETERS.md` says that the gap of a blocked split rounds to the even number at a half.
- The job of the tree of `main` runs the guards that read the files of the repository, `tests/test_earlier_names.py` and `tests/test_notebook_imports.py`.
- Nine imports that no line of the package used are gone.

### Changed: the table of the analyses, a refusal that names the function of the call and the size of a generator (F-61)

- The table of the analyses takes the word of the library. The class `Mode` is now `Analysis`, the table `MODES` is now `ANALYSES` and the module `analysis/modes.py` is now `analysis/analyses.py`.
- A refusal of a parameter of a quantity names the function of the call (`quantity.resolve_quantity` takes `function`). `nmi.conditional_transfer_entropy(source=x, target=y, given=w, history_window=0)` stops with "conditional_transfer_entropy(history_window=...) must be a whole number of at least 1. It is 0." Before, the message named `transfer_entropy`. The messages about the rows by offset name the function of the call as well.
- `generate_shared_latent_gaussian` takes its size as `n_samples` in place of `T`, as the other five generators do. The earlier name gets no alias.

### Changed: three calls that owe their caller a warning (F-59)

- A setting that a group, the estimator or the record of a signal fixes and that a key of `sweep_grid` also sets is named in the warning about settings that have no effect, with its fixed value and the reason (`validation.warn_ineffective_settings`). `nmi.mi(a, b, model=nmi.Model(hidden_dim=8), sweep_grid={'hidden_dim': [16, 32]})` warns "Model(hidden_dim=8) (sweep_grid sets hidden_dim in every configuration)". Before, the call ran the two values of the grid without a word about the 8. A window and a lag that the grid also sets stop the call, as before.
- A pair of channels that a list of pairs names twice warns with "The pair (0, 1) is written twice in pairwise. Its estimates are repeats of one row of the result." The row stays as it was, with the repeats of both.
- The blocked split warns when its gaps leave the training a smaller share of the rows that are not held out than `Evaluation(warn_retained_window_fraction_below=...)`, 0.5 by default. The warning gives both counts and names `Split(split_gap_fraction=...)`. It comes in place of the line of the log that gives the rows that the gaps leave out. On 600 rows with 60 held out, a gap of 5 blocks trains on 82 of the 540 rows and warns. Gaps of 0.5 and 2.5 blocks do not.

### Fixed: two arguments of a figure, the figure of an empty result and a function of the caller in the record (F-63)

- `plot_sweep_curve` takes `true_value` and `estimated_values` again. A known value of the swept setting is a dashed vertical line. An estimated value is a dotted vertical line. A dict of estimated values gives one dotted line for each. Before, `plot_sweep_curve(table, 'embedding_dim', true_value=2)` stopped with an `AttributeError` of matplotlib.
- `Results.plot()` of a result that holds no figure stops with "This result has no figure to draw, because its view names none." Before, `nmi.Results().plot()` stopped with `KeyError: None`.
- A function or a class that the caller gave stands in `result.settings` as a text with its module and its name (`messages.function_name`), as in `'__main__.smooth'`. This holds for `nmi.Evaluation(custom_smoothing_fn=...)`, `nmi.Continuous(interpolation_method=...)` and a custom augmentation. Before, the record held the function itself. `result.save()` then stopped with an error of `pickle` for a lambda, and `Results.load()` in a new process stopped with an `AttributeError` for a function of the script. A saved network names a class that it cannot store with the same text.

### Fixed: the record of a result holds what each configuration read (F-55)

- `repeats` has the column `row_lags` for every repeat of a call with a lag, also where a repeat combines several networks or fits a ladder. Before, `conditional_mi`, `transfer_entropy`, `conditional_transfer_entropy` and a call with `rigorous` had no such column. `settings['row_lags']` now stands for a function over time as well, in steps of its grid. The engine records the lags of such a function before it writes the record of the result.
- `settings['row_lags']`, `settings['row_step']` and `settings['row_span']` hold the value that every configuration read. Where the configurations read different values, a key holds each value once in the order of the call (`engine._read_by_the_parts`). Before, a call with a list held the value of its first configuration. `nmi.mi(a, b, window_size=[4, 2])` recorded `row_span = 4.0` and now records `[4.0, 2.0]`.
- `settings['warn_networks_above']` holds the value of the call. The engine writes it into the settings beside `verbose`, `show_progress`, `device` and `seed`. Before, the record held the default of 100.

### Fixed: a script whose guard has another form runs (F-58)

- A call with several workers stops only where a worker would run it again (`parallel.refuse_a_script_without_the_guard`). A worker of a `spawn` pool imports the script of the main module under the name `'__mp_main__'`. The check now reads the conditions on `__name__` around the line of the call. It reads a comparison of `__name__` with a string, `not`, `and` and `or`. It also looks inside a block such as `try:`. Before, it knew one form, `if __name__ == '__main__':` at the top level of the script. A guard with a second condition (`if __name__ == '__main__' and not sys.flags.interactive:`), a guard inside `try:` and a call under the `else:` of `if __name__ != '__main__':` stopped with the message of a missing guard. These scripts now run. A script without a guard stops as before.

### Fixed: the check of the values refuses only what a call cannot use (F-57)

- A limit that the code only compares with a measured value takes `float('inf')`. NaN stays refused. These limits are the eleven thresholds without an upper bound (`resolved_above_noise`, `warn_ceiling_fraction_above`, `warn_held_out_shortfall_above` and `warn_error_amplification_above` of `nmi.Evaluation`, `warn_residual_above` and `warn_leverage_above` of `nmi.Rigorous`, `warn_scale_factor_above`, `warn_scale_spread_above`, `warn_offset_above` and `warn_heavy_tail_above` of `nmi.Preprocessing`, and `warn_period_deviation_above` of `nmi.Continuous`) and nine further limits (`min_improvement_fraction` of `nmi.Training`, `above_zero_se`, `flat_top_change_fraction`, `too_fast_fall_noise`, `still_rising_noise` and `saturated_above_ceiling_fraction` of `nmi.Evaluation`, `max_fit_curvature_t` of `nmi.Rigorous`, `gap_factor` of `nmi.Continuous` and `burst_factor` of `nmi.Spikes`). Their entries in `defaults.py` carry `'infinite': True`. `nmi.Estimator('smile', clip=float('inf'))` gives the estimate of `clip='none'`. Before, each of these stopped with "must be a finite number". `max_gradient_norm` of `nmi.Training` stays finite because torch scales the gradients with it. `band_within_se` of `nmi.Evaluation` stays finite because the code multiplies a standard error by it. At infinity this product is NaN where the standard error is 0.
- `n_workers=None`, `n_repeats=None` and `warn_networks_above=None` run as the call without the argument, as `lag=None` and the other shared arguments do. Before, the first two stopped with a `TypeError` of Python in every call. `warn_networks_above=None` stopped in the same way in a call that trains a network. `ARGUMENTS` of `defaults.py` holds the defaults of `n_workers`, `n_repeats` and `equalize_rows`. The signatures of the public functions read them there.
- `nmi.extract_embeddings` checks the settings of its `model` with the one check of a call (`models.factory.check_model_settings`). `nmi.Model(critic='Separable')`, `nmi.Model(embedding_dim=-3)` and `nmi.Model(n_layers=0.5)` stop with the text that `nmi.mi` gives. Before, they stopped with a `KeyError`, an error of torch and a `TypeError` of Python.
- The rows of a call hold numbers of 32 bits, so a value of a signal beyond their range counts as infinite (`data.arrays.not_finite`). `nmi.mi(x, y)` with one value of 1e300 in `x` stops before any work with "`x` holds 1 value that is NaN or infinite, in channel 0." Before, the call ran and returned NaN.
- The settings of an augmentation take the one check (`defaults.AUGMENTATION_SETTINGS`). A probability lies from 0 to 1. A padding and the largest width or height of a mask are whole numbers of at least 0. The kernel of the blur has at least one pixel. Its sigma lies above 0. The standard deviation of the noise is at least 0. The range of the area of an erased rectangle is a pair of shares whose first value is no larger than the second. `lo` of `intensity_scale` is no larger than `hi`. Before, `nmi.Training(augmentation_params={'gaussian_noise': {'std': 'a'}})` stopped during the training with a `TypeError` of torch.

### Changed: a sample rate that conflicts with the time stamps stops the call (F-65)

- A record that is read on a clock and holds `timestamps` and a `sample_rate` stops the call when the period of the rate and the period of the time stamps differ by more than a hundredth of the period of the time stamps (`data.plan.check_rate`). The message gives both periods. Before, the rate gave the period and the time stamps placed the samples. `nmi.Continuous(x, timestamps=t, sample_rate=50)` on time stamps at 100 Hz counted 5 samples in a window of 0.1, and a delay of 0.03 s showed at `lag=0.06`. The check stands where a record is checked, so `create_dataset` has it as well. A grid over `sample_rate` checks each of its values. Labels that are read at their time stamps lie on no clock, so their rate gives the length of a slot and stays outside the check. The owner decided the refusal and its bound on 15 Dec 2026.

### Fixed: the device is timed on a training step of the call (F-60)

- A call that names no device times training steps before it chooses one (`runner.choose_device`). A timed step now holds the rows that a training step holds: `Training(batch_size=...)` rows, and at most the training rows of the task. Before, it held `batch_size` rows also where the task had fewer, by taking the same rows again. `nmi.mi(x, x, window_size=5200, step_size=5000, model=nmi.Model(encoder='transformer', hidden_dim=16, embedding_dim=8), training=nmi.Training(max_epochs=1))` cuts 4 windows and timed steps of 128 windows of 5200 samples. It did not return within 30 s, and with `device='cpu'` it returned in 6 s. The expected time on the CPU multiplies a step of the capped batch with the steps of an epoch. No estimate of a call on one device changes.

### Fixed: a permutation test reads the kind of a signal from the plan (F-54)

- The permutation test takes the kind of X from the plan of the call, where it checks the room of a circular shift and where it moves X (`permutation.check_circular_room` and `permutation.shift_x`). Before, it read the form of the data (`arrays.is_spike_input`), so rows that a caller gave as a list were moved as spike trains. `nmi.mi(x.tolist(), y, permutation=nmi.Permutation(n_permutations=19))` on 300 rows of 2 channels gave a mean null value of 0.3699 bits with the circular shift and 0.1295 bits with the block shuffle, where the same rows as an array gave 0.0109 bits. The list now gives the null of the array. No estimate changes.

### Changed: a plan without an offset of whole periods does not move its rows (F-56)

- A plan whose only offset of whole periods inside one step is 0 moves no row, on both routes and in both orders of the signals (`RowPlan.offsets`). Before, such a plan drew the offsets of its route, whole samples of its first signal or any time inside one step, and these moved one signal against another. `nmi.mi(X, Y, window_size=0.05)` with X at 100 Hz and Y at 20 Hz moved X against Y, while the order `(Y, X)` moved no row. Such a plan now keeps no step at its end and has no shifter. A default call says so in a line of the log. A call that sets `use_random_window_offset=True` by name warns.

### Changed: a call with a list is judged for each value of the list (F-48)

- A quantity over time whose windows leave its conditioning group empty keeps its embeddings with `Output(return_embeddings=True)`, because each of its repeats trains one network. Before, `mi_rate`, `instantaneous_exchange` and `directed_information_rate` at `history_window=0` and `custom_quantity` with a spec without a group `C` refused them. One function gives the networks that a repeat of each configuration trains (`engine._terms_of_each`, from `estimate.estimated_kind`). A list keeps the embeddings when every value of the list trains one network. The check of the grid and the warning about settings that the call does not read ask the same function.
- The announcement adds the networks of each configuration (`modes.networks_of` gives the number of each). `mi_rate(x, y, history_window=[0, 2], half_window_x=1)` says "This call trains 3 networks." in both orders of the list. Before, it said 2 for one order and 4 for the other.
- A merged result keeps the view of each part. A configuration that estimated another quantity than the whole result keeps its own view in `details[config_id]['view']`. `result.plot(config_id=...)` draws each configuration with its view. Where the views of the parts differ, the whole result has the view of the quantity that the call named. Before, the whole result took the view of its first part. The list `[0, 2]` of `mi_rate` then drew the configuration at 2 as one bar. Its summary named a best configuration.
- The pairs of one recording at the lag 0 of a list are estimated once and written to both halves of the matrix, as in a call without a lag. Before, the lag 0 of a list estimated both orders of each pair, so three channels gave six rows there. A listed pair of a channel with itself now stops such a call before any lag runs, as it stops the call without a lag.

### Changed: a script without the `__main__` guard stops with the guard (F-34)

- A call with `n_workers` above 1 that a script makes at its top level, outside an `if __name__ == '__main__':` block, stops before it starts the workers (`parallel.refuse_a_script_without_the_guard`). The message names the script and its line and shows the guard. Before, the call never returned, because every worker imported the script again and ran the call. A notebook, an interactive session and a script that `runpy` runs under another name have no such script.

### Added: the smoothing function of the user is a setting of `nmi.Evaluation` (F-31)

- `nmi.Evaluation(custom_smoothing_fn=f)` smooths the held-out curve with a function of the caller in place of the median and the Gaussian filter. The trainer read the key before, and no call could write it. The early stop and the choice of the epoch read the values of `f`.
- The call checks `f` on three held-out values before any work: it must be a function and return one finite value for each epoch.
- `curve_median_window` and `curve_smoothing_sigma` beside it warn that they have no effect.
- The setting keeps the name that the trainer gave it. Ruling G-13 renames it, and that clause waits for the owner.

### Changed: what the implementing session had decided alone (F-30)

- `transfer_entropy` and `conditional_transfer_entropy` on the pairs of the channels of one recording stop a permutation test as `mi` does (ruling G-15). The text names the source and the target. Both channels of a pair move together, so the null equals the observed value. A quantity over time on two signals or on one series keeps its null.
- The source distribution leaves out `tests/` (`MANIFEST.in`, ruling G-28). Two of the tests read `reference/`, which the archive does not hold. The tests run from the repository.
- The figure of one configuration with several repeats keeps the curves of all repeats, as the owner decided (ruling G-29).
- The commit `c77ed21` gets its entry below.

### Changed: the log line of a short call gives its training time to a tenth of a second (c77ed21)

- A call on 2000 rows with 20 epochs printed "at most 0 s of training", because the time was rounded to whole seconds. It now prints 0.5 s. The entry was missing from the commit of 10 Dec 2026.

### Changed: the messages say what the library does (F-29)

- The rule on a wrong name looks for a near name of its own place first. A name that no place has comes near a name of the place that differs in a few letters, or that is one of its words, so `bidirectional` gets `both_directions` and `x_data` gets `x`. A name that another place has comes near only when it differs in a letter or two, so `embedding_dim` of `dimensionality()` gets `embedding_dims` and the place of `embedding_dim`.
- An argument that a function refuses gives the reason that the table of the analyses gives, as in "dimensionality() takes no `rigorous`, because no ladder is defined for its curve". An argument of another function shows the call to write, as in "as in mi(..., window_size=...)".
- A group in the place of another group names the argument that takes it. A wrong word of a setting of choices names the near word, so `critic='Separable'`, `units='nat'`, `Estimator('KSG')` and `optimizer='Adam'` each get the word to write.
- `create_dataset`, `result.plot`, `result.get`, `plot_sweep_curve` and `animate` answer a wrong keyword, a misspelt key or column and a rate of 0 with a message of the library. `result.get` warns about a key that no table holds when a key of the tables comes near it, and returns its default as before.
- A dict is no signal of the public functions. `custom_quantity()` alone takes the signals as a dict.
- The record of spikes says that it does not read a setting of the other form. Spikes stored as a padding value other than 0 get their own warning. The small-sample warning gives no advice on networks for an estimator without one. The remedy of dropped windows writes the record with the argument of the call, as in `given=nmi.Continuous(data, interpolation_method='linear')`. The warning about saturated rungs begins with the label of its fit. A count of one is singular in four texts. `best` of a difference quantity says to compare the held-out values of its terms. The refusal of the embeddings of a ladder names the call without `rigorous`.
- No number changes.

### Changed: a call warns about more settings that it does not read (F-28)

- A setting counts when the caller writes it, also at its default value. A group and a record hold only the settings that the caller wrote. The public function passes on which of its own settings the caller wrote, so the record of a call holds only those (`set_by_caller`). `Model(kernel_size=3)` with the default encoder now warns, as `Model(kernel_size=5)` did. A setting of a spike record written at its default warns as well.
- A continuous record warns about `gap_factor` where the call reads no pause: a signal without time stamps, and a signal that the call cuts by sample number. It warns about `warn_bridged_fraction_above` without an interpolation (`data.plan.warn_unread_record_settings`).
- `dimensionality()` with `y` warns about `channel_split_method`, `temporal_lag` and `first_side_channels`. `n_channel_splits` still stops such a call, as the parameters page says.
- `Split(split_method='random')` warns about `n_test_blocks` and `split_gap_fraction`, and `Training(scheduler_params=...)` without a scheduler warns.
- `equalize_rows=True` warns when the call prepares its rows once.
- A permutation test of `transfer_entropy(both_directions=True)` warns that it tests the direction from the source to the target only.
- Earlier steps had done the rest of the list: an estimator without a network warns about the settings of `Output`, an augmentation refuses a setting that it does not have, and `equalize_rows=2` and `channel_split_method='bogus'` stop with the text of a wrong value.
- No number changes.

### Changed: three settings have one name each (F-27)

- The seed is `seed` everywhere: the argument of every function, the entry of the schema, the record of a result (`result.settings['seed']`), the line of the log and the docstrings. `random_seed` is gone.
- The device that holds the rows of a dataset is `dataset_device` everywhere: `nmi.Training(dataset_device=...)`, `create_dataset(dataset_device=...)`, `RowPlan.build`, `TermRows.dataset` and `devices.storage_device`. `data_device` is gone.
- The switch that keeps every window of the grid is `keep_every_window` everywhere. `create_dataset(keep_every_window=True)` keeps every window, where `create_dataset(validate_windows=False)` did. `validate_windows` is gone.
- No renamed setting keeps an alias. No number changes.

### Changed: a value written twice is a configuration of its own (F-26, item 8)

- A key of the grid, a list of lags, a list of windows and a list of `history_window` that hold one value twice run it twice, as two configurations with a `config_id` each. The call warns and names the value. Before, two equal values of a key of the grid merged into one configuration with two repeats, and two equal lags, windows or values of `history_window` gave two rows with one `config_id`.
- A task carries the place of its configuration (`analysis.grid.CONFIG_KEY`), and the lookup of a configuration reads it before the values (`config_lookup`). The fits of a ladder carry it as well. The parts of a preparation grid map their configurations into the whole grid by the places of their values (`analysis.assemble.merge_results`).
- The configurations of one value give the same estimate, because the seeds of a network come from its repeat and its role.
- A pair of channels that a list of pairs names twice stays two repeats of one row, because a pair is an axis inside a configuration.

### Changed: the call says which rows it leaves out (F-26)

- Each training of a blocked split gives in a line of the log the rows that its gaps leave out and the rows that it trains on. The line was at the debug level.
- The windows of a call read the stretch of time that every signal covers. A line of the log now gives for each signal the samples or the spikes outside that stretch that no window reads (`data.plan.say_unread_samples`). The spikes of a record after its `duration` get a line of their own. A window of spike times can reach beyond the stretch, and the spikes that it holds there are not counted.
- Two signals without a clock that differ in length warn with both counts and name `sample_rate`, because the call cannot know whether one recording is shorter or whether the rates differ. A call with a window reads them from their first samples, as before. A quantity over time now reads its plain arrays of different length in the same way. It stopped before. Rows built before the call whose counts differ are still refused, as the guide says.
- The warning of `max_spikes_per_window` gives the spikes that the cap drops and all spikes of the windows. The call counts them once, on the rows at offset 0, and gives one warning for each signal.
- Under `equalize_rows=True` a quantity over time counts the rows that it keeps in its line of the log, in the data check and in the small-sample warning. The cut moved into `analysis.estimate.prepare_offsets`, before the count.
- In a call with a window an estimator without a network reads `use_random_window_offset`, because the setting decides the step that the plan keeps at the end of its grid. The warning about settings without effect leaves it out for such a call, and a grid over it runs.
- `create_dataset` builds the rows of a call with the default of every group. It keeps one step at the end of the grid for the offset of the windows, so it builds the windows that a default call reads: 39 where it built 40 in a window of 10 samples on 400 samples. `validate_windows=False` keeps every window, as the grid of a quantity over time does.
- No estimate of a call changes. A quantity over time on plain arrays of different length runs where it stopped, and `create_dataset` builds one window fewer.

### Changed: the offset of the windows keeps every signal paired (F-35)

- The offset that a call draws at an epoch (`Training(use_random_window_offset=True)`) is a whole number of the periods of every signal that the call reads by its samples: a continuous signal without an interpolation, a categorical signal on a clock and a plain array that a window cuts. One function gives these offsets for both routes of the plan (`data.plan.RowPlan.offsets`). They are the whole multiples inside one step of the shortest time that is a whole number of every period (`data.grid.common_period`). Each such signal starts its windows a whole number of its own samples later, so every moved row keeps the pairing of its unmoved form. Spike times and a signal with an interpolation follow any time. A call without a signal read by its samples draws any time inside one step, as before.
- Before, the rows cut by sample number drew whole samples of the first signal. A grid in time drew any time inside one step. Two signals of different sample rates, or two clocks a part of a period apart, then moved apart at most offsets. The offsets of whole periods do not depend on the order of the signals.
- Where no time inside one step but 0 is a whole number of every period, the call draws the offsets of its route as before. Such an offset can move one signal against another, as with a signal that has one sample for each step. Ruling G-32 has the case without a move, and that clause waits for the owner.
- Rows one sample apart that are cut by sample number have the offset 0 alone, so their plan does not move them. It keeps no step at its end. The split adds no step to the span of a row. The call reads the rows that it reads with the offset off. A call that sets `use_random_window_offset=True` by name warns there. A default call says it in a line of the log.
- A call that moves its windows says so in a line of the log, with the offsets that it draws and the setting that turns them off.
- The warning about a curve that does not rise above its noise names the offset when the training rows moved.
- "Window shifting" of the guide states the rule and says how to give trials.
- The numbers change where the offsets change: two sample rates with an offset of whole periods inside one step, clocks a part of a period apart, and spike times or labels beside a signal read by its samples. Rows one sample apart change in the sixth digit, because the call builds them once.

### Changed: a count of samples and a duration follow one rule each (F-25)

- A count is a whole number. One check reads every count: the windows and the stride of a quantity over time, `n_repeats`, the offsets of a spec of `custom_quantity`, the settings of whole numbers of the groups, of the records and of the analyses, and the two counts of the transforms. A count takes a float with a whole value, such as 2.0. The call reads it as the whole number (`places.read_as`). A fraction and a bool stop the call with the one text of a wrong value. An offset of -0.5 stopped the call with an error of Python before.
- The labels that keep a categorical window are the next whole number of slots that honours `min_coverage_fraction` (`data.grid.whole_at_least`), so 0.07 of 100 slots keeps a window with 7 labels. A product of floats made it 8 before. The line of the data check says how the split holds out its rows, with the number of blocks, the rows of a block and the rows of the gap. A call with more blocks than held-out rows says so there. The log gives the bounds of a circular shift. The message of dropped windows gives the labels that keep a categorical window. The gap of the split and the bounds of a circular shift keep their rounding, because the clause of ruling G-26 on their rounding waits for the owner.
- The result records the window and the step as the plan cut them (`row_span` and `row_step`). A window of 2.5 samples with a step of 0.5 samples records 3 and 1, where it recorded 2.5 and 0.5. On the grid in time the step stays a duration.
- A window of a spike signal that is no whole number of its bins warns, as a window that is no whole number of samples does. The warning gives the bins and their width.
- The period of a signal is measured in one place (`data.grid.sample_clock`). The function over time, the block shuffle of the permutation test and the sinc kernel took the median interval of the time stamps. A part of a recording reads the period of the whole in the sinc kernel and in the reach of the rows. On a clock with jitter a quantity over time keeps every row.
- The warning about the first interval of the time stamps names the period that the windows read.
- A sample rate beside time stamps: the refusal of a window that the samples cannot fill names the rate and the samples. The message of dropped windows names the rate where it sets the period.
- Two signals are cut by their sample numbers only where the first sample of each is the sample that a start at the first sample of X reads. A signal whose clock is 0.45 to 0.5 periods late goes to the grid in time, where it reads the earlier sample. A signal up to 0.55 periods early is cut by its sample numbers.
- One word names each thing. A sample belongs to a signal. A step is the time step of a quantity over time. A row is what the estimator receives. "Timepoint" is gone, and `(T, n_channels)` is `(n_samples, n_channels)`. `stride` counts steps. The line of the data check counts rows.
- The numbers change for a clock with jitter, for a clock 0.45 to 0.55 periods off the clock of X and for a categorical window with exactly the share of labels that `min_coverage_fraction` asks for.

### Changed: the lag follows the time settings of its call (F-24)

- A lag pairs the window of X at the time t with the window of every other signal at the time t + lag. The row plan reads the windows of each such signal the lag later, on the clock of that signal (`data.plan.Stream.lag`). The engine cut the arrays by a number of rows before the plan existed. That cut is gone with `analysis/lag.py`.
- The lag of a call with a window is a time in the unit of the window of each signal. It is in seconds for spike times and for a signal with a `sample_rate`, in the unit of the time stamps for a signal with `timestamps` and in samples for a signal with neither. A signal with time stamps counted its lag in samples before.
- A signal that is read by its samples starts each window on the sample that a start at the time t + lag reads (`grid.nearest_index`). This is the nearest sample, or the earlier one within a twentieth of a period of the middle. A lag of 2.5 samples reads 2 samples. A lag of 2.6 samples reads 3. Before, a lag without a clock was cut toward zero. A lag with a sample rate went to the even sample at a tie. Spike times and a signal with an interpolation read the lag as it is.
- Each signal takes the lag on its own clock, also beside a signal of another sample rate and across a pause in its time stamps. Before, every array was cut by the same number of rows at the first sample rate that the engine found. A pause in the time stamps stopped the call.
- A lag keeps the windows of lag 0 and leaves out the windows that it pushes off the recording of a signal.
- A call without a window counts its lag in rows. A function over time counts its lag in steps of its grid, also for spike signals and for signals with a sample rate. Both refuse a lag that is no whole number. A float with a whole value counts (`places.check_value` with `whole`).
- A window, a step or a lag that is no whole number of samples gives one warning (`data.plan._say_samples`). It was a line of the log for the window and the step. The warning names each such setting with the value that the caller wrote, its size in samples and the samples that the call uses. One warning names every signal that reads the settings alike. A whole number is judged as `samples_in` judges it (`grid.whole_number`). The warning that the unit of a lag is ambiguous is gone. The warning about a signal with a clock beside one without says that the lag counts samples for the second.
- `result.repeats` records the lag that each signal read under `row_lags`, beside the lag of the call. A call without a lag records none.
- A lag that leaves no window or no row stops the call before any work, with the lag in the reason. So do a lag of NaN or infinity and an empty list of lags. A grid of `dimensionality()` and of `coding_precision()` refuses the key `lag`.
- The line of the log says what a lag pairs: the windows at t and at t + lag, the rows i and i + lag, or the steps t and t + lag of a function over time.
- In the pairs of one recording, a message names the copy of X that the lag reads `x`.
- The numbers change for a lag between two samples, for a lag on signals with time stamps and for signals with different sample rates. A lag of whole samples on signals of one sample rate gives the number of before.

### Changed: every value is checked before any work (F-20)

- One function, `places.check_value`, checks a value against the entry of its setting. It reads the type, the bounds, the words that the setting takes, its choices and the items of a list. Every number must be finite. A NumPy number counts as the number of Python. `validation.check_values` calls the function at the start of `engine.resolve_call` for the settings of the groups, each value of a grid, the settings of the analysis, of the rigorous correction and of the permutation test, and the arguments of the call. The call then reads each value as a value of Python (`places.plain`). A record of a signal checks its settings where the call first reads it (`data.plan.check_record_settings`). `create_dataset` checks its window and its devices. `ksg_mi`, `ksg_cmi`, `gaussian_mi`, `gaussian_cmi`, `extract_embeddings` and `build_critic` check what they read with the same entries.
- A refusal has the form of `places.wrong_value` and names the setting in its group, as in "nmi.Split(train_fraction=...) must be a number above 0.0 and below 1.0. It is 2.0." A value of a grid is named as "nmi.Model(dropout=...) in sweep_grid". The name of the estimator is `nmi.Estimator(name=...)`. The pairs and the parameters of a quantity, such as `both_directions`, have the same form.
- The entries carry the bounds that the meaning of each setting gives. A share of a whole lies between 0 and 1. A fraction of the rows for training lies above 0 and below 1. A width, a count of draws and a count of workers are at least 1. A fit of the ladder needs two different values of gamma. An evaluation of the held-out rows reads two rows at least. A pause is at least one period, so `gap_factor` is at least 1. A seed lies between 0 and 2**32 - 1.
- The settings of the records have typed entries (`defaults.PROCESSOR_SETTINGS`). `PROCESSOR_DEFAULTS` is read from them.
- The words of `epoch_selection_method`, `pooling_method`, the outputs of the decoders, `use_mixed_precision`, `corrupted_signal`, `corruption_method`, `track_train_mi`, `track_embeddings` and the evaluated rows are checked before any work.
- A device must be a CPU, a GPU of CUDA or the GPU of a Mac. The device that holds the rows must be on this machine. The device of the networks must be on this machine where a network trains.
- The keys of `optimizer_params` and `scheduler_params` are checked against the optimiser and the scheduler. The augmentations are checked against their names and their settings. An unknown key gets the message of the rule on a name. An augmentation that the library does not have is refused, where the call warned and left it out before.
- A call refuses an empty signal, an array of values that are no numbers, a signal of another kind as `given`, rows of three axes for an encoder of images (`BaseEncoder.needs_image`), channel names that do not give one name for each channel, a pair of channels that the signals do not have, a pair of a channel with itself among the channels of one signal without a lag, an empty list of windows or of pairs, a group of a spec other than 'A', 'B' and 'C', custom split indices outside the rows or without a row, and a gap that leaves no training row. Custom split indices that share rows warn. `dimensionality()` refuses rows too few for its split with the reason.
- The refusals of a window, a history or a stride that the data cannot hold name the setting.
- The checks that the one check replaces are gone: the type and range checks of `ParameterValidator`, the checks of the rigorous correction and of the permutation test, the positive numbers of `data.plan`, the check of the data-check settings, the check of a lag in the engine, and the late checks of the trainer, the split, the optimiser builder, the spectrum, the step, the interpolation, `dimensionality()` and the categorical encoder.

### Changed: smaller points of the older behaviour (F-23)

- A call refuses a signal that holds NaN or an infinite value before any work, on every path and in every kind of signal. So does `create_dataset`. The message gives the argument, the count and the channels. Data of objects is read as numbers, so `None` counts as NaN. `nmi.Spikes(padding_value=...)` must be a finite number. A value that a transform makes, or that a function of the user for `interpolation_method` returns, is refused where it arises.
- An estimator that trains no network warns about the settings of `nmi.Output` that it cannot give.
- `coding_precision` runs its configurations as one list of the runner, in a pool when the call has workers.
- A call that trains a network refuses, before any training, a path of `Output(save_best_model_path=...)` that it cannot write, also an existing file that the process may not write to.
- `animate()` gives the reason when a result combines several networks, of several terms or of the rigorous correction, and when it holds none. A keyword that it does not take gets the message of a wrong name.
- The pool of workers sets no start method and no `TMPDIR` for the process.
- `extract_embeddings` refuses rows of another form than the rows of the training with the form of both, also a tuple of another number of parts.
- The transformer encodes a window of any length.
- A spike on the edge of a bin counts in that bin with time stamps in Unix time. The starts of a grid do not drift there. Each window takes the tolerance of its own start, so a chunk reads a window as its whole plan does.
- A rigorous transfer entropy in both directions has `estimate_reverse_error`. The matrix writes it under the cell of the reverse direction.
- A chunk of the rigorous correction has the width of the rows of the whole plan. So do the rows that `equalize_rows` keeps.
- The pairs of one recording name the recording `x` in the messages of the call. A grid over a setting that nothing in the call reads is refused because every configuration would give the same result.

### Changed: the lines of the defaults are debug lines (F-22)

A call logs the default of each setting that it leaves unset at the debug level, whatever `verbose` says. `nmi.set_verbosity('debug')` shows these lines. A plain call of `mi` with `verbose=True` logs 3 lines, where it logged 109.

### Fixed: the warning of the blocked split counts the row between (F-21)

The nearest training row of a held-out row starts one row step beyond the gap. The warning of `Split(split_method='blocked')` counted one step too few, so windows that tile a recording warned in every default call. It now warns when a training row can share samples with a held-out row. For rows that stay put it gives the largest such overlap. For rows that move it gives the span of a row and how far a training row reaches. It asks for the smallest whole number of rows that removes the overlap. Fewer calls warn. No estimate changes.

### Changed: the tutorials and the figure notebook run on the library of today (F-15)

The tutorials print and name `estimate` and `split_method`. The figure notebook computes its sample sweep with `nmi.mi` in a pool of processes, so its cell runs when the stored sweep is deleted. The cell computed the sweep again. The values of KSG are the same. The mean of the neural estimates at each sample count moved by at most 0.10 bits. The six notebooks ran again on the library of today. No stored output is an error.

### Changed: the tests name what they test and guard what they missed (F-17, F-18)

Ten test files and 40 test functions carried names of an earlier form of the library. They are named after what they test now, and `test_utils.py` is split by the module that it tests. The tests that compared a call with itself compare two routes or are gone. The words of the tests name the call of today. Three new guards read the texts that a user reads. No page, docstring, message or cell of a notebook names an earlier setting. Every cross-reference of a docstring resolves. Every import of a notebook resolves. The layer test counts the packages that an import runs. The drift test reads the files of the repository from git. A job of the workflow runs the guards of the files on the tree of `main`. Two docstrings named a function that is gone or that lives in another module. They name what exists. No number changes.

### Changed: the record of a result holds what the call ran (F-47, F-16 item 2)

`result.settings` holds every resolved setting under its own name, as in `result.settings['max_epochs']`. The key `base_params` is gone. No key starts with an underscore. A setting that a grid or a list varies holds the values of the grid in the order of the call, also in the entry of a signal whose record has the setting. The record has `n_repeats`, `equalize_rows` and, with a permutation test, the four settings of `nmi.Permutation`. No number changes. The record of the 638 calls of `rules_as_checks.py` does not change. Its checks give 20 failures where they gave 127.

### Changed: public names of the finished library (F-16)

`nmi.extract_embeddings(model_path, x, y, model=nmi.Model(...), device=None)` takes its signals as every function does and the settings that a saved network could not store as `nmi.Model`. `neural_mi.estimators` and `neural_mi.data.processors` have an `__all__`. `neural_mi.models` lists the tables of its encoders, critics and decoders. `neural_mi.data` no longer exports `RowsDataset`. The details of a result of pairs name the channels of its rows and of its columns `channel_names_x` and `channel_names_y`, or `channel_names_source` and `channel_names_target`. `plot_bias_correction_fit` is `plot_rigorous_fit(trainings, fit)`. The functions `plot_sweep_*` take `dataframe`. The generators take `latent_dim` and `n_channels` in place of `d` and `n_neurons`. The two transfer entropies list `history_window, future_window, both_directions, stride`. The signals and the window of the fourteen functions have type annotations. No number changes.

### Changed: the messages use the names of the call (F-14)

The messages named an earlier form of the library, classes of the package, the signals as X, Y and W, settings without their group and a lag in two units. They now use the names of the call. A wrong value of a setting has one form that names its group, as in "nmi.Training(max_epochs=...) must be at least 1. It is 0." A missing or a surplus argument names the function and its signals. A message about a signal names it with the argument of the call, such as `source` or `given`. A message about a network names its two sides X and Y, as the pages do. A setting is written with its group, its record or its function, as in `Model(critic='hybrid')` or `dimensionality(embedding_dims=...)`. The two lines about a lag of spike times both give seconds. The two stops of the trainer for a held-out MI of NaN name the reason. The warnings about a split of overlapping rows say in which unit the step and the span of a row are. The line of the data check gives the count of held-out rows and leaves the reading to the warnings about the curve. No number changes. The record of the 638 calls of `rules_as_checks.py` does not change.

### Changed: the docstrings and the comments say what the code is (F-13)

Docstrings and comments named an earlier form of the library: `run()`, `run.Call`, the configs of the modes, the route "reslice" and modules and functions that no longer exist. They now name `engine.run`, `engine.Call`, the call, the modules that exist and the route `unfold`. The docstrings of the two transfer entropies say that the correction extrapolates both directions. The arguments of `lag` name the signals as each function names them. The example of `animate()` uses a result of one network. The seed of `generate_categorical_pair` defaults to 0 in its docstring as in its signature. The internal names that kept an earlier name of a setting follow the settings: `critic`, `encoder`, `settings` for `base_params`, `embedding_params` and the `params` of the tasks, `repeat_ids`, `duration`, `encoding_method` and `estimate` for `mi_corrected` and `mi_estimate`. A fit holds its value under `estimate`. `plot_bias_correction_fit` reads a row of `result.repeats` and draws its line from `estimate_raw` where that value is finite. The engine imports every name in one form. No number changes. The record of the 638 calls of `rules_as_checks.py` does not change.

### Changed: the pages say what the library does (F-12)

Lines of the pages described an earlier form of the library or something that the code does not do. They now follow the code. A permutation test warns below `Permutation(warn_permutations_below=...)` trials, 20 by default. `extract_embeddings` cuts no window. The page says how `create_dataset` builds rows that a saved network reads. A result has the held-out curve, and `Output(track_train_mi=True)` adds the training curve. The settings, the keys and the modules that the pages name are those of the library: `split_method`, `split_gap_fraction`, `encoding_method`, `y`, `result.settings` and `neural_mi.messages`. `reference/INTERNALS.md` gives the two stages of a call that it left out, the plan of a quantity over time and recipes for a setting and for a critic. The other recipes name every table that they touch. `reference/TESTING.md` describes three files as they are and lists the helper of the settings of the trainer. The user pages give one name to each set: "quantity over time", "difference quantity", "group of settings" and "signal". The first use of "difference quantity" says which quantities it means. No code changes.

### Changed: code in the module of its job (F-11)

Some code sat in a module whose stated job is another one. The report on the rows of a call moved from `analysis/estimate.py` to a module of its own, `analysis/report.py`, with public names. The function that says which streams the encoders scale moved there as well, from `models/factory.py`. The two messages about the settings of a network moved from the engine to `validation.py`, where the checks of the settings are. The two warnings of the split moved from `data/rows.py` to `training/split.py`. The checks of the records and the messages about dropped windows stay in `data/plan.py`. The checks of the counts of a quantity by offsets stay in `data/offsets.py`. Two refusals of streams stay in `data/grid.py`. `constant_channels` and `RATE_QUANTITIES` stay in `transforms.py`. The docstring of each of these modules names what it holds. A name that another module of the package imports no longer starts with an underscore. 46 names changed in 54 imports, among them `grid.PAUSE_TOLERANCE`, `places.listed_as` and the checks that the engine imports from `validation.py`. No number changes. The record of the 638 calls of `rules_as_checks.py` does not change.

### Changed: one home for what is written twice (F-10)

Principle 1 asks that each concept is defined in one place. The audit listed 28 kinds of defaults, bounds, lists of names, rules and lines of code that the library wrote in two places or more. Each of them now has one home. The other places read it. The shared arguments take their defaults from `quantities.SHARED`, so `engine.run` declares none. `dimensionality()` and `coding_precision()` take the defaults of their settings from `MODES`. The check of the settings reads the type, the minimum, the maximum and the allowed values of each setting in one function. `batch_size` has the minimum 2 in the schema, so `Training(batch_size=1)` stops before any work. The refusal of an estimator that trains no network names the four bounds of the registry of the estimators. `help(nmi.Estimator)` lists the options of each estimator from the functions of the estimators. One check refuses a window, a rate, a bin or a step that is no positive number. It reads a NumPy number as the plain number and refuses a bool, as the check of the settings does. `nmi.Continuous(x, sample_rate=np.int64(100))` therefore runs. `window_size=True` stops. One flag says whether a process is a worker of the pool of the library. A call in a process that the user started now chooses its device as a call in the main process does, as `reference/USING.md` says. `devices.py` holds every rule on the kinds of device. The two spike datasets share their sorting, their extent and their validity. An empty population of binned spikes with `duration` now ends at `duration`. The table `repeats` of a ladder without a fit has the four columns of the curvature, as the table of a fitted ladder has them. Their values are NaN. `offsets.build_rows` is gone, because `build_offset_arrays` is the one builder of rows by offset. Five refusals that the library wrote twice are one function each. The decoders, the convolutional encoders and the critics keep in their base classes what each class of the family stored itself. The GRU and the LSTM decoder share one class, as their encoders do. The names of their layers stay, so a saved network keeps the keys of its weights. Item 19 of the step belongs to F-25. The trainer keeps `np.random.RandomState`, because a NumPy `Generator` draws other numbers. No estimate changes. The record of the 638 calls of `rules_as_checks.py` does not change. The snapshot of the seven rigorous cases gains the four columns of the curvature. Its numbers stay.

### Removed: what no public call reaches (F-09)

Phase X deleted the code that nothing reached. The moves of Part 2 left new code of this kind. The audit listed it. This entry deletes it. `estimate.estimate_terms` and `ladder.ladder` repeated what `estimate.estimates` does, each with a log line of its own. Only tests called them. Both are gone. So are `quantity.combined_spread` and the entry `per_run` of `combine_terms` that existed for it, `lag._shift_data`, `lag._n_items`, `quantities._is_sweep`, `MissingRows.with_rows`, `rows.window_rows` and `defaults.CURVE_SETTINGS`. `_lag_in_samples` loses an error that no kind of stream reaches. `neural_mi/analysis/__init__.py` and `neural_mi/training/__init__.py` export nothing, because nothing imported their names from the packages. `Results.plot()` loses its refusal of a result without a figure, because only a result built by hand reached it. Nine calls of `.lower()` on the name of an encoder are gone, because the check of the settings refuses a name in capitals. Four branches that a check before them stops are gone: the unknown critic of `build_critic`, a `Preprocessing` given as a dictionary in `transforms.resolve` and in `check.check_settings`, the keys of the grid of `'run'` with the default function `'mi'` of a refusal, and the log line of a network of the "new format". Nothing read the following arguments and attributes. They are gone too: `embedding_dim` and `**kwargs` of the three critics, `true_value` and `estimated_values` of `plot_sweep_curve`, `name` of `setup_logger`, `rename` of `config._non_none`, the empty class `_BaseMLP` and the six settings of the decoders that a saved network carried and its loader never read. `gaussian_mi` and `gaussian_cmi` keep their unused `seed`, because the task passes a seed to every estimator. Its default is 0, as for `ksg_mi`. `custom_smoothing_fn` stays, as the owner decided. F-31 makes it a setting of `nmi.Evaluation`. The tests of `estimate_terms`, `ladder` and `_shift_data` now call `estimates` and `_shift_streams`, the functions that a call runs. The tests of `combined_spread`, of the refusal of a result without a figure and of `_BaseMLP` went with them. No number changes. The record of the 638 calls of `rules_as_checks.py` does not change.

### Changed: the key of a quantity is the name of its function (F-08)

`QUANTITIES` named two quantities otherwise than their functions: `conditional` for `conditional_mi` and `interaction` for `interaction_information`. Three functions wrote `result.settings['quantity']` after the engine returned, so that the key held the name of the function. `interaction_information` passed its quantity as a bare string. A result of `conditional_mi` therefore had `'conditional_mi'` in its settings and `'conditional'` in its view. The keys are now `conditional_mi` and `interaction_information`. The three overwrites are gone. Every function passes `Quantity(...)`. The settings of a result no longer hold the key `quantity`, because the key `function` holds the same string. The heading of `summary()` names the function. The summary no longer prints a row `quantity` that repeated it. A network that a call saves into a directory is named after the function of the call. The test of `estimate.produce_estimates` that gives transfer entropy `details[config_id]['n_samples']` is a field of the entry (`QuantityKind.reports_n_samples`). The summary of an estimate has the name of its figure, `training`, as the summary of every other analysis has. It was named `sweep`. The function `conditional_transfer_entropy` still computes the quantity `transfer_entropy`. The messages still name a quantity by its label. Both wait for the owner with the clause of ruling G-02 on them. So do `transforms.RATE_QUANTITIES` and `quantities.DIRECTED`. Their lists hold the name `conditional_transfer_entropy`. No estimate changes. The view of a result of `conditional_mi` and of `interaction_information` names the function. The record of the 638 calls of `rules_as_checks.py` does not change.

### Changed: one table of the analyses and one word for an analysis (F-07)

The owner decided on 3 Dec 2026 that `mode` goes. Inside the package the arrangement of the earlier form stayed. `analysis/modes.py` had two tables with the same four keys, `MODES` and `ANALYSES`. The package said "mode", "procedure" and "analysis" for one thing. The package now has one table, `MODES`. An entry holds the requests that its analysis can refuse, each as True or as the reason of the refusal. The entry `precision` is `coding_precision`, the name of its function. The engine takes the analysis of a measurement from the name of its function. `quantities.py` therefore passes no name of an analysis. Its list `MEASUREMENTS` is read from the table. `Call.mode` is `Call.analysis`. `Call.mode_settings` and the function `mode_settings` are `analysis_settings`. The settings of an analysis no longer hold `n_workers`, so the three filters that took it out again are gone. The settings of the rigorous correction stay apart from those of the analysis, so the filters that split them again are gone. `networks_of` takes the correction as an argument of its own. The count of the networks of `dimensionality()` is a field of its entry (`dimensionality.networks_per_estimate`). `Mode.groups_by_axis` was False in every entry. The view of a result no longer holds it. The fields `grid` and `custom_split` of the table of the requests were True in every row, so the refusal of a grid stopped no call. Every analysis accepts a grid and custom split indices. Four messages that no public call reached are gone: the warning about a third stream that the quantity does not read, the refusals of a quantity without W and of a call without Y, and the refusal of a grid over a setting of an analysis. The rule on names or the check of a public function stops each case first. The words "mode" and "procedure" leave the names, the docstrings, the comments and the pages. The class `Mode`, the table `MODES` and the file `analysis/modes.py` keep their names, because step E-14 keeps them until the owner answers for the clause of ruling G-01 that renames them. The table of `reference/USING.md` loses the three columns that held the same answer in every row. A sentence says what every analysis accepts. A network that `coding_precision()` saves into a directory is named after `coding_precision`. No number changes. The record of the 638 calls of `rules_as_checks.py` does not change.

### Changed: every producer takes the plan of the call (F-06)

Since E-05 every mode trains from one plan of the rows of the call. The interfaces of the earlier form stayed beside the plan. The four producers, `modes.produce`, `permutation.permutation_nulls` and `permutation._trial` took X, Y and W as three arguments. The engine passed the plan as X and `None` as Y and W. Five functions accepted a plan or raw arrays, although the package passed them only the plan. A producer now takes the plan, the settings, the grid and its keyword arguments. `permutation.shift_x`, `permutation._window_rows` and `permutation.check_circular_room` take the plan. `estimate.pair_plan` takes the records of the streams. The rows of a task are always the streams of a plan (`TermRows`). The parameters that no caller of the package varied are gone. These are `mode` of the two warnings of the data check, the axis and the third return value of `single_network_rows`, `value_col` of `aggregate`, `check` of `data.streams.prepare` and the form of `encoder_scales` as one bool. `RowsDataset` needs Y. The dataset classes of the processors no longer take `window_manager`, `device` and `data_device`. They store their windows on the CPU. The plan places the rows of a task on its device, as it did before. `WindowManager` no longer takes `t_start` and `t_end` and no longer builds a grid of its own. A plan attaches its grid of starts (`shifters._attach`). `build_offset_arrays` no longer takes `dtype`. It returns the arrays of A, B and C without their count. `dimensionality._dimensionality` is gone. `produce_dimensionality`, `run_dimensionality_analysis` and `_warn_if_shift_windows_dead` need the keys that the caller set. `prepare` keeps `rate`, because `estimate.prepare_offsets` passes a value that depends on the quantity. The tests build their plans with `tests/plan_factory.py`. Three tests of the deleted parameters went with them. No number changes. The record of the 638 calls of `rules_as_checks.py` does not change.

### Changed: each signal is described once, by its record (F-05)

The engine described each signal twice. It kept a typed record of each signal (`data.plan.Stream`) in `Call.streams` and wrote the same facts into the settings of the call under six keys of the earlier group of the streams, two keys of the clocks of X and Y, and a seventh key for the third signal that nothing wrote. A grid took these keys and `gamma`, a key that no code read. `nmi.mi(x, y, window_size=5, sweep_grid=...)` over one of the keys stopped with a `KeyError`. `nmi.Continuous(x, time=t)` suggested a key of the grid for the clock. A result of a list of windows recorded two of the keys. The data check called the rows of a third spike signal "spike times" although they held counts per bin, because it read a key that nothing wrote. A function over time turned each record into a dictionary and back, so it resolved the settings of a signal twice and raised the warning about an unused setting twice (`audit_reproductions.py` of the audit). Every place now reads the records, from `Call.streams` or from the plan at hand. The keys, the clocks and `gamma` leave the schema of the settings. The pairs and `dimensionality()` cut their plans from the records of the plan that they receive, and a half of X keeps the clock, the processor and the settings of X. A function over time passes the records to the rows by offset (`offsets.grid_rows`), so the settings of a record are resolved once. The value that pads the spike times of each side reaches a network as `_padding_values`. A saved network keeps it in place of the two keys of the settings of X and Y. A grid takes the settings of the schema, of the records and of the quantity, and `lag`. `verbose`, `show_progress`, `device` and `warn_networks_above` are arguments of every function, so a grid answers them as it answers `n_workers`. `random_seed` is the setting of the argument `seed`, and a grid refuses it as a name that no other part of the library has. The entry of `lag` in the schema takes lags in samples or in seconds. No number changes. The file of a saved network holds `_padding_values` in place of the two keys.

### Fixed: a circular shift without room stops the call (F-46)

`nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=21, min_shift_fraction=0.499))` on 101 rows returned a p-value of 1.000. All 21 null values equaled the estimate of 1.276 bits, and no message named the setting (`separate_audit_reproductions.py` of the audit). A circular shift is drawn between that share of the samples of X and one minus it. For 101 samples and 0.499 the shift had to be 51 samples at least and 50 at most, so no whole shift existed. `permutation._circular_offset` then returned 0, and every trial ran the observed call again. The call now checks the room of the shift where its plan is built, before any training (`permutation.check_circular_room`). A call whose X leaves no whole shift stops with the number of samples, the share and the two bounds. `_circular_offset` no longer returns 0 for an empty range. A spike population moves by a time and always has room. No number of a call that runs changes.

### Fixed: a plain estimate of KSG below zero is reported as 0 (F-45)

The pages say that a quantity that cannot be negative is never reported below zero. With KSG the library did so for a rigorous estimate, a conditional MI and a transfer entropy, but not for a plain estimate. `nmi.mi(x, y, estimator=nmi.Estimator('ksg'))` on independent signals of 500 samples reported -0.0495, -0.0160 and -0.0346 bits for three recordings, without `estimate_raw` and without a warning. Half of the null values of a permutation test lay below zero (`separate_audit_reproductions.py` of the audit). The owner chose that the plain estimate follows the pages. A plain estimate of a quantity of one term whose estimator trains no network now gets the floor of a fit (`estimate._floor_plain_estimates`). `estimate` is then 0, `estimate_raw` keeps the measured value, and the call warns with the message of a negative difference. Every row of such an estimator has `estimate_raw`, as a row of a difference has it. `train_mi` stays the measured value. The mean over the repeats takes the path of measured values (`assemble.aggregate`), so `estimate_raw_mean` keeps the measured mean. `aggregate` now decides that path for each row of the dataframe, so a trained network in a grid beside KSG keeps its own numbers. The null values of a permutation test are no longer below zero, and `null_distribution_raw` keeps them as measured. A term of a difference and a rung of a ladder keep their measured value. In the record of `rules_as_checks.py` two calls change, plain KSG estimates of `mi` and `cross_predictive_information` on independent series that go from -0.0356 and -0.0643 bits to 0. The two cases of the snapshot with a plain estimate of `'ksg'` or `'gaussian'` gain the columns `estimate_raw` and `estimate_raw_mean`.

### Fixed: `equalize_rows` measures a signal at another rate in its own samples (F-41, follow-up)

A list of lags with `equalize_rows=True` cut every stream of samples to the number of samples of the first one. A third signal W at twice the rate of X then lost half of its samples. `nmi.conditional_mi(x, y, given=w, window_size=0.2, lag=[0.0, 0.1], equalize_rows=True)` with X and Y at 20 Hz and W at 40 Hz read 48 and 48 rows, where the same call without the setting reads 99 and 98. The rule of `equalize_rows` gives every point as many rows as the point with the fewest has, here 98. Each stream of samples now keeps, at every lag, as many first samples as it has at the lag with the fewest (`engine._lagged_streams`). The call reads 98 and 98 rows. A call whose streams have one rate gives the numbers of before.

### Fixed: the matrix of the pairs holds the values of the dataframe (F-44)

A result of pairs gives the value of a pair twice, in `dataframe` and in `details[config_id]['estimate_matrix']`. The two differed when a repeat was reported as 0. `nmi.mi(x, pairwise=True, n_repeats=3)` had 0.001376 bits in the dataframe and 0.000917 bits in the matrix for one pair. The repeats of that pair were 0.000909, 0.001842 and 0. `nmi.transfer_entropy(x, history_window=1, pairwise=True, n_repeats=3)` had 0.000132 bits in the dataframe and 0.000228 bits in the matrix for one pair (`separate_audit_reproductions.py` of the audit). The dataframe follows the rule of `reference/THEORY.md` ("The reported number"). The matrix took the mean of the reported values in a line of its own. Each entry of the matrix is now the value of its pair in the dataframe, `estimate_mean`, or `estimate_reverse_mean` for the other order of a pair. Both come from `assemble.aggregate`, the one home of the mean over the repeats. An entry of the matrix changes where a repeat of its pair is reported as 0. The dataframe does not change.

### Fixed: a value of a grid gets the refusal of a fixed setting (F-43)

`nmi.dimensionality(x, y, estimator=nmi.Estimator('gaussian'))` stops with "dimensionality() reads the embeddings of a trained critic, and estimator='gaussian' trains none." `nmi.coding_precision` stops with the same reason. The same estimators passed as values of a grid. `nmi.dimensionality(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']})` ran and reported one value for every embedding dimension. `nmi.coding_precision(x, y, corruption_levels=[0.1, 1.0], sweep_grid={'estimator': ['gaussian', 'ksg']})` ran and gave NaN for all 6 values of its result, without a warning (`separate_audit_reproductions.py` of the audit). The check read the estimator of the group only. It now reads the estimator of every configuration of the grid as well. A grid that names an estimator that trains no network stops before any work, with the text of the fixed setting and the name of that estimator. A grid over `'infonce'` and `'smile'` runs. No number of a call that runs changes. Two calls that ran stop.

### Fixed: a function over time reads its time step from each configuration of a grid (F-42)

A grid can take a setting of a record as a key, such as `bin_size`. A function over time read its time step from the records once, before the grid (`engine._described_signals`), and wrote it as the window of every signal. `nmi.transfer_entropy(source=nmi.Spikes(a, bin_size=0.01), target=nmi.Spikes(b, bin_size=0.01), history_window=1, sweep_grid={'bin_size': [0.01, 0.02]})` therefore returned 415 rows with 0.000392 bits for both values. One call for each value returns 415 rows with 0.000392 bits and 207 rows with 0.000746 bits (`separate_audit_reproductions.py` of the audit). With records without `bin_size` the grid stopped with "The signal `source` is a nmi.Spikes() signal without bin_size", although each configuration has one. A grid over `sample_rate` on two continuous records without a rate stopped with a message about a categorical signal that the call does not have. Each part of the preparation loop now reads the time step of the call from its own settings (`engine._run_preparation_grid`, with `engine._time_step` for a record and for a stream). A spike record without `bin_size` runs when the grid gives one. The grid over `bin_size` returns the rows and the estimates of the two separate calls. The grid over `sample_rate` returns 398 rows for each value. In the record of `rules_as_checks.py` 27 calls change, all of them a grid over `bin_size` or `sample_rate` in one of the nine functions over time. No number of a call without such a grid changes.

### Fixed: `equalize_rows` keeps every neuron of a spike signal and counts the rows of the pairs over time (F-41)

`equalize_rows=True` gives every point of a grid that changes the rows as many rows as the point with the fewest has. Two kinds of call did something else. A list of lags cut every stream to the first items of the shortest X. The items of a spike signal are its neurons, so `nmi.mi(nmi.Spikes(a, bin_size=0.25), nmi.Spikes(b, bin_size=0.25), pairwise=True, window_size=0.5, lag=[0.0, 0.1], equalize_rows=True)` with 2 neurons in `a` and 3 in `b` returned a matrix of 2 x 2 without a message. With the spike signal as X and a continuous signal as Y, the same arguments stopped with "Maximum allowed size exceeded" (`separate_audit_reproductions.py` of the audit). The lags now cut only a stream of samples, to the samples that the first stream of samples has in the lag with the fewest (`engine._lagged_streams`). A spike signal keeps every neuron. `engine._equalized` then gives the rows of every lag one number. The pairs of a function over time build their rows afterwards, each from its own two channels. `nmi.transfer_entropy(x, history_window=[1, 4], pairwise=True, equalize_rows=True)` on 400 samples estimated on 399 and 396 rows, while the log said that every point keeps its first 400 rows. `_equalized` now counts the rows that the pairs build (`pairwise.pair_rows`). The count cuts the rows of each pair (`pairwise._offset_pairs`). The call estimates on 396 and 396 rows. The log says 396. The call of the first example returns the two pairs that it left out. The call with a continuous Y runs. The estimate at `history_window=1` changes, because it reads 396 rows in place of 399. No number of a call on arrays without `pairwise` changes.

### Fixed: two labels with one time stamp are read at their time stamps (F-53)

A call with `nmi.Categorical(reading_method='timestamps')` stopped on two labels with one time stamp: "The timestamps of nmi.Categorical() of 'y' must increase from each sample to the next." Two events of a device that stamps in whole milliseconds can share a time stamp. The reader of the entry on F-40 below holds both labels. A slot counts them. `check_record` refused equal time stamps for every record with a clock. Under `'timestamps'` it now accepts them and refuses only time stamps that go back. The period of the labels stays the median interval of their time stamps. Where half or more of the intervals are 0, that period is 0. The call then stops with this reason. Under the default `'clock'` the refusal stays, because the reading on a clock holds one sample at each time. Its message now gives the number of labels with the time stamp of the label before them and names `nmi.Categorical(..., reading_method='timestamps')`. With 200 labels at random times and two of them on one time stamp, the call of `label_readers_after_the_third_round.py` of the audit runs and keeps 87 windows. No number of a call that ran changes. The record of the 638 calls of `rules_as_checks.py` does not change.

### Fixed: a slow label follows its rule on every route and at its bound (F-52)

The rule of the entry on F-39 below did not reach two kinds of windows. The first was a call on a regular clock whose step is a whole number of label periods. Such a call cut its rows by sample number, so row i held label i wherever that label was stamped. With X at 100 Hz from 0 s, one label every 2 s from 0.9 s, a window of 0.5 s and a step of 2 s, every window held a label stamped 1.8 windows after its start. `nmi.mi` gave 0.01 bits on these rows, without a warning. The same time stamps with a jitter of 0.01 ms took the grid in time and gave 1.00 bits (`label_readers_after_the_third_round.py` of the audit). Such a stream now takes the grid in time as well (`RowPlan.route`). Whether its window is shorter than one period is judged as `grid.slotted_samples` judges it, within a hundredth of a period. The call above now gives 1.00 bits. A call in which no window holds a label of its own stops with the message of F-39. The moved rows of such a call follow the rule as well. The second kind was a label 0.45 windows after a start. With a step as long as the window, that label lies 0.55 windows before the next start. The bound before a start had a tolerance of a millionth of a window and the bound after a start had none, so a label just before that place was held by two windows. With one label every 0.075 s and a window of 0.05 s, 195 of 266 such labels were held by two windows. Both bounds now lie a millionth of a window earlier, so every label is held by one window. The rows change for a categorical signal that is slower than the window, on a regular clock and with a step of a whole number of label periods. They change as well for a label within a millionth of a window of the place 0.45 windows after a start. No case of the snapshot reads such a signal. The record of the 638 calls of `rules_as_checks.py` does not change.

### Fixed: a label with the time stamp of the sample beside it is not counted as far from its slot (F-51)

The warning of the previous entry appeared in 8 of the 14 calls of `labels_beside_their_samples.py`. These calls give X and the labels the same time stamps, as two channels of one device have them. The stamps of the 8 calls drift 0.67 to 3.33 periods off the line that the reader fits to them. The reader then takes the sample before a start at every start, or the sample after it, up to one period away. X reads the same sample, so every row of these calls holds the labels of the samples of X. The setting that the warning named made these rows worse. With a window of one sample, 7201 of 19906 to 10288 of 20000 rows then held the labels of the samples of X. On intervals with a noise of 2 % and on a rate that falls by 0.2 %, `nmi.mi` with white noise as X and its sign as the label gave 0.18 and 0.12 bits with that setting. The default reading gives 0.99 bits on both (`labels_far_from_their_slot.py` of the audit). The count now leaves out a far label when every other signal that is read on a clock holds a sample with the time stamp of the label at the place of its slot in the same window (`_warn_labels_off_clock`, with `stamps_held` of the continuous and of the categorical dataset). A continuous signal without an interpolation and a categorical signal with `reading_method='clock'` are read on a clock. The place of slot k is the sample k label periods after the first sample of the window, rounded to a whole sample of the signal. Two time stamps are the same within a millionth of a label period. A call without another signal on a clock counts every far label. The 14 calls give no warning. Nor does a call in which X, a second signal and the labels share stamps that drift. In 48 of the 58 calls of the script the number in the warning stays as it was. Among them are the 22 kinds of labels on a clock, the 6 kinds on no clock, slow labels with a jitter, labels that drift alone and labels beside a signal on another clock. Labels twice as fast as X on its drifting stamps are counted for 1859 of 20015 labels, where 3215 were counted before. A label between two samples of X has the time stamp of no sample of X. No row and no number changes.

### Added: `nmi.Categorical(reading_method='timestamps')` reads labels at their time stamps (F-40)

A call read every categorical signal as samples on a clock, also when its labels lie on no clock. With 658 labels at random times (about one every 0.3 s) and a window of 0.5 s, 93 labels were held by no window and 27 by two (`labels_under_each_reading.py` of the audit). The label of a row of `'majority_vote'` was stamped outside the window of the row in 108 of 348 rows. No message said so. `nmi.Categorical` now has the setting `reading_method`. Its default, `'clock'`, is the reading of the previous entry. `'timestamps'` gives a window every label that is stamped inside it, each in the slot that its stamp falls in (`grid.stamped_samples`). A label stamped less than a millionth of the window before a start belongs to the window that starts there. No clock is fitted for this reading. Such a stream always takes the grid in time. The grid starts on a sample of a signal that is read on a clock. A chunk of a rigorous call takes the period of the whole stream, so its slots are the slots of the whole plan. Under `'full_trajectory'` a slot holds the number of its labels of each category, so a slot with two labels of one category holds 2. The owner chose this way. Under `'clock'` a slot holds one label at most, so its entries stay a one-hot vector. With the labels at random times, every row of the three encodings holds the labels that are stamped inside its window, in 323 of 323 rows. A call with `'clock'` counts the labels of its kept windows that are stamped more than 0.8 slots before the time of their slot or more than 0.7 slots after it. A slot here is one label period long and at most as long as the window. When the count is above zero, the call warns and names `reading_method='timestamps'`. The warning appears for six kinds of labels on no clock of the audit's script and for none of its 22 kinds of labels on a clock. It appears as well for labels whose stamps drift 0.67 to 3.33 periods off one line, in 8 of the 14 calls of `labels_beside_their_samples.py`. A call without the setting returns the rows that it returned before.

### Fixed: a label that is slower than the window belongs to one window (F-39)

A categorical window that is shorter than one period of its labels has one slot. Since F-32 that slot held the label that the start of the window reads, at any distance inside a stretch. Every window between two labels therefore held a label. With one label every 2 s and a window of 0.5 s, one label was held by up to 4 windows. `nmi.mi` gave 0.14, 0.45 and 0.60 bits for three meanings of a label, where one window for each label gives 0.96 to 1.00 bits (`labels_slower_than_the_window.py` of the audit). Such a window now holds the label that its start reads only when the label lies at most 0.55 windows before the start or less than 0.45 windows after it, on the clock of its stretch. These are the bounds of `nearest_samples` with the window in the place of the period. A label that is slower than the window therefore belongs to the window whose start is nearest to it. The owner chose this reading. A window within a hundredth of a period of one period counts as one period, as in `samples_in`. A clock at 100 Hz whose rate falls by 0.2 % over the recording therefore keeps its reading beside a window of 0.01 s. The call drops a window without a label. Its message gives such a window as a cause of its own and names no value of `min_coverage_fraction` for it, because no value keeps it. With one label every 2 s the call keeps 100 of 399 windows and warns. `nmi.mi` gives 1.00, 1.00 and 0.88 bits for labels on the starts of the windows and 0.99, 0.99 and 0.98 bits for labels 0.15 s after them.

### Fixed: a chunk of a rigorous call holds the rows of the whole plan (F-38)

A rigorous call cuts its rows into chunks (`RowPlan.cut`), and a chunk should hold the rows of the whole plan at its indices. On the grid in time it held other rows in two cases. A chunk cut a spike stream to `[start, end)` without the tolerance that F-33 gave the readers of spikes. Its first row therefore lost a spike that lay a rounding error before its start. With one such spike before every window, every chunk of 50 rows held another first row than the whole plan (`spikes_on_edges_after_the_fix.py` of the audit). A chunk also measured the period of each stream of samples on its own stamps and fitted the clock of each stretch to them. A start near the place where a reader takes the next sample then read another sample than in the whole plan. With a second signal 0.44 periods late and a jitter of 5 % of a period in both clocks, 35 of 113 chunks of 40 rows held other rows (`labels_beside_their_samples.py`). A chunk now keeps the spikes up to a millionth of a window before its start. A stream of samples of a chunk carries the period and the clock of the whole stream (`Stream.clock`). Its readers take them (`nearest_samples`, `owned_samples` and `slotted_samples`). In both scripts every chunk now holds the rows of the whole plan. A chunk of a plan that a call cut before its ladder holds them as well. The moved rows of a chunk are the moved rows of the whole plan. A part of a longer stream gives no warning about its first interval, because it uses the period of the longer stream. The rungs of a rigorous call change where a chunk held other rows. No case of the snapshot cuts a plan on the grid in time.

### Fixed: a categorical window holds the labels of the samples that a continuous window holds (F-37)

A categorical window and a continuous window read their samples by two rules. Since F-32 a label went into the slot whose start is nearest to its time on the line fitted to its stretch, and into the later slot at a tie. A continuous window starts with the sample nearest to its start, and with the earlier one when the start lies within a twentieth of a period of the middle between two samples (`nearest_samples`). The two rules differ for a label that lies 0.45 to 0.5 periods after the start of a slot. With labels and a continuous signal on the same time stamps at 100.02 Hz, 1000 of 19996 rows held the label of the sample after the sample of the continuous signal (`labels_beside_their_samples.py` of the audit). The categorical reader also lost labels where the stamps lie more than half a period off the line fitted to them. With intervals of 10 ms and a noise of 2 %, the call kept 18397 of the 19995 windows that two continuous signals keep. `nmi.mi` of white noise and its sign gave 0.83 bits on such stamps, for an exact value of 1 bit. A categorical window now holds the labels of the samples that a continuous window with the same start holds, as the amended ruling G-31 of the audit says. Its first slot holds the label of the sample that `nearest_samples` reads at its start. The next slots hold the labels of the samples that follow it in its stretch. Where the stretch ends inside the window, the next slot whose start reads a later sample holds that sample. `slotted_samples` calls `nearest_samples`, so one function says which sample a start reads for both kinds of signal. In the script of the audit every row of the labels holds the labels of the samples of the continuous signal, for seven kinds of time stamps and for a second clock up to 0.7 periods late. Its four calls of `nmi.mi` give 0.99 bits. The numbers of a call that reads a categorical signal on a grid in time change where its windows do not start on its samples. No case of the snapshot reads one.

### Fixed: a spike on the edge of a bin or of a window counts in the bin and the window that start there (F-33)

A window of spikes took the spikes with `start <= spike < start + window_size`, and a binned window gave each spike the bin `floor(since_start / window_size * n_bins)`. Neither comparison had a tolerance. The starts of the windows come from `np.arange`. A spike that lay on an edge up to rounding therefore fell on either side. With one spike on the first edge of each bin of 0.01 s, 660 of 1000 rows of 2 bins held another count than one spike in each bin (the script of the rows of the audit). A spike less than a millionth of a bin before an edge of a bin or of a window now lies on the edge and counts in the bin and the window that start there. In a window of spike times the tolerance is a millionth of the window. A spike on the start keeps the time 0 there, so the rule for a spike exactly at the start of its window applies to it. In the script of the rows all 240 cases of parts 1 and 2 follow their rule. The numbers of a call whose spikes lie on the edges of its bins change. No case of the snapshot has such spikes.

### Fixed: a categorical window on a grid in time holds the labels of its own samples (F-32)

The reader of a categorical window took the labels whose stamps fall in `[start, start + window_size)`, with no tolerance, and put each label into the slot that its stamp falls in. The starts of the windows lie on the stamps of the first signal up to rounding. A stamp a rounding error before a start therefore put its label into the window before. There the label fell outside the slots and was lost. With labels that start three samples after a continuous signal on one clock at 100 Hz and a window of one sample, 2865 of 2904 kept rows held the label of the next sample, and `nmi.mi` of a signal and its sign fell from 0.95 to -0.02 bits. A jitter of 0.1 % of a period left no row of 400 with the labels of its samples. A label now goes into the slot of a window whose start is nearest to its time, and into the later slot at a tie, as ruling G-31 of the audit says. Its time is read on the line fitted to the stamps of its stretch (`_fitted_clock`), as a continuous window and a row over time read theirs. One function of `data/grid.py`, `slotted_samples`, decides which labels a window holds and in which slot. In the script of the audit every case of a categorical signal beside a continuous or a categorical signal follows the rule, and a jitter of up to 5 % of a period leaves 400 of 400 rows right. The numbers of a call that reads a categorical signal on a grid in time change. No case of the snapshot reads one.

### Fixed: a rigorous difference reports the ceiling and the saturation of each gamma (F-04)

A rigorous call of a quantity of several terms reported no ceiling and no saturation for its values of gamma. The warning "Rigorous fit uses the saturated gamma" therefore could not arise for conditional MI, transfer entropy and interaction information. The rung of such a quantity held only its value, its curve diagnosis and the paths of its saved networks (`rung` in `analysis/quantity.py`). It now reports the ceiling of its rows and the saturation of its joint term. Every term of a rung reads the same rows, so the terms share one ceiling. The joint term has the largest value, so it comes nearest to that ceiling. The fit also read its threshold `warn_ceiling_fraction_above` from a column of the table of the rungs. `fit_ladder` now takes the threshold as an argument, and `fit_ladders` reads it from the settings of the configuration of each ladder. `details` gains values for the difference quantities, and a call can gain a warning. No estimate changes.

### Fixed: the ceiling of each gamma of a rigorous result is converted once (F-03)

`details[config_id]['per_gamma_ceiling_mi']` of a rigorous result in bits was 1.4427 times too large. A network reports its ceiling in the units of the call, and `_per_gamma` in `analysis/estimate.py` converted the ceiling of each gamma from nats to bits once more. It now converts only the spread of the training values, because these arrive in nats. On the call of `audit_reproductions.py` the ceiling at gamma 1 was 14.7657 bits. It is now 10.2348 bits, the ceiling of its network. No estimate changes, and no case of the snapshot changes.

### Fixed: the figure and the animation of the pairs read the names of the pair columns from the result (F-02)

`pair_keys` names the two channels of a pair `channel_x` and `channel_y`, or `channel_source` and `channel_target` for a function whose signals are `source` and `target`. The matrix of the fit errors of a rigorous result read `channel_x` and `channel_y` by hand, so the figure of `transfer_entropy(x, history_window=2, pairwise=True, rigorous=...)` stopped with `KeyError: 'channel_x'`. The axes of the matrix were labelled "Channel Y" and "Channel X" for every result. `animate_training` took `channel_x`, `channel_y`, `channel_split_id` and `embedding_dim` as parameters of its own and put any other name into `**kwargs`. Nothing read `**kwargs` apart from `figsize`. The figure now reads the two columns from `result.view['axis']` and labels its axes with their words, such as "Source channel" and "Target channel". `animate_training` takes the values of the axis under the names of the view and refuses any other name. It takes `figsize` as a parameter of its own. The mode of the pairs declares no axis, and `view_of` takes the names from `pair_keys`. `reference/USING.md` says how a function with a direction names the keys of the embeddings of a pair. No number changes.

### Changed: no file that a user receives names the notes of the development (F-01)

`main` has no folder `plan/`, so a user cannot open a name that points into it. Lines outside `plan/` named a step, a file of the plan, a review of a phase or a decision of the owner. The new test found 59 of them on the code before this change. A copy of the branch without `plan/`, `paper.md`, `paper.bib`, `IDEAS.md` and `CLAUDE.md` failed its fast suite in `test_every_code_name_the_reference_pages_give_exists`, because `reference/TESTING.md` named `call_forms.py`. These lines now say what the code or the test does without such a name. The change touches six comments of the package, one line each of `MANIFEST.in` and `.github/workflows/tests.yml`, four rows of `TESTING.md` and 27 files of `tests/`. A docstring that cited a script for a number keeps the number and says how it was measured. The scripts were `chunking_in_training.py` (`models/critics.py` and `tests/test_models.py`), `ksg_tree_threads.py` (`estimators/ksg.py` and `tests/test_ksg.py`), `thirteenth_answer_facts.py` (`tests/test_gaussian_estimator.py`), `e08_lag_and_pairs_of_a_difference.py` (`tests/test_modifiers.py`), `precision_subsets.py` (`tests/test_precision.py`), `warn_once_workers.py` (`tests/test_repeated_messages.py`), `rows_of_a_record.py` (`tests/test_signals.py`), `reading_rules_library.py` (`tests/test_recorded_rows.py`) and `interpolation_kinds_exact.py` (`tests/test_interpolation.py`) in `plan/part2/established/`, and `numbers_guard.py` (`tests/characterisation/cases.py`) in `plan/part2/`. `tests/test_docs_drift.py` gains `test_no_file_that_a_user_receives_names_the_notes_of_the_development`. It reads every tracked file that reaches `main` and the release notes of this changelog. It fails on such a name. It takes the names of the files of the plan from `git ls-files`, so a new script is covered too. No number changes.

### Changed: the main process logs the device that it chooses for a call in every case

A call that names no device chooses the device of its trainings in `runner.choose_device`. The call logged its choice at the info level only when it had timed the GPU as well. A call that stayed on the CPU because its training would take less than `GPU_WORTH_SECONDS` there logged the choice at the debug level. A call on a machine without a GPU logged nothing. The main process now logs the device and the reason at the info level in all three cases. A worker process logs nothing, so that the workers of a call do not repeat the line. An estimator that trains no network logs nothing either. `MESSAGES.md` lists the line among the informational messages. `USING.md` says that the timing depends on the load of the machine, so that the same call can train on the GPU on a busy machine and on the CPU on an idle one, with slightly different estimates. The choice itself is unchanged, and no number changes. `tests/test_device.py` checks the line of each case and that a worker logs none.

### Changed: KSG searches its neighbours with k-d trees on every core when a call runs in one process

KSG searched the neighbours of a row with k-d trees up to 20 joint dimensions and compared every pair of rows above that, both on the threads of torch. A call in one process keeps the default of torch, 6 threads on the 12 cores of the machine of the measurements. In a process that is no worker of the library, the trees now run on every core (`threads_per_worker(1)`, or `OMP_NUM_THREADS` when it is set) and answer every search. On dataset 0 of the sample sweep of the README, with 4000 rows and 10000 joint dimensions, the search took 12.2 s in place of 40.8 s. From 100 to 10000 dimensions the trees on every core took less time than the search over all pairs on 6 threads. Below 100 dimensions they took at most 1.45 times as long, at most 0.25 s more at 5000 rows. In a worker of a parallel call both searches run on the worker's share of the cores, and the trees answer up to 20 dimensions as before. The owner chose this rule on 9 Dec 2026 (`plan/part2/established/ksg_tree_threads.py`, parts 3 and 4). The estimates do not change, because both searches find the same neighbours.

### Fixed: the script of the sample sweep calls KSG with `n_neighbors`, and a return annotation is corrected

`docs/figures/sample_sweep_draw.py` computes one dataset of the sample sweep of the README. It called `ksg_mi(x, y, k=k)`, and N-05 had renamed that argument to `n_neighbors`. The figure notebook did not notice, because it reads the sweep from its cache. `generate_nonlinear_from_latent` returns `x`, `y` and the exact MI, as its docstring says, but its annotation named two arrays. The annotation is now `tuple`.

### Fixed: a grid over estimators that train no network skips the checks of the encoder switches

`check_encoders` checked each configuration of a grid that differs in the settings of the encoders, with the estimator of the fixed settings. A grid `sweep_grid={'estimator': ['ksg', 'gaussian']}` beside `Model(use_pretrained_weights=True)` therefore stopped the call, because the fixed estimator was the default `'infonce'`. No configuration of that grid trains a network. The estimator is now one of the settings by which the configurations are checked, so each configuration is checked with its own estimator.

### Changed: the tutorial data are NumPy archives with their source (P-08)

Tutorial 04 loaded its two hippocampal sessions from pickles. A pickle can run code when it is loaded, and both files named the module `numpy.core.multiarray`. The sessions are now `tutorials/data/hippocampus_linear.npz` and `hippocampus_circular.npz`, loaded with `allow_pickle=False`. Every array and every number loads back exactly as the pickle held it. The two files take 5.0 MB in place of 8.1 MB. `tutorials/data/README.md` names the data set hc-11 of CRCNS and the two sessions of the rat Achilles. It says how the subset was made and gives the two citations that CRCNS asks for. `.gitignore` ignores every pickle of the folder.

### Added: a check of the archives that PyPI would receive (P-04)

`MANIFEST.in` says what the source distribution holds beside the package: the changelog, the citation file, the licence and the README. It leaves out the plan, `CLAUDE.md`, `IDEAS.md`, the tutorial data and the built documentation. A new job of `tests.yml` builds the wheel and the source distribution and runs `twine check --strict` on them. It lists both archives and fails on a file that should not ship or on a file that the source distribution lacks. It then installs the wheel in a clean environment and imports it.

### Changed: the version is written once (P-02)

The version was written by hand in `pyproject.toml`, in `neural_mi/__init__.py` and in `CITATION.cff`. `pyproject.toml` now declares it dynamic and reads `neural_mi.__version__`. The documentation already read it there. `CITATION.cff` keeps its own copy, because GitHub reads that file on its own. A test of `tests/test_docs_drift.py` fails when the two differ.

### Changed: an encoder is chosen, loaded and frozen by three settings (A-11)

`encoder` takes the name of every classification network of torchvision, as in `nmi.Model(encoder='resnet18')`. `torchvision.models.list_models(module=torchvision.models)` lists their names. The value `'pretrained_backbone'` and the setting `pytorch_predefined` go. The class `PretrainedBackboneEmbedding` is `TorchvisionEncoder`. A network of torchvision now trains by default, together with its channel adapter and its MLP head. Eight of the 80 networks of torchvision 0.29 could not be built before, because their layers do not run one after another: GoogLeNet, Inception v3, MaxViT and the five ViTs. They now run their own forward without their classification head. Two switches say how an encoder starts and which of its parts train. `use_pretrained_weights=True` loads the default weights of a network of torchvision. For an encoder without weights to load, such as `'mlp'` or a class of the user, the call stops before any work. The new switch `freeze_encoder=True` keeps any encoder fixed while a head on top of it trains (`FrozenEncoder`). A frozen network of torchvision keeps its own head. Any other frozen encoder gets an MLP head from its embedding to an embedding of the same size. A frozen encoder of the library with random weights warns. A Y side with an encoder of its own has the switches `use_pretrained_weights_y` and `freeze_encoder_y`. Both are off unless set. Any other Y side takes the switches of X.

`check_encoders` in `validation.py` checks the encoders of every configuration of a grid before any work. An estimator that trains no network, a `custom_critic` and a critic without an encoder per side skip its checks of the two switches. A name that neither the library nor torchvision knows stops the call. The message lists the encoders of the library and says that every name of torchvision is accepted. Without torchvision it names the extra `vision`. The check replaces the entry of `encoder` in `ALLOWED_VALUES`. It checks `encoder_y` as well, so `encoder_y` takes the names of `encoder` in lower case only. A saved network carries the three new settings, so `extract_embeddings` rebuilds a frozen encoder as it was trained.

The old form `encoder='pretrained_backbone'` and the new form `encoder='resnet18', freeze_encoder=True` give the same numbers to every digit in three cases: images of 3 channels at 32x32 pixels, and images of 3 and of 1 channel at 16x16 pixels. The last case goes through the channel adapter. No other call changes, because both switches are off by default.

### Fixed: the clip of SMILE can be switched off

Before N-05, `Estimator(name='smile', params={'clip': None})` switched the clip of SMILE off. Since N-05 `None` means that an option is not set, so the default 5.0 applied, and no value switched the clip off. `nmi.Estimator('smile', clip='none')` now switches it off, because an off state is the word `'none'` (the rules of the values in `plan/part2/names.md`). The check of the settings refuses any other word for `clip`.

### Changed: every warning names its threshold with its place (N-08)

A warning that compares a threshold names the setting where a call sets it, with its value. A setting of a group or a step is written with its class, as in `Evaluation(warn_ceiling_fraction_above=0.85)`. A setting of a record of a signal is written with the record, as in `nmi.Continuous(warn_bridged_fraction_above=0.3)`. An argument of a function is written with the function, as in `dimensionality(warn_restart_spread_above=0.1)`. The warning about many networks names the function of the call. An option of an estimator is written with the estimator, as in `nmi.Estimator('ksg', warn_tied_fraction_above=0.5)`. Ten warnings, a line of the data check and a line of the debug log changed. The warning about the leverage of a fit now says in words what it measures. Two warnings no longer start with the name of an internal class (`ContinuousWindowDataset`, `CategoricalWindowDataset`). A test walks over the 26 thresholds of the registers and finds the named form of each in a message of the package.

### Changed: the functions, the classes and the modules have the names of `names.md` (N-07)

`offset_quantity` is `custom_quantity`. `CombinationWarning` is `DifferenceWarning`, the warning about the terms of a difference. The module of the transforms is `nmi.transforms` (`neural_mi/transforms.py`). Its `__all__` lists its six classes: `Transform`, `Standardize`, `ZCA`, `PCA`, `Copula` and `ARWhitening`. The class `ZScore` is `Standardize`, the transform that `channel_transform='std'` selects. The group `nmi.Preprocessing` and the argument `preprocessing=` keep their names. Three classes of `nmi.models` end in `Encoder`: `BaseEncoder`, `LRUEncoder` and `BranchedEncoder`. A user who writes an encoder of their own subclasses `BaseEncoder`.

### Changed: a result records its signals in the form of the call, and the data layer names them with its words (N-06, part 3)

`result.settings['signals']` records each signal of the call under the argument that took it, such as `x`, `given`, `source` or `target`. Its entry `'record'` names the class of its record, as in `'Spikes'`, and is `None` for a plain array. Every other key is an argument of that class with the value that the call read, defaults included. The window of the call is recorded once, as `settings['window_size']`. The keys under which the engine hands the resolved streams to the tasks (`processor_type_x`, `processor_params_x`, `x_time` and their forms for Y and W) and `channel_names_x` are no longer part of a result. The messages of the data layer name a signal with the word of the call, as in "The signal `target` has constant channel(s) [1]". Before, they named the internal stream, as in "stream 'y'". A worker of a pool names the signals the same way. `reference/USING.md` describes the record of the signals and says what `_raw` means in a key.

### Changed: the keys of the correction, of the terms, of the pairs, of the coding precision and of the dimensionality have the names of `names.md` (N-06, part 2)

The fit of the correction reports `estimate_error`, `estimate_prediction_error`, `leverage` and `max_residual`. Its flags start with `is_` or `has_`: `is_linear`, `has_enough_fit_points`, `has_large_residual` and `has_high_leverage`. Its counts start with `n_`: `n_reliable_repeats`, `n_chunks_used`, `n_tasks`, `n_zero_chunks` and `n_unresolved_chunks`. `chunk_method` reports how the rows were cut. The table of trainings names the number of chunks of a rung `n_chunks`, its chunk `chunk_id` and its term `term`. The terms of transfer entropy name the two signals with the words of the call: `mi_both_pasts_target_future`, `mi_target_past_target_future`, `mi_both_pasts_source_future` and `mi_source_past_source_future`. The reverse direction is `estimate_reverse`, with `estimate_reverse_raw`, `estimate_reverse_error` and `error_amplification_reverse`. The amplification of the error of a difference is `error_amplification`. A pair of channels is `channel_x` and `channel_y`. The matrix of a pairwise call is `estimate_matrix`. The coding precision reports `corruption_level`, `threshold_fraction`, `threshold_mi`, `coding_precision_by_threshold` and `corrupted_signal`. The dimensionality reports `channel_split_id`, `best_restart_mi`, `mi_running_max`, `plateau_mi`, `has_stopped_early`, `plateau_fraction`, `embedding_spectrum_history` and `embeddings_at_reported_dim`. A saved network carries the labels `n_chunks`, `chunk_id` and `term`. The snapshot holds the new keys and the same numbers.

### Changed: the result, its value and the columns of its tables have the names of `names.md` (N-06, part 1)

The value of the quantity is `result.estimate`. The table with one row per repeat is `result.repeats`. The configuration that the call ran with is `result.settings`. The value of a repeat is the column `estimate`. The value of a configuration is `estimate_mean` and `estimate_std`. A repeat is `repeat` in every key. Its index is `repeat_id`, also as a key of a sweep grid and as the argument of `Results.animate`. The counts of a configuration are `n_repeats`, `n_zero_repeats` and `n_failed_repeats`. The diagnostics of a network have the names of the table of `names.md`:

- `estimate_raw`, `estimate_raw_mean` and `train_mi_raw` hold a value before its floor at zero.
- `is_all_negative` is the flag of a curve without a positive value.
- `test_eval_rows`, `train_eval_rows`, `n_test_eval_blocks` and `n_train_eval_blocks` are the rows that an evaluation scores and their blocks.
- `test_mi_ceiling`, `train_mi_ceiling`, `test_ceiling_fraction`, `train_ceiling_fraction` and `saturated_epoch_fraction` are the ceilings and how close the values come to them.
- `participation_ratio_eig`, `participation_ratio_singular` and `embedding_spectrum` describe the embeddings, also in each epoch of the spectral history.
- `retained_window_fraction`, `band_train_mi_low` and `band_train_mi_high` are the windows that a task kept and the training values at the two ends of the band.

The snapshot of the characterisation cases holds the new keys and the same numbers.

### Changed: the options of an estimator are keywords (N-05)

`nmi.Estimator` takes the name of the estimator first and the options of that estimator as keywords, as in `nmi.Estimator('ksg', n_neighbors=8)` and `nmi.Estimator('smile', clip=2.0)`. The setting `params` goes. An option that the named estimator does not have stops the call with the message of the rule on names: "The estimator 'smile' has no option `n_neighbors`. It is an option of the estimator 'ksg', as in estimator=nmi.Estimator('ksg', n_neighbors=...)." Each option is a key of the schema with its default. The estimator functions read their defaults from there. The schema checks the type and the minimum of each option before any work. `exclusion_window` takes a number of rows or the word `'auto'`. In a sweep grid the name of the estimator is the key `estimator`. Each option is a key of its own, as in `sweep_grid={'n_neighbors': [3, 8]}`. A grid over an option stops the call when an estimator of the call does not have the option. The second names `estimator_name` and `estimator_params` are gone, in a grid, in the settings of a call and in `result.params['base_params']`. No number changed.

### Changed: the held-out shortfall has one definition (N-04)

Two settings warn when a held-out value falls short of a training value. `Evaluation(warn_held_out_shortfall_above=...)` checks the network at the chosen epoch. `warn_reference_held_out_shortfall_above` of `dimensionality()` checks the reference networks. The first warned when the held-out value was below the share of the estimate. The second warned when the held-out value fell short of the training MI by more than the share. Both now warn in the second way. One function, `held_out_falls_short` in `training/epochs.py`, makes the comparison for both. The default 0.5 of the first setting gives the same verdict as before. A share v of the old direction is now written 1 - v. The warning reads "At the chosen epoch, the held-out MI of the network (...) falls short of the estimate (...) by more than Evaluation(warn_held_out_shortfall_above=0.5) of it."

### Changed: the values of five settings follow the rules of the values (N-03)

A value is in lower case with underscores. `None` means that a setting is not set, and one operation has one word. Five settings change their values. `Output(embedding_whitening_method='none')` switches the whitening of the embeddings off. `None` means that the setting is not set, so the default `'std'` applies. In a sweep grid `None` switched the whitening off. There it now means the default as well. The channel transform that centres a channel and divides it by its standard deviation is `'std'` in place of `'zscore'`, the word that the whitening uses for the same transform. `Model(use_input_scaling=...)` is a switch, `True` by default, in place of `'auto'` and `'none'`. `Rigorous(chunk_method=...)` takes `'blocked'` or `'random'` in place of `True` and `False`. It refuses another value. `runs['chunking_mode']` reports the same two words in place of `'contiguous'` and `'permuted'`. The value `'col_interleaved'` of `channel_split_method` is `'column_interleaved'`. The four values of `curve_diagnosis` have an underscore in place of the space: `'flat_top'`, `'not_resolved'`, `'too_fast'` and `'still_rising'`. A call that writes the new value of an old one gives the same numbers.

### Changed: the k-d trees of KSG run on the threads of the process

KSG searches the neighbours of a row with k-d trees up to 20 joint dimensions and compares every pair of rows above that. The trees ran on one thread, while the search over all pairs runs on the threads of torch. The trees now run on `torch.get_num_threads()` threads as well. This is the share of the cores that the library gives each process, so the workers of a parallel call do not compete for the cores. On 5000 rows the trees take 4 to 5 times less time on the 6 threads of the test machine. The limit of 20 dimensions stays, because the search over all pairs was as fast as the trees or faster above it in every case measured, also on 12 threads and up to 1000 dimensions (`plan/part2/established/ksg_tree_threads.py`). The estimates do not change.

### Added: a test of the names of the settings (N-02, part 5)

`tests/test_setting_names.py` carries the grammar of the names of the settings into the test suite. A name has up to four parts in one order: a role, the thing, a unit and a side. Each of eleven rules lists the settings that it covers, such as the counts for the rule that a count starts with `n_`. The test checks both directions. Each setting that a rule covers shows the mark of the rule. Each setting whose name shows the mark is in the list of the rule. Every setting has a role, a unit or the name of a plain thing. The test reads the settings from the registers of `neural_mi.places`. A setting that a later change adds therefore has to follow the rules and to appear in the list of each rule that covers it.

### Changed: six more settings of `Model` and the switch of transfer entropy have their names (N-02, part 4b)

Six settings of `Model` whose names of today are also other words of the code have the names of `names.md`. `embedding_model` and `embedding_model_y` are `encoder` and `encoder_y`. `critic_type` is `critic`. `bias`, `bidirectional` and `pretrained` are `use_bias`, `use_bidirectional` and `use_pretrained_weights`. The encoder classes take the settings under these names. A custom encoder receives `use_bias` when its `__init__` accepts it. The layers of torch keep their own keywords `bias` and `bidirectional`. The argument `bidirectional` of `transfer_entropy` and of `conditional_transfer_entropy` is `both_directions`, also as the key of the engine and in `result.params`. The two switches of the same name shared one entry of the schema, so the default of the switch of transfer entropy was the default of the recurrent encoder. The switch now has its own default in the parameters of its quantity. Internal functions keep the names of their parameters, as `build_decoder` keeps `embedding_model`. No default and no meaning changed.

### Changed: 14 settings of `Model` have their names (N-02, part 4a)

14 settings of `Model` whose names of today name nothing else have the names of `names.md`: `max_rows_at_once`, `mi_weight`, `n_heads`, `use_input_scaling`, `use_shared_encoder`, `use_linear_path`, `use_zero_start`, `pooling_method`, `warn_first_layer_parameters_above`, `custom_encoder`, `custom_encoder_y` and the three `reconstruction_weight` settings. The layers of torch keep their own keyword `nhead`, and the formulas of `reference/THEORY.md` keep the symbol $\beta$ for `mi_weight`. No default and no meaning changed.

### Changed: settings whose names of today are other words of the code have their names (N-02, part 3b)

Seven settings whose names of today are also other words of the code were renamed where they name the setting, and nowhere else. `Preprocessing(channel=..., time=...)` is `Preprocessing(channel_transform=..., time_transform=...)`. The domains `'channel'` and `'time'` of a transform keep their names. The options `k` and `exclude` of `ksg` are `n_neighbors` and `exclusion_window`, as arguments of `ksg_mi` and `ksg_cmi` and as keys of `Estimator(params=...)`. The setting `encoding` of `nmi.Categorical` is `encoding_method`, and `n_seconds` of `nmi.Spikes` is `duration`. The setting `whitening` of `Output` is `embedding_whitening_method`, also as the key that the spectral history records. The messages name the settings as a call writes them, as in "KSG needs n_neighbors=4 neighbours for each row". No default and no meaning changed.

### Changed: `Split` and the units have one name each (N-02, part 3a)

The field `mode` of `Split` is `split_method`, and `gap_fraction` is `split_gap_fraction`. A sweep grid, the settings of a call and every message knew the two as `split_mode` and `split_gap_fraction`. They now have the name of the field everywhere, as item 2 of N-02 asks. The field `units` of `Output` was `output_units` in the same places and is now `units`, in `result.params` as well. A grid key `mode` gets the message of the rule on names. Eight functions of the training and of the plots took `units='bits'`, which repeated the default of the setting. They now take `default_of('units')`. The warning about the settings of `Split` that custom indices replace lists the names of the settings, as the warnings of the other groups do. No default and no meaning changed.

### Changed: the settings of the correction, the output, the preprocessing and the records have their names (N-02, part 2)

27 settings whose names of today are no other word of the code have the names of `names.md`. The seven settings of `Rigorous` are `n_chunks`, `max_fit_curvature_t`, `min_fit_points`, `warn_residual_above`, `warn_leverage_above`, `max_failed_fraction` and `chunk_method`. `Output` has `track_embedding_spectrum` and `rotate_each_epoch`. The eight thresholds of the check of `Preprocessing` begin with `warn_` or `check_`, as in `warn_scale_factor_above` and `check_rows_at_once`. The records have `warn_period_deviation_above`, `gap_factor`, `warn_bridged_fraction_above`, `convert_counts_to_rates`, `padding_value`, `drop_bursty_neurons`, `burst_factor` and `warn_encoding_width_above`. The argument `half_width` of `mi_rate` is `half_window_x`, and the option `max_tied_share` of `ksg` is `warn_tied_fraction_above`. Each name changed everywhere at once, as in part 1. `chunk_method` keeps the values of `temporal_chunking` until N-03. No default and no meaning changed.

### Changed: the settings of `Training` and `Evaluation` have their names (N-02, part 1)

The 31 settings of `Training` and `Evaluation` whose names changed have the names of `names.md`. `n_epochs` is `max_epochs`, `max_eval_samples` is `max_eval_rows`, `shift_windows` is `use_random_window_offset` and `gap_share` is `warn_held_out_shortfall_above`, as `plan/part2/names_readings.jsonl` lists for the others. Each name changed everywhere at once: the field of its group, its key in the schemas, the key of a sweep grid, the word in every message and page, and the calls of the tests and the tutorials. No setting changed its default or its meaning. The entries of this changelog keep the old names.

### Changed: `nmi.Training` becomes two groups, and three settings move

`Training` held 45 settings of three kinds. It now holds the 18 that say how the network is optimised. The new group `nmi.Evaluation` holds the 24 that say how the estimate is read from a training run and checked. These are the rows that an evaluation scores (`max_eval_samples`, `train_subset_size`, `test_subset_size`), the reading of the held-out curve (`median_window` to `gap_share`) and three thresholds of warnings (`amplification_threshold`, `small_sample`, `warn_retained_window_fraction_below`). `eval_train` and `save_best_model_path` move to `Output`. `min_reliable_samples` moves to `Rigorous`. The ladder reads it from the settings of the correction. Every function takes `evaluation=nmi.Evaluation(...)` beside `training`. A setting written in the wrong group stops the call with the message of the rule on names, as in "nmi.Training() has no setting `ceiling_fraction`. It is a setting of nmi.Evaluation(), as in evaluation=nmi.Evaluation(ceiling_fraction=...)." The settings keep their names until N-02. The messages, the pages and the tests that named a moved setting as a setting of `Training` name its new group. `reference/PARAMETERS.md` has a table for `Evaluation`. It no longer says that a bare name such as `estimator='smile'` is accepted, because a call refuses a bare name. A script rewrote 26 calls of the tests. Five cells of tutorials 02 and 05 were edited and not run (rule 7).

### Changed: the pages name no part of the API that phase A removed

`reference/USING.md` named `run()`, `mode='dimensionality'`, `prediction_horizon` and `Output(channel_names_x=...)`. `reference/PARAMETERS.md` named `mode='dimensionality'` and `mode='lag'`. `reference/INTERNALS.md` named `mode='lag'` and `Lag(equalize_n=True)`. Each place now names the function, the argument or the setting of the finished library. A search of the pages for the removed names found them, because `tests/test_docs_drift.py` compares the names of tables and lists and reads no sentence. The paragraph of USING on the held-out data is now one line.

### Fixed: dimensionality() of one record

`nmi.dimensionality(nmi.Spikes(spikes, bin_size=0.05), window_size=0.3)` failed with `AttributeError: 'list' object has no attribute 'shape'`. `nmi.dimensionality(nmi.Continuous(pos, timestamps=t), window_size=0.3)` failed with a mismatch of shapes. The review of phase A found both. Both failed in the same way in the form of the end of phase T. Y without data, the second half of the channels of X, now reads with the clock of X as well as with its processor and its settings. The halves of a list of spike trains are lists of spike trains. The lagged split gives both halves the times of the first half. It refuses spike times with the reason, because they have no samples to pair.

### Fixed: a record is checked where a call reads it

The review of phase A ran 36 forms of a call with records against the code of the end of phase T. Every form gave the same rows and estimates. The review also found records that a call could not read and that gave a wrong message or a raw error. A call now checks each record where it reads it (`data.plan.check_record`). A `bin_size` or a `sample_rate` that is not a positive number stops the call under its own name. Before, a function over time reported a bad `bin_size` as `window_size`, and a `sample_rate` of 0 divided by zero. The `timestamps` of a record must give one finite time for each sample and increase from each sample to the next. Timestamps of the wrong length passed in silence unless a spike signal was in the call. A column of shape (samples, 1) gives one time for each sample, as a vector does. A record without data, spike times that are no list of arrays and a list of arrays of different lengths in `nmi.Continuous` stop the call with the reason. Data of shape (samples,) are one channel, as `reference/PARAMETERS.md` says. Before, the data check refused them. Rows passed as given of shape (samples,) stop the call with the reason, where a task failed with an `IndexError`. The data check names the signals as the function names its arguments, in place of `x_data` and `y_data`.

A clock puts a signal in time. A signal without a clock counts its samples (`data.plan.check_clocks`). A function over time now refuses a signal without a clock beside a signal with one, because it puts every signal on one grid in time. Before, it stopped with "No row of the quantity is left" and named fixes that did not apply. `reference/USING.md` said that such a plain array is a continuous signal on the grid of the records. The code never read it so. A function that cuts windows warns about such a pair. `create_dataset` warned before only about spike times beside a signal without a clock. The warning now covers every signal with a clock. `mi` gives it as well.

A spike record whose `bin_size` is longer than the window warns that each window holds one bin as wide as the window. In a function over time the window is the shortest time step of the signals. A step without `window_size` stops the call with a message that names the step. The remedy of a partial drop names the `bin_size` of the spike signals, as the stop does. `RowPlan.build()` names the signals `x` and `y` that the dataset of a Trainer reads, where it failed with `KeyError: 'x'`. Seven of the findings predate phase A. Their old forms failed in the same way.

### Fixed: a lag moves the first channel of each pair of one recording against the second

`transfer_entropy(x, history_window=2, pairwise=True, lag=[0, 1])` on one recording gave the same values at every lag. A lag moves X against the other signals of a call. The pairs of one recording have no other signal, so nothing moved. The review of phase A found it for `mi`, `transfer_entropy` and `conditional_transfer_entropy`. Under a lag the call now gives itself a copy of X as Y. The lag moves X against the copy. Each pair reads its second channel from the copy. A pair of one recording at a lag now equals the call on its two channels at that lag, as a pair of two signals does (`tests/test_pairwise.py`). A lag makes the two orders of a pair differ. `mi` and `conditional_mi` therefore estimate each order of each pair of one recording under a lag and fill both halves of the matrix. A function with a direction keeps its pairs from the first channel to the second. The count of the pairs in the message about the cost of a call follows. `reference/USING.md` says how a lag moves the channels of a pair. The snapshot passes unchanged.

### Fixed: an estimator that trains nothing adds no network to the count of a call

A call counts the networks that it trains and warns above `warn_networks_above`. The count multiplied the configurations, repeats, pairs, terms, rungs and permutations whatever the estimator, so a call of `'ksg'` or `'gaussian'` with `n_repeats=120` warned "This call trains 120 networks". The count now keeps the configurations whose estimator trains a network. A grid over `estimator_name` with `'infonce'` and `'ksg'` counts the configuration of `'infonce'` alone. A call that trains no network logs "This call trains no network, because its estimator reads the rows directly". For a call of one estimate, the warning about `n_workers` names an estimate in place of a network when nothing trains. `reference/MESSAGES.md` and `reference/PARAMETERS.md` say that an estimator that trains nothing adds no network. The review of phase A found the count for `'gaussian'`. The same count for `'ksg'` predates phase A.

### Fixed: the ridge of the Gaussian estimator cancels between the blocks, and the estimator checks its options

The review of phase A found that the Gaussian estimator gave a wrong value when two channels were collinear. Each log-determinant added a ridge of `ridge_fraction` times the mean variance of its own block. The ridge of a direction without variance therefore differed between the blocks, so its logarithm did not cancel. A channel together with its copy gave 0.20 nats where the value is 0.35 nats. With Y scaled by 100 it gave -4.06 nats. Every log-determinant now reads a block of one matrix, the correlation matrix of all the channels with `ridge_fraction` on its diagonal. A channel with its copy, a channel with a constant one and Y scaled by 100 now give the value of the channel alone (`tests/test_gaussian_estimator.py`). The estimator refuses a value of `ridge_fraction` or of `warn_rows_per_dimension_below` that is not a finite number of at least 0, with the reason. A value of -1 gave an estimate of None before, without a message. Without a ridge, a singular covariance stops the call with the reason in place of an estimate of NaN. The snapshot case `gaussian_estimate` gives 1.98689341 bits where its record holds 1.98689336, within the tolerance of the check, so the record stays.

### Fixed: a quantity over time warns about drop_empty_windows only when a record sets it

A quantity defined by time offsets keeps every bin of a spike signal, so `drop_empty_windows=True` has no effect there. The warning read the resolved settings of the stream. It therefore also appeared for a record that left the setting at its default, as in `nmi.transfer_entropy(source=nmi.Spikes(spikes, bin_size=0.1), target=..., history_window=2)`. A script ran the same call in the form of the end of phase T. That call warned in the same way. The engine now reads the record of the call and warns only when the record sets the setting. The message names the record and the argument of the call, as in "drop_empty_windows=True in nmi.Spikes() of `target` has no effect here". The check moved from `data/offsets.py` to the engine, because only the engine sees the records. `reference/MESSAGES.md` has the new key. `reference/USING.md` said that `window_size` equal to `bin_size` gives these quantities one row per bin. It now says that these quantities read a spike signal one bin at a time, as they do since A-15. `tests/test_plan.py` checks that the default stays silent.

### Changed: the generators return one form

Every generator of a pair returns `x, y, exact`, where `exact` is the known answer in bits. `generate_correlated_gaussians` and `generate_nonlinear_from_latent` returned `(x, y)` before and now return the exact MI as their third value. With `return_latents=True`, `generate_nonlinear_from_latent` returns `x, y, exact, z_x, z_y`. The four generators with the option `use_torch` (`generate_correlated_gaussians`, `generate_nonlinear_from_latent`, `generate_xor_pair` and `generate_categorical_pair`) return numpy arrays by default, as the other four do. A call of `generate_xor_pair` with `seed=None` draws fresh randomness from `np.random.default_rng(None)`, as the other generators do. The branch that read the global state of numpy went. The docstring gives the default 0. `generate_categorical_pair` lost an assignment that did nothing. The return annotation of `generate_correlated_gaussians` names the three values. `generate_shared_latent_gaussian` keeps its form and returns the data with the oracle. `tests/test_generators.py` calls every generator and checks the form of what it returns. The README, `reference/USING.md`, tutorials 01, 02 and 05 and `docs/figures/sample_sweep_draw.py` unpack the third value.

### Added: the Gaussian estimator

`estimator=nmi.Estimator('gaussian')` gives the information of Gaussian variables that have the covariance of the rows, from the log-determinants of three or four covariance matrices (`neural_mi/estimators/gaussian.py`). It trains nothing, so it runs wherever `ksg` runs: with every quantity, with a list of lags, with `pairwise`, with a grid and with the rigorous correction. A row is one vector, so a window is flattened and the covariance holds the cross-covariance at every lag inside it. The conditional form reads the partial correlations. For transfer entropy it equals half the Granger causality statistic. A script checked this on the same rows and found 0.006284 nats for both (`plan/part2/established/gaussian_transfer_entropy_is_half_granger.py`). `ridge_fraction` (1e-6) adds a ridge of that share of the mean variance to each diagonal. Rows that are not more numerous than the dimensions of a row stop the call. Fewer rows than `warn_rows_per_dimension_below` (10.0) times the dimensions warn. Padded spike times warn as well. A grid over `estimator_name` runs it beside a trained estimator on the same rows, so it needs no option of its own. On the oracle of `tests/test_gaussian_estimator.py` the estimate spreads by 0.0046 bits over five seeds at 20000 samples and by 0.0007 bits at 200000, around the exact 0.0781 bits. The new snapshot case `gaussian_estimate` records its value. `reference/PARAMETERS.md`, `reference/USING.md` and `reference/MESSAGES.md` describe it.

### Changed: the public names of the package

`neural_mi.__all__` no longer lists the modules `results` and `validation`. `neural_mi.data` exports `build_offset_arrays` beside `create_dataset`, and `neural_mi.visualize` exports `plot_sweep_heatmap` and `plot_sweep_bar`, the two plots of `Results.plot` for a sweep. `docs/source/api_reference.rst` documents every public name by a directive of its own, with `Preprocessing`, the fourteen functions, the six exceptions and the modules `data`, `preprocessing`, `estimators` and `models`. `tests/test_docs_drift.py` compares the names of the page with `neural_mi.__all__`. `reference/USING.md` calls `neural_mi.data.build_offset_arrays`.

### Removed: the mode of a result

A result records no mode. `Results.mode` is gone, and so is `params['mode']`. `params['function']` names the public function that the call called. The representation and the summary of a result name that function and the symbol of the quantity, as in `Results(transfer_entropy(), symbol='TE(source→target)', ...)`. A result built without a call names its quantity. `save` and `to_json` name their files after the function, as in `neuralmi_transfer_entropy_20261208_120000.pkl`. `to_dict` has no key `mode`. `compare()` takes results that draw the same overlay. The view of a result chooses its figure and its summary, as it did. `build_results` and `merge_results` take no mode. The snapshot stores no mode, and every case gives its numbers unchanged.

### Added: `Results.keys()`, the quantity in the representation and the gap in `best`

`Results.keys()` lists the keys that `Results.get` reads, in the order in which `get` searches its tables: `dataframe`, `details`, the kept embeddings and `runs`. A key that several rows, configurations or repeats hold is left out, because `get` refuses it. The characterisation test checks on every case of the snapshot that `keys()` lists exactly the keys that `get` reads. The representation of a result names its quantity and its symbol. `best` works on a result of any analysis whose rows record a held-out MI. Its table has the column `train_minus_held_out`, the estimate minus the held-out MI. Its docstring says that the smallest value of that column and the smallest network are two reasonable ways to choose among the configurations that the held-out rows cannot tell apart, and that neither has a basis in theory. The runs record no number of parameters of a network, so the table has no column for it. The flag `ranks` of `Mode` and of the view of a result is gone.

### Changed: repeats are a setting of the run

Every function takes `n_repeats=1`. Each configuration runs that many times, as in `nmi.mi(x, y, n_repeats=3)`. The repeats get the seeds that a grid over `run_id` gave them, because the engine still runs them as the values of that key of its grid. `run_id` is no key of the grid of a function any more. `sweep_grid={'run_id': [0, 1]}` stops as a grid with any unknown key does: "sweep_grid of mi() takes no key `run_id`. No other part of the library has it." A measurement that refuses repeats names `n_repeats` in its refusal, as in "n_repeats is not available for dimensionality(), because its restarts are its repeats (n_restarts=...)". The column `run_id` of a result keeps its name until N-06. The snapshot case of three repeats calls `n_repeats=3` and gives its numbers unchanged. The tests, the pages and five cells of tutorials 02 to 05 write `n_repeats`. The cells are edited and not run.

### Changed: `history_window` and `future_window` name every window in time

The window of the past is `history_window` in every function over time, and the window of the future is `future_window`. `k` of `active_information_storage`, `predictive_information`, `cross_predictive_information`, `instantaneous_exchange` and `directed_information_rate` is gone. So are `h` of `mi_rate`, `future_k` of `active_information_storage` and `prediction_horizon` of `transfer_entropy` and `conditional_transfer_entropy`. `predictive_information` and `cross_predictive_information` take `future_window`. Without it the future window is as long as the past window, as before. A list for any window, `future_window` included, runs every value as a key of the grid. The name of the argument is the column of the result. `te_spec` and the specs of the quantities take the new names.

`mi_rate` already ran two lists in every combination of their values, so its docstring and `reference/USING.md` now say so. The docstrings of `instantaneous_exchange` and `directed_information_rate` named the deleted `instantaneous_mi` and now name `mi(x, y, window_size=1)`. `k` is now only an option of the estimator 'ksg', so a misplaced `k` names that option alone. The snapshot case of a list of windows of `active_information_storage` names its column `history_window`. Its values are unchanged. `reference/THEORY.md` keeps $k$ and $h$ in its formulas and says that `history_window` sets them. Three cells of tutorial 03 call the functions with the new names. The cells are edited and not run.

### Removed: `run` and `mode` from the public surface

The package no longer exports `run`. Each quantity and each measurement is a function of its own, and the fourteen functions call the engine, `neural_mi.engine.run`. The engine takes no `mode`. The procedure of a call follows from the function that was called and from `pairwise`. A call such as `nmi.mi(x, y, mode='lag')` stops as a call with any unknown argument does: "mi() takes no `mode`. It is a setting of nmi.Split(), as in split=nmi.Split(mode=...)." The engine no longer checks the form of the groups, because each function checks them under its own name.

Each function passes its name to the engine, so a message names the function that was called where it named `mode='estimate'`. A refusal of a custom split reads "It is not available for transfer_entropy(), because ...". The refusal of returned embeddings advises to call `mi()` on the pair. The data check logs its report for the function of the call. `Results.best` of another analysis says that the result comes from another analysis. `Results.plot()` says that it draws no figure for a result that it cannot draw. `compare()` names the analyses of results that differ. `reference/PARAMETERS.md` documents the arguments of `mi()` and of the other functions in place of those of `run()`. The API reference, the pages of the documentation site, `IDEAS.md`, a script of the figures and five cells of tutorials 01, 04 and 05 no longer name `run` or a mode. The cells are edited and not run. The tests call the functions. `tests/test_public_surface.py` checks that the package exports the fourteen functions and no `run`. No number of the snapshot changed.

### Removed: `Processing` and the rule that a stream reads with the settings of X

`nmi.Processing`, the argument `processing=` of `run()` and of every function and `defaults.stream_processing` are gone. Each signal has its own description: a record of its kind, or a plain array that the window of the call cuts. Two signals of one kind are each written out, as in `nmi.Continuous(x, sample_rate=1000)` and `nmi.Continuous(y, sample_rate=1000)`. Y without data, the second half of the pairs of the channels of X, still reads with the processor and the settings of X. In a function over time, a plain array beside a record is a continuous signal without a clock on the grid of the records. Without a record, a function over time reads its plain arrays as the series that they are. The fields `channel_names_x` and `channel_names_y` of `Output` are gone. `channel_names` of the records of X and of Y label the result.

The window of a call reaches every signal that it cuts, so the refusal of two windows in `one_grid` is gone. A function over time takes no window, so the refusal of overlapping rows in `one_step_series` is gone. The refusal of rows wider than one step stays for a categorical signal, with a message that says why. A record of spikes has no `timestamps`, so the warning about a time vector of a spike stream is gone. `offset_quantity` takes records under any name. Its refusal of other names than `'x'`, `'y'` and `'w'` with `processing=` is gone.

The settings of a stream are no place of the rule on names any more, because a record holds them. A message about a misplaced name therefore names the records and the functions, as in "nmi.Spikes() has no setting `window_size`. It is an argument of mi(), conditional_mi(), interaction_information(), dimensionality() and coding_precision()." The window is a key of the grid of the five functions that cut windows and of `run()`. `transfer_entropy(..., sweep_grid={'window_size': [1, 2]})` stops with the message of the rule on names. A key of the grid that no signal of the call has stops with "sweep_grid varies `bin_size`, a setting of nmi.Spikes(). No signal of this call has this setting." Every message that named `Processing`, a processor or the dict of its settings names the record of the signal and its argument. These are the messages about a grid key, an encoder that needs a time axis, the rows that a function over time leaves without a sample, a lag in samples, the settings of spikes that one form does not read, spikes at the start of a window, a signal that preprocessing leaves as it is, the scale of the rows of spikes, `shift_windows` without a window, rows built already beside a cut signal and the series of a quantity defined by time offsets. The message about the rows without a sample names `nmi.Spikes(data, bin_size=...)` for faster spike signals and `nmi.Continuous(..., interpolation_method='linear')` for the slower signal.

`reference/PARAMETERS.md` has one table for each record in place of the tables of `Processing` and of the three kinds of stream. Its first paragraph says that a dict in place of a config stops the call, as it does since A-06. `reference/USING.md` describes the signals, the units of time, one grid for every signal and the functions over time with records. `reference/MESSAGES.md`, `reference/INTERNALS.md`, `docs/source/api_reference.rst` and tutorials 04 and 05 follow. The cells of the tutorials are edited and not run. `tests/test_stream_inheritance.py` and the tests of the two refusals are gone. `tests/test_docs_drift.py` reads the table of each record and checks that a record has every setting of its kind but the window. The public surface is recorded again. No number of the snapshot changed.

### Changed: `create_dataset` takes the signals and the window of an estimate

`create_dataset(x, y=None, *, window_size=None, step_size=None, step_fraction=None, ...)` takes the signals and the window as an estimate takes them, as in `create_dataset(nmi.Spikes(spikes, bin_size=0.01), nmi.Continuous(pos, timestamps=pos_t), window_size=0.1)`. A mapping from a name to a signal in place of `x` builds any number of named signals. The arguments `x_time`, `y_time`, `processor_type_x`, `processor_params_x`, `processor_type_y` and `processor_params_y` are gone, together with the mapping of stream specs. Each signal has its own description, so the second signal no longer reads with the settings of the first. One record gives other rows in another call. For one list of spike times with `bin_size=0.01`, a window of 0.1 s gives 594 rows of 10 bins and a window of 0.5 s gives 119 rows of 50 bins. The plan wrote 595 rows for the first window, from its commit of 7 Dec. The form of today gives 594 at the commit before this change too.

The engine and `create_dataset` read a signal with one function (`data.plan.signal_entry`). The rows of a quantity over time are built by `data.create.prepared_rows`, the part of `create_dataset` after the reading of the signals. A message about dropped windows writes its remedy as an argument of the record of the signal, as in `nmi.Continuous(y, interpolation_method='linear', gap_multiple=2.5)`. The warning about a spike signal beside a signal without a clock names `timestamps` and `sample_rate` of the record. The tutorials and the pages call `create_dataset` in its new form.

### Removed: `instantaneous_mi` and `block_mi`

Plain MI is one function. `mi(x, y, window_size=1)` is the instantaneous MI. `mi(x, y, window_size=10)` is the block MI of two recordings. The two functions are gone, and so is the kind `instantaneous_mi` of `analysis/quantity.py`. A list of windows is a key of the grid before the keys of the call, as `block_mi` had it, and the call starts with the first value. A key `window_size` of the grid is the window of the call for every signal that it cuts, so `mi(x, y, sweep_grid={'window_size': [1, 2]})` gives the numbers of `mi(x, y, window_size=[1, 2])`. A custom split still addresses the rows of `mi(x, y, window_size=1)`, because a window of one sample gives one row for each sample that the call passed.

The snapshot case of the block MI gives its record unchanged. The case of the instantaneous MI gives its estimate unchanged. Its held-out MI differs in the fifth significant digit (0.0111397 against 0.0111403). Its runs now record the counts of their windows. Both cases were recorded again. The notes of the quantities over time that compute $I(X_0; Y_0)$ at an empty history and the two messages that named the functions now name `mi(x, y, window_size=1)` and `mi()` with a window.

### Added: the records of a signal and the window of a call

A signal of a call can be a record of its kind: `nmi.Continuous`, `nmi.Spikes` or `nmi.Categorical`. A record takes the data as its first argument and the settings of its kind as keywords, as in `nmi.Spikes(spike_times, bin_size=0.01)`. It computes and checks nothing when it is built. The call that receives it reads it and stops on a wrong value. `bin_size` joins the settings of a stream that must be positive numbers, so `nmi.Spikes(spike_times, bin_size=-1)` stops the call. A setting of a record is an attribute, as in `spikes.bin_size`. A record prints its kind, the size of its data and the settings that are set. The settings keep their names of today until N-02. `timestamps` and `channel_names` are new and name the clock and the channel names of the signal. The three classes are places of the rule on a misplaced name, so `nmi.mi(x, y, bin_size=0.01)` says "It is a setting of nmi.Spikes(), as in nmi.Spikes(data, bin_size=...)."

`window_size`, `step_size` and `step_fraction` are arguments of `mi`, `conditional_mi`, `interaction_information`, `dimensionality`, `coding_precision` and `run()`. The window cuts the rows of every record and of every plain array of one or two dimensions. Such an array is a continuous signal without a clock. At one seed `mi(x, y, window_size=1)` gives the estimate of `instantaneous_mi(x, y)`. `mi(x, y, window_size=10)` gives the estimate of `block_mi(x, y, window_size=10)` (`tests/test_signals.py`).

A function over time takes no window. It reads each record at its time step: the bin of a spike signal, and one sample of a continuous signal (`1/sample_rate`, the median period of its `timestamps`, or one sample without a clock). When the signals give different steps, the grid has the shortest one. A spike record without `bin_size` and a categorical record stop a function over time. A record without `window_size` in a function that cuts windows stops with a message that names `window_size`. A window with no signal to cut stops. A plain list of arrays with different lengths stops with the message "`x` is a list of 5 arrays with different lengths, so it has no rows. If each array contains the spike times of one neuron, pass nmi.Spikes(x, bin_size=...)."

Records give the numbers of `processing=` in every comparison of the new tests. `processing=` stays until the tests, the tutorials and the pages use the records. The quantity of conditional MI names its third signal `given`, the word of `conditional_mi()`, so a message names that signal as the call does.

### Added: dimensionality() names the next smaller value that was fitted

A grid on a log scale skips values below the reading of `dimensionality()`. With a participation ratio of 15 the grid is 1, 2, 3, 5, 7, 10, 14, 21, 30, so data that need 11 dimensions give a reading of 14. The last line of the log and the summary of the result then name the next smaller value that was fitted, as in "The next smaller embedding_dim that was fitted is 10." The owner chose this remedy on 4 Dec 2026 (`names.md`, "The function `nmi.dimensionality`"). `results.next_smaller_fitted` finds the value from the reading and from the values that the call fitted, so the result needs no new key. The four tests of `TestTheNextSmallerValue` in `tests/test_dimensionality.py` cover it.

### Changed: `dimensionality` and `coding_precision` are functions of their own

`mode='dimensionality'` and `mode='precision'` measured something other than an MI value, a number of dimensions and a scale. They took their settings in the classes `Dimensionality` and `Precision`. The two modes and the two classes are gone. `nmi.dimensionality(x, y=None, ...)` and `nmi.coding_precision(x, y, corruption_levels=...)` take the settings as arguments. They take every shared argument of the functions but `rigorous` and `permutation`, because their analyses refuse both. A call that passes one of the two stops with the message of the rule on a misplaced name, as in "dimensionality() takes no `rigorous`. It is an argument of every other function but coding_precision()." `run()` refuses both modes as unknown modes. The record of each procedure names its function (`Mode.function`). A message names an analysis the way a call asks for it (`modes.named`), as in `dimensionality()` or `pairwise=True`. `run()` takes the procedure of a function and its settings through two private arguments, `_procedure` and `_settings`. The arguments of the two functions are no keys of a grid, so a grid over one of them stops with the message of the rule.

Eleven settings have the names of `names.md`. `saturation_ratio` is `plateau_fraction`, `split_method` is `channel_split_method`, `n_splits` is `n_channel_splits`, `lag` is `temporal_lag`, `channel_indices_x` is `first_side_channels`, `restart_spread` is `warn_restart_spread_above` and `held_out_gap` is `warn_reference_held_out_shortfall_above`. Of the settings of the precision, `tau_grid` is `corruption_levels`, `corrupt_target` is `corrupted_signal`, `n_noise_samples` is `n_noise_draws` and `threshold_ratio` is `threshold_fraction`. The value `'temporal'` of the split is `'lagged'`. The value `'index'` is gone, because a list in `first_side_channels` selects that split. A call that gives `first_side_channels` together with another `channel_split_method` stops. `embedding_dims` and `reference_dim` default to `'auto'`. `None` acts as `'auto'`.

`ceiling_mi_fraction` is gone. The warning about the ceiling of the reference fit reads `Training(ceiling_fraction=...)`. Its default is 0.85, as the default of the removed setting was. The six numbers that shape the default grid are constants of `analysis/dimensionality.py`: `GRID_REACH` (2.0), `GRID_SMALL` (10), `GRID_MEDIUM` (20), `GRID_POINTS` (10), `REFERENCE_FILL` (0.75) and `REFIT_REACH` (4.0). The check that refused a refit reach and a reference fill whose product did not exceed the grid reach is gone, because the constants pass it. PARAMETERS.md, MESSAGES.md and THEORY.md describe the rule with the numbers written out.

The key `precision_tau` of a result of `coding_precision()` is `coding_precision`. The other keys of the two results keep their names until N-06. A test checks that the defaults of the arguments of the two functions are the defaults of the declarations of their procedures. PARAMETERS.md documents the arguments of the two functions in place of the two classes. The drift test reads them. The snapshot case of `dimensionality()` gives its record unchanged. The two cases of `coding_precision()` give every value of their records under the renamed key and were recorded again.

A custom split of the rows (`Split(train_indices=..., test_indices=...)`) is refused with `channel_split_method='lagged'`, because that split moves one half of the data in time. Before, the refusal followed the lag setting under every split, also under a split that moves nothing. Three messages name no analysis any more: the warning that `shift_windows=True` has no effect without a processor and the two messages of the trials of a permutation test. The modules of estimation then import nothing of `analysis/modes.py`, as the layers of the package require.

### Changed: `pairwise` is an argument of the functions that allow it

`mode='pairwise'` estimated a quantity for pairs of channels. The class `Pairwise` listed the pairs. The mode and the class are gone. `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy` take `pairwise=False`, and so does `run()`. `True` estimates the quantity for every pair of channels. A list of pairs, as in `pairwise=[(0, 1), (2, 5)]`, estimates the listed pairs. With `pairwise` the second signal may be left out. The pairs are then pairs of the channels of the one recording. A call without a second signal and without `pairwise` stops with the message "mi() needs a second signal `y`. With one signal, pairwise=True estimates every pair of its channels." `run(mode='pairwise')` stops as a call with an unknown mode. The record of the procedure of the pairs names the argument that asks for it (`Mode.argument`). The engine and the test of the table in USING.md read that field in place of the name of the mode. The four cases of the snapshot with pairs give the numbers of their records.

`transfer_entropy` and `conditional_transfer_entropy` take one recording alone by position, as in `transfer_entropy(x, history_window=5, pairwise=True)`. Their signatures start with `x=None`. `source` and `target` default to `None`. A call that gives the recording together with `source` or `target` stops. The rows of each pair are built by offset from the two channels of the pair (`pairwise._offset_pairs`). The transfer of a pair therefore reads the past of its own two channels, together with the whole of W under `given`. `pairwise=True` estimates the transfer from channel i to channel j for every pair with i < j. The other half of the matrix stays 0. `bidirectional=True` also estimates the other order of each pair, fills the matrix and gives the directionality index of each pair. A list of pairs is estimated as it is written, so `pairwise=[(3, 0)]` is the transfer from channel 3 to channel 0. It gives the number of the call with channel 3 as `source`, channel 0 as `target` and the same seed. The two channels of a pair of transfer entropy are the columns `channel_source` and `channel_target`. The pairs of `mi` and of `conditional_mi` keep `ch_x` and `ch_y`. A list of lags together with pairs gives each lag a configuration and a matrix of its own.

`Results.animate()` took `lag=` to pick a network. A lag is now a configuration of the result, so `config_id` picks it. The argument is gone. A key that picks no network of a result is refused with a message that names the keys of the result and no mode.

The pages describe the argument. The API page of the site lists none of the classes that A-02 and A-03 removed (`Lag`, `Transfer`, `Conditional`, `Interaction` and `Pairwise`). It also no longer says that a dict works in place of a config. The settings page lost two mentions of the lag mode that the change of `lag` had left. The docstrings of the generators that named `mode='lag'` now name an estimate over a list of lags.

### Changed: `lag` is an argument of the functions that allow it, and every function takes `equalize_rows`

`mode='lag'` needed a second argument, `lag=nmi.Lag(lag_range=...)`. The mode and the class `Lag` are gone. `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy` take `lag=0`, and so does `run()`. A number estimates the quantity at that lag. A list estimates it at every lag of the list. A list of lags is a key of the grid, so `lag=range(-10, 11)` and `sweep_grid={'lag': range(-10, 11)}` give the same result. A call that gives both stops. Each lag is a configuration of the result, where the lag was an axis within one configuration. The five cases of the snapshot with a lag give every value of their old records, lag by lag. Their tables now hold one configuration for each lag, and `n_windows_built` moved from `dataframe` to `runs`.

`equalize_rows=False` is an argument of every function and of `run()`, where it was `Lag(equalize_n=...)`. With `True` every point of a grid that changes the number of rows keeps as many rows as the point with the fewest rows has: its first ones. It applies to a list of lags, as before, and to a grid over a window, such as `sweep_grid={'window_size': [2, 8]}`. The engine counts the rows of each point on its plan before any training.

A list of lags shifts the streams before the data are prepared. The call checks the data that it was given before the shift, because a shifted spike stream may hold times before 0. The warning about more than 20 trainings in sequence on an accelerator counts the trainings of every batch of a call, so a list of 22 lags still warns.

### Removed: the modes and configs of conditional MI, interaction information and transfer entropy

`mode='conditional'`, `mode='interaction'` and `mode='transfer'` named what is measured, while the other modes name what is done with the estimator. They are gone, together with the configs `Conditional`, `Interaction` and `Transfer` and the arguments `conditional=`, `interaction=` and `transfer=` of `run()`. The functions `conditional_mi`, `interaction_information`, `transfer_entropy` and `conditional_transfer_entropy` estimate these quantities. Each runs the analysis `estimate`, so its result has `mode='estimate'` and records the name of its function in `params['quantity']`. The figure and the summary of an estimate of several terms come from its quantity (`QuantityKind.figure` and `QuantityKind.summary`). Conditional MI and interaction information show their terms. Transfer entropy shows its two directions. The count of the networks of a call reads the terms that each estimate trains. A refusal of a request names the analysis, `mode='estimate'`.

Every call of `run()` in the tests, the tutorials and the pages that had no mode, `mode='estimate'` or one of the three modes now calls the function of its quantity. The calls that pass the mode as a variable stay as they are. The 16 cases of the snapshot that ran one of the three modes give the same numbers through the functions and record `mode='estimate'`.

The lines that print a direction write it with the words of the call: `TE(source→target)`, `TE(target→source)` and "source → target dominates". A message about a stream names the signal as the call names it, such as `source`. `given=None` stops a conditional function with a message that names the function of the same quantity without it. A function takes the windows of its quantity as arguments, so the engine no longer reads a missing window from `sweep_grid`. `reference/MESSAGES.md` has a section on the rule for a name that a place does not have.

### Changed: one form for the signals of each quantity and one answer for a name in the wrong place

`mi(x, y)` and `conditional_mi(x, y, given=w)` join the named functions. Plain MI was `run(x, y)`. Conditional MI had a mode but no function. The signals of a function are the positional arguments `x`, `y` and `w`, where they were `x_data`, `y_data` and `w_data`. Every other argument is a keyword. The value of four quantities changes when their two signals change places. `transfer_entropy`, `conditional_transfer_entropy`, `directed_information_rate` and `cross_predictive_information` therefore take the required keywords `source` and `target`. A call that passes the two signals by position stops with a message that shows the keywords. `given` is the third signal of `conditional_mi` and of `conditional_transfer_entropy`. The engine reads the source as X and the target as Y. The signature of every function lists the arguments that the functions share, so `help()` and an editor show them. These arguments are written once (`quantities.SHARED`). One check reads every call before the engine sees it.

A name in a place that does not have it gets one answer in five kinds of place: an argument of a function, a setting of a group or of a step, a setting of a stream, an option of an estimator and a key of a sweep grid. `neural_mi/places.py` writes the message. It says where the library has the name, with the form to write, as in "nmi.Model() has no setting `batch_size`. It is a setting of nmi.Training(), as in training=nmi.Training(batch_size=...)." A name that no place has gets the closest name of the library, or the sentence that no part of the library has it. Every group and step has one constructor around the one of its dataclass, and that constructor gives this message. An unknown setting of a stream, option of an estimator or key of a grid stopped the call with a `ValueError` of its own. It now stops the call with the `TypeError` of the rule.

A call takes a group as an object of its class, as it takes a step. A string or a dict in place of a group stops the call with the object to write, as in `estimator=nmi.Estimator('smile')`. `as_config` turned a dict into a group and is gone. The calls of the tests that wrote a group as a string or a dict now write the object. `tests/test_call_forms.py` runs the calls of `plan/part2/call_forms.py` that the package makes possible and checks the message of each wrong call. It also repeats the test of the one rule on the tables of the package. No number of the snapshot changed.

### Changed: an estimate takes a `sweep_grid` in place of `mode='sweep'`

`mode='estimate'` refused a `sweep_grid`, but `mode='sweep'` required one. Every other mode took a grid without changing its name. The named functions chose between the two modes by whether a grid was present. `active_information_storage(x, k=5)` therefore reported the mode `'estimate'` while `k=[5]` reported `'sweep'` for the same number. `mode='estimate'` now takes a grid. The mode `'sweep'` is gone. The named functions run `mode='estimate'` with a grid or without one. `nmi.run(x, y, sweep_grid={'run_id': range(3)})` runs with the default mode. For one configuration, `result.plot()` draws the training curve of each repeat. For several configurations, it draws the MI against the swept keys. `result.summary()` then names the best configurations. `result.best` ranks the configurations of an estimate. `compare()` overlays the training curve of an estimate of one configuration, or its extrapolation with `rigorous=True`. For several configurations it overlays the MI over the swept key. `reference/USING.md` states the three kinds of key that a grid accepts: a setting of the network or of the training, a setting that changes the rows, and a parameter of the quantity. The four cases of the snapshot that ran `mode='sweep'` record `mode='estimate'`. No number changed.

### Changed: `permutation` is one argument

The permutation test was set by five flat arguments of `run()`: `permutation_test`, `n_permutations`, `permutation_shuffle`, `permutation_min_shift` and `min_permutations`. Every other group of settings is a config, and the settings were checked in two places. `run()` and every named function now take one argument, `permutation`. It is `True` for the defaults of the test or `Permutation(...)` to set them. A dict, `None` or any other value stops the call with a `TypeError` that shows the object to write. The group `Permutation` has the fields `n_permutations`, `shuffle_method`, `min_shift_fraction` and `warn_permutations_below`, with the names of `plan/part2/names.md`. One schema, `PERMUTATION_SETTINGS` in `defaults.py`, holds their defaults, and `check_permutation_settings` checks them in one place. The owner chose the defaults on 4 Dec 2026. A test runs 25 permutations by default, where it ran 10, so the p-value of a call with the default changes. The call warns below 20 permutations, where it warned below 100. With 20 permutations the smallest p-value that the test can report, 1/21, lies below 0.05. The cases of the snapshot set their number of permutations, so no number of the snapshot changed.

### Changed: the precision sweep scores every tau on the rows behind the reported estimate

`mode='precision'` evaluates its baseline network again on corrupted copies of its training rows. When the training rows outnumbered `max_eval_samples`, each tau was scored on a random subset of its own. The subset moved the value even where the corruption changed nothing. With 1800 training rows and `max_eval_samples=200`, five such levels gave values from 1.062 to 1.206 bits around a baseline of 1.090 bits (`plan/part2/established/precision_subsets.py`). Every tau now scores the training rows behind the reported estimate (`train_subset_size`), in the blocks of the baseline, so the value at tau = 0 is the reported estimate. The owner chose these rows on 8 Dec 2026. `Training(train_subset_size='full')` scores every training row. `Trainer.evaluate` lost its random subset and always scores every row in blocks of at most `max_rows`. The column `eval_size` of the frame that `run_precision_analysis` returns gives the number of rows that the sweep scores, where it gave `max_eval_samples`. A call whose training rows do not outnumber `max_eval_samples` scores the same rows as before.

### Added: a count of the repeats without a value of the reverse direction

Transfer entropy with `bidirectional=True` reports the reverse direction in `te_yx`. A repeat whose reverse network failed to train, or whose reverse term failed, has no value of `te_yx`, and `te_yx_mean` then rests on fewer repeats. `n_failed` counts only the repeats without a value from X to Y. The new column `n_failed_repeats_reverse` of `dataframe` counts the repeats without a value of `te_yx`, for a plain estimate and for the ladder of the correction. The owner decided on 8 Dec 2026 to add the count. Its name follows the grammar of the keys in `plan/part2/names.md`. A count starts with `n_` and names its things, as `n_failed` becomes `n_failed_repeats` in phase N. `reverse` marks the direction that `bidirectional=True` adds, as in `estimate_reverse`. `USING.md` said that the ladder trains one direction only, although E-08 had given each direction its own ladder. The page now says so. The snapshot case `transfer_both_directions_and_w` gained the column, with the value 0. No number changed.

### Changed: `rigorous` is one argument of every quantity

The rigorous correction was requested in four ways: `mode='rigorous'` with a `Rigorous` config, a field `rigorous=True` with seven fit fields on `Transfer`, `Conditional` and `Interaction`, an argument `rigorous=` of every named function, and a dict in place of the object. `run()` and every named function now take one argument, `rigorous`. It is `True` for the defaults of the fit or `Rigorous(...)` to set them, in every analysis that accepts the correction. A dict, `None` or any other value stops the call with a `TypeError` that shows the object to write. `mode='rigorous'` is gone. Plain MI with the correction is `run(x, y, rigorous=True)`. Its result has `mode='estimate'` with the figure and the overlay of an extrapolation. Its summary shows `rigorous=True` beside the mode. The fields `rigorous`, `gamma_range`, `curvature_t_threshold`, `min_gamma_points`, `confidence_level`, `residual_threshold`, `leverage_threshold` and `left_out_share` left `Transfer`, `Conditional` and `Interaction`. The small-sample warning names `rigorous=True` in place of the mode. The snapshot records `mode='estimate'` for its two cases of plain MI with the correction. No number changed.

### Fixed: the call says which networks failed to train, in every analysis

A review of phase T ran calls in which networks fail to train. It found four defects of the change that lets a call go on. Two failed networks whose labels differed only in their numbers gave one warning, because the grouping of repeated warnings counts such messages as one kind. The warning now has the category `nmi.TrainingFailedWarning`. The grouping shows each warning of this category. The values of a grid that changes the rows, such as `lag` or `history_window`, were labels of a network only when the network was saved. They now label every network, so the warning names them. The validator of a part of such a grid refused the labels, so a grid over `lag` with `save_best_model_path` had stopped with an error before. A permutation trial trains with its warnings off. A trial whose network failed gave NaN in silence, and the p-value used fewer trials without a word. The call now says how many trials gave no value. In `mode='dimensionality'` a split whose networks all failed had a plateau of minus infinity. Its grid stopped at once, and the warning said that its views share no information. A failed fit now has no value on the curve. Such a split fits its whole grid and has no reported dimension, and the warning says that its networks failed.

### Fixed: the count of the rows that 'linear' keeps for a slower stream

The message about the dropped rows of a quantity over time gives the rows that `interpolation_method='linear'` keeps for a stream that is slower than the grid. It counted every row between two samples of the stream as filled. A row after the last sample has no sample after it, so `'linear'` leaves it missing. This holds also for a row after the last sample that the default reading gives that sample. A transfer entropy with a stream at 33 Hz on a grid of 100 Hz promised 1998 rows, and the call with `'linear'` kept 1997. The windower of the stream now reads the rows with `'linear'` itself (`ContinuousWindowDataset.linear_reading`), and the message counts from that reading. A time filter of `Preprocessing` extends these marks as it extends those of the remedy for holes. The review of phase T found the difference.

### Changed: the encoders share what they repeated

`GRU` and `LSTM` were two nearly identical classes. They are now the two registered names of one recurrent encoder (`_Recurrent`), and the cell is a class attribute of each name. The parameters keep the name of the cell (`gru.` and `lstm.`), so a saved network loads as before. One helper (`_xavier`) draws the initial weights that six methods drew. The built-in encoders no longer accept `**kwargs`, so a mistyped setting raises a `TypeError` that names it. A script compared the initial weights of nine of the ten built-in encoders under one seed before and after the change. The names and the values of every parameter are the same. The tenth, the pretrained backbone, changed only in its signature. No number of the snapshot changed.

### Changed: small repairs in the trainer and the critics

`help(Trainer)` shows the arguments of the trainer, because the docstring of `__init__` now comes before its first statement. The trainer moves the decoders to the device once, when it is built. A critic gives its embeddings through one method, `get_embeddings(x, y)`. `get_training_embeddings` ran the same lines and is gone. A custom critic gives the embedding of each side by defining `get_embeddings`. `max_n_batches` is now the most rows that a network of the critic reads at once in evaluation. A row is a sample for an encoder and a pair for a network that scores pairs. Such a network reads the pairs of at least one row of X at once. In training a network reads the whole batch at once. A script showed that chunks in training changed the embeddings of an encoder with a batch-norm layer by up to 2.77, because each chunk was normalised by its own statistics. The chunks also kept more bytes for the backward pass than one pass (1,172,992 against 926,080, `plan/part2/established/chunking_in_training.py`). An encoder that trains on batches of at most `max_n_batches` rows trains as before. A variational concat critic scored its pairs in chunks also in training, so its random draws now fall differently. A short call gave 0.000465 bits in place of 0.000485 with batches of 64. No number of the snapshot changed.

### Changed: a network that fails to train does not stop the call

A `TrainingError` of one network stopped the whole call, so a sweep of twenty configurations lost every configuration when one of them failed. The owner decided on 8 Dec 2026 that the call goes on. `run_training_task` catches the `TrainingError` of its network and records the network as failed. Its `train_mi` is NaN. The column `training_error` of `runs` gives the message of the error. The call warns once for each failed network, with the labels that tell the network apart within the call and the cause. A summary over repeats counts the network in `n_failed`. A ladder leaves its rung out and counts it in `zero_rungs`. A difference whose term failed is NaN in that repeat and names the term in `failed_term`. In `mode='precision'` a configuration whose baseline failed has NaN at every tau and no threshold, and its details give `training_error`. Any other exception still stops the call. The labels of every network (`with_model_labels`) are now kept also when the network is not saved, so that the warning can name the configuration. `run_training_task` is now a function of 22 lines. It calls one function for each part: the seeds, the rows, the sizes of the inputs, the network with its decoders and its trainer, the training, the embeddings and the result.

### Changed: precision mode uses public hooks of the trainer

`mode='precision'` evaluates its trained network again on corrupted copies of its training rows. It read the private method `_safe_eval_mi` and the attribute `last_train_indices` of the trainer. It took the trainer, the dataset and the frozen evaluation rows out of the result of the task under four private keys. The trainer now has the public method `evaluate(x, y, max_rows, all_rows=False)`. `train()` returns a record (`TrainingRun`) with the results, the training rows of the split and the rows that evaluation read. A task that keeps its network returns this record with the trainer under one key (`TRAINED_KEY`). The embeddings of `return_embeddings` read the same rows. No number of the snapshot changed.

### Changed: a strided row whose moved row is missing stays unmoved

Rows of a quantity over time that a `stride` thins and that shift are built at every step, in groups of `stride` rows, one for each phase. The builder kept or dropped such rows in whole groups, so a group was dropped when any of its phases read a missing row of the grid. With scattered missing samples this dropped more rows than needed. At 5 % of the samples missing one by one, storage over a history of 3 rows with `stride=3` kept 73.9 % of its rows (`plan/part2/established/strided_rows_next_to_a_hole.py`). A group is now kept when its unmoved row reads no missing row. At a phase whose moved row reads a missing row, the row stays unmoved for that epoch. The same call now keeps 81.6 % of its rows. A moved window on a grid in time follows the same rule. The owner decided this on 8 Dec 2026. A call whose rows do not shift, or whose stream has no missing row, keeps the rows that it kept before.

### Changed: train() is the epoch loop with calls to its parts

`Trainer.train()` had 774 lines. Besides the epoch loop it kept copies of the network, diagnosed the held-out curve, tracked the embeddings, drew the split and the evaluated rows and evaluated the networks at the epochs that the curve names. Each part is now a function or a small class. `train()` has 210 lines, including its docstring of 26 lines. The class `_Checkpoints` keeps the copies of the network that can still turn out to be evaluated. The function `diagnose` of `training/epochs.py` computes the values that a run reports, their ceilings and the warnings about them, beside the rule for the reported epoch. The class `_EmbeddingTracker` records the embeddings of the tracked rows after each epoch and rotates them. The functions `split_rows` and `evaluated_rows` of `training/split.py` draw the split and the evaluated rows in the same order as before, so the same seed gives the same rows. The method `_read_curve` reads the held-out curve after training and evaluates the networks that the reading names. Three tests that spy on the split now spy on `training/split.py`. No number of the snapshot changed.

### Changed: one parser for eval_train and track_embeddings

The trainer read `eval_train` and `track_embeddings` with two nearly identical blocks of code. Both now go through one parser (`_subset_rows`). It turns `False`, `True`, `'full'`, a fraction or a count into a number of rows. The number of evaluation blocks of the held-out rows and of the training rows is counted once, where each set is drawn, and every later use reads that count. The message of an unknown value names the meaning of `True` and `'full'` for each setting, as before. An unknown value of `eval_train` now stops the call also when no row trains. No number of the snapshot changed.

### Changed: train() takes the settings as one mapping

`Trainer.train(dataset, settings)` reads every setting of the task from `settings` with the default of the schema. It had 44 keyword arguments, each with a default that repeated the schema, and `run_training_task` forwarded each of them. The task now passes its resolved settings in one argument. The scheduler and the two seeds belong to the trainer and its random draws, so they are arguments of `Trainer(...)` now (`scheduler`, `split_seed` and `shift_seed`). The tests build the mapping with `tests/train_settings.py`. No number of the snapshot changed.

### Changed: the split helpers are functions of training/split.py

The random split, the blocked split and the choice of the evaluated rows were methods of the trainer. `mode='dimensionality'` called them on a stand-in object that held only a generator. They are now the functions `create_random_split`, `create_blocked_split` and `select_eval_indices` of `neural_mi/training/split.py`, and each takes the generator to draw from. `held_out_rows`, `rows_to_fill_a_batch`, `too_few_held_out` and `SPLIT_MODES` moved there as well. The trainer passes its own generator, so the draws keep their order. No number of the snapshot changed.

### Fixed: the message about dropped windows, after a review

The review of W-16 found six defects, and one more in KSG. The count of the rows that the remedy of a quantity over time keeps ignored a time filter of `Preprocessing`. The filter also drops the rows that it computes from a missing row, so the count promised 3943 rows where the call kept 3749. The remedy now loses the same reach, and the message says "keeps about", because the filter of the call with the remedy can have another order. The small-sample warning named a remedy only for a hole. It now names the setting of every cause. A rigorous result had no column of the kept share. It now reports the share of the whole plan. A grid without a window stopped with the words "The call keeps all 0 windows". It now says that the streams hold no window of the size and the step. `create_dataset` wrote its remedy as `x_params=...`, an argument that it does not take. It now writes `processor_params_x=...`, or `processor_params=...` of a named stream. The schema of `warn_retained_window_fraction_below` declared a maximum of 1 that nothing checked, and the check of the settings now reads a maximum. KSG with fewer rows than its neighbours need failed with an `IndexError`. It now stops with the reason. Seven rigorous cases of the snapshot gained the three columns of the kept share (`rigorous`, `rigorous_windows`, `conditional_rigorous`, `transfer_rigorous`, `lag_rigorous`, `pairwise_rigorous` and `named_transfer_entropy_rigorous`). No estimate changed.

### Fixed: the interpolation of a continuous stream, after a review

The review of W-15 found four defects. A plan whose streams start together and step together took the unfold route. That route cuts by sample number and never builds the windower of a continuous stream. `interpolation_method` then had no effect, also for a stream whose clock started 0.3 periods late. A stream with an interpolation now always takes the grid in time. On the same route an unknown kind and `'sinc'` with a `gap_multiple` of 2 or more were accepted. Both now stop the call where the settings of a stream are resolved (`check_interpolation`). The span of a row counted one period for `'linear'`, but a row of one slot on a grid faster than the stream reads the samples within a period on each side. For a 30 Hz stream on a 100 Hz grid one sample changes 7 rows, where the span covered 5. The reach is now the samples that a window reads beyond the window. The windower of a kind found the samples of each stretch with a comparison over the whole recording. Reading 200000 samples with 5 % of them missing took 0.47 s. It now takes 0.08 s. A call with an interpolation reads other values than before when its streams started together, so its estimate changes. No number of the snapshot changed.

### Fixed: the reading of recorded samples, after a review

A review of W-13 to W-14 by independent readers found five defects in the reading of recorded samples. The clock of a stretch was the least-squares line of its stamps against their sample numbers. With `gap_multiple` above 1.5 a stretch can miss samples, so that line lay off the stamps, and a window that started on a recorded sample read the next one. The clock now counts slots, with each pause rounded to whole periods. Its sums were also taken about zero, so stamps of Unix time lost their precision, and the clock of an hour at 1 kHz lay up to 1.4 periods off. The sums are now taken about the means of the stretch. The period of a clock was the median interval. Jitter moves the median by a few parts in ten thousand. A window of 50 periods then held 51 samples in up to 44 % of the draws, and a chunk of a rigorous ladder could hold another width than the whole. The median now finds the intervals of one period, and the period is their mean. The edges of a stretch now follow the rule of its inside, so a start 0.51 periods after the last sample before a hole reads that sample, as a start inside a stretch does. A stream with a `sample_rate` whose stamps miss a sample took the unfold route when `gap_multiple` let a window reach across the missing sample, so no line counted those windows. It now takes the grid route. A chunk keeps a window of samples beyond its end when its windows can reach across missing samples, so its rows are the rows of the whole. No number of the snapshot changed.

### Changed: one message about the windows that a call dropped

A call counts its dropped windows once, where it plans its rows, with the cause for each stream (`plan._drops`). A continuous stream drops a window with a hole or a window that reaches outside its recording. A spike stream drops a window without a spike. A categorical stream drops a window with too few labels. The rows of a quantity over time that read a row between the samples of a stream slower than the grid are counted as such (`offsets.offset_drops`). The call says so in one line of the log (`plan.report_dropped`). For a hole the line gives the most frequent pause and the longest one. It names `'linear'` with a `gap_multiple` half a period above the most frequent pause. It also gives the number of the windows that this setting keeps. The count reads the time stamps only. The line also gives the kept windows that reach across a missing sample and the values that an interpolation read. These two numbers had lines of their own before. The line becomes a warning when the share of the kept windows is below the new setting `Training(warn_retained_window_fraction_below=...)` (0.5). This warning replaces the warning of `report_retention`. `report_retention` and `warn_low_retention` are gone. The small-sample warning adds the number of the dropped windows and the setting that brings them back. For a quantity over time the message counts rows and adds that a filled row changes the quantity. Every result reports the share of its kept windows, a KSG result included. An interpolation ends the grid where the default reading ends it, so a call with the setting of the message builds the same windows and keeps the number that the message gives. The snapshot changed in the columns of four KSG cases (`ksg_estimate`, `ksg_conditional`, `ksg_transfer` and `named_mi_rate`). No estimate changed.

### Added: an interpolation of a continuous stream on request

The new setting `interpolation_method` of a continuous stream asks for values between its samples. `None` is the default and reads recorded samples. `'linear'` reads the line between the two samples around a time, `'previous'` the last sample before it and `'sinc'` a sinc kernel under a Lanczos window over the 32 samples around it. A function `f(timestamps, values, target_times)` is a kind of the user's own. Each value is read at the time of its slot, between the samples of one stretch. The windower calls the kind once for each stretch. A window with a slot in a hole, before the first sample or after the last one is dropped. `'sinc'` also drops a window nearer than 16 samples to a hole or to an end. A call with `'sinc'` and a `gap_multiple` of 2 or more stops. The call warns when the stamps of a stream read with `'sinc'` lie more than a tenth of a period off a regular clock. A line of the log counts the values of the kept windows that are no recorded sample. `bridged_share` has a role again. The call warns when more than this share of the values of a kept window lie in a pause longer than 1.5 periods. The warning gives the number of the kept windows without a recorded value. The span of a row includes the reach of a kind (one period for `'linear'` and `'previous'`, 32 periods for `'sinc'`), so the checks of the split cover it. A chunk of a rigorous ladder keeps the samples that `'sinc'` reads beyond its rows. A quantity over time reads its rows at their times inside a stretch. The message that stops it names `'linear'` as a second fix. No number of a call without `interpolation_method` changed. The snapshot is unchanged.

### Changed: a quantity over time reads recorded samples

The rows of a quantity defined by time offsets come from a grid with one row for each step. The grid keeps every row. A row of a continuous stream now holds the sample of that stream that is nearest to its time (`grid.nearest_samples`). Each sample belongs to the one row that is nearest to it (`grid.owned_samples`). A row without a sample of its own is missing. Its values are NaN. `offsets.MissingRows` carries the marks from `grid_rows` to `build_offset_arrays`. A row of the quantity that reads a missing row at one of its offsets is dropped. A line of the log gives the number of the dropped rows. The call stops when no row is left. Its message names the step at which every row of the slower stream has a sample. Rows that a stride thins and that shift are kept or dropped in whole groups of `stride` rows, so every phase of a kept row exists. The transforms of `Preprocessing` are fitted on the rows that are not missing. A row whose AR filter reads a missing row is missing as well (`streams.missing_after`). `np.interp` is called nowhere in `neural_mi/data/`. A hole of a recording no longer becomes rows on a line. The last row of a recording is its last sample. With ten holes that remove 10 % of 20000 samples of white noise, the storage is -0.007 bits with KSG on 17967 of 19997 rows. No number of the snapshot changed, because no case reads a continuous stream with a hole, on a second clock or slower than the grid in a quantity over time.

### Changed: a window of a continuous stream contains recorded samples

A window of n values of a continuous stream holds n recorded samples that follow each other, from the sample nearest to its start (`grid.nearest_samples`). No value of such a window lies between two samples or outside the recording. A pause between two samples longer than `gap_multiple` periods is a hole (`grid.stretches`). The default of `gap_multiple` is now 1.5, so one missing sample makes a hole. A window is dropped when its samples would reach across a hole or past the end of the recording. It is also dropped when its start lies in a hole or outside the recording, more than half a period away from the nearest sample. Each run of samples between two holes has its own clock, the least-squares line of its stamps against their sample numbers. A start between two samples reads the sample that is nearer on that clock. Within a twentieth of a period of the middle it reads the earlier one. A stream half a period off the grid therefore keeps one alignment, also when its stamps jitter. The settings `min_coverage_fraction` and `padded_share` of a continuous stream are gone, together with the warning about zero-padded values and the warning about windows bridged by interpolation. A categorical stream keeps `min_coverage_fraction`. `bridged_share` stays a setting of a continuous stream, but no warning reads it. The grid of a call starts on a sample of the first continuous or categorical stream, at or after the latest start among the streams. When the step is not a whole number of samples of a stream, a line of the log gives the largest distance between the start of a window and its first sample and the smallest step that is a whole number of samples of every stream. With `gap_multiple` above 1.5 a window can reach across a missing sample. A line of the log gives the number of such windows. A stream with a `sample_rate` whose time stamps contain a hole takes the grid route (`grid.stream_period`). At each epoch the moved rows read their samples again, so a continuous stream moves by whole samples. The rows of a quantity over time still read each value on the line between two samples. `samples_in` takes a duration within a hundredth of a sample of a whole number as that number, so the median period of stamps with jitter gives the number of samples of the regular clock. The snapshot changed in two cases. `estimate_late_y_stream` reads other samples. `estimate_spikes_x_continuous_y` keeps 148 windows in place of 149.

### Added: a warning and a pad for a spike at the start of a window

A window of spike times stores a spike exactly at its start as 0.0, the value of an empty slot, so the estimate reads it as no spike. The windower of spike times counts the stored spikes that equal the padding value, on the rows at offset 0. The call warns once where it plans its rows, and so does `create_dataset`, when their share is above the new spike setting `warn_window_start_spike_fraction_above` (default 0.01). The new spike setting `start_pad_fraction` (default 0.0) stores every spike this fraction of the window later. The moved windows of the training get the same pad. `coding_precision` takes the pad off a stored time before it rounds or jitters it and adds it back after (`corrupt(..., offset=...)`). A default call stores its windows as before, and no number of the snapshot changed.

### Changed: the augmentations read their defaults from the schema

`neural_mi.defaults.AUGMENTATION_DEFAULTS` holds the settings of every augmentation with their defaults. `apply_augmentations` reads them there, so an augmentation given as `True` takes every default and one given as a dict takes the defaults of the settings that it leaves out. `gaussian_blur` no longer reads the `kernel_size` of the convolutional encoder. Its own default is also 3. The two flips are named by what they do to an image. `random_flip_h` flips the height axis and is `random_flip_vertical`. `random_flip_v` flips the width axis and is `random_flip_horizontal`. The table of `reference/USING.md` gives every default. No number of the snapshot changed.

### Changed: the modules of data/ in layers

The modules of `neural_mi/data/` sit in layers from the bottom up: `arrays`, `grid`, `processors/`, `rows`, `shifters`, `dataset`, `plan`, `offsets`, `check`, `streams` and `create`. Every import of `data/` is at the top of its module. `handler.py` is gone. `one_grid`, `WindowManager`, `resolve_step_size`, `stream_period`, `refuse_mixed_streams` and `rows_line_up` are in `grid.py`. `create_single_dataset` is in `processors/__init__.py`, and the report on the retention of the windows is in `plan.py`. `shift_windowing.py` became `shifters.py`. It also holds `GridShifter` and `RoleShifter`. `Roles`, `PAIR` and `pack` moved to `rows.py`. The layer test lists no import inside a function any more. No number of the snapshot changed.

### Changed: one vocabulary for the kind of a stream

`preprocessing.stream_kind` is gone. The kind of a stream is the kind of the form of its processor (`stream_kind_of`): continuous, spike counts, spike times or categorical. The preprocessing and the data check leave a stream as it is when its processor gives rows that are not continuous. They tell a series from rows built already by the number of dimensions of the data. Spike times passed without a processor still count as a spike stream. No message and no number of the snapshot changed.

### Changed: the settings of a stream are resolved once

`data.plan.resolve_streams` resolves the streams of a call once. It is the one place of the rule that Y and W read with X's processor and settings when they have none of their own (`defaults.stream_processing`). `run()` and `create_dataset` call it. It fills every setting of a stream from the schema. It refuses a setting that the processor does not take and a window, a rate or a step that is not a positive number. The validator no longer checks the settings of a stream, because their resolution does. The record of a call holds every stream as a resolved `Stream`, and the settings of the call hold every setting of X and Y, the defaults included. A task reads them there, so `pair_plan` and `merge_grid_values` no longer apply the rule again, and `offsets.resolve_stream_processing` is gone. Each windower takes a resolved stream in place of keyword arguments with their own defaults, and each form of a processor names the settings that its class reads. The spike processor warns about a setting or a time vector that it does not read where the streams are resolved, once for a call whatever its number of workers. The warning about a low retention is raised once where the call plans its rows, and by `create_dataset`. `reset_retention_warnings` and the sets that suppressed repeats inside one process are gone. `collect_repeats` groups every repeat. No number of the snapshot changed.

### Changed: the spike processor declares its two forms

A form of a processor reads the settings that its class names as arguments (`Form.reads`). `Processor.unread` gives the settings that another form reads and the chosen form does not. The warning about a spike setting that the chosen form does not read takes its list from there, in place of two lists written by hand. The lists are the same, so the warning is the same. `tests/test_registries.py` checks both lists. No number of the snapshot changed.

### Changed: the processors share their clock, their search and their encoder

`data/temporal.py` is gone. The package `neural_mi/data/processors/` holds the dataset of each processor in its own module (`continuous.py`, `spikes.py`, `binned.py` and `categorical.py`) on the base class of `base.py`. Its `__init__.py` holds the registry `PROCESSORS`. Four patterns are written once. `grid.sample_clock` gives the time stamps and the period of a stream to the continuous and the categorical processor, to the row plan and to `stream_period`. `spikes_in_windows` finds the spikes of each window for both spike processors. `encode_categories` encodes the labels of the windows of a categorical stream on both routes of a plan, in place of `make_categorical_encoder` and three loops of the categorical processor. `arrays.storage_device` chooses the device of the rows of every dataset. A categorical stream keeps its clock without the check of `period_tolerance`. That check stays a setting of a continuous stream. No number of the snapshot changed.

### Changed: one dataset class

`neural_mi/data/dataset.py` holds `RowsDataset`, the rows of X and Y that one task trains on. Its declared fields are `x_data`, `y_data`, `shifter`, `identity` and `retention`, and `replace_rows` puts the rows of an epoch in place. `RowPlan.build` fills every field, so no module sets an attribute of a dataset from outside the class. The trainer reads the fields and calls `replace_rows` when the windows shift. `PairedDataset`, `StaticDataset`, `BaseStaticDataset`, `data/static.py` and `try_build_row_phase_dataset` are gone. `neural_mi.data` exports `RowsDataset` in place of `PairedDataset`. No number of the snapshot changed.

### Removed: the second builder of windows

`AlignedStreams`, `StreamBundle`, `PairedTemporalDataset`, `AlignedStaticStreams` and their two base classes are gone, because `create_dataset` builds its rows through the row plan. `WindowManager` no longer keeps observers and has no `update_parameters`. `PairedDataset` holds the rows of X and Y that a task trains on, with the parts of the deleted base classes that it used, until W-04 replaces it. The tests of the processor warnings that went through `PairedTemporalDataset` go through `create_dataset`. No number of the snapshot changed.

### Changed: create_dataset reads the row plan

`create_dataset` lives in `neural_mi/data/create.py`, and `neural_mi.data` exports it. It builds the row plan of its streams, the plan that `run()` trains on, and returns its rows as `PreparedRows`. Streams on a regular clock that start together are therefore cut by sample number, as `run()` cuts them. The result gives `stream(name).data`, `stream_names`, `x_data`, `y_data`, `x_window_width`, `y_window_width`, `window_times`, `n_windows_built`, `n_windows_retained`, `window_retention`, its length and the plan itself. `window_times` takes the place of `window_manager.window_times`. `RowPlan(keep_every_window=True)` keeps every window of the grid. `create_dataset(validate_windows=False)` and the grid of the quantities defined by time offsets (`grid_rows`) use it. A categorical stream that the plan cuts by sample number now warns when `encoding='full_trajectory'` makes a window wider than `max_encoding_width`, as a stream on the grid in time does. No number of the snapshot changed, and tutorial 04 prints the numbers that it stores.

### Changed: a step is a distance or a fraction of the window

`step_size` is a distance in the unit of `window_size` for every value above 0, so `window_size=0.5, step_size=0.25` steps by 0.25. The new setting `step_fraction` of each kind of stream writes the step as a fraction of `window_size`, so `step_fraction=0.25` is an overlap of 75% at every window size. A call that sets neither steps by one window. A call that sets both stops with a message that asks for one of them. `one_grid` resolves the step of each stream before it compares two streams, so a step written in the two forms that comes to one distance gives one grid. The warning about the two readings of a `step_size` below 1 is gone. The tests, `reference/USING.md`, `reference/PARAMETERS.md` and tutorial 04 write a fraction as `step_fraction`. A call that wrote a fraction as a `step_size` below 1 now steps by that distance, so its windows change. No case of the snapshot writes such a step, and no number of the snapshot changed.

### Changed: one rule converts a duration to samples

`neural_mi/data/grid.py` holds `samples_in(duration, period)`, the number of samples stamped inside a window that starts on a sample. A duration that is not a whole number of samples rounds up, so 0.5 s at 25 Hz holds 13 samples. Every conversion of a window, a step or a span of rows into samples calls it: the two routes of a row plan, the three processors that sample a stream, the permutation test, the report on the rows and `RowGeometry.rows_per_span`. `seconds_to_samples` and `slots_in_window` are gone. `BundleShifter` used to keep the samples of a stream that fit in the duration of the shortest stream, rounded down. It now keeps every sample stamped inside that duration. The warning on the width of `encoding='full_trajectory'` counts the samples of a window by the same rule. The grid route now logs, as the unfold route does, when a window or a step is not a whole number of the samples of a stream. The message has an entry in `reference/MESSAGES.md`, and `reference/USING.md` states the rule beside the table of widths. No number of the snapshot changed.

### Changed: a result imports its figures, and the report on the rows sits beside the plans

The figures sit below the result in the layers of the package. `results.py` imports the figures, the animation and `band_floor` at its top, and `visualize` imports nothing from `results.py`. `_scalar`, `_finite`, `_unreliable_reasons` and `_rigorous_unreliable_reason` moved into `visualize/figures.py`. The report on the rows that reach the estimator (`_warn_small_sample` and its helpers) moved from `data/check.py` into `analysis/estimate.py`, beside the plans whose rows it counts, because it reads the grid, the split and the estimator of the call. `data/check.py` keeps the check of the streams. `_grid_settings` is now `grid.grid_settings`. No import of the package points to a higher layer.

### Changed: the engine hands the producer to the permutation test

`permutation_nulls` takes the function that runs the producer of a mode as its first argument, and the engine passes `modes.produce`. A trial runs that function, so `analysis/permutation.py` no longer imports the registry of the modes, which sits a layer above it. The two entries of this import leave the lists of `tests/test_layers.py`.

### Changed: modes.py keeps the declaration only

`analysis/modes.py` holds the declaration of the modes (`MODES`), the table of what each analysis accepts (`ANALYSES`), `mode_settings`, `view_of`, `networks_of`, `refusal`, `refuse` and `produce`. The producers and the hooks live in the modules of their procedures. `estimate.py` holds `estimates`, the producer of a single estimate and `prepare_offsets`. `lag.py`, `pairwise.py`, `dimensionality.py` and `precision.py` hold the producer and the hooks of their modes. `combine_results` and `rung_of` moved to `quantity.py` beside the other functions that combine the terms, so `ladder.py` and `estimate.py` import each other in one direction only. The engine names the call for the messages of `prepare_offsets`.

### Changed: the engine is engine.py

`neural_mi/run.py` is now `neural_mi/engine.py`. The package exports `run` from there, so the attribute `run` of the package no longer hides a module of the same name. The tests import `neural_mi.engine` without the workaround through `importlib`. The API page says that each named quantity names its quantity and calls `run()`.

### Changed: a typed task record

A training task is a record (`analysis.task.Task`) with the fields `rows`, `settings`, `role`, `run_id`, `labels`, `term`, `keep_trained` and `time_steps`, in place of the tuple `(x, y, params, run_id)`. `run_training_task(task)` reads them. The role, the mark of a term of a difference, the labels of the saved file, the request to keep the trainer and the timing of a device are no longer keys of the settings (`_role`, `_difference_term`, `_model_labels`, `_keep_trained` and `_time_steps`). The sizes of the inputs are local values of the task. The task passes them to `build_critic` and to `save_network` with the settings. The schema no longer lists `input_dim_x`, `input_dim_y`, `n_channels_x` and `n_channels_y`. The factory and a saved network name the mark of a term `difference_term`. `grid_tasks(rows, params, grid, term=...)` builds the tasks on the rows of a plan. `model_file(path, labels)` and `save_network(model, params, keys, labels)` take the labels of the network.

### Changed: one record of a call

`run()` builds one record of the call (`run.Call`) with `resolve_call` and hands it to the engine. The record holds the mode, the quantity with its parameters, the base settings, the keys that the caller gave (`set_by_caller`), the settings of the mode, the settings of the rigorous correction, the permutation test, the grid, the streams with their processors and clocks, the preprocessing, the labels of the result and the settings of the run itself. `ParameterValidator` checks the record. `apply_defaults` fills the base settings from the schema (`defaults.base_settings`), the settings of the mode from its declaration and those of the correction from `RIGOROUS_SETTINGS`. The hooks of the modes and their checks read the record. `_run_flat` and its named arguments are gone, with `_inject`, `_ENGINE_PARAMS`, the namespace of the hooks and the second setting of the log level. The engine consists of two functions. `_run` seeds the call, announces its cost and runs the preparations. `_estimate` runs one preparation. `set_by_caller` holds the keys given in a config or in the grid. Before, it also held the keys of the literal defaults of `_run_flat`. A missing required setting of a mode gets one message, such as "mode='lag' needs lag_range. Pass it in the config of the mode, as in Lag(lag_range=...)." The params of a result record the resolved settings of the mode. With the correction they record `rigorous` and the settings of the fit. `run_precision_analysis` no longer fills the defaults of its settings, because it receives them resolved.

### Fixed: best reads the top_se of the call

`Results.best` and the summary of a sweep read `Training(top_se=...)` from the settings that the call records, or from the row of a configuration when the grid varies it. Before, they read it from the top level of `result.params`, where a call never put it, so a sweep always used the default of 1. A sweep of three configurations with `top_se=0.0` returned all three. It now returns the best one.

### Changed: one method gives the settings of a config

Each config has one method `settings()`, which returns the fields that are set under their schema names. It replaces `to_base_params`, `to_kwargs`, `to_analysis_kwargs`, `to_w_kwargs` and `to_labels`. `Split` names its fields `split_mode` and `split_gap_fraction`, `Estimator` names them `estimator_name` and `estimator_params`, `Output` names `units` as `output_units`, and `Processing` names its fields `processor_type_x`, `processor_params_x` and so on. The channel names of `Output` keep their names, and `config.LABELS` lists them. `w_data` is a field like the others in `Transfer`, `Conditional` and `Interaction`. `run()` takes the channel names and W from the settings that it reads. `Mode.reads_w` is gone, because the quantity of a call says whether it reads W (`QuantityKind.streams_read`).

### Changed: every analysis function receives its resolved settings

`run_dimensionality_analysis`, `run_precision_analysis`, `_drop_rungs`, `_compute_fit_diagnostics`, `produce`, `produce_dimensionality` and `permutation_nulls` give their settings no literal default. Each caller passes the resolved value. `defaults.resolved` resolves a schema of settings (the value given, or else its default), and `rigorous_settings` uses it. `modes.mode_settings` resolves the settings of a mode from its declaration, so `mode='dimensionality'` and `mode='precision'` pass every setting of their config to their analysis. The test of S-05 lists only `_run_flat` now.

### Changed: a result describes itself

A result carries a field `view`. `build_results` writes it from the declaration of its mode and the quantity of the call (`modes.view_of`). The view names the figure, the summary and the overlay of the result. It gives the name, the symbol and the title of the quantity, the keys and labels of the terms that the figure and the summary show, the keys of the axis and the flags of the figure. `Results.plot`, `summary`, `compare`, `best` and the choice of a network read the view instead of the registry of the modes. `FIGURES` and `OVERLAYS` in `visualize/figures.py` and `SUMMARIES` in `results.py` hold the function under each name, and `Mode` holds the names (`figure`, `summary`, `overlay`). `modes.py` imports nothing from `results` or `visualize`. `results.py` and `visualize/` import nothing from `neural_mi.analysis`. A saved result therefore loads, draws and prints its summary without the analysis package (`tests/test_results.py`). `save`, `load`, `to_dict` and `to_json` carry the view.

The quantities `mi_rate`, `instantaneous_exchange`, `directed_information_rate` and `offset_quantity` name their own terms, symbol and title. A `mi_rate` result was drawn with the bars "I(X,W;Y)" and "I(W;Y)" of conditional MI. It is now drawn with "I(X_all,Y_past;Y_0)", "I(Y_past;Y_0)" and "I(X_all;Y_0|Y_past)" under the title "MI rate components". Two terms with the same key, sign and streams are the same estimate whatever their labels, so these quantities still run the analysis of conditional MI. Transfer entropy has a summary of its own (`_summary_directions`). It prints the reverse direction and the directionality index after the other lines.

The table of a ladder (`details[config_id]['trainings']`) has a column `left_out` that marks the rungs that produced nothing or did not resolve. `plot_bias_correction_fit` reads it and no longer imports the code of the fit. The characterisation snapshot gains this column in the seven cases with the rigorous correction. No value of the snapshot changed. `Results._repeat_view` is now `Results._one_network`, and the argument of each figure function is `panel`, so that `view` names one thing.

### Changed: one loop of preparations

Every key of the grid that changes the rows runs through `_run_preparation_grid`, one preparation for each combination of values. The loop takes the settings of the processors, the settings that the preparation reads, the windows of the quantity and the lag. A lag in the grid shifts X against the other streams for each value, with the shift that `mode='lag'` uses. `sweep_grid={'lag': [...]}` therefore gives the numbers of `mode='lag'` in every mode whose analysis is a single estimate. `mode='transfer'` takes its windows from its config or from the grid, so `sweep_grid={'history_window': [1, 2]}` gives the numbers of `transfer_entropy(history_window=[1, 2])`. A window given in both places is refused. Each part names its saved networks with its values through `_model_labels`, the labels that every task adds to. `merge_results` has one caller. No number of the snapshot changes.

### Added: a lag or a pair of a quantity with a conditioning stream

A call that reads a third stream decides it from its quantity, not from its mode. `run({'x': x, 'y': y, 'w': w}, mode='lag', _quantity='conditional', ...)` estimates conditional MI at every lag, and `mode='pairwise'` estimates it for every pair of channels with W whole. An analysis that refuses a quantity of several terms (`dimensionality`, `precision`) says so with the reason of its row of `ANALYSES`. The snapshot gained the cases `lag_conditional` and `pairwise_conditional`. Every other case keeps its numbers.

### Changed: `run()` takes the quantity, and the named functions call `run()`

`run()` takes the argument `_quantity`, a name of `QUANTITIES` or a `Quantity` with its parameters. The named functions set it, and no page documents it. A mapping in place of `x_data` gives the streams by name. When the mode names a single estimate of plain MI, the quantity sets the mode. A quantity of several terms then runs the mode of its terms. A quantity of one term runs `rigorous` with the correction, `sweep` with a grid and `estimate` otherwise. The engine builds the rows of a quantity defined by time offsets itself (`modes.prepare_offsets`). It puts the streams on series one step wide or reads them as `(T, C)` series, prepares and checks the series, and builds the rows with `estimate.offsets_plan`, the second case of the plan of a call beside `pair_plan`. A list for a window that the quantity needs runs every value as a key of the grid. Each named function builds a `Quantity` and calls `run()`. A kind declares what it computes when its conditioning group is empty (`QuantityKind.unconditioned`). `quantities._by_offsets`, `_named`, `_named_run`, `_call`, `_task` and their helpers, `modes._prepare_transfer`, `_to_2d`, the module `analysis/transfer.py` with `run_transfer_entropy`, `Mode.builds_own_rows` and the arguments `_rows`, `_row_phases` and `_stream_kinds` of `run()` are gone. A trial of a permutation test moves X in the plan of the call and trains no reverse direction of transfer entropy. No number of the snapshot changes.

### Changed: the figures of a corrected lag or pair draw the error of each fit

`Results.plot()` draws the ladder of a single estimate with the rigorous correction, as before. A lag or a pair with the correction keeps the figure of its analysis. The curve over the lags takes the half-width of each fit as its error bar when each lag has one repeat. The map of the pairs writes the half-width of each fit under its value. `Results._is_rigorous` reads the correction that the record of the call notes. Every call with the correction now records it.

### Added: the call says how many networks it trains, and `warn_networks_above`

Every call logs how many networks it trains. `modes.networks_of` multiplies the configurations and repeats of the grid, the lags or pairs of the analysis, the terms of the quantity, the two directions of transfer entropy, the rungs of the gamma ladder and the runs of a permutation test. The dimensionality analysis chooses its grid from its reference fit unless the call gives `embedding_dims`, so its number is then a lower bound. Above the new setting `warn_networks_above` of `run()` (100 by default) the message is a warning. The call runs as asked. A call that trains one network is now known from this number. `Mode.one_network_per_repeat` is gone.

### Changed: one table of what each analysis accepts

`modes.ANALYSES` says for each analysis whether it accepts a quantity of several terms, a grid, repeats, the rigorous correction, the permutation test, returned embeddings, a call without Y and custom split indices. An entry is True or the reason of the refusal. `modes.refuse` raises with that reason. Every check of a call reads the table through it. Each mode names its analysis (`Mode.analysis`). The fields `table`, `needs_grid`, `one_network`, `permutation`, `embeddings`, `rows_differ` and `needs_y` of `Mode` are gone. USING.md shows the table, and `tests/test_mode_registry.py` checks it against `ANALYSES`.

The table lifts the refusals that only protected a user from a cost. `mode='estimate'` runs a grid, and `mode='sweep'` runs without one. `mode='precision'` runs once for each configuration of a grid. The permutation test runs with the rigorous correction. Every trial then extrapolates its own ladder. `mi_rate` takes a list for both of its windows and runs every pair of values. `rigorous=Rigorous(...)` asks for the correction in every mode whose analysis accepts it, so a lag or a pair gets a ladder of its own. A named quantity of several terms passes its `Rigorous(...)` whole to `run()`, so `Rigorous(temporal_chunking=...)` reaches its ladder. The settings of the correction are checked wherever the correction is asked for. A call that asks for the correction with `rigorous=Rigorous(...)` and with `rigorous=True` on the config of its quantity stops. The refusals of what a call cannot do stay: `mode='precision'` refuses repeats, `mode='dimensionality'` takes its repeats from its restarts. Neither of the two runs the correction or the permutation test.

Three cases join the snapshot: `lag_rigorous`, `pairwise_rigorous` and `precision_grid`. The 60 cases before them keep every number.

### Changed: the lag, the pairs and the precision of a grid make their estimates through one function

The lag analysis and the pairwise analysis make their estimates through `modes.estimates`, as a single estimate does. `lag.lag_plans` gives the plan of every lag. X moves against every other stream of the call, so a lag of a quantity of several terms moves X against Y and W. `pairwise.pair_plans` gives the plan of every channel pair. A stream W stays whole in every pair. The matrix of `mode='pairwise'` holds the mean of the rows of each pair. Without Y it is mirrored for a quantity that does not depend on the order of its two signals. The quantity of a call is resolved once into `ctx['quantity']`. `mode='precision'` runs once for each configuration of a grid. `build_results` places the scalars of a configuration on the row of one value of the axis when their key holds that value, so each lag or pair with the rigorous correction keeps its own half-width. `run_lag_analysis` and `run_pairwise_mi` are gone. No number of the snapshot changes. The script `plan/part2/established/e08_lag_and_pairs_of_a_difference.py` establishes that a lag of conditional MI equals the conditional MI of streams shifted by hand, and that a pair equals the conditional MI of the two channels with W whole.

### Changed: one function for the estimates of a quantity, plain or with the rigorous correction

`modes.estimates` returns the rows of the estimates of a quantity for every configuration and repeat of a grid. Without the rigorous correction each estimate trains the terms of the quantity once (`estimate.term_tasks`). With the correction each estimate is the fit of its gamma ladder (`ladder.ladder_tasks`, `ladder_tables` and `fit_ladders`). All the trainings of a call go to the runner in one list. One producer, `produce_estimates`, serves the modes `estimate`, `sweep`, `rigorous`, `conditional`, `interaction` and `transfer`. `produce_single_network`, `produce_difference`, `produce_ladder`, the wrappers `_single` and `_difference`, `Mode.run_terms` and `_transfer_terms` are gone. `modes.correction_of` resolves the settings of the correction once into `ctx['rigorous']`. That entry is None for a call without the correction. `_prepare_rigorous`, `_rigorous_terms` and `_prepare_terms` are gone. The record of a call notes `rigorous` for every call with the correction.

Transfer entropy with `rigorous=True` and `bidirectional=True` gives each direction its own ladder. `runs` reports the corrected value from Y to X as `te_yx`, with `te_yx_error`, `te_yx_is_reliable` and `directionality_index`. `details[config_id]['trainings']` holds the rungs of the reverse direction under the component `combined_yx`. The warning that the ladder corrects the direction from X to Y only is gone. No number of the snapshot changes.

### Changed: one ladder for every quantity

The gamma ladder was built twice. `AnalysisWorkflow` built it for `mode='rigorous'`. `run_rigorous_scalar_analysis` built one ladder for each configuration and repeat of a difference quantity with `rigorous=True` and trained the terms of a rung in sequence inside one task. `ladder` in `neural_mi/analysis/ladder.py` (the module was `rigorous.py`) is now the one ladder. For every configuration, repeat and value of gamma it cuts the plan of the call into chunks. Every term of the quantity trains on each chunk with the role of its rung. All the trainings of a call go to the runner in one list. The rung of a quantity of several terms is the combination of its terms (`estimate.rung_of`). `fit_ladder` fits each ladder. One producer, `modes.produce_ladder`, serves `mode='rigorous'` and the three difference quantities. `AnalysisWorkflow`, `run_rigorous_analysis`, `run_rigorous_scalar_analysis`, `_run_scalar_fn_task`, `_post_process_and_correct`, `estimate.terms_rung`, `transfer._te_rigorous_scalar` and `Mode.rigorous_scalar` are gone.

The two ladders differed in five points. These points now have one behaviour. A training that raises an error stops the call, as in every other mode. The ladder of a difference used to warn and go on without the chunk. Every message of a fit begins with `Fit for` and the values of the grid, or with `Fit for this call`. `n_tasks_created` counts the rungs of one configuration and repeat. The ladder of plain MI counted every training of the call. A rung without a value reaches the fit. The fit leaves it out and counts it in `zero_rungs`. The ladder of plain MI used to drop it before the fit. Each saved network of a difference is named by its values of the grid as well as by its rung and its term, as the networks of plain MI are. The check that a configuration has `sum(gamma_range)` trainings is gone, because the ladder builds them by construction.

Plain MI, conditional MI and interaction information keep their chunks, roles and seeds. Their numbers in the snapshot are therefore the same. The ladder of transfer entropy now cuts the histories that are built once from the whole series. It used to build the histories inside each chunk of the series, so each chunk lost the rows at its edges. The snapshot was written again. In the cases `transfer_rigorous` and `named_transfer_entropy_rigorous`, the rung at gamma 1 keeps its value. The rungs at gamma 2 and 3 change. In `transfer_rigorous`, `unresolved_rungs` goes from 6 to 4 and `zero_rungs` goes from 0 to 2. In `named_transfer_entropy_rigorous`, `unresolved_rungs` goes from 5 to 4 and `zero_rungs` goes from 1 to 2. The value `mi` stays NaN in both cases.

### Changed: one fit of the gamma ladder

The fit that extrapolates a gamma ladder was written twice, once for `mode='rigorous'` and once inline for a difference quantity with `rigorous=True`, and the two copies differed in four ways. `fit_ladder` in `neural_mi/analysis/rigorous.py` is now the one fit. It computes the diagnostics of each value of gamma in every case. When pruning leaves fewer than two rungs for the line, it fits every value of gamma that is left and marks the fit unreliable, where `mode='rigorous'` left the configuration out of the result. It raises `InsufficientDataError` only when no rung has a value, where `mode='rigorous'` raised `TrainingError`. Its warnings have one text, which begins with the fit that it is about. The settings of the correction are one schema, `RIGOROUS_SETTINGS` in `neural_mi/defaults.py`, which both ladders resolve (`rigorous_settings`). The diagnostics of each value of gamma (`per_gamma_train_mi_spread`, `per_gamma_ceiling_mi` and `per_gamma_saturation`) are kept under `details[config_id]` for each repeat, in the units of the call. `runs` has the column `saturated_gammas` for every fit. No other number changes.

### Removed: the forms of data that came before the row plan

Every task now reads `TermRows`, the rows of its term in a row plan. `run_training_task` no longer accepts other data, and its dataset cache, which served arrays passed to the task, is gone. `ParameterSweep` and the module `analysis/sweep.py` are gone, because every sweep runs through `estimate_terms` or `estimate.grid_tasks`. `RowPlan.of_pair` and `count_rows` are gone, and `estimate.pair_plan` builds the plan of a pair. The ladder of plain MI no longer infers the sizes of its inputs, because each task reads them from its rows. The engine no longer marks the settings of a stream as `'preprocessed'`, and the check of the settings no longer allows that key. Transfer entropy marks the series that it prepares by clearing their processors. No number changes.

### Changed: `run()` builds one plan of the streams for every mode

`_run_flat` built the rows of a call in five branches. It now builds one row plan of the streams for every mode but transfer entropy, which builds its histories itself. The plan holds the streams that a processor windows or the rows passed in built already. Rows that do not shift are built once in `run()`, and rows that shift stay unbuilt, so that each task builds them in its own process. The data check counts the rows of the plan. The lag analysis keeps an unbuilt plan, because it shifts the raw streams itself, and its rows are counted at its largest lag as before. The lag, pairwise and dimensionality modes read their streams from the plan. A plan that is built keeps the geometry of the plan that it came from. A conditional quantity at chosen times whose stride thins its rows and whose rows shift now keeps one row in every phase, as plain MI does. Before, every task of such a call trained on all the rows built at every step, so the stride had no effect: `mi_rate` with `stride=3` and `shift_windows=True` trained on 897 rows instead of 299 (`plan/part2/established/e05_conditional_stride_phases.py`). The numbers of such a call change. No number in the snapshot changes.

### Changed: the permutation test moves X inside its plan

`shift_x` moves the X stream of a plan with one helper, `_move_stream`, which moves a spike population in time and any other data along its first axis. The bare data of a mode that is not yet on a plan takes the same helper. The size of a block of a block shuffle comes from the geometry and the phases of the plan for rows built already, and from the window and the clock of a raw stream. The plan of a pair records the geometry of rows built already. No number changes.

### Changed: the baseline of the precision mode trains from the plan of its pair

The baseline network of `mode='precision'` reads `TermRows(plan, PAIR)`. The plan is built before the task when its rows do not shift. Rows that shift stay unbuilt, and the corruption reads the rows at offset 0 that the trainer keeps, as before. No number changes.

### Changed: the dimensionality mode trains every view from the plan of its pair

Each pair of views of `mode='dimensionality'` becomes the plan of its pair (`estimate.pair_plan`): rows built already, or the raw streams that each task windows when `shift_windows` is on. The fits of every view go to the runner in one list, with the grid handling of `estimate.grid_tasks` in place of the private method of `ParameterSweep`. The shared split counts the rows of the plan. No number changes.

### Changed: pairwise trains from one plan of two channels for each pair

`run_pairwise_mi` builds the plan of X and Y once and gives each channel pair the plan of its two channels (`select_channels` in `data/plan.py`). The tasks of every pair and every repeat go to the runner in one list, so the workers serve them together. The self map and the cross map share one path, and the self map still writes each value on both sides of the diagonal. No number changes.

### Changed: the lag analysis trains from one plan for each lag

`run_lag_analysis` builds one plan of X and Y for each lag from the shifted streams, after the cut of `equalize_n`, and leaves it unbuilt. Every task of the lag reads `TermRows(plan, PAIR)` and cuts its rows in its own process, as it did from the arrays. No number changes.

### Changed: the ladder of plain MI cuts the plan of its pair

`AnalysisWorkflow` receives the plan of X and Y (`estimate.pair_plan`) in every form of data, and each chunk of its gamma ladder is the plan of the chunk's rows (`RowPlan.cut`), which a task reads as `TermRows(cut, PAIR)`. Before, only raw streams that each task windowed came as a plan, and rows built already were cut as arrays. No number changes.

### Changed: the estimate and the sweep train from the plan of their pair

`mode='estimate'` and `mode='sweep'` hand their repeats and their grid to `estimate_terms` with the kind `mi`, whose one term reads the plan of X and Y. The plan holds the rows built already, or the raw streams that each task windows, and a task keeps one row in every phase when a stride thins the rows and they shift. The tasks of a call share the plan, which builds its rows once in a process. The memory warning of a long run in sequence reads the size of the data from the streams of the plan. No number changes.

### Changed: transfer entropy trains from a row plan

Transfer entropy built its histories as arrays and handed them to a difference helper of its own, with the streams behind each part of a term in a private setting. It now builds one row plan of the three groups of its offsets (`plan_by_offsets` in `neural_mi/data/offsets.py`) and trains its terms with `estimate_terms`, as conditional MI does. The other direction reads a second plan with the roles of X and Y swapped. A row plan of rows built already carries their geometry, the phases of rows that a stride thins and shifts, and the kind of the rows of each stream. `RowPlan.build` keeps one row in every phase with the shifter that moves the phase, and a task scales each part as the kinds of its plan ask. The producer reports the combination of both directions. `_joint_marginal_difference`, `_term_streams` and the branch of `ParameterSweep` for a pair X are gone. No number changes: a conditioning group that mixes kinds was left unscaled before and is left unscaled now (`plan/part2/established/e04_mixed_conditioning.py`).

### Changed: one function trains the terms of a quantity

Conditional MI and interaction information trained their terms in functions of their own, `run_conditional_mi` and `run_interaction_information`, with two or three separate sweeps. Each also combined its terms a first time, and the producer of the mode combined them again. `estimate_terms` in the new module `neural_mi/analysis/estimate.py` now trains every term of a quantity on the rows of its plan, for every point of the grid, in one list of tasks. The producer combines the terms once and gives the log line and the warnings of the combination (`report_combination`). One function, `terms_rung`, is the rung of the ladder of both quantities. `conditional.py` and `interaction.py` are gone. The terms now train in the order of their kind, the joint term first. Every term of a repeat shares the seed of its repeat and its role, so the order changes no number. The log line of a combination has one form for every quantity, and the message of conditional MI names its joint term `I(X,W;Y)`. Transfer entropy keeps its own trainings until E-04 puts it on a row plan.

### Changed: each quantity is declared once

What a quantity is was written in several places: its terms in `MODES`, in its training function and in its rigorous ladder, its offsets in a function of `quantities.py`, and its names in six fields of its mode. `QUANTITIES` in the new module `neural_mi/analysis/quantity.py` now holds one record for each quantity (`QuantityKind`). The record lists the terms with their keys, signs, streams and names (`Term`), the names of the quantity, its parameters with their bounds and defaults, and the offsets of a quantity at chosen times. `Quantity(name, **parameters)` asks for a kind, and `resolve_quantity` checks the request. A mode has one field `quantity` in place of the six. The functions that combine terms moved into the module from `sweep.py`, with `te_spec` and `directionality_index` from `transfer.py`. The named functions read their offsets and the minimum of each window from their kinds. The messages of conditional MI name the joint term `I(X,W;Y)`, as those of interaction information and the figures did. No number changes.

### Changed: the values of a quantity's window run on the runner, and `dispatch_tasks` is gone

A named quantity that receives a list for one of its windows hands the values to `run_tasks`. The call of each value asks for the workers of the whole call, and the rule of the runner gives them to it only when the list has one value. `parallel.dispatch_tasks` had no other caller and is gone. Its tests became tests of `run_tasks`. No number changes.

### Changed: the trials of the permutation test run on the runner

`permutation_nulls` hands its trials to `run_tasks` instead of its own loop. No number changes.

### Changed: the pairs of `mode='pairwise'` run on the runner

The channel pairs go to `run_tasks` instead of `_dispatch_pairs`. The sweep of a pair asks for the workers of the call, and the rule of the runner gives them to it only when the call has one pair. `_dispatch_pairs` and `_run_pair_task_for_pool` are gone. No number changes.

### Changed: the ladder of a difference runs on the runner

`run_rigorous_scalar_analysis` hands the chunks of every gamma to `run_tasks` instead of its own loop. The terms of a chunk train in sequence inside its task, as before. No number changes.

### Changed: the ladder of plain MI runs on the runner

`AnalysisWorkflow.run` hands the tasks of every gamma and chunk to `run_tasks` instead of its own loop. No number changes.

### Changed: the dimensionality analysis runs on the runner

The fits of `mode='dimensionality'` go to `run_tasks` in one list instead of the private loop of `ParameterSweep`. `ParameterSweep` still builds the tasks of each view. No number changes.

### Changed: the lag analysis runs on the runner

`run_lag_analysis` hands the tasks of every lag to `run_tasks` instead of borrowing the private loop of `ParameterSweep`. The memory warning now reads the size of the data from the tasks, which hold the shifted data of the first lag. No number changes.

### Changed: one runner for every list of tasks, and the sweep runs on it

`neural_mi/analysis/runner.py` holds `run_tasks`, the one function that runs a list of tasks in sequence or in a pool of workers. Only the outermost list with more than one task gets the workers (`workers_for`). A list inside one of its tasks runs in sequence and shows no progress bar of its own. The module also holds the choice of the device, so `analysis/device.py` is gone. A call now chooses its device once and trains every network on the choice (`one_call`). Before, a conditional call timed the device once for each of its two terms. `ParameterSweep` runs its tasks with `run_tasks`, and the memory warning of a long run in sequence moved into the runner with its text unchanged. The other loops follow in the next commits. No number changes.

### Tests: the tables of names and the check of the settings agree

`tests/test_registries.py` checks that every value that the check of the settings allows comes from a table of the code, and that every name of a table passes the check. It covers the tables of the critics, encoders, estimators, optimisers, schedulers, activations and processors, and the constants of the split modes, the units, the norm layers and the input scaling. A name added to a table is therefore accepted with no other edit.

### Changed: the allowed values of four settings are constants beside their code

The check of the settings wrote the values of `split_mode`, `output_units`, `norm_layer` and `input_scaling` as lists of its own. Each set is now a constant beside the code that reads it: `SPLIT_MODES` in `training/trainer.py`, `UNITS` in `units.py`, `INPUT_SCALINGS` in `data/processors.py`, and for `norm_layer` the kinds `NORM_LAYERS` that `models/embeddings.py` builds with the values `NO_NORM_LAYER` that `defaults.py` reads as no norm layer. `ALLOWED_VALUES` is built from these constants and from the tables of the earlier steps. The refusal of an unknown kind of norm layer inside the encoders lists the kinds from the constant. No number changes.

### Changed: each processor is one record

What a processor is was written in five places: its settings in `PROCESSOR_DEFAULTS`, a chain over its name in `create_single_dataset`, the processors on a regular clock in `REGULAR` of the row plan and again in the data handler, and the kind of its rows in `stream_kind_of` and `SCALING_OF_KIND`. `PROCESSORS` in the new module `neural_mi/data/processors.py` now holds one record for each processor. The record holds the settings with their defaults, whether the samples sit on a regular clock and the forms of the processor. A form names its dataset class, the kind of rows that the class gives and how `input_scaling='auto'` scales them. `create_single_dataset` builds each stream with the class of its form. The class reads each setting that it names as an argument, so the argument `normalize` of `BinnedSpikeDataset` is now `normalize_bins`, the name of the setting. The two warnings of the spike processor moved to the new module. The record of the spike processor names them. `stream_kind_of`, `SCALING_OF_KIND` and the helpers that scale a stream moved from `defaults.py` to the new module, because they read the record. The defaults stay in `PROCESSOR_DEFAULTS`, because the dataset classes read them there for their own arguments. No number changes.

### Added: the TUBA and NWJ bounds, in one table of estimators

`estimator='tuba'` and `estimator='nwj'` select the TUBA and NWJ bounds. They take the same scores of a trained critic as InfoNCE. The estimators were spread over three tables and nine branches on KSG. `ESTIMATORS` in `neural_mi/estimators/__init__.py` now holds one record for each estimator, with its function, whether it trains a network, its conditional form and whether it is capped at the log of the rows it scores. Every branch reads the record. The tests of known answers cover `'infonce'`, `'smile'` and `'ksg'`. No number changes for the three estimators that existed.

### Changed: the allowed critics, optimisers and schedulers come from their tables

The check of the settings read the names of the critics, the optimisers and the schedulers from lists of its own. It now reads them from `CRITICS` of `models/critics.py` and from the tables of `training/optim.py`, so a name added to a table is accepted at once. The names of the schedulers are a tuple, so the message that lists them keeps one order. No number changes.

### Changed: one table of encoders

`ENCODERS` in `neural_mi/models/embeddings.py` maps each name of `embedding_model` to its class. The names were written in about eight places. The class attributes `image_input`, `needs_time_axis`, `hidden_dim_list` and `needs_rectangular_input` replace the lists that named encoders for a special case. `DECODERS` in `neural_mi/models/decoders.py` maps an encoder to its decoder, and each decoder says which settings it reads. The allowed values of `embedding_model` and the list of model settings follow from the tables. A call that names a sequential encoder in a grid without a time axis names that encoder in its message. No number changes.

### Changed: the imports that sat inside functions without a reason are at the top of their modules

Fifty imports of a module of the package sat inside a function, although no cycle of imports needed them there once the moves of this phase were done. They are now at the top of their modules, where a reader sees what a module depends on. The tests that patched one of these functions patch it in the module that calls it. No number changes.

### Changed: `device.py` moves next to the code that it times

`neural_mi/device.py`, which chooses the device that a call trains on when it names none, is `neural_mi/analysis/device.py`. It times the training task of `analysis/`, so it no longer calls a higher layer from the top level, and it imports the task at its top. No number changes.

### Changed: one module for grids

`neural_mi/analysis/grid.py` holds `split_grid`, `config_lookup`, `split_preparation` and `merge_grid_values`, with one function for the product of a grid and one for the hashing of a grid value. The product was written four times, in `sweep.py`, `assemble.py` and twice in `rigorous.py`. The hashing was written twice. The one hashing turns an array into a tuple, which the copy of the training task did not do. No number changes.

### Changed: `logger.py` becomes `messages.py`, and its three jobs separate

The module of the logger is `neural_mi/messages.py`. It keeps the logger, `set_verbosity`, `call_verbosity` and `user_stacklevel`. The grouping of repeated messages, with `grouped_warnings`, is in `neural_mi/repeats.py`. The capture of the warnings of a worker, `CapturedTask` and `released`, is in `neural_mi/parallel.py`. The name `nmi.logger` is the logger itself and no longer hides a module of the same name. `nmi.grouped_warnings` and `nmi.set_verbosity` stay as they are. No number changes.

### Changed: the data check leaves `preprocessing.py`

The check of the streams, `check_streams` with its helpers and `check_settings`, is in `neural_mi/data/check.py` beside the check of the rows. `prepare`, which applies the transforms of a call and then runs the check, is in `neural_mi/data/streams.py`. `neural_mi/preprocessing.py` keeps the transforms and the functions that apply them, and it imports nothing from `data/`. No number changes.

### Changed: the setting checks and the data reports leave `run.py`

The checks of the settings that `run()` runs before any work are in `neural_mi/validation.py`. The data check, which reports the rows that reach the estimator and warns when they are few, is in `neural_mi/data/check.py`. Each mode's own check of its settings is in the module of its procedure. `validation.py` therefore reads the declarations of the modes at its top, and `analysis/modes.py` no longer imports `run.py`. No number changes.

### Changed: the figures of a result leave `results.py`

The thirteen functions that draw the figures of `Results.plot` and `Results.compare` are in `neural_mi/visualize/figures.py`. `results.py` keeps the `Results` class and the functions that write its summary. The figure of one rigorous result and the overlay of several share one helper that reads the ladder and the fit of a repeat. The overlay of rigorous results of a quantity of several terms, such as conditional MI with `rigorous=True`, drew the rungs of every term and averaged them. It now draws the rungs of the combined value, as the figure of one result does. No number changes.

### Changed: `augmentations.py` moves to `training/`

Only the trainer applies the augmentations, so the module is `neural_mi/training/augmentations.py`. No number changes.

### Removed: `utils.py`, its last code moved to the layers that use it

`neural_mi/data/offsets.py` is the one builder of rows by offset. It holds `build_offset_arrays`, `validate_stride` and `validate_window`, which sat in `utils.py`, and the whole of `analysis/offsets.py`, which is gone. `_shift_data` is in `analysis/lag.py`, its only caller. The warnings about a split that leaks rows are in `data/rows.py`. `_configure_multiprocessing` is in `parallel.py`, its only caller. `utils.py` is deleted, and `nmi.utils` is no longer a name of the package. No number changes.

### Changed: the critic factory and the saved networks move to `models/`

`build_critic`, the table of encoders, the lists of model settings and the helpers that build a custom critic are in `neural_mi/models/factory.py`. They sat in `utils.py`, outside the package that holds the classes they build. `embeddings_io.py` is `neural_mi/models/io.py`, and `nmi.extract_embeddings` is exported as before. The two imports of `models/critics.py` that sat inside functions avoided no cycle and are now at its top. `run.py` imports the factory at its top as well. No number changes.

### Changed: the optimiser builder and the spectrum functions move to `training/`

`build_optimizer_and_scheduler`, with the tables of the optimisers and the schedulers, is in `neural_mi/training/optim.py`. `_whiten`, `cross_covariance_svd`, `compute_cross_covariance_spectrum`, `compute_cross_covariance_rotation` and `compute_spectral_metrics` are in `neural_mi/training/spectrum.py`. Only the trainer and the task call them. `_whiten` imports the transforms of `neural_mi/preprocessing.py` at the top of its new module, so it no longer imports a higher layer from inside a function. No number changes.

### Changed: the tensor helpers and the device helper leave `utils.py`

`float_tensor`, `with_window_axis`, `_as_tensor`, `_is_spike_input` and `_ensure_cpu` are in `neural_mi/data/arrays.py`. `get_device` is in `neural_mi/devices.py`. A module that used one of them imported `utils.py`, and with it every model class. No module of `neural_mi/data/` imports `utils.py` now. `reference/INTERNALS.md` lists the two new modules beside `units.py`. No number changes.

### Changed: one module for the units of information

`neural_mi/units.py` is new. It holds the factor between nats and bits and `mi_report_units`, which gives the scale and the name of the unit that a call reports in. Five modules wrote the factor before, each with its own copy of log(2). They now import it from `units.py`. The trainer reads its scale from `mi_report_units` as well. No number changes.

### Changed: seaborn is no longer a dependency

The library used four functions of seaborn: `heatmap`, `stripplot`, `color_palette` and `despine`. matplotlib now does the work of each. `pyproject.toml` no longer requires seaborn. The figures look slightly different. The rungs of a rigorous ladder now stand at the place of their value of gamma. They therefore line up with the mean and the fit also when the values of gamma are not consecutive. A keyword argument of `plot_sweep_heatmap` that it does not read itself goes to `matplotlib.axes.Axes.pcolormesh`. No number changes.

### Changed: one switch for messages, and a warning for a fit that is left out

`nmi.set_verbose` is gone. `nmi.set_verbosity(level)` sets the level of the logger for the session. `verbose=` sets it for one call. The levels are written in lower case, as in `nmi.set_verbosity('error')`. A level in capitals and an integer from 0 to 4 still read the same. A rigorous fit whose line had fewer than two rungs after pruning was dropped from the result with a log line at the error level. A filter of the `warnings` module could not see that line. It is now a `UserWarning` that names the configuration that the result leaves out. The docstring of the logger module and `reference/USING.md` state the rule once. What the library is doing is a log message. Anything that may change how a result should be read is a Python warning. A call that cannot proceed raises an exception. No number changes.

### Removed: two plots that nothing called

`plot_cross_correlation` and `analyze_mi_heatmap` are gone from `neural_mi.visualize`. Nothing in the library, the tutorials or the README called them. `analyze_mi_heatmap` chose a configuration of a sweep by a rule that the library no longer supports. `Results.best` ranks the configurations of a sweep. The reference pages no longer list the two functions or the message of `analyze_mi_heatmap`. No number changes.

### Tests: no signature below the public ones repeats a default

`tests/test_schema_defaults.py` has a new test. Below the public signatures, a parameter named after a setting of the schema or of a mode must default to `None` or to `default_of()`. A literal in a signature is a second home of the default, free to drift from the schema. The test reads every signature of the package with `ast`. It leaves out `run()`, the named quantities and the generators. Their signatures write the defaults for the person who calls them. Today 73 parameters in 24 signatures repeat a default, 22 of them in `_run_flat`. A list in the test names each of them with the step that removes it. The test fails on a parameter that the list does not name. It also fails on a listed parameter that no signature repeats any more. The test checks the settings of the modes as well, so it replaces the half of the older test that checked the defaults of parameters. No number of the library changes.

### Tests: a record of the public surface

`tests/test_public_surface.py` is new. It writes the public surface of the package as text and compares it with `tests/public_surface.txt`. The surface is the names in `neural_mi.__all__`, the parameters of each public function with their defaults, and the fields of each public dataclass with their defaults. A renamed argument of `run` makes the test fail. The message of the failure shows the changed line. A change of the surface that is meant writes the file again with `python -m tests.test_public_surface`. No number of the library changes.

### Tests: the import layers of the package

`tests/test_layers.py` is new. It reads every module of the package and checks two rules. The first rule says that a module imports only from its own layer and from the layers below it. The second says that no module of the package is imported inside a function, because such an import hides a cycle. The test holds the seven layers of the package, from the foundations to the public functions, with today's names of the modules. Today 20 imports point to a higher layer. 120 imports of a module of the package sit inside a function. Two lists name each of these places with the step that removes it. An entry that no import matches fails the test, so the lists can only shrink. No number of the library changes.

### Tests: a snapshot of the numbers of 60 small calls

`tests/test_characterisation.py` is new. It runs 60 small calls of the library and compares every number of their results with `tests/characterisation/snapshot.json`, within a relative tolerance of 1e-6. The calls cover the ten modes, the twelve named functions, the three estimators, every form of data, a grid, the rigorous correction, the permutation test, the decoder, returned embeddings and a pool of two workers. The oracle tests allow a tolerance, so before this file no test showed that a change that only moves code leaves every number where it was. The snapshot holds the numbers of one machine. The test skips on a machine with another platform or with another version of Python, torch or numpy, because training amplifies the rounding differences between machines. `python -m tests.characterisation.record` writes the snapshot again. No number of the library changes.

### Fixed: a depth beside a list of widths warns for each network

A network that takes a list of widths has one hidden layer for each width, so it
does not read its depth. `Model(hidden_dim=[32], n_layers=3)` warned that
`n_layers=3` is ignored. For Y and for the head of the hybrid critic the call
gave no warning. `Model(hidden_dim_y=[8], n_layers_y=3)` and
`Model(critic_type='hybrid', hidden_dim_head=[16], n_layers_head=3)` built the
network of the list and named no setting. The warning for X did not say how to
get the three layers. It also said that `n_layers` is ignored in a call in which
the encoder of Y or the head of the hybrid critic reads it. A call now warns for
each of the three pairs. The warning names the list, the network that takes it
and the depth that this network does not read. It ends with the call for that
many hidden layers of one width. For `hidden_dim=[32]` with `n_layers=3` it
names `hidden_dim=32` and `n_layers=3`. A custom critic and a custom encoder
read the two settings as they like, so the call no longer warns for them. No
number changes.

### Fixed: an empty list of widths builds the linear encoder

A list for `hidden_dim` gives one hidden layer for each width, so an empty list
asks for no hidden layer. `Model(hidden_dim=[])` stopped with `IndexError: list
index out of range` for the MLP, the CNN and the TCN, because the builder read
the first and the last width of the list. `hidden_dim_y=[]` and
`hidden_dim_head=[]` counted as unset. No message said so. `hidden_dim=[]` now
builds the linear MLP that `n_layers=0` builds. An info message says how the
call read the list. `hidden_dim_y=[]` gives Y a linear encoder. The CNN, the
CNN2D and the TCN refuse an empty list with the reason that they give for
`n_layers=0`. The head of the hybrid critic needs a hidden layer, so
`hidden_dim_head=[]` is refused. The settings warning and the note on a large
first layer follow the same reading. No number changes for a call that ran
before, apart from a call with `hidden_dim_y=[]`.

### Fixed: `n_layers_y=0` builds a linear encoder for Y

Y takes the depth of X where `n_layers_y` is unset. The builder read the depth
of Y as `n_layers_y or n_layers`, so the value 0 counted as unset.
`Model(n_layers=2, n_layers_y=0)` built two hidden layers on both sides and said
nothing. The setting had no minimum, so `n_layers_y=-1` built the linear encoder
that 0 asks for. `n_layers_y=0` now builds a linear encoder for Y, as
`n_layers=0` does for X, and a negative value is refused. The Y decoder reads
its depth in the same way. The refusal of a depth of 0 for an encoder that
cannot be linear now names the settings of its side. Numbers change only for a
call with `n_layers_y=0`.

### Fixed: a linear MLP reports the settings that it does not read

`Model(n_layers=0)` builds an MLP of one linear layer. That layer has a bias. It
has no hidden layer for `dropout`, `norm_layer`, `use_spectral_norm` and
`activation` to act on. It adds no linear path, because it is linear already. A
call accepted the five settings for a linear encoder and said nothing. The
settings warning now lists each of them when no other network of the call reads
it. Its text says that an MLP without a hidden layer reads only `bias`. A
`sweep_grid` over such a setting is refused, as a grid over any setting that
nothing reads is. The network of the concat critic follows the same rule,
because it is built with `n_layers`. The head of the hybrid critic and the head
of a difference term always have a hidden layer, so they read the settings as
before. The networks are built as before, so no number changes.

### Fixed: `encoding='full_trajectory'` places a label at its time

`encoding='full_trajectory'` gives a window one slot per sample period. The
slots were filled in the order of the samples, so a window with missing samples
moved every label after the gap to an earlier time. With the samples from 0.3 s
to 0.6 s missing, a window of ten slots contained `0 1 2 1 2 0` and four empty
slots. The recording says `0 1 2`, four empty slots and `1 2 0`. A jittered
clock did the same on a small scale, because windows of ten slots received 9, 10
or 11 samples. No message said so.

A label now goes into the slot that its timestamp falls in. When two timestamps
fall into one slot, the later label stays. A stamp that rounds to the end of the
window is left to the next window. Numbers change only for this encoding on a
clock with gaps or jitter.

### Removed: code that nothing reached

Each removal first proved again that nothing in `neural_mi/` reaches the code.
No number changes.

- The corruption methods of the datasets (`apply_noise`, `apply_precision`,
  their `*_by_name` forms and `reset`) are removed, together with the full copy
  of the data that each temporal dataset kept for them. `mode='precision'` calls
  `corrupt()` on tensors. That function stays.
- `SubsetView` and `data/views.py` are removed. The trainer read only the
  indices of a view. It now keeps each partition as a sorted tensor of indices.
- Arguments that nothing passed or read are removed. Examples are
  `windows_in_task` and `**kwargs` of `ParameterSweep`, `std_cols` of the result
  builder, the `n_workers` argument of `run_precision_analysis` and the `pack`
  argument of `BundleShifter`.
- `assemble.expand` and `ESTIMATOR_DEFAULTS` had no caller and are removed. The
  critic builder had the two names `bias_x` and `bias_y` for one value. They are
  merged into one name.
- `Trainer.train(save_best_model_path=...)` was a second way to save a network.
  It wrote a bare state dictionary. Its only caller passed `None`. The argument
  is removed with the branch of the loader for that format. The loader now
  refuses a file that is not in the bundled format with a `ValueError` that
  names the format.
- Three branches that could not run are removed from `models/critics.py` and
  `models/embeddings.py`. One of them was the fallback for a torchvision older
  than the version that `pyproject.toml` asks for.

Comments and docstrings that named removed things are corrected. Two texts that
a user can see changed with them. The log line of `AlignedStaticStreams` names
its own class. The error of `validate_stride` advises `block_mi` with a
`step_size` in the `x_params` of its processing.

The `device` argument of the datasets stays. Seven docstrings called it unused,
but a dataset stores its data on this device with `data_device='auto'`. The
docstrings now say when the argument is read.

### Fixed: plots and the summary of a result

- `plot_embeddings` crashed when a call passed `show`. It now takes `show=True`,
  as the four other plot functions do.
- `animate` never drew the legend for categories, because the category codes
  were turned into floats before the check. It now draws the legend for category
  labels in place of the colour bar. It reads the history of X only. The
  embeddings of Y were reduced and never shown.
- `mi_rate`, `instantaneous_exchange`, `directed_information_rate` and
  `offset_quantity` run `mode='conditional'`. Their result was presented as a
  conditional MI. The figure of the components now names the function in its
  title when the name differs from the label of the mode. `summary()` prints a
  line `quantity`.
- `plot()` on an estimate with `estimator='ksg'` raised "This result holds no
  training history to draw". KSG trains no network, so the result has a value
  and no curve. Such an estimate is now drawn as one bar with its spread over
  the repeats. The error stays for a result that has neither a history nor a
  value.

### Fixed: the two rigorous ladders treat a short ladder alike

`mode='rigorous'` counts the distinct values of gamma that have an estimate.
With fewer than `min_gamma_points` it warns and returns an uncorrected result.
The ladder of a difference quantity counted rows and raised
`InsufficientDataError`. With three values of gamma and `min_gamma_points=5`,
`mode='rigorous'` warned and a rigorous difference quantity stayed silent or
raised. The second ladder now counts and warns as the first does. Both read the
text of the warning from one place. With one value of gamma both ladders return
NaN with the warning. The second ladder raises only when no chunk gave an
estimate.

### Fixed: `lag` and `dimensionality` choose the device as the other modes do

The tasks of `mode='lag'` and `mode='dimensionality'` skipped the step that
chooses the device of each task and applies `dataset_device='auto'`. In
`mode='lag'` the memory warning also measured nothing, because the runner was
built without the data. Both modes now pass their tasks through that step. The
lag runner receives the data. No number changes on a machine without a GPU.

### Fixed: transfer entropy in two directions

- The log of a call and its result each computed the directionality index with a
  rule of its own. The log gave 0.0 when a direction was NaN, but the result
  gave NaN. One function now computes both. The log line shows the index of the
  mean values of the two directions. The result contains the index of the
  repeats after each is floored at zero.
- With `rigorous=True` and `bidirectional=True`, every rung of the ladder
  trained the two networks of the reverse direction, but the result reported the
  forward ladder only. The ladder now trains one direction. A call with both
  settings warns that the correction extrapolates the direction from X to Y only
  and that the other direction needs its own call with the two signals swapped.
  The forward ladder is unchanged, so no number changes.

### Fixed: the scheduler, a list of widths and the decoders

- `scheduler_params={'step_size': 5}` raised "multiple values" with the `step`
  scheduler. `T_max` with the `cosine` scheduler and `mode` with the `plateau`
  scheduler raised the same error. A key of `scheduler_params` now replaces the
  value that the library sets. `cosine_warmup` did not read `scheduler_params`.
  It now takes `start_factor`, `end_factor` and `total_iters` for its warm-up
  and `T_max` and `eta_min` for its cosine part. Any other key raises a
  `ValueError` that lists these five.
- A list `hidden_dim` works for `mlp`, `cnn`, `cnn2d` and `tcn`. For `gru`,
  `lstm`, `lru` and `transformer` it failed with an unrelated torch error.
  `deepsets` used only the first width without a message. With
  `use_decoder=True` every encoder crashed. A list is now refused for an encoder
  that takes one width, with a message that names the encoder. It is also
  refused together with `use_decoder=True`, with a message that says that a
  decoder takes one width. A `deepsets` call with a list now raises where it
  used the first width.
- With `use_decoder=True` both decoders were built from X's `embedding_model`,
  `hidden_dim` and `n_layers`. The Y decoder now reads `embedding_model_y`,
  `hidden_dim_y` and `n_layers_y` where they are set, as the Y encoder does. An
  encoder without a decoder of its own gets an MLP decoder. The notice of this
  was a log line at information level and is now a warning. For a custom encoder
  it names the class. Numbers change for a call with `use_decoder=True` whose Y
  settings differ from X's.
- `TransformerDecoder` lowered `hidden_dim` to a multiple of its number of heads
  without a message, so `hidden_dim=30` with four heads built a width of 28. It
  now raises the `ValueError` that the `Transformer` encoder raises in the same
  case.

### Fixed: the chunks of a rigorous run and streams with two sample rates

The rigorous ladder cuts the rows of raw streams into the rows of its chunks. A
probe of 1,680 chunks of two continuous streams found 1,129 chunks that did not
contain the rows of their parent. Four faults were behind them.

- Rows that are cut by sample number step by a whole number of samples of each
  stream. A step of 0.25 s is 7.5 samples at 30 Hz and 25 samples at 100 Hz, so
  the first stream stepped by 8 samples (0.267 s) and the second by 0.25 s.
  After 150 rows the two streams were 2.5 s apart. No message said so. Streams
  that would move more than half a sample apart are now placed on the grid in
  time.
- A chunk of streams with two rates had one row too few or raised "Not enough
  samples". A chunk now gets the samples that its rows and their shifts read.
- A chunk of regular streams whose clocks start apart was cut by sample number,
  although its parent was placed on the grid in time. A chunk now keeps the
  route of its parent.
- A continuous window on the grid is read by interpolation between samples. A
  chunk kept only the samples inside its stretch, so the first value of its
  first row was zero. A cut in time now keeps one sample on each side of its
  stretch.

A second probe of 14,664 chunks of continuous, categorical and spike streams
found no chunk with a wrong count or a wrong route. No value differs from its
parent's by more than rounding. One difference remains by design. A chunk
numbers the labels of a categorical stream again, so a chunk that lacks a label
has other codes than its parent.

Numbers change in three cases. The first is a call on streams with two sample
rates whose step is not a whole number of samples in each stream. The second is
a rigorous run on streams with two rates, where a chunk no longer loses a row.
The third is a rigorous run on the grid in time (a spike stream with a
continuous stream, or clocks that start apart), where the first row of a chunk
no longer contains a zero in place of an interpolated value. Streams of one rate
that start together are not affected.

### Changed: the pages say where two calls differ by design

Three statements are new in the docstrings and in `reference/USING.md`.

- Rows given to `run()` without a processor have no order in time, so a rigorous
  ladder cuts them in a random order. The named functions record that
  consecutive rows are consecutive steps, so their chunks are contiguous and the
  leak checks of the split apply. On the same arrays and seed, `run(x, y)` and
  `instantaneous_mi(x, y)` agree by default. With a random split and an
  evaluation subset they gave 0.73 and 0.61 bits.
- `create_dataset` always places windows on a grid in time. `run()` windows
  regular streams that start together by sample number. The two give windows of
  the same width. The step and the rule that drops a window at the end can still
  differ when the window is not a whole number of samples.
- `verbose=False` shows warnings and errors. The docstring of `run()` said that
  it shows only errors.

### Added: `prediction_horizon` for the transfer entropy functions

`mode='transfer'` reads `prediction_horizon`, but the functions
`transfer_entropy` and `conditional_transfer_entropy` could not set it. Both now
take it as a keyword-only argument with the default 1. The setting is the number
of Y's next rows that form its future. The pages described it as "how many rows
ahead Y's future is". They now say that Y's next `prediction_horizon` rows form
one block. The default gives the same number as before.

### Fixed: five faults in the checks and the state of `run()`

- `n_permutations=0` returned a NaN p-value. `n_permutations=-1` raised a
  `ZeroDivisionError` from a log message. A value that is not a positive integer
  is now refused with a `ValueError` that names the setting.
- A call set the two cuDNN flags of torch and never restored them, so one call
  slowed the user's other GPU code for the rest of the session. Both flags now
  have their earlier values after `run()` returns and after it raises.
- The four dictionary defaults (`estimator_params`, `augmentation_params`,
  `optimizer_params` and `scheduler_params`) were shared with `result.params`,
  so editing a result changed the default of every later call. A default is now
  copied when it is applied.
- An unknown keyword of `run()`, such as the typo `seeds=1`, was answered with a
  paragraph about config objects that was written for an older API. Python now
  names the argument in a `TypeError`.
- When the windows are built inside each task (`mode='lag'`, or a processor with
  `shift_windows`), the small-sample warning counted the windows from the extent
  of X in time. The count ignored every filter that removes windows later, such
  as `drop_empty_windows`. For three neurons that fire only in the first 60 s of
  a recording of 300 s, the count was 299 windows and 60 were built, so the call
  did not warn. The warning now uses the smaller of that count and the number of
  rows that are built.

### Changed: a window contains every sample stamped inside it

A window of 0.5 s at 25 Hz spans 12.5 samples. `create_dataset` gave such a
window 13 samples. `run()` gave it 12 on regular streams that start together,
because that route rounded to the nearest whole number. The same arguments
therefore gave windows of two widths. Every route now counts each sample stamped
inside the window, so 12.5 samples make 13. The step is converted by the same
rule. The permutation test no longer has a copy of the old rounding. `run()`
logs one line at information level when the window or the step is not a whole
number of samples of a stream. The line names the stream and the samples that
are used.

Numbers change only for a window or a step that is not a whole number of
samples, on regular streams that start together. Such a window takes one more
sample in the cases that used to round down.

### Fixed: four faults of the spike processor

The spike processor has two forms. The padded form stores the spike times of a
window. The binned form counts the spikes in bins. A call chooses it with
`bin_size`.

- Spike times that were not sorted gave wrong counts in the binned form. In a
  reproduction, 400 shuffled spikes gave 7 windows instead of 20, with spikes
  counted in the wrong bins. The binned form now sorts the times of each neuron,
  as the padded form does. Numbers change only for unsorted spike times with
  `bin_size`.
- `n_seconds` is the length of a recording that runs past its last spike. The
  binned form did not read it. With `drop_empty_windows=False` and
  `n_seconds=20`, the padded form built 20 windows and the binned form built 16.
  The binned form now reads `n_seconds` by the rule of the padded form. Numbers
  change only for a call with `bin_size`, `drop_empty_windows=False` and an
  `n_seconds` past the last spike. Such a call now keeps the silent windows at
  the end.
- A setting of the other form was accepted and ignored without a message. With
  `bin_size` the ignored settings are `max_spikes_per_window`, `no_spike_value`,
  `exclude_bursty_neurons` and `burst_threshold_multiplier`. Without `bin_size`
  the ignored setting is `normalize_bins`. A call that sets one of them for the
  form that does not read it now warns once. The warning names the settings and
  the form that reads them.
- `Processing(x='spike', x_time=t)` stopped with an `AttributeError`, because
  the time vector was passed in the place of another argument. With `bin_size`
  the vector was dropped without a message. A spike stream needs no time vector,
  because its values are the spike times. The vector is now left unread. The
  call warns once per run. A call that stopped with the error now runs.

### Removed: `sample_rate` of a spike stream

The settings of a spike stream accepted `sample_rate`. No code read it for a
spike stream apart from one log line of `mode='lag'`. The key is removed, so a
call that passes it is refused as a call with any other unknown setting of a
processor is. The log line now says that the lags of a spike stream are in
seconds.

### Tests: the flow through the public calls

`tests/test_flow.py` is new. Its 43 tests run the public calls on small data.
Two routes to one quantity give one number for the same seed. Examples are an
estimate and a sweep with one repeat, `block_mi` and `run()` with a windowed
processing, and the transfer entropy functions and `offset_quantity`. Each named
function and mode gives its known answer with KSG against
`LatentGaussian.exact`. The quantities that must be zero are close to zero.
Before this file the suite had no test that compares two routes, so a change
could break an agreement without a failing test.

### Tried and rejected: one training for the terms of a difference

**Idea.** One model per difference, the conditioning set's pathway shared by the
terms, one training on the sum of their losses, and both terms read at one
epoch, so that errors in the shared pathway enter both terms alike.

**Pilot.** Transfer entropy on linear-Gaussian data, 64 source neurons over 10
bins, $2\times10^5$ samples, one recording, each term reported on its training
rows as the library reports it. With each term read at the peak of its own
held-out curve, sharing the target's-past encoder between the terms gave the
values of training them apart, from time-shifted sources and from aligned ones.
Reading both terms at one epoch raised the shifted-source values clearly above
zero. On a shifted source the joint term peaks within a few epochs and the
conditioning term much later, so no single epoch suits both. Sharing every
weight changed nothing further.

**Why not.** The branched encoder (`BranchedEmbedding`) already gives the
conditioning set the same architecture in every term, and that is what made the
errors cancel. Sharing weights would add a summed loss with a weight between the
terms, tie the terms to one training loop, and narrow what the conditioning
set's encoder can learn for the joint term, which matters where the conditioning
set acts only together with the rest. A loss on the difference itself is not a
bound and reads high by construction.

**Revisit if** the two terms' encoders of a large conditioning set are seen to
learn it differently.

### Tried and rejected: keeping KSG's ties tied

**Idea.** Map a tied group through KSG's ranks to one quantile, at its mid-rank,
so that a variable and an exact copy of it stay alike on values that tie, such
as a spike window's empty slots or a count.

**Evidence.** KSG breaks ties with noise drawn for each variable apart. With a
spike W that was X's own record from 40 s on, so that I(X; Y | W) = 0 on every
row, KSG read a positive conditional MI on every seed tried. Conditioning the
same spike rows on an exact copy of X read above zero with the rank map, below
zero without it, and close to zero once X and its copy had their ties broken
alike. On continuous values KSG read 0 exactly.

**Why not.** Ties kept in place put rows at distance zero, where KSG's neighbour
counts do not hold. Ties broken alike in every variable keep a copy a copy but
make unrelated variables that tie in the same rows look dependent. The trained
estimators read such data, `USING.md` says to use them there, and KSG warns when
most values of a column tie.

**Revisit if** a neighbour estimator for discrete values is wanted beside the
plug-in estimators of the idea "Discrete estimators for spike words" in
`IDEAS.md`.

### Tried and rejected: spectral normalisation off by default

**Idea.** Turn `use_spectral_norm` off by default, after a case on spike data
where it seemed to hurt.

**Study.** Eleven scenarios with exact values, inputs at unit scale, library
defaults otherwise. Spectral normalisation on and off at the default learning
rate and at four times it, 2 or 3 seeds, each setting read at the learning rate
its own held-out value preferred (bits):

| scenario | exact | held-out, on | held-out, off |
|---|---|---|---|
| 50 dimensions, 3 shared, 2,000 rows | 3.0 | 1.38 | 0.12 |
| windowed multichannel oscillations | 3.95 | 3.27 | 2.41 |
| binned spikes, information in counts | 1.15 | 0.50 | 0.34 |
| binned spikes, information in timing | 1.15 | 1.10 | 1.01 |
| hybrid critic, 50 dimensions | 3.0 | 1.55 | 0.81 |
| heavy-tailed nonlinear transform | 3.0 | 2.69 | 2.58 |
| Gaussian, 5 dimensions | 3.0 | 2.98 | 2.91 |
| Gaussian, high MI | 6.5 | 6.04 | 6.00 |
| XOR | 1.0 | 1.00 | 1.00 |
| `mi_rate` on whitened signals (reported) | 0.23 | 0.21 | 0.22 |
| hybrid critic, Gaussian, 5 dimensions | 3.0 | 2.88 | 2.96 |

Turning it off often raised the training-side value while the held-out value
fell (binned counts: 0.70 reported against 0.58), which is overfitting. Away
from unit scale it fixes nothing either way: at ×1e-3 both settings fail, and at
the scale of spike binning when it divided counts by the bin width by default,
turning it off is worse.

**Why not.** On is better or tied everywhere except one easy case, where off
leads by 0.08 bits.

**Revisit if** a recording shows held-out values rising with it off. The spike
case that prompted the idea is the first to rerun, since its loss may have come
from that bin scaling, which `normalize_bins=False` now leaves out by default.

### Fixed: settings that were accepted and then ignored

`mode='precision'` trained its baseline network through a copy of the training
code that dropped settings every other mode honours: the split gap, the seed,
smoothing, `eval_train`, the shift seed and the decoders. The baseline now
trains through the same task as every other mode.

Custom `train_indices` and `test_indices` address the rows the network trains
on. They are refused where those rows are not the ones passed:
`mode='rigorous'`, `'lag'` and `'transfer'`, `rigorous=True`, a dimensionality
`lag`, data windowed through `Processing` and the named quantities that build
their own rows. The two lists must be given together.

`r2_threshold` is removed because every rigorous config accepted it and nothing
read it.

One warning names every setting a call ignores: an encoder setting for another
encoder, the head settings without the hybrid critic, `beta` without a
variational encoder, the decoder settings without a decoder, any `Model` setting
beside a `custom_critic`, and the rotation outputs that nothing reads. A setting
spelled out at its default does not count.

A parameter the chosen estimator does not take is refused before any training.
The two copies of the `verbose` default now agree. A test pins every default
`_run_flat()` applies to the one in `defaults.py`.

### Fixed: warnings that said something false

The interaction information warnings described the conditional MI $I(X,W;Y) -
I(X;Y) = I(W;Y \mid X)$ and called a negative value impossible although
interaction information is signed. Its checks now treat it as its own three-term
value with an amplification warning over three components and a warning when its
joint term falls below a term it contains.

The amplification factor is now NaN when every component is 0. The infinite
factor it replaces made the warning describe two zeros as a small residual of
much larger estimates. The warning for a negative difference now reads a high
factor as noise flipping two close components and a factor near 1 as a joint
network that fell short.

Permutation trials keep every warning to themselves because their warnings
describe the null working as intended. A chunk of a rigorous ladder keeps its
combination warnings to itself. Those warnings now share the exported class
`nmi.CombinationWarning`.

Every dimensionality call told the caller to set `track_embeddings` for a
rotation that never needed tracking. An unlabelled embedding plot no longer
passes matplotlib a colormap it ignores. A flat rigorous ladder reports $R^2$ as
NaN without a numpy warning. A warning raised inside a network's forward pass
names the caller's line.

### Fixed: two step-size bugs in `mode='rigorous'`

With spike data, `shift_time` and a window below 1 s, the default step was read
twice. The fit then windowed at 95% overlap and counted about 20 times more
windows than exist. On the raw-deferred route for continuous data a fractional
`step_size` was taken as a step in samples. Every chunk of the ladder then cut
the wrong span of data and failed on small recordings. Both now use the shared
step convention.

### Changed: a quantity that cannot be negative is never reported below zero

A network's value is 0 when its held-out MI never rose above zero and now also
when its training-side value at the reported epoch came out negative. A
conditional MI or transfer entropy, an extrapolated rigorous value and a point
of a precision curve are 0 when they come out negative. The library warns in
every case and keeps the measured value in `raw_train_mi`, `mi_raw` or
`te_yx_raw`. Interaction information is signed and stays as measured.

A repeat reported as 0 produced nothing and is left out of `mi_mean` and
`mi_std`. `n_zero` counts those repeats and `n_runs` counts every repeat. A row
whose repeats all produced nothing reports 0. The permutation null averages its
trials the same way so that the p-value compares like with like.

A rigorous fit leaves out the rungs that produced nothing and reports their
count at each $\gamma$ in a warning and in `zero_rungs`. It warns again where
half or more of a $\gamma$'s rungs are 0. A ladder left with fewer than two
values of $\gamma$ reports an unreliable 0 when every rung produced nothing and
an unreliable NaN otherwise.

### Changed: one small-data warning

Arrays passed in and windows the library builds get the same warning below 200
samples or windows. It also fires on the routes that window inside each task:
continuous data with window shifting, spike data and lag scans at their largest
lag. It quotes the scaling $N \sim d^2/I$ from tutorial 02 and points at
`mode='rigorous'` as the check.

### Changed: dependency floors

The floors are numpy 1.26, pandas 2.2.2, scipy 1.13, matplotlib 3.8.4, seaborn
0.13.2, statsmodels 0.14.2, torch 2.4, scikit-learn 1.4.2, umap-learn 0.5.6 and
torchvision 0.19. Each is the first release that works with both numpy 1.26 and
numpy 2. The old torch floor of 2.0 crashed with `bias=False` because that
setting uses `nn.RMSNorm` from torch 2.4. The suite passes with every package at
its floor and at its latest release. A CI job pins every dependency at its floor
and runs the suite on Python 3.11.

### Changed: reference documents and notebooks

The reference documents, README, contributing guide, docs pages, roadmap, paper
and tutorial text had a language pass that removed clauses appended after a
comma. The tutorials and the README figures notebook were re-executed on the
final code.

`reference/ANATOMY.md` now trains its from-scratch estimator on the data of
tutorial 02 with an exact answer of 4 bits. It traces the training and held-out
curves, smooths the held-out curve as the library does and reads the training
curve at its peak. A figure of the two curves, drawn by the README figures
notebook, sits on the page. Tutorial 03's section 4 follows the order of its
figure of offset patterns. The figure's code sits inside a function so that its
short windows leave the notebook's history length alone. Tutorial 05 closes the
series with pointers to the reference documents and the modes the notebooks
leave out. Machine paths are gone from every notebook output.

`paper.md` follows the current JOSS sections: summary, statement of need, state
of the field, software design, research impact and AI usage.

A second language pass in November rewrote the tutorials, the README, the docs
pages and the reference documents in plainer terms. Tutorial 02 was rewritten to
explain how to read the training curves, with one result per figure. Its first
section explains why the epoch is chosen on the held-out curve while the
estimate is computed on the training samples. Each role has one colour across
the five tutorials and the README figures, such as orange for the estimate and
blue for the held-out value. Every figure has a title and labelled axes. The
tutorials and the README figures notebook were rerun on the final code.

The README, the sidebar of the docs and the favicon use the new logo. On GitHub,
the README shows a lighter version of the logo to readers who use dark mode.

### Removed: settings that did nothing useful

`Sweep(max_samples_per_task=...)` trained each configuration of a sweep on its
own random subset. Configurations were then compared on different data, windowed
rows lost their time order before a blocked split and the setting did nothing
when the grid held a processor parameter. `Sweep` held only this setting and is
removed with it. `Output(x_name=..., y_name=...)` was stored in `result.params`
and read by nothing. It is removed too.

### Changed: every value of `sweep_grid` is the values to run

A list, tuple, range, array, tensor or generator gives one configuration per
value. A string, a dict or a scalar is one fixed value. A scalar used to crash,
a string was split into its letters and a generator was used up before the grid
was built. A key with no values or a grid that is not a dict is refused.

### Changed: the hybrid and concat critics score pairs in large blocks

Both critics used to score the pairs of a batch 512 at a time. A batch of 256
took 128 passes through the decision head. An evaluation set of 3,600 took 3,600
passes every epoch. The head's spectral normalisation ran its power iteration on
each pass. Because the head's first layer is affine, each side now passes
through it once and the pairs are scored in blocks of up to 2^24 values.
Scores and gradients match the old route to float precision. A 150-epoch fit
on 4,000 samples took 170 to 199 s with the hybrid critic and now takes 18 s
with the same accuracy (2.98 bits against an exact 3). The concat critic
speeds up in the same way. `max_n_batches` now bounds the samples an encoder
embeds at once and the pairs a custom head scores at once.

### Changed: the printed messages follow the house style

Every warning, log message and error the library prints was rewritten in the
style of the reference documents. Their content is unchanged. The MESSAGES.md
keys that quoted the old wording follow the new text.

### Added: a test that every setting is read

`tests/test_settings_are_read.py` fails when a setting declared in `defaults.py`,
or a field of a config class, reaches no code that reads it. It would have
caught `Output.x_name` and `Output.y_name`. The tests of plotting, results and
sweeps now sit in `test_visualize.py`, `test_results.py` and `test_sweep.py`.

### Fixed: `run()` overrode `nmi.set_verbosity()`

Every call set the log level to WARNING for its duration because `verbose`
defaulted to `False`. `nmi.set_verbosity('ERROR')` therefore silenced nothing
raised during a call, and the count of repeated messages came after the level
was restored and was hidden. `verbose` now defaults to `None` and keeps the
level `nmi.set_verbosity()` set. `True` and `False` still set INFO or WARNING for
one call. The library's logger now starts at WARNING, the level every call used
before.

### Fixed: `animate()` chose a network without saying so

`Results.animate()` took the first network whenever several matched the call.
In `mode='lag'`, `'pairwise'` and `'dimensionality'` that was the first lag,
channel pair, or split and embedding size. In a sweep with repeats it was the
first repeat. The axis values (`lag`, `ch_x` and `ch_y`, `split_id` and
`embedding_dim`) now pick the network beside `config_id` and `run_id`. A call
that still matches more than one is refused with the keys to pass.

### Added: repeated warnings are shown once per call, cell or block

Within one call each kind of warning or log message is shown the first time it
comes up. Later ones that differ only in their numbers are counted. The call
ends with one line per kind giving the count. In IPython and Jupyter the count
covers every NeuralMI call of a cell and the line comes when the cell ends.
`nmi.grouped_warnings()` does the same over a block of a script. Messages raised
outside a NeuralMI call are left alone. Worker processes hand their
warnings and log messages back with their results. They are raised again at the
caller's line and no longer name `neural_mi/analysis/task.py` with a machine
path.

### Changed: `mode='dimensionality'` reads the dimension where the MI saturates

The mode estimates the MI at a series of embedding sizes with the hybrid critic
and reports the smallest size whose curve reaches `saturation_ratio` (0.95) of
its plateau. At each size the best of `n_restarts` (4) networks counts. The
curve is the running maximum of those values over size. A reference fit at 64
dimensions runs first and its participation ratio sizes the grid. The grid stops
once three sizes in a row reach the threshold. A curve that has not reached it
by the end of the grid gets one extension toward the reference.
`Dimensionality(embedding_dims=...)` fits exactly the values given. Each random
channel split gives its own reading. `dimension_at_most` is their median and
`dimension_at_most_std` their spread. Every network's embeddings are kept by
split, size and restart. With four bits shared through 2, 4, 8 and 16 latent
dimensions the readings were 2, 4, 9 and 20. The last two came with held-out
values 12% and 28% below the training side. The mode warns when that gap passes
10%.

The mode used to count the directions that reproduced across fits at one fixed
embedding size. That report is removed with its settings
(`stability_threshold`, `degeneracy_ratio_threshold` and
`min_strength_fraction`) and its outputs (`stable_directions`,
`stable_but_degenerate_groups`, `n_stable_total` and `converged`). The regime
diagnostic read before training (`regime_x`, `regime_y`) is removed as well.
`n_splits` now counts random channel splits of X (5 by default). A call with
`y_data` or a fixed split method refuses it. In this mode `n_epochs` defaults to
500 with `patience` 50. `Model(embedding_dim=...)` is reported as ignored.

### Changed: `mode='dimensionality'` layer-normalises the hybrid critic

The new default `norm_layer='auto'` means layer normalisation in the MLP encoder
for the hybrid critic in `mode='dimensionality'` and none everywhere else. At
four latent dimensions every layer-normalised fit with $k = d$ reached the full
4 bits. The fits without it stalled near 3 bits and read a 4-D Gaussian as 5
dimensions. Layer normalisation divides out each sample's overall scale and
loses the information that scale carries. On a 6-D Gaussian carrying 3 bits it
lowered both critics' estimates by 8%. The lengths of the two vectors alone
share 0.20 bits there. A norm that only centres lost nothing on that Gaussian
and did not cure the stalls. Outside the dimensionality mode the default stays
without normalisation.

### Changed: one place for dependencies, and docs that include their originals

`pyproject.toml` now declares every dependency. `docs/requirements-docs.txt`
moved into a `docs` option, and `uv.lock` is removed: it described a project
named `neuralmi` at version 0.1.0 with an older dependency list, and no
workflow read it. Each option adds one capability: `viz` for the embedding
projections, `vision` for pretrained image encoders, `tutorials` for JupyterLab
and `benchmark-mi` (the KSG comparison in notebook 01), `docs` for the Sphinx
toolchain, and `test` for the suite together with the optional packages its
tests exercise. `dev` combines them all. The test workflow installs `.[test]`,
which also brings torchvision, so the pretrained-backbone tests now run in CI
where they used to be skipped, and the docs workflow installs `.[docs]` in one
step. The docs site gains a copy button on every code block.

The docs site keeps no copies of its own. The getting-started page includes
the README's install steps and quickstart between markers, the API reference
takes each module's member list from the module, the home page opens with the
README's wording, and a License page includes the root `LICENSE`. The README
figures come from `docs/figures/readme_figures.ipynb`, moved out of the local
archive. It also runs the README quickstart and fails if the output differs
from the one the README prints, and runs the code in `reference/ANATOMY.md`.
Its taxonomy figure drew the MI rate's X window from -L to L-1, and it now
draws the symmetric window from -L to L that the library builds.

### Changed: every mode returns the same `Results` shape

Each mode used to assemble its own result, so a field meant different things in
different modes and several combinations of settings were dropped without a
word. One pipeline now serves every mode. It expands a call into
configurations (one per combination of `sweep_grid` values other than
`run_id`), the mode's axis values (`lag`, `tau`, or a channel pair) and repeats.
It trains every network once and combines the networks of each repeat: the
identity for one network, a signed sum for a difference quantity, and one WLS
extrapolation per repeat for rigorous. Last, it aggregates the repeats. Units
are converted once, after training, and every task goes through one
dispatcher, permutation trials included. `analysis/modes.py` holds what each
mode trains and how it combines, and `analysis/assemble.py` builds the tables.

Every result carries the same fields.

- `runs` has one row per repeat, with the grid and axis keys, `run_id`
  (`split_id` for dimensionality), the repeat's value as `mi`, the component
  values of a difference quantity, and the network's diagnostics or the
  rigorous fit.
- `dataframe` is always populated, one row per configuration and axis value,
  with `config_id`, `mi_mean`, `mi_std` and `n_runs`. `mi_std` is NaN below two
  repeats, where it used to read 0.
- `mi_estimate` is set exactly when `dataframe` has one row.
- `details[config_id]` holds the structured diagnostics, with `trainings`
  listing one row per network where a repeat trains several.
- `params` holds the full resolved configuration, including `config_keys` and
  `axis_keys`.

`result.get(key)` reads a value from whichever table holds it and raises,
naming the table to read, when the answer is ambiguous.

What each mode can combine is now stated and enforced. Repeats and a
configuration grid work in every mode except `estimate` and `precision`, which
warn, run once and point to `mode='sweep'`. `mode='rigorous'` runs one full
extrapolation per repeat, and its `mi_mean` and `mi_std` are the mean and
spread of those extrapolations. `mi_error` is set only for a single repeat,
since repeats share their data and their intervals cannot be combined.
`rigorous=True` works on conditional, transfer and interaction and on every
named quantity. It raises on lag and pairwise, which are collections, and on
dimensionality and precision, whose outputs are not an MI value. A processor
parameter in the grid is honoured in every mode, by windowing inside the task
or by preparing the data once per setting and merging the parts, and a
processor key that no stream reads raises. `n_workers > 1` warns when the call
trains one network.

The old per-mode assembly got these wrong, and the refactor fixes them:

- `mode='estimate'` trained every grid combination and returned the first.
- `mode='precision'` ignored `sweep_grid`.
- `mode='rigorous'` reported the first configuration and the first repeat's
  extrapolation alone. With a processor parameter in the grid it windowed once
  at the base value and labelled the rows with the grid values, so rows marked
  `window_size=6` had trained on windows of 2.
- conditional, transfer, interaction and pairwise averaged different
  configurations into one number.
- dimensionality crashed on a grid over `embedding_dim`, and
  `Dimensionality(split_method='spatial')` ran one fit whatever `n_splits`
  said, so its stability check had nothing to compare.
- sweep kept the embeddings of its last configuration, and lag kept those of
  its last lag. Embeddings now sit under `details[config_id]['embeddings']` per
  repeat, keyed by `(lag, run_id)` or `(ch_x, ch_y, run_id)` where the mode has
  an axis.
- pairwise recorded `history_window` in `params`.
- mode='lag' on spike data reported the number of neurons as
  `n_windows_built`, and with a processor parameter in the grid it counted
  windows at the base setting.

`tests/test_contract.py` runs every mode with repeats, a grid and rigorous, and
checks that each returns this shape or fails with a message.

### Changed: permutation nulls move X in time

A permutation test now builds one null per `dataframe` row, stored under
`details[config_id]['null_distribution']` and `_raw`. The null is a list for a
configuration without an axis and a dict keyed by axis value otherwise, and
`dataframe` gains `p_value = (1 + #{null >= observed}) / (1 + n)`. A trial
reruns the mode with X, the source, moved in time. Y and W stay in place, so
Y's own history in transfer entropy and the link between Y and W in the
conditional quantities survive into the null.
`permutation_shuffle='circular'`, the default, shifts X by one random offset
with wrap-around and excludes offsets within 10% of the recording's length of
zero. `'block'` reorders contiguous blocks one window long. Both work on
windowed rows, raw series and spike times alike. Self-pairwise has no null,
since moving X moves both channels of every pair.

Fixed with it:

- The null was always in nats while the estimate was in the caller's units.
- `n_permutations` defaulted to 1 while the warning asked for at least 100.
  The default is now 10, and every run states the smallest p-value it can
  report and what the test costs.
- `permutation_test=True` with `rigorous=True` on conditional, transfer and
  interaction was skipped silently. It now raises, as `mode='rigorous'` does.
- The conditional transfer entropy null was built without `w_data`.
- dimensionality warned that no null was computed and then computed one when
  given `y_data`.

### Changed: a third stream is processed like the other two

`Processing` gains `w`, `w_params` and `w_time`, and `w` takes X's processor
when unset. `Conditional`, `Interaction` and `Transfer` keep only `w_data`, and
conditional keeps `align`. Every call with a third stream builds all the streams
on one grid, each with its own processor, parameters and clock, and
`mode='transfer'` accepts `processing=` and builds its histories over the grid's
rows. Before, `mode='transfer'` windowed W on a grid of its own and only worked
when that grid had a window of 1, and the named quantities forced W onto X's
processor and clock.

A Y or W with a processor and no parameters reads X's parameters, kept to the
keys its processor takes. `run()`'s eager windowing used to hand such a Y the
processor defaults while every other path handed it X's, and a Y with a
processor and no parameters was a validation error in some calls.

### Changed: one whitening setting, and `mi_rate(half_width=...)`

`Output(whitening='std')`, with `'zca'` and `None` as the alternatives, replaces
`spectral_whitening` and `rotated_embeddings_whitening`. The spectrum and the
rotation come from one cross-covariance SVD in float64,
`utils.cross_covariance_svd`. The spectrum used to be computed in float32.

`mi_rate`'s `W` is renamed `half_width`, since `W` names the third process
everywhere else. THEORY.md writes the half-width as $L$.

### Fixed: `mode='precision'` created and deleted spikes

Four implementations degraded the timing: the mode's own and each dataset's
`apply_noise` and `apply_precision`, with Gaussian or uniform noise and with or
without a mask. All of them now call one function,
`neural_mi/data/corruption.py::corrupt`. It leaves alone every entry that holds
no measurement (unused spike-time slots at `no_spike_value`, empty bins,
zero-padded gaps), and rounding moves a value to the centre of its bin of width
$\tau$, so neither method creates or deletes a spike.

Measured on a timing-coded spike pair, 3000 windows in which 69% of the entries
were unused slots: `'noise'` jittered those slots into spikes and took the MI
from 1.17 to -6.3 bits at $\tau = 5$ ms. After the fix it falls smoothly, to
1.13 bits at $\tau = 0.4$ s. Rounding to the nearest multiple of $\tau$ moved
spikes onto the empty value and deleted 5.7% of them at $\tau = 0.2$ s and 25%
at 0.4 s.

Fixed on the way:

- `Precision(threshold_ratio=[...])`, documented as accepting a list, was
  refused by validation.
- `mode='precision'` ignored `Split(train_indices=..., test_indices=...)`.
- The "Custom train_indices and test_indices were provided" warning fired
  whenever the library supplied a split of its own, on every precision call and
  on dimensionality's shared split. It now fires in `run()`, where the caller's
  indices arrive.

### Fixed: `use_variational=True` with the concat critic did nothing

The flag was accepted and ignored. The concat network is now wrapped, so each
pair's score is variational. Measured on correlated Gaussians at 2.00 bits: 1.87
without the layer, 1.94 with it at `beta=1024`, and 1.51 at `beta=1`.

Observed on the way and left unchanged: the hybrid critic with
`use_variational=True` learns slowly, reaching 0.66 bits after 40 epochs and
1.56 after 150, still rising, where separable with the same layer reaches 1.94.

### Changed: `save_best_model_path` saves every network a call trains

Networks overwrote each other everywhere except across one `ParameterSweep`
grid. Rigorous chunks, difference components, lags, channel pairs, splits,
processor-grid parts and the values of a named quantity all wrote to one file,
permutation trials overwrote the saved model with networks trained on moved
data, and `mode='precision'` never saved.

Every network is now saved under a name built from its labels: grid values,
`run_id`, `gamma` and `chunk`, `component`, `lag`, the channel pair, the split,
the processor setting, and a named quantity's own parameter. Each path is
recorded as `model_path` in `runs`, or in `details[config_id]['trainings']`
where a repeat trains several networks. A call that saves several warns before
it starts that this can take a lot of disk space and says how to keep one
model, and it logs the number of files and their size when it ends. A directory
as the path gets a generated file name, and a path without an extension gets
`.pt`. Permutation trials never save.

### Fixed: `sweep_grid` accepted keys that change nothing

A key no setting reads, such as a typo or a config field under its config name
(`mode` for `Split(mode=...)`), and a mode's own setting (`history_window` in
`mode='transfer'`, `n_splits` in `mode='dimensionality'`) ran every
configuration identically and labelled them as different. `run()` now refuses
both, and `output_units` too, and names the schema key for a renamed field
(`split_mode`, `split_gap_fraction`, `estimator_name`, `estimator_params`).

### Fixed: warnings pointed at the wrong line

Every `warnings.warn` hardcoded its `stacklevel`, so a warning reached through a
different call depth named the wrong frame. The trainer's warnings named a line
in `analysis/task.py`, a warning raised from a helper named the line that called
the helper, and in a notebook one pointed into IPython. Every warning now passes
`stacklevel=user_stacklevel()`, a helper in `neural_mi/logger.py` that names the
first frame outside the package. A worker process has no caller's code above the
library, so there the warning names the library's entry point for the task.
`tests/test_run.py` checks both cases and fails on a hardcoded level.

### Fixed: smaller errors found in the same pass

- The named transfer quantities documented `rigorous=True` and
  `bidirectional=True` as forwarded. `rigorous` reached `run()` as the
  `mode='rigorous'` config and was ignored with a warning, and `bidirectional`
  raised a `TypeError`. Every named quantity now takes `rigorous=` (a bool or a
  `Rigorous`), and transfer entropy takes `bidirectional=`. An iterable
  parameter and `sweep_grid` compose.
- With `Training(train_subset_size=...)` above `max_eval_samples`, the
  train-side estimate was evaluated on `max_eval_samples` rows while
  `train_eval_size` and its ceiling reported the larger number. The trainer's
  docstring also described it wrongly, as a per-epoch training subset.
- `Results.summary()` and the rigorous plot gave `fit_quality_warning` as a
  reason a fit was unreliable, although it never sets `is_reliable=False`, and
  left out two of the checks that do. The reasons shown are now exactly the four
  checks that decide it.
- `run()`'s unknown-keyword error listed six of the nine mode configs, and a
  validation error named processors `'continuous_window'` and
  `'spike_window'` that do not exist. Messages no longer mention internal names
  such as `base_params` and `processor_params_x`.
- The "defined in base_params but overridden" warning could not fire through
  `run()`. It is removed.
- Grid values given as lists come back as tuples in `runs` and `dataframe`.
- `Results.compare()` refuses a result with several repeats for the
  training-curve and extrapolation overlays, and `plot()` draws every repeat.

### Changed: the documentation and the tutorials are rebuilt

`reference/` holds seven documents, each included into the docs site through a
stub in `docs/source/`. USING.md is a task guide, PARAMETERS.md lists every
setting with its default, THEORY.md is reorganised into six parts with every
citation checked against its source, MESSAGES.md documents every warning by its
text, INTERNALS.md maps the code and says how to extend it, TESTING.md maps the
test files, and ANATOMY.md builds an estimator from scratch. They replace
CONCEPTS.md, DEVELOPERS_GUIDE.md, NEURALMI_REFERENCE.md, THEORY.md, TESTING.md
and further_reading.md at their old locations. `tests/test_docs_drift.py`
checks PARAMETERS.md against every config field, default and processor
parameter, and MESSAGES.md against every message the package emits, in both
directions.

Five tutorial notebooks, meant to be read in order, replace the twelve numbered
00 to 11 and the classical-estimator benchmark. Their markdown was checked
against their executed outputs, and their outputs carry no local paths.

The front-facing text follows one style throughout: British spelling, maths in
LaTeX, and citations as linked author-year in the text with full entries in
the reference lists. Tracking codes and descriptions of earlier behaviour are
gone from `neural_mi/` and `tests/`.

### Changed: beta now multiplies the whole relevance side of the bottleneck objective

The decoder-augmented loss read `KL - beta * MI + w_x * rec_x + w_y * rec_y`,
which puts beta on the MI term alone. The information bottleneck it implements
trades compression against everything on the relevance side at once, so the
reconstruction terms belong inside beta's bracket:

    L = KL - beta * [MI - lambda_x * rec_x - lambda_y * rec_y]

The practical difference shows up when beta moves. Under the old grouping,
raising beta to weight MI against compression also demoted reconstruction
against MI, since only one of the two terms grew. The bracket now holds its own
internal balance and beta sets one thing, how hard the objective pushes back
against the KL penalty.

That reading gives the reconstruction coefficients a scale to be read on. Each
one is measured against the MI term, so `decoder_weight`, `decoder_weight_x` and
`decoder_weight_y` become `decoder_lambda`, `decoder_lambda_x` and
`decoder_lambda_y`, and the default drops from 1.0 to 0.001. The effective
weight a reconstruction carries is `beta * lambda` when a variational encoder
supplies a KL term and `lambda` on its own otherwise, which at the default
`beta=1024` puts a lambda of 0.001 close to the old weight of 1.0. A lambda at
or above 1 warns, since it weighs reconstruction at least as heavily as the
information it is there to regularise, and that almost always means a number
carried over from the absolute scale. Negative lambdas are rejected in
validation, and enabling the decoders logs the resulting arithmetic so the
weights in play are visible in the run output.

A third constant multiplying the MI term itself would be redundant: scaling all
three by `c` and beta by `1/c` leaves the objective unchanged, so that
coefficient is pinned to 1.

`result.details['decoder_recon_loss']` carries the same coefficients the term
contributes with, so it still reads as reconstruction's share of the loss.

Also fixed on the way through: the shared weight never reached the trainer.
Both per-axis keys are present with an explicit `None` once defaults have been
applied, so the `params.get('decoder_weight_x', params.get('decoder_weight',
1.0))` fallback returned that `None` and each axis quietly took the built-in
default. Setting the shared weight alone therefore did nothing through `run()`.
Both levels are now checked for `None` by hand, and `test_decoders.py` pins the
beta, lambda and per-axis scaling against a frozen model.

### Added: the two sides of the critic can carry different encoders

One `embedding_model` and one `custom_embedding_cls` served both sides, so
spikes on X and a continuous behavioural variable on Y had to share an
architecture. The only way out was a single class that branched internally on
the channel count it was handed, which is what `DualBranchEmbedding` does today
and what any custom class had to do.

`embedding_model` still sets both sides. `embedding_model_y`,
`custom_embedding_cls_y`, `hidden_dim_y`, `n_layers_y` and `embedding_dim_y`
override it for Y alone, and leaving one unset means Y follows X, the convention
`processor_type_y` already uses. Naming a built-in for Y drops a custom class on
that side, since the two settings are alternatives.

`build_critic` resolves each side through one helper, so the `input_style`
convention, the architecture-specific kwargs (`kernel_size`, `bidirectional`,
`nhead`, `branch_cls`) and the MLP-only regularisation kwargs are all decided per
side from that side's model. Each kwarg reads the one value the caller supplied,
so two CNNs share a `kernel_size` while a CNN paired with a GRU takes the kernel
size on one side and the bidirectional flag on the other.

`embedding_dim_y` carries a condition. `critic_type='hybrid'` concatenates the
two embeddings before scoring, so its decision head now takes their combined
width and any pair of widths works. `'separable'` takes their dot product and
refuses a mismatch. `'concat'` has no separate encoders and refuses every `_y`
setting. `shared_encoder=True` with any asymmetry raises, as does
`embedding_model_y='dual_branch'`, which names an architecture for a compound
X-role input the Y role never has. `mode='dimensionality'` warns instead, since
its two sides are halves of one recording.

The check that a sequential encoder needs a windowed processor now runs per side
and names the parameter it is talking about, so `embedding_model_y='gru'` against
a static Y is caught the same way X's has always been.

Also fixed on the way through: `build_critic` reads `custom_embedding_cls` from
`embedding_params` when the argument is not passed, so rebuilding a saved run
through `embeddings_io` recovers the class instead of silently falling back to
the default.

### Added: `mi_rate` sweeps either of its two windows

`h` was sweepable and `W` was not, which is the wrong way round if you can only
have one. Both windows change the answer, and measured exactly on a
shared-latent Gaussian they bias it in opposite directions: at `h=1`, sweeping
`W` flattens from `W=10` onward and sits 7.9% above the true rate, while at
`W=1`, sweeping `h` flattens from `h=5` and sits 7.2% below it. Each curve looks
converged. Only the joint limit is right, so checking both is the work, and the
axis that could not sweep was the one that had to be checked by hand.

Either may now be an iterable and the sweep runs over that one while the other
stays fixed and is recorded. Both as iterables raises, naming the workflow:
sweep one, fix it past its knee, then sweep the other. A grid over both costs
`len(h) * len(W)` training runs for the same conclusion.

### Changed: `THEORY.md` sections 6 to 8 rewritten, with citations

The sections covering what a reported number is per, the temporal quantities,
and interaction information are rewritten, and each now carries a reference
block. Substantive additions: monotonicity and extensivity separated as claims
that license different things, with extensivity stated as the asymptotic one;
the block-MI offset identified as the subextensive part and distinguished from
the excess entropy it resembles; the dependence timescale read off an `h` sweep
instead of imported from an autocorrelation or a Fraser-Swinney minimum; the
growth law of predictive information given as the finding Bialek, Nemenman and
Tishby were after; the directed-information decomposition written out as the
chain rule it is, with Amblard and Michel's result that it stops holding once a
third process enters the conditioning set; and interaction information's net
character, the sign convention that differs between McGill and Bell, and why
the underdetermination of PID keeps it out of the library.

Three corrections. Instantaneous exchange inherits the amplification fragility
whenever it is small relative to its components, measured at amplification 25
returning an impossible negative on a purely lagged system, so the section no
longer exempts it. The amplification factor's two-term form takes the absolute
value of the difference, matching the implementation. And the unconditioned
quantities are five, not four.

Massey's conservation law is marked as the limit it is. The other two identities
hold at any finite history length, verified to about 1e-14 on the oracle, while
Massey's is off 15% at `W=h=1` and reaches machine precision by `W=h=20`.

### Changed: `excess_entropy` is `predictive_information`, with one window length

$I(X_{past}; X_{fut})$ at a finite history is predictive information. Excess
entropy is its $k \to \infty$ limit, a property of the process rather than of a
window length, so a function returning one number at one $k$ cannot be it.

`predictive_information(x_data, k, ...)` takes a single `k` that sets both
windows, since the two are equal by definition. Excess entropy is read off a
`k`-sweep: a plateau is the limit, and a curve that keeps climbing says the
process has no finite excess entropy and that its growth law is the result. No
function estimates the limit directly. It would have to decide whether the curve
has converged and what to return when it never does, and both are judgments
about the data that belong to the person reading the sweep.

`cross_predictive_information(x_data, y_data, k, ...)` follows the same shape,
one process's past against the other's future at matching lengths. The name is
descriptive; the literature calls the cross-process form predictive information
too.

`active_information_storage` keeps `future_k=1`, which is its definition.

### Added: every quantity records what it was built from

The `quantities.py` wrappers build their offset arrays and hand `run()` the
finished tensors, so `k`, `W`, `h` and `stride` ended at that boundary. A
returned `Results` from `mi_rate(h=3, W=7)` carried no `W`, no `h` and no
`stride`, and a saved result said nothing about what had been estimated.

Both funnels these wrappers return through now carry the construction: a swept
axis is already a dataframe column, and `_record` stamps `params` with the
parameters held fixed. `mi_rate(h=[1,2], W=5)` comes back with `sweep_var='h'`
alongside `W=5` and `stride=1`. `mode='transfer'` records `history_window` the
way `mode='precision'` already records `tau_grid`.

### Fixed: `permutation_test` on `mode='dimensionality'`, `n_splits` below 1, and a second warning that could not fire

Auditing `MESSAGES.md` against the code turned up a pattern: a setting that a
mode cannot honour was sometimes accepted, dropped, and never mentioned.

`permutation_test=True` with `mode='dimensionality'` built no null distribution
and said nothing. That mode reports a count of cross-run-stable directions
instead of one MI value, so there is no statistic for a null to sit under; its
own control is the stability threshold, which a direction has to survive
independent fits to pass. It warns now. The refusal raised for
`mode='rigorous'`/`'precision'` made it worse by listing `'dimensionality'`
among the modes that do support permutation testing, sending callers out of a
clear error and into the silent no-op. That name is gone from the list.
Measured coverage: `estimate`, `sweep`, `lag`, `conditional`, `transfer`,
`interaction` and cross-pairwise all produce a null; `rigorous` and `precision`
raise; `dimensionality` and self-pairwise warn.

`Dimensionality(n_splits=0)` (or any value below 1) ran to completion. No split
trained, `mi_estimate` came back `None`, and the only trace was two downstream
warnings, one of which blamed a missing `y_data` that this mode does not take.
`n_splits` is now validated where it is passed.

With that validated, `dimensionality.py`'s `return_embeddings=True but no
embeddings were found in the split results` became unreachable, which is what
its wording had been hiding. The mode sets `return_embeddings=True` on every
split itself, extraction inside a split always succeeds (even a concat critic
returns flattened inputs from `get_embeddings`), and `all_results` is now never
empty. It is an internal invariant error instead of a warning, and its
`MESSAGES.md` entry is gone. `mode='dimensionality'` returns
`embeddings_x`/`embeddings_y` with no `y_data` at all, measured, which is why
the old "check that `y_data` was provided" advice never applied.

### Fixed: `return_embeddings` was silently ignored by `mode='pairwise'`, and a warning that could not fire

`Output(return_embeddings=True)` is honoured by `estimate`, `dimensionality`,
`conditional`, `transfer` and `interaction`. `pairwise` accepted it, returned no
embedding keys, and said nothing. It was worse than inert: the flag reached
every channel pair's own training task, which extracted embeddings with a full
forward pass over all samples, on every pair of every run, and then dropped them
when the pair's summary row was built.

`run_pairwise_mi` now reports the flag and drops it before the pairs run, so the
work is never done. The message says why there is nothing to return (one model
per pair, and the rows that come back are summaries) and points at
`mode='estimate'` on the pair you care about. `return_rotated_embeddings`,
`return_rotation_matrices` and `track_embeddings` are handled the same way.

Separately, `task.py` carried `return_embeddings=True but y_data is None.
Skipping embedding extraction.`, which cannot fire: `run()` accepts
`y_data=None` only for `dimensionality` and `pairwise`, both of which build
their own second side before training, and a model that scores pairs cannot have
trained without one. Its advice had also been copied into `MESSAGES.md` against
a *different* message, `no embeddings were found in the split results`, which
sent readers after a parameter that `mode='dimensionality'` does not take: that
mode makes its two sides from X's own channels and returns embeddings with no
`y_data` at all, measured. The dead branch is now an internal invariant error
instead of a warning, and both `MESSAGES.md` entries are corrected.

### Note: the windowing and alignment work, in the order it happened

This block of entries is one connected effort, and reading it newest-first
hides the order, so here it is forwards. It began with a question about
`block_mi`: `step_size` is a documented parameter, so why did passing it to a
quantity wrapper change nothing. The answer was that the offset-built
quantities never had a step at all, and that the step convention itself had two
implementations that disagreed.

Pulling on that gave, in order: a fix to the step convention so both windowing
routes read it the same way; `processing=` accepted on the offset family, which
until then rejected it; a `stride` argument, which is the step those quantities
were missing; an experiment to find out whether overlap is worth anything,
since `stride` and `step_size` both control it; the window-width correction
that the experiment's window counts exposed; then the alignment rebuild, which
replaced three windowing implementations with two and made one, two or three
streams the same code path; and finally the merge of `create_bundle` into
`create_dataset`, whose audit turned up two time-vector bugs.

The documentation rebuild (ten notebooks in `tutorials_new/`, the reference
split into four documents) ran alongside it and is the last entry in the block.

### Fixed: the reslice route ignored time vectors, and `mode='precision'` dropped them

Two paths build windows. The eager route reads a stream's timestamps, so
`window_size=1.0` is one second. The reslice route (`shift_windows`, the cheap
`unfold` mechanism) took its period from `sample_rate` alone, so a stream given
`x_time` and no `sample_rate` was windowed in raw sample units instead. Through
the public API, X at 100 Hz and Y at 25 Hz, both timestamped, with
`window_size=1.0`, produced `(1500, 1, 1)`: windows one sample wide, and both
streams truncated to a common raw sample count instead of a common duration.
The eager route on the same input gives widths of 100 and 25 over 60 windows.
Since `shift_windows` defaults to `True` for a regular-grid pair, the reslice
route is the one that ran.

`stream_period()` now derives the period from a time vector when the clock is
regular, and the route declines when it cannot serve the stream honestly: an
irregular clock has no single period to convert a window size with, and clocks
that start at different times cannot be lined up by sample number. Declining
routes the pairing to the eager path, which checks each window's coverage
against the timestamps and starts the grid at the latest start among the
streams. Both cases log why.

Separately, `run_precision_analysis`'s eager fallback never passed
`x_time`/`y_time` on to `create_dataset`, so a timestamped 25 Hz pair built
1999 windows one sample wide under `mode='precision'` and 80 windows 25 samples
wide under every other mode.

Both are pinned by tests that were confirmed to fail with the fix reverted:
`TestTheTwoRoutesReadTheSameClock` in `tests/test_shift_windowing.py` and
`test_precision_windows_on_the_timestamps_like_every_other_mode` in
`tests/test_precision.py`.

### Changed: `create_dataset` builds any number of streams, and `create_bundle` is retired

`create_bundle` was added to put three streams on one grid, and it left the
library with two factories whose jobs overlapped. Measured against each other,
`create_bundle` was missing three of `create_dataset`'s checks: the guard that
catches a string passed as data, the warning when a spike stream meets a
regular-grid stream with no shared time unit, and the convention that a stream
with no processor type of its own follows the first stream's.

There is one factory now. `create_dataset` accepts either the two-argument form
(`x_data`, `y_data`, `processor_type_x`, and the rest) or a mapping of named
streams, and both normalise into one ordered mapping and one build path. Two
streams named x and y return `PairedTemporalDataset`/`PairedDataset` exactly as
before; three or more return `StreamBundle`/`AlignedStaticStreams`. The three
checks now run for every shape, and a `step_size` conflict between streams is
reported the way a `window_size` conflict already was.

`run()` builds x, y and w through one call with no branch,
`quantities.py::_grid_rows` uses the same call, and `create_bundle` is gone as a
name. Verified on the circular hippocampal session: the three-stream build
still gives 1754 windows for spikes `(1754, 92, 10)`, position `(1754, 1, 40)`
and direction `(1754, 1, 2)`, 66% retention, grid starting at 23.3 s.

### Changed: the embedding width is `embedding_dim` everywhere

`embedding_dim` was the public name in `Model(...)` and `embed_dim` the
constructor name inside every embedding, critic and decoder, so a custom class
written against the documented name failed at construction and the two names
appeared side by side in the same call chain. There are no users to break, so
the internal name follows the public one: 134 occurrences in the library and
126 in the tests. No alias is kept, since keeping one would preserve exactly
the ambiguity this removes.

### Added: every leg of a difference quantity draws the same shift

A quantity defined as a subtraction trains one run per term, and those runs
carry different task seeds by design. Per-epoch shifts were drawn from the
global random stream, so each leg looked at a different stretch of the
recording at every epoch, and subtracting estimates taken on different data
added between-chunk variance to a residual that is already a small difference
of large numbers.

`Trainer.train` now takes `shift_seed` and draws every shift from a generator
seeded with it, derived from the run's base seed instead of the per-task one.
Every leg lands on the same shift at the same epoch. No coordination between
runs is needed, since each one rebuilds the same generator.

`shift_time` also reaches `mode='conditional'` and `mode='interaction'`
generally now, through `_SHIFT_TIME_SAFE_MODES`, instead of the spike-pair
sub-case it was limited to.

### Changed: one alignment layer, for one, two or three streams

Alignment was written pairwise and extended to three streams by bolting a third
on. `create_dataset` aligned X against Y; a conditioning variable W was built in
its own call, deriving its own grid whose origin is the latest start among
*that call's* streams, so it could sit a fraction of a window away from the pair
it conditions and share no window times with it at all. `run.py` then carried
`_align_conditioning_windows`, 96 lines that reconciled the two grids after the
fact by length. Three separate windowing implementations existed: the eager
`WindowManager` grid, the reslice route, and that reconciliation.

The alignment is now written over a collection. `AlignedStreams` holds any
number of named streams on one grid and performs two folds: the grid starts at
`max(start)` over every stream's extent, and a window survives where
`logical_and.reduce` over every stream's validity mask says all of them have
data. `StreamBundle` adds the pair accessors, `AlignedStaticStreams` is the
pre-processed counterpart, and `_NamedStreams` carries `stream(name)` and
`stream_names` for all of them. `PairedTemporalDataset` and `PairedDataset`
survive as two-stream constructors over those classes, so every existing caller
and every `isinstance` check keeps working, and the reconciliation is deleted.

The shift side got the same treatment. `BundleShifter` re-tiles any number of
named streams together in real time, truncating them to a common duration
before it starts, and `PairedWindowShifter` and `DualBranchWindowShifter` are
now constructors over it with no logic of their own. `stream_spec` describes one
stream, `_build_shifted_dataset` is the shared tail every builder ends in, and
`SHIFT_PACK_CONCAT`/`SHIFT_PACK_SECOND`/`SHIFT_PACK_FIRST`/`SHIFT_PACK_DUAL_BRANCH`
name how windowed streams become the estimator's two roles. Where a categorical
stream meets a continuous one, `categorical_to_channel_layout` lays it back onto
a channel axis, and the eager route calls the same function, so the two cannot
drift apart.

Two windowing implementations remain, on purpose. The eager grid and the
reslice route are not redundant: re-tiling 200k samples at `window_size=100`
costs 24 ms eagerly and 0.002 ms by reslice, since `unfold` returns a view.
That is the per-epoch cost when shifting is on, which is why both routes exist.
Parity tests hold them to the same output, and checking that parity is how the
time-vector bug above was found.

`run.py` loses 201 lines and gains 98 across this work.

### Verified: overlapping windows do not buy accuracy

`stride` and `step_size` both control how much neighbouring rows overlap, and
the library had no measured answer for what overlap is worth. More rows look
like more data and are mostly near-duplicates, and the InfoNCE ceiling
`log2(K)` counts rows without knowing how many are near copies.

Measured on the shared-latent Gaussian with the evaluation group size held
fixed across arms, so the ceiling does not move with the row count. At
`window_size=10` (exact 2.9604 bits, ceiling 9.64), disjoint windows give
3.1437 ± 0.3075, half-overlap 3.2256 ± 0.4354, dense 3.2873 ± 0.1584. At
`window_size=20` (exact 5.5360, ceiling 8.64): 4.7472 ± 0.5017, 4.8493 ± 0.5024,
4.8112 ± 0.3721. Overlap moves the estimate up, away from the exact value where
the estimate already sits high and no closer where it sits low, so it buys no
accuracy. It does cut the spread, and `shift_windows` cuts it about as much
while adding rows to neither side: with shifting on, the three arms at
`window_size=10` come back at 2.8232 ± 0.2040, 3.0417 ± 0.2625, 3.0979 ± 0.1976.

The practical reading is that overlap is a variance tool whose benefit is
largely redundant with shifting, and that it inflates an estimate that is
already biased high. `MATCHED_CEILING_FINDINGS.md` holds the full grid.

### Added: `stride` on the eight offset-built quantities

`block_mi` tiles a recording and slides the tiles with `step_size`. Every
offset-built quantity does the opposite and could not be changed: `unfold(0,
size, 1)`, stride 1, so every valid time position becomes a row. Active
information storage at `k=5` on `T=1200` returns 1195 rows, and adjacent rows
share four of their five lags. Stride 1 is the densest possible sampling and the
worst case for near-duplicate adjacency, which is what inflates a random split
and what overstates the `log2(K)` ceiling.

`stride: int = 1` is now on all eight (`active_information_storage`,
`excess_entropy`, `cross_predictive_information`, `transfer_entropy`,
`conditional_transfer_entropy`, `mi_rate`, `instantaneous_exchange`,
`directed_information_rate`), on `build_offset_arrays`, and on `Transfer`.
`leak_check_step` carries the real stride instead of a hardcoded 1, so the
blocked-split leakage check sees the geometry that was actually built.

It is deliberately a separate name from `step_size`. `step_size` reads any value
below 1 as a fraction of `window_size`, and these quantities have no single
window length for a fraction to refer to: `cross_predictive_information` has
`past_k` and `future_k`, `mi_rate` has `h` and `W`. `validate_stride` therefore
takes whole samples only and refuses a fractional value with a message saying
why. Every quantity is bit-identical at `stride=1` to the values recorded before
the change.

### Added: the offset-built quantities accept `processing=`

These quantities build their offset arrays first and call `run()` afterwards,
so a `processing=` argument arrived after the rows already existed and
described a windowing of the rows themselves instead of the recording they came
from. There was no way to say "window this at 1 s, then build lags over the
windows", which is the only route raw timestamped data has into the family.

`_grid_rows` now builds the streams into rows first, through `create_dataset`
with `validate_windows=False`, and hands those rows to the offset builder.
Validation is off on purpose. Dropping windows compacts the row axis and
destroys the uniform spacing offsets depend on: a 40 s gap in a 1 s grid turns
the steps into `{1.0, 41.0}`, and an offset of five rows then means five seconds
in one place and forty-five in another. Keeping every row leaves the gap visible
to the coverage warnings instead of silently corrupting a lag. All three streams
of `conditional_transfer_entropy` go onto one grid in one call.

`offsets.py` gained `as_rows` and `slice_lags`, and its builders work on
`(N, C, w)` rows instead of flat `(T, C)` arrays.

### Fixed: a fractional `step_size` never reached the reslice route

`step_size` below 1 means a fraction of `window_size`, at or above 1 it is
absolute, and `None` means one whole window. That rule lived in the eager
`WindowManager` only. The reslice route read the raw number, so
`step_size=0.25` asked for 75% overlap on one route and for a quarter-sample
step on the other, and which one you got depended on whether `shift_windows`
was on.

`resolve_step_size(window_size, step_size)` is now the single definition, called
by both, so the convention is stated once. The ambiguity warning that
`WindowManager` already emitted when `window_size` is below 1 and `step_size`
falls in `(0, 1)` is unchanged and still the right guard: seconds make both
readings ordinary, and only naming the applied step tells the caller which one
they got.

### Changed: a continuous window is `window_size` slots wide, and a measured clock rounds to whole slots

A continuous processor built `window_size + 1` time slots, carrying one extra
interpolation slot. The consequence was that touching windows shared a sample:
windows at 0 and 100 with `window_size=100` both held sample 100. That put a
duplicate sample on either side of a random split, and it made
`min_coverage_fraction >= 0.95` unsatisfiable on clean, gapless data, which
raised `ValueError: No valid windows` on a recording with nothing wrong with it.

The `+1` is gone. A window of 100 samples is 100 slots, window 0 ends at sample
99 and window 1 starts at 100, and `min_coverage_fraction=0.95` on a clean 30 Hz
recording now keeps 100 of 100 windows. Widths move by one for continuous data,
so numbers recorded against the old behaviour do not carry over. This
supersedes the description in "Added: `x_window_width` / `y_window_width` on the
paired datasets" above, which documented the `w + 1` behaviour as current.

Slot counting was separately wrong on a measured clock. The count was computed
by ceiling, so a 30 Hz recording whose period comes back as 0.03333... gave 31
slots for a one-second window. `slots_in_window(window_size, unit)` now rounds
to the nearest whole count when the ratio is within a relative tolerance of an
integer and ceilings otherwise, and is used at all three sites: continuous,
categorical, and binned spike. A 1 s window on a 30 Hz clock is 30 slots.

### Changed: the tutorials and the reference documentation are rebuilt

The tutorial series is rebuilt as ten notebooks in `tutorials_new/`, numbered
01 to 10: 01 to 07 are a course read in order, 08 to 10 are reference. The
organising idea is that a number is a claim, and a claim needs a quantity with
units, a validation against a known value, a control that could have refuted it,
and a spread. Spread is three separate things: variance across seeds, the bias
`mode='rigorous'` extrapolates, and `amplification_factor`, which is a warning
about difference quantities and not an error estimate. Each notebook's committed
default is the scientifically correct configuration, as light as correctness
allows, with a comment saying what to reduce for a quick pass and what the
reduced run stops being able to show.

The single reference document is split into four in `reference/`: `THEORY.md`
for why the estimator behaves as it does, `USING.md` for the API and the
parameters, `MESSAGES.md` keyed by the text of each warning the library emits,
and `INTERNALS.md` for the mechanisms a contributor needs. `INTERNALS.md` had
eight claims that no longer matched the code and they are corrected.

The library's own comments were audited in the same pass: no prior-API
narrative, no task-tracking codes left in shipped code, and the house style
applied throughout.

### Added: difference quantities report their own spread

A quantity defined as a subtraction ran each component once per `run_id`,
averaged the components, and subtracted the averages. That gave a better point
estimate and no variance, so the one number that says whether a difference is
resolved was unavailable through the library: you had to loop by hand and
recombine.

The components are now paired run by run and the quantity formed from each
pair. No existing number moves, because `mean(a) - mean(b)` and `mean(a - b)`
are the same for equal-length lists, and `mi_estimate_std` is now reported
alongside the estimate. It is `None` below two runs, which distinguishes "no
spread measured" from "a spread of zero". `combined_spread` in
`analysis/sweep.py` composes it, and the three-term case (interaction
information) pairs all three components.

Measured on the shared-latent Gaussian: conditional transfer entropy comes back
at 0.061 with a spread of 0.058, so neither its size nor its sign survives that
measurement. That reading was not available from one call before.

### Fixed: `sweep_grid` is no longer silently dropped on a quantity that sweeps its own parameter

`block_mi(x, y, window_size=[2, 5], sweep_grid={'run_id': [0, 1, 2]})` built its
own task list for the window values and discarded the grid. One run per point,
and because a missing spread is filled with zero, it reported `mi_std = 0.0` —
indistinguishable from three runs that agreed exactly. The same shape affected
all nine wrappers that accept an iterable for their own parameter.

Those now raise, and the message names both working routes: a scalar parameter
with `sweep_grid={'run_id': range(n)}` for repeats, or `run(mode='sweep')` with
both axes in one grid to sweep and repeat together.

### Added: a warning when `step_size` could mean a fraction or a duration

`step_size` below 1 has always meant a fraction of `window_size`, which keeps
`step_size=0.25` at 75% overlap whatever the window is. That rule is
unambiguous while windows are counted in samples, since a sample step is never
below 1. Windows measured in seconds break the assumption, because sub-second
windows and sub-second steps are both ordinary there, and the same number then
reads either way. `window_size=0.5, step_size=0.5` looks like a request for
touching windows and silently produces a 0.25 s step at 50% overlap, which
inflates the window count and puts near-duplicate windows on both sides of a
random split.

`WindowManager` now warns when `window_size` is below 1 and `step_size` falls
in `(0, 1)`, naming the step that was applied, the resulting overlap, and how
to ask for the absolute step instead. It also says when the absolute step is
unreachable, which happens whenever it is wider than the window and still below
1. The warning fires once per `(window_size, step_size)` pair per process, and
behaviour is unchanged. `NEURALMI_REFERENCE.md` gains the full table and
`WARNINGS.md` the message entry.

### Added: the shared latent and the per-channel SNR on `SharedLatentGaussian`

The oracle built its data as a projection of one AR(1) latent plus observation
noise, then returned only the sum, so nothing downstream could separate the two
or say how much latent any given channel carried. Plotting a channel meant
picking one blind, and the projections are random enough that channels of one
process differ by two orders of magnitude in signal variance.

`sample(..., return_latents=True)` now returns `(data, latent)` with the latent
of shape `(T, d)`, and `snr(name)` returns the ratio of latent-driven variance
to observation-noise variance for every channel of a process. The noise-free
part of a process is `latent @ oracle.proj[name].T`, so the decomposition is
recoverable from what is already public. `generate_shared_latent_gaussian`
takes the same keyword and appends the latent as a third element. Both defaults
are unchanged, so no existing call is affected.

### Added: `x_window_width` / `y_window_width` on the paired datasets

`window_size=w` does not always build `w` slots, and nothing exposed what was
actually built. A continuous processor builds `w + 1` time slots, carrying one
interpolation slot; a categorical processor builds `w`, which is why
`conditional.py` reconciles the two with a tolerance of one; a spike processor
builds `max_spikes_per_window` spike slots, which is not a time axis at all.
Answering "how wide is a window here" meant indexing the dataset and inspecting a
tensor.

`PairedTemporalDataset` and `PairedDataset` now both carry `x_window_width` and
`y_window_width`, alongside the `x_data` / `y_data` properties they already had,
so a caller reads the width the same way whichever class they were handed. The
two sides are reported separately because they legitimately differ: a spike and
continuous pair at `window_size=1.0` gives 6 and 2. `y_window_width` is `None`
when there is no Y.

### Changed: `create_dataset` names the parameter when it is handed a string

`create_dataset`'s second positional argument is `y_data`, so the
natural-looking `create_dataset(x, 'continuous', {...})` passed the processor
type as data and raised `Data must be a list, numpy array, or torch.Tensor, got
<class 'str'>` from inside `StaticDataset`, naming neither the argument nor the
mistake. A string is never valid data on either side, so it is now caught where
the parameter names are known, and the message says which parameter received it
and gives the keyword form that works.

### Fixed: `generate_lagged_pair` documented its sign convention backwards

The Returns block said the MI at the peak is "between `x[t + lag]` and `y[t]`",
which is the opposite of what the generator builds and of what its own `lag`
parameter says. Y trails X, so the dependence sits at `x[t - lag]` for a given
`y[t]`, equivalently between `x[t]` and `y[t + lag]`, and `mode='lag'` reports
the peak at `+lag`. Documentation only: the generator was always correct and
`test_cross_correlation_peaks_at_the_requested_lag` already pinned it.

### Fixed: three-way quantities aligned X and W by truncation, which could misalign them

`mode='conditional'` and `mode='interaction'` concatenate the windowed X and the
conditioning variable W along the channel axis, so the two must line up window
for window. They were built by different criteria and reconciled afterwards by
length.

**Window validity is decided per pair.** X's windows are the ones where X and Y
are both valid. W was built paired with Y, so its windows were the ones where W
and Y are both valid. Those two sets coincide only when X and W impose
comparable constraints, and diverge when they do not: a continuous X carrying
`min_coverage_fraction=0.9` against a categorical W carrying no such rule
differed by **1501 windows out of 3331** on a hippocampal recording, which
raised.

**Worse, a small divergence was absorbed silently.** A difference of one window
was resolved by truncating all three to the shared first `min_n`, on the stated
assumption that the odd window sits at a boundary. Measured on a spike X with a
categorical W, the extra window sat at index **2730 of 3332**, 82% through the
recording, so every window after it shifted by one and **601 of 3331 pairs (18%)
referred to different times**. The estimate was computed on partly scrambled
data and reported without qualification.

`run()` now intersects the two pairings' retained **window times** and subsets X,
Y and W to the windows all three share. Being the three-way criterion rather than
a two-way approximation, it is also the only formulation that can *shrink X and
Y*, which is what is required whenever W is the binding constraint. That case
warns, since it changes what the estimate covers.

Unaffected: everything on the raw-deferred path, which concatenates X and W
before windowing and so makes one validity decision for both. That is the
default for regular-grid X with regular-grid W, and for spike X with spike W.

The engine-level trim in `conditional.py`/`interaction.py` remains for callers
who pass raw tensors to those functions directly, where no window times exist to
align on, but its warning no longer claims the difference is a boundary artifact.


### Fixed: `mode='interaction'` did not re-lay-out a categorical W

`mode='conditional'` folds a categorical conditioning variable onto X's
window-size axis before concatenating; `mode='interaction'` handled only the
collapsed size-1 case, by broadcasting. A `'full_trajectory'` categorical W
therefore reached the concatenation with a window axis of 2 against X's 21 and
raised `x_data and w_data must have the same window size`. Both modes now share
the same re-layout.


### Added: `transfer_entropy`

`conditional_transfer_entropy` had a named wrapper and the quantity it
conditions did not, so plain transfer entropy was the one item in the taxonomy
reachable only as `nmi.run(x, y, mode='transfer', transfer=Transfer(history_window=k))`.
A notebook showing "here is TE, now here is TE controlling for W" had to change
API level between the two lines.

```python
te = nmi.transfer_entropy(x, y, history_window=8)
sweep = nmi.transfer_entropy(x, y, history_window=[2, 4, 8, 16], n_workers=4)
```

Same shape as every other quantity wrapper: an iterable length parameter sweeps
in parallel and returns a `Results` shaped like `mode='sweep'`. It reuses
`conditional_transfer_entropy`'s dispatch target unchanged, passing `w_data=None`,
since the plain and conditioned quantities are the same call with and without W.

**Read the components.** TE is a difference of two separately-trained estimates,
and `details['amplification_factor']` reports how much larger they are than the
result. Amplification is a property of the decomposition; whether the answer is
*measurable* is a separate question that only repeats settle. Measured on Allen
Brain Observatory recordings, TE between two visual areas gave +0.098, +0.093,
+0.103 and -0.051 across four seeds: a mean smaller than its own spread, at an
amplification of 17. Estimate across seeds and compare the mean with the spread
before reporting a value.


### Fixed: `mode='interaction'` and `mode='conditional'` never windowed `w_data`

The natural three-population call raised a shape error:

```python
nmi.interaction_information(x, y, w, processing=nmi.Processing(
    x='continuous', x_params={'window_size': 10, 'step_size': 10}, ...))
# ValueError: x_data, y_data, and w_data must have the same number of samples.
# Got shapes (600, 8, 11), (600, 8, 11), (6000, 8, 1)
```

X and Y went through the processor and W did not. Both modes treated a
`w_processor_type` of `None` as "W is already processed", which is right when
the caller passed a windowed 3-D W and wrong whenever X is being processed, W
then being a raw 2-D array needing exactly the treatment X is getting.

There was no workaround through the wrapper: `interaction_information` builds
`Interaction(w_data=...)` itself, so passing `interaction=` alongside it is a
duplicate-keyword `TypeError`. Only the `nmi.run()` form could state
`w_processor_type` explicitly.

At `window_size=1` it was worse than an error. X becomes `(T, C, 2)` and W stays
`(T, C, 1)`, mismatched by one sample and one window slot, both inside
`interaction.py`'s trim tolerances. The call returned a number, with warnings
attributing the mismatch to a boundary-coverage difference between processor
types rather than to W having skipped the processor.

**W now inherits X's processor when it declares none of its own**, which is what
`run_interaction_information`'s own docstring already promised for
`w_processor_type=None`, a promise its deferred path kept and the other did not.
The resolution happens once, before the `_defer_*` predicates are computed, so
the natural call now lands on the same already-tested deferred route an explicit
`w_processor_type` would have reached. A pre-processed 3-D W and the
no-processor fast path are untouched. Pass `w_processor_type` to override.

`mode='transfer'` was never affected: it requires raw 2-D for all three inputs
and raises a specific error otherwise.


### Fixed: the `n_workers > 1` reproducibility warning was false

`run()` warned on every parallel call with a seed:

> Reproducibility with random_seed is not guaranteed with n_workers > 1.

`analysis/task.py::run_training_task` re-seeds `random`, `numpy` and `torch`
inside each worker from `random_seed` plus a deterministic per-task key, so
worker count and scheduling order cannot affect the result. Measured
bit-identical at `n_workers=1` and `n_workers=3` for the shared task path
(0.5238701614 either way), for `mode='dimensionality'`'s per-split dispatch
(spectrum and `n_stable_total` both identical) and for `mode='pairwise'`'s
per-pair dispatch (4.137781503972969 either way).

The warning survived because every test in `test_reproducibility.py` pinned
`n_workers=1`, so the suite only ever checked the case the warning declared
safe. Its cost was concrete: it fires hardest on the repeat-heavy
`sweep_grid={'run_id': range(n)}` runs that the amplification warning recommends
for reducing component noise, pushing callers onto serial execution to protect a
property they already had.

Removed, with the guarantee stated on `run()`'s `seed` parameter instead, and
covered by tests across all three dispatch paths.


### Fixed: `mode='lag'` silently returned unshifted data

`nmi.run(x, y, mode='lag', lag=Lag(...))` on raw arrays, with no `processing=`,
reported a flat lag profile. `utils._shift_data` dispatched on
`y_processor_type` and fell through to `return data` unchanged when it was
`None`, which is exactly the case for pre-processed input. Every lag in the grid
therefore evaluated the same unshifted pair. On a generator with a known lag the
profile sat flat at ~0.10 where a manual shift peaked at 1.042.

`_shift_data` now resolves the unit of shift from the array's own
dimensionality when no processor type is given, slices along axis 0 so 1-D input
no longer raises, and **raises instead of falling through** on an unrecognised
type. Returning data unshifted reports a lag analysis that never applied a lag,
which is worse than an error.

The test that should have caught it asserted only the shape of the returned
DataFrame. It now asserts the recovered lag, with and without `processing=`.


### Fixed: `apply_augmentations` silently ignored unrecognised keys

A misspelled or unsupported augmentation key was dropped without comment, so a
run configured with an augmentation that never applied looked exactly like one
where it did. Unrecognised keys now warn and name themselves.


### Changed: every MI value in a result is in `output_units`

`result.dataframe['mi_mean']` was converted to bits while
`result.details['raw_results'][...]['train_mi']` stayed in nats, so two numbers
describing the same run differed by a factor of 1.4427 depending on which the
caller happened to read. The same applied to `test_mi_history` and
`train_mi_history`, which stayed in nats inside `raw_results` for every mode.

`_convert_mi_units` now handles ndarray values and list-valued history keys, and
is applied to `raw_results` on all three branches and to `mode='pairwise'`,
which previously converted its matrix by hand. One conversion helper, applied
everywhere, so any MI a caller reads is in the units they asked for.


### Changed: `Results` reads the same way across modes

Whichever mode was run, the result should be readable the same way, while
accepting that not every mode yields a single scalar.

- **`Results.get(key, default=None)`** for reading `details` without a
  `KeyError` on modes that do not populate a key.
- **A per-mode contract table** in the `Results` docstring: what `mi_estimate`
  means for each mode, whether a `dataframe` is populated, and which `details`
  keys to expect.
- **Canonical column names.** `mode='lag'` wrote `n_windows` where every other
  mode wrote `n_windows_built`. `mode='pairwise'` and `mode='precision'`
  discarded `test_mi`, `test_mi_std` and `eval_size` entirely, so a caller could
  not check saturation on either. `_RESULT_COLS` gained `n_windows_built`,
  `n_windows_retained`, `raw_train_mi`, `train_mi_std`, `test_mi_std`,
  `test_mi_mean` and `eval_size`, so `plot()` does not mistake any of them for a
  sweep axis.
- **`quantities.py`'s sweep path returns a `Results`**, shaped like
  `mode='sweep'`, instead of a bare DataFrame, so a swept quantity and a swept
  `run()` are read and plotted identically. Its headline column is `mi_mean`,
  matching `mode='sweep'`.


### Changed: every generator takes `seed: int = 0`

Four generators had no `seed` at all (`generate_correlated_gaussians`,
`generate_nonlinear_from_latent`, `generate_windowed_oscillatory`,
`generate_windowed_multichannel`) and the six that did split between two
conventions, `seed=0` in four and `Optional[int] = None` in two. All ten now
take `seed: int = 0`. Reproducible by default is the right default for fixtures
whose purpose is a checkable answer.

`generate_nonlinear_from_latent` needed more than a parameter: it draws from
numpy and from torch, since it builds two randomly-initialised MLPs and
`nn.Linear` reads the global torch RNG. A context manager seeds that
construction and restores the previous state, so seeding a generator does not
perturb the caller's own stream.

Along the way this surfaced that `test_estimator_accuracy_on_known_data[smile]`
had been passing on a single lucky draw. SMILE returns NaN on every draw tried
through the test's hand-built `Trainer` scaffolding, while remaining stable
through `nmi.run()` (8 of 8 draws, 1.81 to 1.88 against a truth of 2.0). The
test now runs through `nmi.run()`, since it is named for accuracy and should
measure accuracy through the path the library uses. SMILE is the less
numerically robust of the two estimators: InfoNCE's softmax is bounded by
construction and SMILE's clipped density ratio is not.


### Added: `embedding_model='deepsets'`

A permutation-invariant encoder for spike windows. A shared network is applied
to each spike time, summed over the slots that hold a spike using an explicit
occupancy mask, and mapped through a second network:

    embedding = rho( sum_j mask_j * phi(t_j) )

Padding is excluded by the mask rather than by relying on the sentinel being
zero, and the result does not depend on the order spikes appear in. The
aggregation is a sum, so a window's spike count still reaches the embedding.
The sentinel is read from `processor_params_x`/`_y` per side, so it matches
whatever `no_spike_value` the processor used.

Where it may suit: a window of raw spike times is an unordered collection, since
the last axis of that tensor is spike rank rather than time, so ignoring its
order discards nothing. It is less suited to binned spike data, where that axis
is time and its ordering carries the structure, and to signals whose information
lies in the spike count, since permutation invariance drops the slot-occupancy
pattern that expresses a count most directly.

Which encoder performs best is a property of the data. `neural_mi.generators`
provides spike pairs with an exact MI in both a rate coding and a timing coding,
which is the way to settle it for a given dataset rather than choosing on
architecture alone.


### Changed: every generator now reports a checkable answer, and `synthetic` is retired

`neural_mi/generators/` no longer ships anything whose truth is unknown. An
estimator cannot be validated against data with no answer, so a generator that
provides none is a liability rather than a convenience.

**Added**

- `generate_spike_pair` gives two spike populations sharing a discrete latent, with
  the MI exact from that latent's pmf. Two codings: `'count'` puts the
  information in the spike rate, `'timing'` puts it in where a burst falls
  while the spike count is drawn independently and carries nothing. The two
  make different demands of the spike representation, which is what makes the
  pair useful. `lag_windows` delays Y by whole windows, giving a known lag
  without changing the MI.
- `generate_categorical_pair` gives discrete states with the MI exact from the
  channel's pmf.
- `generate_xor_pair` is the synergy case. `I(x1; Y)` and `I(x2; Y)` are exactly
  zero while the pair determines `Y`. The reported MI is exact to quadrature
  and approaches 1 bit as the noise vanishes.
- `generate_lagged_pair` places dependence at a known lag, reporting the MI at that
  peak, so `mode='lag'` can be checked on both the lag and the value.
- `symmetric_joint_pmf` and `pmf_mi_bits`, the pmf helpers the discrete
  generators are built on, exported for constructing others.

**Removed**

`generate_correlated_spike_trains`, `generate_xor_data`,
`generate_correlated_categorical_series`, `generate_temporally_convolved_data`,
`generate_event_related_data`, `generate_linear_data`,
`generate_nonlinear_data`, `generate_history_data` and `generate_full_data`,
along with the `neural_mi.generators.synthetic` module itself. None computed
the MI of what it produced.

Replacements: spike trains become `generate_spike_pair`, XOR becomes
`generate_xor_pair`, categorical becomes `generate_categorical_pair`, and the
lagged and event-related generators become `generate_lagged_pair`. The
nonlinear and history generators have no direct replacement; where a known MI
through a nonlinearity is wanted, `generate_nonlinear_from_latent` provides one,
and `SharedLatentGaussian` covers history-dependent structure with exact values
for every temporal quantity.

The three discrete generators return a third value, the exact MI, so
`x, y = ...` becomes `x, y, exact_mi = ...`.

**Note on windowed use.** `generate_spike_pair` reports the MI between windows
aligned with its own, so analysis must use the same `window_size` and must not
re-tile (`shift_time=False, shift_windows=False`). With shifting left on, a
window spans two independent latent draws and can carry more than the reported
value.


### Added: `Model(bias=...)`

Embedding layers can be built without bias terms. Defaults to `True`; `False`
makes the embedding networks positively homogeneous, so an all-zero input embeds
to exactly zero. Verified across `mlp`, `cnn`, `cnn2d`, `gru`, `lstm`, `tcn` and
`lru`: with every parameter randomised, a zero input gives an embedding of
exactly 0.0, against 0.7 to 63 with biases present.

Interactions worth knowing:

- `norm_layer` is served by an affine-free `RMSNorm` when bias is off.
  `LayerNorm` and `BatchNorm` subtract the mean, so a zero entry does not
  survive them even with the affine shift disabled. `use_spectral_norm` is
  unaffected, being a reparameterisation of the weight matrix.
- `embedding_model='transformer'` and `'pretrained_backbone'` cannot deliver
  the guarantee. A positional encoding, and biases baked into frozen pretrained
  weights, are additive and independent of the input. They declare
  `zero_preserving = False`, still drop the bias terms they own, and warn.
- A `custom_embedding_cls` is handed `bias` only if its `__init__` accepts it.

Decoders are unchanged: they reconstruct the input from an embedding, so their
bias terms cannot affect whether a zero input propagates through the encoder.

### Changed: spike windows pad empty slots with `0.0`

`SpikeWindowDataset`'s `no_spike_value` default moves from `-1.0` to `0.0`.

Tests that previously assumed the sentinel now read it from the dataset
(`_reference_spike_windows`, `_spike_window_content`), since what they check is
that two windowing paths agree on window *content*, which is independent of the
value marking an empty slot.

One test pins `no_spike_value=-1.0` explicitly:
`test_circular_default_gives_lower_null_than_broken_list_reorder` needs a real
estimate for its null to sit below, and how much signal survives the spike
representation depends on the sentinel. It is testing the shuffle, so it holds
the representation fixed.

Note that the sentinel is not purely cosmetic. Within-window spike times start
at 0, so `0.0` makes an empty slot indistinguishable from a spike at the window
boundary, and the occupancy mask is derived as `data != no_spike_value`. The
right padding value, and whether occupancy should be tracked separately from
it, is an open question.

### Fixed: `eval_train` and `track_embeddings` accept `'full'` and `1.0`

Both parameters document the same set of forms, and both had the same two gaps.
`eval_train='full'` failed type validation, and `eval_train=1.0` passed
validation and then selected nothing, because the fractional branch tested
`0.0 < value < 1.0` strictly and the integer branch rejects a float. An
unrecognised value fell through to a branch that disabled tracking silently, so
the call returned no `train_mi_history` and gave no indication why.
`track_embeddings` behaved the same way for `1.0`.

Both now accept `'full'` and `1.0` for "everything", and both raise
`ValueError` listing the valid forms when given anything unrecognised.

For `eval_train`, "everything" means the entire training set, deliberately not
capped by `max_eval_samples`. This is what makes a per-epoch train curve
readable against the reported estimate: a smaller evaluation subset carries a
lower InfoNCE ceiling (`log2(n_eval)`), so the curve would sit below the
estimate for reasons unrelated to training. With `eval_train='full'` the final
point of `train_mi_history` equals the reported estimate.

```python
run(x, y, training=Training(eval_train='full'))   # curve comparable to the estimate
run(x, y, training=Training(eval_train=True))     # capped at max_eval_samples
```

Note that `True` is not a synonym for `'full'`: it caps at `max_eval_samples`
(default 5000) and coincides with `'full'` only when the training set is
smaller than that.

### Changed: generators are split by whether the MI is known

`neural_mi/generators/` now divides on the distinction that decides which
generator to reach for. `oracle` holds everything that comes with an answer:
`SharedLatentGaussian` and `generate_shared_latent_gaussian`, joined by
`mi_to_rho`, `generate_correlated_gaussians`, `generate_windowed_oscillatory`
and `generate_windowed_multichannel`. `synthetic` holds the processes built to
exhibit a structure whose mutual information is not computed.

Import paths through `neural_mi.generators` are unchanged, so
`nmi.generators.generate_correlated_gaussians` still resolves. Code importing
from `neural_mi.generators.synthetic` directly needs to import the four moved
names from `neural_mi.generators.oracle` instead.

`generate_nonlinear_from_latent` stays in `synthetic` despite taking an `mi`
argument: that argument fixes the MI of the *latent* pair, and the nonlinear
projection with added noise puts the observed MI strictly below it. It is an
upper bound rather than a value to check an estimate against.

### Removed: `generate_windowed_dependency_data`

Its X was a dual-timescale autoregressive process and its Y a causal rolling
mean of X mixed with noise. The construction is linear and Gaussian throughout,
so a closed-form MI exists in principle, and the generator never computed one.
That leaves a plausible-looking process whose answer is unknown, which is the
one thing a generator should not be. Use `SharedLatentGaussian` instead: it
gives the exact windowed MI through `block_mi(w)`, with the magnitude set by
`noise` and the autocorrelation time by `phi` (`tau = -1/log(phi)`).

### Added: model-hyperparameter sweeps for the single-MI quantities

`active_information_storage`, `excess_entropy`, `cross_predictive_information`,
`instantaneous_mi` and `block_mi` each end in one `mode='estimate'` run.
Forwarding a `sweep_grid` to them previously reached `mode='estimate'`, which
runs the whole grid and then returns only the first result: the sweep happened,
the caller never saw it.

They now route through `_estimate_or_sweep`, which dispatches to `mode='sweep'`
whenever a `sweep_grid` is present, so a quantity's model parameters can be
swept the same way a plain estimate's can, with the same parallel execution and
the same aggregated dataframe:

```python
active_information_storage(x, k=4,
                           sweep_grid={'hidden_dim': [128, 256],
                                       'run_id': [0, 1, 2]})
```

Behaviour without a grid is unchanged, and sweeping the quantity's own
parameter (passing an iterable `k`) is unchanged. Note that a grid of only
`run_id` has no grouping variable, so `mode='sweep'` returns the raw per-run
rows rather than an aggregate; add any second variable to get
`mi_mean`/`mi_std`.

### Changed: tutorial datasets renamed, and the hippocampal recordings tracked

`tutorials/data/processed_hippocampus_data_raw.pkl` becomes
`hippocampus_linear.pkl`, and a second session from the same animal on a
circular maze is added as `hippocampus_circular.pkl`. Neither `.pkl` had been
tracked before, so the notebooks that use them could not be run from a fresh
clone.

`hippocampus_achilles.npz`, the pre-binned version of the linear session, is
removed. Binning discards spike times, so anything asking about timing
(`mode='precision'`) is unanswerable from it.

### Changed: the tutorial series is rebuilt as twelve notebooks

The series now runs `00` through `11` with no gaps, organised so that each part
answers a different kind of question: what an estimate is, getting data in,
choosing the quantity that matches the question, defending a number, real
recordings, and the machinery underneath.

Five notebooks are removed, their material redistributed:

| removed | where it went |
| --- | --- |
| `04_Sweeps.ipynb` | `08_Making_It_Rigorous` |
| `05_Rigorous_Estimation.ipynb` | `08_Making_It_Rigorous` |
| `06_Temporal_Questions.ipynb` | `05_Storage_and_Rate`, `06_Direction_and_Delay` |
| `07_Population_Questions.ipynb` | `09_What_A_Population_Encodes` |
| `08_Models_Estimators_and_Validation.ipynb` | `11_Models_and_Machinery` |

Real recordings are now confined to `09` and `10`. Everything before them uses
synthetic data with a known answer, on the grounds that an estimator cannot be
checked without something to check it against; the two real-data notebooks are
where the controls, rather than a ground truth, carry the argument.

Any link to a removed notebook needs updating. `docs/source/tutorials.rst`,
`docs/source/getting_started.md`, `README.md` and `paper.md` are updated here.

### Changed: rigorous mode's linearity test, `delta_threshold` renamed to `curvature_t_threshold`

`_find_linear_region` decided where the linear region ended by comparing
curvature against the slope, `|a2/a1| < delta_threshold` (default 0.1). That
divides by a quantity which vanishes on exactly the data the test should
accept. With little finite-sample bias `a1` approaches zero, so the ratio
inflates as the relation becomes straighter, and `a1` can change sign between
repeats.

Measured on synthetic ladders with a genuinely linear trend, the old rule's
acceptance rate ran 1.00, 1.00, 0.88, 0.85, 0.80 as the bias slope went from
-0.5 to 0.0: a 20-point swing driven by how steep the trend was rather than by
how linear it was. It also failed in the other direction, accepting visibly
curved ladders when a large slope masked the curvature, and on real runs it
declared three severely curved N=2000 ladders linear.

The test is now `|a2| / SE(a2) < curvature_t_threshold` (default 2.0): is the
quadratic coefficient large relative to its own uncertainty. This is the
standard nested-model comparison, scale-free, and needs no knowledge of the MI
scale. Its acceptance rate is flat at 1.00 across the same slope range and it
still refuses genuinely curved data. Being a significance test, it rejects
truly linear ladders at roughly its nominal rate, which is the criterion
working as intended.

`delta_threshold` is **renamed** to `curvature_t_threshold` with no
compatibility shim, since the two mean different things and silently
reinterpreting a 0.1 as a t-statistic would reject nearly everything. Callers
setting it must update both the name and the value.

The quadratic-fit quantities the verdict was decided on are now reported in
`details`: `curvature_coefficient` (a2), `curvature_se`, `curvature_t`, and
`curvature_slope` (a1), so the decision can be audited rather than taken on
trust.

### Changed: `min_reliable_samples` default is derived, and remains a warning

The chunk-size caution used a hardcoded 1000 samples. It now defaults to
`ceil(batch_size / (1 - train_fraction))`, the chunk size at which a chunk's
held-out partition can no longer fill a single evaluation batch, which is a
line with a reason behind it rather than a round number. It stays a warning and
deliberately does **not** gate `is_reliable`: a straight line through noisy
rungs still looks straight, so this is a failure the linearity check cannot
detect and the user has to weigh. Override with `min_reliable_samples` in
`base_params`.


### Added: `amplification_factor` on every chain-rule quantity

`mode='conditional'`, `'interaction'` and `'transfer'` do not estimate their
quantity directly. They combine separately-trained MI estimates
(`I(X;Y|W) = I(X,W;Y) - I(W;Y)`, and similarly for TE and II), and subtracting
two similar numbers cancels most of the signal and none of the error. The
resulting fragility was described in `THEORY.md` and in the quantities taxonomy
but was never computed, so nothing in a returned result told you how much of
the answer was noise.

`result.details['amplification_factor']` now reports the condition number of
that combination, `sum(|component|) / |result|`, which for a two-term
difference is the documented `(t1 + t2) / (t1 - t2)`. A component-wise relative
error of `eps` becomes roughly `amplification_factor * eps` on the result.
`mode='transfer'` with `bidirectional=True` also reports
`amplification_factor_yx` for the reverse direction.

A `UserWarning` is emitted at or above 10x, naming the components and the
accuracy they would need. The pre-existing negative-value warning now reports
the factor too: an impossible sign is nearly always an amplification artefact,
and at high amplification "the true value is near zero" is a better reading
than "the true value is negative".

The factor grows without bound as the result approaches zero, so it is largest
precisely when the conclusion is that the conditioning variable explains the
other away. `neural_mi.analysis.sweep.amplification_factor` is public for
computing it directly. See `NEURALMI_REFERENCE.md` §6.11.

### Fixed: rigorous mode reported `is_reliable=False` on well-behaved fits

`_find_linear_region` trims high-gamma points until the MI-vs-gamma relation
looks linear. Its loop tested `len(gammas) >= min_gamma_points` before popping,
so a search that never converged exited holding exactly `min_gamma_points - 1`
gammas. `is_reliable` was then computed as
`len(gammas_used) >= min_gamma_points`, making it False by arithmetic rather
than by judgement, and the extrapolation ran on a gamma set whose linearity had
never been tested (the loop exited before evaluating it).

The search now stops *at* `min_gamma_points` instead of stepping past it, and
reports two separate booleans instead of leaving callers to infer the cause
from a list length:

- `linear_region_found` — whether the curvature criterion was actually satisfied
- `enough_gamma_points` — whether `len(gammas_used) >= min_gamma_points`

`is_reliable` requires both, plus the existing `leverage_warning` and
ceiling-saturation gates. Results that previously reported
`is_reliable=False` with an undersized `gammas_used` will now fit on one more
gamma point, so `mi_corrected` can shift slightly.


### Added: `drop_empty_windows`, making explicit which quantity a spike estimate answers

A spike window with no spikes was always discarded, which is right for
windowed MI and makes the estimand narrower than it appears. Writing
`A = 1{window retained}`, and using the fact that an empty spike window is a
fixed all-zero vector, the two available quantities are related exactly by

```
I(X;Y) = I(A;Y) + p · I(X;Y | A=1)
```

with `p` the retained fraction. The library estimated the middle term without
saying so. `processor_params_x={'drop_empty_windows': False}` now selects the
left-hand side instead.

They are different questions rather than one being a corrected version of the
other, and no single run yields both. Scaling by `p` does not convert between
them, because `I(A;Y)` is the information carried by whether the population is
active at all: neurons that fall silent together and fire together, with
unrelated patterns while active, have near-zero MI on active windows and
substantial MI overall. Keeping silent windows can therefore raise an estimate
as easily as lower it.

The flag governs the silence rule on spike data only, and deliberately leaves
a continuous partner's `min_coverage_fraction` alone. That separation is what
makes mixed pairings work: no-spikes and not-recorded are indistinguishable
from spike times alone, but a timestamped continuous variable supplies the
missing-data mask through its own rule. Measured on a hippocampal recording
whose position tracking has 103 gaps longer than a second, pairing spikes with
timestamped position drops 8252 windows to 1133, exactly the genuinely
observed stretch, while silent spike windows inside it are retained.

Setting `window_size` equal to `bin_size` with the flag off produces a
contiguous per-bin series, which is what offset-indexed quantities require.
Dropping silent windows leaves consecutive surviving indices more than one
step apart, so offsets computed on such a series are not the offsets
requested.

Retention is now reported per task, as `window_retention` in
`Results.details` and as a column beside `train_mi` in
`details['raw_results']` for sweeps, with `n_windows_built` and
`n_windows_retained` alongside. Per task rather than per run because it
genuinely varies between tasks, and a warning fires below 50% naming which
side caused the drops. Retention compounds, since validity is combined with a
logical AND: three sides at 62% each retain roughly 24% jointly.

That per-task granularity matters most for a `window_size` sweep on spike
data, where wider windows are likelier to contain a spike and retention climbs
with the window: measured at 0.155 at 20 ms rising to 1.0 at 1 s on a 3 Hz
population. Fitting `I_w` across such a sweep otherwise conflates genuine
extensivity with the subensemble expanding underneath it, since both push the
same way and nothing in the output said so. `drop_empty_windows=False` pins
retention flat across the sweep. Continuous data was never affected, retention
being 1.0 throughout.

### Fixed: `verbose=False` was ignored inside every worker process

A `spawn` worker re-imports the library, so the module-level logger was
recreated at its default INFO level and the parent's choice did not carry
over. `run(verbose=False)` therefore silenced the parent while every worker
kept printing its own informational output, duplicated across processes. All
seven `Pool` sites now pass an initializer that gives each worker the parent's
level once at process start.

### Changed: `block_mi` no longer hardcodes a continuous processor

It supplied `Processing(x='continuous', y='continuous')` unconditionally,
which made block MI on spike trains unreachable and made passing your own
`processing=` a `TypeError` from the duplicate keyword. The caller's config is
now honoured, with `window_size` merged into whichever side parameters they
gave, so `block_mi(spikes, window_size=0.1, processing=Processing(x='spike',
y='spike'))` works.

### Changed: the `batch_size` cap warns instead of applying silently

`batch_size` is clipped to the training-set size. Raising it is the standard
response to an estimate that looks bounded, and above that size the response
does nothing, so the cap now says so and names the real constraint.

### Added: exact ground truth for any temporal information quantity, and a general offset-spec builder

Every quantity in the temporal taxonomy is `I(A; B | C)` under a different
choice of which processes and time offsets go into each group. Two additions
make that statement usable rather than merely true.

**`neural_mi.generators.SharedLatentGaussian`** models any number of observed
processes driven by one shared AR(1) latent, and returns the exact value of
`I(A; B | C)` for arbitrary `(process, offset)` sets via `exact(A, B, C)`.
Everything is jointly Gaussian and stationary, so each value is a
log-determinant of a covariance block, exact up to floating point. `mi_rate()`
is the one exception, being a spectral integral and therefore exact up to
quadrature. Also provides `block_mi(w)`, `affine_fit(w_lo, w_hi)` for
recovering the slope and intercept of `I_w = rate*w + b`, and `sample(T)`
returning timepoints-first arrays ready for the processors.

This supersedes the pair-only conditional form that could not express active
information storage (whose target is a second offset of the same process
rather than another process) or instantaneous exchange (whose conditioning set
mixes processes). The identities the taxonomy rests on are now covered by
tests: the block-MI slope matches the spectral rate, the directed information
rate splits into transfer entropy plus instantaneous exchange, Massey's
conservation law closes, active information storage stays bounded by excess
entropy, and interaction information agrees between its direct and chain-rule
forms. Residuals are at or below 1e-12.

**`neural_mi.utils.build_offset_arrays(data, spec)`** turns an offset
specification into the aligned arrays `run()` consumes, so a quantity with no
named wrapper can still be estimated. The dispatch rule is short enough to
state in full: an empty `C` goes to `mode='estimate'` with A as x and B as y; a
populated `C` goes to `mode='conditional'` with C as `w_data`, adding
`align='dual_branch'` when the groups have different window lengths, which they
usually do.

Equivalence tests confirm the builder reproduces every hand-written builder in
the library byte for byte, across active information storage, excess entropy,
cross-predictive information, MI rate, instantaneous exchange and directed
information rate. That matters for documentation honesty as much as for
correctness: the offset pattern printed beside a named quantity is verified to
be the computation that quantity performs, so the ten functions in
`quantities.py` need no restructuring to be described as presets over one
primitive.

### Fixed: `rigorous=True` crashed for a spike+spike conditioning pair whenever `shift_time=False`

A third-pass audit of the uncommitted window-validity-gap/rename/permutation-shuffle
work above, specifically checking whether every code path reachable from
run.py's new deferral flags was actually handled by its callee.

`run.py`'s `_defer_spike_conditional_interaction` (the gate that merges X
and a spike-type conditioning variable W before windowing, for
`mode='conditional'`/`'interaction'`) is deliberately unconditional on
`shift_time` -- it's a correctness requirement for spike coverage, not an
optional shift-reachability path (see the window-validity-gap fix above).
So `raw_deferred=True` reaches `run_rigorous_scalar_analysis` with a raw
(list) `x_data` regardless of `shift_time`. But that function's own
`_is_spike_deferred` gate additionally required `base_params.get('shift_time')`
to be truthy -- a leftover from before the window-validity-gap fix made the
caller's own gate unconditional. With `shift_time=False`, `_is_spike_deferred`
evaluated `False`, `_is_raw_deferred` also `False` (a Python list has no
`.ndim`), and execution fell through to `N = x_data.shape[0]`, raising
`AttributeError: 'list' object has no attribute 'shape'`.

Confirmed via direct reproduction: `nmi.run(x_spikes, y_spikes,
mode='conditional', conditional=Conditional(w_data=w_spikes,
w_processor_type='spike', ...), training=Training(shift_time=False),
rigorous=True)` crashed at exactly `rigorous.py:917` before the fix; same
for `mode='interaction'`. Fixed by dropping the `shift_time` requirement
from `_is_spike_deferred`, matching `_defer_spike_conditional_interaction`'s
own unconditional design -- `spike_shift_grid_info` (which computes the
margin-reserved window count for this path) already reserves its safety
margin unconditionally too, so this doesn't change behavior when
`shift_time=True`, only fixes the `False` case. New regression tests:
`tests/test_conditional.py::TestConditionalShiftTimeSpike::test_rigorous_no_crash_with_shift_time_false`
and the identically-named test in `tests/test_interaction.py`.

### Fixed: `mode='interaction'`'s non-deferred path lacked conditional.py's window-count/size trim tolerance for W

Found in the same audit pass. `mode='conditional'` and `mode='interaction'`
both window their third variable W paired with Y (the window-validity-gap
fix above), and `conditional.py`'s non-`raw_deferred` construction path
already tolerates the resulting small boundary effects: a 1-window
sample-count difference between X-paired-with-Y and W-paired-with-Y (two
separate `create_dataset` calls, occasionally landing on a different window
count at the boundary), and a 1-sample window-size difference (the
continuous processor's interpolation-edge buffer), plus broadcasting a
collapsed (size-1) W window axis across X's. `interaction.py`'s equivalent
path had none of this -- only hard `!=` equality checks that raise
immediately on either kind of mismatch. This path is reached whenever a
user explicitly sets `Training(shift_windows=False)` with a continuous or
categorical `w_processor_type` for `mode='interaction'` (the default,
`shift_windows=True`, routes around it via the raw-deferred merge path
instead). Fixed by mirroring conditional.py's exact tolerance/broadcast
logic into interaction.py's non-deferred branch, including its
`_SAMPLE_COUNT_TRIM_TOLERANCE`/`_WINDOW_SIZE_TRIM_TOLERANCE` constants. New
tests in `tests/test_interaction.py::TestInteractionInformationPlumbing`:
`test_sample_count_trim_tolerance_matches_conditional`,
`test_window_size_broadcast_matches_conditional`, and
`test_window_size_gap_beyond_tolerance_still_raises` (confirming the
existing hard-error behavior survives for a genuine mismatch).

### Fixed: `shared_encoder=True` crashed deep inside `DualBranchEmbedding.forward` instead of a clear upfront error

X's role needs the dual (tuple-input) branch, Y's role needs the single
(plain-tensor) branch -- one shared encoder instance can't be both, since
they're structurally different `forward()` paths on the same class.
Previously this only surfaced once training actually started, as a
confusing `"received a plain tensor input but was constructed with a
2-tuple input_dim"` `ValueError` from inside `DualBranchEmbedding.forward`
itself. `build_critic` now checks for a compound (tuple) X-role `input_dim`
combined with `shared_encoder=True` upfront, alongside the existing
`shared_encoder` + `critic_type='concat'` check it already had -- same
class of guard `DualBranchEmbedding`'s docstring already documents for
`use_variational=True`/`use_decoder=True`/`max_samples_per_task`.

### Fixed: `permutation_test=True` always failed for a raw-deferred conditioning variable

`mode='conditional'`/`mode='interaction'`'s permutation-test dispatch
(`_run_single_permutation`) never forwarded `raw_deferred`/`w_processor_type`
into its per-trial `run_conditional_mi`/`run_interaction_information` call,
unlike the main (non-permutation) run, which already threads both correctly.
Every trial silently raised inside the eager (non-`raw_deferred`) code
path -- caught, logged as `"Permutation trial failed: ..."`, contributing a
`nan` to the null distribution -- whenever the conditioning variable's own
reachability path kept the data raw: a mixed continuous+categorical
conditioning variable under `shift_windows=True`, or *any* spike+spike
conditioning pair (raw_deferred there is unconditional, not just under
`shift_time`, since merging before windowing is a correctness requirement
for spike coverage -- see the window-validity-gap fix above -- not just a
shift-reachability nicety). The end result was silent, not a crash:
`nmi.run(...)` returned normally with `null_distribution` entirely `nan`,
easy to miss unless the log was checked. Fixed by threading both through at
both call sites, matching the main run's own convention exactly.
`align='dual_branch'` was and remains unaffected -- it already raises a
clear upfront error for `permutation_test=True`.

### Fixed: `permutation_test`'s null shuffle was a no-op for spike-type Y; added `permutation_shuffle` to choose how it's now broken

`_run_single_permutation`'s shuffle (shared by every mode) did
`len(y_data)`/`[y_data[i] for i in shuffle_idx]` for any non-array Y, which
is correct for a plain Python sequence but for spike data, Y is a **list of
per-neuron spike-time arrays** -- `len()` gives the neuron *count*, and the
"shuffle" only reordered which list position each neuron's already-complete,
untouched spike train sat at. The population's joint activity across time
was byte-for-byte identical before and after; no window of X's and Y's
temporal correspondence was broken, which is the entire point of a
permutation-test null. Confirmed by direct inspection, not conjecture: the
"permuted" list contained the exact same arrays as the original, just
reordered. Affected every mode that can reach this shuffle with spike-type Y
(`estimate`, `sweep`, `dimensionality`, `lag`, `conditional`,
`interaction`) -- entirely untested combination before this pass
(`tests/test_permutation.py` had no spike coverage at all).

Fixed with a real temporal shuffle of the spike population, selectable via
a new `run(..., permutation_shuffle='circular'|'block')` parameter
(default `'circular'`):

- **`'circular'`** (default) -- shift the entire Y population by one shared
  random offset `Δ ~ Uniform(0, duration)`, wrapping at the recording
  boundary. A single shared `Δ` (not an independent shift per neuron) is
  deliberate: it breaks X-Y temporal alignment while leaving Y's own
  internal cross-neuron structure (synchrony, pairwise correlations) intact
  -- the same reasoning behind circular shuffles used elsewhere in the
  spike-train-analysis literature as a population-level null.
- **`'block'`** (opt-in) -- cut the recording into fixed-size contiguous
  time blocks (size inferred from `window_size`, else `duration/10`),
  permute block order, and reassemble a spike train of the same total
  duration. A coarser-grained null than `'circular'`, useful when
  trial/epoch boundaries are a more natural shuffle unit than a single
  global shift.

Per-neuron jitter was considered and explicitly rejected as a third option:
jitter perturbs each spike's own fine-timing precision, which is a
different question from whether the population's overall temporal
alignment with X is broken -- the property a permutation-test null actually
needs to destroy. (Rate-based nulls -- e.g. redrawing each neuron's spikes
from a matched-rate homogeneous or inhomogeneous Poisson process -- were
also considered; not implemented here since they change spike *statistics*,
not just temporal alignment, which is a larger, separate methodology
question.)

Both new shuffle functions were self-tested in isolation before
integration; this caught a half-open-interval bug in the first `'block'`
implementation where a spike landing exactly at the recording's final edge
(`t_end`) was silently dropped by the per-block membership mask (`hi`
exclusive on every block, including the last) -- fixed by making only the
last block's upper bound inclusive. Verified end-to-end that `'circular'`
now produces a qualitatively different, more plausible null for genuinely
correlated spike populations: null MI values drop to near-zero/negative
against a real estimate well above zero, instead of the old shuffle's null
values sitting suspiciously close to the real estimate (since nothing had
actually been broken). New coverage in
`tests/test_permutation.py::TestSpikePermutationShuffle` (unit tests for
both shuffle functions plus `_spike_population_extent`'s `n_seconds`
handling, an invalid-`permutation_shuffle` validation test, and two
end-to-end regression tests). Non-spike Y (anything with `.shape`) is
unaffected -- `permutation_shuffle` only has meaning for raw spike-type Y
and the original row-permutation shuffle is untouched for everything else.

### Fixed: four gaps found auditing the temporal-quantities/shift work for coverage

A deliberate second pass over `quantities.py`, the shift-reachability gates,
and `DualBranchEmbedding`'s documented incompatibilities, specifically
looking for anything left half-finished. Four real, reproducible issues
found and fixed:

- **`return_embeddings=True` silently produced no `embeddings_x`/`embeddings_y`
  for `mode='conditional'`/`'interaction'`/`'transfer'`** -- no error, no
  warning, the keys just never appeared in `result.details`, even though
  `task.py`'s extraction already ran and the arrays sat unused inside
  `raw_xw_y[0]`/`raw_xypast_yfuture[0]`. These three modes are each a
  chain-rule difference of two independently-trained models
  (`_joint_marginal_difference`), so "the embedding" is the *joint* leg's
  (the one analogous to `mode='estimate'`'s single model) -- a new shared
  `_extract_embeddings` helper (`analysis/sweep.py`, mirroring
  `transfer.py`'s existing `_extract_diagnostics` "last representative
  result" convention, but also stripping the key from every entry to avoid
  bloating `raw_*` with duplicate large arrays) pulls it to the top level
  for all three. `mode='transfer'`'s `bidirectional=True` additionally
  surfaces the reverse direction under `embeddings_x_yx`/`embeddings_y_yx`.
  This directly affects `mi_rate`/`instantaneous_exchange`/
  `directed_information_rate` (`h`/`k > 0`) and `interaction_information`,
  which route through these modes.
- **`use_decoder=True` crashed with `align='dual_branch'`** -- an opaque
  `TypeError` from dividing a tuple by a tuple in `task.py`'s window-size
  computation, instead of a clean error. `DualBranchEmbedding`'s own
  docstring already documents two other incompatibilities with a clear
  guard each (`use_variational=True`, `max_samples_per_task`); `use_decoder`
  needed the same treatment -- now raises `NotImplementedError` upfront,
  before any training starts.
- **`show_progress=False` didn't suppress per-task progress bars in
  `quantities.py`'s sweep dispatch** -- confirmed by direct reproduction.
  The single-value (non-sweep) path already forwarded `show_progress`
  correctly; the sweep path's four dispatch helpers (`_run_prebuilt_task`,
  `_run_block_mi_task`, `_run_transfer_task`, `_run_dual_branch_task`) never
  threaded it into their own inner `run()` call, so each sweep entry's
  training loop always showed its own bar regardless of the caller's
  setting. Isolated to `quantities.py` (`dispatch_tasks` isn't used
  anywhere else in the codebase), so specific to this session's new API,
  not a wider pattern. Affects every sweep-capable function in the module.
- **Documentation gap** (not a code bug): the shift-reachability section
  explains in detail why `mode='transfer'` is deliberately excluded (its
  past/future arrays are already a stride-1 `unfold`, so every possible
  window position is already covered in one epoch -- shifting is a
  structural no-op). The identical reasoning applies to `mi_rate`/
  `instantaneous_exchange`/`directed_information_rate`/
  `active_information_storage`/`excess_entropy`/`cross_predictive_information`
  (all built the same stride-1-`unfold`-then-`processor_type=None` way),
  but none of them were mentioned -- a reader had no way to tell "excluded
  on purpose" from "not gotten to yet". `block_mi` is the one function in
  the module this does *not* apply to (it routes through a real
  `Processing(x='continuous', ...)`, so `shift_windows` reaches it
  normally) -- now called out explicitly too.

### Changed (breaking): `mode='conditional'`'s conditioning variable renamed from "Z" to "W"

`Conditional`'s `z_data`/`z_time`/`z_processor_type`/`z_processor_params`
are now `w_data`/`w_time`/`w_processor_type`/`w_processor_params` --
matching `Interaction`/`Transfer`, which already named their own third
variable `w_data`. `run.py`'s internal handling collapses onto the same
`w_data`-family parameters `mode='interaction'`/`'transfer'` already share
(mutually exclusive by `mode`), removing a duplicate parameter set and
several `if mode == 'conditional' else ...` reconciliation branches.
`run_conditional_mi`'s output dict keys `mi_xz_y`/`mi_z_y`/`raw_xz_y`/
`raw_z_y` are now `mi_xw_y`/`mi_w_y`/`raw_xw_y`/`raw_w_y` (matching
`run_interaction_information`'s existing `mi_xw_y`/`mi_w_y` naming for the
same kind of quantity -- joint MI of X-concatenated-with-conditioning-
variable against Y). No compatibility shim for the old names -- update any
`Conditional(z_data=...)` call to `Conditional(w_data=...)` and any
`result.details['mi_xz_y']`/`['mi_z_y']` read to `['mi_xw_y']`/`['mi_w_y']`.
`align='dual_branch'`'s internal `c_data`/`c_processor_type`/
`c_processor_params` (the `DualBranchEmbedding` compound-branch role,
distinct from the conditioning-variable-as-such) are unaffected -- they
were never the confusing pair, since nothing else in the library uses `c`
for anything.

### Fixed: conditioning-variable window-validity gap producing a sample-count crash for spike data

For `mode='conditional'`/`'interaction'`, the conditioning variable W used
to be windowed on its own (`create_dataset(w_data, y_data=None, ...)`),
so its window-validity criterion was only "W has data" -- weaker than X's
own windows (built paired with Y), which require "X has data AND Y has
data." For continuous/categorical data this asymmetry is a 1-sample
boundary effect already absorbed by the existing trim tolerance. For spike
data, coverage is patchy enough that the gap could exceed the tolerance and
raise `ValueError: x_data, y_data, and w_data must have the same number of
samples`, specifically whenever `shift_time=False` (the `shift_time=True`
path never hit this, since it always merges X and W before windowing
rather than building W standalone). Fixed two ways:

- The eager (non-deferred) construction path now pairs W with Y instead of
  windowing it alone, using Y's own effective type/params -- brings W's
  criterion in line with X's for the regular-grid (continuous/categorical)
  case, where it already usually held anyway.
- For a spike+spike conditioning pair specifically, this pairing is not
  sufficient on its own (two independently-drawn spike populations sharing
  a Y can diverge by dozens of windows even when both individually require
  Y's coverage, confirmed empirically). X and W are now always merged into
  one combined population before windowing -- the same mechanism the
  `shift_time=True` path already used, now applied unconditionally for
  spike+spike conditioning rather than gated on `shift_time`, since it's a
  correctness requirement, not an optional shift-reachability path.

### Added: `LRUEmbedding` and `DualBranchEmbedding` as first-class `embedding_model` options

Both were previously only reachable via `custom_embedding_cls`, with
`DualBranchEmbedding` additionally requiring an unrelated
`embedding_model='gru'` string set purely to hit `build_critic`'s
sequence-vs-flattened shape convention -- a scaffolding pattern from
testing, not a shipping design.

- **Root mechanism fix**: `BaseEmbedding` gained an `input_style` class
  attribute (`'channels'` or `'flattened'`, default `'flattened'`) that a
  class declares on itself; `build_critic` now reads `EmbeddingModel.
  input_style` directly instead of checking a hardcoded `_sequential_types`
  set of `embedding_model` strings. A custom class opts into the raw-
  channel-count convention by setting `input_style = 'channels'` on itself,
  rather than the caller having to separately set an unrelated
  `embedding_model=` string as a shape hint. Every built-in sequence-style
  class (`CNN1D`/`CNN2D`/`GRU`/`LSTM`/`TCN`/`Transformer`/
  `PretrainedBackboneEmbedding`/`DualBranchEmbedding`) sets it; behavior for
  every existing class and any pre-existing `custom_embedding_cls` is
  unchanged (defaults to the same flattened convention as before).
- **`embedding_model='lru'`**: `LockedDropout`/`LRULayer`/`LRUBlock`/
  `LRUEmbedding` (a complex-valued diagonal linear state-space recurrence,
  Orvieto et al. 2023) moved from scratch benchmark scripts into
  `neural_mi/models/embeddings.py`, now inheriting `BaseEmbedding`. An
  `LRUDecoder` was added for `use_decoder=True` support, matching
  `GRUDecoder`'s shape.
- **`embedding_model='dual_branch'`**: `Model(embedding_model='dual_branch',
  branch_model='gru', ...)` replaces the old
  `Model(embedding_model='gru', custom_embedding_cls=DualBranchEmbedding,
  ...)` pattern -- `branch_model` (default `'gru'`) picks each branch's own
  architecture from the same name table `embedding_model` itself resolves
  against (factored into one `_EMBEDDING_CLASSES` dict in `utils.py`,
  replacing a chain of `elif` string comparisons). The old
  `custom_embedding_cls=DualBranchEmbedding` form still works unchanged
  (`custom_embedding_cls` always takes priority) -- it remains the escape
  hatch for a genuinely custom (non-built-in) branch architecture, via a
  thin subclass hardcoding `branch_cls` (see the class docstring).
  `neural_mi.quantities._require_dual_branch_model` (backing `mi_rate`/
  `instantaneous_exchange`/`directed_information_rate`) now accepts either
  form.
- `NEURALMI_REFERENCE.md`/`THEORY.md` updated throughout: the embedding-
  models table, the `Conditional(align='dual_branch')` section, the
  `mi_rate` example, and the generic "Custom Models" section (which now
  explains `input_style` instead of leaving an undocumented flattened-
  default trap for a sequence-style custom class).

### Fixed: false `shift_windows=True` "has no effect" warning for `mode='lag'`

`shift_windows` already engaged correctly for `mode='lag'` with regular-grid
data (`try_build_shift_windows_dataset` is mode-agnostic and was always
reachable via the same raw/deferred path `is_proc_sweep` uses) -- confirmed
by direct instrumentation. The only actual bug was `_warn_if_shift_windows_dead`'s
reachable-modes list not including `'lag'`, producing a false "has no
effect" warning whenever a user explicitly requested it. Fixed by adding
`'lag'` to `_SHIFT_WINDOWS_SAFE_MODES`. Also fixed a secondary, pre-existing
inaccuracy found alongside it: `mode='lag'`'s reported `n_windows` column
was the raw post-lag-truncation sample count (window count wasn't known at
that point in the code), not the true window count -- now uses
`n_windows_if_deferred` for the regular-grid family, matching what training
actually uses.

### Added: `shift_windows`/`shift_time` reachable for a *mixed*-type or spike conditioning variable, and for `align='dual_branch'`

Three further reachability gaps closed, reusing the shift-reachability
infrastructure built earlier in this session:

- **Mixed continuous+categorical conditioning variable** (`conditional`/
  `interaction`, X and the conditioning variable W now allowed to have *different* types, not just
  matching ones): `shift_windowing.make_multi_categorical_encoder` gained a
  continuous-passthrough block (`n_categories=None`), plus a broadcast
  reconciling a categorical block's collapsed window axis against a
  continuous block's real `window_size` -- the same broadcast
  `run._reshape_categorical_w_for_conditional` already applies to a lone
  categorical W. `try_build_shift_windows_dataset`'s block-spec check is now
  evaluated before the `proc_type` dispatch (previously nested inside the
  `proc_type == 'categorical'` branch, which would have silently skipped
  encoding entirely for a continuous-typed joint array with a categorical
  block inside it).
- **Spike conditioning variable** (X='spike' and W='spike', matching
  family only -- a mixed spike + regular-grid conditioning variable remains
  out of scope, no raw sample axis to concatenate against): concatenation
  is Python list concatenation (no tensor op), and raw spike-list data
  already gets genuine `shift_time` re-tiling the moment it reaches
  `create_dataset`'s eager fallback -- no new per-epoch shifting code
  needed. `run_rigorous_scalar_analysis` gained a parallel
  `_is_spike_deferred` branch reusing Phase 1's `spike_shift_grid_info`/
  `chunk_window_range_to_time`/`slice_spike_data_to_time_range` directly.
- **`align='dual_branch'`**: a new `DualBranchWindowShifter` (X, C, Y all
  shift in sync, each in its own window units) generalizes the already-proven
  `PairedWindowShifter` pattern to a third side, since dual_branch never
  concatenates X and C (that's its entire premise -- C keeps its own,
  generally different, window geometry) and so needed a different mechanism
  than the concat-based one above, not the same one. `Trainer`'s frozen-eval-
  snapshot path gained tuple-safe indexing (`_detach_clone`, reusing the
  existing `_index_batch` helper) at the ~10 sites that read
  `_eval_x_source` directly -- the live per-epoch shift-application code
  needed no changes, since `StaticDataset`/`PairedDataset` already support a
  tuple X-role (the already-shipped, non-shifted dual_branch path relies on
  the same convention). `rigorous=True` together with `align='dual_branch'`
  and `shift_windows=True` raises a clear `NotImplementedError` rather than
  being wired through incorrectly -- `run_rigorous_scalar_analysis`'s chunk
  translation would otherwise reuse X's chunk boundaries for C's raw array,
  silently misaligning it given C's genuinely different window geometry.

Verified against exact/analytic ground truth per item (Gaussian-oracle
triple construction for the mixed-type case with a finely-discretized
categorical W as an approximate continuous-CMI reference; an exact-zero
construction -- the conditioning variable an exact copy of X -- for the
spike and dual_branch cases, which have no simple closed-form CMI oracle):
shift on and off track each other and the reference closely in all three
cases.

### Fixed: `shift_time` was a no-op on window content

`shift_time` (default-on, reachable at `mode='estimate'`/`pairwise`/`sweep`/
`lag`, and used internally by `PairedTemporalDataset`) was meant to make
each epoch train on a different tiling of the same raw signal, exactly like
`shift_windows` already does for regularly-sampled data. It didn't: on every
shift, `PairedTemporalDataset.time_shift` rewrote the raw data by `+offset`
and then re-derived the window grid's start from that data's own (now
shifted) extent, so the `+offset` term appeared on both sides of every
window-membership test and canceled out exactly. Window *content* was
byte-identical regardless of the offset; only the grid's end got clamped
back to the original recording extent, so window *count* shrank as the
shift grew. Confirmed for all four temporal dataset types that go through
this path (spike, continuous and categorical via a mixed pair, binned
spike).

Fixed by no longer rewriting raw data at all: `time_shift` now slides the
window grid's start forward over fixed, unmutated raw data (the same
principle `shift_windows`/`WindowShifter` already use, expressed in
continuous time instead of discrete samples), reserving a `2*window_size`
margin so the window count stays exactly fixed for every offset in
`[0, window_size)`. `Trainer.train()` primes the grid to this final size
once, before the train/test split, so a recording too short for a safe
shift fails fast with a clear error instead of partway through training.

Companion fix: the blocked-split leak check's margin (`gap_size*step >=
window_size`, sized for static overlapping windows) is now doubled to
`2*window_size` specifically when `is_temporal and shift_time`, since a
training window's content can now genuinely drift by a full `window_size`
relative to the frozen eval snapshot. Without this, the content fix alone
would have silently traded a no-op-training bug for a train/test
contamination bug.

### Added: `shift_time` reachable at `mode='rigorous'` for spike+spike pairs

Extends this session's rigorous shift-reachability work (previously
`shift_windows` only, for the regular-grid family) to spike data, now that
`shift_time` genuinely re-tiles (see the Phase 0 fix above). The
bias-correction ladder's chunk boundaries are translated into a raw *time*
range (new `chunk_window_range_to_time`/`slice_spike_data_to_time_range` in
`shift_windowing.py`) rather than a raw sample range, sliced+re-zeroed
against the ragged per-neuron spike-time list, with an explicit
`t_start=0`/`t_end=chunk_span` forced on each chunk's own dataset so its
window count matches the intended `hi - lo` exactly rather than a shorter,
data-dependent extent derived from wherever that chunk's actual spikes
happen to fall. Deliberately scoped to `'spike'+'spike'` pairs only, not
`'mixed'` (spike + continuous/categorical) pairs at `mode='rigorous'` --
that would need simultaneous raw-sample-range and raw-time-range chunk
translation, real additional work not attempted this pass.

### Added: `shift_windows` reachable at `mode='conditional'`/`mode='interaction'`'s `rigorous=True` sub-path

Extends this session's non-rigorous `conditional`/`interaction` shift_windows
reachability (continuous X, continuous conditioning variable) to their
`rigorous=True` sub-path too. That path doesn't go through
`AnalysisWorkflow._prepare_tasks` -- it uses a separate, more general helper,
`run_rigorous_scalar_analysis`, shared with `mode='transfer'`'s rigorous
dispatch. Gives it the same `_is_raw_deferred` chunk-to-raw-sample-range
translation `AnalysisWorkflow` already has, extended to also translate the
conditioning variable's raw array (`extra_data`), gated on a new explicit
`raw_deferred` parameter rather than inferred from `shift_windows`/processor
family alone -- `mode='transfer'`'s rigorous dispatch also reaches this
helper with genuinely raw 2-D `x_data`/`y_data` (built via a stride-1
`unfold`, for an unrelated reason, deliberately excluded from both shift
mechanisms) and must never be misinterpreted as window-size/step_size-
chunkable data.

### Added: `shift_windows` reachable at `mode='conditional'`/`mode='interaction'` for a categorical conditioning variable

Extends `conditional`/`interaction`'s `shift_windows` reachability from
`'continuous'`-only to also cover a matching `'categorical'`+`'categorical'`
X/conditioning-variable pair (X and W must match exactly, not just share
`shift_family`'s broader 'regular' grouping -- a continuous X paired with a
categorical conditioning variable still isn't attempted this pass). The
blocker was never the shift mechanism itself (`WindowShifter`/
`PairedWindowShifter` don't care what the channels mean); it was that
relabeling and inferring `n_categories` from the *combined*, already-
concatenated raw array conflates X's and W's category counts whenever
they differ.

Fixed by relabeling each side's raw categorical array *separately* (each to
its own correct `0..n-1` range) before concatenating, and a new
`make_multi_categorical_encoder(block_specs, encoding)`
(`shift_windowing.py`) that encodes each channel block against its own
`n_categories` and folds every block's category axis into the channel axis
(the same fold `run._reshape_categorical_w_for_conditional` already applies
to a single categorical conditioning variable in the non-raw-deferred path,
generalized here to multiple blocks with independent category counts) so
blocks with different category counts can still be concatenated. Supports
all three categorical encodings (`majority_vote`, `probability`,
`full_trajectory`). `_joint_marginal_difference` gained a
`marginal_base_params` override so the joint (two-block) and marginal
(one-block) legs of the chain-rule difference can each carry their own
block spec.

**Companion correctness fix** (applies to the already-shipped continuous
case too, not just categorical): the raw-deferred path previously windowed
the concatenated array using only `processor_params_x`'s window_size/
step_size, silently ignoring a *different* value set on
`w_processor_params`. Now raises a clear `ValueError`
on mismatch instead.

### Verified: shift reachability against exact Gaussian-oracle ground truth (`precision`/`dimensionality`/`rigorous`/`conditional`/`interaction`)

Benchmarked all five newly-reachable modes with `shift_windows` on vs. off
against exact ground truth (shared-latent Gaussian construction, same
oracle machinery used elsewhere this session), 3 seeds each, using the
same encoder (`gru` + a custom recurrent `LRUEmbedding`, matching
`information_quantities_tutorial.ipynb`'s own choice for windowed data)
and split (`blocked`, `train_fraction=0.8`) the taxonomy notebook itself
validates with, with generative parameters chosen so the exact target sits
comfortably below the achievable ceiling at this sample size (checked
directly via `test_ceiling_mi`/`train_ceiling_mi`, not assumed).

Result: **no systematic accuracy difference between shift on and off in
any of the five modes.** Every mode's ratio-to-exact clusters near 1.0 for
both settings, with seed-to-seed spread consistent with ordinary
estimator noise (widest for `interaction`/`conditional`, the two
multi-term "small residual" quantities already flagged as noise-sensitive
in THEORY.md). `dimensionality` showed shift recovering the full true
dimensionality (both shared directions) in 2 of 3 seeds vs. 0 of 3 without
shift — consistent with shift's original motivation (less overfitting to
one fixed window tiling) — at roughly double the wall-clock (shift-on
training uses more of the epoch budget before patience triggers, not a
per-epoch slowdown). No other mode showed a timing concern.

An earlier pass of this same benchmark, using a plain MLP encoder and
generative parameters whose exact target exceeded the achievable ceiling
for the sample size used, showed a large, systematic gap for `rigorous`
and `interaction` and appeared to trace to under-training. That gap is
superseded by this corrected result: fixing the encoder/ceiling mismatch
made it disappear, so it was a benchmark-configuration artifact, not a
real property of `shift_windows` under either setup.

### `mode='transfer'` deliberately excluded from shift reachability

Considered and rejected, rather than left unattempted: `transfer.py` builds
its past/future arrays via `unfold(0, history_window, 1)` — a stride-1
slide, so every possible window start position within the recording is
already a training sample in one epoch (`n_valid ≈ T - history_window`).
Shifting that construction by `s` samples is equivalent to dropping the
first `s` samples and relabeling indices: sample `i` after a shift of `s`
is byte-identical to sample `s+i` before it, since adjacent windows already
overlap by `history_window - 1` of `history_window` samples. There are no
new window boundaries for a shift to expose here, unlike the coarse,
non-overlapping tiling `shift_windows` targets for every other reachable
mode — so a bespoke TE-shifter mechanism would be real engineering for a
benefit that doesn't exist for this specific construction. `mode='estimate'`
with a `gru`/`lstm`/`tcn`/`cnn` embedding on pre-windowed `(N, C, W)` data
remains available for temporal MI outside the transfer-entropy formula
specifically, unaffected by this.

### `shift_windows` now reachable at `mode='conditional'`/`mode='interaction'` (continuous-only)

Both modes compute a chain-rule difference/combination of MI terms built by
concatenating a conditioning variable (`z_data`/`w_data`) onto X along the
channel axis. That concatenation happened *after* windowing, which would
have let X and the conditioning variable reslice independently under
shift — silently misaligning which real time range each one's windows
cover under the same sample index. Fixed by moving the concatenation
*before* windowing when reachable: `z_data`/`w_data` and X now
raw-concatenate into one combined array that flows through the ordinary
paired shift-windows mechanism, so they always shift together.

Scoped to `processor_type_x == 'continuous'` and the conditioning
variable's own processor type also exactly `'continuous'` (not merely
`shift_family(...) == 'regular'`, which would also admit `'categorical'`):
concatenating raw categorical labels infers one shared `n_categories` from
the combined array's max value, silently conflating X's and Z's/W's
category counts if they differ. Also excludes `Conditional(align=
'dual_branch')` and the `rigorous=True` sub-path for both modes (the
latter needs the same chunk-boundary translation as plain `mode='rigorous'`
above, not yet extended to this raw-concat scenario) — none of these are
attempted this pass.

### `shift_windows` now reachable at `mode='rigorous'`

`rigorous`'s bias-correction ladder splits data into `gamma` equal chunks
(more, smaller chunks at higher `gamma`), extrapolating `train_mi` vs.
`gamma` to the infinite-data limit. Chunk boundaries were computed in
*window-index* space, which only makes sense once eager windowing has
already happened. With windowing deferred (raw data + `shift_windows`),
`AnalysisWorkflow._prepare_tasks` now translates each `[lo, hi)`
window-index chunk into a raw sample range that reproduces exactly
`hi - lo` windows under any per-epoch shift (`shift_windowing.
chunk_window_range_to_raw`, using the same margin-reservation logic as
`safe_n_windows`) — each chunk then independently, shift-aware-ly windows
its own raw sub-array, preserving the nesting property the extrapolation
depends on (gamma=2's two chunks are still literally halves of gamma=1's).
Scoped to the contiguous/temporal chunking mode only (the one that
co-occurs with a real windowing processor); `shift_time`'s equivalent for
spike data is a separate, harder problem, not attempted here.

### `shift_windows`/`shift_time` now reachable at `mode='precision'` and `mode='dimensionality'`

Both modes were blocked by the same root cause as `pairwise` before it:
`run.py` windowed the data eagerly, before either mode ever ran, leaving no
raw signal to reslice from. `precision` (a single training run, then
inference-only evaluation of the frozen model) and `dimensionality` (each
split trains independently, compared only on a frozen, shared, pre-shift
held-out view) both needed no new shift mechanism once windowing was
deferred for them — the existing 2-way shift machinery applies unmodified.

- `precision.py` now builds its dataset via the same shared helper
  (`shift_windowing.try_build_shift_windows_dataset`, extracted from
  `task.py`'s inline construction so both call sites build this kind of
  dataset identically) and forwards `shift_time`/`shift_windows` to
  `trainer.train(...)` — previously absent from that call entirely.
- Fixed along the way: `precision`'s corruption sweep read
  `dataset.x_dataset`/`.y_dataset` directly instead of through the frozen
  pre-shift snapshot `Trainer.train()` already returns when shifting was
  active — the same class of bug just fixed for embedding extraction,
  independent of whether shift is ever turned on for this mode.
- `dimensionality.py`'s shared train/test split (computed once, reused
  across every split) now computes its window count analytically
  (`shift_windowing.safe_n_windows`) when windowing is deferred, instead of
  reading a raw sample count that doesn't correspond to window indices —
  everything else (per-split dataset construction, per-split shift
  randomness via the existing per-split RNG reseed) already worked
  unmodified once deferred.

### Fixed: `return_embeddings=True` could read live-shifted data instead of the frozen eval snapshot

When `shift_windows`/`shift_time` is active, `dataset.x_data`/`.y_data`
reflect whichever shift was last applied during training. Embedding
extraction (`task.py`) read them directly, diverging from the canonical,
frozen pre-shift view that `best_model_state` was actually scored against
(everything else — `test_mi`/`train_mi`, spectral metrics, decoder loss —
already reads through that frozen snapshot). `Trainer.train()` now exposes
the snapshot in its results dict when shifting was active; embedding
extraction reads through it when present.

### `shift_windows`/`shift_time` now reachable at `mode='pairwise'`

Each channel pair in `mode='pairwise'` trains independently, with no
cross-pair comparison — the same property that already made `mode='estimate'`
and plain `mode='sweep'` safe to extend. `analysis/pairwise.py` now accepts
raw, unwindowed per-channel data and defers windowing to each pair's own
dispatch (reusing `task.py::run_training_task`'s existing deferred-windowing
path) instead of requiring an already-windowed array up front. This
supersedes the exclusion noted below ("Temporal window shifting: plain-sweep
reachability...").

### Temporal window shifting: renamed, on by default, ramp removed

`epoch_window_shift`/`random_time_shifting` are renamed to `shift_windows`/
`shift_time` (matching `Training`'s other verb+noun boolean flags, e.g.
`use_amp`/`track_embeddings`) and both now **default to `True`** wherever
they apply, since extensive testing showed genuinely better-generalizing
models (better held-out test MI, especially in the small-sample regime,
with the un-shifted baseline hitting a hard ceiling no amount of extra
training crosses) with no case where it hurts. If `n_epochs`/`patience`
need adjusting for a given dataset, the existing "under-trained lower
bound" warning already flags it; it isn't auto-scaled.

- **Breaking rename**: `epoch_window_shift` → `shift_windows`,
  `random_time_shifting` → `shift_time`, throughout the public API,
  internal helpers, and tests. `EpochWindowShifter`/
  `PairedEpochWindowShifter` (`neural_mi/data/shift_windowing.py`) are
  renamed to `WindowShifter`/`PairedWindowShifter`.
- **`shift_time`'s `epochs_to_max_shift` warm-up ramp is removed
  entirely**, not deprecated — it measured no benefit across several ramp
  lengths and added a parameter with nothing left for it to control once
  gone. Both mechanisms now shift at full magnitude from epoch 0, matching
  `shift_windows`'s existing (unramped) behavior.
- **`shift_windows`'s shift range no longer depends on `step_size`**: it's
  drawn from `[0, window_size)` rather than `[0, step_size)`. Byte-identical
  to before whenever `step_size == window_size` (the common case, since
  `step_size` usually isn't set); only changes behavior (more conservative,
  fewer windows) when `step_size` is explicitly set smaller than
  `window_size`.
- Flipping the default required a companion fix in `run.py`: the
  "has no effect for this configuration" warnings now only fire when the
  user explicitly set the flag (reusing the existing `_pre_default_keys`
  explicit-vs-defaulted tracking), so a schema-defaulted `True` that
  doesn't apply to a given pair stays silent instead of warning.

### Fixed: `random_time_shifting`/`epoch_window_shift` could leak into the reported estimate

Both mechanisms are meant to affect training dynamics only. They didn't:
the final `test_mi`/`train_mi` (and per-epoch history used for early
stopping and best-epoch selection, decoder reconstruction loss, spectral
metrics, per-epoch embedding tracking) was evaluated against
`dataset.x_dataset`/`.y_dataset` as they stood *after* the epoch loop
ended — i.e. whichever shift happened to be applied at the end of the last
epoch trained, which is essentially never the same shift that was in
effect when the best-epoch checkpoint was actually selected. The reported
number therefore depended partly on incidental timing, not just model
quality. Live comparison for one case: -0.0554 nats (stale-shift eval,
what the old code produced) vs. -0.0645 nats (the correct, canonical-view
number) — a real, non-rounding difference.

Fixed in `neural_mi/training/trainer.py`: a frozen snapshot of the data
(taken before any shift) plus the original, non-drifting test/train-eval
index arrays are now used for every evaluation/diagnostic read; training
batches still read the live, currently-shifted data. For
`random_time_shifting` this closes a second, related gap:
`SubsetView.indices` for a real temporal dataset re-derives from stored
time ranges on every rebuild (the ordinary, now-bounded edge effect from
the SubsetView fix below), so even with frozen *content* the *index set*
itself could still drift — evaluation now uses the original index arrays
directly, sidestepping `SubsetView`'s live-tracking machinery entirely for
this purpose. Verified via a live before/after re-evaluation matching the
trained model against an independently-reconstructed canonical view, for
both mechanisms, down to floating-point equality.

### Temporal window shifting: plain-sweep reachability, cross-unit warning, honest default

Small follow-ups to the shift-coverage work below.

- **`epoch_window_shift`/`random_time_shifting` now reachable at plain
  (non-processor-swept) `mode='sweep'`**, not just `mode='estimate'` — any
  mode dispatching independent training runs from the same raw data
  qualifies equally. `mode='pairwise'` is deliberately excluded: despite
  also being "independent sub-runs," its per-channel dispatch needs an
  already-windowed array to slice channels from, a real restructuring of
  `pairwise.py` rather than a gating change — flagged, not attempted.
- **New warning in `create_dataset`**: pairing `spike` with `continuous`/
  `categorical` when the regular-grid side lacks `sample_rate` now warns
  that window alignment may be meaningless, independent of whether any
  shift is requested — `PairedTemporalDataset` combines both sides'
  temporal extents via plain numeric `min`/`max`, which silently produces
  wrong results if the two sides aren't already in the same time unit.
- **Fixed a misleading default**: `Trainer.train()`'s own signature said
  `random_time_shifting: bool = True`, while the real, user-facing default
  (enforced by `task.py`, always passed explicitly) was already `False`.
  No caller relied on the naked default taking effect on temporal data
  (verified) — this is a same-behavior, honesty-only fix.

### Temporal window shifting: categorical/mixed-pair/spike coverage, and a SubsetView correctness fix

Extends the `epoch_window_shift`/`random_time_shifting` work below to more
`processor_type` pairs, and fixes a real bug found while doing so. See
`NEURALMI_REFERENCE.md`'s "Temporal Window Shifting" section for the full
per-pair reachability table.

- **`epoch_window_shift` now covers the whole "regular grid" family**:
  `categorical`+`categorical` and `continuous`+`categorical` (either order),
  not just `continuous`+`continuous`. Categorical data is re-encoded
  (`majority_vote`/`probability`/`full_trajectory`) via a new vectorized
  step in `neural_mi/data/shift_windowing.py` after each reslice, matching
  `CategoricalWindowDataset`'s three encodings exactly (verified
  byte-identical at shift=0). Also fixes a latent bug: `window_size`/
  `step_size` in `processor_params` are in seconds whenever `sample_rate`
  is set, but were previously passed straight to `torch.unfold` (which
  requires an integer sample count) — would have crashed with a confusing
  `TypeError`. Now converted per-side via each side's own `sample_rate`,
  which also makes X and Y correctly handle *different* sample rates.
- **`random_time_shifting` is now reachable at `mode='estimate'`** for
  `spike`+`spike` pairs (previously only `mode='lag'`/processor-swept
  `mode='sweep'`), and for mixed `spike`+continuous/categorical pairs when
  the non-spike side has `sample_rate` set (required so a shift value means
  the same real time on both sides; without it, the pair is left unshifted
  with an explanatory warning rather than silently misaligned).
- **`SpikeWindowDataset`/`BinnedSpikeDataset` windowing vectorized**: the
  Python-level `for w in range(n_windows)` two-pointer loop is replaced
  with two `np.searchsorted` calls plus a vectorized ragged-to-flat scatter
  — verified byte-identical to the original loop across overlapping,
  non-overlapping, sparse, and empty-neuron cases.
- **Fixed: `SubsetView` eval-subset bug** (`neural_mi/training/trainer.py`).
  The training-evaluation subsample (`train_eval_idx`, used for the
  reported train MI and `eval_train`'s per-epoch tracking) was built via
  `np.random.choice` — a scattered sample that `SubsetView` can only
  represent as thousands of degenerate zero-width time ranges, which
  collide or drop en masse on the very next window rebuild (observed: up
  to 100% loss on a single shift). Root-cause fixed, not gated around: the
  eval subsample is now built from proportional *contiguous* sub-chunks of
  the train split's own contiguous segments (`Trainer._select_train_eval_indices`),
  the same representation `train_view`/`test_view` already handle safely.
  Also closes a separate, sharper latent risk where the `eval_train`
  per-epoch subset bypassed `SubsetView` entirely and could index past the
  end of a rebuilt dataset. This was a pre-existing bug affecting *any*
  processor type through the already-shipped `mode='lag'`/processor-swept
  `mode='sweep'` paths, not something this pass introduced — fixing it
  benefits existing callers too.

### `Training(epoch_window_shift=True)`: cheap per-epoch window-tiling shift for regularly-sampled data

New, narrower alternative to `random_time_shifting` for the common case:
regularly-sampled data windowed via a fixed `window_size`/`step_size`.
`random_time_shifting` (gated on `PairedTemporalDataset`) rebuilds the
entire windowed array via `np.interp` on every shift, at a cost independent
of shift size (confirmed: shift=0 costs the same as shift=10), and has a
separate bug where the training-evaluation subset loses over half its
windows on the first rebuild regardless of shift magnitude. `epoch_window_shift`
sidesteps both: for a regular grid, shifting which sample starts the tiling
is a plain re-slice (`neural_mi/data/shift_windowing.py`'s
`EpochWindowShifter`, `torch.Tensor.unfold`-based, no interpolation, no
time-vector, no `SubsetView`), with the window count held fixed across
every shift so train/test/eval splits stay valid throughout. No ramp-up
schedule (shifts at full magnitude from epoch 0) — `epochs_to_max_shift`-style
ramping showed no measurable accuracy benefit in direct testing, across
ramp settings from 1 to 40 epochs. Benchmarked against
`random_time_shifting` (5-seed shared-latent Gaussian oracle,
`mode='estimate'`): comparable or faster wall-clock (39.1s ± 1.2s vs. the
old mechanism's 50.4s ± 16.7s baseline — also far more consistent, no
interpolation-cost variance), a real train/test-gap reduction (+0.196 ->
+0.138), and zero eval-subset warnings. Wired up for `mode='estimate'` with
a `continuous` processor only for this pass; extending reach to more modes
is a natural follow-up, not bundled in. New
`_warn_if_epoch_window_shift_dead` (`run.py`) mirrors the existing
`random_time_shifting` reachability warning.

### `DualBranchEmbedding` and `Conditional(align='dual_branch')`: MI rate, instantaneous exchange, directed information rate

The three remaining quantities in the taxonomy (`THEORY.md` §11) all need
$A$ and $C$ at genuinely different window lengths, beyond
`mode='conditional''`'s existing small trim tolerance. New
`DualBranchEmbedding` (`neural_mi/models/embeddings.py`), used via
`custom_embedding_cls=DualBranchEmbedding`: two independent sub-embedding
networks, one per input length, fused by a small MLP, replacing what would
otherwise require zero-padding the shorter array. New
`Conditional(align='dual_branch')` opt-in (`neural_mi/config.py`,
`neural_mi/analysis/conditional.py`) builds the "X-role" data as a tuple
`(a_data, c_data)` instead of concatenating; `align=None` (the default)
keeps today's concatenation-and-trim behavior byte-for-byte unchanged.

Threading a tuple through the pipeline touched every layer between data and
training: `StaticDataset`, `PairedDataset._align_datasets`, `ParameterSweep`,
`analysis/task.py`'s dim computation, `Trainer`'s batch-slicing (new
`_batch_size_of`/`_to_device`/`_index_batch` helpers), and the critic layer's
`_compute_embeddings_chunked`/`HybridCritic.forward` (new
`_batch_size_of`/`_device_of`/`_slice_batch` helpers), each a small,
mechanical `isinstance(x, tuple)` branch. `rigorous.py` itself needed no
changes: Z rides along via the existing `extra_data` mechanism, and the
tuple is assembled only at the `_cmi_rigorous_scalar` boundary. `_ensure_cpu`
(`neural_mi/utils.py`) now recurses into tuples, closing a real
`n_workers > 1` spawn-boundary risk (a GPU/MPS-resident tuple element would
otherwise silently never reach CPU before pickling).

New `neural_mi.mi_rate`, `neural_mi.instantaneous_exchange`,
`neural_mi.directed_information_rate` convenience functions
(`neural_mi/quantities.py`), each building the right $A$/$B$/$C$ arrays and
requiring a `DualBranchEmbedding`-configured `model=` (raises a clear
`ValueError` upfront otherwise). Directed information rate is estimated
directly rather than via its exact $\text{TE} + $ instantaneous-exchange
decomposition, to avoid compounding transfer entropy's small-residual
fragility into an otherwise well-behaved quantity; the identity is a
test-suite cross-check only. `use_variational=True` and `mode='sweep'`'s
`max_samples_per_task` are explicitly unsupported with `DualBranchEmbedding`,
raising a clear error rather than a silent wrong result.

### New `mode='interaction'`: interaction information

Computes `II = I(X,W;Y) - I(X;Y) - I(W;Y)` via `Interaction(w_data=...)`, new
`neural_mi/analysis/interaction.py`. The one quantity in the taxonomy
(`THEORY.md` §12) that isn't a single conditional-MI call, three separate MI
estimates combined by a formula, reusing `_joint_marginal_difference` once
plus a new `_single_mi_mean` helper for the standalone `I(W;Y)` term (three
sweeps total, not four). New `Interaction` config dataclass
(`neural_mi/config.py`, mirrors `Conditional`'s `z_*` split), new
`MODE_KWARGS_SCHEMA['interaction']` entry, new `Results.plot()`/`summary()`
branches (a 4-bar chart of the three components plus II, correctly handling
II's sign since it's the one quantity here that can legitimately be
negative). Works with `rigorous=True` and `permutation_test=True`, same
mechanics as `mode='conditional'`. New
`neural_mi.interaction_information(...)` convenience function.

### `mode='transfer'`: conditional transfer entropy via `Transfer(w_data=...)`

`Transfer` (`neural_mi/config.py`) gains `w_data`/`w_time`/`w_processor_type`/
`w_processor_params`, mirroring `Conditional`'s existing `z_*` split. When
`w_data` is provided, `run_transfer_entropy` (`neural_mi/analysis/transfer.py`)
folds a third signal's history ($W_{past}$, built the same way as
$X_{past}$/$Y_{past}$) into both the joint and marginal conditioning arrays,
computing $\text{TE}_{X\to Y}(W) = I(X_{past}; Y_0 \mid Y_{past}, W_{past})$
instead of plain TE, see `THEORY.md` §11. `w_data=None` (the default) is
byte-for-byte identical to before this parameter existed. Works with
`rigorous=True`: `_te_rigorous_scalar` now accepts and forwards `w_data`,
chunked per-gamma via the same `extra_data` mechanism `z_data` already uses
for `mode='conditional'`'s rigorous path. New
`neural_mi.conditional_transfer_entropy(...)` convenience function.

### `neural_mi/quantities.py`: named convenience functions for temporal information quantities

Five unconditioned $I(A;B)$ quantities on offset slices of one or two raw
time series (`active_information_storage`, `excess_entropy`,
`instantaneous_mi`, `cross_predictive_information`, `block_mi`), see
`THEORY.md` §11 for definitions and `NEURALMI_REFERENCE.md` §13 for the API.
Each is a thin wrapper around `mode='estimate'`, no new estimation mechanism;
discoverability lives at this convenience-function layer rather than growing
the `mode=` enum, since `mode=` tracks estimation mechanism, not scientific
question. New `neural_mi/analysis/offsets.py` generalizes the sliding-window
construction already used internally by `mode='transfer'`
(`build_past_future`, `build_cross_offset`) for the single- and
unconditioned-two-signal cases. Each function's construction parameter (`k`,
`past_k`, `window_size`) accepts an iterable to dispatch a parallel sweep
(new `neural_mi/parallel.py`'s `dispatch_tasks`, the same `spawn`-pool idiom
already used independently in `rigorous.py`/`dimensionality.py`/`pairwise.py`/
`sweep.py`, factored into one shared helper) and returns a `DataFrame`.

### `mode='dimensionality'`: cross-run-stable directions of shared structure

`mode='dimensionality'` (`neural_mi/analysis/dimensionality.py`, `neural_mi/config.py`,
`neural_mi/defaults.py`, `neural_mi/utils.py`, `neural_mi/visualize/plot.py`,
`neural_mi/results.py`) does not report a scalar dimensionality count: a nonlinear
encoder given more embedding capacity than the number of genuinely shared latent
factors can construct combinations of them that are spectrally indistinguishable from
genuine factors, so no measure of a single trained spectrum can be trusted as an exact
count. See `THEORY.md` §6 for the full reasoning. The mode instead reports:

- **A no-training regime diagnostic** (`compute_regime_diagnostic` in `utils.py`):
  whether each view's raw channel correlation structure looks separable-like or
  entangled-like, attached as `result.details['regime_x']`/`['regime_y']`.
- **Cross-run-stable directions**: a modest-capacity (`embedding_dim=8` default) Hybrid
  Critic embedding is trained `n_splits` independent times (default 3, min 2); each
  rank of the resulting cross-covariance rotation is checked for reproducibility across
  every pair of runs on held-out data (`stability_threshold`, default `0.7`) and for
  strength above a noise floor relative to the top rank (`min_strength_fraction`,
  default `0.05`, independent of and catching what the correlation check alone misses).
  Adjacent ranks too close in strength to individually order (`degeneracy_ratio_threshold`,
  default `1.3`) are reported as a group. Output: `result.details['stable_directions']`,
  `['stable_but_degenerate_groups']`, `['n_stable_total']`, `['stability_per_rank']`.
- **Convergence gating**: `result.details['converged']` is `True` only if every
  independent run actually converged; a `UserWarning` names any that didn't.
- **`pr_eig`/`pr_singular`** remain in `result.dataframe`/`result.details['raw_results']`
  as a labeled secondary diagnostic, not the mode's answer.
- **A lightweight ceiling-proximity warning** (`ceiling_mi_fraction`, default `0.85`,
  informational only) when the underlying MI estimate nears its InfoNCE evaluation
  ceiling (`log(eval_size)`); no automatic remediation is applied.
- **`shared_encoder`** defaults to `True` only for intrinsic mode (`y_data=None`,
  splitting one dataset in half) and `False` for interaction mode (two views) —
  previously defaulted `True` unconditionally regardless of sub-mode.
- **`Dimensionality` config**: `split_method`, `n_splits`, `lag`, `channel_indices_x`,
  `stability_threshold`, `degeneracy_ratio_threshold`, `min_strength_fraction`,
  `ceiling_mi_fraction`.
- **Plotting**: `plot_dimensionality_curve(details, ax, show, **kwargs)` — a per-rank
  bar chart (stable / stable-but-degenerate / not-stable), replacing the previous
  sweep-curve-shaped plot. Takes `result.details`, not `result.dataframe`. Not supported
  by `Results.compare()` (overlaying several isn't well-defined for this chart shape).

### Smaller fixes from the same broad-audit pass

- `validation.py`'s `DataValidator._validate_type` crashed with an unrelated `AttributeError:
  'list' object has no attribute 'dtype'` for `x_data`/`y_data` passed as a plain Python list
  with `processor_type='continuous'`/`'categorical'` — lists have no `.dtype`, and `run()`'s own
  docstring documents `list` as an accepted input type. Fixed by converting the list to an array
  once for the numeric-dtype check (mirroring what `create_dataset` does downstream anyway), with
  a safe fallback if the list is genuinely malformed/ragged.
- `data/handler.py`'s `create_dataset`: when `processor_type_x=None` (X pre-processed) is paired
  with a windowed `processor_type_y`, `window_size` was always read from (nonexistent)
  `processor_params_x`, silently resolving to `None` and raising a misleading
  `"window_size must be provided"` even when the user correctly supplied it in
  `processor_params_y`. Fixed to fall back to Y's `window_size` when X has none. Fixing that
  surfaced a separate, more fundamental issue it had been masking: pairing a genuinely
  pre-processed/static X with any windowed Y can never work (`StaticDataset` has no temporal
  extent for `PairedTemporalDataset` to align windows against), which previously surfaced as an
  opaque `AttributeError: 'StaticDataset' object has no attribute 'get_temporal_extent'` deep in
  `PairedTemporalDataset._initialize_windows`. Added an explicit, actionable `ValueError` for this
  combination instead. (The common case — `processor_type_y` left unset so it inherits
  `processor_type_x` — is unaffected either way.)
- `Results.plot()` for `mode='pairwise'`: the channel-count-aware default figure sizing
  (`visualize.plot`'s formula, ~0.65in/channel) was dead code — the generic top-level axes
  creation shared by most other modes ran first, consuming `figsize` and setting `ax` before the
  pairwise-specific branch ever checked either, so every pairwise heatmap used the generic
  `(10, 6)` figure regardless of matrix size. Fixed by adding `'pairwise'` to the set of modes
  that build their own figure (previously only `'dimensionality'`).
- `analysis/precision.py`: corrected a comment claiming `dataset_device` defaults to `'auto'`
  (co-located with the compute device) for `mode='precision'` — `ParameterValidator.apply_defaults()`
  always pre-fills it with the schema's global default (`'cpu'`) before this code runs, so that
  fallback was unreachable through the public `run()` API. Performance-only, no correctness impact;
  comment now describes the actual behavior and how to opt into the co-located mode explicitly.

### `random_seed` did not actually reproduce results, even with `n_workers=1`

Found during a follow-up broad-audit pass — a significant bug for a library whose docs promise
"full reproducibility only with n_workers=1". `ParameterSweep._prepare_tasks` (`analysis/sweep.py`)
and `AnalysisWorkflow._prepare_tasks` (`analysis/rigorous.py`, plain `mode='rigorous'`) built each
task's `run_id` with a fresh `str(uuid.uuid4())` prefix on *every* call. `analysis/task.py`'s
per-task seeding then hashed that `run_id` string to derive the actual training seed — so the
effective seed differed on every single `run()` invocation regardless of an explicit
`random_seed`, even single-process (`n_workers=1`). Verified: two back-to-back
`nmi.run(..., seed=42, n_workers=1)` calls on identical data produced different `mi_estimate`
values. Affects every mode that builds tasks via `ParameterSweep`/`AnalysisWorkflow` (`estimate`,
`sweep`, `dimensionality`, `rigorous`, `conditional`, `transfer`, `pairwise`); `mode='lag'` was
unaffected, since it already builds fully deterministic ids itself.

Fixed by seeding from a separate, purely deterministic `_seed_key` (built from each task's
combination/gamma/subset index, stripped before the task's result dict is returned) instead of
the display-only `run_id`. Different tasks within one sweep/rigorous run still get distinct
seeds — only the *same* task across separate `run()` calls now reproduces identically.
Regression tests in `tests/test_reproducibility.py` (confirmed to fail against the pre-fix code).

### Rigorous conditional/transfer: nats-to-bits unit conversion bug

Found during a follow-up broad-audit pass. `mode='conditional'`/`mode='transfer'` with
`rigorous=True` had two unit-conversion bugs stacked in the same few lines of `run.py`:

1. `_convert_mi_units`'s dict branch only converted a fixed list of scalar keys
   (`_MI_SCALAR_KEYS`) that did **not** include `mi_corrected`/`mi_error`/`mi_error_pred`/`slope`
   — so `result.mi_estimate` and `result.details['mi_error']` (etc.) stayed in **nats** even with
   the default `output_units='bits'`. (These same keys were already converted correctly in the
   DataFrame and list-of-dicts branches, and in plain `mode='rigorous'` via a different code path
   — this only affected the flat scalar-rigorous dict returned by
   `run_rigorous_scalar_analysis`.)
2. Separately, `raw_results_df` was converted once *inside* that same `_convert_mi_units` call
   (the dict branch recurses into it), then popped and converted a **second** time — silently
   inflating `result.dataframe['train_mi']` by an extra factor of `NATS_TO_BITS` (≈44% too high)
   instead of the correct single conversion.

Fixed by adding the four missing keys to `_MI_SCALAR_KEYS` and removing the redundant second
`_convert_mi_units` call at both call sites (`mode='conditional'` and `mode='transfer'`).
Verified via a mocked-training end-to-end test through `nmi.run()` confirming an exact
single-factor nats→bits ratio; regression tests added in
`tests/test_conditional_transfer_rigorous.py::TestRigorousConditionalTransferUnitConversion`
(confirmed to fail against the pre-fix code before landing the fix).

### Categorical processor no longer requires pre-cast integer data

`processor_type='categorical'` raised `TypeError: ... must be integer type` for any non-integer
numeric input (e.g. `float64` category labels), even though the underlying
`CategoricalWindowDataset` already auto-relabels non-integer data to consecutive integer category
codes via `np.unique` — the block was a separate, earlier `DataValidator` check
(`validation.py`) that pre-empted the working code path before it ever ran. (`z_data` for
`mode='conditional'` was unaffected either way — it bypasses `DataValidator` entirely.) Removed
the redundant check; `CategoricalWindowDataset` now also logs a warning when it performs the
relabeling, so silently-remapped category codes aren't a surprise. Non-numeric input (e.g.
strings) is still rejected, as before.

### `results.plot()` support for multi-parameter sweeps

`mode='sweep'`/`mode='lag'` with 2+ swept parameters (excluding `run_id`) previously plotted MI
against only the *first* swept parameter, silently discarding the rest — the aggregated
dataframe had a column per parameter, but `result.plot()` always resolved a single
`sweep_var` and fed it to a 1-D line plot, producing a connected line with multiple y-values
stacked at the same x position and no indication a second parameter existed.

`Results.plot()` now auto-selects a plot kind from how many parameters were actually swept
(`result.params['sweep_group_vars']`, newly threaded through from `run.py`'s sweep/lag
aggregation): 1 parameter keeps the existing line plot unchanged; 2 parameters default to a new
heatmap (`visualize.plot.plot_sweep_heatmap`, one param per axis, MI as colour); 3+ default to a
new grouped bar chart (`visualize.plot.plot_sweep_bar`, one bar per parameter combination). All
three are selectable explicitly via `result.plot(kind='line'|'heatmap'|'bar')`; `kind='heatmap'`
raises a clear error if the result didn't sweep exactly 2 parameters. `Results.compare()` now
raises a clear error for multi-parameter sweep results (overlaying is only well-defined for a
shared 1-D x-axis) instead of silently repeating the same first-parameter-only behavior.

### Parallelization fixes: rigorous conditional/transfer and pairwise modes

Two real bugs where `n_workers > 1` silently had no effect, both found while auditing
"does every mode with multiple independent runs actually parallelize them":

- `mode='conditional'`/`mode='transfer'` with `rigorous=True` (bias-corrected CMI/TE with a
  confidence interval) ran its ~55-task gamma-subset loop as a plain sequential Python `for`
  loop in `run_rigorous_scalar_analysis` (`analysis/rigorous.py`) — it didn't even accept an
  `n_workers` argument, unlike plain `mode='rigorous'`, which already dispatched the same
  55 tasks to a multiprocessing pool. Root cause: the per-task callables were local closures
  defined inside `run.py`, which can't be pickled for a `multiprocessing` 'spawn' pool. Fixed
  by promoting them to top-level, picklable functions (`_cmi_rigorous_scalar` in
  `analysis/conditional.py`, `_te_rigorous_scalar` in `analysis/transfer.py`) and giving
  `run_rigorous_scalar_analysis` a real `n_workers` parameter that dispatches the gamma-chunk
  tasks to a `Pool`, exactly like `AnalysisWorkflow.run()` already does for plain rigorous mode.
- `mode='pairwise'` looped over channel pairs sequentially in Python; `n_workers` only ever
  affected a *single pair's* internal sweep (normally 1 task with no `sweep_grid`), so the
  whole MI matrix computed serially regardless of `n_workers` — even though
  `NEURALMI_REFERENCE.md`'s own example already used `n_workers=8`. Fixed in
  `analysis/pairwise.py`: channel pairs are now dispatched to a `Pool(n_workers)` (one pair per
  worker) when there's more than one pair, with each pair's own inner sweep forced to
  `n_workers=1` to avoid nested pools — the same outer-loop-gets-workers convention already
  used for `dimensionality` mode's channel-split parallelization.

Also corrected a stale doc claim in `NEURALMI_REFERENCE.md` that sweeps parallelize via
`concurrent.futures.ProcessPoolExecutor` — the actual (and unchanged) mechanism is a
`torch.multiprocessing` 'spawn'-context `Pool`.

### Pre-submission cleanup pass

A full correctness, documentation, and tutorial-accuracy audit ahead of submission: every
source module reviewed against its own tests, every tutorial re-executed end-to-end, and all
front-facing docs (README, `NEURALMI_REFERENCE.md`, the Sphinx tutorials index) reconciled
against the live API. Full suite green throughout (638 passed / 1 skipped).

**Real bugs found and fixed**, all pre-existing and surfaced by actually re-running the
tutorials rather than trusting stale cached notebook outputs:
- `analyze_mi_heatmap` (`neural_mi/visualize/plot.py`) crashed when the significant-MI
  contour list was non-empty but contained only degenerate (empty or single-point) segments.
- `analysis/precision.py`'s `details['precision_tau']` uses `None`, never `np.nan`, as its
  "not found" sentinel (confirmed against its only other consumer, `results.py`, which has
  always checked `is not None`). Tutorial 6 and `NEURALMI_REFERENCE.md` both assumed
  `np.nan` and called `np.isnan()` on it, which raises on `None` — fixed in both, plus the
  `precision.py` docstring that made the same wrong claim.
- `mode='conditional'` concatenates X and Z's windowed tensors along the channel axis,
  which requires matching window-size dimensions — but every `z_processor_type='categorical'`
  encoding collapses that axis to the category count, not `window_size`, so it could never
  satisfy the shape check for a Z with more than one category (using the same `window_size`
  across X/Y/Z, as Tutorial 7 previously advised, did not fix this). Fixed in
  `run.py`/`analysis/conditional.py`: `'majority_vote'`/`'probability'` (window-constant
  per-category summaries) are folded into channels and broadcast across X's window;
  `'full_trajectory'` (genuine per-timepoint resolution) is folded into channels with its
  real window axis restored. Surfaced two further, separate processor-level discrepancies
  along the way, both reconciled with a tight, warned, exactly-1-sample trim in
  `analysis/conditional.py` rather than raising: `ContinuousWindowDataset` reserves a
  deliberate "+1" interpolation-edge buffer sample that `CategoricalWindowDataset` doesn't
  need, so a full-resolution categorical Z's window *size* can be 1 short of X's; and the two
  processors' different window-*coverage*-validation implementations (searchsorted-based vs.
  a two-pointer scan) can disagree on a boundary window's validity, so their window *counts*
  can differ by 1 too (the same truncate-to-shorter precedent `create_dataset` already uses
  when aligning X/Y streams of different duration — see Tutorial 2). A genuinely different
  `window_size` or duration still raises in both cases.
- Several `nmi.run()` calls across Tutorials 1, 3, and 8 were missing `show_progress=False`
  (Tutorials 4-7 were already fixed in an earlier pass), so their tqdm progress bars got
  captured as inert, non-updating text/widget clutter in the saved notebook — worst case one
  frozen bar per loop iteration (Tutorial 3's 7-value `window_size` sweep alone had 7). Added
  across all 9 remaining call sites.
- `permutation_test=True`'s own internal progress bar (`run.py`'s `_run_permutation_test`,
  `desc="Permutation test"`) never read `show_progress` at all, so it rendered regardless of
  the outer `nmi.run(..., show_progress=False)` setting — the gap that made Tutorial 8's two
  permutation-test demo cells keep showing widget clutter even after the fix above. Both
  `tqdm(...)` call sites now pass `disable=not show_progress`; regression coverage added in
  `tests/test_permutation.py::TestPermutationTestProgressBar`.
- `mode='rigorous'` plotting had three related bugs in `results.py`/`visualize/plot.py`.
  `Results.plot(show=False)` didn't actually suppress the render — `show` was never forwarded
  to `plot_bias_correction_fit`, which defaulted to `show=True` and called `plt.show()`
  regardless, closing the figure in Jupyter's inline backend before any post-hoc edits to the
  returned `ax` could take effect. Fixed by forwarding `show=show`. Reliability was only ever
  annotated on the plot when `is_reliable=False`, with the reason hardcoded to always say
  `leverage_warning` even when `fit_quality_warning` (or too few surviving gamma points, which
  sets neither flag) was the actual cause — now annotated symmetrically (a green "reliable" box
  when `True`) with the reason derived from the real flags. `plot_bias_correction_fit` accepted
  `label`/`color` kwargs but silently ignored them (swallowed into unused `**kwargs`), so
  `Results.compare()` for rigorous mode couldn't visually distinguish overlaid results — every
  result rendered in the same hardcoded gray/black/red with duplicate generic legend entries.
  Both kwargs are now respected; `compare()` also gained a per-result reliability text box and
  now forces `show=False` on each per-result call regardless of the outer flag (letting it
  default to `True` mid-loop closed the shared axes after the first result, truncating the
  overlay). Regression coverage added in `tests/test_visualize_extended.py`.
- Spectral/participation-ratio tracking was scattered across five knobs at three
  different reachability levels (`Output.spectral_mode`, plus internal-only
  `track_spectral_metrics`/`spectral_output`/`return_spectrum`/`spectral_whitening`
  keys with no dataclass field to set them directly) — `return_spectrum` in
  particular was real and documented, just stranded in a flat `base_params` table
  disconnected from the `Output`/`Training` reference a user would actually check.
  `mode='dimensionality'` also had its own separate, completely unreachable
  `spectral_mode` parameter (`analysis/dimensionality.py`) that the public
  `Dimensionality` config rejected outright — dead code. Collapsed to one knob,
  `Output.track_spectral_history` (default `False`): `pr_eig`, `pr_singular`, and
  the raw cross-covariance spectrum (singular values) are now always available in
  `result.details` from the best epoch, at no extra cost — they were already being
  computed as a byproduct of the participation-ratio calculation and simply weren't
  being kept. `track_spectral_history=True` additionally records the same three
  values at every epoch in `spectral_metrics_history`. `effective_rank`/
  `spectral_entropy` were dropped from both paths (cheaply derivable from the raw
  spectrum if ever needed). `spectral_whitening` (how the covariance is whitened
  before SVD) is unrelated and untouched.
### Added

- **`benchmarks/vs_classical_estimators.ipynb`**: compares `NeuralMI` against the KSG
  estimator and geometric intrinsic-dimension estimators (MLE, TwoNN) on problems chosen to
  be hard for them — not a tutorial, but useful for deciding whether a neural estimator is
  the right tool for a given dataset.

### API redesign — flat keywords → typed config objects (`run()`)

`nmi.run()` moved from a ~74-parameter flat signature to a small set of grouped,
typed config objects (`neural_mi/config.py`). This is a **hard break**: the flat
keywords are removed and now raise a `TypeError`. Every config field defaults to
`None` (unset → dropped), so `BASE_PARAMS_SCHEMA` remains the single source of
defaults and `run(x, y)` still behaves identically to before. Kept as a private
`_run_flat` engine; the new `run()` lowers configs onto it.

**Migration reference (old flat keyword → new location):**

| Old (flat) | New |
|---|---|
| `base_params={'embedding_dim':.., 'hidden_dim':.., 'n_layers':.., 'critic_type':.., 'dropout':.., 'norm_layer':.., 'use_spectral_norm':.., 'shared_encoder':.., 'embedding_model':.., 'custom_critic':.., 'custom_embedding_cls':.., 'use_decoder':.., 'pytorch_predefined':.., ...}` | `model=Model(...)` |
| `base_params={'n_epochs':.., 'learning_rate':.., 'batch_size':.., 'patience':.., 'optimizer':.., 'optimizer_params':.., 'scheduler':.., 'scheduler_params':.., 'gradient_clip_val':.., 'use_amp':.., 'eval_train':.., 'peak_fraction':.., 'max_eval_samples':.., 'train_subset_size':.., 'save_best_model_path':.., 'augmentation_params':.., 'dataset_device':.., ...}` | `training=Training(...)` |
| `n_epochs=`, `batch_size=`, `shared_encoder=`, `dropout=`, `norm_layer=`, `optimizer=`, `optimizer_params=`, `scheduler=`, `scheduler_params=`, `use_amp=`, `use_spectral_norm=`, `gradient_clip_val=`, `eval_train=`, `peak_fraction=`, `max_eval_samples=`, `train_subset_size=`, `save_best_model_path=`, `custom_critic=`, `custom_embedding_cls=` (top-level shortcuts) | the matching field on `model=Model(...)` / `training=Training(...)` |
| `processor_type_x=`, `processor_params_x=`, `processor_type_y=`, `processor_params_y=`, `x_time=`, `y_time=` | `processing=Processing(x=, x_params=, y=, y_params=, x_time=, y_time=)` |
| `split_mode=`, `train_fraction=`, `n_test_blocks=`, `split_gap_fraction=`, `train_indices=`, `test_indices=` | `split=Split(mode=, train_fraction=, n_test_blocks=, gap_fraction=, train_indices=, test_indices=)` |
| `estimator=`, `estimator_params=` | `estimator='name'` **or** `estimator=Estimator(name=, params=)` |
| `output_units=`, `spectral_mode=`, `return_embeddings=`, `track_embeddings=`, `return_rotated_embeddings=`, `rotated_embeddings_whitening=`, `rotated_embeddings_per_epoch=`, `return_rotation_matrices=`, `max_index_reduction=`, `x_name=`, `y_name=`, `channel_names_x=`, `channel_names_y=` | `output=Output(units=, spectral_mode=, return_embeddings=, ..., x_name=, channel_names_x=)` |
| `random_seed=` | `seed=` |
| `delta_threshold=`, `min_gamma_points=`, `confidence_level=`, `gamma_range=`, `residual_threshold=`, `r2_threshold=`, `leverage_threshold=` (rigorous) | `rigorous=Rigorous(...)` |
| `tau_grid=`, `corrupt_target=`, `corruption_method=`, `n_noise_samples=`, `threshold_ratio=` (precision) | `precision=Precision(...)` |
| `lag_range=`, `equalize_n=` (lag) | `lag=Lag(...)` |
| `history_window=`, `prediction_horizon=`, `bidirectional_te=` (→ `bidirectional`), `rigorous=`, `gamma_range=` (transfer) | `transfer=Transfer(...)` |
| `split_method=`, `n_splits=`, `channel_indices_x=` (dimensionality) | `dimensionality=Dimensionality(...)` |
| `z_data=`, `z_time=`, `z_processor_type=`, `z_processor_params=`, `rigorous=`, `gamma_range=` (conditional) | `conditional=Conditional(...)` |
| `mode=`, `sweep_grid=`, `n_workers=`, `device=`, `verbose=`, `show_progress=`, `permutation_test=`, `n_permutations=` | **unchanged** (still top-level) |

Notes: mode-specific configs are named to match `mode` and only the matching one is
used (a stray one warns). `bidirectional_te` was renamed to `Transfer(bidirectional=)`.
Anywhere a config is accepted, a plain `dict` with the same field names also works
(e.g. `training={'n_epochs': 50}`). The 12 config classes are exported from
`neural_mi`. Full suite green (541 passed / 1 skipped) on the new API.

### Changed

- **Participation-ratio metrics renamed: `pr_eig` / `pr_singular`** (repo-wide): the vague, inconsistently-named `participation_ratio` / `pr_covariance` / `participation_ratio_singular` are gone. `pr_eig` = `(Σσᵢ²)²/Σσᵢ⁴` (eigenvalue/covariance-spectrum variant), `pr_singular` = `(Σσᵢ)²/Σσᵢ²` (singular-spectrum variant). `dimensionality` mode's lean/default spectral output now reports **both** variants (previously only one, under the vague name) — a real behavior change, not just a rename. This is a breaking change with no deprecated aliases (library is pre-publication). Downstream notebooks/scripts outside this repo that reference the old names need updating.
- **`HybridCritic.forward` now row-chunks pair scoring** (`neural_mi/models/critics.py`), matching `ConcatCritic`'s existing pattern: the full `(N², 2d)` pair tensor is never materialized at once, bounding peak memory during large-N evaluation (e.g. `dimensionality` mode's multi-split evaluation).
- **`PretrainedBackboneEmbedding` gradient/BatchNorm fix** (`neural_mi/models/embeddings.py`): removed a stray `torch.no_grad()` around the frozen backbone's forward pass that was silently severing gradient to the trainable channel adapter whenever `input_dim != backbone_in_ch` (the adapter was frozen at random init and never trained). Backbone freezing is already handled via `requires_grad=False` and doesn't need `no_grad`. Also added a `train()` override so the frozen backbone's BatchNorm layers stay in eval mode regardless of the outer model's train/eval state.
- **`min_coverage_fraction` semantics documented, not changed** (`neural_mi/data/temporal.py`): coverage is a source-*timestamp* count, not a value-validity check (NaN-valued-but-present-timestamp windows are not dropped), and gap interpolation is not bounded by the coverage fraction. Docstring-only.
- **`AnalysisWorkflow.__init__` input_dim now uses the full flattened shape** (`neural_mi/analysis/rigorous.py`): `int(np.prod(shape[1:]))` instead of `shape[1]*shape[2]`, which silently dropped the width axis for 4-D (`cnn2d`) inputs. No-op for existing 3-D callers.
- **`estimators/bounds.py`, `logmeanexp_nodiag`**: `dim=0` was falsy and silently fell through `dim or (0,1)` to reduce over both axes instead of just dim 0. Fixed to `dim if dim is not None else (0,1)`. Never fired in practice (only `None` and `(0,1)` are passed anywhere in the codebase today) — pure future-proofing.
- **`analysis/transfer.py`, `_build_te_arrays`**: replaced a Python list-comprehension + `torch.stack` with `tensor.unfold()`, which produces the same layout as a view instead of materializing three large window-array copies. Verified bit-exact equivalent before applying.
- **`data/temporal.py`, `SpikeWindowDataset`**: the `max_spikes_per_window` truncation message (data is silently dropped) is now a `logger.warning`, not `logger.info`.

### Fixed

- **`analysis/conditional.py`**: X and Z with mismatched window sizes now raise a clear `ValueError` before the `torch.cat` into XZ, instead of a bare shape-mismatch error.
- **`data/temporal.py`, `CategoricalWindowDataset.__init__`**: integer-typed labels with negative values now raise a clear `ValueError` instead of silently reaching `np.bincount` via `n_categories = data.max() + 1`. Non-integer labels (floats/strings) are unaffected — still auto-relabeled to consecutive non-negative integers as before.
- **`run()` silently dropped `optimizer_params`/`estimator_params`/`scheduler_params` set only in `base_params`** (`neural_mi/run.py`): the top-level kwargs default to `None`, were converted to `{}` via `X or {}` before being passed to `_inject()`, and `_inject()` only skips overwriting on a literal `None` — so the `{}` unconditionally clobbered a caller-supplied `base_params['optimizer_params']` whenever the matching top-level kwarg wasn't also passed. This silently zeroed any `weight_decay` set via `base_params` alone, including via this library's own documented call pattern. Fixed by passing the raw value (no `or {}`) so `_inject`'s None-guard and `apply_defaults()`'s missing-key backstop behave the same as every other base_params key (e.g. `dropout`). Covered by a new regression test (`tests/test_validation.py`).
- **`embedding_model='gru'`/`'lstm'` unconditionally rejected pre-processed 3-D input** (`neural_mi/run.py`): a top-level validation check raised `ValueError` whenever `processor_type_x=None`, even when `x_data` was already a legitimate pre-windowed `(N, C, W)` tensor — a case the rest of the pipeline (`ParameterSweep`'s own `is_proc_sweep` auto-detection) already supports. Fixed to skip the check when the array already has a time dimension (`x_data.ndim == 3`).

### Removed

- **`CalciumEmbedding` / `embedding_model='calcium_cnn'`** (`neural_mi/models/embeddings.py`) and its generator `generate_windowed_calcium`: cut rather than fixed. `_deconv_kernel` built the time-reversed, unit-normalized indicator impulse response — a **matched filter**, which further low-passes the signal, not a deconvolution (which would sharpen/invert the blur). The docstring's "FIR deconvolution" claim did not match what the code did. Independently, the only generator for it carries its shared information in firing rate, for which mean fluorescence is already near-sufficient, so a correct deconvolution would not have bought anything there either. All registry entries, base-params schema keys (`tau_rise`, `tau_decay`, `learn_calcium_kernel`), tests, tutorial sections, and reference-doc rows removed with it.
- **`SpikePhysicsEmbedding` / `embedding_model='spike_physics'`** (`neural_mi/models/embeddings.py`): removed after an empirical gate against a regularized generic MLP on rate-code spike data (Regime C, `results/gate/decision_log.md`) came back NO_HEADROOM under the gate's strict criterion (10x converged-N ratio, but overlapping ±1 std bands at the discriminating N). All registry entries, the `'features'`/`'concat'` fusion code path, base-params schema keys, tests, tutorial sections (Tutorials 8, 10, 11), and reference-doc rows removed with it.
- **Depthwise-separable first layer / `use_depthwise` on `embedding_model='cnn'`** (`neural_mi/models/embeddings.py`): removed after an empirical gate on a favorable multichannel regime (per-channel distinct carriers) showed no advantage over a plain `CNN1D` — at N=10000 plain CNN (0.62 bits) actually exceeded depthwise (0.47 bits); see `results/gate/decision_log.md`. The `use_depthwise` flag, base-params schema key, tests, tutorial sections (Tutorials 10, 11), and reference-doc rows removed with it. `generate_windowed_multichannel` (its only consumer) is retained since it still feeds the gate's own evidence chain.
- **`SincEmbedding` / `embedding_model='sinc_cnn'`** (`neural_mi/models/embeddings.py`): removed after the initial win against a generic CNN turned out to be confounded — the generic baseline ran at the library-default `kernel_size=3` with mean pooling, neither of which can build a frequency-selective filter (a log-band-power pooling fix along the way was real, but did not settle the confound). A fair comparison (kernel-size-matched CNN, {3, 15, 51}, with and without matched log-band-power pooling) on the same band-power-vs-broadband-interference regime showed `sinc_cnn` never converged within N=3000 across 3 seeds (0.872±0.323 bits vs. true MI 0.996) while the matched-kernel generic CNN did (1.074±0.052 bits); see `results/gate/decision_log.md`. All registry entries, base-params schema keys (`n_sinc_filters`, `feature_fusion`), the modality-metadata (`sample_rate_x/y`) injection that fed it, tests, tutorial sections (Tutorials 8, 10, 11 — the latter two retired entirely), and reference-doc rows removed with it.

### Added

- **SVD-aligned rotated embeddings (`return_rotated_embeddings`)** (`neural_mi/utils.py`, `neural_mi/training/trainer.py`, `neural_mi/analysis/task.py`):
  A new `compute_cross_covariance_rotation()` utility and four new `base_params` keys enable returning embeddings re-projected so that dimension 0 captures the most shared variance between the two modalities, dimension 1 the next most, and so on — consistent with the Participation Ratio ordering. This makes the first *k* dimensions directly interpretable without separately inspecting the SVD.

  New parameters:
  - `return_rotated_embeddings` (bool, default `False`) — enable the feature. Works alongside `return_embeddings` and/or `track_embeddings`; has no effect for `concat` critics (emits a `UserWarning`).
  - `rotated_embeddings_whitening` (str or None, default `'std'`) — whitening applied to the cross-covariance before SVD to derive the rotation axes. Does **not** affect the scale of the returned embeddings (which are always `ZX_centered @ U`/`ZY_centered @ V` in original embedding space). Matches the default used by `compute_cross_covariance_spectrum` for consistency with PR estimates.
  - `rotated_embeddings_per_epoch` (bool, default `False`) — when `track_embeddings` is also enabled: `False` (default) derives one global rotation from the best epoch's embeddings and applies it to all tracked epochs (consistent coordinate system across epochs); `True` computes a fresh SVD per tracked epoch (shows how latent structure emerges).
  - `return_rotation_matrices` (bool, default `False`) — include U and V in `result.details` so new data can be projected into the same aligned basis.

  New `result.details` keys:
  - `embeddings_x_rotated`, `embeddings_y_rotated`, `embeddings_rotation_singular_values` (+ optional `embeddings_rotation_x/y`) — from `return_embeddings` path.
  - `embedding_history_x_rotated`, `embedding_history_y_rotated`, `embedding_rotation_singular_values` (+ optional rotation matrices) — from `track_embeddings` path.

- **Physics parameter tracking (`get_physics_params()` extensibility hook)** (`neural_mi/models/embeddings.py`, `neural_mi/training/trainer.py`):
  the trainer calls `get_physics_params()` after every evaluation epoch, if the
  embedding implements it, and stores results in `result.details`:
  - `result.details['physics_params_history']` — dict of per-epoch parameter lists (keys prefixed by
    `x_` or `y_`).
  - `result.details['physics_params_final']` — same keys with values from the best epoch.
  Both keys are absent when the embedding does not implement `get_physics_params()` — true
  of every currently-shipped embedding (this was originally exercised by `SincEmbedding`,
  since removed; see `results/gate/decision_log.md`). Kept as a hook for future custom
  embeddings supplied via `custom_embedding_cls`.

- **Pretrained backbone spatial dimension mismatch handling** (`neural_mi/models/embeddings.py`):
  `PretrainedBackboneEmbedding` now automatically inserts a bilinear `nn.Upsample` layer when input
  images are not 224×224 (standard ImageNet resolution). The upsample is created lazily on the first
  forward pass and emits a `UserWarning` with the input and expected sizes.

- **Two new windowed generators with analytically known MI** (`neural_mi/generators/synthetic.py`):
  - `generate_windowed_oscillatory(n_windows, n_channels, window_size, f_carrier_hz, sample_rate, latent_mi, snr)` —
    windowed oscillatory LFP with shared latent carrier; MI computed from the linear-Gaussian
    `ρ_obs = ρ_latent × SNR² / (SNR² + 1)` formula.
  - `generate_windowed_multichannel(n_windows, n_channels, window_size, f_min_hz, f_max_hz, sample_rate, latent_mi, snr)` —
    same model with per-channel carrier frequencies uniformly spaced in `[f_min_hz, f_max_hz]`; total
    MI = sum over channels.
  Both return `(X, Y, true_mi)` and are exported from `neural_mi.generators`.

- **`generate_timing_code_spike_trains` generator** (`neural_mi/generators/synthetic.py`):
  new function for generating a precise-timing spike code embedded in high-rate
  independent background Poisson noise.  Each neuron pair shares signal spikes
  (`signal_rate` Hz) that Y fires with a fixed `delay` + Gaussian `jitter`;
  both populations are additionally driven by `background_rate` Hz background.
  With `background_rate >> signal_rate`, summary statistics of the spike counts
  are dominated by noise, so GRU's ability to process actual spike timestamps
  gives it a detectable advantage.  Exported from `neural_mi.generators`.

- **`torchvision` optional dependency** (`setup.py`, `pyproject.toml`):
  added `vision` extras group (`pip install neural_mi[vision]`) for
  `PretrainedBackboneEmbedding`.  Was previously an undeclared dependency.

### Removed

- **`generate_oscillatory_lfp`** (`neural_mi/generators/synthetic.py`): replaced by
  `generate_windowed_oscillatory`, which returns IID pre-windowed arrays and an analytically
  computed true MI value.

### Fixed

- **`ContinuousWindowDataset` / `CategoricalWindowDataset` time-vector units**
  (`neural_mi/data/temporal.py`): when `sample_rate` is given but no
  `time_vector`, both datasets now construct a seconds-based time vector
  (`np.arange(N) / sample_rate`) instead of an integer-index vector.  With
  integer indices, a `window_size` in seconds (e.g., 0.5 s) was less than one
  sample, producing zero valid windows.

- **GRU/LSTM validation false-positive in `ParameterSweep`**
  (`neural_mi/analysis/sweep.py`): the check that errors when
  `embedding_model='gru'` and `processor_type_x=None` no longer fires when
  data has already been pre-processed upstream (detected via
  `processor_params_x['preprocessed'] == True`).

- **`'cnn2d'` missing from `ALLOWED_VALUES`** (`neural_mi/validation.py`):
  `embedding_model='cnn2d'` raised a validation error; added to the allowed
  list.

### Changed

- **Online data augmentations**: per-batch augmentations applied
  during training only (never at eval time).  Three new `base_params` keys:
  - `augmentation_params` — shared augmentation spec for both X and Y.
  - `augmentation_params_x` — per-variable override for X (`None` = use shared,
    `{}` = explicitly disable).
  - `augmentation_params_y` — per-variable override for Y (same semantics).
  Available augmentation keys (`neural_mi/augmentations.py`):
  - *Spatial (4-D input only)*: `random_flip_h`, `random_flip_v`,
    `random_rotation_90`, `random_crop`, `random_erase`, `time_mask`,
    `freq_mask`, `gaussian_blur`.
  - *Non-spatial (any ndim)*: `gaussian_noise`, `intensity_scale`,
    `channel_dropout`.
  - *Custom*: `custom` — a single callable or list of callables, each
    accepting an `(N, ...)` tensor and returning a tensor of the same shape.
  Application order is always: spatial → non-spatial → custom.  Spatial
  augmentations requested on non-4-D input emit a `UserWarning` and are
  skipped gracefully.

- **Plotting — `estimate` mode: `conservative_epoch` marker**: when
  `peak_fraction < 1.0` is used, `result.details` contains
  `'conservative_epoch'` (the epoch whose train MI is reported as the final
  estimate).  `Results.plot()` now draws a green dotted vertical line and a
  diamond scatter marker at that epoch alongside the existing red best-epoch
  marker.  Without `peak_fraction`, the plot is unchanged.

- **Plotting — `conditional` mode**: `Results.plot()` now renders a vertical
  bar chart showing the three CMI components: `I(XZ;Y)`, `I(Z;Y)`, and
  `CMI I(X;Y|Z)`.  Bars are labelled with numeric values.  Previously raised
  `NotImplementedError`.

- **Plotting — `transfer` mode**: `Results.plot()` now renders a bar chart
  showing `TE(X→Y)` and (when available) `TE(Y→X)`.  The plot title includes
  the directionality index and a plain-English direction label when present.
  Previously raised `NotImplementedError`.

- **Plotting — `Results.compare()` for `estimate` mode**: overlay of test-MI
  training curves across multiple runs.  Each curve is drawn in a distinct
  colour with best-epoch markers as faint dashed vertical lines.  Previously
  raised `NotImplementedError`.

- **`plot_bias_correction_fit` now returns `ax`**: the function previously
  returned `None`; it now returns the `matplotlib.axes.Axes` used for the
  plot, enabling composability.

- **`plot_cross_correlation` composability**: added `ax`, `show`, and `xlim`
  parameters; function now returns the axes.  The previously hard-coded
  `xlim=(-100, 100)` is gone — the full lag range is shown by default.

- **`analyze_mi_heatmap` composability**: added `ax` and `show` parameters;
  function now returns the axes.  All `print()` statements replaced with
  `logger.info()` / `logger.warning()` calls so the function is silent in
  library use.

- **`_RESULT_COLS` extended**: `pr_eig`, `pr_eig_mean`, `pr_eig_std`,
  `pr_singular`, `pr_singular_mean`, `pr_singular_std`, and `split_id`
  added to the frozenset.  These were previously missing, causing the
  dimensionality sweep-variable inference to consider them as candidate
  x-axis columns and fail silently.

- **Rigorous plot `is_reliable=False` annotation**: when `is_reliable` is
  `False` in `result.details`, `Results.plot()` adds a red text box to the
  bias-correction figure so unreliable extrapolations are immediately visible
  without checking `result.summary()`.

- **`use_amp` parameter** (`'auto'` / `True` / `False`): mixed-precision (AMP)
  training via `torch.cuda.amp.autocast` + `GradScaler`. Enabled automatically
  on CUDA devices (`'auto'`); a no-op on CPU and MPS so all existing workflows
  are unaffected. Added to `BASE_PARAMS_SCHEMA` in `defaults.py`; wired through
  `run()`, `task.py`, and `Trainer`. On CUDA the forward pass runs in float16,
  reducing memory by ~2× and improving throughput on Ampere+ GPUs.

- **`Results.to_dict()`**: returns a fully JSON-serialisable `dict` with keys
  `mode`, `mi_estimate`, `params`, `details`, and `dataframe`. All numpy arrays
  are converted to nested Python lists; DataFrames are exported in `records`
  orientation; non-serialisable objects fall back to a `"<TypeName>"` string.

- **`Results.to_json()` now uses `to_dict()`**: arrays are serialised as nested
  lists (previously as `"<array shape=... dtype=...>"` strings), making the JSON
  output both human-readable and round-trippable. Existing call signatures and
  the auto-naming / no-overwrite behaviour are unchanged.

- **Named variable support in `run()`**: four new optional top-level arguments —
  `x_name` (str), `y_name` (str), `channel_names_x` (list of str),
  `channel_names_y` (list of str). Stored in `result.params` for use in plot
  axis labels. In pairwise mode, `channel_names_x/y` are injected into
  `result.details['variable_names_x/y']`, which drives the MI-matrix heatmap
  tick labels. Fallback when omitted is the current integer-index behaviour.

- **`return_embeddings` — full dataset, original order**: `result.details['embeddings_x']`
  and `result.details['embeddings_y']` now contain embeddings for **all** windows in
  original sample order, with no subsampling or shuffling. Previously the extraction
  block reused `max_eval_samples` (default 5000) and drew a random subset via
  `np.random.choice`, making the returned arrays impossible to align with
  time-indexed behavioural signals. Inference is now performed in mini-batches of
  512 (internal constant `_EMBEDDING_BATCH`) to avoid OOM on large datasets.
  `max_eval_samples` continues to control only the epoch-level evaluation MI estimate
  and has no effect on embedding extraction. Applies to all modes: `estimate`,
  `sweep`, and `dimensionality`.

- **`extract_embeddings()` — full dataset, original order**: same fix applied to the
  standalone function in `embeddings_io.py`. The `max_samples` parameter has been
  removed entirely; inference uses mini-batched ordered iteration over the full
  input. Code that previously passed `max_samples=N` will receive a `TypeError` and
  should be updated (pass the desired subset of the data directly).

- **Dimensionality mode — embedding arrays no longer corrupt the results DataFrame**:
  `run_dimensionality_analysis()` now strips `embeddings_x`/`embeddings_y` from the
  per-split result dicts before constructing the `pd.DataFrame`. Previously, if
  `return_embeddings=True` was set, 2-D numpy arrays would end up as object-dtype
  columns in the aggregated DataFrame, breaking groupby aggregation. The embeddings
  are now returned as a second value `(df, embeddings_dict_or_None)` from
  `run_dimensionality_analysis()`; `run()` unpacks this and places the arrays in
  `result.details['embeddings_x/y']`. With `n_splits > 1`, embeddings come from the
  last split's model (logged explicitly).

- **`show` parameter for plot utilities**: `plot_sweep_curve`, `plot_dimensionality_curve`,
  and `plot_bias_correction_fit` now accept `show: bool = True`. When `False`,
  `plt.show()` is suppressed, enabling these functions to be embedded in multi-panel
  figures or called in Jupyter notebooks without blocking execution.

- **Dimensionality mode — `split_method='index'`**: new channel-split option for
  `run_dimensionality_analysis()` / `run(..., mode='dimensionality')`.  Pass
  `channel_indices_x=[0, 1, 4, 5, 7]` as a keyword argument; Y is automatically the
  complement set.  Works for both 2-D `(N, C)` and 3-D `(N, C, W)` data.  When X and
  Y have different channel counts, `shared_encoder=True` is automatically disabled with
  a logger warning; this can be suppressed by explicitly setting `shared_encoder=False`
  in `base_params`.  Multiple `n_splits` independent model initialisations are still
  performed (same fixed channel assignment, different weight initialisation) so the
  output DataFrame retains the same mean/std structure as other split methods.

- **`track_embeddings` parameter**: controls per-epoch embedding extraction during
  training.  Accepted in `base_params` for all analysis modes; in `dimensionality` mode
  the default is `512` (track the first 512 samples each epoch); in all other modes the
  default is `False` (disabled).  Accepted values mirror the existing `eval_train`
  syntax: `False` (off), `True` (first 512 samples), a positive `int` (exact sample
  count), a `float` in `(0, 1)` (fraction of dataset), or `'full'` (entire dataset,
  emits a `UserWarning` about memory cost).  Embeddings are always extracted from the
  first N samples in original order (deterministic, aligns with user-provided labels).
  Per-epoch arrays are stored in `result.details['embedding_history_x']` and
  `result.details['embedding_history_y']` (each a list of `(n_tracked, embed_dim)`
  numpy arrays, one per epoch).

- **`animate_training()` and `result.animate()`**: new animation utility in
  `neural_mi.visualize.animate` that creates frame-by-frame GIF / MP4 animations from
  training history stored in `result.details`.  Panels are auto-detected from available
  data or specified explicitly via `panels=['mi', 'spectral_metrics', 'spectrum', 'embeddings']`.
  The `'mi'` panel always shows test MI vs epoch; train MI is overlaid when present.
  The `'spectral_metrics'` panel plots participation ratio vs epoch.  The `'spectrum'`
  panel shows an animated bar chart of singular values (requires `spectral_mode='full'`).
  The `'embeddings'` panel renders a 2-D or 3-D scatter of learned embeddings at each
  epoch, with PCA or UMAP reduction fitted jointly on all frames for consistent
  coordinates.  Pass `embedding_labels` as a 1-D array or a `dict` of name → array for
  categorical (tab10 palette) or continuous (viridis) point colouring; each dict entry
  produces its own subplot column.  Output is saved as a GIF via `PillowWriter` or MP4
  via `FFMpegWriter` when `output_path` is supplied.  `result.animate(**kwargs)` is a
  thin wrapper around `animate_training(result, **kwargs)`.

- **`umap-learn >= 0.5.0` added as a hard dependency**: required for UMAP dimensionality
  reduction in `animate_training()`.  Added to both `setup.py` and `pyproject.toml`.

- **`CNN2D` encoder — `embedding_model='cnn2d'`**: new 2-D convolutional encoder for
  image-like input of shape `(N, C, H, W)`. Architecture: stacked `Conv2d` blocks (same
  padding) → `AdaptiveAvgPool2d(1)` → `Flatten` → two `Linear` layers. The adaptive
  pooling head collapses any spatial size to a fixed `(1, 1)` representation so no
  `input_shape` parameter is needed — only `n_channels` is used, exactly as for `CNN1D`.
  Reuses the existing `kernel_size` base parameter (must be odd, default 3).  Exported
  from `neural_mi.models` and selectable via `embedding_model='cnn2d'` in any analysis
  mode.

- **4-D input support in `task.py`**: `run_training_task()` now handles 4-D tensors
  `(N, C, H, W)` when computing `input_dim_x/y` (previously assumed `(N, C, W)`).
  Behaviour by model type:
  - `'cnn2d'` — handled natively; no warning.
  - `'mlp'` — flattened to `C×H×W` features silently; no warning.
  - `'cnn'` (CNN1D) — raises `ValueError` (spatial axes are ambiguous for a 1-D kernel).
  - all other sequence/graph models (`'gru'`, `'lstm'`, `'tcn'`, `'transformer'`) —
    emit a `UserWarning` noting that spatial dimensions are not preserved.

- **Dimensionality mode — spatial split methods for 4-D data**: six new/updated
  `split_method` values for `run_dimensionality_analysis()` / `run(..., mode='dimensionality')`:
  - `'horizontal'` — top half vs. bottom half (height axis).
  - `'vertical'` — left half vs. right half (width axis).
  - `'row_interleaved'` — even-indexed rows → X, odd-indexed rows → Y. Fine-grained
    horizontal stripes; avoids contiguous spatial bias.
  - `'col_interleaved'` — even-indexed columns → X, odd-indexed columns → Y.
    Column-wise counterpart to `'row_interleaved'`.
  - `'diagonal'` — true geometric split: upper-left triangle + main diagonal → X
    (`row ≤ col`), lower-right triangle → Y. Works with `'mlp'` and sequence models;
    raises `ValueError` for `'cnn2d'` / `'cnn'`. Rectangular input (H ≠ W) is allowed
    with a warning; `shared_encoder` is always disabled (diagonal pixels go to X).
  - `'antidiagonal'` — true geometric split: upper-right triangle + anti-diagonal → X
    (`row + col ≤ W−1`), lower-left triangle → Y. Same constraints as `'diagonal'`.
  All six require 4-D input `(N, C, H, W)`. Unequal flat sizes disable `shared_encoder`
  automatically.

  > **Note:** what was previously called `'diagonal'` (interleaved rows) has been renamed
  > `'row_interleaved'`, and `'antidiagonal'` (interleaved columns) has been renamed
  > `'col_interleaved'`.  The names `'diagonal'` and `'antidiagonal'` now refer to the
  > true geometric triangular splits.

- **Dimensionality mode — `split_method='index'` extended to 4-D**: the existing index
  split now handles 4-D tensors `(N, C, H, W)` in addition to 2-D `(N, C)` and 3-D
  `(N, C, W)` data.

- **`PretrainedBackboneEmbedding` — `embedding_model='pretrained_backbone'`**: frozen
  torchvision backbone (e.g. ResNet18, EfficientNet-B0) used as a fixed feature
  extractor, followed by a trainable MLP head mapping to `embedding_dim`.  Set
  `pytorch_predefined` to the torchvision model name and `pretrained=True` to load
  ImageNet weights.  Expects 4-D input `(N, C, H, W)`.

- **New synthetic data generators** (`neural_mi/generators/synthetic.py`):
  `generate_oscillatory_lfp`, `generate_modulated_spike_trains`,
  `generate_noisy_image_pairs`.  All three are exported from `neural_mi.generators`.

### Fixed

- **`test_critic_chunking_equivalency[Separable]` flaky failure**: the test used
  unseeded `x_data`/`y_data` fixtures; in the full suite their values depended on
  cumulative RNG state, occasionally producing bilinear critic scores of magnitude
  10⁵+ where float32 differences between chunked and non-chunked forward passes
  exceeded the `atol=1e-4` tolerance.  Fix: move `torch.manual_seed(42)` to the
  very first line of the test body and construct `x_data`/`y_data` locally,
  making the test fully deterministic regardless of execution order.

- **`test_paired_time_shift_positive` flaky failure**: after undoing a time shift
  (`+d` then `−d`) the spike-time float64 round-trip can shift the reconstructed
  window range by ε, yielding ±1 window vs. the original and an index-offset in
  the window tensor (so `after_undo[i] ≈ original[i−1]`).  Fix: replace the
  fragile `torch.allclose` data comparison with a check that (1) the continuous
  time vector is approximately restored (`np.allclose(..., atol=1e-6)`) and (2)
  the window count is within ±1 of the original.

- **`_BUILD_PARAMS_KEYS` consolidation** (`task.py`): the module-level constant was missing
  all six decoder keys (`use_decoder`, `decoder_weight`, `decoder_weight_x`,
  `decoder_weight_y`, `decoder_output_activation_x`, `decoder_output_activation_y`). A
  redundant local redefinition inside `run_training_task()` held the complete list. The
  local redefinition has been removed; the module-level constant is now the single
  authoritative source used by both `run_training_task()` and `extract_embeddings()`.

- **`spectral_output` docstring** (`trainer.py`): the docstring incorrectly stated `'full'`
  as the value that returns all spectral metrics. The actual code checks for `== 'all'`;
  the docstring has been corrected to match.

- **Rigorous mode `is_reliable` false-positive for large datasets (R² gate)**:
  R² of the WLS linear fit was previously a condition for `fit_quality_warning`
  (and therefore `is_reliable=False`). With large N, the finite-sampling bias
  across gamma values is inherently small, producing a near-flat MI vs. gamma
  curve where R² collapses toward zero even when the fit and extrapolation are
  sound (observed: R²=0.10 at N=10 000, R²=0.00 at N=1 000 on well-behaved
  data). R² is now computed and stored in `result.details['r_squared']` for
  transparency but no longer affects `fit_quality_warning`. The `r2_threshold`
  parameter is retained in all public APIs for backward compatibility but is a
  no-op.

- **Rigorous mode `is_reliable` false-positive for large datasets (residual
  gate)**: `fit_quality_warning` (max externally studentized residual >
  threshold) was also a condition for `is_reliable=False`. The heteroscedastic
  WLS structure of rigorous mode — where low-gamma rows dominate the MSE while
  high-gamma training runs have natural noise — routinely produces large
  studentized residuals even for perfectly valid fits (observed: residuals of
  4.63, 9.03, and 3.22 at N=1 000/5 000/10 000 with threshold 2.5).
  `fit_quality_warning` is now **informational only** and does not affect
  `is_reliable`. `is_reliable` is now governed solely by (1) sufficient gamma
  points and (2) `leverage_warning` (LOO γ=1 intercept-stability check), which
  is scale-invariant and directly tests whether the extrapolation anchor is
  stable.

### Changed

- **`NEURALMI_REFERENCE.md`** updated to document recently added parameters: `peak_fraction`
  added to Training table; `track_spectral_metrics` and `return_spectrum` added to
  Spectral/Whitening table; new Decoder section covering `use_decoder`, `decoder_weight`,
  `decoder_weight_x/y`, and `decoder_output_activation_x/y`; `use_amp` added to Memory &
  Device table; `plot_dimensionality_curve` and `plot_bias_correction_fit` signatures in
  the Low-Level Utilities section updated to reflect the new `show` parameter; new Online
  Data Augmentations section covering all 11 built-in keys, the three `base_params`
  augmentation keys, application order, and usage examples; §4 extended with 4-D input
  note for CNN2D and spatial augmentations; §5 `run()` signature annotated with
  augmentation params; §10 CNN2D input shape corrected to 4-D; Quick Reference Card
  updated; §12 Design Decisions augmented with augmentation note.

### Tests Added

- `tests/test_augmentations.py`: 32 tests covering all 11 built-in augmentation
  types (shape preservation for 3-D and 4-D inputs, spatial-on-3D `UserWarning`,
  Gaussian noise / intensity scale / channel dropout semantics, time mask / freq
  mask / random erase / Gaussian blur correctness, custom callable and list of
  callables, `custom` invalid-type error, application order, and `True` shortcut
  defaults).

- `tests/test_amp_and_names.py`: 14 tests covering `use_amp` (`'auto'`, `True`,
  `False` on CPU; schema presence; sweep-mode passthrough) and named variables
  (`x_name`/`y_name` stored in params; pairwise `channel_names_x/y` injected
  into details; clean params when names are omitted; signature reflection).
- `tests/test_results_extended.py`: 9 new tests in `TestToDict` covering
  `to_dict()` return type, required keys, 1-D and 2-D numpy arrays as nested
  lists, training-history inclusion, DataFrame as records, `None` DataFrame, and
  `to_json()` round-trip fidelity.
- `tests/test_rigorous_diagnostics.py`: added `test_low_r2_does_not_trigger_fit_quality_warning`
  — regression test confirming that a near-flat MI curve (large N, tiny bias)
  with low R² does not set `fit_quality_warning=True`. Also added
  `test_gamma1_outlier_sets_is_reliable_false` — confirms that `leverage_warning`
  (not `fit_quality_warning`) is the gate for `is_reliable`.
- `tests/test_dimensionality.py`: coverage for `_extract_embedding_history`,
  `_strip_embeddings`, `split_method='index'` input validation (missing/empty/out-of-range
  `channel_indices_x`, all-channels-to-X, unknown split_method), the `shared_encoder`
  auto-disable guard (unequal vs equal channel counts), and correct 2-D and 3-D channel
  slicing.
- `tests/test_animate.py`: 27 new tests covering `_auto_panels`, `_fit_reducer` (no-op when
  `embed_dim ≤ n_components`; `reduction='none'`; PCA; empty input; unknown reduction),
  `_resolve_scatter_color` (None, float, categorical int, categorical str), and
  `animate_training()` smoke tests for MI-only, auto-panels, spectral, spectrum, train MI
  overlay, missing `test_mi_history` error, empty panel list error, single-array and dict
  embedding labels, missing embedding history warning, 3-D embeddings, `reduction='none'`,
  and the `result.animate()` delegate.

### Added

#### Generic Variational Wrapper (`use_variational=True` for all encoders)
- **Removed `VarMLP`** — the purpose-built variational MLP is gone entirely.
  All `use_variational=True` runs now use `VariationalWrapper` instead.
- **New `VariationalWrapper` class** in `neural_mi/models/embeddings.py`:
  wraps *any* base encoder (MLP, CNN1D, GRU, LSTM, TCN, Transformer, or a
  custom module) with μ and log σ² projection heads plus the reparameterization
  trick.  At training time returns `(z_sampled, kl_loss / batch_size)`; at eval
  time returns `(μ, 0.0)` — identical protocol to the former `VarMLP`.
- **`build_critic()` updated**: when `use_variational=True`, `build_critic`
  builds the selected base encoder normally and then wraps it with
  `VariationalWrapper(base_encoder, embed_dim)`.  This applies to all six
  `embedding_model` choices: `'mlp'`, `'cnn'`, `'gru'`, `'lstm'`, `'tcn'`,
  `'transformer'`.
- **`shared_encoder` remains fully compatible** with variational mode: the
  shared encoder is built once and wrapped once; both `net_x` and `net_y`
  point to the same `VariationalWrapper` instance.
- `neural_mi/models/__init__.py`: exports `VariationalWrapper`; no longer
  exports `VarMLP`.

### Changed

#### Generic Variational Wrapper
- `neural_mi/utils.py`: `build_critic()` no longer has a special `VarMLP`
  branch for variational mode.  The model-selection tree is now strictly
  by `embedding_model` name; variational wrapping is a post-construction step.
- `neural_mi/models/decoders.py`: removed `'var_mlp'` from the name aliases in
  `build_decoder()` — it was never needed in practice.
- `neural_mi/run.py`: updated `use_spectral_norm`, `dropout`, and `norm_layer`
  docstrings to reference "MLP" rather than "MLP/VarMLP".

### Tests Added

#### Generic Variational Wrapper
- `tests/test_models.py` fully updated:
  - `test_varmlp_embedding` → `test_variational_wrapper_embedding`
  - `test_varmlp_kl_loss` → `test_variational_wrapper_kl_loss`
  - New `test_variational_wrapper_eval_returns_mu` — checks determinism in eval mode.
  - New `test_variational_wrapper_gradients_flow` — verifies gradients reach
    both the mu/log_var heads and the base encoder.
  - New class `TestVariationalWrapperAllEncoders` — 6 parametrized tests
    (one per encoder type) each checking output shape, positive KL in training
    mode, and zero KL in eval mode.
  - Critic tests updated: `test_separable_critic_with_varmlp` →
    `test_separable_critic_with_variational_wrapper`,
    `test_concat_critic_with_varmlp` →
    `test_concat_critic_with_variational_wrapper`.
  - `test_critic_chunking_equivalency` now builds `VariationalWrapper(MLP(…), embed_dim)`.
  - `critic_and_data` fixture: `"SeparableVarMLP"` renamed to `"SeparableVariational"`.

#### Enhanced Rigorous Mode Diagnostics
- **Standardized-residual check:** After the WLS bias-correction fit,
  `rigorous` mode now computes externally studentized residuals.  If
  `max(|rᵢ|) > residual_threshold` (default 2.5) **or** R² < `r2_threshold`
  (default 0.90), `fit_quality_warning=True` is stored in `result.details` and
  `is_reliable` is set to `False`.
- **LOO γ=1 intercept-stability check:** Refits WLS excluding all γ=1
  rows and measures the relative intercept shift
  `δ = |I_full − I_loo| / (|I_full| + ε)`.  If `δ > leverage_threshold`
  (default 0.20), `leverage_warning=True` is stored in `result.details` and
  `is_reliable` is set to `False`.
- Both checks store their source in `result.details`:
  `fit_quality_warning`, `leverage_warning`, `r_squared`, `max_abs_residual`,
  `loo_intercept_shift`.
- New configurable thresholds in `base_params` / `analysis_kwargs`:
  `residual_threshold` (default 2.5), `r2_threshold` (default 0.90),
  `leverage_threshold` (default 0.20).
- `Results.summary()` now prints diagnostic reasons when `is_reliable=False`.

#### Optional Decoder (Deep Symmetric Information Bottleneck)
- New `use_decoder=True` flag in `base_params` enables decoder-augmented training
  for all analysis modes.
- New `base_params` keys:
  - `use_decoder` (bool, default `False`)
  - `decoder_weight` (float, default 1.0) — reconstruction weight applied to both X and Y.
  - `decoder_weight_x` / `decoder_weight_y` (float | None, default `None`) —
    per-channel overrides; when `None` the shared `decoder_weight` is used.
  - `decoder_output_activation_x` / `decoder_output_activation_y` (str,
    default `'linear'`) — `'linear'` for continuous, `'sigmoid'` for binary/spike,
    `'softmax'` for categorical.
- New module `neural_mi/models/decoders.py` with decoder variants for all six
  embedding architectures: `MLPDecoder`, `CNN1DDecoder`, `GRUDecoder`,
  `LSTMDecoder`, `TCNDecoder`, `TransformerDecoder`, and a `build_decoder()`
  factory function.
- Training objective:
  - Deterministic: `L = −MI(Z_X; Z_Y) + w_x·MSE(X, X̂) + w_y·MSE(Y, Ŷ)`
  - Variational: `L = KL_X + KL_Y − β·MI(Z_X; Z_Y) + w_x·MSE + w_y·MSE`
- Decoder and encoder parameters are optimised jointly by the same optimizer.
- `result.details['decoder_recon_loss']` reports the weighted reconstruction loss.
- `Results.summary()` prints decoder reconstruction loss when present.

#### Rigorous Bias Correction for Conditional and Transfer Modes
- `mode='conditional'` and `mode='transfer'` now accept `rigorous=True` in
  `analysis_kwargs` (or as a top-level `run()` keyword) to produce a
  bias-corrected, extrapolated estimate.
- Uses correlated subsampling (same master permutation index for all component
  estimates at each γ) so noise partially cancels in the difference.
- New parameters for conditional/transfer rigorous mode: `gamma_range`,
  `delta_threshold`, `min_gamma_points`, `confidence_level`, `residual_threshold`,
  `r2_threshold`, `leverage_threshold`.
- Returns a full rigorous details dict: `mi_corrected`, `mi_error`, `slope`,
  `is_reliable`, `gammas_used`, `fit_quality_warning`, `leverage_warning`,
  `r_squared`, `max_abs_residual`, `loo_intercept_shift`, `raw_results_df`.
- Graceful fallback: when the linear-region finder prunes too aggressively (noisy
  data with no clear γ trend), `run_rigorous_scalar_analysis` falls back to
  using all available γ values and sets `is_reliable=False`.
- New public function `run_rigorous_scalar_analysis()` in
  `neural_mi/analysis/rigorous.py` for use with any scalar MI-derived quantity.
- Pairwise mode: per-pair rigorous estimation will be addressed in a future release.

### Changed
- `neural_mi/models/critics.py`: Added `get_training_embeddings(x, y)` method to
  `BaseCritic` — returns embeddings with gradient flow (used by decoders during
  training).
- `neural_mi/training/trainer.py`: Added `decoder_x`, `decoder_y`,
  `decoder_weight_x`, `decoder_weight_y` constructor parameters; training loop
  now incorporates decoder reconstruction loss when decoders are present.
- `neural_mi/analysis/task.py`: Builds and passes decoders to `Trainer`; added
  decoder keys to `_BUILD_PARAMS_KEYS` for model serialisation.
- `neural_mi/run.py`: Pairwise mode unit conversion now correctly handles
  `mi_mean`/`mi_std` columns in addition to legacy `mi_estimate`.
- `neural_mi/defaults.py`: `MODE_KWARGS_SCHEMA` now includes a `'conditional'`
  entry (previously missing); `'transfer'` entry extended with rigorous params.
- `neural_mi/results.py`: `Results.summary()` extended to display rigorous
  diagnostic reasons and decoder reconstruction loss.

### Tests Added
- `tests/test_rigorous_diagnostics.py` — unit and integration tests for
  `_compute_fit_diagnostics`, `_post_process_and_correct`, decoder shapes,
  output activations, end-to-end decoder training, and
  `run_rigorous_scalar_analysis`.
- `tests/test_conditional_transfer_rigorous.py` — end-to-end tests for
  `rigorous=True` in conditional and transfer modes.

### Added

- **`dataset_device` parameter**: controls where dataset tensors are stored in
  memory, independent of the compute device (`device` param).  Default is
  `'cpu'` for all modes, which keeps large arrays in pageable system RAM so the
  OS can reclaim memory freely between tasks.  Pass `'auto'` to co-locate data
  with the compute device (MPS / CUDA), which avoids repeated host→device
  transfers when the same dataset is evaluated many times — precision analysis
  uses `'auto'` by default for exactly this reason.  Any explicit device string
  is also accepted.  Added to `BASE_PARAMS_SCHEMA` in `defaults.py`.
- **Module-level dataset cache in `task.py`**: sequential sweep tasks that share
  identical data and dataset-construction parameters (processor type / params /
  `dataset_device`) now reuse a single pre-built `PairedDataset` object instead
  of re-running `create_dataset()` for every task.  The cache is keyed by data
  memory address and construction fingerprint; LRU eviction keeps at most four
  entries.  Temporal datasets (`PairedTemporalDataset`) are intentionally
  excluded from caching because they are mutated in-place by `time_shift()`
  during training.  The cache is process-local and also benefits
  `multiprocessing` workers that handle more than one task.
- **Memory-pressure warning in `ParameterSweep`**: when `dataset_device` is not
  `'cpu'` and a sequential sweep has more than 20 tasks, a `UserWarning` is
  emitted before training starts, estimating dataset size and advising the user
  to set `dataset_device='cpu'` if memory pressure is a concern.

### Fixed

- **Root-cause fix for MPS/CUDA memory exhaustion during long sweeps**: all
  dataset classes (`StaticDataset`, `ContinuousWindowDataset`,
  `SpikeWindowDataset`, `BinnedSpikeDataset`, `CategoricalWindowDataset`)
  previously stored `self.data` on the accelerator device by default (via
  `get_device()`).  On Apple Silicon (unified DRAM) this caused the full
  dataset to be allocated on MPS for every training task in a sequential sweep,
  and PyTorch's MPS allocator does not return freed tensors to the OS without
  an explicit `torch.mps.empty_cache()` call.  With 300 tasks this caused
  monotonic memory growth and system crashes.  The fix moves all dataset tensor
  storage to CPU by default; batch loops in the `Trainer` already call
  `.to(device)` per batch so no training logic changed.
- **`SubsetView`: device-agnostic indexing**: index tensors are now always
  created as CPU LongTensors, and `__getitem__` converts any 0-dim index
  tensor to a Python `int` before delegating to the dataset.  Python `int`
  indices work on any device tensor (CPU or accelerator), eliminating the
  previous `RuntimeError` when dataset data was on CPU but index tensors were
  on MPS, and making `SubsetView` safe for use with `dataset_device='auto'`.
- **`SpikeWindowDataset.apply_precision()` now reads from `data_master`**:
  previously the method rounded `self.data` in-place while reading from
  `self.data` as the source.  Calling it twice at different precision levels
  would compound the rounding error rather than starting from the original
  spike times.  The fix mirrors the implementation in
  `ContinuousWindowDataset` and `BinnedSpikeDataset`, which already read from
  `self.data_master`.
- **`PairedDataset._align_datasets()` now performs effective truncation**:
  when X and Y datasets have different sample counts, the method now slices
  `self.data` on both sides so that `__len__()` (which reads
  `self.data.shape[0]`) reports the correct length.  The previous
  implementation set a phantom `n_windows` attribute that `StaticDataset` does
  not use, leaving mismatched datasets that would crash during training.  Any
  lazily-allocated `data_master` is also invalidated so it is re-cloned from
  the truncated data on next use.
- **`CategoricalWindowDataset._move_full_trajectory()` no longer assigns
  `data_master` twice**: the method previously set `self.data_master` at the
  end of its body while `move_data_to_windows()` also set it unconditionally
  after every encoding method returned.  The redundant internal assignment is
  removed; all three encoding paths now consistently delegate `data_master`
  initialization to their single caller.
- **`DEVELOPERS_GUIDE.md` processor file reference corrected**: entries
  referring to a non-existent `processors.py` file have been updated to point
  to the correct files (`handler.py`, `temporal.py`, `static.py`) and the
  step-by-step guide for adding a new data processor now reflects the actual
  codebase structure.
- **`z_time` parameter in `run()`**: a time vector can now be passed for the
  conditioning variable Z in `mode='conditional'` when `z_processor_type` is a
  temporal processor (e.g. `'continuous'`). Forwarded to `create_dataset` as
  `x_time=z_time`.
- **`Results.save(path=None)`**: serialises a Results object to a pickle file.
  Auto-generates a timestamped filename (`neuralmi_{mode}_{YYYYMMDD_HHMMSS}.pkl`)
  in the current directory when no path is given; never overwrites existing files
  (appends a numeric suffix). Returns the absolute path of the saved file.
- **`Results.load(path)`**: classmethod that deserialises a Results object
  previously saved with `save()`.
- **`Results.to_json(path=None)`**: exports a human-readable JSON snapshot of
  scalar fields (`mode`, `mi_estimate`, `params`) and the DataFrame. Large objects
  in `details` (numpy arrays, raw result lists) are summarised by type and shape.
  Auto-naming and no-overwrite logic follow the same convention as `save()`.
- **`sample_rate` parameter wired** into `ContinuousWindowDataset` and
  `CategoricalWindowDataset`. When provided it overrides the period inferred from
  the time vector; now propagated from `processor_params_x/y` via `handler.py`.
- **`max_spikes_per_window` and `n_seconds` parameters wired** into
  `SpikeWindowDataset`. `max_spikes_per_window` caps the allocated spike slot
  count; `n_seconds` sets an explicit recording duration for temporal extent
  inference. Both are now propagated from `processor_params_x/y` via `handler.py`.

### Changed
- **Precision mode `Results.mi_estimate`**: now holds the baseline MI (at zero
  corruption) rather than the precision threshold τ. The threshold τ remains in
  `Results.details['precision_tau']`. `Results.summary()` for precision mode
  now shows baseline MI, τ, and the threshold MI value explicitly.
- **Pairwise mode DataFrame columns**: the `mi_estimate` column is replaced by
  `mi_mean` and `mi_std` (consistent with sweep/lag modes). The MI matrix
  continues to hold per-pair means.
- **`Results.summary()`** for `conditional`, `transfer`, and `pairwise` modes
  now prints mode-relevant detail (component MI values, directionality index,
  matrix range) in addition to the generic DataFrame shape.
- **`bidirectional_te` is exclusively a top-level `run()` parameter**. It has
  been removed from `MODE_KWARGS_SCHEMA['transfer']` to eliminate the
  dual-pathway inconsistency where the same parameter could be set in two places.
- **Non-processor, non-lag calls skip an intermediate `PairedDataset`**
  allocation when both `processor_type_x` and `processor_type_y` are `None`.
  Tensor conversion and length alignment now happen inline in `run._run_inner`,
  removing a redundant object construction on every non-temporal call.

### Fixed
- **`_initialize_windows` min/max inversion** (`handler.py`): the `min` and `max`
  operators were swapped, causing the temporal window range to *expand* beyond the
  original recording after `time_shift()` instead of being clamped to it.
- **`_BUILD_PARAMS_KEYS`** (`task.py`): `dropout`, `norm_layer`, and
  `use_spectral_norm` were missing. Models saved with `norm_layer='batch'` or
  `norm_layer='layer'` can now be reloaded correctly via `extract_embeddings()`.
- **Precision mode `n_test_blocks`** (`precision.py`): was read from `**kwargs`
  (ignored when set in `base_params`). Now reads from `base_params`.
- **Noise mask in `apply_noise`**: `ContinuousWindowDataset` and
  `SpikeWindowDataset` derived the non-zero position mask from `self.data` (the
  working copy), causing repeated noise applications to compound. Both now derive
  the mask from `self.data_master`.
- **`window_size` in `processor_params_y`** was silently ignored when Y specified
  a different value. Now emits a clear warning and uses X's `window_size` (shared
  `WindowManager` constraint).
- **Pairwise permutation test** was silently discarded when `permutation_test=True`.
  Now emits a `UserWarning` about computation cost and populates
  `results.details['null_distribution']` with the null MI samples.
- **Conditional MI log message** incorrectly annotated MI values as being in
  `output_units`; values are always in nats at that point in the code.
- **Transfer entropy `bidirectional=False` log level**: demoted from `warning`
  to `info` (this is the normal, expected default — not a user-facing warning).
- **`trainer.py` variable name**: `is_first_valid_epoch` renamed to
  `has_valid_baseline` to reflect its actual semantics (True once a baseline MI
  has been established, not on the first valid epoch).

## The notes written for 1.0.0 on 2026-09-30

These notes were written for a release of version 1.0.0 on 30 Sep 2026 that was not published. They describe the library before the work that the entries above record. The section `[1.0.0]` at the top of this file replaced them.

### Added

- `estimator='ksg'`, the Kraskov-Stögbauer-Grassberger estimator, which trains
  no network. Conditional MI, transfer entropy, interaction information and the
  quantities built on them use its conditional form (Frenzel and Pompe) on the
  same rows, so their result is one conditional estimate. Each column is first
  mapped through its ranks to a standard normal (Holmes and Nemenman), and rows
  closer in time than their autocorrelation time are never counted as
  neighbours. It runs in every mode except `'dimensionality'` and
  `'precision'`, and a call that sets `Model`, `Training` or `Split` settings
  warns that they have no effect. `neural_mi.estimators.ksg_mi` and `ksg_cmi`
  take arrays directly. Tutorial 01 and the README figures use it, and the
  `tutorials` extra no longer installs `benchmark-mi`. In more than
  `KD_TREE_MAX_DIM` dimensions it compares every pair of rows once and reads
  the joint neighbour distance and every count from that one pass, instead of
  one pass per space.

- `Training(train_subset_size='full')` evaluates the reported estimate on every
  training row. A train-side evaluation larger than `max_eval_samples` (from
  `train_subset_size` or `eval_train`) now runs in blocks of at most
  `max_eval_samples` rows whose values are averaged, instead of on one random
  subset of `max_eval_samples` rows, and logs that it did. `runs` reports the
  number of blocks as `train_eval_blocks`, and the train-side ceiling is set by
  the rows of one block.
- A class that names `window_size` in its `__init__`, built in or custom, now
  receives the window length, and a custom class that names `dropout` or
  `use_spectral_norm` receives those settings. A custom class used to get only
  its sizes.
- `Training(test_subset_size=...)` sets how many held-out rows are evaluated at
  every epoch: a count, `'full'` for all of them, or `None` (the default) for
  `min(n_test, max_eval_samples)`. A set larger than `max_eval_samples` is
  evaluated in blocks like the training side, the trainer logs it, and `runs`
  reports `test_eval_blocks`.
- Tests of the known answers the correctness fixes were found against
  (`tests/test_known_answers.py`), each with a tolerance that fails on the
  error its fix removed: the rate of a smooth process after whitening, an
  estimate unchanged across units under channel preprocessing, a W that starts
  late, a W window unlike X's placed by `offset_quantity`, and a step longer
  than the window. The accuracy tests against the oracle now allow a fraction
  of the exact value instead of half a bit. Writing them showed that KSG
  misreads values that tie, such as spike windows, and `USING.md` now says to
  use the trained estimators there. KSG also warns when it meets such values.
- Every number by which the library judges a result or its data is now a
  setting, with the value it had as its default, so no result changes. A
  warning that uses one of these numbers names the setting and the value that
  it used. `Training(...)` takes the thresholds by which the held-out curve is
  read and diagnosed (`level_noise`, `start_noise`, `resolved_noise`,
  `clear_se`, `approach_noise`, `fuzzy_se`, `fast_epochs`, `fall_noise`,
  `rising_epochs` and `rising_noise`). It also takes the thresholds of the
  ceiling and saturation warnings (`ceiling_fraction`, `saturation_fraction`
  and `saturated_epoch_fraction`), `amplification_threshold` for a quantity
  combined from several terms, `small_sample` and `nan_streak`. `Model(...)`
  takes `large_first_layer`, the size above which a first embedding layer is
  noted. `Preprocessing(...)` takes the data check's `scale_band`, `predicted_share`,
  `check_rows` and `sample_rows`, which change no stream. `dimensionality()`
  takes `confirm_steps` and the thresholds of its warnings,
  `warn_restart_spread_above` and `warn_reference_held_out_shortfall_above`. The
  six numbers that shape its default grid are constants of the function. A call
  that gives `embedding_dims` and `reference_dim` chooses the sizes itself.
  The rigorous fit takes `left_out_share`,
  `run()` takes `permutation_min_shift` and `min_permutations`, and KSG takes
  `max_tied_share`. The continuous processor takes `period_tolerance`,
  `padded_share`, `gap_multiple` and `bridged_share`, the categorical processor
  takes `max_encoding_width`, and the figure of a transfer entropy estimated
  both ways takes `direction_band`. `PARAMETERS.md` gives each default. The
  warnings about a scale far from unit scale no longer quote a measured example,
  and the warning about a small dataset names the regularising settings without
  suggesting values of its own.
- A run warns when the held-out value of the network read is below
  `Training(gap_share=...)` of a positive estimate, by more than `clear_se`
  standard errors of their difference. The estimate is read on the training
  rows, so it can exceed the information when the network fits those rows
  beyond what holds for new ones. The warning says that the held-out rows do not
  confirm the estimate. It is skipped for a curve that does not rise above its
  noise and for an estimate near its training-side ceiling, because their
  messages state both values.
- `Model(input_scaling='auto')`, the default, has each encoder remove the units
  and the offset of its input before its first layer. The statistics come from
  the training rows, with one scale per unit. Each channel of a continuous
  stream, or of rows passed in built already, is centred and divided by its own
  standard deviation. Every neuron of a spike stream shares one unit. Spike
  counts are therefore centred neuron by neuron and divided by the spread of the
  whole stream. Spike times are divided by their root mean square over the
  whole stream and are not centred, so their padding stays in place and a quiet
  neuron stays quiet. Categorical streams are left as they are. An encoder
  without biases is not centred, and DeepSets keeps its padding value. X, Y and
  W are each scaled by statistics of their own, so an estimate does not depend
  on the units of the data. `input_scaling='none'` scales nothing, as an unset
  `input_scaling` did before. Each network records how it scales each input.
- `Model(zero_start=True)`, the default, starts every score of a critic that the
  library builds at exactly zero. The separable critic starts half of each
  side's readout rows at zero, the first half of X's and the second half of Y's.
  The hybrid and concat critics start the last layer of the network that scores
  the pair at zero. The start then does not depend on the dimension of the data.
  Every encoder gives the layer that produces its embedding as `readout`. A
  shared encoder keeps its start, and a custom critic starts as its recipe
  builds it.
- `Model(linear_path=True)`, the default, gives an MLP encoder a linear map from
  its flattened input to its embedding, with spectral normalisation, multiplied
  by one trainable number that starts at zero. The path starts closed and opens
  as training finds a use for it. It gives the encoder the linear part of the
  dependence directly, which helps when the information is spread over many
  weak directions and the rows are few. An MLP without hidden layers and the
  MLP heads of the hybrid and concat critics have none, and a call that turns it
  off for an encoder without one is told that the setting has no effect.
- `result.best` ranks the configurations of a sweep by their held-out MI,
  averaged over each configuration's repeats. Its first row is the configuration
  with the highest held-out MI. The rows after it are those within
  `Training(top_se=...)` standard errors of it, so the held-out rows cannot tell
  them apart from the best one. `result.summary()` names them. The guidance to
  prefer, among configurations close to the best, the one whose training and
  held-out values agree best is gone.
- `Model(activation='leaky_relu')`, the default, sets the nonlinearity of every
  rectified hidden layer that the library builds: in the MLP, CNN, CNN2D, TCN
  and DeepSets encoders, the feed-forward blocks of the transformer, the MLPs
  around the encoders and the decoders. These layers were ReLUs. Only the MLP,
  CNN and CNN2D classes took an activation before, but no call could set it. A
  leaky ReLU keeps a small slope for a negative input, so a unit whose input is
  negative on every row can still learn. `'relu'` and the other activations
  remain options. The GRU and LSTM cells and the LRU block keep their own
  nonlinearities.

### Changed

- `Model(norm_layer=...)` now applies to every built-in encoder. The MLP and
  convolutional encoders normalise each hidden layer before its activation, and
  `'deepsets'` the hidden layer of its rho. The recurrent and attention encoders
  normalise the features that their output layer maps to the embedding. Before,
  only the MLP encoder and the MLP heads read it, so with any other encoder only
  the head of a hybrid critic was normalised. Without `norm_layer`, every encoder
  builds the same network as before. In `mode='dimensionality'` with the hybrid
  critic, `'auto'` is layer normalisation, so it now normalises the other
  encoders too.

- The warnings and the docstrings use the wording of the reference pages. The
  network at the chosen epoch replaces "the network read", an estimate comes out
  high or low rather than reading high or low, and the training curve replaces
  "the training-side curve". Five warnings start differently, so their entries
  in MESSAGES.md changed with them: `The chosen epoch may be unreliable`,
  `At the chosen epoch, the held-out MI of the network ...`, `... because a term
  came out negative on its training rows`, `step_size=... was taken as a
  fraction of window_size=...` and `... lie more than Preprocessing(offset_band=...)`.
  The held-out ceiling warning no longer says that SMILE's clip bounds its
  estimate, and the advice for a small dataset no longer gives a number of
  samples.

- The messages about a curve that does not resolve and about a negative reading
  suggest more epochs only when training ran to `n_epochs`. A run that stopped
  earlier stopped because its curve had stopped improving, so more epochs would
  not change it. They name data far from unit scale as a cause only for encoders
  that do not scale their input. The docstring of
  `generate_nonlinear_from_latent` no longer says that noise is added, since
  none is.
- `curve_diagnosis='flat top'` replaces `'fuzzy start'`, and
  `Training(top_se=1.0, band_share=0.3)` replace `approach_noise` and
  `fuzzy_se`. The band is every epoch whose smoothed held-out value lies within
  `top_se` standard errors of the curve's maximum, so the held-out rows cannot
  tell these epochs apart. The trainer reads the estimate at the band's first
  and last epoch, on the rows that the estimate is read on. It diagnoses a flat
  top when the two readings differ by more than `band_share` of the estimate.
  The warning says that another configuration may do better or that the data may
  not resolve the estimate more finely. `runs` gives `band_first_epoch`,
  `band_last_epoch`, `band_low` and `band_high` in place of `approach_shift`.
  The trainer keeps one more copy of the network, at the band's last epoch.
  `epoch_rule='peak'` keeps the copies at earlier tops as `'plateau_start'`
  does, since the band's first epoch is one of them.
- Each side of a shared encoder is scaled by statistics of its own. The two sides used to share one set, fitted
  on their rows stacked together. A channel counts as constant relative to the
  largest spread in its stream, so data in very small units are scaled too, and
  the statistics are fitted in double precision.
- The data check says which streams the encoders scale. Its warning about a
  scale far from unit scale fires only for a stream that the encoders leave as
  it is, covers a mean far from zero as well, and names `input_scaling='auto'`,
  the default. It also
  warns when the channel scales of a stream spread widely
  (`Preprocessing(spread_band=...)`), when a channel's mean is so far from zero
  that single precision resolves its variation coarsely (`offset_band`), when a
  channel has heavy tails, for which it suggests the copula (`tail_band`), and,
  in a stream that the encoders scale channel by channel, when a channel is mostly one repeated
  value, as padded or sparse rows are (`tie_share`).
- Helpers written twice now have one definition each: the promotion of a 2-D
  array to rows with a window axis (`utils.with_window_axis`, which replaces
  both `_ensure_3d`s), the conversion to a float tensor (`utils.float_tensor`,
  behind `run.py`'s and `embeddings_io.py`'s `_to_tensor`), `_batch_size_of`
  (in `models/critics.py`) and the embedding batch size (in
  `embeddings_io.py`).

- Every term of a difference quantity (`mode='conditional'`, `'transfer'` and
  `'interaction'`, with or without `rigorous=True`, their permutation trials,
  and the named quantities built on them) encodes X with one branch per part of
  X under one small MLP head (`BranchedEmbedding`). The joint term has a branch
  for the conditioning set and one for the rest of X, and the other terms one
  branch. Each branch is the call's X encoder, `embedding_model` or
  `custom_embedding_cls`. The conditioning set then takes the same path in
  every term, so the errors the terms make on it cancel in the difference. In
  transfer entropy from 64 linear-Gaussian source neurons over 10 bins of
  history, the estimate from time-shifted sources, where the transfer is zero,
  fell from a clear positive value to near zero. In conditional MI on
  independent rows the estimate with X shuffled fell to near zero, and the
  unshuffled estimate came down from above the exact value to it. Results of
  these quantities change. The conditioning term now trains first.
  `shared_encoder=True` is refused for a term of a difference.
- The joint term of every difference reads X as the pair (rest of X,
  conditioning set), in `mode='conditional'` and `'interaction'`, transfer
  entropy and every quantity built by offset alike. Its X used to arrive in one
  of two forms: one tensor whose last channels were the conditioning set, or a
  pair when the parts had different window lengths. Four stages refused the
  pair (permutation tests, decoders, variational encoders and corruption), so
  `mi_rate` could not be tested against a permutation null, and two more, the
  augmentations and the concat critic, read one tensor and would have failed on
  it. Every stage now takes the pair: the decoder reconstructs each part
  (`PairDecoder`), the augmentations and corruptions act on each part, a
  permutation null moves X's part, the concat critic joins the flattened parts,
  and `extract_embeddings` takes the pair as a tuple. X and W no longer need a
  common layout, so a spike X beside a continuous W runs, as do rows of W built
  with a window length of their own. A custom critic receives the pair in the
  joint term, with each size of X a pair, and a recipe that cannot build for
  it is told so.
- `curve_diagnosis='fuzzy start'` is measured instead of read from the shape
  of the held-out curve. The trainer reads the training-side value also at the
  start of the curve's approach to its top, the first epoch within 3 noise units
  of it, on the same rows, and diagnoses a fuzzy start when the two readings
  differ by more than `FUZZY_SE` of the estimate's standard errors: the spread of its
  evaluation blocks over the root of their count, or $\sqrt{2I/N}$ for a single
  block. The per-network records report the difference as `approach_shift`. The
  shape rule fired on every slow approach, whether or not it moved the
  estimate.

- `SharedLatentGaussian` is replaced by `LatentGaussian`, the general
  linear-Gaussian latent model: latent dynamics `Phi` that can couple
  components, an innovation covariance `Q`, a readout matrix per process and
  noise per channel. One group of latents can then drive another, so transfer
  has a direction, and a process can carry memory of its own.
  `LatentGaussian.shared(...)` takes the arguments `SharedLatentGaussian` took
  and builds the same model: the same samples bit for bit and the same exact
  values to floating-point precision. A spec can name channel indices in place
  of a process. `storage_transfer(target, sources, k=None)` gives active
  information storage and transfer entropy from `k` bins of history or, with
  `k=None`, from the infinite past through the steady-state Kalman filter.
  `mi_rate` integrates the spectral density of any `Phi`, and `phi` and `tau`
  are the memory and correlation time of the slowest latent mode.
- A message that needs the user's attention is a Python warning with a
  category, and logging carries only what the library did. Fifty-six of the 75
  `logger.warning` messages became warnings, so filters and tests can act on
  them: unreliable rigorous fits, truncated or mismatched data, ignored
  settings, leakage, NaN values and the ceiling among them. Messages that only
  report what the library did as asked moved to the info level: blockwise
  evaluation, the dimensionality grid, the decoder fallback, relabelled
  categories, sorted spikes, excluded bursty neurons, the networks saved under
  labels, the backbone's channel adapter, the cost of a permutation test over a
  grid, and windows a `shift_time` epoch moved out of range. The count of a
  repeated message comes through the channel of the message it counts, a
  warning of the same category or a log line at the same level. The four
  messages for unequal dimensionality halves are one, a warning when the user
  set `shared_encoder` and info when the mode's default is turned off. `Split`
  settings that custom `train_indices` and `test_indices` replace are named in
  the warning about settings with no effect, which replaces a message that
  fired with or without them. The amplification warning no longer tells every
  caller to check the ceiling, and says that its factor assumes independent
  errors in the components. `reference/MESSAGES.md` states the rule and lists
  the informational messages in a section of their own.
- A call that names no device trains on the CPU unless a GPU is clearly faster
  for it (`neural_mi.device`). It used to take CUDA, then MPS, whenever one was
  present. On the small networks typical of neural data an Apple GPU trained
  several times more slowly than the CPU, and parallel workers all trained on
  the one GPU and waited for each other. Before the trainings start, the
  library times a few training steps of the first network on the CPU, with the
  threads each worker will get. A call whose trainings would take less than
  `GPU_WORTH_SECONDS` there stays on the CPU. Otherwise the steps are timed on
  the GPU, which is used only if it beats the CPU workers together by the
  factor `GPU_MARGIN`. A worker process trains on the CPU unless the call names a device.
  The decision is logged at the info level, and each network's `device` is
  recorded in `runs` or the trainings table. Datasets and loaded models
  without a device also default to the CPU now.
- The reported values are read at the earliest epoch at the top of the smoothed
  held-out curve (`Training(epoch_rule='plateau_start')`, the default), within
  half the curve's own noise of the top's level, not at its maximum. On a clean
  peak the two agree. On a plateau the maximum landed wherever the noise was
  highest, often many epochs into a stretch where the network only fitted its
  training rows further, which raised the training-side value.
  `epoch_rule='peak'` reads the maximum as before. `runs` gives the maximum as
  `peak_epoch` and a diagnosis of the curve as `curve_diagnosis`, and a curve
  that cannot support the choice warns: a top that does not stand clearly above
  the noise, a curve still rising when training ends (this replaces the warning
  for a best epoch at the final epoch), a top reached within the smoothing's
  reach of the start, or an approach so slow that the start of the top is
  uncertain. `peak_fraction` below 1 takes its fraction of the maximum and
  reads that epoch when it is earlier than the epoch the rule reads.
- The CNN encoder (`embedding_model='cnn'`) reads its convolutions at every
  position of the window by default, so it keeps where in the window a pattern
  occurs. It used to average them over the window, which discards the lag of a
  history window. `Model(cnn_pooling='mean')` restores the average. Results of
  CNN encoders change, and the CNN's last layers grow with the window length.
- Training stops once the smoothed held-out curve has not improved for
  `patience` epochs, 30 by default, and `n_epochs`, now 300, caps a curve that
  keeps improving. Every network outside `mode='dimensionality'`, which keeps its
  own budget, used to train for 50 epochs with stopping off. Shifted windows
  give the network new windows every epoch, so its held-out curve keeps rising
  for longer. On slowly varying data with known answers a run with shifted
  windows was still rising at 50 epochs and reached its top only many epochs
  later. Without shifting the curve tops within a few epochs and falls, and a
  longer fixed budget made those runs read lower, because the epoch rule then
  read an earlier epoch (see the curve's noise under Fixed). Stopping gives each
  run the epochs it needs. Calls with shifted windows on slowly varying data
  take longer than before.
- The tutorials, the README quickstart, the examples in `USING.md` and the
  tests that check an estimate against an exact value train the default model
  with the default training. Each used to set a configuration of its own, and
  none of them was the default, so what they showed was not what a call
  without settings gives. Where one still sets something, it says why: the
  tutorial 05 cap on the evaluation group that shows InfoNCE's ceiling, the
  smaller batches of its smallest samples, the full training curve of tutorial
  02, and ANATOMY's call that repeats the settings of its hand-written loop.
- The README's sample-size figure showed ten shared dimensions in a thousand
  channels per side, read by `mode='rigorous'` with a network of its own. KSG
  climbed steadily with the samples there, as if more data would close the
  gap. The figure now shows twenty shared dimensions in five thousand channels
  per side, read by NeuralMI on its defaults without bias correction. Every
  point averages both estimators over independent datasets. The figures
  notebook estimates them at once in the library's worker pool, through a
  function in `docs/figures/sample_sweep_draw.py` that the workers import.
  NeuralMI climbs close to the true value with fewer samples than channels. KSG
  stays far below it and barely moves. The README and the docs' landing page
  describe it that way.

### Removed

- `Training(shift_time=...)`, folded into `shift_windows`: one offset per epoch
  moves every stream, spike or regular. `Output(max_index_reduction=...)`,
  which bounded the windows a time shift could drop, now that a shift drops
  none. The conditional and interaction code that merged X and W before
  windowing, the trim tolerances that reconciled their row counts, and the
  window-shift builders behind them, all replaced by the row plan.

- `embedding_model='dual_branch'` and `Model(branch_model=...)`. A joint X whose
  parts have different window lengths (`mi_rate`, `instantaneous_exchange`,
  `directed_information_rate`) is branched like every other, with
  `embedding_model` as each branch, and these quantities no longer require a
  particular model. `DualBranchEmbedding` is now `BranchedEmbedding`.

- `Conditional(align=...)` and the `_condition` tag, now that every joint term
  reads the pair. With them went the code that joined X and W along the
  channels and split them again for the branches (`conditioning_parts`), the
  channel layout and window broadcast that let a categorical W be joined to X,
  and the refusals of a pair.

- `time_shift()` on the window datasets, the `time_offset` each kept, and the
  `time_shift` path through `PairedTemporalDataset._build_windows` to the
  subset views. Training moves windows through the row plan's shifter, and
  nothing in the library called them. The handler's clamp of a shifted extent
  went with them. So did `offset_rows(series=)`, which only a test passed, and
  the two branches of `row_identity` that no task reaches: a shifter of several
  streams without the plan's identity, and a dataset with a window manager.

### Fixed

- A grid over `Model(input_scaling=...)` or `Training(shift_windows=...)` now
  runs every configuration as a separate call with its settings would. `run()`
  worked out how the encoders scale each stream, and whether the rows are cut
  once or by each task, from the base settings before the grid applied. Every
  configuration of such a grid therefore used the base value without a warning.
  In `mode='sweep'`, the conditional modes and `block_mi`, a grid over
  `input_scaling` gave the result of `'auto'` for `'none'` too, although
  separate calls differ. A grid over `shift_windows` from a base that does not
  shift left the rows unshifted, in `run()` and in the named quantities that
  thin their rows by a stride. Both settings now join the processor parameters
  as settings that change the preparation of a call
  (`defaults.PREPARATION_SETTINGS`), so a grid over one of them prepares the
  data once per value. The checks and messages that run once per call read
  every configuration of the grid: the count of held-out rows in the data
  check, the advice for a small dataset, the check that a sequential encoder
  has a time axis, a `hidden_dim` list that overrides `n_layers`, and the notes
  on the loss of decoders and variational encoders.
  `tests/test_grid_contract.py` checks, for every setting that a grid accepts,
  that a configuration gives the same estimate, epoch and diagnosis in a grid
  as alone.

- `estimator='smile'` is again the estimator of Song and Ermon (2020). Since
  March 2026 the library had also clipped the scores of the paired samples and
  had trained the Jensen-Shannon term on the clipped scores. The estimate could
  then not exceed twice the clip (10 nats at the default clip of 5). It also fell
  below the true value once many paired scores exceeded the clip. Now the clip
  applies only to the scores of the unpaired samples in the normalising term,
  while the Jensen-Shannon term trains on the raw scores.
  `test_smile_clips_only_the_unpaired_scores` checks both. USING, PARAMETERS,
  MESSAGES and THEORY describe this form.

- `mode='dimensionality'` has eight fixes that came from checking its docs
  against the code. `tests/test_dimensionality.py` and `tests/test_best_epoch.py`
  check each one.
  - Each split now stops its grid once its own dimension is confirmed, and only
    the splits whose curve stayed short of the threshold get the extension.
    Before, every split kept fitting until the last split had confirmed, and the
    extension refitted every split. Those fits could raise the plateau of a split
    that had already confirmed its dimension and move that dimension. The fits of
    a split are now those of a call with that split alone.
  - `details['stopped_early']` is now set after the extension. It says whether
    the grid of any split stopped before its last value.
  - The call warns when the values that follow a reported dimension do not
    confirm it. Either the best restart at one of the next `confirm_steps` − 1
    values falls below the threshold again, or the grid ends first.
  - The `held_out_gap` check compares the median held-out MI of the reference
    networks with their median training MI. It compared the median held-out MI
    with the plateau (a maximum), so it warned too readily.
  - The ceiling check uses the log of the held-out rows in one evaluation block,
    as the trainer does. With more held-out rows than `max_eval_samples`, it used
    the log of all of them and warned too rarely.
  - `split_method='random'` no longer draws the same division of the channels
    twice. With few channels, the mode runs each possible division once and says
    so.
  - A refit can no longer make the reference smaller. The reference is fitted
    again at 4 times its participation ratio when twice the ratio reaches 75% of
    its size, so the new reference is at least 1.5 times as large.
  - With `peak_fraction` below 1, the participation ratios come from the network
    that gives the reported estimate rather than from the network at
    `best_epoch`. This holds in every mode.

- The ceiling warning now judges the value that the run reports, after the
  trainer sets a negative reading to 0 and at the epoch that `peak_fraction`
  reads, so it no longer quotes a value that the run does not report. Each side
  has its own message. A held-out value near its ceiling may understate the
  information. Its message says how to raise that ceiling, with a larger
  `max_eval_samples` when the split holds more held-out rows than one evaluation
  scores and with more held-out rows otherwise. An estimate near the training-side
  ceiling while the held-out value is not may overstate the information,
  because a network can read its training rows that close by memorising them.
  That message no longer says that the true MI may be higher.
  `train_saturation` is now the reported estimate over its ceiling. The warning
  about a held-out curve that does not rise above its noise ends with the
  estimate and the held-out value of the network read, and comes after the
  estimate is set.
- Nothing scaled or whitened data before the networks, and estimates depended
  on units: a pair could read close to its true value at unit scale and close
  to 0 far from it. On smooth, finely sampled
  signals the conditioning term of `mi_rate` is several nats and the rate a
  small residual of it. `Preprocessing(channel=..., time=...)`, opt-in and
  recorded in `result.params`, transforms each continuous stream before rows
  are built from it, fitted on X, Y and W apart. The channel transforms
  (`'zscore'`, `'zca'`, `'pca'`, `'copula'`) are invertible and leave every
  quantity unchanged, and `PCA(n_components=k)` below the channel count warns.
  `time='ar'` filters each channel by its own autoregressive fit (order by AIC
  up to 10 log10(T), length kept), which leaves the rate quantities unchanged
  and warns for any other. Spike-time and categorical streams take neither and
  say so, rows passed in take the channel transform only, and a transform of
  your own (`nmi.preprocessing.Transform`) warns that it cannot be checked.
  `preprocessing.prepare` is the one step every path takes, and
  `utils._whiten` and `ksg.prepare` use the same transforms. Every call also
  checks its streams first and changes nothing: it warns about non-finite or
  constant channels and channels more than ten times from unit scale (unless
  the encoders scale their own inputs), reports each stream's scales and, for a
  rate quantity, how much of each channel's variance its own past predicts,
  and reports how many rows reach the estimator, how many are held out and
  their scale. It reads large streams in stretches of 100,000 rows.

- Binned spikes were divided by the bin width by default, so one spike became
  100 in 10 ms bins and 1,000 in 1 ms bins, and on the library's spike
  generator the estimate was 0 at both widths. `normalize_bins` now defaults
  to False, so rates are opt-in like every other change to the data.
  The encoders' input scaling (`Model(input_scaling='auto')`, the default)
  removes the units of the rows they receive, with statistics the trainer fits
  from the training rows before the first epoch. They are saved with the
  network and applied by `extract_embeddings`. With it a pair reads the same
  value at unit scale, ×1e3 and ×1e-3, where it read 0 at both ends.

- `Model(custom_critic=obj)` trained the one object it was given in every task:
  with `n_workers=1` each repeat continued the previous one's training, the
  caller's object was trained in place, results depended on `n_workers`, and a
  difference quantity failed with a shape error because every term shared a
  critic sized for one of them. `custom_critic` now takes a class or function,
  which `build_critic` calls in each task, under that task's seed, with the
  input sizes and architecture settings it names, as `custom_embedding_cls`
  works, so every repeat and every term trains a critic of its own. An object
  is refused with a message showing the new form, and the recipe is saved with
  the network.

- `Trainer.train` declared defaults of its own (patience 10, `shift_time` and
  `shift_windows` False, units nats, `verbose` True) against the schema's
  (1000, True, True, bits, False), fallbacks named a kernel size of 7 and
  dropout 0.3 that never applied, and the encoder and decoder classes declared
  values of their own. The settings saved with a network for
  `extract_embeddings` lacked `bias`, `cnn_pooling`, the Y-side settings, the
  head sizes, the difference-term settings and the processor parameters, so
  such a network could not be rebuilt as it was trained. Below the signatures
  of `run()` and the named quantities, every default now comes from the schema
  (`defaults.default_of`, `defaults.setting`), and a test fails on a default
  written a second time. The settings `build_critic` reads and those
  `save_network` saves are one list (`utils.ARCHITECTURE_KEYS`).

- `shift_windows` reached `block_mi`, which windows through a processor, but
  never the quantities built by time offsets on the same data, and a window
  shift moved windows by up to a whole window even when they started one
  sample apart. A shift now applies wherever rows thin a series, their starts
  more than one sample apart, and moves them by less than one step: a window
  shift is drawn within one step, so windows that start one sample apart never
  move, and the rows a `stride` above one thins in the quantities built by time
  offsets (the named ones, transfer entropy, `offset_quantity`) are built at
  every step, of which each epoch keeps one in every `stride` from a phase
  drawn afresh. The split's leak check counts the extra step a shifting row
  reaches, which it did not count for a window shift, and an explicit
  `shift_windows=True` on rows one step apart says why it has no effect.

- `mi_rate` defaulted `half_width` to 20 samples, although both windows change
  the answer: in the easy regime of the accuracy test `half_width=20` spread
  several times wider around the exact value than `half_width=5`. Window
  parameters were not validated as `stride` is: `mi_rate(h=-1)` ran as `h=0`,
  `k=0` and `history_window=0` built arrays without columns, and other values
  failed inside torch. `half_width` is now required, and every window parameter
  (`k`, `future_k`, `h`, `half_width`, `history_window`, and
  `mode='transfer'`'s `history_window` and `prediction_horizon`) must be a whole
  number of steps, at least 1, or at least 0 for a conditioning history. At
  `h=0` or `k=0` there is nothing to condition on, and the call warns and names
  what it computes with one network: `instantaneous_mi` for
  `instantaneous_exchange` and `directed_information_rate`, and I(X_{-L..L};
  Y_0) for `mi_rate`, which is `instantaneous_mi` at `half_width=0`.

- Six hand-written builders of the named quantities' rows did what
  `build_offset_arrays` does, and `processing=` reached the named quantities
  four ways. With overlapping windows (`window_size=10`, `step_size=2`)
  `mi_rate` put 8 of the 10 samples of Y_0 into its own conditioning set. On 10
  ms spike windows `instantaneous_exchange(k=0)` kept silent windows (5,992
  rows) and `instantaneous_mi` dropped them (51 rows), although both compute
  I(X_0; Y_0). At `k=0`, `instantaneous_exchange` and
  `directed_information_rate` ignored `stride`. Every named quantity defined by
  time offsets now builds its rows from its spec through `build_offset_arrays`,
  which also gives the rows' geometry, and transfer entropy builds its
  histories from its own spec. `processing=` reaches all of them through one
  path that puts every stream on one grid of rows one step wide that tile
  time, and a grid whose rows are wider or overlap is refused.
  `instantaneous_mi` builds the same rows as the `k=0` forms, takes a
  `stride`, and refuses rows already windowed, which go to `nmi.run()`.
  `nmi.offset_quantity(data, spec)` runs a spec with no function of its own the
  way the named quantities run, so its rows carry their geometry, which arrays
  passed to `nmi.run()` by hand do not.

- The hybrid critic's head, the concat critic's network and the pretrained
  backbone's head were built with spectral normalisation on and ignored
  `dropout`, `norm_layer` and `bias`. The branched head of a difference term
  followed spectral normalisation and dropout only over MLP branches and never
  `norm_layer`. TCN blocks used dropout 0.2 and the transformer PyTorch's 0.1,
  which `Model(dropout=...)` never reached, and nothing warned. Each built-in
  encoder now declares the Model settings it reads, `build_critic` passes it
  exactly those, a custom encoder gets every setting its `__init__` names, and
  every MLP built around the encoders reads `use_spectral_norm`, `dropout`,
  `norm_layer` and `bias`. `dropout` reaches TCN, the transformer and stacked
  GRU and LSTM layers. A setting that no network of the call reads warns,
  including the encoder settings under `critic_type='concat'`, which builds no
  encoder. `CNN1D` takes `cnn_pooling` under that name. The concat critic's
  network is sized from the flattened inputs, which a channel-style
  `embedding_model` broke. Spectral normalisation stays on by default.

- The small-sample check counted rows in all and fired below 200. `block_mi`
  with 20-sample windows on 20,000 samples built 1,000 windows with 99
  held-out rows, read well under half the exact value, and warned only that
  the curve was still rising. The held-out count is now computed in one place,
  `trainer.held_out_rows`, which both splits use. The blocked split used to
  round it down for round counts, holding out 29 of 300 rows at
  `train_fraction=0.9`, while the random split held out 30. A call whose
  held-out rows are fewer than one training batch now says so, in the data
  check's line on the rows: the held-out curve chooses the epoch the estimate
  is read at, its rows are each other's negatives, and on so few rows its noise
  is large and its ceiling lies below that of a training batch. It counts the caller's own `test_indices` when
  given, and does not apply to a nonparametric estimator. Every warning about
  the held-out curve then names the count.

- A held-out curve was `'not resolved'` only when its top stood less than 8
  times its epoch-to-epoch noise above zero. Every epoch scores the same
  held-out rows, so their sampling error moves the whole curve together and
  never shows in that noise, and a network that learned nothing could sit flat
  a little above zero and pass: a value just above zero on 14 held-out rows
  was read as resolved, with a warning that blamed a top reached too fast. A top must now
  also stand 3 standard errors of its held-out rows above zero
  (`epochs.stands_above_zero`), the line that decides how the terms of a
  combined quantity enter it, so the diagnosis, the trainer's warnings and the
  combination read one line. The fuzzy-start check leaves out a training-side value at or below
  zero, whose standard error from a single block is 0 and made any shift count.

- Whether rows are in time order was decided in six places from different
  signals, and rows built by offset (active information storage, predictive
  and cross-predictive information, `mi_rate`, instantaneous exchange, the
  directed information rate) triggered none of them. Their blocked split never
  checked for shared samples, a random split of them did not warn, a block
  shuffle moved them one row at a time, and `rigorous=True` cut them into
  chunks in a random order, so each chunk's blocked split was random over rows
  that share almost all their samples. Whatever builds rows now records their
  geometry once (`neural_mi/data/rows.py`): `row_step`, the distance between
  the starts of consecutive rows, and `row_span`, the stretch one row covers.
  The processors record their windows, the named quantities the rows they
  slice (built on the grid's own windows under `processing=`), and transfer
  entropy its histories, whose span now includes the predicted step. The
  blocked split's leak check, a new warning for a random split of rows that
  share samples, the split `mode='dimensionality'` shares across its fits, the
  rigorous chunks and the block shuffle's block length read that record. The
  two rigorous paths cut their chunks with one chunker, and the scalar path
  now warns about chunks too small to fill an evaluation batch as the other
  did. `Rigorous(temporal_chunking=False)` on a recording each chunk windows for
  itself, which cannot be permuted, now raises instead of cutting each chunk
  as the range between two windows drawn at random. `runs` reports `row_step` and `row_span` in place of
  `leak_check_step` and `leak_check_window_size`, and the schema no longer
  lists a `temporal_chunking` for conditional MI, transfer entropy and
  interaction information, which no config could set.

- A quantity combined from separately trained networks (conditional MI,
  transfer entropy and the quantities built on them, such as `mi_rate`, and
  interaction information) read each term at its reported value, which is 0
  when the network's training-side value came out negative. When the
  conditioning term of `mi_rate` read negative on its training rows while its
  held-out value stood clearly above zero, the result was the joint term
  alone, many times the true value, with an amplification factor of 1 and no
  warning about the combination. One helper, `sweep.combine_terms`, now combines the terms of
  every such quantity, repeat by repeat, by one rule. A network whose
  training-side value is negative while its held-out value stands clearly above
  zero (by more than 3 standard errors, `epochs.stands_above_zero`) has two
  readings that contradict each other, so its term has no value and neither has
  its repeat: the repeat is NaN in `runs`, the new `failed_term` column names
  the term, the new `n_failed` column of `dataframe` counts it, and one
  `CombinationWarning` says which terms failed in how many repeats. A network
  that learned nothing distinguishable from zero enters as 0, which is the value
  of a term that is zero, and a second `CombinationWarning` names it, since a
  term that its network missed reads the same and nothing else would show it.
  The trainer draws the same line when it warns about a negative training-side
  value, and a reading within noise of zero now says the network learned
  nothing instead of blaming too few epochs. The warning quotes the held-out
  value of the network read, where it quoted the maximum of the held-out curve
  as though that were the value at the epoch read. A rung of a rigorous ladder whose
  term failed is NaN and left out of the fit like one that produced nothing.
  `result.summary()` now gives the number of repeats its spread uses.

- The count that ends a notebook cell ("... was raised 3 times in this cell
  and shown once") named IPython's own file in the environment's
  site-packages, since no line of the cell is running when the cell ends. A
  count now names the line the first warning of its kind named, in a cell, a
  call or a `grouped_warnings()` block alike.
- The held-out curve was smoothed with its ends mirrored, so the first epoch
  took the median of the epochs after it. On a curve that rises within one or
  two epochs and then falls, epoch 0 became the start of the top and its
  undertrained network was read. In tutorial 03 this read the joint network
  of conditional transfer entropy at epoch 0 and turned its repeats strongly
  negative against a small positive exact value. The curve is now held at its
  end values beyond its ends, and those repeats scatter around the exact value.
- A repeat of a difference quantity (conditional MI, transfer entropy and the
  reverse direction) or of a rigorous fit that came out negative was reported as
  0 and then left out of `mi_mean` and `mi_std` as a repeat that produced
  nothing. Averaging only the positive repeats of a small difference read high.
  In tutorial 03, transfer entropy reported its one positive repeat with no
  spread while the mean of its repeats was negative. Such a row now averages every repeat's measured value, reports
  the mean as 0 when it is negative and keeps it as `mi_raw_mean`, and `mi_std`
  is the spread of every repeat. The rungs of a difference's rigorous ladder
  carry their signed measured value too, so the fit no longer drops the
  negative ones. A single network's repeat reported as 0, which learned nothing
  that generalises, is still left out and counted in `n_zero`. The permutation
  test summarises each trial with the same function as the observed row.
- `estimator='ksg'` in conditional MI and interaction information with
  windowing through `Processing`: KSG used to look for the joint term's
  conditioning set in data it does not see on that path. It now reads it as the
  second part of the joint term's pair.
- The documentation of the block-MI offset and of `mi_rate`'s two windows. The
  offset $b$ of $I_w = \bar{I}w + b$ is $E_X + E_Y - E_{XY}$ in excess
  entropies and takes either sign. The docs gave it as positive, so that
  dividing a windowed value by its length would always read high. A narrow
  window on X reads low in every case, and a short history on Y reads high or
  low. The docs said the two windows bias in opposite directions, a short
  history always high. THEORY.md derives both, with a case of each sign. The
  advice to sweep one window past its knee and then the other stands.
- tqdm's "IProgress not found" warning, which a notebook without ipywidgets
  raises when the library is imported, is silenced as intended. The filter
  named `UserWarning`, and tqdm raises its own `TqdmWarning`.
- Worker processes (`n_workers` above 1) each get an equal share of the CPU
  threads, `os.cpu_count() // n_workers` and at least one. Each worker used to
  start PyTorch's full thread pool, so the workers together ran several threads
  per core, and small networks trained more slowly than with one thread per
  worker. A count set through `OMP_NUM_THREADS` is kept, and every worker sets
  its count explicitly, since PyTorch's own reading of `OMP_NUM_THREADS`
  differs between platforms. All
  pools now open through one helper, `neural_mi.parallel.worker_pool`.
- `Model(n_layers=0)` builds a linear MLP, the input mapped straight to the
  embedding, as the parameter's minimum of 0 implies. It used to build one
  hidden layer anyway. The other encoders, which cannot have zero layers,
  refuse it with a message naming the encoder instead of crashing (CNN),
  failing inside torch (GRU, LSTM) or building no layers (transformer).
- The reported value comes from the network at `best_epoch`. The epoch was the
  peak of the held-out curve smoothed after training, but the network evaluated
  was the one saved during training at the last epoch where the running
  smoothed curve, which cannot see later epochs, still improved. The two
  differed by an epoch or more on most noisy curves, and on a curve that falls
  after its peak the later network had already started to overfit. The trainer
  now keeps copies of the network for the epochs that can still turn out to be
  the peak and evaluates the one at `best_epoch`. `peak_fraction < 1` likewise
  evaluates the first epoch whose smoothed held-out MI reaches that fraction of
  the peak, and an epoch whose held-out value is NaN is never chosen.
- Every epoch evaluates the same held-out rows. When the held-out set was larger
  than `max_eval_samples`, each epoch drew a fresh random subset of it, so the
  held-out curve that picks the epoch carried the noise of changing rows, and
  settings that drew other random numbers first (such as `train_subset_size`)
  changed which rows were drawn. The rows are now drawn once, right after the
  split, from the run's own generator: one contiguous stretch per held-out block
  for a blocked split, random rows for a random split.
- Evaluation subsets on the training side (`train_subset_size`, `eval_train`)
  follow the split like the held-out rows: one contiguous stretch per training
  segment for a blocked split, random rows for a random split. Under a blocked
  split of non-temporal data they used to be random rows.
- The terms of a difference quantity (`mode='conditional'`, `'transfer'`,
  `'interaction'`, `rigorous=True` on them, their permutation trials, and the
  named quantities built on them) split and evaluate the same rows whether or
  not a seed is passed. Without a seed, each term used to draw its own split
  and evaluation rows, so the difference compared two different training sets.
  A call without a seed now draws one from NumPy's global state and records it
  in `Results.params['random_seed']`, and the trainer draws its split and
  evaluation rows from a generator of its own seeded per task, so other random
  draws cannot desynchronise the terms.

- The terms of a difference built their rows each from the streams it read, and
  read the same rows only where those streams agreed. With spike times in
  `mode='conditional'` or `'interaction'`, each term started its grid at the
  first spike of its own streams and dropped the windows where one of them was
  silent. A W that started 40 s after X gave the joint term rows from 0 s and
  the conditioning term rows from 40 s, and the default call read a clearly
  positive conditional MI where the truth is 0. Under
  `Conditional(align='dual_branch')` (since removed) with `shift_windows`, a W
  with a window or step of its own was cut on a grid of its own and the
  conditioning term cut Y on that grid: the call crashed where W gave fewer
  rows than X and read far below the true value otherwise. Spike X and Y with a
  continuous or categorical W crashed under the default `shift_time` with an
  `UnboundLocalError`. With a step longer than the window, X and Y were
  shifted by different amounts on some epochs. Inside a task Y could lose the settings it took from X, interaction
  information read W with X's settings, and the bursty-neuron exclusion was
  fitted per term, so the terms could exclude different neurons of W.
  `run()` now builds one row plan per call and processor configuration
  (`neural_mi.data.plan.RowPlan`) over every stream any term reads: the grid
  from the latest start to the earliest end, one window and one step, each
  stream's settings resolved once from the schema, the windows kept where every
  stream is valid, and the fits made per stream. Every term selects its streams
  from the plan and every task builds its rows from it, so the terms read the
  same rows by construction. The rigorous ladder cuts the plan into the plans of
  its chunks, and a permutation trial moves X inside the plan without moving its
  grid. Each task also reports which rows it read
  (`data.rows.row_identity`), and `sweep.combine_terms` refuses a repeat whose
  terms read different rows. On the example above both terms read the same
  rows from 40 s. A stream that asks for a
  window or a step other than the grid's is refused, with a pointer to
  `nmi.offset_quantity` for a stream placed at offsets of its own. A pair under
  `rigorous=True` and shifting, which was refused, runs, each chunk a plan of
  its own.

- Window shifting is one mechanism. Each epoch draws one offset within one
  step, and every stream's windows start that much later: the rows stay the
  same rows, so the split, the evaluation rows and the shifts are the same in
  every term. The grid leaves one step at its end for the shift. On a grid in
  time (spike streams, irregular clocks, clocks that start apart) a row whose
  moved window fails a stream's rule keeps its unmoved windows for that epoch,
  so training never sees a silent window the estimate leaves out. Before,
  spike streams were shifted by up to one window with the windows kept per
  epoch, and regular streams within one step with a shift clamped per stream.
  `shift_windows` now reaches every mode that windows raw streams.

- The processor settings' defaults lived in `handler.py` and the dataset
  classes. They are in the schema (`defaults.PROCESSOR_DEFAULTS`), which every
  stream's settings are resolved from, and PARAMETERS.md is checked against it.
  `drop_empty_windows=True` stays the default and is documented as the one
  default that changes the data, since in spike times silence looks the same as
  no recording. On the rows the quantities defined by time offsets build, which
  keep every window, setting it warns that it has no effect.

- A rigorous fit (`mode='rigorous'`, `rigorous=True`) used every rung that
  produced a value, including rungs whose held-out curves never rose above their
  own noise. Those rungs read noise, noise hides curvature, and none of the
  checks behind `is_reliable` asked whether a rung had learned anything. In
  tutorial 02 at its starved size the ladder's deep chunks were too small for
  their networks, the extrapolated value sat far below both the single run and
  the exact value, and `is_reliable` was `True`. A rung whose held-out curve does
  not resolve is now left out of the fit like one that produced nothing, a
  warning gives the count at each $\gamma$, and the new `unresolved_rungs`
  column of `runs` counts them. A rung of a difference is left out when its
  joint term does not resolve, since a smaller term can read nothing because it
  is zero. A $\gamma$ that loses half or more of its rungs to either cause now
  drops out of the fit with the rest of them, which would be the networks that
  happened to learn. Kept, those rungs tilt the line: on a sample a little
  larger than the starved one, a fit that kept them read below the exact value
  by more than its interval and was called reliable. `min_gamma_points` then
  decides whether enough values of $\gamma$ remain, and `result.summary()` gives
  both counts when too few do. A ladder with no value of $\gamma$ left reports
  an unreliable NaN, or an unreliable 0 when every rung produced nothing.

- The warning for a random split of rows that share samples said that the
  held-out curve follows the training rows and the value read is high, and
  tutorial 04 measured that on windows one sample apart. That measurement came
  from window shifting, which moved windows one sample apart by up to a whole
  window each epoch until it moved them only within one step (the entry above
  on `shift_windows` and `block_mi`), so that training windows landed on the
  held-out ones.
  On the same windows a random split now reads like a blocked one with the
  default MLP, which takes a window one sample over for a different input. It
  reads far above the exact value with a recurrent encoder or a CNN that
  averages over positions, which take that window for a copy. The warning and
  `MESSAGES.md` now say which encoders it concerns, and tutorial 04 section 7
  measures both.

- The warning that fewer rows are held out than one training batch fired on
  every dataset smaller than ten batches at the defaults, whatever the held-out
  curve then showed, including where the estimate landed near the exact value.
  The data check's line on the rows now says so instead, and every warning
  about the held-out curve still names the count when it is small.

- The count of repeated warnings missed exact repeats. Python shows a warning
  once per line and text unless a filter says otherwise, so a message that
  repeated exactly never reached the count, and a notebook cell reported a few
  raises where it had dozens. A call now lets every raise through to be
  counted, by a filter of the lowest priority that the caller's own filters
  still come before. Two messages whose first sentence is the same, such as a
  curve warning with and without its note on the held-out rows, are one kind
  with one count line, where the cell used to end with two lines quoting the
  same words.

- The tutorials printed many kinds of warning their text did not read. Each
  one now says which warnings its runs print and why: tutorial 02's starved
  points, tutorial 03's small differences, tutorial 04's random split and
  bridged windows, and tutorial 05's small evaluation and smallest populations.
  Tutorial 02's smallest samples train with a batch that shrinks with the
  sample, as tutorial 05's do, so that an epoch is more than one step.
  Tutorial 03 trains at a learning rate below the default. At the default its
  networks reached their top within the first few epochs, too early for the
  library to place it, and the library warned and advised a lower rate. At the
  lower rate those warnings are gone and the estimates read as before.
  Its window sweep in section 3 keeps the default rate. A wider window leaves
  fewer rows and so fewer steps per epoch. At the lower rate the networks of
  the widest windows were still learning when training ended.

- The epoch rule measured a held-out curve's noise over the whole curve. Past
  its top a curve falls as the network fits its training rows, and it grows
  noisier as it falls. The longer training ran past the top, the larger the
  noise, the lower the level the top had to reach and the earlier the epoch
  read. With stopping off, runs without window shifting read lower at every
  longer budget, and `mi_rate` on a smooth process read its first epoch, far
  below the exact value, where a 50-epoch run read most of it. The noise is now
  measured near the top: on the raw curve up to its smoothed top and the
  epochs the smoothing reads past it, a span the smoothing settings set and no
  constant of its own. A run reads the same epoch however long it trains past
  its top. Runs that stop by patience read differently too, since the epochs
  of their fall had entered the noise as well: on curves with known answers
  they read closer to the exact value on average.

- KSG breaks ties with noise drawn for each variable apart. On values that tie,
  such as a spike window's empty slots or a count, a variable and an exact copy
  of it then stop looking alike, and a conditional estimate given that copy
  read away from zero where the truth was 0, with nothing to say so. A column
  whose values mostly tie now warns, and the message names the variable and the
  column. The estimator itself is unchanged: ties broken alike in every
  variable would keep a copy a copy, but would make unrelated variables that
  tie in the same rows look dependent.

- The part of the data check that reads the rows ran only where `run()` cut
  them itself. Under `shift_windows`, the default, the tasks of `estimate`,
  `sweep`, `rigorous` and `lag` calls cut and move their own rows, so the check
  never reported their scale, and spike-time or categorical rows far from unit
  scale did not warn. It now reads the rows at offset 0 on that path too.

- With `Model(custom_critic=...)` the warning about settings that have no
  effect listed `use_variational` and `beta`, while the trainer applied both:
  its loss is the KL term the critic returns minus `beta` times the MI term.
  `use_decoder=True` built decoders at the library's embedding sizes and failed
  on the critic's own, as it did with `critic_type='concat'`, which embeds
  neither side. The warning now leaves the two variational settings out. A
  decoder is now built at the size of the embeddings the critic gives: the
  separable and hybrid critics through their encoders, a custom critic through a
  `get_training_embeddings` of its own, which the library then reads wherever it
  reads a critic's embeddings. A critic that gives none, concat included,
  refuses `use_decoder` with one message. The data check also took
  a set `input_scaling` to scale the rows when a recipe that does not name it
  never received it, and stayed silent about rows far from unit scale.

- The transformer decoder (`use_decoder=True` with
  `embedding_model='transformer'`) built its layers with PyTorch's own dropout
  of 0.1, whatever `Model(dropout)` said. It now reads the setting, as the
  transformer encoder does.

- The blocked split's leak check lets a training row reach one step further
  when window shifting can move it. It decided that by comparing the rows' step
  with 1 in the rows' own unit, so rows counted in seconds, with a
  `sample_rate`, a clock or spike times, never got the margin, and a gap short
  of a shifting row's reach did not warn. Each shifter now says whether it can
  move its rows. On a grid in time it always can, since rows one sample apart
  move there by part of a sample, and `USING.md` and `PARAMETERS.md` now say so.

- `result.plot()` of a rigorous result drew its mean per $\gamma$ from every
  rung that produced a value, including rungs whose held-out curves did not
  resolve and values of $\gamma$ the fit dropped, so the line it drew was not
  the one the fit read. It now averages the rungs the fit used, by the fit's
  own rule, and still shows every rung as a point.

- The count line of a repeated warning names the warning by its first
  sentence. The InfoNCE ceiling warning and the spike processor's burst warning
  wrote "vs.", whose period ended that sentence early, so their count lines
  stopped at "vs". Both now say "against".

- The rigorous ladder's warning about chunks too small to fill one evaluation
  batch drew its line at `batch_size / (1 - train_fraction)`, which floating
  point rounded up a row further, and a few rows above the line the call's own
  held-out check draws (`trainer.held_out_rows`). It now draws that same line
  (`trainer.rows_to_fill_a_batch`): at the defaults a chunk of 1,271 rows holds
  out one full batch.

- Text that still named what this release removed or changed: an info line of
  `SubsetView` named `shift_time`, the examples in `run()`'s docstring cut
  training at 50 epochs, `USING.md` said that a call with few held-out rows
  warns, and the paper said the epoch is read at the curve's peak. `PARAMETERS.md`
  now says that the named schedulers are sized on `n_epochs`, the cap, which a
  run that stops by `patience` does not reach, and that
  `pytorch_predefined=None` reads `'resnet18'`.

- Y and W read with X's processor and parameters when they name none, as
  `Processing` says, but the rule was written out in seven places and held in
  only some of them. Under `shift_windows`, the default, every task gave a Y
  without parameters of its own an empty dict, so it lost X's `sample_rate` and
  any spike or categorical setting: a recording at 1,000 Hz given only
  `x_params` trained on a handful of rows. The lag scan read Y's units the same
  way, and a processor grid gave a W with a processor of its own the grid's
  values without X's other parameters. One function,
  `defaults.stream_processing`, now states the rule. `run()` applies it to Y and
  W once for the whole call, and every other place that resolves a stream's
  processor (`create_dataset`, the named quantities, the row plan, a task's grid
  values, the lag scan) calls it.

- Whether a critic gives an embedding of each side was decided by comparing
  `critic_type` with `'concat'` in ten places, which reacted four ways. Under
  the concat critic, Y's own encoder settings and `shared_encoder` were
  refused while X's were ignored with a warning. Its returned embeddings were
  its flattened inputs, its results carried participation ratios of those
  inputs, and rotated embeddings warned only once training had ended. Each
  critic now declares it (`embeds_each_side`), a custom critic is asked
  whether it has a `get_training_embeddings` of its own, and every check asks
  `models.critics.embeds_each_side`. A setting the concat critic does not read
  is named in the one warning about settings that have no effect, before any
  work. A request that reads the embeddings (`use_decoder`,
  `return_embeddings`, `track_embeddings`, `track_spectral_history`) is refused
  before the network trains, and the concat critic's results carry no
  participation ratios. The trainer tested for `embedding_net_x` and so skipped
  the rotation of a custom critic's tracked embeddings. It now asks the same
  question.

- A grid over a setting that nothing in the call reads met three reactions:
  `mode='sweep'` refused a grid over `embedding_dim` under the concat critic,
  `mode='rigorous'` dropped that grid from its ladder without a word, and
  other such grids ran identical configurations under different labels. One
  function now says which settings nothing reads (`run._unread_settings`). The
  settings warning asks it about the settings the caller set, and the grid
  check asks it about each key of the grid in every configuration of the grid.
  A grid over a setting that no configuration reads is refused before any
  work, in every mode. `mode='estimate'` and `mode='precision'`, which train
  one network, refuse a grid instead of running once with a warning. A grid
  over a key the mode sets itself (`lag` in `mode='lag'`, `embedding_dim` and
  `run_id` in `mode='dimensionality'`) is refused with one message, where
  `mode='lag'` used to warn and drop it.

- The rigorous ladder applied a grid point to its tasks' settings by a merge of
  its own, where every other mode calls `merge_grid_values`, which also puts a
  processor setting where the processors read it. It now calls the same
  function.

- A stream given as rows built already met four rules. A 3-D W beside windowed
  X and Y joined their rows one for one. A 3-D Y inherited X's processor, was
  windowed as if it were a raw series, and failed in training with a message
  that named neither Y nor its shape. Rows built already of different counts
  were cut to the shorter with a warning by `run()` and `create_dataset`, and
  refused by the row plan and the data check. A stream given as rows built
  already now inherits no processor (`defaults.stream_processing`), whichever
  stream it is. It cannot share a call with a windowed stream, since it has no
  time axis to align windows against (`data.plan.refuse_mixed_streams`, called
  by `run()`, `create_dataset` and the row plan). Rows built already whose
  counts differ are refused everywhere with one message
  (`data.plan.rows_line_up`). `create_dataset` builds the rows of every stream
  on one grid when some of them need building. Transfer entropy refuses rows
  built already on every route, as it did without `processing=`.

- A grid over a processor setting (`window_size`, `step_size`, `bin_size`, ...)
  ran two ways. `mode='sweep'` and `mode='lag'` windowed inside each task, and
  a sweep's call then never ran the data check, so it never reported its rows
  or warned that they were few. Every other mode ran one call per setting,
  each with the whole check. Every mode now runs a processor grid one call per
  setting (`run._run_processor_grid`), and each call checks its own rows. A
  sweep without a grid is refused with the other grid checks, before any work.

- Transfer entropy never ran the part of the data check that reads the rows,
  on any route: `run(mode='transfer')` on series or with `processing=`, and
  `nmi.transfer_entropy`. A call on too few rows said nothing about it. The
  check now counts the histories every term trains on and reads the scale of
  the series they are cut from.

- What a mode accepts was spread over tables of mode names in `run.py`
  (`_MODES`, `_MODE_CONFIG_CLASSES`, `_PERMUTABLE_MODES`, `_BRANCHED_MODES`,
  `_ROWS_DIFFER`), the dispatch in `produce()`, the defaults
  `mode='dimensionality'` set inside its own module, and 124 comparisons of
  `mode` with a mode's name. Each mode is now declared once, in `MODES`
  (`neural_mi/analysis/modes.py`): its producer, its config class, the axis it
  adds, its row of USING.md's table of what each mode accepts, each request it
  refuses with the reason, the streams it reads and the settings it sets
  itself. It also holds the mode's settings with their types and defaults,
  which `defaults.MODE_KWARGS_SCHEMA` held, and names the function that
  prepares the mode's own settings for its producer, the checks of its settings,
  the analysis its terms run, and its figure, summary lines and overlay in
  `compare()`. `run()`, the checks, the producers and the results read the
  declaration, and no comparison with a mode's name remains. The fit settings of
  a rigorous ladder, which the schema wrote out four times and
  `_scalar_rigorous_kwargs` repeated in part, are written once. A
  request a mode cannot serve is refused before any work in every mode, where a
  permutation null under `mode='dimensionality'`, or under `mode='pairwise'`
  without `y_data`, used to warn once the call had run. The defaults of
  `mode='dimensionality'` (the hybrid critic, layer normalisation for it, 500
  epochs, a patience of 50, a shared encoder without Y and whitening by standard
  deviation) are applied where every other setting is resolved. An unknown mode
  is refused before anything else. `tests/test_mode_registry.py` checks
  USING.md's table and `run()`'s signature against the declarations.

- `norm_layer='auto'` was resolved by one line in each of two builders, and the
  small-sample warning read it a third way that named `mode='dimensionality'`.
  `defaults.norm_layer_of` now resolves it for all three, and the warning no
  longer suggests layer normalisation where the mode already applies it.

- A continuous or categorical stream reported its extent as ending at its last
  sample, where that sample's period begins. `create_dataset` and the row
  plan's grid route lay their windows on that extent, so they never cut a
  window of one sample on the last sample: `processing=` gave transfer entropy
  one history fewer than the raw series. They also kept windows that ran past
  the last sample when `min_coverage_fraction` allowed it, and filled the
  missing part from the last values, while the row plan's unfold route cut only
  windows inside the samples. The same samples gave different rows depending on
  the route. A stream sampled on a regular clock now covers its last sample's
  period, and its windows lie within its samples on every route
  (`temporal._SampledStream`). `min_coverage_fraction` judges gaps inside the
  recording.

- `Results.compare()` of results over a swept key (sweep, lag, or any mode over
  a one-key grid) failed every time: `plot_sweep_curve` labelled its curve
  'Mean MI' and passed the caller's label to matplotlib beside it. A curve now
  carries the label it is given, and its band takes its colour.

- Seeds followed four rules. A task of a sweep or of a ladder was seeded by its
  place in the grid. A configuration then read another number when the grid
  around it changed. A processor grid runs one call per setting, and its
  settings shared seeds that the other configurations of a sweep did not. A
  difference and a pairwise call counted their repeats from the first again in
  every configuration. A difference with `rigorous=True` seeded every rung of a
  repeat alike. Lag seeded each lag apart without `run_id` and all lags alike
  with it. The shifts of the windows came from the call's seed. Every repeat
  then saw the same shifts, and the spread across repeats left out their part
  of the training noise. KSG broke the ties of every repeat alike, from the
  call's seed. Draws made outside a task took the next numbers of the call's
  stream: the ladder's order of rows, a dimensionality call's channel splits
  and held-out rows, the noise of `mode='precision'`. Every seed now comes from
  the call's seed, the repeat (`run_id`) and the role of a network or a draw in
  its estimate (`neural_mi/seeds.py`). A configuration reads the same number
  alone or in a grid, in any order, and whether a setting is passed in the call
  or as a grid value. Every configuration runs a repeat from the same seeds.
  Each repeat draws its own. The terms of a difference share theirs and the
  rungs of a ladder draw apart. Every number a seeded call reports changes
  once. `tests/test_seeds.py` checks the rule.

- `run()` said a seeded call reads bit-identical results at any `n_workers`.
  Every task draws the same seeds wherever it runs. On some platforms a worker
  process still rounds the last digits of its arithmetic differently from the
  calling process, and CI on Linux found a `mode='dimensionality'` fit that
  did. `run()`'s `seed` now says results agree to within float rounding, and
  `tests/test_reproducibility.py` compares serial and parallel results to
  within it.

First public release. NeuralMI estimates mutual information from neural
recordings through a single `nmi.run()` entry point.

### The API

One function, `nmi.run()`, takes typed config objects (`Model`, `Training`,
`Split`, `Processing`, and one per mode) and returns a `Results` object carrying
the estimate, its metadata, and `plot()`.

Ten analysis modes cover one number (`estimate`), a parallelised hyperparameter
grid (`sweep`), finite-sample bias correction by extrapolation (`rigorous`),
temporal offsets (`lag`), spike-timing precision (`precision`), conditional MI
(`conditional`), transfer entropy (`transfer`), interaction information
(`interaction`), all-to-all matrices (`pairwise`), and the smallest embedding
dimension that carries the shared information (`dimensionality`).

Eleven named quantities (`active_information_storage`, `predictive_information`,
`cross_predictive_information`, `instantaneous_mi`, `block_mi`, `mi_rate`,
`instantaneous_exchange`, `directed_information_rate`, `transfer_entropy`,
`conditional_transfer_entropy` and `interaction_information`) are requested by
name and each build the offset pattern they need.

### Data

Continuous, spike and categorical processors take LFP, EEG, calcium,
kinematics, raw spike times and behavioural or stimulus labels onto one
`(n_samples, n_channels, window_size)` grid. `create_dataset` accepts a pair or
a mapping of any number of named streams and aligns them on real time, honouring
per-stream sample rates and time vectors.

Splitting is `blocked` by default and leaves a configurable gap between the
blocks. Overlapping windows are near copies of one another. A random split that
places copies on both sides inflates the estimate. `random` is there for
independent samples.

### Estimators and models

The estimator is InfoNCE or SMILE, selectable per run. The library builds ten
embedding architectures (`mlp`, `cnn`, `cnn2d`, `gru`, `lstm`, `tcn`,
`transformer`, `lru`, `deepsets` and `pretrained_backbone`) and
three critics (`separable`, `concat` and `hybrid`). Custom critics and embedding
classes are supported. The two sides of a critic can carry different encoders
through the `_y` settings.

### Reading a number honestly

Because the estimators are variational lower bounds, the library reports what
bounds its own answer. Every estimate carries the ceiling of the partition it
was evaluated on. Difference quantities carry an `amplification_factor` saying
how much component error the answer inherits. `mode='rigorous'` reports
`is_reliable` and `mi_error` alongside the corrected estimate. Optional
permutation testing gives a null distribution where the mode supports one. A
quantity that cannot be negative is never reported below zero and keeps its
measured value beside the reported one. Averages over repeats and rigorous fits
leave out the repeats and chunks that produced nothing. A setting that would
have no effect is named in a warning. The call refuses settings it cannot
honour: an estimator parameter the estimator does not take, or custom split
indices on a mode that builds its own rows.

Every message the library can emit is documented by its text in
`reference/MESSAGES.md`.

### Documentation

Five tutorial notebooks meant to be read in order, a generated API reference,
and seven reference documents covering usage, every parameter, theory,
messages, the anatomy of an estimator, the internals, and the test suite.

---

## [2.1.0] - 2026-03-13

### Added

- **Optimizer flexibility**: `optimizer` parameter accepts a string name
  (`'adam'`, `'adamw'`, `'sgd'`, `'rmsprop'`, `'adagrad'`) or any
  `torch.optim.Optimizer` subclass; `optimizer_params` forwards extra
  constructor kwargs (e.g. `weight_decay`).
- **Learning-rate schedulers**: new `scheduler` / `scheduler_params` parameters
  in `run()` and `base_params`. Supported names: `'cosine'` (CosineAnnealingLR),
  `'cosine_warmup'` (linear warm-up + cosine), `'step'` (StepLR),
  `'plateau'` (ReduceLROnPlateau, monitors test MI). Custom
  `torch.optim.lr_scheduler` subclasses also accepted. Scheduler steps at the
  end of each training epoch; `ReduceLROnPlateau` receives the current test MI.
- **MLP regularisation**: `dropout` (float, default 0.0) and `norm_layer`
  (`None`/`'layer'`/`'batch'`, default `None`) parameters for MLP
  embedding networks, applied in the order Linear → Norm → Activation → Dropout.
- **Per-epoch train MI tracking**: `eval_train` parameter (`False` / `True` /
  fraction / sample count) records train-set MI at every epoch, populating
  `result.details['train_mi_history']`. The training curve plot overlays the
  dashed orange train curve automatically when this key is present.
- **Raw train MI**: `result.details['raw_train_mi']` is always populated with
  the true computed train-set MI regardless of whether the model generalised
  (when the model fails, `train_mi` is set to 0 while `raw_train_mi` preserves
  the actual value for diagnostic purposes).
- **Small-sample warnings**: after dataset creation, `run()` emits a `UserWarning`
  when the processed dataset has fewer than 200 windows (strong) or fewer than
  500 windows (mild) with specific regularisation suggestions.
- **Tutorial 09**: new end-to-end pipeline tutorial covering sanity check,
  window sweep, architecture sweep, training diagnostics, rigorous estimation,
  lag analysis, conditional MI, and summary reporting on synthetic hippocampal
  data.

### Fixed

- **Sweep MPS/CUDA bug**: `ParameterSweep._prepare_tasks` incorrectly called
  `.is_mps` on numpy arrays when `torch.backends.mps.is_available()` was True,
  causing `AttributeError` during parallel sweeps. Fixed operator precedence
  and added `isinstance(tensor)` guard.
- **`is_proc_sweep` auto-detection**: `ParameterSweep.run()` and
  `_prepare_tasks()` now infer `is_proc_sweep` automatically from data type
  (3-D `torch.Tensor` → pre-processed; everything else → raw). The parameter
  still accepts an explicit `bool` for backward compatibility.
- **Unit conversion in `estimate` mode**: `train_mi`, `raw_train_mi`,
  `test_mi_history`, and `train_mi_history` were returned in nats even when
  `output_units='bits'`. All four keys are now correctly converted.
- **All-MI-non-positive threshold**: changed from `< 0` to `<= 0` so that
  exactly-zero MI values correctly trigger the model-failure warning.

### Changed

- Tutorial 08 updated with new sections on optimizer choice, MLP regularisation,
  training diagnostics (`eval_train`), and LR schedulers.
- `NEURALMI_REFERENCE.md` updated with new parameters in the `run()` reference
  block and Base Parameters table (Optimizer/Scheduler section; dropout,
  norm_layer, eval_train).

## [2.0.0] - 2026-03-10

### Added

- Unified `run()` entry point supporting nine analysis modes: `estimate`, `sweep`,
  `rigorous`, `lag`, `dimensionality`, `precision`, `conditional`, `transfer`,
  `pairwise`.
- `rigorous` mode: automated finite-sampling bias correction via subsampling and
  linear extrapolation to the infinite-data limit, with confidence intervals.
- `dimensionality` mode: latent dimensionality estimation using a Hybrid Critic and
  cross-covariance SVD (Participation Ratio).
- `precision` mode: spike-timing precision analysis via "Train Once, Evaluate Many"
  with deterministic rounding and additive noise corruption methods.
- `transfer` mode: transfer entropy estimation using the chain-rule decomposition.
- `conditional` mode: conditional mutual information I(X;Y|Z).
- `pairwise` mode: channel-to-channel MI matrix (self-pairwise and cross-pairwise).
- Data processors: `ContinuousProcessor`, `SpikeProcessor`, `CategoricalProcessor`
  for LFP/EEG, spike-train, and categorical state data respectively.
- Embedding models: MLP, CNN1D, GRU, LSTM, TCN, Transformer.
- Critic architectures: `SeparableCritic`, `ConcatCritic`, `HybridCritic`.
- MI estimators: InfoNCE, SMILE.
- Blocked and random train/test splitting strategies for temporal and IID data.
- Built-in synthetic data generators (`generate_correlated_gaussians`,
  `generate_nonlinear_from_latent`, `generate_temporally_convolved_data`,
  `generate_correlated_spike_trains`, `generate_xor_data`,
  `generate_correlated_categorical_series`, `generate_event_related_data`).
- Permutation test support for null-distribution estimation.
- `extract_embeddings` utility for extracting learned latent representations.
- `spectral_mode` parameter for controlling spectral metric computation.
- Comprehensive tutorial series (Tutorials 01–08) covering basic estimation,
  neural data formats, temporal analysis, sweeps, rigorous estimation,
  population-level questions, and model/estimator selection.
  Tutorial 09 (full end-to-end pipeline) added in v2.1.0.
- `NEURALMI_REFERENCE.md`: complete library reference document.
- `THEORY.md`: theoretical background for all core methods.
- `CONCEPTS.md`: code-based walkthrough of MI estimator internals.
- `DEVELOPERS_GUIDE.md`: contributor guide to the codebase architecture.
