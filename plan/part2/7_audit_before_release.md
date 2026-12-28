# Part 2: the audit before the release

**State on 28 Dec 2026. The audit is complete. The steps F-66 to F-70, F-72, F-74, F-76 to F-126 of the part "The fixes" fix the entries that they name. Three parts follow the fixes. "The cleaning step of 28 Dec 2026" describes the small test suite. "The final test of 28 Dec 2026" describes the test of ten agents after it and has the steps F-127 to F-139. "The second look at the test suite of 28 Dec 2026" describes the tests that went after it. The step F-64 of `6_audit_fixes.md`, on time stamps that drift, was the last open step of an earlier round. It is done as well. The steps F-71, F-73 and F-75 repair a test. A review of the first steps added the entries R126 to R131. The step F-72 added the entries R132 to R137. The step F-74 added the entry R138. The step F-75 added the entry R139. The step F-76 added the entries R140 to R147. The step F-77 added the entries R148 to R153. The step F-78 added the entries R154 and R155. The step F-79 added the entries R156 and R157. The step F-80 added the entries R158 to R161. The step F-81 added the entries R162 to R168. The step F-82 added the entries R169 to R171. The step F-83 added the entries R172 to R179. The step F-86 added the entries R184 and R185. The step F-87 added the entries R180 to R183. The step F-89 added the entries R186 to R190. The step F-84 added the entries R191 and R192. The step F-85 added the entries R193 to R196. The step F-88 added the entries R197 to R205. The step F-92 added the entries R206 to R208. The step F-93 added the entries R209 to R211. The step F-91 added the entries R212 to R222. The step F-95 added the entries R223 to R228. The step F-96 added the entry R229. The step F-97 added the entries R230 to R234. The step F-98 added the entries R235 to R244. The step F-99 added the entries R245 to R250. The step F-100 added the entry R251. The step F-101 added the entry R252. The step F-102 added the entries R253 and R254. The step F-104 added the entry R255. The step F-105 added the entries R256 to R263. The step F-107 added the entries R264 to R268. The step F-108 added the entries R269 to R271. The step F-109 added the entries R272 to R274. The step F-110 added the entries R275 and R276. The step F-111 added the entries R277 and R278. The step F-112 added the entry R279. The step F-114 added the entry R280. The step F-120 added the entry R281. The step F-124 added the entry R282. The step F-125 added the entries R283 and R284. The steps F-127 to F-139 added the entries R285 to R328. The entries that are still open wait for a step that a rule settles, for the owner (the part "The points that wait for the owner") or for the release (R122, R123 and the stored outputs of the notebooks, N1 to N4). The entries R196 and R203 are limits that stay.** This file is the record of an audit of the whole library that the owner asked for on 25 Dec 2026. The audit asks four questions. Is each concept defined in one place? Does the library treat the data and the settings in one way everywhere, and does it name them in one way? Does the library hold a residue of its development? Is the library ready to be published? The audit reads the branch `streamlined` at commit `dbef803`. The audit itself changed no file of the library. The fixes came after it, on the answer of the owner of 25 Dec 2026.

The audit applies the written rules, as `CLAUDE.md` asks ("An audit or a review applies the written rules"). A finding quotes the rule that it rests on. The scripts and the outputs of the audit are in the scratch folder `/private/tmp/claude-505/s/376931306150/scratchpad/audit/`. That folder does not survive a restart of the machine, so this file holds every result. The scripts with the calls of the audit are copied to `established/audit_before_release_probes/`.

## What the audit ran

| Check | Result at `dbef803` |
|---|---|
| The whole test suite, `python -m pytest -q` in `.venv` (Python 3.13.18, torch 2.15.0, numpy 2.5.3) | 3790 passed, 2 skipped, in 227 s |
| `established/rules_as_checks.py` | 1318 checks of 8 kinds on 638 calls, none fails |
| `established/wider_record_of_calls.py rows` | 108 pairs of calls. No row at an equal start holds other samples |
| The two records of calls on each of the 14 commits after `12369ec` that change the package | One commit changes a call. It is `974b66c`, the step F-56. It changes 6 of the 638 calls and 59 of the 142 calls. No check fails on any of the commits |
| The 65 changed calls on `12369ec` with the offset of the windows off | All 65 return what `dbef803` returns by default. With the offset off, no call of the two records differs between the two commits |
| The whole suite on a copy of the tracked files without `plan/`, `paper.md`, `paper.bib`, `IDEAS.md` and `CLAUDE.md`, as `main` would hold them | 3788 passed, 4 skipped, none failed, in 191 s. Two tests skip there because the copy is no checkout of git (`tests/test_docs_drift.py:399`) |
| The documentation site, built from that copy with `sphinx-build -W --keep-going -b html` (sphinx 7.4.7) | The build succeeds without a warning |
| A census of the package with `ast` (71 modules, 27,598 lines, 1122 functions and methods, 121 classes) | The findings below |
| `ruff` 0.14.2 on `neural_mi` and on `tests`, read only | The findings below |
| The wheel and the source distribution, built in a scratch copy with setuptools 84.2.1 | Both build. They hold no file of the development. The source distribution holds `CHANGELOG.md`, `CITATION.cff`, `LICENSE` and `README.md`. The wheel holds `py.typed` |
| `python -W error -c "import neural_mi"` | The import raises no warning and takes 2.4 s. Each of the 43 names of `nmi.__all__` exists |
| A search of the package, the tests, the pages and the top files for marks of unfinished work, for identifiers of the plan and for the 90 earlier names of `tests/test_earlier_names.py` | No hit in the package. Two test docstrings name the earlier form (finding 9) |
| `established/rows_of_every_path.py`, the rows of each path on data whose right rows are known | 121 lines. No line holds a window that is not right, and all 16 cases of its Part 6 follow their rule. 12 lines of its Parts 3 and 4 print one window fewer than the docstring of the script records (400 and 399, 600 and 599, 3000 and 2999, 342 and 341). The docstring was written on 13 and 14 Dec 2026 |
| The five tutorials and the notebook of the figures, run again on scratch copies (`nb_out/` of the scratch folder) | Each of the six ends without an error, in 36 s, 787 s, 343 s, 402 s, 436 s and 15 s. Every estimate that a cell prints is the stored one. The stored outputs differ in the counts of the windows of tutorial 04 and in the wording of three warnings (findings N1 to N3). The notebook of the figures read its stored sweep and did not compute it again |
| `established/networks_against_exact_values.py`, the estimators that train a network against exact values of Gaussian data | The script runs to its end in 271 s. Each of its 26 lines gives the exact value, the estimate and the ratio that its docstring records for 10 Dec 2026 on `f2a49a2`. The ratios lie between 0.93 and 1.07. The three calls with `rigorous=True, n_workers=4` raise one warning more than recorded (R109) |
| Five datasets of the stored sweep of the README, computed again with `docs/figures/sample_sweep_draw.py` | Three give the stored numbers of NeuralMI and of KSG to six digits in a process with six CPU threads. The two others give them in a process with one thread, as a worker of the notebook has. With six threads the dataset of 2000 samples gives 3.868830 bits where the file stores 3.868829. The dataset of 4000 samples gives 4.084344 bits where the file stores 4.093237 (R108). The five numbers of KSG are the stored ones in every run |

## The findings of the audit's own scan

Each finding below was read in the file or measured with a call. The number of a finding is only its place in this list.

### A record of the plan that is wrong

1. *The record of F-56 says that no call changed.* The paragraph "As executed" of F-56 in `6_audit_fixes.md` says: "The records of `established/rules_as_checks.py` and of `established/wider_record_of_calls.py` are the same before and after the step in all 638 and all 142 calls." The audit recorded the calls on the commit before the step and on the commit of the step. 6 of the 638 calls and 59 of the 142 calls return something else. The code does what the step says. Every changed call returns the rows that it returned before with the offset off, as the field **Numbers** of the step says. A changed call builds one or two windows more. Its estimate changes in the third or fourth digit (0.54576 to 0.54502 bits in `mi at a lag | exact | continuous at half the rate | lag 0.02`). The sentence of the record is the fault.
2. *The 18 commits after `12369ec` have no review.* The last review of `6_audit_fixes.md` is "The last message of the implementing session, checked on 15 Dec 2026". It wrote the steps F-54 to F-65. The implementing session ran these steps and F-49 afterwards, in 14 commits that change the package. No part of `6_audit_fixes.md` checks them. The log of `HANDOVER.md` ends with the batch `time` of 14 Dec 2026. The rows of this file's table "What the audit ran" on the two records of calls are the first check of these commits.

### Code that no call reaches

The rule is the owner's decision of 10 Dec 2026 in `6_audit_fixes.md` ("F-23, item 6"): "The library has no dead code and no residue."

3. `whole_at_most` (`neural_mi/data/grid.py:77`) is named nowhere else in the package, in the tests or in the pages.
4. `SHUFFLE_METHODS` (`neural_mi/defaults.py:418`) is named nowhere else. The schema entry of `shuffle_method` at `defaults.py:409` writes the choices again. The entry of `chunk_method` reads its constant `CHUNK_METHODS`.
5. `run_dimensionality_analysis` (`neural_mi/analysis/dimensionality.py:458`) is called by no code of the package. Twelve places of the tests call it. A call of `nmi.dimensionality` goes through `dimensionality_steps` (line 853).
6. The import of `rung` at `neural_mi/analysis/estimate.py:30` is unused. The loop variable of line 386 has the same name. The import of `matplotlib.patches` at `neural_mi/visualize/plot.py:11` is unused.
7. Five functions take an argument that their body does not read: `settings` of `say_offsets` (`analysis/report.py:180`), `where` of `resolve_stream` (`data/plan.py:134`, although its docstring says that "``where`` names the settings in the message"), `time` of `_warn_spike_stream` (`data/processors/__init__.py:98`), `analysis` of `_preparation_grid` (`engine.py:66`) and `epoch` of `warn_about_curve` (`training/epochs.py:177`).
19. The attribute `slipped_windows` of the continuous processor is set at three places (`neural_mi/data/processors/continuous.py:195`, `256` and `364`) and read nowhere. The row plan counts the array `slipped` itself (`data/plan.py:1313`). A pass over every method and every attribute of the package found no other one that nothing reads.
20. The tests have 14 unused imports, 2 unused variables and 1 import that is written twice (`ruff --select F` on `tests/`).
8. `neural_mi/visualize/figures.py` annotates nine arguments with the string `'Results'` (lines 79 to 307) and never imports the name. The package ships `py.typed`, so a type checker reports the name as undefined.

### A number that is written beside its constant

The rule is principle 1 of `README.md`: "Each concept is defined in one place, and every other place reads it from there."

10. `neural_mi/data/grid.py:243` defines `EARLIER_UP_TO = 0.55`. The lines 280 and 352 of the same file write `0.55` again. The lines 281 and 353 write `0.45`, its complement.
11. `neural_mi/data/grid.py:184` defines `PAUSE_TOLERANCE = 1e-6` as "The tolerance of every comparison of two times, as a share of a period or of a window". Four comparisons of two times write `1e-6` themselves: `data/grid.py:306` and `437`, `data/plan.py:1240` and `data/offsets.py:200`.
12. The message of `check_rate` (`neural_mi/data/plan.py:237`) says "They may differ by 1 % at most" beside the constant `RATE_TOLERANCE = 0.01` that the check reads.

### An argument that is accepted and not read

The rule is principle 3: "A setting that is accepted is read. A setting that the chosen path does not read produces a warning that names it."

13. `nmi.visualize.plot_rigorous_fit(trainings, fit, show=False, no_such_keyword=3, linewidth=9)` runs without a warning. The function takes `**kwargs` and reads none of them. `plot_sweep_curve(dataframe, param_col='embedding_dim', show=False, no_such_keyword=3)` stops in matplotlib with "Line2D.set() got an unexpected keyword argument". `_overlay_training` of `visualize/figures.py` does not read its `kwargs` either.

### Public names that differ for one thing

The rule is decision 4 of `CLAUDE.md`: "A setting has one name everywhere." No sentence of the plan names the four cases below. The owner decided the names of the settings one by one, so these wait for the owner.

14. `nmi.models.VariationalWrapper(base_encoder, embedding_dim, bias=True)` takes `bias`. The setting is `use_bias`, and `tests/test_earlier_names.py` lists `bias` as its earlier name.
15. The critic classes take the networks of the two sides as `embedding_net_x` and `embedding_net_y` (`SeparableCritic`, `HybridCritic`) and as `embedding_net` (`ConcatCritic`). Everywhere else the library says encoder (`encoder`, `encoder_y`, `custom_encoder`, `freeze_encoder`, `BaseEncoder`).
16. `plot_embeddings(z, color, method='auto', dim=2)` and `animate_training(result, n_components=2, reduction='pca')` name the projection and the number of its dimensions in two ways.
17. The width of a signal is `dim` in `mi_to_rho`, `generate_correlated_gaussians` and `generate_lagged_pair`. It is `observed_dim` in `generate_nonlinear_from_latent` and `n_channels` in four other generators.

### Residue of the earlier form

9. The tests keep the word "mode" for an analysis. The owner's decision on F-07 is "One thing has one word". The word is "analysis". The package has no such line left. In the tests the word stands in docstrings, comments and names of about 40 files, as in "Tests for the pairwise MI matrix analysis mode" (`tests/test_pairwise.py:2`) and `MODE_CONFIGS` (`tests/test_one_reaction.py:65`). `tests/test_contract.py:6-8` says "The analyses are the modes of run()" and points to "archive/specs/results_contract.md", a file that the repository does not hold. `reference/TESTING.md:116` says "every split mode".
18. Eight docstrings or comments of the tests tell what the library did before, as in "It used to skip a processor grid in a sweep" (`tests/test_data_check_routes.py:5`) and "which a blocked split used to round down to 29" (`tests/test_held_out.py:43`). No written rule names the tests here. Decision 5 of `CLAUDE.md` speaks of messages and warnings.

## The findings of the readers

Seven readers on a small model (sonnet) read the package by area and the pages, two at a time. A reader had one job, read only and reported once. The run took 45 minutes and 1.9 million tokens. The readers reported 266 findings: 34 on the data layer, 38 on the public functions and the settings, 45 on the results and the figures, 40 on the analyses, 41 on the models and the estimators, 45 on the training and the generators and 23 on the pages.

The audit ran its own call for each finding below or read the cited lines. A finding that the audit has not checked is not in this list. About 40 of the 266 are not checked. Most of them are small points on a docstring or on a text that is written twice. One finding is no fault: a reader reported that a call seeds the generators of Python, NumPy and PyTorch, and `PARAMETERS.md:38` says so. Several findings of the readers stand in one entry below where they are of one kind.

The reports of the readers are in the journal of the run, `~/.claude/projects/<the folder of this project>/4abe4c15-9e57-43b0-aebb-8f6691e98c5f/subagents/workflows/wf_86008ca5-282/journal.jsonl`. The scripts with the calls of the audit are in `plan/part2/established/audit_before_release_probes/`. They are the scripts as the audit ran them. Their output is in the entries below.

### The data layer: faults that change a result or stop a call

R1. *Spike times that are not sorted lose spikes in a cut of the plan.* The spike processor sorts its own copy of the trains (`data/processors/spikes.py:89-93`, "A train that is not sorted is sorted, and the log says so"). `RowPlan.cut` searches the trains of the caller as if they were sorted (`data/plan.py:1144-1146`). The rigorous correction and the cap of the rows cut the plan. On 3 neurons with 500 spikes each, the rows 20 to 59 of the whole plan hold 580 spikes for both orders. The cut of these rows holds 580 spikes for the sorted trains and 206 for the same trains in a random order. `nmi.mi(nmi.Spikes(x), nmi.Spikes(x), window_size=1.0, estimator=nmi.Estimator('ksg'), rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]))` gives 1.1096 bits for the sorted trains and 1.1424 bits for the unsorted ones. Without the correction both give 0.9644 bits. The rule is rule 6 of the audit rules: the other path sorts.
R2. *A continuous signal as a torch tensor of 64 bits stops the training.* A plan that cuts by sample number keeps the type of a tensor (`data/shifters.py:251`). The grid in time and a numpy array give rows of 32 bits. `nmi.mi(a, a.clone(), window_size=4)` on a tensor of `torch.float64` stops with "RuntimeError mat1 and mat2 must have the same dtype, but got Double and Float". The same values as a numpy array run. A tensor of integers gives rows of `torch.int64`.
R3. *A continuous signal as a list of lists is read as spike trains by `pairwise`.* `nmi.mi(nmi.Continuous(x.tolist()), pairwise=True, window_size=4)` on 400 samples of 3 channels stops with "The 1 samples of the signal hold no window of 4 samples". The array gives 3 pairs. `select_channels` (`data/plan.py:103`) takes every list for spike trains.
R4. *Time stamps as a column in a list of lists stop the call with an error of Python.* `nmi.Continuous(x, timestamps=[[i] for i in range(1000)])` stops with "TypeError list indices must be integers or slices, not tuple" (`data/plan.py:327`). The same column as an array of shape (1000, 1) runs.
R5. *Spikes that lie exactly one window apart get a slot that no window fills.* `max_events_in_window` (`data/processors/spikes.py:36`) counts the spikes of a closed interval. A window is half open. One spike every second with `window_size=1.0` gives rows with 2 slots. With `max_spikes_per_window=1` the call warns that the fullest window "needs 2 slots" and that "The cap drops 0 of the 98 spikes".

### The data layer: settings, messages and pages

R6. *Two thresholds of a record are not read and no warning says so.* `nmi.Continuous(x, gap_factor=3)` without time stamps warns "given but not used: gap_factor". `nmi.Continuous(x, warn_period_deviation_above=0.01)` without time stamps says nothing, and neither does `nmi.Categorical(labels, warn_encoding_width_above=1)` with the default encoding. The rule is principle 3.
R7. *`create_dataset(x, x, step_size=2)` on plain arrays is refused with a message about `window_size`*, a setting that the call did not give (`data/create.py:192`). Principle 5 asks that a message says what the call received.
R8. *Two pages differ on `duration`.* `reference/PARAMETERS.md:78` says "The windows read no spike after it". `reference/MESSAGES.md:384` says "A window that starts before the end can reach beyond it". The library does the second: with `nmi.Spikes([0.5, 4.5, 10.5, 11.5], duration=10)`, a window of 3 s and a step of 1 s, the last window starts at 8.5 s and holds the spike at 10.5 s.
R9. *`corrupt` leaves a continuous value of exactly 0 as it is.* Its docstring names "a gap the continuous processor padded with zeros" (`data/corruption.py:23`). The continuous processor pads no gap with zeros. `corrupt(torch.tensor([0., 1., 2., 0., 3.]), 1.0, 'noise')` returns 0.0 at both zeros. A change of this rule changes the numbers of `coding_precision` on continuous data, so it waits for the owner.

### The public functions and the settings: faults that change a result or stop a call

The calls are in `verify/front_probes.py` of the scratch folder.

R10. *A torch tensor of integers loses its transform.* `transforms._like` (`neural_mi/transforms.py:328`) gives the transformed values the type of the input, so the values of an integer tensor are cut to whole numbers. Counts of shape (3000, 2) with the Gaussian estimator give 1.6874 bits as a numpy array, with and without `Preprocessing(channel_transform='std')`. The same counts as a tensor of `torch.int64` give 1.6874 bits without the transform and 0.9869 bits with it. No message says so.
R11. *The third signal skips the checks of the first two.* `DataValidator.validate` (`neural_mi/validation.py:107-111`) checks X and Y. A 1-D array as `x` stops with a message that explains `data[:, None]`. The same array as `given` stops with "IndexError tuple index out of range". A negative spike time in `x` stops the call. The same train as `given` runs.
R12. *A negative spike time stops the call without a reason.* `nmi.mi` on spike times from -5 s to 45 s stops with "x[0] contains negative spike times." (`validation.py:184`). `nmi.data.create_dataset` builds 48 windows from the same trains. The windows hold the same rows as the trains moved by +5 s. Principle 2 lets the library refuse "only when it cannot give it a meaningful answer, and the message gives the reason".
R13. *The check of a grid does not judge the keys of `nmi.Split` and reads the fixed estimator in place of the one of the grid* (`validation.py:355-368`). `reference/USING.md` says that the library refuses a grid over a setting that nothing in the call reads. `sweep_grid={'n_layers': [1, 2]}` with `Estimator('ksg')` is refused with "Every configuration would give the same result". `Split(split_method='random')` with `sweep_grid={'n_test_blocks': [3, 5]}` runs and returns 0.0347 bits twice. `sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]}` runs and returns 3.1328 bits twice. `estimator=Estimator('ksg')` with `sweep_grid={'estimator': ['infonce'], 'embedding_dim': [8, 16]}` is refused, although every configuration trains a network.
R14. *The warning about settings without effect does not read the grid* (`validation.py:834-836`). `Model(n_heads=2)` beside `sweep_grid={'encoder': ['transformer']}` warns that `n_heads` has no effect. The transformer reads it. `Model(embedding_dim=8)` beside `sweep_grid={'estimator': ['ksg']}` gives no warning. No configuration reads it.
R15. *A bool array runs as rows and is refused with a window.* `nmi.mi(x > 0, y)` returns a value. With `window_size=1` it stops with "x must contain numeric data and holds type bool". Two checks decide what is numeric (`validation.py:75-82` and `126-146`).
R16. *`nmi.set_verbosity(True)` makes the library quieter.* A bool is read as the level 1 or 0, so `True` sets the level of errors and `False` sets the level above it (`neural_mi/messages.py:160-161`).
R17. *A refusal offers a form that is refused.* `sweep_grid={'stride': [1, 2]}` stops with "Pass the values as stride=[...]". `stride=[1, 2]` stops with "must be a whole number of at least 1" (`engine.py:359`). The same text comes for `both_directions` and for `spec`.
R18. *`nmi.custom_quantity(array, spec)` stops with an error of Python*, "dictionary update sequence element #0 has length 4; 2 is required" (`quantities.py:768`).

### The public functions and the settings: settings, messages and docstrings

R19. `device='cpu'` beside `Estimator('ksg')` is not read. No warning names it (principle 3).
R20. The messages of `apply_preprocessing` name the signals `x`, `y` and `w` in a call that named them `source` and `target` (`transforms.py:398`, `407`, `424`). Every other message of the data uses `signal_name`.
R21. The docstrings of `transfer_entropy` and `conditional_transfer_entropy` say "A lag counts samples, or seconds with a ``sample_rate`` or a spike signal" (`quantities.py:530`, `586`). `transfer_entropy(..., lag=0.05)` on signals with `sample_rate=100` stops with "A function over time counts its lag in steps of its grid".
R22. Complex values pass the check (`validation.py:131`), and numpy drops the imaginary part with its own warning.

### The data layer: one home, code that no call reaches, comments and names

The calls are in `verify/data_probes2.py` of the scratch folder.

R23. *Messages that name no signal or another record.* The warning "Neuron 4 sets the width of the rows" (`data/processors/spikes.py:192`) and the warning "The first inter-sample interval (...) differs from the median" (`data/processors/continuous.py:155`) name no signal. With the same case in `x` and in `y` the call shows the text once and adds "was raised 2 times in this call and shown once". The refusal of a window that is longer than a signal names `nmi.Continuous(sample_rate=10)` for a signal that the call gave as `nmi.Categorical(..., sample_rate=10)` (`data/plan.py:1078`). A bin that is longer than the window gives two warnings. The warning of `_warn_long_bin` (`data/plan.py:291`) writes the signal as `'x'`. The warning of `_bins_note` (`data/plan.py:1024`) writes it as `` `x` ``. The warning of `data/check.py:180` reads "Channel 0 of the signal ... lie more than ... of their standard deviations" for one channel.
R24. *Code that no call reaches.* The attributes `t_start` and `t_end` of `WindowManager` (`data/grid.py:128-129`) are set in `data/shifters.py:334-335` and read by no line of the package. Three tests set them. The method `WindowManager.resolve_step` serves only them. The branch that flattens data of three dimensions (`data/processors/continuous.py:136-138`) is not reached, because a record of three dimensions is refused before it with "must be an array of shape (samples, channels)". The docstring of the class still describes the flattening. The refusal "Give one time stamp for each sample" (`continuous.py:165`, `categorical.py:154`) is not reached, because `check_record` (`data/plan.py:207-209`) refuses the same case first with another text. The two branches of `select_channels` for an array (`data/plan.py:105-108`) select the same columns.
R25. *One thing written twice.* `_fitting_step` (`data/plan.py:1105`) only calls `common_period`. `_named` (`data/offsets.py:99`) joins names as `places.listed_as` does. The two warnings of `_say_samples` (`data/plan.py:1041-1045`) differ in one word. The bounds -0.8 and 0.7 of a label that lies far from its slot are literals in `data/processors/categorical.py:226`. The text of the warning writes them again (`data/plan.py:1245`). The least whole number at or above a ratio is computed with a literal `1e-9` at `data/offsets.py:540` and at `data/plan.py:775`, beside `whole_at_least` of `data/grid.py:67`. `data/offsets.py:466` writes the private fields `_retention` and `_drop` of a plan from outside its module.
R26. *Comments and docstrings that name what does not exist.* A comment names `WindowManager.create_windows` (`data/plan.py:766`). No such method exists. A comment names `validation.refuse_values_that_are_not_finite` (`data/check.py:151`). The function is in `data/check.py`. The docstring of `relabel_categorical_data` names "the unfold route of ``use_random_window_offset``" (`data/processors/categorical.py:18`). The docstring of `corrupt` names a padding with zeros (R9).
R27. *Names.* `sinc(timestamps, values, target_times, half_window_x=SINC_HALF_WIDTH)` (`data/processors/continuous.py:35`) takes the half width of its kernel under the name of an argument of `mi_rate`. The package writes "timestamps" on 90 lines, "time stamp" on 48 lines and "time vector" on 10 lines for one thing.
R28. *The public `build_offset_arrays` checks less than the calls.* It returns arrays with the NaN of its input. A ragged list stops it with the error of numpy. `create_dataset` refuses the same array with "holds 1 value that is NaN or infinite".
R29. *Without a seed, the shift of a grid in time is drawn from the global state of numpy* (`data/shifters.py:291`). The shift from a list of offsets is drawn from the global state of torch.

### The public functions and the settings: one home, code that no call reaches, comments and names

R30. *One thing written twice.* The default of `verbose` is `False` in the schema (`defaults.py:33`) and `None` in the signature of every function (`quantities.py:109`) and in `reference/PARAMETERS.md:39`. `quantities.py:110` writes the default of `show_progress` as `True` beside `default_of('show_progress')`. `validation.py:415` writes the default encoder as `'mlp'`. The five arguments of every call are listed in `places.py:73` and again in `quantities.py:106-110`. The three keys of a window are `WINDOW_KEYS` in `places.py:68` and a literal tuple in `engine.py:488`. The warning "These settings have no effect in this call and are ignored" is written in `validation.py:839` and in `analysis/dimensionality.py:571`. The refusal "is an empty list. It needs one value at least." is written in `engine.py:325`, `engine.py:443` and `analysis/quantity.py:158`. The test of `mi_weight` and its text are written in both branches of one `if` (`validation.py:758-759`, `772-773`). Two comment blocks, one after the other, introduce `AUGMENTATION_SETTINGS` (`defaults.py:311-318`).
R31. *Code that no call reaches.* `validation.py:163` refuses empty data with "is empty", and `check_signal` refuses the same data before it with "holds no data". The class attribute `invertible` of a transform is read only for a `PCA` (`transforms.py:422`). The docstring of `Transform` presents it as a field that a transform sets.
R32. *Comments and docstrings that describe what the code does not do.* A comment says that `coding_precision()` overrides `dataset_device` (`defaults.py:286`). No line does so. The comment on `peak_fraction` says that 1.0 takes the epoch of the maximum (`defaults.py:192`). The default of `epoch_selection_method` is `'plateau_start'`. The docstring of `repeat_seed` says that it seeds "the order the ladder deals its rows into chunks" (`seeds.py:29`), and `analysis/ladder.py:587` seeds that order with `seed_generator(self.seed, repeat_id, 'chunk order')`. The docstring of `InsufficientDataError` names a series shorter than the window (`exceptions.py:20`), and only the rigorous fit raises this error (`analysis/ladder.py:164`, `654`). The docstring of `DifferenceWarning` lists three causes (`exceptions.py:50`), and `analysis/quantity.py:619-637` raises it for two more. The docstring of the helper that checks a call says "Python refuses a missing argument" (`quantities.py:215`). The helper refuses it itself (`quantities.py:245-249`). The docstring of `config.py:15` calls `BASE_PARAMS_SCHEMA` "the *only* place default values live", and `defaults.py` holds the defaults of the records, of `Rigorous` and of `Permutation` in three other tables. The docstring of `directed_information_rate` writes `mi(x, y, window_size=1)` for a function that takes `source` and `target` (`quantities.py:725`).
R33. *Names.* `mi_report_units(settings, output_units)` (`units.py:27`) and `training/trainer.py:462` call the setting `units` by the name `output_units`. The docstring says that the settings hold a key `output_units`. They hold `units`. Comments and one docstring call `reconstruction_weight` a lambda (`config.py:126`, `engine.py:1139`, `validation.py:664`, `training/trainer.py:738`). The probability of an augmentation is `prob` in `random_erase` and in the two flips and `p` in `channel_dropout` (`defaults.py:320-334`). `repr(nmi.Spikes([train]))` gives "nmi.Spikes(1 neurons)".
R34. *A refusal that says too much.* `Training(augmentation_params={'channel_dropout': {'prob': 0.5}})` stops with "has no setting `prob`. No other part of the library has it." (`training/augmentations.py:86`). Three other augmentations have a setting `prob`.

### The results and the figures: faults that show a wrong value or stop a call

The calls are in `verify/engine_probes.py` and `verify/engine_probes2.py` of the scratch folder.

R35. *A figure labels its values with a unit that they do not have.* `result.plot(units='nats')` on a result in bits labels the axis "MI (nats)" and draws the values in bits, 1.183, 0.0 and 0.046 (`results.py:569`). The docstring of `plot` names `units`. `Results.compare([a, b])` with `a` in bits and `b` in nats labels the axis "MI (bits)" and draws 0.82, the value of `b` in nats, beside 1.183 (`results.py:669`).
R36. *The heatmap of pairs hides estimates.* `nmi.mi(x, y, pairwise=[(0, 0), (1, 1)])` returns the matrix [[0.533, 0, 0], [0, 0.847, 0], [0, 0, 0]]. `plot()` writes "0.000" in six cells and no number in the two cells of the estimates. With one channel in `x` and one in `y` the figure writes no number. `visualize/figures.py:270` decides from the values whether the diagonal is hidden.
R37. *`Results.compare(results, show=False)` shows the figure.* It calls `plt.show` once for each result, because `_overlay_curves` (`visualize/figures.py:379`) does not pass `show`.
R38. *`compare` draws a result differently from `plot`.* `plot()` of a rigorous result over a lag draws one band from `estimate_error`. `compare([r, r])` draws no band, because it reads `estimate_std`, and that column is NaN with one repeat. `compare` of a result with pairs over `lag=[0, 1]` draws one line through the rows of every pair.
R39. *Keywords that the docstring of `plot` names stop the call.* `result.plot(title='T')` on a result over a lag stops with "AttributeError: Line2D.set() got an unexpected keyword argument 'title'". `plot(ax=ax, figsize=(3, 3))` stops the same way. On a rigorous result the title stays "Bias Correction via Extrapolation".
R40. *`plot()` of some grids stops with an error of numpy or of matplotlib.* The grids are `sweep_grid={'hidden_dim': [[16], [16, 16]]}` and `sweep_grid={'norm_layer': [None, 'layer']}`. A grid that is not sorted, `{'hidden_dim': [16, 4, 8]}`, gives a line through x = 16, 4, 8. The heatmap and the bars sort their values.
R41. *`plot()` of one configuration reads no unknown keyword and says nothing.* `c.plot(colour='red', linewidth=9, kind='heatmap', nonsense=1)` runs with 0 warnings. This is the fault of finding 13 in a second place.
R42. *`animate` checks less than `plot_embeddings`.* A panel name that does not exist is dropped without a message, so `panels=['mi', 'spectrm', 'spectral_metrics', 'spectrum']` draws only "Training History". `n_components=4` stops with "TypeError: Axes.scatter() got multiple values for argument 's'". `embedding_labels` with one label for each of 700 rows stops with "'c' argument has 700 elements, which is inconsistent with 'x' and 'y' with size 512". With `Model(embedding_dim=2)` no reduction is applied, and `reduction='pac'` labels the axis "PAC-1". `plot_embeddings` on two columns labels its axis "NONE-1". The fallback to a GIF without ffmpeg never runs, because `FFMpegWriter(fps=fps)` raises no error on a machine without ffmpeg (`visualize/animate.py:383-391`).
R43. *`plot_embeddings(method='tsne')` cannot set the number of iterations.* `max_iter=300` stops with "PathCollection.set() got an unexpected keyword argument 'max_iter'", and `n_iter=300` stops with "TSNE.__init__() got an unexpected keyword argument 'n_iter'" (scikit-learn of the `.venv`). The list of the keywords of t-SNE (`visualize/plot.py:589`) holds `n_iter`.
R44. *`Results.best` does not say which pair or which dimension a row is.* For 3 by 3 pairs from a network it returns 9 rows with the columns `config_id`, `test_mi_mean`, `estimate_mean` and `train_minus_held_out`. `dataframe` has `channel_x` and `channel_y`. For `dimensionality()` the rows lack `channel_split_id` and `embedding_dim`.
R45. *`summary()`.* The range of the MI matrix counts the zeros of the pairs that were not estimated: one estimated pair of 0.582 bits prints "range 0.0000 to 0.5821 bits". `summary()` of `coding_precision()` prints "Baseline MI : 0.01348" and "Threshold MI: 0.01213" without a unit. Over a grid of two configurations it prints no line on the precision.
R46. *`to_json` writes NaN.* `estimate_std` is NaN for a result with one repeat. A strict JSON reader stops at the word NaN.
R47. *The warning of few rows advises `rigorous=True` where it does not apply.* `dimensionality()` gives the sentence "rigorous=True tests whether the estimate still moves with the sample size" and takes no `rigorous`. A call with `rigorous=True` gives it too (`analysis/report.py:173`).

### The results and the figures: one home, code that no call reaches, comments and names

R48. *Code that no call reaches.* No view names the figure `'axis_curve'`, so `_draw_axis_curve` (`visualize/figures.py:137`, `387`) is not reached. `result.view['signed']` (`analysis/analyses.py:206`) is written and read by no line.
R49. *One thing written twice.* The default 0.95 of `plateau_fraction` is a literal in `results.py:88` and in `visualize/plot.py:351`, beside its entry in `analysis/analyses.py:117`. Three texts are written twice: `analysis/assemble.py:227` and `235`, `analysis/report.py:196` and `202`, `analysis/report.py:116` and `data/check.py:233`.
R50. *Comments and docstrings that describe what the code does not do.* A comment says that the rows of the heatmap ascend from bottom to top (`visualize/plot.py:212-214`), and `_heatmap` puts the first row at the top (`plot.py:37`). The docstring of `plot_embeddings` calls PCA "always available" (`plot.py:518`), and scikit-learn is in the extra `viz`. The two refusals without scikit-learn give two instructions, `pip install "neural_mi[viz]"` (`plot.py:579`) and `pip install scikit-learn` (`animate.py:472`). The docstring of `warn_small_sample` gives the unit as 'samples' or 'windows' (`analysis/report.py:136`). The one caller passes 'windows' or 'rows'. The docstring of `analysis/assemble.py` says that the module enumerates the configurations of a grid, and `analysis/grid.py` does that.
R51. *Names.* The legends of the figures call a repeat "run" (`visualize/figures.py:100`, `158`, `164`).

### The analyses: faults that change a result, hide lost rows or stop a call

The calls are in `verify/ladder_probe.py` and `verify/estimation_probes.py` of the scratch folder.

R52. *The residual check of the rigorous fit never computes the residual that the page names.* `_compute_fit_diagnostics` (`analysis/ladder.py:366-371`) calls `fit_linear.get_influence()` inside `try` and falls back to another formula on any error. The result of a weighted fit of statsmodels 0.15.0 has no `get_influence`, so the call raises `AttributeError` on every fit and the fallback always runs. The fallback divides the unweighted residuals by the root of the weighted mean square. On 200 straight ladders with equal noise and gamma from 1 to 5, `has_large_residual` is set in 198. The externally studentised residual of the same weighted fit is above 2.5 in 93 of them, and `max_residual` is 1.44 times that residual in the median. With gamma from 1 to 10 the flag is set in 200 of 200. `reference/PARAMETERS.md:279` calls the number the "largest studentised residual". The flag does not enter `is_reliable`. The result reports `has_large_residual` and `max_residual`.
R53. *The leverage check reads a slope as the intercept when one value of gamma is left.* With the rungs at gamma 1, 2 and 2 and `min_fit_points=2`, the rows without gamma=1 hold one value of gamma, and `sm.add_constant` adds no constant column to a column that is constant. `fit_loo.params.iloc[0]` (`analysis/ladder.py:389`) is then the slope. The fit of the values 1.00, 0.99 and 0.99 gets a leverage of 0.51, the flag `has_high_leverage` and the warning "Leaving out the rungs at gamma=1 shifts its intercept". The default of `min_fit_points` is 5.
R54. *A point of a list of windows loses the record of its dropped rows under `equalize_rows=True`.* `active_information_storage(nmi.Continuous(s, timestamps=t), history_window=[1, 40])` on a signal with a pause of 200 samples reports 999 rows built and 798 kept for `history_window=1`. With `equalize_rows=True` the same point reports `n_windows_built` as `None` and a `retained_window_fraction` of 1.0.
R55. *The pairs of a quantity over time report no lost rows and no small sample.* `transfer_entropy` on two signals with a pause and `history_window=5` warns "375 of 425 rows were dropped (88%)" and "Only 50 rows reach the estimator". With `pairwise=True` the same call gives neither warning (`analysis/pairwise.py:190`). Decision 2 of `CLAUDE.md` says that the library says so when it loses samples.
R56. *A permutation test shows a warning about its own trials as a warning about the result.* `nmi.mi(x, y, n_repeats=2, permutation=nmi.Permutation(n_permutations=4))` on strongly dependent data returns 5.105 and 5.592 bits for its two repeats and warns "1 of 2 repeats produced nothing (reported as 0) and are left out of estimate_mean and estimate_std". The warning comes from the trials of the null (`analysis/permutation.py:261`).
R57. *`dimensionality(channel_split_method='diagonal')` runs on an image that is one pixel high and returns 0.0.* `'horizontal'` refuses the same data with "needs H of 2 or more" (`analysis/dimensionality.py:259`, `281`).
R58. *The check of an image exists for X only.* `nmi.mi(image, rows, model=nmi.Model(encoder='cnn'))` stops with "Model(encoder='cnn') reads no images". `nmi.mi(rows, image, model=nmi.Model(encoder='cnn'))` stops with "RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d" (`analysis/task.py:220-242`). With `encoder='tcn'` and an image as X the call warns "The encoder flattens the spatial axes H and W" and then stops with the same error of torch.
R59. *`dimensionality()` announces a fifth of the networks that it trains.* With 8 channels, `embedding_dims=[1, 2]`, `reference_dim=4`, `n_restarts=1` and `warn_networks_above=2` the call warns "This call trains 3 networks" and trains 15, over 5 splits. The default of 5 splits is written where the splits are made (`analysis/dimensionality.py:895`). The count reads 1 (`dimensionality.py:594`).
R60. *Two settings are accepted and not read. No warning names them.* `dimensionality(x, temporal_lag=50)` with the default split, and `coding_precision(..., corruption_method='rounding', n_noise_draws=7)`.

### The analyses: one home, code that no call reaches, comments and names

R61. *Code that no call of the package reaches.* `estimates` (`analysis/estimate.py:238`) is called by `tests/plan_factory.py:47` and `tests/test_rigorous_diagnostics.py:653` only. The docstrings of `estimate.py` and of `ladder.py` describe it as the function that trains the estimates. `_offset_series` returns `processors` as a fifth value. Its one caller does not read it (`analysis/estimate.py:600`).
R62. *Docstrings and comments that describe what the code does not do.* The docstring of `run_precision_analysis` says that the first ratio of a list is the one that `details['coding_precision']` reports (`analysis/precision.py:104`). The code sorts the list downwards (`precision.py:233`), so `threshold_fraction=[0.5, 0.9]` reports the precision of 0.9 there. No page says which value of a list the key reports. The docstring of `_compute_per_gamma_diagnostics` says that the curvature check reads `|a2/a1|` (`analysis/ladder.py:411`). The check reads `|a2| / SE(a2)`. The same docstring says "currently has no visibility into". The docstring of `_circular_offset` names `run(min_shift_fraction=...)` (`analysis/permutation.py:83`) for the setting `Permutation(min_shift_fraction=...)`. The docstring of `dimensionality_steps` names the key `plateau` (`analysis/dimensionality.py:538`). The key is `plateau_mi`. A comment says that only `dimensionality()` and `pairwise=True` accept one signal (`analysis/task.py:480`), and `active_information_storage` accepts one too.
R63. *A note of the development in a docstring.* The docstring of `analysis/pairwise.py:18-24` says "Each channel pair here trains a full neural MI estimator" and "Left as-is since neural estimation is what generalizes across modalities". A call with pairs also runs with `Estimator('ksg')`, as the calls of this audit do.
R64. *Names.* The warning of a small chunk says "the smallest data subset has 1250 samples" (`analysis/ladder.py:690`) for the rows of a chunk. Its setting is `warn_chunk_rows_below`. `details[config_id]['n_samples']` of transfer entropy holds a number of rows (`analysis/estimate.py:555`, `reference/USING.md:224`). The functions of `analysis/permutation.py` take the value of `Permutation(min_shift_fraction=...)` as `min_shift`.
R65. *One cell of the matrix has two meanings under a lag.* Channel 1 drives channel 0 after 3 samples. `transfer_entropy(z, pairwise=True, both_directions=True, lag=1, history_window=2)` gives 0.000 in the cell of the direction from channel 1 to channel 0, and `pairwise=[(1, 0)]` gives 0.847 in the same cell. At `lag=-1` the two values change places. Each call follows a sentence of `plan/part2/5_api_pages_release.md:268-274`: "The switch means for a pair what it means for two signals" and "A list of pairs is estimated as it is written". The audit names no fault here. A change would change numbers, so the point is the owner's.

### The models and the estimators: faults that change a result or stop a call

The calls are in `verify/models_probes.py` of the scratch folder.

R66. *`gaussian_mi` reports information for independent rows that hold a constant channel.* The rows are 2000 samples of 64 bits. X holds noise and a channel of the value 0.1. Y holds independent noise and a channel of the value 0.3. `neural_mi.estimators.gaussian_mi(x, y)` returns 6.5612 nats. Without the constant channels it returns 0.0000 nats, and on the same rows in 32 bits it returns 0.0000 nats. `nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))` returns 0.0000 bits, because a call passes rows of 32 bits. `_correlation` (`estimators/gaussian.py:45`) takes a channel as constant only when its standard deviation is exactly 0. On the same rows `ksg_mi` stops with "KSG needs 4 neighbours for each row ... among the rows more than 1000 rows away in time", because `autocorrelation_time` (`estimators/ksg.py:100`) reads the constant channel as fully correlated in time. Both functions are in `neural_mi.estimators.__all__`.
R67. *`extract_embeddings` returns embeddings for rows of another form than the rows of the training.* A network of 4 channels returns embeddings of shape (5, 4) for rows of 1 channel. A network of rows (n, 1, 8) returns them for rows (5, 8, 1). The scaling of the input broadcasts the rows (`models/embeddings.py:1322`). The docstring says "Rows of another form than the rows of the training raise ``ValueError``" (`models/io.py:209`).
R68. *Three settings of a model are accepted and stop the call with an error of torch.* `Model(use_decoder=True)` on rows of the shape (200, 1, 6, 6) stops with "The size of tensor a (36) must match the size of tensor b (6)". `Model(encoder='tcn', kernel_size=1)` stops with "Calculated padded input size per channel: (0)". `Model(encoder='transformer', hidden_dim=15, n_heads=3)` stops with "The expanded size of the tensor (7) must match the existing size (8)". `LRUEncoder(dropout=1.0)` returns NaN in training. The schema accepts a dropout of 1.0.
R69. *A direct call of `smile_lower_bound` does not check `clip`.* On one matrix of scores the default returns -0.757 and `clip=-1.0` returns 0.761 without a message. The direct calls of `ksg_mi` and `gaussian_mi` check their options.

### The models and the estimators: messages, settings and pages

R70. *A refusal advises a value that the library refuses.* `Model(encoder='gru')` on rows of two dimensions stops with "... or set Model(encoder='mlp') or Model(encoder='linear')" (`engine.py:1171`). `Model(encoder='linear')` stops with "must be an encoder of the library".
R71. *Messages that name the setting of X for the encoder of Y.* `Model(encoder_y='foo')` ends with "A class of your own goes in nmi.Model(custom_encoder=...)" (`models/embeddings.py:1263`). `Model(encoder_y='deepsets', hidden_dim_y=[32, 16])` stops with "Model(encoder='deepsets') takes one hidden width. Model(hidden_dim=...) is the list [32, 16]" (`models/embeddings.py:910`).
R72. *`None` is listed as a choice of `activation` and is refused.* `sweep_grid={'activation': [None, 'relu']}` stops with "must be one of None, 'relu', 'gelu', ... It is None." (`models/factory.py:77`).
R73. *The note on the first layer states a count that the layer does not have.* With `Model(n_layers=0, hidden_dim=1000, embedding_dim=2)` on 48 inputs the note says "48 inputs x hidden_dim=1000 = 48,000 parameters". A network without a hidden layer has no layer of that width. With `Model(encoder='cnn', hidden_dim=8)` it says "3 inputs x hidden_dim=8 = 24 parameters" and advises "A shorter window_size". The note reads the encoder of X only (`models/factory.py:527-549`).
R74. *`Model(critic='concat', max_rows_at_once=7)` runs without a warning.* The concat critic with its default head scores the pairs in blocks of `_PAIR_BLOCK_ELEMENTS` and does not read the setting (`models/critics.py:443-445`).
R75. *Two pages differ on the ridge of the Gaussian estimator.* `reference/USING.md:819` says that the ridge is added "as a share of the mean variance". `reference/PARAMETERS.md:247` says that it is added to the diagonal of the correlation matrix, and `estimators/gaussian.py:40-47` does that.
R76. *A setting of `extract_embeddings(model=...)` that conflicts with the saved one wins without a message.* `model=nmi.Model(activation='tanh')` on a network that was trained with the default activation changes an embedding by up to 0.503. The docstring says that such a setting "overrides the saved ``build_params``" (`models/io.py:228`). The audit names no fault here. The owner said on 15 Dec 2026 that a rate that conflicts with the time stamps stops the call, so the point is the owner's.

### The models and the estimators: residue, code that no call reaches and one home

R77. *Comments and docstrings that tell the history or argue with an earlier form.* `models/decoders.py:405-406` says "PyTorch's own default of 0.1 applied whatever the call set". `models/embeddings.py:507-508` says that the names stay "those of the two classes that this one replaces". `models/embeddings.py:134-137` says "instead of an unrelated ``encoder=`` string having to be set purely as a shape hint". `models/embeddings.py:620-622` says that the LRU "Reaches the same InfoNCE ceiling as GRU ... in this library's own accuracy benchmarks". No file of the repository holds such a benchmark under that name. `estimators/bounds.py:190-192` describes the fault of `dim or (0,1)` that the line avoids. `models/embeddings.py:312` names "a pretrained backbone", the word of an encoder name that the library no longer has.
R78. *Arguments that no caller sets.* `logmeanexp_nodiag(x, dim)` (`estimators/bounds.py:168`) has two callers. One gives no `dim` and one gives `(0, 1)`. Both reduce over the same axes. `_get_output_activation(name, dim=1)` (`models/decoders.py:51`) has one caller. That caller gives no `dim`.
R79. *One thing written twice.* The last two sentences of a refusal of `extract_embeddings` are written at `models/io.py:281` and `301`. `_check_options` of `estimators/gaussian.py:32` and of `estimators/ksg.py:203` do one job with one line.

### The training: faults that change a result or stop a call

The calls are in `verify/training_probes.py` and `verify/training_probes2.py` of the scratch folder.

R80. *An estimator other than InfoNCE fails to train when one training row is left for the last batch.* `nmi.mi(x, y, estimator=nmi.Estimator('smile'), split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=8), seed=0)` on 144 rows returns no estimate and warns "The network failed to train. Training stopped after 3 consecutive NaN values of the held-out MI (epochs 1 to 3)". On 143 rows the same call returns 0.0109 bits. `Estimator('infonce')` runs on both. A random split of 144 rows leaves 129 training rows, so the second batch of 128 holds one row. `smile_lower_bound`, `tuba_lower_bound` and `nwj_lower_bound` return NaN on a matrix of one score, and `infonce_lower_bound` returns 0.0. The loop takes the batches with `split(batch_size)` (`training/trainer.py:525`).
R81. *`coding_precision` with `Evaluation(peak_fraction=0.5)` compares the values of two networks.* The baseline is 2.703 bits and the threshold is 2.432 bits. Both come from the network of the conservative epoch. The row at level 0 is 6.519 bits and the row at level 0.5 is 6.095 bits. These are the values of the call with `peak_fraction=1.0`, because the trainer loads the network of the best epoch again (`training/trainer.py:620`) before the levels are scored (`analysis/precision.py:189`).
R82. *`Training(scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau)` lowers the learning rate while the held-out MI rises.* The name `'plateau'` builds the class with `mode='max'` (`training/optim.py:31`). The class as a value keeps `mode='min'`. The trainer steps it with the held-out MI. Over 60 epochs of a rising value the learning rate stays at 1.0e-03 for `'plateau'` and falls to 1.0e-08 for the class. `PARAMETERS.md:180` lists "a `torch.optim.lr_scheduler` class" as a value.
R83. *The blocked split never holds out the last row when its blocks have one size.* Over 3000 seeds `create_blocked_split(100, 0.9, 5)` holds out row 99 in 0 splits and row 0 in 162 splits. The starts of the blocks are drawn below `n - block` (`training/split.py:120`). A fix changes which rows a call holds out.
R84. *A blocked split whose blocks do not fit stops with an error of numpy.* `nmi.mi` on 100 rows with `Split(train_fraction=0.2, n_test_blocks=60)` stops with "Cannot take a larger sample than population when 'replace=False'". The test at `training/split.py:112` sends a call to the random split only when `n - block < k`.
R85. *`decoder_recon_loss` pairs the critic of the best epoch with the decoders of the last epoch.* The trainer keeps the state of the critic at each epoch (`training/trainer.py:546`) and keeps no state of a decoder. `reference/USING.md:969` says that the value "is the weighted reconstruction term at the best epoch". The reader of the training measured 0.0885 as reported and 0.0765 with the decoders of the best epoch. The audit read the lines and did not repeat that measurement.
R86. *Two augmentations stop with an error of torch. One changes its setting.* `random_rotation_90` on rows (200, 1, 6, 10) stops with "shape mismatch: value tensor of shape [25, 1, 10, 6] cannot be broadcast". `random_crop` with its default padding of 4 on rows (200, 1, 4, 4) stops with "Padding size should be less than the corresponding input dimension". `gaussian_blur` with `kernel_size=4` runs, and `_gaussian_blur` adds 1 to an even size (`training/augmentations.py:306-307`). The CNN encoders refuse an even kernel.
R87. *The warning of a curve near its ceiling is given for an estimator without that ceiling.* `Estimator('smile')` on 400 rows returns 7.814 bits and warns "83% of the epochs of the smoothed held-out curve lie above ... of its ceiling (5.322 bits)". The other warnings of the ceiling read `log_n_ceiling` (`training/epochs.py:513`). This one does not (`training/epochs.py:408-413`).
R88. *A random split gives no warning for windows that move.* With `window_size=10` on 3000 samples, `Split(split_method='random')` gives no warning that names shared samples. The blocked split with `split_gap_fraction=0` gives one. The blocked path reads `use_random_window_offset` (`training/split.py:302`). The random path warns only for rows that overlap as they are built (`training/split.py:292`).

### The training: settings, messages and pages

R89. *An epoch with a NaN counts toward `patience`.* The warning says "This step will be skipped for early stopping" (`training/trainer.py:94`), and `PARAMETERS.md:177` says that the call "skips it for early stopping". The loop adds 1 to the count of epochs without improvement for such an epoch (`training/trainer.py:568-571`). The warning says "step" for an epoch.
R90. *`Output(embedding_whitening_method=None)` runs as `'std'`.* The participation ratio is 4.4619 for `None` and for `'std'`, and 4.8068 for `'none'`. The docstring of `cross_covariance_svd` says "``None`` leaves the scale as it is" (`training/spectrum.py:45`). `PARAMETERS.md:258` lists `'std'`, `'zca'` and `'none'`.
R91. *`Training(use_mixed_precision=True)` on the CPU runs without a warning.* The setting is read on a CUDA device only.
R92. *The epoch of a message counts from 1 in some messages and from 0 in others.* "NaN MI detected at epoch 1" is the first epoch (`training/trainer.py:93`). A call of one epoch reports `best_epoch` 0. The warnings of the curve print that count (`training/epochs.py:223`, `453`).
R93. *The warning of `Output(track_embeddings='full')` states half of the memory.* It says "That takes {n_rows} × embedding_dim × max_epochs × 4 bytes" (`training/trainer.py:214`). The tracker keeps the embeddings of X and of Y (`training/trainer.py:239-240`).
R94. *Docstrings and comments of the training that the code does not follow.* `training/epochs.py:32` says "Every threshold here is a setting of ``Training(...)``". The thresholds are settings of `Evaluation`. `training/trainer.py:46` says "A batch of fewer than 2 rows is refused", and `_capped_batch_size` refuses nothing. `training/trainer.py:493-502` tells what the shifts did when they were "Drawn from the global stream". `training/split.py:4` says "Every function draws from the generator that it is given", and six functions take numpy's global state as the default of `rng`. No caller in the package leaves `rng` out.

### The training: one home, code that no call reaches and names

R95. *One thing written twice.* The sentence "Each block uses its own rows as negatives" is at `training/split.py:342` and `training/trainer.py:591`. The number of the blocks of an evaluation is computed at `training/trainer.py:869` and in `blocks_of` (`training/split.py:272`). The named schedulers are listed in `_SCHEDULERS` and again in `_SCHEDULER_CLASSES` (`training/optim.py:53`, `72`).
R96. *Code that no call reaches.* The refusal "'custom' augmentation must be a callable or list of callables" (`training/augmentations.py:214`) follows the check of `check_augmentations` (`training/augmentations.py:80`). `effective_rank` and `spectral_entropy` (`training/spectrum.py:126-130`) are read by two test files only.
R97. *A setting under another name inside the package.* `train_fraction` is `frac`, `n_test_blocks` is `k` and `split_gap_fraction` is `gap_fraction` in `training/split.py:96`. `embedding_whitening_method` is `whitening` in the trainer and in `training/spectrum.py`.
R98. *The order of the augmentations differs for a pair.* For the pair of a joint term, `intensity_scale` is applied after `custom` (`training/augmentations.py:136-145`). For one tensor it is applied before, as the module docstring says ("spatial → non-spatial → custom").

### The generators

R99. *`generate_xor_pair` returns a wrong exact value for a small noise.* The third return value is 1.000 bits for `noise=0.01` and `noise=1e-4`, 2.176 bits for `noise=2e-5`, -1.861 bits for `noise=1e-5` and 17.910 bits for `noise=1e-6`. The true value is at most 1 bit.
R100. *`LatentGaussian.mi_rate` returns a number for a process paired with itself.* On `LatentGaussian.shared()` the default gives 1.198, `mi_rate(a='y')` gives 1.135 and `mi_rate(b='x')` gives 1.416 without a message. `block_mi(2, a='y')` stops with "Covariance block is not positive definite".
R101. *Arguments of the generators that are not checked or not read.* `generate_correlated_gaussians(10, 2, -1.0)` stops with "SVD did not converge". `generate_nonlinear_from_latent(5, 2, 3, 1.0, seed=None)` stops with a TypeError of `int()`. A model with `Q=np.diag([1.0, 0.0])` gives an exact value and stops in `sample` with "Matrix is not positive definite". `generate_spike_pair(coding='count', burst_sd=9, count_range=(100, 101))` runs without a message. `generate_nonlinear_from_latent(seed=7)` changes the next draw of torch on the MPS device. The CPU draw stays (`generators/oracle.py:51-64`).
R102. *Docstrings of the generators.* Four generators have `seed` in the signature and not in the docstring (`generate_windowed_oscillatory`, `generate_windowed_multichannel`, `generate_correlated_gaussians`, `generate_nonlinear_from_latent`). `generators/oracle.py:578` names `amplitude_std`. No generator has that argument.

### Findings of the first four readers that the audit checked last

The calls are in `verify/leftover_probes.py` of the scratch folder.

R103. *The block of a block shuffle is one sample for pairs over time with a stride.* `PARAMETERS.md:292` says that `'block'` "reorders contiguous blocks that are one window long". In `transfer_entropy(history_window=9, stride=10, permutation=nmi.Permutation(shuffle_method='block'))` the plan holds 40 rows of 10 steps. A block is 1 row. With `pairwise=True` the plan holds the 400 samples of X. A block is 1 sample. With `stride=1` a block is 10 rows in the first call and 10 samples in the second. The audit did not measure the effect on the p-value. The default of `shuffle_method` is `'circular'`.
R104. *`PCA(n_components=10)` on 3 channels runs without a message.* `PCA.fit` takes the smaller of the two numbers (`transforms.py:155`). The library warns where it caps `Training(batch_size=...)` at the training rows (`training/trainer.py:44-63`).
R105. *Two messages print the word None.* `Results.compare` of a result of one configuration and a result of a grid stops with "These results draw None, training." (`results.py:658`). `_dimensions(None)` returns "None embedding dimensions" for the line of `dimensionality()` (`analysis/dimensionality.py:716`). The audit called the helper and did not force a call of `dimensionality()` without a reading.
R106. *The warning of restarts that differ can be lost.* The values of the restarts keep the NaN of a restart that failed (`analysis/dimensionality.py:779-781`), and `max` and `min` of a list with a NaN depend on its order. `_best` leaves a NaN out (`analysis/dimensionality.py:351`). The audit read the lines and did not force a failed restart.
R107. *A branch of the engine that no call reaches.* `w_data` is set from the mapping of the signals only (`engine.py:352`), so `data_of` holds `'w'` whenever `w_data` is set. The lines `engine.py:980-981` add it a second time.

### More findings of the readers of the models and of the training, read in the files

R124. *The models: one home, docstrings and one warning.* `DeepSets` writes the default `padding_value: float = 0.0` (`models/embeddings.py:904`) beside the setting of the spike record that `models/factory.py:136` reads. The prefix `'custom class '` of a custom encoder is written in `analysis/task.py:379` and cut off again by its length in `models/decoders.py:535-537`. The window of a side is computed from `input_dim` and `n_channels` at `models/factory.py:169-173` and again at `476-480`. Two docstrings of the decoders name `nn.Upsample` (`models/decoders.py:201`, `318`). The code calls `F.interpolate` (`models/decoders.py:119`). The module docstring of the decoders says that the loss is the "MSE between input and reconstruction" (`models/decoders.py:10`). The trainer takes the cross-entropy for a softmax output (`training/trainer.py:820-832`). The warning of the torchvision encoder says "a bilinear upsampling" and "pretrained features" for every image that is not 224 pixels wide and high, also for a larger image and for a network without pretrained weights (`models/embeddings.py:1134-1141`). `PARAMETERS.md:139` and `140` say "the head of the pretrained backbone".
R125. *Two messages of the curve pair a value with another epoch.* The warning of a top that comes too fast prints the epoch of the largest smoothed value and says that it "lies within the {reach} epochs over which the curve is smoothed" (`training/epochs.py:223-227`). The test reads the start of the plateau (`training/epochs.py:160`). The message "the largest is ... at epoch {best_ep}" (`training/epochs.py:453`) gives the largest raw value with the epoch that the library chose.

### The workers of a call

The scripts are `verify/workers_probe.py`, `verify/unclosed_file_probe.py` and `verify/semaphore_probe2.py` of the scratch folder.

R108. *Three pages promise the same numbers at any `n_workers`. A wide dataset does not give them.* `PARAMETERS.md:38` says "A seeded call gives the same result at any `n_workers`", `PARAMETERS.md:36` says "Results do not depend on the count" and `USING.md:754` says "A seeded call therefore returns the same numbers at any `n_workers`". The call is `nmi.mi(x, y, split=nmi.Split(split_method='random'), seed=7, n_repeats=4, n_workers=k, device='cpu')` on 2000 samples of 5000 channels, on a machine of 12 cores. With `n_workers` of 1 and of 2 the four repeats are 3.868830, 3.842095, 4.267571 and 3.900029 bits. With `n_workers=4` they are 3.868830, 3.836299, 4.266740 and 3.900029. The second repeat differs by 0.15 %. The estimate is 3.967974 bits where it was 3.969631. The numbers follow the number of CPU threads of a process. A worker gets `os.cpu_count() // n_workers` threads (`USING.md:756`), so each of 2 workers has the 6 threads of the call without workers and each of 4 workers has 3. One dataset of the sweep of the README (4000 samples, seed 9) gives 4.084344 bits in a process with 6 threads and 4.093237 bits in the same process with 1 thread, a difference of 0.22 %. On 4 channels the four repeats are equal at 1 and at 4 workers. The docstring of the tests says "Results do not depend on n_workers beyond float rounding" (`tests/test_reproducibility.py:105`). These tests compare 1 and 2 workers on data of at most 4 channels to a relative 1e-3. The pages state the rule without that limit. The audit changes no rule, so the point is the owner's.
R109. *A call with workers leaves the file of the script open.* `refuse_a_script_without_the_guard` reads the script with `ast.parse(open(path).read())` (`parallel.py:130`) and does not close the file. A call with `n_workers=4` from a script raises "ResourceWarning: unclosed file <_io.TextIOWrapper name='.../unclosed_file_probe.py' mode='r' encoding='utf-8'>" at that line. Python shows a ResourceWarning only when a filter asks for it. The step F-34 added the line on 14 Dec 2026 (commit `ced846a`). It is the only `open(` of the package outside a `with` block.
R110. *A script with workers ends with a line about leaked semaphores.* After `nmi.mi(x, y, rigorous=True, n_workers=4)` Python prints "resource_tracker: There appear to be 4 leaked semaphore objects to clean up at shutdown" when the script ends. The pool is left through its `with` block (`analysis/runner.py:85`). Leaving the block stops the workers with `terminate()`. The script `semaphore_probe2.py` ran each form twice. The library as it is printed the line in both runs. A process whose pool ended with `close()` and `join()` printed nothing in both runs. The run of `networks_against_exact_values.py` ends with the same line for 12 semaphores.

### The pages

The reader of the pages ran the example of the README and every block of `reference/ANATOMY.md`. Both run and print what the pages show (1.986 and 2.000 bits for the README). The examples of `USING.md` ran on smaller data without an error. The audit read each line below and ran the calls that it names.

R111. *Two pages name `Training(...)` for settings of `Evaluation`.* `THEORY.md:128` says "`band_within_se` and `flat_top_change_fraction` are settings of `Training(...)`". `TESTING.md:160` says "the `Training(...)` settings that set every threshold of them". `nmi.Training(band_within_se=1.0)` stops with "nmi.Training() has no setting `band_within_se`. It is a setting of nmi.Evaluation()". R94 names the same sentence in a docstring.
R112. *Four names of the pages do not exist.* `MESSAGES.md:194` names "`encoding` for labels". The setting is `encoding_method`. `TESTING.md:153` says that a network "reads only `bias`". The setting is `use_bias`. `INTERNALS.md:241` names `tests/test_mode_registry.py`. The file is `tests/test_analysis_registry.py`. `INTERNALS.md:126` says "a mode declares only its networks". The word of the library is analysis (finding 9).
R113. *`ANATOMY.md` says twice that the library takes the peak of the held-out curve.* Line 152 says "at the epoch where the held-out curve peaks" and line 154 says "takes the peak of the smoothed curve". Line 176 of the page says "The library picks the earliest" epoch at the top. The default is `epoch_selection_method='plateau_start'` (`PARAMETERS.md:203`).
R114. *The README and the notes of the release say that every quantity is one conditional mutual information.* `README.md:35` says "Every quantity in the library is the same conditional mutual information", and `README.md:95` and `CHANGELOG.md:15` say the same. `THEORY.md:400` says "Interaction information is the one quantity here that is not a single $I(A;B \mid C)$".
R115. *`MESSAGES.md:238` counts one value more than the code.* The page says "one of the next `confirm_steps` values". `THEORY.md:453` and the warning of the code say the next `confirm_steps` − 1 values (`analysis/dimensionality.py:753`).
R116. *`USING.md` leaves out groups, keys and estimators that the library has.* `USING.md:45` lists five groups of settings and leaves out `Evaluation` and `Preprocessing`. `USING.md:702` says that a key of a grid is "any setting of `Model`, `Training`, `Split` or `Estimator`", and `sweep_grid={'max_eval_rows': [50, 100]}` and `sweep_grid={'return_embeddings': [True, False]}` each return 2 rows. The table of the estimators (`USING.md:779-784`) has no row for `'tuba'` and `'nwj'`. The page names neither.
R117. *`MESSAGES.md:28` gives every estimator a ceiling.* The page says "The estimators are lower bounds with a ceiling at the logarithm of the number of samples on which they are evaluated". `USING.md:782-784` gives no ceiling for `'smile'`, `'ksg'` and `'gaussian'`.
R118. *`USING.md:1005` says of the functions of `neural_mi.visualize` "Each takes `ax=` and `show=` and returns the axes".* `set_publication_style()` takes no argument. `animate_training` takes no `ax` and returns an animation.
R119. *An example says that a line stops. The line runs.* `USING.md:870` writes `model = nmi.Model(encoder='mlp', use_pretrained_weights=True)       # stops: 'mlp' has no weights to load`. The line builds the group. The call that receives the group stops.
R120. *Three smaller points of the pages.* `INTERNALS.md:37` leaves `analysis/report` out of layer 3, and `tests/test_layers.py:37` lists it. `PARAMETERS.md:172` and `175` do not say that `dimensionality()` sets `max_epochs` to 500 and `patience` to 50 (`analysis/dimensionality.py:448-451`, `USING.md:308`). The page gives the four other values that the function sets. `PARAMETERS.md:241` lacks a comma between the entry of `'tuba'` and `'nwj'` and the entry of `'ksg'`.
R121. *The line of the README for a notebook does not work for `cd`.* `README.md:42` says "prefix each shell command with `!`". The line `!cd NeuralMI` changes the folder of a shell that ends with the line, so `!pip install .` runs outside the clone. `docs/source/getting_started.md` includes the same block. The audit read this and did not run it.
R122. *The files of the release differ on the authors, the year and the citation.* `docs/source/conf.py:17` names one author, and `pyproject.toml:14-17` and `CITATION.cff` name three. `docs/source/conf.py:18` says 2026, and `LICENSE:3` says 2025. `CITATION.cff:2` asks to "cite the papers that describe the work it rests on", and `README.md:112` says "Please cite the library in addition to the paper behind each part of NeuralMI that you used".
R123. *Files of `main` that name files of the development.* `MANIFEST.in` leaves out `plan`, `CLAUDE.md` and `IDEAS.md`, and `main` does not have them. A comment of `.github/workflows/draft-pdf.yml` says "The workflow used master until 9 Dec 2026".

## The stored outputs of the notebooks

The stored outputs come from commit `e6affcc` of 14 Dec 2026. 33 later commits change the package. The audit compared the lines of each stored cell with the lines of the fresh run and left out the progress bars and the times.

N1. *Tutorial 04 stores counts of windows that the library no longer gives.* Its cell 15 stores 300, 120, 60 and 24 windows for `create_dataset(nmi.Continuous(trace), window_size=w, step_size=w)` with `w` of 2, 5, 10 and 25. The fresh run prints 299, 119, 59 and 23. Cell 43 stores "kept 1136 of 2646 windows". The fresh run prints "kept 1136 of 2645 windows". The table of cell 46 changes by one window in five of its six lines ("1623 15615" becomes "1622 15614"). The record of `6_audit_fixes.md` names the step F-26 for the change ("`create_dataset` builds one window fewer"). No text cell of the tutorial quotes one of these numbers.
N2. *The fresh run of tutorial 04 shows two warnings that the stored output does not have.* Cell 43 warns "In samples of the signal `position`, window_size=1 is 39.0625. Each window takes 40 samples. The windows start 1 apart in time." and the same for the signal `direction`. Cell 46 warns "In samples of the signal `y`, window_size=0.5 and the step of step_fraction=0.25 are 19.5313 and 4.88283. Each window takes 20 samples." The text of the tutorial was written without these warnings.
N3. *Three stored warnings have an earlier wording.* The stored outputs of tutorials 02, 03 and 05 say "Only 100 samples reach the estimator", "Dividing the stream by one number" and "estimator='smile' has no log(n) ceiling." The library says "Only 100 rows reach the estimator", "Dividing the signal by one number" and "nmi.Estimator('smile') has no log(n) ceiling."
N4. *The figure of the README on the number of samples is drawn from a stored sweep.* `docs/figures/readme_figures.ipynb` reads `docs/figures/sample_sweep.json` when the file exists. The file was committed with `e6affcc`. The fresh run of the audit read it and trained nothing for that figure. The audit computed five of its 70 datasets again. The row of the table above gives the result.
N5. *The step F-100 changes numbers of the tutorials 03, 04 and 05.* The session ran the six notebooks on `a6e6ee1` (the step F-101) and compared each printed line with the run on `9ec6374` (the step F-99). No notebook ends with an error. The tutorials 01 and 02 and the notebook of the figures print the same lines, because no call of theirs trains on a blocked split. The estimates of the blocked splits change in the tutorials 03, 04 and 05. The sentences of the tutorials 04 and 05 are true for the new numbers. Two sentences of tutorial 03 need another reading when its outputs are stored again. The text after its last table says of the average of conditional transfer entropy "This average comes close to the exact value here". The average is 0.0167 bits and the exact value is 0.0256 bits. The run on `9ec6374` gave 0.0249 bits. The text on the windows of thirty samples says "At the widest window the library also warns. At a window of thirty, the held-out values lie near their own ceiling." The warning of the fresh run says that the held-out MI was still rising at the last epoch.

## The leads of the census

The census and the scan gave four leads. Each is read now.

- *The number `1e-9` as a tolerance.* It is a literal in nine lines of code: `training/split.py:31`, `data/plan.py:292`, `754` and `775`, `data/grid.py:63`, `72` and `86`, `data/offsets.py:540` and `data/rows.py:117`. The two other tolerances of the grid are constants (`WHOLE_TOLERANCE` and `PAUSE_TOLERANCE` of `data/grid.py`). R25 names two of the nine lines.
- *A message whose text is written in two or three places.* R30, R49, R79 and R95 name the texts. One more is "The quantity cannot be negative. It is reported as 0" at `analysis/estimate.py:300` and `analysis/quantity.py:413` and `453`.
- *A helper of one name in two modules.* Each pair does two different jobs, except the pairs of R25 (`_named` and `places.listed_as`) and of R79 (`_check_options`).
- *A private name that another module reads.* R25 names `plan._retention` and `plan._drop`. The modules of `visualize/` read `Results._one_network`, `_one_config`, `_is_rigorous` and `_grouped_keys` and `_plot._heatmap` (`visualize/animate.py:141`, `152`, `visualize/figures.py:134`, `291`, `327`, `350`, `372`).

## What is open from before this audit

- F-64 stopped. The owner answered its two points on 28 Dec 2026. The step is done (`6_audit_fixes.md`).
- The steps of the release are not done: P-05 (publish from a tag), P-06 (the README on PyPI), P-07 (the ideas file), P-11 (the citation) and P-14 (remove the folder `plan/`). The tag `v1.0.0` exists on GitHub at the old commit `ec543cc` of `main` (F-50).
- The stored outputs of the six tutorials come from commit `e6affcc` of 14 Dec 2026. 33 later commits change the package.
- The owner asked for an explanation of `max_gradient_norm` (commit `dbef803`). The owner agreed on 28 Dec 2026 that the setting stays finite, because `None` already means no limit.
- The branch is 87 commits ahead of `origin/streamlined` (`f2a49a2` of 10 Dec 2026). `origin/dev` is at `1de24b3` of 7 Dec 2026. `main` is at `892dfba`, the library before the work of Part 2.
- `.github/workflows/tests.yml` runs on a push to `streamlined`. The branch of the implementation ends with the release.

## The points that wait for the owner

Each point below changes which samples a call reads or which number it returns, or two written sentences disagree on it. `CLAUDE.md` keeps such a point for the owner ("An audit or a review applies the written rules", rules 3 and 4). Every other finding of this file has a written rule. Its entry names the rule or the line that the library follows elsewhere. A point that is closed keeps its number. The part "The check of the points against the written rules, 27 Dec 2026" after the list says which points a rule settles.

1. R8. Closed. The owner answered on 28 Dec 2026 that the windows of spikes stay inside the recording. After the step F-118 a window that would reach beyond the end of a recording is left out for every kind of signal.
2. R9. Closed. The owner answered on 28 Dec 2026 that every value of a continuous signal is corrupted. After the step F-113 `coding_precision` changes a value of exactly 0 as it changes every other value. Unused slots of spike times and empty bins keep their rule.
3. R129. Closed. The owner answered on 27 Dec 2026 that words run as labels. After the step F-108 `nmi.mi` reads labels that are words or dates. The same point for spike times below 0 (R12) is closed by the step F-102.
4. R65. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-104 `reference/USING.md` says which times each direction of a pair reads under a lag.
5. R76. Closed. The owner answered on 28 Dec 2026 that the call stops when a setting of `model` differs from the saved one. After the step F-114 the message gives both values. `model` gives what the file could not store.
6. R80. Closed. The owner answered on 28 Dec 2026 that the last row joins the batch before it. After the step F-115 no training step reads a single row while the training has two rows or more.
7. R83. Closed. The owner chose the repair of the places of the held-out blocks on 27 Dec 2026. The step F-100 makes it.
8. R108. Closed. The owner answered on 28 Dec 2026 that the pages name the effect and `OMP_NUM_THREADS`. The step F-119 changes the pages.
9. Three names. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-106 the two figures of embeddings take `reduction_method` and `n_components`, the generators take `n_channels`, and a transfer entropy gives its rows as `n_rows`.
10. N2. The fresh run of tutorial 04 shows two warnings that its text does not explain.
11. R5. Closed. A warning is for what changes how a result should be read (`CLAUDE.md`). After the step F-102 the warning about `max_spikes_per_window` comes only when the cap drops a spike. The rows keep their spare slot.
12. R126. Closed. The owner answered on 27 Dec 2026 that a list, a tuple and a table give the result of the array of the same numbers. After the step F-107 every signal that numpy reads as an array gives the result of that array.
13. R35. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-104 `plot(units=...)` and `Results.compare` convert the values to the unit of their label.
14. R45. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-104 the matrix keeps its 0. The heatmap and the range of `summary()` leave out the entries without an estimate.
15. R139. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-104 `reference/THEORY.md` says that the last digits can differ between two machines.
16. R54. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-105 each value of a list keeps the counts of its own windows under `equalize_rows=True`.
17. R147. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-104 `reference/PARAMETERS.md` says what the flag means for a ladder of many rungs.
18. R142. Closed. The first decision of `CLAUDE.md` settles it. After the step F-103 `'deepsets'`, `'lru'`, `'tcn'` and `'transformer'` read an image as windows and warn.
19. R143. Closed. The owner answered on 27 Dec 2026 that `gru` and `lstm` run on rows without a window. After the step F-109 they read such rows as windows of one sample, for X, for Y and for a third signal.
20. R146. Closed. The first decision of `CLAUDE.md` settles it. After the step F-102 `exclusion_window='auto'` is 0 for rows without a column that varies.
21. R67. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. Nothing changes. `extract_embeddings` refuses rows with other channels than the rows of the training, and it reads a window of another length when the network can read it.
22. R148. Closed. The owner answered on 28 Dec 2026 that a call without `seed` uses a fixed seed that nobody picks by chance. The step F-123 makes the change. The point 42 is about a call that names the seed of the data.
23. R150. Closed. The owner answered on 28 Dec 2026 that a channel is compared with its own values. After the step F-122 the unit of a channel changes no estimate.
24. R157. Closed. The owner answered on 27 Dec 2026 that the permutation test runs on the pairs of one recording. After the step F-110 a trial moves the first channel of each pair and leaves the second channel and the signal of `given` in place.
25. R151. Closed. The first decision of `CLAUDE.md` settles it. After the step F-103 the MLP and the concat critic read rows of more than four axes as flat vectors. Every other encoder of the library refuses them with a message.
26. R164. Closed. The owner answered on 28 Dec 2026 that the noise only decides between equal values. After the step F-121 the ranks follow the values, so a monotone change of a column leaves the estimate unchanged.
27. R175. Closed. The owner answered on 27 Dec 2026 that the CNN reads a kernel of an even size. After the step F-109 `kernel_size=4` is a kernel of 4 in the CNN encoders and in their decoders. The blur of the augmentations keeps its kernel of an odd size and its warning.
28. R179. Closed. The step F-21 of `6_audit_fixes.md` says that the count of this warning is arithmetic and asks for the measured number. The step F-101 makes the count exact.
29. R189. Closed. The first decision of `CLAUDE.md` settles it. After the step F-103 a setting of the second half gives each half an encoder of its own.
30. R183. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-104 the column of a swept key keeps the `None` of the grid.
31. R185. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. After the step F-104 a worker shows no bar of its trainings.
32. R205. Closed. `reference/INTERNALS.md:80` calls `samples_in` the one rule that turns a duration into a number of samples. After the step F-102 time stamps with jitter draw the offsets of exact time stamps.
33. R208. Closed. The part "The check of the points against the written rules, 27 Dec 2026" names the rule. Nothing changes. The counting of the log messages stays for the code of the caller, as the pages describe it.
34. R221. Closed. The owner answered on 28 Dec 2026 that the call leaves the signal out and warns. After the step F-116 a signal that no group of `spec` reads changes no estimate and stops no call.
35. R222. Closed. The owner answered on 27 Dec 2026 that a list, a tuple and a table give the result of the array of the same numbers. After the step F-107 `nmi.mi` reads a table, a series, a range and a memory view as `create_dataset` does.
36. R234. Closed. The first decision of `CLAUDE.md` settles it. After the step F-102 the fit leaves out a chunk with too few rows and warns.
37. R242. Closed. The owner answered on 27 Dec 2026 that integer labels are numbered in sorted order, as words and floats are. After the step F-112 the column of a label is its place among the labels that occur in the signal, whatever their type.
38. R254. Closed. The owner answered on 28 Dec 2026: "I don't want a special rule for this case, a failed one completely gives that message according to our messages rules still with the 0." The library did this before. The entry of the message in `reference/MESSAGES.md` names the case. A test of `tests/test_rigorous_diagnostics.py` checks the 0, `is_reliable` and the message.
39. R263. Closed. The owner answered on 27 Dec 2026 that all pairs share one clock and that each pair keeps the windows in which both of its own neurons fired. After the step F-111 this is so for windows that move at each epoch and for windows that stay.
40. R267. Closed. The owner answered on 28 Dec 2026: "Okay, don't use masked bad values". After the step F-120 a masked value counts as missing, so the call stops.
41. R268. Closed. The owner answered on 28 Dec 2026 that every call reads an array of one axis as one channel. After the step F-117 such an array gives the result of its column in every function.
42. *A direct call of KSG that names the seed of the data.* Closed. The owner agreed to the suggestion on 28 Dec 2026. The step F-126 makes the change. `ksg_mi` and `ksg_cmi` draw their noise from `seed` as it is given. Data from `np.random.default_rng(0)` and the noise of `seed=0` can be the same numbers. For two counts from this generator, `ksg_mi(a, b, exclusion_window=0, seed=0)` gives 1.166 nats. With the seeds 1 to 5 it gives 0.317 to 0.386 nats. `nmi.mi` does not have the fault, because the library mixes the seed of a call with the name of each draw (`neural_mi/seeds.py`). A direct call can mix its seed in the same way. The suggestion is to do so. The noise of every KSG call on equal values then changes, so the estimates of such calls change a little.

Three other names need no answer of the owner. `plan/part2/names.md:784` gives `use_bias` for `bias` (finding 14). The rest of the library says encoder for the networks that the critics call `embedding_net` (finding 15). Three of the four augmentations say `prob`. Only `channel_dropout` says `p` (R33).

The points from before the audit are in the section above (F-64, `max_gradient_norm`, the steps of the release and the commits that are not pushed).

### The check of the points against the written rules, 27 Dec 2026

The session compared each point of the list that was still open with the decisions of `CLAUDE.md`, the text of `plan/`, the reference pages, the docstrings and the tests. A rule settles 19 of the 35 points and the half of point 3 on spike times. The changes that these points need follow in steps of the part "The fixes" without a question. The other points need the owner.

The first table lists the points that a rule settles. "The first decision" is the first of the five decisions of `CLAUDE.md`. It says "The library refuses only what it cannot do."

| Point | Rule | What the step does |
|---|---|---|
| 3, spike times | The first decision. `nmi.Continuous` and `nmi.Categorical` read time stamps below 0. `create_dataset` reads spike times below 0. No page states the refusal | Spike times below 0 run in every call |
| 4 | `reference/USING.md:477` says "A lag pairs the first channel of each pair at the time t with the second at the time t + lag". Both calls of the point follow it | No number changes. The page says that the other direction of a pair reads the same times |
| 9 | `names.md` says "one input of the estimator" is a row, "a choice of how a step is done" ends in `_method` and a count starts with `n_`. The fourth decision says "A setting has one name everywhere." | `plot_embeddings` and `animate_training` take `reduction_method` and `n_components`. The generators take `n_channels` for the width of a signal. `details[config_id]['n_samples']` becomes `n_rows` |
| 10 | The point asks for a text and for no decision | The text of tutorial 04 explains the warnings of its fresh run, before the release |
| 11 | A warning is for what changes how a result should be read (`CLAUDE.md`) | The rows keep their spare slot. The warning about `max_spikes_per_window` comes only when the cap drops a spike |
| 13 | Principle 3 says "A setting that is accepted is read." | `plot(units=...)` and `Results.compare` convert the values to the unit of their label |
| 14 | `reference/USING.md:473` says of a list of pairs "The other entries stay 0." | The matrix stays. The range in `summary()` covers the pairs that the call estimated |
| 15 | `reference/THEORY.md:94` promises the same number for a seeded call and names no other machine | The estimator stays. The page says that the last digits can differ between two machines |
| 16 | `reference/USING.md:417` says "Every result reports the share of the windows that the call kept (`retained_window_fraction`) and the counts behind it" | A value of a list keeps the counts of its own windows under `equalize_rows=True` |
| 17 | `reference/PARAMETERS.md:279` gives the default of 2.5 | The flag stays. The page says what it means for a ladder of many rungs |
| 18 | `2_moves_registries.md:344` says that the task refuses an image for `'cnn'` and only warns for a sequential encoder. The warning says "The encoder flattens the spatial axes H and W." | `deepsets`, `lru`, `tcn` and `transformer` flatten H and W, so the call runs |
| 20 | The first decision. The refusal comes from the step F-77. No page states it | `exclusion_window='auto'` is 0 for rows without a column that varies |
| 21 | The docstring says that rows with other channels stop the call. A window of another length runs where the network can read it | Nothing changes |
| 25 | The first decision. KSG and the Gaussian estimator read each row as one flat vector, as the MLP reads an image | The MLP and the concat critic read rows of five axes in the same way. Each other encoder refuses them with a message of the library |
| 29 | The first decision. The same call runs with 3 channels | The shared encoder that `dimensionality(x)` uses by default gives way to a setting of the second half, with the warning that the call with 3 channels gives |
| 30 | `reference/USING.md:72` says of `settings` that a setting "that a grid or a list varies holds the values of the grid in the order of the call" | The column of the setting in a table holds the same values, `None` included |
| 31 | `reference/INTERNALS.md:156` says that a list inside a task "shows no progress bar of its own" | A worker shows no bar of its trainings |
| 32 | `reference/INTERNALS.md:80` calls `samples_in` "the one rule that turns a duration into a number of samples" | `offsets_inside` counts the periods of a step with `samples_in`, so a clock with jitter draws the offsets of an exact clock |
| 33 | `reference/MESSAGES.md:352` and `reference/USING.md:1029` describe the counting | Nothing changes |
| 36 | The first decision. A rung whose networks fail is left out of the fit with a warning | The fit also leaves out a rung whose chunks are too small for KSG or for the Gaussian estimator, with the same warning |

The second table lists the points that need the owner and that the owner has not answered. The part "The answers of the owner to the points that wait" has the answers.

| Message | Points | Why they need the owner |
|---|---|---|
| KSG and constant channels | 22, 23 and 26 | Each answer changes numbers |
| Nine small points | 1, 2, 5, 6, 8, 34, 38, 40 and 41 | Two pages disagree, no sentence covers the case, the answer changes numbers or, for 41, two steps state a refusal although other places read such an array |

## The answers of the owner of 25 Dec 2026

The owner read the report of the audit on 25 Dec 2026 and answered: "yes, push streamlined, commit the audit and start the fixes that require no input from me as they're either obvious or have a rule that settles them. The rest, let's discuss them first. Second, for the final cleaning and pushing and deciding versions and all of that, leave that for later. i want the core of the library to be complete first, then the final cleaning and packaging comes later."

The session did three things with this answer.

1. It committed this file and its scripts (`c263679`) and pushed `streamlined` to GitHub. GitHub had `f2a49a2` before and has every commit of the branch since.
2. It fixes the entries that a written rule settles. Each fix is a step of the part "The fixes" below. The steps continue the numbers of `6_audit_fixes.md` and have its form.
3. It leaves three groups alone. The points of the part "The points that wait for the owner" are discussed first. The steps of the release, the tag, the versions, `MANIFEST.in` (R123) and the files of the release (R122) come after the core of the library. The stored outputs of the notebooks (N1 to N4) are stored again once the points that change numbers are decided.

## The answers of the owner to the points that wait

The session brings the points of the part "The points that wait for the owner" to the owner one topic at a time.

1. *The places of the held-out blocks (point 7), 27 Dec 2026.* The session offered two answers. A repairs the places, so that every row can be held out and no two blocks touch. B leaves them and corrects the description in the code. The owner wrote "A is good, repair". The step F-100 is the repair.
2. *The forms of data and four calls that stopped (points 3, 12, 19, 24, 27 and 35), 27 Dec 2026.* The session asked two questions. The first was "Should a list, a tuple and a pandas table give the result of the array of the same numbers?" The owner wrote "yes". The step F-107 makes this change. The second question named four calls that stop and asked "Should they run?" The calls are (a) words as labels in `nmi.mi`, (b) `nmi.Model(encoder='gru')` on rows without a window, (c) `permutation=True` with `pairwise=True` on one recording and (d) `nmi.Model(encoder='cnn', kernel_size=4)`. The question said what each call would do. The words are numbered in sorted order, as `create_dataset` numbers them. The recurrent network reads each row as a single time step. The test moves the first channel of each pair and leaves the second in place. The kernel reads 4 samples, as it does for `'tcn'`. The owner wrote "a. yes, b. yes, c. yes, d. yes".
3. *The pairs of spike trains (point 39) and the integer labels (point 37), 27 Dec 2026.* The session explained both points twice. On the pairs the owner first wrote "i want every pair to have the same window size, so a global window size works for all of them" and asked whether one clock for all neurons is worse than a clock for each pair. The session measured the two clocks and added a third answer, C. In C all pairs share one clock. Each pair keeps the windows in which both of its own neurons fired. The owner wrote "I'd go with C for problem 1". On the labels the session compared two ways. In the first way the column of a label is the number itself. In the second way the column is the place of the label in the sorted list. The owner wrote "For problem 3, i'd go with way 2 as well, as it's the consistent way with the library". The step F-111 makes the change for the pairs. The step F-112 makes the change for the labels.
4. *Nine small points (points 1, 2, 5, 6, 8, 34, 38, 40 and 41), 28 Dec 2026.* The session gave one measured case and one suggestion for each point. The owner wrote "Agree on all except the following" and named the points 38 and 40. The suggestions for the other seven points are therefore the answers. The windows of spikes end with the recording (point 1). `coding_precision` corrupts every value of a continuous signal (point 2). `extract_embeddings` stops when a setting of `model` differs from the saved one (point 5). The last row of an epoch joins the batch before it when it would be a batch of its own (point 6). The pages say that the numbers of wide data can depend on `n_workers` and name `OMP_NUM_THREADS` (point 8). `custom_quantity` leaves out a signal that no group of the spec reads and warns (point 34). Every call reads an array of one axis as one channel (point 41). On a configuration whose networks all failed to train (point 38) the owner wrote "I don't want a special rule for this case, a failed one completely gives that message according to our messages rules still with the 0." On masked arrays (point 40) the owner first wrote "Please explain". After an example the answer was "Okay, don't use masked bad values". The steps F-113 to F-120 make the changes.
5. *Three points on KSG and on constant channels (points 22, 23 and 26), 28 Dec 2026.* The session gave one measured case and one suggestion for each point. The owner wrote "Yes for the 3". The noise of KSG only decides between equal values (point 26, step F-121). A channel is compared with its own values and not with the largest channel (point 23, step F-122). A direct call without `seed` draws its noise from a fixed seed that nobody picks by chance (point 22, step F-123).

## The fixes

A step names the entries that it fixes, quotes the written rule and says what changes. The session runs the calls of a step on the code before the fix and on the code after it. The paragraph **As executed** gives the result.

### F-66 The data layer reads spike trains that are not sorted, tensors of any type and lists as it reads the other forms

**Why.** The entries R1 to R5 of this file.

1. *R1.* A cut of a plan searches the spike trains of the caller as if they were sorted. A rigorous call on trains that are not sorted loses spikes in its chunks.
2. *R2.* A plan that cuts by sample number keeps the type of a tensor. A continuous signal as a tensor of 64 bits stops the training.
3. *R3 and R4.* A record whose samples are a list of lists is read as spike trains by `pairwise`. A record whose time stamps are a column in a list of lists stops with an error of Python.
4. *R5.* The rows of spike times get one slot more than a window fills when spikes lie exactly one window apart.

**Rule.** For item 1, `reference/MESSAGES.md:396` says "The library sorts the spike times automatically, so the message is harmless". The two datasets of spike times sort (`SpikeTrains._set_trains`). The cut is the path that does not. For item 2, the rows of every other path are floats of 32 bits: an array on both routes, a tensor on the grid in time and the rows built already (`float_tensor`, "``data`` as a float32 tensor"). `reference/TESTING.md:184` says that a value "beyond the range of numbers of 32 bits stops the call". For item 3, the refusal of a wrong type names a list as a form of a signal ("must be an np.ndarray, a torch.Tensor, a list or a record of a signal"), and a call with two signals reads a list of samples as it reads the array (37.7976 bits for both in the example of **As executed**). The docstring of `clock_of` says "A column of shape (samples, 1) gives one time for each sample, as a vector does". For item 4, `reference/MESSAGES.md:142` says "A window of spike times gives each neuron as many slots as the fullest window needs".

**Change.**
1. One function sorts the trains, `sorted_trains` of `data/processors/spikes.py`. `SpikeTrains._set_trains` and `_cut_in_time` of `data/plan.py` call it.
2. `prep_shift_side` of `data/shifters.py` takes a continuous stream through `float_tensor`.
3. `signal_entry` of `data/plan.py` is the one place where a record becomes a stream. It reads the samples of a record that are a list as an array. It takes the first column of time stamps of two dimensions from a list as it takes it from an array.
4. No change. See **As executed**.

**Tests.** `tests/test_plan.py`: a chunk of trains that are not sorted holds the rows of the whole plan, for spike times and for binned spikes. A tensor of 64 bits, of integers and of 32 bits gives rows of 32 bits on both routes, with and without the offset of the windows, and a call on a tensor of 64 bits trains. `tests/test_signals.py`: a record gives the same numbers for a list and for an array of samples and of time stamps, with two signals, with `pairwise=True` on a continuous and on a categorical record and in the rows of `create_dataset`. Each test fails on the code before the step.

**Pages.** `reference/TESTING.md` names the three tests in the rows of the two files.

**Numbers.** A rigorous call on spike trains that are not sorted returns what it returns for the sorted trains. No other number changes.

**Done when.** The three tests pass. The two records of calls are the same before and after the step.

**As executed.** Item 1. The call of R1, `nmi.mi(nmi.Spikes(x), nmi.Spikes(x), window_size=1.0, estimator=nmi.Estimator('ksg'), rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]))`, returns 1.1096 bits for the sorted trains and for the same trains in a random order. Before the step the second call returned 1.1424 bits. The cut of the rows 20 to 59 holds 580 spikes for both orders, where it held 206 for the random order.

Item 2. `nmi.mi(a, a.clone(), window_size=4)` on a tensor of `torch.float64` trains. A tensor of `torch.int64` gives rows of `torch.float32`, where it gave rows of `torch.int64`.

Item 3. The session ran the 41 calls of `established/audit_before_release_probes/lists_and_arrays_of_a_record.py` on the code before and after the change (lists, arrays and tensors of samples, of labels and of time stamps, with two signals, with pairs, in a function over time and in `create_dataset`). Eight calls differ. Seven stopped before and now return what the array returns: three calls with `pairwise` on a list of samples or of labels, and four calls with a column of time stamps as a list. The eighth is a list of labels of text. It is refused as before, now with the message of the array ("`x` must contain numeric data and holds type <U1"), because the list is read as the array. `reference/USING.md:360` says "Text labels are refused". A tuple of samples is refused as before.

Item 4 is not made. The count of `max_events_in_window` takes two spikes that lie exactly one window apart as spikes of one window. A count over a half-open window gives the slot back. The session measured both counts on 168 regular trains (spikes every 1, 0.1, 0.25, 0.01, 1/3, 0.3 and 0.07 s from four start times, windows of 1 to 10 spikes), against the fullest window that the reader of the library fills at 205 phases of the windows. The count of today is never too small. It has one slot too many in 93 trains. The half-open count is one slot too small in 6 trains. In each of them a window starts exactly one edge tolerance after a spike, and the rounding of the end of the window lets the spike one window later in. A window that holds more spikes than slots drops a spike without a message. Decision 2 of `CLAUDE.md` says that the library says so when it loses samples. The count therefore stays, and the point goes to the owner with the points of R8 and R12.

The whole suite passes after the step (3799 passed, 2 skipped). The records of `established/rules_as_checks.py` and of `established/wider_record_of_calls.py` are the same before and after the step in all 638 and all 142 calls.

*Correction of 25 Dec 2026, after the review.* The sentence "No other number changes" of **Numbers** is wrong. The step changed the result of four kinds of call that this record does not name. `established/audit_before_release_probes/findings_of_the_review_of_the_first_fixes.py` gives each of them on the code of the audit and on the code of this step.

- A record whose samples are a list returns other numbers in `dimensionality()`. `nmi.dimensionality(nmi.Continuous(samples.tolist()), window_size=4, embedding_dims=[2], n_restarts=1)` on 200 samples of 4 channels returned a table of ten rows. It returns the six rows of the array with the values of the array. This follows from item 3.
- A tensor of 64 bits stopped the same call with "RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float". It returns the rows of the array. This follows from item 2.
- Three kinds of array stopped `nmi.mi(x, y, window_size=2)` with an error of torch and run: an array that is read from the last sample to the first (`x[::-1]`), an array of big-endian floats and an array of long doubles. The last two return the 2.3441 bits of the array.
- `nmi.transfer_entropy(source=nmi.Continuous([[]] * 200), ...)` has a record of 200 samples without a channel. It returned 0.0 bits. It is refused with "`source` holds no data."

`create_dataset()` on a continuous record of text stopped with a TypeError of torch and stops with a ValueError of numpy (entry R129). The step did not reach the extent of spike trains that are not sorted. The step F-70 repairs it.

### F-67 A call checks every signal, reads every form of a number and judges a grid by its configurations

**Why.** The entries R10, R11 and R13 to R18 of this file.

1. *R10.* A transform gives its values the type of the input. The transformed values of a tensor of integers are therefore cut to whole numbers, and no message says so.
2. *R11.* The checks of one stream run on the first two signals of a call. The third signal skips them, so a faulty third signal stops with an error of Python or runs.
3. *R13.* The check of a grid judges no key of `nmi.Split`. It reads the estimator that the call fixes in place of the estimator of each configuration.
4. *R14.* The warning about settings without effect reads the fixed groups and not the grid.
5. *R15.* Two checks decide whether the values of a signal are numbers. They disagree on bools and on objects that are numbers, so a bool array runs as rows built already and is refused under a window.
6. *R16.* `nmi.set_verbosity(True)` sets the level of errors, because a bool is read as the number 1 or 0.
7. *R17.* A key of `sweep_grid` that is an argument of the function is refused with the offer of a list. For `stride`, `both_directions` and `spec` the list is refused as well.
8. *R18.* `nmi.custom_quantity(array, spec)` stops with an error of Python.

**Rule.** For item 1, `reference/USING.md:515` says "The channel transforms (`'std'`, `'zca'`, `'pca'`, `'copula'`) are invertible, so every quantity keeps its value". An array of integers and a tensor of floats follow the sentence. A tensor of integers is the form that does not.

For item 2, principle 5 of `README.md` asks that a message "says what the call received and what the library needs". The first two signals of a call get such a message. The sixth rule of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault". Two sentences of `reference/USING.md` cover two of the cases. Line 254 says "Plain arrays passed on their own are series of shape `(n_samples, n_channels)`". Line 360 says "Text labels are refused".

For items 3 and 4, `reference/USING.md:702` says that a grid accepts "any setting of `Model`, `Training`, `Split` or `Estimator`". Line 709 names among the keys that the grid refuses "a setting that nothing in the call reads, such as `embedding_dim` under the concat critic". Line 711 says "A fixed setting that nothing reads is ignored with a warning instead. Each configuration of a grid computes what a separate call with its settings computes".

For item 5, principle 1 says "Each concept is defined in one place, and every other place reads it from there". Principle 2 lets the library refuse a call "only when it cannot give it a meaningful answer". A call reads a bool array as rows built already, so it can read the same values under a window.

For item 6, the one check of a value says "A bool is no number" (`places._is_number`). The docstring of `set_verbosity` takes "an integer from 0 (``'critical'``) to 4 (``'debug'``)".

For items 7 and 8, principle 5 applies as for item 2. `reference/USING.md:702` says that a function of a quantity over time sweeps a parameter of the quantity "when it is given a list, as in `transfer_entropy(source=x, target=y, history_window=[2, 4])`". Line 284 shows the form of the signals of `custom_quantity()`, `nmi.custom_quantity({'x': x, 'y': y}, spec, stride=1)`.

**Change.**
1. `_like` of `transforms.py` gives the transformed values the dtype of the input when that is a type of floats. The values of a tensor of integers or of bools stay the floats that the transform returns.
2. `DataValidator` of `validation.py` takes every further stream of a call as `others` and runs the checks of one stream on each. `_prepare` of `engine.py` passes each stream under the word of the call for its signal. The first signal of a custom quantity has the name of its key.
3. One function gives the groups and the estimator of each configuration of a grid, `_configurations` of `validation.py`. `check_grid` builds the configurations with it. It judges the keys of `nmi.Split` as it judges the keys of the other groups. It asks `_unread_settings` with the estimator of each configuration.
4. `warn_ineffective_settings` asks `_unread_settings` at each configuration and lists a fixed setting that no configuration reads. A call whose grid has no key of a group and no key `estimator` takes the path of a call without a grid.
5. One function says whether the values of an array read as numbers, `holds_numbers` of `validation.py`. `check_signal` and `DataValidator._validate_type` call it. A tensor of bools counts as numbers as well.
6. `set_verbosity` refuses a bool with the text of an unknown level.
7. `takes_a_list` of `analysis/quantity.py` says whether an argument of a quantity takes a list. `resolve_quantity` and the refusal of `_call_quantity` read it. The refusal offers the list for a window. For every other argument it says that the argument takes one value.
8. `_signals_by_name` of `quantities.py` reads the signals of `custom_quantity()`. It refuses a value that is no dict of signals and a dict without a signal.

**Tests.** `tests/test_preprocessing.py`: a tensor of integers, of bools or of floats takes the transformed values of the array under each channel transform. `tests/test_wrong_values.py`: the third signal of `conditional_mi()`, of `interaction_information()` and of `conditional_transfer_entropy()` is refused as the first two are. Each signal of a custom quantity is refused under its key. Bools and objects that are numbers give the estimate of the same values as floats. `tests/test_settings_not_read.py`: beside a grid, a fixed setting that one configuration reads warns about nothing and a fixed setting that no configuration reads is named. A key of the grid that no configuration reads is refused with the reason. A key that one configuration reads runs. `tests/test_repeated_messages.py`: `set_verbosity` refuses a bool and keeps the level. `tests/test_quantities_sweep.py`: the refusal of a key that is an argument of the function, for a window and for an argument of one value. `tests/test_texts_that_say_what_is_so.py`: the refusals of `custom_quantity()`. Each test fails on the code before the step. `tests/test_grid_contract.py` ran the keys `n_test_blocks` and `split_gap_fraction` in a grid under the random split. No configuration reads them there. The two keys now run under the blocked split.

**Pages.** `reference/MESSAGES.md` says in the entry of the warning about settings without effect how a call with a grid reads a fixed setting. `reference/TESTING.md` names the new tests in the rows of the six files.

**Numbers.** A call on a tensor of integers with a transform returns what it returns for the array. No other call returns another number. Some calls that ran are refused, and some calls that were refused run. **As executed** names each kind.

**Done when.** The new tests pass. The two records of calls are the same before and after the step.

**As executed.** The session ran the scripts of the step in `established/audit_before_release_probes/` on the code before the step and on the code after it. Each paragraph names its script and says which lines of its output differ.

Item 1 (`transform_of_a_tensor.py`, 25 of 68 lines differ). Every line that differs is a tensor of `torch.int64`, of `torch.int32` or of `torch.bool`, as a series or as rows built already. Counts of shape (3000, 2) and a second signal of counts give 0.7534 bits with the Gaussian estimator as arrays, without a transform and with `channel_transform='std'`. They give 0.7476 bits with `'copula'` and 0.7475 bits with `time_transform='ar'`. As tensors of `torch.int64` they gave 0.4623, 0.4039 and 0.6498 bits with the three transforms. They now give the numbers of the arrays. A tensor of `torch.float64` beside a second signal of `torch.int64` gave 0.4973, 0.4929 and 0.7050 bits, because the transform cut the second signal. It gives the numbers of the arrays as well. Arrays and tensors of floats give the same lines before and after.

Item 2 (`checks_of_the_third_signal.py`, 23 of 177 lines, and `third_signal_of_a_function_over_time.py`, 3 of 14 lines). The third signal is `given` of `conditional_mi()` and of `conditional_transfer_entropy()` and `w` of `interaction_information()`. Rows of one axis stopped with "IndexError tuple index out of range" and now stop with the message of the first two signals, "given holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D array." Text in a continuous record stopped with "could not convert string to float" and now stops with "`given` must contain numeric data and holds type <U1." Three kinds of call ran before and are refused now.

- Text labels in a categorical record of the third signal ran (0.6393 bits for `conditional_mi()` and -0.0576 bits for `interaction_information()`). They are refused as in the first two signals (`reference/USING.md:360`).
- A spike time below 0 in the third signal ran (0.2098 and -0.6483 bits on spike times, 0.1625, -1.8155 and 0.0000 bits on binned spikes). It stops the call as in the first two signals. The text is "given[0] contains negative spike times." R12 asks whether a spike time below 0 should stop a call. The answer of the owner then holds for every signal, because all of them pass one check.
- A plain array of one axis as `given` of `conditional_transfer_entropy()` ran as one channel (0.0047 bits, the value of the same samples as a column). It is refused as `source` and `target` refuse it (`reference/USING.md:254`). So is a third signal of one axis of `custom_quantity()` (0.0110 bits before).

A spike time below 0 in the first signal `a` of `custom_quantity({'a': ..., 'b': ..., 'c': ...}, spec)` stopped with "x[0] contains negative spike times." and now names `a`. In the signal `b` it ran (0.0002 bits) and now stops with "b[0] contains negative spike times." Six of the 23 lines belong to item 5.

Items 3 and 4 (`grid_and_the_settings_that_it_reads.py`, 23 of 50 calls differ, and `grid_and_the_settings_that_it_reads_edges.py`, 14 of 32 calls).

The check of the grid. A grid over `n_test_blocks` or `split_gap_fraction` under the random split, a grid over `train_fraction` or `split_method` with `Estimator('ksg')` and a grid over `train_fraction` beside custom indices ran and gave one number for every configuration. They are refused with the reason that the warning gives for the fixed setting, as in "sweep_grid varies 'n_test_blocks', but nothing in this call reads Split(n_test_blocks=...) (Split(split_method='blocked') only). Every configuration would give the same result. Remove 'n_test_blocks' from the grid." A grid over `embedding_dim`, `max_epochs` or `train_fraction` beside `'estimator': ['ksg']` ran and is refused. The same holds when the call fixes `Estimator('infonce')` and when the grid holds `['ksg', 'gaussian']`. `estimator=nmi.Estimator('ksg')` with `sweep_grid={'estimator': ['infonce'], 'embedding_dim': [8, 16]}` was refused and returns two rows. A grid in which one configuration reads the key runs as before, such as `{'estimator': ['ksg', 'infonce'], 'embedding_dim': [8, 16]}` and `{'split_method': ['blocked', 'random'], 'n_test_blocks': [3, 5]}` with four rows each. The calls of `conditional_mi()`, `transfer_entropy()` and `custom_quantity()`, a rigorous call and a call with a list of windows change in the same way. `grids_that_gave_one_number.py` ran the 17 grids that the step refuses on the code before the step. Each returned one number for every value of its key, as in 1.100249 bits twice for `{'train_fraction': [0.7, 0.9]}` with KSG.

The warning. A fixed setting that one configuration reads is no longer listed. The script has `Model(n_heads=2)` beside `'encoder': ['transformer']` and beside `['transformer', 'mlp']`, `Model(hidden_dim_head=8)` beside `'critic': ['hybrid']`, `Model(mi_weight=0.5)` beside `'use_variational': [True]` and `[True, False]`, and `Training(scheduler_params=...)` beside `'scheduler': ['step']`. A fixed setting that no configuration reads is listed where it was not. The script has `Model(embedding_dim=8)` beside `'estimator': ['ksg']`, beside `['ksg', 'gaussian']` and beside `'critic': ['concat']`, `Split(n_test_blocks=3)` beside `'split_method': ['random']`, and `Evaluation(max_eval_rows=100)` and custom indices beside `'estimator': ['ksg']`. With `estimator=nmi.Estimator('ksg')` and `'estimator': ['infonce']` the warning listed the settings of the training as settings without effect. It now lists the fixed estimator alone. Where the configurations have different reasons, the warning gives the reason of the first configuration and the refusal of a key gives the reason of the last one. One line differs in a call that is refused before and after. A wrong name of an encoder in the grid beside `Model(n_heads=2)` no longer warns about `n_heads` before the refusal of the name.

`warning_with_and_without_a_grid.py` compares the two paths of the warning on 2288 random sets of fixed settings. A grid of one configuration that changes nothing lists the same settings with the same reasons as the call without the grid in every case.

Item 5 (`values_that_read_as_numbers.py`, 12 of 112 lines differ). A bool array, a bool tensor, a list of bools and an array of objects that are floats were refused in a record under a window. The text was "x must contain numeric data and holds type bool." They run now. With KSG the bools give 1.4236 bits in a continuous record and 0.3898 bits in a categorical one, in each of the three forms. The objects give the 2.6029 and 0.0936 bits of the array of floats. The other four lines belong to item 2.

Item 6. `nmi.set_verbosity(True)`, `nmi.set_verbosity(False)` and `nmi.set_verbosity(np.bool_(True))` stop with "Invalid verbosity level: True. Expected an integer from 0 to 4 or one of ['critical', 'error', 'warning', 'info', 'debug']." The level of the logger stays.

Item 7 (`grid_key_that_is_an_argument.py`, 5 of 24 lines differ). `sweep_grid={'stride': [1, 2]}` of `transfer_entropy()`, of `custom_quantity()` and of `active_information_storage()`, `{'both_directions': [...]}` and `{'spec': [...]}` stop with the new text, as in "transfer_entropy() takes 'stride' as its own argument. The argument takes one value, so leave 'stride' out of sweep_grid and make one call for each value." A key that is a window keeps "Pass the values as history_window=[...] and leave 'history_window' out of sweep_grid." The list runs with two rows.

Item 8 (`data_of_a_custom_quantity.py`, 13 of 29 lines differ). Ten forms of `data` stop with the form that the function takes. An array of two columns, of four columns and of one axis, a tensor, a list and a tuple of two arrays, a record, a string and a number get "custom_quantity() takes `data` as a dict of the signals of the call by name, as in {'x': x, 'y': y}. It is of the type ndarray." An empty dict gets the same form with "It holds no signal." Before the step an array of two columns was read as pairs of a name and a signal. A dict, a dict of records and pairs of a name and a signal run as before (0.0114 bits). The other three lines belong to item 2.

The session met two faults of messages that the step leaves as they are. `sweep_grid={'pairwise': [True]}` of `mi()` stops with "sweep_grid of mi() takes no key `pairwise`. Did you mean `pairwise`?". The hint offers the name that the call wrote. The checks of `DataValidator` name a signal with backticks in one text ("`given` must contain numeric data") and without them in the others ("given holds the rows of the call as given"). Both belong to the entries on messages.

The whole suite passes after the step (3861 passed, 2 skipped). The records of `established/rules_as_checks.py` and of `established/wider_record_of_calls.py` are the same before and after the step in all 638 and all 142 calls.

*Correction of 25 Dec 2026, after the review.* Three statements of this record were wrong or incomplete.

- Item 4 lost a warning. A fixed filter of the held-out curve beside `Evaluation(custom_smoothing_fn=...)` got no warning in a call with a grid over a setting of a group or over the estimator. `warning_with_and_without_a_grid.py` did not see the fault. Its 2288 sets hold 43 of the 100 settings of the five groups and neither the two filters nor the function.
- Item 5 let text among objects count as numbers. `holds_numbers` asked numpy to convert the objects, and numpy converts the text `'10'`. The labels `'1'`, `'2'` and `'10'` in an array of objects ran under a window. Before the step the library refused them there. The sentence of item 2 on text labels in the third signal held for an array of text and not for an array of objects.
- Item 5 says that objects that are numbers run. They run in the functions that cut a window. A function over time stops on them with an error of torch, before the step and after it (entry R127).

The step F-70 repairs the first two.

### F-68 The test of the start method of a pool holds on every supported Python

**Why.** The owner reported on 25 Dec 2026 that three jobs of GitHub failed on the push of `c263679`. The three are the tests on Python 3.11, the tests on Python 3.12 and the tests at the dependency floors. The job of the dependency floors runs on Python 3.11 as well. The tests on Python 3.13, the guards on the tree of `main` and the job of the archives passed. The run of `f2a49a2` of 10 Dec 2026 had passed in every job. The step F-23 added the test `test_a_pool_leaves_the_start_method_and_the_temporary_folder_of_the_process` to `tests/test_parallel.py` after that run, in the commit `fe91f9a`. The test asserts that a process that chose no start method has none after a pool of workers. Python 3.13 keeps that state. Python 3.11 and Python 3.12 do not keep it.

**Rule.** `reference/USING.md:20` says "NeuralMI needs Python 3.11 or newer". `reference/TESTING.md:34` says "CI runs the suite with the latest release of every dependency on Python 3.11, 3.12 and 3.13." The suite therefore has to pass on each of the three versions. The rule that the test guards is decision 1 of `CLAUDE.md`, "The library does not decide for the user". The step F-23 applied it to the start method. Its paragraph "As executed" says "`parallel.py` sets no start method and no `TMPDIR`".

**Change.** The test has two cases. In the first case the script of the test chooses a start method other than `spawn` before it opens the pool. The test asserts that the choice stays. In the second case the script chooses none. The test then accepts a process without a start method and a process with the default of the platform, because the standard library of Python 3.11 and of Python 3.12 fixes that default when a process starts a spawned worker. Both cases assert that `TMPDIR` is the same before and after the pool. No file of the package changes.

**Tests.** `tests/test_parallel.py::test_a_pool_leaves_the_start_method_and_the_temporary_folder_of_the_process` with the cases `None` and `fork`.

**Pages.** The row of `test_parallel.py` in `reference/TESTING.md` names what the test now asserts.

**Numbers.** None. The step changes a test.

**Done when.** The test passes under Python 3.11 and under Python 3.13. It fails when `worker_pool` forces a start method and when `worker_pool` sets `TMPDIR`. The three jobs of GitHub pass on the next push of the branch.

**As executed.** The cause is one line of the standard library. `multiprocessing/spawn.py:187` builds the data that a spawned worker gets from its parent. In Python 3.11 and in Python 3.12 the line reads `start_method=get_start_method()`. That call fixes the default of the platform as the start method of a process that has chosen none. In Python 3.13 the line reads `start_method=get_start_method(allow_none=True)` and fixes nothing. The session read the line in the installed Python 3.11.13 and 3.13.18 and in the branches `3.11`, `3.12` and `3.13` of the repository of CPython. In Python 3.11 and 3.12 the default of the platform is `fork` on Linux and `spawn` on macOS (`multiprocessing/context.py`). The jobs of GitHub run on Linux, so the old test would see no start method before the pool and `fork` after it there.

`start_method_of_a_pool.py` of `established/audit_before_release_probes/` opens a pool in a fresh process for each of four choices of the script (none, `fork`, `forkserver` and `spawn`). It does so once with `worker_pool` and once with a pool of the standard library that has a spawn context. On Python 3.11.13 and on Python 3.13.18 the two pools leave the same start method in every case. A chosen method stays. A script without a choice has `spawn` after the pool on Python 3.11.13 and no start method on Python 3.13.18, both on macOS. `TMPDIR` stays in all 16 cases. On Python 3.11.13 a script without a choice that calls `multiprocessing.set_start_method('fork')` after the pool gets "RuntimeError: context has already been set" after either pool. On Python 3.13.18 that call is accepted. `parallel.py` sets no start method in either case, as the paragraph "As executed" of F-23 says, so the step leaves the library as it is.

The new test passes under both versions. With `mp.set_start_method('spawn', force=True)` written into `worker_pool`, the case `fork` fails under both versions. The case without a choice passes there, because `spawn` is the default of macOS. With `os.environ['TMPDIR'] = '/tmp'` written into `worker_pool`, both cases fail under both versions. The session took both lines out again.

The whole suite passes under Python 3.11.13 with the working tree first on the path of every process (3796 passed, 68 skipped, none failed). That installation has torch 2.12.0.dev20260325, numpy 2.3.5, scipy 1.16.0, pandas 3.0.1 and scikit-learn 1.7.2. 66 of the skipped tests are the cases of the snapshot of numbers. The snapshot holds the numbers of Python 3.13.18 and of torch 2.15.0 and skips on another installation. The other two tests skip on Python 3.13 as well. Before the step the old test was the only failure of the same run.

The session could not check three things. The logs of the jobs of GitHub need a sign-in of the owner, so the session did not read which test failed there. The machine has no Python 3.12. It has no installation at the dependency floors. A second failure in one of the three jobs can therefore not be ruled out before the next push.

### F-69 The check of a grid reads every configuration of a large grid

**Why.** The session found the fault on 25 Dec 2026 when it read the step F-67 again. `_configurations` of `validation.py` gave the first 1024 configurations of a grid and no more. `check_grid` had this bound before the step F-67 (commit `595ce86`). No page and no step of the plan names it. F-67 moved the bound into `_configurations`, so the warning about settings without effect got it as well. A grid of more than 1024 configurations is refused for a key that only a later configuration reads. A fixed setting that only a later configuration reads is listed in the warning.

**Rule.** `reference/USING.md:709` names among the keys that a grid refuses "a setting that nothing in the call reads". Line 711 says "A fixed setting that nothing reads is ignored with a warning instead. Each configuration of a grid computes what a separate call with its settings computes". Principle 2 of `README.md` says that the library "refuses a call only when it cannot give it a meaningful answer". None of these sentences has a limit on the number of configurations.

**Change.** `_configurations` gives every configuration of the grid, one after the other. `check_grid` ends at the first configuration after which each key of the grid has been read by a configuration. `warn_ineffective_settings` ends when no written setting is left that no configuration has read. Both read every configuration only for a key or a setting that no configuration reads.

**Tests.** `tests/test_settings_not_read.py`, class `TestAGridOfManyConfigurations`. Three grids of 2176 configurations are accepted. In each of them the first 1088 configurations do not read a key and the last 1088 read it. A grid of 1088 configurations in which none reads the key is refused. The warning names a fixed setting that no configuration of 1088 reads. It names nothing when the last 1088 of 2176 configurations read the setting. The tests call the two checks themselves, so they train nothing. Four of the six tests fail on the code before the step.

**Pages.** `reference/TESTING.md` names the tests in the row of the file. No page states the bound, so no other page changes.

**Numbers.** None. A grid of more than 1024 configurations can run where it was refused. It can lose a warning that was wrong.

**Done when.** The six tests pass. The three scripts of the grid of F-67 print what they printed before the step. The two records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/grid_of_many_configurations.py` asks the two checks about twelve grids. Its docstring holds the output on the code before the step and after it. Five lines differ.

- `{'critic': ['concat', 'separable'], 'embedding_dim': [8, 16]}` with 544 configurations of `hidden_dim` and `learning_rate` behind it has 2176 configurations. It stopped with "sweep_grid varies 'embedding_dim', but nothing in this call reads Model(embedding_dim=...)". It is accepted. The same keys with `critic` last and the grid with `['separable', 'concat']` were accepted before and are accepted now.
- `{'split_method': ['random', 'blocked'], 'n_test_blocks': [3, 5]}` and `{'estimator': ['ksg', 'infonce'], 'embedding_dim': [8, 16]}` before the same 544 configurations were refused and are accepted.
- `Model(n_heads=2)` beside `{'encoder': ['mlp', 'transformer'], ...}` and `Split(n_test_blocks=3)` beside `{'split_method': ['random', 'blocked'], ...}`, each with 2176 configurations, were listed in the warning and are not listed.

A grid in which no configuration reads the key is refused as before, and the warning lists a fixed setting that no configuration reads as before. The check reads such a grid in full. It takes 2.9 s for a grid of 100000 configurations and 1.5 s for the warning on a grid of 50000 configurations, on the owner's machine. The other grids of the script take 0.04 s at most.

The three scripts of the grid of F-67 (`grid_and_the_settings_that_it_reads.py`, `grid_and_the_settings_that_it_reads_edges.py` and `warning_with_and_without_a_grid.py`) print the same 168 lines on the code before the step and after it. The whole suite passes after the step (3868 passed, 2 skipped). The records of `established/rules_as_checks.py` and of `established/wider_record_of_calls.py` are the same before and after the step in all 638 and all 142 calls.

### The review of the steps F-66, F-67 and F-69

Two readers on a small model (sonnet) reviewed the first steps of fixes on 25 Dec 2026. The session asked for the review because these steps change how a call reads its data and which calls it refuses. One reader had the step F-66. The other had the steps F-67 and F-69. A reader had one job, read only and reported once. Each reader wrote scripts that run the same calls on the code of the audit (commit `c263679`) and on the code after the step F-69 (commit `3313962`). Each looked for a call whose result differs and that the record of a step does not name.

The session ran every finding below itself before it used it. The review has three results.

1. Three faults are repaired by the step F-70 below. Two of them came with the step F-67. The third is older, and the step F-66 did not reach it.
2. Statements of the records of F-66 and of F-67 were wrong. A paragraph *Correction* at the end of each record names them.
3. Six findings wait. The entries R126 to R131 below describe them. Their calls are in `established/audit_before_release_probes/findings_of_the_review_of_the_first_fixes.py`. Its docstring holds the output on the code after the step F-70 and the lines that the code of the audit and the code of the step F-66 printed in another way.

The readers reported that the other statements of the three records held in their calls. Spike trains in a random order and in descending order returned what the sorted trains return in every call but the two of F-70. Tensors of floats, of integers and of bools returned what the array returns. So did lists of samples, of time stamps and of labels in a record. The verdicts of the grid and of the warning, the names of the signals in the messages, the transforms of a tensor, `set_verbosity()` and the forms of `data` of `custom_quantity()` were as the record of F-67 says. This paragraph is the report of the readers. The session checked the findings and did not run the calls that held a second time.

The calls of the entries below use 300 samples of two channels `a`, a second signal `b` of the same shape and the Gaussian estimator, unless an entry names other data.

R126. *A plain list as a signal is read in three ways.* The pages say how a call reads a plain array (`USING.md:254` and `USING.md:342`). No sentence says how a call reads a plain list that stands in no record. `nmi.mi(a.tolist(), b)` takes the list as rows built already and returns the 1.1478 bits of the array. `nmi.mi(a.tolist(), b, window_size=2)` takes the list as rows built already as well and stops with "A signal given as rows built already cannot share a call with a signal that a window cuts. The signal `x` is built already." The array is a continuous signal under a window and gives 2.3441 bits. `nmi.transfer_entropy(source=a.tolist(), target=b, history_window=2)` takes the list as spike times and stops with "Raw spike times were passed to a quantity that indexes by integer time offset." The array gives 0.0189 bits. A list of 300 numbers stops `nmi.mi()` and the signal `given` of `nmi.conditional_mi()` with "IndexError: tuple index out of range" (`analysis/task.py:215`). The same list runs as one channel as `source` of `transfer_entropy()`, as `given` of `conditional_transfer_entropy()` and as a signal of `custom_quantity()` (0.0105, 0.0158 and 0.0099 bits, the values of the column). The array of one axis is refused in all five calls with the message of the library. `nmi.mi([['1'], ['2'], ['10']] * 100, b)` runs and returns 0.0016 bits. The array of the same text is refused with "`x` must contain numeric data and holds type <U2." A transform of `Preprocessing` skips a plain list as well. `nmi.mi(x ** 3, y, estimator=nmi.Estimator('gaussian'), preprocessing=nmi.Preprocessing(channel_transform='copula'))` gives 1.1186 bits for the array and 0.4885 bits for `(x ** 3).tolist()` on 400 rows. The call warns that it leaves the list as it is. The reading decides which samples a call reads, and no written sentence covers it. The point waits for the owner (point 12 of the part "The points that wait for the owner").

R127. *An array of numbers that torch does not take as it is stops a call with an error of torch.* `as_tensor` gives the data of a function over time to `torch.as_tensor` (`data/arrays.py:117`). `nmi.transfer_entropy()` therefore stops on an array of objects that are numbers ("TypeError: can't convert np.ndarray of type numpy.object_"), on an array of big-endian floats ("given numpy array has byte order different from the native byte order"), on an array of long doubles and on an array that is read from the last sample to the first, as in `a[::-1]` ("At least one stride in the given numpy array is negative"). `nmi.mi()` reads each of the four as rows built already and under a window. `float_tensor` (`data/arrays.py:96`) has the last case for one type. An array of floats of 32 bits that is read from the last sample to the first stops `nmi.mi()` with the same error of torch, as rows built already and under a window. A copy of that array runs in the three calls (1.1478, 2.3622 and 0.0174 bits). The rule is rule 6 of the audit rules: the other forms of the same numbers run. Principle 5 of `README.md` asks for a message that "says what the call received and what the library needs".

R128. *A tensor that requires grad, a tensor of `bfloat16` and a list of tensors as labels stop a call with an error of Python or of torch.* A tensor that requires grad stops as the spike times of `nmi.Spikes` (`data/plan.py:323`) and as the `timestamps` of `nmi.Continuous` (`data/grid.py:103`) with "RuntimeError: Can't call numpy() on Tensor that requires grad." The same tensor as the samples of a continuous record runs and gives the 2.3441 bits of the array. A tensor of `torch.bfloat16` as samples stops with "TypeError: iteration over a 0-d tensor" (`not_finite`, `data/arrays.py:58`), as rows built already and under a window. As spike times it stops with "TypeError: Got unsupported ScalarType BFloat16". A tensor of `torch.float16` runs (1.1478 and 2.3441 bits). `nmi.Categorical(list(torch.from_numpy(labels)))` is a list of tensors of one number each. It stops with "TypeError: len() of a 0-d tensor" (`data/plan.py:160`). The list of the numbers runs (0.0688 bits). The rule is the one of R127.

R129. *`create_dataset` builds rows from text labels.* `create_dataset(nmi.Categorical(words), window_size=4)` on the labels `'a'`, `'b'` and `'c'` builds 74 rows. `nmi.mi()` refuses the same record with "`x` must contain numeric data and holds type <U1." `USING.md:360` says "Text labels are refused". `create_dataset(nmi.Continuous(words), window_size=4)` stops with "ValueError: could not convert string to float: np.str_('b')", an error of numpy. R12 is the same point for spike times below 0: `create_dataset` does not run the checks of a call. The entry waits with R12.

R130. *The refusal of a signal of one axis offers `window_size` in a function over time.* `nmi.transfer_entropy(source=c, target=b, history_window=2)` on an array of one axis `c` stops with "source holds the rows of the call as given, of shape (samples, channels) or (samples, channels, window). It is a 1-D array. The rows of one channel are the column data[:, None], and window_size=... cuts a signal of one channel into rows." The same call with `window_size=2` stops with "transfer_entropy() takes no `window_size`." `USING.md:254` calls the plain array of a function over time a series of shape `(n_samples, n_channels)`. The text is older than the step F-67. That step made it reach the third signal. The rule is principle 5: a message "says what the call received and what the library needs".

R131. *Two texts that the step F-67 met.* `sweep_grid={'pairwise': [True]}` of `mi()` stops with "sweep_grid of mi() takes no key `pairwise`. Did you mean `pairwise`?". The hint offers the name that the call wrote. The checks of `DataValidator` name a signal with backticks in one text ("`given` must contain numeric data") and without them in the others ("given holds the rows of the call as given"). The record of F-67 describes both. They have a number here so that the batch of the messages holds them.

### F-70 A grid keeps the warning of a filter beside a smoothing function, text among objects is refused and the permutation test reads spike trains in any order

**Why.** The review above found three faults that a written rule settles.

1. *The smoothing function of the caller beside the two filters.* `Evaluation(custom_smoothing_fn=...)` takes a function of the caller that smooths the held-out curve. The function replaces the two filters of the curve, `curve_smoothing_sigma` and `curve_median_window`. The path of a grid asks `_unread_settings` of `validation.py` about a set of names. `_unread_settings` judged the two filters by whether `custom_smoothing_fn` was in that set. It did not read the function of the configuration. The step F-67 took the warning of a call with a grid over this path, so a fixed filter beside the function lost its warning in such a call. The check of a grid has the same fault since before the audit. A grid over a filter beside a fixed function ran. A grid over a filter and over the function with the value `None` was refused, although the configurations without the function read the filter.
2. *Text among objects.* The step F-67 made `holds_numbers` the one check of whether the values of an array read as numbers. The function took an array of objects as numbers when numpy could convert it to floats. numpy converts text that spells a number, such as `'10'`. Text among objects therefore ran under a window. Before the step the library refused every array of objects there.
3. *The extent of spike trains that are not sorted.* `spike_population_extent` of `data/processors/spikes.py` gives the earliest and the latest spike of a spike signal. It read the first and the last time of each train. In a train that is not sorted these are other times. The permutation test moves X within this extent. The line of the log about the stretch of time that every signal covers prints it. The fault is older than the audit. The step F-66 sorted the trains in the cut of a plan and did not reach this function.

**Rule.** For item 1, `reference/PARAMETERS.md:202` says of `custom_smoothing_fn` that "`curve_median_window` and `curve_smoothing_sigma` beside it warn that they have no effect". The sentence has no exception for a call with a grid. `reference/USING.md:709` names among the keys that a grid refuses "a setting that nothing in the call reads". Line 711 says "A fixed setting that nothing reads is ignored with a warning instead. Each configuration of a grid computes what a separate call with its settings computes".

For item 2, `reference/USING.md:360` says "Text labels are refused". The message of the check says that a signal "must contain numeric data". An array of text is refused in every form of a signal. Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault".

For item 3, the docstring of `spike_population_extent` says "``t_start`` is the earliest spike of any neuron". Without a `duration` it gives the end as "the latest spike of any neuron". `reference/MESSAGES.md:396` says "The library sorts the spike times automatically, so the message is harmless". `reference/USING.md:674` says of the circular shift "The offset is at least 10% of the length of the recording away from zero, so that no trial leaves X nearly aligned".

**Change.**
1. `_unread_settings` reads `custom_smoothing_fn` from the configuration and lists the filters that it was asked about when the function is set. Every other setting that decides whether a call reads another one is already read from the configuration: the estimator, `custom_critic`, `use_variational`, the critic of the head, `use_decoder`, the settings of the rotation, the split and `scheduler`.
2. `holds_numbers` takes an array of objects as numbers when each object is a number, a bool or `None`. `None` among numbers reads as NaN, as before the step.
3. `spike_population_extent` reads the smallest and the largest time of each train.

**Tests.** The step adds 18 cases. `tests/test_settings_not_read.py`: a fixed filter beside the function is named beside a grid over `hidden_dim` and beside a grid over the estimator. A fixed filter is named beside a grid over two functions and warns about nothing beside a grid over the function and `None`. A grid over a filter beside a fixed function is refused with the reason, and so is a grid over a filter and over two functions. A grid over a filter and over the function with `None` runs with four rows. The class `TestTheWarningWithAndWithoutAGrid` draws the fixed settings of 4000 calls from the settings of the five groups. It draws from all 100 of them but `max_epochs`, the key of its grid. The warning of each call has the same text with a grid that changes nothing as without the grid. `tests/test_wrong_values.py`: text among objects is refused in five forms of a signal, and objects that are numbers give the estimate of the floats. `tests/test_permutation.py`: spike trains in a random order and in descending order have the extent of the sorted trains. They get the estimate, the null and the p-value of the sorted trains, for both shuffles, as spike times and as binned spikes. `tests/test_rows_left_out.py`: the line of the log gives the stretch of the sorted trains for trains in any order. 15 of the 18 cases fail on the code before the step. The other three are cases that the step must leave as they are: the filter beside a grid over the function and `None`, the refusal of a grid over a filter and over two functions, and the objects that are numbers.

**Pages.** `reference/TESTING.md` names the tests in the rows of the four files. No other page changes, because the pages state what the library does after the step.

**Numbers.** No estimate changes. The permutation test of spike trains that are not sorted returns the null and the p-value of the sorted trains. Two kinds of call that ran are refused: a signal with text among objects, and a grid over a filter beside a fixed smoothing function. One kind of call that was refused runs: a grid over a filter and over the function with `None`.

**Done when.** The 18 cases pass. The script of the step prints the lines of the sorted trains for the three orders. The earlier scripts print what they printed before the step. The two records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/what_two_readers_refuted.py` runs the calls of the three items. Its docstring holds the output on the code after the step and the lines that the code before the step (commit `3313962`) printed in another way. The script prints 109 lines before the step and 114 after it. 35 lines of the output before the step are printed in another way after it.

Item 1, the warning. The script runs `nmi.mi(a, b, evaluation=nmi.Evaluation(custom_smoothing_fn=f, curve_smoothing_sigma=2.0))` three times: without a grid, with `sweep_grid={'batch_size': [32, 64]}` and with `sweep_grid={'estimator': ['infonce', 'smile']}`. Three more calls have `curve_median_window=3` in place of the first filter. The two calls without a grid warn before the step and after it: "These settings have no effect in this call and are ignored: Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smoothing_fn=...) smooths the held-out curve in their place)." The four calls with a grid gave no warning before the step and give this warning after it. The code of the audit gave it in all six calls. `Evaluation(curve_smoothing_sigma=2.0)` beside `sweep_grid={'custom_smoothing_fn': [f, g]}` gave no warning before the step. It warns now, because both configurations have a function. Beside `{'custom_smoothing_fn': [None, f]}` the call warns about nothing before and after, because the configuration without the function reads the filter.

Item 1, the check of a grid. `sweep_grid={'curve_smoothing_sigma': [1.0, 2.0]}` and `sweep_grid={'curve_median_window': [1, 3]}` beside `Evaluation(custom_smoothing_fn=f)` ran with two rows, on the code of the audit as well. They stop with "sweep_grid varies 'curve_smoothing_sigma', but nothing in this call reads Evaluation(curve_smoothing_sigma=...) (Evaluation(custom_smoothing_fn=...) smooths the held-out curve in their place)." `sweep_grid={'curve_smoothing_sigma': [0.5, 2.0], 'custom_smoothing_fn': [None, f]}` stopped with this text, on the code of the audit as well. It runs with four rows. The same grid over two functions is refused before and after. A grid over `curve_smoothing_sigma` without a function runs with two rows before and after.

`established/audit_before_release_probes/warning_with_and_without_a_grid_every_setting.py` compares the two paths of the warning for every setting. It draws the fixed settings of 40000 calls from the 100 settings of the five groups. To each call it adds a grid of one configuration that sets one written setting, or the estimator, to the value that the call has anyway. Before the step 2662 calls list other settings with the grid than without it. Each of them differs on one or on both of the two filters. After the step no call differs. The earlier script of this comparison, `warning_with_and_without_a_grid.py`, holds 43 of the 100 settings and neither the filters nor the function.

Item 2. The script gives a call an array of objects in five forms: a categorical record under a window, a continuous record under a window, a plain array under a window, rows built already and the categorical third signal of `conditional_mi()`. The objects are the labels `'1'`, `'2'` and `'10'`, the bytes `b'1'`, `b'2'` and `b'3'`, the three texts `'1'`, `'1.0'` and `'01'`, or the mix of `0`, `'1'` and `2.0`. Before the step 18 of these 20 calls ran. The labels `'1'`, `'2'` and `'10'` gave 0.7756 bits as a categorical record and 0.3848 bits in the three forms that read them as the numbers 1, 2 and 10. The three texts `'1'`, `'1.0'` and `'01'` gave 0.7756 bits as three categories and 0.0 bits as the number 1. The mix stopped the two categorical forms with "TypeError: '<' not supported between instances of 'float' and 'str'". After the step all 20 calls stop with "`x` must contain numeric data and holds type object." or with the same text for `given`. An array of text is refused in the five forms before and after. Objects that are floats, ints, `decimal.Decimal`, `fractions.Fraction`, numpy floats or bools print the same lines before and after. `None` among floats is refused before and after with "`x` holds 99 values that are NaN or infinite, in channel 0."

On the code of the audit, the labels `'1'`, `'2'` and `'10'` among objects were refused in the three forms under a window. They ran as rows built already (0.3848 bits) and as the categorical third signal (0.0444 bits). The step refuses text among objects in these two forms as well. `reference/USING.md:360` and the refusal of an array of text cover them.

Item 3. The script builds four neurons of 150 spikes over 100 s for X and for Y. It gives a call the same trains sorted, in a random order and in descending order. The call is `nmi.mi(nmi.Spikes(x), nmi.Spikes(y), window_size=1.0, estimator=nmi.Estimator('ksg'), permutation=nmi.Permutation(n_permutations=20))`. The estimate is 0.4110 bits for each order, before the step and after it. The table gives the rest of the lines before the step.

| Order of the trains | Extent of X in seconds | p-value | First four values of the null in bits |
|---|---|---|---|
| sorted | (0.2442, 99.8275) | 0.0476 | 0.0385, 0.0727, 0.0, 0.0071 |
| random order | (19.9428, 81.5256) | 0.0476 | 0.0572, 0.0812, 0.0, 0.0 |
| descending | (99.642, 0.3195) | 1.0 | 0.411, 0.411, 0.411, 0.411 |

The extent of the trains in descending order ends before it starts. The two shuffles return the trains unmoved for an extent without a length, so every value of the null was the estimate. After the step the three orders print the line of the sorted trains. The block shuffle and the binned spikes (`bin_size=0.25`) showed the same before the step. The trains in descending order had a p-value of 1.0 in both. The sorted trains give 0.0476. At a lag of 0.5 s with 5 permutations the sorted trains give a p-value of 0.1667. The random order and the descending order gave 1.0 there before the step.

The line of the log. With the spikes of Y after 60 s removed, the call logs "The signals cover different stretches of time. The windows read the stretch from 0.244211 to 59.5723 that every signal covers, so they leave out 272 of the 600 spikes of `x` and 1 of the 328 spikes of `y`." for the sorted trains. Before the step the line said "from 25.9377 to 54.1465" for the random order and "from 99.642 to 0.319495" for the descending order. The counts of the spikes were the same. After the step the three orders log the line of the sorted trains. The call returns 0.5714 bits for each order, before the step and after it.

Twelve earlier scripts of `established/audit_before_release_probes/` print the same lines on the code before the step and after it: `grid_and_the_settings_that_it_reads.py`, `grid_and_the_settings_that_it_reads_edges.py`, `warning_with_and_without_a_grid.py`, `values_that_read_as_numbers.py`, `checks_of_the_third_signal.py`, `third_signal_of_a_function_over_time.py`, `lists_and_arrays_of_a_record.py`, `grids_that_gave_one_number.py`, `data_of_a_custom_quantity.py`, `transform_of_a_tensor.py`, `grid_key_that_is_an_argument.py` and `grid_of_many_configurations.py` without its times. Together they print 664 lines. The whole suite passes after the step (3886 passed, 2 skipped). The records of `established/rules_as_checks.py` and of `established/wider_record_of_calls.py` are the same before and after the step in all 638 and all 142 calls. The 1318 checks of `rules_as_checks.py` pass.

### F-71 The test of the initializer of a worker puts back the mark of a worker

**Why.** The session ran the whole suite under Python 3.11 on the commit of the step F-70 (`3f929ed`). Its script shares out the test files to eight processes. One test failed: `tests/test_parallel.py::test_a_worker_knows_that_it_is_one_and_uses_its_share_of_the_cores`, at its line `assert not parallel.in_worker()`. The cause is another test. `tests/test_signals.py::test_a_worker_starts_with_the_words_of_the_call` calls the initializer of a worker, `parallel._init_worker`, in the process of the tests. The initializer marks the process as a worker (`messages.enter_worker`). The test put back the words of the call, the threads and the levels of the log, but it left the mark. Every test that ran later in the same process ran as in a worker. Six places of the library read the mark: the collection of repeated messages (three places of `repeats.py`), the threads of a process (`parallel.py:41`), the runner (`analysis/runner.py:246`) and the search of KSG (`estimators/ksg.py:148`).

The fault does not depend on the version of Python. The two files fail in this order on Python 3.13 as well. The script shares out the test files by their size, largest first. Up to the step F-69 the two files ran in two processes. The step F-70 made other test files larger, so `test_signals.py` came into the process of `test_parallel.py` and ran before it. In the usual run of the suite pytest collects the files in the order of the alphabet, so `test_parallel.py` comes first.

**Rule.** The docstring of the test says "The test puts back what it changes in this process."

**Change.** The test reads the mark before it calls the initializer and puts it back in its `finally` block. It also asserts that the initializer set the mark. No file of the package changes.

**Tests.** `tests/test_signals.py::test_a_worker_starts_with_the_words_of_the_call`.

**Pages.** None.

**Numbers.** None. The step changes a test.

**Done when.** `tests/test_signals.py` and `tests/test_parallel.py` pass in one process in both orders. The whole suite passes under Python 3.11 with the files of the failed run in the same processes. It passes under Python 3.13 with the files of each process in the reverse order of the alphabet.

**As executed.** `python -m pytest -n0 tests/test_signals.py tests/test_parallel.py` on Python 3.13 gave 1 failed and 47 passed before the step. It gives 48 passed after it. The other order of the two files gives 48 passed before and after.

The whole suite passes under Python 3.11.13 with the files of the failed run in the same eight processes (3820 passed, 68 skipped). The same run on the commit of the step F-70 gave 1 failed, 3819 passed and 68 skipped. The whole suite also passes under Python 3.13.18 with the test files in eight processes, each in the reverse order of the alphabet (3886 passed, 2 skipped).

The reverse order is a check for other tests that depend on what an earlier test left behind. The usual run does not make this check. A run of `test_parallel.py`, `test_rows_left_out.py` and `test_signals.py` on four workers of pytest-xdist ran its 69 tests in the order of the collection on each worker. The check holds one other order of the files, so it does not show that no test depends on the order. Two other tests set the mark of a worker (`tests/test_device.py:50` and `tests/test_ksg.py:79`). Both use `monkeypatch.setattr`, and pytest puts the value back after such a test.

### F-72 The figures of a result write every estimate, read the keywords that their docstrings name and say why a call stops

**Why.** The entries R36 to R43 and finding 13 are faults of the figures of a result: `result.plot()`, `Results.compare()`, `result.animate()` and the public functions of `neural_mi/visualize/plot.py`. A written rule settles each of them. The eight items below keep their numbers through every paragraph of this step.

1. *The heatmap of the pairs (R36).* `_draw_matrix` of `visualize/figures.py` left the cells of the diagonal empty when the matrix was equal to its transpose. It read this from the values of the matrix. A list of pairs of two signals such as `pairwise=[(0, 0), (1, 1)]` gives a matrix that holds numbers on its diagonal only. The matrix is equal to its transpose, so the figure hid the two estimates. The matrix of a transfer entropy of one signal is not equal to its transpose, so the figure wrote "0.000" in the cells of its diagonal. The result holds no estimate there.
2. *`compare` and `show` (R37).* `_overlay_curves` called `plot_sweep_curve` without `show`. That function shows the figure by default. `Results.compare(results, show=False)` therefore ran `plt.show` once for each result.
3. *`compare` beside `plot` (R38).* `plot()` draws the band of a rigorous result over a swept key from the column `estimate_error`. `compare` read the column `estimate_std`. That column is NaN with one repeat. The curve of `compare` had no band. `compare` also drew one line through the rows of every pair of a result with pairs and one line through the rows of every embedding size of a result of `dimensionality()`.
4. *`title` and `figsize` (R39).* The docstring of `plot` names both keywords. The figure over the swept keys gave them to matplotlib. Matplotlib stopped the call. The figure of the rigorous correction did not read `title`.
5. *The values of a swept key (R40).* The line over one swept key gave the values of the key to matplotlib as the positions of its points. Values that are no numbers stopped the call there. The line also drew the values in the order of the grid. The heatmap and the bars sort them.
6. *A keyword that no figure reads (R41 and finding 13).* The figures of one configuration, `plot_rigorous_fit`, `plot_dimensionality_curve` and the overlays of training curves and of extrapolations took every keyword. They read the ones that they know and said nothing about the others.
7. *The iterations of t-SNE (R43).* `plot_embeddings(method='tsne')` passed the keyword `n_iter` on to t-SNE. The scikit-learn of `.venv` (1.9.1) takes the number of iterations as `max_iter`, so neither name ran.
8. *`animate` (R42).* The animation of a training dropped a panel whose name does not exist. It also dropped the two panels of the spectrum when the repeat holds no spectrum. It gave no message in both cases. `n_components` outside 2 and 3 stopped inside matplotlib or numpy. One label for each row of the data stopped the call, because the animation draws only the rows whose embeddings the run kept. The axes named a reduction that was not applied. A path that ends in `.mp4` stopped on a machine without ffmpeg, although `reference/MESSAGES.md` describes a warning and a GIF for this case.

**Rule.** For item 1, `reference/USING.md:999` says "`result.plot()` draws the figure of the analysis of the result" and names "the matrix for `pairwise`". `reference/USING.md:471` says "Without a second signal, the pairs are the pairs of the channels of X. Each pair is then estimated once and written to both halves of a matrix with a zero diagonal". The pairs of two signals have estimates on the diagonal of their matrix. The pairs of one signal have none there. A result says which of the two it holds. `produce_pairwise` of `analysis/pairwise.py` writes `n_channels` as one number for one signal and as two numbers for two signals.

For item 2, the docstring of `compare` names `show` among its keywords. `reference/USING.md:999` says "`show=False` leaves the figure open". Principle 3 of `plan/part2/README.md` says "A setting that is accepted is read."

For item 3, `reference/USING.md:1001` says "`Results.compare([r1, r2], labels=[...])` overlays results of one analysis: the training curves of `estimate` results, the curves of results over one swept key, and the extrapolations of rigorous results." The curve of a result over one swept key is the curve that `plot()` draws. `Results.plot` carries the comment "With the rigorous correction the error bars are the half-widths of the fits." The comment of `analysis/analyses.py:74` says of the figure of the pairs "Its figure is per configuration, never a curve over the swept keys." Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault".

For item 4, the docstring of `Results.plot` lists the keywords of the call: "``show``, ``units``, ``title``, ``figsize``, ``kind``, and anything the underlying plot function accepts." Principle 3 applies as in item 2.

For item 5, `reference/USING.md:999` says "A result over several configurations (a sweep or a lag scan) is drawn as MI against the swept keys: a line for one key, a heatmap for two and bars for more." The sentence has no exception for a key whose values are no numbers. `reference/PARAMETERS.md:126` gives `hidden_dim` "A list such as `[256, 1024, 256]`". The heatmap and the bars draw the values of a key in rising order, so rule 6 of `CLAUDE.md` gives the line the same order.

For item 6, principle 3 says "A setting that is accepted is read. A setting that the chosen path does not read produces a warning that names it." `kind` and `direction_band` are keywords of `plot()` that only some of its figures read. `reference/MESSAGES.md:349` says of any other name "A call that writes a name in a place that does not have it stops with a `TypeError`" and "One rule writes the message for every such place (`neural_mi/places.py`)". `animate()` already refuses a keyword that it does not take with this message.

For item 7, the list of the settings of t-SNE in `plot_embeddings` holds the number of iterations (`visualize/plot.py:589` at the commit `a483f36`), so the function passes that setting on. Principle 3 applies as in item 2.

For item 8, the docstring of `animate_training` gives `n_components` as "{2, 3}" and `reduction` as "{'pca', 'umap', 'none'}". It says that the panels of the spectrum need "``track_embedding_spectrum=True``" and that "The extension determines the format". `reference/MESSAGES.md:297` describes the warning of a panel without its recording for the embeddings: "The animation drops its embedding panel." `reference/MESSAGES.md:339` has the entry "**`FFMpeg was not found and the animation is written with PillowWriter as a GIF`** Install ffmpeg to write MP4." The comment of `neural_mi/defaults.py:127` says "The tracked subset is always the *first* N samples so that user-supplied labels (passed to result.animate()) align with the original data ordering." Principle 2 of `plan/part2/README.md` says "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." The paragraph "As executed" of the step F-14 in `6_audit_fixes.md` says "A wrong value has one form" and names `places.wrong_value` as its writer.

**Change.**
1. `_draw_matrix` reads from the entry of the configuration whether the pairs are those of one signal. It then leaves a cell of the diagonal empty unless the rows of the result hold its pair. The pair of a channel with itself under a lag is such a pair. The cells of the pairs of two signals all keep their numbers.
2. `_overlay_curves` passes `show=False` to each curve. `Results.compare` shows the figure once.
3. `_overlay_curves` draws the band from `estimate_error` where `plot()` does. It refuses a result whose view says that its figure is drawn for each configuration (`draws_per_config`), after the check of the number of swept keys.
4. `Results.plot` takes `title` and `figsize` out of the keywords of the figure over the swept keys. It sets the title after the figure is drawn and shows the figure once. `plot_rigorous_fit` and `plot_dimensionality_curve` read `title` and `figsize`. A call with `ax` draws into axes that exist, so it does not read `figsize` and warns. `read_figsize` of `visualize/plot.py` is the one place of this warning.
5. `_drawn_order` of `visualize/plot.py` gives the three figures over the swept keys one order. Values that can be compared rise. A missing value comes last. Values of kinds that cannot be compared, such as a width beside a list of widths, keep the order of the rows. The line places numbers at their values. Every other kind of value stands at equal distances under its text. The heatmap labels a value with its text, as the line and the bars do.
6. `Results.plot` warns about `kind` beside the figure of one configuration and about `direction_band` beside a figure that is no figure of the two directions. Each figure that takes no further keyword stops at one with the message of `places.name_error`. `refuse_other_keywords` of `visualize/plot.py` is the one place of this check. The heatmap of the pairs and the three figures over the swept keys give their other keywords to matplotlib, as before the step.
7. `plot_embeddings` gives t-SNE the number of iterations under a name that the installed scikit-learn takes. The other of the two names stops the call with a message that gives the name to use.
8. `animate_training` checks `n_components`, the reduction, the names of the panels and the extension of the path before it reads the result. It leaves out a panel without its recording with the warning of the embedding panel. It refuses `n_components` above the embedding dimension and fewer labels than drawn rows. It reads the first labels of a longer array. The axes say "Dim 1" where no reduction is applied, in the animation and in `plot_embeddings`. On a machine without ffmpeg the call warns and writes the GIF under the same name with the extension `.gif`.

**Tests.** The step adds 96 cases, 74 in `tests/test_visualize.py` and 22 in `tests/test_animate.py`. 66 of them fail on the code before the step. The other 30 hold what the step keeps: the heatmap and the bars of the seven kinds of values that they drew before, the title of the six figures of one configuration that already took one, the keywords of matplotlib in the heatmap of the pairs, the empty diagonal of the pairs of one signal, the panels that hold their recordings, the names of the axes after a reduction and without one, and the writers of a GIF and of a video with ffmpeg. The class `TestTheHeatmapOfThePairsWritesEveryEstimate` covers item 1. `TestCompareDrawsAResultAsPlotDrawsIt` covers items 2 and 3. `TestAFigureReadsEveryKeywordOfItsCall` covers items 4 and 6. `TestTheFiguresOverTheSweptKeysDrawEveryKindOfValue` covers item 5 with ten kinds of values in each of the three figures and with three calls of `nmi.mi`. `TestTheSettingsOfTSNE` covers item 7. `TestAnimateChecksItsArguments` and `TestAnimateWritesItsFile` cover item 8. Two tests read the version of a package. The text of a missing value in a column of names is read from pandas (R133 below). The refusal of the second name of the iterations is asserted only where the installed scikit-learn takes one name.

**Pages.** The part "Plotting and animation" of `reference/USING.md` describes the order of the values of a swept key, `title=` and `figsize=`, the figures that give their other keywords to matplotlib, the band and the refusal of `compare`, the panels that need `Output(track_embedding_spectrum=True)`, the labels of the first rows and the GIF on a machine without ffmpeg. In `reference/MESSAGES.md` the entry of a panel without its recording covers the three panels. Two entries are new, for the warning about `figsize` beside `ax` and for the warning about a keyword that a figure of `plot()` does not read. The entry on ffmpeg says where the GIF is written. `reference/TESTING.md` names the tests in the rows of the two files.

**Numbers.** No estimate and no other value of a result changes. The step changes what a figure draws and which calls of a figure stop or warn.

**Done when.** The 96 cases pass. The two scripts of the step print the lines of their docstrings. The two records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/figures_of_a_result.py` makes each result with a real call and prints what its figure holds. Its docstring holds the output on the commit `a483f36` (105 lines) and after the step (114 lines). `established/audit_before_release_probes/values_of_a_swept_key_in_the_three_figures.py` gives the three figures over the swept keys a table for each of eleven kinds of values. It prints 44 lines. Of these, 15 differ between the two codes.

Item 1. For `nmi.mi(x, y, pairwise=[(0, 0), (1, 1)])` on three channels each the figure wrote ". 0.000 0.000 | 0.000 . 0.000 | 0.000 0.000 ." before the step. A dot is a cell without a number. After the step it writes 0.581 and 0.511 on the diagonal. One channel against one channel wrote no number and writes 0.581. `nmi.mi(x, pairwise=[(0, 0), (0, 1)], lag=[2])` keeps 0.376 in the cell of the pair `(0, 0)`. The other two cells of its diagonal wrote "0.000" and are empty. `nmi.transfer_entropy(s, pairwise=True)` wrote "0.000" in the three cells of its diagonal. These cells are empty now. The matrix of `nmi.mi(x, y, pairwise=True)` and the matrix of `nmi.mi(x, pairwise=True)` are written as before. A result that was saved and loaded draws the cells of the result that was made: 9 numbers for the listed pairs of two signals and 6 for the pairs of one signal.

Items 2 and 3. `compare([a, b], show=False)` of two results over a lag ran `plt.show` 2 times and `show=True` 3 times. They run it 0 times and once. `compare([r, r])` of a rigorous result over a lag had no band and has 2. `compare` of two results with pairs over `lag=[0, 1]` drew a line of 18 points for each. `compare` of two results of `dimensionality()` over a grid drew a line of 6 points for each. The first call now stops with "Result 'Result 0' (index 0) has a figure for each configuration and no curve over lag. compare() overlays curves. Call result.plot() on each result." The second stops with the same message for its key `hidden_dim`.

Item 4. `plot(title='T')` of a result over a lag stopped with "AttributeError: Line2D.set() got an unexpected keyword argument 'title'". It sets the title. `plot(figsize=(3, 3))` makes a figure of 3 by 3 inches. `plot(ax=ax, figsize=(3, 3))` stopped the same way and now warns "plot() does not read figsize=(3, 3), because it draws into the axes that `ax` gives. The figure of these axes keeps its size." The title of a rigorous result stayed "Bias Correction via Extrapolation" and is "T".

Item 5. The table gives what the line over one key did with each kind of value on the commit `a483f36`. After the step each kind is drawn in the order of the last column.

| Values of the key in the grid | The line before the step | Order after the step |
|---|---|---|
| `[16, 4, 8]` | points at x = 16, 4, 8 | 4, 8, 16 |
| `[True, False]` | points at x = 1, 0 under the ticks −1, 0, 1, 2 | False, True |
| `['relu', 'gelu', 'tanh']` | "ValueError: could not convert string to float: 'relu'" | gelu, relu, tanh |
| `[None, 'layer']` | "TypeError: 'value' must be an instance of str or bytes, not a float" | layer, nan |
| `[nan, 0.1]` | points at x = nan, 0.1, so one of the two has no position | 0.1, nan |
| `[(16, 16), (16,)]` | "ValueError: setting an array element with a sequence." | (16,), (16, 16) |
| `[16, (16, 16), (8,)]` | the same error | 16, (16, 16), (8,) |

The heatmap and the bars draw integers, floats, True and False, names, a missing value and tuples as before the step. A width beside a list of widths stopped them with "TypeError: '<' not supported between instances of 'tuple' and 'int'" and with an error of pandas about values that are not ordered. Both figures now keep the order of the grid for such a key. The call `nmi.mi(x, y, sweep_grid={'hidden_dim': [16, [16, 16]], 'embedding_dim': [2, 4]})` draws its heatmap. The same grid with a third key draws its bars. A result holds a list of widths as a tuple. A table that a caller builds can hold it as a list. The three public functions stopped at such a table. They now draw it in the order of the widths.

The session ran the script of the values once more under pandas 2.3.3, in another environment of the Mac. The first run found a fault of the step. The heatmap gave its labels to matplotlib as values. Matplotlib writes no text for `None`. The column of the missing value had no label, while the line and the bars wrote "None". The heatmap now writes the text of each value. `test_a_missing_value_in_a_column_of_objects_has_one_text_in_the_three_figures` holds this under every version of pandas, because it builds the column of objects itself. After the repair the three figures draw the eleven kinds under pandas 2.3.3 as under pandas 3.0.5. The only difference is the text of the missing value of a column of names, "None" in place of "nan" (R133 below).

Item 6. `plot(colour='red', linewidth=9, kind='heatmap', nonsense=1)` of one estimate ran with 0 warnings. It warns "plot() does not read kind='heatmap' for the figure of one configuration. It chooses the figure of a result of several configurations over its swept keys." and stops with "plot() of a training curve takes no `colour`. No other part of the library has it. plot() of a training curve reads `ax`, `config_id`, `show`, `units`, `figsize` and `title`." `plot(direction_band=0.2)` of one estimate ran silently and warns. `plot_rigorous_fit(trainings, fit, no_such_keyword=3, linewidth=9)`, `plot_dimensionality_curve(repeats, details, nonsense=1)` and `compare([a, b], nonsense=1)` of two estimates or of two rigorous results ran silently and stop in the same form. `plot(titel='T')` of one estimate stops with "plot() of a training curve takes no `titel`. Did you mean `title`?". The heatmap of the pairs reads `vmin`, `vmax` and `fmt`. `plot(nonsense=1)` of it stops in matplotlib, as before the step. A result over a lag reads `linewidth=9` as before.

Item 7. `plot_embeddings(z, method='tsne', max_iter=300)` stopped with "PathCollection.set() got an unexpected keyword argument 'max_iter'" and runs. `n_iter=300` stopped with "TSNE.__init__() got an unexpected keyword argument 'n_iter'" and stops with "plot_embeddings(method='tsne') takes no `n_iter`, because the t-SNE of the installed scikit-learn has none. It takes the number of iterations as `max_iter`." The documentation of scikit-learn gives `n_iter` for its version 1.4, both names for its version 1.5 and `max_iter` alone for its version 1.7. The function reads the names from the installed class, so it holds no number of a version.

Item 8. The result of the script holds the embeddings of 512 of its 600 rows. The table gives each call of `result.animate` before and after the step.

| Call | Before the step | After the step |
|---|---|---|
| `panels=['mi', 'spectrm', 'spectral_metrics', 'spectrum']` | draws "Training History" alone, 0 warnings | stops with "animate(panels=...) must be a list of the panels 'mi', 'spectral_metrics', 'spectrum' and 'embeddings'. It is ['mi', 'spectrm', 'spectral_metrics', 'spectrum']. Did you mean 'spectrum'?" |
| `panels=['mi', 'spectral_metrics', 'spectrum']` on a result without a spectrum | draws "Training History" alone, 0 warnings | draws it with one warning for each of the two panels |
| `n_components=4` | "TypeError: Axes.scatter() got multiple values for argument 's'" | stops with "animate(n_components=...) must be 2 or 3. It is 4." |
| `n_components=1` | an IndexError | the same refusal |
| `n_components=3` with `Model(embedding_dim=2)` | an IndexError | stops with "animate(n_components=3) draws 3 dimensions of the embeddings, but the embeddings of this network have only 2." |
| 600 or 700 labels | stop in matplotlib | run with the first 512 labels |
| 300 labels | stops in matplotlib | stops with "animate(embedding_labels=...) holds 300 labels. The animation draws the first 512 rows of the data, so it needs a label for each of them." |
| `reduction='pca'` with `Model(embedding_dim=2)` | the axis says "PCA-1" | the axis says "Dim 1" |
| `reduction='pac'` with `Model(embedding_dim=2)` | the axis says "PAC-1" | stops with the refusal of an unknown reduction |
| `output_path='training.mp4'` without ffmpeg | "FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'" | warns and writes `training.gif` |
| `output_path='training'` | "ValueError: unknown file extension:" | stops with "animate(output_path=...) must end in the extension of its format, as 'training.gif' and 'training.mp4' do. It is 'training'." |

`plot_embeddings` on two columns labelled its axis "NONE-1" and labels it "Dim 1". The Mac of the session has no ffmpeg, so the path with ffmpeg is covered by a test that replaces the check for ffmpeg and the writer.

*Points that the practice of the library settles.* No written sentence covers the seven points below. Each follows the way in which the rest of the library does the same thing. None changes a value of a result.

1. The figure of the pairs of one signal leaves the diagonal empty for a transfer entropy as well. It did so for a matrix that is equal to its transpose.
2. Names stand in the order of the alphabet in the line. The heatmap and the bars already draw them in that order.
3. True and False stand under their text in the line, as the heatmap writes them.
4. A key whose values cannot be compared, such as a width beside a list of widths, keeps the order of the rows of the table of the result in the three figures. The table is the only other place that orders such values.
5. A panel of the spectrum without its recording gives the warning of the embedding panel.
6. The animation reads the first labels of an array that holds more labels than drawn rows. The comment of `defaults.py` gives the reason.
7. On a machine without ffmpeg the GIF takes the name of the path with the extension `.gif`. It replaces a file of that name, as `output_path='training.gif'` does. The warning names the file.

The refusal of an unknown reduction keeps its text, "reduction='pac' is not recognised. Choose 'pca', 'umap' or 'none'." The step moves the check to the start of the call (R135 below).

*Checks.* The whole suite passes on Python 3.13.18 (3984 passed, 2 skipped). `rules_as_checks.py` runs 1318 checks of 8 kinds on 638 recorded calls. None fails. The record of these 638 calls and the record of the 142 calls of `wider_record_of_calls.py` are the same as after the step F-70. Both records hold the values that a call returns. They say nothing about a figure. The two scripts of the step and the 96 cases hold the figures. The session did not run the suite under Python 3.11 or 3.12 for this step.

### The findings of the step F-72

The step did not fix the entry R35. It found the six points R132 to R137. None of them changes an estimate.

R35 joins the points that wait for the owner, as point 13 of that part. The docstring of `plot` names `units` and says nothing else about it. No written sentence says what `result.plot(units='nats')` does on a result in bits. Three answers keep the library consistent, so the owner chooses.

R132. *Three values of a rigorous result stay in nats in a result in bits.* `nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4]), estimator=nmi.Estimator('ksg'), seed=0)` returns `estimate` 0.9063 and `slope` −0.01759 with `Output(units='bits')`. It returns 0.6282 and −0.01220 with `Output(units='nats')`. The ratio of each pair is 1.4427. A nat is 1.4427 bits. Three values are the same in both results: `curvature_slope` (−0.07768), `curvature_coefficient` (0.01310) and `curvature_se` (0.00843). The three values are coefficients of a fit of the estimate in nats. `MI_KEYS` of `analysis/assemble.py` lists the keys that `convert_record` converts. It holds `slope` and none of the three.

R133. *The text of a missing value follows the version of pandas.* A grid such as `sweep_grid={'norm_layer': [None, 'layer']}` gives a column of names with one missing value. pandas 3.0.5 of `.venv` holds the missing value as NaN in a column of the type `str`, so the figures and the tables write "nan". pandas 2.3.3 and pandas 1.5.3 hold `None` in a column of objects, so they write "None". The session measured the three versions with `pd.Series([None, 'layer'])` in three environments of the Mac. `pyproject.toml` allows pandas from 2.2.2 on.

R134. *The heatmap of a grid that writes a value twice stops with an error of pandas.* `nmi.mi(x, y, sweep_grid={'hidden_dim': [4, 8, 4], 'embedding_dim': [2, 4]})` warns "hidden_dim=4 is written twice. Each written value runs as a configuration of its own, with a config_id of its own." and returns 6 rows. `result.plot()` then stops with "ValueError: Index contains duplicate entries, cannot reshape". `result.plot(kind='bar')` draws the 6 configurations. The fault is the same before the step and after it. `reference/USING.md:711` says "A value that a list or a key of the grid holds twice runs twice". No written sentence says what the heatmap draws for two configurations of one cell.

R135. *Three refusals of the figures are not in the one form of a wrong value.* They are "reduction='pac' is not recognised. Choose 'pca', 'umap' or 'none'." of `visualize/animate.py`, the refusal of `method` in `plot_embeddings` with the same words and "Unknown kind='...'. Expected 'line', 'heatmap' or 'bar'." of `Results.plot`. The step F-14 gave a wrong value the one form of `places.wrong_value`.

R136. *`plot(kind='line')` of a result over two or three swept keys draws one line through every row.* For `sweep_grid={'hidden_dim': [4, 8], 'embedding_dim': [2, 4]}` the line has its four points at x = 4, 4, 8, 8 under the title "MI vs. Hidden Dim". The call gives no message about the second key. `plot(kind='heatmap')` of a result that has not exactly two swept keys stops with a reason. `compare` stops at a result that has not exactly one.

R137. *A test of the messages of the encoders fails where torchvision is missing.* `tests/test_torchvision_encoder.py::TestMessages::test_an_unknown_encoder_names_the_encoders_of_the_library_and_torchvision` asserts the message that the library gives when torchvision is installed. The file marks the tests that need torchvision with `needs_torchvision`. This test has no mark. The suite of the commit `a483f36` under Python 3.12 in an environment without torchvision gave 1 failed, 3801 passed and 86 skipped. This test is the one failure.

### The run of GitHub for the commit `a483f36`

The push of 25 Dec 2026 took the branch to the commit `a483f36`. Four jobs of its run failed in the step "Test with pytest": `build (3.11)`, `build (3.12)`, `build (3.13)` and "Tests at the dependency floors". The two other jobs passed. The annotation of each failed job holds only "Process completed with exit code 1." The log needs a sign-in. The run for the commit `c263679` had failed on Python 3.11, on Python 3.12 and at the floors. The step F-68 was written against that failure.

The session could not reproduce the failure on the Mac. The commit `a483f36` passes from a clean checkout on Python 3.13 (3886 passed, 2 skipped). It passes on Python 3.13 with the GPU of the Mac hidden (3885 passed, 3 skipped). On Python 3.12 its one failure is the test of R137. The owner said on 25 Dec 2026 that he brings the names of the failed tests from the log. He asked the session to stop the attempts to reproduce the failure. The cause was open at that point. The owner then brought the last lines of the four logs. The step F-75 gives the cause and repairs the test.

### F-73 The test of the message of an unknown encoder runs where torchvision is installed

**Why.** The entry R137 is a test that fails where torchvision is missing. `test_an_unknown_encoder_names_the_encoders_of_the_library_and_torchvision` of `tests/test_torchvision_encoder.py` asserts the sentence "Every classification network of torchvision is accepted as well." The library writes this sentence when torchvision is installed (`models/embeddings.py:1258`). Without torchvision it writes how to install the package. `test_a_name_of_torchvision_without_torchvision_names_the_extra` holds that text. The first test had no mark, so it failed in an environment without torchvision.

**Rule.** The file defines the mark `needs_torchvision` with the reason "torchvision not installed". It puts the mark on the two classes whose tests build a network of torchvision.

**Change.** The test carries the mark. No file of the package changes.

**Tests.** `tests/test_torchvision_encoder.py::TestMessages::test_an_unknown_encoder_names_the_encoders_of_the_library_and_torchvision`.

**Pages.** None.

**Numbers.** None. The step changes a test.

**Done when.** The file passes in an environment without torchvision and in `.venv`.

**As executed.** `python -m pytest -n0 tests/test_torchvision_encoder.py` in an environment of the Mac with Python 3.12.15 and without torchvision gave 1 failed, 18 passed and 14 skipped before the step. It gives 18 passed and 15 skipped after it. In `.venv`, where torchvision is installed, the file gives 33 passed.

### F-74 A result names its best rows, prints a summary for every configuration, exports values that JSON can store and gives every coefficient of a fit in its units

**Why.** The entries R44 to R47, R105 and R132 are faults of what a result gives back to its reader: the table `best`, the text of `summary()`, the values of `to_dict()` and of `to_json()`, the warning of few rows, two texts that print the word None and three values of a rigorous result. A written rule or the practice of the library settles each of them, apart from one part of R45. The seven items below keep their numbers through every paragraph of this step.

1. *The columns of `best` (R44).* `Results.best` returned `config_id`, the swept settings and three numbers for each of its rows. A row of an analysis with an axis is one configuration and one value of the axis. The pairs of `pairwise` and the embedding sizes of `dimensionality()` are such values. `best` did not return the columns of the axis, so a row did not say which pair or which size it is.
2. *The range of the matrix (R45).* `_summary_matrix` of `results.py` took the range over every cell of `estimate_matrix`. The pairs of one signal have no estimate of a channel with itself. The matrix holds 0 in the cells of its diagonal. The line of `summary()` therefore started at 0.0000. The heatmap of the same result leaves these cells empty since the step F-72.
3. *The lines of `coding_precision()` and of a result with several configurations (R45).* `_summary_precision` printed the two values of MI of `coding_precision()` without their unit. For a result with several configurations it printed no line. `_summary_matrix` printed no line for such a result either.
4. *The export (R46).* `to_dict()` returned NaN and the infinities as they are. `estimate_std` of a result with one repeat is NaN. `to_json()` wrote the word NaN into its file. JSON has no such value, so a reader that follows the standard stops at it.
5. *The warning of few rows (R47).* `warn_small_sample` of `analysis/report.py` ended its advice with "rigorous=True tests whether the estimate still moves with the sample size." in every call. A call with `rigorous=True` got this sentence. `dimensionality()` and `coding_precision()` got it as well, although neither of them has a parameter `rigorous`.
6. *Two texts with the word None, and a count of one (R105).* `Results.compare` names the figures of its results in its refusal. A result over a swept key has no name of an overlay in its view, so the text said "These results draw None, training." The log line and the summary of `dimensionality()` wrote the reading between "at most" and "embedding dimensions". A result without a reported dimension gave "at most None embedding dimensions". The summary wrote "At most 1 embedding dimensions carry" for a reading of one.
7. *Three coefficients of a fit (R132).* The entry is in the part "The findings of the step F-72" above. `curvature_slope`, `curvature_coefficient` and `curvature_se` of a rigorous result stayed in nats in a result in bits.

**Rule.** For item 1, the docstring of `best` says "A row of ``dataframe`` is one configuration, or one configuration and one value of its axis, in every analysis." `reference/USING.md:733` says "`result.best` makes this comparison for a result of any analysis whose rows record a held-out MI." No written sentence names the columns of `best` for an analysis with an axis. `dataframe` puts its columns in the order `['config_id', *config_keys, *axis_keys]` (`analysis/assemble.py:299` at the commit `a1f9de4`). Rule 4 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where no written sentence covers a point, the grammar of the names or the way the rest of the library does the same thing can settle it." The item adds columns and changes no number.

For item 2, principle 1 of `plan/part2/README.md` says "Each concept is defined in one place, and every other place reads it from there." The paragraph "Change" of the step F-72 says "`_draw_matrix` reads from the entry of the configuration whether the pairs are those of one signal. It then leaves a cell of the diagonal empty unless the rows of the result hold its pair." The summary and the figure describe one matrix. Rule 6 of the same part of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault". `reference/USING.md:471` says of a list of pairs "The other entries stay 0." The figure writes these entries, so the range of the summary keeps them. Point 14 of the part "The points that wait for the owner" asks whether such an entry should hold 0.

For item 3, `reference/PARAMETERS.md:256` gives `units` as "`'bits'` or `'nats'`, for every MI value in the result." Every other line of `summary()` that prints an MI prints its unit. The figure of the precision labels its threshold with `f'Threshold ({threshold:.3f} {units})'` (`visualize/figures.py:259`). `_summary_dimensionality` prints its lines for each configuration of a result with several and ends each with "(configuration N)", where N is the `config_id`. Rule 6 gives the summaries of the two other analyses with an axis the same lines.

For item 4, `reference/USING.md:123` at the commit `a1f9de4` says "`result.to_dict()` converts every field into values that JSON can store, with arrays as nested lists and tables as lists of records. `result.to_json(path)` writes these values to a file named the same way." JSON stores neither NaN nor an infinity.

For item 5, `reference/MESSAGES.md:72` says of this warning "The message also lists the regularisation that the call does not use yet". The message names a setting of the regularisation only when the call does not use it. Rule 6 gives the sentence on `rigorous=True` the same condition. The table of the analyses gives `dimensionality()` and `coding_precision()` the reason "no ladder is defined for its curve" for the rigorous correction (`_NO_LADDER` of `analysis/analyses.py`). Principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs, in the names of the finished library."

For item 6, principle 5 applies as in item 5. `reference/USING.md:1001` says that `compare` overlays "the training curves of `estimate` results, the curves of results over one swept key, and the extrapolations of rigorous results". The table `OVERLAYS` of `visualize/figures.py` names these three overlays `training`, `curves` and `extrapolations`. The warning of `dimensionality()` about a split without shared information says "Their curves stay at 0, so they have no reported dimension." The paragraph "As executed" of the step F-29 in `6_audit_fixes.md` says "Four texts write a count of one in the singular (item 16)."

For item 7, `reference/PARAMETERS.md:256` applies as in item 3. The comment of `MI_KEYS` in `analysis/assemble.py` says "Values a network or a combine step reports in nats, converted once when the caller asked for bits." `MI_KEYS` holds `slope`, the coefficient of the linear fit of the same ladder. Rule 6 gives the three coefficients of the quadratic fit the treatment of `slope`. The item changes three returned values of a rigorous result in bits. The sentence of `PARAMETERS.md` covers them, so the item does not wait for the owner.

**Change.**
1. `Results.best` returns the keys of the axis (`settings['axis_keys']`) after the swept settings, in the order of `dataframe`. A result without an axis keeps its columns.
2. `cells_without_estimate` of `visualize/figures.py` gives the cells of the diagonal of the pairs of one signal whose pair is not in the rows of the result. `_draw_matrix` and `_summary_matrix` read these cells from this one function. The range of the summary leaves them out.
3. `_summary_precision` prints the unit after the MI on the clean data and after the MI at the threshold. The precision is a level of the corruption, so its line has no unit. `_summary_precision` and `_summary_matrix` print their lines for each configuration of a result with several and end each with "(configuration N)".
4. `to_dict()` gives `None` for a number that is not finite. The rule reaches the estimate, the settings, the tables and the arrays of the result. `to_json()` writes the values of `to_dict()`.
5. `warn_small_sample` takes `advise_rigorous` from its two callers and writes the sentence on `rigorous=True` only when it is true. `Call.can_add_rigorous()` of `engine.py` gives the value. It is true when the call does not use the correction and the table of the analyses has no reason against the correction for the analysis of the call.
6. `Results.compare` names the overlay of a result over a swept key `curves`, the key of `OVERLAYS` that draws it. `reported_dimension` of `results.py` writes the reading of `dimensionality()` for the log line and for the summary. It gives "no reported dimension" for a result without a reading and "at most 1 embedding dimension" for a reading of one. The summary writes "carries" after a reading of one. The helper `_dimensions` of `analysis/dimensionality.py` is removed.
7. `MI_KEYS` holds `curvature_slope`, `curvature_coefficient` and `curvature_se`. `curvature_t` is the absolute value of the quadratic coefficient divided by its standard error (`analysis/ladder.py`). It has no unit and stays as it is.

**Tests.** The step adds 51 cases. 37 of them fail on the code before the step. The other 14 hold what the step keeps: the log line of a reading of 1 and of 3, the summary line of a reading of 3 and of 2.5, the refusal of `compare` that names "extrapolations, training", the export of a grid, the finite values of an export, the numbers that a result keeps after `to_dict()`, the zeros of a list of pairs in the range, the range of the pairs of two signals, the columns of `best` for a result without an axis, and the sentence on `rigorous=True` in `mi`, in `mi` with `rigorous=False` and in `transfer_entropy`. In `tests/test_results.py`, `TestTheSummaryOfThePairs` covers item 2 and the matrix lines of item 3 (7 cases), `TestTheSummaryOfCodingPrecision` covers item 3 (4 cases), `TestCompareNamesTheFiguresThatItsResultsDraw` covers the refusal of item 6 (3 cases) and `TestTheExportHoldsValuesThatJSONCanStore` covers item 4 (10 cases). Three tests of `tests/test_sweep_best.py` cover item 1 (5 cases). `TestTheTextsOfTheReportedDimension` of `tests/test_dimensionality.py` covers the texts of item 6 (13 cases). `test_the_small_sample_warning_names_rigorous_where_the_call_can_turn_it_on` of `tests/test_texts_that_say_what_is_so.py` covers item 5 (7 cases). `TestTheUnitsOfAFit` of `tests/test_rigorous_diagnostics.py` covers item 7 (2 cases).

**Pages.** `reference/USING.md` gains seven statements. The paragraph on `summary()` names the lines of `pairwise`, of `coding_precision()` and of `dimensionality()` and says that a result with several configurations gets them for each configuration. The paragraph on `to_dict()` says that a number that is not finite becomes `None`. The paragraph on the fit of the rigorous correction names the four values of the quadratic fit and their units. The paragraph on the pairs says that the heatmap leaves a cell of the diagonal empty when the result holds no estimate for it and that `summary()` leaves the same cells out of its range. The paragraph on `best` names the columns of the axis. The paragraph on the result of `dimensionality()` says that `dimension_at_most` is `None` when no split has a reported dimension. `reference/MESSAGES.md:72` says when the warning of few rows names `rigorous=True`. `reference/TESTING.md` names the tests in the rows of the five files.

**Numbers.** Three values of a rigorous result in bits change. `curvature_slope`, `curvature_coefficient` and `curvature_se` are multiplied by 1.442695, the number of bits in a nat. No estimate, no error, no verdict and no value of a result in nats changes. `to_dict()` and `to_json()` give `None` where they gave NaN or an infinity. `best` has more columns for an analysis with an axis. The step changes no other value of a result.

**Done when.** The 51 cases pass. The two scripts of the step print the lines of their docstrings. The two records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/tables_and_texts_of_a_result.py` makes each result with a real call and prints what a reader of the result sees. Its docstring holds the output on the commit `a1f9de4` (154 lines) and after the step (164 lines). `established/audit_before_release_probes/every_number_of_a_rigorous_result_in_two_units.py` runs seven calls with the rigorous correction in bits and in nats and compares every number of their tables.

Item 1. `nmi.mi(x, y, pairwise=True)` with a network returned 3 rows of `best` with the columns `config_id`, `test_mi_mean`, `estimate_mean` and `train_minus_held_out`. It now returns `channel_x` and `channel_y` after `config_id`. The first row is the pair of channel 2 of X with channel 2 of Y. Its held-out MI is 0.4065 bits. The pairs of two channels each over `sweep_grid={'hidden_dim': [8, 16]}` return 4 rows with `config_id`, `hidden_dim`, `channel_x` and `channel_y` before the three numbers. `dimensionality(embedding_dims=[1, 2], reference_dim=4)` returns 2 rows with `channel_split_id` and `embedding_dim`. A grid over `hidden_dim` and a list of lags have no axis. Their rows and their lines of `summary()` are the same before and after the step. `best` of a result of `coding_precision()` stops before the step and after it (R138 below).

Item 2. `nmi.mi(x, pairwise=True)` with KSG estimates three pairs from 0.0362 to 0.5733 bits. `summary()` printed "MI matrix   : 3 × 3, range 0.0000 to 0.5733 bits". It prints "range 0.0362 to 0.5733 bits". The same pairs with `rigorous=Rigorous(n_chunks=[1, 2, 3])` printed "0.0000 to 0.5865" and print "0.0295 to 0.5865". A result that was saved and loaded prints the line of the result that was made. The lines of the other calls are the same before and after the step. `nmi.mi(x, y, pairwise=True)` prints "range 0.0595 to 0.8580 bits". With `Output(units='nats')` it prints "range 0.0412 to 0.5947 nats". `nmi.conditional_mi(x, y, given=w, pairwise=True)` prints "range 0.0270 to 0.5841 bits". A list of pairs keeps the zeros of the pairs that it leaves out. `nmi.mi(x, y, pairwise=[(0, 0)])` estimates one pair of 0.4907 bits and prints "range 0.0000 to 0.4907 bits". `nmi.mi(x, pairwise=[(0, 1)])` estimates 0.5733 bits and prints "range 0.0000 to 0.5733 bits".

Item 3. `nmi.coding_precision(x, y, corruption_levels=[0.5, 2.0, 8.0])` printed "Baseline MI : 0.899" and "Threshold MI: 0.8091". It prints "Baseline MI : 0.899 bits" and "Threshold MI: 0.8091 bits". With `Output(units='nats')` it prints "0.6232 nats" and "0.5608 nats". The line "Coding precision τ: 2" is the same before and after the step. Over `sweep_grid={'hidden_dim': [8, 16]}` the summary printed none of the three lines. It prints the three lines for each configuration, such as "Baseline MI : 0.8255 bits  (configuration 0)" and "Baseline MI : 0.899 bits  (configuration 1)". `nmi.mi(x, pairwise=True, lag=[0, 1])` printed no line of the matrix. It prints "range 0.0362 to 0.5733 bits  (configuration 0)" and "range 0.0000 to 0.0665 bits  (configuration 1)". Under the lag 1 the call estimates six pairs. The smallest of the six estimates is 0.0000.

Item 4. Four results with one repeat held one NaN in `to_dict()`, under `estimate_std`. They are `mi(x, y)` with KSG, `mi(x, y)` with a network, a rigorous result and a result of one listed pair. `json.dumps(result.to_dict(), allow_nan=False)` stopped with "Out of range float values are not JSON compliant: nan". The file of `to_json()` held the word NaN once. After the step the four exports hold no number that is not finite. `json.dumps` with `allow_nan=False` runs. A reader of the file that takes no NaN reads it. A result with two repeats held no such number before the step. `nmi.mi(x, y, n_repeats=2, evaluation=nmi.Evaluation(warn_held_out_shortfall_above=float('inf')))` wrote the word Infinity once into its file. After the step `settings['warn_held_out_shortfall_above']` is `inf` in the result and `None` in `to_dict()`. The result itself keeps every number. `reference/USING.md:123` names `save()` and `load()` for an exact round trip.

Item 5. On 120 rows each of eight calls gives the warning of few rows once. Before the step all eight warnings held the sentence on `rigorous=True`. After it the warnings of `mi(x, y)`, of `mi(x, y, rigorous=False)`, of `conditional_mi(x, y, given=w)` and of `transfer_entropy(source=x, target=y, history_window=1)` hold it. The warnings of `mi(x, y, rigorous=True)`, of `mi(x, y, rigorous=Rigorous(n_chunks=[1, 2]))`, of `dimensionality()` and of `coding_precision()` do not.

Item 6. `compare` of a result of one configuration and a result of a grid stopped with "compare() overlays results that draw the same figure. These results draw None, training." It stops with "These results draw curves, training." A grid beside a rigorous result gave "None, extrapolations" and gives "curves, extrapolations". One configuration beside a rigorous result keeps its text, "extrapolations, training". `dimensionality()` of noise with a learning rate of 1e-9 returns `dimension_at_most=None`. Its log line was "--- Dimensionality: at most None embedding dimensions ---" and is "--- Dimensionality: no reported dimension ---". Its summary was "At most None embedding dimensions carry 95% of the MI" and is "No reported dimension". A reading of 1 printed "At most 1 embedding dimensions carry 95% of the MI" and prints "At most 1 embedding dimension carries 95% of the MI". The log line of a reading of 1 was in the singular before the step. A reading of 3 keeps both texts.

Item 7. The table gives six values of `nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4]), estimator=nmi.Estimator('ksg'), seed=0)` in nats and in bits.

| Value | In nats | In bits before the step | In bits after the step |
|---|---|---|---|
| `estimate` | 1.06793 | 1.54070 | 1.54070 |
| `slope` | −0.06455 | −0.09313 | −0.09313 |
| `curvature_slope` | −0.00446 | −0.00446 | −0.00644 |
| `curvature_coefficient` | −0.01202 | −0.01202 | −0.01734 |
| `curvature_se` | 0.01022 | 0.01022 | 0.01475 |
| `curvature_t` | 1.17543 | 1.17543 | 1.17543 |

The second script reads 726 numbers of seven calls in both units: `mi()`, `conditional_mi()`, `transfer_entropy()` in one direction and in both, a list of pairs, a list of lags and `mi()` with a network. Before the step the 8 values of each of the three coefficients were the same number in both units. After the step each of them is the value in nats divided by ln 2. The script also compares the record of the commit `a1f9de4` with the record after the step. 24 of the 726 numbers differ. They are the 8 values of each of the three coefficients in bits. Each is 1.442695 times its value before the step. No estimate, no error, no verdict and no value in nats differs. The fit chooses its linear region from `curvature_t` before any value is converted (`analysis/ladder.py`).

*Points that the practice of the library settles.* No written sentence covers the seven points below. Each follows the way in which the rest of the library does the same thing. None changes an estimate.

1. `best` gives the columns of the axis after the swept settings. `dataframe` has them in this order.
2. The range of the matrix in `summary()` covers the cells in which the heatmap writes a number.
3. The summaries of `coding_precision()` and of the pairs print their lines for each configuration with "(configuration N)", as the summary of `dimensionality()` does.
4. `to_dict()` gives `None` for NaN and for an infinity alike. A result gives `None` for a value that it does not have, as `dimension_at_most` does. pandas 3.0.5 writes `null` for both in `DataFrame.to_json()`. A setting of infinity therefore reads `None` in the export.
5. The refusal of `compare` calls the figure of a result over a swept key `curves`, the key of `OVERLAYS` that draws it.
6. A result without a reading says "no reported dimension", the words of the warning of the same call.
7. The summary writes "carries" after a reading of one. The log line of the same reading was in the singular.

*Checks.* The whole suite passes on Python 3.13.18 (4035 passed, 2 skipped). The session then changed two comments, one sentence of `reference/USING.md` and the wrapping of two lines of `results.py`. It ran eight test files again after these changes (688 passed). `rules_as_checks.py` runs 1318 checks of 8 kinds on 638 recorded calls on the final code. None fails. The record of these 638 calls and the record of the 142 calls of `wider_record_of_calls.py` are the same as after the step F-72. Both records hold the rows and the estimate of each call. They hold no coefficient of the quadratic fit, so the second script of the step compares these. The session did not run the suite under Python 3.11 or 3.12 for this step.

### The findings of the step F-74

The step left one part of R45 open and found the entry R138.

The open part of R45 joins the points that wait for the owner, as point 14 of that part. `estimate_matrix` holds 0 in every cell that the call did not estimate. `reference/USING.md:471` says "The other entries stay 0." and describes "a matrix with a zero diagonal". A reader of the matrix cannot tell such a 0 from an estimate of 0. `nmi.mi(x, pairwise=True, lag=[0, 1])` has an estimate of 0.0000 among the six pairs of its lag 1. Two answers keep the library consistent. In the first the cells keep their 0, as the page says. In the second a cell without an estimate holds NaN, so that the figure leaves it empty and the range of the summary covers the estimates alone. The second answer changes values of `estimate_matrix` and the sentence of the page, so the owner chooses.

R138. *The refusal of `best` gives a result of `coding_precision()` two reasons that do not apply.* `nmi.coding_precision(x, y, corruption_levels=[0.5, 2.0, 8.0])` trains a network with the InfoNCE estimator and uses no rigorous correction. `result.best` stops with "best ranks the configurations by their held-out MI. This result has none. An estimator without a network holds out no rows. The gamma ladder reports a fit." The `dataframe` of the result has the columns `config_id`, `corruption_level`, `estimate_mean`, `estimate_raw_mean`, `estimate_std`, `n_repeats`, `n_zero_repeats` and `n_failed_repeats`. It has no column `test_mi_mean`, so the first two sentences of the refusal hold. The last two name an estimator without a network and the gamma ladder. The call used neither.

### F-75 The test of the null of spike trains in any order asserts what its docstring claims

**Why.** `test_trains_in_any_order_get_the_null_of_the_sorted_trains` of `tests/test_permutation.py` failed in four jobs of GitHub for the commit `a483f36`. It passes on the Mac of the session. The step F-70 added the test. The owner brought the last lines of the four logs on 25 Dec 2026. Each log shows this one failure, in the case of spike times with the block shuffle. The three builds give 1 failed and 3818 passed. The job at the dependency floors gives 1 failed and 3817 passed.

The test calls `nmi.mi` on spike trains with the KSG estimator, a fixed seed and a permutation test of four trials. For the sorted trains it asserted `all(value < estimate for value in null)` and a p-value of 1/5. The four jobs printed the null `[0.050289980445914956, 0.0, 0.08110310260028793, 0.0]`, so the estimate of the jobs was at most 0.0811 bits. The Mac gives an estimate of 0.0823 bits and the null `[0.049783238246797916, 0.0, 0.08110310260028793, 0.0]`. On the Mac the estimate lies 0.0012 bits above the largest value of the null, so the assertion held there by this margin. The numbers of this seeded call differ between the Mac and the machines of GitHub in the third decimal.

**Rule.** The docstring of the test says what the test holds: "Trains whose times a caller gives in another order than time have the extent of the sorted trains, so they get the same null and the same p-value. A trial moves X, so the null is no copy of the estimate." The paragraph "Numbers" of the step F-70 says "The permutation test of spike trains that are not sorted returns the null and the p-value of the sorted trains." Its paragraph "As executed" names the fault that the last sentence of the docstring guards against: "The two shuffles return the trains unmoved for an extent without a length, so every value of the null was the estimate." Neither text says that the estimate of these trains lies above their null.

**Change.** The first assertion of the test is now `len(null) == 4 and null != [estimate] * len(null)`. The two assertions on the trains in a random order and in descending order stay as they are. The docstring says why the test asserts nothing on which of the two is larger. No file of the package changes.

**Tests.** `tests/test_permutation.py::TestSpikePermutationShuffle::test_trains_in_any_order_get_the_null_of_the_sorted_trains` in its four cases.

**Pages.** None. The row of the file in `reference/TESTING.md` says "Spike trains in any order get the extent and the null of the sorted trains, for both shuffles, as spike times and as binned spikes". The test holds this as before.

**Numbers.** None. The step changes a test.

**Done when.** The four cases pass on the Mac and fail on the code before the step F-70. The assertions of the repaired test hold under every change of the last bits of the quantiles that the script of the step makes. The run of GitHub for the next push shows whether the four jobs pass.

**As executed.** `established/audit_before_release_probes/the_last_bit_of_a_quantile_and_the_ksg_estimate.py` measures on the Mac why the numbers of the call can differ between two machines. Its docstring holds its output. The session ran the call on no machine with Linux. The owner had asked on 25 Dec 2026 that the session does not try to reproduce the jobs.

*The cause.* With `gaussianize=True`, the default, KSG replaces each column by the standard normal quantiles of its ranks (`Copula` of `neural_mi/transforms.py`). The call of the test has 73 rows, 28 columns of X and 28 columns of Y. After the gaussianization its 4088 values are 73 different numbers, the quantiles of the ranks 1 to 73. The distance between two rows in the max norm is therefore the difference between two of these 73 numbers. The quantiles of the ranks r and 74 − r are the same number with opposite signs in exact arithmetic. On the Mac 23 of the 36 such pairs add up to exactly 0. The other 13 add up to a number between 1.1e-16 and 1.8e-15. Of the 5256 distances from a row to another row in the space of X and Y together, 1599 are equal to another distance of the same row. Another 407 lie within 1e-12 of another distance of the same row without being equal to it. KSG counts the rows that are strictly closer than the distance to the k-th neighbour (`_count_within` and `_neighbours` of `neural_mi/estimators/ksg.py`). For two distances that differ only by rounding, the last bit of a quantile decides whether a row is counted.

*The measurement.* The script changes the last bit of some quantiles. The argument of the quantile function alone decides whether a quantile changes, as it would in another implementation of that function. With about 2 of 16 quantiles changed, 60 changes give 28 different outcomes of the call. The estimate lies between 0.0795 and 0.0837 bits. The first value of the null lies between 0.0454 and 0.0503. A value of the null is at or above the estimate in 16 of the 60 changes, as it is in the jobs of GitHub. One of the 60 changes gives the null of the jobs to the last digit. That change leaves the estimate of the Mac as it is, so none of the 60 changes gives both the null of the jobs and an estimate below it. With about 2 of 3 quantiles changed, a value of the null is at or above the estimate in 35 of 60 changes. With about 2 of 256 changed, all 60 changes give the numbers of the Mac.

Four things leave the numbers of the call as they are on the Mac. They are the neighbour search by k-d trees or by a comparison of every pair, 1, 2 and 4 threads of torch, `n_workers` of 1, 2 and 4, and 30 random changes of the last bits of the standardized values. The four jobs of GitHub print the same null. Three of them run the newest versions of the packages under three versions of Python. The fourth runs the versions of the dependency floors.

*The test.* On the Mac the estimate of the spike times lies 0.0041 bits above the largest value of the null for the circular shift and 0.0012 bits above it for the block shuffle. For the binned spikes these distances are 0.5877 and 0.5797 bits. With about 2 of 16 quantiles changed, the assertion that the test made before the step holds in 44 of the 60 changes for the spike times with the block shuffle and in all 60 for each of the three other cases. With about 2 of 3 changed it holds in 25 of 60 and in all 60. The two statements of the repaired test hold in all 60 changes of both kinds, in each of the four cases. The null is no copy of the estimate. The trains in a random order and in descending order return the estimate, the null and the p-value of the sorted trains.

On the code before the step F-70 (the commit `3313962`) the repaired test fails in its four cases, at the comparison with the trains in another order. On the current code the 64 tests of `tests/test_permutation.py` pass.

### The findings of the step F-75

The step found the entry R139. It joins the points that wait for the owner, as point 15 of that part.

R139. *With `gaussianize=True` the last digits of a KSG estimate depend on the last bit of the normal quantiles.* The data of the test are not the only data that show it. Section 5 of the script of the step runs ten kinds of data under 30 changes of the last bits with about 2 of 3 quantiles changed and under 30 with about 2 of 16 changed. The third column of the table gives the smallest and the largest estimate of the 60 changes. Section 7 adds tie-breaking noise of $10^{-8}$ to the quantiles as well, as the library adds it to the values before the gaussianization. The last column gives the estimate with this noise. With the noise the estimate of each kind is the same number in all 60 changes.

| Data | Estimate in bits | Under the changes of the last bits | With noise after the gaussianization |
|---|---|---|---|
| one continuous channel each, 500 rows | 0.419002 | 0.419002 to 0.419058 | 0.418767 |
| five continuous channels each, 500 rows | 0.945092 | 0.945016 to 0.945092 | 0.944668 |
| three continuous channels each, 3000 rows | 0.916235 | 0.916235 in every change | 0.916233 |
| 20 continuous channels each, 200 rows | 0.838228 | 0.837188 to 0.838428 | 0.835211 |
| windows of 5 samples of two series of 700 samples | 0.169275 | 0.167807 to 0.169275 | 0.168223 |
| conditional MI of one continuous channel each, 500 rows | 0.388926 | 0.388926 to 0.388966 | 0.388926 |
| spike times of one train each, 600 spikes | 0.721377 | 0.721226 to 0.721377 | 0.645843 |
| binned spikes of one train each, 600 spikes | 0.833837 | 0.833713 to 0.833934 | 0.881691 |
| spike times of the test, four equal trains each | 0.082322 | 0.079537 to 0.083733 | 0.219974 |
| binned spikes of the test, four equal trains each | 0.676478 | 0.672570 to 0.678674 | 0.731685 |

The estimate of the continuous data moves by at most 0.0015 bits under the changes of the last bits. The estimate of the spike data of the test moves by up to 0.0061 bits. The noise after the gaussianization changes the estimate of the six continuous kinds by at most 0.0031 bits. It changes the estimate of the four kinds of spike data by 0.048 to 0.138 bits, so the distances that are exactly equal shape the estimate of such data on every machine. The four calls on spike data give the warning "KSG assumes continuous values" about their tied values. The six calls on continuous data give no warning.

No written sentence is broken. `reference/THEORY.md:94` says "Each column is scaled to unit variance and given tie-breaking noise of $10^{-8}$ standard deviations from a seeded generator, so a seeded call is reproducible." A seeded call returns the same numbers on one machine. The noise breaks the ties between the values of a column. The gaussianization follows it and gives every column the same quantiles, so distances tie after it. No written sentence says whether two machines return the same numbers for KSG. `reference/TESTING.md:46` says of the snapshot of the characterisation test "The snapshot stores the numbers of one machine, because training amplifies the rounding differences between machines." The sentence names training as the cause. Two answers keep the library consistent. The first answer leaves the estimator as it is and says in a page that the last digits of a KSG estimate can differ between machines. The second answer adds the tie-breaking noise of KSG after the gaussianization as well. It changes the estimates of the table, so the owner chooses. The session compared no two machines apart from the one call of the test.

### F-76 An analysis reports the studentised residual of its fit, says which rows its pairs drop, checks each side against the encoder that embeds it and announces the networks that it trains

**Why.** The entries R52 to R60 are the faults of the analyses that change a diagnostic of a result, hide lost rows or stop a call with an error of torch. A written rule or the practice of the library settles eight of them. No written sentence covers R54, so it waits for the owner (the part "The findings of the step F-76" below). The session found two more faults in the code of R55 and of R58. They are the entries R140 and R141 of that part. The step repairs them with the others. The nine items below keep their numbers through every paragraph of this step.

1. *The residual of the rigorous fit (R52).* `_compute_fit_diagnostics` of `analysis/ladder.py` asked the weighted fit for its influence measures inside `try`. The result of a weighted fit of statsmodels 0.15.0 has no `get_influence`, so the call raised an error on every fit and the other branch always ran. That branch divided the unweighted residuals by the root of the weighted mean square. `max_residual` was therefore no studentised residual. `has_large_residual` was set in 990 to 1000 of 1000 straight ladders.
2. *The leverage of a fit through two values of gamma (R53).* The check of the leverage fits the line again without the rungs at gamma = 1 and compares the two intercepts. It ran when two rungs were left. With the rungs at gamma 1, 2 and 2 the two rungs that are left lie at one value of gamma. `sm.add_constant` adds no constant column to a column that is constant, so the first coefficient of the second fit was its slope. The check read it as the intercept.
3. *The rows of the pairs of a quantity over time (R55).* `transfer_entropy` and `conditional_transfer_entropy` build their rows from offsets in the series. Without pairs, `prepare_offsets` of `analysis/estimate.py` says which rows the call dropped and warns when few rows reach the estimator. With `pairwise=True` each pair builds its rows in `analysis/pairwise.py`. That path said neither.
4. *The name of a signal in a call with pairs and a third signal (R141).* A message names a signal with the word of the argument that took it. The pairs of the channels of one recording read that recording on both sides, so `engine.run` gives both sides the word `x`. It read a call as such a call when `y_data` was `None`. A function with a third signal passes its signals by name in its first argument, so `y_data` is `None` in each of its calls. `conditional_mi(a, b, given=w, pairwise=True)` and `conditional_transfer_entropy(source=a, target=b, given=w, pairwise=True)` therefore named their second signal `x`.
5. *The warnings of the trials of a permutation test (R56).* `_trial` of `analysis/permutation.py` runs a trial with its warnings off. It summarised the repeats of the trial after that block. A trial with a repeat that produced nothing therefore warned "1 of 2 repeats produced nothing (reported as 0) and are left out of estimate_mean and estimate_std". The warning names two columns of the result, although it describes a trial of the null.
6. *The splits of an image into two triangles (R57).* `dimensionality(channel_split_method='diagonal')` and `'antidiagonal'` split each image into two triangles of pixels. An image that is one pixel high leaves one of the two triangles without a pixel. The call ran and returned 0.0. `'horizontal'` and `'row_interleaved'` refuse such an image.
7. *The rows that the encoder of each side reads (R58 and R140).* Three checks compare the rows of a signal with the encoder that reads them. An encoder of images reads rows of four axes only. An encoder that reads no images refuses such rows. A sequential encoder needs rows with a time axis. The check of rows of four axes existed for X only, so an image as Y stopped with an error of torch (R58). The check of an encoder of images read the encoder of Y only where the call names `encoder_y`, so `Model(encoder='cnn2d')` with rows as Y stopped with an error of torch as well. All three checks read the name of an encoder whatever builds the critic. Under `critic='concat'`, with `custom_encoder` and with `custom_critic` a call builds no encoder of that name. The checks still stopped such a call, or warned it about rows of four axes (R140).
8. *The networks that `dimensionality()` announces (R59).* A call says how many networks it trains before it starts and warns above `warn_networks_above`. `networks_per_estimate` of `analysis/dimensionality.py` multiplied by `n_channel_splits or 1`. Without `y` the call draws 5 random splits of the channels when `n_channel_splits` is `None`. The number 5 was written where the splits are made. The call therefore announced a fifth of its networks. The count did not read the number of the channels either. A few channels allow fewer different splits than `n_channel_splits`. The call then announced more networks than it trains.
9. *Two settings that a call does not read (R60).* `dimensionality()` reads `temporal_lag` only for `channel_split_method='lagged'`. `coding_precision()` reads `n_noise_draws` only for `corruption_method='noise'`. A call that wrote one of them beside another method got no warning.

**Rule.** For item 1, `reference/PARAMETERS.md:279` gives `warn_residual_above` as "Largest studentised residual before `has_large_residual` is set." The docstring of `_compute_fit_diagnostics` says that the check "examines externally studentized residuals". The first branch of the code asked statsmodels for them. The item changes `max_residual` and `has_large_residual` of a rigorous result. The sentence of `PARAMETERS.md` covers both, so the item does not wait for the owner. Neither value enters `is_reliable`.

For item 2, `reference/PARAMETERS.md:280` gives `warn_leverage_above` as "Largest relative shift of the intercept when the $\gamma = 1$ points are left out before `has_high_leverage` is set." The docstring of `_unfittable_ladder` in the same file says "A line needs two values of gamma." One value of gamma gives no intercept, so the check has nothing to compare. The search of the linear region needs three values of gamma (`_find_linear_region`). A fit through two values of gamma has therefore found no linear region, so it is unreliable whatever its leverage. The item changes `leverage` and `has_high_leverage` of such a fit. It cannot change `is_reliable`.

For item 3, decision 2 of `CLAUDE.md` says "When it loses samples, it says so." `reference/USING.md:415` says "A call that drops windows says so once, in a line of the log." It also says "The line becomes a warning when the share of the kept windows is below `Evaluation(warn_retained_window_fraction_below=...)`, 0.5 by default. When fewer rows than `warn_rows_below` reach the estimator, the small-sample warning also gives the number of the dropped windows and the settings that bring them back." The same call without pairs follows these sentences. Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault".

For item 4, principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs, in the names of the finished library." The same two calls without pairs name the signal `y` and `target`. Rule 6 applies.

For item 5, `reference/MESSAGES.md:110` says "A trial trains its networks with their warnings off." The comment of `_trial` gives the reason. The networks of a trial train on data whose dependence was destroyed on purpose, so their warnings "describe the null working as intended". The summary of the repeats of a trial describes the same null.

For item 6, the refusal of `'horizontal'` and of `'row_interleaved'` says "needs H of 2 or more in the shape (N, C, H, W)". Principle 2 of `plan/part2/README.md` says "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." A split with an empty side has no meaningful answer. Rule 6 gives the two triangular splits the refusal of the two splits along H.

For item 7, `reference/USING.md:839` says "`encoder` sets the encoder of both sides." `reference/PARAMETERS.md:128` gives `encoder_y` as "Y's encoder, when it differs from X's." The checks of X refuse with a message of the library. Rule 6 gives Y the same checks. For an encoder that the call does not build, principle 2 says "The library never refuses a call because the call is expensive or unwise." Its first sentence, quoted under item 6, names the one ground of a refusal. `reference/MESSAGES.md:273` says "Under `critic='concat'` no encoder is built, so the encoder settings (including those for Y) and `use_shared_encoder` do not apply." `reference/MESSAGES.md:275` says "With `custom_critic`, the recipe builds the critic and takes only the architecture settings that it names. The other architecture settings are ignored." `plan/part2/5_api_pages_release.md:608` says of the check of rows of four axes "A `custom_encoder` is not checked". Under `critic='concat'` and with `custom_critic` the call itself warns that `Model(encoder=...)` has no effect. The library can therefore give such a call a meaningful answer, so principle 2 leaves no ground for a refusal.

For item 8, `reference/PARAMETERS.md:309` gives `n_channel_splits` as "The number of random channel splits of X (5 when `None`). Only `channel_split_method='random'` draws more than one. No two of its splits divide the channels the same way, so a few channels can give fewer splits. A call with `y` refuses it." Principle 1 of `plan/part2/README.md` says "Each concept is defined in one place, and every other place reads it from there." The number of the splits was written where the splits are made. The count of the networks did not read it.

For item 9, principle 3 of `plan/part2/README.md` says "A setting that the chosen path does not read produces a warning that names it." `reference/PARAMETERS.md:310` gives `temporal_lag` as "The lag of `channel_split_method='lagged'`, in samples." `reference/PARAMETERS.md:327` gives `n_noise_draws` as "Noise draws per $\tau$ under `'noise'`."

**Change.**
1. `_largest_studentized_residual` of `analysis/ladder.py` gives the largest externally studentized residual of the weighted fit. It reads the weighted fit as the ordinary fit of the rows scaled by the roots of their weights. A fit with fewer than two residual degrees of freedom has no such residual, so the value is then NaN. `_compute_fit_diagnostics` reads `max_residual` from this function. The branch with `try` is gone.
2. The check of the leverage runs when the rungs without gamma = 1 lie at two values of gamma or more. Otherwise `leverage` is NaN and `has_high_leverage` is `False`, as for a ladder without a rung at gamma = 1.
3. `report_offset_rows` of `analysis/estimate.py` makes the three statements of a call about the rows that its quantity builds by offset. They are the line of the log with their number, the report of the dropped rows and the warning of few rows. `prepare_offsets` calls it for a call without pairs. `report_pair_rows` of `analysis/pairwise.py` calls it once for a call with pairs, on the rows of the first pair. Every pair builds its rows from the same series with the same offsets. The line of the log of such a call says "rows with every offset in the series of each pair of channels".
4. `engine.run` reads the second signal of a function with a third signal from the signals that the function passes by name. A call has the pairs of one recording when this second signal is missing.
5. `_trial` summarises the repeats of a trial with the warnings off as well.
6. The splits `'diagonal'` and `'antidiagonal'` refuse an image with H below 2 in the words of the refusal of `'horizontal'`.
7. `library_encoders` of `models/factory.py` gives the encoder of the library that embeds each side of the critic of a call, together with the setting that names it. Y follows X unless `encoder_y` names an encoder of its own. A side that a class of the caller embeds is left out. Both sides are left out under a critic of the library that embeds no side and under a critic of the caller. The three checks read the sides from this one function, for every configuration of a grid over `critic`, `encoder` or `encoder_y`. `_check_image_rows` of `analysis/task.py` checks the rows of four axes of X and of Y alike. A message names the signal with the word of its argument and advises the setting of the side, `encoder` for X and `encoder_y` for Y. The check of the time axis keeps its condition for Y. It reads Y only where the call names `encoder_y` (R143 below).
8. `n_splits` of `analysis/dimensionality.py` gives the splits that one estimate fits. `N_CHANNEL_SPLITS` is the number 5. The place that makes the splits reads it. `networks_per_estimate` multiplies by `n_splits`. `Analysis.networks` and `networks_of` take two more values, whether the call has a signal Y and the number of the channels of X. `engine._announce_call` passes both.
9. `dimensionality_steps` warns about `temporal_lag` in a call without `y` whose split is not `'lagged'`. A call with `y` keeps the warning that it had, since that warning names every setting of the split that the caller wrote. `check_precision_settings` of `analysis/precision.py` warns about `n_noise_draws` in a call whose corruption is not `'noise'`. It is the `check` of the entry of `coding_precision` in `ANALYSES`.

**Tests.** The step adds 90 cases in seven files. 73 of them fail on the code before the step. The other 17 pass on the code before the step as well, because they test what the step keeps. A line through every rung has a residual close to 0. The leverage is the shift of the intercept without gamma = 1. Eight of the ten calls of item 4 named their signals with the right word before the step. Four counts of `dimensionality()` were right before the step (`n_channel_splits=3`, a call with `y`, `'spatial'` and `first_side_channels`). Three calls that build no encoder of the library ran before the step. One of the three has `critic='concat'` with `encoder='tcn'` on two images. The other two have a critic of the caller. `TestComputeFitDiagnostics` of `tests/test_rigorous_diagnostics.py` gains six tests of items 1 and 2 (9 cases). The file also gains one test of the warning of item 2. One of the six compares `max_residual` with `OLSInfluence(...).resid_studentized_external` of statsmodels on 20 ladders of each of 4 layouts of rungs. `tests/test_dropped_windows.py` gains three tests of item 3 (7 cases). `test_a_message_names_each_signal_with_the_word_of_its_argument` of `tests/test_signals.py` covers item 4 (10 cases). `test_a_trial_says_nothing_about_a_repeat_of_its_own_that_produced_nothing` of `tests/test_permutation.py` covers item 5. `TestTheEncoderOfEachSide` of `tests/test_cnn2d.py` covers items 6 and 7 (37 cases). `test_a_single_row_or_column_raises` of the same file gains the two triangular splits. Two tests of `tests/test_modifiers.py` cover item 8 (19 cases). For rows, spike times, a record with time stamps and images, one of them counts the networks that a call trains and compares the count with the announced number. Two tests of `tests/test_settings_not_read.py` cover item 9 (4 cases).

Three tests that were there change. `test_the_number_of_networks_multiplies_every_part_of_a_call` of `tests/test_modifiers.py` passes the two new values of `networks_of` in two more assertions. `test_a_rung_far_from_the_line_sets_the_residual_flag` replaces `test_noisy_data_can_trigger_residual_warning`, a test that asserted nothing on the residual. `test_low_r2_does_not_trigger_fit_quality_warning` has other values. Its seeded values have a largest externally studentized residual of 2.92. The code before the step computed 1.35 for them, so the test passed although one residual lies above the threshold. The new values alternate by 0.05 around 0.93 and give a largest residual of 1.21 and an $R^2$ of 0.0, so the test asserts what its docstring says.

**Pages.** `reference/THEORY.md:160` said that the studentised residuals "behave badly under this weighted fit" and that the rungs at large $\gamma$ "have a large residual ratio $e_i/s$ even when the fit is valid". Both sentences described the number that the code computed before the step. The paragraph now gives the measured reason for which the largest studentised residual does not enter the test of reliability. A fit has one residual for each rung, up to 55 for the default range of $\gamma$. The largest of so many residuals often lies above `warn_residual_above` for a valid fit. `reference/MESSAGES.md` names the two settings of item 9 in the list of the settings without an effect. Its entry of the warning about rows of four axes has the heading `Model(...='...') received 4-D input` and says that the warning names the encoder with the setting of its side. `reference/INTERNALS.md` names `library_encoders` and the three values that `networks` reads. `reference/TESTING.md` names the tests in the rows of the seven files.

**Numbers.** `max_residual` of every rigorous result changes. `has_large_residual` changes with it. `leverage` and `has_high_leverage` change for a fit through two values of gamma. No estimate, no error and no value of `is_reliable` changes. A call with pairs of a quantity over time gains the statements about its rows. Of the 286 calls of the script of the step on the rows of each encoder, 9 stop with a message of the library where they stopped with an error of torch, 11 get the warning about rows of four axes before the same error, 39 run where they were refused and 12 lose a warning about rows of four axes. The number of networks that `dimensionality()` announces changes. Two kinds of call gain a warning about a setting that they do not read.

**Done when.** The 90 cases pass. The script of the step prints the lines of its docstring. No call of the script that ran before the step stops after it. The two records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/checks_and_messages_of_the_analyses.py` runs the calls of every item and prints what a user reads. Its docstring contains the output on the commit `16308bc` (219 lines) and after the step (232 lines). The script also runs the calls of R54 and of R146. The step does not change their lines.

Item 1. The script fits 1000 straight ladders of each of four kinds and compares `max_residual` with the largest externally studentized residual that statsmodels gives for the same fit.

| Ladder | `has_large_residual` before the step | `has_large_residual` after the step | `max_residual` over the studentized residual before the step (median) |
|---|---|---|---|
| gamma 1 to 5 (15 rungs), the same noise at every rung | 990 of 1000 | 472 of 1000 | 1.46 |
| gamma 1 to 5 (15 rungs), noise that grows with the root of gamma | 999 of 1000 | 374 of 1000 | 1.67 |
| gamma 1 to 10 (55 rungs), the same noise at every rung | 1000 of 1000 | 860 of 1000 | 2.01 |
| gamma 1 to 10 (55 rungs), noise that grows with the root of gamma | 1000 of 1000 | 657 of 1000 | 2.67 |

After the step the median of this ratio is 1.00 in each of the four kinds. The flag is then set in as many ladders as have a studentized residual of statsmodels above 2.5. The weights of the fit assume noise that grows with the root of gamma. Under this noise the flag is still set in 374 and in 657 of 1000 valid ladders (R147 below). `every_number_of_a_rigorous_result_in_two_units.py`, the second script of the step F-74, compares the record of the commit `16308bc` with the record after the step. 24 of its 726 numbers differ. They are the 8 values of `max_residual` and 4 values of `has_large_residual`, in bits and in nats. `max_residual` of `nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4]), estimator=nmi.Estimator('ksg'), seed=0)` was 2.580 and is 1.766, so its flag is no longer set. The largest of the 8 values was 4.121 and is 3.554. One value grows, from 2.644 to 2.720. The 4 flags that differ were set before the step and are not set after it.

Item 2. `fit_ladder` on the rungs 1.00, 0.99 and 0.99 at gamma 1, 2 and 2 with `min_fit_points=2` gave a leverage of 0.51, the flag `has_high_leverage` and the warning "Leaving out the rungs at gamma=1 shifts its intercept". It now gives a leverage of NaN, no flag and no such warning. `is_reliable` is `False` before and after the step. The warning "No linear region was found down to Rigorous(min_fit_points=2)" is the same.

Item 3. Two signals of two channels each have 60 samples with a pause of 370 samples in the middle. `transfer_entropy(source=x, target=y, history_window=5)` warns "375 of 425 rows were dropped (88%)" and "Only 50 rows reach the estimator". Before the step the same call with `pairwise=True` gave neither warning. It now gives both in the same words. So do the calls with `both_directions=True`, with a permutation test of two trials and with `conditional_transfer_entropy`. With `lag=2` the pairs warn "377 of 423 rows were dropped (89%)". With `history_window=[3, 5]` they warn "373 of 427 rows were dropped (87%)" once and say that the warning was raised 2 times. The pairs of one recording warn "374 of 425 rows were dropped (88%)" and name the signal `x`. Two signals with a pause of 60 and of 30 samples at different times drop 99 of 425 rows (23%). The call with pairs and the call without them say so in a line of the log and give no warning.

Item 4. Ten calls get a signal with one value that is NaN. The same ten calls then get a signal with a constant channel. Before the step `conditional_mi(a, bad, given=w, pairwise=True)` and `conditional_transfer_entropy(source=a, target=bad, given=w, pairwise=True)` started their refusal with "`x` holds 1 value that is NaN or infinite" and their warning with "The signal `x` has constant channel(s) [1]". They now name `y` and `target`, as the same calls without pairs do. The 16 other outcomes are the same before and after the step.

Item 5. `nmi.mi(x, y, n_repeats=2, permutation=nmi.Permutation(n_permutations=4))` on strongly dependent data returns 5.635 and 5.505 bits for its two repeats. Before the step it warned "1 of 2 repeats produced nothing (reported as 0) and are left out of estimate_mean and estimate_std". It gives no such warning now. The estimates and the `p_value` of 0.20 are the same.

Item 6. On an image of the shape (300, 1, 1, 8), `'diagonal'` and `'antidiagonal'` ran and returned 0.0 for both embedding sizes. They now stop with "dimensionality(channel_split_method='diagonal') needs H of 2 or more in the shape (N, C, H, W). `x` has H=1." `'horizontal'` and `'row_interleaved'` stop with this text before and after the step. `'vertical'` runs. An image that is one pixel wide has pixels in both triangles, so the triangular splits keep running on it.

Item 7. The script runs `nmi.mi` on six layouts of X and Y for 45 settings of the model, `conditional_mi` with an image as each of its three signals for 4 encoders and 4 calls with a grid. It prints one outcome for each of these 286 calls. 71 outcomes differ between the commit `16308bc` and the code after the step. No call that ran before the step stops after it.

| Outcome before the step | Outcome after the step | Calls |
|---|---|---|
| an error of torch | the refusal "reads no images" that names `y` | 5 |
| an error of torch | the refusal "reads images" that names `y` | 4 |
| an error of torch | the warning about rows of four axes and the same error of torch | 11 |
| the refusal "reads images" | the call runs | 13 |
| the refusal "reads no images" | the call runs | 6 |
| the refusal "needs rows with a time axis" | the call runs | 20 |
| the call runs with the warning about rows of four axes | the call runs without it | 12 |

The first three rows are calls that build the encoder (R58). `nmi.mi(rows, image, model=nmi.Model(encoder='cnn'))` stopped with "RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [32, 1, 6, 6]". It stops with "Model(encoder='cnn') reads no images. The rows of `y` have the shape (120, 1, 6, 6). Model(encoder_y='cnn2d') keeps their spatial structure. Model(encoder_y='mlp') reads their C×H×W values as one flat row." `nmi.mi(image, rows, model=nmi.Model(encoder='cnn2d'))` stopped with "RuntimeError: Given groups=1, weight of size [8, 3, 3, 3], expected input[1, 32, 3, 1] to have 3 channels, but got 32 channels instead". It stops with "Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). The rows of `y` are of the shape (120, 3)." The 11 calls of the third row use `deepsets`, `lru`, `tcn` or `transformer` on an image as Y. They get the warning that the same encoders get on an image as X. They still stop with the same error of torch (R142 below). The last four rows are calls that do not build the encoder that they name (R140). They are the calls under `critic='concat'`, with `custom_encoder=Flat` and with `custom_critic=Scores`. `Flat` and `Scores` are classes of the script. The text of one refusal changes in a call that it stopped before. "The rows of X have the shape" is now "The rows of `x` have the shape".

The session first left `custom_critic` out of `library_encoders`. The script then showed two calls that ran before and stopped. Both have a critic of the caller. One names `encoder='cnn'` on rows and an image. The other names `encoder='cnn2d'` on an image and rows. The session corrected the function and added the six cases of `test_a_critic_that_the_caller_builds_stops_for_no_encoder`. Two of them are these two calls.

Item 8. The table gives the number that `dimensionality(x, embedding_dims=[1, 2], reference_dim=4, n_restarts=1)` announces and the number of networks that it trains.

| Call | Announced before the step | Announced after the step | Trained |
|---|---|---|---|
| rows of 8 channels | 3 | 15 | 15 |
| rows of 8 channels, `warn_networks_above=2` | 3 | 15 | 15 |
| rows of 8 channels, `n_channel_splits=3` | 9 | 9 | 9 |
| rows of 3 channels | 3 | 9 | 9 |
| rows of 4 channels, `n_channel_splits=10` | 30 | 9 | 9 |
| rows of 2 channels | 3 | 3 | 3 |
| rows of 8 channels and `y` | 3 | 3 | 3 |
| rows of 8 channels, `channel_split_method='spatial'` | 3 | 3 | 3 |
| rows of 8 channels, `channel_split_method='lagged'`, `temporal_lag=5` | 3 | 3 | 3 |
| rows of 8 channels, `first_side_channels=[0, 1, 2]` | 3 | 3 | 3 |
| rows of 8 channels, `n_restarts=2`, `embedding_dims=[1, 2, 3]` | 8 | 40 | 40 |
| rows of 8 channels, `embedding_dims='auto'`, `confirm_steps=1` | at least 1 | at least 5 | 13 |
| rows of 8 channels, `sweep_grid={'hidden_dim': [8, 16]}` | 6 | 30 | 30 |
| spike times of 4 trains, `window_size=0.3` | 3 | 9 | 9 |
| a record of 4 channels with time stamps, `window_size=0.3` | 3 | 9 | 9 |
| rows of the shape (300, 5, 7) | 3 | 15 | 15 |
| images of 6 channels | 3 | 15 | 15 |
| images of 6 channels, `channel_split_method='horizontal'` | 3 | 3 | 3 |

With `warn_networks_above=2` the call gives the number in a warning. With `embedding_dims='auto'` the call announces a lower bound before and after the step.

Item 9. `dimensionality(x, temporal_lag=50)` and the same call with `channel_split_method='spatial'` now warn "These settings have no effect in this call and are ignored: dimensionality(temporal_lag=...) (dimensionality(channel_split_method='lagged') only)." The call with `channel_split_method='lagged'` gives no warning. The call with `y` keeps its warning "(with `y` every fit compares `x` and `y` and splits no channels)". `coding_precision(x, y, n_noise_draws=7)` and the same call with `corruption_method='rounding'` now warn "These settings have no effect in this call and are ignored: coding_precision(n_noise_draws=...) (coding_precision(corruption_method='noise') only)." The call with `corruption_method='noise'` gives no warning.

*Points that the practice of the library settles.* No written sentence covers the six points below. Each follows the way in which the rest of the library does the same thing. None changes an estimate.

1. The messages of a call with pairs report the rows of the first pair. Every pair builds its rows from the same series with the same offsets. The rows without a sample are marked for each signal as a whole (`MissingRows` of `data/offsets.py`), so every channel of a signal misses the same rows. `test_every_pair_of_a_quantity_over_time_reads_the_rows_of_the_first` tests it for two signals with pauses at different times.
2. The line of the log of a call with pairs ends "of each pair of channels". The same call uses these words in the line about its pairs, "the rows of each pair of channels are built from its own two channels".
3. The advice of a refusal for Y names `encoder_y`. `encoder` would change the encoder of X as well (`reference/USING.md:839`).
4. The two warnings of item 9 end with the setting that reads the value and the word "only", as "(Split(split_method='blocked') only)" of `validation.py` does.
5. The two new values of `networks_of` have defaults that describe a call with a signal Y. The defaults of its other values describe a call without pairs, without a second direction and without a permutation test.
6. A fit with fewer than two residual degrees of freedom has a `max_residual` of NaN. `leverage` is NaN where its check does not run. `_compute_fit_diagnostics` reports NaN for each diagnostic of a ladder of fewer than three rungs as well.

*Checks.* The whole suite passes on Python 3.13.18 (4124 passed and 2 skipped). `rules_as_checks.py` runs 1318 checks of 8 kinds on 638 recorded calls on the code of the step. None fails. The record of these 638 calls and the record of the 142 calls of `wider_record_of_calls.py` are the same as after the step F-74. The step F-75 changed no file of the package. Neither record contains a diagnostic of a fit, so the second script of the step F-74 compares these (item 1). The script of this step prints the 232 lines of its docstring on the final code. The session did not run the suite under Python 3.11 or 3.12 for this step.

### The findings of the step F-76

The step did not fix the entry R54. It found the eight entries R140 to R147 and repaired R140 and R141. Four entries join the points that wait for the owner. Three wait for the batch of their area.

R54 joins the points that wait for the owner, as point 16 of that part. Under `equalize_rows=True` every value of a list reads as many rows as the value with the fewest. `nmi.mi(x, y, window_size=[1, 40])` on a signal of 800 samples with a pause of 200 samples reports 1000 windows built and 800 kept for the window 1, a share of 0.800. With `equalize_rows=True` the estimator scores 19 rows for this window, the number of the window 40. The result then reports `n_windows_built` and `n_windows_retained` as `None` and a `retained_window_fraction` of 1.000 for it. The value with the fewest rows keeps its record (24 built, 19 kept, 0.792). `mi` with `lag=[0, 30]`, `active_information_storage` with `history_window=[1, 40]` and with `[1, 2]`, and `transfer_entropy` with `history_window=[1, 40]` show the same. `reference/USING.md:415` says "Every result reports the share of the windows that the call kept (`retained_window_fraction`) and the counts behind it (`n_windows_built`, `n_windows_retained`)." No written sentence says what these three values are for rows that `equalize_rows` cut. Three answers keep the library consistent. In the first the value keeps the record of its own windows, 1000 built and 800 kept, since the pause dropped the 200 others before the cut. In the second the record counts the windows of the stretch that the kept rows cover. In the third the cut counts as a loss, so the value reports 1000 built and 19 kept. Each answer changes three values of a result, so the owner chooses.

R140. *A call was checked against an encoder that it does not build.* The step repairs it as part of item 7.

R141. *A call with pairs and a third signal named its second signal `x`.* The step repairs it as item 4.

R142. *An encoder stops on rows of four axes after the warning that it flattens them.* `nmi.mi(image, rows, model=nmi.Model(encoder='tcn'))` warns "Model(encoder='tcn') received 4-D input of shape (120, 1, 6, 6). The encoder flattens the spatial axes H and W." It then stops with "RuntimeError: Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: [32, 1, 6, 6]". The four encoders that get the warning are `deepsets`, `lru`, `tcn` and `transformer`. Each of them stops at its first batch, in 29 of the 286 calls of the script. `plan/part2/2_moves_registries.md:344` says "The same fact makes the task refuse an image for `'cnn'` and only warn for a sequential encoder". The docstring of the check says that such an encoder "expects 3-D input and warns, because it fails at its first batch". Two answers keep the library consistent. In the first the call refuses with a message of the library, as it does for `'cnn'`. The sentence of the plan then changes. In the second the encoders flatten H and W as the warning says. The call then returns a number where it stops today. The entry joins the points that wait for the owner, as point 18 of that part.

R143. *A sequential encoder is checked on Y only where the call names `encoder_y`.* `nmi.mi(x, y, model=nmi.Model(encoder='gru'))` with X of the shape (120, 3, 4) and Y of the shape (120, 3) runs. The encoder of Y is `gru` as well, although Y has no time axis. The same call with X of the shape (120, 3) stops with "Model(encoder='gru') needs rows with a time axis." `nmi.Model(encoder='mlp', encoder_y='gru')` with the same Y stops with the text for `y`. The step keeps the condition. `reference/USING.md:839` says "`encoder` sets the encoder of both sides." Two written rules give different answers. Under rule 6 of `CLAUDE.md` the call refuses rows of Y without a time axis whenever a sequential encoder embeds Y, as it refuses them for X. That answer stops calls that return a number today. Under decision 1 of `CLAUDE.md` the call runs for X as it runs for Y today, because the library refuses only what it cannot do. The entry joins the points that wait for the owner, as point 19 of that part.

R144. *An image in a quantity of three signals stops with an error of torch.* `conditional_mi(image, rows, given=rows)` and `conditional_mi(rows, rows, given=image)` stop with an error of torch for `encoder='cnn'`, `'mlp'` and `'tcn'`, before and after the step. The joint term of such a quantity reads two signals together on the side of X. `_input_sizes` of `analysis/task.py` reads each of the two as rows of three axes and checks neither. Principle 2 settles the point, as it settles item 7. It waits for the batch of the models.

R145. *`Model(encoder=...)` beside `Model(custom_encoder=...)` gets no warning.* The class of the caller embeds the side, so the call does not read the name. Under `critic='concat'` and with `custom_critic` the call names `Model(encoder=...)` among the settings without an effect. Under principle 3 this call gets the same warning. The encoder of a side is also resolved in several places: `spec_x` and `spec_y` of `models/factory.py`, `analysis/task.py`, three places of `validation.py` and the triangular splits of `analysis/dimensionality.py`. `library_encoders` is now the one place for the checks of the rows. The entry waits for the batch of the settings and of the one home.

R146. *A term whose columns are all constant stops with the message of a setting that the caller did not write.* `nmi.active_information_storage(constant, history_window=2, estimator=nmi.Estimator('ksg'))` warns "The signal `x` has constant channel(s) [0]." It then stops with "KSG needs 4 neighbours for each row (nmi.Estimator('ksg', n_neighbors=4)) among the rows more than 149 rows away in time (nmi.Estimator('ksg', exclusion_window=149))." `transfer_entropy(source=a, target=constant, history_window=2)` and `nmi.mi(constant, constant)` stop in the same way. `exclusion_window='auto'` reads the autocorrelation time of the rows. `autocorrelation_time` of `estimators/ksg.py` leaves out the columns without variance. With no column left, the mean over the columns is NaN and never falls below $1/e$, so the function returns half of the number of the rows. The call then also gives two warnings of numpy, "Mean of empty slice" and "invalid value encountered in scalar divide". It returns 149 for 298 constant rows and 0 for a constant column beside a column of white noise. With `exclusion_window=0` the two calls over time run and return 0.0000 and 0.0119 bits. A term with a constant column beside a column that varies runs, as `nmi.mi(a, constant)` and `transfer_entropy(source=constant, target=a)` show. The pairs of a quantity over time stop as a whole when one channel of the target is constant. `reference/THEORY.md:98` defines the value of `'auto'` and says "Independent rows give 0." It gives no value for rows that are all the same. Decision 1 of `CLAUDE.md` says "The library refuses only what it cannot do." The two calls over time run with `exclusion_window=0`. The entry waits for the batch of the estimators.

R147. *`has_large_residual` is set for many valid fits at the default of `warn_residual_above`.* After the step the flag is set in 374 of 1000 valid ladders of 15 rungs and in 657 of 1000 valid ladders of 55 rungs, the number of the default range of gamma. Their noise follows the weights of the fit. The flag is set more often for a ladder of more rungs, because a fit has one residual for each rung and the flag reads the largest of them. The flag is informational and does not enter `is_reliable`. `reference/PARAMETERS.md:279` gives the default of 2.5. Two answers keep the library consistent. In the first the default and the flag stay. `reference/PARAMETERS.md` then says what the flag means for a ladder of many rungs, as `reference/THEORY.md:160` does after this step. In the second the threshold follows the number of the rungs. The second answer changes `has_large_residual` of the results. The entry joins the points that wait for the owner, as point 17 of that part. It is the least urgent of the four.

### F-77 The models and the estimators leave out a column of one value, give the reason when they stop and run the settings that they accept

**Why.** The entries R66 to R69 are the faults of the estimators and of the models that return a wrong number or stop a call with an error of torch. The step F-76 added the entries R144 and R146 to this batch. A written rule or the practice of the library settles the six, apart from two parts. No written sentence says whether a KSG call on rows without a column that varies runs. Two written sentences give different answers on rows with another number of values in a channel in `extract_embeddings`. Both parts wait for the owner (the part "The findings of the step F-77" below). The six items below keep their numbers through every paragraph of this step.

1. *A channel of one value in rows of 64 bits (R66).* `_correlation` of `estimators/gaussian.py` took a channel as constant when its standard deviation was exactly 0. `autocorrelation_time` of `estimators/ksg.py` left out a column whose variance was not above 0. In 64 bits the mean of 2000 values of 0.1 is not 0.1, so the standard deviation of such a channel is 1.39e-17. `gaussian_mi` divided the channel by this spread and returned 6.5612 nats for independent rows. `autocorrelation_time` read the channel as fully correlated in time, so `ksg_mi` stopped with the message of too few neighbours. A function of the library passes rows of 32 bits to its estimator. The same rows in 32 bits gave 0.0000 nats. The fault therefore showed in a direct call of `gaussian_mi`, `gaussian_cmi`, `ksg_mi` and `ksg_cmi` on rows of 64 bits.
2. *The message of a KSG call on rows without a column that varies (R146).* `Estimator('ksg', exclusion_window='auto')`, the default, reads the autocorrelation time of the rows. `autocorrelation_time` leaves out the columns that do not vary. When no column was left, the mean over the columns was NaN and never fell below $1/e$, so the function returned half of the number of the rows. `nmi.active_information_storage(constant, history_window=2, estimator=nmi.Estimator('ksg'))` on 300 constant samples then stopped with "KSG needs 4 neighbours for each row ... among the rows more than 149 rows away in time (nmi.Estimator('ksg', exclusion_window=149))". The message names a value of a setting that the caller did not write. The call also gave 148 warnings of NumPy of each of two kinds.
3. *Rows of another form in `extract_embeddings` (R67).* `extract_embeddings` read the first row before the others and turned a `RuntimeError` of torch into a `ValueError` with the form of the rows of the training. Rows with other channels gave no error of torch in two cases. The scaling of the input repeats a row of one channel for every channel of the training. An encoder that flattens its rows reads the values of other channels in the place of its own. Such a call returned embeddings. An `IndexError` of torch passed through as it was.
4. *Four settings of a model that a call accepts (R68).* (a) Under `Model(use_decoder=True)` the MLP decoder rebuilds the side of an MLP encoder and of an encoder without a decoder of its own. That decoder returns the values of each channel on one axis, `(batch, channels, height * width)` for an image. The loss compared this tensor with the image of four axes and stopped with "The size of tensor a (36) must match the size of tensor b (6)". For an image of one row of pixels torch broadcast the two shapes, so the loss compared each image with the reconstruction of every row of the batch. The decoder of a part of X in a quantity of three signals did not get the height and the width of its part. (b) `Chomp1d` of the TCN removes the padding at the end of a row with `x[:, :, :-chomp_size]`. A kernel of one sample pads nothing, so the slice `[:-0]` returned no value and the call stopped with "Calculated padded input size per channel: (0)". (c) The table of the positions of the transformer fills its odd columns with as many cosines as it has sines. An odd `hidden_dim` has one odd column fewer, so the call stopped with "The expanded size of the tensor (7) must match the existing size (8)". (d) `LockedDropout` of the LRU divides its mask by `1 - p`. At `dropout=1.0` it divided zero by zero, so the network returned NaN and the call returned no estimate.
5. *The value of `clip` in a direct call of `smile_lower_bound` (R69).* The function read `clip` without a check. `clip=True` returned -1.1358 nats, `clip=-1.0` returned 0.2836 nats and `clip=float('nan')` returned NaN on the scores of the script. A string that is not `'none'` and a list stopped with "bad operand type for unary -". `nmi.Estimator('smile', clip=...)` refuses each of these values with the reason.
6. *An image among the three signals of a quantity (R144).* The joint term of `conditional_mi` and of `interaction_information` embeds two signals on the side of X, each with a branch of the encoder of X. The checks of the step F-76 read the rows of `x` and of `y`. The third signal went unchecked. `_input_sizes` of `analysis/task.py` read each part of the pair as rows of three axes, so an image as a part stopped the call with an error of torch such as "addmm: mat1 and mat2 shapes cannot be multiplied (64x36 and 6x8)".

**Rule.** For item 1, `reference/MESSAGES.md:178` says "A constant channel carries no information." The docstring of `_correlation` said on the commit `b41fd5f` "A channel without variance keeps a row and a column of zeros, so the ridge alone is its entry on the diagonal." The entry "the ridge of the Gaussian estimator cancels between the blocks, and the estimator checks its options" of `CHANGELOG.md` says "A channel with its copy, a channel with a constant one and Y scaled by 100 now give the value of the channel alone (`tests/test_gaussian_estimator.py`)." For KSG, `reference/THEORY.md:98` says "`exclusion_window='auto'` uses the autocorrelation time of the rows. This is the first lag at which the autocorrelation of the columns, averaged over the columns, falls below $1/e$, minus one. Independent rows give 0." The code before the step left out a column whose variance was not above 0. The item changes the number that a direct call on rows of 64 bits returns. These sentences cover that number. Rows of 32 bits follow them before the step, so the item does not wait for the owner.

For item 2, principle 2 of `plan/part2/README.md` says "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." Principle 5 says of a message "It says what the call received and what the library needs, in the names of the finished library." The call stopped before the step and stops after it. The item changes its message. Whether such a call stops is the part that waits for the owner.

For item 3, the docstring of `extract_embeddings` says "Rows of another form than the rows of the training raise ``ValueError`` with the form of both." `reference/USING.md:133` says "It cuts no window, so the rows must have the form of the rows that the network was trained on." The paragraph "As executed" of the step F-23 says "Rows of another form stop the call with the form of the rows of the training, as in "It was trained on rows of X with 5 channels of 3 values"" (`plan/part2/6_audit_fixes.md:1601`). The message of the refusal names the channels and the values of each channel. The item applies these sentences to the channels. Rows with another number of values in a channel are the part that waits for the owner.

For item 4, `reference/USING.md:969` says "`Model(use_decoder=True)` adds a decoder that reconstructs each input from its embedding." It also says "The decoder mirrors the encoder: an MLP, CNN, CNN2D, GRU, LSTM, LRU, TCN or transformer decoder for the matching encoder, and an MLP decoder with a warning for the others." `reference/MESSAGES.md:325` says "An MLP decoder rebuilds that side for the reconstruction loss, so the loss does not mirror the encoder." `reference/PARAMETERS.md:135` gives `kernel_size` as "Kernel width of the CNN, CNN2D and TCN encoders." Its entry in `BASE_PARAMS_SCHEMA` takes every whole number of at least 1. `reference/PARAMETERS.md:138` gives `n_heads` as "Attention heads of the transformer encoder." The call refuses a `hidden_dim` that is no multiple of `n_heads` and takes every other width of at least 1. `reference/PARAMETERS.md:139` gives `dropout` as "Dropout after each hidden layer of an MLP, inside each block of the LRU, TCN and transformer encoders, and between the stacked layers of a GRU or LSTM." Its entry takes every number from 0.0 to 1.0. Principle 2 says "The library never refuses a call because the call is expensive or unwise. It announces the cost, warns, and runs." The CNN runs with a kernel of one sample. The MLP, the GRU, the LSTM, the TCN and the transformer run with a dropout of 1.0. Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault".

For item 5, `reference/PARAMETERS.md:242` gives `clip` as "An option of `'smile'`. The scores of the unpaired samples are clipped to `[-clip, clip]` in the normalising term. `'none'` switches the clip off." The entry R69 says "The direct calls of `ksg_mi` and `gaussian_mi` check their options." Both read the entry of each option with `places.check_value`, as a call through `nmi.Estimator` does. Rule 6 gives the direct call of `smile_lower_bound` the same check.

For item 6, `reference/USING.md:880` says "Every term of such a difference encodes X with one branch per part of X and one small MLP head on top (`BranchedEncoder`)." It also says "Each branch is the encoder that `encoder` or `custom_encoder` names." The encoder of X therefore embeds the third signal. The checks of X refuse with a message of the library. Rule 6 gives the third signal and each part of the pair the checks of the rows of four axes. The entry R144 says "Principle 2 settles the point, as it settles item 7." Item 7 of the step F-76 gave Y the checks of X.

**Change.**
1. `columns_without_variance` of `transforms.py` says which columns of an array have one value in every row. It compares the largest value of a column with its smallest. `_correlation` gives each such column a row and a column of zeros. `autocorrelation_time` leaves each such column out before it centres the others. The line that leaves out a column whose variance is not above 0 stays.
2. `autocorrelation_time` raises a `ValueError` when two or more rows have no column that varies. The message names `exclusion_window='auto'`, says that no column of the rows varies and names the two ways on, rows that vary or a number as `exclusion_window`. Fewer than two rows give 0, as before the step.
3. `extract_embeddings` reads the first row, then compares the channels of each part of X and of Y with the channels of the training. Rows with a channel axis must have that many channels. Flat rows must have as many values as the rows of the training had in all. An array of one axis is refused. An `IndexError` of torch becomes the same `ValueError` as a `RuntimeError`, for the first row and for every batch.
4. (a) `Trainer._decoder_loss` flattens the axes of an image that the reconstruction has on one axis. `_input_sizes` of `analysis/task.py` gives the height and the width of each part of a pair. `_decoders` passes them to the decoder of the part. (b) `Chomp1d` returns its rows unchanged when it has nothing to remove. (c) The table of the positions takes as many cosines as it has odd columns. (d) `LockedDropout` returns zeros at `p=1`, as `nn.Dropout(1.0)` does. The zeros keep the path of the gradient.
5. `smile_lower_bound` checks `clip` against the entry of the setting with `places.check_value`. The message starts with "smile_lower_bound(clip=...)".
6. `_input_sizes` reads the roles of the streams of a task. It makes the check of rows of four axes for each part of a pair and names the part with the word of its argument. The loop of the checks in `engine.py` reads the third signal with the encoder of X, after the rows of `x` and of `y`. An encoder that reads images only refuses there a third signal that is no image. The check of the time axis is not made for the third signal (R143).

**Tests.** The step adds 52 cases in eight files. 43 of them fail on the code before the step. The other 9 pass on the code before the step as well, because they test what the step keeps. The constant channel in rows of 32 bits left the value of `gaussian_mi` unchanged. `smile_lower_bound` took every form of `clip` that the entry takes. Without the scaling of the input, the CNN, the GRU, the TCN and the transformer refused rows with other channels. The transformer took the widths 1 and 16. A network with `critic='concat'` refused rows of any form with "gives no embedding of either side". `tests/test_gaussian_estimator.py` gains one test of item 1 (2 cases), `tests/test_preprocessing.py` one test of `columns_without_variance` and `tests/test_ksg.py` three tests of items 1 and 2. `tests/test_estimators.py` gains two tests of item 5 (8 cases). `tests/test_embedding_extraction.py` gains four tests of item 3 (16 cases). `tests/test_decoders.py` gains the class `TestADecoderOnImages` with four tests of item 4 (10 cases), `tests/test_models.py` three tests of item 4 (8 cases) and `tests/test_cnn2d.py` four tests of item 6.

**Pages.** `reference/USING.md` says in three places what the step changes. `extract_embeddings` stops when the network cannot read the rows or when the rows have other channels than the rows of the training. The encoder of X embeds the third signal, so an image as the third signal is checked as an image of `x` is. An MLP decoder rebuilds an image as the values of each channel in one row. `reference/THEORY.md:98` says that a column with one value in every row takes no part in the average of the autocorrelation. `reference/MESSAGES.md:212` says that an image as the third signal gives the warning about rows of four axes with `encoder`. `reference/TESTING.md` names the tests in the rows of the eight files.

**Numbers.** A direct call of the Gaussian estimator on rows of 64 bits with a channel of one value returns the value of the other channels. A direct call of KSG on such rows runs. A KSG call on rows without a column that varies stops with another message. No estimate of a call on channels that vary changes. Of the 207 calls of `extract_embeddings` in the script of the step, 29 stop with the `ValueError` of the library after the step and not before it. 19 of them returned embeddings with other values, 8 stopped with an error of torch and 2 returned the embeddings of the training. Of the 48 calls of item 4, 23 run where they stopped with an error of torch. The reconstruction loss of an image of one row of pixels changes. Of the 113 calls of item 6, 5 run where they stopped with an error of torch and 13 stop with a message of the library where they stopped with an error of torch. 38 more get the warning about rows of four axes before the same error of torch.

**Done when.** The 52 cases pass. The script of the step prints the lines of its docstring. No call of the script that ran before the step stops after it, apart from the calls of `extract_embeddings` that item 3 names. The two records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/rows_that_a_model_or_an_estimator_cannot_read.py` runs the calls of every item and prints what a user reads. Its docstring contains the output on the commit `b41fd5f` (676 lines) and after the step (708 lines). The script also runs the calls of the entries R148 to R151. The step does not change their lines. `a_channel_of_one_value_in_rows_of_32_bits.py` in the same folder scans 400 pairs of channels of one value in rows of 32 bits.

Item 1. X has a channel of noise and a channel of the value 0.1. Y has independent noise and a channel of the value 0.3. Each has 2000 rows of 64 bits.

| Call | Before the step | After the step | Without the constant channels |
|---|---|---|---|
| `gaussian_mi(x, y)` | 6.5612 nats | 0.0000 nats | 0.0000 nats |
| `gaussian_cmi(x, y, z)`, Z with a channel of the value 0.7 | 0.1438 nats | 0.0000 nats | 0.0000 nats |
| `ksg_mi(x, y)` | stops, "more than 1000 rows away in time" | -0.0005 nats | -0.0002 nats |
| `ksg_cmi(x, y, z)` | stops in the same way | -0.0188 nats | -0.0065 nats |
| `gaussian_mi(x, y)`, Y is X plus noise | 6.9013 nats | 0.3401 nats | 0.3401 nats |
| `ksg_mi(x, y)`, Y is X plus noise | stops in the same way | 0.3136 nats | 0.3399 nats |

The same rows in 32 bits give the values of the column "After the step" before the step as well. The scan of the second script finds no pair of channels of one value in rows of 32 bits that changes `gaussian_mi` by more than 1e-6 nats, before and after the step. `nmi.mi` and `conditional_mi` on these rows return the same values before and after the step, 0.0000 bits with the Gaussian estimator and 0.0052 and 0.0000 bits with KSG. A KSG value with a constant channel differs from the value without it, 0.3136 against 0.3399 nats. With `gaussianize=True` KSG gives each column tie-breaking noise and maps it through its ranks to a standard normal, so a constant column becomes a column of noise. The call warns "KSG assumes continuous values, and 100% of X's values in column 1 tie with another row's". Signals of the scale 1e-12 give 0.3509 nats (Gaussian) and 0.3645 nats (KSG) before and after the step, the values of the same signals in the unit 1.

Item 2. Three constant signals and a signal of noise have 300 rows. `ksg_mi(constant, constant)` and `ksg_cmi(constant, constant, constant)` stopped with the message of too few neighbours that names `exclusion_window=150`. In 32 bits each also gave 149 warnings "Mean of empty slice" and 149 warnings "invalid value encountered in scalar divide". They now stop with "KSG takes its exclusion window from the autocorrelation time of the rows (nmi.Estimator('ksg', exclusion_window='auto'), the default). No column of these rows varies, so the rows have no autocorrelation time. Rows that do not vary carry no information. Give the call rows that vary, or a number as exclusion_window in nmi.Estimator('ksg', ...)." No warning of NumPy is left. `nmi.mi(constant, constant)`, `active_information_storage(constant, history_window=2)` and `transfer_entropy(source=noise, target=constant, history_window=2)` with `estimator=nmi.Estimator('ksg')` stop with the same text. With `exclusion_window=0` the direct calls return -0.0357 and -0.0220 nats and the three calls of the library return 0.0089, 0.0000 and 0.0000 bits, before and after the step. `ksg_mi(noise, constant)` in 64 bits stopped before the step and returns -0.0100 nats after it (item 1). `gaussian_mi(constant, constant)` in 64 bits returned 6.5612 nats and returns 0.0000 nats (item 1).

Item 3. The script calls `extract_embeddings` 207 times, on networks of seven encoders with and without the scaling of the input, on rows of two axes, on a network of images, on the network of a joint term and on DeepSets.

| Outcome before the step | Outcome after the step | Calls |
|---|---|---|
| Embeddings with other values than the form of the training gives | `ValueError` of the library | 19 |
| `IndexError` of torch | `ValueError` of the library | 5 |
| `RuntimeError` of torch | `ValueError` of the library | 3 |
| The embeddings of the form of the training | `ValueError` of the library | 2 |
| `ValueError` of the library | The same | 107 |
| Embeddings on rows of the form of the training | The same | 32 |
| Embeddings with other values | The same | 24 |
| The embeddings of the form of the training | The same | 15 |

The 19 calls gave rows with one channel to a network of 3 or of 2 channels under the scaling of the input (14 calls), rows with the two axes exchanged to an MLP without the scaling, flat rows of one value to an MLP of 4 channels, a part with one channel to the network of a joint term (2 calls) and one train to a DeepSets network of three trains. The 2 calls gave rows of the shape (5, 6, 6) to an MLP that was trained on images of the shape (1, 6, 6). The rows have 6 channels where the training had 1. Of the 24 calls that still return other values, 20 gave rows with more or fewer values in a channel to a GRU, an LSTM, a TCN, a transformer or an LRU. The other 4 gave images of another size to `cnn2d`. Of the 15 calls that still return the embeddings of the training, 13 gave an MLP flat rows or the same values on other axes. The other 2 gave DeepSets rows with other slots of padding. A network with `critic='concat'` refuses rows of any form with "Model(critic='concat') gives no embedding of either side", as before the step.

Item 4. (a) `nmi.mi(image, rows)` under `Model(encoder='mlp', use_decoder=True)` on images of the shape (1, 6, 6) runs and reports a reconstruction loss of 0.0020. So do the calls with an image as Y and as both signals, with the outputs `'softmax'`, with a class of the caller that reads an image as one flat row, with images of the shape (1, 4, 9) and under `cnn2d` with `encoder_y='mlp'`. `conditional_mi(image, rows, given=image)` runs under both encoders. For an image of one row of pixels, of the shape (1, 1, 8), the reconstruction loss was 0.002168 and is 0.002167, the loss of the same values as rows of the shape (1, 8). The loss of a reconstruction that equals each of four such images with the values 0, 1, 2 and 3 was 2.5000 and is 0.0000. (b) `Model(encoder='tcn', kernel_size=1)` runs with and without a decoder and returns 0.0015 bits. (c) `Model(encoder='transformer')` runs for `hidden_dim=15, n_heads=3` (0.0263 bits), for 9 and 3, for 5 and 1 and for 5 and 5. `hidden_dim=15, n_heads=4` keeps its refusal "nmi.Model(hidden_dim=...) must be a multiple of nmi.Model(n_heads=4). It is 15." (d) `Model(encoder='lru', dropout=1.0)` returns 0.0007 bits. Of the 48 calls, 24 stopped with an error of torch before the step. 23 of them run. The other one, `conditional_mi(image, rows, given=rows)` under `cnn2d`, stops with "Model(encoder='cnn2d') reads images" for the rows of `given` (item 6).

Item 5. `smile_lower_bound(scores, clip=True)`, `clip=[5.0]` and `clip=torch.tensor(5.0)` raise a `TypeError`. `clip=-1.0`, `clip=float('nan')`, `clip='None'` and `clip='off'` raise a `ValueError`. Each message reads "smile_lower_bound(clip=...) must be a number of at least 0.0 or 'none'. It is ...". The values that the entry takes return what they returned before the step. 5.0, 5, `None`, `np.float32(5.0)` and `np.int64(5)` return -3.3213 nats. `'none'` and `float('inf')` return -5.7088 nats. `torch.tensor(5.0)` returned -3.3213 nats before the step. `nmi.Estimator('smile', clip=torch.tensor(5.0))` refuses it before and after the step. The check takes 0.74 microseconds in a call.

Item 6. The script runs 113 calls of `mi`, `conditional_mi` and `interaction_information` with an image as one of the signals, under nine encoders of the library and under `resnet18` of torchvision.

| Outcome before the step | Outcome after the step | Calls |
|---|---|---|
| Error of torch | Runs (the MLP reads an image as `x`, as `given` or as `w`) | 5 |
| Error of torch | Refusal "reads no images" that names `x` (6), `given` (2) or `w` (2) | 10 |
| Error of torch | Refusal "reads images" that names `given` (2) or `w` (1) | 3 |
| Error of torch | The warning about rows of four axes, then the same error of torch | 38 |
| Refusal "needs rows with a time axis" | The same | 16 |
| Runs | The same | 14 |
| The warning about rows of four axes, then an error of torch | The same | 14 |
| Another refusal of the library | The same | 13 |

The 38 calls have an image as a part of X under `tcn`, `transformer`, `lru` or `deepsets` (8 calls each) or as the third signal under `gru` or `lstm` (3 calls each). The warning says that the encoder flattens the spatial axes. The call then stops in torch. This is the entry R142. It waits for the owner. `conditional_mi(image, rows, given=image)` under `resnet18` runs and returns 0.0001 bits.

*Points that the practice of the library settles.* No written sentence covers the six points below. Each follows the place that it names.

1. `columns_without_variance` is the one place that says which columns have one value in every row. The two estimators asked this question in two formulas before the step. The first form of the fix read `constant_channels`, the judgement of the transforms. It compares the spread of a channel with the largest of its stream. With it `gaussian_mi` of a channel at a share of 1e-8 of the largest spread fell from 0.336 to 0.0 nats. The step names no such change, so the fix asks the question that the code asked before the step. Whether the Gaussian estimator follows the judgement of the transforms is the entry R150.
2. `LockedDropout` returns zeros at `p=1`. `nn.Dropout(1.0)` does so in the other encoders.
3. `extract_embeddings` reads the first row before it compares the channels. A network with `critic='concat'` therefore keeps its refusal for rows of any form, as before the step.
4. The check of the third signal comes after the checks of `x` and of `y`. A call with two faults therefore keeps the message that it gave before the step.
5. The third signal gets no check of the time axis. The check of Y has a condition that waits for the owner (R143), and the step does not widen it.
6. A row of five axes is read as before the step (`_flat_size` of `analysis/task.py`). It stops with an error of torch under `mlp` (R151).

*Checks.* The 52 cases pass. The whole suite passes with 4176 passed and 2 skipped. The first run of the suite failed in one test of the step F-76, `test_the_pairs_of_one_recording_and_of_a_conditional_quantity_say_which_rows_they_dropped`. Its call builds a row with a NaN (R152 below). The first form of item 1 kept a column with a NaN in the average, so `autocorrelation_time` returned half of the number of the rows and the call stopped. The code before the step left such a column out, because its variance is not above 0. The step names no change for such a column, so the line stays. A second script ran 163 calls before and after the step. Their rows have a NaN, an infinite value, the scale 1e-200 or 1e200, or a column of two values. Three outcomes differ. All three are the changes of items 1 and 2 on rows with a constant column. `rules_as_checks.py` runs 1318 checks of 8 kinds on 638 recorded calls. None fails. The record of its calls and the record of `wider_record_of_calls.py` (142 calls) are the same before and after the step.

### The findings of the step F-77

The step repairs the entries R66 to R69 and R144, and the message of R146. It found the entries R148 to R153. Two parts of the entries that it repairs and two of the new entries join the points that wait for the owner. Four new entries wait for a step of their own.

R146 joins the points that wait for the owner, as point 20 of that part. After the step a KSG call with `exclusion_window='auto'` on rows without a column that varies stops and says why. `reference/THEORY.md:98` gives no value of `'auto'` for such rows. Two answers keep the library consistent. In the first the value is 0, so the call runs as it runs with `exclusion_window=0`. `ksg_mi(constant, constant)` then returns -0.0357 nats. `nmi.mi(constant, constant, estimator=nmi.Estimator('ksg'))` returns 0.0089 bits. `active_information_storage(constant, history_window=2)` and `transfer_entropy(source=noise, target=constant, history_window=2)` return 0.0000 bits. Decision 1 of `CLAUDE.md` says "The library refuses only what it cannot do." The Gaussian estimator returns 0.0000 on the same rows. The check of the signals has warned by then that the signal has constant channels. In the second the rows have no autocorrelation time, so the call stops with the reason, as it does after this step.

R67 joins the points that wait for the owner, as point 21 of that part. After the step `extract_embeddings` refuses rows with other channels than the rows of the training. It still returns embeddings for rows with another number of values in a channel when the network can read them. A GRU, an LSTM, a TCN, a transformer and an LRU read a window of another length. `cnn2d` reads an image of another size. DeepSets reads rows with other slots of padding and returns the embeddings of the rows of the training, because a slot of padding contains no spike. The docstring says "Rows of another form than the rows of the training raise ``ValueError``". Principle 2 says "The library refuses a call only when it cannot give it a meaningful answer". The number of the slots of spike times follows the recording, so a refusal by the number of the values would stop the embedding of the windows of another recording. Three answers keep the library consistent. In the first the call stays as it is. The docstring then says that the channels are compared. In the second the call refuses another number of values for windows and for images and keeps reading other slots of padding. In the third it refuses every other number of values. The docstring also gives flat rows `(n_samples, input_dim_x)` as the form for an MLP. Such rows are refused for a network that was trained on several channels with the scaling of the input, before and after the step.

R142 and R143 gain a case each. After the step an image as the third signal gets the warning of R142 under `gru` and `lstm` as well, before the same error of torch. The third signal gets no check of the time axis, so the answer to R143 decides it together with Y.

R148. *The tie-breaking noise of a direct call of KSG is the first draw of the seed 0.* `ksg_mi` and `ksg_cmi` without `seed` draw their noise from `np.random.default_rng(0)`. The docstring of `estimators/ksg.py` says "A call without a seed draws the noise from the seed 0." The function draws the noise of X first and the noise of Y second. A caller who drew the data from the same generator can therefore pass the noise itself. X is the second draw of `np.random.default_rng(0).standard_normal((300, 1))`. Y is constant. `ksg_mi(x, y, exclusion_window=0)` returns 4.4460 nats, because the noise that breaks the ties of Y is X. With `seed=1` it returns -0.0342 nats. With Y as labels of three values the call returns 2.1212 nats. With `seed=1` it returns 0.0161 nats. With X as the first draw of that generator or as a draw of the seed 148 the four calls return between -0.0373 and 0.0333 nats. A function of the library gives each term a seed of its own. `nmi.mi` on the same signals returns 0.0000 to 0.0055 bits. Two answers keep the library consistent. In the first the seed 0 stays. The docstring then warns about data from the same generator. In the second a call without `seed` draws its noise from a seed that no caller writes by chance. The numbers of the direct calls without `seed` then change in their last digits. The entry joins the points that wait for the owner, as point 22 of that part.

R149. *The judgement of the transforms misses a signal of 64 bits whose channels are all constant.* The docstring of `constant_channels` of `transforms.py` says that the constant channels are "those whose spread is no more than :data:`CONSTANT_SHARE` of the largest, and every channel when none varies." One channel of the value 0.1 in 2000 rows of 64 bits has a standard deviation of 1.39e-17. The largest spread of the signal is then above 0, so `constant_channels` says that the channel varies. `Standardize` divides by that spread and gives -1 in every row. `nmi.mi(constant, noise, estimator=nmi.Estimator('gaussian'))` gives no warning "has constant channel(s)". It warns about `warn_offset_above` and about `warn_constant_fraction_above`. For the value 5.0 the standard deviation is 0 and the warning comes. On rows of 32 bits the call gives the warning for each of the values 0.1, 0.3, 0.7 and 5.0. The estimate is 0.0000 bits in every case. The docstring settles the point. The entry is repaired in the step F-81.

R150. *A channel that the check of the signals calls constant gives the Gaussian estimate its value.* X has a channel of the scale 1 and a channel of the scale 1e-9. Y is the small channel plus noise, in 4000 rows. The check warns "The signal `x` has constant channel(s) [1]. They carry no information". `nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))` returns 0.5187 bits, the value of the small channel alone. `nmi.mi(x, y, estimator=nmi.Estimator('ksg'))` returns 0.0000 bits, because `Standardize` leaves the channel unscaled. At the scales 1e-6 and 1e-8 both estimators read the channel (0.5187 and 0.5294 bits). The check then warns about the spread of the scales. The transforms call a channel constant when its spread is no more than a share of 1e-8 of the largest of its stream (`CONSTANT_SHARE` of `transforms.py`). No reference page states this share. Two answers keep the library consistent. In the first the Gaussian estimator follows the judgement of the transforms, as KSG and the networks do through the scaling. The call above then returns 0.0000 bits. In the second the estimator keeps reading every channel that varies. The warning then no longer says that such a channel carries no information. The entry joins the points that wait for the owner, as point 23 of that part.

R151. *Rows of five axes stop with an error of torch under an MLP.* `nmi.mi(x, y, model=nmi.Model(encoder='mlp'))` with X of the shape (200, 1, 2, 3, 4) stops with "RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 2x8)". `cnn2d` and `gru` refuse the same rows with a message of the library. `reference/USING.md:358` names the rows that a call passes on, windows of three axes and "4-D data are passed on unchanged". Principle 2 settles that a call that stops gives the reason. No written sentence says what a call does with rows of five axes, so the entry joins the points that wait for the owner, as point 25 of that part.

R152. *The pairs of one recording keep a row that reads a missing sample.* A recording of two channels has 60 samples with a pause of 371 sample periods after the first 30. `nmi.transfer_entropy(x, pairwise=True, history_window=5, estimator=nmi.Estimator('ksg'), seed=1)` builds 51 rows for the pair from channel 0 to channel 1. Row 25 has the five samples before the pause as its past and NaN as the future of the target. The call warns "374 of 425 rows were dropped (88%)" and returns 0.0 bits. The same two channels as `source` and `target` drop 375 rows, build 50 rows without a NaN and return 0.0044 bits. With the Gaussian estimator the pairs return no estimate after the warning "invalid value encountered in slogdet". The two signals return 0.1965 bits. With `both_directions=True` the other direction of the pair builds 50 rows. The docstring of `data/offsets.py` says "A row of that grid without a sample of its own is missing (:class:`MissingRows`), and a row of a quantity that reads a missing row is dropped." `_plan_of_a_pair` of `analysis/pairwise.py` reads the second channel of a pair as the stream `y`. The marks of the missing rows of one recording are kept under the name `x` alone, so no row is dropped for what the stream `y` reads. The future of the target is the one offset that only `y` reads. The fault is older than the audit. The test of the step F-76 for these pairs asserts the count of 374. Rule 6 settles the point, since the pairs of two signals and the other direction of the same pair drop the row. The entry is repaired in the step F-78.

R153. *A direct call of an estimator reads rows with a NaN or with an infinite value.* A and B are 400 rows of noise. With one NaN in Y, `ksg_mi(a, y)` returns 8.9e-16 nats and `ksg_cmi(a, y, c)` returns 0 without a message. `gaussian_mi(a, y)` returns NaN after the warning "invalid value encountered in slogdet". With every value NaN, `ksg_mi(x, y, exclusion_window=0)` returns -4.7391 nats. An infinite value gives the same outcomes as a NaN. `nmi.mi` refuses such a signal with "`y` holds 1 value that is NaN or infinite, in channel 0. Remove or fill each such value before the call." Principle 2 settles the point. Rule 6 gives the direct calls the refusal of the functions of the library. With that refusal the call of R152 would have stopped with a reason. The entry is repaired in the step F-81.

### F-78 The pairs of one recording drop a row that reads a missing row through either channel, count the rows of the recording once and stop when no row is left

**Why.** The entry R152 is a fault of `transfer_entropy` and of `conditional_transfer_entropy` on the pairs of the channels of one recording. These two functions are the quantities over time that take `pairwise`. The rows of a quantity over time lie on a grid in time. A row of the grid without a sample of its own is missing. A row of the quantity that reads a missing row is dropped. The library keeps the marks of the missing rows under the name of a stream. A pair of one recording reads its second channel as a series of another name, `y`. The library treated this series as a signal of its own. Three faults followed. The three items below keep their numbers through every paragraph of this step.

1. *A pair keeps a row that reads a missing row through its second channel (R152).* A call on one recording without a lag has the one stream `x`. The marks of the missing rows have this name alone. `_plan_of_a_pair` of `analysis/pairwise.py` gives the builder of the rows channel i as the series `x` and channel j as the series `y`. The builder dropped a row for a missing row at an offset of the series `x` and for no offset of the series `y`. In transfer entropy the future of the target, at offset 0, is the one offset that only the series `y` reads. A recording of two channels has 60 samples at the times 0 to 29 and 400 to 429. `nmi.transfer_entropy(x, pairwise=True, history_window=5, estimator=nmi.Estimator('ksg', exclusion_window=0), seed=1)` built 51 rows for the pair from channel 0 to channel 1. One of them has the five samples before the pause as its past and no value as the future of the target. The call returned 0.0000 bits. The same two channels as `source` and `target` build 50 rows and return 0.0044 bits. With the Gaussian estimator the pairs returned no estimate after the warning "invalid value encountered in slogdet". The two signals return 0.1965 bits.
2. *Under a lag the message names the recording twice and gives counts that no call keeps.* Under a lag the pairs of one recording read a copy of the recording as the stream `y` (`engine._run_preparation_grid`). The copy has marks of its own, so the rows were right. The message describes each stream that has marks. Both streams have the word `x`. The call of item 1 with `lag=2` warned "377 of 423 rows were dropped (89%)". Its message described the signal `x` twice. In the first description the pause lies inside 374 of the rows and the remedy "keeps 48 of the 423 rows". In the second the pause lies inside 375 of them and the remedy "keeps 49 of the 423 rows". Both descriptions name the same setting, `x=nmi.Continuous(data, interpolation_method='linear', gap_factor=371.5)`. The recording with this setting keeps all 423 rows. Its message said twice "370 values of the kept rows of the signal `x` are no recorded sample."
3. *A pair whose rows all read a missing row runs on rows without a value.* A recording has one sample for every second row of the grid when a third signal is twice as fast. With `history_window=1` a row of the quantity reads two neighbouring rows of the grid through the target, so every row reads a missing row. `nmi.conditional_transfer_entropy(x, given=w, pairwise=True, history_window=1)` on such a recording of 120 samples said "119 of 238 rows were dropped (50%)" and returned 0.0000 bits from 119 rows. Each of these rows has no value as the future of the target. The same two channels as `source` and `target` stop with "No row of the quantity is left".

**Rule.** For item 1, `reference/USING.md:262` says "A row of the quantity reads several rows of the grid at its offsets. It is dropped when one of them is missing." The docstring of `data/offsets.py` says "A row of that grid without a sample of its own is missing (:class:`MissingRows`), and a row of a quantity that reads a missing row is dropped." `reference/USING.md:471` says "`pairwise=True` estimates the quantity for each pair of channels." It also says "Without a second signal, the pairs are the pairs of the channels of X." The call of the two channels as two signals drops the row. So do the pairs of two signals and the other direction of the same pair. Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." The item changes the rows that a call reads and the number that it returns. These sentences cover both, so the item does not wait for the owner.

For item 2, `reference/MESSAGES.md:130` says "The message gives the number of the dropped windows of each signal with its cause." It says of a hole "It names the setting that fills the most frequent pause and the number of the windows that this setting keeps." It also says "For a quantity over time the message counts rows". The recording is one signal of the call. The setting that the message writes fills the pause for both channels of a pair, so the number of the rows that this setting keeps is the number of the call with the setting. The same page says that the message gives "the values that an interpolation reads between samples". The recording has these values once.

For item 3, `reference/USING.md:262` says "The call stops when no row of the quantity is left."

**Change.** One change repairs the three items. `MissingRows` of `data/offsets.py` gains the field `parts`. It gives the stream of each series that is a part of a stream of another name. `_reads` gives the offsets at which the rows of a quantity read each stream. It now adds the offsets of such a series to the offsets of its stream. `build_offset_arrays`, `_kept_positions` and `offset_drops` take the offsets from `_reads`. The builder of the rows, the stop and the message therefore count a row for the stream when either series reads a missing row of it. `_plan_of_a_pair` of `analysis/pairwise.py` names the series `y` as a part of the stream `x` for the pairs of one recording with a lag and without one. The pairs of two signals keep their two streams.

**Tests.** The step adds 12 cases in two files and changes one test of the step F-76. Of these 13 cases, 12 fail on the code before the step. The case "a lag" of `test_no_row_of_a_pair_of_one_recording_reads_a_missing_row` passes on the code before the step as well, because the rows under a lag were right. `tests/test_recorded_rows.py` gains four tests (10 cases). The first builds the rows of a series that is a part of a stream beside the rows of the same two channels as two streams. The second compares each pair of three channels with the call of its two channels and with a known answer. Channel 1 follows channel 0 by one sample with the weight 0.8, so the transfer entropy from channel 0 to channel 1 is half of the logarithm of 1.64 to the base 2, 0.357 bits. The Gaussian estimator returns it within 0.05 bits and KSG within 0.15 bits. The third asserts for six forms of the call that no row of a pair has a value that is no number. The fourth asserts the stop of item 3. `tests/test_dropped_windows.py` gains one test (2 cases) of the message with and without a lag. Its test `test_the_pairs_of_one_recording_and_of_a_conditional_quantity_say_which_rows_they_dropped` of the step F-76 asserted "374 of 425", the count of the fault. It asserts "375 of 425" and "Only 50 rows reach the estimator" now. `established/rules_as_checks.py` gains a ninth kind of check, "a pair against the call of its two channels". It runs the four functions that take `pairwise` on a recording on one clock and on a recording with a pause. Each runs with the Gaussian estimator and with KSG, without a lag and with one. These are 32 calls.

**Pages.** No page changes what it says of the behaviour, because the step restores what the pages say. `reference/TESTING.md` names the new tests in the rows of `test_recorded_rows.py` and of `test_dropped_windows.py`.

**Numbers.** The estimate of a pair of one recording changes when the recording has rows without a sample and the call has no lag. On the recording of item 1 the pair returns 0.0044 bits with KSG and 0.1965 bits with the Gaussian estimator, the values of the call of its two channels. A network trains on the rows of such a pair. The count of the dropped rows rises by the rows that the step drops. `n_windows_retained` of a rigorous result falls by them. A call whose rows all read a missing row stops. Under a lag the estimates stay and the message changes. The pairs of a recording on one clock, of spike trains and of an array without time stamps return the same numbers. So do the pairs of two signals, the calls of two signals and the functions that cut windows.

**Done when.** The 13 cases pass. The script of the step prints the lines of its docstring. Every call of the script that differs between its two outputs is a call of the pairs of one recording of a quantity over time. The ninth kind of check fails on the code before the step and passes after it. The records of calls are the same before and after the step for the calls that both records contain.

**As executed.** `established/audit_before_release_probes/pairs_of_one_recording_with_a_pause.py` runs 66 calls. For each call it prints what the call returns, the rows that each pair builds with the number of the rows that have a value that is no number, and what the call says about dropped rows. Its docstring contains the output on the commit `7b539c3` (331 lines) and after the step (312 lines). 23 of the 66 calls differ. Each of them is a call of `transfer_entropy` or of `conditional_transfer_entropy` on the pairs of one recording. Part 6 of the script runs the functions that cut windows for the entry R154 below. Part 7 runs a permutation test for the entry R155. The step does not change the lines of these two parts.

Item 1. The table shows the calls on the recording of item 1 with `history_window=5` and `seed=1`. KSG runs with `exclusion_window=0`. A cell gives the rows of the pair, the rows among them that have a value that is no number, and the estimate in bits. The last column is the estimate of the call of the two channels as two signals.

| Call | Before the step | After the step | Two signals |
|---|---|---|---|
| `transfer_entropy(x, pairwise=True)`, KSG | 51, 1, 0.0000 | 50, 0, 0.0044 | 0.0044 |
| The same call, Gaussian | 51, 1, no estimate | 50, 0, 0.1965 | 0.1965 |
| `transfer_entropy(x, pairwise=[(1, 0)])`, KSG | 51, 1, 0.0000 | 50, 0, 0.0802 | 0.0802 |
| The same call, Gaussian | 51, 1, no estimate | 50, 0, 0.0560 | 0.0560 |
| `transfer_entropy(x, pairwise=True, lag=[0, 2])` at the lag 0, KSG | 51, 1, 0.0000 | 50, 0, 0.0044 | 0.0044 |
| `conditional_transfer_entropy(x, given=w, pairwise=True)`, KSG | 51, 1, 0.0000 | 50, 0, 0.0087 | 0.0087 |

With `both_directions=True` the other direction of the pair built 50 rows before the step and builds them after it (0.0802 bits with KSG and 0.0560 bits with the Gaussian estimator). In that direction channel 0 is the target, so the series `x` reads its future. With three channels every pair built 51 rows, one of them without a value. The pairs (0, 1), (0, 2) and (1, 2) returned 0.0000, 0.0000 and 0.0189 bits. They return 0.0000, 0.0126 and 0.0000 bits from 50 rows each.

The second table shows the other settings of the call with `history_window=3` on a recording of 600 samples at the times 0 to 299 and 700 to 999.

| Setting | Before the step | After the step | Two signals |
|---|---|---|---|
| `Preprocessing(time_transform='ar')`, Gaussian | 594, 1, no estimate | 593, 0, 0.0036 | 0.0036 |
| `Estimator('ksg')` with its default `exclusion_window='auto'` | 595, 1, 0.0000 | 594, 0, 0.0269 | 0.0269 |
| `stride=2`, Gaussian | 594, 1, 0.0169 | 594, 0, 0.0169 | 0.0169 |
| `history_window=[2, 4], equalize_rows=True`, Gaussian | 593 and 597, 1 each, no estimate | 592 and 596, 0, 0.0038 and 0.0037 | 0.0038 and 0.0037 |
| `rigorous=True`, Gaussian | 595, 1, 0.0000 | 594, 0, 0.0000 | 0.0000 |
| A network trained for 3 epochs | 595, 1, no estimate | 594, 0, 0.0000 | 0.0000 |

Under `stride=2` the plan contains the rows at every step. The estimator reads every second one of them. The estimate was 0.0169 bits before the step, so the row without a value was not among the rows that the estimator read. The rigorous call warned before the step "10 of 55 rungs of the gamma ladder produced nothing and are left out of the fit". It gives no such warning after the step. `n_windows_retained` is 594 of 997 where it was 595. The network of the last row stopped with "failed to train. Training stopped after 3 consecutive NaN values" and trains after the step. The line "Data check" of the log gave the scale of the rows as "x 0.941, y nan and w 0.997" for the first call of the first table. It gives "x 0.944, y 0.927 and w 1." after the step.

Item 2. The call of item 1 with `lag=2` builds 46 rows before and after the step and returns 0.0572 bits with KSG and 0.2211 bits with the Gaussian estimator, as the two signals do. After the step its message describes the recording once. The description says "The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 377 of them." Its remedy ends with "keeps 423 of the 423 rows". The warning about few rows repeated the two counts of the remedy before the step and gives the one count after it. The recording with the remedy keeps 423 rows and says once that 370 values of its kept rows are no recorded sample. Under `Preprocessing(time_transform='ar')` and `lag=2` the message of the recording of 600 samples counted the pause inside 403 and inside 404 of the 995 rows. Its two remedies kept "about 591" and "about 592" of them. After the step it counts the pause inside 406 rows, the number of the dropped rows. Its remedy keeps "about 995 of the 995 rows". The message of `conditional_transfer_entropy(x, given=w, pairwise=True)` describes the recording and the third signal. After the step the two descriptions count the pause inside 375 and inside 374 of the 425 rows. Their remedies keep 51 and 50 rows. Each remedy fills one of the two signals. The call of the two channels as two signals gives the same counts for its target and for its third signal.

Item 3. After the step the call of item 3 stops with "No row of the quantity is left, because every row reads a row of the grid that has no sample of its own in the signal `x`." The call of the two channels as two signals stops with the same sentence for "the signals `source` and `target`". With `history_window=3` both forms of the call stop before and after the step.

*Points that the practice of the library settles.* The step has no such point. Each change follows a sentence of the paragraph "Rule". The step leaves two things as they are. The message of the pairs of two signals describes each signal when a caller passes one recording as `source` and as `target`, because the caller named two signals. Under a list of lags the call shows the message of its first value and counts the others.

*Checks.* The 13 cases pass. The whole suite passes with 4188 passed and 2 skipped. `rules_as_checks.py` runs 1350 checks of 9 kinds on 670 recorded calls. None fails. On the code before the step the ninth kind fails in 4 of its 32 calls. These are the calls of `transfer_entropy` and of `conditional_transfer_entropy` without a lag on the recording with a pause, one for each estimator. The record of the 638 calls of the first eight kinds is the same before and after the step. So is the record of `wider_record_of_calls.py` (142 calls). The entry R152 gave the pause of its recording as 370 sample periods. The message of the library counts 371 periods between the two samples. The entry gives this number now.

### The findings of the step F-78

The step repairs the entry R152. It found the entries R154 and R155. The step F-79 repairs the entry R155. The step F-80 repairs the entry R154.

R154. *Under a lag a function that cuts windows names one recording twice.* A recording of two channels has 600 samples at the times 0 to 299 and 700 to 999. `nmi.mi(x, pairwise=True, window_size=5, lag=5, estimator=nmi.Estimator('ksg', exclusion_window=0), seed=1)` writes "81 of 198 windows were dropped (41%)" to the log. Its message says twice that the signal `x` has a pause inside 80 of the windows and that the remedy "keeps 118 of the 198 windows". The recording with that remedy keeps all 198 windows. Its message says twice that 400 values of the kept windows of the signal `x` are no recorded sample. Without a lag the message describes the recording once. Its remedy "keeps 199 of the 199 windows". Under a lag the pairs of one recording read a copy of the recording as a second stream (`engine._run_preparation_grid`). `_drops` of `data/plan.py` counts the dropped windows of each stream. The message describes each stream that it counts. The line "Data check for ..." of the log also describes the signal `x` twice under a lag, for a function that cuts windows and for a quantity over time. `reference/MESSAGES.md:130` says "The message gives the number of the dropped windows of each signal with its cause." It says of a hole "It names the setting that fills the most frequent pause and the number of the windows that this setting keeps." `reference/MESSAGES.md:368` says of the line of the check "For each signal, the check gives the channel count and the range of the channel scales." These sentences settle the point. The step F-78 repairs the message of a quantity over time (item 2). The entry is repaired in the step F-80.

R155. *A trial of the permutation test of the pairs of two signals of a quantity over time reads rows without a sample.* A permutation test runs the call again in each trial with the source X moved in time. For the pairs of two signals of `transfer_entropy`, `shift_x` of `analysis/permutation.py` moves the series of X on the grid together with its rows that have no sample. The marks of the missing rows stay in place. Each pair then builds its rows from the moved series and keeps rows that read a row without a sample. On the recording of R154, `nmi.transfer_entropy(source=x, target=x, pairwise=[(0, 1)], history_window=3, estimator=nmi.Estimator('gaussian'), permutation=nmi.Permutation(n_permutations=4), seed=1)` returns 0.0035 bits and no `p_value`. In its trials 121 to 399 of the 594 rows of the pair have a value that is no number, so no trial returns a value. The call warns "Permutation test: 4 of the 4 trials gave no value for at least one row of the result". With KSG (`exclusion_window=0`) each of the four trials returns 0.0008 bits. The `p_value` is 0.2, the smallest value that four trials can give. The same two channels as `source` and `target` build one plan of rows. A trial moves the built rows of X. Their trials return 0.0019, 0.0031, 0.0051 and 0.0029 bits with the Gaussian estimator. The `p_value` is 0.4. Under `Permutation(shuffle_method='block')` no trial of the pair returns a value with the Gaussian estimator either. For `nmi.mi` with `window_size=5` the trials of the pair return the values of the trials of the call of its two channels (0.1774, 0.1750, 0.1501 and 0.2239 bits). The fault is older than the audit. The step F-78 does not change it. `reference/INTERNALS.md:152` says of a trial "The null is therefore built from exactly the rows that the observed value was built from." `reference/USING.md:262` says of a row of a quantity over time "It is dropped when one of them is missing." The call of the two channels and the pairs of a function that cuts windows follow these sentences. Rule 6 settles the point. The entry is repaired in the step F-79.

### F-79 The permutation test of the pairs of a quantity over time moves the rows that each pair built, reads no row without a sample and checks the room of these rows

**Why.** The entry R155 is a fault of the permutation test of `transfer_entropy` and of `conditional_transfer_entropy` with `pairwise` and two signals. These two functions are the quantities over time that take `pairwise`. A permutation test runs the call again in each trial with the source X moved in time. The engine gives each trial the plan of the call. The trial moves the rows of X of that plan. For a call without pairs the plan contains the rows of the quantity. For a call with pairs it contains the series of the signals on the grid in time. Each pair builds its rows from the series of its two channels afterwards. A trial therefore moved the series of X. Three faults followed. The three items below keep their numbers through every paragraph of this step.

1. *A trial reads rows of the grid without a sample (R155).* A row of the grid without a sample of its own is missing. A row of the quantity that reads a missing row is dropped. The marks of the missing rows stayed in place in a trial, so a pair kept the rows of the observed value. The trial had moved the series of X together with its rows without a sample, so the kept rows read such rows. Two recordings of two channels have 600 samples at the times 0 to 299 and 700 to 999. Channel 1 of the second recording follows channel 0 of the first by one sample. `nmi.transfer_entropy(source=x, target=y, pairwise=[(0, 1)], history_window=3, estimator=nmi.Estimator('gaussian'), permutation=nmi.Permutation(n_permutations=4), seed=1)` returned 0.4454 bits and no `p_value`. In its four trials 121 to 399 of the 594 rows of the pair had a value that is no number, so no trial returned a value. The call warned "Permutation test: 4 of the 4 trials gave no value for at least one row of the result". With KSG (`exclusion_window=0`) each of the four trials returned 0.0000 bits. The same two channels as `source` and `target` return the trials 0.0003, 0.0025, 0.0019 and 0.0047 bits with the Gaussian estimator and a `p_value` of 0.2.
2. *On one clock a pair has other trials than the call of its two channels.* The two recordings of item 1 at the times 0 to 599 have no missing row. The call of item 1 returned 0.4436 bits and the trials 0.0023, 0.0013, 0.0014 and 0.0059 bits. The call of the two channels returns the same estimate and the trials 0.0040, 0.0022, 0.0027 and 0.0010 bits. A trial of the pair moved the 600 samples of the series of X by 60 to 540 samples. The pair then built its rows from the moved series. In each trial 3 of its 597 rows of X were no row of X of the observed value. Under `Permutation(shuffle_method='block')` a trial reordered blocks of 4 samples of the series. Then 293 to 299 of the 597 rows of X were no row of X of the observed value. A trial of the call of the two channels moves the 597 rows of X of its plan, in blocks of 4 rows under the block shuffle. Each of its rows of X is a row of X of the observed value. The `p_value` of a pair can differ from the `p_value` of its two channels. For two arrays of 300 samples without time stamps the pair had 0.8 and its two channels have 0.6.
3. *The room of a circular shift is counted on the series.* A circular shift moves X by a whole number of rows between two bounds. The call checks before any work that such a number exists. For a pair the check counted the rows of the series. Two arrays of 12 samples and `history_window=3` give a pair 9 rows. With `Permutation(n_permutations=4, min_shift_fraction=0.45)` the log said "Permutation(min_shift_fraction=0.45) shifts the 12 samples of `source` by 6 to 6 samples." The call ran. Each of its four trials moved the series by 6 samples and returned 0.5024 bits. The call of the two channels stops with "Permutation(min_shift_fraction=0.45) leaves no circular shift of the 9 samples of `source`." For the recordings of item 1 the log said "Permutation(min_shift_fraction=0.1) shifts the 1000 samples of `source` by 100 to 900 samples." The grid of these recordings has 1000 rows. 400 of them have no sample. The call of the two channels says "Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples."

**Rule.** For item 1, `reference/INTERNALS.md:152` says "A null trial reruns the producer of the analysis, with X moved in time, through the same `produce()` call as the observed value. The null is therefore built from exactly the rows that the observed value was built from." `reference/USING.md:262` says of a row of a quantity over time "It is dropped when one of them is missing."

For item 2, `reference/USING.md:471` says "`pairwise=True` estimates the quantity for each pair of channels." `reference/USING.md:676` says "A lag scan gets a null at every lag, and a pairwise matrix gets one for every pair." A pair returns the estimate of the call of its two channels in each of the four functions that take `pairwise`. The ninth kind of check of `established/rules_as_checks.py` compares them since the step F-78. The pairs of `mi` and of `conditional_mi` return the `p_value` and the trials of that call as well, before and after this step. The pairs of the two quantities over time did not. Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." The call of the two channels of a quantity over time moves the rows of X of its plan, so a pair moves the rows of X that it built. The sentence of `reference/INTERNALS.md:152` is then true for a pair as well. `reference/USING.md:674` says that the block shuffle "cuts X into blocks as long as the span of one row and reorders them, so rows that share samples move together". A pair returns the trials of the call of its two channels only when it starts its draw where that call starts it, at the seed of the trial. Items 1 and 2 change the values of the trials and the `p_value` that a call returns. These sentences cover both, so the items do not wait for the owner.

For item 3, `reference/PARAMETERS.md:293` says "A circular shift moves the samples of X by a whole number of samples. The log gives the bounds. A call whose X leaves no whole number of samples between the two bounds stops before any work". After the step a trial of a pair moves the rows that the pair built, as a trial of the two channels does. The call of the two channels counts these rows.

**Change.** `_trial` of `analysis/permutation.py` no longer moves the series of a call of the pairs of a quantity over time. It gives the move of the trial to the producer under the key `trial` of the `ctx` of the producer. The move is the seed of the draw, the shuffle and the smallest share of a circular shift. `_plan_of_a_pair` of `analysis/pairwise.py` builds the rows of a pair, cuts them under `equalize_rows` and then moves its rows of X with `moved_by_trial`. `_trial` moves the plan of every other call with that function. `moved_by_trial` starts the draw from the seed of the trial, so a pair moves as the call of its two channels moves. `report_pair_rows` returns the plan of the first pair. `engine._prepare` checks the room of a circular shift on the rows of that plan.

**Tests.** `tests/test_permutation.py` gains the class `TestThePairsOfAQuantityOverTime` with five tests (27 cases). All 27 fail on the code before the step. The first test (20 cases) compares the `p_value`, the values and the measured values of four trials of a pair with those of the call of its two channels. It runs on one clock and with a pause, for both shuffles and for five forms of the call: without a lag, with `lag=2`, with `stride=2`, with a third signal and with KSG. The second test (4 cases) reads the rows that a call builds. A pair has 597 rows on one clock and 594 with the pause. The rows of X of each trial are the rows of X of the observed value in another order. For a circular shift they are these rows rolled by a number between the two bounds. The rows of every other stream are the rows of the observed value in their order. No row has a value that is no number. The third test has a known answer on the recordings with the pause. The target of the pair (0, 1) follows its source, so the `p_value` of the pair is 1/20 from 19 trials. Its estimate is more than ten times its largest trial. Every trial of the four pairs has a value. The fourth test asserts that a pair of a call with `pairwise=True` has the trials of the call that lists it alone. The fifth test asserts the sentence of the log with the bounds of 594 rows and the stop of item 3. `established/rules_as_checks.py` gains a tenth kind of check, "the null of a pair against the null of its two channels". It runs the four functions that take `pairwise` on two recordings of two channels on one clock and with a pause of 201 sample periods, with both shuffles, with the Gaussian estimator and with KSG. Each of its 32 calls runs three trials and compares the four pairs with the calls of their two channels.

**Pages.** `reference/INTERNALS.md` says in its part "The permutation null" that each pair of a quantity defined by time offsets moves the rows of X that it built. `reference/TESTING.md` names the new tests in the row of `test_permutation.py`. No other page changes, because the step restores what the pages say.

**Numbers.** The values of the trials change for the calls of `transfer_entropy` and of `conditional_transfer_entropy` with `pairwise`, two signals and a permutation test. The `p_value` of such a call can change with them. Both change on a recording on one clock as well. A pair returns the trials and the `p_value` of the call of its two channels as two signals. On a recording with rows without a sample every trial has a value where a trial had none. A call whose pairs leave no whole number of rows between the bounds of a circular shift stops. The log gives the bounds for the rows of a pair. The estimates stay. So do the calls of two signals without pairs, the pairs of a function that cuts windows and every call without a permutation test.

**Done when.** The 27 cases pass. The script of the step prints the lines of its docstring. Every call of the script that differs between its two outputs is a call of the pairs of a quantity over time. The tenth kind of check fails on the code before the step and passes after it. The records of calls are the same before and after the step for the calls that both records contain.

**As executed.** `established/audit_before_release_probes/trials_of_the_pairs_of_a_quantity_over_time.py` runs 122 calls. 65 of them are calls with `pairwise`. The other 57 are calls of two channels as two signals. For each call the script prints the estimate, the `p_value` and the values of the trials. For a call with pairs it prints the number of the rows of each plan that the call built for a pair and the number of these rows that have a value that is no number. It counts the rows of X of a trial that are no row of X of the observed value. It prints what a trial moved. It compares each of 57 calls with pairs with the call of the two channels. Its docstring contains the output on the commit `acb050c` (778 lines) and after the step (756 lines).

Parts 1 to 3 of the script run the pairs of two signals (78 calls and 37 comparisons). On the commit `acb050c` 4 of the 37 comparisons agree. These are the pairs of `mi` and of `conditional_mi` on both clocks. 32 comparisons differ. In the last one the pair runs and the call of the two channels stops. After the step 36 comparisons agree. In the last one both calls stop. Part 4 passes one recording alone and as both signals (12 calls). Part 5 runs the pairs of one recording with the stop of the permutation test taken out (32 calls). The entry R157 below gives the results of these two parts. 47 of the 122 calls differ between the two outputs. Each of them is a call of `transfer_entropy` or of `conditional_transfer_entropy` with `pairwise`. No call of two channels as two signals differs. No call of `mi` or of `conditional_mi` differs.

Items 1 and 2. The table shows calls on the two recordings of item 1 with `history_window=3`, four trials and `seed=1`. KSG runs with `exclusion_window=0`. A cell gives the `p_value` and then the values of the four trials in bits. After the step each call returns the values of the call of its two channels as two signals.

| Call | Recordings | Before the step | After the step |
|---|---|---|---|
| `transfer_entropy`, Gaussian, circular shift | on one clock | 0.2, 0.0023, 0.0013, 0.0014, 0.0059 | 0.2, 0.0040, 0.0022, 0.0027, 0.0010 |
| The same call, block shuffle | on one clock | 0.2, 0.0029, 0.0045, 0.0038, 0.0013 | 0.2, 0.0035, 0.0050, 0.0006, 0.0055 |
| `transfer_entropy`, KSG, circular shift | on one clock | 0.2, 0.0000, 0.0418, 0.0000, 0.0000 | 0.2, 0.0000, 0.0363, 0.0000, 0.0000 |
| `transfer_entropy` with `lag=2`, Gaussian | on one clock | 1.0, 0.0040, 0.0040, 0.0027, 0.0023 | 1.0, 0.0069, 0.0026, 0.0022, 0.0027 |
| `conditional_transfer_entropy`, Gaussian | on one clock | 0.2, 0.0024, 0.0011, 0.0018, 0.0057 | 0.2, 0.0044, 0.0025, 0.0024, 0.0010 |
| `transfer_entropy`, Gaussian, circular shift | with the pause | no `p_value`, no trial has a value | 0.2, 0.0003, 0.0025, 0.0019, 0.0047 |
| The same call, block shuffle | with the pause | no `p_value`, no trial has a value | 0.2, 0.0041, 0.0037, 0.0022, 0.0007 |
| `transfer_entropy`, KSG, circular shift | with the pause | 0.2, 0.0000, 0.0000, 0.0000, 0.0000 | 0.2, 0.0111, 0.0243, 0.0000, 0.0000 |
| `transfer_entropy` with `lag=2`, Gaussian | with the pause | no `p_value`, no trial has a value | 1.0, 0.0035, 0.0014, 0.0013, 0.0006 |
| `conditional_transfer_entropy`, Gaussian | with the pause | no `p_value`, no trial has a value | 0.2, 0.0003, 0.0029, 0.0016, 0.0052 |

The script counts the rows of X of a trial that are no row of X of the observed value. Before the step it counted 3 in each trial of the call of item 2 and 293 to 299 under the block shuffle. For the call of item 1 it counted 124 to 400 under the circular shift and 405 to 427 under the block shuffle. After the step the count is 0 in each of the 208 plans of a trial that the script counted.

The script runs the pair with other settings on both clocks. With `stride=2`, with `lag=[0, 2]`, with `history_window=[2, 4]` under `equalize_rows=True`, with `Permutation(min_shift_fraction=0.4)` and with `both_directions=True` the pair returns the trials of its two channels after the step. With `n_workers=2` it returns the trials of the call with one worker. Four calls ran on the recordings with the pause and two trials. With `rigorous=True` one trial had no value, so the `p_value` was 0.5 from the other trial. After the step the trials return 0.0000 and 0.0014 bits and the `p_value` is 0.3333. A network trained for 3 epochs had no value in either trial. After the step both trials return 0.0000 bits from the measured values -0.0003 and -0.0004 bits, the values of the two channels. The same network with `stride=2` and `Training(use_random_window_offset=True)` and the block shuffle with `stride=2` had no value in either trial. After the step each returns the trials of its two channels.

Three other kinds of data ran with four trials. A source at half the rate of its target, read with `interpolation_method='linear'`, had a `p_value` of 0.8 and has 1.0. Spike trains in bins of 1 s had 0.4 under both shuffles and have 0.2. Two arrays without time stamps had 0.8 and have 0.6. In each of these calls the pair returns the `p_value` and the trials of its two channels after the step. With `pairwise=True` on the recordings on one clock the `p_value` of the pair (1, 0) was 1.0 and is 0.6. This pair returns the trials of the call that lists it alone before and after the step.

Item 3. After the step the log says "Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples." for the call of item 2 and "Permutation(min_shift_fraction=0.1) shifts the 594 samples of `source` by 60 to 534 samples." for the call of item 1. These are the sentences of the call of the two channels. The call on 12 samples stops with the sentence of the two channels. Under the block shuffle a trial moves the 597 rows of a pair in blocks of 4 rows.

*Points that the practice of the library settles.* The step has no such point. Each change follows a sentence of the paragraph "Rule". The step leaves two things as they are. The log and the stop of a circular shift call the rows of a quantity over time samples (R156 below). The pairs of one recording stop a permutation test (R157 below).

*Checks.* The 27 cases pass. The whole suite passes with 4215 passed and 2 skipped. `rules_as_checks.py` runs 1382 checks of 10 kinds on 702 recorded calls. None fails. On the code before the step the tenth kind fails in 16 of its 32 calls. These are its calls of `transfer_entropy` and of `conditional_transfer_entropy`. Its 16 calls of `mi` and of `conditional_mi` pass before and after the step. The record of the 670 calls of the first nine kinds is the same before and after the step. So is the record of `wider_record_of_calls.py` (142 calls). Part 7 of the script of the step F-78 passes one recording as `source` and as `target` with `pairwise=[(0, 1)]` and a permutation test in four calls. After the step F-79 each of them returns the trials of the call of the two channels. With the Gaussian estimator the call returned no `p_value`. It returns 0.4 under a circular shift and 0.6 under the block shuffle. No other line of the output of that script changes. Its docstring keeps the outputs of the step F-78 and says so.

### The findings of the step F-79

The step repairs the entry R155. It found the entries R156 and R157.

R156. *The log and the stop of a circular shift call the rows of a quantity over time samples.* For a quantity over time a trial moves the rows of X of the quantity. Two recordings of 600 samples give 597 rows with `history_window=3`. The log says "Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples." The stop of item 3 of the step F-79 says "leaves no circular shift of the 9 samples of `source`" for an array of 12 samples. The call of two signals gives these sentences before the step. The pairs give them after it. The message about dropped rows says rows for a quantity over time. `reference/MESSAGES.md:130` says of it "For a quantity over time the message counts rows". The practice of that message settles the wording. The entry changes no number. It belongs to the findings on the messages.

R157. *The pairs of one recording stop a permutation test for a reason that is true only for `mi` and `conditional_mi` without a lag.* `reference/USING.md:680` says that `pairwise` without `y` refuses a permutation test "because moving X would move both sides of each pair". A recording of two channels has 600 samples at the times 0 to 299 and 700 to 999. Its channel 1 follows its channel 0 by one sample. `nmi.transfer_entropy(x, pairwise=[(0, 1)], history_window=3, estimator=nmi.Estimator('gaussian'), permutation=nmi.Permutation(n_permutations=4), seed=1)` stops with "permutation=True needs a second signal, because the null moves the source against the target. The pairs of the channels of one recording move together and leave no null to compute." `nmi.mi(x, pairwise=[(0, 1)], window_size=5)` with the same test stops with the same second sentence. A caller can pass the recording as both signals. After the step F-79 `nmi.transfer_entropy(source=x, target=x, pairwise=[(0, 1)])` returns 0.3272 bits, a `p_value` of 0.2 and the trials 0.0058, 0.0116, 0.0012 and 0.0024 bits. These are the values of the call of the two channels as two signals. `nmi.mi(x, x, pairwise=[(0, 1)], window_size=5)` returns the values of its two channels before and after the step, 1.5763 bits and a `p_value` of 0.2. Part 5 of the script of the step F-79 takes the stop out. It runs the four functions that take `pairwise` on the one recording, without a lag and with `lag=2`, on one clock and with the pause (16 calls). Before the step F-79 the reason of the page was true for `transfer_entropy` without a lag. On one clock its four trials returned 0.3212, 0.3218, 0.3211 and 0.3179 bits beside an estimate of 0.3273 bits, because a trial moved both channels of the pair. After the step a trial moves the rows of X of the pair. `transfer_entropy` and `conditional_transfer_entropy` return the trials of the call of their two channels in each of their 8 calls. For `mi` and `conditional_mi` without a lag the reason is true before and after the step. The trials of `mi` return 1.3634, 1.5029, 1.5233 and 1.3868 bits beside an estimate of 1.5763 bits. The call of its two channels returns the trials 0.2044, 0.1071, 0.0846 and 0.1795 bits. With `lag=2` these two functions read a copy of the recording as a second stream (`engine._run_preparation_grid`). The pair then returns the trials of its two channels. Principle 2 of `plan/part2/README.md` says "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." The sentence of the page is a written rule as well, so the step leaves the stop as it is. The entry joins the points that wait for the owner, as point 24 of that part.

### F-80 A call of the pairs of one recording describes the recording once and counts each of its windows once

**Why.** The entry R154 is a fault of the messages of a call with `pairwise` on one recording. The four functions that take `pairwise` are `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy`. Without a second signal their pairs are the pairs of the channels of the recording. The library reads each signal of a call as a stream. A message names a stream with the word of the argument that took its signal. Under a lag the call reads the recording as the stream `x` and, the lag later, as a second stream `y` (`engine._run_preparation_grid`). The plan of the rows of a pair of `mi` and of `conditional_mi` has two streams without a lag as well, one for each channel of the pair. Both streams have the word `x`. The messages described each stream, so they described the recording twice. Each description counted the windows of one stream. Seven faults followed. The seven items below keep their numbers through every paragraph of this step. Unless an item names other data, its calls read a recording of two channels with 600 samples at the times 0 to 299 and 700 to 999. Every call has `seed=1`. The calls of `mi` and of `transfer_entropy` run KSG with `exclusion_window=0` unless an item names another estimator. The calls with a third signal run the Gaussian estimator.

1. *The message about dropped windows describes the recording twice and gives a count that no call keeps (R154).* `nmi.mi(x, pairwise=True, window_size=5, lag=5)` writes "81 of 198 windows were dropped (41%)" to the log. Before the step the message said twice "The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 80 of them." Each time it named the setting `x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5)` and said that the setting "keeps 118 of the 198 windows". The call with that setting keeps all 198 windows. With `lag=2` the two descriptions counted the pause inside 80 and inside 81 of the windows. Their settings kept 117 and 118 windows. The warning "Only 117 windows reach the estimator" repeated the sentence about the setting. Labels with these time stamps said twice "The signal `x` has no label in 80 of them." at `lag=5`. Two spike trains of 40 spikes each between the times 0 and 100 said "72 of 94 windows were dropped (77%)" with `window_size=1` and `lag=1.0`. Their message said twice "The signal `x` has no spike in 48 of them."
2. *The line of the data check and the warnings of the check describe the recording twice.* Under a lag the line of the log read "Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder; `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder." Each of the four functions gave such a line. `mi` gave it for an array without a clock and for rows that are built already as well. A recording of three channels has a channel of the scale 987, a constant channel and a channel of the scale 1.25. With `model=nmi.Model(use_input_scaling=False)` the check raises three warnings about it. They begin "The signal `x` has constant channel(s) [1]", "The channels of the signal `x` have a typical scale of 494" and "The standard deviations of the channels of the signal `x` span a factor of 788". At `lag=5` each of the three was raised 2 times.
3. *The counts over the kept windows of the recording are the counts of one stream each.* The recording with `interpolation_method='linear'` and `gap_factor=401.5` keeps every window. At `lag=5` its log said twice "400 values of the kept windows of the signal `x` are no recorded sample." At `lag=2.5` it gave "400 values" and "990 values" in two sentences about the signal `x`. The warning about filled values began "80 of the 198 kept windows of the signal `x`" and was raised 6 times. With `gap_factor=500` and `lag=2` the log gave "44 kept windows of the signal `x` reach across a missing sample" and "45 kept windows of the signal `x` reach across a missing sample". Labels on a clock of 600 samples have every seventh time stamp 0.9 sample periods late. At `lag=5` their warning began "84 of the 590 labels of the kept windows of the signal `x` are stamped far from the time of their slot" and was raised 6 times. The call without a lag gives 85 of the 595 labels. Two spike trains of 300 spikes each with `max_spikes_per_window=2` warned at `lag=1.0` "The cap drops 249 of the 589 spikes in the windows of the signal (42.3%)". The warning was raised 2 times. The call without a lag gives 250 of the 594 spikes.
4. *The samples that no window reads are listed once for each stream.* The two spike trains of item 3 have a spike at the time 0 and a spike at the time 100. At `lag=1.0` their log said "so they leave out 2 of the 600 spikes of `x` and 2 of the 600 spikes of `x`". With `nmi.Spikes(trains, duration=90)` the log said twice "nmi.Spikes(duration=90) ends the signal `x` at 90. The windows leave out 57 of its 600 spikes, because these come after that time." An array of 600 samples beside a third array of 500 samples warned at `lag=2` "The signals `x`, `given` and `x` have no clock and differ in length. `x` has 600 samples, `given` has 500 and `x` has 600." Its next sentence ended with "so it leaves out the last 100 samples of `x` and the last 100 samples of `x`". `conditional_mi` with `window_size=5` and `conditional_transfer_entropy` with `history_window=3` gave this warning. For `nmi.Continuous(values, gap_factor=3)` the warning "Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor" was raised 2 times at `lag=2`.
5. *The warning about a window that is no whole number of samples names the signals `x` and `x` or shows one text for each stream.* `nmi.mi(nmi.Continuous(values, sample_rate=10), pairwise=True, window_size=0.55)` showed two warnings without a lag. The plan of the call said "In samples of the signal `x`, window_size=0.55 is 5.5." The plan of the pair said "In samples of the signals `x` and `x`, window_size=0.55 is 5.5." With `lag=0.5` the call showed the second text alone and raised it 3 times. With `lag=0.25` the call showed one text for each stream. The first was the text of the call without a lag. The second began "In samples of the signal `x`, window_size=0.55 and lag=0.25 are 5.5 and 2.5."
6. *A stop gives the recording twice.* A recording of 40 samples with a pause has no window of 50 samples. At `lag=5` its stop said twice "A window takes 50 samples of the signal `x` at its sample period of 1. The signal holds 40 samples." `nmi.conditional_mi` on 119 rows that are built already beside 100 rows of a third signal stopped at `lag=2` with "`x` has 119, `given` has 100 and `x` has 119." The same rows beside a third signal that a window cuts stopped with "The signals `x` and `x` are built already."
7. *The warning of an estimator that reads the covariance names `x` and `x`.* `nmi.Estimator('gaussian')` on the spike trains of item 3 warned at `lag=1.0` "The rows of `x` and `x` hold spike times padded to a common length".

**Rule.** In every item the recording is one signal of the call. `reference/USING.md:471` says "Without a second signal, the pairs are the pairs of the channels of X." `reference/USING.md:70` says that `settings['signals']` "records each signal of the call under the argument that took it". The paragraph "Rule" of the step F-78 says of the message of a quantity over time "The recording is one signal of the call."

For item 1, `reference/MESSAGES.md:130` says "The call counts the dropped windows once, where it plans its rows. The message gives the number of the dropped windows of each signal with its cause." It says of a hole "It names the setting that fills the most frequent pause and the number of the windows that this setting keeps." The setting that the message writes fills the pause for both channels of a pair. The number of the windows that the setting keeps is therefore the number of the call with the setting. The step F-78 applied these sentences to the rows of a quantity over time (its item 2).

For item 2, `reference/MESSAGES.md:368` says "For each signal, the check gives the channel count and the range of the channel scales."

For item 3, `reference/MESSAGES.md:128` says "The warning gives the number of the kept windows with more than `warn_bridged_fraction_above` of their values filled and the number of the kept windows that hold no recorded value." `reference/MESSAGES.md:130` says "The message also gives the kept windows that reach across a missing sample under a larger `gap_factor`, and the values that an interpolation reads between samples." `reference/MESSAGES.md:142` says of the spikes beyond the cap "The warning gives the number of the dropped spikes and of all spikes in the windows of the signal. The call counts them once, on the rows that the estimate is measured on. A spike in two overlapping windows counts once for each window." `reference/MESSAGES.md:116` says of the spikes at the start of their window "The call counts these spikes on the rows on which the estimate is measured and warns when their share is above `warn_window_start_spike_fraction_above`." Each of these sentences gives one count for a signal.

For item 4, `reference/MESSAGES.md:392` says "The line gives that stretch and, for each signal, the samples or the spikes outside it that no window reads." `reference/MESSAGES.md:144` says of signals without a clock that "the warning gives the samples that it leaves out". `reference/MESSAGES.md:260` says "The record of a continuous signal writes a setting that the call does not read." The call has one record of the recording.

For item 5, `reference/MESSAGES.md:120` says "One warning names every signal that reads the settings alike." It also says "The warning gives the lag that the signal reads."

For items 6 and 7, the call without a lag gives the recording once in each of these messages. Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." `reference/MESSAGES.md:222` writes the warning of item 7 as "The rows of ... hold spike times padded to a common length".

The items change what a call says. They change no row and no estimate.

**Change.** `streams_of_each_signal` of `neural_mi/messages.py` is the one place that says which streams read one signal. It groups the streams of a call by the word that `signal_name` gives them. Every message of this step reads it. In `data/plan.py`, `_drops` builds one description of the dropped windows for each signal. A window counts for a cause when one of the streams of the signal gives the cause. The setting of the message keeps a window when it keeps the window for every stream of the signal and no other signal drops it. `_each_window_once` marks for each stream the windows that no earlier stream of its signal reads. Two windows are the same window when their starts differ by a hundredth of a step at most. The filled values, the windows across a missing sample, the far labels, the spikes beyond the cap and the spikes at the start of their window are counted on these windows. `spikes_beyond_the_cap` and `spikes_at_window_start` of `data/processors/spikes.py` take the windows to count. `RowPlan._unread` counts a sample as unread when the windows of no stream of its signal reach it. The warning about a window in samples gives each signal the text of the stream that the lag moves. `warn_lengths_without_clock`, `warn_unread_record_settings` and the stop for a window longer than a signal list each signal once. So do `rows_line_up` and `refuse_mixed_streams` of `data/grid.py` and the warning of the estimators of the covariance in `engine.py`. The data check of `data/check.py` describes the first stream of each signal and raises its warnings for that stream. Its stop for a value that is NaN or infinite reads every stream, as before the step.

**Tests.** `tests/test_one_recording_under_a_lag.py` is new. It has 24 tests with 51 cases. 38 cases fail on the code before the step. The other 13 cases are calls without a lag and calls of two signals that the step leaves as they are. The first three tests call `streams_of_each_signal` and `_each_window_once` (9 cases). Every other test reads the warnings and the log of a call. For item 1 the tests assert one description of the recording, the count of the windows inside the pause, the count of the setting and the number of the windows that the call with the setting keeps. The pause drops 80 of the 199 windows without a lag and 81 of the 198 windows at the lags 5, -5 and 2. The tests assert one description for labels, for spike trains with silent windows and for each lag of a list as well. For item 3 the data have counts that are known beforehand. The filled recording has 80 filled windows among 199 and 400 filled values without a lag and at `lag=5`. At `lag=2` it has 161 filled windows among 396, 159 windows without a recorded value and 800 filled values. 44 windows reach across a missing sample without a lag and at `lag=5`. 89 windows do at `lag=2`. 85 of the 595 labels are stamped far from their slot without a lag and at `lag=5`. Two spike trains with four spikes in every window give "The cap drops 396 of the 792 spikes" and "198 of the 396 spikes" at the start of their window for 99 windows, at the lags 0, 1.0 and 2.0. At `lag=0.5` both counts double for 198 windows. For items 2 and 4 to 7 the tests assert one part of the line of the data check, one raise of each warning of the check and one listing of the recording in each warning and in each of the three stops. Two tests assert that two signals keep a description and a count each.

**Pages.** No page changes what it says of the behaviour, because the step restores what the pages say. `reference/TESTING.md` gains the row of `test_one_recording_under_a_lag.py`.

**Numbers.** No estimate and no row changes. The messages change for a call with `pairwise` on one recording under a lag. A count that was the count of one stream is the count of the signal. Three calls of the script of the step without a lag show a warning another number of times (the last paragraph of the items in "As executed"). Two messages no longer show in some calls. The warning about spikes at the start of their window does not show where the share of one stream was above its threshold and the share of the signal is below it. The line of the log about the samples that no window reads does not show where the second stream reads the samples that the first leaves out.

**Done when.** The 51 cases pass. The script of the step prints the lines of its docstring. On the code after the step it counts no message that describes one signal twice. Its calls of two signals print the same lines before and after the step. Every call that returns a result returns the same estimates. The eleventh kind of check fails on the code before the step and passes after it. The records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/messages_of_one_recording_under_a_lag.py` runs 82 calls in twelve parts. 46 calls read one recording under a lag, 31 run without a lag and 5 pass the same channels as two signals. For each call the script prints the estimates or the stop, every warning and every line of the log that names a signal or counts dropped windows, and the number of these messages that describe one signal twice. Where a message names the setting that fills the pause, the script runs the call with that setting and prints the number of the windows that it keeps. Its docstring contains the output on the commit `1bfdfde` (651 lines) and after the step (634 lines).

On the commit `1bfdfde` 82 messages of 48 calls describe one signal twice. After the step no message does. Before the step 9 of the 30 settings that a message names keep another number of windows than the message gives. After it 2 of the 28 settings do (R160 below). 48 calls print other lines after the step. 45 of them are calls of one recording under a lag. The 46th such call stops with one text before and after the step, because its record gives two sample periods that differ. The other 3 are calls without a lag. The 5 calls of two signals print the same lines before and after the step. The 70 calls that return a result return the same estimates before and after the step. 12 calls stop. Three of the stops have another text after the step (item 6).

Item 1. After the step the message of `nmi.mi(x, pairwise=True, window_size=5, lag=5)` describes the recording once. It says "The signal `x` has a pause longer than 1.5 sample periods (gap_factor) inside 81 of them." Its setting "keeps 198 of the 198 windows". The call with the setting keeps 198 windows. The count of 81 is known beforehand. The 80 windows that start at the times 300 to 695 lie in the pause. Under a lag of one step a row reads two windows one after the other, so 81 of the 198 rows read a window of the pause. With `lag=2` and with `lag=-5` the message gives the same two counts. The list `lag=[0, 5]` gives the message of each of its two lags once. The warning "Only 117 windows reach the estimator" gives the sentence about the setting once. `nmi.conditional_mi(x, given=w, pairwise=True, window_size=5, lag=5)` has a third signal with the same pause. Its message describes the recording and the third signal. The setting of the recording "keeps 118 of the 198 windows", because the pause of the third signal stays. The call with that setting keeps 118 windows. Before the step the two descriptions of the recording gave 118 and 117. The labels say once "The signal `x` has no label in 81 of them." The two spike trains say once "The signal `x` has no spike in 72 of them." for their 72 dropped windows. Labels with `min_coverage_fraction=0.9` and `window_size=7` say at `lag=7` "59 of 140 windows were dropped (42%). The signal `x` has no label in 58 of them. The signal `x` has labels in fewer than 7 of the 7 slots of 2 of them". One row counts for both causes, because one of its two windows has no label and the other has too few.

Item 2. After the step the line names the recording once in each of these calls, as in "Data check for pairwise=True: `x`: 2 channels, scale 0.987 to 1.25, centred and scaled channel by channel by its encoder." The three warnings about the recording with the constant channel are raised once at `lag=5`. `transfer_entropy` on the recording with the filled pause raised the warning "Channel 0 of the signal `x` has heavy tails" 2 times at `lag=2`. It raises the warning once.

Item 3. The table gives what the call says before and after the step. A warning that is raised more than once is shown once with the number of its raises (`neural_mi/repeats.py`).

| Call | Before the step | After the step |
|---|---|---|
| The filled recording, `lag=5` | "80 of the 198 kept windows", raised 6 times. "400 values" in two sentences | "80 of the 199 kept windows", raised 3 times. "400 values" in one sentence |
| The filled recording, `lag=2` | "80 of the 198 kept windows", raised 6 times. "400 values" in two sentences | "161 of the 396 kept windows" and "159 kept windows hold no recorded value", raised 3 times. "800 values" |
| The filled recording, `lag=2.5` | "80 of the 198 kept windows", raised 6 times. "400 values" and "990 values" | "161 of the 396 kept windows" and "278 kept windows hold no recorded value", raised 3 times. "1390 values" |
| `gap_factor=500`, `lag=5` | "44 kept windows" in two sentences | "44 kept windows" in one sentence |
| `gap_factor=500`, `lag=2` | "44 kept windows" and "45 kept windows" | "89 kept windows" |
| Labels off the clock, `lag=5` | "84 of the 590 labels", raised 6 times | "85 of the 595 labels", raised 3 times |
| `max_spikes_per_window=2`, `lag=1.0` | "The cap drops 249 of the 589 spikes", raised 2 times | "The cap drops 250 of the 594 spikes", raised once |

At `lag=5` the second stream reads the windows of the first stream one step later. The two streams read 199 windows of the recording between them. These are the windows of the call without a lag, so the counts are its counts. At `lag=2` no window of the second stream is a window of the first, so the counts cover 396 windows. The counts of that row are known beforehand. The first stream has 80 windows inside the pause. The second stream has 79 windows inside it, a window from the time 297 with 2 filled values and a window from the time 697 with 3. That gives 161 windows with more than 0.3 of their values filled, 159 windows without a recorded value and 400 + 395 + 2 + 3 = 800 filled values. At `lag=2.5` every value of the second stream lies between two samples. None of its 198 windows has a recorded value (80 + 198 = 278). All of its 990 values are read between samples (400 + 990 = 1390). The plan of the call and the plans of the two orders of the pair raise a warning of the row plan, so the call raises it 3 times under a lag.

Item 4. After the step the log says "so they leave out 2 of the 600 spikes of `x`." It gives the line about `duration=90` once. The warning about the lengths reads "The signals `x` and `given` have no clock and differ in length. `x` has 600 samples and `given` has 500." Its next sentence ends with "so it leaves out the last 100 samples of `x`". The warning about `gap_factor` is raised once.

Item 5. After the step the call shows one text. Without a lag it shows "In samples of the signal `x`, window_size=0.55 is 5.5." and says that the warning was raised 2 times, by the plan of the call and by the plan of the pair. With `lag=0.5`, a lag of 5 samples, it shows the same text. With `lag=0.25` it shows the text of the stream that the lag moves, "In samples of the signal `x`, window_size=0.55 and lag=0.25 are 5.5 and 2.5. Each window takes 6 samples. The windows step by 6 samples. The call uses a lag of 2 samples (0.2)." The recording with the pause and `window_size=5.5` shows one text at the lags 0 and 2.5 in the same way.

Item 6. After the step the first stop says once "A window takes 50 samples of the signal `x` at its sample period of 1. The signal holds 40 samples." The second says "`x` has 119 and `given` has 100." The third says "The signal `x` is built already. The signal `given` is cut by a window."

Item 7. After the step the warning says "The rows of `x` hold spike times padded to a common length".

Three calls without a lag say something else after the step. The plan of a pair has the two channels of the pair as two streams. Before the step it raised the warning about filled values for each of them, so the filled recording said that the warning was raised 3 times. It says 2 times after the step. The two calls of item 5 without a lag showed the warning of the plan of the call and the warning of the plan of the pair as two texts. They show one text after the step and say that it was raised 2 times.

*Points that the practice of the library settles.* No written sentence names the case of one signal that two streams read. The step settles six points by the sentences of the paragraph "Rule" and by what the call without a lag does. None of them changes a row or an estimate.

1. One window of the recording counts once. The call without a lag reads both channels of a pair in the same windows and counts each window once, as in "80 of the 199 kept windows". A window that both streams read counts once under a lag as well. At a lag of a whole number of steps the second stream reads the windows of the first, some steps later. At any other lag it reads windows of its own. The counts then cover both sets of windows.
2. A dropped window counts for a cause when one of the streams of the signal gives the cause. The message of a quantity over time counts in this way since the step F-78. One row can then count for two causes of one signal, as the labels of item 1 show.
3. The share of the spikes at the start of their window is the share of the signal. `reference/MESSAGES.md:116` gives one share. The two spike trains of item 1 warned at `lag=0.5` "1 of the 63 spikes of the signal `x` (1.6%) are exactly at the start of their window". That was the share of the first stream. The windows of both streams have 125 spikes. The share of the signal is 0.8 %, below `warn_window_start_spike_fraction_above=0.01`, so the call no longer warns. With a threshold of 0.0001 it says "1 of the 125 spikes of the signal `x` (0.8%) are exactly at the start of their window".
4. A sample is unread when the windows of neither stream reach it. `reference/MESSAGES.md:392` says that the line gives the samples "that no window reads". The spike trains of item 4 said at `lag=0.5` "so they leave out 2 of the 600 spikes of `x`." That was the count of the first stream. A window of the second stream can reach the time 100.5 when the windows move, so the line is not written after the step. The spike trains of item 1 said at `lag=1.0` that the windows "leave out 1 of the 80 spikes of `x`". The second stream reads that spike, so the line is not written.
5. The count of the far labels leaves out the labels that it left out before the step. `reference/MESSAGES.md:317` says "The count leaves out a label when every other signal that is read on a clock holds a sample with the time stamp of the label at the place of its slot in the same window." It adds "as when two channels of one device share their time stamps". The count of a stream reads the other channel of its pair as such a signal before and after the step. The call without a lag therefore gives the count that it gave before.
6. Two messages name the recording in its two roles. The line of the lag says "At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5." The stop for a lag beyond the rows says "A lag of rows given pairs row i of `x` with row i + 500 of `x`." They name the first channel and the second channel of a pair, so the step leaves them.

*Checks.* The 51 cases pass. The whole suite passes with 4266 passed and 2 skipped. `rules_as_checks.py` gains an eleventh kind of check, "one description of each signal". It runs the four functions that take `pairwise` on one recording. The recording is read on one clock and with a pause of 201 sample periods. Each function runs with the Gaussian estimator and with KSG, without a lag and with one. These are 32 calls. No message of such a call may repeat a sentence that names a signal or list one signal twice. The script runs 1414 checks of 11 kinds on 702 recorded calls. None fails. On the commit `1bfdfde` the eleventh kind fails in 16 of its 32 calls. These are its calls with a lag. The record of the 702 calls is the same before and after the step. So is the record of `wider_record_of_calls.py` (142 calls).

### The findings of the step F-80

The step repairs the entry R154. It found the entries R158 to R161. Each of them is about a message. None changes a row or an estimate. Each is older than the step.

R158. *The line about the spikes that no window reads says that the signals cover different stretches of time when they cover one stretch.* Two spike trains have 300 spikes each between the times 0 and 100. Each has a spike at the time 0 and a spike at the time 100. `nmi.mi(nmi.Spikes(trains), pairwise=True, window_size=1, estimator=nmi.Estimator('ksg', exclusion_window=0), seed=1)` logs "The signals cover different stretches of time. The windows read the stretch from 0 to 100 that every signal covers, so they leave out 2 of the 600 spikes of `x`." The call has one signal and no lag. The two spikes are the spikes at the time 100, the end of the stretch. The two trains as two signals with `lag=1.0` log the same first sentence and "so they leave out 1 of the 300 spikes of `x` and 1 of the 300 spikes of `y`". Both signals cover the stretch from 0 to 100. `RowPlan._unread` of `data/plan.py` counts a spike at or after the end of the stretch when no window reaches it. `reference/MESSAGES.md:392` says that the line gives "the samples or the spikes outside it that no window reads". The count follows this sentence. `say_unread_samples` writes the first sentence before every such count, so the line gives a reason that these two calls do not have. The entry belongs to the findings on the messages.

R159. *The line of the lag leaves out the second read of the recording when the call has a third signal.* `nmi.mi(x, pairwise=True, window_size=5, lag=5)` logs "At lag=5 the window of `x` at the time t pairs with the window of `x` at the time t + 5." `nmi.conditional_mi(x, given=w, pairwise=True, window_size=5, lag=5)` logs "At lag=5 the window of `x` at the time t pairs with the window of `given` at the time t + 5." The lag reads the second channel of each pair 5 later in this call too. `_say_lag_unit` of `engine.py` lists the streams of the call. They contain no second stream of the recording. The function names the recording a second time only when the call has no other signal. `reference/USING.md:475` says "A lag pairs the first channel of each pair at the time t with the second at the time t + lag, as it pairs X with Y." The stop for a lag beyond the rows names both. `nmi.conditional_mi` on 119 rows that are built already beside the rows of a third signal stops at `lag=500` with "A lag of rows given pairs row i of `x` with row i + 500 of `given` and `x`." Its log says before the stop "At lag=500 row i of `x` pairs with row i + 500 of `given`." The sentence of the page and the stop settle the wording. The entry belongs to the findings on the messages.

R160. *The message about dropped windows gives one window more for its setting than the call with the setting keeps when the windows step by one sample.* `nmi.mi(x, pairwise=True, window_size=5, step_size=1)` on the recording of the step F-80 says "404 of 996 windows were dropped (41%)". Its setting `x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5)` "keeps 996 of the 996 windows". The call with that setting builds and keeps 995 windows. With `lag=3` the message gives 993 windows and the call with the setting keeps 992. With `training=nmi.Training(use_random_window_offset=False)` the message gives 996 windows and the call with the setting keeps 996. `reference/PARAMETERS.md:185` says of `use_random_window_offset` "Where no such offset but 0 lies inside one step, the rows do not move." It also says "the grid leaves one step at its end for the shift". The recording without an interpolation has no offset inside a step of one sample, so its grid has one window more than the grid of the recording with the setting. `reference/MESSAGES.md:130` says that the message names "the number of the windows that this setting keeps". The fault needs no lag and no pair. The entry belongs to the findings on the messages.

R161. *The warning about filled values counts the steps of the grid of a quantity over time and calls them kept windows.* `nmi.transfer_entropy(x, pairwise=True, history_window=3)` on the recording of the step F-80 with `interpolation_method='linear'` and `gap_factor=401.5` warns "400 of the 1000 kept windows of the signal `x` have more than nmi.Continuous(warn_bridged_fraction_above=0.3) of their values filled across a pause longer than 1.5 periods. 400 kept windows hold no recorded value." Its log says "The call keeps all 997 rows. 400 values of the kept rows of the signal `x` are no recorded sample." A quantity over time reads each signal on a grid of rows one step wide (`_offset_series` of `analysis/estimate.py`) and builds its rows from this series. The plan of that grid raises the warning, so the warning counts the 1000 steps of the grid. The call cuts no window and keeps 997 rows. `reference/MESSAGES.md:130` says of the message about dropped windows "For a quantity over time the message counts rows". The entry of the warning on that page describes windows alone. The entry belongs to the findings on the messages.

### F-81 The library refuses a value that is NaN or infinite in a direct call of an estimator and judges a channel of one value as constant whatever its value

**Why.** The step repairs the entries R153 and R149 of the findings of the step F-77. The entry R153 is about the direct functions of the two estimators without a network. They are `ksg_mi`, `ksg_cmi`, `gaussian_mi` and `gaussian_cmi` of `neural_mi.estimators`. The entry R149 is about a channel of one value, a channel with the same value in every row. The step found the cause of R149 in three more transforms and repairs them as well (R162 in the findings of this step). The two items below keep their numbers through every paragraph of this step. The step also ran the calls of the entry R151. It changes none of them. The entry joins the points that wait for the owner (the findings of this step).

1. *A direct call of an estimator reads rows with a value that is NaN or infinite (R153).* A and B are 400 rows of two channels of 64 bits. Channel 0 of B follows channel 0 of A. `ksg_mi(a, b)` returns 0.2357 nats and `gaussian_mi(a, b)` returns 0.2791 nats. With one NaN in row 7 of channel 1 of its first argument, `ksg_mi` returned 0.2718 nats without a message. With `gaussianize=False` it stopped with "ValueError: data must be finite, check for nan or inf values". This message of scipy names no argument and no channel. `gaussian_mi` returned nan after the warning "invalid value encountered in slogdet". With the NaN in the third argument, `ksg_cmi(x, y, z, exclusion_window=0)` returned 0.2290 nats. A value of +inf or of -inf gave the same numbers and the same stops. With every value of its first argument NaN, `ksg_mi(x, b, exclusion_window=0)` returned 0.0000 nats. `nmi.mi` and `nmi.conditional_mi` refuse such rows. The message of `nmi.mi` reads "`y` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call."
2. *A channel of one value counts as a channel that varies when the arithmetic gives it a spread above zero (R149 and R162).* The transforms call a channel constant when its standard deviation is no more than a share of 1e-8 of the largest of its signal (`constant_channels` of `neural_mi/transforms.py`). In 64 bits the mean of 2000 values of 0.1 is not 0.1, so the standard deviation of such a channel came out as 1.39e-17. Alone in its signal the channel then had the largest spread, so the judgement said that it varies. Beside a channel of noise of the scale 1e-9 its spread came out as 3.54e-15, above the share as well. Three readers of the judgement followed it. `Standardize` divided the channel by that spread and gave -1 or 1 in every row. `ChannelScaling.fit`, the scaling of the input of an encoder, divided the channel by 1.39e-17. The check of the signals of `nmi.mi(x, noise, estimator=nmi.Estimator('gaussian'))` gave no warning "has constant channel(s)". It warned about `warn_offset_above` and about `warn_constant_fraction_above`. Its line of the log read "`x`: 1 channel, scale 1.39e-17 to 1.39e-17". Beside the channel of the scale 1e-9 the check also warned that the standard deviations of the channels "span a factor of 2.87e+05". The values 0.3 and 0.7 gave these faults too. The value 5 gave none of them, because the mean of 2000 values of 5 is exact. In an array of 32 bits `Standardize` divided a channel of the value 0.1 by 1.49e-08.

   The transforms `ZCA`, `PCA` and `ARWhitening` subtract the mean of each channel before they scale, rotate or filter the signal. The rounding of the mean of a channel of one value stayed in the channel as one small number. `ZCA` multiplied this number by the inverse root of the floor of its variances. Beside the channel of the scale 1e-9 it gave 0.0348 in every row for the value 0.1 and -0.256 for the value 0.7. `ARWhitening` filtered the number and gave two values. `PCA` kept it in the component without variance. The estimate of a call therefore depended on the value of a constant channel. X has a channel of noise of the scale 1 and a channel of one value in 2000 rows. Y follows the channel of noise. `nmi.mi(x, y, preprocessing=nmi.Preprocessing(time_transform='ar'), estimator=nmi.Estimator('gaussian'))` returned 0.502966 bits for each of the values 0.1, 0.3 and 0.7 and 0.502902 bits for the value 5. With `window_size=2` it returned 1.010264 against 1.008792 bits. Under `channel_transform='zca'`, KSG with `exclusion_window=0` returned 0.534196, 0.534033 and 0.534290 bits for the values 0.1, 0.3 and 0.7 beside 0.534290 bits for the value 5. With a Y that is independent of X, `nmi.mi(x, noise, window_size=2, preprocessing=nmi.Preprocessing(time_transform='ar'), estimator=nmi.Estimator('gaussian'))` on the channel of the value 0.1 alone returned 0.0015 bits.

**Rule.** For item 1, `reference/USING.md:521` says "A call refuses a signal that holds a value that is NaN or infinite before any work. The message gives the argument, the count of such values and their channels." Principle 2 of `plan/part2/README.md` says "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." The functions of the library follow the sentence of the page. The four direct functions are the path that does not.

For item 2, the docstring of `constant_channels` says that the constant channels are "those whose spread is no more than :data:`CONSTANT_SHARE` of the largest, and every channel when none varies." A channel of one value does not vary. `reference/MESSAGES.md:178` says "A constant channel carries no information. The transforms leave it unscaled." The docstring of `Standardize` says "A constant channel is centred only." The docstring of `ZCA` says "Directions of no variance are left unscaled." The docstring of `ChannelScaling` says that a channel that does not vary "keeps a scale of 1". For the value 5 each of these readers followed its sentence before the step. Rule 6 gives the other values the same outcome.

**Change.** For item 1, `refuse_not_finite` of `neural_mi/data/arrays.py` is the one place that stops a call for such a value and writes the message. `refuse_values_that_are_not_finite` of `data/check.py` calls it for each signal of a call. `refuse_rows_that_are_not_finite` calls it for each argument of a direct function, under the name of the argument. The four functions call it after the check of their options and before any other work. `not_finite` takes `in_single_precision`. A call of the library counts a value beyond the range of 32 bits, because its rows have 32 bits. A direct function computes in 64 bits, so it passes `in_single_precision=False` and reads such a value.

For item 2, `_one_value` of `neural_mi/transforms.py` says which channels have one value. It compares the largest value of a channel with its smallest, as `columns_without_variance` does since the step F-77. That function reads `_one_value` after the step. `constant_channels` takes the two ends of each channel beside the standard deviation and gives a channel of one value a spread of 0. `_mean` gives a channel of one value its value as its mean and every other channel its arithmetic mean. `Standardize.fit`, `ZCA.fit`, `PCA.fit` and `ARWhitening.fit` read their means from `_mean`. `Standardize.fit` also passes the two ends to the judgement. `_channel_moments` of `data/check.py` returns the smallest and the largest value of each channel over all stretches of rows. `check_streams` passes them to the judgement. `ChannelScaling.fit` of `models/embeddings.py` passes the two ends when it centres. Without centring its spread is the root mean square about zero, so that path is unchanged. `Copula` reads ranks and is unchanged.

**Tests.** The step adds 13 tests with 111 cases to four test files. 60 cases fail on the code before the step. The other 51 cases are inputs that the step leaves as they are, such as the value 5, an array of 32 bits under the check and a channel beside noise of the scale 1. `tests/test_validation.py` gains 3 tests with 14 cases for item 1. Each of the four functions refuses a NaN, +inf and -inf in each of its arguments with the message of a call (12 cases). The refusal reads a tensor, a list, rows of 32 bits, windows and rows whose values are all NaN. A direct call returns a number for a value of 1e39 in 64 bits, but `nmi.mi` refuses the same rows. `tests/test_preprocessing.py` gains 8 tests with 88 cases for item 2. `Standardize` leaves a channel of one value unscaled for five values, in 64 bits and in 32 bits (10 cases). `ZCA` and `ARWhitening` centre it to 0 beside a channel of the scale 1 or 1e-9 (8 cases). `ARWhitening` does so beside rows without a value as well. `PCA` gives it a component that is 0 in every row and gives the other components the sizes of the transform of the noise alone (10 cases). A channel with two values varies. The judgement then reads its share of the largest spread. The check warns "has constant channel(s)" for four values, in both precisions, alone and beside a channel of the scale 1 or 1e-9, for rows and for windows (48 cases), over several stretches of rows (4 cases) and on each route of a call (6 cases). `tests/test_input_scaling.py` gains 1 test with 8 cases. A centred channel of one value keeps a scale of 1. `tests/test_ksg.py` gains 1 test. The search of KSG reads a column of one value at 0 with its noise for six values. `ksg_mi` and `ksg_cmi` return one number for the six values under both values of `gaussianize`. One test of `tests/test_preprocessing.py` reads the two new values that `_channel_moments` returns.

**Pages.** `reference/USING.md` says of the direct functions of both estimators "They refuse rows with a value that is NaN or infinite, as a call does." The docstrings of `estimators/ksg.py` and of `estimators/gaussian.py` say the same. No other page changes what it says of the behaviour, because the step restores what the pages say. The docstrings of `ZCA`, `PCA` and `ARWhitening` gain a sentence about a constant channel. `reference/TESTING.md` gains the new tests in the rows of the four test files.

**Numbers.** Three kinds of call return something else. A direct call of an estimator on rows with a value that is NaN or infinite stops with the message of a call. Before the step it returned a number or nan, or it stopped with a message of scipy. A call whose signal of 64 bits has a channel of one value warns "has constant channel(s)" and no longer gives the warnings about the offset, about one repeated value and about the spread of the scales for that channel. The line of the check gives such a channel no scale. An estimate changes where a transform read the rounding of the mean. This is the case for a signal with a channel of one value under `channel_transform='std'`, `'zca'` or `'pca'` or under `time_transform='ar'`, and for a direct call of KSG with a column of one value. Each such estimate becomes the estimate of the value 5. The mean of a channel of that value is exact. No transform returns another value for data without such a channel (part 5 of the script of the step).

**Done when.** The 111 cases pass. The script of the step prints the lines of its docstring. After the step every direct call of the script on rows with a value that is NaN or infinite stops with the message of a call. Every row of its table gives one estimate for the four values of the constant channel. The twelfth and the thirteenth kind of check fail on the code before the step and pass after it. The records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/values_that_are_not_finite_and_channels_of_one_value.py` runs 375 calls in five parts. Part 1 calls the four direct functions on rows with a value that is NaN or infinite, in each argument and in each form of rows. Part 2 passes a channel of one value to each reader of the judgement and to calls of the library. Part 3 passes rows of five axes to each encoder (R151). Part 4 gives three faults that the step found and does not repair. Part 5 passes 18 kinds of data to each transform. None of these data has a channel whose mean the arithmetic rounds. Its docstring contains the output on the commit `a813f81` (738 lines) and after the step (660 lines). 39 calls stop before the step and 85 after it. The parts 3, 4 and 5 print the same lines before and after the step.

Item 1. Part 1 has 67 direct calls on rows with a value that is NaN or infinite. Before the step 46 of them returned a number or nan and 21 stopped with the message of scipy. After the step each of the 67 stops with the message of a call, as in "`x` holds 1 value that is NaN or infinite, in channel 1. Remove or fill each such value before the call." The message names `x`, `y` or `z`, the argument of the function. For rows whose values are all NaN it gives "800 values" in "channels [0, 1]". The refusal reads a tensor, a list, rows of 32 bits and windows of the shape (400, 2, 3). Before the step `ksg_mi(a, windows, exclusion_window=0)` with one NaN returned -0.0276 nats. The same call without the NaN returns -0.0417 nats. Part 1 has 19 more calls. They print the same lines before and after the step. Four of them are calls of `nmi.mi` and of `nmi.conditional_mi` on rows with a NaN. Each stops with the message of a call. The other 15 run on rows without such a value. Two of these calls read rows with one value of 1e39 in 64 bits. `ksg_mi` returns 0.2587 nats and `gaussian_mi` returns 0.2740 nats on them.

Item 2, the readers. After the step `Standardize` divides a channel of one value by 1 and gives 0 in every row, for each of the values 0.1, 0.3, 0.7 and 5, in 64 bits and in 32 bits, alone and beside noise of the scale 1 or 1e-9. `ZCA`, `PCA` and `ARWhitening` give 0 in every row for a channel of one value. The other channel then differs from the transform of the noise alone by at most 3.4e-16 of its largest value. `ChannelScaling.fit` with centring divides a channel of one value by 1. Without centring it divides the channel of the value 0.1 by 0.1 before and after the step. A channel with the values 0.1 and 0.1 + 1e-12 in its two halves is divided by 5e-13 before and after the step. The check of `nmi.mi(x, noise, estimator=nmi.Estimator('gaussian'))` warns "The signal `x` has constant channel(s) [0]." for each signal of 64 bits with a channel of one value. Its line reads "`x`: 1 channel;" for the channel alone and "`x`: 2 channels, scale 1.02e-09 to 1.02e-09" beside the channel of the scale 1e-9. The signals of 32 bits, the value 5 and the channel beside noise of the scale 1 gave this warning before the step as well.

Item 2, the estimates. The table of part 2 gives the estimate of `nmi.mi` for the values 0.1, 0.3, 0.7 and 5 of the constant channel, to six digits. Y follows the other channel of X in 2000 rows. The table has 48 rows, one for each combination of the scale of the other channel (1 or 1e-9), of the transform (none or one of the five), of the estimator (Gaussian or KSG) and of the rows (as given or with `window_size=2`). Before the step the four values gave different estimates in 9 rows. These are 3 rows under `'zca'` and 6 rows under `time_transform='ar'`. After the step every row gives one estimate for the four values, the estimate of the value 5 before the step. With a Y that is independent of X, the call of item 2 under `time_transform='ar'` returns 0.0000 bits for the channel alone. It returned 0.0015 bits before the step. Beside the channel of the scale 1e-9 it returns 0.0012 bits and returned 0.0027 bits before the step. A network of one epoch without the scaling of its encoder returns 0.0003 bits under `channel_transform='std'` beside that channel. It returned 0.0001 bits before the step, because `'std'` gave the constant channel the value 1 in every row there. Under `'pca'` the table has no such row. A check of `rules_as_checks.py` found the fault under `'pca'` on 400 rows (the twelfth kind under *Checks*). There `nmi.mi` with the Gaussian estimator returned 0.450584 bits for the value 0.7 and 0.450553 bits for the value 5.

Item 2, a direct call of KSG. Before its search KSG scales each column with `Standardize` and adds noise of 1e-8 standard deviations (`ksg.prepare`). Before the step a conditioning column of the value 0.3 or 0.7 lay at 1 with its noise, between 0.999999966 and 1.00000003. The column had 1999 different values in its 2000 rows there. `ksg_cmi([noise, 0.1], y, z, exclusion_window=0)` returned 0.3429819 nats for these two values and 0.3429836 nats for the values 0 and 5. After the step the column lies at 0 with its noise for each value and has 2000 different values. The call returns 0.3429836 nats for the four values.

*Points that the practice of the library settles.* No written sentence covers the five points below. Each follows what the library does in the same case elsewhere. None of them changes a number that a call returned for data without a channel of one value.

1. A direct function reads a value that is finite in 64 bits and beyond the range of 32 bits. A call of the library counts such a value as infinite, because its rows have 32 bits (`not_finite`). A direct function computes in 64 bits. Its calls on such rows return the numbers that they returned before the step.
2. The message of a direct function names the argument of the function. `reference/USING.md:521` says "The message gives the argument". The third argument of `ksg_cmi` and of `gaussian_cmi` is `z`, so the message says `z` where `nmi.conditional_mi` says `given`.
3. A channel of one value is found by its two ends. `columns_without_variance` compares the largest value of a column with its smallest since the step F-77. A channel with two values that differ in their last digit varies, as it did before the step.
4. The mean of a channel of one value is that value. The transforms then give 0 in every row, as they gave for the value 5 before the step.
5. The autoregressive fit of a channel that is 0 in every row has the order 0, as it had for the value 5 before the step. The channel is then centred only.

*Checks.* The 111 cases pass. The whole suite passes with 4377 passed and 2 skipped. `rules_as_checks.py` gains two kinds of check. The twelfth kind, "the value of a constant channel", gives X a channel of 64 bits with the value 5, 0.1, 0.3 or 0.7. The channel is alone, beside a channel of the scale 1 or beside a channel of the scale 1e-9. The calls are `mi` on rows as given, `mi` with `window_size=2` and `transfer_entropy` with `history_window=2`, without a transform and with each of the five transforms, for the Gaussian estimator and for KSG. Each of the three other values must give the estimate and the warnings of the value 5. These are 324 comparisons. The thirteenth kind, "the refusal of a direct call", passes a NaN, +inf and -inf in each argument of the four direct functions. The text of the refusal must be the text of `nmi.mi` or of `nmi.conditional_mi` on the same rows. The check reads `given` as `z`. These are 30 comparisons. The script runs 1768 checks of 13 kinds on 1164 recorded calls. None fails. On the commit `a813f81` the twelfth kind fails in 53 of its 324 comparisons and the thirteenth in all 30. The 53 are 25 comparisons of `mi` on rows as given and 28 of `mi` with `window_size=2`. None is a call of `transfer_entropy`, because a quantity over time reads its signals in 32 bits (R163). The largest difference of an estimate is 0.929092 against 0.913665 bits, for `mi` with `window_size=2` under `'zca'`. The 702 calls of the record of the step F-80 return the same before and after the step. So do the 142 calls of `wider_record_of_calls.py`.

### The findings of the step F-81

The step repairs the entries R153 and R149. It found the entries R162 to R168 and repairs R162. The entries R151 and R164 join the points that wait for the owner. Each new entry is older than the step. The script of the step is `established/audit_before_release_probes/values_that_are_not_finite_and_channels_of_one_value.py`. Its part 4 prints the calls of R163, R164 and R166.

R162. *ZCA, PCA and the autoregressive whitening read the rounding of the mean of a channel of one value.* The three transforms subtract the mean of each channel. In 64 bits the mean of 2000 values of 0.1 is not 0.1, so the channel was one small number in every row after the subtraction. `ZCA` gave 0.0348 in every row for the value 0.1 beside a channel of the scale 1e-9. `ARWhitening` gave two values. `PCA` kept the number in the component without variance. The estimate of a call then depended on the value of the channel. With a Y that follows the other channel of X in 2000 rows, `nmi.mi` under `time_transform='ar'` with the Gaussian estimator returned 0.502966 bits for the values 0.1, 0.3 and 0.7 and 0.502902 bits for the value 5. `reference/MESSAGES.md:178` says "A constant channel carries no information." Rule 6 gives each value the outcome of the value 5. The entry is repaired in the step F-81 (its item 2).

R163. *A quantity over time preprocesses and checks an array of 64 bits in 32 bits.* `_offset_series` of `analysis/estimate.py` reads each signal through `_series_of`. That function converts an array to a tensor of 32 bits (`as_tensor`). A tensor of 64 bits keeps its precision there. The preprocessing and the check of the signals come afterwards (`prepare`). `mi` passes its signals to the preprocessing in the precision of the caller. X is 1e6 plus 1e-3 times a drive, in 64 bits. Y is the drive one sample earlier plus noise, in 4000 samples. `nmi.mi(x, y, lag=1, window_size=1, preprocessing=nmi.Preprocessing(channel_transform='std'), estimator=nmi.Estimator('gaussian'))` returns 0.5023 bits. `nmi.transfer_entropy(source=x, target=y, history_window=1, preprocessing=nmi.Preprocessing(channel_transform='std'), estimator=nmi.Estimator('gaussian'))` returns 0.0000 bits and warns "The signal `source` has constant channel(s) [0]". With the mean of X subtracted before the call and without a preprocessing it returns 0.5022 bits. Without a preprocessing `mi` returns 0.0000 bits and warns that channel 0 of the signal `x` lies far from zero. `reference/MESSAGES.md:184` says of that warning "Subtract the mean of each channel before the call, while the data are still in double precision, or set `Preprocessing(channel_transform='std')` to centre each channel before the rows are built." `reference/USING.md:521` says "Every call also checks its signals after any preprocessing and before rows are built." The route of `mi` follows both sentences. Rule 6 gives the quantities over time the same route. The twelfth kind of check of `rules_as_checks.py` passes for `transfer_entropy` on the code before the step F-81 for this reason. The entry is repaired in the step F-82 (its item 1).

R164. *KSG with `gaussianize=True` returns another estimate after a monotone change that leaves a few values of a column far from the others.* A and B are the rows of item 1 of the step F-81. `ksg_mi(a, b, exclusion_window=0)` returns 0.2357 nats. With channel 0 of B raised to the power 3 it returns 0.2357 nats. To the power 9 it returns 0.2438 nats, to the power 21 it returns 0.1710 nats and to the power 41 it returns 0.0382 nats. With `np.exp(20 * b[:, 0])` as the channel it returns -0.0060 nats. Each of these changes keeps the order of the values. With one value of the channel set to 1e10 the call returns -0.0152 nats. `reference/THEORY.md:94` says "Each column is scaled to unit variance and given tie-breaking noise of $10^{-8}$ standard deviations". It continues "With the default `gaussianize=True`, each column is then replaced by the standard normal quantile of its rank (Holmes and Nemenman, 2019). A monotone change of one column then leaves the estimate unchanged, as it leaves the information unchanged." `ksg.prepare` follows the order of these sentences. After the power 21 the largest values set the standard deviation. The other values then lie closer together than the noise, so the noise sets their order. The search gives 276 of the 400 rows another rank than the column has before the change. After the power 3 no row gets another rank. A call of the library warns "Channel 0 of the signal `y` has heavy tails" for such a column. `nmi.mi(a, y, estimator=nmi.Estimator('ksg', exclusion_window=0))` returns 0.3400 bits before the change and 0.2669 bits after the power 21. With `preprocessing=nmi.Preprocessing(channel_transform='copula')` it returns 0.3400 bits. A direct call gives no message. The two sentences of the page cannot both be true for such a column, so the entry joins the points that wait for the owner, as point 26 of that part.

R165. *The second line of the data check gives rows of one value a scale above zero.* X has the value 0.1 in 2000 rows. `nmi.mi(x, noise, estimator=nmi.Estimator('gaussian'))` logs "Data check: 2000 rows reach the estimator, a nonparametric estimate holds none out. Their scale is x 1.49e-08 and y 0.999." For the value 0.7 the line gives "x 1.19e-07". After the step F-81 the same call warns that the channel is constant. The first line of the check then gives the signal no scale. `report_rows` of `analysis/report.py` takes the standard deviation of the first rows in the 32 bits of the rows. `reference/MESSAGES.md:366` says that the line gives "the typical scale of the rows of each variable". For rows whose squares are beyond the range of 32 bits the same computation raises the warning of numpy "overflow encountered in square" (the call of R164 with the power 41). The entry belongs to the findings on the messages.

R166. *No page gives the share of the largest standard deviation below which ZCA does not sphere a channel.* `ZCA.fit` raises every variance below a share of 1e-8 of the largest variance to that share before it takes the inverse root. A channel beside a channel of the scale 1 in 4000 rows has a standard deviation of 0.9999 after the transform at the scale 1e-3, 0.9976 at the scale 1e-4, 0.09976 at the scale 1e-5 and 0.009976 at the scale 1e-6. `reference/PARAMETERS.md:107` says that `'zca'` spheres the channels. The docstring of `ZCA` says "Directions of no variance are left unscaled." The transforms call a channel constant when its standard deviation is no more than a share of 1e-8 of the largest (`CONSTANT_SHARE`). The channel of the scale 1e-5 varies by that judgement. `Standardize` gives it a standard deviation of 1. No page and no docstring gives the share of `ZCA`. The entry belongs to the findings on the pages.

R167. *The docstring of `ChannelScaling` names the standard deviation, but without centring the scale is the root mean square about zero.* The scaling of the input of an encoder without biases does not centre (`ChannelScaling(centre=False)`). `ChannelScaling.fit` then divides a channel of the value 0.1 by 0.1, a channel of the value 0.7 by 0.7 and a channel of the value 5 by 5, before and after the step F-81. The docstring of the class says that the mode `'channel'` divides each channel "by its own standard deviation" and that a channel that does not vary "keeps a scale of 1". It says of `centre=False` only that it "turns the centring off". The mode `'times'` of the same class divides by a root mean square without centring. `reference/PARAMETERS.md:142` says so for spike times. The step F-81 leaves this path as it is. The entry belongs to the findings on the docstrings.

R168. *A direct call of `gaussian_mi` returns nan for a value whose square is beyond the range of 64 bits.* With one value of 1e200 in the rows of item 1 of the step F-81, `gaussian_mi(a, y)` returns nan after the warnings "invalid value encountered in divide" and "invalid value encountered in slogdet". `ksg_mi(a, y, exclusion_window=0)` returns 0.2761 nats after the warning "overflow encountered in square". With a value of 1e39 the two calls return 0.2740 and 0.2587 nats without a warning. The value is finite, so the refusal of the step F-81 does not stop the call. A call of the library refuses such values, because they are beyond the range of its rows of 32 bits. Principle 2 says that "the message gives the reason". The entry waits for a step of its own.

R151 joins the points that wait for the owner, as point 25 of that part. Part 3 of the script passes X of the shape (200, 1, 2, 3, 4) to `nmi.mi`. The step F-81 changes none of these calls. `cnn2d`, `gru` and `lstm` refuse the rows with a message of the library. So does `pairwise=True`. `cnn`, `tcn`, `deepsets`, `lru`, `mlp`, `transformer` and the concat critic stop with an error of torch. KSG returns 0.0000 bits and the Gaussian estimator returns 0.1834 bits, because both read every row as one flat vector. An encoder of the caller that flattens its rows returns 0.0000 bits. The MLP on X of the shape (200, 1, 2, 3) returns 0.0008 bits. The check of the shapes refuses rows of fewer than two axes and passes every other array (`DataValidator._validate_shape`). `_flat_size` of `analysis/task.py` counts the values of a row over three or four axes, so the MLP is built for 2 values where a row of five axes has 24. `reference/USING.md:349` and its line 358 name rows of two, three and four axes. No written sentence says what a call does with rows of five axes. Principle 2 settles only that a call that stops gives the reason. The other question changes which calls return a number, so it waits for the owner.

### F-82 A quantity over time preprocesses and checks its signals in the precision of the caller

**Why.** The step repairs the entry R163 of the findings of the step F-81. A quantity over time is one of the nine functions that build their rows from offsets in time, such as `transfer_entropy`. Such a function builds one series for each signal, a tensor with one row for each step of time. It applies the preprocessing to the series and checks them. It then builds its rows from them as floats of 32 bits (`build_offset_arrays`). The entry R163 is about the series of an array. The step found the same fault in the series of a record of a continuous signal and repairs it as well (R169 in the findings of this step). The two items below keep their numbers through every paragraph of this step.

1. *The series of an array of 64 bits were floats of 32 bits (R163).* `_series_of` of `analysis/estimate.py` reads an array through `as_tensor`. That function converted every array to floats of 32 bits and left a tensor as it was. The preprocessing and the check therefore read an array in 32 bits and a tensor in its own type. X is 1e6 plus 1e-3 times a drive, in 4000 samples of 64 bits. Y is the drive one sample earlier plus noise, so the transfer entropy from X to Y over one step is 0.5 bits. Floats of 32 bits are 0.0625 apart at 1e6, so every sample of X is 1e6 in 32 bits. The script of the step draws these signals anew, so its estimates differ from those of the entry R163 in their last digit. `nmi.transfer_entropy(source=x, target=y, history_window=1, preprocessing=nmi.Preprocessing(channel_transform='std'), estimator=nmi.Estimator('gaussian'))` returned 0.0000 bits and warned "The signal `source` has constant channel(s) [0]." The same call on `torch.tensor(x)` and `torch.tensor(y)` returned 0.5020 bits. `nmi.mi(x, y, lag=1, window_size=1)` with the same settings returns 0.5022 bits for the arrays and for the tensors. The call on the arrays also returned 0.0000 bits under `'zca'`, under `'pca'` and under `'copula'`. With KSG under `'std'` it returned 0.0029 bits and warned that 100% of the values of X tie. Without a preprocessing the check warned about a constant channel. The check of `mi` warns there that channel 0 lies more than `warn_offset_above` standard deviations from zero. Whole numbers of 64 bits had the same fault. X is 1000000000 plus the whole numbers -3 to 3. Y follows these numbers one step later. Under `'std'` the call returned 0.0000 bits for the array and 1.1951 bits for the tensor of the same numbers.
2. *The series of a record of a continuous signal were floats of 32 bits (R169).* The records of a call go onto one grid with one row for each step of time (`one_step_series` and `grid_rows` of `data/offsets.py`). A plan of rows cuts the windows of that grid (`RowPlan`). It has two routes for records. The route `'unfold'` reads streams on a regular clock that start together and step together. The route `'grid'` reads every other stream at the times of the rows. Both routes cut the windows of a continuous stream as floats of 32 bits. The call of item 1 returned 0.0000 bits with the same warning for `nmi.Continuous(x, sample_rate=1)`, for `nmi.Continuous(x, timestamps=t)` and for `nmi.Continuous(torch.tensor(x), sample_rate=1)`. It did so on the route `'grid'` for records with a pause of 40 steps and for records with `interpolation_method='linear'` or `'previous'`. `nmi.mi(x, y, lag=1, window_size=1)` on the same records returns 0.5022 bits. With the pause it returns 0.5021 bits.

**Rule.** `reference/MESSAGES.md:184` says of the warning about a channel far from zero "The networks process their rows in single precision (about seven significant digits)." It continues "Subtract the mean of each channel before the call, while the data are still in double precision, or set `Preprocessing(channel_transform='std')` to centre each channel before the rows are built." `reference/USING.md:521` says "Every call also checks its signals after any preprocessing and before rows are built." The paragraph **As executed** of the step W-14 of `plan/part2/4_data_training.md` says "`Preprocessing` acts on the series of the grid before the rows are built." Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." `mi`, `conditional_mi` and `interaction_information` pass each signal to the preprocessing and to the check in the type of the caller. A quantity over time does so for a tensor. The series of an array and the series of a record are the paths that do not.

**Change.** `float_type_of` of `neural_mi/data/arrays.py` gives the type of floats that keeps every value of an array or of a tensor. This type is floats of 32 bits for floats of at most 32 bits, for whole numbers of at most 16 bits and for bools. It is floats of 64 bits for every other type. For item 1, `as_tensor` gives the series of an array this type. A tensor stays as it is, as before the step. For item 2, a plan of rows takes the switch `in_single_precision` (`RowPlan`). `grid_rows` builds the grid of a quantity over time with `in_single_precision=False`. The plan passes the switch to `prep_shift_side` on the route `'unfold'` and to the window manager on the route `'grid'`. `float_tensor` and the two builders of `ContinuousWindowDataset` then give the windows the type of `float_type_of`. Every other plan keeps the default, so the rows of `mi` and of `create_dataset` are floats of 32 bits as before the step. `build_offset_arrays` turns the series into rows of 32 bits after the preprocessing and the check, as before the step. A record of spikes or of labels is read as before the step.

**Tests.** The step adds `tests/test_precision_of_a_quantity_over_time.py` with 12 tests and 208 cases. 109 cases fail on the code before the step. The other 99 cases are inputs that the step leaves as they are, such as a tensor without a record, a signal of 32 bits and the data of the caller after a call. A channel transform keeps the variation of the signal of item 1 in seven forms of the signal and under four transforms (28 cases). The estimate lies within 0.02 bits of 0.5 bits in each of these cases. The forms are an array, a tensor, a record with a rate, a record with time stamps, a record of a tensor, a record with a pause and a record with an interpolation. Without a preprocessing the check names `warn_offset_above` and no constant channel in each form (7 cases). Each quantity over time under `'std'` returns what it returns for the signal whose mean the caller subtracted, within 1e-6 bits, for arrays and for records (22 cases). The pairs of the channels return the known answer for an array and for a record (2 cases). Whole numbers of 64 bits give the estimate of the same numbers as floats of 64 bits (3 cases). An array of 64 bits and a record of it give the estimate of a tensor of 64 bits digit by digit, without a transform and under six preprocessings, for the Gaussian estimator and for KSG (28 cases). The series that the builder of the rows reads have 64 bits and the rows that it returns have 32 bits (14 cases). `float_type_of` and `float_tensor` give each of eleven types of an array and of a tensor its type of floats (11 cases). The series of a record have that type on a regular clock, with a pause and with an interpolation (33 cases). `create_dataset(..., keep_every_window=True)` returns floats of 32 bits (6 cases). A call leaves the data of the caller as they are (24 cases). It does so with a permutation test, with the pairs, with a stride, with two lags and in both directions as well (30 cases). Two existing tests compared the series of a quantity over time with values of 32 bits. `test_a_recording_on_one_clock_gives_its_samples_up_to_the_last_one` of `tests/test_recorded_rows.py` compares the series with the samples of the caller after the step. `_assert_rows_of_one_step` of `tests/test_signals.py` compares the series with the rows of `create_dataset`, so it rounds the series to 32 bits after the step.

**Pages.** No page changes what it says of the behaviour, because the step restores what the pages say. `reference/TESTING.md` gains the row of the new test file.

**Numbers.** Three kinds of call return something else. A quantity over time under a preprocessing returns another estimate for an array of floats of 64 bits, for an array of whole numbers of more than 16 bits and for a record of such data. For a signal that floats of 32 bits do not resolve, the estimate changes from the estimate of a constant channel to the estimate of the signal, as from 0.0000 to 0.5020 bits in item 1. For every other such signal the estimate can change in its last digits, because the transform is fitted on the values of 64 bits and its result is rounded to 32 bits once, at the rows. The estimate becomes the one that a tensor of 64 bits returned before the step. Without a preprocessing the rows of a call are the same numbers of 32 bits as before the step, so the estimate stays. The check of the signals reads the series of 64 bits there. For a signal that floats of 32 bits do not resolve it warns about `warn_offset_above`. It warned about a constant channel there before the step. A transfer entropy from a channel of one value gives or loses the warning that its estimate is negative, because the sign of the rounding of its arithmetic changes with the last digits of the other signal (R171 in the findings of this step). No call returns something else for floats of at most 32 bits, for whole numbers of at most 16 bits, for bools, for a tensor without a record and for a record of spikes or of labels.

**Done when.** The 208 cases pass. The script of the step prints the lines of its docstring. After the step each form of a signal of 64 bits returns in the script what the tensor of 64 bits returns. The fourteenth kind of check fails on the code before the step and passes after it. The paragraph **As executed** names every line of the two records of calls that changes.

**As executed.** `established/audit_before_release_probes/the_precision_of_the_series_of_a_quantity_over_time.py` runs 269 calls in six parts. Part 1 passes the signal of item 1 in seven forms to `mi` and to `transfer_entropy`, without a preprocessing and under each channel transform. Part 2 passes such signals to each quantity over time and to the pairs of the channels. Part 3 passes records that the plan reads on the route `'grid'`. Part 4 passes signals near zero and prints nine digits of each estimate. Part 5 passes whole numbers. Part 6 passes the arrays of the entry R127. The docstring of the script contains its output on the commit `76964f9` (459 lines) and after the step (405 lines). 8 calls stop before the step and after it. All 8 are calls of part 6. 94 calls return something else after the step. 60 of them return another estimate. The other 34 return the same estimate with other messages. The 175 other calls print the same lines before and after the step.

Item 1. After the step the call of item 1 on the arrays returns 0.5020 bits under `'std'`, under `'zca'` and under `'pca'` and 0.5010 bits under `'copula'`. The tensors return these values before and after the step. With KSG under `'std'` the call returns 0.5271 bits. Without a preprocessing it returns 0.0000 bits as before the step, because X has one value in the rows of 32 bits. Its check then warns "Channel 0 of the signal `source` lie more than Preprocessing(warn_offset_above=100000) of their standard deviations from zero." The line of the data check gives the signal the scale "0.00101 to 0.00101". Before the step the line gave the signal no scale. With the mean of X subtracted before the call and without a preprocessing the call returns 0.5020 bits before and after the step. Part 2 has eleven calls of the nine functions. S is 1e6 plus 1e-3 times a series that follows its own last value with the weight 0.8, so one step of its past gives 0.737 bits about its next value. Under `'std'`, `active_information_storage(s, history_window=1)` returns 0.7176 bits, `cross_predictive_information` returns 0.5022 bits, `conditional_transfer_entropy` returns 0.5023 bits, `mi_rate` returns 0.5025 bits and `directed_information_rate` returns 0.5024 bits. `instantaneous_exchange` returns 0.0004 bits, because Y follows X one step later. Each of the eleven calls returned 0.0000 bits before the step. A source with two channels has X and noise of the same offset and scale. Under `'std'`, `nmi.transfer_entropy(source=source, target=y, history_window=1, pairwise=True)` returns 0.5020 and 0.0003 bits for its two pairs. It returned 0.0000 bits for both before the step. The array of whole numbers of item 1 returns 1.1951 bits.

Item 2. After the step the call of item 1 returns 0.5020 bits for `nmi.Continuous(x, sample_rate=1)`, for `nmi.Continuous(x, timestamps=t)` and for `nmi.Continuous(torch.tensor(x), sample_rate=1)`. The eleven calls of part 2 return for records what they return for arrays. On the route `'grid'` the call returns 0.5019 bits for records with a pause of 40 steps and 0.5020 bits for records with `interpolation_method='linear'` or `'previous'`. With a record of spikes as the third signal, `conditional_transfer_entropy` returns 0.5018 bits. Each of these calls returned 0.0000 bits before the step. A record of the whole numbers of item 1 returns 1.1951 bits.

The last digits. Part 4 has 105 calls on signals of the scale 1. X has two channels and Y follows the first one. 14 of the calls return another estimate after the step. Each is a call on an array of 64 bits or on a record of it. Each returns after the step what the tensor of 64 bits returns before and after it. With the Gaussian estimator the estimate changes under `'zca'` from 0.502058774 to 0.502058773 bits. With KSG it changes under `'std'` from 0.493635864 to 0.493626479 bits, under `'zca'` from 0.500198531 to 0.500204912 bits, under `time_transform='ar'` from 0.501002277 to 0.501014705 bits and under both `'std'` and `'ar'` from 0.501014705 to 0.501002277 bits. With X 1000 away from zero the Gaussian estimate under `'std'` changes from 0.502059237 to 0.502058770 bits. A network of 20 epochs on 2000 samples under `'std'` returns 0.486974 bits after the step and returned 0.487133 bits before it. The 20 calls of `mi_rate` return the same nine digits before and after the step. So does every call of the part on an array of 32 bits, on a record of it and on a tensor. The 20 calls of part 5 on whole numbers of at most 16 bits, on bools and on floats of 16 bits beside a target of 32 bits return the same nine digits as well.

*Points that the practice of the library settles.* Each of the four points below follows what the library does in the same case elsewhere. None of them changes which samples a call reads.

1. The switch has the name `in_single_precision`. `not_finite` and `refuse_not_finite` of `data/arrays.py` have a switch of this name for the same question, whether a value is read in the 32 bits of the rows.
2. The switch is no part of `keep_every_window`. `create_dataset(..., keep_every_window=True)` cuts such a grid too and returns its windows as the rows of a call. The step F-57 of `plan/part2/6_audit_fixes.md` says "The rows of a call hold numbers of 32 bits." That call therefore returns floats of 32 bits as before the step.
3. A signal that floats of 32 bits represent exactly keeps a series of 32 bits. These signals are floats of at most 32 bits, whole numbers of at most 16 bits and bools. Such a series contains every value of the caller, so the preprocessing and the check read what the caller gave. The calls on these signals return what they returned before the step.
4. The series of an array of 64 bits shares the memory of the array, as the series of an array of 32 bits did before the step (`torch.as_tensor`). No step of a call writes into a series. The 54 cases of the last two tests assert this for the data of the caller.

*Checks.* The 208 cases pass. The whole suite passes with 4585 passed and 2 skipped. `rules_as_checks.py` gains a fourteenth kind of check, "the mean of a signal far from zero". It gives each signal of 64 bits an offset of the size 1e6 and a scale of 1e-3. Under a channel transform the call must return the estimate and the warnings of the call on the same signals with the mean of each channel subtracted before the call. The calls are the twelve functions of a quantity on arrays and on records, under `'std'`, `'zca'`, `'pca'` and `'copula'`, for the Gaussian estimator and for KSG. These are 192 comparisons. The script runs 1960 checks of 14 kinds on 1356 recorded calls. None fails. On the commit `76964f9` the fourteenth kind fails in 144 of its 192 comparisons. The 144 are the comparisons of the nine quantities over time. The 48 comparisons of `mi`, of `conditional_mi` and of `interaction_information` pass before and after the step. Of the 1164 calls of the record of the step F-81, 8 return something else after the step. They are the calls of `transfer_entropy` with `history_window=2` and the Gaussian estimator on a source of one value alone in its signal, under `'std'` and under `time_transform='ar'`, for the four values of the channel. Each returns 0.000000 bits before and after the step. Under `'std'` it gave two warnings before the step and gives one after it. Under `'ar'` it gave one warning and gives two. The warning that comes or goes is "TE(source→target) estimate is negative (-0.0000 bits)." The measured value of such a call is -2.56e-15 bits or 0 bits (R171). After the step the array gives the warnings that the tensor of 64 bits gave before it. The 142 calls of `wider_record_of_calls.py` return the same before and after the step.

### The findings of the step F-82

The step repairs the entry R163. It found the entries R169 to R171 and repairs R169. Each new entry is older than the step. The script of the step is `established/audit_before_release_probes/the_precision_of_the_series_of_a_quantity_over_time.py`. Its part 5 prints calls of R170. Its part 6 prints the calls of the entry R127. The step leaves the calls of R127 as they are.

R169. *A quantity over time preprocesses and checks a record of a continuous signal in 32 bits.* The entry R163 names an array. A record of a continuous signal reaches the preprocessing by another path, the grid of the quantity (`grid_rows` of `data/offsets.py`). The plan of that grid cut the windows of a continuous stream as floats of 32 bits on both of its routes (`prep_shift_side` of `data/shifters.py` and the two builders of `ContinuousWindowDataset`). X and Y are the signals of item 1 of the step F-82. `nmi.transfer_entropy(source=nmi.Continuous(x, sample_rate=1), target=nmi.Continuous(y, sample_rate=1), history_window=1, preprocessing=nmi.Preprocessing(channel_transform='std'), estimator=nmi.Estimator('gaussian'))` returned 0.0000 bits and warned "The signal `source` has constant channel(s) [0]." It did so for records with time stamps, for records with a pause, for records with an interpolation and for records of tensors of 64 bits as well. `nmi.mi(x, y, lag=1, window_size=1)` on the same records returns 0.5022 bits. The rule is the one of R163. The entry is repaired in the step F-82 (its item 2).

R170. *A call on a signal of floats of 16 bits shows a warning of numpy.* X has the whole numbers -3 to 3 as floats of 16 bits in 2000 rows. Y is an array of 32 bits. `nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))` warns "overflow encountered in cast". The warning is a `RuntimeWarning` of numpy. `_in_rows` of `data/arrays.py` compares the absolute values of a signal with the largest float of 32 bits. Numpy casts that number to the 16 bits of the signal for the comparison. The number is infinite in 16 bits. The comparison is true for every finite value of 16 bits, so the check of the values returns what it should. The warning comes with `mi` on rows as given, with `mi` under a window, with a tensor, with a record and with `transfer_entropy`. `nmi.transfer_entropy` on records adds the note "'overflow encountered in cast' was raised 2 times in this call and shown once." The warning is there on the commit `a813f81`. The comparison of `_in_rows` came with the step F-57 (commit `69c9d1c`). Principle 4 of `plan/part2/README.md` says "Anything that may change how a result should be read is a Python warning". This warning changes nothing about how the result should be read. Principle 5 says that a message "says what the call received and what the library needs". The entry belongs to the findings on the messages.

R171. *A call warns that an estimate is negative when the measured value is zero up to the rounding of the arithmetic.* X has the value 5 in 400 rows of 64 bits and Y is noise. `nmi.transfer_entropy(source=x, target=y, history_window=2, estimator=nmi.Estimator('gaussian'))` returns 0 bits. It warns "The signal `source` has constant channel(s) [0]." and "TE(source→target) estimate is negative (-0.0000 bits). The quantity cannot be negative. It is reported as 0 bits and the measured value is kept as estimate_raw in result.repeats." The measured value is -2.56e-15 bits. After the step F-82 the measured value of the same call under `channel_transform='std'` is 0 bits for an array of 64 bits. The call then gives no warning about a negative estimate. For an array of 32 bits it is -2.56e-15 bits and the call warns. Under `time_transform='ar'` the two types change places. Whether the warning comes therefore depends on the last digits of Y. `floor_at_zero` of `analysis/estimate.py` counts every value below zero as negative. `reference/MESSAGES.md:50` says of the message "Its negative value is a value near zero that the bias and the spread of the estimator moved below zero." Here the rounding of the arithmetic moved the value. Principle 4 of `plan/part2/README.md` says "Anything that may change how a result should be read is a Python warning". No written sentence gives a size below which a negative value is rounding. The entry belongs to the findings on the messages.

### F-83 The training follows the written rules on the network of an epoch, the scheduler, the split, the augmentations and the ceiling of InfoNCE

**Why.** The step repairs the entries R81, R82, R84 to R88 and R117. Each of them is about the training of a network or about the messages on it. A training keeps some rows out (the held-out rows) and scores the network on them after every epoch. The epoch that the library picks from this held-out curve is the best epoch. The library reports the estimate from the network of the best epoch. Under `Evaluation(peak_fraction=...)` below 1 it can report the estimate from the network of an earlier epoch, the conservative epoch. The step found the entries R172 to R179 and repairs R172, R173 and R177 as well. The script of the step draws its signals anew, so its numbers differ from those of the entries. The seven items below keep their numbers through every paragraph of this step.

1. *`coding_precision()` scored another network than the one of its estimate (R81).* The function trains one network on the clean data and scores it on corrupted copies of the same rows. The coding precision is the smallest level of corruption at which the MI falls below 0.9 times the estimate of the clean data (`threshold_fraction`). The trainer left the network of the best epoch loaded, even when the estimate came from the conservative epoch. X has 1500 rows of four channels and Y is X plus 0.3 times noise. `nmi.coding_precision(x, y, corruption_levels=[0.25, 0.5, 1, 1.5, 2, 3], training=nmi.Training(max_epochs=40), evaluation=nmi.Evaluation(peak_fraction=0.5))` reported the estimate 3.3848 bits from the conservative epoch 12. Its row for the level 0 gave 6.2130 bits, the value of the network of the best epoch 36. The rows of the other levels came from this network too. The threshold was 3.0463 bits, so the call reported a coding precision of 2.0.
2. *The class `ReduceLROnPlateau` lowered the learning rate while the held-out MI rose (R82).* `Training(scheduler=...)` takes the name of a scheduler or a class of torch. The scheduler `ReduceLROnPlateau` lowers the learning rate when a value stops improving. The trainer gives it the held-out MI. The name `'plateau'` builds the class with `mode='max'`, so a rise of the value is an improvement. The class itself kept the default of torch, `mode='min'`. It therefore read a rise of the held-out MI as an epoch without an improvement. X has 1200 rows of six channels and Y is the first three channels plus 0.5 times noise. `nmi.mi(x, y, training=nmi.Training(max_epochs=60, patience=60, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau))` returned 2.1218 bits. Its learning rate was 5.0e-09 after the last epoch. The same call with `scheduler='plateau'` returns 3.3167 bits. Its learning rate stays at 5.0e-04, the default.
3. *A split without room for its blocks or without a row to train on stopped with an error of numpy or of torch (R84, R177).* The blocked split holds out k blocks of b rows. The starts of two blocks lie at least b + 1 rows apart, so the blocks need k * (b + 1) rows. The split tested only whether the rows leave one start for each block. `nmi.mi(x, y, split=nmi.Split(train_fraction=0.2, n_test_blocks=60), training=nmi.Training(max_epochs=3))` on 100 rows stopped with "Cannot take a larger sample than population when 'replace=False'", an error of numpy. The page on the messages says that such a call splits the rows at random. The second case is a share of training rows that is less than one row. `nmi.mi(x, y, split=nmi.Split(train_fraction=0.05))` on 15 rows has 0.75 rows to train on. It stopped with "a must be greater than 0 unless no samples are taken", an error of numpy. With `split_method='random'` it stopped with "cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any value and is ambiguous", an error of torch.
4. *The reconstruction loss read the decoders of the last epoch (R85).* Under `Model(use_decoder=True)` a training adds decoders to the critic. A decoder is a network that rebuilds the rows from their embeddings. The result reports the loss of this reconstruction as `decoder_recon_loss`. The trainer kept a copy of the critic at each epoch and no copy of a decoder. The reported loss therefore paired the critic of the best epoch with the decoders of the last epoch. X has 300 rows of ten channels and Y is the first three channels plus 0.5 times noise. `nmi.mi(x, y, model=nmi.Model(use_decoder=True, reconstruction_weight=1.0), training=nmi.Training(max_epochs=80, patience=80, learning_rate=5e-3))` has its best epoch at 19. It reported a loss of 0.3870. The loss of the decoders of epoch 19 is 0.0759.
5. *Two augmentations of images stopped with an error of torch and a third one changed its setting without a message (R86).* An augmentation changes the training rows at random before the network reads them. On images of 6 by 10, `Training(augmentation_params_x={'random_rotation_90': True})` stopped with "shape mismatch: value tensor of shape [14, 1, 10, 6] cannot be broadcast to indexing result of shape [14, 1, 6, 10]". On images of 4 by 4, `{'random_crop': True}` with its default padding of 4 stopped with "Argument #4: Padding size should be less than the corresponding input dimension, but got: padding (4, 4) at dimension 3 of input [64, 1, 4, 4]". The blur `{'gaussian_blur': {'kernel_size': 4}}` ran with a kernel of 5 and gave no message.
6. *Warnings about a ceiling came for estimators without that ceiling (R87, R117, R172).* InfoNCE cannot report more than the logarithm of the number of rows that it scores. This limit is its ceiling. SMILE, TUBA and NWJ can report more. The warning that the chosen epoch may be unreliable compared the held-out curve of every estimator with this ceiling. X has 400 rows of eight channels and Y is X plus 0.01 times noise. The 40 held-out rows give a ceiling of 5.32 bits. `nmi.mi(x, y, estimator=nmi.Estimator('smile'), training=nmi.Training(max_epochs=150, learning_rate=5e-3, patience=150))` returns 21.78 bits. The call warned "The chosen epoch may be unreliable. 95% of the epochs of the smoothed held-out curve lie above Evaluation(saturated_above_ceiling_fraction=0.9) of its ceiling". Four more places read the ceiling for every estimator (R172). They are the rigorous correction, `dimensionality()`, the note about few held-out rows and two lines of the log. The rigorous correction cuts the rows into gamma chunks for several values of gamma and fits a line to the estimates. It calls the fit unreliable when the estimates at one of these values lie near the ceiling. For this reason alone a rigorous call with SMILE returned 9.283 bits with `is_reliable=False`. The two thresholds `Evaluation(warn_ceiling_fraction_above=...)` and `Evaluation(warn_saturated_epoch_fraction_above=...)` belong to these warnings. A call that set them with SMILE got no message that they have no effect.
7. *A random split gave no warning for windows that move (R88).* Under `Training(use_random_window_offset=True)`, the default, a training window moves by less than one step at each epoch. It then reads samples of the window after it. The blocked split takes this into account in its warning about rows that share samples. The random split compared the windows at the places where they are cut. `nmi.mi(x, y, window_size=10, split=nmi.Split(split_method='random'), training=nmi.Training(max_epochs=2))` on 3000 samples gave no warning. With `step_size=5` its warning named 2 rows around a held-out row. A row that moves reaches 3 of them.

**Rule.** The lines of the pages are those of the commit `2e14548`. For item 1, `reference/USING.md:324` says "Every $\tau$ scores the training rows behind the reported estimate (`Evaluation(train_eval_rows=...)`), in the blocks of the baseline, so the value at $\tau = 0$ is the reported estimate." For item 2, `reference/PARAMETERS.md:180` says of the schedulers "`'plateau'` follows the held-out curve instead." Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." The name and the class are two paths to one scheduler. For item 3, `reference/MESSAGES.md:138` says "The requested blocks do not fit the dataset, so the split fell back to a random split. A random split leaks between neighbouring windows of a time series." `reference/INTERNALS.md:180` says of the trainer "Its random split warns when rows share samples, as does the split that `dimensionality()` shares across its fits." The first decision of `CLAUDE.md` says "The library refuses only what it cannot do. The message of a refusal gives the reason." For item 4, `reference/USING.md:969` says "`decoder_recon_loss` in `repeats` is the weighted reconstruction term at the best epoch." For item 5 the rule is the first decision again. The step F-57 of `plan/part2/6_audit_fixes.md` says "`kernel_size` of `gaussian_blur` is a whole number of at least 1." An even kernel therefore runs. Principle 4 of `plan/part2/README.md` says "Anything that may change how a result should be read is a Python warning". For item 6, `reference/USING.md:786` says "InfoNCE cannot report more than the logarithm of the number of samples on which it is evaluated." `reference/THEORY.md:51` says "Unlike InfoNCE, SMILE has no $\log N$ ceiling". `reference/INTERNALS.md:223` says "A bound that cannot exceed the log of the number of rows that it scores also sets `log_n_ceiling=True`." InfoNCE is the only estimator that sets it. Principle 3 says "A setting that the chosen path does not read produces a warning that names it." For item 7, `reference/USING.md:500` says "A shifting row reaches up to one step further. The leak check of the split takes this into account."

**Change.** For item 1, the trainer keeps the state of the conservative epoch when the estimate comes from it (`TrainingRun.estimate_state` of `neural_mi/training/trainer.py`). `coding_precision()` loads this state before it scores the first level. For item 2, `_plateau` of `neural_mi/training/optim.py` builds `ReduceLROnPlateau` and every class of it with `mode='max'`. A `mode` in `Training(scheduler_params=...)` replaces this mode. A class of the caller whose constructor takes no `mode`, or passes a mode itself, is built from the arguments of the caller alone. For item 3, `create_blocked_split` of `neural_mi/training/split.py` tests whether the rows outside the blocks are at least as many as the blocks. When they are fewer it warns and returns the split of `create_random_split`. The check of a random split for rows that share samples then runs as well. `check_training_rows` refuses a split without a row to train on. The trainer and `dimensionality()` call it. For item 4, the state of an epoch contains the critic and its decoders (`Trainer.state` and `Trainer.load_state`). For item 5, the rotation and the crop refuse rows that they cannot use when the first batch reaches them. `check_augmentations` warns about an even kernel of the blur before any work. For item 6, `has_log_n_ceiling` of `neural_mi/estimators/__init__.py` says whether an estimator has the ceiling. The five places of the item read it. `neural_mi/validation.py` names the two thresholds among the settings without an effect when the estimator has no such ceiling. For item 7, `warn_if_random_split_leaks` takes the switch `moves` and adds one step to the reach of a row that moves, as the check of the blocked split does.

**Tests.** The step adds `tests/test_training_of_a_network.py` with 40 tests and 141 cases. 96 cases fail on the code before the step. The other 45 cases are inputs that the step leaves as they are, such as a scheduler given by its name, blocks that fit and a curve of InfoNCE near its ceiling. For item 1, the row of the level 0 is the estimate for two estimators, two methods and two choices of the corrupted signal, and with `peak_fraction=1.0` too (9 cases). For item 2, the name, the class and a class of it get the mode `'max'`, keep the learning rate while a value rises and return one estimate. A mode of the caller replaces the mode of the library. A class that takes no mode keeps its own (17 cases). For item 3, the split falls back exactly when the blocks have no room, for every combination of a grid of row counts, shares, numbers of blocks and gaps. It is then the random split of the same seed (14 cases). Eight kinds of call without a row to train on stop with the reason under both splits. A call with just one row to train on runs under the random split (25 cases in all). For item 4, the reported loss is the loss of the decoders of the best epoch (5 cases). For item 5, the rotation, the crop and the blur run on each side of their bounds or give their message (22 cases). For item 6, only InfoNCE gives the warnings, in one estimate (8 cases), in a rigorous call and in `dimensionality()` (11 cases). The thresholds are named for the other estimators (19 cases). For item 7, the warning names the rows within the reach of the blocked split (11 cases). `tests/test_held_out.py` gains one test of the note about few held-out rows with 4 cases. 3 of them fail on the code before the step. `tests/test_wrong_values.py` pinned the old message of `dimensionality()` for one row. It pins the message of `check_training_rows` after the step.

**Pages.** `reference/USING.md` says which network `coding_precision()` freezes, which rows the rotation and the crop need and what an even kernel of the blur does. `reference/PARAMETERS.md` names the class beside `'plateau'`, says when `train_fraction` stops a call and says which thresholds only InfoNCE reads. `reference/INTERNALS.md` names the fallback of the blocked split, the reach of a row that moves and the warnings of an estimator with the ceiling. `reference/MESSAGES.md:28` gave every estimator a ceiling (R117). It gives the ceiling to InfoNCE after the step. The page also describes the warning of the random split for rows that move and gains entries for the blur and for the two thresholds. `reference/USING.md:645` and `reference/THEORY.md:160` restricted the check of the ceiling in the rigorous correction to plain MI. The step F-04 of `plan/part2/6_audit_fixes.md` counts a quantity of several terms as saturated when its joint term is. Both pages say so after the step (R173). `reference/TESTING.md` gains the row of the new test file.

**Numbers.** One kind of call returns another estimate. It is a call with `ReduceLROnPlateau`, or with a class of it that takes a `mode`, when the caller gives no `mode`. A call without room for its blocks returns an estimate in place of an error. A call of `coding_precision()` with `peak_fraction` below 1 returns other rows, and can return another coding precision, when the conservative epoch lies before the best one. Its estimate and its threshold stay. `decoder_recon_loss` changes when the best epoch is not the last one. `is_reliable` and `saturated_gammas` of a rigorous result change for SMILE, TUBA and NWJ when values of gamma in the fit lie above the threshold. Their estimates stay. A grid over one of the two thresholds of item 6 is refused with these estimators, as a grid over every other setting that no configuration reads. The messages change as the items say. No other call returns another number.

**Done when.** The 141 cases and the 4 cases pass. The script of the step prints the lines of its docstring. The seven new kinds of check fail on the code before the step and pass after it. The paragraph **As executed** names every line of the two records of calls that changes.

**As executed.** `established/audit_before_release_probes/the_training_of_a_network.py` runs 197 calls in eight parts. The parts 1 to 7 follow the seven items. Part 8 has the calls of the entry R80. That entry waits for the owner. The docstring of the script contains its output on the commit `2e14548` (403 lines) and after the step (379 lines). 37 calls stop before the step and 28 after it. 94 calls return something else after the step or give other messages. The 103 other calls print the same lines before and after the step.

Item 1. The call of item 1 returns the same estimate and the same threshold after the step. Its rows give 3.3848 bits at the level 0, 3.3697 at 0.25, 3.3112 at 0.5, 3.1110 at 1 and 2.7627 at 1.5, so the coding precision is 1.5. Before the step the rows were 6.2130, 6.1461, 5.8673, 4.9441 and 3.3183 bits. With `peak_fraction=0.8` the coding precision changes from 1.5 to 1.0. With SMILE and `peak_fraction=0.5` it changes from 3.0 to 1.5. The concat critic reports a coding precision of 1.5 where it reported none. 14 of the 19 calls of part 1 change. With `peak_fraction=1.0` nothing changes, because the estimate then comes from the best epoch.

Item 2. The call of item 2 returns 3.3167 bits after the step, as the name `'plateau'` does before and after it. With `scheduler_params={'factor': 0.5, 'patience': 3}` it returns 3.3043 bits in place of 1.4861. With `scheduler_params={'mode': 'min'}` it returns 2.1218 bits before and after the step. A class of `ReduceLROnPlateau` that forwards every keyword follows the class. A class that passes `mode='max'` itself returns 3.3167 bits before and after the step. A class that takes no keyword and sets no mode keeps the mode of torch and returns 3.0451 bits before and after the step. The other schedulers return the same estimate before and after the step (`'step'`, `StepLR`, `'cosine'`, `CosineAnnealingLR`, `'cosine_warmup'` and `ExponentialLR`).

Item 3. Part 3 asks `create_blocked_split` for 4720 combinations of 2 to 60 rows, five shares, eight numbers of blocks and two gaps. In 1030 of them the blocks have no room. Each stopped with an error of numpy before the step and gives a random split with the warning after it. In 3514 combinations the blocks fit. 3086 give blocks and 428 are refused, because their gaps leave no training row. The digest of these splits is the same before and after the step. In 176 combinations the share of training rows is less than one row. The call of item 3 on 100 rows returns 0.003370 bits after the step, with the warning about the blocks. Its split is the one of `Split(split_method='random')` with the same seed. On 1000 samples with `window_size=10` and 501 blocks the call returns 0.014973 bits. It then also warns that its random split draws the held-out rows from rows that share samples. With `window_size=1` it gives no such warning. The call on 15 rows stops with "Split(train_fraction=0.05) of 15 rows is less than one row, so no row is left to train on. A larger Split(train_fraction=...) or more data leaves training rows." `conditional_mi`, `coding_precision` and `dimensionality` give the same message under both splits. Under the random split `dimensionality()` said before the step that the rows are "too few to hold out rows and to train on the others". It said so of 300 rows with `train_fraction=0.001` too. KSG reads every row and returns 0.462619 bits before and after the step.

Item 4. The call of item 4 returns 3.354101 bits before and after the step and reports a loss of 0.075923 in place of 0.387025. With a learning rate of 2e-2 the loss changes from 0.585188 to 0.279115. The loss is not always smaller after the step, because the decoders of a later epoch can be better. For a CNN on 600 windows it changes from 0.677705 to 0.715444. With 10 epochs the loss is 0.250514 before and after the step. 9 of the 10 calls of part 4 report another loss. No estimate changes.

Item 5. The rotation says after the step "The augmentation 'random_rotation_90' rotates each row by a multiple of 90 degrees. A row keeps its shape under such a rotation only when its height equals its width. The rows have a height of 6 and a width of 10." The crop says "The augmentation 'random_crop' pads each row by reflection, so its padding must be smaller than the height and the width of the rows. The padding is 4 and the rows have a height of 4 and a width of 4." The blur warns once "The augmentation 'gaussian_blur' of nmi.Training(augmentation_params_x=...) has kernel_size=4. A kernel of an even size cannot centre on its sample, so a kernel of 5 takes its place." Its call returns 0.304861 bits before and after the step, as with a kernel of 5. Every call of part 5 that ran before the step returns the same estimate after it.

Item 6. The warning about the chosen epoch is gone for SMILE (21.777 bits) and for TUBA (8.021 bits). InfoNCE keeps it with 8.319 bits. NWJ gave none with 5.795 bits. The rigorous call with SMILE on 1200 rows returns 9.283 bits before and after the step. `is_reliable` changes from False to True and `saturated_gammas` from [1, 2, 3, 4] to []. With InfoNCE the call returns 9.426 bits and stays unreliable. The calls of `conditional_mi` and a grid over both estimators change in the same way. `dimensionality()` with SMILE, TUBA and NWJ gives no warning about a ceiling after the step. Its `dimension_at_most` stays 8, 8 and 3. A call of these three estimators that sets the two thresholds warns "These settings have no effect in this call and are ignored: Evaluation(warn_ceiling_fraction_above=...) and Evaluation(warn_saturated_epoch_fraction_above=...) (Estimator('infonce') only)." A grid over one of them with SMILE stops, because "Every configuration would give the same result." The note about few held-out rows names the noise alone for these estimators. The two lines of the log say "so the InfoNCE ceiling is log(20)" where they said "so the ceiling is log(20)".

Item 7. The call of item 7 returns 0.009572 bits before and after the step. After the step it warns that a held-out row shares samples with the row before it. With `step_size=5` the warning names 3 rows. With `step_size=20` and in `transfer_entropy(..., history_window=3, stride=4)` the warning is new as well. With `use_random_window_offset=False` nothing changes. The script counts the rows within the reach of a row for 63 geometries. The warning named this number in 35 of them before the step and names it in all 63 after it.

A review of the step by an agent ran before the commit, because the step changes numbers. It found four points. The first form gave `mode='max'` to every class of `ReduceLROnPlateau`, so a class whose constructor takes no `mode` stopped with a TypeError. `dimensionality()` called 300 rows too few when the share was too small. The warning of the blur said "so the blur uses a kernel of 5" on rows that are no images. No blur runs on such rows. The step repairs these three. The fourth is the margin of a row that moves (R179). It follows a sentence of the plan and waits for the owner.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. The class `ReduceLROnPlateau` gets the mode of the name `'plateau'`. This point changes an estimate. Rule 6 of `CLAUDE.md` settles it, because the page says that the scheduler follows the held-out curve.
2. A split without room for its blocks gives the warning of a random split about rows that share samples. The trainer gives it for every random split.
3. A call without a row to train on stops with a `ValueError`. Its words "so no row is left to train on" are those of the refusal of a gap that leaves no training row.
4. The blur warns about an even kernel and runs. `_distinct_orders` of `analysis/dimensionality.py` does the same for a number of channel splits that the channels do not allow.
5. The results of SMILE, TUBA and NWJ keep the columns with the logarithm of the scored rows. The comment in `diagnose` says that these diagnostics are there "for every estimator". The entry R174 is about the words of the page.
6. The two thresholds are named among the settings without an effect. A grid over one of them is refused. The library does both for every other setting that a call does not read.
7. The two lines of the log say "InfoNCE ceiling", as the two entries of `reference/MESSAGES.md` on an evaluation in blocks do.

*Checks.* The 141 cases pass. The whole suite passes with 4731 passed and 2 skipped. `rules_as_checks.py` gains seven kinds of check. They compare the level 0 of a precision sweep with the estimate, a scheduler given as a class with the one given by its name, the reported loss with the decoders of the best epoch, the messages about the ceiling with the estimator, a split without room with a random split, the rows of the two warnings about shared samples, and the error of a call on 1, 3 or 15 rows with an error that the library raises itself. The script runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. On the commit `2e14548` 146 checks fail, all of them in the new kinds. Of the 1690 calls, 145 return something else after the step. 78 of them are calls on 1, 3 or 15 rows without a row to train on (item 3). Before the step 57 of these stopped with an error of torch, 14 with an error of numpy and 7 with the message of `dimensionality()`. 24 are calls of `coding_precision()` with `peak_fraction` below 1 (item 1). 4 have the class of the scheduler (item 2). 6 have decoders (item 4). 18 have windows under a random split or blocks without room (items 3 and 7). The other 15 are about the ceiling (item 6). The 142 calls of `wider_record_of_calls.py` return the same before and after the step.

### The findings of the step F-83

The step repairs the entries R81, R82, R84 to R88 and R117. It found the entries R172 to R179 and repairs R172, R173 and R177. Each new entry is older than the step. The calls of the entries R172, R177 and of the entry R80 are in the script of the step.

R172. *Four more places read the ceiling of InfoNCE for every estimator.* The entry R87 names the warning about the chosen epoch. The ladder of the rigorous correction counted a value of gamma as saturated by the same ceiling, so a fit with SMILE could be called unreliable for this reason alone. `dimensionality()` warned that its reference fits lie near the ceiling. The note about few held-out rows and two lines of the log named the ceiling. The two thresholds of these warnings gave no message in a call that does not read them. The rule is the one of R87. The entry is repaired in the step F-83 (its item 6).

R173. *Two pages restrict the check of the ceiling to plain MI.* `reference/USING.md:645` says of an unreliable fit "for plain MI, a value of $\gamma$ in the fit lies at the ceiling of its estimator". `reference/THEORY.md:160` says "For plain MI, it must also use no $\gamma$ whose estimates are at their ceiling." The step F-04 of `plan/part2/6_audit_fixes.md` counts the joint term of a quantity of several terms. The code follows F-04. The entry is repaired in the step F-83 (its paragraph **Pages**).

R174. *A result names a ceiling for an estimator that has none.* A result of SMILE reports `test_mi_ceiling` 5.322 bits beside a held-out value of 21.425 bits. `reference/USING.md:96` calls `train_mi_ceiling` and `test_mi_ceiling` "the InfoNCE ceilings of the two groups". It describes the fractions as "how close the training and the held-out values came to their ceilings". For SMILE, TUBA and NWJ the columns give the logarithm of the scored rows. The values can lie above it. The entry belongs to the findings on the pages.

R175. *An even kernel gets two treatments.* The CNN encoders refuse it. `Model(encoder='cnn', kernel_size=4)` stops with "nmi.Model(kernel_size=...) must be an odd number, so that the kernel centres on its sample. It is 4." The blur takes a kernel one larger and warns after the step F-83. The TCN encoder uses an even kernel as it is given, because its kernel reads the samples before its own sample and needs no centre. The decoders of the CNN encoders also take a kernel one larger, without a message (`_conv_stack` of `models/decoders.py`). A call of `nmi.mi` does not reach this line with an even kernel, because the encoder refuses the kernel first. No written sentence says which treatment an even kernel gets. The entry waits for the owner.

R176. *The warning of a random split names no row for windows that overlap by almost nothing.* For rows whose span lies within a hundredth of a step above the step, the warning says that a held-out row shares samples with "up to 0 rows around it". It said so before the step too. The test of an overlap and the count of the rows read two tolerances. The entry belongs to the findings on the messages.

R177. *A share of training rows below one row stopped a call with an error of torch or of numpy.* The entry R84 is about blocks without room. Under the blocked split a call whose `train_fraction` leaves less than one row stopped in the same place. Under the random split it stopped in the training. The rule is the first decision of `CLAUDE.md`. The entry is repaired in the step F-83 (its item 3).

R178. *A rigorous call on windows with more chunks than rows stops with an error of numpy.* `nmi.mi(x, y, window_size=2, rigorous=nmi.Rigorous(n_chunks=[1, 2, 20], min_fit_points=2), estimator=nmi.Estimator('gaussian'))` on 40 samples stops with "index 0 is out of bounds for axis 0 with size 0". `RowPlan.cut` of `data/plan.py` reads the first row of a chunk that has none. KSG and InfoNCE stop in the same way. On 40 rows as given with `n_chunks=[1, 2, 41]` the call stops with the message of the estimator. The rule is the first decision of `CLAUDE.md`. The entry waits for a step of its own.

R179. *The warnings of both splits count one sample more than a window that moves by whole samples reaches.* Windows of one sample start 5 samples apart. Such a window moves by at most 4 samples, so it never reaches the window after it. `nmi.mi(x, y, window_size=1, step_size=5, split=nmi.Split(split_method='random'))` warns after the step "A held-out row therefore shares samples with the row before it when that row is in training." With `split=nmi.Split(split_gap_fraction=0.0)` the blocked split warns that the two rows "can share up to 1". It gave this warning before the step too. The step F-21 of `plan/part2/6_audit_fixes.md` says of the warning "Where they move, it gives one sample more, because a row moves by less than one step." Spike times move by any amount below one step, so the count is right for them. In 7 of the 63 geometries of the script the count is one row too high. The random split follows the blocked split after the step. A change of the count changes a sentence of the plan, so the entry waits for the owner.

### F-84 The generators return the exact value of their data, refuse a channel paired with itself and a value without a meaning, warn about an argument that they do not read and describe every argument

**Why.** The step repairs the entries R99 to R102. They are faults of `nmi.generators`, the functions that make synthetic data with a known answer (`neural_mi/generators/oracle.py`). A generator of a pair returns `x, y, exact`. The third value is the mutual information between the two signals in bits, so an estimate can be checked against it. `LatentGaussian` is a model of several processes that read one latent series. Its methods return the exact information between any of its channels at any time offsets. The step found the entries R191 and R192 and repairs them as well. The six items below keep their numbers through every paragraph of this step.

1. *`generate_xor_pair()` returned a wrong exact value for a small noise (R99).* X consists of two independent bits. Y is their XOR plus noise, so the two signals share at most 1 bit. The call returned 2.1757 bits for `noise=2e-5`, -1.8608 bits for `noise=1e-5` and 17.9099 bits for `noise=1e-6`. The function computed the entropy of Y on 20001 points between the smallest and the largest value of Y. The points are about 5e-5 apart, so the peaks of a narrower density fall between them.
2. *`LatentGaussian.mi_rate()` returned a number for a process paired with itself (R100).* `mi_rate()`, `block_mi()` and `affine_fit()` compare two groups of channels, `a` and `b`. The first process stands for `a` and the second for `b` where a call leaves them out. `mi_rate(a='y')` therefore compared Y with Y. The information between a channel and itself is infinite. The call returned 1.1354 bits. `block_mi(2, a='y')` stopped with "Covariance block is not positive definite". `storage_transfer('y', 'y')` returned a transfer of 0.1055 bits from Y to itself.
3. *Arguments were not checked, not read or not kept apart from the random stream of the caller (R101).* A mutual information is never negative. `generate_correlated_gaussians(10, 2, -1.0)` stopped with "SVD did not converge". `generate_windowed_oscillatory(3, f_carrier_hz=float('nan'))` returned `nan` bits. `generate_categorical_pair(10, stay_probability=2)` ran. `generate_nonlinear_from_latent(5, 2, 3, 1.0, seed=None)` stopped with a TypeError of `int()`, although every other generator draws new data for `seed=None`. A `LatentGaussian` whose innovations have the covariance `Q=np.diag([1.0, 0.0])` returned exact values but could not draw a sample. `generate_spike_pair(coding='count', burst_sd=9, count_range=(100, 101))` ran without a message, although the count coding reads neither argument. `generate_nonlinear_from_latent(seed=7)` changed the next draw of torch on the MPS device of a Mac.
4. *Docstrings lacked an argument or named one that does not exist (R102).* Four generators had `seed` in the signature but not in the docstring. The formula in the docstring of `generate_windowed_oscillatory()` named an `amplitude_std`. No generator has this argument.
5. *`LatentGaussian.mi_rate()` left out a part of its integral (R191).* The rate is an integral over the frequencies of one period. The function evaluates the integrand at `n_omega` frequencies. Its integral ended at the last of them, so the interval from there to the end of the period was missing. The model `LatentGaussian.shared()` gave 1.197601 bits in place of 1.197658 bits. With `phi=0.0` the steps of the latent are independent of one another, so the rate must equal the information of one step. The function returned 0.876820 bits. One step has 0.877034 bits.
6. *Three generators returned a wrong exact value for some values of their arguments (R192).* `generate_spike_pair()` draws a level for each window. With `coding='count'` the level sets the number of spikes. `counts=[3, 3, 6, 6]` gives two levels the same number, so a window does not show which of the two it has. The call returned 1.1524 bits. The windows contain 0.5310 bits. With `coding='timing'` the level sets the position of a burst. `count_range=(0, 2)` allows windows without a spike. For one channel the call returned 1.1524 bits. The windows contain 0.2881 bits. The two windowed generators limited the correlation of a channel, so no channel could have more than 12.7877 bits. `generate_windowed_oscillatory(3, latent_mi=20, snr=float('inf'))` returned this limit in place of 20 bits. `generate_lagged_pair(10, noise=1e-8)` returned 26.2138 bits in place of 26.3828 bits, because the difference of two nearly equal channels is lost in the rounding of their covariance. `noise=0.0` returned 26.2138 bits for two signals that determine each other.

**Rule.** For the items 1, 5 and 6, `reference/USING.md:541` says of the generators "`exact` is the known answer in bits." The docstring of the package says "Every generator here reports the quantity an estimate should be checked against." For item 5, the docstring of `mi_rate()` says that the rate "equals the slope that :meth:`affine_fit` recovers."

For the items 2 and 3, the first decision of `CLAUDE.md` says "The library refuses only what it cannot do. The message of a refusal gives the reason." Principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs, in the names of the finished library." For the arguments that a call does not read, principle 3 says "A setting that the chosen path does not read produces a warning that names it." For `seed=None`, the docstring of `generate_xor_pair()` says "None draws fresh randomness, as for the other generators." For the stream of the caller, the docstring of `_torch_seed` says "Saving and restoring the state keeps that from leaking into the caller's stream." For item 4, rule 8 of the part "How to write for Eslam" of `CLAUDE.md` says "Describe the current behaviour."

**Change.**

1. The exact value is 1 bit minus the entropy that the XOR has once Y is known. The function averages this entropy over the noise in units of its standard deviation, so one grid fits every noise.
2. `mi_rate()`, `block_mi()`, `affine_fit()`, `storage_transfer()` and `exact()` refuse a channel that a call names twice at one offset. The message gives the groups that the call reads. It names the channel and the reason. It also says which process stands for a group that the call left out.
3. The one check of the library (`places.check_value`) reads the arguments of the generators against entries at the top of `oracle.py`. A value without a meaning stops the call. The message names the generator and the argument. A whole float counts as a whole number. An array or a tensor of one number counts as this number. `seed=None` draws new data in every generator. `LatentGaussian` takes a singular covariance `Q` and refuses a matrix that is no covariance. An argument that a call does not read gets the warning about settings without an effect. A generator that builds a network seeds the CPU stream of torch alone and restores it.
4. The docstring of every generator describes every argument. The formula says `σ = 1 / snr`.
5. The integral covers the whole period. The integrand is periodic, so the result is the mean of its values. `n_omega` can be 1.
6. `generate_spike_pair()` adds up the probabilities of levels with the same count and leaves out the windows in which a population is silent. The windowed generators compute the exact value from a term of the latents and a term of the noise, without a limit. `generate_lagged_pair()` computes it from the signal-to-noise ratios of the two signals.

**Tests.** `tests/test_generators.py` has 153 new cases and `tests/test_oracle.py` has 66. Of these 219 cases, 158 fail on the code before the step. The exact values are compared with an integration of 40 digits (item 1), with formulas of 60 digits (item 6), with the information in 20000 drawn windows (item 6) and with the information of one step (item 5). Three older tests compared the rate with the slope at a relative tolerance of 1e-3. The missing interval was smaller than this tolerance. It is 1e-9 after the step.

**Pages.** `reference/USING.md` says what `seed` does. It also says that a call of `LatentGaussian` reads each channel at most once at each offset. `reference/MESSAGES.md` lists the arguments of the generators without an effect. `reference/INTERNALS.md` names the check. `reference/TESTING.md` describes the new content of the two test files.

**Numbers.** The data of a call that ran before the step do not change. The exact value of `generate_xor_pair()` changes by about 3e-8 bits at an ordinary noise. At the default `noise=0.1` it changes from 0.9999987287 to 0.9999987547 bits. `LatentGaussian.shared().mi_rate()` changes from 1.197601 to 1.197658 bits. The values of the items 1 and 6 change as given there. At their other arguments the exact values of the windowed generators and of the lagged pair can change in the last digits.

**Done when.** The exact value of a generator equals an independent computation for every value that it accepts. A value without a meaning stops the call with the name of the argument. An argument that a call does not read is named.

**As executed.** The kept script is `plan/part2/established/audit_before_release_probes/the_values_of_the_generators.py`. It runs 80 calls. Its docstring contains the output before and after the step. An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it and added item 5. It also put one formula in the place of a formula with a separate branch for little noise in the windowed generators and in `generate_lagged_pair()`.

The session ran 918 calls of the generators before and after the step. They pass numbers, arrays, tensors, strings and other values for every argument. 158 calls return another exact value. The generated data are the same in all of them, except for the last digits with a `Q` that is symmetric only up to rounding. 94 calls ran before the step and stop after it. They passed NaN, infinity, a fraction of a count, a value that gives data or an exact value without a meaning, a process paired with itself, channels whose covariance is singular or a value that the points below name. 39 calls stopped before the step and run after it. 205 calls stop with another message. 29 calls differ by a new warning only.

Item 1. An adaptive integration in the script gives the same ten decimals at each of twelve noises from 1e-8 to 1.

Item 5. `LatentGaussian.shared().mi_rate()` and the slope of `affine_fit(20, 40)` agree in twelve decimals.

Item 6. In the script, 100000 drawn windows give 0.5263 bits for `counts=[3, 3, 6, 6]` and 0.2877 bits for `count_range=(0, 2)`.

`exact()` computes log-determinants, so it loses digits when the noise is far below the signal. The module docstring says "exact up to floating point". `LatentGaussian.shared(noise=1e-7).exact([('x', 0)], [('y', 0)])` returns 48.759 bits. A computation with 60 digits gives 48.823 bits. The step leaves these values as they are. It refuses channels whose noise is lost in the rounding when such channels are combinations of one another.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. A bool is no number for `places.check_value`. `noise=True` and `seed=True` therefore stop, as a bool does for a setting of numbers.
2. `stay_probability` takes values from 0 to 1. The generators already refuse an `agreement`, a `rho` and a `phi` outside their ranges.
3. The name of a process is a string. A whole number names a channel in every method. For a model with the names 0 and 1, `exact([(0, 0)], [(1, 0)])` returned 0 bits, because it read two channels of the first process. The same model with the names `x` and `y` has 0.5703 bits.
4. `sample(burn=...)` takes no negative number. `sample(6, burn=-1)` returned six rows that read one and the same latent state.
5. `pmf_mi_bits()` refuses entries that do not sum to 1. NumPy refuses such probabilities when `generate_spike_pair()` draws its levels.
6. An argument of a generator counts as set when its value is not its default. The function cannot see whether the call wrote the default.
7. With `coding='timing'`, the bursts of two levels overlap when `burst_sd` is large. For `burst_sd=0.2` and one channel the call returns 1.1524 bits. The level that is nearest to the mean position of the spikes gives 0.5727 bits. The docstring says that the returned value is then an upper bound. The docstring of the package says the same of `generate_nonlinear_from_latent()`.

*Checks.* The 219 cases pass. The whole suite passes with 5111 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-84

The step repairs the entries R99 to R102. It found the two entries below and repairs them.

R191. *`LatentGaussian.mi_rate()` leaves out the last interval of its integral.* The function evaluated the integrand at `n_omega` frequencies from the start of the period on. The trapezoid rule ended at the last of these frequencies. `LatentGaussian.shared().mi_rate()` returned 1.197601 bits. The slope that `affine_fit()` recovers is 1.197658 bits. The three tests of the rate had a relative tolerance of 1e-3. Item 5 of the step repairs it.

R192. *Three generators return a wrong exact value for some values of their arguments.* They are `generate_spike_pair()` where a window does not show its level, the two windowed generators where a channel has more than 12.7877 bits and `generate_lagged_pair()` with a noise far below the signal. Item 6 of the step repairs them.

### F-85 A call reads the same numbers in every form, refuses complex numbers and values that are no numbers, and gives a direct call of an estimator one value on every scale

**Why.** The step repairs the entries R22, R127, R128, R168 and R170. They are about the numbers that a call takes: the samples of a signal, its time stamps, its spike times, its labels, the indices of a split and the rows of a direct call. A direct call is a call of `ksg_mi()`, `ksg_cmi()`, `gaussian_mi()` or `gaussian_cmi()` on two or three arrays. The same numbers can come in several forms, such as an array of objects, a tensor or a view of another array. The step found the entries R194 and R195 and repairs them as well. The six items below keep their numbers through every paragraph of this step.

1. *The same numbers stopped a call in one form and ran in another (R127 and R128).* `nmi.transfer_entropy()` stopped with an error of torch on an array of objects, on a big-endian array, on an array of long doubles and on a view with a negative stride. `nmi.mi()` ran on each of them. A view of 32 bits with a negative stride stopped both. A tensor of `torch.bfloat16` stopped both with "iteration over a 0-d tensor". A tensor that requires grad ran as the samples of a signal. It stopped as time stamps, as spike times, inside a list and in the direct calls with "Can't call numpy() on Tensor that requires grad". A list of tensors stopped as labels with "len() of a 0-d tensor". An array of objects was refused as `nmi.Split(train_indices=...)`, although its values are the indices.
2. *A call read the real part of complex numbers (R22).* `nmi.mi(x + 0j, y)` returned 1.147835 bits, the value of `x`. Its only message was the warning of numpy "Casting complex values to real discards the imaginary part". `nmi.transfer_entropy()` returned 0.018940 bits without a message. The two channels of a real and an imaginary part have another value than the real part. In the script they give 1.149190 bits.
3. *A direct call gave a wrong value for numbers whose square is beyond the range of 64 bits (R168).* Two signals have 400 rows of two columns. With one value of 1e200 in the second signal, `gaussian_mi()` returned nan after two warnings of numpy and `ksg_mi()` returned 0.276099 nats. With 1e39 in its place the two calls return 0.273956 and 0.258719 nats. `gaussian_mi(a, b * 2**1000)` returned nan, although `gaussian_mi(a, b)` returns 0.279096 nats.
4. *A signal of floats of 16 bits gave a warning of numpy (R170).* `nmi.mi(x, y)` on such a signal warned "overflow encountered in cast". The check of the values compared them with the largest float of 32 bits. That number is infinite in 16 bits.
5. *A tensor on a GPU, the indices of a split in another form and a direct call without rows stopped with an error of Python, of numpy or of torch (R194).* A tensor on a GPU ran as the samples of a signal. It stopped as time stamps, as spike times, as labels, as indices, inside a list and in the direct calls with "Use Tensor.cpu() to copy the tensor to host memory first". `nmi.Split(train_indices=range(250), ...)` stopped with "'range' object has no attribute 'copy'". A tuple, a tensor and an array of one column stopped in a similar way. `gaussian_mi(3.0, y)` stopped with "len() of unsized object".
6. *A signal of floats of 16 bits lost digits under a transform of its channels (R195).* A transform computes in 64 bits. Its result became floats of 16 bits again before the rows were built. `nmi.mi()` with `Preprocessing(channel_transform='std')` returned 1.147810 bits for `x` in 16 bits and 1.147864 bits for the same numbers in 64 bits. `nmi.transfer_entropy()` returned 0.018943 bits for both.

**Rule.** For the items 1, 5 and 6, rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." For item 2, principle 2 of `plan/part2/README.md` says "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." One value of a signal is one real number, so the library has no answer for a signal of complex numbers. Principle 4 says "Anything that may change how a result should be read is a Python warning". The call of item 2 gave no such warning of its own. For item 3, the module docstring of `estimators/gaussian.py` says "The value is invariant to the scale of each channel". `reference/THEORY.md:94` says of KSG "Each column is scaled to unit variance". For item 4, the warning of numpy changes nothing about how the result should be read, so principle 4 has no place for it. For the messages of the items 1, 2 and 5, principle 5 says of a message "It says what the call received and what the library needs, in the names of the finished library."

**Change.**

1. `plain_numbers()` of `neural_mi/data/arrays.py` gives the numbers of a caller in a form that numpy reads. It leaves the gradient of a tensor aside, turns `bfloat16` into floats of 32 bits and reads the tensors inside a list. `float_tensor()` copies an array that torch does not take as it is. `as_array()` reads the time stamps, the labels, the indices and the rows of a direct call.
2. `refuse_values_that_are_no_numbers()` stops a call on complex numbers in each place but as labels. The message gives `np.column_stack([np.real(data), np.imag(data)])`. The same function refuses text, dates and objects that are no numbers in the places that had no check for them. Each distinct label is one category, so complex labels run as before the step.
3. A direct call divides a column by a power of two when the variance of the column is infinite. Every other column stays as it is.
4. The check of the values compares only a type longer than 32 bits with the largest float of 32 bits.
5. The functions of item 1 copy a tensor of a GPU to the main memory where numpy reads it. The samples of a signal stay on their device. `check_custom_indices()` returns the indices as two arrays of whole numbers. It refuses a bare number and lists of different lengths. A direct call refuses an argument without rows.
6. A transform returns its floats of 64 bits for a signal of 16 bits, as it does for whole numbers.

**Tests.** `tests/test_forms_of_the_numbers.py` has 183 cases. 160 of them fail on the code before the step. They pass every form to every place that takes numbers and compare the result with the one of the plain array. The values of item 3 are compared with an exact computation in fractions. The cases on a GPU run where torch finds one.

**Pages.** `reference/USING.md` says which forms a call reads, that a signal of complex numbers is refused and how its two parts become two channels. Its parts on KSG and on the Gaussian estimator say up to which value the direct calls read. `reference/TESTING.md` has a row for the new test file.

**Numbers.** Two kinds of call return another value. A call on a signal of 16-bit floats under a transform of its channels or of its times changes by at most 0.0004 bits of 8.6861 bits in the calls of the review. A direct call changes where a column has an infinite variance in 64 bits. A call with a tensor of `bfloat16`, of bools or of whole numbers returns the value of its own numbers.

**Done when.** Every form of the same numbers gives one result in each place that takes numbers. A call on values that it cannot read stops with the argument and the reason.

**As executed.** The kept script is `plan/part2/established/audit_before_release_probes/the_forms_of_the_numbers.py`. It runs 98 calls. 36 of them stop before the step and 20 after it. Its docstring contains the output before and after the step. An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it and added the items 5 and 6. It also restored complex labels, because the first form refused them.

The session passed each of the forms to each of the places in 1943 calls before and after the step. No call that returns a value before and after the step changed its value. 94 calls stopped before the step and run after it. 49 calls ran before the step and stop after it. All 49 have complex numbers.

Item 3. For a second signal with one value of 1e200, the exact computation in fractions gives 0.27395571324230383 nats. `gaussian_mi()` returns 0.27395571324230367 nats after the step.

Item 6. On 600 samples with `window_size=3` and the Gaussian estimator, the value of a signal of 16 bits differed from the value of the same numbers in 64 bits by -2.9e-4 bits under `'zca'` and by 3.6e-4 bits under `'pca'`, both of 8.6861 bits. It differed by -1.2e-5 bits under `'copula'` and by -4.2e-5 bits under `time_transform='ar'`. After the step every difference is 0.

Reading a list of many arrays costs more, because every part of the list is looked at. `nmi.mi()` on a list of 300,000 arrays took 0.66 s before the step and 1.25 s after it in the first form of the step. A call on an array takes the same time.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. Text, dates and objects that are no numbers get the message that a call already has for them, "must contain numeric data and holds type ...".
2. Complex time stamps get the refusal of time stamps, "must be an array of one time for each sample". The refusal adds "as a real number".
3. An array of text that spells spike times is refused. `validation.holds_numbers` says of a signal "Text is no number, also where it spells one". A list of such text ran as spike times before the step and runs after it.
4. The indices of a split can have any shape. The function that checks them always read them as one row of numbers.
5. A bare number is no list of indices, so `nmi.Split(train_indices=5)` is refused. Before the step it stopped with an error of Python.
6. The samples of a signal on a GPU stay there, because `Training(dataset_device='auto')` reads them without a copy.

*Checks.* The 183 cases pass. The whole suite passes with 5294 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-85

The step repairs the entries R22, R127, R128, R168 and R170. It found the entries R194 to R196 and repairs R194 and R195. The agent of the step F-84 found the entry R193.

R193. *A spec of offsets in a wrong form stops a call with an error of Python.* The `spec` of `nmi.custom_quantity(data, spec)` gives each group as a list of pairs of a signal and an offset, as in `{'A': [('x', 0)], 'B': [('y', 0)]}`. With `'A': ['x']` the call stops with "not enough values to unpack (expected 2, got 1)". With `'A': [('x', 0, 1)]` it stops with "too many values to unpack". With `'A': [3]` it stops with "cannot unpack non-iterable int object". Principle 5 says of a message "It says what the call received and what the library needs, in the names of the finished library." The entry waits for the step on the findings of the data.

R194. *A tensor on a GPU, the indices of a split in another form and a direct call without rows stop with an error of Python, of numpy or of torch.* A tensor on a GPU ran as the samples of a signal and stopped as time stamps, as spike times, as labels, as the indices of a split, inside a list and in the direct calls of the estimators. A range, a tuple, a tensor and a column stopped as `nmi.Split(train_indices=...)`. Item 5 of the step repairs it.

R195. *A signal of floats of 16 bits loses digits under a transform.* The result of the transform became floats of 16 bits again. `nmi.mi()` with `Preprocessing(channel_transform='std')` returned 1.147810 bits in place of 1.147864 bits. Item 6 of the step repairs it.

R196. *A direct call on values whose squares are below the range of 64 bits returns a wrong value without a warning.* The square of a value below about 1.5e-162 is 0 in 64 bits. `gaussian_mi(a, b * 2**-540)` returns 0.000000 nats and `ksg_mi(a, b * 2**-540)` returns 0.007083 nats. The values of `a` and `b` are 0.279096 and 0.235699 nats. The step leaves these calls as they are, because no recording has values of this size. A scale for such a column would also not settle KSG where a second column is much larger. `ksg_mi(a, b * [2**-30, 1])` returns -0.018783 nats, because the judgement of a constant column compares each column with the largest one of its signal. That judgement is the subject of R150.

### F-86 A call warns about more components than channels, leaves a failed restart out of every comparison, leaves no semaphore and no open file behind and refuses more chunks than rows with the reason

**Why.** The step repairs the entries R104, R106, R107, R109, R110 and R178. They are separate faults of the preprocessing, of `dimensionality()`, of the engine, of the calls with workers and of the rigorous calls. A call with `n_workers` above 1 runs its trainings in a pool of worker processes. A rigorous call cuts its rows into γ chunks for each value γ of `Rigorous(n_chunks=...)` and estimates the MI on each chunk. The step found the entries R184 and R185 and repairs R184 as well. The seven items below keep their numbers through every paragraph of this step.

1. *A count of components above the channels ran without a message (R104).* `nmi.transforms.PCA(n_components=10)` on a signal of three channels keeps three components. The call said nothing about it.
2. *A restart that failed could suppress a warning and the embeddings of the best restart (R106).* `dimensionality()` trains several restarts at each value of `embedding_dim`. A network that failed to train has the value NaN. The call compares the largest and the smallest value of the restarts. In Python both depend on the place of a NaN in the list. With the values NaN, 0.5 and 1.0 the call gave no warning about restarts that differ. With 0.5, NaN and 1.0 it warned. The choice of the best restart for `details[config_id]['embeddings_at_reported_dim']` had the same fault. With the NaN first it chose the network that failed, so the entry was `None`.
3. *Two lines of the engine that no call reached (R107).* `resolve_call` added the third signal to the mapping of the signals a second time. The mapping had it already in every call that has a third signal.
4. *A call with workers left the file of its script open (R109).* A call with workers reads the script of the caller to find the `__main__` guard. It read the file with `open(path).read()` and did not close it. Python shows a ResourceWarning for this when a filter turns the warning on.
5. *A script with workers ended with a line about leaked semaphores (R110).* Each training makes a progress bar even when the bar is not shown. The first bar of a process makes a lock. The default lock of `tqdm` contains a semaphore of the system. A pool stops its workers when its list ends, so no worker released its semaphore. Python then printed "resource_tracker: There appear to be 4 leaked semaphore objects to clean up at shutdown".
6. *A rigorous call on windows with more chunks than rows stopped with an error of numpy (R178).* `nmi.mi(x, y, window_size=2, rigorous=nmi.Rigorous(n_chunks=[1, 2, 20], min_fit_points=2), estimator=nmi.Estimator('gaussian'))` on 40 samples has 19 rows. It stopped with "index 0 is out of bounds for axis 0 with size 0". A call on 40 rows as given with `n_chunks=[1, 2, 41]` stopped with the message of the estimator about a chunk of one row.
7. *The refusal of the Gaussian estimator gave the rows of a chunk as those of the call (R184).* On 19 windows of two signals with two channels each, `n_chunks=[1, 2, 19]` gives chunks of one row. The refusal said "The call gives 1 rows of 8 dimensions". The call gives 19 rows.

**Rule.** For item 1, rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." The library warns where it caps `Training(batch_size=...)`, `Evaluation(train_eval_rows=...)` and `Evaluation(test_eval_rows=...)` at the rows that it has. For item 2, the docstring of `_best` says "A restart that failed to train has no value (NaN)". `reference/USING.md:127` says that the result keeps "the embeddings of the best restart at the dimension that the split reports". For item 3, the owner's decision on the step F-23 says "The library has no dead code and no residue." For item 4, the same rule 6 applies. `neural_mi/results.py` opens each of its files in a `with` block. For item 5, no written sentence covers the line about semaphores. The item changes no number and stands in the list of points below. For item 6, the first decision of `CLAUDE.md` says "The library refuses only what it cannot do. The message of a refusal gives the reason." `reference/USING.md:1026` says that `nmi.InsufficientDataError` is "for too little data for the request". For item 7, principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs".

**Change.** For item 1, `apply_preprocessing` of `transforms.py` warns when the count of a `PCA` exceeds the channels of a signal. For item 2, `_has_a_value` of `analysis/dimensionality.py` tests whether a network has a value. The best value at each `embedding_dim`, the spread of the restarts and the choice of the embeddings read it. For item 3, the two lines are gone. For item 4, the check of the guard reads the script in a `with` block. For item 5, each worker starts with a lock between its threads as the lock of its progress bars (`_init_worker` of `parallel.py`). For item 6, `_Chunker.chunks` of `analysis/ladder.py` refuses a γ above the number of rows before it cuts them. For item 7, the refusal says "It got 1 row of 8 dimensions". The refusal of KSG has a singular for one row.

**Tests.** Five files gain 41 cases. 23 of them fail on the code before the step. `tests/test_dimensionality.py` puts a failed restart at each place among the three (18 cases, 4 fail before). `tests/test_preprocessing.py` reads the warning about PCA and pins that a count up to the channels gives none (7 cases, 4 fail before). `tests/test_rigorous_diagnostics.py` calls three estimators with more chunks than rows and with as many chunks as rows (12 cases, 11 fail before). `tests/test_parallel.py` runs scripts with workers that end, that stop with an error and that are interrupted (3 cases, 3 fail before). `tests/test_main_guard.py` turns on the warning of Python about open files (1 case, 1 fails before). No existing test changes.

**Pages.** `reference/MESSAGES.md` gains the entry of the warning about PCA. Its entry on restarts that differ says that a failed restart takes no part in the comparison. `reference/PARAMETERS.md` says what a count above the channels does and that a value of `n_chunks` above the number of rows stops the call. `reference/INTERNALS.md` names the lock of the workers and its reason. The rows of the five test files in `reference/TESTING.md` name the new cases.

**Numbers.** No estimate changes. `details[config_id]['embeddings_at_reported_dim']` of a call with a failed restart can contain the embeddings of the best restart where it was `None`. A call with more chunks than rows stops with `nmi.InsufficientDataError`. It stopped with an `IndexError` on windows and with a `ValueError` on rows as given.

**Done when.** The 41 cases pass. The script of the step prints the lines of its docstring. The two records of calls differ only in the text of item 7.

**As executed.** `established/audit_before_release_probes/the_workers_the_restarts_and_the_chunks.py` runs the calls of the items 1 to 6 in six parts. Its docstring contains its output on the commit `2d17edb` (50 lines) and after the step (58 lines). An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it, changed the items 1, 5 and 6 and added item 7.

Item 1. The call with `n_components=10` on two signals of three channels says after the step "PCA(n_components=10) exceeds the 3 channels of `x`, so PCA keeps every component. A signal has as many components as channels." It says the same of `y`. It returns 1.423196 bits before and after the step, the number of `n_components=None`. A call of `transfer_entropy()` names the signals `source` and `target`. A list of two lags prepares the signals twice, so the call shows each warning once and counts it.

Item 2. The script replaces the fit of the networks by one that trains nothing and gives three restarts chosen values. In three of its six orders the entry `embeddings_at_reported_dim` was `None`. It contains the embeddings of the best restart in all six after the step.

Item 3. A trace of 27 calls on the code before the step covers every function that takes a third signal. The calls read the condition of the two lines 27 times. It was true in none of them.

Item 5. The step first ended each pool with `close()` and `join()`, as the entry R110 had measured. The end of a pool of four workers then took 1.0 to 1.3 s more. A call that stops with an error or that is interrupted still left the line. The lock removes the line in these two cases as well. A call of four small trainings took 3.7 to 4.9 s before the step, 4.7 to 5.6 s with `close()` and `join()` and 4.0 to 4.5 s with the lock.

Item 6. The call on 19 rows says after the step "Rigorous(n_chunks=...) contains 20, but only 19 rows reach the estimator. Each chunk needs at least one row. Use smaller values of n_chunks or more data." The call stops before it trains a network. The Gaussian estimator, KSG and InfoNCE give this text on windows and on rows as given.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. The message about PCA is a Python warning. The three messages about a capped setting under "Rule" are Python warnings.
2. The message names a signal in the words of the call. The checks of the data do this through `messages.signal_name`.
3. Windows and rows as given have one refusal for more chunks than rows. Principle 1 says "Each concept is defined in one place, and every other place reads it from there."
4. A script with workers ends without a line about semaphores. A script with one worker ends without one.

*Checks.* The 41 cases pass. The whole suite passes with 4824 passed and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. 14 of these calls return another text after the step than on the commit `2d17edb`. Each of them is the refusal of the Gaussian estimator with the text of item 7. The records of the 142 calls of `wider_record_of_calls.py` are the same.

### The findings of the step F-86

The step repairs the entries R104, R106, R107, R109, R110 and R178. It found the entries R184 and R185 and repairs R184. Both are older than the step.

R184. *The refusal of the Gaussian estimator gives the rows of a chunk as those of the call.* `nmi.mi(x, y, window_size=2, rigorous=nmi.Rigorous(n_chunks=[1, 2, 19], min_fit_points=2), estimator=nmi.Estimator('gaussian'))` on 40 samples of two signals with two channels each stops with "The call gives 1 rows of 8 dimensions". The call gives 19 rows. The chunk has one. The rule is principle 5. The entry is repaired in the step F-86 (its item 7).

R185. *With workers, the bars of the trainings are drawn over the bar of the list.* `nmi.mi(x, y, n_repeats=3)` shows the bar "MI" of its list and a bar "Training" for each network. With one worker the bar of a training has a line of its own below the bar of the list. With `n_workers=2` each worker writes its bar to the line of the bar of the list. `reference/INTERNALS.md` says of a list inside a task that it "shows no progress bar of its own". No sentence covers the bar of a training inside a worker. The entry belongs to the findings on the messages.

### F-87 The figures, the summary and `best` of a result give the reason of a refusal, write a missing value as the grid does and leave no empty figure open

**Why.** The step repairs the entries R118, R133, R134, R135, R136 and R138. Each of them is about what a result shows: the figures of `result.plot()`, `Results.compare()` and `result.animate()`, the lines of `result.summary()` and the rows of `result.best`. A `sweep_grid` runs one configuration for each combination of its values. A key of the grid is a swept key of the result. `result.plot()` draws the MI of several configurations over the swept keys as a line, a heatmap or bars. `kind=` chooses the figure. The step found the entries R180 to R183 and repairs R180, R181 and R182 as well. The nine items below keep their numbers through every paragraph of this step.

1. *The heatmap of a grid that writes a value twice stopped with an error of pandas (R134).* `nmi.mi(x, y, sweep_grid={'hidden_dim': [4, 8, 4], 'embedding_dim': [2, 4]})` returns 6 rows. `result.plot()` draws a heatmap for two keys. It stopped with "Index contains duplicate entries, cannot reshape".
2. *`plot(kind='line')` drew one line through the rows of two or three swept keys (R136).* For `sweep_grid={'hidden_dim': [4, 8], 'embedding_dim': [2, 4]}` its four points stood at x = 4, 4, 8 and 8 under the title "MI vs. Hidden Dim". The line always used the first key. For `sweep_grid={'embedding_dim': [2], 'hidden_dim': [4, 8]}` both points stood at x = 2.
3. *`compare()` drew curves over two different keys on one axis (R181).* The curve of a grid over `hidden_dim` had its points at 4 and 8. The curve of a grid over `embedding_dim` had its points at 2 and 4. Both stood on one axis with the name "Embedding Dim". The call also refused a result over `{'hidden_dim': [4, 8], 'embedding_dim': [2]}`, although such a result has one curve.
4. *Three refusals were not in the one form of a wrong value (R135).* `plot(kind='pie')` said "Unknown kind='pie'. Expected 'line', 'heatmap' or 'bar'." `plot_embeddings(z, method='pac')` said "method='pac' is not recognised. Choose from 'auto', 'none', 'pca', 'tsne', 'umap'." `result.animate(reduction='pac')` said "reduction='pac' is not recognised. Choose 'pca', 'umap' or 'none'."
5. *The refusal of `best` gave reasons that did not apply (R138).* `best` needs a held-out MI. It gave every result without one the two sentences "An estimator without a network holds out no rows. The gamma ladder reports a fit." A result of `coding_precision()` has a network and no ladder. A conditional MI with KSG got another wrong reason, "A difference quantity has a held-out MI for each of its terms and none of its own." KSG holds out no rows.
6. *A missing value of a swept key read "nan" (R133).* The grid writes `None` in `sweep_grid={'norm_layer': [None, 'layer']}`. pandas 3 stores it as NaN in the table of the result. The three figures and `summary()` wrote "nan" under pandas 3.0.5.
7. *The summary of `coding_precision()` said nothing about a precision that the call did not find (R182).* The coding precision is the smallest level of corruption at which the MI falls below the threshold. It is `None` when the MI never does so. The summary then printed the MI on the clean data and the MI at the threshold. It printed no line for the precision.
8. *A call that stopped left an empty figure open (R180).* `plot()` and `compare()` made their figure before their checks. `result.plot(config_id=9, show=False)` on a result with the configurations 0 and 1 stopped with "config_id=9 is not in this result. It holds [0, 1]." One figure without a curve stayed open.
9. *The page on `neural_mi.visualize` did not fit its functions (R118).* The page says of these functions "Each takes `ax=` and `show=` and returns the axes". `animate_training()` takes no `ax` and returns an animation. `set_publication_style()` takes no argument. The table below the sentence did not name `plot_sweep_heatmap()` and `plot_sweep_bar()`.

**Rule.** The lines of the pages are those of the commit `dab26d3`. For the items 1, 2 and 5, principle 2 of `plan/part2/README.md` says "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." For the items 2 and 8, rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." `plot(kind='heatmap')` and `compare()` stop at a result whose number of swept keys they cannot draw. `result.animate()` makes no figure before its refusals. `tests/test_animate.py` tests this. For a key with one value, the first decision of `CLAUDE.md` says "The library refuses only what it cannot do." For item 3, the changelog says of the refusal of `compare()` "overlaying is only well-defined for a shared 1-D x-axis". For item 4, the step F-14 of `plan/part2/6_audit_fixes.md` says "A wrong value has one form (item 3)." For item 6, `reference/USING.md:999` says that values that are no numbers "stand at equal distances under their text". The text of the value that the grid writes is `None`. For item 7, `reference/USING.md:119` says of the summary "For `coding_precision()` it prints the MI on the clean data, the precision and the MI at the threshold." For item 9, the signatures of the functions decide.

**Change.** For item 1, `plot_sweep_heatmap()` tests whether two rows have the same pair of values. It then stops and names the pair and the number of its rows. For the items 2 and 3, `Results._keys_of_a_curve` gives the swept keys that a curve has to show. They are the keys with several values, or the first key when each key has one value. `plot(kind='line')` and `compare()` draw a result with exactly one such key. `compare()` also stops when the results have different keys. It runs every check before it draws the first curve. For item 4, the three refusals come from `places.check_value`. For item 5, `Results._no_held_out_mi` reads the estimator, the correction and the analysis of the result and gives the reasons that apply. For item 6, `value_text` of `visualize/plot.py` writes the text of a value for the three figures and for the summary. For item 7, `_summary_precision` writes "(none)" for a value that the result does not have. For item 8, `closed_on_error` of `visualize/plot.py` closes the figures that a call made when the call stops. A figure of the caller stays open. `Results.plot` draws in a method of its own (`Results._draw`) for this.

**Tests.** The step adds `tests/test_refusals_of_a_result.py` with 34 tests and 51 cases. 29 cases fail on the code before the step. The other 22 cases are calls that the step leaves as they are: the bars of a value written twice, a heatmap with one row for each pair, a line over one key, the figure of a configuration of `coding_precision()`, the reductions that exist, the two refusals of `best` whose reasons were right, a missing value that the table stores as `None`, the figure of a caller, and the arguments of the functions of `neural_mi.visualize`. Four older files follow the new texts. 12 of their cases fail on the code before the step: six on the text of a missing value in `tests/test_visualize.py`, four on the refusal of a reduction in `tests/test_animate.py`, one on the refusal of a method in `tests/test_embedding_extraction.py` and one on the summary in `tests/test_results.py`. The case of the summary said before that a missing precision gives no line.

**Pages.** `reference/USING.md` says what a line and a heatmap need and how a missing value reads. It says that `compare()` overlays curves over the same swept key and that a missing precision reads `(none)` in the summary. It gives the arguments and the return value of each function of `neural_mi.visualize`. Its table of these functions gains `plot_sweep_heatmap()` and `plot_sweep_bar()`. `reference/TESTING.md` gains the row of the new file.

**Numbers.** No estimate and no other value of a result changes. Two kinds of call that returned a figure stop after the step. They are `plot(kind='line')` of a result with several keys that vary and `compare()` of results over different keys. One kind of call that stopped draws a figure after the step. It is `compare()` of results whose other keys have one value. `plot(kind=3)`, `plot_embeddings(z, method=None)` and `animate(reduction=None)` stop with a `TypeError` in place of a `ValueError`.

**Done when.** The 51 cases pass. The script of the step prints the lines of its docstring. The two records of calls are the same before and after the step.

**As executed.** `established/audit_before_release_probes/the_figures_and_the_summary.py` runs 84 calls in six parts. Its docstring contains its output on the commit `dab26d3` and after the step, 90 lines each. 33 calls stop before the step and 36 after it. 44 calls print something else after the step. In 9 of them only the number of open figures changes. An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it and changed the items 2, 3, 7 and 8.

Item 1. The heatmap says after the step "A heatmap has one cell for each pair of values of hidden_dim and embedding_dim, but 2 rows have hidden_dim=4 and embedding_dim=2. plot(kind='bar') and plot_sweep_bar() draw every row." `result.plot(kind='bar')` draws the 6 bars before and after the step.

Item 2. `plot(kind='line')` over two keys that vary says "kind='line' needs exactly 1 swept key with several values, found 2: ['hidden_dim', 'embedding_dim']. Use kind='heatmap' or kind='bar'." Over three keys it advises `kind='bar'` alone. Over `{'embedding_dim': [2], 'hidden_dim': [4, 8]}` it draws the two points at x = 4 and 8 under "MI vs. Hidden Dim". Over `{'hidden_dim': [4, 8], 'embedding_dim': [2]}` it draws the same line before and after the step. The first form of the step refused both. `plot_sweep_curve()` draws the column that its caller names, so a direct call on a table of two keys still draws one line through every row.

Item 3. `compare()` of a grid over `hidden_dim` and a grid over `embedding_dim` says "compare() overlays curves over the same swept key. The key of result 'Result 0' (index 0) is hidden_dim. The key of result 'Result 1' (index 1) is embedding_dim. Call result.plot() on each result." Two results over `{'hidden_dim': [4, 8], 'embedding_dim': [2]}` give two curves with the points 4 and 8. They were refused before the step.

Item 4. The three refusals say "plot(kind=...) must be one of 'line', 'heatmap' or 'bar'. It is 'pie'.", "plot_embeddings(method=...) must be one of 'auto', 'none', 'pca', 'tsne' or 'umap'. It is 'pac'." and "animate(reduction=...) must be one of 'pca', 'umap' or 'none'. It is 'pac'." For `kind='Line'` the message also says "Did you mean 'line'?"

Item 5. A result of `coding_precision()` says "This result has none. coding_precision() measures how the MI of a trained network falls as its inputs are corrupted. It records no held-out MI." A call with KSG gets the sentence about the estimator and a rigorous call with a network the sentence about the ladder. A rigorous call with KSG gets both. A call whose only training fails gets "No network of this result gave a held-out MI." The difference quantities get their own reason only when their terms have a held-out MI.

Item 6. The three figures and the summary write `None` for `norm_layer` under pandas 3.0.5. They write the same for a column of objects with `None` and for one with NaN. A missing value in a column of numbers read "nan" and reads `None` as well.

Item 7. The summary of `nmi.coding_precision(x, y, corruption_levels=[0.5, 8.0])` after two epochs of training prints "Coding precision τ: (none)" between its two other lines. After 30 epochs the MI falls below the threshold at the level 8. The three lines are then the same before and after the step.

Item 8. 15 of the 84 calls left an empty figure open before the step. None does after it. `nmi.mi(x, pairwise=True)` draws a matrix that makes its own axes. A keyword that matplotlib does not take left this figure open as well.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. `compare()` refuses curves over different keys. It refuses results that draw different figures with "compare() overlays results that draw the same figure."
2. A missing precision reads "(none)". `summary()` writes "(none)" for an estimate that a result does not have.
3. The refusals name `plot(kind=...)`, `plot_embeddings(method=...)` and `animate(reduction=...)`. The refusals of `animate(n_components=...)` and `plot_embeddings(dim=...)` have this form.
4. A value of another type stops with a `TypeError`. `places.check_value` does this for every setting with a list of choices.

*Checks.* The 51 cases pass. The whole suite passes with 4782 passed and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. The records of these 1690 calls and of the 142 calls of `wider_record_of_calls.py` are the same on the commit `dab26d3` and after the step. The step adds no kind of check to it, because its calls compare numbers and messages of estimates. The new tests cover the figures.

### The findings of the step F-87

The step repairs the entries R118, R133, R134, R135, R136 and R138. It found the entries R180 to R183 and repairs R180, R181 and R182. Each new entry is older than the step. The calls of R180 to R182 are in the script of the step.

R180. *A call of `plot()` or `compare()` that stops leaves an empty figure open.* Both make their figure before their checks. `result.plot(config_id=9, show=False)` on a result with two configurations stops with a reason. `plt.get_fignums()` returns `[1]` after it. `result.animate()` makes no figure before its refusals. The rule is rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md`. The entry is repaired in the step F-87 (its item 8).

R181. *`compare()` draws curves over two different keys on one axis.* The axis has the name of the key of the last result. The points of the other results stand under a wrong name. The rule is the sentence of the changelog on a shared axis. The entry is repaired in the step F-87 (its item 3).

R182. *The summary of `coding_precision()` prints no line for a precision that the call did not find.* `result.get('coding_precision')` is `None` in this case. The rule is `reference/USING.md:119`. The entry is repaired in the step F-87 (its item 7).

R183. *A table of a result has NaN where the grid wrote `None`.* `nmi.mi(x, y, sweep_grid={'norm_layer': [None, 'layer']})` returns a `dataframe` whose column `norm_layer` is NaN and "layer" under pandas 3.0.5. A user who passes the value of the first row to `nmi.Model(norm_layer=...)` gets "nmi.Model(norm_layer=...) must be one of None, 'auto', 'none', 'batch' or 'layer'. It is nan." The entry R133 measured that a column with `None` keeps it under pandas 2.3.3 and 1.5.3. The step F-87 changes the texts of the figures and of the summary and leaves the tables as they are. No written sentence says how a table writes a missing value. The entry waits for a step of its own.

### F-88 A message counts the rows, windows, samples and spikes that the call has, names them in the unit of the call and gives the reason that applies

**Why.** The step repairs the entries R156, R158 to R161 and R176. They are about the numbers in the messages of a call. The log, the warnings and the refusals of a call count its rows, its windows, its samples or its spikes. Several of these messages gave a wrong number, a wrong unit or a reason that did not apply. The review of the step found the entries R197 to R202. The step repairs them as well. R103 is about the length of a block in a block shuffle. The step F-79 had already repaired it, so this step only adds its tests. The eight items below keep their numbers through every paragraph of this step.

1. *The line about a circular shift called rows and windows samples (R156 and R197).* A permutation test moves X by one offset in each trial. For `nmi.transfer_entropy()` on two recordings of 600 samples with `history_window=3`, the log said "Permutation(min_shift_fraction=0.1) shifts the 597 samples of `source` by 60 to 537 samples." The trial moves the 597 rows of the source. For `nmi.mi(x, y, window_size=5)` on 600 samples whose windows stay in place, the log said "shifts the 120 samples of `x` by 12 to 108 samples." The trial moves the 120 windows of X.
2. *The lines about samples and spikes that no window reads gave a reason or a number that did not apply (R158, R198 and R199).* Two spike trains cover the time from 0 to 100. Each has its last spike at the time 100. The log said "The signals cover different stretches of time." and counted these two spikes as spikes outside the common stretch, although both trains cover the same stretch. A window leaves out a spike at its end, so no window reads the two spikes. Under a lag the number was wrong too. Two recordings end at the times 100 and 90 and have ten samples for each unit of time. With `lag=-10` the windows of X read all of its samples. The log said that they leave out "100 of the 1000 samples of `x`". The warning about two arrays without a clock had the same fault under a lag (R199). The line about `nmi.Spikes(duration=90)` said of the spikes that it counts "these come after that time". It counted a spike at the time 90 as well (R198).
3. *The line of a lag left out a signal (R159).* `nmi.conditional_mi(x, given=w, pairwise=True, window_size=5, lag=5)` logged "At lag=5 the window of `x` at the time t pairs with the window of `given` at the time t + 5." The lag moves the second channel of each pair as well.
4. *The message about dropped windows gave one window too many for the setting that it names (R160).* `nmi.mi(x, pairwise=True, window_size=5, step_size=1)` on a recording with a pause named the setting that fills the pause. The message said that this setting "keeps 996 of the 996 windows". The call with the setting keeps 995.
5. *The warning about filled values counted windows that the call does not keep (R161 and R200).* `nmi.transfer_entropy(x, pairwise=True, history_window=3)` on the same recording with `interpolation_method='linear'` warned about "400 of the 1000 kept windows of the signal `x`". The call cuts no window. It keeps 997 rows. In 401 of them more values are filled than the threshold allows. `nmi.mi(x, y, window_size=[5, 20], equalize_rows=True)` warned about "80 of the 199 kept windows". Each window size keeps 49 windows. The warning about labels off their clock had the same fault under `equalize_rows=True`. A call on the pairs of three channels raised the warning about filled values four times.
6. *The warning of a random split named no row (R176).* `nmi.mi(x, y, window_size=1, step_size=200, split=nmi.Split(split_method='random'))` warned "A held-out row therefore shares samples with up to 0 rows around it".
7. *The line about the rows of a pair of channels over time counted rows that the estimate does not read (R201).* `nmi.transfer_entropy(source=x, target=y, pairwise=[(0, 1)], history_window=3, stride=3)` on 400 samples logged 397 rows. The same two channels given as two signals logged 132 rows. That call also warned that few rows reach the estimator. Both calls return the same value.
8. *A call that trains no network said that its training rows move (R202).* `nmi.mi(x, y, window_size=5, estimator=nmi.Estimator('ksg'))` logged "The windows of the training rows move at each epoch". KSG has no epoch and no training row.

**Rule.** Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "A rule that a reference page states counts as a written rule. Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." The items follow these sentences.

- Item 1: `reference/MESSAGES.md:132` says of the message about dropped windows "For a quantity over time the message counts rows". Every other line of a call whose windows stay in place counts windows. The data check of the example says that 120 windows reach the estimator.
- Item 2: `reference/MESSAGES.md:403` says that the line gives "the samples or the spikes outside it that no window reads".
- Item 3: `reference/USING.md:477` says "A lag pairs the first channel of each pair at the time t with the second at the time t + lag, as it pairs X with Y."
- Item 4: `reference/MESSAGES.md:132` says that the message names "the number of the windows that this setting keeps".
- Item 5: `reference/MESSAGES.md:130` says that the warning "gives the number of the kept windows". The sentence of item 1 gives the unit. `reference/PARAMETERS.md:33` says of `equalize_rows` that every point "keeps as many rows as the point with the fewest rows has: its first ones".
- Item 6: principle 1 of `plan/part2/README.md` says "Each concept is defined in one place, and every other place reads it from there." `RowGeometry.rows_per_span` counts the rows that start inside the span of a row.
- Item 7: `reference/MESSAGES.md:377` says that the data check gives "how many rows reach the estimator".
- Item 8: `reference/MESSAGES.md:393` says "The call moves the windows of its training rows at every epoch by one offset". A call without a network has no training row.

**Change.**

1. `check_circular_room()` of `neural_mi/analysis/permutation.py` takes the unit from the engine. A quantity over time counts rows. A call whose windows stay in place counts windows. Every other call counts samples. With a `stride` and rows that move at each epoch the call has a row at every step. The line then adds the share of these rows that the estimate reads, as in "The estimate reads one in 3 of these rows."
2. `RowPlan.unread()` of `neural_mi/data/plan.py` counts the samples that no window reads at any of its offsets. It applies the reading rule of each kind of signal. A spike at the end of its signal has a line of its own. A call with a lag has a sentence of its own that names the lag. The warning about signals without a clock gives the number of the last samples that no window reads. The line about `duration` says "at or after that time".
3. `_say_lag_unit()` of `neural_mi/engine.py` names the recording a second time for the pairs of one recording. It does so beside a third signal as well.
4. `RowPlan.offsets(interpolated=...)` gives the offsets that the call has with the setting of the message. The message counts the windows of the grid that these offsets leave.
5. The plan of a call marks its filled windows and counts its labels off their clock. `warn_filled()` and `warn_labels_off_clock()` read these marks after `equalize_rows` has cut the rows. Each plan raises each of the two warnings once. A quantity over time marks its rows from the values at the steps that each row reads.
6. `RowGeometry.overlapping` reads `rows_per_span`.
7. `report_pair_rows()` of `neural_mi/analysis/pairwise.py` passes on the settings with which the rows of the pair were built. They say how many of these rows the stride leaves.
8. `say_offsets()` of `neural_mi/analysis/report.py` writes its line only when an estimator of the call trains a network. `Training(use_random_window_offset=True)` by name still warns when no row can move.

**Tests.** `tests/test_counts_of_the_messages.py` has 165 cases. 62 of them fail on the code before the step. They compare each number of a message with a count of the test or with the number of rows of another call. Seven cases of four other files check the new texts. They fail on the code before the step as well.

**Pages.** `reference/MESSAGES.md` has three new entries. They describe the line of a lag, the line about spikes at the end of a signal and the line about a circular shift. Its entries on filled values, on signals without a clock, on `duration`, on the stretch that every signal covers and on rows that move describe the new numbers. `reference/PARAMETERS.md` says what `min_shift_fraction` counts and which share `warn_bridged_fraction_above` judges in a quantity over time. `reference/USING.md` and `reference/INTERNALS.md` follow. `reference/TESTING.md` has a row for the new test file.

**Numbers.** No estimate and no p-value changes. Two numbers of the log change beside those of the items. The number of the filled values of a quantity over time counts the kept rows alone. With `stride=10` it changes from 400 to 120 for the source and to 160 for the target. The number of the samples that no window reads counts every place that a window takes in the call. In a call with a network the windows move at each epoch. In a call without one they stay. A recording ends at the time 100 and a spike train ends at the time 90. For windows of 1 that start 0.5 apart the log said that they leave out 95 samples of the recording, whatever the estimator. After the step it says 96 for a network and 100 for KSG.

**Done when.** Each message of the eight items gives the number that a count over the rows of the call gives, in the unit that the other messages of the call use.

**As executed.** The kept script is `plan/part2/established/audit_before_release_probes/the_counts_of_the_messages.py`. It runs 113 calls in nine parts. Two of them stop before and after the step, because their recordings have no room for a circular shift. Each part prints a count of its own beside the number of the library. The docstring of the script contains the output before and after the step. Every call returns the same estimate in both. An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it, repaired R197 to R202 and corrected the count of item 2.

R103. On the code before the step a block consists of the rows, or of the samples, that start inside the span of one row in each of the 19 calls of the first part of the script. With `history_window=9` and rows that stay in place, a block has 10 rows at `stride=1`, 4 rows at `stride=3` and 1 row at `stride=10`.

Item 2. Two counts over every window check the numbers. The first one reads 810 calls with KSG and the same 810 calls with a network. The signals of each call have one sample period. Before the step 399 of the calls with KSG and 264 of the calls with a network gave another number or another reason. After the step none does. The second one checks 88014 numbers. They are for signals on clocks of their own, with every kind of reading. The first form of the step counted too many samples there. For sample periods of 0.2 and 0.3, windows of 0.2 that start 0.1 apart and `lag=-3.7` it said that the windows leave out 26 samples of `x`. They leave out 12. The session corrected the count. 13824 of the numbers belong to a call with an interpolation by `'sinc'`. Among the other 74190 numbers 7576 were wrong before the step and 545 are wrong after it. Among those with `'sinc'` 3531 were wrong before the step and 1121 are wrong after it. R203 describes the remaining differences.

Item 4. The number of the message was compared with the call that uses its setting for 832 settings. 28 differed before the step. None differs after it.

Item 5. The warning and the line of the log were compared with a count over the rows for 480 calls of quantities over time. The warning was wrong in every call before the step. It is right in every call after it.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. The line of a lag names the signals in the order of the refusal of a lag beyond the rows, "`given` and `x`".
2. Each signal has a line of its own for the spikes at its end, as each has one for `duration`.
3. The unit of a message is the word that the message about dropped windows uses for the same call.
4. A call moves its windows when one of its estimators trains a network. The data check of the rows makes the same distinction.
5. Each plan of rows warns once about filled values and once about labels off their clock, as it reports its dropped windows once.
6. Two sentences have no model in the library. The first is "The estimate reads one in 3 of these rows." The second is "A gap_factor that is shorter than a pause keeps out the rows that read this pause." It replaces a sentence about windows for a quantity over time.

*Checks.* The 165 cases pass. The whole suite passes with 5462 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-88

The step repairs the entries R156, R158 to R161 and R176. R103 was repaired before. The step found the entries R197 to R205 and repairs R197 to R202.

R197. *The line about a circular shift calls windows that stay in place samples.* A call whose windows stay in place at every epoch builds them once, so a trial of the permutation test moves windows. For windows of 5 that start one sample apart in 600 samples the log said "shifts the 596 samples of `x` by 60 to 536 samples." Item 1 of the step repairs it.

R198. *The line about `duration` says that every spike it counts comes after that time.* With `nmi.Spikes(times, duration=90)`, one spike at the time 90 and 30 spikes after it, the log said "The windows leave out 31 of its 301 spikes, because these come after that time." Item 2 of the step repairs it.

R199. *The warning about signals without a clock says under a lag that the call leaves out samples that its windows read.* For arrays of 1000 and 900 samples with `window_size=10` the warning said at every lag "so it leaves out the last 100 samples of `x`". At `lag=-50` the windows read 50 of these samples. At `lag=-100` they read all of them. Item 2 of the step repairs it.

R200. *The warnings about filled values and about labels off their clock count windows that `equalize_rows` cuts.* The plan of a call raised them before the call cut its rows. The plan of each pair raised them again. For `window_size=[5, 20]` with `equalize_rows=True` the warning named 158 of 883 labels. The 49 windows of 5 that the call keeps have 237 labels. 44 of them are off their clock. Item 5 of the step repairs it.

R201. *The line about the rows of a pair of channels over time counts the rows at every step of the grid.* With `stride=3` and rows that move at each epoch the plan of the pair has a row at every step. The estimate reads one in 3 of them. The line and the data check gave all of them. The warning about few rows did not come. Item 7 of the step repairs it.

R202. *A call that trains no network logs that its training rows move.* Item 8 of the step repairs it.

R203. *The number of the samples that no window reads can differ from a count over every window.* The two numbers differ for one of four reasons. The time stamps of a signal have jitter. A moved row lies outside another signal, so it keeps its windows for that epoch. `'sinc'` gives a sample the weight 0 when a slot lies on another sample. A sample lies at the exact edge of a window. Most of the differences are one or two samples. The largest is 29 samples. The number stands in a line of the log and in the warning about signals without a clock. The step leaves it as it is, because an exact count would build every window at every offset.

R204. *A lag stops a call on pairs of channels beside a third signal when the rows were built before the call.* `nmi.conditional_mi(x, given=w, pairwise=True, lag=2)` on 400 rows stops with "`x` has 398 and `given` has 400." `nmi.conditional_mi(x, y, given=w, pairwise=True, lag=2)` stops in the same way. Without `pairwise` or with `window_size=1` the call runs. The plan cuts the rows of `x`, `y` and `given` for the lag. `produce_pairwise` reads the rows of the third signal before that cut. The entry waits for the step on the findings of the data.

R205. *A jitter of the time stamps decides whether the windows of a call move.* Two recordings of 1000 samples have one sample for each unit of time and a jitter of up to 0.2. With `window_size=5` and `step_size=1` windows of exact time stamps have no offset but 0, so they stay. When the first sample is stamped 0.2 late and the last one 0.2 early, the measured period is 0.9996. The windows then move by 0 or by 0.9996 at each epoch. The call has 995 windows in place of 996. When the first sample is early and the last one late, the windows stay. The Gaussian estimator returns 0.017651 bits for the first clock and 0.017823 bits for the second clock and for exact time stamps. `samples_in` of `neural_mi/data/grid.py` takes a number of periods within a hundredth of a whole number as whole. `offsets_inside` has a tolerance of 1e-9. A repair changes which rows a call reads, so the entry waits for the owner.

### F-89 A call names the settings of Y for the encoder of Y, counts the weights of the first layer that it builds, warns about an encoder setting that it does not read and checks the encoder of each side

**Why.** The step repairs the entries R70 to R74, R77 to R79, R124 and R145. They are faults of the messages, the checks and the code of the networks (`neural_mi/models/`). A critic of the library embeds each side of a pair, X and Y, with an encoder. `Model(encoder=...)` names the encoder of both sides. `Model(encoder_y=...)` gives Y another one. `Model(custom_encoder=...)` and `Model(custom_encoder_y=...)` take a class of the caller in place of a name. The step found the entries R186 to R190 and repairs R186, R187 and R188 as well. The thirteen items below keep their numbers through every paragraph of this step.

1. *A refusal advised a value that the library refuses (R70).* `Model(encoder='gru')` needs rows with a time axis. On other rows the call stopped with the advice "or set Model(encoder='mlp') or Model(encoder='linear')". `Model(encoder='linear')` stops too, because the library has no encoder of this name.
2. *Four messages named the setting of X for the encoder of Y (R71).* `Model(encoder_y='foo')` stopped with "A class of your own goes in nmi.Model(custom_encoder=...)." The refusal of `Model(encoder_y='deepsets', hidden_dim_y=[32, 16])` named `encoder` and `hidden_dim`. A transformer refuses a width that its number of heads does not divide. The refusal named `hidden_dim` for a width that `hidden_dim_y` gave. The warning about `Model(use_bias=False)` named `encoder` for a transformer that `encoder_y` gave.
3. *`None` was listed as a choice of `activation` and was refused (R72).* `sweep_grid={'activation': [None, 'relu']}` stopped with a message that lists `None` first among the choices and ends with "It is None."
4. *The note on the first layer gave a count that the layer does not have (R73).* The log notes a first layer with more weights than `Model(warn_first_layer_parameters_above=...)`. The note multiplied the flattened size of the input by `hidden_dim` for every encoder. The first layer of a CNN of width 8 on 3 channels has 72 weights. The note said 24. An MLP without a hidden layer has 6 weights for 3 inputs and `embedding_dim=2`. The note said 3,000 with `hidden_dim=1000`. The note advised a shorter window for every encoder, although only the first layer of an MLP grows with the window. The encoder of Y got no note.
5. *`Model(critic='concat', max_rows_at_once=7)` ran without a warning (R74).* The concat critic scores the pairs of a plain MLP in blocks of a fixed size. It reads `max_rows_at_once` for a variational network and for a network without a hidden layer only.
6. *`Model(encoder=...)` beside `Model(custom_encoder=...)` ran without a warning (R145).* The class of the caller embeds the side, so the call does not read the name. The code that works out the encoder of a side stood in `models/factory.py`, in `analysis/task.py` and three times in `validation.py`.
7. *Comments and docstrings told the history of the code (R77).* Four of them compared the code with an earlier form. One quoted a benchmark that no file of the repository shows. One used the name of an encoder that is gone.
8. *Two arguments had no effect (R78).* They are `dim` of `logmeanexp_nodiag` and `dim` of `_get_output_activation`. No call of the package gave them a value that changes the result.
9. *Two things were written twice (R79).* Two refusals of `extract_embeddings` end with the same sentence. The KSG estimator and the Gaussian estimator each had a function that checks their options.
10. *The models had values in two places, docstrings that did not fit the code and one warning that was wrong for some images (R124).* `DeepSets` wrote the default of `padding_value` beside the entry of the record of spikes. The prefix that marks a class of the caller for the decoders stood in two files. The window of a side was computed in two places. Two docstrings of the decoders named `nn.Upsample`. The code calls `F.interpolate`. The module docstring gave the mean squared error as the only loss of a decoder. A softmax output trains with the cross-entropy. A network of torchvision resizes an image of another size. Its warning spoke of an "upsampling" for a larger image and of "pretrained features" for a network without pretrained weights. Three rows of `reference/PARAMETERS.md` named "the pretrained backbone".
11. *A call without a signal Y refused an encoder of Y that it can use (R186).* `nmi.dimensionality(x)` compares two halves of the channels of X, so the Y side reads the second half. With `window_size=8` and `Model(encoder_y='gru')`, the call stopped with "The call takes the rows of `y` as given, so they have none. Pass window_size=...". The call has no `y`. Its window cuts X. `nmi.mi(x, pairwise=True)` with the same settings stopped too. On rows of two dimensions, `dimensionality(x)` with `Model(encoder_y='cnn2d')` stopped with an error of torch.
12. *The split of an image into two triangles checked the encoder of X only (R187).* `dimensionality(x, channel_split_method='diagonal')` splits each image into two triangles of pixels. It refuses `encoder='cnn'` and `encoder='cnn2d'`, because they read their input as a rectangle. It ran with `encoder_y='cnn'`. It stopped with an error of torch for `encoder_y='cnn2d'` and for a network of torchvision on either side. It refused `encoder='cnn2d'` beside a `custom_encoder` that reads the triangles.
13. *Three checks of a grid did not read `custom_encoder` (R188).* On rows without a time axis, `Model(encoder='gru')` with `sweep_grid={'custom_encoder': [Flat, Flatter]}` was refused. `Flat` and `Flatter` are two classes of the caller, so no configuration builds the GRU. `Model(encoder='gru', custom_encoder=Flat)` with `sweep_grid={'custom_encoder': [None, Flat]}` ran, although its first configuration builds the GRU. The warning about a depth beside a list of widths had the same fault.

**Rule.** For the items 1 to 4 and 10, principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs, in the names of the finished library." For item 2, `reference/MESSAGES.md:216` says of another warning about an encoder "The warning names the encoder with the setting of its side, `encoder` or `encoder_y`." Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." For item 4, `reference/PARAMETERS.md:141` says "A first embedding layer with more parameters than this is noted at the info level, since it may overfit a small dataset."

For the items 5 and 6, principle 3 says "A setting that the chosen path does not read produces a warning that names it." `reference/MESSAGES.md:296` says of a grid "A `sweep_grid` over a setting that no configuration reads is refused before any work, because every configuration would give the same result." For the items 6, 9 and 10, principle 1 says "Each concept is defined in one place, and every other place reads it from there." For item 7, principle 5 says "The finished library has no history." For item 8, the owner decided on 10 Dec 2026 that "The library has no dead code and no residue" (F-23, item 6).

For item 11, the first decision of `CLAUDE.md` says "The library refuses only what it cannot do. The message of a refusal gives the reason." For item 12, `reference/USING.md:303` said "The two diagonal splits cannot be used with a convolutional encoder." The paragraph "As executed" of the step R-01 (`plan/part2/2_moves_registries.md:344`) names the reason. An encoder that "reads its input as a rectangle of known axes" "cannot take the triangular sets of pixels of a diagonal split." For item 13, `reference/INTERNALS.md:148` says "A check or a message that runs once per call reads its settings from every configuration of the grid".

**Change.**

1. The advice ends with "or set Model(encoder='mlp'). An MLP with Model(n_layers=0) is a linear map." For the encoder of Y it names `encoder_y` and `n_layers_y`.
2. The four messages name the setting that gave the encoder or the width. `check_heads` takes the name of that setting. The constructor of `DeepSets` names its class, because a class of the caller can extend it.
3. `places.describe` lists `None` among the choices where the entry of the setting takes it.
4. `_first_layer_weights` of `models/factory.py` counts the weights in the network that is built. `_note_first_layer` writes one note for each encoder. The note names what makes the first layer of that encoder smaller. A shared encoder gets one note. A frozen layer gets none.
5. `ConcatCritic.reads_max_rows_at_once` says when the critic reads the setting. Every other call with this critic names `Model(max_rows_at_once=...)` among the settings without an effect.
6. A name beside a class of the caller joins the settings without an effect. `side_encoders` of `models/factory.py` gives the encoder of each side together with the setting that gave it. The network, the decoders and the checks read it from there.
7. The six texts say what the code does.
8. The two arguments are gone.
9. The sentence stands once in `extract_embeddings`. The check of the options is `places.check_options`.
10. `DeepSets` reads the default of the record. `CUSTOM_ENCODER_PREFIX` is the prefix. `_window_of` computes the window. The docstrings name `F.interpolate` and both losses. The warning says "by bilinear interpolation". It speaks of pretrained features only for a smaller image and a network with pretrained weights. The pages say "a network of torchvision".
11. Without a signal Y, the checks of the encoder of Y read X.
12. The check of the triangles reads the encoder of each side from `library_encoders`. A network of torchvision declares that it needs a rectangle.
13. `SIDE_ENCODER_SETTINGS` of `models/factory.py` lists the six settings that say which encoder embeds a side. The three checks read a grid over any of them.

**Tests.** The new file `tests/test_messages_of_the_models.py` has 52 cases. 39 of them fail on the code before the step. They cover each item that changes a message or a check. Eight cases compare the note with the number of weights that the first layer of an encoder must have. One case compares the estimates of calls with and without a setting that has no effect. The test of the note for an empty list of widths and the test of the resized images contain the new texts.

**Pages.** `reference/MESSAGES.md` explains the note on the first layer and the warning about resized images. Its list of the settings without an effect has the two cases of the items 5 and 6. In `reference/PARAMETERS.md` the rows of `warn_first_layer_parameters_above`, `max_rows_at_once` and `custom_encoder` say what the call reads. `reference/USING.md` names the encoders that cannot read the triangles. `reference/TESTING.md` has a row for the new file.

**Numbers.** No estimate changes.

**Done when.** Every message about the encoder of Y names a setting of Y where one gave the encoder. The note gives the number of weights of the first layer. A call with one signal runs with a sequential encoder of Y when its window cuts X.

**As executed.** The kept script is `plan/part2/established/audit_before_release_probes/the_messages_of_the_models.py`. It runs the refusals, the settings without an effect, the note for each encoder, the checks of the rows and calls whose estimates stay as they are. Its docstring contains the output before and after the step. An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it, added the items 11 to 13 and left the frozen layer out of the note.

The session ran 378 calls with a seed before and after the step. They cover each encoder on each side, the critics, the decoders, the grids, `dimensionality()` with splits of channels and of images, and the quantities of three signals. No call that runs before and after returns another number. Three kinds of call ran before the step and stop after it. Each of them has a written rule above.

- A grid over a setting that no configuration reads stops (the items 5 and 6). Examples are `sweep_grid={'encoder': ['mlp', 'cnn']}` beside `Model(custom_encoder=...)` and `sweep_grid={'max_rows_at_once': [7, 9]}` with `Model(critic='concat')`.
- `Model(encoder_y='cnn')` with one of the two diagonal splits stops as `Model(encoder='cnn')` does (item 12).
- A grid over `custom_encoder` stops when one of its configurations builds a sequential encoder on rows without a time axis (item 13).

Item 1. The advised network runs on the rows that the GRU refuses. In the script `Model(n_layers=0)` gives 0.0361 bits. `Model(encoder_y='mlp', n_layers_y=0)` gives 0.0247 bits.

Item 4. The script runs each encoder of the library on 3 channels, a window of 8 samples and the width 8. The first layer has 192 weights for the MLP, 72 for the CNN and the TCN, 264 for the GRU, 352 for the LSTM, 24 for the LRU and the transformer and 8 for DeepSets. The CNN2D has 72 on images of one channel. The note goes to the log at the info level. `verbose=True` shows it.

Item 6. `library_encoders` stays the place that the checks of the rows read. It leaves out a side that a class of the caller embeds.

Item 11. `dimensionality(x)` shares one encoder between the two halves when they have equal widths. A setting of Y then stops the call for another reason (R189).

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. `DeepSets` declares that it takes one width, as the GRU, the LSTM, the LRU and the transformer do. The paragraph "As executed" of the step R-01 gives it no value, because its constructor refused a list. The refusal stays and names the setting of its side.
2. A frozen first layer gets no note. The page gives overfitting as the reason of the note. A frozen layer does not train, so it cannot overfit.
3. The first layer of a class of the caller is the first one with a matrix of weights in the order in which the class defines its layers. The library reads the layers of its own encoders in the same order.
4. A call without a signal Y names `x` in the refusal of an encoder of Y. The refusals of `nmi.mi(x, pairwise=True)` name it too.

*Checks.* The 52 cases pass. The whole suite passes with 4892 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-89

The step repairs the entries R70 to R74, R77 to R79, R124 and R145. It found the five entries below. It repairs R186, R187 and R188.

R186. *A call without a signal Y refuses an encoder of Y that it can use.* The check of the rows read the record of a signal Y that the call does not have (`engine.py`, `_prepare`). `dimensionality(x)` and `mi(x, pairwise=True)` with a window therefore refused `Model(encoder_y='gru')`. Item 11 of the step repairs it.

R187. *The split of an image into two triangles reads `encoder` only.* The check in `_data_halves` of `analysis/dimensionality.py` read neither `encoder_y` nor `custom_encoder`. The networks of torchvision did not declare that they need a rectangle. Item 12 of the step repairs it.

R188. *Three checks of a grid do not read `custom_encoder`.* The check of the time axis, the check of the images and the warning about a depth beside a list of widths read a grid over `critic`, `encoder` and `encoder_y` only. Item 13 of the step repairs them.

R189. *`dimensionality(x)` refuses a setting of the second half when the two halves have equal widths.* Without `y`, the function sets `use_shared_encoder=True` when the caller leaves it unset. `nmi.dimensionality(x, model=nmi.Model(hidden_dim_y=16))` with 4 channels then stops with "Model(hidden_dim_y=...) was set with Model(use_shared_encoder=True). One encoder cannot also be a second, different one." The caller did not set `use_shared_encoder`. With 3 channels the halves have 1 and 2 channels. The function turns the shared encoder off for such halves, so the same call runs. `reference/PARAMETERS.md:148` says "`dimensionality()` without `y` uses `True` when unset." The part "The points that wait for the owner" has this point.

R190. *A repeated line of the log is shown each time at the info level.* `reference/USING.md:1028` says "Within one call, each kind of warning or log message is shown the first time that it comes up." The filter of `neural_mi/repeats.py` counts the messages from the warning level on and lets the lines of the info level pass. The note on the first layer can therefore appear twice in the log of a call without a device, because the call builds its first network once more to time the devices. The code makes the distinction on purpose, so the page needs it. The step F-92 repairs the page.

### F-90 A training skips an epoch with NaN for early stopping, counts every epoch from 0, warns when mixed precision has no effect and applies the custom augmentations of a pair last

**Why.** The step repairs the entries R89 to R98 and R125. They are faults of the training, of its messages and of its code (`neural_mi/training/`). A training measures the held-out MI of its network after every epoch. These values form the held-out curve. The training stops early when the curve has not improved for `Training(patience=...)` epochs. The held-out value of an epoch can be NaN (not a number), for example after a learning rate that is too high. The eleven items below keep their numbers through every paragraph of this step.

1. *An epoch with NaN counted toward `patience` (R89).* The warning about such an epoch says that it "will be skipped for early stopping". The loop added it to the epochs without improvement. With `nmi.Training(max_epochs=30, patience=1)` and a NaN at epoch 2, a network stopped after 3 epochs and gave 0.0003 bits. The same network without the NaN trains for 30 epochs and gives 0.0295 bits.
2. *A docstring gave `None` the meaning of `'none'` (R90).* `nmi.Output(embedding_whitening_method=None)` runs as the default `'std'`. The docstring of `cross_covariance_svd` said that `None` leaves the scale of the embeddings as it is. The value `'none'` does this.
3. *Mixed precision on the CPU ran without a warning (R91).* The training uses mixed precision on a GPU of CUDA only. On another device `nmi.Training(use_mixed_precision=True)` trained as `False` does. The call said nothing about it.
4. *Three messages counted the epochs from 1 (R92).* They are the warning about an epoch with NaN, the error about a run of such epochs and the line of the log about early stopping. `best_epoch` and the warnings about the held-out curve count from 0. The warning about NaN also called the epoch a "step".
5. *The warning about tracked embeddings gave half of the memory (R93).* `nmi.Output(track_embeddings='full')` keeps the embeddings of X and of Y at every epoch. For 300 rows the warning said "That takes 300 × embedding_dim × max_epochs × 4 bytes", the memory of one signal.
6. *Docstrings and comments said what the code does not do (R94).* The module docstring of `epochs.py` named `Training(...)` as the group of the thresholds. They are settings of `Evaluation`. The docstring of `_capped_batch_size` named a refusal that the function does not have. A comment of the trainer told how the shifts of the windows were drawn in an earlier form of the library. The module docstring of `split.py` left out that a function draws from the global state of numpy when it gets no generator.
7. *Three things were written twice (R95).* Two lines of the log about evaluations in blocks had one text in two files. The trainer computed the number of these blocks beside `blocks_of`. The named schedulers stood in two tables.
8. *The training had code that no call reached (R96).* The refusal of a custom augmentation that is no function followed the check of the same value before any work. The metrics `effective_rank` and `spectral_entropy` of the spectrum were read by two test files only.
9. *Four settings had another name inside the package (R97).* `split.py` called `train_fraction` `frac`, `n_test_blocks` `k` and `split_gap_fraction` `gap_fraction`. The trainer and `spectrum.py` called `embedding_whitening_method` `whitening`.
10. *The custom augmentations of a pair came before its scale (R98).* The joint term of a conditional MI has a pair as its X: the signal X and the third signal. `intensity_scale` multiplies each row by a random factor. The two parts of a pair share this factor. For one signal the custom functions run after the scale. For a pair they ran before it.
11. *Two messages about the curve named the epoch of another value (R125).* The warning about a top that comes too fast tests the earliest epoch at the top of the smoothed curve. It named the epoch of the largest smoothed value. The warning about a curve that is never above 0 gave the largest value of the curve with the epoch that the library chose.

**Rule.** For item 1, `reference/PARAMETERS.md:177` says of an epoch with NaN "The call warns at each such epoch and skips it for early stopping." For item 2, `plan/part2/names.md` says "`None` means that the setting is not set, and the default then applies." For item 3, principle 3 of `plan/part2/README.md` says "A setting that the chosen path does not read produces a warning that names it." For item 4, rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule." For the items 5 and 11, principle 5 says of a message "It says what the call received and what the library needs". For item 11, `reference/MESSAGES.md:80` says of the first of its two warnings "The earliest epoch at the top of the smoothed curve lies within the reach of the smoothing from the start". For item 6, `CLAUDE.md` says of documentation "Describe the current behaviour. The history belongs in the changelog." For item 7, principle 1 says "Each concept is defined in one place, and every other place reads it from there." For item 8, the owner's decision on the step F-23 says "The library has no dead code and no residue." For item 9, the fourth decision of `CLAUDE.md` says "A setting has one name everywhere." For item 10, `reference/INTERNALS.md:196` says "Within a batch, the image augmentations run first, then the others and then the custom ones."

**Change.** For item 1, the loop of `Trainer.train` counts an epoch toward `patience` only when its held-out value is a number. For item 2, the docstring says that `'none'` leaves the scale as it is and that `None` stands for the default. For item 3, `Trainer.train` warns when the value is `True` and its device is not CUDA. For item 4, the three messages count from 0. The warning about an epoch with NaN says "epoch". For item 5, the warning counts `embedding_dim + embedding_dim_y`. For item 6, the docstrings and the comment say what the code does. For item 7, `blocks_note` of `split.py` writes the sentences that the two lines of the log share. The trainer reads the number of the blocks from `blocks_of`. `_SCHEDULERS` of `optim.py` has the builder and the class of each named scheduler. For item 8, the refusal and the two metrics are gone. For item 9, the arguments have the names of the settings. For item 10, `apply_augmentations` applies the custom functions to both parts of a pair after the scale. For item 11, `choose_epoch` also returns the epoch at which the plateau of the curve starts. The first warning names this epoch. The second one names the epoch of the largest value.

**Tests.** `tests/test_messages_of_a_training.py` is new and has 15 cases. 10 of them fail on the code before the step. The other five pin what stays. A curve without a NaN stops as before. The other values of `use_mixed_precision` give no warning. A pair without a custom function keeps its draws. `tests/test_safety.py` expects the epochs of item 4. `tests/test_augmentations.py` reads the refusal of a custom augmentation from the check before any work. `tests/test_spectrum.py` loses the lines about the two metrics. `tests/test_best_epoch.py`, `tests/test_rows.py`, `tests/test_rows_left_out.py` and `tests/test_training_of_a_network.py` follow the names and the return value of the functions.

**Pages.** `reference/MESSAGES.md` gains the entry of the warning about mixed precision. Its entry on an epoch with NaN says that the epoch does not count toward `patience` and that the messages count the epochs from 0. Its entry on tracked embeddings names both signals. `reference/PARAMETERS.md` says the same of `max_nan_epochs` and says what `use_mixed_precision=True` does on another device than CUDA. `reference/TESTING.md` has a row for the new test file.

**Numbers.** The estimate changes in two kinds of calls. The first kind has an epoch with NaN and a `patience` that such epochs could reach. The second kind is a quantity with a joint term under `intensity_scale` together with a custom augmentation. Every other call keeps its numbers.

**Done when.** The 15 cases pass. The script of the step prints the lines of its docstring. The two records of calls differ in no line.

**As executed.** `established/audit_before_release_probes/the_messages_of_a_training.py` runs calls of the items 1 to 5, 10 and 11 in four parts. Its fifth part runs calls that must not change. Its docstring contains its output on the commit `df9cb58` (88 lines) and after the step (86 lines). An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it and changed the item 11. The agent had written a second function that finds the start of the plateau. `choose_epoch` has this epoch already, so it returns it.

Item 1. Two outcomes follow from the rule. A network that recovers from a NaN trains on. The call with a NaN at epoch 2 and `patience=1` trains for 30 epochs after the step and returns the 0.0295 bits of the call without a NaN. A network that stays at NaN fails. With a NaN at every epoch from 4 on and `patience=1`, the call returned 0.0007 bits after 5 epochs. After the step the third NaN in a row reaches `max_nan_epochs=3`, so the result records the network as failed. `reference/PARAMETERS.md:177` says of this case "The training of a network stops with `TrainingError` after this many epochs in a row whose held-out evaluation is NaN." The session also ran 93 calls with a seed before and after the step. Of the 15 calls with `patience=30`, the default, none changes.

Item 3. The warning says "Training(use_mixed_precision=True) has no effect here. Mixed precision runs on a GPU of CUDA only, and this training runs on the device 'cpu'." The training gives it rather than the check of the settings, because a call without a device can time its networks before it chooses one. A grid over two sizes and a call with `n_workers=2` show the warning once and count it. On the GPU of a Mac the warning names the device `'mps'`.

Item 8. A direct call of the internal function `apply_augmentations` with a text as its custom augmentation stops with the TypeError of Python. Every public call refuses the value before any work with "a function or a list of functions".

Item 9. An argument with the name of a setting takes its default from the schema (`default_of`). `tests/test_schema_defaults.py` tests this. The default of `split_gap_fraction` in `create_blocked_split` was 0 and is 0.5, the default of the setting. Every call of the package passes the value. Six older kept scripts pass the renamed arguments by their place, so they run on the commits before and after the step.

Item 10. `nmi.conditional_mi` with `intensity_scale` and a custom function returned 0.028666 bits and returns 0.028540 bits. With all four augmentations of the script it returned 0.027246 bits and returns 0.027376 bits. The five calls without the scale or without a custom function keep every digit. So do the two calls of `nmi.mi`.

Item 11. On a noisy curve with an early top, the warning named epoch 3 and names epoch 2 after the step, under both values of `epoch_selection_method`. On a curve that is never above 0, the warning gave its largest value of -0.0029 bits "at epoch 5". The value belongs to epoch 17. The warning names this epoch after the step.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. The messages count the epochs from 0. `best_epoch`, `peak_epoch`, the warnings about the held-out curve and the figures count from 0.
2. The warning about mixed precision has the form "... has no effect here". The warnings about `use_random_window_offset` and `n_workers` have this form.
3. The warning about a top that comes too fast names the earliest epoch at the top under both values of `epoch_selection_method`. The test behind the warning reads this epoch under both.

*Checks.* The 15 cases pass. The whole suite passes with 4840 passed and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. The 1690 calls and the 142 calls of `wider_record_of_calls.py` return the same as on the commit `df9cb58`.

### The findings of the step F-90

The step repairs the entries R89 to R98 and R125. It found no other fault.

### F-91 The library names the signal and the record in each message about the data, names every setting of a record that a call does not read, refuses in the functions that build rows what a call refuses and runs the pairs of a conditional quantity under a lag

**Why.** The step repairs the entries R6, R7, R20, R23, R28, R29, R34, R130, R131, R165, R193 and R204 and the part of R33 on the setting `p`. Most of them are about what a call says about its data. The review of the step found the entries R212 to R222. The step repairs the first three of them. The twelve items below keep their numbers through every paragraph of this step.

1. *A setting of a record was not read, and no warning said so (R6).* `nmi.Continuous(x, warn_period_deviation_above=0.01)` without time stamps and `nmi.Categorical(labels, warn_encoding_width_above=5)` with the default encoding said nothing. The warning about the settings of a spike record named no signal. A call with `sweep_grid={'interpolation_method': [None, 'linear']}` warned that `warn_bridged_fraction_above` is not used, although its second configuration reads the setting.
2. *A refusal named a setting that the call did not give (R7).* `create_dataset(x, x, step_size=2)` stopped with "window_size cuts the rows of a raw signal."
3. *Messages named no signal, another signal or another record (R20, R23 and R213).* The warnings of the preprocessing named the signals `x` and `y` in a call that named them `source` and `target`. The warnings about a burst and about the first interval named no signal. With the same case in two signals the second warning was left out. A bin that is longer than the window gave two warnings. `create_dataset(nmi.Continuous(x.tolist()))` with 400 samples of two channels stopped with "nmi.Continuous(400 channels)".
4. *The functions that build rows checked less than a call (R28 and R212).* `build_offset_arrays` returned rows with the NaN of its input and the real part of complex numbers. It stopped with an error of torch for an array of objects and for big-endian floats. Every call reads both. `create_dataset((x, y))` stopped with an `AttributeError`. `create_dataset(np.zeros((0, 2)))` returned rows of the length 0.
5. *A draw without a seed came from numpy (R29).* The windows on a grid in time move by a random time in each epoch. Without a generator this time came from the state of numpy. The three other draws of `data/shifters.py` come from torch.
6. *One probability had the name `p` (R33 and R34).* Three augmentations have the setting `prob`. `channel_dropout` had `p`. The refusal of `prob` said that no other part of the library has it.
7. *A function over time offered a setting that it does not take (R130).* `nmi.transfer_entropy(source=c, target=b, history_window=2)` with an array `c` of one axis stopped with a text that offers `window_size`.
8. *A hint repeated the name of the call (R131).* `nmi.mi(x, y, sweep_grid={'pairwise': [True]})` stopped with "Did you mean `pairwise`?".
9. *The line of the data check gave a constant signal a scale above zero (R165).* A signal with the value 0.1 in every sample had the scale 1.49e-08.
10. *A spec of another form stopped with an error of Python (R193).* The spec of a quantity over time gives each group as a list of pairs of a signal and an offset. `'A': ['x']` stopped with "not enough values to unpack (expected 2, got 1)".
11. *A lag stopped the pairs of a conditional quantity (R204).* `nmi.conditional_mi(x, y, given=w, pairwise=True, lag=2)` on 400 rows stopped with "`x` has 398, `given` has 400 and `y` has 398."
12. *A page gave a signal another period than the code (R214).* `reference/MESSAGES.md` said of a signal with an irregular first interval "The library uses the median period." The code reads the mean of the intervals of one period.

**Rule.** For item 1, principle 3 of `plan/part2/README.md` says "A setting that the chosen path does not read produces a warning that names it." For the items 2, 3, 4, 7 and 10, principle 5 says of a message "It says what the call received and what the library needs, in the names of the finished library." The first decision of `CLAUDE.md` says "The message of a refusal gives the reason." For item 4, rule 6 of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault." The same rule settles the items 5 and 8. For item 6, the fourth decision of `CLAUDE.md` says "A setting has one name everywhere." For item 7, `reference/USING.md:254` says "Plain arrays passed on their own are series of shape `(n_samples, n_channels)`". For item 9, `reference/MESSAGES.md:378` says that the line gives "the typical scale of the rows of each variable". The library judges a channel as constant with `CONSTANT_SHARE` of `transforms.py`. For item 11, principle 2 says "The library refuses a call only when it cannot give it a meaningful answer". For item 12, `reference/PARAMETERS.md:61` says "The period of the signal is the mean of its intervals of one period either way."

**Change.**

1. `warn_unread_record_settings` of `data/plan.py` has every setting of the three records with the calls that read it. It names each setting that the caller wrote and that no part of the call reads. The warning gives the reason. A call with a grid names a setting when no configuration reads it. Signals whose records write the same settings share one warning.
2. `create_dataset` refuses a step without a window with the text of a call. The refusal of a window without a raw signal names the settings that the call gave.
3. Each stream of a plan has the name of its signal, and each message of the data reads it. The line about the scales gives each signal once, as in "Their scale is `source` 1 and `target` 1.58." A bin that is longer than the window gives one warning. The text of a record counts the samples and the channels of a list.
4. `build_offset_arrays` and `create_dataset` refuse NaN, infinite values, complex numbers, a signal without data, an object such as None and a tuple of arrays or of numbers with the reason. They read the same forms of the numbers. A tuple of tensors keeps its meaning in `create_dataset`. It is the pair of signals of a joint term.
5. The draw comes from torch, with and without a generator.
6. The setting is called `prob`. The refusal of a setting names the augmentations that have it.
7. A function over time says "`source` is a 1-D array. A function over time reads a plain array as a series of shape (n_samples, n_channels). The series of one channel is the column data[:, None]." The docstring of `prepare_offsets` had allowed a series of one axis. It gives the shape that a call takes.
8. A hint is another name than the one that the call wrote.
9. The scale is computed in 64 bits. A signal whose channels are all constant has the scale 0.
10. `check_spec` says what the group is and shows the form, as in `{'A': [('x', 0)], 'B': [('y', 0)]}`.
11. The pairs read the rows of the third signal from the plan of the call, as they read the rows of the first two.
12. The page gives the period of `reference/PARAMETERS.md`.

**Tests.** The new file `tests/test_messages_of_the_data.py` has 187 cases. 157 of them fail on the code before the step. The others test what the step keeps, such as the forms of a spec that run. Twelve test files follow the new texts and the name `prob`. `tests/test_earlier_names.py` lists `p` among the earlier names of a setting.

**Pages.** `reference/MESSAGES.md` has one entry on the settings of a record that a call does not read. The entry lists them. The page has an entry on a plain list under a transform. `reference/PARAMETERS.md` says at four settings when they are read. `reference/USING.md` gives `channel_dropout` the setting `prob` and says what `build_offset_arrays` refuses. `reference/INTERNALS.md` names the function that builds the rows of a call from offsets. `reference/TESTING.md` lists the new file.

**Numbers.** No estimate, no p-value and no row of a call that ran before changes. Without a seed the draw of item 5 is another random number. The calls of item 11 run. `build_offset_arrays` refuses NaN, infinite values and complex numbers. It had returned rows for them. `create_dataset` and `build_offset_arrays` refuse a signal without data. `{'channel_dropout': {'p': 0.1}}` stops, because a renamed setting keeps no alias (the third decision of `CLAUDE.md`).

**Done when.** Each part of `established/audit_before_release_probes/the_messages_of_the_data.py` prints the message, the refusal or the value that **Change** gives. The pairs of item 11 have the values of their two channels as two signals.

**As executed.** An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it and put it on top of the step F-93. The session compared about 380 calls before and after the step. They cover the three records, arrays, lists and tensors with and without a window. They also cover a lag, a third signal, pairs, a transform and a permutation test. The estimators are the Gaussian estimator, KSG and a small network. Every value and every row that existed before is the same.

Item 1. A script gave each setting of each record two values in every kind of call and compared the rows, the estimates and the warnings. A setting that changes none of them is named by the call, apart from three cases. In a function over time, an interpolation of a signal on a regular clock returns the samples themselves, and `convert_counts_to_rates` multiplies a signal by one number. The call reads both settings. `create_dataset(keep_every_window=True)` keeps every window, as `drop_empty_windows=False` says.

Item 4. The session passed 25 kinds of object as a signal to `create_dataset` and to `build_offset_arrays`. A table of pandas, a range and a memory view run as before.

Item 11. The pairs were compared with their two channels as two signals for the lags 2 and -2 and for a list of lags. The estimators were the Gaussian estimator, KSG and a network under a seed. With the lag 2 the pairs (0, 0) and (1, 1) of the script have 1.209381 and 0.005148 bits under the Gaussian estimator. These are the values of the two channels alone. A permutation test gives the p-values of the two channels as well.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. A message writes the name of a signal in backticks, as every message of `signal_name` does.
2. One warning names all signals whose records write the same unread settings. The warning about a window that is no whole number of samples does the same.
3. The refusal of a tuple in `create_dataset` is the refusal of a call.
4. A spec of another form raises a `TypeError`, as an offset that is no whole number does.
5. An array of a single value has no rows. The refusal says so in the form of the refusal of a list of arrays with different lengths.

*Checks.* The 187 cases pass. The whole suite passes with 5672 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-91

The step repairs the entries that its first paragraph names. The review of the step found the entries R212 to R222. The step repairs R212 to R214. The library had the other faults before the step. The step F-96 repairs R215 to R220. The entries R221 and R222 wait for the owner. They are the points 34 and 35 of the part "The points that wait for the owner".

R212. *`create_dataset()` and `build_offset_arrays()` build rows from a signal without data.* `create_dataset(np.zeros((400, 0)))` returns 400 rows without a channel. Every estimate refuses such a signal with "`x` holds no data." `create_dataset(None)` stops with "`x` holds 1 value that is NaN or infinite, in channel 0." `create_dataset(np.array(3.0))` stops with "IndexError: tuple index out of range". Item 4 of the step repairs it.

R213. *The text of a record counts the samples of a list as channels.* `repr(nmi.Continuous(x.tolist()))` is "nmi.Continuous(400 channels)" for 400 samples of two channels. The refusal of a record without a window prints this text. Item 3 of the step repairs it.

R214. *`reference/MESSAGES.md` gives a signal the median period.* `sample_clock` of `data/grid.py`, `reference/PARAMETERS.md:61` and `reference/USING.md:411` give it the mean of its intervals of one period. Item 12 of the step repairs it.

R215. *A grid over a setting of a record that no configuration reads returns one estimate under several labels.* `nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=1, sweep_grid={'gap_factor': [1.5, 5.5]})` on 400 samples returns 1.047784 bits twice under KSG. The records have no time stamps, so nothing reads `gap_factor`. `reference/USING.md:706` says that the grid refuses such a key, because it "would run the same call under different labels". The list under this sentence names "a setting that nothing in the call reads". The grid refuses such a setting of a group. It runs such a setting of a record.

R216. *A window crosses a hole of a signal that has time stamps and a `sample_rate`.* A signal of 400 samples at 100 Hz has one pause of 1.4 periods. With `nmi.Continuous(x, timestamps=t, gap_factor=1.2)` and windows of 5 samples, `create_dataset` keeps 78 of 79 windows. With `sample_rate=100` in the same record it keeps all 79. One of them crosses the pause. `reference/PARAMETERS.md:62` says "A pause between two samples longer than this many periods is a hole. No reading crosses a hole." The call also warns that `gap_factor` is not used, "because the time stamps of every signal lie on one regular clock". These time stamps do not. The warning about an irregular first interval does not come beside a `sample_rate` when no sample is missing. When a sample is missing, the warning calls the period of the rate "the mean of the intervals of one period".

R217. *A hint does not know the settings of the augmentations.* `nmi.mi(x, y, std=0.5)` stops with "No other part of the library has it." The augmentation `gaussian_noise` has the setting `std`. `nmi.Training(gaussian_noise={'std': 0.1})` stops with "Did you mean `gaussianize`?" `reference/MESSAGES.md` says of the refusal of such a name "The message says where the library has the name, with the form to write".

R218. *A refusal prints the address of a function in the memory.* A function of the caller for `interpolation_method` that returns an array of another shape stops with "nmi.Continuous(interpolation_method=<function mine at 0x10af21800>) of the signal `x` returned an array of shape (3,)." The other messages of the library write the name of a function.

R219. *`build_offset_arrays()` stops with an error of Python when its data are no dict.* `build_offset_arrays([x, y], spec)` stops with "AttributeError: 'list' object has no attribute 'items'". `nmi.custom_quantity([x, y], spec)` says that it takes a dict of the signals by name.

R220. *A list whose parts differ in their number of channels stops with an error of numpy.* `nmi.mi([np.zeros((400, 2)), np.zeros((400, 1))], y)` stops with "setting an array element with a sequence. The requested array has an inhomogeneous shape after 2 dimensions." `create_dataset`, `build_offset_arrays` and a function over time do the same. The refusal of a list of arrays with different lengths gives its reason.

R221. *`nmi.custom_quantity()` says nothing about a signal that no group of the spec reads.* `nmi.custom_quantity({'x': x, 'y': y}, {'A': [('x', 0)], 'B': [('y', 0)]})` on 400 samples returns 1.126364 bits under the Gaussian estimator. A third signal `w` of 300 samples in the dict makes it 1.096893 bits, because the call reads only the samples that every signal of `data` has. The call warns that `w` is shorter. It does not say that no group reads `w`.

R222. *`create_dataset()` and `build_offset_arrays()` read more types of data than a call.* A table and a series of pandas, a range and a memory view give both functions their rows. `nmi.mi(frame, y)` stops with "`x` must be an np.ndarray, a torch.Tensor, a list or a record of a signal, such as nmi.Continuous(data). It is of the type DataFrame."

### F-92 The library warns about a device that a call does not read, writes each text of the results in one place, removes code that no call reaches and describes what it does in its docstrings and pages

**Why.** The step repairs the entries R19, R48 to R51, R61 to R63, R75, R111 to R116, R119 to R121, R171, R174 and R190. They are about a setting that a call does not read, the texts of the results, the docstrings of the analyses and the pages. The review of the step found the entries R206 to R208. The step repairs R206 and R207 as well. R208 waits for the owner. The eleven items below keep their numbers through every paragraph of this step.

1. *A call that trains no network took `device` without a warning (R19).* `device` is the device of the networks. KSG and the Gaussian estimator train none. `nmi.mi(x, y, device='cpu', estimator=nmi.Estimator('ksg'))` returned its estimate and gave no warning.
2. *One default and three texts stood in more than one place (R49 and R206).* The default 0.95 of `plateau_fraction` stood in its entry in `analysis/analyses.py`, in the summary of `dimensionality()` and in its figure. The advice about a repeat that produced nothing stood in two warnings. The sentence about rows that do not move stood in a warning and in a line of the log. The step F-87 gave the log and the summary one text for the reported dimension. The title of the figure kept a text of its own. It said "at most None embedding dimensions carry 95% of the MI" for a result without a reported dimension. It said "at most 1 embedding dimensions carry 95% of the MI" for a reported dimension of one.
3. *The refusals without a package of the extra `viz` gave three instructions (R50).* The packages scikit-learn and umap-learn reduce embeddings to two or three dimensions for a figure. The extra `viz` installs both. `plot_embeddings(method='pca')` gave the line `pip install "neural_mi[viz]"`. `plot_embeddings(method='umap')` gave `pip install umap-learn`. The animation of a training gave `pip install scikit-learn` for PCA.
4. *Two figures called a repeat "run" (R51).* With `n_repeats=2` the legend of the held-out curves and the legend of the rigorous correction named their curves "run 0" and "run 1".
5. *The package had code that no call reached (R48 and R61).* No view named the figure `'axis_curve'`. No line read `result.view['signed']`. Only two test files called the function `estimates` of `analysis/estimate.py`. `_offset_series` returned a fifth value that its one caller did not read.
6. *Docstrings and comments described what the code does not do (R50, R61, R62 and R63).* The docstring of `run_precision_analysis` said that `details['coding_precision']` reports the first fraction of a list. The code reports the largest one, so `threshold_fraction=[0.1, 0.95]` gives the precision at 0.95. The docstring of `plot_embeddings` called PCA "always available". The docstring of `analysis/pairwise.py` said that each pair trains a network, although a call on pairs runs with KSG as well. It also said "Left as-is since neural estimation is what generalizes across modalities".
7. *The pages named settings and a file that do not exist (R111 and R112).* `reference/THEORY.md` called `band_within_se` a setting of `Training(...)`. It is a setting of `Evaluation(...)`. `reference/MESSAGES.md` named `encoding` for the setting `encoding_method`. `reference/INTERNALS.md` named `tests/test_mode_registry.py` for the file `tests/test_analysis_registry.py`.
8. *The pages described five things in another way than the code computes them (R75, R113, R114, R115 and R174).* `reference/USING.md` called the ridge of the Gaussian estimator a share of the mean variance. The code adds it to the diagonal of the correlation matrix. `reference/ANATOMY.md` said that the library takes the peak of the held-out curve. The library takes the earliest epoch at the top of the curve. `README.md`, `CHANGELOG.md`, `reference/USING.md` and the third tutorial said that every quantity is one conditional mutual information. Interaction information is the difference of two. `reference/MESSAGES.md` said that the next `confirm_steps` values confirm a reported dimension. The code reads one value less. `reference/USING.md` called `train_mi_ceiling` and `test_mi_ceiling` the InfoNCE ceilings. A result of SMILE, TUBA or NWJ has both columns as well. Its values can lie above them.
9. *The pages left out groups, keys, estimators and two defaults (R116, R119 and R120).* The list of the groups of settings in `reference/USING.md` had neither `Preprocessing` nor `Evaluation`. The page said that a key of a grid is a setting of `Model`, `Training`, `Split` or `Estimator`. A grid over `max_eval_rows` of `Evaluation` runs as well. The table of the estimators had no row for `'tuba'` and `'nwj'`. `reference/PARAMETERS.md` did not say that `dimensionality()` sets `max_epochs` to 500 and `patience` to 50. A comment beside an example said that its line stops. The line builds a group. The call that receives the group stops.
10. *The README gave the users of a notebook a line that does not change the folder (R121).* It told them to write `!` before each command of the shell. `!cd NeuralMI` changes the folder of a shell that ends with the line. The next line, `!pip install .`, then runs outside the repository.
11. *Three sentences about the messages were incomplete or wrong (R171, R190 and R207).* The warning about a negative estimate can come for a measured value of -2.56e-15 bits. `reference/MESSAGES.md` explained every such value by the bias and the spread of the estimator. `reference/USING.md` said that a call shows each kind of log message once. The code counts a log message at the warning level or above and shows every line at a lower level. `reference/INTERNALS.md` said that the library logs its errors. It logs none since the step X-05.

**Rule.** For item 1, principle 3 of `plan/part2/README.md` says "A setting that the chosen path does not read produces a warning that names it." For item 2, principle 1 says "Each concept is defined in one place, and every other place reads it from there." For item 3, no written sentence covers the instruction of a refusal. The points at the end of this step name the refusal that it follows. For item 4, the fourth decision of `CLAUDE.md` says "A setting has one name everywhere." `plan/part2/names.md:1512` gives the column `run_id` the name `repeat_id`. For item 5, the owner's decision on the step F-23 says "The library has no dead code and no residue." For item 6, rule 8 of the part "How to write for Eslam" of `CLAUDE.md` says "Describe the current behaviour. The history belongs in the changelog." For the items 7 to 11, `plan/part2/README.md:2058` says "The pages follow the code in the same commit."

**Change.**

1. `warn_ineffective_settings()` of `neural_mi/validation.py` receives the `device` of the call. The warning about settings without an effect names `device` when no estimator of the call trains a network. A call without `device` gives no such warning. A grid with one estimator that trains a network reads `device`, so it gives none either.
2. The default of `plateau_fraction` stands in its entry alone. The summary and the figure read the value from the details of the result. `reported_dimension()` of `neural_mi/visualize/plot.py` writes the reported dimension for the log, for the summary and for the title of the figure. The title says "no reported dimension" or "at most 1 embedding dimension carries 95% of the MI". The advice about a repeat and the sentence about rows stand once each.
3. `reduction_class()` of `neural_mi/visualize/plot.py` gives the class of each reduction. `plot_embeddings` and the animation call it. Without the package both stop with a message such as "UMAP requires umap-learn. Install it with: pip install "neural_mi[viz]"".
4. The two legends say "repeat 0" and "repeat 1". The lines under the figure of the rigorous correction use the same words.
5. The four pieces of code are gone. The tests call `estimate_steps`, the function that every analysis calls.
6. The docstrings and comments of the four entries describe the code. The docstring of `coding_precision()` says which value `result.get('coding_precision')` gives for a list.
7. The pages name the settings, the group and the file by their names. `reference/INTERNALS.md` says "an analysis" in place of "a mode".
8. The pages describe the ridge, the epoch, the confirming values and the two columns as the code computes them. The four places on the quantities name interaction information as the exception.
9. The pages name the groups, the keys that a grid takes and refuses, the two estimators and the two defaults. The row of `'tuba'` and `'nwj'` compares them with InfoNCE on data with a known value.
10. The README tells the users of a notebook to write `%cd NeuralMI`.
11. `reference/MESSAGES.md` names the rounding of the arithmetic as a third reason for a negative value. The warning itself stays, because no written sentence gives a size below which a negative value counts as zero. `reference/USING.md`, `reference/MESSAGES.md` and the docstrings of `neural_mi/repeats.py` say which messages are counted. `reference/INTERNALS.md` says that the log gives only what the library did.

**Tests.** Four test files gain 19 cases. 12 of them fail on the code before the step. `tests/test_settings_not_read.py` passes `device` to calls with and without a network (9 cases, 7 fail before). `tests/test_visualize.py` hides scikit-learn and umap-learn (5 cases, 3 fail before). `tests/test_dimensionality.py` reads the title of the figure (3 cases, 2 fail before). `tests/test_repeated_messages.py` pins that a line of the log below the warning level is shown each time (2 cases). Three cases of `tests/test_visualize.py` and `tests/test_results.py` look for "repeat 0" in place of "run 0". They fail before the step as well. `tests/test_animate.py` loses one test of an unknown reduction, because `test_a_reduction_that_does_not_exist_is_refused_in_every_call` reads the same refusal.

**Pages.** The items 7 to 11 are the changes of the pages. `reference/MESSAGES.md` also lists `device` among the settings without an effect. `reference/TESTING.md` describes the new cases.

**Numbers.** No estimate changes. The key `signed` of `result.view` is gone. The row of `'tuba'` and `'nwj'` gives numbers of the script `the_four_bounds_on_gaussian_data.py`. It estimates the MI of Gaussian data with the default settings and 12 repeats. X and Y have 4 channels and 3000 samples. At an exact MI of 1 bit the four bounds give 0.98 to 1.05 bits. At 10 bits InfoNCE gives 8.89 ± 0.06 bits, SMILE 8.98 ± 0.38, TUBA 7.17 ± 0.26 and NWJ 7.09 ± 0.36. The second number of each pair is the standard deviation over the repeats.

**Done when.** A call whose estimators train no network names `device`. Each text of the items 2 and 3 stands in one place. The docstrings and the pages of the entries describe the code.

**As executed.** Two scripts are kept in `plan/part2/established/audit_before_release_probes/`. The first one is `the_texts_of_the_results_and_of_the_pages.py`. It runs the calls of the items in eight parts. Its docstring contains the output before and after the step. The estimates are the same in both. The second one is the measurement of the paragraph "Numbers". An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it. It corrected the items 2, 3, 6, 8 and 11 and added the repairs of R206 and R207.

Item 2. Two warnings that R49 names stay as they are. The warning of `data/check.py` is about a signal whose channels lie far from unit scale. The warning of `analysis/report.py` is about the rows of a spike signal. They describe different data and give different advice. `nmi.visualize.plot_dimensionality_curve` reads `plateau_fraction` from the details that it receives. The details of a result always have it. Details written by hand without it stop the function with a KeyError.

Item 6. The step F-72 had already repaired the comment on the rows of the heatmap (R50).

Item 10. A run of the lines in IPython showed that `%cd` changes the folder for the lines that follow and that `!cd` does not.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. The warning says "device=... (Estimator('ksg') trains no network)". It gives the same reason for `Training(...)`.
2. A refusal without an optional package gives the line that installs the extra. The refusal of a network of torchvision in `neural_mi/models/embeddings.py` does the same.
3. A legend names a repeat by its number in the column `repeat_id`.

*Checks.* The 19 cases pass. The whole suite passes with 5480 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-92

The step repairs the entries R19, R48 to R51, R61 to R63, R75, R111 to R116, R119 to R121, R171, R174 and R190. It found the entries R206 to R208 and repairs R206 and R207.

R206. *The figure of `dimensionality()` writes the reported dimension with a text of its own.* The step F-87 repaired the same text in the log and in the summary (R105). `plot_dimensionality_curve` still wrote the reading between "at most" and "embedding dimensions". Item 2 of the step repairs it.

R207. *A page says that the library logs its errors.* `reference/INTERNALS.md:158` says "Logging is used only for errors and for what the library did, at the info or debug level." The step X-05 turned each error of the log into a warning or an exception. `test_no_message_is_logged_as_a_warning` of `tests/test_docs_drift.py` checks this. Item 11 of the step repairs the sentence.

R208. *The library counts repeated log messages at a level at which it writes none.* `_RepeatFilter` of `neural_mi/repeats.py` shows the first log message of each kind at the warning level or above and counts the rest. The library writes its log at the info and the debug level alone. A function of the caller that writes to `nmi.logger` inside a call can still reach the counting. In a call with three repeats of six epochs, a filter of the held-out curve wrote `nmi.logger.warning(f"my filter read {len(curve)} values")`. The log showed "my filter read 3 values" once. It ended with "'my filter read 3 values' was raised 22 times in this call and shown once." Principle 4 of `plan/part2/README.md` says of the log that "one switch controls how much of it is shown". `reference/USING.md` and `reference/MESSAGES.md` describe the counting. A session does not narrow a written sentence, so the entry waits for the owner.

### F-93 The library removes code that nothing reads, writes each number and each text in one place, gives a network, a setting and a time stamp one name each and describes what it does in its docstrings

**Why.** The step repairs the findings 3 to 8, 10 to 12, 14, 15 and 19 of the audit's own scan and the entries R21, R24 to R27, R30 to R33, R166 and R167. They are about code without a reader, about numbers and texts that stand in several places, about names and about docstrings. The review of the step found the entries R209 to R211 and repairs them as well. One part of R33 belongs to the step F-91. It is the setting `p` of the augmentation `channel_dropout`. The eight items below keep their numbers through every paragraph of this step.

1. *The package had code that no call reaches (findings 3, 4, 6 and 19, R24 and R31).* No line called the function `whole_at_most` of `data/grid.py`. `slipped_windows` was an attribute that the continuous processor set at three places. No line read it. `WindowManager` had the two times `t_start` and `t_end` and the method `resolve_step` that served them. No line of the package read the times. The continuous processor flattened data of three dimensions, and two processors refused a signal whose time stamps do not match its samples. Every call checks its records first and stops there with another message. `DataValidator` refused empty data after `check_signal` had refused them.
2. *Only the tests called `run_dimensionality_analysis` (finding 5).* `nmi.dimensionality` runs `dimensionality_steps` of `analysis/dimensionality.py`. The tests drove another function beside it.
3. *Functions took arguments that they did not read (finding 7).* They are `analysis` of `_preparation_grid`, `time` of `_warn_spike_stream`, `epoch` of `warn_about_curve` and `where` of `resolve_stream`, of `resolve_streams` and of `_prepared_rows`.
4. *Numbers stood beside their constant (findings 10, 11 and 12 and R25).* `EARLIER_UP_TO = 0.55` is the share of a sample period up to which a time between two samples reads the earlier one. Two lines wrote 0.55 again. Four comparisons of two times wrote 1e-6 beside `PAUSE_TOLERANCE`. The message about a rate that disagrees with its time stamps wrote "1 %" beside `RATE_TOLERANCE`. The bounds of a label that lies far from its slot stood in the code that finds the label and in the text of its warning. Two lines rounded a ratio up with a literal 1e-9 beside `whole_at_least`.
5. *One text, one list and one conversion stood in several places (R25, R30, R209 and R211).* The warning "These settings have no effect in this call and are ignored" stood at three places. The refusal of an empty list stood at three places as well. The names of the arguments that every function takes stood in `places.py` and in `quantities.py`. The default of `verbose` was `False` in the table of the defaults and `None` in every signature and in `reference/PARAMETERS.md`. The two warnings about a negative estimate shared two sentences. Seven files converted a tensor or an array to an array of numpy themselves.
6. *A thing had more than one name (findings 14 and 15, R27 and R33).* The setting `use_bias` was the argument `bias` of `nmi.models.VariationalWrapper`. The encoders of a critic were `embedding_net_x` and `embedding_net_y`. The setting `units` was `output_units` in `units.py` and in `training/trainer.py`. Comments called `reconstruction_weight` a lambda. `sinc` took the half width of its kernel as `half_window_x`, the name of an argument of `mi_rate`. The package wrote "timestamps", "time stamps" and "time vector" for one thing. `repr(nmi.Spikes([train]))` said "1 neurons".
7. *Docstrings, comments and one annotation described what the code does not do (finding 8, R21, R26, R32, R166 and R167).* The docstring of `transfer_entropy` said that a lag counts samples or seconds. `transfer_entropy(..., lag=0.05)` stops, because a function over time counts its lag in the steps of its grid. The docstring of `InsufficientDataError` named a series that is shorter than its window. Only the rigorous correction raises the error. No page said that `'zca'` leaves a direction with a small variance unsphered. The docstring of `ChannelScaling` named the standard deviation for a scale that is the root mean square about zero.
8. *Docstrings told of the development of the library (R210).* The docstring of `_find_linear_region` of `analysis/ladder.py` compared its test with one that had been tried and rejected. The docstring of `ensure_cpu` spoke of a "Pool task tuple" and of "compound" data. The docstring of `run_precision_analysis` called its method "Train Once, Evaluate Many".

**Rule.** For the items 1 to 3, the owner decided on 10 Dec 2026 "The library has no dead code and no residue" (`6_audit_fixes.md:150`). For the items 4 and 5, principle 1 of `plan/part2/README.md` says "Each concept is defined in one place, and every other place reads it from there." For `verbose`, `reference/PARAMETERS.md:39` gives the default `None` and says "`None` keeps the level set by `nmi.set_verbosity()`." For item 6, the fourth decision of `CLAUDE.md` says "A setting has one name everywhere." `plan/part2/names.md:784` gives `bias` the name `use_bias` with the reason "A switch starts with a verb." `plan/part2/names.md:300` gives the names `encoder` and `encoder_y`. `reference/PARAMETERS.md:132` describes the critic `'concat'` as "one network on the joined inputs". For the items 7 and 8, rule 8 of the part "How to write for Eslam" of `CLAUDE.md` says "Describe the current behaviour. The history belongs in the changelog."

**Change.**

1. The code of item 1 is gone. The constant `SHUFFLE_METHODS` stays, and the entry of `shuffle_method` reads it, as the entry of `chunk_method` reads `CHUNK_METHODS`. Imports and variables that no line reads are gone as well.
2. The helper of `tests/test_dimensionality.py` drives `dimensionality_steps`.
3. The arguments are gone.
4. Each comparison reads its constant. `LATER_BELOW = 0.45` stands beside `EARLIER_UP_TO`, because 1 - 0.55 is 0.44999999999999996 in floating point. `FAR_BEFORE_SLOT` and `FAR_AFTER_SLOT` are the two bounds of a label. The message about a rate says "1%". The pages write every percentage without a space, as the messages do.
5. `warn_ignored_settings` of `messages.py` gives the warning. `empty_list` of `places.py` gives the refusal. `ARGUMENTS_OF_THE_CALL` of `places.py` is the list of the arguments, and the signatures are built from it. The table of the defaults gives `None` for `verbose`. `as_array` of `data/arrays.py` converts the data. A plan records the windows that its rows lost with its own method `record_drops`.
6. `VariationalWrapper` takes `use_bias`. `SeparableCritic` and `HybridCritic` take `encoder` and `encoder_y`. `ConcatCritic` builds no encoder, so its argument is `network`. `sinc` takes `half_width`. The code says `units` and `reconstruction_weight`. The prose of the package, of the pages and of the fourth tutorial says "time stamp". The argument `timestamps` keeps its name. `repr(nmi.Spikes([train]))` says "1 neuron".
7. The docstrings and comments describe the code. `reference/PARAMETERS.md` says which direction `'zca'` does not sphere. The figures drop the annotation `'Results'`, a name that their module does not import.
8. Each docstring says what its function does.

**Tests.** `tests/test_earlier_names.py` gains six cases. Each one passes a class or a function its earlier name and expects a refusal. All six fail on the code before the step. The test of the same file that reads the pages and the notebooks looks for `embedding_net_x`, `embedding_net_y`, `embedding_net` and `output_units` as well. The test `test_window_manager_agrees` of `tests/test_random_window_offset.py` is gone, because it called `resolve_step`. The other tests follow the new names.

**Pages.** `reference/PARAMETERS.md`, `reference/MESSAGES.md`, `reference/USING.md`, `reference/TESTING.md` and the fourth tutorial change as the items say. `reference/USING.md` said that `coding_precision()` leaves "the zeros that pad a gap in a continuous recording" as they are. The library pads no gap. The sentence says "values of exactly 0" after the step. What the function does with such a value waits for the owner (R9).

**Numbers.** No estimate changes. `result.settings['verbose']` is `None` after a call without `verbose`. It was `False`. The names of the weights in a saved file follow the names of the networks of a critic. A network that was saved before the step therefore does not load after it. `nmi.extract_embeddings` stops with "Missing key(s) in state_dict". No alias is kept, because nothing is released yet (the third decision of `CLAUDE.md`).

**Done when.** `names_that_nothing_reads.py` finds no name in the package. Every number and text of the items 4 and 5 stands in one place. The earlier names of item 6 are refused.

**As executed.** An agent wrote the first form of the step in a separate copy of the repository. The session reviewed it. It added the default of `verbose` and the shared text of the two warnings of item 5. It corrected docstrings and comments of the items 7 and 8.

Item 1. The session ran 15 kinds of signal that the removed code was written for. They are records of three and of four dimensions, records with too few time stamps, a column of time stamps, empty arrays, and records without a channel, without a spike or without a neuron. Each ran through `mi`, `transfer_entropy`, `dimensionality` and `create_dataset`, before and after the step. Every outcome is the same apart from the words of item 6. No call reached the removed code.

Item 4. `whole_at_least` rounds a value down to a whole number n when the value lies above n by at most n times 1e-9. The two lines that it replaces allowed 1e-9 whatever the size of n. No call of the checks gives another row.

Item 5. The session ran a call without `verbose` and calls with `None`, `False` and `True` at the levels `'warning'` and `'info'` of `nmi.set_verbosity()`. Each of the eight calls shows as many lines of the log as before the step.

Two entries keep a part. The two warnings of `data/plan.py` that begin with "In samples of the signal" and "In bins of the signal" stay two warnings, because `reference/MESSAGES.md` has a key for each (R25). `data/streams.py` and `transforms.py` keep a conversion of their own, because it turns an array into floats of 64 bits. `as_array` keeps the type of the data.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. The argument of `ConcatCritic` is `network`. `reference/MESSAGES.md:280` says "Under `critic='concat'` no encoder is built", so the name `encoder` would be wrong.
2. The argument of `sinc` is `half_width`. The constant of the same number is `SINC_HALF_WIDTH`.
3. The word is "time stamp". The argument `timestamps` of the records keeps its name, because it is a setting.
4. A percentage has no space before its sign. The messages of the library write it so.

*Checks.* The six cases pass. The whole suite passes with 5485 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-93

The step repairs the findings 3 to 8, 10 to 12, 14, 15 and 19 of the scan and the entries R21, R24 to R27, R30 to R33, R166 and R167, apart from the setting `p` of R33. It found the entries R209 to R211 and repairs them.

R209. *Seven files convert data to an array of numpy themselves.* The expression `data.detach().cpu().numpy() if torch.is_tensor(data) else np.asarray(data)` or a part of it stood in `transforms.py`, `analysis/task.py`, `analysis/report.py`, `data/check.py`, `data/streams.py`, `data/processors/continuous.py` and `data/arrays.py`. `as_array` of `data/arrays.py` gives an array for both kinds of data. Item 5 of the step reads it wherever the array is the same.

R210. *Four docstrings tell of the development of the library.* They are the docstrings of `ensure_cpu`, `relabel_categorical_data`, `_find_linear_region` and `run_precision_analysis`. Item 8 of the step repairs them.

R211. *The two warnings about a negative estimate share two sentences.* `warn_combination` of `analysis/quantity.py` wrote "The quantity cannot be negative. It is reported as 0" and the sentence about the measured value in the warning of an estimator without a network and in the warning of a difference of two networks. Item 5 of the step repairs it.

### F-94 The tests use the one word for an analysis, say what they check and import only what they read

**Why.** The audit scanned the library on its own before the readers of the audit started. It numbered what it found from 1 to 20 (the part "The findings of the audit's own scan"). Three of these findings concern the tests. One concerns a sentence of the plan. The four items below keep their numbers through every paragraph of this step.

1. *The tests call an analysis a mode (finding 9).* The package has called it an analysis since the step F-07. The tests kept the word "mode" in docstrings, comments and names, as in `MODE_CONFIGS` of `tests/test_one_reaction.py` and in "Tests for the pairwise MI matrix analysis mode" of `tests/test_pairwise.py`. The docstring of `tests/test_contract.py` said "The analyses are the modes of run()". It pointed to `archive/specs/results_contract.md`. The repository has no such file. `reference/TESTING.md` said "every split mode" for the methods of a split.
2. *Docstrings of the tests tell what the library did before (finding 18).* "It used to skip a processor grid in a sweep" stood in `tests/test_data_check_routes.py`, and "Two bugs found together in the engine's rigorous conditional/transfer branches" stood in `tests/test_conditional_transfer_rigorous.py`. Such a sentence describes a fault that a step repaired. It does not say what the test checks.
3. *The tests import names that they do not read (finding 20).* Eleven files imported 13 names that they did not read. Two tests of `tests/test_rigorous_diagnostics.py` collected the warnings of a call and never read them. `_messages` of `tests/test_network_settings.py` took an argument that it did not read.
4. *The record of F-56 says that no call changed (finding 1).* The audit compared the two records of calls before and after that step. 6 of the 638 calls and 59 of the 142 calls return something else, as the field **Numbers** of F-56 says.

**Rule.** For item 1, the owner decided on 10 Dec 2026 on F-07 "One thing has one word" (`6_audit_fixes.md:144`). Ruling G-01 gives the word "analysis". For the items 2 and 3, the owner decided on the same day "The library has no dead code and no residue" (`6_audit_fixes.md:150`). For item 4, `CLAUDE.md` says "Test a claim about what the library does by running the library before you write the claim down."

**Change.**

1. The names and the texts of the tests say analysis. An argument of a test that names a quantity is called `quantity`. The word "mode" stays where it names something else. The scheduler `ReduceLROnPlateau` of torch has an argument `mode`, a network has a training mode and an eval mode, and the chunker of a ladder and the scaler of a channel have an attribute `mode`. `tests/test_contract.py` tests a key `mode` that no grid takes. Its docstring names the table of the analyses and the function of the file that lists what a result has.
2. Each of these docstrings says what its test checks. Where a sentence gave the value that a wrong choice of rows gives, the value stays, as in "A joint term that read those rows too would give 0.25 bits" of `tests/test_known_answers.py`.
3. The names that nothing reads are gone.
4. The paragraph of F-56 gives the two counts and says what it said before.

**Tests.** The step adds no test and removes none. Two classes and one test have another name: `TestAnalysesWithoutANullDistribution` of `tests/test_permutation.py`, `TestCompareEstimates` of `tests/test_visualize.py` and `test_a_late_starting_x_runs_with_the_third_stream` of `tests/test_conditional.py`.

**Pages.** `reference/TESTING.md` says "split methods".

**Numbers.** None. The step changes no file of the package.

**Done when.** The suite collects as many tests as before the step and passes. No test calls an analysis a mode.

**As executed.** The suite collects 5482 tests before and after the step. The whole suite passes with 5480 passed and 2 skipped in 328 s. The step changes no file of the package, so the session did not record the two records of calls again. `established/audit_before_release_probes/names_that_nothing_reads.py` lists the names that a file imports or sets and does not read. For the tests it printed 13 imports and 2 variables before the step and prints none after it. For the package it prints the import of `patches` in `neural_mi/visualize/plot.py`. The step F-93 removes this import (finding 6). Finding 2 of the scan needs no step. It says that nobody had reviewed the 18 commits after `12369ec`. The audit read their code with the rest of the library and compared the two records of calls on each of the 14 commits that change the package (the table of "What the audit ran").

### F-95 The library describes no network in a call that trains none, warns there about the properties of a signal that change the estimate and names each threshold that a call does not read

**Why.** KSG and the Gaussian estimator read the rows of a call directly. A call with one of them trains no network and builds no encoder. The session ran such calls while it prepared the review of the step F-91 and found that their messages described both. It found five more faults of the same messages on the way (the entries R223 to R228). A threshold is a setting that says from which value on the library warns, such as `Preprocessing(warn_heavy_tail_above=...)`. The six items below keep their numbers through every paragraph of this step.

1. *The messages described encoders and networks that the call does not have (R223).* `nmi.mi(x, y, estimator=nmi.Estimator('ksg'))` logged that each signal is "centred and scaled channel by channel by its encoder" and that "Model(use_input_scaling=False) turns the encoders' scaling off". With `rigorous=True` the log said "the gamma ladder trains 55 networks" about 55 estimates of KSG. The line about the rows called an estimate of the Gaussian estimator "nonparametric". With `Preprocessing(channel_transform='std')` beside a spike signal, the warning named a scaling "inside the network".
2. *The data check warned about properties that do not change the estimate (R224).* It warned a call with the Gaussian estimator about channels whose scales span a factor of 1e5. The estimate is 0.9104 bits with this factor and without it. It warned a call with KSG about heavy tails. KSG reads each column through its ranks by default, so its estimate is 0.9222 bits with the heavy tails and 0.9221 bits without them. The Gaussian estimator reads the covariance of the rows. Its estimate falls from 0.9104 to 0.1844 bits. The warning gave this call the reason that applies to a network. The warnings about a scale far from 1, about a mean far from 0 and about one repeated value were about what an encoder does.
3. *A setting that decides the number of rows was called a setting without an effect (R225).* `nmi.transfer_entropy(source=x, target=y, history_window=2, stride=3, estimator=nmi.Estimator('gaussian'), training=nmi.Training(use_random_window_offset=False))` reads 133 rows of 400 samples. Without the setting it reads 132 rows. The call warned that the setting has no effect and is ignored. A grid over the setting stopped for the same reason. A call without a window and without a network gave two warnings for `Training(use_random_window_offset=True)`.
4. *The warning about the covariance of padded spike times did not read the grid (R226).* It read the estimator of the group `nmi.Estimator` alone. A call with `sweep_grid={'estimator': ['ksg', 'gaussian']}` gave no warning, although its second configuration reads the covariance. A call with `estimator=nmi.Estimator('gaussian')` and `sweep_grid={'estimator': ['ksg']}` gave one, although none of its configurations reads it.
5. *A call did not name a threshold that it does not read (R227).* `nmi.mi(x, y, estimator=nmi.Estimator('ksg'), preprocessing=nmi.Preprocessing(warn_heavy_tail_above=3.0))` said nothing about the setting. The same applied to every threshold of the data check, to `Evaluation(warn_error_amplification_above=...)` in a quantity of one term and to `Model(warn_first_layer_parameters_above=...)` under the concat critic.
6. *The record of the transforms had names of its own (R228).* A call with `Preprocessing(channel_transform='std', time_transform='ar')` recorded `{'channel': 'std', 'time': 'ar'}` in `result.settings['preprocessing']`.

**Rule.** For item 1, `reference/MESSAGES.md:388` says of the line about the signals "A signal whose encoder centres and scales it channel by channel is marked as such." `reference/PARAMETERS.md:237` says "KSG and the Gaussian estimator read the information from the rows and train nothing." For item 2, `CLAUDE.md` says "a warning is for what changes how a result should be read". `reference/THEORY.md:94` says of KSG that each column is "replaced by the standard normal quantile of its rank". The docstring of `estimators/gaussian.py` says "The value is invariant to the scale of each channel". For item 3, `reference/MESSAGES.md:294` gives the reason for the exception of a call with a window: "The plan of such a call keeps one step at the end of its grid for the offset of the windows, so the setting decides how many windows every estimator reads". The plan of a quantity over time with a `stride` above one keeps the same step. For item 4, the docstring of `grid_settings` in `analysis/grid.py` says "A check or a message made once per call reads its settings through this, so that it judges every configuration of a grid rather than the base configuration alone." For item 5, principle 3 of `plan/part2/README.md` says "A setting that the chosen path does not read produces a warning that names it." For item 6, the fourth decision of `CLAUDE.md` says "A setting has one name everywhere." `plan/part2/names.md:757` and `:758` give the two settings the names `channel_transform` and `time_transform`.

**Change.**

1. The line about the signals names an encoder only where the call trains a network. The line about the gamma ladder counts the networks and the other estimates, as in "the gamma ladder makes 55 estimates without a network". The line about the rows says "an estimate without a network holds none out". The warning about a spike signal beside a transform names the scaling inside the network only where a network trains. The code says "an estimate without a network" in place of "a nonparametric estimate" as well.
2. `direct_reading` of `analysis/report.py` says for a call without a network what its estimators do with the rows. It reads every configuration of a grid. The data check warns about scales that spread widely where KSG scales the channels, and about heavy tails where KSG divides by the standard deviation (`gaussianize=False`) or the Gaussian estimator reads the covariance. Each of these warnings gives the reason of its estimator. The warnings about a scale far from 1, about a mean far from 0, about the rows of a spike signal and about one repeated value are for a call that trains a network. The warning about an offset stays for every estimator, because the call builds its rows in single precision whatever reads them.
3. The check of the settings knows whether the rows of a call can move. They can where a window cuts them and where a `stride` above one thins them. Such a call reads `use_random_window_offset`, so it gives no warning about it and accepts a grid over it. A call without a network names the setting in one warning where nothing reads it.
4. `warn_padded_times` of `analysis/report.py` reads the estimator of every configuration.
5. `unread_checks` of `data/check.py` says which settings of the data check a call reads for none of its signals and why. The warning about settings without an effect names them. It names the two other thresholds as well.
6. The record has the keys `channel_transform` and `time_transform`.

**Tests.** The step adds 323 cases in two files. 196 of them fail on the code before the step. The new file `tests/test_messages_without_a_network.py` has 101 cases (90 fail before the step). It reads every message of six kinds of signal in four kinds of call with three estimators and compares the warnings with the estimates that they are about. `tests/test_settings_not_read.py` gains 222 cases (106 fail before the step). They set each threshold of the data check to a low and to a high value in 13 calls, with and without a transform. The call either says something else at the two values or names the threshold. The other cases pass before the step as well, because they test what the step keeps. `tests/test_grid_contract.py` lists `warn_error_amplification_above` among the settings that no grid of `nmi.mi` varies. Five tests follow the new texts and names. Two cases of `tests/test_one_recording_under_a_lag.py` used KSG for a warning about networks. They train a network after the step.

**Pages.** `reference/MESSAGES.md`, `reference/PARAMETERS.md` and `reference/USING.md` say which estimator reads each threshold and which call gives each warning. `reference/PARAMETERS.md` said that the check of the scale "applies to the rows that a spike-time or categorical processor builds". The code checks the rows of a spike signal only. `reference/TESTING.md` lists the new file.

**Numbers.** No estimate changes. The keys of `result.settings['preprocessing']` change. A grid over `use_random_window_offset` runs in a function over time with a `stride` above one and an estimator without a network. A grid over `warn_error_amplification_above` in a quantity of one term stops, and so does one over `warn_first_layer_parameters_above` under the concat critic. Both had run every configuration to the same result.

**Done when.** No message of a call with KSG or the Gaussian estimator describes an encoder or a network. Each threshold that a call sets is read or named.

**As executed.** The session wrote the step in a separate copy of the repository while an agent wrote the step F-91. It then put the step on top of F-91. The kept script `established/audit_before_release_probes/what_a_call_without_a_network_says.py` measures the estimates of item 2 and prints what the calls say. Its docstring contains the output before and after the step.

Items 1 and 2. The script gives the first signal eight properties and runs `nmi.mi` with KSG, with KSG under `gaussianize=False` and with the Gaussian estimator. Each of the 24 calls had 3 to 5 sentences about an encoder or a network before the step. None has one after it. The means over five seeds of 2000 rows show which warnings are right. An offset of 1e7 lowers every estimate (0.9221 to 0.8312 bits for KSG and 0.9104 to 0.8524 bits for the Gaussian estimator). Three quiet channels of noise lower the estimate of KSG from 0.9221 to 0.8177 bits. The estimate of the Gaussian estimator is 0.9116 bits with them.

Item 5. The session recorded which settings the calls read, with a tracer on `defaults.setting`, for about twenty calls. Apart from the settings of the data check, the two thresholds of item 5 were the only ones that a call neither read nor named. `check_first_rows` is always read, because the line about the rows gives the scale of the rows from it.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. A call with a network and an estimator without one in its grid has the messages of the network. The other checks of a call judge every configuration of a grid and speak when one of them reads the setting.
2. The reason for a threshold stands in parentheses behind its name, as the reason for every other setting of this warning does.
3. A grid over one of the two thresholds of item 5 stops where no configuration reads it. The two thresholds of the ceiling have the same rule since the step F-83.
4. The text for KSG under channel scales that spread widely keeps the two cases of the text for a network. It advises to leave out a quiet channel, because KSG has no setting that keeps the relative scales.

*Checks.* The 323 cases pass. The whole suite passes with 5994 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-95

The step found the entries R223 to R228 and repairs them.

R223. *A call without a network describes encoders and networks.* `nmi.mi(x, y, estimator=nmi.Estimator('ksg'), verbose=True)` logs "`x`: 2 channels, scale 1.12 to 1.13, centred and scaled channel by channel by its encoder". Item 1 of the step repairs it.

R224. *The data check gives a call with KSG or the Gaussian estimator the warnings of a network.* It warns about properties that leave the estimate as it is, and its reasons are those of a network. Item 2 of the step repairs it.

R225. *`use_random_window_offset` decides the number of rows of a quantity over time with a `stride` above one, and the call says that it has no effect.* This happens with an estimator without a network. Item 3 of the step repairs it.

R226. *The warning about the covariance of padded spike times reads the base configuration of a grid alone.* Item 4 of the step repairs it.

R227. *A call does not name a threshold that it does not read.* The rule is principle 3, as in R6. Item 5 of the step repairs it.

R228. *`result.settings['preprocessing']` records the two transforms as `channel` and `time`.* The settings have been `channel_transform` and `time_transform` since the renaming of Part 2. Item 6 of the step repairs it.

### F-96 The library refuses a grid over a setting of a record that no configuration reads, reads the pauses of a signal that has time stamps and a sample rate, says where it has the names of the augmentations and of the transforms and gives its own reason for each signal that it cannot read

**Why.** The review of the step F-91 found the entries R215 to R220. The session found the entry R229 while it repaired R220. The entries are about settings, names and signals that a call does not read. The record of a signal is the object that describes it, such as `nmi.Continuous(x, timestamps=t)`. The seven items below keep their numbers through every paragraph of this step.

1. *A grid over a setting of a record that no configuration reads returned one estimate under several labels (R215).* `nmi.mi(nmi.Continuous(x), nmi.Continuous(y), window_size=1, sweep_grid={'gap_factor': [1.5, 5.5]})` on 400 samples returned 1.047784 bits twice under KSG. The records have no time stamps, so nothing reads `gap_factor`. A grid over a setting of a group that nothing reads stops with the reason.
2. *A window crossed a pause of a signal that has time stamps and a `sample_rate` (R216).* A signal of 400 samples at 100 Hz has one pause of 1.4 periods. With `nmi.Continuous(x, timestamps=t, gap_factor=1.2)` and windows of 5 samples, `create_dataset` kept 78 of 79 windows. With `sample_rate=100` in the same record it kept all 79. The call said that the time stamps "of every signal lie on one regular clock", although these time stamps do not. The warning about an irregular first interval did not come beside a `sample_rate` unless a sample was missing. It then called the period of the rate "the mean of the intervals of one period". Without a `sample_rate` the warning came once for each part of a call. `nmi.mi` with two lags therefore ended with the note that the warning "was raised 2 times in this call and shown once". `nmi.dimensionality(x)` named a signal `y`.
3. *A refusal did not say where the library has the name of an augmentation or of an argument of a transform (R217).* `nmi.mi(x, y, std=0.5)` stopped with "No other part of the library has it." The augmentation `gaussian_noise` has the setting `std`. `nmi.mi(x, y, n_components=1)` stopped with the same sentence, although `nmi.transforms.PCA` takes `n_components`. `nmi.Training(gaussian_noise={'std': 0.1})` stopped with "Did you mean `gaussianize`?"
4. *A message wrote the address of a function in the memory (R218).* A function of the caller for `interpolation_method` that returns an array of another shape stopped with "nmi.Continuous(interpolation_method=<function mine at 0x...>) of the signal `x` returned an array of shape (3,)." The text of the record, a warning and a line of the log wrote the address as well.
5. *`build_offset_arrays()` stopped with an error of Python for signals without names (R219).* `build_offset_arrays([x, y], spec)` stopped with "AttributeError: 'list' object has no attribute 'items'". `nmi.custom_quantity([x, y], spec)` says that it takes a dict of the signals by name.
6. *A list of parts with different shapes stopped with an error of numpy (R220).* `nmi.mi([np.zeros((400, 2)), np.zeros((400, 1))], y)` stopped with "setting an array element with a sequence. The requested array has an inhomogeneous shape after 2 dimensions." `create_dataset`, `build_offset_arrays` and a function over time did the same.
7. *A list of text labels was called a list of arrays (R229).* The labels are the words "left", "up" and "down". `nmi.mi(nmi.Categorical(words.tolist()), nmi.Continuous(y), window_size=5)` stopped with "The data of nmi.Categorical() of `x` is a list of arrays of different lengths, so it has no samples." A text has a length, so the check counted each word as an array. The array of the same words stops the call with "`x` must contain numeric data and holds type <U4." `create_dataset(nmi.Categorical(words), window_size=5)` returns the 79 windows of this array. `create_dataset` refused the list.

**Rule.** For item 1, `reference/USING.md:706` says "The grid refuses four kinds of key, because each would run the same call under different labels:". The list under this sentence names "a setting that nothing in the call reads". `reference/MESSAGES.md:311` says "A `sweep_grid` over a setting that no configuration reads is refused before any work, because every configuration would give the same result." For item 2, `reference/PARAMETERS.md:62` says of `gap_factor` "A pause between two samples longer than this many periods is a hole. No reading crosses a hole." Item 11 of the step W-13 (`plan/part2/4_data_training.md:607`) says "Make the check of the route read the time stamps of a stream that has them. A stream whose time stamps contain a hole takes the grid route." `reference/PARAMETERS.md:61` says "The call warns when the first interval of the time stamps differs from the median interval by more than this fraction of the median interval." None of these sentences makes an exception for a signal with a `sample_rate`. For item 3, `reference/MESSAGES.md:375` says of the refusal of a name "The message says where the library has the name, with the form to write". For the items 4 to 7, principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs, in the names of the finished library." For item 7, rule 6 of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault." A record reads a list of numbers as the array of its values.

**Change.**

1. `_reasons_unread` of `data/plan.py` gives the reason why the rows of a call do not read a setting of a record. The warning about a fixed setting and the refusal of a key of the grid take their sentences from it. The call refuses the key before it cuts a row. It accepts a key that one signal reads in one configuration. The warning about `drop_empty_windows=True` in a function over time had a text and a place of its own. The common warning about unread settings names this setting after the step, because each concept has one home (principle 1).
2. `stream_period` of `data/grid.py` compares the pauses of a signal that has a `sample_rate` with the `gap_factor` of its record when the factor is below 1.5. The windows are cut by sample number only when no pause is longer. `warn_first_interval` of `data/plan.py` checks the first interval of each signal once for the whole call, with and without a `sample_rate`. The check comes before the rows are built, because a wrong time stamp can leave a call without a row. The warning gives the period that the windows read. It says whether this period is the one of the `sample_rate` or the mean of the intervals of one period.
3. `neural_mi/places.py` is the register of the names of the library. It has the augmentations with their settings and the transforms with their arguments after the step. The refusal of a setting that another augmentation has takes its hint from the register as well. The hint starts with the keyword of the call, as in `training=nmi.Training(...)`.
4. `as_written` of `messages.py` writes a function or a class by its name in a message that repeats the call.
5. `custom_quantity` and `build_offset_arrays` read their signals through `signals_by_name` of `data/offsets.py`.
6. `refuse_uneven_parts` of `data/plan.py` refuses the list and names the shapes of two of its parts. The refusal of a record names them as well.
7. The check on arrays of different lengths does not count a text as an array.

**Tests.** The step adds 139 cases in three files. 114 of them fail on the code before the step. `tests/test_messages_of_the_data.py` gains 93 cases (81 fail before the step). `tests/test_settings_not_read.py` gains 40 cases (32 fail before the step). `tests/test_recorded_samples.py` gains 6 cases (1 fails before the step). The other cases pass before the step as well, because they test what the step keeps, such as a grid over a setting that one configuration reads. Eight existing tests in five files follow the new texts and the new place of the check of the first interval. `tests/test_safety.py` imported `Rigorous` twice. It imports the class once after the step.

**Pages.** `reference/MESSAGES.md` says that a grid over an unread setting of a record is refused with the reason of the warning. It says when the two settings of the time stamps do not apply. The entry on the first interval says that the warning comes once for each signal and which period it gives. The separate entry on `drop_empty_windows=True` is gone. Its content is in the entry on the settings of a record. The part on names says that a message names the augmentations and the arguments of the transforms. `reference/PARAMETERS.md` said at `warn_period_deviation_above` that the period of a signal is the mean of its intervals "either way". It gives the period of a signal with a `sample_rate` after the step. `reference/USING.md` names `gap_factor` as an example of a key that the grid refuses. `reference/TESTING.md` describes the new cases.

**Numbers.** An estimate changes only for a signal that has time stamps, a `sample_rate` and a `gap_factor` below 1.5. Such a call loses the windows that cross a pause longer than the factor. `nmi.mi` of two signals with the pause of item 2 returned 0.925297 bits under KSG. It returns 0.898556 bits after the step. The same call without the `sample_rate` returns this value before and after the step. A grid over a setting of a record that no configuration reads stops. `create_dataset` returns the rows of a list of text labels. The point 3 of the part "The points that wait for the owner" is about text labels in general. Both of its answers need this repair.

**Done when.** Each part of the kept script prints the refusal, the rows or the message that **Change** gives.

**As executed.** The kept script `established/audit_before_release_probes/settings_names_and_signals_that_a_call_cannot_read.py` prints the calls of **Why** before and after the step. Its docstring contains both outputs.

Item 1. The session ran a grid over two values of each setting of each record in `nmi.mi`, `nmi.transfer_entropy` and `nmi.active_information_storage` and compared it with two separate calls. Of the 1083 grids, 192 are refused, 444 return the estimates of the two calls and 447 stop as the two calls do. A grid is refused exactly where the separate calls name the setting as unread. Only `drop_empty_windows=False` is never named, because it describes what such a call does. The session ran 2180 more grids. Most of them have a fault, such as a value that the setting does not take. 93 of them give another answer after the step. 37 of these had run over a setting that nothing reads. The other 56 had stopped at a window or a lag that is too long beside such a setting. All 93 stop with the refusal of this step, because it comes before a row is cut.

Item 2. The session ran 1029 calls of 17 kinds on fifteen clocks with three values of `gap_factor`. 44 of them return something else after the step. Each of these has `gap_factor=1.2` beside a `sample_rate` and a pause or a first interval of 1.4 periods. The other calls differ at most in the warnings that **Change** names. The session also ran 43 calls that stop on signals with a first interval of 1.4 periods. Each of them stops with the same error before and after the step. 11 of them give the warning about the first interval only after the step. Six of these calls have a `sample_rate`. Three stop at the check of their encoder. Two are grids that count the rows of every configuration before any work.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. A grid with one value over a setting that nothing reads is refused. `sweep_grid={'hidden_dim': [8]}` beside the Gaussian estimator is refused as well.
2. The refusal comes before any work, as the refusal of a setting of a group does. It therefore comes before the message about a window or a lag that is too long.
3. The warning about the first interval comes once for a signal, as the warning about its unread settings does.
4. The arguments of a transform are in the register, because a call takes a transform as a setting of `nmi.Preprocessing`. The arguments of a generator are not, because no call takes a generator. `nmi.mi(x, y, snr=1)` therefore still stops with "No other part of the library has it."
5. An empty dict in `build_offset_arrays` stops with the text of `custom_quantity`.
6. The refusal of a list of parts with different shapes ends with the form of a signal, as the refusal of a signal of one axis does.

*Checks.* The 139 cases pass. The whole suite passes with 6132 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Both records of calls, the 1690 calls of the checks and the 142 calls of the wider record, return the same before and after the step.

### The findings of the step F-96

The step repairs the entries R215 to R220 of the step F-91. The session found the entry R229 on the way. The step repairs it as well.

R229. *A list of text labels is called a list of arrays of different lengths.* The labels 'left', 'up' and 'down' in a list stop every call and `create_dataset` with a sentence about spike times. The array of the same labels gets the sentence about its type in a call. `create_dataset` cuts its windows. Item 7 of the step repairs it.

### F-97 The library names the estimate that an error stops, raises `nmi.InsufficientDataError` for too little data and raises `nmi.DataShapeError` for a signal whose shape it cannot read

**Why.** The session checked the whole library once more after the step F-96. It compared the class and the text of each refusal with the pages. A refusal is an exception that the library raises on purpose, with its reason. The comparison gave the entries R230 to R232. A search for residues of the development gave the entry R233. The four items below keep their numbers through every paragraph of this step.

1. *An error that stops one estimate of several did not say which estimate it stops (R230).* Two signals have 40 rows and three channels each. `nmi.mi(x, y, estimator=nmi.Estimator('gaussian'), rigorous=True)` stopped with "The Gaussian estimator needs more rows than the dimensions of a row. It got 6 rows of 6 dimensions". The 6 rows are those of one chunk of the rigorous correction. The message did not name the chunk or the setting `Rigorous(n_chunks=...)`. KSG and a network stopped in the same way. A grid over `window_size`, several lags, the pairs of `pairwise=True` and the terms of `conditional_mi` gave such messages as well.
2. *Most refusals for too little data raised a plain `ValueError` (R231).* `reference/USING.md` names `nmi.InsufficientDataError` for too little data. Only the rigorous correction raised it. A script that reads many recordings could therefore not tell a recording that is shorter than one window from a wrong setting. In the second part of the kept script, 18 of 19 calls with too little data raised a `ValueError`.
3. *The class of a refusal of a signal for its shape depended on the function and on the record (R232).* The same page names `nmi.DataShapeError` for such a refusal. `create_dataset` raised it for a list of two parts with different shapes and raised a `ValueError` for the same list in `nmi.Continuous(...)`. `ksg_mi` and `gaussian_mi` stopped with an error of numpy for this list and for two arguments with different numbers of rows. `nmi.extract_embeddings` stopped with an error of numpy for the list and with "IndexError: tuple index out of range" for a number or None. A number in place of a signal raised a `ValueError` in the direct calls of the estimators and a `TypeError` in `nmi.mi`. A text raised a `ValueError` in the direct calls, in `create_dataset` and in `build_offset_arrays`. It raised a `TypeError` in `nmi.mi`.
4. *Four places were residues (R233).* The docstrings of two tests named the file `CLAUDE.md`. The docstring of the warning about small chunks contained the fragment "Not a gate." The plan of the rows checked whether any window is left, although the class that cuts the windows refuses this case itself.

**Rule.** For item 1, principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs, in the names of the finished library." `reference/MESSAGES.md:94` says of a network that fails to train "The warning names the network by the labels that tell it apart within the call, such as its values of the grid and its repeat, and gives the cause." For the items 2 and 3, `reference/USING.md:1029` says "The library's own exceptions derive from `nmi.NeuralMIError`: `nmi.DataShapeError` for a shape that a processor cannot read, `nmi.InsufficientDataError` for too little data for the request, and `nmi.TrainingError` for a training run that failed." For the items 1 and 3, rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault." For item 4, the step F-01 (`plan/part2/6_audit_fixes.md:676`) says of the files that `main` does not have "A reader of `main` cannot open what they point to." `CLAUDE.md` is one of these files. The owner decided on 10 Dec 2026 "The library has no dead code and no residue" (`6_audit_fixes.md:150`).

**Change.**

1. `run_training_task` of `analysis/task.py` puts "The estimate of ... cannot be made." with the labels of the estimate in front of the message of a `ValueError`. The labels are those that the warning about a failed network gives. The message of a chunk ends with "Smaller values of Rigorous(n_chunks=...) give each chunk more rows." The class of the error stays. A call of one estimate keeps its message, because it has no label.
2. A refusal for too little data raises `nmi.InsufficientDataError`. The class is a `ValueError` as well, as `nmi.DataShapeError` is. A script that catches a `ValueError` therefore still works.
3. A refusal of a signal for its shape raises `nmi.DataShapeError`. This includes the refusals of a record, of a direct call of an estimator and of `nmi.extract_embeddings`. The functions `uneven_shapes` and `refuse_uneven_parts` moved from `data/plan.py` to `data/arrays.py`, so that a direct call can read them. A direct call and `nmi.extract_embeddings` refuse a value without rows through one function, `refuse_no_rows` of `data/arrays.py`. A direct call compares the numbers of rows of its arguments as well. A number, None and a text in place of a signal raise a `TypeError` in every function.
4. The two docstrings of the tests give their reason without the name of the file. `tests/test_docs_drift.py` searches the files that a user receives for the names `CLAUDE.md` and `IDEAS.md`. The docstring of the warning has full sentences. The second check of the plan is gone.

**Tests.** The step adds 81 cases in four files. `tests/test_messages_of_the_data.py` gains 39 cases, `tests/test_safety.py` and `tests/test_embedding_extraction.py` gain 15 each and `tests/test_forms_of_the_numbers.py` gains 12. In the last file 32 cases with the class of each error take the place of 20 cases without it. 93 of the 101 new cases fail on the code before the step. The other eight test what the step keeps, such as the class of a refusal for another reason. 40 existing cases in five files follow the new classes and texts. They fail on the code before the step as well.

**Pages.** `reference/USING.md` says that the message of an exception starts with the labels of the estimate that it stops. It says that the two classes are a `ValueError` as well and gives a use of `nmi.InsufficientDataError`. `reference/TESTING.md` describes the new cases in the rows of the four files. `reference/MESSAGES.md` lists the warnings, so the step changes no entry of it.

**Numbers.** No number changes.

**Done when.** Each part of the kept script prints the message or the class that **Change** gives.

**As executed.** The kept script `established/audit_before_release_probes/the_class_and_the_labels_of_an_error.py` runs the calls of **Why** before and after the step. Its docstring contains both outputs. Its fifth part gives the numbers of the entry R234.

After the step the package has 229 places that raise a `ValueError` or one of its two classes. 21 of them raise `nmi.InsufficientDataError` and 18 raise `nmi.DataShapeError`. Before the step these were 3 and 7 places. The session read the reason of each of the other 190 places. It also gave 17 kinds of values to nine calls of `ksg_mi`, `gaussian_mi`, `create_dataset`, `build_offset_arrays`, `nmi.mi` and `nmi.transfer_entropy`. 59 of the 153 answers differ after the step. It gave 30 kinds of values to `nmi.extract_embeddings` as X and as Y of two networks. 94 of these 120 answers differ after the step. Each difference is another class or another text of a refusal. No call that ran stops. No call that stopped runs. The call of item 1 gives the same message with one worker and with two.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. A refusal for another reason stays a plain `ValueError`. Examples are a value that is NaN, a list of lags without a lag, `nmi.Continuous(None)` and rows built already beside a signal that a window cuts.
2. A refusal that a setting causes stays a `ValueError` too, because another value of the setting runs. Examples are `pairwise=True` on a signal of one channel, `Model(encoder='cnn2d')` on rows that are no images and gaps of the blocked split that leave no training row. Such a gap is a share of its block, so more rows do not help.
3. An array without a channel gets the class for too little data. Its message says "holds no data", as that of an array without a row does.
4. A number or a text inside a record gets `nmi.DataShapeError`, because the message of the record gives its shape `()`.

*Checks.* The 81 cases pass. The whole suite passes with 6213 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. 161 of the recorded calls return something else. Each of them is a refusal of a call with few rows whose class changed from `ValueError` to `InsufficientDataError`. In 62 of them the text also starts with "The estimate of term='...' cannot be made." The 142 calls of the wider record return the same as before the step.

### The findings of the step F-97

The session found the entries R230 to R234. The step repairs the entries R230 to R233. The entry R234 waits for the owner.

R230. *An error that stops one estimate of several does not say which estimate it stops.* Item 1 of the step gives the measured call. The step F-86 had changed the same message from "The call gives 1 rows" to "It got 1 row" (R184). The message then said nothing wrong about the call, but it still did not name the chunk.

R231. *Most refusals for too little data raise a plain `ValueError`.* The step F-86 gave `nmi.InsufficientDataError` to a rigorous call with more chunks than rows (R178). Item 2 of the step gives it to the other refusals.

R232. *The class of a refusal of a signal for its shape depends on the function and on the record.* The step F-96 gave a list of parts with different shapes the common message in every function but the direct calls of the estimators (R220). Item 3 of the step includes these calls.

R233. *Two tests name a file that a user does not receive, one docstring contains a fragment and one check has no effect.* Item 4 of the step repairs the four places.

R234. *A chunk that is too small for KSG or for the Gaussian estimator stops the whole rigorous call.* The point 36 of the part "The points that wait for the owner" gives the two answers with the measured calls.

### F-98 The library trains on rows that lie on the GPU of a Mac, goes on with a call when one of its networks diverges, names the signal whose pause covers the time that the signals share, refuses an integer label above the largest code and removes the branches that no call reaches

**Why.** The session recorded which lines of the package the suite runs. 404 of its 16028 lines did not run. The session read each of these lines and tried to reach it with calls of the public functions. A line that no call reaches is a residue (item 2). A line that a call reaches is behaviour without a test (item 7). Some of the calls stopped with an error of torch or of Python, gave a wrong reason or returned a wrong number. They are the items 1, 3 to 6, 8 and 9. The nine items below keep their numbers through every paragraph of this step.

1. *A training on rows that lie on the GPU of a Mac stopped (R235).* `nmi.mi(x, y, device='mps', training=nmi.Training(dataset_device='auto'))` stopped with "TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64." The value `'auto'` puts the rows on the device that trains. The scaling of the input computes its statistics in double precision. The GPU of a Mac has no double precision. The session ran 100 kinds of call on this GPU. All of them ran with their rows on the CPU. 99 of them stopped with their rows on the GPU.
2. *The package had branches that no call reaches (R236).* The table gives each of them with the reason. A rung is the estimate on one chunk of the rigorous correction.

   | File | What was there | Why no call reaches it |
   |---|---|---|
   | `analysis/ladder.py` | The search for the linear region stopped below three rungs. A line through fewer than two rungs was refused. The fit then used every value of gamma and warned "the linear region is too small after pruning". The fit had a case without the threshold of the ceiling | The fit refuses a ladder with fewer than two values of gamma before the search. The search keeps at least two values, and each value has a rung. The caller passes the threshold |
   | `analysis/permutation.py` | A second refusal of a circular shift without room. The cases of spike trains without a duration and of a raw signal without a window | The call checks the room before the first trial. Every raw signal of a call has a window |
   | `analysis/task.py` | A refusal of the embeddings of a network without the rows of Y | Every analysis builds the rows of both sides before it trains |
   | `analysis/estimate.py` | A refusal of a quantity of several terms when every network of one term failed | The refusal looked for results without the entry `train_mi`. The result of a network that failed has this entry with the value NaN |
   | `analysis/assemble.py`, `analysis/dimensionality.py`, `analysis/pairwise.py` and `analysis/report.py` | The cases of an empty table, of a fit without a task, of a signal without data and of a plan whose rows stay. A grid of one embedding size had a case of its own | The functions that call this code pass none of the four. The general formula gives the one size as well |
   | `data/plan.py` | The refusals of an unknown kind of signal, of a plan without a signal and of a chunk whose rows are not consecutive. The cases of a plan without a window in `offsets`, of a stored identity in `geometry`, of a tuple in `_take_rows` and of a grid without a window in two messages | The record gives the kind. Every function passes a signal. The code that cuts a raw signal passes consecutive rows. A grid without a window is refused before the messages |
   | `data/grid.py` | The cases of no period in `common_period` and of no unit in `offsets_inside`. The length of a `WindowManager` | The callers check both first. No code reads the length |
   | `data/offsets.py` | A refusal of labels in the rows of a function over time | The function refuses a categorical signal before it builds the rows |
   | `data/processors/` | The base class `Dataset` of torch with its two methods. The checks for a class whose windows are not set. The period that `sinc` measured itself. The refusal of a time without 16 samples on each side in `sinc`. The conversions of a list and of a signal of one axis | No code reads the two methods. The windows are set before the checks. The dataset gives `sinc` the period and calls it only where 16 samples lie on each side. A signal arrives with an axis of channels |
   | `data/rows.py` | The check of the step and of the span of a row. The function `row_identity` with the case of rows without an identity | The settings are checked first. Every plan gives its rows an identity |
   | `data/shifters.py` | The random shift of `WindowShifter` and its property `moves`. The refusal of a plan without a signal. The case of a signal of one axis | `BundleShifter` draws one shift for all the signals of a call. Every function passes a signal, and a signal arrives with an axis of channels |
   | `estimators/ksg.py` | A loop that repeated the search for the neighbours with more rows | The first search reads `k + 1 + 2 * exclude` rows. At most `1 + 2 * exclude` of them are left out, so `k` remain |
   | `models/critics.py` and `models/decoders.py` | The cases of an unknown critic, of a critic without embeddings and of an unknown activation of the output of a decoder | The settings are checked first |
   | `models/io.py` | The cases of a network without a path | A task saves a network only when the call gives a path |
   | `places.py` | The search for a name that only a grid takes and its sentence in the message about a misplaced name | Every key of `sweep_grid` is an argument of a function or a setting as well |
   | `training/` | The cases of no rows, of a step of 0 and of `embedding_whitening_method=None` | A call without a training row or a held-out row stops before the training. The step is positive. A setting that is None takes its default |
   | `validation.py` | A second check of the type of a signal. The refusals of the shape of a record and of spike trains. The refusal "Unknown parameters". The case of an unknown encoder | `check_signal` refuses the type first. A record checks its own data. A group of settings refuses an unknown name. The value of `encoder` is checked first |
   | `visualize/` | The labels of a heatmap that has none. A text of `animate()` for networks that belong to no term and to no chunk. The case of tracked embeddings without an epoch | Every figure gives the labels. The networks of one repeat are those of its terms or of its chunks. `animate()` draws the panel of the embeddings only for a recording |

3. *Two inputs stopped with an error of Python about something else (R237).* A whole number beyond the range of a float, such as `10 ** 400`, stopped a call with "OverflowError: int too large to convert to float". `Model(custom_critic=dict)` stopped with "ValueError: no signature found for builtin type <class 'dict'>".
4. *A signal without a sample in the time that the signals share stopped a call with an error of Python or with a wrong reason (R238).* The signal `a` has samples at the times 0 to 20 and 100 to 120. The signal `b` has samples at the times 40 to 60. `nmi.transfer_entropy(source=b, target=a, history_window=2)` stopped with "TypeError: unsupported operand type(s) for /: 'NoneType' and 'int'". `nmi.mi(a, b, window_size=5)` said "The signals share no stretch of time. The latest of their starts is 100. The earliest of their ends is 61." The signals share the time from 40 to 61. A `custom_quantity` with such a signal stopped as well, although no group of its spec read the signal.
5. *Some forms of a signal stopped on one path of the library and ran on another (R239).* A tensor of whole numbers without a sign of 16, 32 or 64 bits ran as rows. It stopped with a window, in a record and in a function over time. `create_dataset` read a table of pandas, a tuple of rows and a memory view in a record whose time stamps lie on a regular clock. It stopped with an error of Python when the record had an interpolation or when its time stamps lay on no regular clock.
6. *An integer label above 2147483647 read as another label (R240).* The code of a category is a whole number of 32 bits. The label 2 ** 32 became the code 0 without a message. In the kept script the labels 0, 1 and 2 give 0.8375 bits. The labels 0, 1 and 2 ** 32 gave 0.4643 bits, because two of the three categories had become one. The same labels as floats gave 0.8375 bits. The float label 1e300 was refused as infinite, although the rows contain the code of a label and not its value.
7. *Some tests could not fail and some behaviour had no test (R241).* An assertion that a text is absent cannot fail when the library never writes the text. 13 test files had such an assertion. One test asserted that a warning does not come, and the library has no such warning. Two tests forced the shift of the windows through a method that no call used, so their windows did not shift as the tests said. The suite never ran the decoder of the encoder `'lru'`, a frozen encoder in a term of a difference or the rotation of the tracked embeddings with one matrix for each epoch.
8. *A network that diverged stopped the whole call (R243).* The weights of a network overflow under a learning rate that is too large. Its embeddings are NaN from then on. The library takes a singular value decomposition of the embeddings for the participation ratios and for the rotated embeddings. numpy stops at a matrix with NaN. The call `nmi.mi(x, y, sweep_grid={'learning_rate': [0.001, 1e30]})` returned the estimate of the first network and recorded the second one as failed. The same call with `output=nmi.Output(track_embedding_spectrum=True)` stopped with "LinAlgError: The estimate of learning_rate=1e+30 cannot be made. SVD did not converge". A call without a setting of `Output` stopped in the same way when its network diverged at a late epoch. The library takes the decomposition of the network of the chosen epoch in every call. The held-out value of this epoch can be finite while the embedding of a training row is NaN.
9. *The figures of a result with such a network stopped with an error of Python or of another package (R244).* `result.plot()` of three repeats stopped with "TypeError: 'float' object is not iterable" when one of the three networks had failed. `result.animate(repeat_id=0)` of the network that had failed stopped with the same error. An epoch with NaN among the tracked embeddings stopped `result.animate()` with an error of scikit-learn or of matplotlib. `result.plot()` of `dimensionality()` stopped with "ValueError: Data cannot be log-scaled because all values are <= 0." when every network had failed. Two reasons that `animate()` gave were wrong. For a rigorous conditional MI it named the column `test_mi_history` of `result.details[config_id]['trainings']`. This table has no such column, because a rung of a difference keeps the combined value alone. For `coding_precision()` it said "A call records the curve of each network that it trains." The result of this function has no curve.

**Rule.** For item 1, `reference/PARAMETERS.md:189` says of `dataset_device` "`'auto'` puts them on the compute device." For item 2, the owner decided on 10 Dec 2026 "The library has no dead code and no residue" (`6_audit_fixes.md:150`). For the items 3 and 4, principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs, in the names of the finished library." For item 4, `reference/USING.md:394` says "The grid starts at the latest start among the signals and ends at the earliest end." For item 5, `reference/USING.md:362` says that the samples of a signal "can be numbers of any real type and of any layout in memory". For the items 1 and 5, rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault." For item 6, `reference/USING.md:360` says "Categorical labels of an integer type are used as they are". The first decision of `CLAUDE.md` says "The library refuses only what it cannot do. The message of a refusal gives the reason." For item 7, the first item of the step F-17 names the tests that cannot fail (`6_audit_fixes.md:1330`). `HANDOVER.md` says "A test is removed only together with the thing that it tests." For item 8, `reference/PARAMETERS.md:177` says of a network that stays at NaN "The result then records the network as failed. The call goes on with its other networks." For item 9, `reference/USING.md:1002` says that `result.plot()` draws "the held-out MI against epoch for `estimate`" and "MI against embedding size for `dimensionality`". Line 1006 of the same page says that `result.animate(output_path='training.gif')` "animates the recorded training of one network". The two wrong reasons go against principle 5.

**Change.**

1. The scaling of the input computes the statistics of rows that lie on the GPU of a Mac on the CPU, in double precision as on every other device. The rows stay on the GPU.
2. The branches of the table are gone. A docstring that described such a case follows.
3. A whole number beyond the range of a float gets the refusal of a value that is no number. A critic whose signature Python cannot read is called without arguments. The call then gives the reason of the library or of the critic itself.
4. The plan of the windows compares the starts and the ends of the signals before it moves the start of the grid to a sample. A signal without a sample in the shared time stops the call with "The signal `x` has no sample in the stretch of time that every signal covers, from 40 to 61. The first window starts at a sample of this signal, so the call has no window." A quantity over time says "row" in place of "window". The checks and the preprocessing leave out a signal when none of its rows has a sample. A row of the quantity that reads this signal then gives the reason. The refusal of a stretch of time that is shorter than one window gives the earliest start of a window and the end of the stretch.
5. The processor of a continuous signal converts its data with `as_array`, as the other paths do. The second check of the type of a signal is gone (item 2).
6. An integer label above 2147483647 is refused as a negative one is. The message gives the largest label. The check for values that are infinite reads a label in 64 bits. A whole number beyond this range counts as a label as well.
7. An assertion of the 13 files reads the text that the library writes, or it is gone. The two tests force the shift through the method that a call uses and assert that the shift was drawn. Names and docstrings that told of an earlier library describe what their tests do. The behaviour of item 7 has tests.
8. Embeddings that are not all finite have a decomposition of NaN. Their participation ratios are NaN. The estimate of such a network was NaN before the step and stays so.
9. The figure of the training curves leaves out a repeat whose network failed to train. `animate()` refuses such a network with "The network failed to train, so animate() has no training curve to draw." and with the reason of the failure. It draws a network with an epoch whose value is NaN or infinite. The curves have a gap at this epoch. The panels of the spectrum and of the embeddings are empty there. The figure of `dimensionality()` has empty axes when every network failed, as a figure over a swept key has. `animate()` names the table of the networks only when this table has their curves. A network without recorded embeddings gets none of another network.

**Tests.** The step adds 169 cases in sixteen files. 90 of them fail on the code before the step. The other 79 test what the step keeps. 47 of these 79 are tests of the behaviour that had no test (item 7). They are the decoder of each encoder, the learning of each decoder, the warning about a weight of the reconstruction of 1 or more, the embedding of an input of zeros under `use_bias=False` for seven encoders and three norm layers, the frozen encoder of a conditional MI, the rotation of the tracked embeddings and the warning about a `test_eval_rows` above the held-out rows. 14 of the 79 test the keys of `sweep_grid`, each of them for one function. Every key of a grid is a name of another place of the library as well. One case tests that a conditional MI whose networks all failed returns a result without a value. In `tests/test_decoders.py` and `tests/test_factory.py` 29 of the new cases take the place of seven cases. Seven tests of the code of item 2 are gone with this code. The test of the warning that the library does not have is gone as well.

**Pages.** `reference/USING.md` gives the largest integer label. It said that the MLP uses an RMS normalisation under `use_bias=False`. It says after the step that the norm layers of `Model(norm_layer=...)` are RMS normalisations, because this is so for every encoder. `reference/PARAMETERS.md` says of a label of another type that a line of the log tells about its code. It had said that a warning comes. It says of `track_embedding_spectrum` that an epoch whose embeddings are not all finite records NaN. `reference/USING.md` says what `result.plot()` and `result.animate()` draw for a network that failed to train and for an epoch at NaN. `reference/MESSAGES.md` loses the entry about the linear region, and `reference/INTERNALS.md` loses the name of the function `row_identity`. `reference/TESTING.md` describes the new cases in the rows of fifteen files.

**Numbers.** A call with an integer label above 2147483647 stops. No other number changes.

**Done when.** The first seven parts of the kept script print what **Change** says.

**As executed.** The kept script `established/audit_before_release_probes/calls_to_lines_that_no_test_ran.py` runs the calls of the items 1, 3 to 6, 8 and 9 before and after the step. Its docstring contains both outputs. Its sixth part searches the linear region of 1800 ladders. The line of each ladder has at least two rungs. Its eighth part gives the numbers of the entry R242.

Item 1. The session ran the 100 kinds of call again after the step. All of them run with their rows on the GPU. They differ in the encoder, in the critic, in the decoder and in the settings of the network and of the training. In 22 further calls the rows came as tensors that lay on the GPU, as windows, through two workers, in a grid, from `create_dataset` or before a network was saved. 13 of them stopped before the step. All of them run after it and return the value of the call with its rows on the CPU to five decimals.

Item 2. The suite leaves 286 of the 15864 lines of the package after the step. The session also wrote 1468 calls that try to reach the lines that no test ran. It ran them before and after the step and recorded the lines that they ran. The suite and these calls together leave 124 lines. 71 of the 124 are in `parallel.py`. They run only in the process of a worker or of a script. The other 53 are code for CUDA and for a package that is not installed, the bodies of abstract methods and cases that these calls did not reach. The step keeps them.

89 of the 1468 calls return something else after the step. 78 of them are refusals that give the reason of item 4. Nine calls stopped with an error of torch or of Python. Five of them run after the step and four stop with a reason. The name of a file with the time of the call explains one difference. In the last one numpy gives its deprecation warning about time differences as labels twice in place of once.

Some branches ran in the suite only because a test calls an internal function. The session tried them with calls of the public functions. A branch that such a call reaches stays. A plain list of one axis reaches the case of one axis of the transforms, as in `nmi.transfer_entropy(source=x.tolist(), target=y.tolist(), history_window=2, preprocessing=nmi.Preprocessing(time_transform='ar'))`. `Rigorous(n_chunks=[1, 2], max_failed_fraction=0.9)` can leave a ladder of two rungs, so the diagnostics keep their case for fewer than three rungs. The refusals of an unknown quantity, of an unknown parameter of a quantity and of an unknown setting of a processor stay as well, because `reference/INTERNALS.md` describes how to add a quantity and a processor.

Item 4. The session gave five kinds of preprocessing and no preprocessing to each kind of call. The text is the same under each of them.

Item 8. The session ran 101 kinds of call with a learning rate that is 1e30 times larger from epoch 6 of 8 on. The calls record the spectrum and the embeddings of each epoch where their critic gives embeddings. 79 of them stopped before the step with "SVD did not converge". All of these 79 return a result after it. The other 22 do the same before and after the step.

Item 9. The session drew the figures and the first four frames of the animations of 19 results without a failed network before and after the step. The 131 pictures are the same.

*Stops that stay.* A sparse, a quantized and a `meta` tensor stop a call with an error of torch. A class for `Model(custom_encoder=...)` that returns another number of columns than `embedding_dim` stops a conditional MI, a call with `use_variational=True` and a call with `critic='hybrid'` with an error of torch. No written sentence covers these inputs.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. The statistics of rows on the GPU of a Mac come from the CPU in double precision. The other devices compute them in double precision too, so the call returns what it returns with its rows on the CPU.
2. An integer label above the largest code is refused and not numbered, because `reference/USING.md` says that integer labels are used as they are. A negative label is refused in the same way.
3. A signal that no group of a spec reads does not stop a `custom_quantity` when it has no sample in the shared time. The call checks the rows of the signals that a group reads.
4. A table, a tuple of rows and a memory view run in `create_dataset` and are refused by `nmi.mi`. The step does not change this difference. It is the point 35 of the part "The points that wait for the owner".
5. The participation ratios of a network that diverged are NaN and not 0. Every other value of such a network is NaN.
6. The figure of `dimensionality()` has empty axes when every network failed. A figure over a swept key, of pairs or of the terms of a difference has empty axes in the same case.

*Checks.* The 169 cases pass. The whole suite passes with 6366 tests and 2 skipped. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. None of the 1690 recorded calls and none of the 142 calls of the wider record returns something else than after the step F-97.

### The findings of the step F-98

The session found the entries R235 to R244. The step repairs all of them but R242. The entry R242 waits for the owner.

R235. *A training on rows that lie on the GPU of a Mac stops.* The line that computes the statistics came with the commit `f12755c`. The version on GitHub contains it. A call without `dataset_device` leaves its rows on the CPU and runs.

R236. *The package has branches that no call reaches.* The steps F-09 and F-93 had removed other code of this kind. They had searched for names that nothing reads. A branch inside a function that a call uses needs another search. The session recorded the lines that run.

R237. *Two inputs stop with an error of Python about something else.* Item 3 of the step gives them.

R238. *A signal without a sample in the time that the signals share stops a call with an error of Python or with a wrong reason.* Item 4 of the step gives the calls.

R239. *Some forms of a signal stop on one path of the library and run on another.* The step F-85 had given one form to every path (R193 to R195). Its cases had records on a regular clock and no tensor of whole numbers without a sign.

R240. *An integer label above 2147483647 reads as another label.* Item 6 of the step gives the measured call.

R241. *Some tests cannot fail and some behaviour has no test.* The step F-17 had repaired other tests of this kind.

R242. *Integer labels as an array of objects get other codes than the same labels as an array of integers, and rows that are wide by their labels give no warning.* The point 37 of the part "The points that wait for the owner" gives the two answers with the measured calls.

R243. *A network that diverges stops the whole call.* The version on GitHub stops in the same way. Item 8 of the step gives the calls. The tests of a network that fails did not record its embeddings.

R244. *The figures of a result with a network that diverged stop with an error of Python or of another package.* Item 9 of the step gives the calls.

### F-99 The library calls a setting of a decoder ignored only when no decoder reads it, gives the reason when an encoder or a decoder of images gets other rows, announces the number of networks that a transfer entropy in both directions trains with a permutation test, gives the reason of a repeat without a value and describes in its docstrings what the code does

**Why.** The session ran a critic of the caller with every setting of a decoder and an encoder of images in every function over time. Some of these calls gave a wrong warning or stopped with an error of torch. They are the items 1 to 3. Three readers compared the docstrings, the comments and the texts of the messages of the package with the code. They reported 64 places where the two disagree. The session checked each of them. The items 4 to 7 describe what it found. The seven items below keep their numbers through every paragraph of this step.

1. *A call with a critic of the caller said that its decoders are ignored (R245).* The library builds the decoders of `Model(use_decoder=True)` when `Model(custom_critic=...)` builds the critic. The decoders train together with the critic. The warning about settings without an effect still named `use_decoder` and every setting of a decoder. In the kept script, `reconstruction_weight=0.5` raises the loss of the reconstruction from 0.0028875 to 1.4436030. The warning called this setting ignored. A grid over such a setting stopped with "nothing in this call reads Model(hidden_dim=...)". A critic of the library without a hidden layer (`n_layers=0`) gave the same warning about `activation`, although its decoder reads this setting.
2. *A decoder of images stopped a call on other rows with an error of torch (R245).* A critic of the caller beside `use_decoder=True` and `encoder='cnn2d'` gets a decoder that rebuilds images. On rows of 16 columns the call stopped with "RuntimeError: The size of tensor a (16) must match the size of tensor b (128) at non-singleton dimension 1".
3. *An encoder of images stopped a function over time with an error of torch (R246).* The call `nmi.transfer_entropy(source=s, target=s, history_window=2, model=nmi.Model(encoder='cnn2d'))` stopped with "RuntimeError: Given groups=1, weight of size [64, 1, 3, 3], expected input[1, 128, 1, 2] to have 1 channels, but got 128 channels instead". The five other functions over time stopped in the same way. `nmi.mi` gives the reason when such an encoder gets rows that are no images.
4. *The announced number of networks was wrong in two cases (R247).* A trial of a permutation test estimates one direction of a transfer entropy. The count took two directions for each trial of `transfer_entropy(both_directions=True)`. With 2 permutations the log said "This call trains 12 networks." The call trained 8. The log also said "The test costs 2 times the call itself." The second case is `dimensionality()` with a list of `embedding_dims` and `reference_dim='auto'`. Such a call can fit its reference a second time at a larger dimension. The log gave the number without the second fit as an exact number.
5. *Six messages gave a wrong reason or a wrong place (R248).* The first is the warning about repeats without a value. It said that a term "came out negative on its training rows". It said so for a network that had failed to train as well. The second is the warning of `dimensionality()` about an encoder of its own for the second half of a recording. It came in `dimensionality(x, y)` as well, although the second side of this call is the signal `y`. The third is the message about a permutation test whose trials all failed. It sent the reader to the log, but the reason is in a warning. The fourth is the refusal of a grid over a setting of the data check. It said that the check runs once per call, but the check runs once for each preparation of the data. The fifth is the warning about `use_bias=False`. It named "biases in pretrained weights" for a network of torchvision that loads no weights. The sixth is the warning about a channel that is mostly one repeated value. It said that the padding of the rows of spikes stays at 0. This is so for spike times but not for counts, because counts are centred.
6. *The pages said without an exception that every score of a critic of the library starts at zero (R249).* With `use_variational=True` the training draws the embedding or the score around the mean that a network gives. The largest score of a separable critic before the training is 20.0957 in training and 0 in evaluation. It is 10.8197 and 0 for a concat critic. The hybrid critic scores 0 in both.
7. *Docstrings and comments disagreed with the code (R250).* Examples are a group of settings that a list left out, the signal that a function corrupts by default and the name of a file from which a check had moved. No call returns something else because of them.

**Rule.** For item 1, principle 3 of `plan/part2/README.md` says "A setting that is accepted is read. A setting that the chosen path does not read produces a warning that names it." `reference/MESSAGES.md:292` says "`use_decoder=True` uses the embeddings that the recipe gives through `get_embeddings`." For the items 2 and 3, the first decision of `CLAUDE.md` says "The message of a refusal gives the reason." For the items 2, 3 and 5, principle 5 says of a message "It says what the call received and what the library needs, in the names of the finished library." For item 3, rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` says "Where the other paths of the library follow a rule, the path that does not is a fault." For item 4, `reference/PARAMETERS.md:37` says of the number of networks "The log gives the number for every call." For the items 6 and 7, rule 8 of the part "How to write for Eslam" of `CLAUDE.md` says "Describe the current behaviour." `plan/part2/README.md:2058` says "The pages follow the code in the same commit."

**Change.**

1. Each class of a decoder declares the settings that it reads (`reads` in `models/decoders.py`). The warning about settings without an effect and the check of a grid read this declaration when `use_decoder=True`. A setting that no decoder reads is still named, such as `kernel_size` beside the decoder of an MLP. A setting of the decoders without a decoder is named with "(Model(use_decoder=True) only)".
2. The call checks the rows of each side against the decoder of the side as well. It stops before the training with "The decoder of Model(encoder='cnn2d') rebuilds images, rows of shape (samples, channels, height, width). The rows of `x` are of the shape (240, 16). Pass the images as they are, without a window, or choose an encoder for rows of their shape, such as Model(encoder='mlp')." The splits of an image into two triangles give their own reason for the decoder. `build_decoder` had a square layout for a call without the height and the width of the images. No call reaches it after the step, so it is gone.
3. The functions over time run this check as well. Such a call stops with "Model(encoder='cnn2d') reads images, rows of shape (samples, channels, height, width). transfer_entropy() builds the rows of `source` as windows of shape (samples, channels, window). Choose an encoder for rows of their shape, such as Model(encoder='mlp')."
4. The count takes one direction for each trial. The log says "Each permutation reruns the direction from `source` to `target`. The test costs 2 times the estimate of this direction." The number of `dimensionality()` is exact when the call gives both `embedding_dims` and `reference_dim`. The log says "at least" in every other call. The warning about many networks names the directions of a transfer entropy among the factors of the number.
5. The warning about repeats without a value says "because a term has no value" and gives the reason. The reason is a network that failed to train or two values of one network that contradict each other. It gives both when both came up, each with its terms and the number of their repeats. `dimensionality(x, y)` gives no warning about two halves. The four other messages say what the code does.
6. The pages and the docstrings say that the scores of the separable and concat critics are zero in evaluation only when `use_variational=True`.
7. The docstrings and the comments describe the code.

**Tests.** The step adds 46 cases in eight files. 40 of them fail on the code before the step. The other six test what the step keeps. They are the decoders of images on images, the refusal of a grid over a setting that no decoder reads, the count of the networks of a transfer entropy in one direction and the first scores of the three critics with `use_variational=True`. Ten earlier cases of `tests/test_modifiers.py` have another assertion. They test that the number of networks of `dimensionality()` is exact only when the call gives `reference_dim` and that a trial of a permutation test counts one direction. An earlier case of `tests/test_decoders.py` tests the refusal of a decoder beside the concat critic. It also tests that the call still names the encoder as ignored, because no decoder reads it. One test of `tests/test_decoders.py` is gone together with the square layout that it tested (item 2).

**Pages.** `reference/MESSAGES.md` says which settings the decoders beside a critic of the caller read. It gives the two reasons of a repeat without a value and the cost of a permutation test of one direction. The entry about the two halves of a recording says that it needs a call without a signal `y`. `reference/USING.md` says that the library builds the decoders beside a critic of the caller, that the decoder of `'cnn2d'` rebuilds images only and that a function over time refuses an encoder that reads images. `reference/USING.md` and `reference/THEORY.md` name a network that failed to train as a reason for a repeat without a value. `reference/USING.md` and `reference/PARAMETERS.md` give the exception of item 6. `reference/PARAMETERS.md` names the directions of a transfer entropy among the factors of the number of networks. `reference/TESTING.md` describes the new cases in the rows of seven files.

**Numbers.** No estimate changes.

**Done when.** The kept script prints what **Change** says.

**As executed.** The kept script `established/audit_before_release_probes/what_a_decoder_reads_and_the_networks_of_a_call.py` runs the calls of the items 1 to 6 before and after the step. Its docstring contains both outputs.

Items 1 to 3. The session ran a critic of the caller with 16 settings of a decoder or of an encoder. It also ran nine calls of the functions over time, each with six models. Every loss and every estimate that a call returned before the step is the same after it.

Item 4. The session compared the announced number with the number of the trained networks in 62 calls. They differ in the quantity, in the pairs, in the lags, in the grid, in the repeats, in the correction and in the permutations. The number was wrong in five calls before the step. It is right in all 62 after it.

Item 5. The networks of a conditional MI fail to train with `learning_rate=1e30`, so no repeat has a value. The warning says "The network of a term failed to train or gave no value (I(X,W;Y) in 2, I(W;Y) in 2)."

Item 7. The step repairs 60 of the 64 places. Two places describe the count of the point 11 of the part "The points that wait for the owner". One place describes the split of the point 7. The session measured the fault and a repair and added both to this point. The last one is a quick check in the docstring of `generate_spike_pair`. A reader wrote that the check gives one window fewer than it says. The session ran the check with two codings, three sizes, two windows and five seeds. It gives the number that it says in every call that the docstring writes. The reader had used the default moving windows.

*Points that the practice of the library settles.* Each of the points below follows what the library does in the same case elsewhere.

1. `dimensionality(x, y)` gives no warning about an encoder of its own for `y`, as `mi(x, y)` gives none.
2. The refusal in a function over time has the words of the refusal in `nmi.mi`. It leaves out the advice to pass the images without a window, because a function over time always builds windows.
3. The log says "at least" for `reference_dim='auto'`, as it does for `embedding_dims='auto'`.

*Checks.* The session ran the 1468 calls of the step F-98 again before and after the step. 76 of them differ. In 75 of them a refusal, a warning or a line of the log changes as **Change** says. One call returns the name of a file that contains the time of the call. No other value differs. The whole suite passes with 6411 passed and 2 skipped tests. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. None of these 1690 calls and none of the 142 calls of `established/wider_record_of_calls.py` returns something else than after the step F-98.

### The findings of the step F-99

The session and its readers found the entries R245 to R250. The step repairs all of them.

R245. *The settings of the decoders beside a critic of the caller are called ignored, and a decoder of images stops on other rows with an error of torch.* The check of the rows of each side covered the encoders of the library only. A critic of the caller has no such encoder, so no check read the rows of its decoders.

R246. *An encoder of images stops a function over time with an error of torch.* The check of the rows left out the functions over time.

R247. *The announced number of networks is wrong for a transfer entropy in both directions with a permutation test. It is called exact when `dimensionality()` can fit its reference twice.* Item 4 of the step gives the numbers.

R248. *Six messages give a wrong reason or a wrong place.* Item 5 of the step gives them.

R249. *The pages say without an exception that every score of a critic starts at zero.* Item 6 of the step gives the measured scores.

R250. *Docstrings and comments disagree with the code.* The readers compared the texts of the whole package with the code.

### F-100 The blocked split can hold out every row of the data, leaves a row between two blocks and says in the log when it holds out rows at random

**Why.** The default split holds out contiguous blocks of rows at random places. It had three faults.

1. *The last row was never held out when the blocks had one size (R83).* With 100 rows the split holds out five blocks of two rows. A block started at row 97 at the latest, counted from 0, so it ended at row 98. The first row was held out in 5.50% of 20000 splits and the last row in none. The free row at the end is needed only for a block that is one row longer than the others.
2. *Two blocks could touch each other when the blocks had two sizes (R83).* With 103 rows one of the five blocks has three rows. Two blocks touched in 4.4% of 20000 splits. The docstring of the function that drew the places said that no two blocks touch.
3. *The log named blocks for a split at random (R251).* The split holds out rows at random when its blocks have no room in the rows, and the call warns. The data check said "80 of them held out in 80 blocks of 1 row, with a gap of 0 rows on each side of each block." for such a call.

**Rule.** For the items 1 and 2, the owner chose the repair on 27 Dec 2026. The question described the two faults, gave the numbers of the table below and offered two answers. The first answer was "Repair the places. Every row can then be held out, and blocks never touch." The second answer left the places as they were. The owner wrote "A is good, repair". For a split whose blocks have no room, `reference/MESSAGES.md` says "The requested blocks do not fit the dataset, so the split fell back to a random split." For item 3, `reference/PARAMETERS.md` says "The data check gives the blocks and the gap in the log." A split at random has no blocks. Principle 1 of `plan/part2/README.md` says "Each concept is defined in one place, and every other place reads it from there."

**Change.**

1. The split draws for each block how many of the rows that are not held out lie before it. No two blocks draw the same number, so at least one such row lies between two blocks (`_block_starts` in `training/split.py`). A block can start at the first row and can end at the last one. The number of the blocks, their sizes and the gap on each side stay as they were.
2. The blocks have room when at least `k - 1` rows are not held out, for `k` blocks (`blocks_have_room`). The condition before the step asked for one free row for each block. It counted every block with the shorter of the two lengths.
3. The data check reads `blocks_have_room` as well. It says "80 of them held out at random." for a split whose blocks have no room.

**Tests.** The step adds 12 cases in two files. They test that every row can be held out, that the first and the last row are held out equally often, that the held-out rows form the blocks of the layout with the gap on each side and that the data check names a split at random. Two earlier tests have the condition of item 2 in place of the earlier one. Ten cases fail on the code before the step. The other new cases test what the step keeps, such as blocks of two sizes that reach the last row.

**Pages.** `reference/INTERNALS.md` says where the stretches of the default split can lie. `reference/MESSAGES.md` says how many rows the blocks need between them. `reference/PARAMETERS.md` says what the data check writes for a split at random. `reference/TESTING.md` describes the new cases.

**Numbers.** The estimate of a call that trains a network with a blocked split changes, because the call holds out other rows. The kept script `established/audit_before_release_probes/the_estimates_of_the_default_split_over_many_seeds.py` ran four default calls with 40 seeds each before and after the step. The table gives the mean of the estimates and their standard deviation between the seeds, in bits.

| Default call on | Exact value | Before the step | After the step | Calls that changed |
|---|---|---|---|---|
| rows as given | 2.000 | 2.001 ± 0.032 | 1.998 ± 0.029 | 35 of 40 |
| windows of 5 samples | 0.386 | 0.388 ± 0.060 | 0.386 ± 0.064 | 32 of 40 |
| spike trains in windows of 1 s | 1.152 | 1.133 ± 0.042 | 1.124 ± 0.054 | 37 of 40 |
| labels and a signal | 0.892 | 0.873 ± 0.012 | 0.874 ± 0.011 | 34 of 40 |

The means differ by 0.001 to 0.008 bits. Each difference is smaller than its standard error. The standard errors lie between 0.003 and 0.014 bits. The median change of a changed call is 0.0177, 0.0353, 0.0339 and 0.0090 bits. The median difference between two seeds of the code before the step is 0.0304, 0.0569, 0.0386 and 0.0114 bits. The step wrote the snapshot of the small calls again. 60 of its 66 cases changed. The six others train no network or split the rows at random.

**Done when.** The kept script `established/audit_before_release_probes/held_out_rows_of_the_blocked_split.py` finds no row that is never held out and no split whose blocks touch.

**As executed.** After the step the script finds the first of 100 rows held out in 5.46% and the last row in 5.76% of 20000 splits. The chance of each is 5 in 91, or 5.49%. No two blocks touch in the 140000 splits of its second part. The docstrings of both scripts contain the outputs before and after the step.

The condition of item 2 and the condition before the step differ only for calls that hold out more than half of their rows. The session compared the two for 2 to 400 rows, training shares of 0.1 to 0.4 and 1 to 100 blocks. In 741 combinations the blocks had room before the step and have none after it. Two of these blocks touched for each of 20 seeds before the step. After it such a call holds out rows at random and warns. The other direction exists as well. Five blocks of one row among 9 rows had no room before the step and have room after it.

*Points that the practice of the library settles.* A split whose blocks would touch gets the treatment of a split whose blocks have no room, because the owner's answer rules out blocks that touch.

*Checks.* The new split is the one that the session measured before the question. The two give the same rows for 4320 combinations of rows, share, blocks, gap and seed. The whole suite passes with 6423 passed and 2 skipped tests. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. 74 of these 1690 calls return another number than after the step F-99. Each of them trains a network with a blocked split. No call without a network, no split at random and none of the 142 calls of `established/wider_record_of_calls.py` changed.

### The findings of the step F-100

R251. *The data check names blocks for a split at random.* Item 3 of the step gives the example. The step repairs it.

### F-101 The warnings of the split about rows that share samples count with the largest move of the training rows

**Why.** With `Training(use_random_window_offset=True)`, the default, the training rows start a little later at each epoch. A training row then reaches further, so it can share samples with a held-out row after it. The two warnings of the split count these rows.

1. *The count took one step for the largest move (R179).* A signal that a window reads by its samples moves by whole samples below one step. Windows of one sample that start 5 samples apart move by up to 4 samples, so no window reaches the next one. `nmi.mi(x, y, window_size=1, step_size=5, split=nmi.Split(split_method='random'))` warned all the same that a held-out row "shares samples with the row before it when that row is in training". Windows of 6 samples with the same step share samples with 2 rows. The warning named 3. The blocked split without a gap asked for a gap of 2 rows where one row removes the overlap.
2. *The split had an argument that no call passed (R252).* `create_blocked_split` took `leak_check_label`, and the warning printed it in brackets. No caller gave it.

**Rule.** For item 1, the step F-21 of `6_audit_fixes.md` says of this warning "The count is arithmetic, and the audit was wrong to ask the owner for it." Its field **Done when** asks that the script "gives the same number for the warning and for the measurement." `reference/MESSAGES.md` says of the gap that the warning asks for "The value is the smallest whole number of rows that removes the overlap, as a fraction of a block." The paragraph "As executed" of F-21 describes the extra sample. Rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md` applies the sentence of the page in this case. The session told the owner on 27 Dec 2026 that this rule settles the point and that the plan lets the owner overrule it. For item 2, the owner decided on 10 Dec 2026 "The library has no dead code and no residue."

**Change.**

1. Each shifter gives its largest shift in the unit of the rows (`largest_shift` in `data/shifters.py`). This is the largest offset that the plan draws for signals read by their samples, the step for spike times and `stride - 1` for the rows that a stride thins. `split_rows` passes it to the two warnings, and the reach of a training row is its span plus this shift. The property takes the place of `moves`. That property only said whether the rows move.
2. The warnings say "A training row moves by up to 4 each epoch, so it reaches 9 from the start of its place." They said "A training row moves by less than one step each epoch, so it reaches 10 from the start of its place."
3. `leak_check_label` is gone.

**Tests.** The step adds 27 cases in four files. `tests/test_rows.py` compares the overlap that the warning gives with the largest overlap of the rows of a split, for rows that stay and for rows that move. `tests/test_training_of_a_network.py` counts the rows that share a sample with a held-out row at each shift of whole samples and compares them with the number that the warning names. It also reads the largest move in the warning of three calls: spike times, a signal with a sample rate and a transfer entropy with a stride. `tests/test_offsets_of_the_rows.py` compares the largest shift of each shifter with the largest of its draws. `tests/test_counts_of_the_messages.py` tests a shift that is shorter than the step. With the new tests 39 cases fail on the code before the step. That code has neither the property nor the argument, so some of the 39 fail for this reason alone. Ten of them read the warning of a public call.

**Pages.** `reference/MESSAGES.md` says in the entries of both warnings that the message gives the largest move and counts with it. `reference/INTERNALS.md` says how far each kind of signal moves and where the count comes from. `reference/USING.md` says that a row that moves reaches further by the distance of its move. `reference/TESTING.md` describes the new cases.

**Numbers.** No estimate changes. Fewer calls warn.

**Done when.** The kept script counts the same number of rows in the warnings and in the rows of each call.

**As executed.** The kept script `established/audit_before_release_probes/the_rows_that_share_samples_when_they_move.py` runs 31 calls on signals whose every value is the number of its sample. It moves the rows of each call by every shift that the call draws and counts the rows that share a sample with a held-out row. The calls read plain arrays, records with one and with two sample rates, time stamps with jitter, signals with an interpolation, spike trains, spike trains beside a sampled signal and the histories of a transfer entropy with a stride. The two warnings gave another number than the rows of the call in 9 of the 31 calls before the step. They give the same number in all 31 after it. In these 9 calls a row is one sample longer than a whole number of steps. The samples are those of the slowest signal of the call. For the transfer entropy they are the steps of its grid.

The session also compared the overlap in the warning of the blocked split with a count over all shifts for 18240 combinations of a step from 1 to 10 samples, a window from 1 to 30 samples, rows that move and rows that stay, and a gap from 0 to 31 rows. The overlap and the gap that the warning asks for are the counted ones in all of them.

*Points that the practice of the library settles.* The warnings give the largest move as a number in the unit of the rows, as they give the step and the span of a row. Spike times and a signal with an interpolation move by any time inside one step, so their largest move is given as the step.

*Checks.* The whole suite passes. A copy of the tree gave 6438 passed tests, and the two tests that read `CITATION.cff` and `MANIFEST.in` failed there because the copy had neither file. Both pass in the repository. The eight cases of `tests/test_rows.py` for rows that move were added after this run and pass as well. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. Three of the 1690 calls differ from the record after the step F-100. They are the calls with windows of one sample and steps of 5, 10 and 20 samples, and each of them loses its warning about shared samples. Their estimates stay. None of the 142 calls of `established/wider_record_of_calls.py` changed.

### The findings of the step F-101

R252. *`create_blocked_split` takes a label for its warning that no call gives.* Item 2 of the step describes it. The step removes it.

### F-102 Spike times below 0 run, a cap that drops no spike gives no warning, KSG runs on rows that never vary, time stamps with jitter draw the offsets of exact ones and the rigorous correction leaves out a chunk with too few rows

**Why.** Five points of the part "The points that wait for the owner" concern the rows of a call and the chunks of the rigorous correction. A written rule settles each of them.

1. *A spike time below 0 stopped the call (R12, the first half of point 3).* `nmi.mi` stopped with "The spike times of neuron 0 of `x` contain negative values." A recording whose time counts from a stimulus has such spike times. `nmi.Continuous` and `nmi.Categorical` read time stamps below 0. `create_dataset` built windows from the same spike times.
2. *A cap that dropped no spike gave a warning (R5, point 11).* For one spike in every second, `window_size=1.0` and `max_spikes_per_window=1`, the warning said "The cap drops 0 of the 18 spikes in the windows of the signal (0.0%)."
3. *KSG stopped on rows that never vary (R146, point 20).* `nmi.mi` on two signals of 300 ones stopped with `exclusion_window='auto'`, the default. It gave 0.0089 bits with `exclusion_window=0`.
4. *A jitter of the time stamps changed the offsets of the windows (R205, point 32).* The windows had 5 samples and started one sample apart, on 1000 time stamps. The call had 995 windows for 6 of 12 random jitters and 996 windows for the other 6. Exact time stamps give 996 windows.
5. *One chunk with too few rows stopped a rigorous call (R234, point 36).* `nmi.mi(x, y, estimator=nmi.Estimator('ksg'), rigorous=True)` on 40 rows of two channels stopped at `n_chunks=9`, because a chunk of 4 rows has fewer than the 4 neighbours that KSG needs for each row.

**Rule.** The part "The check of the points against the written rules, 27 Dec 2026" names the rule of each point. For the items 1, 3 and 5 it is the first decision of `CLAUDE.md`, "The library refuses only what it cannot do." For item 2, `CLAUDE.md` says "a warning is for what changes how a result should be read". For item 4, `reference/INTERNALS.md:80` calls `samples_in` "the one rule that turns a duration into a number of samples". The step F-35 of `6_audit_fixes.md` says "The offsets are the same in both orders of the signals." `reference/USING.md` says that "every moved row keeps the pairing of its unmoved form".

**Change.**

1. A spike time can have any sign. `duration` is the time at which the recording ends, so it can be 0 or lie below 0. A `duration` before the first spike stops the call with both times. A population without a spike starts at 0, as it did before the step. It starts with the other signals when these start before 0, because a start at 0 could lie after their end.
2. `warn_spikes_beyond_the_cap` of `data/plan.py` warns only when the cap drops a spike. The rows keep their spare slot.
3. `autocorrelation_time` of `estimators/ksg.py` returns 0 for rows in which no column varies.
4. `offsets_inside` of `data/grid.py` counts the periods of a step with `samples_in`. This function takes a number within a hundredth of a whole number as whole. `RowPlan.offsets` passes the step of the plan for rows that are cut by sample number as well (R253).
5. A chunk of a ladder with too few rows gets the value NaN and the reason under `training_error` in `details[config_id]['trainings']`. The fit leaves out its rung, as it leaves out the rung of a network that failed to train. One warning counts these rungs. A ladder in which no rung has a value stops the call with the message of its first such chunk. A call that chooses its device times the first network that trains.

**Tests.** The ten test files of the step have 1006 cases. They had 895 before it. `tests/test_plan.py` moves recordings in time and compares the rows, the counts and the numbers of 61 calls with those of the unmoved recording. `tests/test_offsets_of_the_rows.py` compares the offsets of time stamps with jitter with those of exact time stamps and measures how far each offset moves each signal. `tests/test_rigorous_diagnostics.py` compares a ladder that leaves out chunks with a ladder without the values of gamma that it leaves out. The cases cover one term of a difference, every pair of channels, a grid, two workers and the rows that a stride thins. `tests/test_ksg.py`, `tests/test_rows_left_out.py` and `tests/test_device.py` test the items 2 and 3 and the timing. With the new tests 78 cases fail on the code before the step.

**Pages.** `reference/PARAMETERS.md` says what `duration` is and that a spike time can lie below 0. `reference/USING.md` has a paragraph on times of any sign. It says where a spike signal starts and ends, how the offsets are counted and what the fit does with a chunk that has too few rows. `reference/MESSAGES.md` and `reference/THEORY.md` name a chunk with too few rows as a third cause of a rung without a value. `reference/THEORY.md` gives the exclusion window of rows that never vary. `reference/INTERNALS.md` and `reference/TESTING.md` follow.

**Numbers.** A call that stopped for the reason of the items 1, 3 or 5 returns a number. A call on time stamps with jitter can draw one offset less. When 0 is then its only offset, the windows stay and the call has one window more. No other estimate changes.

**Done when.** The kept script gives the numbers of the unmoved recording at each move, and no recorded call of `rules_as_checks.py` and of `wider_record_of_calls.py` changes.

**As executed.** The kept script `established/audit_before_release_probes/spike_times_below_zero_and_chunks_with_too_few_rows.py` has one part for each item. Its docstring gives the output before and after the step. An agent wrote the code and the tests on the commit `61eb1ed`. The session reviewed them, changed three parts and ran the checks below on the final code. The agent let a population without a spike start with the other signals in every call. That changed the rows of calls that ran before the step, so the session kept the start at 0 for recordings that start after 0. The session also repaired R253. It lets the device of a call be chosen by the first network that trains, because the log gave 0.0 ms as the time of a step when the first chunk had too few rows.

Item 1. The session ran 327 calls on a recording of 60 s and on the same recording moved by each of six times between -200.3 s and 128 s. Before the step 1049 of the 1962 moved calls stopped or gave another result than the unmoved call. After it 47 do. Each of them has a population without a spike. The start of such a population at 0 does not move with the recording.

Item 4. A script compared the offsets of 2344 plans before and after the step. 846 of them draw another list. Each of these lists is the list before the step without its last offset. That offset lay less than a hundredth of a period below one whole step, so it read the windows of the next row. 210 of the 846 plans have no other offset than 0 after the step, so their windows stay.

Item 5. KSG on 40 rows of two channels gives 0.6875 bits. The fit leaves out 15 of 55 rungs, uses the values 1 to 6 of gamma and is not reliable. The Gaussian estimator on 60 rows of six channels gives 2.2209 bits. The fit leaves out 45 of 55 rungs and is not reliable. The session compared 16 rigorous calls whose chunks have enough rows. Their estimates and their fits are the same before and after the step. The warnings of the fit have their new text, and a call with a failed network has the reason in the column `training_error`.

*Points that the practice of the library settles.* The call compared `duration` with the spike times before the step as well, so the page calls it an end time in place of a length. Three warnings of the fit named networks as the only cause of a rung without a value. They name a chunk with too few rows as well. Gaps of the blocked split that cover every row of a chunk still stop a rigorous call. The step F-97 says "A refusal that a setting causes stays a `ValueError` too", and such a gap is a share of its block.

*Checks.* The whole suite passes on a copy of the tree with 6559 passed and 4 skipped tests. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. None of the 1690 calls and none of the 142 calls of `wider_record_of_calls.py` changed.

### The findings of the step F-102

R253. *The offsets of rows that are cut by sample number depended on the order of the signals.* The plan counted the offsets with the step of its first signal, rounded up to whole samples. For signals with the periods 1 and 1.9925 and a step of 5.9775 the offsets were four with the fast signal first and three with the slow signal first. The fourth offset moved one signal by 5 and the other by 3.985, so it broke the pairing of the two. A script made 1848 plans of two signals. The offsets of 126 of them contained such an offset. No plan has one after the step, and no plan misses an offset that every signal can follow. The step repairs it in item 4.

R254. *A rigorous fit without a trained network reports 0 in a grid.* The networks of one configuration of `nmi.mi(x, y, sweep_grid=...)` all failed to train. The plain call reports NaN for this configuration and counts one failed repeat. With `rigorous=True` the call reports 0.0 bits and counts no failed repeat. A rigorous call without the grid stops with "The rigorous fit has no rung with a value, because every training of the ladder failed." Two written sentences disagree. `reference/MESSAGES.md:162` says "The fit reports 0 when every rung produced nothing, because then no network learned anything at any chunk size." It counts a rung without a value among those that produced nothing. `reference/USING.md` says "A repeat with no value (NaN) is counted in `n_failed_repeats` and left out". The entry waits for the owner (point 38).

### F-103 An encoder of windows reads an image as windows, the MLP and the concat critic read rows of more than four axes, and a setting of the second half gives each half of `dimensionality(x)` an encoder of its own

**Why.** Three points of the part "The points that wait for the owner" are about calls that stopped although the library can run them. A written rule settles each of them.

1. *An image stopped the call after the warning that the encoder flattens it (R142, point 18).* `nmi.mi(image, y, model=nmi.Model(encoder='tcn', encoder_y='mlp'))` warned "The encoder flattens the spatial axes H and W." It then stopped with an error of torch at its first batch. `'deepsets'`, `'lru'` and `'transformer'` did the same. An image as the third signal stopped under `'tcn'` as well.
2. *Rows of five axes stopped with an error of torch (R151, point 25).* They stopped under the MLP, under the concat critic and under five other encoders. KSG and the Gaussian estimator return the number of the windows with the same values.
3. *`dimensionality(x)` refused a setting of the second half (R189, point 29).* `nmi.dimensionality(x, model=nmi.Model(hidden_dim_y=8))` on 4 channels stopped with "Model(hidden_dim_y=...) was set with Model(use_shared_encoder=True)". The caller had not set `use_shared_encoder`. On 3 channels the same call ran.

**Rule.** The rule of the three items is the first decision of `CLAUDE.md`, "The library refuses only what it cannot do." For item 1, `2_moves_registries.md:344` says that the task refuses an image for `'cnn'` and only warns for a sequential encoder. The warning says what the encoder does. For item 2, KSG and the Gaussian estimator read each row as one flat vector, as the MLP reads an image. For item 3, the call on 3 channels ran with a warning about the two halves.

**Change.**

1. The class `_WindowEncoder` of `models/embeddings.py` is the base of `GRU`, `LSTM`, `LRUEncoder`, `TCN`, `Transformer` and `DeepSets`. It gives the `H*W` values of each channel of an image to the encoder as one window. The warning stays word for word.
2. `_flat_size` of `analysis/task.py` counts the values of a row over all its axes. The second axis of the rows has the channels, as in an image, so a row of five axes is scaled as its windows are. Every encoder of the library except the MLP refuses rows of more than four axes with a message that names the shapes that it reads. `extract_embeddings` refuses them as well for a saved network of such an encoder.
3. `second_encoder_settings` of `models/factory.py` lists the settings that ask for a second encoder. The default of `dimensionality(x)` reads this list and shares the encoder only when none of these settings is set. The refusal of `use_shared_encoder=True` beside such a setting reads the same list and stays.

**Tests.** The four test files of the step have 472 cases. They had 341 before it. `tests/test_cnn2d.py` compares an image with its windows, and rows of more than four axes with theirs, in every place of a call that reads rows. `tests/test_dimensionality.py` has the settings of the second half for halves of one width and of two widths, alone and in a grid. `tests/test_decoders.py` compares the loss of a decoder on rows of more than four axes with the loss on flat rows. `tests/test_embedding_extraction.py` gives such rows to a saved network. With the new tests 112 cases fail on the code before the step.

**Pages.** `reference/USING.md` says how each encoder reads an image, what a call does with rows of more than four axes and when the two halves share an encoder. `reference/PARAMETERS.md` lists the settings that ask for a second encoder. `reference/MESSAGES.md`, `reference/THEORY.md`, `reference/INTERNALS.md` and `reference/TESTING.md` follow.

**Numbers.** The calls that stopped return the number of the windows with the same values, or they stop with a message of the library. No other estimate changes.

**Done when.** The kept script gives one number for an image, for rows of five axes and for their windows, and no recorded call of `rules_as_checks.py` and of `wider_record_of_calls.py` changes.

**As executed.** The kept script `established/audit_before_release_probes/images_rows_of_more_axes_and_an_encoder_of_the_second_half.py` has one part for each item. Its docstring gives the output before and after the step. An agent wrote the code and the tests on the commit `61eb1ed`. The session reviewed them, changed one part and ran the checks below on the final code. The agent had given each value of a row of five axes a scale of its own. An image under the MLP has one scale for each channel, so the session gave rows of five axes the same.

Item 1. The agent ran 270 calls that stopped before the step with an error of torch. All of them run after it. In 266 pairs of an image and its windows the two calls return the same numbers.

Item 2. The session compared rows of five axes with their windows in 17 kinds of calls. They are the rigorous correction, two shuffles of the permutation test, two ways of corruption in `coding_precision`, two workers, `interaction_information`, `conditional_mi` with the rigorous correction and with the Gaussian estimator, a grid over the critic and the scaling, standardized channels, SMILE, a decoder, the spectral norm, a random split, `dimensionality` and KSG. The numbers and the warnings are the same in each of them. `pairwise=True` refuses rows of four and of five axes with a message of the library.

Item 3. Three other things changed. The call on 3 channels with such a setting records `settings['use_shared_encoder']` as `True` before the step and as `False` after it. Before the step a line of its log said that the shared encoder is turned off for this run. After it the two halves have an encoder each from the start, so the call writes no such line. A grid over such a setting gives the warning about the two halves. For a grid such as `sweep_grid={'hidden_dim_y': [None, 8]}` the record is `[True, False]`, as for a setting that a grid varies.

*Points that the practice of the library settles.* A custom encoder that names `input_dim` gets the number of the values of a row. For rows of the shape (2, 2, 3, 2) it got 4 before the step and gets 24 after it. The channels of rows of more than four axes are their second axis in `channel_dropout`, in the transforms of the channels and in the split of `dimensionality(x)`, as for an image. `gru` and `lstm` still refuse an image that is X. Point 19 asks the owner about the time axis of these two encoders.

*Checks.* The whole suite passes on a copy of the tree with 6691 passed and 4 skipped tests. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. None of the 1690 calls and none of the 142 calls of `wider_record_of_calls.py` changed.

### F-104 The figure of a result draws the units that `plot(units=...)` names, an entry of the matrix without an estimate stays empty, a `None` of a grid stays `None` in the tables, and a worker shows no bar of its trainings

**Why.** Seven points of the part "The points that wait for the owner" have a written rule. The points 4, 15 and 17 need a sentence of a page. The other four change what a user reads.

1. *A figure had the label of one unit and the values of another (R35, point 13).* `plot(units='nats')` on a result of 0.402 bits drew 0.402 under the label "MI (nats)". `Results.compare` of the same estimate in bits and in nats drew the two values under the label "MI (bits)".
2. *An entry of the matrix without an estimate counted as an estimate of 0 (R45, point 14).* `nmi.mi(x, y, pairwise=[(0, 0)])` on 3 and 2 channels estimates one pair. The heatmap wrote six entries. `summary()` printed the range from 0.0000 to 0.1671 bits. A transfer entropy in one direction wrote the half that it does not estimate.
3. *A `None` of a grid became NaN in the tables (R183, point 30).* `sweep_grid={'norm_layer': [None, 'layer']}` gave a column with the values NaN and "layer" under pandas 3.0.5.
4. *Each worker drew the bar of its trainings over the bar of the list (R185, point 31).*
5. *The reverse cell had the half-width of the forward direction (R255).* With the rigorous correction a cell of the heatmap gives the half-width of the fit of its pair. Where both directions of a transfer entropy are estimated as 0, the figure took the matrix for the matrix of a quantity without a direction. It wrote 0.077 in both cells. The fit of the reverse direction has 0.085.

**Rule.** The part "The check of the points against the written rules, 27 Dec 2026" names the rule of each point. For item 1 it is the third principle of `plan/part2/README.md`, "A setting that is accepted is read." For item 2 `reference/USING.md` says of a list of pairs "The other entries stay 0", so the matrix stays and the readers of the matrix leave these entries out. For item 3 `reference/USING.md` says that a setting "that a grid or a list varies holds the values of the grid in the order of the call". For item 4 `reference/INTERNALS.md` says that a list inside a task "shows no progress bar of its own". For item 5 the comment of the figure says "The cell of a reverse direction gives the half-width of the fit of that direction."

**Change.**

1. `units.is_information` names the fields of a result in units of information. `Results._in_units` returns a copy of the result with these fields converted. `plot` and `compare` draw this copy, so no figure converts a value itself. `compare` draws every result in the units that `units=` names, or else in the units of the first result. An unknown unit is refused as `Output(units=...)` refuses it.
2. `figures.cells_without_estimate` reads the pairs that a call estimated from the rows of `dataframe`. The heatmap and the range of `summary()` use it. The matrix does not change.
3. `assemble._keep_none` gives the column of a swept key the values of the grid where one of them is `None`.
4. `Trainer.train` shows no bar in a worker.
5. `figures._one_value_for_both_orders` says when the value of a pair stands in both cells. The half-widths and the mask of the empty cells read it. The figure does not compare the values of the two halves.

**Tests.** The seven test files of the step have 633 cases. They had 490 before it. `tests/test_visualize.py` compares the figure of a result in one unit with the figure of the same call in the other unit, for 25 kinds of figures. A second test checks that the list of the fields names every field whose value changes with the units. `tests/test_pairwise.py` compares the cells of the figure and the range of the summary with the pairs of 18 calls. `tests/test_grid_contract.py` and `tests/test_refusals_of_a_result.py` read the columns of the swept keys. `tests/test_parallel.py` runs a training with a bar in the call and in a worker. With the new tests 123 cases fail on the code before the step.

**Pages.** `reference/USING.md` says what `units=` converts in `plot` and in `compare`. It says which entries the heatmap leaves empty and that a `None` stays `None`. For point 4 it says which times the reverse direction of a pair reads under a lag. `reference/THEORY.md` says for point 15 that the last bit of a quantile can differ between two machines. `reference/PARAMETERS.md` says for point 17 why `has_large_residual` does not enter `is_reliable`. `reference/INTERNALS.md` and `reference/TESTING.md` follow.

**Numbers.** No estimate changes. A figure whose `units=` differ from the units of its result draws the converted values. The range of `summary()` covers the pairs that the call estimated.

**Done when.** The kept script gives one number for both units of a figure, one entry for one pair and `None` for a `None` of the grid. No recorded call of `rules_as_checks.py` and of `wider_record_of_calls.py` changes.

**As executed.** The kept script `established/audit_before_release_probes/units_of_a_figure_cells_of_a_matrix_none_in_a_table_and_bars.py` runs the calls of the five items. Its docstring gives the output before and after the step. An agent wrote the code and the tests of the items 1 to 4 on the commit `61eb1ed`. The session reviewed them, found item 5 in the review and repaired it.

Item 1. The session ran 17 kinds of calls in bits and in nats, among them a grid with a permutation test, the rigorous correction of a pair and of a transfer entropy, SMILE with the tracked spectrum, `mi_rate`, `dimensionality` and `coding_precision` with a grid, and a grid with a network that failed. It converted every number of each result to the other unit. The numbers agree with the call made in that unit. They agree after `save` and `load` as well. `plot(units=None)` had the label "MI (None)" before the step. It draws the units of the result after it.

Item 2. The matrix keeps its 0 for an entry without an estimate, so a caller who reads `estimate_matrix` finds the pairs in the rows of `dataframe`. A result without a `dataframe` does not name its pairs. Its figure leaves out the diagonal of the pairs of one signal and the entries that are NaN.

*Points that the practice of the library settles.* A function that takes `units=` and gets values in place of a result, such as `plot_sweep_curve`, writes the unit beside the values and converts none of them. `reference/USING.md` says so.

*Checks.* The whole suite passes on a copy of the tree. `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. None of the 1690 calls and none of the 142 calls of `wider_record_of_calls.py` changed.

### The finding of the step F-104

The step found the entry R255 and repaired it.

R255. *The reverse cell of the heatmap has the half-width of the forward direction where both estimates are 0.* `figures._draw_matrix` compared the matrix with its transpose. Two directions with the estimate 0 gave equal halves, so each cell got the half-width of the forward fit. Under a lag the two orders of a pair are two rows of `dataframe`, and both cells got the half-width of the second one. The step F-104 repairs both.

### F-105 Every fit of `dimensionality(x)` reads the windows of the whole recording, its lagged split counts samples, every result reports its windows, and the pairs of channels take two signals of different forms

**Why.** The point 16 of the part "The points that wait for the owner" has a written rule. The session followed the counts of the windows through every analysis. It found six more faults on the way. Item 4 is the point 16. The windows of a call move at each epoch by default. With `nmi.Training(use_random_window_offset=False)` they stay. Five of the seven items gave another result in one of these two settings than in the other.

1. *`dimensionality(x)` stopped on spike times and on some labels in the default setting (R256, R257).* The function compares two halves of the channels of X. When the windows move, each half cut windows of its own. A half of a population of neurons keeps the windows in which this half fired, so the halves of one call had different numbers of rows. The call then stopped with "nmi.Split(train_indices=...) must be a list of one or more indices of the ... rows". The halves of a recording of labels had the categories of their own channels. Two halves with different numbers of categories stopped the call with "addmm: mat1 and mat2 shapes cannot be multiplied", an error of torch. Both kinds of recordings ran when their windows stay.
2. *The lagged split counted windows in place of samples when the windows stay (R258).* `channel_split_method='lagged'` compares X with X `temporal_lag` samples later. On white noise in windows of 4 samples, `temporal_lag=1` gives windows that share 3 samples. The call returned 8.517 bits when the windows move. It returned 0.002 bits when they stay, because it compared each window with the next one.
3. *`first_side_channels` named other neurons than the caller (R259).* `nmi.Spikes(drop_bursty_neurons=True)` leaves out a neuron with bursts. When the windows stay, the list counted the neurons that were left. On four neurons of which the neuron 1 is bursty, `first_side_channels=[0, 2]` took the neurons 0 and 3 for the first half. `[3]` was refused, because the numbers ended at 2.
4. *A value of a list lost the record of its windows under `equalize_rows=True` (R54, point 16).* The result reported `None` for both counts and a kept share of 1 for every value apart from the one with the fewest rows.
5. *Three kinds of results had no count of their windows (R260).* The pairs of channels and `dimensionality()` reported `None` and a share of 1 when their windows stay. `coding_precision()` reported no count in either setting.
6. *The two directions of a transfer entropy kept different numbers of rows under `equalize_rows=True` (R261).* With a pause in the source alone, the forward direction read 921 rows and the reverse direction 920.
7. *The pairs of a continuous signal with spike trains stopped in the default setting (R262).* The message said "the two signals must have one form". The same call ran when the windows stay. The calls on two channels run in both settings.

**Rule.** For item 1, `reference/THEORY.md` says "All fits of a configuration share one division of the rows into a training set and a held-out set." `reference/USING.md` says of silent windows "A row is kept only where every spike signal of the call fired, in every term." It says of the categories, the bursty neurons and the spike slots "The library fits its choices to the data of each signal, so they come out the same in every term." The signal of this call is the whole recording. For item 2, `reference/PARAMETERS.md` says of `temporal_lag` "The lag of `channel_split_method='lagged'`, in samples." For item 3, the same page says of `first_side_channels` "The channels of the first side. The second side gets the other channels." For the items 4 and 5, `reference/USING.md` says "Every result reports the share of the windows that the call kept (`retained_window_fraction`) and the counts behind it (`n_windows_built`, `n_windows_retained`)." For item 6, `reference/PARAMETERS.md` says of `equalize_rows` that a point "keeps as many rows as the point with the fewest rows has". The pairs of a function over time already count the reverse direction. For item 7, the first decision of `CLAUDE.md` says "The library refuses only what it cannot do."

**Change.**

1. The two halves are channels of the rows of the whole recording. The field `halves` of `Roles` gives the channels of each half. `dimensionality._views` builds one `TermRows` for each split from the plan of the call, so every fit reads the same rows.
2. `dimensionality.lagged_streams` gives the plan of a lagged split two streams of samples before any window is cut: X without its last `temporal_lag` samples and X without its first ones. `Analysis.streams` names this function for `dimensionality`. Spike times have no samples, so the call stops with this reason in both settings. The message about too few rows gives the number of the rows that are left.
3. `dimensionality._named_halves` reads the list as numbers of the neurons of the recording. A neuron that the rows leave out is in neither half. A half of such neurons alone is refused with the reason.
4. `RowPlan.first` keeps the first rows of a plan. `RowPlan.with_windows_of` hands on the record of the windows that a plan built and dropped. `first`, `materialize` and the pairs of channels use it.
5. `coding_precision()` writes the counts of its baseline into each row of `repeats`.
6. `_prepare` counts the direction with the fewest rows when `equalize_rows` asks for the number of rows of a point.
7. `pairwise.pair_plans` checks the form of each signal alone.

**Tests.** `tests/test_rows_of_the_halves.py` is new and has 54 cases. It compares the windows of the halves with the windows of the whole recording for six kinds of recordings and three splits in both settings. It compares the named halves beside a bursty neuron with the halves of the recording without this neuron, and the lagged split with the call on the two series of samples. `tests/test_dropped_windows.py` gains 28 cases on the counts. `tests/test_pairwise.py` gains 12 cases on two signals of different forms. Of these 94 cases, 64 fail on the code before the step. The older tests of the halves in `test_dimensionality.py`, `test_seeds.py` and `test_cnn2d.py` read the halves through the helper `halves_of` of `tests/plan_factory.py`. The snapshot of `tests/characterisation` gains the counts of its two calls of `coding_precision()`, and none of its numbers changes.

**Pages.** `reference/USING.md` says which windows the two halves read, what the lagged split counts and what the counts of the windows describe. It says that the two signals of the pairs can be of different kinds. `reference/PARAMETERS.md` describes `temporal_lag`, `first_side_channels` and `equalize_rows`. `reference/INTERNALS.md` and `reference/TESTING.md` follow.

**Numbers.** Three kinds of calls return another estimate. They are the lagged split when the windows stay, a list of `first_side_channels` beside a bursty neuron when the windows stay, and a transfer entropy in both directions under `equalize_rows=True` when a reverse direction has the fewest rows. `dimensionality(x)` runs on spike times and on labels in the default setting. The lagged split of spike times stops in both settings. It ran before when the windows stay, on pairs of windows. The two counts and the share of the items 4 and 5 are new values of a result. No other estimate changes.

**Done when.** The kept script gives one set of windows for every split of a recording, one MI for one `temporal_lag` in both settings and a count in every line of its items 5 and 6. The calls on continuous signals return the numbers that they returned before the step.

**As executed.** The kept script `established/audit_before_release_probes/the_rows_of_the_halves_and_the_windows_of_a_result.py` runs the calls of the seven items. Its docstring gives the output before and after the step. An agent wrote a first form of item 4 with its tests. The session kept the tests and wrote the code again, because the first form carried the counts beside the plan of the rows.

Item 1. The script runs a recording of four spike trains in three forms (spike times, counts in bins and silent windows that the call keeps) with two splits. The six calls whose windows move stopped before the step. They keep 207 of 239 windows after it, or all 239 with `drop_empty_windows=False`. These are the windows of the call that reads the recording as one signal. One half can be silent in a window that the call keeps. The labels run under each of the three encoding methods.

Item 2. After the step both settings give 8.5 bits at `temporal_lag=1`, 6.6 and 6.9 bits at `temporal_lag=2` and 0.002 bits at `temporal_lag=4`. The windows share no sample from 4 on.

Item 3. After the step the call on four neurons returns the numbers of the call on the three other neurons in both settings.

Item 4. `nmi.mi(x, y, window_size=[1, 40], equalize_rows=True)` on 1200 steps with a pause of 200 reports 1000 of 1200 windows for the window 1 and 23 of 29 for the window 40, as it does without `equalize_rows`. The estimator reads 23 rows for both.

Item 7. A pair of a channel of samples with a spike train returns the estimate of the call on the two. A third signal, a lag and the rigorous correction do not change this. The permutation test of such a pair returns the p-value of that call when X has the samples.

*The windows of the pairs of spike trains.* The session compared each pair of a call with the call on its two channels as well. A pair of spike trains reads other windows in the two settings. Two written rules give two answers to this, so the step leaves these pairs as they were. The entry R263 describes the case and the point 39 asks the owner.

*Points that the practice of the library settles.* A neuron that `drop_bursty_neurons=True` leaves out keeps its number, as a channel keeps its number in every other list of channels. `dimensionality()` names its signal `x` in a message about either half, as the pairs of one recording do.

*Checks.* The whole suite passes on a copy of the tree (6928 passed and 4 skipped). `rules_as_checks.py` runs 2312 checks of 21 kinds on 1690 recorded calls. None fails. None of the 1690 calls and none of the 142 calls of `wider_record_of_calls.py` changed. The session also ran `dimensionality(x)` on 13 signals under every split in both settings before and after the step. Apart from the lagged split, every estimate from samples, from rows built already and from images is the same.

### The findings of the step F-105

The step repairs the entry R54 and the entries R256 to R262. The entry R263 waits for the owner.

R256. *`dimensionality(x)` on one recording of spike times stops when its windows move.* Each half of the neurons cut its own windows and dropped those in which it was silent. The fits share one division of the rows, so a half with another number of rows stopped the call. The step F-105 repairs it.

R257. *`dimensionality(x)` stops with an error of torch on labels whose halves have different numbers of categories, when its windows move.* Each half took the categories of its own channels, so the rows of the two halves had different widths. The step F-105 repairs it.

R258. *The lagged split of `dimensionality(x)` counts windows when its windows stay and samples when they move.* `reference/PARAMETERS.md` says samples. The step F-105 repairs it.

R259. *`first_side_channels` counts the neurons that `drop_bursty_neurons=True` left when the windows stay.* The step F-105 repairs it.

R260. *The results of pairs of channels and of `dimensionality()` have no count of their windows when these stay. The result of `coding_precision()` has none in either setting.* The step F-105 repairs it.

R261. *Under `equalize_rows=True` the reverse direction of a transfer entropy can keep fewer rows than the forward one.* The step F-105 repairs it.

R262. *The pairs of a continuous signal or of labels with spike trains stop when the windows move and run when they stay.* The step F-105 repairs it.

R263. *A pair of spike trains reads the windows of its own two trains when the windows move and the windows of the whole recording when they stay.* The kept script `established/audit_before_release_probes/the_windows_of_the_pairs_of_spike_trains.py` shows it on three trains of 600 s. The train a fires once per second. The train b repeats 80% of the spikes of a. The train c fires 6 times per second and shares nothing with them. The table gives the estimate of the pair (a, b) in windows of 0.5 s, from one count per window with the Gaussian estimator.

| Call | Windows that move (the default) | Windows that stay |
|---|---|---|
| `nmi.mi(nmi.Spikes([a, b], bin_size=0.5), pairwise=[(0, 1)], window_size=0.5)` | 0.428 bits, 400 of 1197 windows | 0.166 bits, 585 of 1198 windows |
| `nmi.mi(nmi.Spikes([a, b, c], bin_size=0.5), pairwise=[(0, 1)], window_size=0.5)` | 0.428 bits, 400 of 1197 windows | 0.591 bits, 1173 of 1198 windows |
| `nmi.mi(nmi.Spikes([a], bin_size=0.5), nmi.Spikes([b], bin_size=0.5), window_size=0.5)` | 0.428 bits, 400 of 1197 windows | 0.429 bits, 401 of 1198 windows |

When the windows move, a pair keeps the windows in which both of its trains fired. When they stay, it keeps the windows in which any train of the recording fired. The estimate then depends on the other neurons of the recording. Five more differences between the two settings follow from this.

1. The permutation test of a pair whose windows move cuts the windows of the pair again in each trial. The observed estimate of the pair (a, b) equals the one of the call on the two trains. Its trials do not. `reference/INTERNALS.md` says "The null is therefore built from exactly the rows that the observed value was built from."
2. Under `equalize_rows=True` the pairs whose windows move keep different numbers of rows, 192 to 409 for three pairs at two windows. The pairs whose windows stay keep 599 each.
3. The line of the log about dropped windows counts the windows of the whole recording ("25 of 1197 windows were dropped (2%)") in both settings. The pair (a, b) loses 797 of them when the windows move.
4. With `drop_bursty_neurons=True` the pairs of four neurons are the six pairs of all neurons when the windows move. When they stay, they are the three pairs of the neurons that are left, under the numbers 0 to 2.
5. Two neurons that never fire in one window stop the call when the windows move. When they stay, the call returns an estimate for them.

The pairs of labels read the same windows in both settings. When the windows stay, their rows have a column for each category of the recording. When the windows move, their rows have the categories of the two channels. The pairs of continuous signals return the numbers of the calls on two channels in both settings. The pairs of a function over time read the grid of the whole recording in every setting. `nmi.transfer_entropy` from a to b reads 5984 rows in the recording of three trains and 5782 rows in the call on the two trains when c starts 20 s before them (0.6266 and 0.6215 bits with the Gaussian estimator).

### F-106 One name for the reduction of embeddings, for the width of a generated signal and for the rows of a transfer entropy

**Why.** The findings 16 and 17 of the scan of the audit and the entry R64 are about things with more than one name. They are the point 9 of the part "The points that wait for the owner". The part "The check of the points against the written rules, 27 Dec 2026" names the rule for them.

1. *The two figures of embeddings named one choice in two ways (finding 16).* `plot_embeddings` took `method` and `dim`. `animate_training` and `result.animate()` took `reduction` and `n_components`.
2. *The generators named the width of a signal in four ways (finding 17).* The width was `dim` in `mi_to_rho`, `generate_correlated_gaussians` and `generate_lagged_pair`. It was `observed_dim` in `generate_nonlinear_from_latent`. `LatentGaussian.shared` and `generate_shared_latent_gaussian` took the widths of the processes as `dims`, and the finding did not list these two. The four other generators took `n_channels`.
3. *A number of rows had the name of a number of samples (R64).* `details[config_id]['n_samples']` of `transfer_entropy` and `conditional_transfer_entropy` gave the number of rows. The warning about a small chunk said "the smallest data subset has 1000 samples" for the rows of the chunk. Its setting is `warn_chunk_rows_below`.
4. *The functions of the permutation test called a setting by another name (R64).* `analysis/permutation.py` took the value of `Permutation(min_shift_fraction=...)` as `min_shift`.

**Rule.** The fourth decision of `CLAUDE.md` says "A setting has one name everywhere." `plan/part2/names.md` gives the names. A choice of how a step is done ends in `_method`. A number of things starts with `n_`. The table "One idea, one word" says row for "one input of the estimator" and sample for "one time point of a recording". `nmi.transforms.PCA` calls the number of its dimensions `n_components`.

**Change.** No earlier name stays as an alias.

| Where | Before | After |
|---|---|---|
| `plot_embeddings` | `method`, `dim` | `reduction_method`, `n_components` |
| `animate_training`, `result.animate()` | `reduction` | `reduction_method` |
| `mi_to_rho`, `generate_correlated_gaussians`, `generate_lagged_pair` | `dim` | `n_channels` |
| `generate_nonlinear_from_latent` | `observed_dim` | `n_channels` |
| `LatentGaussian.shared`, `generate_shared_latent_gaussian` | `dims` | `n_channels` |
| the attribute of `LatentGaussian` | `dims` | `n_channels` |
| `details[config_id]` of the two transfer entropies | `n_samples` | `n_rows` |

`LatentGaussian` loses its method `dim(name)`, because `n_channels[name]` gives the same number. The warning about a small chunk says "the smallest chunk has 1000 rows. Below about 1271 rows the held-out partition of a chunk cannot fill one evaluation batch". The functions of the permutation test take `min_shift_fraction`.

**Tests.** `tests/test_earlier_names.py` lists the earlier names, so no page, docstring, message or cell of a notebook can use one of them. It gains nine cases. Six of them check that a generator refuses its earlier argument. The other three compare the arguments of the two figures and of all generators. The tests of the changed functions use the new names.

**Pages.** `reference/USING.md`, `reference/ANATOMY.md`, `reference/MESSAGES.md`, `reference/TESTING.md` and `README.md` use the new names. So do the code cells of the five tutorials and `docs/figures/sample_sweep_draw.py`. The tutorials 01 and 02 call their own constant and argument for the number of channels `N_CHANNELS` and `n_channels`. The stored outputs of the notebooks do not change.

**Numbers.** No number changes.

**Done when.** The search of `tests/test_earlier_names.py` finds none of the earlier names, and the calls of the generators and of the two figures return what they returned before the step.

**As executed.** The session called each renamed generator with three widths and two seeds on the code before and after the step. The data and the exact values are the same to the last bit. `plot_embeddings` draws the same points for `'none'`, `'pca'`, `'tsne'` and `'umap'` in two and three dimensions. The animation has the same axes.

*Points that the practice of the library settles.* The widths of the processes of `LatentGaussian` are a dictionary such as `n_channels={'x': 8, 'y': 8}`. The argument has the name of the other generators, as the fourth decision asks. The attribute `d` of `LatentGaussian` keeps its name, because it is the symbol of the equations in the docstring, as `Phi`, `Q` and `tau` are. The scripts of `established/` that call a renamed argument have the new name in the call. Their labels and their recorded outputs stay as they were.

*Checks.* On a copy of the tree the whole suite gives 6932 passed, 4 skipped and 5 failed. The five cases compare a transfer entropy with the snapshot of `tests/characterisation`, and the snapshot had the key `n_samples`. It is written again. Its five changed lines give the same numbers under the key `n_rows`. Its 66 cases pass. `rules_as_checks.py` runs 2312 checks of 21 kinds. None fails. None of its 1690 recorded calls and none of the 142 calls of `wider_record_of_calls.py` changed. The documentation site builds without a warning. The examples of `README.md`, `reference/ANATOMY.md` and `reference/USING.md` run with the new names, with one exception that has another cause. The script that runs the examples trains each network for 3 epochs. No rung of the ladder resolves then, so the example of the rigorous correction has no estimate to print. With the default number of epochs this example returns 4.975 ± 0.151 bits on the same data. The keywords of all 211 calls of public functions in the notebooks and on the pages are arguments of these functions. On the commit of the step the whole suite gives 6937 passed and 4 skipped. The five tutorials and `docs/figures/readme_figures.ipynb` run from start to end. They print the numbers that they printed after the step F-101. One cell of tutorial 02 shows two warnings in their new words.

### The findings of the step F-106

The step repairs the findings 16 and 17 of the scan and the entry R64. It found no other entry.

### F-107 A list, a tuple and a table of pandas give the result of the array of the same numbers

**Why.** The owner answered the points 12 and 35 on 27 Dec 2026. The session asked "Should a list, a tuple and a pandas table give the result of the array of the same numbers?" The owner wrote "yes". The two points are the entries R126 and R222. The items 3 to 5 are faults that the session found while it compared the forms of a signal.

1. *A call read a plain list in three ways (R126).* `nmi.mi` read a list as rows built already. A call with a window did so as well. `nmi.mi(x.tolist(), y.tolist(), window_size=3)` therefore stopped, although the arrays gave 3.5296 bits. A function over time took a list of lists for spike times and stopped. A transform of `Preprocessing` left a list as it was and warned.
2. *`nmi.mi` refused a table, a tuple and a memory view (R222).* `create_dataset` and `build_offset_arrays` read them.
3. *Dates ran as time stamps and gave another number than the seconds (R264).* numpy turns a date into a count of its own unit. A window of 1.0 was then one microsecond for a date of pandas. `nmi.mi` on 1000 samples at 10 Hz gave 0.9901 bits from 1000 windows of one sample. The same clock in seconds gives 99 windows of ten samples. `create_dataset` and `build_offset_arrays` read dates as samples in the same way.
4. *The last digits of a value depended on the order of the numbers in memory (R265).* A table keeps its columns one after the other. So does an array in the order of Fortran. For such an array the value of `gaussian_cmi` differed by 1.5e-13 nats and the embeddings of `extract_embeddings` differed by up to 3.0e-08.
5. *torch warned about an array that is read-only (R266).* The array of a table of pandas 3 is read-only. The first call on such an array printed the warning "The given NumPy array is not writable". The text goes on about undefined behaviour of a tensor that is written to. A call writes into no signal.

**Rule.** The answer of the owner is the rule for the items 1 and 2. `reference/USING.md:367` is the rule for the items 3 to 5. It says "The samples of a signal, its time stamps, its spike times and its labels can be numbers of any real type and of any layout in memory." A date is no number. The step F-85 refuses "text, dates and objects that are no numbers" with one text.

**Change.**

1. `signal_array()` of `neural_mi/data/arrays.py` makes an array of every signal that numpy reads as an array with an axis. `read_signal()` of `neural_mi/data/plan.py` calls it for each signal of a call, of `create_dataset` and of `build_offset_arrays`. The records of a continuous signal and of labels read their data with `signal_array()`. So does `extract_embeddings`.
2. `read_signal()` refuses a signal that forms no array. It has one text for each of four cases: a list or a tuple of arrays with different lengths, a list or a tuple of parts with different shapes, an array without an axis and an object of another type. Each text names the form that the caller passed, such as "`x` is a tuple of 3 arrays with different lengths".
3. `refuse_values_that_are_no_numbers()` refuses dates and durations as samples, as spike times and as time stamps. Labels can be dates, because each distinct label is one category.
4. A direct call of an estimator and `extract_embeddings` put the values of a row next to each other before they compute.
5. `_tensor_of()` leaves out the warning of torch about a read-only array. It copies nothing.
6. The code that treated a list as a form of its own is gone: `is_spike_input`, `no_signal`, `refuse_no_axis`, `refuse_string`, `refuse_spike_times`, `ARRAY_KINDS`, the warning about rows in a list and the cases for a signal of one axis in the transforms and in the data check.

**Tests.** `tests/test_forms_of_the_numbers.py` compares ten more forms with the plain array and reads them in six more places. It also checks that the index of a table changes nothing, that a read-only array is not copied and that the expression of the page turns dates into the rows of the seconds. `tests/test_messages_of_the_data.py` checks the texts for a signal that forms no array in the three places. The tests of the earlier texts in `tests/test_wrong_values.py` have the new ones.

**Pages.** `reference/USING.md` says in "Signals" that a list, a tuple, a table or a series of pandas and every other object that numpy reads as an array give the result of that array. It says how a call reads the rows of a table and that a list of spike trains needs `nmi.Spikes`. "Units of time" says that a call refuses dates. It gives the expressions that turn dates and durations into seconds. `reference/PARAMETERS.md` says the same at the window of a call and at `timestamps`. `reference/MESSAGES.md` loses the entry of the warning about rows in a list. `reference/TESTING.md` describes the new tests.

**Numbers.** A list, a tuple and a table give the number of their array. No number of a call on arrays changes, except the last digits of item 4.

**Done when.** The kept script `established/audit_before_release_probes/the_forms_of_a_signal.py` finds the value and the messages of the array for every other form.

**As executed.** The script gives six other forms to 32 calls. Of the 192 comparisons 80 gave the value and the messages of the array before the step. After it 190 do. The other two pass one channel as a table to `nmi.mi` without a window and to `transfer_entropy`. A table of one column has two axes, so the two calls run. The array of one axis is refused there.

A second script gave 26 kinds of data to five calls before and after the step. These are data that form no array and data with an unusual form, such as trains of one length, parts of different shapes, text and dates. Every difference is one that this step names. One of them follows from the answer of the owner. A list of texts that spell numbers ran as rows in `nmi.mi`. The array of the same texts was refused before the step, so the list is refused after it. A third script gave 15 forms of spike trains, 9 forms of labels and 7 forms of time stamps to the records. Nothing changed there but the dates and the durations.

*Points that the practice of the library settles.*

1. An array of one axis stays refused in a call without a window and in a function over time. The steps F-67 and F-91 state this refusal. A list of numbers gives the result of its array, so it is refused there as well. Before the step such a list ran as one channel in a function over time. The part "The points that wait for the owner" brings the array of one axis to the owner as the point 41.
2. A plain list with one array of spike times for each neuron is no signal. Trains of different lengths form no array, so the call refuses them and names `nmi.Spikes`. Trains of one length form an array with one row for each neuron. The call reads it as such.
3. The library itself gives the X side of a joint term as a pair of tensors. `create_dataset` still reads a tuple of tensors of two or more axes as this pair. `extract_embeddings` still reads a tuple of two arrays as this pair.
4. Text that spells time stamps runs as before. The step does not touch it.

*Checks.* On a copy of the tree the whole suite gives 7050 passed, 4 skipped and 2 failed. The two cases of `tests/test_data_processors.py` compare the text for a string that stands for a signal. They have the new text and pass. `rules_as_checks.py` runs 2312 checks of 21 kinds. None fails. None of its 1690 recorded calls and none of the 142 calls of `wider_record_of_calls.py` changed.

### The findings of the step F-107

The step repairs R126, R222 and the first three entries below. The other two wait for the owner. They are the points 40 and 41 of the part "The points that wait for the owner". The library had the five faults before the step.

R264. *Dates as time stamps gave another number than the seconds.* `nmi.mi(nmi.Continuous(a, timestamps=days), nmi.Continuous(b, timestamps=days), window_size=1.0)` with `days = pd.date_range('2026-01-01', periods=1000, freq='100ms')` returned 0.9901 bits from 1000 windows with the Gaussian estimator. The clock in seconds, `(days - days[0]) / np.timedelta64(1, 's')`, gives 13.7138 bits from 99 windows. A probe of the session with the same clock for a signal of labels and for `create_dataset` was killed for its memory. Such a call builds one window for each microsecond of the 100 s.

R265. *The last digits of `gaussian_cmi` and of `extract_embeddings` depended on the order of the values in memory.* A product of two matrices adds its terms in another order for an array in the order of Fortran. The session compared the two orders in each place of `tests/test_forms_of_the_numbers.py`. The two functions were the only ones with a difference.

R266. *torch warned about a read-only array.* The warning came once in a session and named no signal.

R267. *A call reads the value under the mask of a masked array.* `np.ma.masked_greater(x, 1e9)` marks one value of 1e10 in 400 rows of two channels. `nmi.mi` returns 0.5525 bits for this array and 0.5525 bits for the array without the mask. The data before the value was set give 1.1264 bits. No sentence of the pages says how a call reads such an array.

R268. *An array of one axis is one channel in some places and is refused in others.* A call with a window, a record of a signal, `ksg_mi`, `gaussian_mi` and `build_offset_arrays` read an array of 400 numbers as one channel. The five functions that cut windows refuse it without a window. The functions over time refuse it as well. Both messages name the column `data[:, None]`. `create_dataset` without a window builds rows of the shape `(400,)` from it. A window of one sample gives the value of the column, 0.5737 bits.

### F-108 `nmi.mi` reads labels that are words or dates

**Why.** The owner answered the half of the point 3 on text labels on 27 Dec 2026. The session asked whether `nmi.Categorical(['left', 'right', 'left'])` should run in `nmi.mi`. It said that the words would be numbered in sorted order, as `create_dataset` numbers them. The owner wrote "a. yes". The point is the entry R129. The items 2 to 4 are faults that the session found in the same code.

1. *`nmi.mi` refused labels that are words or dates (R129).* The call stopped with "`x` must contain numeric data and holds type <U5." `create_dataset` built the rows of the same labels. The refusal of negative integer labels said "Labels that are no integers, such as strings or floats, are relabelled to consecutive codes automatically."
2. *A missing date was a category (R269).* `create_dataset` counted `NaT` as a label of its own. A missing label among floats is NaN. It stops the call.
3. *A missing word got the text of another fault (R270).* `None` among words stopped the call with "`x` must contain numeric data and holds type object."
4. *Labels that numpy cannot sort ended in an error of numpy (R271).* `create_dataset` stopped with "'<' not supported between instances of 'str' and 'float'" on the labels 0, `'1'` and 2.0 in an array of objects.

**Rule.** The answer of the owner is the rule for the item 1. The other items follow `reference/USING.md`. It says of the labels that a call maps them to codes "in sorted order". A value that is NaN stops a call in every other signal. Principle 5 of `plan/part2/README.md` says of a message "It says what the call received and what the library needs".

**Change.**

1. One check reads the labels, the check of the values of every signal (`refuse_not_finite` of `neural_mi/data/arrays.py`). The check of a signal (`check_signal` of `neural_mi/validation.py`) leaves them out. `nmi.mi` and `create_dataset` both call it.
2. `not_finite()` counts a missing label among words and among dates. The call stops with the text for a value that is NaN.
3. `refuse_labels_without_an_order()` stops a call whose labels cannot be sorted. The text says that the labels must all be numbers, all be words or all be dates. It gives the types that the call received.
4. The line of the log about the codes of the labels advises "Pass integer codes to choose the codes yourself." It named the expression `data.astype(int)` before the step. This expression fails for words.

**Tests.** The new file `tests/test_labels.py` compares words with the numbers 0, 1, 2 and 3 of the same labels in sorted order. It does so for 16 calls under each of the three encodings, and for 15 forms of the labels. It checks the line of the log and the texts for a missing label and for labels that cannot be sorted. The tests of the earlier refusal in `tests/test_wrong_values.py`, `tests/test_validation.py`, `tests/test_forms_of_the_numbers.py` and `tests/test_messages_of_the_data.py` have the new reading.

**Pages.** `reference/USING.md` and `reference/PARAMETERS.md` say which labels a call reads and how it numbers them. The docstring of `nmi.Categorical` says so as well. Tutorial 04 said "Categorical data is integer labels". It says that a label can be an integer, a word or a date. `reference/TESTING.md` has a row for the new file.

**Numbers.** No number changes.

**Done when.** Every function that reads labels gives the result of the integer codes for words, under each encoding and on both routes of a row plan.

**As executed.** The session compared words and dates with the integer codes in 159 pairs of calls. The pairs are 21 calls under each of the three encodings, a grid over the encodings, a call with two workers and a call with a decoder. The tables of the results are the same to the last digit in every pair. The kept script `established/audit_before_release_probes/labels_that_are_words.py` gives 20 kinds of labels to `nmi.mi` and to `create_dataset` before and after the step.

*Points that the practice of the library settles.*

1. A missing word and a missing date have the text of a missing number, "holds 2 values that are NaN or infinite, in channel 1. Remove or fill each such value before the call."
2. Dates stay refused as samples and as time stamps, as the step F-107 decided. As labels they are names, and each distinct name is one category.
3. Integer labels keep their own codes. The point 37 asks the owner about them. The step F-112 has the answer.

*Checks.* The 1831 cases of the thirteen test files that read labels or check a signal pass. The whole suite ran on the code of this step together with the steps F-109 to F-111. The record of the step F-111 has its numbers.

### The findings of the step F-108

The step repairs R129 and the three entries below. The library had these faults before the step.

R269. *A missing date was a category.* `create_dataset(nmi.Categorical(days), window_size=1)` gave rows of three columns for two dates and `NaT`. `nmi.mi` refused every date.

R270. *A missing word got the text of another fault.* A table of pandas gives NaN for a missing word. The call then said that the signal "must contain numeric data", although the other labels were words.

R271. *Labels of mixed types ended in an error of numpy.* An array of objects with numbers and with text that spells a number passed the check of `create_dataset`, because each object converts to a float. The sorting then failed.

### F-109 The encoders for windows read rows without a window and the CNN reads a kernel of an even size

**Why.** The owner answered the points 19 and 27 on 27 Dec 2026. The session asked whether `nmi.Model(encoder='gru')` should run on rows without a window. It said "The network would read each row as a single time step." The session also asked whether `nmi.Model(encoder='cnn', kernel_size=4)` should run. It said "The kernel would read 4 samples, as it does for `'tcn'`." The owner wrote "b. yes" and "d. yes". The items 3 and 4 are faults that the session found while it tested this step.

1. *GRU and LSTM refused rows without a window (R143).* The call stopped with "Model(encoder='gru') needs rows with a time axis." Every other encoder for windows reads such rows as windows of one sample. So did `gru` for the rows of Y under the encoder of X.
2. *The CNN encoders refused a kernel of an even size (R175).* The call stopped with "nmi.Model(kernel_size=...) must be an odd number, so that the kernel centres on its sample. It is 4." The decoder of these encoders read `kernel_size=4` as 5 without a message (R272).
3. *`extract_embeddings` refused the rows that trained the network (R273).* A network of `nmi.mi(x, y, model=nmi.Model(encoder='tcn'))` on rows of the shape (600, 3) stopped on the same rows.
4. *A class of the caller got its settings by place in a difference (R274).* `nmi.mi` builds the class of `Model(custom_encoder=...)` with its settings by name. `conditional_mi`, `interaction_information` and `transfer_entropy` passed them by place. Both example classes of the part "Custom encoders and critics" of `reference/USING.md` stopped there with an error such as "MyEmbedding.__init__() takes from 3 to 4 positional arguments but 5 were given".

**Rule.** The answers of the owner are the rule for the items 1 and 2. Principle 3 of `plan/part2/README.md` covers the decoder of item 2. It says "A setting that is accepted is read." Item 3 follows two sentences of `reference/USING.md`. The first is "Already windowed 2-D data get a last axis of size 1." The second says of `extract_embeddings` that "the rows must have the form of the rows that the network was trained on". Item 4 follows tutorial 05. It says of the class of the caller that the library "constructs the class as `YourClass(input_dim, hidden_dim=..., embedding_dim=..., n_layers=...)` with the same names that you write in `Model(...)`".

**Change.**

1. The check of the time axis in `_prepare` of `neural_mi/engine.py` and the class attribute `needs_time_axis` are gone.
2. `SameConv1d` and `SameConv2d` of `neural_mi/models/embeddings.py` are convolutions that keep the length of the window or the size of the image for a kernel of every size. The CNN encoders and their decoders are built from them. `_check_odd_kernel` is gone. So is the line of the decoders that made an even kernel one larger.
3. `_rows_of` of `neural_mi/models/io.py` gives rows of two axes the axis of the window when the network was trained on windows of one sample.
4. `BranchedEncoder` passes `hidden_dim`, `embedding_dim` and `n_layers` by name.

**Tests.** `tests/test_models.py` compares the calls on rows without a window with the calls on windows of one sample. It also compares the two convolutions with those of torch for five sizes of the kernel. `tests/test_cnn2d.py` and `tests/test_decoders.py` cover the images and the decoders. `tests/test_embedding_extraction.py` gives the rows of the training to the saved network of each encoder and to the network of a joint term. `tests/test_branched_encoder.py` builds one network from two classes that take their settings in different orders and compares four quantities.

**Pages.** `reference/USING.md` says how the encoders for windows read rows without a window. `reference/PARAMETERS.md` says where a kernel of an even size reads. `reference/INTERNALS.md` and `reference/TESTING.md` follow the code. Tutorial 05 showed that a recurrent encoder raises an error for rows without a time axis. Its cells 4, 14 and 15 have the new reading, and the output of cell 14 comes from a new run.

**Numbers.** One kind of call that ran before gives another number. It has a decoder beside `Model(custom_critic=...)`, one of the encoders `'cnn'` and `'cnn2d'`, and an even `kernel_size`. The kept script gives the mean over 8 repeats. For `kernel_size=4` it was 0.5465 ± 0.0462 bits before the step, the value of `kernel_size=5`. It is 0.5287 ± 0.0420 bits after the step. For `kernel_size=3` it is 0.5418 ± 0.0443 bits.

**Done when.** A call on rows without a window gives the numbers of the call on windows of one sample under every encoder for windows. A CNN with a kernel of an even size keeps the length of the window.

**As executed.** The session ran 318 calls before and after the step. The calls pass rows without a window, windows and images to nine encoders. They cover the three critics, the decoders, seven sizes of the kernel and the quantities that are a difference. The step changes 71 of the calls. Each of the 71 stopped before the step. The kept script `established/audit_before_release_probes/the_rows_and_the_kernels_of_the_encoders.py` has six parts with their output before and after the step.

*Points that the practice of the library settles.*

1. GRU and LSTM read an image as a window with one value for each pixel. The call warns about it. `reference/USING.md` said this of the other four encoders that read images in this way.
2. An even kernel gets one zero more at the end of the window than at its start. `padding='same'` of torch does the same.
3. The blur of the augmentations keeps its kernel of an odd size. `reference/MESSAGES.md` gives the reason "A kernel of an odd size has the value itself at its centre."

*Checks.* The whole suite ran on the code of this step together with the steps up to F-111. The record of the step F-111 has its numbers.

### The findings of the step F-109

The step repairs R143, R175 and the three entries below. The library had these faults before the step.

R272. *The decoder of a CNN read an even `kernel_size` as one larger.* `_conv_stack` of `neural_mi/models/decoders.py` added one to an even size and gave no message. Only a call with `Model(custom_critic=...)` reached this line, because the encoder of the library stopped first.

R273. *A saved network refused the rows of its training.* This was so for each encoder of windows, `'cnn'` included. The MLP reads rows with and without the axis of the window.

R274. *A class of the caller got its settings by place in a difference.* A class with the arguments `(input_dim, embedding_dim, hidden_dim, n_layers)` got the two widths in exchange. It stopped with an error of torch when the widths differed.

### F-110 The permutation test runs on the pairs of the channels of one recording

**Why.** The owner answered the point 24 on 27 Dec 2026. The session asked whether `permutation=True` with `pairwise=True` on one recording should run. It said "The test would move the first channel of each pair and leave the second in place." The owner wrote "c. yes". The items 2 and 3 are faults that the session found while it tested this step.

1. *The test stopped on the pairs of one recording (R157).* The call stopped with "permutation=True needs a second signal, because the null moves `x` against it. The pairs of the channels of one recording move together and leave no null to compute."
2. *The trials of a pair had two floats of numpy as their key (R275).* The dict and the JSON file of a result wrote the key of the pair (0, 1) as "(np.float64(0.0), np.float64(1.0))". The table of the result has the channels 0 and 1.
3. *A trial gave advice about a setting that the call had (R276).* In a call with `both_directions=True` the log of each trial said "both_directions=True would also estimate the other order of each pair."

**Rule.** The answer of the owner is the rule for item 1. Item 2 follows `reference/USING.md`. It says of the trials that they are "a dict keyed by the axis value" where a configuration has an axis. Item 3 follows principle 5 of `plan/part2/README.md`. It says of a message "It says what the call received and what the library needs".

**Change.**

1. `shift_x` of `neural_mi/analysis/permutation.py` gives the plan of a trial the recording in place as Y beside the moved X. `RowPlan.replace` of `neural_mi/data/plan.py` can add this stream. `Call.pairs_of_one_signal` says for the whole call that the pairs are channels of one recording. A second flag, `lagged`, says that a lag gives the two orders of a pair different values. `check_requests` of `neural_mi/validation.py` lost the refusal.
2. `attach_nulls` reads the table of the result by records. A record keeps the type of each column.
3. The line of the log about the other order of a pair belongs to the call alone.
4. `check_circular_room` and `_move_stream` had a branch for rows that are a list. Every signal but a spike population is an array there since the step F-107, so the branch is gone.

**Tests.** The class `TestThePairsOfOneRecording` of `tests/test_permutation.py` has 25 kinds of calls. Each gives the estimates, the p-values and the trials of the call that takes the recording as both signals. Each also gives the estimates of the call without the test. Three more tests compare the p-values with known values of the information, and one tests a pair in the other order. `tests/test_counts_of_the_messages.py`, `tests/test_settings_not_read.py` and `tests/test_modifiers.py` cover the messages and the number of networks. The two tests of the earlier refusal are gone.

**Pages.** `reference/USING.md` says what a trial moves for the pairs of one recording and shows a call. `reference/MESSAGES.md`, `reference/PARAMETERS.md`, `reference/INTERNALS.md` and `reference/TESTING.md` follow the code.

**Numbers.** No number of a call that ran before changes.

**Done when.** A call on the pairs of one recording gives the estimates of the call without the test. Its trials and p-values are those of the call that takes the recording as both signals with the same list of pairs.

**As executed.** The session ran 181 kinds of calls on the pairs of one recording. They cover twelve forms of a recording, the four functions that take `pairwise`, both shuffles, three settings of the lag, KSG, the Gaussian estimator and networks whose windows move or stay. The estimates, the trials and the p-values are those of the recording passed twice, to the last digit. The estimates are also those of the call without the test. The session then compared the code before and after the step on the same 181 calls, once with the recording as both signals and once without the test. No table and no trial changes. The kept script `established/audit_before_release_probes/the_permutation_test_on_the_pairs_of_one_recording.py` compares the estimates and the p-values with known values.

*Points that the practice of the library settles.*

1. X moves once in a trial for all pairs, as it does for the pairs of two signals. A spike population therefore moves as a whole.
2. A trial leaves the signal of `given` in place, as it does in every other call.
3. Without a lag, `pairwise=True` lists each pair of one recording once with the smaller channel first. The trial then moves the smaller channel. A list such as `pairwise=[(1, 0)]` moves channel 1.

*Checks.* The whole suite ran on the code of this step together with the steps up to F-111. The record of the step F-111 has its numbers.

### The findings of the step F-110

The step repairs R157 and the two entries below. The library had these faults before the step.

R275. *The trials of a pair had two floats of numpy as their key.* `attach_nulls` read each row of the table as a series of one type, so the whole numbers of the channels became floats. A lookup with `(0, 1)` found the trials. The text of the key in a JSON file named a type of numpy.

R276. *A trial gave advice about a setting that the call had.* A trial estimates one direction of transfer entropy, whatever `both_directions` says. The producer of the pairs then logged the line for a call without this setting.

### F-111 All pairs of channels share one clock, and a pair keeps the windows of its own spike trains

**Why.** The owner answered the point 39 on 27 Dec 2026 with "I'd go with C for problem 1". In C the windows of all pairs start at the same times. Each pair keeps the windows in which both of its own neurons fired. Before the step a pair read other windows when the windows moved at each epoch than when they stayed (R263). The items 7 and 8 are faults that the session found while it wrote this step.

1. *The windows.* When the windows moved, the windows of a pair started with the later of its two first spikes. When they stayed, a pair kept every window in which any neuron of the recording fired. A third neuron then changed the estimate of the pair.
2. *The trials of the permutation test.* When the windows moved, each trial cut the windows of a pair again after it had moved the first train.
3. *The rows under `equalize_rows=True`.* When the windows moved, the pairs kept different numbers of rows.
4. *The message about dropped windows.* It counted the windows in which any neuron of the recording fired. A pair kept fewer.
5. *The pairs under `nmi.Spikes(drop_bursty_neurons=True)`.* When the windows moved, the pairs included the neuron that the setting leaves out. When they stayed, the other neurons got new numbers.
6. *Two neurons that never fire in one window.* The call stopped when the windows moved. It returned an estimate for them when the windows stayed.
7. *The spike slots (R277).* A row of spike times has one slot for each spike of the fullest window. When the windows stayed, a pair had the slots of the fullest neuron of the recording.
8. *The counts under `equalize_rows=True` (R278).* When the windows moved, `result.repeats` counted the windows that were left after the cut.

**Rule.** The answer of the owner is the rule for the items 1 and 4. The practice of the library settles item 5 (see the list below). Four written sentences settle the other items.

- `plan/part2/README.md` says that `estimate`, `lag` and `pairwise` "are one procedure. It estimates the quantity once, at each lag of a list, or for each pair of channels of a list." A pair is therefore the call of its two channels in everything but the clock. This settles the spike slots, the categories, the trials and two neurons without a common window. The call on two such trains stops as well.
- `reference/INTERNALS.md` says of a trial "The null is therefore built from exactly the rows that the observed value was built from."
- `reference/PARAMETERS.md` says of `equalize_rows` that every point of a grid "keeps as many rows as the point with the fewest rows has: its first ones."
- `reference/USING.md` says of the counts "`equalize_rows=True` keeps only the first rows of a value of a list, but the value still reports every window of its recording."

**Change.**

1. `PairsOfAPlan` of `neural_mi/analysis/pairwise.py` replaces `pair_plans`. It reads the grid of the plan of the call. The plan says for each neuron in which windows it fired (`Fired` of `neural_mi/data/plan.py`). A pair reads its two channels in the windows that it keeps (`RowPlan.with_streams`). `RowPlan(start=...)` had one use, the clock of a pair of two silent neurons, so it is gone.
2. A trial gives the move to the producer of the pairs, as it did for the pairs of a quantity over time. Each pair moves its first channel. The step F-110 had moved X once for all pairs.
3. `_prepare` of `neural_mi/engine.py` counts the rows of the pair with the fewest windows. The message about dropped windows, the data check, the small-sample warning and the room of a circular shift describe this pair and name it.
4. A pair without a window stops the call before any work. The error names a list of pairs that runs. The error for a listed pair with a neuron that `drop_bursty_neurons=True` leaves out names the neuron.
5. `estimate.stream_records` had no other use and is gone.

**Tests.** `tests/test_windows_of_the_pairs.py` is new and has 98 tests. They compare a pair with windows that numpy cuts and with the call of its two channels, both for windows that move and for windows that stay. A test of `tests/test_plan.py` stated the clock of a pair of two silent neurons. After the step it states the clock of the recording. A test of `tests/test_permutation.py` stated how the plan of a trial reads the second channel. A test of the new file replaces it.

**Pages.** `reference/USING.md` describes the windows of the pairs in the part `pairwise` and shows how a caller reads their number. `reference/MESSAGES.md` has an entry for the new message. `reference/PARAMETERS.md`, `reference/INTERNALS.md` and `reference/TESTING.md` follow the code.

**Numbers.** The kept script `established/audit_before_release_probes/the_pairs_of_channels_on_one_clock.py` has the output before and after the step. The table gives the pair (a, b) of its three trains.

| Windows | Before the step | After the step | Windows that numpy cuts |
|---|---|---|---|
| that move (the default) | 0.4284 bits, 400 windows | 0.4627 bits, 399 windows | 0.4627 bits, 399 windows |
| that stay | 0.5911 bits, 1173 windows | 0.4632 bits, 400 windows | 0.4632 bits, 400 windows |

The first row changes because the windows start at another time. Over 200 recordings the two clocks give 0.3559 and 0.3532 bits. The difference is 0.0027 ± 0.0042 bits (`the_clock_of_a_pair_of_spike_trains.py`). The step changes the pairs of spike trains in `mi` and in `conditional_mi`. It also changes the pairs of labels whose windows stay. They had a column for each category of the recording. After the step they have the categories of their two channels. The Gaussian estimator gives the same number for them up to rounding. KSG adds its noise to every column, so its number changes. The pairs of samples and the pairs of a quantity over time keep their numbers.

**Done when.** A pair gives the estimate of the windows that numpy cuts from the first spike of the recording on and in which both of its trains fired. A pair of trains that start and end together gives every number of the call on the two trains.

**As executed.** The session made three comparisons and ran the calls of the step on the code before and after it.

- 2240 estimates of pairs of spike trains equal the estimates of the rows that numpy cuts. The cases are one recording, two recordings and a third signal, the Gaussian estimator and KSG, two lags, overlapping windows, silent windows dropped or kept and recordings with and without `duration`.
- 332 pairs of trains with one common first spike and one common last spike give the estimates, the counts and the trials of the call on the two trains, to the last digit. The cases include both shuffles and trained networks.
- 1428 pairs of the other kinds of signals give the numbers of the call on their two channels in the same way. They are samples, time stamps with jitter, rows, labels under each `encoding_method` and each `reading_method`, and pairs of two kinds of signals.
- 617 calls ran on the code before and after the step. 293 give the same result. The 324 others are pairs of spike trains, pairs of labels whose windows stay, and window counts under `equalize_rows=True`.

*Points that the practice of the library settles.*

1. Under `equalize_rows=True` every pair keeps as many windows as the pair with the fewest, as every point of a grid does.
2. A neuron that `nmi.Spikes(drop_bursty_neurons=True)` leaves out is in no pair. The other neurons keep the number that they have in the data. The rule compares all neurons of the recording, because the median that it reads is one over the neurons.
3. A message about the rows describes the pair with the fewest windows, as the warning about the chunks of a ladder names the smallest chunk (`reference/MESSAGES.md`).
4. The pairs of a quantity over time keep every window of the recording, as `reference/USING.md` says of these quantities.

*Checks.* The whole suite ran on a copy of the tree with the steps F-108 to F-111. 7352 tests passed and 4 were skipped. The 2312 checks of `established/rules_as_checks.py` have no failure. The 1690 calls that this script records and the 142 calls of `established/wider_record_of_calls.py` return what they returned after the step F-107. A call takes longer where the windows stay, because each pair cuts its own windows there. For the 780 pairs of 40 trains of 1800 s the time rose from 1.0 to 1.6 s for spikes in bins and from 1.2 to 4.1 s for spike times. Where the windows move, the same call on spikes in bins took 1.9 s before the step and 1.7 s after it.

### The findings of the step F-111

The step repairs R263 and the two entries below. The library had these faults before the step.

R277. *A third neuron changed the spike slots of a pair whose windows stay.* The rows of the pair had as many slots as the fullest neuron of the recording. The empty slots change an estimate of KSG. Over five recordings the mean of the pair was 0.190 bits in the recording of the two neurons. It was 0.135 bits beside a third neuron that fires 8 times per second. After the step it is 0.190 bits in both.

R278. *The window counts of the pairs described the rows after the cut of `equalize_rows=True`.* This was so for windows that move, for every kind of signal. Two window sizes of 0.4 s and 0.8 s on 600 samples gave 74 built windows for each size. The recording has 149 windows of the first size and 74 of the second.

### F-112 The labels of a categorical signal are numbered in sorted order, whatever their type

**Why.** The owner answered the point 37 on 27 Dec 2026 with "For problem 3, i'd go with way 2 as well, as it's the consistent way with the library". In way 2 the column of a label is its place in the sorted list of the labels that occur in the signal. Before the step this was so for words, dates and floats, but an integer label was its own column (R242). The rows of integer labels then had an empty column for each number that is no label. Three faults followed.

1. *The empty columns count as dimensions of a row.* The Gaussian estimator needs more rows than dimensions, so it stopped calls that run for the same labels as floats. A rigorous ladder lost its rung of the smallest chunks for the same reason.
2. *KSG adds its noise to each column, and a network reads each column.* The estimates therefore depended on the numbers that name the labels.
3. *Negative labels and labels above 2147483647 stopped the call.* The same labels ran as floats.

The session found the entry R279 while it wrote the step. The line of the log about the labels was written again for each pair of channels and for each trial of the permutation test.

**Rule.** The answer of the owner is the rule for the labels. For the function that numbers them, principle 1 of `plan/part2/README.md` says "Each concept is defined in one place, and every other place reads it from there." For the line of the log, the same page has the rule "*One message for a call.*"

**Change.**

1. `number_labels` of `neural_mi/data/processors/categorical.py` gives the numbers of the labels and the width of the rows. It replaces `relabel_categorical_data` and `category_width`. A chunk of a recording takes the numbers of the whole recording, as it did for words.
2. The two refusals of an integer label are gone together with their reason.
3. `say_label_numbers` of `neural_mi/data/plan.py` writes the line of the log beside the other messages about the rows of a call. It lists the labels in the order of their columns. Labels that are the numbers 0, 1, 2 and so on get no line.

**Tests.** `tests/test_labels.py` compares integers with gaps with the numbers 0 to 3 for its 16 calls under each of the three encodings. It has six more forms of integer labels. It checks the columns of two channels with different labels and the line of the log for six kinds of labels and for the pairs of a call. `tests/test_data_processors.py` checks the number of a label in a signal and in a part of it. The test of the chunks in `tests/test_plan.py` has labels with gaps. Its first chunks have only the last label, so that a chunk that numbers its own labels fails the test. Before the step they had only the first label. The tests of the two refusals are gone.

**Pages.** `reference/USING.md` says how the labels are numbered. It also says how to build the rows of two recordings with different labels for one saved network. `reference/PARAMETERS.md`, `reference/MESSAGES.md` and `reference/TESTING.md` follow the code.

**Numbers.** The kept script `established/audit_before_release_probes/integer_labels_as_codes_or_as_places.py` has the output before and after the step.

| Integer labels | Before the step | After the step |
|---|---|---|
| 0, 1, 2 | 3 columns, network 0.508 bits | 3 columns, network 0.508 bits |
| 3, 5, 9 | 10 columns, network 0.510 bits | 3 columns, network 0.508 bits |
| -1, 0, 1 | the call stops | 3 columns, network 0.508 bits |
| 1001, 1002, 1003 | 1004 columns, network 0.504 bits | 3 columns, network 0.508 bits |

The exact information is 0.510 bits. The Gaussian estimator returns 0.530 bits for windows of one trial in every case that runs. For windows of 4 trials under `full_trajectory` it returns 2.165 bits. Before the step it refused the labels 1001, 1002 and 1003 there, because the rows had 4020 dimensions and the call had 374 windows.

An estimate changes for integer labels with gaps and for integer labels that do not start at 0. It also changes for a pair of channels when a channel lacks some of the labels of the signal. The labels 0, 1, 2 and so on without a gap keep every number.

**Done when.** A call on labels of any type gives the result of the call on the numbers 0, 1, 2 and so on that stand for the same labels in sorted order.

**As executed.** 3201 calls ran on the code before and after the step. They are 97 calls under each of the three encodings with eleven kinds of labels. The calls include the three estimators, windows that move and windows that stay, both routes of a row plan, labels at their time stamps, lags, pairs, rigorous ladders and permutation tests.

- The labels 0 to 3, floats, words, dates and booleans give the same results before and after the step. The messages differ only in the line about the labels.
- The labels 1 to 4 and the labels 2, 5, 9 and 12 give the results of the labels 0 to 3 after the step in all 582 calls. 548 of these results are new. 34 of the calls stopped before the step.
- A signal whose second channel has only two of the four labels changes in 49 calls. All of them estimate pairs of channels. After the step the 291 calls give the results of the same labels as words.
- The largest change of a Gaussian estimate is 0.08 bits. It belongs to a rigorous ladder whose rungs of the smallest chunks had failed before the step. Without a ladder it is 4 · 10⁻¹⁰ bits. KSG changes by up to 0.97 bits and a network of one epoch by up to 0.0015 bits.

*Points that the practice of the library settles.*

1. The labels 0.0, 1.0 and 2.0 and booleans got the line of the log before the step. They get none after it, because each of them is its own number.
2. In a pair of channels each channel has the columns of its own labels, because a pair is the call of its two channels (F-111).
3. The column of a label depends on the labels that occur in the signal. The rows of two recordings with different labels therefore need one call of `create_dataset`, so that one saved network can read both. This was so for words before the step. The session told the owner about this cost before the answer.

*Checks.* The whole suite ran on a copy of the tree with this step. 7369 tests passed and 4 were skipped. The 2312 checks of `established/rules_as_checks.py` have no failure. The 1690 calls that this script records and the 142 calls of `established/wider_record_of_calls.py` return what they returned after the step F-111. A call on the pairs of many channels of integer labels takes a little longer, because each pair sorts its labels. For the 780 pairs of 40 channels of 18000 labels the time rose from 1.8 to 2.1 s where the windows move and from 1.6 to 2.1 s where they stay.

*Checks after the steps F-107 to F-112.* The five tutorials and the notebook of the figures run from start to end. They print the numbers that they printed after the step F-106. The documentation site builds without a warning. The examples of `README.md`, `reference/ANATOMY.md` and `reference/USING.md` run, with the one exception that the step F-106 explains. `established/networks_against_exact_values.py` gives the estimates that it gave after the step F-106. `established/rows_of_every_path.py` stopped at first, because it read the column of an integer label as the label itself. It reads the place of the label among the labels of its signal since this step. Its 121 lines are the lines from after the step F-106. All of its 280 cases follow the rule of their kind of signal.

### The finding of the step F-112

The step repairs R242 and the entry below. The library had this fault before the step.

R279. *The line of the log about the labels was repeated for each pair and for each trial.* A call on the 6 pairs of 4 channels of words wrote it 13 times. With 2 trials of the permutation test it wrote it 37 times. After the step it writes the line once. A call with a list of window sizes or of lags writes the line for each value, as it writes its other lines about the rows.

### F-113 `coding_precision` corrupts every value of a continuous signal

**Why.** The function left a value of exactly 0 of a continuous signal as it was (R9, point 2). In a window of spike times a 0 marks an unused slot, and a 0 in a bin says that no spike fell into it. In a continuous signal a 0 is a measurement, such as the speed of an animal at rest. The curve of a signal with many zeros therefore fell more slowly than the curve of the same signal plus a very small number. The owner answered the point on 28 Dec 2026. Every value of a continuous signal is corrupted.

**Rule.** The answer of the owner is the rule. `reference/USING.md` says "Both methods corrupt only the entries that contain a measurement." The step applies this sentence to a value of 0 of a continuous signal.

**Change.** `_empty_value` of `neural_mi/analysis/precision.py` gives no empty value for a continuous signal and for an array without a record. The library reads such an array as a continuous signal in its other places, for example where it scales the input of an encoder. `corrupt` of `neural_mi/data/corruption.py` then changes every entry. Spike times, spikes in bins and labels keep their empty value.

**Tests.** `tests/test_precision.py` checks the empty value of each kind of signal. A new test has a signal that is 0 in half of its samples, as rows, as an array with a window and as a record. No entry of it stays as it was. Its curve agrees with that of the signal plus 0.000001. It runs under both methods.

**Pages.** `reference/USING.md`, `reference/PARAMETERS.md` and `reference/TESTING.md` follow the code. `reference/USING.md` also says what happens to rows of spike times that a call receives as a plain array. Their unused slots are corrupted, because the array does not say that it contains spike times. The page names `nmi.Spikes(...)` with a `window_size` for such a signal.

**Numbers.** The signal of the kept script `established/audit_before_release_probes/the_small_points_that_wait.py` is 0 in half of its samples. The table gives its curve at the level 0.5 in bits. The clean data give 1.25 bits.

| Method | Before the step | After the step | The signal plus 0.000001 |
|---|---|---|---|
| `'noise'` | 1.10 | 0.41 | 0.40 |
| `'rounding'` | 1.20 | 0.00 | 0.00 |

**Done when.** No entry of a continuous signal keeps its value at a level above 0.

**As executed.** The same calls ran on the code before and after the step for spike times, spikes in bins, labels and a continuous signal without a zero, under both methods. Their curves are the same to the last printed digit.

### F-114 `extract_embeddings` stops when a setting of `model` differs from the saved one

**Why.** A setting of `extract_embeddings(path, x, y, model=...)` took the place of the saved one without a message (R76, point 5). `nmi.Model(activation='tanh')` then gave other embeddings than the network that was trained. `nmi.Model(hidden_dim=8)` stopped in torch with a list of the shapes of the weights. The owner answered the point on 28 Dec 2026. The call stops and shows both values.

**Rule.** The answer of the owner is the rule. It follows the answer of 15 Dec 2026 on a `sample_rate` that disagrees with the time stamps. For a setting that the call does not read, principle 3 of `plan/part2/README.md` says "A setting that the chosen path does not read produces a warning that names it."

**Change.** `_refuse_other_settings` of `neural_mi/models/io.py` compares each setting of `model` with the settings that the file has. It runs before the network is rebuilt.

1. A setting of Y that the file does not have is the setting of X. `norm_layer='auto'` and `norm_layer='none'` are one value. A list and a tuple of the same widths are one value.
2. A class that the file could not store has no value to compare, so the class of the call takes its place as before.
3. `max_rows_at_once` and `warn_first_layer_parameters_above` can differ. They do not describe the network, and the call reads them.
4. A setting that only a training reads, such as `mi_weight` or `use_decoder`, produces the warning about settings without an effect (R280).

**Tests.** `tests/test_embedding_extraction.py` has a new class. Six settings with another value stop the call with both values. The saved values give the same embeddings for four networks. `max_rows_at_once` bounds the rows that an encoder reads at once. Two settings of the training are named in the warning.

**Pages.** `reference/USING.md` says what `model` is for and which two settings can differ. The docstring of the function and `reference/TESTING.md` follow the code.

**Numbers.** The kept script `established/audit_before_release_probes/the_small_points_that_wait.py` measured the change of the embeddings on the code before the step. An embedding changed by up to 0.849 with `activation='tanh'`. The embeddings had a standard deviation of 0.107. The call stops after the step.

**Done when.** No setting of `model` that describes the network changes an embedding.

**As executed.** Every field of `nmi.Model` was given to seven saved networks, at another value and at the saved one. The networks are an MLP, a GRU, a hybrid critic with settings of its own for Y, an MLP with a list of widths, a class of the caller, such a class defined inside a function, and a custom critic. The saved values give the same embeddings as a call without `model`. Another value stops the call unless the field is one of the settings of item 3 or item 4. For the class that is defined inside a function, another class runs, because the file has only its name.

### The finding of the step F-114

The step repairs R76 and the entry below. The library had this fault before the step.

R280. *`extract_embeddings` took settings that nothing reads without a word.* `nmi.Model(mi_weight=2.0)`, `use_decoder`, the weights of the reconstruction and the output activations of the decoders belong to a training. The function rebuilds the critic alone, so none of them had an effect. Principle 3 asks for a warning.

### F-115 The last row of an epoch joins the batch before it when it would be a batch of its own

**Why.** An epoch takes its training rows in batches of `batch_size` rows. When the number of training rows was one more than a multiple of `batch_size`, the last batch had one row (R80, point 6). SMILE, TUBA and NWJ have no value on a batch of one row, because it has no negative. Their networks then failed to train and the call returned no estimate. A batch norm stopped the call with an error of torch, because one row has no spread. The owner answered the point on 28 Dec 2026. The row joins the batch before it.

**Rule.** The answer of the owner is the rule. The number of batches of an epoch is read in two places, so principle 1 of `plan/part2/README.md` applies to it. "Each concept is defined in one place, and every other place reads it from there."

**Change.** `training_batches` and `n_training_batches` of `neural_mi/training/split.py` give the batches of an epoch and their number. The trainer and the choice of a device read them. No other batch changes, and the order of the rows stays the same.

**Tests.** `tests/test_training_of_a_network.py` has a new class. It checks the batches of 2 to 59 rows for four sizes. It trains InfoNCE, SMILE, TUBA, NWJ and an encoder with a batch norm on 144 rows and checks that each step reads 129 rows.

**Pages.** `reference/PARAMETERS.md` says in the row of `batch_size` what happens to a row that is left. `reference/TESTING.md` follows the tests.

**Numbers.** The table gives the estimates of eight epochs in bits, with a random split and batches of 128 rows. 143, 144 and 145 rows leave 128, 129 and 130 training rows.

| Rows | InfoNCE, before | InfoNCE, after | SMILE, before | SMILE, after | Batch norm, before | Batch norm, after |
|---|---|---|---|---|---|---|
| 143 | 0.0111 | 0.0111 | 0.0112 | 0.0112 | 0.0187 | 0.0187 |
| 144 | 0.0201 | 0.0111 | no estimate | 0.0112 | the call stops | 0.0187 |
| 145 | 0.0225 | 0.0225 | 0.0203 | 0.0203 | 0.0526 | 0.0526 |

The number of a call changes only when its training rows leave one row over. InfoNCE changes there as well, because an epoch has one step less. The value of InfoNCE on one row is 0 whatever the network gives, so that step moved the weights only by the memory of the optimizer.

**Done when.** No training step reads a single row while the training has two rows or more.

**As executed.** 45 calls ran on the code before and after the step. They have 143, 144, 145 and 286 rows under four estimators, a batch norm, a variational encoder, a conditional MI, a blocked split, batches of two rows and `dimensionality`. One more call has spike times. Every call whose training rows leave no single row returns the same number.

### F-116 `custom_quantity` leaves out a signal that no group of the spec reads and warns

**Why.** `nmi.custom_quantity(data, spec)` read every signal of `data`. This included a signal that no group of `spec` names (R221, point 34). The rows contain only the samples that every signal has, so a shorter unread signal changed the estimate. An unread signal could also change the step of the grid, and one with NaN or without a clock stopped the call. The owner answered the point on 28 Dec 2026. The call leaves the signal out and warns.

**Rule.** The answer of the owner is the rule. For the function that both callers use, principle 1 of `plan/part2/README.md` says "Each concept is defined in one place, and every other place reads it from there."

**Change.**

1. `signals_of_spec` of `neural_mi/data/offsets.py` gives the signals that a group reads. It warns about the others in one message. A group that names a signal that `data` lacks is refused there. The message lists every signal of `data`.
2. `engine._call_quantity` asks it before the call reads a signal, so the checks of the signals, the grid and the record of the call see only the signals that the spec reads.
3. `neural_mi.data.build_offset_arrays` takes the same `data` and `spec` and asks it as well. An unread signal of another length stopped it before the step.

**Tests.** `tests/test_messages_of_the_data.py` has a new class. It compares the call with and without the unread signal for a shorter array, NaN, a record of another rate, an array beside records with a clock and spikes in long bins. It checks both functions, the message for two such signals and the refusal of a name that `data` lacks. Two tests of the refusal of different lengths had a spec that reads only one of their two signals. They read both signals after the step.

**Pages.** `reference/USING.md`, `reference/MESSAGES.md`, `reference/TESTING.md` and the docstrings of the two functions follow the code.

**Numbers.** `x` and `y` have 400 samples and the Gaussian estimator returns 1.126364 bits for them.

| The unread signal `w` | Before the step | After the step |
|---|---|---|
| 300 samples | 1.096893 bits | 1.126364 bits |
| Spikes in bins of 0.5 s beside records of 10 Hz | 1.169920 bits | 1.126364 bits |
| 400 values of NaN | the call stops | 1.126364 bits |
| No clock beside records of 10 Hz | the call stops | 1.126364 bits |

**Done when.** A signal that no group reads changes no estimate and stops no call.

**As executed.**

*A point that the practice of the library settles.* The question to the owner named `custom_quantity`. `build_offset_arrays` follows the same rule, because its docstring says that `custom_quantity` runs a spec "the same way". No array that it returned before the step changes.

### F-117 Every call reads an array of one axis as one channel

**Why.** `nmi.mi(x, y)` refused two arrays of one axis and named the column `data[:, None]`. The functions over time refused them as well. A call with a window, a record of a signal, `ksg_mi`, `gaussian_mi` and `build_offset_arrays` read such an array as one channel (R268, point 41). The steps F-67 and F-91 stated the refusal. The owner answered the point on 28 Dec 2026. Every call reads such an array as one channel.

**Rule.** The answer of the owner is the rule. The first decision of `CLAUDE.md` says the same in general. Its words are "The library refuses only what it cannot do." The change is made in one function, because principle 1 of `plan/part2/README.md` says "Each concept is defined in one place, and every other place reads it from there."

**Change.**

1. `signal_array` of `neural_mi/data/arrays.py` makes a column of an array of one axis. Every signal of a call passes this function.
2. `_column` of `neural_mi/data/plan.py` and the same lines of `neural_mi/data/offsets.py` made this column in two more places. Both are removed.
3. `DataValidator` loses the refusal and its argument `over_time`. Only the refusal read the argument.
4. `_has_trained_channels` of `neural_mi/models/io.py` loses the case of an array of one axis.

**Tests.** `tests/test_forms_of_the_numbers.py` has a new class. In each place that takes the samples of a signal, an array of one axis gives the result of its column in every form of the numbers. Twelve calls of the functions give the table of the columns, for such signals alone and beside a column. `tests/test_embedding_extraction.py` checks `extract_embeddings` with a network of one channel and with the network of a joint term. The tests of the refusal are removed.

**Pages.** `reference/USING.md`, `reference/PARAMETERS.md`, `reference/TESTING.md` and the docstrings of `mi`, `create_dataset` and `extract_embeddings` follow the code.

**Numbers.** `x` and `y` are arrays of 600 numbers. The Gaussian estimator gives the values.

| Call | Before the step | After the step | The two columns |
|---|---|---|---|
| `nmi.mi(x, y, estimator=gaussian)` | the call stops | 0.009120 bits | 0.009120 bits |
| `nmi.mi(x, y, lag=[0, 1], estimator=gaussian)` | the call stops | 0.009120 and 0.493470 bits | 0.009120 and 0.493470 bits |
| `nmi.transfer_entropy(source=x, target=y, history_window=2, estimator=gaussian)` | the call stops | 0.487352 bits | 0.487352 bits |
| `nmi.mi(x, y, window_size=3, estimator=gaussian)` | 1.220118 bits | 1.220118 bits | 1.220118 bits |
| `nmi.data.create_dataset(x, y).x_data` | shape `(600,)` | shape `(600, 1, 1)` | shape `(600, 1, 1)` |

**Done when.** No call refuses an array of one axis for its shape, and each such array gives the result of its column.

**As executed.**

*Checks.* 28 calls ran on the code before the step and on the code after it, with arrays of one axis and with columns. No call on columns changes. No call on arrays of one axis that ran before the step changes its number.

*A point that the practice of the library settles.* A message that names the shape of such an array names the shape of its column. `nmi.dimensionality(x)` needs two channels and says "`x` has the shape (600, 1)". The same call with a window said this before the step.

### F-118 The windows of spikes end inside the recording

**Why.** A window of spike times or of spikes in bins could reach beyond the end of its recording (R8, point 1). In a recording from 0 to 10 s, windows of 3 s with a step of 1 s gave 9 windows for spikes. The last one ended at 11 s. Samples and labels gave 7 windows. Their last one ended at 9 s. The part of a window beyond the end contains no spike, so the count of such a window is too low. The owner answered the point on 28 Dec 2026. The windows of spikes stay inside the recording as well.

**Rule.** The answer of the owner is the rule. It agrees with `reference/USING.md`: "A window is kept only where every signal has data." `reference/PARAMETERS.md` says where a recording of spikes ends: "Without `duration` it ends at the last spike".

**Change.**

1. `window_starts_end` of `neural_mi/data/processors/base.py` gives the last time at which a window of spikes starts. This time is one window before the end of the recording. A tolerance keeps the last window when only rounding puts its end beyond the recording.
2. The docstrings of `RowPlan.unread` and of `SpikeTrains.get_temporal_extent` describe the windows after the step.

**Tests.** `tests/test_plan.py` has the new class `TestEveryWindowLiesInsideTheRecording`. It compares the windows of six recordings from 0 to 10 s with starts that are computed by hand. It does so for five pairs of a window and a step, for windows that move and for windows that stay. It also checks two signals under three lags, the bins of a function over time and the refusal of a recording that is shorter than a window. The counts of windows in the other files of tests follow the step.

**Pages.** `reference/USING.md`, `reference/PARAMETERS.md`, `reference/MESSAGES.md` and `reference/TESTING.md` follow the code. The two sentences about windows that reach beyond the end are removed.

**Numbers.** The first table gives the number of windows in a recording from 0 to 10 s and the end of the last window. The first spike lies at 0 s and the last one at 9.99 s. Windows that move keep one step free at the end.

| Window and step | Samples and labels | Spikes before the step | Spikes after it, `duration=10` | Spikes after it, no `duration` |
|---|---|---|---|---|
| 3 s and 1 s, windows that stay | 8, 10 s | 10, 12 s | 8, 10 s | 7, 9 s |
| 1 s and 1 s, windows that stay | 10, 10 s | 10, 10 s | 10, 10 s | 9, 9 s |
| 1 s and 0.5 s, windows that stay | 19, 10 s | 20, 10.5 s | 19, 10 s | 18, 9.5 s |
| 3 s and 1 s, windows that move | 7, 9 s | 9, 11 s | 7, 9 s | 6, 8 s |
| 1 s and 1 s, windows that move | 9, 9 s | 9, 9 s | 9, 9 s | 8, 8 s |

The second table gives calls on two populations of three neurons that were recorded for 300 s. The first spike lies after 0 s.

| Call | Before the step | After the step |
|---|---|---|
| Counts in bins of 0.5 s, windows of 1 s, Gaussian | 299 windows, 0.6860 bits | 298 windows, 0.6848 bits |
| The same with `duration=300` | 299 windows, 0.6860 bits | 298 windows, 0.6848 bits |
| Windows of 3 s with a step of 1 s and `duration=300` | 299 windows, 2.6888 bits | 296 windows, 2.6991 bits |
| Counts beside samples at 10 Hz | 298 windows, 0.9167 bits | 298 windows, 0.9167 bits |

A recording of spikes starts at its first spike. The time from this spike to 300 s is shorter than 300 windows of 1 s, so the call with `duration=300` loses its last window as well.

**Done when.** No window of a call ends after the end of a recording that it reads.

**As executed.**

*Checks.* 963 random plans of spikes, samples and labels ran with several windows, steps and lags. No window reaches beyond the end of a signal. No plan has fewer windows than its recording has room for. 17 calls ran on the code before the step and on the code after it. No call without spikes changes. A call on spikes loses only the windows that reached beyond the end.

*A test of the step F-116.* A test of `tests/test_recorded_rows.py` gives `custom_quantity` two signals and a spec that read only one of them. After the step F-116 the call leaves the other signal out, so it no longer stopped as the test expects. The spec of the test reads both signals after this step.

### F-119 The pages say how far a result can depend on the number of workers

**Why.** `reference/USING.md` said that a seeded call "returns the same numbers at any `n_workers`". `reference/PARAMETERS.md` said the same. Each worker gets an equal share of the CPU threads, and the last digits of a sum depend on the number of threads. A training on wide data can carry this difference into the estimate (R108, point 8). The owner answered the point on 28 Dec 2026. The pages say this and name `OMP_NUM_THREADS`.

**Rule.** The answer of the owner is the rule. `plan/part2/README.md` says "The pages follow the code in the same commit."

**Change.** No code changes. The docstring of `threads_per_worker` in `neural_mi/parallel.py` names the effect.

**Tests.** No test changes. `tests/test_reproducibility.py` compares one worker with two to a relative 0.001.

**Pages.** The part "Workers and seeds" of `reference/USING.md` gives the example of the kept script. The entries of `n_workers` and of `seed` in `reference/PARAMETERS.md` lead to it.

**Numbers.** The kept script `established/audit_before_release_probes/the_threads_of_a_worker.py` trains four networks on 2000 samples of 5000 channels. The table gives the estimates in bits.

| Workers | The share of the threads | `OMP_NUM_THREADS=6` |
|---|---|---|
| 1 | 8.295168, 8.275237, 8.340394, 8.002383 | 8.295168, 8.275237, 8.340394, 8.002383 |
| 2 | 8.295168, 8.275237, 8.340394, 8.002383 | 8.295168, 8.275237, 8.340394, 8.002383 |
| 4 | 8.292247, 8.275237, 8.340389, 8.002386 | 8.295168, 8.275237, 8.340394, 8.002383 |

With `OMP_NUM_THREADS=1` the estimates are 8.295174, 8.047977, 8.340388 and 8.002388 bits at any of the three numbers of workers.

**Done when.** No page says that the numbers of a call are the same at any number of workers.

### F-120 A masked value stops the call like every other missing value

**Why.** A masked array of numpy marks values that are missing or wrong. The array still contains the number under the mask, and a call read this number without a word (R267, point 40). One masked value of 1e10 in 1000 samples of two channels gave 1.13 bits. The data before the value was set give 2.22 bits. The owner answered the point on 28 Dec 2026: "Okay, don't use masked bad values".

**Rule.** The answer of the owner is the rule. `reference/USING.md` says how a call treats a missing value: "A call refuses a signal that holds a value that is NaN or infinite before any work."

**Change.**

1. `plain_numbers` of `neural_mi/data/arrays.py` turns a masked array into a plain one. Each place where a call takes numbers passes them through this function. A masked value becomes NaN. Among words it becomes None and among dates it becomes NaT. The library already refuses these values. An array whose mask marks no value runs as before.
2. The refusal says "1 value that is NaN, infinite or masked". The texts about the values of a transform and of a function for the interpolation keep "NaN or infinite", because the library computed these values.
3. The values that a function for `interpolation_method` returns pass `plain_numbers` as well.
4. `extract_embeddings` refuses a missing value (R281).

**Tests.** `tests/test_forms_of_the_numbers.py` checks a masked value in each of the 25 places where a call takes numbers. In the same places it checks an array whose mask marks no value. A second test checks a list of masked rows, masked words and the rows of a saved network.

**Pages.** `reference/USING.md` says that a masked value counts as missing and gives the two ways to remove it.

**Numbers.** `y` is `x` with noise. Both have 1000 samples of two channels. The KSG estimator gives the values.

| `x` | Before the step | After the step |
|---|---|---|
| The data | 2.2191 bits | 2.2191 bits |
| One value set to 1e10 | 1.1265 bits | 1.1265 bits |
| The same value masked | 1.1265 bits | the call stops |
| `x.filled(0)` | 2.2239 bits | 2.2239 bits |
| The 999 samples without a masked value | 2.2231 bits | 2.2231 bits |

**Done when.** No call reads a number that a mask covers.

### The finding of the step F-120

The step repairs R267 and the entry below. The library had this fault before the step.

R281. *`extract_embeddings` gave NaN for a row with a missing value and said nothing.* Every other function refuses such a value, as `reference/USING.md` says. The check of `extract_embeddings` read only the type of the values. The step F-120 gives it the check of the other functions.

### F-121 The ranks of KSG follow the values, and noise only sets the order of equal values

**Why.** KSG scaled each column to unit variance, added noise of 1e-8 standard deviations and then took the ranks (R164, point 26). One value far from the others makes the standard deviation of its column large. The noise was then larger than the distances between the other values, so it set their order. One sample of 1e10 in a recording of 2000 samples changed the estimate from 1.13 to 0.05 bits without a warning. The owner answered the point on 28 Dec 2026. The noise only decides between equal values.

**Rule.** The answer of the owner is the rule. `reference/THEORY.md` said of the ranks: "A monotone change of one column then leaves the estimate unchanged". After the step this sentence is true for every monotone change at a given exclusion window.

**Change.** `prepare` of `neural_mi/estimators/ksg.py` takes the ranks of the values themselves. The noise is read only where two values of a column are equal. It is the same noise as before, so equal values keep their order. With `gaussianize=False` nothing changes. Every value still gets noise of 1e-8 standard deviations, because this noise also separates equal distances. Two independent permutations of evenly spaced values gave an estimate that was higher by 0.007 to 0.013 nats when only equal values got noise.

**Tests.** `tests/test_ksg.py` compares the estimate of a column with the estimates of three monotone changes of it and with a largest value of 1e10, each under two seeds. All of them are one number.

**Pages.** `reference/THEORY.md` describes the ranks, the noise and the values without the ranks.

**Numbers.** `b` is `a` with noise, 2000 samples each. The table gives `ksg_mi(a, ..., exclusion_window=0)` in bits.

| Second variable | Before the step | After the step |
|---|---|---|
| `b` | 0.4882 | 0.4882 |
| `b ** 21` | 0.3587 | 0.4882 |
| `b ** 41` | 0.0963 | 0.4882 |
| `b` with its largest value set to 1e10 | 0.0371 | 0.4882 |

**Done when.** An estimate with `gaussianize=True` depends only on the ranks of the values and on the exclusion window.

**As executed.**

*Checks.* 180 direct calls ran on the code before the step and on the code after it, with 200, 2000 and 20000 rows. The data were normal, lognormal, floats of 32 bits, counts, partly equal values, a constant channel, an offset of 1e9, one broken sample and two powers. No call with `gaussianize=False` changes. With the ranks, the calls on up to 2000 rows change only for the broken sample and the powers. On 20000 normal rows some values lie closer together than 1e-8 standard deviations. The estimate then changes in the sixth digit, from 0.698428 to 0.698430 nats.

*The exclusion window.* `exclusion_window='auto'` measures the autocorrelation of the values. A change of a column can therefore still change the window. The page names the exclusion window for this reason.

### F-122 A channel is constant by its own values and not beside the largest channel

**Why.** The library called a channel constant when its spread was no more than 1e-8 of the largest spread of its signal (R150, point 23). A channel in a small unit beside a channel in a large one was therefore "constant". The check warned that it carries no information, and the networks and KSG left it unscaled. The Gaussian estimator read it. For a magnetic field in tesla beside a voltage in volts, a network gave 0.4718 bits. With both channels in one unit it gave 0.9364 bits. The exact value is 1 bit. The owner answered the point on 28 Dec 2026. A channel is compared with its own values.

**Rule.** The answer of the owner is the rule. `reference/PARAMETERS.md` says that the input is scaled "so that an estimate does not depend on the units of the data". Principle 1 of `plan/part2/README.md` gives the form of the change: "Each concept is defined in one place, and every other place reads it from there."

**Change.**

1. `constant_channels` of `neural_mi/transforms.py` compares the spread of a channel with the size of its own largest value. The share is 1e-12. A constant that comes out of a computation varies by about 1e-16 of its size. A channel with an offset stays a varying one until its offset is 1e12 times its spread.
2. `constant_columns` says the same of an array of rows. It replaces `columns_without_variance`, which had a judgement of its own. The Gaussian estimator, the exclusion window of KSG and the ranks of KSG read it.
3. The transforms set a constant channel to 0. Before the step a computed constant kept its rounding after they had centred it. Four helper functions of the module are gone.

**Tests.** `tests/test_preprocessing.py` checks which of nine channels are constant. It compares each estimator on two channels in one unit and in the units 1e-13 and 2e-5. It also checks that each transform sets a computed constant to 0.

**Pages.** The entry of the warning in `reference/MESSAGES.md` says when a channel is constant.

**Numbers.** The kept script `established/audit_before_release_probes/a_channel_in_a_small_unit.py` gives the estimates in bits. The exact value is 1 bit.

| Units of the two channels | Estimator | Before the step | After the step |
|---|---|---|---|
| 1 and 1 | network | 0.9364 | 0.9364 |
| 1e-13 and 2e-5 | network | 0.4718 | 0.9366 |
| 1e-13 and 2e-5 | KSG | 1.0008 | 1.0008 |
| 1e-13 and 2e-5 | Gaussian | 0.9851 | 0.9851 |

KSG gave 0.5185 bits in the small unit before the step F-121. The ranks of KSG read no unit after that step.

**Done when.** No estimate depends on the unit of a channel beside another channel.

**As executed.**

*Checks.* 143 calls ran on the code before the step and on the code after it. They cover eleven pairs of channels, three estimators and five transforms. The calls that change have a channel in a small unit, a computed constant or one sample of 1e10. For the last kind the call warned that the other channel is constant. It does not do so after the step.

### F-123 A direct call of KSG without a seed draws its noise from a seed that no caller chooses

**Why.** `ksg_mi` and `ksg_cmi` draw tie-breaking noise. A direct call without `seed` drew it from the seed 0 (R148, point 22). Data from `np.random.default_rng(0)` can be the same numbers as this noise. The noise orders the equal values of Y, so Y then follows X. The owner answered the point on 28 Dec 2026. A call without `seed` uses one fixed seed that nobody picks by chance.

**Rule.** The answer of the owner is the rule. The functions of the library already avoid the fault. `neural_mi/seeds.py` mixes the seed of a call with the name of each draw.

**Change.** `_NOISE_SEED` of `neural_mi/estimators/ksg.py` is a number of 19 digits. The docstring of `ksg_mi` says that `seed` must differ from the seed that drew the data.

**Tests.** `tests/test_ksg.py` calls `ksg_mi` without a seed on fifteen signals from five small seeds and a constant Y. Each estimate is below 0.1 nats.

**Pages.** No page names the seed.

**Numbers.** `x` is the second signal that `np.random.default_rng(0)` draws. It has 1000 samples. `y` is `x` with noise. The table gives `ksg_mi(..., exclusion_window=0)` in nats.

| Signals | Before the step | After the step |
|---|---|---|
| `x` and a constant | 5.6511 | 0.0575 |
| The counts `np.round(2 * x)` and `np.round(2 * y)` | 1.1657 | 0.3880 |
| `x` and `y` | 0.3668 | 0.3668 |

With the seeds 1 to 5 the counts give 0.317 to 0.386 nats.

**Done when.** A direct call without `seed` gives no information between a signal of `np.random.default_rng(0)` and a constant.

**As executed.** *A point for the owner.* A direct call that names the seed of the data still has the fault. `ksg_mi(x, constant, seed=0)` gives 5.6511 nats after the step. The point 42 of the points that wait for the owner describes it.

### F-124 A call takes a NumPy number as the width of the hidden layers

**Why.** `nmi.Model(hidden_dim=np.int64(16))` stopped every call that trains a network (R282). The error was "The truth value of an empty array is ambiguous". The check of the settings without an effect asked whether `hidden_dim` is an empty list with `hidden_dim == []`. NumPy turns this comparison into an empty array.

**Rule.** `reference/INTERNALS.md` says of the check of the values: "It takes a NumPy number as the number of Python." It continues: "The call then reads each value as a value of Python". Every other setting follows this rule.

**Change.** `no_widths` in `neural_mi/models/embeddings.py` says whether a value is an empty list of widths. `neural_mi/validation.py` and `neural_mi/models/factory.py` use it in place of their own comparisons.

**Tests.** `tests/test_wrong_values.py` calls `nmi.mi` with a NumPy number as `hidden_dim` and as `hidden_dim_y`.

**Pages.** No page changes.

**Numbers.** A script gave 105 settings once as a number of Python and once as a number of NumPy. These settings are the numbers of the groups, of the records of the signals and of the functions. Before the step `hidden_dim` and `hidden_dim_y` stopped the call. After the step both forms give the same result for every setting. The 105 calls with a number of Python give the same results before and after the step.

**Done when.** A call takes a NumPy number wherever it takes a number of Python.

**As executed.** As described. The fault came up while the tests of the settings were written for the small test suite.

### The finding of the step F-124

The library had this fault before the step.

R282. *A NumPy number as `hidden_dim` or `hidden_dim_y` stopped a call with an error of NumPy.* A loop such as `for width in np.array([16, 32])` gives such numbers. The message named neither the setting nor what the call takes.

### F-125 A function over time gives no warning about a window, and a warning names no distance that is only rounding

**Why.** `nmi.transfer_entropy` on a source of 100 Hz and a target of 50 Hz with `interpolation_method='linear'` warned "In samples of the signal `target`, window_size=0.01 is 0.5. Each window takes 1 sample." (R283). The user had written no window, and the function takes none. The rows of such a function lie on a grid that steps by the shortest time step of its signals. The plan of these rows keeps this step as its window. The warning took it for a window of the call. A second part of the same warning gave a distance that is only the rounding of the times (R284). A call with `window_size=0.05` and `step_size=0.04` on a recording with a pause said "A window starts up to 7.10543e-15 away from the first sample that it reads."

**Rule.** `reference/MESSAGES.md` says of this warning: "The warning gives each such setting with the value that you wrote". `reference/USING.md` says: "A function over time takes no window". For the distance, `reference/MESSAGES.md` says: "A size within a hundredth of a sample of a whole number counts as that number, because a period is often measured."

**Change.** `RowPlan` of `neural_mi/data/plan.py` takes `over_time`. `_prepared_rows` of `neural_mi/data/create.py` sets it for the grid of a function over time. The plan of such a grid leaves the warning out. `_samples_note` gives a distance only when `whole_number` does not count it as 0.

**Tests.** `tests/test_rows.py` calls `nmi.transfer_entropy` on two signals with two rates and checks that no warning comes. It also reads the warning of two calls with a window. The windows of the first call start on samples and those of the second do not.

**Pages.** No page changes. The three quoted sentences describe the library after the step.

**Numbers.** A script made 61 calls before and after the step. Seven of its ten calls over time lose the warning. Six of its calls with a window lose the sentence about the distance. Every estimate, every error and every other warning is the same. None of the 1690 calls of `established/rules_as_checks.py` and none of the 142 calls of `established/wider_record_of_calls.py` returns something else.

**Done when.** The warning names a window only when the caller wrote one. It gives a distance only when the distance counts as a part of a sample.

**As executed.** As described. The fault came up in the warnings that the small test suite printed.

*Bins that change.* A function over time counts spikes in bins of the time step when the bins of the caller are longer. The warning "bin_size=0.15 in nmi.Spikes() of `target` is longer than 0.1, the shortest time step of the signals." says so. It comes before and after the step. Eleven more calls over time ran on both versions, ten of them with a signal of spikes. Four of them lose the warning about a window. Every other message and every value is the same.

### The findings of the step F-125

The commit `a483f36` of the step F-71 has both faults, so no later step of the audit made them.

R283. *A function over time warns about a window that nobody wrote.* The warning about the size of a window in samples names `window_size` with the time step of the grid. It comes when a signal with an interpolation is slower than the grid, and before the error of a call without an interpolation. `window_size` is no argument of a function over time.

R284. *The same warning gives a distance of the size of a rounding error.* It comes on the grid in time when each window starts on a sample, as with windows of 0.05 s and a step of 0.04 s on a signal of 50 Hz.

### F-126 A direct KSG call draws its noise from a seed of its own

**Why.** `ksg_mi` and `ksg_cmi` drew the noise that orders equal values from `np.random.default_rng(seed)`. Data from `np.random.default_rng(0)` and the noise of `seed=0` can then be the same numbers (point 42). For the second signal of this generator and a constant, `ksg_mi(x, constant, seed=0)` gave 5.65 nats. The two share no information.

**Rule.** The owner agreed on 28 Dec 2026 to the suggestion of point 42. `neural_mi/seeds.py` mixes the seed of a call with the name of each draw. A direct KSG call follows this rule after the step.

**Change.** `_noise_generator` in `neural_mi/estimators/ksg.py` takes its generator from `seeds.generator` with the role `'KSG noise'`. A call without a seed keeps its fixed seed. The seed of a direct call passes the check that the seed of `nmi.mi` passes, because the mixing reads a whole number.

**Tests.** `test_the_noise_that_orders_equal_values_is_no_copy_of_the_data` in `tests/test_estimators.py` also runs with `seed=0`. This case fails on the code before the step.

**Pages.** The docstring of `ksg_mi` had the sentence "Give another seed than the one that drew the data". The sentence is gone. "Parallelism and seeds" of `reference/INTERNALS.md` lists the noise of KSG among the draws.

**Numbers.** Every KSG estimate with a seed changes on data with equal values. `nmi.mi` with KSG hands its own seed to these functions, so its estimates on such data change as well. Data without equal values give the same number for every seed.

**Done when.** `ksg_mi(x, constant, seed=0)` gives less than 0.1 nats for data from `np.random.default_rng(0)`.

**As executed.** As described. The call gives 0.00 nats.

*Checks of F-64 and F-126.* The calls of `established/rules_as_checks.py` and of `established/wider_record_of_calls.py` ran before and after the two steps. None of the 2312 checks fails. 198 of the 1690 calls and 0 of the 142 calls return something else. 196 of the 198 use KSG on a constant channel (F-126). The other two read labels at random times (F-64). The package was built and installed into an empty folder. The example of `README.md` runs there, and the 598 tests that do not read the repository pass. The documentation site builds without a warning.

## The cleaning step of 28 Dec 2026

The owner asked for this step on 28 Dec 2026. It comes after the fixes of the library and before the final cleaning. The owner wrote: "Just make sure that there are no residual comments of production left in the code itself like fix f98 or things like that. The second part is that the test suite has grown uncontrollably with a lot of very specific tests that were good for a case or something during the development but it's not really a needed test. I want to prune all the unnecessary tests in the library even if it threw away 90% of what we have a now. I want a representative test suite for the core of the library itself, not the development." The session described a small suite and the way to choose its tests. The owner answered: "That seems like a reasonable plan, the test suite was very useful for the development, but maybe we need a simpler one for the final clean product. I'm fine combing and restructuring the suite as needed so that it's clean and makes sense."

### The check of the fixes before the cleaning

| Check | Result |
|---|---|
| The whole test suite at `9d5ae6a`, after the step F-123 | 7530 passed, 4 skipped and 5 failed, in 365 s. The five failures are the stored numbers of the calls on spikes. The step F-118 takes one window from each of these calls (149 to 148 windows). The commit `ef47475` writes the five numbers again |
| `established/rules_as_checks.py` at the same commit | 2312 checks on 1690 calls, none fails |
| The calls of this script against their record after the step F-112 | 80 of the 1690 calls differ. 50 of them read spikes and have one window less (F-118). The other 30 stop with a message that has the added word "masked" (F-120) |
| The calls of `established/wider_record_of_calls.py` against their record after the step F-112 | 14 of the 142 calls differ. Each of them reads spikes and has one window less (F-118) |
| The whole test suite at `dfca7a0`, after the step F-124 | 7535 passed, 4 skipped, none failed, in 362 s |
| The calls of the two scripts at `dfca7a0` against their record at `9d5ae6a` | None of the 1690 calls and none of the 142 calls returns something else |

### The comments of the code

A search of the comments and the docstrings of the package for the names of the steps, for the words of the notes and for an earlier form of the library found one sentence. The docstring of `neural_mi/messages.py` said that a message names no earlier form of the library. The commit `ef47475` takes this sentence out.

### The test suite

The commit `dfca7a0` is the last one with the test suite of the development. The steps of the part "The fixes" name test files and tests of that suite. The table compares it with the suite that replaces it. Both ran with eight processes on the same machine.

| | the suite of the development | the suite after this step |
|---|---|---|
| test files | 119 | 21 |
| test functions | 2832 | 340 |
| tests that run, because a function can run on several inputs | 7539 | 642 |
| lines | 43416 | 3215 |
| time | 362 s | 33 s |
| lines of the library that run | 98 % | 89 % |

`reference/TESTING.md` lists what each file covers. The session chose the tests in three ways.

1. Each public function runs on data whose information is known exactly. The rows of each kind of signal are compared with rows that are known from the data. Two calls that ask for the same thing are compared.
2. The session measured which lines of the library the tests run. It added a test for the parts of the core that no test ran. The lines that no test runs include the code inside a worker process, the report on the memory of a call, less common wordings of a message and rare forms of an argument.
3. The session put faults into copies of the library and ran the tests on each copy.
   - *A repair taken out.* Twelve steps from F-66 to F-124 can still be taken out of the library alone. The suite fails without the step in eleven cases. The twelfth is F-101. Without it a warning about the split names another number of rows. No test reads this number.
   - *A random fault.* In 98 copies one operator, one condition or one number was changed at a random place of the code. The first version of the suite failed on 40 of them. The session read the other 58 faults and added tests. The suite with these tests failed on 22 more. The session judged the remaining 36 by reading the code. 17 of them change nothing that a usual call returns, such as a limit that moves by one value or a default that no call reads. 14 change a word or a number of a message. Five change a case that no test has, such as the default seed of a generator.

The session also ran the tests with the training seeds 1 to 6 in place of 0. It left out the tests of the pages and of the package, which train no network, and two tests that compare the seed of a call. At first two tests failed. The test of the warning about a small difference of large terms failed with the seed 2, because the warning has a second form. The test of the number of shared dimensions failed with the seed 3. The first of the two takes both forms after the change. The second has more rows. With the change every test passed with each of the six seeds.

### The checks that left the test suite

The list has the checks on the development itself. The tests of a single repaired case are not listed.

- *The files that a user receives name no note of the development and no earlier name of a setting.* `established/traces_of_the_development.py` has this check. A session runs it before a push.
- *Each name follows the grammar of the names.* `reference/INTERNALS.md` states the grammar in the part "The name of a setting". `tests/test_settings.py` checks two of its rules. The full list of the rules with the settings that each one covers is `tests/test_setting_names.py` at `dfca7a0`.
- *The numbers of 66 calls are stored.* The stored numbers are in `tests/characterisation/snapshot.json` at `dfca7a0`. The two scripts of the first table compare more calls between two commits.
- *The signature of each public function is stored.* `reference/USING.md` and `reference/PARAMETERS.md` list the arguments, and `tests/test_docs_drift.py` compares them with the code.
- `established/result_keys_census.py` reads the stored numbers, and `established/flow_map.py` reads the layer test. Both run at `dfca7a0`.

### Other versions of Python

The new suite ran once on Python 3.12 (torch 2.13.0) and once on Python 3.11 (torch 2.12.0, numpy 2.3.5) of the same machine. On 3.12 one test failed, because it compared two optimisers with almost equal settings. After the change of the session the test uses a setting with a larger effect. On 3.11 the test of the figure with t-SNE ended the process. The function `TSNE` of scikit-learn ends the process of that installation without this library as well, once torch has multiplied two matrices. The tests before this one passed, and the other tests of its file passed in a run of their own.

### The checks after the cleaning

The checks of the pages and of the notebooks ran on the commit `1ba9e35` of the step F-125. The commits after it change tests only.

| Check | Result |
|---|---|
| The documentation site | It builds without a warning |
| The examples of `README.md`, `reference/ANATOMY.md` and `reference/USING.md` | They run, with the one exception that the step F-106 explains |
| `established/rows_of_every_path.py` | It prints the 121 lines of its docstring |
| `established/networks_against_exact_values.py` | Its 26 estimates are the ones from after the step F-112 |
| The five tutorials and the notebook of the figures | Each of the six ends without an error. Every cell prints the same lines as after the step F-112 |
| The test suite at `ffe2ac9` on Python 3.13 | 644 passed |
| The same suite on Python 3.12 | 643 passed and one was skipped, because this installation has no torchvision |
| The same suite at `ffe2ac9` on a tree without the files that `main` does not have | 644 passed |

Four scripts of `established/` stopped, because they gave `resolve_streams` an argument that it does not take. The session took the argument out of each. One of them, `label_readers_after_the_third_round.py`, needed a second line for a plan whose rows cannot move. The four scripts run.

A look through the lists of all steps found one open step of the library, F-64. The session measured it again. `6_audit_fixes.md` has the numbers under the step. The owner answered its two points on the same day.

### What waits for the final cleaning

- `.github/workflows/tests.yml` says in a comment that the suite takes 10 to 16 minutes for each job. The step changed one line of this file. After the step the job of the tree of `main` names the two test files that read the files of the repository.
- `CLAUDE.md` names `python -m pytest -m "not slow"`. No test has this mark after the step, so the command runs every test.

## The final test of 28 Dec 2026

The owner asked for this test on 28 Dec 2026: "why don't you give the library a final clean test, probably with fresh or targeted agents (wether smaller models or big ones as needed)?" Ten agents tested the library at the commit `da6b443`. None of them had seen the work before. Each one had a copy of the library, the pages of a user and one field to test. They reported 48 findings. 38 of them are different ones. The session ran the scripts of the findings again and judged each finding by the written rules. The steps F-127 to F-135 repair 36 of them. One stays as it is. One waits for the owner.

### What the ten agents tested

| Field | What the agent compared | Findings |
|---|---|---|
| A user with spike trains | The calls of a normal analysis on spikes with a known delay, beside a signal of behaviour that has a pause: MI, lags, transfer entropy, pairs, rigorous fits, permutation tests, saved networks and saved results | 1 |
| A user with continuous signals | The Gaussian estimator on autoregressive signals against formulas of the agent for ten functions, the identities between the quantities, units, time stamps, lags, rigorous fits and the messages of plausible wrong calls | 1 |
| Wrong and unusual inputs | Wrong values for the signals, for the shared arguments and for the settings of every group | 7 |
| Messages and results | The messages of `reference/MESSAGES.md` against calls that raise them, and the numbers in the figures against the numbers in the results | 2 |
| `reference/USING.md`, first half | Its statements and its examples against runs of the library | 5 |
| `reference/USING.md`, second half | The same, together with `reference/ANATOMY.md` | 3 |
| Numbers | The twelve functions of a quantity against exact values, and KSG against a version that the agent wrote | 6 |
| Rows of continuous signals and of spikes | About 600,000 windows of continuous signals and 960,000 windows of spikes against a reader that the agent wrote from the sentences of the page | 7 |
| Rows of labels | About 620,000 windows of 4,700 random cases against a reader of the agent | 6 |
| The changes of the package since the last review | 300 recordings of spikes that the agent counted by hand, 3,000 random splits, 348 pairs of channels against calls on the two channels, saved networks of 16 architectures and about 1,400 random combinations of settings | 10 |

### What the agents confirmed

- With the Gaussian estimator, the twelve functions of a quantity agree with their exact values within the noise of the sample. The smooth signals of the section "The ridge of the Gaussian estimator" are the exception. With KSG the largest gap is 4 %, for `mi_rate` on 3000 samples.
- KSG gives the same values as the version of the agent for 1, 3, 4 and 10 neighbours.
- No window of spikes had a wrong count or a wrong time. In the random cases of labels at lag 0, no row had a wrong label.
- The rows of the chunks of a rigorous fit are the rows of the whole call. X and Y stay paired when the windows move. Each pair of channels gives the value of the call on its two channels.
- The p-values of the permutation test are uniform on independent signals.
- A result in bits and the same result in nats agree in every number. A saved network returns the embeddings of its call.

### What became of the findings

| Step | Different findings | What was wrong |
|---|---|---|
| F-127 | 1 | A `sample_rate` beside time stamps switched the time stamps off |
| F-128 | 2 | The lag and the first window of two signals that start a part of a sample apart |
| F-129 | 2 | The rounding of time stamps as large as Unix time decided which sample a window reads |
| F-130 | 3 | Windows started in a pause or ended after a recording |
| F-131 | 2 | `equalize_rows=True` cut nothing in a call without a list and recorded a wrong lag |
| F-132 | 5 | Texts of messages and of a summary |
| F-133 | 7 | Wrong inputs stopped without a message of the library or ran |
| F-134 | 2 | The recorded lag and the messages about samples |
| F-135 | 12 | Statements of the pages |
| none | 1 | A scheduler class of torch without its required arguments stops with the message of torch. This stays. The step F-57 says of the two dicts of the optimizer and of the scheduler: "The two dicts of torch stay as they are, because torch is the one place that knows its arguments (principle 1)" |
| F-138 | 1 | The default `ridge_fraction=1e-6` of the Gaussian estimator was too large for smooth signals. The owner chose 1e-12, because the choice changes numbers |

`established/rows_of_the_final_test.py` shows eight of the faults in rows and lags on data whose right rows are known. Its docstring has the output before the steps and after them.

### The ridge of the Gaussian estimator

The estimator adds `ridge_fraction` to the diagonal of the correlation matrix. The numbers below come from `established/the_ridge_of_the_gaussian_estimator.py`. They are in bits, and each one is the mean of three seeds. The first six lines are transfer entropies with 20,000 samples. The first four are calls on two oscillations with 1000 samples per second and a history of 3 samples. Their exact values are 0.0020, 0.0253, 0.2286 and 0 bits. The other two are calls on white noise behind a Butterworth filter of second order with a history of 10 samples. The reference of the six lines is a regression by least squares on the same rows. The reference of the two MI lines is the estimate without a ridge after the redundant channels are removed.

| Call | Reference | 1e-6 (default before F-138) | 1e-8 | 1e-10 | 1e-12 |
|---|---|---|---|---|---|
| Transfer entropy, oscillations of 16 Hz | 0.0020 | 0.0020 | 0.0020 | 0.0020 | 0.0020 |
| Transfer entropy, oscillations of 8 Hz | 0.0265 | 0.0452 | 0.0267 | 0.0265 | 0.0265 |
| Transfer entropy, oscillations of 3 Hz | 0.2479 | 0.0072 | 0.2059 | 0.2583 | 0.2480 |
| Transfer entropy, oscillations of 3 Hz without a lagged effect | 0.0001 | 0.0069 | 0.0002 | 0.0001 | 0.0001 |
| Transfer entropy, signals filtered to 4 to 8 Hz, 1000 samples per second | 0.1791 | 0.0204 | 0.1001 | 0.1770 | 0.1791 |
| Transfer entropy, signals filtered to 4 to 8 Hz, 250 samples per second | 0.4621 | 0.3600 | 0.4562 | 0.4620 | 0.4621 |
| MI of 8 and 4 channels, one channel twice | 1.8251 | 1.8251 | 1.8251 | 1.8251 | 1.8251 |
| MI of 8 and 4 channels, common average removed on each side | 1.6953 | 1.6953 | 1.6953 | 1.6953 | 1.6953 |

The call gives no warning in any line. With `ridge_fraction=0` the last two calls stop, because their covariance is singular.

A smaller ridge has two costs. The first one is the bias of few rows. The default hides a part of it. Two independent signals that are filtered to 4 to 8 Hz give 0.33 bits at 1e-6 and 0.94 bits at 1e-12, in 2000 windows of 50 samples. White noise gives 0.92 bits there with either ridge. The second one is the rounding of the values to 32 bits. The common average was removed from 64 channels on each side, and 10,000 was added to every value. In 2000 rows the MI is 6.06 bits at 1e-6 and 6.10 bits at 1e-12. Without the added constant it is 6.06 bits with either ridge. A ridge below 1e-12 is too small for channels that are mixtures of fewer signals. On 200 channels on each side that mix 20 signals, the MI is 10.12 bits at 1e-6 and at 1e-12, and 10.41 bits at 1e-13.

`5_api_pages_release.md` says of this estimator that "The owner has seen neither the names nor the defaults". The session suggests a default of 1e-12. On a copy of the library with this default, the 2312 checks of `established/rules_as_checks.py` pass. 641 of its 1690 calls change, each by less than 0.0002 bits. The owner agreed on 28 Dec 2026. The step F-138 has the change. It also shows that the second cost can be larger than the numbers above.

### F-127 The time stamps say when the samples of a signal with a sample rate were taken

**Why.** A signal can have both time stamps and a `sample_rate`. The library accepts a rate within 1 % of the rate of the time stamps. It then cut the windows of the signal by sample number, unless a sample was missing. The time stamps were not read. A camera is an example. Its file says 30 frames per second, but it runs at 29.97. After 600 s, a window by sample number starts 0.6 s away from its place. X is a signal of 100 Hz with a correlation time of about 0.1 s. Y is the signal of such a camera. It records the same process with noise. `nmi.mi(X, Y, window_size=0.1)` with the Gaussian estimator gave 0.083 bits with `sample_rate=30` and 5.110 bits without the rate.

**Rule.** W-13, item 11 of `4_data_training.md`: "Make the check of the route read the time stamps of a stream that has them." The rule in detail of `README.md`, item 4: "A user whose samples are regular and whose stamps are wrong passes `sample_rate` and no time stamps." The check read the time stamps for a hole only.

**Change.** `grid.stream_period` treats the time stamps of a signal with a rate as it treats those of a signal without one. Windows are cut by sample number only when each interval is one period and each stamp lies where its number puts it, within a hundredth of a period. Every other signal with time stamps is read on the grid in time. The rate still gives the period. `plan._reasons_unread` loses its case for a signal with a rate on irregular time stamps, because no such signal is cut by sample number after the step.

**Tests.** `test_the_time_stamps_say_when_the_samples_of_a_signal_with_a_rate_are` in `tests/test_rows.py`. It fails on the code before the step.

**Pages.** `reference/USING.md` ("Units of time") and `reference/PARAMETERS.md` (`sample_rate`) say that the time stamps give the time of each sample beside a rate. `reference/INTERNALS.md` says it for the row plan.

**Numbers.** They change for a signal that has a rate and time stamps off the clock of this rate. The change has two forms. A clock that runs faster or slower than the rate reads other samples. A clock with small errors reads the same samples, but on the grid in time. There, a step that is no whole number of samples stays a duration, `gap_factor` is read and the last window can differ. The same signal without its rate had these readings before the step.

**Done when.** A signal with a rate and time stamps gives the rows that it gives without the rate, apart from what the exact period changes.

**As executed.** As described. A script of the session built 39,880 plans of two signals with 25 kinds of clocks on the code before and after the step. 1,074 plans differ. Each of them has a rate beside time stamps that are not exactly regular. The example gives 5.110, 5.099 and 5.124 bits for three seeds, as it does without the rate. Two cameras of 30 and 29.97 frames per second, both with `sample_rate=30`, give 4.744, 4.708 and 4.741 bits, as they do from their time stamps alone.

### The finding of the step F-127

The library had this fault before the step.

R285. *A `sample_rate` beside time stamps switches the time stamps off.* `nmi.Continuous(y, timestamps=t, sample_rate=30)` with time stamps at 29.97 Hz pairs samples that lie up to 0.6 s apart after 600 s. No message says so.

### F-128 A lag and the first window follow the time stamps when two signals start a part of a sample apart

**Why.** Two signals on regular clocks can start a part of a sample apart. The call cuts both by sample number, as long as the starts lie less than about half a sample apart. Two things then came from the sample numbers alone.

*The lag.* It was rounded to whole samples without the distance between the two starts. X and Y have 10 samples per second. X starts at 0 s and Y at 0.03 s. With `lag=0.26`, a window of X at the time t reads Y at t + 0.26 s. The samples of Y lie at t + 0.23 s and at t + 0.33 s, so the first one is nearer. The call rounded 2.6 samples to 3 and read the sample at t + 0.33 s. The same call with one missing sample in the recording takes the grid in time. It read the sample at t + 0.23 s.

*The first window.* It started at the first sample of X even when another signal started later. X has 1000 samples per second from 0 s on. Y has one sample per second from 0.4 s on. The first window of 5 s paired X from 0 s with Y from 0.4 s.

**Rule.** `reference/USING.md` on `lag`: "A signal that is read by its samples starts each window on the sample that a start at the time t + lag reads. This is the nearest sample, or the earlier one at a tie." The same page on the grid: "The grid starts at the latest start among the signals and ends at the earliest end." `6_audit_fixes.md` has the rule for the first signal: "The grid starts on the first sample of X at or after the latest start of the signals." The grid in time follows these sentences. Windows that are cut by sample number did not.

**Change.** `RowPlan._rows_unfold` starts the grid at the first sample of the first signal at or after the latest start (`grid.first_sample_from`). The first window of each signal starts with the sample that this start reads (`grid.nearest_index`). A lag moves the start before it is read. `row_lags` and the warning about a lag give the number of samples between the two readings. A chunk of a plan starts with the first sample of each of its parts, as before.

**Tests.** Two tests in `tests/test_rows.py`. `test_a_lag_between_two_samples_reads_the_nearest_sample` has the example of the lag. `test_rows_start_where_the_latest_signal_starts` has a second case with a start 0.3 samples later. Both fail on the code before the step.

**Pages.** `reference/INTERNALS.md` says how both ways of cutting the rows set the first window and the lag. The pages of a user had the right sentences.

**Numbers.** They change for two signals on regular clocks that start a part of a sample apart. A lag can then read the next or the previous sample. One window at the start can go. Every other call keeps its rows.

**Done when.** The lag of the example reads the sample at t + 0.23 s. The first window of the second example starts at 0.4 s in both signals.

**As executed.** As described. 269 of the 39,880 plans of the script of F-127 differ before and after the step. In each of them one signal starts 0.3 samples after the other. The estimates below are KSG on white noise with a noisy copy at one lag, for three seeds.

| Call | Before | After |
|---|---|---|
| 10 Hz, Y starts 0.03 s later, `lag=0.26`, the copy at 0.23 s | 0.0, 0.0 and 0.0 nats | 2.989, 3.008 and 3.009 nats |
| X at 1000 Hz, Y at 100 Hz from 0.004 s on, `lag=0.016`, the copy at the nearest sample | 0.033, 0.038 and 0.036 bits | 3.305, 3.354 and 3.317 bits |
| Labels at 10 Hz, X starts 0.03 s later, `lag=0.25` | 0.000, 0.002 and 0.000 bits | 0.934, 0.939 and 0.955 bits |

### The findings of the step F-128

The library had both faults before the step.

R286. *A lag on two regular clocks that start a part of a sample apart reads the wrong sample.* Three testers found it, in a call on continuous signals and in a call on labels.

R287. *The first window of two such signals starts before the latest start.* The windows of X and Y then cover two different stretches of time, up to half a sample period of the slower signal apart.

### F-129 Time stamps as large as Unix time give the rows of the same recording from 0 s

**Why.** The time stamps of a recording in Unix seconds are numbers near 1.7e9. Two float numbers lie 2.4e-7 s apart there. The library compared two times with a tolerance of a millionth of a sample period. That is 1e-8 s at 100 Hz, so the rounding of a time stamp decided in many comparisons. The step F-25 had given the edges of the bins and of the windows of spikes a second part of the tolerance, four steps between two float numbers. The other comparisons did not have it.

**Rule.** `reference/USING.md` ("Units of time"): "Only the times of the signals relative to each other matter, so a recording whose signals all move by one time gives the same rows and the same estimate." The rule in detail of `README.md`, item 2, asks for "a small tolerance, so that the rounding of a time stamp does not decide".

**Change.** `grid.edge_tolerance` becomes `grid.time_tolerance`. Every comparison of two times reads it: the holes of a stretch (`grid.longer_pauses`), the check of a regular clock (`grid.stream_period`), the sample that a time reads (`grid.nearest_samples` and `grid.nearest_index`), the row that a sample belongs to (`grid.owned_samples`), the labels of a window (`grid.slotted_samples` and `grid.stamped_samples`), the slots of an interpolation, the first window of the grid and the counts of the unread samples. `grid.owned_samples` had rounded two distances to a grid of its own before it compared them. It compares them directly.

**Tests.** `test_a_recording_that_starts_at_another_time` in `tests/test_equal_calls.py` has four cases in place of one. Three of them fail on the code before the step.

**Pages.** `reference/INTERNALS.md` describes the tolerance once for all comparisons. `reference/USING.md` gives it for labels that are read at their time stamps.

**Numbers.** They change for time stamps that are large beside the sample period. Near 0 they change where a start lies at 0.55 of the way between two samples. The rounding decided there. After the step the earlier sample always comes first.

**Done when.** The plans of the script of F-127 give the same rows from 0 s and in Unix seconds, apart from starts that lie closer to an edge than the rounding.

**As executed.** As described.

| Call | From 0 s | In Unix seconds, before | In Unix seconds, after |
|---|---|---|---|
| `nmi.mi` with `interpolation_method='previous'` on X alone, 100 Hz, windows of 0.1 s, white noise with an exact MI of 17.30 bits, three seeds | 17.200, 17.357 and 17.223 bits | 10.348, 10.311 and 10.226 bits | 17.200, 17.357 and 17.223 bits |
| The windows of a signal of 1000 Hz without every twentieth sample, `gap_factor=2`, windows of 0.01 s | 598 | 406 | 598 |
| The 39,880 plans of the script of F-127: how many give other rows than from 0 s | | 5,073 | 806 |

Most of the 806 plans have time stamps with errors of about 1e-5 s. A few starts lie within a microsecond of an edge there. The rounding of Unix time is as large as that distance. A move by one day leaves 42 plans that differ. In each of them the last window ends exactly at the end of a signal, and the rounding decides whether it is built. The step F-130 repairs this case.

### The finding of the step F-129

The library had this fault before the step.

R288. *The rounding of large time stamps decides which sample a window reads.* Three testers found cases of it: the last recorded value (`'previous'`), a pause of exactly `gap_factor` periods, and the way in which the windows of regular signals are cut.

### F-130 The ends of a stretch and of a recording follow the rules of the page

**Why.** Three testers found windows at an end that the page rules out. The first case is a pause in a recording whose rate drifts. The reader compared a start beyond the last sample of a stretch with the straight line that is fitted to the time stamps of the stretch. On such a recording the line lies many periods away from the time stamps at the ends, so a window that starts in the pause read samples from after it. The second case is a start inside a pause that `gap_factor` lets a window cross. The third case is the end of a recording of labels. Windows ended after the period of the last label. The bounds of the grid in time were also not the bounds of the reader. A signal without an interpolation is read from 0.45 periods before its first sample. The grid in time started at the first sample, so it left out a window that the cut by sample number keeps.

**Rule.** `reference/USING.md` ("One grid for every signal") has five sentences on it. "When the start lies within a twentieth of a period of the middle between two samples, the earlier sample comes first." "It is also dropped when its start lies in a hole or outside the recording." "The edges of a stretch follow the rule of the middle between two samples. A start is read up to 0.55 periods after the last sample of a stretch and from 0.45 periods before its first sample." "A window that would reach beyond the end of a recording is left out." "A categorical window lies within the samples of its signal, from the first sample to the end of the sample period of the last one." W-13 of `4_data_training.md`, **After the review**, has the sentence "The edges of a stretch follow the rule of its inside." The owner agreed to it on 8 Dec 2026. The step F-64 gave the inside of a stretch its rule for time stamps that lie off the clock. It left the ends as they were (item 2 of its change). The sentence of 8 Dec 2026 covers them.

**Change.**
1. `grid.last_time_of` gives the last time that reads a sample. `grid.nearest_samples` reads it for every sample, also for the last one of a stretch. A sample at an end that is stamped a quarter of a period or more off the clock counts at its time stamp.
2. Between two samples on the clock the earlier one comes first up to a twentieth of a period after the middle, for a pause of any length. Where one of the two is stamped off the clock, it comes first up to 0.55 of the pause (item 1 of the change of F-64).
3. `window_starts` of each dataset gives the earliest and the latest start of its windows. It takes the place of `window_starts_end`. A signal that is read by its samples takes the times at which the reader finds a full window. Labels that are slower than the window and labels that are read at their time stamps take the first label and the end of the period of the last one. Spikes keep the bounds of F-118.
4. `grid.shorter_than_a_period` takes the place of three copies of one comparison.

**Tests.** `test_a_start_between_two_samples_reads_the_nearest_sample`, `test_every_window_ends_inside_the_recording` of the labels, a third case of `test_a_window_starts_near_its_first_sample_when_the_time_stamps_drift` and `test_a_small_error_of_one_time_stamp`. The last one compares the two ways of cutting at four lags. Eight cases fail on the code before the step.

**Pages.** `reference/USING.md` says how a sample at an edge counts, up to where the earlier sample comes first off the clock, and that no slot of a window lies after the last label. `reference/INTERNALS.md` names `window_starts`.

**Numbers.** They change for a recording that drifts and has a pause, for a start inside a pause that a window crosses, for labels at the end of their recording and for one window at an end of the grid in time.

**Done when.** The two ways of cutting give the same rows wherever a plan can take both.

**As executed.** As described. The first script cuts 19,440 plans by sample number and builds each of them again on the grid in time. Before the step 854 of them had other rows there. After it none has. A plan that moves its windows at each epoch can have one row less on the grid in time (996 plans). The grid leaves one step at its end, as `reference/PARAMETERS.md` says. The cut by sample number leaves the largest offset. This offset is one sample shorter than a step.

| Call | Before | After |
|---|---|---|
| A camera whose rate falls from 30 to 25 Hz, with a pause of 3 s, windows of 0.2 s: kept windows, and how many of them start in the pause | 635, 7 | 628, 0 |
| The same with windows of 0.5 s | 253, 3 | 250, 0 |
| `gap_factor=10.5`, samples at 9 s and 19 s around a pause, a start at 14.4 s: the first sample of the window | 9 s | 19 s |
| One label in a second up to 99 s, windows of 5.3 s, step 0.1 s: windows, and how many end after 100 s | 942, 4 | 936, 0 |
| One label in 10 s up to 990 s, windows of 1 s: windows that the call builds, and how many end after 1000 s | 1004, 4 | 1000, 0 |

The second script builds the 39,880 plans of the step F-127. 4,499 of them differ from the plans before the step, each in one of six ways.

| What changed | Plans |
|---|---|
| Only the number of the built windows. The windows were dropped before, or they are dropped after the step | 2,954 |
| One window more at the start, under a lag | 522 |
| Fewer windows at the end, with labels | 460 |
| One window more at the end. Its start lies between 0.5 and 0.55 periods after the sample from which a signal has a full window | 161 |
| Other windows at a pause of a recording that drifts, or at a pause that a window crosses | 162 |
| Only the text of a refusal or of a warning, because it gives the number of the windows | 260 |

A plan with two changes counts twice. A call with an interpolation builds the windows of the default reading at both ends. It drops a window with a slot before the first sample and counts it. The same plans at 0 s and one day later have the same rows (42 of them differed after F-129). The readers that two testers wrote from the pages alone agree with the library in about 190,000 windows of labels and in 176,460 rows with a lag.

### The findings of the step F-130

The library had these faults before the step.

R289. *A window that starts in a pause of a recording that drifts is kept.* It holds the first samples after the pause (`grid.nearest_samples`). The ends of a stretch were read on the fitted line.

R290. *A start inside a pause that a window crosses reads the farther sample.* The earlier sample came first up to 0.55 of the pause in place of a twentieth of a period after its middle.

R291. *A window of labels ends after the recording of the labels.* `SampledStream.window_starts_end` had half a period of slack. The same function left out the windows from 0.5 to 0.55 periods after the last full window of a continuous signal, and the grid in time started at the first sample of a lagged signal.

### F-131 `equalize_rows=True` gives every pair and both directions one number of rows without a list

**Why.** The function that counts and cuts the rows (`engine._equalized`) ran only for a call that prepares its rows several times, such as a list of lags. The pairs of spike trains and the two directions of a transfer entropy have different numbers of rows in a call that prepares them once as well. Such a call cut nothing. Its warning said that every configuration reads the same rows. This was not so. Three more faults lay in the same place. The record of the lags was read from the plan after the cut, and the streams of a cut plan start at their lag. A cut spike train kept the `duration` of the whole recording. The number of the rows of a plan was compared with the number of the rows that a task reads, so a `stride` counted for one value of a grid and not for the other.

**Rule.** `reference/USING.md` said of the pairs, after an example without a list: "With `equalize_rows=True` every pair keeps as many windows as the pair with the fewest." `reference/PARAMETERS.md` said: "With `both_directions=True` both directions of a transfer entropy keep that number." `reference/USING.md` on `lag`: "`repeats` records the lag that each signal read in `row_lags`." `reference/THEORY.md` on a permutation trial: "Only the alignment between X and the other variables is removed."

**Change.**
1. `_equalized` counts and cuts the parts of every call with `equalize_rows=True`. A call without a grid is one part. `_prepare` returns the numbers of the rows that a task reads, for each pair or each direction. The count of the pairs has one place (`PairsOfAPlan.fewest`), so `pairwise.pair_rows` is gone.
2. `_prepare` records the lags of the plan before the cut.
3. `plan._cut_in_time` ends the `duration` of a cut spike train at the end of the part.
4. `RowPlan.first` keeps the rows of which a task reads the given number.
5. The warning says what has the same number of rows: every configuration, every pair of channels or every direction. The line of the log says what is cut.

**Tests.** Three new tests in `tests/test_sweeps.py` and one in `tests/test_permutation.py`. Their ten cases fail on the code before the step.

**Pages.** `reference/PARAMETERS.md`, `reference/USING.md` (`lag`, `pairwise` and the counts of the windows), `reference/MESSAGES.md` and `reference/INTERNALS.md`, and the docstrings of the argument.

**Numbers.** They change for a call with `equalize_rows=True` whose pairs or directions differ, and for a permutation test under `equalize_rows=True` and `duration`. A call without `equalize_rows` returns what it returned.

**Done when.** Each pair and each direction of a call without a list reads the number of the one with the fewest. The estimate of a pair is that of the call on its two signals with these rows.

**As executed.** One of the coding agents wrote the points 1, 2 and 5. The main session reviewed them and added the points 3 and 4. 112 calls were recorded before and after the step, 56 of them without `equalize_rows`. These 56 are equal in every digit and in every message. A script of the agent ran 840 calls with the setting. In 553 of them rows were cut. Every pair, direction and point of a grid then read the same number of rows.

| Call | Before | After |
|---|---|---|
| Four neurons, `pairwise=True`, windows of 0.5 s: the rows of the six pairs | 182, 224, 22, 428, 48, 56 | 22 each |
| `mi(x, y, lag=[1, 4, -3], equalize_rows=True)`: `row_lags` of Y | 0, 4, 0 | 1, 4, -3 |
| A pair of spike trains under `lag=[0, 0.5]` and `duration=60`, 47 windows with 92 spikes of X: the spikes of X in these windows in four trials | 55, 24, 26, 35 | 77, 70, 60, 72 |
| `active_information_storage(x, stride=4)` with the random offset on and off: the rows of the two values | 25, 100 | 99, 99 |

### The findings of the step F-131

The library had these faults before the step.

R292. *`equalize_rows=True` cuts nothing in a call without a list.* The pairs of spike trains and the two directions of a transfer entropy keep different numbers of rows. The call says that the setting has no effect.

R293. *`row_lags` is 0 for a lag whose rows `equalize_rows=True` cut.*

R294. *A permutation trial spreads the spikes of a cut recording over its whole `duration`.* The null then has fewer spikes in the windows than the observed estimate.

R295. *`equalize_rows=True` counts a `stride` twice in a grid over `use_random_window_offset`.*

### F-132 Five messages and summaries say what the pages promise

**Why.** Three testers read a message or a summary that names the wrong cause or leaves out what a page says about it. The numbers of the results were right in each case.

**Rule.**
- The docstring of `plan_by_offsets`: "``set_by`` names the settings that set the offsets".
- `reference/MESSAGES.md`: "Every message of a fit begins with the configuration and repeat that the fit is about."
- `reference/MESSAGES.md` on the scale of spike rows: "Binned counts divided by the bin width (`convert_counts_to_rates`) are rates in the hundreds or thousands at fine bins."
- `reference/USING.md` on `summary()`: "For a difference quantity it also prints the components".
- `reference/USING.md` on a small held-out set: "The data check that runs before training says so, as does every message about the held-out curve."

**Change.**
1. `estimate._what_set_the_offsets` collects the settings that set the offsets of a quantity: its windows, `half_window_x`, a spec and the lag. It also chooses the advice, so that a call whose lag is the cause is told to take a lag closer to 0.
2. `ladder.fit_ladders` reads the values of a part of the call from the labels that name a saved network (`MODEL_LABELS`). The labels have the lag, the window and the pair.
3. The warning on the scale of binned spikes reads `convert_counts_to_rates`.
4. Transfer entropy and its reverse direction show their terms (`QuantityKind.shows_terms`). `Results.view` has the terms of the reverse direction under `reverse_terms`. The figure of the two directions is the same as before.
5. `epochs._few_held_out_note` writes the sentence about few held-out rows for each message about the held-out curve.

**Tests.** Four new tests in `tests/test_messages.py`, `tests/test_quantities.py`, `tests/test_results.py` and `tests/test_rigorous.py`. Their six cases fail on the code before the step.

**Pages.** `reference/MESSAGES.md` on the two warnings about the held-out curve and `reference/USING.md` on `view`.

**Numbers.** None changes.

**Done when.** The calls of the testers give the texts that the pages promise.

**As executed.** A coding agent wrote the step, and the main session reviewed it. The agent recorded 17 rigorous calls and 7 calls of a transfer entropy before and after the step. Their numbers are identical.

### The findings of the step F-132

The library had these faults before the step.

R296. *The refusal of a too large `half_window_x` names `history_window`.* `mi_rate(x, y, history_window=2, half_window_x=1000)` says "The offsets that history_window=2 set span -1000 to 1000 steps".

R297. *A message of a rigorous fit does not say which lag or which window it is about.* It begins with "Fit for this call" although the call has a list.

R298. *The warning about the scale of spike rates says that the rows hold counts.* It advises `convert_counts_to_rates=True`, the setting that is already on.

R299. *`summary()` of a transfer entropy prints no terms.*

R300. *Two warnings about the held-out curve do not say that few rows score it.*

### F-133 Wrong and unusual inputs stop with a message of the library

**Why.** Four testers gave the functions wrong or unusual inputs. Most wrong calls stopped with a message that names the setting and says what it takes. Seven kinds of input did not. Four of them stopped with an error of Python, NumPy, torch or pickle. One ran and saved nothing. One ran and read a missing label as a category. One stopped with a reason that was not true.

**Rule.**
- Decision 1 of the owner: "The message of a refusal gives the reason."
- `reference/USING.md` on the signals: "A label that is missing, such as `None` among words, stops the call as a sample that is NaN does."
- `reference/USING.md` on a shared encoder: "`use_shared_encoder=True` uses one encoder for both sides and refuses any asymmetry."
- The docstring of `BaseEncoder`: "A custom class receives every ``Model`` setting its ``__init__`` names."
- Principle 3 of `README.md`: "A setting that is accepted is read. A setting that the chosen path does not read produces a warning that names it."

**Change.**
1. `places.is_list` says what counts as a list of values: a list, a tuple, a range or an array with an axis. Seven places had each decided this for themselves.
2. `places.saved_file` checks the path of a saved file for `extract_embeddings` and `Results.load`. `extract_embeddings` still reads an open file, because torch reads it.
3. `resolve_model_path` refuses an empty text.
4. `factory._library_critic` passes a size to a class of the caller when its `__init__` accepts it. `factory._refuse_required` writes the refusal of a parameter that the library does not pass, for a custom encoder and for a custom critic. `validation._unread_sizes` finds the sizes that no network reads. `dimensionality()` refuses a class that takes no `embedding_dim`, because it trains networks at several values of it.
5. `factory._library_critic` compares the input sizes of X and Y under `use_shared_encoder=True`.
6. `arrays.signal_array` keeps the values of a list that mixes words with other values.
7. `arrays.not_finite_text` counts the finite values that are too large for a row.

**Tests.** Six new tests in `tests/test_settings.py`, `tests/test_signals.py`, `tests/test_models.py` and `tests/test_results.py`. Their eleven cases fail on the code before the step.

**Pages.** `reference/USING.md` ("Custom encoders and critics") and the list of the settings without an effect in `reference/MESSAGES.md`.

**Numbers.** None changes. A call with a list of labels that has a missing value stops.

**Done when.** The calls of the testers stop with a message that names the setting or run as the pages say.

**As executed.** A coding agent wrote the step. The main session reviewed it and made four changes. It removed a second check of the width of an embedding, because a class with another width stops with an error of torch in every other call as well (the entry "Stops that stay" of this file). It kept the reading of an open file. It added the refusals of `create_dataset` and of `nmi.Continuous(sample_rate=np.array(5))` without a window. It corrected one case of `_unread_sizes`: a decoder takes the width of an embedding from the critic and does not read `embedding_dim`. A script then built the networks of 512 kinds of calls with a class of the caller, each at two values of six sizes. These are 3,072 pairs of calls. The size changed no network in 226 of them. The call warned in each of these. The size changed a network in 2,182 of them. The call warned in none of these. In the other 664 one of the two calls stopped, because the width did not fit the class or the other side.

### The findings of the step F-133

The library had these faults before the step.

R301. *An array without an axis stops the window, the lag and the history with an error of NumPy.*

R302. *`extract_embeddings` and `Results.load` stop with an error of torch or pickle for a wrong argument.*

R303. *`Output(save_best_model_path='')` saves nothing and says nothing.*

R304. *A custom encoder that takes only `input_dim` and `embedding_dim` stops with "got an unexpected keyword argument 'hidden_dim'".* Two testers found it.

R305. *`Model(use_shared_encoder=True)` on two signals of different width stops inside torch.*

R306. *A list of words with NaN in it runs with a category "nan".* The same labels as a pandas series or as an array of objects stop.

R307. *A finite value above the range of 32 bits is called "NaN, infinite or masked".*

### F-134 The recorded lag and the messages about samples fit the rows

**Why.** Two testers compared what a call says about its windows with the rows that it builds. The rows were right. The call named a lag that the rows had not read. It also described the windows of event labels in samples, although such a window contains any number of labels.

**Rule.**
- `reference/USING.md` on `lag`: "`repeats` records the lag that each signal read in `row_lags`."
- `reference/MESSAGES.md` on a lag that is no whole number of samples: "The warning gives the lag that the signal reads."
- `reference/USING.md` on time stamps: "Labels that are read at their time stamps lie on no clock, so their rate gives the length of a slot."
- `reference/MESSAGES.md` on labels far from their slot: "The call counts the labels of its kept windows that are stamped more than 0.8 slots before the time of their slot or more than 0.7 slots after it."

**Change.**
1. `grid.samples_moved` gives the number of samples by which a lag moves every window of a stream on the grid in time. It gives None where this number differs between the windows. Labels that are slower than the window give None as well, because a window has such a label only near its start.
2. `row_lags` is the time of these samples. Without such a number it is the lag of the call. The cut by sample number recorded the lag in this way before the step as well.
3. The warning names the number of samples. Without such a number it says by how much the lag moves the windows in time and how far a window starts from its first sample.
4. Labels that are read at their time stamps get no message about samples. The step that the message suggests for the other signals does not depend on them.
5. A chunk of a rigorous fit leaves these messages to the plan that it was cut from, because the windows of one chunk can all move by the same number of samples.

**Tests.** One new test with four cases in `tests/test_rows.py`. Three of the cases fail on the code before the step. The fourth is a lag on two signals of one rate. It gives the lag that it gave before.

**Pages.** `reference/MESSAGES.md`, `reference/USING.md` (`lag`) and `reference/INTERNALS.md`.

**Numbers.** No row and no estimate changes. `row_lags` changes in calls with a lag on the grid in time.

**Done when.** A call records the lag that its rows read, also for labels that are slower than the window.

**As executed.** The main session wrote the step. A script built 39,880 plans of two signals with the code before the step and after it. The rows, their times and the numbers of windows are the same in all of them. 8,008 plans differ in a message or in the recorded lag. 3,336 of these have labels that are read at their time stamps. A second script built 19,440 plans on both routes. The two routes had recorded different lags for 2,028 of them. They record the same lag for each of them after the step. A third script counted the labels of the distinct windows of a pairwise call with a lag, for eight random recordings. The number in the warning was between 349 and 515 before the step. The recordings have 228 to 308 such labels. It is the counted number in all eight after the step. The script of a tester had also found four rows in 180 calls with a lag that its reader did not expect. It had derived the start of a row from the sample of X. Several windows shared this sample. By the starts of the plan these rows are right.

### The findings of the step F-134

The library had these faults before the step.

R308. *`row_lags` and the warning give a lag that the rows did not read.* On the grid in time the library rounded the lag alone to whole samples. A state every 1 s followed the sign of a signal of 10 Hz 0.3 s earlier. The call with windows of 0.1 s and `lag=0.3` gave 0.96, 0.94 and 0.95 bits for three seeds and recorded a lag of 0.

R309. *A call describes the windows of event labels in samples.* It said "Each window takes 16 samples" about windows with 4 to 21 labels.

R310. *The warning about labels far from their slot counts windows twice in a pairwise call with a lag.* It looked for shared windows at the recorded lag instead of the lag of the rows.

### F-135 Twelve statements of the pages say what the library does

**Why.** Six testers compared the pages with what the library does. Twelve statements did not fit. The library was right in each case, because another page, a decision of the owner or an earlier step says what it does.

**Rule.**
- `plan/part2/README.md`: "The pages follow the code in the same commit."
- G-11: "The window and the step stay as the planning settled them." The owner confirmed it on 10 Dec 2026. `reference/MESSAGES.md` says: "Signals that are cut by their sample numbers round the step up in the same way. Signals on one grid in time keep the step as a duration."
- `reference/PARAMETERS.md` on `exclusion_window`: "Rows within this many rows of each other in time are never neighbours."
- `reference/PARAMETERS.md` on `chunk_method`: "Cut chunks as contiguous stretches (`'blocked'`) or random subsets (`'random'`)."
- `reference/USING.md` on a grid: "Repeats come from `n_repeats` alone."
- `reference/USING.md` on the precision: "In a continuous signal a value of 0 is a measurement like every other value, such as the speed of an animal at rest."
- `reference/USING.md` on the period of a signal: "Otherwise the median interval between its time stamps finds the intervals of one period, and the period is their mean."
- `reference/MESSAGES.md` lists the text about several saved networks under "Informational messages".

**Change.** The findings below name the twelve statements. The refusal of labels whose period is 0 changes one word, because a median of 0 needs more than half of the intervals at 0. No other line of the package changes but two docstrings.

**Tests.** None. `tests/test_docs_drift.py` passes.

**Pages.** `reference/USING.md` and `reference/THEORY.md`.

**Numbers.** None changes.

**Done when.** Each statement fits a run of the library.

**As executed.** The main session wrote the step and ran the library for each statement. KSG on two copies of one signal gives 8.153 bits for 1000 rows and 10.475 bits for 5000 rows with four neighbours. These are the values of $\psi(N) - \psi(k)$. The Gaussian estimator gives 9.466 bits for two copies of one channel. Rows that repeat each other `gap` rows apart count as neighbours for an `exclusion_window` below `gap` and not from `gap` on. Three repeats of KSG give one value for values without ties and three values for the same values rounded to three digits. Labels at 101 time stamps run with 50 intervals of 0 and stop with 51. Of 6,000 labels of 1 Hz with a jitter of 0.1 s, windows of 0.8 s left out 9 that lie between the first and the last label. For each of them, the window that it belongs to holds another label.

### The findings of the step F-135

The pages had these faults before the step.

R311. *The page on the windowed generators asks for the `window_size` of the generator, but two of the three return built rows.* The call refuses a window for them.

R312. *The page says that a step that is no whole number of samples always puts the windows on one grid in time.* Signals on one regular clock are cut by their sample numbers. Their step is rounded up, so a step of 0.25 s is 0.267 s at 30 Hz.

R313. *The page says that a call that saves several networks warns.* It writes a line in the log.

R314. *The page names `Rigorous(chunk_method=True)`.* The library refuses `True`. Three testers found it.

R315. *The page says that the key `repeat_id` of a grid adds repeats.* The library refuses the key.

R316. *The table of the estimators says that KSG and the Gaussian estimator have no ceiling.*

R317. *Two pages give the bound of `exclusion_window` one row too low.* Two testers found it.

R318. *Two pages say that repeats of KSG on the same rows always return the same value.* Two testers found it.

R319. *The docstring of the precision analysis says that a value of exactly 0 is never corrupted.*

R320. *The page says that the period of labels at their time stamps is the median interval, and that a call stops when half of the intervals are 0.*

R321. *The page says that every label slower than the window belongs to the window whose start is nearest.* Labels that are stamped a quarter of a period or more off the clock can lie nearest to a window that holds another label.

R322. *The page says that `n_rows` counts the rows of every component.* Under a lag, the components of the reverse direction can have other rows.

### F-136 The page says exactly which starts read the first sample of a stretch

**Why.** After the step F-135 the session ran the scripts of the testers on the library again. One of them compares the sentence on the edges of a stretch with the library. The page said that a start is read "from 0.45 periods before its first sample". The library does not read a start at exactly this place.

**Rule.** `reference/USING.md` ("One grid for every signal"): "The edges of a stretch follow the rule of the middle between two samples." The earlier of two samples comes first up to 0.55 periods after it. A start 0.45 periods before a sample is such a start. It belongs to the earlier sample even when the recording has no sample there.

**Change.** The sentence of the page and the docstring of `grid.nearest_samples` say that the start lies less than 0.45 periods before the first sample. No line of the code changes.

**Tests.** None. `tests/test_docs_drift.py` passes.

**Pages.** `reference/USING.md`.

**Numbers.** None changes.

**Done when.** The sentence fits a run of the library at both edges.

**As executed.** The session read a signal with a hole of ten periods at starts a hundredth of a period apart. It did so for the periods 1 s, 0.01 s and 1/30 s, from 0 s and in Unix seconds. The last start that reads the sample before the hole lies 0.55 periods after it. The first start that reads the sample after the hole lies 0.44 periods before it.

### The finding of the step F-136

R323. *The page includes a start at exactly 0.45 periods before the first sample of a stretch.* The library leaves it out.

### The tests that the steps added

The steps F-127 to F-134 added 47 cases to the 649 cases of the suite. The owner asked on 28 Dec 2026 for "a representative test suite for the core of the library itself, not the development". The session therefore took nine of the new tests out again after the step F-135 (16 cases). Each of them guards the wording of one message or one unusual input, such as a number that is an array without an axis. The step F-133 repaired a list of labels with a missing value. This case is the second case of the test of a missing label. The suite has 681 cases after this change. The new tests that stay check which samples a call reads, that calls on the same recording agree, what `equalize_rows` does, which sizes a custom encoder receives and what the summary of a transfer entropy prints.

### The checks after the final test

The checks ran on the commit `148e71c` of the step F-135. The commits after it change tests, two sentences of the pages, one docstring, the text of one warning (F-137) and the plan.

| Check | Result |
|---|---|
| The test suite on Python 3.13 | 696 passed at `148e71c`, and 681 passed after nine tests were taken out |
| The same suite on Python 3.12 | 680 passed and one was skipped, because this installation has no torchvision |
| The same suite on a tree without the files that `main` does not have | 681 passed |
| `established/rules_as_checks.py` | 2312 checks, none fails. 15 of its 1690 calls differ from the commit `da6b443`. Three calls on labels at random times lose the last window because it ended after the recording (F-130). Twelve refusals name every setting that is too large (F-132) |
| `established/wider_record_of_calls.py` | 15 of its 142 calls differ from the commit `da6b443`, by the steps F-128 and F-130 |
| `established/wider_record_of_calls.py rows` | It compares 108 pairs of calls that cut one recording in the two ways, by sample number and on one grid in time. 36 pairs had different rows at `da6b443`, and 4 have different rows after the steps. The step of these four is 2.5 samples. The cut by sample number rounds it up, as the owner confirmed on 10 Dec 2026 (G-11) |
| `established/rows_of_every_path.py` | 120 of its 121 lines are the same as after the step F-125. One line counts 339 windows in place of 341. The step F-130 drops windows that start in a pause. The session counted them in 40 random recordings of this kind. 82 of 13,393 windows are dropped, and all 82 start in a pause |
| The scripts of `established/` on labels, on moved windows and on time stamps that drift | 29 of their 319 lines differ from the ones before the step F-127. The session ran the scripts on the library after each of the steps F-127 to F-130 as well. One line changes with the step F-129. It counts the rows that read one sample, and a start at 0.55 of the way between two samples reads the earlier one after the step. The other 28 change with the step F-130, because windows at the ends of a stretch or of a recording come or go |
| The documentation site | It builds without a warning |
| The examples of `README.md`, `reference/ANATOMY.md` and `reference/USING.md` | They print the same lines as after the step F-125 |
| `established/networks_against_exact_values.py` | It prints the same lines as after the step F-125, apart from the seconds |
| The tutorials 01 and 04 and the notebook of the figures | They run without an error. Each of their 46 cells prints the same lines as at `da6b443` |
| 58 scripts of the testers that compare the library with calculations of their own | The session ran them on the library before and after the steps. The reader of the agent on labels follows the page of `da6b443`. The session gave it the rule of F-130 for the edges and for a pause. It then agrees with the library in each of 227,427 windows from 1,737 random cases. The other differences between the two runs have three causes. They are the repairs, starts at exactly 0.55 of a period where the rounding of the script decides, and calls without a seed. The comparison also found R323 (F-136) and R324 (F-137) |
| `established/traces_of_the_development.py` | It finds no trace |

### F-137 A warning calls a training MI overfitting only when it is above 0

**Why.** One script of the testers trains a network for one epoch on 100 rows. Every held-out MI is below 0 there. The warning about it said "The raw training MI was -1.1698 bits and most likely reflects overfitting." A network that overfits has a training MI above 0, so this statement was wrong.

**Rule.** `CLAUDE.md`, "How to write for Eslam": "Choose the verb that the evidence supports." The rules there apply to the text of a warning.

**Change.** The warning names overfitting only when the raw training MI is above 0. In the other case it gives the value alone.

**Tests.** None, because the change concerns the text of one message.

**Pages.** `reference/MESSAGES.md` on this warning.

**Numbers.** None changes.

**Done when.** The warning fits both cases.

**As executed.** As described. The call of the script gives -1.1698 bits without the statement. 36 short trainings on independent signals gave the warning 20 times, each with a raw training MI above 0. Their text is the same before and after the step.

### The finding of the step F-137

R324. *A warning calls a raw training MI below 0 overfitting.* The case comes with a training of few epochs.

### F-138 The default ridge of the Gaussian estimator is 1e-12

**Why.** The section "The ridge of the Gaussian estimator" shows the fault. With the default of 1e-6, the transfer entropy of slow signals was far from the value of a regression on the same rows. No call warned.

**Rule.** The owner answered the suggestion of the session on 28 Dec 2026 with "yes, change ridge_fraction to 1e-12 and push streamlined". For item 2, the docstring of `estimators/gaussian.py` says "A direction without variance then has the ridge as its eigenvalue in every block that holds it, so its logarithm cancels between the blocks." For item 3, principle 4 of `plan/part2/README.md` says "A message informs and a warning asks for attention."

**Change.**

1. `defaults.py` has the default 1e-12. The message about a singular covariance takes its example from there.
2. `_factor` and `_logdet` of `estimators/gaussian.py` compute each log-determinant from a triangular factor of the standardised rows. They computed it from the correlation matrix before. The quantity is the same.
3. `gaussian_mi` and `gaussian_cmi` return 0 for a value that rounding puts below 0.

**Tests.** Two new tests in `tests/test_estimators.py`. The transfer entropy of a slow signal that is sampled often equals the value of a regression. With the ridge of 1e-6 it fails. Three hundred channels on each side that mix three signals have the information of these signals. This test fails with the old computation.

**Pages.** `reference/PARAMETERS.md` has the default. `reference/USING.md` has the ceiling of 19.4 bits, what a ridge hides and what the rounding of a call to 32 bits does.

**Numbers.** They change for the calls with the Gaussian estimator. On ordinary data the change is below 0.0001 bits. It is large for slow signals.

**Done when.** The kept script on the ridge gives the values of the regression at the default, and the recorded calls differ only by the smaller ridge.

**As executed.** The session tested the new default on redundant channels before the change. This showed two faults that the section on the ridge does not have.

The first fault is in the computation. The rounding errors of the correlation matrix reach the size of a ridge of 1e-12 when several hundred channels are combinations of each other. Item 2 repairs it. The numbers are in bits, with 6000 rows.

| Rows | Right value | 1e-6, matrix | 1e-12, matrix | 1e-12, rows |
|---|---|---|---|---|
| 200 channels on each side that mix 20 signals, `gaussian_mi` | 4.202 | 4.202 | 4.192 | 4.202 |
| 400 channels on each side that mix 10 signals, `gaussian_mi` | 2.067 | 2.067 | 1.666 | 2.067 |
| 800 channels on each side that mix 20 signals, `gaussian_mi` | 4.230 | 4.230 | 2.622 | 4.230 |
| The same 800 channels, `nmi.mi` | 4.230 | 4.230 | 4.255 | 4.233 |

The two computations were compared at the same ridge on 16,500 pairs of random rows of eleven kinds, with ridges of 1e-12, 1e-6, 1e-3, 1 and 0. They agree to 1e-10 or better, apart from rows with nearly equal channels at a ridge of 1e-12 or 0. In eight of the cases a calculation with 60 digits gave the value of the new computation to 12 digits. The old one was off by up to 5e-4 nats there. With `ridge_fraction=0`, a direct call refuses every recording from which the average was removed. Before the step, the sign of a rounding error decided, and 27 of 60 stopped. In a call, the rounding of the rows to 32 bits makes such a covariance regular. None of 60 calls stops after the step. 13 stopped before. Their values are within 0.005 bits of the right ones. The new computation takes up to five times as long. For 50 channels on each side and 2000 rows it takes 4 ms instead of 1 ms. For 800 channels on each side and 12,000 rows it takes 1 s instead of 0.2 s.

The second fault stays. A call stores its rows in 32 bits. When the mean of a signal is many times its standard deviation, the rounding of the values adds a noise. A ridge of 1e-6 hides this noise and a ridge of 1e-12 does not. The section on the ridge had one example. Its value rose from 6.06 to 6.10 bits. Other data show a larger change. The numbers come from `established/the_ridge_of_the_gaussian_estimator.py`.

| Data with a mean of 100 standard deviations | Reference | 1e-6 | 1e-12 | 1e-12 with `channel_transform='std'` |
|---|---|---|---|---|
| Two independent signals interpolated from 100 to 1000 samples per second, 1198 windows of 50 samples | 0 | 0.147 | 1.210 | 0.147 |
| 200 channels on each side that mix 20 signals, 6000 rows | 10.05 | 10.05 | 13.49 | 10.05 |

`Preprocessing(channel_transform='std')` subtracts the mean in 64 bits before the rows are stored, so it avoids the fault. `reference/USING.md` says so. The data check has a warning about a mean far from zero (`warn_offset_above`). Its default is 1e5 standard deviations, so it is silent in these calls. Principle 4 asks for a warning where a result should be read in another way. No written rule says at which mean it should come for this estimator, so the session asked the owner. It also told the owner of this cost, because its question about the default had named only one.

624 of the 1690 calls of `established/rules_as_checks.py` change, each by at most 0.00005 bits. Twelve calls on a constant channel lose the warning "MI estimate is negative (-0.0000 bits)". Its 2312 checks pass. 14 of the 142 calls of `established/wider_record_of_calls.py` change by at most 0.00003 bits.

### The findings of the step F-138

R325. *The default ridge hides the small differences between the neighbouring samples of a slow signal.* The testers found it.

R326. *A small ridge is lost in the rounding of the correlation matrix.* Several hundred channels that are combinations of each other show it.

R327. *A constant channel gives a warning about a negative value.* The value is 0, and rounding put it below 0.

### F-139 The Gaussian estimator warns when the mean of a channel is far from zero

**Why.** The second table of the step F-138 shows the fault. A call stores its rows in 32 bits. For two independent signals with a mean of 100 standard deviations, this rounding raises the value of the Gaussian estimator from 0.15 to 1.21 bits. The data check has a warning about such a mean, but it came only above 100,000 standard deviations.

**Rule.** The owner answered the question of the session on 28 Dec 2026 with "yes, warn as the library does for that kind of messages. people should check their data, we do our due deligence but it is still their job". The question named a limit of 30 standard deviations. For the default, `plan/part2/names.md` says "`None` means that the setting is not set, and the default then applies." `warn_chunk_rows_below` of `nmi.Rigorous` has the default `None` as well, because its value depends on the call. The owner asked whether the number is a parameter "as usual with anything in the library where we have defaults and never hard coding things". It is the setting `warn_offset_above`.

**Change.**

1. `warn_offset_above` has the default `None`. `None` takes 30 for a call with an estimator that reads the covariance of the rows and 1e5 for every other call. Both numbers are in `OFFSET_LIMITS` of `defaults.py`. A grid that has the Gaussian estimator beside another one takes 30.
2. `check_streams` of `data/check.py` receives the name of that estimator (`covariance_reader` of `analysis/report.py`). `warn_padded_times` finds the estimator in the same way.
3. The message says for the Gaussian estimator what the rounding does to its value. The rest of the message is the same for every estimator.

**Tests.** One test in `tests/test_preprocessing.py` checks the limit of the Gaussian estimator and the limit of KSG. It replaces the case of a network with a mean of 10,000,000.

**Pages.** `reference/PARAMETERS.md` has the default and the two numbers. `reference/MESSAGES.md` says why the warning comes earlier for this estimator. `reference/USING.md` names the limit beside the example of the rounding.

**Numbers.** No estimate changes.

**Done when.** The warning comes above 30 for each kind of call with the Gaussian estimator, and no value changes.

**As executed.** As described. The session ran eleven kinds of calls at means of 0, 10, 29, 31, 100 and 200,000 standard deviations. The calls with the Gaussian estimator are rows, windows, a transfer entropy, a conditional MI and a grid beside KSG or a network. They warn from 31 on. KSG and a network warn at 200,000. At a mean of 100, no warning comes with `Preprocessing(channel_transform='std')`, with a limit of 1e5 or with a limit of `float('inf')`.

The warning also comes in calls whose value the rounding does not change. For two channels on each side and for one sample per row of a random walk, a mean of 10,000 standard deviations changed the value by at most 0.0001 bits. The session told the owner of this cost with the question.

The calls of `established/rules_as_checks.py` and of `established/wider_record_of_calls.py` were compared with their record after the step F-138. None of the 1690 calls and none of the 142 calls returns something else.

### The finding of the step F-139

R328. *No warning comes when the mean of a signal is far enough from zero to raise the value of the Gaussian estimator.* The limit was 100,000 standard deviations for every estimator.

## The second look at the test suite of 28 Dec 2026

The owner asked for this step with "before pushing again, audit the test suite again, see if we bloated it without need as we did earlier and if there's any pruning possible". The same message has the answer that led to the step F-139. The suite had grown since the cleaning step. The steps F-125 to F-138 had added tests. Most of these tests checked one repaired case. The suite is smaller after this step than it was after the cleaning step. It runs as many lines of the library as before and catches the same faults.

| | after the cleaning step (`7bb759d`) | after the step F-138 (`baf54f6`) | after this step |
|---|---|---|---|
| test functions | 340 | 357 | 313 |
| tests that run, because a function can run on several inputs | 642 | 683 | 608 |
| lines | 3215 | 3434 | 3131 |
| time of the suite on twelve cores | not compared | 45 s | 37 s |
| time of all tests together | not measured | 263 s | 217 s |
| lines of the library that run inside a test | not measured | 10268 | 10271 |
| faults that the suite catches, of 240 | not measured | 113 | 113 |

The time of all tests together and the lines come from a run with the coverage tool.

### How the session judged a test

1. The session recorded the lines of the library that each test runs. 202 of the 357 test functions ran no line that no other test runs.
2. The session put 240 faults into copies of the library. Each copy had one operator, one condition or one number changed at a random place of the core. The run recorded the tests that fail on each copy, up to 20 of them.
3. The session then read the tests. A test went when another test checks the same rule.

### What went

- *A test that repeats another one.* The test of the decoders runs each encoder in a call, so the test that ran each encoder in a call is gone. The tests with known answers run each estimator, so the test that ran each estimator by its name is gone.
- *Several tests of one rule.* They became one or two tests with several inputs. Equal numbers of rows had five tests in two files and have two tests. The value of the Gaussian estimator, the changes of an augmentation and the summary of a result had four tests each and have one.
- *Several inputs that the code treats in the same way.* A missing value had nine cases, for three signals and three values. It has three.
- *A repaired case whose rule another test checks.* One example is the lag that a result records, in four forms of a call.
- *A slow test.* The colours of the embeddings took 31 s in six cases, because each case computed a map with the default method. The cases are part of a test with four methods.

The tests of the pages, of the release and of the generators stay as they are.

### What the faults showed

Only removed or changed tests had caught 23 of the 113 faults. The shortened suite caught 21 of them. Two changes of existing tests catch the other two. The test of `result.get` compares the estimate again. The test of the chunks of a recording reads spikes beside a continuous signal. No test of the small suite had cut a recording of spikes into the chunks of the rigorous correction. At the end the session ran the final suite on each of the 113 copies. It fails on every one.

28 of the other faults are on a line that no test runs. On 99 copies the changed line runs and no test fails. The session read the code at these 99 places. Most of the faults move a limit by one value, change a message or a progress bar, or change nothing that a usual call returns. The others change a case that no test has, such as a spike exactly at the end of a recording.

`reference/TESTING.md` tells a contributor to look first for a test that can take a new case as one more input.

### The checks after this step

| Check | Result |
|---|---|
| The test suite on Python 3.13 | 608 passed |
| The same suite on Python 3.12 | 607 passed and one was skipped, because this installation has no torchvision |
| Eleven of its files on Python 3.11 | 363 passed |
| The documentation site | It builds without a warning |
| The examples of `README.md`, `reference/ANATOMY.md` and `reference/USING.md` | They print the same lines as after the step F-125, apart from the seconds |
| `established/networks_against_exact_values.py` | Its 26 estimates are the same as after the step F-125 |
| `established/rows_of_every_path.py` | It prints the same lines as in the checks after the final test |
| `established/traces_of_the_development.py` | It finds no trace |
