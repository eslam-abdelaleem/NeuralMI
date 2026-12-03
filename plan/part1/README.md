# Part 1: the library correct and coherent as it is

Part 1 makes `neural_mi` correct as it stands today. It fixes each behaviour that is wrong,
removes code that nothing can reach, and adds the tests that were missing. It changes no public
name, moves no module and adds no feature. Part 2 (`plan/part2/`) reorganises the library, and it
is parked until Part 1 is done and discussed.

Part 1 starts from commit `52ab085` of `dev`. It is executed and pushed, and CI passed for it on
24 Nov 2026. One more step, B-21, followed on 3 Dec 2026 from the review of the open points.
Line numbers in `fixes.md` refer to the source at `52ab085`. `map.md` describes the library after
Part 1 and gives its line numbers at `9470eda`.

## The files of this folder

| File | What it contains |
|---|---|
| `map.md` | The library as it is after Part 1. The path of a call from its arguments to its result, the ten modes, the twelve named functions, every place where two paths do one job, and what Part 1 removed. |
| `fixes.md` | Every step of Part 1, in the order of execution. A step that went another way than its text has a field **As executed**. |
| `flow_check/` | The scripts and the results of the flow check. |
| `established/` | The scripts that ran five behaviours which the audits had only read, the probe of chunks behind step C-05, and the scripts behind the decisions on the open points. |

## The scope rule

A change belongs to Part 1 only if it does one of three things.

1. It fixes a behaviour that is wrong.
2. It removes code that nothing can reach.
3. It adds a test.

A change that renames a public name, moves a module or adds a feature belongs to Part 2. Two
steps add one argument each. B-10 adds `show` to `plot_embeddings`, and B-14 adds
`prediction_horizon` to the two transfer functions. In both cases the pages or the mode
underneath already promise the argument, so the missing argument is the fault.

Some faults come from two copies of one piece of code. Part 1 fixes such a fault in its place when
the fix is clear and small (steps C-01 to C-05). Removing the second copy is Part 2.

## Rules for executing a step

1. One step is one commit on the local branch `dev`. Nothing is pushed until the owner says so.
2. The fault is established first. The step starts with a test that fails before the change. If
   the fault cannot be reproduced, the step changes nothing and is reported.
3. The change is the smallest one that makes the test pass.
4. A step that needs more than its text says is undone and reported. It is then discussed, and it
   moves to Part 2 if it needs a merge of two paths.
5. After the change, the named test files run with `python -m pytest <files> -n0 -q`, together
   with `tests/test_flow.py` and `tests/test_docs_drift.py`.
6. The pages follow in the same commit. `tests/test_docs_drift.py` compares
   `reference/MESSAGES.md` with the texts of the warnings, `reference/PARAMETERS.md` with the
   schema, and `reference/TESTING.md` with the test files.
7. A step changes no number that a user sees unless it has a **Numbers** field.
8. The whole suite without the slow tests runs after the last batch, and CI runs it once more
   after the single push.

## The steps

| Step | Title | State |
|---|---|---|
| V-01 | The flow check becomes a test file | done, `0f3c1bc` |
| B-01 | Sort spike times before they are binned | done, `dedb52c` |
| B-02 | Remove `sample_rate` from the settings of a spike stream | done, `ac68804` |
| B-16 | The binned form of a spike stream reads `n_seconds` | done, `c2934c4` |
| B-17 | A spike setting that the chosen form does not read is reported | done, `1267150` |
| C-01 | A window contains every sample stamped inside it | done, `60b4653` and `ff1f789` |
| C-05 | A chunk contains the rows of its parent, and streams of two rates stay together | done, `b51c90c`. Found in the review of C-01 |
| B-20 | A time vector given for a spike stream is reported and not read | done, `9470eda`. Found in the review of X-04 |
| B-21 | `full_trajectory` places a label in the slot of its timestamp | done, `b712070`. Found in the review of Q-03 |
| B-03 | Validate `n_permutations` | done, `bbd7fcd` |
| B-04 | Restore the cuDNN flags after a call | done, `275bf9f` |
| B-05 | Copy a mutable default when it is applied | done, `be10936` |
| B-06 | Let Python report an unknown argument of `run()` | done, `429bb96` |
| B-18 | The small-sample warning counts the rows that are built | done, `d542366` |
| B-14 | `transfer_entropy()` takes `prediction_horizon` | done, `66f1d90` and `36c20c9` |
| B-13 | Say in the pages where two calls differ by design | done, `b178f58` and `a2c03e8` |
| B-07 | Merge `scheduler_params` with the scheduler's own arguments | done, `d981bf3` and `0cdbfea` |
| B-08 | Refuse a list `hidden_dim` where an encoder or a decoder cannot use it | done, `591fe16` and `072cb52` |
| B-09 | Build each decoder from the settings of its own side | done, `41ad16f`, `9fe46cf` and `847294a` |
| B-19 | `TransformerDecoder` refuses a `hidden_dim` that its heads do not divide | done, `1626a1d` |
| B-11 | Compute the directionality index in one place | done, `6dfc0bc` |
| B-12 | A ladder of transfer entropy trains one direction | done, `34c913f` and `74126e7` |
| C-02 | `lag` and `dimensionality` choose the device as the other modes do | done, `7c7b4c2` |
| C-03 | The second ladder counts gammas and warns as the first does | done, `204a8c1` and `2d0734b` |
| B-10 | Give `plot_embeddings` a `show` argument and `animate` a legend | done, `bec2d61` and `46fa265` |
| C-04 | A result of a named quantity is titled with its name | done, `4f4d014` and `4080ca9` |
| B-15 | `plot()` draws a bar for an estimate without a training history | done, `6ca29cb` and `ad2ff3c` |
| X-01 | Delete the corruption methods of the datasets and their copy of the data | done, `2455072`, `34a7c66` and `00bf9a2` |
| X-02 | Replace `SubsetView` by a tensor of indices | done, `01a80e7` and `26fe00d` |
| X-03 | Delete the `device` argument of the datasets | not done. The datasets read the argument, so it stays. Its docstrings are corrected in `4cdcdb4` |
| X-04 | Delete the arguments that nothing passes or reads | done, `d5e75f3` and `5ddd54e`. The `window_manager` argument of the datasets stays |
| X-05 | Delete the functions and tables that nothing calls | done for three of five items, `6f8449e` and `677eb69`. `Estimator.to_base_params` and `utils._names` stay |
| X-06 | Delete the second way to save a network and the loader of its format | done, `8d504d8` and `0940f8d` |
| X-07 | Delete the unreachable branches in the models | done, `c821c47` |
| X-10 | Correct the comments that name things that are gone | done, `4c7ab71` and `4c9f553` |
| Q-01 to Q-05 | Five behaviours that nobody had run | done. Four of the five are faults. They gave the steps B-16 to B-19 and B-21, and the messages of Q-03 are left to Part 2 |

A second hash in a row is a follow-up from the review of the step.

## What the execution showed

**How the steps were made.** A small agent made each batch of steps, one commit per step, with
a failing test first. A second agent reviewed the batch and repaired what it found. A final
review then read every commit and ran the settings that the tests of the step did not run. The
follow-up commits come from these reviews.

**The checks at the end.**

1. The suite without the slow tests gives 2741 passed and 12 skipped at `9470eda`. It gave 2604
   passed and 12 skipped before Part 1. The dead-code steps removed 23 test cases with the code
   that they tested, and the other steps added 160.
2. A guard of 49 small public calls with fixed seeds was run before the step B-07 and after the
   last step. Every number of every result is the same to the last digit. The steps from B-07 on
   therefore changed no result of these calls. The calls cover every mode, the three kinds of
   stream, shifting windows, decoders, permutation tests and two workers.
3. The eight tests of the pretrained backbone skip in the container, where torchvision is missing.
   One run with a copy of torchvision 0.29.2 beside the environment passed all eight.
4. The linter's rules for unused and undefined names pass on the package.
5. CI passed after the push, on Python 3.11 and 3.12 and at the lowest supported versions of the
   dependencies. With step B-21 the suite gives 2745 passed and 12 skipped.
6. The five tutorial notebooks were run at `b712070`, on the CPU of one machine and one notebook at
   a time. All 85 code cells ran. The stored outputs come from another machine, so equal digits
   were not expected everywhere. The notebooks themselves are unchanged.
   - The notebooks print 137 estimates with a spread over repeats. Of these, 136 differ from the
     stored value by less than one spread, and 91 by less than a tenth of it. One differs by 1.25
     spreads, the SMILE estimate at 10 bits in notebook 05.
   - Seven single runs differ from their stored value by more than 5 %. The largest difference is
     one repeat at 400 samples for 20 latent dimensions (0.46 against 0.73), in the table where
     notebook 02 shows what too little data does. The six others differ by 7 to 13 %. They are
     two more repeats of that table, a transfer entropy of 0.04 bits, two cases that notebook 02
     shows as estimates that cannot be trusted, and one estimate from evaluation groups of 64
     samples.
   - The notebooks store 296 warnings, and the run raised 285, with no kind that the notebooks do
     not store. The warnings about the data are equal in number. Every difference is in a warning
     that judges the held-out curve of one training run. Four of these five warnings come from
     `training/epochs.py`, a module that Part 1 did not change. The fifth comes from the trainer,
     and the steps of Part 1 that touched the trainer changed no number of the guard of item 2.

**What changes for a user.** These are the behaviours that differ from `52ab085`.

- A window that is not a whole number of samples takes every sample stamped inside it on every
  route. On the route by sample number, 0.5 s at 25 Hz was 12 samples and is now 13 (C-01).
- A chunk of a rigorous ladder contains rows of the whole plan. Streams of two rates whose
  whole-sample steps differ in time are put on one grid in time (C-05).
- With `encoding='full_trajectory'`, a label after a gap keeps its place in time (B-21).
- Spike times that are not sorted are sorted before they are binned (B-01). A spike stream takes
  no `sample_rate` (B-02), its binned form reads `n_seconds` (B-16), and a setting or a time
  vector that it does not read is reported (B-17, B-20).
- `run()` validates `n_permutations` (B-03), restores the cuDNN flags (B-04), and lets Python
  report an unknown argument (B-06). Its small-sample warning counts the windows that are built,
  also when `drop_empty_windows` removes some (B-18).
- The two transfer functions take `prediction_horizon` (B-14). With `rigorous=True` and
  `bidirectional=True` they correct the direction from X to Y only and say so (B-12).
- `scheduler_params` can override the library's own scheduler arguments (B-07).
- A list `hidden_dim` is refused where an encoder or a decoder takes one width (B-08), and
  `TransformerDecoder` refuses a width that its heads do not divide (B-19).
- With `use_decoder=True`, the decoder of Y follows the settings of Y. The message that an
  encoder without a decoder of its own gets an `MLPDecoder` is now a warning (B-09).
- `lag` and `dimensionality` choose between the CPU and a GPU as the other modes do (C-02).
- The directionality index is NaN whenever one direction is NaN (B-11).
- A rigorous difference quantity warns about too few gammas as `mode='rigorous'` does (C-03).
- `plot_embeddings` takes `show`, and `animate` draws a legend or a colour bar (B-10). A result of
  a named function carries its name in the title and in `summary()` (C-04). `plot()` of an
  estimate without a training history draws one bar (B-15).
- `Trainer.train` no longer takes `save_best_model_path`, and `extract_embeddings` refuses a file
  that is not in the format that `Training(save_best_model_path=...)` writes (X-06).
- The datasets no longer have `apply_noise`, `apply_precision` and `reset`, and `SubsetView` is
  gone (X-01, X-02).

**Seen and left as it is.** The reviews met a few things that are no faults of Part 1.

- `conditional_transfer_entropy` is titled "Transfer entropy" in a plot, because its mode is
  `transfer`.
- The bar of a KSG estimate is titled "Estimate", also for a named function.
- `Results.compare` of two KSG estimates raises, because it compares training histories.
- A decoder for a custom encoder class is an `MLPDecoder`, and the warning names the class.

## The open points and their decisions

Three points were open when Part 1 was pushed. The owner decided them on 3 Dec 2026.

1. **Q-03, a categorical stream and its clock.** The fault in `full_trajectory` is fixed (step
   B-21). The missing messages wait for Part 2.
2. **The rule of C-05 for two sample rates.** The rule keeps the rows aligned. It does so by
   reading a continuous stream between its samples, as the mean of two neighbours. That creates
   values that were not recorded. In a simulation with a known answer the estimate rose from 0.35
   to 0.44 bits (`established/two_rates_reading.py`). The owner decided the rule for the whole
   library: a window contains recorded samples only. Part 2 builds it, and
   `plan/part2/README.md` records the decision. Until then the library reads as it did.
3. **B-20, a time vector for a spike stream.** It stays a warning.

## What was checked before Part 1 started

Three kinds of evidence say what is wrong and what is right in the library today.

1. **The test suite.** CI passed on `dev` at the source from which Part 1 starts.
2. **The audits and their second pass.** Six audits read the package, and a second pass ran code
   to confirm or refute 35 of their claims (`plan/evidence/verification.md`). The confirmed
   claims are the B and C steps. Four claims were refuted and are not steps.
3. **The flow check.** Forty-two checks ran through the public calls
   (`flow_check/README.md`). Two routes to one quantity gave identical numbers in all 16 pairs
   that were tried. Every named function and every mode that estimates a quantity gave its known
   answer with KSG, within the bias of KSG. The quantities that must be zero were close to zero.
   The one failure was `plot()` on a KSG estimate (step B-15).

The flow check used continuous data only. Spike and categorical data with known answers,
`mode='precision'`, rows that shift, decoders and a GPU were not covered. Five behaviours that
the audits had only read in the code were run afterwards. The last section of `fixes.md` gives
what they showed.

## What Part 1 leaves to Part 2

- One engine for the modes, one ladder, and one builder of windows. Part 1 makes the copies
  agree, and Part 2 removes them.
- The public names that nothing uses: `set_verbose`, `plot_cross_correlation` and
  `analyze_mi_heatmap`.
- The rule for messages (what is a log line, what is a warning, what raises).
- The form of the public API, the registries of names, the moves between modules, and every new
  feature.
- The set of settings "given by the caller" that also contains 16 defaults. It has no visible
  effect today.
- The rule that a window contains recorded samples only, the clock checks of the sampled
  streams, and a message for a time vector that is given without a processor and is not read.
- Three things that Part 1 found alive: the `device` argument of the datasets with the import of
  `utils.get_device` in the data layer (X-03), the `window_manager` argument of the temporal
  datasets (X-04), and `Estimator.to_base_params` beside the two keys that `run.py` builds by
  hand (X-05).
