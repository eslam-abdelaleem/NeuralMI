# Part 1: the library correct and coherent as it is

Part 1 makes `neural_mi` correct as it stands today. It fixes each behaviour that is wrong,
removes code that nothing can reach, and adds the tests that were missing. It changes no public
name, moves no module and adds no feature. Part 2 (`plan/part2/`) reorganises the library, and it
is parked until Part 1 is done and discussed.

Part 1 starts from commit `52ab085` of `dev`. Line numbers in this folder refer to the source at
that commit.

## The files of this folder

| File | What it contains |
|---|---|
| `map.md` | The library as it is. The path of a call from its arguments to its result, the ten modes, the twelve named functions, and every place where two paths do one job. |
| `fixes.md` | Every step of Part 1, in the order of execution. |
| `flow_check/` | The scripts and the results of the flow check. |
| `established/` | The scripts that ran five behaviours which the audits had only read, and the probe of chunks behind step C-05. |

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
| C-01 | A window contains every sample stamped inside it | done, `60b4653` |
| C-05 | A chunk contains the rows of its parent, and streams of two rates stay together | done, `c21869f`. Found in the review of C-01 |
| B-03 | Validate `n_permutations` | done, `15c6b88` |
| B-04 | Restore the cuDNN flags after a call | done, `ae4b1c7` |
| B-05 | Copy a mutable default when it is applied | done, `2ae515b` |
| B-06 | Let Python report an unknown argument of `run()` | done, `f85cb94` |
| B-18 | The small-sample warning counts the rows that are built | done, `f407a5c` |
| B-14 | `transfer_entropy()` takes `prediction_horizon` | done, `354c8e0` and `6419a12` |
| B-13 | Say in the pages where two calls differ by design | done, `4caa3d8` and `8988c12` |
| B-07 | Merge `scheduler_params` with the scheduler's own arguments | open |
| B-08 | Refuse a list `hidden_dim` where an encoder or a decoder cannot use it | open |
| B-09 | Build each decoder from the settings of its own side | open |
| B-19 | `TransformerDecoder` refuses a `hidden_dim` that its heads do not divide | open |
| B-11 | Compute the directionality index in one place | open |
| B-12 | A ladder of transfer entropy trains one direction | open |
| C-02 | `lag` and `dimensionality` choose the device as the other modes do | open |
| C-03 | The second ladder counts gammas and warns as the first does | open |
| B-10 | Give `plot_embeddings` a `show` argument and `animate` a legend | open |
| C-04 | A result of a named quantity is titled with its name | open |
| B-15 | `plot()` draws a bar for an estimate without a training history | open |
| X-01 | Delete the corruption methods of the datasets and their copy of the data | open |
| X-02 | Replace `SubsetView` by a tensor of indices | open |
| X-03 | Delete the `device` argument of the datasets | open |
| X-04 | Delete the arguments that nothing passes or reads | open |
| X-05 | Delete the functions and tables that nothing calls | open |
| X-06 | Delete the second way to save a network and the loader of its format | open |
| X-07 | Delete the unreachable branches in the models | open |
| X-10 | Correct the comments that name things that are gone | open |
| Q-01 to Q-05 | Five behaviours that nobody had run | done. Four are faults (B-16 to B-19, and Q-03 open) |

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
