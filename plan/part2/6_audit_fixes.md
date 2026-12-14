# Part 2: the fixes after the audit

**State on 13 Dec 2026.** A second session audited the branch `streamlined` at commit `f2a49a2` on 10 Dec 2026. It changed no file of the library. This file lists every fix that the audit found, as steps in the form of the other files of this folder. The owner decided on 10 Dec 2026 that the implementing session makes the fixes and that the audit checks each batch afterwards. The part "The decisions of the owner" lists what the owner decided on that day and on 11 Dec 2026. The part "What waits for the owner" says whether a step still needs a decision. A second audit followed on the same day. It compared the library with each written rule and with each step of the plan. Its steps are F-24 to F-31. Two readers then tried to refute ruling G-09 on the lag. Their check found the fault of F-32. The owner asked on the same day whether the audit is complete. It was not: no audit had tested the rows of a call on data with a known content. A third pass ran such tests. The part "What the audit covers and what it does not" gives its results, and F-32 to F-35 have what it found. On 11 Dec 2026 the owner asked how the offset of the windows could change a precision at all. The questions of that day gave the rule of G-32 and the present form of F-35. The owner also set no limit on the length of a function (F-36). The implementing session then made the batches `release` and `bugs`. The audit checked both on 11 Dec 2026. The part "The reviews of the batches" gives the results. The review of `bugs` amended ruling G-31 and added the steps F-37 and F-38. The owner decided on the same day that these two steps run now. The implementing session made them. The audit checked them on 11 Dec 2026. Both are done. The review found that a categorical signal that is slower than the window is held by every window near it since F-32. The owner then asked whether the library has a rule for such labels. It has one, item 11 of "The rule in detail". Ruling G-31 of the audit had replaced it. The owner had not been asked. The owner said on 11 Dec 2026 that an audit applies the written rules and writes no new one. The audit then checked each of its rulings against the plan. The part "The check of the rulings against the written rules" has the result. F-39 and F-40 repair the reading of the labels. On 12 Dec 2026 the owner confirmed the wording of the rules for an audit and chose the reading of each of the two steps. On 13 Dec 2026 the owner chose what a slot of labels holds when two labels fall into it (F-40). On the same day the owner gave the audit the list of a separate audit of the branch, with fifteen findings and three places where this file works against the library. The audit ran each of them. The part "The findings of the separate audit of 13 Dec 2026" has the result and the steps F-41 to F-50. The owner answered four open points of that part on the same day: F-45, F-49, F-50 and one sentence of ruling G-14. A reader on a smaller model then checked the ten new steps against the pages and the tests, and the audit corrected seven of them. The owner said on the same day that the work may miss faults and may hurt what works. The audit wrote two checks for this, `established/rules_as_checks.py`. The part "The rules as checks, and a record of what each call returns" has them. The implementing session then made the third round of `bugs`, the steps F-39 and F-40. The audit checked the round on 13 Dec 2026. Both steps do what their field **Change** asks. The review found four faults in the two readers of labels. The steps F-51 to F-53 have them. The file has 53 steps.

Three words need a note. "The audit" is the session that wrote this file. A step of this file has the letter F and a number, as in F-05. The letter is a suggestion of the audit. "The earlier form" is the library before Part 2, with `nmi.run(x, y, mode=...)` and the group `nmi.Processing`.

## How to use this file

The rules of `README.md` ("How to use this plan") and of `HANDOVER.md` ("How one step is done") apply to every step. Five points are specific to this file.

1. Line numbers refer to commit `f2a49a2`. They drift with the first steps, so find each symbol by its name.
2. `established/audit_reproductions.py` runs every behaviour that this file reports as a call. Each line of its output starts with the step that the line belongs to. Its docstring contains the output at `f2a49a2`. Run it before and after a step, as `python plan/part2/established/audit_reproductions.py 2>/dev/null`. It takes about 25 seconds. Twenty-four more scripts of that folder print the numbers of single steps: `wrong_values.py` (F-20), `flow_map.py` (the map of a call), `split_gap_overlap.py` (F-21), `lag_with_the_time_logic.py` (G-09 and F-24), `rows_of_every_path.py` (F-32 and F-33), `mechanics_checks.py` (F-34), `networks_against_exact_values.py`, `settings_never_run.py`, `dimension_and_precision.py` (the earlier form of F-35), `moved_rows_of_every_path.py`, `offset_moves_both_signals.py`, `offset_with_exact_pairing.py` and `offset_on_trials_with_gaps.py` (F-35), `labels_beside_their_samples.py` (F-37 and F-38), `spikes_on_edges_after_the_fix.py` (F-38 and F-23, item 10), `labels_slower_than_the_window.py`, `labels_under_each_reading.py`, `which_window_holds_a_slow_label.py` and `two_labels_in_one_slot.py` (F-39 and F-40), `separate_audit_reproductions.py` (F-41 to F-50, F-26, item 6, and F-29, item 20), `rules_as_checks.py` (the two checks of 13 Dec 2026), `labels_far_from_their_slot.py` (F-51), `label_readers_after_the_third_round.py` (F-52 and F-53), and `package_shape.py` (F-10, item 28, and F-36). The folder `established/probes_10dec/` has the probes of the third pass.
3. A step that changes a behaviour gets a test that fails on the code before it. The owner asked for this in the reviews of the phases W, T and A.
4. A step has the fields of the other files. Two fields are added. **Waits for** names the decision that the step needs before it runs. **Older** says that the behaviour exists in the library of Part 1 as well, so the step repairs no error of Part 2.
5. A step applies a written rule and quotes it in its field **Rule**. The owner said on 11 Dec 2026 that an audit writes no new rule. `CLAUDE.md` has the five rules that follow from it ("An audit or a review applies the written rules"). A ruling of this file is no written rule. A step whose fix would change a written sentence waits for the owner. A step changes only what it names. The implementing session and the audit run the same calls on the code before a step and on the code after it, for every kind of input that the changed code reads and for every value of a setting that it reads. A difference that the step does not name is a finding.

The audit found each point in one of three ways. It ran a call and read the result. It read the lines. In the third way, one of nine readers reported the point, and the audit then read the cited lines. Where the audit only read the lines of a reader and did not run the claim, the step says "read".

## What the audit ran

| Check | Result at `f2a49a2` |
|---|---|
| `python -m pytest` on the owner's machine | 3193 passed, 2 skipped, in 406 s |
| `python -m sphinx -W --keep-going -b html docs/source OUT` | builds without a warning |
| The public surface | fourteen functions. Each lists the shared arguments in one order. The package has no `run`, no `mode` and no `Processing` |
| The numbers of the snapshot of S-02 at its first commit (`5ccd82c`) against the snapshot of today | 55 of 60 cases keep every number. The other five are `estimate_late_y_stream` and `estimate_spikes_x_continuous_y` (W-13), `transfer_rigorous` and `named_transfer_entropy_rigorous` (E-07) and `named_instantaneous_mi` (A-15, fifth digit) |
| The layers | `tests/test_layers.py` passes with two empty allowlists |
| The stored outputs of the five tutorials and of the figure notebook | every code cell ran, and no output is an error |
| The README quickstart and about 45 code blocks of `reference/USING.md` (a reader ran them) | every block runs. The quickstart prints 1.986 bits against an exact value of 2.000 |
| The fast suite on a copy of the branch without `plan/`, `paper.md`, `paper.bib`, `IDEAS.md` and `CLAUDE.md` | 1 failed, 3170 passed, 2 skipped (F-01) |

The audit did not read the result of CI for the last push, because the machine has no `gh`. It did not run a call on a GPU or with more than one worker beyond what the suite runs. It did not run the tutorials again. Four commits changed the package after the tutorials ran (`383a025`, `770d5a4`, `23af110` and `c77ed21`), so a stored log line can differ from what a user sees.

## What the audit covers and what it does not

The owner asked on 10 Dec 2026 whether this is the complete audit of the library. It is not. This part says what is covered and what is not. The first audit read the code by area. The second audit compared the library with each step of the plan and with each written rule, and passed 895 wrong values. Neither tested that a call builds the right rows and returns the right number on data with a known answer. A third pass on 10 Dec 2026 ran such tests. It found F-32 to F-35 and no other fault in the areas of the table. A row of the table holds for the cases that its probe ran. The paragraph on the separate audit below the table names three areas where a probe ran too few cases.

Four readers on a smaller model started the third pass and were stopped before they reported. The audit ran their scripts again and read every output. The scripts are in `established/probes_10dec/`, with the outputs of that run.

| Check, on data with a known answer | Result | Where |
|---|---|---|
| The rows of a call: two signals on a clock in 11 situations and 3 windows, and spikes beside a signal on a clock | 240 cases. 164 follow the rule of their kind of signal, among them all 33 cases of two continuous signals. F-32 and F-33 have the other 76 | `established/rows_of_every_path.py` |
| A function over time on records in ten situations of their clocks, with a planted delay | the same four estimates in all ten | `established/mechanics_checks.py`, part 1 |
| Two workers, the seed and the GPU of the machine | Two workers give the numbers of one worker in four calls. A seed gives the same numbers again, and another seed gives other numbers. `device='mps'` gives 0.894 where the CPU gives 0.894 | the same script, part 2 |
| A script without the `__main__` guard that passes `n_workers=2` | It does not return (F-34) | the same script, part 3 |
| Estimates against exact values for Gaussian data, with the two estimators that train no network | `mi` with 1 and 3 channels, with and without a window, `conditional_mi`, `interaction_information` and the eight functions over time agree with the exact value within 0.08 bits with the Gaussian estimator. KSG agrees within 0.04 bits in up to 2 dimensions for each signal and reads low above. A second KSG on the same rows reads as low, so the library adds no error | `probes_10dec/numbers/`, t1 to t4d |
| `custom_quantity` with the specification of a named function | the number of the named function, for 10 quantities and both estimators | t5 |
| A planted lag and a planted pair of channels | The estimate is high at the planted lag for delays of -3 to 3. The matrix of the pairs is high at the planted pair, and the matrix of `transfer_entropy` for three channels agrees with the exact matrix | t6, t6e, t6f, t7 to t7c |
| The permutation test without a dependence | 300 data sets with 19 permutations: 6.7 % of the p-values are at or below 0.05, and 19.3 % at or below 0.2 | t8b |
| The split and the move of the rows at each epoch, on both routes | With the default gap, the training rows and the held-out rows share no sample, except for windows that overlap, and the call warns there. Of 66 cases, 26 have a leak and none of them is without a warning. Under a move, row i of X and row i of Y start up to half a period of the slower signal apart when the sample rates differ, 10 ms for 100 Hz beside 50 Hz. The third pass took this distance for right by item 12 of "The rule in detail" and did not test what it does to an estimate. It is the fault of F-35 | `probes_10dec/rows/`, s1, s1c, s2, s3 |
| The chunks of a ladder | The chunks follow each other, cover every row once and hold the same rows in each signal. Two neighbouring chunks share 7 samples at their border when windows of 10 samples step by 3 | s4 |
| The shifts of the permutation test, with the default of `min_shift_fraction` | Every trial is a roll of the samples of the observed rows. The other signal is untouched, and no trial has the pairing of the observed call. The probe ran no share near 0.5. F-46 has what such a share does on few rows | s5, s5e |
| `equalize_rows`, on two continuous signals with a grid over the window and with a list of lags | Every point has the rows of the point with the fewest and keeps its first rows, as A-03 says. The probe ran no spike signal and no pairs of a function over time. F-41 has what these do | s6 |
| Eleven functions with each of their options, on plain arrays, on `nmi.Continuous` and on `nmi.Spikes` | 499 cells. 489 run clean: the rows and the columns of the result, the figure, saving and loading, the seed and the units. 6 are the fault of F-02. 3 expected one order of a pair under a lag, where `reference/USING.md:465` gives both orders. 1 is a figure that asks for `config_id` and says so | `probes_10dec/matrix/`, and `outputs/matrix/cells.txt` |
| The units | Every information of a result differs by the factor 1.4427 between nats and bits, and no other column does | `probes_10dec/map/units.py` |
| The estimators that train a network, against exact values for Gaussian data | The default call gives 0.96 to 1.02 of the exact value on five pairs of up to 10 channels. The six combinations of `'infonce'` and `'smile'` with the three critics give 0.93 to 1.00. `rigorous=True` gives 0.217 ± 0.020 for 0.208 and 3.574 ± 0.031 for 3.594. `conditional_mi`, `transfer_entropy` in both directions and `active_information_storage` give 0.96 to 1.02, and 0.000 where the exact value is 0. One estimate lies 7 % above its exact value: windows of 3 samples give 0.664 for 0.623. `rigorous=True` gives 0.604 ± 0.043 there | `established/networks_against_exact_values.py` |
| `coding_precision`, where Y is the bin of X at a known width | On a continuous X with bins of 0.1 the call gives 0.2 for rounding, the right answer, and each estimate is at or below the exact value of its level. With uniform noise it gives 0.1, as the exact values do. On spike times with bins of 5 ms and the random offset off it gives 0.01, the right answer | `established/dimension_and_precision.py`, part 2 |
| `dimensionality` on views that share d factors of equal strength | Two views with 1, 2 and 4 factors give a `dimension_at_most` of 2, 2 and 4. One recording of 12 channels with 2 factors gives 3, from 2, 3 and 3 in its three splits. The value is never below the number of factors, as its name says. In the two cases where it is one above, the call warns that the restarts below the reported dimension disagree | the same script, part 1 |
| The 37 settings and arguments that the audit had never run by name | Each one does what its row of `reference/PARAMETERS.md` says, 37 of 37. The check sets the value in a public call and looks at what the library built or did. For `use_pretrained_weights` it checks the refusal only, because loading weights needs a download | `established/settings_never_run.py` |
| The moved rows of a call, on every path | 37 cases. The moved rows stay paired at every offset in 14 of them. In 23, some offsets move one signal against the other: with two sample rates, with spike times or an interpolated signal beside a signal that is read by its samples, with one sample rate on two clocks that lie a part of a period apart on a grid in time, and with a categorical signal beside a continuous one on a grid in time. With offsets that are a whole number of periods of every signal, 36 stay paired, and the one that does not has the fault of F-32 (F-35 and G-32) | `established/moved_rows_of_every_path.py` |
| What a move of one signal against the other does to an estimate, on recordings without events | Two sample rates: the default gives 1.96 of 4.00 bits over five seeds, and offsets that both signals follow give 3.88. One sample rate on two clocks 0.3 periods apart: 4.08 of 4.86 bits over five recordings, and 4.59 with offsets of whole periods (F-35, item 5) | `established/offset_moves_both_signals.py`, part 5, and `established/offset_with_exact_pairing.py`, parts 3 and 4 |
| The offset where the moved windows stay paired | `coding_precision` gives the same precision with the default and with the offset off, on white noise on one clock and on two spike signals. The default has the better baseline: 2.05 against 2.68 bits for an exact value of 2.08 (F-35, item 7) | `established/offset_with_exact_pairing.py`, part 1 |
| Windows that are cut on the clock of trials, with two signals that follow the offset | The default gives 0.59 of 2 bits and 0.68 of 3.32 bits. The offset off gives 1.84 and 3.08. A network that trains on the moved windows reads the unmoved windows worse with each epoch. The loss needs the place of a sample inside its window to carry the information. The call says nothing about the offset (F-35, item 8) | `established/offset_moves_both_signals.py`, part 2, and `established/offset_with_exact_pairing.py`, part 2 |
| Trials with gaps between them | No row holds samples of two trials at any offset. A window that is a whole trial never moves, and the default gives the estimate of the offset off (1.81 of 2 bits). A window shorter than its trial moves inside the trial (0.26 bits against 0.76). A trial keeps its window only when it starts on the grid of the windows, 4 of 200 trials in the test, and the call warns (F-35, item 8) | `established/offset_on_trials_with_gaps.py` |
| The labels of a categorical window against the samples of a continuous window on the same time stamps | After F-37 every row holds the labels of the samples of X, for seven kinds of time stamps and for a second clock up to 0.7 periods late. The call keeps every window that two continuous signals keep. After F-32 alone, time stamps at 100.02 Hz gave the label of the next sample in 1000 of 19996 rows. The code before the batch gave it in 10988. `nmi.mi` of white noise and its sign gives 0.99 bits on each kind of time stamps, for an exact value of 1. After F-32 alone it gave 0.84 and 0.83 on two of them (F-37) | `established/labels_beside_their_samples.py`, parts 1, 2 and 4 |
| The rows of a chunk against the same rows of the whole plan | After F-38 every chunk of the two scripts holds the rows of the whole plan: with a spike one float number before its first window, and with labels or a continuous signal 0.3, 0.44 and 0.48 periods late with a jitter of 5 %. Before F-38 other rows stood in 40 of 40, 76 of 113 and 35 of 113 chunks. Three smaller differences are left: the values of a chunk under `'sinc'`, the span of a row of a chunk under an interpolation, and the width of a chunk (F-25, item 6, and F-23, item 12) | part 3 of that script, and `established/spikes_on_edges_after_the_fix.py`, part 1 |
| A categorical signal with fewer than one label for each window | Since F-32 every window near a label holds it. With one label every 2 s and a window of 0.5 s the call keeps 399 of 399 windows. One label is held by up to 4 of them. Before the batch it kept 99 and warned. `nmi.mi` gives 0.14, 0.45 and 0.60 bits for three meanings of a label, where one window for each label gives 1.00, 1.00 and 0.96. The three encodings give the same rows (F-39) | `established/labels_slower_than_the_window.py`, parts 1, 2 and 4 |
| The sentence of the plan for a window of labels, on labels on a clock | Item 11 of "The rule in detail" builds a window from the labels that fall inside it. Read by the stamps as it is written, it gives a window the first sample of a continuous window in 196 of 399 windows on the time stamps of X, and in none on a second clock that is 0.3 periods early. The reader of today gives it in every window of 20 cases (F-39, item 2) | `established/labels_under_each_reading.py`, part 1 |
| Which window holds a label that is slower than the window | Two readings give each label one window. The window whose start is nearest gives 1.00, 1.00 and 0.90 bits for a label just before a start, where the window that the label falls in gives 0.00, 0.00 and 0.87. For a label 0.40 s after a start they give 0.97, 1.00 and 0.79 against 0.80, 0.78 and 0.97 (F-39, item 4) | `established/which_window_holds_a_slow_label.py` |
| A categorical signal whose time stamps lie on no clock | With labels at random times, about one every 0.3 s, and a window of 0.5 s, 93 of 658 labels are held by no window and 27 by two. Before the batch every row of `'majority_vote'` and of `'probability'` held exactly the labels that are stamped inside its window. `'full_trajectory'` left out 158 of 664 labels where two labels fell into one slot (F-40) | `established/labels_under_each_reading.py`, part 3, and `established/labels_slower_than_the_window.py`, part 4 |
| The fifteen findings of the separate audit of 13 Dec 2026, each as a call | Fourteen reproduce as the list states them. A grid over `sample_rate` gives a wrong message and no wrong number (F-41 to F-50) | `established/separate_audit_reproductions.py` |
| Eight sentences of the pages as comparisons of two calls, on 638 generated calls | 1237 checks, 196 of them fail. Each failure belongs to F-41, F-42, F-45, F-47 or F-48 | `established/rules_as_checks.py` |
| What the 638 calls return on the commit before the batch `bugs` and on `ae32624` | 8 calls return something else, all of them on labels. Six are the two faults of F-39 and F-40 | the same script, `record` and `compare` |
| The warning about labels that are stamped far from their slot, on 58 kinds of time stamps | The number in the warning is the count of F-40 in all 58 calls. The call warns in 8 of the 14 calls in which X and the labels share their time stamps. Every row of these calls holds the labels of the samples of X. With the setting that the warning names, 7201 of 19906 to 10288 of 20000 rows hold them with a window of one sample. `nmi.mi` then gives 0.18 and 0.12 bits where the default gives 0.99 (F-51) | `established/labels_far_from_their_slot.py` |
| A label that is slower than the window, on a regular clock and at the bound of its rule | With a step of one label period the call cuts its rows by sample number. The offset of the windows then moves X by up to one step against a label that stays. A window then holds a label that is stamped up to 1.8 windows from its start. `nmi.mi` gives 0.01 bits there, where the same time stamps with a jitter of 0.01 ms give 1.00. Of 266 labels that lie 0.45 windows after a start, 195 are held by two windows (F-52) | `established/label_readers_after_the_third_round.py`, parts 1 and 2 |
| Two labels with one time stamp under `reading_method='timestamps'` | The call stops. The reader of F-40 holds both labels when it is called alone. Two spikes with one time stamp run. With two labels on every time stamp the measured period is 0 s (F-53) | the same script, part 3 |

The owner asked on 10 Dec 2026 for three points that no audit had covered: the networks against exact values, `dimensionality` and `coding_precision`, and the 37 settings that the audit had never run by name. The four rows from the networks to the 37 settings are these three points. They found an earlier form of F-35 and no other fault. That form named windows that are aligned to events as the cause. The owner asked on 11 Dec 2026 how the offset could change a precision at all, because it moves both signals and acts on the training only. The owner asked again the same day whether the moved windows of both signals are still perfectly paired. The last five rows of the table are the check of these questions. The owner's description of the design is right. It holds for two signals that are cut by one clock. The fault lies in the offsets that a call draws. A signal on another clock cannot follow them, so one signal moves against the other (F-35). Two readers on a smaller model then tried to refute the rows and the estimates of F-35. They changed no file. They found no wrong number. They found the case of a categorical signal, the condition of the two clocks, the narrower form of the trial case and three gaps in the script of the rows, and F-35 has all of them. The audit ran each of their findings again before it took it.

The separate audit of 13 Dec 2026 found fifteen points that the three passes of the audit had missed. Three areas of the table had a probe that ran too few cases. The probe of `equalize_rows` ran two continuous signals and no spike signal. The probes of the permutation test ran the default share of the shift. The 499 cells of the eleven functions ran grids over an option of the estimator, over the window and over the lag. They ran no grid over a setting of a record. They compared no record of a result with its call. The part "The findings of the separate audit of 13 Dec 2026" has the fifteen points.

No audit has covered the four points below. The owner called them "non blocking" on 10 Dec 2026.

1. *Other machines.* One call ran on the GPU of the owner's machine (`mps`). Nothing ran on CUDA. The audit did not read the result of CI.
2. *The tutorials.* They were not run again (the part above).
3. *Recorded data.* Every check uses generated data. F-33 expects spikes on the edges of bins in recorded data and did not measure them. No check loaded the weights of a network of torchvision.
4. *The origin of the faults.* Only the code of the lag was compared with `origin/dev`.

Three observations of the third pass have no step. Two neighbouring chunks of a ladder share samples at their border when the windows overlap. KSG with its default rank transform reads 0.85 bits on data with an exclusive-or dependence of 1 bit, and 1.00 with `gaussianize=False`. The call warns that KSG assumes continuous values. `nmi.mi(x, pairwise=True, lag=...)` estimates both orders of a pair at the lag 0 as well, where the two orders are one quantity. F-48, item 4, has this third observation since 13 Dec 2026.

The owner asked on 11 Dec 2026 whether the library is what was planned once the steps of this file are done, and whether it reads as if it was written in one go. The steps come from reading and from running calls. `established/package_shape.py` adds three counts that treat every file of `neural_mi/` in the same way.

1. *The size.* The package has 71 modules, 25521 lines and 999 functions and methods. The median function has 7 lines of code, and nine of ten have at most 33. Ten functions have more than 100 lines of code. The longest are `_library_critic` (320 lines and 95 branch points), `animate_training` (282), `run_dimensionality_analysis` (179), `engine._estimate` (177), `epochs.diagnose` (173), `Trainer.train` (173) and `engine.resolve_call` (170 lines and 27 parameters). The plan has no rule on the length of a function, and no step of this file shortens one for its length. F-05, F-06 and F-20 take the second round of checks and the second reading of the streams out of `_estimate` and `resolve_call`. The owner set no limit on 11 Dec 2026, and a function may be divided where that is easy (F-36).
2. *Repeated blocks.* 19 runs of five identical lines of code stand in more than one place. 14 lie inside `models/decoders.py`, two in the processors of `data/processors/`, and one each inside `models/critics.py`, `models/embeddings.py` and `visualize/animate.py`. No run joins two modules of the engine, of the analyses or of the training. The second homes that the audits found there are the same job in other words, and a search for identical lines does not see them. F-10 has the runs (item 28).
3. *Lines that show a history.* The package has no line with a mark of open work, such as `TODO`. Five of its lines name the plan, a step or the owner, and F-01 lists them with a sixth. The tests have 45 such lines and the pages have 4 (F-01 and F-17). A comment that tells an earlier state in plain words has no word to search for, so F-13 rests on reading.

## The rules as checks, and a record of what each call returns

The owner said on 13 Dec 2026: "we keep finding smaller or bigger things, and we also keep coming back to the same exact point of you asking about something that the library has an explicit exact rule and there's precedent for it. It makes me worried that what we're doing here is first not finding everything, and second, actually hurting what we have and introducing new things while we are trying to actually make everything consolidated. i don't know how to check for that".

Both worries rest on facts of this file. The three passes of the audit, the separate audit of the owner and the readers each found faults that the others had missed. Each of them looked where it had an idea of a fault. One fix has hurt what worked. F-32 broke two kinds of labels. The suite, the snapshot and the 240 cases of `established/rows_of_every_path.py` passed on that day. The audit also wrote sentences that would have changed a rule of the library. The part "The check of the rulings against the written rules" lists them. A person or a reader caught each of these. No check of the repository did.

The audit wrote `established/rules_as_checks.py` on the same day. It is a first form of two checks. Neither needs an idea of where a fault lies. Neither needs a known answer.

**The rules as checks.** Many sentences of the pages say that two calls agree. `reference/USING.md:742` has "A configuration also gives the same number alone or in a grid, in any order, and whether a setting is passed in the call or as a grid value." The script builds its calls from the twelve functions of a quantity, from eleven keys that a call can vary and from six arguments that a call can add to a list. It then compares the calls in pairs. Every call uses the Gaussian estimator or KSG, so the script trains nothing and takes about 20 seconds.

| Check | How many fail on `ae32624` | The step that has them |
|---|---|---|
| Each value of a list returns what the call with that value returns | 31 of 241 | 27 in F-42, and 4 in F-48, item 4 |
| The list written the other way returns the same values | 18 of 241 | F-42 |
| The two orders of a list draw and summarise themselves in the same way | 12 of 205 | F-48, item 3 |
| `result.settings` holds no value of one configuration for a key that the call varies | 107 of 205 | F-47 |
| A list of one value returns what the call with that value returns | 22 of 241 | 18 in F-42, and 4 in F-48, item 4 |
| `equalize_rows` gives every value of a list the rows of the value with the fewest | 4 of 61 | F-41, item 2 |
| A call that varies two keys returns what its four separate calls return | 0 of 21 | |
| A quantity that cannot be negative is not reported below zero | 2 of 22 | F-45 |

The 1237 checks find seven of the fifteen findings of the separate audit from the sentences of the pages alone: the findings 2, 3, 4, 7, 9, 10 and 12. They find one behaviour that no step had, the pairs at the lag 0 of a list. The audit had noted it on 10 Dec 2026 without a step. It is item 4 of F-48 now. The checks find nothing else in the calls that they hold.

**The record.** `record FILE` writes what each of 638 calls returned: the rows that it read and its estimates, or the text of its refusal. `compare FILE FILE` lists the calls that return something else in the second record. The audit recorded the commit before the batch `bugs` (`da39d55`) and the commit `ae32624`. 8 of the 638 calls return something else. All 8 are calls on labels. Three are one label every 2 s: 19 of 79 windows before the batch and 79 of 79 after it. Three are labels at random times: 64 of 79 windows before and 69 of 79 after, with other rows. These six lines are the two faults that the batch brought in (F-39 and F-40). The comparison of `da39d55` with the last commit of the batch, `2034380`, has them as well, so they would have stood in a review on the day of the batch. The other two lines are the repair of F-32 and F-37 for labels on the samples of X.

**What the two checks do not see.** They see only the calls that they hold: twelve functions, eleven keys, six added arguments, four kinds of labels and one case of spikes on the edges of bins. They hold no trained network, no call of `dimensionality` or of `coding_precision`, no figure and no saved result. A fault outside these calls passes both checks. A fault that is found in another way shows which calls are missing. The calls are then added, so the script keeps every kind of call that once showed a fault.

**How the two checks are used.** Rule 5 of the part "An audit or a review applies the written rules" of `CLAUDE.md` asks for the same calls on the code before a fix and on the code after it, and it calls a difference that the step does not name a finding. The record is the tool for that rule. The implementing session records the calls before and after each step and names the step for every changed line in its paragraph "As executed". The audit does the same for each round and runs the checks. A changed line or a failure without a step is a finding.

**What comes next.** The audit widens the two checks before the fourth round of `bugs` starts. The wider form takes every setting of the tables of the library as a key. It adds the kinds of data of the earlier probes, the two measurements and a small set of calls that train a network. The audit told the owner of this plan on 13 Dec 2026. The owner has not answered on it.

## The decisions of the owner

The owner answered the fifteen questions of the first audit on 10 Dec 2026. The table gives what is decided. Its row on the offset of the windows is of 11 Dec 2026. A step that the table names no longer waits for that point.

| Point | The decision of the owner |
|---|---|
| Who makes the fixes | The implementing session makes them. The audit checks each batch afterwards. The audit pushes nothing |
| This file | The name of the file and the letter F stay |
| F-01, item 3 | No file that reaches `main` names the plan, a phase or a step. The owner's words are "main is front facing that doesn't see any development" |
| F-04 | A rung of a difference reports the ceiling of its rows and the saturation of its joint term |
| F-07 | One thing has one word. Ruling G-01 settles the word |
| F-09, item 13 | `custom_smoothing_fn` stays and becomes a setting of `nmi.Evaluation` (F-31) |
| F-16 | A choice follows the grammar of the library wherever the grammar covers it. The owner's words are "whatever choice we have should be consistent with what we have in the library and decided on" |
| F-19 | A lag is a count of samples or a time. A count takes no fraction. A time follows the rules of the library for time. A lag that the library cannot apply stops the call with the reason (F-24) |
| F-23, item 3 | The two paths give one answer. Ruling G-06 settles the answer |
| F-22 | The lines of the defaults go to the debug level only. The owner's words are "they're in the results if anyone wants to look" |
| F-23, item 6 | The library has no dead code and no residue. The owner remembered that the line of `TMPDIR` belonged to the time when the networks were saved on disk (G-08) |
| F-25, items 1 and 2 | The planning settles the window and the step (W-01, W-12 and W-13). The audit changes nothing there (G-11) |
| F-24 | The lag follows exactly what the agreed time settings use, so that the same logic holds for both. The owner said this after the table of an earlier form of G-09 (G-09) |
| G-09 | The owner agreed to the ruling on the lag, with its two tables |
| What the audit still closes | The owner asked for three of the seven points that no audit had covered: the networks against exact values, `dimensionality` and `coding_precision`, and the 37 settings that the audit never ran by name. The owner called the other four points "non blocking" |
| A time setting that a call reads as another value | The call says so in a Python warning, for a window, a step and a lag alike (G-30). The owner's words are "whenever we ignore something, we should tell i think. in the way consistent with the library of course" |
| The offset of the windows | The offset is an augmentation of the training. It moves both signals together, because a move of one signal against the other destroys information. `coding_precision` depends on it only through the network that it trains. The owner's words of 11 Dec 2026 are "the shift should've been on both sides. of course if you shift one against the other you're destroying information". The owner said the same day how the moved windows are meant: "we still see 1000 perfectly paired windows (maybe 999) with slightly different starting point, so the content of the window is slightly changed, but the clock on both is still identical". The owner then gave the rule: "whenever there's a shift in the training (whihc again is on by default, it's an augmentation effectively whenever we have windows) then it should shfit things properly wherever they're coming from or how they're specefied". The owner named its limit as well: two signals of different size have different rates, and the rates should then be specified (G-32, F-35 and F-26, item 2) |
| The length of a function | No function has to be cut, and no limit holds. A function may be divided where that is easy. The owner's words of 11 Dec 2026 are "we don't have to cut them, but if they can easily be done, then we can cut. i won't impose a strict limit" (F-36) |
| The steps F-37 and F-38 | They run now, as a second round of the batch `bugs`, before `streams`. The owner said "should be now" on 11 Dec 2026, after the review of that batch |
| The files of the audit | The implementing session commits the report and the scripts of the audit, as it did in `da39d55`. The owner's words of 11 Dec 2026 are "the plan and its updated can be comitted like what we do now. we'll clean that later" |
| F-30, item 9 | The figure of one configuration with several repeats stays |
| An audit and a new rule | An audit applies the written rules and writes no new one. The owner's words of 11 Dec 2026 are "i want to add something that makes us not do that kind of stupid mistakes again, that we introduce new rules while auditing what's supposed to make sure that we stick to the rules". The part "An audit or a review applies the written rules" of `CLAUDE.md` has five rules. The audit wrote their wording. The owner confirmed it on 12 Dec 2026, with the word "yes" |
| The rule of the plan for a window of labels | It comes back where the library has a rule for the case and the result is consistent. The step runs now, as a third round of `bugs`. The owner's words of 11 Dec 2026 are "If this is what the library has a rule for and it's consistent, then yes" and "yes". The audit then measured that the sentence of the plan is right for two kinds of labels and wrong for labels on a clock (F-39, item 2). F-39 and F-40 therefore bring one question each |
| F-39 | Reading a. A label that is slower than the window belongs to the window whose start is nearest to it. The owner chose it on 12 Dec 2026, with the word "a" for the table of the step |
| F-40 | Column A. The user says with a setting of `nmi.Categorical` that the labels are read at their time stamps. A default call on labels off a clock runs as today, warns and names the setting. The owner chose it on 12 Dec 2026, with the word "A". The call that the owner saw was `nmi.Categorical(labels, timestamps=t, reading_method='stamps')`, with the name marked as a suggestion of the audit. On 13 Dec 2026 the owner chose way c for a slot of `'full_trajectory'` that two labels fall into: the slot counts the labels of each category. The owner's words are "c it's, as long as it's made consistent with the rest of the library". The step lists the places of the library that way c follows |
| The list of a separate audit | The owner ran a separate audit of the branch and gave its list to the audit on 13 Dec 2026, with the words "i was running a separate audit and it found the following as well". The audit ran each finding before it wrote a step (F-41 to F-50) |
| A rule that the library has | Where the library has a rule and follows it in its other paths, a path that does otherwise is a fault. The fix applies the rule. The owner is not asked. The owner's words of 13 Dec 2026 are "we already have a rule for this and library is doing somehting in a consistent way, why do we do something different? it should be a and no brainer" (F-45) and "again, we parallelize everything in the library, why do we make an exception here? there shouldn't and it should be a." (F-49). The owner said them of these two steps. The owner then agreed on 13 Dec 2026, with the words "yes add it", to rule 6 of the part "An audit or a review applies the written rules" of `CLAUDE.md`: "A rule that a reference page states counts as a written rule. Where the other paths of the library follow a rule, the path that does not is a fault. The fix applies the rule. The owner is not asked." |
| The last sentence of ruling G-14 | The refusal of a grid over a setting that nothing reads stands. The owner's words of 13 Dec 2026 are "i don't understand, we had a rule for this, right?". The library has that rule (`reference/USING.md:692-699`), so the sentence of the ruling is withdrawn |
| F-50 | The tag is a point of the release. The owner's words of 13 Dec 2026 are "the final polishing and packaging will happen later" |
| Every open point | A choice that the grammar or the rest of the library settles is no choice for the owner. The audit settles it by the rule and brings only the questions that no rule settles (the part "The rulings by the grammar") |

## The second audit, by rule

The first audit read the code by area. The owner then doubted that the implementation follows the written rules everywhere, because of the lag (F-19). On 10 Dec 2026 the audit therefore checked the library against the rules themselves, in four ways.

1. Six readers compared each of the 97 ticked steps of the plan with the library of today. Each reader read the step, its paragraph "As executed" and its "Done when", and ran a check for each item.
2. Four readers took one kind of rule each. The first took the principles and the decisions of `README.md` and checked 78 of them. The second took every argument that is a time or a count. The third took decision 2 of `CLAUDE.md` on lost samples. The fourth took the rule on a wrong name and a wrong place.
3. `established/wrong_values.py` passes 895 wrong values to 185 places where a call writes a value (F-20).
4. `established/flow_map.py` reads the imports of every module and traces nine public calls (the next part).

The ten readers were agents on a smaller model. They read and ran code and changed no file. They reported 142 findings, each with a snippet. The audit ran the snippets again. 138 reproduce. One does not reproduce and is in no step. Three are no snippets. The audit confirmed one of the three by hand (F-30, item 8) and marks the other two as "read". Many findings name the same fault from the side of another rule. The steps F-24 to F-30 group them by the rule that they break.

The audit checked the origin of one group of faults. The code of the lag is the code of `origin/dev` (analysis/lag.py:65-83 and utils.py:434-448 there). The plan has no step on the unit of a lag, and the implementing session moved the code as it was. The audit did not check the origin of the other faults of F-24 to F-30.

## The map of a call

`established/flow_map.py` measures the map. Its first part reads the imports. The package has 71 modules and 334 imports between them. No import points to a higher layer, no import stands inside a function, and no group of modules imports each other in a circle. The layers are the ones of `tests/test_layers.py`.

| Layer | Modules | Imports from the layers below | Imports inside the layer |
|---|---|---|---|
| 6 Front | `quantities`, `generators` | 6 | 0 |
| 5 Engine | `engine`, `validation` | 45 | 1 |
| 4 Analyses | `analysis.modes`, `analysis.pairwise`, `analysis.dimensionality`, `analysis.precision`, `analysis.lag` | 40 | 3 |
| 3 Estimation | `analysis.estimate`, `analysis.ladder`, `analysis.permutation`, `analysis.runner`, `analysis.task`, `analysis.assemble`, `analysis.quantity`, `analysis.grid` | 69 | 17 |
| 2 Learning core and results | `estimators/`, `models/`, `training/`, `results` | 44 | 13 |
| 1 Data and figures | `data/`, `transforms`, `visualize/` | 24 | 33 |
| 0 Foundations | `config`, `defaults`, `places`, `messages`, `units`, `seeds`, `devices`, `parallel`, `repeats`, `exceptions` | 0 | 7 |

Two modules sit in another layer than the plan gave them. The plan put `visualize/` into the front and `results` into layer 1 (`README.md`, "What the code looks like at the end"). `results` imports the figures and `training.epochs`, so the test has `visualize/` in layer 1 and `results` in layer 2. Ruling G-24 keeps the layers of the test. The table of the plan also leaves out `repeats` and `places`, and the test has both in layer 0.

The second part of the script traces nine public calls. A call follows one line through the layers. The diagram gives the line for `nmi.mi(x, y, window_size=5)`. A dotted arrow marks a place where the path does a thing a second time.

```mermaid
flowchart TD
    A["quantities.mi<br/>the public function"] --> B["engine.run"]
    B --> C["engine.resolve_call<br/>the record of the call, the checks of the grid and of the requests, the streams"]
    C --> D["engine._run<br/>one preparation for each value that changes the rows"]
    D --> E["engine._estimate<br/>the checks of the settings, the defaults, the row plan, the data check"]
    E --> F["modes.produce<br/>the producer of the analysis"]
    F --> G["estimate.estimates<br/>the terms of every configuration and repeat"]
    G --> H["runner.run_tasks<br/>the device and the workers"]
    H --> I["task.run_training_task<br/>one network on the rows of one term"]
    I --> J["training.Trainer.train, or an estimator without a network"]
    G --> K["ladder.fit_ladders<br/>only with rigorous"]
    G --> L["assemble.build_results<br/>the tables and the view"]
    L --> M["results.Results"]
    E -.->|"1. a second round of checks"| C
    E -.->|"2. the streams are resolved a second time"| C
    F -.->|"3. the producer asks for the plan again"| E
    F -.->|"4. mode_defaults runs a second time"| E
```

| Number | Where the path does a thing a second time | What the script measured | Step |
|---|---|---|---|
| 1 | The settings are checked in two rounds. `resolve_call` checks the grid, the requests and the options of the estimator. `_estimate` then checks the settings against the schema and fills the defaults, once for each preparation. A wrong value can therefore stop a call after its first checks have passed | the trace enters the checks of `resolve_call` first and `ParameterValidator.validate` later, inside `_estimate`. With two lags `_estimate` runs 2 times | F-20 |
| 2 | `resolve_call` resolves the streams, and `_estimate` resolves them again from the six keys | `resolve_stream` runs 2 times in a plain call and 4 times with a window | F-05 |
| 3 | The producer receives the plan and passes it to `_part` and `pair_plan`. The producers of the pairs and of `dimensionality` take the plan apart with `_streams_of` and build a plan for each pair or split | one call builds 1 row plan, 5 for three pairs and 8 for `dimensionality` | F-06 |
| 4 | `mode_defaults` of `dimensionality` runs in the engine and again in the producer | 2 runs | F-10 |
| 5 | `coding_precision` trains without the runner | `run_tasks` runs 0 times, and `run_training_task` runs 2 times | F-23, item 2 |
| 6 | The engine applies a lag by cutting the arrays of the streams before the plan exists, so the lag knows no clock | one more preparation for each lag | F-24 |

Two functions are passed down as arguments and are called from a lower layer. `data.plan` calls the function `where` of `resolve_call` to name a signal in a message. `analysis.permutation` calls `modes.produce` for each trial of a test. Both are by design, and neither is an import.

The six steps of the plan's part "What the code looks like at the end" describe the same line. The library follows them, with the six exceptions of the table. The table "Each concept has one home" of that part has fourteen rows. The two audits found a second home for nine of them: the rows of a call (F-06), a duration as a number of samples (F-24 and F-25), what a quantity is (F-08), running a list of tasks (F-23, item 2), what can be combined with what (F-07), the settings of a call (F-05), a default value (F-10), the names that a user can pass (F-10 and F-20) and the conversion between nats and bits (F-10).

## The rulings by the grammar

The owner said on 10 Dec 2026 that a choice that the grammar or the rest of the library settles is no choice for the owner. The owner's words are "whatever is consistent with the grammar and the rest of the library shouldn't be a choice for me, as i might forget". The audit therefore contrasted each open point with the written rules and with how the library does the same kind of thing elsewhere. Four more readers then tried to refute each ruling. They were agents on a smaller model. They changed no file. Every ruling stands. Most got a correction of detail, and the text below has the corrections. One point that the audit had listed as a free question is settled by the form of the library (G-20).

A ruling is no decision of the owner. It applies a rule that the owner gave, and the owner can overrule it. Each ruling names its rule and the places that it must reach, so that no second form stays. A step that names a ruling waits for nothing. The owner answered the ten questions that were left on 10 Dec 2026 as well, and the text below has the answers. The owner answered the two points on the lag on the same day (G-09 and G-30). The owner gave the rule for the offset of the windows on 11 Dec 2026 (G-32). The part "What waits for the owner" records how the audit read it. The audit amended G-31 on 11 Dec 2026, after the review of the batch `bugs`. On the same day the owner said that an audit writes no new rule. A ruling therefore stands only where it applies a written sentence, or where no written sentence covers its point and the grammar or the form of the rest of the library settles it. The audit checked every ruling in this way. The part "The check of the rulings against the written rules" has the result. A step that rests on a clause of its first table waits for the owner with that clause.

**G-01, for F-07. One word and one table.** An entry of the table is an analysis. The package keeps one table, `ANALYSES`, and the file `analysis/modes.py` becomes `analysis/analyses.py`. The words "mode" and "procedure" leave the code, the messages and the pages. The entry `precision` becomes `coding_precision`. "Measurement" stays as the word for the two public functions that estimate no quantity. One sentence of `reference/INTERNALS.md` says that each of the two runs one analysis, and `MEASUREMENTS` of `quantities.py` is read from the table. A lag is no analysis. It is an argument and a key of the grid. *Rule:* `README.md:2115` ("The analysis says what is done with the estimator"), the decision of 3 Dec 2026 that `mode` goes, `names.md:1316` (`precision` becomes `coding_precision` "as the function and as the key"), and N-07, item 3, for the name of the file. *Reaches:* `Mode`, `MODES`, `mode_settings`, `Call.mode`, every parameter `mode` of `engine.py`, `estimate.py`, `assemble.py`, `results.py` and `config.py`, the argument `procedure` of `engine.run`, `tests/test_mode_registry.py`, 23 names of tests, `reference/TESTING.md:186`, `reference/USING.md:125`, `:727-735`, `:780` and `:986-988`, `reference/PARAMETERS.md:184`, `:213` and `:257`, `reference/MESSAGES.md:277` and `reference/THEORY.md:130`.

**G-02, for F-08. The name of a quantity.** The key of a quantity is the name of its public function: `conditional_mi` and `interaction_information`. `conditional_transfer_entropy` and `conditional_transfer_entropy_reverse` become entries that are built from the entries of transfer entropy with another name, label and symbol, so the terms keep one home. The second direction of a function with `both_directions` ends in `_reverse`. A message names a quantity by the name of its function, and the symbol is its one written form. The three overwrites of `quantities.py` go. `RATE_QUANTITIES` and `DIRECTED` become fields of an entry, and so does the test of estimate.py:530. `result.settings` keeps the key `function` for every result, and the key `quantity` of `result.settings` goes, because the two hold one string. *Rule:* the decision that each quantity is a public function of its own, the decision that a setting has one name everywhere, and N-06, item 2. *Reaches:* quantities.py:322-324, :550-553 and :577-579, quantity.py:148-156 and :268-296, engine.py:312, :1028 and :1228, transforms.py:41, pairwise.py:186 and `reference/USING.md:220`.

**G-03, for F-16, item 2. The settings of a result.** Each resolved setting stands in `result.settings` under its own name, as in `result.settings['max_epochs']`. The key `base_params` goes, and so does `base_params` as the inner name of the settings of a call (F-13, item 15). The two inner keys `_scaled_streams` and `_model_labels` leave the record of a result and stay with the task. A reader checked that none of the 112 names meets another key of `result.settings`. *Rule:* N-06, item 2 ("A key that reports a setting has the name of the setting"), `names.md:434` ("the name of the field is also the key of a sweep, the column of a result and the word in a message") and decision 5 of `CLAUDE.md`. *Reaches:* results.py:110-113 and :717, and the tests that read the key.

**G-04, for F-27, item 1. The seed.** The name is `seed` in the schema, the result, the log line, the docstring and the grid. A grid refuses the key `seed` with the sentence that it has for `n_workers`. *Rule:* N-06, item 2, and `names.md`, where `seed` is a kept name.

**G-05, for F-21. The gap of the blocked split.** The separation is `(gap_size + 1) * step`. The gap that the warning asks for is a whole number of rows, `ceil(span / step) - 1`, divided by the block. A reader computed the overlap for 192 cases. The new count never gives less than the measured overlap. The present count warns in 33 cases without an overlap, and the new one in 5, each by less than one sample. *Rule:* arithmetic. *Reaches:* data/rows.py:156-177, training/split.py:113-115, the five tests, `reference/INTERNALS.md:179` and `reference/MESSAGES.md:128`.

**G-06, for F-23, item 3, and F-26, item 10. A value that is not finite.** One check runs before any work, for every path and every kind of signal. It refuses NaN and infinity and gives the argument, the channels and the count. It reads spike times and the rows of a categorical signal as well. Today a spike time of NaN runs, and `nmi.Spikes(padding_value=float('nan'))` runs. *Rule:* principle 2, and the refusal that the path with a window has (validation.py:189-190). *Reaches:* validation.py:175-190, data/check.py:157-163, `reference/MESSAGES.md:168`, `reference/USING.md:509`, and a function of the user for `interpolation_method`.

**G-07, for F-22. The lines of the defaults.** The lines are lines of the logger at the debug level. The test of the argument `verbose` goes (validation.py:291), and so does the fallback of trainer.py:519, where no public call reaches the branch. No line at the info level replaces them. *Rule:* principle 4 for the one switch. The owner decided the level on 10 Dec 2026: "debug level only. they're in the results if anyone wants to look".

**G-08, for F-23, item 6. The start method and `TMPDIR`.** Both lines of parallel.py:38-46 go, with `_configure_multiprocessing`, its flag and the imports that only they use. `multiprocessing.set_start_method("spawn", force=True)` overrides a choice of the user, and the comment beside it says that the library respects that choice. The pool opens its own context (parallel.py:93). The line of `TMPDIR` is a residue. In the oldest version of the library that the repository has (commit `51c6fa8` of 20 Oct 2025), the trainer wrote the best network to a temporary directory (training/trainer.py:138 and :194 there), and `run.py:35-37` there set `TMPDIR` for it. Today no code of the package writes a temporary file: a search for `tempfile` finds the line of `TMPDIR` only. A call with two workers gives the same estimates without the two lines, in three runs on the owner's machine. *Rule:* decision 1 of `CLAUDE.md` for the start method, and the owner's rule that the library has no dead code and no residue. The owner remembered on 10 Dec 2026 that the line belonged to the time when the networks were saved on disk.

**G-09, for F-24. The lag takes the rule of the time settings of its call.** The owner gave two statements on the lag on 10 Dec 2026. The first is "lag is either in steps or in time chunks, right? if it's only steps, then it shouldn't take fractions, if it can take time chunks, then it should do so according to the library's way of dealing with time and what inputs we have. if it's not working, it should say so and refuse it". The second is "the lag should follow exactly what the other agreed on time setting use. so that the same exact logic holds for both of them". The planning has no rule on the unit of a lag or on a lag that falls between two samples. Its steps E-05 and E-10 keep the mechanism of the earlier form, where the engine cuts the arrays by a number of rows and builds one plan for each lag. The owner agreed to the ruling on 10 Dec 2026. The ruling has three parts. The first says what kind of setting the lag is in each call. The second says how a lag that is a time is read. The third lists the points that are the audit's own reading.

*The kind of the lag.* Three kinds of call take a lag.

| The call | What the written rules say of the call | The lag | The library today |
|---|---|---|---|
| `nmi.mi` and `nmi.conditional_mi` with a window | Each signal is a recording, on its clock or in samples. `window_size` and `step_size` are times in that unit (A-15, items 2 and 3) | a time in the unit of the window, read by the rules of the second table | A conversion of its own, with another unit and another rounding |
| `nmi.mi` and `nmi.conditional_mi` without a window | A plain array of two dimensions contains the rows as given, and one row is one observation. A plain array of three dimensions contains rows that were built before the call (A-15, item 2). Such rows have no clock, and the call has no time setting that the lag could follow | a count of rows. A fraction stops the call with the reason, by the owner's first statement and the check of G-10. The warning that a lag counts windows on rows that were built before the call stays (`reference/USING.md:371`) | `int(lag)` cuts 2.6 to 2, and no message says so |
| `nmi.transfer_entropy` and `nmi.conditional_transfer_entropy` | The function works at one time step and reads it from its signals (`signals.md`, "The window of a call"). `history_window` and `future_window` count whole steps (A-05), and `stride` does the same in the code | a count of steps of the grid of the function, also for spike signals. A fraction stops the call | Seconds for spike times and for signals with a `sample_rate`, in a call where `history_window` counts steps. Without a clock, 2.5 is cut to 2 |

*A lag that is a time.* A lag pairs the window of X at the time t with the window of every other signal at the time t + lag (analysis/lag.py:1-6). The pairing raises ten questions, and a written rule on time answers each of them. `established/lag_with_the_time_logic.py` measures the answers in the library of today. It writes a lag as a shift of the clock of one signal and passes no `lag`, so the library reads the pair as two recordings whose clocks differ. The last column names the lines of that script.

| Question | The agreed rule | The lag by that rule | The library today, for the lag | Lines |
|---|---|---|---|---|
| The unit | The unit of the time stamps for a signal with `timestamps`, seconds for a signal with a `sample_rate`, samples for a signal with neither, seconds for spike times ("Units of time" of `reference/USING.md`) | the unit of the window of the call | Seconds with a `sample_rate`, and samples with `timestamps`. A signal without a clock gets a warning that the unit of its lag is ambiguous, where its window counts samples without a warning | C1, C6 and F-24, item 3 |
| Signals on different clocks | Each signal is read on its own clock, on one grid in time (W-13) | the same | Every array is cut by the same number of rows, counted at the first sample rate that the engine finds | B4 |
| The time t + lag falls between two samples | A window that starts between two samples starts with the nearest one, and with the earlier one at a tie (W-13, item 3, decided by the owner). The reader takes the earlier one within a twentieth of a period of the middle (W-13, "As executed") | the same reader. A lag of 2.5 samples reads 2, and a lag of 2.6 reads 3 | `int(lag)` cuts toward zero without a `sample_rate`, so 2.6 reads 2. `int(round(...))` goes to the even number with one, so 3.5 reads 4 | B1, B2 |
| A signal with `interpolation_method` | Each value is read at its exact time (W-15) | the same, so a lag between two samples is read between them | The arrays move by whole samples | B6 |
| A pause in the recording | A window that starts in a pause or reaches across it is dropped, and one message counts the dropped windows (W-13, item 3, and W-16) | the same | "time_vector length (3000) must match the number of data time points (2997)" | B5 |
| A categorical signal | A window holds the labels of the samples that a continuous window with the same start holds (G-31. The ruling changes item 11 of "The rule in detail") | the same, for the window at t + lag | The array of the labels is cut by rows | B8 and F-32 |
| Spike times | Seconds. A window holds the time of each spike since its start (W-11) | The spike times move by the exact lag | the same | F-24, item 6 |
| One signal with a clock beside one without | The call runs and warns that the windows of the two may cover different times, because the signal without a clock counts samples (A-15, "After the review") | The call runs with the same warning. The lag counts samples for the signal without a clock, as its window does | The same warning. Both arrays are cut by the rows of the one rate | A2, C1 |
| What the call says | One line of the log at the info level, with the samples that the call uses, when a window or a step is no whole number of samples (W-01, item 4, and W-13, item 9) | the same message, with the lag that each signal read. The owner decided on 10 Dec 2026 that the message is a Python warning, for a window, a step and a lag alike (G-30) | "lag=3.5 shifts by 3.5 samples", where the call shifts by 3 | A1, C2 |
| A value that leaves nothing to read | A window longer than the recording, a window of NaN and an empty list stop the call with a reason (principle 2) | A lag that leaves no window, a lag of NaN or infinity and an empty list stop the call with a reason | An error of Python for the first three, and `lag=[]` runs as lag 0 | A3, C3 |

A lag changes which windows meet. It changes no window, so each signal keeps the width and the step of its windows at lag 0. The script does not keep them in one case. It moves a clock, and the library then puts the call on the grid in time, where a step of 2.5 samples stays a duration (B10: 997 windows with `lag=` and 1196 with the moved clock).

*The audit's own reading.* Four points have no written rule.

1. *Which rule reads a lag between two samples.* The planning has two rules for a time that is no whole number of samples. A duration takes every sample inside it and so rounds up. This holds for a window, and for a step on signals that are cut by their sample numbers (W-01, items 2 and 3). A start between two samples reads the nearest sample (W-13, item 3). The audit gives the lag the rule of a start. A lag moves the start of a window. It can be zero or negative, and the rule of a duration returns one sample at least (`samples_in`, data/grid.py:17-32). W-01 says the same of a shift in "As executed": "A shift is an offset in time and goes to the nearest sample, as a lag does." That sentence was no decision of the owner (F-30, item 1).
2. *The level of the message.* The planning says such things in the log at the info level (W-01, item 4, and the items 9 and 10 of W-13. The two items of W-13 are details of the author). `reference/MESSAGES.md:5` says that a warning reports "a setting that was not used as given". The audit put the two levels side by side, and the owner chose the warning on 10 Dec 2026 (G-30).
3. *A call without a window.* No time setting exists there, so the row follows the owner's first statement. `reference/USING.md:228` says that such rows carry no order in time. A lag reads them in their order.
4. *A function over time.* No written rule names the lag of `transfer_entropy`. The row follows `history_window`, by the owner's second statement. `reference/USING.md:450` describes the unit of today.

The ruling does not stop a lag between two samples. Decision 1 of `CLAUDE.md` lets the library refuse only what it cannot do, and the agreed reader can read such a lag.

*Consequences.* The script measured each.

1. A lag that is a whole number of samples gives the estimate of today when the signals share one sample rate (B1, the lags 0.02, 0.03 and 0.04 s). It gives another estimate where the lag of today is wrong. This is the case for two sample rates (B4) and for time stamps, where the lag of today counts samples.
2. In a call with a window, a lag between two samples reads recorded samples up to half a period away from t + lag, and a Python warning says so (G-30). `nmi.mi(x, y, window_size=1, lag=0.5)` on arrays without a clock reads the pairs of lag 0 (B7). Today a default call shows no line for a window of 2.5 samples, because the logger stands at the warning level (A1). A signal with an interpolation is read between its samples (B6). `nmi.mi(x, y, lag=0.5)` without a window stops. The result keeps the lag of the call as the key of its row and records the lag that each signal read (G-12).
3. At a lag exactly halfway between two samples, the order of the two signals decides. A lag of 2.5 samples for (x, y) reads 2. A lag of -2.5 samples for (y, x) reads -3, because the reader takes the earlier sample of the second signal in both calls (B3). The plan says without a condition that the entry (j, i) at the lag L is the entry (i, j) at the lag -L (`README.md:302-304` and E-08 of `3_engine.md`). The sentence holds for every lag that is no such tie. The tie comes from two rules of the windows: the earlier sample at a tie (W-13, item 3) and the grid that starts on a sample of the first signal (item 10 of "The rule in detail", a detail of the author).
4. The library of today reads a shift of half a sample or less as no shift in both directions, because it cuts such signals by their sample numbers (data/plan.py:404). The reader gives the earlier sample, so a lag of -0.5 samples reads -1 (B7). F-25, item 12, has the point for the windows.
5. With jitter in the time stamps, a lag within a few hundredths of a period of the middle reads one neighbour or the other for the whole recording (B9). Two recordings whose clocks differ by as much are read in the same way today.

The owner saw an earlier form of this ruling on 10 Dec 2026 and asked whether it follows the agreed time settings exactly. It did not in three places. It named a lag that is read at another sample in a Python warning, where the planning has a line of the log. It stopped a call with one signal with a clock beside one without, where the planning warns and runs. It stopped a call whose `sample_rate` disagrees with its time stamps, where no time setting checks this (F-25, item 8). It also had no row on a pause and none on a categorical signal. Two readers on a smaller model then tried to refute a second form, one against the written rules and one by running the library. This text contains their points: the mechanism of E-10, the two rules for a time between two samples, the level of the line, the limits of consequence 1, the tie of consequence 3 and the fault of F-32.

*Reaches:* `_lag_in_samples` and `_shift_streams` (analysis/lag.py:33-116), `_lagged_streams` (engine.py:472-490), the two counts of rows at analysis/estimate.py:686 and :691, the warning of `check_clocks` (data/plan.py:247-249), the sentences of `reference/USING.md:371`, `:450` and `:465` on the unit of a lag, and the sentence of E-10 on the shift of the arrays. data/shifters.py:216 converts the shift of the rows of a second signal with `int(round(...))`. W-01 says in "As executed" that this shift goes to the nearest sample as a lag does (F-30, item 1). The audit measured no number for that line.

**G-10, for F-24 and F-25, item 3. A count is a whole number.** One check reads every count of the library: `history_window`, `future_window`, `stride`, `n_repeats`, the lag of a call without a window and of a function over time (G-09) and the others below. It takes an `int`, a numpy integer and a float with a whole value, such as 2.0. It refuses a fraction, a bool, NaN and infinity, with one text. A window and a step are no counts. They are durations on the clock of the signal, and the planning settles them (the note after G-12). *Rule:* the owner's statement of 10 Dec 2026, and decision 1 for 2.0, because the library can use it. *Reaches:* data/offsets.py:229 and :248, engine.py:892, analysis/dimensionality.py:230 and :797-814, the type check of `n_test_blocks`, `temporal_lag`, `exclusion_window` and `n_neighbors`, the offsets of `custom_quantity`, transforms.py:139 and :239 and `Rigorous(n_chunks=...)`.

**G-11, for F-25, items 1 and 2. The window and the step stay as the planning settled them.** The owner confirmed on 10 Dec 2026 that the planning settles these points. A window holds every sample whose stamp lies inside it, on every signal, so a window of 2.5 samples has 3 samples (W-01 and C-01 of Part 1). `step_fraction` is the step as a fraction of the window (W-12, item 2). A window that starts exactly between two samples starts with the earlier one (W-13, item 3). When a window or a step is no whole number of samples, the call says so once. The planning had a line of the log at the info level for it (W-01, item 4). The owner decided on 10 Dec 2026 that the message is a Python warning (G-30). The audit withdraws two suggestions that would have changed these rules: a refusal of a fraction on a signal without a clock, and one form of the step on both routes. The planning treats a written step that does not fit in one way for signals on one clock that start together (the step becomes a whole number of samples, W-01, item 3) and in another way on a grid in time (the step stays, W-13, item 9). The audit measured one consequence. A step of 0.0125 s at 100 Hz gives 296 windows when the two signals start together and 472 windows when one of them starts 0.0073 s later.

**G-12, for F-25, item 1. The geometry of the rows.** The result records the window, the step and the reach as the plan used them. It records the lag that each signal read in the same way, beside the lag of the call (G-09). Today `row_span` is 2.5 for rows of 3 samples. `RowPlan.geometry()` writes them once (data/plan.py:344-355), and the docstring of `data/rows.py` defines the span as the plan writes it. *Rule:* principle 1.

**G-13, for F-31. The name of the smoothing function.** The setting is `nmi.Evaluation(custom_curve_smoothing=f)`, and the argument of the trainer takes the same name. `names.md` gets one sentence: an object of the user that replaces a part starts with `custom_`, and a choice among named ways that also takes a function ends in `_method`. *Rule:* the role `custom_` of `names_grammar.py`, and the neighbours `curve_smoothing_sigma` and `curve_median_window`.

**G-14, for F-28, item 7. What the caller wrote.** The warning about a setting that the call does not read asks whether the caller wrote the setting. A field of a group, of a step or of a record that is not `None` was written. The comparison with the default goes, also for the settings of the split beside custom indices (validation.py:709). `reference/MESSAGES.md:275` follows. A grid over such a setting stops, as today. *Rule:* principle 3. An earlier form of this ruling let such a grid warn and run. The pages and three tests state the refusal with its reason (`reference/USING.md:692-699`). The owner said on 13 Dec 2026 "we had a rule for this, right?". The library has that rule, so the sentence of the ruling is withdrawn.

**G-15, for F-30, item 10. The permutation test on the pairs of one recording.** `transfer_entropy` and `conditional_transfer_entropy` stop as `mi` does, with a text that names the source and the target. `permutation.shift_x` moves the one array as a whole (analysis/permutation.py:174-200), so both channels of a pair move together and the null equals the observed value. In the script the pair gets a p-value of 0.30, and the same two channels as two signals get 0.05. *Rule:* principle 2, and the refusal that `mi` has.

**G-16, for F-26, item 8. A value that is written twice.** Each written value runs as a configuration of its own, with its own `config_id` and its own entry of `details`, for a key of a grid, a pair, a lag, a window and `history_window`. The call warns and names the value. Today a key of a grid and a pair merge into a repeat, and a lag, a window and `history_window` give two rows with one `config_id`. *Rule:* the decision that a list of pairs is estimated as it is written, the decision that repeats are the setting `n_repeats`, and decision 1 for the warning. *Reaches:* analysis/grid.py:56-60, analysis/assemble.py and analysis/permutation.py:112-124 and :270-275.

**G-17, for F-26, item 9. A setting that is written in two places.** One check and one text ("Write it once") cover every setting of a group, every option of `nmi.Estimator` and every setting of a record that also stands in the grid. Today three texts exist, and eight such calls run and drop the value of the group. *Rule:* the form that the window and the lag have (engine.py:386-390).

**G-18, for F-30, item 5. The levels of `set_verbosity`.** The function takes the five words in lower case. It refuses capitals, integers and bools and lists the words. This replaces what the owner confirmed with the phase report of 8 Dec 2026 (`HANDOVER.md:390`), where capitals and the integers 0 to 4 stayed. *Rule:* the decision that `set_verbosity` takes its levels in lower case, rule 1 of the values in `names.md:1401`, and decision 3 of `CLAUDE.md`. Every other word of the library is refused in capitals.

**G-19, for F-16, item 1. `extract_embeddings`.** The call is `nmi.extract_embeddings(model_path, x, y, model=nmi.Model(...), device=None)`. The attributes `x_data` and `y_data` of what `create_dataset` returns follow in the same step. *Rule:* every function takes its signals as `x` and `y`, and a group of settings is always an object.

**G-20, for F-16, item 7. The file of the encoders.** `neural_mi/models/embeddings.py` becomes `neural_mi/models/encoders.py`. The library names a file after what it holds: `critics.py` has the critics and `CRITICS`, and `decoders.py` has the decoders and `DECODERS`. The sentence of N-07 that keeps the name is the author's, and the ninth answer of the owner renamed the classes only. *Rule:* the form of the neighbours, and the owner's statement of 10 Dec 2026 on one word.

**G-21, for F-16, items 3, 5 and 8 to 10. Smaller names.** `neural_mi.estimators` gets an `__all__`, and the same step decides it for `neural_mi.data.processors`. The keys of the names of a pair are `channel_names_x` and `channel_names_y`, for the rows and the columns of the matrix, and `channel_names_source` and `channel_names_target` for a function with a direction. In the generators `T` becomes `n_samples`, `d` becomes `latent_dim` and `n_neurons` becomes `n_channels`, and `use_torch` goes. The two transfer entropies list their arguments as `call_forms.py` does: `history_window, future_window, both_directions, stride`. The signals and the arguments of the window get annotations from one alias. *Rule:* N-06, items 2 and 5, the rule that a count starts with `n_`, the decision that a generator returns numpy arrays, and `call_forms.py:172-177`.

**G-22, for F-25, item 5. Three words for three things.** A sample belongs to a signal. A step is the time step of a function over time. A row is what the estimator receives. "Timepoint" goes, and `(n_timepoints, n_channels)` and `(T, n_channels)` become `(n_samples, n_channels)`. `stride` counts steps. One place defines the three words and says that `step_size` is the distance between the starts of two windows. *Rule:* `signals.md:102-107`, and the owner's statement on one word.

**G-23, for F-20, item 10. A grid over the estimator.** The grid takes the names, as in `sweep_grid={'estimator': ['infonce', 'ksg']}`, because a grid varies one setting by its name. An object of a group as a value of a grid stops with one sentence that shows the form. *Rule:* `names.md:439` ("A sweep calls it `estimator`").

**G-24, for F-30, items 2, 3, 6 and 8.** `create_dataset` builds the rows of a call with the same signals and the same window and with the default of every group, as a function does when a group is left out. In the example of F-26, item 7, it then builds 39 windows. The page says that a call with other settings of the rows can differ. `signals.md:66` says that the function "takes the signals and the window as the estimate takes them", and W-02 set as its goal that it returns the rows that the estimate trains on. The check of the first interval moves into `grid.sample_clock`, and `nmi.Categorical` gets `warn_period_deviation_above`. The layers of `tests/test_layers.py` stand, because `results.py` imports `training.epochs` and the figures. Commit `c77ed21` gets its entry of the changelog.

**G-25, for F-23, item 9. The longest window of the transformer.** The encoder builds its table of positions for the window that it receives. The refusal above 5000 samples goes. *Rule:* principle 2.

**G-26, for F-25, items 8 to 10. A fraction that becomes a count.** The count is the next whole number that honours the fraction, and the call says the count once. Today `split_gap_fraction` rounds to the even number, the permutation test rounds inward, and `step_fraction` rounds up with a line of the log. `step_fraction` writes the step, so its message is the warning of G-30. The count of the other two is a line of the log. *Rule:* the rounding of W-01, and principle 4 for the level.

**G-27. The random generators of the process.** A call restores the generators of Python, NumPy and torch at its end, as it restores the two flags of cuDNN today (engine.py:1049 and :1076). A call without a seed draws its seed from the generator of NumPy on purpose (engine.py:936-941), so that draw stays. Today `np.random.seed(123)` followed by `np.random.rand()` gives 0.6965, and the same two lines with `nmi.mi(x, y, seed=5)` between them give 0.1215. *Rule:* decision 1 of `CLAUDE.md`, and the form that the engine has in two places. `_equalized` already saves and restores the three generators. Its docstring says that it "leaves the random state as it found it" (engine.py:239-250). `reference/PARAMETERS.md:38` follows.

**G-28, for F-30, item 7. The source distribution.** The archive leaves out `tests/`. The tool that builds it adds the files `tests/test*.py` by itself. Two of them read `reference/`, and the archive has no `reference/` (read). *Rule:* the condition of P-04 ("the listing contains no file that should not ship"). The tests run from the repository, as `CONTRIBUTING.md` says.

**G-29, for F-30, item 9. The figure of one configuration with several repeats.** It stays as it is and draws the curves of all repeats. The owner decided this on 10 Dec 2026.

**G-31, for F-32 and F-37. A categorical window holds the labels of the samples that a continuous window holds.** The first slot of a categorical window holds the label of the sample that a continuous window with the same start starts with. That sample is the one nearest to the start on the clock of its stretch. When the start lies within a twentieth of a period of the middle between two samples, it is the earlier one (W-13, item 3, `grid.nearest_samples`). The next slots hold the labels of the samples that follow it in the stretch. Where a stretch ends inside the window, the next slot whose start reads a sample is filled in the same way. One function says which sample a start reads, for both kinds of signal. Item 11 of "The rule in detail" reads a label by the period that its stamp falls in. It is a detail of the author, and the owner was not asked about it. The rest of item 11 stays: no interpolation, an empty slot where no label is, and the meaning of `min_coverage_fraction`. The audit amended this ruling on 11 Dec 2026, after the review of the batch `bugs`. Its first form gave a label to the slot whose start is nearest to its stamp, and to the later slot at a tie. F-32 implemented that form. It differs from the rule of a continuous window where a label lies 0.45 to 0.5 periods after the start of a slot. There a continuous window takes the sample before the start, but the first form took the label after it. F-37 has what the audit measured. The review of the second round of `bugs` found that this ruling is right for one kind of labels only, labels on a clock that is at least as fast as the window. For labels that are slower than the window, every window takes the nearest label. One label is then held by several windows. `min_coverage_fraction` drops none of them. For labels whose time stamps lie on no clock, a window takes labels that were recorded outside it and leaves out labels that were recorded inside it. The sentence of item 11 read both kinds as they were recorded. The ruling replaced that sentence for every kind of labels. The owner was not asked. Neither form of the ruling was tested on these two kinds. F-39 and F-40 have them, with one question for the owner each. F-39 gives the ruling its limit. A window that is shorter than a period of its labels holds the label that its start reads only when the label lies at most 0.55 windows before the start or less than 0.45 windows after it, on the clock of its stretch. A label that is slower than the window therefore belongs to the window whose start is nearest to it. The owner chose this reading on 12 Dec 2026. Whether a window is shorter than a period is judged as `samples_in` judges a whole number of periods (W-13, "As executed"). *Rule:* W-13, item 3, and principle 1. *Reaches:* `slotted_samples` of data/grid.py and `_window_labels` of data/processors/categorical.py.

**G-30, for F-24 and for F-25, items 1, 2 and 4. A time setting that a call reads as another value.** The call says so in a Python warning, for a window, a step in both of its forms and a lag alike. The owner decided this on 10 Dec 2026, with the words "whenever we ignore something, we should tell i think. in the way consistent with the library of course". The line of `_say_samples` (data/plan.py:668) becomes that warning. It names the setting, the value that the caller wrote and the samples that the call uses. A window that is no whole number of bins of a spike signal gets the same warning (F-25, item 4). The library shows each kind of warning once for a call, so this one appears once as well. Its entry moves from the informational messages of `reference/MESSAGES.md` to the warnings. The decision changes item 4 of W-01 and item 9 of W-13, where the planning had a line of the log. One consequence follows for a signal with a clock. A window of 0.5 s on a signal of 25 Hz is 12.5 samples and takes 13, so it warns as well. The owner confirmed this on 10 Dec 2026, so that the window, the step and the lag have one level. *Rule:* the owner's decision, principle 4 and the first paragraph of `reference/MESSAGES.md`. For every other message the level follows principle 4, as before. The rule of F-26 is one case: the count of lost rows is a line of the log, and a warning where the loss changes how the result is read.

**G-32, for F-35. The offset of the windows is a time that every signal follows exactly.** The period of a signal is the time between two of its samples. The offset that a call draws at an epoch is a whole number of periods of every signal that the call reads by its samples. These are a continuous signal without an interpolation, a categorical signal and a plain array that a window cuts. The window of each such signal then starts a whole number of its own samples later, so every moved row keeps the pairing of its unmoved form. Spike times and a signal that is read with an interpolation follow any time, so they set no limit. A call without a signal that is read by its samples draws any time inside one step, as today. Signals at one sample rate that are cut by sample number move by whole samples, as today. Where no time other than 0 inside one step is a whole number of periods of every signal, the rows do not move. A call in which a signal has one sample for each step is such a case. A signal has no value between its samples, so no other offset can keep its rows paired, and a shift by a whole step only renumbers the rows. The user gets other offsets by asking for an interpolation of that signal. The offsets do not depend on the order of the signals. Two plain arrays count samples at one period, so they move by whole samples. The rule cannot repair a pairing that the call does not know. A plain array beside a signal with a clock is read at one sample for each unit of time, and the warning of `check_clocks` says that the alignment of its rows can be meaningless (data/plan.py:229-249). A whole number is judged as `samples_in` judges it (W-13, "As executed"). The owner gave the rule on 11 Dec 2026 in two messages. The first says "the shift should've been on both sides. of course if you shift one against the other you're destroying information". The second says "we still see 1000 perfectly paired windows (maybe 999) with slightly different starting point, so the content of the window is slightly changed, but the clock on both is still identical. Is this the case or not? if not, then it's a problem". `reference/USING.md:479` says that X, Y and W move together. `established/moved_rows_of_every_path.py` builds the moved rows of 37 cases. With the offsets of this ruling 36 of them keep every row paired. The one that does not is a categorical signal beside a continuous one on time stamps with jitter. A categorical window places a label by another rule than a continuous window (F-32), and G-31 gives both one rule, so F-32 comes before F-35. The periods of every signal are needed. Whole periods of the slowest signal alone leave 100 Hz beside 30 Hz up to 3.3 ms apart. They leave 100 Hz, 50 Hz and 20 Hz up to 10 ms apart. A slow signal could also follow an offset through values between its samples. Decision 2 of `CLAUDE.md` rules that out, because the library creates no samples by default. The ruling changes item 12 of "The rule in detail" and the items 5 and 6 of W-13. There each signal moves by whole samples of its own under any offset inside one step. The rows of a grid in time always move there. Both are details of the author, and the owner was not asked about them. The owner gave the rule in a third message of the same day: "whenever there's a shift in the training [...] then it should shfit things properly wherever they're coming from or how they're specefied". *Rule:* the owner's words of 11 Dec 2026, `reference/USING.md:479`, W-13, item 3, and decision 2 of `CLAUDE.md`. *Reaches:* data/shifters.py:107-110, :211-227 and :270-280, data/plan.py:475-487 and :512-552, training/split.py:249 and analysis/estimate.py:802-830.

## The check of the rulings against the written rules

The owner said on 11 Dec 2026 that an audit applies the written rules and writes no new one. The audit therefore checked each ruling of the part above against the plan on the same day. Two readers on a smaller model took the rulings G-01 to G-17 and G-18 to G-32. For each clause of a ruling they searched `README.md`, `names.md`, `signals.md`, the five files of the steps, `HANDOVER.md` and `CLAUDE.md` for a sentence on the same subject. They changed no file and used about 400 thousand tokens together. The audit then read each written sentence of the first table at its place. It did not read the places of the second table.

**The clauses that say something else than a written sentence.** Eleven clauses of ten rulings do so. The owner decided none of these changes in full. One clause has reached the code, G-31 with F-32 and F-37. Each clause waits for the owner. Until the owner answers for a clause, the written sentence stands and the step leaves the clause out.

| Ruling | The written sentence | What the ruling says | What the owner said on the point | The step |
|---|---|---|---|---|
| G-31 | Item 11 of "The rule in detail" (`README.md:1125`): "Its window is built from the recorded labels that fall inside it, and a slot without a label stays empty." | A window holds the labels of the samples that a continuous window with the same start holds | Nothing before 11 Dec 2026. The owner then said that the rule of the plan comes back where it is consistent | F-32 and F-37, done. F-39 and F-40 repair what followed |
| G-18 | X-09, "As executed": "`set_verbosity` keeps reading levels in capitals and the integers 0 to 4 beside the lower-case levels" (`HANDOVER.md:352`). `names.md:1421` has "with the capitals still accepted" | Capitals, integers and bools are refused | The owner confirmed the paragraph of X-09 on 8 Dec 2026 (`HANDOVER.md:390`). The decisions have "`set_verbosity` takes its levels in lower case" (`README.md:2932`). The two sentences meet here | F-30, item 5 |
| G-19 | W-02, "As executed" (`4_data_training.md:207`): "The fields that hold the rows keep the names `x_data` and `y_data`" | The two attributes of what `create_dataset` returns are renamed with the arguments of `extract_embeddings` | Nothing | F-16, item 1 |
| G-20 | N-07, item 5 (`5_api_pages_release.md:1313`): "The file `models/embeddings.py` keeps its name." The step has the heading "Decided" | The file becomes `models/encoders.py` | The ninth answer renamed the classes. F-16, item 7, called the file a question for the owner | F-16, item 7 |
| G-21 | A-09, "As executed" (`5_api_pages_release.md:496`): "The size argument keeps its three names (`n_samples`, `n_windows`, `T`)" and "The tests that need tensors pass `use_torch=True`" | `T` becomes `n_samples`, and `use_torch` goes | Nothing | F-16, item 8 |
| G-24 | W-05, "As executed" (`4_data_training.md:235`): the check of the first interval "stays with the continuous processor, because the record of the names gives a categorical stream no such setting and a new setting would need a new name" | `nmi.Categorical` gets the setting `warn_period_deviation_above` | Nothing | F-30, item 3 |
| G-24 | The table of the layers has `results` in layer 1 (`README.md:2174`) | The layers of `tests/test_layers.py` stand, with `visualize/` in layer 1 and `results` in layer 2 | Nothing | F-30, item 6 |
| G-01 | E-14, item 2 (`3_engine.md:712`): "Keep `Mode` and `MODES` in `analysis/modes.py`." | `Mode` and `MODES` leave the code, and the file becomes `analysis/analyses.py` | The owner decided on 10 Dec 2026 that one thing has one word (F-07). No words of the owner name the file | F-07 |
| G-02 | E-03, "As executed" (`3_engine.md:131`): "`label` is the name of the quantity in messages", and `transfer_entropy` and `conditional_transfer_entropy` "compute the kind `transfer_entropy`" | A message names a quantity by the name of its function, and the conditional transfer entropy gets entries of its own | Nothing on these two clauses | F-08 |
| G-13 | The decision of 10 Dec 2026 as this file records it: "`custom_smoothing_fn` stays and becomes a setting of `nmi.Evaluation`" | The setting gets the name `custom_curve_smoothing` | The decision names the setting by its present name | F-31 |
| G-32 | Item 12 of "The rule in detail" (`README.md:1128`) and the items 5 and 6 of W-13. There each signal moves by whole samples of its own under any offset, and the rows of a grid in time always move | The offset is a whole number of periods of every signal. The rows do not move where no such offset lies inside one step | The owner gave the rule of the shift on 11 Dec 2026 and read the form of the ruling. No words of the owner name the case without a move | F-35 |

**The clauses that no written sentence covers.** The rulings settle them by the grammar of the names, by the form of the rest of the library, by arithmetic or by a general rule that does not name the point. The owner said on 10 Dec 2026 that a point that the grammar or the rest of the library settles is no choice for the owner. The table lists each such clause, so that the owner sees what the audit added. Two clauses have a note, because they change what a call does.

| Ruling | The clause | What it follows |
|---|---|---|
| G-01 | The word "measurement" stays for the two functions that estimate no quantity. The entry `precision` of the table becomes `coding_precision` | The name of the function (`names.md:1315`) |
| G-02 | The key `quantity` of `result.settings` goes | Decision 4 of `CLAUDE.md` |
| G-03 | `base_params` and two inner keys leave `result.settings` | N-06, item 2 |
| G-04 | A grid refuses the key `seed` | The sentence that a grid has for `n_workers` |
| G-05 | The count of rows in the warning of the blocked split | Arithmetic. F-21 says that the owner can overrule it |
| G-06 | One check refuses NaN and infinity on every path and for every kind of signal | The refusal of the path with a window. Principle 2 limits a refusal and asks for none |
| G-10 | Every count other than the lag takes a whole number, also as 2.0 or as a numpy integer, and refuses a bool | The owner's statement on the lag, and A-05 for `history_window` and `future_window` |
| G-12 | The result records the window, the step, the reach and the lag that each signal read | Principle 1 |
| G-14 | The warning about a fixed setting that the call does not read asks whether the caller wrote the setting | Principle 3. The clause of this ruling on a grid is withdrawn (the third table below) |
| G-15 | `transfer_entropy` on the pairs of one recording stops with a permutation test | The refusal that `mi` has |
| G-16 | A value that is written twice in a grid, a lag or a window runs as a configuration of its own | The sentence of E-08 on a list of pairs |
| G-17 | One check stops a setting that stands in a group and in the grid. Eight calls that run today then stop | The form of the code for the window and the lag. *Note:* principle 2 lets the library refuse only what it cannot do. Such a call can run |
| G-21 | `__all__` for two modules, the annotations, the keys of the names of a pair, and `d` and `n_neurons` of the generators | N-06 and the rule that a count starts with `n_` |
| G-22 | The words "sample" and "row", and the end of "timepoint" | `signals.md:102-107` defines the step only |
| G-23 | A grid over the estimator takes names, and an object stops | `names.md:439` gives the key only |
| G-24 | `create_dataset` uses the default of every group | `signals.md:66` |
| G-26 | A fraction that becomes a count rounds up, for `split_gap_fraction` and for the permutation test | The rounding of W-01 for a duration. *Note:* the clause changes which rows a split leaves out and which shifts a permutation test draws, so it changes numbers |
| G-27 | A call restores the random generators of Python, NumPy and torch | The form of the engine for the flags of cuDNN |
| G-28 | The source distribution leaves out `tests/` | The condition of P-04 |
| G-30, last sentence | A loss of rows is a warning where it changes how the result is read | Principle 4. The plan has one such test, fewer than half of the windows (`README.md:69`) |

The readers also listed about sixteen citations under *Rule:* that do not say what the ruling uses them for. Most name a general rule for a point that the rule does not name, or name lines of code. One quote of a reader, on the entries of E-02, was not found at its place. No table uses it.

The readers did not check the references to lines of code, the measured numbers, the words of the owner that this file quotes, or the fields of the steps. Many steps name a ruling in their field **Rule**. The audit rewrites that field of a step when the owner has answered for its ruling.

**Three places that the separate audit of 13 Dec 2026 named.** The list of that audit says of three places of this file that they would work against the library. The audit ran each of the three (`established/separate_audit_reproductions.py`). All three are right. The readers of 11 Dec 2026 had searched the files of the plan. The sentence of the first row stands on a reference page and in three tests, so they did not meet it.

| The place of this file | The sentence or the fact that stands against it | What changes in this file |
|---|---|---|
| G-14, last sentence: a grid over a setting that the call does not read warns and runs | `reference/USING.md:692-699`: "The grid refuses four kinds of key, because each would run the same call under different labels". The fourth kind is "a setting that nothing in the call reads". The page goes on: "A fixed setting that nothing reads is ignored with a warning instead." The docstring of `validation._check_grid` says the same. Three tests check the refusal (`tests/test_one_reaction.py:72`, `tests/test_safety.py:186` and `tests/test_network_settings.py:253`) | The owner said on 13 Dec 2026 that the library has a rule for this. The sentence of the ruling is withdrawn, and the refusal stands. F-28, item 7, changes the warning about a fixed setting only |
| G-17 and F-26, item 9: one check stops a setting that stands in a record and in the grid | A function over time needs `bin_size` in the record of a spike signal today. A grid over `bin_size` stops without it, with "The signal `source` is a nmi.Spikes() signal without bin_size". With the check of G-17 the grid would stop with it as well, so no grid over `bin_size` would run for a function over time | F-42 lets the grid give the time step. F-26, item 9, runs after F-42. G-17 waits for the owner already, with its note in the table above |
| F-26, item 6: a call that draws no offset builds the plan without the spare step | A-10 (`5_api_pages_release.md:514`): "The estimator reads the same rows as the trained estimators". `nmi.mi(x, y, window_size=10, step_size=10)` on 400 samples reads 39 windows with `'ksg'` and with the default estimator. Each reads 40 windows under `use_random_window_offset=False` | That change of item 6 is withdrawn. The item now corrects the warning only |

## What waits for the owner

Two points wait, the points 7 and 22 below. The owner answered the points 4 to 6 on 12 Dec 2026 and the points 8, 9, 10, 12 and 13 on 13 Dec 2026. Point 7 is the list of the clauses of the rulings that change a written sentence. The points 9 to 14 come from the list of the separate audit of 13 Dec 2026. The points 11 and 14 are settled by a rule and by the order of this file, and the owner can overrule them. The points 16 to 21 come from the review of the third round of `bugs`. A written sentence settles each of them. The owner can overrule each. Point 22 comes from the same review and waits for the owner. The owner answered the two points on the lag on 10 Dec 2026 (G-09 and G-30) and gave the rule for the offset of the windows on 11 Dec 2026 (the table of the decisions). The first three points below are records, so that a reader sees what the owner said and what the audit drew from it.

1. *The form of G-32.* The owner's rule is that a shift moves the signals properly, wherever they come from and however they are specified. G-32 is this rule as the offsets that a call draws: a whole number of periods of every signal. One consequence is the audit's. Where no such offset other than 0 lies inside one step, the call trains without the shift and says so in its log. `nmi.mi(X, Y, window_size=0.05)` with X at 100 Hz and Y at 20 Hz is such a call. The consequence follows from the rule, because every other offset moves one signal against the other, and from decision 1 of `CLAUDE.md`, because the call can run. The owner read it in the replies of 11 Dec 2026 and can overrule it.
2. *The default.* The owner said on 11 Dec 2026 that the shift "is on by default" and is "an augmentation effectively whenever we have windows". The default therefore stays on. One kind of data loses information under a proper shift as well: windows in which the place of a sample carries the information, as in trials (F-35, item 8). The owner pointed out on 11 Dec 2026 that trials have gaps between them unless they are concatenated. A window that is a whole trial then never moves, and the default costs nothing (1.81 bits with and without the offset). The loss is left for trials without gaps (0.59 of 2 bits and 0.68 of 3.32 bits, against 1.84 and 3.08 with the offset off), for windows that are shorter than their trial (0.26 against 0.76 bits) and for calls with spike signals only. The library cannot tell these from a recording without events. The call therefore says in its log that the windows move, the warning about an unresolved curve names the setting, and the pages name the case (the items 4 to 6 of the change of F-35). These three follow principle 4 and the owner's words of 10 Dec 2026, "whenever we ignore something, we should tell".
3. *The length of a function.* The plan has no rule on how long a function may be, and ten functions have more than 100 lines of code (`established/package_shape.py`). The owner decided on 11 Dec 2026 that no function has to be cut, that no limit holds and that a function may be divided where that is easy. F-36 is the step. It is optional and comes last.
4. *Which window holds a label that is slower than the window (F-39).* Since F-32 every window near such a label holds it. The change came with ruling G-31 of the audit. The owner said on 11 Dec 2026 that the rule of the plan comes back where it is consistent. The written rules settle that a label is held once and that the call drops a window without a label and says so. They do not settle which window holds the label. Item 11 gives it to the window that it falls in. The reading of a continuous window gives it to the window whose start is nearest. The first gives 0.00 bits for two of three meanings of a label when the labels lie just before the starts of the windows. Labels lie there when they begin after X on a clock whose period is a whole number of windows. The second gives 0.79 bits where the first gives 0.97, for one meaning and for labels that lie late in their windows. The audit suggested the window whose start is nearest. The owner chose it on 12 Dec 2026.
5. *Labels whose time stamps lie on no clock (F-40).* The reader of today reads every categorical signal as samples on a clock. With labels at random times, 93 of 658 labels are held by no window and 27 by two. The library before the batch read such labels as they were recorded, under two of its three encodings. The sentence of the plan that did so cannot read labels on a clock, so the library has to know which kind a signal is. F-40 puts three ways side by side: a setting of the user, a test of the time stamps, and a clock only. The audit suggested the setting. The owner chose it on 12 Dec 2026.
6. *The wording of the five rules of `CLAUDE.md`.* The owner asked on 11 Dec 2026 for something that keeps an audit from a new rule. The audit wrote the part "An audit or a review applies the written rules" of that file. The owner confirmed its wording on 12 Dec 2026.
7. *The clauses of the rulings that change a written sentence.* The first table of "The check of the rulings against the written rules" has eleven of them. Ten have not reached the code. Until the owner answers for a clause, the written sentence stands and the step leaves the clause out. The second table has two clauses with a note, in G-17 and in G-26. They change what a call does and follow no written sentence.
8. *What a slot holds when two labels fall into it (F-40).* Under `reading_method='timestamps'` and `encoding_method='full_trajectory'` two labels can fall into one slot. The code before the batch kept the later one. No written sentence covers the point. It changes which samples a call reads. The owner asked on 12 Dec 2026 which ways the library has. F-40 gives five with their numbers. Where one label stays, 158 of 664 labels are left out. The audit suggested that the slot counts the labels of each category. The owner chose this way on 13 Dec 2026.
9. *The last sentence of ruling G-14.* The library refuses a grid over a setting that nothing in the call reads. It warns about such a setting when it is fixed. `reference/USING.md:692-699` gives the reason of the refusal. Such a grid "would run the same call under different labels". A sentence of G-14 would have let such a grid warn and run. The owner said on 13 Dec 2026 "we had a rule for this, right?". The library has the rule, so the sentence is withdrawn and nothing changes in the library.
10. *A plain estimate of KSG below zero (F-45).* `nmi.mi(x, y, estimator=nmi.Estimator('ksg'))` returns -0.0495 bits on two independent signals. The same estimator reports 0 with `estimate_raw` and a warning in a rigorous call, in `conditional_mi` and in `transfer_entropy`, as two sentences of the pages say. The owner decided on 13 Dec 2026 that the plain estimate does the same.
11. *The figure and the summary of a list that has the value 0 (F-48, item 3).* The audit first asked the owner which view such a result has. The owner answered on 13 Dec 2026 that the point was not clear. The pages say which figure a configuration gets. The library follows them for one call at 0 and for one call at 2. Each configuration of a list is therefore drawn as what it estimated, in any order of the list. The result as a whole is summarised as the quantity that the call named, as a list without 0 is today. That last sentence follows the rest of the library and no written sentence.
12. *A list of lags or of windows with `n_workers` (F-49).* The owner decided on 13 Dec 2026 that the values of a list get the workers. Two forms do so. The step takes the one in which the trainings of all values go to the runner in one list, as the trainings of the pairs do today. The other form gives the workers to the values and runs what is inside a value in sequence. It would make a ladder and a permutation test inside a list slower than today. The owner has not answered on the form.
13. *The tag `v1.0.0` (F-50).* The owner said on 13 Dec 2026 that the final polishing and packaging happen later. The point runs with P-05.
14. *When the steps of the separate audit run.* Six of them repair wrong output of a call of today: F-41 to F-46. The table of the order has them as a fourth round of the batch `bugs`, after the third round and before `streams`. The owner decided for the second and the third round that they run now. The audit takes the same order for this round. The owner has not said so.
15. *The two checks of `established/rules_as_checks.py`.* The owner said on 13 Dec 2026 that the work may miss faults and may hurt what works. The owner knew no check for either. The audit wrote two checks on the same day (the part "The rules as checks, and a record of what each call returns"). Rule 5 of the audit rules of `CLAUDE.md` asks for the comparison of each step, so the record is its tool and no question is open on it. The audit widens the two checks before the fourth round of `bugs` starts. The owner has been told and has not answered.
16. *The count of the warning of F-40 (F-51).* The implementing session asked on 13 Dec 2026 whether the count stays as F-40 writes it or whether the audit writes another one. Item 5 of the field **Done when** of F-40 says of the 14 calls in which X and the labels share their time stamps: "None of its calls names `reading_method`." 8 of them name it. The setting makes their rows worse. A step is done when its field **Done when** holds, so the count changes and the owner is not asked. F-51 keeps the two bounds of the count and adds one condition. A label is not counted when every other signal on a clock holds, at the same place of the row, a sample with the time stamp of the label. The condition follows the sentence of `reference/USING.md` on a categorical window. It changes no row and no number.
17. *The count stays in slots (F-51, item 5).* The implementing session named a second kind of labels that the count reaches, one label every 2 s with a jitter of 10 % of a period. Two sentences of F-40 differ for labels that are slower than the window. Its field **Rule** names a quarter of a period. Item 5 of its **Why** counts in slots. Item 4 of its **Change** names that item. The code follows the **Change**. The audit measured both. With a quarter of a period the call would warn for 4 of 1499 such labels, where it warns for 254 today. `nmi.mi` gives 0.67 bits there and 0.99 bits at a jitter of 0.1 %. The count stays as the **Change** has it.
18. *A label that is slower than the window on a regular clock (F-52, item 1 of the change).* `reference/USING.md` states the rule of F-39. A call that cuts its rows by sample number does not apply it. Rule 6 of the audit rules of `CLAUDE.md` takes the path that does not follow a rule for the fault, so the owner is not asked. The step changes which samples such a call reads. `nmi.mi` gives 0.01 bits there today, where the same time stamps with a jitter of 0.01 ms give 1.00.
19. *A label 0.45 windows after a start (F-52, item 2 of the change).* Two windows hold it. Item 1 of the change of F-39 gives each label one window when the step is as long as the window. Item 1 of the change of W-13 gives a comparison of times "a small tolerance, so that the rounding of a time stamp does not decide".
20. *Two labels with one time stamp (F-53).* The call stops on them under `reading_method='timestamps'`, although the reader of F-40 holds both. Principle 2 lets the library refuse a call "only when it cannot give it a meaningful answer". With two labels on every time stamp the period of item 1 of "The rule in detail" is 0. The owner agreed on 8 Dec 2026 that no option chooses another period, so such a call stops with a message that gives the reason.
21. *Item 3 of the field **Done when** of F-39.* The item asked that no label of a row is stamped outside its window. The owner chose the window whose start is nearest to the label, so a label just before a start belongs to the window that starts there. 52 of the 100 labels of the script are stamped up to 4 ms before their window. The text of the item was wrong and the code is right. The audit corrected the item on 13 Dec 2026.
22. *A continuous window on time stamps that drift.* Where the time stamps lie more than half a period off the clock of their stretch, a window starts with the sample before its start at every row, or with the sample after it at every row. With intervals of 10 ms that have a noise of 2 %, 7657 of 20000 rows start with another sample than the nearest one. Item 3 of "The rule in detail" names "the sample nearest to the start of the window". W-13, **As executed**, reads the sample "that is nearer on that clock", the clock of the stretch. The two sentences differ on such stamps. The point changes which samples a call reads. The audit brings it to the owner with an example for each kind of data. No step has it yet.

## The order

The steps are grouped in batches, as in Part 1. One batch is the work of one sitting. The audit reads the commits of a batch and runs the script again before the next batch starts.

| Batch | Steps | Why in this order |
|---|---|---|
| `release` | F-01 | `main` cannot take the branch before it |
| `bugs` | F-02, F-03, F-04, F-32, F-33 | wrong output for a user today. F-24 and the items 10 to 13 of F-20 are of the same kind. F-32 comes before F-24 |
| `bugs`, second round | F-37, F-38 | what the review of the batch `bugs` found. F-37 comes before F-24 and F-35, because both read a categorical signal on a grid in time. The owner decided on 11 Dec 2026 that this round runs now, before `streams` |
| `bugs`, third round | F-39, F-40 | wrong output today for a categorical signal that is slower than the window and for labels whose time stamps lie on no clock. The owner decided on 11 Dec 2026 that the repair of the labels runs now, when it was one step. F-40 is its second half. The owner chose the reading of each step on 12 Dec 2026 |
| `bugs`, fourth round | F-51, F-52, F-53, F-41, F-42, F-43, F-44, F-45, F-46 | wrong output today. F-51 to F-53 come first. They are what the review of the third round found in the two readers of labels. F-51 closes item 5 of the field **Done when** of F-40. The six other steps come from the list of the separate audit of 13 Dec 2026. F-42 comes before F-26, item 9. The round follows the third round by the order of this table. The owner has not said so (point 14 of "What waits for the owner") |
| `streams` | F-05, F-06 | the unfinished item of A-15, and the interfaces that it leaves |
| `registry` | F-07, F-08 | one table and one name, by the rulings G-01 and G-02 |
| `dead` | F-09, F-10, F-11 | code that nothing reaches, second copies and code in another module's job |
| `words` | F-12, F-13, F-14, F-15, F-16, F-47 | what a user reads: pages, docstrings, messages, tutorials and public names. F-47 changes the record of a result with F-16, item 2 |
| `tests` | F-17, F-18 | the tests and the guards, after the names that they follow are settled |
| `older` | F-20, F-21, F-22, F-23 | behaviour of Part 1 that the audit met on the way |
| `time` | F-24, F-25, F-35 | the lag gives a wrong number today, and both steps need the one rule for a count and for a time. The offset of the windows gives a low number today for two signals with different sample rates, and its rule reads the periods of the signals |
| `rules` | F-26, F-27, F-28, F-29, F-30, F-31, F-34, F-48, F-49 | the places that the second audit found, by the rule that each breaks. F-48 judges a call with a list for each value of the list. F-49 puts the trainings of every value of a list into one list of the runner. It follows `streams`, because F-05 and F-06 change the loop of the preparations |
| `shape` | F-36 | optional and last, because six of its ten functions change in an earlier step |

The batch `streams` names no ruling. Six steps of later batches rest on a clause of the first table of "The check of the rulings against the written rules": F-07 and F-08 of `registry`, F-16 of `words`, F-35 of `time`, and F-30 and F-31 of `rules`. Each of them leaves that clause out until the owner has answered for it. F-50 runs with P-05, at the release.

## The reviews of the batches

The audit checks a batch in five ways. It reads each commit against the field **Change** of its step. It runs `established/audit_reproductions.py` and the scripts that the steps name. It runs the whole suite and builds the documentation site. It runs the checks with a known answer again. It then tests the changed code with probes of its own, on the code of the batch and on the code before it. A point that a review finds goes into a step of this file.

### The batch `release`, checked on 11 Dec 2026

The batch is the commit `4b329ce` (F-01). It is done. 32 Python files changed in their comments and docstrings only. The one change of code is the new test. It fails on the code before the commit with 59 lines. The whole suite gave 3194 passed and 2 skipped. A copy of the branch without `plan/`, `paper.md`, `paper.bib`, `IDEAS.md` and `CLAUDE.md` passes its fast suite. The review left three small points on the new test. F-18, item 9, has them.

### The batch `bugs`, checked on 11 Dec 2026

The batch is the six commits from `c33abe8` to `2034380` (F-02, F-03, F-04, F-32 and F-33). Each step does what its field **Change** asks. Each paragraph **As executed** is accurate. The five steps stay ticked.

| Check | Result |
|---|---|
| `established/audit_reproductions.py` | Six lines changed: the first line of F-02, the line of F-03 in bits, the line of F-04 and three lines of F-32. The other 111 lines are the same |
| `established/rows_of_every_path.py` | 240 of 240 cases follow their rule, where 164 did. Part 3 gives 400 of 400 rows up to a jitter of 5 % of a period |
| `established/moved_rows_of_every_path.py` | With the offsets of G-32 all 37 cases keep every row paired, where 36 did |
| `established/networks_against_exact_values.py` | Every estimate is the same as before the batch |
| The snapshot | Six columns are new in three rigorous cases. No other value changed |
| `python -m pytest` | 3214 passed, 2 skipped |
| The documentation site | It builds without a warning |
| The ceilings of F-03 and F-04 on data where more than one gamma resolves | `mi` reports 11.2288, 10.2288 and 9.6439 bits for gamma 1 to 3. Each is the mean ceiling of its networks, in bits and in nats alike. `transfer_entropy` reports three ceilings. `conditional_mi` and `interaction_information` report the two that resolve. With `Evaluation(warn_ceiling_fraction_above=0.01)`, `conditional_mi` and `transfer_entropy` warn about their saturated values of gamma. With `sweep_grid={'warn_ceiling_fraction_above': [0.01, 0.99]}`, `mi` and `conditional_mi` give one such warning. It names 0.01 |
| The matrix of F-02 for six calls with pairs | Each figure is drawn. The value of each row of the table stands in the cell of its two channels |

The probes of the audit found two faults that no step named. They are the steps F-37 and F-38.

1. A categorical window and a continuous window read their samples by two rules. One row in twenty holds the label of the next sample when the starts of the windows do not lie on the samples. Windows are dropped when the time stamps of a stretch do not lie on one line. F-32 made every case of the audit's script better than it was. The cause of what is left is the first form of ruling G-31, a text of the audit. F-37 has it.
2. A chunk of a rigorous call holds other rows than the whole plan in three cases. Two of them are new with the batch. F-38 has them.

Four smaller points went into older steps: F-13, item 16, and F-23, items 5, 10 and 11. The implementing session asked where the message of `animate()` for a pair of a function with a direction belongs. F-23, item 5, has that message.

### The second round of the batch `bugs`, checked on 11 Dec 2026

The round is the four commits from `460bf88` to `ae32624`. The first holds the files of the audit unchanged. F-37 (`b6cd0a9`) and F-38 (`8b52f02`) do what their field **Change** asks. Both paragraphs **As executed** are accurate. Both steps stay ticked.

| Check | Result |
|---|---|
| `established/labels_beside_their_samples.py` | Every line of part 1 shows "next 0" and no empty slot. Its two counts of kept windows agree. Every line of part 2 shows 799 of 799 rows. Every line of part 3 shows 0 chunks. Part 4 gives 0.99 bits in its four lines and keeps every window |
| `established/spikes_on_edges_after_the_fix.py` | Part 1 shows 0 chunks in every line. Part 2 prints what it printed before the round (F-23, item 10) |
| `established/rows_of_every_path.py` | 240 of 240 cases follow their rule, with the rule of the amended G-31. Its docstring holds this output |
| `established/moved_rows_of_every_path.py` | Four lines changed. Labels beside a continuous signal move with it at every offset of today, where 4 to 6 of 200 offsets moved them apart |
| `established/audit_reproductions.py` and `established/networks_against_exact_values.py` | The same 117 lines and the same 30 estimates as before the round |
| The snapshot | No change |
| The tests of the round on the code before the round | 23 fail: 12 of `tests/test_plan.py` and 11 of `tests/test_recorded_samples.py` |
| `python -m pytest` | 3252 passed, 2 skipped |
| The documentation site | It builds without a warning |
| The label probe of the first review on the new code | Its 64 lines with a second clock and with time stamps that drift are right in every row. The default encoding and the encoding by shares give the encoding of the labels of the samples of X in 12 cases |
| The time to build the rows of 1000000 labels | 0.24 s for windows of 50 samples, where the code before the round took 0.21 s |
| Two readers on a smaller model, each with 15 scripts of its own | The first compared the label reader with a rule that it wrote itself, in about 2000 configurations with holes, the ends of a recording, slower and faster labels, the three encodings, steps and coverage. It found no row against the rule. The second compared about 130000 chunks, chunks of chunks and moved rows with the whole plan and found none with other samples. The audit ran three of their scripts again and got their counts |

The audit started the two readers because the round changes how rows are read. They changed no file. They and the audit found one fault and five smaller points.

1. *A label that is slower than the window is held by every window near it.* The fault came with ruling G-31 of the audit and with F-32. The round did not cause it and did not change it. With one label every 2 s and a window of 0.5 s, one label is held by up to 4 windows, and `nmi.mi` gives 0.14 to 0.60 bits where one window for each label gives 0.96 to 1.00. F-39 has it. F-40 has the labels at irregular times.
2. A chunk still measures a period on its own stamps in two places, the sinc kernel and the span of a row. Both are older than the round. F-25, item 6, has them.
3. A chunk of a categorical signal or of spike times can have another width than the whole plan. F-23, item 12, has it.
4. `min_coverage_fraction` drops a window that meets it exactly, because of the rounding of a product. F-25, item 13, has it.
5. A recording that is shorter than the window stops with a message of numpy. F-29, item 19, has it.
6. The docstring of `established/moved_rows_of_every_path.py` holds its output of `f2a49a2`. Nine of its lines have changed. F-35 changes the script again, so its field **Done when** asks for the new output.

The audit refreshed the docstrings of `labels_beside_their_samples.py` and of `spikes_on_edges_after_the_fix.py` with their output after the round and wrote `labels_slower_than_the_window.py`.

The owner asked on 11 Dec 2026 which encodings the fault reaches and whether the library has a rule for such labels. The review had run labels at irregular times with `'full_trajectory'` only. It had written that every version of the code reads them wrongly. That was true of this one encoding. The three encodings share one reader, so the fault of today reaches all three. Before the batch `'majority_vote'` and `'probability'` read labels at irregular times as they were recorded. Part 4 of `labels_slower_than_the_window.py` runs the three encodings on three versions of the code. The audit also wrote `labels_under_each_reading.py` and `which_window_holds_a_slow_label.py`. The earlier step F-39 became the steps F-39 and F-40.

### The third round of the batch `bugs`, checked on 13 Dec 2026

The round is the four commits from `47841fb` to `b542968`. The first holds the files of the audit. F-39 (`75c0545`) and F-40 (`4ecae6e`) do what their field **Change** asks. Both paragraphs **As executed** are accurate. Each step has one item of **Done when** that does not hold, as the implementing session reported. Item 3 of F-39 had a wrong text. The audit corrected it. Item 5 of F-40 is the fault of F-51. Both steps stay ticked.

| Check | Result |
|---|---|
| The record of `established/rules_as_checks.py` on `47841fb`, on `75c0545` and on `b542968` | F-39 changes 3 of 638 calls, the three calls with one label every 2 s. F-40 changes none. The checks give 196 failures on each of the three commits |
| `established/labels_slower_than_the_window.py` | Part 1 shows for both lines of labels that one sample is held by up to 1 window, with a warning about dropped windows. The call keeps 100 of 399 and 93 of 397 windows. In part 5 every row of each encoding holds only labels that are stamped inside its window, in 323 of 323 rows on labels at random times |
| `established/labels_under_each_reading.py` | In part 2 the line "today" equals the line "today with a slot no longer than the window" in the four cases with a clock. Part 1 prints what it printed before the round |
| `established/two_labels_in_one_slot.py` | Part 3 gives 323 of 323 rows that equal the rows built by hand with a count in each slot |
| `established/labels_beside_their_samples.py` | Every line prints what it printed before the round. 8 of the 14 calls of part 1 warn and name `reading_method` (F-51) |
| `established/rows_of_every_path.py` | 240 of 240 cases follow their rule. So do 24 of 24 cases with labels that are slower than the window |
| `established/audit_reproductions.py` and `established/moved_rows_of_every_path.py` | The same 117 and 44 lines as before the round |
| The tests of each step on the code before that step | 13 of the 15 tests of F-39 fail on `47841fb`. 17 of the 39 tests of F-40 fail on `75c0545`. The other 22 are the cases on a clock of the warning |
| `python -m pytest` | 3309 passed, 2 skipped. The snapshot does not change |
| The documentation site | It builds without a warning |
| The pages | `reference/USING.md`, `reference/PARAMETERS.md`, `reference/MESSAGES.md`, `reference/INTERNALS.md` and `reference/TESTING.md` say what the field **Pages** of each step asks. `reference/MESSAGES.md` has one new warning, because way c gives no message for a slot with two labels |
| The rows of 7605 configurations before and after F-39 | F-39 changes the rows of 1975 of them. In each of the 1975 the window is shorter than 0.99 periods of the labels. The configurations vary the label period from 0.1 to 10 windows, the kind of the time stamps, the encoding, the step, the order of the signals and the kind of the other signal |
| The rule of F-39 against the windows of 1494 configurations of slow labels | 1271187 kept windows hold the label that the rule gives. 1820 windows hold a label outside the two bounds, all of them on a regular clock with a step of one label period (F-52, item 1). In 2 configurations labels are held by two windows (F-52, item 5). At a jitter with a standard deviation of 20 % of a period, 9 windows are dropped although a label lies inside their bounds on the clock. 11 labels are held by no window. Item 2 of "The rule in detail" takes the stamps of a clock to be off by less than a quarter of a period |
| A reader on a smaller model with ten scripts of its own, on F-40 | It compared the rows of 1905 default calls on the code after F-39 and on the code of the round and found no difference. It compared the rows of 1653 calls with `reading_method='timestamps'` with a rule that it wrote itself. 1620 give the rows of that rule. 27 stop on two labels with one time stamp (F-53). In the other 6 every label is stamped exactly a millionth of a window before an edge, where the tolerance of the edge ends. It compared 3174 chunks with the whole plan. 3 differ in their width only (F-23, item 12). The audit ran three of its scripts again and got these counts |
| The moved rows of labels read at their time stamps beside spike times | Of 32304 moved rows, 3070 keep their unmoved window. The moved window holds a label in 369 of them. In all 369 the moved window of the spikes has no spike. Item 12 of "The rule in detail" tests a moved window as an unmoved one. A row keeps its unmoved window where the test fails |
| The warning of F-40 on 58 kinds of time stamps | The number in the warning is the count of F-40 in every call (F-51) |
| A reader on a smaller model, on the three new steps | It checked each quote, each number and each sentence about the code of F-51 to F-53 and ran cases of its own. Every quote and every number was right. It found eight points in the fields **Change**, **Tests**, **Numbers** and **Done when**. The audit ran each of them again and corrected the steps. The condition of F-51 asks every other signal and the same time stamp. F-52 names signals with a `sample_rate`, the moved rows and a plan that keeps every window. F-53 leaves the period as item 1 of "The rule in detail" has it |

The audit started two readers on a smaller model for the round, because both steps change how rows are read. It started a third for its own three steps. They changed no file. The reader of F-39 did not finish. The audit ran its two comparisons to their end and built each of their findings again with a script of its own. The review found four faults and four smaller points.

1. *The call warns where X and the labels share time stamps that drift.* Every row of these calls is right. The setting that the warning names makes the rows worse. `nmi.mi` gives 0.18 and 0.12 bits with that setting, where the default gives 0.99. F-51 has the fault. It also says why the count stays in slots for labels that are slower than the window.
2. *A label that is slower than the window is held by the window with its sample number on a regular clock.* With a step of one label period the call cuts its rows by sample number and does not apply the rule of F-39. A window then holds a label that is stamped up to 1.8 windows from its start. The fault is older than the round. F-52, item 1, has it.
3. *A label 0.45 windows after a start is held by two windows.* The fault is new with F-39. F-52, item 5, has it.
4. *Two labels with one time stamp stop the call under `reading_method='timestamps'`.* F-53 has it.
5. *Item 3 of the field **Done when** of F-39.* The item asked that no label of a row is stamped outside its window. The owner chose the window whose start is nearest to the label, so a label just before a start belongs to the window that starts there. 52 of the 100 labels of part 4 of the script are stamped up to 4 ms before their window. The text of the item was wrong and the code is right. The item now names the line of part 1 that gives the distance.
6. *A window that is no whole number of samples.* A call with `reading_method='timestamps'` takes the grid in time, as a call with an interpolation does. With plain arrays and a window of 2.5 samples the call builds 239 rows, where it builds 200 without the setting. F-25, item 2, has the two routes at such a step.
7. *The docstring of `established/labels_under_each_reading.py`.* It held the output of `ae32624`. Six lines of part 2 changed with F-39. The audit refreshed the docstring and kept the six earlier lines in it.
8. *A continuous window on time stamps that drift.* This point has no step. Where the time stamps lie more than half a period off the clock of their stretch, a window starts with the sample before its start at every row, or with the sample after it at every row. With intervals of 10 ms that have a noise of 2 %, 7657 of 20000 rows start with another sample than the nearest one, up to 1.06 periods from their start. With a rate that falls by 0.2 % it is 7953 of 20000 rows. The call gives the largest distance in a line of its log. Item 3 of "The rule in detail" names "the sample nearest to the start of the window". W-13, **As executed**, says: "A start between two samples of one stretch reads the sample that is nearer on that clock." The two sentences differ on such stamps. The point changes which samples a call reads, so it waits for the owner. The audit has not yet brought it with an example for each kind of data.

The audit wrote `established/labels_far_from_their_slot.py` and `established/label_readers_after_the_third_round.py` for the steps F-51 to F-53.

---

## The release

### F-01 No file outside `plan/` names the plan

**Why.** `main` has no folder `plan/`. On a copy of this branch without `plan/`, `paper.md`, `paper.bib`, `IDEAS.md` and `CLAUDE.md` the fast suite gives 1 failed, 3170 passed and 2 skipped. The failed test is `tests/test_docs_drift.py::test_every_code_name_the_reference_pages_give_exists`. Its message is "names the package no longer has: ['TESTING.md: call_forms.py']". The test asks that a file that a reference page names exists, and `call_forms.py` exists only in `plan/part2/`. P-14 removes the folder and does not list this edit. The search of **Done when** finds 58 lines outside `plan/` that name a step, a file of the plan, a review of a phase or a decision of the owner. A reader of `main` cannot open what they point to. Step X-10 of Part 1 set the rule that a comment names only what exists.

The copy is made as follows.

```bash
OUT=$(mktemp -d) && git archive HEAD | tar -x -C "$OUT" && cd "$OUT" && rm -rf plan paper.md paper.bib IDEAS.md CLAUDE.md && python -m pytest -m "not slow" -q -p no:cacheprovider
```

`python -m pytest` puts the working directory first on the path, so the run imports the package of the copy.

**Change.**
1. In `reference/TESTING.md`, the row of `test_call_forms.py` (line 85) names `plan/part2/call_forms.py` and `call_forms.py`. Describe what the test checks without the two names. The rows of `test_recorded_samples.py`, `test_interpolation.py` and `test_dropped_windows.py` (lines 113 to 115) say "the fixes of the review of phase W". Name what the tests check.
2. Six comments of the package.
   - `neural_mi/engine.py:384` says "(E-10)".
   - `neural_mi/models/critics.py:203` says "(plan/part2/established/chunking_in_training.py)".
   - `neural_mi/analysis/estimate.py:228` says "(names.md: a count names its things, ...)".
   - `neural_mi/estimators/ksg.py:141` says "(ksg_tree_threads.py of the plan, parts 3 and 4)".
   - `neural_mi/analysis/precision.py:151` says "The owner chose these rows on 8 Dec 2026."
   - `neural_mi/defaults.py:360-361` says "The owner chose the two defaults on 4 Dec 2026". Keep the reason that follows it, the smallest p-value that 20 permutations can report.
3. About 50 lines of docstrings and comments in 27 files of `tests/`. The files, each with its lines, are `characterisation/cases.py` (8, 11), `characterisation/record.py` (17, 36), `test_call_forms.py` (1, 222 and each other mention of `call_forms.py`), `test_characterisation.py` (52), `test_dimensionality.py` (214, 601), `test_docs_drift.py` (311, 319, 356), `test_dropped_windows.py` (2, 171), `test_gaussian_estimator.py` (2, 16, 102, 116), `test_generators.py` (277), `test_interpolation.py` (2, 188), `test_ksg.py` (76, 205), `test_layers.py` (27, 50, 56, 57, 167), `test_models.py` (349), `test_modifiers.py` (1, 5, 88), `test_permutation.py` (130), `test_precision.py` (432), `test_public_surface.py` (107), `test_quantities.py` (854), `test_recorded_rows.py` (2, 68), `test_recorded_samples.py` (2, 157), `test_repeated_messages.py` (304), `test_setting_names.py` (152, 154), `test_shift_windowing.py` (32), `test_signals.py` (2, 96, 97, 168), `test_sweep_best.py` (55), `test_window_start_spikes.py` (4) and `train_settings.py` (1).
4. `MANIFEST.in:1` and `.github/workflows/tests.yml:75` say "(P-04 of the plan)".
5. The docstring of `tests/test_layers.py` (lines 10 to 13) says that the package breaks both rules today and that the two lists name the step that removes each place. The comment above `LAYERS` (lines 25 to 28) says that `sweep`, `conditional`, `interaction`, `transfer` and `rigorous` become modules of phase E. The comments above the two lists (lines 49 to 51 and 55 to 57) name E-14, L-13 and W-09. Both lists are empty. Write what the test checks today. F-17 decides what becomes of the test of the step names.

**Decided.** The owner decided item 3 on 10 Dec 2026. No file that reaches `main` names the plan, a phase or a step. Ten of the test docstrings cite a script of `plan/part2/established/` for a number that the test checks. Each of these docstrings keeps the number and the sentence that says how it was measured. The development record of the changelog keeps the name of the script.

**Tests.** Add a test to `tests/test_docs_drift.py`. It reads every tracked file outside `plan/`, `CHANGELOG.md`, `IDEAS.md`, `CLAUDE.md`, `paper.md` and `paper.bib`. It fails on the name of a step, on `plan/`, on `names.md`, on `signals.md` and on `call_forms.py`. One line needs an exception. `.github/workflows/tests.yml:113` lists `plan/` among the paths that the archives leave out.

**Done when.** The copy above passes its fast suite. The search below prints only line 113 of `tests.yml`.

```bash
git ls-files | grep -v -E '^(plan/|CHANGELOG\.md|IDEAS\.md|CLAUDE\.md|paper\.)|snapshot\.json$|\.(ipynb|png|ico|npz)$' | tr '\n' '\0' | xargs -0 grep -n -E "\b[SXLREWTANPBCVF]-[0-9]{2}\b|plan/|names\.md|signals\.md|call_forms\.py|of the plan,|step of the plan|[Tt]he owner|the review of phase|Part [12]\b"
```

**As executed.** Both checks of the step reproduced before the change. The copy gave 1 failed, 3170 passed and 2 skipped, with the failure that **Why** names. The search printed 58 lines. After the change, a copy of the changed tree passes its fast suite (3171 passed, 3 skipped). The new test is the third skip, because the copy is no checkout of git. In the repository the fast suite passes (3172 passed, 2 skipped). The documentation site builds without a warning. `audit_reproductions.py` prints the same 117 lines with the package before and after the change. The step went another way than its text in three points.

1. The test reads more than the field **Tests** names. It uses the words of the search of **Done when** and the letter G of the rulings, because the words of **Tests** found 47 of the 58 lines. It also reads the name of every file that exists only in `plan/` from `git ls-files`, so it finds a script that a line names without `plan/`. Two such lines were in no list of the step: `tests/test_interpolation.py:34` with `interpolation_kinds_exact.py` and `tests/test_recorded_rows.py:25` with `reading_rules_library.py`. The test reads the release notes at the top of `CHANGELOG.md` as well, because they reach `main`. It skips in a tree that is no checkout of git. On the code before the change it found 59 lines.
2. Three more lines named a step in other words and changed as well. They are `tests/test_call_forms.py:4` ("A later step that renames a name") and `tests/test_signals.py:86` and `:134` ("before this step removed it").
3. The search of **Done when** prints `reference/TESTING.md:85` beside line 113 of `tests.yml`. The first cell of that row names the test file `test_call_forms.py`. The pattern `call_forms\.py` of the search matches inside this name. F-17, item 3, renames the file. The search then prints only line 113.

---

## The bugs

### F-02 The figures of the pairs read the names of the pair columns from the result

**Why.** `analysis/pairwise.py`, `pair_keys`, names the two columns of a pair `channel_x` and `channel_y`. For a function with a direction it names them `channel_source` and `channel_target`. Three places write `channel_x` and `channel_y` by hand.

1. `neural_mi/visualize/figures.py:281-283` fills the matrix of the fit errors of a rigorous result from `row['channel_x']` and `row['channel_y']`. The call below stops with `KeyError: 'channel_x'`. The same call of `mi` draws its figure. The failure needs a fit with a finite `estimate_error`, so a fit that fails hides it.

   ```python
   r = nmi.transfer_entropy(x, history_window=2, pairwise=True, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), estimator=nmi.Estimator('ksg'))
   r.plot()
   ```

   The lines 287 and 288 of the same function label the axes "Channel Y" and "Channel X" for every result.
2. `animate_training` (`neural_mi/visualize/animate.py:44-45` and `:134`) takes `channel_x` and `channel_y` as parameters of its own, beside `channel_split_id` and `embedding_dim`. `Results._one_network` reads the names of the axis from the view of the result. A user who passes `channel_source=0` therefore sends it to `**kwargs`, where nothing reads it. A user who passes `channel_x=0, channel_y=1` to a result of a function with a direction reads "channel_x, channel_y does not pick a network of this result. Its networks are picked by channel_source, channel_target, repeat_id."
3. `neural_mi/analysis/modes.py:109` gives `MODES['pairwise'].axis` as `('channel_x', 'channel_y')`, and `view_of` replaces it by `pair_keys(kind)`. The docstring of `Results.animate` (`neural_mi/results.py:646-647`) names the two columns as well.

The columns `channel_source` and `channel_target` came with A-03 and N-06, and the matrix of the fit errors came with E-08. The fault is therefore new in Part 2. No test draws the figure of such a result.

**Change.**
1. `figures.py`: read the two columns from `result.view['axis']`. Label the axes with the words of the pair.
2. `animate_training`: take the values of the axis under the names that the view of the result gives, with no parameter that names the columns of one analysis.
3. Keep the names of the pair columns in `pair_keys` alone.

**Tests.** A test draws the figure of the call above. The KSG estimator trains no network and gives a finite error, so the test is fast. A second test passes the axis names of the view to `animate()`.

**Pages.** `reference/USING.md:123` gives the keys of the embeddings of a pair as `(channel_x, channel_y, repeat_id)`. Say which names a function with a direction has.

**Done when.** The first line of the script that starts with F-02 ends with "drawn".

**As executed.** The first line of F-02 in the script ended with `KeyError: 'channel_x'` before the change and ends with "drawn" after it. Every other line of the script is unchanged. The step went another way than its text in three points.

1. The second test builds its result from the view of `transfer_entropy`, as the neighbouring tests of `tests/test_animate.py` do, and not from a call. Only `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy` take `pairwise`. The two with a direction are differences of two terms, so the row of a pair has no training curve. A pair of `transfer_entropy` is now picked by `channel_source` and `channel_target`, and `animate()` then stops with "This network holds no 'test_mi_history' and has nothing to animate. The history is recorded for every trained network." The pair is two networks, so the message does not fit it. This step leaves the message as it is.
2. `animate_training` refuses a keyword that is no value of the axis, through `Results._one_network`. Before the change such a keyword went into `**kwargs`, and nothing read it apart from `figsize`.
3. The mode of the pairs declares no axis. `view_of` takes the names from `pair_keys` by the flag `pairs_of_channels`. `tests/test_contract.py` and `tests/test_mode_registry.py` compared the axis of each mode with the view. They now take the names of the pairs from `pair_keys` as well.

### F-03 The ceiling of each gamma is converted once

**Why.** With `units='bits'`, the default, `details[config_id]['per_gamma_ceiling_mi']` of a rigorous result is 1.4427 times too large. The script measures it on `nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]))` with 1500 rows.

| `Output(units=...)` | Ceiling of the network at gamma 1 in `details[0]['trainings']` | `details[0]['per_gamma_ceiling_mi'][0][1]` |
|---|---|---|
| `'bits'` | 10.2348, the base-2 logarithm of its 1205 evaluated rows | 14.7657 |
| `'nats'` | 7.0942 | 7.0942 |

The trainer reports a ceiling in the units of the call. The comment at `neural_mi/analysis/assemble.py:52-53` says so, and `convert_record` leaves the ceilings alone. `neural_mi/analysis/estimate.py:381-386`, `_per_gamma`, multiplies the spread and the ceiling of each gamma by the factor from nats to bits. The spread comes from training values in nats and needs the factor. The ceiling does not. The key reached `details` in Part 2. A rigorous call of the library of Part 1 has only `trainings` in `details`. No test reads the key, and no case of the snapshot contains it.

**Change.** `_per_gamma` converts `per_gamma_train_mi_spread` only.

**Tests.** For a rigorous call in bits and one in nats, `per_gamma_ceiling_mi` of each gamma equals the mean `train_mi_ceiling` of the trainings of that gamma.

**Numbers.** `details[config_id]['per_gamma_ceiling_mi']` of every rigorous result in bits falls by the factor 1.4427. No estimate changes, and no case of the snapshot changes.

**Done when.** The two lines of the script that start with F-03 give the ratio 1.0000.

**As executed.** Both lines of F-03 in the script give the ratio 1.0000, and every other line is unchanged. The ladder computes the diagnostics of each gamma on the rungs that it keeps. It leaves out a rung that did not resolve. On the data of the script only gamma 1 resolves, so `per_gamma_ceiling_mi` has one value there. The test uses 4000 rows with a noise of 0.6 and 20 epochs instead. On these data all three values of gamma resolve, so the test also checks the mean over the chunks of gamma 2 and 3. It failed in bits before the change (16.81 against 11.65) and passed in nats.

### F-04 A rigorous difference reports the ceiling of each gamma

**Why.** A rigorous call of a quantity of several terms has no ceiling and no saturation for its values of gamma. In the script, `nmi.mi(x, y, rigorous=...)` reports three ceilings and `nmi.conditional_mi(x, y, given=w, rigorous=...)` on the same data reports `{0: {}}` for `per_gamma_ceiling_mi` and for `per_gamma_saturation`.

`neural_mi/analysis/quantity.py:467-486`, `rung`, makes the rung of a difference from the results of its terms. It returns the signed value, the curve diagnosis of the joint term and the paths of the saved networks. `neural_mi/analysis/ladder.py:423` computes the two diagnostics only when the table of the rungs has the columns `train_mi_ceiling` and `train_ceiling_fraction`. The warning "Rigorous fit uses the saturated gamma" (ladder.py:439) and the list `saturated_gammas` therefore never arise for conditional MI, transfer entropy and interaction information. The ladder also reads its threshold `warn_ceiling_fraction_above` from a column of that table (ladder.py:416-417). The setting reaches the fit of a plain MI only because every rung has every setting of its task as columns. The audit did not check whether the library of Part 1 had the same gap.

**Decided.** The owner agreed to the suggestion below on 10 Dec 2026. Every term of a rung reads the same rows, so the ceiling is the same for all terms. The joint term has the largest value, so it comes nearest to the ceiling. The audit suggests that a rung reports the ceiling of its rows and the saturation of its joint term. A rigorous difference can then warn where it is silent today.

**Change.** `rung` returns the two columns. The fit takes the threshold as a setting and reads no setting from a column of the table.

**Tests.** A rigorous `conditional_mi` reports a ceiling for every gamma. A saturated joint term gives the warning.

**Numbers.** `details` gains values for the difference quantities, and a call can gain a warning. No estimate changes.

**Done when.** The line of the script that starts with F-04 shows three ceilings.

**As executed.** The line of F-04 in the script showed `{0: {}}` before the change. It now shows the ceiling and the saturation of gamma 1, 10.2348 bits and 0.047. Every other line of the script is unchanged. The step went another way than its text in two points.

1. The line shows one ceiling and not three. On the data of the script the fit keeps only gamma 1, because the rungs of gamma 2 and 3 do not resolve, as for F-03. The test uses data on which all three values of gamma resolve. There a rigorous `conditional_mi` reports three ceilings, each the mean ceiling of its rungs. With `Evaluation(warn_ceiling_fraction_above=0.01)` the same call gives the warning about saturated values of gamma. A second test checks `rung` on its own. Both tests failed before the change.
2. `fit_ladder` takes the threshold as a keyword argument named like the setting. When the argument is None, the fit takes the default of the setting, because several tests call `fit_ladder` with the settings of the correction alone. `fit_ladders` reads the threshold of each ladder from the settings of its configuration, so a configuration of a grid that sets its own threshold is fitted with it. `MESSAGES.md` says that a rung of a quantity of several terms counts as saturated when its joint term is.

The snapshot gains the columns `train_mi_ceiling` and `train_ceiling_fraction` of `details[0]['trainings']` in the cases `conditional_rigorous`, `transfer_rigorous` and `named_transfer_entropy_rigorous`. These were the only differences of the three cases. The file keeps every other value and the order of its keys.

---

## The streams

### F-05 The keys of the earlier group of the streams leave the engine

**Why.** Item 6 of step A-15 says that the six keys of the group `nmi.Processing` go with the group: `processor_type_x`, `processor_params_x`, `processor_type_y`, `processor_params_y`, `w_processor_type` and `w_processor_params`. The step is ticked. Its paragraph **As executed** says that the item is done in part and that the removal waits for the owner, because it changes what a result records. The owner chose the record of the signals on 9 Dec 2026 (form A, N-06). N-06 took the keys out of the record of a plain call. The keys themselves stayed.

Today the engine describes each signal twice. `resolve_call` builds a typed record of each signal (`data.plan.Stream`, with the data, the clock, the kind and every setting) and keeps the records in `Call.streams`. It also writes the same facts into the settings of the call, under `processor_type_x`, `processor_params_x`, `x_time` and the three keys of Y (engine.py:1015-1026). The third signal has no key in the settings. `_estimate` reads it from `Call.streams` into local variables named `w_processor_type` and `w_processor_params` (engine.py:1098-1099). A grid over a window writes each value into both descriptions by hand (engine.py:198-209). The search of **Done when** finds the keys and the two clocks in 85 lines of 11 files of the package and in 68 lines of 14 files of the tests.

A user meets the keys in five places. The script shows each one.

| Call | Result |
|---|---|
| `nmi.mi(x, y, sweep_grid={'processor_type_x': ['spike']})` | It runs. The grid also takes `x_time`, `y_time`, `processor_type_y` and the two `processor_params` keys, because `places.grid_keys` takes every key of `BASE_PARAMS_SCHEMA` |
| `nmi.mi(x, y, window_size=5, sweep_grid={'processor_params_x': [{}]})` | `KeyError` with a tuple of settings, from `analysis/grid.py:65` |
| `nmi.Continuous(x, time=t)` | "nmi.Continuous() has no setting `time`. Did you mean `y_time`? It is a key of sweep_grid, as in sweep_grid={'y_time': [...]}." |
| `nmi.mi(x, y, window_size=[2, 4]).settings` | It has `processor_params_x` and `processor_params_y` beside the keys of a plain call (engine.py:224-226) |
| `nmi.conditional_mi(x, y, given=w, window_size=0.5, model=nmi.Model(use_input_scaling=False))` with three `nmi.Spikes(..., bin_size=0.01)` | The scale warning says of `x` and of `y` "They hold spike counts per bin". It says of `w` "They hold spike times within each window". `analysis/estimate.py:742` reads `processor_params_w`, a key that nothing writes |

A sixth effect has the same cause. A quantity over time turns each `Stream` back into a dictionary with the keys `data`, `time`, `processor_type` and `processor_params` (estimate.py:633). `data/offsets.py:508-510` unpacks the dictionary into a tuple, and `resolve_streams` builds a `Stream` again. The settings of each signal are therefore resolved twice. `nmi.transfer_entropy(source=nmi.Spikes(a, bin_size=0.1, burst_factor=3.0), target=nmi.Spikes(b, bin_size=0.1), history_window=2)` reports "'Settings of nmi.Spikes() given but not used: burst_factor' was raised 2 times in this call". The same two records in `nmi.mi(..., window_size=1.0)` warn once.

The settings also travel in every result of a task. `task._reported` (task.py:94-98) returns every setting but the two custom classes, the clocks among them. A reader measured a pickled result of 165 kB for two signals with 20,000 time stamps (read).

The places that read or write the keys:

| File | Lines | What the place does with the keys |
|---|---|---|
| `neural_mi/defaults.py` | 25-26, 172-175 | It declares `x_time`, `y_time` and the four keys of X and Y in `BASE_PARAMS_SCHEMA` |
| `neural_mi/engine.py` | 183-184, 198-209, 224-226, 325-327, 477-481, 1015-1026, 1059-1062, 1093-1099, 1115-1181, 1268 | It writes and reads them, keeps them in step with `Call.streams`, resolves each stream again in `_estimate` and filters them out of the record of a result |
| `neural_mi/validation.py` | 78-99, 312-318 | `DataValidator` takes the two kinds as `processor_type_x` and `processor_type_y`. `_stream_processors` returns a dictionary whose keys are `processor_params_x`, `processor_params_y` and `w_processor_params` |
| `neural_mi/analysis/estimate.py` | 59-67, 617, 633, 742 | `pair_plan` builds a plan from the keys. `_offset_series` writes the dictionary form. `_report_rows` reads `processor_params_{name}` |
| `neural_mi/analysis/permutation.py` | 138, 146-156, 185, 201 | It reads the window, the clock and the kind of X to move it |
| `neural_mi/analysis/precision.py` | 39-57 | `_empty_value` and `_pad` read the kind and two settings of a spike signal, with literal defaults of their own (0.0 for `padding_value` and for `start_pad_fraction`) |
| `neural_mi/analysis/grid.py` | 80-99 | `merge_grid_values` puts a grid value of a processor into the two `processor_params` keys. A reader ran 155 calls of the function over six kinds of call. None held such a value, because a preparation takes these keys first (read) |
| `neural_mi/analysis/dimensionality.py` | 236-240 | It cuts the clock of the lagged split |
| `neural_mi/models/factory.py` | 58, 119, 457-461, 548 | `ARCHITECTURE_KEYS` lists the two `processor_params` keys, so every saved network stores them. `build_critic` reads them for the padding value of spike times and for the input scaling |
| `neural_mi/data/processors/__init__.py` | 187-191 | `side_scaling` falls back to the keys when `_scaled_streams` is missing |
| `neural_mi/data/offsets.py` and `neural_mi/data/check.py` | 495-509, and 26, 32 | The dictionary form of a stream, and the extent of a spike population |
| `neural_mi/config.py` and `neural_mi/models/factory.py` | 91, and 267 | Two comments name "the convention processor_type_y already uses" |

**Change.**
1. Every place of the table reads the `Stream` records of the call, from `Call.streams` or from the `RowPlan` that it has at hand.
2. The pairs and `dimensionality()` cut a plan from the plan that they receive. They build no plan from the settings (F-06 removes the other form of their input).
3. A quantity over time passes `Stream` records to `offsets.grid_rows`. The dictionary form goes, and the settings of a signal are resolved once.
4. A saved network keeps what `build_critic` reads today from the two keys: the padding value of each side and how each side is scaled. `ARCHITECTURE_KEYS` and `extract_embeddings` follow, so that a saved network is rebuilt as it was trained (`tests/test_schema_defaults.py`).
5. Remove the six keys, `x_time` and `y_time` from `BASE_PARAMS_SCHEMA`. Remove the key `gamma` (defaults.py:180) as well. No code reads it, and `sweep_grid={'gamma': [1, 2]}` runs two equal configurations.
6. `places.grid_keys` takes the settings of the groups and of the records, the arguments of the quantity and `lag`. Five arguments of every function are keys of the schema, so a grid takes them today: `verbose`, `show_progress`, `device`, `warn_networks_above` and `random_seed`. They get the answer that `n_workers` gets ("It is an argument of every function."). The rule on a name that a place does not have covers the case (A-02, item 4). Correct the entry of `lag` (defaults.py:181). Its comment says that a caller does not set it and its type is `int`, but `sweep_grid={'lag': [...]}` is public and takes lags in seconds.
7. `_run_preparation_grid` records no key of a stream in the settings of the merged result (engine.py:224-226).

**Tests.** Each row of the table of the five places gets one test, and the warning that is raised once gets one. Each of these tests fails today. The tests that write the keys follow. `grep -rln -E "processor_type_[xy]|processor_params_[xy]|w_processor_(type|params)" tests` lists their 14 files.

**Pages.** No reference page names the keys. `reference/INTERNALS.md` ("The row plan") says that `resolve_stream` resolves the settings "from the call's parameters and the schema". Say where the settings come from after the step.

**Numbers.** No number changes. The snapshot of S-02 passes unchanged. The file of a saved network changes the keys of its `build_params`.

**Done when.** The search below prints nothing. The lines of the script that start with F-05 show the refusals of the rule on names, one warning about `burst_factor` and "spike counts per bin" for all three signals.

```bash
grep -rn -E "processor_type_[xy]|processor_params_[xyw]|w_processor_(type|params)|['\"][xyw]_time['\"]" neural_mi tests
```

**As executed.** The fault reproduced on `9741844`. The lines of `established/audit_reproductions.py` that start with F-05 printed their recorded form. `engine.resolve_call` writes no key of a stream into the settings of the call, and `set_by_caller` no longer holds them. `engine._estimate` reads the record of each stream from `Call.streams` and builds the plan from the records, with the data as `Preprocessing` left them, so the settings are resolved once. `engine._run_preparation_grid` gives each record of a part the values of the part that its processor accepts, and the merged result records no key of a stream (item 7). `engine._lagged_streams` reads the processor and the rate of the records. `validation._stream_processors` maps the name of each stream to its processor, and `DataValidator` takes `processor_x` and `processor_y`. `estimate.pair_plan` takes the records of two streams, and `estimate.stream_records` gives the records of a plan in place of `_streams_of`. The pairs select the channels of those records. `dimensionality()` cuts its halves from the records: `_data_halves` splits the data as before, and `_halves` gives each half the clock, the processor and the settings of X. The lagged split gives both halves the times of the first half, as the two clocks of the settings did. A function over time passes the records to `offsets.grid_rows`, and `create._prepared_rows` does not resolve records again (item 3). The value that pads the spike times of each side reaches the network as `_padding_values`. The engine reads it from the records, and `ARCHITECTURE_KEYS` saves it with a network in place of the two keys of the settings of X and Y (item 4). The scaling of each side was saved already, as `input_scaling_x` and `input_scaling_y`. A call without Y gave Y the settings of X: `nmi.dimensionality(nmi.Spikes(trains, padding_value=-5.0), window_size=0.5)` had the padding -5.0 on both sides. Y therefore reads X's record wherever the call has no Y, for the padding, for the precision analysis and for the scaling. The precision analysis reads its empty values and pads from the records when its settings are prepared (`precision.side_padding`), because a plan that is built already keeps no processor. The permutation test reads the window and the clock of X from the record of its plan, and `check._spike_population_extent` takes the duration of the record. The data check reads the record of each stream (`_report_rows`), and `_encoders_scale` reads the decision of the call. A task that no call prepared reads the records of its plan for the scaling. `estimate._deferred_window_count` is gone, because no code called it and it read the keys. `grid.merge_grid_values` no longer copies a value of a processor, because the preparation loop gives it to the records. The schema loses the six keys, the two clocks and `gamma`, and the entry of `lag` takes lags in samples or in seconds. `places.grid_keys` leaves out `verbose`, `show_progress`, `device`, `warn_networks_above` and `random_seed`. The first four get the answer of `n_workers`, "It is an argument of every function." `random_seed` is the setting of the argument `seed`, so the rule on names answers it with "No other part of the library has it." The step expected the answer of `n_workers` for all five. The line of F-27 of `established/audit_reproductions.py` on the seed changes for the same reason. The items of **Done when** hold. The search prints nothing in the package and in the tests. The lines that start with F-05 show the refusals of the rule on names, one warning about `burst_factor` and "spike counts per bin" for all three signals. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls, and the checks give 127 failures before and after. `established/separate_audit_reproductions.py`, `established/moved_rows_of_every_path.py`, `established/rows_of_every_path.py`, `established/label_readers_after_the_third_round.py` and `established/labels_beside_their_samples.py` print what they printed before. `tests/test_run.py` has 15 new tests, one for each row of the table of the five places, the arguments of every function and the warning raised once. They name the earlier keys by their parts, so that the search finds no file. All 15 fail on the code before the step. 22 files of `tests/` that wrote the keys or called the changed functions now build records with `resolve_stream` or pass `_padding_values`. `python -m pytest -m "not slow"` gives 3358 passed and 2 skipped. The snapshot does not change.

### F-06 A producer takes the plan

**Why.** E-05 made every mode train from a row plan. The interfaces of the earlier form stayed beside the plan. No number depends on them, but each one is a second way into a function that the package never takes. The items marked "read" were found by a reader with a scan of the parameters and the call sites. The audit read the cited lines and did not run them.

1. The four producers, `modes.produce`, `permutation.permutation_nulls` and `permutation._trial` take `(mode, x, y, w, base_params, grid, ...)`. `engine._estimate` passes the plan as `x` and `None` as `y` and `w` (engine.py:1241, 1253). `produce_estimates` reads neither `mode` nor `w`.
2. Five functions accept a plan or raw arrays: `estimate._streams_of` (estimate.py:537-545), `estimate._part`, `estimate.pair_plan`, `permutation.shift_x` (permutation.py:174-192) and `permutation._window_rows`. The comment at permutation.py:189 says "The raw series of transfer entropy, which builds its rows itself". Transfer entropy builds its rows through the plan of the offsets, as every quantity over time does.
3. `pairwise.produce_pairwise` (pairwise.py:170) and `dimensionality` (dimensionality.py:846, 342) take the plan apart with `_streams_of` and build plans again with `pair_plan`. The pairs read W from the plan and X and Y from the arrays in the same call.
4. `Task.rows` is typed `Any`. `task._scale_inputs` (task.py:313-320) and `runner._nbytes` (runner.py:173) handle rows that are no `TermRows`. Every `make_task` of the package passes a `TermRows` (estimate.py:123, ladder.py:616, precision.py:135), and `task._dataset` reads `task.rows.plan` without a check (read).
5. `estimate.py:123` calls `_ensure_cpu(rows)` under the comment "Tensors must be on CPU before crossing the process boundary". `_ensure_cpu` (data/arrays.py:13-28) acts on a tuple or a tensor. `rows` is a `TermRows`, so the call does nothing there (read).
6. Parameters that no caller of the package varies (read):
   - `estimate._warn_small_sample(mode)` and `estimate._warn_if_shift_windows_dead(mode)` are never read. `permutation.shift_x(ctx)` is never read.
   - `estimate._part(axis)` and `assemble.single_network_rows(axis)` are never passed. The one caller of `single_network_rows` drops its third return value (estimate.py:299). `assemble.aggregate(value_col)` always has its default.
   - `data.streams.prepare` takes `check` and `rate`. `check=False` is never passed. The engine always passes `rate=False`. Only `tests/test_preprocessing.py:410` passes `encoder_scales` as one bool.
   - `RowsDataset` accepts `y_data=None` (data/dataset.py:39). The one constructor of the package passes Y (plan.py:606), and the trainer needs it (trainer.py:491).
   - The dataset classes of `data/processors/` take `window_manager`, `device` and `data_device` (base.py:21). The package passes none of the three, and nothing reads `self.device` (base.py:36). Only `tests/test_data_processors.py` reaches `WindowManager(t_start=..., t_end=...)` and the grid that it then builds.
   - `build_offset_arrays(dtype=...)` is never passed. Its one caller drops its fourth return value (offsets.py:469).
   - `dimensionality._dimensionality` (dimensionality.py:892) is a third signature around `produce_dimensionality`. `produce_dimensionality` and `run_dimensionality_analysis` keep a fallback `user_set_keys=None` that the package never uses.
7. Tests feed the other form. `tests/test_permutation.py:409-488` calls `shift_x` and `_trial` with arrays. `tests/test_rows.py:190` and `:280` do the same for `_window_rows`. `tests/test_sweep.py:14`, `:23`, `:37` and `tests/test_safety.py:201` call `grid_tasks` with an array. `tests/test_data_processors.py` builds datasets with `window_manager=`.

**Change.**
1. A producer has one signature: the plan, the settings, the grid and the keyword arguments of today.
2. Delete the branches for raw arrays. `Task.rows` is a `TermRows`.
3. Delete the parameters of item 6.

**Tests.** The tests of item 7 build a plan, with one helper of `tests/`. A test of a deleted branch goes with the branch, because a test is removed together with the thing that it tests (`HANDOVER.md`).

**Numbers.** No number changes.

**Done when.** No producer has a parameter named `y` or `w`. `grep -n "isinstance(x, RowPlan)\|isinstance(x_data, RowPlan)" neural_mi/analysis/*.py` prints nothing.

**As executed.** The search of **Done when** found six lines on `fab0c63`: estimate.py:57 and 570, pairwise.py:190 and permutation.py:66, 155 and 213. The producers of the four kinds take `(plan, base_params, grid, *, ctx, to_bits, n_workers)`. `modes.produce` keeps its first argument `mode`, because it picks the producer of the mode. `permutation_nulls` and `_trial` take the plan in place of X, Y and W. `shift_x` takes the plan and no `ctx`. `_window_rows` and `check_circular_room` take the plan. `estimate._part` and `estimate._plan_of` are gone. `pair_plan` builds the plan of the records of two streams. `produce_pairwise` reads W from the plan. `produce_precision` hands its plan to `run_precision_analysis`. That function no longer builds a plan. `produce_dimensionality` reads the settings of `dimensionality()` and the keys that the caller set from `ctx`. `dimensionality._dimensionality` is gone. `Task.rows` is a `TermRows`, so `task._scale_inputs` and `runner._nbytes` keep only that branch. `runner._data_nbytes` counts the bytes of the data of one stream. `grid_tasks` no longer calls `_ensure_cpu`. The parameters of item 6 are gone, with two differences from the list. `data.streams.prepare` keeps `rate`, because `estimate.prepare_offsets` passes `kind.name in RATE_QUANTITIES`. A caller of the package therefore varies it. `_warn_if_shift_windows_dead` lost its default `user_set_keys=None` as well. No caller of the package used it. Item 6 names the same default of `dimensionality`. `check_streams` takes `encoder_scales` as a dictionary. A stream that the dictionary leaves out is not scaled. The dataset classes store their windows on the CPU. The plan placed the rows of a task on its device before the step as well (`TermRows.dataset`). `WindowManager` keeps `t_start` and `t_end` as attributes, because `shifters._attach` writes them. The tests of item 7 build their plans with `plan_of` and `rows_of` of `tests/plan_factory.py`. The tests of the datasets cut a dataset into windows with `windowed` of the same file. It attaches the grid as a plan attaches it (`shifters._attach`), because a plan does not give access to its datasets. Three tests checked a deleted parameter and went with it: `test_window_manager_creation`, `test_temporal_dataset_auto` and `test_binned_spike_validate_window_coverage_works_on_mps`. The test of a raw series in `tests/test_permutation.py` now moves a series in a plan, as the rows by offset of transfer entropy are moved. The tests of `build_offset_arrays` read the count as the length of A. `reference/TESTING.md` lists `plan_factory.py`. The search of **Done when** prints nothing. No producer has a parameter named `y` or `w`. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 127 failures before and after. `established/separate_audit_reproductions.py`, `established/moved_rows_of_every_path.py`, `established/rows_of_every_path.py`, `established/label_readers_after_the_third_round.py` and `established/labels_beside_their_samples.py` print what they printed before. `established/audit_reproductions.py` prints the same lines, except that the length of the result of `build_offset_arrays` on its line of F-16 is 3 in place of 4. `python -m pytest -m "not slow"` gives 3355 passed and 2 skipped. The three tests that went account for the difference. The snapshot does not change.

---

## The registry

### F-07 One table and one word for an analysis

**Why.** The owner decided on 3 Dec 2026 that `mode` goes (`README.md`, "Decisions"). The argument left every call. Inside the package the earlier arrangement stayed, and the user pages show it.

1. `analysis/modes.py` has two tables with the same four keys, `MODES` (lines 95-151) and `ANALYSES` (lines 228-239). `Mode.analysis` names the row of the second table. It equals the key of its own entry in all four.
2. `_WORKERS` (modes.py:29) puts `n_workers` into the settings of every mode. Three places take it out again (modes.py:159, validation.py:261, validation.py:378). `n_workers` is an argument of every function.
3. Three filters exclude `'rigorous'` and the keys of `RIGOROUS_SETTINGS` from the settings of a mode (modes.py:159, validation.py:261, engine.py:929-930). No mode declares one of them. `resolve_call` merges the settings of the correction into the settings of the mode and splits them again (engine.py:925-930). `_run` merges them once more for `networks_of` (engine.py:1065-1067), and `networks_of` filters them out (modes.py:290).
4. `Mode.groups_by_axis` (modes.py:84) is `False` in every entry. `view_of` copies it into every view (modes.py:193), and two branches of `Results` read it (results.py:504, 545). `Accepts.grid` and `Accepts.custom_split` (modes.py:209, 221) are `True` in every row, so `refuse(mode, 'grid', 'sweep_grid')` (validation.py:369) stops no call.
5. The engine finds a mode by comparing a field with a literal (engine.py:882-884). `quantities.py` passes the names of two modes as literals (lines 798 and 841) and keeps `MEASUREMENTS` (line 67) as a third list of the same two functions.
6. `networks_of` (modes.py:265-293) contains the cost of `dimensionality()` with the names of three of its settings. The module branches on the name of an analysis in four places (modes.py:178, 188, 279, 292).
7. Four messages can be reached by no public call: "A third stream W was given" (engine.py:997), "needs a third stream W" (engine.py:1185), "A call without y_data" (engine.py:1187) and the refusal of a grid key that is a setting of a mode (validation.py:392-398). `_named` or the rule on names stops each case first. Two of the messages name `W` and `y_data`, words that no call writes.
8. One thing has four words. The package has "mode" in 243 lines of 27 files, "analysis" in 190 lines of 29 files, "measurement" in 31 lines of 8 files and "procedure" in 20 lines of 6 files. `reference/INTERNALS.md:18` says "Inside the package a procedure is called a mode". The pages that a user reads say "mode" 16 times (F-12).

**Rule.** Ruling G-01 settles the word and the table. The table below shows the three forms that the audit had put to the owner. Form a is the ruling.

| | The table | The record of a call | The pages |
|---|---|---|---|
| a. "analysis" | one table `ANALYSES`. An entry has the fields of a `Mode` and of an `Accepts` | `Call.analysis` | "analysis" for the estimate, the pairs, `dimensionality()` and `coding_precision()` |
| b. "mode" inside only | `MODES` takes the fields of `Accepts` | `Call.mode` | "mode" leaves the user pages |
| c. as today | two tables | `Call.mode` | "mode" stays in `USING.md` |

The audit suggests a. `USING.md` already has the heading "What each analysis accepts", and "mode" is the word that the owner removed. "Measurement" can stay as the word for the two functions that return no MI value, because the docstrings and the changelog introduce it. "Procedure" then goes. The plan itself uses the word of option a. Its part "The model behind the library" says "The analysis says what is done with the estimator", and the decision of 3 Dec 2026 removed `mode`.

**Change.** The package has one table. The items 2 to 7 go with the second table. The word of the decision replaces the three others in the names, the docstrings and the comments.

**Tests.** `tests/test_mode_registry.py` follows. F-18 repairs two of its tests that miss cases.

**Pages.** The table of `reference/USING.md` (lines 727-731) and `reference/INTERNALS.md` (lines 18-25, 37, 71, 112, 232) follow.

**Numbers.** No number changes.

**Done when.** With option a, `grep -rn -i -w -E "modes?|procedures?" neural_mi --include="*.py"` prints only the lines that mean something else, such as the `mode=` of a numpy function or of a scheduler.

**As executed.** The step leaves out the clause of ruling G-01 that removes `Mode` and `MODES` and renames `analysis/modes.py`. Item 2 of E-14 keeps the three names ("Keep `Mode` and `MODES` in `analysis/modes.py`"). Point 7 of "What waits for the owner" holds the clause. The rest of the ruling and of the step is done. `analysis/modes.py` has one table, `MODES`. An entry holds the requests `several_terms`, `repeats`, `rigorous`, `permutation` and `embeddings`, each True or the reason of its refusal (item 1). `Mode.analysis`, `Accepts` and `ANALYSES` are gone. The entry `precision` is `coding_precision`. The entries follow the order of the table of `reference/USING.md`, so `MEASUREMENTS` keeps its order. `_WORKERS` is gone. The three filters of `n_workers` went with it (item 2). `resolve_call` keeps the settings of the correction (`Rigorous.settings()`) apart from those of the analysis. The filters of `'rigorous'` and of `RIGOROUS_SETTINGS` are gone. `networks_of` takes `rigorous` and `both_directions` as arguments (item 3). `groups_by_axis` is gone from the entries, from the view and from the two branches of `Results` (item 4). The fields `grid` and `custom_split` went with the table of the requests. `refusal` answers `'custom_split'` as accepted by every analysis before it reads the context of the call. `_check_grid` no longer asks for the request `grid`. The engine takes the analysis of a measurement from the name of its function (`function in MODES`), the pairs from `pairwise` and the estimate otherwise. `run()` lost `_procedure`. `MEASUREMENTS` is read from the table (item 5). `dimensionality.networks_per_estimate` counts the networks of one estimate of `dimensionality()`. `view_of` and `networks_of` read the fields `pairs_of_channels` and `networks` in place of a name (item 6). The four messages of item 7 are gone. Each was tried through a public call before the change. `mi(x)`, `conditional_mi(x, y, given=None)`, `transfer_entropy(x, y, given=w)` and `dimensionality(x, sweep_grid={'n_restarts': [2, 3]})` stop at the check of the public function or at the rule on names. The entry of the warning on `reference/MESSAGES.md` is gone. The field of a call without Y went with its refusal, because nothing else read it. The table of `reference/USING.md` loses the columns of a grid, of a call without Y and of custom split indices. The paragraph above the table says that every analysis accepts a grid and custom split indices and how a call without a second signal runs. The word "analysis" replaces "mode" and "procedure" in the names, the docstrings and the comments (item 8). The renamed names are `Call.analysis`, `Call.analysis_settings`, `analysis_settings`, `dimensionality.analysis_defaults` and the parameters of `engine.py`, `validation.py`, `permutation.py` and `modes.py`. The search of **Done when** prints the lines that mean something else and the lines of `Mode`, `MODES` and the module `modes`. The pages that G-01 names and `reference/TESTING.md` follow. `tests/test_mode_registry.py` keeps its name, as the table that it tests does. The 28 test functions that said "mode" or "procedure" for an analysis or for an earlier mode have names with "analysis" or with the name of a function. Item 4 of F-17 lists them as the names that follow F-07. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 127 failures before and after. `established/separate_audit_reproductions.py`, `established/moved_rows_of_every_path.py`, `established/rows_of_every_path.py`, `established/label_readers_after_the_third_round.py`, `established/labels_beside_their_samples.py` and `established/audit_reproductions.py` print what they printed before. `python -m pytest -m "not slow"` gives 3349 passed and 2 skipped. Six cases went with what they checked: the four cases of `n_workers` as a declared setting of an analysis in `tests/test_settings_are_read.py`, the case of a call without Y in `tests/test_mode_registry.py` and the entry of the deleted warning in `tests/test_docs_drift.py`. The snapshot does not change.

### F-08 The registry names a quantity as its function does

**Why.** `QUANTITIES` (analysis/quantity.py) has twelve keys. Nine equal the name of their function. The other three are `conditional`, `interaction` and `transfer_entropy_reverse`. The functions of the first two are `conditional_mi` and `interaction_information`, and `conditional_transfer_entropy` has no entry of its own. The owner decided that a setting has one name everywhere, and A-07 says that a result names its quantity. The script shows what follows for a quantity.

| Function | `settings['quantity']` | `view['quantity']['name']` | `repr(result)` starts with |
|---|---|---|---|
| `conditional_mi` | `'conditional_mi'` | `'conditional'` | `Results(conditional_mi(), symbol='I(X;Y\|W)'` |
| `interaction_information` | `'interaction_information'` | `'interaction'` | `Results(interaction_information(), symbol='II'` |
| `conditional_transfer_entropy` | `'conditional_transfer_entropy'` | `'transfer_entropy'` | `Results(conditional_transfer_entropy(), symbol='TE(source→target)'` |
| `transfer_entropy` | `'transfer_entropy'` | `'transfer_entropy'` | `Results(transfer_entropy(), symbol='TE(source→target)'` |

1. Three functions overwrite `result.settings['quantity']` after the engine returns (quantities.py:324, 553, 579). `interaction_information` passes its quantity as a bare string (quantities.py:577) where the eleven other functions of a quantity pass `Quantity(...)`.
2. A result of `conditional_transfer_entropy` has the symbol, the summary line and the title of the figure ("Transfer entropy") of the plain quantity. Nothing in them says that the value is given W.
3. Messages name the kind and not the function of the call. `nmi.conditional_transfer_entropy(source=x, target=y, given=w, history_window=0)` stops with "history_window must be >= 1 for transfer_entropy(), got 0." The places are quantity.py:148, 151, 156 and engine.py:312, 1228. `Call.function` is the name of the function.
4. A saved network is named after the kind (`resolve_model_path`, engine.py:1028).
5. Facts of a quantity are written outside the registry.
   - `transforms.RATE_QUANTITIES` (transforms.py:41) is a tuple of names in layer 1. It lists `conditional_transfer_entropy`, a name that no kind has. It lacks `transfer_entropy_reverse`. `QuantityKind.rate` (quantity.py:109-112) reads the tuple, and nothing calls it. `estimate.py:645` repeats the test. The warning at transforms.py:383 prints the tuple.
   - `quantities.DIRECTED` (quantities.py:58) lists four functions. `QuantityKind.signals` is `_DIRECTED` (quantity.py:246) for the same quantities. `pairwise.pair_keys` tests `kind.signals[0] == 'source'`, and engine.py:108 and pairwise.py:186 test `kind.reverse is None`.
   - `estimate.py:530` writes `details[config_id]['n_samples']` for transfer entropy without the correction and for no other quantity over time. With `rigorous` the key is missing. `reference/USING.md:220` documents the key without these limits, and only `tests/test_transfer.py:83` reads it.
6. Seven kinds have their name in snake case as their `label`, for example `'directed_information_rate'`. Five have a written label (`'MI'`, `'Conditional MI'`, `'Interaction information'`, `'TE(source→target)'` and `'TE(target→source)'`). The label is the subject of warnings, as in "directed_information_rate has an error-amplification factor of 10.3x" (tutorial 03).
7. After the overwrite `settings['quantity']` always equals `settings['function']`. The two measurements have no `quantity`. `summary()` prints a row `quantity` that repeats its header.
8. The names of the views keep earlier words. Every plain estimate has `view['summary'] = 'sweep'` (modes.py:98).

**Rule.** Ruling G-02 settles the names: the key of a quantity is the name of its function.

**Change.** The step makes the items above and the ruling G-02.

**Tests.** `settings['quantity']` equals `view['quantity']['name']` for the fourteen functions. A message of `conditional_transfer_entropy` names `conditional_transfer_entropy()`.

**Pages.** The recipe for a quantity of `reference/INTERNALS.md` and `reference/USING.md:220` follow.

**Numbers.** No estimate changes. The names of saved networks and `view['quantity']['name']` change for three functions.

**Done when.** The lines of the script that start with F-08 give one name in each row.

**As executed.** The step leaves out the clause of ruling G-02 that point 7 of "What waits for the owner" holds: that a message names a quantity by the name of its function and that the conditional transfer entropy gets entries of its own. The paragraph "As executed" of E-03 stands until the owner answers ("`label` is the name of the quantity in messages", and `conditional_transfer_entropy` computes the kind `transfer_entropy`). Items 2, 3 and 6 rest on the clause and wait with it. Item 5 rests on it in part. `transforms.RATE_QUANTITIES` and `quantities.DIRECTED` list the function `conditional_transfer_entropy`. That function has no entry of its own without the clause. A field of an entry can therefore not give these lists yet. Both stay. The rest of the ruling and of the step is done. The keys of `QUANTITIES` are `conditional_mi` and `interaction_information`. `interaction_information` passes `Quantity('interaction_information')`. The three overwrites of `quantities.py` are gone (item 1). `engine._params_of` records the parameters of a named quantity without the key `quantity`, because `function` holds the same string (the second table of "The check of the rulings against the written rules"). `Results.summary` lost the row `quantity` (item 7). `resolve_call` names a saved network after the function of the call (item 4). The condition of `estimate.produce_estimates` on `details[config_id]['n_samples']` is the field `QuantityKind.reports_n_samples`, True for transfer entropy (item 5). `reference/USING.md` says that the key is given without the rigorous correction. The summary of an estimate is `training`, the name of its figure, as for the four other entries with a summary of their own (item 8). The function behind it is `_summary_training`. The recipe for a quantity in `reference/INTERNALS.md` says that the key of a quantity is the name of its function. The sentence of `reference/USING.md` on the row `quantity` now says that the heading of the summary names the function. `tests/test_quantities.py` has a new test of 11 cases. Each function of a quantity but `conditional_transfer_entropy` gives a result whose function names the quantity of its view, without the key `quantity`. A spec of `custom_quantity` without a group C is a single MI estimate, so its case has a group C. All 11 cases fail on the code before the step. The tests that named the two keys, read `settings['quantity']`, printed the row or expected the summary `sweep` follow. The lines of `established/audit_reproductions.py` that start with F-08 give one name in the rows of `conditional_mi`, `interaction_information` and `transfer_entropy`. The row of `conditional_transfer_entropy` gives the function and the quantity `transfer_entropy`. That row waits with the clause. `settings['quantity']` is None in every row. Every other line of the script and the five other scripts print what they printed before. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 127 failures before and after. `python -m pytest -m "not slow"` gives 3360 passed and 2 skipped. The snapshot does not change.

---

## Dead code, second copies and misplaced code

### F-09 Delete what no public call reaches

**Why.** Phase X deleted the code that nothing reaches. The moves of Part 2 left new code of this kind. Each name below has no caller in `neural_mi/`. The audit confirmed the items 1 to 7 and 13 with a search over `neural_mi/` and `tests/`. The items 8 to 12 are read. The functions of the items 1 to 6 have 120 lines.

1. `estimate.estimate_terms` (analysis/estimate.py:160) has no caller in the package. `estimates()` (estimate.py:244-278) makes the same three calls (`term_tasks`, `run_tasks`, `results_by_term`) and writes the same log line (estimate.py:170 and 269-270). Only tests call `estimate_terms`: `tests/test_combining_terms.py:192`, `tests/test_interaction.py:152` and `:161`, `tests/test_conditional.py:109` and `tests/test_sweep.py:107`. `reference/INTERNALS.md` names it in the lines 22, 108 and 141 as the function that trains the terms of a repeat.
2. `ladder.ladder` (analysis/ladder.py:657) has no caller in the package. `estimates()` repeats its steps with another log line (ladder.py:677, estimate.py:267). Only `tests/test_rigorous_diagnostics.py:208` calls it, and that test replaces `run_tasks` of the module, so it does not run what a call runs. The docstring of the module names the function (ladder.py:6).
3. `quantity.combined_spread` (analysis/quantity.py:488) has no caller in the package. The entry `per_run` of `combine_terms` exists for it (quantity.py:608-610, 655). Only `tests/test_quantities.py:524-552` and `tests/test_combining_terms.py:184` and `:195` call it.
4. `lag._shift_data` (analysis/lag.py:18) has no caller in the package. Only `tests/test_utils.py` calls it (lines 10 and 298-370). Its name stands in a `ValueError` beside `y_processor_type` (lag.py:56-62). `_lag_in_samples` is called once, with the kind of a stream that is no spike stream, so the error cannot be raised.
5. Five names have no caller at all: `estimate._plan_of` (estimate.py:548), `estimate._deferred_window_count` (estimate.py:664, with four imports that only it uses), `lag._n_items` (lag.py:120), `quantities._is_sweep` (quantities.py:234) and `MissingRows.with_rows` (data/offsets.py:58).
6. `rows.window_rows` (data/rows.py:63) has no caller in the package. One test calls it (`tests/test_rows.py:307`).
7. No code reads `defaults.CURVE_SETTINGS` (defaults.py:287). A docstring names it (trainer.py:439), and `tests/test_epoch_rule.py:216` and `:221` read it.
8. `neural_mi/analysis/__init__.py` exports `run_dimensionality_analysis` and `run_precision_analysis`. Nothing imports them from the package. The import of any module of `analysis` in layer 3 runs this file first and loads two modules of layer 4. `tests/test_layers.py` maps an import to the submodule and cannot see this one. The docstring of the file says "analysis workflows". `neural_mi/training/__init__.py` exports `Trainer` in the same way.
9. `results.py:578` raises `NotImplementedError` for a result without a figure. Only a result that a test builds by hand reaches the line. `tests/results_factory.py:24` builds a result for a mode that the registry does not have, and `tests/test_results.py:50` and `:81` use the modes `'unknown_mode'` and `'sweep'`.
10. The check of the settings refuses an encoder name that is not in lower case, as in `Model(encoder='MLP')`. Nine calls of `.lower()` on the name remain and change nothing: factory.py:40, 276, 285, decoders.py:568, task.py:224, validation.py:471, dimensionality.py:279 and engine.py:529, 1128.
11. Four branches cannot be reached, because a check before them stops the case.
    - `neural_mi/models/factory.py:540` raises "Unknown critic". The check of the settings refuses the name first.
    - `neural_mi/transforms.py:298` and `neural_mi/data/check.py:43` read a `Preprocessing` that is a dictionary. `check_form` refuses a dictionary.
    - `grid_keys('run')` (places.py:61, 77) and `function or 'mi'` (validation.py:404) serve a call of the engine without a function. Every public call names its function.
    - `neural_mi/models/io.py:214` logs "Loaded new-format model" inside an `if`. The loader knows one format.
12. Nothing reads the arguments and the attributes of this item. The three critics store `embedding_dim` and take `**kwargs` (critics.py:295-299, 341-346, 415-418). `gaussian_mi` and `gaussian_cmi` take a `seed` that they ignore, with the default `None` (gaussian.py:87, 104), where `ksg_mi` has the default 0 (ksg.py:199). `plot_sweep_curve` takes `true_value` and `estimated_values` (visualize/plot.py:88-89). `messages.setup_logger` takes `name` (messages.py:22). `config._non_none` takes `rename` (config.py:41). `embeddings._BaseMLP` (embeddings.py:208) is an empty class with one subclass. A saved network stores five settings of the decoders that the loader does not read (task.py:37-39). The comment at factory.py:49-51 says that the list that is saved and the list that is read cannot differ.
13. No public call can set the option `custom_smoothing_fn` of the trainer (trainer.py:315, 355, 415, 516, 554, 643). `task.py:434` reads it with `params.get('custom_smoothing_fn')`. No group, no entry of the schema and no argument sets it. `nmi.mi(x, y, custom_smoothing_fn=f)` stops with "mi() takes no `custom_smoothing_fn`". The tests pass it to the trainer (`tests/test_trainer.py:101`, `:312`, `tests/test_best_epoch.py:44`, `:67`, `:115`).

**Decided.** The owner decided on 10 Dec 2026 that the option of item 13 stays and becomes a setting of `nmi.Evaluation`. Item 13 is therefore no deletion. F-31 makes the setting.

**Change.** Delete each item. A test of a deleted function moves to the function that a call runs (`estimates` for the items 1 and 2), or it goes with the function.

**Pages.** `reference/INTERNALS.md`, lines 22, 108 and 141, name `estimates`.

**Done when.** The search below prints nothing.

```bash
grep -rn -w -E "estimate_terms|combined_spread|_shift_data|_plan_of|_deferred_window_count|_n_items|_is_sweep|with_rows|window_rows|CURVE_SETTINGS|custom_smoothing_fn" neural_mi tests reference
```

**As executed.** Two names of item 5 were gone already. F-05 deleted `estimate._deferred_window_count`. F-06 deleted `estimate._plan_of`. Item 13 is no deletion, as the owner decided, so the search of **Done when** prints the lines of `custom_smoothing_fn` until F-31. The rest of the step is done. `estimate.estimate_terms` and `ladder.ladder` are gone (items 1 and 2). The docstrings of `estimate.py`, `ladder.py` and `quantity.combine_results` and the lines 22, 108 and 141 of `reference/INTERNALS.md` name `estimates`. `quantity.combined_spread` is gone with the entry `per_run` of `combine_terms` (item 3). `lag._shift_data` is gone. `_lag_in_samples` lost the error that its one caller cannot reach (item 4). `lag._n_items`, `quantities._is_sweep` and `MissingRows.with_rows` are gone (item 5). So are `rows.window_rows` (item 6) and `defaults.CURVE_SETTINGS` with its name in the docstring of the trainer (item 7). `neural_mi/analysis/__init__.py` and `neural_mi/training/__init__.py` keep a docstring and import nothing (item 8). `Results.plot()` lost the refusal of a result without a figure (item 9). The nine calls of `.lower()` are gone (item 10). `nmi.mi(x, y, model=nmi.Model(encoder='MLP'))` stops with "encoder='MLP' is no encoder" before and after. The four branches of item 11 are gone. `places.grid_only` takes the union of the keys of the grids of every function, so the keys that only a grid takes are the same as before. Of item 12, the three critics lost `embedding_dim` and `**kwargs`. `build_critic` no longer passes `embedding_dim` to them. `plot_sweep_curve` lost `true_value` and `estimated_values` with the lines that drew them. `setup_logger` lost `name`. `config._non_none` lost `rename`. `MLP` derives from `BaseEncoder`. A saved network carries `ARCHITECTURE_KEYS` and no longer the six settings of the decoders, because the loader reads none of them. `gaussian_mi` and `gaussian_cmi` keep `seed`, because the task passes it to every estimator that trains no network. Its default is 0, as for `ksg_mi`, so the three estimators have one form. The tests of items 1, 2 and 4 call the functions that a call runs: `estimates` through `estimates_of` of `tests/plan_factory.py`, and `lag._shift_streams`. The tests of the ladder patch the runner of `estimate.py`. The helper `_plan_of` of `tests/test_plan.py` is `_grid_plan`. A test of `tests/test_rows.py` builds its `RowGeometry` itself. Seven cases went with what they tested: the five cases of `combined_spread`, the refusal of a result without a figure and the case of `_BaseMLP` in `tests/test_schema_defaults.py`. The assertions on `per_run` and on `CURVE_SETTINGS` went as well. The search of **Done when** prints the 13 lines of `custom_smoothing_fn` and nothing else. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 127 failures before and after. The six scripts of the audit print what they printed before. `python -m pytest -m "not slow"` gives 3353 passed and 2 skipped. The snapshot does not change.

### F-10 One home for what is written twice

**Why.** Principle 1 asks that each concept is defined in one place. The items below are written in two places or more. The audit ran the items 1, 4 and 18 in part. The other items are read. Rule 6 of `README.md` applies: read the lines before the edit.

*Defaults.*

1. The shared arguments have their defaults in `quantities.SHARED` (quantities.py:79-98). `engine.run` repeats them (engine.py:627-649). Seven of them are no `None`: `rigorous`, `permutation`, `n_repeats`, `equalize_rows`, `n_workers`, `warn_networks_above` and `show_progress`. `engine.resolve_call` repeats `n_repeats` and `equalize_rows` and gives `lag` the default `None`, where the functions give 0 (engine.py:858-865). `tests/test_schema_defaults.py` exempts `engine.run` as a signature "for the person who calls it", and the package no longer exports the function. `_named` applies every default before it calls the engine (quantities.py:222), so the engine can take its arguments without defaults.
2. The settings of the two measurements have their defaults in the signature and in `MODES` (11 for `dimensionality`, 4 for `coding_precision`). A test ties the two (`tests/test_mode_registry.py`, `test_the_function_of_a_procedure_takes_its_settings_with_their_defaults`). Four minimums of `dimensionality` are declared in `MODES` (modes.py:120-129) and checked again in `check_dimensionality_settings` (dimensionality.py:793-804), with another form of message. `mode_defaults` writes `'hybrid'`, 500 and 50 as literals (dimensionality.py:446-455), where `Mode.critic` is `'hybrid'` (modes.py:146). `mode_defaults` runs twice for one call. The engine calls it through `spec.overrides` (engine.py:1104), and the producer calls it again (dimensionality.py:554).

*Checks.*

3. `validation._check_value` (validation.py:773-782) repeats the check of the type and of the minimum from `_validate_base` (validation.py:235-252). It leaves out the maximum and the allowed values.
4. Four bounds have two homes with two values. `batch_size` has the minimum 1 in the schema (defaults.py:16), and the trainer refuses a value below 2 (trainer.py:73), so `Training(batch_size=1)` passes the check and stops in the trainer. `warn_networks_above` is checked in the schema and in engine.py:946. `min_shift_fraction` has the minimum 0.0 in the schema and the bound "below 0.5" in permutation.py:269. `plateau_fraction` has the minimum 0.0 in `MODES` and the range (0, 1] in dimensionality.py:800.
5. Nine lists of allowed values are in `ALLOWED_VALUES` (validation.py:64). Three more are checked in their own modules: `epoch_selection_method` in the trainer, `shuffle_method` in permutation.py:263 with its list in defaults.py:375, and `chunk_method` in ladder.py:732 with its list in ladder.py:535. `decoder_output_activation_x` (decoders.py:54) and `pooling_method` (embeddings.py:389) are checked when a network is built. F-20 moves these checks before any work.
6. The check of the correction runs in validation.py:277, and the check of the permutation test runs in engine.py:950. `check_rigorous_settings` (ladder.py:717-732) does not read the declared minimum of `max_failed_fraction` (defaults.py:354). permutation.py:292 writes the literal `'_model_labels'` where `models.io.MODEL_LABELS` is the key.

*Names of a table that are written again.*

7. *The critics.* `_library_critic` branches on the three names (factory.py:244, 312, 523-540). Four places compare the name of a critic with a literal, where the classes of `CRITICS` declare `has_mlp_head` and `embeds_each_side`. Three of them compare with `'hybrid'` (validation.py:696, engine.py:547, dimensionality.py:447), and dimensionality.py:547 compares with `'separable'`. engine.py:906 names "('infonce' or 'smile')" by hand. The docstring of `config.Estimator` lists the options of each estimator by hand (config.py:231-234), and a comment does so again (defaults.py:77).
8. `spectrum._whiten` chooses `Standardize` or `ZCA` in an `if` chain (spectrum.py:24-32), where `transforms.CHANNEL_TRANSFORMS` maps the names to the classes (transforms.py:273). The names of the schedulers are a tuple (optim.py:19), an `if` chain (optim.py:96-122) and a list in the text of the error.
9. Two names mean two things. `places.ESTIMATORS` maps a name to its options, and `estimators.ESTIMATORS` maps a name to its record. `config.SIGNALS` maps a kind to its class (config.py:484), and `quantities.SIGNALS` is a tuple of argument names (quantities.py:62). `places.refuse` returns a `TypeError` (places.py:173), and `modes.refuse` raises a `ValueError` (modes.py:308). `ladder._per_gamma` returns a text (ladder.py:217), and `estimate._per_gamma` returns diagnostics (estimate.py:381).

*Rules that are written again.*

10. *The pairs of a call.* `engine._n_pairs` (engine.py:99-109) counts what `pairwise.pair_plans` (pairwise.py:84, 92-93) and `pairwise._offset_pairs` (pairwise.py:126-127) enumerate. `engine._n_channels` (engine.py:90) and `pairwise._n_channels_of` (pairwise.py:45) count the channels of a stream.
11. *How an encoder scales a stream.* `_estimate` decides it (engine.py:1145). `task._scale_inputs` decides it again from the plan (task.py:318). `factory._encoders_scale` (factory.py:548) and `processors.side_scaling` (data/processors/__init__.py:187-191) each have a fallback. `estimate._offset_series` computes a fifth form (estimate.py:646). `encoders_scale` and `_encoders_scale` of `models/factory.py` differ by an underscore.
12. The plan of a call is built from the same pieces in `engine._estimate` (engine.py:1177-1195), in `estimate.pair_plan` (estimate.py:59-71) and in `estimate.offsets_plan`.
13. *The rows of a plain and of a rigorous estimate.* `_difference_rows` (estimate.py:480-487) and `_ladder_estimates` with `_fit_row`, `_reverse_fit_row` and `_floor_fit` (estimate.py:344-356, 389-422) each write `estimate`, `estimate_reverse`, the directionality index and the floor at zero. The plain floor of `estimate_reverse` (estimate.py:485) does not read `QUANTITIES[kind.reverse].signed`, and the rigorous one does (estimate.py:405). Repeats are aggregated in `assemble.aggregate`, in `_mean_with_value` (estimate.py:498-501) and in `_rigorous_produced` (estimate.py:425-438).
14. *Two dictionaries.* The share of the windows that are kept is built in estimate.py:329 and in task.py:135. The estimate of one network, 0 when its held-out curve is all negative, is written in assemble.py:98 and in dimensionality.py:865. `single_network_rows` has a parameter `axis` for the second caller, and the second caller does not use the function.
15. The keys of a fit are listed in `_FIT_KEYS` and `_PER_GAMMA_KEYS` (estimate.py:198-204, 378) and again in four dictionaries of `ladder.py` (lines 211-214, 329-335, 418-450 and 523-526). `_unfittable_ladder` lacks the three `curvature` keys of the list.
16. *The split of `dimensionality()`.* `_get_or_create_shared_split` (dimensionality.py:113-140) writes the choice of `training/split.split_rows` (split.py:225-256) again: the given indices, the random split with its warning and the blocked split with the geometry of the rows. It leaves out one step. `split_rows` widens the span of a row by one step when the rows move each epoch. The warning of `dimensionality()` can therefore differ from the warning of the trainer for the same rows.
17. *Y follows X where its own setting is unset.* `build_critic` (factory.py:284-297), `task._decoders` (task.py:367-374), validation.py:480-482 and engine.py:527-545 each write the rule. The factory tests `is None`. task.py:367-374 tests with `or`, so an empty list `hidden_dim_y=[]` counts as unset for the decoder and as set for the encoder.
18. *Nats and bits.* `NATS_TO_BITS if to_bits else 1.0` is written in estimate.py:383 and 468, in precision.py:352, in dimensionality.py:850 and inside `units.mi_report_units` (units.py:51). estimate.py:414 builds the name of the unit again. precision.py:353-358 multiplies three values by hand beside the `convert_record` of its rows. The docstring of `units.py` says that the module is the one place that writes the conversion.
19. *A duration as a number of samples.* `samples_in` (data/grid.py:17) is the rule for a window. A lag is converted by `int(round(lag * sample_rate))` (lag.py:64, and again for a log line in engine.py:485), a shift in shifters.py:216, the slot of a label in categorical.py:198, a reach in offsets.py:545 and the blocks of a shuffle in permutation.py:97. Some differ from a window on purpose, because a lag is a point and no stretch. `data/grid.py` says nothing about them. The reach uses a tolerance of 1e-9, where `samples_in` uses a hundredth of a sample.
20. *The data layer.*
    - The extent of a spike population is computed in check.py:22-37, in spikes.py:157-178 and in binned.py:48-53. The three differ for a signal without a spike. The docstring of the first names a class `SpikeDataset` that does not exist.
    - The test "its processor builds the rows of this stream" stands in the same words in transforms.py:392 and in check.py:146. Four predicates ask whether data are a list of spike trains (plan.py:123, plan.py:252-256, arrays.py:31, permutation.py:50).
    - The pause that counts as one missing sample, 1.5 periods, is the constant `_ONE_MISSING` (continuous.py:16) and a literal in data/grid.py:58, data/grid.py:254, plan.py:756 and the text of a warning (plan.py:772-785). The default of `gap_factor` has the same value (defaults.py:324).
    - Three literals stand beside a default of the schema: 0.5 in plan.py:971, `'majority_vote'` in shifters.py:238 and the two literals of F-05 in precision.py:39-57.
    - `create._moved` (create.py:30) has the body of `arrays.placed` (arrays.py:77). task.py:191 repeats the rule of `arrays.storage_device` for `'auto'`. A sample rate and a bin size are checked for their sign in plan.py:107-110 and again in plan.py:116-120. The corruption method is checked in corruption.py:53 and in precision.py:169.
    - The four dataset classes end their constructors with the same branch for the window manager and repeat `__getitem__`. The two spike classes repeat the sorting, the extent and the validity code. The continuous and the categorical class have the same `_compute_max_samples_per_window`.
21. *Two names for the builder of rows by offset.* `build_rows` (offsets.py:461) calls `build_offset_arrays` (offsets.py:257) and adds the geometry. The docstring of each calls its function the one builder. `neural_mi.data` exports the first, and `reference/INTERNALS.md` names the second.
22. *`config.py`.* The decorators `_group` (lines 53-75) and `_signal` (lines 364-386) differ in two arguments. Eight classes define the same `settings()` (lines 135, 164, 202, 218, 282, 313, 339, 355).
23. Five refusals have the same text in two places: pairwise.py:89 and 129, create.py:168 and engine.py:456, create.py:164 and engine.py:444, decoders.py:415 and embeddings.py:779, embeddings.py:397 and 951.
24. Three flags say whether the process is a worker: `mp.parent_process()` in runner.py:192, `parallel.in_worker` (parallel.py:67-83) and `repeats._in_worker` (repeats.py:28).
25. `devices.py` is the home of the device and has one line. The rules on the kinds of device stand in `runner.accelerator` (runner.py:180-186), `trainer._synchronize` (trainer.py:44-49), `task._free_memory` (task.py:519-531) and `arrays.storage_device` (arrays.py:67-74).
26. *The networks.* Four encoder classes and validation.py:463-468 turn `hidden_dim` into a list of widths (embeddings.py:308, 400, 707, 954). `decoders._init_weights` (decoders.py:84-89) repeats `embeddings._xavier` (embeddings.py:190-205). The hybrid and the concat critic repeat the loop that scores pairs in chunks (critics.py:373-387, 443-460).
27. *The trainer.* It reads four settings twice (trainer.py:455-468 and 638-642). Its split uses `np.random.RandomState` (trainer.py:473, as dimensionality.py:131 does), where `seeds.generator` returns a NumPy `Generator`. The modulo by 2**31 after `network_seed` changes nothing (trainer.py:473, 511, seeds.py:20). task.py:275 counts the training rows as `int(n * train_fraction)`, where `held_out_rows` gives the count of the split. For 90 rows and a fraction of 0.7 the two give 62 and 63. The count is used for the timing of the device only.
28. *The constructors of the classes of one family.* `established/package_shape.py` finds 19 runs of five identical lines of code that stand in more than one place. In `models/decoders.py` the eight decoder classes repeat the parameters of their constructor and the lines that store them, 14 runs in all (for example decoders.py:113, :208, :244 and :285), although they share the base class `BaseDecoder`. The four processors end their constructors with the same lines (processors/binned.py:37, categorical.py:150, continuous.py:195 and spikes.py:104). The two convolutional encoders end theirs with the same lines as well (embeddings.py:420 and :972).

**Change.** For each item, keep one home and let the other place read it. Do the items of one file in one commit.

**Numbers.** No estimate changes. Item 16 can change which warning a call of `dimensionality()` gives. Item 17 can change the decoder of Y for `hidden_dim_y=[]`.

**Done when.** Each item has one home. For item 1, `inspect.signature(engine.run)` has no default that `SHARED` gives.

### F-11 Code in the module of its job

**Why.** The moves of phase L put each module in its layer. Some code sits in a module whose stated job is another one. Each item is a move. The layer test guards it. The owner may leave these items for later.

1. The report on the rows of a call has about 175 lines in `analysis/estimate.py` (lines 654-829: `_listed`, `_held_out_count`, `_report_rows`, `_warn_small_sample`, `_warn_if_shift_windows_dead`). E-14 moved it there from `data/check.py`, so that no import points upward. Its layer is right. Two things remain. The docstring of the module and the line of `reference/INTERNALS.md` for `estimate.py` do not name it. The engine calls two of its functions through names with an underscore (engine.py:1215, 1218). A module of its own in layer 3 with public names would say what it is.
2. `engine.py:502-612` contains `_warn_depths_beside_a_list` and `_announce_loss` with their two tuples of settings. They are messages about settings, about 110 lines. L-08 moved the checks of the settings to `validation.py`.
3. `data/rows.py` is described as "how the rows of a call lie in time". It also contains the two warnings of the split (lines 151-200). Their callers are `training/split.py` and `analysis/dimensionality.py`. It contains `Roles` and `pack` as well (lines 205-218). These two say which streams a term reads.
4. `data/plan.py` has about 1000 lines. About 230 of them build the messages about dropped windows (lines 770-1002), and about 140 check the records of the signals (lines 116-259).
5. `data/offsets.py:217-255` contains `validate_stride` and `validate_window`, the checks of two arguments of the public functions. `data/check.py:40-55` checks the values of the settings of `Preprocessing`. `data/grid.py:244-282` contains two refusals about streams under a docstring about `samples_in`.
6. `transforms.py` contains `constant_channels` and `CONSTANT_SHARE` (lines 77-85) for the data check, and `RATE_QUANTITIES` (F-08).
7. `models/factory.py:543-551`, `_encoders_scale`, says which streams the data check counts as scaled. Its callers are the engine and the report on the rows. `build_critic` does not call it.
8. 51 imports take a name with an underscore from another module. The engine has 11 of them, `estimate.py` 5 and `modes.py`, `parallel.py`, `results.py` and `validation.py` 4 each. A name that another module imports is public in fact. The search below lists the 35 of them that stand on one line. The others stand in imports over several lines.

```bash
grep -rn -E "^from [a-z_.]+ import .*\b_[a-z]" neural_mi --include="*.py"
```

**Change.** Move each block to the module of its job, or give the module a docstring that names the block. Give a name that another module imports no underscore.

**Numbers.** No number changes.

**Done when.** The docstring of each module of the list names what the module contains.

---

## What a user reads

### F-12 The pages say what the library does

**Why.** Rule 4 of `README.md` says that the pages follow the code. `tests/test_docs_drift.py` did not catch the lines below. Its test of the names accepts a name that exists anywhere in the package, and each earlier name below still exists inside the package as a parameter or a variable (`mode`, `gap_fraction`, `y_data`, `params`, `run`, `logger`). F-18 repairs the test. The audit ran or read each item. The items marked "read" come from a reader.

*Statements that the code does not do.*

1. `reference/USING.md:666` says "so a test with fewer than 100 trials warns". `Permutation(warn_permutations_below=...)` is 20. In the script, 10 permutations warn and 50 do not.
2. `reference/USING.md:129` says "`nmi.extract_embeddings(path, x, y)` embeds new data with a saved network and windows them the way the training data were windowed." The function cuts no window. On the arrays of a call with `window_size=3` it stops with "addmm: mat1 and mat2 shapes cannot be multiplied (300x2 and 6x8)". **Older.** The sentence stands in the pages of Part 1.
3. `reference/ANATOMY.md:109` says "In a library result, the two curves are `train_mi_history` and `test_mi_history`." A result of a default call has no `train_mi_history`. `Output(track_train_mi=True)` adds it.
4. `reference/USING.md:220` gives `details[config_id]['n_samples']` for conditional transfer entropy without its limits (F-08, item 5).
5. `reference/USING.md:283` says that `build_offset_arrays` "returns the arrays themselves". It returns four values: the three arrays and the number of rows.
6. The block of the custom critic (`reference/USING.md:893-935`) calls `torch.nn.Linear` and `torch.tensor`, and the block above it imports only `torch.nn as nn`. With `import torch` added, the block gave an estimate in the run of a reader.
7. `reference/MESSAGES.md:108` says "The log shows each failure." Each failure of a permutation trial is a Python warning (permutation.py:247). The rule on repeated messages shows the first one and counts the rest.
8. `reference/MESSAGES.md` says at its start that the informational messages are listed at the end. A reader matched the 62 `logger.info` calls with the headings by the rule of the test, and 39 have no heading (read).
9. `reference/TESTING.md:34` says "on Python 3.11 and 3.12". `tests.yml` runs 3.13 as well.
10. `reference/USING.md:1007` names `GPU_WORTH_SECONDS` and `GPU_MARGIN` among settings and says where they are set. They are constants of `analysis/runner.py`, and no argument sets them. The page can say so.

*Earlier names.*

11. `reference/USING.md:74` says `params['config_keys']` and `params['axis_keys']`. A result has `settings`.
12. `reference/USING.md:668` and `reference/PARAMETERS.md:34` say "`pairwise` without `y_data`". The argument is `y`.
13. `reference/PARAMETERS.md:97` says "With `encoding='full_trajectory'`". The setting is `encoding_method`.
14. `reference/MESSAGES.md:273` says "the `Split` settings `mode`, `train_fraction`, `n_test_blocks` and `gap_fraction`". The settings are `split_method` and `split_gap_fraction`.
15. `reference/ANATOMY.md:3` says "what the library does when you call `run()`".
16. `CONTRIBUTING.md:28` says "`stacklevel=user_stacklevel()` from `neural_mi.logger`". The function is in `neural_mi.messages`, and `neural_mi.logger` is the logger object.
17. `reference/INTERNALS.md:169` says `gap_fraction`. `reference/TESTING.md:192` says `min_permutations`. `reference/TESTING.md:203` says `bidirectional=True`.
18. The word "mode" stands 15 times on the user pages of `reference/` as a term of the library: in `USING.md` (lines 125, 727 twice, 729, 780 twice, 986 three times and 988), in `PARAMETERS.md` (lines 184, 213 and 257), in `MESSAGES.md` (line 277) and in `THEORY.md` (line 130). Two more lines have the word in another sense. `PARAMETERS.md:180` names an argument of a scheduler of PyTorch, and `MESSAGES.md:273` is item 14. `USING.md:125` lists the modes "`estimate`, `lag`, `pairwise` and `dimensionality`", and the lag is no mode. `USING.md:780` writes `'precision'`, where a user knows `coding_precision()`. `PARAMETERS.md:184` and `MESSAGES.md:277` say "every mode except transfer entropy". The word follows F-07.

*`reference/INTERNALS.md` against the code.*

19. Lines 22, 108 and 141 name `estimate.estimate_terms` (F-09).
20. Line 177 says that transfer entropy records the geometry of its rows "for its histories (`quantity.te_spec`)". Line 185 says that `_estimate` builds one plan "of every mode but transfer entropy". `te_spec` only gives offsets, and transfer entropy goes through `estimate.offsets_plan` as every quantity over time does (read).
21. Line 201 lists `custom_quantity` among the arguments that take "a class or a function of your own". It takes a spec of offsets.
22. The path of a call leaves out two stages. `_announce_call` runs before `_estimate` fills the defaults. The permutation test runs at the end of `_estimate`.
23. *The recipes.* The page has no recipe for a setting and none for a critic. The recipe for a measurement does not name `FIGURES` (visualize/figures.py:376-378), `SUMMARIES` (results.py:163-165), `networks_of`, `MEASUREMENTS` and `__all__`. The recipe for a quantity does not name `RATE_QUANTITIES` and `DIRECTED`. The recipe for an estimator does not name the list of options in the docstring of `config.Estimator`. The recipe for a processor does not name the record of the signal in `config.py` and `config.SIGNALS` (read).

*`reference/TESTING.md` against the tests (read).*

24. Line 202 gives `test_analysis.py` as "lag mode across data types, spectral metrics, task routing". The file tests no spectral metric. Line 211 gives `test_reproducibility.py` as "estimate, sweep and rigorous modes", and the file also tests `dimensionality`, the pairs and the cuDNN flags. The row of `test_utils.py` leaves out its tests of the optimiser, the lag shift, the bias and DeepSets. Line 272 says that the fixtures `gaussian_data` and `raw_gaussian_data` "are reused widely". Only `tests/test_run.py` uses `gaussian_data`, and `tests/conftest.py` defines no fixture. The page does not list `tests/train_settings.py`.

*Words.*

25. One set has several names on `USING.md` (read, with the counts of a reader). The quantities over time are "quantities over time" (1), "functions over time" (3), "quantities defined by time offsets" (2), "quantities built from offsets" (2), "named quantities" (7) and "temporal quantity" (1). The differences are "difference quantity" (10), "quantity of several terms" (2) and "quantities that combine separately trained networks" (1). "Difference quantity" is used from line 76 on. Line 746 is the first line that says which quantities the term means. The groups of settings are "config object", "config", "groups of settings" and "Configuration objects". "Stream" (52 times) and "signal" (107 times) stand for one thing, and no sentence relates them. "Sample" names a row and a recorded time point.
26. `README.md:22` and `docs/source/index.rst:26` use "KSG" before a text defines it. `reference/ANATOMY.md:152` uses "max-test heuristic", a term that stands nowhere else.

**Change.** Correct each line. For item 25, choose one name for each set and use it on every page.

**Tests.** F-18 adds the test that fails on an earlier name on a page.

**Done when.** Each line above says what the code does. The search below prints nothing.

```bash
grep -n -E "params\['|without \`y_data\`|encoding='full|settings \`mode\`|\`gap_fraction\`|call \`run\(\)\`|neural_mi\.logger\`|min_permutations|bidirectional=True|fewer than 100 trials|windows them the way" reference/*.md README.md CONTRIBUTING.md
```

### F-13 The docstrings and the comments say what the code is

**Why.** Step X-10 of Part 1 set the rule that a comment names only what exists. The docstrings of the public names reach the API page. The audit printed each cited line. The items marked "read" come from a reader.

*Docstrings that a user reads.*

1. The docstrings of `transfer_entropy` and `conditional_transfer_entropy` (`neural_mi/quantities.py:474-475` and `:530-531`) say of `both_directions`: "With `rigorous=True` the correction covers the direction from the source to the target only, and the call warns that the reverse direction is not in the result." Since E-07 the call fits a ladder for the reverse direction. `nmi.transfer_entropy(source=x, target=y, history_window=2, both_directions=True, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]))` returns `estimate_reverse_mean` and `directionality_index_mean`, and no warning names the reverse direction.
2. `neural_mi/quantities.py:357` says "a processor's `step_fraction`". `step_fraction` is an argument of the call. Line 713 says "`(stream, offset)` pairs". The lines 274 and 309 say "Moves X in time against Y (and W)" in functions whose arguments are `x`, `y` and `given`. Lines 480-482 and 536-538 say "A positive lag compares X with the future of Y" in the functions that take `source` and `target`.
3. `neural_mi/results.py:192` documents a column `mi` of `repeats`. The column is `estimate`. Lines 187, 514, 527, 594 and 604 say "the mode's per-configuration columns", "its mode's own figure" and "results of the same mode". Line 604 lists "(sweep, lag, or any mode over a one-key grid)".
4. `neural_mi/config.py:327` sends a user of `Rigorous` to `analysis.modes.ANALYSES`, and line 349 sends a user of `Permutation` to `defaults.PERMUTATION_SETTINGS`. Neither is public, and `PARAMETERS.md` lists the defaults.
5. `neural_mi/data/offsets.py:12` and `:265-269` and `neural_mi/data/create.py:4` name `neural_mi.engine.run` and `run()`. The docstring of the public `build_offset_arrays` says that the function builds "the three arrays :func:`neural_mi.engine.run` consumes".
6. `neural_mi/visualize/plot.py:4` says "analysis modes". Line 321 names the parameter `runs`. `neural_mi/visualize/animate.py:8-9` gives `result = nmi.dimensionality(x, ...)` and `result.animate(output_path='training.gif')` as its example. In the run of a reader it stops with "animate() shows one network and 6 of configuration 0 match" (read).
7. `neural_mi/models/io.py:183` says that the device is "Auto-detected if None." `get_device(None)` returns the CPU (devices.py:10).
8. The docstring of `generate_categorical_pair` says that `seed` defaults to `None` (`neural_mi/generators/oracle.py:1050-1051`), and the signature has `seed=0` (line 1023). `neural_mi/generators/__init__.py` puts the note on `generate_spike_pair` under the heading "Exact lag" (read).

*Docstrings and comments of the modules.*

9. These lines name the entry `run()`, the record `run.Call` or the configs of the modes. The engine is `engine.run`, the record is `engine.Call`, and the configs of the modes are gone.
   - `neural_mi/config.py`: lines 4, 18, 79 and 319.
   - `neural_mi/validation.py`: lines 2-4, 131, 209 and 313-314.
   - `neural_mi/analysis/modes.py`: lines 4, 25, 28, 47 and 69.
   - `neural_mi/analysis/permutation.py:56`, `neural_mi/analysis/precision.py:80` and `neural_mi/analysis/task.py:303`.
   - `neural_mi/models/embeddings.py:129`, `neural_mi/models/factory.py:544` and `neural_mi/training/trainer.py:225` and `:433`.
   - `neural_mi/engine.py`: lines 60-61 and 727.
10. These lines name a module, a function or a class that does not exist.
    - `neural_mi/defaults.py:233` names `neural_mi/analysis/sweep.py`.
    - `neural_mi/analysis/estimate.py:376` names `rigorous.fit_ladder`.
    - `neural_mi/analysis/runner.py:8` names `inner_workers`.
    - `neural_mi/parallel.py:2` names "a helper that dispatches tasks to one".
    - `neural_mi/models/decoders.py:275` names `models.embeddings.LRU`. The class is `LRUEncoder`.
    - `neural_mi/data/check.py:25` names `SpikeDataset`, and `neural_mi/data/plan.py:511` names `temporal._SampledStream`.
    - `neural_mi/analysis/estimate.py:577` and `neural_mi/analysis/quantity.py:111` name `preprocessing.RATE_QUANTITIES`. The module is `transforms`.
11. These lines describe the modes or the tables of the earlier form.
    - `neural_mi/analysis/estimate.py:526` lists "estimate, sweep, rigorous, conditional, interaction and transfer". Line 124 says "tasks for the sweep".
    - `neural_mi/analysis/modes.py:7-9` says that the lag has a producer "in its own module". `lag.py` has none. The lines 53-57 say that a procedure with an argument "is no mode of a call", but `MODES` declares it.
    - `neural_mi/analysis/pairwise.py:15` places `estimates` in `modes.py`. The function is in `estimate.py`.
    - `neural_mi/analysis/ladder.py`: lines 6 and 9.
    - `neural_mi/analysis/assemble.py`: lines 3-14, 27, 85 and 262 name the axis keys `lag` and `tau`, the value `mi` and the table `runs`.
    - `neural_mi/analysis/__init__.py:2` and `neural_mi/analysis/task.py:2-4`.
    - `neural_mi/models/__init__.py:4-6` names two submodules. The folder has five.
    - `neural_mi/exceptions.py:2` says "its warning category". The module has two.
12. These lines state something that the code does not do.
    - `neural_mi/defaults.py:11` says "Each entry is (type_check, min_value or validation_function)". An entry is a dictionary.
    - `neural_mi/defaults.py:347` says "True or False overrides that choice" of `chunk_method`. The setting takes `'blocked'` or `'random'`.
    - `neural_mi/defaults.py:260-264` says that two settings of `Evaluation` are read from `Training(...)` (read).
    - `neural_mi/training/trainer.py:441` names a setting `output_units`. The setting is `units`.
    - `neural_mi/data/processors/__init__.py:14` says that the dataset classes read `PROCESSOR_DEFAULTS`. They read `stream.params` (read).
    - `neural_mi/validation.py:209-213` says that the validator checks "the settings of each stream's processor". It reads no stream (F-17).
    - `neural_mi/analysis/precision.py:59-125` documents columns named `tau`. The rows have `corruption_level` (read).
13. The route of a plan that windows by sample number is called `unfold` (plan.py:379-386). Four places call it "reslice": data/grid.py:233, data/shifters.py:11 and 82 and data/processors/categorical.py:16.
14. The imports of `neural_mi/engine.py` (lines 17-57) mix the relative and the absolute form, and `assemble` and `estimate` are each imported in two lines.
15. Names inside the package keep an earlier name of a setting. They are `critic_type` (8 uses, factory.py), `embedding_model` (8 uses in decoders.py, dimensionality.py and task.py), `embedding_params` (65 uses, factory.py), `model_type` and `EmbeddingModel` (10 uses each, factory.py), `_decoder_lambda` (6 uses in task.py and engine.py), `run_ids` for the repeats (analysis/grid.py:40, engine.py:117, modes.py:277), `self._n_seconds` for `duration` (binned.py, spikes.py), `self.encoding` for `encoding_method` (categorical.py:122, 162), `mi_corrected` for `estimate` (ladder.py:211, 523, figures.py:70, plot.py:454) and `mi_estimate` (assemble.py:321-384). The settings of a call are `settings` in `Call`, `base_params` in the producers (119 lines of 17 modules) and `params` in the tasks.

16. Four lines that the batch `bugs` added join two statements, against the rules of writing of `CLAUDE.md`. F-37 rewrote a fifth, the docstring of `slotted_samples`. The four are the docstring of `spikes_in_windows` (", and its time since the start is 0"), a comment of `animate_training` (", and it refuses any other name") and the docstrings of two tests of `tests/test_rigorous_diagnostics.py`. The comment above `_PAUSE_TOLERANCE` (data/grid.py) describes a pause only. Since F-32 and F-33 the constant is the tolerance of every comparison of two times: a pause, the middle between two samples, the slot of a label and the edge of a bin.

**Change.** Correct each line. For item 15, use the name of the setting.

**Tests.** A reader resolved every `:func:`, `:class:` and `:data:` reference of the package against the definitions, and only `inner_workers` did not resolve. F-18 makes this check a test.

**Done when.** The search below prints only lines that mean the function `engine.run` itself.

```bash
grep -rn -E "run\(\)|run\.Call|run\.resolve_call|sweep\.py|rigorous\.fit_ladder|inner_workers|dispatches tasks|SpikeDataset|temporal\._|preprocessing\.RATE|reslic" neural_mi --include="*.py"
```

### F-14 The messages use the names of the finished library

F-29 lists eighteen more messages of the same kind, from the second audit.

**Why.** Principle 5 says that a message is written for a first user, in the names of the finished library. N-06 gave the messages of the data layer the words of the call. N-08 says that every warning names its setting with its group. A reader listed the 487 calls that can show a text (292 `raise`, 117 `warnings.warn`, 62 `logger.info`, 16 `logger.debug`) and read them. The audit ran the items 1, 3, 4, 5 and 8 and printed the lines of the others.

1. *Earlier names.*
   - `neural_mi/analysis/ladder.py:262` and `:272` say "runs counts them in n_zero_chunks" and "runs counts them in n_unresolved_chunks". The table is `result.repeats`. `neural_mi/visualize/plot.py:339` says "Cannot plot: runs holds no fits of a curve of dimensionality()."
   - The log line and the warning about the loss (`neural_mi/engine.py:584-603`) say `lambda_x`, `lambda_y` and "the lambdas". The settings are `reconstruction_weight_x` and `reconstruction_weight_y`.
   - `coding_precision(..., verbose=True)` logs five lines of its own (`neural_mi/analysis/precision.py:123-147`): "Initializing Precision Analysis...", "Training baseline model at maximum precision...", "Baseline MI established: 0.000 nats", "Starting precision sweep using 'rounding' on target 'x'..." and "Precision Threshold (90%) estimated at tau = None". The baseline is in nats in a call that reports bits, and the last line says "estimated" where no level was found.
   - `neural_mi/data/offsets.py:350` and `:357` say "Process 'x' has shape" and "All processes must share a timepoint count". Every page says "signal".
   - `neural_mi/data/processors/continuous.py:166` and `categorical.py:138` say `time_vector`. A user writes `timestamps`.
   - `neural_mi/analysis/lag.py:43-52` and `neural_mi/validation.py:159` say "pre-processed data" and "a pre-processed 3D tensor". Other messages say "rows built already" (data/grid.py:265).
   - `neural_mi/training/epochs.py:441`, `:460` and `:474` say "test MI", "train MI" and "The model learned". Eighteen messages say "held-out MI", and the library says "network".
2. *Internal names (read).* Nine texts name a class or an argument of the package.
   - "CategoricalWindowDataset:" starts three texts (categorical.py:42, 55, 167), and "SpikeWindowDataset:" starts two (spikes.py:90, 140).
   - "Cannot move data to windows: Window manager not initialized" stands in the four dataset classes.
   - decoders.py:574 says "MLPDecoder is used". factory.py:408 says "(BranchedEncoder)". shifters.py:193 says "BundleShifter needs at least one stream." plan.py:593 says "A plan builds the dataset of a Trainer". factory.py:514 says "Large first embedding layer detected: input_dim_x=".
   - embeddings.py:744 says "increase max_len in PositionalEncoding". The text is raised for a window of more than 5000 samples with `encoder='transformer'`, and `max_len` is no setting.
3. *A wrong value of a setting.* `Training(max_epochs=0)` gives "Parameter 'max_epochs' must be >= 1." `Training(learning_rate='fast')` gives "Parameter 'learning_rate' must be of type <class 'float'>, got <class 'str'>." `Model(critic='sep')` gives "Parameter 'critic' has invalid value 'sep'. Allowed: ['separable', 'hybrid', 'concat']". The texts are in validation.py:54, 58, 231, 243, 247 and 252. A wrong name has another form: "nmi.Training() has no setting `n_epochs`. Did you mean `max_epochs`?" A value outside a closed set has five forms in all. The four others are in `embeddings.unknown_encoder`, in the trainer ("epoch_selection_method='foo' is not a recognised value. Use one of ('plateau_start', 'peak')."), in `transforms.py` ("Preprocessing(channel_transform='foo') is not a channel transform.") and in decoders.py:54 ("Unknown output_activation='foo'", the name of an inner argument).
4. *A missing or a surplus argument.* `nmi.mi(x, y, w)` gives "too many positional arguments". `nmi.conditional_mi(x, y)` gives "missing a required keyword-only argument: 'given'". `nmi.interaction_information(x, y)` gives "missing a required argument: 'w'". `nmi.coding_precision(x, y)` gives "missing a required argument: 'corruption_levels'". The texts come from `signature.bind` (quantities.py:206) and name no function. A signal that is passed as `None` has a full message: "conditional_mi() needs `given`, the signal that it is conditioned on. nmi.mi() is the same quantity without it." The check came with A-02.
5. `nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], rigorous=True)` gives "coding_precision() takes no `rigorous`. It is an argument of every other function but dimensionality()." (places.py:117). The sentence reads as if only `dimensionality()` lacked the argument.
6. *The signals.* 27 messages say X, Y or W. They are in dimensionality.py (lines 232, 246, 258, 268, 557, 564, 571, 825), pairwise.py (66, 89, 129), lag.py (98, 105), task.py (226), validation.py (751, 766), engine.py (582, 591, 997, 1185) and factory.py (408). The warnings of a fit of the reverse direction say "(Y to X)" (estimate.py:345). 17 messages say "stream", and 49 say "signal". The 17 are in plan.py (477, 506, 516), grid.py (265, 277), continuous.py (183), engine.py (487), transforms.py (375) and lag.py (98). data/grid.py:277 prints a Python dictionary: "The streams' rows do not line up: {'x': 300, 'y': 200}".
7. *A setting without its group.* A reader counted about 75 of the 410 texts that are no debug line (read). Examples: trainer.py:62 (`batch_size`), trainer.py:213 (`track_embeddings`), epochs.py:441 (`max_epochs`, `learning_rate`), ladder.py:280 (`max_failed_fraction`), ladder.py:439 (`max_eval_rows`, `n_chunks`), ladder.py:497 (`min_fit_points`), ladder.py:701 (`batch_size`, `train_fraction`), factory.py:530 (`hidden_dim_head`), validation.py:727 ("These settings have no effect in this call and are ignored: hidden_dim, max_epochs") and estimate.py:788.
8. *The lines about a lag.* `nmi.mi(nmi.Spikes(a), nmi.Continuous(b), window_size=2.0, lag=1)` logs "Lag units: samples (no sample_rate provided)." and then "Mixed-modality lag with X 'spike' and Y 'continuous'. X's spike times are shifted by +1s and the other streams stay at their original times." The two lines give two units. The warning about an ambiguous unit (lag.py:65) is not raised, because the branch of a spike signal returns before it.
9. *Number (read).* Four texts have a wrong number: "Channel 1 of the signal `source` have heavy tails" (check.py:209), "Only 1 windows reach the estimator", "1 channels" and "at most 1 embedding dimensions". The warning of the blocked split gives no unit for the step and the span of a row (rows.py:172).
10. *A refusal without its reason (read).* trainer.py:646 raises "Training failed to produce a valid model checkpoint." A user reads it for NaN data, for `Split(train_fraction=1.0)` and for a window without rows, and none of the three is named. precision.py:245 says "MI never dropped below 90% of baseline. Extend corruption_levels upward." and names no function.
11. The log line of the data check (`neural_mi/analysis/estimate.py:755`) says "so the held-out curve's noise is large and its ceiling of log(30) low". Principle 4 says that what changes how a result is read is a warning (read).

**Change.** Write each text in the names of the call. For item 3, a wrong value gets one form that names the group of the setting, as the rule on names does for a wrong name. For item 4, the message names the function and its signals.

**Tests.** The tests that match a text follow.

**Pages.** `reference/MESSAGES.md` follows. `tests/test_docs_drift.py` compares its headings with the fixed parts of each warning.

**Done when.** The lines of the script that start with F-14 name the function, the group and the signal of each call. `grep -rn "runs counts\|runs holds\|lambda_x\|time_vector\|Process {name\|pre-processed" neural_mi` prints nothing.

### F-15 The tutorials and the figure notebook

**Why.** Rule 7 of `README.md` let a step edit the source of a cell without a run, and P-13 ran the notebooks once on 9 Dec 2026. A script renamed the names of the code, so the words in the text of a cell and in a label stayed.

1. In `tutorials/02_Your_First_Number.ipynb`, the code cells 10 and 13 print the label `mi_estimate`. Their stored outputs show it. The text of cell 36 says "`mi_estimate` is a value on the training samples". The name is `estimate`.
2. Cell 26 of `tutorials/05_Estimator_And_Architecture.ipynb` says "including the modes that the notebooks left out".
3. In `tutorials/04_Preparing_Your_Data.ipynb`, cell 4 defines `SPLIT_MODES` and says "split modes", and the cells 32, 33 and 35 loop over `mode`. The setting is `split_method`.
4. Cell 6 of `docs/figures/readme_figures.ipynb` imports `dispatch_tasks` from `neural_mi.parallel`. E-01 removed the function. The import stands in the branch that runs when `docs/figures/sample_sweep.json` is missing. The stored run loaded the file, so the notebook ran without an error. The cell tells the user to delete the file to compute the sweep again, and the import then fails. `docs/figures/sample_sweep_draw.py:3-5` explains its own purpose with that pool.
5. Four commits changed the package after the notebooks ran (`383a025`, `770d5a4`, `23af110`, `c77ed21`). The main process now logs the device of a call at the info level, and the log line of a short call gives its time to a tenth of a second.

**Change.** Correct the cells of the items 1 to 3. Write the sweep of item 4 with a public call, delete the stored sweep and run the cell. Run the six notebooks again at the end of the batch. Their stored timings add up to about 32 minutes (`HANDOVER.md`).

**Tests.** F-18 adds a test that every import of a code cell resolves.

**Done when.** The search below prints nothing, and no stored output is an error.

```bash
grep -l "mi_estimate\|SPLIT_MODES\|dispatch_tasks\|the modes that" tutorials/*.ipynb docs/figures/*.ipynb docs/figures/*.py
```

### F-16 Public names that keep words of the earlier form

**Why.** The owner decided the names of the functions, the settings, the values and the keys of a result (`names.md`). The names below were in no record of the plan. Each is public.

**Rule.** The rulings G-03, G-19, G-20 and G-21 settle the items 1, 2, 3, 5 and 7 to 10. The items 4 and 6 follow F-09, F-27 and principle 3. No item waits.

1. The signature is `nmi.extract_embeddings(model_path, x_data, y_data, base_params=None, device=None)` (models/io.py:148-154). Every other public function takes its signals as `x` and `y`. `base_params` is a dictionary of settings, and the form of a call says that a group of settings is always an object. Two messages name the arguments (io.py:209, 237). The table gives the options.

   | | The call |
   |---|---|
   | a | `nmi.extract_embeddings(path, x, y, model=nmi.Model(custom_encoder=MyEncoder))` |
   | b | `nmi.extract_embeddings(path, x, y, settings={'custom_encoder': MyEncoder})` |
   | c | `nmi.extract_embeddings(path, x_data, y_data, base_params={'custom_encoder': MyEncoder})`, as today |

   The audit suggests a. The argument supplies what a saved network could not store. These are settings of `nmi.Model`.
2. `result.settings['base_params']` contains every resolved setting of the call. A plain call of `mi` has 112 keys there. One of them starts with an underscore (`_scaled_streams`), and a call with a grid adds `_model_labels` (read). `units`, `estimator` and `random_seed` stand at both levels. `results.py:113` reads `band_within_se` from `settings['base_params']`, and `results.py:363` reads `units` from `settings`. No page names the key. The table gives the options.

   | | What a user writes for the number of epochs of a result |
   |---|---|
   | a | `result.settings['max_epochs']`, with every resolved setting a key of `settings` |
   | b | `result.settings[NAME]['max_epochs']`, with a name that the owner gives |
   | c | `result.settings['base_params']['max_epochs']`, as today |

   The audit suggests a. In every option no key starts with an underscore.
3. `neural_mi.estimators` has no `__all__`. `dir(nmi.estimators)` shows `Any`, `Callable`, `dataclass`, `inspect` and `setting`. `docs/source/api_reference.rst:103` documents the module with its members, so the API page lists `EstimatorSpec`, `options_of`, `options_in` and `trains_network` and leaves out `ksg_mi`, `ksg_cmi`, `gaussian_mi`, `gaussian_cmi` and the four bounds (a reader built the page). The audit suggests an `__all__` with the eight functions and `ESTIMATORS`.
4. `neural_mi.data` exports `RowsDataset`. No page and no tutorial uses it. `build_offset_arrays(data, spec, dtype, stride, missing, phases)` has two arguments that only the engine passes. `create_dataset(..., device, data_device, validate_windows)` has three arguments that no page describes. `neural_mi.models.__all__` lists the encoders and the critics and not the tables `ENCODERS`, `CRITICS` and `DECODERS` (read).
5. A result of pairs has `details[config_id]['variable_names_x']` and `['variable_names_y']`. The setting is `channel_names`. For two signals, `variable_names_x` has the names of the channels of Y, and `variable_names_y` has those of X. The keys follow the axes of the figure. In the script, X has the channels `xa0` and `xa1`, and `variable_names_x` is `['yb0', 'yb1', 'yb2']`. **Older.** No page describes the keys.
6. In `nmi.visualize`, `plot_bias_correction_fit(raw_results_df, corrected_result)` needs a dictionary with the key `mi_corrected`. No table of a result has this key, and figures.py:70 builds it. The library says "rigorous correction". `plot_sweep_curve`, `plot_sweep_heatmap` and `plot_sweep_bar` take `summary_df` and keep the word "sweep" (read).
7. The file `neural_mi/models/embeddings.py` keeps the earlier word. Step N-07 of the plan says that the file keeps its name, so the item is a question for the owner and no fault of the implementation. The ninth answer of the owner renamed its classes to end in `Encoder`. Its table is `ENCODERS`. The package, the pages and the tests name the file in 63 lines.
8. *The generators (read).* The size is `n_samples` in five functions, `n_windows` in three and `T` in `generate_shared_latent_gaussian`. Four generators take `use_torch`, and only tests pass it. Every generator of a pair returns `(x, y, exact)`, as A-09 asks.
9. The arguments of a quantity have two orders. `transfer_entropy` lists `history_window, stride, both_directions, future_window`. `active_information_storage` lists `history_window, future_window, stride`. All are keyword arguments, and `help()` shows the order.
10. `pyproject.toml` declares `Typing :: Typed`, and the package ships `py.typed`. The signals and the window of the fourteen functions have no annotation (`x`, `y`, `source`, `target`, `window_size`, `step_size`, `step_fraction`, `lag`, `pairwise`).

**Change.** The step changes each name with its messages, its tests and its pages. `tests/public_surface.txt` is written again with `python -m tests.test_public_surface`.

**Numbers.** No number changes.

**Done when.** The line of the script that starts with F-16 and shows the signature has the names of the decision.

---

## The tests and the guards

### F-17 The tests name and test what the library has

**Why.** The scripts of phase N renamed the names of the code. The names of the test files, of the test functions and the words of their docstrings stayed. Some tests compared two routes of a call that Part 2 made one, so they now compare a call with itself. `HANDOVER.md` says that a test is removed only together with the thing that it tests. The audit read the tests of item 1. The counts of the items 3 to 5 come from searches of the audit. Item 6 is read.

1. *Tests that cannot fail.*
   - In `test_matches_run_mode_transfer_exactly` (`tests/test_quantities.py:191-197`) both sides are `nmi.transfer_entropy(source=x, target=y, history_window=3, **kw)`.
   - `test_estimate_equals_sweep_with_one_repeat` (`tests/test_flow.py:111-113`) compares `nmi.mi(...)` with `nmi.mi(..., n_repeats=1)`, and 1 is the default.
   - `test_block_mi_equals_run_with_a_windowed_processing` (`tests/test_flow.py:120-121`) compares `nmi.mi(..., window_size=4)` with the fixture `window4` (line 100), the same call.
   - `test_every_processor_passes_the_check` (`tests/test_registries.py:70-72`) passes a stream to `ParameterValidator` through `tests/call_factory.py`, `make_call(streams=...)`. The validator reads no stream (validation.py:223-285). A reader passed a processor named `'nonsense_processor'` with an object as a setting, and the check passed. The docstring of the validator says that it checks the settings of each stream's processor (validation.py:209-213).
   - `test_every_entry_names_the_step_that_removes_it` (`tests/test_layers.py:164-167`) runs over two empty dictionaries. The two assertions on stale entries cannot fail either.
   - `LEAVING` and `COMING` are empty (`tests/test_setting_names.py:153-155`), and the test at line 191 asserts over both.
   - `tests/test_shared_encoder.py:81`, `:100` and `:110` assert that a critic or a result is not `None`. The docstring at line 91 says that the default of `dimensionality()` is verified "via nmi.run". `reference/TESTING.md` lists the default as covered.
   - `tests/test_models.py:397` skips when a fixture returns `None`, and no value of its parameters leads there.
2. F-06, item 7, and F-09 list the tests of a form that the package does not use.
3. Ten test files are named for something that is gone.

   | File | What it tests today |
   |---|---|
   | `test_utils.py` | `get_device`, `build_critic`, the optimiser, the spectrum, `lag._shift_data`, the bias of an encoder and DeepSets, from six modules |
   | `test_workflow_internals.py` | the fit of `analysis/ladder.py` (`_find_linear_region`, `_extrapolate_mi`, `fit_ladder`) |
   | `test_sweep.py` | `estimate.grid_tasks`, the combination of the terms of conditional MI and the forms of a grid value |
   | `test_run.py` | `mi`, `dimensionality` and `coding_precision` from end to end, and the line that a warning names |
   | `test_run_config_api.py` | the record `Call` that a public function builds |
   | `test_analysis.py` | the lag through `mi`, and one test of the route of a task |
   | `test_amp_and_names.py` | `Training(use_mixed_precision=...)` and the channel names of a result of pairs |
   | `test_branched_embedding.py` | `BranchedEncoder` and the quantities that use it |
   | `test_epoch_rule.py` | `choose_epoch` and the diagnosis of a curve. The setting is `epoch_selection_method` |
   | `test_shift_windowing.py` | the windows that move each epoch. The setting is `use_random_window_offset` |

   `test_amplification_factor.py` tests the column `error_amplification`. `test_call_forms.py` has the name of a file of the plan. `test_mode_registry.py` follows F-07.
4. 43 test functions have an earlier name.
   - Seven are `test_use_amp_*` (`test_amp_and_names.py:22-60`, with the class `TestAMP`).
   - Seven have `shift_windows` (`test_safety.py:393`, `:401`, `:410`, `test_precision.py:235`, `test_rigorous_diagnostics.py:478`, `test_permutation.py:263`, `test_branched_embedding.py:379`).
   - Nine have `instantaneous_mi` or `block_mi` (`test_flow.py:120`, `:213`, `:233`, `test_quantities.py:155`, `:166`, `:273`, `:337`, `:346`, `:383`), and `test_safety.py:562` has the id of a parameter. The three tests of the method `block_mi` of the oracle are right.
   - Ten end a mode name with `_mode` (`test_run.py:50`, `:64`, `:77`, `:100`, `:216`, `:224`, `test_analysis.py:19`, `test_critic_scoring.py:64`, `test_amp_and_names.py:60`, `test_quantities.py:191`).
   - Five have `bidirectional`, two have `run_id` (`test_seeds.py:94`, `test_animate.py:391`), two are `test_prepare_tasks_*` (`test_sweep.py:10`, `:20`) and two have `embedding_model` (`test_utils.py:142`, `test_decoders.py:54`).

   The cases `named_instantaneous_mi` and `named_block_mi` of `tests/characterisation/cases.py` are keys of the snapshot. A further 23 test functions say `mode` for an analysis or for an earlier mode, as in `test_transfer_mode_accepts_2d_data` and `test_every_mode_follows_the_contract`. Their names follow F-07.
5. *The words of the tests.* 52 lines of 28 files say `run()`. Three lines say `nmi.run` or `neural_mi.run`. 28 lines of 12 files write `mode='transfer'` and the like in a docstring. `tests/test_config.py:23`, `:24`, `:96` and `:99` pass `'run'` as the name of the function to `check_form`. `tests/test_preprocessing.py:206`, `:207` and `:298` pass `quantity="mode='transfer'"`. Three spies copy the parameter names `embedding_model` and `critic_type` (`test_decoders.py:198-220`, `test_branched_embedding.py:126`, `test_transfer.py:213`).
6. *Copies.* `tests/test_conditional.py:475-516` and `tests/test_interaction.py:496-538` contain the same three tests with the same data and settings. The tests differ only in the function that they call. `tests/train_settings.py` is another name for `defaults.base_settings`. Five files use it, and `tests/test_precision.py` and `tests/test_device.py` call `base_settings`.

The numbers of the snapshot are compared on the owner's machine only. Its test skips on GitHub by its fingerprint (`HANDOVER.md`, "Keep the versions fixed"). The audit asks for no change here and notes it, so that no step counts on CI for a number.

**Change.** Give each test of item 1 something that can fail, or remove it and say in the commit what it once compared. Rename the files and the functions of the items 3 and 4 after what they test. Correct the words of item 5.

**Pages.** `reference/TESTING.md` follows. Its list of test files is checked by `tests/test_docs_drift.py::test_testing_md_lists_every_test_file`. `CONTRIBUTING.md:28` names `tests/test_run.py`.

**Numbers.** The count of the tests changes. A step that renames the two cases of the snapshot rewrites their keys with a script, as N-03 did.

**Done when.** The search below prints only the three tests of the oracle.

```bash
grep -rn -o -E "def test_[a-z_0-9]*(use_amp|shift_windows|run_id|run_mode|sweep_mode|rigorous_mode|lag_mode|dimensionality_mode|prepare_tasks|embedding_model|instantaneous_mi|block_mi|bidirectional)[a-z_0-9]*" tests
```

### F-18 The guards catch what they missed

**Why.** Three tests guard every change: the snapshot, the layers and the drift of the pages. The audit found faults that passed all three. Each item names the gap.

1. `tests/test_docs_drift.py:289` takes the files that a page may name from `ROOT.rglob('*.py')`. On the owner's machine the folder `.venv/` is in the root. 9,369 of the 9,592 file names that the test accepts there exist only in `.venv/`. A page that names `utils.py`, `logger.py`, `run.py` or `device.py` passes on that machine, because a package of the environment has a file of that name. On GitHub the same page fails. Take the files from `git ls-files`.
2. The same test accepts a name in backticks when any function, argument, variable or string of the package has it (lines 266-306). `mode`, `gap_fraction`, `y_data`, `params` and `run` are such names, so F-12 passed. Add a test with the list of the earlier names. `names_readings.jsonl` lists 107 settings whose name changed, and the functions and classes that went are few. The test searches the reference pages, `README.md`, `CONTRIBUTING.md`, the docstrings of the public names, the texts of the messages and the cells of the notebooks. It needs a short list of names that are also plain words, such as `mode`, `lag`, `time`, `bias` and `shuffle`. A scan of the audit with this list found 28 of 148 names, and most hits were plain words.
3. `tests/test_mode_registry.py::test_every_field_is_read_somewhere` searches the package for `.<field>`. The copy of a field into the view matches, so the test cannot see a field with one value in every entry (`groups_by_axis`). `test_no_module_branches_on_a_modes_name` reads comparisons whose side is named `mode`. It does not see `spec.analysis == 'dimensionality'` (modes.py:279) (read).
4. No test resolves the references of the docstrings. One does not resolve today (`inner_workers`, F-13).
5. No test reads a notebook. A test that resolves every import of every code cell runs no cell and would have caught F-15, item 4.
6. No run tests the tree of `main`. Add a job to `tests.yml` that removes `plan/`, `paper.md`, `paper.bib`, `IDEAS.md` and `CLAUDE.md` and runs `tests/test_docs_drift.py`, `tests/test_public_surface.py` and `tests/test_layers.py`.
7. `tests/test_layers.py` maps an import to a submodule and does not see what the `__init__.py` of a package imports (F-09, item 8).
8. `tests/test_schema_defaults.py` exempts `engine.run` as a public signature (F-10, item 1).
9. Three points of the test that F-01 added, `test_no_file_that_a_user_receives_names_the_notes_of_the_development` (the review of the batch `release`). The test forbids the names of 239 files that exist only in `plan/`. 136 of them are one short word, such as `a.py`, `common.py` and `misc.py`, and 132 come from `established/probes_10dec/`. A stored output of a tutorial with such a name would fail the test on `dev`, so the test leaves that folder out. `tests/test_layers.py:163` says "a step of phase L, E or W". The test has no pattern for the name of a phase. Its skip message joins two statements with ", and".

**Change.** Make each item as it is written.

**Done when.** Each new test fails on `f2a49a2` and passes after the steps that it guards.

---

## Older behaviour

The steps of this part repair no error of Part 2. Each behaviour exists in the library of Part 1 as well. The audit met them on the way and measured them. Each of them breaks a written rule, so none of them is optional.

### F-19 A lag that is no whole number of samples

F-24 replaces this step. The second audit found that the fraction is one of eleven faults of the lag.

---

### F-20 Every value is checked before any work

**Older.** The library of Part 1 runs `sweep_grid={'dropout': [-0.5, 0.1]}` and stops on the burst factor with the same numpy error.

**Why.** Decision 1 of `CLAUDE.md` says that a refusal gives its reason. The check of the settings reads a setting that a group gives. Other values reach numpy or torch, and a user reads their error.

`established/wrong_values.py` gives the whole picture. It passes 895 wrong values to 185 places: a fraction where a whole number is meant, a negative number, a value of the wrong type, NaN, infinity, a fraction above 1 and a word that is no choice.

| What the call does with the wrong value | Values |
|---|---|
| It stops before any training, and the message names the setting | 644 |
| It stops before any training with an error of Python or of torch | 47 |
| It stops with a reason after the training has started | 8 |
| It stops with an error of Python or of torch after the training has started | 11 |
| It runs, and a warning names the setting | 33 |
| It runs without a message | 152 |

Some of the 152 values are values that the setting allows, such as `n_layers=0`. The docstring of the script lists every one of them. The records of a signal are the weakest place: 54 of their 105 wrong values run, and 12 stop with an error of Python. The items 1 to 7 are the first audit's. The items 8 to 22 come from the script and from the readers of the second audit.

1. *The values of a grid.* `_check_grid` skips every key of the schema (validation.py:390), and `_check_value` is called for the options of an estimator only (validation.py:799).

   | Call | Result |
   |---|---|
   | `nmi.mi(x, y, model=nmi.Model(dropout=-0.5))` | "Parameter 'dropout' must be >= 0.0." |
   | `nmi.mi(x, y, sweep_grid={'dropout': [-0.5, 0.1]})` | It runs both configurations |
   | `nmi.mi(x, y, sweep_grid={'max_epochs': [-1, 2]})` | It runs, and the first configuration has no estimate |
   | `nmi.mi(x, y, sweep_grid={'learning_rate': ['a']})` | "TypeError: '<=' not supported between instances of 'float' and 'str'" |

2. *The settings of a record.* `PROCESSOR_DEFAULTS` (defaults.py:322) has defaults without a type or a bound, and `plan._POSITIVE` (plan.py:87) names five settings. `nmi.Spikes(a, burst_factor=-3.0, drop_bursty_neurons=True)` stops with "attempt to get argmax of an empty sequence". A reader found that `gap_factor=-1` reports "a pause longer than -1 sample periods" and that `Categorical(min_coverage_fraction=5.0)` runs on one route and stops with "No window is left" on the other (read).
3. *The arguments of a call.* `n_workers=0` runs. `seed='a'` stops with "Cannot cast scalar from dtype('<U1') to dtype('int64')". `device='tpu'` stops with the list of device types of torch.
4. *The steps.* `Rigorous(n_chunks='a')` stops with "unsupported operand type(s) for +: 'int' and 'str'". `Rigorous(min_fit_points=-3)` runs (read). The validator does not read the entries of `RIGOROUS_SETTINGS` and `PERMUTATION_SETTINGS` (F-10, item 6).
5. *The groups.* `Split(train_fraction=2.0)` stops with "Negative dimensions are not allowed". Its entry has a minimum of 0.0 and no maximum (defaults.py:95). A fraction of 0.0 stops in numpy, and 1.0 gives a network that fails (read). `Model(hidden_dim=0)` stops with an error of torch about a reshape. `Training(batch_size=1)` stops in the trainer with "batch_size must be >= 2, got 1." (F-10, item 4).
6. *Choices that are checked late.* `Evaluation(epoch_selection_method='foo')` stops in the trainer, after the rows are built, and inside a worker when the call has a pool. `decoder_output_activation_x` and `pooling_method` stop when a network is built (F-10, item 5).
7. *The data (read).* An empty array stops with "unsupported operand type(s) for /: 'NoneType' and 'int'". A spike time that is NaN stops with "arange: cannot compute length". An array of strings stops with "could not convert string to float". `Model(encoder='cnn2d')` on rows of the shape `(n, 3, 5)` stops with an error of torch about channels.

8. *NaN and infinity.* A setting that takes a number takes NaN and infinity. `Evaluation(peak_fraction=float('nan'))`, `Model(dropout=float('nan'))` and `Rigorous(max_failed_fraction=float('nan'))` run. `Estimator('smile', clip=float('nan'))` runs and returns no estimate. A NaN as a threshold of a warning switches the warning off without a word. `Evaluation(top_within_noise=float('nan'))` stops with an `IndexError` after the training.
9. *A fraction above 1.* `peak_fraction=1.5`, `warn_ceiling_fraction_above=1.5`, `max_failed_fraction=1.5`, `min_coverage_fraction=1.5`, `start_pad_fraction=1.5` and ten more settings with `fraction` in their name run. `Split(train_fraction=1.5)` stops after the training has started.
10. *A word of a choice inside a grid.* `nmi.mi(x, y, sweep_grid={'split_method': ['blocked', 'foo']})` returns two rows with the same estimate. The row `foo` has the numbers of `blocked`, because the code compares with `'random'` only (training/split.py:239). `sweep_grid={'estimator': ['KSG']}` stops with `KeyError: 'KSG'`, a list of `nmi.Estimator` objects stops with "unhashable type", and `sweep_grid={'critic': ['sep']}` stops after its first checks with another text than `Model(critic='sep')`.
11. *A word that is never checked.* `nmi.coding_precision(x, y, corruption_levels=[0.0, 3.0], corrupted_signal='foo')` corrupts no signal. It returns 2.23 bits at both levels, where `corrupted_signal='x'` returns 2.23 and 0.96 (analysis/precision.py:187-189). `Training(use_mixed_precision='foo')` runs as off.
12. *A key that is dropped.* `nmi.custom_quantity(data, {'A': ..., 'B': ..., 'c': ...})` drops the group `c` and returns 1.089, the value without a condition, where `'C'` gives 0.865 (data/offsets.py:153 and :338).
13. *The values of `Rigorous(n_chunks=...)`.* `[1, 2.5, 3]` runs with 2.5 chunks. `[0, 1, 2]` stops with "number sections must be larger than 0." `[]` stops with "every training of the ladder failed", and no training ran. `[1]` returns NaN and counts a failed repeat.
14. *An empty list has five answers.* A window and a key of a grid stop with a reason. `history_window=[]` and `pairwise=[]` stop with "list index out of range". `corruption_levels=[]` returns one row. `lag=[]` runs as lag 0 (F-24).
15. *The pairs.* `pairwise=[(0, 9)]` on three channels stops with an `IndexError` of torch. `[(0, -1)]` runs and reports the channel -1. `[(1, 1)]` returns 6.41 bits for a channel with itself.
16. *The indices of a custom split.* An index beyond the rows stops with an `IndexError`, an empty training set stops in torch, and two sets that share rows run without a warning. `Split(split_gap_fraction=20.0)` leaves no training row and stops with an error of torch about a reshape.
17. *The entries of a list of widths.* `Model(hidden_dim=[16, 0])`, `[16, -4]` and `['a']` stop in torch.
18. *A signal of the wrong kind.* `given='a'` stops with an `AxisError` of numpy, where `nmi.mi(x, 'y')` gets a reason. A dict runs as a signal (F-29, item 14).
19. *The channel names.* `nmi.Continuous(x, channel_names=['a'])` for three channels runs, and the figure of the pairs then stops in matplotlib. Four names for three channels lose the fourth. `channel_names=5` stops with "'int' object is not iterable".
20. *The keys of a dict of settings.* `optimizer_params={'lrr': 1}` stops with "Adam.__init__() got an unexpected keyword argument", `scheduler_params={'foo': 1}` with the same text for `StepLR`, and `augmentation_params={'foo': 1}` warns and runs.
21. *More choices that are checked late.* `Output(track_embeddings='foo')`, `Output(track_train_mi='foo')`, `Evaluation(train_eval_rows='foo')` and `Evaluation(test_eval_rows='foo')` stop inside the trainer. `coding_precision(corruption_method='foo')` stops after the baseline network trained.
22. *Counts.* `n_noise_draws=0`, `n_workers=-1`, `corruption_levels=[0.0, -1.0]` and `first_side_channels=[9]` on three channels run.

**Change.** One function checks a value against its entry: the type, the minimum, the maximum, that the value is finite and the allowed values. It reads a setting of a group, a value of a grid, a setting of a record and a setting of a step. Add the missing bounds to the entries. The message has the form of F-14, item 3.

**Tests.** Each row above gets one test.

**Numbers.** A call that ran with such a value now stops.

**Done when.** The lines of the script that start with F-20 show refusals that name the setting and its group. `established/wrong_values.py` has no value in its two columns of errors of Python, and each value that still runs is a value that its setting allows.

### F-21 The warning of the blocked split counts the row between

**Older.** `origin/dev` has the same rule (utils.py:1260).

**Why.** `neural_mi/data/rows.py:167-168` computes `buffer = gap_size * step` and warns when the buffer is shorter than the span of a row. The nearest training row of a held-out row is `gap_size + 1` rows away. The warning therefore counts one step too few.

| Rows | What the warning says | What was measured |
|---|---|---|
| 60 rows that start 5 apart and cover 5 each, a gap of 0 rows, no random window offset | "a training row and a held-out row can share up to 5 of it" | The largest overlap of a held-out row with a training row is 0 |
| The same windows in a default call, `nmi.mi(x, y, window_size=5)` | "can share up to 10 of it. Increase Split(split_gap_fraction=...) to at least 2.0000" | A training row moves by less than one step each epoch, so it can share less than 5 with a held-out row, and a gap of one row removes the overlap |

Windows that tile a recording warn in every default call. Four tests of `tests/test_rows.py` (lines 108, 131, 262, 277) and `tests/test_quantities.py:742` pin the present rule.

**Rule.** The count is arithmetic, and the audit was wrong to ask the owner for it. The nearest training row of a held-out row starts `gap_size + 1` steps away. `established/split_gap_overlap.py` measures the overlap for thirty cases, and the table gives six of them.

| Rows | Random window offset | Rows of the gap | The warning says that two rows share up to | Largest overlap that was measured |
|---|---|---|---|---|
| a window of 5 samples every 5 samples | off | 0 | 5 samples | 0 |
| the same rows | on | 0 | 10 samples | 4 samples |
| the same rows | on | 1 | 5 samples | 0 |
| a window of 5 samples every sample | off | 0 | 5 samples | 4 samples |
| the same rows | off | 4 | 1 sample | 0 |
| a window of 10 samples every 2 samples | on | 4 | 4 samples | 1 sample |

In every case with a warning, the warning gives at least one step more than the largest overlap. No case without a warning has an overlap. The step is ready. The owner can overrule it and keep the present count as a margin of one row.

**Change.** The rule becomes `(gap_size + 1) * step`. The number that the warning gives, the gap that it asks for and the five tests follow.

**Numbers.** Fewer calls warn. No estimate changes.

**Done when.** The line of the script that starts with F-21 gives the same number for the warning and for the measurement.

### F-22 The log of the defaults

**Older.** `origin/dev` logs the same lines (validation.py:412).

**Why.** With `verbose=True` a call logs one line for each setting that it leaves at its default: "Parameter 'kernel_size' not specified. Defaulting to 3." A plain call of `mi` logs 109 lines, and 106 of them are of this kind (validation.py:291-294). `reference/USING.md:509` tells the user to pass `verbose=True` to read the report of the data check. The lines name settings without their group. They include settings that the call does not read, such as `kernel_size` and `n_heads` for an MLP.

**Rule and one question.** Ruling G-07 settles that the lines hang on the one switch of the logger. In a call with `training=nmi.Training(max_epochs=3)` the log has 112 lines, 107 of them are lines of a default, and the five other lines are the lines 1, 2, 110, 111 and 112. `nmi.set_verbosity('debug')` without `verbose=True` prints no line of a default today, because the lines are written only when the argument `verbose` of the call is true (validation.py:291). The owner decided the level on 10 Dec 2026: the debug level only.

**Done when.** The line of the script that starts with F-22 shows fewer than ten lines.

### F-23 Smaller points of the older behaviour

**Why.** Each item is small and has its own evidence. The script runs the items 1 to 5 and 9.

1. *A setting of `Output` that an estimator without a network cannot give.* `nmi.mi(x, y, estimator=nmi.Estimator('ksg'), output=nmi.Output(return_embeddings=True))` runs without a message and returns no embeddings. `validation.py:670` lists the unread settings of `Model`, `Training`, `Evaluation` and `Split`. Principle 3 asks for a warning that names the setting.
2. `nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], sweep_grid={'learning_rate': [1e-3, 1e-2]}, n_workers=2)` opens no pool and gives no warning. `produce_precision` takes `n_workers` and does not read it (precision.py:318). It trains its baseline through `with_device` and `run_training_task` (precision.py:135-136), where `reference/INTERNALS.md` says that every list of tasks runs through `run_tasks`. Principle 3 asks for a warning, or the configurations run in the pool.
3. *A signal with a NaN value.* `nmi.mi(x, y)` warns that the signal has values that are not finite and returns a result with the estimate `None` and a failed network (data/check.py:159). `nmi.mi(x, y, window_size=1)` on the same arrays stops with "x contains NaN values." (validation.py:189-190). One input has two answers.
4. `nmi.mi(x, y, output=nmi.Output(save_best_model_path='/nonexistent_dir/x.pt'))` trains its network and then stops with an `OSError` (models/io.py:138-140). Decision 1 asks that the call checks the path before any work.
5. `result.animate()` of a quantity of several terms stops with "This network holds no 'test_mi_history' and has nothing to animate. The history is recorded for every trained network." (visualize/animate.py:148). A difference has one curve for each term, and the message does not say so. Principle 2 asks for the reason. Since F-02 a pair of a function with a direction reaches the same line: `nmi.transfer_entropy(x, history_window=2, pairwise=True).animate(channel_source=0, channel_target=1)` (the review of the batch `bugs`). A keyword that `animate()` does not know is answered with the words for a wrong axis, as in "dpi does not pick a network of this result. Its networks are picked by repeat_id."
6. The pool of workers sets global state (parallel.py:38-46). It calls `multiprocessing.set_start_method("spawn", force=True)`. On macOS it makes a temporary folder that nothing removes and points `TMPDIR` of the process to it. The pool itself is opened with `mp.get_context('spawn')` (parallel.py:93), so the global start method is not needed for it (read).
7. `runner.choose_device` reads `mp.parent_process() is not None` as "this process is a worker" (runner.py:192). A call from any child process of the user therefore trains on the CPU and times no GPU. `parallel.in_worker()` is the flag of the workers of the library (read).
8. `nmi.extract_embeddings` gives an error of torch for data in another shape than the rows of the training (F-12, item 2). It loads the file with `torch.load(..., weights_only=False)` (models/io.py:202), so a file from another person can run code. `SECURITY.md` or the docstring can say that a saved network is a pickle.
9. `nmi.mi(x, y, window_size=5200, step_size=5000, model=nmi.Model(encoder='transformer', hidden_dim=16, embedding_dim=8))` stops with "increase max_len in PositionalEncoding" (F-14, item 2). The limit of 5000 samples of a window is no setting.
10. *The tolerance of an edge and time stamps in Unix time.* The tolerance of F-33 is a millionth of a bin, 1e-8 s for a bin of 0.01 s. Two float numbers near 1.7e9 s lie 2.4e-7 s apart. With one spike on the first edge of every bin and time stamps that start at 1.7e9 s, 2 of 500 rows of 6 bins hold another count than one spike in each bin. With bins of 0.001 s it is 4 of 5000 rows (part 2 of `established/spikes_on_edges_after_the_fix.py`). The batch `bugs` did not change these counts. W-13, item 1, asks that the rounding of a time stamp does not decide.
11. *The matrix of a rigorous transfer entropy in both directions.* `nmi.transfer_entropy(x, history_window=2, pairwise=True, both_directions=True, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), estimator=nmi.Estimator('ksg')).plot()` writes "0.398 ± 0.051" into the cell of a pair and "0.025" into the cell of its reverse direction. `result.repeats` holds the error of the reverse fit as `estimate_reverse_error`. `result.dataframe` has no column for it, so the figure cannot show it. The audit met the point in the review of the batch `bugs`.
12. *The width of a chunk.* A chunk of a rigorous call builds its windows from its own samples. A categorical signal then has as many classes as the chunk holds. In the audit's test the whole plan has rows of the width 3. A chunk whose samples hold one label has rows of the width 1. A window of spike times is as wide as the largest number of spikes in one window of the chunk: 32 in the whole plan of a reader's probe and 4 to 7 in 30 of its 31 chunks. The values in the shared slots are the same. The docstring of `RowPlan.cut` says that the rows of a chunk are the rows of the plan. Two readers of the review of the second round of `bugs` found the two cases. The audit ran both again. The audit did not measure an effect on an estimate.

**Rule.** Ruling G-06 settles item 3: the call stops in every path. Ruling G-08 settles item 6: both lines go, and the line of `TMPDIR` is a residue of the time when the trainer wrote its best network to a temporary directory. Ruling G-25 settles item 9. The other items follow the principle that each one names.

**Change.** Change each item as its principle asks.

**Done when.** The lines of the script that start with F-23 show a warning for the items 1 and 2, one answer for item 3, a refusal before the training for item 4 and a reason for item 5. Part 2 of `established/spikes_on_edges_after_the_fix.py` shows 0 rows in every line (item 10). The cell of a reverse direction shows the error of its fit (item 11). A chunk has the width of the whole plan (item 12).

---

## The second audit: the library against its written rules

Each step of this part names one rule and lists the places that break it. A reader found each item, and the audit ran its check again, unless the item says "read". `established/audit_reproductions.py` has a line for the items that give a wrong number.

### F-24 The lag follows the time settings of its call

**Older.** `origin/dev` has the same code (analysis/lag.py:65-83 and utils.py:434-448 there).

**Why.** The owner stated the rule on 10 Dec 2026. A lag is a count of steps or a time. A count takes no fraction. A time follows the rules of the library for time and for the inputs that the call has. A lag that the library cannot apply stops the call with the reason. The owner added that the lag follows exactly what the agreed time settings use. Ruling G-09 quotes both statements. Principle 2 and decision 2 of `CLAUDE.md` say the same of a refusal. The library of today gives the lag rules of its own. The engine applies a lag by cutting the arrays of the streams by a number of rows before the row plan exists (engine.py:472-490, analysis/lag.py:107-116). The cut knows one sample rate and no time stamps. Eleven faults follow. In the script, Y is X three samples later, so the right lag is 3 samples or 0.03 s.

1. *A fraction without a clock.* `nmi.mi(x, y, lag=[2, 2.5, 3, 3.5])` gives -0.000, -0.000, 1.818 and 1.818. `int(lag)` cuts 2.5 to 2 and 3.5 to 3 (lag.py:55 and :73). The log line says "lag=3.5 shifts by 3.5 samples", and the rows of the result keep 2.5 and 3.5.
2. *A time that is no whole number of samples.* With `sample_rate=100`, the lags 0.03 and 0.034 give 1.818, and 0.025 and 0.035 give 0. `int(round(lag * sample_rate))` moves 0.034 to 3 samples and 0.035 to 4 (lag.py:64). A tie goes to the even number, so 0.025 becomes 2 samples and 0.035 becomes 4. The log gives the smallest and the largest lag in samples only (engine.py:483-485). No message names a lag that was moved, and the rows keep the values that the call gave.
3. *Time stamps.* A signal with `timestamps` and no `sample_rate` reads its window in the unit of the stamps and its lag in samples. `nmi.mi(nmi.Continuous(x, timestamps=t), nmi.Continuous(y, timestamps=t), window_size=0.01, lag=[0, 0.03, 3])` gives 0.009, 0.009 and 1.818. The call warns "Treating lag=0.03 as samples" and runs. `reference/USING.md:371` documents this reading.
4. *Time stamps with a pause.* The same call on stamps with one pause of 30 s stops with "time_vector length (3000) must match the number of data time points (2997)". The cut shortens the data and leaves the stamps.
5. *Two sample rates.* X has 100 Hz, Y has 50 Hz, and Y is X 0.06 s later. `lag=[0.03, 0.06]` gives 1.755 and -0.001, so the result puts the dependence at half the true lag. The engine takes the first sample rate that it finds (engine.py:476-482), and every array is cut by the same number of rows. Three readers found the fault with three sets of data.
6. *Spikes beside arrays.* In one call the arrays move by the rounded lag (0.02 s) and the spike times move by the exact lag (0.015 s).
7. *A lag that leaves no rows.* `nmi.mi(x, y, lag=5000)` on 3000 rows stops with "TypeError: unsupported operand type(s) for /: 'NoneType' and 'int'". With a window the text is "x is empty." A lag of NaN stops with "cannot convert float NaN to integer", and infinity with an `OverflowError`. `history_window=1000` on 500 rows gives a reason ("Offsets span -1000 to 0 and leave no valid samples in a series of 500 timepoints").
8. *An empty list and `None`.* `nmi.mi(x, y, lag=[])` returns the estimate of lag 0, and `sweep_grid={'lag': []}` stops with a reason. `lag=None` runs as lag 0.
9. *The key of a grid.* `nmi.dimensionality(x, sweep_grid={'lag': [0, 5]})` runs and adds a column `lag`, where `nmi.dimensionality(x, lag=1)` stops with "dimensionality() takes no `lag`". `coding_precision` does the same.
10. *A function over time.* `nmi.transfer_entropy(source=x, target=y, history_window=2, lag=0.03)` on signals with a clock counts `history_window` in steps and reads the lag in seconds. One call has two units. With the rate, `lag=0.02` gives 1.838 and `lag=2` gives 0 (G-09).
11. *The messages.* A lag that is no number is answered with "Use range(-10, 11), a list of integers or np.arange(...) for lags in seconds", also for rows without a clock. `nmi.Continuous(x)` without a clock warns that the unit of the lag is ambiguous, and a plain array with the same unit gets a log line only. F-14 has the words of the earlier form in these messages.

**Rule.** Ruling G-09 says what kind of setting the lag is in each call and how a lag that is a time is read. G-10 gives the check of a count, and G-30 gives the warning. The owner agreed to G-09 on 10 Dec 2026.

**Change.** F-32 comes before this step, because a lag of whole samples puts the starts of the windows on the stamps of a categorical signal (line B8 of the script).
1. *A call with a window.* The call applies the lag where the row plan places the windows in time, so that each signal is read on its own clock by the rules of the second table of G-09. The cut of the arrays by a number of rows (analysis/lag.py:107-116) cannot give these rows, because it knows no clock (B4 and B5). How the plan takes the lag is for the implementing session. The step changes the sentence of E-10 that the loop shifts the arrays as `analysis/lag.py` does.
2. *The windows stay.* A lag changes which windows meet. Each signal keeps the width and the step of its windows at lag 0, on both routes of the plan.
3. *A call without a window and a function over time.* The lag counts rows or steps. The one check of G-10 reads it, so a fraction stops the call with the reason. A function over time counts the steps of its grid, also for spike signals.
4. *What the call says.* The warning of G-30 (`_say_samples`, data/plan.py:668) names a lag that is read at another sample, with the lag that each signal read. The warning of `check_clocks` names the lag beside the window. The warning that the unit of a lag is ambiguous goes (lag.py:65-72), because the window of the same signal counts samples without a warning. The lines of the log on the unit of a lag (engine.py:483-489 and lag.py:51-54) say what the call does after this step.
5. *The record.* The result records the lag that each signal read (G-12).
6. *Nothing to read.* A lag that leaves no window or no row, a lag of NaN or infinity and an empty list stop the call before any work, each with its reason. This holds for the four functions.
7. *The key of a grid.* A function that takes no `lag` refuses the key of a grid (F-05, item 6).
8. *What stays.* `equalize_rows` keeps the first rows of each lag (A-03). `pairwise` with a lag estimates both orders of a pair (E-08). Spike times that a lag moves below zero stay legal inside the call.

**Tests.** One test for each row of the two tables of G-09, on data with a planted delay, so that the estimate is high at one lag only. Each test fails today, apart from the row on spike times. One more test checks item 2. A call with a lag builds the windows of the same call at lag 0, less the windows that the lag pushes off the ends.

**Pages.** `reference/USING.md:371`, `:450` and `:465` state the unit of a lag and the order of the signals. They follow, with `reference/MESSAGES.md` and the sentence of E-10.

**Numbers.** They change for a lag between two samples, for a lag on signals with time stamps and for signals with different sample rates. A lag that is a whole number of samples on signals with one sample rate gives the number of today (G-09, consequence 1).

**Done when.** In the lines B1, B2, B4, B5 and B6 of `established/lag_with_the_time_logic.py`, the column of `lag=` shows the estimates of the column of the moved clock. Both columns of B8 show 0.98. The lines C1 to C6 show the rule of G-09. The lines of `established/audit_reproductions.py` that start with F-24 show a refusal or the right lag.

---

### F-25 A count of samples and a duration follow one rule each

**Why.** W-01 of the plan gave a duration one rule: a window contains every sample whose stamp lies inside it, and the call says so once in the log. The readers found eleven places where a count or a duration follows another rule, or where the result records what the call did not use.

1. *A fraction of a count without a clock.* `nmi.mi(x, y, window_size=2.5, step_size=0.5)` on 300 samples builds 298 windows of 3 samples that step by 1 sample. The log says so at the info level. `result.repeats` records `row_span = 2.5` and `row_step = 0.5`. A grid over `window_size=[2.5, 3]` gives two equal rows.
2. *The step on two routes.* A step of 0.0125 s at 100 Hz becomes 2 samples (0.02 s) when the two signals start together, and stays 0.0125 s when Y starts 0.0073 s later. The same call builds 296 or 472 windows.
3. *The kind of a number.* `window_size=np.int64(2)` stops with "must be a positive number, got np.int64(2)", and `window_size=True` runs as a window of one sample (data/plan.py:109 and :117). A grid over `list(np.arange(2, 5))` stops, and a grid over `np.arange(2, 5)` runs. `history_window=2.0` and `stride=2.0` stop with "must be a whole number of steps, got 2.0" (data/offsets.py:249), and `lag=2.0` runs.
4. *Bins of spikes.* A window of 0.015 s with `bin_size=0.01` holds 2 bins, and a window of 5.0 with `bin_size=0.4` holds 13 bins of 0.385. No line of the log says so, and `row_span` keeps the given value.
5. *Four words for the unit of a count.* The messages and the pages count `history_window` in "steps", `stride` and `temporal_lag` in "samples", `exclusion_window` and the offsets of `custom_quantity` in "rows", and a lag in "timepoints".
6. *The period of a stream has four homes.* `grid.sample_clock` takes the mean of the intervals of one period. The owner agreed to this estimate on 8 Dec 2026 (W-13, "After the review"). engine.py:369, analysis/permutation.py:156 and data/processors/continuous.py:40 take the median. For a clock with jitter, a quantity over time then drops 3 of 599 rows and the log says that the signal reads between its samples. The blocks of a permutation test have 4995 rows where the window has 5000. Two more places measure a period on the stamps that they get: `RowPlan.reach` and `_margin` of data/plan.py. F-38 gave a chunk the period of the whole stream for its windows. The sinc kernel and `reach` still measure their own on the stamps of the chunk. With `interpolation_method='sinc'`, 101 of 101 chunks of 40 rows hold other values than the whole plan, by up to 0.04 on values with a standard deviation of 37. With `'linear'`, a window of 0.0305 s and a step of 0.01 s, the span of a row covers 6 rows in the whole plan and 5 rows in 18 of 102 chunks. Both counts are the same before the second round of `bugs`. A reader of that review found them. The audit ran them again.
7. *The warning about the first interval.* It says "The dataset uses the median" (continuous.py:155-161), and `reference/PARAMETERS.md:61` says the same. The windows use the mean of `sample_clock`.
8. *A sample rate beside time stamps.* `nmi.Continuous(x, timestamps=t, sample_rate=50)` on stamps of 100 Hz runs without a message and cuts the windows by the rate. A rate of twice the rate of the stamps stops with "No window is left ... a pause longer than 1.5 sample periods". A rate of 1000 beside stamps of 10 Hz stops with "Maximum allowed size exceeded". Neither text names the rate.
9. *`temporal_lag` of `dimensionality`.* A value at or above the number of samples stops with an error of torch or with "RuntimeError: ZeroDivisionError".
10. *The blocks of the split.* `Split(n_test_blocks=1000)` with 10 held-out rows makes 10 blocks without a message. `split_gap_fraction * block` is rounded to the even number, so a fraction of 0.25 on blocks of 2 rows leaves out no row.
11. *The offsets of `custom_quantity`.* An offset of -0.5 stops with "slice indices must be integers or None or have an __index__ method".
12. *A clock that is half a period late.* Two signals whose starts differ by up to half a period are cut by their sample numbers (data/plan.py:404). A signal whose clock is exactly half a period late then reads the later one of its two nearest samples. The reader of the grid takes the earlier one at a tie, as the owner decided (W-13, item 3). The lines B7 of `established/lag_with_the_time_logic.py` show it: a clock that is moved by half a sample in either direction gives the rows of no shift, and the reader alone gives the earlier sample.
13. *`min_coverage_fraction` at an exact product.* A window of a categorical signal is kept when at least `ceil(min_coverage_fraction * slots)` of its slots hold a label (`validate_window_coverage`, data/processors/categorical.py). In float numbers `0.07 * 100` is 7.000000000000001, so the count is 8. With 7 labels in each window of 100 slots and `min_coverage_fraction=0.07`, the call drops 59 of 59 windows and stops with "No window is left". With 8 labels it keeps all 59. The same holds for 0.55 with 55 labels. A reader of the review of the second round of `bugs` found it. The audit ran it again. Ruling G-26 covers a fraction that becomes a count.

**Rule.** Ruling G-11 keeps the items 1 and 2 as the planning settled them, so nothing changes there but the record of the result (G-12) and the level of the message (G-30). G-30 gives item 4 the same warning. The rulings G-10, G-22 and G-26 settle the items 3 to 11. Item 12 follows W-13, item 3. Item 13 follows G-26.

**Change.** Each item follows its ruling. `sample_clock` is the one home of the period. One check takes every whole number, also `np.int64` and 2.0, and refuses a bool.

**Numbers.** They change for a clock with jitter (item 6). A window or a step with a fraction keeps its numbers.

**Done when.** The lines of the script that start with F-25 show the record of the rows that the call used and one answer for every whole number.

---

### F-26 The call says which rows it leaves out

**Why.** Decision 2 of `CLAUDE.md` says that the library creates no samples by default and says so when it loses samples. The readers found ten places where rows, samples or spikes are left out and no line of the log and no warning gives the count, or where the count is wrong.

1. *The gap of the default split.* The default split leaves out half a block of rows on each side of every held-out block (`split_gap_fraction=0.5`). `nmi.mi(x, y)` on 300 rows trains on 244 rows and holds out 30. The log says "300 samples reach the estimator, 30 of them held out". The rows of the gap are named at the debug level only (training/split.py:129-132). With `Split(split_gap_fraction=5.0)` a call on 600 rows trains on 54.
2. *Two signals of different length under a window.* The grid starts at the latest start and ends at the earliest end (`reference/USING.md:386`). `nmi.mi(nmi.Continuous(x, sample_rate=10), nmi.Continuous(y[:300], sample_rate=10), window_size=1.0)` drops 100 of the 400 samples of X without a line. Two plain arrays of 300 and 250 rows with `window_size=5` give 49 windows and a retained share of 1.0. Without a window the same arrays stop with "The streams' rows do not line up", and `transfer_entropy` stops with another text. One input has three answers. The owner said on 11 Dec 2026 that two signals of different size have different rates, and that the rates should then be specified. The call cannot know which of the two holds, a shorter recording or another rate. Its message for two plain arrays of different length is therefore a warning that gives both counts and names `sample_rate` (principle 4, because the pairing of every row depends on the answer, and decision 1 of `CLAUDE.md`, because the call can run).
3. *Spikes after `duration`.* `nmi.Spikes(times, duration=20)` on spikes that last 30 s reads no spike after 20 s. 895 of 2700 spikes are gone, and no message counts them.
4. *The cap of the spikes of a window.* The warning of `max_spikes_per_window` gives the slots ("30 → 2 slots") and no count of spikes. In the check 1484 of 1712 spikes are dropped. The text starts with "SpikeWindowDataset:", the name of a class that no user writes.
5. *`equalize_rows` for a quantity over time.* `nmi.transfer_entropy(source=x, target=y, history_window=[2, 50], equalize_rows=True)` estimates on 350 rows for `history_window=2`. The log and the test of the small-sample warning use 398 (analysis/estimate.py:612-615, engine.py:1230-1235).
6. *A warning and a refusal say that a setting has no effect, although the setting changes the rows.* `nmi.mi(x, y, window_size=10, step_size=10, estimator=nmi.Estimator('ksg'))` reads 39 windows. With `training=nmi.Training(use_random_window_offset=False)` it reads 40 windows. The call then warns that this setting has no effect (engine.py:1174). The two calls give 1.2971 and 1.3577 bits on the data of `established/audit_reproductions.py`. They give 0.3347 and 0.3969 bits on the data of `established/separate_audit_reproductions.py` (its two lines "F-26, item 6"). A grid over the setting stops for this estimator with "sweep_grid varies 'use_random_window_offset', which nothing in this call reads". The same grid runs on 39 and 40 windows with the default estimator. The setting decides whether the plan keeps a spare step (data/plan.py:519 at commit `ae32624`), so it changes the windows and the number. A-10 says that such an estimator "reads the same rows as the trained estimators" (`5_api_pages_release.md:514`). It does so today, because the default estimator reads 39 and 40 windows as well. `tests/test_plan.py` checks that the plan of such a call keeps the step. An earlier form of this item took the spare step away from an estimator without a network. The separate audit of 13 Dec 2026 named the conflict with A-10, so that change is withdrawn.
7. *`create_dataset` against the call.* `nmi.data.create_dataset(x, y, window_size=10, step_size=10)` reports 40 windows where the default call reads 39. `reference/USING.md:513` sends the user to `create_dataset` to count the windows.
8. *A pair that is named twice.* `nmi.mi(z, pairwise=[(0, 1), (1, 0), (0, 1)])` returns two rows. The pair (0, 1) has `n_repeats = 2` and a spread of 0.
9. *A setting in a group and in the grid.* `nmi.mi(x, y, model=nmi.Model(hidden_dim=8), sweep_grid={'hidden_dim': [16, 32]})` runs the two values of the grid and drops the 8 without a message. A window or a lag that is written twice stops with "Write it once".
10. *A value that is not finite.* With the estimator `'ksg'`, one NaN value in a channel gives the estimate of the signal without that channel: 1.900 where the clean signal gives 2.534. The warning says "Every network that receives them produces NaN", and no network exists. The estimator `'gaussian'` returns NaN. A trained estimator returns no estimate. A call with a window stops with "x contains NaN values." A function of the user for `interpolation_method` that returns NaN gives an estimate without a message. F-23, item 3, is this item.

**Rule.** Ruling G-06 settles item 10, the rulings G-16 and G-17 settle the items 8 and 9, and ruling G-24 settles item 7. For the other items the call gives the count in a line of the log, and in a warning where the loss changes how the result is read (principle 4).

**Change.** Each item as the rule says. For item 6 a call whose rows a window cuts reads `use_random_window_offset` with every estimator. The warning about settings that have no effect leaves the setting out for such a call, and a grid over it runs. The rows stay as they are. `reference/MESSAGES.md:272` says that every setting of `Training` is listed for an estimator that trains nothing. It names this setting as the exception. For item 8 each written value runs as a configuration of its own (G-16). Item 9 runs after F-42.

**Numbers.** They change for item 10 with the estimator `'ksg'` (a call that ran now stops).

**Done when.** The lines of the script that start with F-26 show the counts. The first line "F-26, item 6" of `established/separate_audit_reproductions.py` shows the four counts of today and no warning about the setting. Its second line shows that the grid runs on 39 and 40 windows with both estimators.

---

### F-27 Three more settings have two names

**Why.** The decision of 4 Dec 2026 says that a setting has one name everywhere.

1. *The seed.* The argument of every function is `seed`. The schema, the record of a result, the log line and the docstring say `random_seed` (defaults.py:183, engine.py:944 and :1285, quantities.py:132). `sweep_grid={'random_seed': [1, 2]}` runs, and `sweep_grid={'seed': [1, 2]}` stops with "takes no key `seed`. It is an argument of every function." `nmi.mi(x, y, seed=True)` is answered with "Parameter 'random_seed' must be of type". `names.md` keeps `seed`.
2. *The device of the data.* `nmi.Training` has `dataset_device`. `nmi.data.create_dataset`, `RowPlan.build` and `data.arrays.storage_device` say `data_device`.
3. *Every window of a signal.* `nmi.data.create_dataset` has `validate_windows=True`, and `RowPlan` has `keep_every_window=False`, the same switch with the other sign. No reference page names either.

**Change.** One name for each, in the schema, the result, the messages, the tests and the pages. Decision 3 of `CLAUDE.md` says that a renamed setting keeps no alias.

**Done when.** `grep -rn "random_seed\|data_device\|validate_windows" neural_mi tests reference` prints nothing.

---

### F-28 More settings that a call accepts and does not read

**Why.** Principle 3 says that a setting that the chosen path does not read produces a warning that names it. F-23 has two cases. The readers found eight more.

1. With an estimator without a network, seven settings of `nmi.Output` give no warning: `track_embedding_spectrum`, `return_embeddings`, `track_embeddings`, `return_rotated_embeddings`, `rotate_each_epoch`, `return_rotation_matrices` and `track_train_mi`. `validation._unread_settings` lists no setting of `Output`. F-23, item 1, names one of the seven.
2. An unknown setting of a known augmentation is dropped. `augmentation_params={'gaussian_noise': {'sigma': 0.1}}` trains without that value and says nothing, where the setting is `std`. An unknown augmentation warns.
3. `nmi.Continuous(warn_bridged_fraction_above=...)` without an interpolation, and `gap_factor` for two signals that start together on a regular clock, are not read. `gap_factor=0.5` stops the call on the grid in time and changes nothing on the other route.
4. `nmi.dimensionality(x, y, channel_split_method='bogus')` runs. With a second signal the function reads no setting of the channel split, and only `n_channel_splits` stops.
5. `Split(n_test_blocks=..., split_gap_fraction=...)` with `split_method='random'`, and `Training(scheduler_params=...)` without a scheduler, give no warning.
6. `equalize_rows=True` in a call with one preparation does nothing and says nothing. The values 2 and `'yes'` count as true.
7. A setting that the caller writes with its default value is not reported. `nmi.Model(kernel_size=3)` with the default encoder gives no warning, and `kernel_size=5` gives one. `reference/MESSAGES.md:275` documents this. The group stores `None` for a setting that was not written, so the library can tell the two cases apart.
8. `nmi.transfer_entropy(source=x, target=y, history_window=2, both_directions=True, permutation=True)` returns one `p_value` beside `estimate_reverse_mean`. The test covers the direction from the source to the target only (E-09, "As executed"), and no message and no page says so.

**Change.** Each item gets the warning of principle 3, or the path reads the setting. Ruling G-14 settles item 7. A grid over such a setting stops, as today.

**Done when.** Each call of the list warns and names the setting.

---

### F-29 More messages that say what is not so

**Why.** Principle 5 says that a message is written for a first user, in the names of the library. The first rule of the owner on a wrong input is that the message says what makes the input right where the library knows it. F-14 has eleven items. The readers found these.

1. `nmi.Spikes(bin_size=0.5, max_spikes_per_window=10)` warns "With bin_size a window holds the counts of its bins, so nmi.Spikes() reads it." The text means that the record does not read it (data/processors/__init__.py:103-105). `reference/MESSAGES.md:254` names four of the six settings that the warning can name.
2. The warning about spikes at the start of a window counts the stored times that equal `padding_value`. With `padding_value=2.0` it says that 90 spikes are "exactly at the start of their window" and that a pad of 5% removes them (data/processors/spikes.py:213, data/plan.py:999-1001).
3. `nmi.mi(x, y, rigorous=True, output=nmi.Output(return_embeddings=True))` stops with "Call mi() on the pair whose embeddings you want." The call was `mi()`.
4. The warning "Rigorous fit uses the saturated gamma=..." names no configuration, repeat, lag or pair (analysis/ladder.py:439). E-06 gave every message of a fit one beginning.
5. The small-sample warning advises a dropout, a norm layer and a smaller network for a call with the estimator `'ksg'`.
6. The warning about dropped windows writes its remedy with the inner names: "The signal `given` ... nmi.Continuous(w, interpolation_method='linear', gap_factor=2.5)" (data/plan.py:863-897).
7. A wrong window is answered with the wrong place: "window_size in nmi.Continuous() of `x` must be a positive number", where `nmi.Continuous` has no `window_size`. A window longer than the recording stops with "Not enough samples (500) to build even one window of size 10000 with step 10000 across every shift in [0, 9999]."
8. `nmi.dimensionality(x, rigorous=True)` stops with "dimensionality() takes no `rigorous`. It is an argument of every other function but coding_precision()." The table of `reference/USING.md` gives the reason ("no ladder is defined for its curve"), and the call does not. `n_repeats` and `return_embeddings` of the same functions give their reason. Of 60 arguments of another function, 13 are answered with a list of the functions that do not take them.
9. Three hints lead away from the right name. `nmi.dimensionality(embedding_dim=[1, 2])` points to `nmi.Model(embedding_dim=...)`, where the argument is `embedding_dims`. `nmi.transfer_entropy(bidirectional=True)` asks "Did you mean `use_bidirectional`?", where the argument is `both_directions`. `nmi.mi(x_data=x)` asks "Did you mean `data`? It is an argument of custom_quantity()."
10. A group in the place of another group gets no hint. `nmi.mi(x, y, model=nmi.Training())` stops with "mi() takes `model` as nmi.Model(...)". The library knows that the value is a `Training` and does not name `training=`.
11. `nmi.Training(window_size=3)` stops with "It is an argument of mi(), conditional_mi(), ...". The message shows no call, where the message for a group, a record or a key of a grid shows one.
12. A wrong word has at least twelve forms of refusal, where F-14, item 3, counts five. No form names a near word: `critic='Separable'`, `optimizer='Adam'`, `units='nat'` and `Estimator('KSG')` get the list of the allowed words. `nmi.set_verbosity('DEBUG')` is the one place that reads capitals.
13. The functions outside the fourteen answer with Python. `nmi.data.create_dataset(x, y, window_size=5, max_epochs=5)` gives "got an unexpected keyword argument 'max_epochs'". `result.plot(config_idd=0)` gives "Line2D.set() got an unexpected keyword argument". `result.animate(fps=0)` gives a `ZeroDivisionError`. `result.get('estimate_maen')` returns `None`. `plot_sweep_curve(df, 'n_neighbour')` gives a `KeyError`.
14. `nmi.mi({'data': x}, y)` stops with "A call without y_data is not available for mi()", although the call has a second signal. `nmi.dimensionality({'x': x})` runs. A dict is no signal of the public form. F-07, item 7, is wrong where it says that no public call reaches this text.
15. The refusal of an encoder for rows without a time axis ends "or switch encoder to 'mlp' or 'linear'" (engine.py:1134). The library has no encoder `'linear'`. An image encoder on rows that are no images stops in torch.
16. Small faults of form: "Each window takes 1 samples", "1 of 59 windows were dropped", "This call trains 1 networks."
17. `reference/USING.md:690` says "The key `repeat_id` adds repeats", and the grid refuses the key. `paper.md:133-139` names `instantaneous_mi`, `block_mi` and `nmi.run(x, y, mode=...)`. The paper stays on `dev`, and P-13 waits for the owner.
18. `Results.keys()` returns an empty list for a result with two lags, because it leaves out every key that more than one row has (results.py:304-336).
19. A recording that is shorter than the window stops with "ValueError: Maximum allowed size exceeded", a message of numpy. `nmi.data.create_dataset(nmi.Continuous(x, timestamps=t), nmi.Continuous(y, timestamps=t), window_size=5.0)` on 300 samples at 100 Hz with a jitter gives it, and so do 3 samples with a window of 0.05 s. Other short recordings get a message of the library, such as "Not enough samples (2) to build even one window". A reader of the review of the second round of `bugs` found it. The audit ran it again.
20. `result.best` of a list of a difference quantity stops with "best ranks the configurations by their held-out MI, and this sweep has none. Its estimator trains no network." `nmi.mi_rate(x, y, history_window=[2, 4], half_window_x=1)` had trained 4 networks. `reference/USING.md:719` says of such a result "For a difference quantity, compare the sum of the held-out values of its terms". The audit met the text on 13 Dec 2026 (the line "F-29, item 20" of `established/separate_audit_reproductions.py`).

**Change.** Each text says what the library does, in the names of the call. The rule of `places.py` looks for a near name of the same place before it names another place. It also shows the call to write for an argument of a function.

**Tests.** The tests that match a text follow. `reference/MESSAGES.md` follows.

**Done when.** Each call of the list gives a text that a first user can act on.

---

### F-30 What the implementing session decided alone

**Why.** `HANDOVER.md` asks a session to stop where a step does not go as written. The readers compared every paragraph "As executed" with the code and with the answers of the owner. These points changed what a user sees or what the plan fixed, and the log of `HANDOVER.md` has no answer of the owner on them.

1. W-01: "A shift is an offset in time and goes to the nearest sample, as a lag does." The rule of the lag was no decision (F-24).
2. W-02: the plan of `create_dataset` does not move its windows, so it counts one window more than a default call (F-26, item 7).
3. W-05: a categorical signal has no check of its first interval. A continuous signal with the same stamps warns.
4. W-07: the streams are resolved in four places (engine.py:988 and :1177-1181, analysis/estimate.py:62-65, data/create.py:181). The step asked for one place (F-05).
5. X-09: `nmi.set_verbosity` keeps the integers 0 to 4. `nmi.set_verbosity(True)` therefore sets the level `'error'`, and `False` sets `'critical'`, where `verbose=True` of a call shows more.
6. The layers: `visualize/` is in layer 1 and `results` in layer 2, where the plan had them in the front and in layer 1.
7. P-04: the source distribution contains 89 files of `tests/`, among them `test_call_forms.py` and `test_docs_drift.py`, and no file of `reference/` (read). A user who runs the tests from it gets failures.
8. Seven commits of the branch change `neural_mi/` and add no entry to `CHANGELOG.md`. Six are the first commits of a step that has an entry later. `c77ed21` has none.
9. A-06: one configuration with three repeats draws the curves of all repeats. `reference/USING.md:181` describes it.
10. `nmi.mi(x, pairwise=True, permutation=True)` on one recording stops with "The pairs of the channels of one recording move together and leave no null to compute." `nmi.transfer_entropy(x, history_window=2, pairwise=True, permutation=nmi.Permutation(n_permutations=5))` runs and returns a p-value for each pair (1.0, 0.5 and 0.5). Ruling G-15 settles it: the null of the pairs of one recording is no null, so both functions stop.

**Change.** The rulings G-09, G-15, G-18, G-24, G-28 and G-29 settle the ten items.

---

### F-31 The smoothing function of the user is a setting of `nmi.Evaluation`

**Why.** The owner decided on 10 Dec 2026 that the option of F-09, item 13, stays and becomes a setting of `nmi.Evaluation`. The trainer takes a function that receives the list of the held-out values of the epochs so far, in nats, and returns the smoothed values (training/trainer.py:315 and :355). It uses the function for the early stop (line 554) and for the choice of the epoch (line 643). With such a function the trainer does not know how far the smoothing reaches, so it keeps a copy of the network for every epoch (line 516). `analysis/task.py:434` reads the key `custom_smoothing_fn`, and no call can write it.

**Rule.** Ruling G-13 settles the name: `nmi.Evaluation(custom_curve_smoothing=f)`.

**Change.**
1. The setting enters the group, the schema and `reference/PARAMETERS.md`.
2. A call that sets it together with `curve_smoothing_sigma` or `curve_median_window` warns that the two are not read (principle 3).
3. The check of the setting runs before any work. It tests that the value is callable and that it returns one value for each epoch of a short list.
4. A function travels to a worker as `custom_encoder` does. The step follows the rule of that setting for a function that cannot be sent.
5. The tests of the trainer stay (`tests/test_trainer.py:101` and `:312`, `tests/test_best_epoch.py:44`, `:67` and `:115`). One test reaches the function through `nmi.mi(..., evaluation=nmi.Evaluation(...))`.

**Done when.** `nmi.mi(x, y, evaluation=nmi.Evaluation(custom_curve_smoothing=f))` chooses its epoch from `f`.

---

### F-32 A categorical signal on a grid in time gets the labels of other samples

**Why.** Two readers tried to refute ruling G-09 on 10 Dec 2026, and one of their runs gave a wrong estimate for a categorical signal. The owner then asked whether the audit is complete. It was not, because no audit had tested the rows of a call on data with a known content. `established/rows_of_every_path.py` does this for 240 cases. It gives each sample a known value and compares each row with the written rule of its kind of signal. 164 cases follow their rule, among them all 33 cases of two continuous signals. The other 76 cases belong to two faults. This step has the first one, and F-33 has the second.

The reader of a categorical window has two causes of the fault (data/processors/categorical.py:186-198). A window holds the samples whose stamps fall in `[start, start + window_size)`, and the comparison has no tolerance. The slot of a label is the period that its stamp falls in. The starts of the windows are `np.arange(t_start, t_end, step)` (data/grid.py:89), and the grid starts on a sample of the first continuous or categorical signal (W-13, item 8). The labels of a signal on that clock therefore sit exactly on the starts of their slots. A stamp that is earlier than the start, by a rounding error or by jitter, puts the label into the slot before and the first label of a window into the window before.

1. *Rounding.* X and the labels have one clock at 100 Hz, and the labels start three samples later. 2958 of the 2997 starts are later than the stamp that they stand for, by up to 7.1e-15 s. With a window of one sample the call keeps 2904 of 2997 windows and gives no message. 39 rows hold the label of their own sample, and 2865 rows hold the label of the next sample. `nmi.mi` of X and the sign of X falls from 0.95 to -0.02 (the lines of `established/audit_reproductions.py` that start with F-32).
2. *Jitter.* X and the labels have the same time stamps, and a window holds 5 samples. Without jitter 400 of 400 rows hold the labels of the samples of X, because the signals are cut by their sample numbers. With a jitter of 0.1 % of a period no row does, and 292 rows have an empty slot. A jitter of 1 % leaves 2 right rows and a jitter of 5 % leaves 1. With a window of one sample and a jitter of 5 %, the call keeps 1664 of 2000 windows, and 1226 rows hold the label of their sample. Labels on a second clock that is 0.3 periods late are read right in 399 of 399 rows (part 3 of the script).
3. *Where the fault appears.* Parts 1 and 2 of the script show it in every situation that puts a categorical signal on a grid whose windows start on its stamps. The situations are another start on the same clock (93 of 399 rows with a window of 5 samples), a pause (102 of 400 rows, and 136 windows of one sample dropped although every signal has its samples), missing samples, time stamps that start at 1.7e9 (3 of 400 rows) and labels beside spikes (941 of 998 rows when the labels start three samples after the first spike). The default `encoding_method='majority_vote'` hides a part of the fault in a long window, because one label among many seldom changes the majority.
4. *The default encoding.* Part 4 of the script takes four classes of a slow signal at 30 Hz, with the same time stamps for both signals and a jitter of 1 % of a period. With a window of 15 frames, 10 of 600 rows hold another label than most of their frames. With 3 frames it is 122 of 3000 rows. With a window of one frame the call keeps 6799 of 9000 windows, and 348 rows hold another label. Without jitter no row does.

**Rule.** Ruling G-31. The audit did not check whether `origin/dev` has the fault.

**Change.** The reader of a categorical window places each label by G-31. One function decides which labels a window holds and in which slot, with the tolerance of the stretches.

**Tests.** The cases of parts 1 and 3 of the script, with the rule of G-31 for the slot of a label. A jitter of up to 5 % of a period changes no row of a categorical signal that shares its time stamps with a continuous signal.

**Numbers.** They change for every call of today that reads a categorical signal on a grid in time.

**Done when.** Every line of parts 1 and 2 of the script with a categorical signal says "right", after the rule of the script for a categorical window follows G-31. Part 3 shows 400 of 400 rows up to a jitter of 5 %. The lines of `established/audit_reproductions.py` that start with F-32 show the label of the same sample in every row.

**As executed.** The fault reproduced before the change. The script of the rows printed its recorded output. The lines of `audit_reproductions.py` that start with F-32 showed 2865 rows with the label of the next sample and an estimate of -0.02. After the change these lines show the label of the same sample in every row, 2997 of 2997 and 3000 of 3000 with the pause. The estimate is 0.91. The rule of the script for a categorical window follows G-31, and the docstring of the script says so beside its output of 10 Dec 2026. Parts 1 and 2 then give 216 of 240 cases that follow their rule. Before the change they gave 164. Every line of part 1 is right. The four lines of part 2 with a categorical signal that are not right fail in the rows of the spikes, with the counts of the same lines beside a continuous signal. F-33 has them. Part 3 gives 400 of 400 rows up to a jitter of 5 %, 2000 of 2000 with a window of one sample, and 399 of 399 for labels on a second clock 0.3 periods late. No line of part 4 has a row with another label. No case of the snapshot reads a categorical signal on a grid in time, so the snapshot does not change. The step went another way than its text in two points.

1. A label is placed by its time on the clock of its stretch and not by its raw stamp. The clock of a stretch is the line that `_fitted_clock` fits to its stamps. G-31 names `owned_samples` as its model, and `owned_samples` measures on this clock. Placed by the raw stamps, the labels on a second clock 0.3 periods late with a jitter of 5 % in both gave 395 of 399 right rows. The code before the change gave 399. With a jitter of 20 % they gave 308 of 342. The clock gives 399 of 399 and 340 of 342. A pause longer than 1.5 periods starts a new stretch, because a categorical signal has no `gap_factor`.
2. Two tests of `tests/test_data_processors.py` held the earlier rule, the slot that a stamp falls in. A window that starts midway between two samples now takes the samples from 0 s to 0.9 s, as a continuous window that starts midway reads the earlier sample. A label stamped 0.06 s early on a clock of 10 Hz keeps the slot of its clock, so no slot holds two labels. The tests of the step are in `tests/test_recorded_samples.py`. Nine of the thirteen tests of the slots failed before the change.

---

### F-33 A spike on the edge of a bin is counted on either side

**Why.** Part 2 of `established/rows_of_every_path.py` puts spikes beside a signal on a clock. A window of binned spikes takes the spikes with `start <= spike < start + window_size` (data/processors/spikes.py:55-56) and gives each spike the bin `floor(since_start / window_size * n_bins)` (data/processors/binned.py:77). Neither comparison has a tolerance, and the starts of the windows are `np.arange(t_start, t_end, step)`. A spike that lies on an edge, up to rounding, falls on either side.

1. One spike lies exactly on the first edge of each bin of 0.01 s, so each bin holds one spike. 660 of 1000 rows of 2 bins hold another count, such as 2 and 0. With 6 bins 143 of 333 rows do, and with 6 bins that step by 2 it is 785 of 998 rows.
2. In the situation with a second signal that is 0.3 periods late, some spikes of the test lie on an edge of a bin. 16 of 999 rows of 2 bins hold a spike in the bin beside its own.
3. Every other situation of spikes follows its rule: the same clock, bins of 0.02 s, a pause, times that start at 1.7e9 and spike times without bins.

The audit expects spikes on the edges of bins in recorded data, where the spike times lie on the clock of the recording system and a bin is a whole number of its periods. It did not measure recorded data.

**Rule.** W-13, item 1, gives the comparison of two times a small tolerance, "so that the rounding of a time stamp does not decide". The reader of a continuous window has it (`nearest_samples`, data/grid.py:177).

**Change.** A spike that lies on an edge of a bin or of a window, up to the tolerance of the stretches, belongs to the bin and the window that start there. W-11 keeps its rule for a spike on the start of a window of spike times.

**Tests.** The edge case of the script: one spike on the first edge of each bin gives one spike in every bin of every row.

**Numbers.** They change for a call whose spikes lie on the edges of its bins.

**Done when.** Every line of part 2 of the script says "right".

**As executed.** The fault reproduced before the change. Part 2 of the script of the rows printed its recorded lines. The new test found 308 of 500 rows of 2 bins with another count than one spike in each bin. After the change every line of parts 1 and 2 says "right", 240 of 240 cases. Parts 3 and 4 and `audit_reproductions.py` print what they printed after F-32. No case of the snapshot has spikes on the edges of its bins, so the snapshot does not change. The tolerance is the share of a period that the grid uses (`_PAUSE_TOLERANCE` in `data/grid.py`), taken of a bin for a binned window and of the window for a window of spike times. A spike within it before the start of a window of spike times is stored with the time 0, so the rule of W-11 for a spike on the start applies to it (`tests/test_window_start_spikes.py`).

---

### F-34 A call with several workers in a script without the `__main__` guard never returns

**Why.** `reference/USING.md:748` says that a script with `n_workers` above 1 needs a `__main__` guard, because each worker imports the script again. Part 3 of `established/mechanics_checks.py` runs a script without the guard that calls `nmi.mi(x, y, n_repeats=2, n_workers=2)` at its top level. The script has not returned after 40 seconds. Its workers print the error of Python about the bootstrapping phase, and no message of the library names the guard. In the audit a first form of this check waited ten minutes without a return. The audit did not check whether `origin/dev` does the same.

**Rule.** Principle 2: the library refuses what it cannot do, and the message gives the reason.

**Change.** The call stops with a message that shows the guard, as the page shows it. How the call notices the missing guard is for the implementing session.

**Tests.** A script without the guard ends within a few seconds with that message.

**Done when.** Part 3 of the script shows the message of the library and a return.

---

### F-35 The offset of the windows does not keep two signals paired, and a call does not say that it moves its windows

**Why.** By default the windows of the training rows start at a random offset at each epoch (`Training(use_random_window_offset=True)`). The owner said on 11 Dec 2026 what the offset is for. It is an augmentation of the training. With it the network still sees the same paired windows, each with a slightly different start, and the clock of both signals stays identical. A move of one signal against the other destroys information. `reference/USING.md:479` says the same: "X, Y and W therefore move together". Three parts of the code are as the owner describes them. The trainer draws one offset for every signal at each epoch (training/trainer.py:559-564). The evaluation reads the rows as they were before any move (trainer.py:485-492). `coding_precision` trains one network, freezes it and scores it on corrupted copies of those unmoved rows (analysis/precision.py:124-190), so the offset can change a precision only through the training.

The moved windows are still not paired in every call. The period of a signal is the time between two of its samples. A window of a signal that is read by its samples starts on the sample nearest to the moved start (item 12 of "The rule in detail", a detail of the author). The windows of two signals therefore stay paired only when the offset is a whole number of periods of both. The library does not draw the offset that way. For rows that are cut by sample number (the unfold route) it draws a whole number of samples of the first signal (`BundleShifter`, data/shifters.py:211-227). On a grid in time it draws any time inside one step (`GridShifter.random_shift`, shifters.py:270-273). Four scripts measure the items below: `established/moved_rows_of_every_path.py` (items 1 and 12), `established/offset_moves_both_signals.py` (items 2 to 6, 8 and 9), `established/offset_with_exact_pairing.py` (items 5, 7 and 8) and `established/offset_on_trials_with_gaps.py` (item 8). Two readers on a smaller model tried to refute the items on 11 Dec 2026. They found no number that differs from the scripts. The items 1, 5, 8, 10 and 11 have what they corrected. An earlier form of this step named windows that are aligned to events as the cause. Its two tests gave Y one sample for each window, so they showed this fault (item 6). Item 8 has what is left of the earlier cause.

1. *Where the moved windows stay paired.* The first script builds the moved rows of 37 cases from samples that hold their own time. It compares the distance between the starts of row i of two signals with the same distance in the unmoved rows. The moved rows stay paired at every offset in 14 cases. Nine are two continuous signals at one sample rate. Their rows are cut by sample number, or their samples lie at the same times on a grid in time, also with a jitter of 5 % or with missing samples. The other five are a slower signal that comes first and divides the faster one, spike times beside spike times, spike times beside an interpolated signal, and two cases with labels at one sample rate. In 23 cases some offsets move one signal against the other. Four situations cause them. With two sample rates, 40 of the 50 offsets of 100 Hz beside 20 Hz do so, by up to 40 ms, and 90 of the 100 offsets of 1 kHz beside 100 Hz. With spike times, or a signal that is read with an interpolation, beside a signal that is read by its samples, 192 to 200 of 200 drawn offsets do so, by up to 0.55 periods of the second signal. The spike windows themselves start exactly at the offset. With one sample rate on two clocks that lie a part of a period apart, the rows are cut on a grid in time once the two starts lie more than half a period apart. When Y starts 3.3 periods after X, 57 of 200 drawn offsets move one signal a whole sample against the other. When Y starts 3.5 periods after X, 107 of 200 do so. When Y starts 0.3 periods after X, the rows are cut by sample number and stay paired. With a categorical signal beside a continuous one on a grid in time, 101 of 200 drawn offsets do so by one sample, also on one clock. The window of a categorical signal holds the labels that are stamped inside it, and the window of a continuous signal starts on the nearest sample (F-32). With offsets that are a whole number of periods of every signal, 36 of the 37 cases keep every row paired. In 6 of them the only such offset is 0. The one case that stays unpaired is a categorical signal beside a continuous one on time stamps with a jitter of 5 %, where 4 of 5 such offsets move the labels a sample. That is the fault of F-32. In the cases with a categorical signal on a grid in time, a quarter to a third of the rows also miss the label of their first slot, at these offsets and in the unmoved rows (F-32).
2. *The rows of one case.* X has 100 Hz, Y has 20 Hz and the window is 0.05 s, so a row holds 5 samples of X and 1 sample of Y. At the offsets of 0 to 4 samples, row 10 of X holds the samples 50 to 54, 51 to 55, 52 to 56, 53 to 57 and 54 to 58. Row 10 of Y holds its sample 10 at every offset. With spike times as X, the spike window moves by the offset itself. Row 10 of Y holds its sample 10 up to an offset of 0.027 s and its sample 11 from 0.028 s on.
3. *The order of the two signals decides whether the rows move.* `nmi.mi(X, Y, window_size=0.05)` draws the offsets of 0 to 4 samples of X. `nmi.mi(Y, X, window_size=0.05)` draws the offset 0 at every epoch, because its first signal has one sample for each step. On the continuous test of item 6 the two orders give 0.36 and 1.76 bits. On the first recording of item 5 with a window of 0.05 s they give 1.04 and 1.94 bits, for an exact value of 2.
4. *The two routes move a slow signal in two ways.* On the unfold route a signal with one sample for each step never moves (shifters.py:216-218). On a grid in time it moves to its next sample when the offset is above 0.55 periods.
5. *What the fault costs on recordings without events.* Each line gives the default, `Training(use_random_window_offset=False)` and offsets that every signal follows. The third call uses a wrapper around the function that draws the offset.

   | Recording | Exact | Default | Offset off | Offsets that every signal follows |
   |---|---|---|---|---|
   | X at 100 Hz, Y at 20 Hz is the mean of the five samples of X of its period, plus noise. `nmi.mi(X, Y, window_size=0.1)`, 5 seeds | 4.00 | 1.96 | 3.90 (held-out 3.55) | 3.88 (held-out 3.68) |
   | The same signals, `window_size=0.2`, 3 seeds | 8.00 | 4.17 | 7.11 (held-out 6.05) | 6.99 (held-out 6.19) |
   | X and Y at 100 Hz, Y starts 3.3 periods after X. `nmi.mi(X, Y, window_size=0.1)`, 5 recordings | 2.08 | 1.89 (held-out 1.79) | 2.25 (held-out 1.73) | 2.04 (held-out 1.89) |
   | The same with a stronger dependence, 5 recordings | 4.86 | 4.08 (held-out 3.84) | 4.77 (held-out 4.02) | 4.59 (held-out 4.21) |
   | Spike times, and a signal at 100 Hz that counts the spikes of each of its periods. `nmi.mi(X, Y, window_size=0.05)`, 3 seeds | not known | 2.74 (held-out 2.71) | 3.78 (held-out 3.56) | 3.76 (held-out 3.68) |

   With two sample rates the default loses about half of the information. With two clocks at one sample rate it loses about a tenth. There 57 of 200 offsets move one signal by one sample, in windows of ten samples. On the first two-clock recording the call with the offset off reads above the exact value (2.25 for 2.08), so the third column is the comparison for the default. The fault costs nothing where the two signals change slowly against the longer period. When X at 100 Hz and Y at 20 Hz read one slow process, both orders of the signals give 0.89 bits for an exact value of 1.00.
6. *The two tests of the earlier form of this step.* One spike lies in each window of 50 ms, and Y at 20 Hz is the bin of 5 ms of that spike, so the exact value is 3.32 bits. `nmi.mi` gives 0.88 bits with the default and the diagnosis `'not_resolved'`. With the offset off it gives 3.09 bits. A continuous X at 100 Hz in windows of 5 samples, where the class of Y at 20 Hz sets which sample of the window is raised, carries 2 bits. The default gives 0.36 bits, and the offset off gives 1.84. `nmi.coding_precision` on the spike times gives 0.02 with the default, where 0.01 is right. Its baseline is 0.88 of 3.32 bits, so it scores a network that did not learn the relation. The offset has no part in the scoring itself, as the owner said.
7. *Where the moved windows stay paired, the offset does what the owner describes.* White noise in time on one clock has an exact value of 2.08 bits in windows of 10 samples. On 5000 samples, `nmi.coding_precision(x, y, window_size=10)` gives the precisions 2, 1 and 2 for three seeds with the default, and the same three with the offset off. The exact curve gives 2. The baseline is 2.05 bits with the default and 2.68 with the offset off. On 50000 samples both give 2 for two seeds. Two spike signals follow any offset exactly. When each spike of Y follows a spike of X by 5 ms with a jitter of 1 ms, `nmi.coding_precision(X, Y, window_size=0.05)` gives 0.008 s for three seeds with the default and with the offset off. The held-out value of `nmi.mi` is 3.59 bits with the default and 3.11 with the offset off, as means of three seeds.
8. *What is left: windows that are cut on the clock of trials.* The same two tests of item 6, with Y written on a clock that follows the offset, give 0.59 of 2 bits (Y at 100 Hz) and 0.68 of 3.32 bits (Y at 1 kHz) with the default. The offset off gives 1.84 and 3.08. Here the windows of X and Y stay paired, and both move against the trials. In the first test the class of a trial sets which of its 5 samples is raised. A window that starts 2 samples later holds the last 3 samples of one trial and the first 2 of the next, so the raised sample of a class lies at another place of the window. The rows at the offset 2 alone carry 2.30 bits, where the unmoved rows give 1.84. A network that trains at the offset 2 in every epoch reads the unmoved rows worse with each epoch: the first epoch of every call trains on the unmoved rows, and the held-out value after it is 0.57 bits. After the next four epochs it is 0.02, -1.47, -3.06 and -5.38. With the default the held-out value rises after an epoch at the offset 0 and falls after an epoch at another offset (0.57, 0.02, 0.65, -0.12, -0.53, -3.06, -3.69 and 0.18 for the offsets 0, 2, 0, 3, 2, 2, 2 and 0), and the call reports the network of the first epoch. On white noise the same run at the offset 5 rises from 0.02 to 1.13 bits in eight epochs and reaches 1.71, the held-out value of the call with the offset off (1.70). The loss needs the place of a sample inside its window to carry the information. In trials of 8 samples in which the class sets the level of every sample, the default gives 1.71 bits and the offset off gives 1.73, with a held-out value of 1.66 for both. The offset assumes that a window may start anywhere in the recording. The library cannot see in the signals whether that holds. The trials of this item and of item 6 follow each other without a gap. The owner said on 11 Dec 2026 that trials have gaps between them unless they are concatenated, that a window cannot join two trials across a gap, and that a shift then works only where it is allowed. `established/offset_on_trials_with_gaps.py` confirms it. With time stamps that have a gap after each trial, no row holds samples of two trials at any of 200 drawn offsets. A row whose moved window would leave its trial stays unmoved for that epoch (`GridShifter.windows_at`, data/shifters.py:282-301). A window that is a whole trial therefore never moves. The default then gives the estimate of the offset off, 1.81 of 2 bits for both, where the same trials without gaps give 0.42 with the default. Three forms of trials stay open to the loss. The first is trials that follow each other without a gap. The second is a window that is shorter than its trial, because it moves inside the trial. With two windows in a trial and the raised sample in the first, the default gives 0.26 bits and the offset off gives 0.76. The third is a call with spike signals only. A spike signal has no samples, so the library sees no gap, and at 88 of 200 offsets the windows of two spike signals move into the silence after a trial. Spike times beside a signal that is stamped inside the trials are held by that signal. The default then gives 3.01 of 3.32 bits and the right `coding_precision` of 0.01 in three recordings, as the offset off does. One more fact concerns trials with time stamps. The windows of a call lie on one grid for the whole recording, so a window as long as a trial keeps a trial only when the trial starts on that grid. With starts that lie 1.0 to 1.5 s apart, 4 of 200 trials keep their window, and the call warns that 496 of 500 windows were dropped. Rows that are built before the call keep every trial and never move (1.81 bits).
9. *A plan whose rows cannot move keeps a step for the offset.* `nmi.mi(Y, X, window_size=0.05)` of item 3 reads 5999 rows with the default and 6000 with the offset off. The two calls then draw different splits. On the slow process of item 5 their held-out values are 1.00 and 0.83 bits, and no row moves in either call. F-20, item 6, has the same for an estimator without a network.
10. *What the call says.* With `verbose=True` the log names the setting once, in the line of its default value ("Parameter 'use_random_window_offset' not specified. Defaulting to True.", validation.py:286-294). F-22 moves that line to the debug level. A call without `verbose=True` writes no line that names the offset. No line says that the windows move, also with `verbose=True`. The one warning of the calls of item 6 is the general one about a curve that does not rise above its noise.
11. *What the pages say.* "Window shifting" of `reference/USING.md` says that X, Y and W move together. It names windows that are aligned to a clock once, for the generators: "A windowed generator whose MI is known for its own windows needs shifting switched off". The part on `coding_precision` shows spike times in windows of 50 ms and does not name the offset. Two sentences on a grid in time are not what the code does. `reference/USING.md:479` and the docstring of `GridShifter.moves` (data/shifters.py:276-279) say that a shift of more than half a period moves a window to the next sample, where the reader moves it above 0.55 periods (`nearest_samples`, data/grid.py). `reference/PARAMETERS.md:184` says that rows one sample apart "move by a fraction of a sample" on a grid in time, where a continuous signal moves by whole samples. No page says how to give trials. The word stands in `reference/USING.md` only for the trials of the permutation test.
12. *What the offset can do in principle, and where it cannot help.* The owner asked on 11 Dec 2026 whether the cases of item 1 that are not paired can shift properly at all. They can. Each of them has offsets that land on a sample of every signal, and item 1 gives the result for these offsets. The clocks only decide how many such offsets lie inside one step: all 10 for two signals at 100 Hz with a window of 0.1 s, 10 for 100 Hz beside 20 Hz with a window of 0.5 s, 2 with a window of 0.1 s, and only the offset 0 with a window of 0.05 s. The owner also asked for a case in which the rule does not work. Two calls of part 5 of the first script are such cases, and in both the signals come without a clock. Two plain arrays of 5000 and 1000 samples with `window_size=10` are read at one sample rate. Row 3 holds the samples 30 to 39 of both, the call reads 99 rows from the first 990 samples of each and says nothing about the rest of X (F-26, item 2). If X has five times the rate of Y, every row pairs other times, moved or not. `nmi.Continuous(x, sample_rate=100.0)` beside a plain array of 1000 samples is read with one sample of Y for each second. The 999 rows of a window of 0.05 s hold 51 different samples of Y, and the call warns that the alignment can be meaningless. No offset repairs these rows, because the call does not know the clock of a plain array. The owner's words are "if both are not of the same size then there's different rate for each and should be specified".

**Rule.** Ruling G-32, from the owner's words of 11 Dec 2026 and `reference/USING.md:479`. Principle 4 for the items 4 and 5 of the change: what the library is doing goes to the logger. Principle 3 for a setting that the user gave and that cannot take effect. The default stays on, as the owner said on 11 Dec 2026 (the part "What waits for the owner").

**Change.**
1. One function gives the offsets that a plan draws, for both routes, by G-32. They are the whole multiples, inside one step, of the shortest time that is a whole number of periods of every signal that the call reads by its samples. A categorical signal on a grid in time follows them with the reader of G-31, so F-32 and F-37 come before this step.
2. The offsets are the same in both orders of the signals.
3. A plan whose only offset is 0 does not move. It keeps no step at its end, and `moves` answers no on both routes, so the split adds no step to the span of a row. When the user set `use_random_window_offset=True` by name, the call warns through `_warn_if_shift_windows_dead` with this reason (analysis/estimate.py:802-830). A default call says it in a line of the log.
4. A call that moves its windows says so in a line of the log. The line gives the offsets that the call draws and the setting that turns the offset off.
5. The warning about a curve that is not resolved names the offset when the rows of the call move.
6. "Window shifting" of `reference/USING.md` states the rule of G-32 in place of its two sentences on a grid in time. It says how to give trials: as rows that are built before the call, or with time stamps that have the gaps between the trials and a window that is a whole trial. It says that trials without gaps and windows shorter than a trial need `Training(use_random_window_offset=False)`, and the part on `coding_precision` says so as well. `reference/PARAMETERS.md:184` and the docstring of `GridShifter.moves` follow. `reference/MESSAGES.md` gets the entries of the two lines of the log and the new reason of the warning.

**Tests.**
- For every offset that a plan draws, row i of each signal starts as far from row i of the first signal as in the unmoved rows. The test covers the 37 cases of `established/moved_rows_of_every_path.py`, in both orders of the signals.
- A plan in which a signal has one sample for each step draws the offset 0 only, reads the rows of the plan without an offset and answers `moves` with no, on both routes.
- A call that moves its windows has the line of the log. A call that sets `use_random_window_offset=True` and cannot move its windows warns.
- The data of item 8 give the warning about the curve with the name of the setting.
- Trials with a gap after each, read with a window that is a whole trial, move no row at any offset.

**Done when.** The docstring of `established/moved_rows_of_every_path.py` holds the output of the script after the step. Nine of its lines have changed with F-32 and F-37. The offsets that a plan draws are those of the column "whole periods of every signal" of `established/moved_rows_of_every_path.py` in all 37 cases, and that column shows no offset that moves the signals apart. In `established/offset_moves_both_signals.py`, the lines a and b of part 2 agree with each other, and so do the lines a and b of part 3. In part 5 the default of the lines b and c reaches the estimate of their third column. In the parts 3 and 4 of `established/offset_with_exact_pairing.py` the default reaches the estimate of the third column.

---

### F-36 A long function is divided where that is easy

**Optional.** The owner decided on 11 Dec 2026 that no function has to be cut and that no limit holds. The owner's words are "we don't have to cut them, but if they can easily be done, then we can cut. i won't impose a strict limit". The step is therefore the last one, and each of its functions may be left as it is.

**Why.** The plan describes the finished code by the path of a call, by one home for each concept and by the layers. It has no rule on the length of a function. `established/package_shape.py` counts the lines of code of each function without its docstring. The median function has 7 lines, and nine of ten have at most 33. Ten functions have more than 100.

| Function | Lines of code | Branch points | Parameters | A step that changes it before |
|---|---|---|---|---|
| `_library_critic` (models/factory.py:219) | 320 | 95 | 3 | F-10, item 7 |
| `animate_training` (visualize/animate.py:33) | 282 | 81 | 14 | F-02, item 2 |
| `run_dimensionality_analysis` (analysis/dimensionality.py:462) | 179 | 52 | 16 | none |
| `_estimate` (engine.py:1079) | 177 | 58 | 2 | F-05, F-06 and F-20 |
| `diagnose` (training/epochs.py:357) | 173 | 40 | 6 | none |
| `Trainer.train` (training/trainer.py:429) | 173 | 34 | 3 | F-10, item 27 |
| `resolve_call` (engine.py:858) | 170 | 68 | 27 | F-05 and F-20 |
| `run_precision_analysis` (analysis/precision.py:59) | 158 | 23 | 8 | F-23, item 2 |
| `plot_embeddings` (visualize/plot.py:483) | 142 | 33 | 7 | none |
| `_halves` (analysis/dimensionality.py:179) | 108 | 32 | 8 | none |

**Rule.** The owner's decision of 11 Dec 2026. What counts as easy is the reading of the audit in the items 2 and 3 below.

**Change.**
1. Do this step after every other step, because six of the ten functions change before.
2. Divide a function where its jobs already stand as blocks that follow each other and share few names. Each part becomes a function of the same module, with a name that says its job.
3. Leave a function as it is where a division needs a new interface or many names that are passed along. The entry of the changelog says which functions were left.
4. Nothing that a user sees changes: no message, no order of the checks and no number.

**Tests.** The suite passes without a changed test. The snapshot of S-02 keeps every number.

**Done when.** The output of `established/package_shape.py` is in its docstring again, and the entry of the changelog names each function that was divided and each that was left.

---

## After the review of the batch `bugs`

The audit checked the batch `bugs` on 11 Dec 2026 (the part "The reviews of the batches"). Its probes found the two steps below. Both give wrong rows today, so they belong to the batch `bugs`.

### F-37 A categorical window reads the samples that a continuous window reads

**Why.** F-32 gave the reader of a categorical window a function of its own, `grid.slotted_samples`, by the first form of ruling G-31. A label goes into the slot whose start is nearest to its time on the line fitted to the stamps of its stretch, and into the later slot at a tie. The reader of a continuous window, `grid.nearest_samples`, has another rule. It finds the two samples around a start in the stamps. It then reads the nearer one on the fitted line, or the earlier one when the start lies up to 0.55 periods after it. `established/labels_beside_their_samples.py` counts the rows in which the two readers disagree. Each sample holds its own number, so a row shows which samples it holds. F-32 made every case of the script better. Each item gives the count of today and the count of the code before the batch.

1. *One row in twenty holds the label of the next sample.* A label that lies 0.45 to 0.5 periods after the start of a slot goes into that slot. A continuous window with that start takes the sample before the start. Part 1 gives X and the labels the same time stamps, as two channels of one device have them. With time stamps at 100.02 Hz, a jitter of 1 % of a period and a window of 0.01 s, 1000 of 19996 rows hold the label of the sample after the sample of X. With a window of 0.05 s it is 200 of 3999 rows. The windows step by 0.01 s and the samples by 0.009998 s, so the start of a window moves through every place between two samples. Before the batch 10988 of 19887 rows held the label of the next sample. Time stamps at 100 Hz with a jitter of 5 % give no such row today, because every start lies on a sample. This is the case that F-32 tested.
2. *Labels on a second clock.* Part 2 puts the labels and a continuous W on one clock, d periods after the clock of X, with a jitter of 1 % of a period. For d of 0.46, 0.48 and 0.499, no row of 799 holds the labels of the samples of W. Each row holds the labels of the samples one later. For d up to 0.44 and from 0.52 on, every row holds them. Before the batch no row held them for any d from 0.46 to 0.7.
3. *Windows are dropped when the time stamps of a stretch do not lie on one line.* `slotted_samples` takes the labels whose stamps lie around a window. It places each label by its time on the fitted line. Where the line lies more than half a period from a stamp, the label falls into a slot beside its own or outside the window. When each interval is 10 ms with a noise of 2 %, the stamps lie up to 1.30 periods off their line. X beside a second continuous signal keeps 19995 windows of one sample. X beside the labels keeps 18397. When the rate of the clock falls by 0.2 % over the recording, the stamps lie up to 3.33 periods off their line. X beside the labels then keeps 7347 of 20019 windows. A window of 5 samples has an empty slot in 2534 of 4003 rows. Before the batch the call kept 20001 windows of one sample there. 8263 of them held the right label. The continuous reader stays within one sample of the nearest one on such stamps, because it chooses between the two samples around a start.
4. *What it costs.* `nmi.mi(X, labels, window_size=0.01)` with white noise as X and its sign as the label has an exact value of 1 bit (part 4). On a regular clock the call gives 0.99 bits. At 100.02 Hz with a jitter of 1 % it gives 0.84 bits, where it gave 0.16 before the batch. When each interval has a noise of 2 %, it gives 0.83 bits and keeps 13245 of 19995 windows, where it gave 0.22. The call gives no warning about the dropped windows. `reference/USING.md` says that the line about them is a line of the log and that it becomes a warning when the call keeps less than half of its windows.
5. *The page.* `reference/USING.md` says that a label goes into the slot whose start is nearest to its time, "as a continuous window starts with the sample nearest to its start". The two rules differ in the band of item 1.

**Rule.** Ruling G-31 in its form of 11 Dec 2026. Principle 1 asks for one place that says which sample a start reads. W-13, item 3, gives the rule of that place.

**Change.** One function says which sample a start reads, for a continuous and for a categorical signal. The first slot of a categorical window holds the label of the sample that `nearest_samples` reads at the start of the window. The next slots hold the labels of the samples that follow it in the stretch. A slot without a sample stays empty. A label after a hole keeps its place in time: the next slot whose start reads a sample is filled in the same way. `slotted_samples` goes, or it calls that function. The rule of `established/rows_of_every_path.py` for a categorical window follows the ruling. The docstring of that script gets its output after this step.

**Tests.** The cases of parts 1 and 2 of the script. For each kind of time stamps, every row of the labels holds the labels of the samples of X. The call keeps the windows that two continuous signals keep. The tests of F-32 follow the ruling. Its rule for a start midway between two samples stays: the window takes the earlier sample first.

**Pages.** `reference/USING.md` and the row of `encoding_method` in `reference/PARAMETERS.md` state the rule of a label. `CHANGELOG.md` gets the entry.

**Numbers.** They change for a call that reads a categorical signal on a grid in time whose windows do not start on its samples.

**Done when.** Every line of part 1 of `established/labels_beside_their_samples.py` shows "next 0" and no row with an empty slot. The two counts of kept windows of each line agree. Every line of part 2 shows 799 rows. `established/rows_of_every_path.py` gives 240 of 240 with the rule of the ruling. The paragraph **As executed** records the lines of part 4.

**As executed.** The faults reproduced before the change. Part 1 of `established/labels_beside_their_samples.py` printed its recorded lines, with "next 1000" at 100.02 Hz and 18397 of 19995 windows for intervals with a noise of 2 %. Part 2 printed 0 rows for d of 0.46, 0.48 and 0.499. `slotted_samples` stays and calls `nearest_samples`. Each window first fills its slots from the sample that its start reads. Only a window whose start reads no sample, or whose stretch ends inside it, reads the starts of its other slots. A categorical signal ends a stretch at a pause of 1.5 periods, as before, because it has no `gap_factor`. After the change every line of part 1 shows "next 0" and no row with an empty slot. The two counts of kept windows agree in every line. Every line of part 2 shows the labels of the samples of W in 799 of 799 rows. The four lines of part 4 give 0.99 bits and keep every window (20000 of 20000, 19995 of 19995, 19998 of 19998 and 19995 of 19995). Part 3 changed as well. Labels 0.44 periods late now hold other rows than the whole plan in 35 of 113 chunks, as the continuous signal does. Labels 0.48 periods late hold other rows in no chunk. F-38 has these lines. `established/rows_of_every_path.py` gives 240 of 240 with the rule of the ruling. Its part 3 gives every kept row the labels of the samples of X up to a jitter of 20 % of a period. No line of its part 4 has a row with another label. Its docstring has the new output. `established/audit_reproductions.py` prints the same 117 lines before and after the change. Eleven new or changed tests of `tests/test_recorded_samples.py` fail on the code before the step. Four tests that F-32 changed keep their rows under the amended ruling. Only their names or comments changed. No case of the snapshot reads a categorical signal on a grid in time.

---

### F-38 A chunk reads the rows of the whole plan

**Why.** A rigorous call cuts its rows into chunks with `RowPlan.cut` (data/plan.py). The docstring of `cut` says: "The chunk is built by the route of this plan, so its rows are these rows." The third pass found that the chunks follow each other and hold the same rows in each signal (the part "What the audit covers and what it does not"). The review of the batch `bugs` compared the rows of a chunk with the same rows of the whole plan, on a grid in time. A chunk holds other rows in three cases.

1. *A spike a rounding error before the first window of a chunk.* Since F-33 a spike less than a millionth of a bin before the start of a window counts in that window. `_cut_in_time` cuts a spike signal to `[start, end)` of the chunk without that tolerance, so the first row of the chunk loses the spike. Part 1 of `established/spikes_on_edges_after_the_fix.py` puts one spike one float number before the start of every window. With a window of 0.02 s all 40 chunks of 50 rows then hold another first row than the whole plan. With a window of 0.05 s all 15 chunks do. Both counts hold for binned spikes and for spike times. Before the batch no chunk did, because the whole plan counted such a spike in the window before. The fault is new with F-33.
2. *Labels near the middle between two starts.* Since F-32 a label is placed by its time on the line fitted to the stamps of its stretch. A chunk fits that line to its own stamps. With labels 0.48 periods late and a jitter of 5 % of a period in both clocks, 76 of 113 chunks of 40 rows hold other rows than the whole plan with a window of one sample (1385 rows). With a window of 5 samples it is 8 of 22 chunks (part 3 of `established/labels_beside_their_samples.py`). Before the batch no chunk did. The fault is new with F-32.
3. *A continuous signal at the edge of its rule.* The reader of a continuous window uses the same line. With a continuous signal 0.44 periods late and the same jitter, 35 of 113 chunks hold other rows than the whole plan with a window of one sample (340 rows). The code before the batch gives the same count.

The audit did not measure what the three cases do to a rigorous estimate. Case 1 changes one row of a chunk. The cases 2 and 3 need a second clock near the place where the rule of the reader changes. That place is 0.5 periods late for labels and 0.45 periods late for a continuous signal.

**Rule.** The docstring of `RowPlan.cut`. W-13, item 1, gives the tolerance of case 1.

**Change.**
1. `_cut_in_time` keeps every spike that a window of the chunk reads, with the tolerance of the readers of F-33.
2. A chunk reads its samples on the clock of the whole plan and not on a line fitted to its own stamps.

**Tests.** The lines of the two scripts, in the form of `test_a_chunk_reads_the_rows_of_the_whole_when_windows_reach_across_missing_samples`.

**Numbers.** The rungs of a rigorous call change where a chunk read other rows than the whole plan.

**Done when.** Part 1 of `established/spikes_on_edges_after_the_fix.py` and part 3 of `established/labels_beside_their_samples.py` show 0 chunks in every line.

**As executed.** Both faults reproduced before the change. Part 1 of `established/spikes_on_edges_after_the_fix.py` printed its recorded lines, 40 of 40 and 15 of 15 chunks. After F-37, part 3 of `established/labels_beside_their_samples.py` showed other rows in 35 of 113 chunks for labels and for a continuous signal 0.44 periods late with a window of one sample. Every other line of part 3 showed 0 chunks. `_cut_in_time` keeps the spikes up to a millionth of a window before the first start. That is the tolerance of a window of spike times. It covers the millionth of a bin of a binned window, because a bin is no longer than its window. A chunk reads its samples on the clock of the whole plan in four parts. The whole plan records the period and the fitted clock of each stream of samples in its rows (`rows()['clocks']`). `cut` gives each stream of a chunk the part of that clock that belongs to its samples, in the new field `clock` of `Stream`. The two datasets of samples take the period and the clock from it (`_SampledStream._set_clock`). `nearest_samples`, `owned_samples` and `slotted_samples` take the clock as an argument. A chunk of a chunk takes the part of the clock of its parent. The engine cuts a plan in that way when a call keeps fewer rows than the plan holds (`equalize_rows`), before the ladder cuts its chunks. A part of a longer stream gives no warning about its first interval. Its first interval is no edge of the recording. The part uses the period of the longer stream. `_cut_in_time` and `_cut_time` of `data/plan.py` became one function that returns the stream of the chunk. `_clock` of the same module became `_stamps`, because `clock` now names the fitted clock. After the change every line of part 1 and of part 3 shows 0 chunks. Part 2 of the spike script prints what it printed before (F-23, item 10). Every other line of the label script prints what it printed after F-37. Two more tests check a chunk of a plan cut before and the moved rows of a chunk. On the code before the step they found other rows in 22 of 74 chunks and in 29 of 113 chunks. Ten of the twenty new tests fail on the code before the step. No case of the snapshot cuts a plan on the grid in time, so the snapshot does not change.

---

### F-39 A label that is slower than the window belongs to one window

**Why.** A categorical window has one slot for each period of its labels and at least one slot. When the labels are slower than the windows, a window has one slot. That slot is longer than the window. `grid.nearest_samples` reads the label nearest to the start of a window at any distance inside a stretch. Every window between two labels therefore holds a label. One label is held by several windows. `min_coverage_fraction` drops none of them. Before the batch `bugs` a window held the labels that are stamped inside it. The call dropped a window without a label and warned. Item 11 of "The rule in detail" has the sentence: "Its window is built from the recorded labels that fall inside it, and a slot without a label stays empty." Ruling G-31 replaced it for every kind of labels. The owner was not asked ("The check of the rulings against the written rules"). No script of the audit had labels that are slower than the window, so two reviews did not see the fault. Three scripts measure the items below: `established/labels_slower_than_the_window.py`, `established/labels_under_each_reading.py` and `established/which_window_holds_a_slow_label.py`.

1. *Which windows hold a label today.* The call is `nmi.data.create_dataset(X, nmi.Categorical(labels, timestamps=t), window_size=0.5)` with X at 100 Hz and one label every 2 s on a clock. Before the batch the call kept 99 of 399 windows, the 99 with a label stamped inside them. It warned that 300 windows were dropped. Today it keeps 399 of 399 windows. One label is held by up to 4 windows. A window starts up to 1.02 s from the stamp of its label. The call gives no warning about its windows. The three encodings share one reader (`_window_labels`, data/processors/categorical.py) and give the same rows here (part 4 of the first script).
2. *The sentence of the plan cannot come back for labels on a clock.* Part 1 of the second script reads labels by their stamps as item 11 is written, from the start of a window to its end. On the time stamps of X, a window then starts with the first sample of a continuous window in 196 of 399 windows. On a second clock that is 0.3 periods early, it does so in none. This is the fault that F-32 repaired. The reader of today gives the samples of a continuous window in every window of the 20 cases of that part. F-39 therefore changes nothing for labels on a clock that is at least as fast as the window.
3. *What the fault costs.* The call is `nmi.mi(X, nmi.Categorical(labels, timestamps=t), window_size=0.5)` with one label of two classes every 2 s. A row that holds the right label carries 1 bit. The call gives 0.14 bits when X answers each label for 0.3 s. It gives 0.45 bits when the label starts a state of X that holds until the next label. It gives 0.60 bits when the label is a sample of a state of X that changes about every 6 s (part 2 of the first script).
4. *Two readings give each label one window.* The first gives a label to the window whose start is nearest to it. This is the reading of a continuous window (item 3 of "The rule in detail"). It is also the reader of today with one condition: a slot is no longer than the window. The second gives a label to the window that it falls in, as item 11 is written. The two choose another window for a label in the last 45 % of a window and for a label just before a start. The third script builds the rows of both readings by hand and gives them to `nmi.mi`. Each cell of the table gives the bits of the first reading against the bits of the second.

   | The place of the label | X answers each label for 0.3 s | The label starts a state of X | The label is a sample of a state of X |
   |---|---|---|---|
   | 0.005 s before a start | 1.00 against 0.00 | 1.00 against 0.00 | 0.90 against 0.87 |
   | 0.15 s after a start | 0.99 against 0.99 | 0.99 against 0.99 | 0.99 against 0.99 |
   | 0.40 s after a start | 0.97 against 0.80 | 1.00 against 0.78 | 0.79 against 0.97 |

5. *A label just before a start.* The grid starts on the first sample of X at or after the latest start of the signals. When the labels begin after X, the first label therefore lies up to one sample of X before the first start. Labels on a clock whose period is a whole number of windows then all lie just before a start. The second reading gives each of them to the window that ends there. In part 2 of the second script every such label lies 0.49 to 0.50 s after the start of its window. The library before the batch read them in this way. The call of item 3 then gave 0.00, 0.00 and 0.92 bits.
6. *The two readings at a label period near the window.* With one label every 0.5 s that lies 0.40 s after a start, the reader of today gives each window the label that is stamped 0.09 to 0.11 s before its start. Labels at least as fast as the window are therefore read by the first reading today. Under the second reading a label period of 0.51 s would be read in another way than a label period of 0.5 s.
7. *`min_coverage_fraction` and its message.* The owner kept the setting for a categorical signal in the twelfth answer. The plan records that it "says how much of a window must have a label" (`README.md:1328`). Today every window holds a label, so the setting drops none. Before the batch the message said of the 300 windows without any label: "A lower min_coverage_fraction, as in nmi.Categorical(y, min_coverage_fraction=...), keeps them." No value keeps such a window, because a kept window holds one label at least.
8. *A continuous signal that is slower than the window.* It keeps 398 of 398 windows. One sample is held by up to 4 of them. The owner decided the reading of a continuous window (the items 1 to 3 of "The rule in detail", the tenth answer). The log of that call has the sentence "A window starts up to 1.01561 away from the first sample that it reads". F-39 does not change this reading.

**Decided.** The owner chose reading a on 12 Dec 2026, with the word "a" for the table below. The owner decided on 11 Dec 2026 that the step runs now, as a third round of `bugs`. The table stays as the record of the two readings.

| | a. The window whose start is nearest to the label | b. The window that the label falls in |
|---|---|---|
| The written rule | Item 3 of "The rule in detail" reads a continuous window in this way. Item 7 says of a stream that is slower than the grid: "Every sample is used once" | Item 11, as it is written |
| A label just before a start (item 5) | The window that starts there. 1.00, 1.00 and 0.90 bits | The window that ends there. 0.00, 0.00 and 0.87 bits |
| A label 0.15 s after a start | 0.99 bits for each meaning | The same window and the same bits |
| A label 0.40 s after a start | The next window. 0.97, 1.00 and 0.79 bits | Its own window. 0.80, 0.78 and 0.97 bits |
| Labels on a clock, whatever their period | One reading (item 6) | Two readings, with the change at a label period as long as the window |
| What the step changes | One condition of the reader of today | The reader of the code before the batch, for these labels |

The audit suggested a. When the labels begin after X on a clock whose period is a whole number of windows, reading b gives 0.00 bits for two of the three meanings. Reading a is the reading that every other signal on a clock has in the library. It costs 0.18 bits in one cell of item 4, where the label is a sample of a state and lies late in its window.

**Rule.** Item 11 and the meaning of `min_coverage_fraction` settle that a window without a label of its own holds none, and that the call drops it and says so. Decision 2 of `CLAUDE.md` asks for the message. No written sentence settles which window holds a label that is slower than the window. Item 11 says b. The reading of every other signal on a clock says a. The owner decided for a on 12 Dec 2026. The reach of a window is judged as `grid.nearest_samples` judges a time, on the clock of the stretch (W-13, "As executed"). Item 8 of "The rule in detail" asks for this: the nearest sample must stay the same from row to row when the stamps have jitter.

**Change.**
1. `grid.slotted_samples` gets one condition for labels whose period is longer than the window. A window holds the label that its start reads only when the label lies at most 0.55 windows before the start or less than 0.45 windows after it, on the clock of its stretch. These are the two bounds of `grid.nearest_samples`, with the window in the place of the period. With a step as long as the window, each label is then held by one window. With a shorter step it is held by every window whose start lies within these bounds. The implementing session chooses the mechanism.
2. The message about dropped windows gives a window without any label as a cause of its own. It names no value of `min_coverage_fraction` for such a window.
3. Ruling G-31 gets the limit of this step. `established/rows_of_every_path.py` gets cases with labels that are slower than the window.

**Tests.** With one label every 2 s on a clock and a window of 0.5 s: each label is held by one window, for labels just before a start, 0.15 s after a start and 0.40 s after a start. It is held by five windows with a step of 0.1 s. The call drops the other windows and names the cause. The three encodings give the same rows. A test with one label every 0.5 s shows that such labels are read as before. Each test of the changed reading fails on the code before the step.

**Pages.** The paragraph on a categorical window in `reference/USING.md`, the row of `min_coverage_fraction` in `reference/PARAMETERS.md`, and the message in `reference/MESSAGES.md`. `reference/INTERNALS.md` and `reference/TESTING.md` follow.

**Numbers.** They change for a categorical signal with fewer than one label for each window. The snapshot did not change with F-32, so it has no such case.

**Done when.**
1. Part 1 of `established/labels_slower_than_the_window.py` shows for both lines of labels that one sample is held by up to 1 window, and a warning about dropped windows.
2. Part 2 of that script gives, for the call, the bits of reading a in `established/which_window_holds_a_slow_label.py` within 0.05 bits: 1.00, 1.00 and 0.90 for a label on the start of a window, and 0.99 three times for a label 0.15 s after it.
3. Part 4 of that script shows for the labels every 2 s on a clock that each encoding keeps 99 or 100 of 399 windows. Part 1 shows that a window starts at most 0.02 s from the stamp of the label that it holds. The review of the third round corrected this item on 13 Dec 2026. Its first form asked that no label of a row is stamped outside its window. Under the reading that the owner chose, a label just before a start belongs to the window that starts there.
4. In part 2 of `established/labels_under_each_reading.py` the line "today" of each of the four cases with a clock equals the line "today with a slot no longer than the window".
5. Part 1 of that script and every line of `established/labels_beside_their_samples.py` print what they print today.
6. `python -m pytest` passes, the snapshot does not change, and the documentation site builds.

**As executed.** The fault reproduced before the change. Parts 1, 2 and 4 of `established/labels_slower_than_the_window.py` and the whole of `established/labels_under_each_reading.py` printed their recorded lines. `slotted_samples` takes the window as the keyword `window_size`. `_window_labels` passes it the window of the call. The function applies the condition to every start that it reads. The step went another way than its text in one point. The condition applies when the window is shorter than one period by more than a hundredth of a period. W-13, "As executed", gives `samples_in` this tolerance: "`samples_in` now takes a duration within a hundredth of a sample of a whole number as that number." Read as a period that is longer than the window, the condition changes labels whose measured period lies a fraction of a percent above the window. A clock at 100 Hz whose rate falls by 0.04 % or by 0.2 % over the recording measures 0.010002 s and 0.01001 s. With a window of 0.01 s on these stamps of `established/labels_beside_their_samples.py`, X and the labels then keep 19418 of 20003 and 7192 of 20019 windows, where two continuous signals keep 20003 and 20019. These stamps lie up to 0.67 and 3.33 periods off the clock of their stretch. The condition measured on the stamps keeps 15923 and 12258 windows. Item 5 of **Done when** asks that the script prints what it printed before. With the tolerance every line does. `samples_in` and `slotted_samples` read the hundredth from one constant, `_WHOLE_TOLERANCE`. Items 1, 2, 4, 5 and 6 of **Done when** hold. Part 1 of the first script shows for both lines of labels that one sample is held by up to 1 window, with a warning about dropped windows. The call keeps 100 of 399 windows for the labels on a clock and 93 of 397 for one label every 1 to 3 s. Part 2 gives 1.00, 1.00 and 0.88 bits for a label on the start of a window and 0.99, 0.99 and 0.98 bits for a label 0.15 s after it. In part 2 of the second script the line "today" equals the line "today with a slot no longer than the window" in the four cases with a clock. Part 1 of that script and every line of `established/labels_beside_their_samples.py` print what they printed before. Item 3 holds in its first half. Part 4 of the first script shows 100 of 399 windows for each encoding. It counts 52 of the 100 held labels as stamped outside their window. These labels lie up to 4.0 ms before the start of the window that holds them. The labels of part 4 lie on the starts of the windows with a jitter of 2 ms, because the grid starts on the sample of X at or after the first label. Reading a gives a label just before a start to the window that starts there (the row "A label just before a start" of the table under **Decided**). The item expects the labels 0.15 s after a start. In part 2 of the second script, the line "today with a slot no longer than the window" of the case with one label every 1 to 3 s changed from 92 to 31 windows. The script applies its own condition on the stamps after the reader of the library. That reader now applies the condition on the clock of the stretch. These stamps lie on no clock (F-40). The two calls of `slotted_samples` in that script pass the window, because the function needs it. In part 2 of the first script the call gives 0.88 bits for a label that is a sample of a state, where the rows built by hand give 0.96. Both hold the same labels. The rows built by hand lie on the grid of X beside X. That grid starts 0.05 s before the grid of the call. The message about dropped windows counts a window without a label as a cause of its own (`StreamDrop.unlabelled`). For the labels of part 1 on a clock it says "299 of 399 windows were dropped (75%). The signal `y` has no label in 299 of them." It names no value of `min_coverage_fraction` for these windows. The categorical dataset keeps the number of the filled slots of each window as `filled_slots`, because the plan reads it. Ruling G-31 has the limit. `established/rows_of_every_path.py` gives a categorical window the limit in its rule and has a part 5 with 24 cases of labels that are slower than the window. All 240 cases of parts 1 and 2 and all 24 cases of part 5 follow their rule. On the code before the step, the two cases of part 1 with labels at half the rate and a window of 1 sample broke the rule. No case of part 5 followed it there. The record of `established/rules_as_checks.py` changed in 3 of 638 calls. All three are the calls with one label every 2 s, one for each encoding. They kept 79 of 79 windows before the step and keep 20 of 79 after it. The field **Numbers** of the step names them. The checks give 196 failures before and after the step. `established/audit_reproductions.py` and `established/moved_rows_of_every_path.py` print the same 117 and 44 lines before and after the step. Twelve of the 15 new tests of `tests/test_recorded_samples.py` test the changed reading or the message. Each of them fails on the code before the step. The other three are guards. They check that the three encodings give the same rows, that labels as fast as the window keep their reading and that a window within a hundredth of a period of one period holds the sample that its start reads. The first two pass on the code before the step. The third fails there only because `slotted_samples` takes no `window_size` before the step. `python -m pytest` gives 3267 passed and 2 skipped. No case of the snapshot reads a categorical signal that is slower than the window, so the snapshot does not change. The documentation site builds without a warning.

---

### F-40 The user says that labels are read at their time stamps

**Why.** The reader of a categorical window reads its signal as samples on a clock. It measures one period, the mean of the intervals near the median interval (`grid.sample_clock`). A window has one slot for each period. A pause longer than 1.5 periods ends a stretch. Inside a stretch the reader gives one label to each slot, on the clock that it fits to the stretch (`grid.slotted_samples`). Labels at irregular times do not fit this reading. Events and the labels of trials are such labels. The sentence of item 11 read them as they were recorded. The library before the batch `bugs` did the same. Ruling G-31 replaced the sentence ("The check of the rulings against the written rules"). That sentence cannot read labels on a clock (F-39, item 2). No one reading of the plan therefore serves both kinds of labels.

1. *What the reader of today does with labels at random times.* Part 3 of `established/labels_under_each_reading.py` gives 658 labels random times, about one every 0.3 s, beside X at 100 Hz, with a window of 0.5 s. 93 labels are held by no window and 27 by two. 98 held labels are stamped outside their window, by up to 0.20 s. 163 labels that are stamped inside a window are not held by it.
2. *Each encoding.* Part 4 of `established/labels_slower_than_the_window.py` runs the three encodings on such labels. Today the label of a row of `'majority_vote'`, the default, is stamped outside the window of the row in 108 of 348 rows. `'probability'` and `'full_trajectory'` hold 112 labels from outside their window and leave out 128 labels from inside it. Before the batch every row of `'majority_vote'` and of `'probability'` held exactly the labels that are stamped inside its window, in 323 of 323 rows. `'full_trajectory'` left out 158 of 664 labels, because two labels can fall into one slot and a slot keeps one. No message said so.
3. *One label every 1 to 3 s.* Today each such label is held by up to 6 windows (part 1 of that script). Before the batch each was held by the one window that it is stamped in, in 97 of 97 rows of part 4. With the change of F-39 a window can hold such a label from several windows away, because the reader chooses the nearest label on a fitted clock and these stamps follow no clock (part 4 of `established/labels_under_each_reading.py`: 52 of 63 held labels lie far from their slot, the farthest 5.36 slots away).
4. *No call says that the labels lie on no clock.* The call on the labels at random times gives no warning and no line of its log about their time stamps.
5. *A count that tells the two kinds apart.* Part 4 of `established/labels_under_each_reading.py` counts the held labels whose stamp lies more than 0.8 slots before the time of their slot or more than 0.7 slots after it. A slot is one label period long and at most as long as the window. The count is 0 in 22 cases on a clock: the time stamps of X, a second clock from 0.5 periods early to 0.46 periods late, a clock at 100.02 Hz, missing labels, a jitter of 5 % of a period, clocks at 30 Hz and at 40 Hz, and one label every 2 s. It is 19 to 91 in five cases on no clock. In a sixth case one more label stands a third of a period after a label of a clock at 10 Hz. The count is then 30 of 1995. These 30 labels lie up to 0.90 slots from the time of their slot.
6. *The offset of the windows.* Ruling G-32 counts a categorical signal among the signals that a call reads by their samples. Labels that are read at their stamps follow any offset, as spike times do. F-35 follows this step.
7. *Two labels in one slot.* Under `'full_trajectory'` a window has one slot for each label period. A label goes into the slot that its stamp falls in. Labels at random times can fall into one slot in pairs. `established/two_labels_in_one_slot.py` builds the rows of five ways to treat such a slot by hand. With 666 labels at random times, about one every 0.3 s, and a window of 0.5 s, 323 windows hold 664 labels. Two labels fall into one slot in 123 of these windows. Where one of the two stays, 158 of 664 labels are left out. Where such a window is dropped, 123 windows go with 369 labels. The second part of the script has 6666 events of two classes. X answers each event for 0.15 s. The rows give 1.09 and 1.25 bits with two seeds where the later label stays, 1.35 and 1.31 where the earlier one stays, 1.54 and 1.50 where a slot marks each class that falls into it, and 1.82 and 1.79 where a slot counts the labels of each class. No exact value is known here. A higher estimate means that the rows keep more of what the events say about X. `'probability'` gives 0.58 bits and `'majority_vote'` 0.43 bits on the same windows.

**Decided.** The owner chose column A on 12 Dec 2026, with the word "A" for the first table below. On 13 Dec 2026 the owner chose way c of the second table. The two tables stay as the record of the ways.

| | A. The user says it | B. The library tells from the time stamps | C. A categorical signal is a signal on a clock |
|---|---|---|---|
| The call | `nmi.mi(X, nmi.Categorical(labels, timestamps=t, reading_method='timestamps'), window_size=0.5)` | `nmi.mi(X, nmi.Categorical(labels, timestamps=t), window_size=0.5)`, as today | The same call |
| What chooses the reading at the stamps | The setting | A test of the time stamps with a threshold | Nothing |
| A default call on labels at random times | It runs as today and warns. The warning counts the labels and names the setting | It reads the labels as they were recorded. A line of the log says so | It runs as today and warns |
| What it agrees with | Decision 1 of `CLAUDE.md`: "The library does not decide for the user." A continuous signal asks for another reading in the same way, with `interpolation_method` | The library before the batch, where such labels needed no setting | The reader of today |

The second table compares five ways to fill a slot that two labels fall into (item 3 of the change). The owner asked on 12 Dec 2026 which ways the library has. The numbers are those of item 7. The call is `nmi.mi(X, nmi.Categorical(labels, timestamps=t, reading_method='timestamps', encoding_method='full_trajectory'), window_size=0.5)`. The owner chose way c on 13 Dec 2026. The owner's words are "c it's, as long as it's made consistent with the rest of the library".

| | What the slot holds | Labels that are left out | The estimate with two seeds | What it follows or changes |
|---|---|---|---|---|
| a. The later label stays | One label | 158 of 664 | 1.09 and 1.25 bits | The code before the batch did this. The call warns with the count |
| b. The earlier label stays | One label | 158 of 664 | 1.35 and 1.31 bits | The call warns with the count |
| c. The slot counts the labels of each category | Every label that falls into it | None | 1.82 and 1.79 bits | A bin of a spike signal counts its spikes in this way. A slot with two labels is then no one-hot vector, so the sentence of `reference/PARAMETERS.md` on this encoding changes for `'timestamps'`. On a clock a slot holds one label, so no row of `'clock'` changes |
| d. A window with such a slot is dropped | | 123 of 323 windows go, with 369 labels | 1.45 bits on the 2017 other rows | The call counts the dropped windows |
| e. The call stops | | | | Decision 1 of `CLAUDE.md` lets the library refuse only what it cannot do. The call can run |

The audit suggested c. It leaves out no label and gives the highest estimate. A mark in place of the count gives 1.54 and 1.50 bits. The audit had suggested the later label on 12 Dec 2026, before it measured the ways. Which of a and b keeps more depends on whether X follows a label or comes before it.

The owner's condition is that way c is consistent with the rest of the library. The list gives each place of the library that way c follows and each sentence that changes with it.

1. *A count in a slot.* A bin of a spike signal holds the number of its spikes. The comment of data/processors/binned.py says "Every spike of a window counts, so no cap." A slot of labels holds the number of its labels of each category in the same way.
2. *One definition for both readings.* `encode_categories` is the one home of the three encodings, and both routes of a row plan call it. It defines `'full_trajectory'` once: a slot holds the number of its labels of each category. Under `'clock'` a slot holds one label at most. Its vector is then the one-hot vector of today, so no row of a call without the setting changes.
3. *Every label counts once.* Under `'timestamps'` the encodings `'majority_vote'` and `'probability'` take every label of a window once (item 2 of the change). Way c does the same for each slot. No label is left out, so a slot with two labels needs no message. Decision 2 of `CLAUDE.md` asks for a message where samples are lost.
4. *`min_coverage_fraction`.* It counts the slots with a label under both readings. A slot with two labels is one such slot.
5. *The input scaling.* The encoders leave every row of a categorical signal as it is (`SCALING_OF_KIND`, data/processors/__init__.py). The step does not change this. A count of labels has no unit, as a one-hot vector has none.
6. *The sentences that say what a row consists of.* Six places say that a row of a categorical signal is a one-hot vector or a share: the row of `encoding_method` in `reference/PARAMETERS.md`, the sentence of `reference/USING.md` on the input scaling ("A categorical stream consists of one-hot vectors or probabilities"), the comment above `SCALING_OF_KIND`, the docstring of `_report_rows` (analysis/estimate.py) and the docstrings of `encode_categories` and of `CategoricalWindowDataset`. Each of them names the count after this step.

**Rule.** The owner's choice of 12 Dec 2026 gives the setting and the warning of a default call. The list gives the written sentence for each other part of the change.

1. *The name and the values of the setting.* "A choice of how a step is done ends in `_method`." (`names.md:743`, the row of `encoding_method`, with the role `_method` at `names.md:331`). The step is the reading of the labels of a window. A value is in lower case with underscores (rule 1 of the values, `names.md:1401`). `'timestamps'` is the word that the records have for the time stamps of a signal (decision 4 of `CLAUDE.md`). The owner saw the name `reading_method` and the value `'stamps'` on 11 Dec 2026, marked as a suggestion.
2. *The reading at the time stamps.* Item 11 of "The rule in detail": "Its window is built from the recorded labels that fall inside it, and a slot without a label stays empty." The reader of the code before the batch did this (`_window_labels`, data/processors/categorical.py at `da39d55`).
3. *The start of a window.* W-13, item 1, gives the comparison of two times a small tolerance, "so that the rounding of a time stamp does not decide". F-33 gave it to spike times.
4. *The two messages.* Decision 2 of `CLAUDE.md`: "When it loses samples, it says so." Principle 4 makes each a Python warning, because it changes how a result should be read.
5. *The count of the warning.* The two bounds of the reader, 0.55 and 0.45 of a slot (W-13, "As executed"), and the quarter of a period that item 2 of "The rule in detail" gives the stamps of a clock. The count changes no row.
6. *What a slot holds when two labels fall into it.* No written sentence covers the point. The owner chose way c on 13 Dec 2026.

**Change.**
1. `nmi.Categorical` gets the setting `reading_method`. Its values are `'clock'`, the default, and `'timestamps'`. `'clock'` is the reader of today with the change of F-39.
2. Under `'timestamps'` a window holds the labels that are stamped from its start to its end. A label that is stamped less than `_PAUSE_TOLERANCE` of the window before a start belongs to the window that starts there. `'majority_vote'` and `'probability'` take every such label. `min_coverage_fraction` counts the slots with a label, as today. No clock is fitted for this reading.
3. Under `'timestamps'` and `'full_trajectory'` a label goes into the slot that its stamp falls in, counted in label periods from the start of the window. A slot holds the number of its labels of each category (way c). A slot with two labels of one category holds 2 in the column of that category. A slot without a label stays empty. `encode_categories` gives this one definition of `'full_trajectory'` for both readings, and the six sentences of the list under **Decided** name the count. The call leaves out no label and gives no message for such a slot.
4. A call with `'clock'` warns when held labels lie far from their slot, by the count of item 5 of the **Why**. The warning gives the count and the number of the held labels. It says that the call reads a categorical signal as samples on a clock. It names `nmi.Categorical(..., reading_method='timestamps')`.
5. A chunk of a rigorous call holds the labels of the whole plan under both values (F-38). The moved rows of a call are read in the same way, because `GridShifter` windows every signal again with the reader of the plan.
6. `tests/public_surface.txt` is written again with `python -m tests.test_public_surface`.

**Tests.** Under `'timestamps'`: with labels at random times every row of `'majority_vote'` and of `'probability'` holds exactly the labels that are stamped inside its window. A row of `'full_trajectory'` holds every label that is stamped inside its window. A slot with two labels of one category holds 2 in the column of that category. A slot with one label of each of two categories holds 1 in each of the two columns. Under `'clock'` every slot of a row sums to 0 or to 1. One label every 1 to 3 s is held by the one window that it is stamped in. A label on the start of a window belongs to that window. A chunk holds the rows of the whole plan. Under `'clock'`: the warning of item 4 appears for the six cases on no clock of part 4 of `established/labels_under_each_reading.py` and for none of its 22 cases on a clock. Each test fails on the code before the step.

**Pages.** `reference/USING.md` says what the two readings are and when a user needs `'timestamps'`. Its sentence on the input scaling of a categorical signal names the count. `reference/PARAMETERS.md` gets the row of `reading_method`. Its row of `encoding_method` says that a slot of `'full_trajectory'` holds the number of its labels of each category. `reference/MESSAGES.md` gets the two warnings. `reference/INTERNALS.md` and `reference/TESTING.md` follow.

**Numbers.** No number of a call without the setting changes. Such a call gets a warning where its labels lie off a clock.

**Done when.**
1. Part 5 of `established/labels_slower_than_the_window.py` prints eight of the nine lines that part 4 printed on `da39d55`, up to the last piece of each line. The docstring of the script has these lines. The ninth line is the line of `'full_trajectory'` on labels at random times. It shows the numbers of the line of `'probability'`: 323 rows that hold exactly the labels stamped inside their window, 664 held labels, and no label that is stamped inside a kept window and not held.
2. Part 3 of `established/two_labels_in_one_slot.py` prints that every row of the call equals the row that the script builds by hand with a count in each slot. On the reader of `da39d55`, where the later label stays, 200 of 323 rows equal these rows.
3. Part 4 of that script shows "the call names `reading_method`: yes" in its six lines for one label every 1 to 3 s and for labels at random times. It shows "no" in its three lines for one label every 2 s on a clock.
4. A call on each of the 22 cases on a clock of part 4 of `established/labels_under_each_reading.py` gives no warning that names `reading_method`. A call on each of its six cases on no clock gives it.
5. `established/labels_beside_their_samples.py` prints what it prints today. None of its calls names `reading_method`.
6. `python -m pytest` passes, the snapshot does not change, and the documentation site builds.

**As executed.** The fault reproduced on the code after F-39. Part 4 of `established/labels_slower_than_the_window.py` printed its recorded lines for the labels at random times. Its part 5 printed that the library has no setting `reading_method`. Part 3 of `established/labels_under_each_reading.py` gave 93 labels that no window holds and 27 that two windows hold. Part 1 of `established/two_labels_in_one_slot.py` gave two labels in one slot in 123 of 323 windows. `nmi.Categorical` has the setting `reading_method` with the values `'clock'` and `'timestamps'`. Its default is `'clock'` (`defaults.PROCESSOR_DEFAULTS`). `resolve_stream` refuses another value with a message in the form of the message about an unknown encoding. Under `'timestamps'`, `grid.stamped_samples` gives each window the labels that are stamped in it and the slot of each. The edges of a window and of a slot have a tolerance of a millionth of the window and of a period, as the bins of spikes have since F-33. A label beyond the last slot goes into the last slot. This happens when `samples_in` counts the window as a whole number of periods within a hundredth of a period. `two_labels_in_one_slot.py` builds its rows by hand in the same way. `encode_categories` takes the labels with one more axis, the labels of one slot. Under `'full_trajectory'` it counts the labels of each category in each slot (way c). A slot of `'clock'` holds one label, so its vector is the one-hot vector of before. The six sentences of the list under **Decided** name the count. `min_coverage_fraction` counts the filled slots under both readings (`filled_slots`). No clock is fitted under `'timestamps'`. The whole plan records the period of every stream of samples together with its clock (`rows()['clocks']`). The clock of such a stream is `None`. A chunk takes the period of the whole stream, so its slots are the slots of the whole plan. In a check where each chunk measured its own period, 12 of 13 chunks of 40 rows held other rows than the whole plan. Two points of the step needed a reading. A stream with `'timestamps'` always takes the grid in time, as a stream with an interpolation does. The route by sample number gives a window the labels of its samples. Item 2 of the change asks for the labels stamped inside the window. The grid starts on a sample of the first signal that is read on a clock. Item 10 of "The rule in detail" says: "The grid starts on a sample of a regularly sampled stream wherever one exists." Labels read at their time stamps lie on no clock. The sentence of `reference/USING.md` on the start of the grid now says this. The warning of item 4 is raised once for a call, where the plan builds its rows (`_warn_labels_off_clock` of data/plan.py). It counts the labels of the kept windows. The dataset counts the far labels of each window (`far_from_slot`). Way c gives no message for a slot with two labels, so `reference/MESSAGES.md` gets one new warning where the field **Pages** names two. Items 1 to 4 and 6 of **Done when** hold. Part 5 of the first script prints the eight lines of `da39d55` up to their last piece. Its line for `'full_trajectory'` on labels at random times gives 323 rows that hold exactly the labels stamped inside their window, 664 held labels and no label that is stamped inside a kept window and not held. The docstring of the script has its output after the step. Part 3 of the second script prints that 323 of 323 rows equal the rows built by hand. Part 4 of the first script shows "yes" in the six lines for one label every 1 to 3 s and for labels at random times. It shows "no" in the three lines for one label every 2 s on a clock. A test makes a call on each of the 28 cases of part 4 of `established/labels_under_each_reading.py`. The 22 cases on a clock give no warning that names `reading_method`. The six cases on no clock give it, with counts from 19 of 782 to 91 of 661 labels. `python -m pytest` gives 3309 passed and 2 skipped. The snapshot does not change. The documentation site builds without a warning. Item 5 holds in its first sentence only. `established/labels_beside_their_samples.py` prints what it printed before. But 8 of the 14 calls of its part 1 warn and name `reading_method`. They are the calls with both windows on the four kinds of stamps that lie 0.67 to 3.33 periods off one line. These are intervals of 10 ms with a noise of 1 % or 2 % and a rate that falls by 0.04 % or by 0.2 % over the recording. Every row of these calls holds the labels of the samples of X. The count finds 927 to 3236 of about 20000 labels far from their slot. The stamps of these clocks drift away from the line that the reader fits to them, so the reader takes samples up to about a period away from the start of a window. None of the 22 cases on a clock of part 4 of `labels_under_each_reading.py` drifts in this way. The count stays as the step writes it. The owner is asked. A second kind of labels on a clock reaches the count as well. With one label every 2 s, a window of 0.5 s and a jitter of 10 % of a period, 4 of 99 labels count as far. A slot is then as long as the window, so the count allows a quarter of a window for the jitter. Item 2 of "The rule in detail" allows a quarter of a period. Up to a jitter of 5 % of a period no label counts. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 196 failures before and after. `audit_reproductions.py`, `moved_rows_of_every_path.py`, `rows_of_every_path.py` and `labels_under_each_reading.py` print the same lines before and after the step. Of the 39 new tests, 17 fail on the code before the step. The other 22 are the cases on a clock of the warning. They check that no warning appears. `tests/public_surface.txt` has the new field. `tests/test_setting_names.py` lists `reading_method` with the settings whose name ends in `_method` (`names.md:743`).

---

## The findings of the separate audit of 13 Dec 2026

The owner ran a separate audit of the branch `streamlined` and gave its list to the audit on 13 Dec 2026. The list has fifteen findings and three places where a step of this file would work against the library. The audit ran every finding as a call before it wrote a step. `established/separate_audit_reproductions.py` has the calls and prints one line for each. It takes about 50 seconds. Fourteen findings reproduce as the list states them. Finding 4, on a grid over `sample_rate`, reproduces as a wrong message and as no wrong number. The audit then read the code for the cause of each finding and searched the plan for the written sentence on its subject. None of the fifteen findings was in this file before. The line numbers of this part refer to commit `ae32624`.

Each step restores a sentence of the plan or of the pages. The audit first brought four points to the owner as open, because no sentence of `plan/` covered them or two sentences disagreed: F-45, the third item of F-48, F-49 and F-50. The owner answered on 13 Dec 2026 that the library has a rule for the first and for the third, and that the rule is then applied. The audit then found the rule of the pages for the second as well. F-50 belongs to the release. The three places where this file works against the library are in the part "The check of the rulings against the written rules".

| Finding of the list | What the run shows | Step |
|---|---|---|
| 1. Equalisation removes the channels of a spike signal | It reproduces. The matrix is 2 x 2 where the call has 2 x 3 pairs | F-41, item 1 |
| 2. The pairs of transfer entropy ignore the equalisation | It reproduces. The two history windows read 399 and 396 rows | F-41, item 2 |
| 3. A grid over `bin_size` gives one estimate for two bin sizes | It reproduces for a function over time. A function that cuts windows gives the two estimates | F-42, item 1 |
| 4. A grid over `sample_rate` uses the wrong time step | A message names a categorical signal that the call does not have. No number is wrong | F-42, item 3 |
| 5. A grid passes an estimator that `dimensionality()` and `coding_precision()` refuse | It reproduces | F-43 |
| 6. The matrix of the pairs differs from the dataframe | It reproduces in 1 of 3 pairs of two calls | F-44 |
| 7. KSG reports a negative value | It reproduces for a plain estimate. Three other kinds of call report 0 | F-45 |
| 8. A permutation test without a permutation | It reproduces. 21 of 21 null values equal the estimate | F-46 |
| 9. The settings of a result name an estimator that did not run | It reproduces | F-47, item 1 |
| 10. A merged result has the settings of its first configuration | It reproduces | F-47, item 2 |
| 11. The settings of a result leave out the permutation test and `equalize_rows` | It reproduces. `n_repeats` is left out as well | F-47, item 3 |
| 12. The figure and the summary depend on the order of a list | It reproduces. The announced number of networks depends on the order as well | F-48, items 2 and 3 |
| 13. A quantity of one term refuses returned embeddings | It reproduces for four calls | F-48, item 1 |
| 14. The pages promise more parallel work than a call does | It reproduces. A list of three lags opens no pool of workers | F-49 |
| 15. The tag `v1.0.0` exists | It exists in the local repository and on `origin` | F-50 |

### F-41 `equalize_rows` cuts rows for spike signals and for the pairs of a function over time

**Why.** `equalize_rows=True` gives every point of a grid that changes the rows as many rows as the point with the fewest has. Two kinds of call do something else.

1. *A list of lags on spike signals.* `nmi.mi(nmi.Spikes(a, bin_size=0.25), nmi.Spikes(b, bin_size=0.25), pairwise=True, window_size=0.5, lag=[0.0, 0.1], equalize_rows=True)` with 2 neurons in `a` and 3 in `b` returns a matrix of 2 x 2 with 4 pairs. Without `equalize_rows` it returns 2 x 3 with 6 pairs. The third neuron of Y is gone. No message says so. With the spike signal as X and a continuous signal of 400 samples as Y, the same arguments stop with "ValueError: Maximum allowed size exceeded". `engine._lagged_streams` cuts every stream to the first items of the shortest X (engine.py:491-493). The items of an array are its samples. The items of a spike signal are its neurons. The count of X is then 2, so every other stream keeps its first 2 items. Two spike signals with 2 neurons each lose nothing there. `engine._equalized` then gives both of their lags 35 rows, where they have 39 and 35 without the argument.
2. *The pairs of a function over time.* `nmi.transfer_entropy(x, history_window=[1, 4], pairwise=True, equalize_rows=True)` on 400 samples estimates on 399 and 396 rows. The log says "every point of the grid keeps its first 400 rows". The same call with `source` and `target` in place of the pairs estimates on 396 and 396 rows. `engine._equalized` counts the rows of each point on its plan. For the pairs of a function over time that plan holds the 400 samples, because each pair builds its rows afterwards (`pairwise._offset_pairs`).

**Rule.** A-03, "The cut to the same number of rows": "With `equalize_rows=True` every point of a sweep keeps as many rows as the point with the fewest rows has. A point keeps its first rows". Its paragraph "As executed" has "`equalize_rows` counts the rows of each point of a grid on its plan before any training (`engine._equalized`) and passes the smallest count to every point." Decision 2 of `CLAUDE.md` covers the lost neuron: "When it loses samples, it says so."

**Change.**
1. `_lagged_streams` measures and cuts only a stream whose items are its samples. A spike signal keeps every neuron. `_equalized` gives the lags of spike signals the same number of rows, as it does today for two spike signals with the same number of neurons. The docstring of `_lagged_streams` follows.
2. `_equalized` counts the rows that the pairs of a function over time build. The count that it passes on cuts the rows of each pair. The line of the log gives that count.

**Tests.** A list of lags on two spike signals with 2 and 3 neurons has every pair, with and without `equalize_rows`. A spike signal beside a continuous signal runs with `equalize_rows=True` and gives every lag the same number of rows. Every history window of a pairwise call estimates on the same number of rows. Each test fails on the code before the step.

**Pages.** No page changes. `reference/USING.md` ("`lag`") states the rule.

**Numbers.** The call of item 1 returns the two pairs that it left out. The call with a continuous Y runs. In item 2 the estimate at `history_window=1` changes, because it reads 396 rows in place of 399. No number of a call on arrays without `pairwise` changes.

**Done when.**
1. The first line of the script that starts with F-41 shows a matrix of 2 x 3 with 6 pairs for both values of `equalize_rows`.
2. Each of its next three lines shows one number of rows for both lags under `equalize_rows=True`. None shows an error.
3. The line of the pairs shows 396 and 396 rows, with the count 396 in the log.
4. `python -m pytest` passes. The snapshot does not change.

**As executed.** The fault reproduced on `27adc1f`. The six lines of `established/separate_audit_reproductions.py` that start with F-41 printed their recorded form. `engine._lagged_streams` now cuts only a stream of samples. It measures the first stream of samples in the lag with the fewest, as it measured X before. X is that stream wherever X has samples. Every stream of samples keeps that many first samples. A spike signal keeps every neuron. `engine._equalized` then counts the rows of each lag on its plan and gives every lag the smallest count, as it did for two spike signals with the same number of neurons. A first version measured each stream of samples on its own. It changed a call that the step does not name. With W at twice the rate of X, `conditional_mi` with a list of lags and `equalize_rows=True` estimated on 98 and 98 rows in place of 48 and 48. The field **Numbers** says that no number of a call on arrays without `pairwise` changes, so the step keeps the count of the first stream. Without `equalize_rows` the same call estimates on 99 and 98 rows. The cut to the samples of X loses half of the rows there. That fault is older than the step and has no step. For the pairs of a function over time, `engine._estimate` no longer cuts the plan of the series. With `rows_only` it returns the rows of the pair with the fewest, as the pairs build them (`pairwise.pair_rows`). The reverse direction of `both_directions` counts as well. The count reaches `pairwise._offset_pairs` as `ctx['rows_at_most']` and cuts the plan of each pair and of its reverse direction to their first rows. The line of the log gives that count. The items of **Done when** hold. The first line of the script shows a matrix of 2 x 3 with 6 pairs for both values of `equalize_rows`. Its next three lines show 38 and 38, 38 and 38, and 35 and 35 rows under `equalize_rows=True`, without an error. The line of the pairs shows 396 and 396 rows, and the log says 396. The other lines of the script print what they printed before. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls, because the record holds no call with `equalize_rows=True`. The check of `equalize_rows` gives 0 failures of 61, where it gave 4. All 1237 checks give 192 failures, where they gave 196. A script of the session ran 16 calls with `equalize_rows=True` on the code before and after the step: arrays, arrays with a rate, arrays with W, arrays beside labels, a window grid, the pairs of two signals and of one signal under a lag, two spike signals, spikes of 3 neurons beside spikes of 2, a continuous signal beside spikes, transfer entropy with and without `both_directions`, its pairs with `both_directions`, active information storage, W at twice the rate of X, and a spike signal as X beside Y and W at 20 Hz. 14 calls return the same rows and estimates. The pairs of transfer entropy with `both_directions` change at `history_window=1` only, because they read 396 rows in place of 399. The call with a spike signal as X now runs, where it stopped with "Maximum allowed size exceeded". The field **Numbers** names both changes. `established/audit_reproductions.py` and `established/moved_rows_of_every_path.py` print the same lines. `tests/test_run.py` has 5 new tests. 3 of them fail on the code before the step: the pairs of two spike signals under `equalize_rows=True`, a spike signal as X beside a continuous signal and the history windows of a pairwise call. The other 2 pass there: the pairs without `equalize_rows` and a continuous signal as X beside spikes. The cut of that call lost no neuron. `python -m pytest -m "not slow"` gives 3335 passed and 2 skipped. The snapshot does not change.

**As executed, follow-up of 14 Dec 2026.** The owner said on 14 Dec 2026 that a case that a written rule of the library covers is no open point. A-03 covers the call with W at twice the rate of X: "With `equalize_rows=True` every point of a sweep keeps as many rows as the point with the fewest rows has." Without the setting that call reads 99 and 98 rows, so each lag keeps 98. The count of the first stream of samples gave each lag 48 rows, because it cut W to the number of samples of X. `engine._lagged_streams` now measures each stream of samples in its own samples: each keeps, at every lag, as many first samples as it has at the lag with the fewest. The call now reads 98 and 98 rows. The sentence of the field **Numbers** that no number of a call on arrays without `pairwise` changes holds except for this call. Of the 16 calls of the script of the session, the call with W at twice the rate of X changes, from 48 and 48 to 98 and 98 rows. The other 15 return the same rows and estimates. The record of `established/rules_as_checks.py` is the same in all 638 calls, and the six lines of `established/separate_audit_reproductions.py` that start with F-41 print what they printed after the step. A test in `tests/test_run.py` gives W at twice the rate of X every row under `equalize_rows=True`. It fails on the code before the follow-up with 48 and 48 rows. `python -m pytest -m "not slow"` gives 3344 passed and 2 skipped.

---

### F-42 A function over time reads a setting of a record from the grid

**Why.** A grid takes a setting of a record as a key, such as `bin_size`. The five functions that cut windows prepare the data once for each value. A function over time does not.

1. *One estimate under two labels.* `nmi.transfer_entropy(source=nmi.Spikes(a, bin_size=0.01), target=nmi.Spikes(b, bin_size=0.01), history_window=1, sweep_grid={'bin_size': [0.01, 0.02]})` returns 415 rows with 0.000392 bits for both values. One call for each value returns 415 rows with 0.000392 bits and 207 rows with 0.000746 bits. `nmi.mi(nmi.Spikes(a), nmi.Spikes(b), window_size=0.1, sweep_grid={'bin_size': [0.01, 0.02]})` returns the numbers of its two separate calls, 2.3278 and 0.6165 bits.
2. *A refusal of a call that can run.* With records without `bin_size` the grid of item 1 stops with "The signal `source` is a nmi.Spikes() signal without bin_size." Each configuration of that grid has a `bin_size`.
3. *A message that names a signal that the call does not have.* `nmi.transfer_entropy(source=nmi.Continuous(x), target=nmi.Continuous(y), history_window=2, sweep_grid={'sample_rate': [100.0, 50.0]})` stops with "The rows of the signals `source` and `target` are wider than one step ({'x': 100, 'y': 100}), because a categorical signal spends the last axis of its rows on its categories." The call has no categorical signal. One call with `sample_rate=100.0` in the two records runs on 398 rows.

The three items have one cause. `engine._described_signals` reads the time step of a function over time from the records once, before the grid (`_step_of`, engine.py:360-371 and 418-432). It writes the step as the window of every signal. `_run_preparation_grid` then gives each part the value of the grid as a setting of the processor. The window of the part stays the step that the record gave.

**Rule.** Principle 3: "A setting that is accepted is read." E-10 gives the loop its job: "A grid key that changes the rows needs one preparation per value." The docstring of the loop and `reference/USING.md:699` state the result: "Each configuration of a grid computes what a separate call with its settings computes." Principle 2 covers item 2.

**Change.** A function over time reads its time step for each part of the preparation loop, from the settings of that part. A record without `bin_size` runs when the grid gives one. The message of item 3 then has no case.

**Tests.** A grid over `bin_size` in `transfer_entropy` gives the rows and the estimate of one call for each value, with and without `bin_size` in the records. A grid over `sample_rate` on two continuous records without a rate gives the rows of one call for each value. Each test fails on the code before the step.

**Pages.** `reference/PARAMETERS.md` (the row of `bin_size`) and `reference/USING.md` ("The quantities over time") say that a function over time needs a `bin_size`. They add that a grid can give it.

**Numbers.** The second configuration of item 1 changes from 0.000392 bits on 415 rows to the value of its separate call. No number of a call without such a grid changes.

**Done when.**
1. The two lines of the grid over `bin_size` show 415 and 207 rows with the two estimates of the separate calls.
2. The line of the grid over `sample_rate` shows rows in place of the error.
3. The line of `nmi.mi` stays as it is.
4. `python -m pytest` passes. The snapshot does not change.

**As executed.** The fault reproduced on `4c07989`. The five lines of `established/separate_audit_reproductions.py` that start with F-42 printed their recorded form. `engine._run_preparation_grid` now gives each part of a function over time the time step of its own settings. It takes the step of every stream with a processor from the processor, the `bin_size`, the `sample_rate` and the time stamps of that stream in the part, and writes the shortest step as the window of every such stream. `engine._time_step` computes the step for a record and for a stream, so the rule of the step has one home. `engine._step_of` reads a record with it. `engine._described_signals` refuses a spike record without `bin_size` only when the grid gives no `bin_size`. Where the grid gives one, the first value of the grid is the step of the description, and each part reads its own. The items of **Done when** hold. The two lines of the grid over `bin_size` show 415 rows with 0.000392 bits and 207 rows with 0.000746 bits, the numbers of the two separate calls. The line of the grid over `sample_rate` shows 398 rows for each value in place of the error. The line of `nmi.mi` stays as it was. In the record of `established/rules_as_checks.py`, 27 of the 638 calls return something else. They are the three kinds of call of the step in each of the nine functions over time: a grid over `bin_size` beside the value of the record, a grid over `bin_size` without it and a grid over `sample_rate`. The field **Numbers** names the first kind. The other two stopped before and run now, as the items 2 and 3 of the **Why** ask. The checks now count 1318, because the calls that run give checks of their own. They give 129 failures, where they gave 192, and none of them belongs to F-42. The other lines of `established/separate_audit_reproductions.py` and the 117 lines of `established/audit_reproductions.py` print what they printed before. `tests/test_run.py` has 3 new tests: a grid over `bin_size` in `transfer_entropy` with and without `bin_size` in the records, and a grid over `sample_rate` on two continuous records without a rate. Each gives the rows and the estimate of one call for each value. All 3 fail on the code before the step. `reference/PARAMETERS.md` (the row of `bin_size`) and `reference/USING.md` ("Calling them" of "The quantities over time") say that a grid can give the `bin_size`. `python -m pytest -m "not slow"` gives 3338 passed and 2 skipped. The snapshot does not change.

F-26, item 9, follows this step. Its check stops a setting that stands in a record and in the grid. Before this step a grid over `bin_size` needs the record of a function over time to have a `bin_size`, so the check would leave no such grid (the part "The check of the rulings against the written rules").

---

### F-43 A value of a grid gets the refusal of a fixed setting

**Why.** `nmi.dimensionality(x, y, estimator=nmi.Estimator('gaussian'))` stops with "dimensionality() reads the embeddings of a trained critic, and estimator='gaussian' trains none." `nmi.coding_precision` stops with the same reason. The same estimators pass as values of a grid. `nmi.dimensionality(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']})` runs. It reports one value for every embedding dimension, 4.679 bits for `'gaussian'` and 2.446 bits for `'ksg'` at the dimensions 1, 2, 3 and 64. Such an estimator reads the rows and no embedding, so the curve says nothing about a dimension. `nmi.coding_precision(x, y, corruption_levels=[0.1, 1.0], sweep_grid={'estimator': ['gaussian', 'ksg']})` runs as well. All 6 values of its result are NaN. The call gives no warning. The check reads the estimator of the group only (engine.py:903-907).

**Rule.** Principle 2: "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason. One table marks every combination that is refused." `reference/USING.md:699`: "Each configuration of a grid computes what a separate call with its settings computes." A separate call with such an estimator stops.

**Change.** The check reads the estimator of every configuration of the grid. A grid that names an estimator that trains no network stops before any work, with the text of today and the name of that estimator.

**Tests.** The two calls with the grid stop with the text of the fixed setting. A grid over `'infonce'` and `'smile'` runs. Each test of a refusal fails on the code before the step.

**Pages.** No page changes. The table of `reference/USING.md` ("What each analysis accepts") holds for a value of a grid as well.

**Numbers.** No number of a call that runs after the step changes. Two calls that run today stop.

**Done when.** The four lines of the script that start with F-43 show the refusal. `python -m pytest` passes.

**As executed.** The fault reproduced on `c2366e0`. The four lines of `established/separate_audit_reproductions.py` that start with F-43 printed their recorded form. The check in `engine` now reads the estimator of the group and every value of the key `estimator` of the grid. A value can be a name or an `nmi.Estimator`. The first estimator that trains no network stops a function that reads the embeddings of a critic, with the text of the fixed setting and the name of that estimator. A name that no record has counts as one that trains a network, as `trains_network` reads it, so another check names it. The script printed its two lines of a grid only for a call that runs. It now prints the refusal there, as it does in its two lines of a fixed setting. The items of **Done when** hold. The four lines that start with F-43 show the refusal. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. It holds no call of `dimensionality` or of `coding_precision`. The checks give 129 failures before and after. The other lines of `established/separate_audit_reproductions.py` and the 117 lines of `established/audit_reproductions.py` print what they printed before. `tests/test_run.py` has 3 new tests. The two refusals of a grid with `'gaussian'` and `'ksg'`, in `dimensionality()` and in `coding_precision()`, fail on the code before the step. The grid over `'infonce'` and `'smile'` runs before and after it. The first run of `python -m pytest -m "not slow"` failed in `tests/test_schema_defaults.py`. That test finds a default written outside the schema. It named `.get('estimator', [])`. The check now reads `.get('estimator') or ()`. A second run failed in `tests/test_augmentations.py::test_time_mask_introduces_zeros`. That test draws its masks from the global random state without a seed, so all four masks can have the width 0. It passed in 8 of 8 runs alone. The step leaves it as it is. The third run gives 3341 passed and 2 skipped. The documentation site builds without a warning.

---

### F-44 The matrix of the pairs holds the values of the dataframe

**Why.** A result of pairs gives the value of a pair twice, in `dataframe` and in `details[config_id]['estimate_matrix']`. The two differ when a repeat is reported as 0. `nmi.mi(x, pairwise=True, n_repeats=3)` has 0.001376 bits in the dataframe and 0.000917 bits in the matrix for the pair (1, 2). The repeats of that pair are 0.000909, 0.001842 and 0. `nmi.transfer_entropy(x, history_window=1, pairwise=True, n_repeats=3)` has 0.000132 bits in the dataframe and 0.000228 bits in the matrix for the pair (0, 1). Its repeats measured 0.000446, -0.000287 and 0.000238. The dataframe follows the rule of `reference/THEORY.md` ("The reported number"). The mean of a single network leaves out a repeat that is reported as 0. The mean of a difference uses the measured value of every repeat (`assemble.aggregate`). The matrix takes the mean of the reported values in a line of its own (analysis/pairwise.py:183-184).

**Rule.** Principle 1: "Each concept is defined in one place, and every other place reads it from there." `reference/USING.md:461` says what the matrix is: "`dataframe` has one row per pair with the values averaged over repeats. `estimate_matrix` arranges these values as a matrix."

**Change.** The matrix takes each entry from the row of its pair in the dataframe. The entry is `estimate_mean`, or `estimate_reverse_mean` for the other order of a pair. The mean over the repeats has one home, `assemble.aggregate`.

**Tests.** For a call with repeats, each entry of the matrix equals the value of its pair in the dataframe, for `mi` and for `transfer_entropy` with `both_directions=True`. The test has a pair with a repeat that is reported as 0. It fails on the code before the step.

**Pages.** No page changes.

**Numbers.** An entry of the matrix changes where a repeat of its pair is reported as 0. The dataframe does not change.

**Done when.** The two lines of the script that start with F-44 show that the matrix differs from the dataframe in 0 of 3 pairs. `python -m pytest` passes.

**As executed.** The fault reproduced on `9f9c18f`. The two lines of `established/separate_audit_reproductions.py` that start with F-44 printed their recorded form. `pairwise.produce_pairwise` now computes the value of each pair with `assemble.aggregate`, the function that computes the dataframe. It passes the columns that the result averages (`mean_cols`) and the counts of the result (`counted`), so the reverse direction of transfer entropy has `estimate_reverse_mean` as well. Each entry of the matrix is `estimate_mean` of its pair, and the other order of a pair is `estimate_reverse_mean`. A pair without a row stays NaN, as before. The items of **Done when** hold. The two lines that start with F-44 show that the matrix differs from the dataframe in 0 of 3 pairs. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 129 failures before and after. The other lines of `established/separate_audit_reproductions.py` and the 117 lines of `established/audit_reproductions.py` print what they printed before. `tests/test_pairwise.py` has 2 new tests, for `mi` and for transfer entropy with `both_directions=True`. Each call has a repeat that is reported as 0, and each entry of its matrix equals the value of its pair in the dataframe. Both fail on the code before the step. `python -m pytest -m "not slow"` gives 3343 passed and 2 skipped. The documentation site builds without a warning.

---

### F-45 A plain estimate of KSG below zero is reported as 0

**Why.** The pages say that a quantity that cannot be negative is never reported below zero. With KSG the library does so in three kinds of call and not in a fourth. The script runs KSG on three recordings of independent signals of 500 samples.

| Call, each with `estimator=nmi.Estimator('ksg')` | What the three recordings report |
|---|---|
| `nmi.mi(x, y)` | -0.0495, -0.0160 and -0.0346 bits as `estimate`. The result has no `estimate_raw`. The call gives no warning |
| `nmi.active_information_storage(x, history_window=1)` | -0.0067, -0.0004 and 0.0473 bits, in the same form |
| `nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=range(1, 4)))` | 0 three times, with `estimate_raw` -0.0640, -0.0008 and -0.0082 and a warning |
| `nmi.conditional_mi(x, y, given=w)` | 0.0057, and 0 twice with `estimate_raw` -0.0057 and -0.0259 and a warning |
| `nmi.transfer_entropy(source=x, target=y, history_window=1)` | 0 twice with `estimate_raw` -0.0350 and -0.0020 and a warning, and 0.0315 |
| `nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=20))` | 10, 8 and 10 of the 20 null values are below zero |

A plain estimate of an estimator that trains no network keeps its measured value (`task._nonparametric`, and assemble.py:98). The floor of a trained network is written in the training. The floor of a difference and of a fit is `estimate._floor_at_zero`.

**Rule.** `reference/THEORY.md:134`: "A quantity that cannot be negative is never reported below zero." `reference/USING.md:72`: "A quantity that cannot be negative, such as MI, is reported as 0 when its estimate comes out below zero. The key with `_raw` then keeps the measured value, as `estimate_raw` beside `estimate`." The library follows the two sentences for the same estimator in the three other kinds of call.

**Decided.** The audit had put two ways before the owner, because no sentence of `plan/` covers the point and the step changes a number. The owner chose the first on 13 Dec 2026. The owner's words are "we already have a rule for this and library is doing somehting in a consistent way, why do we do something different? it should be a and no brainer". The table stays as the record.

| | a. The plain estimate follows the pages | b. The pages name the exception |
|---|---|---|
| `nmi.mi(x, y, estimator=nmi.Estimator('ksg'))` on the first recording | `estimate` is 0, `estimate_raw` is -0.0495, and the call warns | `estimate` is -0.0495, as today |
| The null values of a permutation test | None is below zero. `null_distribution_raw` keeps the measured values | As today |
| What changes | The number of a call whose KSG value is negative | Two sentences of the pages |
| What it agrees with | The three other kinds of call with the same estimator, and the two sentences of the pages | The call of today |

**Change.** The reported value of a quantity of one term gets the floor of a fit when its estimator trains no network. `estimate` is then 0, `estimate_raw` keeps the measured value, and the call warns. A row has `estimate_raw` whatever the sign of the value, as a row of a difference has it. Its `train_mi` stays the measured value, as `reference/USING.md:787` says: "`repeats` reports the value as `train_mi`." The mean over the repeats takes the path of a repeat with a measured value. `assemble.aggregate` then averages the measured values and sets only the mean to 0 when it is negative (`reference/INTERNALS.md:139`). The floor reaches the reported value only. A term of a difference and a rung of a ladder keep their measured value, as today. `tests/test_combining_terms.py:88-90` checks this for a term: "A KSG term has no held-out reading, and a negative value is its bias around zero."

**Tests.** A plain estimate of `'ksg'` on independent signals reports 0, keeps the negative value in `estimate_raw` and warns. The null values of its permutation test are not below zero. `null_distribution_raw` keeps them as measured. A term of `conditional_mi` with `'ksg'` enters the difference with its measured value. The first two tests fail on the code before the step.

**Pages.** `reference/THEORY.md` ("The reported number" and "The spread over repeats"), `reference/MESSAGES.md` and `reference/INTERNALS.md` name the values that get the floor: a network, a difference, a fit and a point of a precision curve. They add the plain estimate of an estimator that trains no network. `reference/MESSAGES.md` gets the warning.

**Numbers.** A plain estimate of an estimator without a network that comes out below zero becomes 0. The p-value of a test stays where the observed value is above zero. It is 1 where the observed value is reported as 0 (`reference/THEORY.md`, "The permutation null"). No reported estimate of the snapshot is below zero except those of interaction information, a signed quantity, so no value of the snapshot changes. The cases with a plain estimate of `'ksg'` or `'gaussian'` gain the columns `estimate_raw` and `estimate_raw_mean`.

**Done when.** The first two lines of the script that start with F-45 show `estimate 0.0000 with estimate_raw` and a warning for each negative value. The last line shows no null value below zero. The other three lines stay as they are. The snapshot changes in the columns of the cases with such an estimate only, and it is recorded again for them. `python -m pytest` then passes.

**As executed.** The fault reproduced on `7aaf8ef`. The six lines of `established/separate_audit_reproductions.py` that start with F-45 printed their recorded form. `estimate._floor_plain_estimates` gives the rows of a plain estimate of a quantity of one term the floor, where `_plain_estimates` builds them. It reads the estimator of each configuration, from the grid where the grid gives one, and leaves the rows of an estimator that trains a network as they are. A row of an estimator that trains no network gets `estimate_raw` through `estimate._floor_at_zero`, whatever its sign. A negative value is reported as 0 with a warning for each value. The warning has the form of the warning of a negative conditional estimate of KSG, so the entry "... estimate is negative (...). The quantity cannot be negative" of `reference/MESSAGES.md` covers it. That entry now says so. The permutation test reads its trials through `assemble.aggregate`, so the floor reaches the null values, and `null_distribution_raw` keeps the measured means. `assemble.aggregate` took the path of measured values for every row of a result where any repeat carried `estimate_raw`. A grid over `'infonce'` and `'ksg'` would then have counted the repeats of the network as failed. The step says that the mean takes "the path of a repeat with a measured value", so `aggregate` now decides the path for each row of the dataframe. A row whose repeats have a value without `estimate_raw` takes the path of a single network. A test checks that the network of such a grid keeps the number of its separate call. The items of **Done when** hold. The first two lines that start with F-45 show `estimate 0.0000 with estimate_raw` and a warning for each negative value. The last line shows no null value below zero. The other three lines stay as they are. The snapshot changes in two cases, `gaussian_estimate` and `ksg_estimate`. They gain the columns `estimate_raw` and `estimate_raw_mean`. Both cases are recorded again. The other 65 cases and the key order of the file stay. The value of `gaussian_estimate` in the file, 1.9868933617, differs from the value of today's run, 1.9868934117, by 2.5e-8. The code before the step gives today's value as well, so the step did not move it. The tolerance of the check is 1e-6. The record of `established/rules_as_checks.py` changes in two of 638 calls: the plain KSG estimates of `mi` and of `cross_predictive_information` on independent series, from -0.0356 and -0.0643 bits to 0. The field **Numbers** names them. The checks give 127 failures, where they gave 129, and none of them belongs to F-45. In `established/audit_reproductions.py` five lines change: two lines of F-19 with KSG, from -0.0828 to 0, and three lines of F-24 with plain values just below zero. These three lines now print 0. They are plain estimates of an estimator that trains no network. `tests/test_ksg.py` has 4 new tests: a negative plain estimate reported as 0 with its measured value and a warning, the null values of its permutation test, a term of `conditional_mi` with its measured value and a grid of `'infonce'` and `'ksg'`. The first two fail on the code before the step. The other two pass there. `python -m pytest -m "not slow"` gives 3348 passed and 2 skipped.

---

### F-46 A circular shift without room stops the call

**Why.** `nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=21, min_shift_fraction=0.499))` on 101 rows returns a p-value of 1.000. All 21 null values equal the estimate of 1.276 bits. No message names the setting. With `min_shift_fraction=0.1` and with `0.45` the same call returns a p-value of 0.045. No null value equals the estimate. A circular shift is drawn between that share of the rows and one minus it. For 101 rows and 0.499 the shift must be 51 rows at least and 50 at most, so no whole shift exists. `permutation._circular_offset` then returns 0 (permutation.py:60). Every trial runs the observed call again.

**Rule.** Principle 2: "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." The library has the place for it. `check_permutation_settings` refuses the settings "that the test cannot run" (its docstring). A-04 gave it the rule of "a share below 0.5" ("As executed").

**Change.** A call whose X leaves no whole shift in the range of `min_shift_fraction` stops before any training. The check reads the number of samples of X that the shift moves, so it stands where the plan of the call is built. `check_permutation_settings` sees the settings only (engine.py:948-950). The message gives the number of samples, the share and the two bounds. `_circular_offset` returns no 0 for an empty range.

**Tests.** The call of the example stops with the reason. The same call with `min_shift_fraction=0.45` runs. The test of the refusal fails on the code before the step.

**Pages.** `reference/PARAMETERS.md` (the row of `min_shift_fraction`) and `reference/MESSAGES.md` get the refusal.

**Numbers.** No number of a call that runs after the step changes. A call that returned a p-value of 1 from trials without a shift stops.

**Done when.** The third line of the script that starts with F-46 shows the refusal. Its first two lines stay as they are. `python -m pytest` passes.

**As executed.** The fault reproduced on `63a75f4`. The three lines of `established/separate_audit_reproductions.py` that start with F-46 printed their recorded form. `permutation.circular_room` gives the smallest and the largest whole shift of a number of samples. `permutation.check_circular_room` refuses a circular shuffle whose X leaves an empty range. It reads the samples of X that `shift_x` moves: the stream X of the plan, or the raw series. `engine._estimate` calls it after the plan is built and before the producer runs, so the refusal comes before any training. A spike population moves by a time between the two bounds and always has room, so the check leaves it. `_circular_offset` takes its whole shift from `circular_room` and raises an error for an empty range in place of returning 0. Its draws are the same as before wherever the range has room. The script printed its lines of F-46 only for a call that runs. It now prints the refusal, as its lines of F-43 do. The items of **Done when** hold. The third line shows the refusal: "Permutation(min_shift_fraction=0.499) leaves no circular shift of the 101 samples of X." Its first two lines stay as they are. The field **Pages** names `reference/MESSAGES.md` as well. That page lists every warning and every line of the log. It holds no refusal. F-53 kept its refusals out of it for the same reason. The refusal is in the row of `min_shift_fraction` of `reference/PARAMETERS.md`. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 127 failures before and after. The other lines of `established/separate_audit_reproductions.py` and the 117 lines of `established/audit_reproductions.py` print what they printed before. `tests/test_permutation.py` has 2 new tests. The refusal of 0.499 on 101 samples fails on the code before the step. The call with 0.45 runs before and after it. `python -m pytest -m "not slow"` gives 3350 passed and 2 skipped.

---

### F-47 The record of a result holds what the call ran

**Why.** `result.settings` is the record of a call. `reference/USING.md:67` calls it "the full configuration the call ran with, defaults included". Three kinds of entry say something else.

1. *A value that no configuration ran.* `nmi.mi(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']}).settings['estimator']` is `'infonce'`. `settings['base_params']['estimator']` is `['gaussian', 'ksg']`. `engine._params_of` writes the setting of the group at the first level and the grid at the second (engine.py:1281-1284).
2. *The first value of a list.* `nmi.transfer_entropy(source=x, target=y, history_window=[2, 4]).settings['history_window']` is 2. It is 4 for the list `[4, 2]`. `nmi.mi(x, y, window_size=[2, 4]).settings['window_size']` is 2. `settings['base_params']` has the list in each case. `nmi.mi(nmi.Spikes(a), nmi.Spikes(b), window_size=0.5, sweep_grid={'bin_size': [0.05, 0.1]}).settings['signals']['x']['bin_size']` is `None`. `_run_preparation_grid` gives the merged result the settings of its first part (engine.py:223). The docstring of `_params_of` says that the first level records the parameters of the quantity "that the grid does not vary". The merged result records one that the grid varies.
3. *Arguments that the record does not have.* A call with `equalize_rows=True`, `n_repeats=2` and `permutation=nmi.Permutation(n_permutations=5, shuffle_method='block', min_shift_fraction=0.2)` records none of the five values. The record has the settings of the rigorous correction when a call asks for it.

**Rule.** The sentence of `reference/USING.md:67` above is the first rule. Line 70 of that page adds "The window of the call is recorded once, as the argument of the call". E-12, "As executed": "The params of a result record the resolved settings of the mode, with ranges and arrays as lists. They record the settings of the fit only with the correction." The docstring of `_params_of` has "every grid key holding its grid". N-06, item 2: "A key that reports a setting has the name of the setting". Principle 1 covers the two levels.

**Change.**
1. A key of `settings` that reports a setting which a grid or a list varies holds the values of the grid, in the order of the call. No key holds the value of one configuration. The entry of a signal does the same for a setting of its record.
2. The record has `equalize_rows` and `n_repeats`. With a permutation test it has the four settings of `nmi.Permutation`, as it has the settings of the fit with the correction.
3. The step runs with F-16, item 2, where every setting gets one place.

**Tests.** The five calls of the list record what the list says. Each test fails on the code before the step.

**Pages.** `reference/USING.md` ("What comes back") says what a key holds for a setting that a grid varies.

**Numbers.** No number changes.

**Done when.** The lines of the script that start with F-47 show the values of the grid at each place and the five values of the last call. `python -m pytest` passes.

---

### F-48 A call with a list is judged for each value of the list

**Why.** A quantity with a conditioning group trains two networks. It trains one where its windows leave that group empty. `mi_rate`, `instantaneous_exchange` and `directed_information_rate` take `history_window=0`. The call then estimates plain MI with one network. `engine._call_quantity` works out once for a call how many terms it trains, as `several`, from the first value of each list (engine.py:319). Three places then say or show what is not so.

1. *Returned embeddings.* `engine.resolve_call` gives `several` to the check of the grid. One line below, it gives the check of the requests the number of terms of the declaration (engine.py:931-935). Four calls that train one network for each repeat therefore refuse `Output(return_embeddings=True)` with "every repeat trains one network per term of the quantity, and no one network's embeddings describe it". They are `custom_quantity` with a spec without a `C` group, and `directed_information_rate`, `mi_rate` and `instantaneous_exchange` with `history_window=0`. `cross_predictive_information` keeps its embeddings.
2. *The announced number of networks.* `nmi.mi_rate(x, y, history_window=[0, 2], half_window_x=1)` says "This call trains 2 networks." The list `[2, 0]` says "This call trains 4 networks." Each of the two calls trains 3.
3. *The figure and the summary of a configuration.* The same two calls return the same numbers and show them in two ways. `result.plot(config_id=...)` draws one configuration. For the list `[0, 2]` it draws the configuration at 0 as its training curve. It draws the configuration at 2 as one bar with the title "Estimate". That is the figure of an estimate that trained no network. The two terms of the configuration are not shown. For the list `[2, 0]` it draws the configuration at 2 with its components, 0.0776 and 0.0063 bits beside their difference of 0.0713. It draws the configuration at 0 as one bar under the title "MI rate components", with the label "I(X_all;Y_0|Y_past)". That configuration conditions on nothing. Its training curve is not drawn. The summary of the list `[0, 2]` has the line "Best by held-out MI : history_window=0". The summary of the list `[2, 0]` has no such line. One call with `history_window=0` draws the training curve. One call with `history_window=2` draws the components. `assemble.merge_results` gives the whole result the view of its first part (assemble.py:382-383). Its comment says "Every part ran the same analysis of the same quantity". The two parts of these calls ran two quantities.
4. *The pairs at the lag 0 of a list.* `nmi.mi(x, pairwise=True, window_size=2, lag=[0, 2])` on three channels returns 6 rows of the dataframe at the lag 0, one for each order of each pair. Their estimates sum to 1.185607 bits. The call with `lag=0` returns 3 rows that sum to 0.592804 bits, so the list estimates each pair twice at the lag 0. `lag=[0]` returns the 6 rows as well. `conditional_mi` does the same. The checks of `established/rules_as_checks.py` found the difference on 13 Dec 2026. The audit had noted the behaviour on 10 Dec 2026 without a step.

**Rule.** For item 1, principle 2 and `reference/USING.md:125`: "Embeddings are available in the modes in which a repeat trains one network". For item 2, E-08, item 7: the announcement "states the number of networks that the call will train, for every combination". For item 3, `reference/USING.md` ("Plotting and animation") says which figure a configuration gets: "the held-out MI against epoch for `estimate`" and "the components beside the difference for the difference quantities". It adds "An estimate that trained no network (`estimator='ksg'`) has no curve, so its figure is one bar with the estimate" and "`config_id=` picks the configuration whose repeats the figure of the mode draws." E-11, "As executed", has "The quantity of the view is the kind that the call estimated." The library follows these sentences for one call at 0 and for one call at 2. For item 4, `reference/USING.md:742`: "A configuration also gives the same number alone or in a grid, in any order, and whether a setting is passed in the call or as a grid value." Line 461 says of the pairs of one signal "Each pair is then estimated once and written to both halves of a matrix". A-03, "After the review", gives the reason for two orders: "A lag makes the two orders of a pair differ". The lag 0 moves nothing.

**No item waits.** An earlier form of this step put two views of the whole result before the owner for item 3, the view of the function that was called and the view of the first value. The owner answered on 13 Dec 2026 that the point was not clear. The audit then drew each configuration of both calls. No one view of the whole result draws both configurations as the pages say, so both options were wrong. The sentences of the pages settle the point. One part of the change follows the rest of the library and no written sentence. A result as a whole is summarised as the quantity that the call named. A list of `mi_rate` without the value 0 is summarised in this way today. The change also gives one sentence of E-11, "As executed", a condition. "`merge_results` takes the view of the first part" then holds where every part has the same view. The audit told the owner of both on 13 Dec 2026. The owner has not answered on them.

**Change.**
1. One function says how many networks a repeat of a configuration trains. The check of the requests and the announcement ask it for each configuration of the grid. A call keeps its embeddings when every configuration trains one network for each repeat. A call in which one configuration trains several stops with the reason of today. The check of the grid and the warning about settings that the call does not read take `several` as well (engine.py:900 and 931-933). The audit ran no call in which these two say what is not so.
2. The announcement adds the networks of each configuration.
3. A merged result keeps the view of each part for the configurations of that part. Every place that shows one configuration reads the view of that configuration. `result.plot(config_id=...)` then draws the training curve for a configuration of one network and the components for a configuration of a difference, in any order of the list. The entries that describe the result as a whole are those of the quantity that the call named: the name in `view['quantity']` and the summary. The summary of the two calls then has no line on a best configuration, as the summary of the list `[2, 4]` has none today. The views of the parts are saved and loaded with the result, as `view` is (`test_load_roundtrip` of `tests/test_results.py`).
4. The configuration at the lag 0 of a list estimates each pair once and writes it to both halves of its matrix, as the call with `lag=0` does.

**Tests.** The four calls of item 1 keep their embeddings. A list with 0 and 2 and `Output(return_embeddings=True)` stops in both orders. The announcement says 3 for both orders. The figure of each configuration and the summary are the same for both orders. Each test fails on the code before the step.

**Pages.** `reference/USING.md` ("Embeddings") names a quantity over time whose conditioning group is empty. Its part "Plotting and animation" says that each configuration of a list is drawn as what it estimated.

**Numbers.** No number of the items 1 to 3 changes. For item 4 the lag 0 of a list has one row for each pair in place of two. With an estimator that trains a network, the second estimate of each pair at the lag 0 goes.

**Done when.**
1. The first four lines of the script that start with F-48 show that the call runs and keeps the embeddings.
2. Its last two lines show "This call trains 3 networks.", the figure 'Training curve' for the configuration at 0, the figure 'MI rate components' for the configuration at 2, no best configuration in the summary and the quantity `mi_rate`. The two lines differ in the list only.
3. `established/rules_as_checks.py` shows no failure that belongs to F-48.
4. `python -m pytest` passes. The snapshot does not change.

---

### F-49 The values of a list run in parallel, as the pairs do

**Why.** The pages say that `n_workers` runs lags and configurations in parallel. `reference/USING.md:742` has "`n_workers` runs the independent tasks of a call in parallel: repeats, configurations, lags, pairs, chunks of the rigorous ladder, splits, and permutation trials." Line 703 says of a list of windows that "the call runs every value in parallel across `n_workers`". The example of a list of lags is `nmi.mi(x, y, lag=range(-20, 21), n_workers=8)` (line 444). The library runs the values of such a list one after the other. Each lag and each window is a preparation of the data. `_run_preparation_grid` runs the preparations in a plain loop, outside the runner (engine.py:222). The workers reach only the list inside one preparation. The script counts the pools of workers that a call opens.

| Call | The pools of today |
|---|---|
| `nmi.mi(x, y, window_size=2, lag=[0, 1, 2], n_workers=3)` | None. The three lags run one after the other |
| `nmi.mi(x, y, window_size=[2, 3, 4], n_workers=3)` | None |
| `nmi.mi(x, y, window_size=[2, 3, 4], n_repeats=2, n_workers=3)` | Three pools of 2 workers, one for each window |
| `nmi.mi(x, y, window_size=[2, 3], n_repeats=4, n_workers=4)` | Two pools of 4 workers |
| `nmi.mi(x, y, window_size=[2, 3], rigorous=nmi.Rigorous(n_chunks=range(1, 3)), n_workers=4)` | Two pools of 3 workers, one for the 3 networks of each window |
| `nmi.mi(x, y, window_size=[2, 3], permutation=nmi.Permutation(n_permutations=6), n_workers=4)` | Two pools of 4 workers |
| `nmi.mi(x, pairwise=True, n_repeats=2, n_workers=4)` with 3 pairs | One pool of 4 workers for the 6 networks |
| `nmi.mi(x, pairwise=True, rigorous=nmi.Rigorous(n_chunks=range(1, 3)), n_workers=4)` with 3 pairs | One pool of 4 workers for the 9 networks |

No message of these calls names `n_workers`. The pairs have the form that the lags had as well. Before A-03 made the lag a key of the grid, "The trainings of every lag or pair then go to the runner in one list" (E-08, "As executed").

**Rule.** The two sentences of `reference/USING.md` above. The docstring of `quantities.py` has "A list runs every value, in parallel across ``n_workers``". `reference/INTERNALS.md` ("Parallelism and seeds") has "Every list of independent work runs through `run_tasks` of `analysis/runner.py`, whether it holds configurations, repeats, lags, pairs, rigorous chunks, splits, permutation trials or the values of a quantity's window." E-10, item 3, says of this loop "Use the rule of E-01 for the workers." The paragraph "As executed" of E-10 did otherwise: "It runs the parts in sequence."

**Decided.** The audit had put two ways before the owner. The owner chose the first on 13 Dec 2026. The owner's words are "again, we parallelize everything in the library, why do we make an exception here? there shouldn't and it should be a." The table stays as the record.

| | a. The values of a list get the workers | b. The pages say what the library does |
|---|---|---|
| `nmi.mi(x, y, lag=range(-20, 21), n_workers=8)` | Eight lags run at a time | The 41 lags run one after the other. The call warns that `n_workers` has nothing to run in parallel, as it warns today for a call with one network |
| What changes | The loop of the preparations. No number may change, because the pages say that a seeded call returns the same numbers at any `n_workers` | Three sentences and one example of `reference/USING.md`, and one warning |

**The form of the change.** Two forms give the values of a list the workers. The audit first wrote the second into this step. A reader on a smaller model then showed on 13 Dec 2026 that it makes two kinds of call slower than today. The step takes the first form.

| | The trainings of all values go to the runner in one list | The values are the outermost list of the runner |
|---|---|---|
| What runs at a time with `n_workers=4` | 4 networks, in every call of the table above | 4 values of the list. What is inside one value runs in sequence |
| A ladder inside a list of 2 windows | 4 networks at a time, where 3 run today | 2 at a time |
| A permutation test inside a list of 2 windows | 4 trials at a time, as today | 2 at a time |
| What it follows | The pairs of today and the lags before A-03 | E-01, item 2: "The outermost loop with more than one item gets the workers, and the loops inside it run in sequence." |
| The size of the change | The loop of the preparations and what it hands to the analyses | A few lines |

The owner's words are that the library parallelizes everything, and the second form would take workers from two kinds of call. The audit told the owner of this choice on 13 Dec 2026. The owner has not answered on the form.

**Change.**
1. The trainings of every value of a list go to the runner in one list, with the `n_workers` of the call, as the trainings of every pair do. `estimates` takes a list of parts already. Each part has its plan, its settings and the values that name it. The data are still prepared once for each value.
2. The networks of a ladder and the trials of a permutation test of every value go the same way. No call opens a pool with fewer workers than it opens today.
3. The device of the call is chosen once for the list, as for every list of trainings (`runner.with_device`). `reference/USING.md:1007` says "The choice holds for every training of the call."
4. The count of the rows for `equalize_rows` stays before the list (`engine._equalized`). The warnings and the lines of the log of a value reach the caller as those of every task do.
5. The implementing session establishes first what each analysis hands to the runner today, as E-10, item 3, asks ("Establish first"). If the change needs an interface that this step does not name, it makes the case and stops.

**Tests.** A list of three lags with `n_workers=3` opens one pool of 3 workers. A list of two windows with a ladder opens no pool with fewer workers than the call opens today. A seeded call with a list of windows returns the numbers of the same call with one worker. The first test fails on the code before the step.

**Pages.** No sentence of the pages changes. `reference/USING.md` and `reference/INTERNALS.md` state the rule.

**Numbers.** No number changes.

**Done when.**
1. Each line of the script that starts with F-49 and has a list of lags or of windows shows one pool for the networks of the call, with as many workers as `n_workers`. The line with a permutation test shows no pool of its trials with fewer than 4 workers.
2. The line of the grid over `embedding_dim` and the two lines of the pairs stay as they are.
3. `python -m pytest` passes. The snapshot does not change.

---

### F-50 The tag `v1.0.0` exists already

**Why.** P-05 says "The repository has no publish workflow and no tag." The repository has the tag `v1.0.0`, locally and on `origin`. It is an annotated tag of 30 Sep 2026 with the message "NeuralMI 1.0.0". It names commit `ec543cc` on `main`. The file `neural_mi/__init__.py` of that commit imports `run` and declares the version 1.0.0. This branch declares the version 1.0.0 as well. The changelog says that the release of 30 Sep 2026 "was not published". P-05 publishes "On a tag `v*`". P-02 sets the release date "when the tag is made". The audit read the tag in the local repository and with `git ls-remote --tags origin`. It did not look at GitHub, PyPI or Zenodo for a page of that release.

**Rule.** No written sentence covers a tag that exists. A change of a tag on `origin` is a change of what other people see, so it needs the owner's go (`CLAUDE.md`, "Git").

**Decided.** The owner said on 13 Dec 2026 that the point belongs to the release. The owner's words are "the final polishing and packaging will happen later". The step runs with P-05. The table stays for that day.

| | What happens to the tag | What else changes |
|---|---|---|
| a. The tag moves | The owner deletes `v1.0.0` on `origin`. P-05 then makes `v1.0.0` on the commit of the release | Nothing |
| b. The release gets another version | `v1.0.0` stays on the commit of 30 Sep 2026 | `__version__`, `CITATION.cff`, the heading of the changelog and the pages name the new version |

**Change.** None before the release. P-05 then says which tag the repository has. The owner chooses a or b on that day.

**Done when.** The line of the script that starts with F-50 shows a tag on a commit whose `neural_mi/__init__.py` imports no `run`, or no tag `v1.0.0`.

---

## After the review of the third round of `bugs`

The audit checked the third round on 13 Dec 2026 (the part "The reviews of the batches"). Both steps of the round do what their field **Change** asks. The review found four faults in the two readers of labels. The three steps below have them. F-51 closes item 5 of the field **Done when** of F-40. All three give wrong output or a wrong message today, so they belong to the batch `bugs`.

### F-51 A label beside the sample of another signal is not counted as far from its slot

**Why.** Since F-40 a call that reads a categorical signal on a clock counts the held labels that are stamped far from the time of their slot (`far_from_slot`, data/processors/categorical.py, and `_warn_labels_off_clock`, data/plan.py). A label counts when its stamp lies more than 0.8 slots before the time of its slot or more than 0.7 slots after it. The time of a slot is the start of the window plus a whole number of label periods, on the grid of the call. A slot is one label period long and at most as long as the window. When the count is above 0, the call warns and names `reading_method='timestamps'`. `established/labels_far_from_their_slot.py` runs the call on 58 kinds of time stamps. The number in the warning is the count of F-40 in all 58 calls, so the code does what item 4 of the change of F-40 asks. The count is wrong for one kind of call.

1. *The call warns where every row is right.* Part 1 of `established/labels_beside_their_samples.py` gives X and the labels the same time stamps, as two channels of one device have them. 8 of its 14 calls warn. They are the calls on the four kinds of time stamps that lie 0.67 to 3.33 periods off one line, with both windows. The warning counts 927 to 3236 of about 20000 labels. Every row of the 14 calls holds the labels of the samples of X (part 2 of the new script).
2. *Why a label lies far from the time of its slot there.* `grid.nearest_samples` finds the two samples around a start in the time stamps. It chooses between them on the clock that is fitted to the stretch. Where the stamps lie more than half a period off that clock, it takes the earlier sample at every start, or the later sample at every start. The sample then lies up to one period from the start. X and the labels share their stamps, so X reads the same sample and the row stays paired.
3. *The setting that the warning names makes these rows worse.* With `reading_method='timestamps'` the labels are read at their stamps, but X is still read on its clock. With a window of one sample, 7201 of 19906 to 10288 of 20000 rows of the four kinds then hold the label of the sample of X. With a window of 5 samples it is 1399 to 2001 of about 4000 rows. `nmi.mi` with white noise as X and its sign as the label has an exact value of 1 bit. The default reading gives 0.99 bits on a regular clock, on intervals with a noise of 2 % and on a rate that falls by 0.2 %. With `'timestamps'` the call gives 0.94, 0.18 and 0.12 bits (part 3).
4. *The step is not done.* Item 5 of the field **Done when** of F-40 has two sentences: "`established/labels_beside_their_samples.py` prints what it prints today. None of its calls names `reading_method`." The first holds and the second does not. The implementing session reported this and left the count as F-40 writes it.
5. *The count is right for slow labels with jitter.* The implementing session named a second kind of labels on a clock that the count reaches. It is one label every 2 s with a jitter of 10 % of a period, read with a window of 0.5 s. A slot is then as long as the window, so the count allows a quarter of a window beyond the two bounds of the reader. Two sentences of F-40 differ for such labels. Its field **Rule** names "the quarter of a period" of item 2 of "The rule in detail". Item 5 of its **Why** counts in slots. Item 4 of its **Change** names that item. The code follows the **Change**. Part 3 of the new script measures both. X answers each label for 0.3 s, so a row with the right label carries 1 bit. With the labels 0.15 s after the starts of the windows, the default reading gives 0.99 bits at a jitter of 0.1 % of a period, 0.93 bits at 5 % and 0.67 bits at 10 %. At 5 % and at 10 % the call warns for 39 and for 254 of 1499 labels. With a quarter of a period it would count 0 and 4. With each interval drawn from 1.9 to 2.1 s the default reading gives 0.07 bits, where `'timestamps'` gives 0.71 bits. The call warns there for 548 of 1498 labels. In every line of part 3 in which the default reading gives less than it gives at a jitter of 0.1 %, the call warns. The count therefore stays in slots, as the **Change** of F-40 has it.
6. *The count with one more condition.* The script builds a second count by hand. It leaves out a label when every other signal of the call that is read on a clock holds, in the same window at the place of the slot, a sample with the time stamp of the label. Such a label is the label of the sample that the row holds beside it. This count is 0 in the 14 calls of item 1. In 41 other calls it is the count of today. They are the 22 cases on a clock, the six cases on no clock, the six lines of slow labels, the three calls in which one of the two signals drifts alone, the two calls with labels on no clock beside an X that drifts, and the two calls with labels 0.3 periods after X on a clock that drifts as the clock of X does.
7. *Three calls that test the condition.* In the first, X lies on a regular clock, but the labels share time stamps that drift with a third signal W. The labels then lie up to one period from the samples of X, so the count stays at 3217 of 20000. In the second, X, W and the labels all have the shared time stamps. The count is 0 there. In the third the labels are twice as fast as X on the clock of X. The count falls from 3215 to 1859 of 20015 labels, because a label between two samples of X has the time stamp of no sample of X.
8. *What the step does not repair.* On time stamps that drift, a label that shares its time stamp with no sample of the row is counted as today. With labels 0.3 periods after X on a clock whose rate falls by 0.2 %, 2990 of 4003 rows of 5 samples hold the labels of the samples of X, and the call warns for 3736 labels. The setting that the warning names leaves 2213 of 4003 such rows, because X is still read on its clock (the last lines of part 2). The cause is the reading of a clock that drifts (point 22 of "What waits for the owner").

**Rule.** Item 5 of the field **Done when** of F-40. Principle 4 makes a Python warning of what "may change how a result should be read". In the 8 calls of item 1 every row is right, yet the setting that the warning names makes the rows worse. `reference/USING.md` says where the reading on a clock puts a label: "A categorical window holds the labels of the samples that a continuous window with the same start holds." A label with the time stamp of the sample that a continuous window holds at its place is the label of that sample. The count is no row and no number of a call. The owner's choice of 12 Dec 2026 gives the warning and its setting.

**Change.**
1. A held label that the count of F-40 finds far from the time of its slot is left out of the count when every other signal of the call that is read on a clock holds, in the same window at the place of the slot, a sample with the time stamp of the label. A call without such a signal leaves no label out. For slot 0 the place is the first sample of the window of that signal. For slot `k` it is the sample `k` label periods after that one, rounded to a whole sample of the signal. Two time stamps are the same within a millionth of a label period. A signal that is read on a clock is a continuous signal without an interpolation or a categorical signal with `reading_method='clock'`. The implementing session chooses the mechanism.
2. The two bounds stay in slots (item 5 of the **Why**).
3. The text of the warning stays. The docstrings of `_window_labels` and of `_warn_labels_off_clock` say which labels are left out.

**Tests.** The 14 calls of part 1 of `established/labels_beside_their_samples.py` give no warning that names `reading_method`. A call with X, W and the labels on shared time stamps that drift gives none. A call with X on a regular clock and with W and the labels on shared time stamps that drift gives the warning. Labels that drift alone beside an X on a regular clock give it. The tests of F-40 for the 22 cases on a clock and the 6 cases on no clock stay. One label every 2 s with a jitter of 10 % of a period gives the warning. Each new test of a call that must not warn fails on the code before the step.

**Pages.** The entry of the warning in `reference/MESSAGES.md` and the paragraph on `reading_method` in `reference/USING.md` say which labels the call leaves out of its count. `reference/TESTING.md` follows. `CHANGELOG.md` gets the entry.

**Numbers.** None change. A call whose labels share drifting time stamps with every other signal on a clock gives no warning about them.

**Done when.**
1. The last line of part 1 of `established/labels_far_from_their_slot.py` shows that the number in the warning is the count of F-51 in 58 of 58 calls. The docstring of the script gets its output after the step.
2. The 14 lines of part 1 for X and labels that share their stamps show a warning for 0 labels. Every line of part 2 shows "no warning" under `clock`. `established/labels_beside_their_samples.py` prints what it prints today. These three are item 5 of F-40. That script prints no warning, so the item is read off the new script.
3. The items 3 and 4 of the field **Done when** of F-40 still hold.
4. `established/rules_as_checks.py` records the same 638 calls before and after the step.
5. `python -m pytest` passes, the snapshot does not change, and the documentation site builds.

**As executed.** The fault reproduced on `7a65585`. Part 1 of `established/labels_far_from_their_slot.py` printed its recorded lines. In 8 of its 14 calls in which X and the labels share their time stamps the call warned for 927 to 3236 labels. A dataset that is read on a clock now gives the time stamp that a window holds at a place (`stamps_held`). A continuous dataset without an interpolation keeps the first sample of each window for it (`_first_sample`). A categorical dataset with `reading_method='clock'` keeps the slot and the sample of each label that it holds. An empty slot gives NaN. A continuous dataset with an interpolation and a categorical dataset with `'timestamps'` give `None`, because they are read on no clock. The categorical dataset keeps the window, the slot and the sample of each far label (`far_labels`) in place of the count of each window (`far_from_slot`). `_warn_labels_off_clock` leaves out a far label of a kept window when every other dataset that is read on a clock holds a sample with the time stamp of the label. The place of slot k is k label periods in samples of the other signal, rounded and limited to the last sample of the window, as the script counts it. The text of the warning stays. The docstrings of `_window_labels` and of `_warn_labels_off_clock` say which labels are left out. So do `reference/USING.md` and `reference/MESSAGES.md`. `reference/INTERNALS.md` says it in its sentence on `_warn_labels_off_clock`, although the field **Pages** does not name that page. Items 1 to 5 of **Done when** hold. The last line of part 1 of the script shows that the number in the warning is the count of F-51 in 58 of 58 calls. Its 14 lines for X and labels that share their stamps show a warning for 0 labels. Item 2 asks that every line of part 2 shows "no warning" under `clock`. The 14 lines of part 2 for shared stamps do. The last two lines of part 2 give the labels the stamps of X plus 0.3 periods. They warn for 3746 and 3736 labels, because item 8 of the **Why** leaves that case to point 22 of "What waits for the owner". The docstring of the script has its output after the step and the 21 lines that changed in their form on `b542968`. Part 3 prints what it printed before. `established/labels_beside_their_samples.py` prints its 43 lines as before. Part 4 of `established/labels_slower_than_the_window.py` prints what it printed before, so item 3 of **Done when** of F-40 holds. The 28 tests of item 4 of F-40 pass. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 196 failures before and after. `tests/test_recorded_samples.py` has 21 new tests. The 14 calls on the stamps of part 1 of `labels_beside_their_samples.py` give no warning. 8 of them fail on the code before the step. The other 6 never warned. Two more calls must give no warning: X, W and the labels on shared stamps that drift, and X, the labels and a second categorical signal on these stamps. Both fail on the code before the step. Five tests check that the warning stays: for W and the labels beside an X on a regular clock, for a second categorical signal on a regular clock, for labels that drift alone, for an X with an interpolation and for one label every 2 s with a jitter of 10 % of a period. They pass on the code before the step. `python -m pytest -m "not slow"` gives 3308 passed and 2 skipped. The documentation site builds without a warning.

---

### F-52 A slow label follows its rule on every route and at its bound

**Why.** F-39 gave a label that is slower than the window to the window whose start is nearest to it. `reference/USING.md` states the rule. A window that is shorter than one period of its labels "holds the label that its start takes only when the label lies at most 0.55 windows before the start or less than 0.45 windows after it". `grid.slotted_samples` has the rule. The review of the third round compared the windows of 1494 configurations of slow labels with it (the part "The reviews of the batches"). 1271187 kept windows follow the rule. Two kinds of windows do not. `established/label_readers_after_the_third_round.py` has both.

1. *The route by sample number does not read the rule.* A row plan cuts its rows by sample number when every signal lies on a regular clock, the signals start within half a period of the slowest one and they step together (`RowPlan.route`, data/plan.py). A signal lies on a regular clock when it has exact time stamps, a `sample_rate` or no time stamps. Time stamps are exact when each interval equals the period within a millionth of it (`grid.stream_period`). A call on a regular clock with a step of a whole number of label periods takes this route. Row i then holds label i, wherever that label is stamped. The call is `nmi.data.create_dataset(X, nmi.Categorical(labels, timestamps=t), window_size=0.5, step_size=2)` with X at 100 Hz from 0 s and one label every 2 s. When the first label is stamped 0.9 s after the first sample of X, every window holds a label that is stamped 1.8 windows after its start. That is 0.4 s after the end of the window. When the first label is stamped 0.3 s before the first sample of X, every window holds a label 0.6 windows before its start. In both cases the call keeps 98 of 98 windows and gives no message. Labels with `sample_rate=0.5` and no time stamps beside an X that is stamped from 0.9 s give the same fault. The call keeps 50 of 50 windows, each with a label 1.8 windows before its start.
2. *The same time stamps with a jitter of 0.01 ms.* The call then takes the grid in time. The grid starts on the sample of X at or after the first label. The first case keeps 98 of 99 windows, each with its label on its start. The second case stops with "No window is left. 99 of 99 windows were dropped (100%). The signal `y` has no label in 99 of them."
3. *What it costs.* The labels have two classes. X answers each label for 0.3 s. With the first label 0.9 s after the first sample of X, `nmi.mi` gives 0.01 bits on 1500 of 1500 windows on exact time stamps, without a warning. With the jitter it gives 1.00 bits. With the first label 0.1 s after the first sample of X both give 1.00 bits.
4. *The fault is older than the round.* The code before the round cuts the same rows on exact time stamps (a run of the review on `47841fb`).
5. *A label 0.45 windows after a start is held by two windows.* With a step as long as the window such a label lies 0.55 windows before the next start. The condition of F-39 takes a label "at most 0.55 windows before" a start with a tolerance of a millionth of a window. It takes a label "less than 0.45 windows after" a start without one. A label less than a millionth of a window before that place is therefore held by both windows. At the place itself the rounding of the time stamps decides. With one label every 0.075 s and a window of 0.05 s every third label lies there. 195 of these 266 labels are held by two windows. A billionth of a second earlier all 266 are. A billionth of a second later none is. Time stamps in whole milliseconds reach the place. With one label every 0.3 s from -0.21 s, X at 100 Hz from 0 s and a window of 0.2 s, 30 labels are held by two windows. The fault is new with F-39. Before the round every window near such a label held it.
6. *The moved rows.* Part 4 of the script moves the rows by the offset of the windows, with the first label 0.1 s after the first sample of X. On the route by sample number the label has one sample for each step, so it stays where X moves. X moves in 97 of 97 rows at every offset up to 1.99 s, but each row keeps its label. On the grid in time a row moves only while a label lies inside the two bounds of its moved window. X moves in 98 of 98 rows at offsets of 0.05 s and 0.2 s and in none at 0.5 s and 1.5 s, where a row keeps its unmoved window (item 12 of "The rule in detail"). F-35 has the rule of the offsets.

**Rule.** The paragraph on a categorical window of `reference/USING.md`, in the words above. The owner chose this reading on 12 Dec 2026 (F-39). Principle 1 asks for one place that says which window holds a slow label. F-39 made `grid.slotted_samples` that place. Rule 6 of the audit rules of `CLAUDE.md` takes the path that does not follow a rule for the fault. For item 5, item 1 of the change of F-39 says that with a step as long as the window "each label is then held by one window". Item 1 of the change of W-13 gives the comparison of a pause with the gap "a small tolerance, so that the rounding of a time stamp does not decide". F-33 gave this tolerance to the edges of a bin. F-39 gave it to the bound before a start.

**Change.**
1. A call whose categorical signal is read on a clock and whose window is shorter than one period of that signal reads its labels by the rule of F-39 on every route. Whether the window is shorter is judged as `grid.slotted_samples` judges it, with the hundredth of a period of F-39. The rows, the dropped windows, the zero rows of a plan that keeps every window and the message are those of the same signals on the grid in time. The implementing session chooses the mechanism. Such a plan can take the grid in time, as a plan with `reading_method='timestamps'` does.
2. `grid.slotted_samples` judges both bounds with the tolerance of a millionth of a window. A window holds a label that lies up to 0.55 windows and a millionth of a window before its start. It holds no label that lies 0.45 windows less a millionth of a window after its start, or later. The docstrings of `grid.slotted_samples` and of `_window_labels` state the two bounds and follow.

**Tests.** On exact time stamps with a step of one label period, a window holds a label only within the two bounds, for the eight places of the first label of part 1. The same holds for labels with a `sample_rate` and no time stamps. A call in which no window has a label of its own stops with the message of F-39. A moved row holds a label only within the two bounds of its moved window. A label 0.45 windows after a start, a billionth of a second before that place and a billionth of a second after it is held by one window. Each test fails on the code before the step.

**Pages.** `reference/INTERNALS.md` says which route such a plan takes, if the mechanism changes the route. `reference/TESTING.md` follows. `CHANGELOG.md` gets the entry.

**Numbers.** They change for a categorical signal that is slower than the window, on a regular clock and with a step of a whole number of label periods. The moved rows of such a call change as well, so a call with the default `use_random_window_offset=True` trains on other rows. They change for a label within a millionth of a window of the place 0.45 windows after a start. No case of the snapshot reads a categorical signal that is slower than the window (F-39, **As executed**).

**Done when.**
1. In part 1 of `established/label_readers_after_the_third_round.py` every line with exact time stamps and the line of the labels with a `sample_rate` show a held label that is stamped -0.55 to +0.45 windows after the start of its window, or the message "No window is left".
2. The line of `nmi.mi` with the first label 0.9 s after the first sample of X shows on exact time stamps the estimate of the same line with the jitter, within 0.05 bits, or a call that stops with the message of F-39.
3. Every line of part 2 shows "0 labels are held by two windows".
4. `established/rows_of_every_path.py` gets cases with slow labels on exact time stamps and a step of one label period. Every case follows its rule. In part 4 of the new script the two lines show the same rows that move at each offset. `established/moved_rows_of_every_path.py` prints what it prints today.
5. The record of `established/rules_as_checks.py` changes only in calls that the field **Numbers** names.
6. `python -m pytest` passes, the snapshot does not change, and the documentation site builds.

**As executed.** The fault reproduced on `6f23ef6`. Parts 1, 2 and 4 of `established/label_readers_after_the_third_round.py` printed their recorded lines. `RowPlan.route` now sends a plan to the grid in time when a categorical stream is read on a clock and the window is shorter than one period of that stream by more than a hundredth of a period. It reads the period as the route does (`grid.stream_period`) and the hundredth from `_WHOLE_TOLERANCE`, as `grid.slotted_samples` does. A categorical stream with `'timestamps'` took the grid in time already. The rows, the dropped windows and the message are therefore those of the grid in time. `grid.slotted_samples` now judges the bound after a start with the tolerance of a millionth of a window, as it judges the bound before a start. Both bounds lie a millionth of a window earlier. The docstrings of `grid.slotted_samples` and of `_window_labels` say so. `reference/INTERNALS.md` says which route such a plan takes and states the two bounds. Items 1 to 6 of **Done when** hold. In part 1 of the script every line with exact time stamps holds its label on the start of its window. For the first label 0.3 s and 0.9 s before X the call stops with "No window is left" instead. The line of the labels with a `sample_rate` stops with that message as well. The script called `create_dataset` there without catching a refusal. It now catches it, as it does for the other lines of part 1. The line of `nmi.mi` with the first label 0.9 s after X gives 1.00 bits on exact time stamps, where it gave 0.01 bits. The line with the jitter gives 1.00 bits as before. Every line of part 2 shows that 0 labels are held by two windows. With one label every 0.075 s, the three lines keep 533 of 799 windows, one for each label. In part 4 the two lines show the same rows that move at each offset. The docstring of the script has its output after the step and the 14 lines that changed in their form on `b542968`. `established/rows_of_every_path.py` has a part 6 with 16 cases of slow labels on exact time stamps with a step of one label period. All 16 follow the rule. On the code before the step 7 of them broke it. The rule of a categorical window in that script has the two bounds of the step. A call that stops with "No window is left" follows the rule there when no window of its grid holds a label by the rule. Parts 1 to 5 print the same 111 lines as before. `established/moved_rows_of_every_path.py`, `established/audit_reproductions.py`, `established/labels_under_each_reading.py`, `established/which_window_holds_a_slow_label.py` and `established/labels_slower_than_the_window.py` print the same lines before and after the step. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls, so no call of the record is of the kinds that the field **Numbers** names. The checks give 196 failures before and after. `tests/test_recorded_samples.py` has 15 new tests. 11 of them fail on the code before the step. The other 4 pass there. On the route by sample number the first label 0, 0.1 and 0.2 s after X lies within the bounds as well. A label a billionth of a second after the bound was held by one window before the step. `python -m pytest -m "not slow"` gives 3323 passed and 2 skipped. The snapshot does not change. The documentation site builds without a warning.

---

### F-53 Two labels with one time stamp are read at their time stamps

**Why.** Under `reading_method='timestamps'` a window holds every label that is stamped inside it. A slot counts its labels (F-40, way c). Two labels can have one time stamp, for example two events of a device that stamps in whole milliseconds. The call stops on such labels: "The timestamps of nmi.Categorical() of 'y' must increase from each sample to the next." `check_record` (data/plan.py) refuses equal time stamps for every record with a clock. The reader of F-40 can hold such labels. `grid.stamped_samples` puts both labels into one window and one slot. Every label inside a window is held once (part 3 of `established/label_readers_after_the_third_round.py`). Two spikes with one time stamp run in the same call. A reader of the review met the refusal in 27 of 1653 calls with `reading_method='timestamps'`. One case stays without an answer. `grid.sample_clock` takes the median of every interval of the time stamps. With two labels on every time stamp half of the intervals are 0. The period is then 0 s, where the time stamps without their copies give 0.226 s (the last line of part 3). `grid.samples_in` divides by the period.

**Rule.** Principle 2: "The library refuses a call only when it cannot give it a meaningful answer, and the message gives the reason." Decision 1 of `CLAUDE.md` says the same. The owner chose way c on 13 Dec 2026. Under it a slot with two labels holds their number, so the call has an answer.

**Change.**
1. `check_record` accepts equal time stamps for a categorical signal with `reading_method='timestamps'`. Time stamps that go back are refused, as today.
2. The period of the signal stays the period of item 1 of "The rule in detail", "the median interval of its time stamps". The owner agreed on 8 Dec 2026 "that no option chooses another one" (W-13, **After the review**). Where half or more of the intervals are 0, that period is 0 and a window has no number of slots. The call stops there with a message that gives this reason.
3. For a categorical signal with `reading_method='clock'` the refusal stays. The reading on a clock has one sample at each time. The message says so and names `nmi.Categorical(..., reading_method='timestamps')` for labels that are read at their time stamps. Principle 5 asks that a message says "what the call received and what the library needs".

**Tests.** With two labels on one time stamp under `reading_method='timestamps'`, the call runs with each of the three encodings. Under `'full_trajectory'` their slot holds 2 in the column of one category, or 1 in each of two columns. With two labels on every time stamp the call stops with a message that says that the period of the labels is 0. Under `'clock'` the call stops and its message names the setting. Each test fails on the code before the step.

**Pages.** The paragraph on `reading_method` in `reference/USING.md` says that labels can share a time stamp under `'timestamps'`. `reference/TESTING.md` follows. `CHANGELOG.md` gets the entry.

**Numbers.** None change. A call that stopped runs, when the period of its labels is above 0.

**Done when.** The first line of part 3 of `established/label_readers_after_the_third_round.py` shows that the call runs. The last line shows a call that stops with a message about a period of 0. `python -m pytest` passes, the snapshot does not change, and the documentation site builds.

**As executed.** The fault reproduced on `ebb2c16`. Part 3 of `established/label_readers_after_the_third_round.py` printed its recorded lines. `check_record` now hands the order of the time stamps to `_check_order`. A categorical record with `reading_method='timestamps'` accepts equal time stamps. Time stamps that go back are refused with "must not decrease from one label to the next". Its period is the period of item 1 of "The rule in detail", as `grid.sample_clock` measures it. Where that period is 0, the call stops with the reason: "The period of the labels of ... is 0, because half or more of the intervals between their time stamps are 0." The message says that the period is the median interval and that a window has one slot for each period. A categorical record with the default `'clock'` keeps the refusal of equal time stamps. Its message gives the number of labels with the time stamp of the label before them, says that the reading on a clock holds one sample at each time and names `nmi.Categorical(..., reading_method='timestamps')`. Every other record keeps the message of today. The record checks the setting of the record, as `check_record` checks the other settings of a record before the call resolves them. A grid over `reading_method` therefore stops on equal time stamps with the message of the reading on a clock. `reference/USING.md` says in its paragraph on `reading_method` that labels can share a time stamp under `'timestamps'`, that a period of 0 stops the call and that the reading on a clock refuses such labels. `reference/MESSAGES.md` lists warnings only, so the two messages are no entries of it. The items of **Done when** hold. The first line of part 3 of the script shows that the call runs and keeps 87 windows. The last line shows the call that stops with the message about a period of 0. The docstring of the script has its output after the step and the two lines of part 3 in their form after F-52. The record of `established/rules_as_checks.py` is the same before and after the step in all 638 calls. The checks give 196 failures before and after. `established/audit_reproductions.py` prints the same 117 lines. `established/separate_audit_reproductions.py` prints the same lines except its line on F-50, because the copy of the code before the step has no git repository and so no tag. `tests/test_recorded_samples.py` has 7 new tests: two labels on one time stamp under each of the three encodings, two classes in one slot under `'full_trajectory'`, the refusal of a period of 0, the refusal under `'clock'` that names the setting and time stamps that go back under `'timestamps'`. All 7 fail on the code before the step. `python -m pytest -m "not slow"` gives 3330 passed and 2 skipped. The snapshot does not change. The documentation site builds without a warning.

---

## Index of steps

F-39 and F-40 are done. F-51 to F-53 come first in the fourth round of `bugs`. No step waits for an answer of the owner. F-50 runs with the release. F-36 is optional.

**The release**
- [x] F-01 No file outside `plan/` names the plan

**The bugs**
- [x] F-02 The figures of the pairs read the names of the pair columns from the result
- [x] F-03 The ceiling of each gamma is converted once
- [x] F-04 A rigorous difference reports the ceiling of each gamma

**The streams**
- [x] F-05 The keys of the earlier group of the streams leave the engine
- [x] F-06 A producer takes the plan

**The registry**
- [x] F-07 One table and one word for an analysis
- [x] F-08 The registry names a quantity as its function does (the clause of G-02 on the messages and on the entries of the conditional transfer entropy waits, point 7)

**Dead code, second copies and misplaced code**
- [x] F-09 Delete what no public call reaches (item 13 is F-31)
- [ ] F-10 One home for what is written twice
- [ ] F-11 Code in the module of its job

**What a user reads**
- [ ] F-12 The pages say what the library does
- [ ] F-13 The docstrings and the comments say what the code is
- [ ] F-14 The messages use the names of the finished library
- [ ] F-15 The tutorials and the figure notebook
- [ ] F-16 Public names that keep words of the earlier form

**The tests and the guards**
- [ ] F-17 The tests name and test what the library has
- [ ] F-18 The guards catch what they missed

**Older behaviour**
- [ ] F-19 A lag that is no whole number of samples (replaced by F-24)
- [ ] F-20 Every value is checked before any work
- [ ] F-21 The warning of the blocked split counts the row between
- [ ] F-22 The log of the defaults
- [ ] F-23 Smaller points of the older behaviour

**The second audit: the library against its written rules**
- [ ] F-24 The lag follows the time settings of its call (after F-32 and F-37)
- [ ] F-25 A count of samples and a duration follow one rule each
- [ ] F-26 The call says which rows it leaves out
- [ ] F-27 Three more settings have two names
- [ ] F-28 More settings that a call accepts and does not read
- [ ] F-29 More messages that say what is not so
- [ ] F-30 What the implementing session decided alone
- [ ] F-31 The smoothing function of the user is a setting of `nmi.Evaluation`
- [x] F-32 A categorical signal on a grid in time gets the labels of other samples
- [x] F-33 A spike on the edge of a bin is counted on either side
- [ ] F-34 A call with several workers in a script without the `__main__` guard never returns
- [ ] F-35 The offset of the windows does not keep two signals paired, and a call does not say that it moves its windows (after F-32 and F-37)

**The shape**
- [ ] F-36 A long function is divided where that is easy (optional, last)

**After the review of the batch `bugs`**
- [x] F-37 A categorical window reads the samples that a continuous window reads (before F-24 and F-35)
- [x] F-38 A chunk reads the rows of the whole plan
- [x] F-39 A label that is slower than the window belongs to one window (decided on 12 Dec 2026, runs now)
- [x] F-40 The user says that labels are read at their time stamps (decided on 12 and 13 Dec 2026, after F-39)

**The findings of the separate audit of 13 Dec 2026**
- [x] F-41 `equalize_rows` cuts rows for spike signals and for the pairs of a function over time
- [x] F-42 A function over time reads a setting of a record from the grid (before F-26, item 9)
- [x] F-43 A value of a grid gets the refusal of a fixed setting
- [x] F-44 The matrix of the pairs holds the values of the dataframe
- [x] F-45 A plain estimate of KSG below zero is reported as 0 (decided on 13 Dec 2026)
- [x] F-46 A circular shift without room stops the call
- [ ] F-47 The record of a result holds what the call ran (with F-16, item 2)
- [ ] F-48 A call with a list is judged for each value of the list
- [ ] F-49 The values of a list run in parallel, as the pairs do (decided on 13 Dec 2026, after `streams`)
- [ ] F-50 The tag `v1.0.0` exists already (with the release, P-05)

**After the review of the third round of `bugs`**
- [x] F-51 A label beside the sample of another signal is not counted as far from its slot (closes item 5 of F-40)
- [x] F-52 A slow label follows its rule on every route and at its bound
- [x] F-53 Two labels with one time stamp are read at their time stamps
