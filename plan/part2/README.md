# Part 2: plan to consolidate NeuralMI before its first release

**State on 7 Dec 2026.** Part 1 (`plan/part1/`) is executed and pushed, and the library is correct
as it is. This plan is the next stage. The owner and the author discussed it point by point until 7
Dec 2026. Every phase is ready since that day. The execution happens in a session of its own. That
session starts with `HANDOVER.md` of this folder. It says in which order the phases run, what to
read and how one step is done.

On 3 Dec 2026 every remaining step was compared with the code as it is after Part 1 (commit
`b712070`). Of 81 steps, 65 stand as written, and 44 of those needed new line numbers. Ten steps
are partly done by Part 1, and six needed a correction of a detail. No step is obsolete. A step
that changed carries a paragraph **After Part 1**. The steps A-02 and A-03 were left out of the
comparison, because their form was open.

On 4 Dec 2026 the steps of phase A were rewritten for the form that the owner decided, and a
phase N was added for the names. The plan then has 95 open steps: the 81 of the comparison, A-02
and A-03, four new steps of phase A (A-11 to A-14) and the eight steps of phase N.

On the same day one independent reader compared the rewritten steps with the decisions, with the
record of the names and with the code. Its 14 findings were checked against the files, and the steps
were corrected. Six corrections change what a session does. A-11 runs after phase N, because it is
written with the names after the renaming. A step edits the source of a tutorial cell and does not
run the notebook (rule 7). `tests/test_call_forms.py` grows step by step. `run.py` becomes
`engine.py` alone (E-14). N-02 does not rename the settings that A-12 has renamed already. After the
sixteenth answer N-02 renames 100 settings and A-12 renames 11. The options that A-10 and E-08 add
have suggested names.

On 7 Dec 2026 the owner decided how a call describes its signals, how four functions name their
direction, a rule on messages and a rule on names (the eighteenth to the twenty-first answer). The
steps of phase W, of phase A and of phase N were rewritten for these answers on the same day. Phase
W has five new steps (W-12 to W-16) and phase A has one (A-15). The plan then has 102 open steps.
107 settings change their name. A-04, A-12 and A-15 give 19 of them their names, so N-02 renames 88.

At the end of that day three independent readers checked the plan. The first read the handover as a
new session reads it. The second compared the steps of phase W with the rule and with the code. The
third compared the steps of the phases A and N with `call_forms.py`, with the record of the names
and with the code. Their findings were checked against the files. The steps were corrected where a
finding was right. Four corrections change what a session does. The phases run in the order of their
files, so phase W runs before phase T. `GridShifter.moves` keeps its answer in W-13, because a row
of a continuous stream can still move by one sample (item 6). Between W-13 and W-14 the rows of a
quantity over time keep the reader of today (W-13, item 12). A-03 writes the switch of the two
directions as `bidirectional` until N-02 renames it. The line numbers of four files were brought to
commit `1b49b14` ("About this plan").

Fourteen things in this folder are known to change.

1. The steps B-01 to B-13, X-01 to X-07 and X-10 moved to `plan/part1/fixes.md` and are closed.
   X-03 changed no code, because the datasets read the `device` argument. Part 1 also fixed the
   five behaviours that this plan had left to the consolidation (B-14 and C-01 to C-04). It added
   the steps B-16 to B-21 and C-05.
2. The form of the public API in phase A was rejected. The owner decided the new form on 3 Dec
   2026 in three answers, with the rule for how a setting is passed (see "The public API at the
   end" below). The owner accepted the rules of a name on 4 Dec 2026, and then the
   last open names, four moves between groups, a new group `nmi.Evaluation` beside
   `nmi.Training`, and the names of `nmi.dimensionality` (`names.md`). A fourth blind reading
   read every name. The names are decided. Six smaller changes come with them, and the owner
   answered them on the same day. The last answer decided that an encoder is chosen, loaded and
   frozen by three settings (step A-11), and that the module with the transform classes is
   `nmi.transforms` (`names.md`). The steps of phase A describe this form since 4 Dec 2026, and the new phase N contains the work on the names
   (`5_api_pages_release.md`). `call_forms.py` tests the form with the names after the renaming.
3. Phase S (the safety net) is still needed. The flow test of Part 1 (`tests/test_flow.py`)
   compares the two routes of a call with each other and stores no numbers.
4. The owner decided on 3 Dec 2026 that the library creates no samples by default (see "A window
   contains recorded samples only" below). After a comparison of the two readings the owner decided
   on 4 Dec 2026 how a stream is read. A window contains recorded samples only, a window with a hole
   is dropped, and the user can ask for an interpolation with `interpolation_method` and
   `gap_factor`. In the eleventh answer on the same day the owner decided the three kinds of
   interpolation that the library offers by name. In the twelfth answer the owner decided the last
   two details. The call warns when fewer than half of the windows are left. Of the three coverage
   settings of today a continuous stream keeps only the warning about filled windows. Phase W was
   rewritten on 7 Dec 2026, after the decision on the shape of `nmi.Processing` (item 10).
5. In the thirteenth answer on 4 Dec 2026 the owner answered thirteen small points (see "The
   thirteenth answer" below). Eleven were decided there. The fourteenth answer decided the
   other two. They were `pairwise` for a quantity that depends on the order of its two signals,
   and what becomes of `ROADMAP.md`.
6. The fourteenth answer on 4 Dec 2026 also decided three of the five details that followed
   from the thirteenth (see "The fourteenth answer" below). Two points are open after it. The
   first is how the settings of `nmi.dimensionality` are organised. The second is how a window
   stores a spike at its start.
7. In the fifteenth answer on 5 Dec 2026 the owner decided that an empty list of widths means no
   hidden layer. The owner also said what is not resolved in the two open points (see "The fifteenth
   answer" below). Both stayed open, each with a new suggestion of the author.
8. In the sixteenth answer on 5 Dec 2026 the owner decided both points (see "The sixteenth answer"
   below). The six tuning numbers of `nmi.dimensionality` become constants of its module (A-12). A
   default call stores a spike at the start of a window as today and warns. The warning names a pad
   that a user can set (W-11, a new step). The plan has 96 open steps with it. The owner also
   confirmed that the fixes B-23 and B-24 stay in Part 1 and that the ideas file is `IDEAS.md`.
9. In the seventeenth answer on 5 Dec 2026 the owner asked that the warning for a depth beside a
   list of widths says what to do. Step B-25 of Part 1 did that. The owner also asked which form
   of the large topic is the cleanest, the most consistent, easy to use and not confusing for a
   user. The author answered with a test on six readers and with one suggestion for each of the
   three questions (see "The seventeenth answer" below). The owner decided two of them in the
   eighteenth answer.
10. In the eighteenth answer on 7 Dec 2026 the owner took the shape in which the description of a
    signal travels with the signal. The owner also took one function for plain MI. The owner said
    that a quantity that needs a direction can name it. The owner asked whether this works and how
    large it is (see "The eighteenth answer" below). `signals.md` says what follows from the shape.
    Phase W, the steps of phase A, `names.md` and `call_forms.py` describe the decided form since 7
    Dec 2026.
11. In the nineteenth answer on 7 Dec 2026 the owner agreed that a described signal is a record and
    took the form of the direction with the required keywords `source=` and `target=`. The owner
    accepted three of the four small suggestions of `signals.md`. For the fourth the owner gave a
    rule on messages. A message is written for a person who uses the library for the first time and
    names no earlier form of the library (principle 5, see "The nineteenth answer" below).
12. In the twentieth answer on 7 Dec 2026 the owner confirmed the message for spike times that are
    passed without `nmi.Spikes`. The owner asked whether every input that is written in the wrong
    place is told where it belongs. The author answered with one rule for a name that a place does
    not have (see "One answer for a name that a place does not have" below). The owner also agreed
    that an implementing session pushes after a phase.
13. In the twenty-first answer on 7 Dec 2026 the owner confirmed the rule on names and said how the
    branches are used. The planning is pushed to `dev`. `main` then gets the corrected library. The
    implementation runs on a branch of its own, in a local session (see "The twenty-first answer"
    below). The owner added a rule for the text that Part 2 writes. A paragraph has no forced line
    break (rule 9 of "How to use this plan").
14. In the twenty-second answer on 7 Dec 2026 the owner gave the go for the update of `main` and
    confirmed the name of the branch of the implementation, `streamlined`. `main` has the library of
    Part 1 since commit `892dfba`. The owner also agreed that each push of the branch is tested on
    GitHub (see "The twenty-second answer" below).

## The points to discuss before the execution

The owner and the author went through these points one at a time until 7 Dec 2026. A point that was
settled moved to "Decisions" below. The steps that it changes were rewritten. Two points are left to
the implementation. Step E-08 fills the table of point 3. The choices of point 8 are asked before
the steps of the release.

| # | Point | State |
|---|---|---|
| 1 | The form of a call (A-02, A-03, A-12, A-13, E-09) | The owner decided the form on 3 Dec 2026 in two answers. Each quantity is a function of its own with the arguments that it allows. `run` and `mode` go, `lag` and `pairwise` are arguments, `dimensionality` and `precision` are functions, the names stay full, and a wrong argument stops with a message that names the right function. The owner agreed on 3 Dec 2026 to the rule for how a setting is passed: a group is always an object, a step is `True` or an object, and every other argument is a plain value. One signal with `pairwise` is the one exception to two signals, and `bidirectional` stays as `both_directions`. `call_forms.py` tests the rule. Repeats are a setting of the run, `n_repeats` (decided on 4 Dec 2026). Since 4 Dec 2026 every function takes eight groups, with `evaluation=nmi.Evaluation(...)` beside `training`. The steps of phase A describe this form since 4 Dec 2026. The thirteenth answer (4 Dec 2026) decided three of the four details that were open. The permutation test runs 25 permutations by default. The cut to the same number of rows is an option of every sweep that changes the number of rows. The six tuning numbers of `dimensionality` are grouped in an object. The fourteenth answer (4 Dec 2026) decided the fourth detail, `pairwise` for a quantity that depends on the order of its two signals (answer A of "Two directions and `pairwise`"). It also decided the default of `warn_permutations_below`, the name `equalize_rows` and the place of `warn_networks_above`. The same answer rejected the name of the object for the six tuning numbers. In the fifteenth answer (5 Dec 2026) the owner said that a user is unlikely to set the six tuning numbers and that their names mean nothing to a user. The sixteenth answer (5 Dec 2026) decided that the six are constants of the module and no settings (see "The sixteenth answer"). The eighteenth answer (7 Dec 2026) changed two things of this form. A function takes seven groups, because the group `nmi.Processing` goes (point 2). The two signals of four functions are passed by the required keywords `source=` and `target=` (point 10, decided in the nineteenth answer). The twentieth and the twenty-first answer (7 Dec 2026) decided one rule for a name that a place does not have (see "One answer for a name that a place does not have"). The steps of phase A describe the form of 7 Dec 2026 |
| 2 | The details of the rule that a window contains recorded samples only: what a user can ask for on purpose, and what becomes of the coverage settings | The owner decided the reading in the tenth answer (4 Dec 2026), after a comparison of the reading of today with recorded samples (`established/reading_rules_exact.py`, `established/reading_rules_library.py`). A window contains recorded samples only. A hole is a pause longer than `gap_factor` sample periods, with the default 1.5, and a window with a hole is dropped. `interpolation_method` asks for an interpolation. In the eleventh answer (4 Dec 2026) the owner decided that the library offers three kinds by name (`'linear'`, `'previous'` and `'sinc'`). The owner also agreed that the small-sample warning of today names the drop. The owner asked whether a window still needs a recorded part when the user asks for an interpolation. The author compared the two answers (`established/filled_windows.py`). In the twelfth answer (4 Dec 2026) the owner decided the rest. The call warns when fewer than half of the windows are left (`warn_retained_window_fraction_below=0.5`). The 20 % rule (`min_coverage_fraction`) goes for a continuous stream. The warning about filled windows stays (`warn_bridged_fraction_above`). The warning about zeros outside the recording goes (`padded_share`). The details of the rule are decided. The shape of `nmi.Processing` was open until 7 Dec 2026. In the eighteenth answer the owner decided that the description of a signal travels with the signal (`signals.md`). The group `nmi.Processing` goes. Phase W is rewritten from `signals.md`. In the nineteenth answer (7 Dec 2026) the owner agreed that a described signal is a record. The owner accepted the names of the three classes, the reading of a plain array and what a record shows. For the message about spike times without `nmi.Spikes` the owner gave a rule on messages (principle 5) and confirmed the message in the twentieth answer. Phase W was rewritten on 7 Dec 2026 (W-12 to W-16). Step A-15 writes the signals |
| 3 | The table of what can be combined with what (E-08) | open |
| 4 | `Results.best`: the ranking by held-out MI, a column for the gap, and no rule of its own for configurations that the held-out rows cannot tell apart (A-07) | agreed by the owner on 4 Dec 2026, in the thirteenth answer |
| 5 | The Gaussian estimator on the same rows as the trained estimators (A-10) | agreed by the owner on 4 Dec 2026, in the thirteenth answer |
| 6 | The renames of `run.py` to `engine.py` and of `logger.py` to `messages.py` (L-10, E-14) | agreed by the owner on 4 Dec 2026, in the thirteenth answer. With the decided form no public function is called `run`, so the plan no longer adds a module `api.py`. The public functions stay in `quantities.py`. They are fourteen since 7 Dec 2026 |
| 7 | The optional steps: seaborn (X-11), the generators (A-09), and the names `random_flip_h` and `random_flip_v` (W-10) | decided on 4 Dec 2026, in the thirteenth answer. X-11 and A-09 are executed. `random_flip_h` becomes `random_flip_vertical`. `random_flip_v` becomes `random_flip_horizontal` |
| 8 | The choices of the release (phase P) | open. The fourteenth answer (4 Dec 2026) decided what becomes of `ROADMAP.md` and of the changelog (see "The ideas file and the changelog"). The sixteenth answer (5 Dec 2026) decided the name of the ideas file, `IDEAS.md` |
| 9 | The order and the size of the execution | decided on 7 Dec 2026, in the twenty-first answer. The implementation runs phase by phase on a branch of its own, in a local session of the owner, and pushes after each phase (see "The twenty-first answer"). The branch is `streamlined` (see "The twenty-second answer"). `HANDOVER.md` gives the order of the phases |
| 10 | Named roles for transfer entropy, `source=` and `target=` (found by the panel) | The author kept `transfer_entropy(x, y, ...)` in the seventeenth answer. In the eighteenth answer (7 Dec 2026) the owner said that a quantity that needs a direction can name it, as `given=` names the conditioning signal, and asked whether this works and how large it is. The author suggested two required keywords for four functions (`established/named_direction.py`). In the nineteenth answer (7 Dec 2026) the owner took this form. The four functions take their two signals as `source=` and `target=` |
| 11 | One argument for an analysis and its settings, in place of `mode='lag'` with `lag=nmi.Lag(...)` (found by the panel) | settled inside point 1 on 3 Dec 2026. `mode` goes, and `lag=` and `pairwise=` are arguments |
| 12 | The three functions for plain MI once `run` is `mi`: `mi`, `instantaneous_mi` and `block_mi` | decided on 7 Dec 2026, in the eighteenth answer. Plain MI is one function, `mi`, with `window_size`. `instantaneous_mi` and `block_mi` go |
| 13 | Whether each setting reads in plain language: the arguments of the functions and the fields of `Model`, `Training`, `Processing` and the other groups, 195 names | The owner read the first audit on 3 Dec 2026, accepted every suggestion that the answer did not mention, and raised five points: `use_` for every switch, more general rules at the start or the end of a name, `split_method`, the names that stayed unclear, and the functions, the groups, the values and the keys of a result. `names.md` contains the answers of the author: eleven rules that `names_grammar.py` tests on all 195 settings, 118 new names, four blind readings (131 names of today read right by both readers, 182 after, and none read wrong by both), and an audit of the functions, the values and the keys. On 4 Dec 2026 the owner accepted the rules, `split_method` with one name for a setting everywhere, `estimate` as the word for the value in a result, `coding_precision`, `DifferenceWarning` and `n_repeats`. In a fifth answer on the same day the owner accepted `custom_quantity`, four moves between groups and the names of `nmi.dimensionality`. The last blind reading is done. The names are decided. Six smaller changes come with them, and the owner answered them in a sixth, a seventh and an eighth answer. The last two questions are decided. A network of torchvision is a value of `encoder`, as in `encoder='resnet18'`, with the switches `use_pretrained_weights` and `freeze_encoder`. The module with the transform classes is `nmi.transforms`. The classes of `nmi.models` that end in `Embedding` end in `Encoder` (ninth answer). The work on the names is phase N. The twelfth, the fourteenth and the sixteenth answer changed the counts. After the sixteenth answer 111 names change, ten settings go and eleven are new (`names.md`, "The sixteenth answer of the owner") |
| 14 | The layout of `nmi.Training`: 44 settings of four kinds, and two blind readers looked in another group for 13 of them. One option is a new group for how the estimate is read from the training curve and checked (found by the audit of the names) | decided on 4 Dec 2026: two groups. `nmi.Training` keeps the 18 settings of the optimisation. The new group `nmi.Evaluation` contains the 23 settings that say how the estimate is read from a training run and checked. In the fourth reading both readers placed in `evaluation` all 18 of its settings that are no warning threshold (`names.md`, "Where a reader looks for a setting"). `warn_retained_window_fraction_below` of the twelfth answer is the 24th setting of `nmi.Evaluation` |
| 15 | How a window of spike times stores a spike at its start. Today such a spike reads as a slot without a spike (found in the former `ROADMAP.md`) | decided on 5 Dec 2026, in the sixteenth answer (W-11). A default call stores its windows as today. It warns when more than 1% of the spikes of a stream read as a slot without a spike. The warning names a pad that a user can set, and `padding_value=-1.0` stays the other option. The way to this decision: the author suggested a value of -1 for a slot without a spike. In the fourteenth answer (4 Dec 2026) the owner remembered that this value can bias an estimate and asked for other ways. "A spike at the start of a window" compares six ways on two benchmarks (`established/spike_at_window_start.py`) and ends with three ways that remain. In the fifteenth answer (5 Dec 2026) the owner asked for a message and for an option that the message names. "A spike at the start of a window, after the fifteenth answer" checks the default shift of the windows and compares two options. "The sixteenth answer" gives the decision |

**What is open at the handover, on 4 Dec 2026.** After the tenth answer the owner asked for the
handover to the implementing session, and for a discussion of whatever was still open. The open
points were four groups. The author takes them with the owner in this order. The twelfth answer
closed the first group. The thirteenth answer decided eleven of the thirteen points of the third.
The fourteenth answer decided the other two. Two points that followed from the thirteenth answer are
open. They are group 5 below. The fifteenth answer (5 Dec 2026) left both open. The sixteenth answer
decided both. The groups 2 and 4 are open. The owner said that the large topic of group 4 follows
the two points ("Once those are clear, we can talk the large topic"). The eighteenth to the
twenty-first answer (7 Dec 2026) closed the groups 2 and 4.

1. *The three details of point 2.* The author asked them after the tenth answer: when the
   message about dropped windows is a warning, the kinds of interpolation with a name, and the
   three coverage settings of today. The owner answered in the eleventh and in the twelfth
   answer on 4 Dec 2026. All three are decided (see "The twelfth answer" in the next section).
2. *How the implementation runs.* The author asked two questions on 4 Dec 2026. The first is whether
   an implementing session pushes to `dev` after every phase or once at the end of the
   implementation. In both cases a session does one phase, runs the whole test suite, reports to the
   owner and stops. The second is whether the plan is pushed before the planning ends, as a safety
   copy. In the twelfth answer the owner postponed both questions ("we'll talk about this once we
   finish the the points above"). The thirteenth answer postponed them again ("we can talk pushing
   after"). The author asked both again on 7 Dec 2026, with a suggestion for each (see "The
   eighteenth answer"). In the nineteenth answer the owner said that the push of the planning waits
   until point 3 of that answer is clear. The owner asked what the phases are before an answer to
   the first question. In the twentieth answer the owner agreed that an implementing session pushes
   after a phase. The twenty-first answer (7 Dec 2026) gave the rest. The planning is pushed to
   `dev` once. `main` is updated after that push. The implementation runs on a branch of its own
   (see "The twenty-first answer"). The twenty-second answer gave the go for `main` and confirmed
   the name of the branch.
3. *Thirteen small points.* The table below gives them with the suggestion of the author, as
   the owner read them after the twelfth answer. The owner answered them in the thirteenth
   answer on 4 Dec 2026 (see the part after the table). Eleven were decided there. The
   fourteenth answer decided row k and the file of row d (see "The fourteenth answer").
4. *How a call describes its streams.* This is the shape of `nmi.Processing` (see the draft in the
   next section), together with point 10 and point 12. The author sent the draft to the owner on 5
   Dec 2026, after the sixteenth answer, with a suggestion for each of the three. In the seventeenth
   answer the owner asked which form is the cleanest, the most consistent, easy to use and not
   confusing for a user. The author answered on the same day (see "The seventeenth answer"). In the
   eighteenth answer (7 Dec 2026) the owner decided the shape and point 12. The nineteenth answer (7
   Dec 2026) decided the form of point 10 and three of the four small suggestions of `signals.md`.
   The steps of phase W and of phase A were rewritten for these answers on 7 Dec 2026.
5. *Two points that the fourteenth answer left open.* The first is how the settings of
   `nmi.dimensionality` are organised (point 1). The second is how a window stores a spike at its
   start (point 15). The part "The fourteenth answer" compares the ways for each. The fifteenth
   answer says what is not resolved in each. The parts "The search range of `nmi.dimensionality`"
   and "A spike at the start of a window, after the fifteenth answer" give the new suggestions of
   the author. The sixteenth answer (5 Dec 2026) decided both points.

| | What exists today | What the author suggests | Where |
|---|---|---|---|
| a | Every estimate trains a network or searches for nearest neighbours. A user has no cheap answer to compare an estimate with | A new estimator, selected as `estimator=nmi.Estimator('gaussian')`. It computes the information between Gaussian variables that have the covariance of the rows, in milliseconds. It runs with every quantity, also with a conditional one and with transfer entropy | A-10, point 5 |
| b | `Results.best` ranks the configurations of a sweep by their MI on held-out rows | Keep the ranking. Add a column with the gap between the training value and the held-out value | A-07, point 4 |
| c | The modules `run.py` and `logger.py` have the names of the package attributes `run` and `logger` | Rename them `engine.py` and `messages.py`. The public functions stay in `quantities.py`. A user sees none of these file names | L-10, E-14, point 6 |
| d | `tests/test_docs_drift.py` compares every name in `ROADMAP.md` with the code, so it fails at every rename of this plan | Keep the file and take it out of the test. The other choice turns its open items into GitHub issues and deletes the file | P-07, point 8 |
| e | seaborn is a required package. The library uses four of its functions | Leave seaborn in for the first release, so X-11 is not executed. The other choice writes the four functions with matplotlib. Every figure then looks slightly different | X-11, point 7 |
| f | Two of the nine `generate_*` functions return `(x, y)`, six return `(x, y, mi)`, and `generate_shared_latent_gaussian` returns the data with an object that computes exact values. Four return torch tensors by default and four numpy arrays. The size is called `n_samples`, `n_windows` or `T` | Execute A-09. Every generator of a pair returns `(x, y, mi)` with the exact value in bits, as numpy arrays. `generate_shared_latent_gaussian` keeps its form. Every tutorial needs an edit | A-09, point 7 |
| g | `random_flip_h` flips the height axis of an image, top to bottom. `random_flip_v` flips the width axis, left to right. torchvision calls the first a vertical flip and the second a horizontal flip, so a reader of the two letters expects the opposite | Rename them `random_flip_vertical` (top to bottom) and `random_flip_horizontal` (left to right). Nothing is released, so no old name stays | W-10, point 7 |
| h | The permutation test runs 10 permutations by default and warns below 100, so a call that only switches the test on warns about its own default. Each permutation runs the whole call again. The smallest p-value of 10 permutations is 1/11, about 0.09 | Make the default 100. The test then costs 100 times the call. The log says so. The other choice keeps 10 and the warning | A-04, point 1 |
| i | The owner asked on 3 Dec 2026 for a warning when a call trains very many networks. The log gives the cost of a permutation test only | The log says for every call how many networks it trains. A new setting `warn_networks_above=500` turns the message into a warning. The rigorous correction trains 55 networks for one estimate. A conditional quantity needs two estimates and therefore 110 networks. Such a call stays quiet. The correction at each of 21 lags trains 1155 networks and warns | E-08 |
| j | `equalize_n` of the lag analysis cuts every lag to the same number of rows. It is off by default. No test and no tutorial sets it | Remove the setting from the first release. Each lag uses all the rows that it has, as today. The rigorous correction is the tool of the library for the dependence of an estimate on the number of rows. The other choice makes it one setting of every sweep that changes the number of rows, such as a list of window sizes | A-03, E-10, point 1 |
| k | `pairwise` estimates each pair of channels once and mirrors the matrix, because plain MI is the same in both directions | For a directed quantity, such as transfer entropy, `pairwise` estimates both orders of each pair. The call then makes twice as many estimates | A-03, point 1 |
| l | Six numbers tune what `nmi.dimensionality` chooses alone: four for its default grid (`grid_reach_factor`, `max_small_grid_dim`, `max_medium_grid_dim`, `n_log_grid_points`) and two for its reference fit (`max_reference_fill_fraction`, `reference_refit_factor`). No other function uses them | Keep them as plain arguments of the function, as `call_forms.py` writes them. The other choice is a group of their own, an object such as `nmi.Model(...)` | A-12, point 1 |
| m | The call warns today when fewer than half of the windows are kept. The number 0.5 is written in the code (`report_retention`, data/handler.py). The twelfth answer makes it a setting, `warn_retained_window_fraction_below=0.5` | Put the setting beside `warn_rows_below` in `nmi.Evaluation`. The two thresholds belong to the two warnings about how much data an estimate uses. The other choice is `nmi.Processing`, the group that says how the streams are cut into windows | W-07, point 2 |

The choices of the release (point 8, beside row d) wait until the implementation reaches the
steps P-03, P-05 and P-14. The table of what can be combined with what (point 3) is filled by
the implementing session as E-08 says. The owner reads it in the report of phase E.

**The thirteenth answer, 4 Dec 2026.** The owner answered the thirteen small points of the table
above. The answer starts with "If i didn't mention it, i agree". The five rows that it does not
name are therefore decided as the table suggests: b, c, f, g and m.

| | The answer of the owner | What follows |
|---|---|---|
| a | "agree, the nice thing is that we can then have this with copula or linear embeddings and we retrieve multiple other estimators as well" | The Gaussian estimator is decided (A-10). The remark of the owner is an item of `ROADMAP.md`. Preprocessing, embedding and objective are separate choices there. Several estimators of other toolboxes are combinations of the three. The copula transform is a value of `nmi.Preprocessing` today. It reaches an estimator that trains nothing (`established/thirteenth_answer_facts.py`, part 2). The Gaussian estimator therefore needs no rank option of its own (A-10, item 7). A Gaussian objective for trained encoders is no step of this plan (see "What `ROADMAP.md` contains") |
| d | "that roadmap was my initial trial at what we're doing today, see what's in there and if any of it is relevant, otherwise we can delete it." | The author read the file and compared it with this plan (see "What `ROADMAP.md` contains"). What becomes of the file is open |
| e | "it can go away and we use its matplotlib alternatives, we do that when we execute the plan" | X-11 is executed, so seaborn is no required package at the end |
| h | "maybe make the default 25 then it's more reasonable? it still says we're running a lot of runs, i think we had a warning somewhere that warns when we have a lot of runs, should consider those as runs as well, i think it's planned and not for now." | `n_permutations` is 25 by default (A-04). The warning about a call that trains many networks counts the runs of the permutation test (E-08, item 7). The threshold of the warning about few permutations is 100 today, so a call with the new default would still warn. Detail 1 below suggests a threshold |
| i | "agree, that's my point above. i think it should fire above 100" | The setting `warn_networks_above` has the default 100 (E-08, item 7) |
| j | "agree that when we do the plan it should be an option overall whenver we change the number of rows." | The owner took the other choice of the row. The cut to the same number of rows becomes an option of every sweep that changes the number of rows (E-10, A-03). Detail 2 below suggests its name |
| k | "i don't think it should run both by default, we need to be a little bit careful here, as transfer for example calculates it already in both directions, so we need a way that says if it's symmetric or not, if not it does all, and should use whatever is there already. unless the better way is to make nothing do two directions, so not sure what's the nice way that's consistent." | open. The part "Two directions and `pairwise`" below compares three answers |
| l | "i think grouping in a model is reasonable, with good names that follow our grammar of course" | The author reads the answer as the other choice of the row. The six numbers become a group of their own. A call writes the group as an object, as it writes `nmi.Model(...)`. The six names stay as the owner accepted them. Detail 4 below suggests the name of the group (A-12) |

**Five details that follow from the answer.** They are suggestions of the author, as the owner read
them before the fourteenth answer. That answer decided the details 1 to 3. It rejected the name of
detail 4. It doubted the value of detail 5 and asked for other ways. Both details are open (see "The
fourteenth answer" and "The fifteenth answer").

1. *The threshold of the warning about few permutations.* `warn_permutations_below=20`. With n
   permutations the smallest p-value that the test can report is 1/(n + 1). It is below 0.05
   from 20 permutations on. With the default of 25 it is 1/26. Today the threshold is 100.
2. *The name of the cut to the same number of rows.* `equalize_rows=True`, as an argument of
   every function beside `sweep_grid`. Every point of a sweep then keeps as many rows as the
   point with the fewest rows has. The rule of today stays, so a point keeps its first rows
   (analysis/lag.py). The switch starts with a verb of its own, as `freeze_encoder` does.
3. *The place and the count of `warn_networks_above`.* It is an argument of every function
   beside `n_workers`, as E-08 suggests. The count is the number of networks that the whole
   call trains, with the runs of a permutation test. A plain estimate with `permutation=True`
   trains 26 networks at the new default and stays quiet. The rigorous correction of one
   estimate trains 55 networks and stays quiet. A conditional quantity with the correction
   trains 110 networks and warns.
4. *The group of the six numbers.* `default_grid=nmi.DefaultGrid(...)`, as in
   `nmi.dimensionality(x, default_grid=nmi.DefaultGrid(grid_reach_factor=3.0))`. "The default
   grid" is the term of the docstring of the function and of `names.md` for the grid that the
   function chooses alone. Four of the six numbers shape that grid. The other two say when the
   reference is fitted again because the grid would end too close to it. No reader has seen
   the name.
5. *A spike at the start of a window.* This is a finding of `ROADMAP.md`. The time of a spike
   is stored relative to the start of its window, so a spike exactly at the start is stored as
   0.0. An empty slot contains `no_spike_value`. Its default is also 0.0, so the spike reads as
   an empty slot. For spike times on a clock of 1 ms and windows of 0.1 s, 25 of 4000 spikes
   read as an empty slot. For windows of 0.01 s the number is 281 of 4000
   (`established/thirteenth_answer_facts.py`, part 3). The author suggests a new step in phase
   W. The default of `padding_value` (today `no_spike_value`) becomes a value that no spike
   time of a window can have, such as -1. Every number of a call on spike times then changes.

**Two directions and `pairwise`.** Row k was open after the thirteenth answer. The owner does
not want a call that runs both directions by default and asked for an answer that is
consistent. In the fourteenth answer the owner chose answer A of the table below.

*What exists today.* `pairwise` works for plain MI only. It estimates each pair of channels
once and writes the value to both entries of the matrix, because plain MI does not depend on
the order of the two channels (analysis/pairwise.py). `transfer_entropy(x, y)` estimates the
transfer from x to y. With `bidirectional=True` the call also estimates the transfer from y to
x and reports the directionality index. After the renaming the switch is `both_directions`.
One call with the switch estimates four terms. A call without it estimates two. Two calls with
the signals swapped return the same two values as the one call with the switch
(`established/thirteenth_answer_facts.py`, part 1). The switch therefore saves no estimate. It
saves the second call and adds the index.

*What the plan adds.* `pairwise` becomes an argument of `transfer_entropy` and of
`conditional_transfer_entropy` (A-03). For these two functions the transfer from channel i to
channel j differs from the transfer from j to i, so one estimate cannot fill both entries.

*The three answers.* In each answer a quantity declares once whether its value depends on the
order of its two signals (E-02). A quantity whose value does not depend on the order is
estimated once for each pair. Its matrix is mirrored, as today. The answers differ for a
quantity whose value depends on the order. The numbers of estimates are for a recording of 10
channels, with 45 pairs.

| | Two signals | `pairwise=True` | Estimates |
|---|---|---|---|
| A. One switch | `transfer_entropy(x, y, history_window=5)` estimates x to y. `both_directions=True` adds y to x and the index | `transfer_entropy(spikes, history_window=5, pairwise=True)` estimates each pair once, from the channel with the smaller index to the other one. `both_directions=True` adds the other half of the matrix and the index of each pair | 45, or 90 with the switch |
| B. `pairwise` fills the matrix | as in A | `pairwise=True` estimates both orders of every pair. `both_directions` is an argument for two signals only | 90 |
| C. No switch | `both_directions` and the index go. A user who wants both directions calls the function twice with the signals swapped | `pairwise=True` estimates each pair once, as in A. The other half of the matrix needs a list of the 45 reversed pairs | 45 |

In every answer a list of pairs is estimated as it is written, so `pairwise=[(3, 0)]` is the
transfer from channel 3 to channel 0.

The author suggests A. It is the one answer where no call runs a second direction unless the
user asks for it and where the full matrix is still one word away. Its switch exists today and
means the same thing for two signals and for pairs. Its cost is a matrix that is half empty by
default for a quantity whose value depends on the order, so the line of the log about the call
names the switch. B is the suggestion of row k that the owner did not want. It also has two
defaults, one direction for two signals and both directions for pairs. C removes an option that
the owner decided to keep on 3 Dec 2026. The full matrix of a recording then needs a list of
pairs.

One note is for the table of E-08. With a lag other than 0, plain MI between two channels also
depends on their order. The entry (j, i) at the lag L is the entry (i, j) at the lag -L. A call
with `pairwise` and a lag can therefore mirror the matrix only at the lag 0.

**What `ROADMAP.md` contains.** In the thirteenth answer the owner called the file a first
attempt at the work of this plan and asked what in it is still relevant. The author read its
398 lines and compared each item with the plan. The file has four sections.

| Section | What it contains | In this plan |
|---|---|---|
| Design work, four items | One declaration for each setting. One step that resolves the settings of a call, with a small entry point. A split of the largest modules. An engine that works on the config objects from end to end | The plan does the first three in its own way, with the registries (R-01 to R-06), the quantity that is declared once (E-02), the call record (E-12), the typed task record (E-13) and the moves of the phases L and T. The file itself says that its solutions are suggestions. It leaves the fourth item for later. The plan does not contain it |
| Estimation, eight items | Five ideas: settings for each term of a quantity, the rate from the slope of block MI, a preprocessing that uses both signals (PLS, CCA), a direct estimate of a conditional term, and a joint term that starts from the trained conditioning term. Three records of something that was tried and not planned, each with its measurements: one training for the terms of a difference, tied values in KSG, and spectral normalisation off by default | none of the eight |
| Estimators and quantities from other toolboxes, four items | Preprocessing, embedding and objective as separate choices, with a Gaussian objective. Pointwise and chunk-wise values. Composite quantities such as the O-information. Discrete estimators for spike words | A-10 is the closed form of the first item. The plan contains nothing else of the four |
| Smaller items, eight | see the list below | see the list below |

The eight smaller items compare with the plan as follows.

1. A spike exactly at the start of a window reads as an empty slot. The plan does not contain
   the item. It is still true (detail 5 above).
2. `min_reliable_samples` moves only the threshold of the rigorous correction. The file
   suggests one setting for three thresholds. The plan keeps the thresholds apart. It gives
   this one the name `warn_chunk_rows_below` and moves it to `nmi.Rigorous`.
3. An MLP encoder with `n_layers=0` is one linear layer. It builds no dropout, no norm layer
   and no spectral normalisation when a call sets the three. The method `reads` of the encoder
   still answers that it reads the three settings, so the call does not list them among the
   settings without an effect (`established/thirteenth_answer_facts.py`, part 4). The plan does
   not contain the item. The third principle of the plan covers it, because a setting that a
   call accepts is read by that call.
4. The file wants two pointers in the messages of a difference. The warning about its
   amplification would name whitening and block MI. Its row would show the curve diagnosis of
   each term. Today the warning names neither of the two. The row shows the diagnosis of the
   joint term only (analysis/sweep.py). The plan does not contain the item.
5. A section of `USING.md` or a tutorial would read the diagnostics of one run in order. The
   plan does not contain it. P-13 rewrites `USING.md`.
6. A CI job would run the README, `ANATOMY.md` and the tutorials. The plan runs the tutorials
   and the notebook of the README figures once before the release (P-13) and adds no job.
7. The releases are archived on Zenodo. This is P-11.
8. The internal docstrings get a language pass. The plan does not contain it.

The author suggests three things.

1. The items 1 and 3 of the list are faults, so they become part of the plan. The spike at the
   start of a window becomes a step of phase W. The settings that a linear encoder does not
   read become an item of T-08.
2. The section "Design work" is deleted, because the plan replaces it.
3. The rest stays in the file as the list of ideas for the time after the release. P-07 takes
   the file out of the test.

The other choice deletes the file. The five ideas, the three records with their measurements
and the comparison with other toolboxes are then lost unless they become GitHub issues first.
A record says why a change that looks like an improvement was not made, so it saves a later
session from trying the change again.

The fourteenth answer decided what becomes of the file, so two of the three suggestions changed. The
file is the ideas file now. The three records are in the changelog (see "The ideas file and the
changelog"). The settings of a linear encoder were fixed at once as step B-22 of Part 1 and are no
item of T-08.

**The fourteenth answer, 4 Dec 2026.** The owner answered the five details above, one more small
point of the author's message, row k and the question of what becomes of `ROADMAP.md`. The answer
starts with "For the 6 small points, if i didn't mention i agree". It names the points 4, 5 and 6,
so the details 1 to 3 are decided as the author suggested them.

| | The answer of the owner | What follows |
|---|---|---|
| 1 | no remark | `warn_permutations_below` is 20 by default (A-04) |
| 2 | no remark | The cut to the same number of rows is the argument `equalize_rows` of every function, beside `sweep_grid` (A-03, E-10) |
| 3 | no remark | `warn_networks_above` is an argument of every function, beside `n_workers`. Its count contains the runs of a permutation test (E-08, item 7) |
| 4 | "I don't like default grid, i though it'd would be a dimensionality object like when we have nmi.Estimator for example. i feel that now this is not thought properly, let's see what's the best organization here" | The name `nmi.DefaultGrid` is rejected. How the settings of `nmi.dimensionality` are organised is open. The part "The settings of `nmi.dimensionality`" below compares four ways (A-12) |
| 5 | "at some point we tried the -1, but i think it can introduce biases and issues in the estimation itself. so not sure what's the best way here, other thoughts? this is a special case and can have a special solution that pushes things or something, but open to proper ones." | open. The part "A spike at the start of a window" below compares six ways to store a window on two benchmarks. Three of them remain. The author suggests one of the three |
| 6, the settings that an MLP without a hidden layer does not read | "This should be fixed now i think, it's a correctness issue, right?" | fixed on 4 Dec 2026 as step B-22 of Part 1. The part "Three fixes of Part 1" below describes it |
| k | "On pairwise, A is good" | Answer A of the part "Two directions and `pairwise`" is decided (A-03 and item 5 of E-08) |
| d | "I think maybe have a running list of ideas in dev is not a bad idea, i won't call it roadmap though. this can have the new ideas that are not part of what we do now. what we do can be an idea that's basically refractor the full library, and it'll be checked once phase 2 is implemented. The things that were tried and rejected gets its place in changelog. changelog btw should have a history of all the changes in the library. we keep a running history at dev branch" | A list of ideas stays on `dev` under another name. The changelog contains the history of every change. The part "The ideas file and the changelog" below says what was done (P-01, P-07) |

Two points of the form are open after this answer. The first is how the settings of
`nmi.dimensionality` are organised. The second is how a window stores a spike at its start.

**The settings of `nmi.dimensionality`.** Detail 4 was open after the fourteenth answer. The owner
rejected the name `nmi.DefaultGrid`. The owner had expected an object of `dimensionality`, as
`nmi.Estimator` is the object of the estimator. The owner asked for the organisation of the settings
to be thought through again. In the fifteenth answer (5 Dec 2026) the owner said that the four ways
below miss the main issue. The part "The search range of `nmi.dimensionality`" replaces the
suggestion of this part. The owner agreed to that part in the sixteenth answer.

*What exists today.* `mode='dimensionality'` takes its settings in one class, `Dimensionality`, with
18 fields. The tests write `Dimensionality(...)` 12 times and set seven of the fields by name:
`embedding_dims`, `n_restarts`, `reference_dim`, `n_splits`, `split_method`, `lag` and
`confirm_steps`. No call of the tests or of the notebooks sets one of the six tuning numbers or one
of the two warning thresholds (`established/fourteenth_answer_facts.py`, part 2). The form that the
owner decided on 3 Dec 2026 deletes the class and makes its settings arguments of the function
`nmi.dimensionality`. The field `ceiling_mi_fraction` goes, so the function has 17 settings.

*What the 17 settings say.* The table groups them by their job in the procedure. The names are the
ones after the renaming.

| What the settings say | The settings | Number |
|---|---|---|
| How x is divided into two views when the call has no y | `channel_split_method`, `n_channel_splits`, `temporal_lag`, `first_side_channels` | 4 |
| Which sizes are fitted | `embedding_dims`, `reference_dim` | 2 |
| How many networks are fitted at a size, and how the curve is read | `n_restarts`, `plateau_fraction`, `confirm_steps` | 3 |
| How the function chooses the sizes that the user leaves unset | the six tuning numbers: `grid_reach_factor`, `max_small_grid_dim`, `max_medium_grid_dim`, `n_log_grid_points`, `max_reference_fill_fraction`, `reference_refit_factor` | 6 |
| When the function warns about its fits | `warn_restart_spread_above`, `warn_reference_held_out_shortfall_above` | 2 |

A call that sets both `embedding_dims` and `reference_dim` reads none of the six tuning numbers
(`names.md`, "Which numbers act when").

*The four ways to organise them.* The table shows each way with two calls. The first call sets a
grid and the number of restarts. The second call sets one tuning number.

| | The two calls | Arguments of its own that the function has | What it costs |
|---|---|---|---|
| A. Every setting is an argument | `nmi.dimensionality(x, embedding_dims=[1, 2, 4, 8], n_restarts=8)` and `nmi.dimensionality(x, grid_reach_factor=3.0)` | 17 | The six tuning numbers stand beside the settings that a user sets. In the thirteenth answer the owner preferred a group for them |
| B. One object contains every setting | `nmi.dimensionality(x, dimensionality=nmi.Dimensionality(embedding_dims=[1, 2, 4, 8], n_restarts=8))` and `nmi.dimensionality(x, dimensionality=nmi.Dimensionality(grid_reach_factor=3.0))` | 1 | A call that sets anything writes the word three times. The class `Dimensionality` then stays, but the owner decided on 3 Dec 2026 that it goes. `nmi.coding_precision` has 5 settings of its own and needs the same answer |
| C. The six tuning numbers are one object. Every other setting is an argument | `nmi.dimensionality(x, embedding_dims=[1, 2, 4, 8], n_restarts=8)` and `nmi.dimensionality(x, dimensionality_tuning=nmi.DimensionalityTuning(grid_reach_factor=3.0))` | 11 and the object | The package has one more public class, for six numbers that one function reads. The object is a group of one function, but the rule for how a setting is passed knows only groups that every function shares |
| D. A tuning number is an option of the argument that it tunes | `nmi.dimensionality(x, embedding_dims=[1, 2, 4, 8], n_restarts=8)` and `nmi.dimensionality(x, embedding_dims=nmi.AutoGrid(grid_reach_factor=3.0))` | 11 | The procedure changes, but the owner confirmed on 4 Dec 2026 that it stays. Today `grid_reach_factor` is read in two places, in the default grid and in the test that fits the reference again, so it belongs to no single argument. `embedding_dims` would be a list or an object, but the rule for how a setting is passed has no argument of that kind |

In C the object has one meaning. It contains the numbers behind the two choices that the function
makes when the user leaves `embedding_dims` or `reference_dim` unset. Every other setting is a
choice of the user and is an argument, as the settings of every other function are.

The name of the object in C is a suggestion of the author. `nmi.DimensionalityTuning` starts with
the name of the function, as the owner expected of the object. Its second word is the word of this
plan for the six numbers. Its argument is `dimensionality_tuning`, by the rule that an argument has
the name of its class in lower case. A shorter name is `auto_dims=nmi.AutoDims(...)`, for the sizes
that the function chooses. No reader has seen either name.

A fifth way takes the six numbers out of the public API and keeps them as constants of the module.
The function then has 11 arguments and no object. The author did not suggest it in the fourteenth
round, because a user could then change how the function chooses its sizes only by choosing every
size by hand. After the fifteenth answer it is the suggestion of the author.

In the fourteenth round the author suggested C. The seven settings that the tests set today stay
arguments in it, as in A. Its object is the group that the owner preferred in the thirteenth answer.
The name of the object starts with the name of the function. B is the answer if the owner meant one
object for every setting of the function. It is the form that the library has today, without `mode`.

**A spike at the start of a window.** Detail 5 was open after the fourteenth answer. The owner
remembered that a value of -1 for an empty slot was tried before and thinks that it can bias an
estimate. The owner asked for other ways and is open to a special one that pushes such a spike and
to a general one. The author measured six ways to store a window on two benchmarks with a known
answer (`established/spike_at_window_start.py`). With the input scaling of today, -1 repairs the
fault. Over 20 seeds it shows no loss where the fault is almost absent. Without the input scaling,
-1 removes the timing information, so the memory of the owner fits a call without the input scaling.
Three ways remain at the end of this part. The owner has not chosen. In the fifteenth answer (5 Dec
2026) the owner asked for a message and for an option that the message names. The part "A spike at
the start of a window, after the fifteenth answer" replaces the suggestion of this part. The
sixteenth answer decided the point.

*What exists today.* A window of spike times has one row of slots for each neuron. A slot contains
the time of a spike since the start of its window. An empty slot is a slot without a spike. It
contains the padding value (`no_spike_value` today, `padding_value` after the renaming). The default
of the padding value is 0.0. A spike exactly at the start of a window is therefore stored as 0.0 and
reads as an empty slot. Three parts of the library find the empty slots by their value: the input
scaling of spike times, the mask of the DeepSets encoder and the corruption of `coding_precision`
(`mode='precision'` today). The MLP encoder reads the slots as numbers, so a spike at the start and
an empty slot are the same input for it.

*The earlier default.* The padding value was -1.0 once. The changelog records the move to 0.0 in the
entry "Changed: spike windows pad empty slots with `0.0`". The entry is older than the first commit
of this repository (5 Nov 2026). It gives no reason for the move. Its last sentence says that the
right padding value is an open question. The entry above it in the file adds `Model(bias=...)`. An
encoder without bias terms (`Model(bias=False)`) embeds an all-zero input to exactly zero. A window
without a spike is such an input when the padding value is 0.0. The input scaling of spike times is
younger than this entry. It entered the library on 11 Nov 2026 (commit `cc020d4`). It divides the
spike times of a stream by their root mean square and leaves the padding value where it is.

*The six ways.* The names of the table are used below.

| The way | A slot with a spike contains | An empty slot contains |
|---|---|---|
| today | the time since the start of the window | 0.0 |
| the push | the time since the start. A spike at the start is stored one millionth of the window after it | 0.0 |
| the time to the end | the time from the spike to the end of the window. A window contains the spikes from its start up to its end without the end, so no stored time is 0 | 0.0 |
| -1 | the time since the start | -1.0. This is `no_spike_value=-1.0` of today |
| minus the window size | the time since the start | the window size with a minus sign |
| one window earlier | the time since one window before the start. Every stored time is then at least one window size | 0.0 |

*The two benchmarks.* The clock benchmark has one neuron on each side and spike times on a clock. A
window has no spike, one spike or two spikes. The two sides draw this number independently. The
first spikes of the two sides are coupled, so the information between the two sides is in the times.
The information between the two sides can be computed exactly, because a side has a finite number of
states. In a window of 10 ticks the first spike is at one of 7 ticks. One first spike in seven is
then at the start of its window. The windows of today store 859 of the 8039 spikes of X as 0.0. The
exact information is 0.477 bits. The windows of today still contain 0.375 bits for an encoder that
reads the slots in their order (the MLP) and 0.314 bits for an encoder that reads them as a set
(DeepSets). In a window of 100 ticks one first spike in 97 is at the start. The exact information is
0.582 bits. The windows of today contain 0.561 bits of it for the MLP.

The second benchmark is the generator of the library, `generate_spike_pair`. Its spike times are not
on a clock. One of the 80,212 spikes of X is at the start of a window (`coding='timing'`), so this
benchmark shows what a way does to an estimate when the fault is almost absent. With
`coding='timing'` the information is in the times of the spikes. With `coding='count'` it is in
their number. The exact information is 1.152 bits for both. The window is 0.01 s.

Every estimate below is in bits. It is the mean over five seeds of the network on one draw of the
data. The standard deviation over the seeds is in brackets. The encoder is the MLP unless the table
names DeepSets.

*With the input scaling, the default.* The table has one column for each benchmark. Its second row
is what the windows of today still contain, from the exact calculation.

| | Clock, window of 10 ticks, MLP | Clock, window of 10 ticks, DeepSets | Clock, window of 100 ticks, MLP | Generator, `coding='timing'` | Generator, `coding='count'` |
|---|---|---|---|---|---|
| The exact information | 0.477 | 0.477 | 0.582 | 1.152 | 1.152 |
| What the windows of today contain | 0.375 | 0.314 | 0.561 | | |
| today | 0.369 (0.005) | 0.299 (0.007) | 0.496 (0.012) | 1.001 (0.021) | 1.138 (0.010) |
| the push | 0.371 (0.005) | 0.471 (0.013) | not measured | not measured | not measured |
| the time to the end | 0.441 (0.045) | 0.466 (0.014) | 0.516 (0.013) | 1.037 (0.050) | 1.151 (0.012) |
| -1 | 0.469 (0.011) | 0.471 (0.010) | 0.533 (0.012) | 0.981 (0.021) | 1.148 (0.013) |
| minus the window size | 0.440 (0.005) with the times in ticks and 0.374 (0.004) with the times in seconds | not measured | not measured | 1.024 (0.030) | not measured |
| one window earlier | 0.386 (0.005) | 0.469 (0.004) | 0.431 (0.011) | 0.519 (0.014) | 1.144 (0.009) |

*Without the input scaling, `Model(input_scaling='none')`.* The times are in seconds. The clock
benchmark has a tick of 1/1024 s here.

| | Clock, window of 10 ticks, MLP | Generator, `coding='timing'` | Generator, `coding='count'` |
|---|---|---|---|
| The exact information | 0.477 | 1.152 | 1.152 |
| today | 0.091 (0.004) | 0.510 (0.009) | 0.632 (0.021) |
| the time to the end | 0.014 (0.001) | 0.505 (0.006) | 0.535 (0.009) |
| -1 | 0.000 (0.000) | 0.000 (0.000) | 1.144 (0.012) |
| minus the window size | 0.001 (0.001) | 0.517 (0.008) | 1.043 (0.008) |
| one window earlier | 0.001 (0.001) | 0.515 (0.016) | 1.048 (0.010) |

*What the numbers show.* Each statement is about these benchmarks.

1. **With the windows of today the estimates are close to what the windows contain.** In the window
   of 10 ticks the MLP estimates 0.369 bits and DeepSets 0.299 bits. The windows contain 0.375 and
   0.314 bits of the 0.477.
2. **The push repairs DeepSets but not the MLP.** DeepSets finds the empty slots by their value, so
   a spike that is stored a millionth of a window after the start is a spike for it (0.471 bits).
   The MLP reads the slots as numbers. Its estimate stays at the value of today (0.371 against 0.369
   bits).
3. **With the input scaling, -1 repairs both encoders.** The estimates are 0.469 and 0.471 bits of
   0.477 in the window of 10 ticks and 0.533 bits of 0.582 in the window of 100 ticks. In each of
   these three columns no other way is closer to the exact value.
4. **The time to the end repairs DeepSets. It repairs the MLP in three seeds of five.** The five
   estimates of the MLP in the window of 10 ticks are 0.397, 0.477, 0.390, 0.462 and 0.481 bits. In
   the window of 100 ticks the estimate is 0.516 bits, between today (0.496) and -1 (0.533).
5. **The result of minus the window size depends on the unit of the times.** The input scaling
   divides the times and leaves the padding value where it is. The same windows give 0.440 bits when
   the times are in ticks and 0.374 bits when they are in seconds.
6. **One window earlier lowers the estimates of the MLP.** It repairs DeepSets (0.469 bits). For the
   MLP it gives 0.431 bits in the window of 100 ticks, against 0.496 for today, and 0.519 bits on
   the timing coding of the generator, against 1.001. Every stored time is then between one and two
   window sizes. For times that are uniform over the window, the scaled times cover a range of 0.65,
   against 1.73 for the time since the start. The author thinks that this smaller range is why the
   estimates are lower.
7. **Without the input scaling every way estimates less than half of the information that is in the
   times.** With the windows of today the MLP estimates 0.091 of 0.477 bits on the clock benchmark
   and 0.510 of 1.152 bits on the timing coding of the generator. With -1 both estimates are 0.000
   bits. The padding value is then a hundred times the window size. On the count coding, -1 raises
   the estimate from 0.632 to 1.144 bits. The default of -1.0 ended before the first commit of this
   repository. The library has scaled spike times by default only since 11 Nov 2026. The author
   therefore reads the rows of -1 as what the owner remembers of the earlier trial.
8. **With the input scaling, 20 seeds show no loss from -1 on the generator.** Part 7 of the script
   repeats three rows of the generator with 20 seeds and compares each way with the windows of today
   seed by seed. On the timing coding, -1 changes the estimate by -0.009 bits with a standard error
   of 0.010. On the count coding it raises the estimate by 0.008 bits (standard error 0.002), from
   1.142 to 1.150 of 1.152. The time to the end raises the estimate by 0.044 bits (0.013) on the
   timing coding and by 0.010 bits (0.003) on the count coding.
9. **With -1 a window without a spike is no zero input for an encoder without bias terms.**
   `Model(bias=False)` embeds an all-zero input to exactly zero. A window without a spike is such an
   input when the padding value is 0.0. With -1.0 its embedding is not zero (part 8 of the script).

*The three ways that remain.* Three of the six ways fail on the MLP: the push does not repair it,
minus the window size repairs it in one unit of the times and not in another, and one window earlier
lowers its estimates. The table compares -1 and the time to the end with a third choice that is new
here. It keeps the windows of today and adds a message.

| | What changes in the library | What it costs |
|---|---|---|
| -1 | The default of `padding_value` becomes -1.0. A call of today can set this value. The three parts that find the empty slots read the setting. A stored time keeps its meaning | A call that reads spike times without the input scaling loses the timing information when the times are small against 1 (0.000 bits above, for a window of 0.01 s). A window without a spike is no all-zero input for `Model(bias=False)`. Every estimate from spike times changes |
| the time to the end | A slot contains another number, so the pages and the docstrings that describe a stored time change. The corruption of `coding_precision` rounds the stored times, so its bins are then counted from the end of the window. The padding value stays 0.0 | The MLP was repaired in three seeds of five in the window of 10 ticks. Every estimate from spike times changes |
| today, with a message | A message counts the spikes that are stored as the padding value and names `padding_value` | The default call still loses these spikes (0.369 of 0.477 bits above). The extent of a spike stream starts at its earliest spike (data/temporal.py, `get_temporal_extent`). A call whose window grid starts there has at least one such spike, as the data of the generator has, so the message needs a threshold |

*The suggestion of the fourteenth round.* The author suggested -1 together with two messages. The
first is a warning for a call that reads spike times without the input scaling, because the padding
value is then on another scale than the times. A call of this kind shows the loss of item 7. The
second message counts the spike times that are equal to the padding value. It can fire only for a
call that sets another padding value. Three reasons are behind the suggestion. With the input
scaling, -1 gave the estimates closest to the exact value where spikes are at window starts. The 20
seeds show no loss on the generator. The change is one default. The time to the end is the way to
choose if an empty slot has to stay 0.0, as `Model(bias=False)` needs it. It gave higher estimates
than -1 on the generator and lower ones on the clock benchmark. The owner chose none of the three.
The sixteenth answer keeps the windows of today and adds a warning and a pad (W-11).

**The ideas file and the changelog.** The owner decided three things about the two files. A running
list of ideas stays on `dev`, under another name than roadmap. It contains the new ideas that are no
part of the current work. The current work is one entry of the list. It is checked once Part 2 is
implemented. The changelog contains the history of every change of the library, as a running record
on `dev`. A change that was tried and rejected has its place there.

The author did five things on 4 and 5 Dec 2026.

1. `ROADMAP.md` became `IDEAS.md`. The author suggested the name. The owner agreed to it in the
   sixteenth answer (5 Dec 2026).
2. The file was rebuilt. It starts with a list of its entries, with a box to check for each. The
   first entry is "Refactor the whole library (the current work)". Fourteen ideas follow. Five are
   the ideas of the section "Estimation". Four come from the comparison with other toolboxes. One is
   the fourth item of the former section "Design work", an engine that reads the groups of settings
   directly. Four are smaller items: "Pointers in messages", "Reading a run", the CI job for the
   README, `ANATOMY.md` and the tutorials, and the language pass of the internal docstrings. The
   owner named the last three for this file.
3. What left the file went to the place that now contains it. The three records of a trial moved to
   the development record of `CHANGELOG.md`, each under a heading that starts with "Tried and
   rejected". The first three items of "Design work" are this plan. The settings that a linear
   encoder does not read are fixed (B-22). The threshold `min_reliable_samples` is
   `warn_chunk_rows_below` of `nmi.Rigorous` in this plan. The archive on Zenodo is step P-11. The
   spike at the start of a window is step W-11 of this plan.
4. The development record of `CHANGELOG.md` gained 15 entries for the 35 steps of Part 1 that had
   none. The steps B-22, B-23, B-24 and B-25 wrote their entries with their commits. The record
   describes all 39 steps of `plan/part1/fixes.md`.
5. `CLAUDE.md` states the two rules for every session, in its part "The changelog and the ideas
   file".

Three steps of the plan follow the decision. P-01 keeps the history in the changelog and writes the
notes of the first release in its section `[1.0.0]`. Rule 8 of "How to use this plan" tells every
step to add its entry to the development record. P-07 removes the branch of the docs test that
looked for `ROADMAP.md`, writes the names in the ideas file as they are at the end, and checks the
first entry of the list. P-04 leaves the ideas file out of the source distribution.

**Three fixes of Part 1.** The sixth point was the settings that an MLP
without a hidden layer does not read. The owner asked whether it is a correctness issue that should
be fixed now. It is a fault of the settings check. `Model(n_layers=0)` builds an MLP of one linear
layer. A call accepted five settings that this layer does not read and said nothing. The author
fixed it on 4 Dec 2026 as step B-22 of Part 1 (commit `a0ba6f7`). The settings warning now lists
each of the five settings when no other network of the call reads it. No number changes.

A second fault was found beside it and fixed as step B-23 (commit `db5f299`). `Model(n_layers=2,
n_layers_y=0)` built two hidden layers on both sides and said nothing, because the builder read the
depth of Y as `n_layers_y or n_layers`. The call now builds a linear encoder for Y. Numbers change
only for a call with `n_layers_y=0`. The author asked the owner in the fourteenth round whether B-23
stays. The owner confirmed in the sixteenth answer (5 Dec 2026) that it stays.

A third fault of the same kind is fixed as step B-24 (5 Dec 2026, commit `03bcacd`).
`Model(hidden_dim=[])` stopped with an `IndexError`. An empty list in `hidden_dim_y` or
`hidden_dim_head` was read as unset (`established/fourteenth_answer_facts.py`, part 1). The owner
decided on 5 Dec 2026 that an empty list of widths means no hidden layer and that the call says so.
`Model(hidden_dim=[])` now builds the linear MLP that `n_layers=0` builds. An info message says how
the call read the list. The CNN, the CNN2D and the TCN refuse an empty list. `hidden_dim_y=[]` gives
Y a linear encoder. The head of the hybrid critic needs a hidden layer, so `hidden_dim_head=[]` is
refused. The author made the fix in Part 1, in a commit of its own. The owner confirmed in the
sixteenth answer (5 Dec 2026) that it stays there. Item 6 of R-01 keeps the reading through the move
of the encoders.

**The fifteenth answer, 5 Dec 2026.** The owner answered three points of the fourteenth round: an
empty list of widths, the settings of `nmi.dimensionality` and a spike at the start of a window. The
first is decided. The other two stayed open after this answer, each with a new suggestion in a part
below. The sixteenth answer decided both.

| | The answer of the owner | What follows |
|---|---|---|
| An empty list of widths | "For the empty hidden dims, agree that emty hidden list means no hidden layer with a message" | decided. `Model(hidden_dim=[])` builds no hidden layer and says so. The author fixed it on 5 Dec 2026 as step B-24 of Part 1 (see "Three fixes of Part 1" above) |
| The settings of `nmi.dimensionality` | "I think my main ussue that's not resolved yet is that whatever names you have now like grid_reach_factor and those kind of things don't mean anything for someone who's trying to do that. most of these are our way of trying to have a decent search range and all of that, however, a user is likely won't be using that, and whatever they're using should be clear and clean, which is not now. And, pereferably, it should be a consistent way like what we do in the library overall in cases like that, we shouldn't be re-inventing or inventing new things, and at the same time, we shouldn't be having a parameter that's important and not clear what does it mean or how it work." | open after this answer. The four ways of the fourteenth round differ in where the six tuning numbers are written, so none of them answers this. The part "The search range of `nmi.dimensionality`" below suggests that the six are no settings. The sixteenth answer decided the point |
| A spike at the start of a window | "i think you went into the weeds a lot with trying to figure out deep sets and all of that, also you're reading to much to numbers that they're very close to one another. i think the main idea here is that what happens if we have this case that seems to be a case that happens a lot? one thought was to allocate things differently or always have a pad or add a pad when needed, the other thought that occured to me that we have shift during training is on by defuault, hence an empty window now won't be an empty window later if i understand correctly. hence, what we can do if this is the case is taht we have a message (approiately following rules and everything) that says if that option is off that you might have the problem of spike at the begining and suggets a solution that we agree on here and it's available as an option. am i in the right bulpark?" | open after this answer. The form is a message together with an option that the message names. The stored windows of the default call stay as they are. The part "A spike at the start of a window, after the fifteenth answer" below checks the shift and compares two options. The sixteenth answer decided the point |

The author's message of the fourteenth round asked two more questions. The first is whether
`IDEAS.md` is a good name. The second is whether the fix B-23 stays. The fifteenth answer does not
mention them. The sixteenth answer decided both.

**The search range of `nmi.dimensionality`.** This part replaces the suggestion of the part "The
settings of `nmi.dimensionality`" above. The owner agreed to it in the sixteenth answer (5 Dec
2026).

*What the owner asked for.* The six tuning numbers are how the function finds a range of sizes to
search. A user is unlikely to set them. A name such as `grid_reach_factor` means nothing to a user.
What a user sets must be clear. It should work as the library works elsewhere in such a case,
without a new invention. No setting that matters may be unclear in what it means or in how it works.

*What the function does today.* `nmi.dimensionality` fits networks at a list of embedding sizes. It
reports the smallest size at which the estimate reaches `plateau_fraction` (0.95) of its plateau. A
user who knows the sizes gives the list in `embedding_dims`. For a user who gives none, the function
chooses the list. It first fits networks at one large size (the reference fit, 64 unless the user
sets `reference_dim`). The participation ratio of the reference fit is a first guess of the
dimension. The list ends at twice this guess. A list that ends at 10 or below contains every size
from 1 to 10. A list that ends at 20 or below contains every size from 1 to 20. A list that ends
above 20 contains about 10 sizes on a log scale. A list whose curve reaches the fraction only at the
reference is extended once, up to the size of the reference. The reference is fitted again at four
times the guess when the list would end at three quarters of the size of the reference or above. The
six tuning numbers are the constants of these sentences: 2, 10, 20, 10, three quarters and 4.

*How the library takes a search range elsewhere.* Every other search range of the library is one
plain list. The user gives it or leaves its default.

| Where | The setting after the renaming | Its default |
|---|---|---|
| The numbers of chunks of the correction | `nmi.Rigorous(n_chunks=range(1, 11))` | `range(1, 11)` |
| The levels of the corruption of `nmi.coding_precision` | `corruption_levels=[...]` | none. The user gives the list |
| The lags of a quantity | `lag=[...]` | none. The user gives the list |
| A grid over any setting | `sweep_grid={'embedding_dim': [8, 16, 32]}` | none |
| The sizes of `nmi.dimensionality` | `embedding_dims=[...]` | the function chooses the list |

No other function has a setting that shapes its default list. Where the library chooses a value
alone, the value is written `'auto'` (rule 3 of "Four rules for a value" in `names.md`).

*The suggestion.* The two plain settings that exist are the search range of `nmi.dimensionality`.
`embedding_dims` is the list of sizes. `reference_dim` is the size of the reference fit. The default
of both is written `'auto'`. The six tuning numbers leave the arguments of the function and become
constants of its module (`analysis/dimensionality.py`). The reference page describes the rule of the
paragraph above with the numbers written out. The call already reports the list that it chose, in a
message of the info level, when the list goes beyond the sizes 1 to 10.

```python
nmi.dimensionality(x)                                             # the function chooses the sizes
nmi.dimensionality(x, embedding_dims=range(1, 31))                # the user gives the sizes
nmi.dimensionality(x, embedding_dims=[1, 2, 4, 8, 16, 32], reference_dim=128)
```

The function then has 11 settings. Four say how X is divided into two views (`channel_split_method`,
`n_channel_splits`, `temporal_lag`, `first_side_channels`). Two are the search range
(`embedding_dims`, `reference_dim`). Three say how the sizes are fitted and read (`n_restarts`,
`plateau_fraction`, `confirm_steps`). Two are thresholds of a warning, written as every such
threshold of the library (`warn_restart_spread_above`, `warn_reference_held_out_shortfall_above`).

*What a user loses.* A user can no longer change the rule itself, for example to a list that ends at
three times the guess. Such a user gives the list. A call that sets `embedding_dims` and
`reference_dim` reads none of the six numbers today. No test and no notebook sets one of them
through `Dimensionality(...)` (`established/fourteenth_answer_facts.py`, part 2). A list that the
user gives is fitted completely. Only a list that the function chose stops early, once
`confirm_steps` sizes in a row have reached the fraction. This is the behaviour of today.

*What changes in the code.* The library made every number by which it judges a result or its data a
setting. The section `[1.0.0]` of `CHANGELOG.md` records this under "Added", in the item that starts
with "Every number by which the library judges a result or its data is now a setting". That item
gave `Dimensionality(...)` the six numbers too. The six judge no result. They build a default that
one list replaces, so the suggestion takes them out again and leaves every other number of that item
a setting. Two tests of the class `TestEveryThresholdIsASetting` in `tests/test_dimensionality.py`
pass other values for the six to the functions of the module. A third tests the check that refuses
`refit_reach * reference_fill <= grid_reach`. The check has nothing to check when the three numbers
are constants, so it goes together with its test.

*The other way.* The six numbers stay settings of the user, in an object of their own. This was the
suggestion of the fourteenth round (way C above). The fifteenth answer speaks against it, because
the names stay unclear to a user who has not read the procedure.

**A spike at the start of a window, after the fifteenth answer.** This part replaces the suggestion
of the part "A spike at the start of a window" above. The owner decided the point in the sixteenth
answer (5 Dec 2026).

*What the owner asked for.* The owner asked three things. The first is whether the default shift of
the windows already removes the fault. The second is a message that follows the rules of the
library. The third is a solution that the message names and that a user can switch on. The owner
also named a pad as one way to store the windows differently.

*What the shift does.* `Training(shift_windows=True)` is the default. Each epoch of training then
moves every window by one offset inside one step. The network is trained on the moved windows. The
estimate is measured on the windows without a shift (`training/trainer.py`, `_eval_x_source`). Part
9 of `established/spike_at_window_start.py` counted both on the clock benchmark with a window of 10
ticks. The moved windows of three epochs store none of their spikes of X as 0.0. The windows without
a shift store 859 of their 8037 spikes of X as 0.0. The shift therefore removes the fault from the
training and leaves it in the estimate, so the message does not depend on `shift_windows`.

*When a spike is at the start of a window.* The extent of a spike stream starts at its earliest
spike (`data/temporal.py`, `get_temporal_extent`), so a call whose window grid starts there has at
least one spike at a start. The case with many such spikes is a recording whose spike times are on a
clock, together with a window that is a whole number of ticks. When the spike times do not depend on
where a window starts, about one spike in N is then at a start for a window of N ticks. In the
stationary clock benchmark of part 11, with a window of 10 ticks, 378 of the 3992 spikes of X are at
a start.

*The message.* The library counts, for each spike stream, the spikes whose stored time is equal to
the padding value. It warns when their share is above a threshold. The message is a warning, because
the estimate then reads these spikes as no spike. The warning gives the number of these spikes,
their share and the stream. Its last sentence names the option that the owner chooses. The threshold
is needed because a call of spike streams alone always has such a spike. The author suggests the
name `warn_window_start_spike_fraction_above` and the default 0.01, as a setting of a spike stream.
With this default the warning fires for the clock benchmark with a window of 10 ticks and stays
silent for the window of 100 ticks. In the window of 10 ticks 10.7% of the spikes of X are at a
start. The windows of today then contain 0.375 of the 0.477 bits. In the window of 100 ticks the
share is 0.75%. The windows then contain 0.561 of the 0.582 bits.

*The two options.* Neither option changes a default call. A user sets it. The table writes each as a
setting of a spike stream with its name after the renaming, in today's form of `nmi.Processing`,
because the shape of `nmi.Processing` is open.

| | The call | What a slot contains | What is new in the library |
|---|---|---|---|
| -1 | `nmi.Processing(x='spike', x_params={'window_size': 0.01, 'padding_value': -1.0})` | The time of its spike since the start of the window. A slot without a spike contains -1.0 | Nothing. The setting exists (`no_spike_value` today) |
| the pad | `nmi.Processing(x='spike', x_params={'window_size': 0.01, 'start_pad_fraction': 0.05})` | The time of its spike since the start plus 5% of the window size. A slot without a spike contains 0.0 | One setting of a spike stream. The name is a suggestion of the author |

The pad is a share of the window, so a user does not need the tick of the clock. A pad that is small
against the window does not help the MLP. The push of the fourteenth round stored a spike at the
start one millionth of the window after it and left the estimate where it was. A pad of half a tick
in the window of 100 ticks did the same (0.499 against 0.496 bits).

The table gives the estimates in bits with the MLP encoder and the input scaling. Each is the mean
over five seeds. The last row is the difference to the windows of today, seed by seed, with its
standard error in brackets.

| | today | -1 | the pad of 5% of the window |
|---|---|---|---|
| Clock benchmark, window of 10 ticks. Exact 0.477 | 0.369 | 0.469 | 0.458 |
| Clock benchmark, window of 100 ticks. Exact 0.582 | 0.496 | 0.533 | 0.533 |
| Generator, `coding='timing'`. Exact 1.152 | 1.001 | 0.981 | 0.985 |
| Generator, `coding='count'`. Exact 1.152 | 1.138 | 1.148 | 1.138 |
| Stationary clock benchmark, where the windows of today lose nothing. The estimate of today is 2.0 bits | | -0.061 (0.009) without the shift and -0.132 (0.034) with it | -0.011 (0.006) without the shift and -0.027 (0.019) with it |

Both options repair the clock benchmark to the same level. On the generator, where one spike of each
side is at a start, neither differs from the windows of today by more than the spread over the
seeds. In the stationary clock benchmark -1 lowers the estimate by 3% to 7%. The pad lowers it by
about 1%. This row is in line with what the owner remembered of -1.

Two more costs of -1 are known from the fourteenth round. A call without the input scaling loses the
timing information (0.000 bits). A window without a spike is no all-zero input for
`Model(bias=False)`. The pad was measured with the MLP encoder and with the input scaling only. With
the pad a stored time is no longer the time since the start of the window, so the pages and the
docstrings that describe a stored time say so. The corruption of `coding_precision` rounds the
stored times, so the step for the pad tests that function with the pad. The time to the end of the
fourteenth round also stores no time as 0. It is no option here, because it repaired the MLP in
three seeds of five.

*The suggestion of the author.* The author suggests the pad as the option that the warning names. It
repaired the fault as -1 did and cost less where nothing is lost. `padding_value=-1.0` stays
possible, as it is today. Two variants of the pad are not suggested. In the first the pad is on by
default. Every estimate from spike times then changes. The evidence for such a change is three
benchmarks with one encoder. In the second the library adds the pad by itself when the count is
above the threshold. The library would then change the stored windows of a call without being asked.
The owner agreed in the sixteenth answer. The pad is the option that the warning names.
`padding_value=-1.0` stays the other option. No default changes. W-11 is the step.

**The sixteenth answer, 5 Dec 2026.** The owner answered the six questions that the author asked
after the fifteenth answer. All six are decided, so the two points that the fourteenth answer left
open are closed.

| | The question | The answer of the owner | What follows |
|---|---|---|---|
| 1 | Which option the warning about a spike at the start of a window names: the pad, a padding value of -1, or the pad as the default | "both are options to choose from, i'd go with pad as the one the warning shows. nothing defaults to one of the options" | The pad and `padding_value=-1.0` are both options that a user can choose. The warning names the pad. A default call stores its windows as today. W-11 is the new step |
| 2 | Whether the warning fires above 1% of the spikes of a stream (`warn_window_start_spike_fraction_above=0.01`) | "yes" | The default of the threshold is 0.01 |
| 3 | Whether the six tuning numbers of `nmi.dimensionality` become constants or stay settings in an object | "agree with your suggestion as constants" | The six are constants of `analysis/dimensionality.py`. `embedding_dims` and `reference_dim` are the search range, with the default `'auto'`. The function has 11 settings (A-12, item 4) |
| 4 | Whether the info level is right for the message of an empty list of widths, or whether the message should be a warning | "we had rules for that, we should follow it and not choose as we wish" | The level of a message follows from the written rules. The author applied them (see below). The message stays at the info level |
| 5 | Whether the fixes B-23 and B-24 stay in Part 1 | "yes" | Both stay |
| 6 | Whether `IDEAS.md` is a good name for the ideas file | "yes" | The name is decided |

*What the answer changes in the plan.* A-12 has a new item 4 for the constants. W-11 is a new step
of phase W for the warning and the pad, so the plan has 96 open steps. The record of the names
(`names_readings.jsonl`) loses the six tuning numbers and gains two settings of a spike stream. The
library then has 196 settings (`names.md`, "The sixteenth answer of the owner"). `call_forms.py`
gives `nmi.dimensionality` its 11 settings. It also contains the two calls with the options for a
spike that the owner read.

*Two names that the owner has not confirmed.* The threshold of the warning is
`warn_window_start_spike_fraction_above`. The pad is `start_pad_fraction`. Both follow the rules of
a name. The questions and the two calls that the owner read contained both names. The owner did not
remark on them. The record of the names marks both as not confirmed.

*The level of the message of an empty list.* The level follows from two written rules, so the
question was not needed. Principle 4 of this plan says that what the library is doing goes to the
logger and that anything that may change how a result should be read is a Python warning.
`reference/MESSAGES.md` says that a warning reports a result that may be off, a setting that was not
used as given or data that the library had to change. The call uses `Model(hidden_dim=[])` as given
and builds the network that the list asks for. Its message is therefore at the info level. Principle
3 adds a warning where the call does not read a setting beside the list.
`established/sixteenth_answer_facts.py` printed the messages of four calls. `Model(hidden_dim=[])`
gives the info message alone. `Model(hidden_dim=[], n_layers=2)` and `Model(hidden_dim=[],
dropout=0.2)` each give a warning that names the setting, beside the info message.

*A gap in principle 3 that this check found.* A list of widths sets the number of hidden layers by
its length, so the call does not read a depth beside the list. The library has three such pairs of a
list and a depth. At the commit of B-24, `Model(hidden_dim=[32], n_layers=3)` warned for X that
`n_layers=3` is ignored. For Y and for the head of the hybrid critic the call gave no warning.
`Model(hidden_dim=[32], hidden_dim_y=[8], n_layers_y=3)` and `Model(critic_type='hybrid',
hidden_dim=[32], hidden_dim_head=[16], n_layers_head=3)` built the network of the list and named no
setting (part 2 of the same script). The gap is older than B-24. The author reported it to the owner
together with this record. Step B-25 of Part 1 closed it on 5 Dec 2026 (`plan/part1/fixes.md`). A
call now warns for each of the three pairs. The warning says how to ask for that many layers of one
width.

## A window contains recorded samples only

**The decision.** The library does not create samples by default. It may lose samples, and it
then says so. The user can ask for another treatment on purpose (owner, 3 Dec 2026).

**The state on 4 Dec 2026.** In the ninth answer the owner asked for a comparison of the reading
of today with the reading that this section suggested, because the reading of today has some
validity. The comparison is done, and an independent reader checked it. In the tenth answer the
owner decided four things.

1. A window contains recorded samples only. When a big drop of windows leaves few samples, the
   call says so. Its message says that an interpolation is available. The owner was not sure how
   a big drop is judged.
2. A hole is a pause longer than `gap_factor` sample periods, with the default 1.5. A window with
   a hole is dropped unless the user asks for an interpolation.
3. The two settings are `interpolation_method` and `gap_factor`. The author may suggest more
   kinds of interpolation that the library offers by name.
4. The owner did not understand the question about the three coverage settings of today.

Three details were open after this answer. Each has a part of its own below with a suggestion of
the author: "The message about dropped windows", "The kinds of interpolation" and "The three
coverage settings, asked again". Three independent readers checked the suggestions on the same
day. Their findings changed all three: the warning takes the place of the warning of today,
`'cubic'` left the list of the kinds, and one of the three coverage settings keeps a job.

**The eleventh answer, 4 Dec 2026.** The owner answered the three details.

1. *The kinds.* The library offers `'linear'`, `'previous'` and `'sinc'` by name. A user can
   also pass a function. The list has no fourth name. This is decided.
2. *The message.* The owner agreed with the small-sample warning and wants it to be the warning
   that the library raises for few rows everywhere. It is that warning. One function raises it
   on every route of a call (`_warn_small_sample`, run.py). The function receives the number of
   the rows that reach the estimator. For windows on the grid in time that number is the number
   of the windows that were kept. In `established/small_sample_after_drop.py` a pause removes
   70 of the 259 windows of a recording. The warning counts the 189 windows that are left, so it
   follows a drop of windows without new code. The suggestion adds one sentence to its text.
   The author read the words "as well" of the answer as a yes to the warning below half of the
   windows too. The twelfth answer confirmed this reading.
3. *The coverage settings.* The owner answered with a question. Today the library keeps a window
   when at least 20 % of it was recorded and fills the rest. The line on request takes the place
   of that rule. The owner asked whether a window still needs a recorded part when the user asks
   for the line. The part "The floor on the recorded share of a window" below compares the two
   answers. The author suggested as before that the floor goes and that the warning about filled
   windows stays.

**The twelfth answer, 4 Dec 2026.** The owner decided the details that were left.

1. *The warning below half of the windows.* It is decided, with the setting
   `warn_retained_window_fraction_below=0.5` (rule 2 of "The message about dropped windows").
   The author placed the setting beside `warn_rows_below` in `nmi.Evaluation`. The owner agreed
   to the group in the thirteenth answer (row m of "What is open at the handover").
2. *The 20 % rule.* The owner chose A of "The floor on the recorded share of a window".
   `min_coverage_fraction` goes for a continuous stream. A categorical stream keeps it. The
   warning about filled windows stays (`warn_bridged_fraction_above`). Its text gains the number
   of the kept windows without a recorded value. It also names a `gap_factor` shorter than a
   window as the remedy.
3. *The warning about zeros outside the recording.* The owner agreed that `padded_share` goes if
   it does not apply to spikes. The owner asked whether it does, because the library pads the
   windows of a spike stream. It does not. `padded_share` is a setting of a continuous stream
   only (`PROCESSOR_DEFAULTS`, defaults.py). Only the class for the windows of a continuous
   stream uses it (`ContinuousWindowDataset`, data/temporal.py). There it sets when the call
   warns about the zeros that the library writes outside the recording. The setting therefore
   goes. The padding of a spike stream is another thing. Every window of a spike stream has the
   same number of slots for the spike times of a neuron. The slots without a spike contain
   `no_spike_value` (`SpikeWindowDataset`, data/temporal.py). After the renaming the two
   settings of this padding are `padding_value` and `max_spikes_per_window`. The rule of this
   section does not change them.
4. *The two questions on pushing.* The owner postponed them (item 2 of "What is open at the
   handover"). The twenty-first answer (7 Dec 2026) answered them.

The details of the rule are decided. The owner decided the shape of `nmi.Processing` on 7 Dec 2026
(see "The eighteenth answer"). The steps W-13 to W-16 implement the rule.

**What the library does today.** On the grid in time it creates values in four places, all for
a continuous stream.

1. Between two samples. A window that starts between two samples is read by linear
   interpolation, so each value is a weighted mean of two neighbours.
2. Across a hole in the recording. A window is kept when 20 % of it was recorded
   (`min_coverage_fraction`), and the rest is interpolated across the hole. A quantity over time
   keeps every row, so a hole of any length becomes rows on a straight line
   (`plan/part2/established/time_quantity_reads_across_hole.py`).
3. Outside the recorded range, where the values are zeros. In two of eight recordings without a
   hole the last sample of a quantity over time is replaced by a zero, because rounding puts the
   last row just after the last time stamp (the same script).
4. On the grid of a quantity over time, for a stream that is slower than the grid. A 30 Hz
   stream on a 100 Hz grid gets 20000 rows from 6000 samples. 2000 of the rows are a recorded
   sample, and no message says so (`plan/part2/established/reading_rules_library.py`, part 2 b).

The first case acts whenever the grid does not sit on the samples. Two examples are two streams
whose step is not a whole number of samples of each, and a spike stream with a continuous stream,
whose grid starts at the first spike.

The first case also acts while a network trains, in every call on the grid in time that keeps
the default `shift_windows=True`. Each epoch moves the rows by one offset drawn inside one step,
and the moved rows start between two samples. This happens also when the grid itself sits on the
samples. In a pair of 100 Hz streams whose starts differ, no value of the moved rows was a
recorded value in any of 200 draws, and white noise kept 69 % of its variance on average
(`plan/part2/established/shift_reads_between_samples.py`). The estimate is read from the unmoved
rows, so the network trains on smoother rows than the rows that it is evaluated on. A plan that
is cut by sample number moves by whole samples and keeps its recorded values.

**The comparison of 4 Dec 2026.** Two scripts in `plan/part2/established/` compare two readings
of a continuous stream. "The line" is the reading of today, where each value lies on the straight
line between the two samples around its time. "The samples" is a window of recorded samples that
follow each other, started at the sample nearest to the start of the window.
`reading_rules_exact.py` uses a model where the information between two windows has a formula,
so no estimator and no training enters a number. `reading_rules_library.py` checks that the line
of that model is the reading of the library. It also measures the cases with missing samples on
the library, with KSG and with a trained network.

Each reading changes one thing. A value on the line is a weighted mean of two samples, so it has
less noise than a sample. A value of the samples was recorded up to half a sample period away
from the time that the window asks for.

| Case | The line (today) | The samples |
|---|---|---|
| **The two agree** | | |
| The streams share one clock, and the windows start on its samples | the recorded samples | the recorded samples |
| Two clocks, 15 values or more in a window | at most 1.6 points away from the samples, and 3.6 when both streams are off the grid | at most 1.6 points away from the line |
| Windows of 5 values, 5 % of the samples of X missing one at a time (KSG gives 0.81 bits on the complete recording) | 0.80 bits | 0.81 bits from 78 % of the windows |
| Storage of white noise and of an AR(1) process, 5 % of the samples missing one at a time (the truth is 0, and 0.34 bits on the complete recording) | 0.016 and 0.366 bits | -0.005 and 0.326 bits |
| Two independent streams that lost the same samples (the truth is 0, trained network) | 0.000 to 0.002 bits | 0.000 to 0.007 bits |
| **The samples are closer** | | |
| Two clocks, rows of one value, a signal that moves little between two samples | 5 to 25 % too high, and 59 % when both streams are off the grid | within 1 %, and within 2 % when both streams are off the grid |
| One clock, windows that start between its samples, rows of one value | 2 to 61 % too high | exact |
| Regular samples whose time stamps are off by up to 0.2 periods, rows of one value | up to 11 % away | exact |
| Storage of white noise, two clocks half a sample apart, history of 1 to 10 rows (the truth is 0) | 0.21 to 0.44 bits | 0 |
| Storage of a signal, two clocks | 1.2 to 4 times the value of a recording on the grid | the value of a recording on the grid |
| Storage of white noise, 10 % of the recording missing in ten holes (the truth is 0) | 0.65 bits with KSG, 0.055 with a trained network | -0.007 bits with KSG, 0.000 with a trained network |
| Storage of an AR(1) process, the same holes (0.34 bits on the complete recording) | 0.96 bits | 0.34 bits |
| Transfer entropy from X to Y, 5 % of the samples of both streams missing one at a time (0.34 bits on the complete recording) | 0.29 bits | 0.34 bits |
| **The line is closer** | | |
| Two clocks, rows of one value, a smooth signal that moves between two samples, little noise | 3 % too high | 15 % too low, and 34 % at the worst phase |
| Two clocks, rows of one value, a rough signal that changes over two sample periods | 6 to 53 % too low | 24 to 58 % too low |
| Windows of 50 values, 5 % of the samples of X missing one at a time (the exact value is 5.38 bits, trained network) | 5.05 bits from 6000 windows | 3.76 bits from the 455 complete windows |
| The same with 1 % missing | 5.20 bits from 6000 windows | 4.87 bits from the 3588 complete windows |

Six statements summarise the table.

1. Most calls see no difference. Streams that share a clock get the same windows from both
   readings when the windows start on samples. With 15 values or more in a window the two
   readings differ by at most 3.6 points.
2. For rows of one value on two clocks neither reading is closer everywhere. The line is closer
   in 13 of the 24 combinations of the model, and the samples in 11. The line is too high when
   the signal moves little between two samples, because it averages the noise of two samples.
   The samples are too low when a clean signal moves between two samples, because a value is up
   to half a period old.
3. The samples read no combination above the value of a recording on the grid, as long as the two
   streams see the signal at the same time. The line reads up to 41 % above it, and up to 104 %
   when both streams are off the grid. With a delay between the streams that is shorter than a
   sample period, both readings lie above or below that value, and the phase decides.
4. In time order the line is wrong in kind. Two neighbouring rows share a sample, so the past
   predicts the present, also for white noise.
5. In a window a line across missing samples does little harm. A window with one filled value
   keeps 93 to 100 % of its information. No test found information that the line created, also
   where two independent streams lost the same samples. Dropping the windows costs more when the
   windows are long. 5 % of the samples missing one at a time leave 77 % of the windows of 5
   values, 46 % of the windows of 15 and 8 % of the windows of 50, and the estimate from the
   windows that are left falls. A long hole on a line loses more than a single value: 21 to 36 %
   of the information is left when 40 of 50 values are missing.
6. In time order a long hole on a line raises storage far above the truth. Single missing samples
   change storage little and lower the transfer entropy by up to 16 %. With the rows of a missing
   sample dropped, every estimate is within 0.012 bits of the complete recording.

The simulation of Part 1 (`plan/part1/established/two_rates_reading.py`) found 0.44 bits with
the line against 0.35 bits with the samples, for one value of a 3 Hz stream and four samples of a
10 Hz stream, with KSG. It is a case of statement 2 with noise.

The comparison has three limits. The model is Gaussian with one shared signal. Every test lets
samples go missing by chance, so no test covers a recorder that loses samples at particular
values of the signal. The windows that are left are then no fair sample, with either treatment.
The tests with two independent streams used the default network, and a shape that two windows
share is information in principle.

By accuracy alone the default was a close call. The line is wrong in kind in time order. The
samples lose most windows when the windows are long and single samples are missing. The owner
settled the default in the tenth answer: recorded samples only, with a message that names the
interpolation when the drop is big.

**The rule in detail.** The tenth answer decided the items 1 to 3. The eleventh answer decided
the kinds of item 2. The eleventh and the twelfth answer decided when the message of item 5 is
a warning and what becomes of the settings of item 6. A part below gives the detail of each. The
other items are details of the author for phase W. The owner has not been asked about them one
by one.

1. *The terms.* The period of a stream is the median interval of its time stamps, or
   `1 / sample_rate` when the user gives the rate. A pause is the time between two samples that
   follow each other. A hole is a pause longer than `gap_factor` periods. A stretch is a run of
   samples without a hole.
2. *Two settings of a continuous stream.* `interpolation_method` says how a value is read. `None`
   is the default and reads recorded samples only. `'linear'` is the line of today. A function
   `f(timestamps, values, target_times)` is a kind of the user's own. The library offers two
   more kinds by name, `'previous'` and `'sinc'` (see "The kinds of interpolation").
   `gap_factor` says how long a pause may be before it is a hole, in sample periods. Its default
   is 1.5. One missing sample makes a pause of two periods. A clock whose stamps are off by less
   than a quarter of a period makes pauses shorter than 1.5 periods, so its jitter drops no
   window. Phase W gives the comparison of a pause with `gap_factor` a small tolerance, so that
   the rounding of a time stamp does not decide. The setting exists today as `gap_multiple` with
   the default 3.0, where it only feeds a warning.
3. *No reading crosses a hole.* With the default reading a window of n values is n samples of one
   stretch that follow each other. The first one is the sample nearest to the start of the
   window, and the earlier one at a tie. The window is dropped when the stretch ends before the
   window is full. It is also dropped when its start lies in a hole or outside the recording,
   more than half a period away from the nearest sample. With an interpolation each value is read
   at the exact time of its slot, between two samples of one stretch. A window is dropped when
   one of its slots lies in a hole, before the first sample or after the last one. The library
   calls a kind once for each stretch.
4. *What a larger `gap_factor` does.* `'linear'` with `gap_factor=2.5` fills a single missing
   sample with the mean of its two neighbours. Without an interpolation `gap_factor=2.5` lets a
   window continue across a single missing sample, so its later values are one slot early. The
   call says so. A window with one such slip keeps 93 to 101 % of the information of a complete
   window (`reading_rules_exact.py`, part 3 a, `slip`). A user whose clock is irregular raises
   `gap_factor`. A user whose samples are regular and whose stamps are wrong passes `sample_rate`
   and no time stamps.
5. *One message for a call.* The call counts the dropped windows once, where the rows are
   planned. With an interpolation the message counts the values that are no recorded sample.
   Today the warning about kept windows is raised when the windows of a task are built, after
   every stream of the task (`report_retention`, data/handler.py). A set suppresses its repeats
   in each run, once for each worker process (W-07, **After Part 1**). The eleventh and the
   twelfth answer decided when the message is a warning (see "The message about dropped
   windows").
6. *The three coverage settings of today.* A window of a continuous stream is complete or it is
   dropped, and no value is a zero outside the recording. Two settings of today then have nothing
   left to set: `min_coverage_fraction` of a continuous stream and `padded_share`. The third,
   `bridged_share`, keeps a job when the user asks for an interpolation. It then says how much of
   a window an interpolation may fill before the call warns. In the record of the names the last
   two are `warn_padded_fraction_above` and `warn_bridged_fraction_above`, and `gap_multiple` is
   `gap_factor`. The owner did not understand the first question about the three. It was asked
   again (see "The three coverage settings, asked again"). In the eleventh answer the owner
   asked whether a window still needs a recorded part when the user asks for an interpolation.
   The part "The floor on the recorded share of a window" compares the two answers. The twelfth
   answer decided the three. `min_coverage_fraction` goes for a continuous stream.
   `padded_share` goes. `bridged_share` stays in this role.
7. *The quantities over time.* A quantity that is defined by time offsets keeps every row of its
   grid today, because a dropped row would change what an offset means (`grid_rows`,
   analysis/offsets.py). Under the rule the grid keeps its spacing. With the default
   reading a row gets the sample of each stream that is nearest to its time. Every sample is used
   once, and a row without a sample of its own is marked as missing. A row of the quantity, with
   its history and its future, is dropped when it touches a missing row. A stream that is slower
   than the grid has a sample for a part of the rows only. The call stops when no row of the
   quantity is left. Its message names the two fixes: the step of the slower stream, or an
   interpolation. With an interpolation the rows are read at their times inside a stretch, and
   the message counts the rows that are no recorded sample. This is new work for phase W.
8. *A stream half a period off the grid.* The nearest sample of a row must stay the same from row
   to row when a stream lies half a period off the grid and its stamps have jitter. The step that
   implements the default reading keeps the alignment of the row before. It changes the alignment
   only when a sample lies more than three quarters of a period from its row.
9. *A step that does not fit.* When the step is not a whole number of samples of a stream, the
   windows of that stream start up to half a sample period away from the grid under the default
   reading. The call runs and says so once, in a line of the log, with the largest distance and
   with the steps that fit every stream. The author would add no setting that moves the step, so
   the library changes no setting of the user.
10. *The grid sits on samples.* The grid starts on a sample of a regularly sampled stream
    wherever one exists, for example in a plan of a spike stream and a continuous stream.
11. *A categorical stream.* Its window is built from the recorded labels that fall inside it, and
    a slot without a label stays empty. Nothing is interpolated, so its `min_coverage_fraction`
    keeps a meaning and stays.
12. *The shift of the rows at each epoch.* The shift moves the start of every window by one
    offset inside one step. Each stream then reads the moved window by its own reading. With the
    default reading a stream takes the samples that start nearest to the moved start, so it
    moves by whole samples of its own, as it does today in a plan that is cut by sample number.
    With an interpolation it moves between samples, as it does today. A moved window is tested
    as an unmoved one. A row whose moved window meets a hole or leaves the recording keeps its
    unmoved window in that epoch. Today the shift does the same with the 20 % test of
    `min_coverage_fraction` (`GridShifter.windows_at`, data/plan.py). The owner has not heard yet
    that a default call on the grid in time trains on interpolated rows today.

**The message about dropped windows.** The owner asked for it in the tenth answer and was not
sure how a big drop is judged. The owner agreed to rule 3 below in the eleventh answer and to
rule 2 in the twelfth answer. The other rules are details of the author.
`established/dropped_windows_cost.py` measures what a drop costs. It simulates a recording, cuts
it into 6000 windows that do not overlap, keeps a share of them that is drawn by chance, and
gives the estimate in % of the estimate from all windows. The trained network ran on five shares
of each size. Its two columns give the mean with the lowest and the highest value.

| Windows that are left | KSG, windows of 5 values | Trained network, windows of 50 values, noise variance 1 | The same, noise variance 4 |
|---|---|---|---|
| 4800 (80 %) | 100 % | 95 % (92 to 97) | 100 % (98 to 101) |
| 3000 (50 %) | 96 % | 92 % (90 to 96) | 95 % (91 to 102) |
| 1200 (20 %) | 96 % | 91 % (83 to 97) | 92 % (87 to 97) |
| 600 (10 %) | 92 % | 82 % (78 to 85) | 96 % (89 to 102) |
| 300 (5 %) | 86 % | 52 % (48 to 55) | 78 % (74 to 84) |

The cost of a drop is the cost of a smaller sample. It has no sharp threshold. Half of the
windows cost 4 to 8 % of the estimate. The five shares of that size differ among themselves by
5 to 11 points, so this cost is at the edge of what the test resolves. 600 windows cost 4 to
18 %, and 300 windows cost 14 to 48 %. The number of windows that are left therefore says more
about the cost than the share does. A call with 300 windows has this cost with or without a
drop. The library warns about few windows today: the small-sample warning comes below 200 rows
(`small_sample`, after the renaming `warn_rows_below`).

A share says another thing: how much of the recording the estimate does not use. The library
warns about that today as well, when fewer than half of the windows are kept (the number 0.5 in
`report_retention`, data/handler.py). The table gives no reason for a half. The reason is that
half of the recording is unused and that one setting brings it back.

The test has two limits. Its windows do not overlap and are dropped by chance. With overlapping
windows a hole removes several windows in a row, while the neighbours of these windows still use
the samples around the hole. A long hole, or a recorder that loses samples at particular values
of the signal, changes what the estimate describes and its precision as well.

The suggestion keeps the two thresholds of today and adds the remedy to both warnings.

1. *Every drop is counted.* A call that drops windows says so in one line of the log. The line
   gives the number of the dropped windows of each stream with the cause: a hole of a continuous
   stream, an empty window of a spike stream, too few labels of a categorical stream, or a
   window that reaches outside the recording. For a hole it adds the longest pause. The result
   reports the share of the windows that were kept, as it does today (`window_retention`, after
   the renaming `retained_window_fraction`). Today the table of the runs has this column for a
   trained estimator only. A KSG result has none (`established/small_sample_after_drop.py`).
2. *A big drop is a warning.* The line becomes a warning when fewer than half of the windows are
   left. It takes the place of the warning of `report_retention`, so a call raises one warning
   about dropped windows. The threshold becomes a setting with the number of today,
   `warn_retained_window_fraction_below=0.5`, beside `warn_rows_below` in `nmi.Evaluation`.
   The owner decided the warning and the setting in the twelfth answer, and the group in the
   thirteenth answer (row m of "What is open at the handover").
   Single missing samples cross it fast when the windows are long. With 1 % of the samples
   missing, fewer than half of the windows are complete for windows of 69 values or more.
3. *Few rows after a drop.* The small-sample warning stays the one warning about few rows, with
   its threshold `warn_rows_below` (200). When windows were dropped, its text gains one sentence
   with the number of the dropped windows and the remedy of rule 4. A short recording that keeps
   180 of 300 windows then hears about the drop, although more than half of its windows are left.
4. *The warning names the remedy.* For the windows that a hole of a continuous stream dropped,
   the warning writes the setting in a form that the user can copy: `'linear'` with the
   `gap_factor` that covers the most frequent pause, and the number of the windows that this
   setting keeps. The count needs the time stamps only. The warning also names the longest
   pause, so that the user sees how many values in a row a larger `gap_factor` would create. It
   names `'linear'` for three reasons. The line is the reading of today. A filled value in the
   middle of a window adds nothing to the window when the kind uses the values of the window
   only, as the line does. The line also puts a filled value nearest to the missing sample in 33
   of 36 cases (see the next part). For windows that were dropped for another cause the warning
   names the setting of that cause, as the warning of today does with `drop_empty_windows` of a
   spike stream.
5. *A quantity over time.* The same message counts rows. It adds that a filled row changes a
   quantity over time. With 5 % of the samples filled by a line, storage rose by up to 0.03 bits
   and the transfer entropy fell by up to 16 % (`reading_rules_library.py`, part 3 b).
6. *The ends of a recording.* A window that reaches outside the recording is counted apart, and
   the message names no interpolation for it.

An example of the warning of rule 2, with numbers that are made up and with the words of the decided
form (A-15). A pause of 2 periods is one missing sample, so a `gap_factor` of 2.5 lets the line fill
it. The 60 windows with a longer pause stay dropped.

```
UserWarning: 3300 of 6000 windows were dropped (55 %). The signal `y` has a pause longer than 1.5
sample periods (gap_factor) inside each of them. Most pauses are 2 periods long, and the longest
is 4. An interpolation fills them: nmi.Continuous(..., interpolation_method='linear',
gap_factor=2.5) keeps 5940 of the 6000 windows. Change the threshold of this warning with
warn_retained_window_fraction_below (nmi.Evaluation).
```

**The kinds of interpolation, decided on 4 Dec 2026.** The owner invited more kinds beside the
line. In the eleventh answer the owner decided that the library offers three kinds by name:
`'linear'`, `'previous'` and `'sinc'`. `established/interpolation_kinds_exact.py` compares the
readings in the model of the comparison, and a check by simulation confirms its formulas. Two
things separate the kinds: how much of the noise of a sample a value keeps, and when the value
was taken.

| | A recorded sample (the default) | `'linear'` | `'cubic'` | `'sinc'` | `'previous'` |
|---|---|---|---|---|---|
| A value is | the sample nearest to its time | on the line between its two neighbours | on a cubic spline through the samples | a weighted sum of the 32 samples around it | the last sample before its time |
| Noise of a sample that a value keeps, half a period after a sample | 100 % | 50 % | 76 % | 96 % | 100 % |
| Two clocks, rows of one value, a smooth signal that changes over 2 or 10 sample periods | 0.1 to 15 % too low | 3 to 25 % too high | 2 to 8 % too high | 0.3 to 1.2 % too high | 0.4 to 33 % too low |
| One clock, windows between its samples, rows of one value | exact | 7 to 61 % too high | 3 to 18 % too high | 0.4 to 2.5 % too high | exact |
| Storage of white noise in time order (the truth is 0) | 0 | 0.07 to 0.44 bits | 0.01 to 0.19 bits | at most 0.016 bits | 0 |
| Storage of a signal in time order | the value on the grid | 1.3 to 4 times that value | 1.1 to 2 times | 1.01 to 1.10 times | the value on the grid |
| Distance of a filled value from the missing sample, across a pause of 1, 5 and 20 samples (noise variance 1, smooth signal over 10 periods, in units of the variance of a sample) | fills nothing | 0.750, 0.807 and 0.935 | 1.161, 3.087 and 21.803 | fills nothing | 1.005, 1.053 and 1.424 |
| Time stamps up to 0.4 periods off their regular places: the error of a value between samples | no higher than on a regular clock | 12 to 23 % higher | 21 to 23 % higher | 1.8 to 13 times as high | not tested |

Seven more results decide the suggestion.

- With 15 values in a window the kind hardly matters. The five readings are within 2.8 points of
  each other.
- A filled value adds nothing to a window when the kind uses the values of the window only. With
  `'linear'` or `'previous'` a window with one filled value in its middle has the information of
  the window without that value. The spline also uses samples outside the window and adds up to
  8 points.
- The kinds differ in how far a filled value lies from the missing sample. Of `'linear'`,
  `'cubic'` and `'previous'` the line is the nearest in 33 of 36 cases. The spline is nearer in
  three: a clean smooth signal that changes over two periods and a pause of 1 to 5 samples,
  where its distance is 1.4 to 2.8 times lower. Across a pause of 20 samples its distance is 2
  to 23 times that of the line.
- This distance is measured to a sample with its noise, so it is lower for a kind that averages
  samples. It is no measure of what a fill does to an estimate. For a window the result above
  gives that. For a quantity over time only the line was tested (rule 5 of the message).
- `'previous'` is the one kind whose value never uses a sample after its time.
- The sinc kernel needs a regular clock. With time stamps up to 0.1 periods off their regular
  places it reads as on a regular clock. With 0.25 periods the error of a value is up to 1.5
  times that of a recorded sample, and with 0.4 periods 1.7 to 13 times. The kernel also needs
  its length. One that reaches 8 periods to each side keeps 92 % of the noise, 16 periods keep
  96 %, and 32 periods keep 98 %.
- For a rough signal that changes over two sample periods every kind reads 6 to 71 % too low. No
  kind brings back what was not recorded.

The library offers three kinds by name. Each has a use that no other kind covers.

| Kind | Its use | What its page warns about |
|---|---|---|
| `'linear'` | Filling missing samples. Between samples it also tolerates a clock with jitter, where `'sinc'` fails | Between two samples it removes up to half of the noise. Rows of one value then read up to 25 % too high, and up to 61 % when both streams are read between samples. Storage rises. A filled value contains the next recorded sample. Across a pause of two or more samples that sample is later than the row after the filled one |
| `'previous'` | A signal that keeps its value between two samples, for example a level that is logged when it changes. It is also the one kind that uses no later sample | For any other signal a value is old. Rows of one value read 0.4 to 33 % too low for a smooth signal that changes over 2 to 10 periods, and 58 to 91 % too low for a signal that changes over half a period. In a quantity over time a filled row repeats the row before it |
| `'sinc'` | Reading a regularly sampled stream between its samples, for example two streams on two clocks, when the signal changes within a few sample periods. The default then reads 2 to 15 % too low, and `'sinc'` at most 1.2 % too high. For a signal that changes over 10 periods the default is within 1 %, and `'sinc'` is not needed | It fills no missing sample. It needs a regular clock. A value uses 16 samples on each side, so a window shares samples with its neighbours |

Two smooth curves were measured as well. Neither has a name in the library.

| Kind | What was measured | What speaks against it |
|---|---|---|
| `'pchip'`, a cubic curve that stays between its two neighbours | The distance of a filled value is 0.67 to 1.25 times that of the line. It is lower in six of the 36 cases, by 3 to 33 %, level in one and higher in 29. It keeps 56 % of the noise half a period after a sample, where the line keeps 50 % | Nothing was found. Its largest distance is 2.0 times the lowest of its case, where the line has 2.8. Its effect on an estimate between samples was not computed, because the formulas of the script do not cover it |
| `'cubic'`, a spline through every sample | For a pause of one or two samples its distance is 0.36 to 2.0 times that of the line. It is lower in two of those 18 cases, both for a clean signal that changes over two periods | Across a pause of 20 samples its distance is 2 to 23 times that of the line. Between samples `'sinc'` is closer on a regular clock. It uses every sample of its stretch, so a window shares samples with its neighbours |

The list has no fourth name. The owner agreed to this suggestion in the eleventh answer. The
line is as near or nearer in 30 of the 36 cases against `'pchip'` and in 33 against `'cubic'`.
A filled value also adds nothing to a window. Each curve is a function of one line for the user
(the fourth call below).

Five details come with the kinds.

1. Each kind that the library offers is a function of the form of the user's own:
   `f(timestamps, values, target_times)`. `values` has one row for each sample and one column
   for each channel, and the result has one row for each target time. The library calls the
   function once for each stretch, with the target times inside that stretch.
2. `'sinc'` reads between regular samples. A value needs 16 samples of its stretch on each side,
   so a window nearer to a hole or to an end of the recording is dropped and counted. The call
   stops when `'sinc'` meets a `gap_factor` of 2 or more, because the kernel cannot read around a
   missing sample. The message names `'linear'`. The call warns when the time stamps of the
   stream lie more than a tenth of a period off a regular clock. Up to that distance the kernel
   reads as on a regular clock.
3. A kind that uses samples outside its window makes neighbouring windows share samples. `'sinc'`
   does this for every window. `'linear'` does it by one sample, for windows that start between
   two samples. Rows that share samples are less independent. Phase W checks that the split
   between training and test rows covers the reach of the kind.
4. `'previous'` is right by construction for a signal that keeps its value between two samples.
   The script does not test that use. For a regularly sampled signal with noise the line puts a
   filled value nearer to the missing sample than `'previous'` does, in each of the 36 cases.
5. A kind `'nearest'` would be a second name for the default reading, so the list has none.

**The three coverage settings, asked again.** The owner did not understand the question of the
author, so this part says in plain words what the three settings do today.

Today the library fills whatever a window of a continuous stream lacks, and three settings
control the filling. "Recorded" counts the samples whose time stamps lie inside the window.

| Setting of today | What it does today |
|---|---|
| `min_coverage_fraction`, default 0.2 | A window is kept when at least 20 % of its values were recorded, in every stream of the call. The library fills the other values, with a line across a pause and with zeros outside the recording |
| `padded_share`, default 0.1 | Before the first sample and after the last one the library fills a window with zeros. The call warns when more than 10 % of the values of all windows that were built are such zeros |
| `bridged_share`, default 0.3 | A value is bridged when it lies on a line between two samples that are more than 3 sample periods apart (`gap_multiple`). The call warns when more than 30 % of the values of a kept window are bridged, with the number of such windows |

Three details of today are not in the table. The 20 % test counts time stamps, so a sample whose
value is NaN counts as recorded. A quantity over time and a plan with explicit times keep every
window and do not run the test. A quantity over time also raises no warning about bridged
values, so a hole is silent there today (`established/time_quantity_reads_across_hole.py`).

After the tenth answer a window of a continuous stream is complete, or it is dropped. What
becomes of the three settings follows from that.

| Setting of today | After the tenth answer | Suggestion |
|---|---|---|
| `min_coverage_fraction` of a continuous stream | With the default reading every kept window is recorded in full. With an interpolation `gap_factor` says how long a pause a kind may fill | It goes for a continuous stream. The other choice keeps it as a floor on the recorded share of a window that an interpolation filled (see the next part). A categorical stream keeps it in both cases, where it says how much of a window must have a label |
| `padded_share` | A window that reaches outside the recording is dropped with every reading, so no value is a zero | It goes |
| `bridged_share` | With the default reading no value is filled. With an interpolation a kept window can consist of filled values alone, because `gap_factor` bounds each pause and not the share of a window. A window of 5 values fits into one pause of 10 periods | It stays, with its name after the renaming, `warn_bridged_fraction_above`. The call warns when more than 30 % of the values of a kept window are filled, and gives the number of such windows. A value counts as filled when it lies in a pause longer than 1.5 periods |

The question to the owner was whether the first two go and the third stays in this role. In the
eleventh answer the owner asked a question about the first (see the next part). In the twelfth
answer the owner decided the three as the table suggests. The record of the names had 198
settings with `interpolation_method`. It keeps 198, because
`warn_retained_window_fraction_below` is new and `padded_share` goes. The other choice was that
all three go. With that choice the message about dropped windows still counts the filled values,
but no warning says that a window consists mostly of filled values.

Two places in the code use the settings in a way that phase W replaces. The shift of the rows at
each epoch tests every moved window with the 20 % test and keeps the unmoved window when the
test fails (item 12 of the rule). A quantity over time builds its rows without the test, and of
the three settings only `padded_share` acts there today (item 7).

**The floor on the recorded share of a window, asked by the owner.** In the eleventh answer the
owner asked whether a window still needs a recorded part when the user asks for an interpolation.
The author had suggested that `min_coverage_fraction` goes for a continuous stream, because
`gap_factor` says how long a pause a kind may fill. `gap_factor` bounds each pause. It does not
bound the share of a window. A window can therefore consist of filled values alone, in two
cases. The first is a window of one value whose sample is missing. The second is a window inside
a pause that the user lets a kind cross. Such a pause is at least as long as the window, so the
user has set a `gap_factor` of about the length of a window or more. With the default
`gap_factor` of 1.5 a kind fills no missing sample.

`established/filled_windows.py` measures both cases in the model of the comparison. Its signal
changes over 10 sample periods (smooth) or over 2 (rough). The noise variance is 1. Samples are
missing in one stream and are filled by the line. An independent reader ran the script again and
computed its numbers by a second route. The numbers agreed. The text below contains the
corrections of that reader.

1. *The less of a window was recorded, the less information it keeps.* The script has windows of
   5, 15 and 50 values. At a recorded share of 20 %, the floor of today, a window keeps 21 to
   67 % of the information of a complete window. A window without a recorded value keeps 2 to
   66 % when the pause is as long as the window and 0 to 45 % in the middle of a pause that is
   three times as long.
2. *The recorded share says little about what a filled window keeps.* A window of 5 values of
   the smooth signal keeps 66.9 % of its information at a recorded share of 20 % and 66.3 %
   without a recorded value. In the middle of a pause that is three times as long as the window
   it keeps 44.9 %. For the rough signal the three numbers are 32.2, 16.0 and 0.1 %. The
   information depends on the length of the pause, measured against the time over which the
   signal changes.
3. *A filled window of one value.* A value that is filled with the mean of its two neighbours
   has 140 % of the information of a recorded value for the smooth signal and 59 % for the rough
   signal. With 5 % of the samples missing, the kept rows together read 1.3 % too high (smooth)
   or 2.0 % too low (rough). With 20 % missing they read 4.1 % too high or 6.0 % too low.
4. *Single missing samples.* When the line fills single missing samples only (`gap_factor=2.5`)
   and the values of a window sit on the samples of the stream, the floor drops no window of two
   or more values. No two filled values are neighbours then, so at least a third of such a
   window is recorded. In the script 5 % of the samples were missing. The floor dropped no
   window of 5, 15 or 50 values. The line kept 5904, 1917 and 525 windows, where the default
   reading kept 4645, 925 and 43.
5. *Pauses longer than a window.* When the line crosses such a pause, the windows inside the
   pause have no recorded value. In the script ten pauses of 300 samples removed 10 % of a
   recording. `gap_factor` let the line cross them. Without the floor the kept windows had on
   average 90 % of the information of a complete window. With the floor they had 98.8 to 99.9 %.
   This average is an upper limit of the information that the kept windows have together. KSG
   read 81 % and 100 % in the one case that was run on the library (the smooth signal, windows
   of 5 values, five simulated recordings). The script does not look for the reason why KSG
   reads lower than 90 %.

As a rule that drops windows the script tests the floor of today (20 %) and no other number.

The table says what a call does with each answer. Only its row on the estimate is measured.

| | A. The floor goes | B. The floor stays |
|---|---|---|
| What limits a fill | `gap_factor` | `gap_factor` and `min_coverage_fraction` (the default of today is 0.2) |
| A window of 50 values with one missing sample, `'linear'` with `gap_factor=2.5` | It is kept, with one filled value | The same |
| A window of 5 values inside a pause of 300 samples, `'linear'` with `gap_factor=301.5` | It is kept. All 5 values lie on the line. The call warns (`warn_bridged_fraction_above`) | It is dropped and counted. `min_coverage_fraction=0` keeps it |
| A window of one value whose sample is missing, `'linear'` with `gap_factor=2.5` | It is kept, with the mean of its two neighbours. The call warns | It is dropped and counted. The line then fills nothing until the user also sets `min_coverage_fraction=0` |
| The estimate when the line crosses ten pauses of 300 samples (result 5) | KSG reads 81 % of its value on the complete recording | KSG reads 100 % |
| The settings of a continuous stream | `min_coverage_fraction` goes | `min_coverage_fraction` stays, with this job |

The author suggests A, as before the question of the owner, for three reasons.

1. A window that consists of filled values alone follows from a setting that the user wrote.
   That setting is a `gap_factor` of about the length of a window or more, or the line for
   windows of one value. The plan treats an unwise call with a warning (principle 2 of "The
   principles that every step follows"). With B the library would undo a part of what the user
   asked for.
2. With B the line fills nothing by default in a window of one value, because a filled window of
   one value has no recorded part. A quantity over time whose rows have one value is such a
   case. The message about dropped windows also counts its rows and names the line as the
   remedy (rules 4 and 5 of the message). With B the remedy would need a second setting, or the
   floor would need an exception.
3. The recorded share says little about what a filled window keeps (result 2). The information
   of a filled window depends on the length of the pause, and that length is what `gap_factor`
   limits.

Result 5 speaks for B. A user can let the line cross pauses that are much longer than a window
and can leave the warning unread. The estimate then includes windows without a recorded value.
With B the default removes those windows. The floor of B also drops the windows next to a pause
of which less than 20 % was recorded.

With A the warning of `warn_bridged_fraction_above` has to say what result 5 shows. The author
suggests two additions to its text. The first is the number of the kept windows without a
recorded value. The second is the remedy, a `gap_factor` shorter than a window.

In the twelfth answer the owner chose A.

**The two costs of the default.** A message names the remedy for each.

- Long windows with single missing samples, for example an imaging recording with lost frames.
  Most windows are dropped until the user asks for `'linear'` with `gap_factor=2.5`. In the test
  with 5 % missing the estimate fell from 5.05 to 3.76 bits.
- Rows of one value of a clean signal on two clocks. In the model the estimate is 15 % too low
  on average when one stream is off the clock, and 21 % when both are, until the user asks for
  an interpolation. With one stream off the clock `'sinc'` then reads 0.3 % too high, and
  `'linear'` 3 % too high.

The owner did not choose the alternative, the reading of today as the default with a message
that counts the created values.

Four calls show the two settings in the form that the owner decided on 7 Dec 2026 (see "The
eighteenth answer"). The two settings are arguments of `nmi.Continuous`. The window is an argument
of the function. The next part of this section is the draft that led to this form.

```python
# The default: recorded samples only. A window with a missing sample is dropped and counted.
nmi.mi(nmi.Continuous(lfp, timestamps=t_lfp), nmi.Continuous(speed, timestamps=t_speed),
       window_size=0.5)

# Interpolation on purpose: a line across a single missing frame of the speed.
nmi.mi(nmi.Continuous(lfp, timestamps=t_lfp),
       nmi.Continuous(speed, timestamps=t_speed, interpolation_method='linear', gap_factor=2.5),
       window_size=0.5)

# Two clocks: the speed is read at the exact times of its slots, between its samples.
nmi.mi(nmi.Continuous(lfp, timestamps=t_lfp),
       nmi.Continuous(speed, timestamps=t_speed, interpolation_method='sinc'),
       window_size=0.5)

# A kind of the user's own.
def pchip(timestamps, values, target_times):
    return scipy.interpolate.PchipInterpolator(timestamps, values)(target_times)

nmi.mi(nmi.Continuous(lfp, timestamps=t_lfp),
       nmi.Continuous(speed, timestamps=t_speed, interpolation_method=pchip),
       window_size=0.5)
```

**The shape of `nmi.Processing`, a draft of the author.** The author sent it to the owner on 5 Dec
2026 (see the part after the draft). It belongs to this point, because the rule above removes
settings of a stream and phase W rewrites how a stream is resolved (W-07).

Today a stream is described by three fields of the group: its kind (`x`), a dict of its settings
(`x_params`) and its clock (`x_time`). After the renaming they are `processor_x`,
`processor_params_x` and `timestamps_x`. `window_size` and `step_size` are keys of the dict,
although every stream of a call is put on one grid with one window and one step (`one_grid`,
data/handler.py:715-750). Four observations speak against this shape.

1. The window is written once for each stream. The tests, the tutorials and the pages build 128
   `Processing` objects, and a parser reads the stream settings of 111. In 74 of them two or
   more streams name `window_size`, 73 times with the same value. The one object with two values
   is the test that such a call is refused. The settings of Y or W are a copy of the settings of
   X in 76 of 86 cases (`plan/part2/established/processing_shape.py`).
2. A dict of settings is the form that the rule of four kinds removed everywhere else. A wrong
   key of the dict is found late.
3. For a quantity over time the dict has one legal form. `window_size` must be one time step,
   the `bin_size` of a spike stream or one sample, `step_size` must stay unset, and a spike
   stream needs `drop_empty_windows=False` (`reference/USING.md`, "Calling them"). The call
   refuses or warns otherwise. A setting with one legal value is no choice of the user.
4. The fields end in `_x`, `_y` and `_w`, and the functions name their signals `x`, `y`, `given`
   and, if point 10 is accepted, `source` and `target`. `custom_quantity` takes any number of
   named streams, and the group has fields for three. With `processing=` the function of today
   stops unless its streams are named `x`, `y` and `w` (quantities.py, `_series`).

The engine already describes a stream as one record with its data, its clock, its kind and its
settings (`Stream`, data/plan.py:73-83). Three shapes are candidates.

- *As today.* The group keeps the kind, the dict and the clock of each stream, with the names
  that the owner accepted.
- *In the group.* `window_size` and `step_size` are written once, and each stream is an object
  inside the group.

  ```python
  nmi.mi(spike_times, speed,
         processing=nmi.Processing(window_size=0.5,
                                   x=nmi.Spikes(bin_size=0.01),
                                   y=nmi.Continuous(timestamps=t)))
  ```
- *With the data.* The description travels with the signal.

  ```python
  nmi.mi(nmi.Spikes(spike_times, bin_size=0.01),
         nmi.Continuous(speed, timestamps=t),
         window_size=0.5)
  ```
  `window_size` and `step_size` are arguments of the functions that cut windows, beside
  `history_window` and `stride` of the functions over time. The group `processing` goes, and no
  field ends in a side. This shape is the record of the engine in public form. It works for any
  number of streams. `block_mi(x, y, window_size)` is then `mi(x, y, window_size=...)`, and
  point 12 gets smaller.

The author would take the third shape. It changes eleven names that the owner accepted on 4 Dec
2026: the nine fields of `Processing` for the kind, the settings and the clock, and the two
channel names that moved into the group. The names of the three classes are open.

**The three shapes, point 10 and point 12, as sent to the owner on 5 Dec 2026.** After the sixteenth
answer the author sent the draft above to the owner, together with a suggestion for point 12 and for
point 10. The owner answered with a question (see "The seventeenth answer" below).

*The shape.* The suggestion is the third shape. One part of it follows from a rule that the owner
agreed to on 3 Dec 2026 ("How a setting is passed"). A group contains the settings that every
function shares. An argument of one function or of a few is a plain value. The window is no setting
of every function, because a quantity over time must not set it. By this rule `window_size` is a
plain argument of the functions that cut windows, as it is in `block_mi` today. No rule covers where
the kind and the clock of a stream are written. The author named three costs of the third shape. The
group `processing` leaves the eight groups. The eleven names that the owner accepted for it change.
A signal has two forms: an array, or an object that describes a recording.

*Point 12.* `established/three_plain_mi.py` trains the three functions for plain MI on the same data
at one seed. `instantaneous_mi(x, y)` gives the estimate of `block_mi(x, y, window_size=1)`, with
the default settings and with a random split and an evaluation subset (1.067358 and 1.167862 bits).
`block_mi(x, y, window_size=10)` gives the estimate of `run` with the same window in `processing`
(1.124321 bits). `run(x, y)` gives 1.067358 bits with the default settings and 1.076309 bits with
the random split, because it reads its rows as rows without an order in time. The three functions
therefore compute one quantity. The window is its one choice. The suggestion is one function. `mi(x,
y)` takes the rows as given. `mi(x, y, window_size=1)` reads them as the samples of a recording and
is the instantaneous MI. `instantaneous_mi` and `block_mi` go. On 3 Dec 2026 the owner objected to
two spellings of one quantity, `mi(x, y, given=w)` beside `conditional_mi(x, y, w)`.

*Point 10.* The suggestion is to keep `transfer_entropy(x, y, history_window=5)`. A setting has one
name everywhere. The two signals are X and Y in the whole library. 14 settings outside
`nmi.Processing` end in `_x` or `_y` after the renaming. The result names the reverse direction
`te_yx` today and `estimate_yx` after the renaming. The log and the summary of today print `TE(X→Y)`
and `TE(Y→X)`. With `both_directions=True` each signal is the source and the target in turn.

**The seventeenth answer, 5 Dec 2026.** The owner answered the five questions of the author in two
parts. The first part reads "2 small. For the warning , would it name that if they want 3 layers
with same hidden size what to do? I think it should, done properly of course". The second part reads
"For the two big ones, what's the cleanest most consistent and yet easy to use and not confusing for
the user?"

*The warning.* The author read the first part as the agreement to step B-25 of Part 1 and executed
it (`plan/part1/fixes.md`). A call that sets a depth beside a list of widths warns for each of the
three pairs. The warning ends with the call for that many layers of one width.
`Model(hidden_dim=[32], n_layers=3)` gives "hidden_dim=[32] is a list, so the encoders of X and Y
have one hidden layer for each of its widths and do not read n_layers=3. For 3 hidden layers of
width 32, pass hidden_dim=32 and n_layers=3."

*The two names.* The answer does not mention `warn_window_start_spike_fraction_above` and
`start_pad_fraction`. Both names stay as they are. The owner has not confirmed them. Both follow the
rules of `names.md` ("Two names that the owner has not confirmed" there), so the author did not ask
again.

*The question on the large topic.* The author had asked three large questions: the shape, point 12
and point 10. The author read "the two big ones" as the large topic and answered all three.

*What the author measured for the answer.* Six readers without any context read and wrote calls in
one shape each (`established/shape_readers.md`). All six answered every reading question right and
wrote every call right, so the test does not separate the shapes by mistakes. The shortest right
calls for the six tasks have 1054 characters in the shape of today, 666 with the description in the
group and 572 with the description on the data. All four readers of the first two shapes named the
rule that an unset signal is read as X is read as a place where they had to guess. Three of them
wrote the second signal out. The two readers of the third shape asked whether `given=` takes an
object as `mi` does. The page did not show such a call. All six readers read `transfer_entropy(a, b,
history_window=5)` as the transfer from `a` to `b`. None was sure, because the page did not say the
direction.

*The answer of the author, as sent on 5 Dec 2026.* The answer has one suggestion for each question.

- *The shape.* The description travels with the signal (the third shape). A plain array needs no
  description. `window_size` and `step_size` are arguments of the function. The reasons follow the
  four words of the owner. The third shape is the shortest to write. In 82 of the 111 `Processing`
  objects of today the call sets only the window and the step (`established/processing_shape.py`).
  Such a call is `nmi.mi(x, y, window_size=10)` in the third shape. Each setting of a signal has one
  name, where the other two shapes need a field for each side. The window is a plain argument, as
  `history_window` is. The shape has none of the two rules that the readers had to guess. A
  description cannot stay on the wrong signal when two arguments change places.
- *What the third shape costs.* Two signals of one kind are each written out. In the second shape
  the second signal follows the first. In the code of today the settings of Y or W are a copy of X
  76 of 86 times. The shape also changes three decisions of the owner: the group `processing`
  leaves the eight groups, the channel names move to the signal, and the eleven names that the
  owner accepted for `nmi.Processing` on 4 Dec 2026 are replaced by the arguments of the three
  classes. The names `nmi.Spikes`, `nmi.Continuous` and `nmi.Categorical` are working names.
- *Point 12.* One function. `nmi.mi(x, y, window_size=1)` is the instantaneous MI. `nmi.mi(x, y,
  window_size=10)` is the block MI. `instantaneous_mi` and `block_mi` go. The reason is the
  measurement of `established/three_plain_mi.py`. The suggestion needs the window as an argument of
  `mi`. With the first or the second shape `block_mi` stays the short form of a call with a window.
- *Point 10.* `nmi.transfer_entropy(x, y, history_window=5)` stays and means the transfer from X
  to Y. The author applied the rule that a setting has one name everywhere. The two signals are X
  and Y in every function, so `source=` and `target=` would be second names for them. The
  docstring says the direction, because no reader was sure of it.

*What is open.* The owner has not decided the shape and point 12. Point 10 follows from a written
rule. The owner has not remarked on it. If the owner takes the third shape, three parts of this plan
change: the rule "How a setting is passed" and the decision that every function takes eight groups,
the names of `nmi.Processing` in `names.md`, and phase W with step A-02. The author then writes
where each setting of `nmi.Processing` goes and shows the list to the owner. The owner answered on 7
Dec 2026 (see "The eighteenth answer" below).

**The eighteenth answer, 7 Dec 2026.** The owner answered the two questions of the author and one
point that the author had not asked. The shape and point 12 are decided with it. The form of point
10 is open.

*The shape.* The owner wrote "Agree on C". The description of a signal travels with the signal.
`signals.md` says what follows from the decision and lists where each of the 29 settings of today
and each of the 4 new settings is written. The owner then asked what the object is: "to be clear,
this means that when we do nmi.Spikes(all stuff) this gives the processed form of data that goes to
the estimator and can be read, or it's just a constructor? it has to be consistent with the rest of
the library."

*The answer of the author on the object, as sent on 7 Dec 2026.* The object is a record. It contains
the data and the settings that say how to read them. It computes nothing when it is built. Three
facts give this answer. Every group of settings is a record today. One signal cannot know its rows,
because the rows depend on the window of the call and on the other signals of the call. The rows are
built in one place, the row plan of the call (principle 1). A user reads the prepared rows with
`create_dataset`, with the signals and the window of the estimate (`signals.md`, "What a described
signal is" and "How a user reads the prepared rows").

*Point 12.* The owner wrote "All are the same thing with window size as an option, agree". Plain MI
is one function, `mi`, with `window_size`. `instantaneous_mi` and `block_mi` go.

*Point 10.* The author had kept `transfer_entropy(x, y, ...)` by the rule that a setting has one
name everywhere. The owner answered with another decision: "i think we decided at some point that
when there's a confusion in the signal meaning we speceify it. for example, we opted to use given=w
instead of w only as it means different things. So, i'm fine if we specifiy directionality as well
in quantites that needs it. Let's see if this will work and its size." The owner means decision 3 of
3 Dec 2026. `given=` is a required keyword, so that the order of the arrays cannot be mixed up. The
two signals of a call are no settings, so the decision on `given=` covers this case better than the
rule on the name of a setting does.

*What the author established for point 10* (`established/named_direction.py`).

- Four functions need a direction, because their value changes when the two signals change places:
  `transfer_entropy`, `conditional_transfer_entropy`, `directed_information_rate` and
  `cross_predictive_information`. In each of them the past of the first signal stands against the
  present or the future of the second.
- `mi_rate` reads its two signals with two unequal windows and has no direction. Its setting
  `half_window_x` says which signal has the window on both sides.
- `mi` and `conditional_mi` take a lag. With a lag their value changes when the two signals change
  places. The sign of the lag carries this direction, so the call needs no name for it. A lag of 5
  for `(x, y)` and a lag of -5 for `(y, x)` read the same pairs of rows. `reference/USING.md` states
  the convention ("A positive lag compares X with the future of Y").
- The form with two required keywords binds every kind of call that the plan has decided, 18 calls
  in the script. 9 wrong calls stop with a message that shows the form to write.
- The tests, the tutorials and the pages contain 94 calls of these quantities, 63 of the four
  functions and 31 of `run(..., mode='transfer')`. All 94 pass their signals by position. 64 of them
  change in phase A without a named direction as well.
- None of the 94 calls sets a setting of `nmi.Model` or of `nmi.Training` with a side.
- Seven keys of a result carry the side of a signal after the renaming of phase N. 29 lines in 5
  files of the package print or describe a direction as X to Y.
- The code of today names the two roles already, in `te_spec(..., source='x', target='y')`
  (analysis/transfer.py:28).

*The form that the author suggested on 7 Dec 2026.*

```python
nmi.transfer_entropy(source=x, target=y, history_window=5)
nmi.conditional_transfer_entropy(source=x, target=y, given=w, history_window=5)
nmi.directed_information_rate(source=x, target=y, history_window=5)
nmi.cross_predictive_information(source=x, target=y, history_window=5)
nmi.transfer_entropy(source=x, target=y, history_window=5, both_directions=True)
nmi.transfer_entropy(spikes, history_window=5, pairwise=True)
```

- The two roles are required keywords, as `given=` is. `transfer_entropy(x, y, history_window=5)`
  stops with a message that shows the form to write.
- One recording with `pairwise` is passed alone, as the fourteenth answer decided. A pair of a list
  is written from its source channel to its target channel.
- `both_directions=True` adds the transfer from the target to the source.
- The seven keys of a result get the words of the call, so that a result does not name `x` and `y`
  where the call named `source` and `target`. The table gives the suggestion of the author. The
  names have had no blind reading.
- The 13 settings of `nmi.Model` and of `nmi.Training` with a side keep the endings `_x` and `_y`.
  The two endings name the two inputs of the network in every function. In the four functions the
  first input contains the pasts and the second input contains the future of the target. The
  docstring of each of the four says so.
- The engine keeps its roles X and Y. The public function maps the two names where the call enters.

| The key after the renaming of phase N | With the two roles |
|---|---|
| `estimate_yx` | `estimate_reverse` |
| `estimate_yx_raw` | `estimate_reverse_raw` |
| `error_amplification_yx` | `error_amplification_reverse` |
| `mi_xypast_yfuture` | `mi_both_pasts_target_future` |
| `mi_ypast_yfuture` | `mi_target_past_target_future` |
| `mi_yxpast_xfuture` | `mi_both_pasts_source_future` |
| `mi_xpast_xfuture` | `mi_source_past_source_future` |

The seven keys do not include the two keys of a pair in a pairwise result (`channel_x` and
`channel_y`). A pairwise result of a function with a direction is new in step A-03. Its keys are
named when that step is rewritten.

The author compared the form with one other. In it `source` and `target` are the names of the two
positional arguments, so `transfer_entropy(x, y, history_window=5)` still runs. The order can then
be mixed up in the short form. No decision of the owner supports this form. The author suggested the
required keywords.

*The question whether this clears all.* The owner asked "Does this clear all?". The author answered
that the answer clears the two large points, the shape and point 12. Two things of the form of the
library are open after it. They are the form of the direction and the four small suggestions of
`signals.md`. Two more things remain before the handover. The author rewrites the steps that this
answer changes. The two questions on how the implementation runs are open (item 2 of "What is open
at the handover"). The author asked both again in the same reply, with a suggestion for each. The
first suggestion is a push of the local commits to `dev` now, as a safety copy, and a second push
after the rewrite of the steps. The second suggestion is that an implementing session pushes after
every phase, because a new cloud session starts from what is on GitHub. The table of E-08 and the
choices of the release wait for the implementation, as the plan says.

*What is open.* The owner has not decided the form of the direction and has not checked the four
suggestions of `signals.md`. The owner has not answered the two questions on how the implementation
runs. `call_forms.py`, `names.md`, phase W and the steps A-02 and A-03 still describe the form
before this answer. The owner answered on 7 Dec 2026 (see "The nineteenth answer" below).

**The nineteenth answer, 7 Dec 2026.** The owner answered the five questions that ended the reply to
the eighteenth answer. Three points are decided with it. For one point the owner gave a rule on
messages. The owner asked one question back.

*What a described signal is.* The owner wrote "agree". `nmi.Spikes(...)` is a record, as
`nmi.Model(...)` is. A user reads the prepared rows with `nmi.data.create_dataset(...)`.

*The direction.* The owner wrote "yes" to form A. The four functions with a direction take their two
signals by the required keywords `source=` and `target=` (`established/named_direction.py`). Point
10 is decided.

*The four small suggestions of `signals.md`.* The owner wrote "all works, except something that i
might have not got about c". The names of the three classes, the reading of a plain array and what a
record shows are decided. Point c is the message for spike times that are passed without
`nmi.Spikes`. The owner gave a rule for it: "when we have the version of the library that is
implemented here, there should no be "history" in the sense that we don't have to correct a user
that does something the library does today and we'll put it in another form so the message warns
against that. messages/warnings should be for a fresh users (we don't have users now) that will be
using this for the first time. Does that make sense?"

*The rule on messages.* The finished library has no history. A message or a warning is written for a
person who uses the library for the first time. It says what the call received and what the library
needs, in the names of the finished library. No message refers to an earlier form of the library.
This is principle 5 of the plan since 7 Dec 2026. Phase N stated it for names before ("No old name
stays, and no message translates one").

*What the author established for the rule.*

- The package of today contains no message that refers to an earlier form. On 7 Dec 2026 the author
  searched the package, the tests and the pages for the words of such a message ("no longer",
  "deprecated", "renamed", "removed", "formerly", "legacy" and others) and read each hit. The 23
  hits in the package use the words in another sense, as in "the network no longer improves".
- Point c is a case of a first user. A person has spike times as a list with one array for each
  neuron and passes the list as a signal. The call must stop, because the library cannot read such a
  list as rows. Today a list of arrays with different lengths stops with an error of NumPy ("setting
  an array element with a sequence. The requested array has an inhomogeneous shape after 1
  dimensions"). A list of arrays with the same length is read as rows and stops with the message
  about rows that do not line up. The sentence of the author on the call of today described this
  state for the owner. It was no part of the message.
- One planned message referred to an earlier form. Step A-13 said under **Done when** that
  `nmi.mi(x, y, mode='lag')` stops with a message. The finished library has no argument `mode`, so
  the call stops as a call with any unknown argument does. The step says so since 7 Dec 2026.
- The other planned messages are cases of a first user. `nmi.mi(x, y, given=w)` names
  `conditional_mi`, because `given` is an argument of another function of the finished library. A
  group that receives a setting of another group names the group that has it (N-01). A function with
  a direction that receives its two signals by position says how they are passed.

*The form of point c that the author suggested on 7 Dec 2026.* A signal that is a list of
one-dimensional arrays stops the call. The message says what the call received and how spike times
are described. It names no earlier form.

```
nmi.mi(spike_times, position, window_size=0.1)

DataShapeError: `x` is a list of 5 arrays with different lengths, so it has no rows.
If each array contains the spike times of one neuron, pass nmi.Spikes(x, bin_size=...).
```

*The push.* The owner wrote "Push wait till after clearning #3 above". The commits stay local until
the owner says that point 3 is clear.

*The phases.* The owner asked "what are the phases?" before an answer to the question whether an
implementing session pushes after every phase. The author answered with the table of the ten phases
(`HANDOVER.md`, "The state of the plan").

*What is open.* The owner has not confirmed the form of point c. The question on the pushes of an
implementing session is open. The push of the planning waits for point 3. The owner answered on 7
Dec 2026 (see "The twentieth answer" below).

**The twentieth answer, 7 Dec 2026.** The owner answered the two questions that ended the reply to
the nineteenth answer and raised one point that the author had not asked. Both questions are decided
with it.

*The message for spike times.* The author had asked whether point 3 is clear with the message for
point c. The owner wrote "Yes". A signal that is a list of arrays with different lengths stops the
call with the message of the part above (A-15, item 10).

*A name in the wrong place.* The reply of the author had named a second message as a case of a first
user. In it a setting of `nmi.Evaluation` that is written in `nmi.Training` is told where it
belongs. The owner asked whether this is a rule of the library: "I'm not sure about "the setting
belongs to nmi.Evaluation" though, is this a thing that happens for all the inputs? ie if the user
input a wrong thing it says that doesn't exist, but if inputs a misplaced thing, does it say where
it belongs? if so, that would be great, if not, it shouldn't be specefic to one call. We push when
this is clear". The next part gives the answer of the author.

*The pushes of an implementing session.* The author had asked whether an implementing session pushes
after every phase or once at the end. The owner wrote "Yes, but more details will follow when we
discuss how the push here works as i need a couple of things extra and all of that." The
twenty-first answer gives the details. A session pushes after each phase.

**One answer for a name that a place does not have.** This part answers the question of the
twentieth answer. The owner confirmed its rule in the twenty-first answer.

*What the library does today* (`established/misplaced_name_today.py`). The script writes a name in
each kind of place where a call of today takes one. Each name exists in another place of the
library. None of the 8 answers names the place that has the name. Seven of the calls stop. Their
messages list the names of the place, or they name nothing. The eighth call runs and warns that a
config is ignored. A misspelled setting of a group gets the question "Did you mean 'embedding_dim'?"
from Python 3.13.

*What the plan said before.* Two rules of the plan answered a name in the wrong place, each for one
kind of place. A function named the function that takes an argument (the decision of 3 Dec 2026,
A-02). A group named the group that has a setting (N-01). No rule covered a setting of a signal, an
option of an estimator or a key of a sweep grid.

*The rule.* A call writes a name of the library in five kinds of place: an argument of a function, a
setting of a group or of a step, a setting of a signal, an option of an estimator and a key of a
sweep grid. One function of the package writes the message for all five. It reads the places from
the tables of the package. It has three cases.

1. Another place of the library has the name. The message says which place, with the form to write.
2. No place has the name, but a name of the library is close to it. The message asks whether that
   name was meant.
3. Neither. The message says that no part of the library has the name and where the names of the
   place are listed.

```
nmi.mi(x, y, embedding_dim=16)
TypeError: mi() takes no `embedding_dim`. It is a setting of nmi.Model(), as in
model=nmi.Model(embedding_dim=...).

nmi.mi(x, y, model=nmi.Model(embeding_dim=16))
TypeError: nmi.Model() has no setting `embeding_dim`. Did you mean `embedding_dim`?

nmi.mi(x, y, model=nmi.Model(backbone='resnet18'))
TypeError: nmi.Model() has no setting `backbone`. No other part of the library has it.
help(nmi.Model) lists the settings of nmi.Model().
```

A function with a conditional form names that form, as in "mi() takes no `given`.
nmi.conditional_mi() is the same quantity with `given`." A misspelled name whose right form belongs
to another place gets both answers, as in "mi() takes no `embeding_dim`. Did you mean
`embedding_dim`? It is a setting of nmi.Model(), as in model=nmi.Model(embedding_dim=...)."

*The test.* `test_one_rule` in `call_forms.py` writes each of 200 names of the library in each of 46
places: 14 functions, 12 classes, 6 estimators and 14 sweep grids. A name is written in a place that
does not have it in 6782 cases. In each case the message names every place that has the name. The
script also prints the messages of 40 wrong calls.

*The steps.* A-02 (item 4) writes the function for every place that exists then. A-15 registers the
three classes of a signal, N-01 the group `Evaluation` and N-05 the options of an estimator.

**The twenty-first answer, 7 Dec 2026.** The owner answered the two questions that ended the reply
to the twentieth answer and added a rule on line breaks.

*The rule on names.* The author had asked whether the rule is right with its three cases. The owner
wrote "Great". The rule is decided.

*The branches.* The author had asked which extra things the push needs. The owner answered: "Here's
what we'll do and the new session needs to do. The way i organized this library is that i do work in
dev, then i cherry pick it to main as the front facing library and the one that the docs compile
from and all of that. main has no plan, no joss paper stuff, no ideas, a clean changelog (as it has
now, compared to dev changelog which is an ongoing history that should be kept and added to so that
at any point in the developmenet if we ever need to check something we have histroy of it). So what
i want us to do now after finishing all the details and we're done with planning (part 2) and fixing
issues (part 1) is that we push to dev as we usually do, then do that cherry picking to make the
library correct on main (tell me what will you have and not have there before that push). Then for
the new session, we'll start working from dev, but we'll have a new branch, let's call it
streamlined or updated or whatever you suggest fits better (i don't want to be using versions yet,
as there's a chance that that updated version would be still v1.0 if i didn't end up submitting
things for the library on the current version) and all the development is done there. I'll be doing
that on a local session not a cloud, so i can run things there like tutorials and stuff when we get
to it. it can push after each phase is done." Four things follow.

1. *`dev`.* `dev` is the branch of the work. It contains the plan, the sources of the paper, the
   ideas file and the development record of the changelog. The planning is pushed to `dev` once,
   when its details are finished.
2. *`main`.* `main` is the branch that a user sees. The documentation site is built from it. It
   contains no plan, no sources of the paper and no ideas file. Its changelog is its header alone.
   After the push to `dev`, `main` gets the library as Part 1 left it. Before that update the author
   tells the owner what `main` will contain and what it will not contain. The update waits for the
   owner's go.
3. *The branch of the implementation.* The implementing session starts from `dev` on a new branch.
   The name of the branch contains no version, because the result may still be version 1.0. The
   owner named `streamlined` and `updated` and left the choice to the author. The author suggested
   `streamlined`. The owner confirmed the name in the twenty-second answer. All work of Part 2
   happens on that branch.
4. *The session.* The implementing session runs on the owner's machine and no longer in the cloud,
   so that it can run the tutorials. It pushes after each phase.

*What the author established for the branches.*

- `main` and `dev` have separate histories. The owner updates `main` with one commit each time. The
  commit contains the files of `dev` without the plan, the sources of the paper, the ideas file and
  the development record. Its title starts with "Update main from dev:". The last update is commit
  `069abf1` of 16 Nov 2026.
- The files that `main` does not have are `plan/`, `paper.md`, `paper.bib`, `IDEAS.md`, `CLAUDE.md`
  and `.github/workflows/draft-pdf.yml`. `CHANGELOG.md` of `main` has 7 lines.
- The author built the files that `main` would get from `dev` at commit `1b49b14`, the last commit
  that changed the package, the tests or the pages. Against `main` they change 35 files of the
  package, 26 test files and 5 reference pages. They add 2 test files and remove
  `neural_mi/data/views.py` with its test file. The tutorials, the documentation site and
  `README.md` are equal on the two branches. The fast part of the suite passed on these files with
  2799 passed tests and 12 skipped tests.
- `.github/workflows/tests.yml` runs the suite on a push to `main` or to `dev` and on a pull request
  to them. A push to another branch runs no test on GitHub. `docs.yml` builds the site on a push to
  `main`.

*The line breaks.* The owner wrote: "Another minor thing that i think should be a rule in the
rewriting in part 2 is that we don't have forced line breaks, ie, don't make the line whether it's
in md or tutorial breaks so that it looks nice in code, those compile, and we'll already have a
wrapper in the complier that can show this properly, but now when i read an md file it looks like
this and it doesn't look good. So no unneeded like breaks. this is for after not now." A text that
Part 2 writes has no forced line break inside a paragraph or a list item, in a Markdown file and in
a Markdown cell of a tutorial (rule 9 of "How to use this plan"). The files of this folder keep
their line breaks, because the owner gave the rule for the implementation ("this is for after not
now"). Every page of `reference/` and every tutorial has such breaks today
(`established/forced_line_breaks.py`).

*What was open after this answer.* The owner had not confirmed the name of the branch. The update of
`main` waited for the owner's go. Whether the new branch is added to the branches of `tests.yml` was
not decided. The twenty-second answer closed the three points.

**The twenty-second answer, 7 Dec 2026.** The owner gave the go for the update of `main`, confirmed
the name of the branch and agreed to five small points.

*What the author reported before the answer.* The planning was pushed to `dev` once, as 37 commits
that end with `e634f7e`. The four checks on GitHub passed for that commit. The whole suite gave 2829
passed tests and 4 skipped tests on Python 3.11 and on Python 3.12. With the oldest supported
packages it gave 2828 passed tests and 5 skipped tests. The report listed what `main` would contain
and what it would not contain, as "The twenty-first answer" gives it. It added two checks of the
files for `main`. The documentation site builds from them with the same 88 warnings that a build
from `main` of 16 Nov 2026 gives on the machine of the planning. 15 of the 129 files of the site
change: the five reference pages, the API page, eight pages that show source code and the search
index. No tutorial page changes. The tutorials were run at the commit of B-21, where all 85 code
cells ran (`plan/part1/README.md`). The four fixes after that commit, B-22 to B-25, are about a
network with a list of widths or without a hidden layer. A search of the code cells found no
tutorial that builds such a network. The tutorials were not run again after the four fixes.

*The questions and the answers.* The author asked four questions. The owner answered "1. yes 2. yes
3. yes 4. all fit."

1. *The go for `main`.* The author updated `main` on the same day with commit `892dfba`, "Update
   main from dev: the fixes from the review of the whole library". The commit changes 66 files, adds
   2 and removes 2. `main` has 195 files after it, as before. Each file of `neural_mi/`, `tests/`,
   `reference/`, `tutorials/` and `docs/` equals the file of `dev` at `e634f7e`. The changelog of
   `main` is its header of 7 lines. GitHub started no test run for the commit. The run that deploys
   the documentation site was created 3.5 minutes after the push and ended with `startup_failure`
   before a job ran. The session of the planning may not start a workflow run, so the author asked
   the owner to start the deployment again on GitHub. Until then the site shows the pages of 16 Nov
   2026. The package and the tests of the commit are the files that passed on GitHub for `e634f7e`
   of `dev`.
2. *The name of the branch.* The branch of the implementation is `streamlined`. The author had
   compared the name with `updated`, `refactor` and `part2`. `updated` does not say which update is
   meant. `refactor` leaves out that Part 2 also changes the public calls, the names and some
   numbers. `part2` means nothing once `plan/` is removed.
3. *The answers in the handover.* The author wrote the answers into `HANDOVER.md` and into this file
   and pushed `dev` once more. The commit changes files of `plan/` only.
4. *The five small points.* The owner agreed to the suggestion of each.
   - The implementing session adds the branch to the branches of `.github/workflows/tests.yml` in
     its first commit. Each push of the branch then runs the suite on GitHub, on Python 3.11 and
     3.12 and with the oldest supported packages. The repository is public.
   - `CLAUDE.md` is no file of `main`. The owner had named the plan, the paper, the ideas file and
     the changelog.
   - The commit on `main` has the title above. Its author is "Claude", as for the commits of the
     planning on `dev`. The earlier updates of `main` show the name of the owner.
   - A docstring and a comment of a Python file keep the line length of the code (rule 9 of "How to
     use this plan").
   - Seven details of the plan are details of the author. The implementing session uses them as
     written and shows them to the owner in the report of their phase. `HANDOVER.md` lists them. The
     owner agreed to this way. The details themselves are not confirmed.

## What Part 1 left to this plan

Part 1 handed over six things (`plan/part1/README.md`). Each one has a home here.

| Left by Part 1 | Its home in this plan |
|---|---|
| The copies that Part 1 made agree: the engines of the modes, the two ladders and the two builders of windows | E-01 to E-07, W-02 and W-03 |
| The public names that nothing uses: `set_verbose`, `plot_cross_correlation` and `analyze_mi_heatmap` | X-08 and X-09 |
| The rule for messages | X-09 |
| The set of settings "given by the caller" that also contains 16 defaults | E-12 |
| The rule that a window contains recorded samples only, the clock checks of the sampled streams, and a message for a time vector that is given without a processor | W-13 to W-16. A-15 makes the time stamps an argument of a described signal, so a time vector cannot be given without a description |
| The `device` argument of the datasets, the `window_manager` argument of the temporal datasets, and `Estimator.to_base_params` | L-02 and W-04, W-03, E-12 |

## About this plan

This folder contains the plan to consolidate the `neural_mi` package before its first public
release. The library was built in steps, and several steps left a second copy of code that already
existed. A fix made in one copy is then missing from the other, and most of the wrong behaviours
that Part 1 fixed arose this way. The plan removes the copies so that each concept of the library is
defined in one place. The public API gets the form that the owner decided on 3, 4 and 7 Dec 2026.

The plan was written against commit `39f42d1` of `dev`. Its line numbers were brought to commit
`b712070`, the code after Part 1, on 3 Dec 2026. The last four fixes of Part 1 (B-22 to B-25) came
after that commit. They moved lines in `neural_mi/run.py`, `neural_mi/utils.py`,
`neural_mi/models/embeddings.py` and `reference/MESSAGES.md`. On 7 Dec 2026 the line numbers of
these four files were brought to commit `1b49b14`, the code after the four fixes. The numbers drift
once the first steps are merged, so find each symbol by its name.

## How to use this plan

The plan has eleven phases in five files. Work through them in this order.

| File | Phases |
|---|---|
| `1_safety_fixes_deletions.md` | S: the safety net. B: wrong behaviours fixed on their own. X: code that nothing reaches. |
| `2_moves_registries.md` | L: moves that put each module in its layer. R: one table for each kind of name. |
| `3_engine.md` | E: one path from a call to its result. |
| `4_data_training.md` | W: one window grid and the data layer. T: the trainer and the task. |
| `5_api_pages_release.md` | A: the public API. N: the names. P: the pages, the packaging and the release. |

The folder `plan/evidence/` contains what the plan was built from: six audits of the package, a second
pass that ran code to confirm or refute 35 of their claims, the scripts of that pass, and three
tables that scripts produced. `plan/evidence/README.md` lists them. Read an audit when a step cites a
fault and you want its full context.

Every step has the same fields. **Why** gives the problem and the evidence. **Change** lists the
edits. **Tests** names the tests to add and the test files that must follow. **Pages** names the
reference pages that must follow, when there are any. **Numbers** appears only when the step
changes a number that a user sees. **Done when** gives checks that pass or fail.

These rules apply to every step.

1. One step is one commit on the branch of the implementation (`HANDOVER.md`, "Set-up"). A step with
   lettered parts is one commit per part.
2. Before each commit, run `python -m pytest -m "not slow"`. From S-02 and S-03 on, this run
   contains the characterisation check and the layer test. Run the full suite at the end of each
   phase.
3. A step changes no number unless it has a **Numbers** field. A step that has one regenerates the
   snapshot of S-02 in the same commit. Its commit message lists the cases that changed.
4. The pages follow the code in the same commit. `tests/test_docs_drift.py` compares
   `reference/PARAMETERS.md` with the schemas, the headings of `reference/MESSAGES.md` with the
   texts of the warnings, every name in backticks in `reference/*.md` with the code, and the
   list of test files in `reference/TESTING.md` with `tests/`.
5. A step that moves or renames a symbol updates the tests that import it in the same commit. It
   leaves no alias under the old name, because nothing has been published.
6. Read the code that a step names before you edit it. Where a step says "establish first", write
   what you found in the commit message.
7. Do not run a notebook before P-13. The notebooks store their outputs, and P-13 runs them all
   once. A step that changes what a cell uses edits the source of that cell, so that the searches
   of its **Done when** find nothing. The stored output of an edited cell is stale until P-13.
8. A step that changes the library adds an entry to the top of the development record of
   `CHANGELOG.md` in the same commit (P-01, item 1). The owner decided on 4 Dec 2026, in the
   fourteenth answer, that the changelog contains the history of every change.
9. A text that a step writes has no forced line break. A paragraph or a list item is one line, in a
   Markdown file and in a Markdown cell of a tutorial. The program that shows the file wraps the
   line. A step that edits a paragraph of a page joins the lines of that paragraph. P-13 joins the
   paragraphs that no step has edited. The owner named Markdown files and tutorials. A docstring and
   a comment of a Python file keep the line length of the code. The author read the rule in this
   way. The owner confirmed the reading in the twenty-second answer. The files of this folder keep
   their line breaks. The owner decided the rule on 7 Dec 2026, in the twenty-first answer.

## The principles that every step follows

Five principles decide the small choices that the steps leave open.

1. **One home.** Each concept is defined in one place, and every other place reads it from there.
2. **Refuse only what cannot be done.** The library refuses a call only when it cannot give it
   a meaningful answer, and the message gives the reason. One table marks every combination
   that is refused. The library never refuses a call because the call is expensive or unwise.
   It announces the cost, warns, and runs.
3. **A setting that is accepted is read.** A setting that the chosen path does not read produces
   a warning that names it.
4. **A message informs and a warning asks for attention.** What the library is doing goes to the
   logger, and one switch controls how much of it is shown. Anything that may change how a result
   should be read is a Python warning, whatever the level of the logger.
5. **A message is written for a first user.** The finished library has no history. A message or a
   warning is written for a person who uses the library for the first time. It says what the call
   received and what the library needs, in the names of the finished library. No message refers to
   an earlier form of the library. The owner decided this on 7 Dec 2026 ("The nineteenth answer").

## The model behind the library

Every quantity that the library estimates is `I(A; B | C)`. A and B are the two groups of
variables whose shared information is measured, and C is an optional group that is conditioned
out. A quantity without a C is one estimate, made by one trained network. A quantity with a C is
the difference of two estimates, `I(A,C; B) - I(C; B)`. Interaction information is the only
quantity with three estimates, `I(A,C; B) - I(A; B) - I(C; B)`. We call each estimate a *term*.
All the terms of one quantity must be trained and evaluated on the same rows, with the same split
and the same seed.

A call to the library makes three independent choices, and each choice is one argument.

- **The quantity** says what A, B and C are. They are chosen signals when each row is one
  snapshot, such as an image, a trial or a window that a processor cut. They are chosen times
  when each row is one placement along a recording and A, B and C are streams at offsets around
  the present. The two cases differ only in how a row is built.
- **The analysis** says what is done with the estimator. It makes one estimate, or one for each
  lag, for each pair of channels, for each embedding dimension, or for each level of jitter in
  spike times. The argument `mode` names the analysis.
- **The modifiers** say how the analysis is repeated and checked. A grid of settings repeats it
  for each configuration. The rigorous correction replaces each fit by a ladder of fits on
  subsamples of the rows (55 by default) and extrapolates to infinite data. The permutation test
  builds a null distribution by running the analysis again on data in which A is moved in time.

Today the argument `mode` mixes the first two choices. `mode='conditional'`, `'interaction'` and
`'transfer'` name quantities. `mode='lag'`, `'pairwise'`, `'dimensionality'` and `'precision'`
name analyses. `mode='sweep'` and `mode='rigorous'` name modifiers. The plan separates them, so
that any quantity can be combined with any analysis and any modifier for which the combination
has a meaning.

## What the code looks like at the end

The library has one base function, the entry of the engine. It is the `run()` of today, and it
is public until A-13. Every public function, such as `mi` or `transfer_entropy`, builds a
quantity and calls it. One call follows one path.

1. The entry resolves its arguments into one call record. The record contains the quantity, the
   analysis, the settings with the set of keys that the caller set, the settings of the
   modifiers and the grid.
2. The engine runs one preparation for each value of a setting that changes the rows. A
   preparation builds one row plan. It takes the rows as given, lets the processors cut windows,
   or builds the rows by offset, as the quantity asks. It then checks the data.
3. The procedure of the analysis asks for estimates. One function trains every term of a repeat
   on the plan's rows, and one function combines the terms.
4. When the call asks for the rigorous correction, the same function is called on each chunk of
   the ladder, and one function fits each ladder.
5. Every list of tasks runs through one runner. No other code chooses the device or opens a pool
   of workers.
6. One module builds the tables of the result. The result records how it is shown, so the
   `Results` class and the figures need nothing from the analysis package.

Each concept has one home.

| Concept | Its home at the end | Where it is written today |
|---|---|---|
| The rows of a call | `data/plan.py`, `RowPlan` | five branches in `run._run_flat`, four forms of data in `analysis/task.py`, a second builder of windows in `data/handler.py` |
| A duration as a number of samples | `data/grid.py` | nine expressions that follow three rules (see W-01) |
| Rows by offset | `data/offsets.py` | `utils.build_offset_arrays`, `analysis/offsets.py`, `modes._prepare_transfer`, `quantities._by_offsets` |
| What a quantity is | `analysis/quantity.py`, one registry | `MODES[...].terms`, `conditional.py`, `interaction.py`, `transfer.py`, the `_spec_*` functions and the wrappers of `quantities.py`, `preprocessing.RATE_QUANTITIES` |
| Training the terms of a repeat | `analysis/estimate.py` | `_joint_marginal_difference`, `_train_single_term`, three `run_*` functions |
| Running a list of tasks | `analysis/runner.py` | five loops, two direct calls of a private method, `parallel.dispatch_tasks` |
| The ladder and its fit | `analysis/ladder.py` | `AnalysisWorkflow`, `run_rigorous_scalar_analysis`, two copies of the fit |
| A grid over a setting that changes the rows | `engine.py` | `run._run_preparation_grid`, `quantities._named_run`, a recursion in `quantities._by_offsets` |
| What can be combined with what | one table beside `MODES` | fields of `Mode`, checks in `run.py`, refusals inside the wrappers |
| The settings of a call | `engine.py`, the call record | config exporters with five names, the 80 arguments of `_run_flat`, `_inject`, a namespace of 40 fields |
| A default value | the schemas in `defaults.py` and `MODES[mode].settings` | literals in the signatures of `_run_flat` and of the analysis functions |
| The names a user can pass | one registry for each kind | encoders in six places, estimators in three tables and nine branches |
| How a result is shown | recorded in the `Results` object | fields of `MODES` that import private functions of `results.py` |
| The conversion between nats and bits | `units.py` | five places |

Each layer imports only from the layers below it, and S-03 adds the test that enforces this.

| Layer | Modules |
|---|---|
| 0 Foundations | `exceptions`, `messages`, `seeds`, `units`, `devices`, `defaults`, `config`, `parallel` |
| 1 Containers and data | `results`, `preprocessing`, `data/` |
| 2 Learning core | `estimators/`, `models/`, `training/` |
| 3 Estimation | `analysis/`: `task`, `runner`, `quantity`, `estimate`, `ladder`, `permutation`, `assemble`, `grid` |
| 4 Analyses | `analysis/`: `modes`, `lag`, `pairwise`, `dimensionality`, `precision` |
| 5 Engine | `validation`, `engine` |
| 6 Front | `quantities`, `visualize/`, `generators/` |

The package tree at the end is this one.

```
neural_mi/
  __init__.py        the public names
  quantities.py      the fourteen public functions, each a wrapper around the engine
  engine.py          the entry, the call record, the preparation loop, the path from a plan to a result
  validation.py      the checks of settings
  config.py          the setting classes
  defaults.py        the schemas
  results.py         the Results container and its summary
  transforms.py      the transforms (`preprocessing.py` until N-07)
  messages.py  repeats.py  exceptions.py  seeds.py  units.py  devices.py  parallel.py
  analysis/
    modes.py         the declaration of every analysis, and the table of what can be combined
    quantity.py      the registry of quantities, their terms, and how terms combine
    estimate.py      the terms of a repeat, trained on one plan
    runner.py        the one runner of tasks, with the choice of device
    task.py          one network on the rows of one term
    ladder.py        the rigorous ladder and its fit
    permutation.py  assemble.py  grid.py
    lag.py  pairwise.py  dimensionality.py  precision.py
  data/
    arrays.py  grid.py  rows.py  offsets.py  plan.py  dataset.py  check.py  streams.py
    corruption.py  shifters.py  create.py
    processors/      continuous.py  spikes.py  binned.py  categorical.py
  models/            embeddings.py  critics.py  decoders.py  factory.py  io.py
  training/          trainer.py  split.py  epochs.py  optim.py  spectrum.py  augmentations.py
  estimators/        __init__.py (the registry)  bounds.py  ksg.py  gaussian.py
  visualize/         plot.py  animate.py  figures.py
  generators/
```

## The public API at the end

**Where this section stands on 4 Dec 2026.** The owner has decided the frame. Each quantity is a
function of its own with the arguments that it allows, and `run` leaves the public surface. The
functions keep their full names. A conditional quantity is a function of its own that takes
`given=`. An argument that a function does not take stops the call with a message that names the
function that takes it. `mode` goes, together with the classes `Lag`, `Pairwise`, `Dimensionality`
and `Precision`. `lag` and `pairwise` are arguments, and `dimensionality` and `precision` are
functions. The owner has also agreed to the rule for how a setting is passed ("How a setting is
passed" below). The owner accepted the rules of a name on 4 Dec 2026, and then every name,
four moves between groups and an eighth shared group, `nmi.Evaluation` (`names.md`). The last
answer of that day decided how an encoder is chosen, loaded and frozen (step A-11). The parts of
this section follow the order of the discussion,
so the earlier parts describe forms that are set aside. The steps of phase A describe the
decided form since 4 Dec 2026. The engine of phase E depends on the public form in one place: a
list of lags is a key of the grid (E-10).

**What 7 Dec 2026 changed in this section.** The owner decided four more things of the form (the
eighteenth to the twenty-first answer). A signal is a plain array or a record, as in
`nmi.Spikes(spike_times, bin_size=0.01)`. The group `nmi.Processing` goes, so a function takes seven
groups. The window is an argument of the five functions that cut windows. Plain MI is one function,
so the library has fourteen public functions that estimate. The four functions with a direction take
their two signals as `source=` and `target=`. One rule answers a name that a place does not have.
The parts below that were written before 7 Dec 2026 describe the form of their day. The steps of
phase A and `call_forms.py` describe the form of 7 Dec 2026.

**How the discussion started.** The owner rejected the form at the end of this section on 18
November 2026. A third positional argument hides that the conditioning signal has a role of its
own, and the argument `quantity=` treats conditional MI in one way and every other quantity in
another.

**The three forms on the table.** In all three, plain MI is `nmi.run(x, y)`, the argument `mode`
names the analysis, and `sweep_grid`, `rigorous` and `permutation` are keywords of every call.
No call takes `quantity=`. The forms differ in how a call asks for a quantity other than plain
MI. The author presented forms A and B to the owner on 3 Dec 2026. The owner asked for a wider
look, and a panel of that day added form C and ranked all three (see below).

Form A is a keyword on `run`. The keyword `given=` passes the signal to condition on.

```python
nmi.run(x, y, given=w)                                  # I(X; Y | W)
nmi.run(x, y, given=w, mode='lag', lag=nmi.Lag(...))
nmi.transfer_entropy(x, y, history_window=5)
nmi.transfer_entropy(x, y, history_window=5, given=w)   # conditional transfer entropy
```

Form B is a function for each quantity. A function whose name starts with `conditional_` takes
`given=`, and no other function does.

```python
nmi.conditional_mi(x, y, given=w)
nmi.conditional_mi(x, y, given=w, mode='lag', lag=nmi.Lag(...))
nmi.transfer_entropy(x, y, history_window=5)
nmi.conditional_transfer_entropy(x, y, given=w, history_window=5)
```

Form C is a quantity object. The first argument of `run` is two arrays for plain MI, or an object
that says what is measured.

```python
nmi.run(nmi.I(x, y, given=w))
nmi.run(nmi.I(x, y, given=w), mode='lag', lag=nmi.Lag(...))
nmi.run(nmi.TE(x, y, history_window=5))
nmi.run(nmi.TE(x, y, history_window=5, given=w))
```

| | The rule that a user learns | What it costs |
|---|---|---|
| A | `run` is MI, and `given=` conditions it | The quantity is said in two places, the name of the function and a keyword. `given=` exists on two functions only. It means W at the same time in `run` and the past of W in `transfer_entropy` |
| B | The function says what is measured | One more function for each conditional quantity. `run` is the one function that is not named after its quantity |
| C | The first argument of `run` says what is measured | Every call except plain MI gets longer. The twelve named functions become classes. Their 208 call sites change. An object with one recording, such as `nmi.TE(x, history_window=5)`, is complete only together with `mode='pairwise'` |

In forms A and B, `interaction_information(x, y, w)` keeps its three positional signals, because
their roles are equal. In all three forms the modes `conditional`, `interaction`, `transfer`,
`sweep` and `rigorous` go, with the config classes `Conditional`, `Interaction` and `Transfer`.
Form A also removes the function `conditional_transfer_entropy`. Form B adds the function
`conditional_mi`, so the two forms differ by two public names.

**What other libraries do.** NPEET has `mi(x, y, z=None)` and marks its separate `cmi` as a legacy
function. ennemi has `estimate_mi(y, x, cond=...)`, and PyInform has
`transfer_entropy(source, target, k, condition=None)`. Frites has one method
`estimate(x, y, z=None)` for MI and conditional MI. These four follow form A. IDTxl has one
estimator class for MI and one for conditional MI, and JIDT has one calculator class for each
quantity. These two follow form B. infomeasure has forms A and B at once. Its
`mutual_information(x, y, cond=w)` takes the keyword. Its `conditional_mutual_information` only
checks that `cond` is given and then calls the first. infomeasure 0.6.3 and Frites 0.4.6 were
read from the source of their packages, because their pages could not be reached.

**The panel of 3 Dec 2026.** Three agents each designed a form without seeing any candidate, one
as a newcomer, one as an information theorist and one as a maintainer. Three more agents then
tried to break nine candidates and ranked them, one for misuse, one for the integrity of the
rule and one against the statements of the owner. Each agent wrote one report from a brief and
read no file. The brief and the reports are in the transcript of the session, and what matters
of them is here.

- The three designers arrived at three different forms. The newcomer wrote form A, and the
  theorist wrote form C. The maintainer wrote form B for conditional MI, with `run` renamed to
  `mi`. No form wins on logic alone.
- No critic put form A among its first four of nine. The common objection is that `given=` turns
  `run` into another quantity, and that this is a milder case of what the owner called weird
  about `quantity=`.
- Two critics put the candidates of form B first. The third, who judged the integrity of the
  rule, put form C first, because a new quantity is then one new class and no function is doubled
  for a conditional variant.
- Every critic put the same two candidates last. One offers forms A and B together, so that a
  conditional quantity has two spellings. The other turns each analysis into a function, as in
  `nmi.lag(x, y, lag_range=...)`, and so reverses the decision that `mode` names the analysis.
- All three critics ranked form B higher without `run`, as `nmi.mi(x, y)` or
  `nmi.mutual_information(x, y)`. The rename touches 534 call sites of `nmi.run`.

**What the author recommends.** Form B. This replaces the earlier recommendation of form A. Form
B completes what the library does today. Eleven quantities have a function, and conditional MI is
the one quantity that has a mode and no function. The quantity is then said in one place. The
earlier reason for form A was a smaller number of names, and the difference is two names. The
author first advised to keep the name `run`. The owner then asked for a test of the form without
it, and the next block gives that test.

**The direction of the owner on 3 Dec 2026 and the test of it.** The owner found form C clunky and
set it aside. The owner no longer sees a use for one entry called `run`, because it mixes things
together. The form to test is this: every quantity is a named function, plain MI is `nmi.mi`,
and every function takes `mode`, `sweep_grid`, `rigorous` and `permutation`. This is form B
without `run`. All three critics of the panel ranked it above form B with `run`.

```python
# The function says what is measured.
nmi.mi(x, y)                                                         # I(X; Y)
nmi.conditional_mi(x, y, given=w)                                    # I(X; Y | W)
nmi.interaction_information(x, y, w)                                 # three equal roles
nmi.transfer_entropy(x, y, history_window=5)                         # from x to y
nmi.conditional_transfer_entropy(x, y, given=w, history_window=5)
nmi.active_information_storage(x, history_window=5)
nmi.predictive_information(x, history_window=5)

# `mode` says which analysis runs.
nmi.mi(x, y, mode='lag', lag=nmi.Lag(lag_range=range(-10, 11)))
nmi.mi(x, mode='pairwise')
nmi.mi(x, y, mode='dimensionality')
nmi.conditional_mi(x, y, given=w, mode='lag', lag=nmi.Lag(lag_range=range(-10, 11)))
nmi.transfer_entropy(x, history_window=5, mode='pairwise')

# The checks are keywords of every function.
nmi.mi(x, y, rigorous=True, permutation=True)
nmi.mi(x, y, sweep_grid={'window_size': [0.1, 0.5, 1.0]})
nmi.transfer_entropy(x, y, history_window=5, bidirectional=True, rigorous=True)
```

The owner asked how a conditional quantity is written: as a function of its own, as the option
`given=` of the plain function, or as both. The answer of the author is a function of its own
that takes `given=` as a required keyword. The plain functions take no `given=`.

1. The library has two conditional quantities, conditional MI and conditional transfer entropy.
   For most of the other quantities, "given W" has more than one meaning, because W can enter
   through its past, at the present or through both. An option on every function would promise
   what the library does not define. A user who needs such a quantity states the offsets of W
   with `custom_quantity(data, spec)`, the `offset_quantity` of today.
2. With functions of their own, the list of the functions is the list of what the library
   measures. `given=` appears in the functions whose name starts with `conditional_`, and in no
   other.
3. `given=` stays a required keyword in them. The call then reads as the formula, and the order
   of three arrays cannot be mixed up. This is the objection of the owner to `run(x, y, w)`.
4. Both spellings together are the redundancy that the owner wants to avoid. Every critic of the
   panel ranked that candidate last or second to last.
5. The names carry the link between a quantity and its conditional form, as in `mi` and
   `conditional_mi`. The page of each plain function names its conditional form.

The owner also asked whether the names should shrink. The author would keep the full names, with
`mi` as the one short word. The full names are the terms of the literature, and a reader needs no
glossary for them. `mi` is already part of `instantaneous_mi`, `block_mi` and `mi_rate`, and it
is the name of the library. Short names would read as `nmi.te`, `nmi.cte`, `nmi.ais`, `nmi.pi`
and `nmi.ii`. infomeasure exports both the full names and such short aliases, and aliases are a
second spelling.

The test showed two things that need a word in the pages, and one cost.

1. Plain MI then has three functions: `mi`, `instantaneous_mi` and `block_mi`. Their docstrings
   say that they measure the same quantity and differ in how the rows are built. The name `run`
   hid this. It is point 12 of the list above.
2. `nmi.mi(x, mode='dimensionality')` is the MI between two halves of X for each embedding
   dimension. The call is exact, and a reader may still expect a second array.
3. `nmi.run` is written at 534 call sites. The rename is mechanical.

**The answer of the owner on 3 Dec 2026.** The owner decided five things.

1. Each quantity is a function of its own, with the arguments that it allows.
2. The functions keep their full names.
3. A conditional quantity is a function of its own and takes `given=`.
4. An argument that is passed to the wrong function stops the call, and the message names the
   right function.
5. A call that trains many networks warns and runs. Item 7 of E-08 plans this message.

The owner also asked for two things. The first is a check that every argument reads in plain
language. The second is a second look at `mode`: how many analyses remain, whether an option for
them is worth having, and whether `mode='lag'` together with `lag=nmi.Lag(...)` is still needed.
The owner wants neither a long list of checks in every call nor a construct that is hardly used.
The owner pushes once, when the planning is over.

**`mode` and the classes of the analyses.** The owner agreed to this part on 3 Dec 2026 (see the
second answer below). After the steps that are planned already, five analyses remain: `estimate`, `lag`, `pairwise`,
`dimensionality` and `precision`. They are of two kinds.

- `estimate`, `lag` and `pairwise` are one procedure. It estimates the quantity once, at each lag
  of a list, or for each pair of channels of a list. `analysis/lag.py` shifts the data and runs
  one independent estimate at each lag.
- `dimensionality` and `precision` measure something else. The first reports a number of
  dimensions and the second reports a scale. Both work on plain MI only, and both refuse the
  rigorous correction and the permutation test, today and in the table of E-08.

An option `mode` would have five values. Three of them are one procedure, and the other two fit
one quantity of fourteen. The author recommends that `mode` goes, together with the four classes
`Lag`, `Pairwise`, `Dimensionality` and `Precision`.

1. `lag` is an argument of a quantity of two signals. Its default 0 is no shift. A number
   estimates the quantity at that lag, and a list estimates it at every lag of the list. A-05 and
   E-10 already apply this rule to a window, where a list in an argument is a key of the grid.
2. `pairwise` is an argument of the same functions. `True` takes every pair of channels, and a
   list of pairs takes those pairs.
3. `dimensionality` and `precision` are functions of their own. Their settings are their
   arguments.

```python
nmi.run(x, y, mode='lag', lag=nmi.Lag(lag_range=range(-10, 11)))    # today
nmi.mi(x, y, mode='lag', lag=nmi.Lag(lag_range=range(-10, 11)))     # the form of the test above
nmi.mi(x, y, lag=range(-10, 11))                                    # without `mode`
```

One sentence then says where a setting goes. A setting that belongs to one function is an
argument of that function, and a group of settings that every function shares is an object, such
as `Model`, `Training`, `Split`, `Processing`, `Rigorous` and `Permutation`. `rigorous` and
`permutation` keep the form of A-01 and A-04, `True` for the defaults and an object for the
details. Every quantity takes them. Their eight and four settings would otherwise be arguments
of every function.

No argument has to be checked against a mode. The defaults of `lag` and `pairwise` have a meaning in
every call of a function that lists them. A function that cannot take an argument does not list it,
and Python refuses the call. One rule writes the message from the signatures and names the functions
that take the argument. Two rules between two arguments are left. The second signal may be left out
only with `pairwise`. A call writes its step in one way, as `step_size` or as `step_fraction`
(W-12). Today `run()` takes eight configs of a mode and warns when one of them belongs to another
mode, and 33 lines of `run.py` read the mode or its record.

The classes carry little. The table counts the calls that a parser reads in the tests, the
tutorials and the pages.

| Class | Fields | What the calls set |
|---|---|---|
| `Lag` | `lag_range`, `equalize_n` | 21 uses. Each one sets `lag_range` only |
| `Pairwise` | `pairs` | no use. `mode='pairwise'` runs 16 times without it |
| `Dimensionality` | 18 fields | 13 uses that set 7 of the fields |
| `Precision` | 5 fields | 12 uses. Each one sets `tau_grid` |

`plan/part2/call_forms.py` contains the signatures of the fourteen functions, 47 example calls, and
a test of the form against the calls of today. The numbers of this paragraph are those of 7 Dec
2026. The test reads 463 calls of `nmi.run` and 165 calls of the named functions. Each of the 570
calls that it writes in the new form fits its signature. Six more calls are tests that expect an
error today, so a signature refuses them: a missing third signal, a missing `history_window`, two
unknown arguments, and two requests of the permutation test with the dimensionality analysis. The
remaining 52 pass the mode, the data or the config through a variable that a parser cannot read. One
limit applies. Of the calls that fit, 73 pass more keywords in a dict that the parser cannot read,
and the test did not see those keywords.

The plan changes in these places.

1. The groups of settings go from fifteen classes to nine. `Transfer`, `Conditional` and
   `Interaction` go by A-02, the four classes above go by A-03 and A-12, and `Permutation` comes by
   A-04. `Evaluation` is the tenth since 4 Dec 2026 (N-01). On 7 Dec 2026 `Processing` went and the
   three classes of a signal came (A-15). The library then has twelve classes: seven groups, two
   steps and three signals.
2. The public functions are fourteen quantities, `dimensionality` and `coding_precision`. Since 7
   Dec 2026 the quantities are twelve, because `instantaneous_mi` and `block_mi` go (A-15).
3. The table of E-08 becomes the signatures. Its entries that are marked "check" decide which
   functions list `lag` and `pairwise`. The sketch lists them for `mi`, `conditional_mi`,
   `transfer_entropy` and `conditional_transfer_entropy`. Today both work for plain MI only.
4. A result records no mode. Its figure follows the keys of its grid: a curve for a list of lags
   and a matrix for pairs of channels (E-11, A-07).
5. A-01 to A-04 are rewritten for this form, and A-12 and A-13 are new (4 Dec 2026). E-08 to
   E-12 and E-14 carry a paragraph **After the decided form**. A-06 needed no change.

Four details were open in this form when the owner decided it.

1. `Lag(equalize_n=True)` cuts every lag to the same number of samples. No test and no tutorial
   sets it, and two reference pages describe it. The author would make it one setting of every
   sweep that changes the number of rows, because a sweep of a window has the same need.
2. For a directed quantity such as transfer entropy, `pairwise` needs both orders of a pair.
   Today it estimates each pair of plain MI once and mirrors the matrix.
3. `dimensionality` has 18 settings today and 17 after A-12. Six of them tune the two choices
   that the function makes alone, its default grid and its reference fit. Point 13 decided their
   names. Whether the six are arguments of the function or a group of their own is open, and
   until then they are arguments (A-12).
4. The two new functions carry the names of the modes of today. `precision` rounds or jitters
   the values of a stream, and for a spike stream the values are spike times.

The thirteenth answer of 4 Dec 2026 decided the details 1 and 3. The cut becomes a setting of every
sweep that changes the number of rows. The six numbers become a group of their own. Detail 4 was
settled on 4 Dec 2026, when `precision` became `coding_precision`. The fourteenth answer decided
detail 2 (answer A of "Two directions and `pairwise`") and the name `equalize_rows` for the cut of
detail 1. It opened detail 3 again, because the owner rejected the name of the group and asked for
the organisation of the settings to be thought through (see "The settings of `nmi.dimensionality`").
The sixteenth answer (5 Dec 2026) decided detail 3. The six numbers are constants of the module, so
`dimensionality` has 11 settings.

**The second answer of the owner on 3 Dec 2026.** The owner agreed to three things.

1. `mode` goes. `lag` and `pairwise` are arguments, and `dimensionality` and `precision` are
   functions of their own. The classes `Lag`, `Pairwise`, `Dimensionality` and `Precision` go.
2. The full calls of `call_forms.py` read well, and a window is always written by name.
3. All names are checked together, with a suggestion for each one (point 13, `names.md`).

The owner also asked four questions.

1. In a full call most arguments read `nmi.Something(...)`, while `estimator` is a string, and
   `rigorous` and `permutation` are `True` in one call and an object in another. The owner asked
   whether one thing can be passed in two ways, and wants one rule: either one way everywhere, or
   a switch with a careful form wherever a switch makes sense. The rule should also cover `lag`
   and `pairwise`.
2. Transfer entropy is a quantity of two signals. The owner asked whether one signal with
   `pairwise` is a common form of the library or an exception.
3. What `bidirectional` is, and why the library needs it.
4. Whether `dimensionality` and `precision` take `nmi.Model(...)` and the other groups, since
   bare arguments then stand beside wrapped ones.

**The third answer of the owner on 3 Dec 2026.** The owner decided four things and asked for more
work on the names.

1. The rule of four kinds below is agreed. A group of settings is always an object, and a string
   or a dict in its place stops the call.
2. A step that is off unless asked is `True` or an object. The stricter rule, an object always,
   is set aside.
3. One signal with `pairwise` is the one exception to the rule that a quantity of two signals
   takes two signals. `bidirectional` of transfer entropy stays, under the name
   `both_directions`.
4. `step_size` is always absolute, and a new `step_fraction` writes the step as a fraction of the
   window.
5. The names that the audit suggested are accepted wherever the owner raised no point. The owner
   raised five points. Should every switch start with `use_`? Can more rules, written at the
   start or at the end of a name, make all names consistent? Should `nmi.Split` say `split_method`
   in place of `method`? The names that stayed unclear can be looked at again after these rules.
   The audit should also cover what it left out: the names of the functions and of the groups,
   the values of a setting, and the keys of a result.

The answers of the author to these five points are in `names.md`, written on 4 Dec 2026. In
short: a name has up to four parts in one order (role, thing, unit, side), every switch starts
with a verb and `use_` is one of five, a setting has one name everywhere and `nmi.Split` therefore
says `split_method`, 16 names were still not read right by both readers after the third reading, and the
audit of the functions, the values and the keys of a result found five names that both readers
misread. After the fourth reading 13 settings are not read right by both readers, and no name is
read wrong by both.

**The fourth answer of the owner on 4 Dec 2026.** The owner read a summary of `names.md` and
answered its seven questions.

1. The rules of a name are accepted, with a verb on every switch and `use_` as one of five verbs.
2. `nmi.Split` says `split_method`, and a setting has one name everywhere.
3. In a result, `estimate` is the word for the value of the quantity.
4. `precision` becomes `coding_precision` and `CombinationWarning` becomes `DifferenceWarning`.
   The owner did not remember what `offset_quantity` is, so `custom_quantity` stayed open until
   the fifth answer.
5. Repeats become a setting of the run, `n_repeats=5`.
6. The owner asked for more detail on the moves of settings between groups and on the layout of
   `nmi.Training`.
7. The owner agreed to one last blind reading once the names are final, and asked three things
   about `nmi.dimensionality`. What does the author understand of the function? Should its
   reference fit be done or written differently, or does it only need better names? Should a
   name such as `embedding_dims` start with `n_`?

`names.md` contains the answers of the author to the points 4, 6 and 7, in the sections "The
functions and the groups", "Where a reader looks for a setting" and "The function
`nmi.dimensionality`". The fifth answer below decides them. In
short: `offset_quantity` runs a quantity that the user writes as `I(A; B | C)` over time offsets.
Four settings move to the group that fits what they do. The procedure of
`nmi.dimensionality` and its reference fit stay as they are, and three of its settings get names
with the word that says what they tune. `n_` counts separate things, and a name that ends in
`_dim` gives the size of one thing.

**The fifth answer of the owner on 4 Dec 2026.** The owner answered the six questions that were
left.

1. `offset_quantity` becomes `custom_quantity`.
2. Four settings move. `save_best_model_path` and `track_train_mi` go from `nmi.Training` to
   `nmi.Output`. `channel_names_x` and `channel_names_y` go from `nmi.Output` to
   `nmi.Processing`. `warn_chunk_rows_below` goes from `nmi.Training` to `nmi.Rigorous`.
3. `nmi.Training` becomes two groups. `nmi.Training` keeps the 18 settings of the optimisation.
   A new group, `nmi.Evaluation`, contains the 23 settings that say how the estimate is read from
   a training run and checked. Every function takes eight groups from now on.
4. The understanding of `nmi.dimensionality` and of its reference fit in `names.md` is correct.
   The procedure stays.
5. The names of `nmi.dimensionality` are accepted. Its ceiling threshold leaves the function,
   and the function reads `warn_ceiling_fraction_above` of `nmi.Evaluation`.
6. The final message and the summary of `nmi.dimensionality` name the next smaller size that was
   fitted.

**The last blind reading.** It ran after the fifth answer, with four new readers. `names.md`
contains the result, and the two `.jsonl` files beside it contain every guess.

- Settings. Both readers read 182 of the 195 names right, and none was read wrong by both. Nine
  names had been seen by no reader. Seven of them were read right and two partly right.
- Functions, values and keys of a result. Both readers read 167 of 184 names right, and none was
  read wrong by both. In the third reading five of these names had been read wrong by both.
- `nmi.Evaluation` works as a group name. Both readers placed in `evaluation` all 18 settings of
  the group that are no warning threshold. Both expected the choice of the epoch and the rows of
  an evaluation there.
- The readers do not find a bare `warn_` threshold in its group. Both placed 17 of 21 in
  `output`. A warning names its setting with its group, so the thresholds stay beside the step
  that they watch, and the session that renames keeps the group in every warning.
- `channel_split_method` and `n_channel_splits` stay. The form with `view_` was read equally
  well and would add a word to the library.
- With one paragraph on the procedure, both readers matched the six tuning numbers of
  `nmi.dimensionality` to their names.

**The sixth answer of the owner on 4 Dec 2026.** Six smaller changes come with the names.

1. The options of an estimator are keywords, as in `nmi.Estimator('ksg', n_neighbors=4)`. The
   owner agreed.
2. One definition for the two thresholds of the held-out shortfall. The owner asked whether two
   settings are left or one. Two are left, with one definition.
3. The value `'index'` of the channel split goes. The owner agreed.
4. `set_verbose` goes, and `set_verbosity` takes lower-case levels. The owner agreed.
5. Six values change. The owner asked why `'zscore'` replaces `'std'`, whether the backbone
   encoder should be `'pretrained'` or stay `'pretrained_backbone'`, and where `'temporal'` is
   written. The owner raised no point on the other three values.
6. The module `nmi.preprocessing` becomes `nmi.transforms`. The owner asked why, and noted that
   the word transforms can carry another meaning.

The author answered the points 2, 5 and 6 and offered two choices: a value for the backbone
encoder, and a name for the module.

**The seventh answer of the owner on 4 Dec 2026.**

1. The held-out shortfall keeps two settings with one definition. Both warn when the held-out
   value falls short of the training value by more than this share.
2. `'std'` is the word in both settings. `Preprocessing(channel='zscore')` becomes
   `channel_transform='std'`, and the whitening keeps `'std'`. The author had suggested
   `'zscore'` for both.
3. The owner took neither value for the backbone encoder. A network of torchvision is one more
   architecture, so the kind of encoder is the wrong place for the word pretrained. The owner
   suggested three choices that do not depend on each other: the network, as in
   `encoder='resnet18'`, pretrained weights (`use_pretrained_weights`), and an encoder that
   stays frozen while a head is trained on it, also for a custom encoder.
4. `'temporal'` becomes `'lagged'`.
5. On the module the owner asked whether two modules are left or one. One is left, under a new
   name, and the group `nmi.Preprocessing` and the argument `preprocessing=` stay.

`names.md` contains the reply of the author to the idea of point 3, with four details (row 17 of
"Suggestions that are more than a name"). The next answer decided the points 3 and 5.

**The eighth answer of the owner on 4 Dec 2026.** It answers the last questions that the author
had asked about the names.

1. The encoder is three choices that do not depend on each other, as the owner suggested, with
   the four details of the author.
   - The network. `encoder` takes the name of a network of torchvision beside the names of the
     library, as in `encoder='resnet18'`. The value `'pretrained_backbone'` and the setting for
     the name of the network (`pytorch_predefined` today) go.
   - The weights. `use_pretrained_weights=True` loads them. For an encoder without pretrained
     weights the call stops, and the message names the encoders that have them.
   - What is trained. The new switch `freeze_encoder=True` keeps the encoder fixed, and the
     library trains a head on top of it. It works with every encoder and with `custom_encoder`.
   - Both switches are off by default. A Y side with an encoder of its own has the switches
     `use_pretrained_weights_y` and `freeze_encoder_y`. A frozen encoder with random weights is
     allowed and warns.
   - Three behaviours change. A network of torchvision can be trained, its default becomes
     "trained from scratch", and any encoder can be frozen. Step A-11 describes the work.
2. The module with the six transform classes becomes `nmi.transforms`. The group
   `nmi.Preprocessing` and the argument `preprocessing=` stay.
3. The class `ZScore` becomes `Standardize`, so one operation has one word with the value
   `'std'`.

After this answer 118 settings change their name, 74 keep it, three go and five are new. The
library then has 197 settings. No blind reader has seen the three new switches of the encoder.
The tenth answer added `interpolation_method`, so six settings are new and the library has 198.

One small point came up while step A-11 was written. A user who writes an encoder of their own
subclasses `nmi.models.BaseEmbedding`, and three more classes of `nmi.models` end in `Embedding`.
The owner agreed on 4 Dec 2026, in a ninth answer, that the four classes end in `Encoder`:
`BaseEncoder`, `LRUEncoder`, `BranchedEncoder` and `TorchvisionEncoder` (N-07 and A-11). In the
same answer the owner asked for a comparison of the two ways to read a window, and for
interpolation as an option (see "A window contains recorded samples only").

**How a setting is passed.** The owner agreed to this rule on 3 Dec 2026, with `True` or an
object for a step. `check_form` in `call_forms.py` tests the rule.

Every argument is of one of four kinds, and each kind has one written form.

| Kind | Arguments | Written as |
|---|---|---|
| An argument of one function or of a few | `given`, `history_window`, `future_window`, `stride`, `lag`, `pairwise`, `both_directions`, the window (`window_size`, `step_size` and `step_fraction`), and the settings of `dimensionality` and `coding_precision` | a plain value |
| A signal | the signals of a call, by position or as `source=` and `target=` | a plain array, or a record that describes it, as in `nmi.Spikes(spike_times, bin_size=0.01)` (7 Dec 2026, A-15) |
| A group of settings that every function shares | `preprocessing`, `model`, `training`, `evaluation`, `split`, `estimator`, `output` | an object, as in `model=nmi.Model(...)`. A group that is left out has its defaults |
| A step that every quantity can add | `rigorous`, `permutation` | `True` for its defaults, or an object for other settings |
| A setting of the run | `sweep_grid`, `seed`, `n_workers`, `device`, `verbose`, `show_progress` | a plain value |

`evaluation` was added on 4 Dec 2026, when `nmi.Training` became two groups. The functions share
seven groups since 7 Dec 2026, when the group `processing` went. `call_forms.py` contains the group
and the accepted names since 4 Dec 2026. It reads the names from `names_readings.jsonl`. It also
counts what becomes of every setting that the tests, the tutorials and the pages write.

Four consequences follow.

1. `estimator` is an object like every other group, `estimator=nmi.Estimator('smile', clip=5.0)`.
   The bare string goes. The calls of today write the string 47 times and the object 22 times.
2. A dict in place of an object goes. The calls of today write one 11 times.
3. `True` and an object with settings are two different requests. `permutation=True` runs the
   test with its default settings, and `permutation=nmi.Permutation(n_permutations=200)` runs it
   with 200 permutations. Only `True` and the empty object `nmi.Permutation()` are two spellings
   of one request. A group needs no `True`, because a group that is left out has its defaults. A
   step is off when it is left out, so it needs a way to be switched on.
4. `lag` and `pairwise` have no object. `lag` is a number or a list of numbers, and 0 is no
   shift. `pairwise` is `True` for every pair of channels or a list of pairs. `pairwise` follows
   the form of a step. It is off unless asked, `True` takes the default, and the careful form
   names the pairs.

The stricter rule writes a step always as an object, `rigorous=nmi.Rigorous()`, and refuses
`True`. It has one written form for everything that has settings. The calls of today would lose
little by it. Of the 38 calls that ask for the correction, 36 also write one of its settings, and
of the 27 that ask for the permutation test, 26 do. Most of them are tests that shorten the
ladder to save time, or calls that raise the 10 permutations of the default. The owner chose
`True` or an object. A step whose defaults are right is switched on without a setting, and
`pairwise=True` reads the same way.

One signal with `pairwise` is the one exception to the rule that a quantity of two signals takes
two signals. The quantity is still measured between two signals. They are two channels of the
one recording. The alternative passes the recording twice. The library would then have to
see that the two arguments are one recording, in order to leave out the pair of a channel with
itself and, for a symmetric quantity, the second order of each pair. Of the 16 pairwise calls of
today, 13 pass one recording. `call_forms.py` checks the exception, and `nmi.mi(x)` without
`pairwise` stops with a message.

`both_directions` (today `bidirectional`) is a convenience of transfer entropy.
`transfer_entropy(x, y)` measures the transfer from x to y. With `both_directions=True` the call
also estimates the transfer from y to x
on the same rows and reports a directionality index, the difference of the two values over the
sum of their absolute values. The index is 1 when all transfer runs from x to y and -1 when all
runs from y to x. Two calls with the signals swapped give the two values, so the library can do
without the option. It saves the second call, keeps the two estimates on the same rows and gives
the index. It saves no estimate, because a call with the option estimates four terms and each of
the two calls estimates two (`established/thirteenth_answer_facts.py`, part 1). The tests, the
tutorials and the pages set it 12 times. `nmi.Model` has another
`bidirectional`, a GRU or an LSTM that reads a sequence both ways, so this one has the name
`both_directions`. The owner decided to keep the option under that name. Together with
`pairwise` the option adds the other order of each pair and the index of each pair (decided in
the fourteenth answer, see "Two directions and `pairwise`").

`dimensionality` and `precision` take the groups like every function. In `dimensionality(x,
embedding_dims=[1, 2, 4, 8], model=nmi.Model(...))` the bare argument stands beside the group as
`history_window` does in `transfer_entropy(x, y, history_window=5, model=nmi.Model(...))`. The first
kind of the table belongs to the function, and the second kind is shared by all functions.
`dimensionality` has 18 arguments of its own today, and ten of them tune its default grid and its
warnings (detail 3 above). In the thirteenth answer the owner agreed to group six of the ten in an
object. Since the fourteenth answer the organisation of the settings of this function is open (see
"The settings of `nmi.dimensionality`" and "The search range of `nmi.dimensionality`").

Two findings concern the defaults behind `True`. The permutation test runs 10 permutations by
default and warns below 100, so `permutation=True` warns about its own default (`names.md`,
suggestion 7). `Lag(equalize_n=...)` has no place yet (detail 1 above). The thirteenth answer
decided both. The test runs 25 permutations by default. The cut becomes a setting of every sweep
that changes the number of rows. The fourteenth answer decided the threshold of the warning
(`warn_permutations_below=20`) and the name of the setting (`equalize_rows`).

**The names of the arguments of a call.** The owner asked that every argument reads in plain
language. The table covers the arguments that a call takes directly. `names.md` covers every
setting of the library, with a reading test of each name, and replaces the open entries of this
table.

| Today | Does it read plainly | At the end |
|---|---|---|
| `x_data`, `y_data` | the suffix adds nothing | `x` and `y`, written without a name. The four functions with a direction take `source=` and `target=` (7 Dec 2026, nineteenth answer) |
| `w_data` | no | `given=` in the conditional functions (decided). `interaction_information(x, y, w)` keeps three signals in a row |
| `k`, `h`, `future_k`, `prediction_horizon` | no | `history_window` and `future_window` (decided, A-05), always written by name |
| `window_size` of `block_mi` | yes | `window_size` is an argument of the five functions that cut windows, with `step_size` and `step_fraction`. `block_mi` goes (7 Dec 2026, eighteenth answer, A-15) |
| `bidirectional` | yes, and `nmi.Model` has another `bidirectional` | `both_directions` (decided by the owner on 3 Dec 2026) |
| `rigorous`, `sweep_grid` | yes | unchanged |
| `permutation_test` and four more | five arguments for one test | `permutation` (A-04) |
| `mode='lag'`, `Lag(lag_range=...)` | the analysis is named twice | `lag=` |
| `Pairwise(pairs=...)` | a class for one list | `pairwise=` |
| `n_workers`, `seed`, `device`, `verbose`, `show_progress` | yes | unchanged |
| `half_width` of `mi_rate` | half of what | `half_window_x` is suggested in `names.md`, with the signal last. It is the number of steps of X on each side of the present |
| `stride` | yes | unchanged. A processor has a `step_size`, and one call can have both. A quantity that is defined by time offsets takes a processor whose rows are one step wide, and `stride` counts those rows |
| `Lag(equalize_n=...)` | n of what | `equalize_rows`, an argument of every function beside `sweep_grid`. It is a setting of every sweep that changes the number of rows (decided on 4 Dec 2026, in the thirteenth and the fourteenth answer) |
| `tau_grid` of `precision` | no | `corruption_levels` (accepted by the owner with the first audit) |
| `split_method`, `n_splits` of `dimensionality` | they read as the `split=` of every call. They divide X in two views, by its channels in most cases | `channel_split_method` and `n_channel_splits` (accepted by the owner with the first audit). The last reading compares them with `view_split_method` (`names.md`) |
| `lag` of `dimensionality` | a second meaning of `lag`, the shift of one way to divide X | `temporal_lag` (accepted by the owner with the first audit) |
| `Processing(w=..., w_params=..., w_time=...)` | `w` where the call says `given` | The group goes. Each signal of a call is a plain array or a record that describes it (7 Dec 2026, eighteenth answer, A-15) |
| `spec` of `offset_quantity`, with the keys `'A'`, `'B'` and `'C'` | `'C'` is the group that the other functions call `given` | The function becomes `custom_quantity` (decided on 4 Dec 2026). Both readers of the third reading read `offset_quantity` as one time offset, and both readers of the fourth read the new name right. The keys of the spec are open |

**Three points that hold for every form.** The panel found them, and the owner has not seen them
as questions yet.

1. Transfer entropy is the call that is misread most easily. Its direction is given by the order of
   two positional arguments. The roles could be named, as in `transfer_entropy(source=x, target=y,
   history_window=5)`. The owner took this form on 7 Dec 2026, in the nineteenth answer.
2. A conditioning signal of transfer entropy enters through its past, with the same
   `history_window`. In conditional MI it enters at the same time. The pages must say this
   wherever `given=` is described.
3. `mode='lag'` with `lag=nmi.Lag(...)` names the analysis twice, and the two can disagree. The
   same is true of `precision`. One argument could carry both, a name for an analysis without
   settings and an object for one with settings.
   The form without `mode` above removes this point.

With any form, A-02 and A-03 are rewritten, and in E-09 the quantity goes to the entry of the
engine in place of a public `quantity=`. The word `given` is open as well. Other libraries use
`cond`, `condition` or `conditional`.

**The call sites that change.** The table gives each change with the number of places that use
the old form in the code after Part 1 (commit `b712070`). A count of tests is the number of uses
and the number of files. The last three columns are the same for forms A and B. Form C changes
the same call sites, and the 208 call sites of the twelve named functions as well.

| Today | With form A | With form B | Tests | Tutorial cells | Lines of the pages |
|---|---|---|---|---|---|
| `mode='rigorous'` | `rigorous=True` or `rigorous=Rigorous(...)` | the same | 17 in 11 files | 3 | 18 |
| `mode='sweep'` | any analysis with a `sweep_grid` | the same | 47 in 20 files | 8 in 3 notebooks | 7 |
| `mode='conditional'`, `Conditional(w_data=w)` | `run(x, y, given=w)` | `conditional_mi(x, y, given=w)` | 155 in 22 files | 1 | 9 |
| `mode='interaction'`, `Interaction(w_data=w)` | `interaction_information(x, y, w)` | the same | 88 in 11 files | 0 | 4 |
| `mode='transfer'`, `Transfer(...)` | `transfer_entropy(...)` | the same | 82 in 9 files | 0 | 5 |
| `conditional_transfer_entropy(x, y, w, ...)` | `transfer_entropy(x, y, ..., given=w)` | `conditional_transfer_entropy(x, y, given=w, ...)` | 7 in 3 files | 1 | 4 |
| `permutation_test=`, `n_permutations=` and three more | `permutation=True` or `permutation=Permutation(...)` | the same | 67 in 6 files | 0 | 15 |
| `k`, `h`, `future_k`, `prediction_horizon` | `history_window`, `future_window` | the same | 97 calls, see A-05 | 4 | 17 |
| `offset_quantity(data, spec)` | unchanged for the caller | `custom_quantity(data, spec)` | none | none | none |

**The rejected form.**

```python
nmi.run(x_data, y_data=None, w_data=None, *, quantity=None, mode='estimate',
        sweep_grid=None, rigorous=None, permutation=None,
        processing=None, preprocessing=None, model=None, training=None, split=None,
        estimator=None, output=None,
        lag=None, pairwise=None, dimensionality=None, precision=None,
        n_workers=1, seed=None, verbose=None, show_progress=True, device=None)
```

- `quantity` says what is measured. Left unset, it is `I(X; Y)`, or `I(X; Y | W)` when `w_data`
  is given. The name `'interaction'` asks for the three-term form. A `Quantity` object asks for
  a quantity at chosen times, such as `nmi.Quantity('transfer_entropy', history_window=5)`.
- `mode` says what is done with it: `'estimate'`, `'lag'`, `'pairwise'`, `'dimensionality'` or
  `'precision'`.
- `sweep_grid`, `rigorous` and `permutation` work with every analysis that the table of E-08
  does not mark as refused. A key of `sweep_grid` can be a setting of the network, a setting of a processor, or a
  parameter of the quantity, such as `history_window`.

Each named function is a wrapper of a few lines.

```python
def transfer_entropy(x_data, y_data, history_window, future_window=1, *, stride=1,
                     bidirectional=False, **run_arguments):
    quantity = Quantity('transfer_entropy', history_window=history_window,
                        future_window=future_window, stride=stride, bidirectional=bidirectional)
    return run(x_data, y_data, quantity=quantity, **run_arguments)
```

## Decisions

The owner has settled these points.

- The core of the library is the estimate of one quantity `I(A; B | C)` from one, two or three
  terms on the same rows.
- The rigorous correction is an argument that works wherever the machinery allows it,
  including `lag` and `pairwise`. A grid and the permutation test follow the same rule.
- The library refuses only what cannot be done. Cost is a matter for a message and for the pages
  (principle 2 above).
- The past window is `history_window` and the future window is `future_window`.
- A window of 12.5 samples has 13 samples (W-01).
- The verbosity has one right way, and the other ways go (X-09).
- These go: `analyze_mi_heatmap`, the loader of the old network format, `sample_rate` for a
  spike stream, and any test or path that exists only for something that is gone.
- The TUBA and NWJ bounds stay and are registered, so that they can be selected (R-03).
- The tutorial data come from the CRCNS data set hc-11, and a subset may stay in the repository
  (P-08).
- The plan lives in `plan/` on `dev`. Nothing is published, so no step keeps an old name alive.
- Each quantity is a public function of its own, with the arguments that it allows. `run` leaves
  the public surface, and plain MI is `nmi.mi(x, y)` (3 Dec 2026).
- The functions keep their full names, with `mi` as the one short word.
- A conditional quantity is a function of its own and takes the conditioning signal as `given=`.
- An argument that is passed to the wrong function stops the call, and the message names the
  right function.
- A call that trains many networks warns and runs.
- `mode` goes, together with the classes `Lag`, `Pairwise`, `Dimensionality` and `Precision`.
  `lag` and `pairwise` are arguments of the functions that allow them, and `dimensionality` and
  `precision` are functions of their own (3 Dec 2026, second answer).
- A window is always written by name.
- A group of settings that every function shares is always an object, as in
  `model=nmi.Model(...)` and `estimator=nmi.Estimator('smile')`. A string or a dict in its place
  stops the call (3 Dec 2026, third answer).
- A step that is off unless asked, `rigorous` or `permutation`, is `True` or an object.
- A quantity of two signals takes two signals. One signal with `pairwise` is the one exception.
- `bidirectional` of transfer entropy stays, under the name `both_directions`.
- `step_size` is always a distance in the unit of the window, and a new `step_fraction` writes
  the step as a fraction of the window.
- The names of the first audit are accepted wherever the owner raised no point. `names.md` marks
  them: they are the names whose first suggestion still stands.
- A name has up to four parts in one order: role, thing, unit, side. Every switch starts with a
  verb, and `use_` is one of five verbs. `names_grammar.py` tests the rules (4 Dec 2026, fourth
  answer).
- A setting has one name everywhere. `nmi.Split` says `split_method`, and the second names in
  `neural_mi/config.py` go.
- In a result, `estimate` is the value of the quantity that the user asked for, and `mi` is the
  MI of one network.
- `precision` becomes `coding_precision`, as the function and as the key of its result, and
  `CombinationWarning` becomes `DifferenceWarning`.
- Repeats are a setting of the run, `n_repeats=5`, in place of a grid over `run_id`.
- `offset_quantity` becomes `custom_quantity` (4 Dec 2026, fifth answer).
- Four settings move to the place that fits what they do. `save_best_model_path` and
  `track_train_mi` go to `nmi.Output`, and `warn_chunk_rows_below` goes to `nmi.Rigorous`. The
  channel names are the argument `channel_names` of each signal since 7 Dec 2026 (A-15).
- `nmi.Training` becomes two groups. `nmi.Training` keeps the 18 settings of the optimisation,
  and `nmi.Evaluation` contains the 23 settings that say how the estimate is read from a
  training run and checked. `warn_retained_window_fraction_below` is its 24th setting. Every
  function takes seven groups since 7 Dec 2026.
- The procedure of `nmi.dimensionality` and its reference fit stay as they are. Its 11 names are the
  ones of `names.md`, after the sixteenth answer made the six tuning numbers constants. Its ceiling
  threshold goes, and the function reads `warn_ceiling_fraction_above` of `nmi.Evaluation`. Its
  final message and its summary name the next smaller size that was fitted.
- The last blind reading of all names is done, and no name is read wrong by both readers. Every
  warning names its `warn_` setting with its group, because a reader of the bare name does not
  know the group.
- The options of an estimator are keywords of `nmi.Estimator`, as in
  `nmi.Estimator('ksg', n_neighbors=4)`. The setting `params` goes (4 Dec 2026, sixth
  answer).
- The value `'index'` of the channel split of `nmi.dimensionality` goes. A list in
  `first_side_channels` selects that split.
- `set_verbose` goes. `set_verbosity` takes its levels in lower case.
- The held-out shortfall keeps two settings with one definition. Both warn when the held-out
  value falls short of the training value by more than this share (4 Dec 2026, seventh answer).
- `'std'` is the one word for the transform that centres a channel and divides it by its
  standard deviation, in `channel_transform` and in `embedding_whitening_method`.
- `'temporal'` of the channel split becomes `'lagged'`. `'none'` is the word for "off",
  `'col_interleaved'` becomes `'column_interleaved'`, and the values of `curve_diagnosis` are
  written with an underscore.
- The encoder is three choices that do not depend on each other. `encoder` names the network,
  and a network of torchvision is one of its values, as in `encoder='resnet18'`.
  `use_pretrained_weights` loads pretrained weights and stops the call for an encoder that has
  none. `freeze_encoder` keeps any encoder fixed while a head is trained on top of it. Both
  switches are off by default, and a Y side with an encoder of its own has a `_y` form of each.
  The value `'pretrained_backbone'` and the setting `pytorch_predefined` go (4 Dec 2026, eighth
  answer, step A-11).
- The module with the transform classes is `nmi.transforms`, and the class `ZScore` becomes
  `Standardize`. The group `nmi.Preprocessing` and the argument `preprocessing=` stay.
- The classes of `nmi.models` that end in `Embedding` end in `Encoder`: `BaseEncoder`,
  `LRUEncoder`, `BranchedEncoder` and `TorchvisionEncoder` (4 Dec 2026, ninth answer).
- A window of a continuous stream contains recorded samples only. When a big drop of windows
  leaves few samples, the call says so. Its message says that an interpolation is available
  (4 Dec 2026, tenth answer).
- A hole is a pause longer than `gap_factor` sample periods, with the default 1.5. A window with
  a hole is dropped unless the user asks for an interpolation.
- The setting `interpolation_method` asks for an interpolation. The library offers the kinds
  `'linear'`, `'previous'` and `'sinc'` by name. A user can also pass a function
  `f(timestamps, values, target_times)` (4 Dec 2026, eleventh answer).
- The small-sample warning names a drop of windows (eleventh answer). The call also warns when
  fewer than half of the windows are left. The half is the setting
  `warn_retained_window_fraction_below=0.5` (4 Dec 2026, twelfth answer).
- `min_coverage_fraction` goes for a continuous stream and stays for a categorical stream.
  `padded_share` goes. `bridged_share` stays as `warn_bridged_fraction_above`. It is the
  threshold of the warning about a kept window that an interpolation filled (4 Dec 2026, twelfth
  answer).
- `warn_retained_window_fraction_below` is a setting of `nmi.Evaluation` (4 Dec 2026,
  thirteenth answer).
- `Results.best` ranks by held-out MI and gains a column for the gap between the training value
  and the held-out value. It applies no rule of its own to configurations that the held-out
  rows cannot tell apart (A-07).
- The library gains a Gaussian estimator, selected as `estimator=nmi.Estimator('gaussian')`. It
  computes the information between Gaussian variables that have the covariance of the rows, and
  it runs with every quantity (A-10).
- The modules `run.py` and `logger.py` become `engine.py` and `messages.py`. The public
  functions stay in `quantities.py` (L-10, E-14).
- seaborn goes. Its four functions are written with matplotlib (X-11).
- Every generator of a pair returns `(x, y, mi)` with the exact value in bits, as numpy arrays.
  `generate_shared_latent_gaussian` keeps its form (A-09).
- `random_flip_h` flips an image top to bottom and becomes `random_flip_vertical`.
  `random_flip_v` flips it left to right and becomes `random_flip_horizontal` (W-10).
- The permutation test runs 25 permutations by default and warns below 20
  (`warn_permutations_below=20`, fourteenth answer, A-04).
- A call that trains more than 100 networks warns. The threshold is the setting
  `warn_networks_above`, an argument of every function beside `n_workers`. The count includes
  the runs of a permutation test (E-08).
- The cut of every point of a sweep to the same number of rows stays. It becomes an option of
  every sweep that changes the number of rows. It is the argument `equalize_rows` of every
  function, beside `sweep_grid` (fourteenth answer, E-10, A-03).
- For a quantity whose value depends on the order of its two signals, `pairwise=True`
  estimates each pair once, from the channel with the smaller index to the other one.
  `both_directions=True` adds the other order of each pair and the index of each pair. A list
  of pairs is estimated as it is written (4 Dec 2026, fourteenth answer, A-03).
- The six tuning numbers of `nmi.dimensionality` are constants of its module and no settings.
  `embedding_dims` and `reference_dim` are the search range that a user sets, with the default
  `'auto'`. The function has 11 settings (5 Dec 2026, sixteenth answer, A-12).
- A default call stores a spike at the start of a window as today. It warns when more than 1% of the
  spikes of a stream read as a slot without a spike (`warn_window_start_spike_fraction_above=0.01`).
  The warning names a pad that a user can set (`start_pad_fraction`). `padding_value=-1.0` stays the
  other option. The owner has not confirmed the two names (5 Dec 2026, sixteenth answer, W-11).
- An empty list of widths means no hidden layer. The call says so in a message of the info level (5
  Dec 2026, fifteenth and sixteenth answer, step B-24 of Part 1, item 6 of R-01).
- The fixes B-23 and B-24 stay in Part 1 (5 Dec 2026, sixteenth answer).
- The level of a message follows from the written rules, principle 4 of this plan and
  `reference/MESSAGES.md`. A session applies a written rule and says which one. It does not ask the
  owner to choose a case that a rule covers (5 Dec 2026, sixteenth answer).
- A running list of ideas stays on `dev`, under another name than roadmap. It contains the ideas
  that are no part of the current work. The current work is one entry of it. The entry is checked
  once this plan is implemented (4 Dec 2026, fourteenth answer, P-07). The file is `IDEAS.md` (5 Dec
  2026, sixteenth answer).
- The changelog contains the history of every change of the library, as a running record on
  `dev`. A change that was tried and rejected has its place in it (fourteenth answer, P-01).
- The plan is pushed once, when the planning is over.
- The description of a signal travels with the signal. `nmi.Continuous`, `nmi.Spikes` and
  `nmi.Categorical` are records, as `nmi.Model` is. A plain array stays a signal. The group
  `nmi.Processing` goes (7 Dec 2026, eighteenth and nineteenth answer, A-15).
- The window is an argument of the five functions that cut windows: `window_size`, `step_size` and
  `step_fraction`. A function over time reads its time step from its signals (eighteenth answer,
  A-15).
- Plain MI is one function, `mi`, with `window_size`. `instantaneous_mi` and `block_mi` go
  (eighteenth answer, A-15).
- The four functions whose value depends on the order of their two signals take them as the
  required keywords `source=` and `target=` (7 Dec 2026, nineteenth answer, A-02 and A-03).
- The finished library has no history. A message or a warning is written for a person who uses the
  library for the first time (principle 5, nineteenth answer).
- A list of arrays with different lengths that is passed as a signal stops the call. The message
  says how spike times are described (nineteenth and twentieth answer, A-15).
- One rule answers a name that a place does not have, in every place where a call writes a name
  (7 Dec 2026, twentieth and twenty-first answer, A-02).
- The planning is pushed to `dev`. `main` has the corrected library without the plan, the sources of
  the paper, the ideas file, `CLAUDE.md` and the development record (commit `892dfba` of 7 Dec
  2026). The implementation runs in a local session of the owner on the branch `streamlined`. The
  branch starts from `dev`. Its first commit adds it to the branches of
  `.github/workflows/tests.yml`. The session pushes after each phase (7 Dec 2026, twenty-first and
  twenty-second answer).
- A text that Part 2 writes has no forced line break inside a paragraph or a list item, in a
  Markdown file and in a Markdown cell of a tutorial (twenty-first answer, rule 9 of "How to use
  this plan"). A docstring and a comment of a Python file keep the line length of the code
  (twenty-second answer).

The plan assumes these points, and the owner has not confirmed them yet. Each one names the steps
that change if the answer differs.

1. The library has one base inside the engine, and every public function is a wrapper of it
   (E-02, E-09). The owner rejected a third positional argument for the conditioning signal and
   the argument `quantity=`, and decided the frame of the public form on 3 Dec 2026 (see the
   list above). `mode` and the classes of the analyses go, and how a setting is passed is decided.
   The names are decided (`names.md`). The steps of phase A describe the decided form since
   4 Dec 2026.
2. Each quantity keeps the column names that it has today (E-02).
3. The Gaussian estimator can run beside a trained estimator in the same call. It replaces
   `plot_cross_correlation` (A-10, item 6). The owner agreed to the estimator itself in the
   thirteenth answer.
4. Nine keys of the result of a function with a direction have the words of the call. They are the
   seven keys of item 5 of N-06 and the two keys of a pair (`channel_source` and `channel_target`,
   A-03). The owner took the form with `source` and `target` and did not remark on the names. No
   reader has read them.
5. One recording that a function with a direction takes with `pairwise` is passed alone by
   position. Its parameter is `x` (A-03).
6. When the signals of a function over time give different time steps, the grid has the shortest
   step (A-15, item 7). The owner has not been asked. The author applied two written rules,
   principle 2 and the rule on recorded samples.
7. Some details of the steps W-07 and W-13 to W-16 are details of the author. Each step marks them.
   `HANDOVER.md` lists them with the other points that are assumed.

The thirteenth answer confirmed three points that this list contained before: the Gaussian
estimator, the ranking of `Results.best` and the names of the modules. They are in the list of
the decisions above. An earlier form of the plan divided `run.py` into `api.py` and `engine.py`.
With the decided form the public functions are the ones of `quantities.py`, so `api.py` would
contain nothing.

## Index of steps

**S. Safety net**
- [x] S-01 Record the baseline of the test suite
- [x] S-02 Add a characterisation snapshot of every mode and named function
- [x] S-03 Add a test of the import layers
- [x] S-04 Add a snapshot of the public surface
- [x] S-05 Add a test that no signature repeats a default

**B. Wrong behaviours fixed on their own** (done in Part 1, with B-14 to B-21 and C-01 to C-05 of `plan/part1/fixes.md`)
- [x] B-01 Sort spike times before they are binned
- [x] B-02 Remove `sample_rate` from the settings of a spike stream
- [x] B-03 Validate `n_permutations`
- [x] B-04 Restore the cuDNN flags after a call
- [x] B-05 Copy a mutable default when it is applied
- [x] B-06 Let Python report an unknown argument of `run()`
- [x] B-07 Merge `scheduler_params` with the scheduler's own arguments
- [x] B-08 Refuse a list `hidden_dim` where an encoder or a decoder cannot use it
- [x] B-09 Build each decoder from the settings of its own side
- [x] B-10 Give `plot_embeddings` a `show` argument and `animate` a legend
- [x] B-11 Compute the directionality index in one place
- [x] B-12 Record with a test that a ladder trains the reverse direction for nothing
- [x] B-13 Say in the pages how `run(x, y)` differs from `instantaneous_mi(x, y)`

**X. Code that nothing reaches** (X-01 to X-07 and X-10 closed in Part 1)
- [x] X-01 Delete the corruption methods of the datasets and their copy of the data
- [x] X-02 Replace `SubsetView` by a tensor of indices
- [x] X-03 Delete the `device` argument of the datasets (closed without a change: the datasets read it)
- [x] X-04 Delete the arguments that nothing passes or reads (the `window_manager` argument stays until W-03)
- [x] X-05 Delete the functions and tables that nothing calls (`Estimator.to_base_params` and `utils._names` stay)
- [x] X-06 Delete the second way to save a network and the loader of its format
- [x] X-07 Delete the unreachable branches in the models
- [x] X-08 Delete the two plots that nothing calls
- [x] X-09 One switch for messages, and a warning for what needs attention
- [x] X-10 Correct the comments that name things that are gone
- [x] X-11 Replace seaborn by matplotlib

**L. Moves and layers**
- [x] L-01 One module for units
- [x] L-02 The tensor helpers and the device helper leave `utils.py`
- [x] L-03 The optimiser builder and the spectrum functions move to `training/`
- [x] L-04 The critic factory and the network files move to `models/`
- [x] L-05 Rows by offset move to `data/offsets.py`, and `utils.py` is deleted
- [x] L-06 `augmentations.py` moves to `training/`
- [x] L-07 The figures leave `results.py`
- [x] L-08 The setting checks and the data reports leave `run.py`
- [x] L-09 The data check leaves `preprocessing.py`
- [x] L-10 `logger.py` becomes `messages.py`, and its three jobs separate
- [x] L-11 One module for grids
- [x] L-12 `device.py` moves next to the code that it times
- [x] L-13 Remove the imports inside functions that only avoided a cycle

**R. Registries**
- [x] R-01 Encoders
- [x] R-02 Critics, optimisers, schedulers and activations
- [x] R-03 Estimators
- [x] R-04 Processors
- [x] R-05 The small sets of names
- [x] R-06 A test that the registries and the validator agree

**E. Engine**
- [x] E-01 One function runs every list of tasks
- [x] E-02 A quantity is declared once
- [x] E-03 One function trains the terms of a quantity
- [x] E-04 Transfer entropy trains from a row plan
- [x] E-05 Every mode trains from a row plan (parts a to h)
- [x] E-06 One fit of the ladder
- [x] E-07 One ladder for every quantity
- [x] E-08 The modifiers apply wherever they have a meaning
- [x] E-09 `run()` takes the quantity, and the named functions call `run()`
- [x] E-10 One preparation loop
- [x] E-11 A result describes itself
- [x] E-12 One call record
- [x] E-13 A typed task record
- [x] E-14 `run.py` becomes `engine.py`, and `modes.py` keeps the declaration only

**W. Window grid and data layer**
- [ ] W-01 One rule converts a duration to samples
- [ ] W-02 `create_dataset` reads the row plan
- [ ] W-03 Delete the second builder of windows
- [ ] W-04 One dataset class
- [ ] W-05 The windowers share their clock, their search and their encoder
- [ ] W-06 The spike processor declares its two forms
- [ ] W-07 The settings of a stream are resolved once
- [ ] W-08 One vocabulary for the kind of a stream
- [ ] W-09 The modules of `data/` in layers
- [ ] W-10 The augmentations read their defaults from the schema
- [ ] W-11 A spike at the start of a window gets a warning and a pad
- [ ] W-12 A step is a distance or a fraction of the window
- [ ] W-13 A window of a continuous stream contains recorded samples
- [ ] W-14 A quantity over time reads recorded samples
- [ ] W-15 A user can ask for an interpolation
- [ ] W-16 One message about the windows that a call dropped

**T. Trainer and task**
- [ ] T-01 The split helpers become functions
- [ ] T-02 `train()` takes the settings as one object
- [ ] T-03 Evaluation in blocks is one function
- [ ] T-04 The checkpoint keeper, the diagnosis and the embedding tracker leave `train()`
- [ ] T-05 Precision and dimensionality use public hooks of the trainer
- [ ] T-06 `run_training_task` becomes a short function
- [ ] T-07 Small repairs in the trainer and the critics
- [ ] T-08 The encoders share what they repeat

**A. Public API**
- [ ] A-01 `rigorous` is one argument of every quantity
- [ ] A-02 Each quantity is a function of its own
- [ ] A-03 `lag` and `pairwise` are arguments of the functions that allow them
- [ ] A-04 `permutation` is one argument
- [ ] A-05 `history_window` and `future_window` name every window in time
- [ ] A-06 `sweep_grid` works with every analysis, and `mode='sweep'` goes
- [ ] A-07 A result names its quantity, lists its keys and shows what separates its best configurations
- [ ] A-08 The public names of the package
- [ ] A-09 The generators return one form
- [ ] A-10 A Gaussian estimator gives the cheap linear answer
- [ ] A-11 An encoder is chosen, loaded and frozen by three settings (runs after N-08)
- [ ] A-12 `dimensionality` and `coding_precision` are functions of their own
- [ ] A-13 `run` and `mode` leave the public surface
- [ ] A-14 Repeats are a setting of the run
- [ ] A-15 The signals of a call carry their description (runs after A-12)

**N. Names**
- [ ] N-01 `nmi.Training` becomes two groups, and three settings move
- [ ] N-02 Every setting has one name, the name of `names.md`
- [ ] N-03 The values of a setting follow four rules
- [ ] N-04 The held-out shortfall has one definition
- [ ] N-05 The options of an estimator are keywords
- [ ] N-06 The keys of a result follow six rules
- [ ] N-07 The functions, the classes and the modules
- [ ] N-08 Every warning names its setting with its group

**P. Pages, packaging and release**
- [ ] P-01 Keep the history in the changelog and write the notes of the first release
- [ ] P-02 Keep the version in one place
- [ ] P-03 Set the classifiers and test Python 3.13
- [ ] P-04 Check what the wheel and the source distribution contain
- [ ] P-05 Publish from a tag
- [ ] P-06 Make the README work on PyPI
- [ ] P-07 Keep the ideas file beside the plan
- [ ] P-08 Store the tutorial data as arrays, with their source
- [ ] P-09 Build the documentation site without warnings
- [ ] P-10 Limit the CI runs
- [ ] P-11 Cite the software
- [ ] P-12 Rewrite INTERNALS.md and TESTING.md for the new layout
- [ ] P-13 Rewrite USING.md around the functions, and run the tutorials again
- [ ] P-14 Remove this folder
