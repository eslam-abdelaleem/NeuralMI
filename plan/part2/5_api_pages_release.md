# Phases A, N and P: the public API, the names, the pages and the release

Phase A changes what a user types. It comes after phase E, because each change is then a small
edit of one entry of the engine instead of a change in several engines. Phase N gives every
setting, value, key and class the name that the owner decided. Phase P covers the pages that the
earlier phases make stale, and everything outside the package that the first release needs.

## Phase A: the public API

At the end of phase E the engine has one entry that takes a quantity, every analysis accepts the
modifiers, and the public API is still the one of today. This phase gives the API the form that the
owner decided on 3, 4 and 7 Dec 2026 (`plan/part2/README.md`, "The public API at the end"). Every
quantity is a function of its own. `run`, `mode`, the config classes of the modes and the group
`Processing` go. A signal is a plain array or a record that contains the data with their description
(`plan/part2/signals.md`). A group of settings is an object, a step is `True` or an object, and
every other argument is a plain value. `plan/part2/call_forms.py` contains the signatures at the
end, the example calls and a translation of every call of today. Run it before and after each step
of this phase.

Each step changes one part of the API together with every test, tutorial cell and reference page
that uses the old form. The counts come from a search of the repository at commit `1b49b14`. Each
step also updates `tests/public_surface.txt` (S-04). A step edits the cells of a tutorial that use
what it changes. It does not run the notebook, because P-13 runs every notebook once (rule 7 of
`plan/part2/README.md`).

The steps run in this order: A-01, A-04, A-06, A-02, A-03, A-12, A-15, A-13, A-05, A-14, A-07, A-08,
A-10 and A-09. The first three turn each modifier into one argument while `run()` still exists. The
next five replace `run()`, `mode` and the group `Processing` by the fourteen functions and the three
classes of a signal. A-11 is written with the names after the renaming, so it runs after the last
step of phase N.

Two rules apply to every step of this phase.

1. An argument that a step creates has the name of `plan/part2/names.md` from the start. A-02
   creates `source` and `target`. A-12 creates the arguments of `dimensionality` and of
   `coding_precision`, so they have their names after the renaming from that step. A-15 creates the
   three classes of a signal with their arguments `timestamps` and `channel_names`. A name that
   exists today keeps its form until phase N renames it. The steps of this phase therefore write the
   settings of a group and the settings of a signal with the names of today. Three names of `OWN` in
   `call_forms.py` are given by phase N only. `half_window_x` of `mi_rate` is `half_width` until
   N-02, `both_directions` is `bidirectional` until N-02, and `custom_quantity` is `offset_quantity`
   until N-07.
2. A group or a step is written in its one form. `model={...}` and `estimator='smile'` stop the
   call, and the message shows the form to write (`check_form` in `call_forms.py`). The calls of
   today write a string or a dict in place of an object 58 times.

The owner decided the details of the form of a function between 4 and 7 Dec 2026. The fourteenth
answer (4 Dec 2026) decided three details. The cut to the same number of rows is the argument
`equalize_rows` (A-03). `pairwise` estimates one order of each pair when the value of the quantity
depends on the order (A-03). The permutation test warns below 20 permutations (A-04). The sixteenth
answer (5 Dec 2026) decided the fourth. The six numbers that tune the sizes that `dimensionality`
chooses are constants of its module (A-12). The eighteenth and the nineteenth answer (7 Dec 2026)
decided three more. A signal carries its description, with the window as an argument of the function
(A-15). Plain MI is one function (A-15). A function with a direction takes its two signals as
`source` and `target` (A-02). The twentieth and the twenty-first answer (7 Dec 2026) decided that
one rule answers a name that a place does not have (A-02, item 4).

Four details of this phase are details of the author. The owner has not been asked about them. They
are the name of the one recording that a function with a direction takes with `pairwise` (A-03), the
two keys of a pair in the result of such a call (A-03), the time step of a function over time whose
signals give different steps (A-15, item 7) and the names of the two options of the Gaussian
estimator (A-10, item 8). `HANDOVER.md` lists them with the other open points.

### A-01 `rigorous` is one argument of every quantity

**After Part 1.** The search of Done when also matches docstrings in `neural_mi/` (run.py:424, 884
and 1760, analysis/modes.py and analysis/rigorous.py). They follow in this step.

**Why.** The correction is requested in four ways today: `mode='rigorous'` with a `Rigorous`
config, a field `rigorous=True` on `Transfer`, `Conditional` and `Interaction` with seven fit
fields copied into each (config.py:370-377, 435-442, 468-475), an argument `rigorous=` of every
named function, and a table that translates between them (quantities.py:60-94). After E-08 the
engine has one modifier.

**Change.**
1. `run(..., rigorous=False)` takes `True`, for the defaults, or a `Rigorous`, with every
   analysis that the table of E-08 allows. A dict in its place stops the call, and the message
   shows the object to write. The calls of today pass a dict twice.
2. Every named function takes `rigorous` in the same form and passes it on.
3. Remove `mode='rigorous'` from `MODES`.
4. Remove the field `rigorous` and the seven fit fields from `Transfer`, `Conditional` and
   `Interaction`.

**Tests.** `mode='rigorous'` appears 17 times in 11 test files. Rewrite those calls.

**Pages.** Three cells of tutorial 02 (two of text and one of code), 16 lines in five reference
pages, and one line each in `README.md` and `paper.md`.

**Done when.** `grep -rn "mode='rigorous'" --include=*.py --include=*.md --include=*.ipynb .`
shows nothing outside `plan/` and `CHANGELOG.md`.

**As executed.** `config.check_form` refuses a step that is not written in its one form, with the message of `check_form` in `call_forms.py`. A-01 declares one step, `rigorous` (`config.STEPS`), and the later steps of the phase add the groups. `run()` checks the form, and each named function checks it with its own name before it calls `run()`. `None` stops the call as well, since a step is `True`, `False` or the object. The view of a result with the correction overlays extrapolations where an estimate overlays training curves, as `mode='rigorous'` did. The header of `summary()` shows `rigorous=True` beside the mode of such a result. The snapshot records the mode of each case. Its two cases of plain MI with the correction (`rigorous` and `rigorous_windows`) now record `mode='estimate'`. A script compared both cases with the snapshot before the file changed, and only the mode differed. The search of Done when still finds stored outputs of three cells of tutorials 02 and 05 that print the old call and the old text of the small-sample warning. The cells are not run (rule 7). P-13 runs the notebooks and replaces these outputs. `USING.md` said that the correction refuses a permutation test, although E-08 had lifted that refusal. The page now leaves the correction out of that list. `tests/test_contract.py` checks plain MI with the correction through `mode='estimate'`. The translator of `call_forms.py` read `rigorous=` as the config of a mode and refused it beside another mode. It now reads it as a step of every function. 464 of the 547 calls of the tests then fit the new form, where 457 did before the step.

### A-02 Each quantity is a function of its own

**Decided.** The owner decided this form on 3 Dec 2026. The owner had rejected the earlier form,
with `quantity=` and a third positional signal, on 18 Nov 2026. On 7 Dec 2026 the owner decided two
more things. A function with a direction takes its two signals by name (the nineteenth answer). One
rule answers a name that a place does not have (the twentieth and the twenty-first answer).

**Why.** `mode='conditional'`, `mode='interaction'` and `mode='transfer'` name what is measured,
while the other modes name what is done with the estimator. Eleven quantities have a function
today. Conditional MI has a mode and no function, and plain MI is `run(x, y)`, the one call that
is not named after its quantity. The third signal is passed inside a config
(`Conditional(w_data=w)`), although it is data like X and Y.

The value of four quantities changes when their two signals change places. Their functions are
`transfer_entropy`, `conditional_transfer_entropy`, `directed_information_rate` and
`cross_predictive_information` (`established/named_direction.py`). Six readers without any context
read `transfer_entropy(a, b, history_window=5)` as the transfer from `a` to `b`. None of them was
sure (`established/shape_readers.md`). The owner applied the decision on `given=` to this case. A
signal whose role differs from the role of the others is passed by a required keyword, so that the
order of the arrays cannot be mixed up.

A name in the wrong place gets no useful answer today. `established/misplaced_name_today.py` writes
eight names in a place that does not have them. Each of the eight exists in another place of the
library. None of the eight answers says where the name belongs.

**Change.**
1. Add `mi(x, y, ...)` and `conditional_mi(x, y, *, given, ...)` to the named functions. Each one
   builds its `Quantity` and calls the entry of the engine, as the other functions do since E-09.
   The package then has fourteen quantity functions. Twelve of them are the quantity functions of
   `OWN` in `call_forms.py`. By rule 1, `custom_quantity` stands there for the `offset_quantity` of
   today. The other two are `instantaneous_mi` and `block_mi`. A-15 removes them.
2. `given` is a required keyword of `conditional_mi` and of `conditional_transfer_entropy`, and
   no other function takes it. `interaction_information(x, y, w)` keeps three positional
   signals, because their roles are equal. The argument `w_data` goes.
3. The signals of a function without a direction are the positional arguments `x`, `y` and `w`, in
   place of `x_data`, `y_data` and `w_data`. Every other argument is a keyword. The four functions
   with a direction take their two signals as the required keywords `source` and `target`
   (`DIRECTED` in `call_forms.py`). `transfer_entropy(x, y, history_window=5)` stops with
   "transfer_entropy() takes its two signals by name, because its value depends on their order.
   Write transfer_entropy(source=..., target=..., history_window=...)." (`check_direction`). The
   engine keeps its roles X and Y. The public function maps `source` to X and `target` to Y where
   the call enters. The settings of `Model` and of `Training` with a side keep the endings `_x` and
   `_y`. 11 settings have such an ending today. The finished library has 13, because A-11 adds two.
   In the four functions the first input of the network contains the pasts and the second input
   contains the future of the target. The docstring of each of the four says so. Until A-15 a
   function takes the group `processing`, as `run()` does.
4. One function checks every call before the engine sees it, as `call` does in `call_forms.py`. It
   applies two rules.
   - *A name that the place does not have.* A keyword that the function does not list stops the
     call. The message says where the library has the name and shows the form to write, as in "mi()
     takes no `embedding_dim`. It is a setting of nmi.Model(), as in
     model=nmi.Model(embedding_dim=...)." This is the one rule of `README.md` ("One answer for a
     name that a place does not have"), with its three cases. The rule covers five kinds of place:
     an argument of a function, a setting of a group or of a step, a setting of a signal, an option
     of an estimator and a key of a sweep grid. One function of the package writes the message for
     all five. It reads the tables of the package, as `refuse` reads `OWN`, `SETTINGS`,
     `ESTIMATOR_OPTIONS` and `GRID_ARGUMENTS`. The groups get one constructor that they share, so
     that a keyword that a group does not have gets the message of the rule in place of the error of
     Python. In this step the rule covers every place that exists, with the names of this step. A
     later step that creates a place registers it: A-15 the three classes of a signal, N-01 the
     group `Evaluation` and N-05 the options of an estimator as keywords. The owner asked for one
     rule in the twentieth answer and confirmed its three cases in the twenty-first answer.
   - *The one form of a group or of a step.* A group or a step that is not written in its one form
     stops the call. The message shows that form (`check_form`).
5. `inspect.signature` of each function shows every argument, so that `help()` and an editor
   show them. The arguments that the functions share are written once, and a test compares them
   across the functions.
6. Remove `'conditional'`, `'interaction'` and `'transfer'` from `MODES`, and delete the classes
   `Conditional`, `Interaction` and `Transfer` with the arguments `conditional=`,
   `interaction=` and `transfer=` of `run()`.
7. Rewrite every call of `run()` that has no mode, or one of these three modes, as a call of the
   function of its quantity. `run()` stays until A-13 for the calls with `mode='lag'`,
   `'pairwise'`, `'dimensionality'` and `'precision'`.
8. The page of each plain function names its conditional form.

**Tests.** `nmi.run(` appears 417 times in the tests. `Conditional(` appears 78 times in 21 test
files, `Interaction(` 45 times in 11 and `Transfer(` 32 times in 8. The three modes appear 169
times. `translate_today` in `call_forms.py` writes 570 calls of today in the new form and names the
function of each one. It cannot read 52 calls, because they pass the mode, the data or the config
through a variable. Rewrite those by hand. The translation writes every argument with its name at
the end. In this step keep the name of today for an argument that a later step renames or creates
(rule 1). Keep the group `processing` of a call as it is, because A-15 rewrites it.

The calls of today also write a group as a string or a dict 58 times: `estimator` as a string 47
times, a dict for `training` 6 times, for `model` twice, for `rigorous` twice and for
`preprocessing` once. Item 4 stops these forms, so rewrite each one as an object, as in
`estimator=nmi.Estimator(name='smile')`. A-01 has rewritten the two of `rigorous`.

The tests, the tutorials and the pages contain 94 calls of the four quantities with a direction: 63
calls of the four functions and 31 calls of `run(..., mode='transfer')`. All 94 pass their signals
by position, so each one gets the two keywords (`established/named_direction.py`).

Add `tests/test_call_forms.py` on small data. It contains the example calls and the wrong calls of
`call_forms.py` that this step makes possible, with the names of today for every setting and every
argument that a later step renames. Each example runs. Each wrong call stops with the message that
`call_forms.py` prints, written with the same names of today. The message of
`directed_information_rate` therefore names `k` until A-05 renames the argument. Each later step of
this phase and of phase N adds the calls that it makes possible. After A-11 the file contains every
call of `EXAMPLES` and `REFUSED` as `call_forms.py` writes it. Add a second test that repeats
`test_one_rule` of `call_forms.py` on the tables of the package. It writes every name of the package
in every place that does not have it and checks that the message names every place that has the
name.

**Pages.** `nmi.run(` appears 87 times in the tutorials and 35 times in the pages. The calls with
one of the four modes that remain follow in A-03 and A-12. 29 lines in 5 files of the package print
or describe a direction as X to Y (`established/named_direction.py`). Write them with the words of
the call, source and target, so that a printed line does not name X and Y where the call named
`source` and `target`. The owner agreed to these words for the call. The author applies them to the
printed lines for the reason that N-06 gives for the keys of a result. `reference/MESSAGES.md` gets
one entry for the rule on a name that a place does not have.

**Done when.** `nmi.mi(x, y)` and `nmi.conditional_mi(x, y, given=w)` return a result, `nmi.mi(x, y,
given=w)` stops with a message that names `conditional_mi`, `nmi.Conditional` does not exist, and
every call of `run()` outside the package has a `mode`. `nmi.transfer_entropy(x, y,
history_window=5)` stops with a message that shows `source=` and `target=`.
`nmi.Model(batch_size=64)` stops with a message that names `nmi.Training()`.

**As executed.** The rule lives in `neural_mi/places.py` in layer 0. Each place registers its names where it is defined: the fourteen functions in `quantities.py` with the arguments of their quantity, the groups and the steps in `config.py` and the estimators in `estimators/__init__.py`. The settings of a stream and the keys of a grid come from the schemas of `defaults.py`. In this step the rule covers 49 places: 14 functions, 13 classes (the seven groups, the two steps and the configs of the four modes that stay in `run()`), 5 estimators, 3 kinds of stream and the 14 grids of the functions. `tests/test_call_forms.py` writes the 224 names of the package in every place that does not have them. That gives 8481 messages. Twelve keys exist only in a grid, such as `run_id` and `split_mode`. The message says "It is a key of sweep_grid" for them. A setting that a grid takes under its name of the schema gets the sentence "In a grid it is the key `split_mode`" until N-02 gives it one name. An unknown setting of a stream, option of an estimator or key of a grid stopped the call with a `ValueError`. The rule raises a `TypeError`, as in `call_forms.py`. `run()` is no place of the rule, because A-13 removes it. A call of `run()` that writes a name it does not take gets the error of Python until then. The plan asks for one constructor that the groups share. `config._group` wraps the constructor that `dataclass` writes for each group and step, so that `help()` still shows the settings of each class. `as_config` turned a dict into a group and is gone. `run()` checks the form of every group and step, as the functions do. The shared arguments are written once, in `quantities.SHARED`. The decorator `quantities._named` adds them to the signature and their description to the docstring of each function. It also refuses a signal passed as None. `given=None` names the function of the same quantity without it. The three modes left `MODES`, and the field `Mode.quantity` went with them. An estimate runs every quantity. `QuantityKind.figure` and `QuantityKind.summary` give the view of an estimate of several terms. `Call.several_terms` gives the count of networks (`networks_of(..., n_terms=...)`) and the check of the settings of a branched encoder. A quantity over time whose windows leave its conditioning group empty trains one term, as before. `engine._config_quantity` read the windows of transfer entropy from its config and is gone. `engine._with_grid_windows` read a missing window from the grid. Every function now takes its windows as arguments, so it is gone as well. A script compared the 16 cases of the snapshot that ran one of the three modes with the snapshot before the file changed. Only the mode differed, so the cases give the same numbers through the functions. Two scripts rewrote the calls: the calls of the named functions and every group written as a string or a dict in h1, and 403 calls of `run()` in h2. About 40 calls passed the mode or the config through a helper or a variable and were rewritten by hand. The calls that loop over all modes keep `run()` with the mode as a variable until A-13. The tutorials changed 21 calls in five notebooks and the pages 23. The stored outputs of the cells stay until P-13 runs the notebooks (rule 7). The lines that print a direction were 9 in 3 files, where the plan counted 29 in 5. They now name the source and the target. `QuantityKind.signals` gives the words of the call for a message about a stream, such as `source`. `conditional_mi()` records `conditional_mi` in `params['quantity']`, as the other functions record their names. A refusal of a request names `mode='estimate'` for a call of a function until A-13 names the function. `call_forms.py` still runs. It reads 94 calls of `run()` after the step, where it read 549, because the other calls now call `mi()` and `conditional_mi()`. Its translator of the calls of today does not read these two functions.

### A-03 `lag` and `pairwise` are arguments of the functions that allow them

**Decided.** The owner decided this form on 3 Dec 2026, in the second answer.

**Why.** `mode='lag'` needs a second argument, `lag=nmi.Lag(lag_range=...)`, and without it the
call is an error. `Lag` has two fields, and each of its uses sets `lag_range` only. `Pairwise`
has one field and no use, because `mode='pairwise'` runs without it. Both analyses are the plain
procedure, run at each lag of a list or for each pair of channels (`plan/part2/README.md`,
"`mode` and the classes of the analyses").

**Change.**
1. `mi`, `conditional_mi`, `transfer_entropy` and `conditional_transfer_entropy` take `lag=0`.
   A number estimates the quantity at that lag. A list estimates it at every lag of the list.
   The list is a key of the grid (E-10), so `lag=range(-10, 11)` and
   `sweep_grid={'lag': range(-10, 11)}` are one request.
2. The same four functions take `pairwise=False`. `True` takes every pair of channels, and a
   list of pairs takes those pairs.
3. With `pairwise` the second signal may be left out. The pairs are then pairs of channels of the
   one recording. A call without a second signal and without `pairwise` stops, as in "mi() needs a
   second signal `y`. With one signal, pairwise=True estimates every pair of its channels." A
   function with a direction takes the one recording alone by position, as in
   `transfer_entropy(spikes, history_window=5, pairwise=True)`. A call that passes the recording
   together with `source` or `target` stops. The parameter of the recording is called `x` in the
   signature, as the first signal of every function without a direction. The author chose the name,
   and the owner has not been asked about it. This is one of the two rules between two arguments.
   The other one is the rule that a call writes its step in one way (W-12 and A-15).
4. `lag` and `pairwise` can be combined, as in
   `transfer_entropy(spikes, history_window=5, pairwise=True, lag=[0, 1, 2])`.
5. The table of E-08 decides which functions list the two arguments. Its entries for a quantity
   of several terms are marked "check". A function whose entry fails the check does not list
   the argument, and `OWN` in `call_forms.py` is corrected.
6. Delete the classes `Lag` and `Pairwise`, the arguments `lag=nmi.Lag(...)` and
   `pairwise=nmi.Pairwise(...)` of `run()`, and the modes `'lag'` and `'pairwise'`.

**The cut to the same number of rows, decided on 4 Dec 2026.** `Lag(equalize_n=True)` cuts
every lag to the same number of samples (config.py:346). No test and no tutorial sets it, but
two reference pages describe it. In the thirteenth answer the owner decided that the cut stays
and becomes an option of every sweep that changes the number of rows. E-10 builds it into the
one preparation loop. This step makes it the argument `equalize_rows=False` of every function,
beside `sweep_grid`. The owner agreed to the name and to the place in the fourteenth answer.
With `equalize_rows=True` every point of a sweep keeps as many rows as the point with the
fewest rows has. A point keeps its first rows, as a lag does today (analysis/lag.py).
`plan/part2/names_readings.jsonl`, `SHARED` in `call_forms.py` and `OWN_VERBS` in
`names_grammar.py` contain the name.

**The two orders of a pair, decided on 4 Dec 2026 in the fourteenth answer.** The value of a
quantity such as transfer entropy depends on the order of its two signals, so one estimate cannot
fill both entries of a pair. Today `pairwise` estimates each pair of plain MI once and mirrors the
matrix. `plan/part2/README.md` compares three answers in the part "Two directions and `pairwise`".
The owner chose answer A. It has three parts, the first three points below. The fourth point names
the keys of the result. The points write the switch of the two directions with its final name
`both_directions`. The argument is `bidirectional` until N-02 renames it (rule 1 of this phase), so
this step writes `bidirectional` in the code, in the line of the log and in its tests.
- For a quantity whose value depends on the order, `pairwise=True` estimates each pair once,
  from the channel with the smaller index to the other one. It mirrors no matrix (E-08,
  item 5), so half of the matrix stays empty. The line of the log about the call names
  `both_directions`.
- `both_directions=True` also estimates the other order of each pair. The matrix is then
  full. The result gives the directionality index of each pair. The switch means for a pair
  what it means for two signals.
- A list of pairs is estimated as it is written, so `pairwise=[(3, 0)]` is the transfer from
  channel 3 to channel 0. The author reads the answer for a list with the switch in the same
  way. The call then also estimates the other order of each pair of the list.
- The result of such a call names the two channels of a pair `channel_source` and `channel_target`,
  the words of the call (`names.md`, "Keys of `pairwise` and of `nmi.coding_precision`"). The result
  is new in this step, so its keys have these names from this step (rule 1). A pairwise result of
  `mi` or of `conditional_mi` keeps its keys of today until N-06. The author named the two keys by
  the rule that the side is the last word of a name. The owner has not been asked about them.

**Tests.** `mode='lag'` appears 21 times in 11 test files and `mode='pairwise'` 19 times in 7.
`Lag(` appears 20 times in the tests. Add a test that `lag=[1, 2]` and `sweep_grid={'lag': [1, 2]}`
give the same result, a test of `lag` together with `pairwise`, and a test of the message for one
signal without `pairwise`. Add a test that the cut to the same number of rows gives every point of a
grid over `window_size` the same number of rows. Add three tests of `transfer_entropy` with
`pairwise`. The first checks that `pairwise=True` fills the entries from the smaller index to the
larger one and no other entry. The second checks that `both_directions=True` fills every entry
outside the diagonal and gives the index of each pair. The third checks that `pairwise=[(3, 0)]`
returns the estimate that a call with channel 3 as `source` and channel 0 as `target` returns with
the same seed, under the keys `channel_source` and `channel_target`. Add a test that a recording
passed together with `source` stops.

**Pages.** 12 lines of the pages name `mode='lag'` and 7 name `mode='pairwise'`.

**Done when.** `nmi.mi(x, y, lag=range(-3, 4))` returns one estimate for each lag,
`nmi.mi(x, pairwise=True)` returns one for each pair of channels, and `nmi.Lag` does not exist.

**As executed.** The step ran in two parts. h1 made `lag` an argument and a key of the grid, gave every function `equalize_rows` and removed the mode `'lag'` with `Lag`. h2 made `pairwise` an argument and removed `Pairwise` with the mode `'pairwise'` of `run()`. The procedure of the pairs stays in `MODES` for the engine. Its field `Mode.argument` names the argument that asks for it, so `run()` refuses it as a mode until A-13 removes `mode`. A list of lags is a key of the grid, so each lag is a configuration of the result. Before the step, a lag was an axis within one configuration. The five cases of the snapshot with a lag gave every value of their old records, lag by lag, and were recorded again in the new form. The four cases with pairs give the numbers of their records unchanged. `equalize_rows` counts the rows of each point of a grid on its plan before any training (`engine._equalized`) and passes the smallest count to every point. The pairs of a quantity with a direction build the rows of each pair from its two channels (`pairwise._offset_pairs`), because rows built from every channel would keep every channel in the past of the target. For point 5 of the change (the check of E-08), `conditional_mi` and `conditional_transfer_entropy` ran with a list of lags and with `pairwise=True`, so the four functions list both arguments. The test of a recording together with `source` is in `tests/test_pairwise.py`. `tests/test_call_forms.py` checks its message. The step also removed `lag=` from `Results.animate()`, because a lag is now picked by `config_id`.

**After the review.** The review of phase A (8 Dec 2026) found that a lag did not move the channels of the pairs of one recording. A lag moves X against the other signals of a call. One recording has no other signal. A-03 h3 gives such a call a copy of X as Y under a lag, so the lag moves X against the copy. A pair of one recording at a lag now equals the call on its two channels at that lag. A lag makes the two orders of a pair differ, so `mi` and `conditional_mi` estimate both orders of each pair under a lag. The declaration of the pairs has the field `pairs_of_channels`, because no module branches on the name of an analysis (`tests/test_mode_registry.py`).

### A-04 `permutation` is one argument

**Why.** The permutation test is set by five flat arguments of `run()` (run.py:763-767), while
every other group of settings is a config. Its settings are validated in two places
(run.py:1140-1143 and 1278-1286), and B-03 added the missing check of `n_permutations`.

**Change.**
1. Add the group `Permutation` with the fields `n_permutations`, `shuffle_method`,
   `min_shift_fraction` and `warn_permutations_below`, and one schema `PERMUTATION_SETTINGS` in
   `defaults.py` with their types, bounds and defaults. The group is new, so its fields have the
   names of `names.md` from the start. Today they are the flat arguments `n_permutations`,
   `permutation_shuffle`, `permutation_min_shift` and `min_permutations`.
2. `run(..., permutation=False)` and every named function take `True`, for the defaults, or a
   `Permutation`. A dict in its place stops the call. Remove the five flat arguments.
3. Validate the settings against the schema in one place.

**Decided on 4 Dec 2026.** `n_permutations` is 25 by default (thirteenth answer). Today it is
10. `warn_permutations_below` is 20 by default (fourteenth answer). Today the call warns below
100 permutations, so a call with the new default of 25 would warn about its own default. With n
permutations the smallest p-value that the test can report is 1/(n + 1). It is below 0.05 from
20 permutations on.

**Numbers.** A call that asks for the test with its default runs 25 permutations in place of
10, so its p-value changes.

**Tests.** `permutation_test=` appears 32 times in 6 test files. Rewrite those calls.

**Pages.** 15 lines in four reference pages, and a new table in `reference/PARAMETERS.md`.

**Done when.** `inspect.signature(nmi.run)` has no parameter that starts with `permutation_`.

**As executed.** `config.STEPS` gained the step `permutation`, so `check_form` refuses a dict in its place with the message of `call_forms.py`. `None` stops the call as well, as for `rigorous`. Every named function takes `permutation=False` beside `rigorous` and checks both under its own name. `SHUFFLE_METHODS` in `defaults.py` names the two shuffles. The schema keeps the keys of the other schemas (type, bound and default), and `check_permutation_settings` adds the two rules that a bound cannot state: the known shuffles and a share below 0.5. The engine resolves the settings with `resolved` and checks them before any work. The record of a call, `Call.permutation`, holds them under the names of the group, and `permutation_nulls` takes `shuffle_method` and `min_shift_fraction`. Two library messages named `permutation_test=True` and now name `permutation=True`. The cases of the snapshot set `n_permutations=3`, so the new default changed none of them.

### A-05 `history_window` and `future_window` name every window in time

**Why.** The length of the past is called `k` in five functions, `history_window` in two and
`h` in one. The length of the future is `future_k` in one function and `prediction_horizon` in
`te_spec`, where it is the number of future steps (analysis/transfer.py:41).
`transfer_entropy()` and `conditional_transfer_entropy()` take it as the keyword
`prediction_horizon` since step B-14 of Part 1 (quantities.py:683-687), and `predictive_information`
forces the future to the length of the past.

**Change.** Rename the arguments as in the table. Every window counts whole steps. `window_size` of
the five functions that cut windows is no window of this table. It keeps its name and its unit
(A-15).

| Function | Today | At the end |
|---|---|---|
| `active_information_storage` | `k`, `future_k=1` | `history_window`, `future_window=1` |
| `predictive_information` | `k` | `history_window`, `future_window=None` |
| `cross_predictive_information` | `k` | `history_window`, `future_window=None` |
| `transfer_entropy`, `conditional_transfer_entropy` | `history_window`, `prediction_horizon=1` | `history_window`, `future_window=1` |
| `instantaneous_exchange` | `k` | `history_window` |
| `directed_information_rate` | `k` | `history_window` |
| `mi_rate` | `h`, `half_width` | `history_window`, `half_width` |

1. A `future_window` of `None` takes the value of `history_window`.
2. Rename the argument `prediction_horizon` of `te_spec` to `future_window`, and the arguments
   of the `_spec_*` functions (quantities.py:400-440).
3. A window may be a list, and the list is a key of the grid (E-10). Several lists give every
   combination of their values. `mi_rate` refuses two lists today (quantities.py:875-881), and
   E-08 lifts that refusal. The name of the argument is the column of the result.

**Tests.** The five functions that take `k` are called 76 times in 10 test files, and `mi_rate` 21
times in 6. `prediction_horizon` appears 23 times in 3 test files and `future_k` once.

**Pages.** Four tutorial cells, all in `03_Which_Quantity`, and about 17 lines of the reference
pages. `reference/THEORY.md` can keep `k` as a symbol in its formulas if it says which argument sets
it.

**Done when.** `grep -rn "future_k\|prediction_horizon" neural_mi/` shows nothing, and no named
function has a parameter called `k` or `h`.

**As executed.** The kinds of quantity, their specs, the nine functions and `te_spec` take the new names. `resolve_quantity` reads a list for every window of a quantity, so a list of `future_window` runs every value as a key of the grid, as a list of `history_window` does. `future_window` of `predictive_information` and `cross_predictive_information` is unset by default and then takes the length of the past. A script renamed the keywords of the calls of the nine functions in 18 test files, and the tests that read a column, a key of the grid or a message were edited by hand. The test that refused a list of `prediction_horizon` now checks that 0 and 1.5 stop and that a list runs. The snapshot case `named_active_information_storage_list_of_k` was recorded again after a script compared it with the snapshot under the old column name. Every table and every other part was equal. The docstring of `mi_rate` said that two lists raise, and E-08 had lifted that refusal. `grep -rn "future_k\|prediction_horizon" neural_mi/` shows nothing, and no named function has a parameter called `k` or `h`.

### A-06 `sweep_grid` works with every analysis, and `mode='sweep'` goes

**Why.** `estimate` refuses a `sweep_grid` and `sweep` requires one (analysis/modes.py:775-781).
Every other mode takes a grid without changing its name, and the named functions already choose
between the two by whether a grid is present (quantities.py:118 and 670). As a result
`active_information_storage(x, k=5)` reports the mode `'estimate'` and `k=[5]` reports `'sweep'`
for the same number. After E-08 and E-10 a grid is a modifier of every analysis.

**Change.**
1. `MODES['estimate']` accepts a grid, and `'sweep'` is removed.
2. A result with one configuration and one repeat is shown as a training curve. A result with
   more is shown as the table of a sweep.

**Tests.** `mode='sweep'` appears 50 times in 21 test files. `tests/test_results.py:89` asserts the
printed name of the mode and follows.

**Pages.** Eight cells in three notebooks and seven lines of the reference pages. State in
`reference/USING.md` the three kinds of key that a grid accepts: a setting of the network or of
the training, a setting that changes the rows, and a parameter of the quantity.

**Done when.** `nmi.run(x, y, sweep_grid={'run_id': range(3)})` runs with the default mode.

**As executed.** `MODES['estimate']` ranks its configurations and names the summary of a sweep. The entry `'sweep'` is gone. The shape of a result sets its overlay in `compare()` (`assemble.shown_as`). A result of several configurations overlays its MI over the swept key. A result of one configuration keeps the overlay of its view, the training curve or, with `rigorous=True`, the extrapolation. A script ran the done-when call and `compare()` on an estimate of one configuration and of two, each with and without `rigorous` (all four overlays drew). It also ran a grid over `lag`, a grid over `window_size` and `transfer_entropy(x, y, history_window=[2, 4])`, the three kinds of key that `USING.md` now names. Each gave two configurations. The plan says that a result of more than one configuration or repeat is shown as the table of a sweep. The code keeps what `mode='sweep'` did. One configuration with several repeats draws the training curve of each repeat. Its summary gives the spread over the repeats. The best configurations appear in the summary from two configurations on. `USING.md` describes this behaviour. The message of `best` for another analysis names `mode='estimate'`. The four cases of the snapshot that ran `mode='sweep'` (`sweep_repeats`, `sweep_window_sizes`, `sweep_two_workers` and `named_active_information_storage_list_of_k`) record `mode='estimate'`. A script compared each case with the snapshot before the file changed. Only the mode differed. `mode='sweep'` left 62 places in 26 test files (the plan counted 50 in 21) and eight cells of tutorials 02, 04 and 05. Six of these cells keep stored outputs that print the old call. P-13 runs the notebooks and replaces them (rule 7). 459 of the 549 calls of `run` in the tests fit the new form of `call_forms.py`, where 466 did before. The seven calls that left this count lost `mode='sweep'` and pass a dict with `**` that the parser cannot read, so the parser can no longer rule out a mode in the dict.

### A-07 A result names its quantity, lists its keys and shows what separates its best configurations

**After Part 1.** Step C-04 of Part 1 made `summary()` print the quantity (results.py:701-703), so
item 2 is the line in `__repr__` only. The docstring of `to_json` already names `save` and `load` as
the pair that restores a result (results.py:973-979), so item 5 is done. `keys()`, the column for
the gap and `best` on any result with several configurations remain.

**Why.** `Results.get(key)` searches four tables (results.py:529-583), and nothing lists the
keys that exist. The representation of a result shows its mode and not its quantity.
`Results.best` is a property, so it is read without brackets (results.py:583-584). It already
ranks the configurations of a sweep by their held-out MI and returns
the ones that the held-out rows cannot tell apart from the best (results.py:584-617). The
held-out value is the one that the bound guarantees, so this ranking has a basis in theory. No
theory chooses among the configurations that the ranking cannot tell apart, and the table gives
the user nothing to choose by.

**Change.**
1. Add `Results.keys()`. It returns the keys that `get` can read, grouped by the table that
   contains them.
2. Show the quantity's name and symbol from `view` (E-11) in `__repr__`. `summary()` prints the
   quantity since Part 1 (results.py:701-703).
3. Add to the table of `best` the gap between the training value and the held-out value of
   each configuration, and its number of parameters where the runs record it. Keep the order by
   held-out MI, and apply no rule to the configurations that cannot be told apart. Say in the
   docstring that the smallest gap and the smallest network are two reasonable ways to choose
   among them, and that neither has a basis in theory.
4. Let `best` work on any result with more than one configuration, whatever its analysis.
5. Part 1 did this item. The docstring of `to_json` says that it exports a result and that `save`
   and `load` are the pair that restores one (results.py:973-979).
6. A result records no mode (A-13). Its figure and its summary follow the quantity and the keys
   of its grid: a curve for a list of lags, a matrix for pairs of channels, a training curve
   for one configuration with one repeat, and the table of a sweep otherwise. `view` of E-11
   carries the choice.

**Done when.** `set(result.keys())` equals the set of keys for which `result.get` succeeds, in
a test over every case of the snapshot, and the table of `best` has a column for the gap.

**As executed.** The step ran in two parts. h1 added `Results.keys()`, the quantity and its symbol in the representation and the column `train_minus_held_out` of `best`. Readers of `names.md` took a gap for a stretch of time, so the column says what it computes: the estimate minus the held-out MI. The runs record no number of parameters of a network, so the table has no column for it. `best` works on a result of any analysis whose rows record a held-out MI, and the flag `ranks` of `Mode` and of the view went. `tests/test_characterisation.py` checks `keys()` on every case of the snapshot, also on a machine whose numbers it skips. h2 removed the mode of a result. `params['function']` names the function of the call, and the representation, the summary and the names of the files of `save` and `to_json` read it. `compare()` checks that its results draw the same overlay. The view chose the figure and the summary before this step, so item 6 changed no figure. A result of one configuration with several repeats still draws the training curve of each repeat, as A-06 left it. The snapshot dropped the mode of its 65 cases, and every case gave its numbers unchanged.

### A-08 The public names of the package

**Why.** `__all__` exports `utils`, `validation` and `results` as public modules
(neural_mi/__init__.py:45-75), and no page documents a use of them. `Results.plot` calls
`plot_sweep_heatmap` and `plot_sweep_bar` (results.py:783-818), but `visualize/__init__.py` does not
export them. The pages reach `create_dataset` through `neural_mi.data.handler`.

**Change.**
1. Remove `validation` and `results` from `__all__`. L-05 already removed `utils`.
2. Export `build_offset_arrays` from `neural_mi.data`, beside `create_dataset`. The package exports
   `create_dataset` there today. Three places import it from `neural_mi.data.handler`:
   `reference/USING.md` (1034 and 1042) and one cell of tutorial 04. Point them to `neural_mi.data`.
3. Export the two sweep plots from `neural_mi.visualize`.
4. List every public name in `docs/source/api_reference.rst`. `Preprocessing` is missing today.
   Add to `tests/test_docs_drift.py` a comparison of `neural_mi.__all__` with the names of that
   page. A later step that adds or renames a public name then has to follow on the page, as
   N-01, N-07 and A-11 do.
5. At the end of phase A the package exports fourteen functions that estimate, the ones of `OWN` in
   `call_forms.py`. It exports the three classes of a signal (`Continuous`, `Spikes` and
   `Categorical`), six groups of settings (`Preprocessing`, `Model`, `Training`, `Split`,
   `Estimator` and `Output`) and the two classes of a step (`Rigorous` and `Permutation`). One of
   the fourteen functions is still called `offset_quantity` (rule 1). N-01 adds the seventh group,
   `Evaluation`.

**Done when.** Every name of `neural_mi.__all__` appears in `docs/source/api_reference.rst`, and
the new test passes.

**As executed.** `results` and `validation` left `__all__`, and so did their imports in `neural_mi/__init__.py`. The modules stay importable. The pages already imported `create_dataset` from `neural_mi.data`, so item 2 changed one call of `build_offset_arrays` in `reference/USING.md`. The API page names each public name with a directive of its own. The functions of the quantities had come from `automodule:: neural_mi.quantities`, and the exceptions from `automodule:: neural_mi.exceptions`. Each of them now has its own directive, so the test reads every name from the page. The package exports the fourteen functions, the three classes of a signal, six groups and the two steps of item 5.

### A-09 The generators return one form

**Decided.** The owner agreed on 4 Dec 2026, in the thirteenth answer, that this step is
executed. The step was optional before.

**After Part 1.** The branch at generators/oracle.py:1002-1006 can be reached. `generate_xor_pair`
takes `seed=0` by default, and a call with `seed=None` runs the branch. The docstring says that the
default is `None`. Item 3 therefore decides first what `seed=None` means for this generator, and
then removes the branch or corrects the docstring.

**Why.** The nine `generate_*` functions return three shapes of result. Two return `(x, y)` without
the exact MI, six return `(x, y, mi)`, and `generate_shared_latent_gaussian` returns the data with
an oracle. Four default to torch tensors and four to numpy arrays. The size argument is called
`n_samples`, `n_windows` or `T`.

**Change.**
1. Return `(x, y, mi)` from every generator of a pair, with the exact value in bits. Keep the
   oracle form of `generate_shared_latent_gaussian`.
2. Return numpy arrays by default.
3. Delete the unreachable fallback at `generators/oracle.py:1002-1006` and the assignment that
   does nothing at line 1081, and correct the annotation at line 514.

**Pages.** Every tutorial builds its data with a generator, so each needs an edit.

**Done when.** A test calls every generator and checks the form of what it returns.

**As executed.** `generate_correlated_gaussians` and `generate_nonlinear_from_latent` return the exact MI as their third value. With `return_latents=True`, the two latents follow it, as `x, y, exact, z_x, z_y`. The four generators with `use_torch` return numpy arrays by default. A call of `generate_xor_pair` with `seed=None` draws from `np.random.default_rng(None)`, as the other generators do. The branch that read the global state of numpy went. The docstring gives the default 0. This reading of `seed=None` is the author's. The size argument keeps its three names (`n_samples`, `n_windows`, `T`), because the change of the step does not list them. The quickstart of the README prints the third value in place of the written 2.000. Its output is unchanged (estimate 1.986 bits, exact 2.000 bits). The tests that need tensors pass `use_torch=True`. Tutorials 01, 02 and 05 unpack the third value. Their cells were edited and not run (rule 7). No number of the snapshot changed, because no case of the snapshot calls a generator.

### A-10 A Gaussian estimator gives the cheap linear answer

**Decided.** The owner agreed to the estimator on 4 Dec 2026, in the thirteenth answer. The
owner added that the estimator behind the copula transform or behind linear encoders gives
more estimators of other toolboxes. Item 7 uses the first half of that remark. The second half
is an idea of the ideas file and no step of this plan (`IDEAS.md`, "Preprocessing, embedding
and objective as separate choices").

**Why.** Every estimate that the library makes today trains a network or searches for nearest
neighbours. A user has no cheap answer to compare it with, and `plot_cross_correlation` (deleted
in X-08) was the only trace of one. The cheap counterpart of `I(A; B | C)` is the information
between Gaussian variables that have the covariance of the rows. It has a closed form in the
determinants of three or four covariance matrices and takes milliseconds. The estimators that
train nothing already have a place in the registry (R-03), so this estimator needs no path of
its own.

The estimator reads the same rows as the trained estimators, and this settles what it means for
each kind of data. A row is treated as one vector. For a row that is a window, the vector is the
flattened window, so the covariance contains the cross-covariance at every lag inside the
window. The estimator is never computed on the samples before windowing, because the rows define
the quantity. On one channel and one sample per side it is `-0.5 * log(1 - r**2)`, where `r` is
the correlation coefficient. On several channels it is the same sum over the canonical
correlations. With a conditioning group it uses the partial correlations given that group.
Check the statement for transfer entropy before it is written in the pages: for Gaussian
variables the value is half the Granger causality statistic.

**Change.**
1. Add `estimators/gaussian.py` with `gaussian_mi(x, y)` and `gaussian_cmi(x, y, z)`, computed
   from the log-determinants of the covariance of the flattened rows.
2. Add a small ridge to each covariance before its determinant, as an option of the estimator,
   so that the logarithm stays finite when channels are nearly collinear.
3. Register it as `estimator='gaussian'`, with `trains_network=False` and `gaussian_cmi` as its
   conditional form. It then runs wherever `ksg` runs: with every quantity, with a list of lags
   (the cross-correlation function, in bits), with `pairwise` (the correlation map, in bits),
   with a grid and with the rigorous correction.
4. Refuse a call whose rows are not more numerous than the dimensions of a row, because the
   covariance is then singular and the ridge alone would decide the value. Warn when the rows
   are fewer than a multiple of the dimensions that is an option of the estimator, because the
   value is then biased upward. A window of many samples reaches this limit quickly, since the
   dimension of a row is the number of channels times the number of samples in the window.
5. Warn when a stream is given as spike times, because the covariance of padded spike times
   has no meaning.
6. Give a call a way to compute the Gaussian value beside a trained estimate on the same rows.
   A grid over the name of the estimator is the first candidate, because it needs no new
   option. Establish first that such a grid runs with a trained and an untrained estimator. If
   it does not, add the Gaussian value as one more column that every task writes when an output
   setting asks for it.
7. Add no rank option to the estimator. The copula transform of `nmi.Preprocessing` maps each
   channel through its ranks to a normal variable. It is `Preprocessing(channel='copula')`
   today and `channel_transform='copula'` after phase N. The transform reaches an estimator
   that trains nothing. `ksg` without its own rank map reads 0.118 bits on a signal with a
   heavy tail and 0.754 bits behind the transform. The exact value is 0.750 bits
   (`plan/part2/established/thirteenth_answer_facts.py`, part 2). Add a test of the Gaussian
   estimator behind the transform on such a signal. Say in the pages that the two together are
   the Gaussian-copula estimate.
8. Name each option by the rules of `names.md`. The author suggests `ridge_fraction` for a ridge
   that is a share of the mean variance, and `warn_rows_per_dimension_below` for the multiple.
   The owner has not seen these names. Add each option as a line without `today` to
   `plan/part2/names_readings.jsonl`, run `names_grammar.py`, and add the options to the entry
   `'gaussian'` of `ESTIMATOR_OPTIONS` in `call_forms.py`. Until N-05 an option is a key of
   `params`, as in `Estimator(name='gaussian', params={...})`.

**Tests.** Compare the estimator with the exact value of `LatentGaussian` on Gaussian data, for
plain MI, for a conditional quantity and for transfer entropy. Add one snapshot case.

**Pages.** Add the estimator to `reference/PARAMETERS.md`. Add a short section to
`reference/USING.md` that advises running it first and says what it equals for each kind of
rows.

**Done when.** `nmi.mi(x, y, estimator=nmi.Estimator('gaussian'))` returns the exact value on
Gaussian data within sampling error, and the same call with `lag=range(-3, 4)` returns a curve.

**As executed.** `estimators/gaussian.py` holds `gaussian_mi` and `gaussian_cmi`. The registry marks the estimator with `reads_covariance`, and the engine warns about padded spike times for such an estimator. A grid over `estimator_name` with `'infonce'` and `'ksg'` already ran before the step, so item 6 adds no column. The test runs the grid with `'smile'` and `'gaussian'`. The defaults of the two options are the author's choice: 1e-6 for `ridge_fraction` and 10.0 for `warn_rows_per_dimension_below`. The owner has seen neither the names nor the defaults. A script compared half the Granger causality statistic with the Gaussian transfer entropy on the same rows of the oracle and found 0.006284 nats for both (`established/gaussian_transfer_entropy_is_half_granger.py`). The estimate of plain MI on the oracle with phi=0.9 spread by 0.0046 bits over five seeds at 20000 samples and by 0.0007 bits at 200000, around the exact 0.0781 bits. The tests therefore use 100000 samples and a tolerance of 0.005 bits. The test behind the copula transform uses the signal of `established/thirteenth_answer_facts.py`, part 2. The new snapshot case is `gaussian_estimate`. `INTERNALS.md` described registries of the estimators that no longer exist and now describes `EstimatorSpec`.

**After the review.** The review of phase A found that the ridge did not cancel for collinear channels, because it was sized by the variance of each block. A channel with its copy gave 0.20 nats in place of 0.35. A-10 h2 puts one ridge on the correlation matrix of all the channels and reads every log-determinant from that matrix. The estimator also refuses a value of an option that it cannot use and a singular covariance without a ridge. The count of the networks of a call counted the estimates of `'gaussian'` and of `'ksg'` as networks. A commit of its own leaves an estimator that trains nothing out of the count.

### A-11 An encoder is chosen, loaded and frozen by three settings

**Decided.** The owner decided this form on 4 Dec 2026 (`names.md`, "The eighth answer of the
owner" and row 17 of "Suggestions that are more than a name"). The step comes after R-01 and
T-08. It is written with the names after the renaming, so it runs after N-08, as the last step
before phase P. The **Why** describes the code of today with the names of today. After N-02
`embedding_model` is `encoder`, `pretrained` is `use_pretrained_weights` and
`custom_embedding_cls` is `custom_encoder`, each with its `_y` form. `pytorch_predefined` has no
name after. It keeps its name until this step removes it.

**Why.** The value `'pretrained_backbone'` bundles three choices (models/embeddings.py:1002-1203).
The network comes from torchvision, by the name in `pytorch_predefined` or `'resnet18'`
(embeddings.py:1072). ImageNet weights are loaded when `pretrained=True`, and the default is
`False` (embeddings.py:1075, defaults.py:153). The network is always frozen, also with random
weights (embeddings.py:1131-1132), and a trainable MLP head maps its features to the embedding
(embeddings.py:1135). A user who writes `embedding_model='pretrained_backbone'` and nothing else
gets a frozen network with random weights, and no message says so. No setting trains a network of
torchvision, and no setting freezes an encoder of the user. Both blind readers read the value as
a network with trained weights.

**Change.**
1. *The network.* `encoder` takes the name of a network of torchvision beside the names of the
   library, as in `encoder='resnet18'`. The table of encoders (R-01) resolves a name that it does
   not contain through `torchvision.models.get_model`, and the validator accepts the same names
   (validation.py:46-47). A name that neither knows stops the call. The message lists the
   encoders of the library and says that every name of `torchvision.models.list_models()` is
   accepted. A name of torchvision without torchvision installed stops, and the message names
   the extra `vision` (pyproject.toml:53). The message of today names the class and
   `pip install torchvision` (embeddings.py:1066-1070), so rewrite it.
2. Remove the value `'pretrained_backbone'` and the setting `pytorch_predefined` (config.py:87
   and 120, defaults.py:129 and 152, utils.py:38 and 523, validation.py:47, analysis/task.py:242,
   models/decoders.py:584). The check of a 4-D input warns for an encoder that does not keep the
   two spatial dimensions (analysis/task.py:242 and 270-277, the attribute `image_input` since
   R-01). Every network of torchvision counts as an encoder of images there, so
   `encoder='resnet18'` on images raises no such warning. A `custom_encoder` is not checked, as
   today.
3. *The weights.* `use_pretrained_weights=True` loads the default weights of the network, as
   `weights='DEFAULT'` does today. Each encoder declares whether pretrained weights exist for it,
   as one more attribute beside the ones of R-01. For an encoder without them the call stops
   before any training, and the message names the encoders that have them. The same is true of
   `custom_encoder`, because a network of the user loads its own weights when it is built. Check
   with torchvision how to ask whether a network has weights (`get_model_weights`).
4. *What is trained.* `freeze_encoder=True` sets `requires_grad=False` on every parameter of
   the encoder and keeps the encoder in eval mode during training, as the backbone class does
   today (embeddings.py:1192-1203). The library trains a head on top of it. This is the MLP head
   that the backbone class builds today, with `hidden_dim`, `n_layers` and `embedding_dim`
   (embeddings.py:1135). Move the freezing and the head out of the backbone class into one
   wrapper that takes any encoder. The switch then works with every encoder of the table and
   with `custom_encoder`. The head reads the size of its input from the output of the encoder.
5. A network of torchvision keeps its channel adapter, its global pooling, its handling of an
   input of another size and its head (embeddings.py:1080-1190). Without `freeze_encoder` the
   network is trained with them.
6. Both switches are off by default. A Y side with an encoder of its own (`encoder_y` or
   `custom_encoder_y`) has the switches `use_pretrained_weights_y` and `freeze_encoder_y`, and
   both are off unless set. A Y side without an encoder of its own is built like the X side,
   with the switches of the X side. Add the two fields to `Model` (config.py:84-124) and to the
   keys that the Y side reads (utils.py:766-767).
7. A frozen encoder with random weights warns, and the call runs. The message says that the
   encoder is frozen with random weights and names `use_pretrained_weights`.
8. Rename the class `PretrainedBackboneEmbedding` to `TorchvisionEncoder`, because its network
   can now be trained and its weights can be random. The owner agreed to the name on 4 Dec 2026,
   with `BaseEncoder`, `LRUEncoder` and `BranchedEncoder` of N-07.
9. On the pages the head of this step is "the head of the encoder". The hybrid critic has a head
   of its own, with the settings `hidden_dim_head` and `n_layers_head`.

**Tests.** `tests/test_pretrained_backbone.py` names the old form 13 times, `tests/test_models.py`
14 times, `tests/test_decoders.py` 3 times and `tests/test_grid_contract.py` once. Rewrite those
calls. Rename the first file to `tests/test_torchvision_encoder.py`, with its line in
`reference/TESTING.md`. The tests of today pass `pretrained=False` so that no weights are
downloaded, and the new tests download nothing either. Add these tests, each skipped without
torchvision where it needs it.
- With `encoder='resnet18'`, a parameter of the network changes after one training step.
- With `freeze_encoder=True`, no parameter of the encoder changes and its BatchNorm statistics
  stay, for `'resnet18'`, for `'mlp'` and for a class of the user.
- `use_pretrained_weights=True` passes `weights='DEFAULT'` to a patched `get_model`.
- `use_pretrained_weights=True` with `'mlp'` stops, and the message names `'resnet18'`.
- A frozen encoder with random weights warns.
- `freeze_encoder_y=True` freezes the encoder of the Y side only.
- No name of `torchvision.models.list_models()` equals a name of the table of encoders.
- A call on images with `encoder='resnet18'` raises no warning about the spatial dimensions.

**Pages.** `reference/USING.md` and `reference/MESSAGES.md` name the old form four times each,
`reference/PARAMETERS.md` twice and `reference/TESTING.md` once, in the name of the test file.
Tutorial `05_Estimator_And_Architecture` shows it in one cell. Add the six example calls of
`names.md` to `reference/USING.md`, and the renamed class to `docs/source/api_reference.rst`.

**Numbers.** A call with `'pretrained_backbone'` of today is written
`encoder='resnet18', freeze_encoder=True`, with `use_pretrained_weights=True` where it had
`pretrained=True`. It gives the numbers of today. A call with `encoder='resnet18'` alone is new:
the network is trained. No other call changes, because both switches are off by default.

**Done when.** `grep -rn "pretrained_backbone\|pytorch_predefined" neural_mi/ tests/ reference/
tutorials/` shows nothing, `nmi.Model(encoder='resnet18')` trains the network, and
`freeze_encoder=True` runs with `'mlp'` and with a class of the user.

**As executed.** `TorchvisionEncoder` is the class of the old backbone without the freezing. Its network trains by default. `use_pretrained_weights=True` passes `weights='DEFAULT'` to `get_model`. `FrozenEncoder` keeps any encoder fixed and in eval mode. An encoder names the part to freeze in the property `frozen_part`. `TorchvisionEncoder` names its network, so its channel adapter and its MLP head train as before and no second head is built. `BranchedEncoder` names the frozen parts of its branches, so the head that joins the branches trains. Any other encoder is frozen whole under a new MLP head. Points 4 and 5 of the change are read this way, because under this reading the old form keeps its numbers. `BaseEncoder` has the attribute `has_pretrained_weights`. `TorchvisionEncoder` sets it to `True`. In torchvision 0.29.2 all 80 networks of `list_models()` have default weights. The check still asks `get_model_weights` for each name. A class of the user stops with `use_pretrained_weights=True` unless it declares the attribute. A frozen class of the user does not warn, because it can load its own weights when it is built. `check_encoders` runs in `engine._estimate` for every configuration of a grid, before the data are checked. It replaces the entry of `encoder` in `ALLOWED_VALUES`, so `tests/test_registries.py` lists nine limited settings. The encoder resizes images to 224x224 for every network, so its warning says that it resizes them, in place of the size that the network expects. The warning about unread settings names the switches of Y when Y has no encoder of its own. Under `critic='concat'` it names the three new switches. The automodule of `neural_mi.models` lists `__all__`, where `TorchvisionEncoder` took the old name, so `docs/source/api_reference.rst` needed no edit. `FrozenEncoder` is not exported, because `freeze_encoder=True` builds it. `plan/part2/established/frozen_encoder_numbers.py` runs three cases with both forms. They give the same numbers to every digit. The search of the Done-when shows nothing in `neural_mi/`, `tests/`, `reference/` and `tutorials/`. One cell of tutorial 05 was edited and not run (rule 7). An agent reviewed the step, because it changes behaviour (the rule of the owner on reviews). It trained frozen encoders through every path that builds a critic and found no frozen value that changed. It reported eight points, and the commit after the step settles six of them. (1) An estimator that trains no network skips the checks of the two switches, so `nmi.Estimator('ksg')` with `use_pretrained_weights=True` runs. (2) The warning about unread settings counts the MLP head of a frozen encoder as a reader of the settings of an MLP, so `activation` beside a frozen GRU is read. (3) `list_models()` of torchvision gives 121 names, among them networks for detection, segmentation, video and optical flow. The library accepts the 80 classification networks of `list_models(module=torchvision.models)`, and the messages and the pages now say so. (4) Eight of the 80 networks failed to build with the class of today, because their children do not run in order: GoogLeNet, Inception v3, MaxViT and the five ViTs. When the children of a network fail on the probe image, the encoder runs the network's own forward with its last child replaced by an identity and its auxiliary heads switched off. A ViT then gives its class token, so it needs no pool. The networks that built before keep their construction and their numbers. (5) The page of messages named the wrong settings in the warning about frozen random weights for Y. (6) That warning says for a network of torchvision that its MLP head trains, with a channel adapter where the images need one. (7) A class that declares `has_pretrained_weights` and takes no `use_pretrained_weights` now leaves the switch unread with a warning. Point 8 stays: a `custom_critic` builds its own networks, so the switches that freeze are unread with it, as for any setting that its recipe does not name.

### A-12 `dimensionality` and `coding_precision` are functions of their own

**Decided.** The owner decided this form on 3 Dec 2026 and the names on 4 Dec 2026 (`names.md`,
"The function `nmi.dimensionality`"). On 5 Dec 2026 the owner decided that the six tuning numbers
of `dimensionality` become constants (`README.md`, "The sixteenth answer").

**Why.** The modes `dimensionality` and `precision` measure something other than an MI value.
The first reports a number of dimensions, and the second reports a scale. Both work on plain MI
only, and both refuse the rigorous correction and the permutation test (E-08). As modes of
`run()` they take their settings in a config class, `Dimensionality` with 18 fields and
`Precision` with 5. A parser reads 13 uses of `Dimensionality` that set 7 of its fields, and 12
uses of `Precision`.

**Change.**
1. Add the functions `dimensionality(x, y=None, ...)` and `coding_precision(x, y, ...)`. Their
   settings are their arguments. Until A-15 both take the group `processing`, as the other functions
   do. A-15 gives them `window_size`, `step_size` and `step_fraction`. The arguments are new, so
   they have their names after the renaming from this step (rule 1), and N-02 does not rename them
   again. `OWN` in `call_forms.py` lists them. The groups `nmi.dimensionality` and `nmi.precision`
   of `names_readings.jsonl` give the name of today beside each one. 11 of the 23 settings change
   their name and five keep it. Seven go: `ceiling_mi_fraction` (item 3) and the six tuning numbers
   (item 4).
2. Neither function lists `rigorous` or `permutation`. The one rule of A-02 (item 4) writes the
   message for a call that passes one, as in "dimensionality() takes no `rigorous`. It is an
   argument of every other function but coding_precision()."
3. `dimensionality` changes in three places that the owner decided on 4 Dec 2026.
   - Its ceiling threshold `ceiling_mi_fraction` goes. The function reads the threshold of every
     call, `Training(ceiling_fraction=...)` today and
     `Evaluation(warn_ceiling_fraction_above=...)` after phase N. Both are 0.85 by default.
   - The value `'index'` of the channel split goes. A list in `first_side_channels` selects that
     split.
   - The value `'temporal'` of the channel split is written `'lagged'`.
4. The six tuning numbers of `dimensionality` become constants of `analysis/dimensionality.py`.
   Without a list of sizes the function chooses the sizes that it fits. The six numbers are the
   constants of that choice. Everywhere else in the library a user gives a search range as one list,
   as in `nmi.Rigorous(n_chunks=range(1, 11))`. No other function has settings that shape its
   default list.
   - Six settings go: `grid_reach` (2.0), `grid_small` (10), `grid_medium` (20), `grid_points` (10),
     `reference_fill` (0.75) and `refit_reach` (4.0). They are arguments of
     `run_dimensionality_analysis` (dimensionality.py:435-440), entries of the schema
     (analysis/modes.py:860-871) and fields of the class (config.py:413-418). The module gets six
     constants with these values. `_default_grid`, the refit of the reference and the extension of a
     grid read them (dimensionality.py:271-287, 578-579 and 594-609).
   - The check that refuses `refit_reach * reference_fill <= grid_reach` goes
     (dimensionality.py:544-549). The constants pass it, because 4.0 times 0.75 is above 2.0.
   - `embedding_dims` and `reference_dim` are the search range that a user sets. Their default is
     written `'auto'`, the word of the library for a value that the library chooses (`names.md`,
     "Four rules for a value"). `None` means that the setting is not set, so it acts as `'auto'`.
     A list or a range in `embedding_dims` and a number in `reference_dim` act as they do today.
5. The final message and the summary of `dimensionality` name the next smaller size that was
   fitted, when the grid skipped sizes below the reading (`names.md`, the section on the
   function).
6. The procedure of `dimensionality` and its reference fit stay as they are. The owner confirmed
   the description of `names.md` on 4 Dec 2026. Item 4 changes no step of the procedure.
7. The result of `coding_precision` has the key `coding_precision` in place of `precision`.
8. Delete the classes `Dimensionality` and `Precision`, the arguments `dimensionality=` and
   `precision=` of `run()`, and the two modes.

**Tests.** `mode='dimensionality'` appears 29 times in 11 test files and `mode='precision'` 9
times in 3. `Dimensionality(` appears 15 times in the tests and `Precision(` 11 times. Three tests
of `TestEveryThresholdIsASetting` (tests/test_dimensionality.py:265-286) pass other values for the
six tuning numbers. `test_a_refit_that_could_shrink_the_reference_is_refused` goes with the check.
`test_the_grid_settings_size_the_grid` and `test_reference_fill_and_refit_reach` test the rule of
the default sizes, so they stay and set the constants with `monkeypatch`. `GRID` at the top of the
file reads the defaults of four of the six from the schema (line 24) and reads the constants
after this step.

**Pages.** 20 lines of the pages name `mode='dimensionality'` and 10 name `mode='precision'`. One
Markdown cell of tutorial 05 names `mode='dimensionality'` in two lines. No tutorial cell calls the
mode. `reference/PARAMETERS.md` loses the rows of the six tuning numbers (375-380). Its rows of
`embedding_dims` and `reference_dim` name some of the six (366 and 369). `reference/MESSAGES.md`
(961-972) and `reference/THEORY.md` (1083-1099) describe how the function chooses its sizes with the
names of the six. All three pages describe the rule with the numbers written out after this step.
Two items of the section `[1.0.0]` of the changelog name the six (CHANGELOG.md:65-67 and 419-420).
The step rewrites both for the constants.

**Numbers.** A call that sets `ceiling_mi_fraction` to another value than 0.85 would warn at
another threshold. No test and no tutorial sets it. A call that sets one of the six tuning numbers
would fit other sizes. No test, tutorial or page sets one in a call of `nmi.run`. The three tests
above pass other values to `run_dimensionality_analysis` and to `_default_grid`. No other number
changes.

**Done when.** `nmi.dimensionality(x, y)` and `nmi.coding_precision(x, y, corruption_levels=...)`
return a result, `nmi.dimensionality(x, y, rigorous=True)` stops with a message, and
`nmi.Dimensionality` does not exist.

**As executed.** The step ran in two parts. h1 added the two functions, removed `Dimensionality`, `Precision`, the arguments `dimensionality=` and `precision=` of `run()` and the two modes of `run()`, renamed the eleven settings, made the six tuning numbers constants and made `'auto'` the default of the search range. The procedures stay in `MODES` for the engine. The field `Mode.function` names the function that runs each one. `run()` takes the procedure and its settings through the private arguments `_procedure` and `_settings` until A-13. A message names an analysis the way a call asks for it (`modes.named`), so a message of the two functions names `dimensionality()` or `coding_precision()`. The arguments of the two functions are no keys of a grid, because `GRID_ARGUMENTS` of `call_forms.py` gives a grid the windows, the steps and the lags of a function. A call that gives `first_side_channels` together with another `channel_split_method` stops, because the two arguments ask for two splits. This rule is the author's reading of item 3. The refusal of a custom split now follows `channel_split_method='lagged'`. Before, it followed the lag setting even under the random split, where nothing moves. The tests that passed other values for the six numbers set the constants with `monkeypatch`. `test_a_refit_that_could_shrink_the_reference_is_refused` went with the check. `test_mode_config_keys_are_valid_mode_kwargs` and `test_stray_mode_config_warns` went with the classes. The snapshot case of `dimensionality()` gave its record unchanged. The two cases of `coding_precision()` gave every value of their records under the renamed key and were recorded again. h2 added item 5 with `results.next_smaller_fitted`. The function needs no new key of the result.

**After the review.** The review of phase A found that `dimensionality()` of one record of spikes, or of one continuous record with timestamps, failed. Both failed in the old form as well. A-12 h3 gives Y without data the clock of X and splits a list of spike trains into lists of spike trains. The lagged split gives both halves the times of the first half and refuses spike times.

### A-13 `run` and `mode` leave the public surface

**Decided.** The owner decided on 3 Dec 2026 that no public function is called `run`.

**Why.** After A-02, A-03 and A-12 no call outside the package names `run()` or a mode. A-15 has
removed `instantaneous_mi` and `block_mi`, so the package has fourteen functions that estimate when
this step runs. One entry called `run` mixes quantities and procedures. Its argument `mode` had to
be checked against eight config classes.

**Change.**
1. Remove `run` from `neural_mi/__init__.py` and from `__all__`. The function that the fourteen
   public functions call stays in the engine, under a name that the package does not export.
2. Remove the argument `mode` from that function. The procedure follows from the function that
   was called and from `pairwise`. The record of a call (E-12) keeps the name of the procedure
   for the engine.
3. Remove the code that checks a config against a mode. 33 lines of `run.py` read the record of the
   mode today (`grep -c -E "MODES\[|_spec\b" neural_mi/run.py`).
4. Rewrite the eight docstrings of the package that show `nmi.run(`.

**Tests.** Rewrite the tests that pass a mode as a variable. `call_forms.py` counts 23 such calls.
Add a test that the public surface (S-04) lists the fourteen functions and no `run`. One of the
fourteen is `offset_quantity` until N-07.

**Pages.** `reference/USING.md` presents the modes in its first sections. P-13 rewrites it
around the functions.

**Done when.** `hasattr(nmi, 'run')` is false, `nmi.mi(x, y, mode='lag')` stops as a call with any
unknown argument does, no message of the package names `mode` or `run` (principle 5), and `grep -rn
"nmi\.run(" --include=*.py --include=*.md --include=*.ipynb .` shows nothing outside `plan/` and
`CHANGELOG.md`.

**As executed.** `run` left `neural_mi/__init__.py` and `__all__`. The engine keeps the function under its name in `neural_mi.engine`, without the argument `mode`. Each public function passes its name to the engine through the private argument `_function` (`quantities._named`), so a message names the function that was called. `modes.named` names an estimate by that function, as in `transfer_entropy()`. Item 3 had little left after A-02, A-03 and A-12. The engine read the record of a mode in 4 lines, where the plan counted 33 in `run.py`. The check of `mode` against the declared modes and the refusal of `pairwise` for a measurement went, because no call can write them. The engine no longer checks the form of the groups, because every function checks them under its own name. The docstring of the engine function shows no call. The tests that called `nmi.run` call the functions, and `test_run_takes_no_mode_that_an_argument_or_a_function_asks_for` went with `mode`. The search of Done when still finds one line of `paper.md` and stored outputs of cells of tutorials 01, 02, 04 and 05. P-13 updates the examples of `paper.md` (its item 5) and replaces the outputs when it runs the notebooks (rule 7). `Results.mode` and the repr of a result keep the word until A-07. `reference/USING.md` presents the modes until P-13 rewrites it. No number of the snapshot changed.

### A-14 Repeats are a setting of the run

**Decided.** The owner decided this on 4 Dec 2026, in the fourth answer.

**Why.** A user asks for five repeats with `sweep_grid={'run_id': range(5)}`, and the pages call
the same thing a repeat. `run_id` is no setting of the library, and the key turns one estimate
into a sweep. A parser reads 95 keys of a sweep grid in the tests, the tutorials and the pages,
and 46 of them are `run_id`.

**Change.**
1. Every function takes `n_repeats=1`. Each configuration is run that many times. The repeats
   get the seeds that a grid over `run_id` gives them today.
2. `run_id` is no key of a grid any more. A grid that contains it stops like a grid with any
   unknown key.
3. A-06 says how a result with several repeats is shown. This step does not change it.

**Tests.** `run_id` appears 95 times in the tests. Rewrite the grids over it. The snapshot of
S-02 has a case with a grid over `run_id`. Rewrite that case with `n_repeats`. Its stored
numbers must not change. The old grid cannot run beside the new argument, because item 2 stops
it.

**Pages.** `run_id` appears 11 times in the tutorials and 27 times in the pages. The column
`run_id` of a result is renamed in N-06.

**Numbers.** Unchanged, by the case of the snapshot.

**Done when.** `nmi.mi(x, y, n_repeats=3)` returns three repeats, and no grid of the tests, the
tutorials or the pages has the key `run_id`.

**As executed.** Every function takes `n_repeats` among its shared arguments, after `sweep_grid`. The engine turns it into the key `run_id` of its grid, so the repeats keep their seeds, their rows and their place in a result. The places of the rule on names no longer list `run_id` as a key of a grid. The snapshot case `sweep_repeats` calls `n_repeats=3` and gave its record unchanged. Grids passed to internal functions of the tests, such as the ladder and `networks_of`, keep `run_id`, because the engine reads its repeats there. The description of a grid in `tests/test_contract.py` keeps `run_id`, and the test passes it as `n_repeats`. A test that picked one repeat with `sweep_grid={'run_id': [1, 2]}` for `dimensionality()` now asks for `n_repeats=2`.

### A-15 The signals of a call carry their description

**Decided.** The owner decided the shape on 7 Dec 2026 (`README.md`, "The eighteenth answer" to "The
twentieth answer"). The description of a signal travels with the signal. The window is an argument
of the function. Plain MI is one function. A described signal is a record. The classes are
`nmi.Continuous`, `nmi.Spikes` and `nmi.Categorical`. `plan/part2/signals.md` describes the shape
and lists where each of the 29 settings of today and each of the 4 new settings is written. Item 7
of this step is a detail of the author.

**Why.** Today a call describes its signals in the group `Processing` (config.py:250-275). The group
has nine fields: the kind of each of the three streams, a dict with the settings of each one and the
time stamps of each one. The step replaces the group for five reasons.

- The window belongs to the whole call, because every stream of a call is put on one grid. Today the
  window is a key of the settings of each stream. `one_grid` refuses two different values
  (data/handler.py:715-750).
- A stream without settings of its own is read with the settings of X (`defaults.stream_processing`,
  defaults.py:318-335). Six readers without any context wrote calls in three shapes
  (`established/shape_readers.md`). All four readers of the two shapes that have this rule named it
  as a place where they had to guess.
- The shortest right calls for the six tasks of that test have 1054 characters in the shape of today
  and 572 with the description on the signal.
- Plain MI has three functions after A-02: `mi`, `instantaneous_mi` and `block_mi`. `block_mi` gives
  the estimate of `run` with the same window in `processing`. `instantaneous_mi` gives the estimate
  of `block_mi` with a window of one sample (`established/three_plain_mi.py`).
- A function over time works at one time step. Its call must set `window_size` to one step and leave
  `step_size` unset. The library refuses every other value (`one_step_series`,
  analysis/offsets.py:109-138). A setting with one legal value is no choice of the user.

**Change.**
1. *The three classes.* Add the classes `Continuous`, `Spikes` and `Categorical` to `config.py` and
   export them from the package. A class takes the data as its first argument and the settings of
   its kind of signal as keywords, as in `nmi.Spikes(spike_times, bin_size=0.01)`. An object of a
   class is a record. It contains the data and the settings. It computes nothing and checks no value
   when it is built, as a group of settings does. The function that receives the record reads it and
   builds the rows. The table gives the data and the settings of each class with their names after
   N-02, in the order of `established/signal_settings.py`.

   | Class | The data | The settings |
   |---|---|---|
   | `nmi.Continuous` | an array of shape (samples, channels) | `timestamps`, `sample_rate`, `warn_period_deviation_above`, `gap_factor`, `warn_bridged_fraction_above`, `channel_names`, `interpolation_method` |
   | `nmi.Spikes` | a list with one array of spike times for each neuron | `bin_size`, `convert_counts_to_rates`, `max_spikes_per_window`, `padding_value`, `duration`, `drop_empty_windows`, `drop_bursty_neurons`, `burst_factor`, `warn_window_start_spike_fraction_above`, `start_pad_fraction`, `channel_names` |
   | `nmi.Categorical` | an array of labels | `timestamps`, `min_coverage_fraction`, `sample_rate`, `encoding_method`, `warn_encoding_width_above`, `channel_names` |

   By rule 1 of this phase, a setting that a stream has today keeps its name of today in this step.
   The engine reads these settings by their keys, so N-02 renames each one in every place at once.
   `signals.md` gives the name of today beside each one ("Where each setting of today is written").
   `timestamps` and `channel_names` have their names from this step, because their names of today
   contain the side (`x_time` and `channel_names_x`). A setting that phase W added has its name
   since that phase. A setting that is left out has the default of `defaults.py`, as in every group.
2. *A signal of a call.* A signal is a plain array or a record. `resolve_call` (E-12) reads each
   signal into the entry `streams` of the call record. It reads the kind from the class of the
   record, the settings from its arguments and the clock from `timestamps`. From there on the engine
   works with the resolved `Stream` objects of W-07. A plain array is read in one of three ways.
   - A plain array of two dimensions without a window contains the rows as given. One row is one
     observation.
   - A plain array of two dimensions with a window is a continuous signal without a clock, as in
     `block_mi` today. The window counts samples.
   - A plain array of three dimensions contains rows that were built before the call, as today.
3. *The window of a call.* `window_size`, `step_size` and `step_fraction` are arguments of the five
   functions that cut windows: `mi`, `conditional_mi`, `interaction_information`, `dimensionality`
   and `coding_precision` (`CUT_WINDOWS` in `call_forms.py`). The engine gives the three values to
   every stream of the call. The refusal of two different windows therefore has no call that reaches
   it, so delete it. The unit of a window stays the one of today (`reference/USING.md`, "Units of
   time"). A call that writes `step_size` and `step_fraction` stops, as since W-12. A call that
   passes a record to one of the five functions and no `window_size` stops. The message names the
   argument `window_size` of the function. Today such a call stops with "A windowed processor needs
   a window_size in at least one stream's processor_params". A key of `sweep_grid` keeps its form,
   so `sweep_grid={'window_size': [0.1, 0.5]}` names the argument and reaches every signal of the
   call. A key that is a setting of a signal, as in `sweep_grid={'bin_size': [0.005, 0.01]}`,
   reaches every signal of the call whose class has the setting. Today such a key reaches every
   stream whose processor takes it (`merge_grid_values`, analysis/sweep.py:36-59). A call stops when
   no signal of the call has the setting of the key, as today (`_preparation_grid`, run.py:499-520).
   The message of today names `Processing(x=...)`, so write it for the decided form.
4. *Plain MI is one function.* Delete `instantaneous_mi` and `block_mi` (quantities.py:538 and 631).
   `mi(x, y, window_size=10)` is the block MI of today. `mi(x, y, window_size=1)` is the
   instantaneous MI of today. It reads its rows as the samples of a recording, so the ladder of the
   correction cuts chunks that are contiguous in time and the leak checks of the split apply. `mi(x,
   y)` takes the rows as given. The docstring of `mi` says how the three calls differ.
   `FUNCTION_AFTER` in `call_forms.py` writes each call of the two functions as a call of `mi`.
5. *A function over time.* The nine functions that cut no window take none of the three arguments.
   Such a function reads its time step from its signals. The step is the `bin_size` of a spike
   signal and one sample of a continuous signal. A plain array of two dimensions gives one row for
   each of its samples, as today. No call can write a step or a row of several samples any more, so
   the refusal of overlapping rows goes (`one_step_series`, analysis/offsets.py:109-138). The
   refusal of a row that is wider than one step stays for a categorical signal, because its encoder
   uses the last axis for the categories. Write its message for the decided form.
6. *The group goes.* Delete the class `Processing`, the argument `processing=` of every function and
   `defaults.stream_processing` with the one caller that W-07 left. Each signal has its own
   description, so two signals of one kind are each written out. The six keys that the group gives
   to the engine go with it: `processor_type_x`, `processor_params_x`, `processor_type_y`,
   `processor_params_y`, `w_processor_type` and `w_processor_params` (config.py:271-275). At commit
   `1b49b14` the package names `processor_type_x` in 51 lines of 12 files and the tests name it in
   81 lines of 19 files. The validator of the settings of a stream reads the record of a signal
   (`_validate_processor`, validation.py:308-343).
7. *Signals with different time steps.* When the signals of a function over time give different
   steps, the grid has the shortest one. Every recorded sample of every signal then has a row, so
   the library creates no sample and loses none. A signal with a longer step has a sample for a part
   of the rows only. W-14 says what follows. A row of the quantity that touches a missing row is
   dropped. The call stops when no row of the quantity is left. The message that stops the call
   names two fixes in the decided form. They are the `bin_size` of a spike signal and
   `interpolation_method` for the slower signal (W-15). The item is a detail of the author. The
   owner has not been asked about it. It follows from two written rules, principle 2 and the rule on
   recorded samples. The author considered two other answers. A call that stops whenever its signals
   give different steps would refuse calls that W-14 can answer. An argument for the time step would
   write one number in two places for a spike signal, as its `bin_size` and as the argument.
8. *The channel names.* `channel_names` is an argument of each class. The engine reads the names of
   a signal from its record where it reads `channel_names_x` and `channel_names_y` of `Output`
   today. These places are the labels of a pairwise result and the recorded parameters of a result
   (analysis/modes.py:321-353, run.py:1369-1370). Remove the two fields from `Output`
   (config.py:231-234).
9. *`create_dataset`.* The function takes the signals and the window as the estimate takes them, as
   in `nmi.data.create_dataset(spikes, position, window_size=0.1)`. With three or more signals it
   takes a mapping from a name to a signal. Its arguments `processor_type_x`, `processor_params_x`
   and `x_time` go, with their forms for Y (data/handler.py:754-758, in `data/create.py` since
   W-02). `neural_mi.data` exports the function today.
10. *Spike times without a description.* A signal that is a list of arrays with different lengths
    has no rows, so the call stops with a `DataShapeError`. The message says what the call received
    and how spike times are described: "`x` is a list of 5 arrays with different lengths, so it has
    no rows. If each array contains the spike times of one neuron, pass nmi.Spikes(x,
    bin_size=...)." The owner confirmed the message in the twentieth answer. Today such a list stops
    with an error of NumPy about an inhomogeneous shape. A list of arrays with the same length is
    read as rows, as today.
11. *What a record shows.* A setting of a record is read as an attribute, as in `spikes.bin_size`. A
    record prints its kind, the size of its data and the settings that the user set. It does not
    print the data.
12. *The rule on names.* The three classes are places of the one rule for a name that a place does
    not have (A-02, item 4), so register them. `nmi.Spikes(spike_times, window_size=0.1)` then stops
    with "nmi.Spikes() has no setting `window_size`. It is an argument of mi(), conditional_mi(),
    interaction_information(), dimensionality() and coding_precision()." `nmi.mi(x, y,
    bin_size=0.01)` stops with "mi() takes no `bin_size`. It is a setting of nmi.Spikes(), as in
    nmi.Spikes(data, bin_size=...)."
13. *The messages.* By principle 5, a message of the package that names `Processing`, a kind of
    processor or the dict of its settings names the class of the signal and its argument after this
    step. The warning of W-16 writes its remedy as `nmi.Continuous(...,
    interpolation_method='linear')`. The warnings of W-06 and of W-11 name the arguments of
    `nmi.Spikes`.

**Tests.** The counts of this step come from commit `1b49b14`. `Processing(` appears 121 times in 32
test files. The parser of `call_forms.py` reads 128 `Processing` objects in the tests, the tutorials
and the pages, with 597 settings. 285 settings are the window or the step of the call and become
arguments of the function. 242 name the kind of a signal. 48 are another setting of a signal and 22
are time stamps. Both kinds become arguments of a class. 34 values are a dict that the parser cannot
read, so rewrite those by hand. 4 calls of a function over time set a window of one time step and
lose it. One object writes two different windows for its streams. It is the test of the refusal that
item 3 deletes, so it goes. `instantaneous_mi(` appears 11 times in 7 test files and `block_mi(` 17
times in 7. `create_dataset(` appears 57 times in 12 test files. `channel_names_x` appears 9 times
in 2 test files. Add these tests.
- A record with a wrong value, such as `nmi.Spikes(spike_times, bin_size=-1)`, is built without an
  error. The call that receives it stops.
- One record goes into two calls with two windows. `established/rows_of_a_record.py` gives the
  numbers for one list of spike times with `bin_size=0.01`: 595 rows of 10 bins for a window of 0.1
  s and 119 rows of 50 bins for a window of 0.5 s.
- At one seed, `mi(x, y, window_size=1)` returns the estimate of `instantaneous_mi(x, y)`. `mi(x, y,
  window_size=10)` returns the estimate of `block_mi(x, y, window_size=10)`. Record the two numbers
  before the two functions are deleted.
- A record without `window_size` stops one of the five functions with a message that names
  `window_size`.
- A list of arrays with different lengths stops with the message of item 10.
- A function over time gives the rows of today for a spike signal beside a continuous signal with a
  period of one bin. The call of today writes that step as the `window_size` of each stream.
- The tests of W-14 that set a grid faster than a stream are written with two signals that give two
  steps. A function with one signal has the step of that signal, so one of these tests changes its
  function.
- The wrong calls of `call_forms.py` on a signal stop with their messages
  (`tests/test_call_forms.py`, A-02).

**Pages.** `Processing(` appears 3 times in 2 tutorials and 6 times in 2 pages. `create_dataset(`
appears 17 times in one tutorial. `block_mi(` appears 8 times in 3 tutorials and `instantaneous_mi(`
twice in one. Four parts of `reference/USING.md` describe the group or the window of a stream:
"Units of time" (827-864), "One grid for every stream" (866-916), "`create_dataset`" (1032) and
"Calling them" (1195-1222). Rewrite them for the signals. `reference/PARAMETERS.md` gets one table
for each class in place of the table of `Processing` and of the tables of the three kinds of stream.
The three window arguments move to the table of the functions. `reference/MESSAGES.md` follows the
messages of item 13. `docs/source/api_reference.rst` lists the three classes (the test of A-08).

**Numbers.** Unchanged for a call that is written in the new form with the same description. A call
of a function over time whose signals give different steps follows item 7.

**Done when.** `nmi.mi(nmi.Spikes(spike_times, bin_size=0.01), nmi.Continuous(pos,
timestamps=pos_t), window_size=0.1)` returns a result. `nmi.Processing`, `nmi.instantaneous_mi` and
`nmi.block_mi` do not exist. `grep -rnE "(^|[^a-zA-Z])Processing\(" --include=*.py --include=*.md
--include=*.ipynb .` shows nothing outside `plan/` and `CHANGELOG.md`. The new tests pass.

**As executed.** The step ran in five parts with one commit each (h1, h2, h3a, h3b and h4). h1 added the three classes to `config.py`, the window arguments of the five functions and of `run()`, and the reading of a record by the engine. `data.plan.signal_entry` reads a signal for the engine and for `create_dataset`. h2 deleted `instantaneous_mi` and `block_mi`. The snapshot cases of the two functions were recorded again as calls of `mi` with `window_size=1` and `window_size=4`. The case of the block MI gave its record unchanged. The case of the instantaneous MI gave its estimate unchanged. Its held-out MI differed in the fifth significant digit (0.0111397 against 0.0111403). h3a gave `create_dataset` the signals and the window of an estimate (item 9). h3b rewrote every call of the tests with `processing=`, with a script and by hand. The tests of the refusals of items 3 and 5 went, because the records cannot write their calls. h4 deleted `Processing`, `processing=`, `defaults.stream_processing` and the two refusals, removed the channel names from `Output` (item 8) and rewrote the messages of item 13 and the pages. The plan printed 595 rows of one record for the window of 0.1 s at commit `fd39886`. The form of `processing=` gave 594 before this step, and so does the record, so `tests/test_signals.py` checks 594 and 119. Y without data, the second half of the pairs of the channels of X, still reads with the processor and the settings of X. In a function over time, a plain array beside a record is a continuous signal without a clock on the grid of the records. This reading is a detail of the author, from items 2 and 5. The window is a key of the grid of the five functions and of `run()` only, so `sweep_grid={'window_size': ...}` of a function over time stops with the message of the rule on names. `PARAMETERS.md` said that a dict can replace a config. It now says that a dict stops the call, as it does since A-06. Item 6 is done in part. The group and its six keys are gone from every call. The engine still hands the resolved streams to the tasks under the six keys, and `result.params` records them. Their removal changes what a result records, so it waits for the owner (the report of phase A). No number of the snapshot changed in h3a, h3b and h4.

**After the review.** A review of phase A ran 36 forms of a call with records against the code of the end of phase T. Every form gave the rows and the estimate of its old form. The review found records that gave a wrong message or a raw error. A-15 h5 checks each record where a call reads it, under the names that the call wrote. The reading above of a plain array beside a record in a function over time was never what the code did, because a plain array counts samples. A function over time now refuses a signal without a clock beside a signal with one. A function that cuts windows warns about such a pair. A spike bin longer than the window warns.

## Phase N: the names

The owner decided the names on 4 Dec 2026 in eight answers. `plan/part2/names.md` contains them
with the reason for each one, `names_readings.jsonl` is the map from the name of today to the
name after, and `names_grammar.py` tests the rules of a name. This phase gives every setting,
value, key and class its name. It comes after phase A, because the earlier phases describe the
code with the names of today, and because both phases touch the same lines of every call.

Nothing is released, so a new name replaces the old one in one pass over the package, the tests, the
tutorials and the pages. No old name stays, and no message translates one (principle 5 of
`plan/part2/README.md`).

The steps run in the order N-01 to N-08, and A-11 follows them. N-01 changes the groups, N-02
renames, and the other steps change what is more than a name. `call_forms.py` measures the work. The
tests, the tutorials and the pages build 747 group objects. 128 of them are `Processing` objects.
A-15 has rewritten those as signals. The other 619 objects write 1409 settings that the record
lists. 520 of these settings get a new name, 11 go and 33 move to another place. Two of the 33 are
the channel names. A-15 has moved and renamed them. `python plan/part2/names_grammar.py` and `python
plan/part2/call_forms.py` must pass after each step.

Two changes that the owner agreed to belong to other phases. `step_size` as a distance and the new
`step_fraction` are step W-12. The design of the encoder is step A-11. That step is written with the
names after the renaming and runs after N-08.

### N-01 `nmi.Training` becomes two groups, and three settings move

**Decided.** The owner decided the two groups and the moves on 4 Dec 2026, in the fifth answer. On 7
Dec 2026 the owner decided that the channel names are a setting of each signal (A-15). This step
therefore no longer moves them.

**Why.** `Training` has 44 settings of three kinds today. Two blind readers looked in another group
for 13 of them. 18 settings say how the network is optimised. 23 say how the estimate is read from a
training run and checked. Three belong to the output or to the ladder of the correction (`names.md`,
"Where a reader looks for a setting"). W-16 has added a 45th setting,
`warn_retained_window_fraction_below`. It is of the second kind.

**Change.**
1. Add the group `Evaluation` to `config.py`, with the 24 settings that `names_readings.jsonl`
   places in `nmi.Evaluation`. 23 of them are settings of `Training` today. W-16 has added the 24th.
   `Training` keeps 18.
2. Every public function takes `evaluation=None` beside `training`, as an object of the group. The
   functions then share seven groups: `preprocessing`, `model`, `training`, `evaluation`, `split`,
   `estimator` and `output`.
3. Move `save_best_model_path` and `eval_train` from `Training` to `Output`. N-02 renames the
   second to `track_train_mi`.
4. The channel names are no part of this step. A-15 has made them the argument `channel_names` of
   each signal.
5. Move `min_reliable_samples` from `Training` to `Rigorous`.
6. The engine reads a setting by its key in the schema, so no code of the engine changes.
   `Evaluation` is a new place of the one rule for a name that a place does not have (A-02, item 4),
   so register it. A setting that is written in the wrong one of the two groups then gets the
   message of the rule.
7. The fields keep the names of today in this step. N-02 renames them.

**Tests.** `translate_settings` in `call_forms.py` counts the work. 28 objects of `Training` are
divided between two groups. 12 settings go from `Training` to `Evaluation`, 16 from `Training` to
`Output` and 3 from `Training` to `Rigorous`. Add a test that `Training(ceiling_fraction=0.9)` stops
with "nmi.Training() has no setting `ceiling_fraction`. It is a setting of nmi.Evaluation(), as in
evaluation=nmi.Evaluation(ceiling_fraction=...)."

**Pages.** `reference/PARAMETERS.md` gains a table for `Evaluation`. Its tables of `Training`,
`Output` and `Rigorous` change. `docs/source/api_reference.rst` lists `Evaluation` (the test of
A-08).

**Numbers.** Unchanged.

**Done when.** `Training` has 18 fields and `Evaluation` has 24. The snapshot of the public surface
(S-04) lists them.

**As executed.** `Training` has 18 fields and `Evaluation` 24. The plan counted 28 objects of `Training` to divide. `call_forms.py` counted 30 before the step, with 14 settings for `Evaluation`, 16 for `Output` and 3 for `Rigorous`. Two more objects wrote `warn_retained_window_fraction_below`. The record lists that setting under `Evaluation` without a name of today. A script rewrote 26 calls of the tests. Two helpers of `tests/test_epoch_rule.py` now divide their settings between the two groups. Item 6 holds for the engine. It reads every setting by its key. `run()` and `resolve_call` take the new group. The ladder reads `min_reliable_samples` from the settings of the correction, because the setting moved from `BASE_PARAMS_SCHEMA` to `RIGOROUS_SETTINGS`. The texts that named a moved setting as a setting of `Training` name its new group, in the messages of the package, in the pages, in the strings of the tests and in two markdown cells of tutorial 02. `reference/PARAMETERS.md` said that `Estimator` accepts a bare name. A call refuses a bare name, so that sentence went. No number of the snapshot changed.

### N-02 Every setting has one name, the name of `names.md`

**Decided.** The owner accepted the rules of a name and the names on 4 Dec 2026.

**Why.** Today one idea is written with many words, and a rule covers few names. A share ends in
six different words, a switch starts with 18 different first words, and no threshold that only
warns says so. Two blind readers read 131 of the 195 names of today right and 182 of the names
after. A setting also has two names. The field of `Split` is `mode`, and the engine, a sweep
grid and a column of a result call it `split_mode`. `to_base_params` gives such a second name to
eleven fields (config.py:204-205, 215-216, 239-240 and 271-275).

**Change.**
1. Rename every setting from `today` to `final` of `names_readings.jsonl`: the field of its group,
   its key in the schemas of `defaults.py`, the argument of a function or of a class of a signal,
   the key of a sweep grid, the column of a result that reports it, and the word in every message
   and page. 107 settings change their name. Three steps of phase A have given 19 of them their
   names. A-04 created the three settings of `Permutation`. A-12 renamed the eleven arguments of
   `dimensionality` and of `coding_precision`. A-15 renamed the three time stamps and the two
   channel names. 88 are left for this step.
2. The name of the field is the name everywhere. `SECOND_NAMES` in `call_forms.py` lists the eleven
   second names with their fields. A-15 has removed the six of `Processing` with the group. Three go
   in this step: `split_mode`, `split_gap_fraction` and `output_units`. The two of `Estimator`
   change in N-05. Its options become keys of their own, so `estimator_params` goes. Its field
   `name` is the one field without a keyword, and a sweep grid and a column of a result call it
   `estimator`, in place of `estimator_name` (`names.md`, "`nmi.Estimator`"). The engine has a
   twelfth second name, `bidirectional_te`, for the argument `bidirectional` of the transfer
   functions (config.py:390-392, run.py:1093 and 1570), because `Model` has a field of the same
   name. The two are `both_directions` and `use_bidirectional` after this step, and the key of the
   engine is `both_directions`.
3. Go group by group, and do not replace a word in all files at once. One word can be two
   settings. `bidirectional` is an argument of the transfer functions and a field of `Model`,
   and the two get different names. `mode` of `Split` becomes `split_method`, the name that the
   channel split of `dimensionality` had until A-12 renamed it to `channel_split_method`.
4. Some settings of the record are no field of a group when this step runs. The options of an
   estimator (`clip`, `n_neighbors`, `gaussianize`, `exclusion_window` and
   `warn_tied_fraction_above`) are keys of `Estimator(params=...)` until N-05. This step
   renames the keys. `pytorch_predefined` has no name after and stays until A-11 removes it.
   A-11 also adds the three new switches of the encoder.
5. A setting that a later step adds follows the rules of `names.md`. Copy the rules of
   `names_grammar.py` into a test of the package, because phase P removes `plan/`.

**Tests.** `call_forms.py` counts the uses in the tests, the tutorials and the pages. The 619
objects of the groups write 520 settings that get a new name. Two of the 520 are the channel names
of A-15. The signals that A-15 wrote from the 128 `Processing` objects contain 6 settings that get a
new name. A sweep grid has 5 keys that get a new name and 4 that are a second name.
`tests/test_call_forms.py` (A-02) is renamed with the other tests.

**Pages.** `reference/PARAMETERS.md` lists every setting. `reference/MESSAGES.md` quotes the
messages that name a setting.

**Numbers.** Unchanged. The pass changes no default and no behaviour. The settings whose type,
values or definition change are the steps N-03 to N-05.

**Done when.** In the snapshot of the public surface, the fields of each group, the arguments of
each function and the arguments of each class of a signal are the names that `SETTINGS` and `OWN` in
`call_forms.py` build from `names_readings.jsonl`, apart from the settings of item 4. The keys of
the three kinds of stream in `defaults.py` are the arguments of the three classes. `python
plan/part2/names_grammar.py` passes. No `to_base_params` renames a field.

**As executed.** The step renamed the 88 settings in six commits, group by group. A script renamed the settings whose names of today are no other word of the code on word boundaries. It worked in the package, the tests, the scripts of `docs/`, the pages, the README and the cells of the tutorials. Fourteen settings have names of today that are also other words of the code: `channel`, `time`, `k`, `exclude`, `encoding`, `n_seconds`, `whitening`, `embedding_model`, `embedding_model_y`, `critic_type`, `bias`, `pretrained` and the two settings `bidirectional`. Scripts on the tokens and on the syntax tree renamed them only where they name the setting. These places are the fields, the keys of the schemas, the keywords of the calls, the strings and the parameters of the encoder classes. The layers of torch keep their keywords `nhead`, `bias` and `bidirectional`. `reference/THEORY.md` keeps the symbol $\beta$ for `mi_weight`. Internal functions keep the names of their parameters, as `build_decoder` keeps `embedding_model`. The argument `bidirectional` of the transfer functions read its default from the entry of the schema that belongs to the recurrent encoder. `both_directions` now has its own default in the parameters of its quantity. Item 2 removed the three second names `split_mode`, `split_gap_fraction` and `output_units`. `estimator_name` and `estimator_params` stay until N-05. Item 5 is `tests/test_setting_names.py`. It carries the rules of `names_grammar.py` and reads the names from the registers of `neural_mi.places`. Each rule lists the settings that it covers. The test checks that each of them shows the mark of the rule and that each name with the mark is in the list. Two lists of the test name what later steps change. `LEAVING` holds `params` of `Estimator` until N-05 and `pytorch_predefined` until A-11. `COMING` holds the three switches that A-11 adds. Each of these steps deletes its entries. The Done-when holds apart from the settings of item 4. `Model` lacks the three switches of A-11 and still has `pytorch_predefined`. `Estimator` still has `params`. The keys of the three kinds of stream in `defaults.py` are the arguments of the three classes apart from two kinds of name. The schema also holds the window of the call (`window_size`, `step_size`, `step_fraction`), because `signal_entry` adds the window to the settings of each stream. The classes also take `timestamps` and `channel_names`. A stream keeps these two apart from its settings. `to_base_params` no longer exists. The method `settings()` of a group renames no field, apart from the two fields of `Estimator` that N-05 changes. `names_grammar.py` and `call_forms.py` pass. The cells of tutorials 01 to 05 were edited and not run (rule 7). The fast suite passed after each commit. No number of the snapshot changed.

### N-03 The values of a setting follow four rules

**Decided.** The owner decided the values on 4 Dec 2026, in the sixth and the seventh answer.

**Why.** A value is a name that a user types, and the values of today break four rules that
`names.md` states ("The values of a setting"). The pages give `whitening=None` as the way to
switch the whitening off, and `None` means "not set", so the default applies and the value
cannot be written. One transform is `'std'` in one setting and `'zscore'` in another. Two
switches are written as strings or as three states. Four values contain a space.

**Change.**
1. "Off" is the word `'none'`. `embedding_whitening_method='none'` switches the whitening off,
   and `None` means that the setting is not set.
2. `'std'` is the one word for the transform that centres a channel and divides it by its
   standard deviation. `channel_transform='zscore'` becomes `'std'`, and so does the label of
   the transform class (`ZScore.label`, preprocessing.py:113).
3. `input_scaling` with the values `'auto'` and `'none'` becomes the switch
   `use_input_scaling`, `True` or `False`.
4. `temporal_chunking` with `True`, `False` and `None` becomes `chunk_method` with `'blocked'`
   and `'random'`. A result reports the same two words, in place of `'contiguous'` and
   `'permuted'`.
5. `'col_interleaved'` becomes `'column_interleaved'`.
6. The values of `curve_diagnosis` lose their space: `'flat_top'`, `'not_resolved'`,
   `'too_fast'` and `'still_rising'`.
7. `set_verbosity` takes its levels in lower case (see X-09).

**Tests.** Update the tests that pass or compare these values. Add a test that
`embedding_whitening_method='none'` returns embeddings that are not whitened.

**Pages.** `reference/PARAMETERS.md` and `reference/MESSAGES.md`.

**Numbers.** Unchanged for a call that writes the new value of the old one. A call that passed
`whitening=None` and got the default whitening keeps getting it.

**Done when.** `grep -rn "'zscore'\|'col_interleaved'\|'flat top'\|temporal_chunking" neural_mi/`
shows nothing, and `use_input_scaling` takes `True` or `False`.

**As executed.** A script replaced the old values in the package, the tests, the pages and the cells of the tutorials: `'zscore'` 21 times, the values of `use_input_scaling` 54 times, `'col_interleaved'` 11 times and the four values of `curve_diagnosis` 83 times. The values of `use_input_scaling` and of `chunk_method` that the regular expressions could not tell apart were edited by hand. Item 1 found one more reader of `None`. A sweep grid passed the value `None` to the whitening of the spectrum. The whitening then left the embeddings as they were. `_whiten` now reads `None` as the default. `ALLOWED_VALUES` limits the setting to `None` and the values of `WHITENING_METHODS`, a table beside the code of the spectrum. `tests/test_registries.py` reads that table in place of `INPUT_SCALINGS`. That table went with the strings of item 3. The schema gives `use_input_scaling` the type `bool`, so a string stops the call. Item 4 put `CHUNK_METHODS` beside the chunker of the ladder, and `check_rigorous_settings` refuses a value outside it. The test that the plan asked for is `test_whitening_none_leaves_the_embeddings_as_they_are` in `tests/test_embedding_extraction.py`. It compares the singular values of the rotation with those of the cross-covariance of the returned embeddings. Item 7 needed no change, because `set_verbosity` already takes its levels in lower case and reads capitals the same. Five cells of tutorial 02 were edited and not run (rule 7). The search of the Done-when shows nothing. The snapshot of S-02 also compares the strings of the tables. A script replaced its 175 values of `curve_diagnosis` and its 8 values of `chunking_mode`, and every case then gave the numbers of the snapshot again.

### N-04 The held-out shortfall has one definition

**Decided.** The owner decided this on 4 Dec 2026, in the seventh answer: two settings, one
definition.

**Why.** Two settings warn when the held-out value is far below the training value. The two are
written in opposite directions. `Training(gap_share=0.5)` warns when the held-out value is below
this share of the training value (`falls_short`, training/epochs.py). `held_out_gap=0.1` of the
dimensionality analysis warns when the held-out value falls short of the training value by more
than this share (analysis/dimensionality.py:739).

**Change.**
1. Both settings warn when the held-out value falls short of the training value by more than
   the share. `warn_held_out_shortfall_above` of `Evaluation` has the default 0.5 and checks
   every trained network. `warn_reference_held_out_shortfall_above` of `dimensionality` has the
   default 0.1 and checks the reference fit.
2. Turn the comparison of `falls_short` round. A value v of `gap_share` of today is written
   1 - v.

**Tests.** Update the tests of `falls_short`. Add a test that the two settings give the same
verdict for the same pair of values and the same share.

**Pages.** `reference/PARAMETERS.md` and `reference/MESSAGES.md`.

**Numbers.** The default stays 0.5, so a call with the defaults warns as today. A call that set
`gap_share=v` warns as today when it is written with 1 - v.

**Done when.** One function compares the held-out value with the training value for both
settings.

**As executed.** `held_out_falls_short` in `training/epochs.py` compares the two values for both settings. `falls_short` adds the condition on the standard errors, as before. `dimensionality.py` imports the function from the lower layer. The warning about the network at the chosen epoch now uses the words of the warning of `dimensionality`: "falls short of the estimate (...) by more than Evaluation(warn_held_out_shortfall_above=0.5) of it". Two tests wrote a share in the old direction. The test of `falls_short` wrote 0.7 and now writes 0.3. The test of an overfitting run wrote 0.3 and now writes 0.7. The new test `test_the_two_shortfall_settings_give_the_same_verdict` in `tests/test_dimensionality.py` runs both checks on seven pairs of values and shares. No number of the snapshot changed.

### N-05 The options of an estimator are keywords

**Decided.** The owner decided this on 4 Dec 2026, in the sixth answer.

**Why.** `Estimator(name='ksg', params={'k': 4})` passes the options of the estimator in a dict,
while every other setting of the library is a keyword. A wrong key of the dict is found late.

**Change.**
1. `Estimator` takes the name first and the options of that estimator as keywords, as in
   `nmi.Estimator('ksg', n_neighbors=4)` and `nmi.Estimator('smile', clip=5.0)`. The setting
   `params` goes.
2. An option that the named estimator does not have stops the call with the message of the one rule
   (A-02, item 4), so register the options of each estimator as a place. `nmi.Estimator('smile',
   n_neighbors=4)` gives "The estimator 'smile' has no option `n_neighbors`. It is an option of the
   estimator 'ksg', as in estimator=nmi.Estimator('ksg', n_neighbors=...)." `ESTIMATOR_OPTIONS` in
   `call_forms.py` gives the options of the six estimators at the end: `infonce`, `smile` and `ksg`
   of today, `tuba` and `nwj` (R-03) and `gaussian` (A-10).
3. In a sweep grid the name of the estimator is the key `estimator`, and each option is a key
   of its own. The second names `estimator_name` and `estimator_params` go (config.py:215-216).

**Tests.** The tests, the tutorials and the pages build `Estimator` 23 times. One sweep grid has
the key `estimator_params`.

**Pages.** The table of `Estimator` in `reference/PARAMETERS.md`.

**Numbers.** Unchanged.

**Done when.** `nmi.Estimator('smile', n_neighbors=4)` stops with a message that names the estimator
`'ksg'`. `Estimator` has no field `params`.

**As executed.** `Estimator` is a class with the parameters `name` and `**options`, no dataclass. It checks each option against the options that `neural_mi.estimators` registers for the named estimator, or for `'infonce'` without a name. The schema holds the seven options with their defaults: `clip`, `n_neighbors`, `gaussianize`, `exclusion_window`, `warn_tied_fraction_above`, `ridge_fraction` and `warn_rows_per_dimension_below`. `smile_lower_bound`, `ksg_mi`, `ksg_cmi`, `prepare` of KSG, `gaussian_mi` and `gaussian_cmi` read them with `default_of`. `options_in` gives a task the options of its estimator with their values. The checks of the values that the owner agreed to on 9 Dec 2026 are those of the schema: the type, the minimum and, for `exclusion_window`, the word `'auto'` (`WORDS` in `validation.py`). The Gaussian estimator keeps its own check for a value that is no finite number. `_check_estimator_options` checks the options of a grid against every estimator of the call and their values against the schema. A script rewrote 75 written forms of `Estimator` in the package, the tests, the pages and tutorial 01. Four sentences of the pages used `...` for an argument and were written again by hand. `reference/USING.md` still named the option `k` of KSG. Its example of a grid called `transfer_entropy(x, y, ...)` without `source` and `target`. Both are fixed. The grid contract test runs the options of `'ksg'` and `'gaussian'` in a test of their own, because these estimators train no network. `tests/public_surface.txt` lists the constructor of `Estimator`, and the snapshot test now lists the constructor of every class of settings that is no dataclass. `LEAVING` of `tests/test_setting_names.py` no longer holds `params`. A comment of `defaults.py` still named the values of `use_input_scaling` from before N-03 and now names `True` and `False`. Two cells of tutorial 01 were edited and not run (rule 7). Both conditions of the Done-when hold. No number of the snapshot changed.

### N-06 The keys of a result follow six rules

**Decided.** The owner decided `estimate` as the word for the value on 4 Dec 2026, in the fourth
answer, and accepted the other keys with the names. Nine keys of item 5 are suggestions of the
author of 7 Dec 2026.

**Why.** The result of a call has about 130 attributes, columns and keys. The value of every
quantity is in a column `mi_mean` today, also for transfer entropy and for a difference of three
terms. Six flags do not read as flags, a repeat is `run` in one key and `repeat` in another, and
a count does not say what it counts (`names.md`, "The keys of a result").

**Change.**
1. Rename the 74 keys that the tables of `names.md` list. `estimate` is the value of the
   quantity that the user asked for, and `mi` is the MI of one network.
2. Apply the six rules of `names.md` to every key that a later step adds. A key that reports a
   setting has the name of the setting. A flag starts with `is_` or `has_`. A number of things
   starts with `n_`. An aggregate over the repeats ends in `_mean` or `_std`, and `_raw` comes
   before it.
3. `run_id` becomes `repeat_id`, and `n_runs` becomes `n_repeats`.
4. `Results.get`, `Results.keys()` (A-07), `summary()`, the figures and `save` and `load` read
   the new keys. Nothing is released, so `load` reads no result of the old form.
5. The result of a function with a direction uses the words of the call, so that a result does not
   name `x` and `y` where the call named `source` and `target`. Seven of the 74 keys name the two
   signals in this way, as in `estimate_reverse` and `mi_both_pasts_target_future` (`names.md`,
   "Keys of a quantity that combines several terms"). The two keys of a pair in a pairwise result of
   such a function are `channel_source` and `channel_target` since A-03. The author suggested the
   nine names on 7 Dec 2026. The owner said yes to the form with `source` and `target` and did not
   remark on the names. No reader has read them.

**Tests.** Update the tests that read a key. `tests/results_factory.py` builds results by hand
and follows.

**Pages.** `reference/USING.md` says what `_raw` means in a key. The tutorials read `mi_mean` and
other keys in their cells and follow.

**Numbers.** Unchanged.

**Done when.** The keys of the results of the characterisation snapshot (S-02) equal the names
of the tables of `names.md`.

**As executed.** The step ran in three commits. Part 1 renamed the three attributes of a result (`estimate`, `repeats`, `settings`) and the columns of `dataframe` and `repeats`. Part 2 renamed the keys of the correction, of the terms, of the pairs, of the coding precision and of the dimensionality. Part 3 gave a result the record of its signals of form A and gave the messages of the data layer the words of the call. The owner chose form A and the words of the call in the answers to the report of phase A. A script renamed the keys that are no other word of the code on word boundaries, in the package, the tests, the pages and the cells of the tutorials. `mi`, `gamma`, `chunk`, `component`, `tau`, `plateau` and `spectrum` are also other words of the code, so a script renamed them only on the lines that write a key of a result. The tables of the ladder keep their columns `gamma` and `chunk`, because no result shows them. The rule of the reverse direction gave four keys that the table of `names.md` does not list: `estimate_reverse_error`, `is_reliable_reverse`, the term `combined_reverse` and the suffix `_reverse` of the keys per gamma of the reverse direction. A saved network carries the labels `n_chunks`, `chunk_id` and `term`. The grid key and the argument of `Results.animate` that picks a repeat are `repeat_id`. A network reports `test_eval_rows` and `train_eval_rows` resolved, under the names of the two settings, so a task now keeps the grid values of the two settings under `GRID_VALUES_KEY` and its result still finds its configuration. The messages of a difference name its terms with the word `term`. `result.settings['signals']` holds each signal under the argument that took it, with `'record'` and every argument of its class. The window of the call is recorded once. The stream keys of the engine left the record of a result. The data layer reads the words of the call from a register in `messages.py`. The engine sets it for each call, and `worker_pool` hands it to every worker. The report on the rows that reach the estimator still names the sides of the rows `x`, `y` and `w`, because for transfer entropy these are histories and no signal of the call. `reference/USING.md` describes the record of the signals and says what `_raw` means in a key. A script rewrote the keys of the snapshot of S-02 in each part, and every case gave its numbers again. `plan/part2/established/result_keys_census.py` finds no old key in the snapshot. Thirty cells of tutorials 01 to 05 were edited and not run (rule 7).

### N-07 The functions, the classes and the modules

**Decided.** The owner decided these names on 4 Dec 2026, in the fourth, the fifth, the eighth
and the ninth answer.

**Why.** Both blind readers of the third reading read `CombinationWarning` as a warning about a
questionable combination of settings, and read `offset_quantity` as a quantity at one time
offset. `nmi.preprocessing` is a module, `nmi.Preprocessing` is a class, and `preprocessing=` is
an argument. One transform is the class `ZScore` and the value `'std'`.

**Change.**
1. `offset_quantity` becomes `custom_quantity`.
2. `CombinationWarning` becomes `DifferenceWarning`.
3. The module with the transform classes becomes `nmi.transforms`. After L-09 the file
   `preprocessing.py` contains the transforms and three helpers, `resolve`, `describe` and
   `constant_channels`. Rename it to `transforms.py`. Its `__all__` lists the six classes of
   item 4 and nothing else, so the three helpers are no public names. The group
   `nmi.Preprocessing` and the argument `preprocessing=` stay.
4. The class `ZScore` becomes `Standardize`. The six public classes of the module are then
   `Transform`, `Standardize`, `ZCA`, `PCA`, `Copula` and `ARWhitening`.
5. Three classes of `nmi.models` that end in `Embedding` end in `Encoder`: `BaseEmbedding`
   becomes `BaseEncoder`, `LRUEmbedding` becomes `LRUEncoder` and `BranchedEmbedding` becomes
   `BranchedEncoder`. A user who writes an encoder of their own subclasses the first one. The
   file `models/embeddings.py` keeps its name. A-11 renames the fourth class,
   `PretrainedBackboneEmbedding`, to `TorchvisionEncoder`.

**Tests.** `offset_quantity(` appears 8 times in the tests, `CombinationWarning` 7 times and
`ZScore` twice. `BaseEmbedding` appears 12 times in the tests, `BranchedEmbedding` 12 times and
`LRUEmbedding` 5 times.

**Pages.** `CombinationWarning` appears 5 times in the tutorials and 3 times in the pages. The
pages name the module four times. `BaseEmbedding` appears 5 times in the pages and 3 times in
the tutorials, and `BranchedEmbedding` 4 times in the pages. `docs/source/api_reference.rst`
follows (the test of A-08).

**Done when.** `nmi.transforms.Standardize` and `nmi.models.BaseEncoder` exist, and
`grep -rn "offset_quantity\|CombinationWarning\|ZScore\|BaseEmbedding\|LRUEmbedding\|BranchedEmbedding" neural_mi/ tests/ reference/ tutorials/`
shows nothing.

**As executed.** `git mv` renamed `preprocessing.py` to `transforms.py`. A script changed the paths of the module in the package, the tests, the pages and the API page. A script renamed the six names on word boundaries and inside the names of tests, such as `test_transfer_entropy_equals_custom_quantity_with_te_spec`. The case `named_offset_quantity` of the snapshot is `named_custom_quantity`. Other modules import `apply_preprocessing` and `RATE_QUANTITIES` from the module, beside `resolve`, `describe` and `constant_channels`. Its `__all__` lists the six classes, so these names are no public names. `nmi.transforms.Standardize` and `nmi.models.BaseEncoder` exist. The search of the Done-when shows nothing in the sources. The stored outputs of tutorial 03 still print `CombinationWarning` five times, until P-13 runs the tutorials (rule 7). No number of the snapshot changed.

### N-08 Every warning names its setting with its group

**Decided.** The author decided this after the fourth blind reading (`names.md`, "Where a reader
looks for a setting"), and the owner raised no point on it.

**Why.** 25 settings are thresholds that only warn. The fourth reading asked two readers for the
group of 21 of them. Both readers placed 17 in `output`, and both found 2 in their group. A reader
of a bare `warn_` name does not know its group. The warning is where a user meets the threshold, so
the warning says where it is set.

**Change.**
1. Every warning that compares a threshold names the setting with its group and its value, as
   in `Evaluation(warn_ceiling_fraction_above=0.85)`. The warnings of today do this with the
   names of today.
2. For a threshold that is an argument of a function, the message names the function, as in
   `dimensionality(warn_restart_spread_above=0.1)`.
3. For a threshold of a signal, the message names the class of the signal, as in
   `nmi.Continuous(warn_bridged_fraction_above=0.3)`.

**Tests.** Add one test that walks over the `warn_` settings of the public surface. For each
one, a message of the package contains the name of the setting together with its group.

**Pages.** `reference/MESSAGES.md` quotes each warning.

**Done when.** The test passes for every `warn_` setting of the public surface. The record lists 25
of them on 7 Dec 2026. A step that adds one, as A-10 and E-08 do, adds its message.

**As executed.** A census of the messages found 26 thresholds in the registers of `neural_mi.places`, one more than the record lists, because A-10 added `warn_rows_per_dimension_below`. Fourteen messages already named the group. Ten warnings, a line of the data check and a line of the debug log were written again. The warning about the leverage of a fit named the flag `has_high_leverage` and no threshold. It now says that leaving out the rungs at gamma=1 shifts the intercept by more than `Rigorous(warn_leverage_above=...)` of its value. The line of the debug log about a large residual names `Rigorous(warn_residual_above=...)`. The line of the data check about the past of a channel names `Preprocessing(warn_predictable_fraction_above=...)`. The warning about many networks names the function of the call, as in `mi(warn_networks_above=100)`. Two warnings lost the names of the internal classes `ContinuousWindowDataset` and `CategoricalWindowDataset` at their start. The test is `test_every_threshold_that_only_warns_is_named_with_its_place` in `tests/test_setting_names.py`. For each threshold it looks for the named form in the source of the package. An argument of every function is found in the form that a message builds from the function of the call. No number of the snapshot changed.

## Phase P: pages, packaging and release

Each step says under **When** whether it can be done at any time or must wait for the code.

### P-01 Keep the history in the changelog and write the notes of the first release

**When.** Item 1 applies from the first step of the implementation. Items 2 and 3 can be done
at any time. Set the date at the tag.

**Decided on 4 Dec 2026, in the fourteenth answer.** The changelog contains the history of
every change of the library. The history is kept as a running record on `dev`. A change that
was tried and rejected has its place in it, with its measurements and the reason. This replaces
the first form of this step. That form replaced the file by one entry for the first release
and left the record to git.

**Why.** `CHANGELOG.md` has 5,287 lines and three parts. The section `[1.0.0]` has about 1,130
lines. It describes changes to things that no outside user saw, because the library was never
published. The development record under `[Unreleased]` has about 4,050 lines. Its newest entry
is first. Below it are the sections `[2.1.0]` and `[2.0.0]` from March 2026. On 4 Dec 2026 the
author added to the record the changes of Part 1 and the three trials that the former
`ROADMAP.md` described as tried and rejected.

**Change.**
1. Every step of this plan that changes the library adds an entry to the top of the development
   record. An entry has the form of the entries that are there. Its heading starts with `Added`,
   `Changed`, `Fixed`, `Removed`, `Tests` or `Tried and rejected`. Its text says what the library
   did before, what it does now and what a user sees. A paragraph of a new entry is one line (rule 9
   of `README.md`). The entries that are there are wrapped at 80 characters and keep their line
   breaks.
2. Move the text of the section `[1.0.0]` into the development record, below the entries of
   `[Unreleased]`, so that no part of the history is lost.
3. Write the section `[1.0.0]` again as the notes of the first release. Describe what the
   library does, from `README.md` and `reference/USING.md`: the functions of the quantities,
   the estimators, the processors, the rigorous correction, the permutation test, the
   transforms and the generators with exact answers. Add the supported versions of Python and
   torch and the known limits.

**Decided on 7 Dec 2026, in the twenty-first answer.** The changelog of `main` contains no
development record. The owner wrote that `main` has "a clean changelog (as it has now, compared to
dev changelog which is an ongoing history that should be kept and added to so that at any point in
the developmenet if we ever need to check something we have histroy of it)". The record stays on
`dev` and on the branch of the implementation. The owner has not been asked whether the changelog of
`main` contains the notes of item 3 at the release. Ask at the release, together with the choices of
P-03, P-05 and P-14.

**Done when.** The section `[1.0.0]` describes the library as a user meets it. Every step of the
plan that changed the library has an entry in the development record.

**As executed.** The owner answered on 9 Dec 2026 that the changelog of `main` starts fresh with the notes of the first release, and that `main` is not touched yet. Item 2 moved the 1135 lines of the section `[1.0.0]` of 30 Sep 2026 into the development record, below the entries of `[Unreleased]` and above `[2.1.0]`. Their heading is now "The notes written for 1.0.0 on 2026-09-30", with one paragraph that says why they are there. Item 3 wrote the section `[1.0.0]` again in 60 lines, from `README.md`, `reference/USING.md` and `reference/PARAMETERS.md`: the quantities and the two measurements, the signals, the estimators, encoders and critics, the steps around an estimate, the preparation of the data, the generators, the requirements and four known limits. Each limit is one that the pages state. The heading has no date. The date comes with the tag, together with item 3 of P-02. The older entries of the development record keep their line breaks, as the owner decided on 9 Dec 2026.

### P-02 Keep the version in one place

**When.** At any time.

**Why.** The version is written by hand in `pyproject.toml`, `neural_mi/__init__.py:2` and
`CITATION.cff`. The changelog and `paper.md` give 30 September 2026 as the date, and the commits
continue into November.

**Change.**
1. Declare the version as dynamic in `pyproject.toml` and read it from
   `neural_mi.__version__`.
2. Add a test that the version in `CITATION.cff` equals it.
3. Set the release date in the changelog, the paper and `CITATION.cff` when the tag is made.

**Done when.** The version string appears once in the repository outside `CITATION.cff`.

**As executed.** `__version__` in `neural_mi/__init__.py` holds the version. `pyproject.toml` declares `dynamic = ["version"]` and reads it through `[tool.setuptools.dynamic]`. setuptools reads a plain literal without importing the package. `read_configuration` of setuptools gives `1.0.0` from it. `docs/source/conf.py` already read `neural_mi.__version__`. `test_the_citation_gives_the_version_of_the_package` in `tests/test_docs_drift.py` compares `CITATION.cff` with `__version__`. Outside `CITATION.cff` the string `1.0.0` now appears in `neural_mi/__init__.py`, in the heading of the changelog section `[1.0.0]` and in one sentence of `CLAUDE.md`. Neither of the last two declares the version. Item 3 waits for the tag.

### P-03 Set the classifiers and test Python 3.13

**When.** At any time.

**Why.** `pyproject.toml` declares "Development Status :: 5 - Production/Stable" for a first
release. CI tests Python 3.11 and 3.12. This plan was prepared under Python 3.13 with torch
2.15, where the package imported and its small runs worked.

**Change.** Choose the status with the owner. Add Python 3.13 to the classifiers and to the
matrix of `.github/workflows/tests.yml`.

**Done when.** CI passes on the three versions.

**As executed.** The owner chose on 9 Dec 2026 to keep `Development Status :: 5 - Production/Stable`, because version 1.0.0 promises stable names. Python 3.13 joins the classifiers of `pyproject.toml` and the matrix of `tests.yml`. The environment of the session runs Python 3.13.18, and the suite passes there. The notes of 1.0.0 name the three versions since commit `770d5a4`. CI run 48406309582 of commit `6c5010c` passed on Python 3.11, 3.12 and 3.13, at the floors of the dependencies and in the job of the archives.

### P-04 Check what the wheel and the source distribution contain

**When.** After phase A.

**Why.** The audit built the wheel and found only the package, `py.typed` and the licence in it.
The source distribution was never built, and the repository has no `MANIFEST.in`.

**Change.**
1. Add `MANIFEST.in`. Include the changelog, the citation file, the licence and the README, and
   leave out `plan/`, `CLAUDE.md`, the ideas file (`IDEAS.md`), the tutorial data and the built
   documentation.
2. Add a CI job that runs `python -m build` and `twine check dist/*`, lists the archive, installs
   the wheel in a clean environment and imports it.

**Done when.** The job passes and the listing contains no file that should not ship.

**As executed.** `MANIFEST.in` includes `CHANGELOG.md`, `CITATION.cff`, `LICENSE` and `README.md`. It prunes `plan`, `tutorials/data` and `docs/_build` and excludes `CLAUDE.md` and `IDEAS.md`. The job `package` of `tests.yml` runs on Python 3.12. It builds both archives with `python -m build`, runs `twine check --strict` and lists every file of both archives in its log. A short script fails the job when an archive holds a file under `plan/`, `tutorials/data/` or `docs/_build/`, or the file `CLAUDE.md`, `IDEAS.md`, `paper.md` or `paper.bib`. It also fails when the source distribution lacks one of the four files. The script failed on a pair of test archives with a file of `plan/` and passed on a clean pair. The job then installs the wheel in a new virtual environment and imports the package outside the repository. `build` and `twine` are not installed in the environment of the session, so the job ran first at the push at the end of phase A. It passed in 113 s in run 48367636482 of commit `1e2d30d`, so no archive held a file that should not ship.

### P-05 Publish from a tag

**When.** After P-04.

**Why.** The repository has no publish workflow and no tag.

**Change.** Add `.github/workflows/release.yml`. On a tag `v*` it builds, checks and publishes
to PyPI through trusted publishing, after a first job that publishes to TestPyPI. The owner
registers the publisher on both sites, since only the account holder can.

**Done when.** A release candidate tag reaches TestPyPI and installs from it.

### P-06 Make the README work on PyPI

**When.** After P-05 has reserved the name.

**Why.** The README uses relative paths for its images, and PyPI cannot resolve them. Its
install line is `pip install .`.

**Change.** Use absolute URLs for the images and `pip install neural_mi` for the install line.

**Done when.** `twine check` reports no problem in the long description, and the page on
TestPyPI shows the images.

### P-07 Keep the ideas file beside the plan

**When.** Item 1 before phase L. Items 2 and 3 when the last step of the plan is done.

**Decided on 4 Dec 2026, in the fourteenth answer.** A running list of ideas stays on `dev`, under
another name than roadmap. It contains the ideas that are no part of the current work. The list has
one entry for the current work (the refactoring of the whole library). This entry is checked once
this plan is implemented. A change that was tried and rejected has its place in the changelog
(P-01). On 4 Dec 2026 the author renamed `ROADMAP.md` to `IDEAS.md` and rebuilt it in this way
(`plan/part2/README.md`, "The ideas file and the changelog"). The owner agreed to the name
`IDEAS.md` on 5 Dec 2026, in the sixteenth answer.

**Why.** One test of `tests/test_docs_drift.py` read `ROADMAP.md` beside the reference pages
(lines 285-287). It checks that a private name or a dotted path in backticks still exists in
the package. The test reads the file only when it exists, so since the rename it reads no such
file. The ideas file names settings, calls and internal functions as they are today. Every
rename and every move of this plan would fail a check of the file until the file is edited too.

**Change.**
1. Remove the branch of `tests/test_docs_drift.py` that looks for `ROADMAP.md`, and add no
   check of the ideas file.
2. When the last step of the plan is done, write the settings, the calls and the internal
   functions that the ideas file names as they are then.
3. Check the entry "Refactor the whole library" in the list at the top of the file.

**Done when.** `grep -n "ROADMAP" tests/test_docs_drift.py` shows nothing. The first entry of the
list in the ideas file is checked.

**As executed, item 2.** The final cleaning of 29 Dec 2026 wrote the names in `IDEAS.md` as the library has them. The functions of the quantities stand in the place of the modes. The terms of transfer entropy, `term_tasks`, `result.settings`, `time_transform`, `channel_transform` and `ladder._find_linear_region` stand in the place of their earlier names. Each paragraph of the file is one line. The rendered page was the same before and after its lines were joined. Item 3 waits for the release.

### P-08 Store the tutorial data as arrays, with their source

**After Part 1.** Lines 43-44 of `.gitignore` name `tutorials/data/*.npy` and
`processed_hippocampus_data_raw.pkl`. They do not name the two tracked pickle files, so item 4 adds
or changes lines there.

**When.** At any time.

**Why.** Tutorial 04 loads two pickles of 8.1 MB with `pickle.load`. A pickle can run code when
it is loaded. These two also refer to `numpy.core`, a path that numpy 2 deprecates. The data are
a subset of the CRCNS data set hc-11 (https://crcns.org/data-sets/hc/hc-11), recorded by
Grosmark and Buzsáki (2016). Nothing in the repository says so beside the citation in the
notebook.

**Change.**
1. Convert both files to `.npz` and load them with `allow_pickle=False`.
2. Add `tutorials/data/README.md` with the source, the citation that CRCNS asks for, and how
   the subset was made (the sessions, the time span and the processing).
3. Keep the files in the repository. The owner confirmed that a subset of a CRCNS data set may
   be redistributed with its citation.
4. Update the loading cell of tutorial 04 and the two lines of `.gitignore`.

**Done when.** `git ls-files tutorials/data` shows no `.pkl` file, and the README of the folder
names the data set.

**As executed.** The two tracked pickles are byte for byte the files that the processing notebook of the authors wrote beside the repository (`../data/process_hippocampus_data.ipynb`, cells 20 and 23). Its loader `load_maze_data` read the sessions `Achilles_10252013` (a linear track of 1.6 m) and `Achilles_11012013` (a circular track) of hc-11, without a threshold of speed. `tutorials/data/README.md` describes the five things that the loader kept. The spikes of a session are stored as the times of all neurons one after another and the number of spikes of each neuron, because an archive without pickle holds no list of arrays of different lengths. The loading cell of tutorial 04 defines `load_session`, which rebuilds the dict that the pickle held. Every key, array, dtype and number came back exactly. The README shows the same function. The citation that CRCNS asks for is taken from the page "About hc-11" of CRCNS on 9 Dec 2026. `.gitignore` ignores `tutorials/data/*.pkl` in place of the one pickle that it named. `import pickle` left the first cell of the tutorial, because no other cell used it. The two cells were edited and not run (rule 7).

### P-09 Build the documentation site without warnings

**When.** After phase A.

**Why.** `.github/workflows/docs.yml` runs `sphinx-build` without `-W`, so a warning does not fail
the build, and the workflow runs only on a push to `main`. The build was not run during the audit.
`docs/source/getting_started.md` includes two marked parts of `README.md`, and `USING.md` is
included once, so no text is shown twice.

**Change.** Build with `sphinx-build -W` in `.github/workflows/docs.yml`, and correct what the build
reports.

**Done when.** The build passes with warnings as errors.

**As executed.** The extra `docs` was installed in the environment of the session with the versions of `plan/part2/constraints.txt`: Sphinx 7.4.7, nbsphinx 0.9.8, myst-parser 2.0.0 and sphinx-rtd-theme 2.0.0. pandoc 2.12 came from Anaconda. The first build gave 87 warnings of two kinds. 85 said that Pygments has no lexer `ipython3`, the language that the five notebooks declare. IPython provides that lexer, so the extra `docs` now installs `ipython>=8.0`. The build ran with IPython 9.19.1. Two warnings said that the underline of the title "Transforms, estimators and models" in `api_reference.rst` was one character short. After the two fixes the build with `-W --keep-going` passes without a warning. `docs.yml` builds with these two options. The workflow still runs only on a push to `main` and on request, so its first run comes with the next update of `main`.

### P-10 Limit the CI runs

**When.** At any time.

**Why.** `tests.yml` runs the full suite with the slow tests on every push and sets no time
limit. `draft-pdf.yml` builds the paper on every push from an action pinned to `master`.

**Change.** Set `timeout-minutes` on each job. Build the paper only when `paper.md` or
`paper.bib` changes or on request, from a pinned version of the action.

**Done when.** A push that does not touch the paper does not start the paper job.

**As executed.** The two jobs of `tests.yml` stop after 45 minutes. On 9 Dec 2026 the whole suite took 10 to 16 minutes per job (run 48347637955). The job of the documentation stops after 30 minutes and the job of the paper after 15 minutes. These two limits have no measured time behind them. They only stop a run that hangs. `draft-pdf.yml` runs on a push that changes `paper.md` or `paper.bib` and on request from the Actions tab (`workflow_dispatch`). The action of the paper had two tags, `v1.0` and `v.1.0`, and the workflow used `master`. The last commit of `master` is of 23 Sep 2026, so every build since then used it. The workflow now names that commit, `af22ceb4b8f9eff6b3a13c05747ccc2f573cf2e6`. The push at the end of phase A (commit `1e2d30d`) changed no file of the paper and started only the workflow of the tests.

### P-11 Cite the software

**When.** At the release.

**Why.** `CITATION.cff` points to the papers and has no entry for the software, and the release
has no DOI. The repository has no code of conduct and no security policy. The former
`ROADMAP.md` gave one more reason. JOSS asks for an archived release with a DOI when it accepts
a paper, and a repository that is connected to Zenodo gets a DOI for every release.

**Change.** Archive the release on Zenodo and put its DOI in `CITATION.cff` and `paper.md`. Add
`CODE_OF_CONDUCT.md` and `SECURITY.md`. When the paper is accepted, `CITATION.cff` cites it.

**Done when.** GitHub's "Cite this repository" gives the software with its DOI.

**As executed, in part.** The owner chose on 9 Dec 2026 that security reports go through the private vulnerability reporting of GitHub. `SECURITY.md` asks for a report through the button "Report a vulnerability" on the tab "Security" of the repository. The owner switches the reporting on in the settings of the repository. On 10 Dec 2026 the owner named eslam.abdelaleem@gatech.edu as the address that receives reports of conduct. `CODE_OF_CONDUCT.md` adopts the Contributor Covenant, version 2.1, through a link to its text and names this address. The owner chose the link over a copy of the text. `CONTRIBUTING.md` points to the code of conduct and to `SECURITY.md`. The DOI of Zenodo comes with the release.

**As executed on 29 Dec 2026, the citation file.** `CITATION.cff` had named the paper of the estimators as the preferred citation, so the button "Cite this repository" gave the paper. The step moved the paper to the first place of the references, so the button gives the library. The message of the file says what the part "Citing" of `README.md` says. The DOI, the date of the release and the archive on Zenodo come with the release.

### P-12 Rewrite INTERNALS.md and TESTING.md for the new layout

**When.** After phases E, W and T.

**Why.** `reference/INTERNALS.md` describes the modules as they are today, with `_run_flat`,
`utils` and the two ladders. `reference/TESTING.md` must list every test file, and this plan
adds several.

**Change.**
1. Rewrite `INTERNALS.md` from the section "What the code looks like at the end" of
   `plan/part2/README.md`: the path of a call, the layers, the tree and the home of each concept.
2. Rewrite its sections on adding a quantity, an encoder, an estimator and a processor for the
   registries of phase R.
3. Describe the snapshot, the layer test and the surface test in `TESTING.md`.

**Done when.** `tests/test_docs_drift.py` passes and `INTERNALS.md` names no deleted module.

**As executed.** The owner approved the plan of the rewrite on 9 Dec 2026. `INTERNALS.md` now opens with the path of one call in six steps, the layers, the tree of the package and the home of each concept. They follow "What the code looks like at the end" and the code of today. The layers are the eight of `LAYERS` in `tests/test_layers.py`, with `repeats`, `places` and `results` where the test puts them. The design decisions stay. Their sentences that named `run()` for work that `_estimate`, `groups_repeats` or the public functions do now name that function. The part on extending the library has the four recipes of the plan: a quantity, an estimator, an encoder and a processor, each with the table that it touches. A fifth, short recipe for a measurement replaces the old recipe for an analysis mode, because the mode of a measurement is still declared in `MODES`. `TESTING.md` gains the section "Three tests that guard every change" on the snapshot, the layers and the public surface. Each part gives the command that records a change made on purpose. The rows of these three tests point to the section. The snapshot has 66 cases, where the row said 60. Two titles and five rows named `run()` or the analysis modes, and the row of `call_factory.py` named `run.Call`. `tests/test_docs_drift.py` passes, so every name of the two pages exists in the package.

### P-13 Rewrite USING.md around the functions, and run the tutorials again

**When.** After phases A and N.

**Why.** `reference/USING.md` presents the modes and the named functions as two lists that
overlap. After phase A a call makes three choices. The function says what is measured. Its own
arguments say where and when: the windows, `lag` and `pairwise`. The two steps and the groups of
settings say how the quantity is estimated and checked. The five tutorials and the notebook of
the README figures store their outputs, and the API and some numbers have changed.

**Change.**
1. Organise `USING.md` as the fourteen functions, then the signals and the arguments of a function,
   then the two steps and the groups of settings.
2. Generate its table of what each function accepts from the signatures.
3. Say what `_raw` means in a key of a result, and show `grouped_warnings()` in a `with`
   statement (`names.md`, "For the session that renames").
4. Run the five tutorials and `docs/figures/readme_figures.ipynb` again. Compare every number
   that a reference page quotes with the new outputs.
5. Update the examples of `README.md` and `paper.md`.
6. Join the lines of every paragraph and of every list item that still has a forced line break, in
   the pages of `reference/`, in `README.md`, in `CONTRIBUTING.md` and in the Markdown cells of the
   tutorials (rule 9 of `README.md`). A code block, a table, a heading and a line that ends with
   two spaces keep their line breaks. Write the joining as a small script and read its diff.
   `plan/part2/established/forced_line_breaks.py` counts the lines that are left. The older entries
   of `CHANGELOG.md` keep their line breaks. The owner has not been asked about them.

**Done when.** Every notebook runs from a clean kernel, and `tests/test_docs_drift.py` passes.
`python plan/part2/established/forced_line_breaks.py` prints 0 for every page and for every
tutorial.

**As executed, item 6.** `plan/part2/established/join_line_breaks.py` joined the lines of the pages of `reference/`, of `README.md`, of `CONTRIBUTING.md` and of the Markdown cells of the five tutorials and of `docs/figures/readme_figures.ipynb`. markdown-it rendered every page and every cell before and after the join, with the plugins of the documentation for formulas and fences. The HTML was the same once runs of whitespace were made one space. `forced_line_breaks.py` then still counted 94 lines: 69 lines of display formulas between `$$` lines, 20 fences `:::` of admonitions and 5 lines of HTML in `README.md`. None of them is a paragraph, so the counter now leaves these three blocks out, as it leaves out a code block. It gives 0 for every page and every tutorial. The site builds with `-W` after the join, and `tests/test_docs_drift.py` passes. The other items of the step are open.

**As executed, item 4.** The five tutorials and `docs/figures/readme_figures.ipynb` ran from a clean kernel of the environment of the repository, one after another, through nbclient, without an error. The runs took 33 s, 1373 s, 405 s, 980 s, 627 s and 20 s. The figure notebook reuses its cached sample sweep (`sample_sweep.json`). nbclient stores every update of a progress bar, so the outputs then went through the `CoalesceStreamsPreprocessor` of nbconvert. It merges the stream outputs of a cell and applies their carriage returns, as JupyterLab does when it saves a notebook. A script compared the outputs before and after with the text of the notebooks and with the pages. No page, no README and no Markdown cell quotes a number that changed. The README quickstart still prints 1.986 bits, as the figure notebook checks. One statement of tutorial 03 described a warning that the new run no longer gives: a held-out curve that was still rising at a window of twenty. The two sentences on it were removed. The other statements of the five tutorials and of `ANATOMY.md` still hold with the new numbers. Tutorial 04 now keeps 1136 of 2646 windows of the circular session at a window of 1 s, where the stored output said 1754, because phase W changed the rules of coverage. Its text already said that the criterion drops more than half of the windows. Of the figures, only `docs/source/_static/anatomy_curves.png` changed.

**As executed, items 1, 2, 3 and 5.** The owner approved the plan of the rewrite on 9 Dec 2026 and said that the owner updates `paper.md` separately. A script moved the 53 sections of `USING.md` whole into a new order: the install and a first estimate, what comes back, the functions, the signals and the arguments of a function, the steps, repeats and grids, the groups of settings, plotting, and speed and logging. Four parts got an introduction of their own. The introduction of "Choosing the analysis" gave way to the introduction of the functions, and the section `estimate` is now the section `mi` with one opening sentence. Two sentences of the old part on the named quantities name the functions over time. Every heading that another page links to kept its text, so no link broke. The strict build of the site confirms this. One link inside the page named the old part and now names the functions. A comparison of the lines before and after found no other line lost. The table "What each function accepts" is built from the signatures by `functions_table` in `tests/test_docs_drift.py`. The test fails when the page differs, and `python -m tests.test_docs_drift` writes the table again. Item 3 was done by N-06, which says what `_raw` means. The part on messages now shows `nmi.grouped_warnings()` in a `with` statement as code. For item 5, the README quickstart still gives its printed numbers (item 4), and the comment of the extra `vision` names the networks of torchvision. `paper.md` is left to the owner.

### P-14 Remove this folder

**When.** Before the release branch is cut.

**Why.** The plan describes work that is finished by then.

**Change.**
1. Delete `plan/` from the branch that is released.
2. `CLAUDE.md` in the root of the repository names files of the plan. Ask the owner whether the
   file stays on the released branch. If it stays, remove every sentence that names `plan/`.

**Done when.** `git ls-files plan` shows nothing on that branch, and `grep -n "plan/" CLAUDE.md`
shows nothing or the file is gone.

**After the twenty-first answer.** The released branch is `main`. The owner updates `main` from
`dev` in one commit that leaves out `plan/`, the sources of the paper, `IDEAS.md` and the
development record of the changelog (`README.md`, "The twenty-first answer"). That update does item
1 for `main`. `main` has no `CLAUDE.md` on 7 Dec 2026. Ask the owner whether `plan/` is deleted from
`dev` as well once Part 2 is implemented.

**After the twenty-second answer.** The owner confirmed on 7 Dec 2026 that `CLAUDE.md` is no file of
`main`, so item 2 needs no question for `main`. The first commit of the branch `streamlined` added
the branch to the branches of `.github/workflows/tests.yml` and changed the sentence of `CLAUDE.md`
on the pushes that run the tests (`HANDOVER.md`, "Set-up"). When the branch has returned to `dev`,
ask the owner whether the two changes are taken back.
