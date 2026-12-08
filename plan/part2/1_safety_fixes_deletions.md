# Phases S, B and X: the safety net, the fixes and the deletions

These three phases prepare the ground. Phase S adds the checks that let every later step show
that it preserved behaviour. Phase B fixes the behaviours that are wrong today and that can be
fixed without restructuring anything. Phase X deletes the code that nothing reaches, so that the
later phases move and merge less code.

## Phase S: the safety net

The existing suite has about 2,780 tests in 74 files, with oracle tests that compare estimates
with exact values. It does not show that a refactoring left every number where it was. The steps
below add that check and three guards against the kinds of drift that this plan removes.

### S-01 Record the baseline of the test suite

**Why.** Later steps need a reference for what passed and how long it took.

**Change.**
1. Install the package with `plan/part2/constraints.txt` (`plan/part2/HANDOVER.md`, "Set-up"). The
   file pins the versions of the planning sessions, so that the snapshot of S-02 compares numbers
   on one set of versions in every session.
2. Run `python -m pytest -q` and `python -m pytest -m "not slow" -q` on the starting commit.
3. Write `plan/part2/BASELINE.md` with the commit, the versions of Python, torch and numpy, the
   number of tests, any failure and the wall time of both runs. List the skipped tests with the
   reason of each skip. `plan/part2/HANDOVER.md` gives the numbers of the planning under "What the
   planning measured". With the pinned versions, 2753 tests of the fast part passed and 4 were
   skipped on 4 Dec 2026. The last four fixes of Part 1 added tests after that day.

**Done when.** `plan/part2/BASELINE.md` exists and the suite passes, or each failure is listed in it.

### S-02 Add a characterisation snapshot of every mode and named function

**After Part 1.** `tests/test_flow.py` compares the two routes of a call with each other and stores
no numbers, so this step is still needed. Part 1 guarded its own steps with a script of 49 calls.
The script is now `plan/part2/numbers_guard.py`. Its calls are a first list of cases.

**Why.** A step that only moves or merges code must leave every result identical. The oracle
tests allow a tolerance, so they cannot show this.

**Change.**
1. Add `tests/characterisation/cases.py` with one small function per case. Each case calls the
   library on synthetic data with a fixed seed, `device='cpu'` and a few epochs, and returns the
   result. The cases cover every path that the plan touches:
   - each of the ten modes, with `mode='transfer'` once in both directions
   - each of the twelve named functions, one of them with a list for its own window
   - the estimators `infonce`, `smile` and `ksg`, with `ksg` also on a conditional quantity
   - rows given already, windows cut on a regular clock, a stream that starts late, spike times,
     binned spikes and a categorical stream
   - `shift_windows` on and off
   - a `sweep_grid` over `run_id` and over `window_size`
   - the rigorous correction on plain MI, on conditional MI and on one named function, with
     `gamma_range=range(1, 4)`
   - a permutation test with three trials
   - `use_decoder=True` and `return_embeddings=True`
   - one case run with `n_workers=2`
2. Add `tests/characterisation/record.py`. It runs every case and writes
   `tests/characterisation/snapshot.json`. For each case it stores the mode, the sorted column
   names of `dataframe` and `runs`, every numeric column of both tables, the scalar entries of
   `details`, and the shapes and sums of any returned embeddings. It also stores a fingerprint of
   the machine: the platform and the versions of Python, torch and numpy.
3. Add `tests/test_characterisation.py`. It runs every case and compares it with the snapshot,
   with a relative tolerance of 1e-6. It skips with a clear message when the fingerprint differs,
   because training amplifies the rounding differences between machines.
4. Establish first that each case gives the same numbers in two runs in one process and in a
   fresh process. Leave out any case that does not, and report it.
5. Keep the whole module under about three minutes with `-n auto` by shrinking the data and the
   epochs. Add the file to `reference/TESTING.md`.

**Done when.** `python -m tests.characterisation.record` followed by `python -m pytest
tests/test_characterisation.py` passes twice in a row.

**As executed.** The 60 cases are the 49 calls of `numbers_guard.py` and 11 more: `estimator='infonce'` by name, a Y stream that starts 50.5 samples after X, a list for `k` of `active_information_storage`, the other seven named functions that the guard did not call, and `transfer_entropy` with the rigorous correction. Each case runs with one thread in torch, also in each worker of a pool, because the number of threads can change the order of a sum. Item 4 found no case to leave out. Each case gave the same numbers to the last digit in two runs in one process and in two fresh processes. `python -m tests.characterisation.record --twice` repeats the first of these checks. The snapshot stores three things that item 2 does not list: the text columns of both tables, every table in `details` (such as the networks of a rigorous ladder), and the sum of the absolute values of an embedding beside its sum. A step that moves code must leave these as they are too. A stored zero matches any value within 1e-12 of zero. The module runs in about 18 s with `-n auto` on the machine of `BASELINE.md`.

### S-03 Add a test of the import layers

**Why.** Seven groups of imports point upward or form a cycle today. They work only because
the imports sit inside functions (35 of them in `analysis/`). Without a test the cycles return.

**Change.**
1. Add `tests/test_layers.py`. It parses every module of `neural_mi` with `ast` and collects the
   imports of other `neural_mi` modules at module level and inside functions.
2. The test contains the layer table of `plan/part2/README.md`, mapped onto today's module names, and
   fails on an import that points to a higher layer.
3. The test contains an allowlist of today's violations. Each entry names the step that removes it.
   An entry that no longer matches an import fails the test, so the list can only shrink.
4. The test fails on any import of a `neural_mi` module inside a function, except on a second
   allowlist. That list contains the imports that guard an optional package (torchvision,
   scikit-learn, umap) and, for now, the ones that avoid a cycle, each with its step.

**Done when.** The test passes, and removing one entry of the allowlist makes it fail.

**As executed.** The test maps the 54 modules of today onto the seven layers. `utils` sits in layer 0 until L-05 deletes it, because its code goes to layers 0 to 4. An entry of an allowlist names the module, the function and the imported module, so a new import in another function fails the test. `UPWARD` has 20 entries. `INSIDE_FUNCTIONS` has 120. Only 9 of the 120 imports avoid a cycle today. 85 avoid none and are tagged L-13. The 20 imports inside functions of `data/` are tagged W-09. The test reads the imports of the package only, so an import of torchvision, scikit-learn or umap inside a function needs no entry. Four upward imports have no step that removes them. `Results.plot` and `Results.animate` import `visualize` (layer 6). `Results.best` imports `training.epochs` (layer 2). `permutation._trial` imports `analysis.modes` (layer 4). They are tagged E-14, the step whose **Done when** empties both lists. Moving them to the top of their modules does not end them, so E-14 needs a decision for them. L-07 changes the import of the figures in `modes.py`. The import then points from layer 4 to layer 6, so L-07 adds an entry for it with the tag E-11, as item 5 of L-07 says. The test fails when one entry of either list is removed. It also fails on an entry that no import matches.

### S-04 Add a snapshot of the public surface

**Why.** Phase A changes the API on purpose. Every other phase must leave it alone.

**Change.**
1. Read `tests/test_contract.py` and `tests/test_run_config_api.py` first and extend them where
   they already pin part of the surface.
2. Add `tests/public_surface.txt` with the names in `neural_mi.__all__`, the signature of `run`
   and of each named function, and the fields of each config class.
3. Add a test that rebuilds the text and compares it with the file.

**Done when.** The test passes, and renaming one argument of `run` makes it fail.

**As executed.** Neither `tests/test_contract.py` nor `tests/test_run_config_api.py` pins a part of the surface as a list. The record therefore has a test file of its own, `tests/test_public_surface.py`. The file lists the parameters of all 17 public functions: `run`, the twelve named functions, `set_verbosity`, `set_verbose`, `grouped_warnings` and `extract_embeddings`. It lists the fields of all 16 public dataclasses: the 15 config classes and `Results`. A parameter is written with its name, its kind and its default, without its annotation, because a user passes names and values. Two steps outside phase A change the surface as well. L-05 removes `utils` from `__all__`. X-09 deletes `set_verbose`. Each of them writes the file again with `python -m tests.test_public_surface`. Renaming `seed` of `run` to `random_seed` made the test fail, with that one line in its message.

### S-05 Add a test that no signature repeats a default

**Why.** `reference/INTERNALS.md` says that a default has one home, but the signatures of
`_run_flat` (run.py:1045-1128), `run_rigorous_scalar_analysis` (rigorous.py:959-975),
`run_precision_analysis` (precision.py:43-48) and `run_dimensionality_analysis`
(dimensionality.py:423-447) repeat schema defaults as literals.

**Change.**
1. Add a test that reads every function signature in the package with `ast`. A keyword argument
   whose name is a key of `BASE_PARAMS_SCHEMA` or of a mode's settings must default to `None` or
   to a call of `default_of`.
2. Start with an allowlist of today's offenders, each with the step that removes it (most are
   removed by E-12).

**Done when.** The test passes with the allowlist and fails without it.

**As executed.** The test is `test_no_signature_repeats_a_default` in `tests/test_schema_defaults.py`. That file already checked the defaults of the parameters below the public signatures, for the keys of the schema only and for literals only. The new test checks the settings of the modes as well and allows only `None` and `default_of()`, so it replaces the older check of the parameters. The older test keeps its check of the fallbacks of `.get`. The test leaves out `run()`, the named quantities and the functions of the generators. Their signatures write the defaults for the person who calls them, and the signatures of the end keep such defaults (`call_forms.py`). The list holds 73 parameters in 24 signatures, 22 of them in `_run_flat`. Every entry names E-12, because item 5 of E-12 removes every literal default that this list holds, and its **Done when** asks for an empty list. A step before E-12 that deletes one of these functions deletes its entry. The test fails without the list, on a parameter that the list does not name, and on a listed parameter that no signature repeats any more.

## Phase B: wrong behaviours fixed on their own

Part 1 took over this phase. The steps B-01 to B-15 are in `plan/part1/fixes.md`. The steps C-01 to
C-04 of the same file fix, each in its own place, four behaviours that this plan had left to the
consolidation (steps E-01, E-06, E-11 and W-01). B-14 fixes the fifth (step A-05). The
consolidation still removes the second copy of code behind each of them.

## Phase X: code that nothing reaches

Part 1 took over the steps X-01 to X-07 and X-10 (`plan/part1/fixes.md`). The three steps below
remove or change a public name, so they stay in Part 2.

### X-08 Delete the two plots that nothing calls

**Why.** `plot_cross_correlation` and `analyze_mi_heatmap` (visualize/plot.py) are called by nothing
in the library, the tutorials or the README. `reference/USING.md:1726-1727` lists them, and
`reference/MESSAGES.md:910` documents one of their messages. `analyze_mi_heatmap` chooses a
configuration by a rule that the owner no longer supports, and `Results.best` is the tool that ranks
configurations (A-07). The cross-correlation returns in A-10, as the Gaussian estimator with
`mode='lag'`.

**Change.** Delete both functions, their exports in `visualize/__init__.py` and their tests in
`tests/test_visualize.py`.

**Pages.** Remove the two rows of `USING.md` and the entry of `MESSAGES.md`.

**Done when.** `grep -rn "plot_cross_correlation\|analyze_mi_heatmap" neural_mi/ reference/`
shows nothing.

### X-09 One switch for messages, and a warning for what needs attention

**After Part 1.** Item 4 is done, and the docstring of `run` states the level correctly
(run.py:843-846). Step B-09 of Part 1 turned the fallback to an MLP decoder into a warning, so that
example no longer applies. The package has no call of `logger.warning` and one call of
`logger.error`, for the ladder that cannot be fitted (analysis/rigorous.py:583). Item 3 is therefore
that one call. A comment at logger.py:61 also names `set_verbose`, and the search of Done when finds
it.

**Why.** The library reports through two channels, and the rule that separates them is written
nowhere. The logger shows what the library is doing, and `set_verbosity` sets its level for the
session (logger.py:108-130). `set_verbose` is a second function for the same switch
(logger.py:150-160). It calls `set_verbosity` with one of two levels, no code or tutorial calls
it, and three pages document it. `run(verbose=...)` sets the level for one call. Python warnings
are the second channel. Some messages are on the wrong channel today. The fallback to an MLP
decoder is a log line that the default level hides (B-09), and a ladder that cannot be fitted is
a log line at error level followed by a silent drop (analysis/rigorous.py:582-583).

**Change.**
1. Write the rule in the docstring of the messages module, as principle 4 of `plan/part2/README.md`
   states it. What the library is doing is a log message. Anything that may change how a result
   should be read is a Python warning. A call that cannot proceed raises. State principle 5 there as
   well. A message is written for a person who uses the library for the first time. It names no
   earlier form of the library.
2. Keep `set_verbosity(level)` for the session and `verbose=` for one call. Delete `set_verbose`
   and its export in `neural_mi/__init__.py`. `set_verbosity` takes its levels in lower case, as
   in `'error'`, like every other value of the library (the owner, 4 Dec 2026, N-03).
3. List every call of `logger.warning` and `logger.error` in the package, and turn each one into
   a Python warning or an exception by the rule.
4. Correct the docstring of `run`. It says that `verbose=False` shows only errors, while the
   code sets the level to warnings (run.py:1170).

**Pages.** Remove `set_verbose` from `reference/MESSAGES.md:918`, `reference/USING.md:1765` and
`docs/source/api_reference.rst:107`, and state the rule once in `reference/USING.md`.

**Done when.** `grep -rn "set_verbose\b\|logger.warning\|logger.error" neural_mi/` shows nothing.

**As executed.** `set_verbosity` documents its levels in lower case and still reads a level in capitals, as the record of the names says (`names.md`, "`'error'`, with the capitals still accepted"). It also keeps the integers from 0 to 4. The one call of `logger.error` became a `UserWarning`, because the call goes on without the configuration whose ladder cannot be fitted. The warning names that configuration and says that the result leaves it out. `reference/MESSAGES.md` documents it under "Bias correction". `tests/public_surface.txt` loses `set_verbose`.

### X-11 Replace seaborn by matplotlib

**Decided.** The owner decided on 4 Dec 2026, in the thirteenth answer, that seaborn goes and
that this step is executed with the plan. The step was optional before.

**Why.** seaborn is a required package, and the library uses four of its functions: `heatmap`
(results.py:309 and visualize/plot.py:168), `stripplot` (plot.py:380), `despine` (plot.py:105,
245, 320, 416, 602) and `color_palette` (plot.py:293).

**Change.** Write each of the four with matplotlib and remove seaborn from `pyproject.toml`.

**Numbers.** No number changes, but every figure looks slightly different, so the README figures
and the tutorials must be drawn again in P-13.

**Done when.** `grep -rn seaborn neural_mi/ pyproject.toml` shows nothing.

**As executed.** `results.py` holds the new `_heatmap`, beside the other drawing functions that L-07 moves to `visualize/figures.py`. `plot_sweep_heatmap` imports it from there. `_heatmap` keeps the first row at the top, writes each value in a dark or a light colour by the luminance of its cell, and leaves masked and NaN cells empty, as seaborn did. `visualize/plot.py` has `_despine` and `_colours` for the other two functions. The rungs of a ladder were drawn by `stripplot` at the places 0 to k-1, while the mean and the fit stand at gamma - 1. The two agree only when the values of gamma are 1 to k. The rungs now stand at gamma - 1 too, with a jitter from a generator of their own. A run with seaborn blocked from import drew a pairwise matrix, a sweep heatmap and a ladder.
