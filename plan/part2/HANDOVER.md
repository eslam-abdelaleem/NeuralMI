# Handover to the session that implements Part 2

You are a session that implements Part 2 of the plan. This file says where the work stands, how
to set up the machine, what to read, how one step is done, and what to do when a step does not
go as written. The owner is Eslam. `CLAUDE.md` in the root of the repository collects how the
owner wants a session to work: how to write, how to use agents and when to push. This file adds
what is specific to the implementation.

The planning sessions wrote this file on 4 Dec 2026. They rewrote the section "The state of the
plan" on 7 Dec 2026, when the planning ended. Each implementing session adds one entry to the log
at the end.

Three words of the plan need a note. The plan calls the planning sessions "the author". A step has a
letter for its phase and a number, as in W-13. The steps B-01 to B-25 are the fixes of Part 1
(`plan/part1/fixes.md`).

## The task

Part 1 made the library correct and coherent as it is. It is executed and pushed. `main` has the
library of Part 1 since 7 Dec 2026 (commit `892dfba`). The whole test suite passed on the machine of
the planning on 7 Dec 2026, with 2821 passed tests and 12 skipped tests.

Part 2 consolidates the package before its first release. The library was built in steps, and
several steps left a second copy of code that already existed. Part 2 removes the copies, so
that each concept is defined in one place. It also gives the public API the form that the owner
decided. Nothing is released, so no step keeps an old name alive.

The work is 102 open steps in ten phases. An eleventh phase, B, was executed by Part 1. The index
at the end of `README.md` lists every step. A tick marks the 21 steps that Part 1 closed.

## The state of the plan on 7 Dec 2026

**Decided.** The owner decided the form of a call, every name, the groups of settings, how a call
describes its signals and how a continuous signal is read. `README.md` lists every decision under
"Decisions". The names are in `names.md`. The last decisions are of 7 Dec 2026. The steps contain
them.

- A signal is a plain array or a record that describes it, as in `nmi.mi(nmi.Spikes(spike_times,
  bin_size=0.01), nmi.Continuous(speed, timestamps=t), window_size=0.5)`. The group
  `nmi.Processing` goes (A-15, `signals.md`).
- Plain MI is one function, `mi`, with `window_size` (A-15).
- The four functions with a direction take their two signals by the required keywords `source=`
  and `target=`, as in `nmi.transfer_entropy(source=x, target=y, history_window=5)` (A-02, A-03).
- A message is written for a person who uses the library for the first time and names no earlier
  form of the library (principle 5 of `README.md`).
- One rule answers a name that a place does not have, in every place where a call writes a name
  (A-02, item 4).
- A text that a step writes has no forced line break inside a paragraph. A docstring and a comment
  of a Python file keep the line length of the code (rule 9 of `README.md`).
- The implementation happens on the branch `streamlined`. The first commit of the branch adds it to
  the branches of `.github/workflows/tests.yml` (item 1 of "Set-up").

**Every phase is ready.** Work through the phases in the order of the table.

| Order | Phase | File | Open steps | Note |
|---|---|---|---|---|
| 1 | S: the safety net | `1_safety_fixes_deletions.md` | 5 | |
| 2 | X: code that nothing reaches | `1_safety_fixes_deletions.md` | 3 | |
| 3 | L: moves that put each module in its layer | `2_moves_registries.md` | 13 | Step P-07 runs before it |
| 4 | R: one table for each kind of name | `2_moves_registries.md` | 6 | |
| 5 | E: one path from a call to its result | `3_engine.md` | 14 | |
| 6 | W: one window grid and the data layer | `4_data_training.md` | 16 | It runs with the public API of today |
| 7 | T: the trainer and the task | `4_data_training.md` | 8 | |
| 8 | A: the public API | `5_api_pages_release.md` | 15 | The introduction of the phase gives the order of its steps. A-11 runs after N-08 |
| 9 | N: the names | `5_api_pages_release.md` | 8 | |
| 10 | P: the pages, the packaging and the release | `5_api_pages_release.md` | 14 | Each step says under **When** what it waits for |

The phases run in the order of their files, with the two exceptions that the table names. Item 1 of
step P-07 removes a branch of a test that looked for the former `ROADMAP.md`, so it runs before
phase L. A-11 is written with the names after the renaming, so it runs after the last step of phase
N.

**What is open or assumed.** The table lists what the owner has not decided and what the owner
has not confirmed. It gives the steps that each point touches and what you do.

| Open or assumed | The steps that it touches | What you do |
|---|---|---|
| The table of what can be combined with what | E-08 | Fill the table as the step says. Show it in the report of phase E |
| The names of the two new settings of a spike signal, `warn_window_start_spike_fraction_above` and `start_pad_fraction`. The owner read both names and did not remark on them | W-11 | Use the two names |
| Details of the author in the steps on the windows. Each step marks them with the words "detail of the author" or "has not seen" | W-07, W-13 to W-16 | Do the steps as written. List these details in the report of phase W |
| Nine keys of the result of a function with a direction: the seven keys of N-06, item 5, and `channel_source` and `channel_target`. The owner took the form with `source` and `target` and did not remark on the names. No reader has read them | A-03, N-06 | Use the names. List them in the report of the phase |
| The parameter `x` of the one recording that a function with a direction takes with `pairwise` | A-03 | Use it |
| The time step of a function over time whose signals give different steps. The author applied two written rules, principle 2 and the rule on recorded samples | A-15, item 7 | Do the item as written. Show one example in the report of phase A |
| The names of the two options of the Gaussian estimator, `ridge_fraction` and `warn_rows_per_dimension_below`. The owner has not seen the second one. The owner chose the default of the first one on 28 Dec 2026 (F-138) | A-10 | Use the names. List them in the report of phase A |
| The older entries of `CHANGELOG.md` are wrapped at 80 characters. The owner has not been asked whether they are joined | P-13 | Keep their line breaks. Ask in the report of phase P |
| The choices of the release. They include how the branch of the implementation returns to `dev` and to `main`, whether its name then leaves the branches of `tests.yml`, whether `plan/` is deleted from `dev` and whether the changelog of `main` contains the notes of the release | P-03, P-05, P-14 and the items 2 and 3 of P-01 | Ask before these steps. Item 1 of P-01 applies from the first step (rule 8) |

The search below finds every place where a step marks a detail of the author.

```bash
grep -n -i "detail of the author\|details of the author\|has not been asked\|has not seen\|not confirmed" plan/part2/[1-5]_*.md
```

`README.md` records the discussion behind each decision. Its parts "The thirteenth answer" to "The
twenty-second answer" say what the owner answered on each day and what the author established for
the answer. The last five are of 7 Dec 2026. "The eighteenth answer" gives the decision on the
signals and on plain MI. "The nineteenth answer" gives the direction and the rule on messages. "The
twentieth answer" and "One answer for a name that a place does not have" give the rule on names.
"The twenty-first answer" says how the branches are used and gives the rule on line breaks. "The
twenty-second answer" gives the name of the branch and records the update of `main`.

## Set-up

The implementation runs on the owner's machine. The planning ran in a cloud session.

1. Work on the branch `streamlined`. The owner decided on 7 Dec 2026 that the implementation starts
   from `dev` on a branch with this name and that all work of Part 2 happens there. If the branch
   does not exist, create it from `dev`.

   ```bash
   git fetch origin dev
   git checkout -b streamlined origin/dev
   ```

   The first commit of the branch adds it to the test workflow. The owner agreed to this on 7 Dec
   2026. In `.github/workflows/tests.yml`, change the line `branches: [ main, dev ]` under `push` to
   `branches: [ main, dev, streamlined ]`. Leave the line under `pull_request` as it is. The same
   commit corrects two sentences of `CLAUDE.md`. The section "Git" says that a push to a branch
   other than `dev` and `main` runs no test on GitHub. Write there that a push to `streamlined` runs
   the suite as well. The section "Line breaks" gives the line length of a docstring and of a
   comment as a reading of the planning session. Write there that the owner confirmed the reading on
   7 Dec 2026.

   A later session continues on the branch. It starts with the log at the end of this file and with
   the ticks in "Index of steps" of `README.md`.

   ```bash
   git checkout streamlined
   git pull
   ```

   Do not commit to `dev` or to `main`. `CLAUDE.md` says under "Git" what each branch is for.
2. Install the package with the versions of the planning sessions, in an environment of its own
   with Python 3.13. Use the environment that the owner names. Without one, create it in the root of
   the repository, where `.gitignore` lists `.venv/`.

   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   pip install -c plan/part2/constraints.txt -e ".[test]"
   ```

   The install takes several minutes on Linux, because the torch package of PyPI brings the CUDA
   libraries there. P-13 runs the notebooks and needs the extra `tutorials` as well, as in
   `pip install -c plan/part2/constraints.txt -e ".[test,tutorials]"`. `constraints.txt` pins no
   package of that extra.
3. Check the state before you change anything.

   ```bash
   python -c "import neural_mi, torch, numpy; print(neural_mi.__version__, torch.__version__, numpy.__version__)"
   python plan/part2/names_grammar.py
   python plan/part2/call_forms.py
   python -m pytest -m "not slow" -q
   ```

   The first command prints `1.0.0`, a torch version that starts with `2.15.0`, and `2.5.3`. The
   second ends with "Every suggested name follows the rules that cover it." The third starts with
   "the 47 example calls fit their signatures". The fourth took about six minutes on the four cores
   of the planning machine. It ended there with "2799 passed, 12 skipped" at the commit of B-25,
   the last commit that changed the package.

**Run the tests as `python -m pytest`.** On the machine of the planning the bare command `pytest`
starts another installation that has no pytest-xdist. That installation stops with "unrecognized
arguments: -n". `python -m pytest` uses the packages that you installed.

**Keep the versions fixed.** The snapshot of step S-02 stores the numbers of small training runs.
Its test skips on a machine with another platform or with another version of Python, torch or numpy.
A session that installs newer packages would therefore work without the safety net and would see
only a skipped test. Install with `constraints.txt` in every session. Run every session of the
implementation on the same machine. The tests on GitHub run Python 3.11 and 3.12 without
`constraints.txt`, so the test of the snapshot is skipped there. If a version must change, change
the file in a commit of its own and regenerate the snapshot in that commit. The planning tested the
file. An empty environment with these versions gave the same numbers as the machine of the planning
in all 49 calls of `numbers_guard.py`.

**What the planning measured.** The numbers are of a cloud machine with four cores and no GPU. Your
machine gives other times. It can also give other counts of skipped tests. Step S-01 records the
runs of your machine and lists the skipped tests with the reason of each. On 4 Dec 2026, in an empty
environment that was installed as in step 2, the fast part of the suite ended with 2753 passed tests
and 4 skipped tests in about six minutes. The 22 slow tests passed there in about three minutes. The
machine of the planning itself has no torchvision, so 8 tests of the torchvision encoder were
skipped there as well. On 7 Dec 2026, after the last four fixes of Part 1 (B-22 to B-25), the whole
suite ended on that machine with 2821 passed tests and 12 skipped tests in about eight minutes. On
GitHub the whole suite passed on the same day for the same package. It gave 2829 passed tests and 4
skipped tests on Python 3.11 and on Python 3.12. With the oldest supported packages it gave 2828
passed tests and 5 skipped tests.

**What the network of the planning allowed.** `download.pytorch.org` was blocked in the cloud
environment of the planning, so the CPU build of torch and the pretrained weights of torchvision
could not be downloaded there. A test must not need pretrained weights (A-11).

## What to read

Read in this order. The plan is long. Most of `README.md` records a discussion that is over.

1. `CLAUDE.md` in the root. Load the writing skill that it names before you write a page, a
   docstring, the text of a warning or a report.
2. This file.
3. `README.md` of this folder, in parts. Read the sections "How to use this plan" with its
   nine rules, "The principles that every step follows", "The model behind the library", "What
   the code looks like at the end", "Decisions" and "Index of steps". They are about 540 lines.
4. The introduction of the phase that you work on, and each step right before you do it.
5. For phase A and phase N: `call_forms.py`, `names.md` and the record of the names in
   `names_readings.jsonl`. In `README.md`, read the three parts that start with the bold words
   "How a setting is passed", "The names of the arguments of a call" and "One answer for a name
   that a place does not have".
6. For phase W: the section "A window contains recorded samples only" of `README.md`.
7. For phase W and phase A: `signals.md`. It says how a call describes its signals and where
   each setting of `nmi.Processing` is written.

The rest of the section "The public API at the end" describes forms that were set aside. Read it
only when you want the reason for a decision. `plan/part1/` records what Part 1 did, and
`plan/evidence/` contains the audits that the plan was built from.

## How one step is done

The nine rules of `README.md` ("How to use this plan") apply to every step. The order below
puts them into one pass.

1. Read the step, with its paragraphs **After Part 1** and **After the decided form** when it has
   them. The line numbers of the plan refer to commit `1b49b14`, the last commit of the planning
   that changed the package. They drift with the first steps, so find a symbol by its name.
2. Read the code that the step names. Where the step says "establish first", it names a fact
   that you check in the code before you edit. Keep the result for the commit message.
3. Make the change together with its tests, its pages and its entry in the development record
   of `CHANGELOG.md` (rule 8). A moved or renamed symbol keeps no alias. A step without a field
   **Tests** or **Pages** still updates the tests that import a moved name and the pages that
   name it. `tests/test_docs_drift.py` finds those pages. A tutorial cell is edited and not run
   (rule 7). A paragraph that you write or edit in a page, in a tutorial or in the changelog is
   one line (rule 9).
4. Run `python -m pytest -m "not slow"`. From S-02 and S-03 on, this run contains the
   characterisation check (`tests/test_characterisation.py` compares the numbers of small calls
   with a stored snapshot) and the layer test (`tests/test_layers.py` fails when a module
   imports from a higher layer). Before S-02 exists, `numbers_guard.py` does the job of the
   snapshot. Write its file before a change that must leave every number as it is, write a
   second file after the change, and compare the two files.
5. Tick the step in "Index of steps" of `README.md`. If the step went another way than its
   text, add a paragraph **As executed** to the step. It says what was done and why.
6. Commit the step as one commit. The title is the step and what changed, as in "L-01: One
   module for units". The body says in full sentences what was wrong, what the code does now
   and which numbers change. `git log origin/dev` shows the commits of Part 1 in this form.

Run the full suite with `python -m pytest` at the end of each phase. Run one heavy job at a
time, because the suite uses all cores.

## When a step does not go as written

Most steps leave small choices open. Decide them by the five principles of `README.md` ("The
principles that every step follows"). Say in the commit message what you chose. Four cases need
more.

1. **A number changes in a step that has no field Numbers.** Treat the change as a fault of
   your edit until you have shown otherwise. A random draw that moved is the usual cause. If the
   step cannot be done without the change, treat it as case 3.
2. **The step needs a name that `names.md` does not contain**, for a setting, a value, a key of
   a result or a warning. Give the name by the rules of `names.md`, add it to
   `names_readings.jsonl`, run `names_grammar.py`, and list the name in the report of the
   phase. The owner decided every name, so the owner sees each new one.
3. **The code contradicts the step in a way that changes what a user sees, or the step needs a
   decision that is open and has no path in the table above.** Leave the step. Write what you
   found in the log of this file. Go on with the next step that does not depend on it. Ask in
   the report of the phase.
4. **No other step of the phase can be done without the answer.** Ask at once, in a message of
   its own.

A test is removed only together with the thing that it tests. Every question to the owner has
the form of `CLAUDE.md`: what the part does today, the options as full calls, your
recommendation, and one numbered list of questions at the end of the message.

## Reports, pushes and the end of a session

At the end of a phase, write a short report for the owner. It says in plain words what the phase
changed, what a user would notice (names, numbers, messages), what went another way than the
plan, how the tests stand, and what the next phase is. It ends with the questions.

The owner decided on 7 Dec 2026 that a session pushes after each phase (`README.md`, "The
twenty-first answer"). Commit locally inside a phase. At the end of the phase, run the whole
suite and push the branch of the implementation once.

```bash
git push -u origin streamlined
```

Push to no other branch. `dev` keeps the state of the planning until the owner says how the branch
of the implementation returns to it. `main` is the branch that a user sees. The owner updates it
from `dev`. No session pushes to it without the owner's go.

`.github/workflows/tests.yml` runs the suite on a push to `main` or to `dev` and on a pull request
to one of the two. The first commit of the branch adds `streamlined` to the branches of a push (item
1 of "Set-up"), so each push of the branch runs the suite there as well. The workflow tests Python
3.11 and 3.12 with the newest packages that `pyproject.toml` allows. A third job tests Python 3.11
with the oldest ones. A test can therefore pass on your machine and fail there. Read the result of
the three jobs after each push and give it in the report of the phase. Say in every report which
commits are not pushed.

At the end of a session, add an entry to the log at the end of this file and commit it.

## Agents

The rules of `CLAUDE.md` apply. No step of the plan needs an agent. The checks of a step are
tests and searches that you run yourself. A reader without context can be worth its cost for the
pages of phase P, because it follows a page and lists where it gets lost.

## The tools of this folder

| File | What it does | When you use it |
|---|---|---|
| `constraints.txt` | The package versions of the planning sessions | At every install |
| `numbers_guard.py` | `python plan/part2/numbers_guard.py write FILE` writes every number of 49 small calls to a file, in about 70 seconds on the machine of the planning. `python plan/part2/numbers_guard.py compare FILE_1 FILE_2` prints the calls whose numbers differ | Before S-02 exists. Its calls are a first list of cases for S-02 |
| `names_readings.jsonl` | The record of the settings. Each line has the name of today (`today`), the name after the renaming (`final`), the group, and what is still open for the setting (`open`) | Phase N reads its names from the record |
| `names_other_readings.jsonl` | The readings of the functions, the values and the keys of a result | With `names.md`, in phase N |
| `names_grammar.py` | It tests the rules of a name on every line of the record | After every change of the record |
| `call_forms.py` | The signatures at the end, 47 example calls, the one rule for a name that a place does not have, and a translation of every call of today | Before and after each step of phase A |
| `established/` | Scripts that measured what a decision rests on. The docstring of each script contains its output | When a step cites one. Run it as `python plan/part2/established/NAME.py` |

## The message that starts a session

The owner can start an implementing session in the local clone of the repository with this
message.

> Read `CLAUDE.md` and `plan/part2/HANDOVER.md`. Then implement the next phase of Part 2 that
> the handover lists, step by step, on the branch of the implementation. Push the branch and
> report when the phase is done.

## Log of the implementing sessions

Add one entry at the end of each session: the date, the phase, the last step that is committed,
whether the commits are pushed, what is half done, and the questions that wait for the owner.

### 7 Dec 2026: phase S

Phase S is done. Its five steps are committed, from S-01 (`af2eb3c`) to S-05 (`1c94398`), after the set-up commit `4b3446f`. This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

The session ran on the owner's Apple M3 Pro with 12 cores. The environment is `.venv` in the root of the repository. Its Python 3.13.18 comes from the conda environment `py313`. Its packages have the versions of `constraints.txt`. The snapshot of S-02 holds the numbers of this machine and this environment. A later session activates the environment with `source .venv/bin/activate` and works on the same machine.

At the end of the phase the whole suite gives 2899 passed and 2 skipped tests. The fast part gives 2877 passed and 2 skipped tests.

Three notes are for later steps. The paragraphs **As executed** of S-02 to S-05 give the details.

1. A step that changes the public surface on purpose writes `tests/public_surface.txt` again with `python -m tests.test_public_surface`. L-05 and X-09 do so outside phase A.
2. L-07 adds one entry to `UPWARD` in `tests/test_layers.py`, for the import of the figures in `modes.py`, as item 5 of L-07 says.
3. Four upward imports have no step that removes them: those in `Results.plot`, `Results.animate`, `Results.best` and `permutation._trial`. They are tagged E-14. The **Done when** of E-14 empties both lists of S-03. Moving them to the top of their modules does not end them, so E-14 needs a decision for them.

No question blocks the next phase. The next phase is X, the code that nothing reaches (X-08, X-09 and X-11).

### 8 Dec 2026: phase X

Phase X is done. Its three steps are committed, from X-08 (`dae2b69`) to X-11 (`921f158`). This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end of the phase the whole suite gives 2892 passed and 2 skipped tests. The fast part gives 2870 passed and 2 skipped tests. No number changed, and the characterisation check passes.

Two notes are for later steps. `set_verbosity` keeps reading levels in capitals and the integers 0 to 4 beside the lower-case levels (X-09, **As executed**). `results._heatmap` is a drawing function that L-07 moves to `visualize/figures.py` with the others (X-11, **As executed**).

No question blocks the next phase. Item 1 of P-07 runs before phase L, as the table of phases says. Phase L follows.

### 8 Dec 2026: phase L

Phase L is done. Item 1 of P-07 (`ce2af22`) ran before it, as the table of phases says. The thirteen steps are committed, from L-01 (`5af0441`) to L-13 (`f1dd344`). This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end of the phase the whole suite gives 2893 passed and 2 skipped tests. The fast part gives 2871 passed and 2 skipped tests. No number changed, and the characterisation check passes.

`utils.py` and `logger.py` are gone. The list of imports inside functions of `tests/test_layers.py` holds 36 entries, all tagged E or W. The list of upward imports holds 14, tagged E-11, E-12 or E-14.

One point waits for a decision by E-14 at the latest. The data check of `data/check.py` (layer 1) reads the grid of `analysis/grid.py` (layer 3), the split rule of the trainer and the table `NONPARAMETRIC` of the estimators (layer 2). The layer table puts `data/` below all three. L-08, **As executed**, has the details. The same holds for the four upward imports of `Results` and `permutation._trial` that S-03, **As executed**, records.

No question blocks the next phase. Phase R follows.

### 8 Dec 2026: phase R

Phase R is done. The six steps are committed, from R-01 (`aba2ac1`) to R-06 (`95a1ab1`). This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end of the phase the whole suite gives 2958 passed and 2 skipped tests. The fast part gives 2936 passed and 2 skipped tests. No number changed, and the characterisation check passes.

Each kind of name has one table: `ENCODERS` and `DECODERS`, `CRITICS`, the optimisers and schedulers of `training/optim.py`, `ACTIVATIONS`, `ESTIMATORS` and `PROCESSORS`. `PROCESSORS` sits in the new module `data/processors.py`. `ALLOWED_VALUES` is built from the tables and from four constants beside their code. `tests/test_registries.py` checks that the two agree. R-03 added the TUBA and NWJ bounds, `estimator='tuba'` and `estimator='nwj'`, as the plan of the step asks.

Two choices of the phase depart from the text of their step. Their **As executed** paragraphs give the reasons. R-04 keeps the defaults of the processors in `PROCESSOR_DEFAULTS`, and the record reads them there. It moves `stream_kind_of` and the helpers that scale a stream to `data/processors.py`. R-01 gives `hidden_dim_list` three values, so that every encoder keeps its behaviour.

The point of phase L on the layers of `data/check.py` still waits for E-14. Its import of the estimators now reads `trains_network`, because R-03 replaced `NONPARAMETRIC` with `ESTIMATORS`.

No question blocks the next phase. Phase E follows.

### 8 Dec 2026: phase E

Phase E is done. The fourteen steps are committed, from E-01 (`e3025e8`) to E-14 (`29ecac0`). This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end of the phase the whole suite gives 3006 passed and 2 skipped tests. The fast part gives 2984 passed and 2 skipped tests. The characterisation check passes. Only E-07 changed numbers of the snapshot, as its field **Numbers** says. It changed the rungs of the cases `transfer_rigorous` and `named_transfer_entropy_rigorous`. E-06 added the column `saturated_gammas`. E-11 added the column `left_out`. E-08 added the cases `lag_rigorous`, `pairwise_rigorous` and `precision_grid`. E-09 added the cases `lag_conditional` and `pairwise_conditional`.

`run.py` became `engine.py`. The list of upward imports of `tests/test_layers.py` is empty. The list of imports inside functions holds only the entries tagged W-09.

The owner answered three points on 8 Dec 2026. First, the owner confirmed eight choices that the session had made on its own. The paragraphs **As executed** of X-09, R-01, R-04, E-09, E-11 and E-12 give them. Second, the owner decided that a network whose training fails does not stop the call. E-07 had made such a failure stop the call in every mode. T-06 implements the decision (**Decided**). Third, the owner chose the two designs of E-14 (choices 1a and 2a, E-14 **As executed**).

Three notes are for later steps.

1. A training error stops the call until T-06 implements the decision of the owner.
2. `block_mi` keeps building its rows through the processors until A-15 (E-09, item 8).
3. The settings of a call keep two keys that start with an underscore: `_row_phases` and `_scaled_streams` (E-13, **As executed**).

No question blocks the next phase. Phase W follows.

### 8 Dec 2026: phase W

Phase W is done. The sixteen steps are committed, from W-01 (`8797ddd`) to W-16 (`c735a99`), and three commits of fixes follow them, W-13 h2 to W-16 h2 (`5933f87`, `84df5ef` and `f980d42`). W-12 ran after W-01, as the order of the steps of the phase says. This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end of the phase the whole suite gives 3096 passed and 2 skipped tests. The fast part gives 3074 passed and 2 skipped tests. The characterisation check passes. Three commits changed the snapshot, as the fields **Numbers** of their steps allow. W-13 changed the cases `estimate_late_y_stream` and `estimate_spikes_x_continuous_y`. W-16 added the columns of the kept share to four KSG cases, and W-16 h2 added them to seven rigorous cases. Neither changed an estimate.

The data layer is in the modules of W-09, from `arrays` to `create`. The list of imports inside functions of `tests/test_layers.py` is empty. A window of a continuous stream holds recorded samples. A row of a quantity over time holds a recorded sample as well. `interpolation_method` asks for values between samples. A call counts its dropped windows once and says so in one message.

Eight sonnet agents reviewed W-13 to W-16 before the push. They only read and ran scripts. They confirmed 15 defects, and the review also showed that KSG failed with an `IndexError` on too few rows. The commits W-13 h2 to W-16 h2 repair all of them. Each fix has a test that fails on the code before it, and every script of the review shows the correct behaviour on the final code. The paragraphs **After the review** of W-13, W-15 and W-16 describe the fixes. The owner decided on 8 Dec 2026 that such a review runs after steps that change behaviour or numbers, or when there is a real need, and not at the end of every phase. A full-scale check of the whole work comes later.

Each step that went another way than its text has a paragraph **As executed**. Most of these are details of the author. The phase report lists the ones that change what a user sees.

Three notes are for later steps.

1. A training error still stops the call until T-06 implements the decision of the owner.
2. Tutorial 04 was edited for W-13 and not run (rule 7). Its section 10 sweeps the window size in place of `min_coverage_fraction`. P-13 runs it.
3. `bridged_share` and `gap_multiple` keep their names until N-02 renames them (`warn_bridged_fraction_above` and `gap_factor`).

No question blocks the next phase. Phase T follows.

### 8 Dec 2026: phase T

Phase T is done. The eight steps are committed, from T-01 (`2f5b941`) to T-08 (`6c88c0f`). T-04 ran in four commits (h1 to h4) and T-07 in three. Two commits of fixes follow T-06, T-06 h2 (`779cb18`) and T-06 h3 (`419a368`). Two commits of the phase belong to phase W. W-14 h2 (`e85fd14`) carries the decision of the owner on the strided rows next to a hole, and W-16 h3 (`038baf8`) repairs the count of the rows that `'linear'` keeps. This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end of the phase the whole suite gives 3125 passed and 2 skipped tests. The fast part gives 3103 passed and 2 skipped tests. The characterisation check passes. No commit of the phase changed the snapshot.

`train()` is the epoch loop with calls to its parts, in 210 lines. It returns a record of the run (`TrainingRun`), and `mode='precision'` uses only public parts of the trainer. `run_training_task` has 22 lines. A network that fails to train is recorded as failed, and the call warns once for each failed network and goes on, as the owner decided on 8 Dec 2026. A network of the critic reads the whole batch at once in training, and `max_n_batches` bounds only evaluation. GRU and LSTM are one recurrent encoder, and the built-in encoders refuse a setting that they do not take.

Two sonnet agents reviewed the steps that changed behaviour (T-06, T-07 h2 and W-14 h2) before the push. They only read and ran scripts. They confirmed four defects of the failed networks, and T-06 h3 repairs them. They also found the count for `'linear'` (W-16 h3) and an overstated bound of `max_n_batches` (T-07 h3). Each fix has a test that fails on the code before it.

Three notes are for later steps.

1. The owner answered two points of phase W on 8 Dec 2026. The period of a clock stays the mean of the intervals of one period (W-13), and a strided row next to a hole stays unmoved (W-14 h2).
2. The sweep of `mode='precision'` scores each tau on a random subset of its own when the training rows exceed `max_eval_samples` (`established/precision_subsets.py`). A transfer entropy with `bidirectional=True` names a failed reverse term in `failed_term`, but `n_failed` counts only the forward value. The phase report asks the owner about both.
3. `max_n_batches` keeps its name until phase N renames it `max_rows_at_once`.

No question blocks the next phase. Phase A follows.

### 8 Dec 2026: phase A

Phase A is done apart from A-11, the step that runs after N-08. The fourteen other steps are committed in the order of the introduction of the phase, from A-01 (`fb669ec`) to A-09 (`5de9121`). A-02, A-03, A-07 and A-12 ran in two commits each. A-15 ran in five commits and a commit of its note. Two commits of phase T come between A-01 and A-04, T-06 h4 (`1a75ad4`) and T-05 h2 (`6e85852`). They carry the answers of the owner to the report of phase T. Seven commits of fixes follow A-09, from the fix of the warning about `drop_empty_windows` (`ec63f11`) to the names of the pages (`a78716c`). This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end of the phase the whole suite gives 3126 passed and 2 skipped tests. The fast part gives 3104 passed and 2 skipped tests. The characterisation check passes. The snapshot has 66 cases, one more than before the phase (`gaussian_estimate`). The cases that changed their form were recorded again after a script compared them with the old records. No estimate of a case changed. The held-out MI of the case of `mi` with `window_size=1` changed in its fifth significant digit (A-15 h2).

A call has the form of the plan. Each quantity is a function of its own. `run`, `mode` and `nmi.Processing` are gone. A signal is a plain array or a record of its kind (`nmi.Continuous`, `nmi.Spikes`, `nmi.Categorical`). The five functions that cut windows take `window_size`, `step_size` and `step_fraction`. Every function takes `rigorous`, `permutation`, `sweep_grid` and `n_repeats`. The functions that allow them take `lag` and `pairwise`. `dimensionality()` and `coding_precision()` are functions of their own. A result names its function, lists its keys and records no mode. `estimator=nmi.Estimator('gaussian')` gives the information of Gaussian variables with the covariance of the rows. Every generator of a pair returns `x, y, exact`.

Two sonnet agents reviewed A-15, A-10 and A-03 before the push, because these steps change how the library reads signals and which numbers come out. They only read and ran scripts. One compared 36 forms of a call with records against the code of the end of phase T. Every form gave the same rows and the same estimate. The review confirmed sixteen problems, seven of them older than phase A. The commits after A-09 repair fourteen of them and two in part. Each fix has a test that fails on the code before it. The paragraphs **After the review** of A-03, A-10, A-12 and A-15 describe the fixes.

Four notes are for later steps.

1. Item 6 of A-15 is done in part. The engine still hands the resolved streams to the tasks under the six keys of the former group. `result.params` records them. The report of phase A asks the owner what a result records in their place.
2. The messages of the data layer name a signal by its stream, as in "stream 'y'", where a function with a direction wrote `target=`. N-06 gives a result of such a function the words of the call. The messages can follow in the same step.
3. The options of `ksg` take any value. A bad one ends in an error of numpy. The Gaussian estimator checks its own options since the review. N-05 makes the options keywords of `Estimator`. The checks of their values can come with it.
4. Tutorials 01 to 05 were edited and not run (rule 7). P-13 runs them.

No question blocks the next phase. Phase N follows.

### 9 Dec 2026: phase N

Phase N is done. Its eight steps are committed in order, from N-01 (`7f4ee63`) to N-08 (`b663eae`). N-02 ran in seven commits and N-06 in three. Two more commits belong to the phase. The commit `b574c7d` makes the k-d trees of KSG run on the threads of the process, as the owner asked in the answers to the report of phase A. The commit `70dfc0e` gives the clip of SMILE the off state that N-05 had taken from it. This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end of the phase the whole suite gives 3160 passed and 2 skipped tests. The fast part gives 3138 passed and 2 skipped tests. The characterisation check passes with its 66 cases. Scripts rewrote the keys and the strings of the snapshot in N-03, N-06 and N-07. Every case then gave its numbers again. No number changed.

The library now has the names of the plan. `nmi.Training` holds the 18 settings of the optimisation. `nmi.Evaluation` holds the 24 settings of the reading of an estimate. Every setting has the name of `names.md`. `tests/test_setting_names.py` carries the rules of the names into the suite. The values of the settings follow the four rules of `names.md`. The two settings of the held-out shortfall have one definition. `nmi.Estimator('ksg', n_neighbors=8)` takes the options of an estimator as keywords. A result has `estimate`, `repeats` and `settings`. Its keys have the names of `names.md`. `result.settings['signals']` records each signal under the argument that took it. The messages of the data layer name a signal with the word of the call. The functions, the classes and the module of the transforms have their names. Every warning names its threshold with the place that takes it.

The owner answered the report of phase A on 9 Dec 2026.

1. The record of the signals of a result takes form A (N-06).
2. The nine details of the report stay as they are.
3. The messages of the data layer use the words of the call (N-06). The options of an estimator get checks of their values (N-05). The k-d trees of KSG run on the threads of the process, after a measurement (`b574c7d`).

No agent reviewed phase N. The owner's rule asks for a review after a step that changes behaviour or numbers, or on a real need. The steps of this phase rename settings, values and keys. The snapshot keeps every number. Four changes of behaviour came with them. Each has a test. A share of N-04 is written the other way round. `None` in a sweep grid means the default whitening. The options of an estimator are checked. A task keeps the grid values of `test_eval_rows` and `train_eval_rows` for the lookup of its configuration.

Four notes are for later steps.

1. A-11 runs next. It removes `pytorch_predefined` and adds `freeze_encoder`, `freeze_encoder_y` and `use_pretrained_weights_y`. It then deletes the entry of `LEAVING` and the three entries of `COMING` in `tests/test_setting_names.py`.
2. The measurement of KSG (`plan/part2/established/ksg_tree_threads.py`) found the search over all pairs as fast as the trees or faster above 20 dimensions on this machine, on 6 and on 12 threads. The owner had measured the trees as faster on 12 threads. The report of phase N asks for the case of that measurement.
3. The stored outputs of tutorial 03 still print `CombinationWarning`. The cells of tutorials 01 to 05 were edited and not run (rule 7). P-13 runs them.
4. The report on the rows that reach the estimator names the sides of the rows `x`, `y` and `w`. For transfer entropy these sides are histories and no signal of the call.

No question blocks the next step. A-11 follows, then phase P.

### 9 Dec 2026: A-11 and the first steps of phase P

Phase A is done. A-11 ran after phase N, as the table of phases says (`08f7711`). An agent reviewed it, and the commit `133c9ba` settles six of its eight points. Six steps of phase P followed, each in a commit of its own: P-10 (`b43cf61`), P-02 (`0e98526`), P-04 (`eb81289`), P-08 (`6c755ff`), P-09 (`ee424d3`) and item 6 of P-13 (`86bc0d0`). This entry and every commit before it are pushed to `streamlined`. Nothing is half done.

At the end the whole suite gives 3185 passed and 2 skipped tests. The fast part gives 3163 passed and 2 skipped tests. No number of the snapshot changed. A frozen network of torchvision gives the numbers of the old value `'pretrained_backbone'` to every digit (`plan/part2/established/frozen_encoder_numbers.py`).

A-11 makes every classification network of torchvision a value of `encoder`, and such a network now trains by default. `use_pretrained_weights` loads its weights. The new switch `freeze_encoder` keeps any encoder fixed under a head that trains. A Y side with an encoder of its own has the switches `use_pretrained_weights_y` and `freeze_encoder_y`. `check_encoders` checks the encoders of every configuration of a grid before any work.

The owner's rule asks for a review after a step that changes behaviour, so an agent reviewed A-11. It trained frozen encoders through every path that builds a critic and found no frozen value that changed. The note "As executed" of A-11 lists its eight points and what became of each.

- An estimator that trains no network skips the checks of the two switches.
- The warning about unread settings counts the head of a frozen encoder as a reader of the settings of an MLP.
- The messages and the pages name the 80 classification networks of torchvision, which the library accepts, in place of every name of `list_models()`.
- GoogLeNet, Inception v3, MaxViT and the five ViTs could not be built. They now run their own forward without their classification head, so all 80 networks build.
- Two texts were wrong, and a class that declares weights without taking the switch now leaves it unread.
- One point stays. A `custom_critic` builds its own networks, so the switches that freeze are unread with it.

The steps of phase P so far:

- P-02 writes the version once, in `neural_mi/__init__.py`.
- P-04 adds `MANIFEST.in` and a job of `tests.yml` that builds both archives, checks them and imports the wheel from a clean environment. The job runs for the first time with this push. The step is ticked once it passes.
- P-08 stores the two sessions of tutorial 04 as `.npz` files and describes their source in `tutorials/data/README.md`.
- P-09 makes the site build without a warning, and `docs.yml` builds with `-W --keep-going`.
- P-10 sets time limits on the jobs and builds the paper only when it changes.
- Item 6 of P-13 makes every paragraph and list item of the pages and the tutorials one line.

The session installed the extra `docs` in the environment of the repository, with IPython 9.19.1.

Four notes are for later steps.

1. The other steps of phase P wait for the owner. P-01 items 2 and 3, P-03, P-05, P-06, P-11 and P-14 need the choices of the release (the table of open points above). P-12 and items 1, 2 and 5 of P-13 rewrite `INTERNALS.md`, `TESTING.md`, `USING.md` and the paragraph of `paper.md` that still describes `nmi.run(x, y, mode=...)`. The rules of writing ask for the plan of a rewrite before its text, so the report of this session gives the plans. P-07 items 2 and 3 come last.
2. Item 4 of P-13 runs the tutorials. Their stored timings add up to about 32 minutes.
3. The held-out value of one case of `frozen_encoder_numbers.py` differed in its fourth digit between runs of the same script, with the old package as with the new one. The estimate and the training value did not change. The cause is not known.
4. The measurement of KSG still waits for the case of the owner's measurement (the note of phase N).

After the push the session ran item 4 of P-13 and fixed one more point of the encoder checks. The three commits below and the commit of this paragraph are not pushed, because phase P is not finished.

- `1ab6f88` records the CI run of the push (run 48367636482). Its four jobs passed, the job that checks the archives among them, so P-04 is ticked. The push started no paper job.
- `4696a3f` checks each configuration of a grid with its own estimator. A grid of estimators that train no network therefore skips the checks of the encoder switches.
- `7858583` holds the new runs of the five tutorials and of the figure notebook (item 4 of P-13). All six ran without an error. No page and no text of a notebook quotes a number that changed. Tutorial 03 lost two sentences about a warning that the new run no longer gives.

The fast suite then gave 3164 passed and 2 skipped tests, and the site built with `-W`. To run the notebooks, the session installed ipykernel in the environment of the repository and registered it as the kernel `nmi-venv` (`.venv/share/jupyter/kernels/nmi-venv`). The name `python3` that the notebooks give resolves to the Python of Anaconda on this machine.

### 9 Dec 2026: the answers to the report of phases N and A, and P-01, P-12 and P-13

The owner answered the report on 9 Dec 2026. The plans of the rewrites of P-12 and of items 1 and 2 of P-13 are approved. The owner updates `paper.md` separately. The changelog of `main` starts fresh with the notes of the first release, and `main` is not touched yet. `release.yml` waits ("not yet"), and P-14 comes later. The older entries of `CHANGELOG.md` keep their line breaks. Three points of the report were not clear to the owner: the classifier of P-03, the two files of P-11 and the variation of a held-out value. The next report explains them again with examples.

The owner sent the case of the measurement of KSG: dataset 0 of the sample sweep, 5000 channels per side and 4000 rows. Part 3 of `plan/part2/established/ksg_tree_threads.py` timed the neighbour search on that case at several widths. On the 6 threads of torch the k-d trees and the search over all pairs take about the same time up to 5000 joint dimensions. At 10000 the trees take 25% less. The gap of 6 s against 30 s that the owner measured comes mostly from 12 threads against 6. The limit of 20 dimensions stays. The report asks whether KSG should use every core when a call runs in one process.

The commits of this round:

- `383a025` records part 3 of the timings of KSG. The script of the sample sweep calls `ksg_mi` with `n_neighbors`, and the annotation of `generate_nonlinear_from_latent` names its three returns.
- `48123b9` is P-01: the notes of 1.0.0 open the changelog, and the notes of 30 Sep 2026 moved unchanged into the development record. The date comes with the tag.
- `689a572` is P-12: `INTERNALS.md` opens with the path of a call, the layers, the tree and the home of each concept. `TESTING.md` describes the three tests that guard every change.
- `a663b89` is items 1, 2, 3 and 5 of P-13: `USING.md` follows the functions. Its table of what each function accepts is built from the signatures and checked by `tests/test_docs_drift.py`.

`INTERNALS.md` has a fifth recipe beside the four of the plan, for a measurement. It replaces the old recipe for an analysis mode, and the report asks whether it stays.

The steps left in phase P wait for the owner: P-03, P-05, P-06, P-11 and P-14, and P-07 items 2 and 3 at the end of the plan. None of the commits after `1e2d30d` is pushed, because phase P is not finished.

### 9 Dec 2026: KSG on every core, P-03, P-11 in part, and the cause of a variation

The owner answered the second report on 9 Dec 2026.

1. KSG takes option b: in a process that is no worker of the library, the k-d trees run on every core (`770d5a4`).
2. The classifier of P-03 stays at `5 - Production/Stable`. Python 3.13 joins the classifiers and the CI matrix (`25e8603`). The step is ticked once CI passes on the three versions.
3. Security reports go through the private vulnerability reporting of GitHub (`SECURITY.md`, `6d8b0c0`). The owner switches it on in the settings of the repository. The code of conduct needs an email address that receives reports. The owner asked whether an address means an email, and has not named one yet.
4. The owner asked for a quick look at the variation of a held-out value. The cause is the automatic choice of the device. A call that names no device times a few training steps on the CPU. When the training would take more than `GPU_WORTH_SECONDS` on the CPU, it times MPS as well and may train there. Under load from other processes the CPU steps took long enough for the call to train on MPS. Four processes that multiply matrices with torch reproduced it: one call trained on MPS and gave the deviating held-out value, and the next call stayed on the CPU. On an idle machine the call never timed MPS. The comparison script of A-11 now names the CPU. The report asks whether `USING.md` should say that a seeded call repeats its numbers on the same device, or whether the choice of the device should not depend on the load.
5. The fifth recipe of `INTERNALS.md`, for a measurement, stays.
6. The branch is pushed after these points.

### 10 Dec 2026: the code of conduct and the log of the device

The owner answered the third report on 10 Dec 2026.

1. Reports of conduct go to eslam.abdelaleem@gatech.edu. `CODE_OF_CONDUCT.md` adopts the Contributor Covenant, version 2.1, through a link to its text and names this address. `CONTRIBUTING.md` points to the code of conduct and to `SECURITY.md`. P-11 waits for the DOI of Zenodo at the release.
2. The automatic choice of the device stays. The owner asked that a call log the device that it used, and that `USING.md` or `INTERNALS.md` say in one sentence what can happen. The main process now logs the device and the reason at the info level in every case, where a call that stayed on the CPU logged at the debug level before. `USING.md` says that the timing depends on the load of the machine, so that the same call can train on the GPU on a busy machine and on the CPU on an idle one, with slightly different estimates.
3. The issue forms of `.github/ISSUE_TEMPLATE/` and `CONTRIBUTING.md` named `nmi.run()`, the modes of the old API, `processor_type`, `result.runs` and `amplification_factor`. The library has none of these. The bug form now asks for the function from a list of the fourteen, for the record of each signal and for `result.repeats`. The feature form points to `custom_quantity`. `CONTRIBUTING.md` names the function and the five recipes of `INTERNALS.md`. No step of the plan covered these files.

The owner agreed to the three suggestions of the fourth report on the same day. `CODE_OF_CONDUCT.md` keeps the link to the Covenant and does not copy its text. The owner switches on private vulnerability reporting in the settings of the repository. The commits after `6c5010c` are pushed. The open steps of phase P wait a little.

### 11 Dec 2026: the fixes of the audit, batch `release`

A second session audited the branch at `f2a49a2` on 10 and 11 Dec 2026 and wrote `6_audit_fixes.md`, with 36 steps in eleven batches. The owner asked on 11 Dec 2026 that this session makes the fixes one batch at a time. It verifies each problem before it changes anything and makes the case where it disagrees. It stops after each batch, so that the audit can check the batch. The audit's files are committed unchanged (`da39d55`).

1. The batch `release` is F-01, in one commit. Its two checks reproduced before the change. Its paragraph **As executed** gives the three points where the step went another way than its text.
2. The commits of the batch are local. The audit reads them in this folder and pushes nothing.

### 11 Dec 2026: the fixes of the audit, batch `bugs`

The audit checked the batch `release` on 11 Dec 2026. The owner then asked for the batch `bugs`. Each of its five steps reproduced before the change, and each is one commit. The paragraph **As executed** of each step says where it went another way than its text.

1. F-02 (`c33abe8`). The matrix of the pairs and `animate_training` read the names of the pair columns from the view of the result. The figure of a rigorous `transfer_entropy` over pairs no longer stops with `KeyError`.
2. F-03 (`ac8c8a8`). The ceiling of each gamma of a rigorous result in bits is converted once.
3. F-04 (`5a4b1a2`). A rung of a quantity of several terms reports the ceiling of its rows and the saturation of its joint term. The fit takes `warn_ceiling_fraction_above` from the settings of each configuration. The snapshot gains two columns of `details[0]['trainings']` in three cases.
4. F-32 (`4c21158`). A label of a categorical signal goes into the slot of a window whose start is nearest to its time on the clock of its stretch, and into the later slot at a tie (`grid.slotted_samples`).
5. F-33 (`2e8dd83`). A spike within a millionth of a bin before an edge counts in the bin and the window that start there.

At the end of the batch the whole suite passes (3214 passed, 2 skipped). The documentation site builds without a warning. `rows_of_every_path.py` gives 240 of 240 cases that follow their rule. At `f2a49a2` it gave 164. The commits are local. The audit reads them in this folder.

### 11 Dec 2026: the fixes of the audit, batch `bugs`, second round

The audit checked the batch `bugs` on 11 Dec 2026. Its probes found two faults that no step named. The audit also amended ruling G-31. The owner decided that the steps F-37 and F-38 run now, before `streams`. The commit `460bf88` holds the files of the audit unchanged. Each step reproduced before the change. Each is one commit. The paragraph **As executed** of each step says where it went another way than its text.

1. F-37 (`b6cd0a9`). A categorical window holds the labels of the samples that a continuous window with the same start holds. `slotted_samples` calls `nearest_samples`, so one function says which sample a start reads for both kinds of signal. The implementing session agreed with the amended ruling. Its first form was a rule of the audit. The amended form reads a label as the owner's decision W-13, item 3, reads a continuous sample.
2. F-38 (`8b52f02`). A chunk keeps the spikes that its readers count in its first window. A stream of samples of a chunk carries the period and the fitted clock of the whole stream (`Stream.clock`). A chunk of a chunk and the moved rows of a chunk read the same clock.

At the end of the round the whole suite passes (3252 passed, 2 skipped). The documentation site builds without a warning. Every line of part 1 of `labels_beside_their_samples.py` shows "next 0". Every line of its part 2 shows 799 of 799 rows. Its part 3 and part 1 of `spikes_on_edges_after_the_fix.py` show 0 chunks in every line. `rows_of_every_path.py` gives 240 of 240 cases with the rule of the amended G-31. The commits are local. The audit reads them in this folder.

### 13 Dec 2026: the fixes of the audit, batch `bugs`, third round

The audit checked the second round of `bugs`. It found that a label that is slower than the window is held by every window near it and that labels whose time stamps lie on no clock are read wrongly. The owner chose the reading of each fault (F-39 and F-40) and decided that both run now, before `streams`. The commit `47841fb` holds the files of the audit unchanged, among them the new part of `CLAUDE.md` "An audit or a review applies the written rules". Each step reproduced before the change. Each is one commit. The session recorded the 638 calls of `established/rules_as_checks.py` before and after each step. The paragraph **As executed** of each step names every changed line of the record and says where the step went another way than its text.

1. F-39 (`75c0545`). A window that is shorter than one period of its labels holds the label that its start reads only when the label lies at most 0.55 windows before the start or less than 0.45 windows after it. A label that is slower than the window therefore belongs to the window whose start is nearest to it (reading a). The message about dropped windows gives a window without a label as a cause of its own. A window within a hundredth of a period of one period counts as one period, as `samples_in` judges a whole number of periods (W-13, "As executed"). Without this tolerance, labels on a 100 Hz clock whose rate falls by 0.2 % kept 7192 of 20019 windows beside a window of 0.01 s. The record changed in 3 of 638 calls, the three calls with one label every 2 s.
2. F-40 (`4ecae6e`). `nmi.Categorical(reading_method='timestamps')` gives a window every label that is stamped inside it. Under `'full_trajectory'` a slot counts the labels of each category (way c). A call with the default `'clock'` warns when its labels are stamped far from their slots and names the setting. The record is the same in all 638 calls.

Two items of **Done when** do not hold in full. In item 5 of F-40, 8 of the 14 calls of `labels_beside_their_samples.py` warn and name `reading_method`. Their stamps drift 0.67 to 3.33 periods off one line. Every row of these calls holds the labels of the samples of X. The count stays as the step writes it until the owner answers. In item 3 of F-39, 52 of 100 labels lie up to 4 ms before the start of the window that holds them. The labels of that part lie on the starts of the windows with a jitter of 2 ms. Reading a gives a label just before a start to the window that starts there.

At the end of the round the whole suite passes (3309 passed, 2 skipped). The documentation site builds without a warning. `rows_of_every_path.py` gives 240 of 240 cases and 24 of 24 cases with labels that are slower than the window. `audit_reproductions.py` and `moved_rows_of_every_path.py` print the same lines as before the round. The commits are local. The audit reads them in this folder.

### 14 Dec 2026: the fixes of the audit, batch `bugs`, fourth round

The audit checked the third round on 13 Dec 2026 and wrote the steps F-51 to F-53. The commit `7a65585` holds its files unchanged. The owner then asked on 13 Dec 2026 that the fourth round runs with the checks of `established/rules_as_checks.py` as they are. On 14 Dec 2026 the owner asked that the session goes on, without a stop for the audit, through every step that needs no input of the owner and depends on nothing that waits. The owner reviews all of them in one pass. A case that a written rule of the library covers is no open point. Each step reproduced before the change and is one commit. The session recorded the 638 calls of `established/rules_as_checks.py` before and after each step. The paragraph **As executed** of each step names every changed line of the record.

1. F-51 (`6f23ef6`). The count of the warning about labels far from their slot leaves out a label that has the time stamp of the sample that every other signal on a clock holds at its place. The 14 calls of `labels_beside_their_samples.py` give no warning. The record does not change.
2. F-52 (`ebb2c16`). A slow label follows the rule of F-39 on a regular clock with a step of a whole number of label periods, because such a plan takes the grid in time. Both bounds lie a millionth of a window earlier, so no label is held by two windows. The record does not change.
3. F-53 (`27adc1f`). Labels read at their time stamps can share a time stamp. A period of 0 stops the call with the reason. The reading on a clock refuses such labels and names the setting.
4. F-41 (`4c07989`, follow-up `3bd2052`). `equalize_rows` keeps every neuron of a spike signal and counts the rows that the pairs of a function over time build. The follow-up measures each stream of samples in its own samples, by A-03. A call with W at twice the rate of X reads 98 and 98 rows, where it read 48 and 48.
5. F-42 (`c2366e0`). A function over time reads its time step from each configuration of a grid over `bin_size` or `sample_rate`. 27 calls of the record change, all of them such grids.
6. F-43 (`9f9c18f`). A grid over `estimator` in `dimensionality()` and `coding_precision()` gets the refusal of an estimator that trains no network.
7. F-44 (`299fa43`). The matrix of the pairs takes the values of the dataframe from `assemble.aggregate`.
8. F-45 (`63a75f4`). A plain estimate of an estimator that trains no network below zero is reported as 0 with its measured value and a warning. `assemble.aggregate` decides the path of measured values for each row. Two calls of the record change, and two cases of the snapshot gain two columns.
9. F-46 (`9741844`). A circular shift without room stops the call with the number of samples, the share and the two bounds.

The commit `7aaf8ef` gives `test_time_mask_introduces_zeros` the seed of its sibling test, because one run of the suite failed on its draw. It also writes `both_directions` where `reference/TESTING.md` named `bidirectional=True`. The checks of `rules_as_checks.py` give 127 failures at the end of the round, where they gave 196 at its start. Each failure belongs to F-47 or F-48. The commits are local.

For the owner, from this round:
- Point 22 of "What waits for the owner" (a continuous window on time stamps that drift) has no step. The audit brings it with examples.
- F-46 names `reference/MESSAGES.md` for its refusal. That page holds no refusal, so the refusal is in `reference/PARAMETERS.md` only, as for F-53.
- The value of the case `gaussian_estimate` in the snapshot differed from today's run by 2.5e-8 before F-45 as well. F-45 recorded the case again.

### 14 Dec 2026: the fixes of the audit, batch `streams`

The batch has two steps. Each step reproduced before the change and is one commit.

1. F-05 (`fab0c63`). Each signal is described once, by its record. The keys of the earlier group of the streams, the two clocks and `gamma` leave the engine and the schema. The record of `rules_as_checks.py` does not change.
2. F-06 (`8823f93`). Every producer takes the plan of the call. The branches for raw arrays and the parameters that no caller varied are gone. The tests build their plans with `tests/plan_factory.py`. The record does not change.

The checks of `rules_as_checks.py` give 127 failures before and after the batch. At its end the fast suite gives 3355 passed and 2 skipped. The commits are local.

For the owner, from this batch:
- In F-05 a grid answers `random_seed` with "No other part of the library has it". The step expected the answer of `n_workers`. The settings of a call hold `_padding_values`.
- In F-06 `data.streams.prepare` keeps `rate`, although item 6 of the step lists it. `estimate.prepare_offsets` passes a value that depends on the quantity.
- In F-06 `_warn_if_shift_windows_dead` lost its unused default `user_set_keys=None` as well. The step names the same default of `dimensionality`.

### 14 Dec 2026: the fixes of the audit, batch `registry`

The batch has two steps. Each step is one commit. Both rest on a clause of a ruling that point 7 of "What waits for the owner" holds, so each leaves that clause out.

1. F-07 (`ef15637`). The package has one table of the analyses, `MODES`, and says "analysis" for an analysis. The entry `precision` is `coding_precision`. The settings of an analysis no longer carry `n_workers` or the settings of the correction. Four messages that no public call reached are gone. `Mode`, `MODES` and `analysis/modes.py` keep their names until the owner answers for the clause of G-01. The record does not change.
2. F-08 (`9a44abf`). The keys of the quantities are the names of their functions. A result records its function and no key `quantity`. The summary of an estimate is named `training`. The clause of G-02 on the messages and on own entries for `conditional_transfer_entropy` waits, and so do `RATE_QUANTITIES` and `DIRECTED`. The record does not change.

At the end of the batch the fast suite gives 3360 passed and 2 skipped. The commits are local.

For the owner, from this batch:
- Point 7: the clause of G-01 renames `Mode`, `MODES` and `analysis/modes.py`. Until the owner answers, these three names keep the word "mode". The clause of G-02 gives `conditional_transfer_entropy` entries of its own and names a quantity by its function in messages. Items 2, 3 and 6 of F-08 and the lists `RATE_QUANTITIES` and `DIRECTED` wait with it.
- F-08, item 8: the summary of an estimate is named `training`, after its figure. Every other entry names its summary after its figure. The step names no word, so the form of the library settled it.

### 14 Dec 2026: the fixes of the audit, batch `dead`

The batch has three steps. Each step is one commit.

1. F-09 (`e61f212`). The code that no public call reached is gone: two functions that only tests called, an entry of a table, five helpers, a table of settings, the exports of two packages, branches that a check before them stops and arguments that nothing read. `custom_smoothing_fn` stays for F-31, as the owner decided. The record does not change.
2. F-10 (`1bbe075`). Each default, bound, list of names, rule and repeated block of code that the audit listed has one home. Item 19 belongs to F-25. No estimate changes. The record does not change. The snapshot of the seven rigorous cases gains the four columns of the curvature, as item 15 asks. Their values are NaN.
3. F-11 (`d72acd4`). The report on the rows of a call is the module `analysis/report.py`. Two messages about settings are in `validation.py`. The warnings of the split are in `training/split.py`. The blocks that stay are named in the docstring of their module. 46 names that another module imports lost their underscore. The record does not change.

The checks of `rules_as_checks.py` give 127 failures before and after the batch. The six scripts of the audit print what they printed before, but for six lines of F-10 that its items name. At the end of the batch the fast suite gives 3358 passed and 2 skipped. The commits are local.

For the owner, from this batch:
- F-10, item 20: the two checks of the sign of a window, a rate and a bin became one. It reads a NumPy number as the plain number and refuses a bool, as the check of the settings does. `nmi.Continuous(x, sample_rate=np.int64(100))` and `window_size=np.int64(2)` now run. `window_size=True` now stops. F-25, item 3 asks for this behaviour, so it arrives before F-25.
- F-10, item 24: `reference/USING.md` says that a worker started by `n_workers` trains on the CPU. The runner asked whether the process has a parent. Every child process has one. A call in a process that the user started now chooses its device as the main process does.
- F-10, item 20: with a permutation, a list of 2-D arrays as X stopped with an error of NumPy. It now gives a null of NaN, as its estimate is NaN. An empty population of binned spikes with `duration` now ends at `duration`, as the other spike dataset does.
- F-10: five points keep two forms. `analysis_defaults` runs for the call and again for each configuration, because one run would change the record of the call or a grid over the critic (item 2). The task still decides the scaling of the groups of a plan by offsets (item 11). The three aggregations of repeats compute different things (item 13). The validation and the engine keep their own form of the rule of Y (item 17). The trainer keeps `np.random.RandomState`, because a NumPy `Generator` draws other numbers (item 27).
- A fault that no step names: the same rows passed as an array and as a list of rows (`x.tolist()`) get different nulls under a permutation. With `shuffle_method='block'` the null of the list is empty. The permutation decides from the form of the data whether X is a spike population, where the plan reads the kind of the stream. A fix changes numbers, so it waits.
- F-11, item 4: `data/plan.py` keeps the checks of the records and the messages about dropped windows, as the step allows. Its docstring names them. A move into two modules is possible without a cycle of imports.
- F-11, item 1: the new module is `analysis/report.py`. Its name is one word for its job, as the names of the other modules of `analysis/` are.

### 14 Dec 2026: the fixes of the audit, batches `words` and `tests`

The batch `words` has six steps in five commits. The batch `tests` has two steps in one commit.

1. F-12 (`c1172ae`). The lines of the pages that described an earlier form of the library, or something that the code does not do, follow the code.
2. F-13 (`0c81311`). The docstrings and the comments name the call, the modules and the routes that exist.
3. F-14 (`6c9bcc1`). The messages use the names of the call. A wrong value of a setting has one form that names its group, as a wrong name has.
4. F-16 and F-47 (`d7dd516`). The public names keep no word of the earlier form. `result.settings` holds every resolved setting under its own name and the values of a grid in the order of the call.
5. F-15 (`e6affcc`). The tutorials and the figure notebook name what the library has. The sample sweep of the figure notebook was computed again with `nmi.mi`. The six notebooks ran again in 2968 s. No stored output is an error.
6. F-17 and F-18 (`68ec32d`). The tests are named after what they test. The tests that compared a call with itself compare two routes or are gone. Three new guards read the pages, the docstrings, the messages, the cells and the imports of the notebooks.

The record of `rules_as_checks.py` does not change in either batch. The checks give 127 failures before the batch `words` and 20 after F-47. All 20 belong to F-48. The six scripts of the audit print the same rows and numbers before and after each step. The lines that changed print a message whose words the step changed. At the end of the batch `tests` the fast suite gives 3378 passed and 2 skipped. The commits are local.

For the owner, from these batches:
- F-14: the messages of a network keep X and Y for its two sides. The warning of KSG about tied values keeps X, Y and Z.
- F-14, item 8: the warning about the unit of a lag was not added to the branch of spike times, because F-24 removes the warning.
- F-14: the warnings of the split name the unit of a row with one phrase, "in the units of window_size or, for a quantity over time, in steps of its grid".
- F-14, item 11: the line of the data check keeps the count of the rows and drops the clause on the noise and the ceiling. The warnings about the curve give that reading.
- F-16, item 4: `build_offset_arrays` keeps its arguments `missing` and `phases`. `create_dataset` keeps its arguments for F-27.
- F-16, item 6: the names `plot_rigorous_fit` and `plot_sweep_*` follow the form of the other names. The same holds for the content of `processors.__all__` and the tables in `models.__all__`.
- F-47: a call with windows records `row_step` and `row_span` at the first level of its record.
- F-17: the snapshot keeps its keys `named_instantaneous_mi` and `named_block_mi`.
- F-18: two of the new guards pass on commit `f2a49a2`, the guard of the docstrings of the public names and the guard that reads the files of `git ls-files`.
- Point 7: the clauses of G-19 on the attributes of `create_dataset`, of G-20 on the file of the encoders and of G-21 on `T` and `use_torch` wait.
- A fault that no step names: `result.animate()` of `nmi.mi` with `Output(track_embeddings=True)` on 200 rows of 4 channels and 2 epochs did not return in 67 minutes.

### 14 Dec 2026: the fixes of the audit, batch `older`

The batch has five steps. F-19 waits for F-24, because F-24 replaces it. The other four steps are five commits.

1. F-21 (`7cdfcc5` and `2e4b57b`). The warning of the blocked split counts the row between the nearest training row and a held-out row. It gives the span of a row, the smallest gap that keeps the two rows apart and the fraction of a block that asks for that gap.
2. F-22 (`84d5a92`). Each default that a call fills is a line of the log at the debug level. The progress bar follows `show_progress` alone.
3. F-23 (`fe91f9a`). Twelve smaller points of the older behaviour. One check refuses NaN and infinity in every signal before any work. `coding_precision` runs its configurations through the runner. A chunk keeps the width of the rows of its whole plan.
4. F-20 (`5c50c00`). One function checks every value of a call against the entry of its setting before any work (`places.check_value`). The refusal names the setting in its group. A NumPy number counts as the number of Python. A review of four readers found that the first form refused NumPy numbers that ran before, three bounds without a written source and late checks that the one check had made unreachable. Each point is fixed.

The record of `rules_as_checks.py` does not change in the batch. Its 638 calls give the same results. Its checks give 20 failures before and after the batch, all of F-48. The six scripts of the audit print the same rows and numbers, apart from the lines whose messages the steps changed, the estimates of a grid with `equalize_rows` on spike times and labels (F-23, item 12) and the lines of F-20. Those lines now show refusals. `established/wrong_values.py` gives no error of Python and no stop after the training has started. At the end of the batch the fast suite gives 3472 passed and 2 skipped. The commits are local.

For the owner, from this batch:
- F-20: each new bound follows the written meaning of its setting or what the code can do. The report of the session lists them. `warn_ceiling_fraction_above` and `saturated_above_ceiling_fraction` keep no upper bound, because a smile estimate can exceed the InfoNCE ceiling. Item 9 of F-20 names `warn_ceiling_fraction_above=1.5` among the wrong values.
- F-20: the settings of the groups take NumPy numbers now. They refused `np.int64` and `np.float32` before. G-10 says that a count takes a NumPy integer, and the window, the rate, the data-check settings and the lag took NumPy numbers before.
- F-20: an augmentation that the library does not have is refused. The call warned and left it out before.
- F-20: a pair of a channel with itself among the channels of one signal without a lag is refused, because `reference/USING.md` says that their matrix has a zero diagonal.
- F-20: `sweep_grid={'split_method': [None]}` ran before and is refused now. The values inside `optimizer_params` and the augmentations reach torch unchecked, as before, because item 20 names the keys only.
- F-21: the fraction that the warning asks for is rounded up at the fourth decimal, so that it gives the whole number of rows at least.
- F-23, item 2: the configurations of `coding_precision` run through the runner, as `reference/INTERNALS.md` says of every list of tasks. The field **Done when** of F-23 asked for a warning there.
- F-23, item 12: the rows that `equalize_rows` keeps have the width of the whole plan for spike times and labels, so the estimates of such grids changed.
- F-23, item 9: a transformer saved before the step no longer loads.
- A fault that no step names: a call of the transformer encoder without a device ran more than 18 minutes of CPU, probably in the timing of the GPU of the Mac. With `device='cpu'` it runs in 1.4 s.

### 14 Dec 2026: the fixes of the audit, batch `time`

The batch has three steps in three commits. F-24 also does F-19, which it replaces.

1. F-24 (`8a4e28c`). The lag follows the time settings of its call. The row plan reads the windows of every signal but X the lag later, each on its own clock and in the unit of its window. A signal read by its samples reads the sample that a start at that time reads. Rows given count the lag in rows, and a function over time counts it in steps of its grid. The cut of the arrays and `analysis/lag.py` are gone. One warning says when a window, a step or a lag is no whole number of samples (G-30). The result records the lag that each signal read (`row_lags`).
2. F-25 (`b3b562e` and a later commit). One check reads every count, and a count takes a float with a whole value. The data check says how the split holds out its rows. The rounding of the gap of the split and of the bounds of a circular shift stays, because its clause of G-26 waits for the owner. The first commit had changed it, and the later one takes it out. The result records the window and the step as the plan cut them. The period of a signal is measured in one place. One word names a sample, a step and a row.
3. F-35 (`db346e6` and the commit after it). The offset of the windows is a whole number of the periods of every signal that a call reads by its samples, so every moved row keeps its pairing. Where no such offset but 0 lies inside one step, the plan keeps the offsets of its route, because the clause of G-32 on the case without a move waits for the owner. The first commit had implemented that clause, and the second takes it out.

The record of `rules_as_checks.py` changes in 6 of its 638 calls, all in F-24. They are transfer entropy at a negative lag and its reverse direction at a positive lag, which read one row more. Its checks give 20 failures before and after the batch, all of F-48. The snapshot changes in 6 cases, each named in the step that changes it. At the end of the batch the fast suite gives 3554 passed and 2 skipped. The commits are local.

For the owner, from this batch:
- F-24: a function over time at a negative lag reads one row more than before, because its rows are the steps whose offsets all lie in the series. The field **Numbers** of F-24 says that a whole lag keeps its number. The audit measured that for `mi` with a window only.
- F-24: the two columns of line B8 of the lag script show 0.91 and 0.98. Both read the same labels. KSG breaks their ties with noise that the seed draws, and the two calls read 2996 and 2997 rows.
- F-25, item 8: a sample rate beside time stamps that disagree runs without a message. The two refusals name the rate now. No ruling covers a warning for a call that runs.
- F-25 and point 7 of "What waits for the owner": the clause of G-26 on the rounding of the gap and of the bounds of a circular shift waits. Rounded up, the gap of a block of 5 rows would be 3 rows where it is 2, and eight cases of the rigorous correction in the snapshot would change.
- F-25: the data check gives the gap of the split, part of item 1 of F-26.
- F-35: the clause of G-32 on the case without a move waits for the owner. Six of the 37 cases of `moved_rows_of_every_path.py` keep the old offsets of their route and move one signal against the other, as 100 Hz beside 20 Hz with a window of 0.05 s.
- F-35: rows one sample apart that are cut by sample number never moved. Their plan is built once now, and a default call says in the log that its rows do not move.

### 28 Dec 2026: the audit before the release, its fixes and the small test suite

`7_audit_before_release.md` is the record of this work. It has the findings of the audit of 25 Dec 2026, the steps F-66 to F-126, the cleaning step, the final test of 28 Dec 2026 with the steps F-127 to F-139, the final check of the same day with the steps F-140 to F-170, the eight decisions of 29 Dec 2026 with the steps F-171 to F-178, and the final cleaning of the same day. The part "The questions for the owner" of the final check has the eight points that the owner decided.

The cleaning step replaced the test suite of the development with a small suite for the core of the library. It has 21 files and runs in less than a minute with `python -m pytest`. A second look on the same day made it shorter again. The part "The second look at the test suite of 28 Dec 2026" of `7_audit_before_release.md` describes this step. This file and the steps of the plan name test files, stored numbers and the mark `slow` of the suite before it. That suite is in the repository at `dfca7a0`.

F-64 of `6_audit_fixes.md`, on time stamps that drift, was the last open step of the library. The owner answered its two points on 28 Dec 2026, and the step is done.

The final cleaning of 29 Dec 2026 changed the tutorials, the pages and the files of the release. It changed no code of the library. The table "The steps that are left" at the end of `7_audit_before_release.md` lists what comes between the cleaning and the published library. Each of these steps needs a word of the owner.
