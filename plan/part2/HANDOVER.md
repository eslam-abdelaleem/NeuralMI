# Handover to the session that implements Part 2

You are a session that implements Part 2 of the plan. This file says where the work stands, how
to set up the machine, what to read, how one step is done, and what to do when a step does not
go as written. The owner is Eslam. `CLAUDE.md` in the root of the repository collects how the
owner wants a session to work: how to write, how to use agents and when to push. This file adds
what is specific to the implementation.

The planning sessions wrote this file on 4 Dec 2026. The section "The state of the plan" is
rewritten when the planning ends. Each implementing session adds one entry to the log at the end.

## The task

Part 1 made the library correct and coherent as it is. It is executed and pushed. The whole test
suite passed on the machine of the planning on 7 Dec 2026, with 2821 passed tests and 12 skipped
tests.

Part 2 consolidates the package before its first release. The library was built in steps, and
several steps left a second copy of code that already existed. Part 2 removes the copies, so
that each concept is defined in one place. It also gives the public API the form that the owner
decided. Nothing is released, so no step keeps an old name alive.

The work is 96 open steps in ten phases. An eleventh phase, B, was executed by Part 1. The index at
the end of `README.md` lists every step. A tick marks the 21 steps that Part 1 closed.

## The state of the plan on 7 Dec 2026

**Decided.** The owner decided the form of a call, every name, the groups of settings and how a
continuous stream is read. `README.md` lists every decision under "Decisions". The names are in
`names.md`.

**Ready and waiting.** The planning is not finished, so four phases wait. Work through the
phases in the order of the table. Start with the first phase that is ready and has open steps.

| Order | Phase | File | Open steps | State |
|---|---|---|---|---|
| 1 | S: the safety net | `1_safety_fixes_deletions.md` | 5 | ready |
| 2 | X: code that nothing reaches | `1_safety_fixes_deletions.md` | 3 | ready |
| 3 | L: moves that put each module in its layer | `2_moves_registries.md` | 13 | ready. Step P-07 runs before it |
| 4 | R: one table for each kind of name | `2_moves_registries.md` | 6 | ready |
| 5 | E: one path from a call to its result | `3_engine.md` | 14 | ready |
| 6 | T: the trainer and the task | `4_data_training.md` | 8 | ready |
| 7 | W: one window grid and the data layer | `4_data_training.md` | 11 | waiting. Its steps are rewritten from `signals.md` first |
| 8 | A: the public API | `5_api_pages_release.md` | 14 | waiting for the owner and for the rewrite of A-02 and A-03 |
| 9 | N: the names | `5_api_pages_release.md` | 8 | waiting, because it runs after phase A |
| 10 | P: the pages, the packaging and the release | `5_api_pages_release.md` | 14 | each step says under **When** what it waits for |

The six ready phases contain 49 of the 96 steps. Phase T is written after phase W in its file. It
does not use the results of phase W, so it runs first while W waits. Item 1 of step P-07 removes a
branch of a test that looked for the former `ROADMAP.md`, so it runs before phase L.

**Decided on 7 Dec 2026 and not yet in the steps.** The description of a signal travels with the
signal, as in `nmi.mi(nmi.Spikes(spike_times, bin_size=0.01), nmi.Continuous(speed, timestamps=t),
window_size=0.5)`. The group `nmi.Processing` goes. A described signal is a record, as a group of
settings is. Plain MI is one function, `mi`, with `window_size`. The four functions with a direction
take their two signals by the required keywords `source=` and `target=`, as in
`nmi.transfer_entropy(source=x, target=y, history_window=5)`. A message is written for a person who
uses the library for the first time and names no earlier form of the library (principle 5 of
`README.md`). `signals.md` says what follows for the signals and where each setting of today is
written. Phase W, the steps A-02 and A-03, `names.md` and `call_forms.py` describe the form before
these decisions. Do not start phase W or A until they are rewritten.

**What is open.** The table lists what the owner has not decided, the steps that it touches,
and what you do until it is decided.

| Open | The steps that it touches | Until it is decided |
|---|---|---|
| The form of the message for spike times that are passed without `nmi.Spikes`. The author suggested a message that says what the call received and how spike times are described (`README.md`, "The nineteenth answer"). The owner has not confirmed the form | The step of phase W on the kinds of a signal | Write the message by principle 5 |
| The table of what can be combined with what | E-08 | Fill the table as the step says. Show it in the report of phase E |
| The names of the two new settings of a spike stream, `warn_window_start_spike_fraction_above` and `start_pad_fraction`. The owner read both names and did not remark on them | W-11 | Use the two names |
| The choices of the release. One of them is whether the changelog of the released branch contains the development record | P-01, P-03, P-05 and P-14 | Ask before these steps |

`README.md` gives the detail of each open point in the part that starts with the bold words "What is
open at the handover". Its part "The thirteenth answer" says what the owner answered to thirteen
small points. Its part "The fourteenth answer" says what the owner decided after that and compares
the ways for the two points that were open then. Its part "The fifteenth answer" says what the owner
answered on 5 Dec 2026 and gives the new suggestion of the author for each of the two points. Its
part "The sixteenth answer" gives the decision of the owner on both. Its part "The seventeenth
answer" gives the question of the owner on the large topic and the answer of the author. Its part
"The eighteenth answer" gives the decision of the owner on the shape and on plain MI, and what the
author established for a named direction. Its part "The nineteenth answer" gives the decision on the
direction and the rule of the owner on messages.

## Set-up

1. Work on the branch `dev`. The plan exists only there. If the instructions of your session
   name another branch, tell the owner before your first commit.
2. Install the package with the versions of the planning sessions.

   ```bash
   pip install -c plan/part2/constraints.txt -e ".[test]"
   ```

   The install takes several minutes, because the torch package of PyPI brings the CUDA
   libraries. The machine of the planning has four cores and no GPU.
3. Check the state before you change anything.

   ```bash
   python -c "import neural_mi, torch, numpy; print(neural_mi.__version__, torch.__version__, numpy.__version__)"
   python plan/part2/names_grammar.py
   python plan/part2/call_forms.py
   python -m pytest -m "not slow" -q
   ```

   The first command prints `1.0.0`, a torch version that starts with `2.15.0`, and `2.5.3`. The
   second ends with "Every suggested name follows the rules that cover it." The third starts with
   "the 37 example calls fit their signatures". The fourth takes about six minutes on four cores.
   The planning ran it in an empty environment that was installed as in step 2. That run ended with
   "2753 passed, 4 skipped" on 4 Dec 2026, before the steps B-22 to B-25 of Part 1 added tests. On
   the machine of the planning the same command ended with "2799 passed, 12 skipped" at the commit
   of B-25.

**Run the tests as `python -m pytest`.** The plan writes `pytest`. On the machine of the
planning the command `pytest` starts another installation that has no pytest-xdist. That
installation stops with "unrecognized arguments: -n". `python -m pytest` uses the packages that
you installed.

**Keep the versions fixed.** The snapshot of step S-02 stores the numbers of small training
runs. Its test skips on a machine with another version of Python, torch or numpy. A session
that installs newer packages would therefore work without the safety net and would see only a
skipped test. Install with `constraints.txt` in every session. If a version must change, change
the file in a commit of its own and regenerate the snapshot in that commit. The planning tested
the file. An empty environment with these versions gave the same numbers as the machine of the
planning in all 49 calls of `numbers_guard.py`.

**What the network allows.** PyPI is reachable. `download.pytorch.org` was blocked in the
environment of the planning, so the CPU build of torch and the pretrained weights of torchvision
could not be downloaded there. A test must not need pretrained weights (A-11).

**What the planning measured.** The numbers are of 4 Dec 2026, on a machine with four cores. In an
empty environment that was installed as in step 2, the fast part of the suite ended with 2753 passed
tests and 4 skipped tests in about six minutes. The 22 slow tests passed there in about three
minutes. The machine of the planning itself has no torchvision, so 8 tests of the torchvision
encoder were skipped there as well. The whole suite ended on that machine with 2767 passed tests and
12 skipped tests in about seven minutes. On 7 Dec 2026, after the last four fixes of Part 1 (B-22 to
B-25), it ended there with 2821 passed tests and 12 skipped tests in about eight minutes. Step S-01
records both runs on your machine and lists the skipped tests with the reason of each.

## What to read

Read in this order. The plan is long. Most of `README.md` records a discussion that is over.

1. `CLAUDE.md` in the root. Load the writing skill that it names before you write a page, a
   docstring, the text of a warning or a report.
2. This file.
3. `README.md` of this folder, in parts. Read the sections "How to use this plan" with its
   eight rules, "The principles that every step follows", "The model behind the library", "What
   the code looks like at the end", "Decisions" and "Index of steps". They are about 430 lines.
4. The introduction of the phase that you work on, and each step right before you do it.
5. For phase A and phase N: `call_forms.py`, `names.md` and the record of the names in
   `names_readings.jsonl`. In `README.md`, read the two parts that start with the bold words
   "How a setting is passed" and "The names of the arguments of a call".
6. For phase W: the section "A window contains recorded samples only" of `README.md`.
7. For phase W and phase A: `signals.md`. It says how a call describes its signals since the
   decision of 7 Dec 2026, and where each setting of `nmi.Processing` is written.

The rest of the section "The public API at the end" describes forms that were set aside. Read it
only when you want the reason for a decision. `plan/part1/` records what Part 1 did, and
`plan/evidence/` contains the audits that the plan was built from.

## How one step is done

The eight rules of `README.md` ("How to use this plan") apply to every step. The order below
puts them into one pass.

1. Read the step, with its paragraphs **After Part 1** and **After the decided form** when it
   has them. The line numbers of the plan refer to commit `b712070`. Find a symbol by its name.
2. Read the code that the step names. Where the step says "establish first", it names a fact
   that you check in the code before you edit. Keep the result for the commit message.
3. Make the change together with its tests, its pages and its entry in the development record
   of `CHANGELOG.md` (rule 8). A moved or renamed symbol keeps no alias. A step without a field
   **Tests** or **Pages** still updates the tests that import a moved name and the pages that
   name it. `tests/test_docs_drift.py` finds those pages. A tutorial cell is edited and not run
   (rule 7).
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
time, because the suite uses all four cores.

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

The owner has not decided yet when the implementation pushes. Until then, commit locally and do
not push, as the rule of the planning says. A cloud session loses its machine some time after it
ends. The commits that it did not push are lost with the machine. Say therefore in every report
which commits are not pushed.

At the end of a session, add an entry to the log at the end of this file and commit it.

## Agents

The rules of `CLAUDE.md` apply. No step of the plan needs an agent. The checks of a step are
tests and searches that you run yourself. A reader without context can be worth its cost for the
pages of phase P, because it follows a page and lists where it gets lost.

## The tools of this folder

| File | What it does | When you use it |
|---|---|---|
| `constraints.txt` | The package versions of the planning sessions | At every install |
| `numbers_guard.py` | `python plan/part2/numbers_guard.py write FILE` writes every number of 49 small calls to a file, in about 70 seconds. `python plan/part2/numbers_guard.py compare FILE_1 FILE_2` prints the calls whose numbers differ | Before S-02 exists. Its calls are a first list of cases for S-02 |
| `names_readings.jsonl` | The record of the settings. Each line has the name of today (`today`), the name after the renaming (`final`), the group, and what is still open for the setting (`open`) | Phase N reads its names from the record |
| `names_other_readings.jsonl` | The readings of the functions, the values and the keys of a result | With `names.md`, in phase N |
| `names_grammar.py` | It tests the rules of a name on every line of the record | After every change of the record |
| `call_forms.py` | The signatures at the end, 37 example calls, and a translation of every call of today | Before and after each step of phase A |
| `established/` | Scripts that measured what a decision rests on. The docstring of each script contains its output | When a step cites one. Run it as `python plan/part2/established/NAME.py` |

## The message that starts a session

The owner can start an implementing session on the branch `dev` with this message.

> Read `CLAUDE.md` and `plan/part2/HANDOVER.md`. Then implement the next phase of Part 2 that
> the handover lists as ready, step by step. Report when the phase is done.

## Log of the implementing sessions

Add one entry at the end of each session: the date, the phase, the last step that is committed,
whether the commits are pushed, what is half done, and the questions that wait for the owner.

No implementing session has run yet.
