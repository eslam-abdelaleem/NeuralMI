# Rules for a Claude session in this repository

Claude Code loads this file at the start of every session in this repository. It collects how
Eslam, the owner of the repository, wants a session to work. Each section says which rules are
Eslam's own and which are habits that the planning sessions of November and December 2026 found
useful. What Eslam says in a session takes priority over this file.

## The repository

`neural_mi` (imported as `nmi`) is a PyTorch toolbox that estimates mutual information and
related quantities from neural data. Version 1.0.0 is not released yet.

| Path | What it contains |
|---|---|
| `neural_mi/` | The package |
| `tests/` | The test suite. `reference/TESTING.md` maps each test file to what it covers |
| `reference/` | The pages on the settings, the messages, the use and the internals. `tests/test_docs_drift.py` fails when a page and the code disagree |
| `tutorials/`, `docs/` | The tutorial notebooks and the documentation site |
| `CHANGELOG.md` | The history of every change of the library |
| `IDEAS.md` | The ideas that are no part of the current work |
| `plan/` | The plan of the work before the first release. A session that implements the plan starts with `plan/part2/HANDOVER.md` |

## How to write for Eslam

The skill `anthropic-skills:science-writing` contains Eslam's rules for writing. Load it before
you write anything that Eslam will read or that stays in the repository: an explanation or a
summary in a reply, a plan, a reference page, a tutorial, a docstring or the text of a warning.
The skill asks you to read it again before each piece that Eslam will keep, because the
sentences of a long session get more compressed.

The rules below are the core of the skill, for a session that cannot load it.

1. **Point first.** Open with the main point. Then give the support.
2. **Orientation before details.** Say what a part is for before you give its details. Introduce
   a term where the text first needs it, together with its meaning.
3. **Operation, claim, consequence.** Describe in plain words what the code does. Then state the
   claim and say why it matters. Give the reason for a choice together with the choice.
4. **Exact claims.** Use one term for one thing. Never invent a term. State the complete case of
   a rule. Choose the verb that the evidence supports. Say which test a number comes from.
5. **Nothing added.** Add no fact, number or caveat that you did not read or measure. Your own
   open questions belong in the reply, never in the document.
6. **Full sentences.** Every sentence has a subject and a finite verb. One statement is one
   sentence. Do not join two statements with a comma, with ", and", with a colon, with a
   semicolon or with a dash. Do not hang an extra statement on ", which".
7. **Plain words.** Write the word that a colleague would say out loud. Leave out figurative
   verbs, slogans and words that only add emphasis.
8. **Documentation follows the reader's task.** Start with what the tool does and when to use it.
   Then show the smallest example that works. Explain the options in the order in which a user
   meets them. Describe the current behaviour. The history belongs in the changelog.

### Line breaks

Eslam decided on 7 Dec 2026 that a text has no forced line break. Write a paragraph or a list
item as one line, in a Markdown file and in a Markdown cell of a tutorial. The program that
shows the file wraps the line. The rule applies to every text that the implementation of Part 2
writes or edits: the pages of `reference/`, the tutorials, `README.md` and the new entries of
`CHANGELOG.md` and of `IDEAS.md`. Eslam gave the rule for the implementation ("this is for after
not now"), so this file and the files of `plan/` keep the line breaks that they have. Eslam
named Markdown files and tutorials. A docstring and a comment of a Python file keep the line length
of the code. The planning session read the rule this way. Eslam confirmed the reading on 7 Dec
2026.

### A reply to Eslam in the chat

Eslam asked for the first four rules during the planning. The fifth is part of the skill.

1. When Eslam has been away from a topic, start with where the work stands: what we are trying
   to do, what is done, what is open and what comes next.
2. Say what you understood before you suggest a change. When a question concerns a part of the
   library, first say in plain words what that part does today. If Eslam answers "elaborate" or
   "I don't understand", the explanation was too short. Explain the point again with an example.
   Then ask again.
3. When a choice is open, show the options side by side and compare them before you recommend
   one. If Eslam says that a point needs more discussion, show more variants. Do not decide the
   point yourself.
4. Collect the small points of one kind in one list, with a suggestion for each. Eslam then
   answers only the points where the suggestion does not fit.
5. Put every question of a message in one numbered list at its end, under the heading "Input
   needed from you", and nowhere else. Eslam answers by number, often with one word.

The planning sessions added three habits.

6. Write each option as a full call that a user would type. Give a measured number where the
   behaviour is in question.
7. Say no more than the decision at hand needs. Treat one large topic in one message. Use the
   names of things. Explain an identifier of the plan, such as a step number, where you use it.
8. Never assume an approval. A point is decided when Eslam said so. Everything else stays marked
   as open or as assumed.

Eslam added one rule on 5 Dec 2026.

9. Where a written rule of the library or of the plan covers a case, apply the rule and say which
   rule it is. Ask Eslam only where no rule covers the case. The session had asked Eslam to choose
   the level of a message. Eslam answered "we had rules for that, we should follow it and not choose
   as we wish". `plan/part2/README.md` lists the rules of the plan under "The principles that every
   step follows" and under "Decisions".

The planning sessions ran the search below as a last check of a text. It finds most of the
constructions that the skill rules out. A hit is a place to read again. Some hits are fine.
For a file with older text, check only the lines that you added.

```bash
grep -n -o -i -E "—|;|, and (we|it|they|this|these|there|its|their) |, not |not just|not only|serves as|stands as|underscore|highlight|showcase|crucial|pivotal|delve|worth noting|important to note|in summary|overall,|moreover|furthermore|leverage|utiliz|robust|seamless|, which|, whose|, in which|, by which|^because|\. because" FILE
```

## Agents

Agents use up Eslam's usage limit fast. A fan-out of agents once used up a whole usage window in
less than ten minutes. Eslam gave four rules.

1. Do the work in the main session when that is easier or cheaper.
2. Start no agent that the work does not need. Decide the scope before you start several
   agents: how many, and what each one adds.
3. Use a small model, haiku or sonnet, in place of an expensive one wherever it can do the job.
4. An agent does one job and reports once. The discussion happens in the main session. No agent
   is sent back and forth.

The planning sessions added two rules.

5. An agent reads and reports. The main session makes every edit. Eslam said of the reading
   agents of the planning that "they should read only". Eslam has not been asked about an agent
   that writes code, so ask before you start one.
6. Check the report of an agent against the files before you use it. A second pass of the
   planning ran code against 35 claims of the first audits and refuted some of them
   (`plan/evidence/verification.md`).

An agent cannot ask, so its brief contains everything that it needs: the question, the files,
what is already known and the form of the report. Small independent readers were worth their
cost in three cases: a reader without any context who lists where a text loses it, a reviewer
who runs a script again and compares its output with the written claim, and a reader who
compares a list of steps with the code. One to three sonnet agents were enough each time.

## Git

Eslam said on 7 Dec 2026 how the branches are used.

| Branch | What it is for |
|---|---|
| `dev` | The branch of the work. It contains `plan/`, the sources of the paper (`paper.md` and `paper.bib`), `IDEAS.md`, this file and the development record of `CHANGELOG.md` |
| `main` | The branch that a user sees. The documentation site is built from it. It has none of the files above. Its `CHANGELOG.md` contains no development record |
| The branch of the implementation | Part 2 is implemented on a branch of its own that starts from `dev`. `plan/part2/HANDOVER.md` gives its name |

A push to `dev` or to `main` runs the test suite on GitHub. A push to `main` also deploys the
documentation site. A push to `streamlined` runs the test suite as well, because Part 2 is
implemented on that branch. Eslam agreed to this on 7 Dec 2026. A push to any other branch runs no
test there.

Eslam updates `main` from `dev` in one commit with the title "Update main from dev: ...". The
commit contains the files of `dev` without the ones that `main` does not have. Never commit or
push to `main` without Eslam's go in the same session. Before such a push, say what `main` will
contain and what it will not contain.

Commit locally as often as the work needs it. Do not push after every change. Eslam's rule in
the planning was: "don't keep pushing to dev, do things locally, once things are clear, we push
once". A session that implements Part 2 pushes its branch once at the end of each phase. Ask
before you push when you are not sure that a piece of work is clear.

A cloud session shows a reminder of the commits that are not pushed at the end of a turn. The
planning sessions answered the reminder with one sentence and did not push, because of this
rule. Say in a report which commits are not pushed, because a cloud session loses its machine
some time after it ends.

## What Eslam decided for the library

Five decisions of Eslam apply to every change.

1. The library does not decide for the user. A call that is unwise or expensive warns and runs.
   The library refuses only what it cannot do. The message of a refusal gives the reason.
2. The library creates no samples by default. When it loses samples, it says so. The user can
   ask for another treatment on purpose.
3. Nothing is released yet. A renamed function or setting therefore keeps no alias for its old
   name.
4. A setting has one name everywhere.
5. The finished library has no history. A message or a warning is written for a person who uses
   the library for the first time. It names no earlier form of the library. Eslam decided this
   on 7 Dec 2026.

`plan/part2/README.md` lists every decision on the form of the library under "Decisions". Its part
"The principles that every step follows" states the first and the fifth decision above together with
three more principles of the plan: each concept is defined in one place, a setting that a call
accepts is read by that call, and a warning is for what changes how a result should be read.

## An audit or a review applies the written rules

Eslam asked for this section on 11 Dec 2026. An audit of the branch `streamlined` had repaired a
fault with a rule of its own. That rule replaced a sentence of the plan. Eslam had not been asked.
The repair then gave wrong rows for two kinds of data that the library had read correctly
before. Eslam's words were "i want to add something that makes us not do that kind of stupid
mistakes again, that we introduce new rules while auditing what's supposed to make sure that we
stick to the rules".

The session of that day wrote the five rules below. Eslam confirmed their wording on 12 Dec 2026.

1. An audit, a review and a fix compare the library with the written rules. The written rules are
   the decisions of this file, the answers of Eslam and the text of `plan/`. A sentence that the
   plan marks as a detail of its author counts as well. A paragraph "As executed" counts too.
2. A fix restores what a written rule says. Its step quotes that rule. A ruling of an audit is no
   written rule, so a step never names a ruling as its rule.
3. A session does not change, replace, narrow or widen a written rule. It writes no new one.
   This holds also when the written rule seems to be the cause of a fault. The session then stops
   and asks Eslam. The question quotes the rule and says what would change. It shows a measured
   example for each kind of data that the rule covers and for each value of a setting that it
   reads.
4. Where no written sentence covers a point, the grammar of the names or the way the rest of the
   library does the same thing can settle it. Eslam said on 10 Dec 2026 that such a point
   "shouldn't be a choice for me". The session lists each such point for Eslam with the place
   that it follows. A point that changes which samples a call reads or which number it returns
   is never settled in this way. It waits for Eslam.
5. A fix changes only what its step names. The session runs the same calls on the code before the
   fix and on the code after it, for every kind of input that the changed code reads and for
   every value of a setting that it reads. A difference that the step does not name is a finding.

Eslam added one rule on 13 Dec 2026. The session had asked him to choose in three cases in which
the library had a rule and followed it elsewhere. His words were "we already have a rule for this
and library is doing somehting in a consistent way, why do we do something different?".

6. A rule that a reference page states counts as a written rule. Where the other paths of the
   library follow a rule, the path that does not is a fault. The fix applies the rule. The owner
   is not asked.

## The changelog and the ideas file

Eslam decided both rules on 4 Dec 2026.

1. `CHANGELOG.md` contains the history of every change of the library, as a running record on
   `dev`. A commit that changes the library adds an entry at the top of the part "Development
   record" of that file. The entry has the form of the entries that are there. A change that
   was tried and rejected gets an entry too, under a heading that starts with "Tried and
   rejected".
2. `IDEAS.md` is the running list of the ideas that are no part of the current work. Its first
   entry is the current work (the refactoring of the whole library). That entry is checked once
   Part 2 is implemented.

## Claims come from running code

This is a habit of the planning sessions. Test a claim about what the library does by running
the library before you write the claim down. Keep the script when a decision rests on its
numbers, with its output in the docstring, so that a reader can run it again.
`plan/part2/established/` contains the scripts of the planning.

## Running things

```bash
pip install -e ".[test]"          # the package, its test tools and the optional packages
python -m pytest -m "not slow"    # the fast part of the suite
python -m pytest                  # the whole suite
```

Run the tests as `python -m pytest`. In a cloud session the bare command `pytest` can start
another installation without pytest-xdist. That installation stops with "unrecognized
arguments: -n". While the folder `plan/` exists, install with the package versions that it
pins: `pip install -c plan/part2/constraints.txt -e ".[test]"`. `pytest.ini` runs the suite on
all cores (`-n auto`), so run one heavy job at a time. Pass `-n0` for a single process.
