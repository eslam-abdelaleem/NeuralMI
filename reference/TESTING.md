# Testing

The tests of `tests/` check the core of the library: the rows that a call reads, the estimates on data with a known answer, the settings, the results and the figures. This page says how to run them, what each file covers and how to add a test.

## Contents

- [Running the tests](#running-the-tests)
- [What each file covers](#what-each-file-covers)
- [Where to look when something breaks](#where-to-look-when-something-breaks)
- [Adding a test](#adding-a-test)

---

## Running the tests

```bash
pip install -e ".[test]"             # or ".[dev]" for every optional part

pytest                               # every test
pytest tests/test_rows.py            # one file
pytest -k "transfer_entropy"         # the tests with these words in their names
pytest -n0 tests/test_rows.py        # one process, for a debugger
pytest --cov=neural_mi               # the lines of the library that the tests run
```

`pytest.ini` runs the tests on every core of the machine (`-n auto`). `pytest --durations=20` lists the slowest tests.

GitHub runs the tests on Python 3.11, 3.12 and 3.13 with the latest release of every dependency. A second job runs them with the lowest version of each dependency that `pyproject.toml` allows.

---

## What each file covers

`tests/helpers.py` has the small data sets and the settings that several files share. `tests/conftest.py` gives each process of a parallel run one thread.

### Estimates

| file | covers |
|---|---|
| `test_known_answers.py` | every function on data whose information is known exactly, with KSG, the Gaussian estimator and networks |
| `test_equal_calls.py` | calls that must agree: two ways to write one call, two forms of the same data, one worker and several |
| `test_estimators.py` | the bounds on the scores of a critic, KSG and the Gaussian estimator |
| `test_quantities.py` | the quantities that are a difference of estimates, such as conditional MI and transfer entropy |
| `test_measurements.py` | `dimensionality()` and `coding_precision()` |
| `test_rigorous.py` | the correction for the number of samples: the chunks, the line and its checks |
| `test_permutation.py` | the permutation test: the p-value and what the null keeps |
| `test_sweeps.py` | several values of a setting, several repeats, pairs of channels and equal numbers of rows |

### Data

| file | covers |
|---|---|
| `test_rows.py` | the rows from continuous signals, spikes and labels, on one clock or on several, with pauses and with lags |
| `test_signals.py` | what a call takes as a signal and what stops it: missing values, time stamps, wrong types |
| `test_preprocessing.py` | the transforms of the channels and of the time course, and the warnings about the data |
| `test_generators.py` | the generators of data with an exact answer |

### Networks

| file | covers |
|---|---|
| `test_models.py` | the encoders, the critics, the decoders and the networks of the caller |
| `test_split.py` | the rows to train on and the held-out rows |
| `test_training.py` | the epoch that gives the estimate, the end of a training, a failed training, the augmentations |

### Settings, results and pages

| file | covers |
|---|---|
| `test_settings.py` | the names and the values of the settings, and the warning about a setting that a call does not read |
| `test_messages.py` | how warnings and lines of the log reach the user, and scripts with several workers |
| `test_results.py` | the tables of a result, saving and loading, the summary, saved networks |
| `test_visualize.py` | every figure, the comparison of results and the animation |
| `test_docs_drift.py` | the pages of `reference/` against the code: settings, defaults, messages, functions, layers of the package |
| `test_package.py` | the public names, the archive of a release and the imports of the notebooks |

---

## Where to look when something breaks

| what is wrong | files |
|---|---|
| an estimate | `test_known_answers.py`, `test_estimators.py`, `test_equal_calls.py` |
| the rows, a lag, a window or a pause | `test_rows.py`, `test_signals.py` |
| a training or the choice of its epoch | `test_training.py`, `test_split.py` |
| a network or a decoder | `test_models.py` |
| a setting or its message | `test_settings.py`, `test_messages.py`, `test_docs_drift.py` |
| a column, a file or a figure of a result | `test_results.py`, `test_visualize.py` |
| a page that does not match the code | `test_docs_drift.py` |

---

## Adding a test

- Look first for a test that can take the new case as one more value of its parameters. The suite stays small when each rule of the library has one test. A repaired fault gets a test of its own only when no test checks the rule that it broke.
- Test what a user sees. Call a public function on small data and check its value, its table or its message.
- Give the data an answer that is known without the library: an exact value of a generator, a ramp whose samples name themselves, or a second call that must agree.
- Use `FAST`, `KSG` or `GAUSSIAN` of `tests/helpers.py` for the settings. A test of an estimate by a network needs a longer training than `FAST`. Keep such tests few.
- Pass a seed. A test must give the same result in every run.
- A new file needs a row in [the tables above](#what-each-file-covers). A new setting, function or warning needs its entry on the reference pages. `test_docs_drift.py` checks both.
