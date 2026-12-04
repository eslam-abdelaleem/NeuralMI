# Phases A and P: the public API, the pages and the release

Phase A changes what a user types. It comes after phase E, because each change is then a small
edit of `run()` instead of a change in several engines. Phase P covers the pages that the
earlier phases make stale, and everything outside the package that the first release needs.

## Phase A: the public API

At the end of phase E, `run()` already takes a quantity, every analysis already accepts the
modifiers, and the old spellings survive as names that set them. This phase removes the old
spellings, so that each choice of a call has one argument. Each step changes one part of the
API together with every test, tutorial cell and reference page that uses the old form. The
counts come from a search of the repository at commit `39f42d1`. Each step also updates
`tests/public_surface.txt` (S-04). The tutorials are edited here and run again once, in P-13.

Steps A-02 and A-03 describe a public form that the owner rejected. They are rewritten once the
form is settled (see "The public API at the end" in `plan/part2/README.md`).

### A-01 `rigorous` is an argument that every analysis takes

**After Part 1.** The search of Done when also matches docstrings in `neural_mi/` (run.py:393, 785
and 1670, analysis/modes.py and analysis/rigorous.py). They follow in this step.

**Why.** The correction is requested in four ways today: `mode='rigorous'` with a `Rigorous`
config, a field `rigorous=True` on `Transfer`, `Conditional` and `Interaction` with seven fit
fields copied into each (config.py:370-377, 435-442, 468-475), an argument `rigorous=` of every
named function, and a table that translates between them (quantities.py:60-94). After E-08 the
engine has one modifier.

**Change.**
1. `run(..., rigorous=None)` takes `True`, a `Rigorous` or a dict, with every analysis that the
   table of E-08 allows.
2. Remove `mode='rigorous'` from `MODES`.
3. Remove the field `rigorous` and the seven fit fields from `Transfer`, `Conditional` and
   `Interaction`.

**Tests.** `mode='rigorous'` appears 17 times in 11 test files. Rewrite those calls.

**Pages.** Three cells of tutorial 02 (two of text and one of code), 16 lines in five reference
pages, and one line each in `README.md` and `paper.md`.

**Done when.** `grep -rn "mode='rigorous'" --include=*.py --include=*.md --include=*.ipynb .`
shows nothing outside `plan/` and `CHANGELOG.md`.

### A-02 `quantity` and `w_data` are arguments of `run()`, and three modes and three configs go

**Status.** The owner rejected this form. Do not execute this step until it is rewritten.

**Why.** `mode='conditional'`, `mode='interaction'` and `mode='transfer'` name what is measured,
while the other modes name what is done with the estimator. The third signal is passed inside a
config (`Conditional(w_data=w)`), although it is data like X and Y. After A-01 that config has
no other field.

**Change.**
1. Change the signature to `run(x_data, y_data=None, w_data=None, *, quantity=None, ...)`.
2. A call with `w_data` and no `quantity` measures `I(X; Y | W)`. `quantity='interaction'`
   measures the three-term form. A `quantity` that needs a third stream raises when `w_data` is
   missing, and a `w_data` that the quantity does not read warns (run.py:1196-1201).
3. Remove `'conditional'`, `'interaction'` and `'transfer'` from `MODES`. The modes that remain
   are `estimate`, `lag`, `pairwise`, `dimensionality` and `precision`.
4. Delete the classes `Conditional`, `Interaction` and `Transfer` and the arguments
   `conditional=`, `interaction=` and `transfer=`.
5. Export `Quantity` from the package.

**Tests.** `Conditional(` appears 75 times in 20 test files, `Interaction(` 42 times in 10 and
`Transfer(` 31 times in 8. The three modes appear 162 times. Rewrite those calls.

**Pages.** Three tutorial cells and about 17 lines of the reference pages.

**Done when.** `nmi.run(x, y, w)` returns a conditional MI, `nmi.Conditional` does not exist,
and `MODES` has five keys.

### A-03 The named functions are wrappers of `run()`

**Status.** This step follows A-02 and is rewritten with it.

**Why.** After E-09 each named function builds a `Quantity` and calls `run()`. This step fixes
their public form.

**Change.**
1. Each wrapper takes its data, its windows, `stride` and, for transfer entropy,
   `bidirectional`. It forwards every other argument to `run()`, so `mode`, `sweep_grid`,
   `rigorous` and `permutation` work with every named function.
2. Keep all twelve functions. `interaction_information(x, y, w)` is
   `run(x, y, w, quantity='interaction')`, and `offset_quantity(data, spec)` is
   `run(data, quantity=Quantity('offsets', ...))`.
3. State in each docstring the call of `run()` that the wrapper makes.

**Tests.** Add a test that a named function with `mode='lag'` runs, since the wrapper forwards
the analysis.

**Pages.** `reference/USING.md` presents the named functions as shorthands of `run()`.

**Done when.** Every function of `quantities.py` has a body of at most about ten lines.

### A-04 `permutation` is one argument

**Why.** The permutation test is set by five flat arguments of `run()` (run.py:664-668), while
every other group of settings is a config. Its settings are validated in two places
(run.py:1041-1044 and 1178-1186), and B-03 added the missing check of `n_permutations`.

**Change.**
1. Add the config `Permutation` with the fields `n_permutations`, `shuffle`, `min_shift` and
   `min_permutations`, and one schema `PERMUTATION_SETTINGS` in `defaults.py` with their types,
   bounds and defaults.
2. `run(..., permutation=None)` and every named function take `True`, a `Permutation` or a
   dict. Remove the five flat arguments.
3. Validate the settings against the schema in one place.

**Tests.** `permutation_test=` appears 32 times in 6 test files. Rewrite those calls.

**Pages.** 15 lines in four reference pages, and a new table in `reference/PARAMETERS.md`.

**Done when.** `inspect.signature(nmi.run)` has no parameter that starts with `permutation_`.

### A-05 `history_window` and `future_window` name every window in time

**Why.** The length of the past is called `k` in five functions, `history_window` in two and
`h` in one. The length of the future is `future_k` in one function and `prediction_horizon` in
`te_spec`, where it is the number of future steps (analysis/transfer.py:41).
`transfer_entropy()` and `conditional_transfer_entropy()` take it as the keyword
`prediction_horizon` since step B-14 of Part 1 (quantities.py:683-687), and `predictive_information`
forces the future to the length of the past.

**Change.** Rename the arguments as in the table. Every window counts whole steps.

| Function | Today | At the end |
|---|---|---|
| `active_information_storage` | `k`, `future_k=1` | `history_window`, `future_window=1` |
| `predictive_information` | `k` | `history_window`, `future_window=None` |
| `cross_predictive_information` | `k` | `history_window`, `future_window=None` |
| `transfer_entropy`, `conditional_transfer_entropy` | `history_window`, `prediction_horizon=1` | `history_window`, `future_window=1` |
| `instantaneous_exchange` | `k` | `history_window` |
| `directed_information_rate` | `k` | `history_window` |
| `mi_rate` | `h`, `half_width` | `history_window`, `half_width` |
| `block_mi` | `window_size` | unchanged, because a processor cuts this window |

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

**Tests.** `mode='sweep'` appears 47 times in 20 test files. `tests/test_results.py:89` asserts
the printed name of the mode and follows.

**Pages.** Eight cells in three notebooks and seven lines of the reference pages. State in
`reference/USING.md` the three kinds of key that a grid accepts: a setting of the network or of
the training, a setting that changes the rows, and a parameter of the quantity.

**Done when.** `nmi.run(x, y, sweep_grid={'run_id': range(3)})` runs with the default mode.

### A-07 A result names its quantity, lists its keys and shows what separates its best configurations

**After Part 1.** Step C-04 of Part 1 made `summary()` print the quantity (results.py:701-703), so
item 2 is the line in `__repr__` only. The docstring of `to_json` already names `save` and `load` as
the pair that restores a result (results.py:973-979), so item 5 is done. `keys()`, the column for
the gap and `best()` on any result with several configurations remain.

**Why.** `Results.get(key)` searches four tables (results.py:529-583), and nothing lists the
keys that exist. The representation of a result shows its mode and not its quantity.
`Results.best()` already ranks the configurations of a sweep by their held-out MI and returns
the ones that the held-out rows cannot tell apart from the best (results.py:584-617). The
held-out value is the one that the bound guarantees, so this ranking has a basis in theory. No
theory chooses among the configurations that the ranking cannot tell apart, and the table gives
the user nothing to choose by.

**Change.**
1. Add `Results.keys()`. It returns the keys that `get` can read, grouped by the table that
   contains them.
2. Show the quantity's name and symbol from `view` (E-11) in `__repr__` and in `summary()`.
3. Add to the table of `best()` the gap between the training value and the held-out value of
   each configuration, and its number of parameters where the runs record it. Keep the order by
   held-out MI, and apply no rule to the configurations that cannot be told apart. Say in the
   docstring that the smallest gap and the smallest network are two reasonable ways to choose
   among them, and that neither has a basis in theory.
4. Let `best()` work on any result with more than one configuration, whatever its analysis.
5. Say in the docstring of `to_json` that it exports a result, and that `save` and `load` are
   the pair that restores one.

**Done when.** `set(result.keys())` equals the set of keys for which `result.get` succeeds, in
a test over every case of the snapshot, and the table of `best()` has a column for the gap.

### A-08 The public names of the package

**Why.** `__all__` exports `utils`, `validation` and `results` as public modules
(neural_mi/__init__.py:45-75), and no page documents a use of them. `Results.plot` calls
`plot_sweep_heatmap` and `plot_sweep_bar` (results.py:783-818), but `visualize/__init__.py` does not
export them. The pages reach `create_dataset` through `neural_mi.data.handler`.

**Change.**
1. Remove `validation` and `results` from `__all__`. L-05 already removed `utils`.
2. Export `create_dataset` and `build_offset_arrays` from `neural_mi.data`.
3. Export the two sweep plots from `neural_mi.visualize`.
4. List every public name in `docs/source/api_reference.rst`. `Preprocessing` is missing today.

**Done when.** Every name in `tests/public_surface.txt` appears in `api_reference.rst`.

### A-09 The generators return one form (optional)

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

### A-10 A Gaussian estimator gives the cheap linear answer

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
2. Add a small ridge to each covariance before its determinant, as a setting of the estimator,
   so that the logarithm stays finite when channels are nearly collinear.
3. Register it as `estimator='gaussian'`, with `trains_network=False` and `gaussian_cmi` as its
   conditional form. It then runs wherever `ksg` runs: with every quantity, with `mode='lag'`
   (the cross-correlation function, in bits), with `mode='pairwise'` (the correlation map, in
   bits), with a grid and with the rigorous correction.
4. Refuse a call whose rows are not more numerous than the dimensions of a row, because the
   covariance is then singular and the ridge alone would decide the value. Warn when the rows
   are fewer than a multiple of the dimensions that is a setting, because the value is then
   biased upward. A window of many samples reaches this limit quickly, since the dimension of a
   row is the number of channels times the number of samples in the window.
5. Warn when a stream is given as spike times, because the covariance of padded spike times
   has no meaning.
6. Give a call a way to compute the Gaussian value beside a trained estimate on the same rows.
   A grid over the name of the estimator is the first candidate, because it needs no new
   option. Establish first that such a grid runs with a trained and an untrained estimator. If
   it does not, add the Gaussian value as one more column that every task writes when an output
   setting asks for it.
7. Consider an option that first maps each channel through its ranks to a normal variable, as
   `ksg` does with `gaussianize` (estimators/ksg.py:175).

**Tests.** Compare the estimator with the exact value of `LatentGaussian` on Gaussian data, for
plain MI, for a conditional quantity and for transfer entropy. Add one snapshot case.

**Pages.** Add the estimator to `reference/PARAMETERS.md`. Add a short section to
`reference/USING.md` that advises running it first and says what it equals for each kind of
rows.

**Done when.** `nmi.run(x, y, estimator='gaussian')` returns the exact value on Gaussian data
within sampling error, and the same call with `mode='lag'` returns a curve.

### A-11 An encoder is chosen, loaded and frozen by three settings

**Decided.** The owner decided this form on 4 Dec 2026 (`names.md`, "The eighth answer of the
owner" and row 17 of "Suggestions that are more than a name"). The step comes after R-01 and
T-08. It uses the names after the renaming. Before the renaming, `encoder` is `embedding_model`,
`use_pretrained_weights` is `pretrained` and `custom_encoder` is `custom_embedding_cls`.

**Why.** The value `'pretrained_backbone'` bundles three choices (models/embeddings.py:997-1198).
The network comes from torchvision, by the name in `pytorch_predefined` or `'resnet18'`
(embeddings.py:1066). ImageNet weights are loaded when `pretrained=True`, and the default is
`False` (embeddings.py:1069, defaults.py:153). The network is always frozen, also with random
weights (embeddings.py:1126-1127), and a trainable MLP head maps its features to the embedding
(embeddings.py:1130). A user who writes `embedding_model='pretrained_backbone'` and nothing else
gets a frozen network with random weights, and no message says so. No setting trains a network of
torchvision, and no setting freezes an encoder of the user. Both blind readers read the value as
a network with trained weights.

**Change.**
1. *The network.* `encoder` takes the name of a network of torchvision beside the names of the
   library, as in `encoder='resnet18'`. The table of encoders (R-01) resolves a name that it does
   not contain through `torchvision.models.get_model`, and the validator accepts the same names
   (validation.py:46-47). A name that neither knows stops the call. The message lists the
   encoders of the library and says that every name of `torchvision.models.list_models()` is
   accepted. A name of torchvision without torchvision installed stops with the message of
   today, the one that names the extra `vision` (embeddings.py:1062-1065, pyproject.toml:53).
2. Remove the value `'pretrained_backbone'` and the setting `pytorch_predefined` (config.py:87
   and 120, defaults.py:129 and 152, utils.py:38 and 521, validation.py:47, analysis/task.py:242,
   models/decoders.py:584).
3. *The weights.* `use_pretrained_weights=True` loads the default weights of the network, as
   `weights='DEFAULT'` does today. Each encoder declares whether pretrained weights exist for it,
   as one more attribute beside the ones of R-01. For an encoder without them the call stops
   before any training, and the message names the encoders that have them. The same is true of
   `custom_encoder`, because a network of the user loads its own weights when it is built. Check
   with torchvision how to ask whether a network has weights (`get_model_weights`).
4. *What is trained.* `freeze_encoder=True` sets `requires_grad=False` on every parameter of
   the encoder and keeps the encoder in eval mode during training, as the backbone class does
   today (embeddings.py:1187-1198). The library trains a head on top of it. This is the MLP head
   that the backbone class builds today, with `hidden_dim`, `n_layers` and `embedding_dim`
   (embeddings.py:1130). Move the freezing and the head out of the backbone class into one
   wrapper that takes any encoder. The switch then works with every encoder of the table and
   with `custom_encoder`. The head reads the size of its input from the output of the encoder.
5. A network of torchvision keeps its channel adapter, its global pooling, its handling of an
   input of another size and its head (embeddings.py:1075-1185). Without `freeze_encoder` the
   network is trained with them.
6. Both switches are off by default. A Y side with an encoder of its own (`encoder_y` or
   `custom_encoder_y`) has the switches `use_pretrained_weights_y` and `freeze_encoder_y`, and
   both are off unless set. A Y side without an encoder of its own is built like the X side,
   with the switches of the X side. Add the two fields to `Model` (config.py:84-124) and to the
   keys that the Y side reads (utils.py:760-761).
7. A frozen encoder with random weights warns, and the call runs. The message says that the
   encoder is frozen with random weights and names `use_pretrained_weights`.
8. Rename the class `PretrainedBackboneEmbedding`, because its network can now be trained and
   its weights can be random. `TorchvisionEncoder` is the name under the rule "one idea, one
   word". The other classes of `nmi.models` that end in `Embedding` wait for a word of the owner
   (`names.md`, "The functions and the groups").
9. On the pages the head of this step is "the head of the encoder". The hybrid critic has a head
   of its own, with the settings `hidden_dim_head` and `n_layers_head`.

**Tests.** `tests/test_pretrained_backbone.py` names the old form 13 times, `tests/test_models.py`
14 times, `tests/test_decoders.py` 3 times and `tests/test_grid_contract.py` once. Rewrite those
calls. The tests of today pass `pretrained=False` so that no weights are downloaded, and the new
tests download nothing either. Add these tests, each skipped without torchvision where it needs
it.
- With `encoder='resnet18'`, a parameter of the network changes after one training step.
- With `freeze_encoder=True`, no parameter of the encoder changes and its BatchNorm statistics
  stay, for `'resnet18'`, for `'mlp'` and for a class of the user.
- `use_pretrained_weights=True` passes `weights='DEFAULT'` to a patched `get_model`.
- `use_pretrained_weights=True` with `'mlp'` stops, and the message names `'resnet18'`.
- A frozen encoder with random weights warns.
- `freeze_encoder_y=True` freezes the encoder of the Y side only.
- No name of `torchvision.models.list_models()` equals a name of the table of encoders.

**Pages.** `reference/USING.md` and `reference/MESSAGES.md` name the old form four times each,
`reference/PARAMETERS.md` twice and `reference/TESTING.md` once. Tutorial
`05_Estimator_And_Architecture` shows it in one cell. Add the six example calls of `names.md` to
`reference/USING.md`.

**Numbers.** A call with `'pretrained_backbone'` of today is written
`encoder='resnet18', freeze_encoder=True`, with `use_pretrained_weights=True` where it had
`pretrained=True`. It gives the numbers of today. A call with `encoder='resnet18'` alone is new:
the network is trained. No other call changes, because both switches are off by default.

**Done when.** `grep -rn "pretrained_backbone\|pytorch_predefined" neural_mi/ tests/ reference/
tutorials/` shows nothing, `nmi.Model(encoder='resnet18')` trains the network, and
`freeze_encoder=True` runs with `'mlp'` and with a class of the user.

## Phase P: pages, packaging and release

Each step says under **When** whether it can be done at any time or must wait for the code.

### P-01 Write the changelog of the first release

**When.** At any time. Set the date at the tag.

**Why.** `CHANGELOG.md` has about 4,890 lines for a library that was never published. It contains
a section `[1.0.0]`, a development record under `[Unreleased]` of about 3,650 lines, and below
them the sections `[2.1.0]` and `[2.0.0]` from March 2026. Those two sections name files that
no longer exist. The `[1.0.0]` section describes changes to things that no outside user saw.

**Change.** Replace the file by one entry for the first release. Describe what the library does,
from `README.md` and `reference/USING.md`: the modes, the named quantities, the estimators, the
processors, the rigorous correction, the permutation test, the transforms and the generators
with exact answers. Add the supported versions of Python and torch and the known limits. Git
keeps the development record.

**Done when.** The file has one release section and an empty `[Unreleased]` above it.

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

### P-03 Set the classifiers and test Python 3.13

**When.** At any time.

**Why.** `pyproject.toml` declares "Development Status :: 5 - Production/Stable" for a first
release. CI tests Python 3.11 and 3.12. This plan was prepared under Python 3.13 with torch
2.15, where the package imported and its small runs worked.

**Change.** Choose the status with the owner. Add Python 3.13 to the classifiers and to the
matrix of `.github/workflows/tests.yml`.

**Done when.** CI passes on the three versions.

### P-04 Check what the wheel and the source distribution contain

**When.** After phase A.

**Why.** The audit built the wheel and found only the package, `py.typed` and the licence in it.
The source distribution was never built, and the repository has no `MANIFEST.in`.

**Change.**
1. Add `MANIFEST.in`. Include the changelog, the citation file, the licence and the README, and
   leave out `plan/`, the tutorial data and the built documentation.
2. Add a CI job that runs `python -m build` and `twine check dist/*`, lists the archive, installs
   the wheel in a clean environment and imports it.

**Done when.** The job passes and the listing contains no file that should not ship.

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

### P-07 Move the roadmap out of the release

**When.** Before phase L.

**Why.** `ROADMAP.md` lives on `dev` and `tests/test_docs_drift.py:287` checks every name in
backticks in it against the code. Each rename of this plan would then fail that test until the
roadmap is edited too.

**Change.** Turn the open items of the roadmap into issues and delete the file, or keep it and
remove it from the check. Remove the branch of the test in either case.

**Done when.** The docs test does not read `ROADMAP.md`.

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

### P-09 Build the documentation site without warnings

**When.** After phase A.

**Why.** `.github/workflows/docs.yml` runs `sphinx-build` without `-W`, so a warning does not fail
the build, and the workflow runs only on a push to `main`. The build was not run during the audit.
`docs/source/getting_started.md` includes two marked parts of `README.md`, and `USING.md` is
included once, so no text is shown twice.

**Change.** Build with `sphinx-build -W` in `.github/workflows/docs.yml`, and correct what the build
reports.

**Done when.** The build passes with warnings as errors.

### P-10 Limit the CI runs

**When.** At any time.

**Why.** `tests.yml` runs the full suite with the slow tests on every push and sets no time
limit. `draft-pdf.yml` builds the paper on every push from an action pinned to `master`.

**Change.** Set `timeout-minutes` on each job. Build the paper only when `paper.md` or
`paper.bib` changes or on request, from a pinned version of the action.

**Done when.** A push that does not touch the paper does not start the paper job.

### P-11 Cite the software

**When.** At the release.

**Why.** `CITATION.cff` points to the papers and has no entry for the software, and the release
has no DOI. The repository has no code of conduct and no security policy.

**Change.** Archive the release on Zenodo and put its DOI in `CITATION.cff` and `paper.md`. Add
`CODE_OF_CONDUCT.md` and `SECURITY.md`.

**Done when.** GitHub's "Cite this repository" gives the software with its DOI.

### P-12 Rewrite INTERNALS.md and TESTING.md for the new layout

**When.** After phases E, W and T.

**Why.** `reference/INTERNALS.md` describes the modules as they are today, with `_run_flat`,
`utils` and the two ladders. `reference/TESTING.md` must list every test file, and this plan
adds several.

**Change.**
1. Rewrite `INTERNALS.md` from the section "What the code looks like at the end" of
   `plan/part2/README.md`: the path of a call, the layers, the tree and the home of each concept.
2. Rewrite its sections on adding a mode, an encoder, an estimator and a processor for the
   registries of phase R.
3. Describe the snapshot, the layer test and the surface test in `TESTING.md`.

**Done when.** `tests/test_docs_drift.py` passes and `INTERNALS.md` names no deleted module.

### P-13 Rewrite USING.md around the three choices of a call, and run the tutorials again

**When.** After phase A.

**Why.** `reference/USING.md` presents the modes and the named functions as two lists that
overlap. After phase A a call makes three choices: the quantity, the analysis and the modifiers. The five tutorials and the
notebook of the README figures store their outputs, and the API and some numbers have changed.

**Change.**
1. Organise `USING.md` as the quantity (chosen signals, then chosen times with the named
   functions), the analysis and the modifiers.
2. Check its table of what each mode accepts against `MODES`.
3. Run the five tutorials and `docs/figures/readme_figures.ipynb` again. Compare every number
   that a reference page quotes with the new outputs.
4. Update the examples of `README.md` and `paper.md`.

**Done when.** Every notebook runs from a clean kernel, and `tests/test_docs_drift.py` passes.

### P-14 Remove this folder

**When.** Before the release branch is cut.

**Why.** The plan describes work that is finished by then.

**Change.** Delete `plan/` from the branch that is released.

**Done when.** `git ls-files plan` shows nothing on that branch.
