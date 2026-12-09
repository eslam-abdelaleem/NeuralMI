# Ideas

This file is the running list of ideas for the library. It is kept on the
development branch. The first entry of the list is the current work. Every
other entry is an idea that is not part of the current work. An entry is
checked when it is implemented. An idea that was tried and rejected moves to
the development record of `CHANGELOG.md`, with its measurements and the reason.

- [ ] Refactor the whole library (the current work)
- [ ] Separate settings for the terms of a quantity
- [ ] The rate from the slope of block MI
- [ ] Two-modality preprocessing (PLS, CCA)
- [ ] A direct estimate of a conditional term
- [ ] Starting the joint term from the trained conditioning term
- [ ] Preprocessing, embedding and objective as separate choices
- [ ] Pointwise and chunk-wise values
- [ ] Composite quantities
- [ ] Discrete estimators for spike words
- [ ] The engine reads the groups of settings directly
- [ ] Pointers in messages
- [ ] Reading a run
- [ ] Check the README, ANATOMY and the tutorials in CI
- [ ] Give the internal docstrings a language pass

Several items below cite measurements on data with known answers: exact
Gaussian values for a smooth two-process model (a shared damped oscillation
under larger private ones, finely sampled, as in field potentials) and the
library's own generators. Values are in nats unless marked as bits. The
correctness fixes those measurements found have all landed, and the changelog
records them.

## The current work

### Refactor the whole library

The library is reorganised before its first release. Each quantity becomes a
function of its own, such as `nmi.mi(x, y)`. The settings that the functions
share become groups, and a call passes a group as an object such as
`nmi.Model(...)`. A setting has one name everywhere. Each concept of the
library is defined in one place. `plan/part2/README.md` contains the decisions
and the steps. This entry is checked when the plan is implemented.

## Estimation

### Separate settings for the terms of a quantity

**Idea.** `model=` and `training=` keep applying to every term that is trained
separately. An optional `terms=` mapping gives any of them its own settings,
keyed by the names the library already reports in
`details[config_id]['trainings']`:

| mode | terms |
|---|---|
| transfer | `i_xypast_yfuture`, `i_ypast_yfuture` (and `i_yxpast_xfuture`, `i_xpast_xfuture` with `bidirectional`) |
| conditional | `mi_xw_y`, `mi_w_y` |
| interaction | `mi_xw_y`, `mi_x_y`, `mi_w_y` |

```python
nmi.run(x, y, mode='interaction', interaction=Interaction(w_data=w),
        model=Model(hidden_dim=128, dropout=0.1),
        terms={'mi_x_y': {'model': Model(hidden_dim=64, dropout=0.2)},
               'mi_w_y': {'training': Training(learning_rate=1e-5)}})
```

A term's unset fields inherit from `model=` and `training=`, as `hidden_dim_y`
inherits `hidden_dim`. A quantity added later with more terms gets the option
by naming its terms.

**Evidence.** In the storage-transfer paper (transfer entropy on spikes, four
settings, 3 to 5 recordings per point), choosing each term's setting by its own
held-out value mattered mainly at long histories. With one source and 50 bins,
the error against the exact value fell to 0.44 mbit, from 0.80 with one fixed
setting. There the term of the target's own past did best with more
regularisation and the full term with more capacity. Elsewhere the choice made
little difference, including where only the ratio of the terms' input sizes grew
(99 sources against the target's own 5 lags). On the smooth two-process model,
the joint term of `mi_rate` was often still rising at what was then the default
of 50 epochs while its conditioning term had settled. Reading each term at
its own epoch cannot make up for a budget they share.

**Scope.**
- Model and Training fields only. Split and estimator stay shared, because every
  term must evaluate the same rows. The reading of a signal stays per signal
  (the record of each signal already lets each one be its own modality). A
  reading per term would change the conditioning variable between the terms
  and break the chain rule.
- Carried in the settings dictionary, so rigorous chunks, permutation nulls,
  both directions of transfer and the named quantities (which forward
  `**run_kwargs`) inherit it. The engine change is a lookup by term name in
  `_joint_marginal_difference`, which already takes `marginal_base_params` and
  knows both terms' names, and in interaction's `mi_w_y` term.
- Refused for a name the mode does not have (the message lists the mode's
  terms), in modes with one term, and when one field of one term is set twice:
  in `terms=` and in the grid, or in `terms=` while an unprefixed grid key varies
  it for every term.
- `result.params` records the settings of every term.

**Sweeps per term.** A grid key prefixed with a term's name varies that term
only, and unprefixed keys vary every term, as now:

```python
sweep_grid={'mi_x_y.hidden_dim': [64, 128], 'mi_w_y.learning_rate': [1e-5, 5e-6]}
```

Every combination of the keys is one configuration. A first version keeps the
existing loop of `produce_difference`: each configuration trains every term,
and the prefixed values reach their term the way `terms=` does. Rigorous mode,
the nulls and the results need nothing new, and the runs carry the prefixed keys
as columns. Its cost is retraining: k values of one term's key retrain the other
terms k times. Prefixed keys are refused outside Model and Training fields.

**Cost.** Small in the engine. Most of the work is the new setting, so it is
cheaper after the refactoring of the library.

### The rate from the slope of block MI

**Idea.** Past the dependence time of the two processes, block MI grows as
`rate * w + b`. The slope between two window sizes cancels `b` and never
estimates the conditioning term that `mi_rate` subtracts, so it suits processes
whose own past predicts them well, where the chain route of `mi_rate` amplifies
errors. The chain route suits processes with a large rate and little memory,
where block MI reaches the ceiling within a few samples. On the smooth
two-process model, the slope between windows of 5 and 10 samples needs
block MI of 1.4 and amplifies errors 2.4 times, against 56 for `mi_rate`. In
the easy regime of the accuracy test the same slope needs 6.3.

**Evidence so far.** On the raw smooth signals the library's defaults read about
0.05 against 0.57 at a 5-sample window. Learning rates from 1e-4 to 1e-2, with
wider networks and longer training, did no better, and every one of those
curves was not resolved. After whitening (`Preprocessing(time='ar')`) the
defaults read 0.70 against
0.75 at 5 samples and 1.31 against 1.53 at 10 (still rising), and fell short at
20 samples, where 1,000 windows were left, with 99 of them held out.

**Needs.** A fit of the linear part of I(w): `rigorous._find_linear_region`
generalised to named columns, trimming at both ends (the subextensive bend at
small w, the ceiling and the falling row count at large w) and reporting the
slope with its interval. Offered as a second route the user chooses, with the
run pointing to it (see "Pointers in messages" under Smaller items).

### Two-modality preprocessing (PLS, CCA)

**Idea.** Directions chosen for X and Y together, as a channel-domain option of
`Preprocessing`.

**Constraints.** It uses both streams, so fitting it on every row would let the
held-out rows shape the transform. It is fitted inside each task on that task's
training rows. With a full basis on each side it is invertible and leaves the
quantity unchanged; keeping fewer components warns as PCA does. In a difference
quantity the two terms would transform the conditioning set differently, so it
is refused there.

### A direct estimate of a conditional term

**Idea.** I(A; B | C) as the mean log-likelihood ratio of two predictive models
of B, one given A and C and one given C alone, on the same rows. There are no
negatives and no `log N` ceiling, and the two terms' errors are paired row by
row instead of coming from two separate networks. It fits the objective choice
of the first item under "Estimators and quantities from other toolboxes".

**Revisit if** whitening (`Preprocessing(time='ar')`) does not make the
conditioned quantities reliable on real recordings.

### Starting the joint term from the trained conditioning term

**Idea.** The conditioning term's network is the joint term's network without
the branch of the rest of X. Starting the joint term from it, with that branch
contributing nothing at first, starts the joint term at the conditioning term's
value.

**Caveat.** The shared path keeps training and adds to the difference, so it is
either frozen or the conditioning term is read again after the same training.

## Estimators and quantities from other toolboxes

From a comparison with JIDT, IDTxl, HOI, Frites, MINT, PyInform, dit and
infomeasure (October 2026).

**Preprocessing, embedding and objective as separate choices.** Rationale:
several estimators of other toolboxes are combinations of the three. Options:
- preprocessing: `Preprocessing` (channel domain: z-score, ZCA, PCA, copula;
  time domain: whitening), with PLS and CCA under Estimation;
- embedding: linear (an MLP with `n_layers=0`, already possible) or any
  existing architecture;
- objective: InfoNCE, SMILE, or a Gaussian objective (log-determinant of the
  canonical correlations: CCA with linear embeddings, deep CCA otherwise; not a
  bound, read on held-out data).

Gaussian and Gaussian-copula MI then come for free (z-score or copula, identity
embedding, Gaussian objective in closed form).

The refactoring of the library adds the closed form as an estimator of its own,
`estimator=nmi.Estimator('gaussian')`. Behind the copula transform it gives the
Gaussian-copula estimate. What remains of this idea is the Gaussian objective
for trained encoders.

**Pointwise and chunk-wise values.** Rationale: a trained critic scores single
samples, so information can be resolved in time, by trial or by condition (local
values as in JIDT; local storage and transfer as in Fiorenza et al. 2025).
Options: a readout after training, like `mode='precision'`, or an option of any
training. Chunk values scored against the whole recording, so they average back
to the global estimate.

**Composite quantities.** Rationale: Shannon combinations of MI terms the
library already estimates, in the style of `interaction_information`. Options:
total correlation, S-information, O-information. Partial information
decomposition only as the minimum-MI version, named as such, since every
version needs an extra definition of redundancy.

**Discrete estimators for spike words.** Rationale: baselines for binned spikes
beside KSG. Options: plug-in, Miller–Madow, Panzeri–Treves, NSB (start from the
storage-transfer paper's version), quadratic extrapolation through the rigorous
ladder.

## Design

### The engine reads the groups of settings directly

After the refactoring the engine still reads every setting by a flat name from
one dictionary. Moving the engine onto the groups of settings themselves would
touch about 320 reads of the settings across 20 modules and 60 places in the
tests (counted before the refactoring). It would also change the keys of
`sweep_grid` and the layout of `result.params`, so it would need a major
version.

## Smaller items

**Pointers in messages.** The amplification warning of a difference names
whitening (`Preprocessing(time='ar')`) and the block-MI route. Each term's curve diagnosis is carried
onto the combined row in `dataframe`, so a difference read from two unfinished
terms says so where its value is shown.

**Reading a run.** A section of USING.md or a tutorial that reads a run's own
diagnostics in order: whether the held-out curve resolved, the reported value,
for a difference its amplification and each term's diagnosis, and the held-out
row count. It complements "Choosing between configurations" in USING.md, and
it says that a curve still rising is unfinished rather than wrong.

**Check the README, ANATOMY and the tutorials in CI.**
`docs/figures/readme_figures.ipynb` runs the README quickstart and the code in
`reference/ANATOMY.md` only when someone runs it. A CI job that executes its
checking sections would catch that drift at the pull request. A slower job could
execute the five tutorials. The docs workflow deploys only from `main`. A
job that builds the docs on every push to `dev` and attaches the site as an
artefact would preview them without deploying.

**Give the internal docstrings a language pass.** The printed messages and the
docstrings rendered in the API reference have had one. The other docstrings are
developer notes and have not.
