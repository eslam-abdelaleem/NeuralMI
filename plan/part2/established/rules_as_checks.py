"""Written rules of the library as checks over a generated set of calls, and a record of what each call returns.

The owner said on 13 Dec 2026 that the audits keep finding new faults and that a fix can hurt what works. The
owner's words were "i don't know how to check for that". The audit wrote this script on the same day. It is a first
form of two checks. Neither needs an idea of where a fault lies. Neither needs a known answer.

The first check turns sentences of the pages into comparisons of two calls. `reference/USING.md` says "Each
configuration of a grid computes what a separate call with its settings computes". It also says "A configuration
also gives the same number alone or in a grid, in any order, and whether a setting is passed in the call or as a
grid value." The script builds its calls from the twelve functions of a quantity, from eleven keys that a call can
vary and from six arguments that a call can add to a list. It has twenty-one kinds of check.

- a list against separate calls: each value of a list returns what the call with that value returns
- the order of a list: the list written the other way returns the same values
- the view of a result: the two orders draw and summarise themselves in the same way
- the record of a result: `result.settings` holds no value of one configuration for a key that the call varies
- a list of one value: it returns what the call with that value returns
- equalize_rows: every value of a list has the rows of the value with the fewest
- two keys against separate calls: a call that varies two keys returns what its four separate calls return
- no value below zero: a quantity that cannot be negative is not reported below zero on independent series
- a pair against the call of its two channels: each pair of a call with `pairwise` returns what the call of its two
  channels as two signals returns
- the null of a pair against the null of its two channels: the permutation test of each pair of a call with `pairwise`
  on two signals returns the p-value and the trials of the test of the call of its two channels
- one description of each signal: no message of a call with `pairwise` on one recording repeats a sentence that names
  a signal or lists one signal twice
- the value of a constant channel: a call on a signal with a channel of one value returns the estimate and the
  warnings of the call with another value of that channel
- the refusal of a direct call: a direct call of an estimator without a network refuses rows with a value that is NaN
  or infinite with the text of the call of the library on the same rows
- the mean of a signal far from zero: under a channel transform, a call on signals far from zero returns the estimate
  and the warnings of the call on the same signals with the mean of each channel subtracted before the call
- the level zero of a precision sweep: the row of `coding_precision` at the level 0 is the estimate that the call
  reports, for each `Evaluation(peak_fraction=...)`
- a scheduler by its class: a scheduler of the learning rate given as a class of torch returns the estimate of the
  call that gives its name and the same arguments
- the decoders of the best epoch: the reconstruction loss of a call is the one of the call that ends at the best epoch
- the ceiling of an estimator: a call warns about the ceiling of its values when its estimator is InfoNCE. A call with
  another estimator gives no such warning and names the threshold of these warnings as a setting without effect
- blocks without room: a blocked split whose blocks have no room in the rows returns an estimate and warns about the
  rows as a random split does
- rows that share samples: a random split and a blocked split without a gap warn about rows that share samples for
  the same windows
- the error of a call that stops: a call on few rows returns a result or stops with an error that the library raises
  itself, whose message gives the reason

The step F-78 of `7_audit_before_release.md` added the ninth kind on 26 Dec 2026. The page says "`pairwise=True`
estimates the quantity for each pair of channels". The eight kinds had no call that compares a pair with its two
channels, and no recording with a pause. The pairs of one recording kept a row that reads a missing sample until
that step.

The step F-79 added the tenth kind on 26 Dec 2026. `reference/INTERNALS.md` says of a trial of the permutation test
"The null is therefore built from exactly the rows that the observed value was built from." The nine kinds had no call
with a permutation test. A trial of the pairs of two signals of a quantity over time moved the series of X with its
rows that have no sample until that step.

The step F-80 added the eleventh kind on 26 Dec 2026. `reference/MESSAGES.md` says of the message about dropped
windows "The message gives the number of the dropped windows of each signal with its cause." It says of the data
check "For each signal, the check gives the channel count and the range of the channel scales." The ten kinds read
no message of a call. Under a lag the pairs of one recording described the recording twice in these two messages
until that step. On commit 1bfdfde the kind fails for the 16 of its 32 calls that have a lag.

The step F-81 added the twelfth and the thirteenth kind on 26 Dec 2026. `reference/MESSAGES.md` says "A constant
channel carries no information. The transforms leave it unscaled." The eleven kinds had no signal with a constant
channel. The twelfth kind gives a channel of 64 bits the value 0.1, 0.3 or 0.7 and compares the call with the call
for the value 5. The channel lies alone, beside a channel of the scale 1 and beside a channel of the scale 1e-9.
The calls are `mi` on rows as given, `mi` on windows and `transfer_entropy`, without a transform and under 'std',
'zca', 'pca', 'copula' and 'ar', for the Gaussian estimator and for KSG. On commit a813f81 the kind fails for 53 of
its 324 comparisons. `reference/USING.md` says of the direct functions of the two estimators "They refuse rows with
a value that is NaN or infinite, as a call does." The eleven kinds had no direct call of an estimator. On commit
a813f81 the thirteenth kind fails for its 30 comparisons.

The step F-82 added the fourteenth kind on 26 Dec 2026. `reference/MESSAGES.md` says of a channel far from zero
"Subtract the mean of each channel before the call, while the data are still in double precision, or set
`Preprocessing(channel_transform='std')` to centre each channel before the rows are built." The thirteen kinds had no
signal far from zero. The fourteenth kind gives each signal of 64 bits an offset of the size 1e6 and a scale of 1e-3.
It compares the call with the call on the same signals without their means. The calls are the twelve functions on
arrays and on records, under 'std', 'zca', 'pca' and 'copula', for the Gaussian estimator and for KSG. The three other
transforms subtract the mean of a channel or read its ranks, so the comparison is the one of the page for them too.
On commit 76964f9 the kind fails for 144 of its 192 comparisons. They are the comparisons of the nine quantities over
time. A quantity over time read an array and a record of a continuous signal in 32 bits until that step.

The step F-83 added the last seven kinds on 26 Dec 2026. The fourteen kinds trained no network. `reference/USING.md`
says of `coding_precision` that the value at the level 0 "is the reported estimate". It says of a decoder
"`decoder_recon_loss` in `repeats` is the weighted reconstruction term at the best epoch." It says of a row that
shifts "The leak check of the split takes this into account." `reference/PARAMETERS.md` says of a scheduler
"`'plateau'` follows the held-out curve instead." `reference/MESSAGES.md` says of the held-out blocks "The requested
blocks do not fit the dataset, so the split fell back to a random split." The table of the estimators in
`reference/USING.md` gives a ceiling for InfoNCE alone. The decisions of `CLAUDE.md` say "The library refuses only what
it cannot do. The message of a refusal gives the reason." On commit 2e14548 the seven kinds fail for 146 of their 352
checks. In the order of the list they fail for 24 of 36, 4 of 12, 6 of 8, 15 of 20, 18 of 18, 8 of 18 and 71 of 240.

The calls of the first fourteen kinds use the Gaussian estimator or KSG. Nothing is trained, so two calls can be
compared digit by digit. The calls of the next six kinds train a small network. Two trainings with one seed on one
machine do the same arithmetic, so they can be compared as well. The last kind compares nothing. It reads the error
of each call that stops. A failure names the step of `6_audit_fixes.md` or of `7_audit_before_release.md` that has it,
or it says that no step has it.

The second check is a record. `record FILE` writes what each call of the first check returned: the rows that it
read and its estimates, or the text of its refusal. It adds calls on four kinds of labels and on spikes on the
edges of bins. `compare FILE FILE` lists the calls that return something else in the second record. The records of
two commits show what the commits between them changed. One question then checks a fix: does its step name every
changed line?

Both checks see only the calls that they contain. They contain few calls of `dimensionality`, no figure, few kinds of
data and no trained network outside the last seven kinds.

Run the checks with `python plan/part2/established/rules_as_checks.py 2>/dev/null`. They take about 85 seconds.
`--all` lists every failure. Record a commit with `python plan/part2/established/rules_as_checks.py record FILE`.
For another commit, set `PYTHONPATH` to a clone of that commit. Compare two records with
`python plan/part2/established/rules_as_checks.py compare FILE FILE`.

The lines below are the output of the checks of 13 Dec 2026 on commit ae32624.

1237 checks of 8 kinds on 638 recorded calls | 196 fail | 4 belong to F-41, 63 belong to F-42, 2 belong to F-45, 107 belong to F-47, 20 belong to F-48
a list against separate calls | 31 of 241 fail
the order of a list | 18 of 241 fail
the view of a result | 12 of 205 fail
the record of a result | 107 of 205 fail
a list of one value | 22 of 241 fail
equalize_rows | 4 of 61 fail
two keys against separate calls | 0 of 21 fail
no value below zero | 2 of 22 fail

Eight of the 196 failures belonged to no step when the checks first ran. All eight are one behaviour, the pairs at
the lag 0 of a list. The audit had noted it on 10 Dec 2026 without a step. It is item 4 of F-48 now.

The lines below compare the record of commit da39d55, before the batch `bugs`, with the record of commit ae32624.
The first three and the last three lines are the two faults that the batch brought in (F-39 and F-40). The two
lines between them are the repair of F-32 and F-37.

638 calls in the first record, 638 in the second | 8 calls return something else | 0 only in the first, 0 only in the second
CHANGED | create_dataset | labels at random times | full_trajectory | 64 of 79 windows, sum of the rows 107.0, weighted sum 490.0 | 69 of 79 windows, sum of the rows 131.0, weighted sum 671.0
CHANGED | create_dataset | labels at random times | majority_vote | 64 of 79 windows, sum of the rows 64.0, weighted sum 107.0 | 69 of 79 windows, sum of the rows 69.0, weighted sum 118.0
CHANGED | create_dataset | labels at random times | probability | 64 of 79 windows, sum of the rows 64.0, weighted sum 125.6 | 69 of 79 windows, sum of the rows 69.0, weighted sum 131.7
CHANGED | create_dataset | labels on the samples of X | full_trajectory | 80 of 80 windows, sum of the rows 3920.0, weighted sum 295508.0 | 80 of 80 windows, sum of the rows 4000.0, weighted sum 302024.0
CHANGED | create_dataset | labels on the samples of X | majority_vote | 80 of 80 windows, sum of the rows 80.0, weighted sum 149.0 | 80 of 80 windows, sum of the rows 80.0, weighted sum 147.0
CHANGED | create_dataset | one label every 2 s | full_trajectory | 19 of 79 windows, sum of the rows 19.0, weighted sum 37.0 | 79 of 79 windows, sum of the rows 79.0, weighted sum 154.0
CHANGED | create_dataset | one label every 2 s | majority_vote | 19 of 79 windows, sum of the rows 19.0, weighted sum 37.0 | 79 of 79 windows, sum of the rows 79.0, weighted sum 154.0
CHANGED | create_dataset | one label every 2 s | probability | 19 of 79 windows, sum of the rows 19.0, weighted sum 37.0 | 79 of 79 windows, sum of the rows 79.0, weighted sum 154.0
"""
import json
import linecache
import logging
import math
import os
import re
import sys
import traceback
import warnings

import numpy as np

import neural_mi as nmi

N = 400
QUIET = dict(show_progress=False, verbose=False, seed=0)
WINDOW = ('mi', 'conditional_mi', 'interaction_information')
TIME = ('transfer_entropy', 'conditional_transfer_entropy', 'active_information_storage', 'predictive_information',
        'cross_predictive_information', 'mi_rate', 'instantaneous_exchange', 'directed_information_rate', 'custom_quantity')
WITH_PAIRS = ('mi', 'conditional_mi', 'transfer_entropy', 'conditional_transfer_entropy')
WITH_ZERO = ('mi_rate', 'instantaneous_exchange', 'directed_information_rate')
SIGNED = ('interaction_information',)
AXES = ('channel_x', 'channel_y', 'channel_source', 'channel_target')
DEFAULT_WINDOW = {'array': 2, 'continuous': 0.04, 'spikes': 0.5}


# ----------------------------------------------------------------------------------------------------------------------
# The calls
# ----------------------------------------------------------------------------------------------------------------------

def series(seed, independent=False, channels=1):
    """Three series with memory. Y follows X and W follows Y, unless ``independent``."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((N + 50, 3, channels))
    x, y, w = (np.zeros((N + 50, channels)) for _ in range(3))
    for t in range(1, N + 50):
        x[t] = 0.6 * x[t - 1] + e[t, 0]
        y[t] = 0.4 * y[t - 1] + (0.0 if independent else 0.7 * x[t - 1]) + e[t, 1]
        w[t] = 0.5 * w[t - 1] + (0.0 if independent else 0.3 * y[t - 1]) + e[t, 2]
    return x[50:], y[50:], w[50:]


def trains(seed, n_neurons=1):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(0, 20.0, 400)) for _ in range(n_neurons)]


def signals(kind, record, pairs):
    """The signals X, Y and W of one kind. ``pairs`` gives X three channels for a call with ``pairwise``."""
    x, y, w = series(1)
    if pairs:
        x = np.hstack([x, y, w])
    if kind == 'array':
        return {'x': x, 'y': y, 'w': w}
    if kind == 'continuous':
        return {name: nmi.Continuous(values, **record) for name, values in (('x', x), ('y', y), ('w', w))}
    return {name: nmi.Spikes(trains(seed, 3 if pairs and name == 'x' else 1), drop_empty_windows=False, duration=20.0, **record)
            for name, seed in (('x', 1), ('y', 2), ('w', 3))}


def arguments(fn, s, pairs):
    spec = {'A': [('x', -1)], 'B': [('y', 0)], 'C': [('y', -1)]}
    if pairs:
        return {'mi': ((s['x'],), {}), 'conditional_mi': ((s['x'],), {'given': s['w']}),
                'transfer_entropy': ((s['x'],), {}), 'conditional_transfer_entropy': ((s['x'],), {'given': s['w']})}[fn]
    return {'mi': ((s['x'], s['y']), {}),
            'conditional_mi': ((s['x'], s['y']), {'given': s['w']}),
            'interaction_information': ((s['x'], s['y'], s['w']), {}),
            'transfer_entropy': ((), {'source': s['x'], 'target': s['y']}),
            'conditional_transfer_entropy': ((), {'source': s['x'], 'target': s['y'], 'given': s['w']}),
            'active_information_storage': ((s['x'],), {}),
            'predictive_information': ((s['x'],), {}),
            'cross_predictive_information': ((), {'source': s['x'], 'target': s['y']}),
            'mi_rate': ((s['x'], s['y']), {'half_window_x': 1}),
            'instantaneous_exchange': ((s['x'], s['y']), {}),
            'directed_information_rate': ((), {'source': s['x'], 'target': s['y']}),
            'custom_quantity': (({'x': s['x'], 'y': s['y']}, spec), {})}[fn]


def run(fn, kind, record=None, **given):
    """One call with the Gaussian estimator unless the call names another one: the result, or the text of its refusal."""
    pairs = bool(given.get('pairwise'))
    args, kwargs = arguments(fn, signals(kind, record or {}, pairs), pairs)
    grid = given.get('sweep_grid') or {}
    if fn in WINDOW and 'window_size' not in given and 'window_size' not in grid:
        kwargs['window_size'] = DEFAULT_WINDOW[kind]
    if fn in TIME and fn != 'custom_quantity' and 'history_window' not in given:
        kwargs['history_window'] = 2
    if 'estimator' not in given and 'estimator' not in grid:
        kwargs['estimator'] = nmi.Estimator('gaussian')
    kwargs.update(given)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return getattr(nmi, fn)(*args, **kwargs, **QUIET)
        except Exception as e:                                                # a refusal is a value of a check
            return f"{type(e).__name__}: {' '.join(str(e).split())[:110]}"


# ----------------------------------------------------------------------------------------------------------------------
# What a call returns, in a form that two calls can be compared in
# ----------------------------------------------------------------------------------------------------------------------

def rows_of(result, cid):
    entry, repeats = result.details[cid], result.repeats[result.repeats['config_id'] == cid]
    trainings = entry.get('trainings')
    if 'train_eval_rows' in repeats.columns and repeats['train_eval_rows'].notna().any():
        return int(repeats['train_eval_rows'].max())
    if trainings is not None and 'train_eval_rows' in trainings.columns:
        return int(trainings['train_eval_rows'].max())
    return entry.get('n_samples')


def returned(result, cid):
    """The rows that a configuration read and every value of its rows of the dataframe."""
    table = result.dataframe[result.dataframe['config_id'] == cid]
    columns = [c for c in table.columns if c in AXES or c in ('estimate_mean', 'estimate_reverse_mean') or c.startswith('mi_')]
    values = sorted(tuple(float(v) if isinstance(v, (int, float, np.integer, np.floating)) else str(v) for v in (row[c] for c in columns))
                    for _, row in table.iterrows())
    return rows_of(result, cid), tuple(columns), tuple(values)


def by_values(result, keys):
    """{the values of the keys: what the configuration returned}, or the text of a refusal."""
    if isinstance(result, str):
        return result
    table = result.dataframe
    if not all(key in table.columns for key in keys):
        return {(): returned(result, int(table['config_id'].iloc[0]))}
    out = {}
    for cid in sorted(set(table['config_id'])):
        row = table[table['config_id'] == cid].iloc[0]
        out[tuple(row[key] for key in keys)] = returned(result, int(cid))
    return out


def alone(result):
    got = by_values(result, ('\0',))
    return got if isinstance(got, str) else got[()]


def same(a, b):
    """Whether two configurations returned the same rows and the same values. A column that one of the two tables
    lacks counts as empty, because a result of several configurations has the columns of all of them."""
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str)
    if a[0] != b[0] or len(a[2]) != len(b[2]):
        return False
    for p, q in zip(a[2], b[2]):
        left, right = dict(zip(a[1], p)), dict(zip(b[1], q))
        for column in set(left) | set(right):
            u, v = left.get(column, math.nan), right.get(column, math.nan)
            if isinstance(u, str) or isinstance(v, str):
                if u != v:
                    return False
            elif not np.isclose(u, v, rtol=1e-6, atol=1e-8, equal_nan=True):
                return False
    return True


def shown(value):
    if isinstance(value, str):
        return value
    estimates = [row[value[1].index('estimate_mean')] for row in value[2]]
    if len(estimates) == 1:
        return f"{value[0]} rows, {estimates[0]:.6f}"
    return f"{value[0]} rows, {len(estimates)} rows of the dataframe, their estimates sum to {np.nansum(estimates):.6f}"


# ----------------------------------------------------------------------------------------------------------------------
# The keys of a list, and the ways to write one value and a list of values
# ----------------------------------------------------------------------------------------------------------------------

def argument(name, **beside):
    return (lambda v: ({}, {**beside, name: v})), (lambda vs: ({}, {**beside, name: list(vs)}))


def grid_of(name, **beside):
    return lambda vs: ({}, {**beside, 'sweep_grid': {name: list(vs)}})


def keys():
    """(key, functions, kind of signal, two values, one value in a call, {form: a list in a call})."""
    one, many = argument('window_size')
    yield 'window_size', WINDOW, 'array', (2, 4), one, {'a list': many, 'a grid': grid_of('window_size')}
    one, many = argument('step_size', window_size=4)
    yield 'step_size', WINDOW, 'array', (1, 2), one, {'a list': many, 'a grid': grid_of('step_size', window_size=4)}
    one, many = argument('lag')
    yield 'lag', WITH_PAIRS, 'array', (0, 2), one, {'a list': many, 'a grid': grid_of('lag')}
    one, many = argument('history_window')
    yield 'history_window', tuple(f for f in TIME if f != 'custom_quantity'), 'array', (1, 3), one, {'a list': many}
    yield 'history_window', WITH_ZERO, 'array', (0, 2), one, {'a list': many}
    one, many = argument('future_window')
    yield 'future_window', ('active_information_storage', 'predictive_information', 'cross_predictive_information',
                            'transfer_entropy', 'conditional_transfer_entropy'), 'array', (1, 2), one, {'a list': many}
    one, many = argument('half_window_x')
    yield 'half_window_x', ('mi_rate',), 'array', (1, 2), one, {'a list': many}
    for name, kind, values in (('bin_size', 'spikes', (0.05, 0.1)), ('sample_rate', 'continuous', (100.0, 50.0))):
        yield name, WINDOW + TIME, kind, values, (lambda v, name=name: ({name: v}, {})), {
            'a grid': grid_of(name),
            'a grid beside the value of the record': (lambda vs, name=name: ({name: vs[0]}, {'sweep_grid': {name: list(vs)}}))}
    yield 'n_neighbors', WINDOW + TIME, 'array', (3, 5), (lambda v: ({}, {'estimator': nmi.Estimator('ksg', n_neighbors=v)})), {
        'a grid': grid_of('n_neighbors', estimator=nmi.Estimator('ksg'))}
    yield 'ridge_fraction', WINDOW + TIME, 'array', (1e-6, 1e-2), (lambda v: ({}, {'estimator': nmi.Estimator('gaussian', ridge_fraction=v)})), {
        'a grid': grid_of('ridge_fraction')}
    yield 'estimator', WINDOW + TIME, 'array', ('gaussian', 'ksg'), (lambda v: ({}, {'estimator': nmi.Estimator(v)})), {
        'a grid': grid_of('estimator')}


def modifiers(fn, key):
    """The arguments that a call can add to a list, by name."""
    yield 'no other argument', {}
    if key not in ('window_size', 'step_size', 'lag', 'history_window', 'future_window'):
        return
    yield 'n_repeats=2', {'n_repeats': 2}
    yield 'rigorous', {'rigorous': nmi.Rigorous(n_chunks=range(1, 3))}
    if fn in WITH_PAIRS:
        yield 'pairwise=True', {'pairwise': True}
    if fn in ('transfer_entropy', 'conditional_transfer_entropy'):
        yield 'both_directions=True', {'both_directions': True}
    if fn in TIME:
        yield 'stride=2', {'stride': 2}


def pairs_of_keys():
    """Two keys of one call: (functions, kind, the first key and its values, the second key and its values, how the call writes both)."""
    yield (('mi', 'conditional_mi'), ('window_size', (2, 4)), ('lag', (0, 2)),
           lambda a, b: {'window_size': a, 'lag': b}, lambda As, Bs: {'window_size': list(As), 'lag': list(Bs)})
    yield (('active_information_storage', 'predictive_information', 'cross_predictive_information', 'transfer_entropy',
            'conditional_transfer_entropy'), ('history_window', (1, 3)), ('future_window', (1, 2)),
           lambda a, b: {'history_window': a, 'future_window': b}, lambda As, Bs: {'history_window': list(As), 'future_window': list(Bs)})
    yield (('mi_rate',), ('history_window', (1, 3)), ('half_window_x', (1, 2)),
           lambda a, b: {'history_window': a, 'half_window_x': b}, lambda As, Bs: {'history_window': list(As), 'half_window_x': list(Bs)})
    yield (('transfer_entropy', 'conditional_transfer_entropy'), ('history_window', (1, 3)), ('lag', (0, 1)),
           lambda a, b: {'history_window': a, 'lag': b}, lambda As, Bs: {'history_window': list(As), 'lag': list(Bs)})
    yield (WINDOW, ('window_size', (2, 4)), ('estimator', ('gaussian', 'ksg')),
           lambda a, b: {'window_size': a, 'estimator': nmi.Estimator(b)}, lambda As, Bs: {'window_size': list(As), 'sweep_grid': {'estimator': list(Bs)}})
    yield (tuple(f for f in TIME if f != 'custom_quantity'), ('history_window', (1, 3)), ('n_neighbors', (3, 5)),
           lambda a, b: {'history_window': a, 'estimator': nmi.Estimator('ksg', n_neighbors=b)},
           lambda As, Bs: {'history_window': list(As), 'estimator': nmi.Estimator('ksg'), 'sweep_grid': {'n_neighbors': list(Bs)}})


# ----------------------------------------------------------------------------------------------------------------------
# The checks
# ----------------------------------------------------------------------------------------------------------------------

STEP_OF = (('F-42', lambda check, cell, text: (" bin_size " in cell or " sample_rate " in cell) and check != 'the record of a result'),
           ('F-47', lambda check, cell, text: check == 'the record of a result'),
           ('F-45', lambda check, cell, text: check == 'no value below zero'),
           ('F-48', lambda check, cell, text: (check == 'the view of a result' and 'values 0 and 2' in cell)
            or (' lag as ' in cell and 'pairwise=True' in cell and check in ('a list against separate calls', 'a list of one value'))),
           ('F-41', lambda check, cell, text: check == 'equalize_rows' and 'pairwise' in cell),
           ('F-78', lambda check, cell, text: check == 'a pair against the call of its two channels'),
           ('F-79', lambda check, cell, text: check == 'the null of a pair against the null of its two channels'),
           ('F-80', lambda check, cell, text: check == 'one description of each signal'),
           ('F-81', lambda check, cell, text: check in ('the value of a constant channel', 'the refusal of a direct call')),
           ('F-82', lambda check, cell, text: check == 'the mean of a signal far from zero'),
           ('F-83', lambda check, cell, text: check in ('the level zero of a precision sweep', 'a scheduler by its class',
                                                        'the decoders of the best epoch', 'the ceiling of an estimator',
                                                        'blocks without room', 'rows that share samples',
                                                        'the error of a call that stops')))


class Checks:
    def __init__(self):
        self.counts, self.fails, self.record = {}, [], {}

    def __call__(self, check, cell, ok, text):
        count = self.counts.setdefault(check, [0, 0])
        count[0] += 1
        if not ok:
            count[1] += 1
            step = next((name for name, test in STEP_OF if test(check, cell, text)), 'in no step')
            self.fails.append((step, f"{check} | {cell} | {text}"))


def lists(check):
    for key, functions, kind, (a, b), one, forms in keys():
        for fn in functions:
            for modifier, extra in modifiers(fn, key):
                if extra.get('pairwise') and key == 'window_size' and fn in ('transfer_entropy', 'conditional_transfer_entropy'):
                    continue
                single = {}
                for value in (a, b):
                    record, given = one(value)
                    single[value] = alone(run(fn, kind, record, **given, **extra))
                    check.record[f"{fn} | {key}={value} | {modifier}"] = shown(single[value])
                for form, many in forms.items():
                    cell = f"{fn}, {key} as {form}, values {a} and {b}, {modifier}"
                    record, given = many((a, b))
                    both = run(fn, kind, record, **given, **extra)
                    got = by_values(both, (key,))
                    check.record[f"{fn} | {key} as {form} | {modifier}"] = got if isinstance(got, str) else {str(k[0]): shown(v) for k, v in got.items()}
                    # Each configuration of a list computes what a separate call with its value computes.
                    if isinstance(got, str):
                        check('a list against separate calls', cell, all(isinstance(single[v], str) for v in (a, b)),
                              f"the list: {got} | alone: {shown(single[a])} and {shown(single[b])}")
                    else:
                        ok = set(got) == {(a,), (b,)} and all(same(got[(v,)], single[v]) for v in (a, b))
                        check('a list against separate calls', cell, ok,
                              f"the list: {' and '.join(shown(got.get((v,), 'no such configuration')) for v in (a, b))} | alone: {shown(single[a])} and {shown(single[b])}")
                    # The order of a list changes nothing.
                    record, given = many((b, a))
                    turned = run(fn, kind, record, **given, **extra)
                    back = by_values(turned, (key,))
                    if isinstance(got, str) or isinstance(back, str):
                        check('the order of a list', cell, isinstance(got, str) and isinstance(back, str),
                              f"{a}, {b}: {got if isinstance(got, str) else 'it runs'} | {b}, {a}: {back if isinstance(back, str) else 'it runs'}")
                    else:
                        check('the order of a list', cell, set(got) == set(back) and all(same(got[v], back[v]) for v in got),
                              f"{a}, {b}: {[shown(got[v]) for v in sorted(got, key=str)]} | {b}, {a}: {[shown(back[v]) for v in sorted(back, key=str)]}")
                        check('the view of a result', cell, both.view == turned.view,
                              f"{a}, {b}: figure {both.view.get('figure')!r}, summary {both.view.get('summary')!r}, quantity {both.view['quantity']['name']!r} | "
                              f"{b}, {a}: figure {turned.view.get('figure')!r}, summary {turned.view.get('summary')!r}, quantity {turned.view['quantity']['name']!r}")
                        # The record of a result holds no value of one configuration for a key that the call varies.
                        first = both.settings.get(key, '<no key>')
                        check('the record of a result', cell, first == '<no key>' or isinstance(first, (list, tuple)), f"settings[{key!r}] is {first!r}")
                    # A list of one value is the call with that value.
                    record, given = many((a,))
                    got_one = by_values(run(fn, kind, record, **given, **extra), (key,))
                    value = got_one if isinstance(got_one, str) else next(iter(got_one.values()))
                    check('a list of one value', cell, same(value, single[a]), f"the list of one: {shown(value)} | alone: {shown(single[a])}")
                    # equalize_rows gives every value of a list the rows of the value with the fewest.
                    if modifier in ('no other argument', 'pairwise=True') and key in ('window_size', 'lag', 'history_window', 'future_window', 'bin_size'):
                        record, given = many((a, b))
                        cut = by_values(run(fn, kind, record, **given, **extra, equalize_rows=True), (key,))
                        if not isinstance(cut, str) and not isinstance(got, str):
                            rows = sorted(v[0] for v in cut.values())
                            fewest = min(v[0] for v in got.values())
                            check('equalize_rows', cell, rows[0] == rows[-1] == fewest and all(len(cut[k][2]) == len(got[k][2]) for k in got if k in cut),
                                  f"the rows without it: {sorted(v[0] for v in got.values())} | with it: {rows} | rows of the dataframe: {[len(v[2]) for v in got.values()]} and {[len(v[2]) for v in cut.values()]}")


def two_keys(check):
    for functions, (first, As), (second, Bs), one, many in pairs_of_keys():
        for fn in functions:
            cell = f"{fn}, {first} {list(As)} with {second} {list(Bs)}"
            got = by_values(run(fn, 'array', **many(As, Bs)), (first, second))
            single = {(a, b): alone(run(fn, 'array', **one(a, b))) for a in As for b in Bs}
            check.record[f"{fn} | {first} with {second}"] = got if isinstance(got, str) else {str(k): shown(v) for k, v in got.items()}
            if isinstance(got, str):
                check('two keys against separate calls', cell, all(isinstance(v, str) for v in single.values()), f"the call: {got} | alone: {[shown(v) for v in single.values()]}")
            else:
                wrong = [k for k in single if k not in got or not same(got[k], single[k])]
                check('two keys against separate calls', cell, not wrong and len(got) == len(single),
                      f"{len(got)} configurations for {len(single)} | differ at {wrong[:2]}: {[shown(got.get(k, 'no such configuration')) for k in wrong[:2]]} | alone: {[shown(single[k]) for k in wrong[:2]]}")


def signs(check):
    for fn in WINDOW + TIME:
        for name in ('ksg', 'gaussian'):
            args, kwargs = arguments(fn, dict(zip('xyw', series(70, independent=True))), False)
            kwargs.update({'window_size': 1} if fn in WINDOW else {} if fn == 'custom_quantity' else {'history_window': 1})
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                out = getattr(nmi, fn)(*args, estimator=nmi.Estimator(name), **kwargs, **QUIET)
            value = float(out.dataframe['estimate_mean'].iloc[0])
            check.record[f"{fn} | independent series | '{name}'"] = f"{value:.6f}"
            if fn not in SIGNED:
                check('no value below zero', f"{fn} with '{name}' on independent series", value >= 0, f"estimate {value:.6f}")


def pairs(check):
    """Each pair of a call with ``pairwise`` against the call of its two channels as two signals. The recording
    is read on one clock and with a pause of 201 sample periods, so that a pair also has rows that read a missing
    sample. Every call runs without a lag and with one."""
    x, y, w = series(1)
    stacked, third = np.hstack([x, y, w]), series(2)[0]
    clocks = {'on one clock': np.arange(N) / 50.0,
              'with a pause': np.concatenate([np.arange(N // 2), np.arange(N // 2) + N]) / 50.0}
    for clock, t in clocks.items():
        def record(values):
            return nmi.Continuous(values, timestamps=t)
        for fn in WITH_PAIRS:
            own = {'window_size': 0.04} if fn in WINDOW else {'history_window': 2}
            first, second = ('channel_x', 'channel_y') if fn in WINDOW else ('channel_source', 'channel_target')
            for name in ('gaussian', 'ksg'):
                for lag in (0, 0.04 if fn in WINDOW else 1):
                    settings = {**own, 'lag': lag, 'estimator': nmi.Estimator(name), **QUIET}
                    if fn.startswith('conditional'):
                        settings['given'] = record(third)
                    cell = f"{fn}, a recording {clock}, lag={lag}, '{name}'"

                    def of_two(i, j):
                        a, b = record(stacked[:, [i]]), record(stacked[:, [j]])
                        try:
                            out = getattr(nmi, fn)(a, b, **settings) if fn in WINDOW else getattr(nmi, fn)(source=a, target=b, **settings)
                        except Exception as e:                                # a refusal is a value of a check
                            return f"{type(e).__name__}: {' '.join(str(e).split())[:110]}"
                        return rows_of(out, 0), float(out.dataframe['estimate_mean'].iloc[0])

                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        try:
                            whole = getattr(nmi, fn)(record(stacked), pairwise=True, **settings)
                        except Exception as e:                                # a refusal is a value of a check
                            whole = f"{type(e).__name__}: {' '.join(str(e).split())[:110]}"
                        if isinstance(whole, str):
                            alone_ = of_two(0, 1)
                            check.record[f"pairs | {cell}"] = whole
                            check('a pair against the call of its two channels', cell, isinstance(alone_, str), f"the pairs: {whole} | channels 0 and 1 alone: {alone_}")
                            continue
                        got = {(int(row[first]), int(row[second])): (rows_of(whole, 0), float(row['estimate_mean']))
                               for _, row in whole.dataframe.iterrows()}
                        alone_ = {pair: of_two(*pair) for pair in got}
                    check.record[f"pairs | {cell}"] = {f"{i},{j}": f"{rows} rows, {value:.6f}" for (i, j), (rows, value) in sorted(got.items())}
                    wrong = [pair for pair in sorted(got) if isinstance(alone_[pair], str) or got[pair][0] != alone_[pair][0]
                             or not np.isclose(got[pair][1], alone_[pair][1], rtol=1e-6, atol=1e-8, equal_nan=True)]
                    check('a pair against the call of its two channels', cell, not wrong,
                          f"{len(wrong)} of {len(got)} pairs differ, the first at {wrong[:1]}: the pair {[got[p] for p in wrong[:1]]} | its two channels {[alone_[p] for p in wrong[:1]]}")


def nulls(check):
    """The permutation test of each pair of a call with ``pairwise`` on two signals against the test of the call of
    its two channels as two signals. Both calls draw the moves of their trials from the seed of the call. The two
    recordings are read on one clock and with a pause of 201 sample periods. Every call runs with each shuffle."""
    x, y, _ = series(1)
    first_signal, second_signal, third = np.hstack([x, series(2)[2]]), np.hstack([series(3)[2], y]), series(2)[0]
    clocks = {'on one clock': np.arange(N) / 50.0,
              'with a pause': np.concatenate([np.arange(N // 2), np.arange(N // 2) + N]) / 50.0}

    def null_of(result, pair=None):
        """The p-value, the values of the trials and their measured values, of one pair or of a call without pairs."""
        table = result.dataframe
        if pair is not None:
            first, second = [c for c in table.columns if c in AXES]
            table = table[(table[first] == pair[0]) & (table[second] == pair[1])]
        entry = result.details[int(table['config_id'].iloc[0])]
        trials, measured = entry['null_distribution'], entry['null_distribution_raw']
        if pair is not None:
            trials, measured = trials[pair], measured[pair]
        return float(table['p_value'].iloc[0]), [float(v) for v in trials], [float(v) for v in measured]

    def close(a, b):
        return (not isinstance(a, str) and not isinstance(b, str) and len(a[1]) == len(b[1])
                and all(np.allclose(u, v, rtol=1e-6, atol=1e-8, equal_nan=True) for u, v in zip(a, b)))

    def said(null):
        return null if isinstance(null, str) else f"p_value {null[0]:.4f}, trials {[round(v, 6) for v in null[1]]}"

    for clock, t in clocks.items():
        def record(values):
            return nmi.Continuous(values, timestamps=t)
        for fn in WITH_PAIRS:
            own = {'window_size': 0.04} if fn in WINDOW else {'history_window': 2}
            names = ('x', 'y') if fn in WINDOW else ('source', 'target')
            for name in ('gaussian', 'ksg'):
                for method in ('circular', 'block'):
                    test = nmi.Permutation(n_permutations=3, shuffle_method=method, warn_permutations_below=1)
                    settings = {**own, 'estimator': nmi.Estimator(name), 'permutation': test, **QUIET}
                    if fn.startswith('conditional'):
                        settings['given'] = record(third)
                    cell = f"{fn}, two recordings {clock}, '{method}', '{name}'"

                    def of_two(i, j):
                        two = {names[0]: record(first_signal[:, [i]]), names[1]: record(second_signal[:, [j]])}
                        try:
                            return null_of(getattr(nmi, fn)(**two, **settings))
                        except Exception as e:                                # a refusal is a value of a check
                            return f"{type(e).__name__}: {' '.join(str(e).split())[:110]}"

                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        try:
                            whole = getattr(nmi, fn)(**{names[0]: record(first_signal), names[1]: record(second_signal)},
                                                     pairwise=True, **settings)
                            got = {(i, j): null_of(whole, (i, j)) for i in range(2) for j in range(2)}
                        except Exception as e:                                # a refusal is a value of a check
                            got = {(i, j): f"{type(e).__name__}: {' '.join(str(e).split())[:110]}" for i in range(2) for j in range(2)}
                        alone_ = {pair: of_two(*pair) for pair in got}
                    check.record[f"nulls | {cell}"] = {f"{i},{j}": said(null) for (i, j), null in sorted(got.items())}
                    wrong = [pair for pair in sorted(got) if not (close(got[pair], alone_[pair]) or
                                                                 (isinstance(got[pair], str) and isinstance(alone_[pair], str)))]
                    check('the null of a pair against the null of its two channels', cell, not wrong,
                          f"{len(wrong)} of {len(got)} pairs differ, the first at {wrong[:1]}: the pair {[said(got[p]) for p in wrong[:1]]} | its two channels {[said(alone_[p]) for p in wrong[:1]]}")


def said(fn, *args, **kwargs):
    """The warnings, the lines of the log and the refusal of one call, each as one line."""
    logger, lines = logging.getLogger('neural_mi'), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(' '.join(record.getMessage().split()))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                getattr(nmi, fn)(*args, **kwargs)
            except Exception as e:                                            # a refusal is a message of the call
                lines.append(' '.join(str(e).split()))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return [' '.join(str(w.message).split()) for w in caught] + lines


def described_twice(text):
    """Whether one message repeats a sentence that names a signal or lists one signal twice: in a list of names, as in
    "`x`, `given` and `x`", in two parts "`x`: " of the line of the data check or in two counts "`x` has ..."."""
    sentences = [sentence for sentence in re.split(r"(?<=[.]) ", text) if re.search(r"`\w+`", sentence)]
    lists = [re.findall(r"`\w+`", found) for found in re.findall(r"`\w+`(?:, `\w+`)* and `\w+`", text)]
    lists += [re.findall(r"(`\w+`): ", text), re.findall(r"(`\w+`) has \d+", text)]
    return len(sentences) != len(set(sentences)) or any(len(names) != len(set(names)) for names in lists)


def descriptions(check):
    """The messages of each call with ``pairwise`` on one recording. The recording is read on one clock and with a
    pause of 201 sample periods, without a lag and with one. Under a lag the pairs read the recording as X and, the
    lag later, as Y. No message describes the recording twice."""
    x, y, w = series(1)
    stacked, third = np.hstack([x, y, w]), series(2)[0]
    clocks = {'on one clock': np.arange(N) / 50.0,
              'with a pause': np.concatenate([np.arange(N // 2), np.arange(N // 2) + N]) / 50.0}
    for clock, t in clocks.items():
        for fn in WITH_PAIRS:
            own = {'window_size': 0.04} if fn in WINDOW else {'history_window': 2}
            for name in ('gaussian', 'ksg'):
                for lag in (0, 0.04 if fn in WINDOW else 1):
                    settings = {**own, 'lag': lag, 'estimator': nmi.Estimator(name), 'show_progress': False, 'seed': 0}
                    if fn.startswith('conditional'):
                        settings['given'] = nmi.Continuous(third, timestamps=t)
                    texts = said(fn, nmi.Continuous(stacked, timestamps=t), pairwise=True, **settings)
                    twice = [text for text in texts if described_twice(text)]
                    check('one description of each signal', f"{fn}, a recording {clock}, lag={lag}, '{name}'",
                          not twice, f"{len(twice)} of {len(texts)} messages describe a signal twice, the first: "
                                     f"{[text[:200] for text in twice[:1]]}")


def outcome(call):
    """What one call returns or the text of its refusal, and its warnings in the order of their texts."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            value = call()
            value = f"returns {value:.6f}" if isinstance(value, float) else alone(value)
        except Exception as e:                                                # a refusal is a value of a check
            value = f"{type(e).__name__}: {' '.join(str(e).split())}"
    return value, sorted(' '.join(str(w.message).split()) for w in caught)


def constants(check):
    """The estimate and the warnings of a call on a signal with a channel of one value, for the values 0.1, 0.3 and
    0.7 against the value 5. In 64 bits the mean of 400 values of 0.1 is not 0.1, so the arithmetic gives such a
    channel a standard deviation above zero. The mean of 400 values of 5 is 5. The channel lies alone, beside a
    channel of the scale 1 and beside a channel of the scale 1e-9. Y follows the other channel of X."""
    rng = np.random.default_rng(5)
    drive, noise = rng.standard_normal((N, 1)), rng.standard_normal((N, 1))
    places = {'alone': None, 'beside a channel of the scale 1': 1.0, 'beside a channel of the scale 1e-9': 1e-9}
    transforms = {'no transform': None, "channel_transform='std'": nmi.Preprocessing(channel_transform='std'),
                  "channel_transform='zca'": nmi.Preprocessing(channel_transform='zca'),
                  "channel_transform='pca'": nmi.Preprocessing(channel_transform='pca'),
                  "channel_transform='copula'": nmi.Preprocessing(channel_transform='copula'),
                  "time_transform='ar'": nmi.Preprocessing(time_transform='ar')}
    routes = {'mi on rows as given': ('mi', {}, drive + noise), 'mi with window_size=2': ('mi', {'window_size': 2}, drive + noise),
              'transfer_entropy with history_window=2': ('transfer_entropy', {'history_window': 2}, np.roll(drive, 1, axis=0) + noise)}
    for route, (fn, own, y) in routes.items():
        for transform, preprocessing in transforms.items():
            for name in ('gaussian', 'ksg'):
                for place, scale in places.items():
                    cell, got = f"{route}, {transform}, '{name}', the channel {place}", {}
                    for value in (5.0, 0.1, 0.3, 0.7):
                        channel = np.full((N, 1), value)
                        x = channel if scale is None else np.hstack([channel, scale * drive])
                        signals_of_the_call = ((x, y), {}) if fn == 'mi' else ((), {'source': x, 'target': y})
                        settings = {**own, 'preprocessing': preprocessing, 'estimator': nmi.Estimator(name), **QUIET}
                        got[value] = outcome(lambda: getattr(nmi, fn)(*signals_of_the_call[0], **signals_of_the_call[1], **settings))
                        check.record[f"a channel of one value | {cell} | the value {value:g}"] = (
                            f"{shown(got[value][0])} | {len(got[value][1])} warnings")
                    for value in (0.1, 0.3, 0.7):
                        (a, said_a), (b, said_b) = got[value], got[5.0]
                        agree = a == b if isinstance(a, str) or isinstance(b, str) else same(a, b)
                        differs = next((text for text in said_a + said_b if (text in said_a) != (text in said_b)), '')
                        check('the value of a constant channel', f"{cell}, the value {value:g}", agree and said_a == said_b,
                              f"the value {value:g}: {shown(a)[:70]}, the value 5: {shown(b)[:70]}, "
                              f"a warning of one of the two calls only: {differs[:110]!r}")


def refusals(check):
    """The refusal of a direct call of an estimator without a network against the refusal of the call of the library
    on the same rows. One value of one argument is NaN, infinite or minus infinite. The call of the library names
    the third signal `given`, and the direct call names it `z`."""
    from neural_mi import estimators
    rng = np.random.default_rng(7)
    clean = {name: rng.standard_normal((N, 2)) for name in ('x', 'y', 'z')}
    calls = {'ksg_mi': ('mi', 'ksg', ('x', 'y')), 'ksg_cmi': ('conditional_mi', 'ksg', ('x', 'y', 'z')),
             'gaussian_mi': ('mi', 'gaussian', ('x', 'y')), 'gaussian_cmi': ('conditional_mi', 'gaussian', ('x', 'y', 'z'))}
    for direct, (fn, name, names) in calls.items():
        for bad in names:
            for value in (np.nan, np.inf, -np.inf):
                rows = {k: clean[k].copy() for k in names}
                rows[bad][7, 1] = value
                third = {'given': rows['z']} if 'z' in names else {}
                alone_, _ = outcome(lambda: getattr(estimators, direct)(*(rows[k] for k in names)))
                called, _ = outcome(lambda: getattr(nmi, fn)(rows['x'], rows['y'], **third, estimator=nmi.Estimator(name), **QUIET))
                alone_, called = (v if isinstance(v, str) else 'returns a result' for v in (alone_, called))
                cell = f"{direct}, {value} in `{bad}`"
                check.record[f"the refusal of a direct call | {cell}"] = alone_[:150]
                check('the refusal of a direct call', cell, alone_ == called.replace('`given`', '`z`') and 'ValueError' in alone_,
                      f"the direct call: {alone_[:110]} | the call of the library: {called[:110]}")


def far_from_zero(check):
    """The estimate and the warnings of a call under a channel transform on signals far from zero, against the call
    on the same signals with the mean of each channel subtracted before the call. Each signal is 1e-3 times a
    series plus a number of the size 1e6, in 64 bits. Floats of 32 bits are at least 0.0625 apart there, so the rows
    of 32 bits keep the variation of a signal only when the transform reads the signal in 64 bits. A warning counts
    without its numbers."""
    x, y, w = series(1)
    far = {'x': 1e6 + 1e-3 * x, 'y': -2e6 + 1e-3 * y, 'w': 3e6 + 1e-3 * w}
    centred = {name: values - values.mean(axis=0) for name, values in far.items()}
    forms = {'arrays of 64 bits': lambda values: values,
             'records with sample_rate=1': lambda values: nmi.Continuous(values, sample_rate=1.0)}
    for fn in WINDOW + TIME:
        own = {'window_size': 2} if fn in WINDOW else {} if fn == 'custom_quantity' else {'history_window': 2}
        for form, make in forms.items():
            for transform in ('std', 'zca', 'pca', 'copula'):
                for name in ('gaussian', 'ksg'):
                    cell, got = f"{fn}, {form}, channel_transform='{transform}', '{name}'", []
                    for values in (far, centred):
                        args, kwargs = arguments(fn, {key: make(value) for key, value in values.items()}, False)
                        settings = {**kwargs, **own, 'preprocessing': nmi.Preprocessing(channel_transform=transform),
                                    'estimator': nmi.Estimator(name), **QUIET}
                        value, texts = outcome(lambda: getattr(nmi, fn)(*args, **settings))
                        got.append((value, sorted(re.sub(r"-?\d[\d.e+-]*", "#", text) for text in texts)))
                    (a, said_a), (b, said_b) = got
                    check.record[f"signals far from zero | {cell}"] = f"{shown(a)} | {len(said_a)} warnings"
                    agree = a == b if isinstance(a, str) or isinstance(b, str) else same(a, b)
                    differs = next((text for text in said_a + said_b if (text in said_a) != (text in said_b)), '')
                    check('the mean of a signal far from zero', cell, agree and said_a == said_b,
                          f"far from zero: {shown(a)[:70]}, the mean subtracted before the call: {shown(b)[:70]}, "
                          f"a warning of one of the two calls only: {differs[:110]!r}")


def trainings(check):
    """Calls that train a small network, each against a second value that the pages say is the same. Two trainings
    with one seed on one machine do the same arithmetic, so their values can be compared.

    The value at the level 0 of coding_precision() is the estimate that the call reports, for each
    Evaluation(peak_fraction=...). A scheduler given as its class gives the estimate of its name with the same
    arguments. The reconstruction loss of a call is the one of the call that ends at its best epoch. A blocked split
    whose blocks have no room returns an estimate and warns about the rows as a random split does. A random split and
    a blocked split without a gap warn about rows that share samples for the same windows. A call warns about the
    ceiling of its values when its estimator is InfoNCE. A call with another estimator names the threshold of these
    warnings as a setting without effect."""
    from torch.optim import lr_scheduler
    rng = np.random.default_rng(11)
    x = rng.standard_normal((N, 2))
    y = x + 0.5 * rng.standard_normal((N, 2))
    small = dict(embedding_dim=4, hidden_dim=16, n_layers=1)

    def called(fn, *signals_of_the_call, **settings):
        """The result of a call, or the text of its refusal, and the texts of its warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                value = getattr(nmi, fn)(*signals_of_the_call, **settings, **QUIET)
            except Exception as e:                                            # a refusal is a value of a check
                value = f"{type(e).__name__}: {' '.join(str(e).split())[:110]}"
        return value, [' '.join(str(w.message).split()) for w in caught]

    def estimate(value):
        return value if isinstance(value, str) else float(value.dataframe['estimate_mean'].iloc[0])

    def agree(a, b):
        return not isinstance(a, str) and not isinstance(b, str) and bool(np.isclose(a, b, rtol=1e-6, atol=1e-8))

    for estimator in ('infonce', 'smile'):
        for peak_fraction in (1.0, 0.8, 0.5):
            for method in ('rounding', 'noise'):
                for signal in ('x', 'y', 'both'):
                    result, _ = called('coding_precision', x, y, corruption_levels=[0.5], corrupted_signal=signal,
                                       corruption_method=method, **({'n_noise_draws': 2} if method == 'noise' else {}),
                                       estimator=nmi.Estimator(estimator), model=nmi.Model(**small),
                                       training=nmi.Training(max_epochs=20),
                                       evaluation=nmi.Evaluation(peak_fraction=peak_fraction))
                    cell = f"coding_precision, '{estimator}', peak_fraction={peak_fraction}, '{method}', corrupted_signal='{signal}'"
                    at_zero, reported = ((result, result) if isinstance(result, str)
                                         else (estimate(result), float(result.details[0]['baseline_mi'])))
                    check.record[f"trainings | {cell}"] = f"the level 0: {at_zero}, the estimate: {reported}"
                    check('the level zero of a precision sweep', cell, agree(at_zero, reported),
                          f"the value at the level 0: {at_zero} | the reported estimate: {reported}")

    epochs = 40
    classes = {'plateau': (lr_scheduler.ReduceLROnPlateau, {}, ({}, {'factor': 0.5, 'patience': 2})),
               'step': (lr_scheduler.StepLR, {'step_size': epochs // 3}, ({}, {'gamma': 0.5})),
               'cosine': (lr_scheduler.CosineAnnealingLR, {'T_max': epochs}, ({}, {'eta_min': 1e-4}))}
    for name, (cls, set_by_the_library, given) in classes.items():
        for params in given:
            for estimator in ('infonce', 'smile'):
                values = {}
                for form, scheduler, arguments_of_it in (('name', name, params), ('class', cls, {**set_by_the_library, **params})):
                    training = nmi.Training(max_epochs=epochs, scheduler=scheduler,
                                            **({'scheduler_params': arguments_of_it} if arguments_of_it else {}))
                    result, _ = called('mi', x, y, estimator=nmi.Estimator(estimator), model=nmi.Model(**small), training=training)
                    values[form] = estimate(result)
                cell = f"mi, '{estimator}', scheduler='{name}' and {cls.__name__}, arguments {params}"
                check.record[f"trainings | {cell}"] = str(values)
                check('a scheduler by its class', cell, agree(values['name'], values['class']),
                      f"the name: {values['name']} | the class: {values['class']}")

    peak = dict(epoch_selection_method='peak', curve_smoothing_sigma=0.0, curve_median_window=1)
    for estimator in ('infonce', 'smile'):
        for weight in (0.1, 1.0):
            for variational in (False, True):
                def reconstructed(n):
                    result, _ = called('mi', x, y, estimator=nmi.Estimator(estimator), evaluation=nmi.Evaluation(**peak),
                                       model=nmi.Model(**small, use_decoder=True, reconstruction_weight=weight, use_variational=variational),
                                       training=nmi.Training(max_epochs=n, patience=n, learning_rate=1e-2))
                    row = result.repeats.iloc[0]
                    return int(row['best_epoch']), float(row['decoder_recon_loss'])
                best, loss = reconstructed(60)
                last, ends_there = reconstructed(best + 1)
                cell = f"mi, '{estimator}', reconstruction_weight={weight}, use_variational={variational}"
                check.record[f"trainings | {cell}"] = f"best epoch {best} of 60, loss {loss}"
                check('the decoders of the best epoch', cell, last == best and agree(loss, ends_there),
                      f"60 epochs with the best epoch {best}: {loss} | {best + 1} epochs with the best epoch {last}: {ends_there}")

    wide = np.random.default_rng(12)
    a, given = wide.standard_normal((N, 2)), wide.standard_normal((N, 1))
    b = a + 0.3 * wide.standard_normal((N, 2))
    ladder = dict(rigorous=nmi.Rigorous(n_chunks=[1, 2], min_fit_points=2))
    low = dict(training=nmi.Training(max_epochs=40, learning_rate=5e-3), evaluation=nmi.Evaluation(warn_ceiling_fraction_above=0.01))
    calls = {'mi': ('mi', (a, b), {}), 'mi, rigorous': ('mi', (a, b), ladder),
             'conditional_mi, rigorous': ('conditional_mi', (a, b), {'given': given, **ladder}),
             'coding_precision': ('coding_precision', (a, b), {'corruption_levels': [0.5]}),
             'dimensionality': ('dimensionality', (a, b), dict(embedding_dims=[1, 2], reference_dim=3, n_restarts=1))}
    for name, (fn, signals_of_it, more) in calls.items():
        for estimator in ('infonce', 'smile', 'tuba', 'nwj'):
            model = nmi.Model(**{key: value for key, value in small.items() if fn != 'dimensionality' or key != 'embedding_dim'})
            value, texts = called(fn, *signals_of_it, estimator=nmi.Estimator(estimator), model=model, **more, **low)
            without_effect = [text for text in texts if 'have no effect' in text and 'warn_ceiling_fraction_above' in text]
            about = [text for text in texts if 'ceiling' in re.sub(r'Evaluation\(\w*ceiling\w*', '', text)]
            has_it = estimator == 'infonce'
            cell = f"{name}, '{estimator}', warn_ceiling_fraction_above=0.01"
            check.record[f"trainings | {cell}"] = (f"{value if isinstance(value, str) else 'returns'}, {len(about)} warnings about a "
                                                   f"ceiling, {len(without_effect)} about a threshold without effect")
            check('the ceiling of an estimator', cell, not isinstance(value, str) and bool(about) == has_it
                  and bool(without_effect) != has_it,
                  f"warnings about a ceiling: {[text[:70] for text in about][:3]} | the threshold has no effect: {bool(without_effect)}")

    def about_the_rows(texts):
        """The warnings about rows that share samples, without the words that name the split."""
        words = ("Split(split_method='random') draws", "The random split of this call draws",
                 " Split(split_method='blocked') holds out contiguous blocks with a gap around each.")
        said_ = [text for text in texts if 'share samples' in text]
        for word in words:
            said_ = [text.replace(word, '') for text in said_]
        return said_

    for window in (1, 5, 10):
        for step in (5, 10, 20):
            for moves in (True, False):
                settings = dict(window_size=window, step_size=step, model=nmi.Model(**small))
                training = nmi.Training(max_epochs=1, use_random_window_offset=moves)
                cell = f"mi, window_size={window}, step_size={step}, use_random_window_offset={moves}"
                random, of_random = called('mi', np.tile(x, (2, 1)), np.tile(y, (2, 1)), training=training,
                                           split=nmi.Split(split_method='random', train_fraction=0.2), **settings)
                crowded, of_crowded = called('mi', np.tile(x, (2, 1)), np.tile(y, (2, 1)), training=training,
                                             split=nmi.Split(train_fraction=0.2, n_test_blocks=N), **settings)
                blocked, of_blocked = called('mi', np.tile(x, (2, 1)), np.tile(y, (2, 1)), training=training,
                                             split=nmi.Split(train_fraction=0.2, split_gap_fraction=0.0), **settings)
                check.record[f"trainings | {cell}"] = {name: f"{estimate(value)}, {len(about_the_rows(texts))} warnings about the rows"
                                                       for name, value, texts in (('random', random, of_random), ('without room', crowded, of_crowded),
                                                                                  ('without a gap', blocked, of_blocked))}
                check('blocks without room', cell, not isinstance(random, str) and not isinstance(crowded, str)
                      and about_the_rows(of_random) == about_the_rows(of_crowded),
                      f"a random split: {estimate(random)}, {about_the_rows(of_random)[:1]} | blocks without room: {estimate(crowded)}, "
                      f"{about_the_rows(of_crowded)[:1]}")
                check('rows that share samples', cell, bool(about_the_rows(of_random)) == bool(about_the_rows(of_blocked)),
                      f"a random split: {about_the_rows(of_random)[:1]} | a blocked split without a gap: {about_the_rows(of_blocked)[:1]}")


def stops(check):
    """Calls on 1, 3 and 15 rows. Each returns a result or stops with an error that the library raises itself. An
    error of numpy or of torch names no setting of the call and gives no reason in the words of the library. The
    calls with a network split the rows at random and in blocks, with a share of training rows of 0.05 and of 0.9."""
    home = os.path.dirname(os.path.abspath(nmi.__file__))
    network = dict(model=nmi.Model(hidden_dim=8, n_layers=1), training=nmi.Training(max_epochs=1))
    splits = [(f"'infonce', '{method}', train_fraction={share}",
               dict(estimator=nmi.Estimator('infonce'), split=nmi.Split(split_method=method, train_fraction=share), **network))
              for method in ('blocked', 'random') for share in (0.05, 0.9)]
    without = [(f"'{name}'", dict(estimator=nmi.Estimator(name))) for name in ('gaussian', 'ksg')]
    for n in (1, 3, 15):
        x, y, w = (values[:n] for values in series(1))
        calls = {fn: (*arguments(fn, {'x': x, 'y': y, 'w': w}, False), splits + without) for fn in WINDOW + TIME}
        calls['coding_precision'] = ((x, y), {'corruption_levels': [0.5]}, splits)
        calls['dimensionality'] = ((x, y), dict(embedding_dims=[1], reference_dim=2, n_restarts=1), splits)
        for fn, (args, kwargs, ways) in calls.items():
            own = {'history_window': 1} if fn in TIME and fn != 'custom_quantity' else {}
            for name, settings in ways:
                own_error, said_ = True, 'returns a result'
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    try:
                        getattr(nmi, fn)(*args, **{**kwargs, **own}, **settings, **QUIET, device='cpu')
                    except Exception as e:                                    # a refusal is a value of a check
                        last = traceback.extract_tb(e.__traceback__)[-1]
                        own_error = (last.filename.startswith(home) and
                                     linecache.getline(last.filename, last.lineno).strip().startswith('raise'))
                        said_ = f"{type(e).__name__}: {' '.join(str(e).split())[:110]}"
                cell = f"{fn}, {n} {'row' if n == 1 else 'rows'}, {name}"
                check.record[f"few rows | {cell}"] = said_
                check('the error of a call that stops', cell, own_error, said_)


def labels(check):
    """Calls on kinds of data that the checks above do not have. They go into the record only."""
    rng = np.random.default_rng(3)
    n, rate = 4000, 100.0
    t = np.arange(n) / rate + rng.normal(0, 0.0002, n)
    x = nmi.Continuous(rng.standard_normal((n, 1)), timestamps=t)
    stamps = {'labels on the samples of X': t,
              'labels on a clock 0.3 periods late': t + 0.003,
              'one label every 2 s': np.arange(20) * 2.0 + 0.15,
              'labels at random times': np.sort(rng.uniform(0, n / rate, 130))}
    for name, at in stamps.items():
        values = rng.integers(0, 3, len(at))
        for encoding in ('majority_vote', 'probability', 'full_trajectory'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    built = nmi.data.create_dataset(x, nmi.Categorical(values, timestamps=at, encoding_method=encoding), window_size=0.5)
                    data = np.asarray(built.stream('y').data)
                    said = f"{built.n_windows_retained} of {built.n_windows_built} windows, sum of the rows {float(data.sum()):.1f}, weighted sum {float((data.reshape(len(data), -1) * np.arange(1, data[0].size + 1)).sum()):.1f}"
                except Exception as e:                                        # a refusal is a line of the record
                    said = f"{type(e).__name__}: {' '.join(str(e).split())[:90]}"
            check.record[f"create_dataset | {name} | {encoding}"] = said
    spikes = [np.arange(1, 400) * 0.05]                                     # every spike on the edge of a bin of 0.05 s
    for bin_size in (0.05, 0.1):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            built = nmi.data.create_dataset(nmi.Spikes(spikes, bin_size=bin_size), nmi.Spikes(trains(2), bin_size=bin_size), window_size=0.5)
        data = np.asarray(built.stream('x').data)
        check.record[f"create_dataset | spikes on the edges of bins | bin_size={bin_size}"] = (
            f"{built.n_windows_retained} windows, counts of the first window {data[0].ravel().astype(int).tolist()}")


def main(arguments_of_the_run):
    if arguments_of_the_run[:1] == ['compare']:
        before, after = (json.load(open(path)) for path in arguments_of_the_run[1:3])
        changed = sorted(k for k in before if k in after and before[k] != after[k])
        print(f"{len(before)} calls in the first record, {len(after)} in the second | {len(changed)} calls return something else | "
              f"{len(set(before) - set(after))} only in the first, {len(set(after) - set(before))} only in the second")
        for key in changed:
            print(f"CHANGED | {key} | {before[key]} | {after[key]}")
        return
    check = Checks()
    lists(check)
    two_keys(check)
    signs(check)
    pairs(check)
    nulls(check)
    descriptions(check)
    constants(check)
    refusals(check)
    far_from_zero(check)
    trainings(check)
    stops(check)
    labels(check)
    if arguments_of_the_run[:1] == ['record']:
        json.dump(check.record, open(arguments_of_the_run[1], 'w'), indent=0, sort_keys=True, default=str)
    total = sum(count[0] for count in check.counts.values())
    by_step = {}
    for step, _ in check.fails:
        by_step[step] = by_step.get(step, 0) + 1
    print(f"{total} checks of {len(check.counts)} kinds on {len(check.record)} recorded calls | {len(check.fails)} fail | "
          + ", ".join(f"{count} belong to {step}" if step != 'in no step' else f"{count} are in no step" for step, count in sorted(by_step.items())))
    for name, (n, bad) in check.counts.items():
        print(f"{name} | {bad} of {n} fail")
    for step, line in check.fails:
        if step == 'in no step' or '--all' in arguments_of_the_run:
            print(f"FAIL, {step} | {line}")


if __name__ == '__main__':
    main(sys.argv[1:])
