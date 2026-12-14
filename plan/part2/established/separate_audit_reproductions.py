"""The findings of the separate audit of 13 Dec 2026, each as a call of the library.

The owner ran a separate audit of the branch `streamlined` and gave its list to the audit on 13 Dec 2026: fifteen
findings and three places where a step of `6_audit_fixes.md` would work against the library. The audit wrote this
script to run each finding before any of them went into that file. Each line of the output starts with the step of
`6_audit_fixes.md` that the line belongs to. The script changes no file and reads no network. The line of F-50
reads the tags of the local repository with `git`.

The data are generated. A call uses the Gaussian estimator or KSG where the finding allows it, so that it trains
nothing. The calls that train a network train for a few epochs with `seed=0`. Two runs on the machine of the
audit printed the same lines. The audit ran the script on no other machine. The last line belongs to item 6 of
F-26, where the separate audit named a conflict with step A-10 of the plan. The line of F-29 is a wrong text that
the audit met while it ran F-48.

Run it with `python plan/part2/established/separate_audit_reproductions.py 2>/dev/null`. It takes about 50
seconds. A step number after the name of the file runs that step alone, as in `... 41 46`. The number 26 runs the
lines of F-26. The lines below are the output of 13 Dec 2026 on commit ae32624.

F-41 | mi(Spikes of 2 neurons, Spikes of 3 neurons, pairwise=True, window_size=0.5, lag=[0.0, 0.1]) | equalize_rows=False: a matrix of 2 x 3, 6 pairs | equalize_rows=True: a matrix of 2 x 2, 4 pairs
F-41 | mi(Spikes of 2 neurons, Continuous of 400 samples at 20 Hz, window_size=0.5, lag=[0.0, 0.1]) | equalize_rows=False: 38 and 38 rows | equalize_rows=True: ValueError: Maximum allowed size exceeded
F-41 | mi(Continuous of 400 samples at 20 Hz, Spikes of 3 neurons, window_size=0.5, lag=[0.0, 0.1]) | equalize_rows=False: 38 and 39 rows | equalize_rows=True: 38 and 38 rows
F-41 | mi(Spikes of 2 neurons, Spikes of 2 neurons, window_size=0.5, lag=[0.0, 2.0]) | equalize_rows=False: 39 and 35 rows | equalize_rows=True: 35 and 35 rows
F-41 | transfer_entropy(x, history_window=[1, 4], pairwise=True) | equalize_rows=False: 399 and 396 rows | equalize_rows=True: 399 and 396 rows, and the log says "equalize_rows=True: every point of the grid keeps its first 400 rows, as many as the point with the fewest has."
F-41 | transfer_entropy(source=x0, target=x1, history_window=[1, 4]) | equalize_rows=False: 399 and 396 rows | equalize_rows=True: 396 and 396 rows, and the log says "equalize_rows=True: every point of the grid keeps its first 396 rows, as many as the point with the fewest has."
F-42 | transfer_entropy(source=Spikes, target=Spikes, history_window=1), one call for bin_size=0.01 and one for 0.02 | 415 rows with 0.000392 bits | 207 rows with 0.000746 bits
F-42 | the same call with sweep_grid={'bin_size': [0.01, 0.02]}, the records have bin_size=0.01 | 415 rows with 0.000392 bits and 415 rows with 0.000392 bits
F-42 | the same call with sweep_grid={'bin_size': [0.01, 0.02]}, the records have no bin_size | ValueError: The signal `source` is a nmi.Spikes() signal without bin_size. A function over time reads one row for each time step. The step of a spike signal is its bin_size. Pass nmi.Spikes(data, bin_size=...).
F-42 | mi(Spikes, Spikes, window_size=0.1), a function that cuts windows | one call for each bin_size: 2.3278 and 0.6165 bits | sweep_grid={'bin_size': [0.01, 0.02]}: 2.3278 and 0.6165 bits
F-42 | transfer_entropy(source=Continuous, target=Continuous, history_window=2, sweep_grid={'sample_rate': [100.0, 50.0]}), no categorical signal | ValueError: transfer_entropy() reads one row for each time step. The rows of the signals `source` and `target` are wider than one step ({'x': 100, 'y': 100}), because a categorical signal spends the last axis of its rows on its categories. transfer_entropy() cannot read such rows. | one call with sample_rate=100.0 in the records: 398 rows
F-43 | dimensionality(x, y, estimator=nmi.Estimator('gaussian')) | ValueError: dimensionality() reads the embeddings of a trained critic, and estimator='gaussian' trains none. Use a critic estimator ('infonce' or 'smile').
F-43 | dimensionality(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']}) | it runs | gaussian: 1 value for the embedding dimensions [1, 2, 3, 64], 4.679 bits | ksg: 1 value for the embedding dimensions [1, 2, 3, 64], 2.446 bits
F-43 | coding_precision(x, y, corruption_levels=[0.1, 1.0], estimator=nmi.Estimator('gaussian')) | ValueError: coding_precision() reads the embeddings of a trained critic, and estimator='gaussian' trains none. Use a critic estimator ('infonce' or 'smile').
F-43 | coding_precision(x, y, corruption_levels=[0.1, 1.0], sweep_grid={'estimator': ['gaussian', 'ksg']}) | it runs | 6 of 6 values of the result are NaN | warnings of the call: 0
F-44 | mi(x, pairwise=True, n_repeats=3) | the matrix differs from the dataframe in 1 of 3 pairs | pair (0, 1): the matrix has 0.000045, the dataframe has 0.000045, the repeats measured 0.000007, 0.000097, 0.000031 | pair (0, 2): the matrix has 0.001687, the dataframe has 0.001687, the repeats measured 0.001683, 0.002385, 0.000995 | pair (1, 2): the matrix has 0.000917, the dataframe has 0.001376, the repeats measured 0.000909, 0.001842, 0.000000
F-44 | transfer_entropy(x, history_window=1, pairwise=True, n_repeats=3) | the matrix differs from the dataframe in 1 of 3 pairs | pair (0, 1): the matrix has 0.000228, the dataframe has 0.000132, the repeats measured 0.000446, -0.000287, 0.000238 | pair (0, 2): the matrix has 0.000000, the dataframe has 0.000000, the repeats measured 0.000000, -0.000642, 0.000000 | pair (1, 2): the matrix has 0.000000, the dataframe has 0.000000, the repeats measured 0.000000, -0.000593, 0.000000
F-45 | KSG on independent signals of 500 samples, three recordings | mi(x, y) | estimate -0.0495 and no estimate_raw | estimate -0.0160 and no estimate_raw | estimate -0.0346 and no estimate_raw
F-45 | KSG on independent signals of 500 samples, three recordings | active_information_storage(x, history_window=1) | estimate -0.0067 and no estimate_raw | estimate -0.0004 and no estimate_raw | estimate 0.0473 and no estimate_raw
F-45 | KSG on independent signals of 500 samples, three recordings | mi(x, y, rigorous=Rigorous(n_chunks=range(1, 4))) | estimate 0.0000 with estimate_raw -0.0640, with a warning | estimate 0.0000 with estimate_raw -0.0008, with a warning | estimate 0.0000 with estimate_raw -0.0082, with a warning
F-45 | KSG on independent signals of 500 samples, three recordings | conditional_mi(x, y, given=w) | estimate 0.0057 with estimate_raw 0.0057 | estimate 0.0000 with estimate_raw -0.0057, with a warning | estimate 0.0000 with estimate_raw -0.0259, with a warning
F-45 | KSG on independent signals of 500 samples, three recordings | transfer_entropy(source=x, target=y, history_window=1) | estimate 0.0000 with estimate_raw -0.0350, with a warning | estimate 0.0315 with estimate_raw 0.0315 | estimate 0.0000 with estimate_raw -0.0020, with a warning
F-45 | KSG on independent signals of 500 samples, three recordings | mi(x, y, permutation=Permutation(n_permutations=20)) | 10 of 20 null values are below zero | 8 of 20 null values are below zero | 10 of 20 null values are below zero
F-46 | mi(x, y, permutation=Permutation(n_permutations=21, min_shift_fraction=0.1)) on 101 rows | estimate 1.276 bits | 0 of 21 null values equal the estimate | p_value 0.045 | a message of the call names min_shift_fraction: no
F-46 | mi(x, y, permutation=Permutation(n_permutations=21, min_shift_fraction=0.45)) on 101 rows | estimate 1.276 bits | 0 of 21 null values equal the estimate | p_value 0.045 | a message of the call names min_shift_fraction: no
F-46 | mi(x, y, permutation=Permutation(n_permutations=21, min_shift_fraction=0.499)) on 101 rows | estimate 1.276 bits | 21 of 21 null values equal the estimate | p_value 1.000 | a message of the call names min_shift_fraction: no
F-47 | mi(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']}).settings | 'estimator': 'infonce' | ['base_params']['estimator']: ['gaussian', 'ksg']
F-47 | transfer_entropy(source=x, target=y, history_window=[2, 4]).settings | 'history_window': 2 | ['base_params']['history_window']: [2, 4]
F-47 | transfer_entropy(source=x, target=y, history_window=[4, 2]).settings | 'history_window': 4 | ['base_params']['history_window']: [4, 2]
F-47 | mi(x, y, window_size=[2, 4]).settings | 'window_size': 2 | ['base_params']['window_size']: [2, 4]
F-47 | mi(Spikes, Spikes, window_size=0.5, sweep_grid={'bin_size': [0.05, 0.1]}).settings | ['signals']['x']['bin_size']: None | ['base_params']['bin_size']: [0.05, 0.1]
F-47 | mi(x, y, window_size=[2, 4], equalize_rows=True, n_repeats=2, permutation=Permutation(n_permutations=5, shuffle_method='block', min_shift_fraction=0.2)).settings | n_permutations: no key | shuffle_method: no key | min_shift_fraction: no key | equalize_rows: no key | n_repeats: no key
F-48 | custom_quantity({'x': x, 'y': y}, {'A': [('x', -1), ('x', 0)], 'B': [('y', 0)]}) | networks of a repeat: 1 | with Output(return_embeddings=True): ValueError: Output(return_embeddings=...) is not available for custom_quantity(), because every repeat trains one network per term of the quantity, and no one network's embeddings describe i ...
F-48 | directed_information_rate(source=x, target=y, history_window=0) | networks of a repeat: 1 | with Output(return_embeddings=True): ValueError: Output(return_embeddings=...) is not available for directed_information_rate(), because every repeat trains one network per term of the quantity, and no one network's embeddings  ...
F-48 | mi_rate(x, y, history_window=0, half_window_x=1) | networks of a repeat: 1 | with Output(return_embeddings=True): ValueError: Output(return_embeddings=...) is not available for mi_rate(), because every repeat trains one network per term of the quantity, and no one network's embeddings describe it. Call  ...
F-48 | instantaneous_exchange(x, y, history_window=0) | networks of a repeat: 1 | with Output(return_embeddings=True): ValueError: Output(return_embeddings=...) is not available for instantaneous_exchange(), because every repeat trains one network per term of the quantity, and no one network's embeddings des ...
F-48 | cross_predictive_information(source=x, target=y, history_window=2) | networks of a repeat: 1 | with Output(return_embeddings=True): it runs and keeps the embeddings: True
F-48 | mi_rate(x, y, history_window=[0, 2], half_window_x=1) | the log says "This call trains 2 networks." | the result holds 3 networks | the configuration at 2 has the terms 0.0776 and 0.0063 and the estimate 0.0713 | the figure of the configuration at 0: 'Training curve' | the figure of the configuration at 2: 'Estimate' | the summary names a best configuration: yes | the quantity of the view: 'mi'
F-48 | mi_rate(x, y, history_window=[2, 0], half_window_x=1) | the log says "This call trains 4 networks." | the result holds 3 networks | the configuration at 2 has the terms 0.0776 and 0.0063 and the estimate 0.0713 | the figure of the configuration at 0: 'MI rate components' | the figure of the configuration at 2: 'MI rate components' | the summary names a best configuration: no | the quantity of the view: 'mi_rate'
F-29, item 20 | mi_rate(x, y, history_window=[2, 4], half_window_x=1).best, after 4 networks were trained | ValueError: best ranks the configurations by their held-out MI, and this sweep has none. Its estimator trains no network.
F-49 | mi(x, y, window_size=2, lag=[0, 1, 2], n_workers=3) | pools of workers that the call opens: 0 | a message of the call names n_workers: no
F-49 | mi(x, y, window_size=[2, 3, 4], n_workers=3) | pools of workers that the call opens: 0 | a message of the call names n_workers: no
F-49 | mi(x, y, window_size=[2, 3, 4], n_repeats=2, n_workers=3) | pools of workers that the call opens: 3, with 2 and 2 and 2 workers | a message of the call names n_workers: no
F-49 | mi(x, y, sweep_grid={'embedding_dim': [4, 8, 16]}, n_workers=3) | pools of workers that the call opens: 1, with 3 workers | a message of the call names n_workers: no
F-49 | mi(x, y, window_size=[2, 3], n_repeats=4, n_workers=4) | pools of workers that the call opens: 2, with 4 and 4 workers | a message of the call names n_workers: no
F-49 | mi(x, y, window_size=[2, 3], rigorous=Rigorous(n_chunks=range(1, 3)), n_workers=4), 3 networks for each window | pools of workers that the call opens: 2, with 3 and 3 workers | a message of the call names n_workers: no
F-49 | mi(x, y, window_size=[2, 3], permutation=Permutation(n_permutations=6), n_workers=4) | pools of workers that the call opens: 2, with 4 and 4 workers | a message of the call names n_workers: no
F-49 | mi(three_channels, pairwise=True, n_repeats=2, n_workers=4), 3 pairs with 2 repeats each | pools of workers that the call opens: 1, with 4 workers | a message of the call names n_workers: no
F-49 | mi(three_channels, pairwise=True, rigorous=Rigorous(n_chunks=range(1, 3)), n_workers=4), 3 pairs with 3 networks each | pools of workers that the call opens: 1, with 4 workers | a message of the call names n_workers: no
F-50 | the tag v1.0.0 names commit ec543cc of 2026-09-30, "Update 1.0.0 to the finished release from dev" | its neural_mi/__init__.py imports `run`: yes | its version: 1.0.0 | the version of this branch: 1.0.0
F-26, item 6 | mi(x, y, window_size=10, step_size=10) on 400 samples | estimator 'ksg', the default offset: 39 windows, 0.3347 bits | estimator 'ksg', use_random_window_offset=False: 40 windows, 0.3969 bits, and the call warns that the setting has no effect | the default estimator, the default offset: 39 windows | the default estimator, use_random_window_offset=False: 40 windows
F-26, item 6 | the same call with sweep_grid={'use_random_window_offset': [True, False]} | estimator 'ksg': ValueError: sweep_grid varies 'use_random_window_offset', which nothing in this call reads: use_random_window_offset (estimator='ksg' trains no network and estimates on every row). Every configuration ... | the default estimator: it runs on 39 and 40 windows
"""
import contextlib
import io
import logging
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use('Agg')                                   # the figures of F-48 are drawn and not shown
import matplotlib.pyplot as plt
import numpy as np

import neural_mi as nmi

GAUSSIAN, KSG = nmi.Estimator('gaussian'), nmi.Estimator('ksg')
FAST = nmi.Training(max_epochs=8, patience=8)
QUIET = dict(show_progress=False, verbose=True)


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def run(call):
    """The result of a call, the text of its error, its warnings and the lines of its log."""
    handler, logger = _Lines(), logging.getLogger('neural_mi')
    logger.addHandler(handler)
    out = error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            out = call()
        except Exception as e:                                                    # every refusal is a line of the output
            error = f"{type(e).__name__}: {' '.join(str(e).split())}"
    logger.removeHandler(handler)
    return out, error, [' '.join(str(w.message).split()) for w in caught], handler.lines


def spike_trains(rng, n_neurons, duration, rate):
    return [np.sort(rng.uniform(0, duration, int(rate * duration))) for _ in range(n_neurons)]


def rows_of(out):
    """The rows that each configuration of a result estimates on."""
    counts = []
    for cid in sorted(out.details):
        entry, repeats = out.details[cid], out.repeats[out.repeats['config_id'] == cid]
        trainings = entry.get('trainings')
        if 'train_eval_rows' in repeats.columns:
            counts.append(int(repeats['train_eval_rows'].iloc[0]))
        elif trainings is not None:
            counts.append(int(trainings['train_eval_rows'].max()))
        else:
            counts.append(entry.get('n_samples'))
    return counts


def short(text, n=150):
    return text if len(text) <= n else text[:n] + " ..."


def f41():
    rng = np.random.default_rng(0)
    two, three = spike_trains(rng, 2, 20.0, 20.0), spike_trains(rng, 3, 20.0, 20.0)
    samples = rng.standard_normal((400, 3))
    said = []
    for equalize in (False, True):
        out, error, _, _ = run(lambda: nmi.mi(nmi.Spikes(two, bin_size=0.25), nmi.Spikes(three, bin_size=0.25), pairwise=True, window_size=0.5,
                                               lag=[0.0, 0.1], equalize_rows=equalize, estimator=GAUSSIAN, **QUIET))
        shape = np.shape(out.details[0]['estimate_matrix'])
        said.append(f"equalize_rows={equalize}: a matrix of {shape[0]} x {shape[1]}, {len(out.dataframe[['channel_x', 'channel_y']].drop_duplicates())} pairs")
    print("F-41 | mi(Spikes of 2 neurons, Spikes of 3 neurons, pairwise=True, window_size=0.5, lag=[0.0, 0.1]) | " + " | ".join(said))
    mixed = (("mi(Spikes of 2 neurons, Continuous of 400 samples at 20 Hz, window_size=0.5, lag=[0.0, 0.1])",
              lambda eq: nmi.mi(nmi.Spikes(two, bin_size=0.25), nmi.Continuous(samples[:, :1], sample_rate=20.0), window_size=0.5, lag=[0.0, 0.1],
                                equalize_rows=eq, estimator=GAUSSIAN, **QUIET)),
             ("mi(Continuous of 400 samples at 20 Hz, Spikes of 3 neurons, window_size=0.5, lag=[0.0, 0.1])",
              lambda eq: nmi.mi(nmi.Continuous(samples[:, :1], sample_rate=20.0), nmi.Spikes(three, bin_size=0.25), window_size=0.5, lag=[0.0, 0.1],
                                equalize_rows=eq, estimator=GAUSSIAN, **QUIET)),
             ("mi(Spikes of 2 neurons, Spikes of 2 neurons, window_size=0.5, lag=[0.0, 2.0])",
              lambda eq: nmi.mi(nmi.Spikes(two, bin_size=0.25), nmi.Spikes(three[:2], bin_size=0.25), window_size=0.5, lag=[0.0, 2.0],
                                equalize_rows=eq, estimator=GAUSSIAN, **QUIET)))
    for label, call in mixed:
        said = []
        for equalize in (False, True):
            out, error, _, _ = run(lambda: call(equalize))
            said.append(f"equalize_rows={equalize}: " + (short(error) if error else f"{rows_of(out)[0]} and {rows_of(out)[1]} rows"))
        print(f"F-41 | {label} | " + " | ".join(said))
    x = np.random.default_rng(1).standard_normal((400, 3))
    for label, call in (("transfer_entropy(x, history_window=[1, 4], pairwise=True)", lambda eq: nmi.transfer_entropy(x, history_window=[1, 4], pairwise=True, equalize_rows=eq, estimator=GAUSSIAN, **QUIET)),
                        ("transfer_entropy(source=x0, target=x1, history_window=[1, 4])", lambda eq: nmi.transfer_entropy(source=x[:, :1], target=x[:, 1:2], history_window=[1, 4], equalize_rows=eq, estimator=GAUSSIAN, **QUIET))):
        said = []
        for equalize in (False, True):
            out, error, _, lines = run(lambda: call(equalize))
            logged = [line for line in lines if line.startswith('equalize_rows')]
            said.append(f"equalize_rows={equalize}: {rows_of(out)[0]} and {rows_of(out)[1]} rows" + (f", and the log says \"{logged[0]}\"" if logged else ""))
        print(f"F-41 | {label} | " + " | ".join(said))


def f42():
    rng = np.random.default_rng(2)
    a, b = spike_trains(rng, 1, 4.2, 40.0), spike_trains(rng, 1, 4.2, 40.0)

    def record(trains, **settings):
        return nmi.Spikes(trains, drop_empty_windows=False, duration=4.2, **settings)

    def told(out):
        return " and ".join(f"{n} rows with {v:.6f} bits" for n, v in zip(rows_of(out), out.repeats['estimate']))

    separate = [run(lambda: nmi.transfer_entropy(source=record(a, bin_size=size), target=record(b, bin_size=size), history_window=1, estimator=GAUSSIAN, **QUIET))[0]
                for size in (0.01, 0.02)]
    print(f"F-42 | transfer_entropy(source=Spikes, target=Spikes, history_window=1), one call for bin_size=0.01 and one for 0.02 | {told(separate[0])} | {told(separate[1])}")
    for label, settings in (("the records have bin_size=0.01", {'bin_size': 0.01}), ("the records have no bin_size", {})):
        out, error, _, _ = run(lambda: nmi.transfer_entropy(source=record(a, **settings), target=record(b, **settings), history_window=1,
                                                             sweep_grid={'bin_size': [0.01, 0.02]}, estimator=GAUSSIAN, **QUIET))
        print(f"F-42 | the same call with sweep_grid={{'bin_size': [0.01, 0.02]}}, {label} | {short(error, 210) if error else told(out)}")
    separate = [run(lambda: nmi.mi(record(a, bin_size=size), record(b, bin_size=size), window_size=0.1, estimator=GAUSSIAN, **QUIET))[0] for size in (0.01, 0.02)]
    out, error, _, _ = run(lambda: nmi.mi(record(a), record(b), window_size=0.1, sweep_grid={'bin_size': [0.01, 0.02]}, estimator=GAUSSIAN, **QUIET))
    print(f"F-42 | mi(Spikes, Spikes, window_size=0.1), a function that cuts windows | one call for each bin_size: {separate[0].estimate:.4f} and {separate[1].estimate:.4f} bits | "
          f"sweep_grid={{'bin_size': [0.01, 0.02]}}: {' and '.join(f'{v:.4f}' for v in out.repeats['estimate'])} bits")
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal((400, 1)), rng.standard_normal((400, 1))
    out, error, _, _ = run(lambda: nmi.transfer_entropy(source=nmi.Continuous(x), target=nmi.Continuous(y), history_window=2, sweep_grid={'sample_rate': [100.0, 50.0]},
                                                         estimator=GAUSSIAN, **QUIET))
    alone, _, _, _ = run(lambda: nmi.transfer_entropy(source=nmi.Continuous(x, sample_rate=100.0), target=nmi.Continuous(y, sample_rate=100.0), history_window=2,
                                                      estimator=GAUSSIAN, **QUIET))
    print(f"F-42 | transfer_entropy(source=Continuous, target=Continuous, history_window=2, sweep_grid={{'sample_rate': [100.0, 50.0]}}), no categorical signal | "
          f"{short(error, 330) if error else told(out)} | one call with sample_rate=100.0 in the records: {rows_of(alone)[0]} rows")


def f43():
    rng = np.random.default_rng(5)
    z = rng.standard_normal((600, 2))
    x = z @ rng.standard_normal((2, 6)) + 0.3 * rng.standard_normal((600, 6))
    y = z @ rng.standard_normal((2, 6)) + 0.3 * rng.standard_normal((600, 6))
    _, error, _, _ = run(lambda: nmi.dimensionality(x, y, estimator=GAUSSIAN, **QUIET))
    print(f"F-43 | dimensionality(x, y, estimator=nmi.Estimator('gaussian')) | {error}")
    out, error, _, _ = run(lambda: nmi.dimensionality(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']}, **QUIET))
    if error:
        print(f"F-43 | dimensionality(x, y, sweep_grid={{'estimator': ['gaussian', 'ksg']}}) | {error}")
    else:
        table = out.dataframe.groupby('estimator', sort=False)
        print("F-43 | dimensionality(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']}) | it runs | "
              + " | ".join(f"{name}: {frame['estimate_mean'].nunique()} value for the embedding dimensions {sorted(set(frame['embedding_dim']))}, {frame['estimate_mean'].iloc[0]:.3f} bits"
                           for name, frame in table))
    _, error, _, _ = run(lambda: nmi.coding_precision(x, y, corruption_levels=[0.1, 1.0], estimator=GAUSSIAN, **QUIET))
    print(f"F-43 | coding_precision(x, y, corruption_levels=[0.1, 1.0], estimator=nmi.Estimator('gaussian')) | {error}")
    out, error, warned, _ = run(lambda: nmi.coding_precision(x, y, corruption_levels=[0.1, 1.0], sweep_grid={'estimator': ['gaussian', 'ksg']}, **QUIET))
    if error:
        print(f"F-43 | coding_precision(x, y, corruption_levels=[0.1, 1.0], sweep_grid={{'estimator': ['gaussian', 'ksg']}}) | {error}")
    else:
        print(f"F-43 | coding_precision(x, y, corruption_levels=[0.1, 1.0], sweep_grid={{'estimator': ['gaussian', 'ksg']}}) | it runs | "
              f"{int(out.dataframe['estimate_mean'].isna().sum())} of {len(out.dataframe)} values of the result are NaN | warnings of the call: {len(warned)}")


def f44():
    x = np.random.default_rng(6).standard_normal((600, 3))
    calls = (("mi(x, pairwise=True, n_repeats=3)", lambda: nmi.mi(x, pairwise=True, n_repeats=3, training=nmi.Training(max_epochs=6, patience=6), seed=0, **QUIET)),
             ("transfer_entropy(x, history_window=1, pairwise=True, n_repeats=3)",
              lambda: nmi.transfer_entropy(x, history_window=1, pairwise=True, n_repeats=3, training=nmi.Training(max_epochs=6, patience=6), seed=0, **QUIET)))
    for label, call in calls:
        out, _, _, _ = run(call)
        matrix, table, repeats = np.asarray(out.details[0]['estimate_matrix']), out.dataframe, out.repeats
        first, second = [c for c in table.columns if c.startswith('channel_')][:2]
        differ, said = 0, []
        for _, row in table.iterrows():
            i, j = int(row[first]), int(row[second])
            of_pair = repeats[(repeats[first] == i) & (repeats[second] == j)]
            measured = of_pair['estimate_raw'] if 'estimate_raw' in of_pair.columns else of_pair['estimate']
            differ += not np.isclose(matrix[i, j], row['estimate_mean'], atol=1e-12)
            said.append(f"pair ({i}, {j}): the matrix has {matrix[i, j]:.6f}, the dataframe has {row['estimate_mean']:.6f}, the repeats measured {', '.join(f'{v:.6f}' for v in measured)}")
        print(f"F-44 | {label} | the matrix differs from the dataframe in {differ} of {len(table)} pairs | " + " | ".join(said))


def f45():
    said = {}
    for seed in (70, 71, 73):
        rng = np.random.default_rng(seed)
        x, y, w = rng.standard_normal((500, 1)), rng.standard_normal((500, 1)), rng.standard_normal((500, 1))
        calls = (("mi(x, y)", lambda: nmi.mi(x, y, estimator=KSG, seed=0, **QUIET)),
                 ("active_information_storage(x, history_window=1)", lambda: nmi.active_information_storage(x, history_window=1, estimator=KSG, seed=0, **QUIET)),
                 ("mi(x, y, rigorous=Rigorous(n_chunks=range(1, 4)))", lambda: nmi.mi(x, y, estimator=KSG, rigorous=nmi.Rigorous(n_chunks=range(1, 4)), seed=0, **QUIET)),
                 ("conditional_mi(x, y, given=w)", lambda: nmi.conditional_mi(x, y, given=w, estimator=KSG, seed=0, **QUIET)),
                 ("transfer_entropy(source=x, target=y, history_window=1)", lambda: nmi.transfer_entropy(source=x, target=y, history_window=1, estimator=KSG, seed=0, **QUIET)))
        for label, call in calls:
            out, _, warned, _ = run(call)
            kept = out.repeats['estimate_raw'].iloc[0] if 'estimate_raw' in out.repeats.columns else None
            warns = any('negative' in text.lower() or 'below zero' in text.lower() for text in warned)
            said.setdefault(label, []).append(f"estimate {out.estimate:.4f}" + (f" with estimate_raw {kept:.4f}" if kept is not None else " and no estimate_raw")
                                              + (", with a warning" if warns else ""))
        out, _, _, _ = run(lambda: nmi.mi(x, y, estimator=KSG, permutation=nmi.Permutation(n_permutations=20), seed=0, **QUIET))
        null = np.asarray(out.details[0]['null_distribution'], dtype=float)
        said.setdefault("mi(x, y, permutation=Permutation(n_permutations=20))", []).append(f"{int((null < 0).sum())} of {len(null)} null values are below zero")
    for label, lines in said.items():
        print(f"F-45 | KSG on independent signals of 500 samples, three recordings | {label} | " + " | ".join(lines))


def f46():
    rng = np.random.default_rng(8)
    x = rng.standard_normal((101, 1))
    y = x + 0.5 * rng.standard_normal((101, 1))
    for share in (0.1, 0.45, 0.499):
        out, error, warned, lines = run(lambda: nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=21, min_shift_fraction=share), estimator=GAUSSIAN, seed=0, **QUIET))
        if error:
            print(f"F-46 | mi(x, y, permutation=Permutation(n_permutations=21, min_shift_fraction={share})) on 101 rows | {error}")
            continue
        null = np.asarray(out.details[0]['null_distribution'], dtype=float)
        named = [text for text in warned + lines if 'min_shift_fraction' in text and 'Defaulting' not in text]
        print(f"F-46 | mi(x, y, permutation=Permutation(n_permutations=21, min_shift_fraction={share})) on 101 rows | estimate {out.estimate:.3f} bits | "
              f"{int(np.isclose(null, out.estimate).sum())} of {len(null)} null values equal the estimate | p_value {out.get('p_value'):.3f} | "
              f"a message of the call names min_shift_fraction: {'yes' if named else 'no'}")


def inner(out, key):
    """The value of ``key`` in the inner record ``base_params`` of a result, or that the result has no such record."""
    if 'base_params' not in out.settings:
        return "no key 'base_params'"
    return f"['base_params'][{key!r}]: {out.settings['base_params'][key]!r}"


def f47():
    rng = np.random.default_rng(9)
    x = rng.standard_normal((600, 2))
    y = 0.6 * x + 0.8 * rng.standard_normal((600, 2))
    out, _, _, _ = run(lambda: nmi.mi(x, y, sweep_grid={'estimator': ['gaussian', 'ksg']}, **QUIET))
    print(f"F-47 | mi(x, y, sweep_grid={{'estimator': ['gaussian', 'ksg']}}).settings | 'estimator': {out.settings['estimator']!r} | "
          + inner(out, 'estimator'))
    for label, call, key in (("transfer_entropy(source=x, target=y, history_window=[2, 4])", lambda: nmi.transfer_entropy(source=x, target=y, history_window=[2, 4], estimator=GAUSSIAN, **QUIET), 'history_window'),
                             ("transfer_entropy(source=x, target=y, history_window=[4, 2])", lambda: nmi.transfer_entropy(source=x, target=y, history_window=[4, 2], estimator=GAUSSIAN, **QUIET), 'history_window'),
                             ("mi(x, y, window_size=[2, 4])", lambda: nmi.mi(x, y, window_size=[2, 4], estimator=GAUSSIAN, **QUIET), 'window_size')):
        out, _, _, _ = run(call)
        print(f"F-47 | {label}.settings | {key!r}: {out.settings[key]!r} | " + inner(out, key))
    trains = [np.sort(rng.uniform(0, 60, 600))]
    out, _, _, _ = run(lambda: nmi.mi(nmi.Spikes(trains), nmi.Spikes([np.sort(rng.uniform(0, 60, 600))]), window_size=0.5, sweep_grid={'bin_size': [0.05, 0.1]},
                                      estimator=GAUSSIAN, **QUIET))
    print(f"F-47 | mi(Spikes, Spikes, window_size=0.5, sweep_grid={{'bin_size': [0.05, 0.1]}}).settings | ['signals']['x']['bin_size']: {out.settings['signals']['x']['bin_size']!r} | "
          + inner(out, 'bin_size'))
    out, _, _, _ = run(lambda: nmi.mi(x, y, window_size=[2, 4], equalize_rows=True, n_repeats=2,
                                      permutation=nmi.Permutation(n_permutations=5, shuffle_method='block', min_shift_fraction=0.2), estimator=GAUSSIAN, seed=0, **QUIET))
    held = {**out.settings, **(out.settings.get('base_params') or {})}
    asked = ('n_permutations', 'shuffle_method', 'min_shift_fraction', 'equalize_rows', 'n_repeats')
    print("F-47 | mi(x, y, window_size=[2, 4], equalize_rows=True, n_repeats=2, permutation=Permutation(n_permutations=5, shuffle_method='block', min_shift_fraction=0.2)).settings | "
          + " | ".join(f"{name}: {held[name]!r}" if name in held else f"{name}: no key" for name in asked))


def f48():
    rng = np.random.default_rng(9)
    x = rng.standard_normal((600, 2))
    y = 0.6 * x + 0.8 * rng.standard_normal((600, 2))
    kept = nmi.Output(return_embeddings=True)
    calls = (("custom_quantity({'x': x, 'y': y}, {'A': [('x', -1), ('x', 0)], 'B': [('y', 0)]})", lambda out: nmi.custom_quantity({'x': x, 'y': y}, {'A': [('x', -1), ('x', 0)], 'B': [('y', 0)]}, output=out, training=FAST, seed=0, **QUIET)),
             ("directed_information_rate(source=x, target=y, history_window=0)", lambda out: nmi.directed_information_rate(source=x, target=y, history_window=0, output=out, training=FAST, seed=0, **QUIET)),
             ("mi_rate(x, y, history_window=0, half_window_x=1)", lambda out: nmi.mi_rate(x, y, history_window=0, half_window_x=1, output=out, training=FAST, seed=0, **QUIET)),
             ("instantaneous_exchange(x, y, history_window=0)", lambda out: nmi.instantaneous_exchange(x, y, history_window=0, output=out, training=FAST, seed=0, **QUIET)),
             ("cross_predictive_information(source=x, target=y, history_window=2)", lambda out: nmi.cross_predictive_information(source=x, target=y, history_window=2, output=out, training=FAST, seed=0, **QUIET)))
    for label, call in calls:
        plain, _, _, _ = run(lambda: call(None))
        trainings = plain.details[0].get('trainings')
        out, error, _, _ = run(lambda: call(kept))
        print(f"F-48 | {label} | networks of a repeat: {1 if trainings is None else len(trainings)} | with Output(return_embeddings=True): "
              + (short(error, 190) if error else f"it runs and keeps the embeddings: {'embeddings' in out.details[0]}"))
    for windows in ([0, 2], [2, 0]):
        out, _, _, lines = run(lambda: nmi.mi_rate(x, y, history_window=windows, half_window_x=1, training=FAST, seed=0, **QUIET))
        trained = sum(1 if entry.get('trainings') is None else len(entry['trainings']) for entry in out.details.values())
        announced = [line for line in lines if line.startswith('This call trains')]
        titles = {}
        for _, row in out.dataframe.iterrows():
            plt.close('all')
            out.plot(config_id=int(row['config_id']), show=False)
            titles[int(row['history_window'])] = plt.gcf().axes[0].get_title()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            out.summary()
        at_2 = out.dataframe[out.dataframe['history_window'] == 2].iloc[0]
        print(f"F-48 | mi_rate(x, y, history_window={windows}, half_window_x=1) | the log says \"{announced[0]}\" | the result holds {trained} networks | "
              f"the configuration at 2 has the terms {at_2['mi_xw_y_mean']:.4f} and {at_2['mi_w_y_mean']:.4f} and the estimate {at_2['estimate_mean']:.4f} | "
              f"the figure of the configuration at 0: {titles[0]!r} | the figure of the configuration at 2: {titles[2]!r} | "
              f"the summary names a best configuration: {'yes' if 'Best by held-out MI' in printed.getvalue() else 'no'} | the quantity of the view: {out.view['quantity']['name']!r}")
    out, _, _, _ = run(lambda: nmi.mi_rate(x, y, history_window=[2, 4], half_window_x=1, training=FAST, seed=0, **QUIET))
    try:
        ranked = f"{len(out.best)} rows"
    except ValueError as e:
        ranked = f"ValueError: {e}"
    print(f"F-29, item 20 | mi_rate(x, y, history_window=[2, 4], half_window_x=1).best, after 4 networks were trained | {ranked}")


def f49():
    import neural_mi.analysis.runner as runner
    rng = np.random.default_rng(9)
    x = rng.standard_normal((600, 2))
    y = 0.6 * x + 0.8 * rng.standard_normal((600, 2))
    three = rng.standard_normal((600, 3))
    ladder = nmi.Rigorous(n_chunks=range(1, 3))
    opened, pool = [], runner.worker_pool

    def counting(n_workers):
        opened.append(n_workers)
        return pool(n_workers)

    runner.worker_pool = counting
    calls = (("mi(x, y, window_size=2, lag=[0, 1, 2], n_workers=3)", lambda: nmi.mi(x, y, window_size=2, lag=[0, 1, 2], n_workers=3, training=FAST, seed=0, **QUIET)),
             ("mi(x, y, window_size=[2, 3, 4], n_workers=3)", lambda: nmi.mi(x, y, window_size=[2, 3, 4], n_workers=3, training=FAST, seed=0, **QUIET)),
             ("mi(x, y, window_size=[2, 3, 4], n_repeats=2, n_workers=3)", lambda: nmi.mi(x, y, window_size=[2, 3, 4], n_repeats=2, n_workers=3, training=FAST, seed=0, **QUIET)),
             ("mi(x, y, sweep_grid={'embedding_dim': [4, 8, 16]}, n_workers=3)", lambda: nmi.mi(x, y, sweep_grid={'embedding_dim': [4, 8, 16]}, n_workers=3, training=FAST, seed=0, **QUIET)),
             ("mi(x, y, window_size=[2, 3], n_repeats=4, n_workers=4)", lambda: nmi.mi(x, y, window_size=[2, 3], n_repeats=4, n_workers=4, training=FAST, seed=0, **QUIET)),
             ("mi(x, y, window_size=[2, 3], rigorous=Rigorous(n_chunks=range(1, 3)), n_workers=4), 3 networks for each window",
              lambda: nmi.mi(x, y, window_size=[2, 3], rigorous=ladder, n_workers=4, training=FAST, seed=0, **QUIET)),
             ("mi(x, y, window_size=[2, 3], permutation=Permutation(n_permutations=6), n_workers=4)",
              lambda: nmi.mi(x, y, window_size=[2, 3], permutation=nmi.Permutation(n_permutations=6), n_workers=4, training=FAST, seed=0, **QUIET)),
             ("mi(three_channels, pairwise=True, n_repeats=2, n_workers=4), 3 pairs with 2 repeats each",
              lambda: nmi.mi(three, pairwise=True, n_repeats=2, n_workers=4, training=FAST, seed=0, **QUIET)),
             ("mi(three_channels, pairwise=True, rigorous=Rigorous(n_chunks=range(1, 3)), n_workers=4), 3 pairs with 3 networks each",
              lambda: nmi.mi(three, pairwise=True, rigorous=ladder, n_workers=4, training=FAST, seed=0, **QUIET)))
    try:
        for label, call in calls:
            opened.clear()
            out, error, warned, lines = run(call)
            said = [text for text in warned + lines if 'n_workers' in text and 'Defaulting' not in text]
            print(f"F-49 | {label} | pools of workers that the call opens: {len(opened)}" + (f", with {' and '.join(str(n) for n in opened)} workers" if opened else "")
                  + f" | a message of the call names n_workers: {'yes' if said else 'no'}")
    finally:
        runner.worker_pool = pool


def f50():
    root = Path(__file__).resolve().parents[3]

    def git(*arguments):
        return subprocess.run(['git', '-C', str(root), *arguments], capture_output=True, text=True).stdout.strip()

    tag = git('tag', '-l', 'v1.0.0')
    if not tag:
        print("F-50 | the local repository has no tag v1.0.0")
        return
    commit = git('log', '-1', '--format=%h of %ad, "%s"', '--date=short', 'v1.0.0')
    earlier = 'from .run import run' in git('show', 'v1.0.0:neural_mi/__init__.py')
    print(f"F-50 | the tag v1.0.0 names commit {commit} | its neural_mi/__init__.py imports `run`: {'yes' if earlier else 'no'} | "
          f"its version: {'1.0.0' if '__version__ = \"1.0.0\"' in git('show', 'v1.0.0:neural_mi/__init__.py') else 'another'} | the version of this branch: {nmi.__version__}")


def f26():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((400, 2))
    y = 0.6 * x + 0.8 * rng.standard_normal((400, 2))
    said = []
    for label, estimator in (("estimator 'ksg'", KSG), ("the default estimator", None)):
        for offset in (None, False):
            training = nmi.Training(max_epochs=2, patience=2) if offset is None else nmi.Training(max_epochs=2, patience=2, use_random_window_offset=False)
            out, error, warned, _ = run(lambda: nmi.mi(x, y, window_size=10, step_size=10, estimator=estimator, training=training, seed=0, **QUIET))
            named = any('use_random_window_offset' in text and 'no effect' in text for text in warned)
            said.append(f"{label}, {'the default offset' if offset is None else 'use_random_window_offset=False'}: {int(out.repeats['n_windows_retained'].iloc[0])} windows"
                        + (f", {out.estimate:.4f} bits" if estimator is not None else "") + (", and the call warns that the setting has no effect" if named else ""))
    print("F-26, item 6 | mi(x, y, window_size=10, step_size=10) on 400 samples | " + " | ".join(said))
    said = []
    for label, estimator in (("estimator 'ksg'", KSG), ("the default estimator", None)):
        out, error, _, _ = run(lambda: nmi.mi(x, y, window_size=10, step_size=10, estimator=estimator, training=nmi.Training(max_epochs=2, patience=2),
                                               sweep_grid={'use_random_window_offset': [True, False]}, seed=0, **QUIET))
        said.append(f"{label}: " + (short(error, 200) if error else f"it runs on {' and '.join(str(int(n)) for n in out.repeats['n_windows_retained'])} windows"))
    print("F-26, item 6 | the same call with sweep_grid={'use_random_window_offset': [True, False]} | " + " | ".join(said))


STEPS = {'41': f41, '42': f42, '43': f43, '44': f44, '45': f45, '46': f46, '47': f47, '48': f48, '49': f49, '50': f50, '26': f26}

if __name__ == '__main__':
    for number in (sys.argv[1:] or list(STEPS)):
        STEPS[number]()
