"""The numbers guard that Part 1 used, kept as a first list of cases for step S-02.

It runs a fixed set of small calls through the public API of `neural_mi` with fixed seeds and
writes every number of every result to a JSON file. A step that only deletes dead code must leave
the file identical.

    python numbers_guard.py write /tmp/guard_before.json
    python numbers_guard.py write /tmp/guard_after.json
    python numbers_guard.py compare /tmp/guard_before.json /tmp/guard_after.json

`compare` prints the calls whose numbers differ and exits with status 1 when there are any.
"""
import json
import math
import sys
import warnings

import numpy as np


def _numbers(result):
    """Every numeric column of the result's two tables, as lists of repr strings."""
    out = {}
    for name in ('dataframe', 'runs'):
        table = getattr(result, name, None)
        if table is None:
            continue
        for col in sorted(table.columns):
            if col in ('device',) or 'seconds' in col or 'time' in col or 'path' in col:
                continue
            values = table[col].tolist()
            kept = []
            for v in values:
                if isinstance(v, (bool, np.bool_)):
                    kept.append(str(bool(v)))
                elif isinstance(v, (int, float, np.integer, np.floating)):
                    kept.append('nan' if isinstance(v, float) and math.isnan(v) else repr(float(v)))
                elif isinstance(v, (list, tuple, np.ndarray)) and len(v) <= 400:
                    flat = np.asarray(v, dtype=object).ravel().tolist()
                    if all(isinstance(e, (int, float, np.integer, np.floating)) for e in flat):
                        kept.append([repr(float(e)) for e in flat])
            if kept:
                out[f'{name}.{col}'] = kept
    return out


def calls():
    import neural_mi as nmi
    from neural_mi import (Conditional, Dimensionality, Interaction, Lag, Model, Output, Pairwise, Precision,
                           Processing, Rigorous, Split, Training, Transfer)

    rng = np.random.default_rng(7)
    n = 900
    x = rng.standard_normal((n, 3)).astype('float32')
    y = (x[:, :2] + 0.6 * rng.standard_normal((n, 2))).astype('float32')
    w = (0.5 * x[:, :2] + rng.standard_normal((n, 2))).astype('float32')
    labels = ((x[:, 0] > 0).astype(int) + (x[:, 1] > 0.5).astype(int)).reshape(-1, 1)
    spikes_x = [np.sort(rng.uniform(0, 300, 900)) for _ in range(3)]
    spikes_y = [np.sort(np.clip(s + 0.2 * rng.standard_normal(len(s)), 0, 300)) for s in spikes_x]
    images = rng.standard_normal((300, 1, 6, 6)).astype('float32')

    model = Model(embedding_dim=4, hidden_dim=16)
    train = Training(n_epochs=3, batch_size=64)
    fast = dict(model=model, training=train, seed=0, verbose=False, show_progress=False, device='cpu')
    ksg = dict(estimator='ksg', seed=0, verbose=False, show_progress=False)

    def win(size, **more):
        return Processing(x='continuous', x_params={'window_size': size, **more})

    spike_times = Processing(x='spike', x_params={'window_size': 2.0, 'max_spikes_per_window': 12})
    spike_bins = Processing(x='spike', x_params={'window_size': 2.0, 'bin_size': 0.25})

    return {
        'estimate, rows': lambda: nmi.run(x, y, **fast),
        'estimate, windows': lambda: nmi.run(x, y, processing=win(8), **fast),
        'estimate, windows and a step': lambda: nmi.run(x, y, processing=win(8, step_size=4), **fast),
        'estimate, shifting windows': lambda: nmi.run(
            x, y, processing=win(8), **{**fast, 'training': Training(n_epochs=3, batch_size=64, shift_windows=True)}),
        'estimate, gru on windows': lambda: nmi.run(
            x, y, processing=win(8), **{**fast, 'model': Model(embedding_dim=4, hidden_dim=16, embedding_model='gru')}),
        'estimate, cnn on windows': lambda: nmi.run(
            x, y, processing=win(8), **{**fast, 'model': Model(embedding_dim=4, hidden_dim=16, embedding_model='cnn')}),
        'estimate, smile': lambda: nmi.run(x, y, estimator='smile', **fast),
        'estimate, hybrid critic': lambda: nmi.run(
            x, y, **{**fast, 'model': Model(embedding_dim=4, hidden_dim=16, critic_type='hybrid')}),
        'estimate, concat critic': lambda: nmi.run(
            x, y, **{**fast, 'model': Model(embedding_dim=4, hidden_dim=16, critic_type='concat')}),
        'estimate, variational': lambda: nmi.run(
            x, y, **{**fast, 'model': Model(embedding_dim=4, hidden_dim=16, use_variational=True)}),
        'estimate, decoder': lambda: nmi.run(
            x, y, processing=win(8), **{**fast, 'model': Model(embedding_dim=4, hidden_dim=16, use_decoder=True)}),
        'estimate, spike times (deepsets)': lambda: nmi.run(
            spikes_x, spikes_y, processing=spike_times,
            **{**fast, 'model': Model(embedding_dim=4, hidden_dim=16, embedding_model='deepsets')}),
        'estimate, spike times, shifting': lambda: nmi.run(
            spikes_x, spikes_y, processing=spike_times,
            **{**fast, 'model': Model(embedding_dim=4, hidden_dim=16, embedding_model='deepsets'),
               'training': Training(n_epochs=3, batch_size=64, shift_windows=True)}),
        'estimate, binned spikes': lambda: nmi.run(spikes_x, spikes_y, processing=spike_bins, **fast),
        'estimate, binned spikes, shifting': lambda: nmi.run(
            spikes_x, spikes_y, processing=spike_bins,
            **{**fast, 'training': Training(n_epochs=3, batch_size=64, shift_windows=True)}),
        'estimate, categorical Y': lambda: nmi.run(
            x, labels, processing=Processing(x='continuous', x_params={'window_size': 4},
                                             y='categorical', y_params={'window_size': 4}), **fast),
        'estimate, spikes X and continuous Y': lambda: nmi.run(
            spikes_x, y[:600], processing=Processing(x='spike', x_params={'window_size': 2.0, 'bin_size': 0.5},
                                                     y='continuous',
                                                     y_params={'window_size': 2.0, 'sample_rate': 2.0}), **fast),
        'estimate, images (cnn2d)': lambda: nmi.run(
            images, images + 0.5 * rng.standard_normal(images.shape).astype('float32'),
            **{**fast, 'model': Model(embedding_dim=4, hidden_dim=8, embedding_model='cnn2d')}),
        'estimate, random split': lambda: nmi.run(x, y, split=Split(mode='random'), **fast),
        'estimate, embeddings returned': lambda: nmi.run(x, y, output=Output(return_embeddings=True), **fast),
        'estimate, embeddings tracked': lambda: nmi.run(x, y, output=Output(track_embeddings=32), **fast),
        'estimate, permutation test': lambda: nmi.run(x, y, permutation_test=True, n_permutations=3,
                                                      min_permutations=3, **fast),
        'estimate, permutation test on windows': lambda: nmi.run(
            x, y, processing=win(8), permutation_test=True, n_permutations=3, min_permutations=3, **fast),
        'sweep, repeats': lambda: nmi.run(x, y, mode='sweep', sweep_grid={'run_id': [0, 1, 2]}, **fast),
        'sweep, window sizes': lambda: nmi.run(x, y, mode='sweep', processing=win(4),
                                               sweep_grid={'window_size': [4, 8]}, **fast),
        'sweep, two workers': lambda: nmi.run(x, y, mode='sweep', sweep_grid={'embedding_dim': [2, 4]},
                                              n_workers=2, **fast),
        'lag': lambda: nmi.run(x, y, mode='lag', lag=Lag(lag_range=range(-2, 3)), **fast),
        'lag, windows': lambda: nmi.run(x, y, mode='lag', lag=Lag(lag_range=range(-2, 3)), processing=win(4), **fast),
        'lag, spike streams': lambda: nmi.run(spikes_x, spikes_y, mode='lag', lag=Lag(lag_range=[-0.5, 0.0, 0.5]),
                                              processing=spike_bins, **fast),
        'conditional': lambda: nmi.run(x, y, mode='conditional', conditional=Conditional(w_data=w), **fast),
        'conditional, windows': lambda: nmi.run(x, y, mode='conditional', conditional=Conditional(w_data=w),
                                                processing=win(4), **fast),
        'interaction': lambda: nmi.run(x, y, mode='interaction', interaction=Interaction(w_data=w), **fast),
        'transfer': lambda: nmi.run(x, y, mode='transfer', transfer=Transfer(history_window=3), **fast),
        'transfer, both directions and W': lambda: nmi.run(
            x, y, mode='transfer', transfer=Transfer(history_window=3, bidirectional=True, w_data=w, stride=2),
            **fast),
        'rigorous': lambda: nmi.run(x, y, mode='rigorous',
                                    rigorous=Rigorous(gamma_range=range(1, 4), min_gamma_points=2), **fast),
        'rigorous, windows': lambda: nmi.run(x, y, mode='rigorous', processing=win(4),
                                             rigorous=Rigorous(gamma_range=range(1, 4), min_gamma_points=2), **fast),
        'conditional, rigorous': lambda: nmi.run(
            x, y, mode='conditional',
            conditional=Conditional(w_data=w, rigorous=True, gamma_range=range(1, 4), min_gamma_points=2), **fast),
        'transfer, rigorous': lambda: nmi.run(
            x, y, mode='transfer',
            transfer=Transfer(history_window=3, rigorous=True, gamma_range=range(1, 4), min_gamma_points=2), **fast),
        'pairwise': lambda: nmi.run(x, mode='pairwise', **fast),
        'pairwise, X and Y': lambda: nmi.run(x, y, mode='pairwise', pairwise=Pairwise(), **fast),
        'dimensionality': lambda: nmi.run(x, mode='dimensionality',
                                          dimensionality=Dimensionality(embedding_dims=[1, 2]), **fast),
        'precision': lambda: nmi.run(x, y, mode='precision', precision=Precision(tau_grid=[0.0, 0.5, 1.0]), **fast),
        'ksg, estimate': lambda: nmi.run(x[:, :1], y[:, :1], **ksg),
        'ksg, conditional': lambda: nmi.run(x[:, :1], y[:, :1], mode='conditional',
                                            conditional=Conditional(w_data=w[:, :1]), **ksg),
        'ksg, transfer': lambda: nmi.run(x[:, :1], y[:, :1], mode='transfer', transfer=Transfer(history_window=2), **ksg),
        'named, mi_rate': lambda: nmi.mi_rate(x[:, :1], y[:, :1], h=2, half_width=1, **ksg),
        'named, predictive_information': lambda: nmi.predictive_information(x[:, :1], k=2, **fast),
        'named, block_mi': lambda: nmi.block_mi(x, y, window_size=4, **fast),
        'named, transfer_entropy': lambda: nmi.transfer_entropy(x, y, history_window=3, **fast),
    }


def write(path):
    record = {}
    for name, call in calls().items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                record[name] = _numbers(call())
            except Exception as exc:                     # a call that raises is recorded by its error
                record[name] = {'raised': f'{type(exc).__name__}: {str(exc)[:200]}'}
        print(f"{'RAISED' if 'raised' in record[name] else 'ok':>6}  {name}", flush=True)
    with open(path, 'w') as handle:
        json.dump(record, handle, indent=1, sort_keys=True)
    print(f"{len(record)} calls written to {path}, {sum('raised' in v for v in record.values())} raised")


def compare(before, after):
    a, b = json.load(open(before)), json.load(open(after))
    differ = [name for name in sorted(set(a) | set(b)) if a.get(name) != b.get(name)]
    for name in differ:
        one, two = a.get(name) or {}, b.get(name) or {}
        cols = [c for c in sorted(set(one) | set(two)) if one.get(c) != two.get(c)]
        print(f"DIFFERS  {name}: {cols[:8]}")
        for c in cols[:3]:
            print(f"    {c}: {str(one.get(c))[:110]}  ->  {str(two.get(c))[:110]}")
    print(f"{len(differ)} of {len(set(a) | set(b))} calls differ")
    return 1 if differ else 0


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        write(sys.argv[2])
    else:
        sys.exit(compare(sys.argv[2], sys.argv[3]))
