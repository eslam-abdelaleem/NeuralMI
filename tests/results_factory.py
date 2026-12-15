# tests/results_factory.py
"""Results objects in the shape the call returns, for tests of Results and its plots.

Every builder goes through :func:`neural_mi.analysis.assemble.build_results`,
the function every analysis uses, so a test built here exercises the real contract
instead of a hand-written imitation of it. The view of each result is the one
that the call writes (:func:`neural_mi.analysis.analyses.view_of`). A ``quantity``
that names a kind gives the view its names, as the call of a named quantity
does.
"""
import numpy as np
import pandas as pd

from neural_mi.analysis.assemble import build_results
from neural_mi.analysis.analyses import ANALYSES, view_of
from neural_mi.analysis.quantity import QUANTITIES


def make_results(analysis, rows, *, config_keys=(), axis_keys=(), details=None, units='bits',
                 mean_cols=(), first_cols=(), row_scalars=None, rigorous=False, kind=None, **params):
    # An analysis that the registry does not know gives a result that names no figure. ``kind`` names the quantity of
    # the view. Without it the function of the parameters names it, as the function of a quantity does.
    quantity = QUANTITIES[kind] if kind else QUANTITIES.get(params.get('function'))
    view = view_of(analysis, quantity, rigorous) if analysis in ANALYSES else {}
    return build_results({'units': units, **params}, rows,
                         config_keys=config_keys, axis_keys=axis_keys, mean_cols=mean_cols,
                         first_cols=first_cols, details=details or {},
                         row_scalars=row_scalars, view=view)


def estimate(mi=0.45, history=(0.1, 0.3, 0.5, 0.4, 0.45), best_epoch=2, units='bits',
             embeddings=None, **extra):
    """One configuration, one repeat, one network."""
    row = {'config_id': 0, 'repeat_id': 0, 'estimate': mi, 'train_mi': mi,
           'test_mi': max(history) if history else mi, **extra}
    if history is not None:
        row['test_mi_history'] = list(history)
    if best_epoch is not None:
        row['best_epoch'] = best_epoch
    details = {0: {'embeddings': {0: embeddings}}} if embeddings else None
    return make_results('estimate', [row], mean_cols=('test_mi',), units=units, details=details)


def sweep(values=(4, 8, 16, 32), means=(0.5, 0.9, 1.2, 1.25), key='embedding_dim',
          n_repeats=2, units='bits', spread=0.05):
    """One configuration per value of `key`, `n_repeats` repeats each."""
    rows = []
    for cid, (value, mean) in enumerate(zip(values, means)):
        for rid in range(n_repeats):
            offset = spread * (rid - (n_repeats - 1) / 2)
            rows.append({'config_id': cid, key: value, 'repeat_id': rid, 'estimate': mean + offset,
                         'train_mi': mean + offset, 'test_mi': mean, 'test_eval_rows': 100,
                         'test_mi_history': [mean / 2, mean]})
    return make_results('estimate', rows, config_keys=(key,), mean_cols=('test_mi',), units=units,
                        sweep_grid={key: list(values), 'repeat_id': list(range(n_repeats))})


def rigorous(fits=None, gammas=range(1, 6), units='bits', seed=0):
    """One configuration, one repeat per fit, each with its own gamma ladder."""
    fits = fits or [{'estimate': 0.55, 'estimate_error': 0.05, 'slope': -0.5, 'is_reliable': True,
                     'n_chunks_used': list(gammas)}]
    rng = np.random.default_rng(seed)
    rows, ladder = [], []
    for rid, fit in enumerate(fits):
        fit = {'n_chunks_used': list(gammas), 'slope': 0.0, **fit}
        rows.append({'config_id': 0, 'repeat_id': rid, **fit})
        for gamma in gammas:
            for chunk in range(gamma):
                ladder.append({'repeat_id': rid, 'n_chunks': gamma, 'chunk_id': chunk,
                               'train_mi': fit['estimate'] + fit.get('slope', 0) * gamma
                               + 0.01 * rng.standard_normal(), 'left_out': False})
    scalars = {0: {'estimate_error': fits[0].get('estimate_error') if len(fits) == 1 else float('nan'),
                   'n_reliable_repeats': sum(bool(f.get('is_reliable')) for f in fits)}}
    return make_results('estimate', rows, details={0: {'trainings': pd.DataFrame(ladder)}},
                        row_scalars=scalars, units=units, rigorous=True)


def difference(kind, components, mi, *, n_repeats=1, units='bits', scalars=None, **params):
    """An estimate of a quantity of several terms, ``kind`` (a name of QUANTITIES), with the values of its terms
    per repeat."""
    rows = [{'config_id': 0, 'repeat_id': rid, 'estimate': mi, **components} for rid in range(n_repeats)]
    return make_results('estimate', rows, kind=kind, mean_cols=tuple(components), units=units,
                        row_scalars={0: scalars} if scalars else None, **params)


def precision(taus=(0.0, 0.5, 1.0), mis=(1.2, 1.1, 0.9), units='bits', **info):
    rows = [{'config_id': 0, 'corruption_level': tau, 'estimate': mi} for tau, mi in zip(taus, mis)]
    details = {0: {'baseline_mi': mis[0], **info}}
    return make_results('coding_precision', rows, axis_keys=('corruption_level',), details=details, units=units)


def pairwise(matrix, units='bits', names=None):
    n = matrix.shape[0]
    rows = [{'config_id': 0, 'channel_x': i, 'channel_y': j, 'repeat_id': 0, 'estimate': float(matrix[i, j])}
            for i in range(n) for j in range(i + 1, n)]
    entry = {'estimate_matrix': matrix, 'n_channels': n}
    if names is not None:
        entry['channel_names_x'] = list(names)
        entry['channel_names_y'] = list(names)
    return make_results('pairwise', rows, axis_keys=('channel_x', 'channel_y'), details={0: entry},
                        units=units)
