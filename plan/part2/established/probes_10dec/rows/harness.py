"""Harness: records what the Trainer receives (rows, split, evaluated rows, rows after each shift)."""
import warnings, sys
import numpy as np, torch
warnings.filterwarnings('ignore')
import neural_mi as nmi
import neural_mi.training.trainer as T
from neural_mi.data.dataset import RowsDataset

REC = []


def _install():
    if getattr(T, '_probe_installed', False):
        return
    T._probe_installed = True
    orig_split, orig_eval, orig_train, orig_replace = T.split_rows, T.evaluated_rows, T.Trainer.train, RowsDataset.replace_rows

    def split_rows(n, settings, rows=None, shifter=None, rng=np.random):
        tr, te = orig_split(n, settings, rows, shifter, rng)
        REC[-1]['split'] = (np.asarray(tr), np.asarray(te))
        REC[-1]['geom'] = rows
        REC[-1]['settings'] = dict(settings)
        return tr, te

    def evaluated_rows(train_idx, test_idx, settings, rows=None, rng=np.random):
        out = orig_eval(train_idx, test_idx, settings, rows, rng)
        REC[-1]['eval'] = tuple(None if o is None else np.asarray(o) for o in out)
        return out

    def train(self, dataset, settings):
        def snap(d):
            x = d.x_data
            if isinstance(x, tuple):
                x = x[0]
            return x.detach().clone().numpy(), d.y_data.detach().clone().numpy()
        REC.append({'n': len(dataset), 'initial': snap(dataset), 'shifts': [], 'moves': getattr(dataset.shifter, 'moves', None)})
        dataset._rec = REC[-1]
        dataset._snap = snap
        return orig_train(self, dataset, settings)

    def replace_rows(self, x, y):
        orig_replace(self, x, y)
        rec = getattr(self, '_rec', None)
        if rec is not None:
            rec['shifts'].append(self._snap(self))

    T.split_rows, T.evaluated_rows, T.Trainer.train, RowsDataset.replace_rows = split_rows, evaluated_rows, train, replace_rows


def probe(x, y, epochs=3, fn=None, **kw):
    """Run nmi.mi with a tiny network and return the list of Trainer records."""
    _install()
    REC.clear()
    kw.setdefault('training', nmi.Training(max_epochs=epochs, patience=1000))
    kw.setdefault('model', nmi.Model(embedding_dim=2, hidden_dim=8))
    kw.setdefault('seed', 0)
    kw.setdefault('show_progress', False)
    kw.setdefault('device', 'cpu')
    f = fn or nmi.mi
    res = f(x, y, **kw) if y is not None else f(x, **kw)
    return res, list(REC)


def first_sample(rows):
    """rows: (n, C, W) -> first value of channel 0 of every row"""
    return rows[:, 0, 0]


def sample_sets(rows):
    """per row: set of values (channel 0)"""
    return [set(np.round(r[0]).astype(np.int64).tolist()) for r in rows]
