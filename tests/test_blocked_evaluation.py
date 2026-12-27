# tests/test_blocked_evaluation.py
"""Which rows the trainer evaluates, and how a set larger than max_eval_rows is evaluated.

One evaluation scores every pair of its rows, so its memory grows with the
square of the rows. Up to max_eval_rows rows nothing changes. Above it, a set
is evaluated in blocks of at most max_eval_rows whose values are averaged,
which keeps the bound and ceiling of one block and the precision of all the
rows. The held-out rows are drawn once, right after the split, and every epoch
scores the same ones.
"""
import math

import numpy as np
import pytest

from neural_mi.validation import check_values
import torch

import neural_mi as nmi
from neural_mi.defaults import base_settings
from neural_mi.data.dataset import RowsDataset
from neural_mi.estimators import infonce_lower_bound
from neural_mi.models.critics import SeparableCritic
from neural_mi.models.embeddings import MLP
from neural_mi.training.trainer import Trainer
from neural_mi.training.split import held_out_rows


def _trainer():
    torch.manual_seed(0)
    net = MLP(input_dim=3, hidden_dim=8, embedding_dim=4, n_layers=1)
    trainer = Trainer(SeparableCritic(encoder=net), infonce_lower_bound,
                      torch.optim.Adam(net.parameters(), lr=1e-3), torch.device('cpu'))
    trainer.model.eval()          # as during evaluation: spectral norm stops updating, so scores are repeatable
    return trainer


def _rows(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=g)
    return x, x + 0.5 * torch.randn(n, 3, generator=g)


class TestSafeEvalMi:

    def test_small_sets_are_one_evaluation(self):
        trainer = _trainer()
        x, y = _rows(40)
        assert trainer.evaluate(x, y, 40) == pytest.approx(trainer._eval_mi(x, y))

    def test_large_train_side_sets_average_interleaved_blocks(self):
        trainer = _trainer()
        x, y = _rows(10)
        blocks = [torch.arange(b, 10, 3) for b in range(3)]           # sizes 4, 3, 3
        expected = np.average([trainer._eval_mi(x[i], y[i]) for i in blocks], weights=[len(i) for i in blocks])
        assert trainer.evaluate(x, y, 4) == pytest.approx(expected)

    def test_every_row_is_scored_in_blocks(self, monkeypatch):
        """An evaluation scores every row, never a random subset, so two evaluations of the same rows agree."""
        trainer = _trainer()
        sizes = []
        evaluate = trainer._eval_mi
        monkeypatch.setattr(trainer, '_eval_mi', lambda x, y: sizes.append(len(x)) or evaluate(x, y))
        trainer.evaluate(*_rows(10), 4)
        assert sizes == [4, 3, 3]


class TestTrainSubsetSize:

    def _train(self, **kwargs):
        x, y = _rows(400, seed=1)
        return _trainer().train(RowsDataset(x, y), base_settings(dict(max_epochs=2, batch_size=32, split_method='random', units='nats', verbose=False, show_progress=False, **kwargs))).results

    def test_default_is_unchanged(self):
        results = self._train(max_eval_rows=50)
        assert results['train_eval_rows'] == 50 and results['n_train_eval_blocks'] == 1
        assert results['train_mi_ceiling'] == pytest.approx(math.log(50))

    def test_full_evaluates_every_training_row_in_blocks(self, caplog):
        with caplog.at_level('INFO', logger='neural_mi'):
            results = self._train(max_eval_rows=50, train_eval_rows='full')
        n_train = 360                                                   # train_fraction 0.9 of 400
        assert results['train_eval_rows'] == n_train
        assert results['n_train_eval_blocks'] == math.ceil(n_train / 50)
        per_block = math.ceil(n_train / results['n_train_eval_blocks'])
        assert results['train_mi_ceiling'] == pytest.approx(math.log(per_block))
        assert 'evaluated on all 360 rows' in caplog.text

    def test_unrecognised_string_raises(self):
        """A call refuses a word that the setting does not take before any work."""
        with pytest.raises(ValueError, match=r"nmi.Evaluation\(train_eval_rows=...\) must be a whole number of at "
                                             r"least 1, 'full' or None. It is 'all'."):
            check_values(settings={'train_eval_rows': 'all'})


class TestHeldOutRows:
    """The held-out rows are fixed once per run, follow the split, and can be all of them.
    The training subset follows the split the same way."""

    N = 2000          # rows; y carries each row's index so the rows of every evaluation can be read back

    def _data(self):
        x = torch.randn(self.N, 3)
        return RowsDataset(x, torch.stack([torch.arange(self.N, dtype=torch.float32) / self.N, x[:, 0]], 1))

    def _held_out_rows(self, monkeypatch, n_held_out_eval, **kwargs):
        """Train once and return the rows of every evaluation of n_held_out_eval rows (the held-out
        ones, told apart by their count), the results, and the trainer."""
        seen, n = [], self.N
        evaluate = Trainer._eval_blocks

        def spy(trainer, x, y, max_samples):
            if len(y) == n_held_out_eval:
                seen.append(np.sort(np.rint(y[:, 0].numpy() * n).astype(int)))
            return evaluate(trainer, x, y, max_samples)

        monkeypatch.setattr(Trainer, '_eval_blocks', spy)
        net = MLP(input_dim=3, hidden_dim=8, embedding_dim=4, n_layers=1)
        y_net = MLP(input_dim=2, hidden_dim=8, embedding_dim=4, n_layers=1)
        trainer = Trainer(SeparableCritic(encoder=net, encoder_y=y_net), infonce_lower_bound,
                          torch.optim.Adam(list(net.parameters()) + list(y_net.parameters()), lr=1e-3),
                          torch.device('cpu'), split_seed=3)
        kwargs = {'max_epochs': 3, 'batch_size': 64, 'max_eval_rows': 100,
                  'units': 'nats', 'verbose': False, 'show_progress': False, **kwargs}
        run = trainer.train(self._data(), base_settings(dict(**kwargs)))
        return seen, run.results, run

    def test_every_epoch_scores_the_same_rows(self, monkeypatch):
        seen, _, _ = self._held_out_rows(monkeypatch, 100, train_eval_rows=150)
        assert len(seen) == 4                                           # three epochs and the final value
        assert all(np.array_equal(seen[0], other) for other in seen[1:])

    def test_rows_do_not_depend_on_other_settings(self, monkeypatch):
        first, _, _ = self._held_out_rows(monkeypatch, 100, train_eval_rows=150)
        second, _, _ = self._held_out_rows(monkeypatch, 100, train_eval_rows='full')
        assert np.array_equal(first[0], second[0])

    @pytest.mark.parametrize('split_method, contiguous', [('blocked', True), ('random', False)])
    def test_rows_follow_the_split(self, monkeypatch, split_method, contiguous):
        seen, _, _ = self._held_out_rows(monkeypatch, 100, train_eval_rows=150, split_method=split_method)
        runs = np.sum(np.diff(seen[0]) > 1) + 1
        assert (runs == 5) if contiguous else (runs > 20)               # one stretch per held-out block

    @pytest.mark.parametrize('split_method, contiguous', [('blocked', True), ('random', False)])
    def test_training_subset_follows_the_split_too(self, monkeypatch, split_method, contiguous):
        seen, _, run = self._held_out_rows(monkeypatch, 150, train_eval_rows=150, split_method=split_method)
        runs = np.sum(np.diff(seen[-1]) > 1) + 1                        # the reported value's rows
        train = np.sort(run.train_rows)
        starts = train[np.r_[0, np.flatnonzero(np.diff(train) > 1) + 1]]
        drawn_from = len(np.unique(np.searchsorted(starts, seen[-1], side='right')))
        # One stretch per training segment it draws from. A segment of a few rows
        # between two held-out blocks can get no share of 150 rows.
        assert (runs == drawn_from) if contiguous else (runs > 20)

    def test_full_evaluates_every_held_out_row_in_blocks(self, monkeypatch, caplog):
        n_test = held_out_rows(self.N, 0.9)                              # the blocked split's held-out rows
        with caplog.at_level('INFO', logger='neural_mi'):
            seen, results, _ = self._held_out_rows(monkeypatch, n_test, test_eval_rows='full', train_eval_rows=150)
        assert len(seen) == 4 and len(seen[0]) == n_test
        assert results['test_eval_rows'] == n_test and results['n_test_eval_blocks'] == 2
        assert results['test_mi_ceiling'] == pytest.approx(math.log(100))
        assert f'The held-out MI is evaluated on all {n_test} rows in 2 blocks' in caplog.text

    def test_more_rows_than_there_are_gives_a_warning(self, monkeypatch):
        n_test = held_out_rows(self.N, 0.9)
        with pytest.warns(UserWarning) as caught:
            seen, results, _ = self._held_out_rows(monkeypatch, n_test, test_eval_rows=n_test + 1,
                                                   train_eval_rows=150)
        assert [str(w.message) for w in caught if 'test_eval_rows' in str(w.message)] == [
            f"Evaluation(test_eval_rows={n_test + 1}) exceeds the {n_test} held-out rows, so the evaluation reads "
            f"{n_test}."]
        assert len(seen[0]) == results['test_eval_rows'] == n_test

    def test_unrecognised_string_raises(self):
        """A call refuses a word that the setting does not take before any work."""
        with pytest.raises(ValueError, match=r"nmi.Evaluation\(test_eval_rows=...\) must be a whole number of at "
                                             r"least 2, 'full' or None. It is 'all'."):
            check_values(settings={'test_eval_rows': 'all'})


def test_full_reaches_run_and_is_reported_per_repeat():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((600, 2))
    y = x + rng.standard_normal((600, 2))
    result = nmi.mi(x, y, model=nmi.Model(embedding_dim=4, hidden_dim=8),
                    training=nmi.Training(max_epochs=1, batch_size=64), seed=0, show_progress=False, verbose=False,
                    evaluation=nmi.Evaluation(max_eval_rows=100, train_eval_rows='full', test_eval_rows='full'))
    run = result.repeats.iloc[0]
    assert run['train_eval_rows'] > 100 and run['n_train_eval_blocks'] == math.ceil(run['train_eval_rows'] / 100)
    assert run['test_eval_rows'] == held_out_rows(600, 0.9) and run['n_test_eval_blocks'] == 1
