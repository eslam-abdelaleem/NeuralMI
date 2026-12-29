# tests/test_split.py
"""The rows that a network trains on and the rows that are held out."""
import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.exceptions import InsufficientDataError
from neural_mi.training.split import (create_blocked_split, create_random_split, held_out_rows,
                                      rows_to_fill_a_batch, select_eval_indices)
from tests.helpers import FAST, KSG, noisy_copy, quietly, with_warnings


def blocks(indices):
    """Lists of indices that follow each other."""
    indices = np.sort(indices)
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


class TestTheBlockedSplit:
    def test_the_held_out_rows_are_blocks_with_a_gap_on_each_side(self):
        train, held_out = create_blocked_split(1000, 0.9, 5, np.random.default_rng(0), 0.5)[:2]
        parts = blocks(held_out)
        assert len(held_out) == 100 and [len(part) for part in parts] == [20] * 5
        for part in parts:
            assert not set(range(part[0] - 10, part[-1] + 11)) & set(train)

    def test_the_seed_of_the_call_sets_the_blocks(self):
        first, same, other = (create_blocked_split(1000, 0.9, 5, np.random.default_rng(s), 0.5)[1] for s in (0, 0, 1))
        assert np.array_equal(first, same) and not np.array_equal(first, other)


def test_the_random_split_divides_all_rows():
    train, held_out = create_random_split(1000, 0.8, np.random.default_rng(0))[:2]
    assert len(held_out) == 200 and sorted([*train, *held_out]) == list(range(1000))


@pytest.mark.parametrize('rows', [
    np.arange(0, 20000, 2), np.r_[np.arange(0, 10000, 2), np.arange(10000, 20000)],
    create_blocked_split(20000, 0.9, 5, np.random.default_rng(0), 0.5)[0]],
    ids=['every second row', 'single rows and one long stretch', 'the training rows of a blocked split'])
def test_the_evaluated_rows_cover_the_whole_recording(rows):
    """Up to the end of each stretch of rows, an evaluation of 1000 rows reads the share of the rows up to there."""
    chosen = np.sort(select_eval_indices(rows, 1000, True, np.random.RandomState(0)))
    ends = np.array([stretch[-1] for stretch in blocks(rows)])
    read, share = (np.searchsorted(part, ends, side='right') / len(part) for part in (chosen, rows))
    assert len(set(chosen)) == 1000 and set(chosen) <= set(rows) and np.abs(read - share).max() <= 1 / 1000


def test_the_number_of_rows_whose_held_out_part_fills_a_batch():
    n = rows_to_fill_a_batch(64, 0.9)
    assert held_out_rows(n, 0.9) == 64 > held_out_rows(n - 1, 0.9)


class TestInACall:
    def test_the_rows_of_the_caller(self):
        """Y repeats X in the first 300 rows and is noise in the others. The held-out value reads the rows named."""
        x, y = noisy_copy(n=600, n_channels=1, noise=0.1)
        y[300:] = np.random.default_rng(9).standard_normal((300, 1))
        call = {**FAST, 'training': nmi.Training(max_epochs=40, batch_size=64)}
        values = [quietly(nmi.mi, x, y, split=nmi.Split(train_indices=np.arange(0, 250), test_indices=test), **call)
                  .repeats['test_mi'][0] for test in (np.arange(250, 300), np.arange(300, 350))]
        assert values[0] > 0.5 > 0.1 > values[1]

    def test_rows_that_are_in_both_parts_give_a_warning(self):
        x, y = noisy_copy(n=300)
        for form, grid in ((np.asarray, None), (list, {'embedding_dim': [2, 4]})):
            split = nmi.Split(train_indices=form(range(200)), test_indices=form(range(150, 300)))
            _, texts = with_warnings(nmi.mi, x, y, split=split, sweep_grid=grid, **FAST)
            assert any('share 50 rows' in text for text in texts)

    def test_a_random_split_of_windows_that_overlap_gives_a_warning(self):
        x, y = noisy_copy(n=600)
        split = nmi.Split(split_method='random')
        _, texts = with_warnings(nmi.mi, x, y, window_size=10, step_size=2, split=split, **FAST)
        assert any("split_method='random'" in text for text in texts)

    def test_a_gap_shorter_than_a_window_gives_a_warning_with_the_gap_that_is_long_enough(self):
        x, y = noisy_copy(n=2000)
        call = dict(window_size=20, step_size=1, **FAST)
        _, texts = with_warnings(nmi.mi, x, y, split=nmi.Split(split_gap_fraction=0.1), **call)
        assert any('split_gap_fraction' in text for text in texts)
        _, texts = with_warnings(nmi.mi, x, y, split=nmi.Split(split_gap_fraction=1.0), **call)
        assert not any('split_gap_fraction' in text for text in texts)

    def test_an_estimator_without_a_network_holds_out_no_rows(self):
        row = nmi.mi(*noisy_copy(n=300), **KSG).repeats.iloc[0]
        assert row['test_eval_rows'] == 0 and row['train_eval_rows'] == 300

    def test_a_split_without_a_row_to_train_on_stops(self):
        with pytest.raises((InsufficientDataError, ValueError), match='train_fraction'):
            quietly(nmi.mi, *noisy_copy(n=20), split=nmi.Split(split_method='random', train_fraction=0.01), **FAST)
