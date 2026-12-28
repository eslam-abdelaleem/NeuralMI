# tests/test_rigorous.py
"""The correction for the finite number of samples (``rigorous=True``).

The call estimates the information on chunks of the data. gamma is the number of chunks. The estimate grows with
gamma, because each chunk has fewer rows. The intercept of a line at gamma = 0 is the value for infinite data.
"""
import numpy as np
import pandas as pd
import pytest

import neural_mi as nmi
from neural_mi.analysis.ladder import fit_ladder
from neural_mi.data import create_dataset
from neural_mi.defaults import rigorous_settings
from neural_mi.exceptions import InsufficientDataError
from tests.helpers import FAST, GAUSSIAN, KSG, noisy_copy, quietly, with_warnings


def ladder(values, noise=0.0, seed=0):
    """One estimate for each chunk at each gamma. ``values`` gives the information at a gamma."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([{'gamma': g, 'train_mi': values(g) + noise * rng.standard_normal()}
                         for g in range(1, 11) for _ in range(g)])


def fit(rungs, **settings):
    return with_warnings(fit_ladder, rungs, rigorous_settings(settings), 'This fit: ')


class TestTheFit:
    def test_a_straight_ladder_gives_its_intercept(self):
        out, texts = fit(ladder(lambda g: 1.0 + 0.05 * g, noise=0.005))
        assert out['estimate'] == pytest.approx(1.0, abs=0.01) and out['slope'] == pytest.approx(0.05, abs=0.002)
        assert out['is_reliable'] and out['estimate_error'] < 0.02 and texts == []

    def test_a_curve_is_cut_where_it_bends(self):
        """The largest values of gamma leave the fit until the rest is straight."""
        out, _ = fit(ladder(lambda g: 1.0 + 0.05 * g + 0.04 * max(g - 6, 0) ** 2, noise=0.002))
        assert max(out['n_chunks_used']) <= 7 and out['estimate'] == pytest.approx(1.0, abs=0.02)

    def test_a_ladder_that_bends_everywhere_is_not_reliable(self):
        out, texts = fit(ladder(lambda g: 0.3 * g ** 2, noise=0.001))
        assert not out['is_reliable'] and texts

    def test_a_rung_that_produced_nothing_is_left_out_and_counted(self):
        rungs = ladder(lambda g: 1.0 + 0.05 * g, noise=0.005)
        rungs.loc[rungs.index[-1], 'train_mi'] = 0.0
        out, texts = fit(rungs)
        assert out['n_zero_chunks'] == 1 and out['estimate'] == pytest.approx(1.0, abs=0.01)
        assert any('produced nothing' in text for text in texts)

    def test_a_ladder_that_produced_nothing_gives_zero_and_is_not_reliable(self):
        out, texts = fit(ladder(lambda g: 0.0))
        assert out['estimate'] == 0 and not out['is_reliable']
        assert any('every rung of the gamma ladder produced nothing' in text for text in texts)

    def test_a_line_that_depends_on_the_estimate_of_all_rows_is_not_reliable(self):
        rungs = ladder(lambda g: 1.0 + 0.05 * g, noise=0.005)
        rungs.loc[rungs['gamma'] == 1, 'train_mi'] = 1.6
        out, texts = fit(rungs)
        assert out['leverage'] > 0.2 and not out['is_reliable'] and any('warn_leverage_above' in t for t in texts)

    def test_the_confidence_level_widens_the_error(self):
        rungs = ladder(lambda g: 1.0 + 0.05 * g, noise=0.02)
        wide, narrow = (fit(rungs, confidence_level=level)[0]['estimate_error'] for level in (0.95, 0.68))
        assert wide > 1.5 * narrow


class TestInACall:
    def test_the_chunks_divide_the_rows(self):
        r = quietly(nmi.mi, *noisy_copy(n=1200), rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4]), **KSG)
        rows = r.details[0]['trainings'].groupby('n_chunks')['train_eval_rows']
        assert rows.size().to_dict() == {1: 1, 2: 2, 3: 3, 4: 4} and set(rows.sum()) == {1200}

    def test_a_chunk_of_a_recording_is_one_stretch_of_time(self):
        """The windows of a chunk are windows of the whole recording."""
        plan = create_dataset(np.arange(1000.0)[:, None], window_size=10).plan
        whole = plan.rows()['windows']['x']
        parts = [plan.cut(np.arange(len(plan) // 2)), plan.cut(np.arange(len(plan) // 2, len(plan)))]
        joined = np.concatenate([np.asarray(part.rows()['windows']['x']) for part in parts])
        np.testing.assert_array_equal(joined, np.asarray(whole))

    @pytest.mark.parametrize('settings, chunks', [({'window_size': 2}, 'blocked'), ({}, 'random')],
                             ids=['a recording', 'rows of the caller'])
    def test_a_chunk_is_a_stretch_of_a_recording_and_a_random_part_of_other_rows(self, settings, chunks):
        r = quietly(nmi.mi, *noisy_copy(n=600), rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **settings, **KSG)
        assert r.repeats['chunk_method'][0] == chunks

    @pytest.mark.parametrize('call', [
        lambda x, y, w, **s: nmi.conditional_mi(x, y, given=w, **s),
        lambda x, y, w, **s: nmi.transfer_entropy(source=x, target=y, history_window=1, **s),
        lambda x, y, w, **s: nmi.interaction_information(x, y, w, **s),
        lambda x, y, w, **s: nmi.mi(np.hstack([x, y, w]), pairwise=True, **s)],
        ids=['conditional', 'transfer', 'interaction', 'pairs'])
    def test_every_kind_of_quantity(self, call):
        x, y = noisy_copy(n=1200, n_channels=1)
        w = np.random.default_rng(5).standard_normal((1200, 1))
        r = quietly(call, x, y, w, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3, 4, 5]), **GAUSSIAN)
        assert r.dataframe['estimate_error'].notna().all() and (r.repeats['n_tasks'] == 15).all()

    def test_a_network_for_each_chunk(self):
        r = quietly(nmi.mi, *noisy_copy(n=600, noise=0.3), rigorous=nmi.Rigorous(n_chunks=[1, 2]),
                    **{**FAST, 'training': nmi.Training(max_epochs=15, batch_size=64)})
        assert len(r.details[0]['trainings']) == 3

    @pytest.mark.parametrize('grid, start', [
        ({'lag': [1, 2]}, "Fit for {'lag': 1}: "),
        ({'sweep_grid': {'window_size': [2, 3]}, 'n_repeats': 2}, "Fit for {'window_size': 2, 'repeat_id': 0}: ")],
        ids=['lags', 'windows and repeats'])
    def test_a_message_of_a_fit_names_the_values_of_its_grid(self, grid, start):
        """The first fit of the call speaks. The library counts the messages of the others."""
        _, texts = with_warnings(nmi.mi, *noisy_copy(n=600), **grid, **GAUSSIAN,
                                 rigorous=nmi.Rigorous(n_chunks=[1, 2, 3], min_fit_points=10))
        fits = [text for text in texts if text.startswith('Fit for') and 'times in this call' not in text]
        assert fits and all(text.startswith(start) for text in fits)

    def test_more_chunks_than_rows_stop(self):
        with pytest.raises((InsufficientDataError, ValueError), match='n_chunks'):
            quietly(nmi.mi, *noisy_copy(n=8), rigorous=nmi.Rigorous(n_chunks=[1, 2, 30]), **GAUSSIAN)
