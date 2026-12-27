"""One record of how rows lie in time, written where rows are built and read wherever time order matters.

Every builder of rows records their geometry (``neural_mi/data/rows.py``): the
processors their windows, the named quantities the rows they slice by offset,
transfer entropy its histories. The split's leak checks, the rigorous chunks
and the block shuffle read that record and nothing else.
"""
import re
import warnings

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.data.rows import (RowGeometry, describe_rows, offset_rows, record_rows, row_geometry, row_identity,
                                 same_rows)
from neural_mi.analysis.estimate import pair_plan
from neural_mi.data.plan import resolve_stream
from tests.plan_factory import plan_of

_MODEL = nmi.Model(embedding_dim=4, hidden_dim=8, n_layers=1)
_TRAINING = nmi.Training(max_epochs=2, batch_size=32)


def _series(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal((n, 1)), axis=0) * 0.1
    y = x + rng.standard_normal((n, 1))
    return x.astype(np.float32), y.astype(np.float32)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = fn(*args, model=_MODEL, training=kwargs.pop('training', _TRAINING), show_progress=False,
                    seed=0, **kwargs)
    return result, [str(w.message) for w in caught]


def _recorded(result):
    """The (row_step, row_span) every network of a result recorded, as one set."""
    tables = [result.repeats]
    for entry in result.details.values():
        if 'trainings' in entry:
            tables.append(entry['trainings'])
    pairs = set()
    for table in tables:
        if 'row_step' in table.columns:
            pairs |= {(float(a), float(b)) for a, b in zip(table['row_step'], table['row_span'])}
    return pairs


class TestGeometry:

    def test_offsets_on_a_raw_series_count_samples(self):
        assert offset_rows(5, 2) == RowGeometry(step=2.0, span=5.0)

    def test_rows_per_span_and_overlap(self):
        assert RowGeometry(1, 5).rows_per_span == 5 and RowGeometry(1, 5).overlapping
        assert RowGeometry(4, 4).rows_per_span == 1 and not RowGeometry(4, 4).overlapping
        assert RowGeometry(2, 5).rows_per_span == 3

    def test_no_record_means_no_known_time_order(self):
        assert row_geometry({}) is None
        assert row_geometry({'row_step': 1, 'row_span': 3}) == RowGeometry(1.0, 3.0)


class TestEveryBuilderRecordsItsRows:

    @pytest.mark.parametrize('call, expected', [
        (lambda x, y, **kw: nmi.active_information_storage(x, history_window=4, stride=2, **kw), (2.0, 5.0)),
        (lambda x, y, **kw: nmi.predictive_information(x, history_window=3, **kw), (1.0, 6.0)),
        (lambda x, y, **kw: nmi.cross_predictive_information(source=x, target=y, history_window=3, **kw), (1.0, 6.0)),
        (lambda x, y, **kw: nmi.mi(x, y, window_size=1, **kw), (1.0, 1.0)),
        (lambda x, y, **kw: nmi.mi(x, y, window_size=4, **kw), (4.0, 4.0)),
        (lambda x, y, **kw: nmi.transfer_entropy(source=x, target=y, history_window=3, stride=2, **kw), (2.0, 4.0)),
        (lambda x, y, **kw: nmi.conditional_transfer_entropy(source=x, target=y, given=y[::-1].copy(),
                                                             history_window=3, **kw),
         (1.0, 4.0)),
        (lambda x, y, **kw: nmi.mi_rate(x, y, history_window=3, half_window_x=5, **kw), (1.0, 11.0)),
        (lambda x, y, **kw: nmi.mi_rate(x, y, history_window=7, half_window_x=2, **kw), (1.0, 10.0)),
        (lambda x, y, **kw: nmi.instantaneous_exchange(x, y, history_window=3, **kw), (1.0, 4.0)),
        (lambda x, y, **kw: nmi.directed_information_rate(source=x, target=y, history_window=2, **kw), (1.0, 3.0)),
    ], ids=['ais', 'predictive', 'cross_predictive', 'instantaneous', 'block', 'transfer',
            'conditional_transfer', 'mi_rate', 'mi_rate_long_history', 'exchange', 'directed_rate'])
    def test_the_rows_of_every_temporal_quantity_are_recorded(self, call, expected):
        x, y = _series()
        result, _ = _quiet(call, x, y)
        assert _recorded(result) == {expected}

    def test_records_put_the_rows_one_step_apart(self):
        x, y = _series()
        result, _ = _quiet(nmi.mi_rate, nmi.Continuous(x), nmi.Continuous(y), history_window=1, half_window_x=1)
        assert _recorded(result) == {(1.0, 3.0)}

    def test_rows_passed_in_built_are_not_known_to_be_in_time_order(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((300, 2, 5)).astype(np.float32)
        result, _ = _quiet(nmi.mi, x, x + rng.standard_normal(x.shape).astype(np.float32))
        assert _recorded(result) == set()


class TestTheSplitReadsTheRecord:

    def test_a_gap_shorter_than_a_row_warns_for_rows_built_by_offset(self):
        # 370 rows of span 31, 37 held out in five blocks of 7: a gap of 4 rows
        # puts the nearest training row 5 samples from a held-out row, far short of a row.
        x, _ = _series(400)
        _, messages = _quiet(nmi.active_information_storage, x, history_window=30)
        assert any("Split(split_method='blocked') may let a training row and a held-out row share samples" in m
                   for m in messages)

    @pytest.mark.parametrize('step, window, gap', [(5, 5, 0), (1, 5, 2), (2, 10, 1), (1, 5, 4)])
    def test_the_warning_gives_the_largest_overlap(self, step, window, gap):
        """The nearest training row of a held-out row starts one row more than the gap away. The overlap that
        the warning gives is then the largest overlap of a held-out row with a training row, and rows that share
        no sample give no warning (60 rows that stay put, one held-out block of 10)."""
        from neural_mi.training.split import create_blocked_split
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            train, test = create_blocked_split(60, 5 / 6, 1, np.random.default_rng(0), split_gap_fraction=gap / 10,
                                               span=float(window), step=float(step))
        starts = np.arange(60) * step
        largest = max(max(0, min(starts[i], starts[j]) + window - max(starts[i], starts[j]))
                      for i in test for j in train)
        said = [float(re.search(r"can share up to (\S+?)\. Increase", str(w.message)).group(1)) for w in caught
                if "may let a training row" in str(w.message)]
        assert said == ([largest] if largest else [])

    def test_the_gap_that_the_warning_asks_for_removes_the_overlap(self):
        """The warning asks for a whole number of rows as a fraction of the block, rounded up. 30000 held-out
        rows of 8 samples, one sample apart, need a gap of 7 rows, 0.000233 of the block. The fraction that the
        warning gives leaves out at least 7 rows, so a call with it gets no warning."""
        from neural_mi.training.split import create_blocked_split

        def warned(gap_fraction):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                create_blocked_split(36000, 1 / 6, 1, np.random.default_rng(0), split_gap_fraction=gap_fraction,
                                     span=8.0, step=1.0)
            return [str(w.message) for w in caught if "may let a training row" in str(w.message)]

        asked = float(re.search(r"at least ([\d.]+)", warned(0.0)[0]).group(1))
        assert not warned(asked)

    def test_the_warning_gives_the_span_and_the_reach_of_a_row_that_moves(self):
        """A training row that moves reaches one step further than its span. The warning gives the span of a row
        as the span, says how far a moving row reaches, and counts the overlap with the reach."""
        from neural_mi.training.split import warn_if_blocked_split_leaks
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warn_if_blocked_split_leaks(0, 10, 3.0, 5.0, 0.0, moves=True)
        message = str(caught[0].message)
        assert "start 3 apart and cover 5 each" in message and "so it reaches 8" in message
        assert "can share up to 5." in message

    @pytest.mark.parametrize('block', [10, 30000, 1_000_000])
    def test_the_warning_asks_for_the_smallest_gap(self, block):
        """The fraction that the warning asks for gives the smallest whole number of rows that removes the overlap,
        7 rows of 8 samples one sample apart, for small and for large blocks."""
        from neural_mi.training.split import warn_if_blocked_split_leaks
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warn_if_blocked_split_leaks(0, block, 1.0, 8.0, 0.0)
        asked = float(re.search(r"at least ([\d.]+)", str(caught[0].message)).group(1))
        assert round(asked * block) == 7

    def test_a_random_split_of_overlapping_rows_warns(self):
        """The warning names the encoders the copies fool: in tutorial 04's windows a recurrent encoder
        and a CNN averaging over positions read a random split far above the exact value, and the MLP
        did not."""
        x, _ = _series()
        _, messages = _quiet(nmi.active_information_storage, x, history_window=4, split=nmi.Split(split_method='random'))
        leak = [m for m in messages if "Split(split_method='random') draws the held-out rows from rows that share" in m]
        assert leak and 'recurrent' in leak[0] and 'default MLP, is less exposed' in leak[0]

    def test_a_random_split_of_rows_that_share_nothing_is_quiet(self):
        x, y = _series()
        _, messages = _quiet(nmi.mi, x, y, window_size=1, split=nmi.Split(split_method='random'))
        assert not any("Split(split_method='random') draws the held-out rows" in m for m in messages)

    def test_the_split_dimensionality_shares_runs_the_same_checks(self):
        from neural_mi.analysis.dimensionality import _get_or_create_shared_split
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _get_or_create_shared_split({'row_step': 1.0, 'row_span': 50.0}, 1000)
            _get_or_create_shared_split({'row_step': 1.0, 'row_span': 50.0, 'split_method': 'random'}, 1000)
        messages = [str(w.message) for w in caught]
        assert any("Split(split_method='blocked') may let a training row" in m for m in messages)
        assert any("Split(split_method='random') draws the held-out rows from rows that share" in m for m in messages)


class TestRigorousChunks:

    @staticmethod
    def _chunker(plan, params, **kwargs):
        from neural_mi.analysis.ladder import _Chunker
        return _Chunker(plan, params, **kwargs)

    def test_recorded_rows_are_cut_in_time_order(self):
        rows, params = torch.zeros(10, 1, 3), {'row_step': 1, 'row_span': 3}
        chunker = self._chunker(plan_of(rows, rows, params), params)
        assert chunker.mode == 'blocked'
        assert [c.tolist() for c in chunker.chunks(2)] == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]

    def test_other_rows_are_cut_in_a_random_order_unless_told(self):
        np.random.seed(0)
        rows = torch.zeros(10, 1)
        assert self._chunker(plan_of(rows, rows), {}).mode == 'random'
        assert self._chunker(plan_of(rows, rows), {}, chunk_method='blocked').mode == 'blocked'

    def test_a_recording_each_chunk_windows_cannot_be_permuted(self):
        # A recording that each chunk windows is the record of a stream with its processor (data.plan.Stream).
        params = {'use_random_window_offset': True}
        x = resolve_stream(torch.zeros(200, 1), None, 'continuous', {'window_size': 5})
        assert self._chunker(pair_plan(x, x, params), params).mode == 'blocked'
        with pytest.raises(ValueError, match=r"chunk_method='random'\) cannot apply"):
            self._chunker(pair_plan(x, x, params), params, chunk_method='random')

    @pytest.mark.parametrize('call', [
        lambda x, y, **kw: nmi.active_information_storage(x, history_window=3, **kw),
        lambda x, y, **kw: nmi.mi_rate(x, y, history_window=2, half_window_x=2, **kw),
        lambda x, y, **kw: nmi.transfer_entropy(source=x, target=y, history_window=2, **kw),
    ], ids=['ais', 'mi_rate', 'transfer'])
    def test_every_temporal_quantity_is_cut_into_contiguous_chunks(self, call):
        x, y = _series(800)
        result, _ = _quiet(call, x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2], min_fit_points=2))
        assert set(result.repeats['chunk_method']) == {'blocked'}

    def test_independent_rows_are_still_permuted(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((800, 2)).astype(np.float32)
        result, _ = _quiet(nmi.mi, x, x + rng.standard_normal(x.shape).astype(np.float32), rigorous=nmi.Rigorous(n_chunks=[1, 2], min_fit_points=2))
        assert set(result.repeats['chunk_method']) == {'random'}


class TestBlockShuffle:

    @pytest.mark.parametrize('x, params, rows', [
        (torch.zeros(40, 1, 5), {'row_step': 1.0, 'row_span': 5.0}, 5),
        (torch.zeros(40, 1, 5), {'row_step': 2.0, 'row_span': 5.0}, 3),
        (torch.zeros(40, 1, 5), {}, 1),
        (torch.zeros(400, 1), {'row_step': 1.0, 'row_span': 4.0}, 4),
        ('a plan of a raw series with a window of 10 samples', {}, 10),
        (torch.zeros(400, 1), {'row_step': 1.0, 'row_span': 4.0}, 4),
    ], ids=['offset_rows', 'strided_rows', 'unknown_rows', 'transfer_series', 'series_windowed_later',
            'transfer_series_off_a_grid'])
    def test_a_block_holds_the_rows_one_row_spans(self, x, params, rows):
        from collections import OrderedDict
        from neural_mi.analysis.permutation import _window_rows
        from neural_mi.data.plan import RowPlan
        if isinstance(x, str):
            # A raw series that its processor windows later is a stream of a plan, with the window in its record.
            record = resolve_stream(torch.zeros(400, 1), None, 'continuous', {'window_size': 10})
            plan = RowPlan(OrderedDict(x=record, y=record))
        else:
            plan = plan_of(x, x, params)
        assert _window_rows(plan, params) == rows


class TestOffsetQuantity:
    """A spec with no named function runs as the named quantities do, rows' geometry included."""

    def test_a_conditional_spec_runs_with_its_geometry_and_records_the_spec(self):
        x, y = _series()
        spec = {'A': [('x', s) for s in range(-3, 0)], 'B': [('y', 0)], 'C': [('y', s) for s in range(-2, 0)]}
        result, _ = _quiet(nmi.custom_quantity, {'x': x, 'y': y}, spec, stride=2)
        assert result.settings['spec'] == spec and result.settings['function'] == 'custom_quantity'
        assert _recorded(result) == {(2.0, 4.0)}

    def test_records_of_any_name_go_onto_one_grid(self):
        x, y = _series()
        signals = {'a': nmi.Continuous(x), 'b': nmi.Continuous(y)}
        result, _ = _quiet(nmi.custom_quantity, signals, {'A': [('a', -1)], 'B': [('b', 0)]})
        assert _recorded(result) == {(1.0, 2.0)}


class TestShiftingRowsAStrideThins:
    """A shift applies wherever rows thin a series and nowhere else, and moves them by less than one
    row step: offset rows at a stride above one change phase each epoch, and windows that start one
    sample apart never move."""

    def test_the_phase_shifter_keeps_one_row_in_every_stride_at_every_phase(self):
        from neural_mi.data.shifters import RowPhaseShifter
        x = torch.arange(10, dtype=torch.float32).reshape(10, 1, 1)
        shifter = RowPhaseShifter((x, x + 100), x + 1000, 3)
        assert shifter.n_windows == 3
        for phase in range(3):
            (a, c), b = shifter.windows_at(phase)
            assert a[:, 0, 0].tolist() == [phase, phase + 3, phase + 6]
            assert c[:, 0, 0].tolist() == [v + 100 for v in a[:, 0, 0].tolist()]
            assert b[:, 0, 0].tolist() == [v + 1000 for v in a[:, 0, 0].tolist()]
        draws = {shifter.random_shift(torch.Generator().manual_seed(s)) for s in range(40)}
        assert draws == {0, 1, 2}

    def test_a_window_shift_stays_within_one_step(self):
        from neural_mi.data.shifters import WindowShifter
        generator = torch.Generator().manual_seed(0)
        tiled = WindowShifter(torch.zeros(200, 1), window_size=10, step_size=4)
        assert {tiled.random_shift(generator) for _ in range(60)} == {0, 1, 2, 3}
        dense = WindowShifter(torch.zeros(200, 1), window_size=10, step_size=1)
        assert {dense.random_shift(generator) for _ in range(20)} == {0}

    @pytest.mark.parametrize('stride, shift, phases', [(3, True, 3), (3, False, 1), (1, True, 1)],
                             ids=['strided_and_shifting', 'not_shifting', 'every_step'])
    def test_offset_rows_shift_only_where_a_stride_thins_them(self, monkeypatch, stride, shift, phases):
        from neural_mi.data.plan import RowPlan
        seen = []
        real = RowPlan.build

        def spy(self, *args, **kwargs):
            seen.append(self.phases)        # a task keeps one row in every phase of its plan
            return real(self, *args, **kwargs)
        monkeypatch.setattr(RowPlan, 'build', spy)
        x, _ = _series(900)
        training = nmi.Training(max_epochs=2, batch_size=32, use_random_window_offset=shift)
        result, _ = _quiet(nmi.active_information_storage, x, history_window=4, stride=stride, training=training)
        assert set(seen) == {phases}
        assert _recorded(result) == {(float(stride), 5.0)}

    def test_a_row_reaches_one_step_further_when_it_shifts(self):
        # 200 rows of span 5 and step 3, 20 held out in five blocks of 4: a gap of
        # 1 row puts the nearest training row 6 samples from a held-out row, enough
        # for a row of 5 that stays put and short of the 8 a shifting row reaches.
        x, _ = _series(604)
        for shift, leaks in ((False, False), (True, True)):
            training = nmi.Training(max_epochs=2, batch_size=16, use_random_window_offset=shift)
            _, messages = _quiet(nmi.active_information_storage, x, history_window=4, stride=3, training=training,
                                 split=nmi.Split(split_gap_fraction=0.25))
            assert any("Split(split_method='blocked') may let a training row" in m for m in messages) == leaks

    @pytest.mark.parametrize('params', [{'window_size': 5, 'step_size': 3},
                                        {'window_size': 0.005, 'step_fraction': 0.6, 'sample_rate': 1000.0}],
                             ids=['samples', 'seconds'])
    def test_the_step_a_shift_adds_does_not_depend_on_the_unit(self, params):
        """The same rows cut by the call, counted in samples and in seconds (a step_fraction of 0.6 is 3 of the
        5 samples): 200 rows of 5 samples every 3, whose gap of 1 row clears a row that stays put and
        is short of a shifting row's reach. The rows move by whole samples either way, so both warn."""
        x, y = _series(605)
        training = nmi.Training(max_epochs=2, batch_size=16)
        window = {key: params[key] for key in ('window_size', 'step_size', 'step_fraction') if key in params}
        clock = {key: value for key, value in params.items() if key not in window}
        _, messages = _quiet(nmi.mi, nmi.Continuous(x, **clock), nmi.Continuous(y, **clock), **window,
                             training=training, split=nmi.Split(split_gap_fraction=0.25))
        assert any("Split(split_method='blocked') may let a training row" in m for m in messages)

    def test_a_block_of_rows_built_at_every_step_holds_one_span(self):
        from neural_mi.analysis.permutation import _window_rows
        params = {'row_step': 3.0, 'row_span': 5.0, '_row_phases': 3}
        rows = torch.zeros(40, 1, 5)
        assert _window_rows(plan_of(rows, rows, params), params) == 5


class TestRowIdentity:
    """Each task reports which rows it read, so that the terms of a difference, trained in separate
    tasks, can be checked to have read the same ones (quantity.combine_terms)."""

    def test_rows_of_a_plan_carry_the_plans_identity(self):
        from neural_mi.data.plan import PAIR, RowPlan
        x, y = _series()
        params = {'use_random_window_offset': True}
        settings = {'window_size': 10, 'step_fraction': 0.5}
        plan = pair_plan(resolve_stream(x, None, 'continuous', settings), resolve_stream(y, None, 'continuous', settings),
                         params)
        dataset = plan.build(PAIR)
        identity = row_identity(dataset, params)
        assert identity == plan.identity()
        assert identity['count'] == len(dataset) and identity['origin'] == 0.0 and identity['step'] == 5.0
        assert identity['spans'] == {'x': 10.0, 'y': 10.0}

    def test_rows_built_before_the_task_are_known_by_their_count_and_record(self):
        from neural_mi.data.dataset import RowsDataset
        dataset = RowsDataset(torch.zeros(7, 1, 3), torch.zeros(7, 1, 3))
        assert row_identity(dataset, {}) == {'count': 7, 'origin': None, 'step': None, 'spans': None,
                                             'kept': None}
        params = {}
        record_rows(params, RowGeometry(step=3.0, span=3.0))
        assert row_identity(dataset, params)['step'] == 3.0

    def test_same_rows_compares_what_both_identities_know(self):
        rows = {'count': 400, 'origin': 0.05, 'step': 0.5, 'spans': {'x': 0.5, 'y': 0.5}, 'kept': 'a1'}
        assert same_rows(rows, dict(rows))
        for change in ({'count': 320}, {'origin': 40.0}, {'step': 1.0}, {'kept': 'b2'},
                       {'spans': {'x': 0.5, 'y': 1.0}}):
            assert not same_rows(rows, {**rows, **change}), change
        # X's window belongs to its term: the conditioning term's X is W.
        assert same_rows(rows, {**rows, 'spans': {'x': 1.0, 'y': 0.5}})
        assert same_rows(rows, {'count': 400, 'origin': None, 'step': None, 'spans': None, 'kept': None})

    def test_an_identity_reads_as_words(self):
        rows = {'count': 400, 'origin': 0.05, 'step': 0.5, 'spans': {'y': 0.5}, 'kept': None}
        assert describe_rows(rows) == '400 rows starting at 0.05, one every 0.5, Y over 0.5'
        assert describe_rows({'count': 7, 'origin': None, 'step': None, 'spans': None}) == '7 rows'
