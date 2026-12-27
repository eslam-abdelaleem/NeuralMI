# tests/test_offsets_of_the_rows.py
"""The offset of the windows keeps every signal paired.

At each epoch the windows of the training rows start one offset later (``Training(use_random_window_offset=True)``).
The offset is a whole number of the periods of every signal that a window reads by its samples, so every moved row
keeps the pairing of its unmoved form. Spike times and a signal read with an interpolation follow any time. Where no
time inside one step but 0 is such an offset, the plan does not move its rows, on both routes and in both orders of
the signals, and the call says so.
"""
import warnings
from collections import OrderedDict

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.data.grid import offsets_inside, sample_clock
from neural_mi.data.plan import RowPlan, resolve_stream
from neural_mi.data.shifters import RowPhaseShifter

SECONDS = 4.0


def _sampled(rate, start=0.0, interpolation=None):
    """A continuous stream whose every sample holds its own time in ms."""
    n = int(round(SECONDS * rate))
    stamps = start + np.arange(n) / rate
    params = {'window_size': None}
    if interpolation is not None:
        params['interpolation_method'] = interpolation
    return 'continuous', (1000.0 * stamps)[:, None], stamps, params


def _spikes(rate=37.0):
    """A stream of the spike times of one neuron, with irregular gaps."""
    times = np.cumsum(np.random.default_rng(0).exponential(1.0 / rate, int(2 * SECONDS * rate)))
    return 'spike', [times[times < SECONDS]], None, {}


def _labels(rate, start=0.0):
    """A categorical stream whose every label is its sample number modulo 50, on a clock of ``rate``."""
    n = int(round(SECONDS * rate))
    return 'categorical', (np.arange(n) % 50)[:, None], start + np.arange(n) / rate, {}


def _plan(streams, window, step=None):
    resolved = OrderedDict()
    for name, (kind, data, stamps, params) in streams.items():
        settings = {k: v for k, v in params.items() if v is not None}
        settings['window_size'] = window
        if step is not None:
            settings['step_size'] = step
        resolved[name] = resolve_stream(data, stamps, kind, settings)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plan = RowPlan(resolved, shift=True)
        rows = plan.rows()
    return plan, rows


def _first_time(kind, window):
    """The time in ms at which each row of a stream starts: the first value of a continuous row."""
    values = np.asarray(window)
    return values[:, 0, 0] if kind == 'continuous' else None


# Pairs of clocks with an offset of whole periods other than 0 inside one step.
CASES = {
    'one rate': (OrderedDict(x=_sampled(100), y=_sampled(100)), 0.1),
    'a clock 3.3 periods late': (OrderedDict(x=_sampled(100), y=_sampled(100, start=0.033)), 0.1),
    '100 Hz and 50 Hz': (OrderedDict(x=_sampled(100), y=_sampled(50)), 0.1),
    '100 Hz and 20 Hz': (OrderedDict(x=_sampled(100), y=_sampled(20)), 0.5),
    '1 kHz and 100 Hz': (OrderedDict(x=_sampled(1000), y=_sampled(100)), 0.1),
    '100 Hz and 25 Hz with a linear Y': (OrderedDict(x=_sampled(100), y=_sampled(25, interpolation='linear')), 0.1),
}


class TestTheOffsetsKeepTheSignalsPaired:

    @pytest.mark.parametrize('order', ['x first', 'y first'])
    @pytest.mark.parametrize('case', list(CASES))
    def test_every_offset_keeps_the_distance_of_the_unmoved_rows(self, case, order):
        streams, window = CASES[case]
        if order == 'y first':
            streams = OrderedDict(reversed(list(streams.items())))
        plan, rows = _plan(streams, window)
        offsets = plan.offsets()
        shifter = rows['shifter']
        base = shifter.windows_at(0)
        names = list(streams)
        drawn = offsets if offsets is not None else list(np.linspace(0.0, float(plan.step), 7, endpoint=False))
        for offset in drawn:
            shift = (int(round(offset / shifter.periods[shifter.reference])) if plan.route == 'unfold' else offset)
            moved = shifter.windows_at(shift)
            # A stream read with an interpolation holds the values of its slots, so the test reads the streams of
            # samples. Each moves by the offset, so the distance between two rows of the same index stays.
            distance = [_first_time('continuous', moved[name]) - _first_time('continuous', base[name])
                        for name in names if 'interpolation_method' not in streams[name][3]]
            assert np.allclose(distance, distance[0], atol=1e-6), (case, order, offset)

    @pytest.mark.parametrize('case', list(CASES))
    def test_the_offsets_do_not_depend_on_the_order(self, case):
        streams, window = CASES[case]
        one = _plan(streams, window)[0].offsets()
        other = _plan(OrderedDict(reversed(list(streams.items()))), window)[0].offsets()
        assert (one is None and other is None) or np.allclose(one, other)

    def test_the_offsets_are_whole_multiples_of_every_period(self):
        plan, _ = _plan(OrderedDict(x=_sampled(100), y=_sampled(20)), 0.5)
        assert np.allclose(plan.offsets(), np.arange(10) * 0.05)


# Six plans whose only offset of whole periods inside one step is 0, on both routes.
WITHOUT = {
    'a clock 3.3 periods late, a window of one sample': (OrderedDict(x=_sampled(100), y=_sampled(100, start=0.033)),
                                                         0.01, None),
    '100 Hz and 20 Hz': (OrderedDict(x=_sampled(100), y=_sampled(20)), 0.05, None),
    '100 Hz and 30 Hz': (OrderedDict(x=_sampled(100), y=_sampled(30)), 0.1, None),
    '30 Hz and 1 kHz': (OrderedDict(x=_sampled(30), y=_sampled(1000)), 0.1, None),
    '100 Hz and 50 Hz with a step of 0.02': (OrderedDict(x=_sampled(100), y=_sampled(50)), 0.1, 0.02),
    'spike times and 20 Hz': (OrderedDict(x=_spikes(), y=_sampled(20)), 0.05, None),
}


class TestTheLargestShift:
    """The split counts the rows that share samples with the largest shift that the shifter of the rows gives. This
    shift is in the unit of the rows."""

    @staticmethod
    def _drawn(shifter):
        generator = torch.Generator().manual_seed(0)
        return {shifter.random_shift(generator) for _ in range(2000)}

    @pytest.mark.parametrize('case', CASES)
    def test_it_is_the_largest_offset_of_the_plan(self, case):
        plan, rows = _plan(*CASES[case])
        assert len(self._drawn(rows['shifter'])) == len(plan.offsets()) > 1
        for shifter in (rows['shifter'], plan.build().shifter):
            assert shifter.largest_shift == pytest.approx(max(plan.offsets()))
        assert rows['shifter'].largest_shift < plan.step

    def test_spike_times_move_by_any_time_inside_one_step(self):
        """No draw reaches the step itself, and the draws come as close to it as the generator allows."""
        plan, rows = _plan(OrderedDict(x=_spikes(), y=_spikes(23.0)), 0.5)
        assert plan.offsets() is None
        assert rows['shifter'].largest_shift == plan.step == 0.5
        assert 0.49 < max(self._drawn(rows['shifter'])) < 0.5

    @pytest.mark.parametrize('phases', [1, 2, 5])
    def test_rows_that_a_stride_thins_move_to_the_last_phase(self, phases):
        shifter = RowPhaseShifter(torch.zeros(60, 1, 3), torch.zeros(60, 1, 1), phases)
        assert self._drawn(shifter) == set(range(phases)) and shifter.largest_shift == phases - 1


class TestWithoutAnOffsetOfWholePeriods:
    """Where no time inside one step but 0 is a whole number of every period, every other offset would move one signal
    against another. The plan moves no row, keeps no step at its end and has no shifter, on both routes and in both
    orders of the signals."""

    @pytest.mark.parametrize('order', ['x first', 'y first'])
    @pytest.mark.parametrize('case', list(WITHOUT))
    def test_the_plan_moves_no_row(self, case, order):
        streams, window, step = WITHOUT[case]
        if order == 'y first':
            streams = OrderedDict(reversed(list(streams.items())))
        plan, rows = _plan(streams, window, step)
        assert plan.offsets() == [0.0] and not plan.shift and rows['shifter'] is None

    def test_the_two_orders_read_the_same_rows_and_say_the_same(self):
        from neural_mi.data import create_dataset
        rng = np.random.default_rng(0)
        x, y = nmi.Continuous(rng.normal(size=(400, 1)), sample_rate=100), nmi.Continuous(rng.normal(size=(80, 1)),
                                                                                          sample_rate=20)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            one, other = create_dataset(x, y, window_size=0.05), create_dataset(y, x, window_size=0.05)
        assert np.array_equal(np.asarray(one.x_data), np.asarray(other.y_data))
        assert np.array_equal(np.asarray(one.y_data), np.asarray(other.x_data))
        said = [[line for line in TestWhatTheCallSays._logged(lambda: nmi.mi(a, b, window_size=0.05,
                                                                              **TestWhatTheCallSays.FAST))[0]
                 if 'inside one step' in line] for a, b in ((x, y), (y, x))]
        assert said[0] == said[1] == [
            "No time inside one step of 0.05 but 0 is a whole number of the periods of every signal that the call "
            "reads by its samples, so the rows do not move. An interpolation reads a signal at any time, as in "
            "nmi.Continuous(data, interpolation_method='linear'), and lets the rows move."]


class TestRowsOneSampleApart:
    """Rows cut by sample number that start one sample apart draw the offset 0 alone. The plan keeps no step at its
    end and does not move."""

    def test_the_rows_do_not_move(self):
        streams = OrderedDict(x=_sampled(100), y=_sampled(100))
        plan, rows = _plan(streams, 0.01)
        assert plan.route == 'unfold'
        assert plan.offsets() == [0.0] and not plan.shift and rows['shifter'] is None


class TestTheNumberOfTheOffsets:
    """A plan draws as many offsets as a window of one step contains samples (``grid.samples_in``). A step within a
    hundredth of a period of a whole number of periods counts as that number, because the period of time stamps with
    jitter is measured. Such stamps therefore draw the offsets of exact stamps."""

    @pytest.mark.parametrize('unit, step, count', [
        (1.0, 1.0, 1), (0.9996, 1.0, 1), (1.0004, 1.0, 1), (0.9996, 5.0, 5), (1.0, 5.009, 5), (1.0, 5.02, 6),
        (0.04, 0.5, 13), (1.0, 0.5, 1), (0.01, 0.1, 10)])
    def test_they_are_the_samples_of_one_step(self, unit, step, count):
        assert offsets_inside(unit, step) == [k * unit for k in range(count)]

    @pytest.mark.parametrize('step', [1.0, 2.0, 2.5, 5.0])
    @pytest.mark.parametrize('two', [False, True], ids=['one signal', 'two signals'])
    def test_stamps_with_jitter_draw_the_offsets_of_exact_stamps(self, step, two):
        """One sample for each unit of time, with a jitter of up to 0.2. The measured periods lie on both sides of 1.
        The two recordings have a jitter of their own."""
        names, periods = ('x', 'y') if two else ('x',), []

        def plan_of(jitter, seed=0):
            rng = np.random.default_rng(seed)
            stamps = {name: np.arange(1000.0) + rng.uniform(-jitter, jitter, 1000) for name in names}
            periods.extend(sample_clock(1000, each)[1] for each in stamps.values() if jitter)
            return _plan(OrderedDict((name, ('continuous', each[:, None], each, {})) for name, each in stamps.items()),
                         5.0, step)[0]

        exact = plan_of(0.0)
        for seed in range(8):
            measured = plan_of(0.2, seed)
            assert measured.route == 'grid'
            assert len(measured.offsets()) == len(exact.offsets()) == int(np.ceil(step))
            assert np.allclose(measured.offsets(), exact.offsets(), rtol=1e-3)
            assert measured.shift == exact.shift == (step > 1)
        assert min(periods) < 1.0 < max(periods)

    def test_a_call_on_stamps_with_jitter_has_the_windows_of_exact_stamps(self):
        """1000 samples have 996 windows of 5 that start one sample apart. Such windows do not move, so the call keeps
        no step at its end, as with use_random_window_offset=False. Two recordings with a jitter of their own can share
        one window less, because the grid starts on the first sample of `x` that `y` covers."""
        values = np.random.default_rng(0).normal(size=(2, 1000, 1))

        def built(*stamps, **settings):
            x, y = (nmi.Continuous(data, timestamps=each) for data, each in zip(values, stamps))
            result = nmi.mi(x, y, window_size=5, step_size=1, estimator=nmi.Estimator('gaussian'),
                            show_progress=False, seed=0, **settings)
            return int(result.repeats['n_windows_built'][0])

        still = nmi.Training(use_random_window_offset=False)
        assert built(np.arange(1000.0), np.arange(1000.0)) == 996
        for seed in range(6):
            first, second = np.arange(1000.0) + np.random.default_rng(seed).uniform(-0.2, 0.2, (2, 1000))
            assert built(first, first) == 996
            assert built(first, second) == built(first, second, training=still)

    @pytest.mark.parametrize('count', [2, 3, 5])
    def test_no_offset_moves_the_signals_apart(self, count):
        """One signal has a sample at every unit of time and the other one at every 1.9925 units. A step of ``count``
        periods of the slower signal is no whole number of samples of the faster one, so the faster one steps by the
        next whole number. The offsets are the whole periods of the slower signal below the step, in both orders of the
        signals. Each of them moves both signals by the same time, up to the 0.0075 units by which a period of the
        slower signal misses two units."""
        period = 1.9925
        windows = {'window_size': 3.985, 'step_size': count * period}
        fast = resolve_stream(np.arange(60.0)[:, None], None, 'continuous', {**windows, 'sample_rate': 1.0})
        slow = resolve_stream(period * np.arange(30.0)[:, None], None, 'continuous',
                              {**windows, 'sample_rate': 1.0 / period})
        for x, y in ((fast, slow), (slow, fast)):
            plan = RowPlan(OrderedDict(x=x, y=y), shift=True)
            shifter = plan.rows()['shifter']
            assert plan.route == 'unfold' and np.allclose(plan.offsets(), period * np.arange(count))
            base = shifter.windows_at(0)
            for k, shift in enumerate(shifter.offsets):
                moved = shifter.windows_at(shift)
                by = [float((moved[name] - base[name])[:, 0, 0].mean()) for name in ('x', 'y')]
                assert by[0] == pytest.approx(by[1], abs=0.0075 * k + 1e-4)


class TestWhatTheCallSays:

    @staticmethod
    def _logged(fn):
        import io
        import logging
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        nmi.logger.addHandler(handler)
        nmi.set_verbosity('info')
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fn()
        finally:
            nmi.set_verbosity('warning')
            nmi.logger.removeHandler(handler)
        return stream.getvalue().splitlines(), [str(w.message) for w in caught]

    FAST = dict(training=nmi.Training(max_epochs=1), model=nmi.Model(hidden_dim=8, embedding_dim=2),
                show_progress=False, seed=0)

    def test_a_call_that_moves_its_windows_says_which_offsets_it_draws(self):
        x, y = np.random.default_rng(0).normal(size=(2, 400, 1))
        lines, _ = self._logged(lambda: nmi.mi(x, y, window_size=10, **self.FAST))
        assert any(line.startswith("The windows of the training rows move at each epoch by one of 10 offsets, the "
                                   "whole multiples of 1 inside one step of 10.") for line in lines)

    def test_a_call_that_asks_for_an_offset_that_cannot_move_its_rows_warns(self):
        x, y = np.random.default_rng(0).normal(size=(2, 400, 1))
        training = nmi.Training(max_epochs=1, use_random_window_offset=True)
        _, said = self._logged(lambda: nmi.mi(x, y, window_size=1, training=training,
                                              model=nmi.Model(hidden_dim=8, embedding_dim=2), show_progress=False,
                                              seed=0))
        assert any(text.startswith("Training(use_random_window_offset=True) has no effect here. No time inside one "
                                   "step of 1 but 0 is a whole number of the periods of every signal")
                   for text in said)

    def test_a_default_call_that_cannot_move_its_rows_says_so_in_the_log(self):
        x, y = np.random.default_rng(0).normal(size=(2, 400, 1))
        lines, said = self._logged(lambda: nmi.mi(x, y, window_size=1, **self.FAST))
        assert any(line.startswith("No time inside one step of 1 but 0 is a whole number") for line in lines)
        assert not any('use_random_window_offset=True) has no effect' in text for text in said)

    def test_the_warning_about_a_curve_names_the_offset_when_the_rows_move(self):
        from neural_mi.training.epochs import warn_about_curve
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warn_about_curve('not_resolved', 3, None, 10, moved=True)
            warn_about_curve('not_resolved', 3, None, 10, moved=False)
        texts = [str(w.message) for w in caught]
        assert 'Training(use_random_window_offset=False)' in texts[0]
        assert 'use_random_window_offset' not in texts[1]


class TestTrialsWithGaps:

    def test_a_window_that_is_a_whole_trial_never_moves(self):
        """Trials of 5 samples at 100 Hz with a gap of 0.5 s after each. A window of 0.05 s is a whole trial, so a
        moved window would leave its trial and keeps its place."""
        trial = np.arange(5) / 100.0
        stamps = np.concatenate([k * 0.55 + trial for k in range(40)])
        streams = OrderedDict(x=('continuous', (1000.0 * stamps)[:, None], stamps, {}),
                              y=('continuous', (1000.0 * stamps)[:, None] + 1, stamps, {}))
        plan, rows = _plan(streams, 0.05)
        if not plan.shift:
            return
        base = rows['shifter'].windows_at(0)
        for offset in (plan.offsets() or [0.01, 0.02, 0.03, 0.04]):
            moved = rows['shifter'].windows_at(offset)
            assert all(np.array_equal(np.asarray(moved[name]), np.asarray(base[name])) for name in base)
