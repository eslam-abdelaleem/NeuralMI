# tests/test_counts_of_the_messages.py
"""A message that counts rows, windows, samples or spikes gives the number that the call has, in the unit of the call.

- A block of a block shuffle is one window long, for the rows of a quantity over time as well.
- The line and the refusal about a circular shift count the rows of a quantity over time. They count windows where the
  windows stay in place and samples elsewhere. For the pairs of one recording they name the first channel of each pair.
- The lines about samples and spikes that no window reads give their number and the reason that applies.
- The warning about signals without a clock that differ in length counts the samples that no window reads.
- The line of a lag names every signal that the lag moves.
- The number of windows that a message gives for its setting is the number that the call with this setting keeps.
- The warning about filled values counts the kept rows of a quantity over time.
- The warnings about filled values and about labels off their clock count the windows that ``equalize_rows`` leaves.
- The line about the rows of the pairs of a quantity over time counts the rows that a stride leaves to the estimate.
- A random split warns when the library counts another row that shares samples with a held-out row.
- A call that trains no network has no line about training rows that move.
"""
import io
import logging
import re
import warnings
from collections import OrderedDict
from dataclasses import replace

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.analysis import permutation
from neural_mi.data import create_dataset
from neural_mi.data.plan import RowPlan, resolve_stream
from neural_mi.data.rows import RowGeometry
from neural_mi.training.split import warn_if_blocked_split_leaks, warn_if_random_split_leaks

GAUSSIAN = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
KSG = dict(estimator=nmi.Estimator('ksg', exclusion_window=0), show_progress=False, seed=0)
MODEL = dict(model=nmi.Model(hidden_dim=4, n_layers=1, embedding_dim=1), show_progress=False, seed=0, device='cpu')
MOVING = nmi.Training(use_random_window_offset=True)
STILL = nmi.Training(use_random_window_offset=False)
# The time stamps of 600 samples with one pause of 401 periods. The grid of such a recording has 1000 steps. The steps
# 300 to 699 have no sample.
PAUSE = np.concatenate([np.arange(300.0), np.arange(700.0, 1000.0)])
LINEAR = dict(interpolation_method='linear', gap_factor=401.5)


def _said(fn):
    """The result of ``fn()``, the lines of the log and the texts of the warnings."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    nmi.logger.addHandler(handler)
    nmi.set_verbosity('info')
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = fn()
    finally:
        nmi.set_verbosity('warning')
        nmi.logger.removeHandler(handler)
    return result, stream.getvalue().splitlines(), [str(w.message) for w in caught]


def _values(n, channels, seed=0):
    return np.random.default_rng(seed).normal(size=(n, channels))


def _paused(channels, seed=0, **settings):
    """A recording of :data:`PAUSE`."""
    return nmi.Continuous(_values(600, channels, seed), timestamps=PAUSE, **settings)


X, Y, W = _values(600, 2), _values(600, 2, seed=1), _values(600, 1, seed=2)


class TestTheBlockOfABlockShuffle:
    """``reference/PARAMETERS.md`` says that ``'block'`` "reorders contiguous blocks that are one window long". A block
    of rows consists of the rows that start inside the span of one row."""

    @staticmethod
    def _block(monkeypatch, call):
        """The number of the rows (or samples) of X that the trial of ``call()`` moves, and the number in one block."""
        orders, reorder = [], permutation._reorder_rows

        def keep(x, order):
            orders.append(order)
            return reorder(x, order)

        monkeypatch.setattr(permutation, '_reorder_rows', keep)
        _said(call)
        [order] = orders
        # The rows of a block stay next to each other. Only the block with the last row can be shorter.
        runs = np.split(order, np.flatnonzero(np.diff(order) != 1) + 1)
        return len(order), min(len(run) for run in runs if run[-1] != len(order) - 1)

    @pytest.mark.parametrize('pairwise', [False, True])
    @pytest.mark.parametrize('history, stride, training, moved', [
        (3, 1, MOVING, (297, 4)), (3, 3, MOVING, (297, 4)), (3, 3, STILL, (99, 2)), (3, 10, STILL, (30, 1)),
        (9, 1, MOVING, (291, 10)), (9, 10, MOVING, (291, 10)), (9, 3, STILL, (97, 4)), (9, 10, STILL, (30, 1))])
    def test_a_block_of_a_quantity_over_time_is_one_row_long(self, monkeypatch, history, stride, training, moved,
                                                             pairwise):
        """A row reads ``history_window + 1`` steps. Rows that move lie one step apart in the plan. Other rows lie one
        ``stride`` apart."""
        x, y = _values(300, 2), _values(300, 2, seed=1)
        signals = dict(source=x, target=y, pairwise=[(0, 1)]) if pairwise else dict(source=x[:, [0]], target=y[:, [1]])
        assert self._block(monkeypatch, lambda: nmi.transfer_entropy(
            **signals, history_window=history, stride=stride, training=training,
            permutation=nmi.Permutation(n_permutations=1, shuffle_method='block'), **GAUSSIAN)) == moved

    @pytest.mark.parametrize('step, training, moved', [(1, MOVING, (292, 9)), (3, MOVING, (300, 9)),
                                                       (3, STILL, (98, 3)), (10, STILL, (30, 1))])
    def test_a_block_of_windows_is_one_window_long(self, monkeypatch, step, training, moved):
        """A window has 9 samples. A trial moves the samples of X when the windows move, and the windows otherwise."""
        assert self._block(monkeypatch, lambda: nmi.mi(
            _values(300, 1), _values(300, 1, seed=1), window_size=9, step_size=step, training=training,
            permutation=nmi.Permutation(n_permutations=1, shuffle_method='block'), **GAUSSIAN)) == moved


class TestTheUnitOfACircularShift:
    """``reference/MESSAGES.md`` says of the message about dropped windows "For a quantity over time the message counts
    rows". A trial of such a quantity moves the rows of X. Its line and its refusal therefore count rows too. A call
    whose windows stay in place builds them once, so a trial moves the windows of X. A trial of any other call moves
    the samples of X."""

    @staticmethod
    def _shift(call, **settings):
        """The line about the circular shift of a call with a permutation test."""
        lines = _said(lambda: call(permutation=nmi.Permutation(n_permutations=1, **settings), **GAUSSIAN))[1]
        [line] = [line for line in lines if 'shifts the' in line]
        return line, lines

    @pytest.mark.parametrize('name, call', [
        ('source', lambda **k: nmi.transfer_entropy(source=X[:, [0]], target=Y[:, [0]], history_window=3, **k)),
        ('source', lambda **k: nmi.transfer_entropy(source=X, target=Y, pairwise=True, history_window=3, **k)),
        ('source', lambda **k: nmi.conditional_transfer_entropy(source=X[:, [0]], target=Y[:, [0]], given=W,
                                                                history_window=3, **k)),
        ('x', lambda **k: nmi.active_information_storage(X[:, [0]], history_window=3, **k)),
    ], ids=['transfer_entropy', 'pairs', 'conditional_transfer_entropy', 'active_information_storage'])
    def test_the_line_counts_the_rows_of_a_quantity_over_time(self, name, call):
        """600 samples give 597 rows with ``history_window=3``. A tenth of 597 is 59.7."""
        assert self._shift(call)[0] == (f"Permutation(min_shift_fraction=0.1) shifts the 597 rows of `{name}` by 60 to "
                                        f"537 rows.")

    @pytest.mark.parametrize('training, line', [
        (MOVING, "Permutation(min_shift_fraction=0.1) shifts the 597 rows of `source` by 60 to 537 rows. The estimate "
                 "reads one in 3 of these rows."),
        (STILL, "Permutation(min_shift_fraction=0.1) shifts the 199 rows of `source` by 20 to 179 rows.")])
    def test_the_line_gives_the_share_of_the_rows_that_a_stride_leaves_to_the_estimate(self, training, line):
        """The estimate reads 199 rows with ``stride=3``. Rows that move are in the call at every step."""
        got, lines = self._shift(lambda **k: nmi.transfer_entropy(
            source=X[:, [0]], target=Y[:, [0]], history_window=3, stride=3, training=training, **k))
        assert got == line
        assert any('199 rows with every offset in the series' in line for line in lines)

    def test_the_refusal_counts_the_rows_of_a_quantity_over_time(self):
        """12 samples give 9 rows. No whole number lies between 0.45 * 9 = 4.05 and 0.55 * 9 = 4.95."""
        with pytest.raises(ValueError) as stopped:
            nmi.active_information_storage(_values(12, 1), history_window=3, permutation=nmi.Permutation(
                n_permutations=1, min_shift_fraction=0.45), **GAUSSIAN)
        assert str(stopped.value) == (
            "Permutation(min_shift_fraction=0.45) leaves no circular shift of the 9 rows of `x`. A shift is drawn from "
            "0.45 to 0.55 of the rows, here from 5 to 4 rows. No whole number of rows lies in that range. A smaller "
            "Permutation(min_shift_fraction=...) leaves room for a shift.")

    @pytest.mark.parametrize('call, bounds', [
        (lambda **k: nmi.mi(X, pairwise=True, window_size=5, **k), '600 samples of {} by 60 to 540 samples'),
        (lambda **k: nmi.mi(X, pairwise=True, window_size=5, training=STILL, **k),
         '120 windows of {} by 12 to 108 windows'),
        (lambda **k: nmi.transfer_entropy(X, pairwise=True, history_window=3, **k), '597 rows of {} by 60 to 537 rows'),
    ], ids=['windows that move', 'windows that stay', 'transfer_entropy'])
    def test_the_line_of_the_pairs_of_one_recording_names_the_channel_that_moves(self, call, bounds):
        """Both channels of a pair are channels of `x`. A trial moves the first and leaves the second in place."""
        assert self._shift(call)[0] == (f"Permutation(min_shift_fraction=0.1) shifts the "
                                        f"{bounds.format('the first channel of each pair')}.")

    def test_the_refusal_of_the_pairs_of_one_recording_names_the_channel_that_moves(self):
        with pytest.raises(ValueError, match=r"leaves no circular shift of the 101 samples of the first channel of "
                                             r"each pair\. A shift is drawn from 0\.499 to 0\.501 of the samples"):
            nmi.mi(X[:101], pairwise=True, permutation=nmi.Permutation(n_permutations=1, min_shift_fraction=0.499),
                   **GAUSSIAN)

    @pytest.mark.parametrize('settings', [{}, {'window_size': 5}])
    def test_the_line_of_mi_counts_samples(self, settings):
        assert self._shift(lambda **k: nmi.mi(X[:, [0]], Y[:, [0]], **settings, **k))[0] == (
            "Permutation(min_shift_fraction=0.1) shifts the 600 samples of `x` by 60 to 540 samples.")

    @pytest.mark.parametrize('settings, bounds', [
        ({'training': STILL}, (120, 12, 108)), ({'step_size': 1}, (596, 60, 536)),
        ({'training': STILL, 'step_size': 3}, (199, 20, 179))])
    def test_the_line_counts_the_windows_that_stay_in_place(self, settings, bounds):
        """600 samples have 120 windows of 5 in a row, 596 that start one sample apart and 199 that start three
        samples apart. Windows one sample apart have no offset but 0, so they stay."""
        assert self._shift(lambda **k: nmi.mi(X[:, [0]], Y[:, [0]], window_size=5, **settings, **k))[0] == (
            "Permutation(min_shift_fraction=0.1) shifts the {} windows of `x` by {} to {} windows.".format(*bounds))

    def test_the_line_counts_the_rows_that_the_caller_built_as_samples(self):
        x, y = X[:, 0].reshape(120, 1, 5), Y[:, 0].reshape(120, 1, 5)
        assert self._shift(lambda **k: nmi.mi(x, y, **k))[0] == (
            "Permutation(min_shift_fraction=0.1) shifts the 120 samples of `x` by 12 to 108 samples.")


class TestTheSamplesThatNoWindowReads:
    """``reference/MESSAGES.md`` says of the line about signals that cover different stretches of time "The line gives
    that stretch and, for each signal, the samples or the spikes outside it that no window reads." A spike at the end
    of its signal lies in the stretch, so a line of its own gives the reason."""

    @staticmethod
    def _train(end, seed):
        """300 spikes with one at the time 0 and one at the time ``end``."""
        inside = np.random.default_rng(seed).uniform(0.01, end - 0.01, 298)
        return np.concatenate([[0.0], np.sort(inside), [end]])

    @staticmethod
    def _recording(end, seed):
        """Ten samples for each unit of time from 0 on."""
        return nmi.Continuous(_values(10 * end, 1, seed), timestamps=np.arange(10 * end) / 10)

    @staticmethod
    def _lines(call):
        return [line for line in _said(call)[1] if 'the end of the signal' in line or 'leave out' in line
                and 'blocked split' not in line]

    @staticmethod
    def _at_the_end(n, total, name, end):
        lie, these = ('lies', 'this spike') if n == 1 else ('lie', 'these spikes')
        return (f"{n} of the {total} spikes of `{name}` {lie} at {end}, the end of the signal. No window of the signal "
                f"reaches beyond this time. A window reads the spikes before its end, so no window reads {these}.")

    def test_a_spike_at_the_end_of_its_signal_is_said_to_lie_there(self):
        """Both trains cover the stretch from 0 to 100, as one signal and as two signals with a lag."""
        a, b = self._train(100, 1), self._train(100, 2)
        assert self._lines(lambda: nmi.mi(nmi.Spikes([a, b]), pairwise=True, window_size=1, **KSG)) == [
            self._at_the_end(2, 600, 'x', 100)]
        assert self._lines(lambda: nmi.mi(nmi.Spikes([a]), nmi.Spikes([b]), window_size=1, lag=1.0, **KSG)) == [
            self._at_the_end(1, 300, 'x', 100), self._at_the_end(1, 300, 'y', 100)]

    def test_a_shorter_signal_ends_at_its_last_spike_and_leaves_out_the_spikes_of_the_other(self):
        a, b = self._train(100, 1), self._train(90, 4)
        assert self._lines(lambda: nmi.mi(nmi.Spikes([a]), nmi.Spikes([b]), window_size=1, **KSG)) == [
            self._at_the_end(1, 300, 'y', 90),
            f"The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every "
            f"signal covers, so they leave out {np.sum(a >= 90)} of the 300 spikes of `x`."]

    @pytest.mark.parametrize('settings, left_out', [
        ({**GAUSSIAN, 'training': STILL}, 90), ({**GAUSSIAN, 'training': MOVING}, 100),
        ({**MODEL, 'training': nmi.Training(max_epochs=1)}, 91)], ids=['unmoved', 'no network', 'a network'])
    def test_a_lag_reads_beyond_the_stretch_that_every_signal_covers(self, settings, left_out):
        """With ``lag=-1`` the windows of X start 1 later than those of Y. The last one lies from 90 to 91, so it reads
        10 of the 100 samples of X from 90 on. A call whose windows move has one window less. A network reads the
        moved windows, the last of them from 89.9 to 90.9. The Gaussian estimator reads the unmoved windows alone."""
        assert self._lines(lambda: nmi.mi(self._recording(100, 3), self._recording(90, 4), window_size=1, lag=-1.0,
                                          **settings)) == [
            f"The signals cover different stretches of time. Every signal covers the stretch from 0 to 90. Outside it "
            f"the windows with lag=-1 leave out {left_out} of the 1000 samples of `x`."]

    def test_a_lag_that_aligns_two_recordings_leaves_out_no_sample_outside_the_stretch(self):
        """With ``lag=-10`` the windows of X cover the time from 10 to 100, up to its last sample."""
        assert self._lines(lambda: nmi.mi(self._recording(100, 3), self._recording(90, 4), window_size=1, lag=-10.0,
                                          training=STILL, **GAUSSIAN)) == []

    def test_the_samples_between_two_windows_count_as_left_out(self):
        """The last six windows of Y start at 90, 90.5 and so on up to 92.5. Each reads 2 of the 100 samples from 90
        on. The windows of 0.2 lie 0.5 apart, so no window reads the samples between them."""
        assert self._lines(lambda: nmi.mi(self._recording(90, 3), self._recording(100, 4), window_size=0.2,
                                          step_size=0.5, lag=3.0, training=STILL, **GAUSSIAN)) == [
            "The signals cover different stretches of time. Every signal covers the stretch from 0 to 90. Outside it "
            "the windows with lag=3 leave out 88 of the 1000 samples of `y`."]

    def test_the_line_of_two_recordings_without_a_lag_gives_the_stretch_as_the_reason(self):
        assert self._lines(lambda: nmi.mi(self._recording(100, 3), self._recording(90, 4), window_size=1,
                                          **GAUSSIAN)) == [
            "The signals cover different stretches of time. The windows read the stretch from 0 to 90 that every "
            "signal covers, so they leave out 100 of the 1000 samples of `x`."]

    def test_a_last_spike_at_the_duration_lies_at_the_end_of_its_signal(self):
        a, b = self._train(90, 1), self._train(90, 4)
        assert self._lines(lambda: nmi.mi(nmi.Spikes([a], duration=90), nmi.Spikes([b], duration=90), window_size=1,
                                          **KSG)) == [self._at_the_end(1, 300, 'x', 90),
                                                      self._at_the_end(1, 300, 'y', 90)]

    def test_the_spikes_after_a_duration_have_the_duration_as_the_reason(self):
        """The count takes the spike at the time 90 in."""
        a, b = (np.sort(np.append(self._train(100, seed), 90.0)) for seed in (1, 2))
        lines = self._lines(lambda: nmi.mi(nmi.Spikes([a], duration=90), nmi.Spikes([b], duration=90), window_size=1,
                                           **KSG))
        assert lines == [f"nmi.Spikes(duration=90) ends the signal `{name}` at 90. The windows leave out "
                         f"{np.sum(train >= 90)} of its 301 spikes, because these come at or after that time."
                         for name, train in (('x', a), ('y', b))]

    @pytest.mark.parametrize('n_x, lag, left_out', [
        (1000, 0, ', so it leaves out the last 100 samples of `x`'),
        (1000, -10, ', so it leaves out 90 of the last 100 samples of `x`'),
        (1000, -50, ', so it leaves out 50 of the last 100 samples of `x`'), (1000, -100, ''),
        (901, 0, ', so it leaves out the last sample of `x`')])
    def test_the_warning_about_signals_without_a_clock_counts_the_samples_that_no_window_reads(self, n_x, lag,
                                                                                               left_out):
        """Y has 900 samples. With ``lag=-10`` the windows of X start 10 samples later than those of Y, so the last
        one reads the samples 900 to 909 of X."""
        texts = _said(lambda: nmi.mi(_values(n_x, 1), _values(900, 1, seed=1), window_size=10, lag=lag, training=STILL,
                                     **GAUSSIAN))[2]
        [text] = [text for text in texts if 'have no clock and differ in length' in text]
        assert f"The call reads them on one clock from their first samples{left_out}. Signals of" in text

    @pytest.mark.filterwarnings('ignore:In samples of the signal', 'ignore:lag=')
    @pytest.mark.parametrize('lag', [-3.7, -2.4, 0.0, 3.0])
    @pytest.mark.parametrize('periods, window, step', [((0.2, 0.3), 1.2, 1.2), ((0.2, 0.3), 0.6, 0.3),
                                                       ((0.25, 0.4), 0.8, 4.0), ((0.3, 0.2), 0.6, 1.5)])
    @pytest.mark.parametrize('ends', [(60, 54), (54, 60)])
    def test_the_count_of_two_clocks_is_the_number_of_the_samples_that_the_windows_miss(self, ends, periods, window,
                                                                                        step, lag):
        self._compare_with_the_windows(ends, periods, window, step, lag)

    @pytest.mark.filterwarnings('ignore:In samples of the signal', 'ignore:lag=')
    @pytest.mark.parametrize('lag', [-2.4, 3.0])
    @pytest.mark.parametrize('periods, window, step', [((0.2, 0.3), 0.3, 1.5), ((0.3, 0.2), 0.2, 0.7)])
    @pytest.mark.parametrize('ends', [(60, 54), (54, 60)])
    @pytest.mark.parametrize('reading', [
        {'interpolation_method': 'linear'}, {'interpolation_method': 'previous'}, {'reading_method': 'clock'},
        {'reading_method': 'timestamps'}], ids=lambda reading: ' '.join([*reading, *reading.values()]))
    def test_the_count_follows_the_reading_of_each_signal(self, reading, ends, periods, window, step, lag):
        self._compare_with_the_windows(ends, periods, window, step, lag, reading)

    @staticmethod
    def _compare_with_the_windows(ends, periods, window, step, lag, reading=None):
        """Compare the count of the plan with the windows at every offset, the windows that a call with a network
        reads. A continuous signal has one channel for each of its samples, with the value 1 at this sample and 0
        elsewhere. A categorical signal has a label of its own at each of its samples, and its window contains one
        label. The windows therefore show which samples they read. ``reading`` is the setting of Y."""
        def signal(end, period, start, settings):
            n, categorical = round(end / period), 'reading_method' in settings
            return replace(resolve_stream(np.arange(n)[:, None] if categorical else np.eye(n), np.arange(n) * period,
                                          'categorical' if categorical else 'continuous',
                                          {'window_size': window, 'step_size': step, **settings}), lag=start)

        plan = RowPlan(OrderedDict(x=signal(ends[0], periods[0], 0.0, {}),
                                   y=signal(ends[1], periods[1], lag, reading or {})), shift=True)
        rows = plan.rows()
        moved = [] if rows['shifter'] is None else rows['shifter'].offsets[1:]
        shots = [rows['windows']] + [rows['shifter'].windows_at(offset) for offset in moved]
        for (name, (outside, *_)), period in zip(plan.unread()['streams'].items(), periods):
            places = np.max([np.abs(shot[name].numpy()).max(axis=0) for shot in shots], axis=0)
            read = (places.max(axis=1) if len(places) > 1 else places[0]) > 1e-9
            beyond = np.arange(len(read)) * period >= 54 - period / 2
            assert outside == np.sum(beyond & ~read)


class TestTheSignalsOfALag:
    """``reference/USING.md`` says of the pairs of one recording "A lag pairs the first channel of each pair at the time
    t with the second at the time t + lag, as it pairs X with Y." It says of every call "A lag pairs the window of X at
    the time t with the window of every other signal at the time t + lag". The line of the lag names these signals."""

    @staticmethod
    def _line(call):
        [line] = [line for line in _said(lambda: call(**GAUSSIAN))[1] if 'pairs with' in line]
        return line

    @pytest.mark.parametrize('others, signals', [
        ('`given` and `x`', dict(given=W, pairwise=True)), ('`y` and `given`', dict(y=Y, given=W)),
        ('`y` and `given`', dict(y=Y, given=W, pairwise=True)), ('`y`', dict(y=Y)), ('`x`', dict(pairwise=True))],
        ids=['pairs of x with a third signal', 'three signals', 'pairs of x and y with a third signal', 'two signals',
             'pairs of x'])
    def test_the_line_names_every_signal_whose_windows_start_later(self, others, signals):
        function = nmi.conditional_mi if 'given' in signals else nmi.mi
        assert self._line(lambda **k: function(X, **signals, window_size=5, lag=5, **k)) == (
            f"At lag=5 the window of `x` at the time t pairs with the window of {others} at the time t + 5. The lag is "
            f"in the unit of the window of each signal.")

    @pytest.mark.parametrize('others, call', [
        ('`given` and `x`', lambda **k: nmi.conditional_transfer_entropy(X, given=W, pairwise=True, **k)),
        ('`x`', lambda **k: nmi.transfer_entropy(X, pairwise=True, **k))],
        ids=['with a third signal', 'alone'])
    def test_the_line_names_every_signal_whose_steps_start_later(self, others, call):
        assert self._line(lambda **k: call(history_window=2, lag=2, **k)) == (
            f"At lag=2 step t of `x` pairs with step t + 2 of {others}. The lag counts steps of the grid of the "
            f"function.")


class TestTheWindowsThatASettingKeeps:
    """``reference/MESSAGES.md`` says that the message about dropped windows names "the number of the windows that this
    setting keeps". The rows of a recording without an interpolation stay when they step by one sample. An
    interpolation lets them move, so the grid of the call with the setting leaves one step at its end
    (``use_random_window_offset`` in ``reference/PARAMETERS.md``)."""

    SETTING = re.compile(r"x=nmi\.Continuous\(data, interpolation_method='linear', gap_factor=([\d.]+)\) keeps "
                         r"(\d+) of the (\d+) (?:windows|rows)")
    KEEPS = re.compile(r"The call keeps all (\d+) (?:windows|rows)")

    @classmethod
    def _of_the_message(cls, call):
        """The numbers of the message of ``call(x)`` and the number of the windows that the call with its setting keeps.
        The setting fills every pause of the recording, so this call drops no window."""
        _, lines, texts = _said(lambda: call(_paused(2)))
        [(gap_factor, kept, built)] = {found for text in lines + texts for found in cls.SETTING.findall(text)}
        lines = _said(lambda: call(_paused(2, interpolation_method='linear', gap_factor=float(gap_factor))))[1]
        [kept_with_it] = {int(n) for line in lines for n in cls.KEEPS.findall(line)}
        return int(kept), int(built), kept_with_it

    @pytest.mark.parametrize('settings, training, kept, built', [
        ({'step_size': 1}, MOVING, 995, 996), ({'step_size': 1, 'lag': 3}, MOVING, 992, 993),
        ({'step_size': 1}, STILL, 996, 996), ({'step_size': 1, 'lag': 3}, STILL, 993, 993),
        ({'step_size': 3}, MOVING, 331, 331), ({'step_size': 3}, STILL, 332, 332), ({}, MOVING, 199, 199)])
    def test_the_setting_keeps_the_number_of_the_message(self, settings, training, kept, built):
        """1000 steps have 996 windows of 5 that start one step apart. With one step left at the end they have 995."""
        assert self._of_the_message(lambda x: nmi.mi(x, pairwise=True, window_size=5, training=training, **settings,
                                                     **GAUSSIAN)) == (kept, built, kept)

    @pytest.mark.parametrize('training', [MOVING, STILL])
    def test_the_setting_keeps_the_number_of_the_message_beside_spikes(self, training):
        spikes = nmi.Spikes([np.sort(np.random.default_rng(5).uniform(0, 1000, 8000))], max_spikes_per_window=5)
        kept, built, kept_with_it = self._of_the_message(lambda x: nmi.conditional_mi(
            x, given=spikes, pairwise=True, window_size=5, step_size=1, training=training, **KSG))
        assert kept == kept_with_it == (built - 1 if training is MOVING else built)

    @pytest.mark.parametrize('stride, rows', [(1, 997), (3, 332)])
    def test_the_setting_keeps_the_number_of_the_message_of_a_quantity_over_time(self, stride, rows):
        """The rows of a quantity over time come from a grid that no shift shortens."""
        assert self._of_the_message(lambda x: nmi.transfer_entropy(
            x, pairwise=True, history_window=3, stride=stride, **GAUSSIAN)) == (rows, rows, rows)


class TestTheFilledRowsOfAQuantityOverTime:
    """``reference/MESSAGES.md`` says of the warning about filled values that it "gives the number of the kept windows
    with more than ``warn_bridged_fraction_above`` of their values filled and the number of the kept windows that hold
    no recorded value". It says of a quantity over time that the message about its windows counts rows. The warning
    and the line of the log therefore count the rows that the call keeps."""

    ABOVE = re.compile(r"(\d+) of the (\d+) kept (rows|windows) of the signal `(\w+)` have more than .*? periods\. "
                       r"(\d+) kept (?:rows|windows) hold no recorded value\.")
    CREATED = re.compile(r"(\d+) values of the kept (?:rows|windows) of the signal `(\w+)` are no recorded sample")

    @classmethod
    def _counts(cls, call):
        """``{signal: (above the threshold, kept, unit, without a recorded value)}`` of the warnings and
        ``{signal: values that are no recorded sample}`` of the log."""
        _, lines, texts = _said(call)
        warned = {name: (int(above), int(kept), unit, int(none))
                  for text in texts for above, kept, unit, name, none in cls.ABOVE.findall(text)}
        return warned, {name: int(n) for line in lines for n, name in cls.CREATED.findall(line)}

    @staticmethod
    def _transfer(source=LINEAR, target=LINEAR, **settings):
        return lambda: nmi.transfer_entropy(source=_paused(1, **source), target=_paused(1, seed=1, **target),
                                            **{'history_window': 3, **settings}, **GAUSSIAN)

    def test_the_rows_of_a_pair_of_one_recording(self):
        """A row at the step t reads the steps t - 3 to t. More than 0.3 of them are two of them. The rows from 301 to
        701 read two of the steps 300 to 699. The rows from 303 to 699 read no other step."""
        assert self._counts(lambda: nmi.transfer_entropy(_paused(2, **LINEAR), pairwise=True, history_window=3,
                                                         **GAUSSIAN)) == (
            {'x': (401, 997, 'rows', 397)}, {'x': 400})

    def test_each_signal_counts_the_steps_that_a_row_reads_of_it(self):
        """A row at the step t reads the source at the steps t - 3 to t - 1 and the target at the steps t - 3 to t."""
        assert self._counts(self._transfer()) == (
            {'source': (402, 997, 'rows', 398), 'target': (401, 997, 'rows', 397)}, {'source': 400, 'target': 400})

    def test_a_row_that_another_signal_drops_counts_no_filled_value(self):
        """The target has the pause and no interpolation, so no kept row reads a step of the pause."""
        assert self._counts(self._transfer(target={})) == ({}, {})

    @pytest.mark.parametrize('training, kept', [(MOVING, 99), (STILL, 100)])
    def test_a_stride_counts_the_rows_that_it_leaves(self, training, kept):
        """The rows start at the steps 3, 13, 23 and so on. The 40 rows from 303 to 693 read filled steps alone: 3 of
        the source and 4 of the target each."""
        assert self._counts(self._transfer(stride=10, training=training)) == (
            {'source': (40, kept, 'rows', 40), 'target': (40, kept, 'rows', 40)}, {'source': 120, 'target': 160})

    def test_equalize_rows_counts_the_rows_that_every_point_keeps(self):
        """The point with 200 steps of history has 800 rows, so each point keeps its first 800."""
        _, _, texts = _said(self._transfer(history_window=[3, 200], equalize_rows=True))
        found = [self.ABOVE.search(text) for text in texts]
        assert {m.groups() for m in found if m and m[4] == 'source' and m[1] == '402'} == {
            ('402', '800', 'rows', 'source', '398')}
        assert {m[2] for m in found if m} == {'800'}

    @pytest.mark.parametrize('threshold, rows', [(0.3, {'source': 9, 'target': 8}), (0.6, {})])
    def test_a_row_longer_than_a_pause_is_judged_by_its_share_of_filled_values(self, threshold, rows):
        """A pause of 6 periods leaves out 5 steps. With 9 steps of history a row reads up to 5 of its 9 or 10 steps
        in this pause. Each row has a recorded value."""
        stamps = np.concatenate([np.arange(300.0), np.arange(305.0, 605.0)])
        source, target = (nmi.Continuous(_values(600, 1, seed), timestamps=stamps, interpolation_method='linear',
                                         gap_factor=6.5, warn_bridged_fraction_above=threshold) for seed in (0, 1))
        warned, created = self._counts(lambda: nmi.transfer_entropy(source=source, target=target, history_window=9,
                                                                    **GAUSSIAN))
        assert warned == {name: (n, 596, 'rows', 0) for name, n in rows.items()}
        assert created == {'source': 5, 'target': 5}

    def test_equalize_rows_counts_the_windows_that_every_point_keeps(self):
        """The windows of 20 steps leave 49 windows to each point. The first 49 windows of 5 steps end at the step
        245, before the pause. 20 of the 49 windows of 20 steps lie in it."""
        x, y = _paused(1, **LINEAR), _paused(1, seed=1, **LINEAR)
        _, _, texts = _said(lambda: nmi.mi(x, y, window_size=[5, 20], equalize_rows=True, **GAUSSIAN))
        assert [found.groups() for found in map(self.ABOVE.search, texts) if found] == [
            ('20', '49', 'windows', name, '20') for name in ('x', 'y')]

    def test_equalize_rows_counts_the_labels_of_the_windows_that_every_point_keeps(self):
        """The windows of 20 steps leave 28 windows to each point. The first 28 windows of 5 steps have 140 slots. Every
        seventh label is stamped 0.9 periods late, so one slot in seven has no label."""
        labels, stamps = np.random.default_rng(0).integers(0, 3, 600), np.arange(600.0)
        stamps[::7] += 0.9
        x, y = nmi.Categorical(labels, timestamps=stamps), nmi.Continuous(_values(600, 1), timestamps=np.arange(600.0))
        _, _, texts = _said(lambda: nmi.mi(x, y, window_size=[5, 20], equalize_rows=True, **GAUSSIAN))
        found = [re.match(r'(\d+) of the (\d+) labels of the kept windows', text) for text in texts]
        assert [int(m[2]) for m in found if m] == [120]

    def test_a_call_that_cuts_windows_counts_windows(self):
        """199 windows of 5 steps lie in a row, 80 of them in the pause. ``create_dataset`` counts windows also when it
        keeps every window."""
        warned = {'x': (80, 199, 'windows', 80), 'y': (80, 199, 'windows', 80)}
        assert self._counts(lambda: nmi.mi(_paused(1, **LINEAR), _paused(1, seed=1, **LINEAR), window_size=5,
                                           **GAUSSIAN)) == (warned, {'x': 400, 'y': 400})
        counts, _ = self._counts(lambda: create_dataset({'x': _paused(1, **LINEAR), 'y': _paused(1, seed=1, **LINEAR)},
                                                        window_size=5, keep_every_window=True))
        assert {unit for _, _, unit, _ in counts.values()} == {'windows'}


class TestTheRowsOfThePairsOverTime:
    """The two channels of a pair have the rows that they have as two signals. The lines about the rows and the warning
    about few rows therefore give the same number for both."""

    @pytest.mark.parametrize('stride, training, rows', [(1, MOVING, 397), (3, MOVING, 132), (3, STILL, 133)])
    def test_the_line_counts_the_rows_of_the_two_channels(self, stride, training, rows):
        """400 samples have 397 rows with 3 steps of history. A stride of 3 leaves every third of them. Rows that move
        lose the last one, because each of the three phases has as many rows."""
        x, y = _values(400, 2), _values(400, 2, seed=1)
        settings = dict(history_window=3, stride=stride, training=training, **GAUSSIAN)
        for signals in (dict(source=x, target=y, pairwise=[(0, 1)]), dict(source=x[:, [0]], target=y[:, [1]])):
            _, lines, texts = _said(lambda: nmi.transfer_entropy(**signals, **settings))
            counted = [re.search(r'(\d+) rows (?:with every offset|reach the estimator)', line) for line in lines]
            assert [int(m[1]) for m in counted if m] == [rows, rows]
            assert any(text.startswith(f'Only {rows} rows reach the estimator') for text in texts) == (rows < 200)


class TestTheLineAboutRowsThatMove:
    """``reference/MESSAGES.md`` says of the line about the offsets "The call moves the windows of its training rows at
    every epoch by one offset". A call that trains no network has no epoch and no training row."""

    @staticmethod
    def _about(call):
        """The first words of the lines and of the warnings about rows that move."""
        _, lines, texts = _said(call)
        starts = ('The windows of the training rows move', 'No time inside one step',
                  'Training(use_random_window_offset=True) has no effect here')
        return [start for text in lines + texts for start in starts if text.split(' - INFO - ')[-1].startswith(start)]

    @pytest.mark.parametrize('settings, moving, staying', [
        (GAUSSIAN, [], []), (KSG, [], []),
        ({**MODEL, 'training': nmi.Training(max_epochs=1)}, ['The windows of the training rows move'],
         ['No time inside one step']),
        ({**MODEL, 'training': nmi.Training(max_epochs=1), 'sweep_grid': {'estimator': ['gaussian', 'infonce']}},
         ['The windows of the training rows move'], ['No time inside one step'])],
        ids=['gaussian', 'ksg', 'a network', 'a grid with a network'])
    def test_the_line_comes_where_a_network_trains(self, settings, moving, staying):
        assert self._about(lambda: nmi.mi(X, Y, window_size=5, **settings)) == moving
        assert self._about(lambda: nmi.mi(X, Y, window_size=5, step_size=1, **settings)) == staying

    @pytest.mark.parametrize('settings, remedy', [
        ({**GAUSSIAN, 'training': MOVING}, False),
        ({**MODEL, 'training': nmi.Training(max_epochs=1, use_random_window_offset=True)}, True)],
        ids=['no network', 'a network'])
    def test_the_setting_by_name_warns_where_no_row_can_move(self, settings, remedy):
        """The warning names an interpolation as the way to let the rows move only where a network trains on them."""
        _, lines, texts = _said(lambda: nmi.mi(X, Y, window_size=5, step_size=1, **settings))
        [text] = [text for text in texts if text.startswith('Training(use_random_window_offset=True) has no effect')]
        assert ('An interpolation reads a signal at any time' in text) == remedy
        assert not [line for line in lines if 'No time inside one step' in line]


class TestARandomSplitOfRowsThatTouch:
    """``RowGeometry.rows_per_span`` counts the rows that the span of a row takes in. A span within a hundredth of a
    step above one step takes in no other row. The blocked split reads this count (``warn_if_blocked_split_leaks``).
    The warning of the random split reads it as well, so it comes when it names at least one row."""

    SHARED = re.compile(r"A held-out row therefore shares samples with (the row before it|up to \d+ rows around it)")

    @pytest.mark.parametrize('shift, span, shared', [
        (0.0, 1.0, None), (0.0, 1.0005, None), (0.0, 1.0099, None), (1.0, 0.001, None), (1.0, 0.0099, None),
        (0.0, 1.0101, 'up to 2 rows around it'), (0.0, 3.0, 'up to 4 rows around it'),
        (1.0, 0.0101, 'the row before it'), (1.0, 1.005, 'the row before it'),
        (1.0, 2.0, 'up to 3 rows around it'),
        (0.8, 0.2, None), (0.8, 0.4, 'the row before it'), (0.8, 1.2, 'up to 2 rows around it')])
    def test_the_warning_comes_when_it_names_a_row(self, shift, span, shared):
        """Rows start one step apart. A row that moves reaches further by up to its largest shift: the whole step for
        spike times, and 0.8 of a step for a signal with five samples in a step."""
        warned, _, texts = _said(lambda: warn_if_random_split_leaks(RowGeometry(1.0, span), shift))
        assert [self.SHARED.search(text)[1] for text in texts] == ([] if shared is None else [shared])
        assert warned == (shared is not None)
        assert warned == _said(lambda: warn_if_blocked_split_leaks(0, 10, 1.0, span, 0.0, shift))[0]

    @pytest.mark.parametrize('settings, shared', [
        ({'window_size': 2, 'step_size': 200}, []), ({'window_size': 2, 'step_size': 60}, ['the row before it']),
        ({'window_size': 1, 'step_size': 60}, []),
        ({'window_size': 5, 'training': 'still', 'jitter': 0.2}, []), ({'window_size': 5, 'training': 'still'}, []),
        ({'window_size': 5, 'step_size': 1, 'training': 'still'}, ['up to 8 rows around it'])])
    def test_a_call_with_a_random_split(self, settings, shared):
        """A window of 2 samples that moves by up to 199 reaches 201, within a hundredth of a step of the step of 200. A
        window of 1 sample that moves by up to 59 reaches the step of 60 and no other row. The clock with jitter starts
        0.2 early and ends 0.2 late, so its period is slightly above 1. Five of its samples then cover slightly more
        than the step of 5."""
        settings = dict(settings)
        jitter, still = settings.pop('jitter', 0.0), settings.pop('training', None) == 'still'
        stamps = np.arange(3000.0) + np.random.default_rng(1).uniform(-jitter, jitter, 3000)
        stamps[0], stamps[-1] = -jitter, 2999.0 + jitter
        x, y = (nmi.Continuous(_values(3000, 1, seed), timestamps=stamps) for seed in (2, 3))
        _, _, texts = _said(lambda: nmi.mi(
            x, y, split=nmi.Split(split_method='random'),
            training=nmi.Training(max_epochs=1, use_random_window_offset=not still), **settings, **MODEL))
        assert [self.SHARED.search(text)[1] for text in texts if 'held-out rows from rows that share' in text] == shared
