# tests/test_rows.py
"""The rows that a call builds from each kind of signal.

Most signals here are ramps: the value of a sample is its number or its time. The values of a row then say which samples
are in it. ``nmi.data.create_dataset`` builds the rows that a call reads.
"""
import re

import numpy as np
import pytest
import torch

import neural_mi as nmi
from neural_mi.data import build_offset_arrays, create_dataset
from neural_mi.exceptions import DataShapeError, InsufficientDataError
from tests.helpers import FAST, GAUSSIAN, KSG, quietly, spike_trains, with_warnings


def ramp(n, step=1.0):
    return step * np.arange(n, dtype=float)[:, None]


def rows_of(*signals, **window):
    """The rows of each signal as arrays, and the object that ``create_dataset`` returns."""
    built = quietly(create_dataset, *signals, **window)
    return *(np.asarray(built.stream(name).data) for name in built.stream_names), built


class TestContinuousSignals:
    def test_windows_follow_each_other(self):
        x, built = rows_of(ramp(23), window_size=5)
        assert x.shape[1:] == (1, 5)
        np.testing.assert_array_equal(x[:, 0, 0], built.window_times)
        np.testing.assert_array_equal(x[1, 0], [5, 6, 7, 8, 9])

    @pytest.mark.parametrize('step', [dict(step_size=2), dict(step_fraction=0.4)])
    def test_the_step_sets_the_distance_between_two_windows(self, step):
        x, _ = rows_of(ramp(40), window_size=5, **step)
        np.testing.assert_array_equal(x[:3, 0, 0], [0, 2, 4])

    def test_every_window_ends_inside_the_recording(self):
        x, _ = rows_of(ramp(40), window_size=7, step_size=3)
        assert x.max() <= 39 and np.all(np.diff(x[:, 0], axis=1) == 1)

    def test_two_rates_give_rows_of_the_same_time(self):
        """X has 100 samples in a second and Y has 25. The value of each sample is its time."""
        x, y, built = rows_of(nmi.Continuous(ramp(1000, 0.01), sample_rate=100.0),
                              nmi.Continuous(ramp(250, 0.04), sample_rate=25.0), window_size=0.2)
        assert x.shape[2] == 20 and y.shape[2] == 5
        np.testing.assert_allclose(x[:, 0, 0], y[:, 0, 0], atol=1e-6)
        np.testing.assert_allclose(x[:, 0, 0], built.window_times, atol=1e-6)

    @pytest.mark.parametrize('late, x_from, y_from', [(30, 30, 0), (0.3, 1, 1)])
    def test_rows_start_where_the_latest_signal_starts(self, late, x_from, y_from):
        """Y starts later than X. The first window starts at the first sample of X that is not before the start of Y."""
        t = np.arange(100.0)
        x, y, _ = rows_of(nmi.Continuous(ramp(100), timestamps=t), nmi.Continuous(ramp(100), timestamps=t + late),
                          window_size=5)
        np.testing.assert_array_equal(x[0, 0], x_from + np.arange(5))
        np.testing.assert_array_equal(y[0, 0], y_from + np.arange(5))

    def test_the_time_stamps_say_when_the_samples_of_a_signal_with_a_rate_are(self):
        """Y is a camera with 29.97 frames in a second. Its record gives the rate as 30. The value of each sample is its
        time."""
        t = np.arange(6000) / 29.97
        x, y, _ = rows_of(nmi.Continuous(ramp(20000, 0.01), sample_rate=100.0),
                          nmi.Continuous(t[:, None], timestamps=t, sample_rate=30.0), window_size=0.1)
        assert len(x) > 1990 and np.abs(y[:, 0, 0] - x[:, 0, 0]).max() < 0.02

    @pytest.mark.parametrize('settings', [{}, {'sample_rate': 10.0}], ids=['time stamps', 'time stamps and a rate'])
    def test_no_window_reaches_across_a_pause(self, settings):
        t = np.r_[np.arange(50), np.arange(80, 130)] / 10
        x, built = rows_of(nmi.Continuous(10 * t[:, None], timestamps=t, **settings), window_size=0.8)
        np.testing.assert_allclose(np.diff(x[:, 0], axis=1), 1, atol=1e-5)
        assert built.n_windows_retained == len(x) < built.n_windows_built

    @pytest.mark.parametrize('method, expected', [
        ('linear', 10.6), ('previous', 10.0),
        (lambda stamps, values, times: values[np.searchsorted(stamps, times)], 11.0)],
        ids=['linear', 'previous', 'a function of the caller'])
    def test_an_interpolation_reads_a_signal_between_its_samples(self, method, expected):
        """The clock of Y starts 0.4 periods before the clock of X. The rows start at the first sample of X."""
        t = np.arange(200.0)
        _, y, _ = rows_of(nmi.Continuous(ramp(200), timestamps=t + 0.6),
                          nmi.Continuous(ramp(200), timestamps=t, interpolation_method=method), window_size=5)
        assert y[2, 0, 0] == pytest.approx(expected)

    def test_an_interpolation_at_the_times_of_the_samples_gives_the_samples(self):
        """The rows are the same at both edges of a pause. The windows of an interpolated signal move by a part of a
        sample, so the last window has no room to move and is left out."""
        t = np.r_[np.arange(43.0), np.arange(60.0, 101.0)]
        plain, read = (rows_of(nmi.Continuous(np.sin(t)[:, None], timestamps=t, interpolation_method=method),
                               window_size=5, step_size=1)[0] for method in (None, 'linear'))
        assert len(plain) == 39 + 37
        np.testing.assert_allclose(plain[:-1], read, atol=1e-6)

    def test_an_interpolation_reads_up_to_the_edges_of_a_pause(self):
        """The samples of X lie in the middle between two samples of Y."""
        t = np.r_[np.arange(10.0), np.arange(20.0, 30.0)]
        x, y, _ = rows_of(nmi.Continuous(t[:, None] + 0.5, timestamps=t + 0.5),
                          nmi.Continuous(t[:, None], timestamps=t, interpolation_method='linear'), window_size=2,
                          step_size=1)
        np.testing.assert_allclose(y, x, atol=1e-5)
        np.testing.assert_allclose(x[:, 0, 0], np.r_[np.arange(8), np.arange(20, 28)] + 0.5, atol=1e-5)

    def test_sinc_reads_a_slow_oscillation_between_its_samples(self):
        t = np.arange(400.0)
        wave = lambda times: np.sin(2 * np.pi * 0.1 * times)
        x, y, _ = rows_of(nmi.Continuous(ramp(400), timestamps=t + 0.6),
                          nmi.Continuous(wave(t)[:, None], timestamps=t, interpolation_method='sinc'), window_size=5)
        inside = slice(10, -10)                 # the sum of sinc functions needs samples on both sides
        np.testing.assert_allclose(y[inside, 0, 0], wave(x[inside, 0, 0] + 0.6), atol=0.02)

    def test_a_signal_without_an_interpolation_gives_recorded_samples(self):
        t = np.arange(200.0)
        _, y, _ = rows_of(nmi.Continuous(ramp(200), timestamps=t + 0.6), nmi.Continuous(ramp(200), timestamps=t),
                          window_size=5)
        assert np.all(y == np.round(y))

    def test_small_errors_of_the_time_stamps_change_no_row(self):
        """Y lies half a sample after X. The time stamps of Y are off by about 5 % of a sample."""
        t, errors = np.arange(4000.0), np.random.default_rng(0).normal(0, 0.05, 4000)
        x, y, _ = rows_of(nmi.Continuous(ramp(4000), timestamps=t),
                          nmi.Continuous(ramp(4000), timestamps=t + 0.5 + errors), window_size=1)
        assert len(np.unique(y - x)) == 1

    def test_a_start_between_two_samples_reads_the_nearest_sample(self):
        """Y has one sample in a second. The sample at 10 s is missing, and a window may reach across the pause. The
        earlier of the two samples around a start comes first up to a twentieth of a second after the middle."""
        t = np.delete(np.arange(30.0), 10)
        _, y, built = rows_of(nmi.Continuous(ramp(4000, 0.01), sample_rate=100.0),
                              nmi.Continuous(t[:, None], timestamps=t, gap_factor=2.5), window_size=2.0, step_size=0.01)
        starts = np.round(built.window_times, 2)
        earlier = np.searchsorted(t, starts, side='right') - 1
        after_the_middle = np.round(starts - (t[earlier] + t[earlier + 1]) / 2, 6)
        np.testing.assert_array_equal(y[:, 0, 0], np.where(after_the_middle <= 0.05, t[earlier], t[earlier + 1]))
        assert starts[0] == 0 and starts[-1] == 28.55

    @pytest.mark.parametrize('t, farthest', [
        (np.cumsum(0.01 * (1 + 2e-3 * np.linspace(0, 1, 20000))), 0.0057),
        (np.cumsum(0.01 * (1 + np.random.default_rng(0).normal(0, 0.01, 20000))), 0.0081),
        (np.r_[np.arange(1800) / 30, 63 + np.arange(900) / 30, 93 + np.arange(900) / 25], 0.022)],
        ids=['a rate that falls', 'intervals that vary', 'a pause and a rate that falls'])
    def test_a_window_starts_near_its_first_sample_when_the_time_stamps_drift(self, t, farthest):
        """The value of each sample is its time. The other signal has a regular clock. A window reads the earlier
        sample up to 0.55 of the way to the next one. A time stamp within a quarter of a period of the regular clock
        that fits the time stamps counts at its place on this clock."""
        x, _, built = rows_of(nmi.Continuous(t[:, None], timestamps=t),
                              nmi.Continuous(ramp(20000, 0.01), sample_rate=100.0), window_size=0.05)
        assert np.abs(x[:, 0, 0] - built.window_times).max() < farthest

    @pytest.mark.parametrize('settings, window', [
        ({}, [25, 26, 27, 28, 29]), (dict(gap_factor=2.5), [20, 21, 22, 24, 25]),
        (dict(gap_factor=2.5, interpolation_method='linear'), [20, 21, 22, 23, 24])], ids=['drop', 'reach', 'fill'])
    def test_one_missing_sample(self, settings, window):
        """The sample at the time 23 is missing. A window drops it, reaches across it or fills it."""
        t = np.delete(np.arange(60.0), 23)
        x, _ = rows_of(nmi.Continuous(t[:, None], timestamps=t, **settings), window_size=5)
        np.testing.assert_allclose(x[4, 0], window)

    def test_rows_built_by_the_caller_stay_as_they_are(self):
        given = np.random.default_rng(0).standard_normal((50, 3, 7)).astype(np.float32)
        x, _ = rows_of(given)
        np.testing.assert_array_equal(x, given)


class TestSpikes:
    TIMES = [np.array([0.0, 0.2, 1.5, 2.25, 2.75, 5.0]), np.array([0.4, 1.0, 2.5, 4.5, 5.9])]

    def test_a_row_has_the_times_from_the_start_of_its_window(self):
        """An unused slot is 0, the default of ``padding_value``."""
        x, _ = rows_of(nmi.Spikes(self.TIMES), window_size=1.0)
        np.testing.assert_allclose(x[2], [[0.25, 0.75], [0.5, 0.0]])

    def test_a_bin_has_the_number_of_its_spikes(self):
        x, _ = rows_of(nmi.Spikes(self.TIMES, bin_size=0.5), window_size=1.0)
        np.testing.assert_array_equal(x[:3, 0], [[2, 0], [0, 1], [1, 1]])
        np.testing.assert_array_equal(x[:3, 1], [[1, 0], [1, 0], [0, 1]])

    def test_counts_as_rates(self):
        x, _ = rows_of(nmi.Spikes(self.TIMES, bin_size=0.5, convert_counts_to_rates=True), window_size=1.0)
        np.testing.assert_array_equal(x[0, 0], [4, 0])

    def test_a_window_without_a_spike_is_dropped_unless_the_caller_keeps_it(self):
        """No neuron fires from 3 s to 4 s."""
        dropped, built = rows_of(nmi.Spikes(self.TIMES, bin_size=0.5), window_size=1.0)
        kept, _ = rows_of(nmi.Spikes(self.TIMES, bin_size=0.5, drop_empty_windows=False), window_size=1.0)
        assert 3.0 not in built.window_times and len(kept) == len(dropped) + 1 and not kept[3].any()

    def test_every_window_ends_inside_the_recording(self):
        """The recording runs from the first spike at 0 s to the last one at 5.9 s. The windows of a training move by
        up to one step, so the last one starts at 3 s."""
        _, built = rows_of(nmi.Spikes(self.TIMES, bin_size=0.5, drop_empty_windows=False), window_size=1.0)
        np.testing.assert_allclose(built.window_times, [0, 1, 2, 3])

    def test_a_duration_gives_the_end_of_the_recording(self):
        spikes = nmi.Spikes(self.TIMES, bin_size=0.5, drop_empty_windows=False, duration=20.0)
        long, _ = rows_of(spikes, window_size=1.0)
        assert len(long) == 19 and not long[6:].any()

    def test_a_neuron_without_a_spike_has_an_empty_row(self):
        for record in (nmi.Spikes([*self.TIMES, np.array([])]), nmi.Spikes([*self.TIMES, []], bin_size=0.5)):
            x, _ = rows_of(record, window_size=1.0)
            assert x.shape[1] == 3 and x[:, :2].any() and not x[:, 2].any()

    def test_a_neuron_that_bursts_can_be_left_out(self):
        steady = [np.arange(start, 60, 0.5) for start in (0.05, 0.1)]
        trains = [*steady, np.sort(np.r_[steady[0], np.linspace(10, 10.9, 60)])]
        all_neurons, _ = rows_of(nmi.Spikes(trains), window_size=1.0)
        steady_ones, _ = rows_of(nmi.Spikes(trains, drop_bursty_neurons=True), window_size=1.0)
        assert all_neurons.shape[1:] == (3, 62) and steady_ones.shape[1:] == (2, 3)

    def test_spikes_beside_a_continuous_signal(self):
        """The value of each sample of the position is its time, so it gives the start of the window."""
        spikes, position, _ = rows_of(nmi.Spikes(spike_trains(duration=20.0), bin_size=0.1),
                                      nmi.Continuous(ramp(1000, 0.02), sample_rate=50.0), window_size=0.5)
        trains = spike_trains(duration=20.0)
        for row, start in zip(spikes, position[:, 0, 0].astype(float)):
            inside = [np.sum((train >= start - 1e-6) & (train < start + 0.5 - 1e-6)) for train in trains]
            np.testing.assert_array_equal(row.sum(axis=1), inside)


class TestLabels:
    LABELS = np.array(['a', 'a', 'b', 'c', 'c', 'c', 'b', 'b', 'a', 'b', 'a', 'a'])

    @pytest.mark.parametrize('method, first, second', [
        ('majority_vote', [1, 0, 0], [0, 0, 1]),
        ('probability', [2 / 3, 1 / 3, 0], [0, 0, 1]),
        ('full_trajectory', [1, 0, 0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0, 0, 1])])
    def test_the_encoding_of_the_labels_of_a_window(self, method, first, second):
        """The columns are the labels in sorted order. The full trajectory has these columns for each sample in turn."""
        x, _ = rows_of(nmi.Categorical(self.LABELS, encoding_method=method), window_size=3)
        np.testing.assert_allclose(x[0].ravel(), first, atol=1e-6)
        np.testing.assert_allclose(x[1].ravel(), second, atol=1e-6)

    def test_labels_beside_a_continuous_signal_on_one_clock(self):
        t = 0.1 * np.arange(300)
        numbers = np.repeat(np.arange(30) % 2, 10)
        labels, position, _ = rows_of(nmi.Categorical(numbers, timestamps=t), nmi.Continuous(ramp(300), timestamps=t),
                                      window_size=1.0)
        np.testing.assert_array_equal(labels.reshape(len(labels), -1).argmax(axis=1), position[:, 0, 0] // 10 % 2)

    def test_a_label_that_is_slower_than_the_window_belongs_to_one_window(self):
        """One label each second and windows of half a second. The windows between two labels are dropped."""
        labels = nmi.Categorical(np.arange(20) % 3, timestamps=np.arange(20.0))
        rows, position, _ = rows_of(labels, nmi.Continuous(ramp(200, 0.1), sample_rate=10.0), window_size=0.5)
        np.testing.assert_allclose(position[:, 0, 0], np.arange(20), atol=1e-5)
        np.testing.assert_array_equal(rows[:, 0].argmax(axis=1), np.arange(20) % 3)

    def test_slow_labels_at_uneven_times_are_read_once(self):
        """One label every 1.5 to 2.5 s and windows of half a second. Each label is a category of its own."""
        t = np.cumsum(np.random.default_rng(0).uniform(1.5, 2.5, 200))
        position = nmi.Continuous(ramp(int(100 * t[-1]), 0.01), sample_rate=100.0)
        _, rows, _ = rows_of(position, nmi.Categorical(np.arange(200), timestamps=t), window_size=0.5)
        labels = rows[:, 0].argmax(axis=1)
        assert len(labels) == len(np.unique(labels)) >= 195

    @pytest.mark.parametrize('least, starts', [(0.2, [0, 5, 10, 15, 20]), (0.7, [0, 10, 15, 20]), (0.9, [0, 15, 20])])
    def test_a_window_with_few_labels_is_dropped(self, least, starts):
        """The labels at 8 s, 9 s and 10 s are missing. A slot without a label stays empty."""
        t = np.r_[np.arange(8.0), np.arange(11.0, 30.0)]
        labels = nmi.Categorical((t % 3).astype(int), timestamps=t, min_coverage_fraction=least,
                                 encoding_method='full_trajectory')
        rows, _, built = rows_of(labels, nmi.Continuous(ramp(30), timestamps=np.arange(30.0)), window_size=5)
        np.testing.assert_array_equal(built.window_times, starts)
        slots = rows.reshape(len(rows), 5, 3)
        times = np.asarray(starts)[:, None] + np.arange(5)
        present = ~np.isin(times, [8, 9, 10])
        np.testing.assert_array_equal(slots.sum(axis=2), present)
        np.testing.assert_array_equal(slots.argmax(axis=2)[present], (times % 3)[present])

    @pytest.mark.parametrize('reading', ['clock', 'timestamps'])
    @pytest.mark.parametrize('interval, window_size', [(1.0, 5.3), (10.0, 1.0)], ids=['fast labels', 'slow labels'])
    def test_every_window_ends_inside_the_recording(self, reading, interval, window_size):
        """The last label holds for one interval. The other signal goes on after it."""
        labels = nmi.Categorical(np.arange(50) % 3, timestamps=interval * np.arange(50), reading_method=reading)
        _, _, built = rows_of(nmi.Continuous(ramp(6000, 0.1), sample_rate=10.0), labels, window_size=window_size,
                              step_size=0.1)
        ends = built.plan.rows()['starts'] + window_size
        assert 50 * interval - 1.1 < ends[-1] < 50 * interval + 1e-6

    def test_labels_of_events(self):
        """Events lie on no clock. A window reads every label that is stamped inside it."""
        stamps = np.array([0.4, 1.7, 2.2, 3.9, 5.5, 6.1, 7.3])
        events = nmi.Categorical(np.array(['a', 'b', 'b', 'a', 'c', 'c', 'a']), timestamps=stamps,
                                 reading_method='timestamps', encoding_method='probability')
        labels, position, _ = rows_of(events, nmi.Continuous(ramp(100, 0.1), sample_rate=10.0), window_size=2.0)
        np.testing.assert_allclose(position[:, 0, 0], [0.4, 2.4, 4.4])
        np.testing.assert_allclose(labels[:, 0], [[1 / 3, 2 / 3, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6)


class TestWindowsThatMove:
    """By default the windows start at another offset in each epoch of a training."""

    def test_every_signal_moves_by_the_same_time(self):
        built = quietly(create_dataset, nmi.Continuous(ramp(1000, 0.01), sample_rate=100.0),
                        nmi.Continuous(ramp(500, 0.02), sample_rate=50.0), window_size=0.2)
        shifter, generator, starts = built.plan.build().shifter, torch.Generator().manual_seed(0), set()
        for _ in range(10):
            x, y = shifter.windows_at(shifter.random_shift(generator))
            np.testing.assert_allclose(np.asarray(x[:, 0, 0]), np.asarray(y[:, 0, 0]), atol=1e-6)
            starts.add(round(float(x[0, 0, 0]), 4))
        assert len(starts) > 3 and max(starts) < 0.2


class TestRowsOverTime:
    """A quantity over time, such as transfer entropy, builds each row from steps before and after its time."""
    SPEC = {'A': [('x', -2), ('x', -1)], 'B': [('y', 0)], 'C': [('y', -1)]}

    def test_a_row_has_the_steps_of_its_groups(self):
        a, b, c = build_offset_arrays({'x': ramp(20), 'y': 100 + ramp(20)}, self.SPEC)
        assert a[0].ravel().tolist() == [0, 1] and b[0].item() == 102 and c[0].item() == 101 and len(a) == 18

    def test_the_stride_is_the_distance_between_two_rows(self):
        _, b, _ = build_offset_arrays({'x': ramp(20), 'y': ramp(20)}, self.SPEC, stride=5)
        assert b.ravel().tolist() == [2, 7, 12, 17]

    def test_no_row_reaches_across_a_pause(self):
        """Each of the two stretches of 100 samples gives 97 rows with three steps of history."""
        t = np.r_[np.arange(100.0), np.arange(150.0, 250.0)]
        x = nmi.Continuous(np.random.default_rng(0).standard_normal((200, 1)), timestamps=t)
        r = quietly(nmi.active_information_storage, x, history_window=3, **FAST)
        assert r.repeats['n_windows_retained'][0] == 194

    def test_an_interpolation_gives_a_slow_signal_a_value_at_each_step(self):
        """Y has half the rate of X and repeats the X of four steps earlier."""
        x = np.convolve(np.random.default_rng(0).standard_normal(4020), np.hanning(21), 'valid')
        y = np.r_[np.zeros(4), x[:-4]][::2]
        fast, slow, filled = (nmi.Continuous(x, sample_rate=100.0), nmi.Continuous(y, sample_rate=50.0),
                              nmi.Continuous(y, sample_rate=50.0, interpolation_method='linear'))
        before, there, after = (nmi.custom_quantity({'x': fast, 'y': filled}, {'A': [('x', 0)], 'B': [('y', step)]},
                                                    **GAUSSIAN).estimate for step in (2, 4, 6))
        assert there > max(before, after) + 1
        with pytest.raises(InsufficientDataError, match="interpolation_method='linear'"):
            nmi.transfer_entropy(source=fast, target=slow, history_window=2, **GAUSSIAN)
        assert not with_warnings(nmi.transfer_entropy, source=fast, target=filled, history_window=2, **GAUSSIAN)[1]

    def test_a_series_that_is_too_short_stops(self):
        with pytest.raises(InsufficientDataError):
            build_offset_arrays({'x': ramp(2), 'y': ramp(2)}, self.SPEC)


class TestLags:
    @pytest.mark.parametrize('rate_y', [100.0, 50.0])
    def test_a_lag_is_a_time_for_signals_with_a_clock(self, rate_y):
        """Y repeats X 0.06 s later, on its own clock."""
        x = np.random.default_rng(0).standard_normal((3000, 1))
        x = np.repeat(x[::2], 2, axis=0)
        late = np.roll(x, 6, axis=0)[::int(100 / rate_y)]
        r = quietly(nmi.mi, nmi.Continuous(x, sample_rate=100.0), nmi.Continuous(late, sample_rate=rate_y),
                    window_size=0.02, lag=[-0.06, 0.0, 0.06], **KSG)
        assert r.dataframe['estimate_mean'].idxmax() == 2 and r.dataframe['estimate_mean'][2] > 3

    def test_a_lag_between_two_samples_reads_the_nearest_sample(self):
        """The clock of Y starts 0.03 s after the clock of X. At a lag of 0.26 s the nearest sample of Y is the one that
        lies 0.23 s after the sample of X. Y repeats X there. The other two lags read the sample before it and the one
        after it."""
        x, t = np.random.default_rng(0).standard_normal(2000), np.arange(2000) / 10
        r = quietly(nmi.mi, nmi.Continuous(x, timestamps=t), nmi.Continuous(np.roll(x, 2), timestamps=t + 0.03),
                    window_size=0.1, lag=[0.16, 0.26, 0.36], **KSG)
        assert r.dataframe['estimate_mean'].idxmax() == 1 and r.dataframe['estimate_mean'][1] > 3
        assert [lags['y'] for lags in r.repeats['row_lags']] == [0.1, 0.2, 0.3]

    @pytest.mark.parametrize('y, window, lag, read, words', [
        (nmi.Continuous(ramp(300), timestamps=np.arange(300) / 10), 0.2, 0.25, 0.2, 'uses a lag of 2 samples (0.2)'),
        (nmi.Continuous(ramp(750), sample_rate=25.0), 0.1, 0.25, 0.25, 'moves these windows by 0.25 in time'),
        (nmi.Categorical(np.arange(30) % 3, timestamps=np.arange(30.0)), 0.1, 0.3, 0.3,
         'moves these windows by 0.3 in time'),
        (nmi.Categorical(np.arange(300) % 3, timestamps=np.arange(300) / 10, reading_method='timestamps'), 0.25, 0.25,
         0.25, '')], ids=['one rate', 'two rates', 'slow labels', 'labels at their time stamps'])
    def test_the_recorded_lag_is_the_lag_that_the_rows_read(self, y, window, lag, read, words):
        """X has a sample every 0.1 s and a pause, so the windows lie on one grid in time."""
        t = np.r_[np.arange(100), np.arange(103, 300)] / 10
        r, texts = with_warnings(nmi.mi, nmi.Continuous(ramp(297), timestamps=t), y, window_size=window, lag=lag, **KSG)
        said = ' '.join(text for text in texts if text.startswith('In samples of the signal `y`'))
        assert r.repeats['row_lags'][0]['y'] == read and words in said and bool(said) == bool(words)

    def test_every_lag_reads_as_many_rows_when_the_caller_asks_for_it(self):
        x, y = np.random.default_rng(0).standard_normal((2, 300, 1))
        call = dict(lag=[0, 50], window_size=2, **KSG)
        unequal, equal = (quietly(nmi.mi, x, y, equalize_rows=flag, **call).repeats['train_eval_rows']
                          for flag in (False, True))
        assert unequal[0] > unequal[1] and equal[0] == equal[1] == unequal[1]


class TestWhatACallLeavesOut:
    def test_it_warns_when_most_windows_are_dropped(self):
        sparse = [np.arange(0.5, 100, 5.0)]
        _, texts = with_warnings(create_dataset, nmi.Spikes(sparse, bin_size=0.5), window_size=1.0)
        assert any('drop_empty_windows' in text for text in texts)

    def test_it_warns_when_an_interpolation_fills_many_values(self):
        """Two of three samples are missing in the last 300 s of the recording."""
        t = np.r_[np.arange(0, 200), np.arange(202, 500, 3)].astype(float)
        record = nmi.Continuous(np.sin(t / 9)[:, None], timestamps=t, interpolation_method='linear', gap_factor=4)
        for call in (lambda: create_dataset(record, window_size=5),
                     lambda: nmi.active_information_storage(record, history_window=2, **GAUSSIAN)):
            assert any('warn_bridged_fraction_above' in text for text in with_warnings(call)[1])

    def test_it_warns_about_spikes_beyond_the_cap(self):
        _, texts = with_warnings(create_dataset, nmi.Spikes(spike_trains(rate=20.0), max_spikes_per_window=5),
                                 window_size=1.0)
        assert any('max_spikes_per_window' in text for text in texts)

    @pytest.mark.parametrize('signals, words', [
        ([nmi.Continuous(ramp(200), sample_rate=10.0), nmi.Continuous(ramp(200))], '`x` has a clock.*`y` has none'),
        ([nmi.Continuous(ramp(200), sample_rate=2.7)], 'window_size=1 is 2.7. Each window takes 3 samples'),
        ([nmi.Spikes(spike_trains(), bin_size=0.3)], 'Each window takes 4 bins of 0.25')],
        ids=['one clock', 'samples', 'bins'])
    def test_it_warns_when_the_window_does_not_fit_the_clocks(self, signals, words):
        _, texts = with_warnings(create_dataset, *signals, window_size=1.0)
        assert any(re.search(words, text) for text in texts), texts

    @pytest.mark.parametrize('step, distance', [(0.04, ''), (0.05, 'A window starts up to 0.01 away')])
    def test_it_names_the_distance_of_a_window_from_its_first_sample(self, step, distance):
        """Y has a sample every 0.02 s. At a step of 0.04 s each window starts on a sample, up to the rounding of the
        times."""
        t = np.r_[np.arange(500), np.arange(700, 1200)] / 100
        signals = nmi.Continuous(ramp(1000), timestamps=t), nmi.Continuous(ramp(500), timestamps=t[::2])
        text = ' '.join(with_warnings(create_dataset, *signals, window_size=0.05, step_size=step)[1])
        assert 'Each window takes 3 samples' in text and distance in text and (' away ' in text) == bool(distance)

    def test_two_recordings_of_different_times_stop(self):
        t = np.arange(100.0)
        with pytest.raises(InsufficientDataError, match='share no stretch of time'):
            create_dataset(nmi.Continuous(ramp(100), timestamps=t), nmi.Continuous(ramp(100), timestamps=t + 500),
                           window_size=5)

    def test_a_recording_shorter_than_its_window_stops(self):
        with pytest.raises(InsufficientDataError, match='no window of 10 samples'):
            create_dataset(ramp(5), window_size=10)
        with pytest.raises(InsufficientDataError, match='no window of 80 samples'):
            create_dataset(*(nmi.Continuous(ramp(5 * rate), sample_rate=rate) for rate in (10, 25)), window_size=8.0)

    def test_it_warns_about_two_recordings_of_different_length(self):
        _, texts = with_warnings(create_dataset, ramp(100), ramp(130), window_size=5)
        assert any('130' in text and '100' in text for text in texts), texts

    def test_rows_of_two_lengths_stop(self):
        with pytest.raises((DataShapeError, ValueError), match='30'):
            nmi.mi(ramp(30), ramp(40), **KSG)
