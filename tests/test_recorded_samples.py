# tests/test_recorded_samples.py
"""A window of a continuous stream contains recorded samples. A window of n values holds n samples of
one stretch that follow each other, from the sample nearest to its start. A window that its stretch cannot fill
is dropped, and so is a window whose start lies in a hole or outside the recording."""
import logging
import warnings
import neural_mi as nmi
from collections import OrderedDict

import numpy as np
import pytest
import torch

from neural_mi.data import create_dataset
from neural_mi.data.grid import (WindowManager, fitted_clock, nearest_samples, samples_in, slotted_samples,
                                 stream_period, stretches)
from neural_mi.data.plan import RowPlan, resolve_stream
from neural_mi.data.processors import ContinuousWindowDataset


def _stream(stamps, values=None, kind='continuous', **settings):
    """A stream whose values are the indices of its samples unless given, so a window shows which samples it
    read."""
    stamps = np.asarray(stamps, dtype=float)
    values = np.arange(len(stamps), dtype=float)[:, None] if values is None else values
    return resolve_stream(values, stamps, kind, settings)


def _read(stamps, starts, window, **settings):
    """The windows of a continuous stream at ``starts``, and which of them are valid."""
    dataset = ContinuousWindowDataset(_stream(stamps, window_size=window, **settings))
    manager = WindowManager(window)
    manager.window_times, manager.n_windows = np.asarray(starts, dtype=float), len(starts)
    dataset.set_window_manager(manager)
    dataset.move_data_to_windows()
    return dataset.data[:, 0, :].numpy(), dataset.validate_window_coverage()


def _consecutive(windows):
    return np.all(np.diff(windows, axis=1) == 1.0)


def test_a_stream_whose_windows_start_on_its_samples_gives_the_windows_of_the_line():
    """Two rates put the plan on the grid in time. The 100 Hz stream has a sample at every start of the grid,
    so its windows are its samples from that start, as the line between two samples gave them."""
    x, y = np.arange(1000) / 25.0, np.arange(4000) / 100.0
    plan = RowPlan(OrderedDict(x=_stream(x, x[:, None], window_size=0.5),
                               y=_stream(y, y[:, None], window_size=0.5)))
    rows = plan.rows()
    assert plan.route == 'grid'
    expected = rows['times'][:, None] + np.arange(50)[None, :] / 100.0
    np.testing.assert_allclose(rows['windows']['y'][:, 0, :].numpy(), expected, atol=1e-5)


def test_every_value_of_every_window_is_a_recorded_sample():
    """Between the samples of the grid, with missing samples and in the moved rows of 200 draws, every window
    holds samples of one stretch that follow each other."""
    rng = np.random.default_rng(0)
    x = np.arange(2000) / 25.0
    y = 0.003 + np.arange(8000) / 100.0
    y = np.delete(y, rng.choice(np.arange(100, 7900), 20, replace=False))
    plan = RowPlan(OrderedDict(x=_stream(x, window_size=0.5), y=_stream(y, window_size=0.5)), shift=True)
    rows = plan.rows()
    assert plan.route == 'grid' and _consecutive(rows['windows']['y'][:, 0, :].numpy())
    assert np.all(np.isin(rows['windows']['y'][:, 0, :].numpy(), np.arange(len(y))))
    generator = torch.Generator().manual_seed(0)
    for _ in range(200):
        moved = rows['shifter'].windows_at(rows['shifter'].random_shift(generator))
        assert _consecutive(moved['y'][:, 0, :].numpy()) and _consecutive(moved['x'][:, 0, :].numpy())


def test_the_kept_windows_are_the_windows_without_a_hole():
    stamps = np.delete(np.arange(100.0), [30, 31, 32, 70])
    windows, valid = _read(stamps, np.arange(-5.0, 95.0), 5.0)
    kept = stamps[windows[valid].astype(int)]
    assert np.all(np.diff(kept, axis=1) <= 1.5)
    assert not valid[:5].any()                       # the starts before the recording
    full = [all(start + k in set(stamps) for k in range(5)) for start in np.arange(-5.0, 95.0)]
    np.testing.assert_array_equal(valid, full)       # every start of five samples that follow each other


def test_stamps_off_by_less_than_a_quarter_of_a_period_drop_no_window():
    stamps = np.arange(1000.0) + np.random.default_rng(1).uniform(-0.24, 0.24, 1000)
    built = create_dataset(nmi.Continuous(np.random.randn(1000, 1), timestamps=stamps), window_size=10.0)
    assert built.plan.route == 'grid'
    assert built.n_windows_retained == built.n_windows_built


def test_a_start_exactly_between_two_samples_reads_the_earlier_one():
    windows, valid = _read(np.arange(100.0), np.array([10.5, 20.5]), 3.0)
    assert valid.all() and list(windows[:, 0]) == [10.0, 20.0]


def test_a_stream_half_a_period_off_the_grid_keeps_one_alignment():
    stamps = np.arange(200.0) + 0.5 + np.random.default_rng(2).uniform(-0.05, 0.05, 200)
    windows, valid = _read(stamps, np.arange(1.0, 190.0), 5.0)
    side = np.sign(stamps[windows[valid, 0].astype(int)] - np.arange(1.0, 190.0)[valid])
    assert valid.all() and len(np.unique(side)) == 1


@pytest.mark.parametrize('setting', ['min_coverage_fraction', 'padded_share'])
def test_the_two_coverage_settings_of_a_continuous_stream_are_refused(setting):
    with pytest.raises(TypeError, match=rf"nmi.Continuous\(\) has no setting `{setting}`"):
        create_dataset(nmi.Continuous(np.random.randn(100, 1), **{setting: 0.5}), window_size=5)
    create_dataset(nmi.Categorical(np.random.randint(0, 3, (100, 1)), min_coverage_fraction=0.5), window_size=5)


def test_the_grid_of_spikes_and_a_continuous_stream_starts_on_a_sample():
    rng = np.random.default_rng(3)
    spikes = [np.sort(np.r_[0.013, rng.uniform(0.013, 40.0, 400)])]
    stamps = np.arange(1000) / 25.0
    built = create_dataset({'x': nmi.Spikes(spikes), 'y': nmi.Continuous(np.random.randn(1000, 1), timestamps=stamps)}, window_size=0.5)
    assert built.window_times[0] == pytest.approx(0.04)


def test_a_step_that_does_not_fit_a_stream_gives_one_warning():
    x, y = np.arange(1000) / 25.0, np.arange(4000) / 100.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        create_dataset({'x': nmi.Continuous(np.random.randn(1000, 1), timestamps=x), 'y': nmi.Continuous(np.random.randn(4000, 1), timestamps=y)}, window_size=0.5, step_size=0.25)
    lines = [str(w.message) for w in caught if "In samples of the signal `x`" in str(w.message)]
    assert len(lines) == 1
    assert 'A window starts up to' in lines[0] and 'a multiple of 0.04' in lines[0]


def test_a_larger_gap_multiple_keeps_a_window_across_one_missing_sample(caplog):
    stamps = np.delete(np.arange(200.0), 100) + np.random.default_rng(4).uniform(0, 0.01, 199)
    windows = {}
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        for gap in (1.5, 2.5):
            built = create_dataset(nmi.Continuous(np.arange(199.0)[:, None], timestamps=stamps, gap_factor=gap), window_size=10.0, step_size=1.0)
            windows[gap] = built.x_data[:, 0, :].numpy()
    crossing = [int(np.sum((w[:, 0] < 100) & (w[:, -1] >= 100))) for w in (windows[1.5], windows[2.5])]
    assert crossing[0] == 0 and crossing[1] > 0
    lines = [r.message for r in caplog.records if 'reach across a missing sample' in r.message]
    assert len(lines) == 1 and f"{crossing[1]} kept windows of the signal `x` reach across a missing sample" in lines[0]


def test_a_hole_beside_a_sample_rate_sends_the_stream_to_the_grid():
    stamps = np.r_[np.arange(0, 10, 0.1), np.arange(11.95, 20, 0.1)]
    plan = RowPlan(OrderedDict(x=_stream(stamps, window_size=1.0, sample_rate=10.0)))
    assert plan.route == 'grid'
    windows = plan.rows()['windows']['x'][:, 0, :].numpy()
    assert not np.any((windows[:, 0] < 100) & (windows[:, -1] >= 100))


def test_a_row_moves_to_the_next_sample_above_half_a_period():
    stamps = np.arange(300.0) + np.random.default_rng(5).uniform(-0.01, 0.01, 300)
    plan = RowPlan(OrderedDict(x=_stream(stamps, window_size=5.0, step_size=2.0)), shift=True)
    rows = plan.rows()
    shifter = rows['shifter']
    assert plan.route == 'grid' and shifter.largest_shift > 0
    unmoved = rows['windows']['x'][:, 0, :].numpy()
    np.testing.assert_array_equal(shifter.windows_at(0.4)['x'][:, 0, :].numpy(), unmoved)
    np.testing.assert_array_equal(shifter.windows_at(0.6)['x'][:, 0, :].numpy(), unmoved + 1)


def test_a_start_on_a_sample_reads_it_when_samples_are_missing_inside_a_stretch():
    """gap_factor=2.5 keeps single missing samples inside a stretch. The clock of the stretch counts them, so a
    window that starts on a recorded sample still reads that sample."""
    rng = np.random.default_rng(5)
    n = 6000
    keep = np.ones(n, dtype=bool)
    keep[rng.choice(np.arange(5, n - 5), 150, replace=False)] = False
    stamps = (np.arange(n) / 100.0)[keep]
    built = create_dataset(nmi.Continuous(np.arange(n, dtype=float)[keep][:, None], timestamps=stamps, gap_factor=2.5), window_size=0.1, step_size=0.1)
    starts = np.rint(np.asarray(built.window_times) * 100.0).astype(int)
    on_sample = keep[starts]
    np.testing.assert_array_equal(built.x_data[:, 0, 0].numpy()[on_sample], starts[on_sample])


@pytest.mark.parametrize('jitter', [0.05, 0.24])
def test_stamps_with_jitter_give_a_window_of_50_periods_50_samples_also_in_a_chunk(jitter):
    rng = np.random.default_rng(int(jitter * 100))
    for _ in range(5):
        stamps = (np.arange(16000) + rng.uniform(-jitter, jitter, 16000)) / 100.0
        dataset = ContinuousWindowDataset(_stream(stamps, window_size=0.5))
        assert samples_in(0.5, dataset.period) == 50
    plan = RowPlan(OrderedDict(x=_stream(np.arange(4000) / 25.0, window_size=0.5),
                               y=_stream(stamps, window_size=0.5)))
    whole = plan.rows()['windows']['y']
    chunk = plan.cut(np.arange(100, 130)).rows()['windows']['y']
    assert whole.shape[-1] == chunk.shape[-1] == 50
    np.testing.assert_array_equal(chunk.numpy(), whole[100:130].numpy())


def test_the_clock_of_a_stretch_keeps_its_precision_for_epoch_time_stamps():
    stamps = 1.7e9 + np.arange(1_000_000) / 1000.0
    clock = fitted_clock(stamps, np.zeros(len(stamps), dtype=np.int64), 1e-3)
    assert np.max(np.abs(clock - stamps)) < 1e-3 * 1e-3


def test_a_stream_with_a_sample_rate_and_a_missing_sample_takes_the_grid_route():
    stamps = np.delete(np.arange(2000) / 100.0, [500, 900])
    for gap in (1.5, 2.5):
        settings = {'window_size': 0.1, 'sample_rate': 100.0, 'gap_factor': gap}
        assert stream_period(settings, stamps) is None
    assert stream_period({'window_size': 0.1, 'sample_rate': 100.0}, np.arange(2000) / 100.0) == 0.01


@pytest.mark.parametrize('rate', [None, 100.0], ids=['time stamps', 'time stamps and a sample_rate'])
@pytest.mark.parametrize('gap, across', [(1.2, 0), (None, 1), (6.0, 1)])
def test_a_pause_above_gap_factor_is_a_hole_with_and_without_a_sample_rate(rate, gap, across):
    """``reference/PARAMETERS.md`` says of ``gap_factor`` "A pause between two samples longer than this many periods is
    a hole. No reading crosses a hole." The recording has one pause of 1.4 periods after its sample 202."""
    numbers = np.arange(400.0)
    record = nmi.Continuous(numbers[:, None], timestamps=numbers / 100 + 0.004 * (numbers > 202), sample_rate=rate,
                            gap_factor=gap)
    rows = create_dataset(record, window_size=0.05).x_data[:, 0, :].numpy()
    assert _consecutive(rows) and len(rows) == 78 + across
    assert np.sum((rows[:, 0] <= 202) & (rows[:, -1] > 202)) == across


def test_the_edges_of_a_stretch_follow_the_rule_of_its_inside():
    """A stream 0.49 periods late puts each start 0.51 periods after a sample. Inside a stretch the start reads
    that sample, the earlier one within a twentieth of a period of the middle. The last sample before a hole is
    read the same way, and the start in the hole reads nothing."""
    stamps = np.delete(np.arange(200.0), 100) + 0.49
    times = np.arange(2.0, 199.0)
    first, found = nearest_samples(stamps, times, 1.0, stretches(stamps, 1.0, 1.5))
    assert found[times == 100.0].all() and stamps[first[times == 100.0]][0] == 99.49
    assert not found[times == 101.0].any()
    assert np.allclose(stamps[first[found]] - times[found], -0.51) and found.sum() == len(times) - 1


def test_a_chunk_reads_the_rows_of_the_whole_when_windows_reach_across_missing_samples():
    rng = np.random.default_rng(3)
    n = 6000
    keep = np.ones(n, dtype=bool)
    keep[np.sort(rng.choice(np.arange(10, n - 10, 20), 150, replace=False))] = False
    stamps = (np.arange(n) / 100.0)[keep]
    plan = RowPlan(OrderedDict(
        x=_stream(np.arange(1500) / 25.0, window_size=0.5, step_size=0.5),
        y=_stream(stamps, np.arange(n, dtype=float)[keep][:, None], window_size=0.5, step_size=0.5,
                  gap_factor=2.5)))
    whole = plan.rows()['windows']['y'].numpy()
    for lo in range(0, len(whole) - 30, 10):
        np.testing.assert_array_equal(plan.cut(np.arange(lo, lo + 30)).rows()['windows']['y'].numpy(),
                                      whole[lo:lo + 30])


class TestALabelWindowHoldsTheSamplesOfAContinuousWindow:
    """A categorical window holds the labels of the samples that a continuous window with the same start holds. Its
    first slot holds the label of the sample that its start reads. The next slots hold the labels of the samples that
    follow it in its stretch. The value of a continuous sample is its sample number. The label of a categorical sample
    is its sample number modulo 50, so a row shows which samples it holds."""

    @staticmethod
    def _rows(x_stamps, label_stamps, window, numbers=None):
        numbers = np.arange(len(label_stamps)) if numbers is None else numbers
        rows = create_dataset(nmi.Continuous(np.arange(len(x_stamps), dtype=float)[:, None], timestamps=x_stamps),
                              nmi.Categorical(numbers % 50, timestamps=label_stamps, encoding_method='full_trajectory'),
                              window_size=window)
        samples = np.rint(np.asarray(rows.stream('x').data)[:, 0, :]).astype(int)
        slots = np.asarray(rows.stream('y').data)[:, 0, :].reshape(len(samples), -1, 50)
        return rows, samples, np.where(slots.sum(2) > 0, slots.argmax(2), -1)

    @staticmethod
    def _stamps(kind, n=20000):
        rng = np.random.default_rng(5)
        k = np.arange(n)
        if kind == 'a regular clock':
            return k * 0.01
        if kind == 'a jitter of 5 % of a period':
            return k * 0.01 + rng.normal(0, 0.0005, n)
        if kind == '100.02 Hz with a jitter of 1 % of a period':
            return k / 100.02 + rng.normal(0, 0.01 / 100.02, n)
        if kind == 'intervals of 10 ms with a noise of 2 %':
            return np.concatenate([[0.0], np.cumsum(0.01 * (1 + rng.normal(0, 0.02, n - 1)))])
        return 0.01 * k * (1 + 1e-3 * k / n)                     # a rate that falls by 0.2 % over the recording

    @pytest.mark.parametrize('window', [0.01, 0.05])
    @pytest.mark.parametrize('kind', ['a regular clock', 'a jitter of 5 % of a period',
                                      '100.02 Hz with a jitter of 1 % of a period',
                                      'intervals of 10 ms with a noise of 2 %',
                                      'a rate that falls by 0.2 % over the recording'])
    def test_labels_on_the_stamps_of_a_continuous_signal_hold_the_labels_of_its_samples(self, kind, window):
        # At 100.02 Hz the starts of the windows move through every place between two samples. Stamps whose
        # intervals have a noise, or whose rate falls, lie more than half a period off the line fitted to them.
        stamps = self._stamps(kind)
        rows, samples, labels = self._rows(stamps, stamps, window)
        values = nmi.Continuous(np.arange(len(stamps), dtype=float)[:, None], timestamps=stamps)
        assert rows.n_windows_retained == create_dataset(values, values, window_size=window).n_windows_retained
        assert np.all(labels == samples % 50)

    @pytest.mark.parametrize('late', [0.3, 0.44, 0.46, 0.48, 0.499, 0.52, 0.7])
    def test_labels_on_a_second_clock_hold_the_labels_of_the_samples_of_a_continuous_signal_on_that_clock(self, late):
        # The labels and the continuous signal share a clock that lies `late` periods after the clock of X, with a
        # jitter of 1 % of a period. A start that lies up to 0.55 periods after a sample reads that sample.
        n = 4000
        t = np.arange(n) * 0.01
        stamps = t + late * 0.01 + np.random.default_rng(7).normal(0, 0.0001, n)
        x = nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=t)
        labels = create_dataset(x, nmi.Categorical(np.arange(n) % 50, timestamps=stamps, encoding_method='full_trajectory'),
                                window_size=0.05)
        values = create_dataset(x, nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=stamps), window_size=0.05)
        assert np.array_equal(labels.window_times, values.window_times)
        slots = np.asarray(labels.stream('y').data)[:, 0, :].reshape(len(labels.window_times), -1, 50)
        held = np.where(slots.sum(2) > 0, slots.argmax(2), -1)
        assert np.all(held == np.rint(np.asarray(values.stream('y').data)[:, 0, :]).astype(int) % 50)

    def test_labels_that_start_three_samples_later_keep_every_window_and_their_own_samples(self):
        # The starts of the windows lie a rounding error after most of the stamps that they stand for.
        t = np.arange(3000) * 0.01
        rows, samples, labels = self._rows(t, t[3:], 0.01, numbers=np.arange(3, 3000))
        # 2997 windows. Rows one sample apart do not move, so the call keeps no step for the offset of the windows.
        assert rows.n_windows_retained == 2997
        assert np.all(labels[:, 0] == samples[:, 0] % 50)

    @pytest.mark.parametrize('share', [0.0, 0.001, 0.01, 0.05])
    def test_a_jitter_of_up_to_five_percent_of_a_period_changes_no_row(self, share):
        t = np.arange(2000) * 0.01
        stamps = t + np.random.default_rng(0).normal(0, share * 0.01, len(t)) if share else t
        rows, samples, labels = self._rows(stamps, stamps, 0.05)
        # 400 windows, less the last step that a default call keeps for the offset of the windows.
        assert rows.n_windows_retained == 399 and np.all(labels == samples % 50)

    def test_labels_on_a_clock_three_tenths_of_a_period_late_keep_their_samples(self):
        t = np.arange(2000) * 0.01
        jitter = np.random.default_rng(1).normal(0, 0.0005, (2, len(t)))
        rows, samples, labels = self._rows(t + jitter[0], t + 0.003 + jitter[1], 0.05)
        assert np.all(labels == samples % 50)

    def test_a_start_midway_between_two_samples_reads_the_earlier_one_first(self):
        window, slot, sample = slotted_samples(np.array([0.995, 1.005, 1.015]), np.array([1.0]), 2, 0.01, window_size=0.02)
        assert (window.tolist(), slot.tolist(), sample.tolist()) == ([0, 0], [0, 1], [0, 1])

    def test_neither_rounding_nor_the_jitter_of_a_stamp_moves_a_sample_into_another_slot(self):
        first = np.arange(0, 1990, 5)                              # the first sample of each window of 5 slots
        on_slots = 1.0 + np.arange(2000) * 0.01                    # each stamp a rounding error from a slot start
        # The stamps lie 0.4 periods late with a jitter of 5 % of a period. About one stamp in fifty lies more than half
        # a period after the start of its slot. The clock fitted to the stamps does not.
        late = on_slots + 0.004 + np.random.default_rng(0).normal(0, 0.0005, 2000)
        for stamps in (on_slots, late):
            window, slot, sample = slotted_samples(stamps, 1.0 + first * 0.01, 5, 0.01, window_size=0.05)
            assert len(sample) == 5 * len(first) and np.all(sample == first[window] + slot)

    def test_on_stamps_that_fit_no_clock_a_window_holds_the_samples_of_a_continuous_window(self):
        # The first two stamps lie 2 ms apart on a clock of 10 ms. The start of the first window reads the first
        # sample. Its second slot holds the sample that follows it.
        stamps = np.array([0.999, 1.001, 1.01, 1.02])
        window, slot, sample = slotted_samples(stamps, np.array([1.0, 1.01]), 2, 0.01, window_size=0.02)
        assert list(zip(window.tolist(), slot.tolist(), sample.tolist())) == [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)]
        first, found = nearest_samples(stamps, np.array([1.0, 1.01]), 0.01, stretches(stamps, 0.01, 1.5))
        assert found.all() and first.tolist() == [0, 2]

    def test_a_label_after_a_hole_goes_into_the_first_slot_whose_start_reads_it(self):
        # The samples at 3 s and 4 s are missing. The samples after the hole lie 0.47 periods late. The start of the
        # slot at 5 s lies 0.47 periods before the sample at 5.47 s. It reads no sample, because a start reads the
        # first sample of a stretch only from 0.45 periods before it. The start at 6 s lies 0.53 periods after that
        # sample and reads it, as a continuous window that starts at 6 s does.
        stamps = np.array([0.0, 1.0, 2.0, 5.47, 6.47, 7.47])
        window, slot, sample = slotted_samples(stamps, np.array([0.0]), 8, 1.0, window_size=8.0)
        assert slot.tolist() == [0, 1, 2, 6, 7] and sample.tolist() == [0, 1, 2, 3, 4]


class TestALabelSlowerThanTheWindowBelongsToOneWindow:
    """A window that is shorter than one period of its labels holds a label only when the label lies at most 0.55
    windows before its start or less than 0.45 windows after it. A label that is slower than the window therefore
    belongs to the window whose start is nearest to it. The other windows hold no label, and the call drops them and
    says why. Each label holds its own number, so a row shows which label it holds."""

    # X has 100 samples in a second from 0 s, or from 1 s where the labels begin after it. One label comes every 2 s.
    # The grid starts on the first sample of X at or after the latest start of the two signals, so the labels lie
    # 0.006 s before a start, 0.15 s after a start or 0.40 s after a start.
    PLACES = {'just before a start': (1.0, 3.004), 'on 0.15 s after a start': (0.0, 1.15),
              'on 0.40 s after a start': (0.0, 1.40)}

    @staticmethod
    def _rows(x_start, first_label, step=None, encoding='full_trajectory', every=2.0, n_labels=95):
        stamps = first_label + np.arange(n_labels) * every
        x = nmi.Continuous(np.random.default_rng(0).normal(size=(20000, 1)), timestamps=x_start + np.arange(20000) / 100.0)
        labels = nmi.Categorical(np.arange(n_labels), timestamps=stamps, encoding_method=encoding)
        rows = create_dataset(x, labels, window_size=0.5, **({'step_size': step} if step else {}))
        data = np.asarray(rows.stream('y').data)[:, 0, :]
        return rows, stamps, data, data.argmax(1)

    @pytest.mark.filterwarnings('ignore::UserWarning')
    @pytest.mark.parametrize('encoding', ['majority_vote', 'probability', 'full_trajectory'])
    @pytest.mark.parametrize('place', list(PLACES))
    def test_each_label_is_held_by_the_window_whose_start_is_nearest_to_it(self, place, encoding):
        rows, stamps, _, held = self._rows(*self.PLACES[place], encoding=encoding)
        starts = np.asarray(rows.window_times)
        assert np.bincount(held, minlength=len(stamps)).max() == 1
        inner = (stamps > starts[0] + 0.5) & (stamps < starts[-1] - 0.5)
        assert np.all(np.isin(np.flatnonzero(inner), held))
        since = stamps[held] - starts
        assert np.all((since >= -0.275 - 1e-9) & (since < 0.225))

    @pytest.mark.filterwarnings('ignore::UserWarning')
    def test_the_three_encodings_give_the_same_rows(self):
        built = [self._rows(*self.PLACES['on 0.40 s after a start'], encoding=encoding)
                 for encoding in ('majority_vote', 'probability', 'full_trajectory')]
        for rows, _, data, _ in built[1:]:
            assert np.array_equal(rows.window_times, built[0][0].window_times) and np.array_equal(data, built[0][2])

    @pytest.mark.filterwarnings('ignore::UserWarning')
    def test_with_a_step_of_a_fifth_of_the_window_each_label_is_held_by_five_windows(self):
        rows, stamps, _, held = self._rows(*self.PLACES['on 0.15 s after a start'], step=0.1)
        starts = np.asarray(rows.window_times)
        inner = (stamps > starts[0] + 0.5) & (stamps < starts[-1] - 0.5)
        assert np.all(np.bincount(held, minlength=len(stamps))[inner] == 5)

    def test_the_call_drops_the_windows_without_a_label_and_names_that_cause(self):
        with pytest.warns(UserWarning, match='dropped') as caught:
            rows, stamps, _, _ = self._rows(*self.PLACES['on 0.15 s after a start'])
        message = next(str(w.message) for w in caught if 'dropped' in str(w.message))
        unlabelled = rows.n_windows_built - rows.n_windows_retained
        assert f"has no label in {unlabelled} of them" in message
        assert 'min_coverage_fraction' not in message

    def test_labels_as_fast_as_the_window_are_read_as_a_continuous_window_reads_them(self):
        # One label every 0.5 s, 0.40 s after a start. Each window holds the label that is stamped 0.10 s before it,
        # as a continuous window on the same stamps holds that sample.
        stamps = 1.40 + np.arange(390) * 0.5
        x = nmi.Continuous(np.arange(20000, dtype=float)[:, None], timestamps=np.arange(20000) / 100.0)
        labels = create_dataset(x, nmi.Categorical(np.arange(390), timestamps=stamps), window_size=0.5)
        values = create_dataset(x, nmi.Continuous(np.arange(390, dtype=float)[:, None], timestamps=stamps), window_size=0.5)
        assert np.array_equal(labels.window_times, values.window_times)
        held = np.asarray(labels.stream('y').data)[:, 0, :].argmax(1)
        assert np.array_equal(held, np.rint(np.asarray(values.stream('y').data)[:, 0, 0]).astype(int))

    def test_a_label_midway_between_two_starts_belongs_to_the_later_one(self):
        # A window of 0.5 s on labels every 2 s. The label at 10 s lies 0.25 s after the start at 9.75 s and 0.25 s
        # before the start at 10.25 s. A label is held from 0.55 windows before a start to less than 0.45 windows
        # after it, so the start at 10.25 s holds it. The starts at 10.7 s and 9.3 s lie more than half a window away.
        stamps = np.array([6.0, 8.0, 10.0, 12.0, 14.0])
        window, slot, sample = slotted_samples(stamps, np.array([9.3, 9.75, 10.25, 10.7]), 1, 2.0, window_size=0.5)
        assert window.tolist() == [2] and slot.tolist() == [0] and sample.tolist() == [2]

    def test_a_window_within_a_hundredth_of_a_period_of_one_period_holds_the_sample_that_its_start_reads(self):
        # The period of 0.0101 s is longer than the window of 0.01 s by less than a hundredth of a period, so the
        # window counts as one period (samples_in). The start lies 0.00452 s before a sample. That is 0.448 periods
        # and 0.452 windows. A start reads a sample that lies less than 0.45 periods after it, so the window holds it.
        stamps = np.arange(10) * 0.0101
        window, _, sample = slotted_samples(stamps, np.array([stamps[4] - 0.00452]), 1, 0.0101, window_size=0.01)
        assert window.tolist() == [0] and sample.tolist() == [4]


class TestLabelsReadAtTheirTimeStamps:
    """``nmi.Categorical(reading_method='timestamps')`` gives a window every label that is stamped inside it. A label
    goes into the slot that its stamp falls in, counted in label periods from the start of the window. Under
    ``encoding_method='full_trajectory'`` a slot holds the number of its labels of each category."""

    @staticmethod
    def _random_times():
        """X at 100 Hz for 200 s and 666 labels at random times, about one every 0.3 s."""
        t = np.arange(20000) / 100.0 + np.random.default_rng(3).normal(0, 0.0002, 20000)
        return t, np.sort(np.random.default_rng(9).uniform(0, 200.0, 666))

    @staticmethod
    def _rows(t, stamps, values, window=0.5, **settings):
        x = nmi.Continuous(np.arange(len(t), dtype=float)[:, None], timestamps=t)
        rows = create_dataset(x, nmi.Categorical(values, timestamps=stamps, **settings), window_size=window)
        return rows, np.asarray(rows.stream('y').data)[:, 0, :]

    @pytest.mark.filterwarnings('ignore::UserWarning')
    @pytest.mark.parametrize('encoding', ['majority_vote', 'probability', 'full_trajectory'])
    def test_each_row_holds_the_labels_stamped_inside_its_window(self, encoding):
        t, stamps = self._random_times()
        classes = np.random.default_rng(5).integers(0, 3, len(stamps))
        rows, data = self._rows(t, stamps, classes, encoding_method=encoding, reading_method='timestamps')
        intervals = np.diff(stamps)
        median = np.median(intervals)
        period = intervals[(intervals > 0.5 * median) & (intervals <= 1.5 * median)].mean()
        n_slots = samples_in(0.5, period)
        for row, start in zip(data, np.asarray(rows.window_times)):
            inside = np.flatnonzero((stamps >= start) & (stamps < start + 0.5))
            counts = np.bincount(classes[inside], minlength=3)
            if encoding == 'majority_vote':
                expected = np.eye(3)[counts.argmax()]
            elif encoding == 'probability':
                expected = counts / counts.sum()
            else:
                expected = np.zeros((n_slots, 3))
                slots = np.minimum(np.floor((stamps[inside] - start) / period + 1e-6).astype(int), n_slots - 1)
                np.add.at(expected, (slots, classes[inside]), 1.0)
            np.testing.assert_allclose(row, expected.ravel(), atol=1e-6)

    def test_a_slot_counts_the_labels_of_each_category(self):
        # Labels every 10 ms on the samples of X, three classes in turn. One more label of class 0 lies 3 ms after the
        # label at 0.30 s, which has class 0. One more label of class 1 lies 3 ms after the label at 0.60 s, which has
        # class 0. A window of 0.03 s has three slots, and both extra labels fall into the first slot of their window.
        t = np.arange(3000) / 100.0
        stamps, classes = np.r_[t, 0.303, 0.603], np.r_[np.arange(3000) % 3, 0, 1]
        order = np.argsort(stamps, kind='stable')
        rows, data = self._rows(t, stamps[order], classes[order], window=0.03, encoding_method='full_trajectory',
                                reading_method='timestamps')
        starts = np.asarray(rows.window_times)
        two_of_one = data[np.argmin(np.abs(starts - 0.30))].reshape(3, 3)
        one_of_each = data[np.argmin(np.abs(starts - 0.60))].reshape(3, 3)
        assert two_of_one.tolist() == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
        assert one_of_each.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]

    @pytest.mark.filterwarnings('ignore::UserWarning')
    def test_under_the_clock_every_slot_holds_one_label_at_most(self):
        t, stamps = self._random_times()
        _, data = self._rows(t, stamps, np.random.default_rng(5).integers(0, 3, len(stamps)),
                             encoding_method='full_trajectory', reading_method='clock')
        assert set(np.unique(data.reshape(len(data), -1, 3).sum(2)).tolist()) <= {0.0, 1.0}

    @pytest.mark.filterwarnings('ignore::UserWarning')
    def test_one_label_every_one_to_three_seconds_is_held_by_the_window_that_it_is_stamped_in(self):
        t = np.arange(20000) / 100.0
        stamps = np.cumsum(np.random.default_rng(9).uniform(1.0, 3.0, 99))
        rows, data = self._rows(t, stamps, np.arange(99), reading_method='timestamps')
        starts = np.asarray(rows.window_times)
        held = data.argmax(1)
        assert np.array_equal(starts, starts[np.searchsorted(starts, stamps[held], side='right') - 1])
        assert np.all(stamps[held] < starts + 0.5) and len(set(held.tolist())) == len(held)
        assert len(held) == int(np.sum((stamps >= starts[0]) & (stamps < starts[-1] + 0.5)))

    @pytest.mark.filterwarnings('ignore::UserWarning')
    def test_a_label_on_the_start_of_a_window_belongs_to_that_window(self):
        # The starts of the grid are sums of the step, so a label on a start lies a rounding error before or after it.
        t = np.arange(20000) / 100.0
        x = nmi.Continuous(np.arange(20000, dtype=float)[:, None], timestamps=t)
        starts = np.asarray(create_dataset(x, x, window_size=0.5).window_times)
        stamps = starts[::4][1:60]
        for at in (np.nextafter(stamps, -np.inf), stamps, np.nextafter(stamps, np.inf)):
            rows, data = self._rows(t, at, np.arange(len(at)), reading_method='timestamps')
            held_at = np.asarray(rows.window_times)
            assert np.allclose(held_at, stamps) and np.array_equal(data.argmax(1), np.arange(len(at)))

    def test_a_reading_method_that_the_library_does_not_know_is_refused(self):
        t = np.arange(2000) / 100.0
        with pytest.raises(ValueError, match=r"nmi.Categorical\(reading_method=...\) of `y` must be one of 'clock' or "
                                             r"'timestamps'. It is 'stamps'."):
            self._rows(t, t, np.arange(2000) % 3, reading_method='stamps')

    @pytest.mark.filterwarnings('ignore::UserWarning')
    def test_the_grid_starts_on_a_sample_of_a_signal_that_is_read_on_a_clock(self):
        # The labels come first in the call and begin 3 ms after X. Labels read at their time stamps lie on no clock,
        # so the grid starts on the sample of X at or after the first label.
        t, stamps = self._random_times()
        x = nmi.Continuous(np.arange(len(t), dtype=float)[:, None], timestamps=t)
        labels = nmi.Categorical(np.arange(len(stamps)) % 3, timestamps=stamps, reading_method='timestamps')
        rows = create_dataset(labels, x, window_size=0.5)
        assert rows.plan.route == 'grid'
        assert rows.plan.rows()['origin'] == t[np.searchsorted(t, stamps[0])]


class TestTheCallWarnsWhenItsLabelsLieOnNoClock:
    """Under the default ``reading_method='clock'`` a call counts the held labels that are stamped more than 0.8
    slots before the time of their slot or more than 0.7 slots after it. A slot is one label period long and at most
    as long as the window. When the count is above 0, the call warns and names ``reading_method='timestamps'``."""

    @staticmethod
    def _cases():
        rng, draw, n = np.random.default_rng(5), np.random.default_rng(9), 20000
        x = np.arange(n) / 100.0 + rng.normal(0, 0.0002, n)
        missing = np.delete(np.arange(n), np.concatenate([np.arange(k, k + 3) for k in range(500, n, 500)]))
        clocks = [('the stamps of X', x.copy())]
        clocks += [(f'a second clock {d:+g} periods off', (np.arange(n) + d) / 100.0 + rng.normal(0, 0.0002, n))
                   for d in (-0.5, -0.3, 0.3, 0.44, 0.46)]
        clocks += [('a clock at 100.02 Hz', np.arange(n) / 100.02 + rng.normal(0, 0.0002, n)),
                   ('the stamps of X with 3 labels missing in every 500', x[missing]),
                   ('a clock with a jitter of 5 % of a period', np.arange(n) / 100.0 + rng.normal(0, 0.0005, n))]
        cases = [(True, f'{name}, window {window:g}', stamps, window) for window in (0.5, 0.01) for name, stamps in clocks]
        slow = np.arange(100) * 2.0 + 0.15 + draw.normal(0, 0.002, 100)
        cases += [(True, 'a clock at 30 Hz', np.arange(6000) / 30.0 + rng.normal(0, 0.0006, 6000), 0.5),
                  (True, 'a clock at 40 Hz', np.arange(8000) / 40.0 + rng.normal(0, 0.0005, 8000), 0.0625),
                  (True, 'one label every 2 s, window 0.5', slow, 0.5), (True, 'one label every 2 s, window 3', slow, 3.0)]
        trials, events = np.cumsum(draw.uniform(1.0, 3.0, 100)), np.sort(draw.uniform(0, 200.0, 666))
        cases += [(False, 'a clock at 10 Hz with one more label', np.sort(np.r_[np.arange(2000) / 10.0, 50.033]), 0.5),
                  (False, 'one label every 0.3 s with a jitter of 20 %',
                   np.sort(np.arange(0.05, 200.0, 0.3) + draw.normal(0, 0.06, 667)), 0.5),
                  (False, 'one label every 1 to 3 s, window 0.5', trials, 0.5),
                  (False, 'one label every 1 to 3 s, window 3', trials, 3.0),
                  (False, 'labels at random times, window 0.5', events, 0.5),
                  (False, 'labels at random times, window 1', events, 1.0)]
        return x, {name: (on_a_clock, stamps, window) for on_a_clock, name, stamps, window in cases}

    X, CASES = _cases.__func__()

    @pytest.mark.parametrize('case', list(CASES))
    def test_the_call_names_the_reading_at_the_time_stamps_only_for_labels_on_no_clock(self, case):
        on_a_clock, stamps, window = self.CASES[case]
        x = nmi.Continuous(np.arange(len(self.X), dtype=float)[:, None], timestamps=self.X)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            create_dataset(x, nmi.Categorical(np.arange(len(stamps)) % 50, timestamps=stamps), window_size=window)
        named = [str(w.message) for w in caught if "reading_method='timestamps'" in str(w.message)]
        assert not named if on_a_clock else len(named) == 1 and 'as samples on a clock' in named[0]


class TestALabelWithTheStampOfTheSampleBesideItIsNotCounted:
    """The call leaves a far label out of its count when every other signal on a clock holds, in the same window at
    the place of the slot, a sample with the time stamp of the label. Such a label is the label of the sample beside
    it, as when X and the labels are two channels of one device and share their time stamps. Its row is then right,
    also where the stamps drift off the clock that the reader fits to them."""

    @staticmethod
    def _shared():
        """Seven kinds of time stamps at 100 Hz for 200 s, as two channels of one device have them. The last four
        lie 0.67 to 3.33 periods off the line fitted to them."""
        rng, k, n = np.random.default_rng(5), np.arange(20000), 20000
        return {'a regular clock': k * 0.01,
                'a jitter of 5 % of a period': k * 0.01 + rng.normal(0, 0.0005, n),
                '100.02 Hz with a jitter of 1 % of a period': k / 100.02 + rng.normal(0, 0.01 / 100.02, n),
                'intervals of 10 ms with a noise of 1 %': np.r_[0.0, np.cumsum(0.01 * (1 + rng.normal(0, 0.01, n - 1)))],
                'intervals of 10 ms with a noise of 2 %': np.r_[0.0, np.cumsum(0.01 * (1 + rng.normal(0, 0.02, n - 1)))],
                'a rate that falls by 0.04 %': 0.01 * k * (1 + 2e-4 * k / n),
                'a rate that falls by 0.2 %': 0.01 * k * (1 + 1e-3 * k / n)}

    SHARED = _shared.__func__()
    DRIFT, REGULAR = SHARED['a rate that falls by 0.2 %'], np.arange(20000) * 0.01

    @staticmethod
    def _named(signals, window):
        """The warnings of the call that name ``reading_method='timestamps'``."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            create_dataset(signals, window_size=window)
        return [str(w.message) for w in caught if "reading_method='timestamps'" in str(w.message)]

    @staticmethod
    def _signals(x, labels, **others):
        """X, the labels and further continuous signals, each on its own time stamps."""
        signals = {'x': nmi.Continuous(np.zeros((len(x), 1)), timestamps=x),
                   'y': nmi.Categorical(np.arange(len(labels)) % 7, timestamps=labels)}
        signals.update({name: nmi.Continuous(np.zeros((len(t), 1)), timestamps=t) for name, t in others.items()})
        return signals

    @pytest.mark.parametrize('window', [0.01, 0.05])
    @pytest.mark.parametrize('kind', list(SHARED))
    def test_labels_on_the_time_stamps_of_x_give_no_warning(self, kind, window):
        stamps = self.SHARED[kind]
        assert not self._named(self._signals(stamps, stamps), window)

    def test_labels_on_the_time_stamps_of_every_other_signal_give_no_warning(self):
        assert not self._named(self._signals(self.DRIFT, self.DRIFT, w=self.DRIFT), 0.01)

    def test_a_second_categorical_signal_on_the_same_time_stamps_gives_no_warning(self):
        signals = self._signals(self.DRIFT, self.DRIFT)
        signals['z'] = nmi.Categorical(np.arange(20000) % 3, timestamps=self.DRIFT)
        assert not self._named(signals, 0.05)

    def test_a_signal_on_another_clock_keeps_the_warning(self):
        # W and the labels share stamps that drift, but X lies on a regular clock. The labels then lie up to one
        # period from the samples of X.
        assert len(self._named(self._signals(self.REGULAR, self.DRIFT, w=self.DRIFT), 0.01)) == 1

    def test_a_categorical_signal_on_another_clock_keeps_the_warning(self):
        signals = self._signals(self.DRIFT, self.DRIFT)
        signals['z'] = nmi.Categorical(np.arange(20000) % 3, timestamps=self.REGULAR)
        named = self._named(signals, 0.05)
        assert len(named) == 1 and 'signal `y`' in named[0]

    def test_labels_that_drift_alone_keep_the_warning(self):
        assert len(self._named(self._signals(self.REGULAR, self.DRIFT), 0.05)) == 1

    def test_an_x_read_with_an_interpolation_leaves_no_label_out(self):
        # X is read at the times of its slots, so it is no signal on a clock, and every far label counts.
        signals = self._signals(self.DRIFT, self.DRIFT)
        signals['x'] = nmi.Continuous(np.zeros((20000, 1)), timestamps=self.DRIFT, interpolation_method='linear')
        assert len(self._named(signals, 0.05)) == 1

    def test_slow_labels_with_a_jitter_of_a_tenth_of_a_period_keep_the_warning(self):
        # One label every 2 s with a jitter of 10 % of a period, beside X at 100 Hz. A slot is as long as the window.
        x = np.arange(20000) / 100.0 + np.random.default_rng(5).normal(0, 0.0002, 20000)
        stamps = np.arange(100) * 2.0 + 0.15 + np.random.default_rng(0).normal(0, 0.2, 100)
        assert len(self._named(self._signals(x, stamps), 0.5)) == 1


class TestASlowLabelFollowsItsRuleOnEveryRoute:
    """A window that is shorter than one period of its labels holds a label only when the label lies at most 0.55
    windows before its start or less than 0.45 windows after it. Both bounds lie a millionth of a window earlier. A
    call on a regular clock whose step is a whole number of label periods follows the rule as well, because it takes
    the grid in time. X holds its sample number, and each label holds its own number."""

    @staticmethod
    def _x(start=0.0, n=20000):
        """X at 100 Hz from ``start``."""
        return nmi.Continuous(np.arange(n, dtype=float)[:, None], timestamps=start + np.arange(n) / 100.0)

    @staticmethod
    def _held(rows):
        """The number of the label that each row holds, and the start of each row."""
        return np.asarray(rows.stream('y').data)[:, 0, :].argmax(1), np.asarray(rows.window_times)

    @pytest.mark.parametrize('first', [0.0, 0.1, 0.2, 0.3, 0.6, 0.9])
    def test_on_exact_time_stamps_a_window_holds_a_label_only_within_the_bounds(self, first):
        # X at 100 Hz from 0 s, one label every 2 s from `first`, a window of 0.5 s and a step of 2 s.
        stamps = first + np.arange(98) * 2.0
        rows = create_dataset(self._x(), nmi.Categorical(np.arange(98), timestamps=stamps), window_size=0.5,
                              step_size=2.0)
        held, starts = self._held(rows)
        since = stamps[held] - starts
        assert np.all((since >= -0.275 - 1e-9) & (since < 0.225)) and len(set(held.tolist())) == len(held)

    @pytest.mark.parametrize('first', [-0.3, -0.9])
    def test_a_call_whose_windows_hold_no_label_of_their_own_stops(self, first):
        # Every label lies 0.6 or 1.8 windows before the start of a window and farther from the next start.
        stamps = first + np.arange(98) * 2.0
        with pytest.raises(ValueError, match="No window is left.*has no label in"):
            create_dataset(self._x(), nmi.Categorical(np.arange(98), timestamps=stamps), window_size=0.5,
                           step_size=2.0)

    def test_labels_with_a_sample_rate_follow_the_bounds_as_well(self):
        # Labels at 0.5 Hz without time stamps lie at 0 s, 2 s and so on. X starts at 0.9 s, so every label lies
        # 1.8 windows before the start of a window or 2.2 windows after it.
        with pytest.raises(ValueError, match="No window is left.*has no label in"):
            create_dataset(self._x(0.9, 10000), nmi.Categorical(np.arange(50), sample_rate=0.5), window_size=0.5,
                           step_size=2.0)

    def test_a_moved_row_holds_a_label_only_within_the_bounds_of_its_moved_window(self):
        # One label every 2 s from 0.1 s. With a step of 2 s no offset of whole periods but 0 lies inside one step, so
        # the rows do not move. With a step of 4 s the rows move by 2 s, a whole number of the periods of both signals,
        # and every moved row holds a label within the bounds of its moved window.
        stamps = 0.1 + np.arange(98) * 2.0
        still = create_dataset(self._x(), nmi.Categorical(np.arange(98), timestamps=stamps), window_size=0.5,
                               step_size=2.0).plan
        assert RowPlan(still.streams, shift=True).offsets() == [0.0]
        plan = create_dataset(self._x(), nmi.Categorical(np.arange(98), timestamps=stamps), window_size=0.5,
                              step_size=4.0).plan
        moving = RowPlan(plan.streams, shift=True)
        assert np.allclose(moving.offsets(), [0.0, 2.0])
        shifter = moving.rows()['shifter']
        for seconds in moving.offsets():
            moved = shifter.windows_at(int(round(seconds * 100)) if moving.route == 'unfold' else seconds)
            start = np.asarray(moved['x'])[:, 0, 0] / 100.0
            since = stamps[np.asarray(moved['y'])[:, 0, :].argmax(1)] - start
            assert np.all((since >= -0.275 - 1e-9) & (since < 0.225))

    @pytest.mark.parametrize('place', [0.0, -1e-9, 1e-9])
    def test_a_label_on_the_bound_after_a_start_is_held_by_one_window(self, place):
        # One label every 0.075 s and a window of 0.05 s. Every third label lies 0.45 windows after a start and 0.55
        # windows before the next start, or a billionth of a second earlier or later.
        stamps = 0.0075 + place + np.arange(533) * 0.075
        x = nmi.Continuous(np.zeros((4000, 1)), timestamps=np.arange(4000) / 100.0)
        held, _ = self._held(create_dataset(x, nmi.Categorical(np.arange(533), timestamps=stamps), window_size=0.05))
        assert np.bincount(held).max() == 1

    def test_labels_stamped_in_whole_milliseconds_are_held_by_one_window(self):
        # One label every 0.3 s from -0.21 s, rounded to whole milliseconds, and a window of 0.2 s.
        stamps = np.round(-0.21 + np.arange(134) * 0.3, 3)
        x = nmi.Continuous(np.zeros((4000, 1)), timestamps=np.arange(4000) / 100.0)
        held, _ = self._held(create_dataset(x, nmi.Categorical(np.arange(134), timestamps=stamps), window_size=0.2))
        assert np.bincount(held).max() == 1

    def test_a_sample_within_a_millionth_of_a_window_before_the_bound_belongs_to_the_later_window(self):
        # A window of 1 s on samples every 4 s. The sample at 12.45 s, half a millionth of a window earlier, lies
        # 0.45 windows after the start at 12 s and 0.55 windows before the start at 13 s.
        stamps = np.arange(10) * 4.0 + 0.45 - 0.5e-6
        window, _, sample = slotted_samples(stamps, np.array([12.0, 13.0]), 1, 4.0, window_size=1.0)
        assert window.tolist() == [1] and sample.tolist() == [3]


class TestLabelsThatShareATimeStamp:
    """Labels that are read at their time stamps can share one, and a slot then counts both. The period of the labels,
    the median interval of their time stamps, must stay above 0. The reading on a clock holds one sample at each time,
    so it refuses labels that share a time stamp and names the reading at the time stamps."""

    @staticmethod
    def _rows(extra_class, encoding='full_trajectory', reading='timestamps'):
        """X at 100 Hz for 60 s and one label every 0.1 s from 0.05 s, of the classes 0, 1 and 2 in turn. One more
        label of ``extra_class`` shares the time stamp of the label at 20.05 s, whose class is 2. The window of 0.5 s
        that starts at 20.05 s has five slots and holds six labels."""
        stamps = 0.05 + np.arange(550) * 0.1
        classes = np.arange(550) % 3
        stamps, classes = np.insert(stamps, 201, stamps[200]), np.insert(classes, 201, extra_class)
        x = nmi.Continuous(np.random.default_rng(1).normal(size=(6000, 1)), timestamps=np.arange(6000) / 100.0)
        rows = create_dataset(x, nmi.Categorical(classes, timestamps=stamps, encoding_method=encoding,
                                                 reading_method=reading), window_size=0.5)
        starts = np.asarray(rows.window_times)
        return np.asarray(rows.stream('y').data)[np.argmin(np.abs(starts - stamps[200])), 0, :]

    @pytest.mark.parametrize('encoding, expected', [('majority_vote', [0, 0, 1]), ('probability', [2 / 6, 1 / 6, 3 / 6]),
                                                    ('full_trajectory', [0, 0, 2, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0])])
    def test_two_labels_with_one_time_stamp_are_read_under_each_encoding(self, encoding, expected):
        np.testing.assert_allclose(self._rows(2, encoding), expected, atol=1e-6)

    def test_two_labels_of_two_classes_fill_two_columns_of_one_slot(self):
        assert self._rows(0).reshape(5, 3)[0].tolist() == [1, 0, 1]

    def test_two_labels_on_every_time_stamp_stop_the_call_with_the_reason(self):
        stamps = np.repeat(np.sort(np.random.default_rng(1).uniform(0.1, 55, 150)), 2)
        x = nmi.Continuous(np.zeros((6000, 1)), timestamps=np.arange(6000) / 100.0)
        with pytest.raises(ValueError, match="The period of the labels of .* is 0, because half or more of the intervals"):
            create_dataset(x, nmi.Categorical(np.arange(300) % 3, timestamps=stamps, reading_method='timestamps'),
                           window_size=0.5)

    def test_under_the_clock_two_labels_with_one_time_stamp_stop_the_call_and_name_the_setting(self):
        with pytest.raises(ValueError, match=r"1 of the 551 labels of .* have the time stamp of the label before them.*"
                                             r"reading_method='timestamps'"):
            self._rows(2, reading='clock')

    def test_time_stamps_that_go_back_are_refused_under_the_reading_at_the_time_stamps(self):
        x = nmi.Continuous(np.zeros((6000, 1)), timestamps=np.arange(6000) / 100.0)
        with pytest.raises(ValueError, match="must not decrease from one label to the next"):
            create_dataset(x, nmi.Categorical([0, 1, 2, 0], timestamps=[1.0, 2.0, 1.5, 3.0], reading_method='timestamps'),
                           window_size=0.5)
