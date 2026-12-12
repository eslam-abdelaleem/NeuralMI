# tests/test_recorded_samples.py
"""A window of a continuous stream contains recorded samples. A window of n values holds n samples of
one stretch that follow each other, from the sample nearest to its start. A window that its stretch cannot fill
is dropped, and so is a window whose start lies in a hole or outside the recording."""
import logging
import neural_mi as nmi
from collections import OrderedDict

import numpy as np
import pytest
import torch

from neural_mi.data import create_dataset
from neural_mi.data.grid import (WindowManager, _fitted_clock, nearest_samples, samples_in, slotted_samples,
                                 stream_period, stretches)
from neural_mi.data.plan import RowPlan, resolve_stream
from neural_mi.data.processors import ContinuousWindowDataset, create_single_dataset


def _stream(stamps, values=None, kind='continuous', **settings):
    """A stream whose values are the indices of its samples unless given, so a window shows which samples it
    read."""
    stamps = np.asarray(stamps, dtype=float)
    values = np.arange(len(stamps), dtype=float)[:, None] if values is None else values
    return resolve_stream(values, stamps, kind, settings)


def _read(stamps, starts, window, **settings):
    """The windows of a continuous stream at ``starts``, and which of them are valid."""
    dataset = ContinuousWindowDataset(_stream(stamps, window_size=window, **settings))
    manager = WindowManager(window, step_size=window)
    manager.window_times, manager.n_windows = np.asarray(starts, dtype=float), len(starts)
    manager.t_start, manager.t_end = float(starts[0]), float(starts[-1]) + window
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


def test_a_step_that_does_not_fit_a_stream_gives_one_line_of_the_log(caplog):
    x, y = np.arange(1000) / 25.0, np.arange(4000) / 100.0
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        create_dataset({'x': nmi.Continuous(np.random.randn(1000, 1), timestamps=x), 'y': nmi.Continuous(np.random.randn(4000, 1), timestamps=y)}, window_size=0.5, step_size=0.25)
    lines = [r.message for r in caplog.records if "samples of the signal `x`" in r.message]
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


def test_rows_one_sample_apart_move_to_the_next_sample_above_half_a_period():
    stamps = np.arange(300.0) + np.random.default_rng(5).uniform(-0.01, 0.01, 300)
    plan = RowPlan(OrderedDict(x=_stream(stamps, window_size=5.0, step_size=1.0)), shift=True)
    rows = plan.rows()
    shifter = rows['shifter']
    assert plan.route == 'grid' and shifter.moves
    moved = shifter.windows_at(0.6)['x'][:, 0, :].numpy()
    unmoved = rows['windows']['x'][:, 0, :].numpy()
    np.testing.assert_array_equal(moved[:-1], unmoved[1:])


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
    clock = _fitted_clock(stamps, np.zeros(len(stamps), dtype=np.int64), 1e-3)
    assert np.max(np.abs(clock - stamps)) < 1e-3 * 1e-3


def test_a_stream_with_a_sample_rate_and_a_missing_sample_takes_the_grid_route():
    stamps = np.delete(np.arange(2000) / 100.0, [500, 900])
    for gap in (1.5, 2.5):
        settings = {'window_size': 0.1, 'sample_rate': 100.0, 'gap_factor': gap}
        assert stream_period(settings, stamps) is None
    assert stream_period({'window_size': 0.1, 'sample_rate': 100.0}, np.arange(2000) / 100.0) == 0.01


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
        assert rows.n_windows_retained == 2997
        assert np.all(labels[:, 0] == samples[:, 0] % 50)

    @pytest.mark.parametrize('share', [0.0, 0.001, 0.01, 0.05])
    def test_a_jitter_of_up_to_five_percent_of_a_period_changes_no_row(self, share):
        t = np.arange(2000) * 0.01
        stamps = t + np.random.default_rng(0).normal(0, share * 0.01, len(t)) if share else t
        rows, samples, labels = self._rows(stamps, stamps, 0.05)
        assert rows.n_windows_retained == 400 and np.all(labels == samples % 50)

    def test_labels_on_a_clock_three_tenths_of_a_period_late_keep_their_samples(self):
        t = np.arange(2000) * 0.01
        jitter = np.random.default_rng(1).normal(0, 0.0005, (2, len(t)))
        rows, samples, labels = self._rows(t + jitter[0], t + 0.003 + jitter[1], 0.05)
        assert np.all(labels == samples % 50)

    def test_a_start_midway_between_two_samples_reads_the_earlier_one_first(self):
        window, slot, sample = slotted_samples(np.array([0.995, 1.005, 1.015]), np.array([1.0]), 2, 0.01)
        assert (window.tolist(), slot.tolist(), sample.tolist()) == ([0, 0], [0, 1], [0, 1])

    def test_neither_rounding_nor_the_jitter_of_a_stamp_moves_a_sample_into_another_slot(self):
        first = np.arange(0, 1990, 5)                              # the first sample of each window of 5 slots
        on_slots = 1.0 + np.arange(2000) * 0.01                    # each stamp a rounding error from a slot start
        # The stamps lie 0.4 periods late with a jitter of 5 % of a period. About one stamp in fifty lies more than half
        # a period after the start of its slot. The clock fitted to the stamps does not.
        late = on_slots + 0.004 + np.random.default_rng(0).normal(0, 0.0005, 2000)
        for stamps in (on_slots, late):
            window, slot, sample = slotted_samples(stamps, 1.0 + first * 0.01, 5, 0.01)
            assert len(sample) == 5 * len(first) and np.all(sample == first[window] + slot)

    def test_on_stamps_that_fit_no_clock_a_window_holds_the_samples_of_a_continuous_window(self):
        # The first two stamps lie 2 ms apart on a clock of 10 ms. The start of the first window reads the first
        # sample. Its second slot holds the sample that follows it.
        stamps = np.array([0.999, 1.001, 1.01, 1.02])
        window, slot, sample = slotted_samples(stamps, np.array([1.0, 1.01]), 2, 0.01)
        assert list(zip(window.tolist(), slot.tolist(), sample.tolist())) == [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)]
        first, found = nearest_samples(stamps, np.array([1.0, 1.01]), 0.01, stretches(stamps, 0.01, 1.5))
        assert found.all() and first.tolist() == [0, 2]

    def test_a_label_after_a_hole_goes_into_the_first_slot_whose_start_reads_it(self):
        # The samples at 3 s and 4 s are missing. The samples after the hole lie 0.47 periods late. The start of the
        # slot at 5 s lies 0.47 periods before the sample at 5.47 s. It reads no sample, because a start reads the
        # first sample of a stretch only from 0.45 periods before it. The start at 6 s lies 0.53 periods after that
        # sample and reads it, as a continuous window that starts at 6 s does.
        stamps = np.array([0.0, 1.0, 2.0, 5.47, 6.47, 7.47])
        window, slot, sample = slotted_samples(stamps, np.array([0.0]), 8, 1.0)
        assert slot.tolist() == [0, 1, 2, 6, 7] and sample.tolist() == [0, 1, 2, 3, 4]
