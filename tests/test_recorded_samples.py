# tests/test_recorded_samples.py
"""A window of a continuous stream contains recorded samples (plan W-13). A window of n values holds n samples of
one stretch that follow each other, from the sample nearest to its start. A window that its stretch cannot fill
is dropped, and so is a window whose start lies in a hole or outside the recording."""
import logging
from collections import OrderedDict

import numpy as np
import pytest
import torch

from neural_mi.data import create_dataset
from neural_mi.data.grid import (WindowManager, _fitted_clock, nearest_samples, samples_in, stream_period,
                                 stretches)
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
    built = create_dataset(np.random.randn(1000, 1), x_time=stamps, processor_type_x='continuous',
                           processor_params_x={'window_size': 10.0})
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
    with pytest.raises(ValueError, match=f"Unknown parameters for the continuous processor.*{setting}"):
        create_dataset(np.random.randn(100, 1), processor_type_x='continuous',
                       processor_params_x={'window_size': 5, setting: 0.5})
    create_dataset(np.random.randint(0, 3, (100, 1)), processor_type_x='categorical',
                   processor_params_x={'window_size': 5, 'min_coverage_fraction': 0.5})


def test_the_grid_of_spikes_and_a_continuous_stream_starts_on_a_sample():
    rng = np.random.default_rng(3)
    spikes = [np.sort(np.r_[0.013, rng.uniform(0.013, 40.0, 400)])]
    stamps = np.arange(1000) / 25.0
    built = create_dataset(OrderedDict((
        ('x', dict(data=spikes, processor_type='spike', processor_params={'window_size': 0.5})),
        ('y', dict(data=np.random.randn(1000, 1), time=stamps, processor_type='continuous',
                   processor_params={'window_size': 0.5})))))
    assert built.window_times[0] == pytest.approx(0.04)


def test_a_step_that_does_not_fit_a_stream_gives_one_line_of_the_log(caplog):
    x, y = np.arange(1000) / 25.0, np.arange(4000) / 100.0
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        create_dataset(OrderedDict((
            ('x', dict(data=np.random.randn(1000, 1), time=x, processor_type='continuous',
                       processor_params={'window_size': 0.5, 'step_size': 0.25})),
            ('y', dict(data=np.random.randn(4000, 1), time=y, processor_type='continuous',
                       processor_params={'window_size': 0.5, 'step_size': 0.25})))))
    lines = [r.message for r in caplog.records if "samples of stream 'x'" in r.message]
    assert len(lines) == 1
    assert 'A window starts up to' in lines[0] and 'a multiple of 0.04' in lines[0]


def test_a_larger_gap_multiple_keeps_a_window_across_one_missing_sample(caplog):
    stamps = np.delete(np.arange(200.0), 100) + np.random.default_rng(4).uniform(0, 0.01, 199)
    windows = {}
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        for gap in (1.5, 2.5):
            built = create_dataset(np.arange(199.0)[:, None], x_time=stamps, processor_type_x='continuous',
                                   processor_params_x={'window_size': 10.0, 'step_size': 1.0, 'gap_multiple': gap})
            windows[gap] = built.x_data[:, 0, :].numpy()
    crossing = [int(np.sum((w[:, 0] < 100) & (w[:, -1] >= 100))) for w in (windows[1.5], windows[2.5])]
    assert crossing[0] == 0 and crossing[1] > 0
    lines = [r.message for r in caplog.records if 'reach across a missing sample' in r.message]
    assert len(lines) == 1 and f"{crossing[1]} kept windows of stream 'x' reach across a missing sample" in lines[0]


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


# The review of phase W (W-13 h2) --------------------------------------------------------------------------------

def test_a_start_on_a_sample_reads_it_when_samples_are_missing_inside_a_stretch():
    """gap_multiple=2.5 keeps single missing samples inside a stretch. The clock of the stretch counts them, so a
    window that starts on a recorded sample still reads that sample."""
    rng = np.random.default_rng(5)
    n = 6000
    keep = np.ones(n, dtype=bool)
    keep[rng.choice(np.arange(5, n - 5), 150, replace=False)] = False
    stamps = (np.arange(n) / 100.0)[keep]
    built = create_dataset(np.arange(n, dtype=float)[keep][:, None], x_time=stamps, processor_type_x='continuous',
                           processor_params_x={'window_size': 0.1, 'step_size': 0.1, 'gap_multiple': 2.5})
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
        settings = {'window_size': 0.1, 'sample_rate': 100.0, 'gap_multiple': gap}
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
                  gap_multiple=2.5)))
    whole = plan.rows()['windows']['y'].numpy()
    for lo in range(0, len(whole) - 30, 10):
        np.testing.assert_array_equal(plan.cut(np.arange(lo, lo + 30)).rows()['windows']['y'].numpy(),
                                      whole[lo:lo + 30])
