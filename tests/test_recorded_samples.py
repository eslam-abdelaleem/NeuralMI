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
from neural_mi.data.grid import WindowManager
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
