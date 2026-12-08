# tests/test_interpolation.py
"""A user can ask for an interpolation (plan W-15). ``interpolation_method`` of a continuous stream reads each value
of a window at the time of its slot, between two samples of one stretch: on the line (``'linear'``), the last
sample before it (``'previous'``), a sinc kernel (``'sinc'``) or a function of the user's own."""
import logging
import warnings
from collections import OrderedDict

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.data.grid import WindowManager
from neural_mi.data.offsets import one_step_series
from neural_mi.data import create_dataset
from neural_mi.data.plan import RowPlan, resolve_stream
from neural_mi.data.processors import ContinuousWindowDataset


def _read(stamps, values, starts, window, **settings):
    """The windows of a continuous stream at ``starts`` and which of them are valid."""
    stream = resolve_stream(np.asarray(values, dtype=float).reshape(len(stamps), -1), np.asarray(stamps, dtype=float),
                            'continuous', dict(window_size=window, **settings))
    dataset = ContinuousWindowDataset(stream)
    manager = WindowManager(window, step_size=window)
    manager.window_times, manager.n_windows = np.asarray(starts, dtype=float), len(starts)
    manager.t_start, manager.t_end = float(starts[0]), float(starts[-1]) + window
    dataset.set_window_manager(manager)
    dataset.move_data_to_windows()
    return dataset.data[:, 0, :].numpy(), dataset.validate_window_coverage(), dataset


def _reference_sinc(timestamps, values, target_times, half_width=16):
    """The sinc kind of established/interpolation_kinds_exact.py."""
    period = np.median(np.diff(timestamps))
    first = np.searchsorted(timestamps, target_times, side='right') - half_width
    total, weight_sum = 0.0, 0.0
    for step in range(2 * half_width):
        d = (target_times - timestamps[first + step]) / period
        w = np.where(np.abs(d) < half_width, np.sinc(d) * np.sinc(d / half_width), 0.0)[:, None]
        total, weight_sum = total + w * values[first + step], weight_sum + w
    return total / weight_sum


def test_linear_reads_between_two_samples_and_drops_a_window_with_a_missing_sample():
    stamps = np.delete(np.arange(40.0), 20)
    windows, valid, _ = _read(stamps, 2.0 * stamps, [3.25, 17.5], 4.0, interpolation_method='linear')
    np.testing.assert_allclose(windows[0], 2.0 * (3.25 + np.arange(4)), atol=1e-5)
    assert valid[0] and not valid[1]


def test_linear_with_a_larger_gap_multiple_fills_one_missing_sample_and_not_two():
    stamps = np.delete(np.arange(60.0), [20, 40, 41])
    values = np.random.default_rng(0).standard_normal(len(stamps))
    windows, valid, _ = _read(stamps, values, [18.0, 38.0], 4.0, interpolation_method='linear', gap_multiple=2.5)
    at = {t: v for t, v in zip(stamps, values)}
    assert valid[0] and not valid[1]
    assert windows[0][2] == pytest.approx((at[19.0] + at[21.0]) / 2, abs=1e-6)


def test_previous_gives_each_value_the_last_sample_before_its_time():
    stamps = np.arange(30.0)
    windows, valid, _ = _read(stamps, 10.0 * stamps, [4.6, 10.2], 3.0, interpolation_method='previous')
    assert valid.all()
    np.testing.assert_array_equal(windows, [[40.0, 50.0, 60.0], [100.0, 110.0, 120.0]])


def test_sinc_gives_the_values_of_the_reference_and_drops_windows_near_an_end_or_a_hole():
    rng = np.random.default_rng(1)
    stamps = np.delete(np.arange(200.0), np.arange(100, 104))     # a hole of four samples
    values = rng.standard_normal(len(stamps))
    starts = np.array([10.5, 40.5, 80.4, 92.0, 120.5])
    windows, valid, _ = _read(stamps, values, starts, 3.0, interpolation_method='sinc')
    np.testing.assert_array_equal(valid, [False, True, True, False, True])
    first = stamps < 100
    for i in (1, 2):
        targets = starts[i] + np.arange(3)
        np.testing.assert_allclose(windows[i], _reference_sinc(stamps[first], values[first, None], targets)[:, 0],
                                   atol=1e-5)


def test_sinc_with_a_missing_sample_allowed_stops_and_names_linear():
    with pytest.raises(ValueError, match=r"interpolation_method='sinc' cannot read around a missing sample.*"
                                         r"interpolation_method='linear'"):
        _read(np.arange(50.0), np.zeros(50), [5.5], 3.0, interpolation_method='sinc', gap_multiple=2)


def test_sinc_on_stamps_off_a_regular_clock_warns():
    stamps = np.arange(100.0) + np.random.default_rng(2).uniform(-0.2, 0.2, 100)
    with pytest.warns(UserWarning, match=r"interpolation_method='sinc' reads a stream whose time stamps lie up to"):
        _read(stamps, np.zeros(100), [40.5], 3.0, interpolation_method='sinc')


def test_a_function_of_the_user_is_called_once_for_each_stretch():
    calls = []

    def kind(timestamps, values, target_times):
        calls.append((timestamps.copy(), target_times.copy()))
        return np.interp(target_times, timestamps, values[:, 0])[:, None]

    stamps = np.delete(np.arange(60.0), np.arange(30, 35))
    windows, valid, _ = _read(stamps, stamps, [2.5, 10.5, 40.5, 50.5], 3.0, interpolation_method=kind)
    assert valid.all() and len(calls) == 2
    for timestamps, targets in calls:
        assert timestamps.min() <= targets.min() and targets.max() <= timestamps.max()
        assert np.all(np.diff(timestamps) <= 1.0)
    np.testing.assert_allclose(windows[0], [2.5, 3.5, 4.5])


def test_bridged_share_warns_about_windows_inside_a_pause_and_counts_the_windows_without_a_recorded_value():
    """Samples 20 to 29 are missing. gap_multiple=12 lets the line cross the pause, so windows of 5 values fit
    inside it."""
    stamps = np.delete(np.arange(80.0), np.arange(20, 30))
    other = np.arange(80.0)
    plan = RowPlan(OrderedDict(x=resolve_stream(other[:, None], other, 'continuous', {'window_size': 5.0}),
                               y=resolve_stream(stamps[:, None], stamps + 0.0, 'continuous',
                                                {'window_size': 5.0, 'interpolation_method': 'linear',
                                                 'gap_multiple': 12.0})))
    with pytest.warns(UserWarning, match=r"of the \d+ kept windows of stream 'y' have more than bridged_share=0.3 "
                                         r"of their values filled across a pause longer than 1.5 periods\. 2 kept "
                                         r"windows hold no recorded value"):
        plan.rows()


def test_the_span_of_a_row_counts_the_reach_of_the_kind():
    """The clock of Y starts 0.6 periods late, so the plan reads Y on the grid in time."""
    x, y = np.arange(400.0), np.arange(400.0) + 0.6
    spans = {}
    for kind in (None, 'linear', 'sinc'):
        plan = RowPlan(OrderedDict(x=resolve_stream(x[:, None], x, 'continuous', {'window_size': 4.0}),
                                   y=resolve_stream(y[:, None], y, 'continuous',
                                                    {'window_size': 4.0, 'interpolation_method': kind})))
        spans[kind] = plan.geometry().span
    assert spans == {None: 4.0, 'linear': 5.0, 'sinc': 36.0}


def _logged(caplog, x, x_time, y, y_time, **y_settings):
    """The kept windows of a call of create_dataset and the line of the log about its windows."""
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        built = create_dataset(OrderedDict(
            x=dict(data=x, time=x_time, processor_type='continuous', processor_params={'window_size': 4.0}),
            y=dict(data=y, time=y_time, processor_type='continuous',
                   processor_params=dict(window_size=4.0, **y_settings))))
    return built, [r.message for r in caplog.records if 'are no recorded sample' in r.message]


def test_the_log_counts_the_values_that_are_no_recorded_sample(caplog):
    """On a grid between the samples of Y no value of Y is a recorded sample. On a grid on its samples the
    values that 'linear' fills are the values of the three missing samples."""
    x = np.arange(400.0)[:, None]
    built, lines = _logged(caplog, x, x[:, 0], x, x[:, 0] + 0.6, interpolation_method='linear')
    assert len(lines) == 1 and f"{4 * len(built)} values of the kept windows of stream 'y'" in lines[0]
    stamps = np.delete(np.arange(400.0), [100, 200, 300])
    built, lines = _logged(caplog, x, x[:, 0], stamps[:, None], stamps, interpolation_method='linear',
                           gap_multiple=2.5)
    assert len(lines) == 1 and "3 values of the kept windows of stream 'y'" in lines[0]


def test_a_slower_stream_with_linear_gives_a_quantity_over_time_its_rows(caplog):
    t100, t30 = np.arange(3000) / 100.0, np.arange(900) / 30.0
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        series, missing, reach = one_step_series(OrderedDict(
            x=dict(data=np.zeros((3000, 1)), time=t100, processor_type='continuous',
                   processor_params={'window_size': 0.01}),
            y=dict(data=t30[:, None], time=t30, processor_type='continuous',
                   processor_params={'window_size': 0.01, 'interpolation_method': 'linear'})), 'test')
    y = series['y'].numpy().ravel()
    after = np.arange(len(y)) / 100.0 > t30[-1] + 1e-9       # the rows after the last sample of Y
    assert reach == 6 and after.sum() <= 2
    np.testing.assert_array_equal(missing.rows['y'], after)
    np.testing.assert_allclose(y[~after], np.arange(len(y))[~after] / 100.0, atol=1e-6)
    assert missing.created['y'] == int((~after).sum()) - 300     # every row but one in ten is between samples


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match=r"interpolation_method must be None, one of 'linear', 'previous', 'sinc'"):
        _read(np.arange(20.0), np.zeros(20), [2.5], 3.0, interpolation_method='cubic')


def test_a_call_with_linear_runs():
    rng = np.random.default_rng(3)
    t = np.arange(2000) / 100.0
    x = rng.standard_normal((2000, 1))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.run(x, x,
                         processing=nmi.Processing(
            x='continuous', x_time=t, x_params={'window_size': 0.05},
            y='continuous', y_time=t + 0.004, y_params={'window_size': 0.05, 'interpolation_method': 'linear'}),
                         estimator=nmi.Estimator(name='ksg'), seed=0, show_progress=False, verbose=False)
    assert np.isfinite(result.dataframe['mi_mean'].iloc[0])


# The review of phase W (W-15 h2) --------------------------------------------------------------------------------

@pytest.mark.parametrize('offset', [0.0, 0.3])
def test_a_stream_with_a_kind_takes_the_grid_route_also_when_the_clocks_start_together(offset):
    x = np.arange(200.0)
    plan = RowPlan(OrderedDict(x=resolve_stream(x[:, None], x, 'continuous', {'window_size': 5.0, 'step_size': 5.0}),
                               y=resolve_stream((x + offset)[:, None], x + offset, 'continuous',
                                                {'window_size': 5.0, 'step_size': 5.0,
                                                 'interpolation_method': 'linear'})))
    rows = plan.rows()
    assert plan.route == 'grid'
    expected = rows['times'][:, None] + np.arange(5)[None, :]
    np.testing.assert_allclose(rows['windows']['y'][:, 0, :].numpy(), expected, atol=1e-5)


@pytest.mark.parametrize('settings', [{'interpolation_method': 'cubic'},
                                      {'interpolation_method': 'sinc', 'gap_multiple': 2.5}])
def test_a_kind_that_the_windower_cannot_read_stops_where_the_settings_are_resolved(settings):
    with pytest.raises(ValueError, match='interpolation_method'):
        resolve_stream(np.zeros((100, 1)), np.arange(100.0), 'continuous', dict(window_size=5.0, **settings))


def test_the_reach_of_linear_covers_the_rows_that_share_a_sample_of_a_slower_stream():
    """A row of a 100 Hz grid reads the two samples of a 30 Hz stream around it, so one sample changes the rows
    within one period of it on each side. The span of a row of one offset covers all of them."""
    t100, t30 = np.arange(3000) / 100.0, np.arange(900) / 30.0
    values = np.random.default_rng(7).standard_normal((900, 1))

    def series(y):
        rows, _, reach = one_step_series(OrderedDict(
            x=dict(data=np.zeros((3000, 1)), time=t100, processor_type='continuous',
                   processor_params={'window_size': 0.01}),
            y=dict(data=y, time=t30, processor_type='continuous',
                   processor_params={'window_size': 0.01, 'interpolation_method': 'linear'})), 'test')
        return rows['y'].numpy().ravel(), reach

    before, reach = series(values)
    moved = values.copy()
    moved[300] += 1.0
    after, _ = series(moved)
    changed = np.flatnonzero(~np.isclose(before, after, equal_nan=True))
    assert changed.max() - changed.min() + 1 <= 1 + reach
