# tests/test_recorded_rows.py
"""A quantity over time reads recorded samples (plan W-14). A row of the grid holds the sample of each stream that
is nearest to its time. Each sample belongs to one row, and a row without a sample of its own is missing. A row of
the quantity that reads a missing row is dropped."""
import logging
import warnings
from collections import OrderedDict

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.data.offsets import build_offset_arrays, offset_drops, one_step_series, plan_by_offsets
from neural_mi.data.plan import report_dropped
from neural_mi.data.streams import missing_after
from neural_mi.preprocessing import apply_preprocessing


def _continuous(data, time, window):
    return dict(data=data, time=time, processor_type='continuous', processor_params={'window_size': window})


def _ten_holes(n, share, count=10):
    """Which of ``n`` samples were recorded when ``count`` holes of one width remove ``share`` of them
    (established/reading_rules_library.py)."""
    keep = np.ones(n, dtype=bool)
    width = int(round(share * n / count))
    for i in range(count):
        keep[int((i + 0.5) * n / count):int((i + 0.5) * n / count) + width] = False
    return keep


def test_a_recording_on_one_clock_gives_its_samples_up_to_the_last_one():
    """Spike times put the plan on the grid in time. The grid sits on the samples of the continuous stream, so
    its rows are the samples that follow each other, and the last row is the last sample."""
    rng = np.random.default_rng(0)
    t = np.arange(2000) / 100.0
    y = rng.standard_normal((2000, 1))
    spikes = [np.sort(rng.uniform(0.0, 25.0, 400)) for _ in range(3)]
    series, missing, _ = one_step_series(OrderedDict(
        x=dict(data=spikes, processor_type='spike', processor_params={'window_size': 0.01, 'bin_size': 0.01}),
        y=_continuous(y, t, 0.01)), 'test')
    rows = series['y'].numpy().ravel()
    first = int(np.flatnonzero(np.isclose(y[:, 0].astype(np.float32), rows[0]))[0])
    assert missing is None
    np.testing.assert_array_equal(rows, y[first:first + len(rows), 0].astype(np.float32))
    assert rows[-1] == np.float32(y[-1, 0])


def test_the_rows_of_a_hole_are_missing_and_no_row_of_the_quantity_reads_them():
    x = np.arange(2000, dtype=float)[:, None]
    t = np.arange(2000) / 100.0
    t[800:] += 0.4                                    # 40 samples are missing after sample 800
    series, missing, _ = one_step_series(OrderedDict(x=_continuous(x, t, 0.01)), 'test')
    hole = np.flatnonzero(missing.rows['x'])
    np.testing.assert_array_equal(hole, np.arange(800, 840))
    assert np.isnan(series['x'][hole].numpy()).all()
    spec = {'A': [('x', s) for s in range(-3, 0)], 'B': [('x', 0)]}
    a, b, _, n = build_offset_arrays(series, spec, missing=missing)
    assert n == len(series['x']) - 3 - 43             # the 40 rows of the hole and the 3 rows after it
    assert np.isfinite(a.numpy()).all() and np.isfinite(b.numpy()).all()
    # Each row of the quantity reads four samples that follow each other.
    values = np.concatenate([a.numpy()[:, 0, :], b.numpy()[:, 0, :]], axis=1)
    assert np.all(np.diff(values, axis=1) == 1.0)


def test_the_storage_of_white_noise_with_ten_holes_is_near_zero():
    """10 % of 20000 samples are missing in ten holes. The plan of W-14 gives -0.007 bits with KSG on the rows
    that touch no hole (17967 of 19997), where the line across a hole gave 0.65."""
    n, rate = 20000, 100.0
    white = np.random.default_rng(2).standard_normal((n, 1))
    keep = _ten_holes(n, 0.10)
    t = (np.arange(n) / rate)[keep]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.active_information_storage(
            white[keep], k=3,
            processing=nmi.Processing(x='continuous', x_time=t, x_params={'window_size': 1 / rate}),
            estimator=nmi.Estimator(name='ksg'), seed=0, show_progress=False, verbose=False)
    assert abs(float(result.dataframe['mi_mean'].iloc[0])) < 0.02
    assert int(result.runs['eval_size'].iloc[0]) == 17967


def test_a_stream_half_a_period_late_gives_one_sample_to_each_row():
    """The grid sits on the samples of X. The clock of Y starts half a period later and jitters. Every row
    after the first one gets a sample of Y, and the samples follow each other."""
    rng = np.random.default_rng(3)
    t = np.arange(3000) / 100.0
    late = t + 0.005 + rng.uniform(-0.0005, 0.0005, 3000)
    y = np.arange(3000, dtype=float)[:, None]
    series, missing, _ = one_step_series(OrderedDict(x=_continuous(rng.standard_normal((3000, 1)), t, 0.01),
                                                  y=_continuous(y, late, 0.01)), 'test')
    rows = series['y'].numpy().ravel()
    marks = np.zeros(len(rows), dtype=bool) if missing is None else missing.rows.get('y', np.zeros(len(rows), bool))
    assert marks[1:].sum() == 0
    assert np.all(np.diff(rows[~marks]) == 1.0)


def test_the_storage_of_a_30_hz_stream_on_a_100_hz_grid_stops_the_call():
    rng = np.random.default_rng(4)
    t100, t30 = np.arange(3000) / 100.0, np.arange(900) / 30.0
    processing = nmi.Processing(x='continuous', x_time=t100, x_params={'window_size': 0.01},
                                y='continuous', y_time=t30, y_params={'window_size': 0.01})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match=r"No row of the quantity is left.*Stream 'y' has one sample every "
                                             r"0\.0333333.*A step of 0\.0333333 gives every row"):
            nmi.offset_quantity({'x': rng.standard_normal((3000, 1)), 'y': rng.standard_normal((900, 1))},
                                {'A': [('y', -1)], 'B': [('y', 0)]}, processing=processing,
                                estimator=nmi.Estimator(name='ksg'), show_progress=False, verbose=False)


def test_a_source_half_as_fast_keeps_the_rows_whose_history_has_a_sample(caplog):
    """Transfer entropy from X at 50 Hz to Y at 100 Hz with a history of one row reads X one row back. The rows
    whose row of X has a sample are kept, and each reads its own sample of X."""
    rng = np.random.default_rng(5)
    x = np.arange(1000, dtype=float)[:, None]
    series, missing, _ = one_step_series(OrderedDict(x=_continuous(x, np.arange(1000) / 50.0, 0.01),
                                                  y=_continuous(rng.standard_normal((2000, 1)),
                                                                np.arange(2000) / 100.0, 0.01)), 'test')
    spec = {'A': [('x', -1)], 'B': [('y', 0)], 'C': [('y', -1)]}
    a, _, _, n = build_offset_arrays(series, spec, missing=missing)
    history = a.numpy()[:, 0, 0]
    assert n == int((~missing.rows['x'][:-1]).sum())
    np.testing.assert_array_equal(history, np.arange(len(history), dtype=float))
    retention, drops = offset_drops(spec, len(series['x']), missing)
    assert retention[1] == n and drops[0].between == retention[0] - n and drops[0].hole == 0
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        report_dropped({'retention': retention, 'drop': drops}, unit='rows', over_time=True)
    assert any("Stream 'x' has one sample every 0.02, where the grid steps by 0.01" in r.message
               and "nmi.Continuous(x, interpolation_method='linear')" in r.message for r in caplog.records)


def test_a_row_that_a_time_filter_computes_from_a_missing_row_is_missing():
    """The AR filter reads the rows before each row. The rows that it computes from a missing row are missing
    as well, and the channel transform is fitted on the other rows."""
    rng = np.random.default_rng(6)
    x = rng.standard_normal((400, 1))
    marks = np.zeros(400, dtype=bool)
    marks[100:110] = True
    x[marks] = np.nan
    out = apply_preprocessing({'x': x}, {'x': 'continuous'}, nmi.Preprocessing(time=nmi.preprocessing.ARWhitening(2),
                                                                                channel='zscore'),
                              quantity='q', rate=True, missing={'x': marks})
    after = missing_after({'x': x}, out, {'x': marks})['x']
    np.testing.assert_array_equal(np.flatnonzero(after), np.arange(100, 112))
    kept = np.asarray(out['x'])[~after]
    assert np.isfinite(kept).all() and abs(kept.mean()) < 1e-9 and abs(kept.std() - 1.0) < 1e-6


def test_a_strided_row_whose_moved_row_is_missing_stays_unmoved():
    """Rows that a stride thins and that shift are built at every step, in groups of ``stride`` rows, one for
    each phase. A group is kept when its unmoved row reads no missing row. At a phase whose moved row reads a
    missing row, the row stays unmoved for that epoch, as a moved window on a grid in time does."""
    t = np.arange(600) / 100.0
    t[300:] += 0.05                                   # 5 samples are missing after sample 300
    x = np.round(t * 100)[:, None]                    # each sample holds the number of its row of the grid
    series, missing, _ = one_step_series(OrderedDict(x=_continuous(x, t, 0.01)), 'test')
    spec = {'A': [('x', -1)], 'B': [('x', 0)]}
    dataset = plan_by_offsets(series, spec, stride=3, shift=True, missing=missing).build()
    marks = np.asarray(missing.rows['x'], dtype=bool)
    # The row of the quantity at position p reads the rows p and p + 1 of the grid (offsets -1 and 0).
    complete = [p for p in range(0, (len(marks) - 1) // 3 * 3, 3) if not marks[p] and not marks[p + 1]]
    assert len(dataset) == len(complete)
    unmoved, _ = dataset.shifter.windows_at(0)
    stayed = 0
    for phase in range(3):
        a, b = dataset.shifter.windows_at(phase)
        assert np.isfinite(a.numpy()).all() and np.isfinite(b.numpy()).all()
        assert np.all(b.numpy()[:, 0, 0] - a.numpy()[:, 0, 0] == 1.0)
        moved = a.numpy()[:, 0, 0] - unmoved.numpy()[:, 0, 0]
        assert set(np.unique(moved)) <= {0.0, float(phase)}
        stayed += int(np.sum(moved == 0)) if phase else 0
    assert stayed == 1


@pytest.mark.parametrize('stride', [1, 3])
@pytest.mark.parametrize('rate', [50.0, 33.0, 25.0])
def test_the_rows_that_linear_keeps_for_a_slower_stream_are_those_of_a_call_with_linear(rate, stride):
    """The message about the dropped rows counts the rows that interpolation_method='linear' keeps for a stream
    that is slower than the grid. A row after the last sample of that stream has no sample after it, so 'linear'
    leaves it missing, also when the default reading gives it the last sample. The count is the count of a call
    with 'linear'."""
    rng = np.random.default_rng(5)
    n = int(2000 * rate / 100)
    x, y = rng.standard_normal((n, 1)), rng.standard_normal((2000, 1))
    spec = {'A': [('x', -1)], 'B': [('y', 0)], 'C': [('y', -1)]}

    def kept(**x_params):
        streams = OrderedDict(
            x=dict(data=x, time=np.arange(n) / rate, processor_type='continuous',
                   processor_params=dict(window_size=0.01, **x_params)),
            y=_continuous(y, np.arange(2000) / 100.0, 0.01))
        series, missing, _ = one_step_series(streams, 'test')
        dataset = plan_by_offsets(series, spec, stride=stride, shift=stride > 1, missing=missing).build()
        drops = offset_drops(spec, len(series['x']), missing, stride=1 if stride > 1 else stride,
                             phases=stride if stride > 1 else 1)[1] if missing is not None else []
        return len(dataset), drops

    _, drops = kept()
    promised = next(d for d in drops if d.name == 'x').linear_keeps
    assert promised == kept(interpolation_method='linear')[0]
