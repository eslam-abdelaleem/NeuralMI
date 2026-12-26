# tests/test_recorded_rows.py
"""A quantity over time reads recorded samples. A row of the grid holds the sample of each stream that
is nearest to its time. Each sample belongs to one row, and a row without a sample of its own is missing. A row of
the quantity that reads a missing row is dropped."""
import dataclasses
import logging
import warnings
from collections import OrderedDict

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.data.offsets import build_offset_arrays, offset_drops, one_step_series, plan_by_offsets
from neural_mi.data.plan import report_dropped, resolve_stream
from neural_mi.data.streams import missing_after
from neural_mi.transforms import apply_preprocessing


def _continuous(data, time, window, **settings):
    """The record of a continuous signal with every setting resolved, as a call hands it on (data.plan.Stream)."""
    return resolve_stream(data, time, 'continuous', {'window_size': window, **settings})


def _ten_holes(n, share, count=10):
    """Which of ``n`` samples were recorded when ``count`` holes of one width remove ``share`` of them."""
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
        x=resolve_stream(spikes, None, 'spike', {'window_size': 0.01, 'bin_size': 0.01}),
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
    a, b, _ = build_offset_arrays(series, spec, missing=missing)
    n = len(a)
    assert n == len(series['x']) - 3 - 43             # the 40 rows of the hole and the 3 rows after it
    assert np.isfinite(a.numpy()).all() and np.isfinite(b.numpy()).all()
    # Each row of the quantity reads four samples that follow each other.
    values = np.concatenate([a.numpy()[:, 0, :], b.numpy()[:, 0, :]], axis=1)
    assert np.all(np.diff(values, axis=1) == 1.0)


def test_the_storage_of_white_noise_with_ten_holes_is_near_zero():
    """10 % of 20000 samples are missing in ten holes. KSG gives -0.007 bits on the rows that touch no hole (17967
    of 19997). On rows that read a line across each hole it gave 0.65 bits."""
    n, rate = 20000, 100.0
    white = np.random.default_rng(2).standard_normal((n, 1))
    keep = _ten_holes(n, 0.10)
    t = (np.arange(n) / rate)[keep]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.active_information_storage(nmi.Continuous(white[keep], timestamps=t), history_window=3, estimator=nmi.Estimator('ksg'), seed=0, show_progress=False, verbose=False)
    assert abs(float(result.dataframe['estimate_mean'].iloc[0])) < 0.02
    assert int(result.repeats['test_eval_rows'].iloc[0]) == 17967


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
    signals = {'x': nmi.Continuous(rng.standard_normal((3000, 1)), timestamps=t100),
               'y': nmi.Continuous(rng.standard_normal((900, 1)), timestamps=t30)}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match=r"No row of the quantity is left.*The signal `y` has one sample every "
                                             r"0\.0333333.*interpolation_method='linear'"):
            nmi.custom_quantity(signals, {'A': [('y', -1)], 'B': [('y', 0)]}, estimator=nmi.Estimator('ksg'),
                                show_progress=False, verbose=False)


def test_a_source_half_as_fast_keeps_the_rows_whose_history_has_a_sample(caplog):
    """Transfer entropy from X at 50 Hz to Y at 100 Hz with a history of one row reads X one row back. The rows
    whose row of X has a sample are kept, and each reads its own sample of X."""
    rng = np.random.default_rng(5)
    x = np.arange(1000, dtype=float)[:, None]
    series, missing, _ = one_step_series(OrderedDict(x=_continuous(x, np.arange(1000) / 50.0, 0.01),
                                                  y=_continuous(rng.standard_normal((2000, 1)),
                                                                np.arange(2000) / 100.0, 0.01)), 'test')
    spec = {'A': [('x', -1)], 'B': [('y', 0)], 'C': [('y', -1)]}
    a, _, _ = build_offset_arrays(series, spec, missing=missing)
    n = len(a)
    history = a.numpy()[:, 0, 0]
    assert n == int((~missing.rows['x'][:-1]).sum())
    np.testing.assert_array_equal(history, np.arange(len(history), dtype=float))
    retention, drops = offset_drops(spec, len(series['x']), missing)
    assert retention[1] == n and drops[0].between == retention[0] - n and drops[0].hole == 0
    with caplog.at_level(logging.INFO, logger='neural_mi'):
        report_dropped({'retention': retention, 'drop': drops}, unit='rows', over_time=True)
    assert any("The signal `x` has one sample every 0.02, where the grid steps by 0.01" in r.message
               and "x=nmi.Continuous(data, interpolation_method='linear')" in r.message for r in caplog.records)


def test_a_row_that_a_time_filter_computes_from_a_missing_row_is_missing():
    """The AR filter reads the rows before each row. The rows that it computes from a missing row are missing
    as well, and the channel transform is fitted on the other rows."""
    rng = np.random.default_rng(6)
    x = rng.standard_normal((400, 1))
    marks = np.zeros(400, dtype=bool)
    marks[100:110] = True
    x[marks] = np.nan
    out = apply_preprocessing({'x': x}, {'x': 'continuous'}, nmi.Preprocessing(time_transform=nmi.transforms.ARWhitening(2),
                                                                                channel_transform='std'),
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
            x=_continuous(x, np.arange(n) / rate, 0.01, **x_params),
            y=_continuous(y, np.arange(2000) / 100.0, 0.01))
        series, missing, _ = one_step_series(streams, 'test')
        dataset = plan_by_offsets(series, spec, stride=stride, shift=stride > 1, missing=missing).build()
        drops = offset_drops(spec, len(series['x']), missing, stride=1 if stride > 1 else stride,
                             phases=stride if stride > 1 else 1)[1] if missing is not None else []
        return len(dataset), drops

    _, drops = kept()
    promised = next(d for d in drops if d.name == 'x').linear_keeps
    assert promised == kept(interpolation_method='linear')[0]


# ---------------------------------------------------------------------------
# The pairs of the channels of one recording
# ---------------------------------------------------------------------------

def _recording_with_a_pause(n_channels=3, seed=3):
    """The values and the time stamps of a recording of 600 samples with one pause of 401 sample periods after its
    first 300 samples. Channel 1 follows channel 0 by one sample."""
    rng = np.random.default_rng(seed)
    t = np.concatenate([np.arange(0, 300), np.arange(700, 1000)]).astype(float)
    values = rng.normal(size=(len(t), n_channels))
    values[1:, 1] += 0.8 * values[:-1, 0]
    return values, t


def test_a_series_that_is_a_part_of_a_stream_reads_the_marks_of_that_stream():
    """A pair of the channels of one recording reads its second channel as the series `y`, a part of the stream
    `x`. The pair builds the rows of the same two channels as two streams, and the drops count the rows for the
    stream `x`."""
    values, t = _recording_with_a_pause(2)
    spec = {'A': [('x', s) for s in range(-3, 0)], 'B': [('y', 0)], 'C': [('y', s) for s in range(-3, 0)]}
    one, missing, _ = one_step_series(OrderedDict(x=_continuous(values, t, 1.0)), 'test')
    pair = OrderedDict(x=one['x'][:, [0]], y=one['x'][:, [1]])
    as_part = dataclasses.replace(missing, parts={'y': 'x'})
    two, of_two, _ = one_step_series(OrderedDict(x=_continuous(values[:, [0]], t, 1.0),
                                                 y=_continuous(values[:, [1]], t, 1.0)), 'test')
    rows, wanted = build_offset_arrays(pair, spec, missing=as_part), build_offset_arrays(two, spec, missing=of_two)
    for got, want in zip(rows, wanted):
        assert np.isfinite(got.numpy()).all()
        np.testing.assert_array_equal(got.numpy(), want.numpy())
    retention, drops = offset_drops(spec, len(one['x']), as_part)
    assert retention == offset_drops(spec, len(two['x']), of_two)[0]
    assert [d.name for d in drops] == ['x'] and drops[0].hole == retention[0] - retention[1]
    # The remedy fills the pause of the recording, so it keeps the rows of both channels.
    assert drops[0].rescued == retention[0]
    # A series `y` that is no part of a stream has no marks. One row then reads the pause through it.
    kept = build_offset_arrays(pair, spec, missing=missing)
    assert len(kept[0]) == len(rows[0]) + 1 and int(np.isnan(kept[1].numpy()).sum()) == 1


@pytest.mark.parametrize('estimator', ['ksg', 'gaussian'])
def test_the_pairs_of_one_recording_return_what_their_channels_return_as_two_signals(estimator):
    """A pair of the channels of a recording with a pause drops the rows that read the pause through either
    channel. Each pair therefore returns the estimate of its two channels as two signals, in both directions, for
    a listed pair and with a third signal. Channel 1 follows channel 0, so the transfer from channel 0 to
    channel 1 is 0.5 log2(1.64) = 0.357 bits."""
    values, t = _recording_with_a_pause(3)
    given = nmi.Continuous(np.random.default_rng(4).normal(size=(len(t), 1)), timestamps=t)
    settings = dict(history_window=3, estimator=nmi.Estimator(estimator), seed=0, show_progress=False, verbose=False)

    def record(*channels):
        return nmi.Continuous(values[:, list(channels)], timestamps=t)

    def of_pair(frame, i, j, column='estimate_mean'):
        return float(frame[(frame['channel_source'] == i) & (frame['channel_target'] == j)][column].iloc[0])

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        both = nmi.transfer_entropy(record(0, 1, 2), pairwise=True, both_directions=True, **settings).dataframe
        listed = nmi.transfer_entropy(record(0, 1, 2), pairwise=[(1, 0)], **settings).dataframe
        with_given = nmi.conditional_transfer_entropy(record(0, 1, 2), given=given, pairwise=True,
                                                      **settings).dataframe
        for i, j in ((0, 1), (0, 2), (1, 2)):
            forward = nmi.transfer_entropy(source=record(i), target=record(j), **settings).estimate
            backward = nmi.transfer_entropy(source=record(j), target=record(i), **settings).estimate
            conditional = nmi.conditional_transfer_entropy(source=record(i), target=record(j), given=given,
                                                           **settings).estimate
            assert np.isfinite([forward, backward, conditional]).all()
            assert of_pair(both, i, j) == pytest.approx(forward, abs=1e-9)
            assert of_pair(both, i, j, 'estimate_reverse_mean') == pytest.approx(backward, abs=1e-9)
            assert of_pair(with_given, i, j) == pytest.approx(conditional, abs=1e-9)
            if (i, j) == (0, 1):
                assert of_pair(listed, 1, 0) == pytest.approx(backward, abs=1e-9)
    known = 0.5 * np.log2(1.64)
    assert abs(of_pair(both, 0, 1) - known) < (0.05 if estimator == 'gaussian' else 0.15)
    assert of_pair(both, 0, 1, 'estimate_reverse_mean') < 0.05


@pytest.mark.parametrize('extra', [{}, {'both_directions': True}, {'lag': 2}, {'stride': 2},
                                   {'history_window': [2, 4]}, {'given': True}],
                         ids=['no lag', 'both directions', 'a lag', 'a stride', 'two histories', 'a third signal'])
def test_no_row_of_a_pair_of_one_recording_reads_a_missing_row(monkeypatch, extra):
    """Each pair of the channels of one recording builds the rows that the same pair of two signals builds, in
    each direction, and none of these rows has a value that is no number."""
    from neural_mi.analysis import pairwise
    built = []
    original = pairwise._plan_of_a_pair

    def keep(series, pair, *args, **kwargs):
        out = original(series, pair, *args, **kwargs)
        for plan in out[:2]:
            if plan is not None:
                windows = plan.rows()['windows']
                built.append((pair, tuple(np.asarray(rows).tobytes() for rows in windows.values())))
                assert all(np.isfinite(np.asarray(rows)).all() for rows in windows.values())
        return out

    monkeypatch.setattr(pairwise, '_plan_of_a_pair', keep)
    values, t = _recording_with_a_pause(3)
    extra = dict(extra)
    function = nmi.transfer_entropy
    if extra.pop('given', False):
        function = nmi.conditional_transfer_entropy
        extra['given'] = nmi.Continuous(np.random.default_rng(4).normal(size=(len(t), 1)), timestamps=t)
    settings = {**dict(history_window=3, estimator=nmi.Estimator('gaussian'), seed=0, show_progress=False,
                       verbose=False), **extra}

    def record():
        return nmi.Continuous(values, timestamps=t)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        function(record(), pairwise=True, **settings)
        of_one, built[:] = list(built), []
        function(source=record(), target=record(), pairwise=True, **settings)
    assert {pair for pair, _ in of_one} == {(0, 1), (0, 2), (1, 2)}
    assert all(entry in built for entry in of_one)


def test_a_pair_of_one_recording_that_keeps_no_row_stops_with_the_reason():
    """A recording at half the rate of the third signal has a sample in every second row of the grid. With a
    history of one row, every row of a pair reads a row without a sample through one of its two channels. The
    call stops and names the recording, as the call of the same two channels as two signals stops."""
    slow_t, fast_t = np.arange(0, 120, 1.0), np.arange(0, 120, 0.5)
    values = np.random.default_rng(1).normal(size=(len(slow_t), 2))
    fast = nmi.Continuous(np.random.default_rng(2).normal(size=(len(fast_t), 1)), timestamps=fast_t)
    settings = dict(given=fast, history_window=1, estimator=nmi.Estimator('ksg'), show_progress=False, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match=r"No row of the quantity is left.*no sample of its own in the signal "
                                             r"`x`\. The signal `x` has one sample every 1\."):
            nmi.conditional_transfer_entropy(nmi.Continuous(values, timestamps=slow_t), pairwise=True, **settings)
        with pytest.raises(ValueError, match=r"No row of the quantity is left.*`source` and `target`"):
            nmi.conditional_transfer_entropy(source=nmi.Continuous(values[:, [0]], timestamps=slow_t),
                                             target=nmi.Continuous(values[:, [1]], timestamps=slow_t), **settings)
