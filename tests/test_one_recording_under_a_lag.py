# tests/test_one_recording_under_a_lag.py
"""A call describes one recording once. The pairs of the channels of one recording read the recording as X and as Y,
and under a lag the call reads it as Y the lag later. The messages name both streams `x`. Each message describes the
recording once and counts each of its windows once. The same channels as two signals keep a description each."""
import logging
import re
import warnings
from collections import OrderedDict

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.data.plan import _each_window_once
from neural_mi.messages import signal_words, streams_of_each_signal

KSG = nmi.Estimator('ksg', exclusion_window=0)
# 600 samples of two channels. The time stamps have one pause of 401 sample periods after the first 300 samples.
VALUES = np.random.default_rng(3).normal(size=(600, 2))
STAMPS = np.concatenate([np.arange(0.0, 300.0), np.arange(700.0, 1000.0)])
FILLS = dict(interpolation_method='linear', gap_factor=401.5)
REMEDY = "x=nmi.Continuous(data, interpolation_method='linear', gap_factor=401.5)"


def _said(function, **settings):
    """The warnings and the lines of the log of one call, each as one line."""
    logger, lines = logging.getLogger('neural_mi'), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(' '.join(record.getMessage().split()))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            function(**{'estimator': KSG, 'seed': 1, 'show_progress': False, **settings})
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return [' '.join(str(w.message).split()) for w in caught], lines


def _one(texts, part):
    """The one text of ``texts`` that contains ``part`` and is no note about repeats."""
    found = [text for text in texts if part in text and 'was raised' not in text]
    assert len(found) == 1, found
    return found[0]


def _raised(texts, part):
    """How often the call says that it raised the warning that contains ``part``: 1 without a note about repeats. The
    note quotes the first 90 characters of the warning, so ``part`` lies inside them."""
    notes = [re.search(r"was raised (\d+) times", text) for text in texts if part in text and 'was raised' in text]
    return int(notes[0].group(1)) if notes else 1


# ---------------------------------------------------------------------------
# The streams of one signal
# ---------------------------------------------------------------------------

def test_the_streams_of_one_argument_are_one_signal():
    """The pairs of one recording name the streams `x` and `y` with the word of the argument `x`, so the two are one
    signal. A call of two signals gives each stream a word of its own."""
    with signal_words({'x': 'x', 'y': 'x', 'w': 'given'}):
        assert streams_of_each_signal(['x', 'w', 'y']) == OrderedDict(x=['x', 'y'], w=['w'])
    with signal_words({'x': 'source', 'y': 'target', 'w': 'given'}):
        assert streams_of_each_signal(['x', 'y', 'w']) == OrderedDict(x=['x'], y=['y'], w=['w'])


@pytest.mark.parametrize('lag, rows_of_x, counted_of_y', [
    (5.0, [1, 1, 1, 1], [0, 0, 0, 1]),     # the window of Y in a row is the window of X one row later
    (-5.0, [1, 1, 1, 1], [1, 0, 0, 0]),
    (10.0, [1, 1, 1, 1], [0, 0, 1, 1]),
    (2.0, [1, 1, 1, 1], [1, 1, 1, 1]),     # no whole number of steps, so Y reads other windows
    (5.04, [1, 1, 1, 1], [0, 0, 0, 1]),    # the starts differ by less than a hundredth of a step
    (5.1, [1, 1, 1, 1], [1, 1, 1, 1]),
    (5.0, [1, 1, 0, 1], [0, 1, 0, 1]),     # X does not count its window at the time 10, so Y counts it
])
def test_a_window_that_two_streams_read_counts_once(lag, rows_of_x, counted_of_y):
    """Four rows at the times 0, 5, 10 and 15 with a step of 5. The stream `y` reads the signal of `x` the lag later.
    A window of `y` counts when `x` counts no window with the same start."""
    times, rows = np.array([0.0, 5.0, 10.0, 15.0]), {'x': np.array(rows_of_x, dtype=bool), 'y': np.ones(4, dtype=bool)}
    once = _each_window_once(OrderedDict(x=['x', 'y']), times, {'x': 0.0, 'y': lag}, rows, step=5.0)
    assert once['x'].tolist() == [bool(row) for row in rows_of_x]
    assert once['y'].tolist() == [bool(row) for row in counted_of_y]


def test_a_signal_that_one_stream_reads_counts_every_row():
    times, rows = np.array([0.0, 5.0, 10.0]), {'x': np.array([True, False, True]), 'y': np.ones(3, dtype=bool)}
    once = _each_window_once(OrderedDict(x=['x'], y=['y']), times, {'x': 0.0, 'y': 5.0}, rows, step=5.0)
    assert once['x'].tolist() == [True, False, True] and once['y'].tolist() == [True, True, True]


# ---------------------------------------------------------------------------
# The message about the dropped windows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('lag, dropped, built', [(0, 80, 199), (5, 81, 198), (-5, 81, 198), (2, 81, 198)])
def test_the_dropped_windows_describe_the_recording_once(lag, dropped, built):
    """Windows of 5 samples with a step of 5. The 80 windows that start from 300 to 695 lie in the pause. Under a lag
    a row reads two windows of the recording, so 81 rows read a window of the pause. The message describes the
    recording once and counts every row that the pause drops. The setting that it names fills the pause for both
    windows of a row, so the call with the setting keeps the number of windows that the message gives."""
    _, lines = _said(nmi.mi, x=nmi.Continuous(VALUES, timestamps=STAMPS), pairwise=True, window_size=5, lag=lag)
    line = _one(lines, 'windows were dropped (')
    assert line.startswith(f"{dropped} of {built} windows were dropped (")
    assert line.count('The signal `x` has a pause') == 1 and line.count(REMEDY) == 1
    assert f"inside {dropped} of them" in line and f"{REMEDY} keeps {built} of the {built} windows." in line
    _, with_it = _said(nmi.mi, x=nmi.Continuous(VALUES, timestamps=STAMPS, **FILLS), pairwise=True, window_size=5,
                       lag=lag)
    assert _one(with_it, 'The call keeps all').startswith(f"The call keeps all {built} windows.")


def test_a_list_of_lags_describes_the_recording_once_for_each_lag():
    _, lines = _said(nmi.mi, x=nmi.Continuous(VALUES, timestamps=STAMPS), pairwise=True, window_size=5, lag=[0, 5])
    dropped = [line for line in lines if 'windows were dropped (' in line]
    assert [line.split(' windows')[0] for line in dropped] == ['80 of 199', '81 of 198']
    assert all(line.count('The signal `x` has a pause') == 1 for line in dropped)
    assert 'keeps 199 of the 199 windows.' in dropped[0] and 'keeps 198 of the 198 windows.' in dropped[1]


def test_two_signals_keep_a_description_each():
    """The same two channels as the two signals of a call. A setting of one signal fills the pause of that signal
    alone, so each description counts the 80 rows of its own signal and gives the 118 rows that its setting keeps."""
    first, second = (nmi.Continuous(VALUES[:, [channel]], timestamps=STAMPS) for channel in (0, 1))
    _, lines = _said(nmi.mi, x=first, y=second, window_size=5, lag=5)
    line = _one(lines, 'windows were dropped (')
    assert line.startswith('81 of 198 windows were dropped (')
    for name in ('x', 'y'):
        assert line.count(f"The signal `{name}` has a pause longer than 1.5 sample periods (gap_factor) inside 80 "
                          f"of them") == 1
        assert f"{name}={REMEDY[2:]} keeps 118 of the 198 windows." in line
    check = _one(lines, 'Data check for')
    assert check.count('`x`: 1 channel') == 1 and check.count('`y`: 1 channel') == 1


@pytest.mark.parametrize('lag, dropped, built', [(0, 80, 199), (5, 81, 198)])
def test_the_labels_of_a_recording_with_a_pause_are_described_once(lag, dropped, built):
    labels = np.random.default_rng(5).integers(0, 3, size=(600, 2)).astype(float)
    _, lines = _said(nmi.mi, x=nmi.Categorical(labels, timestamps=STAMPS), pairwise=True, window_size=5, lag=lag)
    line = _one(lines, 'windows were dropped (')
    assert line.startswith(f"{dropped} of {built} windows were dropped (")
    assert line.count('The signal `x`') == 1 and f"The signal `x` has no label in {dropped} of them." in line


def test_spike_trains_with_silent_windows_are_described_once():
    """Two trains with a spike in every fourth second. A row is dropped when one of its two windows is silent."""
    trains = [np.arange(0.5, 100.0, 4.0), np.arange(0.5, 100.0, 4.0)]
    warned, _ = _said(nmi.mi, x=nmi.Spikes(trains), pairwise=True, window_size=1.0, lag=4.0)
    line = _one(warned, 'windows were dropped (')
    assert line.count('The signal `x` has no spike') == 1 and line.count('drop_empty_windows=False') == 1
    dropped = int(line.split()[0])
    assert f"The signal `x` has no spike in {dropped} of them." in line


# ---------------------------------------------------------------------------
# The data check and the unread samples
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('lag', [0, 2])
def test_the_data_check_describes_the_recording_once(lag):
    """The line of the data check has one part for the recording: in a function that cuts windows, for rows that are
    built already and in a quantity over time."""
    built = np.stack([VALUES[i:i + 5].T for i in range(0, 595, 5)])
    for function, settings in ((nmi.mi, dict(x=VALUES, window_size=5)), (nmi.mi, dict(x=built)),
                               (nmi.transfer_entropy, dict(x=VALUES, history_window=3))):
        _, lines = _said(function, pairwise=True, lag=lag, **settings)
        check = _one(lines, 'Data check for')
        assert check.count('`x`: ') == 1 and '; `x`' not in check


@pytest.mark.parametrize('lag', [0, 5])
def test_the_warnings_of_the_data_check_are_raised_once_for_the_recording(lag):
    loud = np.column_stack([1000.0 * VALUES[:, 0], np.full(600, 3.0), VALUES[:, 1]])
    warned, _ = _said(nmi.mi, x=loud, pairwise=True, window_size=5, lag=lag, estimator=nmi.Estimator(),
                      model=nmi.Model(use_input_scaling=False, embedding_dim=2, hidden_dim=8, n_layers=1),
                      training=nmi.Training(max_epochs=1))
    for part in ('The signal `x` has constant channel(s) [1]', 'The channels of the signal `x` have a typical scale',
                 'The standard deviations of the channels of the signal `x` span a factor'):
        assert _one(warned, part) and _raised(warned, part) == 1


@pytest.mark.parametrize('function, cut', [(nmi.conditional_mi, dict(window_size=5)),
                                           (nmi.conditional_transfer_entropy, dict(history_window=3))])
@pytest.mark.parametrize('lag', [0, 2])
def test_a_recording_without_a_clock_is_listed_once_among_the_lengths(function, cut, lag):
    """An array of 600 samples beside a third array of 500, for a function that cuts windows and for a quantity over
    time."""
    warned, _ = _said(function, x=VALUES, given=VALUES[:500, :1], pairwise=True, lag=lag,
                      estimator=nmi.Estimator('gaussian'), **cut)
    line = _one(warned, 'have no clock and differ in length')
    assert line.startswith('The signals `x` and `given` have no clock and differ in length. `x` has 600 samples and '
                           '`given` has 500.')
    assert 'so it leaves out the last 100 samples of `x`.' in line


def test_a_setting_of_the_record_that_no_window_reads_is_named_once():
    warned, _ = _said(nmi.mi, x=nmi.Continuous(VALUES, gap_factor=3.0), pairwise=True, window_size=5, lag=2)
    part = 'Settings of nmi.Continuous() of the signal `x` given but not used: gap_factor'
    assert _one(warned, part) and _raised(warned, part) == 1


def test_the_stop_for_a_window_longer_than_the_recording_names_it_once():
    stamps = np.concatenate([np.arange(20.0), np.arange(100.0, 120.0)])
    with pytest.raises(ValueError) as stop:
        nmi.mi(nmi.Continuous(VALUES[:40], timestamps=stamps), pairwise=True, window_size=50, lag=5, estimator=KSG,
               show_progress=False)
    assert str(stop.value).count('A window takes 50 samples of the signal `x`') == 1
    assert str(stop.value).count('The signal holds 40 samples.') == 1


def _rows(values):
    """Rows built already, of the shape (rows, channels, samples): windows of 5 samples one after the other."""
    return np.stack([values[start:start + 5].T for start in range(0, len(values) - 5, 5)])


@pytest.mark.parametrize('lag', [0, 2])
def test_the_stop_for_rows_of_another_number_gives_the_recording_once(lag):
    """119 rows of the recording beside 100 rows of a third signal."""
    with pytest.raises(nmi.DataShapeError) as stop:
        nmi.conditional_mi(_rows(VALUES), given=_rows(VALUES[:, :1])[:100], pairwise=True, lag=lag,
                           estimator=nmi.Estimator('gaussian'), show_progress=False)
    assert 'differ in their number of rows. `x` has 119 and `given` has 100. Rows built' in str(stop.value)


@pytest.mark.parametrize('lag', [0, 2])
def test_the_stop_for_rows_beside_a_signal_that_a_window_cuts_names_the_recording_once(lag):
    with pytest.raises(ValueError) as stop:
        nmi.conditional_mi(_rows(VALUES), given=nmi.Continuous(VALUES[:, :1], sample_rate=1.0), pairwise=True,
                           window_size=5, lag=lag, estimator=nmi.Estimator('gaussian'), show_progress=False)
    assert 'The signal `x` is built already. The signal `given` is cut by a window.' in str(stop.value)


# ---------------------------------------------------------------------------
# The windows of the recording count once
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('lag, windows, filled, unrecorded, values', [
    (0, 199, 80, 80, 400),
    # A lag of one step. The 198 rows read the 199 windows of the recording, as the call without a lag does.
    (5, 199, 80, 80, 400),
    # A lag of two fifths of a step. The second window of a row is no window of the first kind, so the rows read
    # 396 windows. The window from 297 has 2 filled values and the window from 697 has 3. The 79 windows from 302
    # to 692 consist of filled values.
    (2, 396, 161, 159, 800)])
def test_the_filled_values_count_each_window_of_the_recording_once(lag, windows, filled, unrecorded, values):
    """The recording with the setting that fills its pause. The 80 windows that start from 300 to 695 have 5 filled
    values each. The warning and the line of the log describe the recording once. The call raises the warning once."""
    warned, lines = _said(nmi.mi, x=nmi.Continuous(VALUES, timestamps=STAMPS, **FILLS), pairwise=True, window_size=5,
                          lag=lag)
    part = 'kept windows of the signal `x` have more than'
    text = _one(warned, part)
    assert text.startswith(f"{filled} of the {windows} kept windows of the signal `x` have more than")
    assert f"{unrecorded} kept windows hold no recorded value." in text and _raised(warned, part) == 1
    line = _one(lines, 'The call keeps all')
    assert line.count('of the signal `x` are no recorded sample') == 1
    assert f"{values} values of the kept windows of the signal `x` are no recorded sample." in line


@pytest.mark.parametrize('lag, windows', [(0, 44), (5, 44), (2, 89)])
def test_the_windows_across_a_missing_sample_count_once(lag, windows):
    """A gap_factor above the pause keeps the windows that reach across it. The 44 such windows of the recording are
    counted once at a lag of one step. At a lag of two fifths of a step the rows read 45 more."""
    _, lines = _said(nmi.mi, x=nmi.Continuous(VALUES, timestamps=STAMPS, gap_factor=500.0), pairwise=True,
                     window_size=5, lag=lag)
    line = _one(lines, 'The call keeps all')
    assert line.count('reach across a missing sample') == 1
    assert f"{windows} kept windows of the signal `x` reach across a missing sample" in line


@pytest.mark.parametrize('lag', [0, 5])
def test_the_far_labels_count_each_window_of_the_recording_once(lag):
    """Every seventh label is stamped 0.9 periods late. The 119 windows of the recording have 595 labels, 85 of them
    late. A lag of one step reads the same 119 windows. The call raises the warning once."""
    labels = np.random.default_rng(5).integers(0, 3, size=(600, 2)).astype(float)
    stamps = np.arange(600.0) + np.where(np.arange(600) % 7 == 3, 0.9, 0.0)
    warned, _ = _said(nmi.mi, x=nmi.Categorical(labels, timestamps=stamps), pairwise=True, window_size=5, lag=lag)
    part = 'labels of the kept windows of the signal `x` are stamped far'
    assert _one(warned, part).startswith('85 of the 595 labels of the kept windows of the signal `x`')
    assert _raised(warned, part) == 1


def _trains():
    """Two trains with four spikes in each of 100 seconds: at its start and a quarter, a half and three quarters of
    a second later."""
    return [(np.arange(100.0)[:, None] + np.array([0.0, 0.25, 0.5, 0.75])).ravel() for _ in range(2)]


@pytest.mark.parametrize('lag, windows', [(0, 99), (1.0, 99), (2.0, 99), (0.5, 196)])
def test_the_spikes_of_the_recording_count_once_for_each_window(lag, windows):
    """A window of one second has four spikes of each train, one of them at its start. A cap of 2 keeps two of the
    four. The recording lasts 100 seconds. The call without a lag reads 99 windows. A lag of whole steps reads the same
    99 windows through its two streams. A lag of half a step reads 98 windows through each of them. Each warning is
    raised once."""
    warned, _ = _said(nmi.mi, x=nmi.Spikes(_trains(), duration=100.0, max_spikes_per_window=2), pairwise=True,
                      window_size=1.0, lag=lag)
    cap, start = 'The fullest window of the signal `x`', 'are exactly at the start of their window'
    assert f"The cap drops {4 * windows} of the {8 * windows} spikes in the windows of the signal" in _one(warned, cap)
    assert _one(warned, start).startswith(f"{2 * windows} of the {4 * windows} spikes of the signal `x` (50.0%)")
    assert _raised(warned, cap) == 1 and _raised(warned, start) == 1


def test_two_signals_of_spike_times_keep_a_count_each():
    trains = _trains()
    warned, _ = _said(nmi.mi, x=nmi.Spikes([trains[0]], duration=100.0, max_spikes_per_window=2),
                      y=nmi.Spikes([trains[1]], duration=100.0, max_spikes_per_window=2), window_size=1.0, lag=1.0)
    for name in ('x', 'y'):
        assert 'The cap drops 196 of the 392 spikes' in _one(warned, f"The fullest window of the signal `{name}`")
        start = _one(warned, f"spikes of the signal `{name}` (50.0%) are exactly at the start")
        assert start.startswith('98 of the 196')


def test_the_spikes_that_no_window_reads_are_those_that_neither_stream_reaches():
    """The recording ends at 100. Its last spikes come three quarters of a second after 99. Without a lag the last
    window can move up to 100 and reaches them. The first stream of a lag of one second ends one window earlier, but the
    second stream reaches them, so the call names no spike that no window reads."""
    for lag in (0, 1.0):
        _, lines = _said(nmi.mi, x=nmi.Spikes(_trains(), duration=100.0), pairwise=True, window_size=1.0, lag=lag)
        assert not [line for line in lines if 'leave out' in line or 'the end of the signal' in line]


def test_the_spikes_after_the_duration_of_the_recording_are_given_once():
    """Each of the two trains has 40 spikes in its last ten seconds."""
    _, lines = _said(nmi.mi, x=nmi.Spikes(_trains(), duration=90.0), pairwise=True, window_size=1.0, lag=1.0)
    line = _one(lines, 'nmi.Spikes(duration=90) ends the signal `x` at 90.')
    assert 'The windows leave out 80 of its 800 spikes' in line


def test_the_estimator_of_the_covariance_names_the_recording_once():
    warned, _ = _said(nmi.mi, x=nmi.Spikes(_trains()), pairwise=True, window_size=1.0, lag=1.0,
                      estimator=nmi.Estimator('gaussian'))
    assert 'The rows of `x` hold spike times padded to a common length' in _one(warned, 'reads the covariance')


# ---------------------------------------------------------------------------
# A window, a step and a lag in samples
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('lag, text, raised', [
    (0, 'In samples of the signal `x`, window_size=0.55 is 5.5. Each window takes 6 samples.', 2),
    (0.5, 'In samples of the signal `x`, window_size=0.55 is 5.5. Each window takes 6 samples.', 3),
    (0.25, 'In samples of the signal `x`, window_size=0.55 and lag=0.25 are 5.5 and 2.5. Each window takes 6 samples.',
     3)])
def test_a_window_that_is_no_whole_number_of_samples_names_the_recording_once(lag, text, raised):
    """The warning names the recording once. It gives the lag where the lag is no whole number of samples. The plan
    of the call raises it once for each lag and the plan of each pair once. All of them raise one text."""
    warned, _ = _said(nmi.mi, x=nmi.Continuous(VALUES, sample_rate=10.0), pairwise=True, window_size=0.55, lag=lag)
    kinds = [w for w in warned if w.startswith('In samples of') and 'was raised' not in w]
    assert len(kinds) == 1 and kinds[0].startswith(text) and '`x` and `x`' not in ' '.join(warned)
    assert _raised(warned, 'In samples of the signal `x`') == raised
