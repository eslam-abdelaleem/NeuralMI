# tests/test_dropped_windows.py
"""One message about the windows that a call dropped. The call counts the dropped windows once, where it
plans its rows, with the cause for each stream. It says so in one line of the log, and in a warning when the share
of the kept windows is below ``warn_retained_window_fraction_below``. The warning names the setting that brings the
windows back."""
import logging
import re
import warnings
from collections import OrderedDict
from functools import partial

import numpy as np
import pytest

import neural_mi as nmi
from neural_mi.data import create_dataset
from neural_mi.data.grid import WindowManager
from neural_mi.data.plan import _drops, drop_message, resolve_stream
from neural_mi.data.processors import ContinuousWindowDataset

RATE = 100.0


def _pair(n_windows=500, broken_every=5, broken=(0,), window=10, seed=0, intact_at_end=2):
    """X and Y at 100 Hz. Y lacks one sample in the middle of the windows ``broken`` of every ``broken_every``
    windows of ``window`` samples, so those windows are dropped. The last ``intact_at_end`` windows keep every
    sample. The grid of a call leaves one step at its end for the shift of the rows."""
    rng = np.random.default_rng(seed)
    n = n_windows * window
    t = np.arange(n) / RATE
    missing = [w * window + window // 2 for w in range(n_windows - intact_at_end) if w % broken_every in broken]
    keep = np.ones(n, dtype=bool)
    keep[missing] = False
    x = rng.standard_normal((n, 1))
    return x, t, x[keep], t[keep]


def _signals(x, t_x, y, t_y, **y_settings):
    return nmi.Continuous(x, timestamps=t_x), nmi.Continuous(y, timestamps=t_y, **y_settings)


def _run(x, t_x, y, t_y, n_workers=1, evaluation=None, **y_settings):
    """A KSG estimate of the pair, with the warnings and the lines of the log about dropped windows."""
    logger = logging.getLogger('neural_mi')
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = nmi.mi(*_signals(x, t_x, y, t_y, **y_settings), window_size=0.1,
                            estimator=nmi.Estimator('ksg'), evaluation=evaluation, n_workers=n_workers, seed=0,
                            show_progress=False)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    dropped = [str(w.message) for w in caught if 'windows were dropped (' in str(w.message)]
    lines = [r.getMessage() for r in records if 'windows were dropped (' in r.getMessage()]
    return result, dropped, lines


def test_a_call_that_drops_a_fifth_of_its_windows_writes_one_line_and_no_warning():
    x, t_x, y, t_y = _pair(broken=(0,))
    result, dropped, lines = _run(x, t_x, y, t_y)
    assert not dropped and len(lines) == 1
    assert re.search(r"The signal `y` has a pause longer than 1.5 sample periods \(gap_factor\) inside \d+ of them",
                     lines[0])
    assert result.repeats['retained_window_fraction'].iloc[0] == pytest.approx(0.8, abs=0.01)


@pytest.mark.parametrize('n_workers', [1, 2])
def test_a_call_that_keeps_fewer_than_half_warns_once_with_the_remedy(n_workers):
    x, t_x, y, t_y = _pair(broken=(0, 1, 2))
    _, dropped, _ = _run(x, t_x, y, t_y, n_workers=n_workers)
    assert len(dropped) == 1
    assert "y=nmi.Continuous(data, interpolation_method='linear', gap_factor=2.5) keeps" in dropped[0]
    assert dropped[0].endswith("Change the threshold of this warning with "
                               "Evaluation(warn_retained_window_fraction_below=...).")


def test_a_lower_threshold_keeps_a_drop_of_sixty_percent_in_the_log():
    x, t_x, y, t_y = _pair(broken=(0, 1, 2))
    _, dropped, lines = _run(x, t_x, y, t_y, evaluation=nmi.Evaluation(warn_retained_window_fraction_below=0.3))
    assert not dropped and len(lines) == 1


def test_the_call_that_the_warning_writes_keeps_the_windows_that_it_gives():
    x, t_x, y, t_y = _pair(broken=(0, 1, 2))
    _, dropped, _ = _run(x, t_x, y, t_y)
    promised = int(re.search(r"gap_factor=2.5\) keeps (\d+) of the (\d+) windows", dropped[0]).group(1))
    result, _, _ = _run(x, t_x, y, t_y, interpolation_method='linear', gap_factor=2.5)
    assert int(result.repeats['n_windows_retained'].iloc[0]) == promised


def test_a_spike_stream_with_empty_windows_gets_the_remedy_drop_empty_windows():
    rng = np.random.default_rng(3)
    spikes = [np.sort(rng.uniform(0, 60.0, 12))]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        create_dataset(nmi.Spikes(spikes), window_size=0.2)
    message = next(str(w.message) for w in caught if 'were dropped' in str(w.message))
    assert "The signal `x` has no spike in" in message and "x=nmi.Spikes(data, drop_empty_windows=False)" in message


def test_a_window_that_reaches_outside_the_recording_is_counted_apart():
    stamps = np.arange(100.0)
    stream = resolve_stream(np.zeros((100, 1)), stamps, 'continuous', {'window_size': 5.0})
    dataset = ContinuousWindowDataset(stream)
    manager = WindowManager(5.0)
    starts = np.array([-10.0, 10.0, 50.0, 98.0])
    manager.window_times, manager.n_windows = starts, len(starts)
    dataset.set_window_manager(manager)
    dataset.move_data_to_windows()
    valid = OrderedDict(x=dataset.validate_window_coverage())
    drops = _drops(OrderedDict(x=dataset), valid, valid['x'])
    assert drops[0].outside == 2 and drops[0].hole == 0
    message = drop_message((4, 2, 0.5), drops)
    assert "2 of them reach outside the recording of the signal `x`." in message and 'interpolation' not in message


def test_a_recording_that_keeps_180_of_300_windows_hears_about_the_120_dropped_windows():
    x, t_x, y, t_y = _pair(n_windows=301, broken_every=5, broken=(0, 1), intact_at_end=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.mi(*_signals(x, t_x, y, t_y), window_size=0.1, estimator=nmi.Estimator('ksg'), seed=0,
                        show_progress=False)
    small = [str(w.message) for w in caught if 'reach the estimator' in str(w.message)]
    built = int(result.repeats['n_windows_built'].iloc[0])
    retained = int(result.repeats['n_windows_retained'].iloc[0])
    assert (built, retained) == (300, 180)
    assert len(small) == 1 and "120 windows were dropped before they reached the estimator." in small[0]
    assert not any('were dropped (' in str(w.message) for w in caught)


def test_a_quantity_over_time_with_filled_rows_hears_that_they_change_the_quantity():
    """5 % of the samples are missing one at a time, so about a fifth of the rows of a history of 3 rows are
    dropped. The line of the log names the line as the remedy and adds what a filled row does."""
    n = 4000
    t = np.arange(n) / RATE
    keep = np.random.default_rng(5).random(n) >= 0.05
    keep[[0, -1]] = True
    x = np.random.default_rng(6).standard_normal((n, 1))
    logger = logging.getLogger('neural_mi')
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nmi.active_information_storage(nmi.Continuous(x[keep], timestamps=t[keep]), history_window=3, estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    message = next(r.getMessage() for r in records if 'rows were dropped (' in r.getMessage())
    assert "x=nmi.Continuous(data, interpolation_method='linear', gap_factor=2.5) keeps" in message
    assert 'A filled row changes a quantity over time.' in message


def test_a_ksg_result_reports_the_share_of_the_kept_windows():
    x, t_x, y, t_y = _pair(broken=(0,))
    result, _, _ = _run(x, t_x, y, t_y)
    assert {'retained_window_fraction', 'n_windows_built', 'n_windows_retained'} <= set(result.repeats.columns)


def _logged_message(call, needle):
    """The first line of the log or warning of ``call`` that contains ``needle``."""
    logger = logging.getLogger('neural_mi')
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            call()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    found = [r.getMessage() for r in records] + [str(w.message) for w in caught]
    return next(text for text in found if needle in text)


def test_a_time_filter_makes_the_count_of_the_remedy_of_a_quantity_over_time_an_estimate():
    n = 4000
    t = np.arange(n) / RATE
    keep = np.random.default_rng(8).random(n) >= 0.03
    keep[[0, -1]] = True
    noise = np.random.default_rng(9).standard_normal(n)
    x = np.zeros((n, 1))
    for i in range(1, n):                             # an AR(1) process, so the AR filter of Preprocessing has an order
        x[i, 0] = 0.8 * x[i - 1, 0] + noise[i]
    message = _logged_message(lambda: nmi.active_information_storage(nmi.Continuous(x[keep], timestamps=t[keep]), history_window=3, preprocessing=nmi.Preprocessing(time_transform='ar'), estimator=nmi.Estimator('ksg'), seed=0, show_progress=False),
        'rows were dropped (')
    assert "x=nmi.Continuous(data, interpolation_method='linear', gap_factor=2.5) keeps about" in message


def test_the_small_sample_warning_names_the_remedy_of_every_cause():
    rng = np.random.default_rng(10)
    spikes_x = [np.sort(rng.uniform(0, 40.0, 60))]
    spikes_y = [np.sort(rng.uniform(0, 40.0, 200))]
    message = _logged_message(lambda: nmi.mi(nmi.Spikes(spikes_x), nmi.Spikes(spikes_y), window_size=0.2, estimator=nmi.Estimator('ksg'), seed=0, show_progress=False), 'fewer than Evaluation(warn_rows_below')
    assert "windows were dropped before they reached the estimator. x=nmi.Spikes(data, drop_empty_windows=False)" in message


def test_a_rigorous_result_reports_the_share_of_the_kept_windows():
    x, t_x, y, t_y = _pair(n_windows=2000, broken=(0, 1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.mi(*_signals(x, t_x, y, t_y), window_size=0.1, rigorous=True,
                        estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)
    assert result.repeats['retained_window_fraction'].iloc[0] == pytest.approx(0.4, abs=0.01)
    assert {'n_windows_built', 'n_windows_retained'} <= set(result.repeats.columns)


def test_streams_that_hold_no_window_say_so():
    t = np.arange(12) / RATE
    t[3:] += 0.05
    with pytest.raises(ValueError, match=r"The signals hold no window of 0.1 with a step of 0.1"):
        nmi.mi(*_signals(np.zeros((12, 1)), t, np.zeros((12, 1)), t), window_size=0.1,
               estimator=nmi.Estimator('ksg'), show_progress=False)


def test_create_dataset_writes_the_remedy_with_its_own_arguments():
    spikes = [np.sort(np.random.default_rng(3).uniform(0, 60.0, 12))]
    pair = _logged_message(lambda: create_dataset(nmi.Spikes(spikes), window_size=0.2), 'were dropped (')
    assert "x=nmi.Spikes(data, drop_empty_windows=False)" in pair
    mapping = _logged_message(lambda: create_dataset({'neurons': nmi.Spikes(spikes)}, window_size=0.2), 'were dropped (')
    assert "neurons=nmi.Spikes(data, drop_empty_windows=False)" in mapping


def test_a_threshold_above_one_is_refused():
    x, t_x, y, t_y = _pair()
    with pytest.raises(ValueError, match=r"nmi.Evaluation\(warn_retained_window_fraction_below=...\) must be a number of "
                                         r"at least 0.0 and at most 1.0. It is 1.5."):
        nmi.mi(*_signals(x, t_x, y, t_y), window_size=0.1, estimator=nmi.Estimator('ksg'),
               show_progress=False, evaluation=nmi.Evaluation(warn_retained_window_fraction_below=1.5))


# ---------------------------------------------------------------------------
# The pairs of a quantity over time
# ---------------------------------------------------------------------------

def _signals_with_a_pause(seed=0):
    """A source, a target and a third signal of 60 samples, each with one pause of 371 sample periods after its
    first 30 samples."""
    rng = np.random.default_rng(seed)
    t = np.concatenate([np.arange(0, 30), np.arange(400, 430)]).astype(float)
    return tuple(nmi.Continuous(rng.normal(size=(len(t), channels)), timestamps=t) for channels in (2, 2, 1))


def _said_about_rows(call):
    """The warnings of ``call`` about dropped rows and about a small sample."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        call()
    texts = [' '.join(str(w.message).split()) for w in caught]
    return [text for text in texts if 'rows were dropped (' in text], [text for text in texts if 'reach the estimator' in text]


@pytest.mark.parametrize('extra, first, n_messages', [
    ({}, '375 of 425 rows were dropped (88%)', 1),
    ({'both_directions': True}, '375 of 425 rows were dropped (88%)', 1),
    ({'lag': 2}, '377 of 423 rows were dropped (89%)', 1),
    ({'permutation': nmi.Permutation(n_permutations=2)}, '375 of 425 rows were dropped (88%)', 1),
    # The two values of the list give the message twice. The call shows it once and adds the note of the count.
    ({'history_window': [3, 5]}, '373 of 427 rows were dropped (87%)', 2)])
def test_the_pairs_of_a_quantity_over_time_say_which_rows_they_dropped(extra, first, n_messages):
    """The pairs of the channels build their rows from the series of the call with its offsets. The call says which
    rows the pairs dropped and that few rows reach the estimator, in the words of the same call without pairs. A
    permutation test does not repeat the two messages."""
    source, target, _ = _signals_with_a_pause()
    settings = {**dict(history_window=5, estimator=nmi.Estimator('ksg'), seed=1, show_progress=False), **extra}
    dropped, small = _said_about_rows(lambda: nmi.transfer_entropy(source=source, target=target, pairwise=True,
                                                                   **settings))
    assert len(dropped) == n_messages and len(small) == n_messages and dropped[0].startswith(first)
    assert _said_about_rows(lambda: nmi.transfer_entropy(source=source, target=target, **settings)) == (dropped, small)


def test_the_pairs_of_one_recording_and_of_a_conditional_quantity_say_which_rows_they_dropped():
    """The pairs of the channels of one recording name the recording `x`. The pairs of a quantity with a third
    signal name the three signals as the call without pairs names them."""
    source, target, given = _signals_with_a_pause()
    settings = dict(history_window=5, estimator=nmi.Estimator('ksg'), seed=1, show_progress=False)
    dropped, small = _said_about_rows(lambda: nmi.transfer_entropy(source, pairwise=True, **settings))
    assert len(dropped) == 1 and len(small) == 1
    assert '375 of 425 rows were dropped (88%). The signal `x` has a pause' in dropped[0]
    assert 'Only 50 rows reach the estimator' in small[0]
    whole = _said_about_rows(lambda: nmi.conditional_transfer_entropy(source=source, target=target, given=given,
                                                                      **settings))
    of_pairs = _said_about_rows(lambda: nmi.conditional_transfer_entropy(source=source, target=target, given=given,
                                                                         pairwise=True, **settings))
    assert of_pairs == whole and '`source`' in whole[0][0] and '`target`' in whole[0][0] and '`given`' in whole[0][0]


@pytest.mark.parametrize('lag, first', [(0, '375 of 425'), (2, '377 of 423')])
def test_the_pairs_of_one_recording_count_its_rows_once_with_the_rows_that_the_remedy_keeps(lag, first):
    """Both channels of a pair are parts of the recording `x` with a lag and without one. The message counts the
    rows that a pause of the recording drops once. The call drops as many rows as the same two channels drop as two
    signals. The remedy fills the pause for both channels, so its count is the count of the call with the remedy."""
    values = np.random.default_rng(0).normal(size=(60, 2))
    t = np.concatenate([np.arange(0, 30), np.arange(400, 430)]).astype(float)
    settings = dict(history_window=5, lag=lag, estimator=nmi.Estimator('ksg'), seed=1, show_progress=False)
    dropped, _ = _said_about_rows(lambda: nmi.transfer_entropy(nmi.Continuous(values, timestamps=t), pairwise=True,
                                                                **settings))
    of_two, _ = _said_about_rows(lambda: nmi.transfer_entropy(
        source=nmi.Continuous(values[:, [0]], timestamps=t), target=nmi.Continuous(values[:, [1]], timestamps=t),
        **settings))
    head = f"{first} rows were dropped"
    assert len(dropped) == 1 and dropped[0].startswith(head) and of_two[0].startswith(head)
    assert dropped[0].count('The signal `x` has a pause') == 1 and dropped[0].count('nmi.Continuous(data, ') == 1
    assert f"inside {first.split()[0]} of them" in dropped[0]
    promised, built = map(int, re.search(r"gap_factor=371.5\) keeps (\d+) of the (\d+) rows", dropped[0]).groups())
    filled = nmi.Continuous(values, timestamps=t, interpolation_method='linear', gap_factor=371.5)
    line = _logged_message(lambda: nmi.transfer_entropy(filled, pairwise=True, **settings), 'The call keeps all')
    assert promised == built and f"The call keeps all {built} rows." in line
    assert line.count('of the signal `x` are no recorded sample') == 1


def test_every_pair_of_a_quantity_over_time_reads_the_rows_of_the_first(monkeypatch):
    """Every pair builds its rows from the same series with the same offsets, so the rows of the first pair stand
    for the rows of each in the messages of the call."""
    from neural_mi.analysis import pairwise
    built = []
    original = pairwise._plan_of_a_pair

    def keep(series, pair, *args, **kwargs):
        out = original(series, pair, *args, **kwargs)
        built.append((pair, len(out[0]), out[0].rows().get('retention')))
        return out

    monkeypatch.setattr(pairwise, '_plan_of_a_pair', keep)
    rng = np.random.default_rng(2)
    t_source = np.concatenate([np.arange(0, 200), np.arange(260, 430)]).astype(float)
    t_target = np.concatenate([np.arange(0, 100), np.arange(130, 430)]).astype(float)
    source = nmi.Continuous(rng.normal(size=(len(t_source), 3)), timestamps=t_source)
    target = nmi.Continuous(rng.normal(size=(len(t_target), 2)), timestamps=t_target)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nmi.transfer_entropy(source=source, target=target, pairwise=True, history_window=5,
                             estimator=nmi.Estimator('ksg'), seed=1, show_progress=False)
    pairs = {pair for pair, _, _ in built}
    assert pairs == {(i, j) for i in range(3) for j in range(2)}
    assert len({(rows, retention) for _, rows, retention in built}) == 1 and built[0][1] < 425


# One sample at each of the times 0 to 499 and 700 to 1199. A window that reaches into the pause is dropped.
PAUSED = np.concatenate([np.arange(500.0), np.arange(700.0, 1200.0)])
DIRECT = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False, verbose=False)
NETWORKS = dict(model=nmi.Model(hidden_dim=8, n_layers=1, embedding_dim=2),
                training=nmi.Training(max_epochs=1, batch_size=64), seed=0, device='cpu', show_progress=False,
                verbose=False)


def _noise(n_channels, seed, stamps=PAUSED):
    values = np.random.default_rng(seed).standard_normal((len(stamps), n_channels))
    return nmi.Continuous(values, timestamps=stamps)


def _windows_and_rows(call):
    """The windows built and kept, and the rows of the estimate, of every repeat of the result of ``call``. A quantity
    of several terms gives them for each of its networks."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = call()
    tables = ([result.repeats] if 'n_windows_built' in result.repeats
              else [entry['trainings'] for entry in result.details.values()])
    rows = [row for table in tables for row in table.to_dict(orient='records')]
    for row in rows:
        assert row['retained_window_fraction'] == pytest.approx(row['n_windows_retained'] / row['n_windows_built'])
    return ([(row['n_windows_built'], row['n_windows_retained']) for row in rows],
            [row['train_eval_rows'] + (row['test_eval_rows'] if 'model' in call.keywords else 0) for row in rows
             if 'train_eval_rows' in row])


class TestTheWindowsOfAValueThatEqualizeRowsCuts:
    """With ``equalize_rows=True`` every value of a list keeps as many rows as the value with the fewest. The result of
    a value still reports the windows of its whole recording: how many the grid has and how many of them it keeps. The
    expected counts follow from the times of the samples."""

    @pytest.mark.parametrize('call, windows, rows', [
        # The grid has one window for each step of the 1200 steps. The 200 windows of one step in the pause are dropped.
        (partial(nmi.mi, _noise(1, 1), _noise(1, 2), window_size=[1, 40], **DIRECT), [(1200, 1000), (29, 23)], 23),
        # The windows of a network move at each epoch, so each network cuts them itself.
        (partial(nmi.mi, _noise(1, 1), _noise(1, 2), window_size=[4, 40], **NETWORKS), [(299, 249), (29, 23)], 23),
        # Streams that are cut by sample number drop no window.
        (partial(nmi.mi, _noise(2, 1).data, _noise(2, 2).data, window_size=[2, 8], **DIRECT),
         [(499, 499), (124, 124)], 124),
        # At lag 20 the windows of Y reach the pause four windows earlier.
        (partial(nmi.mi, _noise(1, 1), _noise(1, 2), window_size=5, lag=[0, 20], **DIRECT),
         [(239, 199), (235, 191)], 191),
        # A row of a quantity over time reads its history as well.
        (partial(nmi.active_information_storage, _noise(1, 1), history_window=[1, 40], **DIRECT),
         [(1199, 998), (1160, 920)], 920),
        (partial(nmi.transfer_entropy, _noise(2, 1), pairwise=True, history_window=[1, 40], **DIRECT),
         [(1199, 998)] * 2 + [(1160, 920)] * 2, 920),
        (partial(nmi.dimensionality, _noise(3, 1), window_size=[4, 40], n_channel_splits=1, embedding_dims=[1],
                 reference_dim=2, n_restarts=1, **NETWORKS), [(299, 249)] * 2 + [(29, 23)] * 2, 23),
    ], ids=['windows', 'windows that move', 'windows by sample number', 'lags', 'histories', 'pairs over time',
            'dimensionality'])
    def test_each_value_reports_the_windows_of_its_recording(self, call, windows, rows):
        whole, _ = _windows_and_rows(call)
        cut, rows_read = _windows_and_rows(partial(call, equalize_rows=True))
        assert whole == cut == windows
        assert set(rows_read) == {rows}

    def test_each_direction_of_transfer_entropy_reports_its_own_windows(self):
        """Only the source has a pause. The rows of the forward direction read the source up to the step before the
        future, so one row more is left than in the reverse direction. Every direction of every value then keeps the
        920 rows of the reverse direction at the longest history."""
        call = partial(nmi.transfer_entropy, source=_noise(1, 1), target=_noise(1, 2, np.arange(1200.0)),
                       history_window=[1, 40], both_directions=True, **DIRECT)
        whole, _ = _windows_and_rows(call)
        cut, rows = _windows_and_rows(partial(call, equalize_rows=True))
        assert whole == cut == [(1199, 999)] * 2 + [(1199, 998)] * 2 + [(1160, 921)] * 2 + [(1160, 920)] * 2
        assert set(rows) == {920}

    @pytest.mark.parametrize('settings, windows, of_the_rungs', [
        (dict(window_size=[1, 10], **DIRECT), [(1200, 1000), (119, 99)], None),
        # A stream cut by sample number counts the windows of each chunk.
        (dict(window_size=[2, 8], **NETWORKS), [(499, 499), (124, 124)], [124, 62, 62]),
    ], ids=['built once', 'that move'])
    def test_a_fit_reports_the_whole_recording_and_a_rung_its_own_chunk(self, settings, windows, of_the_rungs):
        signals = (_noise(1, 1), _noise(1, 2))
        if of_the_rungs is not None:
            signals = tuple(signal.data for signal in signals)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(*signals, rigorous=nmi.Rigorous(n_chunks=[1, 2]), equalize_rows=True, **settings)
        assert list(zip(result.repeats['n_windows_built'], result.repeats['n_windows_retained'])) == windows
        rungs = result.details[0]['trainings']['n_windows_retained']
        assert rungs.isna().all() if of_the_rungs is None else rungs.tolist() == of_the_rungs


class TestEveryResultReportsItsWindows:
    """The counts of the windows describe the rows of the estimate whether the windows move at each epoch or stay. The
    recording has 300 windows of 4 steps. The 50 windows in the pause are dropped. A call whose windows move keeps one
    step free at its end, so its recording has one window less."""

    THREE, ONE = _noise(3, 1), _noise(1, 2)
    CALLS = {
        'mi': partial(nmi.mi, THREE, ONE, **NETWORKS),
        'conditional_mi': partial(nmi.conditional_mi, THREE, ONE, given=_noise(1, 3), **NETWORKS),
        'pairs of two signals': partial(nmi.mi, THREE, ONE, pairwise=True, **NETWORKS),
        'pairs of one recording': partial(nmi.mi, THREE, pairwise=True, **NETWORKS),
        'dimensionality of two signals': partial(nmi.dimensionality, THREE, ONE, embedding_dims=[1], reference_dim=2,
                                                 n_restarts=1, **NETWORKS),
        'dimensionality of one recording': partial(nmi.dimensionality, THREE, embedding_dims=[1], reference_dim=2,
                                                   n_restarts=1, **NETWORKS),
        'coding_precision': partial(nmi.coding_precision, THREE, ONE, corruption_levels=[0.1, 1.0], **NETWORKS),
    }

    @pytest.mark.parametrize('moves', [True, False], ids=['windows that move', 'windows that stay'])
    @pytest.mark.parametrize('name', CALLS)
    def test_of_a_recording_with_a_pause(self, name, moves):
        training = nmi.Training(max_epochs=1, batch_size=64, use_random_window_offset=moves)
        windows, _ = _windows_and_rows(partial(self.CALLS[name], window_size=4, training=training))
        assert set(windows) == {(299, 249) if moves else (300, 250)}

    def test_the_fits_of_the_pairs(self):
        """A pair whose windows stay reads the windows of the recording. Each chunk of its ladder is a part of them."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = nmi.mi(self.THREE, pairwise=[(0, 1), (1, 2)], window_size=4,
                            rigorous=nmi.Rigorous(n_chunks=[1, 2]),
                            training=nmi.Training(use_random_window_offset=False), **DIRECT)
        assert list(zip(result.repeats['n_windows_built'], result.repeats['n_windows_retained'])) == [(300, 250)] * 2

    @pytest.mark.parametrize('function, own', [
        (nmi.mi, dict(pairwise=True, **NETWORKS)),
        (nmi.dimensionality, dict(embedding_dims=[1], reference_dim=2, n_restarts=1, **NETWORKS)),
        (nmi.coding_precision, dict(corruption_levels=[0.1], **NETWORKS)),
    ], ids=['mi', 'dimensionality', 'coding_precision'])
    def test_rows_built_already_have_no_windows(self, function, own):
        """The library cut no window, so the counts are empty and the share is 1."""
        rows = np.random.default_rng(3).standard_normal((200, 3, 4))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            table = function(*((rows, rows) if function is nmi.coding_precision else (rows,)), **own).repeats
        assert table['n_windows_built'].isna().all() and table['n_windows_retained'].isna().all()
        assert (table['retained_window_fraction'] == 1.0).all()
