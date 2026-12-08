# tests/test_dropped_windows.py
"""One message about the windows that a call dropped (plan W-16). The call counts the dropped windows once, where it
plans its rows, with the cause for each stream. It says so in one line of the log, and in a warning when the share
of the kept windows is below ``warn_retained_window_fraction_below``. The warning names the setting that brings the
windows back."""
import logging
import re
import warnings
from collections import OrderedDict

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


def _processing(t_x, t_y, window=0.1, **y_settings):
    return nmi.Processing(x='continuous', x_time=t_x, x_params={'window_size': window},
                          y='continuous', y_time=t_y, y_params=dict(window_size=window, **y_settings))


def _run(x, t_x, y, t_y, n_workers=1, training=None, **y_settings):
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
            result = nmi.run(x, y, processing=_processing(t_x, t_y, **y_settings),
                             estimator=nmi.Estimator(name='ksg'), training=training, n_workers=n_workers, seed=0,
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
    assert re.search(r"Stream 'y' has a pause longer than 1.5 sample periods \(gap_multiple\) inside \d+ of them",
                     lines[0])
    assert result.runs['window_retention'].iloc[0] == pytest.approx(0.8, abs=0.01)


@pytest.mark.parametrize('n_workers', [1, 2])
def test_a_call_that_keeps_fewer_than_half_warns_once_with_the_remedy(n_workers):
    x, t_x, y, t_y = _pair(broken=(0, 1, 2))
    _, dropped, _ = _run(x, t_x, y, t_y, n_workers=n_workers)
    assert len(dropped) == 1
    assert "y_params={'interpolation_method': 'linear', 'gap_multiple': 2.5} keeps" in dropped[0]
    assert dropped[0].endswith("Change the threshold of this warning with "
                               "Training(warn_retained_window_fraction_below=...).")


def test_a_lower_threshold_keeps_a_drop_of_sixty_percent_in_the_log():
    x, t_x, y, t_y = _pair(broken=(0, 1, 2))
    _, dropped, lines = _run(x, t_x, y, t_y, training=nmi.Training(warn_retained_window_fraction_below=0.3))
    assert not dropped and len(lines) == 1


def test_the_call_that_the_warning_writes_keeps_the_windows_that_it_gives():
    x, t_x, y, t_y = _pair(broken=(0, 1, 2))
    _, dropped, _ = _run(x, t_x, y, t_y)
    promised = int(re.search(r"'gap_multiple': 2.5\} keeps (\d+) of the (\d+) windows", dropped[0]).group(1))
    result, _, _ = _run(x, t_x, y, t_y, interpolation_method='linear', gap_multiple=2.5)
    assert int(result.runs['n_windows_retained'].iloc[0]) == promised


def test_a_spike_stream_with_empty_windows_gets_the_remedy_drop_empty_windows():
    rng = np.random.default_rng(3)
    spikes = [np.sort(rng.uniform(0, 60.0, 12))]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        create_dataset(x_data=spikes, processor_type_x='spike', processor_params_x={'window_size': 0.2})
    message = next(str(w.message) for w in caught if 'were dropped' in str(w.message))
    assert "Stream 'x' has no spike in" in message and "processor_params_x={'drop_empty_windows': False}" in message


def test_a_window_that_reaches_outside_the_recording_is_counted_apart():
    stamps = np.arange(100.0)
    stream = resolve_stream(np.zeros((100, 1)), stamps, 'continuous', {'window_size': 5.0})
    dataset = ContinuousWindowDataset(stream)
    manager = WindowManager(5.0, step_size=5.0)
    starts = np.array([-10.0, 10.0, 50.0, 98.0])
    manager.window_times, manager.n_windows = starts, len(starts)
    manager.t_start, manager.t_end = -10.0, 103.0
    dataset.set_window_manager(manager)
    dataset.move_data_to_windows()
    valid = OrderedDict(x=dataset.validate_window_coverage())
    drops = _drops(OrderedDict(x=dataset), valid, valid['x'])
    assert drops[0].outside == 2 and drops[0].hole == 0
    message = drop_message((4, 2, 0.5), drops)
    assert "2 of them reach outside the recording of stream 'x'." in message and 'interpolation' not in message


def test_a_recording_that_keeps_180_of_300_windows_hears_about_the_120_dropped_windows():
    x, t_x, y, t_y = _pair(n_windows=301, broken_every=5, broken=(0, 1), intact_at_end=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = nmi.run(x, y, processing=_processing(t_x, t_y), estimator=nmi.Estimator(name='ksg'), seed=0,
                         show_progress=False)
    small = [str(w.message) for w in caught if 'reach the estimator' in str(w.message)]
    built = int(result.runs['n_windows_built'].iloc[0])
    retained = int(result.runs['n_windows_retained'].iloc[0])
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
            nmi.active_information_storage(
                x[keep], k=3,
                processing=nmi.Processing(x='continuous', x_time=t[keep],
                                                        x_params={'window_size': 0.01}),
                estimator=nmi.Estimator(name='ksg'), seed=0, show_progress=False)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    message = next(r.getMessage() for r in records if 'rows were dropped (' in r.getMessage())
    assert "x_params={'interpolation_method': 'linear', 'gap_multiple': 2.5} keeps" in message
    assert 'A filled row changes a quantity over time.' in message


def test_a_ksg_result_reports_the_share_of_the_kept_windows():
    x, t_x, y, t_y = _pair(broken=(0,))
    result, _, _ = _run(x, t_x, y, t_y)
    assert {'window_retention', 'n_windows_built', 'n_windows_retained'} <= set(result.runs.columns)


# The review of phase W (W-16 h2) --------------------------------------------------------------------------------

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
    message = _logged_message(lambda: nmi.active_information_storage(
        x[keep], k=3, processing=nmi.Processing(x='continuous', x_time=t[keep], x_params={'window_size': 0.01}),
        preprocessing=nmi.Preprocessing(time='ar'), estimator=nmi.Estimator(name='ksg'), seed=0,
        show_progress=False),
        'rows were dropped (')
    assert "x_params={'interpolation_method': 'linear', 'gap_multiple': 2.5} keeps about" in message


def test_the_small_sample_warning_names_the_remedy_of_every_cause():
    rng = np.random.default_rng(10)
    spikes_x = [np.sort(rng.uniform(0, 40.0, 60))]
    spikes_y = [np.sort(rng.uniform(0, 40.0, 200))]
    message = _logged_message(lambda: nmi.run(
        spikes_x, spikes_y,
        processing=nmi.Processing(x='spike', x_params={'window_size': 0.2},
                                                      y='spike', y_params={'window_size': 0.2}),
        estimator=nmi.Estimator(name='ksg'), seed=0, show_progress=False), 'fewer than Training(small_sample')
    assert "windows were dropped before they reached the estimator. x_params={'drop_empty_windows': False}" in message


def test_a_rigorous_result_reports_the_share_of_the_kept_windows():
    x, t_x, y, t_y = _pair(n_windows=2000, broken=(0, 1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = nmi.run(x, y, rigorous=True, processing=_processing(t_x, t_y),
                         estimator=nmi.Estimator(name='ksg'), seed=0, show_progress=False)
    assert result.runs['window_retention'].iloc[0] == pytest.approx(0.4, abs=0.01)
    assert {'n_windows_built', 'n_windows_retained'} <= set(result.runs.columns)


def test_streams_that_hold_no_window_say_so():
    t = np.arange(12) / RATE
    t[3:] += 0.05
    with pytest.raises(ValueError, match=r"The streams hold no window of 0.1 with a step of 0.1"):
        nmi.run(np.zeros((12, 1)), np.zeros((12, 1)), processing=_processing(t, t),
                estimator=nmi.Estimator(name='ksg'), show_progress=False)


def test_create_dataset_writes_the_remedy_with_its_own_arguments():
    spikes = [np.sort(np.random.default_rng(3).uniform(0, 60.0, 12))]
    pair = _logged_message(lambda: create_dataset(x_data=spikes, processor_type_x='spike',
                                                  processor_params_x={'window_size': 0.2}), 'were dropped (')
    assert "processor_params_x={'drop_empty_windows': False}" in pair
    mapping = _logged_message(lambda: create_dataset(OrderedDict(
        neurons=dict(data=spikes, processor_type='spike', processor_params={'window_size': 0.2}))), 'were dropped (')
    assert "processor_params={'drop_empty_windows': False} of stream 'neurons'" in mapping


def test_a_threshold_above_one_is_refused():
    x, t_x, y, t_y = _pair()
    with pytest.raises(ValueError, match=r"'warn_retained_window_fraction_below' must be <= 1.0"):
        nmi.run(x, y, processing=_processing(t_x, t_y), estimator=nmi.Estimator(name='ksg'), show_progress=False,
                training=nmi.Training(warn_retained_window_fraction_below=1.5))
