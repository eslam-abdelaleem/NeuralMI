"""The faults in rows and lags that the final test of 28 Dec 2026 found, one line for each case.

Each case has data whose right rows are known. In most cases the value of a sample is its time. The steps F-127 to
F-134 of `plan/part2/7_audit_before_release.md` repair the cases. Run the script from the root of the repository with
`python plan/part2/established/rows_of_the_final_test.py`. It takes about 5 seconds.

On the commit `da6b443`, before the steps, it prints:

    F-127 | a rate beside time stamps | a window reads the camera up to 0.600 s away from X
    F-128 | a lag between two samples | the rows read the sample that lies 0.33 s after the sample of X
    F-128 | the first window | the first window starts at 0.0 s in X and at 0.4 s in Y
    F-129 | unix time | 599 windows from 0 s and 407 windows in Unix seconds
    F-130 | a pause in a recording that slows down | 7 of 635 windows start in the pause
    F-130 | the end of a recording of labels | 3 of 1294 windows end after the recording of the labels
    F-131 | pairs of spike trains | the pairs read 8, 24, 33, 45, 88, 190 windows
    F-134 | the recorded lag | lag=0.3 gives 0.96 bits and records a lag of 0

After the step F-135 it prints:

    F-127 | a rate beside time stamps | a window reads the camera up to 0.018 s away from X
    F-128 | a lag between two samples | the rows read the sample that lies 0.23 s after the sample of X
    F-128 | the first window | the first window starts at 0.4 s in X and at 0.4 s in Y
    F-129 | unix time | 599 windows from 0 s and 599 windows in Unix seconds
    F-130 | a pause in a recording that slows down | 0 of 628 windows start in the pause
    F-130 | the end of a recording of labels | 0 of 1291 windows end after the recording of the labels
    F-131 | pairs of spike trains | the pairs read 8, 8, 8, 8, 8, 8 windows
    F-134 | the recorded lag | lag=0.3 gives 0.96 bits and records a lag of 0.3
"""
import warnings

import numpy as np

import neural_mi as nmi
from neural_mi.data import create_dataset

QUIET = dict(estimator=nmi.Estimator('ksg'), seed=0, show_progress=False)


def times(stamps, **settings):
    """A signal whose value at each sample is the time of the sample."""
    return nmi.Continuous(np.asarray(stamps, dtype=float)[:, None], timestamps=stamps, **settings)


def rows(*signals, **window):
    """The starts of the windows and the first value of each signal in each window."""
    dataset = create_dataset(*signals, **window)
    first = [data.numpy()[:, 0, 0] for data in (dataset.x_data, dataset.y_data) if data is not None]
    return np.asarray(dataset.window_times), first


def a_rate_beside_time_stamps():
    """F-127. A camera writes 30 frames per second into its file and runs at 29.97."""
    t, camera = np.arange(60000) / 100, np.arange(17982) / 29.97
    starts, (x, y) = rows(times(t), times(camera, sample_rate=30), window_size=0.1)
    return f"a window reads the camera up to {np.abs(y - x).max():.3f} s away from X"


def a_lag_between_two_samples():
    """F-128. Y starts 0.03 s after X. Both have 10 samples per second. The lag is 0.26 s."""
    t = np.arange(400) / 10
    x = np.random.default_rng(0).standard_normal(400)
    found = [nmi.mi(nmi.Continuous(x, timestamps=t), nmi.Continuous(np.roll(x, k), timestamps=t + 0.03),
                    window_size=0.1, lag=0.26, **QUIET).estimate for k in range(5)]
    return f"the rows read the sample that lies {0.03 + 0.1 * int(np.argmax(found)):.2f} s after the sample of X"


def the_first_window():
    """F-128. X has 1000 samples per second from 0 s on, and Y has one sample per second from 0.4 s on."""
    starts, (x, y) = rows(times(np.arange(60000) / 1000), times(np.arange(59) + 0.4), window_size=5)
    return f"the first window starts at {starts[0]:.1f} s in X and at {y[0]:.1f} s in Y"


def unix_time():
    """F-129. A signal of 1000 Hz without every twentieth sample, read with gap_factor=2."""
    t = np.delete(np.arange(6000) / 1000, np.arange(20, 6000, 20))
    kept = [len(rows(nmi.Continuous(np.arange(len(t))[:, None], timestamps=start + t, gap_factor=2),
                     window_size=0.01)[0]) for start in (0.0, 1.7e9)]
    return f"{kept[0]} windows from 0 s and {kept[1]} windows in Unix seconds"


def a_pause_in_a_recording_that_slows_down():
    """F-130. A camera of 30 Hz slows down to 25 Hz and has a pause of 3 s."""
    t = np.r_[np.arange(1800) / 30, 63 + np.arange(900) / 30, 93 + np.arange(900) / 25]
    starts, (x,) = rows(times(t), window_size=0.2)
    return f"{int(np.sum(x - starts > 0.05))} of {len(starts)} windows start in the pause"


def the_end_of_a_recording_of_labels():
    """F-130. One label every 1.3 s beside a signal of 100 Hz that lasts longer."""
    labels = np.arange(200) * 1.3
    starts, _ = rows(times(np.arange(30000) / 100), nmi.Categorical(np.arange(200) % 3, timestamps=labels),
                     window_size=2.0, step_size=0.2)
    late = int(np.sum(starts + 2.0 > labels[-1] + 1.3 + 1e-6))
    return f"{late} of {len(starts)} windows end after the recording of the labels"


def pairs_of_spike_trains():
    """F-131. Four neurons of different rates with equalize_rows=True."""
    rng = np.random.default_rng(0)
    trains = [np.sort(rng.uniform(0, 200, n)) for n in (60, 150, 400, 900)]
    result = nmi.mi(nmi.Spikes(trains, bin_size=0.1), pairwise=True, window_size=0.2, equalize_rows=True, **QUIET)
    return f"the pairs read {', '.join(str(n) for n in result.repeats['train_eval_rows'])} windows"


def the_recorded_lag():
    """F-134. A state every 1 s follows the sign of a signal of 10 Hz 0.3 s earlier."""
    x = np.random.default_rng(0).standard_normal(20000)
    at = np.arange(1, 2000)
    state = np.where(x[at * 10 - 3] > 0, 'on', 'off')
    result = nmi.mi(nmi.Continuous(x, timestamps=np.arange(20000) / 10), nmi.Categorical(state, timestamps=at * 1.0),
                    window_size=0.1, lag=0.3, **QUIET)
    return f"lag=0.3 gives {result.estimate:.2f} bits and records a lag of {result.repeats['row_lags'][0]['y']:g}"


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    for case in (a_rate_beside_time_stamps, a_lag_between_two_samples, the_first_window, unix_time,
                 a_pause_in_a_recording_that_slows_down, the_end_of_a_recording_of_labels, pairs_of_spike_trains,
                 the_recorded_lag):
        print(f"{case.__doc__.split('.')[0]} | {case.__name__.replace('_', ' ')} | {case()}")
