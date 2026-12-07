"""One description of a spike signal gives other rows in another call.

The owner asked on 7 Dec 2026 whether `nmi.Spikes(spike_times, bin_size=0.01)`
is the prepared form of the data or a record of the data with their settings.
This script supports one of the three facts behind the answer: one signal
cannot know its rows.

The script builds the rows of today with `create_dataset`. The spike times and
their description (`bin_size=0.01`) are the same in three calls. The first two
calls differ in the window. The third call gets a position signal that covers
the first 20 s only. The rows of the spike signal differ in each call.

Run it from the root of the repository:

    python plan/part2/established/rows_of_a_record.py

Output on 7 Dec 2026 at commit fd39886:

    5 neurons with 600 spikes each over 60 s, described by bin_size=0.01
    position: 2 channels at 100 Hz

    window_size=0.1, position over 60 s
        rows of the spike signal (windows, neurons, bins): (595, 5, 10)
        windows built 599, kept 595
    window_size=0.5, position over 60 s
        rows of the spike signal (windows, neurons, bins): (119, 5, 50)
        windows built 119, kept 119
    window_size=0.1, position over the first 20 s
        rows of the spike signal (windows, neurons, bins): (197, 5, 10)
        windows built 199, kept 197
"""
import warnings

import numpy as np

from neural_mi.data.handler import create_dataset


def rows(spike_times, position, position_time, window_size):
    """The rows of today for a spike signal and a position signal."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        built = create_dataset(
            spike_times, position, y_time=position_time,
            processor_type_x='spike',
            processor_params_x={'window_size': window_size, 'bin_size': 0.01},
            processor_type_y='continuous',
            processor_params_y={'window_size': window_size})
    return built, [str(w.message) for w in caught]


def main():
    rng = np.random.default_rng(0)
    spike_times = [np.sort(rng.uniform(0, 60, size=600)) for _ in range(5)]
    t = np.arange(0, 60, 0.01)
    position = np.cumsum(rng.normal(size=(t.size, 2)), axis=0)
    print('5 neurons with 600 spikes each over 60 s, described by bin_size=0.01')
    print('position: 2 channels at 100 Hz')
    print()
    calls = [
        ('window_size=0.1, position over 60 s', 0.1, position, t),
        ('window_size=0.5, position over 60 s', 0.5, position, t),
        ('window_size=0.1, position over the first 20 s', 0.1, position[:2000], t[:2000]),
    ]
    for label, window_size, pos, pos_t in calls:
        built, messages = rows(spike_times, pos, pos_t, window_size)
        shape = tuple(built.stream('x').data.shape)
        print(f'{label}')
        print(f'    rows of the spike signal (windows, neurons, bins): {shape}')
        print(f'    windows built {built.n_windows_built}, kept {built.n_windows_retained}')
        for message in messages:
            print(f'    warning: {message[:80]}')


if __name__ == '__main__':
    main()
