"""What the step F-105 changes: the rows of the two halves of dimensionality(x), the samples that the lagged split
counts, the windows that a result reports, and the pairs of two signals of different forms.

The numbers of the parts are the numbers of the items of the step. A line names the setting of the offset: windows that
move start one offset later at each epoch (the default), and windows that stay have
nmi.Training(use_random_window_offset=False). "n of N" gives the windows that the rows keep of the windows of the grid.

The output before the step F-105 (commit d38606a, 27 Dec 2026):

1. dimensionality(x) on one recording of four spike trains, windows of 0.5 s
   spike times, {'n_channel_splits': 2}, windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   spike times, {'n_channel_splits': 2}, windows that stay: rows of None of None, a share of 1.000
   spike times, {'channel_split_method': 'spatial'}, windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   spike times, {'channel_split_method': 'spatial'}, windows that stay: rows of None of None, a share of 1.000
   counts in bins, {'n_channel_splits': 2}, windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   counts in bins, {'n_channel_splits': 2}, windows that stay: rows of None of None, a share of 1.000
   counts in bins, {'channel_split_method': 'spatial'}, windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   counts in bins, {'channel_split_method': 'spatial'}, windows that stay: rows of None of None, a share of 1.000
   silent windows kept, {'n_channel_splits': 2}, windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   silent windows kept, {'n_channel_splits': 2}, windows that stay: rows of None of None, a share of 1.000
   silent windows kept, {'channel_split_method': 'spatial'}, windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   silent windows kept, {'channel_split_method': 'spatial'}, windows that stay: rows of None of None, a share of 1.000
2. dimensionality(x) on four channels of labels with 2, 5, 3 and 2 categories, windows of 4 labels
   encoding_method='majority_vote', windows that move: RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x6 and 10x8)
   encoding_method='majority_vote', windows that stay: rows of None of None, a share of 1.000
   encoding_method='probability', windows that move: RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x6 and 10x8)
   encoding_method='probability', windows that stay: rows of None of None, a share of 1.000
   encoding_method='full_trajectory', windows that move: RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (64x24 and 40x8)
   encoding_method='full_trajectory', windows that stay: rows of None of None, a share of 1.000
3. The lagged split on white noise in windows of 4 samples. The windows share 4 - temporal_lag samples.
   temporal_lag=1, windows that move: 8.517 bits
   temporal_lag=1, windows that stay: 0.002 bits
   temporal_lag=2, windows that move: 6.586 bits
   temporal_lag=2, windows that stay: 0.002 bits
   temporal_lag=4, windows that move: 0.002 bits
   temporal_lag=4, windows that stay: 0.002 bits
   spike times, windows that move: ValueError: dimensionality(channel_split_method='lagged') pairs each sample of `x` with a later sample. Spike times have no samples, so the lagged split needs a c
   spike times, windows that stay: runs
4. first_side_channels on four neurons. nmi.Spikes(drop_bursty_neurons=True) leaves out the neuron 1.
   four neurons, first_side_channels=[0, 2], windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   the three other neurons, first_side_channels=[0, 1], windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   four neurons, first_side_channels=[0, 2], windows that stay: 0.000083 0.000074
   the three other neurons, first_side_channels=[0, 1], windows that stay: 0.000030 0.000153
   four neurons, first_side_channels=[3], windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   the three other neurons, first_side_channels=[2], windows that move: ValueError: The estimate of channel_split_id=0, embedding_dim=4, repeat_id=0 cannot be made. nmi.Split(train_indices=...) must be a list of one or more indices of
   four neurons, first_side_channels=[3], windows that stay: ValueError: dimensionality(first_side_channels=...) must be a list of different channel indices from 0 to 2. It is [3].
   the three other neurons, first_side_channels=[2], windows that stay: 0.000014 0.000374
5. The windows of each value of a list. The recording has a pause of 200 steps after 500 of its 1200 steps.
   mi, window_size=[1, 40], KSG, equalize_rows=False: 1000 of 1200, a share of 0.833 | 23 of 29, a share of 0.793
   mi, window_size=[1, 40], KSG, equalize_rows=True: None of None, a share of 1.000 | 23 of 29, a share of 0.793
   mi, window_size=[4, 40], a network, equalize_rows=False: 249 of 299, a share of 0.833 | 23 of 29, a share of 0.793
   mi, window_size=[4, 40], a network, equalize_rows=True: None of None, a share of 1.000 | 23 of 29, a share of 0.793
   active_information_storage, history_window=[1, 40], KSG, equalize_rows=False: 998 of 1199, a share of 0.832 | 920 of 1160, a share of 0.793
   active_information_storage, history_window=[1, 40], KSG, equalize_rows=True: None of None, a share of 1.000 | 920 of 1160, a share of 0.793
6. The windows that a result reports, in windows of 4 steps on the recording of item 5
   mi(x, y), windows that move: 249 of 299, a share of 0.833
   mi(x, y), windows that stay: 250 of 300, a share of 0.833
   mi(x, y, pairwise=True), windows that move: 249 of 299, a share of 0.833
   mi(x, y, pairwise=True), windows that stay: None of None, a share of 1.000
   dimensionality(x), windows that move: 249 of 299, a share of 0.833
   dimensionality(x), windows that stay: None of None, a share of 1.000
   coding_precision(x, y), windows that move: no count
   coding_precision(x, y), windows that stay: no count
7. The rows of the two directions of a transfer entropy. The source has the pause, and the target has none.
   history_window=[1, 40], equalize_rows=False: [999, 998] | [921, 920]
   history_window=[1, 40], equalize_rows=True: [921, 921] | [921, 920]
8. The pairs of two channels of samples with one spike train, beside the calls on the two channels, KSG.
   The train has a spike after each sample of the channel 0 above 0.5.
   windows that move: the pairs ValueError: pairwise=True pairs each channel of the first signal with each channel of the second, so the two signals must have one form: both arrays of shape (sam | the calls 0.2079 0.0000
   windows that stay: the pairs 0.4541 0.0205 | the calls 0.4541 0.0205

The output after the step F-105:

1. dimensionality(x) on one recording of four spike trains, windows of 0.5 s
   spike times, {'n_channel_splits': 2}, windows that move: rows of 207 of 239, a share of 0.866
   spike times, {'n_channel_splits': 2}, windows that stay: rows of 208 of 240, a share of 0.867
   spike times, {'channel_split_method': 'spatial'}, windows that move: rows of 207 of 239, a share of 0.866
   spike times, {'channel_split_method': 'spatial'}, windows that stay: rows of 208 of 240, a share of 0.867
   counts in bins, {'n_channel_splits': 2}, windows that move: rows of 207 of 239, a share of 0.866
   counts in bins, {'n_channel_splits': 2}, windows that stay: rows of 208 of 240, a share of 0.867
   counts in bins, {'channel_split_method': 'spatial'}, windows that move: rows of 207 of 239, a share of 0.866
   counts in bins, {'channel_split_method': 'spatial'}, windows that stay: rows of 208 of 240, a share of 0.867
   silent windows kept, {'n_channel_splits': 2}, windows that move: rows of 239 of 239, a share of 1.000
   silent windows kept, {'n_channel_splits': 2}, windows that stay: rows of 240 of 240, a share of 1.000
   silent windows kept, {'channel_split_method': 'spatial'}, windows that move: rows of 239 of 239, a share of 1.000
   silent windows kept, {'channel_split_method': 'spatial'}, windows that stay: rows of 240 of 240, a share of 1.000
2. dimensionality(x) on four channels of labels with 2, 5, 3 and 2 categories, windows of 4 labels
   encoding_method='majority_vote', windows that move: rows of 149 of 149, a share of 1.000
   encoding_method='majority_vote', windows that stay: rows of 150 of 150, a share of 1.000
   encoding_method='probability', windows that move: rows of 149 of 149, a share of 1.000
   encoding_method='probability', windows that stay: rows of 150 of 150, a share of 1.000
   encoding_method='full_trajectory', windows that move: rows of 149 of 149, a share of 1.000
   encoding_method='full_trajectory', windows that stay: rows of 150 of 150, a share of 1.000
3. The lagged split on white noise in windows of 4 samples. The windows share 4 - temporal_lag samples.
   temporal_lag=1, windows that move: 8.517 bits
   temporal_lag=1, windows that stay: 8.547 bits
   temporal_lag=2, windows that move: 6.586 bits
   temporal_lag=2, windows that stay: 6.892 bits
   temporal_lag=4, windows that move: 0.002 bits
   temporal_lag=4, windows that stay: 0.002 bits
   spike times, windows that move: ValueError: dimensionality(channel_split_method='lagged') pairs each sample of `x` with a later sample. Spike times have no samples, so the lagged split needs a c
   spike times, windows that stay: ValueError: dimensionality(channel_split_method='lagged') pairs each sample of `x` with a later sample. Spike times have no samples, so the lagged split needs a c
4. first_side_channels on four neurons. nmi.Spikes(drop_bursty_neurons=True) leaves out the neuron 1.
   four neurons, first_side_channels=[0, 2], windows that move: 0.000070 0.000212
   the three other neurons, first_side_channels=[0, 1], windows that move: 0.000070 0.000212
   four neurons, first_side_channels=[0, 2], windows that stay: 0.000030 0.000153
   the three other neurons, first_side_channels=[0, 1], windows that stay: 0.000030 0.000153
   four neurons, first_side_channels=[3], windows that move: 0.000085 0.000363
   the three other neurons, first_side_channels=[2], windows that move: 0.000085 0.000363
   four neurons, first_side_channels=[3], windows that stay: 0.000014 0.000374
   the three other neurons, first_side_channels=[2], windows that stay: 0.000014 0.000374
5. The windows of each value of a list. The recording has a pause of 200 steps after 500 of its 1200 steps.
   mi, window_size=[1, 40], KSG, equalize_rows=False: 1000 of 1200, a share of 0.833 | 23 of 29, a share of 0.793
   mi, window_size=[1, 40], KSG, equalize_rows=True: 1000 of 1200, a share of 0.833 | 23 of 29, a share of 0.793
   mi, window_size=[4, 40], a network, equalize_rows=False: 249 of 299, a share of 0.833 | 23 of 29, a share of 0.793
   mi, window_size=[4, 40], a network, equalize_rows=True: 249 of 299, a share of 0.833 | 23 of 29, a share of 0.793
   active_information_storage, history_window=[1, 40], KSG, equalize_rows=False: 998 of 1199, a share of 0.832 | 920 of 1160, a share of 0.793
   active_information_storage, history_window=[1, 40], KSG, equalize_rows=True: 998 of 1199, a share of 0.832 | 920 of 1160, a share of 0.793
6. The windows that a result reports, in windows of 4 steps on the recording of item 5
   mi(x, y), windows that move: 249 of 299, a share of 0.833
   mi(x, y), windows that stay: 250 of 300, a share of 0.833
   mi(x, y, pairwise=True), windows that move: 249 of 299, a share of 0.833
   mi(x, y, pairwise=True), windows that stay: 250 of 300, a share of 0.833
   dimensionality(x), windows that move: 249 of 299, a share of 0.833
   dimensionality(x), windows that stay: 250 of 300, a share of 0.833
   coding_precision(x, y), windows that move: 249 of 299, a share of 0.833
   coding_precision(x, y), windows that stay: 250 of 300, a share of 0.833
7. The rows of the two directions of a transfer entropy. The source has the pause, and the target has none.
   history_window=[1, 40], equalize_rows=False: [999, 998] | [921, 920]
   history_window=[1, 40], equalize_rows=True: [920, 920] | [920, 920]
8. The pairs of two channels of samples with one spike train, beside the calls on the two channels, KSG.
   The train has a spike after each sample of the channel 0 above 0.5.
   windows that move: the pairs 0.2079 0.0000 | the calls 0.2079 0.0000
   windows that stay: the pairs 0.4541 0.0205 | the calls 0.4541 0.0205
"""
import warnings

import numpy as np

import neural_mi as nmi

NOISE = np.random.default_rng(0).normal(size=(4000, 2))
PAUSED = np.concatenate([np.arange(500.0), np.arange(700.0, 1200.0)])
NETWORK = dict(model=nmi.Model(hidden_dim=8, n_layers=1), seed=0, device='cpu', show_progress=False)
FITS = dict(embedding_dims=[1], reference_dim=4, n_restarts=1, **NETWORK)
SETTINGS = {'windows that move': True, 'windows that stay': False}


def trains(rates, length=120.0):
    rng = np.random.default_rng(1)
    return [np.sort(rng.uniform(0, length, rng.poisson(rate * length))) for rate in rates]


def signal(n_channels, seed, stamps=PAUSED):
    return nmi.Continuous(np.random.default_rng(seed).normal(size=(len(stamps), n_channels)), timestamps=stamps)


def outcome(call, read, moves=True, **training):
    """What ``read`` gives of the result of ``call``, or the reason of its stop."""
    training = nmi.Training(**{'max_epochs': 2, 'batch_size': 64, 'use_random_window_offset': moves, **training})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return read(call(training))
    except Exception as error:
        return f"{type(error).__name__}: {' '.join(str(error).split())[:150]}"


def share(row):
    return f"{row['n_windows_retained']} of {row['n_windows_built']}, a share of {row['retained_window_fraction']:.3f}"


def windows_of(table):
    return ' | '.join(dict.fromkeys(share(row) for row in table.to_dict('records')))


def item_1():
    print('1. dimensionality(x) on one recording of four spike trains, windows of 0.5 s')
    recordings = {'spike times': dict(), 'counts in bins': dict(bin_size=0.1), 'silent windows kept': dict(drop_empty_windows=False)}
    for name, settings in recordings.items():
        x = nmi.Spikes(trains((0.5, 1.5, 0.7, 1.0)), **settings)
        for split in (dict(n_channel_splits=2), dict(channel_split_method='spatial')):
            for words, moves in SETTINGS.items():
                print(f"   {name}, {split}, {words}:", outcome(
                    lambda training: nmi.dimensionality(x, window_size=0.5, training=training, **split, **FITS),
                    lambda r: 'rows of ' + windows_of(r.repeats), moves))


def item_2():
    print('2. dimensionality(x) on four channels of labels with 2, 5, 3 and 2 categories, windows of 4 labels')
    labels = np.stack([np.random.default_rng(k).integers(0, n, 600) for k, n in enumerate((2, 5, 3, 2))], axis=1)
    for method in ('majority_vote', 'probability', 'full_trajectory'):
        for words, moves in SETTINGS.items():
            print(f"   encoding_method='{method}', {words}:", outcome(
                lambda training: nmi.dimensionality(nmi.Categorical(labels, encoding_method=method), window_size=4,
                                                    channel_split_method='spatial', training=training, **FITS),
                lambda r: 'rows of ' + windows_of(r.repeats), moves))


def item_3():
    print("3. The lagged split on white noise in windows of 4 samples. The windows share 4 - temporal_lag samples.")
    for lag in (1, 2, 4):
        for words, moves in SETTINGS.items():
            print(f"   temporal_lag={lag}, {words}:", outcome(
                lambda training: nmi.dimensionality(
                    NOISE[:, :1], window_size=4, channel_split_method='lagged', temporal_lag=lag, embedding_dims=[2],
                    reference_dim=4, n_restarts=1, training=training, model=nmi.Model(hidden_dim=32, n_layers=1),
                    seed=0, device='cpu', show_progress=False),
                lambda r: f"{r.repeats['train_mi_raw'].max():.3f} bits", moves, max_epochs=25, batch_size=128,
                learning_rate=5e-3))
    x = nmi.Spikes(trains((4.0, 2.0)))
    for words, moves in SETTINGS.items():
        print(f"   spike times, {words}:", outcome(
            lambda training: nmi.dimensionality(x, window_size=0.5, channel_split_method='lagged', training=training,
                                                **FITS), lambda r: 'runs', moves))


def item_4():
    print('4. first_side_channels on four neurons. nmi.Spikes(drop_bursty_neurons=True) leaves out the neuron 1.')
    quiet = trains((3.0, 5.0, 4.0))
    burst = np.sort(np.concatenate([trains((1.0,))[0], 50.0 + 0.2 * np.random.default_rng(2).random(200)]))
    x = [quiet[0], burst, *quiet[1:]]

    def first_values(r):
        return ' '.join(f"{value:.6f}" for value in r.repeats['train_mi_raw'])
    for named, without in (([0, 2], [0, 1]), ([3], [2])):
        for words, moves in SETTINGS.items():
            for recording, bursty, side in ((x, True, named), (quiet, False, without)):
                print(f"   {'four' if bursty else 'the three other'} neurons, first_side_channels={side}, {words}:", outcome(
                    lambda training: nmi.dimensionality(nmi.Spikes(recording, drop_bursty_neurons=bursty), window_size=0.5,
                                                        first_side_channels=side, training=training, **FITS),
                    first_values, moves))


def item_5():
    print('5. The windows of each value of a list. The recording has a pause of 200 steps after 500 of its 1200 steps.')
    calls = {
        'mi, window_size=[1, 40], KSG': lambda training, **own: nmi.mi(
            signal(1, 1), signal(1, 2), window_size=[1, 40], estimator=nmi.Estimator('ksg'), seed=0,
            show_progress=False, **own),
        'mi, window_size=[4, 40], a network': lambda training, **own: nmi.mi(
            signal(1, 1), signal(1, 2), window_size=[4, 40], training=training, **NETWORK, **own),
        'active_information_storage, history_window=[1, 40], KSG': lambda training, **own: nmi.active_information_storage(
            signal(1, 1), history_window=[1, 40], estimator=nmi.Estimator('ksg'), seed=0, show_progress=False, **own)}
    for name, call in calls.items():
        for equalize in (False, True):
            print(f"   {name}, equalize_rows={equalize}:", outcome(
                lambda training: call(training, equalize_rows=equalize), lambda r: windows_of(r.repeats)))


def item_6():
    print('6. The windows that a result reports, in windows of 4 steps on the recording of item 5')
    three, one = signal(3, 1), signal(1, 2)
    calls = {'mi(x, y)': lambda t: nmi.mi(three, one, window_size=4, training=t, **NETWORK),
             'mi(x, y, pairwise=True)': lambda t: nmi.mi(three, one, pairwise=True, window_size=4, training=t, **NETWORK),
             'dimensionality(x)': lambda t: nmi.dimensionality(three, window_size=4, training=t, **FITS),
             'coding_precision(x, y)': lambda t: nmi.coding_precision(three, one, window_size=4, corruption_levels=[0.1],
                                                                      training=t, **NETWORK)}
    for name, call in calls.items():
        for words, moves in SETTINGS.items():
            print(f"   {name}, {words}:", outcome(call, lambda r: windows_of(r.repeats) if 'n_windows_built' in r.repeats
                                                  else 'no count', moves))


def item_7():
    print('7. The rows of the two directions of a transfer entropy. The source has the pause, and the target has none.')
    for equalize in (False, True):
        print(f"   history_window=[1, 40], equalize_rows={equalize}:", outcome(
            lambda training: nmi.transfer_entropy(source=signal(1, 1), target=signal(1, 2, np.arange(1200.0)), seed=0,
                                                  history_window=[1, 40], both_directions=True, equalize_rows=equalize,
                                                  estimator=nmi.Estimator('ksg'), show_progress=False),
            lambda r: ' | '.join(str(entry['trainings']['train_eval_rows'].tolist()[::2]) for entry in r.details.values())))


def item_8():
    print('8. The pairs of two channels of samples with one spike train, beside the calls on the two channels, KSG.')
    print('   The train has a spike after each sample of the channel 0 above 0.5.')
    values = np.random.default_rng(0).normal(size=(600, 2))
    train = [np.flatnonzero(values[:, 0] > 0.5) / 5.0 + 0.05]

    def call(channels, moves, **own):
        return outcome(lambda training: nmi.mi(
            nmi.Continuous(values[:, channels], sample_rate=5.0), nmi.Spikes(train), window_size=0.8, seed=0,
            estimator=nmi.Estimator('ksg'), training=training, show_progress=False, **own),
            lambda r: ' '.join(f"{value:.4f}" for value in r.repeats['estimate']), moves)
    for words, moves in SETTINGS.items():
        print(f"   {words}: the pairs {call([0, 1], moves, pairwise=True)} | the calls {call([0], moves)} {call([1], moves)}")


if __name__ == '__main__':
    nmi.logger.setLevel('ERROR')
    for item in (item_1, item_2, item_3, item_4, item_5, item_6, item_7, item_8):
        item()
