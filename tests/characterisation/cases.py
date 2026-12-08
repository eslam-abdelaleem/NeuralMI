"""The calls of the characterisation snapshot.

Each case calls the library once on small synthetic data, with a fixed seed, on the CPU and with a few
epochs. It returns the result. `record.py` stores the numbers of every case in `snapshot.json`.
`tests/test_characterisation.py` runs every case again and compares its numbers with that file. A step
that only moves or merges code must leave the numbers of every case as they are.

The cases cover the paths that the plan of Part 2 touches: the ten modes, the twelve named functions,
the three estimators, every form of data, the shift of windows, a grid, the rigorous correction, the
permutation test, the decoder, the returned embeddings and a pool of two workers. The first 49 cases are
the calls that guarded the steps of Part 1 (`plan/part2/numbers_guard.py`).

Every case draws its data again from its own generator, so its numbers do not depend on the cases that
ran before it in the same process.
"""
from types import SimpleNamespace

import numpy as np

import neural_mi as nmi
from neural_mi import (Conditional, Dimensionality, Interaction, Lag, Model, Output, Pairwise, Precision,
                       Processing, Rigorous, Split, Training, Transfer)

CASES = {}


def case(function):
    """Register `function` as a case under its own name."""
    CASES[function.__name__] = function
    return function


def _data():
    """Draw the signals of the cases. X has 900 rows of three Gaussian channels. Y is a noisy copy of two
    of them. W shares a part of the same two channels. The labels are read from X. Each side also has
    three spike trains and a set of small images."""
    rng = np.random.default_rng(7)
    n = 900
    x = rng.standard_normal((n, 3)).astype('float32')
    y = (x[:, :2] + 0.6 * rng.standard_normal((n, 2))).astype('float32')
    w = (0.5 * x[:, :2] + rng.standard_normal((n, 2))).astype('float32')
    labels = ((x[:, 0] > 0).astype(int) + (x[:, 1] > 0.5).astype(int)).reshape(-1, 1)
    spikes_x = [np.sort(rng.uniform(0, 300, 900)) for _ in range(3)]
    spikes_y = [np.sort(np.clip(s + 0.2 * rng.standard_normal(len(s)), 0, 300)) for s in spikes_x]
    images = rng.standard_normal((300, 1, 6, 6)).astype('float32')
    images_y = images + 0.5 * rng.standard_normal(images.shape).astype('float32')
    return SimpleNamespace(x=x, y=y, w=w, labels=labels, spikes_x=spikes_x, spikes_y=spikes_y,
                           images=images, images_y=images_y)


def _model(**more):
    return Model(embedding_dim=4, hidden_dim=16, **more)


def _training(**more):
    return Training(n_epochs=3, batch_size=64, **more)


def _fast(**more):
    """The settings of a case that trains networks: a small network, three epochs, seed 0 and the CPU."""
    settings = dict(model=_model(), training=_training(), seed=0, verbose=False, show_progress=False,
                    device='cpu')
    settings.update(more)
    return settings


def _ksg(**more):
    return dict(estimator=nmi.Estimator(name='ksg'), seed=0, verbose=False, show_progress=False, **more)


def _windows(size, **more):
    return Processing(x='continuous', x_params={'window_size': size, **more})


def _spike_times():
    return Processing(x='spike', x_params={'window_size': 2.0, 'max_spikes_per_window': 12})


def _spike_bins():
    return Processing(x='spike', x_params={'window_size': 2.0, 'bin_size': 0.25})


def _ladder(**more):
    return dict(gamma_range=range(1, 4), min_gamma_points=2, **more)


# One estimate: the forms of data, the networks, the estimators and the outputs.

@case
def estimate_rows():
    d = _data()
    return nmi.run(d.x, d.y, **_fast())


@case
def estimate_infonce():
    d = _data()
    return nmi.run(d.x, d.y, estimator=nmi.Estimator(name='infonce'), **_fast())


@case
def estimate_smile():
    d = _data()
    return nmi.run(d.x, d.y, estimator=nmi.Estimator(name='smile'), **_fast())


@case
def estimate_windows():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(8), **_fast())


@case
def estimate_windows_with_step():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(8, step_size=4), **_fast())


@case
def estimate_shifting_windows():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(8), **_fast(training=_training(shift_windows=True)))


@case
def estimate_late_y_stream():
    """Y is recorded on its own clock and starts 50.5 samples after X, so the rows come from one grid in
    time that starts where Y starts."""
    d = _data()
    t = np.arange(len(d.x), dtype=float)
    processing = Processing(x='continuous', x_params={'window_size': 8},
                            y='continuous', y_params={'window_size': 8},
                            x_time=t, y_time=t + 50.5)
    return nmi.run(d.x, d.y, processing=processing, **_fast())


@case
def estimate_gru_on_windows():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(8), **_fast(model=_model(embedding_model='gru')))


@case
def estimate_cnn_on_windows():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(8), **_fast(model=_model(embedding_model='cnn')))


@case
def estimate_hybrid_critic():
    d = _data()
    return nmi.run(d.x, d.y, **_fast(model=_model(critic_type='hybrid')))


@case
def estimate_concat_critic():
    d = _data()
    return nmi.run(d.x, d.y, **_fast(model=_model(critic_type='concat')))


@case
def estimate_variational():
    d = _data()
    return nmi.run(d.x, d.y, **_fast(model=_model(use_variational=True)))


@case
def estimate_decoder():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(8), **_fast(model=_model(use_decoder=True)))


@case
def estimate_spike_times_deepsets():
    d = _data()
    return nmi.run(d.spikes_x, d.spikes_y, processing=_spike_times(),
                   **_fast(model=_model(embedding_model='deepsets')))


@case
def estimate_spike_times_shifting():
    d = _data()
    return nmi.run(d.spikes_x, d.spikes_y, processing=_spike_times(),
                   **_fast(model=_model(embedding_model='deepsets'), training=_training(shift_windows=True)))


@case
def estimate_binned_spikes():
    d = _data()
    return nmi.run(d.spikes_x, d.spikes_y, processing=_spike_bins(), **_fast())


@case
def estimate_binned_spikes_shifting():
    d = _data()
    return nmi.run(d.spikes_x, d.spikes_y, processing=_spike_bins(),
                   **_fast(training=_training(shift_windows=True)))


@case
def estimate_categorical_y():
    d = _data()
    processing = Processing(x='continuous', x_params={'window_size': 4},
                            y='categorical', y_params={'window_size': 4})
    return nmi.run(d.x, d.labels, processing=processing, **_fast())


@case
def estimate_spikes_x_continuous_y():
    d = _data()
    processing = Processing(x='spike', x_params={'window_size': 2.0, 'bin_size': 0.5},
                            y='continuous', y_params={'window_size': 2.0, 'sample_rate': 2.0})
    return nmi.run(d.spikes_x, d.y[:600], processing=processing, **_fast())


@case
def estimate_images_cnn2d():
    d = _data()
    return nmi.run(d.images, d.images_y, **_fast(model=Model(embedding_dim=4, hidden_dim=8, embedding_model='cnn2d')))


@case
def estimate_random_split():
    d = _data()
    return nmi.run(d.x, d.y, split=Split(mode='random'), **_fast())


@case
def estimate_embeddings_returned():
    d = _data()
    return nmi.run(d.x, d.y, output=Output(return_embeddings=True), **_fast())


@case
def estimate_embeddings_tracked():
    d = _data()
    return nmi.run(d.x, d.y, output=Output(track_embeddings=32), **_fast())


@case
def estimate_permutation_test():
    d = _data()
    return nmi.run(d.x, d.y, permutation=nmi.Permutation(n_permutations=3, warn_permutations_below=3), **_fast())


@case
def estimate_permutation_test_on_windows():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(8),
                   permutation=nmi.Permutation(n_permutations=3, warn_permutations_below=3), **_fast())


# A grid over settings.

@case
def sweep_repeats():
    d = _data()
    return nmi.run(d.x, d.y, sweep_grid={'run_id': [0, 1, 2]}, **_fast())


@case
def sweep_window_sizes():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(4), sweep_grid={'window_size': [4, 8]}, **_fast())


@case
def sweep_two_workers():
    d = _data()
    return nmi.run(d.x, d.y, sweep_grid={'embedding_dim': [2, 4]}, n_workers=2, **_fast())


# The analyses.

@case
def lag():
    d = _data()
    return nmi.run(d.x, d.y, mode='lag', lag=Lag(lag_range=range(-2, 3)), **_fast())


@case
def lag_windows():
    d = _data()
    return nmi.run(d.x, d.y, mode='lag', lag=Lag(lag_range=range(-2, 3)), processing=_windows(4), **_fast())


@case
def lag_spike_streams():
    d = _data()
    return nmi.run(d.spikes_x, d.spikes_y, mode='lag', lag=Lag(lag_range=[-0.5, 0.0, 0.5]),
                   processing=_spike_bins(), **_fast())


@case
def pairwise():
    d = _data()
    return nmi.run(d.x, mode='pairwise', **_fast())


@case
def pairwise_x_and_y():
    d = _data()
    return nmi.run(d.x, d.y, mode='pairwise', pairwise=Pairwise(), **_fast())


@case
def dimensionality():
    d = _data()
    return nmi.run(d.x, mode='dimensionality', dimensionality=Dimensionality(embedding_dims=[1, 2]), **_fast())


@case
def precision():
    d = _data()
    return nmi.run(d.x, d.y, mode='precision', precision=Precision(tau_grid=[0.0, 0.5, 1.0]), **_fast())


@case
def precision_grid():
    """One baseline network for each configuration of the grid."""
    d = _data()
    return nmi.run(d.x, d.y, mode='precision', precision=Precision(tau_grid=[0.0, 0.5]),
                   sweep_grid={'embedding_dim': [4, 8]}, **_fast())


# The quantities that are a difference of terms.

@case
def conditional():
    d = _data()
    return nmi.run(d.x, d.y, mode='conditional', conditional=Conditional(w_data=d.w), **_fast())


@case
def conditional_windows():
    d = _data()
    return nmi.run(d.x, d.y, mode='conditional', conditional=Conditional(w_data=d.w), processing=_windows(4),
                   **_fast())


@case
def interaction():
    d = _data()
    return nmi.run(d.x, d.y, mode='interaction', interaction=Interaction(w_data=d.w), **_fast())


@case
def transfer():
    d = _data()
    return nmi.run(d.x, d.y, mode='transfer', transfer=Transfer(history_window=3), **_fast())


@case
def transfer_both_directions_and_w():
    d = _data()
    return nmi.run(d.x, d.y, mode='transfer',
                   transfer=Transfer(history_window=3, bidirectional=True, w_data=d.w, stride=2), **_fast())


# The rigorous correction.

@case
def rigorous():
    d = _data()
    return nmi.run(d.x, d.y, rigorous=Rigorous(**_ladder()), **_fast())


@case
def rigorous_windows():
    d = _data()
    return nmi.run(d.x, d.y, processing=_windows(4), rigorous=Rigorous(**_ladder()), **_fast())


@case
def conditional_rigorous():
    d = _data()
    return nmi.run(d.x, d.y, mode='conditional', conditional=Conditional(w_data=d.w), rigorous=Rigorous(**_ladder()),
                   **_fast())


@case
def transfer_rigorous():
    d = _data()
    return nmi.run(d.x, d.y, mode='transfer', transfer=Transfer(history_window=3), rigorous=Rigorous(**_ladder()),
                   **_fast())


@case
def lag_conditional():
    """A lag of conditional MI moves X against Y and W."""
    d = _data()
    return nmi.run({'x': d.x, 'y': d.y, 'w': d.w}, mode='lag', _quantity='conditional', lag=Lag(lag_range=[0, 1]),
                   **_fast())


@case
def pairwise_conditional():
    """Each pair of channels of conditional MI keeps W whole."""
    d = _data()
    return nmi.run({'x': d.x, 'w': d.w}, mode='pairwise', _quantity='conditional', pairwise=Pairwise(pairs=[(0, 1)]),
                   **_fast())


@case
def lag_rigorous():
    """Each lag has a ladder of its own."""
    d = _data()
    return nmi.run(d.x, d.y, mode='lag', lag=Lag(lag_range=[0, 1]), rigorous=Rigorous(**_ladder()), **_fast())


@case
def pairwise_rigorous():
    """Each pair has a ladder of its own."""
    d = _data()
    return nmi.run(d.x, mode='pairwise', pairwise=Pairwise(pairs=[(0, 1)]), rigorous=Rigorous(**_ladder()),
                   **_fast())


# KSG trains no network.

@case
def ksg_estimate():
    d = _data()
    return nmi.run(d.x[:, :1], d.y[:, :1], **_ksg())


@case
def ksg_conditional():
    d = _data()
    return nmi.run(d.x[:, :1], d.y[:, :1], mode='conditional', conditional=Conditional(w_data=d.w[:, :1]), **_ksg())


@case
def ksg_transfer():
    d = _data()
    return nmi.run(d.x[:, :1], d.y[:, :1], mode='transfer', transfer=Transfer(history_window=2), **_ksg())


# The named functions.

@case
def named_active_information_storage_list_of_k():
    """A list for the function's own window runs the function once for each value."""
    d = _data()
    return nmi.active_information_storage(d.x[:, :1], k=[1, 2], **_fast())


@case
def named_predictive_information():
    d = _data()
    return nmi.predictive_information(d.x[:, :1], k=2, **_fast())


@case
def named_instantaneous_mi():
    d = _data()
    return nmi.instantaneous_mi(d.x, d.y, **_fast())


@case
def named_cross_predictive_information():
    d = _data()
    return nmi.cross_predictive_information(source=d.x, target=d.y, k=2, **_fast())


@case
def named_block_mi():
    d = _data()
    return nmi.block_mi(d.x, d.y, window_size=4, **_fast())


@case
def named_transfer_entropy():
    d = _data()
    return nmi.transfer_entropy(source=d.x, target=d.y, history_window=3, **_fast())


@case
def named_transfer_entropy_rigorous():
    d = _data()
    return nmi.transfer_entropy(source=d.x, target=d.y, history_window=2, rigorous=Rigorous(**_ladder()),
                                **_fast())


@case
def named_conditional_transfer_entropy():
    d = _data()
    return nmi.conditional_transfer_entropy(source=d.x, target=d.y, given=d.w, history_window=2, **_fast())


@case
def named_interaction_information():
    d = _data()
    return nmi.interaction_information(d.x, d.y, d.w, **_fast())


@case
def named_mi_rate():
    d = _data()
    return nmi.mi_rate(d.x[:, :1], d.y[:, :1], h=2, half_width=1, **_ksg())


@case
def named_instantaneous_exchange():
    d = _data()
    return nmi.instantaneous_exchange(d.x, d.y, k=2, **_fast())


@case
def named_directed_information_rate():
    d = _data()
    return nmi.directed_information_rate(source=d.x, target=d.y, k=2, **_fast())


@case
def named_offset_quantity():
    """The information that X now and one step back share with Y now, from a spec of offsets."""
    d = _data()
    spec = {'A': [('x', -1), ('x', 0)], 'B': [('y', 0)]}
    return nmi.offset_quantity({'x': d.x, 'y': d.y}, spec, **_fast())
