"""Every behaviour that the audit of 10 Dec 2026 reports, as a call that shows it (plan/part2/6_audit_fixes.md).

Each case prints one line: the step of the audit that it belongs to, what was called and what came out. A run before a
fix and a run after it show what the fix changed. No case asserts anything, so the script runs to its end on every
state of the library. Run it from the root of the repository:

    python plan/part2/established/audit_reproductions.py 2>/dev/null

It takes about 25 seconds on the CPU.

Step F-24 changed two lines on 14 Dec 2026. The line of F-14 about the log of a lag reads the line that says what a
lag pairs ("At lag=..."). The line of F-24 with a pause passes lag=[0, 0.03], because a lag on time stamps is in the
unit of the stamps since that step. The output below shows the call of 10 Dec 2026 with lag=[0, 3].

Step F-26 changed four lines and added seven on 14 Dec 2026. The line of F-26 on the default split shows the line of
the log that gives the rows that the gaps of the split leave out. The three lines of item 8 show the config_id of each
row. The seven lines after it show what a call says about
the samples outside the stretch that every signal covers, about two plain arrays of different length with a window and
in a quantity over time, about the spikes after the duration of a record, about the spikes beyond the cap of the slots
and about the rows that equalize_rows keeps, and the windows of create_dataset against a default call.

Result on 10 Dec 2026 at commit f2a49a2 (Apple M3 Pro, CPU, the versions of plan/part2/constraints.txt):

F-02 | transfer_entropy(x, history_window=2, pairwise=True, rigorous=Rigorous(n_chunks=[1, 2, 3]), estimator=Estimator('ksg')).plot() | KeyError: 'channel_x'
F-02 | the same call of mi(...).plot() | drawn
F-02 | transfer_entropy(x, history_window=2, pairwise=[(0, 1)]).animate(channel_x=0, channel_y=1) | ValueError: channel_x, channel_y does not pick a network of this result. Its networks are picked by channel_source, channel_target, repeat_id.
F-03 | mi(x, y, rigorous=Rigorous(n_chunks=[1, 2, 3]), output=Output(units='bits')) | ceiling of the network at gamma 1 = 10.2348, details[0]['per_gamma_ceiling_mi'][0][1] = 14.7657, ratio = 1.4427
F-03 | mi(x, y, rigorous=Rigorous(n_chunks=[1, 2, 3]), output=Output(units='nats')) | ceiling of the network at gamma 1 = 7.0942, details[0]['per_gamma_ceiling_mi'][0][1] = 7.0942, ratio = 1.0000
F-04 | conditional_mi(x, y, given=w, rigorous=Rigorous(n_chunks=[1, 2, 3])) | per_gamma_ceiling_mi = {0: {}}, per_gamma_saturation = {0: {}}
F-05 | mi(x, y, sweep_grid={'processor_type_x': ['spike']}) | ran, 1 rows, estimates [0.0002]
F-05 | mi(x, y, sweep_grid={'x_time': [None]}) | ran, 1 rows, estimates [0.0002]
F-05 | mi(x, y, sweep_grid={'gamma': [1, 2]}) | ran, 2 rows, estimates [0.0002, 0.0002]
F-05 | mi(x, y, sweep_grid={'random_seed': [1, 2]}) | ran, 2 rows, estimates [0.0001, 0.0002]
F-05 | mi(x, y, sweep_grid={'verbose': [True, False]}) | ran, 2 rows, estimates [0.0002, 0.0002]
F-05 | mi(x, y, sweep_grid={'device': ['cpu']}) | ran, 1 rows, estimates [0.0002]
F-05 | mi(x, y, sweep_grid={'n_workers': [1]}) | TypeError: sweep_grid of mi() takes no key `n_workers`. It is an argument of every function.
F-05 | mi(x, y, window_size=5, sweep_grid={'processor_params_x': [{}]}) | KeyError: ((('gap_factor', 1.5), ('interpolation_method', None), ('sample_rate', None), ('step_fraction', None
F-05 | Continuous(x, time=t) | TypeError: nmi.Continuous() has no setting `time`. Did you mean `y_time`? It is a key of sweep_grid, as in sweep_grid={'y_time': [...]}.
F-05 | Continuous(x, x_time=t) | TypeError: nmi.Continuous() has no setting `x_time`. It is a key of sweep_grid, as in sweep_grid={'x_time': [...]}.
F-05 | mi(x, y, window_size=[2, 4]).settings | keys that a plain call does not record: ['processor_params_x', 'processor_params_y', 'window_size']
F-05 | mi(x, y).settings['base_params'] | 112 keys, with an underscore: ['_scaled_streams']
F-05 | transfer_entropy(source=Spikes(a, bin_size=0.1, burst_factor=3.0), target=Spikes(b, bin_size=0.1), history_window=2) | 'Settings of nmi.Spikes() given but not used: burst_factor' was raised 2 times in this call and shown once.
F-05 | mi(Spikes(a, bin_size=0.1, burst_factor=3.0), Spikes(b, bin_size=0.1), window_size=1.0) | the warning about burst_factor is raised once
F-05 | conditional_mi of three Spikes(..., bin_size=0.01), Model(use_input_scaling=False) | The rows of the spike signal x ... They hold spike counts per bin, divided by the bin width whe
F-05 | conditional_mi of three Spikes(..., bin_size=0.01), Model(use_input_scaling=False) | The rows of the spike signal w ... They hold spike times within each window, in the stream's ti
F-05 | conditional_mi of three Spikes(..., bin_size=0.01), Model(use_input_scaling=False) | The rows of the spike signal y ... They hold spike counts per bin, divided by the bin width whe
F-08 | conditional_mi(...) | settings['quantity'] = 'conditional_mi', view['quantity']['name'] = 'conditional', repr = Results(conditional_mi(), symbol='I(X;Y|W)', estimate=0.8646, datafram, 'n_samples' in details[0]: False
F-08 | interaction_information(...) | settings['quantity'] = 'interaction_information', view['quantity']['name'] = 'interaction', repr = Results(interaction_information(), symbol='II', estimate=0.0882, dataf, 'n_samples' in details[0]: False
F-08 | conditional_transfer_entropy(...) | settings['quantity'] = 'conditional_transfer_entropy', view['quantity']['name'] = 'transfer_entropy', repr = Results(conditional_transfer_entropy(), symbol='TE(source→target)', es, 'n_samples' in details[0]: True
F-08 | transfer_entropy(...) | settings['quantity'] = 'transfer_entropy', view['quantity']['name'] = 'transfer_entropy', repr = Results(transfer_entropy(), symbol='TE(source→target)', estimate=0.003, 'n_samples' in details[0]: True
F-08 | conditional_transfer_entropy(source=x, target=y, given=w, history_window=0) | ValueError: history_window must be >= 1 for transfer_entropy(), got 0.
F-12 | mi(x, y, permutation=Permutation(n_permutations=10)) | warns about the smallest p-value: True
F-12 | mi(x, y, permutation=Permutation(n_permutations=50)) | warns about the smallest p-value: False
F-12 | mi(x, y).repeats.columns | 'train_mi_history' is a column: False, 'test_mi_history': True
F-12 | hasattr(result, 'params') | False
F-12 | extract_embeddings(path, x, y) on the arrays of a call with window_size=3 | RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (300x2 and 6x8)
F-12 | hasattr(nmi.estimators, '__all__') | False
F-15 | from neural_mi.parallel import dispatch_tasks | AttributeError: module 'neural_mi.parallel' has no attribute 'dispatch_tasks'
F-14 | mi(x, y, w) | TypeError: too many positional arguments
F-14 | conditional_mi(x, y) | TypeError: missing a required keyword-only argument: 'given'
F-14 | interaction_information(x, y) | TypeError: missing a required argument: 'w'
F-14 | coding_precision(x, y) | TypeError: missing a required argument: 'corruption_levels'
F-14 | coding_precision(x, y, corruption_levels=[0.0, 0.5], rigorous=True) | TypeError: coding_precision() takes no `rigorous`. It is an argument of every other function but dimensionality().
F-14 | mi(x, y, training=Training(max_epochs=0)) | ValueError: Parameter 'max_epochs' must be >= 1.
F-14 | mi(x, y, training=Training(learning_rate='fast')) | TypeError: Parameter 'learning_rate' must be of type <class 'float'>, got <class 'str'>.
F-14 | mi(x, y, model=Model(critic='sep')) | ValueError: Parameter 'critic' has invalid value 'sep'. Allowed: ['separable', 'hybrid', 'concat']
F-14 | mi(x, y, model=Model(encoder='mpl')) | ValueError: encoder='mpl' is no encoder. The encoders of the library are 'mlp', 'cnn', 'cnn2d', 'gru', 'lstm', 'tcn', 'transformer', 'lru', 'deepsets'. Every classification network of torchvision is accepted as well. torchvision.models.list_models(module=torchvision.models) lists their names. A class of your own goes in custom_e
F-14 | mi(x, y, evaluation=Evaluation(epoch_selection_method='foo')) | ValueError: epoch_selection_method='foo' is not a recognised value. Use one of ('plateau_start', 'peak').
F-14 | mi(x, y, preprocessing=Preprocessing(channel_transform='foo')) | ValueError: Preprocessing(channel_transform='foo') is not a channel transform. Use one of ['copula', 'pca', 'std', 'zca'], or a Transform of your own.
F-14 | coding_precision(x, y, corruption_levels=[0.0, 0.5, 3.0], verbose=True), log lines of the procedure | ['Initializing Precision Analysis...', 'Training baseline model at maximum precision...', 'Baseline MI established: 0.000 nats', "Starting precision sweep using 'rounding' on target 'x'...", 'Precision Threshold (90%) estimated at tau = None']
F-14 | mi(Spikes(a), Continuous(b), window_size=2.0, lag=1, verbose=True), log lines about the lag | ['Lag units: samples (no sample_rate provided).', "Mixed-modality lag with X 'spike' and Y 'continuous'. X's spike times are shifted by +1s and the other streams stay at their original times."]
F-14 | the same call | warns that the unit of the lag is ambiguous: False
F-19 | mi(x, y, lag=0, estimator=Estimator('ksg')) | estimate = -0.082799, warnings about the lag: 0
F-19 | mi(x, y, lag=0.5, estimator=Estimator('ksg')) | estimate = -0.082799, warnings about the lag: 0
F-19 | mi(x, y, lag=1, estimator=Estimator('ksg')) | estimate = 3.142646, warnings about the lag: 0
F-19 | mi(x, y, lag=1.5, estimator=Estimator('ksg')) | estimate = 3.142646, warnings about the lag: 0
F-20 | mi(x, y, model=Model(dropout=-0.5)) | ValueError: Parameter 'dropout' must be >= 0.0.
F-20 | mi(x, y, sweep_grid={'dropout': [-0.5, 0.1]}) | ran, estimates [0.0039, 0.0037]
F-20 | mi(x, y, sweep_grid={'max_epochs': [-1, 2]}) | ran, estimates [None, 0.0039]
F-20 | mi(x, y, sweep_grid={'learning_rate': ['a']}) | TypeError: '<=' not supported between instances of 'float' and 'str'
F-20 | create_dataset(Spikes(a, burst_factor=-3.0, drop_bursty_neurons=True), Spikes(b), window_size=1.0) | ValueError: attempt to get argmax of an empty sequence
F-20 | mi(x, y, n_workers=0) | ran
F-20 | mi(x, y, seed='a') | TypeError: Cannot cast scalar from dtype('<U1') to dtype('int64') according to the rule 'safe'
F-20 | mi(x, y, device='tpu') | RuntimeError: Expected one of cpu, cuda, ipu, xpu, mkldnn, opengl, opencl, ideep, hip, ve, fpga, maia, xla, lazy, vulkan, mps, meta, hpu, mtia, privateuseone device type at start of device string: tpu
F-20 | mi(x, y, rigorous=Rigorous(n_chunks='a')) | TypeError: unsupported operand type(s) for +: 'int' and 'str'
F-20 | mi(x, y, split=Split(train_fraction=2.0)) | ValueError: Negative dimensions are not allowed
F-20 | mi(x, y, training=Training(batch_size=1)) | ValueError: batch_size must be >= 2, got 1.
F-20 | mi(x, y, model=Model(hidden_dim=0)) | RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any value and is ambiguous
F-21 | create_blocked_split of 60 rows that start 5 apart and cover 5 each, gap of 0 rows | largest overlap of a held-out row with a training row = 0. The warning says: ['so a training row and a held-out row can share up to 5 of it. Increase']
F-22 | mi(x, y, verbose=True) | 109 log lines, of which 106 say "Parameter ... not specified"
F-23 | mi(x, y, estimator=Estimator('ksg'), output=Output(return_embeddings=True)) | ran with 0 warnings
F-23 | coding_precision(x, y, corruption_levels=[0.0, 0.5], sweep_grid={'learning_rate': [1e-3, 1e-2]}, n_workers=2) | pools opened: [], warnings that name n_workers: 0
F-23 | mi(x, y, output=Output(save_best_model_path='/nonexistent_dir/x.pt')) | OSError: [Errno 30] Read-only file system: '/nonexistent_dir'
F-23 | conditional_mi(x, y, given=w).animate() | ValueError: This network holds no 'test_mi_history' and has nothing to animate. The history is recorded for every trained network.
F-23 | mi(x_with_one_nan, y) | ran, estimate = None, warns about values that are not finite: True
F-23 | mi(x_with_one_nan, y, window_size=1) | ValueError: x contains NaN values.
F-23 | mi(x, y, window_size=5200, step_size=5000, model=Model(encoder='transformer', hidden_dim=16, embedding_dim=8)) | ValueError: Input sequence length (5200) exceeds the Transformer's max_len (5000). Either reduce window_size or increase max_len in PositionalEncoding.
F-16 | inspect.signature(nmi.extract_embeddings) | (model_path: 'str', x_data, y_data, base_params: 'Optional[Dict[str, Any]]' = None, device: 'Optional[str]' = None) -> 'Tuple[np.ndarray, np.ndarray]'
F-16 | mi(Continuous(x, channel_names=['xa0', 'xa1']), Continuous(y, channel_names=['yb0', 'yb1', 'yb2']), window_size=1, pairwise=True).details[0] | variable_names_x = ['yb0', 'yb1', 'yb2'], variable_names_y = ['xa0', 'xa1']
F-16 | len(nmi.data.build_offset_arrays({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]})) | 4
F-24 | mi(x, y, lag=[2, 2.5, 3, 3.5]) | lag 2: -0.000; lag 2.5: -0.000; lag 3: 1.818; lag 3.5: 1.818
F-24 | mi(Continuous(x, sample_rate=100), Continuous(y, sample_rate=100), window_size=0.01, lag=[0.025, 0.03, 0.034, 0.035]) | lag 0.025: -0.000; lag 0.03: 1.818; lag 0.034: 1.818; lag 0.035: -0.002
F-24 | mi(Continuous(x, timestamps=t), Continuous(y, timestamps=t), window_size=0.01, lag=[0, 0.03, 3]) | lag 0: 0.009; lag 0.03: 0.009; lag 3: 1.818
F-24 | the same call with a pause of 30 s in the timestamps and lag=[0, 3] | ValueError: time_vector length (3000) must match the number of data time points (2997).
F-24 | mi(Continuous(x, sample_rate=100), Continuous(y_at_50_Hz, sample_rate=50), window_size=0.02, lag=[0.03, 0.06]), where Y is X 0.06 s later | lag 0.03: 1.755; lag 0.06: -0.001
F-24 | mi(x, y, lag=5000) on 3000 rows | TypeError: unsupported operand type(s) for /: 'NoneType' and 'int'
F-24 | mi(x, y, lag=[]) | 0.009
F-25 | mi(x, y, window_size=2.5, step_size=0.5).repeats on 300 samples | row_span = 2.5, row_step = 0.5, n_windows_built = 298
F-25 | mi(x, y, window_size=np.int64(2)) | ValueError: window_size in the window of the call for `x` must be a positive number, got np.int64(2).
F-25 | transfer_entropy(source=x, target=y, history_window=2.0) | ValueError: history_window must be a whole number of steps, got 2.0. transfer_entropy() counts its windows in steps of the series.
F-20 | mi(x, y, sweep_grid={'split_method': ['blocked', 'foo']}) | [['blocked', 0.0002], ['foo', 0.0002]]
F-20 | coding_precision(x, y, corruption_levels=[0.0, 3.0], corrupted_signal='x') | [[0.0, 2.23], [3.0, 0.96]]
F-20 | coding_precision(x, y, corruption_levels=[0.0, 3.0], corrupted_signal='foo') | [[0.0, 2.23], [3.0, 2.23]]
F-20 | custom_quantity({'x': x, 'y': y, 'w': w}, {'A': [('x', 0)], 'B': [('y', 0)], 'C': [('w', 0)]}) | 0.865
F-20 | custom_quantity({'x': x, 'y': y, 'w': w}, {'A': [('x', 0)], 'B': [('y', 0)], 'c': [('w', 0)]}) | 1.089
F-20 | custom_quantity({'x': x, 'y': y, 'w': w}, {'A': [('x', 0)], 'B': [('y', 0)]}) | 1.089
F-20 | mi(x, y, rigorous=Rigorous(n_chunks=[1, 2.5, 3])) | 1.181
F-26 | mi(x, y, verbose=True) on 300 rows with the default split | rows of the training: 244, held-out rows: 30. The log says: ['Data check: 300 samples reach the estimator, 30 of them held out, fewer than one training batch']
F-26 | mi(x, y, window_size=10, step_size=10, estimator=Estimator('ksg')) | estimate = 1.2971, windows = 39, the call says that the setting has no effect: False
F-26 | the same call with training=Training(use_random_window_offset=False) | estimate = 1.3577, windows = 40, the call says that the setting has no effect: True
F-26 | mi(x, y, estimator=Estimator('ksg')) on three channels | 2.534
F-26 | the same call with one NaN value in channel 1 of x | 1.900
F-26 | the same call without channel 1 of x | 1.900
F-27 | the seed of a call | argument of mi(): ['seed'], key of result.settings: ['random_seed'], sweep_grid={'seed': [1, 2]}: TypeError: sweep_grid of mi() takes no key `seed`. It is an , sweep_grid={'random_seed': [1, 2]}: ran
F-30 | transfer_entropy(x, history_window=1, pairwise=[(0, 1)], permutation=Permutation(n_permutations=19)), where channel 0 drives channel 1 | estimate = 0.442, p_value = 0.30
F-30 | the same two channels as two signals, transfer_entropy(source=x0, target=x1, history_window=1, permutation=...) | estimate = 0.442, p_value = 0.05
F-30 | mi(x, pairwise=[(0, 1)], permutation=Permutation(n_permutations=19)) | ValueError: permutation=True needs a second signal Y, because the null moves X against Y. The pairs of the channels of one recording move together and leave no null to compute.
F-26 | mi(x, y, sweep_grid={'n_neighbors': [3, 3]}) | 1 row(s), n_repeats = [2]
F-26 | mi(x, pairwise=[(0, 1), (0, 1)]) | 1 row(s), n_repeats = [2]
F-26 | mi(x, y, lag=[1, 1]) | 2 row(s), n_repeats = [1, 1]
F-24 | transfer_entropy(source=x, target=y, history_window=1, lag=[0, 2, 3]) on plain arrays | lag 0: 0.000; lag 2: 1.838; lag 3: 0.000
F-24 | transfer_entropy(source=Continuous(x, sample_rate=100), target=Continuous(y, sample_rate=100), history_window=1, lag=[0.02, 2]) | lag 0.02: 1.838; lag 2: 0.000
F-24 | mi(x, y, lag=0.5), without verbose | estimate = 0.009, lines of the log: 0, warnings that name the lag: 0
F-24 | mi(Continuous(x, sample_rate=100), Continuous(y, sample_rate=100), window_size=0.01, lag=0.034), without verbose | estimate = 1.818, lines of the log: 0, warnings that name the lag: 0
F-32 | the starts np.arange(t[3], t[-1], 0.01) of the windows against the stamps t[3:] that they stand for | 2958 of 2997 starts are later than their stamp, by up to 7.1e-15 s
F-32 | create_dataset(Continuous(x, timestamps=t), Categorical(labels, timestamps=t), window_size=0.01) | 3000 of 3000 windows kept. The label of the same sample in 3000 rows, of the next sample in 0 rows
F-32 | the same call with labels that start three samples later, Categorical(labels[3:], timestamps=t[3:]) | 2904 of 2997 windows kept. The label of the same sample in 39 rows, of the next sample in 2865 rows
F-32 | the first call with one pause of 30 s in the stamps of both signals (3000 windows have a sample) | 2543 of 6000 windows kept. The label of the same sample in 2507 rows, of the next sample in 36 rows
F-32 | mi(Continuous(x, timestamps=t), Categorical(sign_of_x, timestamps=t), window_size=0.01) | estimate = 0.95, messages about dropped windows: 0
F-32 | the same call with labels that start three samples later | estimate = -0.02, messages about dropped windows: 0
"""
import io
import logging
import os
import tempfile
import warnings

import matplotlib
matplotlib.use('Agg')
import numpy as np

import neural_mi as nmi
from neural_mi.training.split import create_blocked_split

def main():
    """Every line of the output, in the order of the docstring. The calls stand in a function behind the guard of the
    main module, because one of them passes n_workers=2 and a worker imports this file again."""
    FAST = dict(seed=0, show_progress=False, verbose=False, device='cpu')
    NET = dict(training=nmi.Training(max_epochs=2), model=nmi.Model(embedding_dim=2, hidden_dim=8))
    KSG = dict(estimator=nmi.Estimator('ksg'))


    def observe(fn, log=False):
        """Run ``fn``. Return its value, its error as text, its warnings and, with ``log``, the lines that it logged."""
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        if log:
            nmi.logger.addHandler(handler)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                value, error = fn(), None
            except Exception as exc:
                value, error = None, f"{type(exc).__name__}: {exc}"
        if log:
            nmi.logger.removeHandler(handler)
        return value, error, [str(w.message) for w in caught], stream.getvalue().splitlines()


    def show(step, call, outcome):
        print(f"{step} | {call} | {str(outcome)[:330]}")


    def outcome_of(fn, ran='ran'):
        """What a call does: its error, or ``ran``."""
        value, error, _, _ = observe(fn)
        return (error or ran), value


    def data(seed=0, n=300):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, 2))
        return x, x + rng.normal(size=(n, 2)), rng.normal(size=(n, 2))


    def spike_trains(seed, n=900, stop=60.0):
        rng = np.random.default_rng(seed)
        return [np.sort(rng.uniform(0, stop, n)) for _ in range(2)]


    # ---------------------------------------------------------------------------------------------------------------
    # F-02  The figure of the pairs of a function with a direction
    # ---------------------------------------------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    x3 = rng.normal(size=(600, 3))
    x3[1:, 1] += 0.8 * x3[:-1, 0]
    _, r = outcome_of(lambda: nmi.transfer_entropy(x3, history_window=2, pairwise=True,
                                                   rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **KSG, **FAST))
    show('F-02', "transfer_entropy(x, history_window=2, pairwise=True, rigorous=Rigorous(n_chunks=[1, 2, 3]), estimator=Estimator('ksg')).plot()",
         outcome_of(lambda: r.plot(show=False), 'drawn')[0])
    _, r = outcome_of(lambda: nmi.mi(x3, pairwise=True, rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **KSG, **FAST))
    show('F-02', "the same call of mi(...).plot()", outcome_of(lambda: r.plot(show=False), 'drawn')[0])
    _, r = outcome_of(lambda: nmi.transfer_entropy(x3, history_window=2, pairwise=[(0, 1)], **NET, **FAST))
    show('F-02', "transfer_entropy(x, history_window=2, pairwise=[(0, 1)]).animate(channel_x=0, channel_y=1)",
         outcome_of(lambda: r.animate(show=False, channel_x=0, channel_y=1), 'animated')[0])

    # ---------------------------------------------------------------------------------------------------------------
    # F-03 and F-04  The ceiling of each gamma of a rigorous result
    # ---------------------------------------------------------------------------------------------------------------
    rng = np.random.default_rng(1)
    z = rng.normal(size=(1500, 2))
    xr, yr, wr = z + 0.3 * rng.normal(size=z.shape), z + 0.3 * rng.normal(size=z.shape), rng.normal(size=z.shape)
    fit = dict(training=nmi.Training(max_epochs=15, patience=15), model=nmi.Model(embedding_dim=4, hidden_dim=32),
               rigorous=nmi.Rigorous(n_chunks=[1, 2, 3]), **FAST)
    for units in ('bits', 'nats'):
        _, r = outcome_of(lambda: nmi.mi(xr, yr, output=nmi.Output(units=units), **fit))
        trainings = r.details[0]['trainings']
        network = float(trainings[trainings['n_chunks'] == 1]['train_mi_ceiling'].iloc[0])
        reported = r.details[0]['per_gamma_ceiling_mi'][0][1]
        show('F-03', f"mi(x, y, rigorous=Rigorous(n_chunks=[1, 2, 3]), output=Output(units='{units}'))",
             f"ceiling of the network at gamma 1 = {network:.4f}, details[0]['per_gamma_ceiling_mi'][0][1] = {reported:.4f}, "
             f"ratio = {reported / network:.4f}")
    _, r = outcome_of(lambda: nmi.conditional_mi(xr, yr, given=wr, **fit))
    show('F-04', "conditional_mi(x, y, given=w, rigorous=Rigorous(n_chunks=[1, 2, 3]))",
         f"per_gamma_ceiling_mi = {r.details[0]['per_gamma_ceiling_mi']}, per_gamma_saturation = {r.details[0]['per_gamma_saturation']}")

    # ---------------------------------------------------------------------------------------------------------------
    # F-05  The six keys of the earlier group of the streams
    # ---------------------------------------------------------------------------------------------------------------
    x, y, w = data()
    for key, values in (('processor_type_x', ['spike']), ('x_time', [None]), ('gamma', [1, 2]), ('random_seed', [1, 2]),
                        ('verbose', [True, False]), ('device', ['cpu']), ('n_workers', [1])):
        text, r = outcome_of(lambda: nmi.mi(x, y, sweep_grid={key: values}, **NET, **FAST))
        if r is not None:
            text = f"ran, {len(r.dataframe)} rows, estimates {[round(float(v), 4) for v in r.dataframe['estimate_mean']]}"
        show('F-05', f"mi(x, y, sweep_grid={{'{key}': {values}}})", text)
    show('F-05', "mi(x, y, window_size=5, sweep_grid={'processor_params_x': [{}]})",
         outcome_of(lambda: nmi.mi(x, y, window_size=5, sweep_grid={'processor_params_x': [{}]}, **NET, **FAST))[0][:110])
    t = np.arange(300) / 10.0
    show('F-05', "Continuous(x, time=t)", outcome_of(lambda: nmi.Continuous(x, time=t))[0])
    show('F-05', "Continuous(x, x_time=t)", outcome_of(lambda: nmi.Continuous(x, x_time=t))[0])
    _, r = outcome_of(lambda: nmi.mi(x, y, **NET, **FAST))
    plain = set(r.settings)
    _, r = outcome_of(lambda: nmi.mi(x, y, window_size=[2, 4], **NET, **FAST))
    show('F-05', "mi(x, y, window_size=[2, 4]).settings", f"keys that a plain call does not record: {sorted(set(r.settings) - plain)}")
    _record = nmi.mi(x, y, **NET, **FAST).settings
    _record = _record.get('base_params', _record)
    show('F-05', "mi(x, y).settings['base_params']",
         f"{len(_record)} keys, with an underscore: {sorted(k for k in _record if k.startswith('_'))}")
    record = lambda seed, **more: nmi.Spikes(spike_trains(seed), bin_size=0.1, **more)
    for label, call in (("transfer_entropy(source=Spikes(a, bin_size=0.1, burst_factor=3.0), target=Spikes(b, bin_size=0.1), history_window=2)",
                         lambda: nmi.transfer_entropy(source=record(1, burst_factor=3.0), target=record(2), history_window=2, **NET, **FAST)),
                        ("mi(Spikes(a, bin_size=0.1, burst_factor=3.0), Spikes(b, bin_size=0.1), window_size=1.0)",
                         lambda: nmi.mi(record(1, burst_factor=3.0), record(2), window_size=1.0, **NET, **FAST))):
        _, _, warned, _ = observe(call)
        counted = [m for m in warned if 'not used' in m and 'was raised' in m]
        show('F-05', label, counted[0] if counted else 'the warning about burst_factor is raised once')
    binned = lambda seed: nmi.Spikes(spike_trains(seed), bin_size=0.01, convert_counts_to_rates=True)
    _, _, warned, _ = observe(lambda: nmi.conditional_mi(binned(3), binned(4), given=binned(5), window_size=0.5, training=nmi.Training(max_epochs=2),
                                                         model=nmi.Model(embedding_dim=2, hidden_dim=8, use_input_scaling=False), **FAST))
    for m in warned:
        if 'They hold' in m:
            show('F-05', "conditional_mi of three Spikes(..., bin_size=0.01), Model(use_input_scaling=False)",
                 m.split(' have a typical')[0] + ' ... ' + m[m.index('They hold'):m.index('They hold') + 60])

    # ---------------------------------------------------------------------------------------------------------------
    # F-08  The name of a quantity in the registry and in a result
    # ---------------------------------------------------------------------------------------------------------------
    for name, call in (('conditional_mi', lambda: nmi.conditional_mi(x, y, given=w, **KSG, **FAST)),
                       ('interaction_information', lambda: nmi.interaction_information(x, y, w, **KSG, **FAST)),
                       ('conditional_transfer_entropy', lambda: nmi.conditional_transfer_entropy(source=x, target=y, given=w, history_window=2, **KSG, **FAST)),
                       ('transfer_entropy', lambda: nmi.transfer_entropy(source=x, target=y, history_window=2, **KSG, **FAST))):
        _, r = outcome_of(call)
        show('F-08', f"{name}(...)", f"settings['quantity'] = {r.settings.get('quantity')!r}, view['quantity']['name'] = {r.view['quantity']['name']!r}, "
                                     f"repr = {repr(r)[:70]}, 'n_samples' in details[0]: {'n_samples' in (r.details.get(0) or {})}")
    show('F-08', "conditional_transfer_entropy(source=x, target=y, given=w, history_window=0)",
         outcome_of(lambda: nmi.conditional_transfer_entropy(source=x, target=y, given=w, history_window=0, **KSG, **FAST))[0])

    # ---------------------------------------------------------------------------------------------------------------
    # F-12  Statements of the pages
    # ---------------------------------------------------------------------------------------------------------------
    for n in (10, 50):
        _, _, warned, _ = observe(lambda: nmi.mi(x, y, permutation=nmi.Permutation(n_permutations=n), **KSG, **FAST))
        show('F-12', f"mi(x, y, permutation=Permutation(n_permutations={n}))", f"warns about the smallest p-value: {any('smallest p-value' in m for m in warned)}")
    _, r = outcome_of(lambda: nmi.mi(x, y, **NET, **FAST))
    show('F-12', "mi(x, y).repeats.columns", f"'train_mi_history' is a column: {'train_mi_history' in r.repeats.columns}, 'test_mi_history': {'test_mi_history' in r.repeats.columns}")
    show('F-12', "hasattr(result, 'params')", hasattr(r, 'params'))
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'net.pt')
        outcome_of(lambda: nmi.mi(x, y, window_size=3, output=nmi.Output(save_best_model_path=path), **NET, **FAST))
        show('F-12', "extract_embeddings(path, x, y) on the arrays of a call with window_size=3",
             outcome_of(lambda: nmi.extract_embeddings(path, x, y), 'embedded')[0])
    show('F-12', "hasattr(nmi.estimators, '__all__')", hasattr(nmi.estimators, '__all__'))
    show('F-15', "from neural_mi.parallel import dispatch_tasks", outcome_of(lambda: __import__('neural_mi.parallel', fromlist=['dispatch_tasks']).dispatch_tasks, 'imported')[0])

    # ---------------------------------------------------------------------------------------------------------------
    # F-14  Messages
    # ---------------------------------------------------------------------------------------------------------------
    for label, call in (("mi(x, y, w)", lambda: nmi.mi(x, y, w)), ("conditional_mi(x, y)", lambda: nmi.conditional_mi(x, y)),
                        ("interaction_information(x, y)", lambda: nmi.interaction_information(x, y)),
                        ("coding_precision(x, y)", lambda: nmi.coding_precision(x, y)),
                        ("coding_precision(x, y, corruption_levels=[0.0, 0.5], rigorous=True)",
                         lambda: nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], rigorous=True)),
                        ("mi(x, y, training=Training(max_epochs=0))", lambda: nmi.mi(x, y, training=nmi.Training(max_epochs=0), **FAST)),
                        ("mi(x, y, training=Training(learning_rate='fast'))", lambda: nmi.mi(x, y, training=nmi.Training(learning_rate='fast'), **FAST)),
                        ("mi(x, y, model=Model(critic='sep'))", lambda: nmi.mi(x, y, model=nmi.Model(critic='sep'), **FAST)),
                        ("mi(x, y, model=Model(encoder='mpl'))", lambda: nmi.mi(x, y, model=nmi.Model(encoder='mpl'), **FAST)),
                        ("mi(x, y, evaluation=Evaluation(epoch_selection_method='foo'))",
                         lambda: nmi.mi(x, y, evaluation=nmi.Evaluation(epoch_selection_method='foo'), **NET, **FAST)),
                        ("mi(x, y, preprocessing=Preprocessing(channel_transform='foo'))",
                         lambda: nmi.mi(x, y, preprocessing=nmi.Preprocessing(channel_transform='foo'), **FAST))):
        show('F-14', label, outcome_of(call)[0])
    _, _, _, logged = observe(lambda: nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5, 3.0], training=nmi.Training(max_epochs=3),
                                                           model=nmi.Model(embedding_dim=2, hidden_dim=8), seed=0, show_progress=False,
                                                           verbose=True, device='cpu'), log=True)
    show('F-14', "coding_precision(x, y, corruption_levels=[0.0, 0.5, 3.0], verbose=True), log lines of the procedure",
         [line for line in logged if ('Precision' in line or 'aseline' in line or 'precision sweep' in line
                                      or 'coding_precision():' in line)
          and 'not specified' not in line and 'Data check' not in line][:5])
    _, _, warned, logged = observe(lambda: nmi.mi(nmi.Spikes(spike_trains(6)), nmi.Continuous(np.random.default_rng(7).normal(size=(120, 2))), window_size=2.0, lag=1,
                                                  training=nmi.Training(max_epochs=2), model=nmi.Model(embedding_dim=2, hidden_dim=8),
                                                  seed=0, show_progress=False, verbose=True, device='cpu'), log=True)
    show('F-14', "mi(Spikes(a), Continuous(b), window_size=2.0, lag=1, verbose=True), log lines about the lag",
         [line for line in logged if 'ag units' in line or 'ixed-modality' in line or 'The lag moves' in line
          or line.startswith('At lag=')])
    show('F-14', "the same call", f"warns that the unit of the lag is ambiguous: {any('ambiguous' in m for m in warned)}")

    # ---------------------------------------------------------------------------------------------------------------
    # F-19  A lag that is no whole number of samples
    # ---------------------------------------------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    xl = rng.normal(size=(400, 2))
    yl = np.roll(xl, 1, axis=0) + 0.3 * rng.normal(size=(400, 2))
    for lag in (0, 0.5, 1, 1.5):
        _, error, warned, _ = observe(lambda: nmi.mi(xl, yl, lag=lag, **KSG, **FAST))
        r = nmi.mi(xl, yl, lag=lag, **KSG, **FAST) if error is None else None
        show('F-19', f"mi(x, y, lag={lag}, estimator=Estimator('ksg'))",
             error or f"estimate = {r.estimate:.6f}, warnings about the lag: {len([m for m in warned if 'lag' in m.lower()])}")

    # ---------------------------------------------------------------------------------------------------------------
    # F-20  Values that no check reads
    # ---------------------------------------------------------------------------------------------------------------
    def grid_outcome(grid, **more):
        text, r = outcome_of(lambda: nmi.mi(x, y, sweep_grid=grid, **more, **FAST))
        return text if r is None else f"ran, estimates {[None if v != v else round(float(v), 4) for v in r.dataframe['estimate_mean']]}"


    show('F-20', "mi(x, y, model=Model(dropout=-0.5))", outcome_of(lambda: nmi.mi(x, y, model=nmi.Model(dropout=-0.5), **FAST))[0])
    show('F-20', "mi(x, y, sweep_grid={'dropout': [-0.5, 0.1]})", grid_outcome({'dropout': [-0.5, 0.1]}, training=nmi.Training(max_epochs=2)))
    show('F-20', "mi(x, y, sweep_grid={'max_epochs': [-1, 2]})", grid_outcome({'max_epochs': [-1, 2]}))
    show('F-20', "mi(x, y, sweep_grid={'learning_rate': ['a']})", grid_outcome({'learning_rate': ['a']}, training=nmi.Training(max_epochs=2)))
    for label, call in (("create_dataset(Spikes(a, burst_factor=-3.0, drop_bursty_neurons=True), Spikes(b), window_size=1.0)",
                         lambda: nmi.data.create_dataset(nmi.Spikes(spike_trains(8), burst_factor=-3.0, drop_bursty_neurons=True), nmi.Spikes(spike_trains(9)), window_size=1.0)),
                        ("mi(x, y, n_workers=0)", lambda: nmi.mi(x, y, n_workers=0, **NET, **FAST)),
                        ("mi(x, y, seed='a')", lambda: nmi.mi(x, y, **NET, **{**FAST, 'seed': 'a'})),
                        ("mi(x, y, device='tpu')", lambda: nmi.mi(x, y, **NET, **{**FAST, 'device': 'tpu'})),
                        ("mi(x, y, rigorous=Rigorous(n_chunks='a'))", lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks='a'), **NET, **FAST)),
                        ("mi(x, y, split=Split(train_fraction=2.0))", lambda: nmi.mi(x, y, split=nmi.Split(train_fraction=2.0), **NET, **FAST)),
                        ("mi(x, y, training=Training(batch_size=1))", lambda: nmi.mi(x, y, training=nmi.Training(batch_size=1, max_epochs=2), **FAST)),
                        ("mi(x, y, model=Model(hidden_dim=0))", lambda: nmi.mi(x, y, model=nmi.Model(hidden_dim=0), training=nmi.Training(max_epochs=2), **FAST))):
        show('F-20', label, outcome_of(call)[0])

    # ---------------------------------------------------------------------------------------------------------------
    # F-21  The warning of the blocked split
    # ---------------------------------------------------------------------------------------------------------------
    _, _, warned, _ = observe(lambda: create_blocked_split(60, 0.9, 5, np.random.default_rng(0), gap_fraction=0.5, span=5.0, step=5.0))
    train, test = create_blocked_split(60, 0.9, 5, np.random.default_rng(0), gap_fraction=0.5)
    starts = np.arange(60) * 5.0
    overlap = max(max(0.0, min(starts[i] + 5.0, starts[j] + 5.0) - max(starts[i], starts[j])) for i in test for j in train)
    show('F-21', "create_blocked_split of 60 rows that start 5 apart and cover 5 each, gap of 0 rows",
         f"largest overlap of a held-out row with a training row = {overlap:g}. The warning says: "
         f"{[m[m.index('so a training row'):m.index('so a training row') + 70] for m in warned if 'so a training row' in m]}")

    # ---------------------------------------------------------------------------------------------------------------
    # F-22  The log of a call with verbose=True
    # ---------------------------------------------------------------------------------------------------------------
    _, _, _, logged = observe(lambda: nmi.mi(x, y, training=nmi.Training(max_epochs=2), seed=0, show_progress=False, verbose=True, device='cpu'), log=True)
    show('F-22', "mi(x, y, verbose=True)", f"{len(logged)} log lines, of which "
         f"{sum('not specified' in line or 'is not set, so the call uses its default' in line for line in logged)} give a "
         f"default")

    # ---------------------------------------------------------------------------------------------------------------
    # F-23  Smaller points of the older behaviour
    # ---------------------------------------------------------------------------------------------------------------
    _, error, warned, _ = observe(lambda: nmi.mi(x, y, output=nmi.Output(return_embeddings=True), **KSG, **FAST))
    show('F-23', "mi(x, y, estimator=Estimator('ksg'), output=Output(return_embeddings=True))", error or f"ran with {len(warned)} warnings")
    import neural_mi.analysis.runner as runner_module
    opened, real_pool = [], runner_module.worker_pool
    runner_module.worker_pool = lambda n: (opened.append(n), real_pool(n))[1]
    _, error, warned, _ = observe(lambda: nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], sweep_grid={'learning_rate': [1e-3, 1e-2]}, n_workers=2, **NET, **FAST))
    runner_module.worker_pool = real_pool
    show('F-23', "coding_precision(x, y, corruption_levels=[0.0, 0.5], sweep_grid={'learning_rate': [1e-3, 1e-2]}, n_workers=2)",
         error or f"pools opened: {opened}, warnings that name n_workers: {len([m for m in warned if 'n_workers' in m])}")
    show('F-23', "mi(x, y, output=Output(save_best_model_path='/nonexistent_dir/x.pt'))",
         outcome_of(lambda: nmi.mi(x, y, output=nmi.Output(save_best_model_path='/nonexistent_dir/x.pt'), **NET, **FAST))[0])
    _, r = outcome_of(lambda: nmi.conditional_mi(x, y, given=w, **NET, **FAST))
    show('F-23', "conditional_mi(x, y, given=w).animate()", outcome_of(lambda: r.animate(show=False), 'animated')[0])
    xn = x.copy()
    xn[5, 0] = np.nan
    for label, call in (("mi(x_with_one_nan, y)", lambda: nmi.mi(xn, y, **NET, **FAST)), ("mi(x_with_one_nan, y, window_size=1)", lambda: nmi.mi(xn, y, window_size=1, **NET, **FAST))):
        r, error, warned, _ = observe(call)
        show('F-23', label, error or f"ran, estimate = {r.estimate}, warns about values that are not finite: {any('non-finite' in m for m in warned)}")
    big = np.random.default_rng(0).normal(size=(30000, 2))
    show('F-23', "mi(x, y, window_size=5200, step_size=5000, model=Model(encoder='transformer', hidden_dim=16, embedding_dim=8))",
         outcome_of(lambda: nmi.mi(big, big, window_size=5200, step_size=5000, model=nmi.Model(encoder='transformer', hidden_dim=16, embedding_dim=8),
                                   training=nmi.Training(max_epochs=1), **FAST))[0])

    # ---------------------------------------------------------------------------------------------------------------
    # F-16  Public names with the words of the earlier form
    # ---------------------------------------------------------------------------------------------------------------
    import inspect
    show('F-16', "inspect.signature(nmi.extract_embeddings)", inspect.signature(nmi.extract_embeddings))
    xa, yb = np.random.default_rng(0).normal(size=(400, 2)), np.random.default_rng(1).normal(size=(400, 3))
    _, r = outcome_of(lambda: nmi.mi(nmi.Continuous(xa, channel_names=['xa0', 'xa1']), nmi.Continuous(yb, channel_names=['yb0', 'yb1', 'yb2']),
                                     window_size=1, pairwise=True, **KSG, **FAST))
    show('F-16', "mi(Continuous(x, channel_names=['xa0', 'xa1']), Continuous(y, channel_names=['yb0', 'yb1', 'yb2']), window_size=1, pairwise=True).details[0]",
         ", ".join(f"{key} = {r.details[0].get(key)}" for key in ('variable_names_x', 'variable_names_y', 'channel_names_x',
                                                                  'channel_names_y') if key in r.details[0]))
    spec = {'A': [('x', -1)], 'B': [('y', 0)]}
    show('F-16', "len(nmi.data.build_offset_arrays({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]}))", len(nmi.data.build_offset_arrays({'x': x, 'y': y}, spec)))


    # ---------------------------------------------------------------------------------------------------------------
    # The second audit, by rule (F-24 to F-27, and more places of F-20)
    # ---------------------------------------------------------------------------------------------------------------
    def estimates_of(fn):
        """The error of a call, or its estimates by row, with the lag of the row where the table has one."""
        r, error, _, _ = observe(fn)
        if error:
            return error
        df = r.dataframe
        shown = []
        for _, row in df.iterrows():
            value = row['estimate_mean']
            text = 'none' if value is None or value != value else f"{value:.3f}"
            shown.append((f"lag {row['lag']:g}: " if 'lag' in df.columns else '') + text)
        return '; '.join(shown)


    # F-24  A lag. Y is X three samples later, so the estimate is high at a lag of three samples (0.03 s at 100 Hz).
    RATE, N = 100.0, 3000
    rng = np.random.default_rng(0)
    base = rng.normal(size=(N + 3, 1))
    lx, ly = base[3:], base[:N] + 0.3 * rng.normal(size=(N, 1))
    t = np.arange(N) / RATE
    show('F-24', "mi(x, y, lag=[2, 2.5, 3, 3.5])", estimates_of(lambda: nmi.mi(lx, ly, lag=[2, 2.5, 3, 3.5], **KSG, **FAST)))
    cx, cy = nmi.Continuous(lx, sample_rate=RATE), nmi.Continuous(ly, sample_rate=RATE)
    show('F-24', "mi(Continuous(x, sample_rate=100), Continuous(y, sample_rate=100), window_size=0.01, lag=[0.025, 0.03, 0.034, 0.035])",
         estimates_of(lambda: nmi.mi(cx, cy, window_size=0.01, lag=[0.025, 0.03, 0.034, 0.035], **KSG, **FAST)))
    show('F-24', "mi(Continuous(x, timestamps=t), Continuous(y, timestamps=t), window_size=0.01, lag=[0, 0.03, 3])",
         estimates_of(lambda: nmi.mi(nmi.Continuous(lx, timestamps=t), nmi.Continuous(ly, timestamps=t), window_size=0.01, lag=[0, 0.03, 3], **KSG, **FAST)))
    tp = t.copy()
    tp[N // 2:] += 30.0
    show('F-24', "the same call with a pause of 30 s in the timestamps and lag=[0, 0.03]",
         estimates_of(lambda: nmi.mi(nmi.Continuous(lx, timestamps=tp), nmi.Continuous(ly, timestamps=tp), window_size=0.01, lag=[0, 0.03], **KSG, **FAST)))
    base6 = rng.normal(size=(N + 6, 1))
    x6, y6 = base6[6:], base6[:N] + 0.3 * rng.normal(size=(N, 1))
    show('F-24', "mi(Continuous(x, sample_rate=100), Continuous(y_at_50_Hz, sample_rate=50), window_size=0.02, lag=[0.03, 0.06]), where Y is X 0.06 s later",
         estimates_of(lambda: nmi.mi(nmi.Continuous(x6, sample_rate=100.0), nmi.Continuous(y6[::2], sample_rate=50.0), window_size=0.02, lag=[0.03, 0.06], **KSG, **FAST)))
    show('F-24', "mi(x, y, lag=5000) on 3000 rows", estimates_of(lambda: nmi.mi(lx, ly, lag=5000, **KSG, **FAST)))
    show('F-24', "mi(x, y, lag=[])", estimates_of(lambda: nmi.mi(lx, ly, lag=[], **KSG, **FAST)))

    # F-25  A count of samples and a duration
    x, y, w = data()
    r, error, _, _ = observe(lambda: nmi.mi(x, y, window_size=2.5, step_size=0.5, **KSG, **FAST))
    show('F-25', "mi(x, y, window_size=2.5, step_size=0.5).repeats on 300 samples",
         error or f"row_span = {r.repeats['row_span'][0]}, row_step = {r.repeats['row_step'][0]}, n_windows_built = {int(r.repeats['n_windows_built'][0])}")
    show('F-25', "mi(x, y, window_size=np.int64(2))", outcome_of(lambda: nmi.mi(x, y, window_size=np.int64(2), **KSG, **FAST))[0])
    show('F-25', "transfer_entropy(source=x, target=y, history_window=2.0)", outcome_of(lambda: nmi.transfer_entropy(source=x, target=y, history_window=2.0, **KSG, **FAST))[0])

    # F-20  More values that are not checked
    r, error, _, _ = observe(lambda: nmi.mi(x, y, sweep_grid={'split_method': ['blocked', 'foo']}, **NET, **FAST))
    show('F-20', "mi(x, y, sweep_grid={'split_method': ['blocked', 'foo']})", error or [[m, round(float(v), 4)] for m, v in zip(r.dataframe['split_method'], r.dataframe['estimate_mean'])])
    xp = np.random.default_rng(0).normal(size=(400, 3))
    yp = xp + 0.5 * np.random.default_rng(1).normal(size=(400, 3))
    for word in ('x', 'foo'):
        r, error, _, _ = observe(lambda: nmi.coding_precision(xp, yp, corruption_levels=[0.0, 3.0], corrupted_signal=word,
                                                              training=nmi.Training(max_epochs=40), **FAST))
        show('F-20', f"coding_precision(x, y, corruption_levels=[0.0, 3.0], corrupted_signal={word!r})",
             error or [[float(level), round(float(v), 2)] for level, v in zip(r.dataframe['corruption_level'], r.dataframe['estimate_mean'])])
    series = {'x': x, 'y': y, 'w': w}
    for name in ('C', 'c'):
        spec = {'A': [('x', 0)], 'B': [('y', 0)], name: [('w', 0)]}
        show('F-20', f"custom_quantity({{'x': x, 'y': y, 'w': w}}, {{'A': [('x', 0)], 'B': [('y', 0)], {name!r}: [('w', 0)]}})",
             estimates_of(lambda: nmi.custom_quantity(series, spec, **KSG, **FAST)))
    show('F-20', "custom_quantity({'x': x, 'y': y, 'w': w}, {'A': [('x', 0)], 'B': [('y', 0)]})",
         estimates_of(lambda: nmi.custom_quantity(series, {'A': [('x', 0)], 'B': [('y', 0)]}, **KSG, **FAST)))
    show('F-20', "mi(x, y, rigorous=Rigorous(n_chunks=[1, 2.5, 3]))", estimates_of(lambda: nmi.mi(x, y, rigorous=nmi.Rigorous(n_chunks=[1, 2.5, 3]), **KSG, **FAST)))

    # F-26  Rows that a call leaves out
    r, error, _, lines = observe(lambda: nmi.mi(x, y, training=nmi.Training(max_epochs=1), seed=3, show_progress=False, verbose=True, device='cpu'), log=True)
    said = [line.split(' - ')[-1][:95] for line in lines if 'reach the estimator' in line]
    gaps = [line.split(' - ')[-1] for line in lines if 'gaps of the blocked split' in line]
    show('F-26', "mi(x, y, verbose=True) on 300 rows with the default split", error or f"rows of the training: {int(r.repeats['train_eval_rows'][0])}, held-out rows: {int(r.repeats['test_eval_rows'][0])}. The log says: {gaps} {said}")
    # F-26, items 2 to 5 and 7  The counts of what a call leaves out
    x400 = np.random.default_rng(0).normal(size=(400, 1))
    spikes30 = [np.sort(np.random.default_rng(1).uniform(0, 30, 2700))]
    LOUD = {**FAST, 'verbose': True}
    for label, call, keep in (
            ("mi(Continuous(x, sample_rate=10), Continuous(x[:300], sample_rate=10), window_size=1.0)",
             lambda: nmi.mi(nmi.Continuous(x400, sample_rate=10), nmi.Continuous(x400[:300], sample_rate=10), window_size=1.0, **KSG, **LOUD), 'stretches of time'),
            ("mi(x[:300], x[:250], window_size=5) on plain arrays", lambda: nmi.mi(x400[:300], x400[:250], window_size=5, **KSG, **LOUD), 'differ in length'),
            ("transfer_entropy(source=x[:300], target=x[:250], history_window=1) on plain arrays",
             lambda: nmi.transfer_entropy(source=x400[:300], target=x400[:250], history_window=1, **KSG, **LOUD), 'differ in length'),
            ("mi(Spikes(times, duration=20), Spikes(times, duration=20), window_size=1.0) on spikes over 30 s",
             lambda: nmi.mi(nmi.Spikes(spikes30, duration=20), nmi.Spikes(spikes30, duration=20), window_size=1.0, **KSG, **LOUD), 'ends the signal `x`'),
            ("mi(Spikes(times, max_spikes_per_window=2), Spikes(times, max_spikes_per_window=2), window_size=1.0)",
             lambda: nmi.mi(nmi.Spikes(spikes30, max_spikes_per_window=2), nmi.Spikes(spikes30, max_spikes_per_window=2), window_size=1.0, **KSG, **LOUD), 'the signal `x` needs'),
            ("transfer_entropy(source=x, target=y, history_window=[2, 50], equalize_rows=True)",
             lambda: nmi.transfer_entropy(source=x400, target=x400[::-1].copy(), history_window=[2, 50], equalize_rows=True, **KSG, **LOUD), 'with every offset')):
        r, error, warned, lines = observe(call, log=True)
        found = [m for m in warned + [line.split(' - ')[-1] for line in lines] if keep in m]
        show('F-26', label, error or (found[0] if found else 'nothing said'))
    rows_of = nmi.data.create_dataset(x400, x400, window_size=10, step_size=10)
    r, _, _, _ = observe(lambda: nmi.mi(x400, x400, window_size=10, step_size=10, **KSG, **FAST))
    show('F-26', "create_dataset(x, y, window_size=10, step_size=10) against the same call of mi() on 400 samples",
         f"create_dataset: {len(rows_of)} windows, mi(): {int(r.repeats['n_windows_built'][0])} windows")
    x3c = np.random.default_rng(0).normal(size=(400, 3))
    y3c = x3c + 0.5 * np.random.default_rng(1).normal(size=(400, 3))
    for label, training in (("mi(x, y, window_size=10, step_size=10, estimator=Estimator('ksg'))", None),
                            ("the same call with training=Training(use_random_window_offset=False)", nmi.Training(use_random_window_offset=False))):
        r, error, warned, _ = observe(lambda: nmi.mi(x3c, y3c, window_size=10, step_size=10, training=training, **KSG, **FAST))
        show('F-26', label, error or f"estimate = {r.dataframe['estimate_mean'][0]:.4f}, windows = {int(r.repeats['n_windows_built'][0])}, "
                                     f"the call says that the setting has no effect: {any('use_random_window_offset' in m and 'no effect' in m for m in warned)}")
    xn3 = x3c.copy()
    xn3[10, 1] = np.nan
    for label, a in (("mi(x, y, estimator=Estimator('ksg')) on three channels", x3c), ("the same call with one NaN value in channel 1 of x", xn3),
                     ("the same call without channel 1 of x", np.delete(x3c, 1, 1))):
        show('F-26', label, estimates_of(lambda: nmi.mi(a, y3c, **KSG, **FAST)))

    # F-27  Two names of one setting
    r, _, _, _ = observe(lambda: nmi.mi(x, y, **KSG, **FAST))
    show('F-27', "the seed of a call", f"argument of mi(): {[p for p in inspect.signature(nmi.mi).parameters if 'seed' in p]}, key of result.settings: {[k for k in r.settings if 'seed' in k]}, "
                                       f"sweep_grid={{'seed': [1, 2]}}: {outcome_of(lambda: nmi.mi(x, y, sweep_grid={'seed': [1, 2]}, **KSG, show_progress=False, verbose=False))[0][:60]}, "
                                       f"sweep_grid={{'random_seed': [1, 2]}}: {outcome_of(lambda: nmi.mi(x, y, sweep_grid={'random_seed': [1, 2]}, **KSG, show_progress=False, verbose=False))[0]}")

    # F-30, item 10  The permutation test on the pairs of one recording. Channel 0 drives channel 1.
    rng = np.random.default_rng(0)
    zp = rng.normal(size=(1000, 3))
    zp[1:, 1] += 0.9 * zp[:-1, 0]
    test = nmi.Permutation(n_permutations=19, warn_permutations_below=1)
    r, error, _, _ = observe(lambda: nmi.transfer_entropy(zp, history_window=1, pairwise=[(0, 1)], permutation=test, **KSG, **FAST))
    show('F-30', "transfer_entropy(x, history_window=1, pairwise=[(0, 1)], permutation=Permutation(n_permutations=19)), where channel 0 drives channel 1",
         error or f"estimate = {r.dataframe['estimate_mean'][0]:.3f}, p_value = {r.dataframe['p_value'][0]:.2f}")
    r, error, _, _ = observe(lambda: nmi.transfer_entropy(source=zp[:, :1], target=zp[:, 1:2], history_window=1, permutation=test, **KSG, **FAST))
    show('F-30', "the same two channels as two signals, transfer_entropy(source=x0, target=x1, history_window=1, permutation=...)",
         error or f"estimate = {r.dataframe['estimate_mean'][0]:.3f}, p_value = {r.dataframe['p_value'][0]:.2f}")
    show('F-30', "mi(x, pairwise=[(0, 1)], permutation=Permutation(n_permutations=19))", outcome_of(lambda: nmi.mi(zp, pairwise=[(0, 1)], permutation=test, **KSG, **FAST))[0])

    # F-26, item 8  A value that a call names twice
    for label, call in (("mi(x, y, sweep_grid={'n_neighbors': [3, 3]})", lambda: nmi.mi(zp[:, :1], zp[:, 1:2], sweep_grid={'n_neighbors': [3, 3]}, **KSG, **FAST)),
                        ("mi(x, pairwise=[(0, 1), (0, 1)])", lambda: nmi.mi(zp, pairwise=[(0, 1), (0, 1)], **KSG, **FAST)),
                        ("mi(x, y, lag=[1, 1])", lambda: nmi.mi(zp[:, :1], zp[:, 1:2], lag=[1, 1], **KSG, **FAST))):
        r, error, _, _ = observe(call)
        show('F-26', label, error or f"{len(r.dataframe)} row(s), config_id = {r.dataframe['config_id'].tolist()}, n_repeats = {r.dataframe['n_repeats'].tolist()}")

    # F-24  The lag of a function over time, and what a default call shows when a lag is moved to another sample
    show('F-24', "transfer_entropy(source=x, target=y, history_window=1, lag=[0, 2, 3]) on plain arrays",
         estimates_of(lambda: nmi.transfer_entropy(source=lx, target=ly, history_window=1, lag=[0, 2, 3], **KSG, **FAST)))
    show('F-24', "transfer_entropy(source=Continuous(x, sample_rate=100), target=Continuous(y, sample_rate=100), history_window=1, lag=[0.02, 2])",
         estimates_of(lambda: nmi.transfer_entropy(source=cx, target=cy, history_window=1, lag=[0.02, 2], **KSG, **FAST)))
    for label, call in (("mi(x, y, lag=0.5)", lambda: nmi.mi(lx, ly, lag=0.5, **KSG, seed=0, show_progress=False)),
                        ("mi(Continuous(x, sample_rate=100), Continuous(y, sample_rate=100), window_size=0.01, lag=0.034)",
                         lambda: nmi.mi(cx, cy, window_size=0.01, lag=0.034, **KSG, seed=0, show_progress=False))):
        r, error, warned, lines = observe(call, log=True)
        show('F-24', f"{label}, without verbose", error or f"estimate = {r.dataframe['estimate_mean'][0]:.3f}, lines of the log: {len(lines)}, "
                                                           f"warnings that name the lag: {sum('lag' in m.lower() for m in warned)}")

    # F-32  A categorical signal on a grid in time. The value of X is its sample number and the label is the sample number
    # modulo 50, so a row shows which label it holds beside which sample. A window holds one sample (0.01 s at 100 Hz).
    N32 = 3000
    x32, lab32, t32 = np.arange(N32, dtype=float).reshape(N32, 1), np.arange(N32) % 50, np.arange(N32) / 100.0
    starts32 = np.arange(t32[3], t32[-1] + 0.005, 0.01)
    show('F-32', "the starts np.arange(t[3], t[-1], 0.01) of the windows against the stamps t[3:] that they stand for",
         f"{int((starts32 > t32[3:]).sum())} of {len(starts32)} starts are later than their stamp, by up to {float((starts32 - t32[3:]).max()):.1e} s")


    def labels_beside_samples(labels, stamps, stamps_x=t32):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rows = nmi.data.create_dataset(nmi.Continuous(x32, timestamps=stamps_x), nmi.Categorical(labels, timestamps=stamps), window_size=0.01)
        sample = np.asarray(rows.stream('x').data).reshape(rows.n_windows_retained, -1)[:, 0].astype(int)
        label = np.asarray(rows.stream('y').data).reshape(rows.n_windows_retained, -1).argmax(1)
        later = (label - sample) % 50
        return (f"{rows.n_windows_retained} of {rows.n_windows_built} windows kept. The label of the same sample in {int((later == 0).sum())} rows, "
                f"of the next sample in {int((later == 1).sum())} rows")


    show('F-32', "create_dataset(Continuous(x, timestamps=t), Categorical(labels, timestamps=t), window_size=0.01)", labels_beside_samples(lab32, t32))
    show('F-32', "the same call with labels that start three samples later, Categorical(labels[3:], timestamps=t[3:])", labels_beside_samples(lab32[3:], t32[3:]))
    tp32 = np.where(np.arange(N32) >= N32 // 2, t32 + 30.0, t32)
    show('F-32', "the first call with one pause of 30 s in the stamps of both signals (3000 windows have a sample)", labels_beside_samples(lab32, tp32, tp32))
    sx32 = np.random.default_rng(0).normal(size=(N32, 1))
    sign32 = (sx32[:, 0] > 0).astype(int)
    for label, labels, stamps in (("mi(Continuous(x, timestamps=t), Categorical(sign_of_x, timestamps=t), window_size=0.01)", sign32, t32),
                                  ("the same call with labels that start three samples later", sign32[3:], t32[3:])):
        r, error, warned, _ = observe(lambda: nmi.mi(nmi.Continuous(sx32, timestamps=t32), nmi.Categorical(labels, timestamps=stamps), window_size=0.01, **KSG, **FAST))
        show('F-32', label, error or f"estimate = {r.dataframe['estimate_mean'][0]:.2f}, messages about dropped windows: {sum('dropped' in m for m in warned)}")


if __name__ == '__main__':
    main()
