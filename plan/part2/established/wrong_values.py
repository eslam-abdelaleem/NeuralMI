"""Every place where a call writes a value, with wrong values.

The script passes a fraction where a whole number is meant, a negative number, a value of the wrong type, NaN,
infinity, a fraction above 1 and a word that is no choice. The places are the fields of the six groups of settings,
of the two steps and of the three records of a signal, the options of the estimators, the arguments of the run and
the own arguments of the functions. For each value it records whether the call stops before any training, stops
after the training has started, runs with a warning that names the setting, or runs without a message. A stop
counts as a stop with a reason when its message names the setting. Each call uses 240 rows and trains for one
epoch at most.

Run it with `python plan/part2/established/wrong_values.py 2>/dev/null`. It takes about 15 seconds on six
processes. No call writes a file.

Output on 10 Dec 2026 (commit f2a49a2, CPU):

    895 wrong values at 185 places.
      reason        = stops before training, with a reason
      Python        = stops before training, with an error of Python or of torch
      late, reason  = stops after the training has started, with a reason
      late, Python  = stops after the training has started, with an error of Python or of torch
      warns         = runs, and a warning names the setting
      runs          = runs without a message

    place                                                       values        reason        Python  late, reason  late, Python         warns          runs
    nmi.Preprocessing                                               54            40             0             0             0             0            14
    nmi.Model                                                      173           147             5             0             0            14             7
    nmi.Training                                                    83            71             3             0             0             2             7
    nmi.Evaluation                                                 132            90             0             4             6             4            28
    nmi.Split                                                       30            24             2             0             3             0             1
    nmi.Output                                                      28            21             1             2             0             0             4
    nmi.Rigorous and nmi.Permutation                                70            53             4             0             0             3            10
    nmi.Continuous, nmi.Spikes and nmi.Categorical                 105            32            12             0             0             7            54
    nmi.Estimator                                                   48            39             1             0             0             0             8
    arguments of the run                                            40            27             7             0             0             0             6
    own arguments of the functions                                 132           100            12             2             2             3            13
    all                                                            895           644            47             8            11            33           152

    RUNS WITHOUT A MESSAGE (a value in this list can be a value that the setting allows)
      nmi.Preprocessing.warn_scale_factor_above = nan, inf
      nmi.Preprocessing.warn_predictable_fraction_above = nan, inf, 1.5
      nmi.Preprocessing.warn_scale_spread_above = nan, inf
      nmi.Preprocessing.warn_offset_above = nan, inf
      nmi.Preprocessing.warn_heavy_tail_above = nan, inf
      nmi.Preprocessing.warn_constant_fraction_above = nan, inf, 1.5
      nmi.Model.hidden_dim = [1, 2]
      nmi.Model.n_layers = 0
      nmi.Model.embedding_dim_y = 0
      nmi.Model.hidden_dim_y = []
      nmi.Model.n_layers_y = 0
      nmi.Model.dropout = nan
      nmi.Model.warn_first_layer_parameters_above = 0
      nmi.Training.patience = 0
      nmi.Training.min_improvement_fraction = nan, inf, 1.5
      nmi.Training.max_gradient_norm = -1, 2.5
      nmi.Training.use_mixed_precision = 'yes'
      nmi.Evaluation.curve_smoothing_sigma = nan
      nmi.Evaluation.peak_fraction = nan, inf, 1.5
      nmi.Evaluation.band_within_se = inf
      nmi.Evaluation.flat_top_change_fraction = nan, inf, 1.5
      nmi.Evaluation.too_fast_fall_epochs = 0
      nmi.Evaluation.too_fast_fall_noise = nan, inf
      nmi.Evaluation.still_rising_noise = nan, inf
      nmi.Evaluation.warn_ceiling_fraction_above = nan, inf, 1.5
      nmi.Evaluation.saturated_above_ceiling_fraction = nan, inf, 1.5
      nmi.Evaluation.warn_held_out_shortfall_above = nan, inf
      nmi.Evaluation.warn_saturated_epoch_fraction_above = nan, inf, 1.5
      nmi.Evaluation.warn_error_amplification_above = nan, inf
      nmi.Evaluation.warn_rows_below = 0
      nmi.Evaluation.warn_retained_window_fraction_below = nan
      nmi.Split.split_gap_fraction = 1.5
      nmi.Output.track_embeddings = 2, 0
      nmi.Output.track_train_mi = 2, 0
      nmi.Rigorous.max_fit_curvature_t = nan, inf
      nmi.Rigorous.warn_residual_above = -1.0, nan, inf
      nmi.Rigorous.warn_leverage_above = nan, inf
      nmi.Rigorous.max_failed_fraction = nan, inf, 1.5
      nmi.Continuous.warn_period_deviation_above = -1.0, 'a', True, nan, inf
      nmi.Continuous.gap_factor = -1.0, 'a', True, nan, inf
      nmi.Continuous.warn_bridged_fraction_above = -1.0, 'a', True, nan, inf, 1.5
      nmi.Spikes.convert_counts_to_rates = 0
      nmi.Spikes.padding_value = -1.0, True, nan, inf
      nmi.Spikes.duration = inf
      nmi.Spikes.drop_empty_windows = 'yes', 2, 0
      nmi.Spikes.drop_bursty_neurons = 'yes', 2, 0
      nmi.Spikes.burst_factor = -1.0, True, nan, inf
      nmi.Spikes.warn_window_start_spike_fraction_above = True, nan, inf, 1.5
      nmi.Spikes.start_pad_fraction = -1.0, True, nan, inf, 1.5
      nmi.Categorical.min_coverage_fraction = -1.0, 'a', True, nan, inf, 1.5
      nmi.Categorical.warn_encoding_width_above = 2.5, -1, 0, 'a', True, [1, 2], nan
      nmi.Estimator('ksg').exclusion_window = 0
      nmi.Estimator('ksg').warn_tied_fraction_above = nan, inf, 1.5
      nmi.Estimator('gaussian').ridge_fraction = 1.5
      nmi.Estimator('smile').clip = nan (no estimate), inf
      nmi.Estimator.name = None
      nmi.mi.equalize_rows = 'yes', 2, 0
      nmi.mi.n_workers = -1, 0
      nmi.mi.sweep_grid = {'learning_rate': 0.01}
      own argument.window_size = 2.5, True, [5, 2.5]
      own argument.step_size = 2.5, True
      own argument.step_fraction = 1.5, True
      own argument.pairwise = [(0, 0)]
      own argument.n_noise_draws = -1, 0
      own argument.corrupted_signal = 'nonsense', 'X'
      own argument.first_side_channels = [0, 0]

    STOPS WITH AN ERROR OF PYTHON OR OF TORCH
      nmi.Model.encoder = 5
          AttributeError: 'int' object has no attribute 'lower'
      nmi.Model.hidden_dim = -1
          RuntimeError: Trying to create tensor with negative dimension -1: [-1, 3]
      nmi.Model.hidden_dim = 0
          RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any va
      nmi.Model.encoder_y = 5
          AttributeError: 'int' object has no attribute 'lower'
      nmi.Model.hidden_dim_y = -1
          RuntimeError: Trying to create tensor with negative dimension -1: [-1, 3]
      nmi.Training.learning_rate = nan
          ValueError: Invalid learning rate: nan
      nmi.Training.dataset_device = 'nonsense', 'CPU'
          RuntimeError: Expected one of cpu, cuda, ipu, xpu, mkldnn, opengl, opencl, ideep, hip, ve, fpga, maia, xla, lazy, vulkan, mp
      nmi.Evaluation.curve_smoothing_sigma = inf
          OverflowError: cannot convert float infinity to integer
      nmi.Evaluation.top_within_noise = nan, inf
          IndexError: index 0 is out of bounds for axis 0 with size 0
      nmi.Evaluation.plateau_start_within_noise = nan, inf
          IndexError: index 0 is out of bounds for axis 0 with size 0
      nmi.Evaluation.band_within_se = nan
          IndexError: index 0 is out of bounds for axis 0 with size 0
      nmi.Split.train_fraction = nan
          ValueError: cannot convert float NaN to integer
      nmi.Split.train_fraction = inf
          OverflowError: cannot convert float infinity to integer
      nmi.Split.train_fraction = 1.5
          ValueError: Negative dimensions are not allowed
      nmi.Split.split_gap_fraction = nan
          ValueError: cannot convert float NaN to integer
      nmi.Split.split_gap_fraction = inf
          OverflowError: cannot convert float infinity to integer
      nmi.Output.save_best_model_path = 5
          TypeError: expected str, bytes or os.PathLike object, not int
      nmi.Rigorous.n_chunks = 'a'
          TypeError: unsupported operand type(s) for +: 'int' and 'str'
      nmi.Rigorous.n_chunks = -1
          TypeError: 'int' object is not iterable
      nmi.Rigorous.n_chunks = 2.5
          TypeError: 'float' object is not iterable
      nmi.Rigorous.n_chunks = []
          InsufficientDataError: The rigorous fit has no rung with a value, because every training of the ladder failed. It has nothing to extr
      nmi.Spikes.max_spikes_per_window = 'a'
          ValueError: invalid literal for int() with base 10: 'a'
      nmi.Spikes.max_spikes_per_window = [1, 2]
          TypeError: int() argument must be a string, a bytes-like object or a real number, not 'list'
      nmi.Spikes.max_spikes_per_window = nan
          ValueError: cannot convert float NaN to integer
      nmi.Spikes.padding_value = 'a'
          ValueError: could not convert string to float: np.str_('a')
      nmi.Spikes.duration = -1.0
          ValueError: The streams share no stretch of time: the latest starts at 0.0165878 and the earliest ends at -1.
      nmi.Spikes.duration = 'a'
          ValueError: could not convert string to float: 'a'
      nmi.Spikes.duration = True
          ValueError: KSG needs n_neighbors=4 neighbours for each row among the rows more than exclusion_window=0 rows away in time.
      nmi.Spikes.duration = nan
          ValueError: arange: cannot compute length
      nmi.Spikes.burst_factor = 'a'
          TypeError: can't multiply sequence by non-int of type 'numpy.float64'
      nmi.Spikes.warn_window_start_spike_fraction_above = 'a'
          TypeError: '>' not supported between instances of 'float' and 'str'
      nmi.Spikes.start_pad_fraction = 'a'
          TypeError: can't multiply sequence by non-int of type 'float'
      nmi.Continuous.timestamps = 'a'
          ValueError: could not convert string to float: 'a'
      nmi.Estimator.name = ['ksg']
          TypeError: unhashable type: 'list'
      nmi.mi.n_workers = 'a'
          TypeError: '>' not supported between instances of 'str' and 'int'
      nmi.mi.seed = 2.5
          TypeError: Cannot cast scalar from dtype('float64') to dtype('int64') according to the rule 'safe'
      nmi.mi.seed = -1
          ValueError: Seed must be between 0 and 2**32 - 1
      nmi.mi.seed = 'a'
          TypeError: Cannot cast scalar from dtype('<U1') to dtype('int64') according to the rule 'safe'
      nmi.mi.device = 'cuda:9'
          AssertionError: Torch not compiled with CUDA enabled
      nmi.mi.sweep_grid = {'learning_rate': 'a'}
          TypeError: '<=' not supported between instances of 'float' and 'str'
      nmi.mi.sweep_grid = {5: [1]}
          TypeError: 'int' object is not iterable
      own argument.window_size = 1000
          ValueError: Not enough samples (240) to build even one window of size 1000 with step 1000 across every shift in [0, 999].
      own argument.step_size = 1000
          ValueError: Not enough samples (240) to build even one window of size 5 with step 1000 across every shift in [0, 999].
      own argument.pairwise = [(0, 9)]
          IndexError: index 9 is out of bounds for dimension 0 with size 3
      own argument.history_window = 1000
          ValueError: Offsets span -1000 to 0 and leave no valid samples in a series of 240 timepoints. Shorten the offset range or
      own argument.future_window = 1000
          ValueError: Offsets span -2 to 999 and leave no valid samples in a series of 240 timepoints. Shorten the offset range or u
      own argument.stride = 1000
          ValueError: Not enough rows (238) to keep one in every 1000 at every phase.
      own argument.given = 'a'
          AxisError: source: axis 1 is out of bounds for array of dimension 0
      own argument.given = 5
          TypeError: object of type 'int' has no len()
      own argument.given = 'array of shape (100, 3)'
          DataShapeError: The streams' rows do not line up: {'x': 240, 'w': 100, 'y': 240}. Rows built before the call must come one per
      own argument.corruption_levels = ['a']
          TypeError: '<' not supported between instances of 'str' and 'float'
      own argument.embedding_dims = 5
          TypeError: object of type 'int' has no len()
      own argument.n_restarts = 'a'
          TypeError: unsupported operand type(s) for //: 'str' and 'int'
      own argument.n_channel_splits = 'a'
          TypeError: unsupported operand type(s) for //: 'str' and 'int'
      own argument.temporal_lag = 1000
          RuntimeError: cannot reshape tensor of 0 elements into shape [0, -1] because the unspecified dimension size -1 can be any va

    STOPS WITH A REASON AFTER THE TRAINING HAS STARTED
      nmi.Evaluation.train_eval_rows = 'a'
          ValueError: train_eval_rows='a' is not a recognised value. Use an int >= 1, 'full' for the whole training set, or None for
      nmi.Evaluation.test_eval_rows = 'a'
          ValueError: test_eval_rows='a' is not a recognised value. Use an int >= 1, 'full' for the whole held-out set, or None for
      nmi.Evaluation.epoch_selection_method = 'nonsense'
          ValueError: epoch_selection_method='nonsense' is not a recognised value. Use one of ('plateau_start', 'peak').
      nmi.Evaluation.epoch_selection_method = 'PLATEAU_START'
          ValueError: epoch_selection_method='PLATEAU_START' is not a recognised value. Use one of ('plateau_start', 'peak').
      nmi.Output.track_embeddings = 'yes'
          ValueError: track_embeddings='yes' is not a recognised value. Use False to disable, True for the first 512 samples, 'full'
      nmi.Output.track_train_mi = 'yes'
          ValueError: track_train_mi='yes' is not a recognised value. Use False to disable, True for a fixed subset of up to max_eva
      own argument.corruption_method = 'nonsense'
          ValueError: corruption_method must be one of ['rounding', 'noise'], got 'nonsense'.
      own argument.corruption_method = 'ROUNDING'
          ValueError: corruption_method must be one of ['rounding', 'noise'], got 'ROUNDING'.
"""
import dataclasses, json, math, os, signal, sys, time, warnings
import numpy as np
import neural_mi as nmi
from neural_mi import defaults
from neural_mi.training import trainer as trainer_module

S = defaults.BASE_PARAMS_SCHEMA
rng = np.random.default_rng(0)
x = rng.normal(size=(240, 3)); y = x + 0.5 * rng.normal(size=(240, 3)); w = rng.normal(size=(240, 2))
cat = rng.integers(0, 4, size=(240, 1))
sx = [np.sort(rng.uniform(0, 20, size=300)) for _ in range(3)]; sy = [s + 0.01 for s in sx]
KSG = nmi.Estimator('ksg')
FAST = dict(verbose=False, show_progress=False, seed=0)
ONE_EPOCH = dict(max_epochs=1)

TRAININGS = [0]
_train = trainer_module.Trainer.train
def counted(self, *a, **k):
    TRAININGS[0] += 1
    return _train(self, *a, **k)
trainer_module.Trainer.train = counted

FOREIGN = ("unsupported operand", "not supported between", "object is not", "object has no attribute", "can't multiply", "must be real number",
           "invalid literal", "not subscriptable", "not iterable", "out of range", "cannot be interpreted", "got an unexpected keyword",
           "takes no keyword", "missing 1 required", "could not convert", "object cannot be", "is not callable", "bad operand", "only integer",
           "Boolean value of", "The truth value", "expected", "argument of type", "NoneType", "indices must be", "cannot unpack", "too many values",
           "division by zero", "float division", "integer division", "negative dimensions", "Trying to create tensor", "RuntimeError", "shape '", "size mismatch",
           "must be non-negative", "should be", "num_samples", "invalid value encountered", "array has an inhomogeneous")

class Timeout(Exception): pass
def _alarm(*_): raise Timeout()
signal.signal(signal.SIGALRM, _alarm)

def kind_of(name, annotation, default):
    entry = S.get(name, {})
    t = entry.get('type')
    types = t if isinstance(t, tuple) else (t,) if t is not None else ()
    ann = str(annotation)
    if bool in types or 'bool' in ann and 'int' not in ann and 'float' not in ann and 'str' not in ann: return 'bool'
    if types == (int,) or (not types and 'int' in ann and 'float' not in ann and 'str' not in ann and 'List' not in ann and 'list' not in ann): return 'int'
    if types == (float,) or (not types and 'float' in ann and 'str' not in ann and 'List' not in ann): return 'float'
    if types and all(tt in (str, os.PathLike, type(None)) for tt in types) or (not types and ann in ("typing.Optional[str]", "<class 'str'>")): return 'str'
    if isinstance(default, bool): return 'bool'
    if isinstance(default, int): return 'int'
    if isinstance(default, float): return 'float'
    if isinstance(default, str): return 'str'
    return 'other'

def wrong_values(name, kind, default):
    if kind == 'int': return [2.5, -1, 0, 'a', True, [1, 2], float('nan')]
    if kind == 'float':
        out = [-1.0, 'a', True, float('nan'), float('inf')]
        if 'fraction' in name or name in ('dropout', 'confidence_level'): out.append(1.5)
        return out
    if kind == 'bool': return ['yes', 2, 0]
    if kind == 'str':
        out = [5] if name == 'save_best_model_path' else ['nonsense', 5]
        if isinstance(default, str) and default.lower() != default.upper(): out.append(default.upper())
        return out
    return ['a', -1, 2.5, []]

def attempt(place, name, value, fn):
    TRAININGS[0] = 0
    t0 = time.time()
    rec = dict(place=place, name=name, value=repr(value))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        signal.alarm(40)
        try:
            r = fn()
            signal.alarm(0)
            msgs = [str(c.message) for c in caught]
            naming = [m for m in msgs if name in m]
            est = None
            try: est = r.dataframe['estimate_mean'].iloc[0] if hasattr(r, 'dataframe') and 'estimate_mean' in r.dataframe.columns else None
            except Exception: pass
            rec.update(outcome='ran_and_a_warning_names_it' if naming else 'ran', warning=(naming[0][:200] if naming else None),
                       estimate=None if est is None or (isinstance(est, float) and math.isnan(est)) else float(est), n_warnings=len(msgs))
        except Timeout:
            rec.update(outcome='timeout')
        except BaseException as e:
            signal.alarm(0)
            msg = str(e)
            rec.update(outcome='stopped_before_training' if TRAININGS[0] == 0 else 'stopped_after_training', error=type(e).__name__, message=msg[:260],
                       foreign=any(p in msg for p in FOREIGN) or type(e).__name__ in ('AttributeError', 'KeyError', 'IndexError', 'ZeroDivisionError', 'RuntimeError', 'AssertionError', 'RecursionError', 'OverflowError'),
                       names_it=name in msg)
    rec['seconds'] = round(time.time() - t0, 2); rec['trainings'] = TRAININGS[0]
    return rec

def group_part(group_name, argument):
    cls = getattr(nmi, group_name)
    for f in dataclasses.fields(cls):
        default = S.get(f.name, {}).get('default')
        kind = kind_of(f.name, f.type, default)
        for v in wrong_values(f.name, kind, default):
            def fn(f=f, v=v):
                groups = {argument: cls(**{f.name: v})}
                if argument == 'training': groups['training'] = cls(**{**ONE_EPOCH, f.name: v})
                else: groups['training'] = nmi.Training(**ONE_EPOCH)
                return nmi.mi(x, y, **groups, **FAST)
            yield attempt(f"nmi.{group_name}", f.name, v, fn) | dict(kind=kind)

def steps_part():
    for cls, argument, base, table in ((nmi.Rigorous, 'rigorous', dict(n_chunks=[1, 2]), defaults.RIGOROUS_SETTINGS), (nmi.Permutation, 'permutation', dict(n_permutations=2), defaults.PERMUTATION_SETTINGS)):
        for f in dataclasses.fields(cls):
            entry = table.get(f.name, {}) if isinstance(table, dict) else {}
            default = entry.get('default') if isinstance(entry, dict) else None
            kind = kind_of(f.name, f.type, default)
            for v in wrong_values(f.name, kind, default):
                fn = lambda f=f, v=v: nmi.mi(x, y, **{argument: cls(**{**base, f.name: v})}, estimator=KSG, **FAST)
                yield attempt(f"nmi.{cls.__name__}", f.name, v, fn) | dict(kind=kind)

def records_part():
    cases = ((nmi.Continuous, lambda **k: nmi.mi(nmi.Continuous(x, **{'sample_rate': 100.0, **k}), nmi.Continuous(y, sample_rate=100.0), window_size=0.05, estimator=KSG, **FAST)),
             (nmi.Spikes, lambda **k: nmi.mi(nmi.Spikes(sx, **k), nmi.Spikes(sy), window_size=0.5, estimator=KSG, **FAST)),
             (nmi.Categorical, lambda **k: nmi.mi(nmi.Categorical(cat, **{'sample_rate': 100.0, **k}), nmi.Continuous(y, sample_rate=100.0), window_size=0.05, estimator=KSG, **FAST)))
    for cls, call in cases:
        for f in dataclasses.fields(cls):
            if f.name in ('data', 'timestamps', 'channel_names'): continue
            default = (defaults.PROCESSOR_DEFAULTS.get({'Continuous': 'continuous', 'Spikes': 'spike', 'Categorical': 'categorical'}[cls.__name__], {}) or {}).get(f.name)
            kind = kind_of(f.name, f.type, default)
            for v in wrong_values(f.name, kind, default):
                yield attempt(f"nmi.{cls.__name__}", f.name, v, lambda f=f, v=v: call(**{f.name: v})) | dict(kind=kind)
    for v in ('a', -1.0, 0.0, [0.0, 1.0], np.arange(239) / 100.0, np.arange(240)[::-1] / 100.0, np.zeros(240)):
        yield attempt("nmi.Continuous", 'timestamps', v if not isinstance(v, np.ndarray) else f"array {v[:2]}..{v[-1]} of {len(v)}",
                      lambda v=v: nmi.mi(nmi.Continuous(x, timestamps=v), nmi.Continuous(y, timestamps=np.arange(240) / 100.0), window_size=0.05, estimator=KSG, **FAST)) | dict(kind='other')
    for v in ('a', ['a', 'b'], ['a', 'b', 'c', 'd'], ['a', 'a', 'b'], [1, 2, 3], 5):
        yield attempt("nmi.Continuous", 'channel_names', v, lambda v=v: nmi.mi(nmi.Continuous(x, channel_names=v), pairwise=True, estimator=KSG, **FAST)) | dict(kind='other')

def estimator_part():
    for est, opts in (('ksg', dict(n_neighbors='int', gaussianize='bool', exclusion_window='int', warn_tied_fraction_above='float')),
                      ('gaussian', dict(ridge_fraction='float', warn_rows_per_dimension_below='float')), ('smile', dict(clip='float'))):
        for name, kind in opts.items():
            for v in wrong_values(name, kind, None):
                fn = lambda v=v, name=name, est=est: nmi.mi(x, y, estimator=nmi.Estimator(est, **{name: v}), training=nmi.Training(**ONE_EPOCH), **FAST)
                yield attempt(f"nmi.Estimator('{est}')", name, v, fn) | dict(kind=kind)
    for v in ('nonsense', 'KSG', 5, None, ['ksg']):
        yield attempt("nmi.Estimator", 'name', v, lambda v=v: nmi.mi(x, y, estimator=nmi.Estimator(v), training=nmi.Training(**ONE_EPOCH), **FAST)) | dict(kind='str')
    for v in ('ksg', {'name': 'ksg'}, nmi.Estimator, 5):
        yield attempt("nmi.mi", 'estimator', v, lambda v=v: nmi.mi(x, y, estimator=v, **FAST)) | dict(kind='group')

def run_args_part():
    plain = dict(estimator=KSG, verbose=False, show_progress=False)
    table = dict(n_repeats=[2.5, -1, 0, 'a', True, [1, 2]], equalize_rows=['yes', 2, 0], n_workers=[1.5, -1, 0, 'a', True],
                 warn_networks_above=[2.5, -1, 'a', True], seed=[2.5, -1, 'a', True, [1]], device=['nonsense', 5, 'CPU', 'cuda:9'],
                 verbose=['yes', 2, 0], show_progress=['yes', 2, 0], sweep_grid=['a', 5, [1, 2], {'learning_rate': 0.01}, {'learning_rate': []}, {'learning_rate': 'a'}, {5: [1]}])
    for name, values in table.items():
        for v in values:
            base = {k: val for k, val in plain.items() if k != name}
            needs_training = name in ('device', 'sweep_grid', 'n_workers')
            fn = (lambda name=name, v=v, base=base: nmi.mi(x, y, **{**base, name: v, **({'estimator': None, 'training': nmi.Training(**ONE_EPOCH)} if needs_training else {})}, **({} if name == 'seed' else {'seed': 0})))
            yield attempt("nmi.mi", name, v, fn) | dict(kind='run')

def own_args_part():
    plain = dict(estimator=KSG, **FAST)
    for name, values, call in (
        ('window_size', [2.5, -1, 0, 'a', True, [5, 2.5], 1000, float('nan')], lambda v: nmi.mi(x, y, window_size=v, **plain)),
        ('step_size', [2.5, -1, 0, 'a', True, 1000, float('nan')], lambda v: nmi.mi(x, y, window_size=5, step_size=v, **plain)),
        ('step_fraction', [1.5, -0.5, 0, 'a', True, float('nan')], lambda v: nmi.mi(x, y, window_size=5, step_fraction=v, **plain)),
        ('pairwise', ['yes', 2, 0, [(0, 9)], [(0, 0)], [(0,)], [(0, 1.5)], [('a', 'b')], [0, 1]], lambda v: nmi.mi(x, pairwise=v, **plain)),
        ('history_window', [2.5, -1, 0, 'a', True, 1000, [1, 2.5]], lambda v: nmi.transfer_entropy(source=x, target=y, history_window=v, **plain)),
        ('future_window', [2.5, -1, 0, 'a', True, 1000], lambda v: nmi.transfer_entropy(source=x, target=y, history_window=2, future_window=v, **plain)),
        ('stride', [2.5, -1, 0, 'a', True, 1000], lambda v: nmi.transfer_entropy(source=x, target=y, history_window=2, stride=v, **plain)),
        ('both_directions', ['yes', 2, 0], lambda v: nmi.transfer_entropy(source=x, target=y, history_window=2, both_directions=v, **plain)),
        ('given', ['a', 5, x[:100]], lambda v: nmi.conditional_mi(x, y, given=v, **plain)),
        ('y', ['a', 5, y[:100], y[:, 0], None], lambda v: nmi.mi(x, v, **plain)),
        ('corruption_levels', ['a', 5, [], [-1.0], ['a'], [float('nan')]], lambda v: nmi.coding_precision(x, y, corruption_levels=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('n_noise_draws', [2.5, -1, 0, 'a', True], lambda v: nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], n_noise_draws=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('threshold_fraction', [1.5, -0.5, 0, 'a', True, [0.5, 1.5]], lambda v: nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], threshold_fraction=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('corrupted_signal', ['nonsense', 5, 'X'], lambda v: nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], corrupted_signal=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('corruption_method', ['nonsense', 5, 'ROUNDING'], lambda v: nmi.coding_precision(x, y, corruption_levels=[0.0, 0.5], corruption_method=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('embedding_dims', ['a', 5, [], [0], [-1], [2.5], [1, 'a']], lambda v: nmi.dimensionality(x, embedding_dims=v, n_restarts=1, reference_dim=2, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('n_restarts', [2.5, -1, 0, 'a', True], lambda v: nmi.dimensionality(x, embedding_dims=[1], n_restarts=v, reference_dim=2, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('plateau_fraction', [1.5, -0.5, 0, 'a', True], lambda v: nmi.dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2, plateau_fraction=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('reference_dim', [2.5, -1, 0, 1, 'a', True], lambda v: nmi.dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('channel_split_method', ['nonsense', 5, 'RANDOM'], lambda v: nmi.dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2, channel_split_method=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('n_channel_splits', [2.5, -1, 0, 'a', True], lambda v: nmi.dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2, n_channel_splits=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('temporal_lag', [2.5, -1, 0, 'a', True, 1000], lambda v: nmi.dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2, channel_split_method='lagged', temporal_lag=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('first_side_channels', ['a', 5, [], [9], [0, 0], [1.5], [0, 1, 2]], lambda v: nmi.dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2, first_side_channels=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
        ('confirm_steps', [2.5, -1, 0, 'a', True], lambda v: nmi.dimensionality(x, embedding_dims=[1], n_restarts=1, reference_dim=2, confirm_steps=v, training=nmi.Training(**ONE_EPOCH), **FAST)),
    ):
        for v in values:
            shown = v if not isinstance(v, np.ndarray) else f"array of shape {v.shape}"
            yield attempt("own argument", name, shown, lambda v=v, call=call: call(v)) | dict(kind='own')

PARTS = dict(preprocessing=lambda: group_part('Preprocessing', 'preprocessing'), model=lambda: group_part('Model', 'model'),
             training=lambda: group_part('Training', 'training'), evaluation=lambda: group_part('Evaluation', 'evaluation'),
             split=lambda: group_part('Split', 'split'), output=lambda: group_part('Output', 'output'), steps=steps_part,
             records=records_part, estimator=estimator_part, run_args=run_args_part, own_args=own_args_part)

LABEL = dict(preprocessing='nmi.Preprocessing', model='nmi.Model', training='nmi.Training', evaluation='nmi.Evaluation', split='nmi.Split',
             output='nmi.Output', steps='nmi.Rigorous and nmi.Permutation', records='nmi.Continuous, nmi.Spikes and nmi.Categorical',
             estimator='nmi.Estimator', run_args='arguments of the run', own_args='own arguments of the functions')
ORDER = ['stops before training, with a reason', 'stops before training, with an error of Python or of torch',
         'stops after the training has started, with a reason', 'stops after the training has started, with an error of Python or of torch',
         'runs, and a warning names the setting', 'runs without a message']
SHORT = ['reason', 'Python', 'late, reason', 'late, Python', 'warns', 'runs']


def outcome(r):
    if r['outcome'].startswith('stopped'):
        msg = r.get('message') or ''
        own = r.get('names_it') or msg.startswith(('Parameter', 'Argument'))
        when = 'before training' if r['outcome'].endswith('before_training') else 'after the training has started'
        return f"stops {when}, " + ('with a reason' if own else 'with an error of Python or of torch')
    return 'runs, and a warning names the setting' if r['outcome'] == 'ran_and_a_warning_names_it' else 'runs without a message'


def one_part(part):
    return [dict(rec, part=part) for rec in PARTS[part]()]


if __name__ == '__main__':
    import collections, multiprocessing
    with multiprocessing.get_context('spawn').Pool(min(len(PARTS), 6)) as pool:
        rows = [r for part in pool.map(one_part, list(PARTS)) for r in part]
    print(f"{len(rows)} wrong values at {len({(r['place'], r['name']) for r in rows})} places.")
    for i, o in enumerate(ORDER): print(f"  {SHORT[i]:13s} = {o}")
    print(f"\n{'place':52s}" + ''.join(f"{s:>14s}" for s in ['values'] + SHORT))
    total = collections.Counter()
    for part, label in LABEL.items():
        c = collections.Counter(outcome(r) for r in rows if r['part'] == part); total.update(c)
        print(f"{label:52s}{sum(c.values()):>14d}" + ''.join(f"{c.get(o, 0):>14d}" for o in ORDER))
    print(f"{'all':52s}{sum(total.values()):>14d}" + ''.join(f"{total.get(o, 0):>14d}" for o in ORDER))
    for title, pick, show in (("RUNS WITHOUT A MESSAGE (a value in this list can be a value that the setting allows)", 'runs without a message', False),
                              ("STOPS WITH AN ERROR OF PYTHON OR OF TORCH", 'with an error of Python or of torch', True),
                              ("STOPS WITH A REASON AFTER THE TRAINING HAS STARTED", 'stops after the training has started, with a reason', True)):
        print(f"\n{title}")
        groups = collections.OrderedDict()
        for r in rows:
            if outcome(r).endswith(pick) or outcome(r) == pick:
                key = (r['place'], r['name'], (r.get('error') or '') + ': ' + (r.get('message') or '')[:110] if show else '')
                groups.setdefault(key, []).append(r['value'] + ('' if show or r.get('estimate') is not None or r['part'] in ('own_args',) else ' (no estimate)'))
        for (place, name, text), values in groups.items():
            print(f"  {place}.{name} = {', '.join(values)[:150]}" + (f"\n      {text}" if show else ''))
