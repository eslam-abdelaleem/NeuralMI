"""Every setting of every group and of every record at float('inf') (F-57 of plan/part2/6_audit_fixes.md).

F-20 gave every value of a call one check. Its field "Change" asked that every number is finite. This script gives
each setting of nmi.Model, nmi.Training, nmi.Evaluation, nmi.Split, nmi.Output, nmi.Preprocessing, nmi.Rigorous,
nmi.Permutation, nmi.Estimator and of the three records the value float('inf') and notes whether the call runs. A
setting of a group runs in a call that trains one small network for one epoch. A setting of a record runs in
create_dataset.

    python plan/part2/established/every_setting_at_infinity.py record FILE      (set PYTHONPATH to a clone for another commit)
    python plan/part2/established/every_setting_at_infinity.py compare FILE FILE

`record` takes about 80 seconds. `compare` lists the settings that run in the first record and stop in the second.

The lines below compare commit b542968, before the 53 commits of 14 Dec 2026, with 12369ec. On b542968, 46 of 145
settings ran with float('inf'). On 12369ec none of 146 runs. Most of the 46 have no meaning at infinity, as a
learning rate, a share with a bound of 1 or a list of names. Each message is cut after 110 characters.

46 settings run in the first record and stop in the second
nmi.Model(mi_weight=inf) | ValueError: nmi.Model(mi_weight=...) must be a finite number of at least 0.0. It is inf.
nmi.Model(reconstruction_weight=inf) | ValueError: nmi.Model(reconstruction_weight=...) must be a finite number of at least 0.0. It is inf.
nmi.Model(reconstruction_weight_x=inf) | ValueError: nmi.Model(reconstruction_weight_x=...) must be a finite number of at least 0.0 or None. It is inf.
nmi.Model(reconstruction_weight_y=inf) | ValueError: nmi.Model(reconstruction_weight_y=...) must be a finite number of at least 0.0 or None. It is inf.
nmi.Training(learning_rate=inf) | ValueError: nmi.Training(learning_rate=...) must be a finite number of at least 0.0. It is inf.
nmi.Training(min_improvement_fraction=inf) | ValueError: nmi.Training(min_improvement_fraction=...) must be a finite number of at least 0.0. It is inf.
nmi.Training(learning_rate_factor_head=inf) | ValueError: nmi.Training(learning_rate_factor_head=...) must be a finite number of at least 0.0 or None. It is inf.
nmi.Training(max_gradient_norm=inf) | ValueError: nmi.Training(max_gradient_norm=...) must be a finite number of at least 0.0 or None. It is inf.
nmi.Evaluation(peak_fraction=inf) | ValueError: nmi.Evaluation(peak_fraction=...) must be a finite number of at least 0.0 and at most 1.0. It is inf.
nmi.Evaluation(resolved_above_noise=inf) | ValueError: nmi.Evaluation(resolved_above_noise=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(above_zero_se=inf) | ValueError: nmi.Evaluation(above_zero_se=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(band_within_se=inf) | ValueError: nmi.Evaluation(band_within_se=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(flat_top_change_fraction=inf) | ValueError: nmi.Evaluation(flat_top_change_fraction=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(too_fast_fall_noise=inf) | ValueError: nmi.Evaluation(too_fast_fall_noise=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(still_rising_noise=inf) | ValueError: nmi.Evaluation(still_rising_noise=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(warn_ceiling_fraction_above=inf) | ValueError: nmi.Evaluation(warn_ceiling_fraction_above=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(saturated_above_ceiling_fraction=inf) | ValueError: nmi.Evaluation(saturated_above_ceiling_fraction=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(warn_held_out_shortfall_above=inf) | ValueError: nmi.Evaluation(warn_held_out_shortfall_above=...) must be a finite number of at least 0.0. It is inf.
nmi.Evaluation(warn_saturated_epoch_fraction_above=inf) | ValueError: nmi.Evaluation(warn_saturated_epoch_fraction_above=...) must be a finite number of at least 0.0 and at most 1.
nmi.Evaluation(warn_error_amplification_above=inf) | ValueError: nmi.Evaluation(warn_error_amplification_above=...) must be a finite number of at least 1.0. It is inf.
nmi.Preprocessing(warn_scale_factor_above=inf) | ValueError: nmi.Preprocessing(warn_scale_factor_above=...) must be a finite number of at least 1.0. It is inf.
nmi.Preprocessing(warn_predictable_fraction_above=inf) | ValueError: nmi.Preprocessing(warn_predictable_fraction_above=...) must be a finite number of at least 0.0 and at most 1.0
nmi.Preprocessing(warn_scale_spread_above=inf) | ValueError: nmi.Preprocessing(warn_scale_spread_above=...) must be a finite number of at least 1.0. It is inf.
nmi.Preprocessing(warn_offset_above=inf) | ValueError: nmi.Preprocessing(warn_offset_above=...) must be a finite number of at least 1.0. It is inf.
nmi.Preprocessing(warn_heavy_tail_above=inf) | ValueError: nmi.Preprocessing(warn_heavy_tail_above=...) must be a finite number of at least 0.0. It is inf.
nmi.Preprocessing(warn_constant_fraction_above=inf) | ValueError: nmi.Preprocessing(warn_constant_fraction_above=...) must be a finite number of at least 0.0 and at most 1.0. I
nmi.Rigorous(max_fit_curvature_t=inf) | ValueError: nmi.Rigorous(max_fit_curvature_t=...) must be a finite number above 0.0. It is inf.
nmi.Rigorous(warn_residual_above=inf) | ValueError: nmi.Rigorous(warn_residual_above=...) must be a finite number of at least 0.0. It is inf.
nmi.Rigorous(warn_leverage_above=inf) | ValueError: nmi.Rigorous(warn_leverage_above=...) must be a finite number of at least 0.0. It is inf.
nmi.Rigorous(max_failed_fraction=inf) | ValueError: nmi.Rigorous(max_failed_fraction=...) must be a finite number of at least 0.0 and at most 1.0. It is inf.
nmi.Continuous(warn_period_deviation_above=inf) | ValueError: nmi.Continuous(warn_period_deviation_above=...) of 'x' must be a finite number of at least 0.0. It is inf.
nmi.Continuous(gap_factor=inf) | ValueError: nmi.Continuous(gap_factor=...) of 'x' must be a finite number of at least 1.0. It is inf.
nmi.Continuous(warn_bridged_fraction_above=inf) | ValueError: nmi.Continuous(warn_bridged_fraction_above=...) of 'x' must be a finite number of at least 0.0 and at most 1.0
nmi.Continuous(channel_names=inf) | ValueError: nmi.Continuous(channel_names=...) of 'x' must be a list of 2 names, one for each channel. It is inf.
nmi.Spikes(convert_counts_to_rates=inf) | TypeError: nmi.Spikes(convert_counts_to_rates=...) of 'x' must be True or False. It is inf.
nmi.Spikes(padding_value=inf) | ValueError: nmi.Spikes(padding_value=...) of 'x' must be a finite number. It is inf.
nmi.Spikes(duration=inf) | ValueError: nmi.Spikes(duration=...) of 'x' must be a finite number above 0.0. It is inf.
nmi.Spikes(drop_empty_windows=inf) | TypeError: nmi.Spikes(drop_empty_windows=...) of 'x' must be True or False. It is inf.
nmi.Spikes(drop_bursty_neurons=inf) | TypeError: nmi.Spikes(drop_bursty_neurons=...) of 'x' must be True or False. It is inf.
nmi.Spikes(burst_factor=inf) | ValueError: nmi.Spikes(burst_factor=...) of 'x' must be a finite number above 0.0. It is inf.
nmi.Spikes(warn_window_start_spike_fraction_above=inf) | ValueError: nmi.Spikes(warn_window_start_spike_fraction_above=...) of 'x' must be a finite number of at least 0.0 and at m
nmi.Spikes(start_pad_fraction=inf) | ValueError: nmi.Spikes(start_pad_fraction=...) of 'x' must be a finite number of at least 0.0 and at most 1.0. It is inf.
nmi.Spikes(channel_names=inf) | ValueError: nmi.Spikes(channel_names=...) of 'x' must be a list of 1 name, one for each channel. It is inf.
nmi.Categorical(min_coverage_fraction=inf) | ValueError: nmi.Categorical(min_coverage_fraction=...) of 'x' must be a finite number of at least 0.0 and at most 1.0. It 
nmi.Categorical(warn_encoding_width_above=inf) | TypeError: nmi.Categorical(warn_encoding_width_above=...) of 'x' must be a whole number of at least 0. It is inf.
nmi.Categorical(channel_names=inf) | ValueError: nmi.Categorical(channel_names=...) of 'x' must be a list of 1 name, one for each channel. It is inf.
"""
import json
import sys
import warnings

import numpy as np

import neural_mi as nmi


def outcomes():
    def fields(cls):
        names = []
        for klass in reversed(cls.__mro__):
            names += [n for n in getattr(klass, '__annotations__', {}) if not n.startswith('_')]
        return list(dict.fromkeys(names))
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2)); y = x + rng.standard_normal((300, 2))
    spikes = [np.sort(rng.uniform(0, 30, 200))]
    inf = float('inf')
    q = dict(show_progress=False, verbose=False, seed=0, device='cpu')
    small = dict(embedding_dim=4, hidden_dim=8, n_layers=1)
    def outcome(call):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                call(); return 'runs'
            except Exception as e:
                return f"{type(e).__name__}: {' '.join(str(e).split())[:110]}"
    out = {}
    def train(**more):
        args = dict(model=nmi.Model(**small), training=nmi.Training(max_epochs=1))
        args.update(more)
        return nmi.mi(x, y, **args, **q)
    for f in fields(nmi.Model):
        out[f"nmi.Model({f}=inf)"] = outcome(lambda: train(model=nmi.Model(**{**small, f: inf})))
    for f in fields(nmi.Training):
        out[f"nmi.Training({f}=inf)"] = outcome(lambda: train(training=nmi.Training(**{'max_epochs': 1, f: inf})))
    for name, cls in (('evaluation', nmi.Evaluation), ('split', nmi.Split), ('output', nmi.Output), ('preprocessing', nmi.Preprocessing)):
        for f in fields(cls):
            out[f"nmi.{cls.__name__}({f}=inf)"] = outcome(lambda: train(**{name: cls(**{f: inf})}))
    for f in fields(nmi.Rigorous):
        out[f"nmi.Rigorous({f}=inf)"] = outcome(lambda: train(rigorous=nmi.Rigorous(**{'n_chunks': [1, 2], f: inf})))
    for f in fields(nmi.Permutation):
        out[f"nmi.Permutation({f}=inf)"] = outcome(lambda: nmi.mi(x, y, estimator=nmi.Estimator('gaussian'), permutation=nmi.Permutation(**{'n_permutations': 3, f: inf}), **q))
    for f in fields(nmi.Estimator):
        for est in ('infonce', 'smile', 'ksg', 'gaussian'):
            if f in ('name', 'estimator'): continue
            call = (lambda: train(estimator=nmi.Estimator(est, **{f: inf}))) if est in ('infonce', 'smile') else (lambda: nmi.mi(x, y, estimator=nmi.Estimator(est, **{f: inf}), **q))
            out[f"nmi.Estimator('{est}', {f}=inf)"] = outcome(call)
    for cls, data, more in ((nmi.Continuous, x, dict(sample_rate=100)), (nmi.Spikes, spikes, {}), (nmi.Categorical, (x[:, 0] > 0).astype(int), dict(sample_rate=100))):
        for f in fields(cls):
            if f in ('data', 'timestamps'): continue
            def call():
                a = cls(data, **{**more, f: inf})
                b = nmi.Continuous(y, sample_rate=100) if cls is not nmi.Spikes else nmi.Spikes(spikes)
                return nmi.data.create_dataset(a, b, window_size=0.05 if cls is not nmi.Spikes else 1.0)
            out[f"nmi.{cls.__name__}({f}=inf)"] = outcome(call)
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        found = outcomes()
        json.dump(found, open(sys.argv[2], 'w'), indent=0)
        print(len(found), 'settings |', sum(value == 'runs' for value in found.values()), "run with float('inf')")
    else:
        first, second = (json.load(open(path)) for path in sys.argv[2:4])
        stopped = [key for key in first if key in second and first[key] == 'runs' and second[key] != 'runs']
        print(len(stopped), 'settings run in the first record and stop in the second')
        for key in stopped:
            print(f"{key} | {second[key]}")
