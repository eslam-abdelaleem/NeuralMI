import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
x,y,w = make_data()
S = spikes(); sx, sy = S
sw, _ = spikes(seed=5)
kind = sys.argv[1]; funcs = sys.argv[2:]
if kind == 'plain':
    X, Y, Wc, lagn, lags = x, y, w, 1, [0, 1, 2]
elif kind == 'cont':
    X = nmi.Continuous(x, sample_rate=100, channel_names=['a','b','c']); Y = nmi.Continuous(y, sample_rate=100, channel_names=['p','q','r']); Wc = nmi.Continuous(w, sample_rate=100)
    lagn, lags = 0.01, [0, 0.01, 0.02]
else:
    X = nmi.Spikes(sx, bin_size=0.1, drop_empty_windows=False); Y = nmi.Spikes(sy, bin_size=0.1, drop_empty_windows=False); Wc = nmi.Spikes(sw, bin_size=0.1, drop_empty_windows=False)
    lagn, lags = 0.1, [0, 0.1, 0.2]
P = lambda f, c: f'{f}/{kind}/{c}'
def common(f, fn, sig, extra, hw_key='history_window', hw=2, hws=(2,3), multi=False, eq=True):
    cell(P(f,'base'), fn, **sig, **{hw_key: hw}, **extra, expect_rows=1)
    cell(P(f,'hw_list'), fn, **sig, **{hw_key: list(hws)}, **extra, expect_rows=len(hws), expect_cols=[hw_key])
    cell(P(f,'stride'), fn, **sig, **{hw_key: hw}, **extra, stride=2, expect_rows=1)
    cell(P(f,'rigorous'), fn, **sig, **{hw_key: hw}, **extra, rigorous=nmi.Rigorous(n_chunks=[1,2,3]), expect_rows=1, expect_cols=['estimate_error'])
    cell(P(f,'permutation'), fn, **sig, **{hw_key: hw}, **extra, permutation=nmi.Permutation(n_permutations=5), expect_rows=1, expect_cols=['p_value'])
    cell(P(f,'grid_nn'), fn, **sig, **{hw_key: hw}, **extra, sweep_grid={'n_neighbors':[3,5]}, expect_rows=2, expect_cols=['n_neighbors'])
    cell(P(f,'repeats2'), fn, **sig, **{hw_key: hw}, **extra, n_repeats=2, expect_rows=1)
    cell(P(f,'equalize'), fn, **sig, **{hw_key: list(hws)}, **extra, equalize_rows=True, expect_rows=len(hws))
    cell(P(f,'rigorous_perm'), fn, **sig, **{hw_key: hw}, **extra, rigorous=nmi.Rigorous(n_chunks=[1,2]), permutation=nmi.Permutation(n_permutations=3), expect_rows=1)
for f in funcs:
    if f == 'ais':
        common(f, nmi.active_information_storage, dict(x=X), {})
        cell(P(f,'fw_list'), nmi.active_information_storage, x=X, history_window=2, future_window=[1,2], expect_rows=2)
    elif f == 'pi':
        common(f, nmi.predictive_information, dict(x=X), {})
        cell(P(f,'fw'), nmi.predictive_information, x=X, history_window=2, future_window=3, expect_rows=1)
        cell(P(f,'fw_list'), nmi.predictive_information, x=X, history_window=2, future_window=[2,3], expect_rows=2)
    elif f == 'cpi':
        common(f, nmi.cross_predictive_information, dict(source=X, target=Y), {})
        cell(P(f,'fw_list'), nmi.cross_predictive_information, source=X, target=Y, history_window=2, future_window=[2,3], expect_rows=2)
    elif f in ('te', 'cte'):
        fn = nmi.transfer_entropy if f == 'te' else nmi.conditional_transfer_entropy
        extra = {} if f == 'te' else dict(given=Wc)
        sig = dict(source=X, target=Y)
        common(f, fn, sig, extra)
        cell(P(f,'both'), fn, **sig, **extra, history_window=2, both_directions=True, expect_rows=1, expect_cols=['estimate_reverse_mean'])
        cell(P(f,'both_rig'), fn, **sig, **extra, history_window=2, both_directions=True, rigorous=nmi.Rigorous(n_chunks=[1,2]), expect_rows=1, expect_cols=['estimate_reverse_mean'])
        cell(P(f,'both_perm'), fn, **sig, **extra, history_window=2, both_directions=True, permutation=nmi.Permutation(n_permutations=5), expect_rows=1, expect_cols=['p_value'])
        cell(P(f,'fw_list'), fn, **sig, **extra, history_window=2, future_window=[1,2], expect_rows=2)
        cell(P(f,'lag_num'), fn, **sig, **extra, history_window=2, lag=lagn, expect_rows=1)
        cell(P(f,'lag_list'), fn, **sig, **extra, history_window=2, lag=lags, expect_rows=3, expect_cols=['lag'])
        cell(P(f,'lag_both'), fn, **sig, **extra, history_window=2, lag=lags, both_directions=True, expect_rows=3)
        cell(P(f,'grid_lag'), fn, **sig, **extra, history_window=2, sweep_grid={'lag': lags}, expect_rows=3)
        cell(P(f,'equalize_lag'), fn, **sig, **extra, history_window=2, lag=lags, equalize_rows=True, expect_rows=3)
        cell(P(f,'pair_x'), fn, x=X, **extra, history_window=2, pairwise=True, expect_rows=3, expect_cols=['channel_source','channel_target'])
        cell(P(f,'pair_x_both'), fn, x=X, **extra, history_window=2, pairwise=True, both_directions=True, expect_rows=3)
        cell(P(f,'pair_st'), fn, **sig, **extra, history_window=2, pairwise=True, expect_rows=9, expect_cols=['channel_source','channel_target'])
        cell(P(f,'pair_list'), fn, **sig, **extra, history_window=2, pairwise=[(0,1),(1,2)], expect_rows=2)
        cell(P(f,'pair_lag'), fn, **sig, **extra, history_window=2, pairwise=[(0,1),(1,2)], lag=lags[:2], expect_rows=4)
        cell(P(f,'pair_rig'), fn, **sig, **extra, history_window=2, pairwise=[(0,1),(1,2)], rigorous=nmi.Rigorous(n_chunks=[1,2]), expect_rows=2)
        cell(P(f,'pair_perm'), fn, **sig, **extra, history_window=2, pairwise=[(0,1),(1,2)], permutation=nmi.Permutation(n_permutations=5), expect_rows=2)
        cell(P(f,'x_single'), fn, x=X, **extra, history_window=2, expect_rows=1) if False else None
    elif f == 'mir':
        common(f, nmi.mi_rate, dict(x=X, y=Y), dict(half_window_x=3))
        cell(P(f,'hx_list'), nmi.mi_rate, x=X, y=Y, history_window=2, half_window_x=[2,3], expect_rows=2)
        cell(P(f,'hw0'), nmi.mi_rate, x=X, y=Y, history_window=0, half_window_x=3, expect_rows=1)
        cell(P(f,'both_list'), nmi.mi_rate, x=X, y=Y, history_window=[1,2], half_window_x=[2,3], expect_rows=4)
    elif f == 'ie':
        common(f, nmi.instantaneous_exchange, dict(x=X, y=Y), {})
    elif f == 'dir':
        common(f, nmi.directed_information_rate, dict(source=X, target=Y), {})
dump(f'ot_{kind}_' + '_'.join(funcs))
