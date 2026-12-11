import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
x,y,w = make_data()
S = spikes(); sx, sy = S
sw, _ = spikes(seed=5)
kind = sys.argv[1]; funcs = sys.argv[2:]
names=['a','b','c']
if kind == 'plain':
    X, Y, Wc, d = x, y, w, dict(win=5, step=2, lag=1, lags=[0,1,2], wins=[4,6])
elif kind == 'cont':
    X = nmi.Continuous(x, sample_rate=100, channel_names=names); Y = nmi.Continuous(y, sample_rate=100, channel_names=['p','q','r']); Wc = nmi.Continuous(w, sample_rate=100)
    d = dict(win=0.05, step=0.02, lag=0.01, lags=[0,0.01,0.02], wins=[0.04,0.06])
else:
    X = nmi.Spikes(sx, bin_size=0.1); Y = nmi.Spikes(sy, bin_size=0.1); Wc = nmi.Spikes(sw, bin_size=0.1)
    d = dict(win=0.5, step=0.2, lag=0.1, lags=[0,0.1,0.2], wins=[0.4,0.6])
P = lambda f, c: f'{f}/{kind}/{c}'
R2 = nmi.Rigorous(n_chunks=[1,2]); PM = nmi.Permutation(n_permutations=5)
for f in funcs:
    if f == 'cmi':
        fn = nmi.conditional_mi; g = dict(x=X, y=Y, given=Wc, window_size=d['win'])
        cell(P(f,'base'), fn, **g, expect_rows=1)
        cell(P(f,'lag_num'), fn, **g, lag=d['lag'], expect_rows=1)
        cell(P(f,'lag_list'), fn, **g, lag=d['lags'], expect_rows=3, expect_cols=['lag'])
        cell(P(f,'step'), fn, **g, step_size=d['step'], expect_rows=1)
        cell(P(f,'step_frac'), fn, **g, step_fraction=0.5, expect_rows=1)
        cell(P(f,'pair_xy'), fn, **g, pairwise=True, expect_rows=9)
        cell(P(f,'pair_list'), fn, **g, pairwise=[(0,1),(1,2)], expect_rows=2)
        cell(P(f,'pair_lag'), fn, **g, pairwise=[(0,1),(1,2)], lag=d['lags'][:2], expect_rows=4)
        cell(P(f,'rigorous'), fn, **g, rigorous=R2, expect_rows=1, expect_cols=['estimate_error'])
        cell(P(f,'permutation'), fn, **g, permutation=PM, expect_rows=1, expect_cols=['p_value'])
        cell(P(f,'rig_perm'), fn, **g, rigorous=R2, permutation=nmi.Permutation(n_permutations=3), expect_rows=1)
        cell(P(f,'grid_nn'), fn, **g, sweep_grid={'n_neighbors':[3,5]}, expect_rows=2)
        cell(P(f,'grid_lag'), fn, **g, sweep_grid={'lag': d['lags']}, expect_rows=3)
        cell(P(f,'repeats2'), fn, **g, n_repeats=2, expect_rows=1)
        cell(P(f,'equalize_lag'), fn, **g, lag=d['lags'], equalize_rows=True, expect_rows=3)
        g2 = dict(x=X, y=Y, given=Wc)
        cell(P(f,'grid_window'), fn, **g2, sweep_grid={'window_size': d['wins']}, expect_rows=2)
        cell(P(f,'equalize_window'), fn, **g2, sweep_grid={'window_size': d['wins']}, equalize_rows=True, expect_rows=2)
        cell(P(f,'pair_perm'), fn, **g, pairwise=[(0,1),(1,2)], permutation=PM, expect_rows=2)
    elif f == 'ii':
        fn = nmi.interaction_information; g = dict(x=X, y=Y, w=Wc, window_size=d['win'])
        cell(P(f,'base'), fn, **g, expect_rows=1)
        cell(P(f,'step'), fn, **g, step_size=d['step'], expect_rows=1)
        cell(P(f,'step_frac'), fn, **g, step_fraction=0.5, expect_rows=1)
        cell(P(f,'rigorous'), fn, **g, rigorous=R2, expect_rows=1)
        cell(P(f,'permutation'), fn, **g, permutation=PM, expect_rows=1)
        cell(P(f,'grid_nn'), fn, **g, sweep_grid={'n_neighbors':[3,5]}, expect_rows=2)
        cell(P(f,'repeats2'), fn, **g, n_repeats=2, expect_rows=1)
        g2 = dict(x=X, y=Y, w=Wc)
        cell(P(f,'grid_window'), fn, **g2, sweep_grid={'window_size': d['wins']}, expect_rows=2)
        cell(P(f,'equalize_window'), fn, **g2, sweep_grid={'window_size': d['wins']}, equalize_rows=True, expect_rows=2)
        cell(P(f,'rig_perm'), fn, **g, rigorous=R2, permutation=nmi.Permutation(n_permutations=3), expect_rows=1)
dump(f'oth_{kind}_' + '_'.join(funcs))
