import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
x,y,w = make_data()
sx, sy = spikes()
names=['a','b','c']
KINDS = {
 'plain': dict(x=x, y=y, win=5, step=2, lag=1, lags=[0,1,2], wins=[4,6]),
 'cont': dict(x=nmi.Continuous(x, sample_rate=100, channel_names=names), y=nmi.Continuous(y, sample_rate=100, channel_names=['p','q','r']), win=0.05, step=0.02, lag=0.01, lags=[0,0.01,0.02], wins=[0.04,0.06]),
 'spk': dict(x=nmi.Spikes(sx, bin_size=0.1), y=nmi.Spikes(sy, bin_size=0.1), win=0.5, step=0.2, lag=0.1, lags=[0,0.1,0.2], wins=[0.4,0.6]),
}
only = sys.argv[1:] 
for k, d in KINDS.items():
    if only and k not in only: continue
    X, Y = d['x'], d['y']
    W = dict(window_size=d['win']) if k != 'plain' else {}
    P = f'mi/{k}/'
    cell(P+'base', nmi.mi, x=X, y=Y, window_size=d['win'], expect_rows=1)
    cell(P+'nowin', nmi.mi, x=X, y=Y, expect_rows=1) if k=='plain' else None
    cell(P+'lag_num', nmi.mi, x=X, y=Y, window_size=d['win'], lag=d['lag'], expect_rows=1)
    cell(P+'lag_list', nmi.mi, x=X, y=Y, window_size=d['win'], lag=d['lags'], expect_rows=3, expect_cols=['lag'])
    cell(P+'step_size', nmi.mi, x=X, y=Y, window_size=d['win'], step_size=d['step'], expect_rows=1)
    cell(P+'step_fraction', nmi.mi, x=X, y=Y, window_size=d['win'], step_fraction=0.5, expect_rows=1)
    cell(P+'pair_xy', nmi.mi, x=X, y=Y, window_size=d['win'], pairwise=True, expect_rows=9, expect_cols=['channel_x','channel_y'])
    cell(P+'pair_x', nmi.mi, x=X, window_size=d['win'], pairwise=True, expect_rows=3, expect_cols=['channel_x','channel_y'])
    cell(P+'pair_list', nmi.mi, x=X, y=Y, window_size=d['win'], pairwise=[(0,1),(1,2)], expect_rows=2)
    cell(P+'pair_x_lag', nmi.mi, x=X, window_size=d['win'], pairwise=True, lag=d['lags'], expect_rows=9)
    cell(P+'pair_xy_lag', nmi.mi, x=X, y=Y, window_size=d['win'], pairwise=[(0,1),(1,2)], lag=d['lags'][:2], expect_rows=4)
    cell(P+'rigorous', nmi.mi, x=X, y=Y, window_size=d['win'], rigorous=nmi.Rigorous(n_chunks=[1,2,3]), expect_rows=1, expect_cols=['estimate_error'])
    cell(P+'rigorous_true', nmi.mi, x=X, y=Y, window_size=d['win'], rigorous=True, expect_rows=1)
    cell(P+'permutation', nmi.mi, x=X, y=Y, window_size=d['win'], permutation=nmi.Permutation(n_permutations=5), expect_rows=1, expect_cols=['p_value'])
    cell(P+'permutation_block', nmi.mi, x=X, y=Y, window_size=d['win'], permutation=nmi.Permutation(n_permutations=5, shuffle_method='block'), expect_rows=1, expect_cols=['p_value'])
    cell(P+'permutation_lag', nmi.mi, x=X, y=Y, window_size=d['win'], permutation=nmi.Permutation(n_permutations=5), lag=d['lags'], expect_rows=3, expect_cols=['p_value'])
    cell(P+'permutation_pairxy', nmi.mi, x=X, y=Y, window_size=d['win'], permutation=nmi.Permutation(n_permutations=5), pairwise=[(0,1),(1,2)], expect_rows=2, expect_cols=['p_value'])
    cell(P+'rigorous_lag', nmi.mi, x=X, y=Y, window_size=d['win'], rigorous=nmi.Rigorous(n_chunks=[1,2]), lag=d['lags'][:2], expect_rows=2)
    cell(P+'rigorous_pair', nmi.mi, x=X, y=Y, window_size=d['win'], rigorous=nmi.Rigorous(n_chunks=[1,2]), pairwise=[(0,1),(1,2)], expect_rows=2)
    cell(P+'rigorous_perm', nmi.mi, x=X, y=Y, window_size=d['win'], rigorous=nmi.Rigorous(n_chunks=[1,2]), permutation=nmi.Permutation(n_permutations=3), expect_rows=1)
    cell(P+'grid_nn', nmi.mi, x=X, y=Y, window_size=d['win'], sweep_grid={'n_neighbors':[3,5]}, expect_rows=2, expect_cols=['n_neighbors'])
    cell(P+'grid_window', nmi.mi, x=X, y=Y, sweep_grid={'window_size': d['wins']}, expect_rows=2, expect_cols=['window_size'])
    cell(P+'grid_lag', nmi.mi, x=X, y=Y, window_size=d['win'], sweep_grid={'lag': d['lags']}, expect_rows=3, expect_cols=['lag'])
    cell(P+'grid_2d', nmi.mi, x=X, y=Y, window_size=d['win'], sweep_grid={'n_neighbors':[3,5], 'lag': d['lags'][:2]}, expect_rows=4)
    cell(P+'repeats2', nmi.mi, x=X, y=Y, window_size=d['win'], n_repeats=2, expect_rows=1)
    cell(P+'repeats2_grid', nmi.mi, x=X, y=Y, window_size=d['win'], n_repeats=2, sweep_grid={'n_neighbors':[3,5]}, expect_rows=2)
    cell(P+'equalize_lag', nmi.mi, x=X, y=Y, window_size=d['win'], lag=d['lags'], equalize_rows=True, expect_rows=3)
    cell(P+'equalize_window', nmi.mi, x=X, y=Y, sweep_grid={'window_size': d['wins']}, equalize_rows=True, expect_rows=2)
dump('mi_' + '_'.join(only or ['all']))
