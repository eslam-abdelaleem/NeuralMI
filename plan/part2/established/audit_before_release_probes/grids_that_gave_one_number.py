"""R13: the estimates of each configuration of the grids that the check of a grid refuses since the step F-67. On the
code of that step and after it each call stops with "sweep_grid varies ..., but nothing in this call reads ...". The
output below is of the code before the step (commit 595ce86), where the calls ran. Each line gives the estimates of
the configurations in the order of the result. Every value of a key gives one number.

random split, grid n_test_blocks                          | [0.005085, 0.005085]
grid split_method random only, n_test_blocks              | [0.005085, 0.005085]
random split, grid split_gap_fraction                     | [0.005085, 0.005085]
ksg, grid train_fraction                                  | [1.100249, 1.100249]
ksg, grid split_method                                    | [1.100249, 1.100249]
custom indices, grid train_fraction                       | [0.004141, 0.004141]
grid estimator ksg, embedding_dim                         | [1.100249, 1.100249]
grid estimator ksg+gaussian, embedding_dim                | [1.100249, 1.100249, 1.832917, 1.832917]
fixed infonce, grid estimator ksg, embedding_dim          | [1.100249, 1.100249]
grid estimator ksg, max_epochs                            | [1.100249, 1.100249]
grid estimator ksg, train_fraction                        | [1.100249, 1.100249]
conditional_mi, ksg, grid train_fraction                  | [0.937133, 0.937133]
te, random split, grid n_test_blocks                      | [0.0, 0.0]
te, grid estimator ksg, embedding_dim                     | [0.0115, 0.0115]
custom, grid estimator ksg, max_epochs                    | [0.0, 0.0]
rigorous, ksg, grid train_fraction                        | [1.283042, 1.283042]
window list, ksg, grid train_fraction                     | [1.024829, 1.024829, 0.603978, 0.603978]
"""
import warnings
import numpy as np
import neural_mi as nmi

warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
x = rng.normal(size=(300, 4)); y = x + rng.normal(size=(300, 4)); z = rng.normal(size=(300, 2))
Q = dict(show_progress=False, seed=0, verbose=False)
T = nmi.Training(max_epochs=1, batch_size=64)
KSG = nmi.Estimator('ksg')

def show(label, fn):
    try:
        frame = fn().dataframe
        column = 'estimate_mean' if 'estimate_mean' in frame else 'estimate'
        print(f"{label:<58}| {[round(float(v), 6) for v in frame[column]]}")
    except Exception as e:
        print(f"{label:<58}| {type(e).__name__} {str(e)[:120]}")

show("random split, grid n_test_blocks", lambda: nmi.mi(x, y, split=nmi.Split(split_method='random'), training=T, sweep_grid={'n_test_blocks': [3, 5]}, **Q))
show("grid split_method random only, n_test_blocks", lambda: nmi.mi(x, y, training=T, sweep_grid={'split_method': ['random'], 'n_test_blocks': [3, 5]}, **Q))
show("random split, grid split_gap_fraction", lambda: nmi.mi(x, y, split=nmi.Split(split_method='random'), training=T, sweep_grid={'split_gap_fraction': [0.0, 0.1]}, **Q))
show("ksg, grid train_fraction", lambda: nmi.mi(x, y, estimator=KSG, sweep_grid={'train_fraction': [0.7, 0.9]}, **Q))
show("ksg, grid split_method", lambda: nmi.mi(x, y, estimator=KSG, sweep_grid={'split_method': ['blocked', 'random']}, **Q))
show("custom indices, grid train_fraction", lambda: nmi.mi(x, y, training=T, split=nmi.Split(train_indices=np.arange(200), test_indices=np.arange(200, 300)), sweep_grid={'train_fraction': [0.7, 0.9]}, **Q))
show("grid estimator ksg, embedding_dim", lambda: nmi.mi(x, y, sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]}, **Q))
show("grid estimator ksg+gaussian, embedding_dim", lambda: nmi.mi(x, y, sweep_grid={'estimator': ['ksg', 'gaussian'], 'embedding_dim': [8, 16]}, **Q))
show("fixed infonce, grid estimator ksg, embedding_dim", lambda: nmi.mi(x, y, estimator=nmi.Estimator('infonce'), sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]}, **Q))
show("grid estimator ksg, max_epochs", lambda: nmi.mi(x, y, sweep_grid={'estimator': ['ksg'], 'max_epochs': [1, 2]}, **Q))
show("grid estimator ksg, train_fraction", lambda: nmi.mi(x, y, sweep_grid={'estimator': ['ksg'], 'train_fraction': [0.7, 0.9]}, **Q))
show("conditional_mi, ksg, grid train_fraction", lambda: nmi.conditional_mi(x, y, given=z, estimator=KSG, sweep_grid={'train_fraction': [0.7, 0.9]}, **Q))
show("te, random split, grid n_test_blocks", lambda: nmi.transfer_entropy(source=x, target=y, history_window=1, training=T, split=nmi.Split(split_method='random'), sweep_grid={'n_test_blocks': [3, 5]}, **Q))
show("te, grid estimator ksg, embedding_dim", lambda: nmi.transfer_entropy(source=x, target=y, history_window=1, sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]}, **Q))
show("custom, grid estimator ksg, max_epochs", lambda: nmi.custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]}, sweep_grid={'estimator': ['ksg'], 'max_epochs': [1, 2]}, **Q))
show("rigorous, ksg, grid train_fraction", lambda: nmi.mi(x, y, estimator=KSG, rigorous=nmi.Rigorous(n_chunks=[1, 2]), sweep_grid={'train_fraction': [0.7, 0.9]}, **Q))
show("window list, ksg, grid train_fraction", lambda: nmi.mi(x, y, window_size=[2, 4], estimator=KSG, sweep_grid={'train_fraction': [0.7, 0.9]}, **Q))
