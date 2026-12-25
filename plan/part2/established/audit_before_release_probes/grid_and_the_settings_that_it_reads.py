"""R13 and R14: what a call with a grid refuses as a key that nothing reads, and which fixed settings it reports as
settings without effect. Each line gives the warning about settings without effect, then the refusal or the estimates."""
import warnings
import numpy as np
import neural_mi as nmi

rng = np.random.default_rng(0)
x = rng.normal(size=(300, 4)); y = x + rng.normal(size=(300, 4))
rows3 = rng.normal(size=(300, 2, 8))
Q = dict(show_progress=False, seed=0, verbose=False)
T = nmi.Training(max_epochs=1, batch_size=64)

def show(label, **call):
    signals = call.pop('signals', (x, y))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            r = nmi.mi(*signals, **call, **Q)
            out = f"runs, {len(r.dataframe)} rows"
        except Exception as e:
            out = f"{type(e).__name__} {str(e)[:230]}"
    said = [str(w.message) for w in caught if 'have no effect in this call' in str(w.message)]
    print(f"{label:<66}| warns: {said[0][61:330] if said else '-'}\n{'':<66}| {out}")

KSG, NCE = nmi.Estimator('ksg'), nmi.Estimator('infonce')
# --- R13: the keys of the grid ---
show("ksg, grid n_layers", estimator=KSG, sweep_grid={'n_layers': [1, 2]})
show("random split, grid n_test_blocks", split=nmi.Split(split_method='random'), training=T, sweep_grid={'n_test_blocks': [3, 5]})
show("blocked split, grid n_test_blocks", split=nmi.Split(split_method='blocked'), training=T, sweep_grid={'n_test_blocks': [3, 5]})
show("no split, grid n_test_blocks", training=T, sweep_grid={'n_test_blocks': [3, 5]})
show("grid split_method both, n_test_blocks", training=T, sweep_grid={'split_method': ['blocked', 'random'], 'n_test_blocks': [3, 5]})
show("grid split_method random only, n_test_blocks", training=T, sweep_grid={'split_method': ['random'], 'n_test_blocks': [3, 5]})
show("random split, grid split_gap_fraction", split=nmi.Split(split_method='random'), training=T, sweep_grid={'split_gap_fraction': [0.0, 0.1]})
show("ksg, grid train_fraction", estimator=KSG, sweep_grid={'train_fraction': [0.7, 0.9]})
show("ksg, grid split_method", estimator=KSG, sweep_grid={'split_method': ['blocked', 'random']})
show("infonce, grid train_fraction", training=T, sweep_grid={'train_fraction': [0.7, 0.9]})
show("custom indices, grid train_fraction", training=T, split=nmi.Split(train_indices=np.arange(200), test_indices=np.arange(200, 300)), sweep_grid={'train_fraction': [0.7, 0.9]})
show("grid estimator ksg, embedding_dim", sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]})
show("grid estimator ksg+gaussian, embedding_dim", sweep_grid={'estimator': ['ksg', 'gaussian'], 'embedding_dim': [8, 16]})
show("grid estimator ksg+infonce, embedding_dim", training=T, sweep_grid={'estimator': ['ksg', 'infonce'], 'embedding_dim': [8, 16]})
show("fixed ksg, grid estimator infonce, embedding_dim", estimator=KSG, training=T, sweep_grid={'estimator': ['infonce'], 'embedding_dim': [8, 16]})
show("fixed infonce, grid estimator ksg, embedding_dim", estimator=NCE, sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]})
show("fixed ksg, grid embedding_dim", estimator=KSG, sweep_grid={'embedding_dim': [8, 16]})
show("grid estimator ksg, max_epochs", sweep_grid={'estimator': ['ksg'], 'max_epochs': [1, 2]})
show("grid estimator ksg, train_fraction", sweep_grid={'estimator': ['ksg'], 'train_fraction': [0.7, 0.9]})
show("grid estimator ksg, n_neighbors", sweep_grid={'estimator': ['ksg'], 'n_neighbors': [3, 5]})
show("concat critic, grid embedding_dim", training=T, model=nmi.Model(critic='concat'), sweep_grid={'embedding_dim': [8, 16]})
show("grid critic concat+separable, embedding_dim", training=T, sweep_grid={'critic': ['concat', 'separable'], 'embedding_dim': [8, 16]})
show("mlp, grid n_heads", training=T, sweep_grid={'n_heads': [1, 2]})
show("grid encoder transformer, n_heads", training=T, signals=(rows3, rows3), model=nmi.Model(embedding_dim=4, hidden_dim=8), sweep_grid={'encoder': ['transformer'], 'n_heads': [1, 2]})
# --- R14: the fixed settings beside a grid ---
show("fixed n_heads, grid encoder transformer", training=T, signals=(rows3, rows3), model=nmi.Model(n_heads=2, embedding_dim=4, hidden_dim=8), sweep_grid={'encoder': ['transformer']})
show("fixed n_heads, grid encoder transformer+mlp", training=T, signals=(rows3, rows3), model=nmi.Model(n_heads=2, embedding_dim=4, hidden_dim=8), sweep_grid={'encoder': ['transformer', 'mlp']})
show("fixed n_heads, grid encoder mlp", training=T, signals=(rows3, rows3), model=nmi.Model(n_heads=2, embedding_dim=4, hidden_dim=8), sweep_grid={'encoder': ['mlp']})
show("fixed n_heads, no grid", training=T, model=nmi.Model(n_heads=2))
show("fixed n_heads, grid hidden_dim", training=T, model=nmi.Model(n_heads=2), sweep_grid={'hidden_dim': [8, 16]})
show("fixed embedding_dim, grid estimator ksg", model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': ['ksg']})
show("fixed embedding_dim, grid estimator ksg+gaussian", model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': ['ksg', 'gaussian']})
show("fixed embedding_dim, grid estimator ksg+infonce", training=T, model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': ['ksg', 'infonce']})
show("fixed embedding_dim, fixed ksg, no grid", model=nmi.Model(embedding_dim=8), estimator=KSG)
show("fixed embedding_dim, fixed ksg, grid estimator infonce", training=T, model=nmi.Model(embedding_dim=8), estimator=KSG, sweep_grid={'estimator': ['infonce']})
show("fixed embedding_dim+ksg, grid n_neighbors", model=nmi.Model(embedding_dim=8), estimator=KSG, sweep_grid={'n_neighbors': [3, 5]})
show("fixed n_test_blocks, grid split_method random", training=T, split=nmi.Split(n_test_blocks=3), sweep_grid={'split_method': ['random']})
show("fixed n_test_blocks, grid split_method both", training=T, split=nmi.Split(n_test_blocks=3), sweep_grid={'split_method': ['random', 'blocked']})
show("fixed n_test_blocks, fixed random, grid max_epochs", split=nmi.Split(n_test_blocks=3, split_method='random'), sweep_grid={'max_epochs': [1, 2]})
show("fixed hidden_dim_head, grid critic hybrid", training=T, model=nmi.Model(hidden_dim_head=8), sweep_grid={'critic': ['hybrid']})
show("fixed hidden_dim_head, grid critic separable", training=T, model=nmi.Model(hidden_dim_head=8), sweep_grid={'critic': ['separable']})
show("fixed hidden_dim_head, no grid", training=T, model=nmi.Model(hidden_dim_head=8))
show("fixed mi_weight, grid use_variational True", training=T, model=nmi.Model(mi_weight=0.5), sweep_grid={'use_variational': [True]})
show("fixed mi_weight, grid use_variational both", training=T, model=nmi.Model(mi_weight=0.5), sweep_grid={'use_variational': [True, False]})
show("fixed scheduler_params, grid scheduler", training=nmi.Training(max_epochs=1, batch_size=64, scheduler_params={'step_size': 1}), sweep_grid={'scheduler': ['step']})
show("fixed hidden_dim and grid hidden_dim", training=T, model=nmi.Model(hidden_dim=8), sweep_grid={'hidden_dim': [8, 16]})
show("fixed embedding_dim, concat critic, grid hidden_dim", training=T, model=nmi.Model(embedding_dim=8, critic='concat'), sweep_grid={'hidden_dim': [8, 16]})
show("fixed embedding_dim, grid critic concat", training=T, model=nmi.Model(embedding_dim=8), sweep_grid={'critic': ['concat']})
show("fixed embedding_dim, grid critic concat+separable", training=T, model=nmi.Model(embedding_dim=8), sweep_grid={'critic': ['concat', 'separable']})
show("lag list beside fixed n_heads", training=T, model=nmi.Model(n_heads=2), lag=[0, 1])
show("n_repeats beside fixed embedding_dim and ksg", model=nmi.Model(embedding_dim=8), estimator=KSG, n_repeats=2)
