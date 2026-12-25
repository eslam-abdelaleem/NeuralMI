"""R13 and R14, the edges: values of the key `estimator` that are no name, a grid of more than 1024 configurations, the
other functions, a rigorous call and the keys of a record."""
import warnings
import numpy as np
import neural_mi as nmi

rng = np.random.default_rng(0)
x = rng.normal(size=(300, 4)); y = x + rng.normal(size=(300, 4)); z = rng.normal(size=(300, 2))
Q = dict(show_progress=False, seed=0, verbose=False)
T = nmi.Training(max_epochs=1, batch_size=64)
KSG = nmi.Estimator('ksg')

def show(label, fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            r = fn()
            out = f"runs, {len(r.dataframe)} rows"
        except Exception as e:
            out = f"{type(e).__name__} {str(e)[:260]}"
    said = [str(w.message) for w in caught if 'have no effect in this call' in str(w.message)]
    print(f"{label:<60}| warns: {said[0][61:330] if said else '-'}\n{'':<60}| {out}")

show("grid estimator wrong name", lambda: nmi.mi(x, y, sweep_grid={'estimator': ['wrong']}, **Q))
show("grid estimator a number", lambda: nmi.mi(x, y, sweep_grid={'estimator': [3]}, **Q))
show("grid estimator None", lambda: nmi.mi(x, y, sweep_grid={'estimator': [None]}, **Q))
show("grid estimator an Estimator object", lambda: nmi.mi(x, y, sweep_grid={'estimator': [nmi.Estimator('ksg')]}, **Q))
show("grid estimator wrong name, fixed embedding_dim", lambda: nmi.mi(x, y, model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': ['wrong']}, **Q))
show("grid estimator a list", lambda: nmi.mi(x, y, model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': [['ksg']]}, **Q))
show("grid estimator empty list", lambda: nmi.mi(x, y, model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': []}, **Q))
show("grid hidden_dim empty list, fixed n_heads", lambda: nmi.mi(x, y, model=nmi.Model(n_heads=2), sweep_grid={'hidden_dim': []}, **Q))
show("grid encoder wrong name, fixed n_heads", lambda: nmi.mi(x, y, model=nmi.Model(n_heads=2), sweep_grid={'encoder': ['wrong']}, **Q))
show("grid split_method wrong, fixed n_test_blocks", lambda: nmi.mi(x, y, split=nmi.Split(n_test_blocks=3), sweep_grid={'split_method': ['wrong']}, **Q))
show("grid of 1100 configurations, ksg, fixed embedding_dim", lambda: nmi.mi(x, y, estimator=KSG, model=nmi.Model(embedding_dim=8), sweep_grid={'hidden_dim': list(range(8, 1108))}, **Q))
show("grid of 1100 configurations, fixed use_bidirectional", lambda: nmi.mi(x, y, training=T, model=nmi.Model(use_bidirectional=True), sweep_grid={'hidden_dim': [8] * 1100, 'encoder': ['mlp']}, **Q))
show("conditional_mi, ksg, grid train_fraction", lambda: nmi.conditional_mi(x, y, given=z, estimator=KSG, sweep_grid={'train_fraction': [0.7, 0.9]}, **Q))
show("conditional_mi, grid estimator ksg, fixed embedding_dim", lambda: nmi.conditional_mi(x, y, given=z, model=nmi.Model(embedding_dim=8), sweep_grid={'estimator': ['ksg']}, **Q))
show("te, random split, grid n_test_blocks", lambda: nmi.transfer_entropy(source=x, target=y, history_window=1, training=T, split=nmi.Split(split_method='random'), sweep_grid={'n_test_blocks': [3, 5]}, **Q))
show("te, grid estimator ksg, embedding_dim", lambda: nmi.transfer_entropy(source=x, target=y, history_window=1, sweep_grid={'estimator': ['ksg'], 'embedding_dim': [8, 16]}, **Q))
show("ais, fixed n_heads, grid encoder mlp+transformer", lambda: nmi.active_information_storage(x, history_window=4, training=T, model=nmi.Model(n_heads=2, embedding_dim=4, hidden_dim=8), sweep_grid={'encoder': ['mlp', 'transformer']}, **Q))
show("custom, grid estimator ksg, max_epochs", lambda: nmi.custom_quantity({'x': x, 'y': y}, {'A': [('x', -1)], 'B': [('y', 0)]}, sweep_grid={'estimator': ['ksg'], 'max_epochs': [1, 2]}, **Q))
show("rigorous, ksg, grid train_fraction", lambda: nmi.mi(x, y, estimator=KSG, rigorous=nmi.Rigorous(n_chunks=[1, 2]), sweep_grid={'train_fraction': [0.7, 0.9]}, **Q))
show("rigorous, grid estimator ksg, fixed embedding_dim", lambda: nmi.mi(x, y, model=nmi.Model(embedding_dim=8), rigorous=nmi.Rigorous(n_chunks=[1, 2]), sweep_grid={'estimator': ['ksg']}, **Q))
show("window, ksg, grid window_size and train_fraction", lambda: nmi.mi(x, y, window_size=[2, 4], estimator=KSG, sweep_grid={'train_fraction': [0.7, 0.9]}, **Q))
show("ksg, grid sample_rate (a key of a record)", lambda: nmi.mi(nmi.Continuous(x, sample_rate=10), y, window_size=1.0, estimator=KSG, sweep_grid={'sample_rate': [10, 20]}, **Q))
show("ksg, fixed Split and grid n_neighbors", lambda: nmi.mi(x, y, estimator=KSG, split=nmi.Split(train_fraction=0.8), sweep_grid={'n_neighbors': [3, 5]}, **Q))
show("grid estimator gaussian+ksg, fixed train_fraction", lambda: nmi.mi(x, y, split=nmi.Split(train_fraction=0.8), sweep_grid={'estimator': ['gaussian', 'ksg']}, **Q))
show("grid estimator smile+infonce, fixed clip", lambda: nmi.mi(x, y, training=T, estimator=nmi.Estimator('smile', clip=3.0), sweep_grid={'estimator': ['smile', 'infonce']}, **Q))
show("grid estimator infonce, fixed n_neighbors in ksg", lambda: nmi.mi(x, y, training=T, estimator=nmi.Estimator('ksg', n_neighbors=3), sweep_grid={'estimator': ['infonce']}, **Q))
show("dimensionality, grid embedding_dim", lambda: nmi.dimensionality(x, training=T, sweep_grid={'embedding_dim': [1, 2]}, **Q))
show("output units fixed, ksg, grid n_neighbors", lambda: nmi.mi(x, y, estimator=KSG, output=nmi.Output(units='nats'), sweep_grid={'n_neighbors': [3, 5]}, **Q))
show("evaluation fixed, grid estimator ksg", lambda: nmi.mi(x, y, evaluation=nmi.Evaluation(max_eval_rows=100), sweep_grid={'estimator': ['ksg']}, **Q))
show("evaluation fixed, grid estimator ksg+infonce", lambda: nmi.mi(x, y, training=T, evaluation=nmi.Evaluation(max_eval_rows=100), sweep_grid={'estimator': ['ksg', 'infonce']}, **Q))
show("custom indices fixed, grid estimator ksg", lambda: nmi.mi(x, y, split=nmi.Split(train_indices=np.arange(200), test_indices=np.arange(200, 300)), sweep_grid={'estimator': ['ksg']}, **Q))
show("custom indices + train_fraction fixed, grid max_epochs", lambda: nmi.mi(x, y, split=nmi.Split(train_indices=np.arange(200), test_indices=np.arange(200, 300), train_fraction=0.8), sweep_grid={'max_epochs': [1, 2]}, **Q))
