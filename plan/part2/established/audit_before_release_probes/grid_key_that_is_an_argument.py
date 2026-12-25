"""R17: what a call says when a key of sweep_grid is an argument of the function, and what the form that it offers does."""
import warnings
import numpy as np
import neural_mi as nmi
warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
x = rng.normal(size=(400, 2)); y = x + rng.normal(size=(400, 2)); z = rng.normal(size=(400, 2))
G = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
def show(label, call):
    try:
        r = call()
        print(f"{label:<58}: runs, {len(r.dataframe)} rows")
    except Exception as e:
        print(f"{label:<58}: {type(e).__name__} {str(e)[:260]}")
TE = lambda **kw: nmi.transfer_entropy(source=x, target=y, **{'history_window': 1, **kw}, **G)
for key, values in (('stride', [1, 2]), ('both_directions', [True, False]), ('history_window', [1, 2]), ('future_window', [1, 2])):
    show(f"te sweep_grid={{{key!r}: ...}}", lambda: TE(sweep_grid={key: values}))
    show(f"te {key}=[...]", lambda: TE(**{key: values}))
    show(f"te {key}=[...] and sweep_grid of it", lambda: TE(**{key: values}, sweep_grid={key: values}))
spec = {'A': [('x', -1)], 'B': [('y', 0)]}
CQ = lambda **kw: nmi.custom_quantity({'x': x, 'y': y}, **{'spec': spec, **kw}, **G)
show("custom sweep_grid={'spec': ...}", lambda: CQ(sweep_grid={'spec': [spec, spec]}))
show("custom spec=[...]", lambda: CQ(spec=[spec, spec]))
show("custom sweep_grid={'stride': ...}", lambda: CQ(sweep_grid={'stride': [1, 2]}))
show("custom stride=[...]", lambda: CQ(stride=[1, 2]))
show("ais sweep_grid={'history_window': ...}", lambda: nmi.active_information_storage(x, history_window=1, sweep_grid={'history_window': [1, 2]}, **G))
show("ais history_window=[...]", lambda: nmi.active_information_storage(x, history_window=[1, 2], **G))
show("ais sweep_grid={'stride': ...}", lambda: nmi.active_information_storage(x, history_window=1, sweep_grid={'stride': [1, 2]}, **G))
show("mi sweep_grid={'window_size': ...}", lambda: nmi.mi(x, y, window_size=2, sweep_grid={'window_size': [2, 4]}, **G))
show("mi sweep_grid={'lag': ...}", lambda: nmi.mi(x, y, sweep_grid={'lag': [0, 1]}, **G))
show("mi sweep_grid={'n_repeats': ...}", lambda: nmi.mi(x, y, sweep_grid={'n_repeats': [1, 2]}, **G))
show("mi sweep_grid={'pairwise': ...}", lambda: nmi.mi(x, y, sweep_grid={'pairwise': [True]}, **G))
show("mi sweep_grid={'step_size': ...}", lambda: nmi.mi(x, y, window_size=4, sweep_grid={'step_size': [2, 4]}, **G))
