"""A plain array of one axis in each place of a function over time."""
import warnings
import numpy as np
import neural_mi as nmi
warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
x = rng.normal(size=(400, 2)); y = x + rng.normal(size=(400, 2)); z = rng.normal(size=(400, 2))
G = dict(estimator=nmi.Estimator('gaussian'), show_progress=False, seed=0)
def show(label, call):
    try:
        print(f"{label:<52}: runs, estimate {call().estimate:.4f}")
    except Exception as e:
        print(f"{label:<52}: {type(e).__name__} {str(e)[:150]}")
spec3 = {'A': [('x', -1)], 'B': [('y', 0)], 'C': [('z', -1)]}
show("custom x 1-D", lambda: nmi.custom_quantity({'x': x[:, 0], 'y': y, 'z': z}, spec3, **G))
show("custom y 1-D", lambda: nmi.custom_quantity({'x': x, 'y': y[:, 0], 'z': z}, spec3, **G))
show("custom z 1-D", lambda: nmi.custom_quantity({'x': x, 'y': y, 'z': z[:, 0]}, spec3, **G))
show("custom z as a column", lambda: nmi.custom_quantity({'x': x, 'y': y, 'z': z[:, :1]}, spec3, **G))
show("cte source 1-D", lambda: nmi.conditional_transfer_entropy(source=x[:, 0], target=y, given=z, history_window=1, **G))
show("cte target 1-D", lambda: nmi.conditional_transfer_entropy(source=x, target=y[:, 0], given=z, history_window=1, **G))
show("cte given 1-D", lambda: nmi.conditional_transfer_entropy(source=x, target=y, given=z[:, 0], history_window=1, **G))
show("cte given as a column", lambda: nmi.conditional_transfer_entropy(source=x, target=y, given=z[:, :1], history_window=1, **G))
show("cte given Continuous(1-D)", lambda: nmi.conditional_transfer_entropy(source=nmi.Continuous(x), target=nmi.Continuous(y), given=nmi.Continuous(z[:, 0]), history_window=1, **G))
show("te source 1-D", lambda: nmi.transfer_entropy(source=x[:, 0], target=y, history_window=1, **G))
show("te target 1-D", lambda: nmi.transfer_entropy(source=x, target=y[:, 0], history_window=1, **G))
show("ais x 1-D", lambda: nmi.active_information_storage(x[:, 0], history_window=1, **G))
show("cmi given 1-D rows", lambda: nmi.conditional_mi(x, y, given=z[:, 0], **G))
show("cmi x 1-D rows", lambda: nmi.conditional_mi(x[:, 0], y, given=z, **G))
