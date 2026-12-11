import sys; sys.path.insert(0, '.')
from common import *
x,y,w = make_data()
def labels(r, **kw):
    plt.close('all'); r.plot(**kw)
    out=[]
    for f in [plt.figure(n) for n in plt.get_fignums()]:
        for ax in f.axes:
            out.append((ax.get_xlabel(), ax.get_ylabel(), [t.get_text() for t in ax.get_xticklabels()], [t.get_text() for t in ax.get_yticklabels()]))
    plt.close('all'); return out
CX = nmi.Continuous(x, sample_rate=100, channel_names=['a','b','c'])
CY = nmi.Continuous(y, sample_rate=100, channel_names=['p','q','r'])
def show(label, f, **kw):
    try:
        r = f(**BASE, estimator=KSG(), **kw)
        d = r.details[0]
        print(label, {k: d.get(k) for k in ('variable_names_x','variable_names_y')}, 'cols', [c for c in r.dataframe.columns if 'channel' in c], 'names in df:', r.dataframe.filter(like='name').columns.tolist())
        print('   plot', labels(r))
    except BaseException as e:
        print(label, 'ERR', type(e).__name__, str(e)[:200])
show('mi pair xy', nmi.mi, x=CX, y=CY, window_size=0.05, pairwise=True)
show('mi pair x ', nmi.mi, x=CX, window_size=0.05, pairwise=True)
show('mi pair list', nmi.mi, x=CX, y=CY, window_size=0.05, pairwise=[(0,1),(1,2)])
show('cmi pair xy', nmi.conditional_mi, x=CX, y=CY, given=nmi.Continuous(w, sample_rate=100), window_size=0.05, pairwise=True)
show('te pair x', nmi.transfer_entropy, x=CX, history_window=2, pairwise=True)
show('te pair st', nmi.transfer_entropy, source=CX, target=CY, history_window=2, pairwise=True)
show('te pair x both', nmi.transfer_entropy, x=CX, history_window=2, pairwise=True, both_directions=True)
show('cte pair st', nmi.conditional_transfer_entropy, source=CX, target=CY, given=nmi.Continuous(w, sample_rate=100), history_window=2, pairwise=True)
S=spikes()
SX = nmi.Spikes(S[0], bin_size=0.1, channel_names=['n1','n2','n3'])
SY = nmi.Spikes(S[1], bin_size=0.1, channel_names=['m1','m2','m3'])
show('spk mi pair xy', nmi.mi, x=SX, y=SY, window_size=0.5, pairwise=True)
show('spk mi pair x', nmi.mi, x=SX, window_size=0.5, pairwise=True)
