import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
from s1_split_shift import make, OFF
def report(tag, recs, step_ms_of=None, lag_of=None):
    print(tag)
    for r in recs:
        X,Y=r['initial']
        print(f"   n_rows={len(X):4d} first x start={X[0,0,0]:8.0f} last x start={X[-1,0,0]:8.0f} step(ms)={np.median(np.diff(X[:,0,0])):6.0f} y-x start (ms) min/max={np.min(Y[:,0,0]-OFF-X[:,0,0]):.0f}/{np.max(Y[:,0,0]-OFF-X[:,0,0]):.0f}")
for route in ['unfold','grid_start','grid_rate']:
    x,y,_,_=make(route,n=1500)
    U=1.0 if route=='unfold' else 0.01
    for eq in (False,True):
        res,recs=probe(x,y,step_fraction=1.0,sweep_grid={'window_size':[5*U,10*U,20*U]},epochs=1,equalize_rows=eq,
                       training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False))
        report(f'{route} window grid [5,10,20] equalize_rows={eq} (retained n_windows_retained={list(res.dataframe.get("n_windows_retained", []))})',recs)
# lags
for route in []:
    x,y,_,_=make(route,n=1500)
    U=1.0
    for eq in (False,True):
        res,recs=probe(x,y,window_size=10*U,lag=[0,5*U,40*U],epochs=1,equalize_rows=eq,
                       training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False))
        report(f'{route} lags [0,5,40] equalize_rows={eq}',recs)
