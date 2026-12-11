import numpy as np, neural_mi as nmi, warnings, itertools
warnings.filterwarnings('ignore')
common=dict(estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu')
rng=np.random.default_rng(8); N=1500
x=rng.normal(size=(N,2)); y=np.c_[x[:,0]+rng.normal(size=N)*0.5, rng.normal(size=N)]
def est(r): return float(r.dataframe.estimate_mean[0])
# 1 grid over n_neighbors x window_size vs single calls
g=nmi.mi(x,y,sweep_grid={'window_size':[1,3,8],'n_neighbors':[2,20]},**common)
d=g.dataframe; bad=0
for _,row in d.iterrows():
    k=int(row['n_neighbors']) if 'n_neighbors' in d else None
    w=row['window_size']
    c2=dict(common); c2['estimator']=nmi.Estimator('ksg',n_neighbors=k)
    single=est(nmi.mi(x,y,window_size=int(w),**c2))
    ok=abs(single-row['estimate_mean'])<1e-6
    bad+= (not ok)
    print('grid row w',w,'k',k,'est',round(row['estimate_mean'],4),'single',round(single,4),ok)
print('columns',d.columns.tolist())
# 2 equalize_rows with several windows -> compare rows counts
r=nmi.mi(x,y,sweep_grid={'window_size':[1,10]},equalize_rows=True,**common); print(r.repeats[['window_size','n_windows_built','n_windows_retained']] if 'n_windows_built' in r.repeats else r.repeats.columns.tolist())
# 3 step_fraction vs step_size
a=nmi.mi(x,y,window_size=10,step_fraction=0.5,**common); b=nmi.mi(x,y,window_size=10,step_size=5,**common)
print('step_fraction .5 vs step 5',est(a),est(b), a.repeats[['n_windows_built']].values.ravel(), b.repeats[['n_windows_built']].values.ravel())
for f in [0.3,0.25,1.0,1.5,2.0]:
    try:
        a=nmi.mi(x,y,window_size=10,step_fraction=f,**common); print('step_fraction',f,'windows',a.repeats.n_windows_built.values.ravel())
    except Exception as ex: print('step_fraction',f,'ERR',str(ex)[:120])
