import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
common=dict(estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu')
rng=np.random.default_rng(4)
N=1000
# independent AR(1) pair (autocorrelated): null p-values should be ~uniform; fraction p<0.05 should be ~5%
def ar(a,n):
    z=np.zeros(n); e=rng.normal(size=n)
    for t in range(1,n): z[t]=a*z[t-1]+e[t]
    return z
for sm in ['circular','block'] :
    ps=[]
    for k in range(20):
        x=ar(0.9,N)[:,None]; y=ar(0.9,N)[:,None]
        try:
            r=nmi.mi(x,y,window_size=5,permutation=nmi.Permutation(n_permutations=19,shuffle_method=sm),**common)
        except Exception as ex:
            print(sm,'ERR',str(ex)[:150]); break
        ps.append(float(r.dataframe.p_value[0]))
    if ps: print(sm,'null p-values (20 independent AR(.9) pairs): mean %.2f frac<=.05: %.2f'%(np.mean(ps),np.mean(np.array(ps)<=0.05)), np.round(sorted(ps),2))
# dependent
x=ar(0.9,N)[:,None]; y=x+0.5*rng.normal(size=(N,1))
r=nmi.mi(x,y,window_size=5,permutation=nmi.Permutation(n_permutations=19),**common); print('dependent p', r.dataframe.p_value[0], 'expected 0.05 = 1/20')
print(r.dataframe.columns.tolist(), [k for k in r.details[0].keys()][:20] if hasattr(r,'details') else '')
