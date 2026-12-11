import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
n=6000
def delayed(d,seed,noise=0.5):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((n+20,1)); y=np.roll(x,d,axis=0)+noise*rng.standard_normal((n+20,1))
    return x[10:-10],y[10:-10]
for d in (3,-3):
    x,y=delayed(d,99)
    for ws in (0.01,0.03):
        r=nmi.mi(nmi.Continuous(x,sample_rate=100),nmi.Continuous(y,sample_rate=100),window_size=ws,lag=[-0.03,-0.02,0,0.02,0.03,0.04],estimator=GAU,**KW)
        print('d=%d sample_rate=100 window %s'%(d,ws)); print(r.dataframe[['lag','estimate_mean']].round(3).T.to_string())
    t=np.arange(len(x))/100.
    r=nmi.mi(nmi.Continuous(x,timestamps=t),nmi.Continuous(y,timestamps=t),window_size=0.01,lag=[-3,0,2,3,4],estimator=GAU,**KW)
    print('d=%d timestamps window 0.01 (lag in samples per doc)'%d);print(r.dataframe[['lag','estimate_mean']].round(3).T.to_string())
