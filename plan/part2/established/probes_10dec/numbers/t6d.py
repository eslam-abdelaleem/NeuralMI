import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
n=8000
def make(d,seed):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal(n+50); y=np.zeros(n+50)
    for t in range(d,n+50): y[t]=0.5*y[t-1]+0.9*x[t-d]+0.5*rng.standard_normal()
    return x[50:,None],y[50:,None]
lags=list(range(-4,6))
for d in (3,1,-2) :
  if d<0: continue
  x,y=make(d,d+5)
  for k in (1,3):
    r=nmi.transfer_entropy(source=x,target=y,history_window=k,lag=lags,estimator=GAU,**KW)
    s=r.dataframe.set_index('lag')['estimate_mean'].round(3)
    print('TE x->y, y_t=.5y_{t-1}+.9x_{t-%d}, k=%d'%(d,k), dict(s[s>0.02]))
    r=nmi.transfer_entropy(source=y,target=x,history_window=k,lag=lags,estimator=GAU,**KW)
    s=r.dataframe.set_index('lag')['estimate_mean'].round(3)
    print('   reverse TE y->x nonzero', dict(s[s>0.02]))
