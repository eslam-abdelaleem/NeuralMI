import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
n=6000
rng=np.random.default_rng(3)
X=rng.choice([-1.,1.],(n,1))+0.1*rng.standard_normal((n,1)); W=rng.choice([-1.,1.],(n,1))+0.1*rng.standard_normal((n,1))
Y=np.sign(X)*np.sign(W)+0.1*rng.standard_normal((n,1))
XW=np.hstack([X,W])
for g in (True,False):
  for ew in ('auto',0):
    E=nmi.Estimator('ksg',gaussianize=g,exclusion_window=ew)
    print('gaussianize',g,'excl',ew,'I(XW;Y)',est(nmi.mi(XW,Y,estimator=E,**KW)))
# also the pure ref on gaussianized columns
from scipy.stats import norm, rankdata
G=lambda a: norm.ppf(rankdata(a,axis=0)/(len(a)+1))
print('ref on rank-gaussianized', ksg_ref(G(XW),G(Y)))
