import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
# z=[x,y,w,h1,h2]; x white; h1_t=x_{t-1}+.1n; h2_t=h1_{t-1}+.1n; y_t=.5y_{t-1}+.9h2_{t-1}+.5n ; w_t=.7y_t-ish: w_t = .7 y_{t-1}+.5 n  (w uses y lag1)
A=np.zeros((5,5)); A[3,0]=1; A[4,3]=1; A[1,1]=.5; A[1,4]=.9; A[2,1]=.7
V=VAR1(A,np.diag([1,.25,.25,.01,.01]))
Z=[V.simulate(8000,s)[:,:3] for s in (1,2)]
for k in (1,2):
  for L in range(-1,5):
    exact_te=V.cmi([(0,-s-L) for s in range(k,0,-1)],[(1,0)],[(1,-s) for s in range(k,0,-1)])
    exact_cte=V.cmi([(0,-s-L) for s in range(k,0,-1)],[(1,0)],[(1,-s) for s in range(k,0,-1)]+[(2,-s) for s in range(k,0,-1)])
    te=np.mean([est(nmi.transfer_entropy(source=z[:,[0]],target=z[:,[1]],history_window=k,lag=L,estimator=GAU,**KW)) for z in Z])
    cte=np.mean([est(nmi.conditional_transfer_entropy(source=z[:,[0]],target=z[:,[1]],given=z[:,[2]],history_window=k,lag=L,estimator=GAU,**KW)) for z in Z])
    print('k=%d lag=%d TE exact %.3f est %.3f | CTE exact %.3f est %.3f %s'%(k,L,exact_te,te,exact_cte,cte,'' if abs(te-exact_te)<.04 and abs(cte-exact_cte)<.04 else '<<<<'))
