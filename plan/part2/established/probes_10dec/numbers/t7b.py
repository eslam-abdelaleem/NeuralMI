import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
np.set_printoptions(precision=3,suppress=True)
n=6000
rng=np.random.default_rng(2)
x=rng.standard_normal((n,3)); x[:,2]=0.8*x[:,0]+0.6*rng.standard_normal(n)
rec=nmi.Continuous(x,channel_names=['a','b','c'])
r=nmi.mi(rec,pairwise=True,estimator=GAU,window_size=1,**KW)
print(r.dataframe.drop(columns=['config_id','n_repeats','n_zero_repeats','n_failed_repeats','test_eval_rows'],errors='ignore'))
# TE pairwise 0->2 and (separately) 2->0 absent
e=rng.standard_normal((n+10,3)); z=np.zeros((n+10,3))
for t in range(1,n+10):
    z[t,0]=0.5*z[t-1,0]+e[t,0]; z[t,1]=0.5*z[t-1,1]+e[t,1]; z[t,2]=0.5*z[t-1,2]+0.8*z[t-1,0]+e[t,2]
z=z[10:]
for bd in (False,True):
    r=nmi.transfer_entropy(z,history_window=2,pairwise=True,both_directions=bd,estimator=GAU,**KW)
    print('TE pairwise both_directions',bd); print(r.get('estimate_matrix')); print(r.dataframe[[c for c in r.dataframe.columns if c.startswith('channel') or c.startswith('estimate')]])
# exact for TE 0->2 k=2
A=np.array([[.5,0,0],[0,.5,0],[.8,0,.5]]); V=VAR1(A,np.eye(3))
print('exact TE 0->2',V.cmi([(0,-2),(0,-1)],[(2,0)],[(2,-2),(2,-1)]),'TE 2->0',V.cmi([(2,-2),(2,-1)],[(0,0)],[(0,-2),(0,-1)]),'TE 0->1',V.cmi([(0,-2),(0,-1)],[(1,0)],[(1,-2),(1,-1)]))
# pair names with a record
rec=nmi.Continuous(z,channel_names=['a','b','c'])
r=nmi.transfer_entropy(rec,history_window=2,pairwise=True,both_directions=True,estimator=GAU,**KW)
print(r.dataframe[[c for c in r.dataframe.columns if c.startswith('channel') or c.startswith('estimate')]]); print(r.get('estimate_matrix'))
# pairs list direction: [(2,0)] gives TE 2->0, 
r=nmi.transfer_entropy(z,history_window=2,pairwise=[(2,0),(0,2)],estimator=GAU,**KW)
print(r.dataframe[[c for c in r.dataframe.columns if c.startswith('channel') or c.startswith('estimate')]]); print(r.get('estimate_matrix'))
