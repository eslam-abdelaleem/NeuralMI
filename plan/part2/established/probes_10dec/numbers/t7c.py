import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
np.set_printoptions(precision=3,suppress=True)
# channels 0,1,2 ; 0->2 strong (0.8), 2->1 weaker (0.5): VAR
A=np.array([[.5,0,0],[0,.5,.5],[.8,0,.5]]); V=VAR1(A,np.eye(3))
z=V.simulate(8000,3)
k=2
P=lambda p:[(p,-2),(p,-1)]
ex=np.zeros((3,3))
for i in range(3):
  for j in range(3):
    if i!=j: ex[i,j]=V.cmi(P(i),[(j,0)],P(j))
print('exact TE matrix [source i, target j]'); print(ex)
for bd in (True,):
    r=nmi.transfer_entropy(z,history_window=k,pairwise=True,both_directions=bd,estimator=GAU,**KW)
    print('library matrix (both_directions=True)'); print(r.get('estimate_matrix'))
    print(r.dataframe[[c for c in r.dataframe.columns if c.startswith('channel') or c.startswith('estimate')]])
r=nmi.transfer_entropy(z,history_window=k,pairwise=True,estimator=GAU,**KW)
print('library matrix (default)'); print(r.get('estimate_matrix'))
r=nmi.transfer_entropy(z,history_window=k,pairwise=[(2,1),(1,2),(0,2)],estimator=GAU,**KW)
print('pair list (2,1),(1,2),(0,2)'); print(r.get('estimate_matrix')); print(r.dataframe[[c for c in r.dataframe.columns if c.startswith('channel') or c.startswith('estimate')]])
# TE pairs with y (a second signal): x(3 ch) as source, y as target?
y=z[:,[1]]
r=nmi.transfer_entropy(source=z,target=y,history_window=k,pairwise=True,estimator=GAU,**KW)
print('source z (3ch) vs target 1 ch pairwise'); print(r.get('estimate_matrix'), r.dataframe[[c for c in r.dataframe.columns if c.startswith('channel') or c.startswith('estimate')]])
