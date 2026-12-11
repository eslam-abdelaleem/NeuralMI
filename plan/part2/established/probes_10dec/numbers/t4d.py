import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t4
from t4 import *
A=[[0.6,0,0,0],[0,0.5,0,0.9],[0,0.5,0.6,0],[0.9,0,0,0]]
Sig=np.diag([1,0.5,1,0.3]); Sig[0,1]=Sig[1,0]=0.4
Vv=VAR1(A,Sig); t4.V=Vv
z=Vv.simulate(6000,1)[:,:3]
x=z[:,0];y=z[:,1]
k=2
T=len(x)
t=np.arange(k,T)
Ax=np.stack([x[t-2],x[t-1],x[t]],1); Cy=np.stack([y[t-2],y[t-1]],1); By=y[t][:,None]
ref=ksg_ref(np.hstack([Ax,Cy]),By)-ksg_ref(Cy,By)
print('dir k=2 ref-KSG on same rows (no rank transform):',ref,'lib',est(lib('dir',z,2,E=KSG)),'exact',exact('dir',2))
print('ie  ',ksg_ref(np.hstack([x[t][:,None],np.stack([x[t-2],x[t-1],y[t-2],y[t-1]],1)]),By)-ksg_ref(np.stack([x[t-2],x[t-1],y[t-2],y[t-1]],1),By),'lib',est(lib('ie',z,2,E=KSG)),'exact',exact('ie',2))
