import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t4
from t4 import *
A=[[0.6,0,0,0],[0,0.5,0,0.9],[0,0.5,0.6,0],[0.9,0,0,0]]
Sig=np.diag([1,0.5,1,0.3]); Sig[0,1]=Sig[1,0]=0.4
Vv=VAR1(A,Sig); t4.V=Vv
zs=[Vv.simulate(6000,s)[:,:3] for s in (1,2)]
for fn,k,L in (('ais',1,None),('ais',3,None),('te_xy',1,None),('te_xy',2,None),('te_yx',2,None),('cte',2,None),('dir',2,None),('ie',2,None),('mirate',2,2),('cpi',2,None)):
    ex=exact(fn,k,L=L)
    es=[est(lib(fn,z,k,L=L,E=KSG)) for z in zs]
    print('KSG %-7s k=%d L=%s exact %.4f est %s'%(fn,k,L,ex,' '.join('%.3f'%e for e in es)))
# 2-channel per process: x=(0,1), y=(2,3) VAR(1), x->y coupling
A2=[[0.5,0.1,0,0],[0,0.4,0,0],[0.5,0,0.3,0.1],[0,0.5,0,0.3]]
V2=VAR1(A2,np.eye(4))
def past2(ps,k): return [(p,-s) for s in range(k,0,-1) for p in ps]
Zs=[V2.simulate(8000,s) for s in (1,2,3)]
for k in (1,2,3):
    ex=V2.cmi(past2([0,1],k),[(2,0),(3,0)],past2([2,3],k))
    exr=V2.cmi(past2([2,3],k),[(0,0),(1,0)],past2([0,1],k))
    ae=V2.mi(past2([0,1],k),[(0,0),(1,0)])
    es=[];er=[];aa=[]
    for z in Zs:
        es.append(est(nmi.transfer_entropy(source=z[:,:2],target=z[:,2:],history_window=k,estimator=GAU,**KW)))
        er.append(est(nmi.transfer_entropy(source=z[:,2:],target=z[:,:2],history_window=k,estimator=GAU,**KW)))
        aa.append(est(nmi.active_information_storage(z[:,:2],history_window=k,estimator=GAU,**KW)))
    print('2ch k=%d TE xy exact %.4f est %.4f | TE yx exact %.4f est %.4f | AIS exact %.4f est %.4f'%(k,ex,np.mean(es),exr,np.mean(er),ae,np.mean(aa)))
