import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
A=[[0.5,0.0,0.3],[0.4,0.4,0.0],[0.0,0.2,0.5]]
Sig=[[1,0.5,0],[0.5,1,0],[0,0,1]]
V=VAR1(A,Sig)
X,Y,W=0,1,2
past=lambda p,k:[(p,-s) for s in range(k,0,-1)]
fut=lambda p,f:[(p,s) for s in range(f)]
def exact(fn,k,f=None,L=None):
    if fn=='ais': return V.mi(past(X,k),fut(X,f or 1))
    if fn=='pi': return V.mi(past(X,k),fut(X,f or k))
    if fn=='cpi': return V.mi(past(X,k),fut(Y,f or k))
    if fn=='te_xy': return V.cmi(past(X,k),fut(Y,f or 1),past(Y,k))
    if fn=='te_yx': return V.cmi(past(Y,k),fut(X,f or 1),past(X,k))
    if fn=='cte': return V.cmi(past(X,k),fut(Y,f or 1),past(Y,k)+past(W,k))
    if fn=='mirate': return V.cmi([(X,s) for s in range(-L,L+1)],[(Y,0)],past(Y,k))
    if fn=='ie': return V.cmi([(X,0)],[(Y,0)],past(X,k)+past(Y,k))
    if fn=='dir': return V.cmi(past(X,k)+[(X,0)],[(Y,0)],past(Y,k))
def lib(fn,z,k,f=None,L=None,stride=1,E=GAU):
    x=z[:,[X]];y=z[:,[Y]];w=z[:,[W]]
    kw=dict(estimator=E,stride=stride,**KW)
    if fn=='ais': return nmi.active_information_storage(x,history_window=k,**({'future_window':f} if f else {}),**kw)
    if fn=='pi': return nmi.predictive_information(x,history_window=k,**({'future_window':f} if f else {}),**kw)
    if fn=='cpi': return nmi.cross_predictive_information(source=x,target=y,history_window=k,**({'future_window':f} if f else {}),**kw)
    if fn=='te_xy': return nmi.transfer_entropy(source=x,target=y,history_window=k,**({'future_window':f} if f else {}),**kw)
    if fn=='te_yx': return nmi.transfer_entropy(source=y,target=x,history_window=k,**({'future_window':f} if f else {}),**kw)
    if fn=='cte': return nmi.conditional_transfer_entropy(source=x,target=y,given=w,history_window=k,**({'future_window':f} if f else {}),**kw)
    if fn=='mirate': return nmi.mi_rate(x,y,history_window=k,half_window_x=L,**kw)
    if fn=='ie': return nmi.instantaneous_exchange(x,y,history_window=k,**kw)
    if fn=='dir': return nmi.directed_information_rate(source=x,target=y,history_window=k,**kw)
if __name__=='__main__':
    zs=[V.simulate(8000,s) for s in (1,2,3)]
    # sanity: empirical covariance of simulation vs exact
    print('G0 exact\n',V.G0,'\nemp\n',np.cov(zs[0].T))
    bad=[]
    for fn,Ls in (('ais',[None]),('pi',[None]),('cpi',[None]),('te_xy',[None]),('te_yx',[None]),('cte',[None]),('mirate',[1,2]),('ie',[None]),('dir',[None])):
        for k in (1,2,3):
            for L in Ls:
              for stride in (1,2):
                ex=exact(fn,k,L=L)
                es=[]
                for z in zs:
                    try: es.append(est(lib(fn,z,k,L=L,stride=stride)))
                    except Exception as e: es.append(np.nan); print('ERR',fn,k,L,stride,type(e).__name__,str(e)[:150])
                m=np.nanmean(es)
                flag='' if abs(m-ex)<0.04 else '  <<<<'
                print('%-7s k=%d L=%s stride=%d exact %.4f est mean %.4f (%s)%s'%(fn,k,L,stride,ex,m,' '.join('%.3f'%e for e in es),flag))
