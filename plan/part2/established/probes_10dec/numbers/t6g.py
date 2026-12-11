import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
n=6000
rng=np.random.default_rng(8)
x=rng.standard_normal(n+50); y=np.zeros(n+50)
for t in range(3,n+50): y[t]=0.5*y[t-1]+0.9*x[t-3]+0.5*rng.standard_normal()
x=x[50:,None]; y=y[50:,None]
for lag_s,lag_n in ((0.02,2),(0.0,0),(0.03,3),(0.01,1),(0.025,None)):
    try:
        a=est(nmi.transfer_entropy(source=nmi.Continuous(x,sample_rate=100),target=nmi.Continuous(y,sample_rate=100),history_window=1,lag=lag_s,estimator=GAU,**KW))
    except Exception as e: a='ERR %s'%str(e)[:120]
    b=est(nmi.transfer_entropy(source=x,target=y,history_window=1,lag=lag_n,estimator=GAU,**KW)) if lag_n is not None else None
    print('TE lag %s s: %s | arrays lag %s: %s'%(lag_s,a,lag_n,b))
# unit invariance of mi: x scaled and shifted
x2,y2=corr_pair(5000,0.7,2,np.random.default_rng(1))
a=est(nmi.mi(x2,y2,estimator=GAU,**KW)); b=est(nmi.mi(10*x2+5,y2*0.01-3,estimator=GAU,**KW))
c=est(nmi.mi(x2,y2,estimator=KSG,**KW)); d=est(nmi.mi(10*x2+5,y2*0.01-3,estimator=KSG,**KW))
print('scale invariance gau',a,b,'ksg',c,d)
# swap symmetry
print('mi(x,y)-mi(y,x) gau',a-est(nmi.mi(y2,x2,estimator=GAU,**KW)),'ksg',c-est(nmi.mi(y2,x2,estimator=KSG,**KW)))
