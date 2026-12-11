import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
n=6000
def run(label, X, W, Y, S):
    # S: covariance over [X,W,Y] ordering, 1 channel each
    ex_cmi = cmi_gauss(S,[0],[2],[1])
    ex_ii = mi_gauss(S,[0,1],[2]) - mi_gauss(S,[0],[2]) - mi_gauss(S,[1],[2])
    for name,E in (('gau',GAU),('ksg',KSG)):
        r=nmi.conditional_mi(X,Y,given=W,estimator=E,**KW)
        r2=nmi.interaction_information(X,Y,W,estimator=E,**KW)
        print(label,name,'cond_mi exact %.3f est %.3f | II exact %.3f est %.3f'%(ex_cmi,est(r),ex_ii,est(r2)))
for seed in (1,2):
    rng=np.random.default_rng(seed)
    # chain X->W->Y
    X=rng.standard_normal((n,1)); W=0.9*X+0.5*rng.standard_normal((n,1)); Y=0.9*W+0.5*rng.standard_normal((n,1))
    S=np.cov(np.hstack([X,W,Y]).T)  # use population cov instead:
    a,b,s=0.9,0.9,0.5
    vx=1; vw=a*a+s*s; vy=b*b*vw+s*s
    Sp=np.array([[vx,a,a*b],[a,vw,b*vw],[a*b,b*vw,vy]])
    run('chain%d'%seed,X,W,Y,Sp)
    # common cause W -> X, W -> Y
    W=rng.standard_normal((n,1)); X=0.8*W+0.6*rng.standard_normal((n,1)); Y=0.8*W+0.6*rng.standard_normal((n,1))
    Sp=np.array([[1,0.8,0.64],[0.8,1,0.8],[0.64,0.8,1]]) # X var=0.64+0.36=1
    run('cc%d'%seed,X,W,Y,Sp)
    # collider-like: Y=X+W+e, X,W indep
    X=rng.standard_normal((n,1)); W=rng.standard_normal((n,1)); Y=X+W+0.7*rng.standard_normal((n,1))
    Sp=np.array([[1,0,1],[0,1,1],[1,1,2+0.49]])
    run('sum%d'%seed,X,W,Y,Sp)
# XOR
rng=np.random.default_rng(3)
X=rng.choice([-1.,1.],(n,1))+0.1*rng.standard_normal((n,1)); W=rng.choice([-1.,1.],(n,1))+0.1*rng.standard_normal((n,1))
Y=np.sign(X)*np.sign(W)+0.1*rng.standard_normal((n,1))
for name,E in (('ksg',KSG),):
    r2=nmi.interaction_information(X,Y,W,estimator=E,**KW)
    rc=nmi.conditional_mi(X,Y,given=W,estimator=E,**KW)
    rx=nmi.mi(X,Y,estimator=E,**KW)
    print('xor II est',est(r2),'cmi',est(rc),'mi',est(rx),'expected II ~ +1, cmi ~1, mi ~0')
    print(r2.dataframe.T)
