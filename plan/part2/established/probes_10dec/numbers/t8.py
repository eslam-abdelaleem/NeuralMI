import sys,os,time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
def pv(r): return float(r.get('p_value'))
def ar1(n,phi,rng):
    e=rng.standard_normal(n+200); z=np.zeros(n+200)
    for t in range(1,n+200): z[t]=phi*z[t-1]+e[t]
    return z[200:,None]
t0=time.time()
for label,gen,E,call in (
  ('iid mi gau', lambda r:(r.standard_normal((2000,1)),r.standard_normal((2000,1))), GAU,'mi'),
  ('iid mi ksg', lambda r:(r.standard_normal((2000,1)),r.standard_normal((2000,1))), KSG,'mi'),
  ('AR(.9) indep mi gau', lambda r:(ar1(2000,.9,r),ar1(2000,.9,r)), GAU,'mi'),
  ('AR(.9) indep mi ksg', lambda r:(ar1(2000,.9,r),ar1(2000,.9,r)), KSG,'mi'),
  ('iid TE gau', lambda r:(ar1(2000,.5,r),ar1(2000,.5,r)), GAU,'te'),
  ):
    ps=[]
    for s in range(40):
        rng=np.random.default_rng(1000+s)
        x,y=gen(rng)
        if call=='mi': r=nmi.mi(x,y,estimator=E,permutation=nmi.Permutation(n_permutations=19),**KW)
        else: r=nmi.transfer_entropy(source=x,target=y,history_window=2,estimator=E,permutation=nmi.Permutation(n_permutations=19),**KW)
        ps.append(pv(r))
    ps=np.array(ps)
    print('%-22s n=40 share<=0.05: %.3f (expected .05)  share<=0.2: %.3f (expected .2)  min p %.3f  time %.0fs'%(label,np.mean(ps<=0.05+1e-12),np.mean(ps<=0.2+1e-12),ps.min(),time.time()-t0), ' hist',np.bincount(np.round(ps*20).astype(int),minlength=21)[1:])
# strong dependence
rng=np.random.default_rng(1); x,y=corr_pair(2000,0.8,1,rng)
for E in (GAU,KSG):
    r=nmi.mi(x,y,estimator=E,permutation=nmi.Permutation(n_permutations=19),**KW)
    print('strong dependence p',pv(r),'expected',1/20, 'null max',max(r.get('null_distribution')))
