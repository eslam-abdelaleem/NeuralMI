import sys,os,time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ps=[]
N=300
for s in range(N):
    rng=np.random.default_rng(5000+s)
    x=rng.standard_normal((2000,1)); y=rng.standard_normal((2000,1))
    r=nmi.mi(x,y,estimator=GAU,permutation=nmi.Permutation(n_permutations=19),**KW)
    ps.append(float(r.get('p_value')))
ps=np.array(ps)
print('N',N,'share<=.05 %.3f share<=.2 %.3f share<=.5 %.3f'%(np.mean(ps<=.05+1e-9),np.mean(ps<=.2+1e-9),np.mean(ps<=.5+1e-9)))
print(np.bincount(np.round(ps*20).astype(int),minlength=21)[1:])
# different shuffle method
ps=[]
for s in range(150):
    rng=np.random.default_rng(9000+s)
    x=rng.standard_normal((2000,1)); y=rng.standard_normal((2000,1))
    r=nmi.mi(x,y,estimator=GAU,permutation=nmi.Permutation(n_permutations=19,shuffle_method='block'),**KW)
    ps.append(float(r.get('p_value')))
ps=np.array(ps)
print('block N=150 share<=.05 %.3f share<=.2 %.3f'%(np.mean(ps<=.05+1e-9),np.mean(ps<=.2+1e-9)))
