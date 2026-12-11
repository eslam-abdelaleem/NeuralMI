import sys; sys.path.insert(0,'.')
from common import *
import os; sys.path.insert(0, os.path.dirname(__file__))
rows=[]
for d in (1,3):
  for rho in (0.5,0.9):
    for seed in (1,2,3):
      rng=np.random.default_rng(seed)
      x,y=corr_pair(6000,rho,d,rng)
      ex = d*(-0.5*np.log2(1-rho**2))
      for name,E in (('ksg',KSG),('gau',GAU)):
        r=nmi.mi(x,y,estimator=E,**KW)
        print(d,rho,seed,name,'exact %.3f est %.3f'%(ex,est(r)))
x,y=corr_pair(6000,0.8,1,np.random.default_rng(5))
r=nmi.mi(x,y,estimator=GAU,**KW)
print(r.dataframe.columns.tolist()); print(r.dataframe.T)
r2=nmi.mi(x,y,estimator=GAU,output=nmi.Output(units='nats'),**KW)
print('bits',est(r),'nats',est(r2),'ratio',est(r)/est(r2), 'exact bits', -0.5*np.log2(1-.64))
print(r.settings)
