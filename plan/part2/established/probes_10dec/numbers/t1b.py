import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
for d in (1,2):
  for w in (1,3):
    for step in (None,1,2):
      rng=np.random.default_rng(11)
      x,y=corr_pair(8000,0.8,d,rng)
      ex = w*d*(-0.5*np.log2(1-.64))
      kw=dict(window_size=w)
      if step: kw['step_size']=step
      for name,E in (('gau',GAU),('ksg',KSG)):
        r=nmi.mi(x,y,estimator=E,**kw,**KW)
        print('d',d,'w',w,'step',step,name,'exact %.3f est %.3f'%(ex,est(r)))
