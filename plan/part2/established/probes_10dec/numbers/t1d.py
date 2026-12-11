import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
for d,rho in ((1,0.8),(3,0.8),(6,0.8)):
    x,y=corr_pair(8000,rho,d,np.random.default_rng(3))
    print(d,'exact',d*(-0.5*np.log2(1-rho**2)),'lib',est(nmi.mi(x,y,estimator=KSG,**KW)),'ref',ksg_ref(x,y), 'lib no-gaussianize', est(nmi.mi(x,y,estimator=nmi.Estimator('ksg',gaussianize=False,exclusion_window=0),**KW)))
