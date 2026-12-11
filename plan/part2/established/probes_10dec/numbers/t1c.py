import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
x,y=corr_pair(8000,0.8,6,np.random.default_rng(3))
ex=6*(-0.5*np.log2(1-.64))
print('exact',ex)
print('ksg 6x6 direct',est(nmi.mi(x,y,estimator=KSG,**KW)))
print('ksg 6x6 direct gaussianize False',est(nmi.mi(x,y,estimator=nmi.Estimator('ksg',gaussianize=False),**KW)))
from neural_mi.estimators import *
import neural_mi.estimators as E
print([n for n in dir(E) if 'ksg' in n.lower()])
