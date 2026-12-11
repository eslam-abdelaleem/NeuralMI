import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
n=6000
rng=np.random.default_rng(3)
X=rng.choice([-1.,1.],(n,1))+0.1*rng.standard_normal((n,1)); W=rng.choice([-1.,1.],(n,1))+0.1*rng.standard_normal((n,1))
Y=np.sign(X)*np.sign(W)+0.1*rng.standard_normal((n,1))
print('ref ksg I(XW;Y)',ksg_ref(np.hstack([X,W]),Y))
print('ref ksg I(X;Y)',ksg_ref(X,Y), 'I(W;Y)',ksg_ref(W,Y))
print('ref ksg cmi-ish: ',ksg_ref(np.hstack([X,W]),Y)-ksg_ref(X,Y)-ksg_ref(W,Y))
