import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
n=8000
rng=np.random.default_rng(5)
x=rng.standard_normal((n+20,1)); e1=0.6*rng.standard_normal((n+20,1)); e2=0.6*rng.standard_normal((n+20,1))
d=3
y=np.roll(x,d,axis=0)+e1; w=y+e2
x,y,w=x[10:-10],y[10:-10],w[10:-10]
# exact: variables [Xs (x_{t-3}), Y, W]: Y=X+e1 (var 1.36), W=Y+e2
S=np.array([[1,1,1],[1,1.36,1.36],[1,1.36,1.36+.36]])
print('exact I(X;Y|W) at the right lag',cmi_gauss(S,[0],[1],[2]),' I(X;Y)',mi_gauss(S,[0],[1]))
for E,name in ((GAU,'gau'),(KSG,'ksg')):
    r=nmi.conditional_mi(x,y,given=w,lag=list(range(-4,6)),estimator=E,**KW)
    print(name, r.dataframe.set_index('lag')['estimate_mean'].round(3).to_dict())
# conditional TE with lag: Y_t=.5Y_{t-1}+.9X_{t-3}+e ; W independent noise-driven copy of y_{t-1}
