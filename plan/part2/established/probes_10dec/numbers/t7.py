import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
np.set_printoptions(precision=3,suppress=True)
n=6000
rng=np.random.default_rng(2)
x=rng.standard_normal((n,3)); x[:,2]=0.8*x[:,0]+0.6*rng.standard_normal(n)
ex=-0.5*np.log2(1-0.64)
print('exact at pair (0,2)',ex)
for name,E in (('gau',GAU),('ksg',KSG)):
    r=nmi.mi(x,pairwise=True,estimator=E,window_size=1,**KW) if False else nmi.mi(x,pairwise=True,estimator=E,**KW)
    print(name,'x only'); print(r.get('estimate_matrix')); print(r.dataframe)
# names
rec=nmi.Continuous(x,channel_names=['a','b','c'])
r=nmi.mi(rec,pairwise=True,estimator=GAU,window_size=1,**KW)
print(r.dataframe); print(r.get('estimate_matrix'))
# x against y: y is 2 channels, y1 = x chan 1 (dependent with x[:,1]) 
y=rng.standard_normal((n,2)); y[:,1]=0.8*x[:,1]+0.6*rng.standard_normal(n)
r=nmi.mi(x,y,pairwise=True,estimator=GAU,**KW)
print('x(3) vs y(2): high should be at row 1 (x ch1) col 1 (y ch1)'); print(r.get('estimate_matrix'), r.get('estimate_matrix').shape); print(r.dataframe)
# list of pairs
r=nmi.mi(x,pairwise=[(0,2),(1,2)],estimator=GAU,**KW)
print('list'); print(r.get('estimate_matrix')); print(r.dataframe)
