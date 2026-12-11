import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
n=6000
lags=list(range(-6,7))
def delayed(d,seed,noise=0.5):
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((n+20,1))
    # y_t = x_{t-d} + noise
    y=np.roll(x,d,axis=0)+noise*rng.standard_normal((n+20,1))
    return x[10:-10],y[10:-10]
def show(r):
    df=r.dataframe
    return df.set_index('lag')['estimate_mean']
for d in (3,-3,0,1,-1):
    x,y=delayed(d,d+10)
    for name,E in (('gau',GAU),('ksg',KSG)):
        s=show(nmi.mi(x,y,lag=lags,estimator=E,**KW))
        peak=s.idxmax()
        print('mi d=%d %s peak lag %s  values at peak %.3f, others max %.3f'%(d,name,peak,s.max(),s.drop(peak).max()), 'OK' if peak==d else '<<<<')
# generator
from neural_mi import generators
x,y,ex=generators.generate_lagged_pair(n_samples=5000,lag=30)
r=nmi.mi(x,y,lag=[-30,0,29,30,31],estimator=GAU,**KW)
print('generator lag30 exact',ex); print(r.dataframe[['lag','estimate_mean']])
# with sample_rate
x,y=delayed(3,99)
r=nmi.mi(nmi.Continuous(x,sample_rate=100),nmi.Continuous(y,sample_rate=100),lag=[0,0.01,0.02,0.03,0.04,-0.03],estimator=GAU,**KW)
print(r.dataframe[['lag','estimate_mean']])
# timestamps with sample units? lag counts samples
t=np.arange(len(x))/100.
r=nmi.mi(nmi.Continuous(x,timestamps=t),nmi.Continuous(y,timestamps=t),lag=[0,1,2,3,4],estimator=GAU,**KW)
print('timestamps (lag in samples per doc)');print(r.dataframe[['lag','estimate_mean']])
