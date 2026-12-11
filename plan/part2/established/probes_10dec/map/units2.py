import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
rng=np.random.default_rng(2); N=1500
x=rng.normal(size=(N,1)); y=0.8*x+0.6*rng.normal(size=(N,1))
for u in ['bits','nats']:
    r=nmi.mi(x,y,rigorous=nmi.Rigorous(n_chunks=[1,2,3]),estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu',output=nmi.Output(units=u))
    print(u); print(r.repeats.T.to_string())
    print(r.dataframe.T.to_string())
