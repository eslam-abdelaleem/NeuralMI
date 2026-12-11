import numpy as np, neural_mi as nmi, warnings, time
warnings.filterwarnings('ignore')
rng=np.random.default_rng(9); N=4000
res={}
for d in [1,3]:
    z=rng.normal(size=(N,d)); A=rng.normal(size=(d,10)); x=z@A+0.1*rng.normal(size=(N,10))
    t=time.time()
    r=nmi.dimensionality(x,embedding_dims=[1,2,3,4,5],n_restarts=2,n_channel_splits=2,seed=0,show_progress=False,device='cpu',
        training=nmi.Training(max_epochs=25,patience=25),model=nmi.Model(hidden_dim=32))
    print('true dim',d,'time',round(time.time()-t,1)); print(r.dataframe.round(3).to_string()[:900]); print(r.settings.get('dimension'), getattr(r,'dimension',None))
