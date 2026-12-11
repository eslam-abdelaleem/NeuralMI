import numpy as np, neural_mi as nmi, warnings, time
warnings.filterwarnings('ignore')
rng=np.random.default_rng(6); N=4000
rho=0.8; x=rng.normal(size=(N,1)); y=rho*x+np.sqrt(1-rho**2)*rng.normal(size=(N,1))
levels=[0.0,1.0,3.0]
exact=lambda s: -0.5*np.log2(1-rho**2/(1+s*s))
t=time.time()
common=dict(seed=0,show_progress=False,device='cpu',training=nmi.Training(max_epochs=40,patience=40),model=nmi.Model(embedding_dim=4,hidden_dim=32))
r=nmi.coding_precision(x,y,corruption_levels=levels,corruption_method='noise',n_noise_draws=3,**common)
print(time.time()-t)
print(r.dataframe.round(3).to_string()[:1200])
print('exact bits for noise std = level:',[round(exact(s),3) for s in levels],'| level as variance:',[round(exact(np.sqrt(s)),3) for s in levels])
