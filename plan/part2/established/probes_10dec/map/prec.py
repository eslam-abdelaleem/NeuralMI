import numpy as np, neural_mi as nmi, warnings
common=dict(estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu')
rng=np.random.default_rng(6); N=3000
lab=rng.integers(0,4,size=N)
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter('always')
    r=nmi.mi(nmi.Categorical(lab),nmi.Categorical(lab),window_size=1,**common)
print('cat vs cat identical N=3000',round(float(r.dataframe.estimate_mean[0]),3),'expect 2.0; warnings:',[str(w.message)[:90] for w in W])
# coding_precision noise: x unit variance, y = x*rho+..., corrupted x' = x + s*N(0,1)
rho=0.8; x=rng.normal(size=(N,1)); y=rho*x+np.sqrt(1-rho**2)*rng.normal(size=(N,1))
levels=[0.0,0.5,1.0,2.0]
def exact(s):  # MI(x+n;y) bits, n~N(0,s^2)
    r2=rho**2/(1+s*s); return -0.5*np.log2(1-r2)
for meth in ['noise','rounding']:
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        try:
            r=nmi.coding_precision(x,y,corruption_levels=levels,corruption_method=meth,n_noise_draws=5,**common)
        except Exception as ex:
            print(meth,'ERR',str(ex)[:200]); continue
    print(meth, r.dataframe.round(3).to_string()[:900])
print('exact for noise std=level (bits):',[round(exact(s),3) for s in levels])
print('exact if level = variance:',[round(exact(np.sqrt(s)),3) for s in levels])
