import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
common=dict(estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu')
rng=np.random.default_rng(5)
# 1) aggregation of repeats
N=1200; x=rng.normal(size=(N,2)); y=x+rng.normal(size=(N,2))
r=nmi.mi(x,y,n_repeats=4,window_size=4,step_size=2,**common)
e=r.repeats.estimate.values
print('repeats',np.round(e,4),'mean',e.mean().round(5),'df mean',r.dataframe.estimate_mean[0].round(5),'std ddof1',e.std(ddof=1).round(5),'ddof0',e.std(ddof=0).round(5),'df std',r.dataframe.estimate_std[0].round(5))
# 2) categorical MI = log2(4)=2 bits
k=4; lab=rng.integers(0,k,size=N)
for enc in [None,'one_hot','ordinal','embedding']:
    try:
        kw={} if enc is None else {'encoding_method':enc}
        cat=nmi.Categorical(lab,**kw)
        r=nmi.mi(cat,nmi.Continuous(np.eye(k)[lab]+0.01*rng.normal(size=(N,k))),window_size=1,**common); print('categorical',enc,round(float(r.dataframe.estimate_mean[0]),3),'expect ~2')
    except Exception as ex: print('categorical',enc,'ERR',str(ex)[:140])
# categorical vs categorical, identical labels
r=nmi.mi(nmi.Categorical(lab),nmi.Categorical(lab),window_size=1,**common); print('cat vs cat identical',round(float(r.dataframe.estimate_mean[0]),3),'expect 2')
# 3) gaussian estimator exact
rho=0.8; z=rng.normal(size=(N,1)); w_=rho*z+np.sqrt(1-rho**2)*rng.normal(size=(N,1))
r=nmi.mi(z,w_,estimator=nmi.Estimator('gaussian'),seed=0,show_progress=False,device='cpu'); print('gaussian estimator',round(float(r.dataframe.estimate_mean[0]),3),'exact',round(-0.5*np.log2(1-rho**2),3))
# 4) rigorous KSG vs exact
N=3000; z=rng.normal(size=(N,1)); w_=rho*z+np.sqrt(1-rho**2)*rng.normal(size=(N,1))
r0=nmi.mi(z,w_,**common)
r1=nmi.mi(z,w_,rigorous=nmi.Rigorous(n_chunks=[1,2,3,4,5,6]),**common)
print('ksg plain',round(float(r0.dataframe.estimate_mean[0]),3),'rigorous',round(float(r1.dataframe.estimate_mean[0]),3),'exact',round(-0.5*np.log2(1-rho**2),3), 'err',r1.dataframe.estimate_error[0].round(3))
# 5) Preprocessing channel transforms invariance
x3=rng.normal(size=(N,3)); y3=x3@rng.normal(size=(3,3))*0.5+rng.normal(size=(N,3))
base=nmi.mi(x3,y3,**common).dataframe.estimate_mean[0]
for ct in ['std','zca','pca','copula']:
    v=nmi.mi(x3,y3,preprocessing=nmi.Preprocessing(channel_transform=ct),**common).dataframe.estimate_mean[0]; print('channel_transform',ct,round(float(v),3),'base',round(float(base),3))
# scaling x by a constant 1000 and shifting: KSG invariance?
v=nmi.mi(x3*1000+5,y3,**common).dataframe.estimate_mean[0]; print('x*1000+5',round(float(v),3))
v=nmi.mi(x3*1e-6,y3,**common).dataframe.estimate_mean[0]; print('x*1e-6',round(float(v),3))
