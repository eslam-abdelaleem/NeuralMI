import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
common=dict(estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu')
rng=np.random.default_rng(7); N=4000
def gmi(C,a,b):  # nats, gaussian MI between index sets
    d=lambda idx: np.linalg.slogdet(C[np.ix_(idx,idx)])[1]
    return 0.5*(d(a)+d(b)-d(a+b))
def cmi(C,a,b,c):
    d=lambda idx: np.linalg.slogdet(C[np.ix_(idx,idx)])[1]
    return 0.5*(d(a+c)+d(b+c)-d(c)-d(a+b+c))
# redundancy: x=s+n1, w=s+n2, y=s+n3
s=rng.normal(size=N); x=s+rng.normal(size=N); w=s+rng.normal(size=N); y=s+rng.normal(size=N)
Z=np.c_[x,w,y]; C=np.cov(Z.T)  # variables 0=x,1=w,2=y
K=1/np.log(2)
exact_ii=(gmi(C,[0,1],[2])-gmi(C,[0],[2])-gmi(C,[1],[2]))*K
exact_cmi=cmi(C,[0],[2],[1])*K
r=nmi.interaction_information(x[:,None],y[:,None],w[:,None],**common); print('II redundancy',round(float(r.dataframe.estimate_mean[0]),3),'expected (formula I(X,W;Y)-I(X;Y)-I(W;Y), sample cov) ',round(exact_ii,3))
r=nmi.conditional_mi(x[:,None],y[:,None],given=w[:,None],**common); print('CMI x;y|w',round(float(r.dataframe.estimate_mean[0]),3),'expected',round(exact_cmi,3))
# argument roles in interaction_information: swap x and w -> II symmetric in x,w
r2=nmi.interaction_information(w[:,None],y[:,None],x[:,None],**common); print('II(w,y,x)',round(float(r2.dataframe.estimate_mean[0]),3))
r3=nmi.interaction_information(x[:,None],w[:,None],y[:,None],**common); print('II(x,w,y) (y as target role swapped)',round(float(r3.dataframe.estimate_mean[0]),3), '(II is symmetric in all three by the McGill identity -> same)')
# synergy XOR-like in gaussian: y = x+w+n
x=rng.normal(size=N); w=rng.normal(size=N); y=x+w+rng.normal(size=N)
C=np.cov(np.c_[x,w,y].T); e=(gmi(C,[0,1],[2])-gmi(C,[0],[2])-gmi(C,[1],[2]))*K
r=nmi.interaction_information(x[:,None],y[:,None],w[:,None],**common); print('II synergy',round(float(r.dataframe.estimate_mean[0]),3),'expected',round(e,3))
# pairwise + lag: y ch1 = x ch0 delayed 3
xx=rng.normal(size=(N,2)); yy=rng.normal(size=(N,2)); yy[3:,1]=xx[:-3,0]+0.3*rng.normal(size=N-3)
r=nmi.mi(xx,yy,pairwise=True,lag=[0,3],**common); d=r.dataframe
print(d[[c for c in d.columns if c in ('lag','channel_x','channel_y','estimate_mean')]].round(2).to_string())
