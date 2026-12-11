import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
common=dict(estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu')
rng=np.random.default_rng(1)
N=3000
x=rng.normal(size=(N,3)); y=rng.normal(size=(N,2))
y[:,1]=x[:,0]+0.5*rng.normal(size=N)   # x ch0 -> y ch1 ; rho^2=1/(1+.25)=.8 ; MI=-.5 ln(1-.8)=0.805 nats
r=nmi.mi(x,y,pairwise=True,**common)
df=r.dataframe
print(df.columns.tolist()); print(df[[c for c in df.columns if c.startswith('channel') or c=='estimate_mean']].round(3).to_string())
print('expected: (x0,y1)=1.161 bits (0.805 nats), all others 0')
# TE direction: y(t)=0.8 x(t-1)+noise ; x white
M=4000
xs=rng.normal(size=M); ys=np.zeros(M); 
ys[1:]=0.9*xs[:-1]+0.5*rng.normal(size=M-1)
for hw in [1,2]:
    r=nmi.transfer_entropy(source=xs[:,None],target=ys[:,None],history_window=hw,both_directions=True,**common)
    print('TE hw',hw,'x->y',r.dataframe[['estimate_mean']].values.ravel(), 'reverse', r.dataframe.filter(like='reverse').round(3).values.ravel(), r.dataframe.columns.tolist())
# TE pairwise orientation: x2 col0 drives col1
Z=np.zeros((M,3)); Z[:,0]=rng.normal(size=M); Z[:,2]=rng.normal(size=M); Z[1:,1]=0.9*Z[:-1,0]+0.5*rng.normal(size=M-1)
r=nmi.transfer_entropy(Z,history_window=1,pairwise=True,both_directions=True,**common)
print(r.dataframe.round(3).drop(columns=[c for c in r.dataframe.columns if c in ('config_id',)]).to_string())
print('expected TE(0->1)=0.5*ln(1+.81/.25)=%.3f nats'%(0.5*np.log(1+.81/.25)))
