import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
common=dict(estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu')
rng=np.random.default_rng(3); M=6000; a=0.8
x=np.zeros(M); e=rng.normal(size=M)*np.sqrt(1-a*a)
for t in range(1,M): x[t]=a*x[t-1]+e[t]
X=x[:,None]
bits=lambda nats: nats/np.log(2)
print('AR1 a=.8: I(x_t;x_{t-k}) bits for k=1,2,3:',[round(bits(-0.5*np.log(1-a**(2*k))),3) for k in (1,2,3)])
for hw,fw in [(1,1),(2,1),(3,1),(1,2),(2,3)]:
    r=nmi.active_information_storage(X,history_window=hw,future_window=fw,**common)
    print('AIS h',hw,'f',fw,round(float(r.dataframe.estimate_mean[0]),3),'expected 0.737')
for hw,fw in [(1,1),(2,2),(1,3)]:
    r=nmi.predictive_information(X,history_window=hw,future_window=fw,**common)
    print('PI h',hw,'f',fw,round(float(r.dataframe.estimate_mean[0]),3), r.settings.get('future_window'))
r=nmi.mi(X,X,lag=[-3,-2,-1,0,1,2,3],**common); print('mi(x,x,lag) ',r.dataframe[['lag','estimate_mean']].round(3).values.tolist() if 'lag' in r.dataframe else r.dataframe.round(3).to_string())
# TE with delay 2
xs=rng.normal(size=M); ys=np.zeros(M); ys[2:]=0.9*xs[:-2]+0.5*rng.normal(size=M-2)
for hw in [1,2,3]:
    r=nmi.transfer_entropy(source=xs[:,None],target=ys[:,None],history_window=hw,**common); print('TE delay2 hw',hw,round(float(r.dataframe.estimate_mean[0]),3),'(expect ~0 for hw=1, ~1.04 for hw>=2)')
# TE future_window
for fw in [1,2]:
    r=nmi.transfer_entropy(source=xs[:,None],target=ys[:,None],history_window=2,future_window=fw,**common); print('TE delay2 hw2 fw',fw,round(float(r.dataframe.estimate_mean[0]),3))
r=nmi.transfer_entropy(source=xs[:,None],target=ys[:,None],history_window=2,stride=2,**common); print('TE stride2',round(float(r.dataframe.estimate_mean[0]),3))
# instantaneous exchange: y(t)=0.9 x(t)+noise
yi=0.9*xs+0.5*rng.normal(size=M)
r=nmi.instantaneous_exchange(xs[:,None],yi[:,None],history_window=1,**common); print('instantaneous_exchange',round(float(r.dataframe.estimate_mean[0]),3),'expect 1.04 (0.9^2/.25 -> .5ln(1+3.24)=%.3f bits)'%bits(0.5*np.log(1+.81/.25)))
r=nmi.transfer_entropy(source=xs[:,None],target=yi[:,None],history_window=1,**common); print('TE hw1 of instantaneous (expect ~0)',round(float(r.dataframe.estimate_mean[0]),3))
