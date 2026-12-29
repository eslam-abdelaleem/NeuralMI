import numpy as np, neural_mi as nmi, warnings
rng=np.random.default_rng(0)
n0=np.arange(0.05,30,0.1)   # 300 spikes, one per 0.1 s
n1=np.arange(0.02,30,0.5)   # 60 spikes
cy=rng.normal(size=(300,2))
def tot(label,a,b,w,s):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        r=nmi.data.create_dataset(a,b,window_size=w,step_size=s,device='cpu')
    d=np.asarray(r.signal('x').data)
    if d.ndim==3 and d.shape[2]>0:
        # counts representation: sum; times representation: count non-padding (>0 or == times)
        print(f"{label:34s} w={w} s={s} rows={d.shape[0]} sum_ch0={d[:,0].sum():.1f} sum_ch1={d[:,1].sum():.1f} warns={[str(x.message)[:70] for x in W]}")
for w,s in [(1.0,1.0),(2.0,2.0),(5.0,5.0)]:
    tot('bins spk+spk dur30',nmi.Spikes([n0,n1],bin_size=0.1,duration=30.0),nmi.Spikes([n0],bin_size=0.1,duration=30.0),w,s)
    tot('bins spk+cont dur30',nmi.Spikes([n0,n1],bin_size=0.1,duration=30.0),nmi.Continuous(cy,sample_rate=10),w,s)
    tot('cont+cont ch0 = sample sum',nmi.Continuous(np.ones((300,2)),sample_rate=10),nmi.Continuous(cy,sample_rate=10),w,s)
print('expected sum_ch0=300 (neuron 0 spikes), sum_ch1=60')
