import numpy as np, neural_mi as nmi, warnings
rng=np.random.default_rng(0)
n0=np.arange(0.05,30,0.1)
cx=rng.normal(size=(300,2)); cy=rng.normal(size=(300,2))
def run(label,a,b,w,s):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        r=nmi.data.create_dataset(a,b,window_size=w,step_size=s,device='cpu')
    d=np.asarray(r.stream('x').data)
    print(f"{label:45s} w={w} s={s} built={r.n_windows_built} ret={r.n_windows_retained} nrows={d.shape[0]} warns={[str(x.message)[:60] for x in W]}")
for w,s in [(1.0,1.0),(2.0,1.0),(0.5,0.5)]:
    run('cont(10Hz,30s) vs cont(10Hz)',nmi.Continuous(cx,sample_rate=10),nmi.Continuous(cy,sample_rate=10),w,s)
    run('spikes bin.1 dur30 vs cont',nmi.Spikes([n0],bin_size=0.1,duration=30.0),nmi.Continuous(cy,sample_rate=10),w,s)
    run('spikes times dur30 vs cont',nmi.Spikes([n0],duration=30.0),nmi.Continuous(cy,sample_rate=10),w,s)
    run('spikes bin.1 (no duration) vs cont',nmi.Spikes([n0],bin_size=0.1),nmi.Continuous(cy,sample_rate=10),w,s)
    run('spikes vs spikes dur30',nmi.Spikes([n0],bin_size=0.1,duration=30.0),nmi.Spikes([n0+0.01],bin_size=0.1,duration=30.0),w,s)
