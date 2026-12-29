import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
rng=np.random.default_rng(0)
n0=np.arange(0.05,30,0.1)
cy=rng.normal(size=(300,2))
# spikes vs spikes: last window of w=2 s=1, duration 30
a=nmi.Spikes([n0],bin_size=0.1,duration=30.0); b=nmi.Spikes([n0+0.01],bin_size=0.1,duration=30.0)
r=nmi.data.create_dataset(a,b,window_size=2.0,step_size=1.0,device='cpu')
d=np.asarray(r.signal('x').data)
print('spk-spk w=2: n rows',d.shape[0],'last row counts per bin', d[-1,0], ' (bins 20; recording ends at bin 10)')
for dur in [29.9,30.0,30.1]:
    a=nmi.Spikes([n0],bin_size=0.1,duration=dur)
    r=nmi.data.create_dataset(a,nmi.Continuous(cy,sample_rate=10),window_size=1.0,step_size=1.0,device='cpu')
    print('dur',dur,'spk+cont built',r.n_windows_built)
    r=nmi.data.create_dataset(a,nmi.Spikes([n0],bin_size=0.1,duration=dur),window_size=1.0,step_size=1.0,device='cpu')
    print('dur',dur,'spk+spk built',r.n_windows_built)
# continuous with different rates, y 5Hz
c5=rng.normal(size=(150,2))
r=nmi.data.create_dataset(nmi.Continuous(cy,sample_rate=10),nmi.Continuous(c5,sample_rate=5),window_size=1.0,step_size=1.0,device='cpu')
print('cont10 vs cont5 built',r.n_windows_built)
r=nmi.data.create_dataset(nmi.Continuous(cy,sample_rate=10),nmi.Continuous(cy,sample_rate=10),window_size=1.0,step_size=1.0,device='cpu')
print('cont10 vs cont10 built',r.n_windows_built)
r=nmi.data.create_dataset(cy,cy,window_size=10,step_size=10,device='cpu'); print('plain w10',r.n_windows_built)
