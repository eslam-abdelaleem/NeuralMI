import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
rng=np.random.default_rng(0)
# neuron 0: spikes at 0.05, 0.15, 0.25 ... (one per 0.1 s, center of 0.1 bins); neuron 1: two spikes per 0.1 s at +0.02, +0.07
dur=30.0
n0=np.arange(0.05,dur,0.1)
n1=np.sort(np.concatenate([np.arange(0.02,dur,0.1),np.arange(0.07,dur,0.1)]))
sp=nmi.Spikes([n0,n1],bin_size=0.1,duration=dur)
cont=nmi.Continuous(rng.normal(size=(300,2)),sample_rate=10)
for w,s in [(1.0,1.0),(1.0,0.5)]:
    r=nmi.data.create_dataset(sp,cont,window_size=w,step_size=s,device='cpu')
    d=np.asarray(r.signal('x').data)
    print('window',w,'step',s,'shape',d.shape,'built',r.n_windows_built,'ret',r.n_windows_retained)
    print(' row0 ch0',d[0,0], ' ch1',d[0,1], 'row1 ch0', d[1,0])
# rates
sp2=nmi.Spikes([n0,n1],bin_size=0.1,duration=dur,convert_counts_to_rates=True)
r=nmi.data.create_dataset(sp2,cont,window_size=1.0,step_size=1.0,device='cpu')
d=np.asarray(r.signal('x').data); print('rates row0',d[0,0],d[0,1], 'rates exp 10 and 20')
# spike times representation
sp3=nmi.Spikes([n0,n1],duration=dur)
r=nmi.data.create_dataset(sp3,cont,window_size=1.0,step_size=1.0,device='cpu')
d=np.asarray(r.signal('x').data); print('times shape',d.shape,'row0 n0', d[0,0][:12], 'row1 n0', d[1,0][:12])
r=nmi.data.create_dataset(sp3,cont,window_size=1.0,step_size=0.5,device='cpu')
d=np.asarray(r.signal('x').data); print('step0.5 row1 n0 (starts at .5)', d[1,0][:12])
