import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
n0=np.arange(0.05,30,0.1); n1=np.arange(0.02,30,0.5)
a=nmi.Spikes([n0,n1],bin_size=0.1,duration=30.0); b=nmi.Spikes([n0],bin_size=0.1,duration=30.0)
r=nmi.data.create_dataset(a,b,window_size=1.0,step_size=1.0,device='cpu')
d=np.asarray(r.stream('x').data)
print('ch1 per-row sums',d[:,1].sum(1))
print('first row ch1 bins',d[0,1], 'last row ch1', d[-1,1])
# times representation
a=nmi.Spikes([n1],duration=30.0)
r=nmi.data.create_dataset(a,b,window_size=1.0,step_size=1.0,device='cpu')
d=np.asarray(r.stream('x').data); print('times rows',d.shape, d[0,0][:5], d[-1,0][:5])
cnt=[(row[0]>0).sum() for row in d]; print('n spikes in times rows',sum(cnt),'(0.02 is >0 so ok)')
