import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
n0=np.arange(0.0,30,0.1)+0.05   # spikes at 0.05..29.95
for w,s in [(10.0,5.0),(10.0,1.0),(5.0,1.0),(2.0,1.0)]:
    a=nmi.Spikes([n0],bin_size=0.1,duration=30.0); b=nmi.Spikes([n0+0.01],bin_size=0.1,duration=30.0)
    r=nmi.data.create_dataset(a,b,window_size=w,step_size=s,device='cpu')
    d=np.asarray(r.stream('x').data)
    full=sum(1 for row in d if (row[0]>0).sum()>=0.9*w*10)
    print(f"spk+spk dur=30 w={w} s={s}: rows={d.shape[0]}, rows with all bins inside recording={ (d.shape[0]) - sum(1 for row in d if row[0][-1]==0 and row[0].sum()<w*10*0.99)}, last row spike count={d[-1,0].sum():.0f} of {w*10:.0f} possible, rows expected if every window must lie in [0,30]: {int((30-w)//s)+1}")
