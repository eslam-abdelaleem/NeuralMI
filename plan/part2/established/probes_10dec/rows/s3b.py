import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
import neural_mi.data.shifters as SH
DRAWS=[]
o=SH.GridShifter.random_shift
def rs(self,g=None):
    v=o(self,g); DRAWS.append(v); return v
SH.GridShifter.random_shift=rs
OFF=1e6
n=1200; t=np.arange(n)/100.0
y=nmi.Continuous((t*1000+OFF)[:,None], timestamps=t)
sp=np.arange(0,12,0.1)+0.035
x=nmi.Spikes([sp], bin_size=0.01)
res,recs=probe(x,y,window_size=0.1,step_size=0.1,epochs=8)
r=recs[0]; X0,Y0=r['initial']
print('draws (ms)',[round(d*1000,2) for d in DRAWS])
ys0=Y0[:,0,0]-OFF
print('row0 start y',ys0[:3], 'spike pos', np.argmax(X0[:3,0,:],1))
for d,(Xs,Ys) in zip(DRAWS,r['shifts']):
    ys=Ys[:,0,0]-OFF
    print(f"draw {d*1000:6.2f}ms: y start row0={ys[0]:.0f} (ideal start {ys0[0]+d*1000:.2f}); spike bin row0={np.argmax(Xs[0,0])}  (expected bin {int((95-d*1000)//10) if d*1000<95 else None})")
