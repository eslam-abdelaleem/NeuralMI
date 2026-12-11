import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
OFF=1e6
# y continuous 100 Hz with a pause 3.0-3.5 s ; x spikes: one spike per 0.1 s at phase 0.035 in bins of 0.01
n=1200; t=np.arange(n)/100.0
keep=~((t>=3.0)&(t<3.5))
y=nmi.Continuous((t[keep]*1000+OFF)[:,None], timestamps=t[keep])
sp=np.arange(0,12,0.1)+0.035
x=nmi.Spikes([sp], bin_size=0.01)
res,recs=probe(x,y,window_size=0.1,step_size=0.1,epochs=8)
r=recs[0]
X0,Y0=r['initial']
print('rows',len(X0),'X shape',X0.shape,'Y shape',Y0.shape)
def xstart(X):   # window start in ms from the spike position (bin) : spike at row_start+... 
    pos=np.argmax(X[:,0,:],axis=1)
    return pos
# row k at offset 0 starts at k*100ms (+ pause removal). y first value = start time in ms
ys0=Y0[:,0,0]-OFF
print('offset0: first 3 row starts (y)',ys0[:3],'x spike bin',xstart(X0)[:3])
nstay=0; bad=0
for Xs,Ys in r['shifts']:
    ys=Ys[:,0,0]-OFF
    shift_y=ys-ys0               # how far row start moved in ms
    # x: spike bin position moves by -shift/10 bins relative to offset 0
    shift_x=(xstart(X0)-xstart(Xs))*10.0
    stay=(shift_y==0)
    # spikes may drop out of the window (shifted spike leaves window)-> row empty
    empty=(Xs[:,0,:].sum(1)==0)
    mism=(~empty)&(np.abs(shift_x-shift_y)>10.0)
    bad+=int(mism.sum())
    print(f"  shift: y moved rows={int((~stay).sum())}/{len(ys)} median shift_y={np.median(shift_y):.0f}ms; rows with empty spike window={int(empty.sum())}; x/y shift mismatch>1bin: {int(mism.sum())}; rows unmoved in y but moved in x: {int(((shift_x!=0)&stay&~empty).sum())}; moved in y not in x: {int(((shift_x==0)&~stay&~empty).sum())}")
