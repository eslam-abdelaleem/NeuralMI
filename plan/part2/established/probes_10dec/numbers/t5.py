import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t4 import *
import t4
A=[[0.6,0,0,0],[0,0.5,0,0.9],[0,0.5,0.6,0],[0.9,0,0,0]]
Sig=np.diag([1,0.5,1,0.3]); Sig[0,1]=Sig[1,0]=0.4
Vv=VAR1(A,Sig); t4.V=Vv
z=Vv.simulate(5000,4)[:,:3]
d={'x':z[:,[0]],'y':z[:,[1]],'w':z[:,[2]]}
P=lambda p,k:[(p,-s) for s in range(k,0,-1)]
F=lambda p,f:[(p,s) for s in range(f)]
k=2
specs={
 'ais':(dict(A=P('x',k),B=F('x',1)),lambda E:nmi.active_information_storage(d['x'],history_window=k,estimator=E,**KW)),
 'pi':(dict(A=P('x',k),B=F('x',k)),lambda E:nmi.predictive_information(d['x'],history_window=k,estimator=E,**KW)),
 'cpi':(dict(A=P('x',k),B=F('y',k)),lambda E:nmi.cross_predictive_information(source=d['x'],target=d['y'],history_window=k,estimator=E,**KW)),
 'te':(dict(A=P('x',k),B=F('y',1),C=P('y',k)),lambda E:nmi.transfer_entropy(source=d['x'],target=d['y'],history_window=k,estimator=E,**KW)),
 'te_f2':(dict(A=P('x',k),B=F('y',2),C=P('y',k)),lambda E:nmi.transfer_entropy(source=d['x'],target=d['y'],history_window=k,future_window=2,estimator=E,**KW)),
 'cte':(dict(A=P('x',k),B=F('y',1),C=P('y',k)+P('w',k)),lambda E:nmi.conditional_transfer_entropy(source=d['x'],target=d['y'],given=d['w'],history_window=k,estimator=E,**KW)),
 'mirate':(dict(A=[('x',s) for s in range(-3,4)],B=[('y',0)],C=P('y',k)),lambda E:nmi.mi_rate(d['x'],d['y'],history_window=k,half_window_x=3,estimator=E,**KW)),
 'ie':(dict(A=[('x',0)],B=[('y',0)],C=P('x',k)+P('y',k)),lambda E:nmi.instantaneous_exchange(d['x'],d['y'],history_window=k,estimator=E,**KW)),
 'dir':(dict(A=P('x',k)+[('x',0)],B=[('y',0)],C=P('y',k)),lambda E:nmi.directed_information_rate(source=d['x'],target=d['y'],history_window=k,estimator=E,**KW)),
 'mi_w1':(dict(A=[('x',0)],B=[('y',0)]),lambda E:nmi.mi(d['x'],d['y'],window_size=1,estimator=E,**KW)),
}
for nm,(spec,f) in specs.items():
    for ename,E in (('gau',GAU),('ksg',KSG)):
        c=nmi.custom_quantity({k_:v for k_,v in d.items()},spec,estimator=E,**KW)
        n=f(E)
        print('%-7s %s custom %.5f named %.5f %s'%(nm,ename,est(c),est(n),'' if abs(est(c)-est(n))<1e-6 else '<<<<'))
