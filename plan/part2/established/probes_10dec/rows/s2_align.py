import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
import warnings
from harness import *
OFF=1e6
def sig(rate, T, start=0.0, off=0.0, use_ts=False):
    n=int(T*rate); i=np.arange(n)
    t=start+i/rate
    vals=(t*1000.0+off)[:,None]          # value = time in ms (+offset)
    return nmi.Continuous(vals, timestamps=t) if use_ts else nmi.Continuous(vals, sample_rate=rate)
cases=[(100,50,0.1,0.1,False,0.0),(100,50,0.1,0.05,False,0.0),(100,30,0.1,0.1,False,0.0),(100,30,0.1,0.05,False,0.0),
       (100,25,0.2,0.2,False,0.0),(100,25,0.2,0.07,False,0.0),(250,100,0.1,0.03,False,0.0),(100,100,0.1,0.1,True,0.0),
       (100,100,0.1,0.1,False,0.003),(100,50,0.1,0.1,True,0.0),(100,50,0.04,0.02,False,0.0),(120,100,0.1,0.1,False,0.0)]
for rx,ry,w,s,ts,st in cases:
    x=sig(rx,12); y=sig(ry,12,start=st,off=OFF,use_ts=ts)
    x=sig(rx,12,use_ts=ts)
    res,recs=probe(x,y,window_size=w,step_size=s,epochs=6)
    r=recs[0]
    from neural_mi.data.create import PreparedRows
    X0,Y0=r['initial']
    d0=np.abs(X0[:,0,0]-(Y0[:,0,0]-OFF))
    dm=max(np.max(np.abs(Xs[:,0,0]-(Ys[:,0,0]-OFF))) for Xs,Ys in r['shifts'])
    # which row start do rows have relative to ideal i*s?
    ideal=np.arange(len(X0))*s*1000
    dx=np.max(np.abs(X0[:,0,0]-ideal))
    # compare to grid route: end of rows
    dl=np.max(np.abs(X0[:,0,-1]-(Y0[:,0,-1]-OFF)))
    print(f"x {rx}Hz y {ry}Hz w={w} s={s} ts={ts} yoff={st}: n={len(X0)} max|xstart-ystart| @0={d0.max():.1f}ms over shifts={dm:.1f}ms  max|xend-yend|@0={dl:.1f} (periods {1000/rx:.1f},{1000/ry:.1f} ms) x-start-vs-ideal={dx:.1f}")
