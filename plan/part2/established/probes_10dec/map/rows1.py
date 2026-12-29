import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
N=300
def mk(C=3, off=0):
    return (np.arange(N)[:,None]*10+np.arange(C)[None,:]+off).astype(float)   # value = 10*sample + channel
x=mk(3); y=mk(2,5000)
bad=0; tot=0
def check(name, X, Y, w, s, sig_x, sig_y, tstep=1.0, grid=False):
    global bad, tot
    rows=nmi.data.create_dataset(sig_x, sig_y, window_size=w, step_size=s, device='cpu')
    d=np.asarray(rows.signal('x').data)
    # shape and values: find, for each row, its start sample via channel0 of first position
    nrow=d.shape[0]
    # orientation
    # try (n, C, T) or (n, T, C)
    if d.ndim==3:
        if d.shape[1]==3: arr=d.transpose(0,2,1); ori='nCT'
        else: arr=d; ori='nTC'
    else: arr=d.reshape(nrow,-1,3) if False else d; ori='2d'
    ok=True; starts=[]
    if arr.ndim==3:
        T=arr.shape[1]
        for r in range(nrow):
            st=arr[r,0,0]/10
            starts.append(st)
            exp=(np.arange(st,st+T)[:,None]*10+np.arange(3)[None,:])
            if not np.allclose(arr[r],exp): ok=False
    tot+=1
    # prediction of count
    print(f"{name:40s} w={w} s={s} n_built={rows.n_windows_built} n_ret={rows.n_windows_retained} shape={d.shape} ori={ori} rows_ok={ok} starts={sorted(set(np.diff(starts)))[:3] if len(starts)>1 else starts[:2]} first={starts[:3]} last={starts[-1] if starts else None}")
    if not ok: bad+=1
t=np.arange(N)*0.01
for (w,s) in [(1,1),(5,5),(5,1),(10,3),(7,7)]:
    check('plain arrays', x,y,w,s,x,y)
    check('Continuous sample_rate=100', x,y,w*0.01,s*0.01,nmi.Continuous(x,sample_rate=100),nmi.Continuous(y,sample_rate=100))
    check('Continuous timestamps', x,y,w*0.01,s*0.01,nmi.Continuous(x,timestamps=t),nmi.Continuous(y,timestamps=t))
