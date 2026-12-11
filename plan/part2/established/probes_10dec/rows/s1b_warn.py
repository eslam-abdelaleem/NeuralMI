import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
import warnings
from harness import *
x=(np.arange(1500)*10.0)[:,None]; y=x+100000
def run(w,s,**kw):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        res,recs=probe(x,y,window_size=w,step_size=s,epochs=4,**kw)
    r=recs[0]; tr,te=r['split']; X0,_=r['initial']
    def U(rows,idx):
        s_=set()
        for i in idx: s_|=set(np.round(rows[i,0]).astype(int).tolist())
        return s_
    worst=max(len(U(Xs,tr)&U(X0,te)) for Xs,_ in r['shifts'])
    print(f"w={w} s={s} {kw if kw else 'default'}: moved-train/test shared={worst}; warnings={[str(a.message)[:90] for a in W if 'leak' in str(a.message)]}")
run(20,4); run(10,5); run(30,10); run(8,8); run(10,1); run(10,3)
run(20,4, training=nmi.Training(max_epochs=4, patience=1000, use_random_window_offset=False))
