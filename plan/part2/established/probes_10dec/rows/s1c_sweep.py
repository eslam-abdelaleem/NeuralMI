import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
import warnings, random
from harness import *
from s1_split_shift import make, union
rng=random.Random(1)
bad=[]; n_cases=0; leaks=0
for route in ['unfold','grid_start','grid_rate']:
    x,y,_,_=make(route, n=900)
    U=1.0 if route=='unfold' else 0.01
    for k in range(22):
        w=rng.choice([4,6,10,15,25]); s=rng.choice([1,2,3,4,6,10,w])
        s=min(s, 2*w)
        gap=rng.choice([0.0,0.25,0.5,1.0,1.5]); nb=rng.choice([1,2,5,8]); shift=rng.choice([True,False])
        try:
            with warnings.catch_warnings(record=True) as W:
                warnings.simplefilter('always')
                res,recs=probe(x,y,window_size=w*U,step_size=s*U,epochs=4,
                    training=nmi.Training(max_epochs=4,patience=1000,use_random_window_offset=shift),
                    split=nmi.Split(split_gap_fraction=gap,n_test_blocks=nb))
        except Exception as e:
            print(route,w,s,gap,nb,shift,'ERR',str(e)[:100]); continue
        r=recs[0]; tr,te=r['split']; X0,_=r['initial']
        sh=r['shifts'] or [r['initial']]
        shared=max(len(union(Xs,tr)&union(X0,te)) for Xs,_ in sh)
        warned=any('leak' in str(a.message) for a in W)
        n_cases+=1
        if shared>0: leaks+=1
        if shared>0 and not warned: bad.append((route,w,s,gap,nb,shift,shared))
        if shared==0 and warned: print('  (warned, no leak measured)',route,w,s,gap,nb,shift)
print('cases',n_cases,'with measured leak',leaks,'leak without warning',bad)
