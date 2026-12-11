import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
from s1_split_shift import make, OFF
def flat_x(X, w, s):
    """reconstruct the sample stream from non-overlapping rows (s==w): concat rows"""
    return X[:,0,:].reshape(-1)
def run(route,w,s,method,n_perm=12,n=1500, min_shift=None):
    x,y,_,_=make(route,n=n)
    U=1.0 if route=='unfold' else 0.01
    perm=nmi.Permutation(n_permutations=n_perm,shuffle_method=method) if min_shift is None else nmi.Permutation(n_permutations=n_perm,shuffle_method=method,min_shift_fraction=min_shift)
    res,recs=probe(x,y,window_size=w*U,step_size=s*U,epochs=1,permutation=perm,
                   training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False))
    obs=recs[0]; X0,Y0=obs['initial']
    print(f"{route} w={w} s={s} {method}: records={len(recs)} (1 observed + {n_perm} trials expected) rows={len(X0)}")
    ident=0; yb=0; sameset=0; offs=[]
    Xall0=X0[:,0,:].reshape(-1)   # w==s -> whole stream order (ms values)
    for r in recs[1:]:
        Xt,Yt=r['initial']
        if not np.array_equal(Yt,Y0): yb+=1
        xt=Xt[:,0,:].reshape(-1)
        if np.array_equal(Xt,X0): ident+=1
        if sorted(xt.tolist())==sorted(Xall0.tolist()): sameset+=1
        # circular: x_null[i]=x[(i-o) mod n]
        n_=len(Xall0)
        o=int(round(-xt[0]/10))%n_ if method=='circular' else None
        if method=='circular':
            offs.append(o)
            ok=np.array_equal(xt, np.roll(Xall0,o)); 
            if not ok: print('   not a circular roll',o)
    print(f"   trials with unchanged X (pairing of observed call): {ident}; trials whose Y differs: {yb}; trials with X = same sample set: {sameset}/{len(recs)-1}; circular offsets (samples, n={len(Xall0)})={sorted(offs)}")
for route in ['unfold','grid_start']:
    run(route,10,10,'circular')
    run(route,10,10,'block')
run('unfold',10,10,'block',n_perm=60,n=60)    # 6 blocks
run('unfold',10,10,'block',n_perm=60,n=30)    # 3 blocks
