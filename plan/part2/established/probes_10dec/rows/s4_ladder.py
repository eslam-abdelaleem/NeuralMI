import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
from s1_split_shift import make, union, OFF
def rowset(X): return [tuple(np.round(r[0]).astype(int).tolist()) for r in X]
def run(route, w, s, n=1500, shift=True, chunk_method=None):
    x,y,_,_=make(route,n=n)
    U=1.0 if route=='unfold' else 0.01
    rg=nmi.Rigorous(n_chunks=[1,2,3]) if chunk_method is None else nmi.Rigorous(n_chunks=[1,2,3],chunk_method=chunk_method)
    res,recs=probe(x,y,window_size=w*U,step_size=s*U,epochs=2,rigorous=rg,
                   training=nmi.Training(max_epochs=2,patience=1000,use_random_window_offset=shift))
    # tasks in order: gamma1c0, gamma2c0, gamma2c1, gamma3c0..c2
    order=[(1,0),(2,0),(2,1),(3,0),(3,1),(3,2)]
    assert len(recs)==6,len(recs)
    full=rowset(recs[0]['initial'][0]); fullY=recs[0]['initial'][1]
    pos={r:i for i,r in enumerate(full)}
    problems=[]
    out=[]
    for (g,c),r in zip(order,recs):
        X,Y=r['initial']; rs=rowset(X)
        idx=[pos.get(t,-1) for t in rs]
        contiguous = all(b-a==1 for a,b in zip(idx,idx[1:])) and -1 not in idx
        # Y: same rows as X (time) and equal to parent's y rows
        same_y=np.array_equal(Y, fullY[idx]) if -1 not in idx else False
        # x - y consistent
        aligned=np.max(np.abs(X[:,0,0]-(Y[:,0,0]-OFF)))
        out.append((g,c,len(rs),idx[0],idx[-1],contiguous,same_y,aligned))
        if not contiguous or not same_y: problems.append((g,c))
    # chunks of one rung disjoint rows, union = all rows
    for g in (2,3):
        sets=[set(o[3:5]) for o in out if o[0]==g]
        ranges=[(o[3],o[4]) for o in out if o[0]==g]
        cover=sum(b-a+1 for a,b in ranges)
        ov=any(ranges[i][1]>=ranges[i+1][0] for i in range(len(ranges)-1))
        # sample overlap between adjacent chunks
        sc=[union(r['initial'][0],range(r['n'])) for (gg,cc),r in zip(order,recs) if gg==g]
        sov=[len(sc[i]&sc[i+1]) for i in range(len(sc)-1)]
        print(f"   gamma={g}: ranges={ranges} total rows covered={cover} of {len(full)}  row-overlap={ov} adjacent-chunk shared samples={sov}")
    print(route,'w',w,'s',s,'shift',shift,'chunk_method',chunk_method,'problems',problems, 'rows n_per_chunk',[o[2] for o in out], 'aligned',max(o[7] for o in out))
for route in ['unfold','grid_start','grid_rate']:
    for (w,s) in [(10,10),(10,3),(10,25)]:
        run(route,w,s)
run('unfold',10,10,shift=False)
