import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
from s1_split_shift import make, OFF
import neural_mi.analysis.permutation as P
# grid_start circular, properly
x,y,_,_=make('grid_start',n=1500)
res,recs=probe(x,y,window_size=0.1,step_size=0.1,epochs=1,permutation=nmi.Permutation(n_permutations=10,shuffle_method='circular'),
               training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False))
X0,Y0=recs[0]['initial']; full=np.arange(1500)*10.0
bad=0
for r in recs[1:]:
    Xt,Yt=r['initial']
    o=int(round(-Xt[0,0,0]/10 + 7))%1500  # first row starts at sample 7 -> value x_null[7]=x[(7-o)%1500]
    # solve: Xt[0,0,0]=10*((7-o)%1500)
    o=(7-int(round(Xt[0,0,0]/10)))%1500
    ex=np.roll(full,o)[7:7+len(Xt)*10].reshape(-1,10)
    if not np.array_equal(Xt[:,0,:],ex): bad+=1
    if not np.array_equal(Yt,Y0): bad+=100
print('grid_start circular: trials not matching a roll of the x samples (or Y changed):',bad,'of',len(recs)-1)
# block with realistic small counts: 5 blocks and 4 blocks
for nblocks in (5,4,3):
    n=nblocks*10
    x=(np.arange(n)*10.0)[:,None]; y=x+OFF
    res,recs=probe(x,y,window_size=10,step_size=10,epochs=1,permutation=nmi.Permutation(n_permutations=100,shuffle_method='block'),
        training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False), estimator=nmi.Estimator('ksg')) if False else (None,[])
# spikes direct
rng=np.random.default_rng(0)
sp=[np.sort(rng.uniform(0,100,300)) for _ in range(3)]
for k in range(5):
    np.random.seed(k)
    c=P._circular_shift_spike_population(sp,0.0,100.0,0.1)
    ok_cnt=all(len(a)==len(b) for a,b in zip(sp,c))
    # shared offset: (c - s) mod 100 same for each neuron?
    d=[np.sort(np.mod(b-0,100)) for b in c]
    # recover delta from first neuron: try each spike pair
    delta=(c[0][0]-sp[0]) % 100
    offs=set(np.round(np.mod(np.subtract.outer(c[0],sp[0]),100)[np.abs(np.subtract.outer(c[0],sp[0]))>=0].ravel(),9)) 
    # check circular ISI sets
    def isis(a): return np.sort(np.round(np.diff(np.concatenate([a,[a[0]+100]])),9))
    iso=all(np.allclose(isis(a),isis(b)) for a,b in zip(sp,c))
    # offset consistent across neurons: find delta from neuron0 via ISI alignment
    d0=None
    for j in range(len(c[0])):
        dd=(c[0][j]-sp[0][0])%100
        if np.allclose(np.sort((sp[0]+dd)%100),c[0]): d0=dd; break
    same=all(np.allclose(np.sort((s+d0)%100),b) for s,b in zip(sp,c))
    print('circular spikes: count ok',ok_cnt,'circular ISIs equal',iso,'shared offset',same,'delta',None if d0 is None else round(d0,2))
for k in range(3):
    np.random.seed(k)
    b=P._block_shuffle_spike_population(sp,0.0,100.0,10.0)
    print('block spikes: counts preserved',[ (len(a),len(c)) for a,c in zip(sp,b)][:3],'within [0,100]',all(((c>=0)&(c<=100)).all() for c in b))
