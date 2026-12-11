import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
from s1_split_shift import make, OFF
x,y,_,_=make('grid_start',n=1500)
res,recs=probe(x,y,window_size=0.1,step_size=0.1,epochs=1,permutation=nmi.Permutation(n_permutations=12,shuffle_method='circular'),
               training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False))
X0,Y0=recs[0]['initial']; base=X0[:,0,:].reshape(-1)   # samples 7..1496
bad=0; offs=[]
for r in recs[1:]:
    Xt,Yt=r['initial']; xt=Xt[:,0,:].reshape(-1)
    o=int(np.where(xt[0]==base)[0][0]); o=(-o)%len(base); offs.append(o)
    if not np.array_equal(xt,np.roll(base,o)): bad+=1
    if not np.array_equal(Yt,Y0): bad+=100
print('trials not a roll of the observed rows` samples:',bad,'offsets',sorted(offs),'n',len(base),'allowed',(0.1*len(base),0.9*len(base)))
