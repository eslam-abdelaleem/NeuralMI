import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
from s1_split_shift import make, OFF
x,y,_,_=make('grid_start',n=1500)
res,recs=probe(x,y,window_size=0.1,step_size=0.1,epochs=1,permutation=nmi.Permutation(n_permutations=3,shuffle_method='circular'),
               training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False))
for r in recs:
    X,Y=r['initial']; print(X.shape, X[:3,0,:4], X[-1,0,-3:], Y[:2,0,:3]-OFF)
