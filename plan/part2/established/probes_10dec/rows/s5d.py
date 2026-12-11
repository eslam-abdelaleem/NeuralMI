import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
from s1_split_shift import make, OFF
x,y,_,_=make('grid_start',n=1500)
res,recs=probe(x,y,window_size=0.1,step_size=0.1,epochs=1,permutation=nmi.Permutation(n_permutations=2,shuffle_method='circular'),
               training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False))
X,Y=recs[1]['initial']
f=X[:,0,0]; d=np.diff(f)
print('row starts (samples):',(f[:3]/10).tolist(),'...')
print('diffs != 100:',[(i,float(v)) for i,v in enumerate(d) if v!=100])
print('rows 90-96 first/last in samples:',[(int(X[i,0,0]/10),int(X[i,0,-1]/10)) for i in range(90,96)])
