import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
import warnings, logging
from harness import *
x=(np.arange(1500)*10.0)[:,None]; y=x+1e5
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter('always')
    res,recs=probe(x,y,window_size=10,step_size=3,epochs=2,rigorous=nmi.Rigorous(n_chunks=[1,2,3]))
for a in W: print(str(a.message)[:160])
