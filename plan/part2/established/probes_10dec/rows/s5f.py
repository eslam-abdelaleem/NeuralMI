import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
import numpy as np
import neural_mi.analysis.permutation as P
for nb in (2,3,4,5):
    data=np.arange(nb*10,dtype=float)[:,None]
    ident=0; same_first=0; N=3000
    for k in range(N):
        np.random.seed(k)
        out=P._move_stream(data,{},'block',0.1,lambda:10)
        ident+=int(np.array_equal(out,data))
    print(f'{nb} blocks: identity order in {ident}/{N} = {ident/N:.3f} (1/{nb}! = {1/np.math.factorial(nb) if hasattr(np,"math") else 0})')
# circular: integer offsets never 0 or within min_shift
offs=[P._circular_offset(1000,True,0.1) for _ in range(2000)]
print('circular offset range',min(offs),max(offs))
