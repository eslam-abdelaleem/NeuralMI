import sys; sys.path.insert(0,__import__('os').path.dirname(__file__))
from harness import *
from s1_split_shift import make, OFF
from s6_equalize import report
for route in ['grid_start','grid_rate']:
    x,y,_,_=make(route,n=1500)
    for eq in (False,True):
        res,recs=probe(x,y,window_size=0.1,lag=[0,5,40],epochs=1,equalize_rows=eq,
                       training=nmi.Training(max_epochs=1,patience=1000,use_random_window_offset=False))
        report(f'{route} lags [0,5,40] (samples) equalize_rows={eq}',recs)
