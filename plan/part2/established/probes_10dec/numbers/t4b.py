import sys,os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t4
from t4 import *
# processes: 0 = x, 1 = y, 2 = w ; w drives y with delay 2 through hidden? Use: x->(hidden h)->y. Use index mapping:
# z = [x, y, w, h]; h_t = 0.9 x_{t-1}+n ; y_t = 0.5 y_{t-1} + 0.9 h_{t-1} + n ; w_t = 0.6 w_{t-1}+0.5*y_{t-1}+n
A=[[0.6,0,0,0],[0,0.5,0,0.9],[0,0.5,0.6,0],[0.9,0,0,0]]
Sig=np.diag([1,0.5,1,0.3]); Sig[0,1]=Sig[1,0]=0.4
Vv=VAR1(A,Sig)
t4.V=Vv
zs=[Vv.simulate(8000,s)[:,:3] for s in (1,2,3)]   # x,y,w
bad=0
def run(fn,k,f=None,L=None,stride=1):
    global bad
    ex=exact(fn,k,f=f,L=L)
    es=[est(lib(fn,z,k,f=f,L=L,stride=stride)) for z in zs]
    m=np.mean(es); flag='' if abs(m-ex)<0.04 else '  <<<<'
    if flag: bad+=1
    print('%-7s k=%d f=%s L=%s stride=%d exact %.4f est mean %.4f (%s)%s'%(fn,k,f,L,stride,ex,m,' '.join('%.3f'%e for e in es),flag))
for fn in ('ais','pi','cpi','te_xy','te_yx','cte','ie','dir'):
    for k in (1,2,3):
        run(fn,k)
for fn in ('ais','pi','cpi','te_xy','te_yx','cte'):
    for k in (1,2):
        for f in (2,3):
            run(fn,k,f=f)
for L in (1,3):
    for k in (1,3): run('mirate',k,L=L)
print('flagged',bad)
