import numpy as np, pandas as pd, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
rng=np.random.default_rng(2)
N=1500
x=rng.normal(size=(N,1)); w=rng.normal(size=(N,1)); y=0.8*x+0.6*rng.normal(size=(N,1))+0.3*w   # known
def run(fn,u,**kw):
    return fn(*kw.pop('args'),units=None,**kw) if False else None
def call(name,u):
    common=dict(estimator=nmi.Estimator('ksg'),seed=0,show_progress=False,device='cpu',output=nmi.Output(units=u))
    if name=='mi': return nmi.mi(x,y,**common)
    if name=='mi_rig': return nmi.mi(x,y,rigorous=nmi.Rigorous(n_chunks=[1,2,3]),**common)
    if name=='cmi': return nmi.conditional_mi(x,y,given=w,**common)
    if name=='cmi_rig': return nmi.conditional_mi(x,y,given=w,rigorous=nmi.Rigorous(n_chunks=[1,2,3]),**common)
    if name=='mi_perm': return nmi.mi(x,y,permutation=nmi.Permutation(n_permutations=10),**common)
    if name=='mi_rep': return nmi.mi(x,y,n_repeats=3,window_size=5,**common)
    if name=='mi_sweep': return nmi.mi(x,y,sweep_grid={'n_neighbors':[3,5]},**common)
    if name=='int': return nmi.interaction_information(x,y,w,**common)
    if name=='te': return nmi.transfer_entropy(source=x,target=y,history_window=1,both_directions=True,**common)
    if name=='te_rig': return nmi.transfer_entropy(source=x,target=y,history_window=1,rigorous=nmi.Rigorous(n_chunks=[1,2,3]),**common)
def flat(obj,prefix=''):
    out={}
    if isinstance(obj,dict):
        for k,v in obj.items(): out.update(flat(v,prefix+str(k)+'.'))
    elif isinstance(obj,(list,tuple)):
        for i,v in enumerate(obj): out.update(flat(v,prefix+str(i)+'.'))
    elif isinstance(obj,(int,float,np.floating,np.integer)) and not isinstance(obj,bool): out[prefix]=float(obj)
    elif isinstance(obj,np.ndarray) and obj.dtype.kind=='f' and obj.size<50:
        for i,v in enumerate(obj.ravel()): out[prefix+str(i)]=float(v)
    return out
K=1/np.log(2)
for name in ['mi','mi_rig','cmi','cmi_rig','mi_perm','mi_rep','mi_sweep','int','te','te_rig']:
    try:
        rb=call(name,'bits'); rn=call(name,'nats')
    except Exception as e:
        print(name,'ERR',type(e).__name__,str(e)[:100]); continue
    res=[]
    for part in ['dataframe','repeats']:
        a=getattr(rb,part); b=getattr(rn,part)
        for c in a.columns:
            if a[c].dtype.kind=='f':
                av=a[c].values; bv=b[c].values
                m=np.isfinite(av)&np.isfinite(bv)&(np.abs(bv)>1e-9)
                if m.any():
                    ratio=np.median(av[m]/bv[m]); res.append((part+'.'+c,round(float(ratio),4)))
    fb=flat(rb.details); fn=flat(rn.details)
    for k in fb:
        if k in fn and abs(fn[k])>1e-9 and 'per_gamma' in k or ('ceiling' in k and k in fn and abs(fn[k])>1e-9):
            res.append(('details.'+k,round(fb[k]/fn[k],4)))
    odd=[(c,r) for c,r in res if not (abs(r-1)<2e-3 or abs(r-K)<2e-3 or abs(r)<1e-9)]
    print(name,'cols',len(res),'ratios != 1 and != 1.4427:',odd)
    print('   with ratio 1:',[c for c,r in res if abs(r-1)<2e-3][:25])
