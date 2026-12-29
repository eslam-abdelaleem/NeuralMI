import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
lab=np.array([0,0,1, 2,2,2, 1,3,3, 3,1,1, 0,2,2, 1,1,0]*5)   # windows of 3 -> majority 0,2,3,1,2,1 ; cats 0..3
dummy=np.zeros((len(lab),1))
for enc in ['majority_vote','probability','full_trajectory']:
    for how in ['plain','clock']:
        c=nmi.Categorical(lab,encoding_method=enc) if how=='plain' else nmi.Categorical(lab,encoding_method=enc,sample_rate=100)
        d_=dummy if how=='plain' else nmi.Continuous(dummy,sample_rate=100)
        r=nmi.data.create_dataset(c,d_,window_size=3 if how=='plain' else 0.03,step_size=3 if how=='plain' else 0.03,device='cpu')
        d=np.asarray(r.signal('x').data)
        print(enc,how,d.shape,'first 6 rows:',d[:6].reshape(6,-1).round(2).tolist())
