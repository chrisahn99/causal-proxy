from analyse import data,ref,cent,base,leaks,root
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
for n in (10,30):
 d=cent[cent.n==n]
 rr={}
 for tag,features in [('r2',base),('both',base+leaks),('leak',leaks)]:
  ms=[]
  for w in d.world.unique():
   tr=d[d.world!=w];te=d[d.world==w]
   fit=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(tr[features],tr.shd)
   pred=fit.predict(te[features]); ms.append(np.mean((pred-te.shd)**2))
  rr[tag]=np.mean(ms)
 print('SENSITIVITY within dimension',n,{k:round(v**.5,4) for k,v in rr.items()})
 ww=[]
 for w in d.world.unique():
  orc=ref[(ref.world==w)&ref.method.eq('noisy_oracle')];learn=data[data.world==w]
  v=learn[base].to_numpy();o=orc[base].to_numpy()
  dist=np.max(np.abs(v[:,None,:]-o[None,:,:]),axis=2); ix=dist.argmin(axis=1)
  mask=dist.min(axis=1)<=.05
  if mask.any():
   la=learn.loc[mask]; ob=orc.iloc[ix[mask]]
   ww.append((w,mask.sum(),(la.f1.to_numpy()-ob.f1.to_numpy()).mean(),(la.leak_edges.to_numpy()-ob.leak_edges.to_numpy()).mean()))
 print('oracle matching',n,ww)
