from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import wilcoxon
from collections import defaultdict
root=Path(__file__).parent.parent/'results'/'linear'
base=['r2_h1','r2_h2','r2_h3']
leaks=['leak_edges','leak_nonadj']
yvars=['shd','fn','fp','f1']
rows=[]
refs=[]
for p in sorted(root.glob('task_*/models.csv')):
 d=pd.read_csv(p); w=int(p.parent.name[-2:]); n=10 if w<10 else 30
 d['world']=w;d['n']=n;d['shd']=d.fn+d.fp
 rows.append(d[d.method.isin(['vae','ivae'])]);refs.append(d[d.method.isin(['noisy_oracle','pca','oracle'])])
data=pd.concat(rows,ignore_index=True); ref=pd.concat(refs,ignore_index=True)
assert len(data)==4000 and data[base+leaks+yvars].notna().all().all()
print('Leak level summaries');print(pd.concat([data,ref]).groupby('method')[['r2_mean']+leaks+yvars].mean().round(4))
g=['world','method']; use=base+leaks+yvars
cent=data.copy();cent[use]-=cent.groupby(g)[use].transform('mean')
kv={}
for y in yvars:
 for variant,features in [('r2',base),('edges',base+['leak_edges']),('nonadj',base+['leak_nonadj']),('full',base+leaks),('leaks',leaks)]:
  for w in cent.world.unique():
   tr=cent[cent.world!=w];te=cent[cent.world==w]
   model=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(tr[features],tr[y])
   pred=model.predict(te[features]); kv[y,variant,w]=np.mean((pred-te[y])**2)
 for variant in ('r2','edges','nonadj','full','leaks'):
  rm=np.sqrt(np.mean([kv[y,variant,w] for w in range(20)]))
  print('CV',y,variant,round(rm,5))
 for variant in ('edges','nonadj','full'):
  dif=np.array([kv[y,'r2',w]-kv[y,variant,w] for w in range(20)])
  r2err=np.mean([kv[y,'r2',w] for w in range(20)])
  print('gain',y,variant,round(100*np.mean(dif)/r2err,2),sum(dif>0), '10/30%',*[round(100*np.mean(dif[s])/np.mean([kv[y,'r2',int(w)] for w in wset]),2) for s,wset in [(slice(None,10),range(10)),(slice(10,None),range(10,20))]])
pair_rows=[]
for (w,method), d in data.groupby(g):
 i,j=np.triu_indices(len(d),1)
 x=d[base].to_numpy(); keep=np.max(np.abs(x[i]-x[j]),axis=1)<=.05; i,j=i[keep],j[keep]
 for lk in leaks:
  l=d[lk].to_numpy()
  ix=l[i]<l[j]; hi=np.where(ix,j,i);lo=np.where(ix,i,j)
  v=l[hi]-l[lo]
  strong=v>=np.quantile(v,.75)
  r={'world':w,'n':10 if w<10 else 30,'method':method,'leak':lk,'n_matched':len(i),'n_top':sum(strong),'delta_leak':np.mean(v[strong])}
  for y in yvars:
   yy=d[y].to_numpy(); delta=yy[hi]-yy[lo]
   r['delta_'+y]=np.mean(delta[strong])
  for b in base:
   yy=d[b].to_numpy();r['delta_'+b]=np.mean((yy[hi]-yy[lo])[strong])
  pair_rows.append(r)
p=pd.DataFrame(pair_rows)
print('MATCH strong leakage contrast high minus low:')
print(p.groupby(['n','leak']).mean(numeric_only=True).round(4).to_string())
print('MATCH positive world means:')
print(p.groupby(['n','leak','world'])[['delta_shd','delta_fn','delta_fp','delta_f1']].mean().gt(0).groupby(level=[0,1]).sum())
p.to_csv(Path(__file__).parent/'diagnostic_par_monde.csv',index=False)
pd.DataFrame([{'outcome':y,'model':v,'world':w,'mse':z} for (y,v,w),z in kv.items()]).to_csv(Path(__file__).parent/'validation_par_monde.csv',index=False)
