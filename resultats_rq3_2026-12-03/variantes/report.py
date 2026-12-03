from pathlib import Path
import pandas as pd,numpy as np,json,argparse
from zipfile import ZipFile,ZIP_DEFLATED
p=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['pilot','full']); ap.add_argument('--pack',action='store_true'); a=ap.parse_args()
out=p/a.stage
raw=[]
for m in sorted(out.glob('*/*/complete.json')):
 cfg=json.loads(m.read_text())
 for f in sorted(m.parent.glob('*.json')):
  if f.name=='complete.json':continue
  r=json.loads(f.read_text()); raw.append(r)
d=pd.DataFrame(raw)
if not len(d):raise SystemExit('Aucun monde terminé')
print('mondes terminés',d.groupby('variant').world.nunique().to_dict(),'modèles en échec',int((d.status!='ok').sum()))
d.to_csv(out/'modeles_et_graphes.csv',index=False)
d=d[d.status=='ok'].copy()
d['r2']=d.r2_h.apply(lambda z:float(np.mean(z)) if z is not None else np.nan)
d['r2_effet']=d.r2_effect.apply(lambda z:float(np.mean(z)) if z is not None else np.nan)
res=[]
for (var,w,method),z in d.groupby(['variant','world','method']):
 if method in ('ivae','vae'):
  prev=pd.read_csv(p.parent/'results'/'linear'/f'task_{w:02d}'/'models.csv')
  prev=prev[prev.method.eq(method)&prev.model_seed.isin(z.seed)]
  assert len(z)==len(prev), (w,method)
  old_f1=prev.f1.mean();old_r2=prev.r2_mean.mean()
 else:
  prev=pd.read_csv(p.parent/'results'/'linear'/f'task_{w:02d}'/'models.csv')
  prev=prev[prev.model_id.eq('x_only' if method=='x_only' else 'oracle')]
  old_f1=prev.f1.mean();old_r2=prev.r2_mean.mean()
 res.append(dict(variant=var,world=w,n=z.n.iloc[0],method=method,models=len(z),
     f1_ref=old_f1,f1=z.f1.mean(),delta_f1=z.f1.mean()-old_f1,
     r2_ref=old_r2,r2=z.r2.mean(),delta_r2=z.r2.mean()-old_r2,r2_effet=z.r2_effet.mean(),
     fp=z.fp.mean(),fn=z.fn.mean()))
s=pd.DataFrame(res);s.to_csv(out/'resume_apparie_par_monde.csv',index=False)
print(s.groupby(['variant','n','method'])[['f1_ref','f1','delta_f1','r2_ref','r2','delta_r2','r2_effet']].mean().round(4).to_string())
for (var,n), k in s[s.method.eq('ivae')].groupby(['variant','n']):
 if len(k)<4:continue
 rng=np.random.default_rng(20261203)
 for metric in ('delta_f1','delta_r2'):
  vals=k[metric].to_numpy()
  mm=rng.choice(vals,size=(10000,len(vals)),replace=True).mean(axis=1)
  print('bootstrap mondes, descriptif',var,n,metric,round(vals.mean(),4),np.quantile(mm,[.025,.975]).round(4), 'positifs',int(sum(vals>0)),'/',len(vals))
if a.pack:
 name=p/f'RQ3_variantes_{a.stage}.zip'
 assert a.stage!='full' or d.groupby('variant').world.nunique().to_dict()=={'nonlinear_h':20,'random_u':20}
 with ZipFile(name,'w',ZIP_DEFLATED) as z:
  for f in [p/'run.py',p/'drive.sh',p/'report.py',p/'PROTOCOLE.md',out/'modeles_et_graphes.csv',out/'resume_apparie_par_monde.csv']:
   z.write(f,f.name)
 with ZipFile(name) as z:assert z.testzip() is None
 print(name)
