import os,sys,json,argparse,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from cei_ivae.proxy import CITester,pc_always
from rq3_pilot import simulate,random_structure,topological_order,FixedProxy,fit_neural,r2_per_factor
torch.set_num_threads(1)
VARIANTS=('random_u','nonlinear_h')
def setup(w,variant):
 n=10 if w<10 else 30;seed=w%10
 x0,h0,u0,tr,te,links,b=simulate(seed,n,500,300)
 W,B,sig=random_structure(n,np.random.default_rng([seed,913]))
 assert np.array_equal(W,links) and np.array_equal(B,b)
 rng=np.random.default_rng(seed)
 eps=rng.normal(size=h0.shape); e=rng.normal(size=x0.shape)*sig
 def build(g):
  x=e+g@B
  for child in topological_order(W!=0):x[:,child]+=x@W[:,child]
  return x
 assert np.array_equal(build(h0),x0)
 if variant=='random_u':
  h=eps;g=h;u=u0.copy()
  ix=np.random.default_rng([seed,n,20261203]).permutation(tr)
  u[tr]=u0[ix]
  assert np.array_equal(u0[te],u[te]) and np.all(u[tr].sum(0)==u0[tr].sum(0))
 else:
  h=h0;u=u0
  z,ww=np.polynomial.hermite.hermgauss(64)
  unit=np.sqrt(np.dot(ww,np.tanh(np.sqrt(2)*z)**2)/np.sqrt(np.pi))
  g=np.tanh(h)/unit
 x=build(g)
 if variant=='random_u':assert np.array_equal(x[te],x0[te])
 sc=StandardScaler().fit(x[tr]); xtr,xt=sc.transform(x[tr]),sc.transform(x[te])
 return n,xtr,xt,h[te],g[te],u[tr],u[te],W
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('variant',choices=VARIANTS);ap.add_argument('world',type=int);ap.add_argument('out',type=Path)
 ap.add_argument('--models',type=int,default=100);ap.add_argument('--epochs',type=int,default=60)
 a=ap.parse_args()
 out=a.out/a.variant/f'world_{a.world:02d}';out.mkdir(parents=True,exist_ok=True)
 n,xtr,xt,h,g,utr,ute,b=setup(a.world,a.variant)
 ii,jj=np.triu_indices(n,1);truth=(b[ii,jj]!=0)|(b[jj,ii]!=0)
 def write(name,row):
  with tempfile.NamedTemporaryFile(mode='w',dir=out,delete=False) as t:
   json.dump(row,t,allow_nan=False); tmp=t.name
  os.replace(tmp,out/(name+'.json'))
 def evaluate(name,z,seed=None,epoch=None):
  provider=None if z is None else FixedProxy(z)
  if z is not None and (not np.isfinite(z).all() or np.linalg.matrix_rank(z-z.mean(0))<3): raise ValueError('invalid Z')
  tester=CITester(xt,provider,method='fisherz')
  adj=pc_always(tester,alpha=.01,max_k=3,footprints=False,orient_edges=False).adj[ii,jj].astype(bool)
  tp=int((adj&truth).sum());fp=int((adj&~truth).sum());fn=int((~adj&truth).sum())
  return dict(variant=a.variant,world=a.world,n=n,method=name,seed=seed,epoch=epoch,status='ok',
              f1=2*tp/(2*tp+fp+fn),tp=tp,fp=fp,fn=fn,shd=fp+fn,pred=''.join('1' if q else '0' for q in adj),
              r2_h=None if z is None else r2_per_factor(h,z).tolist(),
              r2_effect=None if z is None else r2_per_factor(g,z).tolist())
 # Resume at model granularity. A single worker owns a world while it runs.
 for name,z in [('x_only',None),('oracle_h',h),('oracle_effect',g)]:
  if a.variant=='random_u' and name=='oracle_effect':continue
  if not (out/(name+'.json')).exists():write(name,evaluate(name,z))
 for seed in range(a.models):
  for method,auxtr,auxte in [('vae',utr[:,:0],ute[:,:0]),('ivae',utr,ute)]:
   name=f'{method}_{seed:03d}'
   if (out/(name+'.json')).exists():continue
   try:
    z,ep=fit_neural(xtr,xt,auxtr,auxte,3,seed,a.epochs)
    row=evaluate(method,z,seed,ep)
   except (RuntimeError,ValueError,np.linalg.LinAlgError) as err:
    row=dict(variant=a.variant,world=a.world,n=n,method=method,seed=seed,status='failed',error=repr(err))
   write(name,row)
  if (seed+1)%10==0 or seed+1==a.models: print(a.variant,a.world,seed+1,'/',a.models,flush=True)
 if a.variant=='random_u':
  orig=Path(__file__).resolve().parents[1]/'results'/'linear'/f'task_{a.world:02d}'/'models.csv'
  ref=pd.read_csv(orig).set_index('model_id')
  for name,old in [('x_only','x_only'),('oracle_h','oracle')]:
   now=json.loads((out/(name+'.json')).read_text())
   for key in ('tp','fp','fn'):assert now[key]==ref.loc[old,key],(name,key,now[key],ref.loc[old,key])
 records=[json.loads(p.read_text()) for p in sorted(out.glob('*.json')) if p.name!='complete.json']
 expected=2*a.models+(2 if a.variant=='random_u' else 3)
 assert len(records)==expected
 write('complete',dict(world=a.world,variant=a.variant,n=n,models=a.models,epochs=a.epochs,total=expected,failed=sum(x['status']!='ok' for x in records)))
 print(a.variant,a.world,'complete',expected,flush=True)
if __name__=='__main__':main()
