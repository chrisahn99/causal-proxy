from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from cei_ivae.proxy import CITester, pc_always
from rq3_pilot import FixedProxy, fit_neural, r2_per_factor
torch.set_num_threads(1)
rng=np.random.default_rng(42)
u=np.repeat(np.eye(4),500,axis=0)
h=rng.normal(size=2000)*np.repeat([1.,2.,3.,4.],500)
ea,eb,ec=rng.normal(size=(3,2000))
a=h+.65*ea
b=h+.65*eb
c=.9*a+.85*ec
x=np.column_stack([a,b,c])
test=np.arange(300)
train=np.arange(300,2000)
sc=StandardScaler().fit(x[train])
xt=sc.transform(x[test])
z,epoch=fit_neural(sc.transform(x[train]),xt,u[train],u[test],1,42,60)
controls=[None,h[test,None],z]
graphs=[]
for ctrl in controls:
    t=CITester(xt,None if ctrl is None else FixedProxy(ctrl),method='fisherz')
    g=pc_always(t,alpha=.01,max_k=1,footprints=False,orient_edges=False)
    graphs.append(g.adj)
r2=float(r2_per_factor(h[test,None],z)[0])
print('R2',r2,'epoch',epoch)
print(*graphs,sep='\n')
np.savez(Path(__file__).with_name('resultats.npz'),graphs=graphs,r2=r2)
