"""Réplication interne du contraste PPCA-LPO. Voir plan_extension.md."""
import numpy as np
from pathlib import Path
from graphs import graph
from strict import fit_masks
from reflection import f1,write_csv
import time, json
def design(fam,c,seed,d=30,q=3):
    rng=np.random.default_rng([221,gcodes[fam],c,seed])
    i,j=np.triu_indices(d,1)
    if fam=='hub':
        hubs=rng.choice(d,2,replace=False)
        weight=np.where(np.isin(i,hubs)|np.isin(j,hubs),12,1)
    else:
        l=np.arange(d)*4//d
        weight=np.choose(np.minimum(l[j]-l[i],2),[0,4,1])
    ids=rng.choice(len(i),size=d,replace=False,p=weight/weight.sum())
    W=np.zeros((d,d));W[j[ids],i[ids]]=rng.choice([-1,1],d)*rng.uniform(.3,.8,d)
    L=np.zeros((d,q))
    for k in range(q):L[rng.choice(d,c,replace=False),k]=rng.choice([-1,1],c)*rng.uniform(.5,1.2,c)
    X=np.linalg.solve(np.eye(d)-W,np.c_[L,np.eye(d)])
    tr,x=np.split(rng.normal(size=(10000,d+q))@X.T,2)
    truth=set(zip(*np.nonzero(W.T)))
    conf=set(zip(*np.nonzero(np.triu((L!=0).astype(int)@(L!=0).astype(int).T,1))))-truth
    return tr,x,truth,conf
def new(fam,c,seed,d=30,q=3):
    tr,x,truth,conf=design(fam,c,seed,d,q)
    C=np.cov(x.T)
    A,V=fit_masks(tr,q)
    B=C@A;G=A.transpose(0,2,1)@B
    row=dict(family=fam,c=c,seed=seed,n_true=len(truth),n_conf=len(conf))
    for tag,T in [('pc',None),('lpo',G),('plus',G+V)]:
        K=C[None] if T is None else C-B@np.linalg.solve(T,B.transpose(0,2,1))
        e,nt,ns,ng=graph((K+K.transpose(0,2,1))*.5,5000,0 if T is None else q,d)
        for k,v in dict(f1=f1(e,truth),fp_conf=len(e&conf),fp_other=len((e-truth)-conf),
                         fn=len(truth-e),redundant_s=ns,degenerate=ng).items():row[tag+'_'+k]=v
    for fld in ('f1','fn','fp_conf','fp_other'):
        row['diff_'+fld]=row['plus_'+fld]-row['lpo_'+fld]
    row['gain_pc']=row['plus_f1']-row['pc_f1']
    return row
gcodes={'hub':3,'layered':2}
def main():
    out=Path('extension');out.mkdir(exist_ok=True)
    data=[];res=[];t=time.time()
    rng=np.random.default_rng(99812)
    fields=['pc_f1','lpo_f1','plus_f1','diff_f1','diff_fp_conf','diff_fp_other','diff_fn','gain_pc']
    def summarise(k,c,z,b):
        for f,mu,(lo,hi) in zip(fields,z,np.quantile(b,[.025,.975],axis=0).T):
            res.append(dict(family=k,c=c,field=f,mean=mu,lo=lo,hi=hi))
    stats={}
    for c in (5,12):
        part=[];draws=[]
        for fam in gcodes:
            a=[]
            for seed in range(8200,8230):
                r=new(fam,c,seed);data.append(r)
                a.append([r[f] for f in fields])
            a=np.array(a); bs=a[rng.integers(len(a),size=(5000,len(a)))].mean(1)
            part.append(a.mean(0));draws.append(bs)
            summarise(fam,c,a.mean(0),bs)
            print(c,fam,round(time.time()-t,1),flush=True)
        stats[c]=np.mean(part,0),np.mean(draws,0)
        summarise('all',c,*stats[c])
    summarise('all','5-12',stats[5][0]-stats[12][0],stats[5][1]-stats[12][1])
    write_csv(out/'scores.csv',data);write_csv(out/'results.csv',res)
if __name__=='__main__':main()
