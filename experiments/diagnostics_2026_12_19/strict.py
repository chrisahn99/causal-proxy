"""PPCA réajustée après exclusion des deux colonnes, sur 5 000 lignes indépendantes.
Les deux n de test sont emboîtés. Aucun accès à H ou aux coefficients pour estimer les scores.
"""
from pathlib import Path
from itertools import combinations
import time, numpy as np
from reflection import write_csv,f1
from graphs import sample_world,graph
def fit_masks(train,q=3):
    d=train.shape[1]
    T=np.cov(train.T,ddof=0)
    ids=np.array([[j for j in range(d) if j not in s] for s in combinations(range(d),2)])
    vals,U=np.linalg.eigh(T[ids[:,:,None],ids[:,None,:]])
    sig=vals[:,:-q].mean(1)
    lam=vals[:,-q:]
    sub=U[:,:,-q:]*(np.sqrt(lam-sig[:,None])/lam)[:,None,:]
    W=np.zeros((len(ids),d,q));W[np.arange(len(ids))[:,None],ids]=sub
    V=np.eye(q)[None,:,:]*(sig[:,None]/lam)[:,None,:]
    return W,V
def run(c,seed):
    X,H,x,h,true,conf=sample_world(c,seed,5000)
    train=np.random.default_rng([8227,c,seed]).normal(size=(5000,X.shape[1]))@X.T
    W,V=fit_masks(train)
    for n in (1000,5000):
        C=np.cov(x[:n].T)
        B=C@W;G=W.transpose(0,2,1)@B
        for tag,M in [('lpo',G),('lpo_v',G+V)]:
            K=C-B@np.linalg.solve(M,B.transpose(0,2,1))
            pred,nt,ns,ng=graph((K+K.transpose(0,2,1))*.5,n,3,len(X))
            yield dict(c=c,seed=seed,n=n,method=tag,f1=f1(pred,true),tp=len(pred&true),
                       fn=len(true-pred),fp=len(pred-true),fp_conf=len(pred&conf),
                       fp_other=len((pred-true)-conf),ntrue=len(true),nconf=len(conf),
                       batch_queries=nt,redundant_s=ns,degenerate=ng)
def main():
    out=Path('strict');out.mkdir(exist_ok=True)
    records=[];res=[];t=time.time()
    for c in (5,12,30):
        for seed in range(5200,5230):
            records.extend(run(c,seed))
            if seed%10==0:print(c,seed,round(time.time()-t,1),flush=True)
        write_csv(out/'scores.csv',records)
        draw=np.random.default_rng([89,c]).integers(30,size=(5000,30))
        for n in (1000,5000):
            def vec(tag,fld):
                return np.array([r[fld] for r in records if r['c']==c and r['method']==tag and r['n']==n])
            for fld in ('f1','fn','fp_conf','fp_other'):
                u=vec('lpo_v',fld);v=vec('lpo',fld)
                lo,hi=np.quantile((u-v)[draw].mean(1),[.025,.975])
                res.append(dict(c=c,n=n,metric=fld,first=u.mean(),second=v.mean(),
                            mean=(u-v).mean(),lo=lo,hi=hi,n_greater=int(sum(u>v)),n_equal=int(sum(u==v))))
    write_csv(out/'contrasts.csv',res)
if __name__=='__main__':main()
