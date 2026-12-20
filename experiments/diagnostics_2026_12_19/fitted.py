"""Contrôle apprenable. ACP probabiliste sur un échantillon de formation indépendant.
Le masque porte sur les entrées au calcul du score, pas sur l'estimation des paramètres.
"""
from pathlib import Path
import numpy as np
from itertools import combinations
from graphs import graph,sample_world
from reflection import write_csv,f1
import time
def ppca(train,q):
    # Maximum de vraisemblance PPCA sur les variables brutes (moyenne libre).
    S=np.cov(train.T,ddof=0)
    val,U=np.linalg.eigh(S)
    var=val[:-q].mean()
    return U[:,-q:]*np.sqrt(val[-q:]-var),var
def predict(train,x,q=3):
    d=x.shape[1]; C=np.cov(x.T)
    A,s2=ppca(train,q)
    I=np.eye(q)
    def score(omit):
        mask=np.ones(d); mask[list(omit)]=0
        L=mask[:,None]*A
        V=np.linalg.inv(I+L.T@L/s2)
        return L@V/s2,V,(A-L)@V
    yield 'pc',0,C[None],0
    for name,lst in [('full',[()]),('masked',list(combinations(range(d),2)))]:
        W,V,E=map(np.stack,zip(*(score(item) for item in lst)))
        C0=C@W;G=W.transpose(0,2,1)@C0
        for tag,VV,delta in [('',0,0),('_v',V,0)]+([('_both',V,E)] if name=='masked' else []):
            T=C0+delta
            K=C-T@np.linalg.solve(G+VV,T.transpose(0,2,1))
            K=(K+K.transpose(0,2,1))*.5
            count=0
            if tag=='_both':
                bad=np.linalg.eigvalsh(K)[:,0]<=1e-8
                count=int(bad.sum())
                if count:
                    # Politique de repli explicite : seule la variance est alors ajoutée.
                    B=C0[bad]
                    K[bad]=C-B@np.linalg.solve((G+V)[bad],B.transpose(0,2,1))
            yield name+tag,3,K,count
def run(c,seed):
    X,H,x,h,true,conf=sample_world(c,seed,5000)
    gen=np.random.default_rng([8227,c,seed])
    train=gen.normal(size=(5000,X.shape[1]))@X.T
    for name,k,C,count in predict(train,x):
        e,nt,ns,ng=graph(C,len(x),k,len(X))
        yield dict(c=c,seed=seed,method=name,f1=f1(e,true),tp=len(e&true),fn=len(true-e),
                   fp=len(e-true),fp_conf=len(e&conf),fp_other=len((e-true)-conf),
                   ntrue=len(true),nconf=len(conf),batch_queries=nt,redundant_s=ns,degenerate=ng,
                   fallback=count)
def main():
    out=Path('fitted');out.mkdir(exist_ok=True)
    records=[];res=[];t=time.time()
    for c in (5,12,30):
        for seed in range(5200,5230):
            records.extend(run(c,seed))
            if seed%10==0:print(c,seed,round(time.time()-t,1),flush=True)
        write_csv(out/'scores.csv',records)
        def vec(tag,fld):
            return np.array([r[fld] for r in records if r['c']==c and r['method']==tag])
        draw=np.random.default_rng([89,c]).integers(30,size=(5000,30))
        for t1,t0 in [('masked_v','masked'),('masked_both','masked_v'),('masked_both','full_v'),
                      ('masked_both','pc'),('full_v','pc'),('full_v','full'),('masked','pc')]:
            for fld in ('f1','fn','fp_conf','fp_other'):
                u=vec(t1,fld);v=vec(t0,fld)
                lo,hi=np.quantile((u-v)[draw].mean(1),[.025,.975])
                res.append(dict(c=c,m1=t1,m0=t0,metric=fld,first=u.mean(),second=v.mean(),
                         mean=(u-v).mean(),lo=lo,hi=hi,n_greater=int(sum(u>v)),n_equal=int(sum(u==v))))
    write_csv(out/'contrasts.csv',res)
if __name__=='__main__':main()
