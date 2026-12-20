"""Expérience de graphe avec paramètres de population connus et échantillons finis.
Résultats mécanistes, pas de prétention à un algorithme applicable sans paramètres.
"""
from pathlib import Path
import math, itertools, argparse, time
import numpy as np
from moments import sem,crit
from reflection import write_csv, f1
from functools import lru_cache
def tables(X,H,sample,obs):
    d=len(X);cov=X@X.T; C=sample.T@sample/(len(sample)-1)
    pairs=np.array(list(itertools.combinations(range(d),2)))
    def weights(drop):
        keep=np.setdiff1d(np.arange(d),drop)
        W=np.zeros((d,len(H)))
        W[keep]=np.linalg.solve(cov[np.ix_(keep,keep)], X[keep]@H.T)
        E=H-W.T@X
        return W,E@E.T
    fy=np.cov(np.c_[sample,obs].T)
    Cx=fy[:d,d:]
    yield 'pc',0,C[None]
    yield 'h',3,(C-Cx@np.linalg.solve(fy[d:,d:],Cx.T))[None]
    for name,lst in [('full',[[]]),('lpo',pairs)]:
        W,V=map(np.stack,zip(*(weights(row) for row in lst)))
        C0=C@W
        G=W.transpose(0,2,1)@C0
        for tag,VV in [('',0),('_v',V)]:
            K=C-C0@np.linalg.solve(G+VV,C0.transpose(0,2,1))
            yield name+tag,3,(K+K.transpose(0,2,1))*.5
def graph(K,n,k,d,depth=3):
    """Tests vectorisés à un niveau PC fixé. Les paires ont des blocs imposés distincts.
    Pseudo-inverse pour les S redondants. Une cible déterministe ne fournit aucun séparateur.
    """
    ij=np.array(list(itertools.combinations(range(d),2)))
    idx=np.arange(len(ij)); nd=0; ns=0; ng=0
    if k:
        rk=np.linalg.matrix_rank(K,hermitian=True,tol=1e-9)
        if np.any(rk<d-k): raise ValueError('mauvaise matrice')
    def decide(t,s,lev):
        nonlocal nd,ns,ng
        i,j=ij[t].T
        l=t if len(K)>1 else np.zeros(len(t),dtype=int)
        a,b,c=K[l,i,i],K[l,j,j],K[l,i,j]
        dep=np.zeros(len(t),int)
        if lev:
            s=np.asarray(s)
            D=K[l[:,None,None],s[:,:,None],s[:,None,:]]
            M=K[l[:,None,None],s[:,:,None],ij[t,None,:]]
            bad=np.linalg.det(D)<1e-8
            z=np.empty_like(M)
            z[~bad]=np.linalg.solve(D[~bad],M[~bad])
            if np.any(bad):
                dep[bad]=lev-np.linalg.matrix_rank(D[bad],tol=1e-10,hermitian=True)
                z[bad]=np.linalg.pinv(D[bad],hermitian=True,rcond=1e-10)@M[bad]
                ns+=int((dep>0).sum())
            u=M.transpose(0,2,1)@z
            a=a-u[:,0,0]; b=b-u[:,1,1]; c=c-u[:,0,1]
        good=(a>1e-9)&(b>1e-9)
        ng+=int((~good).sum())
        if min(np.min(a),np.min(b)) < -1e-6: raise ValueError('negative variance')
        nd+=len(t)
        return good & (abs(c)<=np.tanh(crit/np.sqrt(n-k-lev+dep-3))*np.sqrt(np.maximum(0,a*b)))
    idx=idx[~decide(idx,None,0)]
    for lev in range(1,depth+1):
        nb=[set() for _ in range(d)]
        for i,j in ij[idx]: nb[i].add(j);nb[j].add(i)
        pending={}
        for t in idx:
            i,j=ij[t]
            ss=set(itertools.combinations(sorted(nb[i]-{j}),lev))
            ss.update(itertools.combinations(sorted(nb[j]-{i}),lev))
            if ss: pending[t]=sorted(ss)
        if not pending: break
        remove=set();p=0; chunk=16
        while pending:
            tt=[];ss=[]
            for e,sets in pending.items():
                block=sets[p:p+chunk]
                tt.extend([e]*len(block));ss.extend(block)
            tt=np.array(tt);removed=decide(tt,ss,lev)
            remove.update(tt[removed]);p+=chunk
            pending={e:b for e,b in pending.items() if e not in remove and len(b)>p}
            chunk=min(256,2*chunk)
        idx=np.array([v for v in idx if v not in remove],dtype=int)
        if not len(idx): break
    return set(map(tuple,ij[idx])),nd,ns,ng
def sample_world(c,seed,n,d=30):
    X,H,W,L=sem(d,3,c,seed)
    data=np.random.default_rng([3157,c,seed]).normal(size=(n,len(X)+len(H)))
    data-=data.mean(0)
    true=set(zip(*np.nonzero(W.T)))
    conf=set(zip(*np.nonzero(np.triu((L!=0).astype(int)@(L!=0).astype(int).T,1))))-true
    return X,H,data@X.T,data@H.T,true,conf
def run(c,seed,n):
    X,H,x,h,true,conf=sample_world(c,seed,n)
    for name,k,C in tables(X,H,x,h):
        e,nt,ns,ng=graph(C,n,k,len(X))
        yield dict(c=c,seed=seed,n=n,method=name,f1=f1(e,true),tp=len(e&true),fn=len(true-e),
                   fp=len(e-true),fp_conf=len(e&conf),fp_other=len((e-true)-conf),
                   ntrue=len(true),nconf=len(conf),batch_queries=nt,redundant_s=ns,degenerate=ng)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('graphs'))
    parser.add_argument('--start',type=int,default=5200);parser.add_argument('--count',type=int,default=30)
    parser.add_argument('--n',type=int,default=5000)
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    records=[];t=time.time()
    for c in (5,12,30):
        for seed in range(a.start,a.start+a.count):
            records.extend(run(c,seed,a.n))
            if (seed-a.start)%5==0: print('c',c,'seed',seed,'s',round(time.time()-t,2),flush=True)
        write_csv(a.out/'scores.csv',records)
    summary=[]
    for c in (5,12,30):
        def vec(tag,fld):
            return np.array([r[fld] for r in records if r['c']==c and r['method']==tag])
        rng=np.random.default_rng([32,c])
        draw=rng.integers(a.count,size=(5000,a.count))
        for t1,t0 in [('lpo_v','lpo'),('full_v','full'),('full_v','pc'),('lpo','pc'),('lpo_v','pc'),('h','pc')]:
            for fld in ['f1','tp','fp','fp_conf','fp_other','fn']:
                u=vec(t1,fld);v=vec(t0,fld)
                lo,hi=np.quantile((u-v)[draw].mean(1),[.025,.975])
                summary.append(dict(c=c,n=a.n,m1=t1,m0=t0,metric=fld,first=u.mean(),second=v.mean(),
                         mean=(u-v).mean(),lo=lo,hi=hi,n_greater=int(sum(u>v)),n_equal=int(sum(u==v))))
    write_csv(a.out/'contrasts.csv',summary)
if __name__=='__main__': main()
