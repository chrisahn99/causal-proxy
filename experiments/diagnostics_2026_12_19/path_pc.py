"""Sensibilité de PC-stable au coefficient de variance t. Petit prototype numérique.
Toutes les requêtes admissibles sont énumérées. Pas de certification en virgule flottante.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
from graphs import graph,sample_world,crit
from fitted import ppca
from reflection import write_csv
import json
def polys(A,B,G,V,n,depth):
    d=len(A);q=len(G)
    L=np.linalg.inv(np.linalg.cholesky(V))
    out={}
    for lev in range(depth+1):
        cut=np.tanh(crit/np.sqrt(n-q-lev-3))
        for s in combinations(range(d),lev):
            if s:
                F=np.linalg.inv(A[np.ix_(s,s)])
                a=A-A[:,s]@F@A[list(s)]
                b=B-A[:,s]@F@B[list(s)]
                g=G-B[list(s)].T@F@B[list(s)]
            else: a,b,g=A,B,G
            lamb,U=np.linalg.eigh(L@g@L.T)
            J=b@L.T@U
            r=np.poly(-lamb)[:,None,None]*a
            for k in range(q):
                r[1:]-=np.atleast_1d(np.poly(-np.delete(lamb,k)))[:,None,None]*np.outer(J[:,k],J[:,k])
            for i,j in combinations([u for u in range(d) if u not in s],2):
                out[i,j,s]=np.convolve(r[:,i,j],r[:,i,j])-cut**2*np.convolve(r[:,i,i],r[:,j,j])
    return out
def one(seed,d=8,n=1000,depth=2):
    X,H,x,h,truth,conf=sample_world(4,seed,n,d)
    train=np.random.default_rng([782,seed]).normal(size=(n,X.shape[1]))@X.T
    U,s2=ppca(train,3)
    V=np.linalg.inv(np.eye(3)+U.T@U/s2)
    A=np.cov(x.T); W=U@V/s2; B=A@W;G=W.T@B
    coeff=polys(A,B,G,V,n,depth)
    start=.5;end=1.5
    cuts=[start,end]
    for poly in coeff.values():
        for z in np.roots(poly):
            if abs(z.imag)<1e-8 and start<z.real<end: cuts.append(float(z.real))
    cuts=sorted(set(cuts))
    mid=[(a+b)/2 for a,b in zip(cuts,cuts[1:])]
    grid3=np.linspace(start,end,3);grid11=np.linspace(start,end,11)
    domain=mid+cuts+list(grid11)+list(grid3)
    vals=np.stack(list(coeff.values()))
    scores=vals@np.vander(domain,N=vals.shape[1]).T
    # Aux limites numériques, convention de retrait à l'égalité.
    threshold=1e-11*(np.abs(vals)@np.vander(domain,N=vals.shape[1]).T)
    ok=dict(zip(coeff,scores<=threshold))
    def evaluate(index):
        edges=set(combinations(range(d),2))
        for k in range(depth+1):
            nb=[set() for _ in range(d)]
            for i,j in edges:
                nb[i].add(j);nb[j].add(i)
            for i,j in sorted(edges):
                cand=set(combinations(sorted(nb[i]-{j}),k))
                cand.update(combinations(sorted(nb[j]-{i}),k))
                if any(ok[i,j,s][index] for s in cand):edges.remove((i,j))
        return frozenset(edges)
    traces=[evaluate(i) for i in range(len(domain))]
    all_cells=traces[:-14]
    def variable(g):
        return frozenset.union(*g)-frozenset.intersection(*g)
    var=variable(all_cells)
    # Contrôle indépendant par complément de Schur direct et PC vectorisé.
    for idx in list(range(-14,0))+[0,len(mid)//2,len(mid)-1]:
        t=domain[idx]
        K=A-B@np.linalg.solve(G+t*V,B.T)
        check=graph(K[None],n,3,d,depth)[0]
        if check!=traces[idx]: raise ValueError((seed,t,check^traces[idx]))
    st=frozenset.intersection(*all_cells)
    bad=st-truth
    row=dict(seed=seed,n=n,d=d,depth=depth,queries=len(coeff),cuts=len(cuts)-2,
             unique=len(set(all_cells)),unique_open=len(set(all_cells[:len(mid)])),variable=len(var),
             missed3=len(var-variable(traces[-3:])),missed11=len(var-variable(traces[-14:-3])),
             stable=len(st),stable_wrong=len(bad),stable_true=len(st&truth),true=len(truth))
    def labels(p):return [[int(i),int(j)] for i,j in sorted(p)]
    detail=dict(cuts=cuts,intervals=[labels(x) for x in traces[:len(mid)]],
                at_cut=[labels(x) for x in traces[len(mid):-14]],truth=labels(truth))
    return row,detail
def main():
    out=Path('paths');out.mkdir(exist_ok=True)
    records=[];details={}
    for seed in range(7200,7230):
        r,g=one(seed)
        records.append(r);details[seed]=g
    write_csv(out/'scores.csv',records)
    (out/'paths.json').write_text(json.dumps(details),encoding='utf8')
    for k in records[0]:
        print(k,round(np.mean([r[k] for r in records]),4),sum(r[k] for r in records))
if __name__=='__main__':main()
