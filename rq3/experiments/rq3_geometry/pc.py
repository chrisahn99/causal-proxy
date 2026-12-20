# PC-stable, calcul par projection issu du kit Microbio du 19 décembre 2026.
from __future__ import annotations
import argparse, csv, hashlib, io, itertools, json, math, sys, tarfile, time
from pathlib import Path
from statistics import NormalDist
from functools import lru_cache
import numpy as np
ALPHA = .01
CRIT = NormalDist().inv_cdf(1-ALPHA/2)
HASH = '63513aa883744086d2a9b1d796a4f8c25eb45a855091793d04476d752b4ca3ec'
def center(z):
    z = np.asarray(z, dtype=float)
    return z-z.mean(0)
def residual(x,z):
    return x-z@np.linalg.lstsq(z,x,rcond=None)[0] if z.shape[1] else x.copy()
def skeleton(x,z,depth=3):
    """PC-stable. Équivalent à l'usage de [Z,S] par Frisch-Waugh-Lovell."""
    n,d=x.shape
    k=z.shape[1]
    if k and np.linalg.matrix_rank(z)!=k: raise ValueError('rank Z')
    R=residual(x,z)
    G=R.T@R
    @lru_cache(maxsize=4096)
    def correlations(s):
        if len(s):
            A=G[:,s]
            C=G-A@np.linalg.solve(G[np.ix_(s,s)], A.T)
        else: C=G
        var=C.diagonal().copy()
        if s: var[list(s)]=1
        if min(var)<1e-10: raise ValueError('variance dégénérée')
        u=1/np.sqrt(var)
        return C*u[:,None]*u[None,:]
    edges=set(itertools.combinations(range(d),2))
    for lev in range(depth+1):
        nb=[set() for _ in range(d)]
        for i,j in edges:
            nb[i].add(j)
            nb[j].add(i)
        cut=math.tanh(CRIT/math.sqrt(n-k-lev-3))
        for i,j in sorted(edges):
            ss=set(itertools.combinations(sorted(nb[i]-{j}),lev))
            ss.update(itertools.combinations(sorted(nb[j]-{i}),lev))
            if any(abs(correlations(s)[i,j])<=cut for s in sorted(ss)):
                edges.remove((i,j))
    return edges
def f1(a,b): return 2*len(a&b)/max(1,len(a)+len(b))
def dist(a,b): return len(a^b)/max(1,len(a|b))
def write_csv(p,rows):
    with open(p,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
