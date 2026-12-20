"""Expérience de population sur des SEM linéaires. Python + NumPy uniquement.
Même loi et mêmes séquences de tirages que make_world de RQ2/T5 (e7d8383).
Aucun entraînement, aucune donnée privée. Pas de test PC adaptatif ici.
"""
from pathlib import Path
from statistics import NormalDist
from itertools import combinations
import argparse, csv, json, math
import numpy as np
from reflection import write_csv
crit=NormalDist().inv_cdf(.995)
def pair_example():
    # Chaque ligne est le vecteur des coefficients dans la base H,e1,...,e5.
    h,u,v,t,w,b=np.eye(6)
    x=h+u; y=h+v; r=x+t; s=h+.25*w
    z1=r/4+3*s/4+math.sqrt(23)*b/16
    z2=-r/4+5*s/4+math.sqrt(7)*b/16
    records=[]
    for z in [z1,z2]:
        A=np.stack([x,y]); c=A@z; V=z@z
        P=A@A.T-np.outer(c,c)/V
        rho=float(P[0,1]/math.sqrt(P[0,0]*P[1,1]))
        records.append(dict(var_z=V,r2=(h@z)**2/V,leak=((z@u)**2+(z@v)**2)/V,
                            cond_cov=P[0,1],rho=rho,corrected_cov=1-(c[0]*c[1])/V**2))
    np.testing.assert_allclose([[r['r2'],r['leak'],r['cond_cov']] for r in records],
                               [[.8,.05,0],[.8,.05,.4]],atol=1e-12)
    return records
def sem(d,q,c,seed,degree=2):
    gen=np.random.default_rng([d,c,seed])
    W=np.zeros((d,d)); L=np.zeros((d,q))
    for j in range(1,d):
        for i in range(j):
            if gen.random()<degree/(d-1):
                W[j,i]=gen.choice([-1,1])*gen.uniform(.3,.8)
    for k in range(q):
        ids=gen.choice(d,c,replace=False)
        L[ids,k]=gen.choice([-1,1],c)*gen.uniform(.5,1.2,c)
    M=np.linalg.inv(np.eye(d)-W)
    X=np.column_stack([M@L,M])
    H=np.eye(q,q+d)
    return X,H,W,L
def proj(x,s):
    if not len(s): return np.zeros_like(x)
    return np.linalg.solve(s@s.T,s@x.T).T@s
def rho(A):
    if np.min(np.diag(A))<1e-10 or np.linalg.det(A)<=1e-12: return np.nan
    return float(A[0,1]/np.sqrt(A[0,0]*A[1,1]))
def pairs(c,seed,d=30,q=3):
    X,H,W,L=sem(d,q,c,seed)
    full=proj(H,X); Vfull=(H-full)@(H-full).T
    for i,j in combinations(range(d),2):
        S=[v for v in np.flatnonzero(W[j]) if v!=i]
        Z=proj(H,np.delete(X,[i,j],axis=0))
        U=X[S]; y0=X[[i,j]]
        Y=y0-proj(y0,U)
        h=H-proj(H,U)
        z=Z-proj(Z,U)
        f=full-proj(full,U)
        A=Y@Y.T; D=h@h.T; G=z@z.T; V=(H-Z)@(H-Z).T
        C=Y@h.T; C0=Y@z.T; CF=Y@f.T
        R=A-C@np.linalg.solve(D,C.T)
        RF=A-CF@np.linalg.solve(f@f.T+Vfull,CF.T)
        RV=A-C0@np.linalg.solve(G+V,C0.T)
        # Restauration du bloc croisé, oracle avec données synthétiques.
        Cstar=C0+Y@(h-z).T
        RC=A-Cstar@np.linalg.solve(G+V,Cstar.T)
        err=max(float(np.max(abs(B))) for B in (D-G-V,R-RC,R-RF))
        assert err<1e-8
        edge=bool(W[j,i])
        kind='edge' if edge else ('conf' if np.any(L[i]*L[j]) else 'other')
        if not edge: assert abs(rho(R))<1e-8
        # Le pseudo-inverse donne le projecteur même à rang déficient.
        P=np.linalg.pinv(G,hermitian=True,rcond=1e-10)
        R0=A-C0@P@C0.T
        B=C@np.linalg.inv(D)
        J=C0-B@G
        # Part attribuable au proxy imparfait, puis termes d'endogénéité.
        m1=B@V@B.T
        m2=-(B@J.T+J@B.T+J@P@J.T)
        decomp=float(np.max(abs(R0-R-m1-m2)))
        assert decomp<1e-7
        # C0 G^-1 D n'est justifié que si J=0 et G est inversible.
        valid=np.linalg.eigvalsh(G)[0]>1e-8
        rext=rho(A-C0@P@D@P@C0.T) if valid else np.nan
        # Seuil nominal T5, q colonnes. Nombre de lignes fictif, pas une puissance.
        cut=math.tanh(crit/math.sqrt(5000-len(S)-q-3))
        yield dict(c=c,seed=seed,kind=kind,i=i,j=j,size_s=len(S),cut=cut,r2=float(np.trace(Z@Z.T)/q),
                   rank_ok=int(valid),h=rho(R),full=rho(A-CF@np.linalg.pinv(f@f.T)@CF.T),
                   full_v=rho(RF),lpo=rho(R0),lpo_v=rho(RV),lpo_v_cross=rho(RC),external=rext,
                   err=err,decomp=decomp,m1=m1[0,1],m2=m2[0,1],j_norm=float(np.linalg.norm(J)),
                   cross_norm=float(np.linalg.norm(C-C0)))
def summarise(records,out):
    tbl=[];sub=[]
    for c in sorted({r['c'] for r in records}):
        for kind in ('conf','other','edge'):
            a=[r for r in records if r['c']==c and r['kind']==kind]
            if not a: continue
            for method in ('h','full','full_v','lpo','lpo_v','lpo_v_cross','external'):
                fit=np.abs([r[method] for r in a]); cut=np.array([r['cut'] for r in a])
                ok=np.isfinite(fit)
                tbl.append(dict(c=c,kind=kind,method=method,total=len(a),valid=int(ok.sum()),
                           median_abs_rho=np.nanmedian(fit) if ok.any() else '',
                           above=float(np.mean(fit[ok]>cut[ok])) if ok.any() else ''))
            for seed in sorted({r['seed'] for r in a}):
                g=[r for r in a if r['seed']==seed]
                d=dict(c=c,kind=kind,seed=seed,pairs=len(g))
                for method in ('h','full','full_v','lpo','lpo_v','lpo_v_cross','external'):
                    clean=[r for r in g if np.isfinite(r[method])]
                    d[method]=np.mean([abs(r[method])>r['cut'] for r in clean]) if clean else ''
                sub.append(d)
    write_csv(out/'tables.csv',tbl);write_csv(out/'worlds.csv',sub)
    results=dict(pairs=len(records),err=max(r['err'] for r in records),
                 decomp=max(r['decomp'] for r in records),example=pair_example(),
                 invalid_lpo=sum(not np.isfinite(r['lpo']) for r in records),
                 low_rank=sum(not r['rank_ok'] for r in records))
    (out/'checks.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print(results,flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('t5'))
    parser.add_argument('--start',type=int,default=0); parser.add_argument('--count',type=int,default=10)
    parser.add_argument('--pairs',action='store_true',help='Conserve aussi les valeurs par paire.')
    o=parser.parse_args();o.out.mkdir(exist_ok=True,parents=True)
    records=[]
    for c in (2,5,12,30):
        for seed in range(o.start,o.start+o.count): records.extend(pairs(c,seed))
        print('finished',c,flush=True)
    summarise(records,o.out)
    if o.pairs: write_csv(o.out/'pairs.csv',records)
if __name__=='__main__': main()
