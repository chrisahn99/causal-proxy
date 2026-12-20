"""Audit de sensibilité RQ3. Python 3.10+ et NumPy. Aucune écriture dans le dépôt."""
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
def reflect(h,z):
    return z-2*residual(z,h)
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
def r2(h,z): return float(1-np.mean((residual(h,z)**2).sum(0)/(h**2).sum(0)))
def leakage(x,h,z):
    # Toutes les paires, et non le sous-échantillon du dépôt. Formule de FWL.
    y=residual(x,h)
    e=residual(z,h)
    i,j=np.triu_indices(y.shape[1],1)
    Q=y.T@y
    b=(y.T@e)/np.linalg.norm(z,axis=0)
    Q2=Q[i,i]
    det=Q2*Q[j,j]-Q[i,j]**2
    if np.min(det)<=0: raise ValueError('singular pair')
    fit=(Q[j,j,None]*b[i]**2+Q2[:,None]*b[j]**2-2*Q[i,j,None]*b[i]*b[j])/det[:,None]
    return np.mean(fit,axis=1)
def random_residual(h,z,rng):
    # Même matrice de Gram résiduelle, direction aléatoire dans [1,H] orthogonal.
    e=residual(z,h)
    q,_=np.linalg.qr(residual(center(rng.normal(size=z.shape)),h))
    return z-e+q@np.linalg.cholesky(e.T@e).T
def run_one(a,idx,n,names):
    x,h=center(a['X'][:n]),center(a['H'][:n])
    d=x.shape[1]
    family=('er','layered')[idx//120]
    assert d==[10,30][idx//60%2]
    true={tuple(sorted((int(i),int(j)))) for i,j in zip(*np.nonzero(a['B']))}
    assert len(true)==d
    px=skeleton(x,x[:,:0])
    ph=skeleton(x,h)
    for name in names:
        for seed,z0 in enumerate(a[name]):
            z=center(z0[:n])
            m=reflect(h,z)
            gram=lambda v: np.c_[h,v].T@np.c_[h,v]/n
            lg=leakage(x,h,z)
            le=float(np.abs(lg-leakage(x,h,m)).max())
            ge=float(np.abs(gram(z)-gram(m)).max())
            re=abs(r2(h,z)-r2(h,m))
            assert max(ge,le,re)<1e-9
            p=skeleton(x,z)
            pm=skeleton(x,m)
            rot=skeleton(x,z@np.array([[.6,-.8,0],[.8,.6,0],[0,0,1.]]))
            assert p==rot
            rnd=random_residual(h,z,np.random.default_rng([191226,idx,n,seed,len(name)]))
            assert np.max(np.abs(gram(rnd)-gram(z)))<1e-9
            pr=skeleton(x,rnd)
            v=np.linalg.lstsq(h,z,rcond=None)[0]
            c=x.T@(h@v)/n
            b=x.T@residual(z,h)/n
            inv=np.linalg.inv(z.T@z/n)
            T=c@inv@b.T
            pred=-2*(T+T.T)
            xp,xm=residual(x,z),residual(x,m)
            err=np.max(abs((xp.T@xp-xm.T@xm)/n-pred))
            assert err<1e-9
            row=dict(family=family,d=d,world=100+idx//3%20,draw=idx%3,task=idx,n=n,
                     model=name,seed=seed,r2=r2(h,z),leak_mean=float(lg.mean()),
                     err_r2=re,err_leak=le,err_gram=ge,err_identity=float(err),
                     f1_x=f1(px,true),f1_h=f1(ph,true),f1_native=f1(p,true),
                     f1_mirror=f1(pm,true),f1_random=f1(pr,true),
                     jaccard=dist(p,pm),flips=len(p^pm),changed=int(p!=pm),rotation=int(p!=rot),
                     jaccard_random=dist(p,pr),diff_f1=f1(pm,true)-f1(p,true),
                     abs_f1=abs(f1(pm,true)-f1(p,true)),
                     random_gain=f1(pr,true)-f1(p,true),true_gain=len((pm-p)&true),
                     true_loss=len((p-pm)&true),false_gain=len((pm-p)-true),false_loss=len((p-pm)-true))
            yield row
def write_csv(p,rows):
    with open(p,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def summary(rows,out):
    fields='r2 leak_mean f1_x f1_h f1_native f1_mirror f1_random jaccard flips changed rotation jaccard_random diff_f1 abs_f1 random_gain true_gain true_loss false_gain false_loss'.split()
    output=[]
    for mod,n in sorted(set((r['model'],r['n']) for r in rows)):
        subset=[r for r in rows if r['model']==mod and r['n']==n]
        groups={}
        for r in subset:
            groups.setdefault((r['family'],r['d'],r['world']),[]).append([r[k] for k in fields])
        m={k:np.mean(v,0) for k,v in groups.items()}
        strata=sorted(set(k[:2] for k in m))
        rng=np.random.default_rng(4118)
        draws=[];means=[]
        for label in strata:
            V=np.stack([m[k] for k in sorted(m) if k[:2]==label])
            boot=V[rng.integers(len(V),size=(5000,len(V)))].mean(axis=1)
            draws.append(boot);means.append(V.mean(axis=0))
        for label,est,bs in list(zip(strata,means,draws))+[(('all',0),np.mean(means,0),np.mean(draws,0))]:
            for field,mu,(lo,hi) in zip(fields,est,np.quantile(bs,[.025,.975],axis=0).T):
                output.append(dict(model=mod,n=n,family=label[0],d=label[1],metric=field,mean=mu,lo=lo,hi=hi))
    write_csv(out/'summary.csv',output)
    checks={k:max(r[k] for r in rows) for k in ('err_r2','err_leak','err_gram','err_identity')}
    checks.update(records=len(rows),rotations_changed=sum(r['rotation'] for r in rows),
                  python=sys.version.split()[0],numpy=np.__version__,archive=HASH)
    (out/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print(checks)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=Path('audit'))
    parser.add_argument('--quick',action='store_true',help='Premier tirage, iVAE, n=300.')
    args=parser.parse_args()
    digest=hashlib.sha256()
    with args.archive.open('rb') as f:
        for buf in iter(lambda:f.read(1024**2), b''): digest.update(buf)
    if digest.hexdigest()!=HASH: raise ValueError('archive SHA-256 différente')
    args.out.mkdir(exist_ok=True,parents=True)
    data=[];t0=time.time()
    with tarfile.open(args.archive) as tar:
        files={int(Path(p.name).stem):p for p in tar if '/main/latents/' in p.name and p.name.endswith('.npz')}
        assert sorted(files)==list(range(240))
        for idx in range(0,240,3 if args.quick else 1):
            with np.load(io.BytesIO(tar.extractfile(files[idx]).read()),allow_pickle=False) as a:
                for n in ([300] if args.quick else [300,1200]):
                    data.extend(run_one(a,idx,n,['iVAE'] if args.quick else ['iVAE','VAE','PCA']))
            if idx%30==0: print('task',idx,'seconds',round(time.time()-t0,1),flush=True)
    write_csv(args.out/'rows.csv',data)
    summary(data,args.out)
if __name__=='__main__': main()
