"""RQ3. Comparaison de voisinages et de sous-espaces, et témoins à angles fixés."""
import argparse, csv, hashlib, io, itertools, json, math, sys, tarfile, time
from pathlib import Path
import numpy as np
from pc import HASH, center, skeleton, dist, write_csv

def orth(x):
    Q,R=np.linalg.qr(x,mode='reduced')
    assert abs(np.diag(R)).min()>1e-10
    return Q

def remove(Z,Q):
    return Z-Q@(Q.T@Z)

def k_indices(U,k=20):
    gram=U@U.T; diag=gram.diagonal()
    D=diag[:,None]+diag[None,:]-2*gram
    np.fill_diagonal(D,np.inf)
    ix=np.argpartition(D,k-1,axis=1)[:,:k]
    return np.take_along_axis(ix,np.argsort(np.take_along_axis(D,ix,axis=1),axis=1),axis=1)

def loss(p,q,k=10):
    return 1-float(np.count_nonzero(p[:,:k,None]==q[:,None,:k]))/(len(p)*k)

def residual_corr(X,U):
    r=remove(X,U)
    r=r/np.linalg.norm(r,axis=0)
    return r.T@r

def dx(A,B):
    return float(np.linalg.norm(A-B)/math.sqrt(len(A)*(len(A)-1)))

def canonical(U,Q):
    """Sépare la partie du plan vue par X et le complément orthogonal."""
    a=Q.T@U
    val,rot=np.linalg.eigh(a.T@a)
    val=val[::-1]
    assert val.min()>1e-12 and val.max()<1-1e-12
    U=U@rot[:,::-1]
    A=Q@(Q.T@U)
    F=(U-A)/np.sqrt(1-val)
    assert np.max(abs(F.T@F-np.eye(U.shape[1])))<1e-9
    return U,A,F,val

def matched(X,U,V,rng):
    Q=orth(X)
    U,A,F,val=canonical(U,Q)
    q=U.shape[1]
    c0=np.clip(np.linalg.svd(U.T@V,compute_uv=False),0,1)
    lower=np.maximum(2*val-1,0)
    c=np.maximum(lower,c0); st=np.sqrt(1-c*c)
    # E span orthogonal à 1, X et F. Les colonnes de F et E sont orthonormées ensemble.
    E=orth(remove(center(rng.normal(size=U.shape)),np.c_[Q,F]))
    h=np.clip((c-val)/(1-val),-1,1)
    hidden=A+(F*h+E*np.sqrt(1-h*h))*np.sqrt(1-val)
    # Direction visible tirée uniformément dans la projection de col(X) sur U perp.
    visible=orth(remove(Q,U))@orth(rng.normal(size=(Q.shape[1],q)))
    iso=orth(remove(center(rng.normal(size=U.shape)),U))
    result=dict(hidden=hidden,visible=U*c+visible*st,iso=U*c+iso*st)
    err=max(float(np.max(abs(U.T@W-np.diag(c)))) for W in result.values())
    ort=max(float(np.max(abs(W.T@W-np.eye(q)))) for W in result.values())
    gap=(X.T@U)@(U.T@X)-(X.T@hidden)@(hidden.T@X)
    g=float(np.max(abs(gap)))/len(X)
    assert max(g,err,ort)<1e-8 and max(float(abs(x.mean(0)).max()) for x in result.values())<1e-9
    return result,dict(capped=int(np.any(c>c0+1e-10)),err_inner=err,err_orth=ort,err_X=g,
        **{'lam'+str(i+1):float(z) for i,z in enumerate(val)},
        **{'sin'+str(i+1):float(np.sqrt(1-z*z)) for i,z in enumerate(c0)},
        d_orig=float(np.linalg.norm(np.sqrt(1-c0*c0))),d_match=float(np.linalg.norm(st)),
        d_max=float(np.linalg.norm(np.sqrt(1-lower*lower))))
def one(x,zz,t):
    # Le lot de référence et le lot cible sont disjoints et dans le même environnement.
    X=center(x[:300]); test=center(x[-300:]); d=X.shape[1]
    assert d==[10,30][t//60%2] and len(zz)==3 and x.shape[0]==1200
    z=[center(g[:300].astype(float)) for g in zz];u=[orth(g) for g in z]
    p=[k_indices(g) for g in u]; raw=[k_indices(g,10) for g in z]
    r=[residual_corr(X,g) for g in u]
    e=[skeleton(X,g) for g in u]
    final=[skeleton(test,orth(center(g[-300:].astype(float)))) for g in zz]
    for i,j in itertools.combinations(range(3),2):
        rand=np.random.default_rng([1912,t,i,j,3])
        masks,vals=matched(X,u[i],u[j],rand)
        record=dict(family=('er','layered')[t//120],d=d,world=100+t//3%20,draw=t%3,
            task=t,a=i,b=j,**vals,knn5=loss(p[i],p[j],5),knn10=loss(p[i],p[j]),
            knn20=loss(p[i],p[j],20),raw10=loss(raw[i],raw[j]),rx=dx(r[i],r[j]),
            J0=dist(e[i],e[j]),J1=dist(final[i],final[j]),changes0=len(e[i]^e[j]))
        for tag,W in masks.items():
            f=skeleton(X,W)
            record[tag+'_knn']=loss(p[i],k_indices(W,10))
            record[tag+'_rx']=dx(r[i],residual_corr(X,W))
            record[tag+'_J']=dist(e[i],f)
            record[tag+'_changes']=len(e[i]^f)
        assert record['hidden_changes']==0 and record['hidden_rx']<1e-8
        yield record

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=Path('resultats'))
    parser.add_argument('--quick',action='store_true',help='Premier tirage du premier monde de chaque strate.')
    args=parser.parse_args()
    digest=hashlib.sha256()
    with args.archive.open('rb') as f:
        for buf in iter(lambda:f.read(1024**2), b''):digest.update(buf)
    if digest.hexdigest()!=HASH: raise ValueError('archive SHA-256 différente')
    if args.quick:args.out=args.out/'mini'
    args.out.mkdir(exist_ok=True,parents=True)
    data=[];t0=time.time()
    with tarfile.open(args.archive) as tar:
        files={int(Path(p.name).stem):p for p in tar if '/main/latents/' in p.name and p.name.endswith('.npz')}
        assert sorted(files)==list(range(240))
        for idx in range(0,240,60 if args.quick else 1):
            with np.load(io.BytesIO(tar.extractfile(files[idx]).read()),allow_pickle=False) as a:
                data.extend(one(a['X'],a['iVAE'],idx))
            if idx%20==0:print('task',idx,'seconds',round(time.time()-t0,1),flush=True)
    write_csv(args.out/'pairs.csv',data)
    checks={k:max(r[k] for r in data) for k in ('err_X','err_orth','err_inner','hidden_rx','hidden_changes')}
    checks.update(records=len(data),python=sys.version.split()[0],numpy=np.__version__,archive=HASH)
    (args.out/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    print(checks)
if __name__=='__main__':main()
