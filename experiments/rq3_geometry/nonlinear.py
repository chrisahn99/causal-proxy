"""Contrôle post-pilote pour séparer forme non linéaire et voisinages propres aux individus."""
import argparse, csv, io, hashlib, tarfile
import numpy as np
from pathlib import Path
from geometry import orth,center,loss,dist,skeleton,k_indices,write_csv,HASH
from evaluate import read

def bank():
    rng=np.random.default_rng(591522)
    for k in range(16):
        fg=orth(center(rng.normal(size=(300,6))))
        yield fg[:,:3],fg[:,3:],k_indices(fg[:,:3],10)

def simulated(st,draws):
    c=np.sqrt(1-st**2)
    return np.mean([loss(p,k_indices(f*c+g*st,10)) for f,g,p in draws])

def mid(file):
    X=file['X'];z=file['iVAE']
    a=[orth(center(x[300:600].astype(float))) for x in z]
    b=[orth(center(x[600:900].astype(float))) for x in z]
    p=[k_indices(v,10) for v in a]
    e=[skeleton(center(X[300:600]),v) for v in a]
    f=[skeleton(center(X[600:900]),v) for v in b]
    for i,j in [(0,1),(0,2),(1,2)]:
        c=np.linalg.svd(a[i].T@a[j],compute_uv=False)
        yield dict(sin1=np.sqrt(1-c[0]**2),sin2=np.sqrt(1-c[1]**2),sin3=np.sqrt(1-c[2]**2),
                   knn10=loss(p[i],p[j]),J0=dist(e[i],e[j]),J1=dist(f[i],f[j]))

def calculate(archive,root):
    with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
    rows=read(root/'pairs.csv')
    draws=list(bank())
    data=[]
    with tarfile.open(archive) as tar:
        files={int(Path(p.name).stem):p for p in tar if '/main/latents/' in p.name and p.name.endswith('.npz')}
        assert sorted(files)==list(range(240))
        for t in range(240):
            with np.load(io.BytesIO(tar.extractfile(files[t]).read()),allow_pickle=False) as a:
                for i,second in enumerate(mid(a)):
                    row=rows[t*3+i]
                    assert int(row['task'])==t
                    for part,src in [('main',row),('mid',second)]:
                        r={k:float(src[k]) for k in ['sin1','sin2','sin3','knn10','J0','J1']}
                        st=np.array([r['sin1'],r['sin2'],r['sin3']])
                        r.update(sim=simulated(st,draws),task=t,a=row['a'],b=row['b'],part=part)
                        data.append(r)
            if t%40==0:print(t,flush=True)
    write_csv(root/'control_pairs.csv',data)

def fit(root):
    allrows=read(root/'control_pairs.csv')
    stats=[];allpred=[]
    for part in ('main','mid'):
        raw=[r for r in allrows if r['part']==part]
        assert len(raw)==720
        def col(name):return np.array([float(r[name]) for r in raw])
        st=(col('task')//60).astype(int);w=(col('task')//3).astype(int)
        assert np.array_equal(w,np.repeat(np.arange(80),9))
        x=np.column_stack([col('sin'+str(i)) for i in [1,2,3]])
        a=np.c_[np.eye(4)[st],x]
        q=np.c_[a,np.column_stack([x[:,i]*x[:,j] for i in range(3) for j in range(i,3)])]
        knn=col('knn10');sim=col('sim');J=col('J0');y=col('J1')
        designs=dict(ang=a,knn=np.c_[a,knn],sim=np.c_[a,sim],quad=q,quad_knn=np.c_[q,knn],
                     strong=np.c_[q,sim],strong_knn=np.c_[q,sim,knn],J0=np.c_[a,J],J0_knn=np.c_[a,J,knn])
        err={};preds={}
        for name,A in designs.items():
            pred=np.zeros(len(y))
            for k in range(5):
                test=(w%5)==k
                assert not set(w[test])&set(w[~test])
                b=np.linalg.lstsq(A[~test],y[~test],rcond=None)[0]
                pred[test]=A[test]@b
            err[name]=(pred-y)**2
            preds[name]=pred
        allpred.extend([dict(part=part,task=r['task'],a=r['a'],b=r['b'],J1=y[i],**{k:v[i] for k,v in preds.items()}) for i,r in enumerate(raw)])
        contrasts={k:v for k,v in err.items()}
        for s,t in [('ang','knn'),('sim','knn'),('quad','quad_knn'),('strong','strong_knn'),('J0','J0_knn'),('ang','sim')]:
            contrasts[s+'_minus_'+t]=err[s]-err[t]
        ix=np.random.default_rng(1263).integers(20,size=(4,5000,20))
        for name,v in contrasts.items():
            m=v.reshape(4,20,9).mean(2)
            b=np.take_along_axis(m[:,None,:],ix,axis=2).mean((0,2))
            lo,hi=np.quantile(b,[.025,.975])
            stats.append(dict(part=part,field=name,mean=m.mean(),lo=lo,hi=hi))
            print(part,name,m.mean(),lo,hi)
        print(part,'corr_knn_vs_simulated',np.corrcoef(knn,sim)[0,1])
    write_csv(root/'control_predictions.csv',allpred)
    write_csv(root/'control_tables.csv',stats)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',nargs='?',type=Path)
    p=Path('resultats')
    ar=ap.parse_args().archive
    if ar is not None:calculate(ar,p)
    fit(p)
