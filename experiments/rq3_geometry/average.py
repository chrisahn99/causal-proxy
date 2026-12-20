"""Audit de simplicité au niveau des moments. Comparer à une moyenne ordinaire."""
from paths import *
from pc import CRIT
from math import tanh,sqrt
from functools import lru_cache

def skeleton_cov(K,n,q):
    # Implémentation au niveau des matrices. Aucune réestimation de Z.
    d=len(K)
    @lru_cache(maxsize=4096)
    def rho(S):
        M=K
        if S:
            T=K[:,S]
            M=K-T@np.linalg.solve(K[np.ix_(S,S)],T.T)
        v=np.diag(M).copy()
        if S:v[list(S)]=1
        assert min(v)>1e-10
        return M/np.sqrt(np.outer(v,v))
    e=set(combinations(range(d),2))
    for k in range(4):
        nb=[set() for _ in range(d)]
        for i,j in e:
            nb[i].add(j);nb[j].add(i)
        cut=tanh(CRIT/sqrt(n-q-k-3))
        drop=set()
        for i,j in e:
            tests=set(combinations(sorted(nb[i]-{j}),k))
            tests.update(combinations(sorted(nb[j]-{i}),k))
            if any(abs(rho(S)[i,j])<=cut for S in sorted(tests)):drop.add((i,j))
        e-=drop
    return e

def batch(path,root):
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
    old=read(root/'paths.csv');rows=[]
    with tarfile.open(path) as tar:
        files={int(Path(p.name).stem):p for p in tar if '/main/latents/' in p.name and p.name.endswith('.npz')}
        for t in range(240):
            with np.load(io.BytesIO(tar.extractfile(files[t]).read()),allow_pickle=False) as ff:
                X=center(ff['X'][:300]);C=X.T@X
                U=[orth(center(z[:300].astype(float))) for z in ff['iVAE']]
                G=[C-(X.T@u)@(u.T@X) for u in U]
                E=[skeleton_cov(g,300,3) for g in G]
                truth={tuple(sorted((int(i),int(j)))) for i,j in zip(*np.nonzero(ff['B']))}
                naive=f1(skeleton_cov(C,300,0),truth)
                for k,(i,j) in enumerate(combinations(range(3),2)):
                    rec=old[t*3+k]
                    assert int(rec['task'])==t and abs(float(rec['f1a'])-f1(E[i],truth))<1e-12 and abs(float(rec['f1b'])-f1(E[j],truth))<1e-12
                    M=(G[i]+G[j])*.5
                    vals=transient(E[i],E[j],skeleton_cov(M,300,3),truth)
                    D=C-M
                    rows.append(dict(task=t,a=i,b=j,naive=naive,rank=np.linalg.matrix_rank(D,tol=1e-8),**vals))
            if t%60==0:print(t,flush=True)
    write_csv(root/'average.csv',rows)

def simple(root):
    old=read(root/'paths.csv');rows=read(root/'average.csv')
    assert len(rows)==len(old)==720
    ix=np.random.default_rng(1263).integers(20,size=(4,5000,20))
    res=[]
    def estimate(k,v):
        b=v.reshape(4,20,9).mean(2)
        lo,hi=np.quantile(np.take_along_axis(b[:,None,:],ix,axis=2).mean((0,2)),[.025,.975])
        res.append(dict(field=k,mean=v.mean(),lo=lo,hi=hi))
        print(k,'%.6f [%.6f,%.6f]'%(v.mean(),lo,hi))
    def col(k):return np.array([float(r[k]) for r in rows])
    estimate('naive',col('naive'));print('ranks',np.unique(col('rank'),return_counts=True))
    for k in ['count','any','fix','wrong','f1']:
        val=col(k);estimate('mean_'+k,val)
        vv=np.array([float(r['projected_'+k]) for r in old])
        estimate('projected_minus_mean_'+k,vv-val)
    f=np.array([(float(r['f1a'])+float(r['f1b']))/2 for r in old])
    estimate('projected_minus_endpoints_f1',np.array([float(r['projected_f1']) for r in old])-f)
    write_csv(root/'average_tables.csv',res)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',nargs='?',type=Path)
    path=p.parse_args().archive;root=Path('resultats')
    if path is not None:batch(path,root)
    simple(root)
