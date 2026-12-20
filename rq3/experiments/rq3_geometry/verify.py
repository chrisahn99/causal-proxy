"""Vérifications numériques. Un contrôle direct résidualise [Z,S] par SVD."""
import json, math
from average import *
from pc import CRIT
from functools import lru_cache

def direct(X,Z):
    n,d=X.shape
    @lru_cache(maxsize=4096)
    def correlations(s):
        A=np.c_[Z,X[:,s]]
        U,v,_=np.linalg.svd(center(A),full_matrices=False)
        assert v[-1]>1e-10
        x=remove(X,U)
        w=x/np.linalg.norm(x,axis=0)
        return w.T@w
    edges=set(combinations(range(d),2))
    for k in range(4):
        nb=[set() for _ in range(d)]
        for i,j in edges:
            nb[i].add(j);nb[j].add(i)
        drop=set()
        for i,j in sorted(edges):
            ss=set(combinations(sorted(nb[i]-{j}),k))
            ss.update(combinations(sorted(nb[j]-{i}),k))
            for s in sorted(ss):
                r=correlations(s)[i,j]
                z=math.atanh(float(r))*math.sqrt(n-Z.shape[1]-k-3)
                if math.erfc(abs(z)/math.sqrt(2))>=.01:
                    drop.add((i,j));break
        edges-=drop
    return edges

def example():
    rng=np.random.default_rng(550)
    X=orth(center(rng.normal(size=(300,4))))
    x,y,e,f=np.split(X,4,axis=1)
    w=(x+y)/math.sqrt(2)
    a=math.sqrt(.2)*w+math.sqrt(.8)*e
    b=math.sqrt(.2)*w+math.sqrt(.8)*f
    phi=math.acos(.2)
    def r(u):
        z=remove(X[:,:2],u)
        return float(np.corrcoef(z.T)[0,1])
    err=0
    for t in np.linspace(0,1,51):
        z=(math.sin((1-t)*phi)*a+math.sin(t*phi)*b)/math.sin(phi)
        u=math.sqrt(.2)*w+math.sqrt(.8)*(math.cos(t*math.pi/2)*e+math.sin(t*math.pi/2)*f)
        lam=.2*(math.cos((t-.5)*phi)/math.cos(phi/2))**2
        err=max(err,abs(r(z)+lam/(2-lam)),abs(r(u)+1/9))
        assert not direct(X[:,:2],u)
    assert err<1e-12
    mid,c=grass(a,b)
    assert [len(direct(X[:,:2],z)) for z in [a,mid,b]]==[0,1,0]
    return dict(toy_bound=math.tanh(CRIT/math.sqrt(296)),toy_max_error=err,endpoint=r(a),midpoint=r(mid))

def audit(path):
    rng=np.random.default_rng(93)
    checks=example()
    # Changement de base unique par plan, sans usage des colonnes latentes originales.
    X=center(rng.normal(size=(300,10)));Q=orth(X)
    U=orth(center(rng.normal(size=(300,3))))
    W=orth(center(rng.normal(size=(300,3))))
    def gram(Z):
        return (Q.T@Z)@(Z.T@Q)
    A=gram(factors(U,W,Q,rng)[0])
    Ug=U@orth(rng.normal(size=(3,3)));Wg=W@orth(rng.normal(size=(3,3)))
    np.testing.assert_allclose(gram(factors(Ug,Wg,Q,rng)[0]),A,atol=1e-10)
    fake=matched(X,U,W,rng)[0]['hidden']
    np.testing.assert_allclose(gram(U),gram(fake),atol=1e-10)
    np.testing.assert_allclose(gram(factors(U,fake,Q,rng)[0]),gram(U),atol=1e-10)
    checks['basis_invariance']='OK'
    # Squelettes avec le test direct sur un sous-ensemble reproductible.
    if path:
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
        count=0
        with tarfile.open(path) as tar:
            files={int(Path(p.name).stem):p for p in tar if '/main/latents/' in p.name and p.name.endswith('.npz')}
            for t in (0,15,60,75,120,135,180,195):
                with np.load(io.BytesIO(tar.extractfile(files[t]).read()),allow_pickle=False) as ff:
                    x=center(ff['X'][:300]);q=orth(x)
                    a,b=[orth(center(z[:300].astype(float))) for z in ff['iVAE'][:2]]
                    masks=matched(x,a,b,np.random.default_rng([1912,t,0,1,3]))[0]
                    for w in [a,b,*masks.values(),grass(a,b)[0],factors(a,b,q,rng)[0]]:
                        assert direct(x,w)==skeleton(x,w)==skeleton_cov(x.T@remove(x,w),len(x),3)
                        count+=1
        checks.update(archive_skeletons=count)
    root=Path('resultats')
    if (root/'paths.csv').is_file():
        c=read(root/'paths_hidden.csv')
        u=read(root/'paths.csv')
        p=read(root/'pairs.csv')
        assert len(c)==455 and len(u)==len(p)==720
        assert all(float(r['err_X'])<1e-9 and float(r['hidden_J'])==0 for r in p)
        assert all(int(r['grass_count'])==int(r['grass_fix'])+int(r['grass_wrong']) for r in u)
        assert all(int(r['projected_count'])==int(r['projected_fix'])+int(r['projected_wrong']) for r in u)
        checks['n_excursions_grass']=sum(int(r['grass_count']) for r in u)
        checks['n_excursions_factors']=sum(int(r['projected_count']) for r in u)
        checks['hidden_with_change']=sum(int(r['any']) for r in c)
    print(json.dumps(checks,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',nargs='?',type=Path)
    audit(p.parse_args().archive)
