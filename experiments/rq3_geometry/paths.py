"""Trajets dans le plan des latents et dans les moments fixés par X."""
from pathlib import Path
from itertools import combinations
import numpy as np
import argparse,tarfile,io,hashlib
from pc import HASH, skeleton,center, f1, dist,write_csv
from geometry import orth,canonical,remove,matched
from evaluate import read

def sq(M,inverse=False):
    lam,v=np.linalg.eigh((M+M.T)*.5)
    assert min(lam)>1e-12
    return (v*lam**(-.5 if inverse else .5))@v.T

def grass(U,V):
    l,c,r=np.linalg.svd(U.T@V)
    assert min(c)>1e-9 and max(c)<1+1e-9
    return (U@l+V@r.T)/np.sqrt(2*(1+c)),min(c)

def factors(U,V,Q,rng):
    # Le trajet complet passe par une base E orthogonale aux données et aux deux plans.
    A=Q.T@U;B=Q.T@V
    l,c,r=np.linalg.svd(B.T@A)
    assert min(c)>1e-10
    R=l@r
    T=(A+B@R)/2
    P=orth(np.c_[Q,U,V])
    E=orth(remove(center(rng.normal(size=U.shape)),P))
    return Q@T+E@sq(np.eye(U.shape[1])-T.T@T),min(c)

def transient(a,b,y,true):
    new=y-(a|b);gone=(a&b)-y
    correct=len(new&true)+len(gone-true)
    return dict(count=len(new)+len(gone),new=len(new),gone=len(gone),any=int(a&b!=a&b&y or len(new)>0),
        fix=correct,wrong=len(new)+len(gone)-correct,f1=f1(y,true),distA=dist(y,a),distB=dist(y,b))

def run(t,ff,old):
    X=center(ff['X'][:300]);Q=orth(X)
    U=[orth(center(z[:300].astype(float))) for z in ff['iVAE']]
    E=[skeleton(X,u) for u in U]
    truth={tuple(sorted((int(i),int(j)))) for i,j in zip(*np.nonzero(ff['B']))}
    assert len(truth)==X.shape[1]
    for k,(i,j) in enumerate(combinations(range(3),2)):
        base=old[t*3+k]
        assert int(base['task'])==t and int(base['a'])==i and int(base['b'])==j
        assert abs(float(base['J0'])-dist(E[i],E[j]))<1e-12
        ua=U[i];ub=U[j];e=E[i];f=E[j]
        rng=np.random.default_rng([9435,t,i,j])
        row=dict(task=t,a=i,b=j,capped=int(base['capped']),d=X.shape[1],f1a=f1(e,truth),f1b=f1(f,truth))
        g,s=grass(ua,ub);h,s2=factors(ua,ub,Q,rng)
        row.update(min_cos=s,min_polar=s2)
        for tag,W in [('grass',g),('projected',h)]:
            assert np.max(abs(W.T@W-np.eye(3)))<1e-9
            assert np.linalg.matrix_rank(np.c_[Q,W])==len(X.T)+3
            val=transient(e,f,skeleton(X,W),truth)
            assert val['any']==int(val['count']>0)
            for name,v in val.items():row[tag+'_'+name]=v
        hidden=None
        if not int(base['capped']):
            W=matched(X,ua,ub,np.random.default_rng([1912,t,i,j,3]))[0]['hidden']
            u,A,F,val=canonical(ua,Q)
            c=np.diag(u.T@W)
            assert min(c)>1e-9 and np.min(c-(2*val-1))>1e-10
            # Interpolation conservant le facteur A, par rotation des colonnes du complément
            F2=(W-A)/np.sqrt(1-val)
            mid=A+orthonormal_mid(F,F2)*np.sqrt(1-val)
            shortcut,s3=grass(u,W)
            assert np.linalg.matrix_rank(np.c_[Q,shortcut])==len(X.T)+3
            assert np.max(abs(mid.T@mid-np.eye(3)))<1e-9
            assert np.max(abs(X.T@(u-mid)))<1e-8
            T=(X.T@shortcut)@(shortcut.T@X)
            expected=(X.T@u*(2/(1+c)))@(u.T@X)
            err=np.max(abs(T-expected))/len(X)
            assert err<1e-9
            assert skeleton(X,mid)==e==skeleton(X,W)
            info=transient(e,e,skeleton(X,shortcut),truth)
            hidden=dict(task=t,a=i,b=j,min_cos=s3,err=err,flat_changes=0,**info)
        yield row,hidden

def orthonormal_mid(F,G):
    D=F+G
    return D@sq(D.T@D,inverse=True)

def main(path,root):
    old=read(root/'pairs.csv')
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
    natural=[];hidden=[]
    with tarfile.open(path) as tar:
        files={int(Path(p.name).stem):p for p in tar if '/main/latents/' in p.name and p.name.endswith('.npz')}
        assert sorted(files)==list(range(240))
        for t in range(240):
            with np.load(io.BytesIO(tar.extractfile(files[t]).read()),allow_pickle=False) as ff:
                for r,z in run(t,ff,old):
                    natural.append(r)
                    if z is not None:hidden.append(z)
            if t%40==0:print(t,flush=True)
    write_csv(root/'paths.csv',natural);write_csv(root/'paths_hidden.csv',hidden)

def summarise(root):
    data=read(root/'paths.csv');h=read(root/'paths_hidden.csv')
    assert len(data)==720 and len(h)==455
    print('matched controls',len(h),'mean changes, proportion, counts')
    for k in ['count','any','new','gone','fix','wrong','distA','flat_changes']:
        v=np.array([float(r[k]) for r in h])
        print(k,v.mean(),v.sum())
    print('minimum cosine',min(float(r['min_cos']) for r in h),'max error',max(float(r['err']) for r in h))
    ix=np.random.default_rng(1263).integers(20,size=(4,5000,20))
    table=[]
    def estimate(k,v):
        b=v.reshape(4,20,9).mean(2)
        lo,hi=np.quantile(np.take_along_axis(b[:,None,:],ix,axis=2).mean((0,2)),[.025,.975])
        table.append(dict(field=k,mean=v.mean(),lo=lo,hi=hi))
        print(k,'%.6f [%.6f,%.6f]'%(v.mean(),lo,hi))
    def col(k):return np.array([float(r[k]) for r in data])
    estimate('endpoints',(col('f1a')+col('f1b'))/2)
    for k in ['count','any','new','gone','fix','wrong','f1','distA','distB']:
        x,y=col('grass_'+k),col('projected_'+k)
        estimate('grass_'+k,x);estimate('projected_'+k,y);estimate('G_minus_P_'+k,x-y)
    write_csv(root/'path_tables.csv',table)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',nargs='?',type=Path)
    path=p.parse_args().archive;root=Path('resultats')
    if path is not None:main(path,root)
    summarise(root)
