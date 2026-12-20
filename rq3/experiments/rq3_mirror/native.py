"""Comparaisons entre encodeurs non modifiés. Même X, même graphe, même taille.
Le seuil de fuite porte sur les moyennes par groupe d'arêtes, non sur chaque paire.
"""
import argparse, csv, io, tarfile, hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
from reflection import center,skeleton,r2,leakage,f1,dist,HASH,write_csv
def run(a,idx,n):
    x,h=center(a['X'][:n]),center(a['H'][:n])
    d=x.shape[1]; fam=('er','layered')[idx//120]
    true={tuple(sorted((int(i),int(j)))) for i,j in zip(*np.nonzero(a['B']))}
    mask=np.array([p in true for p in combinations(range(d),2)])
    reps=[]
    for name in ['iVAE','VAE','PCA']:
        for k,z0 in enumerate(a[name]):
            z=center(z0[:n])
            v=leakage(x,h,z)
            reps.append((name,k,skeleton(x,z),r2(h,z),v))
    for (a0,k,p,r,v),(a1,l,q,s,w) in combinations(reps,2):
        yield dict(family=fam,d=d,world=100+idx//3%20,draw=idx%3,task=idx,n=n,
               combo=a0+'-'+a1,a=k,b=l,r_a=r,r_b=s,delta_r=abs(r-s),
               gap_edges=abs(v[mask].mean()-w[mask].mean()),
               gap_other=abs(v[~mask].mean()-w[~mask].mean()),
               gap_all=max(abs(v-w)),gap_mae=abs(v-w).mean(),
               jaccard=dist(p,q),flips=len(p^q),f1_a=f1(p,true),f1_b=f1(q,true),
               abs_f1=abs(f1(p,true)-f1(q,true)))
def summary(rows,out):
    records=[]
    for n in (300,1200):
        for combo in sorted({r['combo'] for r in rows}):
            pool=[r for r in rows if r['n']==n and r['combo']==combo]
            for label,t,u in [('all',2,2),('loose',.05,.02),('main',.02,.01),('strict',.01,.005)]:
                g={}
                for r in pool:
                    if r['delta_r']<=t and max(r['gap_edges'],r['gap_other'])<=u:
                        key=(r['family'],r['d'],r['world'])
                        g.setdefault(key,[]).append([r[c] for c in ('jaccard','abs_f1','flips','gap_all','gap_mae')])
                if not g: continue
                m=np.array([np.mean(v,axis=0) for v in g.values()])
                boot=m[np.random.default_rng(5504).integers(len(g),size=(5000,len(g)))].mean(1)
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                records.append(dict(n=n,combo=combo,rule=label,n_pairs=sum(map(len,g.values())),
                   denominator=len(pool),worlds=len(g),jaccard=m[:,0].mean(),lo=lo[0],hi=hi[0],
                   abs_f1=m[:,1].mean(),lo_f1=lo[1],hi_f1=hi[1],flips=m[:,2].mean(),
                   mean_max_gap=m[:,3].mean(),mean_absolute_gap=m[:,4].mean()))
    write_csv(out/'summary.csv',records)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=Path('native'))
    args=parser.parse_args()
    digest=hashlib.sha256()
    with args.archive.open('rb') as f:
        for buf in iter(lambda:f.read(1024**2), b''): digest.update(buf)
    if digest.hexdigest()!=HASH: raise ValueError('archive SHA-256 différente')
    args.out.mkdir(exist_ok=True,parents=True)
    data=[]
    with tarfile.open(args.archive) as tar:
        files={int(Path(p.name).stem):p for p in tar if '/main/latents/' in p.name and p.name.endswith('.npz')}
        assert sorted(files)==list(range(240))
        for idx in sorted(files):
            with np.load(io.BytesIO(tar.extractfile(files[idx]).read()),allow_pickle=False) as a:
                for n in [300,1200]: data.extend(run(a,idx,n))
            if idx%60==0:print(idx,flush=True)
    write_csv(args.out/'rows.csv',data)
    summary(data,args.out)
if __name__=='__main__':main()
