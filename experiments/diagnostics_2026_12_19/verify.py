"""Contrôles indépendants des formules, des masques, du solveur de PC et des agrégats."""
import numpy as np
from itertools import combinations
from pathlib import Path
import csv, json, argparse
from reflection import center,reflect,leakage,residual,skeleton,CRIT
from moments import pair_example,pairs
from graphs import sample_world,graph,tables
from strict import fit_masks
from fitted import ppca
from path_pc import one
def reference(K,n,k,d,depth=3):
    allpairs=list(combinations(range(d),2));edges=set(allpairs)
    for level in range(depth+1):
        nb=[set() for _ in range(d)]
        for i,j in edges:nb[i].add(j);nb[j].add(i)
        for t,(i,j) in enumerate(allpairs):
            if (i,j) not in edges:continue
            for s in sorted(set(combinations(sorted(nb[i]-{j}),level))|set(combinations(sorted(nb[j]-{i}),level))):
                ids=[i,j,*s]
                F=K[t if len(K)>1 else 0][np.ix_(ids,ids)]
                P=np.linalg.inv(F)
                r=-P[0,1]/np.sqrt(P[0,0]*P[1,1])
                if abs(r)<=np.tanh(CRIT/np.sqrt(n-k-len(s)-3)):
                    edges.remove((i,j));break
    return edges
def read(p):
    with open(p,encoding='utf8') as f:return list(csv.DictReader(f))
def verify_blocks():
    from blocks import bank
    from extension import design
    tr,x,true,conf=design('hub',5,8200)
    part=np.random.default_rng([221,101]).permutation(30)%5
    W,V,ids=bank(tr,part)
    for k,(i,j) in enumerate(combinations(range(30),2)):
        keep=(part!=part[i])&(part!=part[j])
        assert keep.sum() in [18,24] and np.all(W[ids[k],~keep]==0)
        if k==list(ids).index(ids[k]):
            A,v=ppca(tr[:,keep],3)
            B=np.linalg.solve(A@A.T+v*np.eye(len(A)),A)
            np.testing.assert_allclose(W[ids[k],keep],B,atol=1e-10)
            np.testing.assert_allclose(V[ids[k]],np.eye(3)-A.T@B,atol=1e-10)
    detail=read('blocks/scores.csv')
    aggregate=read('blocks/worlds.csv')
    reported=read('blocks/results.csv')
    assert len(detail)==480 and len(aggregate)==120
    key=lambda r:(r['family'],r['c'],r['seed'])
    assert len(set(map(key,aggregate)))==120
    for row in aggregate:
        g=[r for r in detail if key(r)==key(row) and r['method']=='blocks']
        assert len(g)==3
        for field in ('f1','fn','fp_conf','fp_other'):
            obs=np.mean([float(r['add_'+field])-float(r['raw_'+field]) for r in g])
            assert abs(float(row['blocks_diff_'+field])-obs)<1e-12
    for z in reported:
        def avg(c):
            return np.mean([float(t[z['field']]) for t in aggregate if t['c']==c and z['family'] in ('all',t['family'])])
        mu=avg(z['c']) if z['c']!='5-12' else avg('5')-avg('12')
        assert abs(mu-float(z['mean']))<1e-12
    return dict(block_partitions=360,block_means=len(reported),block_masks=15)
def audit(core=None):
    rng=np.random.default_rng(42)
    x,h,z=[center(rng.normal(size=(300,d))) for d in (10,3,3)]
    z+=h+x[:,:3]
    m=reflect(h,z)
    np.testing.assert_allclose(z,reflect(h,m),atol=1e-12)
    for v in [z,m]:
        slow=[]
        for i,j in combinations(range(10),2):
            lhs=residual(v,h)
            rhs=residual(v,np.c_[h,x[:,[i,j]]])
            slow.append(np.mean(((lhs**2).sum(0)-(rhs**2).sum(0))/(v**2).sum(0)))
        np.testing.assert_allclose(slow,leakage(x,h,z),atol=1e-12)
    assert len(pair_example())==2
    # FWL / Schur / matrice inverse, en plus de la comparaison des résultats à l'historique.
    q=0
    for seed in range(400,403):
        X,H,x,h,t,c=sample_world(5,seed,1000,10)
        for name,k,M in tables(X,H,x,h):
            e,*_=graph(M,1000,k,10)
            assert e==reference(M,1000,k,10)
            if name in ('pc','h'):assert e==skeleton(x,h if name=='h' else h[:,:0])
            q+=1
        W,V=fit_masks(x)
        for t,(i,j) in enumerate(combinations(range(10),2)):
            assert np.max(abs(W[t,[i,j]]))==0
            keep=np.delete(np.arange(10),[i,j])
            A,s=ppca(x[:,keep],3)
            F=A@A.T+s*np.eye(8)
            B=np.linalg.solve(F,A)
            np.testing.assert_allclose(W[t,keep]@W[t,keep].T,B@B.T,atol=1e-10)
            np.testing.assert_allclose(V[t],np.eye(3)-A.T@B,atol=1e-10)
    r,g=one(7210)
    assert r['missed11']>=1
    out=dict(reference_graphs=q,verified_ppca_masks=135,check='OK')
    if Path('extension/results.csv').exists():
        data=read('extension/scores.csv'); assert len(data)==120
        means=[]
        for c in ('5','12'):
            w=[float(r['plus_f1'])-float(r['lpo_f1']) for r in data if r['c']==c]
            assert len(w)==60
            means.append(np.mean(w))
        d=means[0]-means[1]
        est=next(float(r['mean']) for r in read('extension/results.csv') if r['family']=='all' and r['c']=='5-12' and r['field']=='diff_f1')
        assert abs(est-d)<1e-12
        out['interaction']=d
    if Path('rq3/rows.csv').exists():
        data=read('rq3/rows.csv');assert len(data)==3360
        assert all(r['rotation']=='0' and float(r['err_leak'])<1e-9 for r in data)
        if core:
            errs=[]
            for row in read(core):
                if row['representation'] not in ('PCA','VAE','iVAE') or row['metric']!='f1' or row['contrast']!='fisher_native_minus_X_only':continue
                matches=[float(s['f1_native'])-float(s['f1_x']) for s in data if s['model']==row['representation'] and all(s[k]==row[k] for k in ('n','d','family'))]
                assert len(matches)==int(row['matched_rows'])
                errs.append(abs(np.mean(matches)-float(row['mean'])))
            assert len(errs)==24 and max(errs)<1e-12
            out.update(historical_cells=len(errs),max_historical_error=max(errs))
    if Path('blocks/results.csv').exists():
        out.update(verify_blocks())
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--core',type=Path)
    audit(parser.parse_args().core)
