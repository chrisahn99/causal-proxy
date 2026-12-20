"""Contrôle du transfert de l'exclusion exacte vers les blocs de RQ2.
Les mondes sont ceux d'extension.py. Voir protocol_blocks.md.
"""
import csv, time, itertools
from pathlib import Path
import numpy as np
from extension import design, new, gcodes
from fitted import ppca
from graphs import graph
from reflection import dist, f1, write_csv

def bank(train,part=None,q=3):
    d=train.shape[1]; I=np.eye(q)
    def fit(keep):
        A,s=ppca(train[:,keep],q)
        V=np.linalg.inv(I+A.T@A/s)
        W=np.zeros((d,q)); W[keep]=A@V/s
        return W,V
    if part is None:
        W,V=fit(np.ones(d,dtype=bool))
        return W[None],V[None],np.zeros(1,int)
    assert np.array_equal(np.bincount(part),np.full(5,6))
    keys=list(itertools.combinations_with_replacement(range(5),2))
    w,v=map(np.stack,zip(*(fit(~np.isin(part,key)) for key in keys)))
    i,j=np.triu_indices(d,1)
    ids=np.array([keys.index(tuple(sorted((part[a],part[b])))) for a,b in zip(i,j)])
    assert len(set(ids))==15 and np.all(w[ids,i]==0) and np.all(w[ids,j]==0)
    return w,v,ids

def pipeline(train,x,true,conf,part):
    W,V,ids=bank(train,part)
    C=np.cov(x.T)
    B=C@W;G=W.transpose(0,2,1)@B
    z={}; edges=[]
    for tag,T in [('raw',G),('add',G+V)]:
        K=C-B@np.linalg.solve(T,B.transpose(0,2,1))
        M=((K+K.transpose(0,2,1))*.5)[ids]
        ed,nt,ns,ng=graph(M,len(x),3,x.shape[1])
        edges.append(ed)
        assert not ns and not ng
        z[tag+'_f1']=f1(ed,true)
        z[tag+'_fp_conf']=len(ed&conf)
        z[tag+'_fp_other']=len((ed-true)-conf)
        z[tag+'_fn']=len(true-ed)
    for k in ('f1','fn','fp_conf','fp_other'):
        z['diff_'+k]=z['add_'+k]-z['raw_'+k]
    z['distance']=dist(*edges)
    return z

def main():
    out=Path('blocks');out.mkdir(exist_ok=True)
    records=[]; data=[]; t0=time.time()
    with open('extension/scores.csv',encoding='utf8') as f:ref=list(csv.DictReader(f))
    assert len(ref)==120
    for row in ref:
        c,seed,fam=int(row['c']),int(row['seed']),row['family']
        tr,x,true,conf=design(fam,c,seed)
        if seed==8200:
            verify=new(fam,c,seed)
            for k,v in verify.items():
                if k!='family': assert np.isclose(v,float(row[k]),rtol=0,atol=1e-12)
        key=dict(family=fam,c=c,seed=seed)
        full=pipeline(tr,x,true,conf,None)
        records.append(dict(**key,method='full',partition=-1,**full))
        parts=[]
        for r in range(3):
            s=int(np.random.SeedSequence([2299,c,gcodes[fam],seed,r]).generate_state(1)[0])
            group=np.random.default_rng([s,101]).permutation(30)%5
            z=pipeline(tr,x,true,conf,group)
            records.append(dict(**key,method='blocks',partition=r,**z));parts.append(z)
        blocks={k:float(np.mean([z[k] for z in parts])) for k in full}
        score=dict(**key,pc=float(row['pc_f1']),strict_raw=float(row['lpo_f1']),strict_add=float(row['plus_f1']),strict_diff=float(row['diff_f1']))
        for method,agg in [('full',full),('blocks',blocks)]:
            for field,val in agg.items():score[method+'_'+field]=val
            score[method+'_vs_pc']=agg['add_f1']-score['pc']
        score['blocks_minus_strict']=blocks['diff_f1']-score['strict_diff']
        score['blocks_minus_full']=blocks['diff_f1']-full['diff_f1']
        score['strict_minus_full']=score['strict_diff']-full['diff_f1']
        data.append(score)
        if len(data)%10==0:print(len(data),round(time.time()-t0,1),flush=True)
    write_csv(out/'scores.csv',records);write_csv(out/'worlds.csv',data)
    fields=list(data[0])[3:];summary=[]
    rng=np.random.default_rng(99812)
    def add(fam,c,mu,bs):
        for k,m,(l,h) in zip(fields,mu,np.quantile(bs,[.025,.975],axis=0).T):
            summary.append(dict(family=fam,c=c,field=k,mean=m,lo=l,hi=h))
    both={}
    for c in (5,12):
        estimates=[]; draws=[]
        for fam in gcodes:
            a=np.asarray([[r[k] for k in fields] for r in data if r['family']==fam and r['c']==c])
            assert len(a)==30
            bs=a[rng.integers(len(a),size=(5000,len(a)))].mean(axis=1)
            estimates.append(a.mean(axis=0));draws.append(bs)
            add(fam,c,a.mean(axis=0),bs)
        both[c]=(np.mean(estimates,axis=0),np.mean(draws,axis=0))
        add('all',c,*both[c])
    add('all','5-12',both[5][0]-both[12][0],both[5][1]-both[12][1])
    write_csv(out/'results.csv',summary)
    for z in summary:
        if z['family']=='all' and z['field'] in ('full_diff_f1','blocks_diff_f1','strict_diff','blocks_minus_strict','blocks_minus_full','full_add_f1','full_raw_f1','blocks_raw_f1','blocks_add_f1','blocks_diff_fp_conf','blocks_diff_fp_other'):
            print(z)
if __name__=='__main__':main()
