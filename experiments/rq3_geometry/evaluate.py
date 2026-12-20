"""Unités statistiques : mondes. Intervalles descriptifs à prédictions fixes."""
import numpy as np
from pc import write_csv
from pathlib import Path
import math,csv
def read(p):
    with open(p,encoding='utf8') as f:return list(csv.DictReader(f))

def main():
    out=Path('resultats'); data=read(out/'pairs.csv')
    assert len(data)==720
    N=len(data)
    def col(k):return np.array([float(r[k]) for r in data])
    stratum=(col('task')//60).astype(int)
    index=20*stratum+col('world').astype(int)-100
    assert np.array_equal(index,np.repeat(np.arange(80),9))
    y=col('J1')
    s=np.eye(4)[stratum]
    angles=np.column_stack([col('sin'+str(i)) for i in [1,2,3]])
    base=np.c_[s,angles]
    designs=dict(strata=s,angles=base,
        knn=np.c_[base,col('knn10')],rx=np.c_[base,col('rx')],
        both=np.c_[base,col('knn10'),col('rx')],baselineJ=np.c_[base,col('J0')],
        knn5=np.c_[base,col('knn5')],knn20=np.c_[base,col('knn20')],raw10=np.c_[base,col('raw10')])
    err={};preds={};fold=index%5
    for name,A in designs.items():
        pred=np.zeros(N)
        for k in range(5):
            test=fold==k
            assert not set(index[test])&set(index[~test])
            assert len(np.unique(index[test]))==16
            b=np.linalg.lstsq(A[~test],y[~test],rcond=None)[0]
            pred[test]=A[test]@b
        err[name]=(pred-y)**2
        preds[name]=pred
    w=lambda v:v.reshape(4,20,9).mean(2)
    stats={}
    def add(key,v):
        assert len(v)==720
        stats[key]=w(v)
    for k in ['d_max','d_match','d_orig','capped','J0','J1','knn10','rx','changes0','hidden_knn','visible_knn','iso_knn','hidden_J','visible_J','iso_J','hidden_rx','visible_rx','iso_rx','visible_changes','iso_changes']:add(k,col(k))
    for k in ['visible','iso']:
        add(k+'_reverse',(col('hidden_knn')>col(k+'_knn'))&(col('hidden_J')<col(k+'_J')))
        add(k+'_changed',col(k+'_J')>0)
    add('reverse_natural',(col('hidden_knn')>col('knn10'))&(col('hidden_J')<col('J0'))&(col('capped')==0))
    for k in designs:
        add('mse_'+k,err[k])
        add('reduction_'+k,err['angles']-err[k])
    for k in ['knn','knn5','knn20','raw10','baselineJ','both']:add('vs_rx_'+k,err[k]-err['rx'])
    add('add_knn',err['rx']-err['both'])
    rng=np.random.default_rng(1263)
    ix=rng.integers(20,size=(4,5000,20))
    table=[]
    for field,v in stats.items():
        b=np.take_along_axis(v[:,None,:],ix,axis=2).mean(2)
        for i,label in enumerate(['er10','er30','layered10','layered30','all']):
            boot=b.mean(0) if i==4 else b[i]
            lo,hi=np.quantile(boot,[.025,.975])
            mean=v.mean() if i==4 else v[i].mean()
            table.append(dict(group=label,field=field,mean=mean,lo=lo,hi=hi))
            if i==4:print('%21s   % .7f [% .7f, % .7f]'%(field,mean,lo,hi))
    write_csv(out/'tables.csv',table)
    wr=[dict(family=('er','layered')[i//2],d=(10,30)[i%2],world=j+100,fold=j%5,**{k:v[i,j] for k,v in stats.items()}) for i in range(4) for j in range(20)]
    write_csv(out/'worlds.csv',wr)
    write_csv(out/'predictions.csv',[dict(task=r['task'],a=r['a'],b=r['b'],fold=fold[ii],obs=y[ii],**{k:v[ii] for k,v in preds.items()}) for ii,r in enumerate(data)])
    slices=[]
    for tag,mask in [('all',np.ones(N,bool)),('natural_angles',col('capped')==0),('capped',col('capped')==1)]:
        if not mask.sum(): continue
        row=dict(subset=tag,pairs=mask.sum(),worlds=len(set(index[mask])))
        for field in ['d_match','d_orig','knn10','hidden_knn','visible_knn','iso_knn','J0','hidden_J','visible_J','iso_J','hidden_changes','visible_changes','iso_changes']:
            row[field]=col(field)[mask].mean()
        for tag2 in ['visible','iso']:
            row['reverse_'+tag2]=int(sum(mask&(col('hidden_knn')>col(tag2+'_knn'))&(col(tag2+'_J')>0)))
            row['changed_'+tag2]=int(sum(mask&(col(tag2+'_J')>0)))
        row['more_than_natural']=int(sum(mask&(col('hidden_knn')>col('knn10'))&(col('J0')>0)))
        row['changed_natural']=int(sum(mask&(col('J0')>0)))
        print(row);slices.append(row)
    write_csv(out/'groups.csv',slices)
if __name__=='__main__':main()
