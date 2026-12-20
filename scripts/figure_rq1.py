import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=pd.read_csv('results/proxy/rq1_residual_confounding/runs.csv')
x=d[(d.learner=='pc_always')&(d.alpha==0.01)]
plt.rcParams.update({'font.size':11,'axes.edgecolor':'#bdbdbd','axes.linewidth':0.8,'xtick.color':'#555','ytick.color':'#555','text.color':'#222','axes.labelcolor':'#222'})
couleurs={0.8:'#84b9f3',0.9:'#338ced',0.95:'#1b64be',0.99:'#0e3d7e'}
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6))
N=[1000,5000,20000]
for r2,c in couleurs.items():
    g=x[x.r2_target==r2].groupby('n_samples').frac_confounded_pairs_linked
    m,s=g.mean(),g.sem()
    a.plot(N,m.values,'-o',color=c,lw=2,ms=8,mec='white',mew=2,label=f'proxy R² = {r2}')
    a.text(20000*1.08,m.values[-1],f'R² = {r2}',va='center',fontsize=10,color='#222')
    sub=x[x.r2_target==r2].copy(); sub['xc']=np.sqrt(sub.n_samples)*(1-r2)
    gg=sub.groupby('xc').frac_confounded_pairs_linked.mean()
    b.plot(gg.index,gg.values,'o',color=c,ms=9,mec='white',mew=2,label=f'R² = {r2}')
for nom,st,lab in [('none','--','sans proxy (PC seul)'),('oracle|k=q',':','vrai H (oracle)')]:
    m=x[x.proxy==nom].groupby('n_samples').frac_confounded_pairs_linked.mean()
    a.plot(N,m.values,st,color='#6b6b6b',lw=2)
    a.text(20000*1.08,m.values[-1],lab,va='center',fontsize=10,color='#555')
a.set_xscale('log'); a.set_xticks(N); a.set_xticklabels(['1 000','5 000','20 000']); a.minorticks_off()
a.set_xlim(800,20000*4.2); a.set_ylim(-0.03,1.0)
a.set_xlabel("taille de l'échantillon N"); a.set_ylabel('part des paires confondues reliées à tort')
a.set_title('A. À qualité de proxy fixée, les faux liens augmentent avec N',loc='left',fontsize=12)
b.set_xscale('log'); b.set_xticks([0.3,1,3,10,30]); b.set_xticklabels(['0,3','1','3','10','30']); b.minorticks_off(); b.set_xlabel('√N × (1 − R²)'); b.set_ylim(-0.03,1.0)
b.set_title('B. Les points se regroupent sur une seule courbe',loc='left',fontsize=12)
b.legend(frameon=False,loc='upper left',fontsize=10)
for ax in (a,b):
    ax.grid(axis='y',color='#e7e7e7',lw=0.8); ax.spines[['top','right']].set_visible(False)
fig.text(0.01,0.005,"PC (test de Fisher, α = 0,01) en conditionnant sur un proxy bruité ẑ = H + bruit. 3 causes cachées, 10 ou 30 variables, 2 ou 5 enfants par cause, 5 graines de données.",fontsize=9,color='#555')
plt.tight_layout(rect=(0,0.03,1,1)); plt.savefig('results/proxy/rq1_residual_confounding/rq1_figure.png',dpi=200)
