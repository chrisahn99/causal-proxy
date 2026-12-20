from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
here=Path(__file__).parent
scores=pd.read_csv(here/'validation_par_monde.csv').query("outcome=='shd'")
worlds=[]
for i,p in enumerate(sorted((here.parent/'results'/'linear').glob('task_*/models.csv'))):
 d=pd.read_csv(p); d['world']=i;worlds.append(d)
d=pd.concat(worlds); assert d.world.nunique()==20
spec=[('Oracle bruité\nR² cible : 0,70',d[d.model_id.eq('oracle_r2_0.70')],'#D07D3B'),('VAE',d[d.method.eq('vae')],'#7797AC'),('iVAE',d[d.method.eq('ivae')],'#306B9D')]
res=scores.groupby('model').mse.mean().pow(.5)
ink='#182C42'; secondary='#425975';grid='#DEE6EF'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':grid})
fig,(ax,bx)=plt.subplots(1,2,figsize=(14,7.6))
fig.subplots_adjust(left=.16,right=.966,top=.72,bottom=.24,wspace=.50)
fig.text(.07,.93,'Le leakage distingue les proxies, mais son apport n’est pas robuste',fontsize=23,fontweight='bold',va='top')
fig.text(.07,.85,'RQ3 · 20 mondes synthétiques, 4 000 entraînements VAE/iVAE',fontsize=14,color=secondary,va='top')
for a in [ax,bx]:
 a.grid(axis='x',color=grid,linewidth=.9);a.set_axisbelow(True)
 for w in ['top','right','left']:a.spines[w].set_visible(False)
 a.tick_params(length=0,pad=7)
 a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
ax.set_title('A  ·  Leakage sur les vraies arêtes',loc='left',fontweight='bold',pad=19,fontsize=15)
for i,(label,z,color) in enumerate(spec):
 v=z.groupby('world').leak_edges.mean(); avg=v.mean()
 ax.barh(i,avg,height=.55,color=color,alpha=.86)
 ax.scatter(v,i+np.linspace(-.19,.19,len(v)),s=21,facecolor='white',edgecolor=ink,linewidth=.75,zorder=3)
 ax.annotate(f'{avg:.3f}'.replace('.',','),(avg,i),xytext=(2,33),textcoords='offset points',ha='left',va='center',fontweight='bold',fontsize=11)
ax.set_yticks(range(3),[x[0] for x in spec]);ax.invert_yaxis()
ax.set_xlim(0,.32);ax.xaxis.set_major_locator(MultipleLocator(.05))
ax.set_xlabel('Gain de R² en prédisant Z avec (H, Xᵢ, Xⱼ)',labelpad=12,fontsize=12)
bx.set_title('B  ·  Erreur de prédiction hors monde',loc='left',fontweight='bold',pad=19,fontsize=15)
for i,(tag,label,color) in enumerate([('r2','R² seuls','#7797AC'),('leaks','Leakage seul','#D07D3B'),('full','R² + leakage','#306B9D')]):
 v=res[tag]; bx.barh(i,v,height=.55,color=color,alpha=.86)
 bx.text(v+.045,i,f'{v:.2f}'.replace('.',','),va='center',fontweight='bold',fontsize=12)
bx.set_yticks(range(3),['R² seuls','Leakage seul','R² + leakage']);bx.invert_yaxis()
bx.set_xlim(0,2.65);bx.xaxis.set_major_locator(MultipleLocator(.5))
bx.set_xlabel('RMSE sur le nombre d’erreurs d’arêtes (↓)',labelpad=12,fontsize=12)
fig.text(.07,.115,'A : un point par monde ; l’oracle bruité est un contrôle illustratif, pas un appariement exact de R².',fontsize=11,color=secondary)
fig.text(.07,.078,'B : modèle linéaire testé sur un monde laissé de côté ; écarts à la moyenne de chaque groupe monde × famille.',fontsize=11,color=secondary)
fig.text(.07,.041,'Le score requiert les causes cachées et le graphe simulé. Le diagnostic ne démontre pas un effet causal.',fontsize=11,color=secondary)
fig.savefig(here/'RQ3_diagnostic_leakage.png',dpi=215,facecolor='white')
