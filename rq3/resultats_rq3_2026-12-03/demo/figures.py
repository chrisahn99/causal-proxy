from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
p=Path(__file__).parent
d=np.load(p/'resultats.npz')
ink='#10263A'; muted='#4B6175'; blue='#127080'; gold='#9A5100'; purple='#633C9B'; red='#BE4338'; bg='#F2F6FA'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'figure.facecolor':bg})
def fig(kicker,title,subtitle):
    f=plt.figure(figsize=(14,7.875))
    f.text(.055,.923,kicker,fontsize=13,weight='bold',color=blue)
    f.text(.055,.842,title,fontsize=31,weight='bold')
    f.text(.055,.78,subtitle,fontsize=15,color=muted)
    return f
def panel(f,rect):
    ax=f.add_axes(rect,xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    ax.add_patch(FancyBboxPatch((.005,.008),.99,.984,boxstyle='round,pad=0,rounding_size=.038',fc='white',ec='#D9E5EF',lw=1))
    return ax
def box(ax,x,y,w,h,top,bot,kind='obs',fs=13):
    fc,ec,c={'obs':('#EAF6F7','#AFD8DD',blue),'h':('#FFF2DF','#EBD0A5',gold),'z':('#F2EAFB','#DFCEF4',purple)}[kind]
    patch=FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=.023',fc=fc,ec=ec,lw=1.3,zorder=3)
    ax.add_patch(patch)
    ax.text(x,y+.024,top,ha='center',va='center',fontsize=fs,weight='bold',color=c,zorder=4)
    if bot: ax.text(x,y-.035,bot,ha='center',va='center',fontsize=fs-2,color=muted,zorder=4)
    return patch
def link(ax,a,b,pa,pb,color=blue,arrow=False,dash=False):
    ax.add_patch(FancyArrowPatch(a,b,patchA=pa,patchB=pb,arrowstyle='-|>' if arrow else '-',mutation_scale=16,shrinkA=2,shrinkB=2,color=color,lw=2.4,linestyle='--' if dash else '-',zorder=2))
def center(ax,x,y,s,fs=13,**k):
    ax.text(x,y,s,ha='center',va='center',fontsize=fs,**k)
f=fig('MICROBIO / RQ3     •     DÉMO 01','Le vrai graphe et le latent appris','Exemple fictif : la chaleur influence les ventes de glaces et la fréquentation de la piscine.')
ax=panel(f,[.055,.16,.49,.56])
ax.text(.045,.91,'1   Générer les données',fontsize=19,weight='bold')
ps=[(.50,.75),(.24,.48),(.75,.48),(.24,.215)]
boxes=[box(ax,*pos,.35,.15,*label,kind='h' if i==0 else 'obs') for i,(pos,label) in enumerate(zip(ps,[('H · Chaleur','non mesurée'),('X₁ · Ventes','de glaces'),('X₂ · Entrées','à la piscine'),('X₃ · Recettes','du glacier')]))]
for i,j in [(0,1),(0,2),(1,3)]: link(ax,ps[i],ps[j],boxes[i],boxes[j],gold if i==0 else blue,True)
center(ax,.5,.067,'Seul lien direct entre les X : ventes → recettes.',12,color=muted)
ax=panel(f,[.572,.16,.373,.56])
ax.text(.066,.91,'2   Apprendre Z sans voir H',fontsize=19,weight='bold')
ps=[(.5,.71),(.5,.44),(.5,.19)]
b=[box(ax,.5,.71,.83,.15,'X₁, X₂, X₃ et U','U = période : chaleur plus ou moins variable'),box(ax,.5,.44,.47,.145,'Encodeur iVAE','entraîné sur 1 700 lignes',kind='z'),box(ax,.5,.19,.66,.145,'Z · Une valeur par ligne','latent appris, pas la vraie chaleur',kind='z')]
for i in [0,1]: link(ax,ps[i],ps[i+1],b[i],b[i+1],purple,True)
f.text(.055,.08,'Simulation de 2 000 journées, réparties en 4 périodes. H est connu du simulateur, jamais fourni à l’iVAE.',fontsize=13,color=muted)
f.savefig(p/'01_Vrai_graphe_et_latent_Z.png',dpi=180)
plt.close(f)

f=fig('MICROBIO / RQ3     •     DÉMO 02','Bien estimer H ne suffit pas à retrouver le graphe','PC compare les mêmes 300 journées de test. On regarde les liens entre les X, sans chercher leur sens.')
for k,(title,sub,note) in enumerate([
    ('PC sur X seuls','Sans information sur la chaleur','1 lien en trop'),
    ('PC avec le vrai H','Oracle : chaleur connue','Aucun lien en trop'),
    ('PC avec le Z appris',f'Z prédit H avec un R² de {float(d["r2"]):.2f}'.replace('.',','),'2 liens en trop')]):
    ax=panel(f,[.055+k*.304,.176,.282,.541])
    ax.text(.065,.898,title,weight='bold',fontsize=19)
    ax.text(.065,.805,sub,fontsize=12,color=muted)
    pos=[(.26,.55),(.5,.275),(.74,.55)]
    boxes=[box(ax,*xy,.39,.15,t1,t2,fs=11) for xy,t1,t2 in zip(pos,['X₁ · Ventes','X₂ · Entrées','X₃ · Recettes'],['de glaces','à la piscine','du glacier'])]
    for i,j in [(0,1),(0,2),(1,2)]:
        if d['graphs'][k,i,j]:
            extra=(i,j)!=(0,2)
            link(ax,pos[i],pos[j],boxes[i],boxes[j],red if extra else blue,dash=extra)
    center(ax,.5,.095,note,15,weight='bold',color=red if k!=1 else blue)
f.text(.055,.102,'Trait plein : lien correct     •     Pointillés rouges : lien en trop',fontsize=14,weight='bold',color=ink)
f.text(.055,.061,'Un seul scénario simulé. Le R² est celui d’une régression linéaire de H sur Z sur ces 300 journées.',fontsize=12,color=muted)
f.savefig(p/'02_Graphes_reconstruits_PC.png',dpi=180)
