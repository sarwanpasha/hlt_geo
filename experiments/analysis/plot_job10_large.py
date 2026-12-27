import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":20,"axes.titlesize":24,"axes.labelsize":22,"xtick.labelsize":18,"ytick.labelsize":19,"legend.fontsize":19})
d=pd.read_csv('results_job10.csv'); d=d[d.n_scenes.isna()]
L={"conf_mean":"Conf. mean","wgm":"WGM (DUSt3R L1)","unweighted_gm":"Unweighted GM","coord_median":"Coord. median","huber":"Huber",
"gwgm_orig":"GWGM (orig.)","cgm_orig":"CGM (orig.)","tc_gwgm":"TC-GWGM","ft_mean":"FT mean","core_ft_mean":"Core-FT mean",
"aniso_mcd_tukey_wgm":"Aniso-MCD Tukey WGM","aniso_mcd_tukey_mean":"Aniso-MCD Tukey mean","aniso_mcd_ft_wgm":"Aniso-MCD FT WGM","aniso_mcd_ft_mean":"Aniso-MCD FT mean"}
robust=[m for m in L if m not in ("conf_mean","wgm")]
BB=[("mast3r","MASt3R"),("dust3r","DUSt3R"),("vggt","VGGT-1B")]
for reg,tag in [("adv_40","adv40"),("natural","natural")]:
  fig,axs=plt.subplots(2,3,figsize=(30,20))
  for j,(bb,name) in enumerate(BB):
    x=d[(d.backbone==bb)&(d.regime==reg)]
    for i,(met,lab,asc) in enumerate([("chamfer","Chamfer distance (cm), lower is better",True),("fscore_5cm","F-score@5cm (%), higher is better",False)]):
      s=x.groupby('method')[met].mean().reindex(robust)*100
      s=s.sort_values(ascending=asc); ax=axs[i,j]; y=np.arange(len(s))
      cols=["#c0392b" if m.startswith("aniso_mcd") else ("#2c3e50" if m=="coord_median" else "#95a5a6") for m in s.index]
      ax.barh(y,s.values,color=cols,edgecolor='black',height=0.75); ax.set_yticks(y); ax.set_yticklabels([L[m] for m in s.index]); ax.invert_yaxis()
      lo,hi=s.min(),s.max(); pad=(hi-lo)*0.35+1e-3; ax.set_xlim(max(0,lo-pad),hi+pad*0.8)
      for yi,v in enumerate(s.values): ax.text(v+(hi-lo)*0.01,yi,f"{v:.2f}",va='center',fontsize=17,fontweight='bold')
      ax.set_xlabel(lab); ax.grid(axis='x',alpha=.3)
      if i==0: ax.set_title(f"{name}  ({reg.replace('_','-')}, 10 scenes)")
  from matplotlib.patches import Patch
  fig.legend(handles=[Patch(fc="#c0392b",ec='k',label="Ours (strict 50%-core anisotropic)"),Patch(fc="#2c3e50",ec='k',label="Coordinate-wise median"),Patch(fc="#95a5a6",ec='k',label="Other robust baselines")],loc='lower center',ncol=3,bbox_to_anchor=(.5,-.005))
  fig.suptitle("Downstream estimated-pose 3D reconstruction, scene mean over 7-Scenes + 3 TUM",fontsize=27,fontweight='bold')
  fig.tight_layout(rect=[0,0.035,1,0.97]); fig.savefig(f'fig_job10_downstream_{tag}_large.png',dpi=150); fig.savefig(f'fig_job10_downstream_{tag}_large.pdf')
