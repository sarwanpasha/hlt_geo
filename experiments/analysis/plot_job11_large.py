import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.size":20,"axes.titlesize":23,"axes.labelsize":22,"xtick.labelsize":19,"ytick.labelsize":19,"legend.fontsize":18})
r=pd.read_csv('results_job11_runtime.csv'); g=r[(r.device=='gpu')&(r.M==196608)&r.ms_total.notna()]
L={"conf_mean":"Conf. mean","wgm":"WGM (DUSt3R L1)","unweighted_gm":"Unweighted GM","coord_median":"Coord. median","huber":"Huber","ransac":"RANSAC",
"gwgm_orig":"GWGM (orig.)","cgm_orig":"CGM (orig.)","tc_gwgm":"TC-GWGM","ft_mean":"FT mean","core_ft_mean":"Core-FT mean","aniso_ft_wgm":"Aniso-FT WGM","aniso_ft_mean":"Aniso-FT mean",
"aniso_mcd_tukey_wgm":"Aniso-MCD Tukey WGM (ours)","aniso_mcd_tukey_mean":"Aniso-MCD Tukey mean (ours)","aniso_mcd_ft_wgm":"Aniso-MCD FT WGM (ours)","aniso_mcd_ft_mean":"Aniso-MCD FT mean (ours)"}
ours=lambda m:m.startswith('aniso_mcd')
t=g[g.N==10].set_index('method').sort_values('ms_total')
fig,(a,b)=plt.subplots(1,2,figsize=(32,14),gridspec_kw={"width_ratios":[1.1,1]})
y=np.arange(len(t)); cols=["#c0392b" if ours(m) else ("#2c3e50" if m=="coord_median" else "#95a5a6") for m in t.index]
a.barh(y,t.ms_total,xerr=t.std_s*1e3,color=cols,edgecolor='k',capsize=4,height=.75); a.set_xscale('log'); a.set_yticks(y); a.set_yticklabels([L[m] for m in t.index]); a.invert_yaxis()
for yi,v in enumerate(t.ms_total): a.text(v*1.12,yi,f"{v:.2f}" if v<10 else f"{v:.0f}",va='center',fontsize=18,fontweight='bold')
a.set_xlim(0.03,2e4); a.set_xlabel("Time per full 512x384 pointmap (ms, log scale)"); a.grid(axis='x',alpha=.3,which='both')
a.set_title("(A) GPU aggregation time, N = 10 views\n(NVIDIA GH200; mean ± std, 10 repeats)")
a.legend(handles=[Patch(fc="#c0392b",ec='k',label="Ours (strict 50%-core aniso.)"),Patch(fc="#2c3e50",ec='k',label="Coordinate-wise median"),Patch(fc="#95a5a6",ec='k',label="Other baselines")],loc='upper right')
mk="osD^vP X*<>hp8dH1"
for i,m in enumerate(L):
  s=g[g.method==m].sort_values('N')
  if len(s)==0: continue
  o=ours(m); b.plot(s.N,s.ms_total,marker=mk[i%len(mk)].strip() or 'x',ms=12 if o else 9,lw=3.5 if o else 2,ls='-' if o else '--',label=L[m])
b.set_yscale('log'); b.set_xticks([5,10,20]); b.set_xlabel("Candidate views per pixel, N"); b.set_ylabel("Time per full pointmap (ms, log scale)")
b.set_title("(B) Scaling with number of views\n(full 512x384 dense pointmap, GPU)"); b.grid(alpha=.3,which='both')
b.legend(loc='center left',bbox_to_anchor=(1.01,.5),fontsize=21,markerscale=1.3)
fig.tight_layout(); fig.savefig('fig_job11_efficiency_large.png',dpi=150); fig.savefig('fig_job11_efficiency_large.pdf')
