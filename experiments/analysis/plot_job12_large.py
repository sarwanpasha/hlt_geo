import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.size":22,"axes.titlesize":26,"axes.labelsize":24,"xtick.labelsize":21,"ytick.labelsize":22,"legend.fontsize":21})
r=pd.read_csv('results_job12_runtime.csv')
L={"conf_mean":"Conf. mean","wgm":"WGM (DUSt3R L1)","unweighted_gm":"Unweighted GM","coord_median":"Coord. median","huber":"Huber","ransac":"RANSAC",
"gwgm_orig":"GWGM (orig.)","cgm_orig":"CGM (orig.)","tc_gwgm":"TC-GWGM","ft_mean":"FT mean","core_ft_mean":"Core-FT mean","aniso_ft_wgm":"Aniso-FT WGM","aniso_ft_mean":"Aniso-FT mean",
"aniso_mcd_tukey_wgm":"Aniso-MCD Tukey WGM (ours)","aniso_mcd_tukey_mean":"Aniso-MCD Tukey mean (ours)","aniso_mcd_ft_wgm":"Aniso-MCD FT WGM (ours)","aniso_mcd_ft_mean":"Aniso-MCD FT mean (ours)"}
g=r[(r.device=='gpu')&(r.M==196608)&(r.N==10)&(r.variant.isin(['fast','unchanged']))&r.ms_total.notna()]
assert len(g)==17, len(g)
t=g.set_index('method').sort_values('ms_total')
oc=r[(r.device=='gpu')&(r.M==196608)&(r.N==10)&(r.variant=='orig_chunked')].set_index('method').ms_total
ours=lambda m:m.startswith('aniso_mcd')
fig,a=plt.subplots(figsize=(20,14))
y=np.arange(len(t)); cols=["#c0392b" if ours(m) else ("#2c3e50" if m=="coord_median" else "#95a5a6") for m in t.index]
a.barh(y,t.ms_total,xerr=t.std_s*1e3,color=cols,edgecolor='k',capsize=5,height=.75)
a.set_xscale('log'); a.set_yticks(y); a.set_yticklabels([L[m] for m in t.index]); a.invert_yaxis()
for yi,(m,v) in enumerate(t.ms_total.items()):
    lab=f"{v:.2f}" if v<10 else f"{v:.1f}"
    if m in oc.index: lab+=f"   ({oc[m]/v:.1f}x vs. original chunked: {oc[m]:.0f} ms)"
    a.text(v*1.15,yi,lab,va='center',fontsize=20,fontweight='bold' if ours(m) else 'normal')
a.set_xlim(0.03,3e4); a.set_xlabel("Time per full 512x384 pointmap (ms, log scale)")
a.grid(axis='x',alpha=.3,which='both')
a.set_title("GPU aggregation time, N = 10 views\nfull 512x384 pointmap in one call (NVIDIA GH200; mean $\\pm$ std, 10 repeats)")
a.legend(handles=[Patch(fc="#c0392b",ec='k',label="Ours (strict 50%-core aniso., fast)"),Patch(fc="#2c3e50",ec='k',label="Coordinate-wise median"),Patch(fc="#95a5a6",ec='k',label="Other methods / aniso. baselines (fast)")],loc='upper center',bbox_to_anchor=(0.5,-0.09),ncol=3,fontsize=19)
fig.tight_layout(); fig.savefig("fig_job12_efficiency_large.png",dpi=150,bbox_inches="tight"); fig.savefig("fig_job12_efficiency_large.pdf",bbox_inches="tight")
print(t.ms_total.round(3).to_string())
