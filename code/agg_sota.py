import json,glob,numpy as np
scenes=['chess','fire','heads','office','pumpkin','redkitchen','stairs']
methods=['dense','huber','tukey','median','geomedian','trimmed','ransac','gwgm','cgm']
conds=['adv_p0.0','adv_p0.2','adv_p0.4']
per={}   # per scene med
for sc in scenes:
    d=json.load(open(f'results/sota/{sc}_seq-01.json'))
    per[sc]={c:{m:d[c][m]['med'] for m in methods if m in d[c]} for c in conds}
# mean over scenes
print("MEAN over 7 scenes (median 3D err, m):")
print("method     clean   adv0.2  adv0.4")
mean={}
for m in methods:
    row=[]
    for c in conds:
        vals=[per[sc][c][m] for sc in scenes if m in per[sc][c]]
        row.append(np.mean(vals))
    mean[m]=row
    print(f"{m:<10} {row[0]:.3f}   {row[1]:.3f}   {row[2]:.3f}")
gd=mean['dense']; gg=mean['gwgm']; gc=mean['cgm']
print(f"GWGM cut vs dense: adv0.2={100*(1-gg[1]/gd[1]):.1f}%  adv0.4={100*(1-gg[2]/gd[2]):.1f}%")
print(f"CGM  cut vs dense: adv0.2={100*(1-gc[1]/gd[1]):.1f}%  adv0.4={100*(1-gc[2]/gd[2]):.1f}%")
# per-scene adv0.4 for key methods (reviewer wants stairs etc.)
print("\nPER-SCENE adv0.4 (m):  dense huber tukey median gwgm cgm")
for sc in scenes:
    r=per[sc]['adv_p0.4']
    print(f"{sc:<11}"+" ".join(f"{r[m]:.3f}" for m in ['dense','huber','tukey','median','gwgm','cgm']))
json.dump({'mean':mean,'per':per},open('results/agg_sota.json','w'),indent=2)
