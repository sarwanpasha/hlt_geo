import json, glob, numpy as np, os
files=sorted(glob.glob('results/sota_dust3r/*.json'))
meths=['dense','huber','tukey','median','geomedian','trimmed','ransac','gwgm','cgm']
scenes={}
for f in files:
    d=json.load(open(f)); s=d['scene']; scenes[s]={}
    for cond in ['adv_p0.0','adv_p0.2','adv_p0.4']:
        if d.get(cond,{}).get('n'):
            scenes[s][cond]={m:d[cond][m]['med'] for m in meths}
print('scenes',list(scenes.keys()))
out={'per':scenes,'mean':{}}
rng=np.random.RandomState(0)
def boot(diff,B=20000):
    n=len(diff); idx=rng.randint(0,n,size=(B,n)); return float((diff[idx].mean(1)<=0).mean())
for cond in ['adv_p0.0','adv_p0.2','adv_p0.4']:
    ss=[s for s in scenes if cond in scenes[s]]
    M={m:np.array([scenes[s][cond][m] for s in ss]) for m in meths}
    out['mean'][cond]={m:[round(float(M[m].mean()),4),round(float(M[m].std(ddof=1)),4)] for m in meths}
    cg=M['cgm']
    print('\n==',cond,'n_scenes',len(ss))
    for m in meths:
        p=boot(M[m]-cg) if m!='cgm' else float('nan')
        print(f'{m:10s} {M[m].mean():.4f}+-{M[m].std(ddof=1):.4f}  p(cgm_not_better)={p:.3f}')
json.dump(out,open('results/agg_dust3r.json','w'),indent=2)
print('\nSAVED results/agg_dust3r.json')
