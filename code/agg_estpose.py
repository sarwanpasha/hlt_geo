import json, glob, numpy as np
files=sorted(glob.glob('results/estpose/*.json'))
meths=['median','geomedian','trimmed','ransac','gwgm','cgm']
sc={}
for f in files:
    d=json.load(open(f)); s=d['scene']; sc[s]={}
    for p in ['p0.0','p0.2','p0.4']:
        if d.get(p,{}).get('n'):
            sc[s][p]={m:d[p][m]['rmse'] for m in meths if d[p][m].get('rmse') is not None}
print('scenes',list(sc.keys()))
out={'per':sc,'mean':{}}
rng=np.random.RandomState(0)
def boot(diff,B=20000):
    n=len(diff); idx=rng.randint(0,n,size=(B,n)); return float((diff[idx].mean(1)<=0).mean())
for p in ['p0.0','p0.2','p0.4']:
    ss=[s for s in sc if p in sc[s] and all(m in sc[s][p] for m in meths)]
    M={m:np.array([sc[s][p][m] for s in ss]) for m in meths}
    out['mean'][p]={m:[round(float(M[m].mean()),4),round(float(M[m].std(ddof=1)),4)] for m in meths}
    cg=M['cgm']
    print('\n==',p,'n',len(ss))
    for m in meths:
        pv=boot(M[m]-cg) if m!='cgm' else float('nan')
        print(f'{m:10s} {M[m].mean():.4f}+-{M[m].std(ddof=1):.4f} p(cgm_not_better)={pv:.3f}')
json.dump(out,open('results/agg_estpose.json','w'),indent=2)
print('SAVED')
