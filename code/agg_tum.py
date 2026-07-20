import json, glob, numpy as np
meths=['dense','huber','tukey','median','geomedian','trimmed','ransac','gwgm','cgm']
conds=['real_p0.0','real_p0.2','real_p0.4','adv_p0.0','adv_p0.2','adv_p0.4']
rng=np.random.RandomState(0)
def boot(diff,B=20000):
    n=len(diff); idx=rng.randint(0,n,size=(B,n)); return float((diff[idx].mean(1)>=0).mean())
OUT={}
for bb in ['mast3r','vggt']:
    files=sorted(glob.glob('results/tum_%s/*.json'%bb))
    scenes={}
    for f in files:
        d=json.load(open(f)); s=d['seq']; scenes[s]={}
        for c in conds:
            if d.get(c,{}).get('n'):
                scenes[s][c]={m:d[c][m]['med'] for m in meths}
    OUT[bb]={'per':scenes,'mean':{},'p':{}}
    print('\n#### BACKBONE',bb,'scenes',list(scenes.keys()))
    for c in conds:
        ss=[s for s in scenes if c in scenes[s]]
        M={m:np.array([scenes[s][c][m] for s in ss]) for m in meths}
        OUT[bb]['mean'][c]={m:[round(float(M[m].mean()),4),round(float(M[m].std(ddof=1)),4)] for m in meths}
        cg=M['cgm']; OUT[bb]['p'][c]={}
        print('==',c,'n_scenes',len(ss))
        for m in meths:
            p=boot(M[m]-cg) if m!='cgm' else float('nan')
            OUT[bb]['p'][c][m]=None if m=='cgm' else round(p,3)
            print('  %-10s %.4f +- %.4f  p(cgm_worse_or_equal)=%.3f'%(m,M[m].mean(),M[m].std(ddof=1),p))
json.dump(OUT,open('results/agg_tum.json','w'),indent=2)
print('\nSAVED results/agg_tum.json')
