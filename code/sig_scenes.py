import json, numpy as np
d=json.load(open('results/agg_sota.json'))
per=d['per']; scenes=list(per.keys()); conds=list(per[scenes[0]].keys())
meths=list(per[scenes[0]][conds[0]].keys())
rng=np.random.RandomState(0)
def boot(diff,B=20000):
    # paired bootstrap over scenes: P(mean diff>0)
    n=len(diff); idx=rng.randint(0,n,size=(B,n))
    bs=diff[idx].mean(1)
    return float((bs<=0).mean())  # p that cgm not better
print('scenes',len(scenes))
for c in conds:
    print('\n===',c,'===')
    M={m:np.array([per[s][c][m] for s in scenes]) for m in meths}
    cg=M['cgm']; gw=M['gwgm']
    for m in meths:
        arr=M[m]; mu=arr.mean(); sd=arr.std(ddof=1)
        # cgm improvement over baseline m (positive = cgm better = lower err)
        diff=arr-cg  # >0 means baseline worse than cgm
        p=boot(diff) if m not in('cgm',) else float('nan')
        print(f'{m:10s} mean={mu:.4f} std={sd:.4f}  cgm_vs:{(mu-cg.mean()):+.4f}  p(cgm_not_better)={p:.4f}')
    # gwgm stats
    print(f'{"GWGM_row":10s} mean={gw.mean():.4f} std={gw.std(ddof=1):.4f}')
