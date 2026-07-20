import sys, os, json, time
import numpy as np
sys.path.insert(0,'code')
from aggregators import dense_fuse, sfa_fuse, sfa_agree, b_median, b_geomedian, b_trimmed, b_ransac
METHODS={'dense':dense_fuse,'median':b_median,'geomedian':b_geomedian,'trimmed':b_trimmed,'ransac':b_ransac,'sfa':sfa_fuse,'agree':sfa_agree}
rng=np.random.RandomState(0); res={}
for N in [8,16,32,64,128]:
    timing={}
    Xs=[rng.randn(N,3)*0.1 for _ in range(20)]; ws=[np.abs(rng.randn(N))+0.1 for _ in range(20)]
    for name,fn in METHODS.items():
        for X,w in zip(Xs[:3],ws[:3]): fn(X,w)
        reps=300; t0=time.perf_counter()
        for r in range(reps): fn(Xs[r%len(Xs)],ws[r%len(ws)])
        timing[name]=round((time.perf_counter()-t0)/reps*1e6,2)
    res[f'N{N}']=timing; print('N',N,timing,flush=True)
json.dump(res,open('results/efficiency.json','w'),indent=2)
print('DONE',flush=True)
