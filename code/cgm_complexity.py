import numpy as np, time, json, sys
sys.path.insert(0,'code')
from aggregators import dense_fuse, b_ransac, gwgm, cgm, _wgeomedian
rng=np.random.RandomState(0)
# timing: representative surface-element cluster sizes
def make(N,eps=0.0):
    X=rng.randn(N,3)*0.05; w=np.abs(rng.randn(N))+0.5
    return X,w
print('== per-call wall-clock (ms), mean over 2000 clusters ==')
times={}
for name,fn in [('dense',dense_fuse),('ransac',b_ransac),('gwgm',gwgm),('cgm',cgm)]:
    ts=[]
    for _ in range(2000):
        X,w=make(rng.randint(8,40))
        t=time.perf_counter(); fn(X,w); ts.append((time.perf_counter()-t)*1000)
    times[name]=float(np.mean(ts)); print('%-8s %.4f ms'%(name,np.mean(ts)))
print('ratios: cgm/gwgm=%.2f ransac/gwgm=%.2f'%(times['cgm']/times['gwgm'],times['ransac']/times['gwgm']))
# q ablation on coherent cluster (40% contamination, inflated conf)
def coherent(N=40,eps=0.4,gap=0.16,infl=3.0):
    ni=int(N*(1-eps)); no=N-ni
    Xi=rng.randn(ni,3)*0.05; Xo=np.array([gap,0,0])+rng.randn(no,3)*0.01
    X=np.vstack([Xi,Xo]); w=np.concatenate([np.abs(rng.randn(ni))+0.5, (np.abs(rng.randn(no))+0.5)*infl])
    return X,w,np.zeros(3)
print('== CGM q-ablation (median L2 to truth, 400 trials, coherent 40%/gap0.16) ==')
for q in [0.3,0.4,0.5,0.6,0.7]:
    e=[]
    for _ in range(400):
        X,w,G=coherent(); e.append(np.linalg.norm(cgm(X,w,frac=q)-G))
    print('q=%.1f  err=%.4f'%(q,np.median(e)))
print('== GWGM baseline same setting ==')
e=[]
for _ in range(400):
    X,w,G=coherent(); e.append(np.linalg.norm(gwgm(X,w)-G))
print('gwgm err=%.4f'%np.median(e))
json.dump(times,open('results/cgm_timing.json','w'))
print('SAVED')
