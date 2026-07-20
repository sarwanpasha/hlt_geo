import numpy as np, json, sys
sys.path.insert(0,'code')
from aggregators import dense_fuse, b_median, b_geomedian, gwgm, cgm, b_confthresh, b_topk
def huber(X,w,c=1.345,it=80):
    m=np.average(X,0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; s=np.median(d)+1e-9
        u=d/s; wt=np.where(u<=c,1.0,c/u)*w
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-9: m=nm; break
        m=nm
    return m
def tukey(X,w,c=4.685,it=80):
    m=np.average(X,0,weights=w)  # mean init (standard IRLS start)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; s=np.median(d)+1e-9
        u=d/s; wt=np.where(u<=c,(1-(u/c)**2)**2,0.0)*w
        if wt.sum()<=0: break
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-9: m=nm; break
        m=nm
    return m
METH={'dense_mean':lambda X,w:dense_fuse(X,w),'coord_med':lambda X,w:b_median(X,w),
      'huber':lambda X,w:huber(X,w),'tukey':lambda X,w:tukey(X,w),
      'geomedian':lambda X,w:b_geomedian(X,w),'gated(ours)':lambda X,w:gwgm(X,w),'cgm(ours)':lambda X,w:cgm(X,w),'thresh_mean':lambda X,w:b_confthresh(X,w),'topk_mean':lambda X,w:b_topk(X,w)}
def run_cell(p_out,gap,rng,trials=800,n=16,sigma=0.02):
    # inliers ~ N(0,sigma^2 I) at TRUE=origin.
    # outliers form a COHERENT tight cluster at distance gap in a random dir,
    # with the SAME tightness sigma (magnitude-INseparable: a ghost surface).
    errs={k:[] for k in METH}; n_out=int(round(p_out*n))
    for _ in range(trials):
        X=rng.normal(0,sigma,size=(n,3)); w=rng.uniform(0.6,1.0,n)
        if n_out>0:
            v=rng.normal(size=3); v=v/np.linalg.norm(v); c=gap*v
            idx=rng.choice(n,n_out,replace=False)
            X[idx]=c+rng.normal(0,sigma,size=(n_out,3))
            w[idx]=rng.uniform(0.6,1.0,n_out)  # outliers just as confident
        for k,f in METH.items(): errs[k].append(np.linalg.norm(f(X,w)))
    return {k:float(np.median(v)) for k,v in errs.items()}
def main():
    rng=np.random.RandomState(7)
    out={'config':{'n':16,'sigma':0.02,'trials':800,'note':'coherent secondary cluster (ghost) at gap in random dir; magnitude-inseparable; median 3D err; true=origin'},'results':{}}
    for p in [0.2,0.3,0.4]:
        for gap in [0.06,0.10,0.16]:  # 3,5,8 x sigma
            key=f'p{p}_gap{gap}'
            r=run_cell(p,gap,rng); out['results'][key]=r
            print(key,{k:round(v,4) for k,v in r.items()})
    json.dump(out,open('results/cluster_outlier.json','w'),indent=2)
    print('SAVED results/cluster_outlier.json')
main()
