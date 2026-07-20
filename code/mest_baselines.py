import numpy as np, json, sys
sys.path.insert(0,'code'); import aggregators as A
rng=np.random.RandomState(0)

def huber_irls(X,w,delta=1.0,it=100):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9
        c=np.where(d<=delta,1.0,delta/d)  # Huber weight
        ww=w*c; nm=(ww[:,None]*X).sum(0)/ww.sum()
        if np.linalg.norm(nm-m)<1e-9: break
        m=nm
    return m

def tukey_irls(X,w,cc=4.685,it=100):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1); s=np.median(d)+1e-9; u=d/(cc*s)
        bw=np.where(u<1,(1-u**2)**2,0.0)  # Tukey biweight
        ww=w*bw
        if ww.sum()<=0: break
        nm=(ww[:,None]*X).sum(0)/ww.sum()
        if np.linalg.norm(nm-m)<1e-9: break
        m=nm
    return m

def trial(M,p_out,sigma=0.05,tau=0.1):
    xs=rng.randn(3); n_out=int(round(p_out*M)); n_in=M-n_out
    X=np.zeros((M,3)); d=np.zeros(M)
    X[:n_in]=xs[None,:]+sigma*rng.randn(n_in,3); d[:n_in]=np.linalg.norm(X[:n_in]-xs,axis=1)
    if n_out>0:
        X[n_in:]=rng.uniform(-3,3,(n_out,3)); d[n_in:]=10.0  # adversarial: far + max conf
    w=np.exp(-d**2/(2*tau**2))+np.abs(rng.randn(M))*0.05; w=w/w.sum()
    idx=rng.permutation(M); return X[idx],w[idx],xs

levels=[0.0,0.1,0.2,0.3,0.4]; M=200; T=200
meth={'dense_mean':lambda X,w:A.dense_fuse(X,w),
      'coord_median':lambda X,w:A.b_median(X,w),
      'geomedian':lambda X,w:A.b_geomedian(X,w),
      'trimmed':lambda X,w:A.b_trimmed(X,w),
      'ransac':lambda X,w:A.b_ransac(X,w,rng=rng),
      'huber_irls':lambda X,w:huber_irls(X,w),
      'tukey_irls':lambda X,w:tukey_irls(X,w),
      'sfa_agree(ours)':lambda X,w:A.sfa_agree(X,w)}
out={}
for p in levels:
    errs={k:[] for k in meth}
    for t in range(T):
        X,w,xs=trial(M,p)
        for k,f in meth.items():
            try: errs[k].append(float(np.linalg.norm(f(X,w)-xs)))
            except Exception as e: errs[k].append(float('nan'))
    out[str(p)]={k:float(np.nanmean(v)) for k,v in errs.items()}
    print('p_out=%.1f '%p, {k:round(out[str(p)][k],4) for k in meth})
json.dump(out,open('results/mest_baselines.json','w'),indent=2)
print('SAVED results/mest_baselines.json')
