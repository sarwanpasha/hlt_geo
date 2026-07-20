import numpy as np, json
# Validate the CORRECT theory: gated weighted geometric median (GWGM) breakdown
# under ADVERSARIAL confidences + coherent cluster. Euclidean, matches deployed gwgm.
def wgeomedian(X,w,it=200):
    m=np.average(X,0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-12; wt=w/d; nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-10: m=nm; break
        m=nm
    return m
def gwgm(X,w,beta=4.0):
    m0=wgeomedian(X,np.ones(len(X)))              # UNWEIGHTED median: adversary-weight-immune
    d=np.linalg.norm(X-m0,axis=1); mad=np.median(d)+1e-9
    wg=w*np.exp(-beta*d/mad)
    if wg.sum()<=0: wg=np.exp(-beta*d/mad)+1e-9
    return wgeomedian(X,wg)
# CLAIM 1: unweighted geometric median breakdown = floor((n-1)/2)/n -> 1/2. Verify: with
# eps<0.5 outliers pushed to infinity, m0 stays bounded; at eps>=0.5 it diverges.
def bd_test(n=101,seed=0):
    rng=np.random.RandomState(seed); res={}
    base=rng.randn(n,3)*0.1
    for eps in [0.2,0.3,0.4,0.45,0.49,0.5,0.55]:
        k=int(round(eps*n)); X=base.copy()
        X[:k]=X[:k]+np.array([1e6,0,0])            # far outliers
        m0=wgeomedian(X,np.ones(n))
        res[eps]=float(np.linalg.norm(m0))         # bounded iff resists
    return res
# CLAIM 2 (the novel one): with adversarial confidences w (outliers get huge weight) and a
# COHERENT outlier cluster at separation s*MAD_inlier, GWGM resists iff cluster is far enough
# that the gate suppresses it. Measure error vs separation for several eps.
def capture_test(n=120,seed=0):
    rng=np.random.RandomState(seed); out={}
    for eps in [0.2,0.3,0.4,0.45]:
        k=int(round(eps*n)); row={}
        for sep in [1,2,3,4,6,8,12]:
            errs=[]
            for t in range(60):
                r=np.random.RandomState(seed*1000+t)
                inl=r.randn(n-k,3)*1.0
                mad_in=np.median(np.linalg.norm(inl-np.median(inl,0),axis=1))
                direction=r.randn(3); direction/=np.linalg.norm(direction)
                cl=r.randn(k,3)*1.0 + direction*sep*mad_in   # coherent tight cluster
                X=np.vstack([inl,cl])
                w=np.ones(n); w[n-k:]=w[:n-k].max()*5.0       # ADVERSARIAL high conf on outliers
                g=gwgm(X,w); errs.append(np.linalg.norm(g-0.0))  # true center ~0
            row[sep]=round(float(np.median(errs)),4)
        out[eps]=row
    return out
R={'breakdown_unweighted_geomedian':bd_test(),'gate_capture_vs_separation':capture_test()}
json.dump(R,open('results/gate_theory.json','w'),indent=2)
print(json.dumps(R,indent=2))
