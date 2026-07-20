import numpy as np
c=1.0
def expm0(v):
    n=np.clip(np.linalg.norm(v,axis=-1,keepdims=True),1e-9,None)
    return np.tanh(np.sqrt(c)*n)*v/(np.sqrt(c)*n)
def logm0(y):
    n=np.clip(np.linalg.norm(y,axis=-1,keepdims=True),1e-9,1-1e-6)
    return np.arctanh(np.sqrt(c)*n)*y/(np.sqrt(c)*n)
def mob_add(x,y):
    xy=np.dot(x,y);xx=np.dot(x,x);yy=np.dot(y,y)
    num=(1+2*c*xy+c*yy)*x+(1-c*xx)*y;den=1+2*c*xy+c*c*xx*yy
    return num/max(den,1e-9)
def plog(x,y):
    a=mob_add(-x,y);n=max(min(np.linalg.norm(a),1-1e-9),1e-12)
    lam=2/(1-c*np.dot(x,x));return (2/(np.sqrt(c)*lam))*np.arctanh(np.sqrt(c)*n)*a/n
def pexp(x,v):
    n=max(np.linalg.norm(v),1e-12);lam=2/(1-c*np.dot(x,x))
    return mob_add(x,np.tanh(np.sqrt(c)*lam*n/2)*v/(np.sqrt(c)*n))
def dense_fuse(X,w): return (w[:,None]*X).sum(0)/w.sum()
def sfa_fuse(X,w,s=0.15,k=2,sc=0.1):
    Y=np.array([expm0(sc*X[i]) for i in range(len(X))])
    order=np.argsort(-w);cw=np.cumsum(w[order]);tot=cw[-1]
    keep=order[:max(1,np.searchsorted(cw,s*tot)+1)]
    Yk=Y[keep];wk=w[keep];wk=wk/wk.sum()
    m=Yk[0].copy();acc=wk[0]
    for i in range(1,len(Yk)):
        t=wk[i]/(acc+wk[i]);m=pexp(m,t*plog(m,Yk[i]));acc+=wk[i]
    for _ in range(k):
        g=np.zeros(3)
        for i in range(len(Yk)): g+=wk[i]*plog(m,Yk[i])
        m=pexp(m,0.2*g)
    return logm0(m)/sc
def sfa_agree(X,w,s=0.15,k=2,sc=0.1,beta=4.0):
    med=np.median(X,axis=0); dist=np.linalg.norm(X-med,axis=1); mad=np.median(dist)+1e-6
    agree=np.exp(-beta*dist/mad); wg=w*agree
    if wg.sum()<=0: wg=agree+1e-9
    return sfa_fuse(X,wg,s=s,k=k,sc=sc)
def b_median(X,w): return np.median(X,axis=0)
def b_geomedian(X,w,it=50):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; wt=w/d; nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-7: break
        m=nm
    return m
def b_trimmed(X,w,tr=0.25):
    cc=np.median(X,0); d=np.linalg.norm(X-cc,axis=1); keep=d<=np.quantile(d,1-tr)
    if keep.sum()==0: keep=np.ones(len(X),bool)
    return (w[keep,None]*X[keep]).sum(0)/w[keep].sum()
def b_ransac(X,w,it=100,rng=None):
    if rng is None: rng=np.random.RandomState(0)
    best=None; bi=-1
    for _ in range(it):
        j=rng.randint(len(X)); d=np.linalg.norm(X-X[j],axis=1); inl=d<=np.median(d)
        if inl.sum()>bi: bi=inl.sum(); best=inl
    if best is None: best=np.ones(len(X),bool)
    return (w[best,None]*X[best]).sum(0)/w[best].sum()
def _wgeomedian(X,w,it=100):
    # weighted geometric median via Weiszfeld with weights w
    m=np.average(X,axis=0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; wt=w/d; nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-8: m=nm; break
        m=nm
    return m
def gwgm(X,w,beta=4.0):
    # Gated Weighted Geometric Median: UNWEIGHTED geo-median init -> MAD gate -> weighted geo-median
    ones=np.ones(len(X))
    med0=_wgeomedian(X,ones)
    dist=np.linalg.norm(X-med0,axis=1); mad=np.median(dist)+1e-6
    wg=w*np.exp(-beta*dist/mad)
    if wg.sum()<=0: wg=np.exp(-beta*dist/mad)+1e-9
    return _wgeomedian(X,wg)
def _coreradius(X,frac=0.5):
    N=len(X); k=int(np.ceil(frac*N))
    idx=np.random.RandomState(0).choice(N,min(N,80),replace=False)
    best=np.inf
    for j in idx:
        d=np.partition(np.linalg.norm(X-X[j],axis=1),min(k-1,N-1))[min(k-1,N-1)]
        best=min(best,d)
    return best+1e-9
def _densest(X,r):
    idx=np.random.RandomState(1).choice(len(X),min(len(X),80),replace=False)
    cnt=[np.sum(np.linalg.norm(X-X[j],axis=1)<=r) for j in idx]
    return X[idx[int(np.argmax(cnt))]]
def _refine(X,a,r,iters=3):
    for _ in range(iters):
        dist=np.linalg.norm(X-a,axis=1); core=dist<=1.5*r
        if core.sum()<4: core=dist<=np.quantile(dist,0.5)
        a=_wgeomedian(X[core],np.ones(core.sum()))
    return a
def cgm(X,w,beta=4.0,frac=0.5,iters=3):
    # Core-Gated Median: density-mode anchor + inflation-immune core-ball scale.
    if len(X)<4: return _wgeomedian(X,w)
    r=_coreradius(X,frac)
    cands=[_refine(X,_wgeomedian(X,np.ones(len(X))),r,iters),
           _refine(X,_densest(X,r),r,iters)]
    scores=[np.sum(np.linalg.norm(X-a,axis=1)<=r) for a in cands]
    a=cands[int(np.argmax(scores))]
    dist=np.linalg.norm(X-a,axis=1)
    wg=w*np.exp(-beta*dist/r)
    if wg.sum()<=0: wg=np.exp(-beta*dist/r)+1e-9
    return _wgeomedian(X,wg)

def b_confthresh(X,w,tau_q=0.5):
    # confidence-thresholding + mean: keep predictions with confidence >= q-quantile, average them
    import numpy as np
    if len(w)<2: return dense_fuse(X,w)
    thr=np.quantile(w,tau_q)
    m=w>=thr
    if m.sum()<1: m=w>=np.max(w)
    Xs=X[m]; ws=w[m]
    return (ws[:,None]*Xs).sum(0)/ws.sum()

def b_topk(X,w,frac=0.5):
    # top-k confidence selection + mean: keep the top frac of predictions by confidence
    import numpy as np
    n=len(w)
    if n<2: return dense_fuse(X,w)
    k=max(1,int(round(frac*n)))
    idx=np.argsort(-w)[:k]
    Xs=X[idx]; ws=w[idx]
    return (ws[:,None]*Xs).sum(0)/ws.sum()
