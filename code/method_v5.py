import numpy as np, json
def wgeomedian(X,w,it=300):
    m=np.average(X,axis=0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-12; wt=w/d
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-11: m=nm; break
        m=nm
    return m
def gwgm(X,w,beta=4.0):
    a=wgeomedian(X,np.ones(len(X)))
    dist=np.linalg.norm(X-a,axis=1); mad=np.median(dist)+1e-9
    wg=w*np.exp(-beta*dist/mad)
    if wg.sum()<=0: wg=np.exp(-beta*dist/mad)+1e-9
    return wgeomedian(X,wg)
def coreradius(X,frac=0.5):
    N=len(X); k=int(np.ceil(frac*N))
    idx=np.random.RandomState(0).choice(N,min(N,100),replace=False)
    best=np.inf
    for j in idx:
        d=np.partition(np.linalg.norm(X-X[j],axis=1),k-1)[k-1]; best=min(best,d)
    return best+1e-9
def densest_point(X,r):
    idx=np.random.RandomState(1).choice(len(X),min(len(X),100),replace=False)
    cnt=[np.sum(np.linalg.norm(X-X[j],axis=1)<=r) for j in idx]
    return X[idx[int(np.argmax(cnt))]]
# --- v5 CGM (Core-Gated Median): mode-seek anchor + core-ball scale, but pick the
# anchor by MINIMUM SUM OF GATED DISTANCES among {geo-median seed, density seed}
# refined -> recovers small-s (geo-median already central) AND large-s (mode).
def _refine(X,a,r,iters=3):
    for _ in range(iters):
        dist=np.linalg.norm(X-a,axis=1); core=dist<=1.5*r
        if core.sum()<4: core=dist<=np.quantile(dist,0.5)
        a=wgeomedian(X[core],np.ones(core.sum()))
    return a
def cgm(X,w,beta=4.0,frac=0.5,iters=3):
    r=coreradius(X,frac)
    cands=[_refine(X,wgeomedian(X,np.ones(len(X))),r,iters),
           _refine(X,densest_point(X,r),r,iters)]
    # choose the candidate that is the center of the tightest core (max in-ball count)
    scores=[np.sum(np.linalg.norm(X-a,axis=1)<=r) for a in cands]
    a=cands[int(np.argmax(scores))]
    dist=np.linalg.norm(X-a,axis=1)
    wg=w*np.exp(-beta*dist/r)
    if wg.sum()<=0: wg=np.exp(-beta*dist/r)+1e-9
    return wgeomedian(X,wg)
def run(op,eps,s,rho,beta=4.0,n=600,reps=16,**kw):
    B=[]
    for r in range(reps):
        rng=np.random.RandomState(r)
        nin=int(round(n*(1-eps))); nout=n-nin
        Xin=rng.randn(nin,3)
        madin=np.median(np.linalg.norm(Xin-np.median(Xin,0),axis=1))+1e-9
        Xin=Xin/madin
        Xout=rng.randn(nout,3)*0.15+np.array([s,0,0])
        X=np.vstack([Xin,Xout]); w=np.ones(n); w[nin:]=rho
        B.append(np.linalg.norm(op(X,w,beta=beta,**kw)))
    return float(np.mean(B)),float(np.std(B))
if __name__=="__main__":
    rho=4.0; OUT={}; worst0=worst1=0
    print("s : gwgm  cgm(core-gated median)")
    for eps in [0.35,0.40,0.45]:
        print(f"--- eps={eps} ---"); rows=[]
        for s in [0.5,1,1.5,2,2.5,3,3.5,4,5,6,8]:
            b0,d0=run(gwgm,eps,s,rho); b1,d1=run(cgm,eps,s,rho)
            rows.append((s,b0,d0,b1,d1)); print(f"   {s:<4} {b0:.3f}  {b1:.3f}")
            worst0=max(worst0,b0); worst1=max(worst1,b1)
        OUT[f"eps{eps}"]=rows
    bc0,_=run(gwgm,0.0,0.0,1.0); bc1,_=run(cgm,0.0,0.0,1.0)
    print(f"CLEAN gwgm={bc0:.4f} cgm={bc1:.4f}")
    print(f"WORST-CASE bias  gwgm={worst0:.3f}  cgm={worst1:.3f}")
    OUT["clean"]=dict(gwgm=bc0,cgm=bc1); OUT["worst"]=dict(gwgm=worst0,cgm=worst1)
    json.dump(OUT,open("results/method_v5.json","w"),indent=2)
