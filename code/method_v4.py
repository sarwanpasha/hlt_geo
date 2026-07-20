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
# --- NOVEL v4: MODE-SEEKING gate. Break BOTH captures:
#  Anchor: seed at the point of MAX local density (center of the core ball),
#  then run a few mean-shift-like unweighted geo-median steps restricted to the
#  core-radius neighborhood. This locks onto the DENSEST majority mode; a coherent
#  ghost of mass<1/2 is a strictly smaller mode -> not selected.
#  Scale: core-ball radius (confidence-agnostic, inflation-immune).
#  Final: exp gate about the mode-anchor with core-radius bandwidth; weighted geomedian.
def densest_point(X,r):
    idx=np.random.RandomState(1).choice(len(X),min(len(X),100),replace=False)
    cnt=[np.sum(np.linalg.norm(X-X[j],axis=1)<=r) for j in idx]
    return X[idx[int(np.argmax(cnt))]]
def mgwgm(X,w,beta=4.0,frac=0.5,iters=3):
    r=coreradius(X,frac)
    a=densest_point(X,r)
    for _ in range(iters):
        dist=np.linalg.norm(X-a,axis=1)
        core=dist<=1.5*r
        if core.sum()<4: core=dist<=np.quantile(dist,0.5)
        a=wgeomedian(X[core],np.ones(core.sum()))
    dist=np.linalg.norm(X-a,axis=1)
    wg=w*np.exp(-beta*dist/r)
    if wg.sum()<=0: wg=np.exp(-beta*dist/r)+1e-9
    return wgeomedian(X,wg)
def run(op,eps,s,rho,beta=4.0,n=600,reps=12,**kw):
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
    rho=4.0; OUT={}
    print("s : gwgm  mgwgm(mode-seek)")
    worst0=worst1=0
    for eps in [0.35,0.40,0.45]:
        print(f"--- eps={eps} ---")
        rows=[]
        for s in [0.5,1,1.5,2,2.5,3,3.5,4,5,6,8]:
            b0,_=run(gwgm,eps,s,rho); b1,_=run(mgwgm,eps,s,rho)
            rows.append((s,b0,b1)); print(f"   {s:<4} {b0:.3f}  {b1:.3f}")
            worst0=max(worst0,b0); worst1=max(worst1,b1)
        OUT[f"eps{eps}"]=rows
    bc0,_=run(gwgm,0.0,0.0,1.0); bc1,_=run(mgwgm,0.0,0.0,1.0)
    print(f"CLEAN gwgm={bc0:.4f} mgwgm={bc1:.4f}")
    print(f"WORST-CASE bias  gwgm={worst0:.3f}  mgwgm={worst1:.3f}")
    OUT["clean"]=dict(gwgm=bc0,mgwgm=bc1); OUT["worst"]=dict(gwgm=worst0,mgwgm=worst1)
    json.dump(OUT,open("results/method_v4.json","w"),indent=2)
