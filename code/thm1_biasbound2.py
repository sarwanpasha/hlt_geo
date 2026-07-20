import numpy as np
rng=np.random.default_rng(0)
def wgm(pts,w,iters=400):
    x=(w[:,None]*pts).sum(0)/w.sum()
    for _ in range(iters):
        dd=np.linalg.norm(pts-x,axis=1); dd=np.maximum(dd,1e-9)
        wd=w/dd; xn=(wd[:,None]*pts).sum(0)/wd.sum()
        if np.linalg.norm(xn-x)<1e-13: x=xn;break
        x=xn
    return x
# REALIZED effective cluster mass = (gate weight on cluster)/(total gate weight)
N=6000; tau=1.0
print("Universal bound test: b(d) <= d*p/(1-2p) if realized p<1/2, else b(d)<=d (convex hull).")
print("Combined valid-everywhere bound: B(d)=min(d, d*p/(1-2p)) for p<1/2 ; B(d)=d for p>=1/2.")
for e in [0.35,0.40,0.45,0.48]:
    rho=3.0; beta=4.0; a=1.0
    ds=np.linspace(0.2,14,80); worst=0;dstar=0;prealized=0
    viol=0; rows=[]
    for d in ds:
        nb=int(N*(1-e)); nc=N-nb
        bulk=rng.normal(0,tau,size=(nb,2))
        clus=np.tile(np.array([[d,0.0]]),(nc,1))
        pts=np.vstack([bulk,clus])
        anch=wgm(pts,np.ones(len(pts)))
        res=np.linalg.norm(pts-anch,axis=1); s=max(1.4826*np.median(res),1e-6)
        w=np.ones(len(pts)); w[nb:]=rho
        gt=w*np.exp(-beta*np.maximum(np.linalg.norm(pts-anch,axis=1)-a,0)/s)
        p=gt[nb:].sum()/gt.sum()          # REALIZED effective cluster mass fraction
        xhat=wgm(pts,gt); b=np.linalg.norm(xhat)
        # combined universal bound:
        if p<0.5: B=min(d, d*p/(1-2*p))
        else: B=d
        if b>B+1e-3: viol+=1
        rows.append((d,b,p,B))
        if b>worst: worst=b;dstar=d;prealized=p
    print(f"e={e}: worst bias={worst:.3f} at d*={dstar:.2f}; realized p there={prealized:.3f}; "
          f"combined-bound violations={viol}/{len(rows)}")
