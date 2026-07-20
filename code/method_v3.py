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
# --- NOVEL v3: DEPTH-DECOUPLED gate. The failure is that a coherent ghost near
# breakdown displaces the anchor AND inflates MAD. Decouple the two roles:
#  (1) location anchor a = plain unweighted geo-median (1/2 breakdown, confidence-agnostic)
#  (2) scale from a HALFSAMPLE that is CONFIDENCE-AGNOSTIC and coherent-robust:
#      s_hat = smallest radius r s.t. a ball of radius r around SOME data point
#      contains > 1/2 of the (unweighted) points -> the inlier core radius.
#      A coherent ghost of mass eps<1/2 cannot form this majority ball, so s_hat
#      tracks the inlier scale REGARDLESS of ghost separation (no inflation).
#  (3) gate about a with bandwidth s_hat; weighted geo-median.
def coreradius(X,frac=0.5):
    # min radius r such that some point has >frac*N neighbors within r
    N=len(X); k=int(np.ceil(frac*N))
    # subsample anchors for speed
    idx=np.random.RandomState(0).choice(N,min(N,120),replace=False)
    best=np.inf
    for j in idx:
        d=np.sort(np.linalg.norm(X-X[j],axis=1))
        best=min(best,d[k-1])
    return best+1e-9
def dgwgm(X,w,beta=4.0,frac=0.5):
    a=wgeomedian(X,np.ones(len(X)))
    r=coreradius(X,frac)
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
    print("s : gwgm  dgwgm(core-ball)")
    for eps in [0.35,0.40,0.45]:
        print(f"--- eps={eps} ---")
        rows=[]
        for s in [0.5,1,1.5,2,2.5,3,3.5,4,5,6,8]:
            b0,_=run(gwgm,eps,s,rho); b1,_=run(dgwgm,eps,s,rho)
            rows.append((s,b0,b1)); print(f"   {s:<4} {b0:.3f}  {b1:.3f}")
        OUT[f"eps{eps}"]=rows
    bc0,_=run(gwgm,0.0,0.0,1.0); bc1,_=run(dgwgm,0.0,0.0,1.0)
    print(f"CLEAN gwgm={bc0:.4f} dgwgm={bc1:.4f}")
    OUT["clean"]=dict(gwgm=bc0,dgwgm=bc1)
    json.dump(OUT,open("results/method_v3.json","w"),indent=2)
