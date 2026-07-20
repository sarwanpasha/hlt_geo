import numpy as np, json
def wgeomedian(X,w,it=300):
    m=np.average(X,axis=0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-12; wt=w/d
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-11: m=nm; break
        m=nm
    return m
# ---- baseline deployed operator ----
def gwgm(X,w,beta=4.0):
    a=wgeomedian(X,np.ones(len(X)))
    dist=np.linalg.norm(X-a,axis=1); mad=np.median(dist)+1e-9
    wg=w*np.exp(-beta*dist/mad)
    if wg.sum()<=0: wg=np.exp(-beta*dist/mad)+1e-9
    return wgeomedian(X,wg)
# ---- NOVEL: breakdown-immune CORE scale + self-consistent re-anchoring ----
# Idea: the MAD about the anchor is inflated by a coherent ghost near breakdown,
# widening the gate (feedback loop). Fix: (1) estimate scale from the TIGHTEST
# HALF of residuals (the q-quantile core, q<1/2) which a distant ghost of mass
# eps<1/2 CANNOT enter -> scale immune to inflation; (2) iterate anchor->gate->
# re-anchor a few times so the gate locks onto the inlier core.
def cgwgm(X,w,beta=4.0,q=0.4,iters=3):
    a=wgeomedian(X,np.ones(len(X)))
    for _ in range(iters):
        dist=np.linalg.norm(X-a,axis=1)
        # core scale: quantile q of residuals (q<1/2 => excludes ghost of mass<1/2)
        s_core=np.quantile(dist,q)+1e-9
        wg=w*np.exp(-beta*dist/s_core)
        if wg.sum()<=0: wg=np.exp(-beta*dist/s_core)+1e-9
        a=wgeomedian(X,wg)
    return a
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
    print("HAZARD BAND: baseline gwgm vs NOVEL cgwgm (core-scale, self-consistent)")
    for eps in [0.35,0.40,0.45]:
        print(f"--- eps={eps} ---   s : gwgm  cgwgm")
        rows=[]
        for s in [0.5,1,1.5,2,2.5,3,3.5,4,5,6,8]:
            b0,s0=run(gwgm,eps,s,rho); b1,s1=run(cgwgm,eps,s,rho)
            rows.append((s,b0,b1)); print(f"   {s:<4} {b0:.3f}  {b1:.3f}")
        OUT[f"eps{eps}"]=rows
    # clean-data efficiency (no outliers): both should match the plain estimator
    print("CLEAN (eps=0): gwgm vs cgwgm  (efficiency)")
    bc0,_=run(gwgm,0.0,0.0,1.0); bc1,_=run(cgwgm,0.0,0.0,1.0)
    print(f"   gwgm={bc0:.4f}  cgwgm={bc1:.4f}")
    OUT["clean"]=dict(gwgm=bc0,cgwgm=bc1)
    json.dump(OUT,open("results/method_v2.json","w"),indent=2)
