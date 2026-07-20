import numpy as np, json
def wgeomedian(X,w,it=200):
    m=np.average(X,axis=0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-12; wt=w/d
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-10: m=nm; break
        m=nm
    return m
def gwgm(X,w,beta):
    a=wgeomedian(X,np.ones(len(X)))
    dist=np.linalg.norm(X-a,axis=1); mad=np.median(dist)+1e-9
    wg=w*np.exp(-beta*dist/mad)
    if wg.sum()<=0: wg=np.exp(-beta*dist/mad)+1e-9
    return wgeomedian(X,wg)
def run(eps,s,rho,beta,n=400,reps=10):
    B=[]
    for r in range(reps):
        rng=np.random.RandomState(r); nin=int(round(n*(1-eps))); nout=n-nin
        Xin=rng.randn(nin,3); madin=np.median(np.linalg.norm(Xin-np.median(Xin,0),axis=1))+1e-9
        Xin=Xin/madin; Xout=rng.randn(nout,3)*0.15+np.array([s,0,0])
        X=np.vstack([Xin,Xout]); w=np.ones(n); w[nin:]=rho
        B.append(np.linalg.norm(gwgm(X,w,beta)))
    return float(np.mean(B))
if __name__=="__main__":
    out=[]
    print("beta  clean_eff  peak_bias(eps.45)  far_bias(s8)")
    for beta in [1,2,3,4,6,8]:
        clean=run(0.0,0.0,1.0,beta)
        # peak over separation at eps=.45
        peak=max(run(0.45,s,4.0,beta) for s in [1.5,2,2.5,3,3.5])
        far=run(0.45,8.0,4.0,beta)
        out.append(dict(beta=beta,clean=clean,peak=peak,far=far))
        print(f"{beta:<5} {clean:.4f}     {peak:.3f}            {far:.3f}")
    json.dump(out,open("results/beta_sens.json","w"),indent=2)
