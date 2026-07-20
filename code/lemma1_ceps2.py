import numpy as np
def wgeomedian(X,w,iters=400):
    m=(w[:,None]*X).sum(0)/w.sum()
    for _ in range(iters):
        d=np.linalg.norm(X-m,axis=1)+1e-12; wt=w/d
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-12: m=nm;break
        m=nm
    return m
# Match RUN34 setup: eps, rho=4, cluster at separation s (MAD units), spread 0.15.
# Measure MAD(s) and fit slope c(eps) = d MAD / d s in the linear regime.
n=6000
def madslope(eps,rho=4.0):
    ss=np.array([2,3,4,5,6,8,10.0]); mads=[]
    for s in ss:
        rng=np.random.RandomState(0)
        nin=int(round(n*(1-eps))); nout=n-nin
        Xin=rng.randn(nin,3); madin=np.median(np.linalg.norm(Xin-np.median(Xin,0),axis=1))+1e-9
        Xin=Xin/madin
        dirn=np.array([1.,0,0]); Xout=rng.randn(nout,3)*0.15+s*dirn
        X=np.vstack([Xin,Xout])
        a=wgeomedian(X,np.ones(n))
        dist=np.linalg.norm(X-a,axis=1); mad=np.median(dist)
        mads.append(mad)
    mads=np.array(mads)
    A=np.vstack([ss,np.ones(len(ss))]).T
    slope,intc=np.linalg.lstsq(A,mads,rcond=None)[0]
    return slope,intc,mads[0],mads[-1]
print("eps  c=slope(MAD~s)  intercept  MAD(s=2)->MAD(s=10)   closed-form (2eps-1/2)+ ")
for eps in [0.20,0.30,0.35,0.40,0.45,0.48,0.49]:
    sl,ic,m0,m1=madslope(eps)
    cf=max(2*eps-0.5,0.0)
    print(f"{eps:.2f}   {sl:.3f}          {ic:.3f}     {m0:.3f}->{m1:.3f}        {cf:.3f}")
