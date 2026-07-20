import numpy as np
rng=np.random.default_rng(1)
def wgm(pts,w,iters=500):
    x=(w[:,None]*pts).sum(0)/w.sum()
    for _ in range(iters):
        dd=np.linalg.norm(pts-x,axis=1); dd=np.maximum(dd,1e-9)
        wd=w/dd; xn=(wd[:,None]*pts).sum(0)/wd.sum()
        if np.linalg.norm(xn-x)<1e-13: x=xn;break
        x=xn
    return x
# Measure c(eps) = slope of median-residual s vs (d - a(d)) in the linear-growth regime.
# Also derive closed-form candidate: for eps<1/2 the pooled-residual median sits at the
# (1/2)/(1-eps) upper quantile of INLIER residuals once anchor drift saturates; but the
# dominant linear term comes from anchor a(d). Candidate: c(eps) = (2*eps-1/2)_+ /(1-eps)?
# We FIT instead and compare to closed forms.
N=8000; tau=0.30   # tight inlier spread in MAD-ish units
def measure(e):
    ds=np.linspace(2,14,40); S=[];DA=[]
    for d in ds:
        nb=int(N*(1-e)); nc=N-nb
        bulk=rng.normal(0,tau,size=(nb,2))
        clus=np.tile(np.array([[d,0.0]]),(nc,1))+rng.normal(0,0.05,size=(nc,2))
        pts=np.vstack([bulk,clus])
        m0=wgm(pts,np.ones(len(pts)))
        a=np.linalg.norm(m0)          # anchor displacement from mu=0
        res=np.linalg.norm(pts-m0,axis=1)
        s=np.median(res)              # median residual (un-normalized here)
        S.append(s); DA.append(d-a)
    S=np.array(S);DA=np.array(DA)
    # linear fit s ~ slope*(d-a) in the growth region (DA large)
    msk=DA>DA.max()*0.4
    A=np.vstack([DA[msk],np.ones(msk.sum())]).T
    slope,intc=np.linalg.lstsq(A,S[msk],rcond=None)[0]
    return slope,intc
print("eps   c_measured(slope)   candidates: (2e-.5)+/(1-e) | e/(1-e) | (2e-1)+")
for e in [0.20,0.30,0.35,0.40,0.45,0.48]:
    sl,ic=measure(e)
    c1=max(2*e-0.5,0)/(1-e); c2=e/(1-e); c3=max(2*e-1,0)
    print(f"{e:.2f}   {sl:.3f}            {c1:.3f}   {c2:.3f}   {c3:.3f}")
