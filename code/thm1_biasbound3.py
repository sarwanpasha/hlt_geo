import numpy as np
rng=np.random.default_rng(0)
def wgm(pts,w,iters=500):
    x=(w[:,None]*pts).sum(0)/w.sum()
    for _ in range(iters):
        dd=np.linalg.norm(pts-x,axis=1); dd=np.maximum(dd,1e-9)
        wd=w/dd; xn=(wd[:,None]*pts).sum(0)/wd.sum()
        if np.linalg.norm(xn-x)<1e-13: x=xn;break
        x=xn
    return x
# Test several candidate CLOSED-FORM valid-everywhere bounds against realized p:
#  A) d * min(2p,1)              (linear ceiling)
#  B) d * p/(1-p)                (self-normalized, ->d as p->1, finite all p<1)
#  C) d * min(p/(1-2p),1) w/ cap (resistance form capped at d)
N=8000; tau=1.0
tot=0; vA=vB=vC=0
maxratio_A=0
for e in [0.30,0.35,0.40,0.45,0.48]:
  for rho in [2.0,3.0,4.0]:
    for beta in [3.0,4.0,6.0]:
      a=1.0
      for d in np.linspace(0.3,16,50):
        nb=int(N*(1-e)); nc=N-nb
        bulk=rng.normal(0,tau,size=(nb,2))
        clus=np.tile(np.array([[d,0.0]]),(nc,1))
        pts=np.vstack([bulk,clus])
        anch=wgm(pts,np.ones(len(pts)))
        res=np.linalg.norm(pts-anch,axis=1); s=max(1.4826*np.median(res),1e-6)
        w=np.ones(len(pts)); w[nb:]=rho
        gt=w*np.exp(-beta*np.maximum(np.linalg.norm(pts-anch,axis=1)-a,0)/s)
        p=gt[nb:].sum()/gt.sum()
        b=np.linalg.norm(wgm(pts,gt))
        A=d*min(2*p,1.0)
        B=d*(p/(1-p)) if p<1 else d
        C=min(d, d*p/(1-2*p)) if p<0.5 else d
        tot+=1
        if b>A+1e-3: vA+=1
        if b>B+1e-3: vB+=1
        if b>C+1e-3: vC+=1
        if A>0: maxratio_A=max(maxratio_A, b/max(A,1e-9))
print(f"total configs={tot}")
print(f"violations: A=d*min(2p,1): {vA}  |  B=d*p/(1-p): {vB}  |  C=capped resistance: {vC}")
print(f"max tightness ratio b/A (<=1 means A valid & how tight): {maxratio_A:.3f}")
