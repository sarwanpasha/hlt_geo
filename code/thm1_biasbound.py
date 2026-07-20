import numpy as np

# Weighted geometric median of a 2-component config on the line (WLOG radial):
#   bulk mass wb=1-e at 0 ; cluster mass wc=e at distance d.
# Weighted GM x* minimizes wb*|x| + wc*|x-d|  (1D exact) -> classic weighted median.
# On the LINE the weighted median is: 0 if wb>wc (e<1/2), d if wc>wb (e>1/2), interval if tie.
# But the GATE makes e -> e_eff(d), and the CLUSTER weight depends on gate. We want the
# geometric-median bias of the AGGREGATE with the gated effective mass e_eff.
#
# Universal fact we must certify: for a two-point-mass config with masses (1-p) at 0 and p at d,
# the geometric median in R^n has ||x*-0|| bounded, and equals:
#   0                if p<1/2   (bias 0 in this pure-2-mass idealization)
#   d                if p>1/2
# The paper's non-trivial bias comes from a SPREAD bulk (radius tau) not a point mass.
# Model bulk as uniform ball radius tau ~ O(tau), cluster point mass p=e_eff at d.
# Then bias b(d) solves the GM stationary condition. We compute it numerically in R^2
# by Weiszfeld on a sampled bulk + cluster, and compare to candidate closed forms.

rng=np.random.default_rng(0)
def wgm(pts,w,iters=300):
    x=(w[:,None]*pts).sum(0)/w.sum()
    for _ in range(iters):
        d=np.linalg.norm(pts-x,axis=1); d=np.maximum(d,1e-9)
        wd=w/d
        xn=(wd[:,None]*pts).sum(0)/wd.sum()
        if np.linalg.norm(xn-x)<1e-12: x=xn;break
        x=xn
    return x

def eeff(d,e,rho,beta,a,s):
    # gated effective cluster mass fraction, s=scale at this d
    num=rho*e*np.exp(-beta*(d-a)/s)
    return num/(num+(1-e))

# candidate closed forms for bias given e_eff=p at distance d:
def bias_old(d,p):      # current paper bound (vacuous at p>=1/2)
    return d*p/(1-2*p) if p<0.5 else np.inf
def bias_new(d,p):      # proposed universal bound: min(d*p/|1-2p|, d) capped, valid all p
    if abs(1-2*p)<1e-6: return d
    return min(d, d*p/abs(1-2*p)) if p<0.5 else d  # >=1/2 -> capture, bias->d

# Empirical worst-case bias of gated aggregate over a grid of separations
N=4000; tau=1.0
for e in [0.35,0.40,0.45,0.48]:
    rho=3.0; beta=4.0; a=1.0
    ds=np.linspace(0.2,12,60); worst=0; dstar=0; p_at=0
    rows=[]
    for d in ds:
        # bulk: gaussian radius tau at origin
        nb=int(N*(1-e)); nc=N-nb
        bulk=rng.normal(0,tau,size=(nb,2))
        clus=np.array([[d,0.0]])*np.ones((nc,1))
        pts=np.vstack([bulk,clus]); 
        # MAD-scale from unweighted GM anchor (this is the INFLATED scale)
        anch=wgm(pts,np.ones(len(pts)))
        res=np.linalg.norm(pts-anch,axis=1); s=1.4826*np.median(res); s=max(s,1e-6)
        w=np.ones(len(pts)); w[nb:]=rho
        gt=w*np.exp(-beta*np.maximum(np.linalg.norm(pts-anch,axis=1)-a,0)/s)
        xhat=wgm(pts,gt)
        b=np.linalg.norm(xhat)   # mu=0
        p=eeff(d,e,rho,beta,a,s)
        rows.append((d,b,p,s))
        if b>worst: worst=b;dstar=d;p_at=p
    print(f"e={e}: worst bias={worst:.3f} at d*={dstar:.2f}, e_eff there={p_at:.3f}")
    # check bound validity on a few points
    viol_old=0;viol_new=0
    for d,b,p,s in rows:
        if b>bias_old(d,p)+1e-6: viol_old+=1
        if b>bias_new(d,p)+1e-6: viol_new+=1
    print(f"   bound violations: old(vacuous form)={viol_old}/{len(rows)}, new(universal)={viol_new}/{len(rows)}")
