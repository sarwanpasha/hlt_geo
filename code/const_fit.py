import numpy as np
def mobius_add(x,y,c):
    x2=(x*x).sum(-1,keepdims=True); y2=(y*y).sum(-1,keepdims=True); xy=(x*y).sum(-1,keepdims=True)
    num=(1+2*c*xy+c*y2)*x+(1-c*x2)*y; den=1+2*c*xy+c*c*x2*y2
    return num/np.maximum(den,1e-15)
def expmap0(v,c):
    vn=np.linalg.norm(v,axis=-1,keepdims=True); vn=np.maximum(vn,1e-15); return (np.tanh(np.sqrt(c)*vn)/(np.sqrt(c)*vn))*v
def logmap0(y,c):
    yn=np.linalg.norm(y,axis=-1,keepdims=True); yn=np.maximum(yn,1e-15); return (np.arctanh(np.minimum(np.sqrt(c)*yn,1-1e-7))/(np.sqrt(c)*yn))*y
def dist(x,y,c):
    diff=mobius_add(-x,y,c); dn=np.linalg.norm(diff,axis=-1); return (2/np.sqrt(c))*np.arctanh(np.minimum(np.sqrt(c)*dn,1-1e-9))
def frechet(P,ww,c,it=100):
    m=np.zeros(P.shape[-1])
    for _ in range(it):
        lg=logmap0(mobius_add(-m,P,c),c); m=mobius_add(m,expmap0((ww[:,None]*lg).sum(0)/ww.sum(),c),c)
    return m
def geomed(P,ww,c,it=100):
    m=frechet(P,ww,c,5)
    for _ in range(it):
        dd=np.maximum(dist(m[None,:],P,c),1e-6); w2=ww/dd
        lg=logmap0(mobius_add(-m,P,c),c); m=mobius_add(m,expmap0((w2[:,None]*lg).sum(0)/w2.sum(),c),c)
    return m
def agree(P,ww,c,s,beta):
    med=geomed(P,ww,c); dd=dist(med[None,:],P,c); mad=np.median(np.abs(dd-np.median(dd)))+1e-9
    g=ww*np.exp(-beta*dd/mad); order=np.argsort(-g); cs=np.cumsum(g[order]); keep=order[cs<=s*g.sum()]
    if len(keep)==0: keep=order[:1]
    return frechet(P[keep],g[keep],c)
# Test: at eps=0 (no outliers), error floor = clean statistical error. Measure its
# dependence on sigma and c. Theorem says overall constant K(c,sigma)<=2cosh(sqrt(c)*O(sigma)).
# For clean data AGREE-SFA err should ~ statistical error of a subsample mean ~ sigma/sqrt(kept).
# Key curvature test: hold sigma fixed, vary c; does err inflate ~cosh(sqrt(c)*sigma)?
N=1000; beta=4.0; s=0.15
print("=== CLEAN floor vs sigma (c=1) ===",flush=True)
for sigma in [0.05,0.1,0.15,0.2,0.3,0.4]:
    e=[]
    for t in range(12):
        rng=np.random.RandomState(t*3+int(sigma*100))
        P=expmap0(rng.randn(N,3)*sigma,1.0); ww=np.ones(N); truth=frechet(P,ww,1.0)
        e.append(dist(agree(P,ww,1.0,s,beta)[None,:],truth[None,:],1.0)[0])
    em=np.median(e)
    print("  sigma=%.2f  err=%.5f  err/sigma=%.4f"%(sigma,em,em/sigma),flush=True)
print("=== CURVATURE test: sigma=0.2 fixed, vary c; err vs 2cosh(sqrt(c)*sigma) ===",flush=True)
sigma=0.2
for c in [0.25,0.5,1.0,2.0,4.0,8.0]:
    e=[]
    for t in range(12):
        rng=np.random.RandomState(t*5+int(c*10))
        P=expmap0(rng.randn(N,3)*sigma,c); ww=np.ones(N); truth=frechet(P,ww,c)
        # add 30% gross outliers at gap 6sigma to include the K factor in the residual
        k=int(0.3*N); d2=rng.randn(k,3); d2/=np.linalg.norm(d2,axis=1,keepdims=True)
        P[:k]=expmap0(d2*(6*sigma),c); ww[:k]=1.0
        e.append(dist(agree(P,ww,c,s,beta)[None,:],truth[None,:],c)[0])
    em=np.median(e); pred=2*np.cosh(np.sqrt(c)*sigma)
    print("  c=%.2f  err=%.5f  err/sigma=%.4f  2cosh(sqrt(c)*sig)=%.4f"%(c,em,em/sigma,pred),flush=True)
print("DONE",flush=True)
