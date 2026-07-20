import numpy as np, json
# reuse geometry from breakdown_synth
import importlib.util
spec=importlib.util.spec_from_file_location("bs","code/breakdown_synth.py")
# instead just redefine minimal ops here to be self-contained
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
def agree_sfa(P,ww,c,s,beta):
    med=geomed(P,ww,c); dd=dist(med[None,:],P,c); mad=np.median(np.abs(dd-np.median(dd)))+1e-9
    g=ww*np.exp(-beta*dd/mad); order=np.argsort(-g); cs=np.cumsum(g[order]); keep=order[cs<=s*g.sum()]
    if len(keep)==0: keep=order[:1]
    return frechet(P[keep],g[keep],c)
# GAP SWEEP: fix eps=0.3, sweep outlier gap Delta (in units of sigma) from 0.5 to 10; measure error
c=1.0; sigma=0.15; N=1000; s=0.15; eps=0.3
for beta in [2.0,4.0,8.0]:
    print("--- beta=%.1f ---"%beta,flush=True)
    for gap in [0.5,1.0,1.5,2.0,3.0,4.0,6.0,8.0,10.0]:
        errs=[]
        for t in range(10):
            rng=np.random.RandomState(int(gap*100)+t*7+int(beta*1000))
            v=rng.randn(N,3)*sigma; P=expmap0(v,c); ww=np.ones(N)
            truth=frechet(P,ww,c); k=int(eps*N)
            d2=rng.randn(k,3); d2/=np.linalg.norm(d2,axis=1,keepdims=True)
            P[:k]=expmap0(d2*(gap*sigma),c); ww[:k]=1.0
            m=agree_sfa(P,ww,c,s,beta); errs.append(dist(m[None,:],truth[None,:],c)[0])
        print("  gap=%.1f*sig  err=%.4f  pred_gate=exp(-b*gap*sig/MAD)~%.4f"%(gap,np.median(errs),np.exp(-beta*gap)),flush=True)
print("DONE",flush=True)
