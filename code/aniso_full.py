import numpy as np, json
rng_seed=0
def geomedian(X,w,iters=200,eps=1e-9):
    if w is None: w=np.ones(len(X))
    y=np.median(X,0)
    for _ in range(iters):
        d=np.linalg.norm(X-y,axis=1); d=np.maximum(d,eps); wd=w/d
        yn=(X*wd[:,None]).sum(0)/wd.sum()
        if np.linalg.norm(yn-y)<eps: y=yn; break
        y=yn
    return y
def coord_median(X): return np.median(X,axis=0)
def gate(X,w,beta=3.0):
    med0=geomedian(X,None); dist=np.linalg.norm(X-med0,axis=1)
    mad=np.median(np.abs(dist-np.median(dist)))+1e-9
    return w*np.exp(-beta*dist/(mad*1.4826))
def gwgm_euc(X,w,beta=3.0):  # gate + Euclidean geometric median
    return geomedian(X,gate(X,w,beta))
# hyperbolic gated geometric median: map to Poincare ball (curvature c), geodesic Weiszfeld, map back
def _c_ops(c):
    sq=np.sqrt(c)
    def e0(v):
        n=np.clip(np.linalg.norm(v,axis=-1,keepdims=True),1e-9,None); return np.tanh(sq*n)*v/(sq*n)
    def l0(y):
        n=np.clip(np.linalg.norm(y,axis=-1,keepdims=True),1e-9,1-1e-6); return np.arctanh(sq*n)*y/(sq*n)
    def madd(x,y):
        xy=(x*y).sum(-1,keepdims=True); xx=(x*x).sum(-1,keepdims=True); yy=(y*y).sum(-1,keepdims=True)
        num=(1+2*c*xy+c*yy)*x+(1-c*xx)*y; den=1+2*c*xy+c*c*xx*yy; return num/np.maximum(den,1e-9)
    def pd(a,b):
        d=madd(-a,b); n=np.minimum(np.linalg.norm(d,axis=-1),1-1e-9); return (2/sq)*np.arctanh(sq*n)
    return e0,l0,madd,pd
def _logmap_batch(x,Z,c,sq,madd):
    a=madd(-x[None,:]*np.ones_like(Z),Z); n=np.clip(np.linalg.norm(a,axis=1),1e-12,1-1e-9); lam=2/(1-c*(x*x).sum())
    arg=np.minimum(sq*n,1-1e-9); return (2/(sq*lam))*(np.arctanh(arg)/n)[:,None]*a
def gwgm_hyp(X,w,c=1.0,sc=0.3,beta=3.0,iters=200,eps=1e-9):
    g=gate(X,w,beta); sq=np.sqrt(c); e0,l0,madd,pd=_c_ops(c); Y=e0(sc*X)
    y=e0(sc*np.median(X,0)[None,:])[0]
    for _ in range(iters):
        d=np.maximum(pd(y[None,:],Y),eps); wd=g/d
        lg=_logmap_batch(y,Y,c,sq,madd)
        step=(wd[:,None]*lg).sum(0)/wd.sum(); yn=_expmap(y,step,c,sq,madd)
        if np.linalg.norm(yn-y)<eps: y=yn; break
        y=yn
    return l0(y[None,:])[0]/sc
def _logmap(x,z,c,sq,madd):
    a=madd(-x,z); n=np.maximum(min(np.linalg.norm(a),1-1e-9),1e-12); lam=2/(1-c*(x*x).sum())
    return (2/(sq*lam))*np.arctanh(sq*n)*a/n
def _expmap(x,v,c,sq,madd):
    n=max(np.linalg.norm(v),1e-12); lam=2/(1-c*(x*x).sum())
    return madd(x, np.tanh(sq*lam*n/2)*v/(sq*n))
def huber(X,w,delta=1.0,it=100):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; cc=np.where(d<=delta,1.0,delta/d); ww=w*cc
        nm=(ww[:,None]*X).sum(0)/ww.sum()
        if np.linalg.norm(nm-m)<1e-9: break
        m=nm
    return m
def tukey(X,w,cc=4.685,it=100):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1); s=np.median(d)+1e-9; u=d/(cc*s)
        bw=np.where(u<1,(1-u**2)**2,0.0); ww=w*bw
        if ww.sum()<=0: break
        nm=(ww[:,None]*X).sum(0)/ww.sum()
        if np.linalg.norm(nm-m)<1e-9: break
        m=nm
    return m
def make_cov(rho,sigma,u=np.array([0.,0.,1.])): return sigma**2*((1-rho)*np.eye(3)+rho*np.outer(u,u))
def run(rho,p_out=0.4,n_in=600,n_out=400,trials=500,seed=0,sigma=0.15,oscale=6.0):
    rng=np.random.default_rng(seed)
    methods=['coord','geo','gate_euc','gate_hyp_c1','gate_hyp_c05','huber','tukey']
    errs={k:[] for k in methods}
    Sig=make_cov(rho,sigma); L=np.linalg.cholesky(Sig+1e-12*np.eye(3))
    for t in range(trials):
        th=np.zeros(3); Xin=(rng.standard_normal((n_in,3))@L.T)+th; w_in=rng.uniform(0.5,1.0,n_in)
        Xout=th+oscale*sigma*rng.standard_normal((n_out,3)); w_out=rng.uniform(2.0,5.0,n_out)
        X=np.vstack([Xin,Xout]); w=np.concatenate([w_in,w_out])
        errs['coord'].append(np.linalg.norm(coord_median(X)-th))
        errs['geo'].append(np.linalg.norm(geomedian(X,w)-th))
        errs['gate_euc'].append(np.linalg.norm(gwgm_euc(X,w)-th))
        errs['gate_hyp_c1'].append(np.linalg.norm(gwgm_hyp(X,w,c=1.0)-th))
        errs['gate_hyp_c05'].append(np.linalg.norm(gwgm_hyp(X,w,c=0.5)-th))
        errs['huber'].append(np.linalg.norm(huber(X,w)-th))
        errs['tukey'].append(np.linalg.norm(tukey(X,w)-th))
    return {k:float(np.median(v)) for k,v in errs.items()}
if __name__=='__main__':
    out={}
    for rho in [0.0,0.3,0.6,0.9]:
        r=run(rho); out['rho_%.1f'%rho]=r
        base=r['coord']
        print('rho=%.1f'%rho,{k:round(r[k],4) for k in r},'| gate_euc vs coord %+.1f%%'%(100*(base-r['gate_euc'])/base),'| gate_hyp_c1 vs coord %+.1f%%'%(100*(base-r['gate_hyp_c1'])/base),'| gate_hyp_c1 vs tukey %+.1f%%'%(100*(r['tukey']-r['gate_hyp_c1'])/r['tukey']))
    json.dump(out,open('results/aniso_full.json','w'),indent=2); print('SAVED results/aniso_full.json')
