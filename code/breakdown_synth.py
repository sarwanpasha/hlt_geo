import numpy as np, json
np.random.seed(0)
# ---- Poincare ball (curvature -c, c>0) operations at/near origin ----
def mobius_add(x,y,c):
    x2=(x*x).sum(-1,keepdims=True); y2=(y*y).sum(-1,keepdims=True); xy=(x*y).sum(-1,keepdims=True)
    num=(1+2*c*xy+c*y2)*x+(1-c*x2)*y; den=1+2*c*xy+c*c*x2*y2
    return num/np.maximum(den,1e-15)
def expmap0(v,c):
    vn=np.linalg.norm(v,axis=-1,keepdims=True); vn=np.maximum(vn,1e-15); sc=np.tanh(np.sqrt(c)*vn)/(np.sqrt(c)*vn)
    return sc*v
def logmap0(y,c):
    yn=np.linalg.norm(y,axis=-1,keepdims=True); yn=np.maximum(yn,1e-15); sc=np.arctanh(np.minimum(np.sqrt(c)*yn,1-1e-7))/(np.sqrt(c)*yn)
    return sc*y
def dist(x,y,c):
    diff=mobius_add(-x,y,c); dn=np.linalg.norm(diff,axis=-1); return (2/np.sqrt(c))*np.arctanh(np.minimum(np.sqrt(c)*dn,1-1e-9))
def frechet(P,ww,c,iters=100):
    m=np.zeros(P.shape[-1])
    for _ in range(iters):
        lg=logmap0(mobius_add(-m,P,c),c); m=mobius_add(m,expmap0((ww[:,None]*lg).sum(0)/ww.sum(),c),c)
    return m
def geomed(P,ww,c,iters=100):
    m=frechet(P,ww,c,5)
    for _ in range(iters):
        dd=np.maximum(dist(m[None,:],P,c),1e-6); w2=ww/dd
        lg=logmap0(mobius_add(-m,P,c),c); m=mobius_add(m,expmap0((w2[:,None]*lg).sum(0)/w2.sum(),c),c)
    return m
def agree_sfa(P,ww,c,s,beta):
    med=geomed(P,ww,c); dd=dist(med[None,:],P,c)
    mad=np.median(np.abs(dd-np.median(dd)))+1e-9
    g=ww*np.exp(-beta*dd/mad)
    order=np.argsort(-g); cs=np.cumsum(g[order]); thr=s*g.sum(); keep=order[cs<=thr]
    if len(keep)==0: keep=order[:1]
    return frechet(P[keep],g[keep],c)

def run(c=1.0,sigma=0.15,N=1000,beta=4.0,dim=3,outmag=6.0,trials=8):
    EPS=np.round(np.arange(0.0,0.61,0.05),3); SS=[0.1,0.2,0.3,0.4,0.5]
    res={}
    for s in SS:
        for eps in EPS:
            errs=[]
            for t in range(trials):
                rng=np.random.RandomState(1000*int(s*100)+int(eps*100)+t)
                # inliers: tangent gaussian spread sigma mapped to ball
                v=rng.randn(N,dim)*sigma; P=expmap0(v,c); ww=np.ones(N)
                truth=frechet(P,ww,c)  # clean center
                k=int(round(eps*N))
                if k>0:
                    d2=rng.randn(k,dim); d2/=np.linalg.norm(d2,axis=1,keepdims=True)
                    vo=d2*(outmag*sigma); Po=expmap0(vo,c); P[:k]=Po; ww[:k]=1.0
                m=agree_sfa(P,ww,c,s,beta)
                errs.append(dist(m[None,:],truth[None,:],c)[0])
            res[(s,float(eps))]=float(np.median(errs))
            print("c=%.1f sig=%.2f s=%.2f eps=%.2f  err=%.4f  (sigma=%.3f)"%(c,sigma,s,eps,np.median(errs),sigma),flush=True)
    return res

all_res={}
for c in [1.0]:
    for sigma in [0.15]:
        r=run(c=c,sigma=sigma)
        all_res.update({f"c{c}_sig{sigma}_s{k[0]}_e{k[1]}":v for k,v in r.items()})
json.dump(all_res,open('results/breakdown_synth.json','w'),indent=2)
print("DONE",flush=True)
