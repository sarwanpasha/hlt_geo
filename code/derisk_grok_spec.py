import numpy as np, json, time
np.random.seed(1)
# RUN 14: Grok's EXACT independent spec (Poincare ball c=1, confidence-weighted,
# Euclidean common metric). Cross-check vs my sphere+agreement design (RUN 13).
# True target x* ~ N(0,I3). M=16. inliers x*+sigma*eps (sigma=0.05); outliers U[-3,3]^3.
# confidence w_i = exp(-d_i^2/(2 tau^2)) + HalfNormal(0.05); d_i=||x_i-x*|| inliers, =10 outliers.
# tau=0.1. Dense = sum w_i x_i (renorm). SFA = Poincare exp0, top-mass s keep, left-fold
# gyro-barycenter + k Riemannian grad steps on Frechet var (step 0.2), log0 back.
# Common metric e=||xhat-x*||2. Median + AUC(e<0.1, e<0.25) over T=2000.

c=1.0
def expmap0(v):
    n=np.linalg.norm(v,axis=-1,keepdims=True); n=np.clip(n,1e-9,None)
    return np.tanh(np.sqrt(c)*n)*v/(np.sqrt(c)*n)
def logmap0(y):
    n=np.linalg.norm(y,axis=-1,keepdims=True); n=np.clip(n,1e-9,1-1e-6)
    return np.arctanh(np.sqrt(c)*n)*y/(np.sqrt(c)*n)
def mobius_add(x,y):
    xy=np.dot(x,y); xx=np.dot(x,x); yy=np.dot(y,y)
    num=(1+2*c*xy+c*yy)*x+(1-c*xx)*y; den=1+2*c*xy+c*c*xx*yy
    return num/max(den,1e-9)
def mobius_scalar(r,x):
    n=np.linalg.norm(x); n=max(n,1e-9)
    return np.tanh(r*np.arctanh(np.sqrt(c)*n))*x/(np.sqrt(c)*n)
def pdist(x,y):
    d=mobius_add(-x,y); n=np.linalg.norm(d); n=min(n,1-1e-9)
    return 2/np.sqrt(c)*np.arctanh(np.sqrt(c)*n)
def plog(x,y):
    a=mobius_add(-x,y); n=np.linalg.norm(a); n=max(min(n,1-1e-9),1e-12)
    lam=2/(1-c*np.dot(x,x))
    return (2/(np.sqrt(c)*lam))*np.arctanh(np.sqrt(c)*n)*a/n
def pexp(x,v):
    n=np.linalg.norm(v); n=max(n,1e-12)
    lam=2/(1-c*np.dot(x,x))
    return mobius_add(x, np.tanh(np.sqrt(c)*lam*n/2)*v/(np.sqrt(c)*n))

def trial(M,p_out,sigma=0.05,tau=0.1):
    xs=np.random.randn(3)
    n_out=int(round(p_out*M)); n_in=M-n_out
    X=np.zeros((M,3)); d=np.zeros(M)
    X[:n_in]=xs[None,:]+sigma*np.random.randn(n_in,3); d[:n_in]=np.linalg.norm(X[:n_in]-xs,axis=1)
    if n_out>0:
        X[n_in:]=np.random.uniform(-3,3,(n_out,3)); d[n_in:]=10.0
    w=np.exp(-d**2/(2*tau**2))+np.abs(np.random.randn(M))*0.05
    w=w/w.sum()
    idx=np.random.permutation(M); return X[idx],w[idx],xs

def dense_fuse(X,w): return (w[:,None]*X).sum(0)

def sfa_fuse(X,w,s,k):
    # scale into ball
    sc=0.3; Y=np.array([expmap0(sc*X[i]) for i in range(len(X))])
    order=np.argsort(-w); cw=np.cumsum(w[order]); keep=order[:max(1,np.searchsorted(cw,s)+1)]
    Yk=Y[keep]; wk=w[keep]; wk=wk/wk.sum()
    m=Yk[0].copy(); acc=wk[0]
    for i in range(1,len(Yk)):
        t=wk[i]/(acc+wk[i]); m=pexp(m,t*plog(m,Yk[i])); acc+=wk[i]
    for _ in range(k):
        g=np.zeros(3)
        for i in range(len(Yk)): g+=wk[i]*plog(m,Yk[i])
        m=pexp(m,0.2*g)
    return logmap0(m)/sc

M=16; p_outs=[0.0,0.2,0.4]; ss=[0.10,0.15,0.30]; ks=[0,2]; T=2000
res={}; t0=time.time()
for p_out in p_outs:
  de=[]; sf={(s,k):[] for s in ss for k in ks}
  for _ in range(T):
    X,w,xs=trial(M,p_out)
    de.append(np.linalg.norm(dense_fuse(X,w)-xs))
    for s in ss:
      for k in ks: sf[(s,k)].append(np.linalg.norm(sfa_fuse(X,w,s,k)-xs))
  de=np.array(de)
  def auc(a): return [float((a<0.1).mean()),float((a<0.25).mean())]
  entry={'dense_med':float(np.median(de)),'dense_auc':auc(de)}
  for s in ss:
    for k in ks:
      a=np.array(sf[(s,k)]); entry[f's{s}_k{k}_med']=float(np.median(a)); entry[f's{s}_k{k}_auc']=auc(a)
  res[f'pout{p_out}']=entry
out={'T':T,'M':M,'results':res,'secs':round(time.time()-t0,1)}
json.dump(out,open('results/derisk_grok_spec.json','w'),indent=2)
print('DONE',round(time.time()-t0,1))
for kk,v in res.items(): print(kk,v)
