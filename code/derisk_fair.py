import numpy as np, json, time
np.random.seed(0)

# ---- Fair-metric synthetic falsification gate (RUN 13) ----
# Task: fuse M candidate 3D directions (unit vectors) that estimate a ground-truth
# direction g. A fraction p_out are gross outliers (uniform on sphere); inliers are
# g + Gaussian noise (sigma), renormalized. Two fusers each map M candidates -> ONE
# unit direction. SINGLE common metric = angular error (deg) between fused est and g.
# We report median angular error and AUC-style thresholded accuracy for BOTH methods.

def rand_unit(n, d=3):
    x = np.random.randn(n, d); return x/np.linalg.norm(x,axis=1,keepdims=True)

def make_trial(M, p_out, sigma):
    g = rand_unit(1)[0]
    n_out = int(round(p_out*M)); n_in = M-n_out
    inl = g[None,:] + sigma*np.random.randn(n_in,3)
    inl = inl/np.linalg.norm(inl,axis=1,keepdims=True)
    out = rand_unit(n_out) if n_out>0 else np.zeros((0,3))
    X = np.concatenate([inl,out],0)
    idx = np.random.permutation(M); return X[idx], g

def ang(a,b):
    c = np.clip(np.dot(a,b),-1,1); return np.degrees(np.arccos(c))

# Dense fusion: uniform weighted Euclidean mean -> normalize (spherical dense mean)
def dense_fuse(X):
    m = X.mean(0); n=np.linalg.norm(m); return m/n if n>1e-9 else X[0]

# SFA on the sphere via tangent-space (log-exp) Frechet mean with sparse mass keeping.
# 1) rank candidates by agreement (weight = kernel on pairwise similarity => proxy for
#    density/mass), keep top-s fraction of mass; 2) left-fold init on kept set; 3) k
#    Riemannian (tangent) refinement steps with tuned lr. This is the geodesic analogue
#    of the Poincare SFA layer; sphere used so the SAME angular metric applies to both.
def sph_log(p, x):
    c=np.clip(np.dot(p,x),-1,1); th=np.arccos(c)
    if th<1e-9: return np.zeros_like(p)
    v=x-c*p; nv=np.linalg.norm(v); return (th/nv)*v if nv>1e-9 else np.zeros_like(p)
def sph_exp(p, v):
    nv=np.linalg.norm(v)
    if nv<1e-9: return p
    return np.cos(nv)*p + np.sin(nv)*(v/nv)

def sfa_fuse(X, s=0.15, k=3, lr=1.0):
    M=len(X)
    # mass proxy: each candidate weight = sum of similarities to others (dense region=high)
    S=X@X.T; np.fill_diagonal(S,0.0); w=S.sum(1); w=np.maximum(w-w.min(),1e-9); w=w/w.sum()
    order=np.argsort(-w); cw=np.cumsum(w[order])
    keep=order[:max(1,np.searchsorted(cw,s)+1)]  # top-s MASS
    Xk=X[keep]; wk=w[keep]; wk=wk/wk.sum()
    # left-fold gyro-barycenter init (weighted geodesic folds) on sphere
    m=Xk[0].copy(); acc=wk[0]
    for i in range(1,len(Xk)):
        t=wk[i]/(acc+wk[i]); m=sph_exp(m, t*sph_log(m,Xk[i])); m=m/np.linalg.norm(m); acc+=wk[i]
    # k Riemannian refinement steps (weighted Karcher) with tuned lr
    for _ in range(k):
        g=np.zeros(3)
        for i in range(len(Xk)): g+=wk[i]*sph_log(m,Xk[i])
        m=sph_exp(m, lr*g); m=m/np.linalg.norm(m)
    return m

Ms=[8,16,32]; p_outs=[0.0,0.2,0.4]; sigmas=[0.15]; ss=[0.1,0.15,0.3]
T=2000; thr=[2,5,10,20]  # AUC thresholds in degrees
res={}
t0=time.time()
for p_out in p_outs:
  for M in Ms:
    de=[]; sf={s:[] for s in ss}
    for _ in range(T):
      X,g=make_trial(M,p_out,sigmas[0])
      de.append(ang(dense_fuse(X),g))
      for s in ss: sf[s].append(ang(sfa_fuse(X,s=s),g))
    de=np.array(de)
    def auc(arr): return float(np.mean([ (arr<t).mean() for t in thr ]))
    entry={'dense_med':float(np.median(de)),'dense_auc':auc(de)}
    for s in ss:
      a=np.array(sf[s]); entry[f'sfa_s{s}_med']=float(np.median(a)); entry[f'sfa_s{s}_auc']=auc(a)
    res[f'pout{p_out}_M{M}']=entry
out={'thresholds_deg':thr,'T':T,'sigma':sigmas[0],'results':res,'secs':round(time.time()-t0,1)}
json.dump(out, open('results/derisk_fair.json','w'), indent=2)
print('DONE', round(time.time()-t0,1),'s')
for k_,v in res.items(): print(k_, v)
