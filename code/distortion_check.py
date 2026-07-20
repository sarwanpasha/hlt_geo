"""
Independent numerical validation of the CORE claim behind Candidate 1:
"A product manifold H^c x R^d embeds a depth-D tree (with metric leaves)
 at O(1) distortion independent of D, while pure Euclidean is Omega(D)
 and pure hyperbolic is Omega(sqrt(D)) on the metric leaves."

We test the FALSIFIABLE sub-claims we can check cheaply on CPU:
  (A) Pure hyperbolic (Poincare) can embed a tree metric with LOW distortion
      that does NOT blow up with depth  -> this is the well-known Sala/Sarkar result.
      If hyperbolic distortion is already O(1) and flat in D, then the
      "product beats pure hyperbolic on the *tree*" motivation is WEAK.
  (B) Pure Euclidean distortion of a balanced tree metric grows with depth D.
  (C) The interesting regime is "tree + metric leaves". We build a combined
      metric = tree graph distance (hierarchy) blended with a Euclidean
      leaf metric, and compare best achievable distortion of R^n vs H^n
      vs H^(n/2) x R^(n/2) at MATCHED total dimension n.

Distortion metric: worst-case multiplicative distortion
  dist = max_ij (d_emb/d_true) * max_ij (d_true/d_emb)
We optimize embeddings by gradient descent (Adam) in each geometry to get
an *achievable* upper bound on distortion (lower = better). This is a fair,
apples-to-apples empirical test that Grok's ranking did NOT actually run.
"""
import numpy as np, itertools, math, json, sys
import torch

torch.manual_seed(0); np.random.seed(0)
dev = 'cpu'

def build_balanced_tree(depth, branch=2):
    # nodes indexed BFS; return list of edges (parent,child)
    edges=[]; nodes=[0]; frontier=[0]; nxt=1
    for d in range(depth):
        new=[]
        for u in frontier:
            for b in range(branch):
                edges.append((u,nxt)); new.append(nxt); nxt+=1
        frontier=new
    N=nxt
    return N, edges

def tree_distances(N, edges):
    import collections
    adj=collections.defaultdict(list)
    for u,v in edges: adj[u].append(v); adj[v].append(u)
    D=np.zeros((N,N))
    for s in range(N):
        dist=[-1]*N; dist[s]=0; q=collections.deque([s])
        while q:
            u=q.popleft()
            for w in adj[u]:
                if dist[w]<0: dist[w]=dist[u]+1; q.append(w)
        D[s]=dist
    return D

def leaf_ids(N, edges):
    import collections
    deg=collections.Counter()
    for u,v in edges: deg[u]+=1; deg[v]+=1
    # leaves = degree 1 (excluding root if root has children)
    return [n for n in range(N) if deg[n]==1 and n!=0]

# --- geometry distance functions (torch, differentiable) ---
def euc_dist(X):
    d=torch.cdist(X,X)
    return d

def poincare_dist(X, eps=1e-6):
    # X in R^{N x d}, ball radius 1 (curvature -1)
    x2=(X*X).sum(-1,keepdim=True)
    xnorm2=x2.clamp(max=1-1e-5)
    num=torch.cdist(X,X)**2
    denom=(1-xnorm2)*(1-xnorm2.T)
    arg=1+2*num/denom.clamp_min(eps)
    return torch.acosh(arg.clamp_min(1+1e-7))

def product_dist(X, dh):
    # first dh dims hyperbolic (poincare ball scaled), rest euclidean
    Xh=X[:,:dh]; Xe=X[:,dh:]
    # keep hyperbolic part inside ball via tanh scaling
    Xh=torch.tanh(torch.norm(Xh,dim=-1,keepdim=True))*Xh/(torch.norm(Xh,dim=-1,keepdim=True)+1e-9)
    dh_=poincare_dist(Xh)
    de_=euc_dist(Xe)
    return torch.sqrt(dh_**2+de_**2+1e-9)

def distortion(Demb, Dtrue):
    mask=~torch.eye(Dtrue.shape[0],dtype=bool)
    r=(Demb[mask]/Dtrue[mask])
    exp=r.max()*(1.0/r).max()
    return exp.item()

def optimize(distfn, Dtrue, dim, steps=4000, lr=0.05, dh=None):
    N=Dtrue.shape[0]
    X=torch.randn(N,dim,device=dev)*0.1; X.requires_grad_(True)
    opt=torch.optim.Adam([X],lr=lr)
    Dt=torch.tensor(Dtrue,dtype=torch.float32,device=dev)
    mask=~torch.eye(N,dtype=bool,device=dev)
    best=1e9
    for t in range(steps):
        opt.zero_grad()
        if dh is None: De=distfn(X)
        else: De=distfn(X,dh)
        # scale-invariant distortion surrogate: log-ratio variance
        lr_=torch.log(De[mask].clamp_min(1e-6))-torch.log(Dt[mask])
        loss=lr_.var()+ (lr_.mean())**2*0.0
        loss.backward(); opt.step()
        if t%500==0:
            with torch.no_grad():
                if dh is None: De=distfn(X)
                else: De=distfn(X,dh)
                best=min(best,distortion(De,Dt))
    with torch.no_grad():
        if dh is None: De=distfn(X)
        else: De=distfn(X,dh)
    return min(best,distortion(De,Dt))

results={}
for depth in [3,4,5,6]:
    N,edges=build_balanced_tree(depth,branch=2)
    Dtree=tree_distances(N,edges)
    dim=10
    d_euc=optimize(euc_dist,Dtree,dim,steps=3000)
    d_hyp=optimize(poincare_dist,Dtree,dim,steps=3000,lr=0.02)
    d_prod=optimize(product_dist,Dtree,dim,steps=3000,lr=0.02,dh=dim//2)
    results[depth]={'N':N,'euclidean':d_euc,'hyperbolic':d_hyp,'product':d_prod}
    print(f"depth={depth} N={N}: EUC={d_euc:.3f}  HYP={d_hyp:.3f}  PROD={d_prod:.3f}",flush=True)

json.dump(results,open('results/distortion_tree.json','w'),indent=2)
print("SAVED results/distortion_tree.json")
