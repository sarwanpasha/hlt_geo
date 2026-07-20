"""
MIXED-METRIC distortion test — the decisive experiment for the separation claim.
Metric space M_D: rooted binary tree of depth D. At EACH leaf we attach a small
Euclidean 'cloud' of m points at mutual distance ~epsilon_leaf (diameter Theta(1)
relative to unit tree edges). Combined metric:
  - between two points in the SAME leaf-cloud: Euclidean cloud distance (small)
  - between points in DIFFERENT leaves: tree graph distance between the leaves
    (+ small within-cloud offsets)
This is the metric where a product H x R should win: tree part needs hyperbolic,
cloud part needs a flat Euclidean factor that hyperbolic space distorts.

We measure best achievable worst-case multiplicative distortion (Adam-optimized)
for matched total dimension n across: Euclidean R^n, Hyperbolic H^n (Poincare),
Spherical S^n, and Product H^{n/2} x R^{n/2}.
If PRODUCT << min(EUC, HYP, SPH) and the gap GROWS with D, the separation is
empirically supported.
"""
import numpy as np, collections, json
import torch
torch.manual_seed(1); np.random.seed(1)
dev='cuda' if torch.cuda.is_available() else 'cpu'

def build_tree(depth, branch=2):
    edges=[]; frontier=[0]; nxt=1
    for d in range(depth):
        nf=[]
        for u in frontier:
            for _ in range(branch):
                edges.append((u,nxt)); nf.append(nxt); nxt+=1
        frontier=nf
    return nxt, edges, frontier  # frontier = leaves

def tree_leaf_dist(N, edges, leaves):
    adj=collections.defaultdict(list)
    for u,v in edges: adj[u].append(v); adj[v].append(u)
    idx={l:i for i,l in enumerate(leaves)}
    L=len(leaves); D=np.zeros((L,L))
    for s in leaves:
        dist={s:0}; q=collections.deque([s])
        while q:
            u=q.popleft()
            for w in adj[u]:
                if w not in dist: dist[w]=dist[u]+1; q.append(w)
        for t in leaves: D[idx[s],idx[t]]=dist[t]
    return D

def build_mixed_metric(depth, m=3, cloud_diam=1.0, branch=2):
    N,edges,leaves=build_tree(depth,branch)
    Lд=tree_leaf_dist(N,edges,leaves)
    L=len(leaves)
    # each leaf -> m cloud points; random euclidean offsets scaled to cloud_diam
    P=L*m
    off=np.random.randn(L,m,2)
    # normalize each cloud to have diameter ~ cloud_diam
    for i in range(L):
        c=off[i]-off[i].mean(0)
        dd=np.max(np.linalg.norm(c[:,None]-c[None],axis=-1))+1e-9
        off[i]=c/dd*cloud_diam
    Dm=np.zeros((P,P))
    for a in range(P):
        la,ca=divmod(a,m)
        for b in range(P):
            lb,cb=divmod(b,m)
            if la==lb:
                Dm[a,b]=np.linalg.norm(off[la,ca]-off[lb,cb])
            else:
                # tree distance between leaves + small cloud contributions
                Dm[a,b]=Lд[la,lb]
    np.fill_diagonal(Dm,0)
    return Dm

def euc(X): return torch.cdist(X,X)
def poincare(X,eps=1e-6):
    xn=(X*X).sum(-1,keepdim=True).clamp(max=1-1e-5)
    num=torch.cdist(X,X)**2
    den=((1-xn)*(1-xn.T)).clamp_min(eps)
    return torch.acosh((1+2*num/den).clamp_min(1+1e-7))
def sphere(X,eps=1e-6):
    Xn=torch.nn.functional.normalize(X,dim=-1)
    c=(Xn@Xn.T).clamp(-1+1e-6,1-1e-6)
    return torch.acos(c)
def prod_hr(X,dh):
    Xh=X[:,:dh]; Xe=X[:,dh:]
    nrm=torch.norm(Xh,dim=-1,keepdim=True)
    Xh=torch.tanh(nrm)*Xh/(nrm+1e-9)
    return torch.sqrt(poincare(Xh)**2+euc(Xe)**2+1e-9)

def distort(De,Dt,mask):
    r=De[mask]/Dt[mask]
    return (r.max()*(1.0/r).max()).item()

def opt(fn,Dt,dim,steps=4000,lr=0.02,dh=None):
    N=Dt.shape[0]
    X=(torch.randn(N,dim,device=dev)*0.1).requires_grad_(True)
    o=torch.optim.Adam([X],lr=lr)
    T=torch.tensor(Dt,dtype=torch.float32,device=dev)
    mask=~torch.eye(N,dtype=bool,device=dev)
    best=1e9
    for t in range(steps):
        o.zero_grad()
        De=fn(X,dh) if dh is not None else fn(X)
        lr_=torch.log(De[mask].clamp_min(1e-6))-torch.log(T[mask].clamp_min(1e-6))
        loss=lr_.var()
        loss.backward(); o.step()
        if t%400==0:
            with torch.no_grad():
                De=fn(X,dh) if dh is not None else fn(X)
                best=min(best,distort(De,T,mask))
    with torch.no_grad():
        De=fn(X,dh) if dh is not None else fn(X)
    return min(best,distort(De,T,mask))

res={}
for depth in [3,4,5,6]:
    Dm=build_mixed_metric(depth,m=3,cloud_diam=1.0)
    n=12
    e=opt(euc,Dm,n); h=opt(poincare,Dm,n); s=opt(sphere,Dm,n); p=opt(prod_hr,Dm,n,dh=n//2)
    res[depth]={'P':Dm.shape[0],'euc':e,'hyp':h,'sph':s,'prod':p,
                'gap_vs_best_single':min(e,h,s)/p}
    print(f"depth={depth} P={Dm.shape[0]}: EUC={e:.3f} HYP={h:.3f} SPH={s:.3f} PROD={p:.3f}  best_single/prod={min(e,h,s)/p:.3f}",flush=True)
json.dump(res,open('results/mixed_metric.json','w'),indent=2)
print("SAVED results/mixed_metric.json")
