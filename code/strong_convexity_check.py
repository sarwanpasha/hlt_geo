import torch, json, math
torch.manual_seed(0)
dev='cuda' if torch.cuda.is_available() else 'cpu'
c=1.0  # curvature magnitude, ball radius 1/sqrt(c)=1
def mob_add(x,y):
    x2=(x*x).sum(-1,keepdim=True); y2=(y*y).sum(-1,keepdim=True); xy=(x*y).sum(-1,keepdim=True)
    num=(1+2*c*xy+c*y2)*x+(1-c*x2)*y
    den=1+2*c*xy+c*c*x2*y2
    return num/den.clamp_min(1e-15)
def dist(x,y):
    d=mob_add(-x,y); n=torch.sqrt((d*d).sum(-1).clamp_min(1e-30))
    return (2/math.sqrt(c))*torch.atanh((math.sqrt(c)*n).clamp(max=1-1e-7))
def frechet(pts,w,iters=600,lr=0.2):
    m=(pts*w[:,None]).sum(0,keepdim=True); m=m/(1+ (m*m).sum().sqrt()).clamp_min(1)  # crude init inside ball
    m=m.clone().requires_grad_(True)
    opt=torch.optim.Adam([m],lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        f=(w*dist(m,pts)**2).sum()
        f.backward()
        with torch.no_grad():
            pass
        opt.step()
        with torch.no_grad():
            n2=(m*m).sum()
            if n2>=1: m.mul_(0.999/n2.sqrt())
    return m.detach()
def fold(pts,w):
    # left-fold iterated Mobius gyro-barycenter (weighted running blend)
    g=pts[0:1].clone(); wsum=w[0].clone()
    for i in range(1,pts.shape[0]):
        wsum=wsum+w[i]
        t=(w[i]/wsum)
        # move along geodesic from g toward pts[i] by fraction t
        v=mob_add(-g,pts[i:i+1])
        g=mob_add(g, t*v)
    return g
def Fval(x,pts,w):
    return (w*dist(x,pts)**2).sum()
def gradF(x,pts,w):
    x=x.clone().requires_grad_(True)
    f=(w*dist(x,pts)**2).sum(); f.backward()
    return x.grad.detach()
def hess_min_eig(x,pts,w):
    x=x.clone().requires_grad_(True)
    f=(w*dist(x,pts)**2).sum()
    g=torch.autograd.grad(f,x,create_graph=True)[0].reshape(-1)
    D=g.shape[0]; H=torch.zeros(D,D,device=x.device)
    for i in range(D):
        gi=torch.autograd.grad(g[i],x,retain_graph=True)[0].reshape(-1)
        H[i]=gi
    H=0.5*(H+H.t())
    ev=torch.linalg.eigvalsh(H)
    return ev.min().item(), ev.max().item()
out=[]
for D in [2,4,8]:
    for N in [3,8,32]:
        for R in [0.3,0.6,0.9]:
            for trial in range(6):
                dirs=torch.randn(N,D,device=dev); dirs=dirs/dirs.norm(dim=1,keepdim=True)
                rad=R*torch.rand(N,1,device=dev)**0.5
                pts=dirs*rad
                w=torch.rand(N,device=dev)+0.1; w=w/w.sum()
                m=frechet(pts,w)
                g=fold(pts,w)
                dgm=dist(g,m).item()
                # diameter
                dd=0.0
                for i in range(N):
                    for j in range(i+1,N):
                        dd=max(dd,dist(pts[i:i+1],pts[j:j+1]).item())
                Delta=dd if dd>1e-9 else 1e-9
                mu,L=hess_min_eig(m,pts,w)
                gn=gradF(g,pts,w).norm().item()
                # first-order bound estimate: d(G,m) <= gn/mu (approx, Euclidean-grad proxy)
                bound=gn/mu if mu>1e-9 else float('inf')
                out.append(dict(D=D,N=N,R=R,eta=dgm/Delta,dgm=dgm,Delta=Delta,mu=mu,L=L,gradnorm=gn,fo_bound=bound,fo_ratio=(dgm/bound if bound>0 and math.isfinite(bound) else -1)))
# summary
import statistics as st
etas=[o['eta'] for o in out]
mus=[o['mu'] for o in out if o['mu']>0]
frs=[o['fo_ratio'] for o in out if o['fo_ratio']>0]
summ=dict(n=len(out),eta_max=max(etas),eta_mean=sum(etas)/len(etas),
          mu_min=min(mus) if mus else None, mu_max=max(mus) if mus else None,
          fo_ratio_max=max(frs) if frs else None, fo_ratio_mean=(sum(frs)/len(frs)) if frs else None)
json.dump(dict(summary=summ,rows=out),open('results/strong_convexity.json','w'),indent=1)
print("SUMMARY",json.dumps(summ,indent=1))
