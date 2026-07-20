import torch, json, math
torch.manual_seed(0)
dev='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_default_dtype(torch.float64)
c=1.0
def mob_add(x,y):
    x2=(x*x).sum(-1,keepdim=True); y2=(y*y).sum(-1,keepdim=True); xy=(x*y).sum(-1,keepdim=True)
    num=(1+2*c*xy+c*y2)*x+(1-c*x2)*y
    den=1+2*c*xy+c*c*x2*y2
    return num/den.clamp_min(1e-15)
def mob_scal(r,x):
    n=torch.sqrt((x*x).sum(-1,keepdim=True).clamp_min(1e-30))
    return torch.tanh(r*torch.atanh((math.sqrt(c)*n).clamp(max=1-1e-12)))*x/(math.sqrt(c)*n)
def dist(x,y):
    d=mob_add(-x,y); n=torch.sqrt((d*d).sum(-1).clamp_min(1e-30))
    return (2/math.sqrt(c))*torch.atanh((math.sqrt(c)*n).clamp(max=1-1e-12))
def expmap0(v):  # exp at origin, curvature c
    n=torch.sqrt((v*v).sum(-1,keepdim=True).clamp_min(1e-30))
    return torch.tanh((math.sqrt(c)*n).clamp(max=20))*v/(math.sqrt(c)*n)
def logmap0(y):
    n=torch.sqrt((y*y).sum(-1,keepdim=True).clamp_min(1e-30))
    return torch.atanh((math.sqrt(c)*n).clamp(max=1-1e-12))*y/(math.sqrt(c)*n)
def mobius_fold(pts,w):  # left-fold weighted gyro-barycenter; pts (N,D), w (N,)
    g=pts[0:1].clone(); wsum=w[0].clone()
    for i in range(1,pts.shape[0]):
        wsum=wsum+w[i]; t=(w[i]/wsum)
        v=mob_add(-g,pts[i:i+1]); g=mob_add(g, mob_scal(t,v))
    return g
def frechet_refine(g,pts,w,k,lr=0.3):
    m=g.clone()
    for _ in range(k):
        m2=m.clone().requires_grad_(True)
        f=(w*dist(m2,pts)**2).sum(); gE,=torch.autograd.grad(f,m2)
        lam2=(2.0/(1.0-c*(m2*m2).sum()).clamp_min(1e-12))**2
        gR=gE/lam2
        m=(m-lr*gR).detach()
        n2=(m*m).sum()
        if n2>=1: m=m*0.999/n2.sqrt()
    return m
# EXPERIMENT: dense aggregation is the "ground truth" target. Measure how well each
# sparse-s aggregator reconstructs the DENSE geometric barycenter after dropping 85% mass.
# Compare: Euclidean weighted-sum vs Mobius-fold(k=0) vs Mobius-fold+refine(k=2).
def run(D,N,R,s,trials=40):
    eu=[]; m0=[]; m2=[]
    for _ in range(trials):
        # values as tangent vectors -> lift to ball (mimics exp_o lift of decoder features)
        V=torch.randn(N,D,device=dev)*R
        pts=expmap0(V)
        w=torch.rand(N,device=dev)+0.05; w=w/w.sum()
        # DENSE targets
        dense_eu=(w[:,None]*V).sum(0,keepdim=True)          # Euclidean dense (in tangent)
        dense_mob=frechet_refine(mobius_fold(pts,w),pts,w,k=6)  # true dense Frechet mean (ball)
        # SPARSE: keep top-mass s
        idx=torch.argsort(w,descending=True)
        cum=torch.cumsum(w[idx],0); keep=idx[cum<=s]
        if keep.numel()==0: keep=idx[:1]
        ws=w[keep]; ws=ws/ws.sum()
        Vs=V[keep]; ptss=pts[keep]
        # sparse Euclidean sum (tangent), compared to dense Euclidean in TANGENT distance
        sp_eu=(ws[:,None]*Vs).sum(0,keepdim=True)
        eu.append((sp_eu-dense_eu).norm().item()/(dense_eu.norm().item()+1e-9))
        # sparse Mobius fold k=0 vs dense Frechet mean, in geodesic distance / diam
        g0=mobius_fold(ptss,ws)
        g2=frechet_refine(g0,ptss,ws,k=2)
        dd=0.0
        for i in range(N):
            for j in range(i+1,N): dd=max(dd,dist(pts[i:i+1],pts[j:j+1]).item())
        dd=dd if dd>1e-9 else 1e-9
        m0.append(dist(g0,dense_mob).item()/dd)
        m2.append(dist(g2,dense_mob).item()/dd)
    import statistics as st
    return dict(D=D,N=N,R=R,s=s,
                eu_relerr_mean=sum(eu)/len(eu), eu_relerr_max=max(eu),
                mob_k0_mean=sum(m0)/len(m0), mob_k0_max=max(m0),
                mob_k2_mean=sum(m2)/len(m2), mob_k2_max=max(m2))
out=[]
for D in [16,64]:
    for N in [16,64]:
        for R in [0.5,1.0,2.0]:
            out.append(run(D,N,R,s=0.15))
summ=dict(note="sparse s=0.15 (85% mass dropped) reconstruction vs dense. eu=Euclidean tangent relerr; mob=geodesic dist to dense Frechet mean / diam",
          rows=out)
json.dump(summ,open('results/derisk_aggregation.json','w'),indent=1)
# headline
mk0=[r['mob_k0_max'] for r in out]; mk2=[r['mob_k2_max'] for r in out]; eux=[r['eu_relerr_max'] for r in out]
print("HEADLINE mob_k0_max=%.3f mob_k2_max=%.3f eu_relerr_max=%.3f"%(max(mk0),max(mk2),max(eux)))
