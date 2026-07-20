import torch, json, math
torch.manual_seed(2)
dev='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_default_dtype(torch.float64)  # high precision, no solver noise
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
def two_point_fold(g,x,t):
    v=mob_add(-g,x); return mob_add(g, mob_scal(t,v))
# TEST 1: first-order optimality -- grad of F(y)=wp*d(y,p)^2+wq*d(y,q)^2 at the fold point should be ~0
# (Riemannian gradient; if the fold IS the two-point Frechet mean, gradient vanishes)
def grad_norm_at(y,p,q,wp,wq):
    y=y.clone().requires_grad_(True)
    f=wp*dist(y,p)**2+wq*dist(y,q)**2
    gE,=torch.autograd.grad(f,y)
    # conformal factor lambda = 2/(1-c||y||^2); Riemannian grad = gE/lambda^2
    lam2=(2.0/(1.0-c*(y*y).sum()).clamp_min(1e-12))**2
    gR=gE/lam2
    return gR.norm().item(), gE.norm().item()
gvals=[]; worst=None
for D in [2,4,8]:
    for R in [0.3,0.6,0.9,0.99,0.999]:
        for trial in range(60):
            g=torch.randn(1,D,device=dev); g=g/g.norm()*(R*torch.rand(1,device=dev)**0.5)
            x=torch.randn(1,D,device=dev); x=x/x.norm()*(R*torch.rand(1,device=dev)**0.5)
            a=torch.rand(1,device=dev)+0.05; sprev=torch.rand(1,device=dev)+0.05
            sk=sprev+a; t=(a/sk).item()
            wp=(sprev/sk).item(); wq=(a/sk).item()
            gfold=two_point_fold(g,x,t)
            gRn,gEn=grad_norm_at(gfold,g,x,wp,wq)
            dd=dist(g,x).item(); dd=dd if dd>1e-9 else 1e-9
            rel=gRn/(dd+1e-12)   # normalized Riemannian gradient at the fold point
            gvals.append(rel)
            if worst is None or rel>worst['rel']:
                worst=dict(rel=rel,D=D,R=R,gRn=gRn,gEn=gEn,dgx=dd)
summ=dict(claim="Riemannian grad of two-point F vanishes at the fold point (=> fold IS the 2pt Frechet mean)",
          n=len(gvals), rel_gradnorm_max=max(gvals), rel_gradnorm_mean=sum(gvals)/len(gvals), worst=worst)
json.dump(summ,open('results/fold_step_clean.json','w'),indent=1)
print("SUMMARY",json.dumps(summ,indent=1))
