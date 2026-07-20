import torch, json, math
torch.manual_seed(1)
dev='cuda' if torch.cuda.is_available() else 'cpu'
c=1.0
def mob_add(x,y):
    x2=(x*x).sum(-1,keepdim=True); y2=(y*y).sum(-1,keepdim=True); xy=(x*y).sum(-1,keepdim=True)
    num=(1+2*c*xy+c*y2)*x+(1-c*x2)*y
    den=1+2*c*xy+c*c*x2*y2
    return num/den.clamp_min(1e-15)
def mob_scal(r,x):
    n=torch.sqrt((x*x).sum(-1,keepdim=True).clamp_min(1e-30))
    return torch.tanh(r*torch.atanh((math.sqrt(c)*n).clamp(max=1-1e-7)))*x/(math.sqrt(c)*n)
def dist(x,y):
    d=mob_add(-x,y); n=torch.sqrt((d*d).sum(-1).clamp_min(1e-30))
    return (2/math.sqrt(c))*torch.atanh((math.sqrt(c)*n).clamp(max=1-1e-7))
def two_point_fold(g,x,t):
    # g (+) t*( (-g) (+) x ) : geodesic from g toward x at fraction t
    v=mob_add(-g,x)
    return mob_add(g, mob_scal(t,v))
def two_point_frechet(p,q,wp,wq,iters=400,lr=0.3):
    # true weighted Frechet mean of two-point measure wp*delta_p + wq*delta_q (wp+wq=1)
    m=two_point_fold(p,q,wq).clone().requires_grad_(True)
    opt=torch.optim.Adam([m],lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        f=wp*dist(m,p)**2+wq*dist(m,q)**2
        f.backward(); opt.step()
        with torch.no_grad():
            n2=(m*m).sum()
            if n2>=1: m.mul_(0.999/n2.sqrt())
    return m.detach()
# TEST: is the left-fold step g_k = g_{k-1} (+) (alpha_k/s_k)*((-g_{k-1})(+)x_k)
# equal to the TWO-POINT weighted Frechet mean of (s_{k-1}*delta_{g_{k-1}} + alpha_k*delta_{x_k})?
maxresid=0.0; resids=[]
for D in [2,4,8]:
    for R in [0.3,0.6,0.9,0.99]:
        for trial in range(40):
            g=torch.randn(1,D,device=dev); g=g/g.norm()* (R*torch.rand(1,device=dev)**0.5)
            x=torch.randn(1,D,device=dev); x=x/x.norm()* (R*torch.rand(1,device=dev)**0.5)
            a=torch.rand(1,device=dev)+0.05  # alpha_k
            sprev=torch.rand(1,device=dev)+0.05 # s_{k-1}
            sk=sprev+a
            t=(a/sk).item()
            gfold=two_point_fold(g,x,t)
            # two-point frechet with weights wp=sprev/sk (on g), wq=a/sk (on x)
            wp=(sprev/sk).item(); wq=(a/sk).item()
            mfr=two_point_frechet(g,x,wp,wq)
            dd=dist(g,x).item(); dd=dd if dd>1e-9 else 1e-9
            r=dist(gfold,mfr).item()/dd
            resids.append(r); maxresid=max(maxresid,r)
summ=dict(claim="left_fold_step == two_point_frechet_mean", n=len(resids),
          resid_max=maxresid, resid_mean=sum(resids)/len(resids))
json.dump(summ,open('results/fold_step_check.json','w'),indent=1)
print("SUMMARY",json.dumps(summ,indent=1))
