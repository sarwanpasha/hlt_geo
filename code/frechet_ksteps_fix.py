import torch, math, json
torch.manual_seed(0)
EPS=1e-9
def clamp_norm(x,mn=0.9999):
    n=x.norm(dim=-1,keepdim=True); f=(mn/n).clamp(max=1.0); return x*f
def mob_add(x,y,c=1.0):
    x2=(x*x).sum(-1,keepdim=True); y2=(y*y).sum(-1,keepdim=True); xy=(x*y).sum(-1,keepdim=True)
    num=(1+2*c*xy+c*y2)*x+(1-c*x2)*y; den=1+2*c*xy+c*c*x2*y2
    return num/den.clamp_min(EPS)
def mob_scalar(r,x,c=1.0):
    xn=x.norm(dim=-1,keepdim=True).clamp_min(EPS); sc=math.sqrt(c)
    a=torch.tanh(r*torch.atanh((sc*xn).clamp(max=1-1e-6)))/sc
    return a*(x/xn)
def dist(x,y,c=1.0):
    sc=math.sqrt(c); d=mob_add(-x,y,c); dn=d.norm(dim=-1).clamp(max=(1-1e-6)/sc)
    return (2.0/sc)*torch.atanh((sc*dn).clamp(max=1-1e-6))
def leftfold_bary(pts,w,c=1.0):
    acc=torch.zeros_like(pts[0])
    for i in range(pts.shape[0]):
        acc=mob_add(acc, mob_scalar(w[i].item(), pts[i:i+1], c).squeeze(0), c)
    return clamp_norm(acc.unsqueeze(0)).squeeze(0)
def frechet_bary(pts,w,c=1.0,iters=400):
    m=leftfold_bary(pts,w,c).clone().requires_grad_(True)
    opt=torch.optim.Adam([m],lr=0.02)
    for _ in range(iters):
        opt.zero_grad(); mm=clamp_norm(m.unsqueeze(0))
        d=dist(mm.expand_as(pts),pts,c); loss=(w*d*d).sum(); loss.backward(); opt.step()
    return clamp_norm(m.detach().unsqueeze(0)).squeeze(0)
def frechet_ksteps_R(pts,w,c=1.0,k=2,lr=0.3):
    # init at Mobius sum; k RIEMANNIAN gradient steps: gR = ((1-c||m||^2)^2/4) gE
    m=leftfold_bary(pts,w,c).clone()
    for _ in range(k):
        m=m.detach().requires_grad_(True)
        mm=clamp_norm(m.unsqueeze(0))
        d=dist(mm.expand_as(pts),pts,c); F=0.5*(w*d*d).sum(); g,=torch.autograd.grad(F,m)
        lam2=(1.0-c*(m*m).sum()).clamp_min(1e-6)**2/4.0  # inverse metric factor
        gR=lam2*g
        m=clamp_norm((m-lr*gR).unsqueeze(0)).squeeze(0)
    return m.detach()
def diam(pts,c=1.0):
    N=pts.shape[0]; mx=0.0
    for i in range(N):
        mx=max(mx, dist(pts[i:i+1].expand_as(pts),pts,c).max().item())
    return mx
def run(N=16,D=6,c=1.0,trials=150):
    out={'V2_conv':{f'k{k}':[] for k in [0,1,2,3]},'V2_comb':{f'k{k}':[] for k in [1,2,3]}}
    for R in [0.5,0.9,0.99]:
        for t in range(trials):
            pts=clamp_norm(torch.randn(N,D)*R, mn=min(R,0.9999))
            w=torch.rand(N); w=w/w.sum()
            m_true=frechet_bary(pts,w,c)
            Delta=diam(pts,c)
            # sparsify: keep top-s mass
            order=torch.argsort(w,descending=True)
            keep=[]; acc=0.0
            for idx in order:
                keep.append(idx.item()); acc+=w[idx].item()
                if acc>=0.85: break
            mask=torch.zeros(N,dtype=torch.bool); mask[keep]=True
            wS=w.clone(); wS[~mask]=0.0; wS=wS/wS.sum()
            mS_true=frechet_bary(pts,wS,c)
            for k in [0,1,2,3]:
                if k==0:
                    mk=leftfold_bary(pts,w,c)
                else:
                    mk=frechet_ksteps_R(pts,w,c,k=k)
                conv=dist(mk.unsqueeze(0),m_true.unsqueeze(0),c).item()/max(Delta,EPS)
                out['V2_conv'][f'k{k}'].append(conv)
                if k>=1:
                    mkS=frechet_ksteps_R(pts,wS,c,k=k)
                    s=acc
                    bound=math.sqrt(max(1-s,0))*Delta
                    comb=dist(mk.unsqueeze(0),mkS.unsqueeze(0),c).item()/max(bound,EPS)
                    out['V2_comb'][f'k{k}'].append(comb)
    summ={}
    for key in out:
        summ[key]={kk:[round(sum(v)/len(v),4),round(max(v),4)] for kk,v in out[key].items() if v}
    json.dump(summ,open('results/frechet_ksteps_fix.json','w'),indent=2)
    print(json.dumps(summ,indent=2))
if __name__=='__main__':
    print('V2 fixed: Riemannian gradient k-step, top-0.85 mass'); run()
