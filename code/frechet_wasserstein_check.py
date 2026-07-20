import torch, json, math
torch.manual_seed(2)
EPS=1e-7
def clamp_norm(x,mn=0.9999):
    n=x.norm(dim=-1,keepdim=True).clamp_min(EPS)
    return x*torch.clamp(mn/n,max=1.0)
def mob_add(x,y,c=1.0):
    x2=(x*x).sum(-1,keepdim=True); y2=(y*y).sum(-1,keepdim=True); xy=(x*y).sum(-1,keepdim=True)
    num=(1+2*c*xy+c*y2)*x+(1-c*x2)*y
    den=1+2*c*xy+(c**2)*x2*y2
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
def frechet_ksteps(pts,w,c=1.0,k=2,lr=0.5):
    # init at Mobius sum, do k Riemannian(ish) gradient steps on F=0.5 sum w_i d(y,x_i)^2
    m=leftfold_bary(pts,w,c).clone()
    for _ in range(k):
        m=m.detach().requires_grad_(True)
        mm=clamp_norm(m.unsqueeze(0))
        d=dist(mm.expand_as(pts),pts,c); F=0.5*(w*d*d).sum(); g,=torch.autograd.grad(F,m)
        # simple retraction: euclidean step then project into ball
        m=clamp_norm((m-lr*g).unsqueeze(0)).squeeze(0)
    return m.detach()
def diam(pts,c=1.0):
    N=pts.shape[0]; mx=0.0
    for i in range(N):
        mx=max(mx, dist(pts[i:i+1].expand_as(pts),pts,c).max().item())
    return mx
def run(N=16,D=6,c=1.0,trials=150):
    V1={}; V2={'k1':[], 'k2':[], 'k3':[], 'conv':{'k0':[],'k1':[],'k2':[],'k3':[]}}
    for R in [0.5,0.9,0.99]:
        v1r=[]
        for t in range(trials):
            d=torch.randn(N,D); d=d/d.norm(dim=-1,keepdim=True)
            r=R*torch.rand(N,1)**(1.0/D); pts=d*r
            w=torch.rand(N); w=w/w.sum()
            k_keep=torch.randint(1,N,(1,)).item()
            idx=torch.topk(w,k_keep).indices; mask=torch.zeros(N,dtype=torch.bool); mask[idx]=True
            s=(w[mask]).sum().item()  # retained mass = sparsity s
            if s<1e-3 or s>1-1e-3: continue
            wS=w.clone(); wS[~mask]=0; wS=wS/wS.sum()
            dia=diam(pts,c)
            mA=frechet_bary(pts,w,c); mS=frechet_bary(pts,wS,c)
            dd=dist(mA.unsqueeze(0),mS.unsqueeze(0),c).item()
            bound=math.sqrt(max(1-s,0.0))*dia
            v1r.append(dd/max(bound,1e-9))
            # V2: truncated method convergence to true Frechet + combined bound
            true=frechet_bary(pts,w,c,iters=800)
            m0=leftfold_bary(pts,w,c)
            V2['conv']['k0'].append(dist(m0.unsqueeze(0),true.unsqueeze(0),c).item()/max(dia,1e-9))
            for k in [1,2,3]:
                mk=frechet_ksteps(pts,w,c,k=k); mkS=frechet_ksteps(pts,wS,c,k=k)
                V2['conv']['k%d'%k].append(dist(mk.unsqueeze(0),true.unsqueeze(0),c).item()/max(dia,1e-9))
                comb=dist(mk.unsqueeze(0),mkS.unsqueeze(0),c).item()
                V2['k%d'%k].append(comb/max(bound,1e-9))  # ratio vs sqrt(1-s)Delta (before +2eps)
        V1['R%.2f'%R]={'ratio_max':round(max(v1r),4),'ratio_mean':round(sum(v1r)/len(v1r),4),'n':len(v1r)}
        print('V1 R=%.2f  d/(sqrt(1-s)Delta): max %.4f mean %.4f (n=%d)'%(R,max(v1r),sum(v1r)/len(v1r),len(v1r)))
    print('V1 GLOBAL max ratio:', round(max(v['ratio_max'] for v in V1.values()),4))
    print('V2 convergence of truncated method to TRUE Frechet (dist/diam):')
    for kk in ['k0','k1','k2','k3']:
        a=V2['conv'][kk]; print('  %s: mean %.4f max %.4f'%(kk,sum(a)/len(a),max(a)))
    print('V2 combined-bound ratio d(m^k(a),m^k(a_S))/(sqrt(1-s)Delta) [should approach V1 as k grows]:')
    for kk in ['k1','k2','k3']:
        a=V2[kk]; print('  %s: mean %.4f max %.4f'%(kk,sum(a)/len(a),max(a)))
    json.dump({'V1':V1,'V2_conv':{k:[round(sum(v)/len(v),4),round(max(v),4)] for k,v in V2['conv'].items()},
               'V2_comb':{k:[round(sum(V2[k])/len(V2[k]),4),round(max(V2[k]),4)] for k in ['k1','k2','k3']}},
              open('results/frechet_wasserstein.json','w'),indent=2)
if __name__=='__main__':
    print('running V1 (sqrt(1-s) bound) + V2 (truncated Frechet method) checks')
    run()
