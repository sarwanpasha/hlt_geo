import torch, json, math
torch.manual_seed(1)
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
    # A(w) = mobius sum_i (w_i *_c x_i) via left fold
    acc=torch.zeros_like(pts[0])
    for i in range(pts.shape[0]):
        acc=mob_add(acc, mob_scalar(w[i].item(), pts[i:i+1], c).squeeze(0), c)
    return clamp_norm(acc.unsqueeze(0)).squeeze(0)
def frechet_bary(pts,w,c=1.0,iters=200):
    m=(w.unsqueeze(-1)*pts).sum(0); m=clamp_norm(m.unsqueeze(0)).squeeze(0)
    m=m.clone().requires_grad_(True); opt=torch.optim.Adam([m],lr=0.02)
    for _ in range(iters):
        opt.zero_grad(); mm=clamp_norm(m.unsqueeze(0))
        d=dist(mm.expand_as(pts),pts,c); loss=(w*d*d).sum(); loss.backward(); opt.step()
    return clamp_norm(m.detach().unsqueeze(0)).squeeze(0)
def run(N=12,D=6,c=1.0,trials=300):
    # test the two-point reduction identity used in Grok's proof
    res={'leftfold':{'assoc_resid':[], 'C_bound':[]}, 'frechet':{'assoc_resid':[], 'C_bound':[]}}
    for R in [0.5,0.9,0.99]:
        for t in range(trials):
            d=torch.randn(N,D); d=d/d.norm(dim=-1,keepdim=True)
            r=R*torch.rand(N,1)**(1.0/D); pts=d*r
            w=torch.rand(N); w=w/w.sum()
            # random split: S = retained (top-k by weight), rest discarded
            k=torch.randint(1,N,(1,)).item()
            idx=torch.topk(w,k).indices; mask=torch.zeros(N,dtype=torch.bool); mask[idx]=True
            mu=(w[~mask]).sum().item()  # discarded mass
            if mu<1e-4 or mu>1-1e-4: continue
            wS=w.clone(); wS[~mask]=0; wS=wS/wS.sum()  # retained renorm
            wD=w.clone(); wD[mask]=0; wD=wD/wD.sum()   # discarded renorm
            # geodesic diameter
            dia=0.0
            for i in range(N):
                dia=max(dia, dist(pts[i:i+1].expand_as(pts),pts,c).max().item())
            for name,bary in [('leftfold',leftfold_bary),('frechet',frechet_bary)]:
                A_full=bary(pts,w,c)
                p=bary(pts,wS,c)   # retained barycenter
                q=bary(pts,wD,c)   # discarded barycenter
                # Grok's claimed 2-point reduction: A = (1-mu)*_c p (+)_c mu *_c q
                pq=mob_add(-p,q,c)
                A_2pt=mob_add(p, mob_scalar(mu, pq.unsqueeze(0),c).squeeze(0), c)
                assoc_resid=dist(A_full.unsqueeze(0),A_2pt.unsqueeze(0),c).item()
                # also the actual bound quantity C = d(A_full, p)/((1-mu)*dia) ... but sparsity s=retained mass=1-mu
                dAp=dist(A_full.unsqueeze(0),p.unsqueeze(0),c).item()
                Cb=dAp/max(mu*dia,1e-9)  # claim: d(A,p) <= mu*dia  => Cb<=1
                res[name]['assoc_resid'].append(assoc_resid/max(dia,1e-9))
                res[name]['C_bound'].append(Cb)
    out={}
    for name in res:
        ar=res[name]['assoc_resid']; cb=res[name]['C_bound']
        out[name]={'assoc_resid_max':round(max(ar),5),'assoc_resid_mean':round(sum(ar)/len(ar),5),
                   'C_bound_max':round(max(cb),4),'C_bound_mean':round(sum(cb)/len(cb),4),'n':len(ar)}
        print(name,'-> 2pt-reduction relresid: max',round(max(ar),5),'mean',round(sum(ar)/len(ar),5),
              '| C=d(A,p)/(mu*diam): max',round(max(cb),4),'mean',round(sum(cb)/len(cb),4),'n',len(ar))
    return out
if __name__=='__main__':
    print('running associativity / two-point-reduction test')
    o=run()
    json.dump(o,open('results/mobius_assoc.json','w'),indent=2)
    print('INTERPRETATION: if assoc_resid ~ 0 -> Grok 2pt reduction holds (proof valid). If large -> proof INVALID.')
