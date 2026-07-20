import torch, math, json
torch.manual_seed(2)
EPS=1e-9
def clamp_norm(x,mn=0.999999):
    n=x.norm(dim=-1,keepdim=True); f=(mn/n).clamp(max=1.0); return x*f
def mob_add(x,y,c=1.0):
    x2=(x*x).sum(-1,keepdim=True); y2=(y*y).sum(-1,keepdim=True); xy=(x*y).sum(-1,keepdim=True)
    num=(1+2*c*xy+c*y2)*x+(1-c*x2)*y; den=1+2*c*xy+c*c*x2*y2
    return num/den.clamp_min(EPS)
def mob_scalar(r,x,c=1.0):
    xn=x.norm(dim=-1,keepdim=True).clamp_min(EPS); sc=math.sqrt(c)
    a=torch.tanh(r*torch.atanh((sc*xn).clamp(max=1-1e-7)))/sc
    return a*(x/xn)
def dist(x,y,c=1.0):
    sc=math.sqrt(c); d=mob_add(-x,y,c); dn=d.norm(dim=-1).clamp(max=(1-1e-7)/sc)
    return (2.0/sc)*torch.atanh((sc*dn).clamp(max=1-1e-7))
def leftfold(pts,w,c=1.0):
    acc=torch.zeros_like(pts[0])
    for i in range(pts.shape[0]):
        acc=mob_add(acc, mob_scalar(w[i].item(), pts[i:i+1], c).squeeze(0), c)
    return acc
def frechet(pts,w,c=1.0,iters=500):
    m=leftfold(pts,w,c).clone().requires_grad_(True)
    opt=torch.optim.Adam([m],lr=0.02)
    for _ in range(iters):
        opt.zero_grad(); mm=clamp_norm(m.unsqueeze(0))
        d=dist(mm.expand_as(pts),pts,c); loss=(w*d*d).sum(); loss.backward(); opt.step()
    return clamp_norm(m.detach().unsqueeze(0)).squeeze(0)
def diam(pts,c=1.0):
    N=pts.shape[0]; mx=0.0
    for i in range(N):
        mx=max(mx, dist(pts[i:i+1].expand_as(pts),pts,c).max().item())
    return mx
def sample_ball(N,D,R):
    x=torch.randn(N,D); x=x/x.norm(dim=-1,keepdim=True)
    r=torch.rand(N)**(1.0/D)*R
    return clamp_norm(x*r.unsqueeze(-1), mn=R)
def run():
    c=1.0; trials=150
    Rs=[0.3,0.6,0.9,0.99,0.999]; Ns=[3,8,16,32,64]
    outR={}; outN={}
    for R in Rs:
        N=16; g=[]
        for t in range(trials):
            pts=sample_ball(N,6,R); w=torch.rand(N); w=w/w.sum()
            G=leftfold(pts,w,c); m=frechet(pts,w,c); Dl=max(diam(pts,c),EPS)
            g.append(dist(G.unsqueeze(0),m.unsqueeze(0),c).item()/Dl)
        outR[f'R{R}']={'eta_max':round(max(g),4),'eta_mean':round(sum(g)/len(g),4)}
    for N in Ns:
        R=0.9; g=[]
        for t in range(trials):
            pts=sample_ball(N,6,R); w=torch.rand(N); w=w/w.sum()
            G=leftfold(pts,w,c); m=frechet(pts,w,c); Dl=max(diam(pts,c),EPS)
            g.append(dist(G.unsqueeze(0),m.unsqueeze(0),c).item()/Dl)
        outN[f'N{N}']={'eta_max':round(max(g),4),'eta_mean':round(sum(g)/len(g),4)}
    res={'gap_dG_m_over_diam__scanR_N16':outR,'gap_dG_m_over_diam__scanN_R0.9':outN}
    json.dump(res,open('results/gyro_frechet_gap.json','w'),indent=2)
    print(json.dumps(res,indent=2))
if __name__=='__main__':
    print('gyro-Frechet gap eta = d(G,m)/diam : test universal bound vs R and N'); run()
