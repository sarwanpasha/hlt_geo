import torch, math, json
torch.manual_seed(1)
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
    # left-fold iterated Moebius gyro-barycenter G(alpha)
    acc=torch.zeros_like(pts[0])
    for i in range(pts.shape[0]):
        acc=mob_add(acc, mob_scalar(w[i].item(), pts[i:i+1], c).squeeze(0), c)
    return acc
def diam(pts,c=1.0):
    N=pts.shape[0]; mx=0.0
    for i in range(N):
        mx=max(mx, dist(pts[i:i+1].expand_as(pts),pts,c).max().item())
    return mx
def sample_ball(N,D,R):
    # sample so max intrinsic radius from origin ~ R (place in coord ball then scale)
    x=torch.randn(N,D); x=x/x.norm(dim=-1,keepdim=True)  # directions
    r=torch.rand(N)**(1.0/D)*R  # coord radii up to R
    return clamp_norm(x*r.unsqueeze(-1), mn=R)
def run():
    c=1.0; trials=200
    Rs=[0.3,0.6,0.9,0.99,0.999]; Ns=[3,8,16,32,64]
    # scan over R (fix N=16), and over N (fix R=0.9)
    outR={}; outN={}
    for R in Rs:
        N=16; cs=[]
        for t in range(trials):
            pts=sample_ball(N,6,R)
            w=torch.rand(N); w=w/w.sum()
            G=leftfold(pts,w,c); Dl=diam(pts,c)
            order=torch.argsort(w,descending=True)
            keep=[]; acc=0.0
            for idx in order:
                keep.append(idx.item()); acc+=w[idx].item()
                if acc>=0.7: break
            mask=torch.zeros(N,dtype=torch.bool); mask[keep]=True
            wS=w.clone(); wS[~mask]=0.0; wS=wS/wS.sum()
            GS=leftfold(pts,wS,c)
            s=acc; denom=max((1-s)*Dl,EPS)
            cs.append(dist(G.unsqueeze(0),GS.unsqueeze(0),c).item()/denom)
        outR[f'R{R}']={'maxC':round(max(cs),4),'meanC':round(sum(cs)/len(cs),4),
                       'sinh_pred':round(math.sinh(R/math.sqrt(1-min(R,0.999)**2) if R<1 else 5),3)}
    for N in Ns:
        R=0.9; cs=[]
        for t in range(trials):
            pts=sample_ball(N,6,R)
            w=torch.rand(N); w=w/w.sum()
            G=leftfold(pts,w,c); Dl=diam(pts,c)
            order=torch.argsort(w,descending=True)
            keep=[]; acc=0.0
            for idx in order:
                keep.append(idx.item()); acc+=w[idx].item()
                if acc>=0.7: break
            mask=torch.zeros(N,dtype=torch.bool); mask[keep]=True
            wS=w.clone(); wS[~mask]=0.0; wS=wS/wS.sum()
            GS=leftfold(pts,wS,c)
            s=acc; denom=max((1-s)*Dl,EPS)
            cs.append(dist(G.unsqueeze(0),GS.unsqueeze(0),c).item()/denom)
        outN[f'N{N}']={'maxC':round(max(cs),4),'meanC':round(sum(cs)/len(cs),4),
                       'cosh_pow_pred':round(math.cosh(0.9)**(N-1),2)}
    res={'scan_over_R_fixN16':outR,'scan_over_N_fixR0.9':outN}
    json.dump(res,open('results/gyro_defect_scan.json','w'),indent=2)
    print(json.dumps(res,indent=2))
if __name__=='__main__':
    print('gyro-defect scan: C vs R (test sinh growth) and C vs N (test cosh^N growth)'); run()
