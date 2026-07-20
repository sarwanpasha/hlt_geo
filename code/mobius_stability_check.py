import torch, json, math
torch.manual_seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
EPS = 1e-7

def clamp_norm(x, maxnorm):
    n = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    factor = torch.clamp(maxnorm / n, max=1.0)
    return x * factor

def mob_add(x, y, c=1.0):
    # Mobius addition in Poincare ball of curvature -c
    x2 = (x*x).sum(-1, keepdim=True)
    y2 = (y*y).sum(-1, keepdim=True)
    xy = (x*y).sum(-1, keepdim=True)
    num = (1 + 2*c*xy + c*y2)*x + (1 - c*x2)*y
    den = 1 + 2*c*xy + (c**2)*x2*y2
    return num / den.clamp_min(EPS)

def mob_scalar(r, x, c=1.0):
    # r *_c x  (Mobius scalar multiplication)
    xn = x.norm(dim=-1, keepdim=True).clamp_min(EPS)
    sc = math.sqrt(c)
    a = torch.tanh(r * torch.atanh((sc*xn).clamp(max=1-1e-6))) / (sc)
    return a * (x / xn)

def dist(x, y, c=1.0):
    # geodesic distance in Poincare ball
    sc = math.sqrt(c)
    diff = mob_add(-x, y, c)
    dn = diff.norm(dim=-1).clamp(max=(1-1e-6)/sc)
    return (2.0/sc) * torch.atanh((sc*dn).clamp(max=1-1e-6))
def gyro_mean(pts, w, c=1.0, iters=50):
    # Frechet-style weighted mean via gradient descent on sum w_i d(m,pt_i)^2
    # pts: (N,D), w: (N,) summing to 1. Returns (D,)
    m = (w.unsqueeze(-1)*pts).sum(0)
    m = clamp_norm(m.unsqueeze(0), 0.999).squeeze(0)
    m = m.clone().requires_grad_(True)
    opt = torch.optim.Adam([m], lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        mm = clamp_norm(m.unsqueeze(0), 0.9999)
        d = dist(mm.expand_as(pts), pts, c)
        loss = (w * d*d).sum()
        loss.backward()
        opt.step()
    return clamp_norm(m.detach().unsqueeze(0), 0.9999).squeeze(0)
def sample_ball(N, D, R):
    # sample N points with norms up to R (R<1)
    d = torch.randn(N, D)
    d = d / d.norm(dim=-1, keepdim=True)
    r = R * torch.rand(N,1)**(1.0/D)
    return d * r

def diam(pts, c=1.0):
    N = pts.shape[0]
    mx = 0.0
    for i in range(N):
        dd = dist(pts[i:i+1].expand_as(pts), pts, c)
        mx = max(mx, dd.max().item())
    return mx

def run(N=64, D=8, c=1.0, trials=20):
    out = []
    for R in [0.3, 0.6, 0.85, 0.95, 0.99, 0.999]:
        for s in [0.25, 0.5, 0.75, 0.9]:
            worst = 0.0
            worst_ratio = 0.0
            for t in range(trials):
                pts = sample_ball(N, D, R)
                w = torch.rand(N); w = w/w.sum()
                full = gyro_mean(pts, w, c)
                k = max(1, int(round(s*N)))
                idx = torch.topk(w, k).indices
                ws = w[idx]; ws = ws/ws.sum()
                sparse = gyro_mean(pts[idx], ws, c)
                dm = dist(full.unsqueeze(0), sparse.unsqueeze(0), c).item()
                dia = diam(pts, c)
                bound = dia * (1.0 - s)
                ratio = dm / max(bound, 1e-9)
                if dm > worst: worst = dm
                if ratio > worst_ratio: worst_ratio = ratio
            out.append(dict(R=R, s=s, worst_dm=round(worst,4), diam_bound_factor=round((1-s),3), worst_ratio_C=round(worst_ratio,4)))
            print(f"R={R:.3f} s={s:.2f} worst_dm={worst:.4f} worst_C(ratio)={worst_ratio:.4f}")
    return out

if __name__ == '__main__':
    print('device', dev)
    res = run()
    json.dump(res, open('results/mobius_stability.json','w'), indent=2)
    Cs = [r['worst_ratio_C'] for r in res]
    print('MAX empirical C across all (R,s):', round(max(Cs),4))
    # check monotonic blowup near boundary
    byR = {}
    for r in res:
        byR.setdefault(r['R'], []).append(r['worst_ratio_C'])
    for R in sorted(byR):
        print(f'  R={R}: maxC={max(byR[R]):.4f}')
