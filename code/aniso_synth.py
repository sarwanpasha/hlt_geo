import numpy as np, json

def geomedian(X, w=None, iters=200, eps=1e-9):
    if w is None: w = np.ones(len(X))
    y = np.average(X, axis=0, weights=w)
    for _ in range(iters):
        d = np.linalg.norm(X - y, axis=1); d = np.maximum(d, eps)
        wd = w / d
        yn = (X * wd[:,None]).sum(0) / wd.sum()
        if np.linalg.norm(yn - y) < eps: y = yn; break
        y = yn
    return y

def coord_median(X): return np.median(X, axis=0)

def gwgm(X, conf, beta=3.0):
    med0 = geomedian(X, None)
    dist = np.linalg.norm(X - med0, axis=1)
    mad = np.median(np.abs(dist - np.median(dist))) + 1e-9
    gate = np.exp(-beta * dist / (mad*1.4826))
    return geomedian(X, conf*gate)

# Grok spec: Sigma = sigma^2 * ((1-rho)*I + rho*outer(u,u)), u = optical axis
def make_cov(rho, sigma, u=np.array([0.,0.,1.])):
    return sigma**2 * ((1-rho)*np.eye(3) + rho*np.outer(u,u))

def run(rho, p_out=0.4, n_in=600, n_out=400, trials=2000, seed=0, sigma=0.15, outlier_scale=6.0):
    rng = np.random.default_rng(seed)
    errs = {k:[] for k in ['coord','geo','gwgm']}
    Sig = make_cov(rho, sigma); L = np.linalg.cholesky(Sig + 1e-12*np.eye(3))
    for t in range(trials):
        theta = np.zeros(3)
        Xin = (rng.standard_normal((n_in,3)) @ L.T) + theta
        w_in = rng.uniform(0.5,1.0,n_in)
        Xout = theta + outlier_scale*sigma*rng.standard_normal((n_out,3))
        w_out = rng.uniform(2.0,5.0,n_out)  # adversarially high conf
        X = np.vstack([Xin,Xout]); w = np.concatenate([w_in,w_out])
        errs['coord'].append(np.linalg.norm(coord_median(X)-theta))
        errs['geo'].append(np.linalg.norm(geomedian(X,w)-theta))
        errs['gwgm'].append(np.linalg.norm(gwgm(X,w)-theta))
    return {k: float(np.median(v)) for k,v in errs.items()}

if __name__=='__main__':
    out={}
    for rho in [0.0,0.3,0.6,0.9]:
        r=run(rho)
        rg=100*(r['coord']-r['geo'])/r['coord']; rw=100*(r['coord']-r['gwgm'])/r['coord']
        out[f'rho_{rho}']={**r,'geo_vs_coord_%':rg,'gwgm_vs_coord_%':rw}
        print(f"rho={rho}: coord={r['coord']:.4f} geo={r['geo']:.4f} gwgm={r['gwgm']:.4f} | geo {rg:+.1f}% | gwgm {rw:+.1f}%")
    # Grok success criterion check
    c=out
    crit0 = c['rho_0.0']['gwgm_vs_coord_%'] >= -5.0
    crit3 = c['rho_0.3']['gwgm_vs_coord_%'] >= 10.0
    crit6 = c['rho_0.6']['gwgm_vs_coord_%'] >= 15.0
    crit9 = c['rho_0.9']['gwgm_vs_coord_%'] >= 15.0
    out['CRITERIA']={'rho0_within5%':crit0,'rho0.3_ge10%':crit3,'rho0.6_ge15%':crit6,'rho0.9_ge15%':crit9,
                     'PASS': bool(crit0 and crit3 and crit6 and crit9)}
    print("CRITERIA:", out['CRITERIA'])
    json.dump(out, open('<PROJECT_ROOT>/results/aniso_synth.json','w'), indent=2); print("SAVED")
