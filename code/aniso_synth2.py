import numpy as np, json
from aniso_synth import geomedian, coord_median, gwgm

# PI variant: correlated covariance along a SLANTED direction so Sigma is NON-diagonal
def make_cov_slant(rho, sigma, u):
    u = u/np.linalg.norm(u)
    return sigma**2 * ((1-rho)*np.eye(3) + rho*3.0*np.outer(u,u))

def run(u, rho, n_in=600, n_out=400, trials=2000, seed=0, sigma=0.15, outlier_scale=6.0):
    rng = np.random.default_rng(seed)
    errs = {k:[] for k in ['coord','geo','gwgm']}
    Sig = make_cov_slant(rho, sigma, u); L = np.linalg.cholesky(Sig + 1e-12*np.eye(3))
    for t in range(trials):
        theta = np.zeros(3)
        Xin = (rng.standard_normal((n_in,3)) @ L.T) + theta
        w_in = rng.uniform(0.5,1.0,n_in)
        Xout = theta + outlier_scale*sigma*rng.standard_normal((n_out,3))
        w_out = rng.uniform(2.0,5.0,n_out)
        X = np.vstack([Xin,Xout]); w = np.concatenate([w_in,w_out])
        errs['coord'].append(np.linalg.norm(coord_median(X)-theta))
        errs['geo'].append(np.linalg.norm(geomedian(X,w)-theta))
        errs['gwgm'].append(np.linalg.norm(gwgm(X,w)-theta))
    return {k: float(np.median(v)) for k,v in errs.items()}

if __name__=='__main__':
    out={}
    u = np.array([1.,1.,1.])  # slanted -> NON-diagonal Sigma (true cross-coord correlation)
    for rho in [0.0,0.3,0.6,0.9]:
        r=run(u,rho)
        rg=100*(r['coord']-r['geo'])/r['coord']; rw=100*(r['coord']-r['gwgm'])/r['coord']
        out[f'rho_{rho}']={**r,'geo_vs_coord_%':rg,'gwgm_vs_coord_%':rw}
        Sig=make_cov_slant(rho,0.15,u); offdiag=np.abs(Sig-np.diag(np.diag(Sig))).max()
        print(f"rho={rho}: coord={r['coord']:.4f} geo={r['geo']:.4f} gwgm={r['gwgm']:.4f} | geo {rg:+.1f}% | gwgm {rw:+.1f}% | maxoffdiag={offdiag:.4f}")
    json.dump(out, open('<PROJECT_ROOT>/results/aniso_synth2.json','w'), indent=2); print("SAVED2")
