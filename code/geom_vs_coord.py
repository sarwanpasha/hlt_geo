import numpy as np, json, sys
sys.path.insert(0,'code')
from aggregators import dense_fuse, b_median, b_geomedian, gwgm

# ---- M-estimators (Huber / Tukey IRLS), matching mest_baselines convention ----
def huber(X,w,c=1.345,it=50):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9
        s=np.median(d)+1e-9
        u=d/s; wt=np.where(u<=c,1.0,c/u)*w
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-8: m=nm; break
        m=nm
    return m
def tukey(X,w,c=4.685,it=50):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9
        s=np.median(d)+1e-9
        u=d/s; wt=np.where(u<=c,(1-(u/c)**2)**2,0.0)*w
        if wt.sum()<=0: break
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-8: m=nm; break
        m=nm
    return m
print('defs ok')

METHODS = {
  'dense_mean':  lambda X,w: dense_fuse(X,w),
  'coord_med':   lambda X,w: b_median(X,w),
  'huber':       lambda X,w: huber(X,w),
  'tukey':       lambda X,w: tukey(X,w),
  'geomedian':   lambda X,w: b_geomedian(X,w),
  'gated(ours)': lambda X,w: gwgm(X,w),
}

def run_cell(N, eps, sigma, D, mode, rng, trials):
    # true point at origin (R^3). N views. eps frac are outliers displaced by
    # magnitude D in direction determined by 'mode'. inliers ~ N(0, sigma^2 I).
    errs = {k:[] for k in METHODS}
    n_out = int(round(eps*N))
    for _ in range(trials):
        X = rng.normal(0, sigma, size=(N,3))
        w = np.ones(N)  # equal confidences (unweighted stress test)
        if n_out>0:
            if mode=='axis':
                dirv = np.zeros(3); dirv[0]=1.0            # axis-aligned
            elif mode=='diag':
                dirv = np.ones(3)/np.sqrt(3.0)            # body diagonal
            elif mode=='rand':
                v = rng.normal(size=3); dirv = v/np.linalg.norm(v)  # random dir
            elif mode=='randmix':
                dirv = None                                # each outlier its own random dir
            idx = rng.choice(N, n_out, replace=False)
            for j in idx:
                if dirv is None:
                    v=rng.normal(size=3); dv=v/np.linalg.norm(v)
                else:
                    dv=dirv
                X[j] = dv*D + rng.normal(0,sigma,size=3)
        for k,f in METHODS.items():
            est=f(X,w); errs[k].append(np.linalg.norm(est))
    return {k: float(np.median(v)) for k,v in errs.items()}

def main():
    rng=np.random.RandomState(20260719)
    N=12; sigma=0.02; D=0.5; trials=800
    modes=['axis','diag','rand','randmix']
    epss=[0.1,0.2,0.3,0.4]
    out={'config':{'N':N,'sigma':sigma,'D':D,'trials':trials,
                   'note':'true=origin R^3; median 3D error; equal weights'},
         'results':{}}
    for mode in modes:
        out['results'][mode]={}
        for eps in epss:
            r=run_cell(N,eps,sigma,D,mode,rng,trials)
            out['results'][mode][f'{eps:.1f}']=r
            print(mode, f'eps={eps:.1f}', {k:round(v,4) for k,v in r.items()})
    json.dump(out, open('results/geom_vs_coord.json','w'), indent=2)
    print('SAVED results/geom_vs_coord.json')

if __name__=='__main__':
    main()
