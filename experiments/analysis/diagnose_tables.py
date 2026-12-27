"""Synthetic diagnostics for the Table VII / Table VIII losses (no raw clusters were saved in the repo)."""
import sys, numpy as np, json
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from hltgeo import upgraded_estimators as U
out={}
# ---------- gate aggressiveness of original GWGM on clean Gaussian data ----------
rng=np.random.default_rng(0)
frac=[]; wshare=[]
for t in range(2000):
    N=24; X=rng.normal(0,0.02,(N,3))
    m0=U.wgeomedian(X); d=np.linalg.norm(X-m0,axis=1); s=np.median(d)+1e-6
    g=np.exp(-4*d/s)
    o=np.argsort(d)
    cs=np.cumsum(g[o])/g.sum()
    frac.append(np.searchsorted(cs,0.9)+1)  # how many closest points carry 90% of gate mass
    wshare.append(g[d>s].sum()/g.sum())     # gate mass on the outer half of the points
print('original GWGM gate exp(-4 r/s): median # of closest points carrying 90% of gate mass (N=24):', np.median(frac))
print('  share of gate mass on points beyond the median residual:', np.median(wshare))
out['gwgm_gate_points_for_90pct_mass']=float(np.median(frac)); out['gwgm_gate_mass_beyond_median']=float(np.median(wshare))

# ---------- natural-like clusters: cell mixes neighbouring pixels + small fraction of moderate outliers ----------
def natural_like(rng, n=20, sigma=0.02, cell=0.03, p_bad=0.0, bad_scale=0.08, informative=True):
    # surface points inside an 8x8 pixel cell: lateral spread 'cell', depth noise sigma
    X=np.zeros((n,3)); X[:,0]=rng.uniform(-cell,cell,n); X[:,1]=rng.uniform(-cell,cell,n); X[:,2]=rng.normal(0,sigma,n)
    err=np.linalg.norm(X[:,2:3],axis=1)
    w=(np.exp(-err/(2*sigma))*rng.lognormal(0,0.4,n)+0.05) if informative else rng.lognormal(0,0.8,n)
    if p_bad>0:
        k=max(1,int(round(p_bad*n))); idx=rng.choice(n,k,replace=False)
        X[idx]+=rng.normal(0,bad_scale,(k,3))
    target=np.zeros(3)  # GT of the reference pixel ~ cell centre
    return X,w,target
M={**U.baselines(), **U.make_variants()}
print('\nnatural-like cell mixtures (median L2 to reference-pixel GT):')
for name,kw in [('clean cell',dict()),('clean cell, uninformative conf',dict(informative=False)),
                ('10% moderate outliers',dict(p_bad=0.10)),('20% moderate outliers',dict(p_bad=0.20)),
                ('6% coherent moderate group',dict(p_bad=0.06,bad_scale=0.05))]:
    res={}
    for m,f in M.items():
        es=[]
        for i in range(400):
            X,w,g=natural_like(np.random.default_rng(500+i),**kw)
            es.append(np.linalg.norm(f(X,w)-g))
        res[m]=float(np.median(es))
    out['natural_like/'+name]=res
    print(f' [{name}] '+', '.join(f'{m}={res[m]:.4f}' for m in ['Confidence mean','Huber','Coord. median','Original GWGM','Original CGM','FT-Mean','TC-GWGM','Core-FT-WGM']))

# ---------- estpose-like: per-view pose error offsets + mixed pixel-bin cells, similarity alignment ----------
def umeyama(src,dst):
    ms=src.mean(0); md=dst.mean(0); S=src-ms; D=dst-md
    C=D.T@S/len(src); Uu,d,Vt=np.linalg.svd(C); R=Uu@Vt
    if np.linalg.det(R)<0: Uu[:,-1]*=-1; R=Uu@Vt
    s=d.sum()/((S**2).sum()/len(src)); t=md-s*R@ms
    return s,R,t
rng=np.random.default_rng(3)
res={m:[] for m in M}
for trial in range(30):
    nviews=12
    # per-view pose error: translation offset (systematic per view) in estimated frame
    offs=rng.normal(0,0.25,(nviews,3))
    fused={m:[] for m in M}; gts=[]
    for c in range(150):
        g=rng.uniform(-1,1,3)*np.array([1,1,0.5])+np.array([0,0,2])
        lst=[]; ws=[]
        for v in range(nviews):
            k=rng.integers(1,4)
            for _ in range(k):
                # prediction noise + per-view pose offset + occasional gross failure
                x=g+rng.normal(0,0.03,3)+offs[v]
                ww=rng.uniform(1,3)
                if rng.random()<0.15:
                    x=x+rng.normal(0,0.4,3)
                lst.append(x); ws.append(ww)
        X=np.array(lst); w=np.array(ws)
        gts.append(g)
        for m,f in M.items(): fused[m].append(f(X,w))
    gts=np.array(gts)
    for m in M:
        F=np.array(fused[m])
        s,R,t=umeyama(F,gts); Fa=(s*(R@F.T)).T+t; r=np.linalg.norm(Fa-gts,axis=1)
        keep=r<=np.quantile(r,0.8); s,R,t=umeyama(F[keep],gts[keep]); Fa=(s*(R@F.T)).T+t; r=np.linalg.norm(Fa-gts,axis=1)
        res[m].append(np.sqrt((r**2).mean()))
out['estpose_like_rmse']={m:float(np.mean(v)) for m,v in res.items()}
print('\nestpose-like simulation (per-view pose offsets 0.25, 15% gross failures, RMSE after per-method similarity alignment):')
for m in sorted(res,key=lambda m: np.mean(res[m])): print(f'  {m:18s} {np.mean(res[m]):.4f}')
os.makedirs(os.path.join(_ROOT,'results','upgraded_design'),exist_ok=True)
json.dump(out,open(os.path.join(_ROOT,'results','upgraded_design','diagnose_tables.json'),'w'),indent=2)
