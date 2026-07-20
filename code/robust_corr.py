import numpy as np, json, sys
sys.path.insert(0,'code')
from aggregators import dense_fuse, b_median, b_geomedian, gwgm
def huber(X,w,c=1.345,it=50):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; s=np.median(d)+1e-9
        u=d/s; wt=np.where(u<=c,1.0,c/u)*w
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-8: m=nm; break
        m=nm
    return m
def tukey(X,w,c=4.685,it=50):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; s=np.median(d)+1e-9
        u=d/s; wt=np.where(u<=c,(1-(u/c)**2)**2,0.0)*w
        if wt.sum()<=0: break
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-8: m=nm; break
        m=nm
    return m
METH={'dense_mean':lambda X,w:dense_fuse(X,w),'coord_med':lambda X,w:b_median(X,w),
      'huber':lambda X,w:huber(X,w),'tukey':lambda X,w:tukey(X,w),
      'geomedian':lambda X,w:b_geomedian(X,w),'gated(ours)':lambda X,w:gwgm(X,w)}
def rand_rot(rng):
    A=rng.normal(size=(3,3)); Q,Rr=np.linalg.qr(A); Q=Q*np.sign(np.diag(Rr))
    return Q
def run_cell(rho,oscale,p_out,rng,trials=600,n=16,sigma=0.02):
    errs={k:[] for k in METH}; n_out=int(round(p_out*n))
    for _ in range(trials):
        Q=rand_rot(rng)                       # random correlation axis (NOT axis-aligned)
        lam=np.array([1.0,1.0-0.95*rho,1.0-0.95*rho]) # elongated along Q[:,0]
        Sig=(Q*(sigma**2*lam))@Q.T
        L=np.linalg.cholesky(Sig+1e-12*np.eye(3))
        X=(rng.standard_normal((n,3))@L.T)
        w=rng.uniform(0.5,1.0,n)
        if n_out>0:
            idx=rng.choice(n,n_out,replace=False)
            X[idx]=oscale*sigma*rng.standard_normal((n_out,3))  # wide isotropic outliers
            w[idx]=rng.uniform(0.5,1.0,n_out)
        for k,f in METH.items(): errs[k].append(np.linalg.norm(f(X,w)))
    return {k:float(np.median(v)) for k,v in errs.items()}
def main():
    rng=np.random.RandomState(4242)
    out={'config':{'n':16,'sigma':0.02,'trials':600,'note':'random-rotated correlated inliers + wide isotropic outliers; median 3D err; true=origin'},'results':{}}
    for rho in [0.5,0.7,0.9]:
        for osc in [4.0,6.0,8.0]:
            for p in [0.2,0.35]:
                key=f'rho{rho}_osc{osc}_p{p}'
                r=run_cell(rho,osc,p,rng)
                out['results'][key]=r
                print(key,{k:round(v,4) for k,v in r.items()})
    json.dump(out,open('results/robust_corr.json','w'),indent=2)
    print('SAVED results/robust_corr.json')
main()
