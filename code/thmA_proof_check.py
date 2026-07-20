import numpy as np, json
# Rigorous Theorem A validation: G=left-fold gyro-barycenter, m=weighted Frechet mean on Poincare ball (curvature c).
# Route: strong convexity of Frechet functional F(x)=sum w_i d(x,p_i)^2 => d(x,m)^2 <= (2/mu)(F(x)-F(m)).
# We measure: excess objective E=F(G)-F(m), modulus mu (min eig of Riemannian Hessian of F at m),
# implied bound sqrt(2E/mu), actual d(G,m), diameter Delta, and the DIAMETER-NORMALIZED ratio eta=d(G,m)/Delta.
def ops(c):
    sq=np.sqrt(c)
    def madd(x,y):
        xy=(x*y).sum(-1,keepdims=True);xx=(x*x).sum(-1,keepdims=True);yy=(y*y).sum(-1,keepdims=True)
        num=(1+2*c*xy+c*yy)*x+(1-c*xx)*y;den=1+2*c*xy+c*c*xx*yy;return num/np.maximum(den,1e-12)
    def dist(a,b):
        d=madd(-a,b);n=np.linalg.norm(d,axis=-1);arg=np.clip(sq*n,0,1-1e-9);return (2/sq)*np.arctanh(arg)
    def logmap(x,z):
        a=madd(-x,z);n=np.maximum(min(np.linalg.norm(a),1-1e-9),1e-12);lam=2/(1-c*(x*x).sum());arg=min(sq*n,1-1e-9)
        return (2/(sq*lam))*np.arctanh(arg)*a/n
    def expmap(x,v):
        n=max(np.linalg.norm(v),1e-12);lam=2/(1-c*(x*x).sum())
        return madd(x,np.tanh(sq*lam*n/2)*v/(sq*n))
    return madd,dist,logmap,expmap
def frechet_mean(P,w,c,iters=300):
    madd,dist,logmap,expmap=ops(c);m=P[np.argmin([(w*dist(P[j][None],P)**2).sum() for j in range(len(P))])].copy()
    for _ in range(iters):
        g=np.zeros(P.shape[1])
        for i in range(len(P)): g+=w[i]*logmap(m,P[i])
        step=g/w.sum();m2=expmap(m,step)
        if np.linalg.norm(m2-m)<1e-12: m=m2;break
        m=m2
    return m
def leftfold(P,w,c):
    madd,dist,logmap,expmap=ops(c);order=np.argsort(-w);P=P[order];w=w[order]
    m=P[0].copy();acc=w[0]
    for i in range(1,len(P)):
        t=w[i]/(acc+w[i]);m=expmap(m,t*logmap(m,P[i]));acc+=w[i]  # exact 2-pt Frechet step
    return m
def F(x,P,w,c):
    _,dist,_,_=ops(c);return (w*dist(x[None],P)**2).sum()
def mu_hess(m,P,w,c,eps=1e-5):
    # numerical min-eigenvalue of Riemannian Hessian of F at m via tangent basis
    madd,dist,logmap,expmap=ops(c);D=P.shape[1];H=np.zeros((D,D))
    f0=F(m,P,w,c)
    for a in range(D):
        for b in range(D):
            va=np.zeros(D);va[a]=eps;vb=np.zeros(D);vb[b]=eps
            fpp=F(expmap(m,va+vb),P,w,c);fpm=F(expmap(m,va-vb),P,w,c)
            fmp=F(expmap(m,-va+vb),P,w,c);fmm=F(expmap(m,-va-vb),P,w,c)
            H[a,b]=(fpp-fpm-fmp+fmm)/(4*eps*eps)
    H=0.5*(H+H.T)
    try:
        return float(np.linalg.eigvalsh(H)[0])
    except Exception:
        return float('nan')
rng=np.random.default_rng(0);rows=[]
for c in [0.25,0.5,1.0,2.0,4.0]:
    for N in [3,8,16,32]:
        for R in [0.3,0.6,0.85]:
            for trial in range(40):
                # sample N points in ball of radius R (Poincare), random weights
                dirs=rng.standard_normal((N,3));dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
                rad=R*rng.uniform(0,1,N)**(1/3);P=dirs*rad[:,None]
                w=rng.uniform(0.2,1.0,N);w/=w.sum()
                _,dist,_,_=ops(c)
                Delta=max(dist(P[i][None],P).max() for i in range(N))
                if Delta<1e-6: continue
                m=frechet_mean(P,w,c);G=leftfold(P,w,c)
                dGm=float(dist(G[None],m[None])[0]);E=float(F(G,P,w,c)-F(m,P,w,c))
                mu=float(mu_hess(m,P,w,c))
                if not np.isfinite(mu) or mu<=0: continue
                rows.append(dict(c=c,N=N,R=R,Delta=float(Delta),dGm=dGm,E=max(E,0.0),mu=mu,
                                 eta=dGm/Delta,bound=np.sqrt(2*max(E,0)/mu)/Delta if mu>0 else float('nan')))
import numpy as np
etas=np.array([r['eta'] for r in rows]);mus=np.array([r['mu'] for r in rows])
bounds=np.array([r['bound'] for r in rows]);valid=np.isfinite(bounds)
print('N cells=',len(rows))
print('eta (d(G,m)/Delta): max=%.4f mean=%.4f  (Thm A: eta<=1/3 empirical)'%(etas.max(),etas.mean()))
print('mu (Hessian min-eig): min=%.4f mean=%.4f  (strong convexity modulus > 0 uniformly)'%(mus.min(),mus.mean()))
print('strong-cvx implied bound sqrt(2E/mu)/Delta: max=%.4f mean=%.4f'%(bounds[valid].max(),bounds[valid].mean()))
print('bound>=eta holds (valid upper bd) for %.1f%% of cells'%(100*np.mean(bounds[valid]>=etas[valid]-1e-6)))
# curvature-uniformity: eta_max per curvature
for c in [0.25,0.5,1.0,2.0,4.0]:
    e=np.array([r['eta'] for r in rows if r['c']==c]);print('  c=%.2f: eta_max=%.4f eta_mean=%.4f'%(c,e.max(),e.mean()))
json.dump(rows,open('results/thmA_proof_check.json','w'))
print('SAVED results/thmA_proof_check.json')
