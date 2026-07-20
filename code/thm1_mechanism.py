import numpy as np, json
def wgeomedian(X,w,it=300):
    m=np.average(X,axis=0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-12; wt=w/d
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-11: m=nm; break
        m=nm
    return m
def diag(eps,s,rho,beta=4.0,n=600,reps=10):
    A=[];M=[];B=[];Eff=[]
    for r in range(reps):
        rng=np.random.RandomState(r)
        nin=int(round(n*(1-eps))); nout=n-nin
        Xin=rng.randn(nin,3)
        madin=np.median(np.linalg.norm(Xin-np.median(Xin,0),axis=1))+1e-9
        Xin=Xin/madin
        dirn=np.array([1.,0,0]); Xout=rng.randn(nout,3)*0.15+s*dirn
        X=np.vstack([Xin,Xout]); w=np.ones(n); w[nin:]=rho
        a=wgeomedian(X,np.ones(n))          # anchor
        dist=np.linalg.norm(X-a,axis=1); mad=np.median(dist)+1e-9
        wg=w*np.exp(-beta*dist/mad)
        est=wgeomedian(X,wg)
        # effective post-gate ghost mass fraction
        eff=wg[nin:].sum()/wg.sum()
        A.append(a[0]); M.append(mad); B.append(np.linalg.norm(est)); Eff.append(eff)
    return (float(np.mean(A)),float(np.mean(M)),float(np.mean(B)),
            float(np.std(B)),float(np.mean(Eff)))
if __name__=="__main__":
    out={}; beta=4.0; eps=0.45; rho=4.0
    rows=[]
    for s in [0.5,1,1.5,2,2.5,3,3.5,4,5,6,8,10]:
        ax,mad,bias,sd,eff=diag(eps,s,rho,beta)
        # closed-form prediction using MEASURED anchor+mad:
        # ghost sits at (s-ax) from anchor along axis; inliers ~ at ax
        dg=abs(s-ax)                        # ghost dist from anchor
        eff_pred=eps*rho*np.exp(-beta*dg/mad)/(eps*rho*np.exp(-beta*dg/mad)+(1-eps))
        rows.append(dict(s=s,anchor=round(ax,3),mad=round(mad,3),
                    eff_meas=round(eff,4),eff_pred=round(eff_pred,4),
                    bias=round(bias,3),sd=round(sd,3)))
    out["rows"]=rows
    peak=max(rows,key=lambda z:z["bias"])
    out["peak"]=peak
    json.dump(out,open("results/thm1_mechanism.json","w"),indent=2)
    print("s   anchor  mad   eff_meas eff_pred  bias   sd")
    for z in rows:
        print(f'{z["s"]:<4}{z["anchor"]:<8}{z["mad"]:<6}{z["eff_meas"]:<9}{z["eff_pred"]:<9}{z["bias"]:<7}{z["sd"]}')
    print("PEAK",peak)
