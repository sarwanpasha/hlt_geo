import numpy as np, json
def wgeomedian(X,w,it=300):
    m=np.average(X,axis=0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-12; wt=w/d
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-11: m=nm; break
        m=nm
    return m
def run(eps,s,rho,beta=4.0,n=600,reps=12):
    A=[];M=[];Eff=[];B=[]
    for r in range(reps):
        rng=np.random.RandomState(r)
        nin=int(round(n*(1-eps))); nout=n-nin
        Xin=rng.randn(nin,3)
        madin=np.median(np.linalg.norm(Xin-np.median(Xin,0),axis=1))+1e-9
        Xin=Xin/madin
        Xout=rng.randn(nout,3)*0.15+np.array([s,0,0])
        X=np.vstack([Xin,Xout]); w=np.ones(n); w[nin:]=rho
        a=wgeomedian(X,np.ones(n))
        dist=np.linalg.norm(X-a,axis=1); mad=np.median(dist)+1e-9
        wg=w*np.exp(-beta*dist/mad); est=wgeomedian(X,wg)
        A.append(a[0]); M.append(mad); Eff.append(wg[nin:].sum()/wg.sum()); B.append(np.linalg.norm(est))
    return np.mean(A),np.mean(M),np.mean(Eff),np.mean(B),np.std(B)
if __name__=="__main__":
    beta=4.0; rho=4.0
    OUT={}
    # For each eps, sweep s, find hazard band [d_minus,d_plus] where bias exceeds
    # half its peak; compare to TIGHT prediction using the MAD-inflation model:
    #   d_plus_tight : smallest s>peak where measured eps_eff < 1/2 * eps_eff(peak)  (gate wins)
    # theory-predicted d_plus using inflated-MAD closed form:
    #   eps_eff(s)=A e^{-beta (s-a)/MAD}/(A e^{-beta(s-a)/MAD}+(1-eps)), A=eps*rho
    for eps in [0.35,0.40,0.45]:
        svals=np.arange(0.5,10.01,0.5)
        rows=[]
        for s in svals:
            a,mad,eff,bias,sd=run(eps,float(s),rho,beta)
            dg=s-a
            eff_naive=eps*rho*np.exp(-beta*s)/(eps*rho*np.exp(-beta*s)+(1-eps))          # MAD=1 naive
            eff_infl =eps*rho*np.exp(-beta*dg/mad)/(eps*rho*np.exp(-beta*dg/mad)+(1-eps)) # inflated MAD
            rows.append((float(s),float(a),float(mad),float(eff),float(eff_naive),float(eff_infl),float(bias),float(sd)))
        biases=[r[6] for r in rows]; pk=int(np.argmax(biases)); peak=biases[pk]
        # band: contiguous s where bias>=0.5*peak
        lo=hi=svals[pk]
        for i in range(pk,-1,-1):
            if biases[i]>=0.5*peak: lo=svals[i]
            else: break
        for i in range(pk,len(svals)):
            if biases[i]>=0.5*peak: hi=svals[i]
            else: break
        OUT[f"eps{eps}"]=dict(rows=rows,peak_s=float(svals[pk]),peak_bias=float(peak),
                              d_minus=float(lo),d_plus=float(hi))
        print(f"=== eps={eps} peak s={svals[pk]} bias={peak:.3f} band=[{lo},{hi}] ===")
        print(" s   anchor  mad   eff   eff_naive eff_infl bias")
        for r in rows:
            print(f'{r[0]:<4}{r[1]:<8.3f}{r[2]:<6.3f}{r[3]:<6.3f}{r[4]:<10.4f}{r[5]:<9.4f}{r[6]:.3f}')
    json.dump(OUT,open("results/thm1_boundaries.json","w"),indent=2)
