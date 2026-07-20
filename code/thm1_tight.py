import numpy as np, json

def wgeomedian(X,w,it=200):
    m=np.average(X,axis=0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-12; wt=w/d
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-10: m=nm; break
        m=nm
    return m

def gwgm(X,w,beta=4.0):
    a=wgeomedian(X,np.ones(len(X)))
    dist=np.linalg.norm(X-a,axis=1); mad=np.median(dist)+1e-9
    wg=w*np.exp(-beta*dist/mad)
    if wg.sum()<=0: wg=np.exp(-beta*dist/mad)+1e-9
    return wgeomedian(X,wg)

def experiment(eps,s,rho,beta=4.0,n=400,reps=8):
    biases=[]
    for r in range(reps):
        rng=np.random.RandomState(r)
        nin=int(round(n*(1-eps))); nout=n-nin; dim=3
        Xin=rng.randn(nin,dim)
        madin=np.median(np.linalg.norm(Xin-np.median(Xin,0),axis=1))+1e-9
        Xin=Xin/madin
        direction=np.zeros(dim); direction[0]=1.0
        Xout=rng.randn(nout,dim)*0.15+s*direction
        X=np.vstack([Xin,Xout]); w=np.ones(n); w[nin:]=rho
        biases.append(np.linalg.norm(gwgm(X,w,beta=beta)))
    return float(np.mean(biases)),float(np.std(biases))

if __name__=="__main__":
    out={}
    # ---- (A) validate closed-form effective ghost mass vs measured bias ----
    # theory: eps_eff(s)=eps*rho*exp(-beta s)/(eps*rho*exp(-beta s)+(1-eps))
    # geo-median bias stays ~0 while eps_eff<1/2 (breakdown), and the
    # ghost pulls the estimate only in an intermediate window.
    beta=4.0; eps=0.45; rho=4.0
    svals=[0.5,1.0,1.5,2.0,2.5,3.0,3.5,4.0,5.0,6.0,8.0]
    curve=[]
    for s in svals:
        b,sd=experiment(eps,s,rho,beta=beta)
        eeff=eps*rho*np.exp(-beta*s)/(eps*rho*np.exp(-beta*s)+(1-eps))
        curve.append(dict(s=s,bias=b,sd=sd,eps_eff=float(eeff)))
    out["capture_curve"]=curve
    peak=max(curve,key=lambda z:z["bias"])
    out["peak_s"]=peak["s"]; out["peak_bias"]=peak["bias"]

    # ---- (B) tight band boundaries: solve eps_eff(s)=1/2 for near boundary,
    #      and worst-case bias bound = max over s of s*eps_eff/(1-eps_eff) proxy
    # near boundary d_minus: smallest s where the anchor itself is safe
    # (unweighted geo-median has 1/2 breakdown => needs raw ghost frac<1/2, holds for eps=.45)
    # far boundary d_plus: s where eps_eff drops below tau (gate rejects)
    tau=0.05
    # eps_eff(s)=tau -> solve for s
    A=eps*rho; d_plus=(1.0/beta)*np.log(A*(1-tau)/(tau*(1-eps)))
    out["d_plus_theory"]=float(d_plus)
    # worst-case bias bound: B(s) <= s * eps_eff(s)/(1-2 eps_eff(s))  (geo-median influence)
    def Bbound(s):
        e=eps*rho*np.exp(-beta*s)/(eps*rho*np.exp(-beta*s)+(1-eps))
        if e>=0.5: return 1e9
        return s*e/(1-2*e)
    sgrid=np.linspace(0.3,10,2000)
    bvals=[Bbound(s) for s in sgrid]
    imax=int(np.argmax([b if b<1e8 else -1 for b in bvals]))
    out["bound_peak_s"]=float(sgrid[imax]); out["bound_peak_val"]=float(bvals[imax])

    # ---- (C) beta-sensitivity: clean efficiency loss + adversarial safety ----
    betas=[1,2,3,4,6,8]; bsweep=[]
    for bt in betas:
        clean,_=experiment(0.0,0.0,1.0,beta=bt)          # no outliers -> efficiency proxy
        adv,_=experiment(0.45,3.0,4.0,beta=bt)            # worst-case window
        far,_=experiment(0.45,8.0,4.0,beta=bt)
        bsweep.append(dict(beta=bt,clean_bias=clean,adv_bias=adv,far_bias=far))
    out["beta_sweep"]=bsweep
    json.dump(out,open("results/thm1_tight.json","w"),indent=2)
    print("PEAK s*=",peak["s"],"bias=",round(peak["bias"],3))
    print("d_plus(theory)=",round(d_plus,2))
    print("bound peak s=",round(sgrid[imax],2),"val=",round(bvals[imax],3))
    for z in bsweep: print("beta",z["beta"],"clean",round(z["clean_bias"],4),"adv",round(z["adv_bias"],3),"far",round(z["far_bias"],3))
