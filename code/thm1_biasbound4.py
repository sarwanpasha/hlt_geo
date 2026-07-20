import numpy as np
rng=np.random.default_rng(0)
def wgm(pts,w,iters=600):
    x=(w[:,None]*pts).sum(0)/w.sum()
    for _ in range(iters):
        dd=np.linalg.norm(pts-x,axis=1); dd=np.maximum(dd,1e-9)
        wd=w/dd; xn=(wd[:,None]*pts).sum(0)/wd.sum()
        if np.linalg.norm(xn-x)<1e-13: x=xn;break
        x=xn
    return x
# RIGOROUS geometric-median translation bound (Lopuhaa-Rousseeuw / Minsker):
# split total gate weight W into W_in (bulk, within radius R of mu) and W_out (rest).
# GM satisfies ||xhat-mu|| <= C_gm * (W_out/(W_in-W_out)) * (R+d)  when W_in>W_out.
# We use the SHARP scalar version for a bulk of radius R at mu vs outer mass at <= d:
#   ||xhat-mu|| <= d * W_out/(W_in - W_out)     (resistance side, W_in>W_out)
# and ||xhat-mu|| <= d always. Peak at W_in=W_out.
N=6000; tau=1.0
tot=0; viol=0; maxrat=0
worstpeak=[]
for e in [0.30,0.35,0.40,0.45,0.48]:
  for rho in [2.0,3.0,4.0]:
    for beta in [3.0,4.0,6.0]:
      a=1.0; peakb=0;peakd=0;peakratio=0
      for d in np.linspace(0.3,16,50):
        nb=int(N*(1-e)); nc=N-nb
        bulk=rng.normal(0,tau,size=(nb,2))
        clus=np.tile(np.array([[d,0.0]]),(nc,1))
        pts=np.vstack([bulk,clus])
        anch=wgm(pts,np.ones(len(pts)))
        res=np.linalg.norm(pts-anch,axis=1); s=max(1.4826*np.median(res),1e-6)
        w=np.ones(len(pts)); w[nb:]=rho
        gt=w*np.exp(-beta*np.maximum(np.linalg.norm(pts-anch,axis=1)-a,0)/s)
        # split by TRUE membership: bulk=in, cluster=out
        Win=gt[:nb].sum(); Wout=gt[nb:].sum()
        b=np.linalg.norm(wgm(pts,gt))
        # bound with R=few*tau added:
        R=3*tau
        if Win>Wout:
            B=min(d+R, (d+R)*Wout/(Win-Wout))
        else:
            B=d+R
        tot+=1
        if b>B+1e-3: viol+=1
        if b>peakb: peakb=b;peakd=d;peakratio=Wout/max(Win,1e-9)
      worstpeak.append((e,rho,beta,peakb,peakd,peakratio))
print(f"total={tot}  translation-bound violations={viol}")
# report ratio Wout/Win at each peak (should hover near 1 => the crossover characterization)
import statistics
ratios=[w[5] for w in worstpeak]
print(f"Wout/Win at peak: mean={statistics.mean(ratios):.3f} min={min(ratios):.3f} max={max(ratios):.3f}")
print("sample peaks (e,rho,beta,peakbias,d*,Wout/Win):")
for w in worstpeak[:6]: print("  ",tuple(round(x,3) for x in w))
