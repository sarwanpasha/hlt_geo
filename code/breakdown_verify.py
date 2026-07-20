import numpy as np, json, sys
np.random.seed(0)
d=np.load('results/gtpose_clusters.npz',allow_pickle=True)
X=d['X'].astype(np.float64); w=d['w'].astype(np.float64); lens=d['lens'].astype(int)
# rebuild per-cluster member lists
off=np.zeros(len(lens)+1,dtype=int); off[1:]=np.cumsum(lens)
# keep clusters with enough members for a meaningful eps sweep
MINN=20
cl=[(off[i],off[i+1]) for i in range(len(lens)) if lens[i]>=MINN]
print("clusters with n>=%d: %d"%(MINN,len(cl)),flush=True)

def euc_mean(P,ww):
    ww=ww/ww.sum(); return (P*ww[:,None]).sum(0)
def weighted_median(P,ww,iters=50):
    # Weiszfeld geometric median (Euclidean, small clusters)
    m=euc_mean(P,ww)
    for _ in range(iters):
        dvec=np.linalg.norm(P-m,axis=1); dvec=np.maximum(dvec,1e-9)
        ww2=ww/dvec; m=(P*ww2[:,None]).sum(0)/ww2.sum()
    return m
def agree_sfa(P,ww,s,beta):
    # agreement gate around robust median, keep top-s mass, weighted mean of kept
    med=weighted_median(P,ww)
    dvec=np.linalg.norm(P-med,axis=1)
    mad=np.median(np.abs(dvec-np.median(dvec)))+1e-9
    g=ww*np.exp(-beta*dvec/mad)
    # keep top-s fraction of total gated mass
    order=np.argsort(-g); gs=g[order]; cs=np.cumsum(gs); thr=s*gs.sum()
    keep=order[cs<=thr];
    if len(keep)==0: keep=order[:1]
    return euc_mean(P[keep],g[keep])
def plain_frechet(P,ww): return euc_mean(P,ww)

EPS=[0.0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6]
SS=[0.1,0.2,0.3,0.5]
BETA=4.0
OUT_MAG=5.0  # outlier displacement in units of cluster radius
res={}
for s in SS:
    for eps in EPS:
        ea=[]; ep=[]
        for (a,b) in cl:
            P=X[a:b].copy(); ww=w[a:b].copy(); n=len(P)
            clean=weighted_median(P,ww)  # reference truth = robust center of clean
            rad=np.median(np.linalg.norm(P-clean,axis=1))+1e-9
            k=int(round(eps*n))
            if k>0:
                idx=np.random.choice(n,k,replace=False)
                direction=np.random.randn(k,3); direction/=np.linalg.norm(direction,axis=1,keepdims=True)
                P[idx]=clean+direction*(OUT_MAG*rad*(1+np.random.rand(k,1)*3))
                ww[idx]=ww[idx]  # outliers keep original confidence (adversarial: high conf)
            ma=agree_sfa(P,ww,s,BETA); mp=plain_frechet(P,ww)
            ea.append(np.linalg.norm(ma-clean)/rad); ep.append(np.linalg.norm(mp-clean)/rad)
        res[(s,eps)]=(float(np.median(ea)),float(np.median(ep)))
        print("s=%.2f eps=%.2f  agree_err/rad=%.4f  plain_err/rad=%.4f"%(s,eps,np.median(ea),np.median(ep)),flush=True)
json.dump({f"{k[0]}_{k[1]}":v for k,v in res.items()},open('results/breakdown_verify.json','w'),indent=2)
print("DONE",flush=True)
