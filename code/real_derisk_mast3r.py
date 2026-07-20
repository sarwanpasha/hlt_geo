import sys, os, glob, json, time
import numpy as np, torch
sys.path.insert(0,'ext/mast3r'); sys.path.insert(0,'ext/mast3r/dust3r')
from mast3r.model import AsymmetricMASt3R
from mast3r.fast_nn import fast_reciprocal_NNs
import mast3r.utils.path_to_dust3r  # noqa
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs

t0=time.time(); dev='cuda'
ckpt='checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'
model=AsymmetricMASt3R.from_pretrained(ckpt).to(dev).eval()
imgs=sorted(glob.glob('ext/mast3r/assets/NLE_tower/*.jpg')+glob.glob('ext/mast3r/assets/NLE_tower/*.png'))
print('nimgs',len(imgs))
images=load_images(imgs,size=512)
pairs=make_pairs(images,scene_graph='complete',prefilter=None,symmetrize=True)
print('npairs',len(pairs))
out=inference(pairs,model,dev,batch_size=1,verbose=False)

# ---------- SFA / dense fusion helpers (numpy, common metric) ----------
c=1.0
def expm0(v):
    n=np.clip(np.linalg.norm(v,axis=-1,keepdims=True),1e-9,None)
    return np.tanh(np.sqrt(c)*n)*v/(np.sqrt(c)*n)
def logm0(y):
    n=np.clip(np.linalg.norm(y,axis=-1,keepdims=True),1e-9,1-1e-6)
    return np.arctanh(np.sqrt(c)*n)*y/(np.sqrt(c)*n)
def mob_add(x,y):
    xy=np.dot(x,y);xx=np.dot(x,x);yy=np.dot(y,y)
    num=(1+2*c*xy+c*yy)*x+(1-c*xx)*y;den=1+2*c*xy+c*c*xx*yy
    return num/max(den,1e-9)
def plog(x,y):
    a=mob_add(-x,y);n=max(min(np.linalg.norm(a),1-1e-9),1e-12)
    lam=2/(1-c*np.dot(x,x));return (2/(np.sqrt(c)*lam))*np.arctanh(np.sqrt(c)*n)*a/n
def pexp(x,v):
    n=max(np.linalg.norm(v),1e-12);lam=2/(1-c*np.dot(x,x))
    return mob_add(x,np.tanh(np.sqrt(c)*lam*n/2)*v/(np.sqrt(c)*n))
def dense_fuse(X,w): return (w[:,None]*X).sum(0)/w.sum()
def sfa_fuse(X,w,s=0.15,k=2,sc=0.1):
    Y=np.array([expm0(sc*X[i]) for i in range(len(X))])
    order=np.argsort(-w);cw=np.cumsum(w[order]);tot=cw[-1]
    keep=order[:max(1,np.searchsorted(cw,s*tot)+1)]
    Yk=Y[keep];wk=w[keep];wk=wk/wk.sum()
    m=Yk[0].copy();acc=wk[0]
    for i in range(1,len(Yk)):
        t=wk[i]/(acc+wk[i]);m=pexp(m,t*plog(m,Yk[i]));acc+=wk[i]
    for _ in range(k):
        g=np.zeros(3)
        for i in range(len(Yk)): g+=wk[i]*plog(m,Yk[i])
        m=pexp(m,0.2*g)
    return logm0(m)/sc

# ---------- gather multi-view 3D estimates of same scene point ----------
# Strategy: for each pair, get reciprocal matches -> corresponding pixel in img1.
# Group 3D estimates (in each pair's OWN view1 frame) by the img1 pixel of the
# ANCHOR image. Only pairs sharing the same view1 image are directly comparable
# in a common frame. We build per-anchor-image clusters: for a fixed anchor image A,
# every pair (A,B) predicts pts3d for A's pixels in A's frame -> multiple B's give
# multiple 3D estimates of the SAME A-pixel in the SAME (A) frame. That is a
# legitimate common-frame multi-estimate set with NO external GT needed.
v1=out['view1'];v2=out['view2'];p1=out['pred1'];p2=out['pred2']
nP=len(p1['pts3d']) if isinstance(p1['pts3d'],(list,tuple)) else p1['pts3d'].shape[0]
def get(d,k,i):
    x=d[k]; x=x[i] if isinstance(x,(list,tuple)) else x[i]
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
idx1=v1['idx'] if 'idx' in v1 else list(range(nP))
# accumulate: anchor_img -> dict pixel->list[(pt3d,conf)]
from collections import defaultdict
clusters=defaultdict(lambda: defaultdict(list))
pairdiff={}
for i in range(nP):
    a=int(get(v1,'idx',i)) if 'idx' in v1 else i
    pts=get(p1,'pts3d',i)   # H,W,3 in view1(a) frame
    conf=get(p1,'conf',i)   # H,W
    d1=get(p1,'desc',i); d2=get(p2,'desc',i)
    mk1,mk2=fast_reciprocal_NNs(torch.tensor(d1),torch.tensor(d2),subsample_or_initxy1=8,ret_xy=True,pixel_tol=0)
    mk1=np.asarray(mk1); 
    pairdiff[i]=float(np.median(conf))
    for (x,y) in mk1.reshape(-1,2)[:400]:
        xi,yi=int(x),int(y)
        if 0<=yi<pts.shape[0] and 0<=xi<pts.shape[1]:
            clusters[a][(xi//4,yi//4)].append((pts[yi,xi],float(conf[yi,xi])))

# ---------- score dense vs SFA by self-consistent residual ----------
med_conf=np.median([pairdiff[i] for i in pairdiff])
res={'easy':{'dense':[],'sfa':[]},'hard':{'dense':[],'sfa':[]},'all':{'dense':[],'sfa':[]}}
nclust=0
for a,cell in clusters.items():
    for key,lst in cell.items():
        if len(lst)<4: continue
        X=np.array([p for p,_ in lst]); w=np.array([max(cc,1e-6) for _,cc in lst])
        if not np.isfinite(X).all(): continue
        nclust+=1
        xd=dense_fuse(X,w); xs=sfa_fuse(X,w)
        rd=float(np.median(np.linalg.norm(X-xd,axis=1)))
        rs=float(np.median(np.linalg.norm(X-xs,axis=1)))
        strat='easy' if np.mean(w)>med_conf else 'hard'
        for S in (strat,'all'):
            res[S]['dense'].append(rd); res[S]['sfa'].append(rs)
summ={}
for S in res:
    d=np.array(res[S]['dense']); s=np.array(res[S]['sfa'])
    if len(d)==0: summ[S]={'n':0}; continue
    summ[S]={'n':int(len(d)),'dense_med_resid':float(np.median(d)),'sfa_med_resid':float(np.median(s)),
             'sfa_wins_frac':float(np.mean(s<d)),'dense_mean':float(d.mean()),'sfa_mean':float(s.mean())}
out_json={'nclusters':nclust,'summary':summ,'secs':round(time.time()-t0,1)}
json.dump(out_json,open('results/real_derisk_mast3r.json','w'),indent=2)
print('DONE',round(time.time()-t0,1))
print(json.dumps(summ,indent=2))
