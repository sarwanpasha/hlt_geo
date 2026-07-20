import sys, os, glob, json, time
import numpy as np, torch
sys.path.insert(0,'ext/mast3r'); sys.path.insert(0,'ext/mast3r/dust3r'); sys.path.insert(0,'code')
from mast3r.model import AsymmetricMASt3R
from mast3r.fast_nn import fast_reciprocal_NNs
import mast3r.utils.path_to_dust3r  # noqa
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from collections import defaultdict
from PIL import Image
from lovo_agree import dense_fuse, sfa_fuse, sfa_agree

t0=time.time()
dev='cuda'
ckpt='checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'
SEL='data/7scenes/chess/sel/seq-01'
STEP=25; NFR=int(os.environ.get('NFR','16'))
frames=[i*STEP for i in range(NFR)]
imgpaths=[f'{SEL}/frame-{f:06d}.color.png' for f in frames]
imgpaths=[p for p in imgpaths if os.path.exists(p)]
print('nframes',len(imgpaths),flush=True)

# 7-Scenes color intrinsics (640x480)
FX=FY=585.0; CX=320.0; CY=240.0; W0=640; H0=480
def load_gt(fi):
    dp=f'{SEL}/frame-{fi:06d}.depth.png'; pp=f'{SEL}/frame-{fi:06d}.pose.txt'
    d=np.array(Image.open(dp)).astype(np.float64)  # 480x640 uint16 mm
    P=np.loadtxt(pp)  # 4x4 cam->world (meters)
    return d, P

# GT world point for a pixel (u,v) in ORIGINAL 640x480 coords of frame index fi
def gt_world(fi, u, v, dmap, P):
    z=dmap[v,u]
    if z==0 or z==65535: return None
    z=z/1000.0  # mm->m
    x=(u-CX)/FX*z; y=(v-CY)/FY*z
    Xc=np.array([x,y,z,1.0])
    Xw=P@Xc
    return Xw[:3]

model=AsymmetricMASt3R.from_pretrained(ckpt).to(dev).eval()
images=load_images(imgpaths,size=512)
pairs=make_pairs(images,scene_graph='complete',prefilter=None,symmetrize=True)
out=inference(pairs,model,dev,batch_size=1,verbose=False)
print('inference done',round(time.time()-t0,1),flush=True)
v1=out['view1'];v2=out['view2'];p1=out['pred1'];p2=out['pred2']
def get(d,k,i):
    x=d[k]; x=x[i] if isinstance(x,(list,tuple)) else x[i]
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
nP=len(p1['pts3d']) if isinstance(p1['pts3d'],(list,tuple)) else p1['pts3d'].shape[0]
print('nP',nP,flush=True)

# ---- map resized-512 pixel -> original 640x480 pixel ----
# load_images resizes long side to 512 keeping aspect: 640x480 -> 512x384
def make_map(pshape):
    Hs,Ws=pshape[0],pshape[1]
    sx=W0/float(Ws); sy=H0/float(Hs)
    return sx,sy,Hs,Ws

# preload GT for each anchor frame index
gt_cache={}
for fi in frames[:NFR]:
    if os.path.exists(f'{SEL}/frame-{fi:06d}.pose.txt'):
        gt_cache[fi]=load_gt(fi)

# idx of pair -> original frame index
idx1=v1['idx'] if 'idx' in v1 else list(range(nP))

# ---- STEP 1: empirically verify MASt3R metric scale vs GT (per anchor) ----
scale_ratios=[]
for i in range(nP):
    a=int(get(v1,'idx',i)) if 'idx' in v1 else i
    fi=frames[a]
    if fi not in gt_cache: continue
    pts=get(p1,'pts3d',i)  # Hs,Ws,3 in cam A frame
    conf=get(p1,'conf',i)
    sx,sy,Hs,Ws=make_map(pts.shape)
    dmap,P=gt_cache[fi]
    # sample high-conf pixels
    ys,xs=np.where(conf>np.percentile(conf,80))
    sel=np.random.RandomState(0).choice(len(ys),min(300,len(ys)),replace=False)
    for k in sel:
        py,px=ys[k],xs[k]
        u=int(px*sx); vv=int(py*sy)
        if not(0<=u<W0 and 0<=vv<H0): continue
        zg=dmap[vv,u]
        if zg==0 or zg==65535: continue
        zg=zg/1000.0
        zm=pts[py,px,2]
        if zm>0.05 and zg>0.05:
            scale_ratios.append(zm/zg)
scale_ratios=np.array(scale_ratios)
SCALE=float(np.median(scale_ratios)) if len(scale_ratios) else 1.0
print('SCALE median(zm/zg)=',round(SCALE,4),'n=',len(scale_ratios),'iqr=',round(float(np.percentile(scale_ratios,75)-np.percentile(scale_ratios,25)),4),flush=True)

# ---- STEP 2: build per-anchor-pixel multi-view clusters in WORLD frame ----
# For anchor A: every pair (A,B) gives pts3d for A's pixels in A's cam frame.
# Transform to world via GT pose P_A (after applying measured SCALE), collect
# multiple estimates per A-pixel -> multi-view cluster with EXTERNAL GT target.
clusters=defaultdict(lambda: defaultdict(list))  # (a)-> (px//4,py//4) -> [(Xworld,conf)]
gttarget={}  # (a,cellx,celly) -> GT world point
for i in range(nP):
    a=int(get(v1,'idx',i)) if 'idx' in v1 else i
    fi=frames[a]
    if fi not in gt_cache: continue
    pts=get(p1,'pts3d',i); conf=get(p1,'conf',i)
    sx,sy,Hs,Ws=make_map(pts.shape)
    dmap,P=gt_cache[fi]
    ys,xs=np.where(conf>np.percentile(conf,70))
    ss=np.random.RandomState(i).choice(len(ys),min(500,len(ys)),replace=False)
    for k in ss:
        py,px=int(ys[k]),int(xs[k])
        Xl=pts[py,px].astype(np.float64)/SCALE  # rescale to metric
        Xw=(P@np.array([Xl[0],Xl[1],Xl[2],1.0]))[:3]
        cell=(px//8,py//8)
        clusters[a][cell].append((Xw,float(conf[py,px])))
        if (a,cell) not in gttarget:
            u=int(px*sx); vv=int(py*sy)
            if 0<=u<W0 and 0<=vv<H0:
                g=gt_world(fi,u,vv,dmap,P)
                if g is not None: gttarget[(a,cell)]=g


# ---- persist clusters+GT for fast CPU sweeps ----
_Xs=[]; _ws=[]; _Gs=[]; _lens=[]
for a,cell in clusters.items():
    for c,lst in cell.items():
        if (a,c) not in gttarget: continue
        if len(lst)<4: continue
        X=np.array([p for p,_ in lst]); w=np.array([max(cc,1e-6) for _,cc in lst])
        if not np.isfinite(X).all(): continue
        _Xs.append(X.astype(np.float32)); _ws.append(w.astype(np.float32)); _Gs.append(gttarget[(a,c)].astype(np.float32)); _lens.append(len(X))
np.savez('results/gtpose_clusters.npz', X=np.concatenate(_Xs), w=np.concatenate(_ws), G=np.array(_Gs,dtype=np.float32), lens=np.array(_lens,dtype=np.int32), SCALE=SCALE)
print('saved clusters', len(_lens), flush=True)

# ---- STEP 3: fuse + score vs GT, clean and with injected outliers ----
def acc(errs,th): return float(np.mean(np.array(errs)<th))
rng=np.random.RandomState(7)
def evalp(p_out, adversarial=False):
    de=[]; se=[]; ae=[]; n=0
    for a,cell in clusters.items():
        for c,lst in cell.items():
            if (a,c) not in gttarget: continue
            if len(lst)<4: continue
            X=np.array([p for p,_ in lst]); w=np.array([max(cc,1e-6) for _,cc in lst])
            if not np.isfinite(X).all(): continue
            G=gttarget[(a,c)]
            # inject mismatched-view outliers into FIT set
            if p_out>0:
                m=rng.rand(len(X))<p_out
                if m.any():
                    X=X.copy(); w=w.copy()
                    off=rng.randn(m.sum(),3)*0.5
                    X[m]=X[m]+off
                    if adversarial: w[m]=w.max()*3.0
                    else: w[m]=w.min()*0.3
            n+=1
            xd=dense_fuse(X,w); xs=sfa_fuse(X,w); xa=sfa_agree(X,w)
            de.append(np.linalg.norm(xd-G)); se.append(np.linalg.norm(xs-G)); ae.append(np.linalg.norm(xa-G))
    if n==0: return {'n':0}
    de=np.array(de);se=np.array(se);ae=np.array(ae)
    return {'n':n,
      'dense_med':round(float(np.median(de)),4),'sfa_med':round(float(np.median(se)),4),'agree_med':round(float(np.median(ae)),4),
      'dense_acc10':round(acc(de,0.10),3),'sfa_acc10':round(acc(se,0.10),3),'agree_acc10':round(acc(ae,0.10),3),
      'agree_vs_dense_medgain':round(float((np.median(de)-np.median(ae))/max(np.median(de),1e-9)),3)}

results={'SCALE':round(SCALE,4),'scale_n':len(scale_ratios)}
for adv in [False,True]:
    for p in [0.0,0.2,0.4]:
        results[f'{"adv" if adv else "real"}_p{p}']=evalp(p,adv)
        print('adv' if adv else 'real','p',p,results[f'{"adv" if adv else "real"}_p{p}'],flush=True)
json.dump(results,open('results/gtpose_bench.json','w'),indent=2)
print('DONE',round(time.time()-t0,1),flush=True)
