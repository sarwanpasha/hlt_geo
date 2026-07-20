import sys, os, json, time
import numpy as np, torch
sys.path.insert(0,'ext/mast3r'); sys.path.insert(0,'ext/mast3r/dust3r'); sys.path.insert(0,'code')
from mast3r.model import AsymmetricMASt3R
import mast3r.utils.path_to_dust3r # noqa
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from collections import defaultdict
from PIL import Image
from aggregators import gwgm, cgm, b_median, b_geomedian, b_trimmed, b_ransac

t0=time.time(); dev='cuda'
SCENE=os.environ.get('SCENE','chess'); SEQ=os.environ.get('SEQ','seq-01')
NFR=int(os.environ.get('NFR','12')); STEP=int(os.environ.get('STEP','25'))
ckpt='checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'
SEL=f'data/7scenes/{SCENE}/sel/{SEQ}'
frames=[i*STEP for i in range(NFR)]
imgpaths=[f'{SEL}/frame-{f:06d}.color.png' for f in frames]
imgpaths=[p for p in imgpaths if os.path.exists(p)]
frames=frames[:len(imgpaths)]
print('scene',SCENE,'nframes',len(imgpaths),flush=True)
FX=FY=585.0; CX=320.0; CY=240.0; W0=640; H0=480
def gt_world(fi,u,v):
    d=np.array(Image.open(f'{SEL}/frame-{fi:06d}.depth.png')).astype(np.float64)
    P=np.loadtxt(f'{SEL}/frame-{fi:06d}.pose.txt'); z=d[v,u]
    if z==0 or z==65535: return None
    z=z/1000.0; x=(u-CX)/FX*z; y=(v-CY)/FY*z
    return (P@np.array([x,y,z,1.0]))[:3]

model=AsymmetricMASt3R.from_pretrained(ckpt).to(dev).eval()
images=load_images(imgpaths,size=512)
pairs=make_pairs(images,scene_graph='complete',prefilter=None,symmetrize=True)
out=inference(pairs,model,dev,batch_size=1,verbose=False)
print('inference done',round(time.time()-t0,1),flush=True)
# GLOBAL ALIGNMENT -> ESTIMATED poses (no GT)
scene=global_aligner(out,device=dev,mode=GlobalAlignerMode.PointCloudOptimizer)
loss=scene.compute_global_alignment(init='mst',niter=300,schedule='cosine',lr=0.01)
P_est=[p.detach().cpu().numpy() for p in scene.get_im_poses()]  # cam->world estimated
pts_est=[p.detach().cpu().numpy() for p in scene.get_pts3d()]    # per-view points in estimated world frame
confs=[c.detach().cpu().numpy() for c in scene.im_conf]
print('global align done',round(time.time()-t0,1),'nposes',len(P_est),flush=True)

# ==== FULL estimated-pose downstream evaluation ====
from numpy.linalg import svd
def umeyama(src,dst):
    # similarity transform src->dst (with scale)
    mu_s=src.mean(0); mu_d=dst.mean(0)
    S=src-mu_s; D=dst-mu_d
    C=D.T@S/len(src); U,d,Vt=svd(C)
    R=U@Vt
    if np.linalg.det(R)<0: U[:,-1]*=-1; R=U@Vt
    var=(S**2).sum()/len(src); s=(d.sum())/var
    t=mu_d-s*R@mu_s
    return s,R,t
def apply_sim(s,R,t,X): return (s*(R@X.T)).T+t

AGG={'median':b_median,'geomedian':b_geomedian,'trimmed':b_trimmed,'ransac':b_ransac,'gwgm':gwgm,'cgm':cgm}
rng=np.random.RandomState(7)
# lift confident points with ESTIMATED poses into estimated world frame; keep GT world for eval
clusters=defaultdict(list); gtw={}
for ai,fi in enumerate(frames):
    Pw=pts_est[ai]; cf=confs[ai]; Hs,Ws=cf.shape
    sx=W0/float(Ws); sy=H0/float(Hs)
    ys,xs=np.where(cf>np.percentile(cf,70))
    if len(ys)==0: continue
    ss=np.random.RandomState(ai).choice(len(ys),min(400,len(ys)),replace=False)
    for k in ss:
        py,px=int(ys[k]),int(xs[k]); Xw=Pw[py,px].astype(np.float64)
        u=int(px*sx); vv=int(py*sy)
        if not(0<=u<W0 and 0<=vv<H0): continue
        cell=(u//24,vv//24, ai//1)  # keep per-view separation minimal; group across views by GT proximity below
        clusters[(u//24,vv//24)].append((Xw,float(cf[py,px]),ai,u,vv,fi))

# build multiview cells: only cells seen by >=4 views; target = GT world of the reference pixel
cellkeys=[c for c in clusters if len(clusters[c])>=4]
print('cells',len(cellkeys),flush=True)
def evalp(p_out):
    perr={m:[] for m in AGG}
    # collect fused (estimated-frame) and gt targets to fit ONE global similarity per method
    fused={m:[] for m in AGG}; gts=[]
    keys=[]
    for c in cellkeys:
        lst=clusters[c]
        Xw=np.array([a for a,_,_,_,_,_ in lst]); w=np.array([max(b,1e-6) for _,b,_,_,_,_ in lst])
        _,_,ai0,u0,vv0,fi0=lst[0]
        g=gt_world(fi0,u0,vv0)
        if g is None or not np.isfinite(Xw).all(): continue
        if p_out>0:
            m=rng.rand(len(Xw))<p_out
            if m.any():
                Xw=Xw.copy(); w=w.copy(); Xw[m]=Xw[m]+rng.randn(m.sum(),3)*0.5; w[m]=w.max()*3.0
        gts.append(g); keys.append(c)
        for name,fn in AGG.items():
            try: fused[name].append(fn(Xw,w))
            except Exception: fused[name].append(np.full(3,np.nan))
    gts=np.array(gts)
    if len(gts)<8: return {'n':0}
    R={'n':int(len(gts))}
    for name in AGG:
        F=np.array(fused[name]); ok=np.isfinite(F).all(1)
        if ok.sum()<8: R[name]={'rmse':None}; continue
        # robust similarity fit on the clean (p_out=0-like) inliers: use median-trimmed by residual
        s,Rm,t=umeyama(F[ok],gts[ok])
        Fa=apply_sim(s,Rm,t,F[ok]); res=np.linalg.norm(Fa-gts[ok],axis=1)
        keep=res<=np.quantile(res,0.8)
        s,Rm,t=umeyama(F[ok][keep],gts[ok][keep])
        Fa=apply_sim(s,Rm,t,F[ok]); res=np.linalg.norm(Fa-gts[ok],axis=1)
        R[name]={'rmse':round(float(np.sqrt((res**2).mean())),4),'med':round(float(np.median(res)),4)}
    return R
res={'scene':SCENE,'nframes':len(frames)}
for p in [0.0,0.2,0.4]:
    res[f'p{p}']=evalp(p)
    print('estpose p',p,{m:res[f"p{p}"][m].get("rmse") for m in AGG} if res[f"p{p}"].get("n") else 'empty',flush=True)
os.makedirs('results/estpose',exist_ok=True)
json.dump(res,open(f'results/estpose/{SCENE}.json','w'),indent=2)
print('ESTPOSE_ALL_DONE',SCENE,round(time.time()-t0,1),flush=True)
