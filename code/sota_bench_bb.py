import sys, os, json, time
import numpy as np, torch
sys.path.insert(0,'ext/mast3r'); sys.path.insert(0,'ext/mast3r/dust3r'); sys.path.insert(0,'code')
from mast3r.model import AsymmetricMASt3R
import sys as _sys; _sys.path.insert(0,'ext/mast3r/dust3r')
from dust3r.model import AsymmetricCroCo3DStereo
import mast3r.utils.path_to_dust3r  # noqa
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from collections import defaultdict
from PIL import Image
from lovo_agree import dense_fuse, sfa_fuse, sfa_agree
from aggregators import gwgm, cgm, b_median as _bm, b_geomedian as _bg, b_trimmed as _bt, b_ransac as _br

t0=time.time(); dev='cuda'
SCENE=os.environ.get('SCENE','chess'); SEQ=os.environ.get('SEQ','seq-01')
NFR=int(os.environ.get('NFR','16')); STEP=int(os.environ.get('STEP','25'))
ckpt='checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'
SEL=f'data/7scenes/{SCENE}/sel/{SEQ}'
frames=[i*STEP for i in range(NFR)]
imgpaths=[f'{SEL}/frame-{f:06d}.color.png' for f in frames]
imgpaths=[p for p in imgpaths if os.path.exists(p)]
print('scene',SCENE,SEQ,'nframes',len(imgpaths),flush=True)
FX=FY=585.0; CX=320.0; CY=240.0; W0=640; H0=480
def load_gt(fi):
    d=np.array(Image.open(f'{SEL}/frame-{fi:06d}.depth.png')).astype(np.float64)
    P=np.loadtxt(f'{SEL}/frame-{fi:06d}.pose.txt'); return d,P
def gt_world(fi,u,v,dmap,P):
    z=dmap[v,u]
    if z==0 or z==65535: return None
    z=z/1000.0; x=(u-CX)/FX*z; y=(v-CY)/FY*z
    return (P@np.array([x,y,z,1.0]))[:3]

BACKBONE=os.environ.get('BACKBONE','mast3r')
if BACKBONE=='dust3r':
    _dp=os.environ.get('DUST3R_CKPT','naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt')
    model=AsymmetricCroCo3DStereo.from_pretrained(_dp).to(dev).eval()
else:
    model=AsymmetricMASt3R.from_pretrained(ckpt).to(dev).eval()
print('BACKBONE',BACKBONE,flush=True)
images=load_images(imgpaths,size=512)
pairs=make_pairs(images,scene_graph='complete',prefilter=None,symmetrize=True)
out=inference(pairs,model,dev,batch_size=1,verbose=False)
print('inference done',round(time.time()-t0,1),flush=True)
v1=out['view1'];p1=out['pred1']
def get(d,k,i):
    x=d[k]; x=x[i] if isinstance(x,(list,tuple)) else x[i]
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
nP=len(p1['pts3d']) if isinstance(p1['pts3d'],(list,tuple)) else p1['pts3d'].shape[0]
gt_cache={}
for fi in frames[:NFR]:
    if os.path.exists(f'{SEL}/frame-{fi:06d}.pose.txt'): gt_cache[fi]=load_gt(fi)
def make_map(ps): return W0/float(ps[1]),H0/float(ps[0]),ps[0],ps[1]
# SCALE calibration (metric MASt3R vs GT depth)
sr=[]
for i in range(nP):
    a=int(get(v1,'idx',i)) if 'idx' in v1 else i; fi=frames[a]
    if fi not in gt_cache: continue
    pts=get(p1,'pts3d',i); conf=get(p1,'conf',i); sx,sy,Hs,Ws=make_map(pts.shape)
    dmap,P=gt_cache[fi]; ys,xs=np.where(conf>np.percentile(conf,80))
    sel=np.random.RandomState(0).choice(len(ys),min(300,len(ys)),replace=False)
    for k in sel:
        py,px=ys[k],xs[k]; u=int(px*sx); vv=int(py*sy)
        if not(0<=u<W0 and 0<=vv<H0): continue
        zg=dmap[vv,u]
        if zg==0 or zg==65535: continue
        zg/=1000.0; zm=pts[py,px,2]
        if zm>0.05 and zg>0.05: sr.append(zm/zg)
SCALE=float(np.median(sr)) if sr else 1.0
print('SCALE',round(SCALE,4),'n',len(sr),flush=True)

# ---- build multi-view clusters in WORLD frame with EXTERNAL GT target ----
clusters=defaultdict(lambda: defaultdict(list)); gttarget={}
for i in range(nP):
    a=int(get(v1,'idx',i)) if 'idx' in v1 else i; fi=frames[a]
    if fi not in gt_cache: continue
    pts=get(p1,'pts3d',i); conf=get(p1,'conf',i); sx,sy,Hs,Ws=make_map(pts.shape)
    dmap,P=gt_cache[fi]; ys,xs=np.where(conf>np.percentile(conf,70))
    ss=np.random.RandomState(i).choice(len(ys),min(500,len(ys)),replace=False)
    for k in ss:
        py,px=int(ys[k]),int(xs[k]); Xl=pts[py,px].astype(np.float64)/SCALE
        Xw=(P@np.array([Xl[0],Xl[1],Xl[2],1.0]))[:3]; cell=(px//8,py//8)
        clusters[a][cell].append((Xw,float(conf[py,px])))
        if (a,cell) not in gttarget:
            u=int(px*sx); vv=int(py*sy)
            if 0<=u<W0 and 0<=vv<H0:
                g=gt_world(fi,u,vv,dmap,P)
                if g is not None: gttarget[(a,cell)]=g

# ---- robust baseline aggregators (named SOTA comparators) ----
def b_median(X,w): return np.median(X,axis=0)
def b_geomedian(X,w,it=50):
    m=np.median(X,0)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; wt=w/d; nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-7: m=nm; break
        m=nm
    return m
def b_trimmed(X,w,tr=0.25):
    c=np.median(X,0); d=np.linalg.norm(X-c,axis=1); keep=d<=np.quantile(d,1-tr)
    if keep.sum()==0: keep=np.ones(len(X),bool)
    return (w[keep,None]*X[keep]).sum(0)/w[keep].sum()
def b_ransac(X,w,it=40,rng=np.random.RandomState(0)):
    best=None; bi=-1
    for _ in range(it):
        j=rng.randint(len(X)); c=X[j]; d=np.linalg.norm(X-c,axis=1)
        th=np.median(d); inl=d<=th
        if inl.sum()>bi: bi=inl.sum(); best=inl
    if best is None or best.sum()==0: best=np.ones(len(X),bool)
    return (w[best,None]*X[best]).sum(0)/w[best].sum()

def b_huber(X,w,c=1.345,it=60):
    m=np.average(X,0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; s=np.median(d)+1e-9
        u=d/s; wt=np.where(u<=c,1.0,c/u)*w; nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-8: m=nm; break
        m=nm
    return m
def b_tukey(X,w,c=4.685,it=60):
    m=np.average(X,0,weights=w)
    for _ in range(it):
        d=np.linalg.norm(X-m,axis=1)+1e-9; s=np.median(d)+1e-9
        u=d/s; wt=np.where(u<=c,(1-(u/c)**2)**2,0.0)*w
        if wt.sum()<=0: break
        nm=(wt[:,None]*X).sum(0)/wt.sum()
        if np.linalg.norm(nm-m)<1e-8: m=nm; break
        m=nm
    return m
METHODS={'dense':dense_fuse,'huber':b_huber,'tukey':b_tukey,'median':b_median,'geomedian':b_geomedian,'trimmed':b_trimmed,'ransac':b_ransac,'sfa':sfa_fuse,'agree':sfa_agree,'gwgm':gwgm,'cgm':cgm}
def acc(e,th): return float(np.mean(np.array(e)<th))
rng=np.random.RandomState(7)
def evalp(p_out,adversarial):
    err={m:[] for m in METHODS}; n=0
    allcells=[(a,c) for a in clusters for c in clusters[a]]
    rr=np.random.RandomState(123); rr.shuffle(allcells); allcells=allcells[:1600]
    for a,c in allcells:
        lst=clusters[a][c]; _do=True
        if _do:
            if (a,c) not in gttarget or len(lst)<4: continue
            X=np.array([p for p,_ in lst]); w=np.array([max(cc,1e-6) for _,cc in lst])
            if not np.isfinite(X).all(): continue
            G=gttarget[(a,c)]
            if p_out>0:
                m=rng.rand(len(X))<p_out
                if m.any():
                    X=X.copy(); w=w.copy(); X[m]=X[m]+rng.randn(m.sum(),3)*0.5
                    w[m]=w.max()*3.0 if adversarial else w.min()*0.3
            n+=1
            for name,fn in METHODS.items():
                try: err[name].append(float(np.linalg.norm(fn(X,w)-G)))
                except Exception: err[name].append(np.nan)
    if n==0: return {'n':0}
    R={'n':n}
    for name in METHODS:
        e=np.array(err[name]); e=e[np.isfinite(e)]
        R[name]={'med':round(float(np.median(e)),4),'mean':round(float(e.mean()),4),'acc10':round(acc(e,0.10),3),'acc5':round(acc(e,0.05),3)}
    dm=R['dense']['med']
    for name in METHODS: R[name]['gain_vs_dense']=round((dm-R[name]['med'])/max(dm,1e-9),3)
    return R
results={'scene':SCENE,'seq':SEQ,'SCALE':round(SCALE,4),'nframes':len(imgpaths)}
for adv in [False,True]:
    for p in [0.0,0.2,0.4]:
        key=f'{"adv" if adv else "real"}_p{p}'; results[key]=evalp(p,adv)
        print(key,{m:results[key][m]['med'] for m in METHODS} if results[key].get('n') else 'empty',flush=True)
os.makedirs('results/sota_{}'.format(os.environ.get('BACKBONE','mast3r')),exist_ok=True)
json.dump(results,open(f'results/sota_{BACKBONE}/{SCENE}_{SEQ}.json','w'),indent=2)
print('DONE',SCENE,round(time.time()-t0,1),flush=True)
