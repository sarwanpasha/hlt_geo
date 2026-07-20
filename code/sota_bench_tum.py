import sys, os, json, time
import numpy as np, torch
sys.path.insert(0,'ext/mast3r'); sys.path.insert(0,'ext/mast3r/dust3r'); sys.path.insert(0,'code')
from mast3r.model import AsymmetricMASt3R
from dust3r.model import AsymmetricCroCo3DStereo
import mast3r.utils.path_to_dust3r # noqa
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from collections import defaultdict
from PIL import Image
from aggregators import gwgm, cgm
from tum_common import INTR, DEPTH_SCALE, read_list, associate, quat_to_T

t0=time.time(); dev='cuda'
SEQ=os.environ.get('SEQ','rgbd_dataset_freiburg1_xyz')
CAM=os.environ.get('CAM','freiburg1')
NFR=int(os.environ.get('NFR','16')); STEP=int(os.environ.get('STEP','30'))
ROOT=os.environ.get('TUMROOT','<SCRATCH_WS>/data')
BACKBONE=os.environ.get('BACKBONE','mast3r')
ckpt='checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'
D=f'{ROOT}/{SEQ}'
FX,FY,CX,CY=INTR[CAM]; W0=640; H0=480
rgb=read_list(f'{D}/rgb.txt'); dep=read_list(f'{D}/depth.txt'); gt=read_list(f'{D}/groundtruth.txt')
rd=associate(rgb,dep,0.0,0.02)
rd2=[(t,rv,dv) for (t,rv,dv) in rd]
trip=[]
for (t,rv,dv) in rd2:
    best=None;bd=0.02
    for tg,gv in gt:
        dd=abs(t-tg)
        if dd<bd: bd=dd; best=gv
    if best is not None: trip.append((rv[0],dv[0],best))
print('associated',len(trip),flush=True)
sel=trip[::STEP][:NFR]
imgpaths=[f'{D}/{r}' for (r,dd,g) in sel]
print('seq',SEQ,'cam',CAM,'nframes',len(imgpaths),flush=True)

# GT depth + pose per selected frame
gtinfo={}
for idx,(r,dd,g) in enumerate(sel):
    dm=np.array(Image.open(f'{D}/{dd}')).astype(np.float64)/DEPTH_SCALE
    tx,ty,tz,qx,qy,qz,qw=[float(x) for x in g]
    P=quat_to_T(tx,ty,tz,qx,qy,qz,qw)
    gtinfo[idx]=(dm,P)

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
def make_map(ps): return W0/float(ps[1]),H0/float(ps[0])
def gt_world(fi,u,v):
    dm,P=gtinfo[fi]; z=dm[v,u]
    if z<=0.05 or z>8.0: return None
    x=(u-CX)/FX*z; y=(v-CY)/FY*z
    return (P@np.array([x,y,z,1.0]))[:3]
# SCALE calibration
sr=[]
for i in range(nP):
    a=int(get(v1,'idx',i)) if 'idx' in v1 else i
    if a not in gtinfo: continue
    pts=get(p1,'pts3d',i); conf=get(p1,'conf',i); sx,sy=make_map(pts.shape)
    dm,P=gtinfo[a]; ys,xs=np.where(conf>np.percentile(conf,80))
    ss=np.random.RandomState(0).choice(len(ys),min(300,len(ys)),replace=False)
    for k in ss:
        py,px=ys[k],xs[k]; u=int(px*sx); vv=int(py*sy)
        if not(0<=u<W0 and 0<=vv<H0): continue
        zg=dm[vv,u]
        if zg<=0.05 or zg>8.0: continue
        zm=pts[py,px,2]
        if zm>0.05 and zg>0.05: sr.append(zm/zg)
SCALE=float(np.median(sr)) if sr else 1.0
print('SCALE',round(SCALE,4),'n',len(sr),flush=True)

# ---- build multi-view clusters in GT WORLD frame ----
clusters=defaultdict(lambda: defaultdict(list)); gttarget={}
for i in range(nP):
    a=int(get(v1,'idx',i)) if 'idx' in v1 else i
    if a not in gtinfo: continue
    pts=get(p1,'pts3d',i); conf=get(p1,'conf',i); sx,sy=make_map(pts.shape)
    dm,P=gtinfo[a]; ys,xs=np.where(conf>np.percentile(conf,70))
    ss=np.random.RandomState(i).choice(len(ys),min(500,len(ys)),replace=False)
    for k in ss:
        py,px=int(ys[k]),int(xs[k]); Xl=pts[py,px].astype(np.float64)/SCALE
        Xw=(P@np.array([Xl[0],Xl[1],Xl[2],1.0]))[:3]; cell=(px//8,py//8)
        clusters[a][cell].append((Xw,float(conf[py,px])))
        if (a,cell) not in gttarget:
            u=int(px*sx); vv=int(py*sy)
            if 0<=u<W0 and 0<=vv<H0:
                g=gt_world(a,u,vv)
                if g is not None: gttarget[(a,cell)]=g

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
def dense_fuse(X,w): return np.average(X,0,weights=w)
METHODS={'dense':dense_fuse,'huber':b_huber,'tukey':b_tukey,'median':b_median,'geomedian':b_geomedian,'trimmed':b_trimmed,'ransac':b_ransac,'gwgm':gwgm,'cgm':cgm}

def acc(e,th): return float(np.mean(np.array(e)<th))
rng=np.random.RandomState(7)
def evalp(p_out,adversarial):
    err={m:[] for m in METHODS}; n=0
    allcells=[(a,c) for a in clusters for c in clusters[a]]
    rr=np.random.RandomState(123); rr.shuffle(allcells); allcells=allcells[:1600]
    for a,c in allcells:
        lst=clusters[a][c]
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
results={'seq':SEQ,'cam':CAM,'SCALE':round(SCALE,4),'nframes':len(imgpaths),'backbone':BACKBONE}
for adv in [False,True]:
    for p in [0.0,0.2,0.4]:
        key=f'{"adv" if adv else "real"}_p{p}'; results[key]=evalp(p,adv)
        print(key,{m:results[key][m]['med'] for m in METHODS} if results[key].get('n') else 'empty',flush=True)
os.makedirs('results/tum_{}'.format(BACKBONE),exist_ok=True)
json.dump(results,open(f'results/tum_{BACKBONE}/{SEQ}.json','w'),indent=2)
print('DONE',SEQ,round(time.time()-t0,1),flush=True)
