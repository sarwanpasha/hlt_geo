import sys, os, json, time
import numpy as np, torch
WS='<SCRATCH_WS>'
sys.path.insert(0, WS+'/vggt'); sys.path.insert(0,'code')
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from collections import defaultdict
from PIL import Image
from aggregators import gwgm, cgm
from tum_common import INTR, DEPTH_SCALE, read_list, associate, quat_to_T

t0=time.time(); dev='cuda'
SEQ=os.environ.get('SEQ','rgbd_dataset_freiburg1_xyz')
CAM=os.environ.get('CAM','freiburg1')
NFR=int(os.environ.get('NFR','16')); STEP=int(os.environ.get('STEP','30'))
ROOT=os.environ.get('TUMROOT','<SCRATCH_WS>/data')
D=f'{ROOT}/{SEQ}'
FX,FY,CX,CY=INTR[CAM]; W0=640; H0=480
rgb=read_list(f'{D}/rgb.txt'); dep=read_list(f'{D}/depth.txt'); gt=read_list(f'{D}/groundtruth.txt')
rd=associate(rgb,dep,0.0,0.02)
trip=[]
for (t,rv,dv) in rd:
    best=None;bd=0.02
    for tg,gv in gt:
        dd=abs(t-tg)
        if dd<bd: bd=dd; best=gv
    if best is not None: trip.append((rv[0],dv[0],best))
sel=trip[::STEP][:NFR]
imgpaths=[f'{D}/{r}' for (r,dd,g) in sel]
print('seq',SEQ,'nframes',len(imgpaths),flush=True)
gtinfo={}
for idx,(r,dd,g) in enumerate(sel):
    dm=np.array(Image.open(f'{D}/{dd}')).astype(np.float64)/DEPTH_SCALE
    tx,ty,tz,qx,qy,qz,qw=[float(x) for x in g]; gtinfo[idx]=(dm,quat_to_T(tx,ty,tz,qx,qy,qz,qw))

model=VGGT.from_pretrained('facebook/VGGT-1B').to(dev).eval()
print('VGGT loaded',round(time.time()-t0,1),flush=True)
images=load_and_preprocess_images(imgpaths).to(dev)
Ht,Wt=images.shape[-2],images.shape[-1]
dtype=torch.bfloat16 if torch.cuda.get_device_capability()[0]>=8 else torch.float16
with torch.no_grad():
    with torch.cuda.amp.autocast(dtype=dtype):
        pred=model(images)
depth=pred['depth']  # [1,S,H,W,1] or [S,H,W,1]
dconf=pred['depth_conf']
def tonp(x): return x.detach().float().cpu().numpy()
dep_np=tonp(depth); dcf_np=tonp(dconf)
if dep_np.ndim==5: dep_np=dep_np[0]; dcf_np=dcf_np[0]
dep_np=dep_np[...,0] if dep_np.shape[-1]==1 else dep_np  # [S,H,W]
S=dep_np.shape[0]; Hd,Wd=dep_np.shape[1],dep_np.shape[2]
print('depth shape',dep_np.shape,'imgHW',Ht,Wt,flush=True)
intr=pred.get('intrinsic',None)
if intr is not None:
    intr=tonp(intr); intr=intr[0] if intr.ndim==4 else intr  # [S,3,3]
print('inference done',round(time.time()-t0,1),flush=True)
# map VGGT depth pixel (py,px in HdxWd) -> original 640x480 for GT lookup
sxg=W0/float(Wd); syg=H0/float(Hd)
def gt_world(fi,u,v):
    dm,P=gtinfo[fi]; z=dm[v,u]
    if z<=0.05 or z>8.0: return None
    x=(u-CX)/FX*z; y=(v-CY)/FY*z
    return (P@np.array([x,y,z,1.0]))[:3]
# use VGGT intrinsics if present, else GT intrinsics scaled to VGGT res
def cam_point(s,py,px):
    z=dep_np[s,py,px]
    if z<=0.05 or z>15.0: return None
    if intr is not None:
        fx,fy,cx,cy=intr[s,0,0],intr[s,1,1],intr[s,0,2],intr[s,1,2]
        x=(px-cx)/fx*z; y=(py-cy)/fy*z
    else:
        fx=FX*(Wd/float(W0)); fy=FY*(Hd/float(H0)); cx=CX*(Wd/float(W0)); cy=CY*(Hd/float(H0))
        x=(px-cx)/fx*z; y=(py-cy)/fy*z
    return np.array([x,y,z])
# SCALE calibration: VGGT cam-frame z vs GT depth
sr=[]
for s in range(S):
    if s not in gtinfo: continue
    dm,P=gtinfo[s]; cf=dcf_np[s]; ys,xs=np.where(cf>np.percentile(cf,80))
    ss=np.random.RandomState(0).choice(len(ys),min(300,len(ys)),replace=False)
    for k in ss:
        py,px=ys[k],xs[k]; u=int(px*sxg); vv=int(py*syg)
        if not(0<=u<W0 and 0<=vv<H0): continue
        zg=dm[vv,u]
        if zg<=0.05 or zg>8.0: continue
        zm=dep_np[s,py,px]
        if zm>0.05 and zg>0.05: sr.append(zm/zg)
SCALE=float(np.median(sr)) if sr else 1.0
print('SCALE',round(SCALE,4),'n',len(sr),flush=True)

VOX=float(os.environ.get('VOX','0.04'))
clusters=defaultdict(lambda: defaultdict(list)); gtacc=defaultdict(list)
for s in range(S):
    if s not in gtinfo: continue
    dm,P=gtinfo[s]; cf=dcf_np[s]; ys,xs=np.where(cf>np.percentile(cf,60))
    if len(ys)==0: continue
    ss=np.random.RandomState(s).choice(len(ys),min(2000,len(ys)),replace=False)
    for k in ss:
        py,px=int(ys[k]),int(xs[k]); Xc=cam_point(s,py,px)
        if Xc is None: continue
        Xl=Xc/SCALE; Xw=(P@np.array([Xl[0],Xl[1],Xl[2],1.0]))[:3]
        if not np.isfinite(Xw).all(): continue
        u=int(px*sxg); vv=int(py*syg)
        if not(0<=u<W0 and 0<=vv<H0): continue
        g=gt_world(s,u,vv)
        if g is None: continue
        vox=(int(round(g[0]/VOX)),int(round(g[1]/VOX)),int(round(g[2]/VOX)))
        clusters['scene'][vox].append((Xw,float(cf[py,px])))
        gtacc[vox].append(g)
gttarget={('scene',v):np.median(np.array(gtacc[v]),axis=0) for v in gtacc}
print('clusters built',sum(len(clusters[a]) for a in clusters),'targets',len(gttarget),flush=True)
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
results={'seq':SEQ,'cam':CAM,'SCALE':round(SCALE,4),'nframes':len(imgpaths),'backbone':'vggt'}
for adv in [False,True]:
    for p in [0.0,0.2,0.4]:
        key=f'{"adv" if adv else "real"}_p{p}'; results[key]=evalp(p,adv)
        print(key,{m:results[key][m]['med'] for m in METHODS} if results[key].get('n') else 'empty',flush=True)
os.makedirs('results/tum_vggt',exist_ok=True)
json.dump(results,open(f'results/tum_vggt/{SEQ}.json','w'),indent=2)
print('DONE',SEQ,round(time.time()-t0,1),flush=True)
