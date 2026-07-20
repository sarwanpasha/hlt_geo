import sys, os, glob, json, time
import numpy as np, torch
sys.path.insert(0,'ext/mast3r'); sys.path.insert(0,'ext/mast3r/dust3r')
from mast3r.model import AsymmetricMASt3R
from mast3r.fast_nn import fast_reciprocal_NNs
import mast3r.utils.path_to_dust3r # noqa
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs

t0=time.time(); dev='cuda'; rng=np.random.default_rng(0)
ckpt='checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'
model=AsymmetricMASt3R.from_pretrained(ckpt).to(dev).eval()
imgs=sorted(glob.glob('ext/mast3r/assets/NLE_tower/*.jpg')+glob.glob('ext/mast3r/assets/NLE_tower/*.png'))
print('nimgs',len(imgs))
images=load_images(imgs,size=512)
pairs=make_pairs(images,scene_graph='complete',prefilter=None,symmetrize=True)
print('npairs',len(pairs))
out=inference(pairs,model,dev,batch_size=1,verbose=False)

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

def sfa_agree(X,w,s=0.15,k=2,sc=0.1,beta=4.0):
 # geometry-aware gate: down-weight estimates far from robust consensus (coord-wise median)
 med=np.median(X,axis=0)
 dist=np.linalg.norm(X-med,axis=1)
 mad=np.median(dist)+1e-6
 agree=np.exp(-beta*dist/mad)     # outliers -> ~0 regardless of claimed confidence
 wg=w*agree                        # combine confidence with geometric agreement
 if wg.sum()<=0: wg=agree+1e-9
 return sfa_fuse(X,wg,s=s,k=k,sc=sc)

# ---- gather multi-view 3D estimates of same anchor pixel in common (anchor) frame ----
v1=out['view1'];p1=out['pred1'];p2=out['pred2']
nP=len(p1['pts3d']) if isinstance(p1['pts3d'],(list,tuple)) else p1['pts3d'].shape[0]
def get(d,k,i):
 x=d[k]; x=x[i] if isinstance(x,(list,tuple)) else x[i]
 return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
from collections import defaultdict
clusters=defaultdict(lambda: defaultdict(list))  # anchor -> pixelcell -> [(pt3d,conf,pairidx)]
for i in range(nP):
 a=int(get(v1,'idx',i)) if 'idx' in v1 else i
 pts=get(p1,'pts3d',i); conf=get(p1,'conf',i)
 d1=get(p1,'desc',i); d2=get(p2,'desc',i)
 mk1,mk2=fast_reciprocal_NNs(torch.tensor(d1),torch.tensor(d2),subsample_or_initxy1=8,ret_xy=True,pixel_tol=0)
 mk1=np.asarray(mk1)
 for (x,y) in mk1.reshape(-1,2)[:400]:
  xi,yi=int(x),int(y)
  if 0<=yi<pts.shape[0] and 0<=xi<pts.shape[1]:
   clusters[a][(xi//4,yi//4)].append((pts[yi,xi],float(conf[yi,xi]),i))

# ---- LOVO predictive error: hold out one estimate, fuse rest, error to held-out ----
# NOT confounded like RUN15: target is OUTSIDE the fit set (true cross-validation).
# Also inject controlled outlier contamination into the FIT set (never the target)
# to make the robustness claim falsifiable on real pointmaps.
def lovo_scores(X,w,inject=0.0):
 n=len(X); d_err=[]; s_err=[]; a_err=[]
 scale=np.median(np.linalg.norm(X-np.median(X,0),axis=1))+1e-6
 for h in range(n):
  keep=[j for j in range(n) if j!=h]
  Xf=X[keep].copy(); wf=w[keep].copy()
  if inject>0:  # replace floor(inject*len) fit pts with gross outliers (high conf spoof)
   m=int(inject*len(Xf))
   if m>0:
    idx=rng.choice(len(Xf),size=m,replace=False)
    Xf[idx]=X[keep].mean(0)+rng.normal(0,6*scale,size=(m,3))
    wf[idx]=wf.max()  # adversarial: outliers look confident
  xd=dense_fuse(Xf,wf); xs=sfa_fuse(Xf,wf); xa=sfa_agree(Xf,wf)
  tgt=X[h]
  d_err.append(float(np.linalg.norm(xd-tgt)))
  s_err.append(float(np.linalg.norm(xs-tgt)))
  a_err.append(float(np.linalg.norm(xa-tgt)))
 return d_err,s_err,a_err

report={}
for inj in [0.0,0.2,0.3,0.4]:
 D=[];S=[];A=[];nc=0
 for a,cell in clusters.items():
  for key,lst in cell.items():
   if len(lst)<6: continue
   X=np.array([p for p,_,_ in lst]); w=np.array([max(cc,1e-6) for _,cc,_ in lst])
   if not np.isfinite(X).all(): continue
   nc+=1
   de,se,ae=lovo_scores(X,w,inject=inj); D+=de; S+=se; A+=ae
 D=np.array(D);S=np.array(S);A=np.array(A)
 report['inj_%.2f'%inj]={'nclusters':nc,'n_lovo':int(len(D)),
   'dense_med':float(np.median(D)),'sfa_med':float(np.median(S)),
   'dense_mean':float(D.mean()),'sfa_mean':float(S.mean()),
   'sfa_wins_frac':float(np.mean(S<D)),
   'median_reduction_pct':float(100*(np.median(D)-np.median(S))/max(np.median(D),1e-9)),
   'agree_med':float(np.median(A)),'agree_wins_frac':float(np.mean(A<D)),
   'agree_reduction_pct':float(100*(np.median(D)-np.median(A))/max(np.median(D),1e-9))}
out_json={'report':report,'secs':round(time.time()-t0,1)}
json.dump(out_json,open('results/lovo_agree.json','w'),indent=2)
print('DONE',round(time.time()-t0,1))
print(json.dumps(report,indent=2))
