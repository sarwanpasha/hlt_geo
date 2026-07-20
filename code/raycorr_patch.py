# Patches raycorr_bench.py: store camera center per cluster + ray-correlated eval
import re
src=open('code/raycorr_bench.py').read()

# 1) store camera center C=P[:3,3] alongside each point: change the append line
old="clusters[a][cell].append((Xw,float(conf[py,px])))"
new="clusters[a][cell].append((Xw,float(conf[py,px]),P[:3,3].astype(np.float64)))"
assert old in src, "append line not found"
src=src.replace(old,new)

# 2) replace evalp with ray-correlated version
# find start of 'def evalp' and end before 'results={'
start=src.index("rng=np.random.RandomState(7)")
end=src.index("results={'scene'")
newblock='''rng=np.random.RandomState(7)
def evalp(p_out,adversarial,raycorr=0.0):
    err={m:[] for m in METHODS}; n=0
    for a,cell in clusters.items():
        for c,lst in cell.items():
            if (a,c) not in gttarget or len(lst)<4: continue
            X=np.array([p for p,_,_ in lst]); w=np.array([max(cc,1e-6) for _,cc,_ in lst])
            C=np.array([cc for _,_,cc in lst])
            if not np.isfinite(X).all(): continue
            G=gttarget[(a,c)]
            X=X.copy(); w=w.copy()
            if raycorr>0:
                # ray-correlated inlier perturbation: large along view ray (X-C), small orthogonal
                d=X-C; nrm=np.linalg.norm(d,axis=1,keepdims=True)+1e-9; vhat=d/nrm
                s=0.15  # base sigma (meters)
                z=rng.randn(len(X))
                along = (s*np.sqrt(1+raycorr*8.0))*z[:,None]*vhat      # amplified along ray
                orth  = (s*0.3)*rng.randn(len(X),3)
                orth -= (orth*vhat).sum(1,keepdims=True)*vhat          # project out ray comp
                X = X + along + orth
            if p_out>0:
                m=rng.rand(len(X))<p_out
                if m.any():
                    X[m]=X[m]+rng.randn(m.sum(),3)*0.5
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
    cm=R['median']['med']
    for name in METHODS: R[name]['gain_vs_median']=round((cm-R[name]['med'])/max(cm,1e-9),3)
    return R
'''
src=src[:start]+newblock+src[end:]

# 3) new results loop: sweep raycorr rho at 40% adversarial contamination
old_res=src[src.index("results={'scene'"):]
new_res='''results={'scene':SCENE,'seq':SEQ,'SCALE':round(SCALE,4),'nframes':len(imgpaths)}
for rho in [0.0,0.3,0.6,0.9]:
    key=f'raycorr_{rho}_adv_p0.4'
    R=evalp(0.4,True,raycorr=rho); results[key]=R
    if R.get('n'):
        cm=R['median']['med']; gw=R['gwgm']['med']
        print(key,'median',cm,'gwgm',gw,'gwgm_vs_median%',round(100*(cm-gw)/max(cm,1e-9),1),flush=True)
os.makedirs('results/raycorr',exist_ok=True)
json.dump(results,open(f'results/raycorr/{SCENE}_{SEQ}.json','w'),indent=2)
print('DONE_RC',SCENE,round(time.time()-t0,1),flush=True)
'''
src=src.replace(old_res,new_res)
open('code/raycorr_bench.py','w').write(src)
print("PATCHED OK")
