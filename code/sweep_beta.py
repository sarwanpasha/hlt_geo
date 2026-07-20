import sys, json, numpy as np
sys.path.insert(0,'code')
from lovo_agree import dense_fuse, sfa_fuse
# reimplement sfa_agree with tunable beta,s
c=1.0
def expm0(v):
    n=np.clip(np.linalg.norm(v,axis=-1,keepdims=True),1e-9,None); return np.tanh(np.sqrt(c)*n)*v/(np.sqrt(c)*n)
def logm0(y):
    n=np.clip(np.linalg.norm(y,axis=-1,keepdims=True),1e-9,1-1e-6); return np.arctanh(np.sqrt(c)*n)*y/(np.sqrt(c)*n)
def mob_add(x,y):
    xy=np.dot(x,y);xx=np.dot(x,x);yy=np.dot(y,y);num=(1+2*c*xy+c*yy)*x+(1-c*xx)*y;den=1+2*c*xy+c*c*xx*yy;return num/max(den,1e-9)
def plog(x,y):
    a=mob_add(-x,y);n=max(min(np.linalg.norm(a),1-1e-9),1e-12);lam=2/(1-c*np.dot(x,x));return (2/(np.sqrt(c)*lam))*np.arctanh(np.sqrt(c)*n)*a/n
def pexp(x,v):
    n=max(np.linalg.norm(v),1e-12);lam=2/(1-c*np.dot(x,x));return mob_add(x,np.tanh(np.sqrt(c)*lam*n/2)*v/(np.sqrt(c)*n))
def agree(X,w,s=0.15,k=2,sc=0.1,beta=4.0):
    med=np.median(X,axis=0); dist=np.linalg.norm(X-med,axis=1); mad=np.median(dist)+1e-6
    ag=np.exp(-beta*dist/mad); wg=w*ag
    if wg.sum()<=0: wg=ag+1e-9
    Y=np.array([expm0(sc*X[i]) for i in range(len(X))])
    order=np.argsort(-wg);cw=np.cumsum(wg[order]);tot=cw[-1]
    keep=order[:max(1,np.searchsorted(cw,s*tot)+1)]
    Yk=Y[keep];wk=wg[keep];wk=wk/wk.sum()
    m=Yk[0].copy();acc=wk[0]
    for i in range(1,len(Yk)):
        t=wk[i]/(acc+wk[i]);m=pexp(m,t*plog(m,Yk[i]));acc+=wk[i]
    for _ in range(k):
        g=np.zeros(3)
        for i in range(len(Yk)): g+=wk[i]*plog(m,Yk[i])
        m=pexp(m,0.2*g)
    return logm0(m)/sc

d=np.load('results/gtpose_clusters.npz'); X=d['X'];w=d['w'];G=d['G'];lens=d['lens']
off=np.cumsum(np.concatenate([[0],lens]))
rng=np.random.RandomState(7)
def run(beta,s,p_out,adv):
    de=[];ae=[]
    for j in range(len(lens)):
        Xj=X[off[j]:off[j+1]].astype(np.float64).copy(); wj=w[off[j]:off[j+1]].astype(np.float64).copy(); Gj=G[j].astype(np.float64)
        if p_out>0:
            mk=rng.rand(len(Xj))<p_out
            if mk.any():
                Xj[mk]=Xj[mk]+rng.randn(mk.sum(),3)*0.5
                wj[mk]=wj.max()*3.0 if adv else wj.min()*0.3
        de.append(np.linalg.norm(dense_fuse(Xj,wj)-Gj)); ae.append(np.linalg.norm(agree(Xj,wj,s=s,beta=beta)-Gj))
    de=np.array(de);ae=np.array(ae)
    return round(float(np.median(de)),4),round(float(np.median(ae)),4)
res={}
for beta in [2.0,4.0,8.0]:
    for s in [0.10,0.15,0.25]:
        clean=run(beta,s,0.0,False)[1]
        adv04=run(beta,s,0.4,True)
        res[f'b{beta}_s{s}']={'clean_agree':clean,'adv0.4_dense':adv04[0],'adv0.4_agree':adv04[1],'adv_gain%':round(100*(adv04[0]-adv04[1])/adv04[0],1)}
        print(f'beta={beta} s={s}',res[f'b{beta}_s{s}'],flush=True)
json.dump(res,open('results/sweep_beta.json','w'),indent=2)
print('DONE')
