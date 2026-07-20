import os, numpy as np
from PIL import Image
# TUM RGB-D loader with timestamp association
INTR={'freiburg1':(517.3,516.5,318.6,255.3),'freiburg2':(520.9,521.0,325.1,249.7),'freiburg3':(535.4,539.2,320.1,247.6)}
DEPTH_SCALE=5000.0
def read_list(fn):
    L=[]
    for ln in open(fn):
        ln=ln.strip()
        if not ln or ln.startswith('#'): continue
        p=ln.split()
        L.append((float(p[0]),p[1:]))
    return L
def associate(a,b,off=0.0,maxd=0.02):
    bb=[(t,v) for t,v in b]; res=[]
    for ta,va in a:
        best=None;bd=maxd
        for tb,vb in bb:
            d=abs(ta+off-tb)
            if d<bd: bd=d; best=(tb,vb)
        if best is not None: res.append((ta,va,best[1]))
    return res
def quat_to_T(tx,ty,tz,qx,qy,qz,qw):
    n=np.sqrt(qx*qx+qy*qy+qz*qz+qw*qw)+1e-12; qx,qy,qz,qw=qx/n,qy/n,qz/n,qw/n
    R=np.array([[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*qw),2*(qx*qz+qy*qw)],
                [2*(qx*qy+qz*qw),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*qw)],
                [2*(qx*qz-qy*qw),2*(qy*qz+qx*qw),1-2*(qx*qx+qy*qy)]])
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=[tx,ty,tz]; return T
