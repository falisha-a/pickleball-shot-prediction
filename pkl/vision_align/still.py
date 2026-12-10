import numpy as np
def boxes(npz, fmask):
    d=np.load(npz); o=np.r_[0,np.cumsum(d['count'])]; B=d['boxes']
    return d['t'], [fmask(B[o[i]:o[i+1]]) for i in range(len(d['t']))]
def motion(t, F):
    """per frame: sum over boxes of min foot displacement (px) to previous frame, normalized by box h"""
    m=np.zeros(len(t))
    for i in range(1,len(t)):
        a,b=F[i],F[i-1]
        if len(a)==0 or len(b)==0: continue
        fa=np.c_[(a[:,0]+a[:,2])/2,a[:,3]]; fb=np.c_[(b[:,0]+b[:,2])/2,b[:,3]]
        h=a[:,3]-a[:,1]
        d=np.sqrt(((fa[:,None]-fb[None])**2).sum(-1)).min(1)/np.maximum(h,1)
        m[i]=np.minimum(d,0.5).sum()
    return m
far=lambda b: b[(b[:,3]<395)&(b[:,4]>0.3)&((b[:,0]+b[:,2])/2>640)&((b[:,0]+b[:,2])/2<1340)&(b[:,3]>130)&(b[:,3]<330)]
def near(b):
    fx=(b[:,0]+b[:,2])/2; return b[(b[:,4]>0.3)&(b[:,3]>330*1)&(b[:,3]-b[:,1]>150)&(fx>150)&(fx<1800)]
from scipy.ndimage import median_filter
def signal(far_npz, pose_npz, off):
    tf,Ff=boxes(far_npz,far); tn,Fn=boxes(pose_npz,near)
    m=motion(tf,Ff)+np.interp(tf,tn,motion(tn,Fn)); return tf+off, median_filter(m,3)
def onsets(t, m, lo=0.3, hi=0.7, still=1.5, move=1.5):
    dt=np.median(np.diff(t)); ns=int(round(still/dt)); nm=int(round(move/dt)); out=[]
    i=ns
    while i<len(t)-nm:
        if m[i-ns:i].max()<lo+0.25 and np.median(m[i-ns:i])<lo and np.median(m[i:i+nm])>hi and m[i]>=lo:
            out.append(t[i]); i+=nm
        else: i+=1
    return np.array(out)
from matplotlib.path import Path as _P
M5POLY=_P(np.array([(170,110),(590,95),(950,335),(380,510)])*2.0)
def m5(b):
    if len(b)==0: return b
    f=np.c_[(b[:,0]+b[:,2])/2,b[:,3]]; return b[(b[:,4]>0.3)&M5POLY.contains_points(f)]
def signal_one(pose_npz, off, fm):
    t,F=boxes(pose_npz,fm); return t+off, median_filter(motion(t,F),3)
def onsets2(t, m, lo=0.3, hi=0.45, rise=0.3, still=1.2, move=1.2):
    dt=np.median(np.diff(t)); ns=int(round(still/dt)); nm=int(round(move/dt)); out=[]; i=ns
    while i<len(t)-nm:
        b=np.median(m[i-ns:i]); a=np.median(m[i:i+nm])
        if b<lo and a>hi and a-b>rise and m[i]>=b+0.1:
            out.append(t[i]); i+=nm
        else: i+=1
    return np.array(out)
def far_m4(b):
    fx=(b[:,0]+b[:,2])/2
    return b[(b[:,3]<645)&(b[:,4]>0.3)&(fx>620)&(fx<1380)&(b[:,3]>380)&(b[:,3]<600)]
def near_m4(b):
    fx=(b[:,0]+b[:,2])/2
    return b[(b[:,4]>0.3)&(b[:,3]>600)&(b[:,3]-b[:,1]>150)&(fx>250)&(fx<1700)]
def signal_m4(far_npz, pose_npz, off):
    import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import mainview as MV
    tf,Ff=boxes(far_npz,far_m4); tn,Fn=boxes(pose_npz,near_m4)
    m=motion(tf,Ff)+np.interp(tf,tn,motion(tn,Fn)); t=tf+off
    vt,dist=MV.main_view('M4'); wide=np.interp(t,vt,(dist<0.2).astype(float))>0.5
    m=median_filter(m,3); m[~wide]=1.0
    return t,m
