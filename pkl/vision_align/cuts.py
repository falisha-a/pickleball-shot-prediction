import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import mainview as MV
def cut_events(t0, t1, thr=0.2, off_min=1.0, on_min=2.0):
    vt,dist=MV.main_view('M4'); w=dist<thr; m=(vt>=t0)&(vt<=t1); vt,w=vt[m],w[m]
    dt=np.median(np.diff(vt)); ev=[]
    i=1
    while i<len(w):
        if w[i] and not w[i-1]:
            j=i-1; 
            while j>0 and not w[j-1]: j-=1
            k=i
            while k+1<len(w) and w[k+1]: k+=1
            if (vt[i]-vt[j])>=off_min and (vt[k]-vt[i])>=on_min: ev.append(vt[i])
            i=k+1
        else: i+=1
    return np.array(ev)
