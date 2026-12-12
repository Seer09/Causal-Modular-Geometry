import numpy as np
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9500); H=heights_nd(P)
t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
ts=t[slab]; Xs=X[slab]; Hs=H[slab]; M=len(slab)
print(f'slab={M} ell={ell:.3f}')
records=[]
for i in range(M):
    dx=Xs[i+1:]-Xs[i]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
    m=(dsp<=4*ell)&(dt>=dsp)
    if not np.any(m): continue
    js=np.where(m)[0]+i+1
    for j in js:
        if j==i+1:
            mm=0
        else:
            # intermediates r in (i,j): p<r<q
            d1=np.sqrt(np.sum((Xs[i+1:j]-Xs[i])**2,axis=1)); d2=np.sqrt(np.sum((Xs[i+1:j]-Xs[j])**2,axis=1))
            mm=int(np.sum((ts[i+1:j]-ts[i]>=d1)&(ts[j]-ts[i+1:j]>=d2)))
        dtau=np.sqrt(max((ts[j]-ts[i])**2-dsp[j-i-1]**2,0.0))/ell
        records.append((mm,int(Hs[j]-Hs[i]),dtau))
rec=np.array(records)
print(f'comparable local pairs={len(rec)}')
for lo,hi in [(0,0),(1,1),(2,2),(3,5),(6,10),(11,10**9)]:
    sel=(rec[:,0]>=lo)&(rec[:,0]<=hi)
    if np.sum(sel)>0:
        print(f' m in [{lo},{hi}]: n={int(np.sum(sel))} frac_dh1={np.mean(rec[sel,1]==1):.3f} mean_dh={np.mean(rec[sel,1]):.3f}')
sel=rec[:,0]==0
print(f'm=0 subset: frac dh=1 overall={np.mean(rec[sel,1]==1):.3f}')
for lo,hi in [(0,0.5),(0.5,1.0),(1.0,2.0)]:
    s2=sel&(rec[:,2]>=lo)&(rec[:,2]<hi)
    print(f' m=0, dtau/ell[{lo},{hi}): n={int(np.sum(s2))} frac_dh1={np.mean(rec[s2,1]==1) if np.any(s2) else float("nan"):.3f}')
