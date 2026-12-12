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
ts=t[slab]; Xs=X[slab]; Hs=H[slab]; rad=np.linalg.norm(Xs,axis=1); M=len(slab)
print(f'slab points={M} ell={ell:.3f}')
cover_pairs=[]
for q in range(M):
    if q==0: continue
    dx=Xs[:q]-Xs[q]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[q]-ts[:q]
    preds=np.where(dt>=dsp)[0]  # ascending t
    kept=[]
    for p in preds[::-1]:
        dominated=False
        for m in kept:
            if (ts[m]-ts[p]) >= np.linalg.norm(Xs[m]-Xs[p]):
                dominated=True; break
        if not dominated:
            kept.append(int(p)); cover_pairs.append((int(p),q))
print(f'total cover pairs in slab={len(cover_pairs)}')
dh=np.array([Hs[q]-Hs[p] for p,q in cover_pairs])
vals,cnts=np.unique(dh,return_counts=True)
print('dh distribution:',dict(zip(vals.tolist(),cnts.tolist())))
for rb in [1.2,1.8,2.4]:
    inside=rad<=rb
    cross=[(p,q) for p,q in cover_pairs if inside[p]!=inside[q]]
    dhc=np.array([Hs[q]-Hs[p] for p,q in cross])
    v2,c2=np.unique(dhc,return_counts=True)
    area=4*np.pi*rb*rb
    print(f'r={rb}: crossing cover pairs={len(cross)} coeff_vs_area/ell2={len(cross)/(area/ell**2):.3f} dh_dist={dict(zip(v2.tolist(),c2.tolist()))}')
