import numpy as np
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9500); H=heights_nd(P)
t=P[:,0]; X=P[:,1:]
tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
slope,intercept=np.polyfit(tau/ell,H,1); res=H-(slope*(tau/ell)+intercept)
print(f'N={N} ell={ell:.3f} kappa={slope:.3f} intercept={intercept:.3f} resid_std={res.std():.3f}')

sl=np.where((tau/ell>=8.5)&(tau/ell<9.5))[0]
Xs=X[sl]; rs=res[sl]
D=np.sqrt(np.sum((Xs[:,None,:]-Xs[None,:,:])**2,axis=2))
iu=np.triu_indices(len(sl),k=1); d=D[iu]/ell; prod=rs[iu[0]]*rs[iu[1]]; var=np.var(rs)
print(f'shell points={len(sl)} resid_var={var:.3f}')
for lo,hi in [(0,1),(1,2),(2,3),(3,5),(5,8),(8,20)]:
    m=(d>=lo)&(d<hi)
    if np.sum(m)>20: print(f' sep/ell [{lo},{hi}): pairs={np.sum(m)} corr={np.mean(prod[m])/var:.3f}')

slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
bins=[(0.0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.0),(2.0,3.0)]
counts=np.zeros(len(bins)); ones=np.zeros(len(bins)); dhsum=np.zeros(len(bins)); dtauvert=np.zeros(len(bins))
for i in range(len(slab)):
    dx=Xs[i+1:]-Xs[i]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
    m=(dsp<=4*ell)&(dt>=dsp)
    if not np.any(m): continue
    dtau=np.sqrt(np.maximum(dt[m]**2-dsp[m]**2,0.0))/ell; dh=(Hs[i+1:]-Hs[i])[m]; dv=(taus[i+1:]-taus[i])[m]/ell
    for bi,(lo,hi) in enumerate(bins):
        sel=(dtau>=lo)&(dtau<hi); counts[bi]+=np.sum(sel); ones[bi]+=np.sum(dh[sel]==1); dhsum[bi]+=np.sum(dh[sel]); dtauvert[bi]+=np.sum(dv[sel])
print('dtau_pq/ell bin: count, mean_dh, frac1, mean_dtau_vertex/ell')
for bi,(lo,hi) in enumerate(bins):
    c=max(counts[bi],1); print(f' [{lo},{hi}): n={int(counts[bi])} mean_dh={dhsum[bi]/c:.3f} frac1={ones[bi]/c:.3f} mean_dtau_vert={dtauvert[bi]/c:.3f}')
