import numpy as np
from pathlib import Path
from scipy import stats
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

print('=== Flat box height residuals ===')
seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
t=r.random(N)*Tt; X=r.random((N,3))*C
order=np.argsort(t); t=t[order]; X=X[order]
H=np.empty(N,dtype=int)
for i in range(N):
    if i==0: H[i]=1; continue
    dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
    dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
    H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
slope,intercept=np.polyfit(t,H,1); res=H-(slope*t+intercept)
for lo,hi in [(0,12),(6,8),(4,6)]:
    m=(t>=lo)&(t<hi); rr=res[m]
    print(f' t[{lo},{hi}): n={np.sum(m)} std={rr.std():.3f} skew={stats.skew(rr):.3f} exkurt={stats.kurtosis(rr):.3f}')

print('\n=== Diamond height residuals ===')
T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9500); H=heights_nd(P)
t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
slope,intercept=np.polyfit(tau/ell,H,1); res=H-(slope*(tau/ell)+intercept)
for lo,hi in [(7,11),(8.5,9.5)]:
    m=(tau/ell>=lo)&(tau/ell<hi); rr=res[m]
    print(f' tau/ell[{lo},{hi}): n={np.sum(m)} std={rr.std():.3f} skew={stats.skew(rr):.3f} exkurt={stats.kurtosis(rr):.3f}')
print('reference: Gaussian skew=0 exkurt=0; Tracy-Widom GUE skew~0.22 exkurt~0.09 (2D longest-chain class)')
