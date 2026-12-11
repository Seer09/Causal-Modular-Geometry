import numpy as np
from scipy import stats

seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=12.0; N=20000
t=r.random(N)*Tt; x=r.random(N)*C
order=np.argsort(t); t=t[order]; x=x[order]
H=np.empty(N,dtype=int)
for i in range(N):
    if i==0: H[i]=1; continue
    dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx)
    m=(t[i]-t[:i])>=dx
    H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
rho=N/(Tt*C); ell=rho**-0.5
slope,intercept=np.polyfit(t,H,1); res=H-(slope*t+intercept)
print(f'N={N} ell={ell:.3f} slope={slope:.3f} kappa={slope/np.sqrt(rho):.3f}')
mids=[]; stds=[]
for lo in range(0,12,2):
    m=(t>=lo)&(t<lo+2); rr=res[m]; mids.append(lo+1); stds.append(rr.std())
    print(f' t[{lo},{lo+2}): n={np.sum(m)} std={rr.std():.3f} skew={stats.skew(rr):.3f} exkurt={stats.kurtosis(rr):.3f}')
mids=np.array(mids,float); stds=np.array(stds)
beta=np.polyfit(np.log(mids[1:]),np.log(stds[1:]),1)[0]
print(f' fluctuation growth exponent (bins t>=2): beta={beta:.3f} (KPZ predicts 1/3)')
