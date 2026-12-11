import numpy as np
from scipy import stats

def top_height(T,seed,rho=25.0,W=12.0):
    r=np.random.default_rng(seed); N=r.poisson(rho*T*W)
    t=r.random(N)*T; x=(r.random(N)-0.5)*W
    order=np.argsort(t); t=t[order]; x=x[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        m=(t[i]-t[:i])>=np.abs(x[:i]-x[i])
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    m=(t>T-0.2)&(np.abs(x)<0.4)
    if not np.any(m): m=(t>T-0.5)&(np.abs(x)<0.6)
    return int(H[m].max()) if np.any(m) else 0

Ts=[2.0,4.0,6.0,8.0,10.0,12.0]
means=[]; stds=[]
for T in Ts:
    vals=np.array([top_height(T,51000+int(T*10)*100+s) for s in range(30)],float)
    means.append(vals.mean()); stds.append(vals.std(ddof=1))
    print(f'T={T}: meanH={vals.mean():.2f} std={vals.std(ddof=1):.3f} skew={stats.skew(vals):.3f}')
means=np.array(means); stds=np.array(stds); Ts=np.array(Ts)
beta=np.polyfit(np.log(Ts[1:]),np.log(stds[1:]),1)[0]
print(f'fluctuation exponent beta={beta:.3f} (KPZ 1/3; Gaussian 1/2; saturated 0)')
print(f'mean slope d<H>/dT ~ {np.polyfit(Ts,means,1)[0]:.3f} per unit t (ell=0.2 -> kappa~{np.polyfit(Ts,means,1)[0]*0.2:.3f})')
