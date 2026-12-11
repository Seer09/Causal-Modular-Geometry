import numpy as np
from scipy import stats

def top_height_2p1(T,seed,rho=4.0,W=10.0):
    r=np.random.default_rng(seed); N=r.poisson(rho*T*W*W)
    t=r.random(N)*T; xy=(r.random((N,2))-0.5)*W
    order=np.argsort(t); t=t[order]; xy=xy[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        d=np.sqrt(np.sum((xy[:i]-xy[i])**2,axis=1)); m=(t[i]-t[:i])>=d
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    m=(t>T-0.3)&(np.linalg.norm(xy,axis=1)<0.7)
    if not np.any(m): m=(t>T-0.6)&(np.linalg.norm(xy,axis=1)<1.0)
    return int(H[m].max()) if np.any(m) else 0

Ts=[3.0,6.0,9.0,12.0,15.0]; means=[]; stds=[]
for T in Ts:
    vals=np.array([top_height_2p1(T,71000+int(T*10)*100+s) for s in range(25)],float)
    means.append(vals.mean()); stds.append(vals.std(ddof=1))
    print(f'T={T}: meanH={vals.mean():.2f} std={vals.std(ddof=1):.3f} skew={stats.skew(vals):.3f}')
means=np.array(means); stds=np.array(stds); Ts=np.array(Ts)
beta=np.polyfit(np.log(Ts[1:]),np.log(stds[1:]),1)[0]
print(f'fluctuation exponent beta={beta:.3f}')
print(f'mean slope={np.polyfit(Ts,means,1)[0]:.3f} (rho=4, ell={4**-0.25:.3f} -> kappa~{np.polyfit(Ts,means,1)[0]*4**-0.25:.3f})')
