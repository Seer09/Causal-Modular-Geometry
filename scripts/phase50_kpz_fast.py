import numpy as np
from scipy import stats

def top_height_fast(T,seed,rho=25.0,W=12.0):
    r=np.random.default_rng(seed); N=r.poisson(rho*T*W)
    t=r.random(N)*T; x=(r.random(N)-0.5)*W
    u=t+x; v=t-x
    order=np.argsort(u); u=u[order]; v=v[order]; tt=t[order]; xx=x[order]
    comp={val:i for i,val in enumerate(np.unique(v))}
    size=len(comp)+2; bit=[0]*size
    def bit_query(i):
        i+=1; res=0
        while i>0:
            res=max(res,bit[i]); i-=i&-i
        return res
    def bit_update(i,val):
        i+=1
        while i<size:
            if val>bit[i]: bit[i]=val
            i+=i&-i
    H=np.empty(N,dtype=int); i=0
    while i<N:
        j=i
        while j<N and u[j]==u[i]: j+=1
        vals=[]
        for k in range(i,j):
            cur=bit_query(comp[v[k]])+1; H[k]=cur; vals.append((comp[v[k]],cur))
        for idx,val in vals: bit_update(idx,val)
        i=j
    m=(tt>T-0.2)&(np.abs(xx)<0.4)
    if not np.any(m): m=(tt>T-0.5)&(np.abs(xx)<0.6)
    return int(H[m].max()) if np.any(m) else 0

Ts=[2.0,4.0,6.0,8.0,10.0,12.0,16.0,20.0]
means=[]; stds=[]
for T in Ts:
    vals=np.array([top_height_fast(T,61000+int(T*10)*1000+s) for s in range(300)],float)
    means.append(vals.mean()); stds.append(vals.std(ddof=1))
    print(f'T={T}: meanH={vals.mean():.2f} std={vals.std(ddof=1):.3f} skew={stats.skew(vals):.3f}')
means=np.array(means); stds=np.array(stds); Ts=np.array(Ts)
for lo in [2.0,4.0]:
    m=Ts>=lo; beta=np.polyfit(np.log(Ts[m]),np.log(stds[m]),1)[0]
    print(f'fit T>={lo}: beta={beta:.3f}')
print(f'mean slope={np.polyfit(Ts,means,1)[0]:.3f} (kappa~{np.polyfit(Ts,means,1)[0]*0.2:.3f})')
