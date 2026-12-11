import numpy as np

seed=8600; r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
t=r.random(N)*Tt; X=r.random((N,3))*C
order=np.argsort(t); t=t[order]; X=X[order]
H=np.empty(N,dtype=int)
for i in range(N):
    if i==0: H[i]=1; continue
    dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
    dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
    H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
rho=N/(Tt*C**3); ell=rho**-0.25
slope,intercept=np.polyfit(t,H,1)
res=H-(slope*t+intercept)
print(f'N={N} ell={ell:.3f} slope dh/dt={slope:.3f} (kappa*rho^1/4={slope/rho**0.25:.3f}) intercept={intercept:.3f}')
print(f'residual std overall={res.std():.3f} height units')
for lo in range(0,12,2):
    m=(t>=lo)&(t<lo+2)
    print(f' t in [{lo},{lo+2}): std={res[m].std():.3f} mean={res[m].mean():.3f} n={np.sum(m)}')
# spatial correlation of residuals for nearby pairs (sample pairs within same t-bin)
rng=np.random.default_rng(1); pairs=[]
idx=np.arange(N)
for _ in range(4000):
    i=rng.integers(0,N); j=rng.integers(0,N)
    if i==j: continue
    dx=np.abs(X[i]-X[j]); dx=np.minimum(dx,C-dx); d=np.linalg.norm(dx)
    if d<2*ell and abs(t[i]-t[j])<ell:
        pairs.append((res[i],res[j]))
pairs=np.array(pairs)
print(f'nearby pairs={len(pairs)} corr(res_i,res_j)={np.corrcoef(pairs[:,0],pairs[:,1])[0,1]:.3f}' if len(pairs)>10 else 'too few pairs')
# layer t-width implied: t std at fixed h ~ res_std/slope
print(f'implied t-std at fixed h = {res.std()/slope:.3f} abs = {res.std()/slope/ell:.3f} ell')
