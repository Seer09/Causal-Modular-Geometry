import numpy as np
from scipy.stats import norm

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
slope,intercept=np.polyfit(t,H,1); res=H-(slope*t+intercept)
kappa=slope/(rho**0.25)
print(f'ell={ell:.3f} slope={slope:.3f} kappa={kappa:.3f} resid_std={res.std():.3f}')

# residual correlation vs spatial separation in narrow t slice
sl=np.where(np.abs(t-6.0)<0.1)[0]
Xs=X[sl]; rs=res[sl]
dx=np.abs(Xs[:,None,:]-Xs[None,:,:]); dx=np.minimum(dx,C-dx); D=np.sqrt(np.sum(dx*dx,axis=2))
iu=np.triu_indices(len(sl),k=1); d=D[iu]/ell; prod=rs[iu[0]]*rs[iu[1]]; var=np.var(rs)
print(f'slice points={len(sl)} resid_var={var:.3f}')
for lo,hi in [(0,1),(1,2),(2,3),(3,5),(5,8),(8,20)]:
    m=(d>=lo)&(d<hi)
    if np.sum(m)>20: print(f' sep/ell [{lo},{hi}): pairs={np.sum(m)} corr={np.mean(prod[m])/var:.3f}')

# empirical P(dh=1 | comparable, dtau bin) in mid slab
slab=np.where((t>=5.0)&(t<7.0))[0]
ts=t[slab]; Xs=X[slab]; Hs=H[slab]
bins=[(0.0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.0),(2.0,3.0)]
counts=np.zeros(len(bins)); ones=np.zeros(len(bins)); dhsum=np.zeros(len(bins))
sigma=0.60
for i in range(len(slab)):
    dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
    m=(dsp<=4*ell)&(dt>=dsp)
    if not np.any(m): continue
    dtau=np.sqrt(np.maximum(dt[m]**2-dsp[m]**2,0.0))/ell; dh=(Hs[i+1:]-Hs[i])[m]
    for bi,(lo,hi) in enumerate(bins):
        sel=(dtau>=lo)&(dtau<hi); counts[bi]+=np.sum(sel); ones[bi]+=np.sum(dh[sel]==1); dhsum[bi]+=np.sum(dh[sel])
print('dtau/ell bin: count, mean_dh, frac_dh1, Gaussian_model_P')
for bi,(lo,hi) in enumerate(bins):
    mid=(lo+hi)/2; mu=kappa*mid; s=np.sqrt(2)*sigma
    Pg=norm.cdf((1.5-mu)/s)-norm.cdf((0.5-mu)/s)
    print(f' [{lo},{hi}): n={int(counts[bi])} mean_dh={dhsum[bi]/max(counts[bi],1):.3f} frac1={ones[bi]/max(counts[bi],1):.3f} gauss={Pg:.3f}')
