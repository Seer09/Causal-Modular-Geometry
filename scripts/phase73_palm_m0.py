import numpy as np
from scipy.interpolate import RegularGridInterpolator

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
slab=np.where((t>=5.0)&(t<7.0))[0]
ts=t[slab]; Xs=X[slab]; Hs=H[slab]
TB=np.array([0,0.5,1.0,1.5,2.0,2.5,3.0,4.0]); XB=np.array([0,1,2,3,4.0001])
nt_,nx_=len(TB)-1,len(XB)-1
cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
npairs=0
for i in range(len(slab)):
    dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
    comp=(dsp<=4*ell)&(dt>=dsp)
    if not np.any(comp): continue
    js=np.where(comp)[0]+i+1
    for jj,j in enumerate(js):
        if j==i+1:
            mm=0
        else:
            d1=np.sqrt(np.sum((Xs[i+1:j]-Xs[i])**2,axis=1)); d2=np.sqrt(np.sum((Xs[i+1:j]-Xs[j])**2,axis=1))
            mm=int(np.sum((ts[i+1:j]-ts[i]>=d1)&(ts[j]-ts[i+1:j]>=d2)))
        if mm>0: continue
        it=int(np.clip(np.digitize(dt[j-i-1]/ell,TB)-1,0,nt_-1)); ix=int(np.clip(np.digitize(dsp[j-i-1]/ell,XB)-1,0,nx_-1))
        cnt[it,ix]+=1; npairs+=1
        if Hs[j]-Hs[i]==1: one[it,ix]+=1
frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
print(f'm=0 comparable pairs={npairs}')
print('P(dh=1 | m=0, dt/ell x dsp/ell):'); print(np.round(frac,3)); print('counts:'); print(cnt.astype(int))
tc=(TB[:-1]+TB[1:])/2; xc=(XB[:-1]+XB[1:])/2
interp=RegularGridInterpolator((tc,xc),frac,bounds_error=False,fill_value=0.0)

rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; Rmax=4.0; tot=0.0; cntp=0
volball=(4*np.pi/3)*Rmax**3
for _ in range(10):
    n=NS//10
    dt_=rng.random(n)*Tmax; rad=Rmax*rng.random(n)**(1/3)
    z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
    dxvec=z*rad[:,None]
    dtau=np.sqrt(np.maximum(dt_**2-rad**2,0.0))
    void=np.exp(-np.pi*dtau**4/24.0)
    P=interp(np.column_stack([dt_,rad]))
    w=np.where(rad<=dt_,void*P,0.0)
    tot+=np.sum(Tmax*volball*np.abs(dxvec[:,0])*w); cntp+=n
raw=tot/cntp
print(f'Palm(m=0 factorization): raw={raw:.3f} per-layer(x0.75)={raw*0.75:.3f} (direct flat ~1.42)')
