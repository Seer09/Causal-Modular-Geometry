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
slab=np.where((t>=4.0)&(t<8.0))[0]
ts=t[slab]; Xs=X[slab]; Hs=H[slab]
TB=np.arange(0,4.01,0.25); XB=np.array([0,0.5,1.0,1.5,2.0,3.0,4.0001])
nt_,nx_=len(TB)-1,len(XB)-1
cnt=np.zeros((nt_,nx_)); one=np.zeros((nt_,nx_))
for i in range(len(slab)):
    dx=np.abs(Xs[i+1:]-Xs[i]); dx=np.minimum(dx,C-dx); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
    dtn=dt/ell; dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
    good=(dtn<4.0)&(dxn<=4.0)
    if not np.any(good): continue
    it=np.clip(np.digitize(dtn[good],TB)-1,0,nt_-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx_-1)
    np.add.at(cnt,(it,ix),1)
    sel=(dt>=dsp)&(dh==1)
    # map sel back: recompute indices for sel subset
    its=np.clip(np.digitize(dtn[sel],TB)-1,0,nt_-1); ixs=np.clip(np.digitize(dxn[sel],XB)-1,0,nx_-1)
    np.add.at(one,(its,ixs),1)
frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
tc=(TB[:-1]+TB[1:])/2; xc=(XB[:-1]+XB[1:])/2

def palm(Pfun):
    rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; Rmax=4.0; tot=0.0; cntp=0
    volball=(4*np.pi/3)*Rmax**3
    for _ in range(10):
        n=NS//10
        dt=rng.random(n)*Tmax; rad=Rmax*rng.random(n)**(1/3)
        z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
        P=Pfun(dt,rad)
        tot+=np.sum(Tmax*volball*np.abs(z[:,0]*rad)*P); cntp+=n
    return tot/cntp

def P_step(dt,rad):
    it=np.clip(np.digitize(dt,TB)-1,0,nt_-1); ix=np.clip(np.digitize(rad,XB)-1,0,nx_-1)
    return frac[it,ix]

interp_lin=RegularGridInterpolator((tc,xc),frac,bounds_error=False,fill_value=0.0)
def P_lin(dt,rad): return interp_lin(np.column_stack([dt,rad]))

eps=1e-4
interp_log=RegularGridInterpolator((tc,xc),np.log(frac+eps),bounds_error=False,fill_value=np.log(eps))
def P_log(dt,rad): return np.exp(interp_log(np.column_stack([dt,rad])))-eps

for name,fun in [('step',P_step),('linear',P_lin),('log-linear',P_log)]:
    est=palm(fun)
    print(f'{name}: raw={est:.3f} per-layer(x0.75)={est*0.75:.3f} (direct ~1.42)')
