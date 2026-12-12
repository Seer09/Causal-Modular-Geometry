import numpy as np
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

# --- empirical all-pairs joint table from diamond slab ---
T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9500); H=heights_nd(P)
t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
VB=[0,0.75,1.25,1.75,2.5,np.inf]; XB=[0,1,2,3,4.0001]; TB=[0,0.75,1.25,2.0,np.inf]
nv,nx,nt=len(VB)-1,len(XB)-1,len(TB)-1
cnt=np.zeros((nv,nx,nt)); one=np.zeros((nv,nx,nt))
for i in range(len(slab)):
    dx=np.abs(Xs[i+1:]-Xs[i]); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
    dv=((taus[i+1:]-taus[i])/ell); dxn=dsp/ell; dh=(Hs[i+1:]-Hs[i])
    good=dxn<=4.0
    if not np.any(good): continue
    dtau=np.sqrt(np.maximum(dt[good]**2-dsp[good]**2,0.0))/ell
    iv=np.clip(np.digitize(dv[good],VB)-1,0,nv-1); ix=np.clip(np.digitize(dxn[good],XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
    np.add.at(cnt,(iv,ix,it),1)
    sel=(dt[good]>=dsp[good])&(dh[good]==1)
    np.add.at(one,(iv[sel],ix[sel],it[sel]),1)
frac=np.where(cnt>0,one/np.maximum(cnt,1),0.0)
cnt_v=cnt.sum(axis=(1,2)); one_v=one.sum(axis=(1,2)); frac_v=one_v/np.maximum(cnt_v,1)
print('marginal P(dh=1 and comp | dtau_vertex bin):',np.round(frac_v,4))

def Pjoint(dv,dx_,dtau):
    iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
    c=cnt[iv,ix,it]; f=frac[iv,ix,it]
    return np.where(c>=20,f,frac_v[iv])

# --- Palm shell MC ---
Tt=18.4
def sample_shell(tau_lo,tau_hi,n,rng):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; tt=rng.random(m)*Tt; xyz=(rng.random((m,3))-0.5)*Tt
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt-tt); keep=rad2<=lim*lim
        PP=np.column_stack([tt[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
        pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
    return np.vstack(pts)[:n]

rng=np.random.default_rng(4242)
Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
rball=4.91; area=4*np.pi*rball**2; total=0.0; cntp=0
for i0 in range(0,len(Ppts),250):
    P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
    dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
    dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0))
    comp=(dt*dt)>=dsp*dsp; dv=tauQ[None,:]-tP[:,None]
    cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
    w=np.where(dsp<=4.0,Pjoint(dv,dsp,dtau)*cross,0.0)
    total+=w.sum(); cntp+=w.size
mean_w=total/cntp; C1=(V1*V2/area)*mean_w
print(f'Palm diamond joint all-pairs: mean_w={mean_w:.6f} C1 per interface={C1:.3f} (measured direct ~1.93)')
