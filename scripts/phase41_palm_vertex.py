import numpy as np
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

# --- empirical P(dh=1 | comparable, dtau_vertex) in diamond slab ---
T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9500); H=heights_nd(P)
t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
slab=np.where((tau/ell>=7.0)&(tau/ell<11.0))[0]
ts=t[slab]; Xs=X[slab]; Hs=H[slab]; taus=tau[slab]
bins=[(0.0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.0),(2.0,2.5),(2.5,3.0),(3.0,4.0)]
counts=np.zeros(len(bins)); ones=np.zeros(len(bins)); dhsum=np.zeros(len(bins))
for i in range(len(slab)):
    dx=Xs[i+1:]-Xs[i]; dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
    m=(dsp<=4*ell)&(dt>=dsp)
    if not np.any(m): continue
    dv=(taus[i+1:]-taus[i])[m]/ell; dh=(Hs[i+1:]-Hs[i])[m]
    for bi,(lo,hi) in enumerate(bins):
        sel=(dv>=lo)&(dv<hi); counts[bi]+=np.sum(sel); ones[bi]+=np.sum(dh[sel]==1); dhsum[bi]+=np.sum(dh[sel])
centers=np.array([(lo+hi)/2 for lo,hi in bins]); fracs=ones/np.maximum(counts,1)
print('dtau_vertex/ell bin: count, mean_dh, frac1')
for bi,(lo,hi) in enumerate(bins):
    print(f' [{lo},{hi}): n={int(counts[bi])} mean_dh={dhsum[bi]/max(counts[bi],1):.3f} frac1={fracs[bi]:.3f}')
def Pemp(dv):
    return np.interp(dv,centers,fracs,left=fracs[0],right=0.0)

# --- Palm shell Monte Carlo with empirical P(dh=1|dtau_vertex), no void factor ---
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
rball=4.91; area=4*np.pi*rball**2; total=0.0; cnt=0
for i0 in range(0,len(Ppts),250):
    P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
    dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
    dsp=np.sqrt(np.sum(dx*dx,axis=2)); comp=(dt*dt)>=dsp*dsp
    dv=tauQ[None,:]-tP[:,None]
    cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
    w=np.where(comp,Pemp(dv)*cross,0.0)
    total+=w.sum(); cnt+=w.size
mean_w=total/cnt; Ctot=(V1*V2/area)*mean_w
print(f'Palm empirical: mean_w={mean_w:.6f} C1_total={Ctot:.3f} per_interface={Ctot/2:.3f} (measured direct ~1.93/interface)')
