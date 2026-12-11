import numpy as np
from scipy.stats import norm

# ell=1 units, rho=1. Diamond T=18.4 (T9 physical / ell=0.489). Mid shells tau in [8.5,9.5] and [9.5,10.5].
T=18.4
def sample_shell(tau_lo,tau_hi,n,rng):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; t=rng.random(m)*T; xyz=(rng.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        P=np.column_stack([t[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(P[:,0]**2-np.sum(P[:,1:]**2,axis=1),0.0))
        sel=(tau>=tau_lo)&(tau<tau_hi)
        pts.append(P[sel])
    return np.vstack(pts)[:n]

rng=np.random.default_rng(4242)
Ppts=sample_shell(8.5,9.5,1500,rng)
Qpts=sample_shell(9.5,10.5,1500,rng)
V1=np.pi*(9.5**4-8.5**4)/24; V2=np.pi*(10.5**4-9.5**4)/24
tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
kappa=1.35; sigma=0.60; s=np.sqrt(2)*sigma
rball=4.91; area=4*np.pi*rball**2
total=0.0; cnt=0
for i0 in range(0,len(Ppts),250):
    P=Ppts[i0:i0+250]; tP=tauP[i0:i0+250]; rP=radP[i0:i0+250]
    dt=Qpts[None,:,0]-P[:,None,0]
    dx=Qpts[None,:,1:]-P[:,None,1:]
    dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau2=dt*dt-dsp*dsp
    comp=dtau2>=0
    dtau=np.sqrt(np.maximum(dtau2,0.0))
    dtau_vert=tauQ[None,:]-tP[:,None]
    mu=kappa*dtau_vert
    Ph=norm.cdf((1.5-mu)/s)-norm.cdf((0.5-mu)/s)
    void=np.exp(-np.pi*dtau**4/24.0)
    cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
    w=np.where(comp,Ph*void*cross,0.0)
    total+=w.sum(); cnt+=w.size
mean_w=total/cnt
C1_total=(V1*V2/area)*mean_w
print(f'shell volumes V1={V1:.1f} V2={V2:.1f} pair_mean_weight={mean_w:.5f}')
print(f'Palm estimate total (2 interfaces) C1={C1_total:.3f}; per interface={C1_total/2:.3f}')
print(f'measured direct counting: per interface ~1.93 (total ~3.86) at r/ell=4.91')
