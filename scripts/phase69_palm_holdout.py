import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.integrate import quad
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9501); H=heights_nd(P)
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
def Pjoint(dv,dx_,dtau):
    iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
    c=cnt[iv,ix,it]; f=frac[iv,ix,it]
    return np.where(c>=20,f,frac_v[iv])

# direct height-1 crossing coeff on seed9501 (interfaces kmid-1->kmid, kmid->kmid+1), r=2.4 physical
nl=int(H.max())+1; kmid=nl//2; rad=np.linalg.norm(X,axis=1)
tot_cross=0
for lev in [kmid-1,kmid]:
    A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
    treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=4*ell)
    for ii,p in enumerate(A):
        for jj in pairs[ii]:
            q=B[jj]
            if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2) and (rad[p]<=2.4)!=(rad[q]<=2.4):
                tot_cross+=1
area_phys=4*np.pi*2.4**2
print(f'direct seed9501: crossing height-1 pairs={tot_cross} coeff/interface={tot_cross/2/(area_phys/ell**2):.3f}')

# Palm shells with correct volumes
Tt_e=18.4
def topcap(tau0):
    rmax=(Tt_e**2-tau0**2)/(2*Tt_e)
    val,_=quad(lambda r:4*np.pi*r*r*((Tt_e-r)-np.sqrt(tau0**2+r*r)),0,rmax)
    return val
V1c=topcap(8.5)-topcap(9.5); V2c=topcap(9.5)-topcap(10.5)
def sample_shell(tau_lo,tau_hi,n,rng):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; tt=rng.random(m)*Tt_e; xyz=(rng.random((m,3))-0.5)*Tt_e
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt_e-tt); keep=rad2<=lim*lim
        PP=np.column_stack([tt[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
        pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
    return np.vstack(pts)[:n]

rng=np.random.default_rng(4242)
Ppts=sample_shell(8.5,9.5,1500,rng); Qpts=sample_shell(9.5,10.5,1500,rng)
tauP=np.sqrt(np.maximum(Ppts[:,0]**2-np.sum(Ppts[:,1:]**2,axis=1),0.0))
tauQ=np.sqrt(np.maximum(Qpts[:,0]**2-np.sum(Qpts[:,1:]**2,axis=1),0.0))
radP=np.linalg.norm(Ppts[:,1:],axis=1); radQ=np.linalg.norm(Qpts[:,1:],axis=1)
rball=4.91; area=4*np.pi*rball**2; total=0.0; cntp=0
for i0 in range(0,len(Ppts),250):
    P=Ppts[i0:i0+250]; rP=radP[i0:i0+250]; tP=tauP[i0:i0+250]
    dt=Qpts[None,:,0]-P[:,None,0]; dx=Qpts[None,:,1:]-P[:,None,1:]
    dsp=np.sqrt(np.sum(dx*dx,axis=2)); dtau=np.sqrt(np.maximum(dt*dt-dsp*dsp,0.0)); dv=tauQ[None,:]-tP[:,None]
    cross=(rP[:,None]<=rball)!=(radQ[None,:]<=rball)
    w=np.where(dsp<=4.0,Pjoint(dv,dsp,dtau)*cross,0.0)
    total+=w.sum(); cntp+=w.size
mean_w=total/cntp; C1=(V1c*V2c/area)*mean_w
print(f'V1c={V1c:.1f} V2c={V2c:.1f} mean_w={mean_w:.7f} Palm C1/interface={C1:.3f}')
