import numpy as np
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

print('=== Gap1: pi-flux half-plane modular slope vs temperature ===')
def bond_slope(Lx,Ly,beta):
    N=Lx*Ly
    def site(x,y): return y*Lx+x
    H=np.zeros((N,N),dtype=complex)
    for y in range(Ly):
        for x in range(Lx):
            i=site(x,y)
            if x+1<Lx:
                j=site(x+1,y); H[i,j]=H[j,i]=-1.0
            if y+1<Ly:
                j=site(x,y+1); sgn=(1.0 if x%2==0 else -1.0); H[i,j]=H[j,i]=-sgn
    evals,evecs=np.linalg.eigh(H)
    if np.isinf(beta): f=(evals<0).astype(float)
    else: f=1.0/(np.exp(np.clip(beta*evals,-60,60))+1.0)
    C=(evecs*f)@evecs.conj().T
    A=np.array([site(x,y) for x in range(Lx//2) for y in range(Ly)])
    CA=C[np.ix_(A,A)]; nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-12,1-1e-12)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.conj().T; K=np.real_if_close(K).real
    pos={int(s):i for i,s in enumerate(A)}; prof=[]
    for x in range(Lx//2-1):
        vals=[abs(K[pos[site(x,y)],pos[site(x+1,y)]]) for y in range(Ly)]
        prof.append((int((Lx//2-1)-x),float(np.mean(vals))))
    prof.sort(); near=[(d,v) for d,v in prof if d<=4]
    slope=np.polyfit([d for d,v in near],[v for d,v in near],1)[0]
    return slope,prof

for beta in [np.inf,20.0,10.0,5.0,2.0,1.0]:
    s,prof=bond_slope(24,16,beta)
    print(f' beta={beta}: near-cut slope={s:.3f} profile d1..4={[round(v,2) for d,v in prof[:4]]}')

print('\n=== Gap3: full-slab Palm integral (diamond, all-pairs joint table) ===')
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
def Pjoint(dv,dx_,dtau):
    iv=np.clip(np.digitize(dv,VB)-1,0,nv-1); ix=np.clip(np.digitize(dx_,XB)-1,0,nx-1); it=np.clip(np.digitize(dtau,TB)-1,0,nt-1)
    c=cnt[iv,ix,it]; f=frac[iv,ix,it]
    return np.where(c>=20,f,frac_v[iv])

Tt_e=18.4
def sample_slab(n,rng):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; tt=rng.random(m)*Tt_e; xyz=(rng.random((m,3))-0.5)*Tt_e
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt_e-tt); keep=rad2<=lim*lim
        PP=np.column_stack([tt[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
        pts.append(PP[(tau>=7.0)&(tau<11.0)])
    return np.vstack(pts)[:n]

rng=np.random.default_rng(4242)
Ppts=sample_slab(2000,rng); Qpts=sample_slab(2000,rng)
from scipy.integrate import quad
def _topcap(tau0):
    rmax=(Tt_e**2-tau0**2)/(2*Tt_e)
    val,_=quad(lambda r:4*np.pi*r*r*((Tt_e-r)-np.sqrt(tau0**2+r*r)),0,rmax)
    return val
Vslab=_topcap(7.0)-_topcap(11.0)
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
mean_w=total/cntp; Ctot=(Vslab**2/area)*mean_w
# interfaces in slab: dtau range 4 ell * kappa(1.265)
n_int=1.265*4.0
print(f'Vslab={Vslab:.1f} mean_w={mean_w:.7f} Palm total={Ctot:.1f} per_interface(/{n_int:.2f})={Ctot/n_int:.3f} (direct ~1.93)')
