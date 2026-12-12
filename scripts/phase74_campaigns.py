import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh
from scipy.integrate import quad
from ripser import ripser
from pathlib import Path

print('=== A. T^3 persistence, denser (rho=160) ===')
r=np.random.default_rng(4321); Tt=3.5; C=2.5; rho=160.0; N=r.poisson(rho*Tt*C**3)
t=r.random(N)*Tt; X=r.random((N,3))*C
order=np.argsort(t); t=t[order]; X=X[order]
H=np.empty(N,dtype=int)
for i in range(N):
    if i==0: H[i]=1; continue
    dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
    dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
    H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
coords=X[subset]; layers=H[subset]; M=len(subset)
print(f'N={N} hmax={H.max()} slab={M}')
dx=np.abs(coords[:,None,:]-coords[None,:,:]); dx=np.minimum(dx,C-dx)
Dsp=np.sqrt(np.sum(dx*dx,axis=2)); rows=[]; cols=[]; data=[]
for lev in range(kmid-2,kmid+3):
    idxs=np.where(layers==lev)[0]
    if len(idxs)<2: continue
    sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
    for ii,a in enumerate(idxs):
        for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
for lev in range(kmid-2,kmid+2):
    A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
    for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
Dg=dijkstra(G,directed=False)
pick=np.sort(r.choice(M,size=min(500,M),replace=False)); Duse=Dg[np.ix_(pick,pick)]
print(f'using {Duse.shape[0]} pts finite={np.mean(np.isfinite(Duse)):.3f}')
res=ripser(Duse,distance_matrix=True,maxdim=3,thresh=1.3)
for dim in [1,2,3]:
    bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
    print(f' dim{dim} top={[round(float(pers[i]),3) for i in o[:5]]}')

print('\n=== B. XXZ modular spreading N=20 (Delta=0.5) ===')
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.xxz import build_H, entropy_profile, interval_weight
N20=20; Lsub=10; center=4; dim=1<<Lsub
idx=np.arange(dim); bitc=(idx>>(Lsub-1-center))&1
Szc=np.diag(np.where(bitc==1,0.5,-0.5)).astype(float)
H20=build_H(N20,0.5)
vals,vecs=eigsh(H20,k=1,which='SA',tol=1e-10,maxiter=5000)
psi=vecs[:,0]; Psi=psi.reshape(1<<Lsub,1<<(N20-Lsub)); rhoA=Psi@Psi.conj().T
ev,V=np.linalg.eigh(rhoA); ev=np.clip(ev,1e-14,1)
Km=V@np.diag(-np.log(ev))@V.conj().T; Km=np.real_if_close(Km).real
keval,Vk=np.linalg.eigh(Km); Oe=Vk.T@Szc@Vk
for tau in [0.0,0.25,0.5,1.0,2.0]:
    if tau==0: Ot=Szc.astype(complex)
    else:
        Mmat=Oe*np.exp(1j*tau*(keval[:,None]-keval[None,:])); Ot=Vk@Mmat@Vk.T
    ws=[round(float(interval_weight(Ot,Lsub,center,R)),3) for R in [0,1,2,3,4]]
    print(f' tau={tau}: weights R0..4={ws}')

print('\n=== C. Full-slab joint Palm (diamond, correct volumes) ===')
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd
T=9.0; rho_d=15000/(np.pi*T**4/24); ell_d=rho_d**-0.25
P,N=gen4(T,rho_d,9500); Hd=heights_nd(P)
td=P[:,0]; Xd=P[:,1:]; taud=np.sqrt(np.maximum(td**2-np.sum(Xd*Xd,axis=1),0.0))
slab=np.where((taud/ell_d>=7.0)&(taud/ell_d<11.0))[0]
ts=td[slab]; Xs=Xd[slab]; Hs=Hd[slab]; taus=taud[slab]
VB=[0,0.75,1.25,1.75,2.5,np.inf]; XB=[0,1,2,3,4.0001]; TB=[0,0.75,1.25,2.0,np.inf]
nv,nx,nt=len(VB)-1,len(XB)-1,len(TB)-1
cnt=np.zeros((nv,nx,nt)); one=np.zeros((nv,nx,nt))
for i in range(len(slab)):
    dx=np.abs(Xs[i+1:]-Xs[i]); dsp=np.sqrt(np.sum(dx*dx,axis=1)); dt=ts[i+1:]-ts[i]
    dv=((taus[i+1:]-taus[i])/ell_d); dxn=dsp/ell_d; dh=(Hs[i+1:]-Hs[i])
    good=dxn<=4.0
    if not np.any(good): continue
    dtau=np.sqrt(np.maximum(dt[good]**2-dsp[good]**2,0.0))/ell_d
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
def topcap(tau0):
    rmax=(Tt_e**2-tau0**2)/(2*Tt_e)
    val,_=quad(lambda r_:4*np.pi*r_*r_*((Tt_e-r_)-np.sqrt(tau0**2+r_*r_)),0,rmax)
    return val
Vslab=topcap(7.0)-topcap(11.0)
def sample_slab(n,rng):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; tt=rng.random(m)*Tt_e; xyz=(rng.random((m,3))-0.5)*Tt_e
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,Tt_e-tt); keep=rad2<=lim*lim
        PP=np.column_stack([tt[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
        pts.append(PP[(tau>=7.0)&(tau<11.0)])
    return np.vstack(pts)[:n]

rng2=np.random.default_rng(4242)
Ppts=sample_slab(2000,rng2); Qpts=sample_slab(2000,rng2)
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
mean_w=total/cntp; Ctot=(Vslab**2/area)*mean_w; kappa_d=1.265
print(f'Vslab={Vslab:.1f} mean_w={mean_w:.7f} Palm total coeff={Ctot:.3f} per_interface(/{kappa_d*4:.2f})={Ctot/(kappa_d*4):.3f} (direct ~1.93)')
