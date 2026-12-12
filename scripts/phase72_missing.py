import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh
from scipy.stats import norm
from ripser import ripser
from pathlib import Path

print('=== A. T^3 spatial slice persistence (4D spacetime) ===')
r=np.random.default_rng(4321); Tt=3.5; C=2.5; rho=80.0; N=r.poisson(rho*Tt*C**3)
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
Dsp=np.sqrt(np.sum(dx*dx,axis=2))
rows=[]; cols=[]; data=[]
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
if M>420:
    pick=np.sort(r.choice(M,size=420,replace=False)); Duse=Dg[np.ix_(pick,pick)]
else:
    Duse=Dg
print(f'using {Duse.shape[0]} pts, finite={np.mean(np.isfinite(Duse)):.3f}')
res=ripser(Duse,distance_matrix=True,maxdim=3,thresh=1.6)
for dim in [1,2,3]:
    bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
    print(f' dim{dim} top persistences={[round(float(pers[i]),3) for i in o[:5]]}')

print('\n=== B. XXZ modular spreading at N=20 (Delta=0.5) ===')
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.xxz import build_H, entropy_profile, interval_weight
N20=20; Lsub=10; center=4; dim=1<<Lsub
idx=np.arange(dim); bitc=(idx>>(Lsub-1-center))&1
Szc=np.diag(np.where(bitc==1,0.5,-0.5)).astype(float)
H20=build_H(N20,0.5)
vals,vecs=eigsh(H20,k=1,which='SA',tol=1e-10,maxiter=5000)
psi=vecs[:,0]
Psi=psi.reshape(1<<Lsub,1<<(N20-Lsub)); rho=Psi@Psi.conj().T
ev,V=np.linalg.eigh(rho); ev=np.clip(ev,1e-14,1)
Km=V@np.diag(-np.log(ev))@V.conj().T; Km=np.real_if_close(Km).real
keval,Vk=np.linalg.eigh(Km); Oe=Vk.T@Szc@Vk
for tau in [0.0,0.25,0.5,1.0,2.0]:
    if tau==0: Ot=Szc.astype(complex)
    else:
        Mmat=Oe*np.exp(1j*tau*(keval[:,None]-keval[None,:])); Ot=Vk@Mmat@Vk.T
    ws=[round(float(interval_weight(Ot,Lsub,center,R)),3) for R in [0,1,2,3,4]]
    print(f' tau={tau}: weights R0..4={ws} (N=18,Delta=0.5 was R0: 1->0.67 at tau=0.25)')

print('\n=== C. Correlated-Gaussian height Palm integral (flat) ===')
rng=np.random.default_rng(123); NS=2000000; Tmax=6.0; Rmax=6.0
kappa=1.35; sigma_h=0.60; Lc=2.5
tot=0.0; cntp=0; volball=(4*np.pi/3)*Rmax**3
for _ in range(10):
    n=NS//10
    dt=rng.random(n)*Tmax
    rad=Rmax*rng.random(n)**(1/3)
    z=rng.normal(size=(n,3)); z/=np.linalg.norm(z,axis=1)[:,None]
    dxvec=z*rad[:,None]
    comp=rad<=dt
    sd=np.sqrt(2*sigma_h**2*(1-np.exp(-rad**2/(2*Lc**2))))
    sd=np.maximum(sd,1e-9)
    mu=kappa*dt
    P=norm.cdf((1.5-mu)/sd)-norm.cdf((0.5-mu)/sd)
    tot+=np.sum(Tmax*volball*np.abs(dxvec[:,0])*np.where(comp,P,0.0)); cntp+=n
raw=tot/cntp
print(f'Palm raw={raw:.3f} per-layer(x0.75)={raw*0.75:.3f} (direct flat ~1.42)')
