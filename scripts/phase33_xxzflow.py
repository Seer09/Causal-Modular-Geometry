import numpy as np
from pathlib import Path
from scipy.sparse.linalg import eigsh
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.xxz import build_H, entropy_profile, interval_weight

N=18; Lsub=9; center=4
dim=1<<Lsub
idx=np.arange(dim); bit4=(idx>>(Lsub-1-center))&1
Sz4=np.diag(np.where(bit4==1,0.5,-0.5)).astype(float)
for Delta in [0.0,0.5,1.0]:
    H=build_H(N,Delta)
    vals,vecs=eigsh(H,k=1,which='SA',tol=1e-10,maxiter=5000)
    psi=vecs[:,0]
    Psi=psi.reshape(1<<Lsub,1<<(N-Lsub)); rho=Psi@Psi.conj().T
    ev,V=np.linalg.eigh(rho); ev=np.clip(ev,1e-14,1)
    Km=V@np.diag(-np.log(ev))@V.conj().T; Km=np.real_if_close(Km).real
    keval,Vk=np.linalg.eigh(Km)
    Oe=Vk.T@Sz4@Vk
    phase=np.exp(1j*np.outer(keval,-keval))  # placeholder overwritten per tau below
    print(f'Delta={Delta}: tau -> weights within R=0..4')
    for tau in [0.0,0.25,0.5,1.0,2.0,4.0]:
        if tau==0:
            Ot=Sz4.astype(complex)
        else:
            M=Oe*np.exp(1j*tau*(keval[:,None]-keval[None,:]))
            Ot=Vk@M@Vk.T
        ws=[round(float(interval_weight(Ot,Lsub,center,R)),3) for R in [0,1,2,3,4]]
        print(f'  tau={tau:.2f}: {ws}')
