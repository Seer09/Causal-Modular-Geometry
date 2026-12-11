import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

def build_H(N,Delta):
    dim=1<<N; s=np.arange(dim)
    diag=np.zeros(dim)
    rows=[]; cols=[]; data=[]
    for j in range(N-1):
        bj=(s>>(N-1-j))&1; bj1=(s>>(N-2-j))&1
        szj=2*bj-1; szj1=2*bj1-1
        diag += (Delta/4.0)*(szj*szj1)
        unlike=bj!=bj1
        src=s[unlike]
        dst=src ^ ((1<<(N-1-j))|(1<<(N-2-j)))
        rows.append(src); cols.append(dst); data.append(np.full(len(src),0.5))
    rows=np.concatenate(rows); cols=np.concatenate(cols); data=np.concatenate(data)
    H=sp.csr_matrix((data,(rows,cols)),shape=(dim,dim))
    H=H+sp.diags(diag)
    return H

def entropy_profile(psi,N):
    out=[]
    for L in range(1,N):
        Psi=psi.reshape(1<<L,1<<(N-L))
        sv=np.linalg.svd(Psi,compute_uv=False); p=sv*sv; p=p[p>1e-15]
        out.append(float(-np.sum(p*np.log(p))))
    return np.array(out)

def interval_weight(K,L,center,Rad):
    # fraction of ||K||_F^2 supported (as Pauli strings) within interval [c-Rad,c+Rad]
    a=max(0,center-Rad); b=min(L-1,center+Rad); I=set(range(a,b+1))
    T=K.reshape([2]*L+[2]*L)
    perm=[]
    for kk in range(L): perm += [kk, L+kk]
    T=np.transpose(T,perm)
    for k in range(L-1,-1,-1):
        if k not in I:
            T=np.trace(T,axis1=2*k,axis2=2*k+1)
    dcomp=2**(L-len(I))
    pnorm2=np.linalg.norm(T)**2/dcomp
    return float(pnorm2/np.linalg.norm(K)**2)

N=18
for Delta in [0.0,0.5,1.0]:
    H=build_H(N,Delta)
    vals,vecs=eigsh(H,k=2,which='SA',tol=1e-10,maxiter=5000)
    order=np.argsort(vals); E0=float(vals[order[0]]); gap=float(vals[order[1]]-vals[order[0]])
    psi=vecs[:,order[0]]
    S=entropy_profile(psi,N)
    Ls=np.arange(1,N)
    chord=(2*N/np.pi)*np.sin(np.pi*Ls/N)
    sel=(Ls>=2)&(Ls<=N-2)
    cfit=np.polyfit(np.log(chord[sel]),S[sel],1)[0]*6
    cpar=[]
    for par in [0,1]:
        selp=sel&(Ls%2==par); cpar.append(float(np.polyfit(np.log(chord[selp]),S[selp],1)[0]*6))
    # modular Hamiltonian for half subsystem L=9
    Lsub=9; Psi=psi.reshape(1<<Lsub,1<<(N-Lsub)); rho=Psi@Psi.conj().T
    ev,V=np.linalg.eigh(rho); ev=np.clip(ev,1e-14,1)
    Km=V@np.diag(-np.log(ev))@V.conj().T; Km=np.real_if_close(Km).real
    center=Lsub//2
    Km_c=Km-(np.trace(Km)/Km.shape[0])*np.eye(Km.shape[0])
    weights=[interval_weight(Km_c,Lsub,center,R) for R in [0,1,2,3,4]]
    print(f'Delta={Delta}: E0={E0:.4f} gap={gap:.4f} gap*N/pi={gap*N/np.pi:.3f} c_fit={cfit:.3f} c_even/odd={cpar[0]:.3f}/{cpar[1]:.3f}')
    print(f'  S(L=2..{N-1})={np.round(S,3)}')
    print(f'  K locality weights by halfwidth R=0..4: {[round(w,3) for w in weights]}')
