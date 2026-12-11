import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import dijkstra, maximum_bipartite_matching
from ripser import ripser

print('=== Gap1 check: XXZ twist stiffness + susceptibility velocity (N=16 periodic) ===')
def build_periodic(N,Delta,phi=0.0,hfield=0.0):
    dim=1<<N; s=np.arange(dim)
    diag=np.zeros(dim)
    rows=[]; cols=[]; data=[]
    for j in range(N):
        j1=(j+1)%N
        bj=(s>>(N-1-j))&1; bj1=(s>>(N-1-j1))&1
        diag += (Delta/4.0)*((2*bj-1)*(2*bj1-1))
        unlike=bj!=bj1
        src=s[unlike]; dst=src ^ ((1<<(N-1-j))|(1<<(N-1-j1)))
        if j<N-1:
            vals=np.full(len(src),0.5,dtype=complex)
        else:
            # boundary bond (N-1,0): phase e^{+i phi} if src has bit_{N-1}=0 (S+ there), else e^{-i phi}
            b_last=((src>>(N-1-(N-1)))&1)
            vals=0.5*np.where(b_last==0,np.exp(1j*phi),np.exp(-1j*phi))
        rows.append(src); cols.append(dst); data.append(vals)
    if hfield!=0.0:
        popcount=np.zeros(dim)
        for j in range(N): popcount += (s>>(N-1-j))&1
        diag += -hfield*(popcount-N/2)
    rows=np.concatenate(rows); cols=np.concatenate(cols); data=np.concatenate(data)
    H=sp.csr_matrix((data,(rows,cols)),shape=(dim,dim))+sp.diags(diag.astype(complex))
    return H

def bethe_v(Delta):
    mu=np.arccos(np.clip(Delta,-1,1))
    return (np.pi/2)*(np.sin(mu)/mu) if mu>1e-9 else np.pi/2

N=16
for Delta in [0.0,0.5,1.0]:
    Ephis=[]
    for phi in [-0.4,-0.2,0.0,0.2,0.4]:
        H=build_periodic(N,Delta,phi=phi)
        val=eigsh(H,k=1,which='SA',tol=1e-10,maxiter=5000,return_eigenvectors=False)
        Ephis.append(float(val[0]))
    phis=np.array([-0.4,-0.2,0.0,0.2,0.4]); a2=np.polyfit(phis,Ephis,2)[0]
    rho_s=N*2*a2  # E''=2*a2 ; rho_s = N*E''
    # Sz=1 gap (first excited overall) -> v = sqrt(2*N*gap*rho_s)
    H0=build_periodic(N,Delta,phi=0.0)
    vals2=eigsh(H0,k=2,which='SA',tol=1e-10,maxiter=5000,return_eigenvectors=False)
    gap_sz1=float(abs(vals2[1]-vals2[0]))
    v=float(np.sqrt(2*N*gap_sz1*rho_s))
    print(f'Delta={Delta}: rho_s={rho_s:.3f} gap_Sz1={gap_sz1:.4f} v={v:.3f} Bethe v={bethe_v(Delta):.3f}')

print('\n=== Gap2 check: jitter perturbation bottleneck ===')
def slab_Dg(seed,jitter=0.0):
    r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
        m=(t[i]-t[:i])**2>=dx*dx+dy*dy
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
    coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
    if jitter>0:
        coords=np.mod(coords+r.normal(0,jitter,coords.shape),C)
    dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
    dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
    Dsp=np.sqrt(dx*dx+dy*dy); rows=[]; cols=[]; data=[]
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
    return dijkstra(G,directed=False)

def diagram(D):
    res=ripser(D,distance_matrix=True,maxdim=1,thresh=1.3)
    bars=res['dgms'][1]; fin=bars[np.isfinite(bars[:,1])]
    return fin[(fin[:,1]-fin[:,0])>0.03]

def bottleneck(D1,D2):
    n1,n2=len(D1),len(D2); NN=n1+n2
    def feasible(T):
        rows=[]; cols=[]
        for i in range(n1):
            for j in range(n2):
                if max(abs(D1[i,0]-D2[j,0]),abs(D1[i,1]-D2[j,1]))<=T: rows.append(i); cols.append(j)
        for i in range(n1):
            if (D1[i,1]-D1[i,0])/2<=T: rows.append(i); cols.append(n2+i)
        for j in range(n2):
            if (D2[j,1]-D2[j,0])/2<=T: rows.append(n1+j); cols.append(j)
        for i in range(n2):
            for j in range(n1): rows.append(n1+i); cols.append(n2+j)
        g=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(NN,NN))
        match=maximum_bipartite_matching(g,perm_type='row')
        return np.all(match>=0)
    lo,hi=0.0,1.0
    for _ in range(24):
        mid=(lo+hi)/2
        if feasible(mid): hi=mid
        else: lo=mid
    return hi

Dfull=slab_Dg(555,jitter=0.0); D1=diagram(Dfull)
ell=(60.0)**-0.5
for jit_ell in [0.3,0.6,1.0]:
    Dj=slab_Dg(555,jitter=jit_ell*ell); D2=diagram(Dj)
    print(f' jitter={jit_ell}ell: bottleneck={bottleneck(D1,D2):.3f} (stability bound ~2*jitter_graphdist; top bars 0.66/0.655)')
