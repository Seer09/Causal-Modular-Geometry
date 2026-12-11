import numpy as np, itertools
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

def gf2_rank(cols):
    basis={}; rank=0
    for c0 in cols:
        c=c0
        while c:
            p=c.bit_length()-1
            if p in basis: c^=basis[p]
            else: basis[p]=c; rank+=1; break
    return rank

def betti01(U):
    M=len(U); parent=list(range(M))
    def find(z):
        while parent[z]!=z:
            parent[z]=parent[parent[z]]; z=parent[z]
        return z
    edges=[]; eidx={}
    for i,j in itertools.combinations(range(M),2):
        if U[i]&U[j]:
            eidx[(i,j)]=len(edges); edges.append((i,j)); ri,rj=find(i),find(j)
            if ri!=rj: parent[rj]=ri
    b0=len(set(find(i) for i in range(M))); E=len(edges)
    if E==M*(M-1)//2: return b0,0,E,0
    cols=[]
    for i,j,k in itertools.combinations(range(M),3):
        if (i,j) in eidx and (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
            cm=0
            for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
            cols.append(cm)
    return b0,E-M+b0-gf2_rank(cols),E,len(cols)

seed=555; r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
H=np.empty(N,dtype=int)
for i in range(N):
    if i==0: H[i]=1; continue
    dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
    m=(t[i]-t[:i])**2>=dx*dx+dy*dy
    H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
kmid=int(H.max())//2
subset=np.where(np.abs(H-kmid)<=2)[0]
print(f'N={N} hmax={H.max()} slab points={len(subset)}')
coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; Msub=len(subset)
# pairwise torus spatial distances within subset (<=~400 pts fine)
dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
Dsp=np.sqrt(dx*dx+dy*dy)
rows=[]; cols=[]; data=[]
# spatial kNN within same layer
for lev in range(kmid-2,kmid+3):
    idxs=np.where(layers==lev)[0]
    if len(idxs)<2: continue
    sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
    for ii,a in enumerate(idxs):
        for jj in np.argsort(sub[ii])[:6]:
            b=int(idxs[jj]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
# temporal nearest between consecutive layers (by spatial dist)
for lev in range(kmid-2,kmid+2):
    A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
    sub=Dsp[np.ix_(A,B)]
    for ii,a in enumerate(A):
        b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    for jj,b in enumerate(B):
        a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
G=sp.csr_matrix((data,(rows,cols)),shape=(Msub,Msub)); G=G.maximum(G.T)
Dg=dijkstra(G,directed=False)
# sample 120 slab points
samp=np.sort(r.choice(Msub,size=min(120,Msub),replace=False)); M=len(samp)
D=Dg[np.ix_(samp,samp)]
print(f'sample M={M} finite={np.mean(np.isfinite(D)):.3f}')
np.fill_diagonal(D,np.inf); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
print(f'median NN graph distance={d1:.3f}')
for f in [1.3,1.7,2.1,2.6,3.2,4.0]:
    Rad=f*d1; U=[]
    for i in range(M):
        mask=0
        for j in range(M):
            if D[i,j]<=Rad: mask|=(1<<j)
        U.append(mask)
    b0,b1,E,ntr=betti01(U)
    print(f' R/d1={f}: b0={b0} b1={b1} E={E} tris={ntr}')
