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

for seed in [555,556,557]:
    r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
    # heights DP
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
        m=(t[i]-t[:i])**2 >= dx*dx+dy*dy
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2
    mid=np.where(H==kmid)[0]
    # sample at most 80 from mid layer (evenly by x+y sort)
    if len(mid)>80:
        pick=np.linspace(0,len(mid)-1,80).round().astype(int); mid=mid[sorted(set(pick))]
    M=len(mid); X=x[mid]; Y=y[mid]
    # pairwise torus spatial distances
    dx=np.abs(X[:,None]-X[None,:]); dx=np.minimum(dx,C-dx)
    dy=np.abs(Y[:,None]-Y[None,:]); dy=np.minimum(dy,C-dy)
    Dsp=np.sqrt(dx*dx+dy*dy)
    # kNN graph k=6, weights=spatial dist
    rows=[]; cols=[]; data=[]
    Dtmp=Dsp.copy(); np.fill_diagonal(Dtmp,np.inf)
    for i in range(M):
        nn=np.argsort(Dtmp[i])[:6]
        for j in nn:
            rows.append(i); cols.append(int(j)); data.append(Dsp[i,j])
    G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
    Dg=dijkstra(G,directed=False)
    if not np.all(np.isfinite(Dg)):
        print(f'seed={seed}: mid layer graph disconnected, finite frac={np.mean(np.isfinite(Dg)):.2f}'); continue
    np.fill_diagonal(Dg,10**9); d1=np.median(np.min(Dg,axis=1)); np.fill_diagonal(Dg,0)
    print(f'seed={seed} N={N} hmax={H.max()} midlayer_M={M} median_nn_graphdist={d1:.3f}')
    for f in [1.2,1.6,2.0,2.4,2.8,3.4,4.2]:
        Rad=f*d1; U=[]
        for i in range(M):
            mask=0
            for j in range(M):
                if Dg[i,j]<=Rad: mask|=(1<<j)
            U.append(mask)
        b0,b1,E,ntr=betti01(U)
        print(f'  R/d1={f:.1f}: b0={b0} b1={b1} E={E} tris={ntr}')
