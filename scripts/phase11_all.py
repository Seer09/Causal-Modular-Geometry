import numpy as np, itertools, sys
from scipy.spatial import cKDTree
sys.setrecursionlimit(100000)

def gf2_rank(cols):
    basis={}; rank=0
    for c0 in cols:
        c=c0
        while c:
            p=c.bit_length()-1
            if p in basis: c^=basis[p]
            else: basis[p]=c; rank+=1; break
    return rank

def betti_from_U(U):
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
    if E==M*(M-1)//2: return b0,0,0,E,0,0
    tris=[]; tidx={}
    for t in itertools.combinations(range(M),3):
        if U[t[0]]&U[t[1]]&U[t[2]]:
            tidx[t]=len(tris); tris.append(t)
    cols2=[]
    for (i,j,k) in tris:
        cm=0
        for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
        cols2.append(cm)
    r2=gf2_rank(cols2); b1=E-M+b0-r2
    cols3=[]
    for tet in itertools.combinations(range(M),4):
        if U[tet[0]]&U[tet[1]]&U[tet[2]]&U[tet[3]]:
            cm=0
            for face in itertools.combinations(tet,3):
                if face in tidx: cm|=(1<<tidx[face])
            cols3.append(cm)
    r3=gf2_rank(cols3); b2=(len(tris)-r2)-r3
    return b0,b1,b2,E,len(tris),len(cols3)

print('=== A. Periodic T^2 slice homology (3D spacetime, spatial torus) ===')
for seed in [555,556]:
    r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=50.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    dt=t[:,None]-t[None,:]
    dx=np.abs(x[:,None]-x[None,:]); dx=np.minimum(dx,C-dx)
    dy=np.abs(y[:,None]-y[None,:]); dy=np.minimum(dy,C-dy)
    LE=(dt>=0)&(dt*dt>=dx*dx+dy*dy)
    band=np.where(np.abs(t-Tt/2)<0.2)[0]
    pick=r.choice(band,size=min(36,len(band)),replace=False); A=np.sort(pick); M=len(A)
    past=[]
    for a in A:
        mask=0
        for j in np.where(LE[a])[0]: mask|=(1<<int(j))
        past.append(mask)
    D=np.zeros((M,M),dtype=int)
    for i in range(M):
        for j in range(M): D[i,j]=(past[i]^past[j]).bit_count()
    np.fill_diagonal(D,10**9); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
    print(f' seed={seed} N={N} sample={M} median_nn_symdiff={d1}')
    for f in [1.2,1.8,2.6,3.6,5.0,8.0]:
        Rad=f*d1; U=[]
        for i in range(M):
            mask=0
            for j in range(M):
                if D[i,j]<=Rad: mask|=(1<<j)
            U.append(mask)
        b0,b1,b2,E,ntr,ntet=betti_from_U(U)
        print(f'  R/d1={f:.1f}: b0={b0} b1={b1} b2={b2} E={E} tris={ntr} tets={ntet}')

print('\n=== B. 4D ball counts with thicker mid-slab (T=7) ===')
def gen4(T,rho,seed):
    r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
    while got<Nt:
        m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

def heights_nd(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    return H

T=7.0; rho=50.0; P,N=gen4(T,rho,8407); H=heights_nd(P); ell=rho**-0.25
nl=int(H.max())+1; kmid=nl//2
for halfwidth in [1,3]:
    subset=np.where(np.abs(H-kmid)<=halfwidth)[0]; coords=P[subset,1:]; layers=H[subset]
    edges=set(); levs=range(kmid-halfwidth,kmid+halfwidth+1)
    for lev in levs:
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        tree=cKDTree(coords[idxs]); _,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
        for ii,row in enumerate(ind):
            for jj in row:
                a,b=int(idxs[ii]),int(idxs[jj])
                if a!=b: edges.add((min(a,b),max(a,b)))
    for lev in range(kmid-halfwidth,kmid+halfwidth):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
        treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
        for ii,p in enumerate(A): q=int(B[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
        treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
        for ii,p in enumerate(B): q=int(A[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
    edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
    print(f' halfwidth={halfwidth} subset={len(subset)} edges={len(edges)}')
    for rb in [0.8,1.2,1.6,2.0,2.4]:
        inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
        print(f'  r={rb}: crossing={c} coeff={c/((4*np.pi*rb*rb)/ell**2):.3f}')
