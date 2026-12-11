import numpy as np
from scipy.spatial import cKDTree

print('=== A. BW velocity convergence vs packet width (XX, L=240) ===')
def xx_K(N,L):
    start=(N-L)//2
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
    return V@np.diag(np.log((1-nuc)/nuc))@V.T

N=1200; L=240; K=xx_K(N,L); evals,V=np.linalg.eigh(K)
R=L/2; xs=np.arange(L)-(L-1)/2; j0=L//2; x0=xs[j0]
print(f' pi*R={np.pi*R:.2f}')
for D in [1,5,11,21,41,81,159,239]:
    v=0.0
    for d in range(1,D+1,2):
        if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
    print(f'  kernel velocity D<={D}: {v:.2f} ratio_to_piR={v/(np.pi*R):.3f}')
for sigma in [4.0,7.0,10.0,15.0,20.0]:
    psi0=np.exp(-(xs-x0)**2/(2*sigma*sigma))*np.exp(1j*(np.pi/2)*np.arange(L)); psi0/=np.linalg.norm(psi0)
    coeff=V.T@psi0; tau=0.02
    psi=V@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p/=p.sum(); mean=float(np.sum(p*xs))
    vel=abs(mean-x0)/tau; xi=np.pi*(R*R-x0*x0)/R
    print(f'  sigma={sigma:.0f}: initial velocity={vel:.2f} ratio_to_xi={vel/xi:.3f}')

print('\n=== B. Homology plateau under coarse-graining (2D, thinning) ===')
class BITMax:
    def __init__(self,n): self.n=n; self.a=[0]*(n+1)
    def query(self,i):
        if i<0: return 0
        i+=1; r=0
        while i>0:
            if self.a[i]>r: r=self.a[i]
            i-=i&-i
        return r
    def update(self,i,val):
        i+=1
        while i<=self.n:
            if val>self.a[i]: self.a[i]=val
            i+=i&-i

def heights_longest(u,v):
    comp={val:i for i,val in enumerate(np.unique(v))}; bit=BITMax(len(comp)); h=np.empty(len(u),dtype=int); N=len(u); i=0
    while i<N:
        j=i
        while j<N and u[j]==u[i]: j+=1
        vals=[]
        for k in range(i,j):
            cur=bit.query(comp[v[k]])+1; h[k]=cur; vals.append((comp[v[k]],cur))
        for idx,val in vals: bit.update(idx,val)
        i=j
    return h

def gf2_rank(cols):
    basis={}; rank=0
    for c0 in cols:
        c=c0
        while c:
            p=c.bit_length()-1
            if p in basis: c^=basis[p]
            else: basis[p]=c; rank+=1; break
    return rank

def homology_from_U(U):
    M=len(U); parent=list(range(M))
    def find(z):
        while parent[z]!=z:
            parent[z]=parent[parent[z]]; z=parent[z]
        return z
    edges=[]; eidx={}
    for i in range(M):
        for j in range(i+1,M):
            if U[i]&U[j]:
                eidx[(i,j)]=len(edges); edges.append((i,j)); ri,rj=find(i),find(j)
                if ri!=rj: parent[rj]=ri
    b0=len(set(find(i) for i in range(M))); E=len(edges)
    if E==M*(M-1)//2: return b0,0,E
    cols=[]
    for i in range(M):
        for j in range(i+1,M):
            if (i,j) not in eidx: continue
            for k in range(j+1,M):
                if (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
                    cm=0
                    for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
                    cols.append(cm)
    return b0,E-M+b0-gf2_rank(cols),E

def gen2(L,rho,seed):
    r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
    idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy(),N

L0=3.5; u0,v0,N0=gen2(L0,120.0,902)
for pkeep in [1.0,0.5,0.25]:
    r=np.random.default_rng(4242); mask=r.random(N0)<pkeep
    u=u0[mask]; v=v0[mask]; N=len(u)
    # ensure sorted by u (subset of sorted array preserves)
    h=heights_longest(u,v); s=u+v
    band=np.where(np.abs(s-L0)<0.08)[0]; band=band[np.argsort(u[band])]
    A=[]; lastv=np.inf
    for pp in band:
        if v[pp]<lastv: A.append(int(pp)); lastv=v[pp]
    if len(A)>48:
        pick=np.linspace(0,len(A)-1,48).round().astype(int); A=[A[i] for i in sorted(set(pick))]
    A=np.array(A)
    def le(p,q): return (u[p]<=u[q]) and (v[p]<=v[q])
    distA=np.full(N,10**9)
    for a in A:
        comp=((u<=u[a])&(v<=v[a]))|((u>=u[a])&(v>=v[a])); d=np.abs(h-h[a]); distA[comp]=np.minimum(distA[comp],d[comp])
    out=[]
    for rr in [0,1,2,4,8,16]:
        thick=np.where(distA<=rr)[0]; pos={int(p):i for i,p in enumerate(thick)}; U=[]
        for a in A:
            m=0
            for pp in thick:
                if le(pp,a) or le(a,pp): m|=(1<<pos[int(pp)])
            U.append(m)
        b0,b1,E=homology_from_U(U); out.append((rr,b0,b1))
    onset=[rr for rr,b0,b1 in out if b0==1]
    print(f' keep={pkeep}: N={N} antichain={len(A)} onset_r={onset[0] if onset else None} detail={out}')

print('\n=== C. 4D ball-boundary link count (stacked graph) ===')
def gen4(T,rho,seed):
    r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
    while got<Nt:
        m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

def heights_4d(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    return H

T=5.0; rho4=70.0; P,N=gen4(T,rho4,8300); H=heights_4d(P)
ell=rho4**-0.25; nl=int(H.max())+1; kmid=nl//2
print(f' T={T} N={N} hmax={nl} ell={ell:.3f} midlayer={kmid}')
# subset: layers kmid-1..kmid+1
subset=np.where(np.abs(H-kmid)<=1)[0]
pos_in={int(g):i for i,g in enumerate(subset)}
coords=P[subset,1:]; layers=H[subset]
edges=set()
# spatial kNN within each layer
for lev in [kmid-1,kmid,kmid+1]:
    idxs=np.where(layers==lev)[0]
    if len(idxs)<2: continue
    tree=cKDTree(coords[idxs]); dist,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
    for ii,row in enumerate(ind):
        for jj in row:
            a,b=int(idxs[ii]),int(idxs[jj])
            if a!=b: edges.add((min(a,b),max(a,b)))
# temporal nearest between consecutive layers
for lev in [kmid-1,kmid]:
    A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
    if len(A)==0 or len(B)==0: continue
    treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
    for ii,p in enumerate(A): q=B[nn[ii]]; edges.add((int(min(p,q)),int(max(p,q))))
    treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
    for ii,p in enumerate(B): q=A[nn[ii]]; edges.add((int(min(p,q)),int(max(p,q))))
edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
print(f' subset points={len(subset)} edges={len(edges)}')
counts=[]
for rball in [0.5,0.8,1.1,1.4]:
    inside=rad<=rball
    c=sum(1 for a,b in edges if inside[a]!=inside[b]); counts.append((rball,c))
    area=4*np.pi*rball*rball
    print(f'  r={rball}: boundary_edges={c} coeff_vs_area/ell^2={c/(area/ell**2):.4f}')
rs=np.array([c[0] for c in counts]); cs=np.array([c[1] for c in counts],float)
print(f' fit slope logcount vs logr = {np.polyfit(np.log(rs),np.log(cs),1)[0]:.3f} (expect 2 for area law)')
