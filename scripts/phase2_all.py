import numpy as np, sys
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
sys.setrecursionlimit(100000)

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

def gen2(L,rho,seed):
    r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
    idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]
    return pts[:,0].copy(),pts[:,1].copy(),N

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
    return h,int(h.max()) if N else 0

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
    if E==M*(M-1)//2:
        return b0,0,E,0
    cols=[]
    for i in range(M):
        for j in range(i+1,M):
            if (i,j) not in eidx: continue
            for k in range(j+1,M):
                if (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
                    cm=0
                    for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
                    cols.append(cm)
    b1=E-M+b0-gf2_rank(cols)
    return b0,b1,E,len(cols)

# ---------- 1) stacked-slice D, multi-seed ----------
print('=== A. Stacked-slice D multi-seed ===')
def stacked_ds(L,rho,seed):
    u,v,N=gen2(L,rho,seed); h,hmax=heights_longest(u,v); x=(u-v)/2
    dh=4; layer=h//dh; nl=int(layer.max())+1
    layers=[np.where(layer==k)[0] for k in range(nl)]; rows=[]; cols=[]
    for idxs in layers:
        if len(idxs)<2: continue
        order=idxs[np.argsort(x[idxs])]; xs=x[order]; gaps=np.diff(xs); med=np.median(gaps)
        for a,b,g in zip(order[:-1],order[1:],gaps):
            if med==0 or g<6*med: rows.append(a); cols.append(b)
    for k in range(nl-1):
        A=layers[k]; B=layers[k+1]
        if len(A)==0 or len(B)==0: continue
        oa=np.argsort(x[A]); ob=np.argsort(x[B]); A=A[oa]; B=B[ob]; xa=x[A]; xb=x[B]
        pos=np.searchsorted(xa,xb)
        for jj,p in enumerate(B):
            cand=[]
            if pos[jj]<len(A): cand.append(A[pos[jj]])
            if pos[jj]>0: cand.append(A[pos[jj]-1])
            q=min(cand,key=lambda qq: abs(x[qq]-x[p])); rows.append(p); cols.append(q)
        pos=np.searchsorted(xb,xa)
        for ii,p in enumerate(A):
            cand=[]
            if pos[ii]<len(B): cand.append(B[pos[ii]])
            if pos[ii]>0: cand.append(B[pos[ii]-1])
            q=min(cand,key=lambda qq: abs(x[qq]-x[p])); rows.append(p); cols.append(q)
    rows=np.array(rows); cols=np.array(cols)
    Amat=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N)); Amat=Amat+Amat.T; Amat.data[:]=1.0; Amat.setdiag(0); Amat.eliminate_zeros()
    ncomp,_=csgraph.connected_components(Amat,directed=False)
    deg=np.asarray(Amat.sum(axis=1)).ravel(); deg[deg==0]=1; Dm12=sp.diags(1/np.sqrt(deg))
    R=24; r=np.random.default_rng(99); Z=r.choice([-1.0,1.0],size=(N,R)); V=Z.copy(); traces={}
    rec=[5,8,12,20,30,50,80,120]
    for step in range(1,121):
        V=(V+Dm12@(Amat@(Dm12@V)))/2
        if step in rec: traces[step]=float(np.mean(np.sum(Z*V,axis=0))/N)
    steps=np.array(rec,float); pt=np.array([traces[int(s)] for s in rec])
    sel=pt>5.0/N
    slope=np.polyfit(np.log(steps[sel]),np.log(pt[sel]),1)[0]
    return -2*slope,Amat.nnz/N,ncomp,N

for L,seeds in [(3.0,[310,311,312]),(4.0,[410,411,412])]:
    vals=[]
    for sd in seeds:
        ds,ad,nc,N=stacked_ds(L,120.0,sd); vals.append(ds)
        print(f' L={L} seed={sd} N={N} avgdeg={ad:.2f} comp={nc} d_s={ds:.3f}')
    print(f' -> L={L}: mean d_s={np.mean(vals):.3f} +- {np.std(vals,ddof=1):.3f}')

# ---------- 2) nerve homology multi-seed (interval slice) ----------
print('\n=== B. Thickened-antichain nerve, multi-seed ===')
def nerve_seed(seed):
    L=3.5; rho=120.0; u,v,N=gen2(L,rho,seed); h,hmax=heights_longest(u,v); s=u+v
    band=np.where(np.abs(s-L)<0.08)[0]; band=band[np.argsort(u[band])]
    A=[]; lastv=np.inf
    for p in band:
        if v[p]<lastv: A.append(int(p)); lastv=v[p]
    if len(A)>48:
        pick=np.linspace(0,len(A)-1,48).round().astype(int); A=[A[i] for i in sorted(set(pick))]
    A=np.array(A)
    def le(p,q): return (u[p]<=u[q]) and (v[p]<=v[q])
    distA=np.full(N,10**9)
    for a in A:
        comp=((u<=u[a])&(v<=v[a]))|((u>=u[a])&(v>=v[a])); d=np.abs(h-h[a]); distA[comp]=np.minimum(distA[comp],d[comp])
    out=[]
    for r in [0,1,2,4,8,16,32]:
        thick=np.where(distA<=r)[0]; pos={int(p):i for i,p in enumerate(thick)}; U=[]
        for a in A:
            mask=0
            for p in thick:
                if le(p,a) or le(a,p): mask|=(1<<pos[int(p)])
            U.append(mask)
        b0,b1,E,tri=homology_from_U(U); out.append((r,b0,b1,E))
    return out

for sd in [902,903,904]:
    out=nerve_seed(sd)
    onset=[r for r,b0,b1,E in out if b0==1]
    print(f' seed={sd}: onset_r={onset[0] if onset else None} max_b1={max(b1 for _,_,b1,_ in out)} detail={out}')

# ---------- 3) periodic slice S^1 homology via past-symdiff Cech nerve ----------
print('\n=== C. Periodic slice (S^1) Cech nerve by past symmetric-difference distance ===')
def periodic_test(seed=555):
    r=np.random.default_rng(seed); T=4.0; C=4.0; rho=80.0; N=r.poisson(rho*T*C)
    t=r.random(N)*T; x=r.random(N)*C
    # order matrix le[i,j]=True if point j <= i (j in past of i), t sorted not necessary
    dt=t[:,None]-t[None,:]; dx=np.abs(x[:,None]-x[None,:]); dxc=np.minimum(dx,C-dx)
    LE=(dt>=0)&(dt>=dxc)
    band=np.where(np.abs(t-T/2)<0.25)[0]; band=band[np.argsort(x[band])]
    # thin to 56 evenly by x
    if len(band)>56:
        pick=np.linspace(0,len(band)-1,56).round().astype(int); A=band[sorted(set(pick))]
    else: A=band
    M=len(A)
    past=[]
    for a in A:
        mask=0
        idxs=np.where(LE[a])[0]
        for j in idxs: mask|=(1<<int(j))
        past.append(mask)
    D=np.zeros((M,M),dtype=int)
    for i in range(M):
        for j in range(M): D[i,j]=(past[i]^past[j]).bit_count()
    np.fill_diagonal(D,10**9); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
    print(f' N={N} slice_sample={M} median_nn_symdiff={d1}')
    for f in [0.7,0.9,1.1,1.3,1.6,2.0,2.6,3.4,5.0]:
        R=f*d1; U=[]
        for i in range(M):
            mask=0
            for j in range(M):
                if D[i,j]<=R: mask|=(1<<j)
            U.append(mask)
        b0,b1,E,tri=homology_from_U(U)
        print(f'  R/d1={f:.1f} R={R:.0f}: b0={b0} b1={b1} E={E} triangles={tri}')
periodic_test()

# ---------- 4) larger 3D estimators + log-corrected fit ----------
print('\n=== D. Larger 3D runs + log correction ===')
def gen3(T,rho3,seed):
    r=np.random.default_rng(seed); V=np.pi*T**3/12; Nt=int(round(rho3*V)); pts=[]; got=0
    while got<Nt:
        m=8192; t=r.random(m)*T; xx=(r.random(m)-0.5)*T; yy=(r.random(m)-0.5)*T
        keep=np.sqrt(xx*xx+yy*yy)<=np.minimum(t,T-t); block=np.column_stack([t[keep],xx[keep],yy[keep]]); pts.append(block); got+=len(block)
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

def chain_rel_3d(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
    for i in range(N):
        if i==0: Larr[i]=1; continue
        dt=t[i]-t[:i]; dd=np.sqrt(np.sum((X[:i]-X[i])**2,axis=1)); m=dt>=dd
        rel+=int(np.sum(m)); Larr[i]=(np.max(Larr[:i][m])+1) if np.any(m) else 1
    return int(Larr.max()),rel/(N*(N-1)/2)

rows=[]
for idx,T in enumerate([3.0,4.0,5.0,6.0,7.0]):
    P,N=gen3(T,150.0,2200+idx); Lc,frac=chain_rel_3d(P); rows.append((T,N,Lc,frac))
    print(f' T={T} N={N} longest={Lc} L/N^(1/3)={Lc/N**(1/3):.3f} L/[N^(1/3)(lnN)^(2/3)]={Lc/(N**(1/3)*(np.log(N))**(2/3)):.3f} frac={frac:.4f}')
Ns=np.array([r[1] for r in rows],float); Lcs=np.array([r[2] for r in rows],float)
beta=np.polyfit(np.log(Ns),np.log(Lcs),1)[0]
alpha=np.polyfit(np.log(np.log(Ns)),np.log(Lcs)-np.log(Ns)/3,1)[0]
print(f' pure-power fit: slope={beta:.3f} -> d={1/beta:.3f}')
print(f' fixed 1/3 power + log correction: alpha={alpha:.3f} (compare 2/3)')
print(f' comparable fraction mean={np.mean([r[3] for r in rows]):.4f} +- {np.std([r[3] for r in rows]):.4f}')
