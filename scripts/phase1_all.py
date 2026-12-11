import numpy as np, sys, time
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
sys.setrecursionlimit(100000)

# ---------- utilities ----------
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
    # u,v sorted by u asc (then v asc); returns height (longest chain ending at p) and max
    comp={val:i for i,val in enumerate(np.unique(v))}
    bit=BITMax(len(comp)); h=np.empty(len(u),dtype=int)
    # process groups of equal u together (none expected, but be safe)
    i=0; N=len(u)
    while i<N:
        j=i
        while j<N and u[j]==u[i]: j+=1
        vals=[]
        for k in range(i,j):
            cur=bit.query(comp[v[k]])+1; h[k]=cur; vals.append((comp[v[k]],cur))
        for idx,val in vals: bit.update(idx,val)
        i=j
    return h,int(h.max()) if N else 0

def cover_edges(u,v):
    N=len(u); edges=[]
    for i in range(N):
        fut=v[i+1:]
        if len(fut)==0: continue
        mask=fut>v[i]
        vals=np.where(mask,fut,np.inf)
        cum=np.minimum.accumulate(vals)
        prevmin=np.empty_like(cum); prevmin[0]=np.inf; prevmin[1:]=cum[:-1]
        js=np.where(mask & (fut<prevmin))[0]+i+1
        for j in js: edges.append((i,int(j)))
    return edges

# ---------- Dinic (optimized enough) ----------
class Dinic:
    def __init__(self,n):
        self.n=n; self.g=[[] for _ in range(n)]; self.level=[0]*n; self.it=[0]*n
    def add_edge(self,fr,to,cap):
        fwd=[to,cap,None]; rev=[fr,0,fwd]; fwd[2]=rev
        self.g[fr].append(fwd); self.g[to].append(rev)
    def bfs(self,s,t):
        self.level=[-1]*self.n; q=[s]; self.level[s]=0
        for v in q:
            for to,cap,rev in self.g[v]:
                if cap>0 and self.level[to]<0:
                    self.level[to]=self.level[v]+1; q.append(to)
        return self.level[t]>=0
    def dfs(self,v,t,f):
        if v==t: return f
        for i in range(self.it[v],len(self.g[v])):
            self.it[v]=i; e=self.g[v][i]; to,cap,rev=e
            if cap>0 and self.level[v]<self.level[to]:
                ret=self.dfs(to,t,f if f<cap else cap)
                if ret:
                    e[1]-=ret; rev[1]+=ret; return ret
        return 0
    def maxflow(self,s,t):
        flow=0; INF=10**9
        while self.bfs(s,t):
            self.it=[0]*self.n
            while True:
                f=self.dfs(s,t,INF)
                if not f: break
                flow+=f
        return flow

def mincut_once(L,rho,seed):
    u,v,N=gen2(L,rho,seed); edges=cover_edges(u,v)
    indeg=np.zeros(N,int); outdeg=np.zeros(N,int)
    for a,b in edges: outdeg[a]+=1; indeg[b]+=1
    S=N; T=N+1; din=Dinic(N+2); INF=N+5
    for a,b in edges: din.add_edge(a,b,1)
    for a in np.where(indeg==0)[0]: din.add_edge(S,int(a),INF)
    for a in np.where(outdeg==0)[0]: din.add_edge(int(a),T,INF)
    return din.maxflow(S,T),N,len(edges)

print('=== STEP 1: multi-seed directed min-cut scaling (2D) ===')
rho=120.0; ell0=1/np.sqrt(rho)
for L in [2.0,3.0,4.0,5.0]:
    vals=[]
    for si in range(4):
        seed=7000+int(L*10)*100+si
        val,N,E=mincut_once(L,rho,seed); vals.append(val)
        print(f' L={L} seed={seed} N={N} E={E} mincut={val}')
    vals=np.array(vals,float)
    print(f' -> L={L}: mean_cut={vals.mean():.2f} +- {vals.std(ddof=1):.2f}; mean/(L/ell0)={vals.mean()/(L/ell0):.3f}')

# ---------- Step 2: stacked-slice D ----------
print('\n=== STEP 2: stacked-slice D (height layers) ===')
for L,seed in [(3.0,310),(4.0,410)]:
    u,v,N=gen2(L,rho,seed); h,hmax=heights_longest(u,v)
    x=(u-v)/2
    dh=4; layer=h//dh; nl=int(layer.max())+1
    rows=[]; cols=[]
    layers_idx=[np.where(layer==k)[0] for k in range(nl)]
    # spatial edges: consecutive in x within layer if gap not huge
    for idxs in layers_idx:
        if len(idxs)<2: continue
        order=idxs[np.argsort(x[idxs])]; xs=x[order]; gaps=np.diff(xs); med=np.median(gaps) if len(gaps) else 0
        for a,b,g in zip(order[:-1],order[1:],gaps):
            if med==0 or g<6*med:
                rows.append(a); cols.append(b)
    # temporal edges: nearest in x between consecutive layers
    for k in range(nl-1):
        A=layers_idx[k]; B=layers_idx[k+1]
        if len(A)==0 or len(B)==0: continue
        xa=x[A]; xb=x[B]
        oa=np.argsort(xa); ob=np.argsort(xb); A=A[oa]; B=B[ob]; xa=xa[oa]; xb=xb[ob]
        # each in B to nearest in A
        pos=np.searchsorted(xa,xb)
        for jj,p in enumerate(B):
            cand=[]
            if pos[jj]<len(A): cand.append(A[pos[jj]])
            if pos[jj]>0: cand.append(A[pos[jj]-1])
            if cand:
                q=min(cand,key=lambda qq: abs(x[qq]-x[p])); rows.append(p); cols.append(q)
        # each in A to nearest in B
        pos=np.searchsorted(xb,xa)
        for ii,p in enumerate(A):
            cand=[]
            if pos[ii]<len(B): cand.append(B[pos[ii]])
            if pos[ii]>0: cand.append(B[pos[ii]-1])
            if cand:
                q=min(cand,key=lambda qq: abs(x[qq]-x[p])); rows.append(p); cols.append(q)
    rows=np.array(rows); cols=np.array(cols)
    A=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N)); A=A+A.T; A.data[:]=1.0; A.setdiag(0); A.eliminate_zeros()
    ncomp,_=csgraph.connected_components(A,directed=False)
    deg=np.asarray(A.sum(axis=1)).ravel(); deg[deg==0]=1
    Dm12=sp.diags(1/np.sqrt(deg))
    # Hutchinson trace of lazy walk P=(I+S)/2
    R=32; r=np.random.default_rng(99); Z=r.choice([-1.0,1.0],size=(N,R)); V=Z.copy()
    rec_steps=[1,2,3,5,8,12,20,30,50,80,120,180,250]
    traces={}
    for step in range(1,max(rec_steps)+1):
        SV=Dm12@(A@(Dm12@V)); V=(V+SV)/2
        if step in rec_steps:
            traces[step]=float(np.mean(np.sum(Z*V,axis=0))/N)
    steps=np.array(sorted(traces),float); pt=np.array([traces[int(s)] for s in steps])
    sel=(steps>=5)&(steps<=120)&(pt>5.0/N)&(pt>0)
    slope=np.polyfit(np.log(steps[sel]),np.log(pt[sel]),1)[0] if np.sum(sel)>=3 else np.nan
    print(f' L={L} N={N} hmax={hmax} layers={nl} edges={A.nnz//2} avgdeg={A.nnz/N:.2f} components={ncomp}')
    print(f'  return probs: {[(int(s),round(float(traces[int(s)]),6)) for s in steps]}')
    print(f'  fit slope={slope:.3f} -> spectral_dim={-2*slope:.3f} (fit steps {steps[sel].astype(int) if np.any(sel) else []})')

# ---------- Step 3: thickened-antichain nerve homology ----------
print('\n=== STEP 3: thickened-antichain nerve homology (2D slice) ===')
L=3.5; u,v,N=gen2(L,rho,902); h,hmax=heights_longest(u,v); s=u+v
band=np.where(np.abs(s-L)<0.08)[0]
band=band[np.argsort(u[band])]
A=[]; lastv=np.inf
for p in band:
    if v[p]<lastv:
        A.append(int(p)); lastv=v[p]
# thin to at most 48 by stride (still an antichain subset)
if len(A)>48:
    pick=np.linspace(0,len(A)-1,48).round().astype(int); A=[A[i] for i in sorted(set(pick))]
A=np.array(A); M=len(A); print(f' antichain size M={M} (band points {len(band)})')
# comparability matrix p<=q iff u_p<=u_q and v_p<=v_q
def le(p,q): return (u[p]<=u[q]) and (v[p]<=v[q])
# height distance to A (min |h(p)-h(a)| over comparable a)
distA=np.full(N,10**9)
for a in A:
    comp=((u<=u[a])&(v<=v[a]))|((u>=u[a])&(v>=v[a]))
    d=np.abs(h-h[a]); distA[comp]=np.minimum(distA[comp],d[comp])

def gf2_rank(cols):
    basis={}; rank=0
    for c0 in cols:
        c=c0
        while c:
            p=c.bit_length()-1
            if p in basis: c^=basis[p]
            else: basis[p]=c; rank+=1; break
    return rank

for r in [0,1,2,4,7,11,16,24,32,48]:
    thick=np.where(distA<=r)[0]
    pos={int(p):i for i,p in enumerate(thick)}
    U=[]
    for a in A:
        mask=0
        # elements comparable to a within thickened set
        for p in thick:
            if le(p,a) or le(a,p): mask |= (1<<pos[int(p)])
        U.append(mask)
    edges=[]; eidx={}
    parent=list(range(M))
    def find(z):
        while parent[z]!=z:
            parent[z]=parent[parent[z]]; z=parent[z]
        return z
    for i in range(M):
        for j in range(i+1,M):
            if U[i]&U[j]:
                eidx[(i,j)]=len(edges); edges.append((i,j))
                ri,rj=find(i),find(j)
                if ri!=rj: parent[rj]=ri
    b0=len(set(find(i) for i in range(M)))
    cols=[]
    for i in range(M):
        for j in range(i+1,M):
            if (i,j) not in eidx: continue
            for k in range(j+1,M):
                if (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
                    cmask=0
                    for e in [(j,k),(i,k),(i,j)]: cmask |= (1<<eidx[e])
                    cols.append(cmask)
    rank2=gf2_rank(cols); E=len(edges); b1=E-M+b0-rank2
    print(f' r={r:2d} thickened={len(thick):4d} nerve: V={M} E={E} triangles={len(cols)} b0={b0} b1={b1}')

# ---------- Step 4: 3D dimension estimators ----------
print('\n=== STEP 4: 3D dimension estimators ===')
def gen3(T,rho3,seed):
    r=np.random.default_rng(seed)
    V=np.pi*T**3/12; Ntarget=int(round(rho3*V)); pts=[]
    while sum(len(p) for p in pts)<Ntarget:
        m=4096
        t=r.random(m)*T; x=(r.random(m)-0.5)*T; y=(r.random(m)-0.5)*T
        rad=np.sqrt(x*x+y*y); lim=np.minimum(t,T-t); keep=rad<=lim
        pts.append(np.column_stack([t[keep],x[keep],y[keep]]))
    P=np.vstack(pts)[:Ntarget]
    P=P[np.argsort(P[:,0])]
    return P,Ntarget

def chain_and_relations_3d(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
    for i in range(N):
        if i>0:
            dt=t[i]-t[:i]; d=np.sqrt(np.sum((X[:i]-X[i])**2,axis=1)); m=dt>=d
            rel+=int(np.sum(m)); Larr[i]=(np.max(Larr[:i][m])+1) if np.any(m) else 1
        else:
            Larr[i]=1
    return int(Larr.max()), rel/(N*(N-1)/2)

rho3=150.0; rows3=[]
for idx,T in enumerate([2.0,2.5,3.0,3.5,4.0]):
    P,N=gen3(T,rho3,1200+idx); Lc,frac=chain_and_relations_3d(P); rows3.append((T,N,Lc,frac))
    print(f' T={T} N={N} longest={Lc} L/N^(1/3)={Lc/N**(1/3):.3f} comparable_frac={frac:.4f}')
Ns=np.array([r[1] for r in rows3],float); Lcs=np.array([r[2] for r in rows3],float)
slope=np.polyfit(np.log(Ns),np.log(Lcs),1)[0]
print(f' FIT logL vs logN slope={slope:.3f} -> d_chain={1/slope:.3f} (expect ~3)')
print(f' comparable fraction mean={np.mean([r[3] for r in rows3]):.4f}')
