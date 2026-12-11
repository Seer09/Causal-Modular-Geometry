import numpy as np, sys
from scipy.spatial import cKDTree
sys.setrecursionlimit(100000)

def heights_nd(P):
    N=len(P); t=P[:,0].astype(np.float64); X=P[:,1:].astype(np.float64); H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    return H

def gen_diamond(T,rho,seed,dim):
    # dim = spatial dims (2 for 3D spacetime, 3 for 4D)
    r=np.random.default_rng(seed)
    if dim==3:
        V=np.pi*T**4/24
    else:
        V=np.pi*T**3/12
    Nt=int(round(rho*V)); pts=[]; got=0
    while got<Nt:
        m=16384; t=r.random(m)*T; xyz=(r.random((m,dim))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

class Dinic:
    def __init__(self,n): self.n=n; self.g=[[] for _ in range(n)]
    def add_edge(self,fr,to,cap):
        fwd=[to,cap,None]; rev=[fr,0,fwd]; fwd[2]=rev; self.g[fr].append(fwd); self.g[to].append(rev)
    def bfs(self,s,t):
        self.level=[-1]*self.n; q=[s]; self.level[s]=0
        for v in q:
            for to,cap,rev in self.g[v]:
                if cap>0 and self.level[to]<0: self.level[to]=self.level[v]+1; q.append(to)
        return self.level[t]>=0
    def dfs(self,v,t,f):
        if v==t: return f
        for i in range(self.it[v],len(self.g[v])):
            self.it[v]=i; e=self.g[v][i]; to,cap,rev=e
            if cap>0 and self.level[v]<self.level[to]:
                ret=self.dfs(to,t,f if f<cap else cap)
                if ret: e[1]-=ret; rev[1]+=ret; return ret
        return 0
    def maxflow(self,s,t):
        flow=0
        while self.bfs(s,t):
            self.it=[0]*self.n
            while True:
                f=self.dfs(s,t,10**9)
                if not f: break
                flow+=f
        return flow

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

print('=== A. 4D ball-boundary counts at larger T ===')
for (T,rho,radii) in [(6.0,70.0,[0.8,1.2,1.6,2.0]),(7.0,50.0,[0.8,1.2,1.6,2.0,2.4])]:
    P,N=gen_diamond(T,rho,8400+int(T*10),3); H=heights_nd(P); ell=rho**-0.25
    nl=int(H.max())+1; kmid=nl//2
    subset=np.where(np.abs(H-kmid)<=1)[0]; coords=P[subset,1:]; layers=H[subset]; M=len(subset)
    edges=set()
    for lev in [kmid-1,kmid,kmid+1]:
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        tree=cKDTree(coords[idxs]); _,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
        for ii,row in enumerate(ind):
            for jj in row:
                a,b=int(idxs[ii]),int(idxs[jj])
                if a!=b: edges.add((min(a,b),max(a,b)))
    for lev in [kmid-1,kmid]:
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
        treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
        for ii,p in enumerate(A): q=int(B[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
        treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
        for ii,p in enumerate(B): q=int(A[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
    edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
    print(f' T={T} rho={rho} N={N} hmax={nl} subset={M} edges={len(edges)} ell={ell:.3f}')
    cs=[]
    for rb in radii:
        inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b]); cs.append(c)
        print(f'  r={rb}: crossing={c} coeff={c/((4*np.pi*rb*rb)/ell**2):.3f}')
    rs=np.array(radii); cs=np.array(cs,float)
    print(f'  slope logcount vs logr = {np.polyfit(np.log(rs),np.log(cs),1)[0]:.3f}')
    if T==6.0:
        rb=1.2; inside=rad<=rb; S=M; TT=M+1; din=Dinic(M+2); INF=M+5
        for a,b in edges: din.add_edge(a,b,1); din.add_edge(b,a,1)
        for a in np.where(inside)[0]: din.add_edge(S,int(a),INF)
        for a in np.where(~inside)[0]: din.add_edge(int(a),TT,INF)
        print(f'  Dinic spot-check T=6 r=1.2: mincut={din.maxflow(S,TT)} (crossing={cs[len(radii)//2-1] if False else "see above"})')

print('\n=== B. 3D thickened-antichain homology ===')
for seed in [8501,8502]:
    T=4.0; rho=150.0; P,N=gen_diamond(T,rho,seed,2); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]
    band=np.where(np.abs(t-T/2)<0.08)[0]; band=band[np.argsort(X[band,0])]
    A=[]
    for p in band:
        ok=True
        for q in A:
            if abs(t[p]-t[q]) >= np.linalg.norm(X[p]-X[q]): ok=False; break
        if ok: A.append(int(p))
    if len(A)>40:
        pick=np.linspace(0,len(A)-1,40).round().astype(int); A=[A[i] for i in sorted(set(pick))]
    A=np.array(A); print(f' seed={seed} N={N} antichain={len(A)}')
    # comparability to each a (vectorized rows)
    compA=[]
    for a in A:
        dt=np.abs(t-t[a]); dd=np.sqrt(np.sum((X-X[a])**2,axis=1)); compA.append(dt>=dd)
    compA=np.array(compA)
    distA=np.full(N,10**9)
    for ai,a in enumerate(A):
        d=np.abs(H-H[a]); m=compA[ai]; distA[m]=np.minimum(distA[m],d[m])
    out=[]
    for rr in [0,1,2,4,8,16]:
        thick=np.where(distA<=rr)[0]; pos={int(p):i for i,p in enumerate(thick)}; U=[]
        for ai in range(len(A)):
            mask=0
            for p in thick:
                if compA[ai,p]: mask|=(1<<pos[int(p)])
            U.append(mask)
        b0,b1,E=homology_from_U(U); out.append((rr,b0,b1,E))
    print(f'  detail={out}')
