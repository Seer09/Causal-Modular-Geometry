import numpy as np, sys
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

print('=== A. Smooth Hermite-window BW basis (XX chain) ===')
def xx_K(N,L):
    start=(N-L)//2
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
    return V@np.diag(np.log((1-nuc)/nuc))@V.T

N=1000; L=120; K=xx_K(N,L); xs=np.arange(L)-(L-1)/2; R=L/2; kF=np.pi/2
centers=np.arange(-54,60,12)  # 10 block centres
sigma=6.0
def hermite(m,y):
    if m==0: return np.ones_like(y)
    if m==1: return y
    if m==2: return (y*y-1)/np.sqrt(2)
    if m==3: return (y**3-3*y)/np.sqrt(6)
    raise ValueError

def leakage_of_basis(W):
    Q,_=np.linalg.qr(W)
    KQ=Q.conj().T@K@Q; KQ=(KQ+KQ.conj().T)/2
    KW=K@Q; leak=np.linalg.norm(KW-Q@KQ)/np.linalg.norm(KW)
    return Q,KQ,leak

# top-hat comparison (right movers, block 12)
nb=len(centers); b=12
Vt=np.zeros((L,nb),dtype=complex)
for B in range(nb):
    js=np.arange(B*b,(B+1)*b); Vt[js,B]=np.exp(1j*kF*js)/np.sqrt(b)
_,_,leak_top=leakage_of_basis(Vt)
print(f' top-hat block basis leakage={leak_top:.3f}')
basis_by_M={}
for M in [1,2,3,4]:
    cols=[]
    for c0 in centers:
        y=(xs-c0)/sigma; env=np.exp(-y*y/2)*np.exp(1j*kF*np.arange(L))
        for m in range(M): cols.append(hermite(m,y)*env)
    W=np.column_stack(cols); Q,KQ,leak=leakage_of_basis(W); basis_by_M[M]=(Q,KQ,W)
    print(f' Hermite windows modes/block={M}: leakage={leak:.3f}')
# trajectory: initial centre-block Gaussian (mode0 at centre +6), full vs projected (M=3)
evals,Vfull=np.linalg.eigh(K)
for M in [3]:
    Q,KQ,W=basis_by_M[M]; evalsQ,VQ=np.linalg.eigh(KQ)
    B0=5; x0=centers[B0]
    psi0=W[:,B0*M+0]; psi0=psi0/np.linalg.norm(psi0)
    coeff_full=Vfull.T@psi0; coeffQ=Q.conj().T@psi0
    print(f' trajectory M={M} initial block centre x0={x0}')
    print('  tau   full_mean  proj_mean  continuum')
    for tau in [0,0.04,0.08,0.12,0.16]:
        psi=Vfull@(np.exp(1j*tau*evals)*coeff_full); p=np.abs(psi)**2; mf=float(np.sum(p*xs)/p.sum())
        psi_site=Q@(VQ@(np.exp(1j*tau*evalsQ)*(VQ.conj().T@coeffQ))); pp=np.abs(psi_site)**2; mp=float(np.sum(pp*xs)/pp.sum())
        pred=R*np.tanh(np.arctanh(x0/R)-np.pi*tau)
        print(f'  {tau:.2f}  {mf:9.3f}  {mp:9.3f}  {pred:9.3f}')

print('\n=== B. Periodic slice homology, multi-seed ===')
def periodic_test(seed):
    r=np.random.default_rng(seed); T=4.0; C=4.0; rho=80.0; N=r.poisson(rho*T*C)
    t=r.random(N)*T; x=r.random(N)*C
    dt=t[:,None]-t[None,:]; dx=np.abs(x[:,None]-x[None,:]); dxc=np.minimum(dx,C-dx); LE=(dt>=0)&(dt>=dxc)
    band=np.where(np.abs(t-T/2)<0.25)[0]; band=band[np.argsort(x[band])]
    pick=np.linspace(0,len(band)-1,56).round().astype(int); A=band[sorted(set(pick))]; M=len(A)
    past=[]
    for a in A:
        mask=0
        for j in np.where(LE[a])[0]: mask|=(1<<int(j))
        past.append(mask)
    D=np.zeros((M,M),dtype=int)
    for i in range(M):
        for j in range(M): D[i,j]=(past[i]^past[j]).bit_count()
    np.fill_diagonal(D,10**9); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
    out=[]
    for f in [1.6,2.6,3.4,5.0,8.0,14.0]:
        Rad=f*d1; U=[]
        for i in range(M):
            mask=0
            for j in range(M):
                if D[i,j]<=Rad: mask|=(1<<j)
            U.append(mask)
        b0,b1,E=homology_from_U(U); out.append((f,b0,b1))
    return out

for sd in [555,556,557]:
    out=periodic_test(sd); plat=[f for f,b0,b1 in out if (b0,b1)==(1,1)]
    print(f' seed={sd}: plateau_Rf={plat} detail={out}')

print('\n=== C. Min-cut coefficient, 8 seeds ===')
def gen2(L,rho,seed):
    r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
    idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy(),N

def cover_edges(u,v):
    N=len(u); edges=[]
    for i in range(N):
        fut=v[i+1:]
        if len(fut)==0: continue
        mask=fut>v[i]; vals=np.where(mask,fut,np.inf); cum=np.minimum.accumulate(vals)
        prevmin=np.empty_like(cum); prevmin[0]=np.inf; prevmin[1:]=cum[:-1]
        js=np.where(mask & (fut<prevmin))[0]+i+1
        for j in js: edges.append((i,int(j)))
    return edges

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

def mincut_once(L,rho,seed):
    u,v,N=gen2(L,rho,seed); edges=cover_edges(u,v)
    indeg=np.zeros(N,int); outdeg=np.zeros(N,int)
    for a,b in edges: outdeg[a]+=1; indeg[b]+=1
    S=N; T=N+1; din=Dinic(N+2); INF=N+5
    for a,b in edges: din.add_edge(a,b,1)
    for a in np.where(indeg==0)[0]: din.add_edge(S,int(a),INF)
    for a in np.where(outdeg==0)[0]: din.add_edge(int(a),T,INF)
    return din.maxflow(S,T)

rho=120.0; ell0=1/np.sqrt(rho); means=[]
for L in [3.0,4.0,5.0]:
    vals=[]
    for si in range(8):
        seed=7000+int(L*10)*100+si; vals.append(mincut_once(L,rho,seed))
    vals=np.array(vals,float); means.append((L,vals.mean()))
    print(f' L={L}: cuts={vals.astype(int)} mean={vals.mean():.2f} +- {vals.std(ddof=1):.2f}; ratio_uv={vals.mean()/(L/ell0):.3f} ratio_spacetime={vals.mean()/(L/ell0)/np.sqrt(2):.3f}')
Ls=np.array([m[0] for m in means]); cs=np.array([m[1] for m in means])
slope=np.polyfit(np.log(Ls),np.log(cs),1)[0]
print(f' fit logcut vs logL slope={slope:.3f}')
