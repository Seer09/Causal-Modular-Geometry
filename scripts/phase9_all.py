import numpy as np, sys
from scipy.spatial import cKDTree
sys.setrecursionlimit(100000)

print('=== A. BW velocity scaling collapse vs sigma/R (XX) ===')
N=1000
H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
for L in [80,120,240]:
    start=(N-L)//2; A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.T
    evals,Vk=np.linalg.eigh(K)
    R=L/2; xs=np.arange(L)-(L-1)/2; j0=L//2; x0=xs[j0]; xi=np.pi*(R*R-x0*x0)/R
    print(f' L={L} R={R:.0f} xi(center)={xi:.1f}')
    for frac in [0.05,0.10,0.175,0.25]:
        sigma=frac*R
        psi0=np.exp(-(xs-x0)**2/(2*sigma*sigma))*np.exp(1j*(np.pi/2)*np.arange(L)); psi0/=np.linalg.norm(psi0)
        coeff=Vk.T@psi0; tau=0.02
        psi=Vk@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p/=p.sum(); mean=float(np.sum(p*xs))
        vel=abs(mean-x0)/tau
        print(f'  sigma/R={frac:.3f} sigma={sigma:.1f} velocity_ratio={vel/xi:.3f}')

print('\n=== B. 4D ball-boundary min-cut (stacked subset graph) ===')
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

T=5.0; rho4=70.0; P,N=gen4(T,rho4,8300); H=heights_4d(P); ell=rho4**-0.25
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
print(f' N={N} subset={M} edges={len(edges)} ell={ell:.3f}')
for rball in [0.5,0.8,1.1,1.4]:
    inside=rad<=rball
    crossing=sum(1 for a,b in edges if inside[a]!=inside[b])
    S=M; TT=M+1; din=Dinic(M+2); INF=M+5
    for a,b in edges: din.add_edge(a,b,1); din.add_edge(b,a,1)
    for a in np.where(inside)[0]: din.add_edge(S,int(a),INF)
    for a in np.where(~inside)[0]: din.add_edge(int(a),TT,INF)
    mc=din.maxflow(S,TT); area=4*np.pi*rball*rball
    print(f'  r={rball}: crossing={crossing} mincut={mc} coeff_mincut_vs_area/ell2={mc/(area/ell**2):.4f}')
