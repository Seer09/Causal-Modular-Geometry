import numpy as np, sys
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
    idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy(),N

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
    return h,int(h.max())

def stacked_edges(u,v,rho_seed=0):
    N=len(u); h,hmax=heights_longest(u,v); x=(u-v)/2
    dh=4; layer=h//dh; nl=int(layer.max())+1
    layers=[np.where(layer==k)[0] for k in range(nl)]; edges=set()
    for idxs in layers:
        if len(idxs)<2: continue
        order=idxs[np.argsort(x[idxs])]; xs=x[order]; gaps=np.diff(xs); med=np.median(gaps)
        for a,b,g in zip(order[:-1],order[1:],gaps):
            if med==0 or g<6*med: edges.add((int(min(a,b)),int(max(a,b))))
    for k in range(nl-1):
        A=layers[k]; B=layers[k+1]
        if len(A)==0 or len(B)==0: continue
        oa=np.argsort(x[A]); ob=np.argsort(x[B]); A=A[oa]; B=B[ob]; xa=x[A]; xb=x[B]
        pos=np.searchsorted(xa,xb)
        for jj,p in enumerate(B):
            cand=[]
            if pos[jj]<len(A): cand.append(A[pos[jj]])
            if pos[jj]>0: cand.append(A[pos[jj]-1])
            q=min(cand,key=lambda qq: abs(x[qq]-x[p])); edges.add((int(min(p,q)),int(max(p,q))))
        pos=np.searchsorted(xb,xa)
        for ii,p in enumerate(A):
            cand=[]
            if pos[ii]<len(B): cand.append(B[pos[ii]])
            if pos[ii]>0: cand.append(B[pos[ii]-1])
            q=min(cand,key=lambda qq: abs(x[qq]-x[p])); edges.add((int(min(p,q)),int(max(p,q))))
    return sorted(edges),layer,nl,h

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

rho=120.0; ell_tx=1/np.sqrt(2*rho)
print(f'ell_tx={ell_tx:.4f}')
for L in [2.0,3.0,4.0,5.0]:
    rows=[]
    for si,seed in enumerate([8100,8101,8102]):
        u,v,N=gen2(L,rho,seed+int(L*10)); edges,layer,nl,h=stacked_edges(u,v)
        k=nl//2-1
        crossing=sum(1 for a,b in edges if set([layer[a],layer[b]])=={k,k+1})
        S=N; T=N+1; din=Dinic(N+2); INF=N+5
        for a,b in edges:
            din.add_edge(a,b,1); din.add_edge(b,a,1)  # undirected unit edge
        src=np.where(layer<=k)[0]; snk=np.where(layer>=k+1)[0]
        for a in src: din.add_edge(S,int(a),INF)
        for a in snk: din.add_edge(int(a),T,INF)
        mc=din.maxflow(S,T)
        rows.append(mc)
        print(f' L={L} seed={seed} N={N} layers={nl} mid={k} crossing_edges={crossing} mincut={mc} cut/(L/ell_tx)={mc/(L/ell_tx):.3f}')
    rows=np.array(rows,float)
    print(f' -> L={L}: mean_mincut={rows.mean():.2f} +- {rows.std(ddof=1):.2f}; coeff_spacetime={rows.mean()/(L/ell_tx):.3f}')
