import numpy as np, sys
sys.setrecursionlimit(10000)

def gen(L,rho,seed):
    r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
    idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0],pts[:,1],N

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
    def __init__(self,n):
        self.n=n; self.g=[[] for _ in range(n)]
    def add_edge(self,fr,to,cap):
        fwd=[to,cap,None]  # to,cap,rev index placeholder
        rev=[fr,0,fwd]
        fwd[2]=rev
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
            self.it[v]=i; to,cap,rev=self.g[v][i]
            if cap>0 and self.level[v]<self.level[to]:
                ret=self.dfs(to,t,min(f,cap))
                if ret:
                    # update
                    self.g[v][i][1]-=ret; rev[1]+=ret; return ret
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

seedmap={2.0:100,2.5:101,3.0:102,3.5:103,4.0:104,5.0:105}
for L in [3.5,4.0,5.0]:
    u,v,N=gen(L,120.0,seedmap[L]); edges=cover_edges(u,v)
    indeg=np.zeros(N,int); outdeg=np.zeros(N,int)
    for a,b in edges: outdeg[a]+=1; indeg[b]+=1
    S=N; T=N+1; din=Dinic(N+2); INF=N+5
    for a,b in edges: din.add_edge(a,b,1)
    mins=np.where(indeg==0)[0]; maxs=np.where(outdeg==0)[0]
    for a in mins: din.add_edge(S,int(a),INF)
    for a in maxs: din.add_edge(int(a),T,INF)
    val=din.maxflow(S,T)
    print(f'L={L} N={N} edges={len(edges)} minima={len(mins)} maxima={len(maxs)} directed_mincut={val} cut/(L/ell0)={val/(L*np.sqrt(120)):.3f}')
