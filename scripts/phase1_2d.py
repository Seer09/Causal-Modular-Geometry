import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
from scipy.linalg import eigvalsh

rng_global = np.random.default_rng(20261211)

class BITMax:
    def __init__(self,n): self.n=n; self.a=[0]*n
    def update(self,i,val):
        i+=1
        while i<=self.n:
            if val>self.a[i-1]: self.a[i-1]=val
            i+=i&-i
    def query(self,i): # max over [0..i], i may -1
        if i<0: return 0
        i+=1; r=0
        while i>0:
            r=max(r,self.a[i-1]); i-=i&-i
        return r

class BITSum:
    def __init__(self,n): self.n=n; self.a=[0]*(n+1)
    def add(self,i,v):
        i+=1
        while i<=self.n:
            self.a[i]+=v; i+=i&-i
    def sum(self,i):
        if i<0: return 0
        i+=1; r=0
        while i>0:
            r+=self.a[i]; i-=i&-i
        return r

def longest_chain(v_sorted_by_u):
    # compress v
    comp={val:i for i,val in enumerate(np.unique(v_sorted_by_u))}
    bit=BITMax(len(comp)); best=0
    for v in v_sorted_by_u:
        idx=comp[v]; cur=bit.query(idx)+1; best=max(best,cur); bit.update(idx,cur)
    return best

def comparable_pairs(u,v):
    # sort by u descending, count previous (larger u) with v>= current v
    order=np.argsort(-u); vs=v[order]
    comp={val:i for i,val in enumerate(np.unique(v))}
    bit=BITSum(len(comp)); total=0; inserted=0
    for vv in vs:
        idx=comp[vv]
        total += inserted - bit.sum(idx-1)
        bit.add(idx,1); inserted+=1
    return total

def gen(L,rho,seed):
    r=np.random.default_rng(seed)
    N=r.poisson(rho*L*L)
    pts=r.random((N,2))*L  # u,v in [0,L]^2
    idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]
    return pts[:,0],pts[:,1],N

def cover_crossing_count(u,v,L):
    s=u+v; N=len(u); cnt=0; total_links=0
    for i in range(N):
        fut=v[i+1:]
        if len(fut)==0: continue
        mask=fut>v[i]
        vals=np.where(mask,fut,np.inf)
        cum=np.minimum.accumulate(vals)
        prevmin=np.empty_like(cum); prevmin[0]=np.inf; prevmin[1:]=cum[:-1]
        cmask=mask & (fut<prevmin)
        js=np.where(cmask)[0]+i+1
        total_links+=len(js)
        cnt+=int(np.sum((s[i]<L)&(s[js]>=L)))
    return cnt,total_links

def slice_analysis(u,v,L,rho,seed):
    s=u+v; x=(u-v)/2
    w=0.18
    m=np.abs(s-L)<w
    xs=np.sort(x[m]); M=len(xs)
    if M<10: return None
    # path graph consecutive in x
    A=np.zeros((M,M))
    for i in range(M-1): A[i,i+1]=A[i+1,i]=1.0
    deg=A.sum(axis=1); Dm12=np.diag(1/np.sqrt(deg))
    Lsym=np.eye(M)-Dm12@A@Dm12
    evals=eigvalsh(Lsym)
    ts=np.logspace(0,3,25)
    pt=np.array([np.mean(np.exp(-t*evals)) for t in ts])
    # fit slope where pt in [0.25,0.02]
    sel=(pt<0.25)&(pt>0.02)
    if np.sum(sel)>=3:
        slope=np.polyfit(np.log(ts[sel]),np.log(pt[sel]),1)[0]
    else: slope=np.nan
    # homology of clique complex on line points vs radius
    gaps=np.diff(xs); dxmed=np.median(gaps)
    hom=[]
    for rf in [0.75,1,1.5,2,3,4,6,9]:
        r=rf*dxmed
        parent=list(range(M))
        def find(a):
            while parent[a]!=a:
                parent[a]=parent[parent[a]]; a=parent[a]
            return a
        def union(a,b):
            ra,rb=find(a),find(b)
            if ra!=rb: parent[rb]=ra
        edges=[]
        for i in range(M):
            j=i+1
            while j<M and xs[j]-xs[i]<=r:
                edges.append((i,j)); union(i,j); j+=1
        b0=len(set(find(i) for i in range(M)))
        eidx={e:k for k,e in enumerate(edges)}
        cols=[]
        for i in range(M):
            # triangles i<j<k with xk-xi<=r
            js=[j for j in range(i+1,M) if xs[j]-xs[i]<=r]
            for jj in js:
                for kk in range(jj+1,M):
                    if xs[kk]-xs[i]<=r:
                        mask=0
                        for e in [(jj,kk),(i,kk),(i,jj)]: mask |= (1<<eidx[e])
                        cols.append(mask)
        # rank over GF(2), columns as bit ints over edge rows
        basis={}; rank=0
        for c0 in cols:
            c=c0
            while c:
                p=c.bit_length()-1
                if p in basis: c ^= basis[p]
                else: basis[p]=c; rank+=1; break
        E=len(edges); b1=E-M+b0-rank
        hom.append((rf,b0,b1,E))
    return dict(M=M,dxmed=float(dxmed),slope=float(slope),hom=hom,pt_range=(float(pt.min()),float(pt.max())))

def full_graph_spectral_dimension(u,v,rho,kappa=4.0,R=40,tmax=60,seed=1):
    N=len(u); rows=[]; cols=[]
    thresh=kappa/rho
    for i in range(N):
        js=np.arange(i+1,N)
        du=u[js]-u[i]; dv=v[js]-v[i]
        m=(dv>=0)&(du*dv<=thresh)
        jj=js[m]
        rows.extend([i]*len(jj)); cols.extend(jj.tolist())
    rows=np.array(rows); cols=np.array(cols)
    A=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N)); A=A+A.T
    A.data[:]=1.0
    ncomp,labels=csgraph.connected_components(A,directed=False)
    deg=np.asarray(A.sum(axis=1)).ravel(); deg[deg==0]=1
    Dm12=sp.diags(1/np.sqrt(deg))
    S=Dm12@A@Dm12
    # lazy walk operator P=(I+S)/2; Hutchinson trace estimate
    r=np.random.default_rng(seed)
    Z=r.choice([-1.0,1.0],size=(N,R))
    V=Z.copy(); traces=[]
    # apply S: Dm12 A Dm12
    for step in range(1,tmax+1):
        SV=Dm12@(A@(Dm12@V))
        V=(V+SV)/2
        if step in [1,2,3,4,5,7,10,14,20,28,40,50,60]:
            tr=np.mean(np.sum(Z*V,axis=0))
            traces.append((step,tr/N))
    steps=np.array([a for a,b in traces],float); pt=np.array([b for a,b in traces])
    sel=(steps>=5)&(steps<=40)&(pt>0)
    slope=np.polyfit(np.log(steps[sel]),np.log(pt[sel]),1)[0] if np.sum(sel)>=3 else np.nan
    return dict(edges=A.nnz//2,avgdeg=float(A.nnz/N),ncomp=int(ncomp),dspec=float(-2*slope),steps=steps,pt=pt,traces=traces)

print('=== 2D Phase 1: CMG (Causal Modular Geometry) ===')
rho=120.0; ell0=1/np.sqrt(rho)
Ls=[2.0,2.5,3.0,3.5,4.0,5.0]
rows=[]
for idx,L in enumerate(Ls):
    u,v,N=gen(L,rho,100+idx)
    Lc=longest_chain(v)
    comp=comparable_pairs(u,v); tot=N*(N-1)/2; frac=comp/tot if tot else np.nan
    cnt,links=cover_crossing_count(u,v,L)
    rows.append((L,N,Lc,frac,cnt,links))
    print(f'L={L:.1f} N={N} longest={Lc} L/sqrt(N)={Lc/np.sqrt(N):.3f} comparable_frac={frac:.4f} cover_links={links} crossing_midline={cnt} cross/(L/ell0)={cnt/(L/ell0):.3f}')
    if L in [3.0,4.0]:
        sa=slice_analysis(u,v,L,rho,200+idx)
        print(f'  slice: M={sa["M"]} dxmed={sa["dxmed"]:.4f} heat_slope={sa["slope"]:.3f} -> spatial_dim={-2*sa["slope"]:.3f}')
        print('  slice homology (r/dxmed,b0,b1,E):',sa['hom'])
        fg=full_graph_spectral_dimension(u,v,rho,kappa=4.0,seed=300+idx)
        print(f'  full local graph: edges={fg["edges"]} avgdeg={fg["avgdeg"]:.2f} components={fg["ncomp"]} spectral_dim={fg["dspec"]:.3f}')
        print('   return probs:',[(int(s),round(float(p),5)) for s,p in fg['traces']])

Ls_arr=np.array([r[0] for r in rows]); Ns=np.array([r[1] for r in rows],float); Lcs=np.array([r[2] for r in rows],float); cnts=np.array([r[4] for r in rows],float)
slope_chain=np.polyfit(np.log(Ns),np.log(Lcs),1)[0]
slope_cross=np.polyfit(np.log(Ls_arr),np.log(cnts),1)[0]
print(f'FIT longest chain: logL vs logN slope={slope_chain:.3f} -> d_chain={1/slope_chain:.3f}')
print(f'FIT crossing links: logC vs logL slope={slope_cross:.3f} (1=length law, 2=area/volume law in 2D)')
print(f'comparable fraction mean={np.mean([r[3] for r in rows]):.4f} (square uv interval expectation 0.5)')
