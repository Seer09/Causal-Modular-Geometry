import numpy as np, itertools
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from ripser import ripser
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

print('=== Holdout replication (fresh seeds) ===')
# --- 2D dimension ---
class BITMax:
    def __init__(self,n): self.n=n; self.a=[0]*(n+1)
    def query(self,i):
        if i<0: return 0
        i+=1; r=0
        while i>0:
            r=max(r,self.a[i]); i-=i&-i
        return r
    def update(self,i,val):
        i+=1
        while i<=self.n:
            if val>self.a[i]: self.a[i]=val
            i+=i&-i
# fix BITMax indexing (1-based storage a[i] for i in 1..n): use simple O(N^2) DP instead for clarity
def longest2d(u,v):
    order=np.argsort(u); vv=v[order]; N=len(vv); L=np.ones(N,dtype=int)
    for i in range(N):
        m=vv[:i]<=vv[i]
        if np.any(m): L[i]=np.max(L[:i][m])+1
    return int(L.max())

def gen2(L,rho,seed):
    r=np.random.default_rng(seed); N=r.poisson(rho*L*L); pts=r.random((N,2))*L
    idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy(),N

rows=[]
for i,L in enumerate([2.5,3.5,4.5]):
    u,v,N=gen2(L,120.0,21000+i); Lc=longest2d(u,v)
    # comparable fraction via sorting trick O(N log N) with sorted list quantiles: use O(N^2) numpy for N~2400? use BIT sum inline
    comp={val:k for k,val in enumerate(np.unique(v))}
    bit=[0]*(len(comp)+2)
    def bit_add(k):
        k+=1
        while k<len(bit): bit[k]+=1; k+=k&-k
    def bit_sum(k):
        k+=1; s=0
        while k>0: s+=bit[k]; k-=k&-k
        return s
    total=0; ins=0
    for vv in v[::-1]:  # descending u (u ascending array reversed)
        idx=comp[vv]; total+=ins-bit_sum(idx-1); bit_add(idx); ins+=1
    frac=total/(N*(N-1)/2); rows.append((N,Lc)); print(f'2D L={L} N={N} longest={Lc} frac={frac:.4f}')
Ns=np.array([r[0] for r in rows],float); Lcs=np.array([r[1] for r in rows],float)
print(f' 2D d_chain={1/np.polyfit(np.log(Ns),np.log(Lcs),1)[0]:.3f}')

# --- 3D dimension ---
def gen3(T,rho,seed):
    r=np.random.default_rng(seed); V=np.pi*T**3/12; Nt=int(round(rho*V)); pts=[]; got=0
    while got<Nt:
        m=8192; t=r.random(m)*T; xy=(r.random((m,2))-0.5)*T
        rad2=np.sum(xy*xy,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        pts.append(np.column_stack([t[keep],xy[keep]])); got+=int(np.sum(keep))
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

def chain_rel(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
    for i in range(N):
        if i==0: Larr[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
        c=np.count_nonzero(m); rel+=int(c); Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
    return int(Larr.max()), rel/(N*(N-1)/2)

rows=[]
for i,T in enumerate([3.0,4.0,5.0]):
    P,N=gen3(T,150.0,22000+i); Lc,frac=chain_rel(P); rows.append((N,Lc)); print(f'3D T={T} N={N} longest={Lc} frac={frac:.4f}')
Ns=np.array([r[0] for r in rows],float); Lcs=np.array([r[1] for r in rows],float)
print(f' 3D d_chain={1/np.polyfit(np.log(Ns),np.log(Lcs),1)[0]:.3f}')

# --- 4D spot check ---
for sd in [23000,23001]:
    P4,N=gen4(6.0,70.0,sd); H=heights_nd(P4)
    # comparable fraction via chain_rel-like count using heights_nd internals: recompute quickly O(N^2) chunked by rows in blocks
    t=P4[:,0]; X=P4[:,1:]; rel=0
    for i in range(N):
        if i==0: continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); rel+=int(np.count_nonzero((t[i]-t[:i])**2>=d2))
    print(f'4D seed={sd} N={N} longest={int(H.max())} L/N^1/4={H.max()/N**0.25:.3f} frac={rel/(N*(N-1)/2):.4f}')

# --- BW kernel velocity at fresh N=1500, L=200 ---
print('BW kernel velocity (fresh N=1500, L=200):')
N=1500; L=200
H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
start=(N-L)//2; A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13); K=V@np.diag(np.log((1-nuc)/nuc))@V.T
j0=L//2; v=0.0
for d in range(1,L,2):
    if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
print(f' v_kernel={v:.2f} piR={np.pi*L/2:.2f} ratio={v/(np.pi*L/2):.3f}')

# --- Torus persistence fresh seed ---
print('Torus persistence (fresh seed 1234):')
r=np.random.default_rng(1234); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
H=np.empty(N,dtype=int)
for i in range(N):
    if i==0: H[i]=1; continue
    dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
    m=(t[i]-t[:i])**2>=dx*dx+dy*dy
    H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
kmid=int(H.max())//2; subset=np.where(np.abs(H-kmid)<=2)[0]
coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
Dsp=np.sqrt(dx*dx+dy*dy); rows=[]; cols=[]; data=[]
for lev in range(kmid-2,kmid+3):
    idxs=np.where(layers==lev)[0]
    if len(idxs)<2: continue
    sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
    for ii,a in enumerate(idxs):
        for b in idxs[np.argsort(sub[ii])[:6]]: rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
for lev in range(kmid-2,kmid+2):
    A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
    for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T); Dg=dijkstra(G,directed=False)
res=ripser(Dg,distance_matrix=True,maxdim=2,thresh=1.3)
for dim in [1,2]:
    bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
    print(f' dim{dim} top persistences={[round(float(pers[i]),3) for i in o[:4]]}')
