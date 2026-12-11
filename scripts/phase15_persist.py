import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from ripser import ripser

def run(seed,keep):
    r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    mask=r.random(N)<keep; t=t[mask]; x=x[mask]; y=y[mask]; N=int(mask.sum())
    order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
        m=(t[i]-t[:i])**2>=dx*dx+dy*dy
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2
    subset=np.where(np.abs(H-kmid)<=2)[0]
    coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; M=len(subset)
    dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
    dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
    Dsp=np.sqrt(dx*dx+dy*dy)
    rows=[]; cols=[]; data=[]
    for lev in range(kmid-2,kmid+3):
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
        for ii,a in enumerate(idxs):
            for b in idxs[np.argsort(sub[ii])[:6]]:
                rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
    for lev in range(kmid-2,kmid+2):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]; sub=Dsp[np.ix_(A,B)]
        for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    G=sp.csr_matrix((data,(rows,cols)),shape=(M,M)); G=G.maximum(G.T)
    Dg=dijkstra(G,directed=False)
    finite=np.mean(np.isfinite(Dg))
    res=ripser(Dg,distance_matrix=True,maxdim=2,thresh=1.3)
    out={}
    for dim in [1,2]:
        bars=res['dgms'][dim]; fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
        out[dim]=[round(float(pers[i]),3) for i in o[:4]]
    print(f'keep={keep}: N={N} slab={M} finite={finite:.3f} H1={out[1]} H2={out[2]}')

for keep in [1.0,0.5,0.25,0.125]:
    run(555,keep)
