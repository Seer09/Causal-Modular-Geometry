import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

def slab_graph(seed):
    r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=60.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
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
    dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dx*0+dy*0) if False else np.minimum(dy,C-dy)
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
    return dijkstra(G,directed=False)

for seed in [555,556]:
    Dg=slab_graph(seed)
    print(f'seed={seed} slab={Dg.shape[0]}')
    for p in [0.5,0.25,0.125]:
        epss=[]
        for s in range(5):
            r=np.random.default_rng(9000+s); keep=r.random(Dg.shape[0])<p
            if not np.any(keep): continue
            dmin=np.min(Dg[:,keep],axis=1); epss.append(np.max(dmin))
        print(f' p={p}: Hausdorff eps mean={np.mean(epss):.3f} max={np.max(epss):.3f} -> 4*eps={4*np.mean(epss):.3f} (compare H1 bars ~0.63/0.55/0.46 at these p from Phase 15)')
