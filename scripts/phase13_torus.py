import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from ripser import ripser

def run_config(seed,rho,hw,k,sample_max=520):
    r=np.random.default_rng(seed); Tt=3.5; C=2.5; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    order=np.argsort(t); t=t[order]; x=x[order]; y=y[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(x[:i]-x[i]); dx=np.minimum(dx,C-dx); dy=np.abs(y[:i]-y[i]); dy=np.minimum(dy,C-dy)
        m=(t[i]-t[:i])**2>=dx*dx+dy*dy
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    kmid=int(H.max())//2
    subset=np.where(np.abs(H-kmid)<=hw)[0]
    coords=np.column_stack([x[subset],y[subset]]); layers=H[subset]; Msub=len(subset)
    dx=np.abs(coords[:,None,0]-coords[None,:,0]); dx=np.minimum(dx,C-dx)
    dy=np.abs(coords[:,None,1]-coords[None,:,1]); dy=np.minimum(dy,C-dy)
    Dsp=np.sqrt(dx*dx+dy*dy)
    rows=[]; cols=[]; data=[]
    for lev in range(kmid-hw,kmid+hw+1):
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        sub=Dsp[np.ix_(idxs,idxs)].copy(); np.fill_diagonal(sub,np.inf)
        kk=min(k,len(idxs)-1)
        for ii,a in enumerate(idxs):
            for b in idxs[np.argsort(sub[ii])[:kk]]:
                rows.append(a); cols.append(int(b)); data.append(Dsp[a,b])
    for lev in range(kmid-hw,kmid+hw):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
        sub=Dsp[np.ix_(A,B)]
        for ii,a in enumerate(A): b=int(B[np.argmin(sub[ii])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
        for jj,b in enumerate(B): a=int(A[np.argmin(sub[:,jj])]); rows.append(a); cols.append(b); data.append(Dsp[a,b])
    G=sp.csr_matrix((data,(rows,cols)),shape=(Msub,Msub)); G=G.maximum(G.T)
    Dg=dijkstra(G,directed=False)
    if Msub>sample_max:
        pick=np.sort(r.choice(Msub,size=sample_max,replace=False)); Duse=Dg[np.ix_(pick,pick)]
    else:
        Duse=Dg
    print(f' rho={rho} hw={hw} k={k}: N={N} slab={Msub} used={Duse.shape[0]} finite={np.mean(np.isfinite(Duse)):.3f}')
    res=ripser(Duse,distance_matrix=True,maxdim=2,thresh=1.3)
    for dim in [1,2]:
        bars=res['dgms'][dim]
        fin=bars[np.isfinite(bars[:,1])]; pers=fin[:,1]-fin[:,0]; o=np.argsort(pers)[::-1]
        top=[round(float(pers[i]),3) for i in o[:4]]
        gap=(pers[o[1]]/pers[o[2]]) if dim==1 and len(o)>2 else (pers[o[0]]/pers[o[1]] if len(o)>1 else np.nan)
        print(f'  dim{dim} top persistences={top} gap_ratio={gap:.2f}')

for cfg in [(60.0,2,6),(60.0,3,10),(120.0,2,10)]:
    run_config(555,*cfg)
