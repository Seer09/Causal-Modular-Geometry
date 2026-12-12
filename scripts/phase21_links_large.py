import numpy as np
from scipy.spatial import cKDTree
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

for (T,Ntarget,radii) in [(9.0,15000,[1.2,1.8,2.4,3.0]),(12.0,15000,[1.6,2.4,3.2,4.0])]:
    V=np.pi*T**4/24; rho=Ntarget/V; ell=rho**-0.25
    for seed in [8600,8601]:
        P,N=gen4(T,rho,seed+int(T*100)); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
        t=P[:,0]; X=P[:,1:]; rad=np.linalg.norm(X,axis=1)
        edges=[]
        for lev in [kmid-1,kmid]:
            A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
            treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=4*ell)
            for ii,p in enumerate(A):
                for jj in pairs[ii]:
                    q=B[jj]
                    if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2):
                        edges.append((int(p),int(q)))
        print(f'T={T} rho={rho:.2f} ell={ell:.3f} seed={seed} N={N} hmax={nl} links={len(edges)}')
        for rb in radii:
            inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
            area=4*np.pi*rb*rb; coeff=c/(area/ell**2)/2
            print(f'  r={rb} (r/ell={rb/ell:.2f}): links={c} per-interface coeff={coeff:.3f}')
