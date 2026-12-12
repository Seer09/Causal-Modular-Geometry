import numpy as np
from scipy.spatial import cKDTree
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

T=6.0; rho=70.0; ell=rho**-0.25
P,N=gen4(T,rho,8406); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
t=P[:,0]; X=P[:,1:]; rad=np.linalg.norm(X,axis=1)
print(f'N={N} hmax={nl} kmid={kmid} ell={ell:.3f}')
for cutmul in [1.5,2.0,3.0,4.0,6.0,10.0]:
    cutoff=cutmul*ell; edges=[]
    for lev in [kmid-1,kmid]:
        A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
        treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=cutoff)
        for ii,p in enumerate(A):
            for jj in pairs[ii]:
                q=B[jj]
                if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2):
                    edges.append((int(p),int(q)))
    out=[]
    for rb in [1.2,1.6]:
        inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
        coeff=c/((4*np.pi*rb*rb)/ell**2)/2  # per interface (2 interfaces)
        out.append(f'r={rb}: {c} links, per-interface coeff={coeff:.3f}')
    print(f'cutoff={cutmul}ell ({cutoff:.2f}): total_links={len(edges)} | ' + ' | '.join(out))
