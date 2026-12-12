import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

print('=== Diamond geometry (T=9) boundary link proper times ===')
T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9500); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
t=P[:,0]; X=P[:,1:]; rad=np.linalg.norm(X,axis=1)
edges=[]
for lev in [kmid-1,kmid]:
    A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
    treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=4*ell)
    for ii,p in enumerate(A):
        for jj in pairs[ii]:
            q=B[jj]
            if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2): edges.append((int(p),int(q)))
for rb in [2.4]:
    inside=rad<=rb; bnd=[(a,b) for a,b in edges if inside[a]!=inside[b]]
    dtau=np.array([np.sqrt(max((t[b]-t[a])**2-np.sum((X[b]-X[a])**2),0.0)) for a,b in bnd])
    area=4*np.pi*rb*rb; coeff=len(bnd)/(area/ell**2)/2
    print(f' r={rb}: links={len(bnd)} coeff/interface={coeff:.3f} mean_dtau/ell={np.mean(dtau)/ell:.3f} median={np.median(dtau)/ell:.3f} coeff_per_dtau={coeff/(np.mean(dtau)/ell):.3f}')

print('\n=== Flat periodic geometry boundary link proper times ===')
for seed in [8600]:
    r=np.random.default_rng(seed); Tt=12.0; C=10.0; N=20000
    t=r.random(N)*Tt; X=r.random((N,3))*C
    order=np.argsort(t); t=t[order]; X=X[order]
    H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        dx=np.abs(X[:i]-X[i]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=1)); m=(t[i]-t[:i])>=dsp
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    rho2=N/(Tt*C**3); ell2=rho2**-0.25; nl=int(H.max())+1; kmid=nl//2
    d0=np.minimum(X,C-X); rad=np.sqrt(np.sum(d0*d0,axis=1))
    edges=[]
    for lev in [kmid-1,kmid]:
        A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
        dx=np.abs(X[B][None,:,:]-X[A][:,None,:]); dx=np.minimum(dx,C-dx)
        dsp=np.sqrt(np.sum(dx*dx,axis=2)); dt=t[B][None,:]-t[A][:,None]
        m=(dsp<=4*ell2)&(dt>=dsp); ii,jj=np.where(m)
        for a,b in zip(A[ii],B[jj]): edges.append((int(a),int(b)))
    for rb in [2.7,3.6]:
        inside=rad<=rb; bnd=[(a,b) for a,b in edges if inside[a]!=inside[b]]
        dtau=np.array([np.sqrt(max((t[b]-t[a])**2-np.sum((np.minimum(np.abs(X[b]-X[a]),C-np.abs(X[b]-X[a])))**2),0.0)) for a,b in bnd])
        area=4*np.pi*rb*rb; coeff=len(bnd)/(area/ell2**2)/2
        print(f' r={rb}: links={len(bnd)} coeff/interface={coeff:.3f} mean_dtau/ell={np.mean(dtau)/ell2:.3f} median={np.median(dtau)/ell2:.3f} coeff_per_dtau={coeff/(np.mean(dtau)/ell2):.3f}')
