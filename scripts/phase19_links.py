import numpy as np
from scipy.spatial import cKDTree

def gen4(T,rho,seed):
    r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
    while got<Nt:
        m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

def heights_nd(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; H=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: H[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
        H[i]=(np.max(H[:i][m])+1) if np.any(m) else 1
    return H

T=6.0; rho=70.0; ell=rho**-0.25
for seed in [8406,8407]:
    P,N=gen4(T,rho,seed); H=heights_nd(P); nl=int(H.max())+1; kmid=nl//2
    t=P[:,0]; X=P[:,1:]
    # height-1 comparable links between consecutive layers in slab kmid-1..kmid+1 (interfaces kmid-1->kmid, kmid->kmid+1)
    edges=[]
    for lev in [kmid-1,kmid]:
        A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
        treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=3*ell)
        for ii,p in enumerate(A):
            for jj in pairs[ii]:
                q=B[jj]
                if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2):
                    edges.append((int(p),int(q)))
    rad=np.linalg.norm(X,axis=1)
    print(f'seed={seed} N={N} hmax={nl} slab_interfaces=2 height1_links={len(edges)} ell={ell:.3f}')
    for rb in [0.8,1.2,1.6,2.0]:
        inside=rad<=rb
        c=sum(1 for a,b in edges if inside[a]!=inside[b])
        area=4*np.pi*rb*rb
        print(f'  r={rb}: boundary_height1_links={c} coeff_vs_area/ell2={c/(area/ell**2):.3f} per_interface={c/(area/ell**2)/2:.3f}')
