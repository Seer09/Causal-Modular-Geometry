import numpy as np
from scipy.spatial import cKDTree

print('=== A. Kernel velocity convergence vs L (XX chain) ===')
N=1000
H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
for L in [40,80,120,240]:
    start=(N-L)//2; A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.T
    R=L/2; j0=L//2; v=0.0
    for d in range(1,L,2):
        if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
        if j0-d>=0: v += -2*d*K[j0,j0-d]*np.sin(d*np.pi/2) if False else 0.0
    # note: centre-row sum over +d only as before (symmetric kernel gives same by symmetry of dispersion formula)
    print(f' L={L} R={R:.0f} v_kernel={v:.2f} piR={np.pi*R:.2f} ratio={v/(np.pi*R):.3f}')

print('\n=== B. 4D ball coefficient vs slab half-width (T=6) ===')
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

T=6.0; rho=70.0; P,N=gen4(T,rho,8406); H=heights_nd(P); ell=rho**-0.25
nl=int(H.max())+1; kmid=nl//2
print(f' N={N} hmax={nl} ell={ell:.3f}')
for hw in [0,1,2]:
    subset=np.where(np.abs(H-kmid)<=hw)[0]; coords=P[subset,1:]; layers=H[subset]
    edges=set()
    for lev in range(kmid-hw,kmid+hw+1):
        idxs=np.where(layers==lev)[0]
        if len(idxs)<2: continue
        tree=cKDTree(coords[idxs]); _,ind=tree.query(coords[idxs],k=min(7,len(idxs)))
        for ii,row in enumerate(ind):
            for jj in row:
                a,b=int(idxs[ii]),int(idxs[jj])
                if a!=b: edges.add((min(a,b),max(a,b)))
    for lev in range(kmid-hw,kmid+hw):
        A=np.where(layers==lev)[0]; B=np.where(layers==lev+1)[0]
        treeB=cKDTree(coords[B]); _,nn=treeB.query(coords[A],k=1)
        for ii,p in enumerate(A): q=int(B[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
        treeA=cKDTree(coords[A]); _,nn=treeA.query(coords[B],k=1)
        for ii,p in enumerate(B): q=int(A[nn[ii]]); edges.add((min(int(p),q),max(int(p),q)))
    edges=sorted(edges); rad=np.linalg.norm(coords,axis=1)
    coeffs=[]
    for rb in [0.8,1.2,1.6,2.0]:
        inside=rad<=rb; c=sum(1 for a,b in edges if inside[a]!=inside[b])
        coeffs.append(c/((4*np.pi*rb*rb)/ell**2))
    print(f' hw={hw} (layers={2*hw+1}) subset={len(subset)} edges={len(edges)} coeffs={[round(c,3) for c in coeffs]} mean={np.mean(coeffs):.3f} per_layer={np.mean(coeffs)/(2*hw+1):.3f}')
