import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen4, heights_nd

T=9.0; rho=15000/(np.pi*T**4/24); ell=rho**-0.25
P,N=gen4(T,rho,9500); H=heights_nd(P)
t=P[:,0]; X=P[:,1:]; tau=np.sqrt(np.maximum(t**2-np.sum(X*X,axis=1),0.0))
slope,intercept=np.polyfit(tau/ell,H,1); kappa=slope
print(f'kappa={kappa:.3f} ell={ell:.3f} hmax={H.max()}')
nl=int(H.max())+1; kmid=nl//2

def partners(A,B):
    treeB=cKDTree(X[B]); pairs=treeB.query_ball_point(X[A],r=4*ell)
    counts=[]
    for ii,p in enumerate(A):
        c=0
        for jj in pairs[ii]:
            q=B[jj]
            if (t[q]-t[p])**2 >= np.sum((X[q]-X[p])**2): c+=1
        counts.append(c)
    return np.array(counts)

for lev in [kmid-1,kmid]:
    A=np.where(H==lev)[0]; B=np.where(H==lev+1)[0]
    cnt=partners(A,B)
    print(f'interface {lev}->{lev+1}: |A|={len(A)} |B|={len(B)} mean partners/p={cnt.mean():.3f} median={np.median(cnt):.1f} frac_zero={np.mean(cnt==0):.3f}')

# random tau-shell comparison: sample q uniform in diamond with tau in B's tau range
def sample_shell(tau_lo,tau_hi,n,rng):
    pts=[]
    while sum(len(p) for p in pts)<n:
        m=8192; tt=rng.random(m)*T; xyz=(rng.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(tt,T-tt); keep=rad2<=lim*lim
        PP=np.column_stack([tt[keep],xyz[keep]])
        tau=np.sqrt(np.maximum(PP[:,0]**2-np.sum(PP[:,1:]**2,axis=1),0.0))
        pts.append(PP[(tau>=tau_lo)&(tau<tau_hi)])
    return np.vstack(pts)[:n]

rng=np.random.default_rng(7)
for lev in [kmid-1,kmid]:
    A=np.where(H==lev)[0]
    # tau range corresponding to height lev+1: tau/ell in [(lev+0.5)/kappa,(lev+1.5)/kappa] (invert h~kappa*tau/ell+intercept approx use quantiles of actual B tau)
    B=np.where(H==lev+1)[0]; tauB=tau[B]/ell
    lo,hi=np.percentile(tauB,1),np.percentile(tauB,99)
    Q=sample_shell(lo*ell,hi*ell,len(B),rng)
    treeQ=cKDTree(Q[:,1:]); pairs=treeQ.query_ball_point(X[A],r=4*ell)
    cnt=[]
    for ii,p in enumerate(A):
        c=0
        for jj in pairs[ii]:
            q=Q[jj]
            if (q[0]-t[p])**2 >= np.sum((q[1:]-X[p])**2): c+=1
        cnt.append(c)
    cnt=np.array(cnt)
    print(f'interface {lev}->{lev+1} random-shell q: mean partners/p={cnt.mean():.3f} median={np.median(cnt):.1f} frac_zero={np.mean(cnt==0):.3f} (tau range {lo:.2f}-{hi:.2f} ell)')
