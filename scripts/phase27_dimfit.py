import numpy as np

print('=== 2D wide-N longest-chain fit with Ulam correction ===')
def longest2d(u,v):
    order=np.argsort(u); vv=v[order]; N=len(vv); L=np.ones(N,dtype=int)
    for i in range(N):
        m=vv[:i]<=vv[i]
        if np.any(m): L[i]=np.max(L[:i][m])+1
    return int(L.max())

def gen2_exact(Lbox,Nt,seed):
    r=np.random.default_rng(seed); pts=r.random((Nt,2))*Lbox
    idx=np.lexsort((pts[:,1],pts[:,0])); pts=pts[idx]; return pts[:,0].copy(),pts[:,1].copy()

rows=[]
for Nt in [250,500,1000,2000,4000,8000]:
    Ls=[]
    for sd in [31000,31001]:
        u,v=gen2_exact(4.0,Nt,sd+Nt); Ls.append(longest2d(u,v))
    Lm=float(np.mean(Ls)); rows.append((Nt,Lm))
    print(f' N={Nt} <L>={Lm:.2f} L/sqrtN={Lm/np.sqrt(Nt):.3f} values={Ls}')
Ns=np.array([r[0] for r in rows],float); Lms=np.array([r[1] for r in rows])
slope=np.polyfit(np.log(Ns),np.log(Lms),1)[0]
# corrected model L/sqrtN = a + b*N^{-1/3}
x=Ns**(-1/3); y=Lms/np.sqrt(Ns); b,a=np.polyfit(x,y,1)
print(f' pure-power slope={slope:.3f} -> d={1/slope:.3f}')
print(f' Ulam-corrected fit: L/sqrtN = {a:.3f} + {b:.3f}*N^(-1/3)  (expect a~2)')

print('\n=== 3D wide-N fit with log correction ===')
def gen3_exact(T,Nt,seed):
    r=np.random.default_rng(seed); pts=[]; got=0
    while got<Nt:
        m=16384; t=r.random(m)*T; xy=(r.random((m,2))-0.5)*T
        rad2=np.sum(xy*xy,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        pts.append(np.column_stack([t[keep],xy[keep]])); got+=int(np.sum(keep))
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])]

def longest3d(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int)
    for i in range(N):
        if i==0: Larr[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); m=(t[i]-t[:i])**2>=d2
        Larr[i]=(np.max(Larr[:i][m])+1) if np.any(m) else 1
    return int(Larr.max())

rows=[]
for Nt,nseed in [(500,2),(1500,2),(4000,2),(10000,1),(20000,1)]:
    Ls=[]
    for sd in range(nseed):
        P=gen3_exact(5.0,Nt,32000+Nt//100+sd); Ls.append(longest3d(P))
    Lm=float(np.mean(Ls)); rows.append((Nt,Lm))
    print(f' N={Nt} <L>={Lm:.2f} L/N^(1/3)={Lm/Nt**(1/3):.3f} values={Ls}')
Ns=np.array([r[0] for r in rows],float); Lms=np.array([r[1] for r in rows])
slope=np.polyfit(np.log(Ns),np.log(Lms),1)[0]
alpha=np.polyfit(np.log(np.log(Ns)),np.log(Lms)-np.log(Ns)/3,1)[0]
print(f' pure-power slope={slope:.3f} -> d={1/slope:.3f}')
print(f' fixed-1/3 log correction alpha={alpha:.3f}')
