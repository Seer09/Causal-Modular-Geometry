import numpy as np

def gen4(T,rho,seed):
    r=np.random.default_rng(seed); V=np.pi*T**4/24; Nt=int(round(rho*V)); pts=[]; got=0
    while got<Nt:
        m=8192; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])],Nt

def chain_rel_4d(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=int); rel=0
    for i in range(N):
        if i==0: Larr[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
        c=np.count_nonzero(m); rel+=int(c); Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
    return int(Larr.max()), rel/(N*(N-1)/2)

rho=70.0
for T in [3.0,4.0,5.0,6.0]:
    Ls=[]; fr=[]
    for sd in range(4300,4305):
        P,N=gen4(T,rho,sd+int(T*100)); Lc,f=chain_rel_4d(P); Ls.append(Lc); fr.append(f)
    Ls=np.array(Ls,float); fr=np.array(fr)
    print(f'T={T} N~{N} longest mean={Ls.mean():.2f} +- {Ls.std(ddof=1):.2f} values={Ls.astype(int)} Lmean/N^1/4={Ls.mean()/N**0.25:.3f} frac={fr.mean():.4f}+-{fr.std(ddof=1):.4f}')
print('saved means manually for fit in analysis')
