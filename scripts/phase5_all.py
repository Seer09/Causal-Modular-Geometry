import numpy as np

print('=== A. Block-envelope BW test (XX chain) ===')
def xx_K(N,L):
    start=(N-L)//2
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.T
    return K

N=1000; L=120; K=xx_K(N,L)
b=10; nb=L//b; xs=np.arange(L)-(L-1)/2; R=L/2
# right-mover block basis
VR=np.zeros((L,nb),dtype=complex)
for B in range(nb):
    js=np.arange(B*b,(B+1)*b); VR[js,B]=np.exp(1j*(np.pi/2)*js)/np.sqrt(b)
KR=VR.conj().T@K@VR; KR=(KR+KR.conj().T)/2
leak=np.linalg.norm(K@VR-VR@KR)/np.linalg.norm(K@VR)
print(f' L={L} block={b} nblocks={nb} leakage={leak:.3f}')
evals,Vfull=np.linalg.eigh(K); evalsR,VR_eig=np.linalg.eigh(KR)
centers=np.array([np.mean(xs[B*b:(B+1)*b]) for B in range(nb)])
for B0 in [5,6]:
    x0=centers[B0]; psi0=VR[:,B0]; coeff=Vfull.T@psi0; coeffR=VR_eig.conj().T@(np.eye(nb)[B0])
    print(f' initial block {B0} x0={x0:.1f};  tau: full_mean  proj_mean  continuum_pred')
    for tau in [0,0.03,0.06,0.09,0.12,0.16]:
        psi=Vfull@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p/=p.sum(); mean_full=float(np.sum(p*xs))
        psiR=VR_eig@(np.exp(1j*tau*evalsR)*coeffR); pR=np.abs(psiR)**2; pR/=pR.sum(); mean_proj=float(np.sum(pR*centers))
        pred=R*np.tanh(np.arctanh(x0/R)-np.pi*tau)  # sign = exp(+i tau K) convention observed
        print(f'  {tau:.2f}: {mean_full:9.3f} {mean_proj:9.3f} {pred:9.3f}')

print('\n=== B. 4D longest-chain wide-N scaling ===')
def gen4_shape(T,Nt,seed):
    r=np.random.default_rng(seed); pts=[]; got=0
    while got<Nt:
        m=16384; t=r.random(m)*T; xyz=(r.random((m,3))-0.5)*T
        rad2=np.sum(xyz*xyz,axis=1); lim=np.minimum(t,T-t); keep=rad2<=lim*lim
        block=np.column_stack([t[keep],xyz[keep]]); pts.append(block); got+=len(block)
    P=np.vstack(pts)[:Nt]; return P[np.argsort(P[:,0])].astype(np.float32)

def chain_rel_4d(P):
    N=len(P); t=P[:,0]; X=P[:,1:]; Larr=np.empty(N,dtype=np.int32); rel=0
    for i in range(N):
        if i==0: Larr[i]=1; continue
        d2=np.sum((X[:i]-X[i])**2,axis=1); dt=t[i]-t[:i]; m=(dt*dt)>=d2
        c=np.count_nonzero(m); rel+=int(c); Larr[i]=(np.max(Larr[:i][m])+1) if c else 1
    return int(Larr.max()), rel/(N*(N-1)/2)

targets=[(2000,4),(5000,4),(12000,3),(20000,3),(30000,2)]
pts=[]
for Nt,nseed in targets:
    Ls=[]; fr=[]
    for sd in range(nseed):
        P=gen4_shape(6.0,Nt,9100+sd*17+Nt//1000); Lc,f=chain_rel_4d(P); Ls.append(Lc); fr.append(f)
    Lm=float(np.mean(Ls)); pts.append((Nt,Lm))
    print(f' N={Nt} seeds={nseed} <L>={Lm:.2f} +- {np.std(Ls,ddof=1) if nseed>1 else 0:.2f} values={Ls} L/N^1/4={Lm/Nt**0.25:.3f} frac={np.mean(fr):.4f}')
Ns=np.array([p[0] for p in pts],float); Lms=np.array([p[1] for p in pts],float)
slope=np.polyfit(np.log(Ns),np.log(Lms),1)[0]
alpha=np.polyfit(np.log(np.log(Ns)),np.log(Lms)-0.25*np.log(Ns),1)[0]
print(f' pure-power slope={slope:.3f} -> d={1/slope:.3f}')
print(f' fixed-1/4 log-correction alpha={alpha:.3f}')
for Nt,Lm in pts:
    print(f'  N={Nt} L/N^1/4={Lm/Nt**0.25:.3f}  L/[N^1/4 (lnN)^alpha_fit]={Lm/(Nt**0.25*(np.log(Nt))**alpha):.3f}')
