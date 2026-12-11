import numpy as np

def xx_K(N,L):
    start=(N-L)//2
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
    return V@np.diag(np.log((1-nuc)/nuc))@V.T

N=1000; L=120; K=xx_K(N,L); xs=np.arange(L)-(L-1)/2; R=L/2; kF=np.pi/2
centers=np.arange(-54,60,12); sigma=6.0; M=3
def hermite(m,y):
    return [np.ones_like(y), y, (y*y-1)/np.sqrt(2)][m]
cols=[]
for c0 in centers:
    y=(xs-c0)/sigma; env=np.exp(-y*y/2)*np.exp(1j*kF*np.arange(L))
    for m in range(M): cols.append(hermite(m,y)*env)
W=np.column_stack(cols); Q,_=np.linalg.qr(W); KQ=Q.conj().T@K@Q; KQ=(KQ+KQ.conj().T)/2
evals,Vfull=np.linalg.eigh(K); evalsQ,VQ=np.linalg.eigh(KQ)
for B0 in [4,5]:
    x0=centers[B0]; psi0=W[:,B0*M+0]; psi0=psi0/np.linalg.norm(psi0)
    coeff_full=Vfull.T@psi0; coeffQ=Q.conj().T@psi0
    print(f'initial block B0={B0} x0={x0} (mode0 Gaussian)')
    print(' tau   full_mean  proj_mean  continuum')
    for tau in [0,0.04,0.08,0.12,0.16]:
        psi=Vfull@(np.exp(1j*tau*evals)*coeff_full); p=np.abs(psi)**2; mf=float(np.sum(p*xs)/p.sum())
        psi_site=Q@(VQ@(np.exp(1j*tau*evalsQ)*(VQ.conj().T@coeffQ))); pp=np.abs(psi_site)**2; mp=float(np.sum(pp*xs)/pp.sum())
        pred=R*np.tanh(np.arctanh(x0/R)-np.pi*tau)
        print(f' {tau:.2f}  {mf:9.3f}  {mp:9.3f}  {pred:9.3f}')
