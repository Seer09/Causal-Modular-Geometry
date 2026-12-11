import numpy as np

def xx_K(N,L):
    start=(N-L)//2
    H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-13,1-1e-13)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.T
    return K

N=800; L=80; K=xx_K(N,L); evals,V=np.linalg.eigh(K)
R=L/2; xs=np.arange(L)-(L-1)/2; j0=L//2; x0=xs[j0]
for sigma in [4.0,7.0]:
    for sgn,kF in [(+1,np.pi/2),(-1,-np.pi/2)]:
        psi0=np.exp(-(xs-x0)**2/(2*sigma*sigma))*np.exp(1j*kF*np.arange(L))
        psi0=psi0/np.linalg.norm(psi0); coeff=V.T@psi0
        print(f' sigma={sigma} kF={kF:+.3f}')
        for tau in [0,0.02,0.04,0.06,0.08,0.10,0.14]:
            psi=V@(np.exp(1j*tau*evals)*coeff); p=np.abs(psi)**2; p=p/p.sum()
            mean=float(np.sum(p*xs)); width=float(np.sqrt(np.sum(p*(xs-mean)**2)))
            pred=R*np.tanh(np.pi*tau+np.arctanh(x0/R)) * (1 if sgn>0 else -1)
            # note sign of motion depends on exp(+i tau K) convention; report magnitude comparison too
            print(f'  tau={tau:.2f} mean={mean:8.3f} pred={pred:8.3f} width={width:6.3f}')
