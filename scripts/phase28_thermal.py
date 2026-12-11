import numpy as np

N=800; L=80; R=L/2
H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
evals,vec=np.linalg.eigh(H1)
start=(N-L)//2; A=np.arange(start,start+L); j0=L//2
print(f'N={N} L={L} piR={np.pi*R:.2f} vF=2')
for beta in [np.inf,40.0,20.0,10.0,5.0,2.0,1.0]:
    if np.isinf(beta):
        f=(evals<0).astype(float)
    else:
        f=1.0/(np.exp(np.clip(beta*evals,-60,60))+1.0)
    C=(vec*f)@vec.T
    CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-12,1-1e-12)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.T
    v=0.0
    for d in range(1,L,2):
        if j0+d<L: v += -2*d*K[j0,j0+d]*np.sin(d*np.pi/2)
    hi = (2.0*beta/(np.pi*R)) if np.isfinite(beta) else np.inf
    print(f' beta={beta}: v_kernel={v:9.3f} ratio_to_piR={v/(np.pi*R):.3f} highT_pred_ratio(beta*vF/piR)={hi:.3f}')
