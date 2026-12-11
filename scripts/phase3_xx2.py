import numpy as np

def test(N,L):
    start=(N-L)//2
    H1=np.zeros((N,N))
    idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
    ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
    A=np.arange(start,start+L); CA=C[np.ix_(A,A)]
    nu,V=np.linalg.eigh(CA); nuc=np.clip(nu,1e-12,1-1e-12)
    K=V@np.diag(np.log((1-nuc)/nuc))@V.T
    off1=np.array([K[j,j+1] for j in range(L-1)])
    R=(L+1)/2; xs=np.arange(L)-(L-1)/2; beta=np.pi*(R*R-xs*xs)/R; bb=(beta[:-1]+beta[1:])/2
    s=float(-np.sum(off1*bb)/np.sum(bb*bb)); pred=-s*bb; resid=np.sqrt(np.mean((off1-pred)**2))/np.sqrt(np.mean(off1**2))
    print(f'N={N} L={L} t_center={off1[L//2-1]:.3f} t_edge2={off1[2]:.3f} ratio={off1[L//2-1]/off1[2]:.2f} beta_ratio={bb[L//2-1]/bb[2]:.2f} s={s:.4f} resid={resid:.3f}')
    for d in [1,3,5,7,9]:
        vals=np.array([K[j,j+d] for j in range(L-d)]); print(f' d={d} rms={np.sqrt(np.mean(vals**2)):.4f} max={np.max(np.abs(vals)):.4f}')
    print(' t_j sample (j=0,2,5,10,center):', [round(float(off1[j]),3) for j in [0,2,5,10,L//2-1]])

for N,L in [(220,120),(600,80),(1000,60)]:
    test(N,L)
