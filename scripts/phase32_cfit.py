import numpy as np
N=400
H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
start=(N-160)//2
Ls=np.array([5,10,20,40,80,120])
Ss=[]
for Lsub in Ls:
    A=np.arange(start,start+Lsub); CA=C[np.ix_(A,A)]; nu=np.clip(np.linalg.eigvalsh(CA),1e-14,1-1e-14)
    Ss.append(float(-np.sum(nu*np.log(nu)+(1-nu)*np.log(1-nu))))
Ss=np.array(Ss)
for cut in [40,80,120]:
    m=Ls<=cut; slope=np.polyfit(np.log(Ls[m]),Ss[m],1)[0]
    print(f'fit L<={cut}: c={3*slope:.3f}')
print('S values:',dict(zip(Ls.tolist(),np.round(Ss,4).tolist())))
