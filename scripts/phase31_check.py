import numpy as np
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.xxz import build_H, entropy_profile, interval_weight

I2=np.eye(2); Xp=np.array([[0,1],[1,0]],float); Zp=np.diag([1.0,-1.0])
def string_op(L,ops):
    out=np.array([[1.0]])
    for k in range(L): out=np.kron(out,ops.get(k,I2))
    return out

L=9; center=4
tests=[
    ('X3X4', string_op(L,{3:Xp,4:Xp})),
    ('Z4', string_op(L,{4:Zp})),
    ('X0X8', string_op(L,{0:Xp,8:Xp})),
]
for name,K in tests:
    ws=[round(interval_weight(K,L,center,R),4) for R in [0,1,3,4]]
    print(f'{name}: weights R0,R1,R3,R4 = {ws}')

print('\nFree-fermion bulk interval entropy fit (N=400):')
N=400
H1=np.zeros((N,N)); idx=np.arange(N-1); H1[idx,idx+1]=-1; H1[idx+1,idx]=-1
ev,vec=np.linalg.eigh(H1); occ=vec[:,:N//2]; C=occ@occ.T
start=(N-160)//2
for Lsub in [5,10,20,40,80,120,160]:
    A=np.arange(start,start+Lsub); CA=C[np.ix_(A,A)]; nu=np.clip(np.linalg.eigvalsh(CA),1e-14,1-1e-14)
    S=float(-np.sum(nu*np.log(nu)+(1-nu)*np.log(1-nu)))
    print(f' L={Lsub}: S={S:.4f}')
Ls=np.array([5,10,20,40,80,120,160],float)
Ss=[]
for Lsub in Ls.astype(int):
    A=np.arange(start,start+Lsub); CA=C[np.ix_(A,A)]; nu=np.clip(np.linalg.eigvalsh(CA),1e-14,1-1e-14)
    Ss.append(float(-np.sum(nu*np.log(nu)+(1-nu)*np.log(1-nu))))
slope=np.polyfit(np.log(Ls),np.array(Ss),1)[0]
print(f' fit S=(c/3) ln L + const: c={3*slope:.3f} (expect 1)')
