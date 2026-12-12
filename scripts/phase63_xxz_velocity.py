import numpy as np
from pathlib import Path
from scipy.sparse.linalg import eigsh
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.xxz import build_H, entropy_profile, interval_weight

def bethe_v(Delta):
    mu=np.arccos(np.clip(Delta,-1,1))
    return (np.pi/2)*(np.sin(mu)/mu) if mu>1e-9 else np.pi/2

for Delta in [0.0,0.5,1.0]:
    rows=[]
    for N in [12,14,16,18,20]:
        H=build_H(N,Delta)
        vals,_=eigsh(H,k=2,which='SA',tol=1e-10,maxiter=5000)
        gap=float(abs(vals[1]-vals[0])); rows.append((N,gap))
        print(f'Delta={Delta} N={N} gap={gap:.5f} gap*N={gap*N:.4f}')
    Ns=np.array([r[0] for r in rows],float); gaps=np.array([r[1] for r in rows])
    # fit gap*N = a + b/N  (a = pi*v/2 for triplet gap pi*v/(2N))
    b,a=np.polyfit(1/Ns,gaps*Ns,1)
    vest=2*a/np.pi
    print(f' -> Delta={Delta}: extrapolated v={vest:.3f} vs Bethe v={bethe_v(Delta):.3f}')
