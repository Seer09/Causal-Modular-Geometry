import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import maximum_bipartite_matching
from ripser import ripser
from pathlib import Path
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.xxz import bethe_v, build_periodic

print('=== Gap1: XXZ twist velocity at N=20 (periodic) ===')
def bethe_v(Delta):
    mu=np.arccos(np.clip(Delta,-1,1))
    return (np.pi/2)*(np.sin(mu)/mu) if mu>1e-9 else np.pi/2

for Delta in [0.5,1.0]:
    N=20; Ephis=[]
    for phi in [-0.2,0.0,0.2]:
        H=build_periodic(N,Delta,phi=phi)
        val=eigsh(H,k=1,which='SA',tol=1e-10,maxiter=5000,return_eigenvectors=False)
        Ephis.append(float(val[0]))
    phis=np.array([-0.2,0.0,0.2]); a2=np.polyfit(phis,Ephis,2)[0]; rho_s=N*2*a2
    H0=build_periodic(N,Delta,phi=0.0)
    vals2=eigsh(H0,k=2,which='SA',tol=1e-10,maxiter=5000,return_eigenvectors=False)
    gap=float(abs(vals2[1]-vals2[0])); v=float(np.sqrt(2*N*gap*rho_s))
    print(f'Delta={Delta} N=20: rho_s={rho_s:.3f} gap={gap:.4f} v={v:.3f} Bethe={bethe_v(Delta):.3f} (N=16 gave v={1.304 if Delta==0.5 else 1.564})')

print('\n=== Gap2: bottleneck with independent thinning masks ===')
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.persistence import bottleneck, diagram, slab_Dg
Dg=slab_Dg(555); Dfull=diagram(Dg); M=Dg.shape[0]
for p in [0.5,0.25]:
    r=np.random.default_rng(9100+int(p*1000)); keep=r.random(M)<p
    Dsub=diagram(Dg[np.ix_(keep,keep)])
    print(f'p={p}: kept={int(keep.sum())} bottleneck={bottleneck(Dfull,Dsub):.3f} (nested-mask values were 0.181/0.242)')
