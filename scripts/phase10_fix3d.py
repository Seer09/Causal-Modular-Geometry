import numpy as np, sys
sys.setrecursionlimit(100000)
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import gen_diamond, heights_nd
from cmg.graphs import Dinic, gf2_rank, homology_from_U

for seed in [8501,8502,8503]:
    T=4.0; rho=150.0; P,N=gen_diamond(T,rho,seed,2); H=heights_nd(P)
    t=P[:,0]; X=P[:,1:]
    band=np.where(np.abs(t-T/2)<0.08)[0]; band=band[np.argsort(X[band,0])]
    A=[]
    for p in band:
        ok=True
        for q in A:
            if abs(t[p]-t[q]) >= np.linalg.norm(X[p]-X[q]): ok=False; break
        if ok: A.append(int(p))
    if len(A)>40:
        pick=np.linspace(0,len(A)-1,40).round().astype(int); A=[A[i] for i in sorted(set(pick))]
    A=np.array(A); print(f'seed={seed} N={N} antichain={len(A)}')
    compA=[]
    for a in A:
        dt=np.abs(t-t[a]); dd=np.sqrt(np.sum((X-X[a])**2,axis=1)); compA.append(dt>=dd)
    compA=np.array(compA)
    distA=np.full(N,10**9)
    for ai,a in enumerate(A):
        d=np.abs(H-H[a]); m=compA[ai]; distA[m]=np.minimum(distA[m],d[m])
    out=[]
    for rr in [0,1,2,4,8,16,32]:
        thick=np.where(distA<=rr)[0]; pos={int(p):i for i,p in enumerate(thick)}; U=[]
        for ai in range(len(A)):
            mask=0
            for p in thick:
                if compA[ai,p]: mask|=(1<<pos[int(p)])
            U.append(mask)
        b0,b1,E=homology_from_U(U); out.append((rr,b0,b1,E))
    print(f' detail={out}')
