import numpy as np, sys
sys.setrecursionlimit(100000)
import sys as _cmg_sys
from pathlib import Path as _cmg_Path
_cmg_sys.path.insert(0, str(_cmg_Path(__file__).resolve().parent.parent))
from cmg.causets import BITMax, gen2, heights_longest, stacked_edges
from cmg.graphs import Dinic

def stacked_edges_dh(u,v,dh):
    N=len(u); h,hmax=heights_longest(u,v); x=(u-v)/2
    layer=h//dh; nl=int(layer.max())+1
    layers=[np.where(layer==k)[0] for k in range(nl)]; edges=set()
    for idxs in layers:
        if len(idxs)<2: continue
        order=idxs[np.argsort(x[idxs])]; xs=x[order]; gaps=np.diff(xs); med=np.median(gaps)
        for a,b,g in zip(order[:-1],order[1:],gaps):
            if med==0 or g<6*med: edges.add((int(min(a,b)),int(max(a,b))))
    for k in range(nl-1):
        A=layers[k]; B=layers[k+1]
        if len(A)==0 or len(B)==0: continue
        oa=np.argsort(x[A]); ob=np.argsort(x[B]); A=A[oa]; B=B[ob]; xa=x[A]; xb=x[B]
        pos=np.searchsorted(xa,xb)
        for jj,p in enumerate(B):
            cand=[]
            if pos[jj]<len(A): cand.append(A[pos[jj]])
            if pos[jj]>0: cand.append(A[pos[jj]-1])
            q=min(cand,key=lambda qq: abs(x[qq]-x[p])); edges.add((int(min(p,q)),int(max(p,q))))
        pos=np.searchsorted(xb,xa)
        for ii,p in enumerate(A):
            cand=[]
            if pos[ii]<len(B): cand.append(B[pos[ii]])
            if pos[ii]>0: cand.append(B[pos[ii]-1])
            q=min(cand,key=lambda qq: abs(x[qq]-x[p])); edges.add((int(min(p,q)),int(max(p,q))))
    return sorted(edges),layer,nl

rho=120.0; ell_tx=1/np.sqrt(2*rho); L=4.0
for dh in [1,2,4,8]:
    vals=[]
    for seed in [8100,8101,8102]:
        u,v,N=gen2(L,rho,seed+40); edges,layer,nl=stacked_edges_dh(u,v,dh); k=nl//2-1
        crossing=sum(1 for a,b in edges if set([layer[a],layer[b]])=={k,k+1})
        S=N; T=N+1; din=Dinic(N+2); INF=N+5
        for a,b in edges: din.add_edge(a,b,1); din.add_edge(b,a,1)
        for a in np.where(layer<=k)[0]: din.add_edge(S,int(a),INF)
        for a in np.where(layer>=k+1)[0]: din.add_edge(int(a),T,INF)
        mc=din.maxflow(S,T); vals.append(mc)
        print(f' dh={dh} seed={seed} layers={nl} crossing={crossing} mincut={mc} coeff={mc/(L/ell_tx):.3f}')
    print(f' -> dh={dh}: mean coeff={np.mean(vals)/(L/ell_tx):.3f}')
