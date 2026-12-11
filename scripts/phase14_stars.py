import numpy as np

def gf2_rank(cols):
    basis={}; rank=0
    for c0 in cols:
        c=c0
        while c:
            p=c.bit_length()-1
            if p in basis: c^=basis[p]
            else: basis[p]=c; rank+=1; break
    return rank

def betti01_rect(pts):
    # pts: (u,v) array; order by u asc then v asc
    idx=np.lexsort((pts[:,1],pts[:,0])); p=pts[idx]; v=p[:,1]; M=len(p)
    if M==0: return None
    parent=list(range(M))
    def find(z):
        while parent[z]!=z:
            parent[z]=parent[parent[z]]; z=parent[z]
        return z
    edges=[]; eidx={}
    for i in range(M):
        for j in range(i+1,M):
            if v[i]<=v[j]:
                eidx[(i,j)]=len(edges); edges.append((i,j)); ri,rj=find(i),find(j)
                if ri!=rj: parent[rj]=ri
    b0=len(set(find(i) for i in range(M)))
    cols=[]
    for i in range(M):
        for j in range(i+1,M):
            if v[j]<v[i]: continue
            for k in range(j+1,M):
                if v[k]>=v[j]:
                    cm=0
                    for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
                    cols.append(cm)
    b1=len(edges)-M+b0-gf2_rank(cols)
    return b0,b1,M,len(edges)

rng=np.random.default_rng(777)
L=4.0; rho=120.0; N=rng.poisson(rho*L*L); pts=rng.random((N,2))*L
for mu in [5,10,20,40]:
    w=np.sqrt(mu/rho); stats=[]
    for trial in range(15):
        cu=rng.uniform(w/2,L-w/2); cv=rng.uniform(w/2,L-w/2)
        m=(pts[:,0]>=cu-w/2)&(pts[:,0]<=cu+w/2)&(pts[:,1]>=cv-w/2)&(pts[:,1]<=cv+w/2)
        res=betti01_rect(pts[m])
        if res: stats.append(res)
    b0s=np.array([s[0] for s in stats]); b1s=np.array([s[1] for s in stats])
    print(f'mu={mu}: trials={len(stats)} mean_pts={np.mean([s[2] for s in stats]):.1f} frac_b0=1={np.mean(b0s==1):.2f} frac_b1=0={np.mean(b1s==0):.2f} frac_both={np.mean((b0s==1)&(b1s==0)):.2f} mean_b1={np.mean(b1s):.2f}')
