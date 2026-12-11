import numpy as np, itertools

def gf2_rank(cols):
    basis={}; rank=0
    for c0 in cols:
        c=c0
        while c:
            p=c.bit_length()-1
            if p in basis: c^=basis[p]
            else: basis[p]=c; rank+=1; break
    return rank

def betti01_from_U(U):
    M=len(U); parent=list(range(M))
    def find(z):
        while parent[z]!=z:
            parent[z]=parent[parent[z]]; z=parent[z]
        return z
    edges=[]; eidx={}
    for i,j in itertools.combinations(range(M),2):
        if U[i]&U[j]:
            eidx[(i,j)]=len(edges); edges.append((i,j)); ri,rj=find(i),find(j)
            if ri!=rj: parent[rj]=ri
    b0=len(set(find(i) for i in range(M))); E=len(edges)
    if E==M*(M-1)//2: return b0,0,E,0
    cols=[]
    for i,j,k in itertools.combinations(range(M),3):
        if (i,j) in eidx and (i,k) in eidx and (j,k) in eidx and (U[i]&U[j]&U[k]):
            cm=0
            for e in [(j,k),(i,k),(i,j)]: cm|=(1<<eidx[e])
            cols.append(cm)
    return b0,E-M+b0-gf2_rank(cols),E,len(cols)

for seed in [555,556,557]:
    r=np.random.default_rng(seed); Tt=3.5; C=2.5; rho=50.0; N=r.poisson(rho*Tt*C*C)
    t=r.random(N)*Tt; x=r.random(N)*C; y=r.random(N)*C
    dt=t[:,None]-t[None,:]
    dx=np.abs(x[:,None]-x[None,:]); dx=np.minimum(dx,C-dx)
    dy=np.abs(y[:,None]-y[None,:]); dy=np.minimum(dy,C-dy)
    LE=(dt>=0)&(dt*dt>=dx*dx+dy*dy)
    band=np.where(np.abs(t-Tt/2)<0.2)[0]
    pick=r.choice(band,size=min(64,len(band)),replace=False); A=np.sort(pick); M=len(A)
    past=[]
    for a in A:
        mask=0
        for j in np.where(LE[a])[0]: mask|=(1<<int(j))
        past.append(mask)
    D=np.zeros((M,M),dtype=int)
    for i in range(M):
        for j in range(M): D[i,j]=(past[i]^past[j]).bit_count()
    np.fill_diagonal(D,10**9); d1=np.median(np.min(D,axis=1)); np.fill_diagonal(D,0)
    print(f'seed={seed} N={N} M={M} d1={d1}')
    for f in [1.6,1.9,2.2,2.5,2.9,3.4]:
        Rad=f*d1; U=[]
        for i in range(M):
            mask=0
            for j in range(M):
                if D[i,j]<=Rad: mask|=(1<<j)
            U.append(mask)
        b0,b1,E,ntr=betti01_from_U(U)
        print(f'  R/d1={f}: b0={b0} b1={b1} E={E} tris={ntr}')
